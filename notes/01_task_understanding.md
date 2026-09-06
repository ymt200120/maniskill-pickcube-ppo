# PickCube 任务理解

## 任务目标

机器人需要控制机械臂和夹爪，接近并抓住桌面上的方块，把方块移动到随机给定的目标位置，最后让方块停在目标附近，同时机械臂保持静止。

一个 episode 最多包含 50 个环境步。方块初始位置和目标位置会随机变化，所以策略不能只记住一条固定动作轨迹，而要根据当前状态决定动作。

## 环境元素

- 机器人：Franka Emika Panda，7 个机械臂关节。
- 物体：桌面上的一个方块。
- 目标位置：场景中随机生成的目标点，用目标标记显示。
- 夹爪：Panda 两指夹爪，用于夹紧或松开方块。
- TCP：末端执行器的工具中心点，可以近似理解为夹爪执行抓取动作时的参考位置。

## Observation

本实验使用 `obs_mode="state"`。实测 observation space：

```text
Box(-inf, inf, (1, 42), float32)
```

`num_envs=1` 时，最外面的 `1` 表示一个并行环境，每个环境的状态向量有 42 个数。使用 `state_dict` 查看后，42 维由以下部分展平得到：

| Key | 维度 | 含义 |
|---|---:|---|
| `agent.qpos` | 9 | 7 个机械臂关节位置和 2 个夹爪关节位置 |
| `agent.qvel` | 9 | 对应关节的速度 |
| `extra.is_grasped` | 1 | 当前是否抓住方块 |
| `extra.tcp_pose` | 7 | 夹爪 TCP 的位置与姿态 |
| `extra.goal_pos` | 3 | 目标点的三维位置 |
| `extra.obj_pose` | 7 | 方块的位置与姿态 |
| `extra.tcp_to_obj_pos` | 3 | 从 TCP 指向方块的位置差 |
| `extra.obj_to_goal_pos` | 3 | 从方块指向目标的位置差 |

我的理解：PPO 策略每一步都会读入这 42 个状态量。它并不是“看视频”操作，而是直接根据机器人、方块和目标点的数值状态决定下一步动作。

进一步的源码审计表明，这 42 维并不都是现实中可直接读取的传感量：`qpos/qvel` 是原始 proprioception，`tcp_pose` 是运动学派生 proprioception，`goal_pos` 是现实接口尚待定义的任务输入，`is_grasped` 是 privileged-like 接触判定，而物体位姿及两个相对位置是 privileged/perception-dependent state。因此当前实验应称为 privileged state baseline。逐字段索引、源码位置、版本哈希及运行时验证限制见 [`notes/05_observation_audit.md`](05_observation_audit.md)。

## Action

本实验使用 `control_mode="pd_joint_delta_pos"`。实测 action space：

```text
Box(-1.0, 1.0, (8,), float32)
```

| 维度 | 含义 |
|---|---|
| 0～6 | 控制 Panda 机械臂 7 个关节的相对位置变化。归一化动作范围为 `[-1, 1]`，控制器内部对应每步约 `[-0.1, 0.1]` 的关节目标增量 |
| 7 | 控制两指夹爪的开合；两个手指通过 mimic controller 联动 |

“delta position”表示策略输出的不是关节最终要到达的绝对位置，而是相对当前位置改变多少。PD 控制器再把目标位置误差转换成作用于关节的控制量。

## Reward

本次 PPO 使用 `normalized_dense` reward。源码中的原始 dense reward 由几个阶段组成：

1. TCP 越接近方块，reaching reward 越高；
2. 抓住方块后增加抓取奖励；
3. 抓住方块时，方块越接近目标点，place reward 越高；
4. 方块到达目标附近后，机器人越静止，static reward 越高；
5. 满足成功条件时，原始 reward 直接设为 5；
6. normalized dense reward 再将原始 reward 除以 5。

因此：

- 靠近物体时：reward 通常逐渐增加；
- 抓起物体时：获得额外的抓取奖励；
- 搬向目标时：方块越接近目标，reward 越高；
- 成功时：归一化后的单步 reward 为 1；
- 失败时：reward 不一定为 0。即使最终没成功，只要做出了靠近或抓取等部分正确动作，也可能获得正奖励。

我的理解：PPO 直接优化的是一个 episode 中累计 reward 的期望值；任务 success rate 是用来判断它是否真正完成任务的指标。奖励函数是学习信号，成功条件是最终判据，两者不能完全混为一谈。

## Success Condition

源码中的成功条件为：

```text
方块中心到目标点的距离 <= 0.025 m
并且
机器人关节速度满足 is_static(0.2)
```

也就是方块距离目标不超过 2.5 cm，同时机器人足够静止。仅仅暂时把方块经过目标位置不一定算作 episode 结束时成功。

评估日志中的两个指标含义：

- `success_once`：一个 episode 内是否至少有一个时刻满足过成功条件；
- `success_at_end`：episode 最后一步是否仍然满足成功条件。

## 第一次运行遇到的问题

- 一开始只知道“复制命令运行”，不理解 ManiSkill、PPO、reward、seed 和 checkpoint 之间的关系。
- 评估时终端长时间显示 `Evaluating`，误以为程序卡死；实际上模拟器正在运行 episode。
- 曾把参数写成 `envid`，后来确认正确写法是 `--env-id`。

## 视频

正式训练阶段评估视频位于：

```text
runs/pickcube_ppo_s0_10m/videos/
```

当前共有 `0.mp4`～`7.mp4` 八段视频，对应训练过程中依次进行的八次阶段评估。已选取 `0.mp4`、`2.mp4` 和 `7.mp4` 分析早期待机、中期抓取抬起和后期偶发掉落，并将阶段指标最好的 `6.mp4` 定为最终 Demo。
