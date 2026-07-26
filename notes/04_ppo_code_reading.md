# PPO 源码思维导图与主动练习

> 项目：ManiSkill `PickCube-v1` 官方 PPO baseline  
> 对应源码：`source_code/ManiSkill-main/examples/baselines/ppo/ppo.py`  
> 学习目标：能解释、能定位、能做小型诊断；当前不要求脱离参考资料从零实现 PPO。

## 0. 这份文档应该怎么用

不要从头到尾读一遍就算完成。每次只学习一层：

1. 阅读“这一层解决什么问题”；
2. 对照真实代码；
3. 合上文档，用自己的话复述；
4. 在纸上补画这一层；
5. 完成自测后再进入下一层。

第一次学习只要求记住粗体概念和数据流，不要求背公式、行号或 PyTorch 语法。

### 掌握程度目标

| 层次 | 能力 | 本项目要求 |
|---|---|---|
| 会运行 | 能训练、评估和加载 checkpoint | 已完成 |
| 会解释 | 能说明组件的输入、输出和作用 | 本文的主要目标 |
| 会分析和小改 | 能定位代码、记录中间量、解释结果 | 下一阶段目标 |
| 会独立实现 | 能从零写出 PPO | 当前不要求 |

---

## 1. 总地图：PPO 如何让机械臂学会 PickCube

### 1.1 洋葱式概念地图

```text
PPO 如何让机械臂学会 PickCube？
├── 第一层：任务世界
│   ├── ManiSkill 环境
│   ├── Observation
│   ├── Action
│   ├── Reward
│   └── Success
├── 第二层：决策与评价
│   ├── Actor
│   ├── 动作分布
│   └── Critic
├── 第三层：收集经验
│   ├── Rollout
│   ├── Log probability
│   ├── Value
│   └── Batch
├── 第四层：评价动作
│   ├── TD error
│   ├── Advantage
│   ├── GAE
│   └── Return
├── 第五层：构造训练目标
│   ├── Probability ratio
│   ├── Policy loss
│   ├── Value loss
│   └── PPO clipping
├── 第六层：修改网络
│   ├── Gradient
│   ├── backward
│   └── Adam optimizer
└── 第七层：检验与保存
    ├── Evaluation
    ├── Checkpoint
    ├── Metrics
    └── Seed
```

### 1.2 数据流图

```mermaid
flowchart TD
    E[ManiSkill 当前状态 s_t] --> A[Actor]
    E --> C[Critic]
    A --> D[动作分布]
    D --> X[采样动作 a_t]
    X --> M[ManiSkill 执行动作]
    M --> R[reward r_t]
    M --> N[下一状态 s_t+1]
    C --> V[价值估计 V s_t]
    R --> G[GAE / Advantage / Return]
    N --> G
    V --> G
    D --> P[旧动作 log probability]
    P --> L[PPO Policy Loss]
    G --> L
    G --> VL[Critic Value Loss]
    L --> T[总 Loss]
    VL --> T
    T --> B[loss.backward 计算梯度]
    B --> O[Adam optimizer 修改参数]
    O --> A
    O --> C
```

如果 VS Code 当前不能显示 Mermaid，使用上面的文本地图即可，不需要为了看图临时折腾插件。

### 1.3 七个核心组件速查

| 组件 | 输入 | 输出 | 主要作用 | `ppo.py` |
|---|---|---|---|---:|
| ManiSkill 环境 | 8 维动作 | 新状态、reward、结束信息 | 提供机器人任务和物理反馈 | 194–214、321–323 |
| Actor | 42 维状态 | 8 维动作分布 | 决定下一小步动作 | 133–161 |
| Critic | 42 维状态 | 1 个 value | 估计未来折扣累计回报 | 124–145 |
| Rollout | 当前策略与环境 | 一批交互数据 | 收集训练材料 | 247–253、308–332 |
| GAE | reward、value、done | advantage、return | 判断动作比预期好多少 | 333–374 |
| PPO loss | 新旧 logprob、advantage、return | 一个总 loss | 把训练目标写成可求导的数 | 395–433 |
| Optimizer | 参数梯度 | 更新后的参数 | 真正修改 Actor 和 Critic | 245、435–438 |

---

## 2. 第一层：ManiSkill 任务世界

### 这一层解决什么问题

强化学习算法必须知道：

- 当前是什么状态；
- 可以做什么动作；
- 动作以后发生了什么；
- 结果有多好；
- 任务是否成功。

ManiSkill 在本项目中提供了这些接口和物理仿真。PPO 本身不负责模拟机械臂。

### 2.1 Observation：策略看到了什么

本项目使用 `obs_mode="state"`，每个环境提供 42 维状态：

| 字段 | 维度 | 含义 |
|---|---:|---|
| `agent.qpos` | 9 | 7 个机械臂关节和 2 个夹爪关节的位置 |
| `agent.qvel` | 9 | 对应关节速度 |
| `extra.is_grasped` | 1 | 是否抓住方块 |
| `extra.tcp_pose` | 7 | TCP 位置与姿态 |
| `extra.goal_pos` | 3 | 目标三维位置 |
| `extra.obj_pose` | 7 | 方块位置与姿态 |
| `extra.tcp_to_obj_pos` | 3 | TCP 到方块的位置差 |
| `extra.obj_to_goal_pos` | 3 | 方块到目标的位置差 |

维度检查：

$$
9+9+1+7+3+7+3+3=42
$$

这不是现实世界的全部物理信息，而是任务提供给策略的关键状态摘要。策略没有使用 RGB 图像。

### 2.2 Action：策略能做什么

动作空间是 8 维连续向量：

- 0～6 维：Panda 七个关节的相对目标位置变化；
- 第 7 维：夹爪开合；
- 归一化范围：`[-1, 1]`；
- 控制模式：`pd_joint_delta_pos`。

Actor 不直接输出电压或力矩，也不一次输出完整轨迹。它每一步只决定一个小动作，执行后再读取新状态。

### 2.3 Reward 与 Success

- **Reward** 是连续学习信号：靠近、抓住、搬向目标、保持静止都会影响 reward。
- **Success** 是最终任务判据：方块距目标不超过 2.5 cm，并且机器人足够静止。

PPO 优化期望折扣累计 reward，评估时使用 success 判断是否完成任务。二者相关，但不是同一个量。

### 第一层自测

不看上文回答：

1. ManiSkill 和 PPO 分别负责什么？
2. 为什么这个项目不是视觉策略？
3. 8 维动作是不是八个电机的直接力矩？
4. 为什么 reward 很高仍可能 `success=false`？

---

## 3. 第二层：Actor、动作分布与 Critic

### 这一层解决什么问题

- Actor：在当前状态下，下一步应该怎么动？
- Critic：从当前状态继续行动，未来大概能获得多少累计回报？

### 3.1 Actor 网络

本项目的 Actor 主体为：

```text
42 → 256 → Tanh → 256 → Tanh → 256 → Tanh → 8
```

数学上可以概括为：

$$
\begin{aligned}
h_1 &= \tanh(W_1s+b_1),\\
h_2 &= \tanh(W_2h_1+b_2),\\
h_3 &= \tanh(W_3h_2+b_3),\\
\mu &= W_4h_3+b_4.
\end{aligned}
$$

$\mu$ 是 8 维动作均值。Actor 还保存可学习的 `actor_logstd`，用均值和标准差构造正态分布：

$$
\pi_\theta(a\mid s)=\mathcal N(\mu_\theta(s),\sigma_\theta)
$$

- 训练时：从分布中采样，保留探索；
- 评估时：使用动作均值，得到确定性动作。

Actor 约有 14.5 万个可学习参数。三层网络不是“思考三次”，而是对大量权重进行矩阵运算和非线性变换。

### 3.2 Critic 网络

Critic 结构为：

```text
42 → 256 → Tanh → 256 → Tanh → 256 → Tanh → 1
```

最后输出：

$$
V_\phi(s)
$$

它预测从状态 $s$ 出发、继续采用当前策略时，未来能够获得的折扣累计回报。Critic 不输出动作，也不直接控制机器人。

### 3.3 1024 个环境时的张量形状

```text
状态 x                 [1024, 42]
Actor 动作均值         [1024, 8]
采样动作 action        [1024, 8]
动作 log probability  [1024]
Critic value           [1024, 1]
```

8 个动作维度各有一个概率，源码用 `.sum(1)` 将它们相加为整个 8 维联合动作的 log probability。

### 第二层自测

1. Actor 为什么输出“动作分布”，而不只输出固定动作？
2. Critic 是预测下一步 reward，还是未来累计回报？
3. 为什么连续堆叠线性层而没有 `Tanh`，表达能力仍然有限？
4. Actor 能一次规划完整的 50 步抓取轨迹吗？

---

## 4. 第三层：Rollout 收集经验

### 这一层解决什么问题

网络最初不知道正确动作。它必须先在环境中行动，收集“状态—动作—反馈”数据，之后才能更新。

### 4.1 预先分配的数据

源码建立：

```python
obs
actions
logprobs
rewards
dones
values
```

本次正式实验的形状为：

| 数据 | 形状 | 含义 |
|---|---|---|
| `obs` | `[50, 1024, 42]` | 每步、每环境的状态 |
| `actions` | `[50, 1024, 8]` | 采样动作 |
| `logprobs` | `[50, 1024]` | 旧策略选择动作的 log probability |
| `rewards` | `[50, 1024]` | 环境奖励 |
| `dones` | `[50, 1024]` | episode 是否结束 |
| `values` | `[50, 1024]` | Critic 价值预测 |

### 4.2 每一个环境步

源码的核心顺序是：

```text
保存当前 observation
→ Actor 采样 action
→ 保存旧 logprob
→ Critic 预测 value
→ env.step(action)
→ 保存 reward 和 done
→ 进入下一状态
```

每次 iteration 收集：

$$
N_{\text{batch}}=1024\times50=51{,}200
$$

条状态转移。

### 4.3 闭环而不是完整轨迹

Actor 每一步都重新接收状态：

```text
s₀ → a₀ → s₁ → a₁ → s₂ → a₂ → …
```

所以它学习的是“当前状态到下一小步动作”的闭环策略，而不是一次生成完整抓取轨迹。

### 第三层自测

1. 一次 iteration 和一个 episode 是同一个概念吗？
2. 为什么必须保存旧 `logprob`？
3. `1024 × 50` 中两个数字分别表示什么？
4. Rollout 阶段为什么放在 `torch.no_grad()` 中？

---

## 5. 第四层：Value、Advantage、GAE 与 Return

### 这一层解决什么问题

Reward 只说明发生后的反馈，却没有直接告诉 Actor：

> 当前这个动作比原来预期的好多少？

Advantage 用来回答这个问题。

### 5.1 TD error

一步 TD error 为：

$$
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)
$$

- $\delta_t>0$：实际结果比 Critic 原先预期好；
- $\delta_t<0$：实际结果比预期差。

本实验使用 $\gamma=0.8$，未来越远的回报权重越低。

### 5.2 GAE

只看一步容易受偶然波动影响。GAE 将当前和后续的 TD error 组合：

$$
A_t=\delta_t+\gamma\lambda A_{t+1}
$$

本实验使用 $\lambda=0.9$。源码从时间末尾向前计算，是因为 $A_t$ 依赖后面的 $A_{t+1}$。

直觉上，GAE 把后续成功的信息适度传回更早的动作。例如最终抓住方块，之前正确的靠近动作也会得到正面评价。

### 5.3 Return

源码使用：

$$
R_t=A_t+V(s_t)
$$

其中：

- $A_t$ 主要训练 Actor；
- $R_t$ 作为 Critic 的学习目标。

不要混淆：

| 概念 | 问题 |
|---|---|
| reward | 当前一步得到了多少反馈？ |
| value | Critic 原先预计未来有多好？ |
| advantage | 实际表现比预期好多少？ |
| return | 根据实际数据形成的价值学习目标是多少？ |

### 第四层自测

1. Critic 预测为 2，实际估计回报为 3.5，advantage 大致为正还是负？
2. Advantage 为正是否代表动作一定完成了整个任务？
3. 为什么 GAE 要从后向前算？
4. Reward、advantage 和 return 是否是同一个数？

---

## 6. 第五层：PPO Loss 与 Clipping

### 这一层解决什么问题

PPO 没有标准答案动作。它只能根据 advantage 决定：

- 好动作以后更常出现；
- 坏动作以后更少出现；
- 但每次不能改变得太猛。

### 6.1 新旧动作概率之比

更新时，源码把 rollout 中的旧状态和旧动作重新送入当前网络，得到 `newlogprob`：

$$
\text{ratio}
=
\frac{\pi_{\text{new}}(a_t\mid s_t)}
{\pi_{\text{old}}(a_t\mid s_t)}
=
\exp(\log p_{\text{new}}-\log p_{\text{old}})
$$

- `ratio = 1`：概率没有变化；
- `ratio > 1`：新策略更倾向这个动作；
- `ratio < 1`：新策略更不倾向这个动作。

### 6.2 Policy loss

先忽略 clipping，可以把 Actor loss 理解为：

$$
L_{\text{policy}}=-A_t\cdot\text{ratio}
$$

由于优化器最小化 loss：

- $A_t>0$ 时，提高动作概率会让 loss 更小；
- $A_t<0$ 时，降低动作概率会让 loss 更小。

### 6.3 PPO clipping

本实验 `clip_coef=0.2`，限制 ratio 的有效变化范围：

$$
\operatorname{clip}(\text{ratio},0.8,1.2)
$$

源码计算未裁剪和裁剪后的两个 loss，并取更保守的结果。它不是禁止策略永远超过范围，而是不再奖励一次更新继续大幅偏离旧策略。

### 6.4 Value loss

Critic 的目标是让预测 $V(s_t)$ 接近 return：

$$
L_{\text{value}}
=
\frac12\left(V(s_t)-R_t\right)^2
$$

### 6.5 总 loss

源码组合为：

$$
L
=
L_{\text{policy}}
-c_{\text{ent}}H
+c_vL_{\text{value}}
$$

本次代码配置中：

- `ent_coef=0.0`；
- `vf_coef=0.5`；
- 因而 entropy 被记录，但在默认系数下不影响总 loss。

### 第五层自测

1. Advantage 为正时，PPO 希望动作概率上升还是下降？
2. `ratio=1.1` 表示什么？
3. PPO clipping 限制的是什么？
4. Actor loss 和 Critic loss 分别训练什么？

---

## 7. 第六层：Backward 与 Optimizer

### 这一层解决什么问题

Loss 只是一个数。网络需要知道约 28.8 万个 Agent 参数分别应该如何改变。

### 7.1 四行更新代码

```python
optimizer.zero_grad()
loss.backward()
clip_grad_norm_(...)
optimizer.step()
```

| 代码 | 作用 |
|---|---|
| `zero_grad()` | 清除上一轮累积的梯度 |
| `backward()` | 用链式法则计算 loss 对每个参数的梯度 |
| `clip_grad_norm_()` | 限制梯度整体大小，避免一步更新过猛 |
| `step()` | Adam 根据梯度真正修改参数 |

要特别记住：

> `backward()` 只计算修改方向；`optimizer.step()` 才真正修改参数。

### 7.2 Gradient

对某个参数 $w$：

$$
\frac{\partial L}{\partial w}
$$

表示参数发生微小变化时，loss 将怎样变化。最简单的梯度下降形式为：

$$
w_{\text{new}}
=
w_{\text{old}}
-\alpha\frac{\partial L}{\partial w}
$$

Adam 会利用梯度的一阶、二阶滑动统计调节每个参数的实际步长，但当前不要求推导 Adam。

### 7.3 本次实际更新规模

每个 iteration：

$$
\begin{aligned}
N_{\text{batch}} &= 51{,}200,\\
N_{\text{minibatch}} &= 51{,}200/32=1{,}600.
\end{aligned}
$$

正式命令设置 `update_epochs=8`，因此同一批数据最多被分成 32 个 minibatch、重复 8 轮：

$$
32\times8=256
$$

次 optimizer update。源码还设置 `target_kl=0.1`，如果新旧策略差异过大，可能提前结束该轮更新，所以不能只凭配置断言每次都完整执行 256 次。

### 第六层自测

1. Loss、gradient 和 optimizer 各是什么？
2. `backward()` 是否已经修改网络参数？
3. 为什么每轮开始需要 `zero_grad()`？
4. PPO clipping 和 gradient clipping 是同一件事吗？

---

## 8. 第七层：Iteration、Evaluation、Checkpoint 与 Seed

### 8.1 一次 iteration

一次 iteration 包含：

```text
用当前策略收集 51,200 条数据
→ 计算 advantage 和 return
→ 分 minibatch 更新 Actor/Critic
→ 进入下一次 iteration
```

本实验完成 195 iterations：

$$
195\times51{,}200=9{,}984{,}000
$$

个环境步。

### 8.2 Evaluation

评估时使用：

```python
agent.get_action(eval_obs, deterministic=True)
```

即直接使用动作均值，不进行训练时的随机采样。评估只测量策略表现，不调用 `backward()` 和 `optimizer.step()`。

### 8.3 Checkpoint

源码保存：

```python
torch.save(agent.state_dict(), model_path)
```

本脚本的 checkpoint 是 Actor、Critic 和动作标准差等模型参数的快照，不是包含 optimizer、iteration 和随机数状态的完整训练现场。

保存 checkpoint 不代表程序必须暂停；训练可以在保存后继续。

### 8.4 Seed

源码用同一个 seed 初始化 Python、NumPy、PyTorch 和环境随机过程。Seed 不是网络参数，而是伪随机数序列的起点，会间接影响：

- 网络初始化；
- 方块和目标位置；
- 训练时动作采样；
- 其他随机过程。

不同训练 seed 用于检验结果是否稳定，不是为了让成功率简单变得更高。

### 第七层自测

1. Iteration 和 episode 有什么区别？
2. 评估为什么使用 deterministic action？
3. 本脚本 checkpoint 为什么不一定能精确续训？
4. Seed 是网络参数本身吗？

---

## 9. 把一次 iteration 完整串起来

请沿箭头朗读一遍：

```text
1. 环境给出 1024 份状态                         ppo.py 258
2. Actor 产生动作分布并采样动作                  ppo.py 315
3. Critic 预测每个状态的 value                   ppo.py 315–316
4. 保存 observation/action/logprob/value          ppo.py 310–318
5. ManiSkill 执行动作并返回 reward、新状态        ppo.py 321–323
6. 每个环境连续重复 50 步                         ppo.py 308
7. 从后向前计算 advantage                         ppo.py 333–374
8. return = advantage + old value                 ppo.py 374
9. 展平为 51,200 条训练数据                       ppo.py 376–382
10. 打乱并切成 32 个 minibatch                    ppo.py 389–393
11. 计算旧动作在新策略下的 logprob 与 ratio       ppo.py 395–397
12. 计算 policy loss、value loss 和总 loss         ppo.py 412–433
13. backward 计算梯度，Adam 修改参数              ppo.py 435–438
14. 用更新后的策略进入下一次 iteration            ppo.py 272
```

### 一句话因果链

> Reward 不直接给出正确动作；GAE 把反馈转成 advantage，PPO loss 把 advantage 转成动作概率的训练方向，backward 把 loss 转成每个参数的梯度，optimizer 再真正修改 Actor 和 Critic。

---

## 10. 第一次主动回忆练习

请先关闭前文，只看本节。

### 10.1 空白流程

在纸上补全：

```text
Observation
    ↓
【          】输出动作分布
    ↓
Action
    ↓
【          】执行物理仿真
    ↓
Reward 与 Next Observation
    ↓
【          】估计状态价值
    ↓
GAE 计算【          】
    ↓
Policy Loss +【          】Loss
    ↓
【          】计算梯度
    ↓
【          】真正修改参数
```

### 10.2 用自己的话回答

不要追求术语完全准确，先写出自己的理解：

1. Actor 为什么不需要一次输出完整轨迹？
2. Critic 为什么能够帮助判断动作好坏？
3. Reward 为什么不能直接告诉网络正确动作？
4. Advantage 怎样连接 reward 和 Actor？
5. Loss 怎样连接 advantage 和网络参数？
6. Optimizer 与 loss 有什么区别？
7. 为什么 PPO 既要更新 Actor，也要更新 Critic？

### 10.3 代码定位练习

打开 `ppo.py`，不用记行号，尝试在 3 分钟内找出：

- [ ] Actor 网络定义
- [ ] Critic 网络定义
- [ ] 环境执行动作的位置
- [ ] Rollout 循环
- [ ] Advantage / GAE
- [ ] Policy loss
- [ ] Value loss
- [ ] `loss.backward()`
- [ ] `optimizer.step()`
- [ ] checkpoint 保存
- [ ] evaluation 使用确定性动作

---

## 11. 手绘思维导图任务

中心节点写：

```text
PPO 如何让 Panda 学会 PickCube？
```

第一圈只画七个主枝：

```text
任务世界
Actor/Critic
Rollout
Advantage/GAE
Loss/Clipping
Backward/Optimizer
Evaluation/Checkpoint/Seed
```

第二圈为每个主枝只补三个问题：

```text
输入是什么？
输出是什么？
为什么需要它？
```

第三圈再写本项目真实数字：

```text
42维状态
8维动作
1024个环境
50步 rollout
51,200 batch
32 minibatches
1,600 samples/minibatch
8 update epochs
195 iterations
9,984,000 timesteps
```

不要照着本文逐字抄。画完后与第 1 节对照，用另一种颜色补漏。

---

## 12. 当前掌握标准

### 联系老师前应达到

- [ ] 能在两分钟内口述完整数据流；
- [ ] 能解释 Actor、Critic、advantage、loss 和 optimizer；
- [ ] 能区分 reward 与 success、iteration 与 episode；
- [ ] 能在源码中定位主要模块；
- [ ] 能诚实说明这是官方 baseline 复现，不是独立实现 PPO；
- [ ] 能说明当前只有一次正式训练 seed；
- [ ] 能说明下一步诊断实验是什么。

### 当前不要求

- [ ] 背诵全部变量名和源码行号；
- [ ] 手算复杂 GAE 序列；
- [ ] 推导 Adam 的全部公式；
- [ ] 从零独立写出工程级 PPO；
- [ ] 阅读并掌握全部强化学习理论。

---

## 13. 下一步：把理解变成可观察证据

完成本文的主动回忆后，不立刻运行多 seed。下一项是编写单回合轨迹诊断脚本，逐步记录：

- timestep；
- 关键 observation；
- 8 维 action；
- Critic value；
- reward；
- 是否抓住方块；
- TCP 到方块距离；
- 方块到目标距离；
- success。

它要回答：

```text
机械臂第几步开始靠近？
什么时候闭合夹爪？
什么时候真正抓住？
移动到目标时 reward 怎样变化？
肉眼重合但未成功的回合，到底缺少距离还是静止条件？
```

这一步将把“我能解释组件”推进到“我能使用代码诊断策略行为”。

---

## 14. 自测参考答案

只有独立作答后再看。

### 第一层

1. ManiSkill 提供任务、物理仿真和交互接口；PPO 学习策略。
2. 输入是 42 维数值状态，不是 RGB/RGB-D 图像。
3. 不是；它们是归一化的关节相对目标位置和夹爪控制量，之后由 PD 控制器执行。
4. Reward 包含部分进展，success 要同时满足三维距离和静止条件。

### 第二层

1. 为训练时探索不同动作；评估时可使用均值得到稳定动作。
2. 未来折扣累计回报。
3. 多个线性变换仍可合并为一个线性变换；`Tanh` 提供非线性表达能力。
4. 不能；它每步输出下一小步，再根据新状态闭环调整。

### 第三层

1. 不是；iteration 是一批采样加若干轮网络更新，episode 是一次任务回合。
2. 更新时需要比较同一动作在新旧策略下的概率。
3. 1024 个并行环境，每个连续采样 50 步。
4. Rollout 只收集数据，不在每个环境步进行反向传播，可节省计算和显存。

### 第四层

1. 正。
2. 不一定；它只表示相对原先预期更好。
3. 当前 advantage 依赖后续 advantage。
4. 不是。

### 第五层

1. 上升。
2. 新策略选择旧动作的概率约为旧策略的 1.1 倍。
3. 一批数据上新策略相对旧策略的有效概率变化幅度。
4. Actor loss 调整动作概率；Critic loss 校准价值预测。

### 第六层

1. Loss 是训练目标的数学表达；gradient 是参数的局部修改方向；optimizer 根据梯度执行更新。
2. 没有。
3. PyTorch 默认累积梯度，必须先清除旧梯度。
4. 不是；前者限制策略概率变化，后者限制梯度大小。

### 第七层

1. Iteration 是采样和更新的外层循环；episode 是从重置到终止/截断的一次任务。
2. 减少随机采样干扰，测量当前平均策略的表现。
3. 它只保存模型 `state_dict`，没有保存 optimizer、iteration 和完整随机状态。
4. 不是；seed 是伪随机数序列的起点。

