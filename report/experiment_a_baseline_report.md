# 基于 ManiSkill 的 PickCube 机器人操作任务 PPO Baseline 复现与分析

> 报告日期：2026-07-26
> 作者：ymt200120

## 摘要

本项目使用 ManiSkill 3.0.1 提供的 `PickCube-v1` 仿真环境和官方 PPO baseline，训练 Franka Panda 机械臂将随机位置的方块移动到随机目标位置。实验采用42维数值状态作为 observation，使用8维 `pd_joint_delta_pos` 动作控制机械臂七个关节和夹爪，在1024个并行环境中完成实际9,984,000个环境步的训练。随后对初始、中期和最终 checkpoint 分别进行20回合独立评估。`success_at_end` 从0%提高到35%，最终达到100%；平均 episode return 从3.388提高到27.663和40.173。

在相同配置下进一步完成 training seed 0、1、2 三次独立训练，并以 evaluation seed 0 对每个最终 checkpoint 评估20回合。三个 seed 的 `success_at_end` 分别为100%、100%和95%，共成功59/60回合；seed 间均值为98.33% ± 2.89%，平均 episode return 为39.611 ± 0.920。

本报告不仅记录运行结果，也沿着官方 `ppo.py` 源码梳理状态输入、策略网络、动作采样、奖励、优势估计和 PPO 参数更新之间的关系。该项目的定位是“官方 baseline 的可复现闭环和代码级理解”，不是原创算法工作。它的主要价值在于建立机器人强化学习实验的基本方法，并通过三训练 seed 与单回合轨迹诊断补充基本稳定性和行为证据；下一步仍需定位 seed 2 的失败回合并开展更有控制变量的对比实验。

## 1. 项目目标与范围

本项目的目标是跑通一个最小机器人强化学习闭环：

```text
理解任务 → 配置环境 → 训练策略 → 保存 checkpoint
→ 独立评估 → 绘制曲线 → 分析行为与失败案例
```

具体目标包括：

1. 理解 ManiSkill 中 observation、action、reward、episode 和 success 的含义；
2. 使用官方 PPO 实现完成 `PickCube-v1` 的 state-based baseline；
3. 保存训练日志、checkpoint、TensorBoard 曲线和评估视频；
4. 比较训练不同阶段的策略表现；
5. 从源码解释“机械臂为什么会逐渐学会抓取和放置”。

本项目没有从零实现 PPO，也没有修改网络、奖励函数或优化算法。因此，它不能被描述为“提出了新算法”，更准确的描述是“复现并分析了 ManiSkill PickCube PPO baseline”。

## 2. ManiSkill 与 PickCube 任务

### 2.1 ManiSkill 在本实验中的作用

ManiSkill 不是 PPO，也不是一个自动帮机器人解决问题的“智能模型”。在本实验中，ManiSkill 负责提供：

- Panda 机械臂、夹爪、方块、目标点和物理仿真；
- 每一步的状态 observation；
- 动作 action 的执行接口；
- reward、success、episode 截断等反馈；
- GPU 并行环境和视频记录工具。

PPO 则是使用这些交互数据更新神经网络参数的学习算法。二者的关系可以概括为：ManiSkill 提供“题目和反馈”，PPO 根据反馈学习“如何做题”。

### 2.2 任务与成功条件

每个 episode 最多运行50步。方块初始位置和目标位置都会随机变化，策略不能只背诵一条固定轨迹。

源码将成功定义为同时满足：

1. 方块中心与目标点的三维欧氏距离不超过0.025 m；
2. 机器人满足 `is_static(0.2)`，即关节运动足够小。

因此，方块从相机视角看起来与绿色目标重合，并不必然等于成功。二维图像会丢失深度信息，而且画面不能直接说明机器人是否满足静止条件。

### 2.3 Observation：策略看到了什么

本实验使用 `obs_mode="state"`，单个环境的 observation 是42维向量：

| 组成 | 维度 | 含义 |
|---|---:|---|
| `agent.qpos` | 9 | 7个机械臂关节和2个夹爪关节的位置 |
| `agent.qvel` | 9 | 对应关节速度 |
| `is_grasped` | 1 | 是否抓住方块 |
| `tcp_pose` | 7 | 夹爪工具中心点的位置与姿态 |
| `goal_pos` | 3 | 目标点三维位置 |
| `obj_pose` | 7 | 方块位置与姿态 |
| `tcp_to_obj_pos` | 3 | TCP 到方块的位置差 |
| `obj_to_goal_pos` | 3 | 方块到目标的位置差 |

这意味着本实验不是让策略“看摄像头图像”。神经网络直接读取仿真器给出的数值状态，这也是 state baseline 能较快学会任务的重要原因。

### 2.4 Action：策略控制了什么

动作空间为

```text
Box(-1.0, 1.0, (8,), float32)
```

前7维控制 Panda 七个机械臂关节的相对位置变化，第8维控制两指夹爪开合。`pd_joint_delta_pos` 中的 `delta` 表示输出的是相对当前位置的关节目标增量，而不是完整的末端运动轨迹。

策略网络输出的动作在送入环境前会被裁剪到 $[-1,1]$。Panda 控制器再把归一化动作映射为关节目标变化，并利用 PD 控制执行。也就是说，PPO 不直接计算电机电流或力矩，而是在更高一层给出关节位置增量。

### 2.5 Reward：学习信号如何设计

PickCube 使用 shaped dense reward。设 TCP 到方块的距离为 $d_{\text{reach}}$，方块到目标的距离为 $d_{\text{place}}$，机械臂关节速度向量为 $\mathbf{v}$。源码中的主要奖励项可以概括为：

$$
r_{\text{reach}}=1-\tanh(5d_{\text{reach}}),
$$

$$
r_{\text{place}}=1-\tanh(5d_{\text{place}}),
$$

$$
r_{\text{static}}=1-\tanh(5\lVert\mathbf{v}\rVert_2).
$$

原始 dense reward 为

$$
r_{\text{dense}}
=r_{\text{reach}}
+\mathbb{I}_{\text{grasp}}
+\mathbb{I}_{\text{grasp}}r_{\text{place}}
+\mathbb{I}_{\text{placed}}r_{\text{static}}.
$$

若满足完整成功条件，源码直接令 $r_{\text{dense}}=5$；本实验使用 normalized dense reward：

$$
r_t=\frac{r_{\text{dense}}}{5}.
$$

这个奖励设计给出了阶段性方向：先靠近，再抓取，再搬向目标，最后保持静止。我们没有手工告诉机械臂“先向左移动多少、再闭合夹爪”，但奖励函数为学习过程提供了偏好。因此，更准确地说，策略的具体动作由网络学出，而任务分解的线索部分来自 reward shaping。

## 3. PPO 方法与官方代码执行流程

### 3.1 强化学习目标

策略记为 $\pi_\theta(a_t\mid s_t)$，其中 $s_t$ 是42维状态，$a_t$ 是8维动作，$\theta$ 是 actor 网络参数。PPO 希望最大化折扣累计奖励的期望：

$$
J(\theta)=\mathbb{E}_{\pi_\theta}
\left[\sum_{t=0}^{T-1}\gamma^t r_t\right].
$$

本实验中折扣因子 $\gamma=0.8$。这不表示只关心眼前一步，而是越远的奖励权重越低。

### 3.2 Actor 与 Critic 网络

官方代码中的 `Agent` 同时包含 actor 和 critic，但二者是两套独立的多层感知机。

Actor 结构为：

```text
42维 observation
→ Linear(42, 256) + Tanh
→ Linear(256, 256) + Tanh
→ Linear(256, 256) + Tanh
→ Linear(256, 8)
→ 8维动作均值
```

Critic 结构为：

```text
42维 observation
→ Linear(42, 256) + Tanh
→ Linear(256, 256) + Tanh
→ Linear(256, 256) + Tanh
→ Linear(256, 1)
→ 状态价值 V(s)
```

Actor 最后一层输出高斯分布的均值 $\boldsymbol{\mu}_\theta(s)$。代码还维护一个可训练的8维 `actor_logstd`，得到标准差

$$
\boldsymbol{\sigma}=\exp(\text{actor\_logstd}).
$$

训练时，动作从高斯分布中采样：

$$
a_t\sim\mathcal{N}
\left(\boldsymbol{\mu}_\theta(s_t),
\operatorname{diag}(\boldsymbol{\sigma}^2)\right).
$$

随机采样使策略能够探索不同动作。评估时使用 `deterministic=True`，直接采用均值动作 $a_t=\boldsymbol{\mu}_\theta(s_t)$，所以评估视频通常比训练采样更稳定。

Critic 输出 $V_\phi(s_t)$，估计“从当前状态继续执行策略，未来大概能得到多少累计奖励”。它不直接控制机械臂，而是帮助判断某次动作结果比预期好还是差。

### 3.3 一次 iteration 中代码做了什么

本次设置有1024个并行环境，每个环境连续采样50步。因此每次 iteration 收集：

$$
1024\times 50=51{,}200
$$

条状态转移。代码为这些数据预先分配 `obs`、`actions`、`logprobs`、`rewards`、`dones` 和 `values` 张量。

一次 iteration 可以写成下面的伪代码：

```text
1. 用当前 actor 在1024个环境中各运行50步
2. 保存 observation、action、旧策略 log probability、reward 和 critic value
3. 根据 reward 与 value 反向计算 advantage 和 return
4. 将51,200条数据打乱，分成32个 minibatch
5. 对同一批数据做8轮 PPO 更新
6. 定期用确定性动作评估、保存 checkpoint 和视频
```

这里的“195 iterations”不是195个 episode。训练中许多 episode 在1024个环境里并行发生；iteration 是一次“收集一批经验并更新网络”的外层循环。

### 3.4 Advantage 与 GAE

Critic 的一步时序差分误差为

$$
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t).
$$

如果实际得到的 reward 加上下一个状态价值高于原先预测，那么 $\delta_t$ 为正，说明这一步比预期更好。代码使用 GAE，取 $\lambda=0.9$，递推计算：

$$
A_t=\delta_t+\gamma\lambda(1-d_{t+1})A_{t+1},
$$

其中 $d_{t+1}$ 表示 episode 是否结束。return 则为

$$
R_t=A_t+V(s_t).
$$

Actor 使用 advantage 判断动作应该被鼓励还是抑制；critic 使用 return 作为价值回归目标。

### 3.5 PPO 为什么要 clip

同一批动作是旧策略 $\pi_{\theta_{\text{old}}}$ 采样得到的。更新后，新旧策略对动作的概率比为

$$
r_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}.
$$

PPO 的 clipped surrogate objective 为

$$
L^{\text{clip}}(\theta)=
\mathbb{E}_t\left[
\min\left(
 r_t(\theta)A_t,
 \operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t
\right)
\right],
$$

本实验中 $\epsilon=0.2$。直观上，如果某次更新想让动作概率一次改变太多，clip 会限制这部分收益。它不能保证每次训练都稳定，但能降低策略一步更新过猛、破坏已有行为的风险。

Critic 使用均方误差：

$$
L_V=\frac{1}{2}\left(V_\phi(s_t)-R_t\right)^2.
$$

代码实际最小化的总 loss 为

$$
L=L_{\text{policy}}-c_HH+c_VL_V,
$$

其中 value coefficient $c_V=0.5$，entropy coefficient $c_H=0$。梯度范数被限制为0.5，并设置 target KL 为0.1，防止更新幅度过大。

### 3.6 “我们到底给了它什么策略”

我们没有提供一条写死的抓取策略，例如“末端向方块移动10 cm，然后闭合夹爪”。实际提供的是：

- 状态表示：机器人、方块和目标的位置与速度；
- 动作接口：七个关节增量和夹爪开合；
- 奖励函数：靠近、抓住、移向目标、静止和成功；
- 策略模型：三层256单元的 actor 神经网络；
- 学习规则：GAE、PPO clip、Adam 和超参数；
- 大量并行试错机会：接近一千万环境步。

“抓取—抬起—放置”这套具体行为最终存储在 actor 网络的权重中，而不是某个可读的 `if cube_left: move_left()` 规则里。这也是神经网络策略仍具有黑箱性的原因。我们可以追踪输入、输出和学习公式，却很难把几十万个权重完整翻译成人类规则。

## 4. 实验设置

### 4.1 硬件与软件

| 项目 | 信息 |
|---|---|
| CPU | Intel Core Ultra 5 225H，14核 |
| RAM | 30 GiB 可用系统内存 |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER，16 GB |
| OS | Ubuntu 24.04.4 LTS |
| Python | 3.11.15 |
| PyTorch | 2.13.0+cu130 |
| ManiSkill | 3.0.1 |
| CUDA | PyTorch CUDA runtime 13.0；驱动显示最高支持13.2 |

训练峰值显存当时未记录，因此不使用训练结束后的空闲显存冒充训练数据。

### 4.2 训练配置

| 参数 | 值 |
|---|---:|
| `num_envs` | 1024 |
| `num_steps` | 50 |
| batch size | 51,200 |
| `num_minibatches` | 32 |
| minibatch size | 1,600 |
| `update_epochs` | 8 |
| learning rate | $3\times10^{-4}$ |
| $\gamma$ | 0.8 |
| GAE $\lambda$ | 0.9 |
| clip coefficient $\epsilon$ | 0.2 |
| value coefficient | 0.5 |
| max gradient norm | 0.5 |
| target KL | 0.1 |
| training seed | 0 |
| planned timesteps | 10,000,000 |
| actual timesteps | 9,984,000 |
| iterations | 195 |

实际步数由整数 iteration 决定：

$$
\begin{aligned}
N_{\text{batch}}&=1024\times50=51{,}200,\\
N_{\text{iter}}&=\left\lfloor\frac{10{,}000{,}000}{51{,}200}\right\rfloor=195,\\
N_{\text{actual}}&=195\times51{,}200=9{,}984{,}000.
\end{aligned}
$$

从第一个 checkpoint 到 final checkpoint 的文件时间相差约7分11秒，可作为训练主体耗时的粗略估计，但不包含启动和之后的独立评估。

### 4.3 Checkpoint 对比设计

从同一次 seed 0 训练中选择三个阶段：

- 初始：`ckpt_1.pt`，global step 为0；
- 中期：`ckpt_51.pt`，global step 为2,560,000；
- 最终：`final_ckpt.pt`，实际训练9,984,000步。

每个 checkpoint 使用相同的 evaluation seed 0、一个并行评估环境和1000个评估步。每个 PickCube episode 为50步，因此每组得到20个 episodes。

该 checkpoint 对比设计回答“同一次训练中策略是否逐渐学会任务”。为检验训练随机性，另以完全相同配置从头训练 seed 1 和2，并与 seed 0 使用相同 evaluation seed 0、相同20回合评估设置比较。

### 4.4 多训练 seed 设计

三次训练只改变 training seed，其余环境、网络、超参数、总步数和评估设置保持一致。每个 seed 实际训练9,984,000步；三个最终 checkpoint 共评估60回合。该设计可以提供基本的跨 seed 稳定性证据，但3个训练 seed 与每个 seed 20回合仍不足以支持普遍性结论。

## 5. 实验结果

### 5.1 训练曲线

![PickCube PPO evaluation curves](../results/experiment_a/curves/pickcube_ppo_s0_10m_eval_curves.png)

训练内评估每25 iterations 进行一次，每次只有8个 episodes。成功率在0步时为0，1.28M步时开始出现成功，3.84M步时首次达到8/8成功。之后总体保持较高水平，但8.96M步出现 `success_at_end=0.875`。由于8回合中一个回合就对应0.125，不能把单点下降直接解释成明显退化。

### 5.2 独立评估结果

| 阶段 | 训练步数 | `success_once` | `success_at_end` | 平均 episode return | 平均每步 reward |
|---|---:|---:|---:|---:|---:|
| 初始 | 0 | 0% | 0% | 3.388 | 0.068 |
| 中期 | 2,560,000 | 45% | 35% | 27.663 | 0.553 |
| 最终 | 9,984,000 | 100% | 100% | 40.173 | 0.803 |

结果显示，成功率和累计 reward 随训练步数总体提高。中期 `success_once` 高于 `success_at_end`，说明部分 episode 曾经满足成功条件，却没有把状态保持到最后。

### 5.3 多训练 seed 结果

| Training seed | `success_once` | `success_at_end` | 成功回合 | 平均 episode return | 平均每步 reward |
|---:|---:|---:|---:|---:|---:|
| 0 | 100% | 100% | 20/20 | 40.173 | 0.803 |
| 1 | 100% | 100% | 20/20 | 40.109 | 0.802 |
| 2 | 95% | 95% | 19/20 | 38.549 | 0.771 |
| 三 seed 均值 | 98.33% | 98.33% | 59/60 | 39.611 | 0.792 |
| seed 间样本标准差 | 2.89% | 2.89% | — | 0.920 | 0.018 |

seed 0 和1均在20回合中全部成功；seed 2 出现1个失败回合。三次训练总体表现接近，支持当前配置在这三个训练 seed 下具有较好稳定性；但不能将59/60推广为所有随机初始化、初始状态或其他任务上的成功率。

完整数据见 `results/experiment_a/tables/pickcube_ppo_multiseed_summary.csv`。

### 5.4 Demo

[查看 PickCube PPO Demo](../results/experiment_a/videos/pickcube_ppo_seed0_demo.mp4)

Demo 来自7.68M步的 `ckpt_151` 阶段评估。该次8/8 episodes 成功，平均 episode return 为41.192，是训练阶段评估中最高的一次。最终 checkpoint 的100%结果来自另外的20回合数值评估，二者不混为同一组数据。

## 6. 行为与失败分析

### 6.1 初始策略：没有形成有效动作

`0.mp4` 中机械臂基本处于待机状态，没有明显接近或抓取行为。初始 checkpoint 的20回合评估全部失败，平均 return 只有3.388。这说明随机初始化附近的 actor 输出还没有形成持续获得奖励的动作模式。

### 6.2 中期策略：先学会子技能

`2.mp4` 中8个画面都能抓住方块并竖直向上抬起，说明策略已经学会了“接近—抓取—抬起”这一子技能。其中3个画面从相机视角看方块与绿色目标标记重合，但训练内指标只判定2/8成功。

这个差异说明视频观察和 success 指标回答的是不同问题：人眼看到的是三维场景的二维投影；环境使用的是精确三维距离和机器人静止判据。第三个画面可能仍有深度差，也可能未满足静止条件。当前视频无法区分两种原因，因此报告保留观察事实，但定量结论以环境返回的 `success` 为准。

### 6.3 后期策略：总体稳定但仍有偶发失败

`7.mp4` 中动作整体平稳、直接，没有明显抖动和多余动作。8个画面中有1个在快结束时掉落。该阶段日志为 `success_once=1.0`、`success_at_end=0.875`，正好表示8个回合都曾成功，其中1个没有维持到结束。

仅凭视频不能进一步断言掉落由夹爪力度、接触扰动还是后续 action 引起。若要定位原因，需要额外记录逐步 action、夹爪状态、方块位置、目标距离和 reward 各分量。

## 7. 对项目含金量与“黑箱感”的反思

### 7.1 为什么一个下午能跑完

本次实验完成得快，主要因为：

- ManiSkill 已经提供成熟的任务、物理仿真和 GPU 并行环境；
- 官方仓库已经实现 PPO、网络结构、日志、评估和 checkpoint；
- state observation 直接提供低维精确状态，比从图像学习容易；
- 4070 Ti SUPER 能同时运行1024个 GPU 并行环境。

因此，“一个下午跑出100%成功率”主要证明环境、代码和硬件链路工作正常，不代表一个下午内掌握了强化学习，也不代表完成了原创研究。这不是实验失败，而是 baseline 的正常定位。

### 7.2 本次真正完成了什么

本项目已经完成：

- 可复现的环境与训练配置；
- 训练、checkpoint、独立评估、曲线和视频闭环；
- 从0步到2.56M步再到最终模型的定量比较；
- 对二维视觉重合与三维 success 判据不一致的分析；
- 对官方 PPO 数据流和主要公式的源码对应；
- 完全同配置的 training seed 0、1、2 独立训练与统一评估；
- seed 0 单回合状态—动作—value—reward 轨迹记录。

但目前仍不足以证明：

- 能独立实现 PPO；
- 能从零设计 reward 或网络；
- 仅凭3个训练 seed 就能证明更广泛的稳定性；
- 能处理 RGB/RGB-D 或真实机器人；
- 能提出新的科学结论。

### 7.3 如何从“会运行”走向“真正理解”

本项目已完成 seed 0 单回合轨迹记录和三训练 seed 对比。下一阶段最有价值的工作是：

1. **seed 2 失败回合诊断**：保存失败 episode 的逐步 action、抓取状态、两个距离、静止判据和 reward 分量，定位失败发生在接近、抓取、搬运还是保持阶段。
2. **小型消融实验**：在理解源码后，只改变一个因素，例如比较 deterministic 与 stochastic evaluation，或记录移除某个奖励分量后的现象。每次只改一个变量，才能得到可解释结论。

这些工作不需要把项目扩张到 ROS2、IsaacLab 或 VLA，却能更直接地深化失败分析和实验设计能力。

## 8. 结论

本项目使用 ManiSkill 官方 PPO baseline 完成了 PickCube state-based 策略训练。seed 0 的阶段对比显示，策略从初始待机发展到抓取、搬运并稳定保持；最终20回合评估达到100%的 `success_at_end`。在完全相同配置下补充的 training seed 1、2 最终成功率分别为100%和95%，三 seed 共成功59/60回合，平均 `success_at_end` 为98.33% ± 2.89%。训练曲线、checkpoint 对比、阶段视频、多 seed 评估和单回合轨迹共同展示了策略行为的形成与有限随机性。

更重要的是，源码分析表明机械臂并没有被手工写入一条固定抓取轨迹。我们提供了状态、动作、shaped reward、actor/critic 网络和 PPO 更新规则；网络通过大量并行交互调整权重，最终形成动作策略。当前工作仍是复现而非原创研究，但已经建立了包含源码理解、轨迹诊断和基本多 seed 验证的可靠基线；下一步应优先分析 seed 2 的失败回合，而不是夸大有限样本下的稳定性。

## 参考资料与代码位置

1. ManiSkill 项目：<https://github.com/haosulab/ManiSkill>
2. John Schulman et al., *Proximal Policy Optimization Algorithms*, 2017：<https://arxiv.org/abs/1707.06347>
3. 本地 PPO 源码：`$MANISKILL_REPO/examples/baselines/ppo/ppo.py`
4. PickCube 任务与奖励源码：`<MANISKILL_REPO>/mani_skill/envs/tasks/tabletop/pick_cube.py`
5. Panda 控制器源码：`<MANISKILL_REPO>/mani_skill/agents/robots/panda/panda.py`
