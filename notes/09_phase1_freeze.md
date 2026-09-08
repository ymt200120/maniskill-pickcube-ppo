# PPO Phase I 冻结 — 2026-09-06

## 1. 冻结状态

截至 2026-09-06，PPO 观测研究冻结为 Phase I。冻结范围涵盖实验 A、B、C、
它们当前的评估 artifacts、当前文档以及冻结结果。这是阶段性冻结，不是宣称
视觉 PickCube PPO 已经被解决。

## 2. 冻结结果

以下数值已对照仓库权威 artifacts 核验：

| 实验 | 观测 | `success_at_end` | Return |
|---|---|---:|---:|
| A | 42 维 privileged state | 98.33% ± 2.89 pp | 39.611 ± 0.920 |
| B | RGB + 28 维 state | 13.33% ± 7.64 pp | 23.315 ± 0.988 |
| C | RGB-D + 28 维 state | 8.33% ± 2.89 pp | 23.017 ± 0.325 |

它们是来自 3 个训练 seed 的最终 checkpoint 描述性结果，不构成统计显著性、
广泛泛化或真机性能方面的声明。

## 3. Phase I 确立的事实

- 在冻结的实验 A 运行中，PPO 流水线能够在 privileged 仿真器状态下可靠地
  解决 PickCube。
- 在当前流水线下，移除 privileged 物体状态、依赖 RGB 感知会显著提高任务
  难度。
- 在冻结的 10M 步设置下，通过当前实验 C 的表征加入 depth，没有产生可观察
  到的成功率提升。
- 视觉 RL 引入了表征学习、优化和部分可观测性方面的问题，这些问题在
  privileged-state baseline 中不存在或被大幅削弱。

## 4. 已知局限 / 混杂因素

- 实验 A 使用 privileged 仿真器信息。
- B/C 仍接收干净的数值型 `goal_pos`。
- B/C 仅使用 3 个训练 seed。
- 最终定量评估每个 seed 使用 20 个已完成 episodes。
- B/C 仅在仿真中运行。
- 视觉策略使用简单的基于 NatureCNN 的编码器。
- 实验 C 使用简单的四通道 RGB-D 早期融合。
- depth 使用 `/1024.0` 归一化。
- 冻结实现中 B/C 的 target-KL early-stop 顺序不同：B 在 minibatch 优化器
  更新之前检查前向的 `approx_kl`，而 C 在完成该更新之后才应用停止判定。
  两者名义 `target_kl=0.1` 相同。
- C 用于该判定的 KL 值是在其 optimizer step 之前测量的；不对顺序差异与记录
  到的 KL spike、C 的低成功率或 B/C 性能差距之间做因果归因。
- B/C 的绝对视觉成功率较低，因此结论仍是探索性的。

## 5. 未检验假设 / 未来武器

以下每一项都是未检验的 Phase II 假设或候选方法，不是 Phase I 的发现。

### 训练 / 优化

- 更大的训练预算。
- 改进的收敛诊断。
- 统一的 target-KL 语义。

### Actor-Critic 表征

- 独立的 actor/critic 编码器。
- critic 对共享编码器施加 stop-gradient。
- 其他表征共享策略。

### 时序信息 / POMDP

- 帧堆叠（frame stacking）。
- RNN，包括 GRU 或 LSTM 策略。
- 更高级的时序建模。

### RGB-D 表征

- 改进的 depth 归一化或裁剪。
- RGB/depth 双编码器。
- 中期或后期融合。
- 点云表征。
- 体素或稀疏体素表征。

### 更广泛的策略算法

- SAC。
- DrQ 风格方法等视觉 off-policy RL。
- HIL-SERL。
- 模仿学习。
- Diffusion Policy。
- 其他机器人学习策略。

## 6. 长期工程目标

**在不恢复 privileged 物体状态输入的前提下，使 RGB 与 RGB-D 两类策略的
PickCube 最终成功率达到约 95% 或更高。越高越好。**

这是未来的工程/研究目标，不是 Phase I 的结果，也不必然是 PPO-only 的目标。
后续工作可以使用 PPO、SAC、视觉 RL、模仿学习、时序策略、改进表征或其他
方法。目标是可靠的视觉操作，而不是证明 PPO 必须达到 95%。

## 7. 续作起点

后续工作应从打了标签的 Phase I 冻结出发，而不是悄悄修改已冻结的 A/B/C
实验。
