# A/B/C 观测对比

本文冻结三项 PickCube 研究的解释边界。它是对
[`report/report.md`](../report/report.md) 完整报告的补充，不重新定义任何实验，
也不修改其 artifacts。

## 观测契约

所有实验均使用 `PickCube-v1`、`normalized_dense` reward 和
`pd_joint_delta_pos` 动作。关键区别在于进入 policy 的是什么：

| 实验 | Policy 观测 | 显式排除字段 | Encoder |
|---|---|---|---|
| A | 42 维 state：`qpos(9)`、`qvel(9)`、`is_grasped(1)`、`tcp_pose(7)`、`goal_pos(3)`、`obj_pose(7)`、`tcp_to_obj_pos(3)`、`obj_to_goal_pos(3)` | — | 独立的 actor/critic state MLP |
| B | RGB `128×128×3` `uint8` + 28 维 `qpos(9) + qvel(9) + tcp_pose(7) + goal_pos(3)` state | `is_grasped`、`obj_pose`、`tcp_to_obj_pos`、`obj_to_goal_pos` | NatureCNN → 256、state Linear → 256、拼接为 512、独立的 actor/critic heads |
| C | 在 B 基础上加 depth `128×128×1` `int16`（毫米） | 与 B 相同的四个字段 | 四通道 NatureCNN → 256、state Linear → 256、拼接为 512、独立的 actor/critic heads |

在 rollout 全程，B 以 `uint8` 存储 RGB，C 以 `int16` 存储 depth。网络用
`/255.0` 转换 RGB；C 用 `/1024.0` 转换 depth，然后拼接四个通道。B 和 C 的
视觉/state 特征主干在 actor 与 critic 之间共享，不采用非对称（asymmetric）
结构，也不使用任何预训练视觉权重。

在 B 和 C 中，`goal_pos` 是干净的三维任务输入。保留它是有意为之，但这意味着
这些实验不是完整的真机感知：它们不需要检测或估计目标，也不对标定、延迟、
遮挡或传感器噪声建模。

## A → B：存在混杂因素的变化

A 是 privileged state 参照。它在机器人状态之外，还向 policy 提供物体位姿、
物体与目标的相对向量，以及由仿真器派生的 `is_grasped` 标志。其 actor 和
critic 是处理 42 维向量的两个独立 MLP。

B 移除这些字段，让视觉编码器从 RGB 推断任务相关信息，只保留 28 维
proprioception/task state。网络结构也从独立的 state MLP 改为共享的
NatureCNN/state 融合主干加 actor/critic heads。因此 A→B 至少改变了：

1. 信息内容与可观测性；
2. 输入模态与表征学习负担；
3. 编码器与 actor/critic 参数化。

A 的结果（最终 `success_at_end` 100% / 100% / 95%）与 B 的结果（15% / 5% / 20%）
记录了冻结运行下的经验差距。它们没有把“视觉”隔离为单一因果变量，也不应被
解读为对真机迁移的直接估计。

## B → C：最接近单变量的 RGB/RGB-D 对照

C 保留了 B 的 28 维 state、相机分辨率、名义 PPO 超参数与训练预算、特征宽度、
seeds、评估 seed 以及 20 episodes 的最终评估。depth 是预定的主要观测变化：
三个 RGB 通道，对比 RGB 加一个对齐的 depth 通道。新增的输入通道使第一层卷积的
参数量略有变化。在观测契约中，C 的 depth 是原始 `int16` 毫米值；只有网络侧
应用 `/1024.0`。名义 PPO 设置是对齐的，但 target-KL early-stop 的执行顺序是一个
已知的实现混杂：B 从 minibatch forward 计算 `approx_kl`，并在 `backward()` 和
`optimizer.step()` 之前检查它；而 C 计算同样的 step 前指标，随后执行
`backward()` 和 `optimizer.step()`，之后才计算/检查 `target_kl_exceeded`。因此
`target_kl=0.1` 并不意味着相同的更新行为，且记录的 C 指标不是 step 后的测量。

这是预定的主要 depth 对比，但它仍是描述性的，并非完美的 depth-only 对照。

最终结果如下：

| 指标 | B（RGB + state） | C（RGB-D + state） |
|---|---:|---:|
| `success_once` 均值 ± 样本标准差 | 18.33% ± 5.77 pp | 11.67% ± 5.77 pp |
| `success_at_end` 均值 ± 样本标准差 | 13.33% ± 7.64 pp | 8.33% ± 2.89 pp |
| 平均 return ± 样本标准差 | 23.315 ± 0.988 | 23.017 ± 0.325 |
| 各 seed 最终 `success_at_end` | 15% / 5% / 20% | 10% / 5% / 10% |

能支持的结论很窄：在冻结的 10M 步 PPO 协议下，加入 depth 没有产生可观察到的
最终成功率提升。这不是“depth 在一般情况下有害”的证据。四通道第一层、depth
缩放、表征容量和有限的优化预算都属于被测实现的一部分。

## 解释边界

- A 是 privileged-state baseline，不是视觉 baseline。
- A→B 不是单变量消融；不做严格因果归因。
- B→C 是最接近单变量的模态对比，但它描述的仍是一个冻结的实现与预算，
  包括已知的 target-KL early-stop 顺序混杂。该顺序不构成对观测到的 KL spike
  或 B/C 性能差距的因果解释。
- 3 个 seed、每个 seed 20 个 episodes 不足以支撑广泛的统计或稳定性结论。
  未报告显著性检验。
- `success_once` 可能高于 `success_at_end`，因为临时放置不保证方块在结束时
  仍处于放置状态。
- return 与 success 回答的是不同问题：dense shaping 可以在没有最终成功的
  情况下给出可用的 return。
- A、B、C 任何一项都不确立真机性能或 sim-to-real 迁移。

## 开放问题

1. A 的优势中有多少来自直接的物体相对向量、有多少来自接触标志？分别单独
   移除它们会得到什么结果？
2. B/C 能否在保持良定义任务接口的同时，接收现实估计的目标来替代干净的
   `goal_pos`？
3. 更多训练、更强的视觉增强或不同的 depth 编码，能否在不改变观测字段的
   情况下改变 B/C 关系？
4. 失败的 episodes 在哪个环节崩溃——接近、抓取、抬起、搬运还是保持——同步
   轨迹能否解释 B/C 差异？
5. 在仿真之外，传感器噪声、延迟、相机位姿、遮挡和标定会如何改变各个契约？
