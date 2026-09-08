# Experiment C-KLFix：冻结后的研究笔记

## 范围与状态

本文记录 Phase I 之后的 C-KLFix 后续研究。它不重新定义或改写实验 A、B、C。
正式 C-KLFix runner 已完成全部 3 个训练 seed 和全部 3 次最终评估；下文结果是
由已完成的运行生成的当前 workspace artifacts。

结论是描述性的。没有任何性能阈值，也不宣称 C-KLFix 解决了视觉 PickCube。
它是一次技术性后续研究，用于测量一个良定义的 target-KL 顺序，并保存冻结
B/C 日志无法恢复的 optimizer/update 证据。

## 冻结协议与实现

C-KLFix 使用 C 的 RGB-D 观测契约：

- `PickCube-v1`、`normalized_dense` reward、`pd_joint_delta_pos` control 和
  `physx_cuda` 仿真；
- `base_camera` RGB `128×128×3` `uint8`、depth `128×128×1` `int16`（毫米），
  以及 28 维 `qpos(9) + qvel(9) + tcp_pose(7) + goal_pos(3)` state；
- 不包含 `is_grasped`、`obj_pose`、`tcp_to_obj_pos`、`obj_to_goal_pos` 字段；
- RGB 用 `/255.0` 归一化；depth 保持 `int16` 直到 `NatureCNN.forward` 才转换
  并除以 `1024.0`；
- 1024 个环境、195 iterations、8 个 update epochs、32 个 minibatch、minibatch
  大小 1600、rollout 长度 50、请求步数 10,000,000、实际步数 9,984,000；
- 训练 seed 0、1、2，均为从头训练，`checkpoint=null` 且 `resume=false`；
- 最终评估使用评估 seed 0、单环境、deterministic 评估、不录制视频、每个训练
  seed 恰好 20 个已完成 episodes。

唯一有意进行的算法改动是 target-KL 处理。在 `ppo-target-kl-pre-step` 中，
minibatch 的 `approx_kl` 在 `backward()` 和 `optimizer.step()` 之前严格按
`approx_kl > 0.1` 检查。违规的 minibatch 被跳过，该 iteration 停止；`updates`
只统计真实的 optimizer step。195 个 iteration 各写入一条
`experiment-c-klfix-kl-diagnostics-v1` JSONL 记录，包含 `trigger`、`updates`、
`stop_kl`、`max_approx_kl` 和终端 loss 指标。

preflight 门只允许声明的 C-KLFix 契约、算法和诊断增量。它未发现任何意外的
source、容量、协议或与冻结 B/C 的差异。正式 runner 把容量固定为 1024、拒绝
覆盖、没有容量 fallback，且 runner 内部不 resume。

## 最终评估

原始评估 JSON 文件中每个指标含 20 个样本。下表汇总直接使用原始样本，给出
精确的三 seed 均值与样本标准差；`successes_at_end` 是 60 个 episodes 上的整数
计数。

| 训练 seed | episodes | `success_once` | `success_at_end` | 结束时成功数 | 平均 return | 平均 reward |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 45.00% | 30.00% | 6 | 25.8313 | 0.5166 |
| 1 | 20 | 5.00% | 5.00% | 1 | 21.9466 | 0.4389 |
| 2 | 20 | 5.00% | 5.00% | 1 | 22.0725 | 0.4415 |
| 均值 | 60 | 18.33% | 13.33% | 8 | 23.2835 | 0.4657 |
| 样本标准差 | — | 23.09 pp | 14.43 pp | — | 2.2074 | 0.0441 |

作为参照，冻结 A/B/C 对比的同一组汇总列为：

| 变体 | `success_once` 均值 ± 样本标准差 | `success_at_end` 均值 ± 样本标准差 | 平均 return ± 样本标准差 |
|---|---:|---:|---:|
| B，RGB + state | 18.33% ± 5.77 pp | 13.33% ± 7.64 pp | 23.315 ± 0.988 |
| C，RGB-D + state | 11.67% ± 5.77 pp | 8.33% ± 2.89 pp | 23.017 ± 0.325 |
| C-KLFix，RGB-D + state | 18.33% ± 23.09 pp | 13.33% ± 14.43 pp | 23.283 ± 2.207 |

C-KLFix 在两个 success 列的三 seed 均值上都高于冻结 C，但该结果主要由 seed 0
贡献，而 seed 1 和 seed 2 的最终成功率均为 5%。在 3 个训练 seed、每个 seed
20 个 episodes 的条件下，这只是观察到的描述性差异，不是普遍改进或统计显著性
的证据。

## KL 与 update 分析

分析器在每个 seed 恰好 195 个 TensorBoard 步上读取 `losses/approx_kl`：

$$
51200, 102400, \ldots, 9984000.
$$

它还校验所有必需的 loss 流，并将候选 JSONL 与同一终端 `approx_kl` 对照。
合并（pooled）后的行为：

| 变体 | KL 来源 | 点数 | 阈值命中 | 终端 KL 均值 | 中位数 | p95 | 最大值 | update 均值 | update 中位数 | update 最小–最大 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 由终端 TB `approx_kl > 0.1` 推断 | 585 | 422 (72.14%) | 0.1370 | 0.1078 | 0.2673 | 8.0419 | — | — | 不可用 |
| C | 由终端 TB `approx_kl > 0.1` 推断 | 585 | 390 (66.67%) | 0.1588 | 0.1053 | 0.2402 | 19.2367 | — | — | 不可用 |
| C-KLFix | 直接诊断 trigger | 585 | 418 (71.45%) | 0.1389 | 0.1071 | 0.3234 | 5.0132 | 114.4650 | 57 | 7–256 |

C-KLFix 各 seed 的 trigger 计数/比例、update 分布和终端尖峰如下：

| seed | trigger 计数/比例 | update 均值 | update 中位数 | update 最小–最大 | 终端 KL 最大值 |
|---:|---:|---:|---:|---:|---:|
| 0 | 137 / 70.26% | 122.6872 | 73 | 8–256 | 0.9388 |
| 1 | 144 / 73.85% | 106.9231 | 51 | 7–256 | 5.0132 |
| 2 | 137 / 70.26% | 113.7846 | 57 | 8–256 | 4.4781 |

冻结 B/C 行有意不包含 optimizer update 计数、停止 minibatch 位置或停止 KL 值。
它们的阈值计数只是从 TensorBoard 推断的终端点标志，不得描述为可恢复的
early-stop 计数。C-KLFix 的 `updates` 和 stop 字段是其 pre-step 契约下的直接
诊断证据。

## 完整性与 provenance

权威分析产物为：

- [`kl_summary.csv`](../results/experiment_c_klfix/kl_summary.csv) 与
  [`kl_summary.json`](../results/experiment_c_klfix/kl_summary.json)：按 seed、
  合并、seed 均值和 seed 样本标准差的 KL 行；
- [`b_c_c_klfix_comparison.csv`](../results/experiment_c_klfix/b_c_c_klfix_comparison.csv)
  及其 JSON 伴随文件：评估行与对应 KL 聚合的连接结果；
- [`artifact_manifest.json`](../results/experiment_c_klfix/artifact_manifest.json)：
  完整路径、SHA-256 哈希、configs、契约、source 文件、脚本、checkpoint、
  sidecar、event 文件、原始评估、汇总、seeds 和分析 commit。

manifest 记录的分析 schema 为 `experiment-c-klfix-analysis-v1`、target 为
`0.1`、每个变体 585 个合并点，以及 commit
`c02f80c3f2a34b5bb46a9c84819a6a9d16384f49`。C-KLFix 训练脚本、契约与 source
哈希分别为：

| 条目 | SHA-256 |
|---|---|
| `scripts/ppo_experiment_c_klfix.py` | `5546dc0b47b510758b1122cdf269942fa53d547f11d0e3b8b683a47812fb4cce` |
| 契约 | `19fecff925447f982138123299a1f060baa62ed7d6e1aebb96a67bd932a33ca9` |
| resolved ManiSkill source 记录 | `b25256f04cd21673cf595e38cde2ad853907b0397c579e54da0ae972cd6a0887` |
| 分析脚本 | `ca8bf34bcedcf020a384369dc6841a78ab417ff2637831b47ea82f2e07d503f8` |

冻结 source 文件在 B、C、C-KLFix 之间共享且经过哈希校验；逐文件的完整数值见
manifest。独立验收记录见
[`results/experiment_c_klfix/EXPERIMENT_C_KLFIX_ACCEPTANCE.md`](../results/experiment_c_klfix/EXPERIMENT_C_KLFIX_ACCEPTANCE.md)。

## 局限与解释边界

- 3 个训练 seed、每个 seed 20 个评估 episodes，仅支持描述性报告；未应用
  显著性检验或性能门槛。
- 评估是带干净 `goal_pos` 输入的 deterministic 仿真，不是真机或 sim-to-real
  结果。
- B/C 的终端 KL 值不是完整的 minibatch 轨迹。其推断的阈值频率不是停止位置
  频率，旧的 update/stop 字段仍不可用。
- B 与 C 保留先前记录的 target-KL 顺序差异。C-KLFix 测量并执行声明的
  优化器前（pre-optimizer）语义。结果不确立该顺序是任何 KL spike 或性能
  差距的原因。
- C-KLFix 存在明显的 seed 间波动，尤其体现在最终成功率和 return 上。不做
  广泛的稳定性声明。
- 本次正式运行没有发生 resume 或中断。因此 artifacts 记录的是一次干净的三
  seed 运行，不是故障下的 resume 正确性。

技术验收清单目前为 PASS。仓库交付本身仍待根 agent 的最终 commit/push；这里
有意不预先声称那些未来的 Git object ID。
