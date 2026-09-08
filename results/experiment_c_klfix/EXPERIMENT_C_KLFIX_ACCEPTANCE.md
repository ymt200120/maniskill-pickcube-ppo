# 实验 C-KLFix 技术验收

**状态：就已完成正式产物而言为 PASS。** 这是一份独立的技术完整性记录，
不是成功率门槛。C-KLFix 不需要达到某个性能阈值才被验收。

## 证据索引

| 检查项 | 证据 | 结果 |
|---|---|---|
| 冻结 C 预检对比 | [`preflight/contract_and_source_diff.json`](preflight/contract_and_source_diff.json) | PASS |
| 初始预检测试套件 | [`logs/preflight_tests.log`](logs/preflight_tests.log) | 102 通过，4 跳过，0 失败 |
| 最终产物测试套件 | [`logs/final_tests.log`](logs/final_tests.log) | 106 通过，0 跳过，0 失败 |
| 候选实现校验 | [`logs/validate.log`](logs/validate.log) | `status: valid` |
| 正式训练/评估日志 | [`logs/seed*_train.log`](logs/) 与 [`logs/seed*_eval.log`](logs/) | 三个 seed 全部完成 |
| 原始评估 JSON | [`evaluations/seed0.json`](evaluations/seed0.json)、[`seed1.json`](evaluations/seed1.json)、[`seed2.json`](evaluations/seed2.json) | PASS |
| 复算的评估汇总 | [`pickcube_experiment_c_klfix_summary.csv`](pickcube_experiment_c_klfix_summary.csv) | PASS |
| KL 分析与溯源 | [`kl_summary.json`](kl_summary.json)、[`artifact_manifest.json`](artifact_manifest.json) | PASS |

分析清单是权威的产物索引与哈希记录。它使用 schema
`experiment-c-klfix-analysis-v1`，记录基线 commit
`c02f80c3f2a34b5bb46a9c84819a6a9d16384f49`，并记录精确的预期 TensorBoard
步数与 585 个点的计数。

## 协议与冻结检查

三份清单均使用
`experiment-c-klfix-pickcube-rgbd-state-v1`、`mode=train`、1024 个环境、
195 次迭代、batch 大小 51,200、实际时间步 9,984,000 以及
`target_kl=0.1`。Seed 恰为 0、1、2。每份清单记录 `checkpoint=null` 与
`resume=false`；未发生任何 resume 或中断。

观测契约是冻结的 C RGB-D 契约：base 相机 RGB `128×128×3` `uint8`、深度
`128×128×1` `int16` 毫米值，以及 28 维
`qpos+qvel+tcp_pose+goal_pos` 状态。预检对比报告无任何意外的容量、协议、
契约或源文件差异。其仅有的算法新增是声明的步前 target-KL 检查和结构化
诊断 schema。

正式运行器固定容量 1024、拒绝覆盖、无容量回退，且运行器内不 resume。每
份训练日志都到达其 `final_ckpt.pt`；每份评估日志都报告 20 个完成回合与
1000 个环境步。日志中不含错误或 traceback 标记。

## 诊断与 checkpoint 完整性

每个运行恰含 195 条 JSONL 诊断，schema 为
`experiment-c-klfix-kl-diagnostics-v1`，迭代与全局步连续，终端指标有限，
且 `expected_updates=256`。候选实现的直接语义为：

- 在优化器 step 之前检查 `approx_kl > 0.1`；
- 违规的 minibatch 被跳过，该次迭代停止；
- `updates` 统计真实优化器 step 数；
- `stop_kl`、停止位置与 `max_approx_kl` 是直接的诊断字段。

三个最终 checkpoint、成对的最终状态 sidecar 与最新训练状态均存在、非
空、有哈希记录，且位于最终边界 `iteration=195`、
`global_step=9984000`。其状态 schema 为
`experiment-c-klfix-training-state-v1`。每个 seed 的 checkpoint 与
sidecar 完整 SHA-256 见 `artifact_manifest.json`；本记录有意不重复这份
可能与清单漂移的长哈希列表。

## 评估与汇总完整性

每份原始评估都具有预期的 C-KLFix 契约、最终 checkpoint 路径、训练器路
径、评估 seed 0、单个评估环境、关闭视频、1000 个环境步，且每个要求指标
恰有 20 个样本。汇总 CSV 含 seed 0/1/2、`mean` 与 `sample_std` 行；其数
值由原始样本复算。由此得到的三 seed 均值为 18.33% `success_once`、
13.33% `success_at_end` 和 23.2835 平均 return。样本标准差分别为
23.09 个百分点、14.43 个百分点和 2.2074 个 return 单位。

## KL 分析完整性

分析按每个 seed 恰 195 步读取终端 `losses/approx_kl` 曲线，共得 585 个
点。它会拒绝缺失 tag、多出/缺失点、不连续步数、非有限值、不完整诊断、
畸形评估载荷以及缺失溯源产物的情况。它以原子方式写出 CSV/JSON 输出：

- [`kl_summary.csv`](kl_summary.csv) 与 [`kl_summary.json`](kl_summary.json)；
- [`b_c_c_klfix_comparison.csv`](b_c_c_klfix_comparison.csv) 与
  [`b_c_c_klfix_comparison.json`](b_c_c_klfix_comparison.json)；
- [`artifact_manifest.json`](artifact_manifest.json)。

对冻结的 B/C 而言，`target_kl_exceeded` 仅表示终端 TensorBoard
`approx_kl > 0.1`。它们的优化器更新计数与停止位置不可得，有意置为
null。C-KLFix 使用直接的 JSONL 触发与更新字段。合并计数为
B 422/585、C 390/585、C-KLFix 418/585；C-KLFix 合并真实更新均值为
114.465，中位数 57，范围 7–256。

## 哈希与源码溯源

分析清单以哈希记录每个训练器、评估器、汇总器与分析器、最终产物以及解析
到的内嵌源码文件。关键值如下：

| 条目 | SHA-256 |
|---|---|
| 冻结 B 训练器 | `a9aecd67935737c9a5de8eceb27f5c6cce86e30552e4704e134db939114f10bd` |
| 冻结 C 训练器 | `0362643587b41b9fba5d85bdc4e7f18e854c872a5a16720d60e1149d9f52fc87` |
| C-KLFix 训练器 | `5546dc0b47b510758b1122cdf269942fa53d547f11d0e3b8b683a47812fb4cce` |
| C-KLFix 契约 | `19fecff925447f982138123299a1f060baa62ed7d6e1aebb96a67bd932a33ca9` |
| C-KLFix 源码记录 | `b25256f04cd21673cf595e38cde2ad853907b0397c579e54da0ae972cd6a0887` |
| 分析器 | `ca8bf34bcedcf020a384369dc6841a78ab417ff2637831b47ea82f2e07d503f8` |

五个内嵌 ManiSkill 源文件哈希在 B、C 与 C-KLFix 之间共享，完整列表见清
单。预检门禁确认冻结 B/C 哈希并报告 `unexpected_differences: []`。

## 冻结与 Git 状态

Phase-I 冻结 tag `ppo-phase1-abc-2026-09-06` 仍解析到
`8a7ab6878c9180a6dcb9cc1cda60c31f3fefb816`；分析基线 `HEAD` 为
`c02f80c3f2a34b5bb46a9c84819a6a9d16384f49`，即其后的
bilingual-README commit。既有的 Phase-I 笔记与 B/C 结果未被 C-KLFix
工作流编辑。

工作区尚未收到最终交付 commit 或 push。C-KLFix 的脚本、测试、结果、本验
收记录与新学习笔记尚待纳入 Git；正式 `runs/` 产物是本地被忽略的输出，
由清单保留并做哈希记录，并非待提交的 Git 文件。README 已带冻结后的短链
接。因此本记录有意不断言未来的 commit 与 push 对象 ID。交付前，根
agent 应确认待提交状态中不含无关的已跟踪更改；最终 commit 与远端 push
哈希将在最终交接中报告。

## 局限

本验收仅认证协议、溯源、完整性与数值完整性。不认证广泛泛化、统计显著
性、真机迁移或最低成功率。B/C 的阈值标志不能解读为恢复出的停止位置。
三 seed 的 KL 与评估结果仍属描述性，并保留此前记录的 B/C target-KL 排
序混杂。
