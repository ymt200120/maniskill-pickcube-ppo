# 实验 C 技术验收 — PickCube RGB-D + state

契约：`experiment-c-pickcube-rgbd-state-v1` · 执行日期 2026-09-06 ·
运行器：`scripts/run_experiment_c.sh`（固定 1024 环境，seed 顺序 0→1→2，无
容量回退，运行器内不 resume） · 训练器：
`scripts/ppo_experiment_c.py` · 评估器：`scripts/evaluate_experiment_c.py` ·
汇总：`scripts/summarize_experiment_c.py`。

最终源码哈希（SHA-256，取前 16 个十六进制字符）：

| 文件 | sha256（前缀） |
|---|---|
| `scripts/ppo_experiment_c.py` | `0362643587b41b9f` |
| `scripts/run_experiment_c.sh` | `4d68788e8ad1bb8d` |
| `scripts/evaluate_experiment_c.py` | `d57ee93c508b2993` |
| `scripts/summarize_experiment_c.py` | `3b40e895efc6cda8` |

冻结前的哈希链（含两条训练前修复记录）见
`results/experiment_c/logs/preflight.log`。

## 1. 实际生效的 RGB-D 观测契约（运行时，来自运行清单）

由训练器在每个正式运行首次真实训练 reset 时记录（`run_config.json` 中的
`runtime_observation`），三个 seed 在种类上完全一致（以 seed 0 数值为
例）：

- `rgb`：来自 `base_camera`，shape `[128, 128, 3]`，dtype `uint8`，NHWC，
  取值范围 [0, 255]；
- `depth`：来自 `base_camera`，shape `[128, 128, 1]`，dtype `int16`，NHWC，
  原始 int16 毫米值，运行时 min/max = 245.0 / 9436.0，finite_ratio = 1.0
  （实验前单环境探测报告 272 / 9436；两者是同一传感器契约）；
- `state`：shape `[28]`，dtype `float32`，精确组成为
  `qpos(9) + qvel(9) + tcp_pose(7) + goal_pos(3)`；
- 契约排除并经测试验证的特权字段：
  `is_grasped`、`obj_pose`、`tcp_to_obj_pos`、`obj_to_goal_pos`；
- 策略输入中不含分割 / 点云 / 物体掩码 / oracle 物体位姿 / 第二相机 /
  特权几何。

## 2. 深度预处理

深度从存储到 rollout buffer 全程保持 `int16`（`DictArray` 会断言这一
点），且只在 `NatureCNN.forward` 内转换一次：
`depth.float().permute(0,3,1,2) / 1024.0`，与 `rgb.float()/255.0` 拼接成
4 通道输入。冻结契约记录 `normalization_divisor: 1024.0`，清单中的运行时
证据记录 `policy_normalization_divisor: 1024.0`。

## 3. 预检测试

- 训练前（运行器完成且两处训练前修复之后、seed 0 之前）：
  `17 通过，8 跳过` — 8 个跳过恰为依赖产物的测试（当时尚无正式运行/
  评估）。
- 训练后最终验收：`25 通过，0 失败，0 跳过`
  （全部六个 `tests/test_experiment_c_*.py` 文件，产物测试包括在内）。
- 产物测试首次执行时发现三个测试侧 bug；三处均已先验证正式数据正确，
  再进行修复（见 §13）。

## 4. 是否直接用满 1024 个环境？

是。第一次启动在环境构造阶段崩溃（空间键顺序问题），第二次完成了完整的
1024 环境 RGB-D rollout+GAE 后因一个类型技术性断言崩溃；两次都在出现任何
训练步之前修复，seed 0 从头重启。随后正式运行以 1024 环境训练，无 OOM、
无回退：约 12.7 GiB / 16 GiB 显存，SPS ≈ 3000–3320，每个 seed 约 55 分钟。

## 5. Seed 完成情况

三个 seed 均全新训练（`checkpoint=None`，随机初始化，除 seed/运行标识外
配置一致），各自到达已核验的边界 `iteration=195`、
`global_step=9,984,000`，最终 checkpoint 数值有限，配有成对的原子训练状态
sidecar，并各有一条 TensorBoard 事件流。全程无需也未执行任何 resume
（三份清单中均无 `resume_history`）。

## 6–9. 各 seed 结果（评估 seed 0、单环境、确定性、关闭视频、每个恰 20 个完成回合）

| 训练 seed | success_once | success_at_end | 平均 return | 平均 reward |
|---:|---:|---:|---:|---:|
| 0 | 15.00% | 10.00% | 23.224 | 0.4645 |
| 1 | 5.00% | 5.00% | 22.643 | 0.4529 |
| 2 | 15.00% | 10.00% | 23.184 | 0.4637 |
| 均值 | 11.67% | 8.33% | 23.017 | 0.4603 |
| 样本标准差 | 5.77 pp | 2.89 pp | 0.325 | 0.0065 |

原始样本数组：`results/experiment_c/evaluations/seed{0,1,2}.json`。
汇总值由 `summarize_experiment_c.py` 从原始数组复算写入
`results/experiment_c/pickcube_experiment_c_summary.csv`（而非反向生成）。

## 10. 实验 B 对比 C（同一评估协议，20 回合 × 3 seed）

| 指标 | B（RGB + state） | C（RGB-D + state） | Δ（C − B） |
|---|---:|---:|---:|
| success_once | 18.33% ± 5.77 pp | 11.67% ± 5.77 pp | −6.67 pp |
| success_at_end | 13.33% ± 7.64 pp | 8.33% ± 2.89 pp | −5.00 pp |
| 平均 return | 23.315 ± 0.988 | 23.017 ± 0.325 | −0.298 |
| 平均 reward | 0.4663 ± 0.0198 | 0.4603 ± 0.0065 | −0.0060 |

解读（仅描述性；n=3 个训练 seed，每个 checkpoint 20 个评估回合；不作显著
性断言）：在这个 3-seed 样本中 C 的跨 seed 离散度更小 —
success_at_end 的样本标准差从 B 的 7.64 pp 降到 C 的 2.89 pp（return 样本
标准差从 0.988 降到 0.325）。只有三个 seed，不据此推广为稳定性结论。训练
动力学保持健康（最终 explained variance ≥ 0.948）。在冻结的 10M 步 PPO
协议下，加入深度没有带来可观察的 PickCube 最终成功率提升。低成功率不是
技术失败：冻结协议被严格按要求执行。

## 11. Checkpoint 完整性

- 所有 seed 的 `final_ckpt.pt` 均存在且非空（每个 11.9 MB）；
- 能以普通 Agent state_dict（weights_only）加载 — 运行器门禁 + 测试；
- 所有权重有限（每个 seed 均通过 NaN/Inf 检查）；
- 成对 sidecar `final_ckpt.pt.state.pt` 与滚动 `training_state.pt` 已在
  最终边界（iteration 195，global step 9,984,000）核验，seed、冻结
  resume 配置与契约标识均匹配。

## 12. TensorBoard 审计（只读，覆盖全部三个 seed）

- 检查的曲线：success、回合 return/reward（eval + train）、policy
  loss、value loss、entropy、old/approx KL、clipfrac、explained
  variance、学习率、SPS、计时。
- NaN/Inf：无（所有曲线共 0 个非有限点）。
- 步数连续性：更新曲线恰覆盖 51200…9,984,000（195 个点）；评估曲线恰为
  [0, 1.28M, …, 8.96M]；每个 seed 单一事件文件；无 resume 拼接。
- 无训练崩溃：最终 explained variance 0.948 / 0.962 / 0.955
  （最大 ≥ 0.962）；loss 有界；entropy 在所有 seed 中都从 ≈7.33 收缩到
  ≈0（接近确定性策略）— 与 state/RGB 实验的定性模式一致。
- 警告（KL 尖峰，仅记录，未据此改动）：各 seed 的 max approx_kl =
  0.723（seed 0）、19.237（seed 1）、2.348（seed 2）；均值
  0.115 / 0.254 / 0.108。Seed 1 的峰值超过 B 实验 seed 1 的峰值
  （8.0419）。`target_kl=0.1` 按设计提前终止 epoch；按冻结计划，PPO
  协议未因此修改。

## 13. 正式运行后的测试侧发现（已验证数据未受影响）

1. `test_experiment_c_protocol.py::test_formal_manifests_share_c_contract_and_source_hashes`
   断言了 `common[1:] == common[:1]` — 这是 2 元素列表对 1 元素列表的
   比较，永远不可能通过。已修复为逐元素比较。修复前已通过直接检查确认
   三份清单的配置（除 seed/run_dir 外）完全一致。
2. `test_experiment_c_tensorboard.py::test_c_evaluation_stream_has_global_zero_and_frozen_interval`
   把迭代下标乘以 25 迭代间隔（重复计入 `eval_freq`），预测出相隔 32M 的
   步数。已修复为 `iteration * batch_size`；记录的步数
   [0, 1.28M, …, 8.96M] 与训练器设计及实验 B 已验收的 TensorBoard 调度
   一致。
3. `test_experiment_c_artifacts.py` 与 `summary_module.OBS_MODE` 比较，但
   `summary_module` 是 fixture 对象而非汇总模块；已修复为
   `load_summary().OBS_MODE`。
4. （训练前，§3）产物测试残留两个 obs-mode 迁移前的过时 `"rgbd"`
   字面量；冻结值为 `"rgb+depth"`。

任何时刻均未修改正式训练产物；所有修复都只涉及测试代码或训练前实现。
完整审计链见 `results/experiment_c/logs/preflight.log`。

## 14. 关键产物路径

- 运行目录：`runs/experiment_c_pickcube_s{0,1,2}_1024envs_10m/`
  （`run_config.json`、`final_ckpt.pt`、`final_ckpt.pt.state.pt`、
  `training_state.pt`、`latest_ckpt.pt`、评估点的 `ckpt_{1..176}.pt`、
  `events.out.tfevents.*`、`videos/` 训练阶段评估片段）
- 原始评估：`results/experiment_c/evaluations/seed{0,1,2}.json`
- 汇总 CSV：`results/experiment_c/pickcube_experiment_c_summary.csv`
- 日志：`results/experiment_c/logs/`（`runner.log`、`preflight.log`、
  `seed{0,1,2}_train.log`、`seed{0,1,2}_eval.log`、
  `seed0_train.crashed-launch{1,2}.log` 为训练前启动崩溃剖析）
- 笔记：`notes/07_experiment_c.md`

## 结论

全部核心技术验收检查通过：契约精确的 RGB-D 观测、冻结的深度预处理、
固定 1024 容量下的冻结 PPO 协议、三个完整且经核验的 seed、严格的 20 回合
评估、原始数据到汇总的复算、checkpoint/sidecar 完整性、连续且有限的
TensorBoard 曲线。

**实验 C 技术验收：通过（PASS）。**

（seed 1 的 KL 尖峰警告记录于 §12；按协议它属于监控发现，而非失败。）
