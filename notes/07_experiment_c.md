# Experiment C：PickCube RGB-D + state formal run

## 冻结设计（相对 Experiment B 的近似单变量对照：+ Depth）

- 任务 `PickCube-v1`；`reward_mode=normalized_dense`；`control_mode=pd_joint_delta_pos`；
  `sim_backend=physx_cuda`；名义 PPO 配置与 Experiment B 对齐（lr 3e-4、Adam eps 1e-5、
  gamma 0.8、GAE λ 0.9、clip 0.2、`clip_vloss=False`、`norm_adv=True`、`target_kl=0.1`、
  `update_epochs=8`、`anneal_lr=False`、`finite_horizon_gae=False`、reward scale 1.0）。
- 观测：`base_camera` 的 `rgb`（128×128×3，uint8，NHWC）+ `depth`（128×128×1，int16，
  NHWC，int16 毫米）+ 严格 28 维 `state`（qpos9+qvel9+tcp_pose7+goal_pos3，float32）。
  禁止进入 policy 的字段：`is_grasped`、`obj_pose`、`tcp_to_obj_pos`、`obj_to_goal_pos`；
  无分割/点云/掩码/第二相机/特权几何。
- depth 预处理冻结为：存储与 rollout 全程保持 int16，仅在 `NatureCNN.forward` 内
  `depth.float()/1024.0`（与 rgb 的 `/255.0` 并列，拼接为 4 通道）。实测训练期 depth
  raw 范围 245–9436（毫米），finite_ratio=1.0。
- 容量固定 1024 envs（用户明确取消 smoke/capacity pilot），`num_minibatches=32`、
  minibatch 1600、`num_steps=50`、195 iterations、requested 10,000,000、actual 9,984,000、
  `eval_freq=25`（eval 点：iteration 1/26/…/176 → TB step 0…8,960,000）。
- 训练 seed 0/1/2 各自从头训练（`checkpoint=None`）；无 resume（manifest 无 resume history）。
- 正式 runner：`scripts/run_experiment_c.sh`（无 capacity 选项、无 fallback、refuse-overwrite、
  逐 seed 只读校验门）；评估：`scripts/evaluate_experiment_c.py`（eval seed 0、单环境、
  deterministic、video off、恰好 20 completed episodes、原子写 JSON）；汇总：
  `scripts/summarize_experiment_c.py`（从 raw samples 重算，非 CSV 反向采信）。

## 启动期修复记录（均发生在任何训练步之前，正式 seed 0 随后从头重跑）

1. `ExperimentCObservationWrapper` 用普通 dict 构造 single observation space，
   `gym.spaces.Dict` 会按键排序，key 序漂移为 `(depth, rgb, state)`；改为显式有序构造。
   （B 的 key 序恰好等于排序序故未暴露；观测值本身一直是冻结顺序。）
2. rollout 展平后的契约断言把 `DictArray` 当 `Mapping` 校验；改为校验其叶子张量。
3. 测试侧迁移残留：artifacts 测试两处 `"rgbd"` → `"rgb+depth"`。
   以上全程未触碰 Experiment B 与 vendored ManiSkill；审计记录在
   `results/experiment_c/logs/preflight.log` 与
   `results/experiment_c/EXPERIMENT_C_ACCEPTANCE.md` §13。

## 结果（已验收，2026-09-06）

评估协议：evaluation seed 0、单环境、deterministic、video off、恰好 20 completed
episodes；三份 raw JSON 独立落盘，summary 由 raw 重算。

| training seed | success_once | success_at_end | mean return | mean reward |
|---:|---:|---:|---:|---:|
| 0 | 15.00% | 10.00% | 23.224 | 0.4645 |
| 1 | 5.00% | 5.00% | 22.643 | 0.4529 |
| 2 | 15.00% | 10.00% | 23.184 | 0.4637 |
| mean | 11.67% | 8.33% | 23.017 | 0.4603 |
| sample std | 5.77 pp | 2.89 pp | 0.325 | 0.0065 |

与 Experiment B（RGB+state）对比（同评估协议）：

| 指标 | B | C | Δ |
|---|---:|---:|---:|
| success_once | 18.33% ± 5.77 pp | 11.67% ± 5.77 pp | −6.67 pp |
| success_at_end | 13.33% ± 7.64 pp | 8.33% ± 2.89 pp | −5.00 pp |
| mean return | 23.315 ± 0.988 | 23.017 ± 0.325 | −0.298 |

解读（谨慎）：n=3 training seeds、每 checkpoint 20 evaluation episodes，以下仅为
descriptive comparison，不做显著性结论。C 在本次 3 个 training seeds 中表现出较小
的跨-seed 离散度：success_at_end 的 sample standard deviation 从 B 的 7.64 pp 降至
C 的 2.89 pp（return 的 sample std 从 0.988 降至 0.325）；explained variance 终值
≥0.948，训练动力学未见失稳。由于仅有 3 个 seeds，不将其推广为一般性的稳定性结论。
在当前冻结的 10M-step PPO protocol 下，加入 depth 未观察到 PickCube 最终成功率提升；
低成功率本身不是 technical failure。

TensorBoard 审计：全流有限、无 NaN/Inf、步数严格连续（195 update 点 + 8 eval 点/seed）；
WARNING：seed 1 approx_kl 峰值 19.24（B seed 1 曾为 8.04），seed 2 峰值 2.35，seed 0 峰值
0.72。以下 post-hoc caveat 限定了这些日志的解释范围。

## Post-hoc implementation caveat: target-KL ordering

B/C 的名义 `target_kl=0.1` 相同，但 frozen implementation 的 early-stop 执行顺序不同：

1. B 在 minibatch forward/loss 计算中得到 `approx_kl`。
2. B 随后先比较 `approx_kl > target_kl`。
3. B 若超阈值会在该比较处 `break`。
4. 因而 B 的该 minibatch 不会执行 `backward()`。
5. 也不会执行 `optimizer.step()`。
6. C 同样先从 minibatch forward 得到 `approx_kl`。
7. C 随后执行 `backward()` 和 `optimizer.step()`。
8. C 才在该 step 后计算/检查 `target_kl_exceeded` 并决定是否 break；记录的
   `approx_kl` 仍是该 C optimizer step 之前的 forward 指标。

这是已知的实现层面 confound，不是 bug 判定。由于记录的 C `approx_kl` 是该
optimizer step 前的 forward 指标，不能简单声称额外 step “造成”了已记录的 spike；
也没有证据证明该顺序造成 C 的低 success 或 B/C 的性能差距。Experiment C 已完成
formal training、evaluation 与 technical acceptance；本轮只记录实现事实，不修改作为
正式实验 provenance 一部分的 frozen training script，也不回头调整正式 C。

测试验收：最终全量 Experiment C 专项测试 `25 passed, 0 failed, 0 skipped`
（含 observation/model/protocol/runner/resume/artifacts/tensorboard）。

## 关键产物

- 训练目录：`runs/experiment_c_pickcube_s{0,1,2}_1024envs_10m/`（manifest、
  `final_ckpt.pt` + 配对 sidecar、`training_state.pt`、阶段 ckpt、TensorBoard、
  训练期 stage 评估视频 `videos/`）
- 评估：`results/experiment_c/evaluations/seed{0,1,2}.json`
- 汇总：`results/experiment_c/pickcube_experiment_c_summary.csv`
- 验收：`results/experiment_c/EXPERIMENT_C_ACCEPTANCE.md`（PASS）
- 日志：`results/experiment_c/logs/`（`runner.log`、`preflight.log`、
  `seed{0,1,2}_train.log`、`seed{0,1,2}_eval.log`、两次启动期 autopsies）

## 结论

`Experiment C technical acceptance: PASS.` RGB-D 观测契约、depth 预处理、1024 容量、
三 seed 完整性、checkpoint/sidecar 完整性、评估协议与汇总重算全部按冻结设计执行；
KL spike 仅作为 WARNING 记录。
