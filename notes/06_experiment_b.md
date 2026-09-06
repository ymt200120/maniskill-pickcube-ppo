# Experiment B：PickCube RGB + state formal run

## 冻结计划与运行边界

本实验的协议、容量映射和结果格式在正式运行前冻结：

- 环境：`PickCube-v1`；训练观测模式为 `rgb`，由项目内 wrapper 输出恰好
  `{"rgb", "state"}`。
- `rgb` 是 `base_camera` 的 `128x128x3`、`uint8`、NHWC 图像；`state` 是
  `qpos(9) + qvel(9) + tcp_pose(7) + goal_pos(3)`，共 28 维 `float32`。
- `reward_mode=normalized_dense`，`control_mode=pd_joint_delta_pos`，
  `sim_backend=physx_cuda`；训练和评估均使用固定的评估配置。
- 容量必须在 seed 0 启动前选择，并在 seed 0、1、2 中保持相同。当前直接运行
  选择 **1024**；因为用户明确取消了 smoke 检查，不再调用额外的一步调试流程，
  也不在进程内自动降容量。
- 三个正式 target run directory 启动前必须都不存在；每个 seed 从头训练，
  `checkpoint=None`，禁止 resume。训练全部完成并核验三个 `final_ckpt.pt` 后，
  才开始评估。
- 每个最终 checkpoint 使用 `evaluate_experiment_b.py`，evaluation seed 固定为
  0，必须收集恰好 20 个 completed episodes；不接受少于、超过或部分写出的结果。
- `eval_freq=25` 是 rollout iteration 间隔，不是固定的绝对环境步数；每次 rollout
  是 `num_envs*50` 步。因此对应间隔为：

  | capacity | minibatches | iterations | requested timesteps | 每次 eval 的步数间隔 |
  |---:|---:|---:|---:|---:|
  | 1024 | 32 | 195 | 10,000,000 | 1,280,000 |
  | 512 | 16 | 390 | 10,000,000 | 640,000 |
  | 256 | 8 | 780 | 9,984,000 | 320,000 |

正式 runner 是 `scripts/run_experiment_b.sh`。日志和评估 JSON 放在
`results/experiment_b/` 专用目录；重量级 runs、checkpoint、TensorBoard 和视频由
`.gitignore` 忽略，不应提交到 Git。

## 来源、版本与 hash 字段

训练脚本启动前校验以下冻结 ManiSkill 快照：
`source_code/ManiSkill-main`（也可通过 `MANISKILL_REPO` 显式指定同一快照）。
`ppo_experiment_b.py` manifest 的字段包括 `source_root`、
`resolved_source_root`、`source_env_var`、`files`、`ppo_source_sha256`、
`contract_sha256`、`script.path`、`script.sha256` 及 runtime Python/CUDA 信息。
当前已冻结的关键 SHA-256 为：

| 相对路径 | SHA-256 |
|---|---|
| `examples/baselines/ppo/ppo.py` | `3fa4818861d428480244aae889bc679b2c8e89b59d6289014003c266a84dbab0` |
| `mani_skill/envs/tasks/tabletop/pick_cube.py` | `53bfed0229cd4de2c7e363e7f3c531d5c5c84803c28e1345a2aea1a4972f3168` |
| `mani_skill/agents/base_agent.py` | `1f5696f20a6bf4a10f4309315794b4a70bd418c9cc339e9aad118104d0f662ec` |
| `mani_skill/envs/sapien_env.py` | `bb9ab4983182a1c6d96c6bfe8bd7af5a2c5abe5b4fd4a8457c41cbb7e55b0017` |
| `mani_skill/utils/common.py` | `214672cc1ae2a9bb5302bde21b212450539d8cb3a9ec64f34e8f1e3f78256387` |

正式运行已经完成；以下字段已由 manifest 固化。完整环境、来源 hash、运行目录和
验收证据见 [`Experiment B technical acceptance`](../results/experiment_b/EXPERIMENT_B_ACCEPTANCE.md)，
正式评估 JSON 和汇总 CSV 也已归档在 [`results/experiment_b/`](../results/experiment_b/)。

- `contract_version`: `experiment-b-pickcube-rgb-state-v1`
- `contract_sha256`: `1ce2618c023cc1c44321d20892229bd29984da551752b9922475ce0eacfff564`
- `scripts/ppo_experiment_b.py` `script.sha256`:
  `a9aecd67935737c9a5de8eceb27f5c6cce86e30552e4704e134db939114f10bd`
- Python / Torch / CUDA：`3.11.15` / `2.13.0+cu130` / `13.0`
- resolved ManiSkill source：`source_code/ManiSkill-main`（formal-run manifest
  记录的 resolved source；详见 acceptance report）

## 可复现命令

从项目根目录执行。默认使用当前已激活环境中的 `python`；如需明确指定解释器，
可设置只包含一个可执行文件路径的 `PYTHON`，不能附加 flags：

```bash
cd /home/ymt200120/Documents/ManiSkill_Intro/maniskill-pickcube-summer
PYTHON=python \
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" \
bash scripts/run_experiment_b.sh --capacity 1024
```

评估完成后，runner 会自动执行以下等价的专用汇总命令；需要单独重算时可运行：

```bash
python scripts/summarize_experiment_b.py \
  --evaluation-dir results/experiment_b/evaluations \
  --output results/experiment_b/pickcube_experiment_b_summary.csv \
  --seeds 0 1 2
```

runner 的顺序固定为 `train 0 -> train 1 -> train 2 -> evaluate 0 -> evaluate 1
-> evaluate 2 -> summarize`。评估 JSON 通过原子替换写入，输入不完整或配置不兼容
时不应产生正式结果。

## 最终结果（已验收，2026-09-06）

执行状态：正式 runner 已于 2026-09-05 启动并全部完成；容量固定 1024，使用 Conda
解释器 `/home/ymt200120/miniforge3/envs/maniskill/bin/python`，并已解析到冻结的
ManiSkill source（smoke 流程按用户 override 跳过）。三个 seed 均为从头训练
（`checkpoint=None`），每个 seed 195 iterations、9,984,000 actual steps；三个
final checkpoint 均在训练完成后由 `evaluate_experiment_b.py` 独立评估（evaluation
seed 0、单环境、deterministic、video off、恰好 20 completed episodes）。

| training seed | target run directory | evaluation JSON | completed episodes | success_once | success_at_end | mean return | mean reward |
|---:|---|---|---:|---:|---:|---:|---:|
| 0 | `runs/experiment_b_pickcube_s0_1024envs_10m/` | [`results/experiment_b/evaluations/seed0.json`](../results/experiment_b/evaluations/seed0.json) | 20 | 15.00% | 15.00% (3/20) | 23.764 | 0.4753 |
| 1 | `runs/experiment_b_pickcube_s1_1024envs_10m/` | [`results/experiment_b/evaluations/seed1.json`](../results/experiment_b/evaluations/seed1.json) | 20 | 15.00% | 5.00% (1/20) | 22.182 | 0.4436 |
| 2 | `runs/experiment_b_pickcube_s2_1024envs_10m/` | [`results/experiment_b/evaluations/seed2.json`](../results/experiment_b/evaluations/seed2.json) | 20 | 25.00% | 20.00% (4/20) | 23.999 | 0.4800 |
| mean | — | — | 60 | 18.33% | 13.33% | 23.315 | 0.4663 |
| sample std | — | — | — | 5.77 pp | 7.64 pp | 0.988 | 0.0198 |

汇总 CSV（由 raw samples 重算）：
[`results/experiment_b/pickcube_experiment_b_summary.csv`](../results/experiment_b/pickcube_experiment_b_summary.csv)。

验收与 warning：

- `Experiment B technical acceptance: PASS.` 详见
  [`results/experiment_b/EXPERIMENT_B_ACCEPTANCE.md`](../results/experiment_b/EXPERIMENT_B_ACCEPTANCE.md)
  （Experiment B 专项验收套件 61/61 通过；最终 targeted suite 以仓库当前状态为准）。
- WARNING（non-blocking）：seed 1 观测到 transient approx_kl 峰值 ≈ 8.0419（seed 0
  ≈ 0.64，seed 2 ≈ 1.31），高于 target_kl=0.1；相邻更新回落、全流有限、训练完成。
  仅作为训练动力学 warning 记录，不建立 KL 与低 success 之间的因果关系，也未因此
  调整冻结的 PPO 协议。

相关：RGB-D 对照实验见 [`notes/07_experiment_c.md`](07_experiment_c.md)。
