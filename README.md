# ManiSkill PickCube PPO Baseline

## 项目简介

本项目基于 ManiSkill 3.0.1 的官方 PPO baseline，在 `PickCube-v1` 环境中训练 Panda 机械臂完成“接近方块—抓取—搬运到目标—保持静止”的任务，并通过阶段 checkpoint、独立评估、训练曲线和视频分析观察策略的学习过程。

本项目的重点不是从零实现 PPO，而是完成一个可复现的机器人强化学习最小闭环：

```text
理解任务 → 运行训练 → 保存 checkpoint → 独立评估 → 对比结果 → 分析视频
```

## Key Results

> **3 training seeds · 59/60 successful evaluation episodes · 98.33% ± 2.89% final success**

- `success_at_end`：seed 0 / 1 / 2 分别为 100% / 100% / 95%；
- 统一 evaluation seed 0，每个 checkpoint 独立评估 20 episodes；
- [观看代表性 Demo（MP4）](results/videos/pickcube_ppo_seed0_demo.mp4)；
- [查看完整技术报告](report/report.md)。
- [打开 PPO 交互式复习课](review/ppo_review.html)：从 PickCube 项目现场推导 Actor/Critic、rollout、GAE、PPO loss 与更新，并附 16 道客观题和 4 道口述题。

## Quick Start

下面的流程面向全新 clone。训练需要支持 CUDA 的 NVIDIA GPU；PyTorch 请先按[官方安装页](https://pytorch.org/get-started/locally/)选择与本机 CUDA 环境匹配的版本。

```bash
git clone https://github.com/ymt200120/maniskill-pickcube-ppo.git
cd maniskill-pickcube-ppo

conda create -n maniskill python=3.11 -y
conda activate maniskill
python -m pip install --upgrade pip
# 此处先按 PyTorch 官网安装适合本机的 CUDA 版本

git clone https://github.com/haosulab/ManiSkill.git source_code/ManiSkill
git -C source_code/ManiSkill checkout 42b68244c1497cef889b04c4f4a78aa01c927f4e
python -m pip install -e source_code/ManiSkill
python -m pip install tensorboard

export MANISKILL_REPO="$PWD/source_code/ManiSkill"
python scripts/inspect_env.py --render-mode none
```

本实验使用的包版本为 ManiSkill 3.0.1。由于原实验源码来自不含 `.git` 历史的 `main` 快照，我额外比对了官方 PPO、PickCube 与 Panda 三个关键文件；它们与上述 commit 的文件一致，因此 Quick Start 固定到该 commit，而不是只依赖会随时间移动的 `main` 分支。

最短 smoke training：

```bash
PPO_SCRIPT="$MANISKILL_REPO/examples/baselines/ppo/ppo.py"
python -u "$PPO_SCRIPT" \
  --env-id PickCube-v1 --num-envs 256 --num-steps 50 \
  --update-epochs 4 --num-minibatches 8 --total-timesteps 256_000 \
  --num-eval-envs 8 --num-eval-steps 50 --seed 0 \
  --exp-name pickcube_smoke_s0 --no-capture-video
```

运行下文的 10M-step 命令即可复现完整训练设置。checkpoint 未放入 Git 历史，目前请先训练生成 `runs/<experiment>/final_ckpt.pt`；若后续发布 Release，将在本节补充下载链接。


## 环境

- OS：Ubuntu 24.04.4 LTS
- Python：3.11.15
- PyTorch：2.13.0+cu130
- ManiSkill：3.0.1
- GPU：NVIDIA GeForce RTX 4070 Ti SUPER 16 GB
- Conda 环境：`maniskill`

详细环境记录见 [`notes/00_setup.md`](notes/00_setup.md)。

## 任务与算法

- Task：`PickCube-v1`
- Observation：`state`，每个环境42维状态向量
- Control：`pd_joint_delta_pos`，8维动作
- Reward：`normalized_dense`
- Algorithm：PPO
- Training seeds：0、1、2
- Parallel environments：1024
- Planned timesteps：10,000,000
- Actual timesteps：每个 seed 9,984,000（195 iterations）

成功条件不是“看起来碰到绿色目标”即可，而是方块与目标的三维距离不超过2.5 cm，并且机器人足够静止。任务与 reward 的详细解释见 [`notes/01_task_understanding.md`](notes/01_task_understanding.md)。

PPO 的 Actor、Critic、rollout、GAE、loss 与 optimizer 源码导读见 [`notes/04_ppo_code_reading.md`](notes/04_ppo_code_reading.md)。

42 维 state 的逐字段来源、展平顺序及真实可获取性见 [`notes/05_observation_audit.md`](notes/05_observation_audit.md)。审计结论是：当前 state baseline 含物体位姿、相对位置和理想化抓取判定等 privileged information，不能等同于 RGB/RGB-D 或真实机器人可直接获得的 observation。

## 项目结构

```text
maniskill-pickcube-ppo/
  README.md
  notes/                       # 环境、任务、baseline 与实验分析
  review/                      # 可直接打开的交互式 PPO 复习材料
  scripts/                     # 环境检查、评估、轨迹诊断与多seed脚本
  source_code/ManiSkill-main/  # 固定 commit 的官方源码，公开仓库中忽略
  runs/                        # 本地checkpoint与TensorBoard，公开仓库中忽略
  results/
    logs/                      # 训练和独立评估日志
    curves/                    # 训练曲线 PNG 与 CSV
    videos/                    # 最终 Demo
    tables/                    # checkpoint 对比表
    traces/                    # 单回合逐步轨迹 CSV
  report/report.md             # 技术报告
```

## 训练与评估

从项目根目录运行完整 10M-step 训练：

```bash
export MANISKILL_REPO="${MANISKILL_REPO:-$PWD/source_code/ManiSkill}"
PPO_SCRIPT="$MANISKILL_REPO/examples/baselines/ppo/ppo.py"

python -u "$PPO_SCRIPT" \
  --env-id PickCube-v1 --num-envs 1024 --num-steps 50 \
  --update-epochs 8 --num-minibatches 32 --total-timesteps 10_000_000 \
  --eval-freq 25 --num-eval-envs 8 --num-eval-steps 50 \
  --seed 0 --exp-name pickcube_ppo_s0_10m --capture-video \
  2>&1 | tee results/logs/pickcube_ppo_s0_10m.log
```

评估训练生成的最终 checkpoint：

```bash
python -u "$PPO_SCRIPT" \
  --env-id PickCube-v1 --evaluate \
  --checkpoint runs/pickcube_ppo_s0_10m/final_ckpt.pt \
  --num-envs 1 --num-eval-envs 1 --num-eval-steps 1000 \
  --seed 0 --no-capture-video \
  2>&1 | tee results/logs/pickcube_ppo_s0_10m_final_ckpt_eval.log
```

完整配置见 [`notes/02_baseline.md`](notes/02_baseline.md)。`scripts/run_multiseed.sh 0 1 2` 可指定任意 seed 列表；不传参数时默认运行 1、2，以保留原实验中 seed 0 已先完成的流程。汇总使用 [`scripts/summarize_multiseed.py`](scripts/summarize_multiseed.py)。

## 结果

### 单次训练中的 checkpoint 对比

以下为 training seed 0 中三个 checkpoint 的独立评估结果。每组使用 evaluation seed 0，运行20个 episodes：

| 模型阶段 | 训练步数 | `success_once` | `success_at_end` | 平均 episode return |
|---|---:|---:|---:|---:|
| 初始 `ckpt_1` | 0 | 0% | 0% | 3.388 |
| 中期 `ckpt_51` | 2,560,000 | 45% | 35% | 27.663 |
| 最终 `final_ckpt` | 9,984,000 | 100% | 100% | 40.173 |

### 多训练 seed 结果

在完全相同的训练配置下，分别使用 training seed 0、1、2 从头训练；三个最终 checkpoint 均使用 evaluation seed 0 独立评估20个 episodes：

| Training seed | `success_once` | `success_at_end` | 成功回合 | 平均 episode return |
|---:|---:|---:|---:|---:|
| 0 | 100% | 100% | 20/20 | 40.173 |
| 1 | 100% | 100% | 20/20 | 40.109 |
| 2 | 95% | 95% | 19/20 | 38.549 |
| 三 seed 均值 | 98.33% | 98.33% | 59/60 | 39.611 |
| seed 间样本标准差 | 2.89% | 2.89% | — | 0.920 |

三次训练均获得较高最终成功率，说明该配置在本次三个 seed 下总体稳定；但 seed 数量和每个 seed 的评估回合仍然有限，不能据此宣称对所有随机初始化或初始状态都能稳定成功。

完整多 seed 数据：[CSV](results/tables/pickcube_ppo_multiseed_summary.csv)

![PickCube PPO evaluation curves](results/curves/pickcube_ppo_s0_10m_eval_curves.png)

曲线数据：[CSV](results/curves/pickcube_ppo_s0_10m_eval_metrics.csv)  
详细实验分析：[`notes/03_experiments.md`](notes/03_experiments.md)
完整技术报告：[`report/report.md`](report/report.md)

## Demo

[查看 PickCube PPO Demo](results/videos/pickcube_ppo_seed0_demo.mp4)

该视频来自7.68M步的 `ckpt_151` 阶段评估：8/8 episodes 成功，平均 episode return 为41.192，是训练阶段评估中最高的一次。它用作代表性后期策略演示；最终 checkpoint 的定量结论来自单独进行的20回合评估。

## 主要发现

1. 初始策略基本处于待机状态，无法完成接近和抓取。
2. 到2.56M步时，策略已经学会抓住方块并竖直抬起，但完整放置仍不稳定。视频中有3个画面看似与绿色目标重合，而环境只判定2/8成功，说明二维视觉重合不能代替三维距离和静止条件。
3. 后期策略动作平稳、直接，基本没有明显抖动或多余动作；但8.96M步阶段仍出现1/8在末尾掉落，说明 `success_once` 和 `success_at_end` 有必要分别记录。
4. 三个训练 seed 的最终 checkpoint 在统一评估中分别达到100%、100%和95%的 `success_at_end`，共成功59/60回合；结果支持“当前配置总体稳定”，但不能推广到视觉输入、真实机器人或其他任务。

## Checkpoint

Seed 0 最终 checkpoint 不直接写入 Git 历史，目前暂未公开下载。为便于以后核验，已记录本地文件信息：

- 文件：`pickcube_ppo_seed0_final_ckpt.pt`
- SHA256：`0bdcb62aec13dcd58f491fe6c015b7d6a88d7646c61628f99477bf7be7f4bb15`
- 对应配置：9,984,000 actual timesteps、training seed 0、state observation、`pd_joint_delta_pos`

如后续发布，可在上面的评估命令中把 `--checkpoint` 改为下载文件的实际路径。checkpoint 只包含 Actor/Critic 模型参数，不是可无损续训的完整训练现场。

## 当前局限

- 当前仅完成3个训练 seed、每个20回合评估，统计规模仍然有限；
- 使用的是数值 state observation，不是 RGB/RGB-D 视觉输入；
- 任务仅为仿真中的 PickCube，没有验证真实机器人迁移；
- 训练期间没有保存准确的峰值显存数据。

## 许可证

本仓库原创脚本与文档采用 [MIT License](LICENSE)。ManiSkill 源码、环境和资产不属于本仓库授权范围，分别遵循 [ManiSkill 官方仓库](https://github.com/haosulab/ManiSkill)所声明的许可证。

## 后续计划

1. 对 seed 2 的失败回合进行轨迹诊断；
2. 在控制其他变量不变的前提下设计小型消融；
3. 在完成当前报告后，再决定是否扩展到 PushCube 或 StackCube。
