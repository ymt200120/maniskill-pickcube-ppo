# ManiSkill PickCube PPO Baseline

## 项目简介

本项目基于 ManiSkill 3.0.1 的官方 PPO baseline，在 `PickCube-v1` 环境中训练 Panda 机械臂完成“接近方块—抓取—搬运到目标—保持静止”的任务，并通过阶段 checkpoint、独立评估、训练曲线和视频分析观察策略的学习过程。

本项目的重点不是从零实现 PPO，而是完成一个可复现的机器人强化学习最小闭环：

```text
理解任务 → 运行训练 → 保存 checkpoint → 独立评估 → 对比结果 → 分析视频
```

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

## 项目结构

```text
maniskill-pickcube-summer/
  README.md
  notes/                       # 环境、任务、baseline 与实验分析
  scripts/                     # 环境检查、评估、轨迹诊断与多seed脚本
  source_code/ManiSkill-main/  # 本地官方源码副本，公开仓库中忽略
  runs/                        # 本地checkpoint与TensorBoard，公开仓库中忽略
  results/
    logs/                      # 训练和独立评估日志
    curves/                    # 训练曲线 PNG 与 CSV
    videos/                    # 最终 Demo
    tables/                    # checkpoint 对比表
    traces/                    # 单回合逐步轨迹 CSV
  report/report.md             # 技术报告
```

## 训练命令

从项目根目录运行：

```bash
python -u source_code/ManiSkill-main/examples/baselines/ppo/ppo.py --env-id PickCube-v1 --num-envs 1024 --num-steps 50 --update-epochs 8 --num-minibatches 32 --total-timesteps 10_000_000 --eval-freq 25 --num-eval-envs 8 --num-eval-steps 50 --seed 0 --exp-name pickcube_ppo_s0_10m --capture-video 2>&1 | tee results/logs/pickcube_ppo_s0_10m.log
```

完整配置和评估命令见 [`notes/02_baseline.md`](notes/02_baseline.md)。 多训练 seed 的顺序复现脚本为 [`scripts/run_multiseed.sh`](scripts/run_multiseed.sh)，汇总脚本为 [`scripts/summarize_multiseed.py`](scripts/summarize_multiseed.py)。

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

## 当前局限

- 当前仅完成3个训练 seed、每个20回合评估，统计规模仍然有限；
- 使用的是数值 state observation，不是 RGB/RGB-D 视觉输入；
- 任务仅为仿真中的 PickCube，没有验证真实机器人迁移；
- 训练期间没有保存准确的峰值显存数据。

## 后续计划

1. 对 seed 2 的失败回合进行轨迹诊断；
2. 在控制其他变量不变的前提下设计小型消融；
3. 在完成当前报告后，再决定是否扩展到 PushCube 或 StackCube。
