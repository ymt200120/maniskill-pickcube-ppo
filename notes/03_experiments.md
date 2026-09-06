# 实验记录：训练阶段 checkpoint 对比

## 实验目标

回答问题：在同一次 seed 0 的 PPO 训练中，随着训练步数增加，PickCube 策略的平均回报和成功率是否提高？

## 实验设计

这里比较的是同一次正式训练保存的三个 checkpoint，不是三次独立训练。这样可以观察同一策略的学习过程，但不能回答不同 seed 之间是否稳定。

### 命名边界：历史 checkpoint 阶段 vs 当前 observation experiments

本文的 A/B/C 是这次 state baseline 内部的**历史 checkpoint 阶段标签**：A=初始、
B=中期、C=最终。它们不是当前按 observation 划分的正式实验编号。当前
Observation Experiments 的编号固定为：A=`state` baseline（见
[`notes/02_baseline.md`](02_baseline.md)）、B=RGB+state（见
[`notes/06_experiment_b.md`](06_experiment_b.md)）、C=RGB-D+state（见
[`notes/07_experiment_c.md`](07_experiment_c.md)）。下文称“阶段 A/B/C”时，均指
本节的历史 checkpoint 对比，不指后两项视觉实验。

每个 checkpoint 都使用 evaluation seed 0、1 个并行评估环境、1000 个总评估步数。PickCube 每个 episode 最多50步，因此每组得到20个 episodes。

| checkpoint 阶段（历史标签） | checkpoint | 训练步数 | 任务 | obs_mode | reward_mode | 训练 seed | `success_at_end` |
|---|---|---:|---|---|---|---:|---:|
| 阶段 A：初始 | `ckpt_1.pt` | 0 | PickCube-v1 | state | normalized_dense | 0 | 0% |
| 阶段 B：中期 | `ckpt_51.pt` | 2,560,000 | PickCube-v1 | state | normalized_dense | 0 | 35% |
| 阶段 C：最终 | `final_ckpt.pt` | 9,984,000 | PickCube-v1 | state | normalized_dense | 0 | 100% |

## 执行命令

三个 checkpoint 都来自 `notes/02_baseline.md` 中记录的同一次正式训练。独立评估命令只有 checkpoint 路径和日志文件名不同。

### Checkpoint 阶段 A（历史标签）：初始 checkpoint

> 历史命令（保留原始输出路径）：该命令块来自旧版 checkpoint 记录，
> `tee results/logs/...` 原样保留以维护 provenance；当前归档日志见
> `results/experiment_a/logs/pickcube_ppo_s0_10m_ckpt_1_eval.log`。

```bash
python -u $MANISKILL_REPO/examples/baselines/ppo/ppo.py   --env-id PickCube-v1   --evaluate   --checkpoint runs/pickcube_ppo_s0_10m/ckpt_1.pt   --num-envs 1   --num-eval-envs 1   --num-eval-steps 1000   --seed 0   --no-capture-video   2>&1 | tee results/logs/pickcube_ppo_s0_10m_ckpt_1_eval.log
```

### Checkpoint 阶段 B（历史标签）：中期 checkpoint

> 历史命令（保留原始输出路径）：该命令块来自旧版 checkpoint 记录，
> `tee results/logs/...` 原样保留以维护 provenance；当前归档日志见
> `results/experiment_a/logs/pickcube_ppo_s0_10m_ckpt_51_eval.log`。

```bash
python -u $MANISKILL_REPO/examples/baselines/ppo/ppo.py   --env-id PickCube-v1   --evaluate   --checkpoint runs/pickcube_ppo_s0_10m/ckpt_51.pt   --num-envs 1   --num-eval-envs 1   --num-eval-steps 1000   --seed 0   --no-capture-video   2>&1 | tee results/logs/pickcube_ppo_s0_10m_ckpt_51_eval.log
```

### Checkpoint 阶段 C（历史标签）：最终 checkpoint

> 历史命令（保留原始输出路径）：该命令块来自旧版 checkpoint 记录，
> `tee results/logs/...` 原样保留以维护 provenance；当前归档日志见
> `results/experiment_a/logs/pickcube_ppo_s0_10m_final_ckpt_eval.log`。

```bash
python -u $MANISKILL_REPO/examples/baselines/ppo/ppo.py   --env-id PickCube-v1   --evaluate   --checkpoint runs/pickcube_ppo_s0_10m/final_ckpt.pt   --num-envs 1   --num-eval-envs 1   --num-eval-steps 1000   --seed 0   --no-capture-video   2>&1 | tee results/logs/pickcube_ppo_s0_10m_final_ckpt_eval.log
```

## 实验结果

### 曲线

TensorBoard 原始日志：

```text
runs/pickcube_ppo_s0_10m/events.out.tfevents.1785042393.Kydio.26766.0
```

曲线图片：`results/experiment_a/curves/pickcube_ppo_s0_10m_eval_curves.png`

对应数据：`results/experiment_a/curves/pickcube_ppo_s0_10m_eval_metrics.csv`

### 三个 checkpoint 的独立评估

| checkpoint 阶段（历史标签） | 训练步数 | `success_once` | `success_at_end` | 平均 episode return | 平均每步 reward |
|---|---:|---:|---:|---:|---:|
| 阶段 A：初始（历史标签） | 0 | 0% | 0% | 3.388 | 0.068 |
| 阶段 B：中期（历史标签） | 2,560,000 | 45% | 35% | 27.663 | 0.553 |
| 阶段 C：最终（历史标签） | 9,984,000 | 100% | 100% | 40.173 | 0.803 |

当前归档日志：

```text
results/experiment_a/logs/pickcube_ppo_s0_10m_ckpt_1_eval.log
results/experiment_a/logs/pickcube_ppo_s0_10m_ckpt_51_eval.log
results/experiment_a/logs/pickcube_ppo_s0_10m_final_ckpt_eval.log
```

## 分析

### 训练步数增加后，成功率是否提高？

提高了。在相同的评估设置下，`success_at_end` 从初始模型的0%，提高到中期模型的35%，最终达到100%；平均 episode return 也从3.388提高到27.663和40.173。这说明策略不只是偶然碰到目标，而是在训练过程中逐渐学会了能获得更高累计奖励的动作。

### 有没有早期提升快、后期变慢？

有这种趋势。训练内评估显示：

- 0步时成功率为0；
- 1.28M步时开始出现成功；
- 2.56M步时仍只有25%；
- 3.84M步时第一次在当次8个评估 episodes 中达到100%；
- 此后大部分评估保持在较高水平，主要表现为 return 的小幅波动。

这说明前期是从“不会做”到“学会完整流程”，后期更多是在提高稳定性和动作质量。不过训练内评估每次只有8个 episodes，不能对小幅波动作过度解释。

### `success_once` 和 `success_at_end` 为什么可能不同？

中期 checkpoint 的 `success_once=45%`，但 `success_at_end=35%`。这说明有一部分 episode 曾在某个时刻满足成功条件，却没有把成功状态维持到最后。数值本身不能确定具体原因；可能是随后又移动了方块或机械臂没有保持静止，需要结合视频确认。

### 不同 seed 之间差异大不大？

在完全相同配置下补充 training seed 1、2，并与 seed 0 使用相同 evaluation seed 0、相同20回合设置独立评估：

| Training seed | `success_once` | `success_at_end` | 成功回合 | 平均 return |
|---:|---:|---:|---:|---:|
| 0 | 100% | 100% | 20/20 | 40.173 |
| 1 | 100% | 100% | 20/20 | 40.109 |
| 2 | 95% | 95% | 19/20 | 38.549 |
| 均值 | 98.33% | 98.33% | 59/60 | 39.611 |
| seed 间样本标准差 | 2.89% | 2.89% | — | 0.920 |

三个训练 seed 的最终表现接近，说明当前配置在本次有限样本下总体稳定；seed 2 的一次失败也说明不能宣称普遍100%成功。完整数据见 `results/experiment_a/tables/pickcube_ppo_multiseed_summary.csv`。

### 哪种 reward mode 更稳定？

本实验不能回答。三组都使用 `normalized_dense`，没有比较 sparse reward 或其他 reward mode。

## 失败分析

### 失败案例 1：初始 checkpoint

- 现象：`0.mp4` 中机械臂基本处于待机状态，没有执行明显的接近或抓取动作；20个独立评估 episodes 也全部失败，平均 return 只有3.388。
- 原因分析：模型处于随机初始化附近，还没有学会能持续获得接近奖励的有效策略。

### 失败案例 2：中期 checkpoint

- 现象：`2.mp4` 中所有画面都能抓住方块并竖直向上提起，其中3个画面从当前相机视角看，方块与绿色目标标记发生了重合；但该视频对应的训练内评估只记录到2/8成功。另一次20回合独立评估得到 `success_once=45%`、`success_at_end=35%`。
- 原因分析：策略已经学会“抓住并抬起”这一子技能，但 PickCube 的完整成功还要求三维距离不超过2.5 cm，并且机器人保持静止。第三个肉眼看似重合的画面，可能存在深度方向距离，也可能没有满足静止条件；当前视频不足以区分二者，因此定量结论以环境 `success` 指标为准。

### 失败案例 3：后期偶发掉落

- 现象：`7.mp4` 中动作整体平稳、直接且没有明显多余动作，但8个画面中有1个在视频快结束时掉落。
- 指标对应：该阶段 `success_once=100%`、`success_at_end=87.5%`，说明8个回合都曾达到成功条件，其中1个没有维持到最后。
- 原因分析：仅凭视频可以确认“末尾掉落”，但不能进一步断定是夹爪力度、接触扰动还是动作输出导致；若要定位机制，需要记录夹爪状态、方块位置和逐步 action。

## 结论

本次 checkpoint 对比表明，在相同任务、reward、训练 seed 和评估设置下，PPO 策略随着训练步数增加，PickCube 的成功率和平均累计奖励都明显提高。初始模型不会完成任务，中期模型能够偶尔完成但不稳定，最终模型在本次20个 episodes 中全部成功。这个结果证明本次 baseline 已经跑通了“训练—保存 checkpoint—独立评估—对比分析”的最小闭环，但还不能证明不同随机 seed、不同 observation 或其他任务下同样稳定。

## 备注

- 三次误启动的默认 seed 1 训练使用了不同的 `num_envs` 和 `update_epochs`，不具备严格可比性，因此没有纳入本表。
- 训练曲线、阶段视频分析、最终 Demo 和 README 已完成；完整技术报告见 `report/report.md`。
