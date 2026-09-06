# Baseline 复现记录

## 基本设置

- 日期：2026-07-26
- ManiSkill 版本：3.0.1
- PyTorch：2.13.0+cu130
- GPU：NVIDIA GeForce RTX 4070 Ti SUPER 16 GB
- 任务：`PickCube-v1`
- `obs_mode`：`state`
- `control_mode`：`pd_joint_delta_pos`
- `reward_mode`：`normalized_dense`
- 算法：官方 ManiSkill PPO baseline
- `num_envs`：1024
- `num_eval_envs`：8（训练阶段评估）
- `num_steps`：50
- `update_epochs`：8
- `num_minibatches`：32
- 计划 `total_timesteps`：10,000,000
- 实际采样步数：9,984,000
- PPO iterations：195
- seed：0

实际步数少于计划值是因为：

```text
每次 iteration 采样 1024 × 50 = 51,200 步
10,000,000 // 51,200 = 195 iterations
195 × 51,200 = 9,984,000 步
```

## 训练命令

命令从项目根目录运行：

> 历史命令（保留原始输出路径）：下面的命令块记录 2026-07-26 的实际执行，
> 因而保留当时的 `tee results/logs/...` 路径，不把历史 provenance 改写。
> 当前归档位于 `results/experiment_a/logs/`。

```bash
python -u $MANISKILL_REPO/examples/baselines/ppo/ppo.py   --env-id PickCube-v1   --num-envs 1024   --num-steps 50   --update-epochs 8   --num-minibatches 32   --total-timesteps 10_000_000   --eval-freq 25   --num-eval-envs 8   --num-eval-steps 50   --seed 0   --exp-name pickcube_ppo_s0_10m   --capture-video   2>&1 | tee results/logs/pickcube_ppo_s0_10m.log
```

## 训练结果

- 最终独立评估 `success_once`：1.0（100%）
- 最终独立评估 `success_at_end`：1.0（100%）
- 最终独立评估平均 episode return：40.173
- 最终独立评估平均每步 reward：0.803
- 独立评估 episode 数：20
- 平均 episode 长度：50 步
- 训练耗时：约 7 分多钟。`ckpt_1.pt` 与 `final_ckpt.pt` 的文件时间相差约 7 分 11 秒；这只是粗略估计，不包含启动和之后的独立评估时间。
- 训练显存占用：本次未记录，不能用训练结束后的空闲显存代替。
- 最终 checkpoint：`runs/pickcube_ppo_s0_10m/final_ckpt.pt`
- 当前归档日志：`results/experiment_a/logs/pickcube_ppo_s0_10m.log`

## 训练过程中的阶段评估

训练时每隔 25 iterations 进行一次评估，每次评估 8 个 episode：

| global step | checkpoint | success_once | success_at_end | 平均 return |
|---:|---|---:|---:|---:|
| 0 | `ckpt_1.pt` | 0.000 | 0.000 | 2.922 |
| 1,280,000 | `ckpt_26.pt` | 0.125 | 0.125 | 18.827 |
| 2,560,000 | `ckpt_51.pt` | 0.250 | 0.250 | 24.192 |
| 3,840,000 | `ckpt_76.pt` | 1.000 | 1.000 | 38.573 |
| 5,120,000 | `ckpt_101.pt` | 1.000 | 1.000 | 38.547 |
| 6,400,000 | `ckpt_126.pt` | 1.000 | 1.000 | 40.068 |
| 7,680,000 | `ckpt_151.pt` | 1.000 | 1.000 | 41.192 |
| 8,960,000 | `ckpt_176.pt` | 1.000 | 0.875 | 38.477 |

由于每次训练内评估只有 8 个 episode，单个 checkpoint 的 0.125 波动就相当于一个 episode，不能把小幅下降直接解释为策略明显退化。

## 训练曲线

TensorBoard 原始日志：

```text
runs/pickcube_ppo_s0_10m/events.out.tfevents.1785042393.Kydio.26766.0
```

查看命令：

```bash
tensorboard --logdir runs/pickcube_ppo_s0_10m --port 6006
```

已导出曲线：`results/experiment_a/curves/pickcube_ppo_s0_10m_eval_curves.png`

对应数据：`results/experiment_a/curves/pickcube_ppo_s0_10m_eval_metrics.csv`

## 最终 checkpoint 独立评估

评估命令：

> 历史命令（保留原始输出路径）：下面的 `tee results/logs/...` 是当时实际
> 写出的路径，原样保留；当前评估日志归档为
> `results/experiment_a/logs/pickcube_ppo_s0_10m_final_ckpt_eval.log`。

```bash
python -u $MANISKILL_REPO/examples/baselines/ppo/ppo.py   --env-id PickCube-v1   --evaluate   --checkpoint runs/pickcube_ppo_s0_10m/final_ckpt.pt   --num-envs 1   --num-eval-envs 1   --num-eval-steps 1000   --seed 0   --no-capture-video   2>&1 | tee results/logs/pickcube_ppo_s0_10m_final_ckpt_eval.log
```

| 指标 | 值 |
|---|---:|
| `success_once` | 1.0 |
| `success_at_end` | 1.0 |
| 平均 episode return | 40.173 |
| 平均每步 reward | 0.803 |
| 平均 episode 长度 | 50 |
| 评估 episodes | 20 |

## 失败现象

目前能从数值结果确定：

- 初始 `ckpt_1` 在20次独立评估中全部失败；
- 中期 `ckpt_51` 有45%的 episode 曾经成功，但结束时只有35%仍保持成功；
- 最终 checkpoint 在本次20次独立评估中全部成功。

阶段视频的人工观察结果：

| 视频 | 对应阶段 | 观察到的行为 | 与指标的对应关系 |
|---|---|---|---|
| `0.mp4` | `ckpt_1`，0步 | 8个画面中的机械臂都没有执行明显动作，基本处于待机状态，也没有抓取方块 | `success_once=0`，说明初始策略没有完成任务 |
| `2.mp4` | `ckpt_51`，2.56M步 | 所有画面都能抓住方块并竖直向上提起；其中3个画面里，方块从当前相机视角看与绿色目标标记发生了重合 | 策略已经学会“抓取和抬起”这一子技能；但当次日志只判定2/8成功，说明视觉上的二维重合不能直接替代模拟器的三维成功条件 |
| `7.mp4` | `ckpt_176`，8.96M步 | 动作整体平稳、直接，没有明显多余动作；8个画面中有1个在视频快结束时掉落 | 与 `success_once=100%`、`success_at_end=87.5%` 完全一致：8个回合都曾成功，但1个没有保持到最后 |

据此填写失败现象：

- 是否抓不到物体：初始策略没有采取有效动作；中期以后已能稳定抓住并抬起；
- 是否抓起后掉落：后期 `7.mp4` 中观察到1个回合在末尾掉落；
- 是否移动方向错误：所看三个阶段视频中没有观察到明显反向运动；
- 是否动作抖动：后期动作基本平稳，没有明显抖动或多余动作。

`2.mp4` 中“肉眼看到3个重合”与日志“2/8成功”也不矛盾。视频是二维投影，人眼看到方块和绿色目标标记重合时，二者在深度方向仍可能有距离；此外，源码还要求三维距离不超过2.5 cm且机器人保持静止。仅凭视频不能确定第3个画面具体未满足哪一项，应以环境返回的 `success` 为定量判据。

需要注意：`7.mp4` 对应的是8.96M步的 `ckpt_176`，不是 `final_ckpt` 的20回合独立评估视频。因此“末尾有1个掉落”与最终 checkpoint 的20回合全部成功并不矛盾。

## 我目前的理解

这个 baseline 学会了：

- 根据 42 维状态判断机器人、方块和目标的相对关系；
- 输出 8 维动作控制 7 个机械臂关节和夹爪；
- 依次完成接近、抓取、搬运、放置和停止；
- 在本次 seed 0、20 episodes 的独立评估中稳定完成 PickCube。

它还没有证明：

- 换一个训练 seed 后仍然一定得到相同结果；
- 换成 RGB/RGB-D 视觉输入后仍然有效；
- 能解决 PushCube、StackCube 或真实机器人任务；
- 20次成功等于对所有初始状态都100%成功。

## 备注

- `checkpoint` 是策略网络和价值网络参数的快照。本脚本保存的是模型参数，不是包含优化器、当前 iteration 和随机数状态的完整训练现场。
- 三次误启动的默认 seed 1 训练使用了不同配置，不纳入本次正式 baseline。
