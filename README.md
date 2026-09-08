[English](README_en.md) | [中文](README.md)

# ManiSkill PickCube PPO 研究

这是一个可复现的 ManiSkill PickCube PPO 研究项目，用于比较三种策略输入：特权状态、RGB + 本体感知，以及 RGB-D + 本体感知；每种设置均使用三个训练随机种子。

本仓库在同一任务和同一套名义上的 10M 步 PPO 配置下保留了三个实验：

| 实验 | 策略输入 | 各训练随机种子的最终 `success_at_end` | 均值 ± 样本标准差 | 平均回报 |
|---|---|---:|---:|---:|
| A | 42D 特权状态；策略网络和价值网络使用独立的 MLP | 100% / 100% / 95% | 98.33% ± 2.89 pp | 39.611 ± 0.920 |
| B | RGB `128×128×3` `uint8` + 28D 状态 | 15% / 5% / 20% | 13.33% ± 7.64 pp | 23.315 ± 0.988 |
| C | B + 深度 `128×128×1` `int16` | 10% / 5% / 10% | 8.33% ± 2.89 pp | 23.017 ± 0.325 |

每个最终检查点都在评估随机种子 0、单个环境和 20 个已完成回合上进行确定性评估。`success_once` 表示一个回合中至少成功一次；`success_at_end` 表示最终步的指标。这些是针对该固定实验协议的描述性结果，不代表具备广泛泛化能力或统计显著性。

## 快速开始

以下命令假定已配置支持 CUDA 的 NVIDIA 环境。源码检出目录特意命名为 `source_code/ManiSkill-main`；本仓库记录的上游锚点提交为 `42b68244c1497cef889b04c4f4a78aa01c927f4e`。实验脚本还会额外校验其使用文件的哈希值。

```bash
git clone https://github.com/haosulab/ManiSkill.git source_code/ManiSkill-main
git -C source_code/ManiSkill-main checkout 42b68244c1497cef889b04c4f4a78aa01c927f4e
python -m pip install -e source_code/ManiSkill-main
python -m pip install tensorboard
export MANISKILL_REPO="$PWD/source_code/ManiSkill-main"
```

以可编辑方式安装 ManiSkill 源码检出版本之前，请先安装与本机 CUDA 驱动匹配的 PyTorch 构建版本。记录的环境为 Python 3.11、ManiSkill 3.0.1 和 PyTorch 2.13.0+cu130；环境来源说明见 [`notes/00_setup.md`](notes/00_setup.md)。

### 1. 环境验证（开销低）

此步骤不会创建训练运行，并会检查 `PickCube-v1` 能否重置和执行一步：

```bash
python scripts/inspect_env.py --render-mode none
```

### 2. 冒烟测试（短时运行，不是正式结果）

使用较小的采样/更新预算检查训练路径。该测试仅用于验证流水线，不得与正式的 A/B/C 结果进行比较：

```bash
python scripts/ppo_experiment_b.py --smoke --num-envs 256
# 可选的 RGB-D 封装检查：
python scripts/ppo_experiment_c.py --smoke --num-envs 256
```

### 3. 正式训练（开销较大）

正式运行使用 1024 个并行环境；每个训练随机种子运行 9,984,000 个实际环境步数，共使用三个训练随机种子。运行需要 CUDA PhysX/渲染配置，并会将检查点写入 `runs/`：

```bash
# A：官方 ManiSkill PPO 状态基线
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" \
  bash scripts/run_multiseed.sh 0 1 2

# B：RGB + 本体感知
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" \
  bash scripts/run_experiment_b.sh

# C：RGB-D + 本体感知
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" \
  bash scripts/run_experiment_c.sh
```

不要把冒烟测试作为报告证据。正式的 B/C 运行脚本拒绝覆盖已有的运行目录和结果目录；所有正式 A/B/C 评估均针对每个训练随机种子使用 20 个已完成回合。

## 仓库结构

```text
README.md
notes/                         # 环境设置、任务、协议与观测审计
scripts/                       # 验证、运行脚本、评估与汇总
source_code/ManiSkill-main/    # 被忽略的固定版本 ManiSkill 源码检出目录
runs/                          # 被忽略的检查点和 TensorBoard 输出
results/
  experiment_a/{curves,logs,tables,traces,videos}/
  experiment_b/{evaluations,logs}/
  experiment_c/{evaluations,logs}/
report/report.md               # 当前 A/B/C 技术报告
report/experiment_a_baseline_report.md  # 仅 A 实验的历史报告
review/ppo_review.html         # 交互式 PPO 审阅材料
```

A 实验产物的迁移是有意进行的：旧基线输出现在位于 `results/experiment_a/` 下，避免与 B 或 C 混淆。历史报告保留在 [`report/experiment_a_baseline_report.md`](report/experiment_a_baseline_report.md)；新的综合报告是 [`report/report.md`](report/report.md)，聚焦比较说明见 [`notes/08_abc_comparison.md`](notes/08_abc_comparison.md)。

**冻结后续研究：**[`notes/10_experiment_c_klfix.md`](notes/10_experiment_c_klfix.md)
记录了已完成的 C-KLFix 研究及其独立的
[`技术验收`](results/experiment_c_klfix/EXPERIMENT_C_KLFIX_ACCEPTANCE.md)。

## 观测边界

实验 A 接收模拟器的 42D 状态，其中包括 `is_grasped`、`obj_pose`、`tcp_to_obj_pos` 和 `obj_to_goal_pos`；因此它是一个特权状态基线。实验 B 和 C 除视觉输入外，仅保留 28D 的 `qpos(9) + qvel(9) + tcp_pose(7) + goal_pos(3)`。因此，B 和 C 移除了物体/接触字段以及相对几何字段，但 `goal_pos` 仍然是干净的任务输入，而不是完整的真实机器人感知问题。C 增加了深度，并在其四通道 NatureCNN 内将 RGB 除以 255、深度除以 1024 进行归一化。

A 到 B 的变化不是单变量因果消融：观测内容、网络架构和输入模态都发生了变化。B 到 C 是更接近 RGB 与 RGB-D 的对照，但唯一有依据的结论是固定的 10M 步实验协议下实际观察到的结果。**实现注意事项：**B 和 C 使用相同的名义 PPO 超参数和训练预算，但事后审计发现，两者在已固定的实现中存在目标 KL 提前停止顺序差异；详见 [`notes/08_abc_comparison.md`](notes/08_abc_comparison.md)。

## 现有实验文档

- [`notes/05_observation_audit.md`](notes/05_observation_audit.md)：A 的 42D 逐字段可观测性审计。
- [`notes/06_experiment_b.md`](notes/06_experiment_b.md)：B 的固定实验约定、运行脚本和验收记录。
- [`notes/07_experiment_c.md`](notes/07_experiment_c.md)：C 的固定 RGB-D 实验约定、结果和验收记录。
- [`report/report.md`](report/report.md)：统一研究报告及解释边界。

## 许可证

项目脚本和文档采用 [MIT 许可证](LICENSE)。ManiSkill、其资产以及其源码检出目录仍遵循上游项目的许可证条款。
