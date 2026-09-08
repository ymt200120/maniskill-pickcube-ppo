[English](README_en.md) | [中文](README.md)

# ManiSkill PickCube PPO 研究

这是一个可复现的 ManiSkill PickCube PPO 研究项目，比较特权状态、RGB 和
RGB-D 策略，并记录冻结后的 C-KLFix 修正实验。所有正式结果均来自三个训练
随机种子；每个最终检查点使用评估随机种子 0、单环境、20 个完整回合进行
确定性评估。

> **项目状态：**实验 A/B/C 已冻结为 Phase I；C-KLFix 是独立的冻结后跟进，
> 不会回写或重新定义原始实验。详细结果见
> [`notes/10_experiment_c_klfix.md`](notes/10_experiment_c_klfix.md)，技术完整性见
> [`EXPERIMENT_C_KLFIX_ACCEPTANCE.md`](results/experiment_c_klfix/EXPERIMENT_C_KLFIX_ACCEPTANCE.md)。

## 最新结果

| 实验 | 状态 | 策略输入 | 各训练种子的最终 `success_at_end` | 均值 ± 样本标准差 | 平均回报 ± 样本标准差 |
|---|---|---|---:|---:|---:|
| A | Phase I 冻结 | 42D 特权状态；独立 actor/critic MLP | 100% / 100% / 95% | 98.33% ± 2.89 pp | 39.611 ± 0.920 |
| B | Phase I 冻结 | RGB `128×128×3` + 28D 状态 | 15% / 5% / 20% | 13.33% ± 7.64 pp | 23.315 ± 0.988 |
| C | Phase I 冻结 | RGB-D `128×128×4` + 28D 状态 | 10% / 5% / 10% | 8.33% ± 2.89 pp | 23.017 ± 0.325 |
| C-KLFix | 冻结后跟进 | C 的输入；在 optimizer step 前检查 target KL | 30% / 5% / 5% | 13.33% ± 14.43 pp | 23.283 ± 2.207 |

C-KLFix 的 `success_once` 为 **18.33% ± 23.09 pp**，`success_at_end` 为
**13.33% ± 14.43 pp**。它的三种子均值高于冻结 C，但差异主要由 seed 0
驱动；这只是描述性结果，不是统计显著性或普遍改进的证据。

`success_once` 表示一个回合中至少成功一次；`success_at_end` 表示最终步仍然
成功。原始评估 JSON 和汇总表位于
[`results/experiment_c_klfix/`](results/experiment_c_klfix/)。

## KL 修正与诊断

C-KLFix 只修改 target-KL 的执行语义：严格在 `backward()` 和
`optimizer.step()` 之前检查 `approx_kl > 0.1`；违规 minibatch 不更新参数，
当前 iteration 随即停止。`updates` 因而表示真实 optimizer step 数。

| 变体 | 证据类型 | 点数 | 阈值标记/触发 | terminal KL 均值 | 最大值 | optimizer updates |
|---|---|---:|---:|---:|---:|---:|
| B | TensorBoard terminal KL 推断 | 585 | 422（72.14%） | 0.1370 | 8.0419 | 不可恢复 |
| C | TensorBoard terminal KL 推断 | 585 | 390（66.67%） | 0.1588 | 19.2367 | 不可恢复 |
| C-KLFix | JSONL 直接诊断 | 585 | 418（71.45%） | 0.1389 | 5.0132 | 均值 114.465；中位数 57；范围 7–256 |

B/C 的计数只是 terminal TensorBoard 点满足 `approx_kl > 0.1` 的推断标记，
不能解释为真实 early-stop 次数或 stop 位置；只有 C-KLFix 直接记录触发与更新数。
这些结果也不能证明 KL 顺序是性能差异或 KL spike 的原因。

## 快速开始

需要与本机 CUDA 驱动匹配的 PyTorch 和 NVIDIA 环境。源码目录名及上游提交是
复现约定的一部分：

```bash
git clone https://github.com/haosulab/ManiSkill.git source_code/ManiSkill-main
git -C source_code/ManiSkill-main checkout 42b68244c1497cef889b04c4f4a78aa01c927f4e
python -m pip install -e source_code/ManiSkill-main
python -m pip install tensorboard
export MANISKILL_REPO="$PWD/source_code/ManiSkill-main"
```

记录环境为 Python 3.11、ManiSkill 3.0.1 和 PyTorch 2.13.0+cu130；来源说明见
[`notes/00_setup.md`](notes/00_setup.md)。

### 低成本检查

```bash
python scripts/inspect_env.py --render-mode none
python scripts/ppo_experiment_b.py --smoke --num-envs 256
python scripts/ppo_experiment_c.py --smoke --num-envs 256
python scripts/ppo_experiment_c_klfix.py --smoke --num-envs 256
python scripts/ppo_experiment_c_klfix.py --validate
```

冒烟测试只验证流水线，不得作为正式结果。

### 正式训练

正式运行固定为 1024 个并行环境、每种子 9,984,000 个实际环境步、三个训练
种子，需要 CUDA PhysX/渲染环境，并写入被 Git 忽略的 `runs/`：

```bash
# A：特权状态基线
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" bash scripts/run_multiseed.sh 0 1 2

# B：RGB + 状态
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" bash scripts/run_experiment_b.sh

# C：RGB-D + 状态（Phase I 冻结实现）
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" bash scripts/run_experiment_c.sh

# C-KLFix：RGB-D + 状态（冻结后 KL 修正）
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" bash scripts/run_experiment_c_klfix.sh
```

正式 runner 拒绝覆盖已有运行目录；不要用 smoke 输出替代正式产物。

### 复核结果

```bash
python scripts/summarize_experiment_c_klfix.py
python scripts/analyze_experiment_c_klfix.py
python scripts/verify_experiment_c_klfix.py
pytest -q tests
```

Analyzer 会核对 B/C/C-KLFix 各 585 个 KL 点、原始评估、训练配置、源码与
产物哈希，并原子更新 CSV/JSON 分析文件。测试范围必须写成 `tests`，避免收集
vendored ManiSkill 自身的 GPU 测试。

## 实验边界

- A 使用 42D 模拟器特权状态，包括 `is_grasped`、`obj_pose`、
  `tcp_to_obj_pos` 和 `obj_to_goal_pos`。
- B/C/C-KLFix 使用视觉输入与 28D `qpos(9) + qvel(9) + tcp_pose(7) +
  goal_pos(3)`；它们移除了物体/接触和相对几何字段，但仍接收干净的
  `goal_pos`。
- C 与 C-KLFix 使用 base-camera RGB 和 `int16` 毫米深度；NatureCNN 内部将
  RGB 除以 255、深度除以 1024。
- A→B 同时改变观测内容、模态和网络结构，不是单变量因果消融。B→C 更接近
  RGB/RGB-D 对比，但 Phase I 的 B/C 仍存在已记录的 target-KL 顺序差异。

Phase-I 冻结点是标签 `ppo-phase1-abc-2026-09-06`。冻结说明见
[`notes/09_phase1_freeze.md`](notes/09_phase1_freeze.md)；后续研究从该边界之外
新增实验，不静默修改 A/B/C。

## 仓库结构

```text
notes/                         # 设置、协议、冻结与实验说明
scripts/                       # 训练、评估、汇总、分析和验证
source_code/ManiSkill-main/    # 被忽略的固定 ManiSkill 源码检出
runs/                          # 被忽略的检查点与 TensorBoard 事件
results/
  experiment_a/                # Phase-I A 产物
  experiment_b/                # Phase-I B 产物
  experiment_c/                # Phase-I C 产物
  experiment_c_klfix/          # 冻结后评估、KL 分析与验收记录
report/report.md               # Phase-I A/B/C 综合报告
review/ppo_review.html         # 交互式 PPO 审阅材料
```

## 延伸阅读

- [`notes/05_observation_audit.md`](notes/05_observation_audit.md)：A 的逐字段可观测性审计。
- [`notes/06_experiment_b.md`](notes/06_experiment_b.md)：B 的冻结实验约定。
- [`notes/07_experiment_c.md`](notes/07_experiment_c.md)：C 的冻结 RGB-D 实验约定。
- [`notes/08_abc_comparison.md`](notes/08_abc_comparison.md)：Phase-I 比较与 KL 顺序限制。
- [`notes/09_phase1_freeze.md`](notes/09_phase1_freeze.md)：Phase-I 冻结边界。
- [`notes/10_experiment_c_klfix.md`](notes/10_experiment_c_klfix.md)：C-KLFix 结果与解释边界。

## 许可证

项目脚本和文档采用 [MIT 许可证](LICENSE)。ManiSkill、其资产及源码检出仍遵循
上游项目的许可条款。
