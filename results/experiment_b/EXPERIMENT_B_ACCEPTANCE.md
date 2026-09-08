# 实验 B 最终只读验收

日期：2026-09-06（Asia/Shanghai）

## 结论

**实验 B 技术验收：通过（PASS）。低 RGB 成功率被视为实验结果，而非实现失败。**

实验 B 专属验收套件通过 61/61 项测试。三次正式运行均完整、在冻结协议下相互一致、独立初始化、可加载、数值有限，且每个 seed 都有恰好 20 条原始已完成评估回合作为支撑。原始回合数据独立复现了现有 CSV。

存在两条非阻塞警告和一处文档缺口：

- **警告 — 瞬时近似 KL 尖峰：** seed 0 的最大近似 KL 为 0.636897，seed 1 为 8.041931，seed 2 为 1.306408，均高于 0.1 的目标值。相邻/后续更新回到接近目标的水平，所有记录值保持有限，value loss 保持有界，explained variance 最终接近 0.95，训练正常完成。这是训练动力学层面的警告，不是产物损坏的证据。
- **警告 — 定性证据有限：** 定量最终评估有意关闭了视频。因此行为检查使用按相同规则采样的 stage-0/stage-7 训练评估视频，而非刻意挑选的最终评估回合。
- **报告/文档缺口：** 尽管正式产物已存在，`notes/06_experiment_b.md` 仍保留“待补充”占位内容。本次验收未编辑该文件。该缺口不影响正式 JSON、CSV、checkpoint 或本次验收结果。

仓库级 `python -m pytest -v` 门禁在 **测试执行** 一节单独讨论。它在内嵌（vendored）的 ManiSkill 上游测试树中遇到失败，并按要求中止；这不会推翻实验 B 专属的 61/61 项检查，但仍是未解决的仓库级警告。

## 1. 环境与基线

- 项目：`/home/ymt200120/Documents/ManiSkill_Intro/maniskill-pickcube-summer`
- Git HEAD：`67a4b5eecccc7da09179dda0823ddb265909c2f8`
- Shell：`zsh`
- Python：`/home/ymt200120/miniforge3/envs/maniskill/bin/python`，Python 3.11.15
- PyTorch：`2.13.0+cu130`；报告的 CUDA 构建版本：13.0
- 验收 shell 中未导出 `CONDA_PREFIX`、`CONDA_DEFAULT_ENV` 或 `VIRTUAL_ENV`；解释器为显式指定。
- 普通交互式导入将 ManiSkill 解析到 `/home/ymt200120/miniforge3/envs/maniskill/lib/python3.11/site-packages/mani_skill/__init__.py`。
- 正式运行清单证明训练与评估插入并解析了位于 `/home/ymt200120/Documents/ManiSkill_Intro/maniskill-pickcube-summer/source_code/ManiSkill-main/mani_skill/__init__.py` 的冻结源码树。以该源码根目录置于 `PYTHONPATH` 首位重新导入，会解析到同一记录文件。
- 本次验收开始前工作树已处于 dirty 状态。预先存在的修改/未跟踪实验文件均被保留；未执行任何 commit 或 push。

所有 seed 共用的正式源码证据：

- 契约 SHA-256：`1ce2618c023cc1c44321d20892229bd29984da551752b9922475ce0eacfff564`
- 实验脚本 SHA-256：`a9aecd67935737c9a5de8eceb27f5c6cce86e30552e4704e134db939114f10bd`
- 冻结 PPO baseline：`3fa4818861d428480244aae889bc679b2c8e89b59d6289014003c266a84dbab0`
- `pick_cube.py`：`53bfed0229cd4de2c7e363e7f3c531d5c5c84803c28e1345a2aea1a4972f3168`
- `base_agent.py`：`1f5696f20a6bf4a10f4309315794b4a70bd418c9cc339e9aad118104d0f662ec`
- `sapien_env.py`：`bb9ab4983182a1c6d96c6bfe8bd7af5a2c5abe5b4fd4a8457c41cbb7e55b0017`
- `common.py`：`214672cc1ae2a9bb5302bde21b212450539d8cb3a9ec64f34e8f1e3f78256387`

### 正式运行与产物

仅以下三个目录被视为正式产物。`runs/interrupted/experiment_b_pickcube_s1_1024envs_10m_interrupted_iter189/` 与 `seed1_train_interrupted_iter189.log` 被明确排除。

| Seed | 正式运行 / 实际步数 | 最终 checkpoint SHA-256 | TensorBoard SHA-256 | 原始评估器 SHA-256 | 配置 SHA-256 |
|---:|---|---|---|---|---|
| 0 | `runs/experiment_b_pickcube_s0_1024envs_10m/` / 9,984,000 | `920c5db375d044a25ff2d9f9b693c3720aeb035acb9c3b90eb42d3741c3d7a53` | `ed184f811877e7afebff1ec91804e06f64b7301702af615d8477c64f296767dd` | `5db116fd62cc3974fe78f28bf2fad62ecf6bffa162a5f51696fd02e37580930b` | `608e756c940377457b99876e3c51c13070d9bd9259928f18f7a27d02bb9bf9f0` |
| 1 | `runs/experiment_b_pickcube_s1_1024envs_10m/` / 9,984,000 | `a89f7a7e86d5f144e3e2867f147b143bda3a12273e597c256a3082c88e574af2` | `672ae619a75b16f34bedb9a60a72b34c88f59e84ef1f09c6201794aedcb1e277` | `346aa631931fc671fc33c724dac95ecb8be7bbe094e80cca72fa0110df3c38d3` | `939b5f649c450e54d3528435fc72ac94780feb7a89289497ccc1897edac712b5` |
| 2 | `runs/experiment_b_pickcube_s2_1024envs_10m/` / 9,984,000 | `be8eaf1e9d530673dbbf3728b3557b88dacf528729e83aa82ed705409cb6d53a` | `709a70a5b023e9fb8124eb43be84c35f2b7f86d9faf3911ecea4e72f6ced18cd` | `bd3783e96faa8d1fbbe604430eeebb3edf04d138cc0ead4a6714812f9dd73ebd` | `27a56e3667439fbd2ad640988d7e1b1ac5098ef76549265de006e9e85b07f98b` |

每个正式运行目录内的路径为 `final_ckpt.pt`、`events.out.tfevents.*`、`run_config.json`，以及 `videos/0.mp4` 至 `videos/7.mp4`。原始评估文件为 `results/experiment_b/evaluations/seed{0,1,2}.json`；训练/评估日志位于 `results/experiment_b/logs/` 下；共享汇总文件为 `results/experiment_b/pickcube_experiment_b_summary.csv`，其 SHA-256 为 `061ec0ec17a363878556f7b5f2c3510d3595632b19eb6535cdce7b3ad5bf8117`。

三个正式运行目录及 `results/experiment_b/` 下所有文件（不含这份新建的验收报告）的聚合摘要，在测试前后均为 `1962f179524240cb996eef46b841e4c3853d3cb862123abd82553913a601bd3f`。

## 2. 技术验收

| 检查项 | 状态 | 证据 |
|---|---|---|
| 观测正确性 | **PASS** | RGB 为 `(N,128,128,3)` `uint8`。状态恰为 `qpos[9] + qvel[9] + tcp_pose[7] + goal_pos[3] = 28`，通过互不相同的合成值与精确张量相等性校验。 |
| 无特权状态泄漏 | **PASS** | 策略输出仅包含 `rgb` 与 `state`；修改 `is_grasped`、`obj_pose`、`tcp_to_obj_pos` 和 `obj_to_goal_pos` 不会改变策略观测。结构化与冻结展平两条切片路径均已测试。 |
| Rollout/编码器 dtype 边界 | **PASS** | `DictArray` 以 `uint8` 保存 RGB；forward pre-hook 确认 CNN 收到精确的 `rgb.float().permute(0,3,1,2) / 255.0`，且不改写存储。 |
| 协议冻结 | **PASS** | 正式配置与命令匹配全部要求的 7 月协议字段及推导容量算术；未发现任何未经授权的差异。 |
| Seed 独立性 | **PASS** | 正式 seed 恰为 0、1、2。去除 seed/运行目录后配置完全一致。所有清单的 `checkpoint` 均为 `null`，命令中省略 `--checkpoint`。初始 `ckpt_1.pt` 哈希互不相同（`c360...c913`、`a8ef...e1a5`、`0be5...f26`）。 |
| Checkpoint 完整性 | **PASS** | 每个最终 checkpoint 都能在 CPU 上作为严格模型 state dict 加载，恰有 19 个 tensor 键与 2,972,849 个参数；键/形状/dtype 签名一致，所有浮点值有限。临时目录保存/重载精确复现确定性动作。 |
| 20 回合评估器完整性 | **PASS** | 每份原始 JSON 均有 `completed_episodes=20`，且每个指标都有 20 个实际样本。评估为确定性、seed 0、单环境且 `capture_video=false`；完成回合从 final-info 掩码收集，而非按步数推断。 |
| 原始数据到汇总的复算 | **PASS** | 所有单 seed 均值与跨 seed 样本标准差均由原始样本复算，并在浮点容差内与 CSV 一致。CSV 同时包含 `success_once` 与 `mean_reward`；无汇总列遗漏。 |
| TensorBoard 合理性 | **WARNING** | 所有标量曲线有限、严格按步排序、无重复且完整，学习趋势合理，LR/value 拟合稳定。瞬时 KL 尖峰超过目标；见下文。 |
| 行为合理性 | **PASS（证据有限）** | 按固定规则抽取的早期/晚期阶段视频显示，晚期策略会接近/触碰方块并尝试抓握/抬升/搬运，而非无视方块、朝固定方向撞墙或纯随机抖动。证据仅为定性阶段评估。 |
| 产物完整性 | **PASS** | 三份正式配置、最终 checkpoint、事件文件、正式日志、原始 JSON、视频与汇总 CSV 均存在。受保护哈希保持不变。过时的叙述性文档已单独记录为缺口。 |

### 已核验的冻结 PPO 协议

`PickCube-v1`；`physx_cuda`；`pd_joint_delta_pos`；`normalized_dense`；reward scale 1.0；学习率 3e-4；Adam epsilon 1e-5；无 LR 退火；gamma 0.8；GAE lambda 0.9；无限 horizon GAE（`finite_horizon_gae=false`）；advantage 归一化；clip 系数 0.2；value loss 不裁剪；entropy 系数 0；value 系数 0.5；最大梯度范数 0.5；目标 KL 0.1；1024 个环境；50 步 rollout；32 个 minibatch；8 个更新 epoch；请求 10,000,000 时间步；评估频率 25；Torch 确定性；无起始 checkpoint；无 W&B（`track=false`）。

推导值精确：batch 大小 `1024 * 50 = 51,200`；minibatch 大小 `51,200 / 32 = 1,600`；迭代数 `floor(10,000,000 / 51,200) = 195`；完成步数 `195 * 51,200 = 9,984,000`。

训练日志含 195 条 epoch 记录。其中打印的 epoch-195 步数是更新前的 9,932,800 边界；TensorBoard 的更新与时间序列包含更新后完成的 9,984,000 步。这是口径一致，而非训练不足。

## 3. 科学结果

下表数值直接由每份原始回合样本数组复算，而非抄自汇总 CSV 或提示词。

| 训练 seed | 回合数 | success_once | success_at_end | 平均 return | 平均 reward | 平均回合长度 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 3/20 = 0.1500 | 3/20 = 0.1500 | 23.763675 | 0.4752735 | 50 |
| 1 | 20 | 3/20 = 0.1500 | 1/20 = 0.0500 | 22.182066 | 0.4436413 | 50 |
| 2 | 20 | 5/20 = 0.2500 | 4/20 = 0.2000 | 23.999161 | 0.4799832 | 50 |
| 三 seed 均值 | 合计 60 | 0.183333 | 0.133333 | 23.314967 | 0.4662993 | 50 |
| 样本标准差 | — | 0.057735 | 0.076376 | 0.988161 | 0.0197632 | 0 |

因此，跨训练 seed 的最终 success-at-end 为 **13.33% ± 7.64 个百分点**，return 为 **23.315 ± 0.988**（样本标准差）。

### TensorBoard 观察

- 所有正式更新 tag 恰含 195 个点，步数从 51,200 到 9,984,000。评估 tag 含 8 个点，从步 0 到 8,960,000，间隔为配置的 25 次迭代。
- Seed 1 的正式事件文件与归档的中断事件文件不同。其评估从全局步 0 开始，更新序列从 51,200 开始，且无重复/倒退步数或墙钟时间回退。归档流在低于 9,984,000 处停止，且早于正式重启。
- 前十条与最后十条已记录训练回合的均值对比显示明显学习：
  - seed 0：return 5.442 → 19.944；reward 0.1088 → 0.4259；
  - seed 1：return 4.865 → 19.884；reward 0.0981 → 0.4305；
  - seed 2：return 5.404 → 20.315；reward 0.1081 → 0.4254。
- Explained variance 从最初的负值提升到最终更新时的 0.9515、0.9589 和 0.9594。Value loss 峰值保持很小（0.0268、0.0252、0.0249）。Policy loss 保持有限且有界；entropy 按预期下降。学习率全程保持 0.0003。
- 近似 KL 峰值及其紧邻值为：
  - seed 0：第 152 次迭代，0.636897（前一次 0.115670；后一次 0.101820）；
  - seed 1：第 130 次迭代，8.041931（前一次 0.147569；后一次 0.114989）；
  - seed 2：第 76 次迭代，1.306408（前一次 0.224831；后一次 0.061143）。
  这些是显著的优化器步级偏移，足以构成警告。它们并未伴随 NaN/Inf、loss 爆炸、事件流损坏或训练未完成。

### 代表性行为检查

固定采样规则对每个 seed 使用阶段视频 0 和 7、相同的帧索引（0、10、20、30、40、49/50）以及相同的拼图块，而非挑选成功回合。早期行为基本静止/未训练。晚期行为与任务相关：机械臂接近并触碰方块，尝试抓取，有时能抬升，随后才在稳定保持或搬运上失败。样本中没有出现完全无视方块、完全相同的固定方向碰撞或纯随机振荡。

由于正式定量评估器正确地关闭了视频，这些阶段视频仅作为辅助的合理性证据。定量结论只来自 20 回合的原始 JSON。

## 4. 测试执行

conda 环境中没有 pytest，因此 pytest 9.1.1 仅安装于 `/tmp/experiment-b-acceptance-pytest` 并通过 `PYTHONPATH` 暴露；环境与项目依赖文件均未修改。

实验 B 专属命令：

```text
PYTHONPATH=/tmp/experiment-b-acceptance-pytest PYTHONDONTWRITEBYTECODE=1 /home/ymt200120/miniforge3/envs/maniskill/bin/python -m pytest -v tests/test_experiment_b_observation.py tests/test_experiment_b_protocol.py tests/test_experiment_b_model.py tests/test_experiment_b_checkpoint.py tests/test_experiment_b_artifacts.py tests/test_experiment_b_tensorboard.py
```

结果：**收集 61 项，通过 61 项，失败 0 项，跳过 0 项**，用时 8.62 秒。

随后使用同一隔离 pytest 路径运行要求的仓库级命令：

```text
python -m pytest -v
```

共收集 **490 项测试**。在到达本项目的实验 B 测试之前，内嵌的 `source_code/ManiSkill-main/tests/` 套件在以下测试中报告失败：

- `tests/structs/test_actor.py::test_actor_pose`
- `tests/structs/test_actor.py::test_actor_pose_gpu`
- `tests/structs/test_link.py::test_link_pose`
- `tests/structs/test_link.py::test_link_pose_gpu`
- `tests/test_downloads.py::test_download_asset_all`

在捕获的停止点上，至少 16 项上游测试已通过、5 项失败、0 项跳过；`test_download_demo_all` 已启动。按照“失败后即在报告阶段停止”的指示，运行在更多上游下载/系统测试执行之前被中断。因此不存在完整套件的通过/失败/跳过总数；确切的完整计数为 **收集 490 项，在观测到 16 通过 / 5 失败 / 0 跳过后执行未完成**。未尝试修复或进一步诊断这些上游失败。

归类：**实验 B 验收的非阻塞仓库级警告**，因为所有失败都出现在内嵌上游套件中，且早于独立完成的实验 B 验收测试，同时受保护的实验 B 产物保持逐字节不变。只有当政策要求内嵌上游测试全部在本宿主环境中通过时，它才构成阻塞。

## 5. 完整性与问题归类

### 阻塞问题

- 就在其冻结协议下将实验 B 作为正式结果而言，没有阻塞问题。

### 非阻塞警告

- 瞬时近似 KL 偏移，尤其是 seed 1 的 8.041931 峰值。
- 由于上述内嵌上游失败，仓库级 pytest 在当前宿主环境中不是绿色；已按要求停止，未做修复。
- 定性行为证据仅限于按固定规则选取的阶段评估视频。

### 报告/文档缺口

- `notes/06_experiment_b.md` 仍声称结果/运行时信息/哈希待补充。就审计而言，本验收报告与正式机器可读产物取代这些占位内容；过时的笔记有意未被编辑。

### 受保护产物保证

实验 B 的训练实现、评估器、PPO 参数、checkpoint、训练/评估日志、TensorBoard 事件、原始 JSON、汇总 CSV 或正式视频均未被更改。未训练或重新评估任何 seed。未执行任何 commit 或 push。
