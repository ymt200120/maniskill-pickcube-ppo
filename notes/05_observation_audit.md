# PickCube 42 维 State Observation 审计

## 结论

当前 PPO baseline 的每个环境接收 42 维 `state`。其中，`qpos/qvel` 是原始机器人本体状态，`tcp_pose` 是由关节状态和运动学得到的派生本体状态；`goal_pos` 是任务输入，但真实系统如何提供它仍需由后续协议定义。`is_grasped`、物体位姿以及两个相对位置依赖接触判定或仿真场景真值。因此，这个 baseline 是 **privileged state baseline**，不能把其结果直接解释为仅凭相机和机器人传感器完成任务。

42 维索引连续、无重叠：

```text
0–8   qpos                 9
9–17  qvel                 9
18    is_grasped           1
19–25 tcp_pose             7
26–28 goal_pos             3
29–35 obj_pose             7
36–38 tcp_to_obj_pos       3
39–41 obj_to_goal_pos      3
                           --
                           42
```

## 版本与证据边界

- 审计时项目 commit：`67a4b5eecccc7da09179dda0823ddb265909c2f8`。
- 项目内 PPO 与源码快照：`source_code/ManiSkill-main`。该目录没有 `.git` 元数据，不能从目录自身重新解析 commit。
- 项目既有 README 记录的上游锚点：`42b68244c1497cef889b04c4f4a78aa01c927f4e`。这是文档记录，不是本次从快照现场推导出的 commit。
- 当前 Conda 环境为 `maniskill`；`pip show` 与 `mani_skill.__version__` 均报告 ManiSkill `3.0.1`。
- 当前运行时包位置：`/home/ymt200120/miniforge3/envs/maniskill/lib/python3.11/site-packages/mani_skill`。
- `source_code/ManiSkill-main/examples/baselines/ppo/ppo.py:195` 固定使用 `obs_mode="state"`。项目快照是 PPO 脚本来源；Python 导入实际解析到上述 `site-packages`，后者才是当前环境实现。

两份源码不能混称为同一份文件。关键文件 SHA-256 如下：

| 文件 | 项目源码快照 | Conda 运行时 |
|---|---|---|
| `mani_skill/agents/base_agent.py` | `1f5696f20a6bf4a10f4309315794b4a70bd418c9cc339e9aad118104d0f662ec` | `64b0c9f45577ef842ae41449af36529e476ad68d26e726de5c9d858496f8824d` |
| `mani_skill/envs/tasks/tabletop/pick_cube.py` | `53bfed0229cd4de2c7e363e7f3c531d5c5c84803c28e1345a2aea1a4972f3168` | `6f881f11151bd124a4ec6d1189e86e20b17d366aa1cbcc6e2f751f1f5bb03ed1` |
| `mani_skill/envs/sapien_env.py` | `bb9ab4983182a1c6d96c6bfe8bd7af5a2c5abe5b4fd4a8457c41cbb7e55b0017` | `459196c275764eaf53ccba8e154e3207036399e54c8bdd45f9e7d0919970464b` |
| `mani_skill/utils/common.py` | `214672cc1ae2a9bb5302bde21b212450539d8cb3a9ec64f34e8f1e3f78256387` | `2ae6b0332840befccb166858b7e1b54f701e6b37b32fcaefed1973eb71643aae` |
| `examples/baselines/ppo/ppo.py` | `3fa4818861d428480244aae889bc679b2c8e89b59d6289014003c266a84dbab0` | 不适用（训练脚本来自项目快照） |

整文件哈希不同，但本次涉及的字段构造和展平逻辑在两份代码中一致。若以后更换环境或源码，必须重新核对。

## 生成链路和展平顺序

1. `BaseAgent.get_proprioception`（`source_code/ManiSkill-main/mani_skill/agents/base_agent.py:339-347`）按顺序建立 `qpos`、`qvel`，并仅在控制器有非空状态时追加 `controller`。项目此前的 `state_dict` 实测没有额外 controller state。
2. `PickCubeEnv._get_obs_extra`（`source_code/ManiSkill-main/mani_skill/envs/tasks/tabletop/pick_cube.py:132-145`）先建立 `is_grasped`、`tcp_pose`、`goal_pos`，再在 state 模式追加 `obj_pose`、`tcp_to_obj_pos`、`obj_to_goal_pos`。
3. `BaseEnv._get_obs_state_dict`（`source_code/ManiSkill-main/mani_skill/envs/sapien_env.py:547-557`）按 `agent`、`extra` 的顺序组合两部分。
4. `BaseEnv._flatten_raw_obs`（同文件 `536-545`）对 `state` 调用 `common.flatten_state_dict`。
5. `flatten_state_dict`（`source_code/ManiSkill-main/mani_skill/utils/common.py:210-278`）递归遍历字典插入顺序，再以 `torch.hstack` 横向拼接。因此字段不是按 key 字母排序，而由上述构造顺序决定。

`Pose.raw_pose` 的 7 个数是位置和四元数，即 `[x, y, z, qw, qx, qy, qz]`。位置和相对位置使用同一环境坐标系。

## 逐字段审计

下表中“源码生成”是事实；“现实获取方式”和“泄漏判断”是基于源码事实的工程判断，不表示项目已实现相应真实传感方案。

| 索引 | 字段 | 维数 | 源码生成 | 类型与现实获取方式 | 仿真真值与信息泄漏判断 |
|---|---|---:|---|---|---|
| `0–8` | `agent.qpos` | 9 | `robot.get_qpos()` | 原始 proprioception；7 个臂关节位置和 2 个夹爪关节位置，可由关节编码器获得 | 不需要物体或场景真值；常规可部署输入 |
| `9–17` | `agent.qvel` | 9 | `robot.get_qvel()` | 原始 proprioception；现实中由驱动器/编码器估计或差分滤波得到 | 不需要物体或场景真值；会有估计噪声和延迟 |
| `18` | `extra.is_grasped` | 1 | `info["is_grasped"]`；`evaluate()` 调用 `agent.is_grasping(cube)` | 接触/抓取判定派生量；现实中可用夹爪闭合量、力/触觉或电流阈值估计 | Panda 实现（`panda.py:225-253`）使用已知物体、双指接触力及方向，是 privileged-like 信号；不直接泄露位姿，但比普通机器人观测更理想化 |
| `19–25` | `extra.tcp_pose` | 7 | `agent.tcp_pose.raw_pose` | 派生 proprioception；可由关节编码器、标定参数和正运动学计算 | 不需要物体真值；现实可得，但受标定和编码器误差影响 |
| `26–28` | `extra.goal_pos` | 3 | `goal_site.pose.p` | 语义上是 task input；现实中可由任务系统下发，或由视觉/标定估计 | 当前直接读取仿真目标 actor 的世界坐标。是否为 privileged information 取决于未来协议；若真实系统不下发目标坐标，它就是待解决的感知输入 |
| `29–35` | `extra.obj_pose` | 7 | `cube.pose.raw_pose` | 物体完整 6D 位姿；现实中需相机、标记/动捕或其他跟踪系统估计 | 直接读取仿真 actor pose，属于 privileged/perception-dependent state，绕过检测、深度、遮挡和姿态估计误差 |
| `36–38` | `extra.tcp_to_obj_pos` | 3 | `cube.pose.p - agent.tcp_pose.p` | 由 TCP 与物体位置派生 | 物体位置来自仿真真值，仍属 privileged/perception-dependent；且预先给出策略所需的几何差分 |
| `39–41` | `extra.obj_to_goal_pos` | 3 | `goal_site.pose.p - cube.pose.p` | 由物体与目标位置派生 | 依赖物体真值及当前目标坐标，属于 privileged/perception-dependent，并直接给出任务误差向量 |

分类汇总：

- 原始 proprioception：`qpos`、`qvel`，18 维；
- 派生 proprioception：`tcp_pose`，7 维；
- 任务输入、但现实接口待定义：`goal_pos`，3 维；
- privileged-like 接触派生量：`is_grasped`，1 维；
- privileged/perception-dependent state：`obj_pose`、`tcp_to_obj_pos`、`obj_to_goal_pos`，13 维。

这里没有把所有派生量一概视为泄漏：TCP 位姿只需机器人自身状态和运动学；关键边界是计算是否需要仿真中不可直接观测的物体或接触真值。

## 轻量运行时验证状态

本次只尝试创建单环境，没有训练，也没有保存 checkpoint、视频或正式实验日志。用户当前人在外面，实验所用外接 GPU 留在宿舍且未连接。`conda run --no-capture-output -n maniskill python scripts/inspect_env.py` 使用 `render_mode=None`；ManiSkill 因 CUDA 不可见回退到 CPU 后，SAPIEN 创建 Vulkan device 时以 `vk::PhysicalDevice::createDeviceUnique: ErrorFeatureNotPresent` 失败。按审计边界，本次没有修改驱动、依赖或渲染后端，也没有继续重试。

因此，本会话确认了源码字典顺序、维数及项目此前记录的 `(1, 42) float32` observation space；没有重新取得字段运行时 dtype，也未完成 `flatten(state_dict)` 与同一状态下环境返回 `state` 的逐元素比较。待外接 GPU 重新连接后，在正常 Ubuntu GPU 终端执行以下无产物检查：

1. 单环境分别请求 `state_dict` 与 `state`，使用相同 seed/reset 状态；
2. 打印 `agent`、`extra` 的 key、shape 和 dtype；
3. 对同一份未展平 observation 调用 `flatten_state_dict(..., use_torch=True)`；
4. 断言 shape 为 `(1, 42)`、dtype 为 `float32`，并与环境对同一状态的 `state` 完全一致。

尝试前后没有产生 `runs/`、checkpoint、视频或其他持久化产物。

## 对后续 RGB/RGB-D 协议的约束

本审计不定义或实现视觉协议。后续 A/B/C observation contract 必须显式决定：

- `goal_pos` 是由任务接口直接提供，还是要求视觉估计；
- 是否移除 `is_grasped`，或以真实可实现的夹爪/力觉估计替代；
- RGB 与 RGB-D 共同保留哪些 proprioception；
- 是否由感知模块估计物体位姿，以及策略能否直接收到预计算相对向量。

在这些接口冻结前，当前 42 维结果只能作为 privileged state 上界/基线，不能作为视觉策略或 sim-to-real 性能证据。
