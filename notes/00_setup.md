# 环境搭建记录

## 系统信息

- 记录日期：2026-07-26
- OS：Ubuntu 24.04.4 LTS，Linux 7.0.0-28-generic
- GPU：NVIDIA GeForce RTX 4070 Ti SUPER，16 GB（`nvidia-smi` 显示 16376 MiB）
- NVIDIA 驱动：595.84
- CUDA：驱动最高支持 CUDA 13.2；当前 PyTorch 使用 CUDA 13.0 runtime
- Python：3.11.15
- Conda 环境名：`maniskill`
- PyTorch：2.13.0+cu130
- ManiSkill：3.0.1

> “驱动支持的 CUDA 版本”和“PyTorch 自带的 CUDA runtime 版本”可以不同。当前 `torch.cuda.is_available()` 为 `True`，说明这套组合能够正常调用 GPU。

## PyTorch 安装

原始安装命令当时没有单独保存，因此这里不凭记忆补写。当前安装位置为：

```text
/home/ymt200120/miniforge3/envs/maniskill/lib/python3.11/site-packages
```

验证命令：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

验证结果：

```text
2.13.0+cu130
True
NVIDIA GeForce RTX 4070 Ti SUPER
```

## ManiSkill 安装

原始安装命令当时没有单独保存。当前环境中的包信息：

```text
Name: mani_skill
Version: 3.0.1
```

验证命令：

```bash
python -c "import mani_skill; print(mani_skill.__version__)"
```

验证结果：

```text
3.0.1
```

## 环境检查结果

项目中的 `scripts/inspect_env.py` 使用 `render_mode="human"`，会打开可视化窗口。2026-07-26 另外进行了一次不打开窗口的等价单步检查，结果如下：

```text
env_id: PickCube-v1
observation_space: Box(-inf, inf, (1, 42), float32)
observation_shape: (1, 42)
action_space: Box(-1.0, 1.0, (8,), float32)
reset_info_keys:
['elapsed_steps', 'is_grasped', 'is_obj_placed',
 'is_robot_static', 'reconfigure', 'success']
one_step_reward: tensor([0.0605])
terminated: tensor([False])
truncated: tensor([False])
```

这说明环境可以正常创建、重置和执行一步动作，观测、奖励和任务状态也能正常返回。

## 随机策略运行结果

使用 `seed=1` 做了一次无渲染随机策略检查：

```text
Episode ended at step 50
total_reward: 2.938759334385395
success: False
is_obj_placed: False
is_robot_static: False
is_grasped: False
```

随机策略失败是预期现象。这一步的目的不是完成 PickCube，而是确认环境能够连续运行完整 episode。

## 遇到的问题

### 问题 1：命令提示没有识别到 `envid`

- 原因：官方脚本使用的参数名是 `--env-id`，中间有连字符；`envid` 不是有效参数。
- 处理：改用 `--env-id PickCube-v1`。

### 问题 2：终端停在 `Evaluating`，看起来没有变化

- 原因：评估期间模拟器仍在连续计算，只是不会每一步都打印日志。
- 判断方法：等待其输出 `Evaluated ... steps resulting in ... episodes`，不能仅凭几秒没有新日志判断程序卡死。

### 问题 3：GPU 风扇不转或显卡坞间歇出现轻微滋滋声

- 风扇不转：显卡温度和功耗较低时，零转速策略可能让风扇停转。本次空闲状态曾观察到约 47°C、19 W、0% GPU 利用率和 0% 风扇。
- 滋滋声：声音随负载规律变化时，可能来自显卡或电源供电部件的电感啸叫，但仅凭声音不能确定来源。只要没有焦味、异常高温、掉电或画面异常，先记录现象并观察；若出现这些异常应立即停止运行并检查硬件。

## 备注

- 本文只记录已经重新验证过的信息。
- 因为没有保存最初的安装命令，所以没有事后编造；以后安装依赖时应把命令同步记录到本文件。
