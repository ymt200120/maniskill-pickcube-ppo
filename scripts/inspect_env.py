"""检查 ManiSkill 环境是否正常运行。

打印 observation_space、action_space，跑一步 step，确认 reward 和 info 结构。
"""

import gymnasium as gym
import mani_skill.envs  # noqa: F401 — 注册 ManiSkill 环境


def main():
    env_id = "PickCube-v1"

    # num_envs=1 用于最小 smoke test；human 模式用于检查本机可视化。
    env = gym.make(
        env_id,
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_delta_pos",
        render_mode="human",
    )

    obs, info = env.reset(seed=0)
    env.render()
    print("env_id:", env_id)
    print("observation_space:", env.observation_space)
    print("observation keys / shape:", type(obs), getattr(obs, "shape", "N/A"))
    print("action_space:", env.action_space)
    print("reset info keys:", list(info.keys()) if isinstance(info, dict) else type(info))

    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print("one_step_reward:", reward)
    print("terminated:", terminated)
    print("truncated:", truncated)
    print("step info keys:", list(info.keys()) if isinstance(info, dict) else type(info))

    # 如果 info 里有 success 相关字段，打印出来
    for key in ["success", "is_success", "success_once"]:
        if key in info:
            print(f"info['{key}']:", info[key])

    env.close()
    print("Environment closed successfully.")


if __name__ == "__main__":
    main()
