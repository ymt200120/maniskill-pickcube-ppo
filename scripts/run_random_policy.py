"""用随机策略在 ManiSkill 环境中运行一个 episode。

随机策略大概率做不好任务，这是正常的。
目的是验证环境能正常 step，reward 和 info 在变化。
"""

import gymnasium as gym
import mani_skill.envs  # noqa: F401 — 注册 ManiSkill 环境


def main():
    env = gym.make(
        "PickCube-v1",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_delta_pos",
        render_mode="human",
    )

    obs, info = env.reset(seed=1)
    total_reward = 0.0
    max_steps = 200

    for step in range(max_steps):
        env.render()
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)

        if bool(terminated.item()) or bool(truncated.item()):
            print(f"Episode ended at step {step + 1}")
            break
    else:
        print(f"Episode reached max steps ({max_steps}) without termination.")

    print("steps:", step + 1)
    print("total_reward:", total_reward)
    print("last_info:", info)

    # 如果有 success 信息，打印出来
    for key in ["success", "is_success", "success_once"]:
        if key in info:
            print(f"info['{key}']:", info[key])

    env.close()


if __name__ == "__main__":
    main()
