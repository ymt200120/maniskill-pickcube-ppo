"""用随机策略在 ManiSkill 环境中运行一个 episode。

随机策略大概率做不好任务，这是正常的。
目的是验证环境能正常 step，reward 和 info 在变化。
"""

import argparse

import gymnasium as gym
import mani_skill.envs  # noqa: F401 — 注册 ManiSkill 环境


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--render-mode",
        choices=["none", "human"],
        default="none",
        help="Use 'human' to open a viewer; default is headless.",
    )
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    env = gym.make(
        "PickCube-v1",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_delta_pos",
        render_mode=None if args.render_mode == "none" else "human",
    )

    obs, info = env.reset(seed=args.seed)
    total_reward = 0.0
    for step in range(args.max_steps):
        if args.render_mode == "human":
            env.render()
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)

        if bool(terminated.item()) or bool(truncated.item()):
            print(f"Episode ended at step {step + 1}")
            break
    else:
        print(f"Episode reached max steps ({args.max_steps}) without termination.")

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
