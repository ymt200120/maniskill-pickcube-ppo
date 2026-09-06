"""Trace one deterministic PickCube PPO episode step by step.

This script loads the exact Agent class from ManiSkill's official PPO baseline.
It does not train or modify the checkpoint. The CSV makes the policy's
state-action-feedback loop observable for learning and diagnosis.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "runs" / "pickcube_ppo_s0_10m" / "final_ckpt.pt"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "results" / "experiment_a" / "traces" / "pickcube_final_seed0_episode.csv"
)

def default_maniskill_repo() -> Path:
    configured = os.environ.get("MANISKILL_REPO")
    if configured:
        return Path(configured)
    canonical = PROJECT_ROOT / "source_code" / "ManiSkill"
    legacy = PROJECT_ROOT / "source_code" / "ManiSkill-main"
    return canonical if canonical.exists() or not legacy.exists() else legacy


DEFAULT_MANISKILL_REPO = default_maniskill_repo()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trace one deterministic episode from a PickCube PPO checkpoint."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--mani-skill-repo",
        type=Path,
        default=DEFAULT_MANISKILL_REPO,
        help="Root of the ManiSkill v3.0.1 source checkout.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device used for the policy and simulator.",
    )
    return parser.parse_args()


def load_official_agent_class(mani_skill_repo: Path):
    ppo_path = mani_skill_repo / "examples" / "baselines" / "ppo" / "ppo.py"
    if not ppo_path.exists():
        raise SystemExit(
            f"Official PPO script not found: {ppo_path}\n"
            "Clone ManiSkill v3.0.1 there or pass --mani-skill-repo."
        )
    spec = importlib.util.spec_from_file_location("maniskill_official_ppo", ppo_path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot import official PPO script: {ppo_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Agent, module.ManiSkillVectorEnv


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested, but CUDA is unavailable.")
    return torch.device(requested)


def load_checkpoint(path: Path, device: torch.device):
    if not path.exists():
        raise SystemExit(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def scalar(value) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().reshape(-1)[0].cpu())
    array = np.asarray(value)
    return float(array.reshape(-1)[0])


def state_fields(obs: torch.Tensor) -> dict[str, float]:
    """Decode the documented 42-D PickCube state vector for one environment."""
    state = obs.detach().reshape(-1, 42)[0]
    qvel = state[9:18]
    tcp_to_obj = state[36:39]
    obj_to_goal = state[39:42]
    return {
        "is_grasped": float(state[18].cpu()),
        "joint_speed_max": float(qvel[:7].abs().max().cpu()),
        "tcp_to_obj_dist": float(torch.linalg.vector_norm(tcp_to_obj).cpu()),
        "obj_to_goal_dist": float(torch.linalg.vector_norm(obj_to_goal).cpu()),
    }


def info_flag(info: dict, key: str) -> float:
    value = info.get(key, False)
    return scalar(value)


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    mani_skill_repo = args.mani_skill_repo.expanduser().resolve()
    sys.path.insert(0, str(mani_skill_repo))

    Agent, ManiSkillVectorEnv = load_official_agent_class(mani_skill_repo)

    base_env = gym.make(
        "PickCube-v1",
        num_envs=1,
        obs_mode="state",
        reward_mode="normalized_dense",
        control_mode="pd_joint_delta_pos",
        render_mode=None,
        sim_backend="physx_cuda" if device.type == "cuda" else "physx_cpu",
    )
    env = ManiSkillVectorEnv(
        base_env,
        1,
        ignore_terminations=True,
        record_metrics=True,
    )

    agent = Agent(env).to(device)
    agent.load_state_dict(load_checkpoint(args.checkpoint.resolve(), device))
    agent.eval()

    action_low = torch.as_tensor(env.single_action_space.low, device=device)
    action_high = torch.as_tensor(env.single_action_space.high, device=device)
    obs, _ = env.reset(seed=args.seed)

    rows: list[dict[str, float | int]] = []
    episode_return = 0.0
    first_grasp_step = None
    first_goal_step = None
    first_success_step = None

    try:
        for step in range(args.max_steps):
            before = state_fields(obs)
            with torch.no_grad():
                action = agent.get_action(obs, deterministic=True)
                value = agent.get_value(obs).flatten()
            clipped_action = torch.clamp(action, action_low, action_high)

            next_obs, reward, terminated, truncated, info = env.step(clipped_action)
            record_obs = next_obs
            done_now = scalar(terminated) >= 0.5 or scalar(truncated) >= 0.5
            if done_now and "final_observation" in info:
                record_obs = info["final_observation"]
            after = state_fields(record_obs)
            reward_value = scalar(reward)
            success = float(after["obj_to_goal_dist"] <= 0.025 and after["joint_speed_max"] <= 0.2)
            episode_return += reward_value

            if first_grasp_step is None and after["is_grasped"] >= 0.5:
                first_grasp_step = step
            if first_goal_step is None and after["obj_to_goal_dist"] <= 0.025:
                first_goal_step = step
            if first_success_step is None and success >= 0.5:
                first_success_step = step

            row: dict[str, float | int] = {
                "step": step,
                "value_before": scalar(value),
                "reward": reward_value,
                "return_so_far": episode_return,
                "is_grasped_before": before["is_grasped"],
                "is_grasped_after": after["is_grasped"],
                "tcp_to_obj_dist_before": before["tcp_to_obj_dist"],
                "tcp_to_obj_dist_after": after["tcp_to_obj_dist"],
                "obj_to_goal_dist_before": before["obj_to_goal_dist"],
                "obj_to_goal_dist_after": after["obj_to_goal_dist"],
                "joint_speed_max_after": after["joint_speed_max"],
                "success_after": success,
                "terminated": scalar(terminated),
                "truncated": scalar(truncated),
            }
            for index, action_value in enumerate(clipped_action[0].detach().cpu()):
                row[f"action_{index}"] = float(action_value)
            rows.append(row)
            obs = next_obs

            if scalar(terminated) >= 0.5 or scalar(truncated) >= 0.5:
                break
    finally:
        env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    final = rows[-1]
    print(f"checkpoint={args.checkpoint.resolve()}")
    print(f"output={args.output.resolve()}")
    print(f"steps={len(rows)}")
    print(f"episode_return={episode_return:.6f}")
    print(f"first_grasp_step={first_grasp_step}")
    print(f"first_goal_distance_step={first_goal_step}")
    print(f"first_success_step={first_success_step}")
    print(f"final_obj_to_goal_dist={final['obj_to_goal_dist_after']:.6f}")
    print(f"final_joint_speed_max={final['joint_speed_max_after']:.6f}")
    print(f"final_success={int(final['success_after'])}")


if __name__ == "__main__":
    main()
