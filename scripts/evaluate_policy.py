"""Thin wrapper for the official ManiSkill PPO evaluator.

Do not hand-load PPO checkpoints here. The checkpoint format is tied to the
official baseline implementation, so this script delegates evaluation to
examples/baselines/ppo/ppo.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a ManiSkill PPO checkpoint via the official PPO script."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to final_ckpt.pt")
    parser.add_argument("--env_id", default="PickCube-v1", help="ManiSkill env id")
    parser.add_argument(
        "--mani_skill_repo",
        default=".",
        help="Path to a cloned ManiSkill repository containing examples/baselines/ppo/ppo.py",
    )
    parser.add_argument("--num_eval_envs", type=int, default=1)
    parser.add_argument("--num_eval_steps", type=int, default=1000)
    parser.add_argument("--control_mode", default="pd_joint_delta_pos")
    parser.add_argument("--capture_video", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ppo_script = (
        Path(args.mani_skill_repo)
        / "examples"
        / "baselines"
        / "ppo"
        / "ppo.py"
    ).resolve()

    if not ppo_script.exists():
        raise SystemExit(
            "Cannot find official PPO script: "
            f"{ppo_script}\n"
            "Run this from a cloned ManiSkill repo or pass --mani_skill_repo PATH."
        )

    cmd = [
        sys.executable,
        str(ppo_script),
        "--env_id",
        args.env_id,
        "--evaluate",
        "--checkpoint",
        args.checkpoint,
        "--num_eval_envs",
        str(args.num_eval_envs),
        "--num-eval-steps",
        str(args.num_eval_steps),
        "--control_mode",
        args.control_mode,
    ]
    if args.capture_video:
        cmd.append("--capture_video")

    print("Running official ManiSkill PPO evaluator:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
