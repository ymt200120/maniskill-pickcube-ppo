"""Summarize final PickCube evaluations across training seeds.

Reads the official PPO evaluation logs and writes a compact CSV containing
per-seed metrics plus the mean and sample standard deviation across seeds.
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path


METRICS = {
    "success_once": "eval_success_once_mean",
    "success_at_end": "eval_success_at_end_mean",
    "mean_return": "eval_return_mean",
    "mean_reward": "eval_reward_mean",
    "episode_len": "eval_episode_len_mean",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes-per-seed", type=int, default=20)
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=Path("results/experiment_a/logs"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/experiment_a/tables/pickcube_ppo_multiseed_summary.csv"),
    )
    return parser.parse_args()


def parse_log(path: Path) -> dict[str, float]:
    if not path.exists():
        raise SystemExit(f"Missing evaluation log: {path}")
    text = path.read_text(encoding="utf-8")
    result: dict[str, float] = {}
    for output_name, log_name in METRICS.items():
        match = re.search(rf"^{re.escape(log_name)}=([-+0-9.eE]+)$", text, re.MULTILINE)
        if match is None:
            raise SystemExit(f"Missing {log_name} in {path}")
        result[output_name] = float(match.group(1))
    return result


def main() -> None:
    args = parse_args()
    rows: list[dict[str, str | int | float]] = []

    for seed in args.seeds:
        path = args.logs_dir / f"pickcube_ppo_s{seed}_10m_final_ckpt_eval.log"
        metrics = parse_log(path)
        rows.append(
            {
                "training_seed": seed,
                "episodes": args.episodes_per_seed,
                "success_once": metrics["success_once"],
                "success_at_end": metrics["success_at_end"],
                "successes_at_end": round(
                    metrics["success_at_end"] * args.episodes_per_seed
                ),
                "mean_return": metrics["mean_return"],
                "mean_reward": metrics["mean_reward"],
                "episode_len": metrics["episode_len"],
            }
        )

    numeric_columns = [
        "success_once",
        "success_at_end",
        "mean_return",
        "mean_reward",
        "episode_len",
    ]
    mean_row: dict[str, str | int | float] = {
        "training_seed": "mean",
        "episodes": args.episodes_per_seed * len(rows),
        "successes_at_end": sum(int(row["successes_at_end"]) for row in rows),
    }
    std_row: dict[str, str | int | float] = {
        "training_seed": "sample_std",
        "episodes": "",
        "successes_at_end": "",
    }
    for column in numeric_columns:
        values = [float(row[column]) for row in rows]
        mean_row[column] = statistics.mean(values)
        std_row[column] = statistics.stdev(values)
    rows.extend([mean_row, std_row])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "training_seed",
        "episodes",
        "success_once",
        "success_at_end",
        "successes_at_end",
        "mean_return",
        "mean_reward",
        "episode_len",
    ]
    with args.output.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"output={args.output.resolve()}")
    for row in rows:
        print(
            f"seed/stat={row['training_seed']} "
            f"success_at_end={float(row['success_at_end']):.4f} "
            f"return={float(row['mean_return']):.4f}"
        )


if __name__ == "__main__":
    main()
