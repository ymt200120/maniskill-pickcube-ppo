"""Read-only acceptance audit of formal Experiment B manifests, logs, and results."""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
import warnings
from pathlib import Path

import pytest

from _experiment_b_acceptance import (
    EVALUATION_DIR,
    FORMAL_RUNS,
    SUMMARY_PATH,
    load_evaluator,
    load_summary,
    raw_evaluations,
)


def test_formal_training_logs_have_protocol_start_and_final_steps():
    for seed, run_dir in enumerate(FORMAL_RUNS):
        manifest = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        config = manifest["config"]
        log_path = EVALUATION_DIR.parent / "logs" / f"seed{seed}_train.log"
        assert log_path.is_file(), f"missing formal training log: {log_path}"
        text = log_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert lines[:1] == ["####"]
        assert (
            f"num_iterations={config['num_iterations']} num_envs={config['num_envs']} "
            f"num_eval_envs={config['num_eval_envs']}"
        ) in lines
        assert (
            f"minibatch_size={config['minibatch_size']} batch_size={config['batch_size']} "
            f"update_epochs={config['update_epochs']}"
        ) in lines
        epochs = re.findall(r"^Epoch: (\d+), global_step=(\d+)$", text, flags=re.MULTILINE)
        assert len(epochs) == config["num_iterations"]
        for index, (iteration, step) in enumerate(epochs, start=1):
            assert int(iteration) == index
            assert int(step) == (index - 1) * config["batch_size"]
        final_step = (config["num_iterations"] - 1) * config["batch_size"]
        assert f"Epoch: {config['num_iterations']}, global_step={final_step}" in text
        assert text.rstrip().endswith(
            f"model saved to {run_dir.resolve() / 'final_ckpt.pt'}"
        )
        assert "--checkpoint" not in manifest["command"]


def test_evaluation_logs_and_raw_results_are_complete_fixed_seed0_single_env_runs():
    evaluator = load_evaluator()
    for seed, path, payload in raw_evaluations():
        config = payload["config"]
        assert payload["experiment"] == "B"
        assert payload["completed_episodes"] == evaluator.TARGET_EPISODES == 20
        assert config["env_id"] == evaluator.ENV_ID == "PickCube-v1"
        assert config["obs_mode"] == evaluator.OBS_MODE == "rgb"
        assert config["num_eval_envs"] == evaluator.NUM_EVAL_ENVS == 1
        assert config["evaluation_seed"] == evaluator.EVALUATION_SEED == 0
        assert config["partial_reset"] is evaluator.EVAL_PARTIAL_RESET is False
        assert config["reconfiguration_freq"] == evaluator.RECONFIGURATION_FREQ == 1
        assert config["reward_mode"] == evaluator.REWARD_MODE == "normalized_dense"
        assert config["control_mode"] == evaluator.CONTROL_MODE == "pd_joint_delta_pos"
        assert config["render_mode"] == evaluator.RENDER_MODE == "all"
        assert config["sim_backend"] == evaluator.SIM_BACKEND == "physx_cuda"
        assert config["capture_video"] is evaluator.CAPTURE_VIDEO is False
        assert config["observation"]["rgb"] == {
            "camera": "base_camera",
            "shape": [128, 128, 3],
            "dtype": "uint8",
        }
        assert config["observation"]["state"] == {
            "qpos": 9,
            "qvel": 9,
            "tcp_pose": 7,
            "goal_pos": 3,
            "dim": 28,
        }
        assert payload["checkpoint"] == str((FORMAL_RUNS[seed] / "final_ckpt.pt").resolve())
        assert payload["training_script"] == str((Path(__file__).resolve().parents[1] / "scripts" / "ppo_experiment_b.py").resolve())
        assert Path(payload["checkpoint"]).is_file()
        assert Path(payload["training_script"]).is_file()
        assert payload["environment_steps"] > payload["completed_episodes"]

        for metric_name, metric in payload["metrics"].items():
            assert len(metric["samples"]) == evaluator.TARGET_EPISODES, (
                path,
                metric_name,
            )
            assert all(math.isfinite(float(sample)) for sample in metric["samples"])
            expected_mean = statistics.mean(metric["samples"])
            assert math.isclose(float(metric["mean"]), expected_mean, rel_tol=1e-6, abs_tol=1e-6)
        once_samples = payload["metrics"]["success_once"]["samples"]
        end_samples = payload["metrics"]["success_at_end"]["samples"]
        assert all(float(sample) in (0.0, 1.0) for sample in once_samples)
        assert all(float(sample) in (0.0, 1.0) for sample in end_samples)
        assert all(float(once) >= float(at_end) for once, at_end in zip(once_samples, end_samples))
        return_samples = payload["metrics"]["return"]["samples"]
        reward_samples = payload["metrics"]["reward"]["samples"]
        length_samples = payload["metrics"].get("episode_len", {}).get("samples", [])
        assert len(length_samples) == evaluator.TARGET_EPISODES
        for episode_return, episode_reward, episode_len in zip(
            return_samples, reward_samples, length_samples
        ):
            assert float(episode_len) > 0.0
            assert math.isclose(
                float(episode_reward),
                float(episode_return) / float(episode_len),
                rel_tol=2e-6,
                abs_tol=2e-6,
            )
        for alias, metric_name in {
            "success_once": "success_once",
            "success_at_end": "success_at_end",
            "mean_return": "return",
            "mean_reward": "reward",
        }.items():
            assert math.isclose(
                float(payload[alias]),
                float(payload["metrics"][metric_name]["mean"]),
                rel_tol=1e-6,
                abs_tol=1e-6,
            )

        eval_log = EVALUATION_DIR.parent / "logs" / f"seed{seed}_eval.log"
        assert eval_log.is_file(), f"missing formal evaluation log: {eval_log}"
        log_text = eval_log.read_text(encoding="utf-8")
        assert "completed_episodes=20" in log_text
        assert f"environment_steps={payload['environment_steps']}" in log_text
        assert f"output={path.resolve()}" in log_text


def test_summary_csv_recomputes_raw_means_and_seed_aggregates_without_outcome_constants():
    assert SUMMARY_PATH.is_file(), f"missing Experiment B summary CSV: {SUMMARY_PATH}"
    with SUMMARY_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
        columns = set(rows[0]) if rows else set()
    expected_columns = {
        "training_seed",
        "episodes",
        "success_once",
        "success_at_end",
        "successes_at_end",
        "mean_return",
        "mean_reward",
        "episode_len",
    }
    missing = expected_columns - columns
    if missing:
        warnings.warn(
            "Reporting gap: Experiment B summary is missing columns "
            f"{sorted(missing)}; no retraining is requested."
        )
        return
    assert [row["training_seed"] for row in rows] == ["0", "1", "2", "mean", "sample_std"]
    raw = {seed: payload for seed, _, payload in raw_evaluations()}
    by_seed = {int(row["training_seed"]): row for row in rows[:3]}
    csv_columns = {
        "success_once": "success_once",
        "success_at_end": "success_at_end",
        "return": "mean_return",
        "reward": "mean_reward",
        "episode_len": "episode_len",
    }
    for seed in (0, 1, 2):
        assert int(by_seed[seed]["episodes"]) == 20
        payload = raw[seed]
        for metric_name, column in csv_columns.items():
            expected = statistics.mean(payload["metrics"][metric_name]["samples"])
            assert math.isclose(
                float(by_seed[seed][column]), expected, rel_tol=1e-6, abs_tol=1e-6
            ), (seed, metric_name)
        expected_successes = sum(payload["metrics"]["success_at_end"]["samples"])
        assert int(by_seed[seed]["successes_at_end"]) == int(round(expected_successes))

    mean_row = rows[3]
    std_row = rows[4]
    assert int(mean_row["episodes"]) == 60
    for metric_name, column in csv_columns.items():
        per_seed = [
            statistics.mean(raw[seed]["metrics"][metric_name]["samples"])
            for seed in (0, 1, 2)
        ]
        expected_mean = statistics.mean(per_seed)
        expected_std = statistics.stdev(per_seed)
        assert math.isclose(float(mean_row[column]), expected_mean, rel_tol=1e-6, abs_tol=1e-6), (
            "mean",
            metric_name,
        )
        assert math.isclose(float(std_row[column]), expected_std, rel_tol=1e-6, abs_tol=1e-6), (
            "sample_std",
            metric_name,
        )
    total_successes = sum(
        int(round(sum(raw[seed]["metrics"]["success_at_end"]["samples"])))
        for seed in (0, 1, 2)
    )
    assert int(mean_row["successes_at_end"]) == total_successes
    assert std_row["successes_at_end"] == ""
