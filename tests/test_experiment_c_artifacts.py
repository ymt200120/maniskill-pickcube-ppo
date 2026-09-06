"""Experiment C evaluator/summary interfaces and post-run artifact checks."""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

import pytest

from _experiment_c_acceptance import (
    EVALUATION_DIR,
    SUMMARY_PATH,
    load_evaluator,
    load_summary,
    raw_evaluations_or_skip,
)


@pytest.fixture(scope="module")
def evaluator_module():
    if not (Path(__file__).resolve().parents[1] / "scripts" / "evaluate_experiment_c.py").is_file():
        pytest.skip("C evaluator is not present yet; implementation is still in progress")
    return load_evaluator()


@pytest.fixture(scope="module")
def summary_module():
    if not (Path(__file__).resolve().parents[1] / "scripts" / "summarize_experiment_c.py").is_file():
        pytest.skip("C summary script is not present yet; implementation is still in progress")
    return load_summary()


def _metric_samples(module):
    return {key: [] for key in (*module.REQUIRED_METRICS, *module.OPTIONAL_METRICS)}


def test_evaluator_rejects_incomplete_metrics_and_writes_atomically(evaluator_module, tmp_path):
    required = _metric_samples(evaluator_module)
    with pytest.raises(evaluator_module.EvaluationError, match="exactly"):
        evaluator_module._validate_metrics(required)
    for key in evaluator_module.REQUIRED_METRICS:
        required[key] = [0.0] * evaluator_module.TARGET_EPISODES
    evaluator_module._validate_metrics(required)
    required["return"] = [0.0] * (evaluator_module.TARGET_EPISODES - 1)
    with pytest.raises(evaluator_module.EvaluationError, match="exactly"):
        evaluator_module._validate_metrics(required)

    target = tmp_path / "result.json"
    target.write_text("sentinel\n", encoding="utf-8")

    def failing_writer(_file_object):
        raise RuntimeError("intentional pure-test writer failure")

    with pytest.raises(RuntimeError, match="intentional"):
        evaluator_module._write_atomic(target, failing_writer)
    assert target.read_text(encoding="utf-8") == "sentinel\n"
    assert not list(tmp_path.glob(".result.json.*.tmp"))


def test_evaluator_collects_only_masked_final_info(evaluator_module):
    torch = pytest.importorskip("torch")
    samples = _metric_samples(evaluator_module)
    optional_enabled = {key: False for key in evaluator_module.OPTIONAL_METRICS}
    episode = {
        "success_once": torch.tensor([1.0]),
        "success_at_end": torch.tensor([0.0]),
        "return": torch.tensor([2.5]),
        "reward": torch.tensor([0.25]),
        "episode_len": torch.tensor([10.0]),
    }
    false_infos = {
        "_final_info": torch.tensor([False]),
        "final_info": {"episode": episode},
    }
    assert evaluator_module.collect_final_metric(false_infos, samples, optional_enabled) == 0
    assert all(not values for values in samples.values())

    true_infos = {"_final_info": torch.tensor([True]), "final_info": {"episode": episode}}
    assert evaluator_module.collect_final_metric(true_infos, samples, optional_enabled) == 1
    assert all(len(values) == 1 for values in samples.values())
    with pytest.raises(evaluator_module.EvaluationError, match="must appear together"):
        evaluator_module.collect_final_metric({"final_info": {"episode": episode}}, samples, optional_enabled)


def test_summary_rejects_incomplete_results_without_output(summary_module, tmp_path):
    evaluation_dir = tmp_path / "evaluations"
    evaluation_dir.mkdir()
    target_episodes = summary_module.TARGET_EPISODES
    for seed in summary_module.SEEDS:
        payload = {
            "experiment": "C",
            "completed_episodes": target_episodes - 1,
            "config": {"env_id": "PickCube-v1"},
            "metrics": {},
        }
        (evaluation_dir / f"seed{seed}.json").write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "summary.csv"
    assert summary_module.main(
        ["--evaluation-dir", str(evaluation_dir), "--output", str(output)]
    ) == 1
    assert not output.exists()


def test_summary_recomputes_raw_arrays_and_sample_std(summary_module, tmp_path):
    evaluation_dir = tmp_path / "evaluations"
    evaluation_dir.mkdir()
    n = summary_module.TARGET_EPISODES
    config = {
        "env_id": "PickCube-v1",
        "obs_mode": summary_module.OBS_MODE,
        "num_eval_envs": 1,
        "evaluation_seed": 0,
    }
    for seed in summary_module.SEEDS:
        metric_values = {
            "success_once": [float(seed)] * n,
            "success_at_end": [float(seed) / 2.0] * n,
            "return": [10.0 + seed] * n,
            "reward": [1.0 + seed] * n,
            "episode_len": [10.0 + seed] * n,
        }
        payload = {
            "experiment": "C",
            "contract_version": summary_module.CONTRACT_VERSION,
            "training_seed": seed,
            "completed_episodes": n,
            "env_id": "PickCube-v1",
            "evaluation_seed": 0,
            "config": config,
            "metrics": {
                name: {"samples": values, "mean": statistics.mean(values)}
                for name, values in metric_values.items()
            },
        }
        (evaluation_dir / f"seed{seed}.json").write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "summary.csv"
    assert summary_module.main(
        ["--evaluation-dir", str(evaluation_dir), "--output", str(output)]
    ) == 0
    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["training_seed"] for row in rows] == ["0", "1", "2", "mean", "sample_std"]
    assert math.isclose(float(rows[3]["mean_return"]), 11.0)
    assert math.isclose(float(rows[4]["mean_return"]), 1.0)


def test_formal_c_raw_results_have_exactly_twenty_finite_episodes(evaluator_module):
    records = raw_evaluations_or_skip()
    for seed, path, payload in records:
        assert payload["experiment"] == "C"
        assert payload["completed_episodes"] == evaluator_module.TARGET_EPISODES == 20
        config = payload["config"]
        assert config["env_id"] == evaluator_module.ENV_ID == "PickCube-v1"
        assert config["obs_mode"] == evaluator_module.OBS_MODE == load_summary().OBS_MODE
        assert config["num_eval_envs"] == evaluator_module.NUM_EVAL_ENVS == 1
        assert config["evaluation_seed"] == evaluator_module.EVALUATION_SEED == 0
        assert config["observation"]["rgb"] == {
            "camera": "base_camera",
            "shape": [128, 128, 3],
            "dtype": "uint8",
        }
        assert config["observation"]["depth"]["camera"] == "base_camera"
        assert config["observation"]["depth"]["shape"] == [128, 128, 1]
        assert config["observation"]["depth"]["dtype"] == "int16"
        assert config["observation"]["state"]["dim"] == 28
        assert Path(payload["checkpoint"]).is_file()
        assert Path(payload["training_script"]).is_file()
        for metric_name, metric in payload["metrics"].items():
            assert len(metric["samples"]) == 20, (path, metric_name)
            assert all(math.isfinite(float(sample)) for sample in metric["samples"])
            assert math.isclose(
                float(metric["mean"]), statistics.mean(metric["samples"]), rel_tol=1e-6, abs_tol=1e-6
            )
        assert all(
            float(a) >= float(b)
            for a, b in zip(
                payload["metrics"]["success_once"]["samples"],
                payload["metrics"]["success_at_end"]["samples"],
            )
        )


def test_formal_c_summary_matches_raw_episode_arrays():
    records = raw_evaluations_or_skip()
    summary = SUMMARY_PATH
    assert summary.is_file()
    with summary.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["training_seed"] for row in rows] == ["0", "1", "2", "mean", "sample_std"]
    raw = {seed: payload for seed, _, payload in records}
    columns = {
        "success_once": "success_once",
        "success_at_end": "success_at_end",
        "return": "mean_return",
        "reward": "mean_reward",
        "episode_len": "episode_len",
    }
    by_seed = {int(row["training_seed"]): row for row in rows[:3]}
    for seed in (0, 1, 2):
        for metric_name, column in columns.items():
            expected = statistics.mean(raw[seed]["metrics"][metric_name]["samples"])
            assert math.isclose(float(by_seed[seed][column]), expected, rel_tol=1e-6, abs_tol=1e-6)
    for metric_name, column in columns.items():
        values = [statistics.mean(raw[seed]["metrics"][metric_name]["samples"]) for seed in (0, 1, 2)]
        assert math.isclose(float(rows[3][column]), statistics.mean(values), rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(float(rows[4][column]), statistics.stdev(values), rel_tol=1e-6, abs_tol=1e-6)
