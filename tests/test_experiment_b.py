"""Pure contract checks for the Experiment B scripts.

These tests intentionally never call gym.make, reset an environment, select a
CUDA device, or run training/evaluation.  Tensor checks use CPU only and are
skipped when the optional RL dependencies are not installed in the test
interpreter.
"""

from __future__ import annotations

import csv
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ppo_module():
    return _load_module(PROJECT_ROOT / "scripts" / "ppo_experiment_b.py", "_test_experiment_b_ppo")


@pytest.fixture(scope="module")
def evaluator_module():
    return _load_module(
        PROJECT_ROOT / "scripts" / "evaluate_experiment_b.py", "_test_experiment_b_evaluator"
    )


@pytest.fixture(scope="module")
def summary_module():
    return _load_module(
        PROJECT_ROOT / "scripts" / "summarize_experiment_b.py", "_test_experiment_b_summary"
    )


def test_protocol_constants_and_capacity_map(ppo_module):
    assert ppo_module.OBS_KEYS == ("rgb", "state")
    assert ppo_module.BASE_CAMERA_NAME == "base_camera"
    assert ppo_module.RGB_SHAPE == (128, 128, 3)
    assert str(ppo_module.RGB_DTYPE) == "uint8"
    assert str(ppo_module.STATE_DTYPE) == "float32"
    assert ppo_module.STATE_DIM == 28
    assert ppo_module.STATE_FIELDS == (
        ("qpos", 9),
        ("qvel", 9),
        ("tcp_pose", 7),
        ("goal_pos", 3),
    )
    assert tuple(ppo_module.CAPACITY_MAP) == (1024, 512, 256)
    expected = {
        1024: (32, 195, 10_000_000),
        512: (16, 390, 10_000_000),
        256: (8, 780, 9_984_000),
    }
    for capacity, (minibatches, iterations, requested_steps) in expected.items():
        spec = ppo_module.CAPACITY_MAP[capacity]
        assert spec.num_minibatches == minibatches
        assert spec.num_iterations == iterations
        assert spec.requested_total_timesteps == requested_steps
        assert spec.actual_timesteps == 9_984_000
        assert spec.batch_size == capacity * 50
        assert spec.batch_size * iterations == 9_984_000
    # Keep this check independent of CUDA and environment registration.
    contract = ppo_module.validate_protocol_contract()
    assert contract["observation"]["rgb"]["dtype"] == "uint8"
    assert contract["observation"]["state"]["dim"] == 28


def test_runner_is_fail_closed_and_never_starts_a_diagnostic_run():
    runner = (PROJECT_ROOT / "scripts" / "run_experiment_b.sh").read_text(encoding="utf-8")
    assert 'capacity="${EXPERIMENT_B_CAPACITY:-1024}"' in runner
    assert "start_seed=0" in runner
    assert "--start-seed" in runner
    assert '"$start_seed" == 1 && "$capacity" != 1024' in runner
    assert "for seed in 0 1 2" in runner
    assert "for ((index=start_seed; index<=2; index++))" in runner
    assert "for index in 0 1 2" in runner
    # Exactly one training invocation; --training-script on the evaluator
    # command shares the "--train" substring, so count the flag with its
    # trailing separator instead of the bare substring.
    assert runner.count("--train ") == 1
    training = runner.split("# Train each selected seed", 1)[1].split(
        "# A separate barrier", 1
    )[0]
    assert "--checkpoint" not in training
    assert '"${frozen_args[@]}"' in training
    assert "--smoke" not in runner
    assert "--validate" in runner
    assert '"actual_timesteps": 9984000' in runner
    assert '"checkpoint": None' in runner
    assert "training script hash differs" in runner
    assert "frozen source file changed or is missing" in runner
    assert "final_ckpt.pt is not a nonempty state_dict" in runner
    assert "results/experiment_b" in runner
    assert "| tee" in runner


def test_nature_cnn_is_the_only_rgb_conversion_source(ppo_module):
    nature_source = inspect.getsource(ppo_module.NatureCNN.forward)
    buffer_source = inspect.getsource(ppo_module.DictArray)
    wrapper_source = inspect.getsource(ppo_module.ExperimentBObservationWrapper)
    assert ".float()" in nature_source
    assert "/ 255.0" in nature_source
    assert ".float()" not in buffer_source
    assert "/255" not in buffer_source
    assert ".float()" not in wrapper_source
    assert "/255" not in wrapper_source


def test_dict_array_cpu_reshape_and_index_preserve_uint8(ppo_module):
    if not ppo_module.RUNTIME_DEPENDENCIES_AVAILABLE:
        pytest.skip("Gymnasium and Torch are optional for pure contract checks")
    import gymnasium as gym
    import torch

    space = gym.spaces.Dict(
        {
            "rgb": gym.spaces.Box(0, 255, shape=ppo_module.RGB_SHAPE, dtype="uint8"),
            "state": gym.spaces.Box(-1, 1, shape=(ppo_module.STATE_DIM,), dtype="float32"),
        }
    )
    buffer = ppo_module.DictArray((2, 3), space, device="cpu")
    buffer[0] = {
        "rgb": torch.full((3,) + ppo_module.RGB_SHAPE, 7, dtype=torch.uint8),
        "state": torch.ones((3, ppo_module.STATE_DIM), dtype=torch.float32),
    }
    buffer[1] = {
        "rgb": torch.full((3,) + ppo_module.RGB_SHAPE, 9, dtype=torch.uint8),
        "state": torch.full((3, ppo_module.STATE_DIM), 2, dtype=torch.float32),
    }
    assert buffer[0]["rgb"].dtype == torch.uint8
    assert buffer[1, 2]["rgb"].shape == ppo_module.RGB_SHAPE
    assert int(buffer[1, 2]["rgb"].flatten()[0]) == 9
    flattened = buffer.reshape((-1,))
    # The B DictArray stores the requested buffer shape verbatim ((-1,) is
    # not pre-resolved; the leaf tensors are reshaped by torch.reshape, which
    # resolves it).  Assert the leaf contract.
    assert flattened["rgb"].shape == (6,) + ppo_module.RGB_SHAPE
    assert flattened["state"].shape == (6, ppo_module.STATE_DIM)
    assert flattened["rgb"].dtype == torch.uint8
    assert flattened["state"].dtype == torch.float32


def test_wrapper_extracts_fake_raw_observation_without_environment(ppo_module):
    if not ppo_module.RUNTIME_DEPENDENCIES_AVAILABLE:
        pytest.skip("Gymnasium and Torch are optional for pure contract checks")
    import torch

    wrapper = ppo_module.ExperimentBObservationWrapper.__new__(
        ppo_module.ExperimentBObservationWrapper
    )
    raw = {
        "sensor_data": {
            "base_camera": {
                "rgb": torch.zeros((1,) + ppo_module.RGB_SHAPE, dtype=torch.uint8)
            }
        },
        "agent": {
            "qpos": torch.arange(9, dtype=torch.float32).reshape(1, 9),
            "qvel": torch.arange(9, 18, dtype=torch.float32).reshape(1, 9),
        },
        "extra": {
            "tcp_pose": torch.arange(19, 26, dtype=torch.float32).reshape(1, 7),
            "goal_pos": torch.arange(26, 29, dtype=torch.float32).reshape(1, 3),
            "obj_pose": torch.full((1, 7), 999, dtype=torch.float32),
        },
    }
    transformed = wrapper.observation(raw)
    assert set(transformed) == {"rgb", "state"}
    assert transformed["rgb"].dtype == torch.uint8
    assert transformed["rgb"].shape == (1,) + ppo_module.RGB_SHAPE
    assert transformed["state"].dtype == torch.float32
    assert transformed["state"].shape == (1, ppo_module.STATE_DIM)
    assert transformed["state"].tolist()[0] == list(range(9)) + list(range(9, 18)) + list(range(19, 26)) + list(range(26, 29))


def test_evaluator_exact_count_helpers_and_atomic_failure(evaluator_module, tmp_path):
    required = {key: [] for key in evaluator_module.REQUIRED_METRICS}
    with pytest.raises(evaluator_module.EvaluationError, match="exactly 20"):
        evaluator_module._validate_metrics(required)
    for key in evaluator_module.REQUIRED_METRICS:
        required[key] = [0] * evaluator_module.TARGET_EPISODES
    evaluator_module._validate_metrics(required)
    required["return"] = [0] * (evaluator_module.TARGET_EPISODES - 1)
    with pytest.raises(evaluator_module.EvaluationError, match="exactly 20"):
        evaluator_module._validate_metrics(required)

    target = tmp_path / "result.json"
    target.write_text("sentinel\n", encoding="utf-8")

    def failing_writer(_file_object):
        raise RuntimeError("intentional pure-test writer failure")

    with pytest.raises(RuntimeError, match="intentional"):
        evaluator_module._write_atomic(target, failing_writer)
    assert target.read_text(encoding="utf-8") == "sentinel\n"
    assert not list(tmp_path.glob(".result.json.*.tmp"))


def test_summary_rejects_incomplete_or_incompatible_results_without_output(summary_module, tmp_path):
    evaluation_dir = tmp_path / "evaluations"
    evaluation_dir.mkdir()
    for seed in summary_module.SEEDS:
        payload = {
            "experiment": "B",
            "completed_episodes": summary_module.TARGET_EPISODES - 1,
            "config": {"env_id": "PickCube-v1"},
            "metrics": {},
        }
        (evaluation_dir / f"seed{seed}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    output = tmp_path / "summary.csv"
    assert summary_module.main(
        ["--evaluation-dir", str(evaluation_dir), "--output", str(output)]
    ) == 1
    assert not output.exists()


def test_summary_writes_per_seed_mean_and_sample_std(summary_module, tmp_path):
    evaluation_dir = tmp_path / "evaluations"
    evaluation_dir.mkdir()
    config = {
        "env_id": "PickCube-v1",
        "obs_mode": "rgb",
        "num_eval_envs": 1,
        "evaluation_seed": 0,
    }
    for seed in summary_module.SEEDS:
        metric_values = {
            "success_once": [float(seed)] * 20,
            "success_at_end": [float(seed) / 2.0] * 20,
            "return": [10.0 + seed] * 20,
            "reward": [1.0 + seed] * 20,
            "episode_len": [5.0 + seed] * 20,
        }
        payload = {
            "experiment": "B",
            "completed_episodes": 20,
            "env_id": "PickCube-v1",
            "evaluation_seed": 0,
            "config": config,
            "metrics": {
                name: {"samples": values, "mean": sum(values) / len(values)}
                for name, values in metric_values.items()
            },
        }
        (evaluation_dir / f"seed{seed}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    output = tmp_path / "summary.csv"
    assert summary_module.main(
        ["--evaluation-dir", str(evaluation_dir), "--output", str(output)]
    ) == 0
    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["training_seed"] for row in rows] == ["0", "1", "2", "mean", "sample_std"]
    assert float(rows[3]["mean_return"]) == 11.0
    assert float(rows[4]["mean_return"]) == 1.0
    assert float(rows[3]["episode_len"]) == 6.0
