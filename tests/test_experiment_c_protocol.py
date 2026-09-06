"""Frozen Experiment C protocol, capacity, and manifest-contract checks."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from _experiment_c_acceptance import (
    PROJECT_ROOT,
    canonical_json,
    formal_runs_or_skip,
    load_ppo,
    sha256_file,
)


@pytest.fixture(scope="module")
def ppo_module():
    return load_ppo()


def _assert_float(actual, expected, context):
    assert math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-12), context


def test_rgbd_contract_constants_and_capacity_arithmetic(ppo_module):
    assert ppo_module.OBS_KEYS == ("rgb", "depth", "state")
    assert ppo_module.BASE_CAMERA_NAME == "base_camera"
    assert ppo_module.RGB_SHAPE == (128, 128, 3)
    assert str(ppo_module.RGB_DTYPE) == "uint8"
    assert getattr(ppo_module, "DEPTH_SHAPE", (128, 128, 1)) == (128, 128, 1)
    assert str(getattr(ppo_module, "DEPTH_DTYPE", "int16")) in {"int16", "<i2"}
    assert str(ppo_module.STATE_DTYPE) == "float32"
    assert ppo_module.STATE_DIM == 28
    assert ppo_module.STATE_FIELDS == (
        ("qpos", 9),
        ("qvel", 9),
        ("tcp_pose", 7),
        ("goal_pos", 3),
    )

    expected = {
        1024: (32, 51_200, 195, 10_000_000),
        512: (16, 25_600, 390, 10_000_000),
        256: (8, 12_800, 780, 9_984_000),
    }
    assert tuple(ppo_module.CAPACITY_MAP) == (1024, 512, 256)
    for capacity, (minibatches, batch_size, iterations, requested_steps) in expected.items():
        spec = ppo_module.CAPACITY_MAP[capacity]
        assert spec.num_minibatches == minibatches
        assert spec.batch_size == batch_size
        assert spec.num_iterations == iterations
        assert spec.minibatch_size == 1600
        assert spec.requested_total_timesteps == requested_steps
        assert spec.actual_timesteps == 9_984_000
        assert spec.batch_size * spec.num_iterations == 9_984_000
        assert spec.batch_size // spec.num_minibatches == 1600

    contract = ppo_module.validate_protocol_contract()
    assert contract["observation"]["keys"] == ["rgb", "depth", "state"]
    assert contract["observation"]["rgb"]["camera"] == "base_camera"
    assert contract["observation"]["rgb"]["shape"] == [128, 128, 3]
    assert contract["observation"]["rgb"]["dtype"] == "uint8"
    depth = contract["observation"]["depth"]
    assert depth["camera"] == "base_camera"
    assert depth["shape"] == [128, 128, 1]
    assert depth["dtype"] == "int16"
    # Permit either a flat divisor field or a nested preprocessing record,
    # while requiring the frozen numeric operation to be explicit.
    divisor = depth.get("normalization_divisor")
    if divisor is None:
        divisor = depth.get("normalization", {}).get("divisor")
    if divisor is None:
        divisor = contract["observation"].get("normalization", {}).get("depth_divisor")
    _assert_float(divisor, 1024.0, "depth normalization divisor")
    assert contract["observation"]["state"]["dim"] == 28


def test_cli_defaults_freeze_rgbd_config(ppo_module):
    namespace, mode = ppo_module.parse_args(["--validate"])
    assert mode == "validate"
    config = ppo_module._namespace_to_config(namespace, mode)
    expected = {
        "env_id": "PickCube-v1",
        "obs_mode": "rgb+depth",
        "render_mode": "all",
        "sim_backend": "physx_cuda",
        "reward_mode": "normalized_dense",
        "control_mode": "pd_joint_delta_pos",
        "num_envs": 1024,
        "num_steps": 50,
        "num_minibatches": 32,
        "minibatch_size": 1600,
        "batch_size": 51_200,
        "num_iterations": 195,
        "requested_total_timesteps": 10_000_000,
        "actual_timesteps": 9_984_000,
        "num_eval_envs": 8,
        "num_eval_steps": 50,
        "update_epochs": 8,
        "eval_freq": 25,
        "partial_reset": True,
        "eval_partial_reset": False,
        "reconfiguration_freq": None,
        "eval_reconfiguration_freq": 1,
        "anneal_lr": False,
        "finite_horizon_gae": False,
        "norm_adv": True,
        "clip_vloss": False,
        "torch_deterministic": True,
        "capture_video": True,
        "save_train_video_freq": None,
        "track": False,
        "save_model": True,
        "cuda": True,
        "checkpoint": None,
    }
    for field, value in expected.items():
        actual = getattr(config, field)
        if isinstance(value, float):
            _assert_float(actual, value, field)
        else:
            assert actual == value, f"{field}: {actual!r} != {value!r}"
    for field, value in {
        "learning_rate": 3e-4,
        "adam_eps": 1e-5,
        "gamma": 0.8,
        "gae_lambda": 0.9,
        "clip_coef": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "target_kl": 0.1,
        "reward_scale": 1.0,
    }.items():
        _assert_float(getattr(config, field), value, field)
    ppo_module.validate_experiment_config(config, formal=False)


def test_c_runner_is_separate_and_fixed_1024_without_smoke_fallback():
    runner_path = PROJECT_ROOT / "scripts" / "run_experiment_c.sh"
    if not runner_path.is_file():
        pytest.skip("C runner is not present yet; implementation is still in progress")
    runner = runner_path.read_text(encoding="utf-8")
    assert "results/experiment_c" in runner
    assert "ppo_experiment_c.py" in runner
    assert "evaluate_experiment_c.py" in runner
    assert "summarize_experiment_c.py" in runner
    assert (
        "for seed in 0 1 2" in runner
        or "for index in 0 1 2" in runner
        or "SEEDS=(0 1 2)" in runner
    )
    assert "--num-envs" in runner
    assert "1024" in runner
    assert "512" not in runner
    assert "256" not in runner
    assert "9984000" in runner
    assert "checkpoint" in runner.lower()
    assert "Experiment B" not in runner
    assert "set -euo pipefail" in runner
    assert "--smoke" not in runner
    assert "run_smoke" not in runner


def test_formal_manifests_share_c_contract_and_source_hashes(ppo_module):
    runs = formal_runs_or_skip()
    payloads = []
    for seed, run_dir in zip((0, 1, 2), runs):
        path = run_dir / "run_config.json"
        assert path.is_file(), path
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["schema"] == "experiment-c-run-manifest-v1"
        assert payload["contract_version"] == ppo_module.CONTRACT_VERSION
        assert payload["contract"] == ppo_module.PROTOCOL_CONTRACT
        expected_contract_hash = hashlib.sha256(
            canonical_json(payload["contract"]).encode("utf-8")
        ).hexdigest()
        assert payload["contract_sha256"] == expected_contract_hash
        config = payload["config"]
        assert config["seed"] == seed
        assert Path(config["run_dir"]).resolve() == run_dir.resolve()
        assert config["checkpoint"] is None
        assert config["obs_mode"] == "rgb+depth"
        assert config["num_minibatches"] == ppo_module.CAPACITY_MAP[config["num_envs"]].num_minibatches
        assert config["minibatch_size"] == 1600
        assert config["actual_timesteps"] == 9_984_000
        script_record = payload["script"]
        script_path = (PROJECT_ROOT / "scripts" / "ppo_experiment_c.py").resolve()
        assert Path(script_record["path"]).resolve() == script_path
        assert script_record["sha256"] == sha256_file(script_path)
        payloads.append(config)
    common = [
        {key: value for key, value in config.items() if key not in {"seed", "run_dir"}}
        for config in payloads
    ]
    # Compare each run's config against seed 0's config element-wise; a slice
    # vs slice list comparison would compare different lengths.
    assert common[1] == common[0]
    assert common[2] == common[0]
