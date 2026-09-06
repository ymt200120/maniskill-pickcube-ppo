"""Frozen Experiment B protocol and evaluator semantics acceptance checks."""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path

import pytest

from _experiment_b_acceptance import (
    FORMAL_RUNS,
    canonical_json,
    load_evaluator,
    load_ppo,
    raw_evaluations,
    sha256_file,
)


@pytest.fixture(scope="module")
def ppo_module():
    return load_ppo()


@pytest.fixture(scope="module")
def evaluator_module():
    return load_evaluator()


def test_cli_defaults_and_config_freeze_every_requested_field(ppo_module):
    namespace, mode = ppo_module.parse_args(["--validate"])
    assert mode == "validate"
    config = ppo_module._namespace_to_config(namespace, mode)
    expected = {
        "env_id": "PickCube-v1",
        "sim_backend": "physx_cuda",
        "control_mode": "pd_joint_delta_pos",
        "reward_mode": "normalized_dense",
        "reward_scale": 1.0,
        "learning_rate": 3e-4,
        "adam_eps": 1e-5,
        "anneal_lr": False,
        "gamma": 0.8,
        "gae_lambda": 0.9,
        "finite_horizon_gae": False,
        "norm_adv": True,
        "clip_coef": 0.2,
        "clip_vloss": False,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "target_kl": 0.1,
        "num_envs": 1024,
        "num_steps": 50,
        "num_minibatches": 32,
        "minibatch_size": 1600,
        "batch_size": 51200,
        "num_iterations": 195,
        "update_epochs": 8,
        "requested_total_timesteps": 10_000_000,
        "actual_timesteps": 9_984_000,
        "eval_freq": 25,
        "torch_deterministic": True,
        "checkpoint": None,
        "track": False,
    }
    for field, value in expected.items():
        actual = getattr(config, field)
        if isinstance(value, float):
            assert math.isclose(float(actual), value, rel_tol=0.0, abs_tol=1e-12), field
        else:
            assert actual == value, f"{field}: {actual!r} != {value!r}"
    ppo_module.validate_experiment_config(config, formal=False)


def test_formal_manifests_match_each_other_except_seed_and_run_dir_and_match_contract(ppo_module):
    manifests = []
    for seed, run_dir in enumerate(FORMAL_RUNS):
        path = run_dir / "run_config.json"
        assert path.is_file(), f"missing formal manifest: {path}"
        import json

        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["schema"] == "experiment-b-run-manifest-v1"
        assert payload["contract_version"] == ppo_module.CONTRACT_VERSION
        assert payload["contract"] == ppo_module.PROTOCOL_CONTRACT
        assert payload["contract_sha256"] == sha256_text(canonical_json(payload["contract"]))
        config = payload["config"]
        expected = {
            "env_id": "PickCube-v1",
            "obs_mode": "rgb",
            "render_mode": "all",
            "sim_backend": "physx_cuda",
            "reward_mode": "normalized_dense",
            "control_mode": "pd_joint_delta_pos",
            "reward_scale": 1.0,
            "learning_rate": 3e-4,
            "adam_eps": 1e-5,
            "anneal_lr": False,
            "gamma": 0.8,
            "gae_lambda": 0.9,
            "finite_horizon_gae": False,
            "norm_adv": True,
            "clip_coef": 0.2,
            "clip_vloss": False,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "target_kl": 0.1,
            "num_envs": 1024,
            "num_steps": 50,
            "num_minibatches": 32,
            "minibatch_size": 1600,
            "batch_size": 51200,
            "num_iterations": 195,
            "update_epochs": 8,
            "requested_total_timesteps": 10_000_000,
            "actual_timesteps": 9_984_000,
            "eval_freq": 25,
            "torch_deterministic": True,
            "checkpoint": None,
            "track": False,
        }
        for field, value in expected.items():
            actual = config[field]
            if isinstance(value, float):
                assert math.isclose(float(actual), value, rel_tol=0.0, abs_tol=1e-12), (
                    seed,
                    field,
                )
            else:
                assert actual == value, (seed, field, actual, value)
        assert config["seed"] == seed
        assert config["run_dir"] == str(run_dir.resolve())
        manifests.append(config)

        command = payload["command"]
        assert "--train" in command
        assert "--checkpoint" not in command
        assert not any("checkpoint" in token.lower() for token in command)
        assert command[command.index("--seed") + 1] == str(seed)
        assert command[command.index("--num-envs") + 1] == "1024"
        assert command[command.index("--num-minibatches") + 1] == "32"
        assert command[command.index("--num-steps") + 1] == "50"
        assert command[command.index("--total-timesteps") + 1] == "10000000"
        assert command[command.index("--eval-freq") + 1] == "25"
        assert command[command.index("--update-epochs") + 1] == "8"
        assert "--cuda" in command
        assert "--capture-video" in command
        assert "--no-eval-partial-reset" in command
        assert "--run-dir" in command
        assert command[command.index("--run-dir") + 1] == str(run_dir.resolve())

    common = [
        {key: value for key, value in config.items() if key not in {"seed", "run_dir"}}
        for config in manifests
    ]
    assert all(candidate == common[0] for candidate in common[1:])


def test_manifest_script_and_frozen_source_hashes_are_current(ppo_module):
    import json

    manifests = []
    for _, run_dir in enumerate(FORMAL_RUNS):
        manifests.append(json.loads((run_dir / "run_config.json").read_text(encoding="utf-8")))
    script_path = (ppo_module.PROJECT_ROOT / "scripts" / "ppo_experiment_b.py").resolve()
    script_hash = sha256_file(script_path)
    source_roots = set()
    source_hash_maps = []
    for payload in manifests:
        script = payload["script"]
        assert Path(script["path"]).resolve() == script_path
        assert script["sha256"] == script_hash
        source = payload["source"]
        root = Path(source["resolved_source_root"]).resolve()
        source_roots.add(root)
        source_hash_maps.append(source["files"])
        assert source["source_root"] == str(root)
        assert source["ppo_source_sha256"] == source["files"]["examples/baselines/ppo/ppo.py"]
        for relative, expected_hash in source["files"].items():
            actual_path = root / relative
            assert actual_path.is_file(), f"missing source snapshot file: {actual_path}"
            assert sha256_file(actual_path) == expected_hash, relative
            declared = ppo_module.SOURCE_FILE_SHA256.get(relative)
            assert declared == expected_hash, relative
    assert len(source_roots) == 1
    assert all(candidate == source_hash_maps[0] for candidate in source_hash_maps[1:])


def sha256_text(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def test_evaluator_is_fixed_deterministic_single_env_and_cpu_metric_collector(evaluator_module):
    assert evaluator_module.ENV_ID == "PickCube-v1"
    assert evaluator_module.OBS_MODE == "rgb"
    assert evaluator_module.NUM_EVAL_ENVS == 1
    assert evaluator_module.EVALUATION_SEED == 0
    assert evaluator_module.CAPTURE_VIDEO is False
    assert evaluator_module.REWARD_MODE == "normalized_dense"
    assert evaluator_module.CONTROL_MODE == "pd_joint_delta_pos"
    assert evaluator_module.RENDER_MODE == "all"
    assert evaluator_module.SIM_BACKEND == "physx_cuda"

    tree = ast.parse(inspect.getsource(evaluator_module.evaluate))
    deterministic_calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "get_action":
            continue
        for keyword in node.keywords:
            if keyword.arg == "deterministic":
                deterministic_calls.append(keyword.value)
    assert any(isinstance(value, ast.Constant) and value.value is True for value in deterministic_calls)

    torch = pytest.importorskip("torch")
    samples = {key: [] for key in (*evaluator_module.REQUIRED_METRICS, *evaluator_module.OPTIONAL_METRICS)}
    optional_enabled = {key: False for key in evaluator_module.OPTIONAL_METRICS}
    false_infos = {
        "_final_info": torch.tensor([False]),
        "final_info": {"episode": {}},
    }
    assert evaluator_module.collect_final_metric(false_infos, samples, optional_enabled) == 0
    assert all(not values for values in samples.values())

    episode = {
        "success_once": torch.tensor([1.0]),
        "success_at_end": torch.tensor([0.0]),
        "return": torch.tensor([2.5]),
        "reward": torch.tensor([0.25]),
        "episode_len": torch.tensor([50.0]),
    }
    true_infos = {"_final_info": torch.tensor([True]), "final_info": {"episode": episode}}
    assert evaluator_module.collect_final_metric(true_infos, samples, optional_enabled) == 1
    assert all(len(values) == 1 for values in samples.values())

    with pytest.raises(evaluator_module.EvaluationError, match="must appear together"):
        evaluator_module.collect_final_metric({"final_info": {"episode": episode}}, samples, optional_enabled)
    with pytest.raises(evaluator_module.EvaluationError, match="must appear together"):
        evaluator_module.collect_final_metric({"_final_info": torch.tensor([True])}, samples, optional_enabled)
