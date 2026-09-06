"""Acceptance checks for the three formal Experiment B final checkpoints."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from _experiment_b_acceptance import FORMAL_RUNS, load_ppo, require_runtime


@pytest.fixture(scope="module")
def ppo_module():
    return load_ppo()


def test_formal_final_checkpoints_are_cpu_weights_only_19_tensor_state_dicts(ppo_module):
    torch, gym = require_runtime(ppo_module)
    payloads = []
    for run_dir in FORMAL_RUNS:
        path = run_dir / "final_ckpt.pt"
        assert path.is_file(), f"missing formal final checkpoint: {path}"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        assert isinstance(payload, dict), f"checkpoint must be a state_dict mapping: {path}"
        assert len(payload) == 19, f"expected exactly 19 tensors in {path}, got {len(payload)}"
        assert all(isinstance(key, str) for key in payload)
        assert all(isinstance(value, torch.Tensor) for value in payload.values())
        for key, value in payload.items():
            assert value.device.type == "cpu", f"{path}:{key} was not loaded on CPU"
            assert value.dtype.is_floating_point, f"{path}:{key} is not a floating tensor"
            assert torch.isfinite(value).all(), f"{path}:{key} contains non-finite weights"
        payloads.append(payload)

    def signature(payload):
        return {
            key: (tuple(value.shape), value.dtype)
            for key, value in payload.items()
        }

    signatures = [signature(payload) for payload in payloads]
    assert all(
        signature == signatures[0] for signature in signatures[1:]
    ), "formal seeds do not share key/shape/dtype sets"

    action_dim = int(payloads[0]["actor_mean.2.bias"].numel())
    envs = SimpleNamespace(
        single_action_space=gym.spaces.Box(
            -1.0, 1.0, shape=(action_dim,), dtype="float32"
        )
    )
    sample_obs = {
        "rgb": torch.zeros((1, 128, 128, 3), dtype=torch.uint8),
        "state": torch.zeros((1, ppo_module.STATE_DIM), dtype=torch.float32),
    }
    for run_dir, payload in zip(FORMAL_RUNS, payloads):
        agent = ppo_module.Agent(envs, sample_obs).to("cpu")
        result = agent.load_state_dict(payload, strict=True)
        assert not result.missing_keys
        assert not result.unexpected_keys
        assert run_dir.name.endswith("1024envs_10m")
