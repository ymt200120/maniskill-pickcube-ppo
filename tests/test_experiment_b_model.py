"""CPU-only Agent model round-trip acceptance checks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from _experiment_b_acceptance import load_ppo, require_runtime


@pytest.fixture(scope="module")
def ppo_module():
    return load_ppo()


def test_agent_checkpoint_roundtrip_preserves_deterministic_actions(ppo_module, tmp_path):
    torch, gym = require_runtime(ppo_module)
    envs = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, shape=(8,), dtype="float32")
    )
    sample_obs = {
        "rgb": torch.arange(2 * 128 * 128 * 3, dtype=torch.int64)
        .reshape(2, 128, 128, 3)
        .remainder(256)
        .to(torch.uint8),
        "state": torch.linspace(-1.0, 1.0, 2 * ppo_module.STATE_DIM, dtype=torch.float32).reshape(
            2, ppo_module.STATE_DIM
        ),
    }

    torch.manual_seed(1701)
    original = ppo_module.Agent(envs, sample_obs).to("cpu").eval()
    with torch.no_grad():
        expected_actions = original.get_action(sample_obs, deterministic=True)
    checkpoint = tmp_path / "agent_state_dict.pt"
    torch.save(original.state_dict(), checkpoint)

    torch.manual_seed(9999)
    restored = ppo_module.Agent(envs, sample_obs).to("cpu").eval()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert isinstance(payload, dict)
    restored.load_state_dict(payload, strict=True)
    with torch.no_grad():
        actual_actions = restored.get_action(sample_obs, deterministic=True)

    assert actual_actions.shape == (2, 8)
    assert torch.isfinite(actual_actions).all()
    assert torch.equal(actual_actions, expected_actions)


def test_deterministic_action_path_does_not_sample_normal_distribution(ppo_module):
    torch, gym = require_runtime(ppo_module)
    envs = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, shape=(8,), dtype="float32")
    )
    sample_obs = {
        "rgb": torch.zeros((1, 128, 128, 3), dtype=torch.uint8),
        "state": torch.zeros((1, ppo_module.STATE_DIM), dtype=torch.float32),
    }
    agent = ppo_module.Agent(envs, sample_obs).eval()

    # If deterministic=True accidentally samples, changing the RNG state
    # changes the result.  The actor mean itself must be invariant.
    torch.manual_seed(1)
    with torch.no_grad():
        first = agent.get_action(sample_obs, deterministic=True)
    torch.manual_seed(2)
    with torch.no_grad():
        second = agent.get_action(sample_obs, deterministic=True)
    assert torch.equal(first, second)
