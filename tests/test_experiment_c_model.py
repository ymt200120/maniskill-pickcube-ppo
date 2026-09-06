"""CPU-only RGB-D encoder, buffer, and deterministic-policy checks."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from _experiment_c_acceptance import load_ppo, require_runtime


@pytest.fixture(scope="module")
def ppo_module():
    return load_ppo()


def _sample_observation(torch, batch_size: int = 2):
    rgb = (
        torch.arange(batch_size * 128 * 128 * 3, dtype=torch.int64)
        .reshape(batch_size, 128, 128, 3)
        .remainder(256)
        .to(torch.uint8)
    )
    depth = (
        272
        + torch.arange(batch_size * 128 * 128, dtype=torch.int64)
        .reshape(batch_size, 128, 128, 1)
        .remainder(9_000)
    ).to(torch.int16)
    state = torch.linspace(-1.0, 1.0, batch_size * 28, dtype=torch.float32).reshape(
        batch_size, 28
    )
    return {"rgb": rgb, "depth": depth, "state": state}


def _space(gym):
    return gym.spaces.Dict(
        {
            "rgb": gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype="uint8"),
            "depth": gym.spaces.Box(
                -32768, 32767, shape=(128, 128, 1), dtype="int16"
            ),
            "state": gym.spaces.Box(
                -float("inf"), float("inf"), shape=(28,), dtype="float32"
            ),
        }
    )


def test_dict_array_preserves_rgb_depth_and_state_dtypes_through_reshape(ppo_module):
    torch, gym = require_runtime(ppo_module)
    buffer = ppo_module.DictArray((2, 3), _space(gym), device="cpu")
    rgb0 = torch.full((3, 128, 128, 3), 7, dtype=torch.uint8)
    rgb1 = torch.full((3, 128, 128, 3), 9, dtype=torch.uint8)
    depth0 = torch.full((3, 128, 128, 1), 272, dtype=torch.int16)
    depth1 = torch.full((3, 128, 128, 1), 2048, dtype=torch.int16)
    state0 = torch.ones((3, 28), dtype=torch.float32)
    state1 = torch.full((3, 28), 2, dtype=torch.float32)
    buffer[0] = {"rgb": rgb0, "depth": depth0, "state": state0}
    buffer[1] = {"rgb": rgb1, "depth": depth1, "state": state1}

    assert buffer[0]["rgb"].dtype == torch.uint8
    assert buffer[0]["depth"].dtype == torch.int16
    assert buffer[0]["state"].dtype == torch.float32
    assert int(buffer[1, 2]["depth"].flatten()[0]) == 2048
    flattened = buffer.reshape((-1,))
    assert flattened.shape == (6,)
    assert flattened["rgb"].shape == (6, 128, 128, 3)
    assert flattened["depth"].shape == (6, 128, 128, 1)
    assert flattened["state"].shape == (6, 28)
    assert flattened["rgb"].dtype == torch.uint8
    assert flattened["depth"].dtype == torch.int16
    assert flattened["state"].dtype == torch.float32


def test_rgbd_encoder_normalizes_only_at_forward_and_uses_four_channels(ppo_module):
    torch, _ = require_runtime(ppo_module)
    sample = _sample_observation(torch)
    encoder = ppo_module.NatureCNN(sample).to("cpu").eval()

    # The first convolution is nested as rgb_extractor[0][0] in the B-derived
    # NatureCNN.  Locate it structurally so a harmless Sequential wrapper does
    # not change the contract test.
    first_conv = next(
        layer
        for layer in encoder.modules()
        if isinstance(layer, torch.nn.Conv2d)
    )
    assert first_conv.in_channels == 4
    captured = []

    def capture_input(_module, inputs):
        captured.append(inputs[0].detach().clone())

    hook = first_conv.register_forward_pre_hook(capture_input)
    before_rgb = sample["rgb"].clone()
    before_depth = sample["depth"].clone()
    with torch.no_grad():
        features = encoder(sample)
    hook.remove()

    assert len(captured) == 1
    expected = torch.cat(
        (
            sample["rgb"].float().permute(0, 3, 1, 2) / 255.0,
            sample["depth"].float().permute(0, 3, 1, 2) / 1024.0,
        ),
        dim=1,
    )
    assert captured[0].dtype == torch.float32
    assert captured[0].shape == (2, 4, 128, 128)
    assert torch.equal(captured[0], expected)
    assert torch.equal(sample["rgb"], before_rgb)
    assert torch.equal(sample["depth"], before_depth)
    assert features.shape == (2, 512)
    assert torch.isfinite(features).all()


def test_rgbd_conversion_is_not_hidden_in_wrapper_or_dict_array(ppo_module):
    encoder_source = inspect.getsource(ppo_module.NatureCNN.forward)
    buffer_source = inspect.getsource(ppo_module.DictArray)
    wrapper_name = next(
        name
        for name in (
            "ExperimentCObservationWrapper",
            "RGBDObservationWrapper",
            "RGBDStateObservationWrapper",
            "ExperimentBObservationWrapper",
        )
        if hasattr(ppo_module, name)
    )
    wrapper_source = inspect.getsource(getattr(ppo_module, wrapper_name))
    assert "/ 255.0" in encoder_source or "/255.0" in encoder_source
    assert "/ 1024.0" in encoder_source or "/1024.0" in encoder_source
    assert ".float()" in encoder_source
    assert ".float()" not in buffer_source
    assert "/255" not in buffer_source
    assert "/1024" not in buffer_source
    assert ".float()" not in wrapper_source
    assert "/255" not in wrapper_source
    assert "/1024" not in wrapper_source


def test_agent_roundtrip_and_deterministic_action_path(ppo_module, tmp_path):
    torch, gym = require_runtime(ppo_module)
    envs = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, shape=(8,), dtype="float32")
    )
    sample = _sample_observation(torch)

    torch.manual_seed(1701)
    original = ppo_module.Agent(envs, sample).to("cpu").eval()
    with torch.no_grad():
        expected_actions = original.get_action(sample, deterministic=True)
    assert expected_actions.shape == (2, 8)
    assert torch.isfinite(expected_actions).all()

    checkpoint = tmp_path / "agent_state_dict.pt"
    torch.save(original.state_dict(), checkpoint)
    torch.manual_seed(9999)
    restored = ppo_module.Agent(envs, sample).to("cpu").eval()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restored.load_state_dict(payload, strict=True)
    with torch.no_grad():
        actual_actions = restored.get_action(sample, deterministic=True)
    assert torch.equal(actual_actions, expected_actions)

    torch.manual_seed(1)
    with torch.no_grad():
        first = original.get_action(sample, deterministic=True)
    torch.manual_seed(2)
    with torch.no_grad():
        second = original.get_action(sample, deterministic=True)
    assert torch.equal(first, second)
