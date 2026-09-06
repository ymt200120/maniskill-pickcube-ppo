"""Independent CPU acceptance checks for the Experiment B input contract."""

from __future__ import annotations

import copy

import pytest

from _experiment_b_acceptance import load_ppo, require_runtime


@pytest.fixture(scope="module")
def ppo_module():
    return load_ppo()


def _raw_observation(torch, ppo_module, batch_size: int = 3):
    qpos = torch.arange(batch_size * 9, dtype=torch.float32).reshape(batch_size, 9)
    qvel = (100 + torch.arange(batch_size * 9, dtype=torch.float32)).reshape(batch_size, 9)
    tcp_pose = (200 + torch.arange(batch_size * 7, dtype=torch.float32)).reshape(batch_size, 7)
    goal_pos = (300 + torch.arange(batch_size * 3, dtype=torch.float32)).reshape(batch_size, 3)
    rgb = torch.arange(
        batch_size * 128 * 128 * 3, dtype=torch.int64
    ).reshape(batch_size, 128, 128, 3).remainder(256).to(torch.uint8)
    return {
        "sensor_data": {"base_camera": {"rgb": rgb}},
        "agent": {
            "qpos": qpos,
            "qvel": qvel,
        },
        "extra": {
            "tcp_pose": tcp_pose,
            "goal_pos": goal_pos,
            # This belongs to the privileged/raw observation and must not be copied.
            "is_grasped": torch.tensor([[0.0], [1.0], [0.0]], dtype=torch.float32)[:batch_size],
            "obj_pose": torch.full((batch_size, 7), 777.0, dtype=torch.float32),
            "tcp_to_obj_pos": torch.full((batch_size, 3), 778.0, dtype=torch.float32),
            "obj_to_goal_pos": torch.full((batch_size, 3), 779.0, dtype=torch.float32),
        },
    }


def test_unflattened_observation_is_exact_rgb_and_state_contract(ppo_module):
    torch, _ = require_runtime(ppo_module)
    wrapper = ppo_module.ExperimentBObservationWrapper.__new__(
        ppo_module.ExperimentBObservationWrapper
    )
    raw = _raw_observation(torch, ppo_module)
    transformed = wrapper.observation(raw)

    expected_state = torch.cat(
        (
            raw["agent"]["qpos"],
            raw["agent"]["qvel"],
            raw["extra"]["tcp_pose"],
            raw["extra"]["goal_pos"],
        ),
        dim=-1,
    )
    assert tuple(transformed) == ("rgb", "state")
    assert transformed["rgb"] is raw["sensor_data"]["base_camera"]["rgb"]
    assert transformed["rgb"].shape == (3, 128, 128, 3)
    assert transformed["rgb"].dtype == torch.uint8
    assert transformed["state"].shape == (3, 28)
    assert transformed["state"].dtype == torch.float32
    assert torch.equal(transformed["state"], expected_state)

    # The state is the four documented components, with no privileged fields
    # or accidental dictionary-order dependence.
    assert transformed["state"].tolist() == expected_state.tolist()
    assert torch.equal(transformed["state"][:, :9], raw["agent"]["qpos"])
    assert torch.equal(transformed["state"][:, 9:18], raw["agent"]["qvel"])
    assert torch.equal(transformed["state"][:, 18:25], raw["extra"]["tcp_pose"])
    assert torch.equal(transformed["state"][:, 25:28], raw["extra"]["goal_pos"])
    for excluded in ppo_module.EXCLUDED_STATE_FIELDS:
        assert excluded not in transformed


def test_privileged_fields_can_change_without_changing_policy_observation(ppo_module):
    torch, _ = require_runtime(ppo_module)
    wrapper = ppo_module.ExperimentBObservationWrapper.__new__(
        ppo_module.ExperimentBObservationWrapper
    )
    baseline = _raw_observation(torch, ppo_module)
    perturbed = copy.deepcopy(baseline)
    perturbed["extra"]["is_grasped"] = torch.full((3, 1), 12345.0, dtype=torch.float32)
    perturbed["extra"]["obj_pose"] = torch.full((3, 7), -12345.0, dtype=torch.float32)
    perturbed["extra"]["tcp_to_obj_pos"] = torch.full((3, 3), 54321.0, dtype=torch.float32)
    perturbed["extra"]["obj_to_goal_pos"] = torch.full((3, 3), -54321.0, dtype=torch.float32)

    before = wrapper.observation(baseline)
    after = wrapper.observation(perturbed)
    assert torch.equal(before["rgb"], after["rgb"])
    assert torch.equal(before["state"], after["state"])
    assert set(after) == {"rgb", "state"}


def test_flattened_july_state_uses_exact_nonprivileged_slices(ppo_module):
    torch, _ = require_runtime(ppo_module)
    wrapper = ppo_module.ExperimentBObservationWrapper.__new__(
        ppo_module.ExperimentBObservationWrapper
    )
    batch_size = 2
    qpos = torch.arange(batch_size * 9, dtype=torch.float32).reshape(batch_size, 9)
    qvel = (100 + torch.arange(batch_size * 9, dtype=torch.float32)).reshape(batch_size, 9)
    tcp_pose = (200 + torch.arange(batch_size * 7, dtype=torch.float32)).reshape(batch_size, 7)
    goal_pos = (300 + torch.arange(batch_size * 3, dtype=torch.float32)).reshape(batch_size, 3)
    flat = torch.full((batch_size, 42), -9999.0, dtype=torch.float32)
    flat[:, 0:9] = qpos
    flat[:, 9:18] = qvel
    flat[:, 18] = 8888.0  # is_grasped: excluded
    flat[:, 19:26] = tcp_pose
    flat[:, 26:29] = goal_pos
    flat[:, 29:] = 7777.0  # remaining privileged fields: excluded
    rgb = torch.zeros((batch_size, 128, 128, 3), dtype=torch.uint8)

    transformed = wrapper.observation({"rgb": rgb, "state": flat})
    expected = torch.cat((qpos, qvel, tcp_pose, goal_pos), dim=-1)
    assert torch.equal(transformed["state"], expected)
    assert transformed["state"].shape == (batch_size, ppo_module.STATE_DIM)


def test_observation_rejects_wrong_rgb_contract(ppo_module):
    torch, _ = require_runtime(ppo_module)
    wrapper = ppo_module.ExperimentBObservationWrapper.__new__(
        ppo_module.ExperimentBObservationWrapper
    )
    raw = _raw_observation(torch, ppo_module, batch_size=1)
    raw["sensor_data"]["base_camera"]["rgb"] = raw["sensor_data"]["base_camera"]["rgb"].to(
        torch.float32
    )
    with pytest.raises(AssertionError, match="uint8"):
        wrapper.observation(raw)


def test_rollout_storage_keeps_rgb_uint8_and_encoder_normalizes_at_forward(ppo_module):
    torch, gym = require_runtime(ppo_module)
    space = gym.spaces.Dict(
        {
            "rgb": gym.spaces.Box(0, 255, shape=ppo_module.RGB_SHAPE, dtype="uint8"),
            "state": gym.spaces.Box(
                -float("inf"),
                float("inf"),
                shape=(ppo_module.STATE_DIM,),
                dtype="float32",
            ),
        }
    )
    batch_size = 2
    buffer = ppo_module.DictArray((batch_size,), space, device="cpu")
    rgb = torch.zeros((batch_size, 128, 128, 3), dtype=torch.uint8)
    rgb[..., 0] = 0
    rgb[..., 1] = 127
    rgb[..., 2] = 255
    state = torch.ones((batch_size, ppo_module.STATE_DIM), dtype=torch.float32)
    buffer[:] = {"rgb": rgb, "state": state}
    assert buffer["rgb"].dtype == torch.uint8
    assert torch.equal(buffer["rgb"], rgb)

    encoder = ppo_module.NatureCNN({"rgb": rgb, "state": state})
    captured = []

    def capture_input(_module, inputs):
        captured.append(inputs[0].detach().clone())

    hook = encoder.rgb_extractor[0].register_forward_pre_hook(capture_input)
    try:
        with torch.no_grad():
            encoder({"rgb": buffer["rgb"], "state": buffer["state"]})
    finally:
        hook.remove()

    assert len(captured) == 1
    cnn_input = captured[0]
    assert cnn_input.dtype == torch.float32
    assert cnn_input.shape == (batch_size, 3, 128, 128)
    expected_input = rgb.float().permute(0, 3, 1, 2) / 255.0
    assert torch.allclose(cnn_input, expected_input, rtol=0.0, atol=0.0)
    assert torch.equal(buffer["rgb"], rgb), "normalization must not mutate rollout storage"
