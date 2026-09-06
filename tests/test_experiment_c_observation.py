"""CPU-only acceptance checks for the frozen Experiment C RGB-D input."""

from __future__ import annotations

import copy
from collections import OrderedDict

import pytest

from _experiment_c_acceptance import load_ppo, require_runtime, wrapper_class


@pytest.fixture(scope="module")
def ppo_module():
    return load_ppo()


def _raw_observation(torch, batch_size: int = 3):
    """Build a raw ManiSkill-shaped observation with distinct field sentinels."""

    qpos = torch.arange(batch_size * 9, dtype=torch.float32).reshape(batch_size, 9)
    qvel = (100 + torch.arange(batch_size * 9, dtype=torch.float32)).reshape(batch_size, 9)
    tcp_pose = (200 + torch.arange(batch_size * 7, dtype=torch.float32)).reshape(batch_size, 7)
    goal_pos = (300 + torch.arange(batch_size * 3, dtype=torch.float32)).reshape(batch_size, 3)
    rgb = (
        torch.arange(batch_size * 128 * 128 * 3, dtype=torch.int64)
        .reshape(batch_size, 128, 128, 3)
        .remainder(256)
        .to(torch.uint8)
    )
    # ManiSkill's frozen runtime probe reports int16 millimeter depth.  Keep
    # all fixture values representable and visibly nontrivial for /1024.0.
    depth = (
        272
        + torch.arange(batch_size * 128 * 128, dtype=torch.int64)
        .reshape(batch_size, 128, 128, 1)
        .remainder(9_000)
    ).to(torch.int16)
    return {
        "sensor_data": {
            "base_camera": {"rgb": rgb, "depth": depth},
            # A second camera makes accidental first/last-sensor selection
            # visible; the wrapper must use base_camera explicitly.
            "other_camera": {
                "rgb": torch.full_like(rgb, 17),
                "depth": torch.full_like(depth, 19),
            },
        },
        "agent": {"qpos": qpos, "qvel": qvel},
        "extra": {
            "tcp_pose": tcp_pose,
            "goal_pos": goal_pos,
            "is_grasped": torch.tensor(
                [[0.0], [1.0], [0.0]], dtype=torch.float32
            )[:batch_size],
            "obj_pose": torch.full((batch_size, 7), 777.0, dtype=torch.float32),
            "tcp_to_obj_pos": torch.full((batch_size, 3), 778.0, dtype=torch.float32),
            "obj_to_goal_pos": torch.full((batch_size, 3), 779.0, dtype=torch.float32),
        },
    }


def _wrapper(ppo_module):
    # Bypass Gymnasium environment construction.  The wrapper's pure
    # observation method is all that is needed for this contract test.
    return wrapper_class(ppo_module).__new__(wrapper_class(ppo_module))


def test_unflattened_observation_is_exact_rgb_depth_state_contract(ppo_module):
    torch, _ = require_runtime(ppo_module)
    raw = _raw_observation(torch)
    transformed = _wrapper(ppo_module).observation(raw)

    expected_state = torch.cat(
        (
            raw["agent"]["qpos"],
            raw["agent"]["qvel"],
            raw["extra"]["tcp_pose"],
            raw["extra"]["goal_pos"],
        ),
        dim=-1,
    )
    assert tuple(transformed) == ("rgb", "depth", "state")
    assert transformed["rgb"].shape == (3, 128, 128, 3)
    assert transformed["rgb"].dtype == torch.uint8
    assert transformed["depth"].shape == (3, 128, 128, 1)
    assert transformed["depth"].dtype == torch.int16
    assert transformed["state"].shape == (3, 28)
    assert transformed["state"].dtype == torch.float32
    assert torch.equal(transformed["rgb"], raw["sensor_data"]["base_camera"]["rgb"])
    assert torch.equal(transformed["depth"], raw["sensor_data"]["base_camera"]["depth"])
    assert torch.equal(transformed["state"], expected_state)

    # Explicitly check every boundary of the 28-D policy state.
    assert torch.equal(transformed["state"][:, :9], raw["agent"]["qpos"])
    assert torch.equal(transformed["state"][:, 9:18], raw["agent"]["qvel"])
    assert torch.equal(transformed["state"][:, 18:25], raw["extra"]["tcp_pose"])
    assert torch.equal(transformed["state"][:, 25:28], raw["extra"]["goal_pos"])
    assert set(transformed).isdisjoint(set(ppo_module.EXCLUDED_STATE_FIELDS))


def test_privileged_fields_can_change_without_changing_rgbd_policy_observation(ppo_module):
    torch, _ = require_runtime(ppo_module)
    baseline = _raw_observation(torch)
    perturbed = copy.deepcopy(baseline)
    perturbed["extra"]["is_grasped"] = torch.full((3, 1), 12345.0)
    perturbed["extra"]["obj_pose"] = torch.full((3, 7), -12345.0)
    perturbed["extra"]["tcp_to_obj_pos"] = torch.full((3, 3), 54321.0)
    perturbed["extra"]["obj_to_goal_pos"] = torch.full((3, 3), -54321.0)

    before = _wrapper(ppo_module).observation(baseline)
    after = _wrapper(ppo_module).observation(perturbed)
    for key in ("rgb", "depth", "state"):
        assert torch.equal(before[key], after[key]), key


def test_flattened_july_state_uses_exact_nonprivileged_slices(ppo_module):
    torch, _ = require_runtime(ppo_module)
    wrapper = _wrapper(ppo_module)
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
    depth = torch.full((batch_size, 128, 128, 1), 2048, dtype=torch.int16)

    transformed = wrapper.observation({"rgb": rgb, "depth": depth, "state": flat})
    expected = torch.cat((qpos, qvel, tcp_pose, goal_pos), dim=-1)
    assert torch.equal(transformed["state"], expected)
    assert transformed["state"].shape == (batch_size, 28)


def test_observation_rejects_missing_or_wrong_depth_contract(ppo_module):
    torch, _ = require_runtime(ppo_module)
    wrapper = _wrapper(ppo_module)
    raw = _raw_observation(torch, batch_size=1)

    missing = copy.deepcopy(raw)
    del missing["sensor_data"]["base_camera"]["depth"]
    with pytest.raises(AssertionError):
        wrapper.observation(missing)

    wrong_dtype = copy.deepcopy(raw)
    wrong_dtype["sensor_data"]["base_camera"]["depth"] = wrong_dtype["sensor_data"][
        "base_camera"
    ]["depth"].to(torch.float32)
    with pytest.raises(AssertionError):
        wrapper.observation(wrong_dtype)

    wrong_shape = copy.deepcopy(raw)
    wrong_shape["sensor_data"]["base_camera"]["depth"] = wrong_shape["sensor_data"][
        "base_camera"
    ]["depth"].squeeze(-1)
    with pytest.raises(AssertionError):
        wrapper.observation(wrong_shape)

    wrong_camera = copy.deepcopy(raw)
    del wrong_camera["sensor_data"]["base_camera"]
    with pytest.raises(AssertionError):
        wrapper.observation(wrong_camera)


def test_observation_space_and_final_mask_include_depth(ppo_module):
    torch, gym = require_runtime(ppo_module)
    space = gym.spaces.Dict(
        OrderedDict({
            "rgb": gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype="uint8"),
            "depth": gym.spaces.Box(
                -32768, 32767, shape=(128, 128, 1), dtype="int16"
            ),
            "state": gym.spaces.Box(
                -float("inf"), float("inf"), shape=(28,), dtype="float32"
            ),
        })
    )
    assert ppo_module.OBS_KEYS == ("rgb", "depth", "state")
    ppo_module._assert_observation_space(space, 2)

    observations = {
        "rgb": torch.zeros((2, 128, 128, 3), dtype=torch.uint8),
        "depth": torch.zeros((2, 128, 128, 1), dtype=torch.int16),
        "state": torch.zeros((2, 28), dtype=torch.float32),
    }
    done_mask = torch.tensor([True, False])
    masked = ppo_module.mask_observation(observations, done_mask)
    assert tuple(masked) == ("rgb", "depth", "state")
    assert masked["rgb"].dtype == torch.uint8
    assert masked["depth"].dtype == torch.int16
    assert masked["state"].dtype == torch.float32
    assert masked["depth"].shape == (1, 128, 128, 1)
