"""Experiment C-KLFix: PPO with frozen C RGB-D + state and pre-step KL stop.

This is intentionally a single, auditable entrypoint.  The rollout, GAE and
PPO update are the July ``ppo.py`` implementation; only the observation
wrapper, rollout buffer and visual policy are different.  A process is given
one explicit capacity and never changes capacity after an allocation failure.

Typical commands (from the project root)::

    python scripts/ppo_experiment_c.py --validate
    python scripts/ppo_experiment_c.py --smoke --num-envs 256
    python scripts/ppo_experiment_c.py --train --seed 0

The formal command requires a CUDA PhysX/rendering installation and creates a
new run directory.  ``--validate`` performs no environment construction.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence


# ---------------------------------------------------------------------------
# Source snapshot bootstrap
# ---------------------------------------------------------------------------
# This must run before importing anything from mani_skill.  The project keeps
# the exact source snapshot beside this script; an environment variable is
# accepted for a deliberate, explicit alternate checkout, but its files still
# have to match the frozen hashes below.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_SNAPSHOT = PROJECT_ROOT / "source_code" / "ManiSkill-main"
SOURCE_SNAPSHOT_ENV = "MANISKILL_REPO"
SOURCE_FILE_SHA256: dict[str, str] = {
    "examples/baselines/ppo/ppo.py": "3fa4818861d428480244aae889bc679b2c8e89b59d6289014003c266a84dbab0",
    "mani_skill/envs/tasks/tabletop/pick_cube.py": "53bfed0229cd4de2c7e363e7f3c531d5c5c84803c28e1345a2aea1a4972f3168",
    "mani_skill/agents/base_agent.py": "1f5696f20a6bf4a10f4309315794b4a70bd418c9cc339e9aad118104d0f662ec",
    "mani_skill/envs/sapien_env.py": "bb9ab4983182a1c6d96c6bfe8bd7af5a2c5abe5b4fd4a8457c41cbb7e55b0017",
    "mani_skill/utils/common.py": "214672cc1ae2a9bb5302bde21b212450539d8cb3a9ec64f34e8f1e3f78256387",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json(value: Any) -> str:
    """Return deterministic JSON used for metadata and contract hashes."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def bootstrap_source_snapshot() -> dict[str, Any]:
    """Insert and verify the frozen ManiSkill source before importing it.

    The resolved import path is checked again after ``import mani_skill`` by
    :func:`verify_imported_source`.  Keeping both checks makes accidental use
    of a globally installed ManiSkill package visible in a run manifest.
    """

    configured = os.environ.get(SOURCE_SNAPSHOT_ENV)
    source_root = Path(configured).expanduser() if configured else DEFAULT_SOURCE_SNAPSHOT
    source_root = source_root.resolve()
    if not source_root.is_dir():
        raise RuntimeError(
            f"ManiSkill source snapshot does not exist: {source_root}. "
            f"Set {SOURCE_SNAPSHOT_ENV} to the frozen checkout."
        )

    file_hashes: dict[str, str] = {}
    for relative, expected in SOURCE_FILE_SHA256.items():
        path = source_root / relative
        if not path.is_file():
            raise RuntimeError(f"Missing frozen ManiSkill source file: {path}")
        actual = _sha256_file(path)
        file_hashes[relative] = actual
        if actual != expected:
            raise RuntimeError(
                "ManiSkill source snapshot hash mismatch for "
                f"{path}: expected {expected}, got {actual}"
            )

    source_text = str(source_root)
    sys.path[:] = [entry for entry in sys.path if entry != source_text]
    sys.path.insert(0, source_text)
    return {
        "source_root": source_text,
        "resolved_source_root": str(source_root),
        "inserted_sys_path_index": 0,
        "source_env_var": SOURCE_SNAPSHOT_ENV if configured else None,
        "files": file_hashes,
        "ppo_source_sha256": file_hashes["examples/baselines/ppo/ppo.py"],
        "verification": "file_hashes_verified_before_import",
    }


# The call deliberately precedes the mani_skill import below.
SOURCE_RECORD = bootstrap_source_snapshot()


# Third-party imports are intentionally after source bootstrap.  Keep them
# optional at module import time so ``--help`` and ``--validate`` still work in
# a documentation/CI interpreter that has no CUDA RL dependencies installed.
try:
    import gymnasium as gym
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.distributions.normal import Normal
    from torch.utils.tensorboard import SummaryWriter
    import mani_skill  # noqa: E402
    import mani_skill.envs  # noqa: E402,F401  # register environments
    from mani_skill.utils import gym_utils  # noqa: E402
    from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper  # noqa: E402
    from mani_skill.utils.wrappers.record import RecordEpisode  # noqa: E402
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv  # noqa: E402
    RUNTIME_DEPENDENCIES_AVAILABLE = True
except ImportError as _runtime_import_error:  # pragma: no cover - CI/help path
    _RUNTIME_IMPORT_ERROR = _runtime_import_error
    RUNTIME_DEPENDENCIES_AVAILABLE = False

    class _MissingNumpy:
        uint8 = "uint8"
        float32 = "float32"
        float64 = "float64"
        int16 = "int16"
        int32 = "int32"
        int64 = "int64"

        @staticmethod
        def dtype(value: Any) -> str:
            return str(value)

        @staticmethod
        def sqrt(value: float) -> float:
            return math.sqrt(value)

    class _MissingCuda:
        OutOfMemoryError = RuntimeError

        @staticmethod
        def is_available() -> bool:
            return False

    class _MissingTorch:
        class Tensor:  # type: ignore[no-redef]
            pass

        uint8 = "torch.uint8"
        float32 = "torch.float32"
        float64 = "torch.float64"
        int16 = "torch.int16"
        int32 = "torch.int32"
        int64 = "torch.int64"
        __version__ = "unavailable"
        version = type("Version", (), {"cuda": None})()
        cuda = _MissingCuda()

    class _MissingModule:
        class Module:
            pass

    class _MissingGym:
        class Space:
            pass

        class Env:
            pass

        class ObservationWrapper:
            def __init__(self, env: Any):
                self.env = env

        spaces = type("Spaces", (), {"Dict": type("Dict", (), {}), "Box": type("Box", (), {})})

    class _MissingSummaryWriter:
        def __init__(self, *args: Any, **kwargs: Any):
            raise RuntimeError("tensorboard is unavailable")

    class _MissingNormal:
        def __init__(self, *args: Any, **kwargs: Any):
            raise RuntimeError("torch is unavailable")

    np = _MissingNumpy()  # type: ignore[assignment]
    torch = _MissingTorch()  # type: ignore[assignment]
    nn = _MissingModule()  # type: ignore[assignment]
    optim = type("Optim", (), {})()
    Normal = _MissingNormal  # type: ignore[assignment]
    SummaryWriter = _MissingSummaryWriter  # type: ignore[assignment]
    gym = _MissingGym()  # type: ignore[assignment]
    gym_utils = FlattenActionSpaceWrapper = RecordEpisode = ManiSkillVectorEnv = None
    mani_skill = None


def verify_imported_source(source_record: Mapping[str, Any]) -> dict[str, Any]:
    """Verify that the already imported package resolves into the snapshot."""

    package_file = Path(mani_skill.__file__).resolve()
    expected_package = Path(str(source_record["resolved_source_root"])) / "mani_skill"
    expected_package = expected_package.resolve()
    actual_package = package_file.parent
    if actual_package != expected_package:
        raise RuntimeError(
            "mani_skill resolved outside the frozen source snapshot: "
            f"expected {expected_package}, got {actual_package}"
        )
    verified = dict(source_record)
    verified.update(
        {
            "resolved_mani_skill_package": str(actual_package),
            "resolved_mani_skill_file": str(package_file),
            "verification": "resolved_path_and_file_hashes_verified",
        }
    )
    return verified


if RUNTIME_DEPENDENCIES_AVAILABLE:
    SOURCE_RECORD = verify_imported_source(SOURCE_RECORD)
else:
    SOURCE_RECORD = dict(SOURCE_RECORD)
    SOURCE_RECORD["verification"] = (
        "resolved_path_and_file_hashes_verified; package import skipped: "
        + str(_RUNTIME_IMPORT_ERROR)
    )


# ---------------------------------------------------------------------------
# Frozen protocol and capacity schedule
# ---------------------------------------------------------------------------
CONTRACT_VERSION = "experiment-c-klfix-pickcube-rgbd-state-v1"
OBS_KEYS = ("rgb", "depth", "state")
BASE_CAMERA_NAME = "base_camera"
RGB_SHAPE = (128, 128, 3)
RGB_DTYPE = np.dtype(np.uint8)
DEPTH_SHAPE = (128, 128, 1)
DEPTH_DTYPE = np.dtype(np.int16)
STATE_DTYPE = np.dtype(np.float32)
STATE_FIELDS = (
    ("qpos", 9),
    ("qvel", 9),
    ("tcp_pose", 7),
    ("goal_pos", 3),
)
STATE_DIM = sum(size for _, size in STATE_FIELDS)
EXCLUDED_STATE_FIELDS = (
    "is_grasped",
    "obj_pose",
    "tcp_to_obj_pos",
    "obj_to_goal_pos",
)
RAW_STATE_SLICES = {
    "qpos": slice(0, 9),
    "qvel": slice(9, 18),
    # Index 18 is is_grasped, which is deliberately not copied.
    "tcp_pose": slice(19, 26),
    "goal_pos": slice(26, 29),
}


@dataclass(frozen=True)
class CapacitySpec:
    num_envs: int
    num_minibatches: int
    requested_total_timesteps: int
    num_iterations: int
    minibatch_size: int = 1600
    actual_timesteps: int = 9_984_000

    @property
    def batch_size(self) -> int:
        return self.num_envs * 50


CAPACITY_MAP: dict[int, CapacitySpec] = {
    1024: CapacitySpec(1024, 32, 10_000_000, 195),
    512: CapacitySpec(512, 16, 10_000_000, 390),
    256: CapacitySpec(256, 8, 9_984_000, 780),
}

PROTOCOL_DEFAULTS: dict[str, Any] = {
    "env_id": "PickCube-v1",
    "obs_mode": "rgb+depth",
    "render_mode": "all",
    "sim_backend": "physx_cuda",
    "reward_mode": "normalized_dense",
    "control_mode": "pd_joint_delta_pos",
    "num_steps": 50,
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
    "reward_scale": 1.0,
    "eval_freq": 25,
    "num_eval_envs": 8,
    "num_eval_steps": 50,
    "partial_reset": True,
    "eval_partial_reset": False,
    "reconfiguration_freq": None,
    "eval_reconfiguration_freq": 1,
    "torch_deterministic": True,
    "capture_video": True,
    "save_train_video_freq": None,
    "track": False,
    "save_model": True,
}

ALGORITHM_CONTRACT: dict[str, Any] = {
    "name": "ppo-target-kl-pre-step",
    "target_kl_check_phase": "pre_optimizer_step",
    "target_kl_violation_action": "skip_minibatch_and_stop",
    "update_count": "real_optimizer_step",
    "diagnostics_schema": "experiment-c-klfix-kl-diagnostics-v1",
}

PROTOCOL_CONTRACT: dict[str, Any] = {
    "contract_version": CONTRACT_VERSION,
    "algorithm": ALGORITHM_CONTRACT,
    "observation": {
        "keys": list(OBS_KEYS),
        "rgb": {
            "camera": BASE_CAMERA_NAME,
            "shape": list(RGB_SHAPE),
            "dtype": str(RGB_DTYPE),
            "layout": "NHWC",
        },
        "depth": {
            "camera": BASE_CAMERA_NAME,
            "shape": list(DEPTH_SHAPE),
            "dtype": str(DEPTH_DTYPE),
            "layout": "NHWC",
            "units": "millimeters",
            "raw_encoding": "int16 millimeters; raw values are not metres",
            "normalization_divisor": 1024.0,
            "policy_normalization": "depth.float()/1024.0 only inside NatureCNN.forward",
        },
        "state": {
            "fields": [{"name": name, "dim": dim} for name, dim in STATE_FIELDS],
            "dim": STATE_DIM,
            "dtype": str(STATE_DTYPE),
            "source_order": "qpos9,qvel9,tcp_pose7,goal_pos3",
        },
        "excluded_state_fields": list(EXCLUDED_STATE_FIELDS),
    },
    "action": {
        "space": "continuous_box",
        "control_mode": "pd_joint_delta_pos",
    },
    "capacity_map": {
        str(key): dataclasses.asdict(value) for key, value in CAPACITY_MAP.items()
    },
}


def validate_protocol_contract() -> dict[str, Any]:
    """Validate constants that define the Experiment C wire/storage contract."""

    assert OBS_KEYS == ("rgb", "depth", "state"), f"observation keys drifted: {OBS_KEYS}"
    assert BASE_CAMERA_NAME == "base_camera"
    assert RGB_SHAPE == (128, 128, 3)
    assert RGB_DTYPE == np.dtype(np.uint8)
    assert DEPTH_SHAPE == (128, 128, 1)
    assert DEPTH_DTYPE == np.dtype(np.int16)
    assert STATE_DTYPE == np.dtype(np.float32)
    assert STATE_FIELDS == (("qpos", 9), ("qvel", 9), ("tcp_pose", 7), ("goal_pos", 3))
    assert STATE_DIM == 28
    assert EXCLUDED_STATE_FIELDS == (
        "is_grasped",
        "obj_pose",
        "tcp_to_obj_pos",
        "obj_to_goal_pos",
    )
    assert RAW_STATE_SLICES["qpos"] == slice(0, 9)
    assert RAW_STATE_SLICES["qvel"] == slice(9, 18)
    assert RAW_STATE_SLICES["tcp_pose"] == slice(19, 26)
    assert RAW_STATE_SLICES["goal_pos"] == slice(26, 29)
    assert tuple(CAPACITY_MAP) == (1024, 512, 256)
    expected = {
        1024: (32, 195),
        512: (16, 390),
        256: (8, 780),
    }
    for capacity, spec in CAPACITY_MAP.items():
        assert (spec.num_minibatches, spec.num_iterations) == expected[capacity]
        assert spec.minibatch_size == 1600
        expected_requested = 9_984_000 if capacity == 256 else 10_000_000
        assert spec.requested_total_timesteps == expected_requested
        assert spec.actual_timesteps == 9_984_000
        assert spec.batch_size == capacity * 50
        assert spec.batch_size // spec.num_minibatches == 1600
        assert spec.batch_size * spec.num_iterations == 9_984_000
    for key, value in PROTOCOL_DEFAULTS.items():
        assert key in PROTOCOL_DEFAULTS and value == PROTOCOL_DEFAULTS[key]
    return json.loads(_canonical_json(PROTOCOL_CONTRACT))


# Public short alias useful for dry/unit checks.
validate_contract = validate_protocol_contract


validate_protocol_contract()


# ---------------------------------------------------------------------------
# Observation wrapper and exact uint8 buffer
# ---------------------------------------------------------------------------
def _is_torch_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor)


def _last_dim(value: Any) -> int:
    shape = getattr(value, "shape", None)
    if shape is None or len(shape) == 0:
        raise AssertionError(f"observation value has no shape: {type(value)!r}")
    return int(shape[-1])


def _dtype_name(value: Any) -> str:
    dtype = getattr(value, "dtype", None)
    return str(dtype)


def _concat_last(values: Sequence[Any]) -> Any:
    if not values:
        raise AssertionError("cannot concatenate an empty observation list")
    if all(_is_torch_tensor(value) for value in values):
        return torch.cat(tuple(values), dim=-1)
    arrays = [np.asarray(value) for value in values]
    return np.concatenate(arrays, axis=-1)


class ExperimentCObservationWrapper(gym.ObservationWrapper):
    """Expose only ``base_camera`` RGB and the frozen 28-D state vector.

    ManiSkill's visual observation mode returns a flattened 42-D state and a
    mapping of sensor data.  The 42-D layout is fixed by the July source
    snapshot, so this wrapper copies exactly indices ``0:18`` and ``19:29``.
    When given an unflattened state dictionary (useful in unit tests), it uses
    explicit field names and ordering instead.  No object pose, relative
    object vector, or grasp flag is returned.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._validate_underlying_contract()

        # ManiSkill's BaseEnv caches single/batched spaces.  Update that cache
        # so ManiSkillVectorEnv sees this exact Dict space through get_wrapper_attr.
        sample = self.observation(self._initial_observation())
        # gym.spaces.Dict sorts keys when built from a plain dict, which would
        # drift the frozen ("rgb", "depth", "state") key order.  Build it from
        # an explicitly ordered key/space sequence instead.
        single_space = gym.spaces.Dict(
            [
                (
                    "rgb",
                    gym.spaces.Box(
                        low=0, high=255, shape=RGB_SHAPE, dtype=np.uint8
                    ),
                ),
                (
                    "depth",
                    gym.spaces.Box(
                        low=0, high=32767, shape=DEPTH_SHAPE, dtype=np.int16
                    ),
                ),
                (
                    "state",
                    gym.spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(STATE_DIM,),
                        dtype=np.float32,
                    ),
                ),
            ]
        )
        self.single_observation_space = single_space
        try:
            from gymnasium.vector.utils import batch_space

            self.observation_space = batch_space(single_space, n=self._num_envs())
        except Exception:
            self.observation_space = single_space

        base_env = getattr(self.env, "unwrapped", None)
        if base_env is not None and hasattr(base_env, "update_obs_space"):
            # The sample is batched for ManiSkill; its update helper converts
            # that to a single and then batched space itself.
            base_env.update_obs_space(sample)
            self.single_observation_space = single_space
            try:
                from gymnasium.vector.utils import batch_space

                self.observation_space = batch_space(single_space, n=self._num_envs())
            except Exception:
                self.observation_space = single_space

    def _num_envs(self) -> int:
        base_env = getattr(self.env, "unwrapped", None)
        return int(getattr(base_env, "num_envs", 1))

    def _initial_observation(self) -> Any:
        base_env = getattr(self.env, "unwrapped", None)
        if base_env is not None and hasattr(base_env, "_init_raw_obs"):
            return base_env._init_raw_obs
        if hasattr(self.env, "_init_raw_obs"):
            return self.env._init_raw_obs
        raise RuntimeError("wrapped environment does not expose an initial observation")

    def _validate_underlying_contract(self) -> None:
        """Fail early if PickCube field or camera names are not available."""

        base_env = getattr(self.env, "unwrapped", None)
        if base_env is None:
            return
        sensors = getattr(base_env, "_sensors", None)
        if sensors is not None and BASE_CAMERA_NAME not in sensors:
            raise AssertionError(
                f"Experiment C requires {BASE_CAMERA_NAME!r}; available cameras: "
                f"{tuple(sensors)}"
            )
        # This call is intentionally best effort for light-weight fake envs;
        # real ManiSkill BaseEnv exposes get_obs(unflattened=True).
        if hasattr(base_env, "get_obs"):
            try:
                raw = base_env.get_obs(unflattened=True)
            except Exception:
                raw = None
            if isinstance(raw, Mapping):
                agent = raw.get("agent")
                extra = raw.get("extra")
                if isinstance(agent, Mapping) and isinstance(extra, Mapping):
                    if not {"qpos", "qvel"}.issubset(agent):
                        raise AssertionError("PickCube agent state must expose qpos and qvel")
                    required = {"tcp_pose", "goal_pos"}
                    if not required.issubset(extra):
                        raise AssertionError(
                            "PickCube extra state is missing required fields: "
                            f"{sorted(required - set(extra))}"
                        )

    @staticmethod
    def _extract_rgb(observation: Mapping[str, Any]) -> Any:
        if "sensor_data" in observation:
            sensor_data = observation["sensor_data"]
            if not isinstance(sensor_data, Mapping) or BASE_CAMERA_NAME not in sensor_data:
                raise AssertionError(
                    f"observation must contain sensor_data[{BASE_CAMERA_NAME!r}]"
                )
            camera_data = sensor_data[BASE_CAMERA_NAME]
            if not isinstance(camera_data, Mapping) or "rgb" not in camera_data:
                raise AssertionError("base_camera observation must contain rgb")
            rgb = camera_data["rgb"]
        elif "rgb" in observation:
            # Helpful for already-flattened fake observations in unit tests.
            rgb = observation["rgb"]
        else:
            raise AssertionError("observation has no RGB sensor_data/base_camera")
        shape = tuple(int(v) for v in getattr(rgb, "shape", ()))
        if not shape or shape[-3:] != RGB_SHAPE:
            raise AssertionError(f"RGB must have trailing shape {RGB_SHAPE}, got {shape}")
        dtype = getattr(rgb, "dtype", None)
        expected_dtype = torch.uint8 if _is_torch_tensor(rgb) else np.dtype(np.uint8)
        if dtype != expected_dtype:
            raise AssertionError(f"RGB must be uint8, got {dtype}")
        return rgb

    @staticmethod
    def _extract_depth(observation: Mapping[str, Any]) -> Any:
        if "sensor_data" in observation:
            sensor_data = observation["sensor_data"]
            if not isinstance(sensor_data, Mapping) or BASE_CAMERA_NAME not in sensor_data:
                raise AssertionError(
                    f"observation must contain sensor_data[{BASE_CAMERA_NAME!r}]"
                )
            camera_data = sensor_data[BASE_CAMERA_NAME]
            if not isinstance(camera_data, Mapping) or "depth" not in camera_data:
                raise AssertionError("base_camera observation must contain depth")
            depth = camera_data["depth"]
        elif "depth" in observation:
            depth = observation["depth"]
        else:
            raise AssertionError("observation has no depth sensor_data/base_camera")
        shape = tuple(int(v) for v in getattr(depth, "shape", ()))
        if not shape or shape[-3:] != DEPTH_SHAPE:
            raise AssertionError(f"depth must have trailing shape {DEPTH_SHAPE}, got {shape}")
        dtype = getattr(depth, "dtype", None)
        expected_dtype = torch.int16 if _is_torch_tensor(depth) else np.dtype(np.int16)
        if dtype != expected_dtype:
            raise AssertionError(f"depth must be int16, got {dtype}")
        return depth

    @staticmethod
    def _extract_state(observation: Mapping[str, Any]) -> Any:
        # A raw, unflattened observation dictionary.
        if isinstance(observation.get("agent"), Mapping) and isinstance(
            observation.get("extra"), Mapping
        ):
            agent = observation["agent"]
            extra = observation["extra"]
            values = [agent["qpos"], agent["qvel"], extra["tcp_pose"], extra["goal_pos"]]
            state = _concat_last(values)
        else:
            if "state" not in observation:
                raise AssertionError("observation has no state")
            state = observation["state"]
            dim = _last_dim(state)
            if dim == 42:
                state = _concat_last(
                    [
                        state[..., RAW_STATE_SLICES["qpos"]],
                        state[..., RAW_STATE_SLICES["qvel"]],
                        state[..., RAW_STATE_SLICES["tcp_pose"]],
                        state[..., RAW_STATE_SLICES["goal_pos"]],
                    ]
                )
            elif dim != STATE_DIM:
                raise AssertionError(
                    f"raw state must be 42-D July state or frozen {STATE_DIM}-D state, got {dim}"
                )
        shape = tuple(int(v) for v in getattr(state, "shape", ()))
        if not shape or shape[-1] != STATE_DIM:
            raise AssertionError(f"state must have trailing shape ({STATE_DIM},), got {shape}")
        dtype = getattr(state, "dtype", None)
        expected_dtype = torch.float32 if _is_torch_tensor(state) else np.dtype(np.float32)
        if dtype != expected_dtype:
            raise AssertionError(f"state must be float32, got {dtype}")
        return state

    def observation(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(observation, Mapping):
            raise AssertionError(f"Experiment C expects a mapping observation, got {type(observation)}")
        rgb = self._extract_rgb(observation)
        depth = self._extract_depth(observation)
        state = self._extract_state(observation)
        return {"rgb": rgb, "depth": depth, "state": state}


def _torch_dtype_for_space(space: gym.Space) -> torch.dtype:
    dtype = np.dtype(space.dtype)
    if dtype == np.dtype(np.uint8):
        return torch.uint8
    if dtype == np.dtype(np.float32) or dtype == np.dtype(np.float64):
        return torch.float32
    if dtype == np.dtype(np.int16):
        return torch.int16
    if dtype == np.dtype(np.int32):
        return torch.int32
    if dtype == np.dtype(np.int64):
        return torch.int64
    raise TypeError(f"unsupported observation dtype for DictArray: {dtype}")


class DictArray:
    """A device-resident dict rollout buffer that preserves RGB as uint8."""

    def __init__(
        self,
        buffer_shape: Sequence[int],
        element_space: Optional[gym.spaces.Dict],
        data_dict: Optional[dict[str, Any]] = None,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.buffer_shape = tuple(int(v) for v in buffer_shape)
        self.data: dict[str, Any]
        if data_dict is not None:
            self.data = data_dict
        else:
            if not isinstance(element_space, gym.spaces.Dict):
                raise AssertionError("DictArray requires a gymnasium Dict element space")
            self.data = {}
            for key, space in element_space.items():
                if isinstance(space, gym.spaces.Dict):
                    self.data[key] = DictArray(self.buffer_shape, space, device=device)
                else:
                    dtype = _torch_dtype_for_space(space)
                    self.data[key] = torch.zeros(
                        self.buffer_shape + tuple(space.shape), dtype=dtype, device=device
                    )
        self._assert_contract_dtype()

    def _leaves(self) -> Iterator[tuple[str, torch.Tensor]]:
        for key, value in self.data.items():
            if isinstance(value, DictArray):
                yield from ((f"{key}.{subkey}", tensor) for subkey, tensor in value._leaves())
            else:
                yield key, value

    def _assert_contract_dtype(self) -> None:
        if "rgb" in self.data and isinstance(self.data["rgb"], torch.Tensor):
            assert self.data["rgb"].dtype == torch.uint8, (
                "Experiment C RGB buffer must remain torch.uint8, got "
                f"{self.data['rgb'].dtype}"
            )
        if "depth" in self.data and isinstance(self.data["depth"], torch.Tensor):
            assert self.data["depth"].dtype == torch.int16, (
                "Experiment C depth buffer must remain torch.int16, got "
                f"{self.data['depth'].dtype}"
            )
        if "state" in self.data and isinstance(self.data["state"], torch.Tensor):
            assert self.data["state"].dtype == torch.float32, (
                "Experiment C state buffer must remain torch.float32, got "
                f"{self.data['state'].dtype}"
            )

    def keys(self):
        return self.data.keys()

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, str):
            return self.data[index]
        return {key: value[index] for key, value in self.data.items()}

    def __setitem__(self, index: Any, value: Mapping[str, Any]) -> None:
        if not isinstance(value, Mapping):
            raise TypeError("DictArray assignments must be observation mappings")
        for key, incoming in value.items():
            target = self.data[key]
            if isinstance(target, DictArray):
                target[index] = incoming
                continue
            if not isinstance(incoming, torch.Tensor):
                incoming = torch.as_tensor(incoming, device=target.device)
            if incoming.device != target.device or incoming.dtype != target.dtype:
                incoming = incoming.to(device=target.device, dtype=target.dtype)
            target[index] = incoming
        self._assert_contract_dtype()

    @property
    def shape(self) -> tuple[int, ...]:
        return self.buffer_shape

    def reshape(self, shape: Sequence[int]) -> "DictArray":
        """Reshape only the leading buffer dimensions, resolving one inferred dimension."""

        requested = tuple(int(v) for v in shape)
        if requested.count(-1) > 1:
            raise ValueError(f"only one inferred dimension is allowed, got {requested}")
        if any(d < -1 for d in requested):
            raise ValueError(f"reshape dimensions must be non-negative or -1, got {requested}")
        old_numel = math.prod(self.buffer_shape)
        known_dims = tuple(d for d in requested if d != -1)
        known_numel = math.prod(known_dims)
        if -1 in requested:
            if known_numel == 0:
                raise ValueError(
                    f"cannot infer a dimension from zero known elements: {requested}"
                )
            if old_numel % known_numel != 0:
                raise ValueError(
                    f"cannot reshape {self.buffer_shape} ({old_numel} elements) to {requested}"
                )
            inferred = old_numel // known_numel
            new_shape = tuple(inferred if d == -1 else d for d in requested)
        else:
            new_shape = requested
        if math.prod(new_shape) != old_numel:
            raise ValueError(
                f"cannot reshape {self.buffer_shape} ({old_numel} elements) to {new_shape}"
            )

        old_prefix_len = len(self.buffer_shape)
        new_data: dict[str, Any] = {}
        for key, value in self.data.items():
            if isinstance(value, DictArray):
                new_data[key] = value.reshape(new_shape)
            else:
                value_shape = tuple(value.shape[old_prefix_len:])
                new_data[key] = value.reshape(new_shape + value_shape)
        return DictArray(new_shape, None, data_dict=new_data)

    @property
    def numel(self) -> int:
        return sum(int(tensor.numel()) for _, tensor in self._leaves())

    @property
    def theoretical_bytes(self) -> int:
        return sum(int(tensor.numel() * tensor.element_size()) for _, tensor in self._leaves())

    @property
    def storage_bytes(self) -> int:
        total = 0
        for _, tensor in self._leaves():
            # untyped_storage().nbytes() is the actual allocation size for
            # these contiguous leaves (and does not count Python containers).
            total += int(tensor.untyped_storage().nbytes())
        return total

    def diagnostics(self) -> dict[str, Any]:
        leaves = {}
        for key, tensor in self._leaves():
            leaves[key] = {
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "numel": int(tensor.numel()),
                "theoretical_bytes": int(tensor.numel() * tensor.element_size()),
                "storage_bytes": int(tensor.untyped_storage().nbytes()),
            }
        return {
            "buffer_shape": list(self.buffer_shape),
            "numel": self.numel,
            "theoretical_bytes": self.theoretical_bytes,
            "storage_bytes": self.storage_bytes,
            "leaves": leaves,
        }


# ---------------------------------------------------------------------------
# Visual policy
# ---------------------------------------------------------------------------
def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class NatureCNN(nn.Module):
    """NatureCNN for uint8 NHWC RGB + int16 NHWC depth and float32 state."""

    def __init__(self, sample_obs: Mapping[str, torch.Tensor]):
        super().__init__()
        assert tuple(sample_obs["rgb"].shape[-3:]) == RGB_SHAPE
        assert sample_obs["rgb"].dtype == torch.uint8
        assert tuple(sample_obs["depth"].shape[-3:]) == DEPTH_SHAPE
        assert sample_obs["depth"].dtype == torch.int16
        assert tuple(sample_obs["state"].shape[-1:]) == (STATE_DIM,)
        assert sample_obs["state"].dtype == torch.float32

        feature_size = 256
        # The RGB-D contract is exactly three RGB channels plus one depth
        # channel.  Keep the NatureCNN widths identical to Experiment B.
        in_channels = int(RGB_SHAPE[-1] + DEPTH_SHAPE[-1])
        assert in_channels == 4
        cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            sample_visual = torch.zeros(
                (1, in_channels, RGB_SHAPE[0], RGB_SHAPE[1]), dtype=torch.float32, device="cpu"
            )
            n_flatten = cnn(sample_visual).shape[1]
        self.rgb_extractor = nn.Sequential(
            cnn,
            nn.Linear(n_flatten, feature_size),
            nn.ReLU(),
        )
        self.state_extractor = nn.Linear(STATE_DIM, 256)
        self.out_features = feature_size + 256
        self.visual_features = feature_size

    @property
    def visual_extractor(self) -> nn.Module:
        """Compatibility/readability alias without registering a duplicate module."""

        return self.rgb_extractor

    def forward(self, observations: Mapping[str, torch.Tensor]) -> torch.Tensor:
        rgb = observations["rgb"]
        depth = observations["depth"]
        state = observations["state"]
        assert rgb.dtype == torch.uint8, f"RGB policy input must be torch.uint8, got {rgb.dtype}"
        assert depth.dtype == torch.int16, f"depth policy input must be torch.int16, got {depth.dtype}"
        assert state.dtype == torch.float32, f"state policy input must be torch.float32, got {state.dtype}"
        assert tuple(rgb.shape[-3:]) == RGB_SHAPE
        assert tuple(depth.shape[-3:]) == DEPTH_SHAPE
        # These are the only image conversions.  Storage and rollout tensors
        # remain uint8/int16; conversion occurs here immediately before NCHW
        # concatenation and the NatureCNN.
        rgb = rgb.float().permute(0, 3, 1, 2) / 255.0
        depth = depth.float().permute(0, 3, 1, 2) / 1024.0
        visual = torch.cat((rgb, depth), dim=1)
        rgb_features = self.rgb_extractor(visual)
        state_features = self.state_extractor(state)
        return torch.cat((rgb_features, state_features), dim=1)


class Agent(nn.Module):
    def __init__(self, envs: Any, sample_obs: Mapping[str, torch.Tensor]):
        super().__init__()
        self.feature_net = NatureCNN(sample_obs)
        latent_size = self.feature_net.out_features
        action_dim = int(np.prod(envs.single_action_space.shape))
        self.critic = nn.Sequential(
            layer_init(nn.Linear(latent_size, 512)),
            nn.ReLU(inplace=True),
            layer_init(nn.Linear(512, 1)),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(latent_size, 512)),
            nn.ReLU(inplace=True),
            layer_init(nn.Linear(512, action_dim), std=0.01 * np.sqrt(2)),
        )
        self.actor_logstd = nn.Parameter(torch.ones(1, action_dim) * -0.5)

    def get_features(self, x: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.feature_net(x)

    def get_value(self, x: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.critic(self.feature_net(x))

    def get_action(self, x: Mapping[str, torch.Tensor], deterministic: bool = False) -> torch.Tensor:
        features = self.feature_net(x)
        action_mean = self.actor_mean(features)
        if deterministic:
            return action_mean
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        return Normal(action_mean, action_std).sample()

    def get_action_and_value(
        self,
        x: Mapping[str, torch.Tensor],
        action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.feature_net(x)
        action_mean = self.actor_mean(features)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(features)


# ---------------------------------------------------------------------------
# Configuration, validation and metadata
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExperimentConfig:
    mode: str
    seed: int
    env_id: str
    obs_mode: str
    render_mode: str
    sim_backend: str
    reward_mode: str
    control_mode: str
    requested_total_timesteps: int
    actual_timesteps: int
    learning_rate: float
    adam_eps: float
    num_envs: int
    num_eval_envs: int
    num_steps: int
    num_eval_steps: int
    num_minibatches: int
    minibatch_size: int
    batch_size: int
    num_iterations: int
    update_epochs: int
    partial_reset: bool
    eval_partial_reset: bool
    reconfiguration_freq: Optional[int]
    eval_reconfiguration_freq: Optional[int]
    anneal_lr: bool
    gamma: float
    gae_lambda: float
    finite_horizon_gae: bool
    norm_adv: bool
    clip_coef: float
    clip_vloss: bool
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    target_kl: float
    reward_scale: float
    eval_freq: int
    torch_deterministic: bool
    cuda: bool
    capture_video: bool
    save_train_video_freq: Optional[int]
    track: bool
    save_model: bool
    checkpoint: Optional[str]
    resume: bool
    run_dir: Path


def _float_equal(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12)


def _config_json(config: ExperimentConfig) -> dict[str, Any]:
    result = dataclasses.asdict(config)
    result["run_dir"] = str(config.run_dir)
    result["capacity"] = dataclasses.asdict(CAPACITY_MAP[config.num_envs])
    return result


def _resume_compat_config(config: ExperimentConfig) -> dict[str, Any]:
    """Return fields that must match when resuming a sidecar.

    Invocation-only values (mode, checkpoint and resume) are deliberately
    excluded so a fresh manifest can be resumed with an explicit checkpoint
    without changing the frozen protocol or run identity.
    """

    result = _config_json(config)
    for key in ("mode", "checkpoint", "resume"):
        result.pop(key, None)
    return result


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _contract_sha256() -> str:
    return _sha256_json(PROTOCOL_CONTRACT)


def _source_sha256() -> str:
    return _sha256_json(SOURCE_RECORD)


def validate_experiment_config(config: ExperimentConfig, formal: bool = False) -> None:
    """Reject protocol/config drift before constructing an environment."""

    validate_protocol_contract()
    assert config.num_envs in CAPACITY_MAP, (
        f"num_envs must be one explicit capacity {tuple(CAPACITY_MAP)}, got {config.num_envs}"
    )
    spec = CAPACITY_MAP[config.num_envs]
    assert config.num_minibatches == spec.num_minibatches
    assert config.minibatch_size == spec.minibatch_size
    assert config.num_steps == 50
    assert config.batch_size == config.num_envs * config.num_steps
    assert config.batch_size // config.num_minibatches == 1600
    assert config.num_iterations == spec.num_iterations
    assert config.requested_total_timesteps == spec.requested_total_timesteps
    assert config.actual_timesteps == spec.actual_timesteps
    assert config.batch_size * config.num_iterations == config.actual_timesteps

    expected_exact = {
        "env_id": "PickCube-v1",
        "obs_mode": "rgb+depth",
        "render_mode": "all",
        "sim_backend": "physx_cuda",
        "reward_mode": "normalized_dense",
        "control_mode": "pd_joint_delta_pos",
        "num_eval_envs": 8,
        "num_eval_steps": 50,
        "partial_reset": True,
        "eval_partial_reset": False,
        "reconfiguration_freq": None,
        "eval_reconfiguration_freq": 1,
        "update_epochs": 8,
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
    }
    for key, expected in expected_exact.items():
        actual = getattr(config, key)
        assert actual == expected, f"frozen config drift: {key}={actual!r}, expected {expected!r}"
    expected_floats = {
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
    }
    for key, expected in expected_floats.items():
        actual = float(getattr(config, key))
        assert _float_equal(actual, expected), (
            f"frozen config drift: {key}={actual!r}, expected {expected!r}"
        )

    if formal:
        assert config.mode == "train"
        assert config.seed in (0, 1, 2), "formal runs permit only training seeds 0, 1, or 2"
        assert config.num_envs == 1024, "formal Experiment C capacity is fixed at 1024 environments"
        if config.resume:
            assert config.checkpoint is not None, "--resume requires --checkpoint"
            assert config.run_dir.exists(), "resume run directory must already exist"
        else:
            assert config.checkpoint is None, (
                "formal fresh runs start from scratch; use explicit --resume for checkpoints"
            )
            assert not config.run_dir.exists(), (
                f"formal target run directory already exists: {config.run_dir}; "
                "refusing overwrite/resume"
            )
    else:
        assert config.mode in ("smoke", "validate")
        assert config.seed >= 0
        assert config.checkpoint is None, "Experiment C smoke/validation does not support checkpoints"
        assert not config.resume, "Experiment C smoke/validation does not support resume"


def build_run_metadata(config: ExperimentConfig) -> dict[str, Any]:
    script_path = Path(__file__).resolve()
    contract = validate_protocol_contract()
    metadata = {
        "schema": "experiment-c-klfix-run-manifest-v1",
        "contract_version": CONTRACT_VERSION,
        "created_unix": time.time(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": list(sys.argv),
        "config": _config_json(config),
        "config_sha256": _sha256_json(_config_json(config)),
        "resume_config_sha256": _sha256_json(_resume_compat_config(config)),
        "source": dict(SOURCE_RECORD),
        "source_sha256": _source_sha256(),
        "contract": contract,
        "contract_sha256": _contract_sha256(),
        "script": {
            "path": str(script_path),
            "sha256": _sha256_file(script_path),
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
        },
    }
    return metadata


def _atomic_write_bytes(path: Path, writer: Callable[[Any], None]) -> None:
    """Write a file in the same directory and publish it with os.replace."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    temporary_path = Path(temporary)
    try:
        with temporary_path.open("wb") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    def writer(handle: Any) -> None:
        text = json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n"
        handle.write(text.encode("utf-8"))

    _atomic_write_bytes(path, writer)




def _manifest_path(run_dir: Path) -> Path:
    return Path(run_dir) / "run_config.json"


def _dtype_label(value: Any) -> str:
    label = str(getattr(value, "dtype", value))
    return label[6:] if label.startswith("torch.") else label


def _tensor_min_max(value: torch.Tensor) -> tuple[Optional[float], Optional[float]]:
    if int(value.numel()) == 0:
        return None, None
    return float(value.min().item()), float(value.max().item())


def build_runtime_observation_evidence(observation: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Build JSON-safe evidence for the first real RGB-D train reset."""

    _assert_observation_contract(observation)
    rgb = observation["rgb"]
    depth = observation["depth"]
    state = observation["state"]
    rgb_min, rgb_max = _tensor_min_max(rgb)
    depth_min, depth_max = _tensor_min_max(depth)
    state_min, state_max = _tensor_min_max(state)
    depth_finite_ratio = float(
        torch.isfinite(depth.to(dtype=torch.float32)).to(dtype=torch.float32).mean().item()
    ) if int(depth.numel()) else 1.0
    aligned_resolution = (
        tuple(int(v) for v in rgb.shape[-3:-1])
        == tuple(int(v) for v in depth.shape[-3:-1])
        == (RGB_SHAPE[0], RGB_SHAPE[1])
    )
    evidence = {
        "camera": BASE_CAMERA_NAME,
        "aligned_resolution": bool(aligned_resolution),
        "rgb": {
            "shape": list(int(v) for v in rgb.shape[-3:]),
            "dtype": _dtype_label(rgb),
            "min": rgb_min,
            "max": rgb_max,
        },
        "depth": {
            "shape": list(int(v) for v in depth.shape[-3:]),
            "dtype": _dtype_label(depth),
            "min": depth_min,
            "max": depth_max,
            "finite_ratio": depth_finite_ratio,
            "raw_encoding": "int16 millimeters",
            "policy_normalization_divisor": 1024.0,
        },
        "state": {
            "shape": list(int(v) for v in state.shape[-1:]),
            "dtype": _dtype_label(state),
            "min": state_min,
            "max": state_max,
        },
        # Flat aliases make the runtime range evidence easy to audit without
        # changing the exact observation contract itself.
        "rgb_min": rgb_min,
        "rgb_max": rgb_max,
        "depth_min": depth_min,
        "depth_max": depth_max,
        "depth_finite_ratio": depth_finite_ratio,
    }
    if not evidence["aligned_resolution"]:
        raise AssertionError("RGB and depth resolutions are not aligned")
    return evidence


def _load_manifest_for_update(run_dir: Path) -> dict[str, Any]:
    path = _manifest_path(run_dir)
    if not path.is_file():
        raise FileNotFoundError(f"missing run manifest: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"run manifest is not a JSON object: {path}")
    return payload


def record_runtime_observation(run_dir: Path, observation: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Atomically add runtime evidence while preserving manifest identity fields."""

    path = _manifest_path(run_dir)
    payload = _load_manifest_for_update(run_dir)
    original_config = payload.get("config")
    original_command = payload.get("command")
    evidence = build_runtime_observation_evidence(observation)
    payload["runtime_observation"] = evidence
    if payload.get("config") != original_config or payload.get("command") != original_command:
        raise AssertionError("manifest identity fields changed while recording runtime evidence")
    _write_json_atomic(path, payload)
    return evidence


def append_resume_history(
    run_dir: Path,
    checkpoint: Path,
    sidecar: Path,
    state: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically append one explicit resume event without rewriting config/command."""

    path = _manifest_path(run_dir)
    payload = _load_manifest_for_update(run_dir)
    original_config = payload.get("config")
    original_command = payload.get("command")
    config_payload = original_config if isinstance(original_config, Mapping) else {}
    event = {
        "seed": config_payload.get("seed"),
        "num_envs": config_payload.get("num_envs"),
        "source_checkpoint": str(Path(checkpoint).resolve()),
        "source_sidecar": str(Path(sidecar).resolve()),
        "checkpoint": str(Path(checkpoint).resolve()),
        "sidecar": str(Path(sidecar).resolve()),
        "iteration": int(state["iteration"]),
        "global_step": int(state["global_step"]),
        "resumed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    history = payload.get("resume_history", [])
    if not isinstance(history, list):
        raise RuntimeError("run manifest resume_history must be a list")
    history = list(history)
    history.append(event)
    payload["resume_history"] = history
    if payload.get("config") != original_config or payload.get("command") != original_command:
        raise AssertionError("manifest config/command changed while recording resume history")
    _write_json_atomic(path, payload)
    return event


# ---------------------------------------------------------------------------
# Atomic checkpoints and resumable training state
# ---------------------------------------------------------------------------
TRAINING_STATE_SCHEMA = "experiment-c-klfix-training-state-v1"
TRAINING_STATE_FILENAME = "training_state.pt"
LATEST_CHECKPOINT_FILENAME = "latest_ckpt.pt"
FINAL_CHECKPOINT_FILENAME = "final_ckpt.pt"
KL_DIAGNOSTICS_SCHEMA = "experiment-c-klfix-kl-diagnostics-v1"
KL_DIAGNOSTICS_FILENAME = "kl_diagnostics.jsonl"


def _atomic_torch_save(path: Path, payload: Any) -> None:
    _atomic_write_bytes(path, lambda handle: torch.save(payload, handle))


def _cpu_state_dict(agent: Agent) -> dict[str, torch.Tensor]:
    return {key: value.detach().to(device="cpu").clone() for key, value in agent.state_dict().items()}


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    if isinstance(numpy_state, list):
        numpy_state = tuple(numpy_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _training_state_path(run_dir: Path) -> Path:
    return Path(run_dir) / TRAINING_STATE_FILENAME


def _paired_state_path(checkpoint: Path) -> Path:
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.name + ".state.pt")


def _candidate_state_paths(checkpoint: Path, run_dir: Path) -> tuple[Path, ...]:
    checkpoint = Path(checkpoint).resolve()
    run_dir = Path(run_dir).resolve()
    candidates = (
        _paired_state_path(checkpoint),
        checkpoint.with_suffix(".state.pt"),
        run_dir / TRAINING_STATE_FILENAME,
        run_dir / "latest_training_state.pt",
    )
    return tuple(dict.fromkeys(path.resolve() for path in candidates))


def _load_torch_payload(path: Path, map_location: Any = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def build_training_state(
    agent: Agent,
    optimizer: Any,
    config: ExperimentConfig,
    iteration: int,
    global_step: int,
    model_checkpoint: Path,
) -> dict[str, Any]:
    """Build a sidecar whose boundary is always a completed PPO iteration."""

    if iteration < 0 or iteration > config.num_iterations:
        raise ValueError(f"invalid completed iteration {iteration}")
    expected_step = iteration * config.batch_size
    if int(global_step) != expected_step:
        raise ValueError(
            f"training-state boundary mismatch: iteration={iteration}, "
            f"global_step={global_step}, expected={expected_step}"
        )
    config_payload = _config_json(config)
    compat_payload = _resume_compat_config(config)
    return {
        "schema": TRAINING_STATE_SCHEMA,
        "contract_version": CONTRACT_VERSION,
        "iteration": int(iteration),
        "global_step": int(global_step),
        "agent": _cpu_state_dict(agent),
        "agent_state_dict": _cpu_state_dict(agent),
        "optimizer": optimizer.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng": _capture_rng_state(),
        "config": config_payload,
        "config_sha256": _sha256_json(config_payload),
        "resume_config": compat_payload,
        "resume_config_sha256": _sha256_json(compat_payload),
        "source": dict(SOURCE_RECORD),
        "source_sha256": _source_sha256(),
        "contract": validate_protocol_contract(),
        "contract_sha256": _contract_sha256(),
        "model_checkpoint": str(Path(model_checkpoint).resolve()),
    }


def save_checkpoint_bundle(
    agent: Agent,
    optimizer: Any,
    config: ExperimentConfig,
    iteration: int,
    global_step: int,
    model_checkpoint: Path,
    state_sidecar: Optional[Path] = None,
) -> Path:
    """Publish model and resumable sidecar atomically at a full boundary."""

    model_checkpoint = Path(model_checkpoint).resolve()
    state_sidecar = Path(state_sidecar or _training_state_path(config.run_dir)).resolve()
    payload = build_training_state(
        agent, optimizer, config, iteration, global_step, model_checkpoint
    )
    _atomic_torch_save(model_checkpoint, payload["agent"])
    _atomic_torch_save(state_sidecar, payload)
    return model_checkpoint



def _kl_diagnostics_path(run_dir: Path) -> Path:
    return Path(run_dir).resolve() / KL_DIAGNOSTICS_FILENAME


def _diagnostic_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        value = value.detach().item()
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"KL diagnostic value is not finite: {value!r}")
    return result


def _terminal_loss_metrics(update_metrics: Mapping[str, Any]) -> dict[str, float]:
    return {
        "old_approx_kl": _diagnostic_float(update_metrics["old_approx_kl"]),
        "approx_kl": _diagnostic_float(update_metrics["approx_kl"]),
        "clipfrac": _diagnostic_float(update_metrics["clipfrac"]),
        "pg_loss": _diagnostic_float(update_metrics["pg_loss"]),
        "v_loss": _diagnostic_float(update_metrics["v_loss"]),
        "entropy_loss": _diagnostic_float(update_metrics["entropy_loss"]),
    }


def build_kl_diagnostic(
    config: ExperimentConfig,
    iteration: int,
    global_step: int,
    update_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one durable per-iteration record from existing PPO forwards."""

    expected_updates = int(config.update_epochs * config.num_minibatches)
    if int(update_metrics["expected_updates"]) != expected_updates:
        raise ValueError("KL diagnostic expected update count drifted")
    if int(global_step) != int(iteration) * int(config.batch_size):
        raise ValueError("KL diagnostic iteration/global-step boundary mismatch")
    terminal = _terminal_loss_metrics(update_metrics)
    trigger = bool(update_metrics.get("target_kl_triggered", False))
    stop_epoch = update_metrics.get("stop_epoch")
    stop_minibatch = update_metrics.get("stop_minibatch")
    stop_start = update_metrics.get("stop_start")
    stop_kl = update_metrics.get("stop_kl")
    if trigger:
        if stop_epoch is None or stop_minibatch is None or stop_start is None or stop_kl is None:
            raise ValueError("triggered KL diagnostic lacks a stop location")
        stop_kl = _diagnostic_float(stop_kl)
    else:
        stop_epoch = stop_minibatch = stop_start = stop_kl = None
    record = {
        "schema": KL_DIAGNOSTICS_SCHEMA,
        "iteration": int(iteration),
        "global_step": int(global_step),
        "updates": int(update_metrics["updates"]),
        "expected_updates": expected_updates,
        "target_kl": None if config.target_kl is None else float(config.target_kl),
        "trigger": trigger,
        "stop_epoch": None if stop_epoch is None else int(stop_epoch),
        "stop_minibatch": None if stop_minibatch is None else int(stop_minibatch),
        "stop_start": None if stop_start is None else int(stop_start),
        "stop_minibatch_start": None if stop_start is None else int(stop_start),
        "stop_kl": stop_kl,
        "max_approx_kl": _diagnostic_float(update_metrics["max_approx_kl"]),
        "terminal": terminal,
        "terminal_metrics": terminal,
        "loss_metrics": terminal,
    }
    return record


def _read_kl_diagnostics(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise RuntimeError(f"KL diagnostics file is empty: {path}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"KL diagnostics line {line_number} is not valid JSON: {path}"
            ) from exc
        if not isinstance(payload, dict):
            raise RuntimeError(f"KL diagnostics line {line_number} is not an object: {path}")
        if payload.get("schema") != KL_DIAGNOSTICS_SCHEMA:
            raise RuntimeError(f"KL diagnostics schema drift at line {line_number}: {path}")
        records.append(payload)
    return records


def validate_kl_diagnostics(
    run_dir: Path,
    config: ExperimentConfig,
    expected_iteration: int,
    expected_global_step: int,
) -> list[dict[str, Any]]:
    """Fail closed on missing, duplicate, or non-contiguous iteration records."""

    path = _kl_diagnostics_path(run_dir)
    records = _read_kl_diagnostics(path)
    if int(expected_iteration) == 0:
        if records:
            raise RuntimeError(
                f"fresh C-KLFix run has unexpected KL diagnostics: {path}"
            )
        return records
    if len(records) != int(expected_iteration):
        raise RuntimeError(
            f"KL diagnostics count={len(records)} does not match completed "
            f"iteration={expected_iteration}: {path}"
        )
    expected_updates = int(config.update_epochs * config.num_minibatches)
    for index, record in enumerate(records, start=1):
        if int(record.get("iteration", -1)) != index:
            raise RuntimeError(f"KL diagnostics iteration sequence is not contiguous: {path}")
        expected_step = index * int(config.batch_size)
        if int(record.get("global_step", -1)) != expected_step:
            raise RuntimeError(f"KL diagnostics global-step sequence drifted: {path}")
        if int(record.get("expected_updates", -1)) != expected_updates:
            raise RuntimeError(f"KL diagnostics expected update count drifted: {path}")
        if isinstance(record.get("trigger"), bool) is False:
            raise RuntimeError(f"KL diagnostics trigger must be boolean: {path}")
        if int(record.get("updates", -1)) < 0 or int(record.get("updates", -1)) > expected_updates:
            raise RuntimeError(f"KL diagnostics update count is invalid: {path}")
        _diagnostic_float(record.get("max_approx_kl"))
        _terminal_loss_metrics(record.get("terminal", {}))
        if bool(record["trigger"]):
            if record.get("stop_epoch") is None or record.get("stop_minibatch") is None:
                raise RuntimeError(f"triggered KL diagnostics lack a stop location: {path}")
            _diagnostic_float(record.get("stop_kl"))
        elif any(record.get(key) is not None for key in ("stop_epoch", "stop_minibatch", "stop_start", "stop_kl")):
            raise RuntimeError(f"non-triggered KL diagnostics contain a stop location: {path}")
    return records


def append_kl_diagnostic(run_dir: Path, record: Mapping[str, Any]) -> None:
    """Append exactly one JSONL record with write+fsync and directory fsync."""

    path = _kl_diagnostics_path(run_dir)
    records = _read_kl_diagnostics(path)
    expected_iteration = len(records) + 1
    if int(record.get("iteration", -1)) != expected_iteration:
        raise RuntimeError(
            f"refusing duplicate/out-of-order KL diagnostic iteration "
            f"{record.get('iteration')!r}; expected {expected_iteration}"
        )
    line = (json.dumps(dict(record), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        written = os.write(fd, line)
        if written != len(line):
            raise OSError(f"short KL diagnostics append: {written}/{len(line)} bytes")
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        directory_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError:
        # File fsync is mandatory; directory fsync is best-effort on platforms
        # that reject opening a directory read-only.
        pass


def validate_training_state(
    state: Mapping[str, Any], config: ExperimentConfig, checkpoint: Path
) -> None:
    """Fail closed on protocol, identity, hash, or boundary drift."""

    assert state.get("schema") == TRAINING_STATE_SCHEMA, (
        f"unsupported training-state schema: {state.get('schema')!r}"
    )
    assert state.get("contract_version") == CONTRACT_VERSION
    assert state.get("source_sha256") == _source_sha256(), "frozen source hash mismatch"
    assert state.get("contract_sha256") == _contract_sha256(), "protocol contract hash mismatch"
    expected_compat = _resume_compat_config(config)
    assert state.get("resume_config_sha256") == _sha256_json(expected_compat), (
        "resume config hash mismatch: seed/run/capacity/protocol changed"
    )
    assert state.get("resume_config") == expected_compat, (
        "resume config differs from the saved seed/run/capacity/protocol"
    )
    iteration = int(state.get("iteration", -1))
    global_step = int(state.get("global_step", -1))
    assert 0 <= iteration <= config.num_iterations
    assert global_step == iteration * config.batch_size, (
        "resume is permitted only at a full PPO iteration boundary"
    )
    assert isinstance(state.get("agent"), Mapping)
    assert isinstance(state.get("optimizer"), Mapping)
    assert isinstance(state.get("rng"), Mapping)
    checkpoint = Path(checkpoint).resolve()
    saved_model = state.get("model_checkpoint")
    if saved_model is not None:
        saved_model_path = Path(str(saved_model)).resolve()
        assert saved_model_path == checkpoint or saved_model_path.name in {
            LATEST_CHECKPOINT_FILENAME,
            FINAL_CHECKPOINT_FILENAME,
        }, "checkpoint is not the model paired with this training state"


def load_training_state(
    checkpoint: Path, config: ExperimentConfig, device: torch.device
) -> tuple[dict[str, Any], Path]:
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"resume checkpoint does not exist: {checkpoint}")
    state_path = next((path for path in _candidate_state_paths(checkpoint, config.run_dir) if path.is_file()), None)
    if state_path is None:
        raise FileNotFoundError(
            f"no atomic training-state sidecar found for {checkpoint}; "
            f"checked {[str(path) for path in _candidate_state_paths(checkpoint, config.run_dir)]}"
        )
    state = _load_torch_payload(state_path, map_location="cpu")
    if not isinstance(state, Mapping):
        raise RuntimeError(f"training-state sidecar is not a mapping: {state_path}")
    validate_training_state(state, config, checkpoint)
    model_state = _load_torch_payload(checkpoint, map_location=device)
    if not isinstance(model_state, Mapping):
        raise RuntimeError(f"checkpoint is not a state_dict mapping: {checkpoint}")
    state = dict(state)
    state["_model_state"] = model_state
    state["_state_path"] = str(state_path)
    return state, state_path


def preflight_resume_run(config: ExperimentConfig) -> None:
    """Check an explicit resume without creating or mutating the run."""

    assert config.resume and config.checkpoint is not None
    run_dir = config.run_dir.resolve()
    checkpoint = Path(config.checkpoint).resolve()
    assert run_dir.is_dir(), f"resume run directory does not exist: {run_dir}"
    assert checkpoint.parent == run_dir, (
        "resume checkpoint must be inside --run-dir; refusing cross-run resume"
    )
    manifest_path = run_dir / "run_config.json"
    assert manifest_path.is_file(), f"missing run manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest.get("schema") == "experiment-c-klfix-run-manifest-v1"
    assert manifest.get("contract_sha256") == _contract_sha256()
    assert manifest.get("source_sha256") == _source_sha256()
    state_path = next((path for path in _candidate_state_paths(checkpoint, run_dir) if path.is_file()), None)
    if state_path is None:
        raise FileNotFoundError(f"missing atomic training-state sidecar for {checkpoint}")
    state = _load_torch_payload(state_path, map_location="cpu")
    if not isinstance(state, Mapping):
        raise RuntimeError(f"training-state sidecar is not a mapping: {state_path}")
    validate_training_state(state, config, checkpoint)
    validate_kl_diagnostics(
        run_dir, config, int(state["iteration"]), int(state["global_step"])
    )
    if int(state["iteration"]) >= config.num_iterations:
        raise RuntimeError("resume checkpoint is already at the final iteration")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "formal Experiment C resume requires CUDA for physx_cuda and RGB-D rendering"
        )


def preflight_formal_run(config: ExperimentConfig) -> None:
    """Perform all non-mutating formal checks before allocating an environment."""

    validate_experiment_config(config, formal=True)
    if config.resume:
        preflight_resume_run(config)
        return
    target = config.run_dir.resolve()
    if target == PROJECT_ROOT.resolve() or target == Path("/"):
        raise AssertionError(f"refusing unsafe formal run directory: {target}")
    if target.exists():
        raise FileExistsError(f"formal target run directory must not exist: {target}")
    if target.parent.exists() and not target.parent.is_dir():
        raise NotADirectoryError(f"formal run parent is not a directory: {target.parent}")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "formal Experiment C requires CUDA for physx_cuda and RGB-D rendering; "
            "use --validate for a dry contract check"
        )


def create_formal_run(config: ExperimentConfig) -> Path:
    """Atomically claim the new run directory and write its frozen manifest."""

    preflight_formal_run(config)
    if config.resume:
        return config.run_dir.resolve()
    target = config.run_dir.resolve()
    target.mkdir(parents=True, exist_ok=False)
    _write_json_atomic(target / "run_config.json", build_run_metadata(config))
    return target


def _default_run_dir(seed: int, num_envs: int) -> Path:
    return PROJECT_ROOT / "runs" / f"experiment_c_klfix_pickcube_s{seed}_{num_envs}envs_10m"


def _namespace_to_config(namespace: argparse.Namespace, mode: str) -> ExperimentConfig:
    spec = CAPACITY_MAP[int(namespace.num_envs)]
    requested_minibatches = namespace.num_minibatches
    if requested_minibatches is None:
        requested_minibatches = spec.num_minibatches
    if namespace.run_dir:
        run_dir = Path(namespace.run_dir).expanduser().resolve()
    elif namespace.resume and namespace.checkpoint:
        run_dir = Path(namespace.checkpoint).expanduser().resolve().parent
    else:
        run_dir = _default_run_dir(namespace.seed, namespace.num_envs).resolve()
    return ExperimentConfig(
        mode=mode,
        seed=int(namespace.seed),
        env_id=namespace.env_id,
        obs_mode=namespace.obs_mode,
        render_mode=namespace.render_mode,
        sim_backend=namespace.sim_backend,
        reward_mode=namespace.reward_mode,
        control_mode=namespace.control_mode,
        requested_total_timesteps=(
            spec.requested_total_timesteps
            if namespace.total_timesteps is None
            else int(namespace.total_timesteps)
        ),
        actual_timesteps=spec.actual_timesteps,
        learning_rate=float(namespace.learning_rate),
        adam_eps=float(namespace.adam_eps),
        num_envs=int(namespace.num_envs),
        num_eval_envs=int(namespace.num_eval_envs),
        num_steps=int(namespace.num_steps),
        num_eval_steps=int(namespace.num_eval_steps),
        num_minibatches=int(requested_minibatches),
        minibatch_size=int(namespace.minibatch_size),
        batch_size=int(namespace.num_envs * namespace.num_steps),
        num_iterations=spec.num_iterations,
        update_epochs=int(namespace.update_epochs),
        partial_reset=bool(namespace.partial_reset),
        eval_partial_reset=bool(namespace.eval_partial_reset),
        reconfiguration_freq=namespace.reconfiguration_freq,
        eval_reconfiguration_freq=namespace.eval_reconfiguration_freq,
        anneal_lr=bool(namespace.anneal_lr),
        gamma=float(namespace.gamma),
        gae_lambda=float(namespace.gae_lambda),
        finite_horizon_gae=bool(namespace.finite_horizon_gae),
        norm_adv=bool(namespace.norm_adv),
        clip_coef=float(namespace.clip_coef),
        clip_vloss=bool(namespace.clip_vloss),
        ent_coef=float(namespace.ent_coef),
        vf_coef=float(namespace.vf_coef),
        max_grad_norm=float(namespace.max_grad_norm),
        target_kl=float(namespace.target_kl),
        reward_scale=float(namespace.reward_scale),
        eval_freq=int(namespace.eval_freq),
        torch_deterministic=bool(namespace.torch_deterministic),
        cuda=bool(namespace.cuda),
        capture_video=bool(namespace.capture_video),
        save_train_video_freq=None,
        track=bool(namespace.track),
        save_model=True,
        checkpoint=(
            str(Path(namespace.checkpoint).expanduser().resolve())
            if namespace.checkpoint
            else None
        ),
        resume=bool(namespace.resume),
        run_dir=run_dir,
    )


# ---------------------------------------------------------------------------
# Environment, diagnostics and PPO helpers
# ---------------------------------------------------------------------------
def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic


def _assert_observation_space(space: gym.Space, num_envs: int) -> None:
    assert isinstance(space, gym.spaces.Dict), f"observation must be Dict, got {space}"
    assert tuple(space.keys()) == OBS_KEYS, f"observation keys drifted: {tuple(space.keys())}"
    rgb_space = space["rgb"]
    depth_space = space["depth"]
    state_space = space["state"]
    assert isinstance(rgb_space, gym.spaces.Box)
    assert isinstance(depth_space, gym.spaces.Box)
    assert isinstance(state_space, gym.spaces.Box)
    assert tuple(rgb_space.shape) == RGB_SHAPE
    assert np.dtype(rgb_space.dtype) == RGB_DTYPE
    assert tuple(depth_space.shape) == DEPTH_SHAPE
    assert np.dtype(depth_space.dtype) == DEPTH_DTYPE
    assert tuple(state_space.shape) == (STATE_DIM,)
    assert np.dtype(state_space.dtype) == STATE_DTYPE
    assert num_envs > 0


def _assert_observation_contract(observation: Mapping[str, Any], *, batched: bool = True) -> None:
    """Validate keys, trailing shapes, dtypes, and safe runtime image ranges."""

    assert isinstance(observation, Mapping)
    assert tuple(observation.keys()) == OBS_KEYS, (
        f"observation keys drifted: {tuple(observation.keys())}"
    )
    rgb = observation["rgb"]
    depth = observation["depth"]
    state = observation["state"]
    rgb_shape = tuple(int(v) for v in getattr(rgb, "shape", ()))
    depth_shape = tuple(int(v) for v in getattr(depth, "shape", ()))
    state_shape = tuple(int(v) for v in getattr(state, "shape", ()))
    assert rgb_shape[-3:] == RGB_SHAPE, rgb_shape
    assert depth_shape[-3:] == DEPTH_SHAPE, depth_shape
    assert state_shape[-1:] == (STATE_DIM,), state_shape
    assert rgb.dtype == torch.uint8
    assert depth.dtype == torch.int16
    assert state.dtype == torch.float32
    # The simulated standard depth representation is millimetres in int16.
    # Avoid expensive reductions for empty fake observations.
    if int(rgb.numel()) and hasattr(torch, "amin"):
        assert bool((rgb >= 0).all()) and bool((rgb <= 255).all())
    if int(depth.numel()) and hasattr(torch, "amin"):
        assert bool((depth >= 0).all()) and bool((depth <= 32767).all())
    if int(state.numel()) and hasattr(torch, "isfinite"):
        assert bool(torch.isfinite(state).all())


def make_envs(config: ExperimentConfig, run_dir: Path) -> tuple[Any, Any]:
    env_kwargs = {
        "obs_mode": config.obs_mode,
        "render_mode": config.render_mode,
        "sim_backend": config.sim_backend,
        "reward_mode": config.reward_mode,
        "control_mode": config.control_mode,
    }
    train = gym.make(
        config.env_id,
        num_envs=config.num_envs,
        reconfiguration_freq=config.reconfiguration_freq,
        **env_kwargs,
    )
    evaluation = gym.make(
        config.env_id,
        num_envs=config.num_eval_envs,
        reconfiguration_freq=config.eval_reconfiguration_freq,
        **env_kwargs,
    )
    train = ExperimentCObservationWrapper(train)
    evaluation = ExperimentCObservationWrapper(evaluation)

    if isinstance(train.action_space, gym.spaces.Dict):
        train = FlattenActionSpaceWrapper(train)
        evaluation = FlattenActionSpaceWrapper(evaluation)

    if config.capture_video:
        eval_output_dir = run_dir / "videos"
        evaluation = RecordEpisode(
            evaluation,
            output_dir=str(eval_output_dir),
            save_trajectory=False,
            max_steps_per_video=config.num_eval_steps,
            video_fps=30,
        )
        # Frozen protocol deliberately has no train video capture.
        assert config.save_train_video_freq is None

    train = ManiSkillVectorEnv(
        train,
        config.num_envs,
        ignore_terminations=not config.partial_reset,
        record_metrics=True,
    )
    evaluation = ManiSkillVectorEnv(
        evaluation,
        config.num_eval_envs,
        ignore_terminations=not config.eval_partial_reset,
        record_metrics=True,
    )
    assert isinstance(train.single_action_space, gym.spaces.Box), (
        "only continuous action space is supported"
    )
    _assert_observation_space(train.single_observation_space, config.num_envs)
    _assert_observation_space(evaluation.single_observation_space, config.num_eval_envs)
    return train, evaluation


class NullLogger:
    def add_scalar(self, tag: str, scalar_value: Any, step: int) -> None:
        return None

    def close(self) -> None:
        return None


class Logger:
    def __init__(self, tensorboard: SummaryWriter):
        self.writer = tensorboard

    def add_scalar(self, tag: str, scalar_value: Any, step: int) -> None:
        self.writer.add_scalar(tag, scalar_value, step)

    def close(self) -> None:
        self.writer.close()


class StageDiagnostics:
    """Durable JSON-ish stage/memory diagnostics for isolated smoke runs."""

    def __init__(self, device: torch.device):
        self.device = device
        self.last_memory: dict[str, Any] = self.memory()

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def memory(self) -> dict[str, Any]:
        self.synchronize()
        if self.device.type != "cuda" or not torch.cuda.is_available():
            value = {
                "cuda": False,
                "device": str(self.device),
                "allocated": None,
                "reserved": None,
                "peak_allocated": None,
                "peak_reserved": None,
                "device_free": None,
            }
            self.last_memory = value
            return value
        free, total = torch.cuda.mem_get_info(self.device)
        value = {
            "cuda": True,
            "device": str(self.device),
            "allocated": int(torch.cuda.memory_allocated(self.device)),
            "reserved": int(torch.cuda.memory_reserved(self.device)),
            "peak_allocated": int(torch.cuda.max_memory_allocated(self.device)),
            "peak_reserved": int(torch.cuda.max_memory_reserved(self.device)),
            "device_free": int(free),
            "device_total": int(total),
        }
        self.last_memory = value
        return value

    def emit(self, payload: Mapping[str, Any]) -> None:
        print(json.dumps(dict(payload), sort_keys=True, default=str), flush=True)

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        before = self.memory()
        self.emit({"stage": name, "marker": "begin", "memory": before})
        try:
            yield
        except BaseException as exc:
            after = self.memory()
            self.emit(
                {
                    "stage": name,
                    "marker": "error",
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                    "traceback": traceback.format_exc(),
                    "last_memory": self.last_memory,
                    "memory_before": before,
                    "memory_after": after,
                }
            )
            if _is_oom(exc):
                if name in {"ppo_minibatch_forward", "ppo_backward_optimizer"}:
                    guidance = (
                        "capacity fallback invalid for PPO forward/backward OOM; "
                        "terminate this process and fix the model/update or rerun the "
                        "same explicit capacity"
                    )
                else:
                    guidance = (
                        "rerun as a separate process with an explicit capacity: "
                        "1024 -> 512 -> 256; no in-process fallback is permitted"
                    )
                raise RuntimeError(
                    f"{guidance}; stage={name}; last_memory={self.last_memory}; "
                    f"original_exception={type(exc).__name__}: {exc}"
                ) from exc
            raise
        finally:
            after = self.memory()
            self.emit(
                {
                    "stage": name,
                    "marker": "end",
                    "memory_before": before,
                    "memory_after": after,
                }
            )

    def marker(self, stage: str, marker: str, **extra: Any) -> None:
        payload = {"stage": stage, "marker": marker}
        payload.update(extra)
        self.emit(payload)


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return True
    cuda_oom = getattr(torch.cuda, "OutOfMemoryError", None)
    return cuda_oom is not None and isinstance(exc, cuda_oom)


def _buffer_and_ppo_tensors(
    config: ExperimentConfig, envs: Any, device: torch.device
) -> tuple[DictArray, dict[str, torch.Tensor]]:
    obs = DictArray((config.num_steps, config.num_envs), envs.single_observation_space, device=device)
    assert obs["rgb"].dtype == torch.uint8
    assert obs["depth"].dtype == torch.int16
    assert obs["state"].dtype == torch.float32
    tensors = {
        "actions": torch.zeros(
            (config.num_steps, config.num_envs) + tuple(envs.single_action_space.shape),
            device=device,
        ),
        "logprobs": torch.zeros((config.num_steps, config.num_envs), device=device),
        "rewards": torch.zeros((config.num_steps, config.num_envs), device=device),
        "dones": torch.zeros((config.num_steps, config.num_envs), device=device),
        "values": torch.zeros((config.num_steps, config.num_envs), device=device),
    }
    assert obs.shape == (config.num_steps, config.num_envs)
    assert obs["rgb"].numel() == config.num_steps * config.num_envs * math.prod(RGB_SHAPE)
    assert obs["depth"].numel() == config.num_steps * config.num_envs * math.prod(DEPTH_SHAPE)
    assert config.batch_size // config.num_minibatches == config.minibatch_size
    return obs, tensors


def _clip_action_fn(envs: Any, device: torch.device) -> Callable[[torch.Tensor], torch.Tensor]:
    low = torch.as_tensor(envs.single_action_space.low, device=device)
    high = torch.as_tensor(envs.single_action_space.high, device=device)

    def clip_action(action: torch.Tensor) -> torch.Tensor:
        return torch.clamp(action.detach(), low, high)

    return clip_action


def _compute_gae(
    agent: Agent,
    next_obs: Mapping[str, torch.Tensor],
    next_done: torch.Tensor,
    obs: DictArray,
    tensors: Mapping[str, torch.Tensor],
    final_values: torch.Tensor,
    config: ExperimentConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    rewards = tensors["rewards"]
    values = tensors["values"]
    dones = tensors["dones"]
    with torch.no_grad():
        next_value = agent.get_value(next_obs).reshape(1, -1)
        advantages = torch.zeros_like(rewards)
        lastgaelam: torch.Tensor | float = 0
        for t in reversed(range(config.num_steps)):
            if t == config.num_steps - 1:
                next_not_done = 1.0 - next_done
                nextvalues = next_value
            else:
                next_not_done = 1.0 - dones[t + 1]
                nextvalues = values[t + 1]
            real_next_values = next_not_done * nextvalues + final_values[t]
            if config.finite_horizon_gae:
                if t == config.num_steps - 1:
                    lam_coef_sum = 0.0
                    reward_term_sum = 0.0
                    value_term_sum = 0.0
                lam_coef_sum = lam_coef_sum * next_not_done
                reward_term_sum = reward_term_sum * next_not_done
                value_term_sum = value_term_sum * next_not_done
                lam_coef_sum = 1 + config.gae_lambda * lam_coef_sum
                reward_term_sum = (
                    config.gae_lambda * config.gamma * reward_term_sum
                    + lam_coef_sum * rewards[t]
                )
                value_term_sum = (
                    config.gae_lambda * config.gamma * value_term_sum
                    + config.gamma * real_next_values
                )
                advantages[t] = (
                    reward_term_sum + value_term_sum
                ) / lam_coef_sum - values[t]
            else:
                delta = rewards[t] + config.gamma * real_next_values - values[t]
                lastgaelam = delta + config.gamma * config.gae_lambda * next_not_done * lastgaelam
                advantages[t] = lastgaelam
        returns = advantages + values
    return advantages, returns


def _flatten_rollout(
    obs: DictArray,
    tensors: Mapping[str, torch.Tensor],
    advantages: torch.Tensor,
    returns: torch.Tensor,
    values: torch.Tensor,
) -> dict[str, Any]:
    batch = obs.reshape((-1,))
    return {
        "obs": batch,
        "logprobs": tensors["logprobs"].reshape(-1),
        "actions": tensors["actions"].reshape((-1,) + tuple(tensors["actions"].shape[2:])),
        "advantages": advantages.reshape(-1),
        "returns": returns.reshape(-1),
        "values": values.reshape(-1),
    }


def _loss_for_minibatch(
    agent: Agent,
    batch: Mapping[str, Any],
    mb_inds: np.ndarray,
    config: ExperimentConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    _, newlogprob, entropy, newvalue = agent.get_action_and_value(
        batch["obs"][mb_inds], batch["actions"][mb_inds]
    )
    logratio = newlogprob - batch["logprobs"][mb_inds]
    ratio = logratio.exp()
    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1) - logratio).mean()
        clipfrac = ((ratio - 1.0).abs() > config.clip_coef).to(dtype=torch.float32).mean()

    mb_advantages = batch["advantages"][mb_inds]
    if config.norm_adv:
        mb_advantages = (mb_advantages - mb_advantages.mean()) / (
            mb_advantages.std() + 1e-8
        )
    pg_loss1 = -mb_advantages * ratio
    pg_loss2 = -mb_advantages * torch.clamp(
        ratio, 1 - config.clip_coef, 1 + config.clip_coef
    )
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

    newvalue = newvalue.view(-1)
    if config.clip_vloss:
        v_loss_unclipped = (newvalue - batch["returns"][mb_inds]) ** 2
        v_clipped = batch["values"][mb_inds] + torch.clamp(
            newvalue - batch["values"][mb_inds], -config.clip_coef, config.clip_coef
        )
        v_loss_clipped = (v_clipped - batch["returns"][mb_inds]) ** 2
        v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
    else:
        v_loss = 0.5 * ((newvalue - batch["returns"][mb_inds]) ** 2).mean()

    entropy_loss = entropy.mean()
    loss = pg_loss - config.ent_coef * entropy_loss + v_loss * config.vf_coef
    metrics = {
        "old_approx_kl": old_approx_kl,
        "approx_kl": approx_kl,
        "clipfrac": clipfrac,
        "pg_loss": pg_loss,
        "v_loss": v_loss,
        "entropy_loss": entropy_loss,
        "newvalue": newvalue,
    }
    return loss, metrics




def _ppo_update(
    agent: Agent,
    optimizer: Any,
    batch: Mapping[str, Any],
    config: ExperimentConfig,
    diagnostics: Optional[StageDiagnostics] = None,
    stop_on_target_kl: bool = True,
    require_full_iteration: bool = False,
) -> dict[str, Any]:
    """Run PPO with a strict pre-step target-KL cutoff.

    approx_kl is obtained from the same minibatch forward pass used to build
    the loss. If it exceeds target_kl, that minibatch performs no gradient or
    optimizer work. updates therefore counts only actual optimizer steps.
    stop_on_target_kl=False is retained for focused helper tests: violating
    minibatches are still skipped, but iteration processing continues.
    """

    agent.train()
    b_inds = np.arange(config.batch_size)
    clipfracs: list[float] = []
    approx_kl = torch.tensor(0.0, device=batch["advantages"].device)
    old_approx_kl = torch.tensor(0.0, device=batch["advantages"].device)
    pg_loss = torch.tensor(0.0, device=batch["advantages"].device)
    v_loss = torch.tensor(0.0, device=batch["advantages"].device)
    entropy_loss = torch.tensor(0.0, device=batch["advantages"].device)
    updates = 0
    target_kl_exceeded = False
    target_kl_triggered = False
    max_approx_kl = float("-inf")
    stop_epoch: Optional[int] = None
    stop_minibatch: Optional[int] = None
    stop_start: Optional[int] = None
    stop_kl: Optional[float] = None

    for epoch in range(config.update_epochs):
        np.random.shuffle(b_inds)
        for start in range(0, config.batch_size, config.minibatch_size):
            end = start + config.minibatch_size
            mb_inds = b_inds[start:end]
            if diagnostics is not None:
                diagnostics.marker(
                    "ppo_update", "minibatch_begin", epoch=epoch, start=start, end=end
                )
            loss, metrics = _loss_for_minibatch(agent, batch, mb_inds, config)
            old_approx_kl = metrics["old_approx_kl"]
            approx_kl = metrics["approx_kl"]
            approx_kl_value = float(approx_kl.detach().item())
            max_approx_kl = max(max_approx_kl, approx_kl_value)
            clipfracs.append(float(metrics["clipfrac"].detach().item()))
            pg_loss = metrics["pg_loss"]
            v_loss = metrics["v_loss"]
            entropy_loss = metrics["entropy_loss"]

            target_kl_exceeded = (
                config.target_kl is not None
                and approx_kl_value > float(config.target_kl)
            )
            if target_kl_exceeded:
                target_kl_triggered = True
                if stop_epoch is None:
                    stop_epoch = int(epoch)
                    stop_minibatch = int(start // config.minibatch_size)
                    stop_start = int(start)
                    stop_kl = approx_kl_value
                if diagnostics is not None:
                    diagnostics.marker(
                        "ppo_update",
                        "minibatch_end",
                        epoch=epoch,
                        start=start,
                        updates=updates,
                        approx_kl=approx_kl_value,
                        target_kl_exceeded=True,
                        skipped_optimizer=True,
                    )
                if stop_on_target_kl:
                    break
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
            optimizer.step()
            updates += 1
            if diagnostics is not None:
                diagnostics.marker(
                    "ppo_update",
                    "minibatch_end",
                    epoch=epoch,
                    start=start,
                    updates=updates,
                    approx_kl=approx_kl_value,
                    target_kl_exceeded=False,
                    skipped_optimizer=False,
                )
        if stop_on_target_kl and target_kl_exceeded:
            break

    expected_updates = config.update_epochs * config.num_minibatches
    if require_full_iteration and updates != expected_updates:
        raise RuntimeError(
            "smoke PPO iteration stopped before all update epochs/minibatches: "
            f"updates={updates}, expected={expected_updates}, "
            f"target_kl_exceeded={target_kl_exceeded}"
        )
    if not clipfracs:
        raise RuntimeError("PPO update produced no minibatch metrics")
    if not math.isfinite(max_approx_kl):
        raise RuntimeError("PPO update produced no finite KL metric")
    return {
        "updates": updates,
        "expected_updates": expected_updates,
        "target_kl_exceeded": bool(target_kl_exceeded),
        "target_kl_triggered": bool(target_kl_triggered),
        "stop_epoch": stop_epoch,
        "stop_minibatch": stop_minibatch,
        "stop_start": stop_start,
        "stop_kl": stop_kl,
        "max_approx_kl": max_approx_kl,
        "old_approx_kl": old_approx_kl,
        "approx_kl": approx_kl,
        "pg_loss": pg_loss,
        "v_loss": v_loss,
        "entropy_loss": entropy_loss,
        "clipfrac": float(np.mean(clipfracs)),
    }


def mask_observation(
    observation: Mapping[str, torch.Tensor], done_mask: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Mask each final-observation leaf while preserving the Dict contract."""

    assert isinstance(observation, Mapping), (
        "final_observation must be a mapping, not a tensor"
    )
    assert tuple(observation.keys()) == OBS_KEYS, (
        f"final_observation keys drifted: {tuple(observation.keys())}"
    )
    assert done_mask.dtype == torch.bool, f"final observation mask must be bool, got {done_mask.dtype}"
    masked = {key: observation[key][done_mask] for key in OBS_KEYS}
    _assert_observation_contract(masked)
    return masked


def _collect_rollout(
    agent: Agent,
    envs: Any,
    next_obs: Mapping[str, torch.Tensor],
    next_done: torch.Tensor,
    obs: DictArray,
    tensors: dict[str, torch.Tensor],
    config: ExperimentConfig,
    clip_action: Callable[[torch.Tensor], torch.Tensor],
    logger: Any,
    global_step: int,
    diagnostics: Optional[StageDiagnostics] = None,
) -> tuple[Mapping[str, torch.Tensor], torch.Tensor, int, torch.Tensor]:
    final_values = torch.zeros(
        (config.num_steps, config.num_envs), device=next_done.device
    )
    agent.eval()
    for step in range(config.num_steps):
        global_step += config.num_envs
        if diagnostics:
            diagnostics.marker("rollout_collect", "buffer_write", step=step)
        obs[step] = next_obs
        tensors["dones"][step] = next_done

        if diagnostics:
            diagnostics.marker("rollout_collect", "inference", step=step)
        with torch.no_grad():
            action, logprob, _, value = agent.get_action_and_value(next_obs)
            tensors["values"][step] = value.reshape(-1)
        tensors["actions"][step] = action
        tensors["logprobs"][step] = logprob

        if diagnostics:
            diagnostics.marker("rollout_collect", "env_step", step=step)
        next_obs, reward, terminations, truncations, infos = envs.step(clip_action(action))
        next_done = torch.logical_or(terminations, truncations).to(dtype=torch.float32)
        tensors["rewards"][step] = reward.reshape(-1) * config.reward_scale

        if "final_info" in infos:
            final_info = infos["final_info"]
            done_mask = infos["_final_info"]
            for key, value in final_info["episode"].items():
                logger.add_scalar(
                    f"train/{key}", value[done_mask].to(dtype=torch.float32).mean(), global_step
                )
            with torch.no_grad():
                done_indices = torch.arange(config.num_envs, device=next_done.device)[done_mask]
                final_observation = mask_observation(
                    infos["final_observation"], done_mask
                )
                final_values[step, done_indices] = agent.get_value(
                    final_observation
                ).reshape(-1)
    return next_obs, next_done, global_step, final_values


def _evaluate(
    agent: Agent,
    eval_envs: Any,
    config: ExperimentConfig,
    logger: Any,
    global_step: int,
) -> None:
    print("Evaluating", flush=True)
    eval_obs, _ = eval_envs.reset()
    eval_metrics = defaultdict(list)
    num_episodes = 0
    for _ in range(config.num_eval_steps):
        with torch.no_grad():
            eval_obs, _, _, _, eval_infos = eval_envs.step(
                agent.get_action(eval_obs, deterministic=True)
            )
        if "final_info" in eval_infos:
            mask = eval_infos["_final_info"]
            num_episodes += int(mask.sum().item())
            for key, value in eval_infos["final_info"]["episode"].items():
                eval_metrics[key].append(value)
    print(
        f"Evaluated {config.num_eval_steps * config.num_eval_envs} steps "
        f"resulting in {num_episodes} episodes",
        flush=True,
    )
    for key, values in eval_metrics.items():
        mean = torch.stack(values).to(dtype=torch.float32).mean()
        logger.add_scalar(f"eval/{key}", mean, global_step)
        print(f"eval_{key}_mean={mean}", flush=True)


# ---------------------------------------------------------------------------
# Training and staged smoke
# ---------------------------------------------------------------------------
def run_smoke(config: ExperimentConfig) -> None:
    validate_experiment_config(config, formal=False)
    seed_everything(config.seed, config.torch_deterministic)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Experiment C smoke requires CUDA because the protocol uses physx_cuda "
            "and rendered RGB; use --validate for CPU-safe contract checks"
        )
    device = torch.device("cuda")
    diagnostics = StageDiagnostics(device)
    train_envs = None
    eval_envs = None
    try:
        with diagnostics.stage("environment_render_init"):
            train_envs, eval_envs = make_envs(config, config.run_dir)
            next_obs, _ = train_envs.reset(seed=config.seed)
            eval_obs, _ = eval_envs.reset(seed=config.seed)
            assert next_obs["rgb"].dtype == torch.uint8
            assert next_obs["state"].dtype == torch.float32
            assert eval_obs["rgb"].dtype == torch.uint8
            diagnostics.emit(
                {
                    "diagnostic": "env_dtype",
                    "train_rgb_dtype": str(next_obs["rgb"].dtype),
                    "train_state_dtype": str(next_obs["state"].dtype),
                    "train_rgb_shape": list(next_obs["rgb"].shape),
                    "train_state_shape": list(next_obs["state"].shape),
                    "eval_rgb_dtype": str(eval_obs["rgb"].dtype),
                    "eval_state_dtype": str(eval_obs["state"].dtype),
                }
            )

        with diagnostics.stage("rollout_buffer_allocate"):
            obs, tensors = _buffer_and_ppo_tensors(config, train_envs, device)
            agent = Agent(train_envs, next_obs).to(device)
            optimizer = optim.Adam(agent.parameters(), lr=config.learning_rate, eps=config.adam_eps)
            diagnostics.emit(
                {
                    "diagnostic": "buffer",
                    "rgb_dtype": str(obs["rgb"].dtype),
                    "state_dtype": str(obs["state"].dtype),
                    **obs.diagnostics(),
                }
            )

        next_done = torch.zeros(config.num_envs, device=device)
        clip_action = _clip_action_fn(train_envs, device)
        logger = NullLogger()
        with diagnostics.stage("rollout_collect"):
            next_obs, next_done, global_step, final_values = _collect_rollout(
                agent,
                train_envs,
                next_obs,
                next_done,
                obs,
                tensors,
                config,
                clip_action,
                logger,
                0,
                diagnostics,
            )
        advantages, returns = _compute_gae(
            agent, next_obs, next_done, obs, tensors, final_values, config
        )
        batch = _flatten_rollout(obs, tensors, advantages, returns, tensors["values"])
        assert batch["obs"]["rgb"].dtype == torch.uint8
        assert batch["obs"]["state"].dtype == torch.float32
        b_inds = np.arange(config.batch_size)
        np.random.shuffle(b_inds)
        mb_inds = b_inds[: config.minibatch_size]
        with diagnostics.stage("ppo_minibatch_forward"):
            agent.eval()
            with torch.no_grad():
                _, forward_metrics = _loss_for_minibatch(agent, batch, mb_inds, config)
            diagnostics.emit(
                {
                    "diagnostic": "forward",
                    "minibatch_size": int(len(mb_inds)),
                    "approx_kl": float(forward_metrics["approx_kl"].item()),
                }
            )
        with diagnostics.stage("ppo_backward_optimizer"):
            agent.train()
            loss, update_metrics = _loss_for_minibatch(agent, batch, mb_inds, config)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
            optimizer.step()
            diagnostics.emit(
                {
                    "diagnostic": "optimizer",
                    "loss": float(loss.detach().item()),
                    "approx_kl": float(update_metrics["approx_kl"].item()),
                    "global_step": global_step,
                }
            )
        diagnostics.emit(
            {
                "diagnostic": "smoke_complete",
                "capacity": config.num_envs,
                "num_minibatches": config.num_minibatches,
                "minibatch_size": config.minibatch_size,
                "one_update": True,
            }
        )
    finally:
        if train_envs is not None:
            train_envs.close()
        if eval_envs is not None:
            eval_envs.close()


def _optimizer_to_device(optimizer: Any, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def run_training(config: ExperimentConfig) -> None:
    """Run fresh formal training or an explicit, validated boundary resume."""

    run_dir = create_formal_run(config)
    seed_everything(config.seed, config.torch_deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() and config.cuda else "cpu")
    train_envs = None
    eval_envs = None
    logger: Optional[Logger] = None
    try:
        train_envs, eval_envs = make_envs(config, run_dir)
        writer = SummaryWriter(str(run_dir))
        if not config.resume:
            writer.add_text(
                "hyperparameters",
                "|param|value|\\n|-|-|\\n"
                + "\\n".join(f"|{key}|{value}|" for key, value in _config_json(config).items()),
            )
        logger = Logger(writer)
        next_obs, _ = train_envs.reset(seed=config.seed)
        eval_obs, _ = eval_envs.reset(seed=config.seed)
        _assert_observation_contract(next_obs)
        # The first real train reset is the authoritative runtime probe.  It
        # is recorded after reset and before any rollout allocation.
        record_runtime_observation(run_dir, next_obs)
        _assert_observation_contract(eval_obs)
        del eval_obs
        obs, tensors = _buffer_and_ppo_tensors(config, train_envs, device)
        agent = Agent(train_envs, next_obs).to(device)
        optimizer = optim.Adam(agent.parameters(), lr=config.learning_rate, eps=config.adam_eps)

        start_iteration = 0
        global_step = 0
        if config.resume:
            assert config.checkpoint is not None
            state, state_path = load_training_state(
                Path(config.checkpoint), config, device
            )
            result = agent.load_state_dict(state["_model_state"], strict=True)
            assert not result.missing_keys and not result.unexpected_keys
            optimizer.load_state_dict(state["optimizer"])
            _optimizer_to_device(optimizer, device)
            start_iteration = int(state["iteration"])
            global_step = int(state["global_step"])
            # Environment reset is deterministic from the formal seed; restore
            # all algorithm RNG streams after construction/reset so the next
            # full iteration continues from the sidecar boundary.
            _restore_rng_state(state["rng"])
            append_resume_history(run_dir, Path(config.checkpoint), state_path, state)
            print(
                f"resumed from {config.checkpoint} via {state_path}; "
                f"iteration={start_iteration} global_step={global_step}",
                flush=True,
            )

        validate_kl_diagnostics(run_dir, config, start_iteration, global_step)

        next_done = torch.zeros(config.num_envs, device=device)
        start_time = time.time()
        print("####", flush=True)
        print(
            f"num_iterations={config.num_iterations} num_envs={config.num_envs} "
            f"num_eval_envs={config.num_eval_envs}",
            flush=True,
        )
        print(
            f"minibatch_size={config.minibatch_size} batch_size={config.batch_size} "
            f"update_epochs={config.update_epochs}",
            flush=True,
        )
        print("####", flush=True)
        clip_action = _clip_action_fn(train_envs, device)

        for iteration in range(start_iteration + 1, config.num_iterations + 1):
            print(f"Epoch: {iteration}, global_step={global_step}", flush=True)
            final_values = torch.zeros((config.num_steps, config.num_envs), device=device)
            agent.eval()
            if iteration % config.eval_freq == 1:
                _evaluate(agent, eval_envs, config, logger, global_step)

            if config.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / config.num_iterations
                optimizer.param_groups[0]["lr"] = frac * config.learning_rate

            rollout_time_start = time.perf_counter()
            next_obs, next_done, global_step, final_values = _collect_rollout(
                agent,
                train_envs,
                next_obs,
                next_done,
                obs,
                tensors,
                config,
                clip_action,
                logger,
                global_step,
            )
            rollout_time = time.perf_counter() - rollout_time_start
            advantages, returns = _compute_gae(
                agent, next_obs, next_done, obs, tensors, final_values, config
            )
            batch = _flatten_rollout(obs, tensors, advantages, returns, tensors["values"])
            # batch["obs"] is a DictArray, not a Mapping; validate its leaves.
            _assert_observation_contract({key: batch["obs"][key] for key in OBS_KEYS})

            update_time_start = time.perf_counter()
            update_metrics = _ppo_update(
                agent,
                optimizer,
                batch,
                config,
                stop_on_target_kl=True,
                require_full_iteration=False,
            )
            update_time = time.perf_counter() - update_time_start
            approx_kl = update_metrics["approx_kl"]
            old_approx_kl = update_metrics["old_approx_kl"]
            pg_loss = update_metrics["pg_loss"]
            v_loss = update_metrics["v_loss"]
            entropy_loss = update_metrics["entropy_loss"]

            y_pred = batch["values"].detach().cpu().numpy()
            y_true = batch["returns"].detach().cpu().numpy()
            var_y = np.var(y_true)
            explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
            logger.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            logger.add_scalar("losses/value_loss", v_loss.item(), global_step)
            logger.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
            logger.add_scalar("losses/entropy", entropy_loss.item(), global_step)
            logger.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
            logger.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
            logger.add_scalar("losses/clipfrac", update_metrics["clipfrac"], global_step)
            logger.add_scalar("losses/explained_variance", explained_var, global_step)
            elapsed = max(time.time() - start_time, 1e-9)
            sps = int(global_step / elapsed)
            print("SPS:", sps, flush=True)
            logger.add_scalar("charts/SPS", sps, global_step)
            logger.add_scalar("time/step", global_step, global_step)
            logger.add_scalar("time/update_time", update_time, global_step)
            logger.add_scalar("time/rollout_time", rollout_time, global_step)
            logger.add_scalar(
                "time/rollout_fps", config.num_envs * config.num_steps / max(rollout_time, 1e-9), global_step
            )
            writer.flush()

            # Every published latest pair is a complete PPO iteration.  The
            # sidecar contains the optimizer, RNG, hashes, and exact boundary.
            if config.save_model:
                latest_model = run_dir / LATEST_CHECKPOINT_FILENAME
                save_checkpoint_bundle(
                    agent, optimizer, config, iteration, global_step,
                    latest_model, _training_state_path(run_dir),
                )
                if iteration % config.eval_freq == 1:
                    periodic_model = run_dir / f"ckpt_{iteration}.pt"
                    save_checkpoint_bundle(
                        agent, optimizer, config, iteration, global_step,
                        periodic_model, _paired_state_path(periodic_model),
                    )
                    print(f"model saved to {periodic_model}", flush=True)

            append_kl_diagnostic(
                run_dir,
                build_kl_diagnostic(config, iteration, global_step, update_metrics),
            )

        if config.save_model:
            final_model = run_dir / FINAL_CHECKPOINT_FILENAME
            save_checkpoint_bundle(
                agent, optimizer, config, config.num_iterations,
                config.actual_timesteps, final_model, _paired_state_path(final_model),
            )
            print(f"model saved to {final_model}", flush=True)
        validate_kl_diagnostics(run_dir, config, config.num_iterations, config.actual_timesteps)
    finally:
        if train_envs is not None:
            train_envs.close()
        if eval_envs is not None:
            eval_envs.close()
        if logger is not None:
            logger.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Experiment C-KLFix PPO: frozen base_camera uint8 RGB-D + 28-D state"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="run one isolated rollout/update with diagnostics")
    modes.add_argument("--train", action="store_true", help="run one formal frozen-config training process")
    modes.add_argument(
        "--validate", "--dry-run", dest="validate", action="store_true",
        help="validate protocol/config and source without constructing a GPU environment",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--env-id", "--env_id", dest="env_id", default="PickCube-v1")
    parser.add_argument("--obs-mode", "--obs_mode", dest="obs_mode", default="rgb+depth")
    parser.add_argument("--render-mode", "--render_mode", dest="render_mode", default="all")
    parser.add_argument("--sim-backend", "--sim_backend", dest="sim_backend", default="physx_cuda")
    parser.add_argument("--reward-mode", "--reward_mode", dest="reward_mode", default="normalized_dense")
    parser.add_argument("--control-mode", "--control_mode", dest="control_mode", default="pd_joint_delta_pos")
    parser.add_argument("--total-timesteps", "--total_timesteps", dest="total_timesteps", type=int, default=None,
                        help="requested timesteps; defaults to the frozen capacity mapping")
    parser.add_argument("--learning-rate", "--learning_rate", dest="learning_rate", type=float, default=3e-4)
    parser.add_argument("--adam-eps", dest="adam_eps", type=float, default=1e-5)
    parser.add_argument("--num-envs", "--num_envs", dest="num_envs", type=int, choices=tuple(CAPACITY_MAP), default=1024)
    parser.add_argument("--num-minibatches", "--num_minibatches", dest="num_minibatches", type=int, default=None)
    parser.add_argument("--minibatch-size", dest="minibatch_size", type=int, default=1600)
    parser.add_argument("--num-steps", "--num_steps", dest="num_steps", type=int, default=50)
    parser.add_argument("--num-eval-envs", "--num_eval_envs", dest="num_eval_envs", type=int, default=8)
    parser.add_argument("--num-eval-steps", "--num_eval_steps", dest="num_eval_steps", type=int, default=50)
    parser.add_argument("--update-epochs", "--update_epochs", dest="update_epochs", type=int, default=8)
    parser.add_argument("--eval-freq", "--eval_freq", dest="eval_freq", type=int, default=25)
    parser.add_argument("--partial-reset", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-partial-reset", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--reconfiguration-freq", type=int, default=None)
    parser.add_argument("--eval-reconfiguration-freq", type=int, default=1)
    parser.add_argument("--anneal-lr", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--gae-lambda", "--gae_lambda", dest="gae_lambda", type=float, default=0.9)
    parser.add_argument("--finite-horizon-gae", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--norm-adv", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--clip-vloss", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=0.1)
    parser.add_argument("--reward-scale", type=float, default=1.0)
    parser.add_argument("--torch-deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cuda", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--capture-video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--track", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--checkpoint", default=None, help="model checkpoint used only with explicit --resume")
    parser.add_argument("--resume", action="store_true", help="resume from --checkpoint and its validated atomic sidecar")
    parser.add_argument("--run-dir", default=None, help="formal target directory (fresh) or existing resume run")
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> tuple[argparse.Namespace, str]:
    parser = build_parser()
    namespace = parser.parse_args(argv)
    if namespace.smoke:
        mode = "smoke"
    elif namespace.train:
        mode = "train"
    elif namespace.validate:
        mode = "validate"
    else:
        parser.error("select exactly one mode: --validate, --smoke, or --train")
    return namespace, mode


def main(argv: Optional[Sequence[str]] = None) -> int:
    namespace, mode = parse_args(argv)
    config = _namespace_to_config(namespace, mode)
    if mode == "train":
        preflight_formal_run(config)
        run_training(config)
    elif mode == "smoke":
        run_smoke(config)
    else:
        validate_experiment_config(config, formal=False)
        print(json.dumps({
            "status": "valid",
            "mode": "validate",
            "contract": validate_protocol_contract(),
            "config": _config_json(config),
            "source": SOURCE_RECORD,
        }, indent=2, sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())






















