"""Strictly evaluate one Experiment C-KLFix RGB-D checkpoint.

The evaluator owns the C result contract instead of delegating to the training
entrypoint.  It imports the frozen ManiSkill checkout, adapts only the
``base_camera`` RGB/depth sensor and the non-privileged 28-D state, loads a
plain Agent state dict, and writes a result only after exactly twenty complete
episodes have been observed through ``final_info``.

The visual contract is deliberately explicit:

* ``rgb``: ``(N, 128, 128, 3)`` ``torch.uint8`` NHWC;
* ``depth``: ``(N, 128, 128, 1)`` ``torch.int16``;
* ``state``: ``qpos9 + qvel9 + tcp_pose7 + goal_pos3`` ``torch.float32``.

Depth is kept in its sensor/storage dtype.  Any policy-side conversion or
normalization belongs inside the C Agent encoder, just as RGB conversion is a
model concern rather than an evaluator/storage concern.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import importlib.util
import inspect
import json
import math
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANISKILL_ROOT = PROJECT_ROOT / "source_code" / "ManiSkill-main"
DEFAULT_TRAINING_SCRIPT = PROJECT_ROOT / "scripts" / "ppo_experiment_c_klfix.py"
DEFAULT_EVALUATION_DIR = PROJECT_ROOT / "results" / "experiment_c_klfix" / "evaluations"
DEFAULT_OUTPUT = DEFAULT_EVALUATION_DIR / "seed0.json"

# These values are intentionally constants rather than CLI options.  A result
# must not be recorded under a different task, sensor, reward, or evaluation
# configuration by accident.
EXPERIMENT = "C-KLFix"
CONTRACT_VERSION = "experiment-c-klfix-pickcube-rgbd-state-v1"
ENV_ID = "PickCube-v1"
OBS_MODE = "rgb+depth"
NUM_EVAL_ENVS = 1
EVALUATION_SEED = 0
EVAL_PARTIAL_RESET = False
RECONFIGURATION_FREQ = 1
REWARD_MODE = "normalized_dense"
CONTROL_MODE = "pd_joint_delta_pos"
RENDER_MODE = "all"
SIM_BACKEND = "physx_cuda"
CAPTURE_VIDEO = False
BASE_CAMERA_NAME = "base_camera"
RGB_SHAPE = (128, 128, 3)
RGB_DTYPE = "uint8"
DEPTH_SHAPE = (128, 128, 1)
DEPTH_DTYPE = "int16"
STATE_FIELDS = (("qpos", 9), ("qvel", 9), ("tcp_pose", 7), ("goal_pos", 3))
STATE_DIM = sum(size for _, size in STATE_FIELDS)
TARGET_EPISODES = 20
DEFAULT_MAX_ENVIRONMENT_STEPS = 20_000
FORMAL_TRAINING_SEEDS = (0, 1, 2)
REQUIRED_METRICS = ("success_once", "success_at_end", "return", "reward")
OPTIONAL_METRICS = ("episode_len",)


class EvaluationError(RuntimeError):
    """A contract or validity failure that must not produce formal output."""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse paths and the training-seed identity only.

    The training seed is required so that a result cannot be silently written
    to the wrong ``seedN.json`` file.  Environment, sensor, reset, reward, and
    action settings are frozen above.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one Experiment C-KLFix RGB-D checkpoint on exactly 20 "
            "completed PickCube-v1 episodes."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the final C checkpoint (a plain Agent state_dict).",
    )
    parser.add_argument(
        "--training-seed",
        type=int,
        required=True,
        choices=FORMAL_TRAINING_SEEDS,
        help="Training seed represented by this checkpoint/result (0, 1, or 2).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON (default seedN.json) or CSV output path; replaced atomically.",
    )
    parser.add_argument(
        "--training-script",
        type=Path,
        default=DEFAULT_TRAINING_SCRIPT,
        help="Experiment C-KLFix script exporting Agent and optionally its wrapper.",
    )
    parser.add_argument(
        "--mani-skill-root",
        type=Path,
        default=DEFAULT_MANISKILL_ROOT,
        help="Frozen ManiSkill source checkout.",
    )
    parser.add_argument(
        "--max-environment-steps",
        type=int,
        default=DEFAULT_MAX_ENVIRONMENT_STEPS,
        help=(
            "Hard failure guard only; reaching 20 episodes is the sole success "
            "criterion (default: %(default)s)."
        ),
    )
    return parser.parse_args(argv)


def default_output_path(training_seed: int) -> Path:
    """Return the dedicated default JSON path for one formal training seed."""

    if int(training_seed) not in FORMAL_TRAINING_SEEDS:
        raise EvaluationError(
            f"training_seed must be one of {FORMAL_TRAINING_SEEDS}, got {training_seed!r}."
        )
    return DEFAULT_EVALUATION_DIR / f"seed{int(training_seed)}.json"


def _resolved_inside(path: Path, root: Path) -> bool:
    """Return whether *path* is in *root* (including root itself)."""

    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def import_frozen_maniskill(source_root: Path):
    """Import ManiSkill from the requested frozen checkout and verify its path."""

    source_root = source_root.expanduser().resolve()
    package_dir = source_root / "mani_skill"
    package_init = package_dir / "__init__.py"
    if not package_init.is_file():
        raise EvaluationError(
            f"Frozen ManiSkill package not found at {package_init}. "
            "Pass --mani-skill-root pointing to source_code/ManiSkill-main."
        )

    loaded = sys.modules.get("mani_skill")
    if loaded is not None:
        loaded_file = getattr(loaded, "__file__", None)
        if loaded_file is None or not _resolved_inside(Path(loaded_file).resolve(), source_root):
            raise EvaluationError(
                "mani_skill is already imported from a different location: "
                f"{loaded_file!s}; refusing to evaluate against a non-frozen package."
            )

    source_root_string = str(source_root)
    sys.path[:] = [entry for entry in sys.path if entry != source_root_string]
    sys.path.insert(0, source_root_string)
    package = importlib.import_module("mani_skill")
    package_file = getattr(package, "__file__", None)
    if package_file is None:
        raise EvaluationError("Imported mani_skill has no __file__; cannot verify snapshot.")
    resolved_package_file = Path(package_file).resolve()
    if not _resolved_inside(resolved_package_file, source_root):
        raise EvaluationError(
            "Resolved ManiSkill package is outside the frozen checkout: "
            f"{resolved_package_file} (expected under {source_root})."
        )

    # Register PickCube-v1 only after the path check.
    importlib.import_module("mani_skill.envs")
    return package, resolved_package_file


def import_training_module(training_script: Path):
    """Load the C training module without invoking its CLI entrypoint."""

    training_script = training_script.expanduser().resolve()
    if not training_script.is_file():
        raise EvaluationError(f"Experiment C-KLFix training script not found: {training_script}")

    module_name = "_experiment_c_training_for_evaluation"
    spec = importlib.util.spec_from_file_location(module_name, training_script)
    if spec is None or spec.loader is None:
        raise EvaluationError(f"Cannot import Experiment C-KLFix training script: {training_script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # pragma: no cover - dependency errors vary by host
        raise EvaluationError(
            f"Importing Experiment C-KLFix training script failed: {training_script}: {exc}"
        ) from exc
    if not hasattr(module, "Agent"):
        raise EvaluationError(f"Experiment C-KLFix training script must export Agent: {training_script}")
    return module


def _batch_component(value: Any, name: str, expected_dim: int):
    """Convert one state component to a strict one-environment tensor."""

    import torch

    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    if value.ndim == 1:
        value = value.unsqueeze(0)
    if value.ndim != 2 or tuple(value.shape) != (NUM_EVAL_ENVS, expected_dim):
        raise EvaluationError(
            f"Experiment C-KLFix state component {name} has shape {tuple(value.shape)}, "
            f"expected {(NUM_EVAL_ENVS, expected_dim)}."
        )
    if value.dtype != torch.float32:
        raise EvaluationError(
            f"Experiment C-KLFix state component {name} has dtype {value.dtype}, expected torch.float32."
        )
    return value


def _check_rgb(rgb: Any):
    import torch

    if not isinstance(rgb, torch.Tensor):
        rgb = torch.as_tensor(rgb)
    if rgb.ndim == 3:
        rgb = rgb.unsqueeze(0)
    expected = (NUM_EVAL_ENVS, *RGB_SHAPE)
    if tuple(rgb.shape) != expected:
        raise EvaluationError(f"base_camera RGB shape is {tuple(rgb.shape)}, expected {expected}.")
    if rgb.dtype != torch.uint8:
        raise EvaluationError(
            f"base_camera RGB dtype is {rgb.dtype}, expected torch.uint8; "
            "RGB conversion belongs inside the C Agent encoder."
        )
    return rgb


def _check_depth(depth: Any):
    import torch

    if not isinstance(depth, torch.Tensor):
        depth = torch.as_tensor(depth)
    if depth.ndim == 3:
        depth = depth.unsqueeze(-1)
    expected = (NUM_EVAL_ENVS, *DEPTH_SHAPE)
    if tuple(depth.shape) != expected:
        raise EvaluationError(
            f"base_camera depth shape is {tuple(depth.shape)}, expected {expected}."
        )
    if depth.dtype != torch.int16:
        raise EvaluationError(
            f"base_camera depth dtype is {depth.dtype}, expected torch.int16; "
            "depth conversion/normalization belongs inside the C Agent encoder."
        )
    return depth


def _extract_state(raw_observation: Mapping[str, Any]):
    import torch

    agent_data = raw_observation.get("agent")
    extra_data = raw_observation.get("extra")
    if not isinstance(agent_data, Mapping) or not isinstance(extra_data, Mapping):
        state = raw_observation.get("state")
        if state is None:
            raise EvaluationError("Raw observation has no agent/extra state or state field.")
        state = state if isinstance(state, torch.Tensor) else torch.as_tensor(state)
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if tuple(state.shape) == (NUM_EVAL_ENVS, STATE_DIM):
            if state.dtype != torch.float32:
                raise EvaluationError(
                    f"Experiment C-KLFix state dtype is {state.dtype}, expected torch.float32."
                )
            return state
        if tuple(state.shape) == (NUM_EVAL_ENVS, 42):
            # July's flattened state places is_grasped at index 18 and the
            # four retained fields at the exact slices below.
            return torch.cat(
                (state[:, 0:9], state[:, 9:18], state[:, 19:26], state[:, 26:29]),
                dim=-1,
            ).to(dtype=torch.float32)
        raise EvaluationError(
            f"Experiment C-KLFix state shape is {tuple(state.shape)}, expected "
            f"{(NUM_EVAL_ENVS, STATE_DIM)} or {(NUM_EVAL_ENVS, 42)}."
        )

    try:
        components = (
            _batch_component(agent_data["qpos"], "qpos", 9),
            _batch_component(agent_data["qvel"], "qvel", 9),
            _batch_component(extra_data["tcp_pose"], "tcp_pose", 7),
            _batch_component(extra_data["goal_pos"], "goal_pos", 3),
        )
    except KeyError as exc:
        raise EvaluationError(
            f"Raw observation is missing required state component {exc.args[0]!r}."
        ) from exc
    return torch.cat(components, dim=-1)


def _make_local_observation_wrapper(env):
    """Build the exact RGB-D/state adapter lazily after dependencies are loaded."""

    import gymnasium as gym

    class ExactRGBDStateObservationWrapper(gym.ObservationWrapper):
        """Select only base_camera RGB/depth plus the 28-D non-privileged state."""

        def __init__(self, wrapped_env):
            self._base_env = wrapped_env.unwrapped
            super().__init__(wrapped_env)
            transformed_init_obs = self.observation(self._base_env._init_raw_obs)
            # Keep ManiSkill's cached single/batched spaces synchronized.
            self._base_env.update_obs_space(transformed_init_obs)
            self.single_observation_space = self._base_env.single_observation_space
            self.observation_space = self._base_env.observation_space

        @property
        def base_env(self):
            return self._base_env

        def observation(self, raw_observation):
            if not isinstance(raw_observation, Mapping):
                raise EvaluationError(
                    "Expected raw rgbd observation to be a mapping, got "
                    f"{type(raw_observation).__name__}."
                )
            sensor_data = raw_observation.get("sensor_data")
            if not isinstance(sensor_data, Mapping) or BASE_CAMERA_NAME not in sensor_data:
                raise EvaluationError(
                    "Raw observation must contain sensor_data['base_camera'] for C RGB-D."
                )
            camera_data = sensor_data[BASE_CAMERA_NAME]
            if not isinstance(camera_data, Mapping):
                raise EvaluationError("base_camera sensor data must be a mapping.")
            if "rgb" not in camera_data or "depth" not in camera_data:
                raise EvaluationError("base_camera must contain both rgb and depth fields.")
            rgb = _check_rgb(camera_data["rgb"])
            depth = _check_depth(camera_data["depth"])
            state = _extract_state(raw_observation)
            return {"rgb": rgb, "depth": depth, "state": state}

    return ExactRGBDStateObservationWrapper(env)


def apply_observation_wrapper(env, training_module):
    """Use an explicit C wrapper hook when exported, otherwise use the local one."""

    factory = getattr(training_module, "make_experiment_c_observation_wrapper", None)
    if factory is not None:
        if not callable(factory):
            raise EvaluationError(
                "make_experiment_c_observation_wrapper is present but not callable."
            )
        try:
            return factory(env)
        except Exception as exc:
            raise EvaluationError(f"Experiment C-KLFix observation wrapper factory failed: {exc}") from exc

    for name in (
        "ExperimentCObservationWrapper",
        "RGBDStateObservationWrapper",
        "ExactRGBDStateObservationWrapper",
    ):
        wrapper_class = getattr(training_module, name, None)
        if wrapper_class is None:
            continue
        if not callable(wrapper_class):
            raise EvaluationError(f"{name} is present but not callable.")
        try:
            return wrapper_class(env)
        except Exception as exc:
            raise EvaluationError(f"{name} failed to wrap the C evaluation environment: {exc}") from exc
    return _make_local_observation_wrapper(env)


def _tree_to_device(value: Any, device):
    """Move tensor observations without changing RGB/depth dtypes."""

    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _tree_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_tree_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_tree_to_device(item, device) for item in value]
    return value


def validate_observation_contract(observation: Any) -> None:
    """Fail if a C Agent receives anything other than exact RGB-D/state input."""

    import torch

    if not isinstance(observation, Mapping) or tuple(observation.keys()) != (
        "rgb",
        "depth",
        "state",
    ):
        keys = list(observation) if isinstance(observation, Mapping) else type(observation).__name__
        raise EvaluationError(
            f"Experiment C-KLFix observation keys are {keys!r}, expected ['rgb', 'depth', 'state']."
        )
    rgb = observation["rgb"]
    depth = observation["depth"]
    state = observation["state"]
    if not isinstance(rgb, torch.Tensor) or not isinstance(depth, torch.Tensor) or not isinstance(state, torch.Tensor):
        raise EvaluationError("Experiment C-KLFix observation leaves must be torch tensors.")
    if tuple(rgb.shape) != (NUM_EVAL_ENVS, *RGB_SHAPE) or rgb.dtype != torch.uint8:
        raise EvaluationError(
            f"Experiment C-KLFix RGB contract is shape {(NUM_EVAL_ENVS, *RGB_SHAPE)} uint8; "
            f"got shape {tuple(rgb.shape)} dtype {rgb.dtype}."
        )
    if tuple(depth.shape) != (NUM_EVAL_ENVS, *DEPTH_SHAPE) or depth.dtype != torch.int16:
        raise EvaluationError(
            f"Experiment C-KLFix depth contract is shape {(NUM_EVAL_ENVS, *DEPTH_SHAPE)} int16; "
            f"got shape {tuple(depth.shape)} dtype {depth.dtype}."
        )
    if tuple(state.shape) != (NUM_EVAL_ENVS, STATE_DIM) or state.dtype != torch.float32:
        raise EvaluationError(
            f"Experiment C-KLFix state contract is shape {(NUM_EVAL_ENVS, STATE_DIM)} float32; "
            f"got shape {tuple(state.shape)} dtype {state.dtype}."
        )


def _make_agent(agent_class, env, sample_obs):
    """Instantiate Agent while supporting the B positional/keyword variants."""

    try:
        signature = inspect.signature(agent_class)
    except (TypeError, ValueError):
        signature = None

    if signature is not None:
        parameters = signature.parameters
        if "sample_obs" in parameters:
            try:
                return agent_class(env, sample_obs=sample_obs)
            except Exception as exc:
                raise EvaluationError(f"Agent(env, sample_obs=...) construction failed: {exc}") from exc
        positional = [
            parameter
            for parameter in parameters.values()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(positional) >= 2:
            try:
                return agent_class(env, sample_obs)
            except Exception as exc:
                raise EvaluationError(f"Agent(env, sample_obs) construction failed: {exc}") from exc
        try:
            return agent_class(env)
        except Exception as exc:
            raise EvaluationError(f"Agent(env) construction failed: {exc}") from exc

    try:
        return agent_class(env, sample_obs=sample_obs)
    except Exception as exc:
        raise EvaluationError(f"Could not construct Experiment C-KLFix Agent: {exc}") from exc


def load_checkpoint(path: Path, device):
    """Load a plain C Agent state_dict or explicit state_dict container."""

    import torch

    path = path.expanduser().resolve()
    if not path.is_file():
        raise EvaluationError(f"Checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch versions before weights_only.
        payload = torch.load(path, map_location=device)
    if not isinstance(payload, Mapping):
        raise EvaluationError(
            f"Checkpoint must contain an Agent state_dict mapping, got {type(payload).__name__}."
        )
    if all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in payload.items()):
        return payload
    for container_key in ("state_dict", "model_state_dict"):
        candidate = payload.get(container_key)
        if isinstance(candidate, Mapping) and all(
            isinstance(key, str) and isinstance(value, torch.Tensor)
            for key, value in candidate.items()
        ):
            return candidate
    raise EvaluationError(
        "Checkpoint is not a plain Experiment C-KLFix Agent state_dict "
        "(or an explicit state_dict/model_state_dict container)."
    )


def _as_one_env_mask(mask: Any) -> bool:
    """Convert ``_final_info`` to one bool and reject non-single-env masks."""

    import torch

    tensor = mask if isinstance(mask, torch.Tensor) else torch.as_tensor(mask)
    flat = tensor.reshape(-1)
    if flat.numel() != NUM_EVAL_ENVS:
        raise EvaluationError(
            f"_final_info has {flat.numel()} entries; evaluator requires exactly one environment."
        )
    return bool(flat.item())


def _single_metric_sample(value: Any):
    """Return one detached tensor scalar for a one-environment final event."""

    import torch

    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    flat = tensor.reshape(-1)
    if flat.numel() != NUM_EVAL_ENVS:
        raise EvaluationError(
            "Each final_info episode metric must have exactly one environment value; "
            f"got shape {tuple(tensor.shape)}."
        )
    return flat[0].detach()


def juli_mean(samples: Sequence[Any]) -> float:
    """Use the July evaluator's torch-stack/float/mean algorithm."""

    import torch

    if not samples:
        raise EvaluationError("Cannot compute a mean for an empty metric sample list.")
    try:
        mean = torch.stack(
            [sample if isinstance(sample, torch.Tensor) else torch.as_tensor(sample) for sample in samples]
        ).float().mean()
        return float(mean.detach().cpu().item())
    except Exception as exc:
        raise EvaluationError(f"Could not compute C metric mean: {exc}") from exc


def _scalar_float(value: Any) -> float:
    import torch

    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.numel() != 1:
        raise EvaluationError(f"Expected scalar metric sample, got shape {tuple(tensor.shape)}.")
    result = float(tensor.detach().cpu().reshape(-1)[0].item())
    if not math.isfinite(result):
        raise EvaluationError(f"Metric sample is not finite: {result!r}")
    return result


def collect_final_metric(
    infos: Mapping[str, Any],
    metric_samples: dict[str, list[Any]],
    optional_metric_enabled: dict[str, bool],
) -> int:
    """Collect one masked final event using the frozen vector-env key layout."""

    has_final_info = "final_info" in infos
    has_mask = "_final_info" in infos
    if has_final_info != has_mask:
        raise EvaluationError("final_info and _final_info must appear together.")
    if not has_final_info:
        return 0

    if not _as_one_env_mask(infos["_final_info"]):
        return 0
    final_info = infos["final_info"]
    if not isinstance(final_info, Mapping) or "episode" not in final_info:
        raise EvaluationError("A final event has no final_info['episode'] metrics.")
    episode = final_info["episode"]
    if not isinstance(episode, Mapping):
        raise EvaluationError("final_info['episode'] must be a mapping.")

    missing = [key for key in REQUIRED_METRICS if key not in episode]
    if missing:
        raise EvaluationError(
            "final_info['episode'] is missing required metric(s): " + ", ".join(missing)
        )

    for key in OPTIONAL_METRICS:
        present = key in episode
        if present:
            optional_metric_enabled[key] = True
        elif optional_metric_enabled.get(key, False):
            raise EvaluationError(
                f"final_info['episode'] metric {key!r} disappeared after being present."
            )

    for key in REQUIRED_METRICS:
        metric_samples[key].append(_single_metric_sample(episode[key]))
    if optional_metric_enabled.get("episode_len", False):
        metric_samples["episode_len"].append(_single_metric_sample(episode["episode_len"]))
    return 1


def _validate_metrics(metric_samples: Mapping[str, Sequence[Any]]) -> None:
    for key in REQUIRED_METRICS:
        count = len(metric_samples.get(key, ()))
        if count != TARGET_EPISODES:
            raise EvaluationError(
                f"Metric {key!r} has {count} samples; expected exactly {TARGET_EPISODES}."
            )
    if "episode_len" in metric_samples and len(metric_samples["episode_len"]) not in (
        0,
        TARGET_EPISODES,
    ):
        raise EvaluationError(
            f"Metric 'episode_len' has {len(metric_samples['episode_len'])} samples; "
            f"expected {TARGET_EPISODES}."
        )


def _metric_result(metric_samples: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    """Build JSON-safe samples and C evaluator means."""

    result: dict[str, Any] = {}
    for key in REQUIRED_METRICS:
        samples = [_scalar_float(sample) for sample in metric_samples[key]]
        result[key] = {"samples": samples, "mean": juli_mean(metric_samples[key])}
    if metric_samples.get("episode_len"):
        samples = [_scalar_float(sample) for sample in metric_samples["episode_len"]]
        result["episode_len"] = {
            "samples": samples,
            "mean": juli_mean(metric_samples["episode_len"]),
        }
    return result


def _build_result(
    training_seed: int,
    checkpoint: Path,
    training_script: Path,
    package_file: Path,
    environment_steps: int,
    metric_samples: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    if int(training_seed) not in FORMAL_TRAINING_SEEDS:
        raise EvaluationError(
            f"training_seed must be one of {FORMAL_TRAINING_SEEDS}, got {training_seed!r}."
        )
    _validate_metrics(metric_samples)
    metrics = _metric_result(metric_samples)
    result: dict[str, Any] = {
        "experiment": EXPERIMENT,
        "contract_version": CONTRACT_VERSION,
        "training_seed": int(training_seed),
        "checkpoint": str(checkpoint.expanduser().resolve()),
        "training_script": str(training_script.expanduser().resolve()),
        "maniskill_package": str(package_file),
        "env_id": ENV_ID,
        "evaluation_seed": EVALUATION_SEED,
        "completed_episodes": TARGET_EPISODES,
        "environment_steps": int(environment_steps),
        "config": {
            "contract_version": CONTRACT_VERSION,
            "env_id": ENV_ID,
            "obs_mode": OBS_MODE,
            "observation": {
                "keys": ["rgb", "depth", "state"],
                "rgb": {"camera": BASE_CAMERA_NAME, "shape": list(RGB_SHAPE), "dtype": RGB_DTYPE},
                "depth": {
                    "camera": BASE_CAMERA_NAME,
                    "shape": list(DEPTH_SHAPE),
                    "dtype": DEPTH_DTYPE,
                    "layout": "NHWC",
                },
                "state": {
                    "fields": [{"name": name, "dim": dim} for name, dim in STATE_FIELDS],
                    "dim": STATE_DIM,
                    "dtype": "float32",
                    "source_order": "qpos9,qvel9,tcp_pose7,goal_pos3",
                },
            },
            "num_eval_envs": NUM_EVAL_ENVS,
            "evaluation_seed": EVALUATION_SEED,
            "partial_reset": EVAL_PARTIAL_RESET,
            "reconfiguration_freq": RECONFIGURATION_FREQ,
            "reward_mode": REWARD_MODE,
            "control_mode": CONTROL_MODE,
            "render_mode": RENDER_MODE,
            "sim_backend": SIM_BACKEND,
            "capture_video": CAPTURE_VIDEO,
        },
        "metrics": metrics,
    }
    # Flat aliases keep aggregation and human inspection straightforward.
    result["success_once"] = metrics["success_once"]["mean"]
    result["success_at_end"] = metrics["success_at_end"]["mean"]
    result["mean_return"] = metrics["return"]["mean"]
    result["mean_reward"] = metrics["reward"]["mean"]
    result["eval_success_once_mean"] = metrics["success_once"]["mean"]
    result["eval_success_at_end_mean"] = metrics["success_at_end"]["mean"]
    result["eval_return_mean"] = metrics["return"]["mean"]
    result["eval_reward_mean"] = metrics["reward"]["mean"]
    if "episode_len" in metrics:
        result["episode_len"] = metrics["episode_len"]["mean"]
        result["eval_episode_len_mean"] = metrics["episode_len"]["mean"]
    return result


def _write_atomic(path: Path, writer) -> None:
    """Write a completed result through a same-directory atomic replace."""

    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            writer(temporary_file)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def write_result(path: Path, result: Mapping[str, Any]) -> Path:
    """Atomically write JSON or one-row CSV according to the output suffix."""

    path = path.expanduser().resolve()
    suffix = path.suffix.lower()
    if suffix == ".json":

        def write_json(file_object) -> None:
            json.dump(result, file_object, indent=2, sort_keys=True)
            file_object.write("\n")

        _write_atomic(path, write_json)
    elif suffix == ".csv":
        fieldnames = [
            "experiment",
            "contract_version",
            "training_seed",
            "checkpoint",
            "env_id",
            "evaluation_seed",
            "completed_episodes",
            "environment_steps",
            "success_once",
            "success_at_end",
            "mean_return",
            "mean_reward",
            "episode_len",
        ]

        def write_csv(file_object) -> None:
            row = {key: result.get(key, "") for key in fieldnames}
            csv_writer = csv.DictWriter(file_object, fieldnames=fieldnames)
            csv_writer.writeheader()
            csv_writer.writerow(row)

        _write_atomic(path, write_csv)
    else:
        raise EvaluationError(
            f"Unsupported output extension {path.suffix!r}; use a .json or .csv path."
        )
    return path


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Run strict C evaluation and return a validated result dictionary."""

    training_seed = getattr(args, "training_seed", None)
    if training_seed not in FORMAL_TRAINING_SEEDS:
        raise EvaluationError(
            f"--training-seed must be one of {FORMAL_TRAINING_SEEDS}, got {training_seed!r}."
        )
    if args.max_environment_steps <= 0:
        raise EvaluationError("--max-environment-steps must be positive.")
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    training_script = Path(args.training_script).expanduser().resolve()
    mani_skill_root = Path(args.mani_skill_root).expanduser().resolve()

    import torch

    if not torch.cuda.is_available():
        raise EvaluationError(
            "Experiment C-KLFix evaluation is fixed to sim_backend='physx_cuda', but CUDA is unavailable."
        )
    device = torch.device("cuda")
    _, package_file = import_frozen_maniskill(mani_skill_root)
    training_module = import_training_module(training_script)
    agent_class = training_module.Agent

    import gymnasium as gym
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

    base_env = None
    eval_env = None
    try:
        base_env = gym.make(
            ENV_ID,
            num_envs=NUM_EVAL_ENVS,
            obs_mode=OBS_MODE,
            reward_mode=REWARD_MODE,
            control_mode=CONTROL_MODE,
            render_mode=RENDER_MODE,
            sim_backend=SIM_BACKEND,
            reconfiguration_freq=RECONFIGURATION_FREQ,
        )
        wrapped_env = apply_observation_wrapper(base_env, training_module)
        if isinstance(wrapped_env.action_space, gym.spaces.Dict):
            from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper

            wrapped_env = FlattenActionSpaceWrapper(wrapped_env)
        eval_env = ManiSkillVectorEnv(
            wrapped_env,
            NUM_EVAL_ENVS,
            auto_reset=True,
            ignore_terminations=not EVAL_PARTIAL_RESET,
            record_metrics=True,
        )

        observation, _ = eval_env.reset(seed=EVALUATION_SEED)
        observation = _tree_to_device(observation, device)
        validate_observation_contract(observation)
        agent = _make_agent(agent_class, eval_env, observation)
        agent = agent.to(device)
        state_dict = load_checkpoint(checkpoint, device)
        try:
            agent.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise EvaluationError(
                f"Checkpoint does not match the Experiment C-KLFix Agent state_dict: {exc}"
            ) from exc
        if not hasattr(agent, "get_action") or not callable(agent.get_action):
            raise EvaluationError("Experiment C-KLFix Agent must expose get_action(obs, deterministic=True).")
        agent.eval()

        metric_samples: dict[str, list[Any]] = {
            key: [] for key in (*REQUIRED_METRICS, *OPTIONAL_METRICS)
        }
        optional_metric_enabled = {key: False for key in OPTIONAL_METRICS}
        completed_episodes = 0
        environment_steps = 0
        while completed_episodes < TARGET_EPISODES:
            if environment_steps >= args.max_environment_steps:
                raise EvaluationError(
                    "Safety guard reached before exactly 20 completed episodes: "
                    f"completed_episodes={completed_episodes}, "
                    f"environment_steps={environment_steps}, "
                    f"max_environment_steps={args.max_environment_steps}."
                )
            with torch.no_grad():
                action = agent.get_action(observation, deterministic=True)
            if not isinstance(action, torch.Tensor):
                action = torch.as_tensor(action, device=device)
            if not bool(torch.isfinite(action).all().item()):
                raise EvaluationError("Deterministic C Agent action contains NaN or infinity.")
            observation, _, _, _, infos = eval_env.step(action)
            environment_steps += 1
            observation = _tree_to_device(observation, device)
            validate_observation_contract(observation)
            if not isinstance(infos, Mapping):
                raise EvaluationError(
                    f"Environment infos must be a mapping, got {type(infos).__name__}."
                )
            completed_episodes += collect_final_metric(
                infos, metric_samples, optional_metric_enabled
            )
            if completed_episodes > TARGET_EPISODES:
                raise EvaluationError(
                    f"Completed episode count overshot target: {completed_episodes} > {TARGET_EPISODES}."
                )

        _validate_metrics(metric_samples)
        if completed_episodes != TARGET_EPISODES:
            raise EvaluationError(
                f"Completed {completed_episodes} episodes; expected exactly {TARGET_EPISODES}."
            )
        return _build_result(
            training_seed,
            checkpoint,
            training_script,
            package_file,
            environment_steps,
            metric_samples,
        )
    finally:
        if eval_env is not None:
            eval_env.close()
        elif base_env is not None:
            base_env.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = evaluate(args)
        output_path = args.output if args.output is not None else default_output_path(args.training_seed)
        output_path = write_result(output_path, result)
    except EvaluationError as exc:
        print(f"evaluation_failed={exc}", file=sys.stderr)
        return 1
    print(f"training_seed={result['training_seed']}")
    print(f"completed_episodes={result['completed_episodes']}")
    print(f"environment_steps={result['environment_steps']}")
    print(f"success_once={result['success_once']:.8f}")
    print(f"success_at_end={result['success_at_end']:.8f}")
    print(f"mean_return={result['mean_return']:.8f}")
    print(f"mean_reward={result['mean_reward']:.8f}")
    print(f"output={output_path.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


