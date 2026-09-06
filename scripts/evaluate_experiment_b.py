"""Evaluate one Experiment B checkpoint on exactly twenty episodes.

This evaluator deliberately owns the evaluation contract.  In particular, it
does not call the training script as a program (which would parse its CLI or
start training), and it does not use ``RecordEpisode``.  The policy class is
imported from ``ppo_experiment_b.py`` and is expected to have the same
constructor/API as the training agent::

    agent = Agent(envs, sample_obs=sample_obs)
    action = agent.get_action(obs, deterministic=True)

The frozen ManiSkill checkout is put at the front of ``sys.path`` and the
resolved ``mani_skill`` package path is checked before an environment is
created.  The visual environment is created with the frozen snapshot's
supported obs_mode='rgb'; the default observation adapter produces exactly
``{"rgb", "state"}``, where RGB is the ``base_camera`` 128x128 uint8 image and state is
``qpos9 + qvel9 + tcp_pose7 + goal_pos3``.  A training module may provide an
explicit ``ExperimentBObservationWrapper`` (or factory) instead; its output
is checked against the same contract.

The formal result is written only after all required metrics have exactly
twenty samples.  Output replacement is atomic, so an episode-count or
checkpoint-contract failure cannot leave a plausible partial result.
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
DEFAULT_TRAINING_SCRIPT = PROJECT_ROOT / "scripts" / "ppo_experiment_b.py"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "experiment_b"
    / "evaluations"
    / "manual_eval.json"
)

# These are the Experiment B contract.  They intentionally are not CLI
# options: changing them would make results incomparable across seeds.
ENV_ID = "PickCube-v1"
OBS_MODE = "rgb"
NUM_EVAL_ENVS = 1
EVALUATION_SEED = 0
EVAL_PARTIAL_RESET = False
RECONFIGURATION_FREQ = 1
REWARD_MODE = "normalized_dense"
CONTROL_MODE = "pd_joint_delta_pos"
RENDER_MODE = "all"
SIM_BACKEND = "physx_cuda"
CAPTURE_VIDEO = False
RGB_SHAPE = (128, 128, 3)
STATE_DIM = 9 + 9 + 7 + 3
TARGET_EPISODES = 20
DEFAULT_MAX_ENVIRONMENT_STEPS = 20_000
REQUIRED_METRICS = ("success_once", "success_at_end", "return", "reward")
OPTIONAL_METRICS = ("episode_len",)


class EvaluationError(RuntimeError):
    """A contract or validity failure that must not produce formal output."""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse only paths and the explicit safety guard.

    The environment, observation, reset, reward, and action settings are
    constants above.  Exposing those as flags would make it too easy to record
    a result under the wrong Experiment B configuration.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one Experiment B final checkpoint on exactly 20 "
            "completed PickCube-v1 episodes."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the final checkpoint (a plain Agent state_dict).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="JSON (default) or CSV output path; replaced atomically on success.",
    )
    parser.add_argument(
        "--training-script",
        type=Path,
        default=DEFAULT_TRAINING_SCRIPT,
        help="Experiment B script exporting Agent (and optionally its wrapper).",
    )
    parser.add_argument(
        "--mani-skill-root",
        type=Path,
        default=DEFAULT_MANISKILL_ROOT,
        help="Frozen ManiSkill source checkout (defaults to source_code/ManiSkill-main).",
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


def _resolved_inside(path: Path, root: Path) -> bool:
    """Return whether *path* is in *root* (including root itself)."""

    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def import_frozen_maniskill(source_root: Path):
    """Import ManiSkill from the requested frozen checkout and verify it.

    This function is intentionally called before importing the Experiment B
    module, because that module imports ``mani_skill`` while defining its
    environment/training helpers.
    """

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
    if source_root_string not in sys.path:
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

    # Importing envs registers PickCube-v1 with Gymnasium.  Keep this import
    # after the path check so registration cannot accidentally come from a
    # site-installed ManiSkill.
    importlib.import_module("mani_skill.envs")
    return package, resolved_package_file


def import_training_module(training_script: Path):
    """Load the Experiment B module without invoking its command-line entrypoint."""

    training_script = training_script.expanduser().resolve()
    if not training_script.is_file():
        raise EvaluationError(f"Experiment B training script not found: {training_script}")

    module_name = "_experiment_b_training_for_evaluation"
    spec = importlib.util.spec_from_file_location(module_name, training_script)
    if spec is None or spec.loader is None:
        raise EvaluationError(f"Cannot import Experiment B training script: {training_script}")
    module = importlib.util.module_from_spec(spec)
    # Register under a private name so dataclass/type resolution works while
    # preserving the training script's ``__name__ != '__main__'`` invariant.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # pragma: no cover - exact dependency errors vary
        raise EvaluationError(
            f"Importing Experiment B training script failed: {training_script}: {exc}"
        ) from exc
    if not hasattr(module, "Agent"):
        raise EvaluationError(
            f"Experiment B training script must export Agent: {training_script}"
        )
    return module


def _make_local_observation_wrapper(env):
    """Build the exact RGB/state wrapper lazily, after dependencies are loaded."""

    import gymnasium as gym
    import torch

    class ExactRGBStateObservationWrapper(gym.ObservationWrapper):
        """Select the documented visual and proprioceptive Experiment B input."""

        def __init__(self, wrapped_env):
            self._base_env = wrapped_env.unwrapped
            super().__init__(wrapped_env)
            transformed_init_obs = self.observation(self._base_env._init_raw_obs)
            # BaseEnv's helper invalidates its cached spaces.  Keep the
            # wrapper's spaces synchronized as well for Gymnasium 1.x.
            self._base_env.update_obs_space(transformed_init_obs)
            self.single_observation_space = self._base_env.single_observation_space
            self.observation_space = self._base_env.observation_space

        @property
        def base_env(self):
            return self._base_env

        @staticmethod
        def _batch_component(value, name: str, expected_dim: int):
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value)
            if value.ndim == 1:
                value = value.unsqueeze(0)
            if value.ndim != 2 or value.shape[-1] != expected_dim:
                raise EvaluationError(
                    f"Experiment B state component {name} has shape {tuple(value.shape)}, "
                    f"expected (1, {expected_dim})."
                )
            return value

        def observation(self, raw_observation):
            if not isinstance(raw_observation, Mapping):
                raise EvaluationError(
                    "Expected raw rgb observation to be a mapping, got "
                    f"{type(raw_observation).__name__}."
                )
            try:
                sensor_data = raw_observation["sensor_data"]
                agent_data = raw_observation["agent"]
                extra_data = raw_observation["extra"]
            except KeyError as exc:
                raise EvaluationError(
                    "Raw observation is missing the Experiment B state/sensor field "
                    f"{exc.args[0]!r}. Use obs_mode='rgb'."
                ) from exc
            if not isinstance(sensor_data, Mapping) or "base_camera" not in sensor_data:
                raise EvaluationError(
                    "Raw observation must contain exactly the base_camera RGB sensor."
                )
            camera_data = sensor_data["base_camera"]
            if not isinstance(camera_data, Mapping) or "rgb" not in camera_data:
                raise EvaluationError("base_camera observation has no rgb field.")
            rgb = camera_data["rgb"]
            if not isinstance(rgb, torch.Tensor):
                rgb = torch.as_tensor(rgb)
            if rgb.ndim == 3:
                rgb = rgb.unsqueeze(0)
            if tuple(rgb.shape) != (NUM_EVAL_ENVS, *RGB_SHAPE):
                raise EvaluationError(
                    f"base_camera RGB shape is {tuple(rgb.shape)}, expected "
                    f"{(NUM_EVAL_ENVS, *RGB_SHAPE)}."
                )
            if rgb.dtype != torch.uint8:
                raise EvaluationError(
                    f"base_camera RGB dtype is {rgb.dtype}, expected torch.uint8; "
                    "RGB normalization belongs inside Agent.NatureCNN."
                )

            try:
                qpos = self._batch_component(agent_data["qpos"], "qpos", 9)
                qvel = self._batch_component(agent_data["qvel"], "qvel", 9)
                tcp_pose = self._batch_component(extra_data["tcp_pose"], "tcp_pose", 7)
                goal_pos = self._batch_component(extra_data["goal_pos"], "goal_pos", 3)
            except KeyError as exc:
                raise EvaluationError(
                    f"Raw observation is missing required state component {exc.args[0]!r}."
                ) from exc
            state = torch.cat((qpos, qvel, tcp_pose, goal_pos), dim=-1)
            if tuple(state.shape) != (NUM_EVAL_ENVS, STATE_DIM):
                raise EvaluationError(
                    f"Experiment B state shape is {tuple(state.shape)}, expected "
                    f"{(NUM_EVAL_ENVS, STATE_DIM)}."
                )
            return {"rgb": rgb, "state": state}

    return ExactRGBStateObservationWrapper(env)


def apply_observation_wrapper(env, training_module):
    """Apply an explicit training wrapper when exported, otherwise use the local one.

    The optional hook names are intentionally specific.  A generic imported
    ``ObservationWrapper`` is not used because it is easy for that name to be
    Gymnasium's base class rather than the Experiment B contract.
    """

    factory = getattr(training_module, "make_experiment_b_observation_wrapper", None)
    if factory is not None:
        if not callable(factory):
            raise EvaluationError(
                "make_experiment_b_observation_wrapper is present but not callable."
            )
        try:
            return factory(env)
        except Exception as exc:
            raise EvaluationError(
                f"Experiment B observation wrapper factory failed: {exc}"
            ) from exc

    for name in ("ExperimentBObservationWrapper", "RGBStateObservationWrapper"):
        wrapper_class = getattr(training_module, name, None)
        if wrapper_class is None:
            continue
        if not callable(wrapper_class):
            raise EvaluationError(f"{name} is present but not callable.")
        try:
            return wrapper_class(env)
        except Exception as exc:
            raise EvaluationError(f"{name} failed to wrap the evaluation environment: {exc}") from exc

    return _make_local_observation_wrapper(env)


def _tree_to_device(value: Any, device):
    """Move tensor observations without changing uint8 RGB dtype."""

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
    """Fail if an Agent would receive anything other than the exact B input."""

    import torch

    if not isinstance(observation, Mapping) or set(observation) != {"rgb", "state"}:
        keys = list(observation) if isinstance(observation, Mapping) else type(observation).__name__
        raise EvaluationError(f"Experiment B observation keys are {keys!r}, expected ['rgb', 'state'].")
    rgb = observation["rgb"]
    state = observation["state"]
    if not isinstance(rgb, torch.Tensor) or not isinstance(state, torch.Tensor):
        raise EvaluationError("Experiment B observation leaves must be torch tensors.")
    if tuple(rgb.shape) != (NUM_EVAL_ENVS, *RGB_SHAPE) or rgb.dtype != torch.uint8:
        raise EvaluationError(
            f"Experiment B RGB contract is shape {(NUM_EVAL_ENVS, *RGB_SHAPE)} uint8; "
            f"got shape {tuple(rgb.shape)} dtype {rgb.dtype}."
        )
    if tuple(state.shape) != (NUM_EVAL_ENVS, STATE_DIM):
        raise EvaluationError(
            f"Experiment B state contract is shape {(NUM_EVAL_ENVS, STATE_DIM)}; "
            f"got shape {tuple(state.shape)}."
        )


def _make_agent(agent_class, env, sample_obs):
    """Instantiate the new Agent while supporting positional sample_obs variants."""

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
        # ``self`` is absent from signatures obtained from classes, while a
        # callable factory may include both arguments.  A second positional
        # argument is the intended sample observation in either case.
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
        raise EvaluationError(f"Could not construct Experiment B Agent: {exc}") from exc


def load_checkpoint(path: Path, device):
    """Load a plain state_dict (or an explicitly named state_dict container)."""

    import torch

    path = path.expanduser().resolve()
    if not path.is_file():
        raise EvaluationError(f"Checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch versions before the weights_only argument.
        payload = torch.load(path, map_location=device)
    if not isinstance(payload, Mapping):
        raise EvaluationError(
            f"Checkpoint must contain an Agent state_dict mapping, got {type(payload).__name__}."
        )

    # New Experiment B checkpoints are plain state_dicts.  Supporting these
    # two explicit containers keeps the evaluator useful for a conventional
    # final checkpoint while still rejecting optimizer/training snapshots.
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
        "Checkpoint is not a plain Agent state_dict (or an explicit state_dict/model_state_dict container)."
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
    """Use the July evaluator's ``torch.stack(...).float().mean()`` algorithm."""

    import torch

    if not samples:
        raise EvaluationError("Cannot compute a mean for an empty metric sample list.")
    try:
        mean = torch.stack([sample if isinstance(sample, torch.Tensor) else torch.as_tensor(sample) for sample in samples]).float().mean()
        return float(mean.detach().cpu().item())
    except Exception as exc:
        raise EvaluationError(f"Could not compute July-style metric mean: {exc}") from exc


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
    """Collect one masked final event using the frozen wrapper's key layout."""

    has_final_info = "final_info" in infos
    has_mask = "_final_info" in infos
    if has_final_info != has_mask:
        raise EvaluationError("final_info and _final_info must appear together.")
    if not has_final_info:
        return 0

    done = _as_one_env_mask(infos["_final_info"])
    if not done:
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
    if "episode_len" in metric_samples and len(metric_samples["episode_len"]) not in (0, TARGET_EPISODES):
        raise EvaluationError(
            f"Metric 'episode_len' has {len(metric_samples['episode_len'])} samples; expected {TARGET_EPISODES}."
        )


def _metric_result(metric_samples: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    """Build JSON-safe samples and July means."""

    result: dict[str, Any] = {}
    for key in REQUIRED_METRICS:
        samples = [_scalar_float(sample) for sample in metric_samples[key]]
        result[key] = {"samples": samples, "mean": juli_mean(metric_samples[key])}
    if metric_samples.get("episode_len"):
        samples = [_scalar_float(sample) for sample in metric_samples["episode_len"]]
        result["episode_len"] = {"samples": samples, "mean": juli_mean(metric_samples["episode_len"])}
    return result


def _build_result(
    checkpoint: Path,
    training_script: Path,
    package_file: Path,
    environment_steps: int,
    metric_samples: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    _validate_metrics(metric_samples)
    metrics = _metric_result(metric_samples)
    result: dict[str, Any] = {
        "experiment": "B",
        "checkpoint": str(checkpoint.expanduser().resolve()),
        "training_script": str(training_script.expanduser().resolve()),
        "maniskill_package": str(package_file),
        "env_id": ENV_ID,
        "evaluation_seed": EVALUATION_SEED,
        "completed_episodes": TARGET_EPISODES,
        "environment_steps": int(environment_steps),
        "config": {
            "env_id": ENV_ID,
            "obs_mode": OBS_MODE,
            "observation": {
                "rgb": {"camera": "base_camera", "shape": list(RGB_SHAPE), "dtype": "uint8"},
                "state": {"qpos": 9, "qvel": 9, "tcp_pose": 7, "goal_pos": 3, "dim": STATE_DIM},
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
    # Flat aliases keep one-row JSON/CSV aggregation straightforward and
    # retain the naming used by summarize_multiseed.py and July logs.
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
    """Write a completed formal result through a same-directory atomic replace."""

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
    """Run the strict evaluation and return a validated result dictionary."""

    if args.max_environment_steps <= 0:
        raise EvaluationError("--max-environment-steps must be positive.")
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    training_script = Path(args.training_script).expanduser().resolve()
    mani_skill_root = Path(args.mani_skill_root).expanduser().resolve()

    import torch

    if not torch.cuda.is_available():
        raise EvaluationError(
            "Experiment B evaluation is fixed to sim_backend='physx_cuda', but CUDA is unavailable."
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
                f"Checkpoint does not match the Experiment B Agent state_dict: {exc}"
            ) from exc
        if not hasattr(agent, "get_action") or not callable(agent.get_action):
            raise EvaluationError("Experiment B Agent must expose get_action(obs, deterministic=True).")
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
                raise EvaluationError("Deterministic Agent action contains NaN or infinity.")
            observation, _, _, _, infos = eval_env.step(action)
            environment_steps += 1
            observation = _tree_to_device(observation, device)
            validate_observation_contract(observation)
            if not isinstance(infos, Mapping):
                raise EvaluationError(f"Environment infos must be a mapping, got {type(infos).__name__}.")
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
        output_path = write_result(args.output, result)
    except EvaluationError as exc:
        print(f"evaluation_failed={exc}", file=sys.stderr)
        return 1
    print(f"completed_episodes={result['completed_episodes']}")
    print(f"environment_steps={result['environment_steps']}")
    print(f"success_once={result['success_once']:.8f}")
    print(f"success_at_end={result['success_at_end']:.8f}")
    print(f"mean_return={result['mean_return']:.8f}")
    print(f"mean_reward={result['mean_reward']:.8f}")
    print(f"output={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
