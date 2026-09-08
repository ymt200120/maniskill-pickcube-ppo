#!/usr/bin/env python3
"""Post-training analysis for Experiment C-KLFix.

This module is deliberately separate from every training/evaluation entrypoint.
It reads complete formal B, C, and C-KLFix artifacts, fails closed on partial
streams, and publishes a deterministic set of analysis artifacts only after
all inputs have been validated.

The historical B/C approximate-KL values are terminal values from the raw
``losses/approx_kl`` TensorBoard scalar stream.  For those frozen runs,
``target_kl_exceeded`` is necessarily *inferred* as ``approx_kl > 0.1``;
optimizer update counts and stop positions are intentionally left null.  The
C-KLFix JSONL stream records those fields directly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
TARGET_KL = 0.1
NUM_ITERATIONS = 195
BATCH_SIZE = 51_200
ACTUAL_TIMESTEPS = 9_984_000
EXPECTED_UPDATE_STEPS = list(range(BATCH_SIZE, ACTUAL_TIMESTEPS + 1, BATCH_SIZE))
EXPECTED_UPDATES_PER_ITERATION = 8 * 32
TARGET_EPISODES = 20
REQUIRED_EVAL_METRICS = ("success_once", "success_at_end", "return", "reward")
OPTIONAL_EVAL_METRICS = ("episode_len",)
KL_TERMINAL_METRICS = (
    "old_approx_kl",
    "approx_kl",
    "clipfrac",
    "pg_loss",
    "v_loss",
    "entropy_loss",
)

VARIANT_CONFIG = {
    "B": {
        "run_name": "experiment_b_pickcube_s{seed}_1024envs_10m",
        "trainer": "scripts/ppo_experiment_b.py",
        "evaluator": "scripts/evaluate_experiment_b.py",
        "summarizer": "scripts/summarize_experiment_b.py",
        "evaluation_dir": "results/experiment_b/evaluations",
        "summary": "results/experiment_b/pickcube_experiment_b_summary.csv",
        "experiment": "B",
        "obs_mode": "rgb",
    },
    "C": {
        "run_name": "experiment_c_pickcube_s{seed}_1024envs_10m",
        "trainer": "scripts/ppo_experiment_c.py",
        "evaluator": "scripts/evaluate_experiment_c.py",
        "summarizer": "scripts/summarize_experiment_c.py",
        "evaluation_dir": "results/experiment_c/evaluations",
        "summary": "results/experiment_c/pickcube_experiment_c_summary.csv",
        "experiment": "C",
        "obs_mode": "rgb+depth",
    },
    "C-KLFix": {
        "run_name": "experiment_c_klfix_pickcube_s{seed}_1024envs_10m",
        "trainer": "scripts/ppo_experiment_c_klfix.py",
        "evaluator": "scripts/evaluate_experiment_c_klfix.py",
        "summarizer": "scripts/summarize_experiment_c_klfix.py",
        "evaluation_dir": "results/experiment_c_klfix/evaluations",
        "summary": "results/experiment_c_klfix/pickcube_experiment_c_klfix_summary.csv",
        "experiment": "C-KLFix",
        "obs_mode": "rgb+depth",
    },
}

KL_SUMMARY_FIELDS = [
    "variant",
    "row_type",
    "training_seed",
    "n_points",
    "target_kl",
    "terminal_approx_kl_mean",
    "terminal_approx_kl_median",
    "terminal_approx_kl_p05",
    "terminal_approx_kl_p95",
    "terminal_approx_kl_max",
    "target_kl_exceeded_count",
    "target_kl_exceeded_rate",
    "updates_mean",
    "updates_median",
    "updates_p05",
    "updates_p95",
    "updates_min",
    "updates_max",
    "stop_kl_mean",
    "stop_kl_median",
    "stop_kl_p95",
    "max_approx_kl_max",
    "terminal_old_approx_kl_mean",
    "terminal_clipfrac_mean",
    "terminal_pg_loss_mean",
    "terminal_v_loss_mean",
    "terminal_entropy_loss_mean",
    "kl_source",
    "threshold_flag_source",
]

COMPARISON_FIELDS = [
    "variant",
    "row_type",
    "training_seed",
    "episodes",
    "success_once",
    "success_at_end",
    "successes_at_end",
    "mean_return",
    "mean_reward",
    "episode_len",
    "kl_points",
    "target_kl",
    "terminal_approx_kl_mean",
    "terminal_approx_kl_median",
    "terminal_approx_kl_p95",
    "terminal_approx_kl_max",
    "target_kl_exceeded_count",
    "target_kl_exceeded_rate",
    "updates_mean",
    "updates_median",
    "updates_p05",
    "updates_p95",
    "updates_min",
    "updates_max",
    "stop_kl_mean",
    "stop_kl_median",
    "stop_kl_p95",
    "max_approx_kl_max",
    "kl_source",
    "threshold_flag_source",
]


class AnalysisError(RuntimeError):
    """An incomplete, malformed, or provenance-incompatible artifact set."""


def _finite(value: Any, *, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnalysisError(f"{context} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise AnalysisError(f"{context} must be finite, got {value!r}")
    return result


def _int(value: Any, *, context: str) -> int:
    if isinstance(value, bool):
        raise AnalysisError(f"{context} must be an integer, got {value!r}")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise AnalysisError(f"{context} must be an integer, got {value!r}") from exc
    if isinstance(value, float) and value != result:
        raise AnalysisError(f"{context} must be an integer, got {value!r}")
    return result


def _sha256(path: Path) -> str:
    if not path.is_file():
        raise AnalysisError(f"missing file to hash: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _path(value: str | Path, root: Path) -> Path:
    candidate = Path(value).expanduser()
    return candidate if candidate.is_absolute() else (root / candidate)


def _nearest_rank(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise AnalysisError("cannot compute a percentile for an empty sequence")
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def _stats(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise AnalysisError("cannot aggregate an empty sequence")
    finite_values = [_finite(value, context="aggregate value") for value in values]
    return {
        "mean": statistics.fmean(finite_values),
        "median": statistics.median(finite_values),
        "p05": _nearest_rank(finite_values, 0.05),
        "p95": _nearest_rank(finite_values, 0.95),
        "max": max(finite_values),
    }


def _sample_std(values: Sequence[float]) -> float:
    if len(values) < 2:
        raise AnalysisError("sample standard deviation requires at least two values")
    return statistics.stdev([_finite(value, context="sample value") for value in values])


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(child) for child in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise AnalysisError(f"non-finite value cannot be serialized: {value!r}")
        return value
    return value


@dataclass(frozen=True)
class EvalRecord:
    variant: str
    training_seed: int
    path: Path
    payload: Mapping[str, Any]
    config_signature: str
    samples: Mapping[str, tuple[float, ...]]
    means: Mapping[str, float]


@dataclass(frozen=True)
class KLPoint:
    variant: str
    training_seed: int
    iteration: int
    global_step: int
    terminal_approx_kl: float
    terminal_old_approx_kl: float | None
    terminal_clipfrac: float | None
    terminal_pg_loss: float | None
    terminal_v_loss: float | None
    terminal_entropy_loss: float | None
    trigger: bool
    updates: int | None
    stop_kl: float | None
    max_approx_kl: float | None
    kl_source: str
    threshold_flag_source: str


def _validate_eval_config(config: Mapping[str, Any], variant: str, path: Path) -> None:
    expected = {
        "env_id": "PickCube-v1",
        "obs_mode": VARIANT_CONFIG[variant]["obs_mode"],
        "num_eval_envs": 1,
        "evaluation_seed": 0,
        "capture_video": False,
    }
    for key, expected_value in expected.items():
        if config.get(key) != expected_value:
            raise AnalysisError(
                f"{path}: config.{key}={config.get(key)!r}, expected {expected_value!r}"
            )
    observation = config.get("observation")
    if not isinstance(observation, Mapping):
        raise AnalysisError(f"{path}: evaluator config lacks observation object")
    if variant == "B":
        if observation.get("keys") not in (None, ["rgb", "state"]):
            raise AnalysisError(f"{path}: B observation keys drifted")
    else:
        if observation.get("keys") != ["rgb", "depth", "state"]:
            raise AnalysisError(f"{path}: {variant} observation keys drifted")
        depth = observation.get("depth")
        if not isinstance(depth, Mapping) or depth.get("camera") != "base_camera":
            raise AnalysisError(f"{path}: {variant} depth camera drifted")
        if depth.get("shape") != [128, 128, 1] or depth.get("dtype") != "int16":
            raise AnalysisError(f"{path}: {variant} depth contract drifted")
    rgb = observation.get("rgb")
    if not isinstance(rgb, Mapping):
        raise AnalysisError(f"{path}: {variant} RGB observation missing")
    if rgb.get("camera") != "base_camera" or rgb.get("shape") != [128, 128, 3]:
        raise AnalysisError(f"{path}: {variant} RGB shape/camera drifted")
    if rgb.get("dtype") != "uint8":
        raise AnalysisError(f"{path}: {variant} RGB dtype drifted")
    state = observation.get("state")
    if not isinstance(state, Mapping) or state.get("dim") != 28:
        raise AnalysisError(f"{path}: {variant} state dimension drifted")


def load_evaluations(root: Path, variant: str) -> list[EvalRecord]:
    config = VARIANT_CONFIG[variant]
    paths = [_path(config["evaluation_dir"], root) / f"seed{seed}.json" for seed in SEEDS]
    records: list[EvalRecord] = []
    signature: str | None = None
    for seed, path in zip(SEEDS, paths):
        if not path.is_file():
            raise AnalysisError(f"missing {variant} evaluation result: {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise AnalysisError(f"cannot parse {variant} evaluation result {path}: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise AnalysisError(f"{path}: evaluator payload must be an object")
        if payload.get("experiment") != config["experiment"]:
            raise AnalysisError(f"{path}: experiment identity drifted")
        recorded_training_seed = payload.get("training_seed")
        if variant == "B":
            # Frozen B predates the explicit training_seed field; filename and
            # run manifest remain the authoritative seed identity.
            if recorded_training_seed not in (None, seed):
                raise AnalysisError(f"{path}: training seed does not match filename")
        elif recorded_training_seed != seed:
            raise AnalysisError(f"{path}: training seed does not match filename")
        if payload.get("completed_episodes") != TARGET_EPISODES:
            raise AnalysisError(f"{path}: completed_episodes must be exactly 20")
        if payload.get("environment_steps") != 1_000:
            raise AnalysisError(f"{path}: environment_steps must be exactly 1000")
        if payload.get("env_id") not in (None, "PickCube-v1"):
            raise AnalysisError(f"{path}: top-level env_id drifted")
        if payload.get("evaluation_seed") not in (None, 0):
            raise AnalysisError(f"{path}: top-level evaluation_seed drifted")
        if variant != "B":
            expected_contract = (
                "experiment-c-pickcube-rgbd-state-v1"
                if variant == "C"
                else "experiment-c-klfix-pickcube-rgbd-state-v1"
            )
            if payload.get("contract_version") != expected_contract:
                raise AnalysisError(f"{path}: contract_version drifted")
        expected_checkpoint = (
            root
            / "runs"
            / VARIANT_CONFIG[variant]["run_name"].format(seed=seed)
            / "final_ckpt.pt"
        ).resolve()
        checkpoint = payload.get("checkpoint")
        if checkpoint is None or Path(str(checkpoint)).resolve() != expected_checkpoint:
            raise AnalysisError(f"{path}: checkpoint provenance does not name the formal final checkpoint")
        if not expected_checkpoint.is_file() or expected_checkpoint.stat().st_size == 0:
            raise AnalysisError(f"{path}: formal final checkpoint is missing or empty")
        expected_trainer = _path(VARIANT_CONFIG[variant]["trainer"], root).resolve()
        training_script = payload.get("training_script")
        if training_script is None or Path(str(training_script)).resolve() != expected_trainer:
            raise AnalysisError(f"{path}: training_script provenance does not name the formal trainer")
        raw_config = payload.get("config")
        if not isinstance(raw_config, Mapping):
            raise AnalysisError(f"{path}: missing evaluator config")
        _validate_eval_config(raw_config, variant, path)
        current_signature = _canonical_json(raw_config)
        if signature is None:
            signature = current_signature
        elif signature != current_signature:
            raise AnalysisError(f"{path}: evaluator config differs across seeds")
        metrics = payload.get("metrics")
        if not isinstance(metrics, Mapping):
            raise AnalysisError(f"{path}: missing metrics object")
        samples: dict[str, tuple[float, ...]] = {}
        means: dict[str, float] = {}
        for metric_name in REQUIRED_EVAL_METRICS + OPTIONAL_EVAL_METRICS:
            if metric_name not in metrics:
                if metric_name in REQUIRED_EVAL_METRICS:
                    raise AnalysisError(f"{path}: missing required metric {metric_name}")
                continue
            metric = metrics[metric_name]
            if not isinstance(metric, Mapping):
                raise AnalysisError(f"{path}: metric {metric_name} is not an object")
            raw_samples = metric.get("samples")
            if (
                isinstance(raw_samples, (str, bytes))
                or not isinstance(raw_samples, Sequence)
                or len(raw_samples) != TARGET_EPISODES
            ):
                raise AnalysisError(f"{path}: metric {metric_name} must contain 20 samples")
            values = tuple(
                _finite(sample, context=f"{path}: metrics.{metric_name}.samples[{index}]")
                for index, sample in enumerate(raw_samples)
            )
            reported_mean = _finite(metric.get("mean"), context=f"{path}: metrics.{metric_name}.mean")
            expected_mean = math.fsum(values) / TARGET_EPISODES
            if not math.isclose(reported_mean, expected_mean, rel_tol=1e-6, abs_tol=1e-6):
                raise AnalysisError(f"{path}: metric {metric_name} mean does not match samples")
            samples[metric_name] = values
            means[metric_name] = expected_mean
        records.append(
            EvalRecord(
                variant=variant,
                training_seed=seed,
                path=path,
                payload=payload,
                config_signature=current_signature,
                samples=samples,
                means=means,
            )
        )
    return records


def _eval_seed_row(record: EvalRecord) -> dict[str, Any]:
    return {
        "variant": record.variant,
        "row_type": "seed",
        "training_seed": record.training_seed,
        "episodes": TARGET_EPISODES,
        "success_once": record.means["success_once"],
        "success_at_end": record.means["success_at_end"],
        "successes_at_end": int(round(math.fsum(record.samples["success_at_end"]))),
        "mean_return": record.means["return"],
        "mean_reward": record.means["reward"],
        "episode_len": record.means.get("episode_len"),
    }


def evaluation_rows(records: Sequence[EvalRecord]) -> list[dict[str, Any]]:
    if len(records) != len(SEEDS):
        raise AnalysisError("evaluation rows require exactly three seeds")
    rows = [_eval_seed_row(record) for record in records]
    metric_names = ("success_once", "success_at_end", "mean_return", "mean_reward")
    if all(record.means.get("episode_len") is not None for record in records):
        metric_names += ("episode_len",)
    mean_row: dict[str, Any] = {
        "variant": records[0].variant,
        "row_type": "mean",
        "training_seed": "",
        "episodes": TARGET_EPISODES * len(records),
        "successes_at_end": sum(int(row["successes_at_end"]) for row in rows),
    }
    std_row: dict[str, Any] = {
        "variant": records[0].variant,
        "row_type": "sample_std",
        "training_seed": "",
        "episodes": "",
        "successes_at_end": "",
    }
    for name in metric_names:
        values = [float(row[name]) for row in rows]
        mean_row[name] = statistics.mean(values)
        std_row[name] = _sample_std(values)
    for name in ("success_once", "success_at_end", "mean_return", "mean_reward", "episode_len"):
        mean_row.setdefault(name, "")
        std_row.setdefault(name, "")
    return rows + [mean_row, std_row]


def validate_summary_csv(path: Path, records: Sequence[EvalRecord]) -> list[dict[str, str]]:
    if not path.is_file():
        raise AnalysisError(f"missing evaluation summary CSV: {path}")
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise AnalysisError(f"cannot read evaluation summary {path}: {exc}") from exc
    expected_ids = ["0", "1", "2", "mean", "sample_std"]
    if [row.get("training_seed") for row in rows] != expected_ids:
        raise AnalysisError(f"{path}: summary row identities drifted")
    expected_rows = evaluation_rows(records)
    columns = ("success_once", "success_at_end", "mean_return", "mean_reward", "episode_len")
    for actual, expected in zip(rows, expected_rows):
        for column in columns:
            expected_value = expected.get(column)
            actual_value = actual.get(column, "")
            if expected_value in (None, ""):
                if actual_value not in (None, ""):
                    raise AnalysisError(f"{path}: {column} should be empty for {actual['training_seed']}")
                continue
            try:
                actual_float = float(actual_value)
            except (TypeError, ValueError) as exc:
                raise AnalysisError(f"{path}: {column} is not numeric") from exc
            if not math.isclose(actual_float, float(expected_value), rel_tol=1e-6, abs_tol=1e-6):
                raise AnalysisError(f"{path}: {column} disagrees with raw evaluation samples")
        if actual.get("training_seed") in {"0", "1", "2", "mean"}:
            expected_episodes = expected.get("episodes")
            if actual.get("episodes") != str(expected_episodes):
                raise AnalysisError(f"{path}: episode count disagrees with raw evaluations")
    return rows


def _event_accumulator(path: Path) -> Any:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError as exc:
        raise AnalysisError(
            "TensorBoard is required to read B/C event files; use the recorded ManiSkill Python environment"
        ) from exc
    return EventAccumulator(
        str(path), size_guidance={"scalars": 0}, purge_orphaned_data=False
    ).Reload()


def _run_event_file(run_dir: Path) -> Path:
    files = sorted(run_dir.glob("events.out.tfevents.*"))
    if len(files) != 1:
        raise AnalysisError(f"{run_dir}: expected exactly one TensorBoard event file, got {files}")
    return files[0]


def load_tb_points(root: Path, variant: str) -> list[KLPoint]:
    if variant not in ("B", "C", "C-KLFix"):
        raise AnalysisError(f"unknown KL variant {variant}")
    points: list[KLPoint] = []
    for seed in SEEDS:
        run_dir = root / "runs" / VARIANT_CONFIG[variant]["run_name"].format(seed=seed)
        event_path = _run_event_file(run_dir)
        accumulator = _event_accumulator(event_path)
        tags = accumulator.Tags().get("scalars", [])
        required_tags = (
            "losses/approx_kl",
            "losses/old_approx_kl",
            "losses/clipfrac",
            "losses/policy_loss",
            "losses/value_loss",
            "losses/entropy",
            "time/step",
        )
        missing = [tag for tag in required_tags if tag not in tags]
        if missing:
            raise AnalysisError(f"{run_dir}: missing TensorBoard tags {missing}")
        streams = {tag: accumulator.Scalars(tag) for tag in required_tags}
        for tag, events in streams.items():
            if len(events) != NUM_ITERATIONS:
                raise AnalysisError(f"{run_dir}: {tag} has {len(events)} points, expected 195")
            steps = [int(event.step) for event in events]
            if steps != EXPECTED_UPDATE_STEPS:
                raise AnalysisError(f"{run_dir}: {tag} has unexpected update steps")
            if any(not math.isfinite(float(event.value)) for event in events):
                raise AnalysisError(f"{run_dir}: {tag} contains a non-finite value")
            if tag == "time/step" and any(
                not math.isclose(float(event.value), expected, rel_tol=0.0, abs_tol=0.0)
                for event, expected in zip(events, EXPECTED_UPDATE_STEPS)
            ):
                raise AnalysisError(f"{run_dir}: time/step values disagree with expected global steps")
        for index in range(NUM_ITERATIONS):
            values = {tag: float(streams[tag][index].value) for tag in required_tags}
            terminal_kl = values["losses/approx_kl"]
            points.append(
                KLPoint(
                    variant=variant,
                    training_seed=seed,
                    iteration=index + 1,
                    global_step=EXPECTED_UPDATE_STEPS[index],
                    terminal_approx_kl=terminal_kl,
                    terminal_old_approx_kl=values["losses/old_approx_kl"],
                    terminal_clipfrac=values["losses/clipfrac"],
                    terminal_pg_loss=values["losses/policy_loss"],
                    terminal_v_loss=values["losses/value_loss"],
                    terminal_entropy_loss=values["losses/entropy"],
                    trigger=terminal_kl > TARGET_KL,
                    updates=None,
                    stop_kl=None,
                    max_approx_kl=None,
                    kl_source="tensorboard:losses/approx_kl",
                    threshold_flag_source="inferred_terminal_approx_kl_gt_target",
                )
            )
    return points


def _terminal_metrics(record: Mapping[str, Any], path: Path, index: int) -> Mapping[str, float]:
    terminal = record.get("terminal")
    if not isinstance(terminal, Mapping):
        terminal = record.get("terminal_metrics")
    if not isinstance(terminal, Mapping):
        terminal = record.get("loss_metrics")
    if not isinstance(terminal, Mapping):
        raise AnalysisError(f"{path}: diagnostic {index} lacks terminal metrics")
    values: dict[str, float] = {}
    for name in KL_TERMINAL_METRICS:
        values[name] = _finite(terminal.get(name), context=f"{path}: diagnostic {index}.{name}")
    return values


def load_candidate_diagnostics(root: Path) -> list[KLPoint]:
    points: list[KLPoint] = []
    for seed in SEEDS:
        run_dir = root / "runs" / VARIANT_CONFIG["C-KLFix"]["run_name"].format(seed=seed)
        path = run_dir / "kl_diagnostics.jsonl"
        if not path.is_file():
            raise AnalysisError(f"missing candidate KL diagnostics: {path}")
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            raise AnalysisError(f"cannot read candidate diagnostics {path}: {exc}") from exc
        if len(lines) != NUM_ITERATIONS:
            raise AnalysisError(f"{path}: expected exactly 195 diagnostic rows, got {len(lines)}")
        for index, line in enumerate(lines, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AnalysisError(f"{path}: line {index} is invalid JSON") from exc
            if not isinstance(record, Mapping):
                raise AnalysisError(f"{path}: line {index} is not an object")
            if record.get("schema") != "experiment-c-klfix-kl-diagnostics-v1":
                raise AnalysisError(f"{path}: line {index} has an unexpected schema")
            if _int(record.get("iteration"), context=f"{path}: line {index}.iteration") != index:
                raise AnalysisError(f"{path}: diagnostic iteration sequence drifted")
            expected_step = index * BATCH_SIZE
            if _int(record.get("global_step"), context=f"{path}: line {index}.global_step") != expected_step:
                raise AnalysisError(f"{path}: diagnostic global-step sequence drifted")
            expected_updates = _int(record.get("expected_updates"), context=f"{path}: line {index}.expected_updates")
            if expected_updates != EXPECTED_UPDATES_PER_ITERATION:
                raise AnalysisError(f"{path}: expected optimizer update schedule drifted")
            target_kl = _finite(record.get("target_kl"), context=f"{path}: line {index}.target_kl")
            if not math.isclose(target_kl, TARGET_KL, rel_tol=0.0, abs_tol=1e-12):
                raise AnalysisError(f"{path}: line {index}.target_kl drifted")
            trigger = record.get("trigger")
            if not isinstance(trigger, bool):
                raise AnalysisError(f"{path}: line {index}.trigger must be boolean")
            updates = _int(record.get("updates"), context=f"{path}: line {index}.updates")
            if not 0 <= updates <= expected_updates:
                raise AnalysisError(f"{path}: line {index}.updates is outside [0, {expected_updates}]")
            terminal = _terminal_metrics(record, path, index)
            terminal_kl = terminal["approx_kl"]
            if trigger != (terminal_kl > TARGET_KL):
                raise AnalysisError(f"{path}: line {index}.trigger disagrees with terminal approx_kl")
            stop_kl_raw = record.get("stop_kl")
            stop_kl = None if stop_kl_raw is None else _finite(stop_kl_raw, context=f"{path}: line {index}.stop_kl")
            stop_fields = ("stop_epoch", "stop_minibatch", "stop_start", "stop_minibatch_start")
            if trigger:
                if stop_kl is None or any(record.get(field) is None for field in stop_fields):
                    raise AnalysisError(f"{path}: triggered line {index} lacks stop location")
                if not math.isclose(stop_kl, terminal_kl, rel_tol=1e-6, abs_tol=1e-6):
                    raise AnalysisError(f"{path}: line {index}.stop_kl disagrees with terminal KL")
            elif stop_kl is not None or any(record.get(field) is not None for field in stop_fields):
                raise AnalysisError(f"{path}: non-triggered line {index} contains a stop location")
            max_kl = _finite(record.get("max_approx_kl"), context=f"{path}: line {index}.max_approx_kl")
            if max_kl < terminal_kl:
                raise AnalysisError(f"{path}: line {index}.max_approx_kl is below terminal KL")
            points.append(
                KLPoint(
                    variant="C-KLFix",
                    training_seed=seed,
                    iteration=index,
                    global_step=expected_step,
                    terminal_approx_kl=terminal_kl,
                    terminal_old_approx_kl=terminal["old_approx_kl"],
                    terminal_clipfrac=terminal["clipfrac"],
                    terminal_pg_loss=terminal["pg_loss"],
                    terminal_v_loss=terminal["v_loss"],
                    terminal_entropy_loss=terminal["entropy_loss"],
                    trigger=trigger,
                    updates=updates,
                    stop_kl=stop_kl,
                    max_approx_kl=max_kl,
                    kl_source="kl_diagnostics.jsonl:terminal.approx_kl",
                    threshold_flag_source="diagnostic_trigger",
                )
            )
    return points


def _point_groups(points: Sequence[KLPoint]) -> dict[int, list[KLPoint]]:
    groups: dict[int, list[KLPoint]] = {seed: [] for seed in SEEDS}
    for point in points:
        if point.training_seed not in groups:
            raise AnalysisError(f"unexpected KL training seed {point.training_seed}")
        groups[point.training_seed].append(point)
    for seed, values in groups.items():
        if len(values) != NUM_ITERATIONS:
            raise AnalysisError(f"{values[0].variant if values else 'KL'} seed {seed} lacks 195 points")
        if [point.iteration for point in values] != list(range(1, NUM_ITERATIONS + 1)):
            raise AnalysisError(f"seed {seed} KL iteration sequence drifted")
    return groups


def _kl_row(variant: str, row_type: str, seed: int | str, points: Sequence[KLPoint]) -> dict[str, Any]:
    if not points:
        raise AnalysisError(f"cannot build empty KL row for {variant}/{row_type}")
    kl_values = [point.terminal_approx_kl for point in points]
    kl_stats = _stats(kl_values)
    old_values = [point.terminal_old_approx_kl for point in points if point.terminal_old_approx_kl is not None]
    clip_values = [point.terminal_clipfrac for point in points if point.terminal_clipfrac is not None]
    pg_values = [point.terminal_pg_loss for point in points if point.terminal_pg_loss is not None]
    v_values = [point.terminal_v_loss for point in points if point.terminal_v_loss is not None]
    entropy_values = [point.terminal_entropy_loss for point in points if point.terminal_entropy_loss is not None]
    updates = [float(point.updates) for point in points if point.updates is not None]
    stop_values = [point.stop_kl for point in points if point.stop_kl is not None]
    max_values = [point.max_approx_kl for point in points if point.max_approx_kl is not None]
    row: dict[str, Any] = {
        "variant": variant,
        "row_type": row_type,
        "training_seed": seed,
        "n_points": len(points),
        "target_kl": TARGET_KL,
        "terminal_approx_kl_mean": kl_stats["mean"],
        "terminal_approx_kl_median": kl_stats["median"],
        "terminal_approx_kl_p05": kl_stats["p05"],
        "terminal_approx_kl_p95": kl_stats["p95"],
        "terminal_approx_kl_max": kl_stats["max"],
        "target_kl_exceeded_count": sum(point.trigger for point in points),
        "target_kl_exceeded_rate": statistics.fmean(point.trigger for point in points),
        "updates_mean": None,
        "updates_median": None,
        "updates_p05": None,
        "updates_p95": None,
        "updates_min": None,
        "updates_max": None,
        "stop_kl_mean": None,
        "stop_kl_median": None,
        "stop_kl_p95": None,
        "max_approx_kl_max": None,
        "terminal_old_approx_kl_mean": statistics.fmean(old_values) if old_values else None,
        "terminal_clipfrac_mean": statistics.fmean(clip_values) if clip_values else None,
        "terminal_pg_loss_mean": statistics.fmean(pg_values) if pg_values else None,
        "terminal_v_loss_mean": statistics.fmean(v_values) if v_values else None,
        "terminal_entropy_loss_mean": statistics.fmean(entropy_values) if entropy_values else None,
        "kl_source": points[0].kl_source,
        "threshold_flag_source": points[0].threshold_flag_source,
    }
    if updates:
        update_stats = _stats(updates)
        row.update(
            {
                "updates_mean": update_stats["mean"],
                "updates_median": update_stats["median"],
                "updates_p05": update_stats["p05"],
                "updates_p95": update_stats["p95"],
                "updates_min": min(updates),
                "updates_max": max(updates),
            }
        )
    if stop_values:
        stop_stats = _stats(stop_values)
        row.update(
            {
                "stop_kl_mean": stop_stats["mean"],
                "stop_kl_median": stop_stats["median"],
                "stop_kl_p95": stop_stats["p95"],
            }
        )
    if max_values:
        row["max_approx_kl_max"] = max(max_values)
    return row


def kl_summary_rows(points: Sequence[KLPoint]) -> list[dict[str, Any]]:
    if len(points) != NUM_ITERATIONS * len(SEEDS):
        raise AnalysisError(f"KL summary requires exactly {NUM_ITERATIONS * len(SEEDS)} points")
    groups = _point_groups(points)
    variant = points[0].variant
    rows = [_kl_row(variant, "seed", seed, groups[seed]) for seed in SEEDS]
    rows.append(_kl_row(variant, "pooled", "", points))
    seed_rows = {int(row["training_seed"]): row for row in rows[:3]}
    mean_row: dict[str, Any] = {field: "" for field in KL_SUMMARY_FIELDS}
    std_row: dict[str, Any] = {field: "" for field in KL_SUMMARY_FIELDS}
    mean_row.update({"variant": variant, "row_type": "seed_mean", "training_seed": "", "n_points": NUM_ITERATIONS})
    std_row.update({"variant": variant, "row_type": "seed_sample_std", "training_seed": "", "n_points": ""})
    numeric_fields = [field for field in KL_SUMMARY_FIELDS if field not in {"variant", "row_type", "training_seed", "n_points", "kl_source", "threshold_flag_source"}]
    for field in numeric_fields:
        values = [row[field] for row in seed_rows.values() if row[field] is not None]
        if len(values) == len(SEEDS):
            mean_row[field] = statistics.mean(values)
            std_row[field] = _sample_std(values)
    mean_row["kl_source"] = rows[0]["kl_source"]
    mean_row["threshold_flag_source"] = rows[0]["threshold_flag_source"]
    std_row["kl_source"] = rows[0]["kl_source"]
    std_row["threshold_flag_source"] = rows[0]["threshold_flag_source"]
    return rows + [mean_row, std_row]


def _comparison_eval_rows(records: Sequence[EvalRecord], kl_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    eval_rows = evaluation_rows(records)
    kl_by_key = {(str(row["row_type"]), str(row.get("training_seed", ""))): row for row in kl_rows}
    result: list[dict[str, Any]] = []
    for row in eval_rows:
        row_type = str(row["row_type"])
        if row_type == "seed":
            key = ("seed", str(row.get("training_seed", "")))
        elif row_type == "mean":
            key = ("seed_mean", "")
        elif row_type == "sample_std":
            key = ("seed_sample_std", "")
        else:
            raise AnalysisError(f"unknown evaluation row type {row_type!r}")
        kl_row = kl_by_key.get(key)
        if kl_row is None:
            raise AnalysisError(f"missing KL row for comparison key {key}")
        merged = {field: "" for field in COMPARISON_FIELDS}
        for field in ("variant", "row_type", "training_seed", "episodes", "success_once", "success_at_end", "successes_at_end", "mean_return", "mean_reward", "episode_len"):
            merged[field] = row.get(field, "")
        mapping = {
            "kl_points": "n_points",
            "target_kl": "target_kl",
            "terminal_approx_kl_mean": "terminal_approx_kl_mean",
            "terminal_approx_kl_median": "terminal_approx_kl_median",
            "terminal_approx_kl_p95": "terminal_approx_kl_p95",
            "terminal_approx_kl_max": "terminal_approx_kl_max",
            "target_kl_exceeded_count": "target_kl_exceeded_count",
            "target_kl_exceeded_rate": "target_kl_exceeded_rate",
            "updates_mean": "updates_mean",
            "updates_median": "updates_median",
            "updates_p05": "updates_p05",
            "updates_p95": "updates_p95",
            "updates_min": "updates_min",
            "updates_max": "updates_max",
            "stop_kl_mean": "stop_kl_mean",
            "stop_kl_median": "stop_kl_median",
            "stop_kl_p95": "stop_kl_p95",
            "max_approx_kl_max": "max_approx_kl_max",
            "kl_source": "kl_source",
            "threshold_flag_source": "threshold_flag_source",
        }
        for output_field, source_field in mapping.items():
            merged[output_field] = kl_row.get(source_field, "")
        result.append(merged)
    return result


def _manifest(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise AnalysisError(f"missing run manifest: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"cannot parse run manifest {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise AnalysisError(f"run manifest must be an object: {path}")
    return payload


def _validate_manifest(root: Path, variant: str, seed: int) -> Mapping[str, Any]:
    run_dir = root / "runs" / VARIANT_CONFIG[variant]["run_name"].format(seed=seed)
    payload = _manifest(run_dir / "run_config.json")
    expected_schema = {
        "B": "experiment-b-run-manifest-v1",
        "C": "experiment-c-run-manifest-v1",
        "C-KLFix": "experiment-c-klfix-run-manifest-v1",
    }[variant]
    if payload.get("schema") != expected_schema:
        raise AnalysisError(f"{run_dir}: unexpected manifest schema")
    config = payload.get("config")
    if not isinstance(config, Mapping):
        raise AnalysisError(f"{run_dir}: manifest lacks config")
    expected = {
        "mode": "train",
        "seed": seed,
        "checkpoint": None,
        "num_envs": 1024,
        "num_iterations": NUM_ITERATIONS,
        "batch_size": BATCH_SIZE,
        "actual_timesteps": ACTUAL_TIMESTEPS,
        "target_kl": TARGET_KL,
    }
    if variant != "B":
        expected["resume"] = False
    for key, expected_value in expected.items():
        actual = config.get(key)
        if isinstance(expected_value, float):
            if actual is None or not math.isclose(float(actual), expected_value, rel_tol=0.0, abs_tol=1e-12):
                raise AnalysisError(f"{run_dir}: config.{key} drifted")
        elif actual != expected_value:
            raise AnalysisError(f"{run_dir}: config.{key}={actual!r}, expected {expected_value!r}")
    if Path(str(config.get("run_dir", ""))).resolve() != run_dir.resolve():
        raise AnalysisError(f"{run_dir}: config.run_dir does not name the run")
    script = payload.get("script")
    if not isinstance(script, Mapping) or not script.get("path") or not script.get("sha256"):
        raise AnalysisError(f"{run_dir}: manifest lacks script provenance")
    script_path = Path(str(script["path"])).resolve()
    actual_hash = _sha256(script_path)
    if actual_hash != script["sha256"]:
        raise AnalysisError(f"{run_dir}: trainer script hash disagrees with manifest")
    return payload


def _validate_candidate_sidecars(root: Path, seed: int) -> dict[str, Any]:
    run_dir = root / "runs" / VARIANT_CONFIG["C-KLFix"]["run_name"].format(seed=seed)
    checkpoint = run_dir / "final_ckpt.pt"
    sidecar = run_dir / "final_ckpt.pt.state.pt"
    training_state = run_dir / "training_state.pt"
    files: dict[str, Any] = {}
    for label, path in (("final_checkpoint", checkpoint), ("final_sidecar", sidecar), ("training_state", training_state)):
        if not path.is_file() or path.stat().st_size == 0:
            raise AnalysisError(f"{run_dir}: missing or empty {label}")
        files[label] = {"path": str(path.resolve()), "sha256": _sha256(path), "bytes": path.stat().st_size}
    try:
        import torch
    except ImportError as exc:
        raise AnalysisError("PyTorch is required to validate C-KLFix training-state sidecars") from exc
    for label, path in (("final_sidecar", sidecar), ("training_state", training_state)):
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, Mapping):
            raise AnalysisError(f"{path}: training state is not an object")
        if payload.get("iteration") != NUM_ITERATIONS or payload.get("global_step") != ACTUAL_TIMESTEPS:
            raise AnalysisError(f"{path}: state boundary is not the formal final boundary")
        files[label]["schema"] = payload.get("schema")
        files[label]["contract_sha256"] = payload.get("contract_sha256")
        files[label]["source_sha256"] = payload.get("source_sha256")
    return files


def _source_provenance(root: Path, manifests: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    source_records: dict[str, dict[str, Any]] = {}
    for variant, entries in manifests.items():
        for entry in entries:
            source = entry.get("source")
            if not isinstance(source, Mapping):
                raise AnalysisError(f"{variant}: manifest lacks source provenance")
            root_value = source.get("resolved_source_root") or source.get("source_root")
            files = source.get("files")
            if not root_value or not isinstance(files, Mapping):
                raise AnalysisError(f"{variant}: source provenance is incomplete")
            source_root = Path(str(root_value)).resolve()
            for relative, expected_hash in files.items():
                path = source_root / str(relative)
                actual_hash = _sha256(path)
                if actual_hash != expected_hash:
                    raise AnalysisError(f"frozen source hash drifted: {path}")
                key = str(relative)
                prior = source_records.setdefault(key, {"path": str(path), "sha256": actual_hash, "variants": []})
                if prior["sha256"] != actual_hash:
                    raise AnalysisError(f"source hash differs across manifests: {relative}")
                if variant not in prior["variants"]:
                    prior["variants"].append(variant)
    return source_records


def _script_provenance(root: Path) -> dict[str, Any]:
    relative_paths = {
        "B_trainer": VARIANT_CONFIG["B"]["trainer"],
        "B_evaluator": VARIANT_CONFIG["B"]["evaluator"],
        "B_summarizer": VARIANT_CONFIG["B"]["summarizer"],
        "C_trainer": VARIANT_CONFIG["C"]["trainer"],
        "C_evaluator": VARIANT_CONFIG["C"]["evaluator"],
        "C_summarizer": VARIANT_CONFIG["C"]["summarizer"],
        "C_KLFix_trainer": VARIANT_CONFIG["C-KLFix"]["trainer"],
        "C_KLFix_evaluator": VARIANT_CONFIG["C-KLFix"]["evaluator"],
        "C_KLFix_summarizer": VARIANT_CONFIG["C-KLFix"]["summarizer"],
        "analyzer": "scripts/analyze_experiment_c_klfix.py",
    }
    result: dict[str, Any] = {}
    for label, relative in relative_paths.items():
        path = _path(relative, root).resolve()
        result[label] = {"path": str(path), "sha256": _sha256(path), "bytes": path.stat().st_size}
    return result


def _artifact_record(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": _sha256(path), "bytes": path.stat().st_size}


def _git_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _csv_bytes(fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> bytes:
    from io import StringIO

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fields), extrasaction="raise", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: "" if row.get(field) is None else row.get(field, "") for field in fields})
    return buffer.getvalue().encode("utf-8")


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _atomic_bundle(output_dir: Path, files: Mapping[str, bytes]) -> None:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary: list[tuple[Path, Path]] = []
    try:
        for name, data in files.items():
            destination = output_dir / name
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=output_dir, prefix=f".{destination.name}.", suffix=".tmp", delete=False
            ) as handle:
                temp_path = Path(handle.name)
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.append((temp_path, destination))
        for temp_path, destination in temporary:
            os.replace(temp_path, destination)
        directory_fd = os.open(str(output_dir), os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        for temp_path, _ in temporary:
            if temp_path.exists():
                temp_path.unlink()


def analyze(root: Path = PROJECT_ROOT, output_dir: Path | None = None) -> dict[str, Any]:
    root = root.resolve()
    output_dir = (output_dir or (root / "results" / "experiment_c_klfix")).resolve()

    manifests: dict[str, list[Mapping[str, Any]]] = {variant: [] for variant in VARIANT_CONFIG}
    for variant in VARIANT_CONFIG:
        for seed in SEEDS:
            manifests[variant].append(_validate_manifest(root, variant, seed))

    eval_records = {variant: load_evaluations(root, variant) for variant in VARIANT_CONFIG}
    summary_paths = {
        variant: _path(VARIANT_CONFIG[variant]["summary"], root) for variant in VARIANT_CONFIG
    }
    summary_rows = {
        variant: validate_summary_csv(summary_paths[variant], eval_records[variant])
        for variant in VARIANT_CONFIG
    }

    b_points = load_tb_points(root, "B")
    c_points = load_tb_points(root, "C")
    candidate_diag_points = load_candidate_diagnostics(root)
    candidate_tb_points = load_tb_points(root, "C-KLFix")
    candidate_diag_by_key = {(p.training_seed, p.iteration): p for p in candidate_diag_points}
    for point in candidate_tb_points:
        diagnostic = candidate_diag_by_key[(point.training_seed, point.iteration)]
        if not math.isclose(point.terminal_approx_kl, diagnostic.terminal_approx_kl, rel_tol=1e-6, abs_tol=1e-6):
            raise AnalysisError(
                f"C-KLFix TensorBoard approx_kl disagrees with JSONL at seed={point.training_seed}, "
                f"iteration={point.iteration}"
            )

    kl_points_by_variant = {"B": b_points, "C": c_points, "C-KLFix": candidate_diag_points}
    kl_rows = {variant: kl_summary_rows(points) for variant, points in kl_points_by_variant.items()}
    comparison_rows: list[dict[str, Any]] = []
    for variant in ("B", "C", "C-KLFix"):
        comparison_rows.extend(_comparison_eval_rows(eval_records[variant], kl_rows[variant]))

    all_manifests_json = {variant: [_jsonable(entry) for entry in entries] for variant, entries in manifests.items()}
    artifact_files: dict[str, Any] = {}
    sidecar_files: dict[str, Any] = {}
    for variant in VARIANT_CONFIG:
        for seed in SEEDS:
            run_dir = root / "runs" / VARIANT_CONFIG[variant]["run_name"].format(seed=seed)
            for name in ("run_config.json", "events.out.tfevents.*"):
                if "*" in name:
                    matches = sorted(run_dir.glob(name))
                    if len(matches) != 1:
                        raise AnalysisError(f"{run_dir}: expected one event file for artifact hashing")
                    artifact_files[f"{variant}/seed{seed}/{matches[0].name}"] = _artifact_record(matches[0])
                else:
                    artifact_files[f"{variant}/seed{seed}/{name}"] = _artifact_record(run_dir / name)
            artifact_files[f"{variant}/seed{seed}/final_ckpt.pt"] = _artifact_record(run_dir / "final_ckpt.pt")
            if variant in ("C", "C-KLFix"):
                for name in ("final_ckpt.pt.state.pt", "training_state.pt"):
                    artifact_files[f"{variant}/seed{seed}/{name}"] = _artifact_record(run_dir / name)
            if variant == "C-KLFix":
                artifact_files[f"{variant}/seed{seed}/kl_diagnostics.jsonl"] = _artifact_record(run_dir / "kl_diagnostics.jsonl")
                sidecar_files[f"{variant}/seed{seed}"] = _validate_candidate_sidecars(root, seed)
    for variant in VARIANT_CONFIG:
        evaluation_dir = _path(VARIANT_CONFIG[variant]["evaluation_dir"], root)
        for seed in SEEDS:
            path = evaluation_dir / f"seed{seed}.json"
            artifact_files[f"{variant}/evaluation/seed{seed}.json"] = _artifact_record(path)
        artifact_files[f"{variant}/summary"] = _artifact_record(summary_paths[variant])

    source_provenance = _source_provenance(root, manifests)
    scripts = _script_provenance(root)
    manifest = {
        "schema": "experiment-c-klfix-analysis-v1",
        "analysis": {
            "root": str(root),
            "git_commit": _git_commit(root),
            "seeds": list(SEEDS),
            "num_iterations": NUM_ITERATIONS,
            "batch_size": BATCH_SIZE,
            "actual_timesteps": ACTUAL_TIMESTEPS,
            "target_kl": TARGET_KL,
            "event_tag": "losses/approx_kl",
            "expected_update_steps": EXPECTED_UPDATE_STEPS,
            "pooled_point_count": NUM_ITERATIONS * len(SEEDS),
            "threshold_semantics": {
                "B": "inferred terminal approx_kl > target_kl; stop/update fields unavailable",
                "C": "inferred terminal approx_kl > target_kl; stop/update fields unavailable",
                "C-KLFix": "direct diagnostic trigger; updates count real optimizer steps",
            },
        },
        "manifests": all_manifests_json,
        "evaluation_configs": {
            variant: [_jsonable(record.payload["config"]) for record in records]
            for variant, records in eval_records.items()
        },
        "source_files": source_provenance,
        "scripts": scripts,
        "sidecars": sidecar_files,
        "artifacts": artifact_files,
        "outputs": {
            "kl_summary_csv": str((output_dir / "kl_summary.csv").resolve()),
            "kl_summary_json": str((output_dir / "kl_summary.json").resolve()),
            "comparison_csv": str((output_dir / "b_c_c_klfix_comparison.csv").resolve()),
            "comparison_json": str((output_dir / "b_c_c_klfix_comparison.json").resolve()),
            "artifact_manifest": str((output_dir / "artifact_manifest.json").resolve()),
        },
    }
    seed_difference_fields = (
        "terminal_approx_kl_mean",
        "terminal_approx_kl_median",
        "terminal_approx_kl_p95",
        "terminal_approx_kl_max",
        "target_kl_exceeded_rate",
        "updates_mean",
    )
    seed_differences: dict[str, Any] = {}
    for variant, rows in kl_rows.items():
        seed_rows = [row for row in rows if row["row_type"] == "seed"]
        seed_differences[variant] = {
            field: {
                "seed_values": {str(row["training_seed"]): row[field] for row in seed_rows},
                "max_minus_min": (
                    max(float(row[field]) for row in seed_rows if row[field] is not None)
                    - min(float(row[field]) for row in seed_rows if row[field] is not None)
                    if all(row[field] is not None for row in seed_rows)
                    else None
                ),
            }
            for field in seed_difference_fields
        }
    kl_json = {
        "schema": "experiment-c-klfix-kl-summary-v1",
        "target_kl": TARGET_KL,
        "variants": {variant: rows for variant, rows in kl_rows.items()},
        "seed_differences": seed_differences,
    }
    comparison_json = {
        "schema": "experiment-c-klfix-b-c-comparison-v1",
        "evaluation_metric_source": "raw evaluator JSON samples, checked against summaries",
        "kl_summary_source": "frozen TensorBoard terminal approx_kl or direct C-KLFix JSONL",
        "rows": comparison_rows,
    }
    output_files = {
        "kl_summary.csv": _csv_bytes(KL_SUMMARY_FIELDS, [row for rows in kl_rows.values() for row in rows]),
        "kl_summary.json": _json_bytes(kl_json),
        "b_c_c_klfix_comparison.csv": _csv_bytes(COMPARISON_FIELDS, comparison_rows),
        "b_c_c_klfix_comparison.json": _json_bytes(comparison_json),
        "artifact_manifest.json": _json_bytes(manifest),
    }
    _atomic_bundle(output_dir, output_files)
    return {
        "output_dir": str(output_dir),
        "point_counts": {variant: len(points) for variant, points in kl_points_by_variant.items()},
        "evaluation_counts": {variant: len(records) for variant, records in eval_records.items()},
        "summary_paths": {variant: str(path) for variant, path in summary_paths.items()},
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate complete formal B/C/C-KLFix artifacts and atomically write "
            "KL summaries, comparison tables, and provenance hashes."
        )
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: results/experiment_c_klfix under project root).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = analyze(args.project_root, args.output_dir)
    except AnalysisError as exc:
        print(f"analysis_failed={exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
