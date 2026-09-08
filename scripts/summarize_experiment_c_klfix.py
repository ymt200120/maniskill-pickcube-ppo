"""Aggregate the three strict Experiment C-KLFix RGB-D evaluator results.

Each evaluator JSON is accepted only after it contains exactly twenty
completed episodes and twenty finite samples for every required metric.  This
module performs no GPU or environment work.  It recomputes all reported means
from raw samples, checks that the three C configurations agree, and replaces
the dedicated summary CSV atomically only after the complete result set is
valid.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVALUATION_DIR = PROJECT_ROOT / "results" / "experiment_c_klfix" / "evaluations"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "experiment_c_klfix" / "pickcube_experiment_c_klfix_summary.csv"
EXPERIMENT = "C-KLFix"
CONTRACT_VERSION = "experiment-c-klfix-pickcube-rgbd-state-v1"
ENV_ID = "PickCube-v1"
OBS_MODE = "rgb+depth"
NUM_EVAL_ENVS = 1
EVALUATION_SEED = 0
CAPTURE_VIDEO = False
RGB_SHAPE = (128, 128, 3)
RGB_DTYPE = "uint8"
DEPTH_SHAPE = (128, 128, 1)
DEPTH_DTYPE = "int16"
STATE_DIM = 9 + 9 + 7 + 3
TARGET_EPISODES = 20
SEEDS = (0, 1, 2)
REQUIRED_METRICS = ("success_once", "success_at_end", "return", "reward")
OPTIONAL_METRICS = ("episode_len",)

OUTPUT_FIELDNAMES = [
    "training_seed",
    "episodes",
    "success_once",
    "success_at_end",
    "successes_at_end",
    "mean_return",
    "mean_reward",
    "episode_len",
]


class SummaryError(RuntimeError):
    """A malformed, incomplete, or incompatible Experiment C-KLFix result set."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _finite_float(value: Any, *, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SummaryError(f"{context} must be a finite number, got {value!r}.")
    converted = float(value)
    if not math.isfinite(converted):
        raise SummaryError(f"{context} must be finite, got {value!r}.")
    return converted


def _default_input_paths(evaluation_dir: Path, seeds: Sequence[int] = SEEDS) -> list[Path]:
    return [evaluation_dir / f"seed{int(seed)}.json" for seed in seeds]


@dataclass(frozen=True)
class EvaluationRecord:
    """Validated evaluator output and the seed assigned to its input path."""

    training_seed: int
    path: Path
    payload: Mapping[str, Any]
    config_signature: str
    means: Mapping[str, float]
    samples: Mapping[str, tuple[float, ...]]

    @property
    def has_episode_len(self) -> bool:
        return "episode_len" in self.samples


def _validate_config(config: Mapping[str, Any], *, path: Path) -> None:
    """Validate fixed C identity fields without requiring runtime imports."""

    expected_fields = {
        "contract_version": CONTRACT_VERSION,
        "env_id": ENV_ID,
        "obs_mode": OBS_MODE,
        "num_eval_envs": NUM_EVAL_ENVS,
        "evaluation_seed": EVALUATION_SEED,
        "capture_video": CAPTURE_VIDEO,
    }
    for field, expected in expected_fields.items():
        if field in config and config[field] != expected:
            raise SummaryError(
                f"{path}: config.{field} must be {expected!r}, got {config[field]!r}."
            )

    # The minimal synthetic payloads used by pure summary tests need only the
    # core identity fields.  Formal evaluator output includes the complete
    # nested observation description, which is checked whenever present.
    observation = config.get("observation")
    if observation is None:
        return
    if not isinstance(observation, Mapping):
        raise SummaryError(f"{path}: config.observation must be an object.")
    if observation.get("keys") not in (None, ["rgb", "depth", "state"]):
        raise SummaryError(
            f"{path}: config.observation.keys must be ['rgb', 'depth', 'state']."
        )
    rgb = observation.get("rgb")
    if rgb is not None:
        if not isinstance(rgb, Mapping):
            raise SummaryError(f"{path}: config.observation.rgb must be an object.")
        expected_rgb = {
            "camera": "base_camera",
            "shape": list(RGB_SHAPE),
            "dtype": RGB_DTYPE,
        }
        for field, expected in expected_rgb.items():
            if rgb.get(field) != expected:
                raise SummaryError(
                    f"{path}: config.observation.rgb.{field} must be {expected!r}, "
                    f"got {rgb.get(field)!r}."
                )
    depth = observation.get("depth")
    if depth is not None:
        if not isinstance(depth, Mapping):
            raise SummaryError(f"{path}: config.observation.depth must be an object.")
        expected_depth = {
            "camera": "base_camera",
            "shape": list(DEPTH_SHAPE),
            "dtype": DEPTH_DTYPE,
        }
        for field, expected in expected_depth.items():
            if depth.get(field) != expected:
                raise SummaryError(
                    f"{path}: config.observation.depth.{field} must be {expected!r}, "
                    f"got {depth.get(field)!r}."
                )
    state = observation.get("state")
    if state is not None:
        if not isinstance(state, Mapping):
            raise SummaryError(f"{path}: config.observation.state must be an object.")
        if state.get("dim") != STATE_DIM:
            raise SummaryError(
                f"{path}: config.observation.state.dim must be {STATE_DIM}, "
                f"got {state.get('dim')!r}."
            )


def _validate_metric(
    metric_name: str,
    metric: Any,
    *,
    path: Path,
) -> tuple[float, tuple[float, ...]]:
    if not isinstance(metric, Mapping):
        raise SummaryError(
            f"{path}: metrics[{metric_name!r}] must be an object with samples and mean."
        )
    raw_samples = metric.get("samples")
    if isinstance(raw_samples, (str, bytes)) or not isinstance(raw_samples, Sequence):
        raise SummaryError(f"{path}: metrics[{metric_name!r}].samples must be a sequence.")
    if len(raw_samples) != TARGET_EPISODES:
        raise SummaryError(
            f"{path}: metrics[{metric_name!r}] has {len(raw_samples)} samples; "
            f"expected exactly {TARGET_EPISODES}."
        )
    samples = tuple(
        _finite_float(sample, context=f"{path}: metrics[{metric_name!r}].samples[{index}]")
        for index, sample in enumerate(raw_samples)
    )
    mean = _finite_float(metric.get("mean"), context=f"{path}: metrics[{metric_name!r}].mean")
    expected_mean = math.fsum(samples) / TARGET_EPISODES
    if not math.isclose(mean, expected_mean, rel_tol=1e-6, abs_tol=1e-6):
        raise SummaryError(
            f"{path}: metrics[{metric_name!r}].mean={mean!r} does not match its "
            f"twenty samples (expected {expected_mean!r})."
        )
    # Validate the evaluator-reported mean, but make the summary authoritative
    # from the raw episode samples so every aggregate is reproducible here.
    return expected_mean, samples


def load_evaluation(path: Path, training_seed: int) -> EvaluationRecord:
    """Read and strictly validate one C evaluator JSON without side effects."""

    path = path.expanduser().resolve()
    if not path.is_file():
        raise SummaryError(f"Missing Experiment C-KLFix evaluator result: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SummaryError(f"Cannot read valid JSON from {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise SummaryError(f"{path}: evaluator result must be a JSON object.")

    if payload.get("experiment") != EXPERIMENT:
        raise SummaryError(
            f"{path}: expected experiment={EXPERIMENT!r}, got {payload.get('experiment')!r}."
        )
    if payload.get("contract_version") != CONTRACT_VERSION:
        raise SummaryError(
            f"{path}: expected contract_version={CONTRACT_VERSION!r}, "
            f"got {payload.get('contract_version')!r}."
        )
    if isinstance(payload.get("training_seed"), bool) or payload.get("training_seed") != int(training_seed):
        raise SummaryError(
            f"{path}: training_seed must be exactly {int(training_seed)}, "
            f"got {payload.get('training_seed')!r}."
        )
    completed = payload.get("completed_episodes")
    if isinstance(completed, bool) or not isinstance(completed, int) or completed != TARGET_EPISODES:
        raise SummaryError(
            f"{path}: completed_episodes must be exactly {TARGET_EPISODES}, got {completed!r}."
        )

    config = payload.get("config")
    if not isinstance(config, Mapping):
        raise SummaryError(f"{path}: evaluator result has no object config.")
    _validate_config(config, path=path)

    # Top-level identity fields are duplicated for easy auditing; reject
    # mismatches rather than allowing a plausible-looking CSV row.
    for field, expected in (
        ("env_id", ENV_ID),
        ("evaluation_seed", EVALUATION_SEED),
    ):
        if field in payload and payload[field] != expected:
            raise SummaryError(
                f"{path}: {field} must be {expected!r}, got {payload[field]!r}."
            )

    metrics = payload.get("metrics")
    if not isinstance(metrics, Mapping):
        raise SummaryError(f"{path}: evaluator result has no object metrics.")
    means: dict[str, float] = {}
    samples: dict[str, tuple[float, ...]] = {}
    for metric_name in REQUIRED_METRICS + OPTIONAL_METRICS:
        if metric_name not in metrics:
            if metric_name in REQUIRED_METRICS:
                raise SummaryError(f"{path}: missing required metric {metric_name!r}.")
            continue
        means[metric_name], samples[metric_name] = _validate_metric(
            metric_name, metrics[metric_name], path=path
        )

    return EvaluationRecord(
        training_seed=int(training_seed),
        path=path,
        payload=payload,
        config_signature=_canonical_json(config),
        means=means,
        samples=samples,
    )


def load_evaluations(
    paths: Sequence[Path], seeds: Sequence[int] = SEEDS
) -> list[EvaluationRecord]:
    """Validate exactly three C results and their shared evaluator config."""

    if len(paths) != len(SEEDS) or len(seeds) != len(SEEDS):
        raise SummaryError(
            f"Experiment C-KLFix summary requires exactly three evaluator JSONs and seeds; "
            f"got {len(paths)} paths and {len(seeds)} seeds."
        )
    normalized_seeds = tuple(int(seed) for seed in seeds)
    if normalized_seeds != SEEDS:
        raise SummaryError(f"Experiment C-KLFix summary requires seeds {SEEDS}, got {normalized_seeds}.")
    normalized_paths = [Path(path).expanduser().resolve() for path in paths]
    if len(set(normalized_paths)) != len(normalized_paths):
        raise SummaryError("Experiment C-KLFix evaluator paths must be distinct.")

    records = [
        load_evaluation(path, seed)
        for path, seed in zip(normalized_paths, normalized_seeds)
    ]
    expected_signature = records[0].config_signature
    for record in records[1:]:
        if record.config_signature != expected_signature:
            raise SummaryError(
                "Experiment C-KLFix evaluator configs are incompatible: "
                f"{records[0].path} differs from {record.path}."
            )
    has_optional = [record.has_episode_len for record in records]
    if any(has_optional) and not all(has_optional):
        raise SummaryError(
            "Experiment C-KLFix evaluator metric schemas are incompatible: episode_len is "
            "present in only some seed results."
        )
    return records


def _per_seed_row(record: EvaluationRecord) -> dict[str, Any]:
    success_samples = record.samples["success_at_end"]
    return {
        "training_seed": record.training_seed,
        "episodes": TARGET_EPISODES,
        "success_once": record.means["success_once"],
        "success_at_end": record.means["success_at_end"],
        "successes_at_end": int(round(math.fsum(success_samples))),
        "mean_return": record.means["return"],
        "mean_reward": record.means["reward"],
        "episode_len": record.means.get("episode_len", ""),
    }


def summarize_records(records: Sequence[EvaluationRecord]) -> list[dict[str, Any]]:
    """Return per-seed, arithmetic mean, and sample-standard-deviation rows."""

    if len(records) != len(SEEDS):
        raise SummaryError(f"Expected three validated records, got {len(records)}.")
    rows = [_per_seed_row(record) for record in records]
    metric_columns = ["success_once", "success_at_end", "mean_return", "mean_reward"]
    if all(record.has_episode_len for record in records):
        metric_columns.append("episode_len")

    mean_row: dict[str, Any] = {
        "training_seed": "mean",
        "episodes": TARGET_EPISODES * len(records),
        "successes_at_end": sum(int(row["successes_at_end"]) for row in rows),
    }
    std_row: dict[str, Any] = {
        "training_seed": "sample_std",
        "episodes": "",
        "successes_at_end": "",
    }
    for column in metric_columns:
        values = [float(row[column]) for row in rows]
        mean_row[column] = statistics.mean(values)
        std_row[column] = statistics.stdev(values)
    if "episode_len" not in mean_row:
        mean_row["episode_len"] = ""
        std_row["episode_len"] = ""
    rows.extend([mean_row, std_row])
    return rows


def _write_atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Replace a summary only after complete CSV serialization."""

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
            writer = csv.DictWriter(temporary_file, fieldnames=OUTPUT_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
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
    return path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate exactly three Experiment C-KLFix RGB-D evaluator JSONs "
            "(seeds 0, 1, 2) into a dedicated CSV."
        )
    )
    parser.add_argument(
        "--evaluation-dir",
        type=Path,
        default=DEFAULT_EVALUATION_DIR,
        help="Directory containing seed0.json, seed1.json, and seed2.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Dedicated CSV output path (replaced atomically after validation).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs=3,
        default=list(SEEDS),
        metavar=("SEED0", "SEED1", "SEED2"),
        help="Required training seed order; must be 0 1 2.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        seeds = tuple(args.seeds)
        paths = _default_input_paths(args.evaluation_dir.expanduser().resolve(), seeds)
        records = load_evaluations(paths, seeds)
        rows = summarize_records(records)
        output_path = _write_atomic_csv(args.output, rows)
    except SummaryError as exc:
        print(f"summary_failed={exc}", file=sys.stderr)
        return 1
    print(f"records={len(records)}")
    print(f"completed_episodes_per_seed={TARGET_EPISODES}")
    print(f"output={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



