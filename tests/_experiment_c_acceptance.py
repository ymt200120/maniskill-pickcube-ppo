"""Read-only helpers shared by the Experiment C contract tests.

The C tests deliberately import the training/evaluation modules without
invoking a command-line entry point.  They use synthetic CPU tensors for the
policy contract.  Tests which inspect formal runs call ``formal_runs_or_skip``
so the pre-training contract suite remains useful before any expensive C run
has produced artifacts.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORMAL_SEEDS = (0, 1, 2)
EVALUATION_DIR = PROJECT_ROOT / "results" / "experiment_c" / "evaluations"
SUMMARY_PATH = PROJECT_ROOT / "results" / "experiment_c" / "pickcube_experiment_c_summary.csv"

_MODULE_CACHE: dict[Path, Any] = {}


def load_script(relative_path: str, cache_name: str) -> Any:
    """Import one repository script exactly once, without running its CLI."""

    path = (PROJECT_ROOT / relative_path).resolve()
    if path in _MODULE_CACHE:
        return _MODULE_CACHE[path]
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(cache_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import test target {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[cache_name] = module
    spec.loader.exec_module(module)
    _MODULE_CACHE[path] = module
    return module


def load_ppo() -> Any:
    return load_script("scripts/ppo_experiment_c.py", "_acceptance_experiment_c_ppo")


def load_evaluator() -> Any:
    return load_script(
        "scripts/evaluate_experiment_c.py", "_acceptance_experiment_c_evaluator"
    )


def load_summary() -> Any:
    return load_script(
        "scripts/summarize_experiment_c.py", "_acceptance_experiment_c_summary"
    )


def require_runtime(ppo_module: Any):
    """Return CPU Torch/Gymnasium or skip optional-runtime tests."""

    if not getattr(ppo_module, "RUNTIME_DEPENDENCIES_AVAILABLE", False):
        pytest.skip("Gymnasium and Torch are optional Experiment C dependencies")
    import gymnasium as gym
    import torch

    return torch, gym


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise AssertionError(f"Expected JSON object in {path}, got {type(payload).__name__}")
    return payload


def formal_runs_or_skip() -> tuple[Path, ...]:
    """Resolve exactly one selected-capacity run per seed, or skip pre-artifact."""

    runs: list[Path] = []
    for seed in FORMAL_SEEDS:
        matches = sorted(
            PROJECT_ROOT.glob(f"runs/experiment_c_pickcube_s{seed}_*envs_10m")
        )
        if not matches:
            pytest.skip(
                "Experiment C formal artifacts are absent; run training before artifact acceptance"
            )
        if len(matches) != 1:
            raise AssertionError(f"Expected one selected-capacity C run for seed {seed}, got {matches}")
        runs.append(matches[0])
    return tuple(runs)


def raw_evaluations_or_skip() -> list[tuple[int, Path, dict[str, Any]]]:
    """Load the three raw C results, skipping until all formal files exist."""

    paths = [EVALUATION_DIR / f"seed{seed}.json" for seed in FORMAL_SEEDS]
    if not all(path.is_file() for path in paths):
        pytest.skip(
            "Experiment C raw evaluator artifacts are absent; run formal evaluation first"
        )
    return [(seed, path, read_json(path)) for seed, path in zip(FORMAL_SEEDS, paths)]


def summary_path_or_skip() -> Path:
    if not SUMMARY_PATH.is_file():
        pytest.skip("Experiment C summary CSV is absent; run formal evaluation/summary first")
    return SUMMARY_PATH


def wrapper_class(ppo_module: Any):
    """Return the C wrapper while tolerating a descriptive class alias."""

    for name in (
        "ExperimentCObservationWrapper",
        "RGBDObservationWrapper",
        "RGBDStateObservationWrapper",
        "ExperimentBObservationWrapper",
    ):
        candidate = getattr(ppo_module, name, None)
        if candidate is not None:
            return candidate
    raise AttributeError("C training module exports no RGB-D observation wrapper")


def resume_callable(ppo_module: Any, *names: str):
    """Find an explicitly named sidecar helper, or return ``None``."""

    for name in names:
        candidate = getattr(ppo_module, name, None)
        if callable(candidate):
            return candidate
    return None
