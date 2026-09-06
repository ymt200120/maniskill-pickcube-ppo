"""Small, read-only helpers shared by the Experiment B acceptance tests.

The helpers deliberately load the scripts as modules instead of invoking any
CLI entrypoint.  In particular, none of the acceptance tests creates a
Gymnasium environment or starts a training/evaluation process.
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
FORMAL_RUNS = tuple(
    PROJECT_ROOT / "runs" / f"experiment_b_pickcube_s{seed}_1024envs_10m"
    for seed in FORMAL_SEEDS
)
EVALUATION_DIR = PROJECT_ROOT / "results" / "experiment_b" / "evaluations"
SUMMARY_PATH = PROJECT_ROOT / "results" / "experiment_b" / "pickcube_experiment_b_summary.csv"

_MODULE_CACHE: dict[Path, Any] = {}


def load_script(relative_path: str, cache_name: str) -> Any:
    """Import one repository script exactly once without running its CLI."""

    path = (PROJECT_ROOT / relative_path).resolve()
    if path in _MODULE_CACHE:
        return _MODULE_CACHE[path]
    spec = importlib.util.spec_from_file_location(cache_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import test target {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[cache_name] = module
    spec.loader.exec_module(module)
    _MODULE_CACHE[path] = module
    return module


def load_ppo() -> Any:
    return load_script("scripts/ppo_experiment_b.py", "_acceptance_experiment_b_ppo")


def load_evaluator() -> Any:
    return load_script(
        "scripts/evaluate_experiment_b.py", "_acceptance_experiment_b_evaluator"
    )


def load_summary() -> Any:
    return load_script(
        "scripts/summarize_experiment_b.py", "_acceptance_experiment_b_summary"
    )


def require_runtime(ppo_module: Any):
    """Return CPU torch/Gymnasium or skip tests needing optional dependencies."""

    if not ppo_module.RUNTIME_DEPENDENCIES_AVAILABLE:
        pytest.skip("Gymnasium and Torch are optional Experiment B dependencies")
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


def formal_manifests() -> list[tuple[int, Path, dict[str, Any]]]:
    result = []
    for seed, run_dir in zip(FORMAL_SEEDS, FORMAL_RUNS):
        path = run_dir / "run_config.json"
        result.append((seed, path, read_json(path)))
    return result


def raw_evaluations() -> list[tuple[int, Path, dict[str, Any]]]:
    result = []
    for seed in FORMAL_SEEDS:
        path = EVALUATION_DIR / f"seed{seed}.json"
        result.append((seed, path, read_json(path)))
    return result
