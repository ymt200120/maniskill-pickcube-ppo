#!/usr/bin/env python3
"""Verify the read-only Experiment C-KLFix preflight contract.

The checker intentionally has no training/evaluation entry point.  It compares
the frozen C trainer with the KLFix trainer, checks the immutable B/C source
hashes, validates the target-KL ordering in the candidate AST, and emits one
machine-readable result.  JSON is written to stdout unless ``--output`` is
explicitly supplied.
"""

from __future__ import annotations

import argparse
import ast
import copy
import dataclasses
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_C = PROJECT_ROOT / "scripts" / "ppo_experiment_c.py"
CANDIDATE_C = PROJECT_ROOT / "scripts" / "ppo_experiment_c_klfix.py"
BASELINE_B = PROJECT_ROOT / "scripts" / "ppo_experiment_b.py"

EXPECTED_B_SHA256 = "a9aecd67935737c9a5de8eceb27f5c6cce86e30552e4704e134db939114f10bd"
EXPECTED_C_SHA256 = "0362643587b41b9fba5d85bdc4e7f18e854c872a5a16720d60e1149d9f52fc87"

# These are the only source-level symbols whose identity/path/diagnostic role
# may differ between C and C-KLFix.  Model, observation, rollout, GAE, loss,
# and source-bootstrap symbols are intentionally not in this allowlist.
ALLOWED_CHANGED_SYMBOLS = {
    "CONTRACT_VERSION",
    "TRAINING_STATE_SCHEMA",
    "TRAINING_STATE_FILENAME",
    "LATEST_CHECKPOINT_FILENAME",
    "FINAL_CHECKPOINT_FILENAME",
    "PROTOCOL_CONTRACT",
    "_manifest_path",
    "_training_state_path",
    "_paired_state_path",
    "_candidate_state_paths",
    "_default_run_dir",
    "validate_experiment_config",
    "build_run_metadata",
    "build_training_state",
    "validate_training_state",
    "preflight_resume_run",
    "preflight_formal_run",
    "create_formal_run",
    "_namespace_to_config",
    "run_training",
    "run_smoke",
    "build_parser",
    "parse_args",
    "main",
    "_ppo_update",
}

# Candidate-only declarations must describe the algorithm identity or its
# structured diagnostics.  An unrelated declaration is source drift.
ALLOWED_ADDED_SYMBOLS = {
    "KL_FIX_ALGORITHM",
    "ALGORITHM_CONTRACT",
    "KL_ORDERING_CONTRACT",
    "KL_DIAGNOSTICS_SCHEMA",
    "KL_DIAGNOSTICS_FILENAME",
    "_kl_diagnostics_path",
    "_diagnostic_float",
    "_terminal_loss_metrics",
    "build_kl_diagnostic",
    "_read_kl_diagnostics",
    "validate_kl_diagnostics",
    "append_kl_diagnostic",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    """Convert dataclasses/numpy scalar-ish values into JSON-compatible data."""

    if dataclasses.is_dataclass(value):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(child) for child in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    # numpy dtypes and scalar wrappers used by the optional runtime.
    return str(value)


def _without_paths(value: Any, paths: set[tuple[str, ...]], prefix: tuple[str, ...] = ()) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_paths(child, paths, prefix + (str(key),))
            for key, child in value.items()
            if prefix + (str(key),) not in paths
        }
    if isinstance(value, list):
        return [_without_paths(child, paths, prefix) for child in value]
    return value


def _diff_values(left: Any, right: Any, path: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    if isinstance(left, dict) and isinstance(right, dict):
        diffs: list[dict[str, Any]] = []
        for key in sorted(set(left) | set(right)):
            child_path = path + (str(key),)
            if key not in left:
                diffs.append({"path": ".".join(child_path), "baseline": "<missing>", "candidate": right[key]})
            elif key not in right:
                diffs.append({"path": ".".join(child_path), "baseline": left[key], "candidate": "<missing>"})
            else:
                diffs.extend(_diff_values(left[key], right[key], child_path))
        return diffs
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return [{"path": ".".join(path), "baseline": left, "candidate": right}]
        diffs: list[dict[str, Any]] = []
        for index, (a, b) in enumerate(zip(left, right)):
            diffs.extend(_diff_values(a, b, path + (str(index),)))
        return diffs
    if left != right:
        return [{"path": ".".join(path), "baseline": left, "candidate": right}]
    return []


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _top_level_symbols(tree: ast.Module) -> dict[str, ast.AST]:
    symbols: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets: Iterable[ast.expr]
            if isinstance(node, ast.Assign):
                targets = node.targets
            else:
                targets = (node.target,)
            for target in targets:
                if isinstance(target, ast.Name):
                    symbols[target.id] = node
    return symbols


def _ast_dump(node: ast.AST) -> str:
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def _call_lines(node: ast.AST, attribute: str) -> list[int]:
    lines: list[int] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr == attribute:
            lines.append(child.lineno)
    return lines


def _target_kl_compare_lines(node: ast.AST) -> list[int]:
    lines: list[int] = []
    for child in ast.walk(node):
        if not isinstance(child, ast.Compare):
            continue
        text = ast.unparse(child)
        if "approx_kl" in text and "target_kl" in text and any(
            isinstance(op, (ast.Gt, ast.GtE)) for op in child.ops
        ):
            lines.append(child.lineno)
    return lines


def _update_increment_lines(node: ast.AST) -> list[int]:
    lines: list[int] = []
    for child in ast.walk(node):
        if (
            isinstance(child, ast.AugAssign)
            and isinstance(child.target, ast.Name)
            and child.target.id == "updates"
            and isinstance(child.op, ast.Add)
        ):
            lines.append(child.lineno)
    return lines


def _break_lines(node: ast.AST) -> list[int]:
    return [child.lineno for child in ast.walk(node) if isinstance(child, ast.Break)]


def _source_order(tree: ast.Module) -> dict[str, Any]:
    symbols = _top_level_symbols(tree)
    update = symbols.get("_ppo_update")
    if not isinstance(update, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return {"status": "fail", "error": "candidate lacks _ppo_update"}
    compare_lines = _target_kl_compare_lines(update)
    update_ops = {
        operation: _call_lines(update, operation)
        for operation in ("zero_grad", "backward", "clip_grad_norm_", "step")
    }
    all_update_lines = [line for lines in update_ops.values() for line in lines]
    increments = _update_increment_lines(update)
    breaks = _break_lines(update)
    errors: list[str] = []
    if not compare_lines:
        errors.append("_ppo_update has no strict approx_kl > target_kl comparison")
    if not all_update_lines:
        errors.append("_ppo_update has no optimizer operations")
    if compare_lines and all_update_lines and max(compare_lines) >= min(all_update_lines):
        errors.append("target-KL comparison is not entirely before optimizer operations")
    if compare_lines and breaks and min(breaks) >= min(all_update_lines):
        errors.append("target-KL stop break is not before optimizer operations")
    if not increments:
        errors.append("_ppo_update does not increment updates")
    elif update_ops["step"] and min(increments) <= max(update_ops["step"]):
        errors.append("updates is incremented before optimizer.step")
    return {
        "status": "pass" if not errors else "fail",
        "comparison_lines": compare_lines,
        "optimizer_operation_lines": update_ops,
        "update_increment_lines": increments,
        "break_lines": breaks,
        "errors": errors,
    }


def _diagnostics_wiring(tree: ast.Module) -> dict[str, Any]:
    """Require one per-iteration append and one post-loop continuity check."""

    symbols = _top_level_symbols(tree)
    run_training = symbols.get("run_training")
    if not isinstance(run_training, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return {"status": "fail", "errors": ["candidate lacks run_training"]}

    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(run_training):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    def call_name(call: ast.Call) -> str | None:
        if isinstance(call.func, ast.Name):
            return call.func.id
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
        return None

    append_calls = [
        node
        for node in ast.walk(run_training)
        if isinstance(node, ast.Call) and call_name(node) == "append_kl_diagnostic"
    ]
    validate_calls = [
        node
        for node in ast.walk(run_training)
        if isinstance(node, ast.Call) and call_name(node) == "validate_kl_diagnostics"
    ]
    iteration_loops = [
        node
        for node in ast.walk(run_training)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "iteration"
    ]
    errors: list[str] = []
    if len(iteration_loops) != 1:
        errors.append(f"expected exactly one main iteration loop, found {len(iteration_loops)}")
        main_loop = None
    else:
        main_loop = iteration_loops[0]

    nested_append = []
    if main_loop is not None:
        nested_append = [node for node in append_calls if node in ast.walk(main_loop)]
    if len(append_calls) != 1:
        errors.append(f"expected exactly one append_kl_diagnostic call, found {len(append_calls)}")
    if len(nested_append) != 1:
        errors.append("append_kl_diagnostic must be syntactically nested in the main iteration loop")
    elif not any(
        isinstance(node, ast.Call)
        and call_name(node) == "build_kl_diagnostic"
        for node in ast.walk(nested_append[0])
    ):
        errors.append("append_kl_diagnostic must append build_kl_diagnostic output")

    post_loop_validate = []
    if main_loop is not None:
        post_loop_validate = [node for node in validate_calls if node.lineno > main_loop.end_lineno]
    if not post_loop_validate:
        errors.append("final validate_kl_diagnostics call must occur after the iteration loop")

    return {
        "status": "pass" if not errors else "fail",
        "iteration_loop": None
        if main_loop is None
        else {"lineno": main_loop.lineno, "end_lineno": main_loop.end_lineno},
        "append_calls": [node.lineno for node in append_calls],
        "nested_append_calls": [node.lineno for node in nested_append],
        "validate_calls": [node.lineno for node in validate_calls],
        "post_loop_validate_calls": [node.lineno for node in post_loop_validate],
        "errors": errors,
    }


def _contract_comparison(baseline: Any, candidate: Any) -> dict[str, Any]:
    baseline_contract = _jsonable(copy.deepcopy(baseline.PROTOCOL_CONTRACT))
    candidate_contract = _jsonable(copy.deepcopy(candidate.PROTOCOL_CONTRACT))
    # Contract identity and the explicit algorithm declaration are the intended
    # differences.  Observation/action/capacity values must remain byte-equal.
    identity_paths = {("contract_version",)}
    baseline_normal = _without_paths(baseline_contract, identity_paths)
    candidate_normal = _without_paths(candidate_contract, identity_paths | {("algorithm",)})
    contract_diffs = _diff_values(baseline_normal, candidate_normal)
    algorithm = candidate_contract.get("algorithm")
    algorithm_errors: list[str] = []
    if not isinstance(algorithm, dict):
        algorithm_errors.append("candidate contract lacks an algorithm object")
    else:
        expected = {
            "target_kl_check_phase": "pre_optimizer_step",
            "target_kl_violation_action": "skip_minibatch_and_stop",
            "update_count": "real_optimizer_step",
        }
        algorithm_errors.extend(
            f"algorithm.{key}={algorithm.get(key)!r}, expected {value!r}"
            for key, value in expected.items()
            if algorithm.get(key) != value
        )
    defaults_diffs = _diff_values(
        _jsonable(baseline.PROTOCOL_DEFAULTS), _jsonable(candidate.PROTOCOL_DEFAULTS)
    )
    capacity_diffs = _diff_values(
        _jsonable(baseline.CAPACITY_MAP), _jsonable(candidate.CAPACITY_MAP)
    )
    source_diffs = _diff_values(
        _jsonable(baseline.SOURCE_FILE_SHA256), _jsonable(candidate.SOURCE_FILE_SHA256)
    )
    return {
        "status": "pass"
        if not (contract_diffs or defaults_diffs or capacity_diffs or source_diffs or algorithm_errors)
        else "fail",
        "allowed_differences": [
            {"path": "contract_version", "baseline": baseline_contract.get("contract_version"), "candidate": candidate_contract.get("contract_version")},
            {"path": "algorithm", "candidate": algorithm},
        ],
        "unexpected_differences": {
            "contract": contract_diffs,
            "protocol_defaults": defaults_diffs,
            "capacity_map": capacity_diffs,
            "source_file_hashes": source_diffs,
            "algorithm": algorithm_errors,
        },
    }


def _ast_comparison(baseline_tree: ast.Module, candidate_tree: ast.Module) -> dict[str, Any]:
    baseline = _top_level_symbols(baseline_tree)
    candidate = _top_level_symbols(candidate_tree)
    changed: list[dict[str, Any]] = []
    unexpected: list[dict[str, Any]] = []
    for name in sorted(set(baseline) | set(candidate)):
        if name not in baseline:
            record = {"symbol": name, "kind": "added"}
            changed.append(record)
            if name not in ALLOWED_ADDED_SYMBOLS:
                unexpected.append(record)
            continue
        if name not in candidate:
            record = {"symbol": name, "kind": "removed"}
            changed.append(record)
            unexpected.append(record)
            continue
        if _ast_dump(baseline[name]) != _ast_dump(candidate[name]):
            record = {"symbol": name, "kind": "changed"}
            changed.append(record)
            if name not in ALLOWED_CHANGED_SYMBOLS:
                unexpected.append(record)
    return {
        "status": "pass" if not unexpected else "fail",
        "changed_symbols": changed,
        "unexpected_changes": unexpected,
        "allowlisted_changed_symbols": sorted(ALLOWED_CHANGED_SYMBOLS),
        "allowlisted_added_symbols": sorted(ALLOWED_ADDED_SYMBOLS),
    }


def run_gate(
    baseline_path: Path = BASELINE_C,
    candidate_path: Path = CANDIDATE_C,
    baseline_b_path: Path = BASELINE_B,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema": "experiment-c-klfix-preflight-v1",
        "status": "fail",
        "baseline": {"path": str(baseline_path.resolve())},
        "candidate": {"path": str(candidate_path.resolve())},
        "source_hashes": {},
        "contract_comparison": {},
        "structured_source_diff": {},
        "kl_order": {},
        "diagnostics_wiring": {},
        "errors": [],
    }
    for label, path, expected in (
        ("B", baseline_b_path, EXPECTED_B_SHA256),
        ("C", baseline_path, EXPECTED_C_SHA256),
    ):
        if not path.is_file():
            result["errors"].append(f"missing baseline {label}: {path}")
            continue
        actual = sha256_file(path)
        result["source_hashes"][label] = {"actual": actual, "expected": expected, "match": actual == expected}
        if actual != expected:
            result["errors"].append(f"baseline {label} source hash changed")
    if not candidate_path.is_file():
        result["errors"].append(f"missing candidate trainer: {candidate_path}")
        return result
    result["source_hashes"]["candidate"] = {"actual": sha256_file(candidate_path)}
    try:
        baseline_tree = ast.parse(baseline_path.read_text(encoding="utf-8"), filename=str(baseline_path))
        candidate_tree = ast.parse(candidate_path.read_text(encoding="utf-8"), filename=str(candidate_path))
        result["structured_source_diff"] = _ast_comparison(baseline_tree, candidate_tree)
        result["kl_order"] = _source_order(candidate_tree)
        result["diagnostics_wiring"] = _diagnostics_wiring(candidate_tree)
        baseline_module = _load_module(baseline_path, "_verify_experiment_c_baseline")
        candidate_module = _load_module(candidate_path, "_verify_experiment_c_klfix_candidate")
        result["contract_comparison"] = _contract_comparison(baseline_module, candidate_module)
    except Exception as exc:  # fail closed, but preserve machine-readable output
        result["errors"].append(f"preflight exception: {type(exc).__name__}: {exc}")
    statuses = [
        result["structured_source_diff"].get("status"),
        result["kl_order"].get("status"),
        result["diagnostics_wiring"].get("status"),
        result["contract_comparison"].get("status"),
    ]
    result["status"] = "pass" if not result["errors"] and all(status == "pass" for status in statuses) else "fail"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE_C)
    parser.add_argument("--candidate", type=Path, default=CANDIDATE_C)
    parser.add_argument("--baseline-b", type=Path, default=BASELINE_B)
    parser.add_argument("--output", type=Path, help="write JSON here; stdout remains the default")
    args = parser.parse_args(argv)
    payload = run_gate(args.baseline, args.candidate, args.baseline_b)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    if args.output is None:
        sys.stdout.write(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    return 0 if payload["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
