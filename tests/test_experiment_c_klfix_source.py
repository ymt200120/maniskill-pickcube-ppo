"""Source-safe and machine-readable preflight checks for C-KLFix."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from _experiment_c_acceptance import PROJECT_ROOT


GATE_PATH = PROJECT_ROOT / "scripts" / "verify_experiment_c_klfix.py"
CANDIDATE_PATH = PROJECT_ROOT / "scripts" / "ppo_experiment_c_klfix.py"


def _gate_module():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("_test_verify_experiment_c_klfix", GATE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_baseline_b_and_c_hashes_are_pinned():
    gate = _gate_module()
    assert gate.sha256_file(PROJECT_ROOT / "scripts" / "ppo_experiment_b.py") == gate.EXPECTED_B_SHA256
    assert gate.sha256_file(PROJECT_ROOT / "scripts" / "ppo_experiment_c.py") == gate.EXPECTED_C_SHA256


def test_candidate_gate_emits_structured_json_and_fails_closed_when_absent(tmp_path):
    gate = _gate_module()
    output = tmp_path / "preflight.json"
    payload = gate.run_gate()
    assert payload["schema"] == "experiment-c-klfix-preflight-v1"
    assert payload["status"] in {"pass", "fail"}
    assert set(payload) >= {
        "schema",
        "status",
        "source_hashes",
        "contract_comparison",
        "structured_source_diff",
        "kl_order",
        "diagnostics_wiring",
        "errors",
    }
    if not CANDIDATE_PATH.is_file():
        assert payload["status"] == "fail"
        assert any("missing candidate" in message for message in payload["errors"])

    assert gate.main(["--output", str(output)]) == (0 if payload["status"] == "pass" else 1)
    serialized = json.loads(output.read_text(encoding="utf-8"))
    assert serialized == payload


@pytest.mark.skipif(not CANDIDATE_PATH.is_file(), reason="Experiment C-KLFix trainer is not present yet")
def test_candidate_source_gate_passes_with_only_allowed_differences():
    gate = _gate_module()
    payload = gate.run_gate()
    assert payload["status"] == "pass", json.dumps(payload, indent=2, sort_keys=True)
    assert payload["structured_source_diff"]["unexpected_changes"] == []
    assert payload["contract_comparison"]["unexpected_differences"] == {
        "contract": [],
        "protocol_defaults": [],
        "capacity_map": [],
        "source_file_hashes": [],
        "algorithm": [],
    }
    assert payload["kl_order"]["errors"] == []
    assert payload["diagnostics_wiring"]["errors"] == []
    assert len(payload["diagnostics_wiring"]["append_calls"]) == 1
    assert len(payload["diagnostics_wiring"]["nested_append_calls"]) == 1
    assert payload["diagnostics_wiring"]["post_loop_validate_calls"]


def test_gate_script_is_read_only_by_default():
    source = GATE_PATH.read_text(encoding="utf-8")
    assert "--output" in source
    assert "stdout" in source
    assert "run_smoke(" not in source
    assert "gym.make" not in source
