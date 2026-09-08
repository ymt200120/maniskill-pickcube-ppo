"""Read-only acceptance checks for completed Experiment C-KLFix artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections.abc import Mapping
from pathlib import Path

import pytest

from _experiment_c_acceptance import PROJECT_ROOT, read_json


SEEDS = (0, 1, 2)
CANDIDATE_RUN_GLOB = "runs/experiment_c_klfix_pickcube_s{seed}_*envs_10m"
CANDIDATE_RESULTS = PROJECT_ROOT / "results" / "experiment_c_klfix"
CANDIDATE_TRAINER = PROJECT_ROOT / "scripts" / "ppo_experiment_c_klfix.py"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _runs_or_skip() -> tuple[Path, ...]:
    matches = [sorted(PROJECT_ROOT.glob(CANDIDATE_RUN_GLOB.format(seed=seed))) for seed in SEEDS]
    if not any(matches):
        pytest.skip("C-KLFix formal artifacts are absent")
    assert all(len(paths) == 1 for paths in matches), matches
    return tuple(paths[0] for paths in matches)


def _summary_path() -> Path:
    canonical = CANDIDATE_RESULTS / "pickcube_experiment_c_klfix_summary.csv"
    if canonical.is_file():
        return canonical
    paths = sorted(CANDIDATE_RESULTS.glob("*summary.csv"))
    assert len(paths) == 1, f"expected one C-KLFix summary CSV, got {paths}"
    return paths[0]


def _diagnostic_records(run: Path, log_path: Path) -> list[Mapping]:
    """Find the candidate's 195 structured per-iteration diagnostics."""

    paths = sorted(
        path
        for root in (run, CANDIDATE_RESULTS)
        if root.exists()
        for path in root.rglob("*")
        if path.is_file() and "diagnostic" in path.name.lower()
    )
    sources = [(path, path.read_text(encoding="utf-8")) for path in paths]
    if log_path.is_file():
        sources.append((log_path, log_path.read_text(encoding="utf-8")))
    for _, text in sources:
        records: list[Mapping] = []
        try:
            payload = json.loads(text)
            if isinstance(payload, list):
                records = [record for record in payload if isinstance(record, Mapping)]
            elif isinstance(payload, Mapping):
                for key in ("records", "diagnostics", "iterations", "updates"):
                    value = payload.get(key)
                    if isinstance(value, list) and all(isinstance(record, Mapping) for record in value):
                        records = list(value)
                        break
        except json.JSONDecodeError:
            for line in text.splitlines():
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, Mapping) and (
                    "updates" in value or "optimizer_steps" in value
                ) and ("iteration" in value or "global_step" in value):
                    records.append(value)
        if len(records) == 195:
            return records
    return []


def _step_value(record: Mapping):
    for key in ("updates", "optimizer_steps", "optimizer_step_count"):
        if key in record:
            return record[key]
    return None


def test_completed_klfix_runs_have_hashes_boundaries_sidecars_and_no_smoke_names():
    runs = _runs_or_skip()
    assert CANDIDATE_TRAINER.is_file()
    trainer_hash = _sha256(CANDIDATE_TRAINER)
    for seed, run in zip(SEEDS, runs):
        assert "smoke" not in str(run).lower()
        manifest_path = run / "run_config.json"
        assert manifest_path.is_file()
        manifest = read_json(manifest_path)
        assert "klfix" in str(manifest.get("schema", "")).lower()
        assert manifest["config"]["mode"] == "train"
        config = manifest["config"]
        assert config["seed"] == seed
        assert config["checkpoint"] is None
        assert config["resume"] is False
        assert config["num_envs"] == 1024
        assert config["batch_size"] == 51_200
        assert config["num_iterations"] == 195
        assert config["actual_timesteps"] == 9_984_000
        assert "smoke" not in " ".join(manifest.get("command", [])).lower()
        assert Path(manifest["script"]["path"]).resolve() == CANDIDATE_TRAINER.resolve()
        assert manifest["script"]["sha256"] == trainer_hash

        checkpoint = run / "final_ckpt.pt"
        sidecar = run / "final_ckpt.pt.state.pt"
        assert checkpoint.is_file() and checkpoint.stat().st_size > 0
        assert sidecar.is_file() and sidecar.stat().st_size > 0
        torch = pytest.importorskip("torch")
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert isinstance(state_dict, dict) and state_dict
        assert all(torch.is_tensor(value) for value in state_dict.values())
        assert all(bool(torch.isfinite(value.float()).all()) for value in state_dict.values())
        sidecar_payload = torch.load(sidecar, map_location="cpu", weights_only=False)
        assert isinstance(sidecar_payload, Mapping)
        assert int(sidecar_payload["iteration"]) == 195
        assert int(sidecar_payload["global_step"]) == 9_984_000
        assert "optimizer" in sidecar_payload
        assert "rng" in sidecar_payload
        assert any("contract_sha" in str(key) for key in sidecar_payload)
        assert any("source_sha" in str(key) for key in sidecar_payload)


def test_each_klfix_seed_has_195_finite_diagnostics_and_continuous_tensorboard():
    runs = _runs_or_skip()
    accumulator_type = pytest.importorskip(
        "tensorboard.backend.event_processing.event_accumulator"
    ).EventAccumulator
    for run in runs:
        log_path = CANDIDATE_RESULTS / "logs" / f"seed{run.name.split('_s', 1)[1].split('_', 1)[0]}_train.log"
        records = _diagnostic_records(run, log_path)
        assert len(records) == 195, f"missing 195 structured diagnostics: {run}"
        for index, record in enumerate(records, start=1):
            if "iteration" in record:
                assert int(record["iteration"]) == index
            if "global_step" in record:
                assert int(record["global_step"]) == index * 51_200
            updates = _step_value(record)
            assert updates is not None and 0 <= int(updates) <= 256
            if "approx_kl" in record:
                assert math.isfinite(float(record["approx_kl"]))
            if "target_kl_exceeded" in record:
                assert isinstance(record["target_kl_exceeded"], bool)

        events = sorted(run.glob("events.out.tfevents.*"))
        assert events
        streams = [
            accumulator_type(str(path), size_guidance={"scalars": 0}, purge_orphaned_data=False).Reload()
            for path in events
        ]
        for stream in streams:
            for tag in stream.Tags().get("scalars", []):
                values = stream.Scalars(tag)
                assert values
                assert all(math.isfinite(float(event.value)) for event in values)
                assert all(b.step > a.step for a, b in zip(values, values[1:]))
        step_events = [event for stream in streams for event in stream.Scalars("time/step")]
        step_events.sort(key=lambda event: event.step)
        assert [event.step for event in step_events] == [index * 51_200 for index in range(1, 196)]


def test_klfix_raw_evaluations_and_summary_are_exact_and_recomputed():
    _runs_or_skip()
    evaluation_dir = CANDIDATE_RESULTS / "evaluations"
    payloads = []
    for seed in SEEDS:
        path = evaluation_dir / f"seed{seed}.json"
        assert path.is_file()
        payload = read_json(path)
        assert "klfix" in json.dumps(payload).lower() or "klfix" in str(payload.get("training_script", "")).lower()
        assert payload["experiment"] == "C-KLFix"
        assert payload["completed_episodes"] == 20
        # The evaluator records the trainer it was instructed to evaluate;
        # this is the actual provenance field in its JSON schema.
        assert Path(payload["training_script"]).resolve() == CANDIDATE_TRAINER.resolve()
        for name, metric in payload["metrics"].items():
            samples = metric["samples"]
            assert len(samples) == 20
            assert all(math.isfinite(float(value)) for value in samples)
            assert math.isclose(float(metric["mean"]), statistics.mean(samples), rel_tol=1e-6, abs_tol=1e-6)
        payloads.append(payload)

    summary = _summary_path()
    with summary.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["training_seed"] for row in rows] == ["0", "1", "2", "mean", "sample_std"]
    columns = {
        "success_once": "success_once",
        "success_at_end": "success_at_end",
        "return": "mean_return",
        "reward": "mean_reward",
        "episode_len": "episode_len",
    }
    for seed, payload in zip(SEEDS, payloads):
        row = rows[seed]
        for metric, column in columns.items():
            expected = statistics.mean(payload["metrics"][metric]["samples"])
            assert math.isclose(float(row[column]), expected, rel_tol=1e-6, abs_tol=1e-6)
    for metric, column in columns.items():
        values = [statistics.mean(payload["metrics"][metric]["samples"]) for payload in payloads]
        assert math.isclose(float(rows[3][column]), statistics.mean(values), rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(float(rows[4][column]), statistics.stdev(values), rel_tol=1e-6, abs_tol=1e-6)


def test_klfix_artifact_roots_contain_no_smoke_files():
    runs = _runs_or_skip()
    for root in (*runs, CANDIDATE_RESULTS):
        for path in root.rglob("*"):
            assert "smoke" not in path.name.lower(), path
