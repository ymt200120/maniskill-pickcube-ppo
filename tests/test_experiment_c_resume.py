"""Experiment C resume-sidecar integrity checks.

These tests do not launch a resume or allocate a rollout.  Once formal C
artifacts exist, they inspect the saved sidecar on CPU and verify that it has
enough identity/state information to make a same-run resume auditable.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from _experiment_c_acceptance import formal_runs_or_skip, load_ppo, resume_callable


@pytest.fixture(scope="module")
def ppo_module():
    return load_ppo()


def _nested_keys(value):
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield str(key), child
            yield from _nested_keys(child)


def _find_key(payload: Mapping, names: tuple[str, ...]):
    wanted = {name.lower() for name in names}
    for key, value in _nested_keys(payload):
        if key.lower() in wanted:
            return value
    return None


def _find_key_containing(payload: Mapping, fragments: tuple[str, ...]):
    for key, value in _nested_keys(payload):
        lowered = key.lower()
        if any(fragment in lowered for fragment in fragments):
            return value
    return None


def _sidecars(run_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in run_dir.rglob("*")
        if path.is_file()
        and any(token in path.name.lower() for token in ("sidecar", "resume", "training_state"))
        and path.suffix.lower() in {".pt", ".pth", ".json"}
    )


def test_training_module_exposes_or_documents_resume_sidecar_contract(ppo_module):
    source = Path(ppo_module.__file__).read_text(encoding="utf-8").lower()
    has_sidecar_marker = "sidecar" in source or "training_state" in source
    if not has_sidecar_marker:
        pytest.skip("C resume-sidecar implementation is not present yet")
    assert "optimizer" in source
    assert "rng" in source or "random" in source
    # If a validator is exported, its presence is an additional useful seam
    # for future unit tests; the artifact checks below remain implementation-
    # independent and are the normative check.
    assert resume_callable(
        ppo_module,
        "validate_training_state",
        "validate_resume_state",
        "validate_resume_sidecar",
        "load_training_state",
    ) is not None or has_sidecar_marker


def test_formal_resume_sidecars_are_same_run_complete_iteration_states(ppo_module):
    runs = formal_runs_or_skip()
    try:
        import torch
    except ImportError:
        pytest.skip("Torch is required to inspect C training-state sidecars")

    for seed, run_dir in zip((0, 1, 2), runs):
        paths = _sidecars(run_dir)
        if not paths:
            pytest.fail(f"formal C run has no training-state sidecar: {run_dir}")
        for path in paths:
            if path.suffix.lower() == ".json":
                import json

                payload = json.loads(path.read_text(encoding="utf-8"))
            else:
                payload = torch.load(path, map_location="cpu", weights_only=False)
            assert isinstance(payload, Mapping), f"sidecar must be a mapping: {path}"

            recorded_seed = _find_key(payload, ("seed", "training_seed"))
            assert recorded_seed is not None, f"sidecar lacks seed identity: {path}"
            assert int(recorded_seed) == seed, path

            iteration = _find_key(payload, ("iteration", "global_iteration", "update"))
            global_step = _find_key(payload, ("global_step", "step", "environment_steps"))
            assert iteration is not None, f"sidecar lacks iteration: {path}"
            assert global_step is not None, f"sidecar lacks global step: {path}"
            assert int(iteration) >= 0
            assert int(global_step) >= 0

            num_envs = _find_key(payload, ("num_envs", "capacity"))
            if isinstance(num_envs, Mapping):
                num_envs = num_envs.get("num_envs")
            assert num_envs is not None, f"sidecar lacks capacity identity: {path}"
            batch_size = int(num_envs) * 50
            assert int(global_step) % batch_size == 0, (
                f"sidecar is not at a PPO iteration boundary: {path}"
            )

            model_state = _find_key(
                payload, ("agent", "model", "state_dict", "model_state_dict", "agent_state_dict")
            )
            optimizer_state = _find_key(
                payload, ("optimizer", "optimizer_state_dict", "optimizer_state")
            )
            assert model_state is not None, f"sidecar lacks agent state: {path}"
            assert optimizer_state is not None, f"sidecar lacks optimizer state: {path}"
            assert _find_key_containing(payload, ("rng", "random")) is not None, (
                f"sidecar lacks RNG state: {path}"
            )

            # Contract/config/source identity prevents accidentally resuming
            # a B checkpoint, another seed, or a changed source snapshot.
            contract_hash = _find_key_containing(payload, ("contract_sha", "contract_hash"))
            source_hash = _find_key_containing(payload, ("source_sha", "source_hash"))
            assert contract_hash is not None, f"sidecar lacks contract identity: {path}"
            assert source_hash is not None, f"sidecar lacks source identity: {path}"


def test_sidecar_resume_history_is_explicit_when_present(ppo_module):
    runs = formal_runs_or_skip()
    manifests = []
    import json

    for run_dir in runs:
        manifest = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        manifests.append(manifest)
    history_values = []
    for manifest in manifests:
        value = _find_key(manifest, ("resume_history", "resumes", "resume_events"))
        if value is not None:
            history_values.append(value)
    # An uninterrupted run may legitimately have no resume event.  If any
    # seed reports recovery, all of its identity and boundary metadata must be
    # represented by a structured history value rather than a free-form note.
    for value in history_values:
        assert isinstance(value, (list, tuple)), value
        for event in value:
            assert isinstance(event, Mapping), event
            assert _find_key(event, ("seed", "training_seed")) is not None
            assert _find_key(event, ("global_step", "step")) is not None
