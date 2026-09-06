"""Read-only completion and continuity checks for the three formal runs."""

import math
from pathlib import Path
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
UPDATE_STEPS = list(range(51_200, 9_984_001, 51_200))
EVALUATION_STEPS = list(range(0, 8_960_001, 1_280_000))

@pytest.fixture(scope="module", params=(0, 1, 2), ids=lambda seed: f"seed{seed}")
def formal_events(request):
    run = ROOT / "runs" / f"experiment_b_pickcube_s{request.param}_1024envs_10m"
    files = list(run.glob("events.out.tfevents.*"))
    assert len(files) == 1, "Formal run must contain its own single event stream"
    # Retain all data, including duplicates/orphans default UI behavior may hide.
    return EventAccumulator(str(files[0]), size_guidance={"scalars": 0}, purge_orphaned_data=False).Reload()

def test_all_scalar_events_are_finite_and_ordered(formal_events):
    tags = formal_events.Tags()["scalars"]
    assert tags
    for tag in tags:
        events = formal_events.Scalars(tag)
        assert events, tag
        assert all(math.isfinite(event.value) for event in events), tag
        assert all(b.step > a.step for a, b in zip(events, events[1:])), tag
        assert all(b.wall_time >= a.wall_time for a, b in zip(events, events[1:])), tag

@pytest.mark.parametrize("tag", ["losses/policy_loss", "losses/value_loss", "losses/entropy", "losses/approx_kl", "losses/explained_variance", "charts/learning_rate", "time/step"])
def test_every_update_is_recorded_through_actual_final_step(formal_events, tag):
    events = formal_events.Scalars(tag)
    assert [event.step for event in events] == UPDATE_STEPS
    if tag == "time/step":
        assert [event.value for event in events] == UPDATE_STEPS
    if tag == "charts/learning_rate":
        assert all(math.isclose(event.value, 3e-4, rel_tol=1e-6) for event in events)

@pytest.mark.parametrize("tag", ["eval/return", "eval/reward", "eval/success_once", "eval/success_at_end"])
def test_fixed_evaluation_schedule_includes_global_step_zero(formal_events, tag):
    assert [event.step for event in formal_events.Scalars(tag)] == EVALUATION_STEPS

@pytest.mark.parametrize("tag", ["train/return", "train/reward", "train/success_once"])
def test_training_episode_metrics_reach_completed_step(formal_events, tag):
    events = formal_events.Scalars(tag)
    assert events[0].step == 51_200
    assert events[-1].step == 9_984_000

def test_seed1_archive_is_temporally_separate_from_formal_restart():
    formal = ROOT / "runs" / "experiment_b_pickcube_s1_1024envs_10m"
    archive = ROOT / "runs" / "interrupted" / "experiment_b_pickcube_s1_1024envs_10m_interrupted_iter189"
    archived_files = list(archive.glob("events.out.tfevents.*"))
    formal_files = list(formal.glob("events.out.tfevents.*"))
    assert len(archived_files) == len(formal_files) == 1
    assert archived_files[0].resolve() != formal_files[0].resolve()
    old = EventAccumulator(str(archived_files[0]), size_guidance={"scalars": 0}, purge_orphaned_data=False).Reload()
    new = EventAccumulator(str(formal_files[0]), size_guidance={"scalars": 0}, purge_orphaned_data=False).Reload()
    assert old.Scalars("time/step")[-1].step < 9_984_000
    assert old.Scalars("time/step")[-1].wall_time < new.Scalars("eval/return")[0].wall_time
    assert new.Scalars("eval/return")[0].step == 0
    assert [event.step for event in new.Scalars("time/step")] == UPDATE_STEPS
