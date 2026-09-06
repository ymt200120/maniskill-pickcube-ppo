"""Read-only TensorBoard continuity checks for formal Experiment C runs."""

from __future__ import annotations

import math
import json

import pytest

from _experiment_c_acceptance import formal_runs_or_skip


@pytest.fixture(scope="module")
def formal_data():
    runs = formal_runs_or_skip()
    accumulator_type = pytest.importorskip(
        "tensorboard.backend.event_processing.event_accumulator"
    ).EventAccumulator
    result = []
    for run in runs:
        files = sorted(run.glob("events.out.tfevents.*"))
        if not files:
            pytest.fail(f"formal C run has no TensorBoard event stream: {run}")
        streams = [
            accumulator_type(
                str(path), size_guidance={"scalars": 0}, purge_orphaned_data=False
            ).Reload()
            for path in files
        ]
        result.append((run, streams))
    return result


def _events(streams, tag):
    events = []
    for stream in streams:
        if tag in stream.Tags().get("scalars", []):
            events.extend(stream.Scalars(tag))
    return sorted(events, key=lambda event: (event.step, event.wall_time))


def test_all_c_scalar_streams_are_finite_and_strictly_ordered(formal_data):
    for run, streams in formal_data:
        tags = sorted(
            {
                tag
                for stream in streams
                for tag in stream.Tags().get("scalars", [])
            }
        )
        assert tags, run
        for tag in tags:
            events = _events(streams, tag)
            assert events, (run, tag)
            assert all(math.isfinite(event.value) for event in events), (run, tag)
            assert all(b.step > a.step for a, b in zip(events, events[1:])), (run, tag)
            assert all(b.wall_time >= a.wall_time for a, b in zip(events, events[1:])), (run, tag)


def test_c_update_streams_cover_every_completed_batch(formal_data):
    update_tags = (
        "losses/policy_loss",
        "losses/value_loss",
        "losses/entropy",
        "losses/approx_kl",
        "losses/explained_variance",
        "charts/learning_rate",
        "time/step",
    )
    for run, streams in formal_data:
        manifest = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
        config = manifest["config"]
        batch_size = int(config["batch_size"])
        actual_steps = int(config["actual_timesteps"])
        expected_steps = list(range(batch_size, actual_steps + 1, batch_size))
        for tag in update_tags:
            events = _events(streams, tag)
            assert [event.step for event in events] == expected_steps, (run, tag)
            if tag == "time/step":
                assert [event.value for event in events] == expected_steps
            if tag == "charts/learning_rate":
                assert all(math.isclose(event.value, 3e-4, rel_tol=1e-6) for event in events)


def test_c_evaluation_stream_has_global_zero_and_frozen_interval(formal_data):
    eval_tags = (
        "eval/return",
        "eval/reward",
        "eval/success_once",
        "eval/success_at_end",
    )
    for run, streams in formal_data:
        manifest = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
        config = manifest["config"]
        batch_size = int(config["batch_size"])
        interval = int(config["eval_freq"]) * batch_size
        iterations = int(config["num_iterations"])
        # Evaluations run before every eval_freq-th rollout iteration, so the
        # event step is the completed-batch count at that moment.
        expected = [
            iteration * batch_size
            for iteration in range(0, iterations, int(config["eval_freq"]))
        ]
        for tag in eval_tags:
            assert [event.step for event in _events(streams, tag)] == expected, (run, tag)
