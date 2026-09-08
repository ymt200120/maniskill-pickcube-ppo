"""CPU-only behavioural tests for the Experiment C target-KL fix.

These tests deliberately exercise the real ``torch`` parameter/optimizer path.
Only minibatch-loss construction is controlled so each threshold case is
deterministic and does not require a ManiSkill environment or CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from _experiment_c_acceptance import PROJECT_ROOT, load_script


CANDIDATE_PATH = PROJECT_ROOT / "scripts" / "ppo_experiment_c_klfix.py"


@pytest.fixture(scope="module")
def klfix_module():
    if not CANDIDATE_PATH.is_file():
        pytest.skip("Experiment C-KLFix trainer is not present yet")
    module = load_script("scripts/ppo_experiment_c_klfix.py", "_acceptance_experiment_c_klfix")
    if not getattr(module, "RUNTIME_DEPENDENCIES_AVAILABLE", False):
        pytest.skip("Torch is required for the C-KLFix optimizer tests")
    return module


@dataclass
class _CallCounts:
    losses: int = 0
    backward: int = 0
    zero_grad: int = 0
    clip: int = 0
    step: int = 0


class _LossProbe:
    """Delegate backward to a real Tensor while recording the call."""

    def __init__(self, tensor: Any, counts: _CallCounts):
        self._tensor = tensor
        self._counts = counts

    def backward(self, *args: Any, **kwargs: Any) -> Any:
        self._counts.backward += 1
        return self._tensor.backward(*args, **kwargs)


class _RecordingAdam:
    """A thin proxy around real Adam; no optimizer operation is mocked."""

    def __init__(self, torch: Any, parameters: Any):
        self._optimizer = torch.optim.Adam(parameters, lr=0.05, eps=1e-8)
        self.zero_grad_calls = 0
        self.step_calls = 0

    @property
    def param_groups(self):
        return self._optimizer.param_groups

    @property
    def state(self):
        return self._optimizer.state

    def zero_grad(self, *args: Any, **kwargs: Any) -> Any:
        self.zero_grad_calls += 1
        return self._optimizer.zero_grad(*args, **kwargs)

    def step(self, *args: Any, **kwargs: Any) -> Any:
        self.step_calls += 1
        return self._optimizer.step(*args, **kwargs)


def _config(target_kl: float | None, batch_size: int = 4) -> SimpleNamespace:
    minibatch_size = 2
    return SimpleNamespace(
        batch_size=batch_size,
        minibatch_size=minibatch_size,
        num_minibatches=batch_size // minibatch_size,
        update_epochs=1,
        target_kl=target_kl,
        max_grad_norm=0.5,
    )


def _run_update(klfix_module, monkeypatch, kl_values: list[float], target_kl: float | None):
    torch = pytest.importorskip("torch")
    counts = _CallCounts()
    agent = torch.nn.Module()
    agent.weight = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = _RecordingAdam(torch, agent.parameters())
    config = _config(target_kl, batch_size=len(kl_values) * 2)
    batch = {"advantages": torch.zeros(config.batch_size, dtype=torch.float32)}
    values = iter(kl_values)

    def controlled_loss(_agent, _batch, _mb_inds, _config):
        counts.losses += 1
        approx_kl = next(values)
        loss = _LossProbe(agent.weight.square(), counts)
        # Keep the exact boundary representable; float32(0.1) is slightly
        # above the Python target and would incorrectly exercise the strict
        # ``>`` branch.
        scalar = torch.tensor(float(approx_kl), dtype=torch.float64)
        metrics = {
            "old_approx_kl": torch.tensor(0.0),
            "approx_kl": scalar,
            "clipfrac": torch.tensor(0.0),
            "pg_loss": torch.tensor(0.0),
            "v_loss": torch.tensor(0.0),
            "entropy_loss": torch.tensor(0.0),
        }
        return loss, metrics

    monkeypatch.setattr(klfix_module, "_loss_for_minibatch", controlled_loss)
    original_clip = klfix_module.nn.utils.clip_grad_norm_

    def recording_clip(*args, **kwargs):
        counts.clip += 1
        return original_clip(*args, **kwargs)

    monkeypatch.setattr(klfix_module.nn.utils, "clip_grad_norm_", recording_clip)
    before = agent.weight.detach().clone()
    result = klfix_module._ppo_update(
        agent,
        optimizer,
        batch,
        config,
        stop_on_target_kl=True,
        require_full_iteration=False,
    )
    return result, counts, optimizer, before, agent.weight.detach().clone()


def test_klfix_threshold_at_or_below_target_runs_real_steps(klfix_module, monkeypatch):
    result, counts, optimizer, before, after = _run_update(
        klfix_module, monkeypatch, [0.1, 0.0], target_kl=0.1
    )
    assert result["updates"] == 2
    assert result["expected_updates"] == 2
    assert result["target_kl_exceeded"] is False
    assert counts.losses == counts.backward == counts.clip == 2
    assert optimizer.zero_grad_calls == optimizer.step_calls == 2
    assert not before.equal(after)
    assert len(optimizer.state) == 1


def test_klfix_violation_skips_current_minibatch_before_optimizer(klfix_module, monkeypatch):
    result, counts, optimizer, before, after = _run_update(
        klfix_module, monkeypatch, [0.100001, 0.0], target_kl=0.1
    )
    assert result["updates"] == 0
    assert result["expected_updates"] == 2
    assert result["target_kl_exceeded"] is True
    assert counts.losses == 1
    assert counts.backward == counts.clip == 0
    assert optimizer.zero_grad_calls == optimizer.step_calls == 0
    assert before.equal(after)
    assert len(optimizer.state) == 0


def test_klfix_n_plus_one_violation_has_exactly_n_real_steps(klfix_module, monkeypatch):
    result, counts, optimizer, before, after = _run_update(
        klfix_module, monkeypatch, [0.0, 0.0, 0.100001], target_kl=0.1
    )
    assert result["updates"] == 2
    assert result["expected_updates"] == 3
    assert result["target_kl_exceeded"] is True
    assert counts.losses == 3
    assert counts.backward == counts.clip == 2
    assert optimizer.zero_grad_calls == optimizer.step_calls == 2
    assert not before.equal(after)
    assert len(optimizer.state) == 1


def test_klfix_target_kl_none_runs_full_schedule(klfix_module, monkeypatch):
    result, counts, optimizer, before, after = _run_update(
        klfix_module, monkeypatch, [99.0, 99.0], target_kl=None
    )
    assert result["updates"] == 2
    assert result["expected_updates"] == 2
    assert result["target_kl_exceeded"] is False
    assert counts.losses == counts.backward == counts.clip == 2
    assert optimizer.zero_grad_calls == optimizer.step_calls == 2
    assert not before.equal(after)
