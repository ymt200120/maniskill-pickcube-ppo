# Experiment C technical acceptance — PickCube RGB-D + state

Contract: `experiment-c-pickcube-rgbd-state-v1` · Executed 2026-09-06 ·
Runner: `scripts/run_experiment_c.sh` (fixed 1024 envs, seeds 0→1→2, no
capacity fallback, no in-runner resume) · Trainer:
`scripts/ppo_experiment_c.py` · Evaluator: `scripts/evaluate_experiment_c.py` ·
Summary: `scripts/summarize_experiment_c.py`.

Final source hashes (SHA-256, first 16 hex chars):

| file | sha256 (prefix) |
|---|---|
| `scripts/ppo_experiment_c.py` | `0362643587b41b9f` |
| `scripts/run_experiment_c.sh` | `4d68788e8ad1bb8d` |
| `scripts/evaluate_experiment_c.py` | `d57ee93c508b2993` |
| `scripts/summarize_experiment_c.py` | `3b40e895efc6cda8` |

The pre-freeze hash trail (including the two pre-training fix records) is in
`results/experiment_c/logs/preflight.log`.

## 1. Actual RGB-D observation contract (runtime, from run manifests)

Recorded by the trainer on the first real train reset of each formal run
(`runtime_observation` in `run_config.json`), identical in kind for all three
seeds (seed 0 values shown):

- `rgb`: `base_camera`, shape `[128, 128, 3]`, dtype `uint8`, NHWC, range
  [0, 255];
- `depth`: `base_camera`, shape `[128, 128, 1]`, dtype `int16`, NHWC, raw int16
  millimetres, runtime min/max = 245.0 / 9436.0, finite_ratio = 1.0 (the
  pre-experiment single-env probe reported 272 / 9436; both are the same
  sensor contract);
- `state`: shape `[28]`, dtype `float32`, exact composition
  `qpos(9) + qvel(9) + tcp_pose(7) + goal_pos(3)`;
- privileged fields excluded by contract and verified by tests:
  `is_grasped`, `obj_pose`, `tcp_to_obj_pos`, `obj_to_goal_pos`;
- no segmentation / point cloud / object mask / oracle object pose / second
  camera / privileged geometry anywhere in the policy input.

## 2. Depth preprocessing

Depth stays `int16` through storage and the rollout buffer
(`DictArray` asserts it) and is converted exactly once, inside
`NatureCNN.forward`: `depth.float().permute(0,3,1,2) / 1024.0`, concatenated
with `rgb.float()/255.0` into a 4-channel input. The frozen contract records
`normalization_divisor: 1024.0`, and the manifest runtime evidence records
`policy_normalization_divisor: 1024.0`.

## 3. Preflight tests

- Pre-training (after runner completion and the two pre-training fixes,
  before seed 0): `17 passed, 8 skipped` — the 8 skips were exactly the
  artifact-dependent tests (formal runs/evaluations absent).
- Post-training final acceptance: `25 passed, 0 failed, 0 skipped`
  (all six `tests/test_experiment_c_*.py` files, artifact tests included).
- Three test-side bugs were found when artifact tests first executed; formal
  data was verified correct in all three cases before fixing (see §13).

## 4. 1024 envs directly?

Yes. The first launch crashed at environment construction (space key order),
the second completed a full 1024-env RGB-D rollout+GAE and crashed on a
type-technical assertion; both were fixed before any training step existed and
seed 0 was relaunched from scratch. The formal runs then trained at 1024 envs
with no OOM and no fallback: ~12.7 GiB / 16 GiB VRAM, SPS ≈ 3000–3320,
≈55 min per seed.

## 5. Seed completion

All three seeds trained fresh (`checkpoint=None`, random init, identical
config apart from seed/run identity), each reaching the verified boundary
`iteration=195`, `global_step=9,984,000`, with a finite final checkpoint, a
paired atomic training-state sidecar, and one TensorBoard event stream. No
resume was ever needed or performed (`resume_history` absent in all three
manifests).

## 6–9. Per-seed results (evaluation seed 0, 1 env, deterministic, video off,
exactly 20 completed episodes each)

| training seed | success_once | success_at_end | mean return | mean reward |
|---:|---:|---:|---:|---:|
| 0 | 15.00% | 10.00% | 23.224 | 0.4645 |
| 1 | 5.00% | 5.00% | 22.643 | 0.4529 |
| 2 | 15.00% | 10.00% | 23.184 | 0.4637 |
| mean | 11.67% | 8.33% | 23.017 | 0.4603 |
| sample std | 5.77 pp | 2.89 pp | 0.325 | 0.0065 |

Raw sample arrays: `results/experiment_c/evaluations/seed{0,1,2}.json`.
Aggregates recomputed from the raw arrays by `summarize_experiment_c.py` into
`results/experiment_c/pickcube_experiment_c_summary.csv` (not the reverse).

## 10. Experiment B vs C (same evaluator protocol, 20 episodes × 3 seeds)

| metric | B (RGB + state) | C (RGB-D + state) | Δ (C − B) |
|---|---:|---:|---:|
| success_once | 18.33% ± 5.77 pp | 11.67% ± 5.77 pp | −6.67 pp |
| success_at_end | 13.33% ± 7.64 pp | 8.33% ± 2.89 pp | −5.00 pp |
| mean return | 23.315 ± 0.988 | 23.017 ± 0.325 | −0.298 |
| mean reward | 0.4663 ± 0.0198 | 0.4603 ± 0.0065 | −0.0060 |

Reading (descriptive only; n=3 training seeds, 20 evaluation episodes per
checkpoint; no significance claims): C showed smaller cross-seed dispersion in
this 3-seed sample — the success_at_end sample standard deviation decreased
from B's 7.64 pp to C's 2.89 pp (return sample std from 0.988 to 0.325). With
only three seeds this is not generalized into a stability claim. Training
dynamics stayed healthy (final explained variance ≥ 0.948). Under the frozen
10M-step PPO protocol, adding depth did not produce an observable improvement
in PickCube final success rate. Low success is not a technical failure: the
frozen protocol was executed exactly as specified.

## 11. Checkpoint integrity

- `final_ckpt.pt` present and nonempty for all seeds (11.9 MB each);
- loads as a plain Agent state_dict (weights_only) — runner gate + tests;
- all weights finite (NaN/Inf check passed for every seed);
- paired sidecar `final_ckpt.pt.state.pt` and rolling `training_state.pt`
  verified at the final boundary (iteration 195, global step 9,984,000) with
  matching seed, frozen resume-config and contract identity.

## 12. TensorBoard audit (read-only, all three seeds)

- Streams checked: success, episodic return/reward (eval + train), policy
  loss, value loss, entropy, old/approx KL, clipfrac, explained variance,
  learning rate, SPS, timing.
- NaN/Inf: none (0 non-finite points across all streams).
- Step continuity: update streams cover exactly 51200…9,984,000 (195 points);
  eval streams exactly [0, 1.28M, …, 8.96M]; single event file per seed; no
  resume stitching.
- No training collapse: final explained variance 0.948 / 0.962 / 0.955
  (max ≥ 0.962); losses bounded; entropy collapses from ≈7.33 to ≈0
  (near-deterministic policy) in all seeds — same qualitative pattern as the
  state/RGB experiments.
- WARNING (KL spikes, recorded, not acted upon): per-seed max approx_kl =
  0.723 (seed 0), 19.237 (seed 1), 2.348 (seed 2); mean 0.115 / 0.254 / 0.108.
  Seed 1's peak exceeds the B seed 1 peak (8.0419). `target_kl=0.1`
  early-stopped epochs as designed; per the frozen plan the PPO protocol was
  not modified in response.

## 13. Test-side findings after formal runs (data verified unaffected)

1. `test_experiment_c_protocol.py::test_formal_manifests_share_c_contract_and_source_hashes`
   asserted `common[1:] == common[:1]` — a 2-element vs 1-element list
   comparison that can never pass. Fixed to element-wise comparison. The three
   manifests' configs were verified identical (excluding seed/run_dir) by
   direct inspection before fixing.
2. `test_experiment_c_tensorboard.py::test_c_evaluation_stream_has_global_zero_and_frozen_interval`
   multiplied the iteration index by the 25-iteration interval (double
   counting `eval_freq`), predicting steps 32M apart. Fixed to
   `iteration * batch_size`; the recorded steps [0, 1.28M, …, 8.96M] match the
   trainer design and Experiment B's accepted TensorBoard schedule.
3. `test_experiment_c_artifacts.py` compared against `summary_module.OBS_MODE`
   where `summary_module` was a fixture object, not the summary module; fixed
   to `load_summary().OBS_MODE`.
4. (Pre-training, §3) artifacts test carried two stale `"rgbd"` literals from
   the obs-mode migration; frozen value is `"rgb+depth"`.

No formal training artifact was modified at any point; all fixes were to test
code or to pre-training implementation. The full audit trail is
`results/experiment_c/logs/preflight.log`.

## 14. Key artifact paths

- Runs: `runs/experiment_c_pickcube_s{0,1,2}_1024envs_10m/`
  (`run_config.json`, `final_ckpt.pt`, `final_ckpt.pt.state.pt`,
  `training_state.pt`, `latest_ckpt.pt`, `ckpt_{1..176}.pt` at eval points,
  `events.out.tfevents.*`, `videos/` training-stage evaluation clips)
- Raw evaluations: `results/experiment_c/evaluations/seed{0,1,2}.json`
- Summary CSV: `results/experiment_c/pickcube_experiment_c_summary.csv`
- Logs: `results/experiment_c/logs/` (`runner.log`, `preflight.log`,
  `seed{0,1,2}_train.log`, `seed{0,1,2}_eval.log`,
  `seed0_train.crashed-launch{1,2}.log` pre-training launch autopsies)
- Notes: `notes/07_experiment_c.md`

## Verdict

All core technical acceptance checks pass: contract-exact RGB-D observations,
frozen depth preprocessing, frozen PPO protocol at fixed 1024 capacity,
three complete verified seeds, strict 20-episode evaluations, raw-to-summary
recomputation, checkpoint/sidecar integrity, continuous finite TensorBoard
streams.

**Experiment C technical acceptance: PASS.**

(KL-spike WARNING on seed 1 is recorded in §12; per protocol it is a
monitoring finding, not a failure.)
