# A/B/C study of PPO observation design on ManiSkill PickCube

**Repository description:** Reproducible ManiSkill PickCube PPO study
comparing privileged state, RGB + proprioception, and RGB-D + proprioception
across three training seeds.

This report is the current synthesis of Experiments A, B, and C. The previous
state-only report is retained as
[`experiment_a_baseline_report.md`](experiment_a_baseline_report.md). All
results below use the frozen protocol and the final-checkpoint evaluation
described in [Evaluation Protocol](#evaluation-protocol).

## Overview

The task is `PickCube-v1`: a Franka Panda must pick up a randomly placed cube,
move it to a randomly placed goal, and remain sufficiently static at the end of
the episode. The action is the eight-dimensional
`pd_joint_delta_pos` interface. The project compares three observation
contracts without changing the task, reward (`normalized_dense`), or nominal
training budget:

- **A — privileged state:** a 42D simulator state, including object geometry
  and an idealized grasp flag; actor and critic are separate MLPs.
- **B — RGB + state:** `128×128×3` `uint8` RGB plus a 28D proprioceptive/task
  vector; privileged object/contact and relative-geometry fields are excluded.
- **C — RGB-D + state:** B plus `128×128×1` `int16` depth, with RGB and depth
  fused as a four-channel input to NatureCNN.

The final `success_at_end` rates by training seed are A `100% / 100% / 95%`, B
`15% / 5% / 20%`, and C `10% / 5% / 10%`. Across the three seeds, A reaches
`98.33% ± 2.89` percentage points with return `39.611 ± 0.920`; B reaches
`13.33% ± 7.64` percentage points with return `23.315 ± 0.988`; C reaches
`8.33% ± 2.89` percentage points with return `23.017 ± 0.325`.

These are descriptive outcomes from three training seeds and 20 evaluation
episodes per final checkpoint. They do not establish a general visual-control
ranking, statistical significance, or real-robot performance.

## Research Questions

1. How much does the established privileged state baseline achieve under the
   shared PickCube PPO protocol?
2. What happens when the policy receives RGB plus proprioception/task state
   while the simulator object/contact and relative-geometry fields are
   removed?
3. Under the aligned nominal 10M-step settings, does adding aligned depth to B
   produce an observable improvement in final success?
4. Which interpretation boundaries must remain explicit when comparing A, B,
   and C?

The questions are comparative and diagnostic. They are not a claim that the
three experiments isolate a single causal mechanism.

## Experiment Matrix

| Experiment | Observation contract | Network | Final `success_at_end` (seeds 0/1/2) | Mean ± sample SD | Mean return ± sample SD |
|---|---|---|---:|---:|---:|
| A | 42D privileged state | Separate actor/critic MLPs | 100% / 100% / 95% | 98.33% ± 2.89 pp | 39.611 ± 0.920 |
| B | RGB `128×128×3` `uint8` + 28D state | Shared encoder, separate heads | 15% / 5% / 20% | 13.33% ± 7.64 pp | 23.315 ± 0.988 |
| C | B + depth `128×128×1` `int16` | Same fusion shape, four visual channels | 10% / 5% / 10% | 8.33% ± 2.89 pp | 23.017 ± 0.325 |

`success_once` is also reported because a cube can satisfy the success
condition transiently and then fail to remain in place. Its cross-seed means
are B `18.33% ± 5.77 pp` and C `11.67% ± 5.77 pp`.

## Shared PPO Protocol

All three formal experiments use the same task and nominal PPO schedule:

| Setting | Frozen value |
|---|---|
| Environment | `PickCube-v1` |
| Reward / control | `normalized_dense` / `pd_joint_delta_pos` |
| Parallel environments | 1024 |
| Rollout length | 50 steps per environment |
| Rollout batch | 51,200 transitions (`1024 × 50`) |
| Minibatches | 32 of 1,600 transitions |
| Update epochs | 8 |
| Learning rate | `3e-4` |
| Discount / GAE | `gamma=0.8`, `lambda=0.9` |
| PPO clip / target KL | `0.2` / `0.1` |
| Requested / actual steps | 10,000,000 / 9,984,000 per seed |
| Training seeds | 0, 1, 2 |

The actual count is 195 rollout iterations: `195 × 51,200 = 9,984,000`.
Other frozen details include normalized advantages, Adam, value coefficient
0.5, entropy coefficient 0, maximum gradient norm 0.5, and no learning-rate
annealing. The experiment-specific runners and manifests are the executable
source of truth for the full contract.

The `target_kl=0.1` entry is nominally shared, but the B/C early-stop ordering
is not identical. B computes `approx_kl` from the minibatch forward pass and
checks it before `backward()` and `optimizer.step()`; C computes the same
pre-step metric, then performs `backward()` and `optimizer.step()`, and only
afterward computes/checks `target_kl_exceeded`. The logged C `approx_kl` is
therefore not a post-step measurement. This is a known implementation confound
for interpreting the B→C comparison.

## Observation Design

### Experiment A: privileged state

A receives a 42D state vector:

| Field | Dimensions |
|---|---:|
| `qpos` | 9 |
| `qvel` | 9 |
| `is_grasped` | 1 |
| `tcp_pose` | 7 |
| `goal_pos` | 3 |
| `obj_pose` | 7 |
| `tcp_to_obj_pos` | 3 |
| `obj_to_goal_pos` | 3 |

The object pose, object-relative vectors, and simulator-derived grasp flag are
privileged or perception-dependent information. A is therefore a useful
state-based upper reference for this task, not a camera-only baseline.

### Experiments B and C: visual input plus 28D state

B retains exactly `qpos(9) + qvel(9) + tcp_pose(7) + goal_pos(3) = 28`
`float32` values and adds base-camera RGB with shape `128×128×3`, NHWC,
`uint8`. C keeps that contract and adds aligned base-camera depth with shape
`128×128×1`, NHWC, `int16` millimetres. Both B and C exclude
`is_grasped`, `obj_pose`, `tcp_to_obj_pos`, and `obj_to_goal_pos` from the
policy observation.

For B, RGB is converted to float and divided by 255 only in the network
forward pass. For C, RGB is divided by 255 and depth is converted to float and
divided by 1024 only immediately before four-channel concatenation. Rollout
storage retains the declared `uint8` and `int16` dtypes.

`goal_pos` is intentionally retained as a clean three-dimensional task input.
Consequently, B and C test a restricted visual/proprioceptive contract; they
are not full real-robot perception experiments in which the goal must also be
detected or estimated.

## Network Architecture

### A: separate state MLPs

A uses the official state baseline with separate actor and critic networks:

```text
42D state → Linear(256) + Tanh → Linear(256) + Tanh
          → Linear(256) + Tanh → actor mean (8D)
42D state → Linear(256) + Tanh → Linear(256) + Tanh
          → Linear(256) + Tanh → critic value (1D)
```

The actor samples an 8D Gaussian during training and uses its mean for
deterministic evaluation.

### B and C: shared visual/state encoder

B and C use one feature encoder shared by actor and critic, followed by
separate 512-unit heads:

```text
RGB (B) or RGB + depth (C) → NatureCNN → 256D ┐
28D state                 → Linear(28,256) → 256D ├→ concat 512D
                                                   ├→ actor head → 8D
                                                   └→ critic head → 1D
```

The visual and state branches are shared between actor and critic; the heads
are not asymmetric. Neither B nor C uses pretrained visual weights.

## Evaluation Protocol

Only the final checkpoint for each training seed is used for the primary A/B/C
comparison. Each checkpoint is evaluated with evaluation seed 0, one
environment, deterministic actions, video disabled, and exactly 20 completed
episodes. The reported mean and sample standard deviation are computed over
the three training-seed values; they are not episode-level confidence
intervals.

The two success measures are:

- `success_once`: the environment's success condition was met at least once
  during the episode;
- `success_at_end`: the condition still held at the final episode step.

The condition is not a visual overlap heuristic: the cube must be within the
task's three-dimensional tolerance and the robot must satisfy the static
criterion. Return is the episode sum of normalized dense reward.

## Results

### A — privileged state

| Training seed | `success_once` | `success_at_end` | Episodes successful at end | Mean return |
|---:|---:|---:|---:|---:|
| 0 | 100% | 100% | 20/20 | 40.173 |
| 1 | 100% | 100% | 20/20 | 40.109 |
| 2 | 95% | 95% | 19/20 | 38.549 |
| Mean | 98.33% | 98.33% | 59/60 | 39.611 |
| Sample SD | 2.89 pp | 2.89 pp | — | 0.920 |

### B — RGB + state

| Training seed | `success_once` | `success_at_end` | Episodes successful at end | Mean return |
|---:|---:|---:|---:|---:|
| 0 | 15% | 15% | 3/20 | 23.764 |
| 1 | 15% | 5% | 1/20 | 22.182 |
| 2 | 25% | 20% | 4/20 | 23.999 |
| Mean | 18.33% | 13.33% | 8/60 | 23.315 |
| Sample SD | 5.77 pp | 7.64 pp | — | 0.988 |

For B, the acceptance record names summary CSV SHA-256
`061ec0ec17a363878556f7b5f2c3510d3595632b19eb6535cdce7b3ad5bf8117`,
whereas the current tracked CSV has SHA-256
`4ffcbd0660ba09cbf5988ebcb5b22eddc89f7f886a2205c8512a3a44172105bf`.
This documentation does not modify either the acceptance record or the CSV.
The raw evaluator JSON files are the canonical samples, and the current CSV's
values can be reproduced consistently from those arrays.

### C — RGB-D + state

| Training seed | `success_once` | `success_at_end` | Episodes successful at end | Mean return |
|---:|---:|---:|---:|---:|
| 0 | 15% | 10% | 2/20 | 23.224 |
| 1 | 5% | 5% | 1/20 | 22.643 |
| 2 | 15% | 10% | 2/20 | 23.184 |
| Mean | 11.67% | 8.33% | 5/60 | 23.017 |
| Sample SD | 5.77 pp | 2.89 pp | — | 0.325 |

Under this frozen 10M-step protocol, adding depth to B did not produce an
observable improvement in final `success_at_end`: C's mean was lower than B's
(`8.33%` versus `13.33%`). This is the result of this run, not evidence that
depth is generally harmful or that RGB-D control cannot work.

## Interpretation

The A result confirms that the task and PPO pipeline can reach high final
success when the policy receives a privileged 42D simulator state. The large
drop from A to B is compatible with the removal of object/contact geometry and
the increased visual representation burden, but A→B changes several things at
once: the observation contract, input modality, encoder architecture, and
actor/critic parameterization. It is therefore not a single-variable causal
comparison.

B→C is the closer contrast because depth is the intended primary observation
change from B's RGB + state contract, while nominal PPO settings, feature
widths, seeds, and evaluation procedure are aligned. Even here, the first
convolution receives four instead of three channels (and therefore has a
slightly different parameter count), while depth has its own normalization;
the supported statement is limited to the observed final-checkpoint outcome
under the frozen protocol. The target-KL early-stop ordering noted above is
another known confound: it does not establish that the ordering caused the
recorded KL spikes or the B/C performance gap. Thus B→C remains descriptive,
not a perfect depth-only control.

The result does not support a claim about broader stability, significance,
sample efficiency, or generalization. Three seeds and 20 episodes per seed are
useful for a reproducibility check but small for those claims. The lower C
success is not classified as a technical failure: its contract, training
completion, evaluation count, and summaries passed their acceptance checks.

## Limitations

- A contains simulator-derived object pose, relative vectors, and grasp
  information; it is not directly comparable to a deployable camera policy.
- B and C receive `goal_pos` cleanly. They do not solve goal detection,
  calibration, occlusion, or sim-to-real transfer.
- A→B is confounded by observation and architecture changes; no strict causal
  effect is assigned to “vision” from that contrast.
- B/C share nominal `target_kl=0.1` but differ in target-KL early-stop ordering;
  the logged C `approx_kl` is measured before its optimizer step. No causal
  claim is made that this ordering caused the KL spikes or the B/C performance
  gap.
- B and C use one frozen 10M-step budget. A different budget, camera, depth
  encoding, augmentation, or visual backbone could change the outcome.
- Three training seeds and 20 final episodes per seed do not justify broad
  statistical or stability claims. No significance test is reported.
- `success_once` and `success_at_end` are sparse episode-level summaries; they
  do not localize failures to approach, grasp, transport, or holding.
- No claim is made about real robots, other ManiSkill tasks, or policies with
  different action/control interfaces.

## Reproducibility

The intended source checkout is `source_code/ManiSkill-main`. The repository
records upstream ManiSkill commit
`42b68244c1497cef889b04c4f4a78aa01c927f4e`; formal B/C manifests additionally
verify the source files by SHA-256 before import. Install the checkout with:

```bash
git clone https://github.com/haosulab/ManiSkill.git source_code/ManiSkill-main
git -C source_code/ManiSkill-main checkout 42b68244c1497cef889b04c4f4a78aa01c927f4e
python -m pip install -e source_code/ManiSkill-main
export MANISKILL_REPO="$PWD/source_code/ManiSkill-main"
```

Run the environment check before any training. Use the smoke commands in the
root README only as pipeline checks. The formal commands are:

```bash
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" bash scripts/run_multiseed.sh 0 1 2
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" bash scripts/run_experiment_b.sh
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" bash scripts/run_experiment_c.sh
```

The A artifact migration is:

| Historical path | Current path |
|---|---|
| `results/curves/` | `results/experiment_a/curves/` |
| `results/logs/` | `results/experiment_a/logs/` |
| `results/tables/` | `results/experiment_a/tables/` |
| `results/traces/` | `results/experiment_a/traces/` |
| `results/videos/` | `results/experiment_a/videos/` |
| `report/report.md` (historical A report) | `report/experiment_a_baseline_report.md` |

The historical report was retained separately and only its A artifact links
were repaired. The machine-readable B and C raw JSONs, summary CSVs, logs, and
acceptance records remain under their experiment-specific directories.

## Next Steps

1. Keep the observation interface fixed and collect more training seeds and
   evaluation episodes before making stability or significance claims.
2. Diagnose failed B/C episodes with synchronized RGB/depth, action, grasp
   proxy, cube pose, goal distance, and static-condition traces.
3. Define a clean goal-observation variant so that `goal_pos` is estimated
   under an explicit perception contract rather than handed in as a clean
   coordinate.
4. For a controlled architecture study, hold the observation contract fixed
   while varying depth, normalization, augmentation, or encoder capacity one
   factor at a time.
5. Treat real-robot transfer as a separate study with sensor noise, latency,
   calibration, safety limits, and an explicitly measurable observation
   contract.
