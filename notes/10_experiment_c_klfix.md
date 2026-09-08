# Experiment C-KLFix: post-freeze study note

## Scope and status

This note records the post-Phase-I C-KLFix follow-up. It does not redefine or
rewrite Experiments A, B, or C. The formal C-KLFix runner completed all three
training seeds and all three final evaluations; the results below are the
current workspace artifacts generated from the completed runs.

The conclusion is descriptive. There is no performance threshold or claim that
C-KLFix solves visual PickCube. It is a technical follow-up to measure a
well-defined target-KL ordering and to preserve the optimizer/update evidence
that the frozen B/C logs cannot recover.

## Frozen protocol and implementation

C-KLFix uses the C RGB-D observation contract:

- `PickCube-v1`, `normalized_dense` reward, `pd_joint_delta_pos` control, and
  `physx_cuda` simulation;
- `base_camera` RGB `128×128×3` `uint8`, depth `128×128×1` `int16` millimetres,
  and the 28D `qpos(9) + qvel(9) + tcp_pose(7) + goal_pos(3)` state;
- no `is_grasped`, `obj_pose`, `tcp_to_obj_pos`, or `obj_to_goal_pos` fields;
- RGB normalization by `/255.0`; depth remains `int16` until
  `NatureCNN.forward`, where it is converted and divided by `1024.0`;
- 1024 environments, 195 iterations, 8 update epochs, 32 minibatches,
  minibatch size 1600, rollout length 50, requested 10,000,000 steps and
  actual 9,984,000 steps;
- training seeds 0, 1, and 2, each from scratch with `checkpoint=null` and
  `resume=false`;
- final evaluation uses evaluation seed 0, one environment, deterministic
  evaluation, video off, exactly 20 completed episodes per training seed.

The only intended algorithm change is target-KL handling. In
`ppo-target-kl-pre-step`, the minibatch `approx_kl` is checked strictly as
`approx_kl > 0.1` before `backward()` and `optimizer.step()`. A violating
minibatch is skipped and the iteration stops; `updates` counts only real
optimizer steps. Each of the 195 iterations writes one
`experiment-c-klfix-kl-diagnostics-v1` JSONL record containing `trigger`,
`updates`, `stop_kl`, `max_approx_kl`, and terminal loss metrics.

The preflight gate allowed only the declared C-KLFix contract, algorithm, and
diagnostic additions. It found no unexpected source, capacity, protocol, or
frozen B/C differences. The formal runner fixes capacity at 1024, refuses
overwrite, has no capacity fallback, and does not resume inside the runner.

## Final evaluation

The raw evaluator JSON files contain 20 samples per metric. The summary below
uses the raw samples and reports the exact three-seed mean and sample standard
deviation; `successes_at_end` is the integer count over the 60 episodes.

| training seed | episodes | `success_once` | `success_at_end` | successes at end | mean return | mean reward |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 45.00% | 30.00% | 6 | 25.8313 | 0.5166 |
| 1 | 20 | 5.00% | 5.00% | 1 | 21.9466 | 0.4389 |
| 2 | 20 | 5.00% | 5.00% | 1 | 22.0725 | 0.4415 |
| mean | 60 | 18.33% | 13.33% | 8 | 23.2835 | 0.4657 |
| sample std | — | 23.09 pp | 14.43 pp | — | 2.2074 | 0.0441 |

For context, the same summary columns from the frozen A/B/C comparison are:

| variant | `success_once` mean ± sample SD | `success_at_end` mean ± sample SD | mean return ± sample SD |
|---|---:|---:|---:|
| B, RGB + state | 18.33% ± 5.77 pp | 13.33% ± 7.64 pp | 23.315 ± 0.988 |
| C, RGB-D + state | 11.67% ± 5.77 pp | 8.33% ± 2.89 pp | 23.017 ± 0.325 |
| C-KLFix, RGB-D + state | 18.33% ± 23.09 pp | 13.33% ± 14.43 pp | 23.283 ± 2.207 |

C-KLFix is higher than frozen C on the three-seed mean for both success
columns, but the result is dominated by seed 0 while seeds 1 and 2 are both
5% at the end. With three training seeds and 20 episodes per seed, this is an
observed descriptive difference, not evidence of a general improvement or
statistical significance.

## KL and update analysis

The analyzer reads `losses/approx_kl` at exactly 195 TensorBoard steps per seed:

$$
51200, 102400, \ldots, 9984000.
$$

It also validates all required loss streams and the candidate JSONL against the
same terminal `approx_kl`. The pooled rows are:

| variant | KL source | points | threshold flags | terminal KL mean | median | p95 | max | update mean | update median | update min–max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | inferred terminal TB `approx_kl > 0.1` | 585 | 422 (72.14%) | 0.1370 | 0.1078 | 0.2673 | 8.0419 | — | — | unavailable |
| C | inferred terminal TB `approx_kl > 0.1` | 585 | 390 (66.67%) | 0.1588 | 0.1053 | 0.2402 | 19.2367 | — | — | unavailable |
| C-KLFix | direct diagnostic trigger | 585 | 418 (71.45%) | 0.1389 | 0.1071 | 0.3234 | 5.0132 | 114.4650 | 57 | 7–256 |

For C-KLFix, per-seed trigger counts/rates, update distributions, and terminal
spikes are:

| seed | trigger count/rate | update mean | update median | update min–max | terminal KL max |
|---:|---:|---:|---:|---:|---:|
| 0 | 137 / 70.26% | 122.6872 | 73 | 8–256 | 0.9388 |
| 1 | 144 / 73.85% | 106.9231 | 51 | 7–256 | 5.0132 |
| 2 | 137 / 70.26% | 113.7846 | 57 | 8–256 | 4.4781 |

The frozen B/C rows deliberately do not contain optimizer update counts,
stop-minibatch positions, or stop KL values. Their threshold counts are only
terminal-point flags inferred from TensorBoard and must not be described as
recoverable early-stop counts. C-KLFix's `updates` and stop fields are direct
diagnostic evidence under its pre-step contract.

## Integrity and provenance

The authoritative analysis outputs are:

- [`kl_summary.csv`](../results/experiment_c_klfix/kl_summary.csv) and
  [`kl_summary.json`](../results/experiment_c_klfix/kl_summary.json): per-seed,
  pooled, seed-mean, and seed-sample-standard-deviation KL rows;
- [`b_c_c_klfix_comparison.csv`](../results/experiment_c_klfix/b_c_c_klfix_comparison.csv)
  and its JSON companion: evaluation rows joined to the corresponding KL
  aggregates;
- [`artifact_manifest.json`](../results/experiment_c_klfix/artifact_manifest.json):
  complete paths, SHA-256 hashes, configs, contracts, source files, scripts,
  checkpoints, sidecars, event files, raw evaluations, summaries, seeds, and
  analysis commit.

The manifest records analysis schema `experiment-c-klfix-analysis-v1`, target
`0.1`, 585 pooled points per variant, and commit
`c02f80c3f2a34b5bb46a9c84819a6a9d16384f49`. The C-KLFix trainer, contract, and
source hashes are respectively:

| item | SHA-256 |
|---|---|
| `scripts/ppo_experiment_c_klfix.py` | `5546dc0b47b510758b1122cdf269942fa53d547f11d0e3b8b683a47812fb4cce` |
| contract | `19fecff925447f982138123299a1f060baa62ed7d6e1aebb96a67bd932a33ca9` |
| resolved ManiSkill source record | `b25256f04cd21673cf595e38cde2ad853907b0397c579e54da0ae972cd6a0887` |
| analysis script | `ca8bf34bcedcf020a384369dc6841a78ab417ff2637831b47ea82f2e07d503f8` |

The frozen source files are shared and hash-verified across B, C, and C-KLFix;
the full per-file values are in the manifest. The independent acceptance record
is [`results/experiment_c_klfix/EXPERIMENT_C_KLFIX_ACCEPTANCE.md`](../results/experiment_c_klfix/EXPERIMENT_C_KLFIX_ACCEPTANCE.md).

## Limitations and interpretation boundary

- Three training seeds and 20 evaluation episodes per seed support only
  descriptive reporting; no significance test or performance gate is applied.
- Evaluation is deterministic simulation with a clean `goal_pos` input, not a
  real-robot or sim-to-real result.
- B/C terminal KL values are not a complete minibatch trace. Their inferred
  threshold frequency is not a stop-position frequency, and old update/stop
  fields remain unavailable.
- B and C retain the previously documented target-KL ordering difference.
  C-KLFix measures and enforces the declared pre-optimizer semantics. The
  results do not establish that ordering as the cause of any KL spike or
  performance difference.
- C-KLFix has substantial seed variation, especially in final success and
  return. No broad stability claim is made.
- No resume or interruption occurred in this formal run. The artifacts therefore
  document a clean three-seed run, not resume correctness under failure.

The technical acceptance checklist is currently PASS. The repository delivery
itself remains pending the root agent's final commit/push; those future Git
object IDs are intentionally not claimed here.
