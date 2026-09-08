# Experiment C-KLFix technical acceptance

**Status: PASS for the completed formal artifacts.** This is an independent
technical-integrity record, not a success-rate gate. C-KLFix is not required to
reach a performance threshold for acceptance.

## Evidence index

| Check | Evidence | Result |
|---|---|---|
| Frozen-C preflight comparison | [`preflight/contract_and_source_diff.json`](preflight/contract_and_source_diff.json) | PASS |
| Initial preflight test suite | [`logs/preflight_tests.log`](logs/preflight_tests.log) | 102 passed, 4 skipped, 0 failed |
| Final artifact test suite | [`logs/final_tests.log`](logs/final_tests.log) | 106 passed, 0 skipped, 0 failed |
| Candidate validation | [`logs/validate.log`](logs/validate.log) | `status: valid` |
| Formal training/evaluation logs | [`logs/seed*_train.log`](logs/) and [`logs/seed*_eval.log`](logs/) | all three seeds complete |
| Raw evaluation JSON | [`evaluations/seed0.json`](evaluations/seed0.json), [`seed1.json`](evaluations/seed1.json), [`seed2.json`](evaluations/seed2.json) | PASS |
| Recomputed evaluation summary | [`pickcube_experiment_c_klfix_summary.csv`](pickcube_experiment_c_klfix_summary.csv) | PASS |
| KL analysis and provenance | [`kl_summary.json`](kl_summary.json), [`artifact_manifest.json`](artifact_manifest.json) | PASS |

The analysis manifest is the authoritative artifact index and hash record. It
uses schema `experiment-c-klfix-analysis-v1`, records baseline commit
`c02f80c3f2a34b5bb46a9c84819a6a9d16384f49`, and records the exact expected
TensorBoard steps and 585-point count.

## Protocol and freeze checks

All three manifests use
`experiment-c-klfix-pickcube-rgbd-state-v1`, `mode=train`, 1024 environments,
195 iterations, batch size 51,200, actual timesteps 9,984,000, and
`target_kl=0.1`. Seeds are exactly 0, 1, and 2. Each manifest records
`checkpoint=null` and `resume=false`; no resume or interruption occurred.

The observation contract is the frozen C RGB-D contract: base-camera RGB
`128×128×3` `uint8`, depth `128×128×1` `int16` millimetres, and the 28D
`qpos+qvel+tcp_pose+goal_pos` state. The preflight comparison reports no
unexpected capacity, protocol, contract, or source-file differences. Its only
algorithm additions are the declared pre-step target-KL check and structured
diagnostics schema.

The formal runner is fixed at capacity 1024, refuses overwrite, has no capacity
fallback, and does not resume inside the runner. Each training log reaches its
`final_ckpt.pt`; each evaluation log reports 20 completed episodes and 1000
environment steps. The logs contain no error or traceback markers.

## Diagnostic and checkpoint integrity

Each run contains exactly 195 JSONL diagnostics with schema
`experiment-c-klfix-kl-diagnostics-v1`, contiguous iterations and global steps,
finite terminal metrics, and `expected_updates=256`. The direct candidate
semantics are:

- `approx_kl > 0.1` is checked before the optimizer step;
- a violating minibatch is skipped and the iteration stops;
- `updates` counts real optimizer steps;
- `stop_kl`, stop location, and `max_approx_kl` are direct diagnostic fields.

The three final checkpoints, paired final state sidecars, and latest training
states are present, non-empty, hash-recorded, and at the final boundary
`iteration=195`, `global_step=9984000`. Their state schema is
`experiment-c-klfix-training-state-v1`. The full per-seed checkpoint and
sidecar SHA-256 values are in `artifact_manifest.json`; this note intentionally
does not duplicate a long hash list that can drift from the manifest.

## Evaluation and summary integrity

Each raw evaluation has the expected C-KLFix contract, final checkpoint path,
trainer path, evaluation seed 0, one evaluation environment, video disabled,
1000 environment steps, and exactly 20 samples per required metric. The summary
CSV has rows for seeds 0/1/2, `mean`, and `sample_std`; its numeric values are
recomputed from the raw samples. The resulting three-seed mean is 18.33%
`success_once`, 13.33% `success_at_end`, and 23.2835 mean return. The sample
standard deviations are 23.09 percentage points, 14.43 percentage points, and
2.2074 return units respectively.

## KL analysis integrity

The analysis reads the terminal `losses/approx_kl` stream at exactly 195 steps
per seed, yielding 585 points. It rejects missing tags, extra/missing points,
non-contiguous steps, non-finite values, incomplete diagnostics, malformed
evaluation payloads, and missing provenance artifacts. It writes atomic CSV/JSON
outputs:

- [`kl_summary.csv`](kl_summary.csv) and [`kl_summary.json`](kl_summary.json);
- [`b_c_c_klfix_comparison.csv`](b_c_c_klfix_comparison.csv) and
  [`b_c_c_klfix_comparison.json`](b_c_c_klfix_comparison.json);
- [`artifact_manifest.json`](artifact_manifest.json).

For frozen B/C, `target_kl_exceeded` means only terminal TensorBoard
`approx_kl > 0.1`. Their optimizer update counts and stop positions are
unavailable and are intentionally null. C-KLFix uses direct JSONL trigger and
update fields. The pooled counts are B 422/585, C 390/585, and C-KLFix
418/585; C-KLFix pooled real-update mean is 114.465 with median 57 and range
7–256.

## Hash and source provenance

The analysis manifest hash-records every trainer, evaluator, summarizer, and
analyzer, the final artifacts, and the resolved vendored source files. Key
values are:

| item | SHA-256 |
|---|---|
| frozen B trainer | `a9aecd67935737c9a5de8eceb27f5c6cce86e30552e4704e134db939114f10bd` |
| frozen C trainer | `0362643587b41b9fba5d85bdc4e7f18e854c872a5a16720d60e1149d9f52fc87` |
| C-KLFix trainer | `5546dc0b47b510758b1122cdf269942fa53d547f11d0e3b8b683a47812fb4cce` |
| C-KLFix contract | `19fecff925447f982138123299a1f060baa62ed7d6e1aebb96a67bd932a33ca9` |
| C-KLFix source record | `b25256f04cd21673cf595e38cde2ad853907b0397c579e54da0ae972cd6a0887` |
| analyzer | `ca8bf34bcedcf020a384369dc6841a78ab417ff2637831b47ea82f2e07d503f8` |

The five vendored ManiSkill source-file hashes are shared across B, C, and
C-KLFix and are listed in full in the manifest. The preflight gate confirms the
frozen B/C hashes and reports `unexpected_differences: []`.

## Freeze and Git state

The Phase-I freeze tag `ppo-phase1-abc-2026-09-06` still resolves to
`8a7ab6878c9180a6dcb9cc1cda60c31f3fefb816`; the analysis baseline `HEAD` is
`c02f80c3f2a34b5bb46a9c84819a6a9d16384f49`, the later bilingual-README commit.
Existing Phase-I notes and B/C results were not edited by the C-KLFix
workflow.

The workspace has not yet received the final delivery commit or push. The
C-KLFix scripts, tests, results, this acceptance note, and the new study note
are pending Git inclusion; the formal `runs/` artifacts are local ignored
outputs retained and hash-recorded by the manifest, not pending Git files.
README carries the short post-freeze link. The future commit and push object
IDs are therefore intentionally not asserted in this record. Before delivery,
the root agent should confirm that the pending status contains no unrelated
tracked changes; the final commit and remote push hashes will be reported in
the final handoff.

## Limitations

This acceptance certifies protocol, provenance, completeness, and numerical
integrity only. It does not certify broad generalization, statistical
significance, real-robot transfer, or a minimum success rate. B/C threshold
flags cannot be interpreted as recovered stop positions. The three-seed KL and
evaluation results remain descriptive and retain the previously documented B/C
target-KL ordering confound.
