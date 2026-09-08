[中文](README.md) | [English](README_en.md)

# ManiSkill PickCube PPO study

A reproducible ManiSkill PickCube PPO study comparing privileged-state, RGB,
and RGB-D policies, including the post-freeze C-KLFix corrective experiment.
All formal results use three training seeds. Each final checkpoint is evaluated
deterministically with evaluation seed 0, one environment, and 20 completed
episodes.

> **Project status:** Experiments A/B/C are frozen as Phase I. C-KLFix is a
> separate post-freeze follow-up and does not rewrite or redefine those runs.
> See [`notes/10_experiment_c_klfix.md`](notes/10_experiment_c_klfix.md) for the
> study and
> [`EXPERIMENT_C_KLFIX_ACCEPTANCE.md`](results/experiment_c_klfix/EXPERIMENT_C_KLFIX_ACCEPTANCE.md)
> for its technical-integrity record.

## Latest results

| Experiment | Status | Policy input | Final `success_at_end` by training seed | Mean ± sample SD | Mean return ± sample SD |
|---|---|---|---:|---:|---:|
| A | Phase I frozen | 42D privileged state; separate actor/critic MLPs | 100% / 100% / 95% | 98.33% ± 2.89 pp | 39.611 ± 0.920 |
| B | Phase I frozen | RGB `128×128×3` + 28D state | 15% / 5% / 20% | 13.33% ± 7.64 pp | 23.315 ± 0.988 |
| C | Phase I frozen | RGB-D `128×128×4` + 28D state | 10% / 5% / 10% | 8.33% ± 2.89 pp | 23.017 ± 0.325 |
| C-KLFix | Post-freeze | C input; target-KL check before optimizer step | 30% / 5% / 5% | 13.33% ± 14.43 pp | 23.283 ± 2.207 |

C-KLFix achieved **18.33% ± 23.09 pp** `success_once` and
**13.33% ± 14.43 pp** `success_at_end`. Its three-seed mean is above frozen C,
but the difference is driven mainly by seed 0. This is descriptive evidence,
not evidence of statistical significance or a general improvement.

`success_once` means success at least once during an episode;
`success_at_end` means success at the final step. Raw evaluation JSON and
summary tables are under
[`results/experiment_c_klfix/`](results/experiment_c_klfix/).

## KL correction and diagnostics

C-KLFix changes only the target-KL execution semantics. It checks
`approx_kl > 0.1` strictly before `backward()` and `optimizer.step()`. A
violating minibatch does not update parameters and stops the current
iteration, so `updates` counts actual optimizer steps.

| Variant | Evidence type | Points | Threshold flags/triggers | Terminal KL mean | Maximum | Optimizer updates |
|---|---|---:|---:|---:|---:|---:|
| B | Inferred from terminal TensorBoard KL | 585 | 422 (72.14%) | 0.1370 | 8.0419 | unavailable |
| C | Inferred from terminal TensorBoard KL | 585 | 390 (66.67%) | 0.1588 | 19.2367 | unavailable |
| C-KLFix | Direct JSONL diagnostics | 585 | 418 (71.45%) | 0.1389 | 5.0132 | mean 114.465; median 57; range 7–256 |

The B/C counts only flag terminal TensorBoard points where
`approx_kl > 0.1`; they are not recovered early-stop counts or stop positions.
Only C-KLFix records triggers and update counts directly. These observations do
not establish KL ordering as the cause of performance differences or KL
spikes.

## Quick start

A CUDA-capable NVIDIA environment and a matching PyTorch build are required.
The source directory name and upstream commit are part of the reproducibility
contract:

```bash
git clone https://github.com/haosulab/ManiSkill.git source_code/ManiSkill-main
git -C source_code/ManiSkill-main checkout 42b68244c1497cef889b04c4f4a78aa01c927f4e
python -m pip install -e source_code/ManiSkill-main
python -m pip install tensorboard
export MANISKILL_REPO="$PWD/source_code/ManiSkill-main"
```

The recorded environment is Python 3.11, ManiSkill 3.0.1, and PyTorch
2.13.0+cu130. See [`notes/00_setup.md`](notes/00_setup.md) for provenance.

### Cheap checks

```bash
python scripts/inspect_env.py --render-mode none
python scripts/ppo_experiment_b.py --smoke --num-envs 256
python scripts/ppo_experiment_c.py --smoke --num-envs 256
python scripts/ppo_experiment_c_klfix.py --smoke --num-envs 256
python scripts/ppo_experiment_c_klfix.py --validate
```

Smoke runs verify the pipeline only and are not formal evidence.

### Formal training

Formal runs use 1024 parallel environments, 9,984,000 actual environment steps
per seed, and three training seeds. They require CUDA PhysX/rendering and write
to the ignored `runs/` directory:

```bash
# A: privileged-state baseline
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" bash scripts/run_multiseed.sh 0 1 2

# B: RGB + state
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" bash scripts/run_experiment_b.sh

# C: RGB-D + state (frozen Phase-I implementation)
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" bash scripts/run_experiment_c.sh

# C-KLFix: RGB-D + state (post-freeze KL correction)
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" bash scripts/run_experiment_c_klfix.sh
```

Formal runners refuse to overwrite existing run directories. Never substitute
smoke outputs for formal artifacts.

### Recheck the results

```bash
python scripts/summarize_experiment_c_klfix.py
python scripts/analyze_experiment_c_klfix.py
python scripts/verify_experiment_c_klfix.py
pytest -q tests
```

The analyzer checks 585 KL points for each of B/C/C-KLFix, raw evaluations,
training configurations, source files, and artifact hashes before atomically
updating its CSV/JSON outputs. Keep the Pytest scope as `tests` to avoid
collecting the vendored ManiSkill GPU test suite.

## Experiment boundaries

- A receives the simulator's 42D privileged state, including `is_grasped`,
  `obj_pose`, `tcp_to_obj_pos`, and `obj_to_goal_pos`.
- B/C/C-KLFix use visual input plus 28D `qpos(9) + qvel(9) + tcp_pose(7) +
  goal_pos(3)`. Object/contact and relative-geometry fields are removed, but
  clean `goal_pos` remains available.
- C and C-KLFix use base-camera RGB and `int16` millimetre depth. NatureCNN
  divides RGB by 255 and depth by 1024 internally.
- A→B changes observation content, modality, and network architecture, so it is
  not a one-variable causal ablation. B→C is a closer RGB/RGB-D comparison, but
  frozen B/C retain the documented target-KL ordering difference.

The Phase-I boundary is tag `ppo-phase1-abc-2026-09-06`. See
[`notes/09_phase1_freeze.md`](notes/09_phase1_freeze.md). Follow-up studies add
new experiments after that boundary instead of silently changing A/B/C.

## Repository map

```text
notes/                         # setup, protocols, freeze, and experiment notes
scripts/                       # training, evaluation, summaries, analysis, verification
source_code/ManiSkill-main/    # ignored frozen ManiSkill checkout
runs/                          # ignored checkpoints and TensorBoard events
results/
  experiment_a/                # Phase-I A artifacts
  experiment_b/                # Phase-I B artifacts
  experiment_c/                # Phase-I C artifacts
  experiment_c_klfix/          # post-freeze evaluation, KL analysis, acceptance
report/report.md               # Phase-I A/B/C synthesis
review/ppo_review.html         # interactive PPO review material
```

## Further reading

- [`notes/05_observation_audit.md`](notes/05_observation_audit.md): field-level observability audit for A.
- [`notes/06_experiment_b.md`](notes/06_experiment_b.md): frozen B contract.
- [`notes/07_experiment_c.md`](notes/07_experiment_c.md): frozen RGB-D C contract.
- [`notes/08_abc_comparison.md`](notes/08_abc_comparison.md): Phase-I comparison and KL-ordering limitation.
- [`notes/09_phase1_freeze.md`](notes/09_phase1_freeze.md): Phase-I freeze boundary.
- [`notes/10_experiment_c_klfix.md`](notes/10_experiment_c_klfix.md): C-KLFix results and interpretation boundary.

## License

Project scripts and documentation use the [MIT License](LICENSE). ManiSkill,
its assets, and its source checkout retain the upstream license terms.
