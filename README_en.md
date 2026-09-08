[中文](README.md) | [English](README_en.md)

# ManiSkill PickCube PPO study

Reproducible ManiSkill PickCube PPO study comparing privileged state, RGB +
proprioception, and RGB-D + proprioception across three training seeds.

The repository keeps three experiments under one task and one nominal 10M-step
PPO configuration:

| Experiment | Policy input | Final `success_at_end` by training seed | Mean ± sample SD | Mean return |
|---|---|---:|---:|---:|
| A | 42D privileged state; separate actor/critic MLPs | 100% / 100% / 95% | 98.33% ± 2.89 pp | 39.611 ± 0.920 |
| B | RGB `128×128×3` `uint8` + 28D state | 15% / 5% / 20% | 13.33% ± 7.64 pp | 23.315 ± 0.988 |
| C | B + depth `128×128×1` `int16` | 10% / 5% / 10% | 8.33% ± 2.89 pp | 23.017 ± 0.325 |

Every final checkpoint was evaluated deterministically on evaluation seed 0,
one environment, and 20 completed episodes. `success_once` means success at
least once during an episode; `success_at_end` is the final-step measure.
These are descriptive results for this frozen protocol, not claims of broad
generalization or statistical significance.

## Quick start

The commands below assume a CUDA-capable NVIDIA installation. The source
checkout is intentionally named `source_code/ManiSkill-main`; the repository
records the upstream anchor commit `42b68244c1497cef889b04c4f4a78aa01c927f4e`.
The experiment scripts additionally verify hashes of the files they use.

```bash
git clone https://github.com/haosulab/ManiSkill.git source_code/ManiSkill-main
git -C source_code/ManiSkill-main checkout 42b68244c1497cef889b04c4f4a78aa01c927f4e
python -m pip install -e source_code/ManiSkill-main
python -m pip install tensorboard
export MANISKILL_REPO="$PWD/source_code/ManiSkill-main"
```

Install a PyTorch build matching the local CUDA driver before installing the
editable ManiSkill checkout. The recorded environment is Python 3.11,
ManiSkill 3.0.1, and PyTorch 2.13.0+cu130; see
[`notes/00_setup.md`](notes/00_setup.md) for the provenance notes.

### 1. Environment verification (cheap)

This creates no training run and checks that `PickCube-v1` can reset and take
a step:

```bash
python scripts/inspect_env.py --render-mode none
```

### 2. Smoke test (short, not a formal result)

Use a small rollout/update budget to check the training path. This is only a
pipeline check and must not be compared with the formal A/B/C results:

```bash
python scripts/ppo_experiment_b.py --smoke --num-envs 256
# Optional RGB-D wrapper check:
python scripts/ppo_experiment_c.py --smoke --num-envs 256
```

### 3. Formal training (expensive)

Formal runs use 1024 parallel environments, 9,984,000 actual environment
steps per seed, and three training seeds. They require a CUDA PhysX/rendering
setup and write checkpoints under `runs/`:

```bash
# A: official ManiSkill PPO state baseline
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" \
  bash scripts/run_multiseed.sh 0 1 2

# B: RGB + proprioception
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" \
  bash scripts/run_experiment_b.sh

# C: RGB-D + proprioception
MANISKILL_REPO="$PWD/source_code/ManiSkill-main" \
  bash scripts/run_experiment_c.sh
```

Do not use a smoke run as evidence for the report. The formal B/C runners
refuse to overwrite their run and result directories; all formal A/B/C
evaluations use 20 completed episodes per training seed.

## Repository map

```text
README.md
notes/                         # setup, task, protocol, and observation audits
scripts/                       # verification, runners, evaluators, summaries
source_code/ManiSkill-main/    # ignored frozen ManiSkill checkout
runs/                          # ignored checkpoints and TensorBoard output
results/
  experiment_a/{curves,logs,tables,traces,videos}/
  experiment_b/{evaluations,logs}/
  experiment_c/{evaluations,logs}/
report/report.md               # current A/B/C technical report
report/experiment_a_baseline_report.md  # historical A-only report
review/ppo_review.html         # interactive PPO review material
```

The A artifact migration is intentional: old baseline outputs now live below
`results/experiment_a/` so they cannot be confused with B or C. The historical
report is retained as [`report/experiment_a_baseline_report.md`](report/experiment_a_baseline_report.md);
the new synthesis is [`report/report.md`](report/report.md), and the focused
comparison note is [`notes/08_abc_comparison.md`](notes/08_abc_comparison.md).

**Post-freeze follow-up:** [`notes/10_experiment_c_klfix.md`](notes/10_experiment_c_klfix.md)
records the completed C-KLFix study and its independent
[`technical acceptance`](results/experiment_c_klfix/EXPERIMENT_C_KLFIX_ACCEPTANCE.md).

## Observation boundary

Experiment A receives the simulator's 42D state, including `is_grasped`,
`obj_pose`, `tcp_to_obj_pos`, and `obj_to_goal_pos`; it is a privileged-state
baseline. Experiments B and C retain only 28D `qpos(9) + qvel(9) +
tcp_pose(7) + goal_pos(3)` alongside visual input. B and C therefore remove
the object/contact and relative-geometry fields, but `goal_pos` remains a
clean task input rather than a complete real-robot perception problem. C adds
depth and normalizes RGB by 255 and depth by 1024 inside its four-channel
NatureCNN.

The A-to-B change is not a one-variable causal ablation: observation content,
network architecture, and input modality all change. B-to-C is the closer RGB
versus RGB-D contrast, but the only supported claim is what happened under the
frozen 10M-step protocol. **Implementation caveat:** B and C share the same
nominal PPO hyperparameters and training budget, but a post-hoc audit found a
target-KL early-stop ordering difference in their frozen implementations; see
[`notes/08_abc_comparison.md`](notes/08_abc_comparison.md).

## Existing experiment documentation

- [`notes/05_observation_audit.md`](notes/05_observation_audit.md): A's 42D
  field-by-field observability audit.
- [`notes/06_experiment_b.md`](notes/06_experiment_b.md): B's frozen contract,
  runner, and acceptance record.
- [`notes/07_experiment_c.md`](notes/07_experiment_c.md): C's frozen RGB-D
  contract, results, and acceptance record.
- [`report/report.md`](report/report.md): unified research report and
  interpretation boundaries.

## License

Project scripts and documentation use the [MIT License](LICENSE). ManiSkill,
its assets, and its source checkout retain the license terms of the upstream
project.
