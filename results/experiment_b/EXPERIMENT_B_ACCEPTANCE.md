# Experiment B Final Read-Only Acceptance

Date: 2026-09-06 (Asia/Shanghai)

## Verdict

**Experiment B technical acceptance: PASS. The low RGB success rate is treated as the experimental result, not as an implementation failure.**

The Experiment B-specific acceptance suite passed 61/61 tests. All three formal runs are complete, mutually consistent under the frozen protocol, independently initialized, loadable, finite, and backed by exactly 20 raw completed evaluation episodes per seed. The raw episode data independently reproduces the existing CSV.

There are two non-blocking warnings and one documentation gap:

- **WARNING — transient approximate-KL spikes:** maximum approximate KL is 0.636897 for seed 0, 8.041931 for seed 1, and 1.306408 for seed 2, above the target of 0.1. Neighboring/following updates return close to the target, all recorded values remain finite, value loss remains bounded, explained variance finishes near 0.95, and training completes. This is a training-dynamics warning, not evidence of a broken artifact.
- **WARNING — limited qualitative evidence:** quantitative final evaluation intentionally disabled video. Behavior inspection therefore uses the identically sampled stage-0/stage-7 training-evaluation videos, not cherry-picked final-evaluation episodes.
- **Reporting/documentation gap:** `notes/06_experiment_b.md` still contains pending placeholders although the formal artifacts exist. It was not edited during this acceptance. The gap does not change the formal JSON, CSV, checkpoints, or this acceptance result.

The repository-wide `python -m pytest -v` gate is discussed separately under **Test execution**. It encountered failures in the vendored ManiSkill upstream test tree and was stopped as required; this does not overturn the 61/61 Experiment B-specific checks, but it remains an unresolved repository-level warning.

## 1. Environment and baseline

- Project: `/home/ymt200120/Documents/ManiSkill_Intro/maniskill-pickcube-summer`
- Git HEAD: `67a4b5eecccc7da09179dda0823ddb265909c2f8`
- Shell: `zsh`
- Python: `/home/ymt200120/miniforge3/envs/maniskill/bin/python`, Python 3.11.15
- PyTorch: `2.13.0+cu130`; reported CUDA build: 13.0
- No `CONDA_PREFIX`, `CONDA_DEFAULT_ENV`, or `VIRTUAL_ENV` was exported in the acceptance shell; the interpreter was selected explicitly.
- A plain interactive import resolves ManiSkill to `/home/ymt200120/miniforge3/envs/maniskill/lib/python3.11/site-packages/mani_skill/__init__.py`.
- The formal run manifests prove that training and evaluation inserted and resolved the frozen source tree at `/home/ymt200120/Documents/ManiSkill_Intro/maniskill-pickcube-summer/source_code/ManiSkill-main/mani_skill/__init__.py`. Re-import with that source root first on `PYTHONPATH` resolves to the same recorded file.
- The worktree was already dirty before this acceptance. Pre-existing modifications/untracked experiment files were preserved; no commit or push was made.

Formal-source evidence common to all seeds:

- Contract SHA-256: `1ce2618c023cc1c44321d20892229bd29984da551752b9922475ce0eacfff564`
- Experiment script SHA-256: `a9aecd67935737c9a5de8eceb27f5c6cce86e30552e4704e134db939114f10bd`
- Frozen PPO baseline: `3fa4818861d428480244aae889bc679b2c8e89b59d6289014003c266a84dbab0`
- `pick_cube.py`: `53bfed0229cd4de2c7e363e7f3c531d5c5c84803c28e1345a2aea1a4972f3168`
- `base_agent.py`: `1f5696f20a6bf4a10f4309315794b4a70bd418c9cc339e9aad118104d0f662ec`
- `sapien_env.py`: `bb9ab4983182a1c6d96c6bfe8bd7af5a2c5abe5b4fd4a8457c41cbb7e55b0017`
- `common.py`: `214672cc1ae2a9bb5302bde21b212450539d8cb3a9ec64f34e8f1e3f78256387`

### Formal runs and artifacts

Only the following three directories are treated as formal. `runs/interrupted/experiment_b_pickcube_s1_1024envs_10m_interrupted_iter189/` and `seed1_train_interrupted_iter189.log` are explicitly excluded.

| Seed | Formal run / actual steps | Final checkpoint SHA-256 | TensorBoard SHA-256 | Raw evaluator SHA-256 | Config SHA-256 |
|---:|---|---|---|---|---|
| 0 | `runs/experiment_b_pickcube_s0_1024envs_10m/` / 9,984,000 | `920c5db375d044a25ff2d9f9b693c3720aeb035acb9c3b90eb42d3741c3d7a53` | `ed184f811877e7afebff1ec91804e06f64b7301702af615d8477c64f296767dd` | `5db116fd62cc3974fe78f28bf2fad62ecf6bffa162a5f51696fd02e37580930b` | `608e756c940377457b99876e3c51c13070d9bd9259928f18f7a27d02bb9bf9f0` |
| 1 | `runs/experiment_b_pickcube_s1_1024envs_10m/` / 9,984,000 | `a89f7a7e86d5f144e3e2867f147b143bda3a12273e597c256a3082c88e574af2` | `672ae619a75b16f34bedb9a60a72b34c88f59e84ef1f09c6201794aedcb1e277` | `346aa631931fc671fc33c724dac95ecb8be7bbe094e80cca72fa0110df3c38d3` | `939b5f649c450e54d3528435fc72ac94780feb7a89289497ccc1897edac712b5` |
| 2 | `runs/experiment_b_pickcube_s2_1024envs_10m/` / 9,984,000 | `be8eaf1e9d530673dbbf3728b3557b88dacf528729e83aa82ed705409cb6d53a` | `709a70a5b023e9fb8124eb43be84c35f2b7f86d9faf3911ecea4e72f6ced18cd` | `bd3783e96faa8d1fbbe604430eeebb3edf04d138cc0ead4a6714812f9dd73ebd` | `27a56e3667439fbd2ad640988d7e1b1ac5098ef76549265de006e9e85b07f98b` |

Paths within each formal run are `final_ckpt.pt`, `events.out.tfevents.*`, `run_config.json`, and `videos/0.mp4` through `videos/7.mp4`. Raw evaluator files are `results/experiment_b/evaluations/seed{0,1,2}.json`; training/evaluation logs are under `results/experiment_b/logs/`; the shared summary is `results/experiment_b/pickcube_experiment_b_summary.csv` with SHA-256 `061ec0ec17a363878556f7b5f2c3510d3595632b19eb6535cdce7b3ad5bf8117`.

The aggregate digest of every file under the three formal run directories and `results/experiment_b/`, excluding this newly created acceptance report, was `1962f179524240cb996eef46b841e4c3853d3cb862123abd82553913a601bd3f` both before and after testing.

## 2. Technical acceptance

| Check | Status | Evidence |
|---|---|---|
| Observation correctness | **PASS** | RGB is `(N,128,128,3)` `uint8`. State is exactly `qpos[9] + qvel[9] + tcp_pose[7] + goal_pos[3] = 28`, checked by distinct synthetic values and exact tensor equality. |
| No privileged state leakage | **PASS** | Policy output contains only `rgb` and `state`; changing `is_grasped`, `obj_pose`, `tcp_to_obj_pos`, and `obj_to_goal_pos` leaves the policy observation unchanged. Both structured and frozen flattened slicing paths are tested. |
| Rollout/encoder dtype boundary | **PASS** | `DictArray` retains RGB as `uint8`; a forward pre-hook confirms the CNN receives exact `rgb.float().permute(0,3,1,2) / 255.0`, without mutating storage. |
| Protocol frozen | **PASS** | Formal config and command match all requested July protocol fields and derived capacity arithmetic; no unauthorized difference was found. |
| Seed independence | **PASS** | Formal seeds are exactly 0, 1, 2. Configs are identical after removing seed/run directory. All manifests have `checkpoint: null` and commands omit `--checkpoint`. Initial `ckpt_1.pt` hashes are distinct (`c360...c913`, `a8ef...e1a5`, `0be5...f26`). |
| Checkpoint integrity | **PASS** | Each final checkpoint loads on CPU as a strict model state dict with exactly 19 tensor keys and 2,972,849 parameters; key/shape/dtype signatures agree and all floating values are finite. Temporary-directory save/reload preserves deterministic actions exactly. |
| 20-episode evaluator integrity | **PASS** | Every raw JSON has `completed_episodes=20` and 20 actual samples for every metric. Evaluation is deterministic, seed 0, one environment, and `capture_video=false`; completed episodes are collected from final-info masks, not inferred from step count. |
| Raw-to-summary recomputation | **PASS** | All per-seed means and cross-seed sample standard deviations were recomputed from raw samples and match the CSV within floating-point tolerance. CSV includes both `success_once` and `mean_reward`; there is no summary-column omission. |
| TensorBoard sanity | **WARNING** | All scalar streams are finite, strictly step-ordered, nonduplicated, and complete, with plausible learning and stable LR/value fit. Transient KL spikes exceed target; see below. |
| Behavior sanity | **PASS (limited evidence)** | Fixed early/late stage-video samples show late policies approaching/contacting the cube and attempting grip/lift/transport, rather than ignoring it, fixed-direction crashing, or pure random jitter. Evidence is qualitative stage evaluation only. |
| Artifact completeness | **PASS** | Three formal configs, final checkpoints, event files, formal logs, raw JSONs, videos, and summary CSV are present. Protected hashes remained unchanged. Stale narrative documentation is recorded separately as a gap. |

### Frozen PPO protocol checked

`PickCube-v1`; `physx_cuda`; `pd_joint_delta_pos`; `normalized_dense`; reward scale 1.0; learning rate 3e-4; Adam epsilon 1e-5; no LR annealing; gamma 0.8; GAE lambda 0.9; infinite-horizon GAE (`finite_horizon_gae=false`); normalized advantages; clip coefficient 0.2; unclipped value loss; entropy coefficient 0; value coefficient 0.5; max gradient norm 0.5; target KL 0.1; 1024 environments; 50 rollout steps; 32 minibatches; 8 update epochs; requested 10,000,000 timesteps; eval frequency 25; deterministic Torch; no starting checkpoint; no W&B (`track=false`).

Derived values are exact: batch size `1024 * 50 = 51,200`; minibatch size `51,200 / 32 = 1,600`; iterations `floor(10,000,000 / 51,200) = 195`; completed steps `195 * 51,200 = 9,984,000`.

Training logs contain 195 epoch entries. Their printed epoch-195 step is the pre-update 9,932,800 boundary; TensorBoard's update and time series include the completed post-update step 9,984,000. This is consistent rather than a short run.

## 3. Scientific result

Values below were recomputed directly from each raw episode sample array, not copied from the summary CSV or prompt.

| Training seed | Episodes | success_once | success_at_end | Mean return | Mean reward | Mean episode length |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 3/20 = 0.1500 | 3/20 = 0.1500 | 23.763675 | 0.4752735 | 50 |
| 1 | 20 | 3/20 = 0.1500 | 1/20 = 0.0500 | 22.182066 | 0.4436413 | 50 |
| 2 | 20 | 5/20 = 0.2500 | 4/20 = 0.2000 | 23.999161 | 0.4799832 | 50 |
| Three-seed mean | 60 total | 0.183333 | 0.133333 | 23.314967 | 0.4662993 | 50 |
| Sample standard deviation | — | 0.057735 | 0.076376 | 0.988161 | 0.0197632 | 0 |

Thus final success-at-end is **13.33% ± 7.64 percentage points** and return is **23.315 ± 0.988** across training seeds (sample standard deviation).

### TensorBoard observations

- All formal update tags contain exactly 195 points at steps 51,200 through 9,984,000. Evaluation tags contain eight points from step 0 through 8,960,000 at the configured 25-iteration interval.
- Seed 1's formal event file is distinct from the archived interrupted event file. Its evaluation begins at global step 0, its update sequence begins at 51,200, and there are no duplicate/decreasing steps or wall-time reversal. The archived stream stops below 9,984,000 and predates the formal restart.
- Mean of the first ten versus last ten recorded training episodes shows clear learning:
  - seed 0 return 5.442 → 19.944; reward 0.1088 → 0.4259;
  - seed 1 return 4.865 → 19.884; reward 0.0981 → 0.4305;
  - seed 2 return 5.404 → 20.315; reward 0.1081 → 0.4254.
- Explained variance improves from initially negative values to 0.9515, 0.9589, and 0.9594 at the final update. Value-loss maxima remain small (0.0268, 0.0252, 0.0249). Policy losses remain finite and bounded; entropy decreases as expected. Learning rate remains 0.0003 throughout.
- Approximate-KL maxima and immediate neighbors are:
  - seed 0: iteration 152, 0.636897 (previous 0.115670; next 0.101820);
  - seed 1: iteration 130, 8.041931 (previous 0.147569; next 0.114989);
  - seed 2: iteration 76, 1.306408 (previous 0.224831; next 0.061143).
  These are conspicuous optimizer-step excursions and justify a warning. They do not coincide with NaN/Inf, loss explosion, event-stream corruption, or failure to complete.

### Representative behavior check

The fixed sampling rule used stage videos 0 and 7 for every seed, the same frame indices (0, 10, 20, 30, 40, 49/50), and the same grid tiles rather than selecting successful episodes. Early behavior is largely stationary/untrained. Late behavior is task-relevant: the arm approaches and contacts the cube, attempts grasping, and sometimes lifts before failing to hold or transport reliably. The sample does not show complete cube neglect, identical fixed-direction collisions, or purely random oscillation.

Because the formal quantitative evaluator correctly has video disabled, these stage videos are supporting sanity evidence only. Quantitative conclusions come solely from the raw 20-episode JSONs.

## 4. Test execution

Pytest was unavailable in the conda environment, so pytest 9.1.1 was installed only under `/tmp/experiment-b-acceptance-pytest` and exposed via `PYTHONPATH`; the environment and project dependency files were not modified.

Experiment B-specific command:

```text
PYTHONPATH=/tmp/experiment-b-acceptance-pytest PYTHONDONTWRITEBYTECODE=1 /home/ymt200120/miniforge3/envs/maniskill/bin/python -m pytest -v tests/test_experiment_b_observation.py tests/test_experiment_b_protocol.py tests/test_experiment_b_model.py tests/test_experiment_b_checkpoint.py tests/test_experiment_b_artifacts.py tests/test_experiment_b_tensorboard.py
```

Result: **61 collected, 61 passed, 0 failed, 0 skipped** in 8.62 seconds.

The required repository-wide command was then run with the same isolated pytest path:

```text
python -m pytest -v
```

It collected **490 tests**. Before reaching the project Experiment B tests, the vendored `source_code/ManiSkill-main/tests/` suite reported failures in:

- `tests/structs/test_actor.py::test_actor_pose`
- `tests/structs/test_actor.py::test_actor_pose_gpu`
- `tests/structs/test_link.py::test_link_pose`
- `tests/structs/test_link.py::test_link_pose_gpu`
- `tests/test_downloads.py::test_download_asset_all`

At least 16 upstream tests had passed, 5 had failed, and 0 had been skipped at the captured stopping point; `test_download_demo_all` had started. In accordance with the instruction to stop at the reporting stage upon failure, the run was interrupted before further upstream download/system tests executed. Therefore a completed-suite passed/failed/skipped total does not exist; the exact complete count is **490 collected, execution incomplete after observed 16 passed / 5 failed / 0 skipped**. No attempt was made to fix or further diagnose these upstream failures.

Classification: **non-blocking repository-level warning for Experiment B acceptance**, because all failures appeared in the vendored upstream suite before the independently completed Experiment B acceptance tests, and the protected Experiment B artifacts remained byte-identical. It would be blocking only for a policy requiring every vendored upstream test to pass in this host environment.

## 5. Integrity and issue classification

### Blocking issues

- None for using Experiment B as the formal result under its frozen protocol.

### Non-blocking warnings

- Transient approximate-KL excursions, especially seed 1's 8.041931 peak.
- Repository-wide pytest is not green in the current host environment because of the listed vendored upstream failures; it was stopped without remediation.
- Qualitative behavior evidence is limited to fixed-rule stage-evaluation videos.

### Reporting/documentation gaps

- `notes/06_experiment_b.md` still says results/runtime/hashes are pending. This acceptance report and the formal machine-readable artifacts supersede those placeholders for audit purposes; the stale note was intentionally not edited.

### Protected-artifact guarantee

No Experiment B training implementation, evaluator, PPO parameter, checkpoint, training/evaluation log, TensorBoard event, raw JSON, summary CSV, or formal video was changed. No seed was trained or re-evaluated. No commit or push was performed.
