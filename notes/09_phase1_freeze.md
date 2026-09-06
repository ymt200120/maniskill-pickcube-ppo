# PPO Phase I Freeze — 2026-09-06

## 1. Freeze Status

As of 2026-09-06, the PPO observation study is frozen as Phase I. The freeze
covers Experiments A, B, and C, their current evaluation artifacts, current
documentation, and frozen results. This is a phase freeze, not a claim that
visual PickCube PPO is solved.

## 2. Frozen Results

These values were checked against the canonical repository artifacts:

| Experiment | Observation | `success_at_end` | Return |
|---|---|---:|---:|
| A | 42D privileged state | 98.33% ± 2.89 pp | 39.611 ± 0.920 |
| B | RGB + 28D state | 13.33% ± 7.64 pp | 23.315 ± 0.988 |
| C | RGB-D + 28D state | 8.33% ± 2.89 pp | 23.017 ± 0.325 |

They are descriptive final-checkpoint results from three training seeds, not
claims of statistical significance, broad generalization, or real-robot
performance.

## 3. What Phase I Established

- The PPO pipeline can reliably solve PickCube under privileged simulator
  state in the frozen Experiment A runs.
- Removing privileged object state and relying on RGB perception dramatically
  increases task difficulty under the current pipeline.
- Adding depth through the current Experiment C representation did not produce
  an observable success improvement under the frozen 10M-step setup.
- Visual RL introduces representation-learning, optimization, and
  partial-observability issues that are absent or greatly reduced in the
  privileged-state baseline.

## 4. Known Limitations / Confounds

- Experiment A uses privileged simulator information.
- B/C still receive clean numerical `goal_pos`.
- B/C use only three training seeds.
- Final quantitative evaluation uses 20 completed episodes per seed.
- B/C are simulation-only.
- Visual policies use simple NatureCNN-based encoders.
- Experiment C uses simple four-channel RGB-D early fusion.
- Depth is normalized using `/1024.0`.
- B/C target-KL early-stop ordering differs in the frozen implementations: B
  checks the forward-pass `approx_kl` before the minibatch optimizer update,
  while C completes that update before applying the stop decision. Both use
  nominal `target_kl=0.1`.
- The C KL value used for that decision is measured before its optimizer step;
  no causal attribution is made between the ordering difference and recorded
  KL spikes, C's low success, or the B/C performance gap.
- B/C's low absolute visual success means the conclusions remain exploratory.

## 5. Untested Hypotheses / Future Weapons

Every item below is an untested Phase II hypothesis or candidate method, not a
Phase I finding.

### Training / optimization

- Larger training budget.
- Improved convergence diagnosis.
- Unified target-KL semantics.

### Actor-Critic representation

- Separate actor/critic encoders.
- Critic stop-gradient into a shared encoder.
- Other representation-sharing strategies.

### Temporal information / POMDP

- Frame stacking.
- RNNs, including GRU or LSTM policies.
- More advanced temporal modeling.

### RGB-D representation

- Improved depth normalization or clipping.
- RGB/depth dual encoders.
- Intermediate or late fusion.
- Point-cloud representations.
- Voxel or sparse-voxel representations.

### Broader policy algorithms

- SAC.
- Visual off-policy RL such as DrQ-style methods.
- HIL-SERL.
- Imitation learning.
- Diffusion Policy.
- Other robot-learning policies.

## 6. Long-term Engineering Target

**Without restoring privileged object-state inputs, achieve approximately 95%
or higher final PickCube success for both RGB and RGB-D policies. Higher is
better.**

This is a future engineering/research target, not a Phase I result and not
necessarily a PPO-only target. Future work may use PPO, SAC, visual RL,
imitation learning, temporal policies, improved representations, or other
methods. The objective is reliable visual manipulation, not proving that PPO
must reach 95%.

## 7. Resume Point

Future work should start from the tagged Phase I freeze rather than silently
modifying the frozen A/B/C experiments.
