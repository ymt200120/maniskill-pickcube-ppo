# A/B/C observation comparison

This note freezes the interpretation boundary for the three PickCube studies.
It complements the full report in [`report/report.md`](../report/report.md)
and does not redefine any experiment or modify its artifacts.

## Observation contract

All experiments use `PickCube-v1`, `normalized_dense` reward, and
`pd_joint_delta_pos` actions. The important difference is what reaches the
policy:

| Experiment | Policy observation | Explicitly excluded | Encoder |
|---|---|---|---|
| A | 42D state: `qpos(9)`, `qvel(9)`, `is_grasped(1)`, `tcp_pose(7)`, `goal_pos(3)`, `obj_pose(7)`, `tcp_to_obj_pos(3)`, `obj_to_goal_pos(3)` | — | Separate actor/critic state MLPs |
| B | RGB `128×128×3` `uint8` + 28D `qpos(9) + qvel(9) + tcp_pose(7) + goal_pos(3)` state | `is_grasped`, `obj_pose`, `tcp_to_obj_pos`, `obj_to_goal_pos` | NatureCNN → 256, state Linear → 256, concatenate 512, separate actor/critic heads |
| C | B plus depth `128×128×1` `int16` millimetres | Same four fields as B | Four-channel NatureCNN → 256, state Linear → 256, concatenate 512, separate actor/critic heads |

B stores RGB as `uint8` and C stores depth as `int16` through rollout. The
network converts RGB with `/255.0`; C converts depth with `/1024.0` and then
concatenates the four channels. B and C share the visual/state feature trunk
between actor and critic, are not asymmetric, and use no pretrained visual
weights.

`goal_pos` is a clean three-dimensional task input in B and C. Retaining it is
deliberate, but it means these experiments are not full real-robot perception:
they do not require detecting or estimating the goal, nor do they model camera
calibration, latency, occlusion, or sensor noise.

## A → B: confounded change

A is a privileged state reference. It gives the policy object pose, object and
goal relative vectors, and a simulator-derived `is_grasped` flag, in addition
to robot state. Its actor and critic are separate MLPs over the 42D vector.

B removes those fields and asks a visual encoder to infer task-relevant
information from RGB while retaining only 28D proprioception/task state. The
network also changes from separate state MLPs to a shared NatureCNN/state
fusion trunk with actor and critic heads. Therefore A→B changes at least:

1. information content and observability;
2. input modality and representation learning burden;
3. encoder and actor/critic parameterization.

The A result (final `success_at_end` 100% / 100% / 95%) and B result (15% /
5% / 20%) document an empirical gap under the frozen runs. They do not isolate
“vision” as a single causal variable, and they should not be read as a direct
real-robot transfer estimate.

## B → C: closest-to-single-variable RGB/RGB-D contrast

C keeps B's 28D state, camera resolution, nominal PPO hyperparameters and
training budget, feature widths, seeds, evaluation seed, and 20-episode final
evaluation. Depth is the intended primary observation change: three RGB channels
versus RGB plus one aligned depth channel. The added input channel changes the
first convolution's parameter count slightly. C's depth is raw `int16`
millimetres in the observation contract; only the network applies `/1024.0`.
The nominal PPO settings are aligned, but the target-KL early-stop ordering is
a known implementation confound: B computes
`approx_kl` from the minibatch forward pass and checks it before `backward()` and
`optimizer.step()`, whereas C computes the same pre-step metric, then runs
`backward()` and `optimizer.step()`, and only afterward computes/checks
`target_kl_exceeded`. Thus `target_kl=0.1` does not imply identical update
behavior, and the recorded C metric is not a post-step measurement.

This is the intended primary depth comparison, but it remains descriptive rather
than a perfect depth-only control.

The final results are:

| Metric | B (RGB + state) | C (RGB-D + state) |
|---|---:|---:|
| `success_once` mean ± sample SD | 18.33% ± 5.77 pp | 11.67% ± 5.77 pp |
| `success_at_end` mean ± sample SD | 13.33% ± 7.64 pp | 8.33% ± 2.89 pp |
| Mean return ± sample SD | 23.315 ± 0.988 | 23.017 ± 0.325 |
| Per-seed final `success_at_end` | 15% / 5% / 20% | 10% / 5% / 10% |

The supported conclusion is narrow: under the frozen 10M-step PPO protocol,
adding depth did not produce an observable final-success improvement. This is
not evidence that depth is harmful in general. A four-channel first layer,
depth scaling, representation capacity, and finite optimization budget remain
part of the tested implementation.

## Interpretation boundaries

- A is a privileged-state baseline, not a vision baseline.
- A→B is not a one-variable ablation; no strict causal attribution is made.
- B→C is the closest-to-single-variable modality comparison, but it still
  describes one frozen implementation and budget, including the known target-KL
  early-stop ordering confound. The ordering does not establish a cause for the
  observed KL spikes or the B/C performance gap.
- Three seeds and 20 episodes per seed are insufficient for broad statistical
  or stability claims. No significance test is reported.
- `success_once` can exceed `success_at_end` because temporary placement does
  not guarantee the cube remains placed at the end.
- Return and success answer different questions: dense shaping can yield a
  useful return without final success.
- None of A, B, or C establishes real-robot performance or sim-to-real
  transfer.

## Open questions

1. How much of A's advantage comes from direct object-relative vectors versus
   the contact flag, and what is the result when each is removed separately?
2. Can B/C receive a realistically estimated goal instead of clean `goal_pos`
   while preserving a well-defined task interface?
3. Does more training, stronger visual augmentation, or a different depth
   encoding change the B/C relationship without changing the observation
   fields?
4. Where do failed episodes break down—approach, grasp, lift, transport, or
   holding—and do synchronized traces explain the B/C difference?
5. How do sensor noise, latency, camera pose, occlusion, and calibration alter
   each contract outside simulation?
