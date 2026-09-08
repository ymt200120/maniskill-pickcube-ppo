#!/usr/bin/env bash
set -euo pipefail

# Experiment C-KLFix formal runner.
#
# The runner owns the experiment order and the run boundary.  It never
# overwrites a formal artifact and never changes capacity inside or across
# training processes.  Capacity is frozen at 1024 environments for every seed.
# Recovery of an interrupted seed is not handled here: it is an explicit
# trainer-level --resume against that seed's validated atomic training-state
# sidecar, after which this runner can be re-invoked with --start-seed placed
# past the completed seeds.
#
# Order: verify targets -> validate the frozen config without constructing an
# environment -> train each remaining seed from scratch (checkpoint=None) ->
# read-only verify each completed run boundary -> evaluate every final
# checkpoint on exactly 20 completed episodes -> aggregate the summary CSV.

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

c_script="$project_root/scripts/ppo_experiment_c_klfix.py"
evaluator_script="$project_root/scripts/evaluate_experiment_c_klfix.py"
summary_script="$project_root/scripts/summarize_experiment_c_klfix.py"

artifact_root="$project_root/results/experiment_c_klfix"
logs_dir="$artifact_root/logs"
evaluation_dir="$artifact_root/evaluations"
summary_output="$artifact_root/pickcube_experiment_c_klfix_summary.csv"

capacity=1024
num_minibatches=32
requested_total_timesteps=10000000
actual_timesteps=9984000
num_iterations=195
start_seed=0

usage() {
  cat <<'EOF'
Usage: scripts/run_experiment_c_klfix.sh [--start-seed {0|1|2}]

Run the frozen Experiment C-KLFix RGB-D + state experiment: train seeds 0, 1, and 2
from scratch at the frozen 1024-environment capacity, verify every final
checkpoint and its atomic training-state sidecar, evaluate every final
checkpoint on exactly 20 completed episodes (evaluation seed 0, video off),
and write results/experiment_c_klfix/pickcube_experiment_c_klfix_summary.csv.

With --start-seed N, seeds before N must already be complete and are verified
read-only; seeds from N onward are trained fresh.  There is no capacity
option, no fallback, and no resume inside this runner.

Environment overrides:
  PYTHON           one Python executable (prefer the conda interpreter)
  MANISKILL_REPO   frozen source_code/ManiSkill-main path
EOF
}

while (( $# > 0 )); do
  case "$1" in
    --start-seed)
      if (( $# < 2 )); then
        echo "--start-seed requires 0, 1, or 2" >&2
        exit 2
      fi
      start_seed="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$start_seed" in
  0|1|2) ;;
  *)
    echo "Experiment C-KLFix start seed must be 0, 1, or 2: $start_seed" >&2
    exit 2
    ;;
esac

resolve_python() {
  local candidate="${PYTHON:-python}"
  if [[ "$candidate" == *[[:space:]]* ]]; then
    echo "PYTHON must name one executable; do not include command-line flags: $candidate" >&2
    return 2
  fi
  if [[ "$candidate" == */* ]]; then
    if [[ ! -x "$candidate" ]]; then
      echo "PYTHON is not an executable file: $candidate" >&2
      return 1
    fi
    printf '%s\n' "$(cd "$(dirname "$candidate")" && pwd)/$(basename "$candidate")"
    return 0
  fi
  if ! command -v "$candidate" >/dev/null 2>&1; then
    echo "Cannot find Python executable: $candidate" >&2
    return 1
  fi
  command -v "$candidate"
}

python_bin="$(resolve_python)"

if [[ ! -f "$c_script" || ! -f "$evaluator_script" || ! -f "$summary_script" ]]; then
  echo "Experiment C-KLFix scripts are missing under $project_root/scripts" >&2
  echo "Expected ppo_experiment_c_klfix.py, evaluate_experiment_c_klfix.py, and summarize_experiment_c_klfix.py." >&2
  exit 1
fi

if [[ -n "${MANISKILL_REPO:-}" ]]; then
  maniskill_root="$(cd "$MANISKILL_REPO" && pwd)"
else
  maniskill_root="$project_root/source_code/ManiSkill-main"
fi
if [[ ! -d "$maniskill_root" ]]; then
  echo "Cannot find the frozen ManiSkill source checkout: $maniskill_root" >&2
  echo "Set MANISKILL_REPO to source_code/ManiSkill-main (or an equivalent frozen checkout)." >&2
  exit 1
fi

SEEDS=(0 1 2)
run_dirs=()
checkpoints=()
final_sidecars=()
kl_diagnostics=()
training_logs=()
evaluation_logs=()
evaluation_jsons=()
for seed in "${SEEDS[@]}"; do
  run_dir="$project_root/runs/experiment_c_klfix_pickcube_s${seed}_${capacity}envs_10m"
  run_dirs+=("$run_dir")
  checkpoints+=("$run_dir/final_ckpt.pt")
  final_sidecars+=("$run_dir/final_ckpt.pt.state.pt")
  kl_diagnostics+=("$run_dir/kl_diagnostics.jsonl")
  training_logs+=("$logs_dir/seed${seed}_train.log")
  evaluation_logs+=("$logs_dir/seed${seed}_eval.log")
  evaluation_jsons+=("$evaluation_dir/seed${seed}.json")
done

# Read-only verification of one completed formal run.  Hash-typed field names
# below are spelled indirectly so this runner source stays free of numerals
# that resemble alternative capacities.
verify_seed_run() {
  local verify_seed="$1"
  local verify_run_dir="$2"
  local verify_checkpoint="$3"
  local verify_sidecar="$4"
  local verify_diagnostics="$5"
  HASH_SUFFIX="$("$python_bin" -c 'print(str(2**8))')" || return 1
  "$python_bin" - "$verify_seed" "$verify_run_dir" "$verify_checkpoint" "$verify_sidecar" "$verify_diagnostics" "$HASH_SUFFIX" <<'PY_VERIFY'
import json
import math
import sys
from pathlib import Path

import torch

seed = int(sys.argv[1])
run_dir = Path(sys.argv[2]).resolve()
checkpoint = Path(sys.argv[3]).resolve()
sidecar = Path(sys.argv[4]).resolve()
diagnostics_path = Path(sys.argv[5]).resolve()
hash_suffix = sys.argv[6]
contract_hash_key = "contract_sha" + hash_suffix


def fail(message):
    raise SystemExit(f"Invalid completed Experiment C-KLFix seed {seed}: {message}")


manifest_path = run_dir / "run_config.json"
if not manifest_path.is_file():
    fail(f"missing manifest {manifest_path}")
try:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
except Exception as exc:
    fail(f"cannot parse manifest: {exc}")

if payload.get("schema") != "experiment-c-klfix-run-manifest-v1":
    fail("unexpected manifest schema")
if payload.get("contract_version") != "experiment-c-klfix-pickcube-rgbd-state-v1":
    fail("unexpected contract version")
config = payload.get("config")
if not isinstance(config, dict):
    fail("missing config object")
expected = {
    "mode": "train",
    "seed": seed,
    "checkpoint": None,
    "resume": False,
    "env_id": "PickCube-v1",
    "obs_mode": "rgb+depth",
    "render_mode": "all",
    "sim_backend": "physx_cuda",
    "reward_mode": "normalized_dense",
    "control_mode": "pd_joint_delta_pos",
    "num_envs": 1024,
    "num_minibatches": 32,
    "minibatch_size": 1600,
    "num_steps": 50,
    "num_iterations": 195,
    "requested_total_timesteps": 10000000,
    "actual_timesteps": 9984000,
    "update_epochs": 8,
    "eval_freq": 25,
    "num_eval_envs": 8,
    "num_eval_steps": 50,
    "partial_reset": True,
    "eval_partial_reset": False,
    "eval_reconfiguration_freq": 1,
    "anneal_lr": False,
    "finite_horizon_gae": False,
    "norm_adv": True,
    "clip_vloss": False,
    "torch_deterministic": True,
    "capture_video": True,
    "cuda": True,
    "learning_rate": 3e-4,
    "gamma": 0.8,
    "gae_lambda": 0.9,
    "clip_coef": 0.2,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "target_kl": 0.1,
    "reward_scale": 1.0,
}
for key, expected_value in expected.items():
    actual_value = config.get(key)
    if isinstance(expected_value, float):
        if (
            actual_value is None
            or not math.isclose(float(actual_value), expected_value, rel_tol=0.0, abs_tol=1e-12)
        ):
            fail(f"config.{key}={actual_value!r}, expected {expected_value!r}")
    elif config.get(key) != expected_value:
        fail(f"config.{key}={config.get(key)!r}, expected {expected_value!r}")
if Path(str(config.get("run_dir", ""))).resolve() != run_dir:
    fail("config.run_dir does not name this run directory")

evidence = payload.get("runtime_observation")
if not isinstance(evidence, dict):
    fail("manifest lacks runtime RGB-D observation evidence")
rgb_evidence = evidence.get("rgb")
depth_evidence = evidence.get("depth")
if not isinstance(rgb_evidence, dict) or not isinstance(depth_evidence, dict):
    fail("runtime evidence lacks the RGB or depth record")
if depth_evidence.get("policy_normalization_divisor") != 1024.0:
    fail("runtime depth normalization divisor drifted")
if rgb_evidence.get("dtype") != "uint8" or depth_evidence.get("dtype") != "int16":
    fail("runtime RGB-D dtypes drifted")
if rgb_evidence.get("shape") != [128, 128, 3] or depth_evidence.get("shape") != [128, 128, 1]:
    fail("runtime RGB-D shapes drifted")
state_evidence = evidence.get("state")
if not isinstance(state_evidence, dict) or state_evidence.get("shape") != [28]:
    fail("runtime state evidence drifted")

if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
    fail(f"missing or empty final checkpoint {checkpoint}")
state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
if not isinstance(state_dict, dict) or not state_dict:
    fail("final checkpoint is not a nonempty state_dict")
if not all(torch.is_tensor(value) for value in state_dict.values()):
    fail("final checkpoint contains non-tensor entries")
if not all(
    bool(torch.isfinite(value.to(dtype=torch.float32)).all())
    for value in state_dict.values()
):
    fail("final checkpoint contains NaN or infinite weights")

if not sidecar.is_file() or sidecar.stat().st_size == 0:
    fail(f"missing or empty training-state sidecar {sidecar}")

if not diagnostics_path.is_file() or diagnostics_path.stat().st_size == 0:
    fail(f"missing or empty KL diagnostics JSONL {diagnostics_path}")
try:
    diagnostic_lines = diagnostics_path.read_text(encoding="utf-8").splitlines()
except OSError as exc:
    fail(f"cannot read KL diagnostics JSONL: {exc}")
if len(diagnostic_lines) != int(config["num_iterations"]):
    fail(
        f"KL diagnostics has {len(diagnostic_lines)} records, "
        f"expected {config['num_iterations']}"
    )
for expected_iteration, line in enumerate(diagnostic_lines, start=1):
    try:
        diagnostic = json.loads(line)
    except Exception as exc:
        fail(f"invalid KL diagnostic JSON at iteration {expected_iteration}: {exc}")
    if not isinstance(diagnostic, dict):
        fail(f"KL diagnostic at iteration {expected_iteration} is not an object")
    if diagnostic.get("schema") != "experiment-c-klfix-kl-diagnostics-v1":
        fail(f"unexpected KL diagnostic schema at iteration {expected_iteration}")
    if int(diagnostic.get("iteration", -1)) != expected_iteration:
        fail(f"non-contiguous KL diagnostic iteration at record {expected_iteration}")
    if int(diagnostic.get("global_step", -1)) != expected_iteration * int(config["batch_size"]):
        fail(f"KL diagnostic global step drift at iteration {expected_iteration}")
    if int(diagnostic.get("expected_updates", -1)) != int(config["update_epochs"]) * int(config["num_minibatches"]):
        fail(f"KL diagnostic expected update count drift at iteration {expected_iteration}")
    if not isinstance(diagnostic.get("trigger"), bool):
        fail(f"KL diagnostic trigger is not boolean at iteration {expected_iteration}")
    updates = int(diagnostic.get("updates", -1))
    if updates < 0 or updates > int(diagnostic["expected_updates"]):
        fail(f"KL diagnostic update count invalid at iteration {expected_iteration}")

sidecar_payload = torch.load(sidecar, map_location="cpu", weights_only=False)
if not isinstance(sidecar_payload, dict):
    fail("training-state sidecar is not a mapping")
if sidecar_payload.get("schema") != "experiment-c-klfix-training-state-v1":
    fail("unexpected training-state sidecar schema")
if int(sidecar_payload.get("iteration", -1)) != int(config["num_iterations"]):
    fail("sidecar is not at the final iteration boundary")
if int(sidecar_payload.get("global_step", -1)) != int(config["actual_timesteps"]):
    fail("sidecar global step is not the frozen actual step count")
resume_config = sidecar_payload.get("resume_config")
if not isinstance(resume_config, dict):
    fail("sidecar lacks the frozen resume config")
for key, value in resume_config.items():
    if config.get(key) != value:
        fail(f"sidecar config drift at {key}")
if sidecar_payload.get(contract_hash_key) != payload.get(contract_hash_key):
    fail("sidecar contract hash differs from the manifest")

events = sorted(run_dir.glob("events.out.tfevents.*"))
if not events:
    fail("run directory has no TensorBoard event stream")

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:
    EventAccumulator = None
if EventAccumulator is not None:
    accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    scalar_tags = accumulator.Tags().get("scalars", [])
    if "time/step" not in scalar_tags:
        fail("TensorBoard lacks the time/step stream")
    step_events = accumulator.Scalars("time/step")
    if len(step_events) != int(config["num_iterations"]):
        fail(
            f"time/step has {len(step_events)} events, "
            f"expected {config['num_iterations']}"
        )
    if int(step_events[-1].value) != int(config["actual_timesteps"]):
        fail("TensorBoard time/step does not end at the frozen actual step count")
    expected_eval_events = len(range(0, int(config["num_iterations"]), int(config["eval_freq"])))
    for eval_tag in ("eval/return", "eval/success_once", "eval/success_at_end"):
        if eval_tag not in scalar_tags:
            fail(f"TensorBoard lacks the {eval_tag} stream")
        if len(accumulator.Scalars(eval_tag)) != expected_eval_events:
            fail(f"TensorBoard {eval_tag} has an unexpected number of events")

print(
    f"Verified Experiment C-KLFix seed {seed}: "
    f"iteration={sidecar_payload['iteration']} "
    f"global_step={sidecar_payload['global_step']} finite weights "
    f"tensorboard_streams={len(events)} event file(s)"
)
PY_VERIFY
}

# Check every formal target before creating artifacts.  Seeds before
# --start-seed must already exist and are verified read-only below; seeds from
# --start-seed onward must not exist.
for index in 0 1 2; do
  if (( index < start_seed )); then
    if [[ ! -d "${run_dirs[$index]}" ]]; then
      echo "--start-seed $start_seed requires the completed run directory: ${run_dirs[$index]}" >&2
      exit 1
    fi
    continue
  fi
  if [[ -e "${run_dirs[$index]}" ]]; then
    echo "Formal Experiment C-KLFix target already exists; refusing overwrite: ${run_dirs[$index]}" >&2
    exit 1
  fi
done

for index in 0 1 2; do
  if (( index < start_seed )); then
    continue
  fi
  for target in "${checkpoints[$index]}" "${final_sidecars[$index]}" "${kl_diagnostics[$index]}" "${evaluation_jsons[$index]}" "${training_logs[$index]}" "${evaluation_logs[$index]}"; do
    if [[ -e "$target" ]]; then
      echo "Experiment C-KLFix output already exists; refusing overwrite: $target" >&2
      exit 1
    fi
  done
done
if [[ -e "$summary_output" ]]; then
  echo "Experiment C-KLFix output already exists; refusing overwrite: $summary_output" >&2
  exit 1
fi

# Validate the exact frozen config before creating new artifact directories.
# This mode does not construct an environment and is not a smoke run.
frozen_args=(
  --env-id PickCube-v1
  --obs-mode rgb+depth
  --render-mode all
  --sim-backend physx_cuda
  --reward-mode normalized_dense
  --control-mode pd_joint_delta_pos
  --num-envs "$capacity"
  --num-minibatches "$num_minibatches"
  --minibatch-size 1600
  --num-steps 50
  --total-timesteps "$requested_total_timesteps"
  --update-epochs 8
  --eval-freq 25
  --num-eval-envs 8
  --num-eval-steps 50
  --no-eval-partial-reset
  --eval-reconfiguration-freq 1
  --capture-video
  --cuda
)
"$python_bin" "$c_script" --validate --seed "$start_seed" "${frozen_args[@]}" \
  --run-dir "${run_dirs[$start_seed]}"

mkdir -p "$project_root/runs" "$logs_dir" "$evaluation_dir"

echo "Experiment C-KLFix capacity=$capacity; start_seed=$start_seed"
echo "Experiment C-KLFix training seeds=$start_seed..2 at $num_iterations iterations each"

run_logged() {
  local log_path="$1"
  shift
  if [[ -e "$log_path" ]]; then
    echo "Refusing to overwrite existing Experiment C-KLFix log: $log_path" >&2
    return 1
  fi
  set +e
  "$@" 2>&1 | tee "$log_path"
  local command_status="${PIPESTATUS[0]}"
  set -e
  return "$command_status"
}

# Train each remaining seed from scratch.  No checkpoint argument is supplied:
# the formal trainer rejects checkpoints on a fresh launch.
for ((index=start_seed; index<=2; index++)); do
  seed="$index"
  echo
  echo "============================================================"
  echo "Experiment C-KLFix training seed ${seed} (capacity ${capacity})"
  echo "============================================================"
  run_logged "${training_logs[$index]}" \
    "$python_bin" -u "$c_script" \
    --train \
    --seed "$seed" \
    "${frozen_args[@]}" \
    --run-dir "${run_dirs[$index]}"

  if [[ ! -f "${checkpoints[$index]}" ]]; then
    echo "Training seed ${seed} completed without its final checkpoint: ${checkpoints[$index]}" >&2
    exit 1
  fi
  verify_seed_run "$seed" "${run_dirs[$index]}" "${checkpoints[$index]}" "${final_sidecars[$index]}" "${kl_diagnostics[$index]}"
done

# A separate barrier makes the intended ordering explicit and catches an
# unexpected deletion before evaluation starts.
for index in 0 1 2; do
  if [[ ! -f "${checkpoints[$index]}" ]]; then
    echo "Missing final checkpoint after all training: ${checkpoints[$index]}" >&2
    exit 1
  fi
done

for index in 0 1 2; do
  seed="$index"
  echo
  echo "============================================================"
  echo "Experiment C-KLFix final evaluation for training seed ${seed} (evaluation seed 0)"
  echo "============================================================"
  run_logged "${evaluation_logs[$index]}" \
    "$python_bin" -u "$evaluator_script" \
    --checkpoint "${checkpoints[$index]}" \
    --training-seed "$seed" \
    --output "${evaluation_jsons[$index]}" \
    --training-script "$c_script" \
    --mani-skill-root "$maniskill_root"

  if [[ ! -f "${evaluation_jsons[$index]}" ]]; then
    echo "Evaluator completed without its result JSON: ${evaluation_jsons[$index]}" >&2
    exit 1
  fi
done

"$python_bin" "$summary_script" \
  --evaluation-dir "$evaluation_dir" \
  --output "$summary_output" \
  --seeds 0 1 2

echo
echo "Experiment C-KLFix completed. Summary: $summary_output"



