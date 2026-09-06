#!/usr/bin/env bash
set -euo pipefail

# Experiment B formal runner.
#
# This script deliberately owns the experiment order: claim no run directory,
# train the requested remaining seeds, verify every final checkpoint, then evaluate all three
# checkpoints and aggregate the completed JSON files.  There is no adaptive
# capacity fallback in this script; the capacity is selected once before the
# first process starts and is passed unchanged to every seed.

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

usage() {
  cat <<'EOF'
Usage: scripts/run_experiment_b.sh [--capacity {1024|512|256}] [--start-seed {0|1}]

With the default --start-seed 0, run the frozen Experiment B training for
seeds 0, 1, and 2. With --start-seed 1, preserve and validate completed seed 0,
then train seeds 1 and 2 from scratch. Both modes evaluate all three final
checkpoints on exactly 20 episodes and write the dedicated summary.

The capacity defaults to 1024 and can also be set with EXPERIMENT_B_CAPACITY.
PYTHON may name one Python executable (without extra command-line flags).
EOF
}

capacity="${EXPERIMENT_B_CAPACITY:-1024}"
start_seed=0
while (( $# > 0 )); do
  case "$1" in
    --capacity)
      if (( $# < 2 )); then
        echo "--capacity requires 1024, 512, or 256" >&2
        exit 2
      fi
      capacity="$2"
      shift 2
      ;;
    --start-seed)
      if (( $# < 2 )); then
        echo "--start-seed requires 0 or 1" >&2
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

case "$capacity" in
  1024)
    num_minibatches=32
    requested_total_timesteps=10000000
    ;;
  512)
    num_minibatches=16
    requested_total_timesteps=10000000
    ;;
  256)
    num_minibatches=8
    # The frozen 256-capacity schedule has 780 updates, hence 9,984,000
    # actual environment steps; keep the requested value explicit as well.
    requested_total_timesteps=9984000
    ;;
  *)
    echo "Experiment B capacity must be one of 1024, 512, or 256: $capacity" >&2
    exit 2
    ;;
esac

case "$start_seed" in
  0|1) ;;
  *)
    echo "Experiment B start seed must be 0 or 1: $start_seed" >&2
    exit 2
    ;;
esac
if [[ "$start_seed" == 1 && "$capacity" != 1024 ]]; then
  echo "Experiment B recovery from seed 1 requires capacity 1024, got: $capacity" >&2
  exit 2
fi

python_bin="${PYTHON:-python}"
if [[ "$python_bin" == *[[:space:]]* ]]; then
  echo "PYTHON must name one executable; do not include command-line flags: $python_bin" >&2
  exit 2
fi
if [[ "$python_bin" == */* ]]; then
  if [[ ! -x "$python_bin" ]]; then
    echo "PYTHON is not an executable file: $python_bin" >&2
    exit 1
  fi
else
  if ! command -v "$python_bin" >/dev/null 2>&1; then
    echo "Cannot find Python executable: $python_bin" >&2
    exit 1
  fi
  python_bin="$(command -v "$python_bin")"
fi

ppo_script="$project_root/scripts/ppo_experiment_b.py"
evaluator_script="$project_root/scripts/evaluate_experiment_b.py"
summary_script="$project_root/scripts/summarize_experiment_b.py"
if [[ ! -f "$ppo_script" || ! -f "$evaluator_script" || ! -f "$summary_script" ]]; then
  echo "Experiment B scripts are missing under $project_root/scripts" >&2
  exit 1
fi

if [[ -n "${MANISKILL_REPO:-}" ]]; then
  maniskill_root="$MANISKILL_REPO"
else
  maniskill_root="$project_root/source_code/ManiSkill-main"
fi
if [[ ! -d "$maniskill_root" ]]; then
  echo "Cannot find the frozen ManiSkill source checkout: $maniskill_root" >&2
  echo "Set MANISKILL_REPO to source_code/ManiSkill-main (or an equivalent frozen checkout)." >&2
  exit 1
fi

run_dirs=()
checkpoints=()
training_logs=()
evaluation_logs=()
evaluation_jsons=()
for seed in 0 1 2; do
  run_dirs+=("$project_root/runs/experiment_b_pickcube_s${seed}_${capacity}envs_10m")
  checkpoints+=("$project_root/runs/experiment_b_pickcube_s${seed}_${capacity}envs_10m/final_ckpt.pt")
done

artifact_root="$project_root/results/experiment_b"
logs_dir="$artifact_root/logs"
evaluation_dir="$artifact_root/evaluations"
summary_output="$artifact_root/pickcube_experiment_b_summary.csv"
for seed in 0 1 2; do
  training_logs+=("$logs_dir/seed${seed}_train.log")
  evaluation_logs+=("$logs_dir/seed${seed}_eval.log")
  evaluation_jsons+=("$evaluation_dir/seed${seed}.json")
done

# Check every formal target before creating artifacts. Recovery mode is the
# sole exception: seed 0 must already exist and pass the frozen checks below.
if [[ "$start_seed" == 0 ]]; then
  for target in "${run_dirs[@]}"; do
    if [[ -e "$target" ]]; then
      echo "Formal Experiment B target already exists; refusing overwrite: $target" >&2
      exit 1
    fi
  done
else
  for index in 1 2; do
    target="${run_dirs[$index]}"
    if [[ -e "$target" ]]; then
      echo "Formal Experiment B target already exists; refusing overwrite: $target" >&2
      exit 1
    fi
  done

  seed0_manifest="${run_dirs[0]}/run_config.json"
  if [[ ! -f "${checkpoints[0]}" || ! -s "${checkpoints[0]}" ]]; then
    echo "Recovery requires a nonempty seed 0 final checkpoint: ${checkpoints[0]}" >&2
    exit 1
  fi
  if [[ ! -f "$seed0_manifest" || ! -s "$seed0_manifest" ]]; then
    echo "Recovery requires the seed 0 frozen manifest: $seed0_manifest" >&2
    exit 1
  fi

  "$python_bin" - "$seed0_manifest" "${checkpoints[0]}" "${run_dirs[0]}" "$ppo_script" <<'PY_VALIDATE'
import hashlib
import json
import sys
from pathlib import Path

manifest_path, checkpoint_path, expected_run_dir, ppo_script = map(Path, sys.argv[1:])

def fail(message):
    raise SystemExit(f"Invalid completed seed 0 artifact: {message}")

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

try:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
except Exception as exc:
    fail(f"cannot parse manifest: {exc}")

if payload.get("schema") != "experiment-b-run-manifest-v1":
    fail("unexpected manifest schema")
if payload.get("contract_version") != "experiment-b-pickcube-rgb-state-v1":
    fail("unexpected contract version")
config = payload.get("config")
if not isinstance(config, dict):
    fail("missing config object")
expected = {
    "mode": "train", "seed": 0, "checkpoint": None,
    "env_id": "PickCube-v1", "obs_mode": "rgb", "render_mode": "all",
    "sim_backend": "physx_cuda", "reward_mode": "normalized_dense",
    "control_mode": "pd_joint_delta_pos", "num_envs": 1024,
    "num_minibatches": 32, "minibatch_size": 1600, "batch_size": 51200,
    "num_steps": 50, "num_iterations": 195,
    "requested_total_timesteps": 10000000, "actual_timesteps": 9984000,
    "update_epochs": 8, "eval_freq": 25, "num_eval_envs": 8,
    "num_eval_steps": 50, "eval_partial_reset": False,
    "eval_reconfiguration_freq": 1, "capture_video": True, "cuda": True,
}
for key, expected_value in expected.items():
    if config.get(key) != expected_value:
        fail(f"config.{key}={config.get(key)!r}, expected {expected_value!r}")
if Path(config.get("run_dir", "")).resolve() != expected_run_dir.resolve():
    fail("config.run_dir does not name the preserved seed 0 directory")
capacity = config.get("capacity")
capacity_expected = {
    "num_envs": 1024, "num_minibatches": 32, "minibatch_size": 1600,
    "num_iterations": 195, "requested_total_timesteps": 10000000,
    "actual_timesteps": 9984000,
}
if not isinstance(capacity, dict):
    fail("missing config.capacity object")
for key, expected_value in capacity_expected.items():
    if capacity.get(key) != expected_value:
        fail(f"config.capacity.{key}={capacity.get(key)!r}, expected {expected_value!r}")

script_record = payload.get("script")
if not isinstance(script_record, dict) or script_record.get("sha256") != sha256_file(ppo_script):
    fail("training script hash differs from the completed seed 0 run")
contract = payload.get("contract")
if not isinstance(contract, dict):
    fail("missing frozen contract")
canonical = json.dumps(contract, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
if payload.get("contract_sha256") != hashlib.sha256(canonical.encode()).hexdigest():
    fail("contract hash is invalid")
source = payload.get("source")
if not isinstance(source, dict) or source.get("verification") != "resolved_path_and_file_hashes_verified":
    fail("source snapshot is not marked verified")
source_root = Path(source.get("source_root", ""))
source_files = source.get("files")
if not source_root.is_dir() or not isinstance(source_files, dict) or not source_files:
    fail("source snapshot paths are incomplete")
for relative_path, expected_hash in source_files.items():
    source_file = source_root / relative_path
    if not source_file.is_file() or sha256_file(source_file) != expected_hash:
        fail(f"frozen source file changed or is missing: {relative_path}")

try:
    import torch
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
except Exception as exc:
    fail(f"cannot load final_ckpt.pt as weights: {exc}")
if not isinstance(state_dict, dict) or not state_dict:
    fail("final_ckpt.pt is not a nonempty state_dict")
if not all(isinstance(key, str) and torch.is_tensor(value) for key, value in state_dict.items()):
    fail("final_ckpt.pt contains non-tensor state_dict entries")
print("Validated preserved seed 0 manifest, source snapshot, and final checkpoint.")
PY_VALIDATE
fi

for target in "${checkpoints[@]}" "${evaluation_jsons[@]}" "$summary_output"; do
  if [[ "$start_seed" == 1 && "$target" == "${checkpoints[0]}" ]]; then
    continue
  fi
  if [[ -e "$target" ]]; then
    echo "Experiment B output already exists; refusing overwrite: $target" >&2
    exit 1
  fi
done

for index in 0 1 2; do
  if [[ "$start_seed" == 1 && "$index" == 0 ]]; then
    continue
  fi
  for target in "${training_logs[$index]}" "${evaluation_logs[$index]}"; do
    if [[ -e "$target" ]]; then
      echo "Experiment B log target already exists; refusing overwrite: $target" >&2
      exit 1
    fi
  done
done

# Validate the exact frozen config before creating new artifact directories.
# This mode does not construct an environment and is not a smoke run.
frozen_args=(
  --env-id PickCube-v1
  --obs-mode rgb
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
"$python_bin" "$ppo_script" --validate --seed "$start_seed" "${frozen_args[@]}" \
  --run-dir "${run_dirs[$start_seed]}"

mkdir -p "$project_root/runs" "$logs_dir" "$evaluation_dir"

echo "Experiment B capacity=$capacity; start_seed=$start_seed"
echo "Experiment B training seeds=$start_seed..2; evaluation seeds=0 1 2 after all training"
echo "Experiment B eval_freq=25 rollout iterations; interval is capacity-dependent"

# Train each selected seed from scratch. In particular, no checkpoint argument
# is supplied: ppo_experiment_b.py's formal mode rejects checkpoint/resume.
for ((index=start_seed; index<=2; index++)); do
  seed="$index"
  echo
  echo "============================================================"
  echo "Experiment B training seed ${seed} (capacity ${capacity})"
  echo "============================================================"
  "$python_bin" -u "$ppo_script" \
    --train \
    --seed "$seed" \
    "${frozen_args[@]}" \
    --run-dir "${run_dirs[$index]}" \
    2>&1 | tee "${training_logs[$index]}"

  if [[ ! -f "${checkpoints[$index]}" ]]; then
    echo "Training seed ${seed} completed without its final checkpoint: ${checkpoints[$index]}" >&2
    exit 1
  fi
done

# A separate barrier makes the intended ordering explicit and catches an
# unexpected deletion before evaluation starts.
for checkpoint in "${checkpoints[@]}"; do
  if [[ ! -f "$checkpoint" ]]; then
    echo "Missing final checkpoint after all training: $checkpoint" >&2
    exit 1
  fi
done

for index in 0 1 2; do
  seed="$index"
  echo
  echo "============================================================"
  echo "Experiment B final evaluation for training seed ${seed} (evaluation seed 0)"
  echo "============================================================"
  "$python_bin" -u "$evaluator_script" \
    --checkpoint "${checkpoints[$index]}" \
    --output "${evaluation_jsons[$index]}" \
    --training-script "$ppo_script" \
    --mani-skill-root "$maniskill_root" \
    2>&1 | tee "${evaluation_logs[$index]}"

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
echo "Experiment B completed. Summary: $summary_output"
