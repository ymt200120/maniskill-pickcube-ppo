#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

if [[ -n "${MANISKILL_REPO:-}" ]]; then
  maniskill_repo="$MANISKILL_REPO"
elif [[ -d "$project_root/source_code/ManiSkill" ]]; then
  maniskill_repo="$project_root/source_code/ManiSkill"
else
  # Backward compatibility with the original local archive directory.
  maniskill_repo="$project_root/source_code/ManiSkill-main"
fi
ppo_script="$maniskill_repo/examples/baselines/ppo/ppo.py"

if [[ ! -f "$ppo_script" ]]; then
  echo "Cannot find the official ManiSkill PPO script: $ppo_script" >&2
  echo "Clone ManiSkill v3.0.1 there or set MANISKILL_REPO to its root." >&2
  exit 1
fi

mkdir -p results/experiment_a/logs

if (( $# > 0 )); then
  training_seeds=("$@")
else
  # Preserve the original experiment workflow: seed 0 had already been trained.
  training_seeds=(1 2)
fi

for training_seed in "${training_seeds[@]}"; do
  if [[ ! "$training_seed" =~ ^[0-9]+$ ]]; then
    echo "Training seeds must be non-negative integers: $training_seed" >&2
    exit 2
  fi
  experiment_name="pickcube_ppo_s${training_seed}_10m"
  training_log="results/experiment_a/logs/${experiment_name}.log"
  evaluation_log="results/experiment_a/logs/${experiment_name}_final_ckpt_eval.log"
  checkpoint="runs/${experiment_name}/final_ckpt.pt"

  echo
  echo "============================================================"
  echo "Training seed ${training_seed}: ${experiment_name}"
  echo "============================================================"

  python -u "$ppo_script" \
    --env-id PickCube-v1 \
    --num-envs 1024 \
    --num-steps 50 \
    --update-epochs 8 \
    --num-minibatches 32 \
    --total-timesteps 10_000_000 \
    --eval-freq 25 \
    --num-eval-envs 8 \
    --num-eval-steps 50 \
    --seed "$training_seed" \
    --exp-name "$experiment_name" \
    --capture-video \
    2>&1 | tee "$training_log"

  if [[ ! -f "$checkpoint" ]]; then
    echo "Expected checkpoint was not created: $checkpoint" >&2
    exit 1
  fi

  echo
  echo "============================================================"
  echo "Evaluating training seed ${training_seed} on evaluation seed 0"
  echo "============================================================"

  python -u "$ppo_script" \
    --env-id PickCube-v1 \
    --evaluate \
    --checkpoint "$checkpoint" \
    --num-envs 1 \
    --num-eval-envs 1 \
    --num-eval-steps 1000 \
    --seed 0 \
    --no-capture-video \
    2>&1 | tee "$evaluation_log"
done

echo
echo "All requested training seeds and evaluations completed."
echo "Evaluation summaries:"
for training_seed in "${training_seeds[@]}"; do
  grep -H "eval_.*_mean=" \
    "results/experiment_a/logs/pickcube_ppo_s${training_seed}_10m_final_ckpt_eval.log"
done
