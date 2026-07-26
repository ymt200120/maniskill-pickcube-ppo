#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

ppo_script="source_code/ManiSkill-main/examples/baselines/ppo/ppo.py"

if [[ ! -f "$ppo_script" ]]; then
  echo "Cannot find official PPO script: $ppo_script" >&2
  exit 1
fi

mkdir -p results/logs

for training_seed in 1 2; do
  experiment_name="pickcube_ppo_s${training_seed}_10m"
  training_log="results/logs/${experiment_name}.log"
  evaluation_log="results/logs/${experiment_name}_final_ckpt_eval.log"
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
grep -H "eval_.*_mean=" results/logs/pickcube_ppo_s{0,1,2}_10m_final_ckpt_eval.log
