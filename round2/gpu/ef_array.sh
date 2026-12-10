#!/bin/bash
#SBATCH --job-name=ef_oof
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=23:00:00
#SBATCH --output=eventflow_gpu/logs/%x-%A_%a.out
# One array task = one model/seed: 5 folds, resumable per fold.
set -euo pipefail
B=$HOME/eventflow_gpu
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "${TASKS:-$B/tasks.tsv}")
IFS=$'\t' read -r ID SEED TAG OVR <<< "$LINE"
ARGS=("$ID" --tag "$TAG" --override "$OVR" --threads 8)
[ "$SEED" != "-" ] && ARGS+=(--seed "$SEED")
export EVENTFLOW_DATA_DIR=$B/data EVENTFLOW_RUNS=$B/runs PYTHONUNBUFFERED=1
echo "host=$(hostname) task=$SLURM_ARRAY_TASK_ID tag=$TAG start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $B/code && $B/env/bin/python scripts/gpu_oof.py "${ARGS[@]}"
echo "end=$(date -Is)"
