#!/bin/bash
#SBATCH --job-name=ef_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:40:00
#SBATCH --output=eventflow_gpu/logs/%x-%j.out
set -euo pipefail
B=$HOME/eventflow_gpu
export EVENTFLOW_DATA_DIR=$B/data EVENTFLOW_RUNS=$B/runs_smoke PYTHONUNBUFFERED=1
hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
cd $B/code && $B/env/bin/python scripts/gpu_oof.py G08 --tag smoke_G08 --max-epochs 2 --max-folds 1
