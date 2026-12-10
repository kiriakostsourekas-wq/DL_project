#!/bin/bash
# NOTE: #SBATCH --output is relative to the submit dir: run `sbatch` from $HOME (cluster layout: $HOME/eventflow_gpu/{code,data,env,logs,runs,tasks.tsv}).
#SBATCH --job-name=ef_pool
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=86G
#SBATCH --time=08:00:00
#SBATCH --output=eventflow_gpu/logs/%x-%j.out
# 1 GPU (per-user cap on this partition), NW model processes sharing it.
# The gpu-node GPUs are also used by other people's processes: wait for >=10 GB free on our GPU before starting
# (give up after 15 min so a chained follow-up job may land on another GPU), and retry a failed task (CUDA OOM)
# up to 8 times; every task resumes per fold, so retries are cheap.
set -uo pipefail
B=$HOME/eventflow_gpu
NW=${NW:-4}
export EVENTFLOW_DATA_DIR=$B/data EVENTFLOW_RUNS=$B/runs PYTHONUNBUFFERED=1
C=$B/runs/claims; mkdir -p $C $B/logs/tasks $B/runs/failed
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) CVD=${CUDA_VISIBLE_DEVICES:-unset}"
free_mb() { nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits | awk -F', ' -v i="${CUDA_VISIBLE_DEVICES%%,*}" '$1==i{print $2-$3}'; }
for i in $(seq 1 15); do F=$(free_mb); echo "[$(date +%H:%M)] free MiB on GPU $CUDA_VISIBLE_DEVICES: $F"; [ "${F:-0}" -ge 10000 ] && break; [ $i -eq 15 ] && { echo "GPU stays full, giving up"; exit 3; }; sleep 60; done
rm -rf $C/*
worker() {
  local w=$1
  while true; do
    local PICK=""
    while IFS=$'\t' read -r ID SEED TAG OVR; do
      [ -z "$ID" ] && continue
      [ -e $B/runs/oof/$TAG.npz ] && continue
      [ -e $B/runs/failed/$TAG ] && continue
      mkdir $C/$TAG 2>/dev/null || continue
      PICK=1; break
    done < <(cat $B/tasks.tsv)
    [ -z "$PICK" ] && break
    ARGS=("$ID" --tag "$TAG" --override "$OVR" --threads 4)
    [ "$SEED" != "-" ] && ARGS+=(--seed "$SEED")
    echo "[w$w $(date +%H:%M)] start $TAG"
    rc=1
    for try in 1 2 3 4 5 6 7 8; do
      (cd $B/code && $B/env/bin/python scripts/gpu_oof.py "${ARGS[@]}") >> $B/logs/tasks/$TAG.log 2>&1
      rc=$?; [ $rc -eq 0 ] && break
      echo "[w$w $(date +%H:%M)] $TAG try $try rc=$rc $(tail -1 $B/logs/tasks/$TAG.log | cut -c1-80)"; sleep 90
    done
    [ $rc -ne 0 ] && touch $B/runs/failed/$TAG
    echo "[w$w $(date +%H:%M)] end $TAG rc=$rc $(tail -1 $B/logs/tasks/$TAG.log | cut -c1-100)"
  done
}
for w in $(seq 1 $NW); do worker $w & sleep 20; done
wait
echo "all workers done $(date -Is)"
