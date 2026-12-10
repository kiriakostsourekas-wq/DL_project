#!/bin/bash
# set EVENTFLOW_DATA_DIR (train/test CSV folder; test labels are NOT needed for OOF/stack work)
PY=python
cd "$(git rev-parse --show-toplevel)"
OMP_NUM_THREADS=3 $PY scripts/cpu_oof.py N05 --seed 1 --threads 3
