#!/bin/bash
# set EVENTFLOW_DATA_DIR (train/test CSV folder; test labels are NOT needed for OOF/stack work)
PY=python
cd "$(git rev-parse --show-toplevel)"
OMP_NUM_THREADS=4 $PY scripts/cpu_oof.py F01 --seed 1 --threads 4
OMP_NUM_THREADS=4 $PY scripts/cpu_oof.py F01 --seed 2 --threads 4
