#!/bin/bash
# second cheap TCN chain (2 threads): N05 (kernel 5 variant), then N04 seed 1
# set EVENTFLOW_DATA_DIR (train/test CSV folder; test labels are NOT needed for OOF/stack work)
PY=python
cd "$(git rev-parse --show-toplevel)"
OMP_NUM_THREADS=2 $PY scripts/cpu_oof.py N05 --threads 2
OMP_NUM_THREADS=2 $PY scripts/cpu_oof.py N04 --seed 1 --threads 2
