#!/bin/bash
# extra job on spare capacity (2 threads): causal TCN member
# set EVENTFLOW_DATA_DIR (train/test CSV folder; test labels are NOT needed for OOF/stack work)
PY=python
cd "$(git rev-parse --show-toplevel)"
OMP_NUM_THREADS=2 $PY scripts/cpu_oof.py N04 --threads 2
