#!/bin/bash
# replaces F01-s2: after F04 (pid 1074204) run F05 (F01 + auxiliary 2/3-step-ahead heads)
# set EVENTFLOW_DATA_DIR (train/test CSV folder; test labels are NOT needed for OOF/stack work)
PY=python
cd "$(git rev-parse --show-toplevel)"
OMP_NUM_THREADS=4 $PY scripts/cpu_oof.py F05 --threads 4
