#!/bin/bash
# after F01-s1 (pid 1013488): F04 (longer-trained F01), then F01-s2
# set EVENTFLOW_DATA_DIR (train/test CSV folder; test labels are NOT needed for OOF/stack work)
PY=python
cd "$(git rev-parse --show-toplevel)"
OMP_NUM_THREADS=4 $PY scripts/cpu_oof.py F04 --threads 4
OMP_NUM_THREADS=4 $PY scripts/cpu_oof.py F01 --seed 2 --threads 4
