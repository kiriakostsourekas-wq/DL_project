#!/bin/bash
# waits for F01-s1 then F03 OOFs, builds seed averages, re-stacks (nested CV, C fixed 0.05). Never reads test labels.
# set EVENTFLOW_DATA_DIR (train/test CSV folder; test labels are NOT needed for OOF/stack work)
PY=python
cd "$(git rev-parse --show-toplevel)"
while [ ! -f ${EVENTFLOW_RUNS:-round2_runs}/oof/F01-s1.npz ]; do sleep 60; done
$PY scripts/avg_oof.py F01x2 F01,F01-s1
$PY scripts/blend.py G08x2,F01x2,R09,W03,T05,T07 --only geo,stack
while [ ! -f ${EVENTFLOW_RUNS:-round2_runs}/oof/F03.npz ]; do sleep 60; done
$PY scripts/blend.py G08x2,F01x2,F03,R09,W03,T05,T07 --only geo,stack
$PY scripts/avg_oof.py F01F03 F01,F01-s1,F03
$PY scripts/blend.py G08x2,F01F03,R09,W03,T05,T07 --only geo,stack
