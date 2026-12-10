#!/bin/bash
cd /workspace/eventflow-context/round2-eda
while pgrep -f run_eda2_queue.sh >/dev/null; do sleep 20; done
. .venv/bin/activate
export EVENTFLOW_DATA_DIR=/workspace/eventflow-context/data-nolabels
python scripts/run_eda2_experiments.py --models logreg --no-baseline --combo long_lags,run_length,severity_lags --exp-id E2L90 >> results/eda2_exp_logreg.log 2>&1
python scripts/run_eda2_experiments.py --models hgb --no-baseline --combo long_lags,run_length --exp-id E2H90 >> results/eda2_exp_hgb.log 2>&1
echo QUEUE2_DONE >> results/eda2_exp_hgb.log
