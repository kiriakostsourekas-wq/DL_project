#!/bin/bash
cd /workspace/eventflow-context/round2-eda
. .venv/bin/activate
export EVENTFLOW_DATA_DIR=/workspace/eventflow-context/data-nolabels
python scripts/run_eda2_experiments.py --models hgb --no-baseline --groups run_length,ngram_soft,early_mix,long_lags >> results/eda2_exp_hgb.log 2>&1
python scripts/run_eda2_experiments.py --models logreg --no-baseline --groups long_lags,gap_flags,early_mix,dynamics,ngram_soft >> results/eda2_exp_logreg.log 2>&1
python scripts/run_eda2_experiments.py --models hgb --no-baseline --groups severity_lags,gap_flags,dynamics >> results/eda2_exp_hgb.log 2>&1
echo QUEUE_DONE >> results/eda2_exp_hgb.log
