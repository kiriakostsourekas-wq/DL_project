"""Round-2 feature-group screening: 5-fold whole-sequence CV of the classical models
with each new (off-by-default) feature group added on top of the round-1 default groups.

Same protocol as round 1 (folds seed 2210, scored on prefix length 90-220, leak check on
fold 0). Logs to results/eda2_experiment_log.csv; never touches results/experiment_log.csv.
Never reads the test labels.

Usage:
  python scripts/run_eda2_experiments.py                       # hgb (C02 settings) + logreg (T07 settings)
  python scripts/run_eda2_experiments.py --models hgb --groups run_length,ngram_soft
  python scripts/run_eda2_experiments.py --combo run_length,severity_lags --exp-id E2H90
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eventflow import data as D  # noqa: E402
from eventflow import experiments as X  # noqa: E402
from eventflow.classical import ClassicalModel  # noqa: E402
from eventflow.features import DEFAULT_GROUPS, ROUND2_GROUPS  # noqa: E402

X.LOG_PATH = ROOT / "results" / "eda2_experiment_log.csv"  # keep the round-1 log untouched

MODELS = {
    # round-1 references: C02 (trees, 35% rows) and T07 (logistic regression, C=0.1)
    "hgb": ("gradient-boosted trees", {"kind": "hgb"}, "H"),
    "logreg": ("logistic regression", {"kind": "logreg", "params": {"C": 0.1}}, "L"),
}


def run(exp_id, model_key, groups, note, train, row_subsample=None):
    name, cfg, _ = MODELS[model_key]
    kwargs = dict(cfg, groups=groups)
    if row_subsample is not None:
        kwargs["row_subsample"] = row_subsample
    iters = []

    def fit_predict(tr, va):
        m = ClassicalModel(**kwargs).fit(tr)
        iters.append(m.n_iter_)
        return m.predict_proba(va)

    t = time.time()
    cv = X.cross_validate(fit_predict, train)
    minutes = (time.time() - t) / 60
    model = ClassicalModel(**kwargs)
    X.log_experiment(exp_id, "classical-round2", name, "+".join(groups), model.config(), cv,
                     notes=f"{note}; iterations per fold {iters}; {minutes:.1f} min")
    print(f"{exp_id:8s} {name:24s} {note:40s} {cv.mean:.4f} folds {np.round(cv.fold_scores, 4).tolist()} "
          f"{minutes:.1f} min  {cv.leak_check}", flush=True)
    return cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="hgb,logreg")
    ap.add_argument("--groups", default=",".join(ROUND2_GROUPS), help="groups to screen one at a time")
    ap.add_argument("--combo", default="", help="also run defaults + these groups together")
    ap.add_argument("--exp-id", default="")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--row-subsample", type=float, default=None)
    args = ap.parse_args()

    train = D.add_next_event(D.load_train())
    groups = [g for g in args.groups.split(",") if g]
    for mk in args.models.split(","):
        _, _, prefix = MODELS[mk]
        if not args.no_baseline:
            run(f"E2{prefix}00", mk, DEFAULT_GROUPS, "round-1 default groups (baseline rerun)", train, args.row_subsample)
        if not args.combo:
            for i, g in enumerate(groups, start=1):
                k = ROUND2_GROUPS.index(g) + 1
                run(f"E2{prefix}{k:02d}", mk, DEFAULT_GROUPS + [g], f"defaults + {g}", train, args.row_subsample)
        else:
            combo = [g for g in args.combo.split(",") if g]
            run(args.exp_id or f"E2{prefix}90", mk, DEFAULT_GROUPS + combo, "defaults + " + "+".join(combo),
                train, args.row_subsample)


if __name__ == "__main__":
    main()
