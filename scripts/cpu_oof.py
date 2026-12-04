"""CPU OOF + test predictions for registered experiments (round 2, box run).

For each exp id: 5-fold whole-sequence CV (same folds as the repo, seed 2210),
leak guard on fold 0, OOF probabilities at test-like rows, and test-set
probabilities averaged over the 5 fold models (no test labels are read).
Output: $EVENTFLOW_RUNS/oof/<id>.npz
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eventflow import data as D  # noqa: E402
from eventflow.experiments import cross_validate  # noqa: E402
from eventflow.registry import ALL, build_model, family as registry_family  # noqa: E402

RUNS = Path(os.environ.get("EVENTFLOW_RUNS", "/workspace/eventflow-runs"))


def test_last_rows(test: pd.DataFrame):
    last = test.groupby("sequence_id", sort=False).tail(1).index
    return test.index.get_indexer(last), test.loc[last, "sequence_id"].to_numpy()


def run(exp_id: str, train, test, builder=None, tag=None, extra_kwargs=None):
    tag = tag or exp_id
    out = RUNS / "oof" / f"{tag}.npz"
    if out.exists():
        print(f"{tag}: exists, skipping", flush=True)
        return
    li, order = test_last_rows(test)
    test_probs = []

    def fit_predict(tr, va):
        t = time.time()
        model = (builder() if builder else build_model(exp_id))
        model.fit(tr)
        test_probs.append(model.predict_proba(test)[li])
        p = model.predict_proba(va)
        print(f"  {tag} fold {len(test_probs)} done in {(time.time()-t)/60:.1f} min", flush=True)
        return p

    t0 = time.time()
    cv = cross_validate(fit_predict, train, return_oof=True)
    mins = (time.time() - t0) / 60
    np.savez_compressed(out, **cv.oof, test_proba=np.mean(test_probs, 0).astype(np.float32),
                        test_seq=order, fold_scores=np.array(cv.fold_scores))
    rec = {"id": tag, "cv": cv.mean, "sd": float(np.std(cv.fold_scores)), "folds": cv.fold_scores,
           "leak": cv.leak_check, "minutes": round(mins, 1)}
    with open(RUNS / "logs" / "results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{tag}: CV {cv.mean:.4f} ± {np.std(cv.fold_scores):.4f} ({mins:.1f} min)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ids")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    train = D.add_next_event(D.load_train())
    test = D.load_test()
    test["next_event_id"] = -1
    for e in a.ids.split(","):
        def builder(e=e):
            m = build_model(e, a.seed)
            if registry_family(e) == "deep":
                m.device = torch.device("cpu")
            return m
        run(e, train, test, builder=builder, tag=e if a.seed is None else f"{e}-s{a.seed}")
