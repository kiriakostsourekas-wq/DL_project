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
from eventflow.round2_io import prepare_run
from eventflow.registry import ALL, build_model, family as registry_family  # noqa: E402

RUNS = Path(os.environ.get("EVENTFLOW_RUNS", Path(__file__).resolve().parents[1] / "round2_runs"))


def test_last_rows(test: pd.DataFrame):
    last = test.groupby("sequence_id", sort=False).tail(1).index
    return test.index.get_indexer(last), test.loc[last, "sequence_id"].to_numpy()


def run(exp_id: str, train, test, builder=None, tag=None, extra_kwargs=None):
    tag = tag or exp_id
    model = builder() if builder else build_model(exp_id)
    prepare_run(RUNS, tag, {"exp_id": exp_id, "registry": ALL[exp_id][2],
                            "seed": getattr(model, "seed", 2210), "device": "cpu",
                            "threads": torch.get_num_threads()})
    out = RUNS / "oof" / f"{tag}.npz"
    if out.exists():
        print(f"{tag}: exists, skipping", flush=True)
        return
    li, order = test_last_rows(test)
    test_probs = []
    parts = RUNS / "oof" / "parts" / tag
    parts.mkdir(parents=True, exist_ok=True)

    def fit_predict(tr, va):
        # Resumable: each fold's predictions are cached; a restarted job skips finished folds.
        k = len(test_probs) + 1
        cache = parts / f"fold{k}.npz"
        if cache.exists():
            c = np.load(cache)
            if len(c["va"]) == len(va):
                test_probs.append(c["test"])
                print(f"  {tag} fold {k} loaded from cache", flush=True)
                return c["va"]
        t = time.time()
        model = (builder() if builder else build_model(exp_id))
        model.fit(tr)
        test_probs.append(model.predict_proba(test)[li])
        p = model.predict_proba(va)
        np.savez_compressed(cache, va=p.astype(np.float32), test=test_probs[-1].astype(np.float32))
        print(f"  {tag} fold {k} done in {(time.time()-t)/60:.1f} min", flush=True)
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
