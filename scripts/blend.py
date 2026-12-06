"""Post-hoc combiners on saved OOF files (no test labels read).

python scripts/blend.py G08,R09,T05,T07 [--tag NAME]
Writes nested-CV scores to logs/results.jsonl and test probabilities to
$EVENTFLOW_RUNS/blends/<tag>_<combiner>.npz (combiner refit on all OOF rows).
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eventflow import blending as B  # noqa: E402

RUNS = Path(os.environ.get("EVENTFLOW_RUNS", Path(__file__).resolve().parents[1] / "round2_runs"))


def load(ids):
    d = {i: dict(np.load(RUNS / "oof" / f"{i}.npz", allow_pickle=True)) for i in ids}
    ref = d[ids[0]]
    for i in ids[1:]:
        assert np.array_equal(d[i]["row"], ref["row"]), f"rows differ: {i}"
        assert np.array_equal(d[i]["test_seq"], ref["test_seq"]), f"test order differs: {i}"
    return d, ref["y"], ref["fold"], ref["test_seq"], ref["row"]


COMBINERS = {
    "lin": lambda: B.LinearBlend(),
    "geo": lambda: B.GeoBlend(),
    "hill": lambda: B.HillClimb(),
    "lin_temp": lambda: B.ClassTemp(B.LinearBlend()),
    "geo_temp": lambda: B.ClassTemp(B.GeoBlend()),
    "stack": lambda: B.Stack(C=0.05),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ids")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--only", default=",".join(COMBINERS))
    a = ap.parse_args()
    ids = a.ids.split(",")
    tag = a.tag or "+".join(ids)
    d, y, fold, test_seq, row = load(ids)
    P = [d[i]["proba"] for i in ids]
    T = [d[i]["test_proba"] for i in ids]
    (RUNS / "blends").mkdir(exist_ok=True)
    for i in ids:
        print(f"  member {i}: {np.mean([B.logloss(d[i]['proba'][fold == k], y[fold == k]) for k in range(5)]):.4f}")
    for name in a.only.split(","):
        t = time.time()
        scores, oof = B.nested_score(COMBINERS[name], P, y, fold)
        full = COMBINERS[name]().fit(P, y)
        np.savez_compressed(RUNS / "blends" / f"{tag}_{name}.npz", proba=oof.astype(np.float32), y=y, fold=fold,
                            row=row, test_proba=full.predict(T).astype(np.float32), test_seq=test_seq)
        w = getattr(full, "w", getattr(getattr(full, "base", None), "w", None))
        rec = {"id": f"{tag}|{name}", "cv": float(np.mean(scores)), "sd": float(np.std(scores)),
               "folds": scores, "minutes": round((time.time() - t) / 60, 1),
               "weights": None if w is None else dict(zip(ids, np.round(w, 3).tolist()))}
        with open(RUNS / "logs" / "results.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{tag}|{name}: nested CV {np.mean(scores):.4f} ± {np.std(scores):.4f}  w={rec['weights']}", flush=True)
