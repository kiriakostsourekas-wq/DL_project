"""Post-hoc combiners on saved OOF files (no test labels read).

python scripts/blend.py G08,R09,T05,T07 [--tag NAME]
Writes combiner-cross-fitted CV scores to logs/results.jsonl and test probabilities to
$EVENTFLOW_RUNS/blends/<tag>_<combiner>.npz (combiner refit on all OOF rows).
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eventflow.round2_io import load_predictions, check_alignment
from eventflow import blending as B  # noqa: E402

RUNS = Path(os.environ.get("EVENTFLOW_RUNS", Path(__file__).resolve().parents[1] / "round2_runs"))


def load(ids):
    d = {i: load_predictions(RUNS / "oof" / f"{i}.npz") for i in ids}
    ref = d[ids[0]]
    for i in ids[1:]:
        check_alignment(ref, d[i], i)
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
    (RUNS / "blends").mkdir(parents=True, exist_ok=True)
    (RUNS / "logs").mkdir(parents=True, exist_ok=True)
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
        print(f"{tag}|{name}: combiner CV {np.mean(scores):.4f} ± {np.std(scores):.4f}  w={rec['weights']}", flush=True)
