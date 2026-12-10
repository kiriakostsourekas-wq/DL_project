"""GPU OOF + test predictions (round 2, MBZUAI cluster run).

Same protocol and output format as scripts/cpu_oof.py (5-fold whole-sequence CV,
seed 2210 folds, per-fold resume cache, npz with OOF + fold-averaged test probs).
Extra options: --device, --override (JSON merged into the registry config, for
bigger variants), --tag, and --max-folds / --max-epochs for smoke tests.
No test labels are read.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eventflow import data as D  # noqa: E402
from eventflow.experiments import cross_validate  # noqa: E402
from eventflow.round2_io import prepare_run
from eventflow.registry import ALL  # noqa: E402
from eventflow.seqmodels.trainer import SequenceModel  # noqa: E402

RUNS = Path(os.environ.get("EVENTFLOW_RUNS", Path(__file__).resolve().parents[1] / "round2_runs"))


class StopFolds(Exception):
    pass


def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--override", default="{}")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-folds", type=int, default=5)
    ap.add_argument("--max-epochs", type=int, default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    # Exact fp32 on GPU (no TF32): keeps the fold-0 look-ahead check meaningful at atol 1e-5.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    tag = a.tag or (a.exp_id if a.seed is None else f"{a.exp_id}-s{a.seed}")
    _, _, cfg = ALL[a.exp_id]
    cfg = merge(cfg, json.loads(a.override))
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.max_epochs is not None:
        cfg["max_epochs"] = a.max_epochs
    cfg["device"] = a.device
    print(f"{tag}: cfg={cfg} torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}", flush=True)

    prepare_run(RUNS, tag, {"exp_id": a.exp_id, "config": cfg, "threads": a.threads})
    out = RUNS / "oof" / f"{tag}.npz"
    if out.exists():
        print(f"{tag}: exists, skipping", flush=True)
        return
    train = D.add_next_event(D.load_train())
    test = D.load_test()
    test["next_event_id"] = -1
    last = test.groupby("sequence_id", sort=False).tail(1).index
    li, order = test.index.get_indexer(last), test.loc[last, "sequence_id"].to_numpy()
    parts = RUNS / "oof" / "parts" / tag
    parts.mkdir(parents=True, exist_ok=True)
    (RUNS / "logs").mkdir(parents=True, exist_ok=True)
    test_probs, fold_min = [], []

    def fit_predict(tr, va):
        k = len(test_probs) + 1
        if k > a.max_folds:
            raise StopFolds
        cache = parts / f"fold{k}.npz"
        if cache.exists():
            c = np.load(cache)
            if len(c["va"]) == len(va):
                test_probs.append(c["test"])
                print(f"  {tag} fold {k} loaded from cache", flush=True)
                return c["va"]
        t = time.time()
        model = SequenceModel(**cfg)
        model.fit(tr)
        test_probs.append(model.predict_proba(test)[li])
        p = model.predict_proba(va)
        np.savez_compressed(cache, va=p.astype(np.float32), test=test_probs[-1].astype(np.float32))
        fold_min.append((time.time() - t) / 60)
        print(f"  {tag} fold {k} done in {fold_min[-1]:.1f} min", flush=True)
        return p

    t0 = time.time()
    try:
        cv = cross_validate(fit_predict, train, return_oof=True)
    except StopFolds:
        print(f"{tag}: stopped after {a.max_folds} fold(s) (smoke mode); fold minutes {fold_min}", flush=True)
        return
    mins = (time.time() - t0) / 60
    np.savez_compressed(out, **cv.oof, test_proba=np.mean(test_probs, 0).astype(np.float32),
                        test_seq=order, fold_scores=np.array(cv.fold_scores))
    rec = {"id": tag, "cv": cv.mean, "sd": float(np.std(cv.fold_scores)), "folds": cv.fold_scores,
           "leak": cv.leak_check, "minutes": round(mins, 1), "where": "gpu", "override": a.override}
    with open(RUNS / "logs" / "results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{tag}: CV {cv.mean:.4f} ± {np.std(cv.fold_scores):.4f} ({mins:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
