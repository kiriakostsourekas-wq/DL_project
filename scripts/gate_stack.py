"""X02: regime-gated stack. Multinomial LR on member log-probs, plus context features and
member-log-prob x context interactions, so the trust in each member can change with
prefix length and the current event (a linear 'gate'). Nested CV over the same 5 folds.
No test labels are read."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eventflow import data as D  # noqa
from eventflow import blending as B  # noqa
RUNS = Path(os.environ.get("EVENTFLOW_RUNS", Path(__file__).resolve().parents[1] / "round2_runs"))
ids = sys.argv[1].split(",")
C = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
d = {i: np.load(RUNS / "oof" / f"{i}.npz", allow_pickle=True) for i in ids}
ref = d[ids[0]]; rows, y, fold = ref["row"], ref["y"], ref["fold"]
tr = D.add_next_event(D.load_train()); te = D.load_test()
last = te.groupby("sequence_id", sort=False).tail(1).set_index("sequence_id").loc[ref["test_seq"]]

def ctx(k, ev, sev):
    ks = (k - 155.0) / 40.0
    oh = np.eye(14)[ev]
    return np.column_stack([ks, ks ** 2, oh, sev])

E_oof = ctx(tr["event_index"].to_numpy()[rows] + 1.0, tr["event_id"].to_numpy()[rows], tr["severity"].to_numpy()[rows])
E_te = ctx(last["event_index"].to_numpy() + 1.0, last["event_id"].to_numpy(), last["severity"].to_numpy())
P = [d[i]["proba"] for i in ids]; T = [d[i]["test_proba"] for i in ids]

def extra(probas, E):
    L = np.concatenate([np.log(np.clip(p, 1e-7, 1)) for p in probas], 1)
    return np.concatenate([E, L * E[:, :1]], 1)   # context + (log-prob x prefix length)

t = time.time()
scores, oof = B.nested_score(lambda: B.Stack(C=C), P, y, fold, extra=extra(P, E_oof))
full = B.Stack(C=C).fit(P, y, extra(P, E_oof))
tag = "+".join(ids) + f"_gate_C{C:g}"
np.savez_compressed(RUNS / "blends" / f"{tag}.npz", proba=oof.astype(np.float32), y=y, fold=fold, row=rows,
                    test_proba=full.predict(T, extra(T, E_te)).astype(np.float32), test_seq=ref["test_seq"])
rec = {"id": f"{'+'.join(ids)}|gate_stack_C{C:g}", "cv": float(np.mean(scores)), "sd": float(np.std(scores)),
       "folds": scores, "minutes": round((time.time() - t) / 60, 1)}
open(RUNS / "logs" / "results.jsonl", "a").write(json.dumps(rec) + "\n")
print(rec, flush=True)
