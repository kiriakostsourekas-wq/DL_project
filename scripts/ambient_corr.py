"""Nested ambient_index class-slope correction on a blend's nested-OOF probabilities.
python scripts/ambient_corr.py blends/<tag>_stack.npz
Per fold k: fit 14 intercepts + 14 slopes (EDA r21 method) on the other 4 folds' nested-OOF rows, apply to fold k. No test labels."""
import sys, numpy as np, os, json
from pathlib import Path
EDA = Path(__file__).resolve().parents[1] / "round2" / "eda"
sys.path.insert(0, str(EDA))
from common import train, R   # noqa  (needs EVENTFLOW_DATA_DIR; R = $EVENTFLOW_RUNS)
import importlib.util, re
# reuse fit/apply from r21 without executing its main body
src = open(EDA / "r21.py").read()
ns = {"np": np}
for name in ("fit_bias_slope", "apply"):
    m = re.search(rf"^def {name}\(.*?(?=^\S)", src + "\nX", re.S | re.M); exec(m.group(0), ns)
fit_bias_slope, apply = ns["fit_bias_slope"], ns["apply"]
path = sys.argv[1]
d = np.load(path, allow_pickle=True)
P, y, fold, row = d["proba"].astype(np.float64), d["y"], d["fold"], d["row"]
df = train(); amb = np.nan_to_num(df.ambient_index.values[row], nan=0.0); amb = (amb - amb.mean()) / (amb.std() + 1e-9)
L = np.log(np.clip(P, 1e-15, 1))
ll = lambda Q, yy: -np.log(np.clip(Q[np.arange(len(yy)), yy], 1e-15, 1))
Q = np.empty_like(P); dl = []; ws = []
for f in range(5):
    tr = fold != f; te = ~tr
    b, w = fit_bias_slope(L[tr], y[tr], amb[tr]); Q[te] = apply(L[te], amb[te], b, w); ws.append(w)
    dl.append(float(ll(Q[te], y[te]).mean() - ll(P[te], y[te]).mean()))
base = [float(ll(P[fold == f], y[fold == f]).mean()) for f in range(5)]
corr = [float(ll(Q[fold == f], y[fold == f]).mean()) for f in range(5)]
seq = df.sequence_id.values[row]; per = pd_s = None
import pandas as pd
dd = pd.Series(ll(Q, y) - ll(P, y)).groupby(seq).mean(); se = dd.std() / np.sqrt(len(dd))
print("base", np.round(base, 5), np.mean(base).round(5)); print("corr", np.round(corr, 5), np.mean(corr).round(5))
print("delta per fold", np.round(dl, 6), "mean", np.mean(dl).round(6), "seq-SE", round(se, 6), "folds better", sum(x < 0 for x in dl))
print("mean slopes", np.round(np.mean(ws, 0), 4))
tag = os.path.basename(path).replace(".npz", "") + "+amb"
np.savez_compressed(R + f"/blends/{tag}.npz", proba=Q.astype(np.float32), y=y, fold=fold, row=row,
                    fold_scores=np.array(corr))
rec = {"id": tag, "cv": float(np.mean(corr)), "sd": float(np.std(corr)), "folds": corr, "delta_per_fold": dl,
       "delta_mean": float(np.mean(dl)), "delta_se": float(se), "slopes": np.round(np.mean(ws, 0), 4).tolist()}
open(R + "/logs/results.jsonl", "a").write(json.dumps(rec) + "\n")
