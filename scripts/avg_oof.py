"""Seed averaging: python scripts/avg_oof.py OUT A,B[,C] -> oof/OUT.npz (mean of probabilities, no refit)."""
import os, sys, numpy as np
from pathlib import Path
R = Path(os.environ.get("EVENTFLOW_RUNS", Path(__file__).resolve().parents[1] / "round2_runs")) / "oof"; out, ids = sys.argv[1], sys.argv[2].split(",")
d = [np.load(R / f"{i}.npz", allow_pickle=True) for i in ids]
for x in d[1:]:
    assert np.array_equal(x["row"], d[0]["row"]) and np.array_equal(x["test_seq"], d[0]["test_seq"])
P = np.mean([x["proba"] for x in d], 0); y, f = d[0]["y"], d[0]["fold"]
s = [-np.log(np.clip(P[f == k][np.arange((f == k).sum()), y[f == k]], 1e-15, 1)).mean() for k in range(5)]
np.savez_compressed(R / f"{out}.npz", row=d[0]["row"], fold=f, y=y, proba=P.astype(np.float32),
                    test_proba=np.mean([x["test_proba"] for x in d], 0).astype(np.float32),
                    test_seq=d[0]["test_seq"], fold_scores=np.array(s))
print(out, ids, f"CV {np.mean(s):.4f} ± {np.std(s):.4f}")
