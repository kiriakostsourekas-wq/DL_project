"""Paired fold deltas of every round-2 screening run vs its same-settings baseline -> CSV + figure."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
log = pd.read_csv(ROOT / "results" / "eda2_experiment_log.csv").set_index("exp_id")
rows = []
for exp_id, r in log.iterrows():
    base = "E2H00" if exp_id.startswith("E2H") else "E2L00"
    if exp_id == base:
        continue
    d = np.array(json.loads(r.fold_scores)) - np.array(json.loads(log.loc[base, "fold_scores"]))
    rows.append({"exp_id": exp_id, "model": r.model, "change": r.notes.split(";")[0],
                 "val_logloss": r.val_logloss, "baseline": log.loc[base, "val_logloss"],
                 "delta_mean": round(d.mean(), 4), "delta_sd": round(d.std(ddof=1), 4),
                 "folds_improved": int((d < 0).sum()), "fold_deltas": json.dumps(np.round(d, 4).tolist())})
out = pd.DataFrame(rows).sort_values(["model", "delta_mean"])
out.to_csv(ROOT / "results" / "eda2" / "feature_group_deltas.csv", index=False)
print(out.drop(columns="fold_deltas").to_string(index=False))
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=False)
for ax, (model, g) in zip(axes, out.groupby("model")):
    ax.barh(g.change.str.replace("defaults + ", ""), g.delta_mean, xerr=g.delta_sd,
            color=["tab:green" if v < 0 else "tab:red" for v in g.delta_mean])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"{model}: Δ val log loss vs baseline (5 folds)")
    ax.set_xlabel("Δ log loss (negative = better)")
plt.tight_layout()
plt.savefig(ROOT / "results" / "figures" / "eda2_feature_groups.png", dpi=130)
