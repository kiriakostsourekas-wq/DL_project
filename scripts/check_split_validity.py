"""Is whole-sequence CV optimistic compared with a rolling (forward-chaining) split?

A rolling split would only be needed if systems shared a timeline or drifted
with their order. This script checks both and compares the two split schemes
directly at equal training size.

Usage:  python scripts/check_split_validity.py
Writes results/split_check_drift.csv and results/split_check_rolling_vs_random.csv.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr

from eventflow import data as D
from eventflow import validation as V
from eventflow.baselines import NGramModel
from eventflow.experiments import log_loss_rows

RESULTS = D.REPO_ROOT / "results"
SEED = 2210


def drift_checks(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, df in [("train", train), ("test", test)]:
        first = df.groupby("sequence_id").timestamp.first()
        rows.append({"check": f"{name}: first timestamp of each system (min / median / max)",
                     "statistic": f"{first.min():.2f} / {first.median():.2f} / {first.max():.2f}", "p_value": np.nan})

    m = V.eval_mask(train)
    per_sys = train.groupby("sequence_id").agg(
        length=("event_index", "size"), mean_vibration=("vibration_reading", "mean"),
        mean_coolant_flow=("coolant_flow", "mean"), mean_severity=("severity", "mean"),
        duration=("timestamp", "last"))
    per_sys["recovery_share"] = train[m].groupby("sequence_id").next_event_id.apply(lambda s: (s == 9).mean())
    order = np.arange(len(per_sys))  # groupby sorts ids, so this is the system ID order
    for col in per_sys.columns:
        rho, p = spearmanr(order, per_sys[col])
        rows.append({"check": f"Spearman: {col} vs system ID order", "statistic": f"rho = {rho:+.3f}", "p_value": p})

    decile = order * 10 // len(order)
    family = train.groupby("sequence_id").device_family.first()
    p = chi2_contingency(pd.crosstab(decile, family.to_numpy()))[1]
    rows.append({"check": "Chi-square: device_family vs system ID decile", "statistic": "", "p_value": p})

    # Rows within a system are not independent, so permute whole systems.
    counts = pd.crosstab(train.sequence_id[m], train.next_event_id[m]).reindex(per_sys.index)

    def chi2_stat(groups):
        t = counts.groupby(groups).sum().to_numpy(float)
        e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
        return ((t - e) ** 2 / e).sum()

    rng = np.random.default_rng(SEED)
    observed = chi2_stat(decile)
    null = np.array([chi2_stat(rng.permutation(decile)) for _ in range(1000)])
    rows.append({"check": "Permutation (whole systems): next-event mix vs system ID decile",
                 "statistic": f"chi2 = {observed:.0f}", "p_value": (null >= observed).mean()})
    return pd.DataFrame(rows)


def rolling_vs_random(train: pd.DataFrame, orders=(1, 3), n_blocks=6, repeats=5) -> pd.DataFrame:
    ids = np.array(sorted(train.sequence_id.unique()))
    blocks = np.array_split(np.arange(len(ids)), n_blocks)
    rng = np.random.default_rng(SEED)

    def score(train_ids, val_ids, order):
        tr = train[train.sequence_id.isin(train_ids)]
        va = train[train.sequence_id.isin(val_ids)]
        proba = NGramModel(order, alpha=1.0).fit(tr).predict_proba(va)
        mv = V.eval_mask(va)
        return log_loss_rows(proba[mv], va.next_event_id.to_numpy()[mv]).mean()

    rows = []
    for order in orders:
        for k in range(n_blocks - 1):
            tr_ids = ids[np.concatenate(blocks[: k + 1])]
            va_ids = ids[blocks[k + 1]]
            rolling = score(tr_ids, va_ids, order)
            random = []
            for _ in range(repeats):
                perm = rng.permutation(len(ids))
                random.append(score(ids[perm[: len(tr_ids)]], ids[perm[len(tr_ids): len(tr_ids) + len(va_ids)]], order))
            rows.append({"model": f"n-gram, last {order} event(s)", "step": k + 1, "train_systems": len(tr_ids),
                         "val_systems": len(va_ids), "rolling_logloss": rolling,
                         "random_logloss_mean": np.mean(random), "random_logloss_sd": np.std(random),
                         "rolling_minus_random": rolling - np.mean(random)})
    return pd.DataFrame(rows)


def main() -> None:
    train = D.add_next_event(D.load_train())
    test = D.load_test()

    drift = drift_checks(train, test)
    drift.to_csv(RESULTS / "split_check_drift.csv", index=False)
    print(drift.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    comp = rolling_vs_random(train)
    comp.to_csv(RESULTS / "split_check_rolling_vs_random.csv", index=False, float_format="%.4f")
    print()
    print(comp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    summary = comp.groupby("model")[["rolling_logloss", "random_logloss_mean", "rolling_minus_random"]].mean()
    print("\nMean over steps (rolling minus random > 0 would mean random splits are optimistic):")
    print(summary.to_string(float_format=lambda v: f"{v:+.4f}" if abs(v) < 0.1 else f"{v:.4f}"))


if __name__ == "__main__":
    main()
