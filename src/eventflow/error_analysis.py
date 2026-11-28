"""Error analysis on out-of-fold predictions (results/oof/<id>.npz).

An OOF record holds, for every test-like row of the training data:
  row   position of the row in the training frame (D.add_next_event(D.load_train()))
  fold  validation fold it was predicted in
  y     true next event
  proba predicted distribution (14 classes)

All functions return DataFrames, so the notebook only does plotting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import EVENT_TYPES, N_CLASSES


def row_loss(oof: dict) -> np.ndarray:
    p = oof["proba"][np.arange(len(oof["y"])), oof["y"]].astype(np.float64)
    return -np.log(np.clip(p, 1e-15, 1.0))


def per_class(oof: dict) -> pd.DataFrame:
    """How the model does on each true class."""
    y, P = oof["y"], oof["proba"]
    loss = row_loss(oof)
    pred = P.argmax(axis=1)
    rows = []
    for k, name in enumerate(EVENT_TYPES):
        is_k = y == k
        rows.append({
            "class": name,
            "share": is_k.mean(),
            "mean predicted prob": P[:, k].mean(),          # calibration-in-the-large: should equal share
            "log loss when true": loss[is_k].mean(),
            "contribution to total loss": loss[is_k].sum() / loss.sum(),
            "prob given when true (median)": np.median(P[is_k, k]),
            "recall@1": (pred[is_k] == k).mean(),
            "precision@1": (y[pred == k] == k).mean() if (pred == k).any() else np.nan,
        })
    return pd.DataFrame(rows).set_index("class")


def confusion(oof: dict) -> pd.DataFrame:
    """Rows: true class; columns: top-1 predicted class; normalised per true class."""
    pred = oof["proba"].argmax(axis=1)
    C = np.zeros((N_CLASSES, N_CLASSES))
    np.add.at(C, (oof["y"], pred), 1)
    return pd.DataFrame(C / C.sum(axis=1, keepdims=True), index=EVENT_TYPES, columns=EVENT_TYPES)


def reliability(oof: dict, n_bins: int = 15) -> tuple[pd.DataFrame, float]:
    """Calibration over all (row, class) pairs: predicted probability vs observed frequency.

    Returns the per-bin table and the expected calibration error (weighted mean
    |observed - predicted| over bins).
    """
    P = oof["proba"].ravel()
    hit = (oof["y"][:, None] == np.arange(N_CLASSES)[None, :]).ravel()
    edges = np.quantile(P, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, P, side="right") - 1, 0, n_bins - 1)
    t = pd.DataFrame({"bin": b, "p": P, "hit": hit}).groupby("bin").agg(
        predicted=("p", "mean"), observed=("hit", "mean"), n=("p", "size"))
    ece = float(np.sum(t["n"] * (t["observed"] - t["predicted"]).abs()) / t["n"].sum())
    return t, ece


def context_table(oof: dict, train: pd.DataFrame) -> pd.DataFrame:
    """Per-row loss with the situation it was predicted in (all computed causally)."""
    rows = oof["row"]
    df = train.iloc[rows]
    ev = train["event_id"].to_numpy()
    seq = train["sequence_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
    seq_start = np.repeat(starts, np.diff(np.r_[starts, len(train)]))

    def recent_count(k, w):
        out = np.zeros(len(rows), dtype=int)
        for lag in range(w):
            pos = rows - lag
            out += ((pos >= seq_start[rows]) & (ev[np.maximum(pos, 0)] == k)).astype(int)
        return out

    idx = np.arange(len(train))
    last_repl = np.maximum.accumulate(np.where(ev == EVENT_TYPES.index("COMPONENT_REPLACED"), idx, -1))
    since_repl = np.where(last_repl[rows] >= seq_start[rows], rows - last_repl[rows], -1)
    P = oof["proba"]
    return pd.DataFrame({
        "loss": row_loss(oof),
        "true": [EVENT_TYPES[k] for k in oof["y"]],
        "predicted": [EVENT_TYPES[k] for k in P.argmax(axis=1)],
        "confidence": P.max(axis=1),
        "entropy": -(P * np.log(np.clip(P, 1e-15, 1))).sum(axis=1),
        "current event": df["event_type"].to_numpy(),
        "prefix length": df["event_index"].to_numpy() + 1,
        "cooling faults in last 5": recent_count(EVENT_TYPES.index("COOLING_FAULT"), 5),
        "recoveries in last 10": recent_count(EVENT_TYPES.index("RECOVERY"), 10),
        "events since component replaced": since_repl,
        "device_family": df["device_family"].to_numpy(),
        "sequence_id": df["sequence_id"].to_numpy(),
    }, index=rows)


def loss_by(ctx: pd.DataFrame, column: str, bins=None) -> pd.DataFrame:
    key = pd.cut(ctx[column], bins) if bins is not None else ctx[column]
    return ctx.groupby(key, observed=True)["loss"].agg(["mean", "size"]).rename(
        columns={"mean": "mean log loss", "size": "rows"})


def compare(oof_a: dict, oof_b: dict, names=("a", "b")) -> pd.DataFrame:
    """Per true class: mean loss of each model and the difference (b - a)."""
    assert np.array_equal(oof_a["row"], oof_b["row"])
    la, lb = row_loss(oof_a), row_loss(oof_b)
    t = pd.DataFrame({names[0]: la, names[1]: lb, "true": [EVENT_TYPES[k] for k in oof_a["y"]]})
    out = t.groupby("true")[[names[0], names[1]]].mean()
    out[f"{names[1]} - {names[0]}"] = out[names[1]] - out[names[0]]
    out[f"share of rows {names[1]} better"] = t.assign(better=lb < la).groupby("true")["better"].mean()
    return out.sort_values(f"{names[1]} - {names[0]}")


def hardest_cases(oof: dict, train: pd.DataFrame, n: int = 10, history: int = 8) -> pd.DataFrame:
    """The rows with the highest loss, with the recent history that led to them."""
    loss = row_loss(oof)
    worst = np.argsort(loss)[::-1][:n]
    ev = train["event_type"].to_numpy()
    out = []
    for i in worst:
        r = oof["row"][i]
        start = r - train["event_index"].iloc[r]
        recent = ev[max(start, r - history + 1): r + 1]
        top = np.argsort(oof["proba"][i])[::-1][:3]
        out.append({"sequence_id": train["sequence_id"].iloc[r], "prefix length": int(train["event_index"].iloc[r]) + 1,
                    "recent events": " → ".join(recent), "true next": EVENT_TYPES[oof["y"][i]],
                    "p(true)": oof["proba"][i, oof["y"][i]], "loss": loss[i],
                    "top-3 predicted": ", ".join(f"{EVENT_TYPES[k]} {oof['proba'][i, k]:.2f}" for k in top)})
    return pd.DataFrame(out)
