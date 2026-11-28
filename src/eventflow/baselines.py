"""Count-based reference models (no learning beyond counting)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import N_CLASSES


def _context_keys(df: pd.DataFrame, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Encode the last `order` events (ending at each row) as one integer key.

    Returns (keys, valid) where valid is False when the sequence is too short.
    df must be sorted by sequence then event_index.
    """
    ev = df["event_id"].to_numpy().astype(np.int64)
    seq = df["sequence_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
    seq_start = np.repeat(starts, np.diff(np.r_[starts, len(df)]))
    pos = np.arange(len(df))
    keys = np.zeros(len(df), dtype=np.int64)
    valid = np.ones(len(df), dtype=bool)
    for lag in range(order):
        p = pos - lag
        ok = p >= seq_start
        valid &= ok
        keys = keys * N_CLASSES + np.where(ok, ev[np.maximum(p, 0)], 0)
    return keys, valid


class NGramModel:
    """P(next | last `order` events), smoothed toward the class prior.

    order=0 is the class prior; order=1 is the previous-event transition table.
    `alpha` is the pseudo-count mass given to the prior for every context.
    """

    def __init__(self, order: int = 1, alpha: float = 1.0):
        self.order = order
        self.alpha = alpha

    def fit(self, df: pd.DataFrame) -> "NGramModel":
        y = df["next_event_id"].to_numpy()
        has_target = y >= 0
        self.prior_ = np.bincount(y[has_target], minlength=N_CLASSES) / has_target.sum()
        keys, valid = _context_keys(df, self.order)
        m = has_target & valid
        counts = pd.crosstab(keys[m], y[m]).reindex(columns=range(N_CLASSES), fill_value=0)
        self.counts_ = counts
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Next-event probabilities for every row of df.

        Pass complete histories (whole sequences or test prefixes) and select
        rows afterwards: the context of a row is read from the rows before it
        in df, so a pre-filtered df would lose history.
        """
        keys, valid = _context_keys(df, self.order)
        c = self.counts_.reindex(keys).fillna(0).to_numpy(dtype=float, copy=True)
        c[~valid] = 0  # too-short history: fall back to the prior
        pseudo = self.alpha * N_CLASSES * self.prior_
        return (c + pseudo) / (c.sum(axis=1, keepdims=True) + pseudo.sum())
