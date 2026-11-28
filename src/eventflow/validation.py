"""Local validation that mirrors how the test set was built.

Test prefixes are 90-220 events long and every test system is unseen in
training. So validation (1) holds out whole sequences and (2) scores only the
positions where the observed prefix is 90-220 events long, i.e. the current row
has event_index 89..219 and the target is the next row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_PREFIX = 90
MAX_PREFIX = 220
DEFAULT_SEED = 2210


def assign_folds(sequence_ids, n_folds: int = 5, seed: int = DEFAULT_SEED) -> pd.Series:
    """Map each sequence_id to a fold 0..n_folds-1 (whole sequences, shuffled)."""
    ids = np.array(sorted(pd.unique(np.asarray(sequence_ids))))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    folds = np.empty(len(ids), dtype=np.int8)
    folds[perm] = np.arange(len(ids)) % n_folds
    return pd.Series(folds, index=ids, name="fold")


def eval_mask(df: pd.DataFrame) -> np.ndarray:
    """Rows that are test-like prediction points: prefix length 90-220, target observed."""
    prefix_len = df["event_index"].to_numpy() + 1
    return (
        (df["next_event_id"].to_numpy() >= 0)
        & (prefix_len >= MIN_PREFIX)
        & (prefix_len <= MAX_PREFIX)
    )


def one_cut_per_sequence(df: pd.DataFrame, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Pick one random test-like row per sequence (exactly the test-set protocol).

    Noisier than scoring every eligible row, so use it as a check, not for tuning.
    """
    rng = np.random.default_rng(seed)
    eligible = np.flatnonzero(eval_mask(df))
    seq = df["sequence_id"].to_numpy()[eligible]
    order = rng.permutation(len(eligible))
    _, first = np.unique(seq[order], return_index=True)
    mask = np.zeros(len(df), dtype=bool)
    mask[eligible[order[first]]] = True
    return mask
