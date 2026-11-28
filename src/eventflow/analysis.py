"""Information measures used in data exploration and error analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd


def discretize(values, n_bins: int = 10) -> np.ndarray:
    """Quantile-bin a numeric column; columns with <= 12 distinct values stay as-is.

    Missing values get their own bin (-1).
    """
    s = pd.Series(np.asarray(values))
    if s.nunique(dropna=True) <= 12:
        codes, _ = pd.factorize(s, use_na_sentinel=True)
        return codes
    return pd.qcut(s, n_bins, labels=False, duplicates="drop").fillna(-1).astype(int).to_numpy()


def mutual_information(x, y) -> float:
    """I(X; Y) in nats from the empirical joint distribution of two discrete arrays."""
    table = pd.crosstab(np.asarray(x), np.asarray(y)).to_numpy(dtype=float)
    p = table / table.sum()
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    nz = p > 0
    return float(np.sum(p[nz] * np.log(p[nz] / (px @ py)[nz])))


def conditional_mutual_information(x, y, z) -> float:
    """I(X; Y | Z) in nats: how much X tells about Y beyond what Z already tells."""
    x, y, z = map(np.asarray, (x, y, z))
    total = 0.0
    for value in np.unique(z):
        s = z == value
        total += s.mean() * mutual_information(x[s], y[s])
    return total


def shuffled_cmi(x, y, z, seed: int = 0) -> float:
    """CMI after shuffling X within each Z group: the estimator's bias floor."""
    x, y, z = map(np.asarray, (x, y, z))
    rng = np.random.default_rng(seed)
    xs = x.copy()
    for value in np.unique(z):
        idx = np.flatnonzero(z == value)
        xs[idx] = x[rng.permutation(idx)]
    return conditional_mutual_information(xs, y, z)


def entropy(p) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0] / p.sum()
    return float(-np.sum(p * np.log(p)))
