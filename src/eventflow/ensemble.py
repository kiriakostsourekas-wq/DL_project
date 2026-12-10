"""Weighted average of model probabilities, with weights fitted on out-of-fold predictions.

Validation cross-fits the weights: weights for fold k are fitted on the other
folds' existing out-of-fold predictions. Base-model fitting and configuration
selection are not repeated inside those splits. This is a development estimate,
not fully nested validation.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def blend(probas: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    p = sum(w * pr for w, pr in zip(weights, probas))
    return p / p.sum(axis=1, keepdims=True)


def mean_log_loss(proba: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-15, 1.0))))


def fit_weights(probas: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Non-negative weights summing to 1 that minimise log loss (softmax parametrisation)."""
    n = len(probas)
    probas = [p.astype(np.float64) for p in probas]

    def loss(z):
        w = np.exp(z - z.max())
        return mean_log_loss(blend(probas, w / w.sum()), y)

    res = minimize(loss, np.zeros(n), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 2000})
    w = np.exp(res.x - res.x.max())
    return w / w.sum()


def nested_cv(probas: list[np.ndarray], y: np.ndarray, fold: np.ndarray) -> tuple[list[float], list[np.ndarray]]:
    """Cross-fit weights over existing OOF predictions (legacy function name).

    Base-model fitting and selection are not nested inside these splits.
    """
    scores, weights = [], []
    for k in np.unique(fold):
        out = fold != k
        w = fit_weights([p[out] for p in probas], y[out])
        scores.append(mean_log_loss(blend([p[~out] for p in probas], w), y[~out]))
        weights.append(w)
    return scores, weights
