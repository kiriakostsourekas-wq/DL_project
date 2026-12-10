"""Round-2 post-hoc combiners of out-of-fold (OOF) probabilities.

Every combiner has fit(probas, y) -> self and predict(probas) -> (N, 14) probabilities,
where `probas` is a list of (N, 14) arrays, one per member model. `nested_score` fits
on four folds' OOF rows and scores the fifth, so the reported number is never
measured on rows the combiner was fitted on. Base fits and model selection are
not repeated inside this split, so this is not fully nested pipeline validation.

  LinearBlend    (X01)  p = sum_i w_i p_i, w >= 0, sum w = 1
  GeoBlend       (X08)  log p = sum_i w_i log p_i - log Z   (log-linear pooling, w >= 0, free scale)
  HillClimb      (X09)  Caruana et al. 2004: greedy forward selection with replacement
  ClassTemp      (X10)  any base combiner, then softmax(log p / T + b_c): one temperature + 14 biases
  Stack          (X03)  multinomial logistic regression on the members' log-probabilities
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp

EPS = 1e-7


def logloss(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.0))))


def _logs(probas):
    return [np.log(np.clip(p.astype(np.float64), EPS, 1.0)) for p in probas]


class LinearBlend:
    def fit(self, probas, y):
        P = [p.astype(np.float64) for p in probas]
        n = len(P)

        def f(z):
            w = np.exp(z - z.max()); w /= w.sum()
            p = sum(wi * pi for wi, pi in zip(w, P))
            return logloss(p, y)
        res = minimize(f, np.zeros(n), method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 4000})
        w = np.exp(res.x - res.x.max()); self.w = w / w.sum()
        return self

    def predict(self, probas):
        p = sum(wi * pi.astype(np.float64) for wi, pi in zip(self.w, probas))
        return p / p.sum(1, keepdims=True)


class GeoBlend:
    """Weighted geometric mean (product of experts). Weights need not sum to 1, so the
    overall sharpness (an implicit temperature) is learned too."""

    def fit(self, probas, y):
        L = np.stack(_logs(probas))  # (M, N, C)
        M = len(L)

        def f(w):
            z = np.tensordot(w, L, axes=1)
            lp = log_softmax(z, axis=1)
            val = -lp[np.arange(len(y)), y].mean()
            q = np.exp(lp); q[np.arange(len(y)), y] -= 1.0      # dloss/dz = softmax - onehot
            grad = np.einsum("nc,mnc->m", q, L) / len(y)
            return val, grad
        res = minimize(f, np.full(M, 1.0 / M), jac=True, method="L-BFGS-B", bounds=[(0, None)] * M)
        self.w = res.x
        return self

    def predict(self, probas):
        z = np.tensordot(self.w, np.stack(_logs(probas)), axes=1)
        return np.exp(log_softmax(z, axis=1))


class HillClimb:
    """Caruana ensemble selection: start empty, repeatedly add (with replacement) the member
    whose addition most lowers log loss of the running average; weights = selection counts."""

    def __init__(self, n_iter: int = 60, init_best: int = 1):
        self.n_iter = n_iter
        self.init_best = init_best

    def fit(self, probas, y):
        P = [p.astype(np.float64) for p in probas]
        M = len(P)
        counts = np.zeros(M)
        order = np.argsort([logloss(p, y) for p in P])
        cur = np.zeros_like(P[0])
        for j in order[: self.init_best]:
            counts[j] += 1; cur += P[j]
        best = logloss(cur / counts.sum(), y)
        for _ in range(self.n_iter):
            k = counts.sum() + 1
            scores = [logloss((cur + P[j]) / k, y) for j in range(M)]
            j = int(np.argmin(scores))
            if scores[j] >= best - 1e-6:
                break
            best = scores[j]; counts[j] += 1; cur += P[j]
        self.w = counts / counts.sum()
        return self

    def predict(self, probas):
        p = sum(wi * pi.astype(np.float64) for wi, pi in zip(self.w, probas))
        return p / p.sum(1, keepdims=True)


class ClassTemp:
    """Calibration on top of a base combiner: softmax(log p / T + b), 1 temperature, 14 class biases."""

    def __init__(self, base):
        self.base = base

    def fit(self, probas, y):
        self.base.fit(probas, y)
        lp = np.log(np.clip(self.base.predict(probas), EPS, 1.0))
        C = lp.shape[1]
        Y = np.eye(C)[y]

        def f(th):
            a, b = th[0], th[1:]
            z = a * lp + b
            ls = log_softmax(z, axis=1)
            val = -(ls * Y).sum(1).mean()
            q = np.exp(ls) - Y
            return val, np.r_[(q * lp).sum() / len(y), q.mean(0)]
        res = minimize(f, np.r_[1.0, np.zeros(C)], jac=True, method="L-BFGS-B")
        self.a, self.b = res.x[0], res.x[1:]
        return self

    def predict(self, probas):
        lp = np.log(np.clip(self.base.predict(probas), EPS, 1.0))
        return np.exp(log_softmax(self.a * lp + self.b, axis=1))


class Stack:
    """Multinomial logistic regression on the concatenated member log-probabilities (+ optional extra
    features). L2-regularised; C chosen by the caller (do not tune it on the scored fold)."""

    def __init__(self, C: float = 0.05, extra=None):
        self.C = C
        self.extra = extra

    def _X(self, probas, extra):
        X = np.concatenate(_logs(probas), axis=1)
        if extra is not None:
            X = np.concatenate([X, extra], axis=1)
        return X

    def fit(self, probas, y, extra=None):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        X = self._X(probas, extra)
        self.sc = StandardScaler().fit(X)
        self.lr = LogisticRegression(C=self.C, max_iter=300).fit(self.sc.transform(X), y)
        return self

    def predict(self, probas, extra=None):
        return self.lr.predict_proba(self.sc.transform(self._X(probas, extra)))


def nested_score(make, probas, y, fold, extra=None):
    """Cross-fit the combiner over existing OOF predictions; base fits are reused."""
    out = np.zeros_like(probas[0], dtype=np.float64)
    scores = []
    for k in np.unique(fold):
        tr, va = fold != k, fold == k
        c = make()
        if extra is None:
            c.fit([p[tr] for p in probas], y[tr]); out[va] = c.predict([p[va] for p in probas])
        else:
            c.fit([p[tr] for p in probas], y[tr], extra[tr]); out[va] = c.predict([p[va] for p in probas], extra[va])
        scores.append(logloss(out[va], y[va]))
    return scores, out
