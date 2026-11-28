"""Diagnostics comparing generated continuations with real ones.

Four aspects, as the brief asks:
  marginal     event-frequency Jensen-Shannon divergence
  sequential   bigram / trigram JSD, transition-matrix distance, self-recurrence at lags 1-10
  diversity    distinct-n, duplicate rate among samples of one prefix,
               novelty of 8-grams with respect to the training histories (memorisation)
  temporal     log-gap Wasserstein distance, burst-length distribution, events per 10 time units
plus long-range structure: does the continuation keep the prefix's regime
(correlation of a prefix's RECOVERY share with its continuation's)?

Events are int arrays of shape (n_prefixes, n_samples, horizon); a real
continuation is the n_samples = 1 case.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.stats import pearsonr, wasserstein_distance

from .data import N_CLASSES

BURST_GAP = 0.3   # consecutive gaps below this (time units) form a burst
RECOVERY = 9


def js_divergence(p, q) -> float:
    """Jensen-Shannon divergence in bits (0 = identical, 1 = disjoint)."""
    p = np.asarray(p, float) / np.sum(p)
    q = np.asarray(q, float) / np.sum(q)
    m = (p + q) / 2

    def kl(a, b):
        nz = a > 0
        return np.sum(a[nz] * np.log2(a[nz] / b[nz]))

    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


def _rows(events: np.ndarray) -> np.ndarray:
    return events.reshape(-1, events.shape[-1])


def ngram_counts(events: np.ndarray, n: int) -> Counter:
    rows = _rows(events)
    keys = np.zeros((rows.shape[0], rows.shape[1] - n + 1), dtype=np.int64)
    for j in range(n):
        keys = keys * N_CLASSES + rows[:, j: rows.shape[1] - n + 1 + j]
    return Counter(keys.ravel().tolist())


def counter_jsd(a: Counter, b: Counter) -> float:
    keys = sorted(set(a) | set(b))
    return js_divergence([a.get(k, 0) for k in keys], [b.get(k, 0) for k in keys])


def transition_matrix(events: np.ndarray) -> np.ndarray:
    rows = _rows(events)
    T = np.zeros((N_CLASSES, N_CLASSES))
    np.add.at(T, (rows[:, :-1].ravel(), rows[:, 1:].ravel()), 1)
    return T / np.maximum(T.sum(axis=1, keepdims=True), 1)


def self_recurrence(events: np.ndarray, lags=range(1, 11)) -> np.ndarray:
    """P(event at t+k == event at t) for each lag k."""
    rows = _rows(events)
    return np.array([(rows[:, k:] == rows[:, :-k]).mean() for k in lags])


def distinct_n(events: np.ndarray, n: int) -> float:
    c = ngram_counts(events, n)
    return len(c) / sum(c.values())


def duplicate_rate(events: np.ndarray) -> float:
    """Share of samples that exactly repeat another sample of the same prefix."""
    dup = 0
    for per_prefix in events:
        _, counts = np.unique(per_prefix, axis=0, return_counts=True)
        dup += (counts[counts > 1]).sum()
    return dup / (events.shape[0] * events.shape[1])


def training_ngrams(train_events: list[np.ndarray], n: int) -> set:
    seen = set()
    for seq in train_events:
        if len(seq) >= n:
            seen.update(ngram_counts(seq[None, None, :], n).keys())
    return seen


def novel_ngram_rate(events: np.ndarray, seen: set, n: int) -> float:
    c = ngram_counts(events, n)
    total = sum(c.values())
    return sum(v for k, v in c.items() if k not in seen) / total


def burst_lengths(gaps: np.ndarray) -> np.ndarray:
    """Lengths of runs of consecutive short gaps, pooled over all continuations."""
    out = []
    for row in gaps.reshape(-1, gaps.shape[-1]) < BURST_GAP:
        run = 0
        for short in row:
            if short:
                run += 1
            elif run:
                out.append(run)
                run = 0
        if run:
            out.append(run)
    return np.asarray(out)


def regime_persistence(prefix_recovery_share: np.ndarray, events: np.ndarray) -> float:
    """Correlation between a prefix's RECOVERY share and its continuations' (averaged over samples)."""
    cont_share = (events == RECOVERY).mean(axis=(1, 2))
    return float(pearsonr(prefix_recovery_share, cont_share)[0])


def compare(generated: dict, real: dict, seen_8grams: set, prefix_recovery_share: np.ndarray) -> dict:
    """All diagnostics for a generator with several samples per prefix.

    Sample-size-dependent measures (JSDs, distinct-n, correlations) are computed
    with ONE sample per prefix, so generated and real sets have the same size,
    and then averaged over the samples. The duplicate rate uses all samples.
    """
    ge = generated["events"]
    per_sample = []
    for s in range(ge.shape[1]):
        one = {"events": ge[:, s:s + 1]}
        if generated.get("gaps") is not None:
            one["gaps"] = generated["gaps"][:, s:s + 1]
        per_sample.append(compare_one(one, real, seen_8grams, prefix_recovery_share))
    out = {k: float(np.mean([p[k] for p in per_sample])) for k in per_sample[0]}
    out["diversity: duplicate rate within prefix"] = duplicate_rate(ge) if ge.shape[1] > 1 else np.nan
    return out


def compare_one(generated: dict, real: dict, seen_8grams: set, prefix_recovery_share: np.ndarray) -> dict:
    """Diagnostics for one continuation per prefix against the real continuations.

    prefix_recovery_share belongs to the prefixes of the *generated* set.
    """
    ge, re_ = generated["events"], real["events"]
    out = {
        "marginal: event-frequency JSD": js_divergence(np.bincount(ge.ravel(), minlength=N_CLASSES),
                                                         np.bincount(re_.ravel(), minlength=N_CLASSES)),
        "sequential: bigram JSD": counter_jsd(ngram_counts(ge, 2), ngram_counts(re_, 2)),
        "sequential: trigram JSD": counter_jsd(ngram_counts(ge, 3), ngram_counts(re_, 3)),
        "sequential: transition-matrix mean |diff|": float(np.abs(transition_matrix(ge) - transition_matrix(re_)).mean()),
        "sequential: self-recurrence mean |diff| (lags 1-10)": float(np.abs(self_recurrence(ge) - self_recurrence(re_)).mean()),
        "long-range: prefix->continuation RECOVERY correlation": regime_persistence(prefix_recovery_share, ge),
        "diversity: distinct 4-grams": distinct_n(ge, 4),
        "memorisation: novel 8-grams vs training": novel_ngram_rate(ge, seen_8grams, 8),
    }
    if "gaps" in generated and generated["gaps"] is not None:
        gl, rl = np.log(generated["gaps"].ravel()), np.log(real["gaps"].ravel())
        gb, rb = burst_lengths(generated["gaps"]), burst_lengths(real["gaps"])
        top = max(gb.max(initial=1), rb.max(initial=1))
        out.update({
            "temporal: log-gap Wasserstein": float(wasserstein_distance(gl, rl)),
            "temporal: burst-length JSD": js_divergence(np.bincount(gb, minlength=top + 1)[1:] + 1e-9,
                                                         np.bincount(rb, minlength=top + 1)[1:] + 1e-9),
            "temporal: mean events per 10 time units": float(
                generated["events"].shape[-1] / generated["gaps"].sum(axis=-1).mean() * 10),
        })
    return out
