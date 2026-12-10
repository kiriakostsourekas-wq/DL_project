"""Turn event tables into padded per-history tensors.

Each event becomes one token:
  - event type (categorical, embedded)
  - severity (categorical, embedded)
  - continuous inputs, standardised with training-fold statistics:
      cleaned sensor readings and both probe averages ("measurements"),
      log time since the previous event ("gaps"),
      event_index ("position").
No aggregated history features: the network has to learn its own summary of
the past. Cleaning reuses FeatureBuilder (spike removal, carry-forward
imputation), fitted on training histories only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..features import SENSORS, FeatureBuilder
from ..validation import eval_mask

MEASUREMENT_COLS = SENSORS + ["vibration_avg", "temperature_avg"]
IGNORE = -100  # target value for positions without a label (padding, last event)


@dataclass
class EncodedSequences:
    event: np.ndarray       # (S, L) int64, padded with 0
    severity: np.ndarray    # (S, L) int64
    cont: np.ndarray        # (S, L, C) float32
    target: np.ndarray      # (S, L) int64, IGNORE where unlabeled
    test_like: np.ndarray   # (S, L) bool, positions scored in validation
    rows: np.ndarray        # (S, L) int64, row of the source frame, -1 for padding
    lengths: np.ndarray     # (S,)

    def __len__(self) -> int:
        return len(self.lengths)

    def subset(self, idx) -> "EncodedSequences":
        return EncodedSequences(*(getattr(self, f)[idx] for f in self.__dataclass_fields__))


class SequenceEncoder:
    def __init__(self, use_measurements: bool = True, use_gaps: bool = True, use_position: bool = True,
                 feature_kwargs: dict | None = None, late_groups=None):
        self.use_measurements = use_measurements
        self.use_gaps = use_gaps
        self.use_position = use_position
        self.feature_kwargs = feature_kwargs or {}
        # F01 late fusion: engineered history features appended AFTER the token channels in `cont`;
        # the late-fusion network routes them to the head only (never into the recurrence).
        self.late_groups = list(late_groups or [])
        self.n_late = 0

    def _groups(self) -> list[str]:
        groups = ["event"]
        if self.use_measurements:
            groups.append("measurements")
        if self.use_gaps:
            groups.append("timing")
        if self.use_position:
            groups.append("position")
        for g in self.late_groups:
            if g not in groups:
                groups.append(g)
        return groups

    def _continuous(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        if self.use_measurements:
            cols += MEASUREMENT_COLS
        if self.use_gaps:
            cols.append("log_gap_prev")
        if self.use_position:
            cols.append("event_index")
        base = X[cols].to_numpy(dtype=np.float64) if cols else np.zeros((len(X), 1), dtype=np.float64)
        if self.late_groups:
            late = X[self.late_cols_].to_numpy(dtype=np.float64)
            # counts are heavy-tailed: signed log1p keeps the standardised values well scaled
            late = np.sign(late) * np.log1p(np.abs(late))
            return np.concatenate([base, late], axis=1)
        return base

    @property
    def n_cont(self) -> int:
        n = len(MEASUREMENT_COLS) * self.use_measurements + self.use_gaps + self.use_position
        return max(n, 1) + self.n_late

    def fit(self, df: pd.DataFrame) -> "SequenceEncoder":
        self.fb_ = FeatureBuilder(self._groups(), **self.feature_kwargs).fit(df)
        X = self.fb_.transform(df)
        if self.late_groups:
            only = FeatureBuilder(self.late_groups, **self.feature_kwargs).fit(df.head(1000)).transform(df.head(1000))
            self.late_cols_ = [c for c in only.columns if c not in ("event", "severity")]
            self.n_late = len(self.late_cols_)
        C = self._continuous(X)
        self.mean_ = C.mean(axis=0)
        self.std_ = C.std(axis=0) + 1e-6
        return self

    def transform(self, df: pd.DataFrame) -> EncodedSequences:
        X = self.fb_.transform(df)
        cont = (self._continuous(X) - self.mean_) / self.std_
        if self.late_groups:
            cont = np.clip(cont, -6, 6)
        cont = cont.astype(np.float32)
        seq = df["sequence_id"].to_numpy()
        starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
        lengths = np.diff(np.r_[starts, len(df)])
        S, L = len(starts), int(lengths.max())
        # position of every row inside the padded (S, L) grid
        s_idx = np.repeat(np.arange(S), lengths)
        t_idx = np.arange(len(df)) - np.repeat(starts, lengths)

        def grid(values, fill, dtype):
            out = np.full((S, L) + values.shape[1:], fill, dtype=dtype)
            out[s_idx, t_idx] = values
            return out

        y = df["next_event_id"].to_numpy().astype(np.int64)
        return EncodedSequences(
            event=grid(df["event_id"].to_numpy().astype(np.int64), 0, np.int64),
            severity=grid(df["severity"].to_numpy().astype(np.int64), 0, np.int64),
            cont=grid(cont, 0.0, np.float32),
            target=grid(np.where(y >= 0, y, IGNORE), IGNORE, np.int64),
            test_like=grid(eval_mask(df), False, bool),
            rows=grid(np.arange(len(df)), -1, np.int64),
            lengths=lengths,
        )
