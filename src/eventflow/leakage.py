"""Lookahead (future-information) guard.

The rule: whatever a feature function or model outputs for row t of a history
may depend only on rows 0..t of that same history. We test it directly: cut
histories at random positions t, run the function on the truncated copies, and
require the output at t to match the output on the full history within numerical
tolerance. A discrepancy catches leakage affecting the sampled predictions.
Passing this check is not a proof against every possible form of leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .data import add_next_event

CUT_SUFFIX = "~cut"


class LookaheadError(AssertionError):
    """Raised when an output at row t changes once rows after t are removed."""


@dataclass
class LeakCheckResult:
    n_cuts: int
    max_abs_diff: float
    atol: float

    @property
    def passed(self) -> bool:
        return self.max_abs_diff <= self.atol

    def summary(self) -> str:
        status = "passed" if self.passed else "FAILED"
        return f"{status}: {self.n_cuts} truncated histories, max |diff| {self.max_abs_diff:.2e} (atol {self.atol:.0e})"


def make_truncated_copies(
    df: pd.DataFrame,
    n_sequences: int = 40,
    cuts_per_sequence: int = 3,
    seed: int = 0,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Cut randomly chosen histories of df at random positions.

    Returns (copies, orig_pos, copy_pos): `copies` holds the truncated histories
    under new sequence ids, with targets recomputed so the last row of each copy
    has no target; row orig_pos[i] of df corresponds to row copy_pos[i] of copies
    (the last row of a copy). df must be sorted by sequence then event_index.
    """
    rng = np.random.default_rng(seed)
    seq = df["sequence_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
    lengths = np.diff(np.r_[starts, len(df)])
    chosen = rng.choice(len(starts), size=min(n_sequences, len(starts)), replace=False)

    pieces, orig_pos, copy_pos = [], [], []
    offset = 0
    for i in chosen:
        start, length = starts[i], lengths[i]
        n_cuts = min(cuts_per_sequence, length)
        for cut in np.sort(rng.choice(length, size=n_cuts, replace=False)):
            piece = df.iloc[start : start + cut + 1].copy()
            piece["sequence_id"] = f"{seq[start]}{CUT_SUFFIX}{cut:04d}"
            pieces.append(piece)
            orig_pos.append(start + cut)
            offset += cut + 1
            copy_pos.append(offset - 1)
    copies = pd.concat(pieces, ignore_index=True)
    if "next_event_id" in copies.columns:
        copies = add_next_event(copies.drop(columns="next_event_id"))
    return copies, np.asarray(orig_pos), np.asarray(copy_pos)


def compare_outputs(full_out, trunc_out, orig_pos, copy_pos, atol: float) -> LeakCheckResult:
    a = np.asarray(full_out, dtype=float)[orig_pos]
    b = np.asarray(trunc_out, dtype=float)[copy_pos]
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.where(both_nan, 0.0, np.abs(a - b))
    diff = np.where(np.isnan(diff), np.inf, diff)  # NaN on one side only is a mismatch
    return LeakCheckResult(n_cuts=len(orig_pos), max_abs_diff=float(diff.max(initial=0.0)), atol=atol)


def check_no_lookahead(
    fn: Callable[[pd.DataFrame], np.ndarray],
    df: pd.DataFrame,
    n_sequences: int = 40,
    cuts_per_sequence: int = 3,
    atol: float = 1e-6,
    seed: int = 0,
    raise_on_fail: bool = True,
) -> LeakCheckResult:
    """Check a row-aligned function (features or predictions) for lookahead.

    fn(frame) must return an array with one row per row of `frame`. It is called
    once on the sampled full histories followed by their truncated copies.
    """
    copies, orig_pos, copy_pos = make_truncated_copies(df, n_sequences, cuts_per_sequence, seed)
    seq = df["sequence_id"].to_numpy()
    keep = np.isin(seq, np.unique(seq[orig_pos]))
    full = df[keep]
    orig_in_full = (np.cumsum(keep) - 1)[orig_pos]  # position of each cut row inside `full`

    out = np.asarray(fn(pd.concat([full, copies], ignore_index=True)))
    result = compare_outputs(out[: len(full)], out[len(full):], orig_in_full, copy_pos, atol)
    if raise_on_fail and not result.passed:
        raise LookaheadError(result.summary())
    return result
