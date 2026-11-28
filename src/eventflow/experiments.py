"""Cross-validation runner and the experiment log behind every reported number.

Every experiment script calls `log_experiment`, which upserts one row (keyed by
`exp_id`) into results/experiment_log.csv, so re-running a script refreshes its
rows instead of duplicating them.
"""

from __future__ import annotations

import fcntl
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd

from .data import REPO_ROOT
from .leakage import LookaheadError, compare_outputs, make_truncated_copies
from .validation import assign_folds, eval_mask

LOG_PATH = REPO_ROOT / "results" / "experiment_log.csv"
COLUMNS = [
    "exp_id", "family", "model", "features", "params", "protocol",
    "val_logloss", "val_logloss_sd", "fold_scores", "leak_check", "notes", "git_commit", "timestamp",
]
PROTOCOL = "5-fold whole-sequence CV; scored on prefix length 90-220"


def log_loss_rows(proba: np.ndarray, y: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    """Per-row negative log probability of the true class."""
    p = np.clip(proba[np.arange(len(y)), y], eps, 1.0)
    return -np.log(p)


@dataclass
class CVResult:
    fold_scores: list[float]
    leak_check: str
    oof: dict | None = None  # out-of-fold predictions at test-like rows (see cross_validate)

    @property
    def mean(self) -> float:
        return float(np.mean(self.fold_scores))


def cross_validate(
    fit_predict: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
    train: pd.DataFrame,
    n_folds: int = 5,
    folds: pd.Series | None = None,
    leak_check: bool = True,
    leak_atol: float = 1e-5,
    return_oof: bool = False,
) -> CVResult:
    """Run whole-sequence CV and return the validation log loss of each fold.

    fit_predict(train_part, val_part) must fit on train_part and return
    probabilities for EVERY row of val_part (complete held-out sequences);
    only test-like rows are scored.

    With leak_check, fold 0's validation set is extended with truncated copies
    of some of its histories (see leakage.py). The model is fitted once as usual,
    and its prediction at each cut must equal its prediction on the full
    history, otherwise LookaheadError is raised and nothing gets logged.

    With return_oof, the result also holds out-of-fold predictions for every
    test-like row: {"row": positions in `train`, "fold", "y", "proba"}.
    """
    folds = assign_folds(train["sequence_id"], n_folds) if folds is None else folds
    fold_of_row = train["sequence_id"].map(folds).to_numpy()
    y = train["next_event_id"].to_numpy()
    scores, leak_summary = [], "skipped"
    oof_rows, oof_proba = [], []
    for k in range(n_folds):
        tr_part, va_part = train[fold_of_row != k], train[fold_of_row == k]
        if leak_check and k == 0:
            copies, orig_pos, copy_pos = make_truncated_copies(va_part)
            proba_all = fit_predict(tr_part, pd.concat([va_part, copies], ignore_index=True))
            proba = proba_all[: len(va_part)]
            result = compare_outputs(proba, proba_all[len(va_part):], orig_pos, copy_pos, leak_atol)
            if not result.passed:
                raise LookaheadError(result.summary())
            leak_summary = result.summary()
        else:
            proba = fit_predict(tr_part, va_part)
        m = eval_mask(va_part)
        scores.append(float(log_loss_rows(proba[m], y[fold_of_row == k][m]).mean()))
        if return_oof:
            oof_rows.append(np.flatnonzero(fold_of_row == k)[m])
            oof_proba.append(proba[m].astype(np.float32))
    oof = None
    if return_oof:
        rows = np.concatenate(oof_rows)
        oof = {"row": rows, "fold": fold_of_row[rows], "y": y[rows], "proba": np.concatenate(oof_proba)}
    return CVResult(fold_scores=scores, leak_check=leak_summary, oof=oof)


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "notebooks"],
                               cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def log_experiment(
    exp_id: str,
    family: str,
    model: str,
    features: str,
    params: dict,
    cv: CVResult,
    notes: str = "",
    protocol: str = PROTOCOL,
) -> pd.Series:
    fold_scores = cv.fold_scores
    row = {
        "exp_id": exp_id,
        "family": family,
        "model": model,
        "features": features,
        "params": json.dumps(params, sort_keys=True),
        "protocol": protocol,
        "val_logloss": round(float(np.mean(fold_scores)), 4),
        "val_logloss_sd": round(float(np.std(fold_scores)), 4),
        "fold_scores": json.dumps([round(s, 4) for s in fold_scores]),
        "leak_check": cv.leak_check,
        "notes": notes,
        "git_commit": git_commit(),
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Several experiment scripts may run at once: serialise read-modify-write.
    with open(LOG_PATH.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        log = pd.read_csv(LOG_PATH, dtype=str) if LOG_PATH.exists() else pd.DataFrame(columns=COLUMNS)
        log = log[log["exp_id"] != exp_id]
        log = pd.concat([log, pd.DataFrame([row]).astype(str)], ignore_index=True)
        log.reindex(columns=COLUMNS).to_csv(LOG_PATH, index=False)
    return pd.Series(row)
