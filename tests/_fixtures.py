"""Shared test data: a small, fixed slice of the training histories."""

import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eventflow import data as D  # noqa: E402


@lru_cache(maxsize=1)
def train_subset(n_sequences: int = 300):
    train = D.add_next_event(D.load_train())
    ids = train["sequence_id"].unique()[:n_sequences]
    return train[train["sequence_id"].isin(ids)].reset_index(drop=True)
