"""The lookahead guard must pass causal code and catch every kind of leak."""

import unittest

import numpy as np

from tests._fixtures import train_subset
from eventflow.baselines import NGramModel
from eventflow.experiments import cross_validate
from eventflow.leakage import LookaheadError, check_no_lookahead


def by_seq(df):
    return df.groupby("sequence_id", sort=False)


CAUSAL = {
    "current row value": lambda d: d["vibration_reading"].to_numpy(),
    "running mean of past rows": lambda d: by_seq(d)["vibration_reading"]
    .transform(lambda s: s.expanding().mean().shift(1)).to_numpy(),
    "trailing rolling mean": lambda d: by_seq(d)["vibration_reading"]
    .transform(lambda s: s.rolling(5, min_periods=1).mean()).to_numpy(),
    "previous event": lambda d: by_seq(d)["event_id"].shift(1).to_numpy(dtype=float),
    "gap since previous event": lambda d: by_seq(d)["timestamp"].diff().to_numpy(),
}

LEAKY = {
    "whole-sequence mean": lambda d: by_seq(d)["vibration_reading"].transform("mean").to_numpy(),
    "centred rolling mean": lambda d: by_seq(d)["vibration_reading"]
    .transform(lambda s: s.rolling(5, center=True, min_periods=1).mean()).to_numpy(),
    "next row's value": lambda d: by_seq(d)["vibration_reading"].shift(-1).to_numpy(),
    "gap to next event": lambda d: (-by_seq(d)["timestamp"].diff(-1)).to_numpy(),
    "the row's own target": lambda d: d["next_event_id"].to_numpy(dtype=float),
    "sequence length": lambda d: by_seq(d)["event_index"].transform("size").to_numpy(dtype=float),
    "events remaining": lambda d: (by_seq(d)["event_index"].transform("size") - d["event_index"]).to_numpy(dtype=float),
}


class TestLookaheadGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = train_subset()

    def test_causal_functions_pass(self):
        for name, fn in CAUSAL.items():
            with self.subTest(name):
                result = check_no_lookahead(fn, self.df)
                self.assertTrue(result.passed, result.summary())

    def test_leaky_functions_are_caught(self):
        for name, fn in LEAKY.items():
            with self.subTest(name):
                with self.assertRaises(LookaheadError):
                    check_no_lookahead(fn, self.df)

    def test_ngram_model_is_causal(self):
        model = NGramModel(order=3).fit(self.df.iloc[: len(self.df) // 2])
        result = check_no_lookahead(model.predict_proba, self.df)
        self.assertTrue(result.passed, result.summary())

    def test_cross_validate_runs_the_check(self):
        def causal(tr, va):
            return NGramModel(order=2).fit(tr).predict_proba(va)

        cv = cross_validate(causal, self.df, n_folds=3)
        self.assertTrue(cv.leak_check.startswith("passed"), cv.leak_check)

    def test_cross_validate_blocks_a_leaky_model(self):
        def cheating(tr, va):
            # "Predicts" by reading the answer: one-hot of the row's own target.
            proba = np.full((len(va), 14), 1e-3)
            y = va["next_event_id"].to_numpy()
            proba[np.arange(len(va)), np.where(y >= 0, y, 0)] = 1.0
            return proba / proba.sum(axis=1, keepdims=True)

        with self.assertRaises(LookaheadError):
            cross_validate(cheating, self.df, n_folds=3)


if __name__ == "__main__":
    unittest.main()
