"""Sequence models: encoding is lossless, the networks are causal, and the guard
catches a Transformer whose causal mask has been removed."""

import unittest

import numpy as np
import torch

from tests._fixtures import train_subset
from eventflow.leakage import check_no_lookahead
from eventflow.seqmodels import SequenceModel
from eventflow.seqmodels.encoding import IGNORE, SequenceEncoder
from eventflow.seqmodels.networks import CausalTransformer


def tiny(arch, **kw):
    net = {"d_model": 32, "n_layers": 1} if arch == "gru" else {"d_model": 32, "n_layers": 2, "n_heads": 2, "d_ff": 64}
    return SequenceModel(arch, net_kwargs={**net, **kw}, max_epochs=1, batch_size=32, device="cpu")


class TestEncoding(unittest.TestCase):
    def test_grid_round_trip(self):
        df = train_subset()
        df = df[df["sequence_id"].isin(df["sequence_id"].unique()[:25])]  # whole histories only
        enc = SequenceEncoder().fit(df).transform(df)
        valid = enc.rows >= 0
        self.assertEqual(valid.sum(), len(df))
        np.testing.assert_array_equal(enc.event[valid], df["event_id"].to_numpy()[enc.rows[valid]])
        # the last event of every history has no target
        last = enc.lengths - 1
        self.assertTrue((enc.target[np.arange(len(enc)), last] == IGNORE).all())
        self.assertTrue((enc.target[~valid] == IGNORE).all())


class TestCausality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = train_subset()
        ids = df["sequence_id"].unique()
        cls.fit_df = df[df["sequence_id"].isin(ids[:60])]
        cls.check_df = df[df["sequence_id"].isin(ids[60:120])]

    def test_gru_is_causal(self):
        model = tiny("gru").fit(self.fit_df)
        result = check_no_lookahead(model.predict_proba, self.check_df, atol=1e-5)
        self.assertTrue(result.passed, result.summary())

    def test_transformer_is_causal(self):
        model = tiny("transformer").fit(self.fit_df)
        result = check_no_lookahead(model.predict_proba, self.check_df, atol=1e-5)
        self.assertTrue(result.passed, result.summary())

    def test_limited_context_transformer_is_causal(self):
        model = tiny("transformer", context=10).fit(self.fit_df)
        result = check_no_lookahead(model.predict_proba, self.check_df, atol=1e-5)
        self.assertTrue(result.passed, result.summary())

    def test_guard_catches_transformer_without_causal_mask(self):
        model = tiny("transformer").fit(self.fit_df)
        # Sabotage: let every position attend to the whole sequence, future included.
        model.net_.attention_mask = lambda length, device: torch.zeros(length, length, device=device)
        result = check_no_lookahead(model.predict_proba, self.check_df, atol=1e-5, raise_on_fail=False)
        self.assertFalse(result.passed, result.summary())


if __name__ == "__main__":
    unittest.main()
