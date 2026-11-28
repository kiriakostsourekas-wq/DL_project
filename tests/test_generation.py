"""Generator mechanics and sequence diagnostics on hand-checkable inputs."""

import unittest
from collections import Counter

import numpy as np

from tests._fixtures import train_subset
from eventflow import sequence_metrics as M
from eventflow.generation import EventGapGenerator, GapBinner, MarkovGenerator


class TestMetrics(unittest.TestCase):
    def test_jsd_bounds(self):
        self.assertAlmostEqual(M.js_divergence([1, 2, 3], [2, 4, 6]), 0.0)
        self.assertAlmostEqual(M.js_divergence([1, 0], [0, 1]), 1.0)

    def test_ngrams_and_diversity(self):
        ev = np.array([[[0, 1, 0, 1]]])
        self.assertEqual(M.ngram_counts(ev, 2), Counter({0 * 14 + 1: 2, 1 * 14 + 0: 1}))
        self.assertAlmostEqual(M.distinct_n(ev, 2), 2 / 3)
        same = np.array([[[1, 2, 3], [1, 2, 3], [3, 2, 1]]])
        self.assertAlmostEqual(M.duplicate_rate(same), 2 / 3)

    def test_self_recurrence(self):
        ev = np.array([[[5, 5, 5, 5]]])
        self.assertTrue(np.allclose(M.self_recurrence(ev, lags=[1, 2]), 1.0))

    def test_burst_lengths(self):
        gaps = np.array([[[0.1, 0.1, 1.0, 0.2, 1.0, 0.1]]])
        self.assertEqual(sorted(M.burst_lengths(gaps).tolist()), [1, 1, 2])

    def test_novelty(self):
        seen = M.training_ngrams([np.arange(10) % 14], 3)
        ev = np.array([[[0, 1, 2, 9]]])  # 0-1-2 seen, 1-2-9 novel
        self.assertAlmostEqual(M.novel_ngram_rate(ev, seen, 3), 0.5)


class TestGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = train_subset()
        ids = df["sequence_id"].unique()
        cls.fit_df = df[df["sequence_id"].isin(ids[:80])]
        cls.held = df[df["sequence_id"].isin(ids[80:90])]

    def test_gap_binner_round_trip(self):
        rng = np.random.default_rng(0)
        gaps = np.exp(rng.normal(0, 0.8, 5000)).clip(0.05, 7.5)
        b = GapBinner(10).fit(gaps)
        bins = b.to_bin(gaps)
        back = b.sample(bins, rng)
        self.assertTrue(np.all(b.to_bin(back) == bins))
        self.assertTrue(np.all((back >= 0.05 - 1e-9) & (back <= 7.5 + 1e-9)))

    def test_rollout_shapes_and_reproducibility(self):
        gen = EventGapGenerator(d_model=16, max_epochs=1, device="cpu").fit(self.fit_df)
        prefixes = self.held[self.held["event_index"] < 95]
        a = gen.rollout(prefixes, n_samples=3, horizon=7, seed=5)
        b = gen.rollout(prefixes, n_samples=3, horizon=7, seed=5)
        self.assertEqual(a["events"].shape, (10, 3, 7))
        self.assertTrue(np.array_equal(a["events"], b["events"]))
        self.assertTrue(((a["events"] >= 0) & (a["events"] < 14)).all())

    def test_markov_generators(self):
        prefixes = self.held[self.held["event_index"] < 95]
        for order in (0, 1):
            r = MarkovGenerator(order).fit(self.fit_df).rollout(prefixes, n_samples=4, horizon=6, seed=1)
            self.assertEqual(r["events"].shape, (10, 4, 6))
            self.assertTrue((r["gaps"] > 0).all())


if __name__ == "__main__":
    unittest.main()
