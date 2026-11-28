"""The validation split keeps systems apart and scores only test-like positions."""

import unittest

import numpy as np

from tests._fixtures import train_subset
from eventflow import validation as V


class TestValidationSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = train_subset()

    def test_folds_partition_whole_sequences(self):
        folds = V.assign_folds(self.df["sequence_id"], n_folds=5)
        self.assertEqual(len(folds), self.df["sequence_id"].nunique())
        self.assertEqual(set(folds.unique()), set(range(5)))
        sizes = folds.value_counts()
        self.assertLessEqual(sizes.max() - sizes.min(), 1)
        # every row of a sequence lands in the same fold
        per_seq = self.df["sequence_id"].map(folds).groupby(self.df["sequence_id"]).nunique()
        self.assertTrue((per_seq == 1).all())

    def test_folds_are_reproducible(self):
        a = V.assign_folds(self.df["sequence_id"])
        b = V.assign_folds(self.df["sequence_id"].sample(frac=1, random_state=1))
        self.assertTrue(a.equals(b))

    def test_eval_mask_matches_test_prefix_lengths(self):
        m = V.eval_mask(self.df)
        prefix_len = self.df["event_index"].to_numpy()[m] + 1
        self.assertGreaterEqual(prefix_len.min(), V.MIN_PREFIX)
        self.assertLessEqual(prefix_len.max(), V.MAX_PREFIX)
        self.assertTrue((self.df["next_event_id"].to_numpy()[m] >= 0).all())

    def test_one_cut_per_sequence(self):
        one = V.one_cut_per_sequence(self.df)
        self.assertTrue(np.all(one <= V.eval_mask(self.df)))
        self.assertEqual(one.sum(), self.df["sequence_id"].nunique())


if __name__ == "__main__":
    unittest.main()
