"""Round-2 feature groups: off by default, causal, and computing what their names say."""

import unittest

import numpy as np

from tests._fixtures import train_subset
from eventflow import data as D
from eventflow.features import DEFAULT_GROUPS, ROUND2_GROUPS, FeatureBuilder
from eventflow.leakage import check_no_lookahead


class TestRound2Features(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = train_subset()
        cls.fb = FeatureBuilder(groups=ROUND2_GROUPS).fit(cls.df)
        cls.X = cls.fb.transform(cls.df)

    def test_off_by_default(self):
        self.assertFalse(set(ROUND2_GROUPS) & set(DEFAULT_GROUPS))

    def test_round2_groups_are_causal(self):
        for group in ROUND2_GROUPS:
            with self.subTest(group):
                fb = FeatureBuilder(groups=[group]).fit(self.df)
                result = check_no_lookahead(lambda d: fb.transform(d).to_numpy(), self.df, n_sequences=60)
                self.assertTrue(result.passed, result.summary())

    def test_no_nan_except_long_lags(self):
        nan_cols = set(self.X.columns[self.X.isna().any()])
        self.assertTrue(nan_cols <= {f"lag{k}_event" for k in range(4, 9)}, nan_cols)

    def test_values_match_direct_computation(self):
        seq = self.df[self.df["sequence_id"] == self.df["sequence_id"].iloc[0]].reset_index(drop=True)
        X = self.fb.transform(seq)
        ev, sev = seq["event_id"].to_numpy(), seq["severity"].to_numpy()
        i = 100
        run = 1
        while i - run >= 0 and ev[i - run] == ev[i]:
            run += 1
        self.assertAlmostEqual(np.expm1(X["run_len_event"].iloc[i]), run, places=3)
        self.assertEqual(X["lag6_event"].iloc[i], ev[i - 6])
        self.assertEqual(X["sev_lag2"].iloc[i], sev[i - 2])
        self.assertEqual(X["distinct_last10"].iloc[i], len(set(ev[i - 9 : i + 1])))
        self.assertAlmostEqual(X["sev_mean5"].iloc[i], sev[i - 4 : i + 1].mean(), places=5)
        self.assertAlmostEqual(X["early_frac_recovery"].iloc[i], (ev[:60] == 9).mean(), places=5)
        self.assertAlmostEqual(X["prefix_frac_recovery"].iloc[i], (ev[: i + 1] == 9).mean(), places=5)
        t = np.arange(i - 19, i + 1, dtype=float)
        fbm = FeatureBuilder(groups=["measurements"]).fit(self.df)
        load = fbm.transform(seq)["load_reading"].to_numpy()[i - 19 : i + 1].astype(float)
        self.assertAlmostEqual(X["load_reading_slope20"].iloc[i], np.polyfit(t, load, 1)[0], places=3)

    def test_ngram_tables_are_distributions(self):
        for order, table in self.fb.ngram_tables_.items():
            self.assertTrue(np.allclose(table.sum(axis=1), 1.0), order)
            self.assertEqual(table.shape, (D.N_CLASSES ** order, D.N_CLASSES))
        ng = self.X[[c for c in self.X.columns if c.startswith("ng3_p_")]].to_numpy()
        self.assertTrue(np.allclose(np.exp(ng).sum(axis=1), 1.0, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
