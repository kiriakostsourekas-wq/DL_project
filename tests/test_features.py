"""Engineered features are causal and compute what their names say."""

import unittest

import numpy as np

from tests._fixtures import train_subset
from eventflow.features import ALL_GROUPS, FeatureBuilder
from eventflow.leakage import check_no_lookahead


class TestFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = train_subset()
        cls.fb = FeatureBuilder(groups=ALL_GROUPS).fit(cls.df)
        cls.X = cls.fb.transform(cls.df)

    def test_every_group_is_causal(self):
        for group in ALL_GROUPS:
            with self.subTest(group):
                fb = FeatureBuilder(groups=[group]).fit(self.df)
                result = check_no_lookahead(lambda d: fb.transform(d).to_numpy(), self.df, n_sequences=60)
                self.assertTrue(result.passed, result.summary())

    def test_cleaning_variants_are_causal(self):
        for kwargs in [{"spikes": "keep"}, {"impute": "median"}]:
            with self.subTest(**kwargs):
                fb = FeatureBuilder(groups=["measurements", "trends"], **kwargs).fit(self.df)
                result = check_no_lookahead(lambda d: fb.transform(d).to_numpy(), self.df)
                self.assertTrue(result.passed, result.summary())

    def test_no_missing_values_except_early_lags(self):
        nan_cols = set(self.X.columns[self.X.isna().any()])
        allowed = {f"lag{k}_event" for k in range(1, 9)}
        self.assertTrue(nan_cols <= allowed, nan_cols)

    def test_values_match_direct_computation(self):
        seq = self.df[self.df["sequence_id"] == self.df["sequence_id"].iloc[0]].reset_index(drop=True)
        X = self.fb.transform(seq)
        i = 100
        ev, ts = seq["event_id"], seq["timestamp"]
        self.assertEqual(X["count20_recovery"].iloc[i], (ev.iloc[i - 19 : i + 1] == 9).sum())
        self.assertEqual(X["lag2_event"].iloc[i], ev.iloc[i - 2])
        self.assertEqual(X["events_last_5t"].iloc[i], ((ts > ts[i] - 5) & (ts <= ts[i])).sum())
        last_fault = seq.index[(ev == 3) & (seq.index <= i)]
        expected = i - last_fault.max() if len(last_fault) else 250
        self.assertAlmostEqual(np.expm1(X["log_events_since_cooling_fault"].iloc[i]), expected, places=3)
        self.assertAlmostEqual(
            X["vibration_avg_mean5"].iloc[i], X["vibration_avg"].iloc[i - 4 : i + 1].mean(), places=5
        )

    def test_spikes_are_removed(self):
        fb = FeatureBuilder(groups=["measurements"]).fit(self.df)
        X = fb.transform(self.df)
        limit = fb.median_ + fb.spike_mads * fb.mad_
        for c in ["pressure_reading", "control_signal"]:
            self.assertLessEqual(X[c].max(), limit[c] + 1e-5)


if __name__ == "__main__":
    unittest.main()
