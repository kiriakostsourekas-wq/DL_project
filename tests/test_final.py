"""Ensemble weighting, out-of-fold bookkeeping, and error-analysis tables."""

import unittest

import numpy as np

from tests._fixtures import train_subset
from eventflow import ensemble as ENS
from eventflow import error_analysis as EA
from eventflow.baselines import NGramModel
from eventflow.experiments import cross_validate
from eventflow.validation import eval_mask


def synthetic(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 14, n)
    good = np.full((n, 14), 0.02)
    good[np.arange(n), y] = 0.74          # informative model
    noise = rng.dirichlet(np.ones(14), n)  # useless model
    return y, good / good.sum(1, keepdims=True), noise


class TestEnsemble(unittest.TestCase):
    def test_weights_favour_the_informative_model(self):
        y, good, noise = synthetic()
        w = ENS.fit_weights([good, noise], y)
        self.assertAlmostEqual(w.sum(), 1.0)
        self.assertGreater(w[0], 0.9)

    def test_blend_never_worse_than_best_member_in_sample(self):
        y, good, noise = synthetic()
        w = ENS.fit_weights([good, noise], y)
        blended = ENS.mean_log_loss(ENS.blend([good, noise], w), y)
        self.assertLessEqual(blended, ENS.mean_log_loss(good, y) + 1e-6)

    def test_nested_cv_returns_one_score_per_fold(self):
        y, good, noise = synthetic()
        fold = np.arange(len(y)) % 5
        scores, weights = ENS.nested_cv([good, noise], y, fold)
        self.assertEqual(len(scores), 5)
        self.assertEqual(len(weights), 5)


class TestOOFAndErrorAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = train_subset()
        cv = cross_validate(lambda tr, va: NGramModel(1).fit(tr).predict_proba(va), cls.df, n_folds=3,
                            return_oof=True)
        cls.cv, cls.oof = cv, cv.oof

    def test_oof_covers_every_test_like_row_once(self):
        self.assertEqual(len(np.unique(self.oof["row"])), eval_mask(self.df).sum())
        self.assertTrue(np.array_equal(self.oof["y"], self.df["next_event_id"].to_numpy()[self.oof["row"]]))

    def test_oof_reproduces_fold_scores(self):
        for k, score in enumerate(self.cv.fold_scores):
            sel = self.oof["fold"] == k
            self.assertAlmostEqual(ENS.mean_log_loss(self.oof["proba"][sel].astype(float), self.oof["y"][sel]),
                                   score, places=4)

    def test_tables(self):
        pc = EA.per_class(self.oof)
        self.assertAlmostEqual(pc["share"].sum(), 1.0)
        self.assertAlmostEqual(pc["contribution to total loss"].sum(), 1.0)
        conf = EA.confusion(self.oof)
        present = conf.notna().all(axis=1)
        self.assertTrue(np.allclose(conf[present].sum(axis=1), 1.0))
        _, ece = EA.reliability(self.oof)
        self.assertGreaterEqual(ece, 0.0)
        ctx = EA.context_table(self.oof, self.df)
        self.assertEqual(len(ctx), len(self.oof["y"]))
        self.assertAlmostEqual(ctx["loss"].mean(), EA.row_loss(self.oof).mean())
        self.assertEqual(len(EA.hardest_cases(self.oof, self.df, n=3)), 3)


if __name__ == "__main__":
    unittest.main()
