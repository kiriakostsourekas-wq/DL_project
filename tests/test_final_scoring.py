"""The test-scoring step of scripts/final_evaluation.py, run on synthetic labels.

It has to work the first time: the real test labels are read once."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import tests._fixtures  # noqa: F401  (puts src/ on the path)
from eventflow import data as D

_spec = importlib.util.spec_from_file_location(
    "final_evaluation", Path(__file__).resolve().parents[1] / "scripts" / "final_evaluation.py")
FE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FE)


class TestScoring(unittest.TestCase):
    def test_score_and_markdown(self):
        rng = np.random.default_rng(0)
        n = 300
        labels = rng.integers(0, D.N_CLASSES, n)
        sharp = np.full((n, D.N_CLASSES), 0.03)
        sharp[np.arange(n), labels] = 0.6
        sharp /= sharp.sum(1, keepdims=True)
        flat = np.full((n, D.N_CLASSES), 1 / D.N_CLASSES)
        preds = {name: pd.DataFrame(P, columns=D.EVENT_TYPES).assign(sequence_id=np.arange(n))
                 for name, P in [("good", sharp), ("prior", flat), ("ensemble", sharp)]}
        table = pd.DataFrame([
            {"name": "good", "exp_id": "G", "model": "m", "role": "selected", "val_logloss": 1.0, "val_sd": 0.01},
            {"name": "prior", "exp_id": "B", "model": "m", "role": "baseline", "val_logloss": 2.0, "val_sd": 0.01},
            {"name": "ensemble", "exp_id": "X01", "model": "w", "role": "selected", "val_logloss": 1.0,
             "val_sd": 0.01, "weights": {"good": 1.0}},
        ]).set_index("name")
        out = FE.score(table, preds, labels)
        self.assertIn(out.attrs["best"], {"good", "ensemble"})
        self.assertAlmostEqual(out.loc["prior", "test_logloss"], np.log(D.N_CLASSES), places=6)
        self.assertAlmostEqual(out.loc["uniform", "test_logloss"], np.log(D.N_CLASSES), places=6)
        self.assertTrue((out["test_ci_low"] <= out["test_logloss"]).all())
        self.assertTrue((out["test_logloss"] <= out["test_ci_high"]).all())
        self.assertAlmostEqual(out.loc[out.attrs["best"], "test_diff_vs_best"], 0.0)
        with tempfile.TemporaryDirectory() as d:
            out.to_csv(Path(d) / "final_results.csv", float_format="%.4f")
            FE.write_markdown(out, True, Path(d))
            md = (Path(d) / "final_results.md").read_text()
        self.assertIn("| uniform |", md)
        self.assertEqual(md.count("\n| "), 1 + 4)  # header + 4 rows


if __name__ == "__main__":
    unittest.main()
