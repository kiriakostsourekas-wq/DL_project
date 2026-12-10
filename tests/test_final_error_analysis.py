"""Data-independent checks for alignment and paired final-model analysis."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eventflow.data import EVENT_TYPES
from eventflow.final_error_analysis import (
    group_table, load_records, load_test_inputs, overall_table, paired_bootstrap, run, top_label_reliability,
)


class TestFinalErrorAnalysis(unittest.TestCase):
    def test_test_input_loader_needs_only_two_csvs_and_does_not_write_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pd.DataFrame({"sequence_id": ["B", "A", "B", "A"], "event_index": [1, 0, 0, 1],
                          "event_type": [EVENT_TYPES[1], EVENT_TYPES[0], EVENT_TYPES[2], EVENT_TYPES[3]],
                          "device_family": ["F0"]*4}).to_csv(folder/"eventflow_test.csv", index=False)
            pd.DataFrame({"sequence_id": ["B", "A"], "next_event": EVENT_TYPES[:2]}).to_csv(
                folder/"eventflow_test_labels.csv", index=False)
            histories, labels = load_test_inputs(folder)
            self.assertEqual(histories.sequence_id.tolist(), ["A", "A", "B", "B"])
            self.assertEqual(histories.event_index.tolist(), [0, 1, 0, 1])
            self.assertEqual(histories.event_id.tolist(), [0, 3, 2, 1])
            self.assertEqual(len(labels), 2)
            self.assertEqual({p.name for p in folder.iterdir()}, {"eventflow_test.csv", "eventflow_test_labels.csv"})

    def test_test_input_loader_rejects_gaps_in_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pd.DataFrame({"sequence_id": ["A", "A"], "event_index": [0, 2], "event_type": EVENT_TYPES[:2],
                          "device_family": ["F0", "F0"]}).to_csv(folder/"eventflow_test.csv", index=False)
            pd.DataFrame({"sequence_id": ["A"], "next_event": [EVENT_TYPES[0]]}).to_csv(
                folder/"eventflow_test_labels.csv", index=False)
            with self.assertRaisesRegex(ValueError, "contiguous event indices"):
                load_test_inputs(folder)

    def test_missing_test_labels_message_does_not_require_training_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"eventflow_test.csv").write_text("unused")
            with self.assertRaises(FileNotFoundError) as caught:
                load_test_inputs(folder)
            self.assertIn("eventflow_test_labels.csv", str(caught.exception))
            self.assertNotIn("eventflow_train.csv", str(caught.exception))

    def inputs(self, root):
        (root / "predictions").mkdir()
        (root / "final_selection.json").write_text(json.dumps({"models": {"gru": "G08"}, "ensemble": ["gru"]}))
        histories = pd.DataFrame({"sequence_id": ["A", "A", "B", "B", "C", "C"]})
        labels = pd.DataFrame({"sequence_id": ["C", "A", "B"], "next_event": [EVENT_TYPES[2], EVENT_TYPES[0], EVENT_TYPES[1]]})
        p = np.full((3, 14), .02)
        p[np.arange(3), np.arange(3)] = .74
        frame = pd.DataFrame(p, columns=EVENT_TYPES)
        frame.insert(0, "sequence_id", ["A", "B", "C"])
        for name in ["ensemble", "gru"]:
            frame.iloc[[2, 0, 1]].to_csv(root / "predictions" / f"test_{name}.csv", index=False)
        return histories, labels, p

    def test_predictions_and_labels_align_by_id_not_csv_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            histories, labels, p = self.inputs(Path(tmp))
            record = load_records(histories, labels, Path(tmp))["ensemble"]
            np.testing.assert_array_equal(record["row"], [1, 3, 5])
            np.testing.assert_array_equal(record["y"], [0, 1, 2])
            np.testing.assert_allclose(record["proba"], p)

    def test_duplicate_or_missing_systems_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            histories, labels, _ = self.inputs(root)
            with self.assertRaisesRegex(ValueError, "exactly one label"):
                load_records(histories, labels.iloc[:2], root)
            path = root / "predictions" / "test_gru.csv"
            p = pd.read_csv(path)
            p.loc[1, "sequence_id"] = p.loc[0, "sequence_id"]
            p.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "exactly once"):
                load_records(histories, labels, root)

    def test_invalid_probabilities_and_class_order_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            histories, labels, _ = self.inputs(root)
            path = root / "predictions" / "test_ensemble.csv"
            frame = pd.read_csv(path)
            bad = frame.copy()
            bad.iloc[0, 1] = -0.1
            bad.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "invalid probabilities"):
                load_records(histories, labels, root)
            frame[["sequence_id", *reversed(EVENT_TYPES)]].to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "class order"):
                load_records(histories, labels, root)

    def test_bootstrap_preserves_pairing_and_is_repeatable(self):
        a = np.array([.1, 1, 4, 7])
        losses = np.column_stack([a, a+.25])
        boot = paired_bootstrap(losses, 300, seed=7)
        np.testing.assert_allclose(boot[:, 1]-boot[:, 0], .25)
        np.testing.assert_array_equal(boot, paired_bootstrap(losses, 300, seed=7))
        self.assertGreater(np.std(boot[:, 0]), 0)

    def test_gain_sign_and_singleton_group(self):
        losses = pd.DataFrame({"ensemble": [1., 2., 3.], "gru": [1.5, 2.5, 2.]})
        table = group_table(["improved", "improved", "worse"], losses, n_boot=50)
        self.assertAlmostEqual(table.loc["improved", "gain_vs_gru"], .5)
        self.assertAlmostEqual(table.loc["worse", "gain_vs_gru"], -1)
        self.assertTrue(np.isnan(table.loc["worse", "gain_ci_low"]))
        self.assertEqual(table.loc["improved", "n"], 2)

    def test_accuracy_corrections_and_regressions(self):
        y = np.zeros(4, dtype=int)
        def record(top):
            p = np.full((4, 14), .02)
            p[np.arange(4), top] = .74
            return {"row": np.arange(4), "y": y, "proba": p}
        records = {"ensemble": record([0, 0, 1, 1]), "gru": record([0, 1, 0, 1])}
        table, _, _ = overall_table(records, n_boot=50)
        self.assertEqual(table.loc["gru", "top1_errors_corrected"], 1)
        self.assertEqual(table.loc["gru", "top1_errors_introduced"], 1)
        self.assertAlmostEqual(table.loc["ensemble", "accuracy"], .5)
        self.assertEqual(table.loc["ensemble", "gain_from_ensemble"], 0)

    def test_reliability_intervals_cover_empirical_accuracy(self):
        p = np.full((4, 14), .02)
        p[:, 0] = .74
        table, ece = top_label_reliability({"y": np.array([0, 0, 1, 1]), "proba": p})
        self.assertEqual(table["n"].sum(), 4)
        self.assertAlmostEqual(ece, .24)
        self.assertTrue((table["accuracy_ci_low"] <= table["accuracy"]).all())
        self.assertTrue((table["accuracy_ci_high"] >= table["accuracy"]).all())

    def test_cannot_overwrite_original_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for out in [root, root/"predictions", root/"predictions"/"nested"]:
                with self.assertRaisesRegex(ValueError, "must not replace"):
                    run(pd.DataFrame(), pd.DataFrame(), root, out, [])

    def test_score_mismatch_stops_before_writing_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            histories, labels, _ = self.inputs(root)
            pd.DataFrame({"name": ["ensemble", "gru"], "test_logloss": [.1, .1]}).to_csv(
                root/"final_results.csv", index=False)
            before = (root/"predictions"/"test_ensemble.csv").read_bytes()
            with self.assertRaisesRegex(ValueError, "do not reproduce"):
                run(histories, labels, root, root/"analysis", [], n_boot=50)
            self.assertFalse((root/"analysis").exists())
            self.assertEqual(before, (root/"predictions"/"test_ensemble.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
