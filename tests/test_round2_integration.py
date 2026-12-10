"""Integration contracts: causal networks, frozen recipe and prediction provenance."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tests._fixtures import train_subset
from eventflow import round2_io as io
from eventflow import data as D
from eventflow.seqmodels.networks import (LateFusionGRU, LateFusionTCN, LateFusionTransformer,
                                         HierLateFusionGRU)


class TestRound2Networks(unittest.TestCase):
    def test_future_perturbations_do_not_change_past_outputs(self):
        torch.manual_seed(11)
        event = torch.randint(0, 14, (2, 40))
        severity = torch.randint(0, 4, (2, 40))
        cont = torch.randn(2, 40, 8)
        models = [LateFusionGRU(8, 3, d_model=16, n_layers=1),
                  LateFusionGRU(8, 3, d_model=16, n_layers=1, cell="lstm"),
                  LateFusionGRU(8, 3, d_model=16, n_layers=1, aux=2),
                  LateFusionTCN(8, 3, d_model=16, dilations=(1, 2, 4)),
                  LateFusionTransformer(8, 3, d_model=16, n_layers=2, n_heads=2, d_ff=32),
                  HierLateFusionGRU(8, 3, d_model=16, n_layers=1, block=8)]
        for model in models:
            with self.subTest(model=type(model).__name__), torch.no_grad():
                model.eval()
                baseline = model(event, severity, cont)
                changed_event, changed_severity, changed_cont = event.clone(), severity.clone(), cont.clone()
                changed_event[:, 21:] = (changed_event[:, 21:] + 5) % 14
                changed_severity[:, 21:] = (changed_severity[:, 21:] + 1) % 4
                changed_cont[:, 21:] += 100
                changed = model(changed_event, changed_severity, changed_cont)
                torch.testing.assert_close(baseline[:, :21], changed[:, :21], atol=1e-6, rtol=0)
                self.assertTrue(torch.isfinite(baseline).all())


class TestPredictionArchives(unittest.TestCase):
    def record(self):
        return {"row": np.arange(10), "fold": np.arange(10) % 5,
                "y": np.arange(10) % 14, "proba": np.full((10, 14), 1/14),
                "test_seq": np.array(["A", "B"], dtype=object), "test_proba": np.full((2, 14), 1/14)}

    def test_load_and_reject_misaligned_labels_or_folds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.npz"
            original = self.record()
            np.savez(path, **original)
            loaded = io.load_predictions(path)
            io.check_alignment(original, loaded)
            for key in ("row", "fold", "y", "test_seq"):
                bad = {**loaded, key: loaded[key][::-1]}
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    io.check_alignment(original, bad)

    def test_bad_probabilities_and_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.npz"
            for key, value in [("proba", np.zeros((10, 14))), ("test_seq", np.array(["A", "A"])),
                               ("fold", np.zeros(10, dtype=int))]:
                np.savez(path, **{**self.record(), key: value})
                with self.subTest(key=key), self.assertRaises(ValueError):
                    io.load_predictions(path)

    def test_cache_rejects_smoke_config_and_changed_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (io.TRAIN_FILE, io.TEST_FILE):
                (root / name).write_text("original data")
            with patch.object(io, "data_dir", return_value=root):
                io.prepare_run(root / "runs", "F01", {"max_epochs": 2})
                io.prepare_run(root / "runs", "F01", {"max_epochs": 2})
                with self.assertRaisesRegex(ValueError, "different settings"):
                    io.prepare_run(root / "runs", "F01", {"max_epochs": 50})
                (root / io.TRAIN_FILE).write_text("different data")
                with self.assertRaisesRegex(ValueError, "different settings"):
                    io.prepare_run(root / "runs", "F01", {"max_epochs": 2})

    def test_training_rejects_unidentified_legacy_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (io.TRAIN_FILE, io.TEST_FILE):
                (root / name).write_text("data")
            (root / "oof").mkdir()
            (root / "oof" / "F01.npz").touch()
            with patch.object(io, "data_dir", return_value=root), self.assertRaisesRegex(ValueError, "legacy cache"):
                io.prepare_run(root, "F01", {})


class TestFrozenAnalysis(unittest.TestCase):
    def test_train_loader_does_not_require_test_files(self):
        example = train_subset(1)
        with tempfile.TemporaryDirectory() as tmp:
            example.to_csv(Path(tmp) / D.TRAIN_FILE, index=False)
            with patch.dict(os.environ, {"EVENTFLOW_DATA_DIR": tmp}):
                loaded = D.load_train()
            self.assertEqual(len(loaded), len(example))
            self.assertFalse((Path(tmp) / D.TEST_FILE).exists())
            self.assertFalse((Path(tmp) / D.TEST_LABELS_FILE).exists())

    def test_label_loader_does_not_require_training_or_test_histories(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / D.TEST_LABELS_FILE).write_text("sequence_id,next_event\nA,RECOVERY\n")
            with patch.dict(os.environ, {"EVENTFLOW_DATA_DIR": tmp}):
                loaded = D.load_test_labels()
            self.assertEqual(loaded.next_event_id.tolist(), [D.EVENT_TO_ID["RECOVERY"]])

    def test_analysis_covers_real_training_positions_and_detects_label_mismatch(self):
        from eventflow.experiments import cross_validate
        from eventflow.baselines import NGramModel
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("analyse_s2", root / "scripts/analyse_s2.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        train = train_subset(60)
        cv = cross_validate(lambda tr, va: NGramModel(1).fit(tr).predict_proba(va), train, return_oof=True)
        stats, tables = module.analyse(train, cv.oof)
        self.assertEqual(stats["systems"], 60)
        self.assertEqual(tables["slices"].loc["all", "fraction"], 1)
        self.assertAlmostEqual(tables["slices"].loc["novel target", "fraction"] +
                               tables["slices"].loc["target seen in last 20", "fraction"], 1)
        wrong = {**cv.oof, "y": (cv.oof["y"] + 1) % 14}
        with self.assertRaisesRegex(ValueError, "labels do not match"):
            module.analyse(train, wrong)


if __name__ == "__main__":
    unittest.main()
