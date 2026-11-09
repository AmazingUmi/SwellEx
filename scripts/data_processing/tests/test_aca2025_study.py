"""ACA2025 label budgets, absolute-time alignment and native HDF5 contract."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

from scripts.data_processing.aca2025_contract import dataset_window_ids, study_partitions
from scripts.data_processing.aca2025_study import _build_file, _range_rows


class Aca2025StudyTests(unittest.TestCase):
    def test_formal_label_budgets_are_nested_and_count_validation(self):
        plan = study_partitions("formal", 2026)
        source, target = plan["source"], plan["target"]
        self.assertEqual([len(source[key]) for key in ("train", "validation", "heldout")], [3000, 750, 750])
        self.assertEqual(source["train"][:8], [0, 1, 2, 3, 6, 7, 8, 9])
        self.assertEqual(target["denominator_eligible_windows"], 3840)
        self.assertEqual(target["label_budget_including_validation"], {"0": 0, "15": 576, "30": 1152})
        self.assertEqual([len(target["validation"]), len(target["heldout"])], [115, 640])
        train15, train30 = set(target["train"]["15"]), set(target["train"]["30"])
        self.assertEqual([len(train15), len(train30)], [461, 1037])
        self.assertLess(train15, train30)
        self.assertFalse(train30 & set(target["validation"]))
        self.assertFalse(train30 & set(target["heldout"]))
        self.assertFalse(set(target["validation"]) & set(target["heldout"]))
        self.assertEqual(target["heldout"][0], 65)
        self.assertEqual(target["train"]["0"], [])
        self.assertTrue(all(row >= 60 and row % 6 < 4 for row in train30))
        self.assertEqual(dataset_window_ids(plan, "S59", "fit"), sorted(train30 | set(target["validation"])))
        self.assertEqual(dataset_window_ids(plan, "S59", "heldout"), target["heldout"])

    def test_s59_utc_not_duration_and_native_h5(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root / "SproulToVLA.S59.txt"
            labels.write_text("Jday Time Duration Range(km)\n134 11:46 0 3.242\n134 12:52 66 2.479\n")
            offsets, raw = _range_rows(labels, "S59")
            np.testing.assert_array_equal(offsets, [60, 4020])
            np.testing.assert_array_equal(raw, [3.242, 2.479])
            samples = np.random.default_rng(2026).normal(size=(21, 3000))
            positions = np.column_stack((np.arange(21, 0, -1), np.arange(94, 115)))
            result = _build_file(profile="gate", event="S59", role="heldout", output=root, positions=positions,
                                 audio=samples, first=60, windows=np.array([60, 61]), offsets=offsets, raw_ranges=raw)
            with h5py.File(result["path"]) as data:
                self.assertEqual(data.attrs["role"], "heldout")
                self.assertEqual(data["/aca_author/log_mel"].shape, (2, 21, 75, 64))
                self.assertEqual(data["/aca_author/gcc_phat"].shape, (2, 210, 75, 64))
                self.assertEqual(data["/aca_author/gcc_phat"].compression, "lzf")
                self.assertEqual(data["/X"].shape, (2, 231, 22, 2))
                np.testing.assert_array_equal(data["/split/source_segment_idx"][:, 0], [61, 62])
                np.testing.assert_array_equal(data["/time/sample_start_idx"][:, 0], [90001, 91501])
                np.testing.assert_allclose(data["/y_range_km"][:, 0], np.interp([60.5, 61.5], offsets, raw))
