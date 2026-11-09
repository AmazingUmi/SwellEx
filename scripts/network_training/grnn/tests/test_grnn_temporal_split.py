"""GRNN temporal holdout and reference provenance, run on haiqin only."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from scripts.network_training.grnn.cli import (
    build_command, build_parser, load_artifact, select_sigma_by_validation,
    subsample_grnn_bundle, validate_arguments,
)
from scripts.network_training.grnn.data import load_grnn_features, temporal_split_grnn_bundle
from scripts.network_training.neural.data import RbdRangeH5Dataset, periodic_blocked_split_bundle


def fixture(path: Path, *, duration: float = 1.0, boundaries: bool = True, count: int = 100) -> None:
    with h5py.File(path, "w") as h5:
        values = np.arange(count * 12, dtype=np.float32).reshape(count, 3, 2, 2) / 1000
        x = h5.create_dataset("X", data=values)
        x.attrs["axis_order"] = "sample,element,frequency,real_imag"
        x.attrs["storage_axis_order"] = "sample,element,frequency,real_imag"
        h5["y_range_km"] = np.linspace(1., 2., count, dtype=np.float32)
        h5["array/depth_m"] = [100., 110., 120.]
        h5["array/element_idx"] = [1, 2, 3]
        h5["frequency/freq_hz"] = [20., 40.]
        h5["split/source_segment_idx"] = np.arange(count) + 101
        centers = np.arange(count, dtype=float) + duration / 2
        h5["time/window_center_s"] = centers
        if boundaries:
            h5["time/window_start_s"] = centers - duration / 2
            h5["time/window_stop_s"] = centers + duration / 2


class TemporalGrnnTests(unittest.TestCase):
    def test_indices_match_neural_and_subsampling_preserves_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            for duration in (1., 9.):
                path = Path(tmp) / f"support_{duration}.h5"
                fixture(path, duration=duration, count=800)
                full = load_grnn_features([path], method="RBD")
                neural = periodic_blocked_split_bundle(
                    RbdRangeH5Dataset, [path], normalize_input=False,
                    val_fraction=0.2, val_gap_s=duration, split_mode="test",
                )
                try:
                    train, val = temporal_split_grnn_bundle(full, val_fraction=0.2, val_gap_s=duration)
                    self.assertEqual(train.sample_indices, neural.train_idx)
                    self.assertEqual(val.sample_indices, neural.val_idx)
                    for stride in (1, 2, 4, 8):
                        sparse = subsample_grnn_bundle(train, stride)
                        self.assertFalse(set(sparse.sample_indices) & set(val.sample_indices))
                        self.assertEqual(sparse.sample_indices[0], train.sample_indices[0])
                        self.assertEqual(sparse.sample_indices[-1], train.sample_indices[-1])
                        for i in sparse.sample_indices:
                            for j in val.sample_indices:
                                self.assertTrue(full.window_stop_s[i] <= full.window_start_s[j]
                                                or full.window_start_s[i] >= full.window_stop_s[j])
                finally:
                    neural.dataset.close()

    def test_build_selects_on_holdout_and_never_refits_validation_into_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "train.h5"
            fixture(path)
            parser = build_parser()
            args = parser.parse_args([
                "build", "--method", "RBD", "--data", "test", "--train-data", str(path),
                "--output-dir", str(root / "out"), "--device", "cpu",
                "--val-split-mode", "periodic_blocked", "--val-fraction", "0.2",
                "--val-gap-s", "1", "--reference-subsample-stride", "4",
                "--sigma-candidates", "0.05", "0.5", "--cv-folds", "5", "--standardize-input",
            ])
            validate_arguments(args)
            with contextlib.redirect_stdout(io.StringIO()), patch(
                "scripts.network_training.grnn.cli.select_sigma_by_cv",
                side_effect=AssertionError("Temporal holdout must not run random CV"),
            ), patch("scripts.network_training.grnn.cli.select_sigma_by_validation",
                     wraps=select_sigma_by_validation) as choose:
                summary = build_command(args)
            train, val = choose.call_args.args
            self.assertEqual(summary["sigma_source"], "periodic_blocked_validation")
            self.assertEqual(summary["train_indices"], train.sample_indices)
            self.assertEqual(summary["val_indices"], val.sample_indices)
            self.assertEqual(summary["train_sample_count"], len(train.x))
            self.assertEqual(summary["val_sample_count"], len(val.x))
            self.assertEqual(len(summary["split_train_indices"]), 80)
            self.assertEqual(len(val.x), 20)
            self.assertEqual(len(train.x), 21)
            self.assertFalse(set(summary["train_indices"]) & set(summary["val_indices"]))
            artifact = load_artifact(Path(summary["reference_path"]), torch.device("cpu"), method="RBD")
            for key in ("train_indices", "val_indices", "train_source_segment_idx", "val_source_segment_idx",
                        "train_sample_count", "val_sample_count", "val_split_mode", "val_fraction", "val_gap_s"):
                self.assertEqual(artifact[key], summary[key])
            self.assertEqual(artifact["reference_sample_count"], 21)
            torch.testing.assert_close(artifact["feature_mean"], train.x.mean(dim=0))
            torch.testing.assert_close(artifact["y_reference_km"], train.y_range_km)
            saved = json.loads(next((root / "out").rglob("*_summary_*.json")).read_text())
            self.assertEqual(saved["val_indices"], summary["val_indices"])

    def test_legacy_default_and_temporal_argument_rejections(self):
        parser = build_parser()
        base = ["build", "--method", "RBD", "--data", "test"]
        self.assertEqual(parser.parse_args(base).val_split_mode, "legacy")
        for extra in (
            ["--val-fraction", "0"], ["--val-fraction", "nan"], ["--val-gap-s", "-1"],
            ["--val-split-mode", "periodic_blocked", "--val-data", "val.h5"],
            ["--val-split-mode", "periodic_blocked", "--max-reference-samples", "10"],
            ["--val-split-mode", "periodic_blocked", "--max-validation-samples", "10"],
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                validate_arguments(parser.parse_args([*base, *extra]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.h5"
            fixture(path, boundaries=False)
            data = load_grnn_features([path], method="RBD")
            with self.assertRaisesRegex(ValueError, "physical window"):
                temporal_split_grnn_bundle(data, val_fraction=0.2, val_gap_s=1.)


if __name__ == "__main__":
    unittest.main()
