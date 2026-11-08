"""Zero-regeneration GRNN reference subsampling and convex-hull contracts; execute on haiqin."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

from scripts.network_training.grnn.bindings import METHODS
from scripts.network_training.grnn.cli import (
    build_parser,
    load_artifact,
    main,
    subsample_grnn_bundle,
    validate_arguments,
)
from scripts.network_training.grnn.data import GrnnFeatureBundle, load_grnn_features
from scripts.network_training.grnn.paths import reference_output_dir, test_output_dir


def write_trajectory_h5(
    path: Path,
    method: str,
    *,
    num_samples: int = 20,
    shuffle_time_order: bool = False,
) -> None:
    elements = 3
    pairs = [(i, j) for j in range(1, elements + 1) for i in range(1, j + (method == "SCM"))]
    height = elements if method == "RBD" else len(pairs)
    freqs = 4
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((num_samples, height, freqs, 2)).astype(np.float32) * 0.25

    times = np.arange(num_samples, dtype=np.float64) * 1.0 + 10.0
    ranges = np.linspace(0.85, 2.35, num_samples, dtype=np.float64)
    segments = np.arange(1, num_samples + 1, dtype=np.int64) + 100

    if shuffle_time_order:
        perm = rng.permutation(num_samples)
        x = x[perm]
        times = times[perm]
        ranges = ranges[perm]
        segments = segments[perm]

    axis = "element" if method == "RBD" else "pair"
    with h5py.File(path, "w") as handle:
        dataset = handle.create_dataset("X", data=x)
        dataset.attrs["axis_order"] = f"sample,{axis},frequency,real_imag"
        dataset.attrs["storage_axis_order"] = f"sample,{axis},frequency,real_imag"
        values: dict[str, object] = {
            "y_range_km": ranges,
            "valid_sample": np.ones(num_samples, dtype=np.uint8),
            "frequency/freq_hz": np.array([49.0, 64.0, 79.0, 94.0], dtype=np.float64),
            "array/element_idx": [1, 2, 3],
            "array/depth_m": [100.0, 120.0, 140.0],
            "split/source_segment_idx": segments,
            "time/window_center_s": times,
        }
        if method != "RBD":
            values["pair/numerator_element_idx"] = [i for i, _ in pairs]
            values["pair/denominator_element_idx"] = [j for _, j in pairs]
        for key, value in values.items():
            handle.create_dataset(key, data=np.asarray(value).reshape(-1, 1))


class GrnnSubsamplingContracts(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_subsample_grnn_bundle_preserves_endpoints_and_convex_hull(self) -> None:
        expected_counts = {1: 20, 2: 11, 4: 6, 8: 4}
        for method in METHODS:
            for shuffled in (False, True):
                h5_path = self.root / f"{method}_shuf_{shuffled}.h5"
                write_trajectory_h5(h5_path, method, num_samples=20, shuffle_time_order=shuffled)
                full_bundle = load_grnn_features([h5_path], method=method)

                chronological_idx = sorted(
                    range(len(full_bundle.window_center_s)),
                    key=lambda i: (full_bundle.window_center_s[i], i),
                )
                first_seg = full_bundle.source_segment_idx[chronological_idx[0]]
                last_seg = full_bundle.source_segment_idx[chronological_idx[-1]]
                full_min_km = float(full_bundle.y_range_km.min().item())
                full_max_km = float(full_bundle.y_range_km.max().item())

                same_bundle = subsample_grnn_bundle(full_bundle, 1)
                self.assertIs(same_bundle, full_bundle)

                for stride, exp_count in expected_counts.items():
                    with self.subTest(method=method, shuffled=shuffled, stride=stride):
                        sub = subsample_grnn_bundle(full_bundle, stride)
                        self.assertEqual(sub.x.size(0), exp_count)
                        self.assertEqual(sub.y_range_km.size(0), exp_count)
                        self.assertEqual(len(sub.source_segment_idx), exp_count)
                        self.assertEqual(len(sub.window_center_s), exp_count)
                        self.assertEqual(sub.input_shape, full_bundle.input_shape)
                        self.assertEqual(sub.input_signature, full_bundle.input_signature)
                        if stride > 1:
                            self.assertEqual(sub.source_segment_idx[0], first_seg)
                            self.assertEqual(sub.source_segment_idx[-1], last_seg)
                            self.assertEqual(
                                sub.window_center_s,
                                sorted(sub.window_center_s),
                            )
                        self.assertAlmostEqual(float(sub.y_range_km.min().item()), full_min_km, places=6)
                        self.assertAlmostEqual(float(sub.y_range_km.max().item()), full_max_km, places=6)

    def test_cli_build_and_predict_across_strides(self) -> None:
        expected_counts = {1: 20, 2: 11, 4: 6, 8: 4}
        for method in METHODS:
            train_h5 = self.root / f"{method}_train.h5"
            test_h5 = self.root / f"{method}_test.h5"
            write_trajectory_h5(train_h5, method, num_samples=20, shuffle_time_order=False)
            write_trajectory_h5(test_h5, method, num_samples=6, shuffle_time_order=False)
            base_bundle = load_grnn_features([train_h5], method=method)
            base_min_km = float(base_bundle.y_range_km.min().item())
            base_max_km = float(base_bundle.y_range_km.max().item())

            for stride, exp_count in expected_counts.items():
                with self.subTest(method=method, stride=stride):
                    out_dir = self.root / f"out_{method}_s{stride}"
                    with redirect_stdout(io.StringIO()):
                        main([
                            "build",
                            "--method", method,
                            "--data", f"fixture_s{stride}",
                            "--train-data", str(train_h5),
                            "--output-dir", str(out_dir),
                            "--spread", "0.15",
                            "--sigma-candidates", "0.1", "0.2",
                            "--cv-folds", "2",
                            "--seed", "2026",
                            "--reference-subsample-stride", str(stride),
                            "--device", "cpu",
                        ])
                    ref_dir = reference_output_dir(out_dir, method=method)
                    refs = list(ref_dir.glob("*_reference_*.pt"))
                    summaries = list(ref_dir.glob("*_summary_*.json"))
                    self.assertEqual(len(refs), 1)
                    self.assertEqual(len(summaries), 1)

                    artifact = load_artifact(refs[0], torch.device("cpu"), method=method)
                    self.assertEqual(artifact["reference_sample_count"], exp_count)
                    self.assertEqual(artifact["reference_subsample_stride"], stride)
                    y_ref = torch.as_tensor(artifact["y_reference_km"])
                    self.assertAlmostEqual(float(y_ref.min().item()), base_min_km, places=6)
                    self.assertAlmostEqual(float(y_ref.max().item()), base_max_km, places=6)

                    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
                    self.assertEqual(summary["reference_sample_count"], exp_count)
                    self.assertEqual(summary["reference_subsample_stride"], stride)

                    with redirect_stdout(io.StringIO()):
                        main([
                            "predict",
                            "--method", method,
                            "--data", f"fixture_s{stride}",
                            "--input-data", str(test_h5),
                            "--reference", str(refs[0]),
                            "--output-dir", str(out_dir),
                            "--device", "cpu",
                            "--no-plot",
                            "--print-first", "0",
                        ])
                    csv_files = list(test_output_dir(out_dir, method=method).glob("*_predictions_*.csv"))
                    self.assertEqual(len(csv_files), 1)
                    with csv_files[0].open(newline="", encoding="utf-8") as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual(len(rows), 6)
                    for row in rows:
                        pred_km = float(row["pred_range_km"])
                        self.assertGreaterEqual(pred_km, base_min_km - 1.0e-5)
                        self.assertLessEqual(pred_km, base_max_km + 1.0e-5)

    def test_invalid_reference_subsample_strides_rejected(self) -> None:
        h5_path = self.root / "rbd.h5"
        write_trajectory_h5(h5_path, "RBD", num_samples=6)
        bundle = load_grnn_features([h5_path], method="RBD")

        for bad_stride in (0, -2, True, False, 1.5, "2"):
            with self.subTest(bad_stride=bad_stride), self.assertRaises(ValueError):
                subsample_grnn_bundle(bundle, bad_stride)  # type: ignore[arg-type]

        empty_bundle = GrnnFeatureBundle(
            x=torch.empty(0, bundle.x.size(1)),
            y_range_km=torch.empty(0, 1),
            source_segment_idx=[],
            window_center_s=[],
            input_shape=bundle.input_shape,
            source_paths=bundle.source_paths,
            input_signature=bundle.input_signature,
        )
        with self.assertRaises(ValueError):
            subsample_grnn_bundle(empty_bundle, 2)

        parser = build_parser()
        for cli_bad in ("0", "-2"):
            with self.subTest(cli_bad=cli_bad):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main([
                        "build",
                        "--method", "RBD",
                        "--data", "fixture",
                        "--train-data", str(h5_path),
                        "--reference-subsample-stride", cli_bad,
                    ])
                parsed = parser.parse_args([
                    "build",
                    "--method", "RBD",
                    "--data", "fixture",
                    "--reference-subsample-stride", cli_bad,
                ])
                with self.assertRaises(ValueError):
                    validate_arguments(parsed, parser=None)


if __name__ == "__main__":
    unittest.main()
