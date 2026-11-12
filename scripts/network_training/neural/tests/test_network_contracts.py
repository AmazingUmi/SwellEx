"""Critical rejection and continuation cases, executed on haiqin only."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import importlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.network_training.neural.bindings import MethodBindings
from scripts.network_training.neural.checkpoints import validate_checkpoint
from scripts.network_training.common.h5_utils import (
    blocked_split_indices,
    periodic_blocked_split_indices,
    split_indices,
)
from scripts.data_processing.input_contract import read_input_signature
from scripts.network_training.neural.training import subsample_train_bundle, train
from scripts.network_training.neural.training_utils import run_epoch, target_stats


def fixture(path: Path, method: str, *, frequency_offset=0, reverse=False):
    n, e, f = 4, 3, 5
    pairs = [(i, j) for j in range(1, e + 1) for i in range(1, j + (method == "SCM"))]
    height = e if method == "RBD" else len(pairs)
    values = np.arange(n * height * f * 2, dtype=np.float32).reshape(n, height, f, 2)
    with h5py.File(path, "w") as handle:
        x = handle.create_dataset("X", data=values.transpose(3, 2, 1, 0) if reverse else values)
        axes = f"sample,{'element' if method == 'RBD' else 'pair'},frequency,real_imag"
        x.attrs["axis_order"] = axes
        x.attrs["storage_axis_order"] = ",".join(axes.split(",")[::-1]) if reverse else axes
        handle["y_range_km"] = np.arange(n, dtype=float)
        handle["array/depth_m"] = np.arange(e) + 100.0
        handle["array/element_idx"] = np.arange(e) + 1
        handle["frequency/freq_hz"] = np.arange(f) * 10.0 + frequency_offset
        handle["split/source_segment_idx"] = np.arange(n) + 1
        handle["time/window_center_s"] = np.arange(n, dtype=float)
        if method != "RBD":
            handle["pair/numerator_element_idx"] = [p[0] for p in pairs]
            handle["pair/denominator_element_idx"] = [p[1] for p in pairs]
    return (2, height, f)


class NetworkContractTests(unittest.TestCase):
    def test_invalid_splits_and_empty_epoch_fail(self):
        for count, fraction in [(1, .25), (7, 0), (7, 1), (7, -1), (7, float("nan"))]:
            with self.subTest(count=count, fraction=fraction), self.assertRaises(ValueError):
                split_indices(count, fraction, 2026)
        empty = DataLoader(TensorDataset(torch.empty(0, 2), torch.empty(0, 1)))
        with self.assertRaisesRegex(ValueError, "empty epoch"):
            run_epoch(nn.Linear(2, 1), empty, nn.SmoothL1Loss(), torch.device("cpu"), 0, 1)

    def test_cli_rejects_invalid_and_conflicting_arguments(self):
        from scripts.network_training.neural.cli import build_parser
        from scripts.network_training.neural.model import models_for
        parser = build_parser()
        for method in ("RBD", "SCM"):
            model = models_for(method)[0]
            for extra in (["--no-resume", "--resume-checkpoint", "x.pt"], ["--epochs", "0"],
                          ["--val-fraction", "0"], ["--val-fraction", "nan"], ["--lr", "nan"],
                          ["--dropout", "1"], ["--num-workers", "-1"], ["--seed", "-1"],
                          ["--seed", str(2**32)], ["--ep", "1"]):
                with self.subTest(method=method, extra=extra), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                    parser.parse_args(["train", "--method", method, "--model", model, "--data", "test", *extra])
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["train", "--method", "RBD", "--model", models_for("SCM")[0], "--data", "test"])
        self.assertEqual(parser.parse_args(["predict", "--method", "SCM", "--model", models_for("SCM")[0], "--data", "t"]).output_dir.name, "SCM")

    def test_seed_range_matches_public_workflow(self):
        from scripts.network_training.neural.training_utils import seed_everything
        for seed in (-1, 2**32, False, 1.5):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "seed"):
                seed_everything(seed)
        from scripts.network_training.common.cli_args import seed_int
        self.assertEqual(seed_int("0"), 0)
        self.assertEqual(seed_int(str(2**32 - 1)), 2**32 - 1)

    def test_explicit_missing_prediction_checkpoint_never_uses_timestamp_match(self):
        from scripts.network_training.neural.prediction import predict
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "requested.pt"
            # A genuine matching candidate exists; it must not satisfy an explicit path.
            (root / "requested_0101_000001.pt").write_bytes(b"different checkpoint")
            args = argparse.Namespace(batch_size=1, num_workers=0, print_first=0, data="test",
                                      output_dir=root, model="test_model", checkpoint=missing, device="cpu")
            with patch("scripts.network_training.neural.prediction.latest_time_suffixed_path") as latest, patch("scripts.network_training.neural.prediction.torch.load") as load:
                with self.assertRaisesRegex(FileNotFoundError, "Explicit prediction checkpoint"):
                    predict(args, SimpleNamespace(method="RBD"))
                latest.assert_not_called()
                load.assert_not_called()

    def test_missing_checkpoint_contract_and_wrong_model_fail(self):
        with self.assertRaisesRegex(ValueError, "missing contract fields"):
            validate_checkpoint({"model_name": "complex_cnn_range"}, method="RBD", model_name="complex_cnn_range", dataset_name="test")
        checkpoint = {"checkpoint_version": 1, "method": "RBD", "model_name": "resnet18_range", "dataset_name": "test",
                      "model_config": {}, "model_state": {}, "input_signature": {"method": "RBD"},
                      "input_normalized_per_sample": False, "target_mean_km": 0, "target_std_km": 1,
                      "loss_space": "km", "huber_beta": .5}
        with self.assertRaisesRegex(ValueError, "model_name"):
            validate_checkpoint(checkpoint, method="RBD", model_name="complex_cnn_range", dataset_name="test")

    def test_same_shape_different_frequency_rejected_across_files_and_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            for method, cls_name in (("RBD", "RbdRangeH5Dataset"), ("SCM", "ScmRangeH5Dataset")):
                module = importlib.import_module("scripts.network_training.neural.data")
                a, b = Path(tmp) / "a.h5", Path(tmp) / "b.h5"
                fixture(a, method); fixture(b, method, frequency_offset=1)
                with self.subTest(method=method), self.assertRaisesRegex(ValueError, "input signature mismatch"):
                    getattr(module, cls_name)([a, b])
                with self.subTest(method=method), self.assertRaisesRegex(ValueError, "input signature mismatch"):
                    module.fixed_split_bundle(getattr(module, cls_name), [a], [b], normalize_input=False, split_mode="fixed")

    def test_pair_semantics_missing_metadata_and_nonfinite_features_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.h5"
            for method in ("SCM",):
                shape = fixture(path, method)
                with h5py.File(path, "r+") as handle:
                    handle["pair/numerator_element_idx"][0] = 2
                    with self.assertRaisesRegex(ValueError, "column-major"):
                        read_input_signature(handle, shape, method)
            shape = fixture(path, "RBD")
            with h5py.File(path, "r+") as handle:
                del handle["frequency/freq_hz"]
                with self.assertRaisesRegex(ValueError, "missing required"):
                    read_input_signature(handle, shape, "RBD")
            fixture(path, "RBD")
            with h5py.File(path, "r+") as handle:
                handle["X"][0, 0, 0, 0] = np.nan
            from scripts.network_training.neural.data import RbdRangeH5Dataset
            dataset = RbdRangeH5Dataset([path])
            try:
                with self.assertRaisesRegex(ValueError, "nonfinite features"):
                    dataset[0]
            finally:
                dataset.close()

    def test_prediction_exports_pdf_only(self):
        from scripts.network_training.neural.prediction import predict
        from scripts.network_training.common.prediction_utils import save_prediction_plot
        from scripts.network_training.neural.model import models_for
        for family, required in (
            ("neural", ["--method", "RBD", "--model", models_for("RBD")[0]]),
            ("grnn", []),
            ("mfp", ["--method", "RBD", "--processor", "bartlett"]),
        ):
            module = importlib.import_module(f"scripts.network_training.{family}.cli")
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                module.build_parser().parse_args(["predict", "--data", "test", *required, "--plot-path", "plot.png"])
        with self.assertRaisesRegex(ValueError, ".pdf"):
            save_prediction_plot([(0, 1, 0., 1., 1., 0.)], Path("plot.png"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint_path = root / "checkpoint.pt"
            checkpoint_path.touch()
            signature = {"method": "RBD", "input_shape": [2, 1, 1]}
            checkpoint = {"checkpoint_version": 1, "method": "RBD", "model_name": "test_model", "dataset_name": "test",
                          "model_config": {}, "model_state": {}, "input_signature": signature,
                          "input_normalized_per_sample": False, "target_mean_km": 0., "target_std_km": 1.,
                          "loss_space": "km", "huber_beta": .5}
            dataset = TensorDataset(torch.ones(2, 2, 1, 1), torch.ones(2, 1))
            dataset.input_shape = (2, 1, 1)
            dataset.input_signature = signature
            dataset.source_segment_idx = [1, 2]
            dataset.window_center_s = [0., 100.]
            class ConstantModel(nn.Module):
                def forward(self, x):
                    return torch.ones(x.shape[0], 1, device=x.device)
            bindings = SimpleNamespace(method="RBD", dataset_class=lambda *a, **k: dataset,
                                       check_config_shape=lambda *a: None,
                                       model=SimpleNamespace(model_config_from_checkpoint=lambda c: ("test_model", None),
                                                             build_model=lambda *a: ConstantModel()))
            args = argparse.Namespace(batch_size=2, num_workers=0, print_first=0, data="test", output_dir=root,
                                      model="test_model", checkpoint=checkpoint_path, device="cpu", predictions_csv=None,
                                      plot_path=None, no_plot=False)
            with patch("scripts.network_training.neural.prediction.torch.load", return_value=checkpoint), patch("scripts.network_training.neural.prediction.resolve_h5_paths", return_value=[]), patch("scripts.network_training.neural.prediction.save_prediction_plot") as plot, patch("sys.stdout", io.StringIO()):
                predict(args, bindings)
                rows, path = plot.call_args.args
                self.assertEqual(path.suffix, ".pdf")
                self.assertIn("test_range_prediction_", path.name)
                self.assertEqual(len(rows), 2)
                self.assertEqual(plot.call_args.kwargs["title"], "RBD Source Range Prediction")
            # Render from the original rows, retaining both observations over the gap.
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            font_policy = matplotlib.rcParams["pdf.fonttype"]
            original_subplots = plt.subplots
            captured = []
            def capture_axes(*a, **k):
                figure, axes = original_subplots(*a, **k)
                captured.append(axes)
                return figure, axes
            pdf = root / "observations.pdf"
            with patch.object(plt, "subplots", side_effect=capture_axes):
                save_prediction_plot(rows, pdf)
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF-"))
            self.assertEqual(len(captured[0].lines), 0)
            self.assertEqual([len(collection.get_offsets()) for collection in captured[0].collections], [2, 2])
            self.assertEqual(matplotlib.rcParams["pdf.fonttype"], font_policy)
            self.assertFalse(list(root.rglob("*.png")))

    def test_prediction_contract_rejects_changed_axis(self):
        from scripts.data_processing.input_contract import require_matching_input_signature
        with self.assertRaisesRegex(ValueError, "frequency_hz"):
            require_matching_input_signature({"frequency_hz": [1, 2]}, {"frequency_hz": [1, 3]}, "Prediction checkpoint/data")

    def test_resume_zero_lr_updates_weights_and_retains_existing_best(self):
        @dataclass
        class Config:
            input_elements: int = 1
            input_freq_bins: int = 1

        model_api = SimpleNamespace(
            build_model_config=lambda *a, **k: Config(),
            build_model=lambda *a: nn.Sequential(nn.Flatten(), nn.Linear(2, 1)),
            model_config_from_checkpoint=lambda c: (c["model_name"], Config(**c["model_config"])),
            serialize_model_config=asdict, model_uses_dataset_input_norm=lambda name: False,
        )
        dataset = TensorDataset(torch.tensor([[[[1.]], [[2.]]], [[[2.]], [[1.]]]]), torch.tensor([[1.], [3.]]))
        signature = {"method": "RBD", "input_shape": [2, 1, 1]}
        def bundle(*args, **kwargs):
            return SimpleNamespace(dataset=dataset, input_shape=(2, 1, 1), input_signature=signature,
                                   train_dataset=dataset, val_dataset=dataset,
                                   train_idx=[0, 1], val_idx=[0, 1], train_labels=dataset.tensors[1],
                                   split_mode=kwargs["split_mode"])
        bindings = MethodBindings("RBD", model_api, SimpleNamespace(fixed_split_bundle=bundle), type(dataset), "input_elements")
        def controlled_epoch(*args, **kwargs):
            if len(args) == 8:  # training, including optimizer: real numerical update
                return run_epoch(*args, **kwargs)
            return {"loss": 1., "mae_km": 1., "rmse_km": 1.}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            args = argparse.Namespace(seed=2026, no_resume=True, resume_checkpoint=None, train_data=["train.h5"], val_data=["val.h5"], data="test",
                                      no_input_norm=False, model="test_model", val_fraction=.25, loss_space="km", batch_size=2, num_workers=0, device="cpu",
                                      base_channels=1, dropout=0., huber_beta=.5, lr=.1, weight_decay=0., epochs=1, output_dir=output)
            with patch("scripts.network_training.neural.training.resolve_h5_paths", return_value=[output / "dummy.h5"]), patch("scripts.network_training.neural.training.run_epoch", side_effect=controlled_epoch), patch("scripts.network_training.neural.training.time_suffix", side_effect=["0101_000000", "0101_000001"]), patch("sys.stdout", io.StringIO()) as stdout:
                train(args, bindings)
                first_path = output / "test_model/train_outputs/test_last_0101_000000.pt"
                first = torch.load(first_path, map_location="cpu")
                self.assertEqual(first["optimizer_state"]["param_groups"][0]["lr"], 0)
                args.no_resume = False; args.resume_checkpoint = first_path
                train(args, bindings)
                resumed = torch.load(output / "test_model/train_outputs/test_last_0101_000001.pt", map_location="cpu")
                self.assertTrue(any(not torch.equal(first["model_state"][k], resumed["model_state"][k]) for k in first["model_state"]))
                self.assertEqual(resumed["scheduler_plan"]["initial_lr"], .1)
                self.assertEqual(resumed["scheduler_plan"]["start_epoch"], 2)
                self.assertEqual(resumed["history"][-1]["lr"], .1)
                historical_best = output / "test_model/train_outputs/test_best_0101_000000.pt"
                self.assertEqual(Path(resumed["best_checkpoint_path"]), historical_best)
                self.assertTrue(historical_best.is_file())
                self.assertFalse((output / "test_model/train_outputs/test_best_0101_000001.pt").exists())
                self.assertIn(f"Best checkpoint: {historical_best}", stdout.getvalue())

    def test_blocked_split_indices_ordering_gap_and_rejections(self):
        # Out-of-order window centers: chronological order is [1, 5, 3, 2, 4, 0] -> [0, 5, 10, 20, 25, 30].
        centers = [30.0, 0.0, 20.0, 10.0, 25.0, 5.0]
        train_idx, val_idx = blocked_split_indices(centers, val_fraction=1 / 3, val_gap_s=0.0)
        self.assertEqual(train_idx, [1, 5, 3, 2])
        self.assertEqual(val_idx, [4, 0])

        # Stable tie-breaking and zero-gap retention even with equal timestamps across the boundary.
        self.assertEqual(
            blocked_split_indices([10.0, 20.0, 20.0, 30.0], val_fraction=0.5, val_gap_s=0.0),
            ([0, 1], [2, 3]),
        )

        # Exact 5.0 s separation between last train (t=20.0) and first val (t=25.0) is retained.
        train_exact, val_exact = blocked_split_indices(centers, val_fraction=1 / 3, val_gap_s=5.0)
        self.assertEqual(train_exact, [1, 5, 3, 2])
        self.assertEqual(val_exact, [4, 0])

        # Gap of 10.0 s drops sample 2 (t=20.0, gap 5.0 s) and keeps [0.0, 5.0, 10.0].
        train_gapped, val_gapped = blocked_split_indices(centers, val_fraction=1 / 3, val_gap_s=10.0)
        self.assertEqual(train_gapped, [1, 5, 3])
        self.assertEqual(val_gapped, [4, 0])

        # Excessive gap drops all candidate training samples and must fail cleanly.
        with self.assertRaisesRegex(ValueError, "empty train or validation partition"):
            blocked_split_indices(centers, val_fraction=1 / 3, val_gap_s=30.0)

        for bad_centers in ([], [5.0], [0.0, float("nan")], [0.0, float("inf")], [0.0, True]):
            with self.subTest(bad_centers=bad_centers), self.assertRaises(ValueError):
                blocked_split_indices(bad_centers, val_fraction=0.5, val_gap_s=0.0)
        for bad_fraction in (0.0, 1.0, -0.25, 1.5, float("nan"), float("inf"), True):
            with self.subTest(bad_fraction=bad_fraction), self.assertRaises(ValueError):
                blocked_split_indices([0.0, 10.0, 20.0, 30.0], val_fraction=bad_fraction, val_gap_s=0.0)
        for bad_gap in (-1.0, -1e-6, float("nan"), float("inf"), False, True):
            with self.subTest(bad_gap=bad_gap), self.assertRaises(ValueError):
                blocked_split_indices([0.0, 10.0, 20.0, 30.0], val_fraction=0.25, val_gap_s=bad_gap)

    def test_periodic_blocked_split_preserves_endpoints_and_bidirectional_gap(self):
        # 25 windows at 1.0 s step: 5 blocks of 5 windows, centered val item per block ([2, 7, 12, 17, 22]).
        centers = [float(i) for i in range(25)]
        train_idx, val_idx = periodic_blocked_split_indices(centers, val_fraction=0.2, val_gap_s=2.0)
        self.assertEqual(val_idx, [2, 7, 12, 17, 22])
        # Gap of 2.0 s drops immediate neighbors (distance 1.0 s) on BOTH sides of each validation window,
        # while retaining endpoints 0 and 24 and exact 2.0 s neighbors (0, 4, 5, 9, 10, 14, 15, 19, 20, 24).
        self.assertEqual(train_idx, [0, 4, 5, 9, 10, 14, 15, 19, 20, 24])
        self.assertIn(0, train_idx)
        self.assertIn(24, train_idx)
        for t_i in train_idx:
            for v_i in val_idx:
                self.assertGreaterEqual(abs(centers[t_i] - centers[v_i]), 2.0 - 1.0e-9)

        # Out-of-order timestamps and small-sample fallback.
        small_train, small_val = periodic_blocked_split_indices([20.0, 0.0, 10.0], val_fraction=1 / 3, val_gap_s=0.0)
        self.assertEqual(small_train, [1, 0])
        self.assertEqual(small_val, [2])

        for bad_blocks in (0, -2, True, False, 1.5):
            with self.subTest(bad_blocks=bad_blocks), self.assertRaises(ValueError):
                periodic_blocked_split_indices([0.0, 1.0, 2.0, 3.0], val_fraction=0.25, num_blocks=bad_blocks)
        with self.assertRaisesRegex(ValueError, "empty train or validation partition"):
            periodic_blocked_split_indices(centers, val_fraction=0.2, val_gap_s=10.0)

    def test_blocked_split_bundle_cli_and_resume_gap_contract(self):
        from scripts.network_training.neural.cli import build_parser
        from scripts.network_training.neural.data import RbdRangeH5Dataset, blocked_split_bundle
        from scripts.network_training.neural.model import models_for

        parser = build_parser()
        rbd_model = models_for("RBD")[0]
        default_args = parser.parse_args(["train", "--method", "RBD", "--model", rbd_model, "--data", "test"])
        self.assertEqual(default_args.val_split_mode, "random")
        self.assertEqual(default_args.val_gap_s, 0.0)

        blocked_args = parser.parse_args([
            "train", "--method", "RBD", "--model", rbd_model, "--data", "test",
            "--val-split-mode", "blocked", "--val-gap-s", "15.0",
        ])
        self.assertEqual(blocked_args.val_split_mode, "blocked")
        self.assertEqual(blocked_args.val_gap_s, 15.0)
        pblocked_args = parser.parse_args([
            "train", "--method", "SCM", "--model", models_for("SCM")[0], "--data", "test",
            "--val-split-mode", "periodic_blocked", "--val-gap-s", "5.0",
        ])
        self.assertEqual(pblocked_args.val_split_mode, "periodic_blocked")
        self.assertEqual(pblocked_args.val_gap_s, 5.0)

        for bad_cli in (
            ["--val-split-mode", "unknown"],
            ["--val-gap-s", "-1"],
            ["--val-gap-s", "nan"],
            ["--val-gap-s", "inf"],
        ):
            with self.subTest(bad_cli=bad_cli), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(["train", "--method", "RBD", "--model", rbd_model, "--data", "test", *bad_cli])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h5_path = root / "blocked.h5"
            fixture(h5_path, "RBD")
            with h5py.File(h5_path, "r+") as handle:
                del handle["X"], handle["y_range_km"], handle["split/source_segment_idx"], handle["time/window_center_s"]
                values = np.ones((6, 3, 5, 2), dtype=np.float32)
                x = handle.create_dataset("X", data=values)
                x.attrs["axis_order"] = "sample,element,frequency,real_imag"
                x.attrs["storage_axis_order"] = "sample,element,frequency,real_imag"
                handle["y_range_km"] = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=float)
                handle["split/source_segment_idx"] = np.arange(6) + 1
                handle["time/window_center_s"] = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0], dtype=float)

            bundle = blocked_split_bundle(
                RbdRangeH5Dataset,
                [h5_path],
                normalize_input=False,
                val_fraction=1 / 3,
                val_gap_s=15.0,
                split_mode="dataset_train_blocked_split",
            )
            try:
                # val_idx=[4, 5] starts at 40.0 s; sample 3 (30.0 s, gap 10.0 s < 15.0 s) is dropped.
                self.assertEqual(bundle.train_idx, [0, 1, 2])
                self.assertEqual(bundle.val_idx, [4, 5])
                self.assertEqual(len(bundle.train_dataset), 3)
                self.assertEqual(len(bundle.val_dataset), 2)
                self.assertTrue(torch.equal(bundle.train_labels, torch.tensor([[1.0], [2.0], [3.0]])))
                self.assertEqual(bundle.split_mode, "dataset_train_blocked_split")
            finally:
                bundle.dataset.close()

            @dataclass
            class Config:
                input_elements: int = 3
                input_freq_bins: int = 5

            model_api = SimpleNamespace(
                build_model_config=lambda *a, **k: Config(),
                build_model=lambda *a: nn.Sequential(nn.Flatten(), nn.Linear(30, 1)),
                model_config_from_checkpoint=lambda c: (c["model_name"], Config(**c["model_config"])),
                serialize_model_config=asdict,
                model_uses_dataset_input_norm=lambda name: False,
            )
            opened_datasets = []

            def tracked_blocked_bundle(*b_args, **b_kwargs):
                created = blocked_split_bundle(*b_args, **b_kwargs)
                opened_datasets.append(created.dataset)
                return created

            data_dir = root / "test"
            data_dir.mkdir()
            data_api = SimpleNamespace(blocked_split_bundle=tracked_blocked_bundle)
            bindings = MethodBindings("RBD", model_api, data_api, RbdRangeH5Dataset, "input_elements")
            output = root / "out"
            args = argparse.Namespace(
                seed=2026, no_resume=True, resume_checkpoint=None, train_data=[str(h5_path)], val_data=None,
                data=str(data_dir), no_input_norm=True, model="complex_cnn_range", val_fraction=1 / 3,
                val_split_mode="blocked", val_gap_s=12.0, loss_space="km", batch_size=2, num_workers=0,
                device="cpu", base_channels=1, dropout=0.0, huber_beta=0.5, lr=0.01, weight_decay=0.0,
                epochs=1, output_dir=output,
            )
            try:
                with patch("scripts.network_training.neural.training.time_suffix", return_value="0101_000010"), patch("sys.stdout", io.StringIO()):
                    train(args, bindings)
                saved_last = output / "complex_cnn_range/train_outputs/test_last_0101_000010.pt"
                ckpt = torch.load(saved_last, map_location="cpu")
                self.assertEqual(ckpt["split_mode"], "explicit_train_data_blocked_split")
                self.assertEqual(ckpt["val_split_mode"], "blocked")
                self.assertEqual(ckpt["val_gap_s"], 12.0)
                self.assertEqual(ckpt["train_indices"], [0, 1, 2])
                self.assertEqual(ckpt["val_indices"], [4, 5])

                # Changing val_gap_s from 12.0 to 15.0 produces identical indices [0, 1, 2] / [4, 5],
                # yet resume must still reject the mismatched val_gap_s setting.
                args.no_resume = False
                args.resume_checkpoint = saved_last
                args.val_gap_s = 15.0
                with self.assertRaisesRegex(ValueError, "val_gap_s"):
                    train(args, bindings)
            finally:
                for ds in opened_datasets:
                    ds.close()

    def test_lazy_model_registry_defers_resnet_import(self):
        project_root = Path(__file__).resolve().parents[4]
        code = """import sys
from scripts.network_training.neural.model import (
    MODEL_REGISTRY,
    build_model,
    build_model_config,
    model_uses_dataset_input_norm,
    models_for,
)
from scripts.network_training.neural.cli import build_parser

expected = [
    "aca_res_conformer_range",
    "audio_bc_subspec_net_range",
    "audio_filter_mix_net_range",
    "audio_proto_kernel_net_range",
    "audio_spec_mae_net_range",
    "complex_bridge_proto_net_range",
    "complex_cnn_range",
    "complex_conformer_proto_net_range",
    "complex_freq_conformer_ld_range",
    "complex_freq_resnet_ld_mtcl_range",
    "complex_freq_resnet_ld_range",
    "complex_freq_resnet_range",
    "mtcl_net_range",
    "niu_classifier_range",
    "niu_fnn_range",
    "resnet18_range",
    "resnet50_range",
    "scm_aca_author_range",
    "scm_aca_paper_range",
    "scm_aca_res_conformer_range",
    "scm_audio_bc_subspec_net_range",
    "scm_audio_filter_mix_net_range",
    "scm_audio_proto_kernel_net_range",
    "scm_audio_spec_mae_net_range",
    "scm_complex_bridge_proto_net_range",
    "scm_complex_cnn_range",
    "scm_complex_conformer_proto_net_range",
    "scm_complex_freq_conformer_ld_range",
    "scm_complex_freq_resnet_ld_mtcl_range",
    "scm_complex_freq_resnet_ld_range",
    "scm_complex_freq_resnet_range",
    "scm_ld_paper_range",
    "scm_mtcl_net_range",
    "scm_mtcl_paper_range",
    "scm_niu_classifier_range",
    "scm_niu_fnn_range",
    "scm_resnet18_range",
    "scm_resnet50_range",
]
assert sorted(MODEL_REGISTRY) == expected
assert len(MODEL_REGISTRY) == 38
assert "resnet18_range" in MODEL_REGISTRY
assert "complex_freq_resnet_range" in MODEL_REGISTRY
assert "scm_mtcl_net_range" in MODEL_REGISTRY
assert "scm_complex_freq_resnet_ld_mtcl_range" in MODEL_REGISTRY
assert "scm_complex_freq_conformer_ld_range" in MODEL_REGISTRY
assert "scm_audio_proto_kernel_net_range" in MODEL_REGISTRY
assert "audio_proto_kernel_net_range" in MODEL_REGISTRY
assert "scm_complex_conformer_proto_net_range" in MODEL_REGISTRY
assert "complex_conformer_proto_net_range" in MODEL_REGISTRY
assert "scm_complex_bridge_proto_net_range" in MODEL_REGISTRY
assert "complex_bridge_proto_net_range" in MODEL_REGISTRY
assert "unknown_model" not in MODEL_REGISTRY
assert list(MODEL_REGISTRY.keys()) == list(MODEL_REGISTRY)
assert len(models_for("RBD")) == 17 and len(models_for("SCM")) == 21
assert not any(name in MODEL_REGISTRY for name in ("aca_author_range", "aca_paper_range", "ld_paper_range", "mtcl_paper_range"))
for norm_true in ("complex_cnn_range", "scm_complex_cnn_range", "resnet18_range", "scm_resnet50_range"):
    assert model_uses_dataset_input_norm(norm_true) is True
for norm_false in (
    "niu_fnn_range",
    "scm_niu_fnn_range",
    "scm_aca_author_range",
    "scm_aca_paper_range",
    "scm_ld_paper_range",
    "scm_mtcl_paper_range",
    "complex_freq_resnet_range",
    "scm_complex_freq_resnet_range",
    "niu_classifier_range",
    "scm_niu_classifier_range",
    "complex_freq_resnet_ld_range",
    "scm_complex_freq_resnet_ld_range",
    "aca_res_conformer_range",
    "scm_aca_res_conformer_range",
    "mtcl_net_range",
    "scm_mtcl_net_range",
    "complex_freq_resnet_ld_mtcl_range",
    "scm_complex_freq_resnet_ld_mtcl_range",
    "complex_freq_conformer_ld_range",
    "scm_complex_freq_conformer_ld_range",
    "audio_filter_mix_net_range",
    "scm_audio_filter_mix_net_range",
    "audio_bc_subspec_net_range",
    "scm_audio_bc_subspec_net_range",
    "audio_spec_mae_net_range",
    "scm_audio_spec_mae_net_range",
    "audio_proto_kernel_net_range",
    "scm_audio_proto_kernel_net_range",
    "complex_conformer_proto_net_range",
    "scm_complex_conformer_proto_net_range",
    "complex_bridge_proto_net_range",
    "scm_complex_bridge_proto_net_range",
):
    assert model_uses_dataset_input_norm(norm_false) is False
build_model_config("resnet18_range", (2, 21, 23))
build_model_config("scm_complex_freq_resnet_range", (2, 231, 23), base_channels=1)
build_model_config("scm_aca_res_conformer_range", (2, 231, 64), base_channels=16)
build_model_config("scm_aca_author_range", (2, 231, 23))
build_model_config("scm_mtcl_net_range", (2, 231, 64), base_channels=16)
build_model_config("scm_complex_freq_resnet_ld_mtcl_range", (2, 231, 64), base_channels=16)
build_model_config("scm_complex_freq_conformer_ld_range", (2, 231, 64), base_channels=16)
build_model_config("scm_audio_proto_kernel_net_range", (2, 231, 64), base_channels=16)
build_model_config("scm_complex_conformer_proto_net_range", (2, 231, 64), base_channels=16)
build_model_config("scm_complex_bridge_proto_net_range", (2, 231, 64), base_channels=16)
build_parser()
for deferred in (
    "resnet",
    "complex_cnn",
    "complex_freq_resnet",
    "niu_classifier",
    "complex_freq_resnet_ld",
    "aca_res_conformer",
    "mtcl_net",
    "complex_freq_resnet_ld_mtcl",
    "complex_freq_conformer_ld",
    "niu_fnn",
    "audio_filter_mix_net",
    "audio_bc_subspec_net",
    "audio_spec_mae_net",
    "audio_proto_kernel_net",
    "complex_conformer_proto_net",
    "complex_bridge_proto_net",
):
    assert f"scripts.network_training.neural.models.{deferred}" not in sys.modules
for deferred in ("aca", "ld", "mtcl"):
    assert f"scripts.network_training.neural.paper_models.{deferred}" not in sys.modules

cfr_cfg, cfr_cls = MODEL_REGISTRY["scm_complex_freq_resnet_range"]
assert cfr_cls.__name__ == "ComplexFreqResNet"
assert "scripts.network_training.neural.models.complex_freq_resnet" in sys.modules
assert "scripts.network_training.neural.models.complex_cnn" not in sys.modules
assert "scripts.network_training.neural.models.resnet" not in sys.modules

bad_cfg = build_model_config("scm_complex_freq_resnet_range", (2, 5, 23))
try:
    build_model("scm_complex_freq_resnet_range", bad_cfg)
except ValueError as exc:
    assert "upper-triangle" in str(exc)
else:
    raise AssertionError("Non-triangular SCM input_pairs must raise ValueError")

tiny_rbd_cfg = build_model_config("complex_freq_resnet_range", (2, 3, 5), base_channels=1)
tiny_scm_cfg = build_model_config("scm_complex_freq_resnet_range", (2, 6, 5), base_channels=1)
import torch
for name, cfg, shape in (
    ("complex_freq_resnet_range", tiny_rbd_cfg, (2, 2, 3, 5)),
    ("scm_complex_freq_resnet_range", tiny_scm_cfg, (2, 2, 6, 5)),
):
    net = build_model(name, cfg)
    out = net(torch.randn(*shape))
    assert tuple(out.shape) == (2, 1) and bool(torch.isfinite(out).all())

cnn_cfg, cnn_cls = MODEL_REGISTRY["scm_complex_cnn_range"]
assert cnn_cls.__name__ == "ComplexRangeCNN"
assert "scripts.network_training.neural.models.complex_cnn" in sys.modules
assert "scripts.network_training.neural.models.resnet" not in sys.modules

rn_cfg, rn_cls = MODEL_REGISTRY["resnet18_range"]
assert rn_cls.__name__ == "ResNet18Range"
assert "scripts.network_training.neural.models.resnet" in sys.modules
"""
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=project_root, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_stateless_auxiliary_loss_and_academic_baseline_budgets(self):
        from scripts.network_training.neural.model import build_model, build_model_config

        for freq_bins in (22, 64):
            cfg = build_model_config("scm_aca_res_conformer_range", (2, 231, freq_bins), base_channels=16)
            aca = build_model("scm_aca_res_conformer_range", cfg)
            param_count = sum(p.numel() for p in aca.parameters())
            self.assertGreaterEqual(param_count, 120_000)
            self.assertLessEqual(param_count, 220_000)

        for model_name in ("scm_niu_classifier_range", "scm_complex_freq_resnet_ld_range", "scm_mtcl_net_range"):
            cfg = build_model_config(model_name, (2, 6, 8), base_channels=4, dropout=0.0)
            model = build_model(model_name, cfg)
            for batch_size in (2, 4):
                x = torch.randn(batch_size, 2, 6, 8)
                y = torch.linspace(1.0, 2.0, batch_size).unsqueeze(1)
                loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
                stats = run_epoch(
                    model,
                    loader,
                    nn.SmoothL1Loss(beta=0.5),
                    torch.device("cpu"),
                    1.5,
                    0.35,
                    optimizer=opt,
                    loss_space="km",
                )
                self.assertTrue(all(np.isfinite(v) for v in stats.values()))
                self.assertFalse(any(k.startswith("_last") for k in model.__dict__))

    def test_phase_r2_models_frequency_invariance_budgets_and_gradients(self):
        from scripts.network_training.neural.model import MODEL_REGISTRY, build_model, build_model_config

        arch_cases = (
            ("RBD", 21, "complex_freq_resnet_ld_mtcl_range", "ComplexFreqResNetLDMTCL"),
            ("SCM", 231, "scm_complex_freq_resnet_ld_mtcl_range", "ComplexFreqResNetLDMTCL"),
            ("RBD", 21, "complex_freq_conformer_ld_range", "ComplexFreqConformerLD"),
            ("SCM", 231, "scm_complex_freq_conformer_ld_range", "ComplexFreqConformerLD"),
        )
        for method, spatial_dim, model_name, expected_cls_name in arch_cases:
            _, reg_cls = MODEL_REGISTRY[model_name]
            self.assertEqual(reg_cls.__name__, expected_cls_name)
            self.assertIs(reg_cls.DATASET_INPUT_NORM, False)

            param_counts_by_f: list[int] = []
            for freq_bins in (5, 22, 64):
                with self.subTest(method=method, model=model_name, freq_bins=freq_bins):
                    torch.manual_seed(2026)
                    cfg = build_model_config(
                        model_name,
                        (2, spatial_dim, freq_bins),
                        base_channels=16,
                        dropout=0.0,
                    )
                    model = build_model(model_name, cfg)
                    param_count = sum(p.numel() for p in model.parameters())
                    param_counts_by_f.append(param_count)
                    self.assertLessEqual(param_count, 180_000)

                    if expected_cls_name == "ComplexFreqConformerLD":
                        self.assertGreaterEqual(param_count, 135_000)
                        self.assertLessEqual(param_count, 175_000)
                        self.assertTrue(hasattr(model, "striation_gate"))
                        self.assertAlmostEqual(float(model.striation_gate.detach().item()), 0.0, places=9)

                    model.train()
                    x = torch.randn(4, 2, spatial_dim, freq_bins, requires_grad=True)
                    pred_plain = model(x)
                    self.assertEqual(tuple(pred_plain.shape), (4, 1))
                    self.assertTrue(bool(torch.isfinite(pred_plain).all()))

                    model.zero_grad(set_to_none=True)
                    x_aux = torch.randn(4, 2, spatial_dim, freq_bins, requires_grad=True)
                    pred_aux, aux = model.forward_with_aux(x_aux)
                    self.assertEqual(tuple(pred_aux.shape), (4, 1))
                    self.assertTrue(bool(torch.isfinite(pred_aux).all()))
                    self.assertIn("logits", aux)
                    self.assertIn("proj", aux)
                    y_norm = torch.tensor([[-1.1], [-0.3], [0.4], [1.2]], dtype=torch.float32)
                    y_km = torch.tensor([[0.9], [1.3], [1.7], [2.1]], dtype=torch.float32)
                    aux_loss = model.auxiliary_loss(aux, y_norm, y_km)
                    self.assertTrue(bool(torch.isfinite(aux_loss).all()))
                    total_loss = nn.functional.smooth_l1_loss(pred_aux, y_norm, beta=0.5) + aux_loss
                    total_loss.backward()
                    self.assertIsNotNone(x_aux.grad)
                    self.assertTrue(bool(torch.isfinite(x_aux.grad).all()))
                    for p_name, param in model.named_parameters():
                        if param.requires_grad:
                            self.assertIsNotNone(param.grad, f"Missing gradient on {model_name}.{p_name}")
                            self.assertTrue(
                                bool(torch.isfinite(param.grad).all()),
                                f"Nonfinite gradient on {model_name}.{p_name}",
                            )
                    self.assertFalse(any(k.startswith("_last") for k in model.__dict__))

            self.assertEqual(len(set(param_counts_by_f)), 1)

    def test_subsample_train_bundle_cli_resume_and_singleton_tail_guard(self):
        import json
        from scripts.network_training.neural.bindings import bindings_for
        from scripts.network_training.neural.cli import build_parser
        from scripts.network_training.neural.data import RbdRangeH5Dataset, periodic_blocked_split_bundle
        from scripts.network_training.neural.model import models_for

        parser = build_parser()
        rbd_model = models_for("RBD")[0]
        default_parsed = parser.parse_args(["train", "--method", "RBD", "--model", rbd_model, "--data", "test"])
        self.assertEqual(default_parsed.train_subsample_stride, 1)
        stride_parsed = parser.parse_args([
            "train", "--method", "RBD", "--model", rbd_model, "--data", "test",
            "--train-subsample-stride", "8",
        ])
        self.assertEqual(stride_parsed.train_subsample_stride, 8)
        for bad_cli_stride in ("0", "-1", "1.5", "abc"):
            with self.subTest(bad_cli_stride=bad_cli_stride), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args([
                    "train", "--method", "RBD", "--model", rbd_model, "--data", "test",
                    "--train-subsample-stride", bad_cli_stride,
                ])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h5_25 = root / "traj_25.h5"
            fixture(h5_25, "RBD")
            with h5py.File(h5_25, "r+") as handle:
                del handle["X"], handle["y_range_km"], handle["split/source_segment_idx"], handle["time/window_center_s"]
                x_vals = np.random.default_rng(2026).standard_normal((25, 3, 5, 2)).astype(np.float32)
                x_ds = handle.create_dataset("X", data=x_vals)
                x_ds.attrs["axis_order"] = "sample,element,frequency,real_imag"
                x_ds.attrs["storage_axis_order"] = "sample,element,frequency,real_imag"
                # Monotonic quadratic range profile so subsampled mean/std differ from full mean/std.
                t_vals = np.arange(25, dtype=np.float64)
                y_vals = 0.8 + 0.05 * t_vals + 0.002 * (t_vals ** 2)
                handle["y_range_km"] = y_vals
                handle["split/source_segment_idx"] = np.arange(25, dtype=np.int64) + 1
                handle["time/window_center_s"] = t_vals
                handle["time/window_start_s"] = t_vals - 0.5
                handle["time/window_stop_s"] = t_vals + 0.5

            base_bundle = periodic_blocked_split_bundle(
                RbdRangeH5Dataset,
                [h5_25],
                normalize_input=False,
                val_fraction=0.2,
                val_gap_s=1.0,
                split_mode="dataset_train_periodic_blocked_split",
            )
            try:
                for bad_stride in (0, -1, True, False, 1.5, "2"):
                    with self.subTest(bad_stride=bad_stride), self.assertRaises(ValueError):
                        subsample_train_bundle(base_bundle, bad_stride)  # type: ignore[arg-type]

                orig_train_idx = list(base_bundle.train_idx)
                orig_val_idx = list(base_bundle.val_idx)
                orig_r_min = float(base_bundle.train_labels.min().item())
                orig_r_max = float(base_bundle.train_labels.max().item())

                self.assertIs(subsample_train_bundle(base_bundle, 1), base_bundle)
                for stride in (1, 2, 4, 8):
                    with self.subTest(stride=stride):
                        sub = subsample_train_bundle(base_bundle, stride)
                        self.assertEqual(sub.val_idx, orig_val_idx)
                        self.assertIs(sub.val_dataset, base_bundle.val_dataset)
                        self.assertEqual(sub.train_idx[0], orig_train_idx[0])
                        self.assertEqual(sub.train_idx[-1], orig_train_idx[-1])
                        self.assertAlmostEqual(float(sub.train_labels.min().item()), orig_r_min, places=6)
                        self.assertAlmostEqual(float(sub.train_labels.max().item()), orig_r_max, places=6)
                        self.assertEqual(len(sub.train_dataset), len(sub.train_idx))
            finally:
                base_bundle.dataset.close()

            # Verify target_stats on subsampled labels, summary JSON, and resume stride mismatch rejection.
            bindings = bindings_for("RBD")
            out_s4 = root / "out_s4"
            args_s4 = argparse.Namespace(
                seed=2026,
                no_resume=True,
                resume_checkpoint=None,
                train_data=[str(h5_25)],
                val_data=None,
                data="traj25",
                no_input_norm=False,
                model="complex_cnn_range",
                val_fraction=0.2,
                val_split_mode="periodic_blocked",
                val_gap_s=1.0,
                train_subsample_stride=4,
                loss_space="normalized",
                batch_size=4,
                num_workers=0,
                device="cpu",
                base_channels=2,
                dropout=0.0,
                huber_beta=0.5,
                lr=1.0e-3,
                weight_decay=0.0,
                epochs=1,
                output_dir=out_s4,
            )
            with patch("scripts.network_training.neural.training.time_suffix", return_value="0101_000020"), patch("sys.stdout", io.StringIO()):
                summary_s4 = train(args_s4, bindings)
            self.assertEqual(summary_s4["train_subsample_stride"], 4)

            ckpt_s4_path = out_s4 / "complex_cnn_range/train_outputs/traj25_last_0101_000020.pt"
            summary_s4_path = out_s4 / "complex_cnn_range/train_outputs/traj25_summary_0101_000020.json"
            ckpt_s4 = torch.load(ckpt_s4_path, map_location="cpu", weights_only=True)
            saved_summary_s4 = json.loads(summary_s4_path.read_text(encoding="utf-8"))
            self.assertEqual(ckpt_s4["train_subsample_stride"], 4)
            self.assertEqual(saved_summary_s4["train_subsample_stride"], 4)

            ref_bundle = periodic_blocked_split_bundle(
                RbdRangeH5Dataset,
                [h5_25],
                normalize_input=True,
                val_fraction=0.2,
                val_gap_s=1.0,
                split_mode="explicit_train_data_periodic_blocked_split",
            )
            try:
                full_mean, full_std = target_stats(ref_bundle.train_labels)
                sub4 = subsample_train_bundle(ref_bundle, 4)
                exp_mean, exp_std = target_stats(sub4.train_labels)
                self.assertEqual(ckpt_s4["train_indices"], sub4.train_idx)
                self.assertEqual(ckpt_s4["val_indices"], ref_bundle.val_idx)
                self.assertAlmostEqual(ckpt_s4["target_mean_km"], exp_mean, places=6)
                self.assertAlmostEqual(ckpt_s4["target_std_km"], exp_std, places=6)
                self.assertNotAlmostEqual(ckpt_s4["target_mean_km"], full_mean, places=3)
                del full_std
            finally:
                ref_bundle.dataset.close()

            args_mismatch = argparse.Namespace(**{**vars(args_s4), "no_resume": False, "resume_checkpoint": ckpt_s4_path, "train_subsample_stride": 2})
            with self.assertRaisesRegex(ValueError, "train_subsample_stride"):
                train(args_mismatch, bindings)

            # Singleton tail-batch guard: train_count = 65 with batch_size = 64 sets drop_last = True
            # and trains BatchNorm2d/ComplexBatchNorm2d models in train() mode without B=1 crash.
            h5_train65 = root / "train_65.h5"
            h5_val8 = root / "val_8.h5"
            for p_h5, n_win in ((h5_train65, 65), (h5_val8, 8)):
                fixture(p_h5, "RBD")
                with h5py.File(p_h5, "r+") as handle:
                    del handle["X"], handle["y_range_km"], handle["split/source_segment_idx"], handle["time/window_center_s"]
                    del handle["array/depth_m"], handle["array/element_idx"]
                    x_vals = np.random.default_rng(42 + n_win).standard_normal((n_win, 21, 5, 2)).astype(np.float32)
                    x_ds = handle.create_dataset("X", data=x_vals)
                    x_ds.attrs["axis_order"] = "sample,element,frequency,real_imag"
                    x_ds.attrs["storage_axis_order"] = "sample,element,frequency,real_imag"
                    handle["array/depth_m"] = np.linspace(94.0, 212.0, 21)
                    handle["array/element_idx"] = np.arange(1, 22, dtype=np.int64)
                    handle["y_range_km"] = np.linspace(0.9, 2.2, n_win, dtype=np.float64)
                    handle["split/source_segment_idx"] = np.arange(1, n_win + 1, dtype=np.int64)
                    handle["time/window_center_s"] = np.arange(n_win, dtype=np.float64)
                    handle["time/window_start_s"] = np.arange(n_win, dtype=np.float64) - 0.5
                    handle["time/window_stop_s"] = np.arange(n_win, dtype=np.float64) + 0.5

            for bn_model in ("complex_cnn_range", "complex_freq_conformer_ld_range"):
                out_bn = root / f"out_{bn_model}"
                args_bn = argparse.Namespace(
                    seed=2026,
                    no_resume=True,
                    resume_checkpoint=None,
                    train_data=[str(h5_train65)],
                    val_data=[str(h5_val8)],
                    data="tail65",
                    no_input_norm=False,
                    model=bn_model,
                    val_fraction=0.25,
                    val_split_mode="periodic_blocked",
                    val_gap_s=0.0,
                    train_subsample_stride=1,
                    loss_space="normalized",
                    batch_size=64,
                    num_workers=0,
                    device="cpu",
                    base_channels=4,
                    dropout=0.0,
                    huber_beta=0.5,
                    lr=1.0e-3,
                    weight_decay=0.0,
                    epochs=1,
                    output_dir=out_bn,
                )
                with patch("scripts.network_training.neural.training.time_suffix", return_value="0101_000030"), patch("sys.stdout", io.StringIO()):
                    summary_bn = train(args_bn, bindings)
                self.assertEqual(summary_bn["train_sample_count"], 65)
                self.assertTrue(summary_bn["drop_last_singleton_tail"])
                self.assertIsNotNone(summary_bn["best_rmse_km"])

    def test_mtcl_net_lambda_cl_config_scaling_zero_and_rejections(self):
        from scripts.network_training.neural.model import build_model, build_model_config
        from scripts.network_training.neural.models.mtcl_net import MtclNet

        for method_model, spatial_dim in (
            ("mtcl_net_range", 3),
            ("scm_mtcl_net_range", 6),
        ):
            with self.subTest(model=method_model):
                cfg_default = build_model_config(
                    method_model,
                    (2, spatial_dim, 8),
                    base_channels=4,
                    dropout=0.0,
                )
                self.assertEqual(cfg_default.lambda_cl, 0.25)
                cfg_020 = build_model_config(
                    method_model,
                    (2, spatial_dim, 8),
                    base_channels=4,
                    dropout=0.0,
                    lambda_cl=0.20,
                )
                self.assertEqual(cfg_020.lambda_cl, 0.20)
                cfg_zero = build_model_config(
                    method_model,
                    (2, spatial_dim, 8),
                    base_channels=4,
                    dropout=0.0,
                    lambda_cl=0.0,
                )
                self.assertEqual(cfg_zero.lambda_cl, 0.0)

                torch.manual_seed(2026)
                m_025 = build_model(method_model, cfg_default)
                torch.manual_seed(2026)
                m_020 = build_model(method_model, cfg_020)
                torch.manual_seed(2026)
                m_000 = build_model(method_model, cfg_zero)
                self.assertEqual(m_025.lambda_cl, 0.25)
                self.assertEqual(m_020.lambda_cl, 0.20)
                self.assertEqual(m_000.lambda_cl, 0.0)

                torch.manual_seed(2027)
                x = torch.randn(4, 2, spatial_dim, 8)
                y_norm = torch.tensor([[-1.0], [-0.2], [0.3], [1.1]], dtype=torch.float32)
                y_km = torch.tensor([[0.9], [1.3], [1.8], [2.4]], dtype=torch.float32)
                m_025.train()
                m_020.train()
                m_000.train()
                _, aux_025 = m_025.forward_with_aux(x)
                _, aux_020 = m_020.forward_with_aux(x)
                pred_000, aux_000 = m_000.forward_with_aux(x)
                loss_025 = m_025.auxiliary_loss(aux_025, y_norm, y_km)
                loss_020 = m_020.auxiliary_loss(aux_020, y_norm, y_km)
                loss_000 = m_000.auxiliary_loss(aux_000, y_norm, y_km)
                self.assertGreater(float(loss_025.item()), 0.0)
                self.assertTrue(
                    torch.allclose(loss_020, loss_025 * (0.20 / 0.25), rtol=1.0e-5, atol=1.0e-6)
                )
                self.assertEqual(float(loss_000.item()), 0.0)

                m_000.zero_grad(set_to_none=True)
                (nn.functional.smooth_l1_loss(pred_000, y_norm, beta=0.5) + loss_000).backward()
                for p_name, param in m_000.named_parameters():
                    if param.requires_grad:
                        self.assertIsNotNone(param.grad, f"Missing gradient on {method_model}.{p_name}")
                        self.assertTrue(bool(torch.isfinite(param.grad).all()))

        for bad_lambda in (-0.01, -1, float("nan"), float("inf"), float("-inf"), True, False, "0.2", None):
            with self.subTest(bad_lambda=bad_lambda), self.assertRaises(ValueError):
                MtclNet(
                    SimpleNamespace(
                        input_elements=3,
                        input_freq_bins=8,
                        base_channels=4,
                        dropout=0.0,
                        lambda_cl=bad_lambda,
                    )
                )

    def test_complex_freq_conformer_ld_orthogonal_ablations_and_contracts(self):
        from scripts.network_training.neural.model import build_model, build_model_config
        from scripts.network_training.neural.models.complex_freq_conformer_ld import ComplexFreqConformerLD
        from scripts.network_training.neural.models.heads import mtcl_contrastive_loss

        for flag_name in (
            "use_striation_branch",
            "use_contrast_calibration",
            "use_hybrid_readout",
        ):
            for bad_val in (1, 0, None, "false", 0.5):
                with self.subTest(flag=flag_name, bad_val=bad_val), self.assertRaises(ValueError):
                    ComplexFreqConformerLD(
                        SimpleNamespace(
                            input_elements=3,
                            input_freq_bins=8,
                            base_channels=4,
                            dropout=0.0,
                            **{flag_name: bad_val},
                        )
                    )

        def _assert_all_grads_finite_and_non_none(model: nn.Module, label: str, spatial_dim: int) -> dict[str, torch.Tensor]:
            model.train()
            model.zero_grad(set_to_none=True)
            x_plain = torch.randn(4, 2, spatial_dim, 8)
            pred_plain = model(x_plain)
            self.assertEqual(tuple(pred_plain.shape), (4, 1))
            self.assertTrue(bool(torch.isfinite(pred_plain).all()))

            model.zero_grad(set_to_none=True)
            x_aux = torch.randn(4, 2, spatial_dim, 8, requires_grad=True)
            pred_aux, aux = model.forward_with_aux(x_aux)
            self.assertEqual(tuple(pred_aux.shape), (4, 1))
            self.assertTrue(bool(torch.isfinite(pred_aux).all()))
            y_norm = torch.tensor([[-1.1], [-0.3], [0.4], [1.2]], dtype=torch.float32)
            y_km = torch.tensor([[0.9], [1.3], [1.7], [2.1]], dtype=torch.float32)
            aux_loss = model.auxiliary_loss(aux, y_norm, y_km)
            self.assertTrue(bool(torch.isfinite(aux_loss).all()))
            (nn.functional.smooth_l1_loss(pred_aux, y_norm, beta=0.5) + aux_loss).backward()
            self.assertIsNotNone(x_aux.grad)
            self.assertTrue(bool(torch.isfinite(x_aux.grad).all()))
            for p_name, param in model.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad, f"Missing gradient on {label}.{p_name}")
                    self.assertTrue(
                        bool(torch.isfinite(param.grad).all()),
                        f"Nonfinite gradient on {label}.{p_name}",
                    )
            return aux

        for method, spatial_dim, model_name in (
            ("RBD", 21, "complex_freq_conformer_ld_range"),
            ("SCM", 231, "scm_complex_freq_conformer_ld_range"),
        ):
            with self.subTest(method=method, model=model_name):
                torch.manual_seed(2026)
                cfg_default = build_model_config(
                    model_name,
                    (2, spatial_dim, 8),
                    base_channels=8,
                    dropout=0.0,
                )
                m_default = build_model(model_name, cfg_default)
                default_params = sum(p.numel() for p in m_default.parameters())
                if method == "RBD":
                    self.assertEqual(m_default.kl_weight, 0.025)
                    self.assertEqual(m_default.lambda_cl, 0.08)
                else:
                    self.assertEqual(m_default.kl_weight, 0.15)
                    self.assertEqual(m_default.lambda_cl, 0.20)
                self.assertIsNotNone(m_default.linear_head)
                self.assertIsNotNone(m_default.striation_gate)

                # 1. Disable striation branch: no striation modules/gate, strictly fewer params, no pred_striation.
                cfg_no_str = build_model_config(
                    model_name,
                    (2, spatial_dim, 8),
                    base_channels=8,
                    dropout=0.0,
                    use_striation_branch=False,
                )
                m_no_str = build_model(model_name, cfg_no_str)
                self.assertIsNone(m_no_str.seq_proj)
                self.assertIsNone(m_no_str.conformer)
                self.assertIsNone(m_no_str.attn_pool)
                self.assertIsNone(m_no_str.striation_out)
                self.assertIsNone(m_no_str.striation_gate)
                no_str_params = sum(p.numel() for p in m_no_str.parameters())
                self.assertLess(no_str_params, default_params)
                aux_no_str = _assert_all_grads_finite_and_non_none(
                    m_no_str, f"{model_name}[no_striation]", spatial_dim
                )
                self.assertEqual(set(aux_no_str.keys()), {"logits", "proj", "coh_ind"})

                # 2. Disable contrast calibration: same parameter count, running_contrast untouched & unused in eval.
                cfg_no_cc = build_model_config(
                    model_name,
                    (2, spatial_dim, 8),
                    base_channels=8,
                    dropout=0.0,
                    use_contrast_calibration=False,
                )
                m_no_cc = build_model(model_name, cfg_no_cc)
                self.assertEqual(sum(p.numel() for p in m_no_cc.parameters()), default_params)
                m_no_cc.train()
                _ = m_no_cc(torch.randn(4, 2, spatial_dim, 8))
                self.assertAlmostEqual(float(m_no_cc.running_contrast.item()), 0.45, places=7)
                m_no_cc.eval()
                x_eval = torch.randn(4, 2, spatial_dim, 8)
                m_no_cc.running_contrast.fill_(0.05)
                out_low = m_no_cc(x_eval)
                m_no_cc.running_contrast.fill_(50.0)
                out_high = m_no_cc(x_eval)
                self.assertTrue(torch.equal(out_low, out_high))
                _assert_all_grads_finite_and_non_none(
                    m_no_cc, f"{model_name}[no_contrast_calibration]", spatial_dim
                )

                # 3. Disable hybrid readout: linear_head is None, RBD & SCM share kl_weight=0.15 and lambda_cl=0.20.
                cfg_no_hyb = build_model_config(
                    model_name,
                    (2, spatial_dim, 8),
                    base_channels=8,
                    dropout=0.0,
                    use_hybrid_readout=False,
                )
                m_no_hyb = build_model(model_name, cfg_no_hyb)
                self.assertIsNone(m_no_hyb.linear_head)
                self.assertEqual(default_params - sum(p.numel() for p in m_no_hyb.parameters()), 4 * 8 + 1)
                self.assertEqual(m_no_hyb.kl_weight, 0.15)
                self.assertEqual(m_no_hyb.lambda_cl, 0.20)
                aux_no_hyb = _assert_all_grads_finite_and_non_none(
                    m_no_hyb, f"{model_name}[no_hybrid_readout]", spatial_dim
                )
                m_no_hyb.train()
                y_norm = torch.tensor([[-1.1], [-0.3], [0.4], [1.2]], dtype=torch.float32)
                y_km = torch.tensor([[0.9], [1.3], [1.7], [2.1]], dtype=torch.float32)
                aux_zero_coh = {**aux_no_hyb, "coh_ind": torch.zeros_like(aux_no_hyb["coh_ind"])}
                actual_aux_loss = m_no_hyb.auxiliary_loss(aux_zero_coh, y_norm, y_km)
                expected_aux_loss = (
                    0.15 * m_no_hyb.head.kl_loss(aux_zero_coh["logits"], y_norm)
                    + 0.20 * mtcl_contrastive_loss(
                        aux_zero_coh["proj"], y_km, tau_r=0.08, tau_f=0.15, training=True
                    )
                    + 0.04 * nn.functional.smooth_l1_loss(
                        aux_zero_coh["pred_striation"],
                        y_norm.reshape_as(aux_zero_coh["pred_striation"]),
                        beta=0.5,
                    )
                )
                self.assertTrue(torch.allclose(actual_aux_loss, expected_aux_loss, rtol=1.0e-6, atol=1.0e-7))

                # 4. Disable all three simultaneously: valid predictions and no dead parameters.
                cfg_all_off = build_model_config(
                    model_name,
                    (2, spatial_dim, 8),
                    base_channels=8,
                    dropout=0.0,
                    use_striation_branch=False,
                    use_contrast_calibration=False,
                    use_hybrid_readout=False,
                )
                m_all_off = build_model(model_name, cfg_all_off)
                aux_all_off = _assert_all_grads_finite_and_non_none(
                    m_all_off, f"{model_name}[all_off]", spatial_dim
                )
                self.assertEqual(set(aux_all_off.keys()), {"logits", "proj", "coh_ind"})

    def test_legacy_checkpoint_deserialization_and_ablation_cli_resume_contracts(self):
        from scripts.network_training.neural.bindings import bindings_for
        from scripts.network_training.neural.cli import build_parser
        from scripts.network_training.neural.model import model_config_from_checkpoint

        # 1. Legacy checkpoint model_config dicts without ablation keys deserialize to historical defaults.
        for model_name, count_key, count_val in (
            ("mtcl_net_range", "input_elements", 21),
            ("scm_mtcl_net_range", "input_pairs", 231),
        ):
            _, cfg = model_config_from_checkpoint(
                {
                    "model_name": model_name,
                    "model_config": {
                        count_key: count_val,
                        "input_freq_bins": 23,
                        "base_channels": 16,
                        "dropout": 0.15,
                    },
                }
            )
            self.assertEqual(cfg.lambda_cl, 0.25)

        for model_name, count_key, count_val in (
            ("complex_freq_conformer_ld_range", "input_elements", 21),
            ("scm_complex_freq_conformer_ld_range", "input_pairs", 231),
        ):
            _, cfg = model_config_from_checkpoint(
                {
                    "model_name": model_name,
                    "model_config": {
                        count_key: count_val,
                        "input_freq_bins": 23,
                        "base_channels": 16,
                        "dropout": 0.15,
                    },
                }
            )
            self.assertIs(cfg.use_striation_branch, True)
            self.assertIs(cfg.use_contrast_calibration, True)
            self.assertIs(cfg.use_hybrid_readout, True)

        for model_name, count_key, count_val in (
            ("complex_bridge_proto_net_range", "input_elements", 21),
            ("scm_complex_bridge_proto_net_range", "input_pairs", 231),
        ):
            _, cfg = model_config_from_checkpoint(
                {
                    "model_name": model_name,
                    "model_config": {
                        count_key: count_val,
                        "input_freq_bins": 23,
                        "base_channels": 16,
                        "dropout": 0.15,
                    },
                }
            )
            self.assertIs(cfg.use_radial_clean, True)
            self.assertIs(cfg.use_striation_product, True)
            self.assertIs(cfg.use_hybrid_ld_readout, True)
            self.assertIs(cfg.use_batch_renorm, True)

        # 2. CLI parsing and rejection on train vs predict subcommands.
        parser = build_parser()
        default_cli = parser.parse_args(
            ["train", "--method", "SCM", "--model", "scm_complex_freq_conformer_ld_range", "--data", "test"]
        )
        self.assertIsNone(default_cli.mtcl_lambda_cl)
        self.assertIs(default_cli.no_striation_branch, False)
        self.assertIs(default_cli.no_contrast_calibration, False)
        self.assertIs(default_cli.no_hybrid_readout, False)

        ablation_cli = parser.parse_args(
            [
                "train",
                "--method",
                "SCM",
                "--model",
                "scm_complex_freq_conformer_ld_range",
                "--data",
                "test",
                "--mtcl-lambda-cl",
                "0.2",
                "--no-striation-branch",
                "--no-contrast-calibration",
                "--no-hybrid-readout",
            ]
        )
        self.assertAlmostEqual(ablation_cli.mtcl_lambda_cl, 0.2, places=7)
        self.assertIs(ablation_cli.no_striation_branch, True)
        self.assertIs(ablation_cli.no_contrast_calibration, True)
        self.assertIs(ablation_cli.no_hybrid_readout, True)

        zero_cli = parser.parse_args(
            ["train", "--method", "SCM", "--model", "scm_mtcl_net_range", "--data", "test", "--mtcl-lambda-cl", "0"]
        )
        self.assertEqual(zero_cli.mtcl_lambda_cl, 0.0)

        for bad_train_extra in (
            ["--mtcl-lambda-cl", "-0.1"],
            ["--mtcl-lambda-cl", "nan"],
            ["--mtcl-lambda-cl", "inf"],
            ["--mtcl-lambda-cl", "abc"],
        ):
            with self.subTest(bad_train_extra=bad_train_extra), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(
                    ["train", "--method", "SCM", "--model", "scm_mtcl_net_range", "--data", "test", *bad_train_extra]
                )

        for disallowed_predict_flag in (
            ["--mtcl-lambda-cl", "0.2"],
            ["--no-striation-branch"],
            ["--no-contrast-calibration"],
            ["--no-hybrid-readout"],
            ["--no-bproto-radial-clean"],
            ["--no-bproto-striation-product"],
            ["--no-bproto-hybrid-ld-readout"],
            ["--no-bproto-batch-renorm"],
        ):
            with self.subTest(disallowed_predict_flag=disallowed_predict_flag), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(
                    [
                        "predict",
                        "--method",
                        "SCM",
                        "--model",
                        "scm_complex_freq_conformer_ld_range",
                        "--data",
                        "test",
                        *disallowed_predict_flag,
                    ]
                )

        # 3. Resume ablation mismatch rejection and matching resume acceptance in train().
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h5_path = root / "ablation_6.h5"
            fixture(h5_path, "RBD")
            with h5py.File(h5_path, "r+") as handle:
                del handle["X"], handle["y_range_km"], handle["split/source_segment_idx"], handle["time/window_center_s"]
                del handle["frequency/freq_hz"]
                x_vals = np.random.default_rng(2026).standard_normal((6, 3, 8, 2)).astype(np.float32)
                x_ds = handle.create_dataset("X", data=x_vals)
                x_ds.attrs["axis_order"] = "sample,element,frequency,real_imag"
                x_ds.attrs["storage_axis_order"] = "sample,element,frequency,real_imag"
                handle["frequency/freq_hz"] = np.arange(8, dtype=np.float64) * 10.0 + 50.0
                handle["y_range_km"] = np.linspace(0.9, 2.4, 6, dtype=np.float64)
                handle["split/source_segment_idx"] = np.arange(1, 7, dtype=np.int64)
                handle["time/window_center_s"] = np.arange(6, dtype=np.float64) * 5.0

            bindings = bindings_for("RBD")
            base_train_kwargs = dict(
                seed=2026,
                no_resume=True,
                resume_checkpoint=None,
                train_data=[str(h5_path)],
                val_data=None,
                data="abl6",
                no_input_norm=False,
                val_fraction=1 / 3,
                val_split_mode="blocked",
                val_gap_s=0.0,
                train_subsample_stride=1,
                loss_space="normalized",
                batch_size=4,
                num_workers=0,
                device="cpu",
                dropout=0.0,
                huber_beta=0.5,
                lr=1.0e-3,
                weight_decay=0.0,
                epochs=1,
            )

            for bad_lambda_arg in (-0.1, float("nan"), float("inf"), True):
                bad_args = argparse.Namespace(
                    **base_train_kwargs,
                    model="mtcl_net_range",
                    base_channels=2,
                    output_dir=root / "bad_mtcl",
                    mtcl_lambda_cl=bad_lambda_arg,
                )
                with self.subTest(bad_lambda_arg=bad_lambda_arg), self.assertRaises(ValueError):
                    train(bad_args, bindings)

            out_mtcl = root / "out_mtcl"
            args_mtcl = argparse.Namespace(
                **base_train_kwargs,
                model="mtcl_net_range",
                base_channels=2,
                output_dir=out_mtcl,
                mtcl_lambda_cl=0.20,
            )
            with patch("scripts.network_training.neural.training.time_suffix", return_value="0101_000040"), patch("sys.stdout", io.StringIO()):
                summary_mtcl = train(args_mtcl, bindings)
            self.assertEqual(summary_mtcl["model_config"]["lambda_cl"], 0.20)
            mtcl_last = out_mtcl / "mtcl_net_range/train_outputs/abl6_last_0101_000040.pt"

            for mismatched_lambda in (None, 0.25):
                mismatch_mtcl_args = argparse.Namespace(
                    **{
                        **vars(args_mtcl),
                        "no_resume": False,
                        "resume_checkpoint": mtcl_last,
                        "mtcl_lambda_cl": mismatched_lambda,
                    }
                )
                with self.subTest(mismatched_lambda=mismatched_lambda), self.assertRaisesRegex(
                    ValueError, "Resume model ablation configuration differs from checkpoint"
                ):
                    train(mismatch_mtcl_args, bindings)

            match_mtcl_args = argparse.Namespace(
                **{
                    **vars(args_mtcl),
                    "no_resume": False,
                    "resume_checkpoint": mtcl_last,
                    "mtcl_lambda_cl": 0.20,
                }
            )
            with patch("scripts.network_training.neural.training.time_suffix", return_value="0101_000041"), patch("sys.stdout", io.StringIO()):
                resumed_mtcl = train(match_mtcl_args, bindings)
            self.assertEqual(resumed_mtcl["end_epoch"], 2)

            out_conf = root / "out_conf"
            args_conf = argparse.Namespace(
                **base_train_kwargs,
                model="complex_freq_conformer_ld_range",
                base_channels=4,
                output_dir=out_conf,
                no_striation_branch=True,
                no_contrast_calibration=False,
                no_hybrid_readout=True,
            )
            with patch("scripts.network_training.neural.training.time_suffix", return_value="0101_000050"), patch("sys.stdout", io.StringIO()):
                summary_conf = train(args_conf, bindings)
            self.assertEqual(
                summary_conf["model_config"],
                {
                    "input_elements": 3,
                    "input_freq_bins": 8,
                    "base_channels": 4,
                    "dropout": 0.0,
                    "use_striation_branch": False,
                    "use_contrast_calibration": True,
                    "use_hybrid_readout": False,
                },
            )
            conf_last = out_conf / "complex_freq_conformer_ld_range/train_outputs/abl6_last_0101_000050.pt"

            for bad_flags in (
                {"no_striation_branch": False, "no_contrast_calibration": False, "no_hybrid_readout": True},
                {"no_striation_branch": True, "no_contrast_calibration": True, "no_hybrid_readout": True},
                {"no_striation_branch": True, "no_contrast_calibration": False, "no_hybrid_readout": False},
            ):
                mismatch_conf_args = argparse.Namespace(
                    **{
                        **vars(args_conf),
                        "no_resume": False,
                        "resume_checkpoint": conf_last,
                        **bad_flags,
                    }
                )
                with self.subTest(bad_flags=bad_flags), self.assertRaisesRegex(
                    ValueError, "Resume model ablation configuration differs from checkpoint"
                ):
                    train(mismatch_conf_args, bindings)

            match_conf_args = argparse.Namespace(
                **{
                    **vars(args_conf),
                    "no_resume": False,
                    "resume_checkpoint": conf_last,
                }
            )
            with patch("scripts.network_training.neural.training.time_suffix", return_value="0101_000051"), patch("sys.stdout", io.StringIO()):
                resumed_conf = train(match_conf_args, bindings)
            self.assertEqual(resumed_conf["end_epoch"], 2)

            out_bproto = root / "out_bproto"
            args_bproto = argparse.Namespace(
                **base_train_kwargs,
                model="complex_bridge_proto_net_range",
                base_channels=4,
                output_dir=out_bproto,
                no_bproto_radial_clean=True,
                no_bproto_striation_product=False,
                no_bproto_hybrid_ld_readout=True,
                no_bproto_batch_renorm=False,
            )
            with patch("scripts.network_training.neural.training.time_suffix", return_value="0101_000060"), patch("sys.stdout", io.StringIO()):
                summary_bproto = train(args_bproto, bindings)
            self.assertEqual(
                summary_bproto["model_config"],
                {
                    "input_elements": 3,
                    "input_freq_bins": 8,
                    "base_channels": 4,
                    "dropout": 0.0,
                    "use_radial_clean": False,
                    "use_striation_product": True,
                    "use_hybrid_ld_readout": False,
                    "use_batch_renorm": True,
                },
            )
            bproto_last = out_bproto / "complex_bridge_proto_net_range/train_outputs/abl6_last_0101_000060.pt"

            for bad_bproto_flags in (
                {"no_bproto_radial_clean": False},
                {"no_bproto_striation_product": True},
                {"no_bproto_hybrid_ld_readout": False},
                {"no_bproto_batch_renorm": True},
            ):
                mismatch_bproto_args = argparse.Namespace(
                    **{
                        **vars(args_bproto),
                        "no_resume": False,
                        "resume_checkpoint": bproto_last,
                        **bad_bproto_flags,
                    }
                )
                with self.subTest(bad_bproto_flags=bad_bproto_flags), self.assertRaisesRegex(
                    ValueError, "Resume model ablation configuration differs from checkpoint"
                ):
                    train(mismatch_bproto_args, bindings)

            match_bproto_args = argparse.Namespace(
                **{
                    **vars(args_bproto),
                    "no_resume": False,
                    "resume_checkpoint": bproto_last,
                }
            )
            with patch("scripts.network_training.neural.training.time_suffix", return_value="0101_000061"), patch("sys.stdout", io.StringIO()):
                resumed_bproto = train(match_bproto_args, bindings)
            self.assertEqual(resumed_bproto["end_epoch"], 2)


if __name__ == "__main__":
    unittest.main()
