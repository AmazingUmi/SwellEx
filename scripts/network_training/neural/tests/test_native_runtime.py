"""Native-input and complete-objective integration contracts, run on haiqin only."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from scripts.network_training.neural.native_data import AcaNativeDataset, IndexedScmDataset
from scripts.network_training.neural.tests.test_network_contracts import fixture
from scripts.network_training.neural.training_utils import run_epoch


def native_fixture(path, *, fs_hz=1500., frames=16):
    fixture(path, "SCM")
    with h5py.File(path, "a") as handle:
        group = handle.create_group("aca")
        group["log_mel"] = np.ones((4, 4, 64, frames), dtype=np.float32)
        group["gcc_phat"] = np.ones((4, 6, 129, frames), dtype=np.float32)
        group.attrs["feature_metadata_json"] = json.dumps({
            "feature_version": "aca-native-adaptation-v1", "source": "raw_audio",
            "fs_hz": fs_hz, "element_indices_zero_based": [0, 1, 2, 3],
            "n_mels": 64, "gcc_max_lag": 64,
            "frame_start_samples": list(range(frames)),
        })


class DictDataset(Dataset):
    def __init__(self, labels):
        self.labels = torch.tensor(labels, dtype=torch.float32).reshape(-1, 1)
        self.input_shape = (2, 1, 1)
        self.input_signature = {"method": "SCM", "input_shape": [2, 1, 1]}
        self.native_input_signature = {"kind": "fixture", "frame_hop": 16}
        self.source_segment_idx = list(range(1, len(labels) + 1))
        self.window_center_s = list(map(float, range(len(labels))))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {"features": torch.tensor([[[float(index)]], [[1.]]]),
                "sample_id": torch.tensor(index)}, self.labels[index]


class NativeRuntimeTests(unittest.TestCase):
    def test_native_sidecar_required_and_metadata_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.h5", Path(tmp) / "b.h5"
            fixture(a, "SCM")
            with self.assertRaisesRegex(ValueError, "native /aca"):
                AcaNativeDataset([a], normalize_input=False)
            native_fixture(a)
            with self.assertRaisesRegex(ValueError, "normalization"):
                AcaNativeDataset([a], normalize_input=True)
            native_fixture(b, fs_hz=1501.)
            with self.assertRaisesRegex(ValueError, "native.*differ"):
                AcaNativeDataset([a, b], normalize_input=False)
            from scripts.network_training.neural.data import fixed_split_bundle
            with self.assertRaisesRegex(ValueError, "native input representation"):
                fixed_split_bundle(AcaNativeDataset, [a], [b], normalize_input=False, split_mode="fixed")
            # Equal physical SCM axes and tensor shapes are insufficient evidence
            # of equal native feature extraction.
            dataset = AcaNativeDataset([a], normalize_input=False)
            try:
                features, label = dataset[1]
                self.assertEqual(set(features), {"log_mel", "gcc_phat"})
                self.assertEqual(tuple(features["log_mel"].shape), (4, 64, 16))
                self.assertEqual(tuple(features["gcc_phat"].shape), (6, 129, 16))
                self.assertEqual(tuple(label.shape), (1,))
            finally:
                dataset.close()
            with h5py.File(a, "r+") as handle:
                handle["aca/log_mel"][0, 0, 0, 0] = np.nan
            dataset = AcaNativeDataset([a], normalize_input=False)
            try:
                with self.assertRaisesRegex(ValueError, "[Nn]onfinite"):
                    dataset[0]
            finally:
                dataset.close()

    def test_ld_sample_ids_are_stable_across_hdf5_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("a.h5", "b.h5")]
            for path in paths:
                fixture(path, "SCM")
            dataset = IndexedScmDataset(paths, normalize_input=False)
            try:
                for index in (0, 3, 4, 7):
                    value, _ = dataset[index]
                    self.assertEqual(int(value["sample_id"]), index)
                    self.assertEqual(tuple(value["features"].shape), dataset.input_shape)
            finally:
                dataset.close()

    def test_ld_validation_cannot_update_training_targets_or_accept_holdout_ids(self):
        from scripts.network_training.neural.paper_models.configs import LabelDistributionConfig
        from scripts.network_training.neural.paper_models.ld import LabelDistributionCNN
        model = LabelDistributionCNN(LabelDistributionConfig(10, 2, base_channels=4,
                                     hidden_features=8, num_classes=5, dropout=0.))
        labels = torch.tensor([[1.], [2.], [3.]])
        model.configure_training(labels, 2., 1., train_indices=[2, 5, 9])
        features = torch.randn(3, 2, 10, 2)
        _, aux = model.forward_with_aux({"features": features, "sample_id": torch.tensor([2, 5, 9])})
        model.compute_loss(aux, labels - 2., labels)
        model.on_epoch_end()
        before = copy.deepcopy(model.get_extra_state())
        grid = model.range_grid_km.clone()
        model.eval()
        held_out = torch.tensor([[100.], [200.], [300.]])
        pred, aux = model.forward_with_aux({"features": features, "sample_id": torch.tensor([20, 21, 22])})
        loss = model.compute_loss(aux, held_out - 2., held_out)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertFalse(pred.requires_grad)  # Physical readout remains argmax.
        self.assertTrue(torch.equal(grid, model.range_grid_km))
        for key, value in before["label_state"].items():
            actual = model.get_extra_state()["label_state"][key]
            self.assertTrue(torch.equal(value, actual) if torch.is_tensor(value) else value == actual, key)
        model.train()
        with self.assertRaisesRegex(ValueError, "outside the training partition"):
            model.compute_loss(aux, held_out - 2., held_out)

    def test_complete_objective_replaces_regression_and_preserves_legacy_auxiliary_loss(self):
        class Complete(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(1.))

            def forward_with_aux(self, x):
                value = self.weight * x["features"]
                return value.detach(), {"value": value}

            def compute_loss(self, aux, y_norm, y_km):
                return (aux["value"] - y_km).square().mean()

            def auxiliary_loss(self, *args):
                raise AssertionError("complete objectives must not add the old auxiliary objective")

        class RejectRegression(nn.Module):
            def forward(self, *args):
                raise AssertionError("complete objectives must not invoke SmoothL1")

        data = [({"features": torch.tensor([1.]), "sample_id": torch.tensor(7)}, torch.tensor([3.]))]
        model = Complete()
        metrics = run_epoch(model, DataLoader(data), RejectRegression(), torch.device("cpu"),
                            0., 1., optimizer=torch.optim.SGD(model.parameters(), lr=.1))
        self.assertAlmostEqual(metrics["loss"], 4.)
        self.assertAlmostEqual(float(model.weight), 1.4, places=6)

        class Legacy(nn.Module):
            def forward_with_aux(self, x):
                return x, {"x": x}

            def auxiliary_loss(self, aux, y_norm, y_km):
                return aux["x"].sum() * 0 + 2.

        loader = DataLoader(TensorDataset(torch.tensor([[1.]]), torch.tensor([[3.]])))
        metrics = run_epoch(Legacy(), loader, nn.SmoothL1Loss(beta=1.), torch.device("cpu"), 0., 1.)
        self.assertAlmostEqual(metrics["loss"], 3.5)
        plain = run_epoch(nn.Identity(), loader, nn.SmoothL1Loss(beta=1.), torch.device("cpu"), 0., 1.)
        self.assertAlmostEqual(plain["loss"], 1.5)

    def test_train_initializes_only_fit_labels_epoch_hook_and_predict_restores_without_fitting(self):
        from scripts.network_training.neural.training import train
        from scripts.network_training.neural.prediction import predict

        @dataclass
        class Config:
            input_pairs: int = 1
            input_freq_bins: int = 1

        events = []
        initialized = []
        models = []

        class Classifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(2, 2)
                self.register_buffer("support", torch.zeros(2))
                self.register_buffer("mean", torch.tensor(0.))
                self.register_buffer("std", torch.tensor(1.))
                models.append(self)

            def configure_training(self, labels, mean, std, train_indices=None):
                initialized.append((labels.clone(), mean, std, list(train_indices)))
                self.support.copy_(torch.tensor([float(labels.min()), float(labels.max())]))
                self.mean.fill_(mean)
                self.std.fill_(std)

            def forward_with_aux(self, x):
                logits = self.linear(x["features"].flatten(1))
                pred = self.support[logits.argmax(-1)].unsqueeze(1)
                return (pred - self.mean) / self.std, {"logits": logits}

            def compute_loss(self, aux, y_norm, y_km):
                events.append("fit" if self.training else "validation")
                target = (y_km.reshape(-1) > self.mean).long()
                return nn.functional.cross_entropy(aux["logits"], target)

            def on_epoch_end(self):
                events.append("epoch_end")

            def forward(self, x):
                return self.forward_with_aux(x)[0]

        fit, holdout = DictDataset([1., 2., 3., 4.]), DictDataset([100., 200.])
        def bundle(*args, **kwargs):
            return SimpleNamespace(dataset=fit, train_dataset=fit, val_dataset=holdout,
                                   train_idx=[0, 1, 2, 3], val_idx=[0, 1], train_labels=fit.labels,
                                   input_shape=fit.input_shape, input_signature=fit.input_signature,
                                   split_mode=kwargs["split_mode"])
        model_api = SimpleNamespace(build_model_config=lambda *a, **kw: Config(),
                                    build_model=lambda *a: Classifier(),
                                    serialize_model_config=asdict,
                                    model_config_from_checkpoint=lambda ck: (ck["model_name"], Config(**ck["model_config"])),
                                    model_uses_dataset_input_norm=lambda name: False)
        bindings = SimpleNamespace(method="SCM", model=model_api,
                                   data=SimpleNamespace(fixed_split_bundle=bundle),
                                   dataset_class=lambda *a, **kw: holdout,
                                   check_config_shape=lambda *a: None)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = argparse.Namespace(seed=2026, no_resume=True, resume_checkpoint=None,
                                      train_data=["fit.h5"], val_data=["holdout.h5"], data="native",
                                      no_input_norm=False, model="fixture_classifier", val_fraction=.25,
                                      loss_space="km", batch_size=4, num_workers=0, device="cpu",
                                      base_channels=1, dropout=0., huber_beta=.5, lr=.01,
                                      weight_decay=0., epochs=1, output_dir=root)
            with patch("scripts.network_training.neural.training.resolve_h5_paths", return_value=[root / "data.h5"]), patch("scripts.network_training.neural.training.time_suffix", return_value="0101_010101"), patch("sys.stdout", io.StringIO()):
                train(args, bindings)
            self.assertEqual(len(initialized), 1)
            self.assertTrue(torch.equal(initialized[0][0], fit.labels))
            self.assertEqual(initialized[0][3], [0, 1, 2, 3])
            self.assertEqual(events, ["fit", "epoch_end", "validation"])
            self.assertTrue(torch.equal(models[0].support, torch.tensor([1., 4.])))
            path = root / "fixture_classifier/train_outputs/native_last_0101_010101.pt"
            checkpoint = torch.load(path, map_location="cpu")
            self.assertEqual(checkpoint["native_input_signature"], fit.native_input_signature)
            pred_args = argparse.Namespace(batch_size=2, num_workers=0, print_first=0, data="native",
                                           output_dir=root, model="fixture_classifier", checkpoint=path,
                                           device="cpu", predictions_csv=None, plot_path=None, no_plot=True)
            with patch("scripts.network_training.neural.prediction.resolve_h5_paths", return_value=[]), patch("scripts.network_training.neural.prediction.write_predictions_csv") as write_csv, patch("sys.stdout", io.StringIO()):
                predict(pred_args, bindings)
                rows = write_csv.call_args.args[0]
                self.assertEqual(len(rows), 2)
                self.assertEqual([row[4] for row in rows], [100., 200.])
                self.assertTrue(all(1. <= row[3] <= 4. for row in rows))
                # Identical SCM axes cannot override a different native representation.
                holdout.native_input_signature = {"kind": "fixture", "frame_hop": 17}
                with self.assertRaisesRegex(ValueError, "native input representation"):
                    predict(pred_args, bindings)
            self.assertEqual(len(initialized), 1)
            self.assertEqual(events, ["fit", "epoch_end", "validation"])
            self.assertTrue(torch.equal(models[1].support, models[0].support))


if __name__ == "__main__":
    unittest.main()
