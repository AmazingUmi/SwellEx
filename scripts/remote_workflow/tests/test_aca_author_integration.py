"""Exercise the opt-in historical ACA path on the frozen haiqin environment."""
from argparse import Namespace
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from scripts.data_processing.dataset_validation import inspect_h5
from scripts.data_processing.feature_math import segments
from scripts.data_processing.generation_config import normalize_config
from scripts.data_processing.generation_core import generate_method
from scripts.network_training.catalog import NEURAL_MODELS, resolve_selection
from scripts.network_training.neural import model, prediction
from scripts.network_training.neural.bindings import bindings_for
from scripts.network_training.neural.checkpoints import CHECKPOINT_VERSION
from scripts.network_training.neural.native_data import AcaAuthorNativeDataset, AcaNativeDataset, dataset_class_for_model


MODEL_NAME = "scm_aca_author_range"


class AcaAuthorIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.signal = np.random.default_rng(93).normal(size=(21, 7500))
        inputs = {"signal": cls.signal, "depths": np.linspace(94, 212, 21),
                  "range_times": np.array([0., 5.]), "ranges": np.array([2., 1.]),
                  "range_path": "synthetic", "ctd_path": None, "input_files": []}
        windows = segments(cls.signal, 1500, 1., 1., 0., 4., inputs["range_times"], inputs["ranges"])
        cls.configs, cls.products = {}, {}
        for name, supplemental in (("compact", ["aca"]), ("both", ["aca", "aca_author"])):
            config = normalize_config({"dataset": {"segment_end_s": 4., "signal_centering": "none",
                                                   "supplemental_features": supplemental}},
                                      cls.root, methods=("SCM",))
            cls.configs[name] = config
            cls.products[name] = generate_method("SCM", config, inputs, windows, cls.root)
        cls.train = Path(cls.products["both"]["train_file"])
        cls.test = Path(cls.products["both"]["test_file"])

    def test_explicit_registry_and_recipe_rejections(self):
        self.assertEqual(resolve_selection("SCM", "ACA_Author")["model"], MODEL_NAME)
        self.assertEqual(len(NEURAL_MODELS), 10)
        self.assertNotIn("ACA_Author", NEURAL_MODELS)
        self.assertFalse(model.model_uses_dataset_input_norm(MODEL_NAME))
        self.assertIs(dataset_class_for_model(MODEL_NAME, None), AcaAuthorNativeDataset)
        self.assertIs(dataset_class_for_model("scm_aca_paper_range", None), AcaNativeDataset)
        with self.assertRaisesRegex(ValueError, "requires SCM"):
            resolve_selection("RBD", "ACA_Author")
        recipe = {"supplemental_features": ["aca_author"], "signal_centering": "none"}
        for bad in ({"fs": 3000}, {"segment_duration_s": 9.0}, {"signal_centering": "per_window"}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "aca_author"):
                normalize_config({"dataset": recipe | bad}, self.root, methods=("SCM",))
        with self.assertRaisesRegex(ValueError, "aca_author"):
            normalize_config({"dataset": recipe, "scm": {"num_snapshots_per_segment": 9}},
                             self.root, methods=("SCM",))
        with self.assertRaisesRegex(ValueError, "SCM-only"):
            normalize_config({"dataset": recipe}, self.root, methods=("RBD",))

    def test_generated_shapes_signatures_and_legacy_bytes(self):
        for kind in ("train", "test"):
            file = self.products["both"][kind + "_file"]
            _, details = inspect_h5(Path(file), "SCM", self.configs["both"])
            self.assertEqual(details["supplemental_features"]["aca_author"]["version"], "aca-author-history-v1")
            with h5py.File(file) as h, h5py.File(self.products["compact"][kind + "_file"]) as old:
                for key in ("X", "y_range_km", "aca/log_mel", "aca/gcc_phat"):
                    self.assertEqual(h[key][:].tobytes(), old[key][:].tobytes(), key)
        for path in (self.train, self.test):
            dataset = AcaAuthorNativeDataset([path], normalize_input=False)
            self.addCleanup(dataset.close)
            features, _ = dataset[0]
            self.assertEqual(tuple(features["log_mel"].shape), (21, 75, 64))
            self.assertEqual(tuple(features["gcc_phat"].shape), (210, 75, 64))
            self.assertEqual(dataset.native_input_signature["record_centering"], "none")
        with self.assertRaisesRegex(ValueError, "/aca_author"):
            AcaAuthorNativeDataset([Path(self.products["compact"]["train_file"])], normalize_input=False)

    def test_validator_and_loader_reject_bad_native_contract(self):
        cases = ("axis", "transposed", "version", "four_channels", "window")
        with tempfile.TemporaryDirectory() as name:
            for case in cases:
                with self.subTest(case=case):
                    altered = Path(name) / self.test.name
                    shutil.copyfile(self.test, altered)
                    with h5py.File(altered, "r+") as handle:
                        group = handle["aca_author"]
                        if case == "axis":
                            group["log_mel"].attrs["axis_order"] = "sample,element,mel,frame"
                        elif case in {"transposed", "four_channels"}:
                            value = group["log_mel"][:]
                            del group["log_mel"]
                            group["log_mel"] = value.swapaxes(2, 3) if case == "transposed" else value[:, :4]
                        elif case == "version":
                            metadata = json.loads(group.attrs["feature_metadata_json"])
                            metadata["feature_version"] = "aca-native-v1"
                            group.attrs["feature_metadata_json"] = json.dumps(metadata)
                        else:
                            handle["time/sample_stop_idx"][0, 0] += 1
                    with self.assertRaisesRegex(ValueError, "aca_author|Historical ACA"):
                        AcaAuthorNativeDataset([altered], normalize_input=False)
                    with self.assertRaisesRegex(ValueError, "aca_author|Historical ACA"):
                        inspect_h5(altered, "SCM", self.configs["both"])

    def test_checkpoint_requires_exact_physical_and_native_signatures(self):
        self.assertTrue(torch.cuda.is_available(), "ACA integration requires frozen haiqin CUDA")
        train = AcaAuthorNativeDataset([self.train], normalize_input=False)
        self.addCleanup(train.close)
        config = model.build_model_config(MODEL_NAME, train.input_shape)
        net = model.build_model(MODEL_NAME, config)
        net.configure_training(train.labels, 1.5, 0.5)
        checkpoint = {"checkpoint_version": CHECKPOINT_VERSION, "method": "SCM", "model_name": MODEL_NAME,
                      "dataset_name": "aca-author-fixture", "model_config": model.serialize_model_config(config),
                      "model_state": net.state_dict(), "input_signature": train.input_signature,
                      "native_input_signature": train.native_input_signature, "input_normalized_per_sample": False,
                      "target_mean_km": 1.5, "target_std_km": 0.5, "loss_space": "km", "huber_beta": 0.5}
        bindings = bindings_for("SCM")
        args = Namespace(batch_size=1, num_workers=0, print_first=0, data="aca-author-fixture",
                         output_dir=self.root, model=MODEL_NAME, checkpoint=self.root / "aca-author.pt",
                         device="cuda", predictions_csv=self.root / "aca-author.csv", no_plot=True)
        with patch.object(prediction, "dataset_test_glob", return_value=str(self.test)):
            torch.save(checkpoint, args.checkpoint)
            prediction.predict(args, bindings)
            self.assertEqual(len(list(self.root.glob("aca-author_*.csv"))), 1)
            bad_native = train.native_input_signature | {"feature_version": "wrong"}
            torch.save(checkpoint | {"native_input_signature": bad_native}, args.checkpoint)
            with self.assertRaisesRegex(ValueError, "native input representation differs"):
                prediction.predict(args, bindings)
            bad_physical = train.input_signature | {"frequency_hz": [0.] * train.input_shape[-1]}
            torch.save(checkpoint | {"input_signature": bad_physical}, args.checkpoint)
            with self.assertRaisesRegex(ValueError, "input signature mismatch"):
                prediction.predict(args, bindings)
