"""CUDA two-stage smoke using explicitly synthetic HDF5, never paper data."""
from __future__ import annotations

from copy import deepcopy
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from scripts.data_processing.input_contract import read_input_signature
from scripts.network_training.neural.paper_models.configs import LabelDistributionConfig, MtclPaperConfig
from scripts.network_training.neural.paper_models.ld import LabelDistributionCNN
from scripts.network_training.neural.paper_models.mtcl import MtclPaperNet
from scripts.network_training.neural.transfer import (
    Artifact, DataSource, OptimizerSpec, Partition, StageConfig, StageData, WarmStart,
    evaluate_ld_heldout, packed_scm_signature, train_stage,
)
from scripts.network_training.neural.transfer.contracts import sha256_file
from scripts.network_training.neural.transfer.runner import _epoch


def artifact(path):
    return Artifact(path, sha256_file(path))


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError("Transfer tests require haiqin CUDA, without CPU fallback.")

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.code = self._json("synthetic-source.json", {"purpose": "explicit synthetic CUDA fixture"})
        self.standard = self._bank("standard", "standard", [1, 2, 1.1, 1.8, 1.2, 1.6], 2026)
        self.perturbed = self._bank("perturbed", "perturbed", [1, 2, 1.1, 1.8, 1.2, 1.6], 2027)
        self.measured = self._bank("measured", None, [1.4, 1.1, 1.2, 1.6, 1.8, 1.7], 2028)
        self.target = StageData(self.measured, None, Partition((1, 4), None), Partition((0, 5), None))
        self.source_ld = StageData(self.standard, None, Partition((0, 1), None), Partition((4, 5), None))
        self.pair = self._json("pair.json", {
            "schema": "swellex-simulation-pair-manifest-v1", "pack": "base_pack", "status": "PASS",
            "scope": "synthetic schema fixture only", "coordinate_correspondence": "same row index",
            "standard": {"h5_sha256": self.standard.artifact.sha256},
            "perturbed": {"h5_sha256": self.perturbed.artifact.sha256},
            "input_signature": self.standard.input_signature,
            "coordinate_ids": [self._coord(i) for i in range(6)],
            "partition_groups": {"coordinate_group_ids": ["a", "a", "a", "a", "b", "b"]},
        })
        self.grid = tuple(torch.linspace(1.0, 2.0, 165).tolist())

    def _json(self, name, payload):
        path = self.root / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return artifact(path)

    @staticmethod
    def _coord(row):
        return hashlib.sha256(f"synthetic-coordinate-{row}".encode()).hexdigest()

    def _bank(self, name, role, ranges, seed, *, depths=(1, 2, 3), frequencies=(49, 64, 388), time_offset=0):
        path = self.root / (name + ".h5")
        count = len(ranges)
        rng = np.random.default_rng(seed)
        pressure = rng.standard_normal((count, 3, 3)) + 1j * rng.standard_normal((count, 3, 3))
        pressure /= np.linalg.norm(pressure, axis=1, keepdims=True)
        pairs = [(i, j) for j in range(3) for i in range(j + 1)]
        upper = np.stack([pressure[:, i] * pressure[:, j].conj() for i, j in pairs], axis=1)
        features = np.stack((upper.real, upper.imag), axis=-1).astype(np.float32)
        with h5py.File(path, "x") as h5:
            def put(key, values):
                h5.create_dataset(key, data=np.asarray(values).reshape(-1, 1))
            x = h5.create_dataset("X", data=features)
            order = "sample,pair,frequency,real_imag"
            x.attrs.update(axis_order=order, storage_axis_order=order)
            put("array/depth_m", depths)
            put("array/element_idx", [1, 2, 3])
            put("frequency/freq_hz", frequencies)
            put("pair/numerator_element_idx", [i + 1 for i, _ in pairs])
            put("pair/denominator_element_idx", [j + 1 for _, j in pairs])
            put("y_range_km", ranges)
            if role is None:
                starts = np.arange(count, dtype=np.float64) + time_offset
                put("time/window_start_s", starts)
                put("time/window_center_s", starts + .5)
                put("time/window_stop_s", starts + 1)
            else:
                h5.attrs.update(schema="swellex-simulation-bank-v1", pack="base_pack", method="SCM",
                                domain_id=name, domain_role=role, environment_id=name, plan_sha256="e" * 64)
                x.attrs["normalization"] = "per-sample per-frequency pressure L2 then p p^H; K=1"
                put("source_depth_m", [10, 50, 20, 40, 15, 45])
                put("valid_sample", np.ones(count, dtype=np.uint8))
                texts = {"coordinate_id": [self._coord(i) for i in range(count)],
                         "domain_id": [name] * count, "split/group_id": ["a"] * 4 + ["b"] * 2,
                         "split/partition": ["train"] * 4 + ["validation"] * 2}
                for key, values in texts.items():
                    h5.create_dataset(key, data=np.asarray(values, dtype=object).reshape(-1, 1),
                                      dtype=h5py.string_dtype("utf-8"))
                h5.create_dataset("split/train_indices", data=np.arange(4, dtype=np.int64))
                h5.create_dataset("split/validation_indices", data=np.arange(4, 6, dtype=np.int64))
            signature = read_input_signature(h5, (2, 6, 3), "SCM")
        return DataSource(artifact(path), signature, packed_scm_signature())

    def _config(self, name, model, *, stage, epochs=2):
        source = stage == "simulation_pretrain"
        is_ld = isinstance(model, LabelDistributionConfig)
        return StageConfig(
            run_id=name, stage=stage, purpose="synthetic transfer contract validation",
            code_manifest=self.code, model=model, seed=2026 if source else 2029, device_index=0,
            epochs=epochs, train_batch_size=2, validation_batch_size=2, shuffle_training=False,
            select_by="loss", optimizer=OptimizerSpec("Adam", {
                "lr": 1e-3 if source else 2e-4, "betas": (0.9, 0.999),
                "eps": 1e-8, "weight_decay": 0.0, "amsgrad": False,
            }),
            gradient_clip_norm=None, class_grid_km=self.grid if is_ld else None,
            target_head="S" if not source and not is_ld else None,
            perturbation_manifest=self.pair if source and not is_ld else None,
        )

    def _warm(self, result, source_id, *, paired=False, approved=()):
        return WarmStart(
            artifact(result.checkpoint), artifact(result.manifest), source_id, self.standard.artifact.sha256,
            self.perturbed.artifact.sha256 if paired else None, self.pair.sha256 if paired else None,
            self.standard.input_signature, self.standard.native_input_signature, approved,
        )

    @staticmethod
    def _load(result):
        return torch.load(result.checkpoint, map_location="cpu", weights_only=True), json.loads(result.manifest.read_bytes())

    def test_ld_two_stage_preserves_source_grid_and_resets_measured_state(self):
        model = LabelDistributionConfig(6, 3)
        source_config = self._config("ld-source", model, stage="simulation_pretrain")
        source_result = train_stage(data=self.source_ld, config=source_config, output_dir=self.root / "source", warm_start=None)
        source, source_log = self._load(source_result)
        self.assertEqual(source["model_state"]["_extra_state"]["stage"], "simulation_pretrain")
        self.assertEqual(len(source_log["history"]), 2)
        warm = self._warm(source_result, "ld-source")
        target_config = self._config("ld-target", model, stage="finetune", epochs=1)

        actual_prepare = LabelDistributionCNN.prepare_stage
        actual_loss = LabelDistributionCNN.compute_loss
        loaded = {}
        validation_checks = []

        def verify_prepare(instance, stage, provenance):
            if stage == "finetune":
                for name, tensor in instance.named_parameters():
                    torch.testing.assert_close(tensor, source["model_state"][name], atol=0, rtol=0)
                loaded["ids"] = instance._label_state["ids"].tolist()
            return actual_prepare(instance, stage, provenance)

        def verify_val(instance, aux, y_norm, y_km):
            if instance.training:
                return actual_loss(instance, aux, y_norm, y_km)
            snapshot = deepcopy(instance._label_state)
            result = actual_loss(instance, aux, y_norm, y_km)
            for key, value in snapshot.items():
                torch.testing.assert_close(instance._label_state[key], value, atol=0, rtol=0)
            validation_checks.append(aux["sample_id"].tolist())
            return result

        with patch.object(LabelDistributionCNN, "prepare_stage", verify_prepare), patch.object(
            LabelDistributionCNN, "compute_loss", verify_val
        ):
            target_result = train_stage(data=self.target, config=target_config, output_dir=self.root / "target", warm_start=warm)
        target, report = self._load(target_result)
        self.assertEqual(loaded["ids"], [0, 1])
        self.assertEqual(validation_checks, [[0, 5]])
        torch.testing.assert_close(target["model_state"]["range_grid_km"], source["model_state"]["range_grid_km"], atol=0, rtol=0)
        labels = target["model_state"]["_extra_state"]["label_state"]
        self.assertEqual(labels["ids"].tolist(), [1, 4])
        self.assertEqual(labels["epochs_updated"], 1)
        self.assertEqual(labels["pending_count"].tolist(), [0, 0])
        self.assertEqual(report["optimizer_state_entries_at_start"], 0)
        self.assertTrue(all(int(state["step"]) == 1 for state in target["optimizer_state"]["state"].values()))
        self.assertTrue(report["provenance"]["weights_loaded"])
        self.assertNotEqual(report["target_mean_km"], source_log["target_mean_km"])
        self.assertTrue(any(not torch.equal(target["model_state"][name], source["model_state"][name])
                            for name in report["optimizer_parameters"]))

        heldout = self._bank("heldout", None, [1.2, 1.7], 2033, time_offset=6)
        evaluation = {
            "source": warm, "target_checkpoint": artifact(target_result.checkpoint),
            "target_manifest": artifact(target_result.manifest), "heldout": heldout, "device_index": 0,
        }
        evaluated = evaluate_ld_heldout(**evaluation, output_dir=self.root / "evaluated")
        heldout_report = json.loads(evaluated.manifest.read_bytes())
        with evaluated.predictions.open() as handle:
            predictions = list(csv.DictReader(handle))
        self.assertEqual([float(row["window_center_s"]) for row in predictions], [6.5, 7.5])
        self.assertEqual([float(row["true_range_km"]) for row in predictions], [1.2, 1.7])
        self.assertTrue(all(float(row["pred_range_km"]) in {round(value, 6) for value in self.grid} for row in predictions))
        self.assertEqual(heldout_report["metrics"]["samples"], 2)
        self.assertAlmostEqual(heldout_report["metrics"]["mae_km"],
                               sum(float(row["abs_error_km"]) for row in predictions) / 2, places=6)
        self.assertEqual(heldout_report["predictions_sha256"], sha256_file(evaluated.predictions))
        self.assertEqual(sha256_file(target_result.checkpoint), report["checkpoint_sha256"])
        overlapping = self._bank("overlapping", None, [1.2, 1.7], 2034, time_offset=4)
        for candidate, message in ((self.measured, "distinct"), (overlapping, "overlaps")):
            with self.subTest(candidate=candidate.artifact.path), self.assertRaisesRegex(ValueError, message):
                evaluate_ld_heldout(**{**evaluation, "heldout": candidate}, output_dir=self.root / "refused")
            self.assertFalse((self.root / "refused").exists())
        tampered = self.root / "tampered-target.pt"
        tampered.write_bytes(target_result.checkpoint.read_bytes() + b"modified")
        with self.assertRaisesRegex(ValueError, "Target checkpoint SHA256"):
            evaluate_ld_heldout(
                **{**evaluation, "target_checkpoint": replace(evaluation["target_checkpoint"], path=tampered)},
                output_dir=self.root / "refused",
            )

        with self.assertRaises(FileExistsError):
            train_stage(data=self.target, config=target_config, output_dir=self.root / "target", warm_start=warm)
        self.assertEqual(sha256_file(target_result.checkpoint), report["checkpoint_sha256"])

        corrupt = self.root / "corrupt.pt"
        corrupt.write_bytes(source_result.checkpoint.read_bytes() + b"modified")
        for key, value, message in (
            ("checkpoint", replace(warm.checkpoint, path=corrupt), "checkpoint SHA256"),
            ("source_h5_sha256", "0" * 64, "HDF5"),
            ("source_input_signature", {**warm.source_input_signature, "frequency_hz": [49, 64, 389]}, "input_signature"),
        ):
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, message):
                train_stage(data=self.target, config=target_config, output_dir=self.root / key,
                            warm_start=replace(warm, **{key: value}))

        geom = self._bank("measured-geometry", None, [1.4, 1.1, 1.2, 1.6, 1.8, 1.7], 2030, depths=(2, 3, 4))
        changed = replace(self.target, standard=geom)
        with self.assertRaisesRegex(ValueError, "depth-axis transition"):
            train_stage(data=changed, config=target_config, output_dir=self.root / "undeclared", warm_start=warm)
        approved = train_stage(data=changed, config=replace(target_config, run_id="target-geometry"),
                               output_dir=self.root / "declared", warm_start=replace(warm, approved_changed_axes=("depth_m",)))
        self.assertEqual(json.loads(approved.manifest.read_bytes())["provenance"]["approved_changed_axes"], ["depth_m"])
        invalid_grid = replace(target_config, class_grid_km=tuple(torch.linspace(1.0, 3.0, 165).tolist()))
        with self.assertRaisesRegex(ValueError, "physical_class_grid"):
            train_stage(data=self.target, config=invalid_grid, output_dir=self.root / "grid-mismatch", warm_start=warm)

    def test_mtcl_two_stage_preserves_backbone_bn_and_uses_fresh_s_head_optimizer(self):
        # Explicitly configured synthetic contrastive settings, not paper defaults.
        model = MtclPaperConfig(6, 3, contrastive_margin=.9, contrastive_weight=.1,
                                range_neighborhood_km=.03, depth_neighborhood_m=25)
        source_config = self._config("mtcl-source", model, stage="simulation_pretrain")
        source_data = StageData(self.standard, self.perturbed, Partition((0, 1), (0, 0)), Partition((4, 5), (4, 4)))
        source_result = train_stage(data=source_data, config=source_config, output_dir=self.root / "source", warm_start=None)
        source, source_log = self._load(source_result)
        warm = self._warm(source_result, "mtcl-source", paired=True)
        target_config = self._config("mtcl-target", model, stage="finetune", epochs=1)
        source_model = MtclPaperNet(model).cuda().eval()
        source_model.load_state_dict(source["model_state"])
        zero_step = []

        def verify_zero_step(instance, loader, device, mean, std, optimizer, clip):
            if optimizer is not None and not zero_step:
                inputs, labels = next(iter(loader))
                inputs = {key: value.to(device) for key, value in inputs.items()}
                labels = labels.to(device)
                instance.eval()
                with torch.no_grad():
                    source_km = source_model(inputs) * source_model.target_std_km + source_model.target_mean_km
                    norm, aux = instance.forward_with_aux(inputs)
                    target_km = norm * std + mean
                    torch.testing.assert_close(target_km, source_km, atol=0, rtol=0)
                    loss = instance.compute_loss(aux, (labels - mean) / std, labels)
                    torch.testing.assert_close(loss, (source_km - labels).square().mean(), atol=0, rtol=0)
                zero_step.append(True)
            return _epoch(instance, loader, device, mean, std, optimizer, clip)

        with patch("scripts.network_training.neural.transfer.runner._epoch", side_effect=verify_zero_step):
            target_result = train_stage(
                data=self.target, config=target_config, output_dir=self.root / "target", warm_start=warm,
            )
        target, target_log = self._load(target_result)
        old, new = source["model_state"], target["model_state"]
        self.assertEqual(zero_step, [True])
        self.assertEqual(target_log["target_normalization_source"], "source_checkpoint")
        for statistic in ("mean", "std"):
            self.assertEqual(target_log[f"target_{statistic}_km"], source_log[f"target_{statistic}_km"])
            self.assertNotEqual(target_log[f"training_label_{statistic}_km"], target_log[f"target_{statistic}_km"])
            self.assertTrue(torch.equal(old[f"target_{statistic}_km"], new[f"target_{statistic}_km"]))
        self.assertTrue(all(torch.equal(old[k], new[k]) for k in old if k.startswith(("backbone.", "head_p.", "head_sps."))))
        self.assertTrue(any(not torch.equal(old[k], new[k]) for k in old if k.startswith("head_s.")))
        self.assertTrue(any(int(old[k]) > 0 for k in old if k.endswith("num_batches_tracked")))
        self.assertTrue(all(name.startswith("head_s.") for name in target_log["optimizer_parameters"]))
        self.assertEqual(target_log["optimizer_state_entries_at_start"], 0)
        self.assertTrue(all(int(state["step"]) == 1 for state in target["optimizer_state"]["state"].values()))
        self.assertEqual(new["_extra_state"]["stage"], "finetune")
        self.assertEqual(source_log["best_epoch"], min(range(1, 3), key=lambda i: source_log["history"][i - 1]["validation"]["loss"]))
        self.assertEqual(source_log["pair_balance"]["train"], {"positive": 1, "negative": 1})
        self.assertGreaterEqual(target_log["history"][0]["validation"]["loss"], 0)
        with self.assertRaisesRegex(ValueError, "target S head"):
            train_stage(data=self.target, config=replace(target_config, target_head="P"),
                        output_dir=self.root / "bad-head", warm_start=warm)

        bad_pair = self._json("bad-pair.json", {"schema": "swellex-simulation-pair-manifest-v1", "status": "PASS"})
        with self.assertRaisesRegex(ValueError, "Pair manifest"):
            train_stage(data=source_data, config=replace(source_config, perturbation_manifest=bad_pair),
                        output_dir=self.root / "bad-pair", warm_start=None)
        unbalanced = replace(source_data, train=Partition((0, 1), (0, 1)))
        with self.assertRaisesRegex(ValueError, "1:1"):
            train_stage(data=unbalanced, config=source_config, output_dir=self.root / "unbalanced", warm_start=None)

    def test_refuses_signature_mismatch_and_partition_leakage_before_training(self):
        source_config = self._config("source", LabelDistributionConfig(6, 3), stage="simulation_pretrain")
        broken = replace(self.standard, native_input_signature={**self.standard.native_input_signature, "representation": "unknown"})
        with self.assertRaisesRegex(ValueError, "Native input signature"):
            train_stage(data=replace(self.source_ld, standard=broken), config=source_config,
                        output_dir=self.root / "native", warm_start=None)
        wrong = replace(self.standard, input_signature={**self.standard.input_signature, "frequency_hz": [49, 65, 388]})
        with self.assertRaisesRegex(ValueError, "input signature mismatch"):
            train_stage(data=replace(self.source_ld, standard=wrong), config=source_config,
                        output_dir=self.root / "physical", warm_start=None)
        with self.assertRaisesRegex(ValueError, "validation partition"):
            train_stage(data=replace(self.source_ld, validation=Partition((0, 5), None)), config=source_config,
                        output_dir=self.root / "overlap", warm_start=None)
