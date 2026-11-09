"""Test Niu2019 role, sampler, metric, and holdout-access contracts on haiqin."""
from contextlib import nullcontext
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from scripts.data_processing.niu2019_contract import NORMALIZATION, input_signature
from scripts.network_training.neural.paper_models.niu2019 import ROLES
from scripts.network_training.neural.transfer.contracts import Artifact, sha256_file
from scripts.network_training.neural.transfer.niu2019_data import (
    FREQUENCIES, PHYSICAL_PLAN_SHA256, SCHEMA, SimulationRows, classifier_rows, measured_rows, simulation_indices, validate_mag,
)
from scripts.network_training.neural.transfer.niu2019_runner import _metrics, _train_batches, run_niu2019


class Niu2019RunnerContractTest(unittest.TestCase):
    def test_shuffled_batches_cover_complete_cycles_without_discarding_remainders(self):
        def collect(seed):
            batches = list(itertools.islice(_train_batches(11, 7, seed), 11))
            self.assertTrue(all(tuple(batch.shape) == (7,) for batch in batches))
            return torch.cat(batches).reshape(7, 11)

        a, b, c = collect(2026), collect(2026), collect(2027)
        torch.testing.assert_close(a, b)
        self.assertFalse(torch.equal(a, c))
        torch.testing.assert_close(a.sort(dim=1).values, torch.arange(11).expand_as(a))

    def test_true_range_overlap_labels_each_independent_expert(self):
        rows = SimulationRows(
            torch.empty(6, 1, 201), torch.tensor([.5, 2, 2.5, 3, 3.1, 5.5]),
            torch.tensor([2., 4., 6., 8., 10., 12.]), [], [],
        )
        labels = {role: tuple(value.tolist() for value in classifier_rows(rows, role))
                  for role in ("coarse", "range_1", "range_2", "depth_2")}
        self.assertEqual(labels["coarse"], ([0, 1, 2, 3, 4, 5], [0, 0, 1, 1, 1, 2]))
        self.assertEqual(labels["range_1"], ([0, 1, 2, 3], [0, 15, 20, 25]))
        self.assertEqual(labels["range_2"], ([1, 2, 3, 4, 5], [0, 5, 10, 11, 35]))
        self.assertEqual(labels["depth_2"], ([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]))

    def test_nominal_proxy_metrics_and_outside_range_rows_are_explicit(self):
        rows = [
            {"coarse_pred_class": 0, "coarse_true_class": 0, "range_error_km": -.2, "depth_error_m": 2},
            {"coarse_pred_class": 3, "coarse_true_class": None, "range_error_km": -.4, "depth_error_m": -4},
        ]
        metrics = _metrics(rows, nominal_depth=True)
        self.assertEqual(metrics["samples"], 2)
        self.assertEqual(metrics["coarse_out_of_support_samples"], 1)
        self.assertEqual(metrics["coarse_accuracy_pct"], 100)
        self.assertAlmostEqual(metrics["mae_km"], .3)
        self.assertEqual(metrics["nominal_depth_proxy_mae_m"], 3)
        self.assertNotIn("depth_mae_m", metrics)

    def test_measured_mag_h5_requires_physical_axes_and_separate_depth_proxy(self):
        count = 36
        signature = input_signature(FREQUENCIES)
        with tempfile.TemporaryDirectory() as tmp, h5py.File(Path(tmp) / "measured.h5", "x") as h5:
            h5.attrs.update(schema=SCHEMA, pack="base_pack", method="MAG", model_family="Niu2019",
                            domain="measured", role="heldout", input_signature_json=json.dumps(signature),
                            normalization_policy_json=json.dumps(NORMALIZATION), range_label_semantics="ship proxy",
                            depth_label_semantics="nominal depth proxy")
            h5["frequency/freq_hz"] = np.asarray(FREQUENCIES, dtype=np.float64)
            for field in ("X", "raw_magnitude"):
                h5.create_dataset(field, (count, len(FREQUENCIES)), dtype="f4")
            h5["y_range_km"] = np.ones((count, 1), np.float32)
            h5["nominal_source_depth_m"] = np.full((count, 1), 54, np.float32)
            h5["split/source_segment_idx"] = np.arange(1, count + 1, dtype=np.int64)
            start = np.arange(count, dtype=np.float64) * 10
            for field, offset in (("window_start_s", 0), ("window_stop_s", 7), ("window_center_s", 3.5)):
                h5["time/" + field] = start + offset
            for field, values in {"event_id": [f"fixture-{i}" for i in range(count)],
                                  "group_id": ["fixture-group"] * count, "chirp_shape": ["fixture-shape"] * count}.items():
                h5.create_dataset(f"event/{field}", data=values, dtype=h5py.string_dtype("utf-8"))
            self.assertEqual(validate_mag(h5, domain="measured", role="heldout"), signature)
            self.assertEqual(measured_rows(h5).features.shape, (36, 1, 201))
            h5["X"][0, 0] = 1.1
            with self.assertRaisesRegex(ValueError, "normalized MAG"):
                measured_rows(h5)
            h5["X"][0, 0] = 0
            h5["source_depth_m"] = h5["nominal_source_depth_m"][:]
            with self.assertRaisesRegex(ValueError, "nominal proxy"):
                measured_rows(h5)
            h5["frequency/freq_hz"][200] = 401
            with self.assertRaisesRegex(ValueError, "201 frequency bins"):
                validate_mag(h5, domain="measured", role="heldout")

    def test_source_bank_index_contract_rejects_cross_environment_split_overlap(self):
        with tempfile.TemporaryDirectory() as tmp, h5py.File(Path(tmp) / "source.h5", "x") as h5:
            h5.attrs.update(profile="formal", physical_plan_sha256=PHYSICAL_PLAN_SHA256, source_noise_added=False)
            h5.create_dataset("X", (69120, 201), dtype="f4")
            h5.create_dataset("pressure", (69120, 201), dtype="c8")
            bounds = {"train": (0, 46080), "val": (46080, 57600), "test": (57600, 69120)}
            for key, (start, stop) in bounds.items():
                h5[f"split/{key}_indices"] = np.arange(start, stop, dtype=np.int64)
            self.assertEqual(simulation_indices(h5), {key: slice(*limits) for key, limits in bounds.items()})
            h5["split/test_indices"][0] = 57599
            with self.assertRaisesRegex(ValueError, "disjoint"):
                simulation_indices(h5)

    def test_gate_all_nine_never_reads_evaluation_rows_or_measured_bytes(self):
        module = "scripts.network_training.neural.transfer.niu2019_runner"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            code = root / "manifest.json"
            code.write_text(json.dumps({"run_id": "gate-unit", "pack": "base_pack", "suite": "paper-study"}))
            source = root / "source.h5"
            with h5py.File(source, "x"):
                pass
            # A nonexistent measured path proves that the gate does not open or hash it.
            measured = Artifact(root / "missing-measured.h5", "a" * 64)
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.device_count", return_value=1),
                patch("torch.cuda.get_device_name", return_value="mock used for access test"),
                patch(f"{module}._full_precision", return_value=nullcontext()),
                patch(f"{module}.validate_mag", return_value={"method": "MAG"}),
                patch(f"{module}.simulation_indices", return_value={"train": "train", "val": "val", "test": "test"}),
                patch(f"{module}.simulation_rows") as rows,
                patch(f"{module}._fit_role", side_effect=lambda *args: ({}, {"mock_role": args[0]})) as fit,
                patch(f"{module}._load_selected") as load,
            ):
                result = run_niu2019(
                    source_bank=Artifact(source, sha256_file(source)), measured_holdout=measured,
                    code_manifest=Artifact(code, sha256_file(code)), output_dir=root / "output",
                    profile="gate", run_id="gate-unit", device_index=0,
                )
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(tuple(result["stages"]), ROLES)
            self.assertIsNone(result["simulation"])
            self.assertIsNone(result["measured"])
            self.assertEqual([call.args[1] for call in rows.call_args_list], ["train", "val"])
            self.assertEqual([call.args[-1] for call in fit.call_args_list], [1] * len(ROLES))
            load.assert_called_once()
