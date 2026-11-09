"""Simulation bank formula/identity contracts; numerical tests run on haiqin."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from scripts.data_processing.kraken import PressureField, sha256_file
from scripts.data_processing.simulation_bank import (
    BANK_SCHEMA, PLAN_SCHEMA, build_bank, load_plan, pair_banks, pressure_to_scm,
)


class PressureScmTests(unittest.TestCase):
    def test_complex_outer_product_hermitian_unit_trace_and_pair_order(self):
        pressure = np.asarray([[[1 + 2j, 2 - 3j], [3 - 1j, 4 + 2j], [2 + 4j, -1 + 3j]],
                               [[2 - 1j, 1 + 3j], [-1 - 2j, 4 - 2j], [3 + 5j, -2 + 1j]]], dtype=np.complex64)
        features = pressure_to_scm(pressure)
        self.assertEqual(features.shape, (2, 6, 2, 2))
        for sample in range(2):
            for frequency in range(2):
                vector = pressure[sample, :, frequency].astype(np.complex128)
                expected = np.outer(vector, vector.conj()) / np.vdot(vector, vector).real
                reconstructed = np.zeros((3, 3), dtype=np.complex128)
                pair = 0
                for column in range(3):
                    for row in range(column + 1):
                        value = complex(*features[sample, pair, frequency])
                        self.assertAlmostEqual(value.real, expected[row, column].real, places=7)
                        self.assertAlmostEqual(value.imag, expected[row, column].imag, places=7)
                        reconstructed[row, column] = value
                        reconstructed[column, row] = value.conjugate()
                        pair += 1
                np.testing.assert_allclose(reconstructed, reconstructed.conj().T, rtol=0, atol=0)
                self.assertAlmostEqual(float(np.trace(reconstructed).real), 1.0, places=6)
                self.assertGreaterEqual(float(np.linalg.eigvalsh(reconstructed).min()), -1e-7)

    def test_zero_nonfinite_real_and_wrong_shape_pressure_are_rejected(self):
        for pressure in (np.zeros((1, 2, 1), dtype=np.complex64), np.ones((1, 2, 1)),
                         np.ones((2, 2), dtype=np.complex64), np.full((1, 2, 1), np.nan + 1j)):
            with self.subTest(shape=pressure.shape), self.assertRaises(ValueError):
                pressure_to_scm(pressure)


class BankContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.build_path = self.root / "build.json"
        self.build_path.write_text(json.dumps({"unit_test_toolchain": True}))
        self.axes = {"source_depths_m": [5.0, 10.0], "ranges_m": [1000.0, 2000.0, 9000.0],
                     "receiver_depths_m": [94.125, 100.0, 212.25], "element_idx": [1, 2, 3]}
        self.plan_paths = {}
        for role, speed in (("standard", 1500.0), ("perturbed", 1510.0)):
            self.plan_paths[role] = self.write_plan(role, speed)

    def tearDown(self):
        self.temporary.cleanup()

    def write_plan(self, role, speed):
        frequencies = []
        for frequency in (49, 64):
            env = self.root / f"{role}-{frequency}.env"
            env.write_text(f"'{role}'\n{frequency}\n1\n'CVF'\n0 0 216.5\n0 {speed} 0 1 /\n216.5 {speed} /\n")
            flp = self.root / f"{role}-{frequency}.flp"
            flp.write_text("unit-test mocked producer input\n")
            frequencies.append({"frequency_hz": frequency, "env_path": str(env), "env_sha256": sha256_file(env),
                                "flp_path": str(flp), "flp_sha256": sha256_file(flp)})
        plan = {"schema": PLAN_SCHEMA, "pack": "base_pack", "purpose": "synthetic byte/formula contract only",
                "domain": {"id": role, "role": role, "environment_id": role + "-environment"},
                "toolchain": {"build_manifest": str(self.build_path), "build_manifest_sha256": sha256_file(self.build_path)},
                "frequencies": frequencies, "axes": copy.deepcopy(self.axes),
                "partition_groups": {"coordinate_group_ids": ["range1", "range2", "range9"] * 2,
                                     "train_group_ids": ["range1", "range2"], "validation_group_ids": ["range9"]},
                "runtime": {"timeout_s": 30.0, "max_pressure_values": 1000}}
        path = self.root / (role + "-plan.json")
        path.write_text(json.dumps(plan))
        return path

    def fake_producer(self, **kwargs):
        output = kwargs["output_dir"]
        output.mkdir()
        shutil.copyfile(kwargs["env_path"], output / "case.env")
        shutil.copyfile(kwargs["flp_path"], output / "case.flp")
        (output / "provenance.json").write_text('{"status":"PASS","test_stub":true}')
        (output / "source-manifest.json").write_text('{"test_stub":true}')
        (output / "case.shd").write_bytes(b"mocked producer; parsing separately tested")
        frequency = kwargs["expected_frequencies_hz"][0]
        pressure = np.empty((1, 2, 3, 3), dtype=np.complex64)
        delta = 1.0 if "1510.0" in Path(kwargs["env_path"]).read_text() else 0.0
        for source in range(2):
            for element in range(3):
                for distance in range(3):
                    pressure[0, source, element, distance] = complex(1 + source + element * 0.3 + distance * 0.1,
                                                                    frequency * 0.01 * (element + 1) + delta * element ** 2)
        return PressureField(pressure, np.asarray([frequency], dtype=np.float64),
                             np.asarray(self.axes["source_depths_m"], dtype=np.float32).astype(np.float64),
                             np.asarray(self.axes["receiver_depths_m"], dtype=np.float32).astype(np.float64),
                             np.asarray(self.axes["ranges_m"], dtype=np.float64), 0, 0, 0, "fixture", "rectilin  ", "little", 164, frequency, 0)

    def build(self, role, producer=None):
        with patch("scripts.data_processing.simulation_bank.kraken.run_kraken_field", side_effect=producer or self.fake_producer):
            return build_bank(self.plan_paths[role], self.root / (role + "-bank"))

    def pair(self):
        standard = self.root / "standard-bank/bank_manifest.json"
        perturbed = self.root / "perturbed-bank/bank_manifest.json"
        return pair_banks(standard_manifest=standard, standard_manifest_sha256=sha256_file(standard),
                          perturbed_manifest=perturbed, perturbed_manifest_sha256=sha256_file(perturbed),
                          output_dir=self.root / "pair")

    def edit_plan(self, role, edit):
        plan = json.loads(self.plan_paths[role].read_text())
        edit(plan)
        self.plan_paths[role].write_text(json.dumps(plan))

    def test_native_schema_signatures_order_units_and_training_only_metadata(self):
        manifest = self.build("standard")
        self.assertEqual(manifest["status"], "PASS")
        self.assertEqual(manifest["training_metadata"]["range_max_km"], 2.0)
        self.assertEqual(manifest["training_metadata"]["sample_count"], 4)
        with h5py.File(manifest["h5_path"], "r") as h5:
            self.assertEqual(h5.attrs["schema"], BANK_SCHEMA)
            self.assertNotIn("time", h5)
            self.assertEqual(h5["X"].shape, (6, 6, 2, 2))
            self.assertEqual(h5["pressure"].shape, (6, 3, 2))
            np.testing.assert_array_equal(h5["source_depth_m"][...].reshape(-1), [5, 5, 5, 10, 10, 10])
            np.testing.assert_array_equal(h5["y_range_km"][...].reshape(-1), [1, 2, 9, 1, 2, 9])
            np.testing.assert_array_equal(h5["split/train_indices"], [0, 1, 3, 4])
            np.testing.assert_array_equal(h5["split/validation_indices"], [2, 5])
            np.testing.assert_array_equal(h5["frequency/freq_hz"], [[49], [64]])
            np.testing.assert_array_equal(h5["pair/numerator_element_idx"], [[1], [1], [2], [1], [2], [3]])
            np.testing.assert_array_equal(h5["pair/denominator_element_idx"], [[1], [2], [2], [3], [3], [3]])
            np.testing.assert_array_equal(h5["X"], pressure_to_scm(h5["pressure"][...]))
            self.assertEqual(len(set(h5["coordinate_id"].asstr()[...].reshape(-1))), 6)
            self.assertEqual(json.loads(h5.attrs["input_signature_json"]), manifest["input_signature"])

    def test_unknown_fields_and_unassigned_or_leaking_partitions_fail(self):
        original = self.plan_paths["standard"].read_text()
        edits = [lambda p: p.update(unrecognized=True), lambda p: p["frequencies"][0].update(snr_db=10),
                 lambda p: p["partition_groups"]["train_group_ids"].append("range9"),
                 lambda p: p["partition_groups"].update(test_group_ids=["range9"]),
                 lambda p: p["partition_groups"].update(validation_group_ids=[])]
        for edit in edits:
            self.plan_paths["standard"].write_text(original)
            self.edit_plan("standard", edit)
            with self.assertRaises(ValueError):
                load_plan(self.plan_paths["standard"])

    def test_out_of_order_frequency_plan_and_input_hash_tamper_fail(self):
        original = self.plan_paths["standard"].read_text()
        self.edit_plan("standard", lambda p: p["frequencies"].reverse())
        with self.assertRaisesRegex(ValueError, "ordered"):
            load_plan(self.plan_paths["standard"])
        self.plan_paths["standard"].write_text(original)
        (self.root / "standard-49.env").write_text("changed")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            load_plan(self.plan_paths["standard"])

    def test_mismatched_frequency_and_coordinates_refuse_bank_publication(self):
        from dataclasses import replace
        for key in ("frequencies_hz", "source_depths_m", "receiver_depths_m", "ranges_m"):
            def mismatch(**kwargs):
                field = self.fake_producer(**kwargs)
                changed = getattr(field, key).copy()
                changed[0] += 0.25
                return replace(field, **{key: changed})
            output = self.root / ("invalid-" + key)
            with patch("scripts.data_processing.simulation_bank.kraken.run_kraken_field", side_effect=mismatch):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "explicit bank grid"):
                    build_bank(self.plan_paths["standard"], output)
            self.assertFalse((output / "bank.h5").exists())
            self.assertEqual(json.loads((output / "bank_manifest.json").read_text())["status"], "FAIL")

    def test_existing_output_is_not_overwritten(self):
        self.build("standard")
        path = self.root / "standard-bank/bank.h5"
        previous = sha256_file(path)
        with self.assertRaises(FileExistsError):
            self.build("standard")
        self.assertEqual(sha256_file(path), previous)

    def test_true_distinct_domain_banks_pair_with_same_coordinates(self):
        self.build("standard")
        self.build("perturbed")
        pair = self.pair()
        self.assertEqual(pair["status"], "PASS")
        self.assertEqual(pair["coordinate_correspondence"], "same row index")
        self.assertEqual(len(pair["coordinate_ids"]), 6)
        with self.assertRaises(FileExistsError):
            self.pair()

    def test_same_pressure_cannot_be_relabelled_even_with_distinct_env(self):
        self.build("standard")
        def same_pressure(**kwargs):
            field = self.fake_producer(**kwargs)
            for element in range(3):
                field.pressure[:, :, element, :] -= 1j * element ** 2
            return field
        self.build("perturbed", same_pressure)
        # Avoid subtraction roundoff changing bytes: copy native pressure exactly
        # and update both honest content and artifact hashes for this negative case.
        standard = self.root / "standard-bank/bank.h5"
        perturbed = self.root / "perturbed-bank/bank.h5"
        with h5py.File(standard, "r") as left, h5py.File(perturbed, "r+") as right:
            right["pressure"][:] = left["pressure"][:]
        left_manifest = json.loads((self.root / "standard-bank/bank_manifest.json").read_text())
        manifest_path = self.root / "perturbed-bank/bank_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.update(pressure_content_sha256=left_manifest["pressure_content_sha256"], h5_sha256=sha256_file(perturbed))
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Identical pressure"):
            self.pair()

    def test_title_only_environment_changes_are_not_perturbations(self):
        self.build("standard")
        self.plan_paths["perturbed"] = self.write_plan("perturbed", 1500.0)
        def changed_pressure(**kwargs):
            field = self.fake_producer(**kwargs)
            field.pressure[:] *= 2
            return field
        self.build("perturbed", changed_pressure)
        with self.assertRaisesRegex(ValueError, "Identical ENV"):
            self.pair()

    def test_cross_domain_partition_mismatch_and_manifest_leakage_fail(self):
        self.build("standard")
        self.edit_plan("perturbed", lambda p: p["partition_groups"].update(train_group_ids=["range1"], validation_group_ids=["range2", "range9"]))
        self.build("perturbed")
        with self.assertRaisesRegex(ValueError, "partition_groups mismatch"):
            self.pair()
        path = self.root / "perturbed-bank/bank_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["partition_groups"]["train_group_ids"].append("range9")
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "leakage"):
            self.pair()

    def test_forged_pressure_digest_is_checked_against_hdf5(self):
        self.build("standard")
        self.build("perturbed")
        path = self.root / "perturbed-bank/bank_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["pressure_content_sha256"] = "0" * 64
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "pressure content"):
            self.pair()

    def test_coordinate_identity_mismatch_in_manifest_is_rejected(self):
        self.build("standard")
        self.build("perturbed")
        path = self.root / "perturbed-bank/bank_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["coordinate_ids"].reverse()
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "coordinate/group"):
            self.pair()


if __name__ == "__main__":
    unittest.main()
