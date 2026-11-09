from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from scripts.data_processing.feature_math import segments
from scripts.data_processing.ld2022_study import (
    DEPTHS, FREQUENCIES, _write_measured, load_plan, partitions, verify_inputs,
)
from scripts.data_processing.simulation_bank import pressure_to_scm

ROOT = Path(__file__).resolve().parents[3]
PLANS = ROOT / "scripts/remote_workflow/presets/academic_baselines/full_methods_20261109/ld2022"


class LdPreparationTests(unittest.TestCase):
    def test_formal_partition_cardinality_endpoint_and_group_isolation(self):
        plan = load_plan(PLANS / "formal-data.json")
        split = partitions(plan)
        self.assertEqual(len(split["target_original_rows"]), 2970)
        self.assertEqual(len(split["heldout_original_rows"]), 330)
        self.assertEqual(len(split["target_train_rows"]), 364)
        self.assertEqual(len(split["target_validation_rows"]), 297)
        self.assertEqual(len(split["target_unused_rows"]), 2309)
        self.assertEqual(split["heldout_original_rows"], list(range(9, 3300, 10)))
        self.assertFalse(set(split["heldout_original_rows"]) & set(split["target_original_rows"]))
        a, b, c = [set(split[f"target_{x}_rows"]) for x in ("train", "validation", "unused")]
        self.assertFalse(a & b or a & c or b & c)
        self.assertEqual(a | b | c, set(range(2970)))
        group = split["source_groups"]
        self.assertEqual(len(group["coordinate_group_ids"]), 53130)
        self.assertEqual(len(group["validation_group_ids"]), 759)
        self.assertFalse(set(group["train_group_ids"]) & set(group["validation_group_ids"]))
        self.assertIn("range-00000", group["train_group_ids"])
        self.assertIn("range-07589", group["train_group_ids"])
        for depth in range(7):
            self.assertEqual(group["coordinate_group_ids"][depth*7590:(depth+1)*7590], group["coordinate_group_ids"][:7590])

    def test_seed_is_deterministic_and_plan_contains_no_test_feedback(self):
        plan = load_plan(PLANS / "formal-data.json")
        self.assertEqual(partitions(plan), partitions(deepcopy(plan)))
        self.assertNotIn("labels", plan)
        self.assertNotIn("scores", plan)

    def test_reject_unknown_fields_and_changed_scientific_choices(self):
        good = load_plan(PLANS / "gate-data.json")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            for mutate in (lambda p: p.update(extra=True), lambda p: p["target"].update(test_error=0),
                           lambda p: p["feature"].update(centering="full_record"),
                           lambda p: p["source"].update(range_count=7590),
                           lambda p: p["frequencies_hz"].reverse()):
                altered = deepcopy(good)
                mutate(altered)
                path.write_text(json.dumps(altered))
                with self.assertRaises(ValueError):
                    load_plan(path)

    def test_outer_inputs_must_bind_actual_plan(self):
        with self.assertRaisesRegex(ValueError, "Outer pinned"):
            verify_inputs(load_plan(PLANS / "gate-data.json"), {})

    def test_positive_fft_convention_and_scm_oracle(self):
        rng = np.random.default_rng(902)
        p = rng.normal(size=(21, 9)) + 1j*rng.normal(size=(21, 9))
        time = np.arange(1500)/1500
        signal = np.real(np.einsum("ef,ft->et", p, np.exp(2j*np.pi*np.asarray(FREQUENCIES)[:, None]*time)))
        restored = np.fft.rfft(signal, axis=1)[:, FREQUENCIES]/750
        np.testing.assert_allclose(restored, p, rtol=1e-12, atol=1e-12)
        result = pressure_to_scm(restored[None])[0]
        for f in range(9):
            oracle = np.outer(p[:, f], p[:, f].conj()) / np.sum(np.abs(p[:, f])**2)
            expected = np.asarray([oracle[i, j] for j in range(21) for i in range(j+1)])
            np.testing.assert_allclose(result[:, f, 0]+1j*result[:, f, 1], expected, rtol=1e-6, atol=1e-7)

    def test_measured_h5_preserves_original_time_after_holdout_removal(self):
        plan = load_plan(PLANS / "gate-data.json")
        split = partitions(plan)
        signal = np.ones((21, 90000))
        loaded = {"depths": np.asarray(DEPTHS), "range_times": np.asarray([0., 60.]), "ranges": np.asarray([8., 2.]), "input_files": []}
        windows = segments(signal, 1500, 1, 1, 0, 59, loaded["range_times"], loaded["ranges"])
        pressure = np.ones((60, 21, 9), dtype=np.complex128)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "target.h5"
            _write_measured(path, split["target_original_rows"], pressure, windows, loaded, plan, split, False)
            with h5py.File(path) as h5:
                self.assertEqual(h5["X"].shape, (54, 231, 9, 2))
                original = np.asarray(split["target_original_rows"])
                np.testing.assert_array_equal(h5["time/window_start_s"][:].ravel(), original)
                np.testing.assert_array_equal(h5["time/sample_start_idx"][:].ravel(), original*1500+1)
                np.testing.assert_allclose(h5["y_range_km"][:].ravel(), 8-(original+.5)*.1)
                self.assertEqual(h5["time/window_start_s"][9, 0], 10)
            with self.assertRaises(FileExistsError):
                _write_measured(path, split["target_original_rows"], pressure, windows, loaded, plan, split, False)


if __name__ == "__main__":
    unittest.main()
