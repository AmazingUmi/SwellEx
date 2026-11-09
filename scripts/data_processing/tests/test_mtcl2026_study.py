from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.data_processing.mtcl2026_physics import BOUNDS, FREQUENCIES, environmental_draws, render_environment
from scripts.data_processing.mtcl2026_study import DEPTHS, extract_pressure, load_plan, source_groups, source_pairs, time_partition
from scripts.data_processing.simulation_bank import pressure_to_scm

ROOT = Path(__file__).resolve().parents[3]
PLANS = ROOT / "scripts/remote_workflow/presets/academic_baselines/full_methods_20261109/mtcl2026"


class MtclStudyTests(unittest.TestCase):
    def test_formal_coordinates_and_spatial_groups(self):
        plan = load_plan(PLANS / "formal-data.json")
        g = source_groups(plan)
        self.assertEqual(len(g["coordinate_group_ids"]), 36040)
        self.assertEqual(len(g["train_group_ids"])*40, 32440)
        self.assertEqual(len(g["validation_group_ids"])*40, 3600)
        self.assertIn("range-00000", g["train_group_ids"])
        self.assertIn("range-00900", g["train_group_ids"])
        self.assertFalse(set(g["train_group_ids"]) & set(g["validation_group_ids"]))
        assignments = np.arange(901) % 32
        self.assertEqual(len(np.unique(assignments)), 32)
        self.assertEqual(sum(np.count_nonzero(assignments == i)*40 for i in range(32)), 36040)

    def test_spatial_pairs_are_balanced_and_partition_disjoint(self):
        p = load_plan(PLANS / "gate-data.json")
        g = source_groups(p); pairs = source_pairs(p, g)
        ranges = np.tile(1+np.arange(11)*.01, 4).astype(np.float32)
        depths = np.repeat(p["source"]["depths_m"], 11).astype(np.float32)
        for key, row in pairs.items():
            a, b = np.asarray(row["standard_rows"]), np.asarray(row["perturbed_rows"])
            actual = ((np.abs(ranges[a]-ranges[b]) <= np.float32(.03)) & (np.abs(depths[a]-depths[b]) <= np.float32(25))).astype(int)
            np.testing.assert_array_equal(actual, row["positive_labels"])
            self.assertEqual(int(actual.sum())*2, len(a))
            self.assertEqual(len(set(a)), len(a))
            allowed = set(g[key+"_group_ids"])
            self.assertTrue(all(g["coordinate_group_ids"][i] in allowed for i in [*a, *b]))
        self.assertFalse(set(pairs["train"]["perturbed_rows"]) & set(pairs["validation"]["perturbed_rows"]))
        self.assertEqual(pairs, source_pairs(p, g))

    def test_overlapping_windows_have_disjoint_partition_supports(self):
        for profile in ("formal", "gate"):
            split = time_partition(load_plan(PLANS / (profile+"-data.json")))
            spans = {k: [] for k in ("train", "validation", "heldout")}
            for start, role in zip(split["window_starts_s"], split["window_roles"]):
                spans[role].append((start, start+2))
            for a, b in (("train", "validation"), ("train", "heldout"), ("validation", "heldout")):
                self.assertTrue(spans[a] and spans[b])
                right = iter(spans[b]); other = next(right, None)
                for lo, hi in spans[a]:
                    while other is not None and other[1] <= lo:
                        other = next(right, None)
                    self.assertTrue(other is None or hi <= other[0])
            self.assertTrue(split["dropped_window_starts_s"])
            for start in split["dropped_window_starts_s"]:
                self.assertNotIn(start, split["window_starts_s"])
        self.assertEqual([len(spans[k]) for k in ("train", "validation", "heldout")], [29, 29, 29])

    def test_random_environment_reproducibility_bounds_and_layer_correlation(self):
        draws = environmental_draws(32, 2026)
        self.assertEqual(draws, environmental_draws(32, 2026))
        self.assertEqual(len({json.dumps(d, sort_keys=True) for d in draws}), 32)
        for d in draws:
            self.assertTrue(all(abs(v) <= BOUNDS[k] for k, v in d.items()))
        template = ROOT / "simulation/kraken/input_kraken.env"
        zero = {k: 0. for k in BOUNDS}
        baseline = render_environment(template, 49, [5, 10], DEPTHS, zero)
        self.assertIn("240 1593 0", baseline)
        self.assertNotIn("1953", baseline)
        altered = render_environment(template, 49, [5, 10], DEPTHS, dict(zero, water_cp_fraction=.05, sediment_thickness_offset_m=2.35))
        second_layer = next(line for line in altered.splitlines() if line.startswith("100 0 "))
        self.assertAlmostEqual(float(second_layer.split()[2]), 242.35)
        a = np.asarray([float(line.split()[1]) for line in baseline.splitlines()[5:20]])
        b = np.asarray([float(line.split()[1]) for line in altered.splitlines()[5:20]])
        np.testing.assert_allclose(b/a, 1.05, rtol=1e-15)
        with self.assertRaises(ValueError):
            render_environment(template, 49, [5], DEPTHS, dict(zero, water_cp_fraction=.051))

    def test_coherent_doppler_selection_and_scm(self):
        # A half-Hz offset is exactly one FFT bin for a 2-second window.
        t = np.arange(3000)/1500
        phase = np.arange(21)*.1
        signal = np.real(np.exp(1j*phase[:, None])*np.exp(2j*np.pi*49.5*t)[None, :])
        pressure, bins = extract_pressure(signal, [0])
        self.assertEqual(bins[0, 0], 99)
        v = pressure[0, :, 0]
        np.testing.assert_allclose(v/v[0], np.exp(1j*phase), rtol=1e-6, atol=1e-6)
        x = pressure_to_scm(pressure)
        diagonal = [j*(j+1)//2+j for j in range(21)]
        np.testing.assert_allclose(np.sum(x[0, diagonal, :, 0], axis=0), 1, atol=2e-7)
        with self.assertRaises(ValueError):
            extract_pressure(signal, [1])

    def test_reject_unreviewed_parameters(self):
        p = load_plan(PLANS / "gate-data.json")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"plan.json"
            for mutate in (lambda a: a.update(extra=1), lambda a: a["feature"].update(snapshots=2),
                           lambda a: a["feature"].update(window_s=True), lambda a: a["source"].update(environment_count=1),
                           lambda a: a["pairs"].update(range_neighborhood_km=.08)):
                altered = deepcopy(p); mutate(altered)
                path.write_text(json.dumps(altered))
                with self.assertRaises(ValueError):
                    load_plan(path)


if __name__ == "__main__":
    unittest.main()
