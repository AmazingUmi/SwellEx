"""Small analytic VDD_IN cases. No hardware or synthetic 'measured' files."""
from __future__ import annotations

import json
import unittest

from scripts.remote_workflow.jetson_pack.verification.artifacts import compare_increments, measure_increment


class PilotPowerTests(unittest.TestCase):
    @staticmethod
    def example(iv=100, shift=0, *, replay=True, pre=5, post=5):
        # A 6 W linear ramp centred on three one-second periods. A 200 ms
        # processing window omits 80% of each replay period from the product.
        def trace(first, last, fn):
            return [dict(t_mono_ns=t*10**6, vdd_in_w=fn(t)) for t in range(first, last+1, iv)]

        rows = [dict(t_begin_ns=t*10**6, t_end_ns=(t+200)*10**6, in_steady=1, wall_ms=200)
                for t in (3000, 4000, 5000)]
        return dict(
            idle_pre_rows=trace(100, 1100, lambda _: pre),
            workload_ina_rows=trace(2500+shift, 6400+shift, lambda t: 6 + (t-4500)/10000),
            idle_post_rows=trace(7000, 8000, lambda _: post),
            windows=rows,
            task=dict(task_id=f"trial-{iv}-{shift}", mode="15W", config_id="cpk", backend="cpu1",
                      calibration_parameters=dict(steady_last_s=3, phase_shift_ms=shift),
                      telemetry_policy=dict(interval_ms=iv)),
            mode="15W", interval_ms=iv, phase_shift_ms=shift, is_replay_1hz=replay,
        )

    def test_signed_full_period_and_processing_product(self):
        kwargs = self.example(shift=26, post=5.1)
        result = measure_increment(**kwargs)
        self.assertEqual(result["status"], "CANDIDATE_POSITIVE")
        self.assertEqual(result["first_sample_offset_ms"], 26)
        self.assertAlmostEqual(result["total_mj"], 6000)
        self.assertAlmostEqual(result["legacy_total_mj"], 1200)
        self.assertAlmostEqual(result["legacy_increment_mj"], 190)
        self.assertAlmostEqual(result["increment_mj"]["mean"], 950)
        self.assertAlmostEqual(result["increment_mj"]["pre"], 1000)
        self.assertAlmostEqual(result["increment_mj"]["post"], 900)
        self.assertAlmostEqual(result["increment_mj"]["linear"], 1000*(1-.1*(4500-600)/(7500-600)))
        for key in ("idle_pre_rows", "workload_ina_rows", "idle_post_rows", "windows"):
            kwargs[key] = [{k: str(v) for k, v in row.items()} for row in kwargs[key]]
        self.assertEqual(measure_increment(**kwargs), json.loads(json.dumps(result, allow_nan=False)))

    def test_sustained_integral_includes_interwindow_gaps(self):
        result = measure_increment(**self.example(replay=False))
        self.assertAlmostEqual(result["mean_steady_power_w"], 5.96)
        self.assertAlmostEqual(result["total_mj"], 5.96*2200/3)
        self.assertAlmostEqual(result["legacy_total_mj"], 5.96*200)
        self.assertAlmostEqual(result["increment_mj"]["mean"], .96*2200/3)

    def test_plateau_and_sign_reversal_are_not_energy_savings(self):
        first = measure_increment(**self.example())
        kwargs = self.example(iv=50)
        for row in kwargs["workload_ina_rows"]:
            row["vdd_in_w"] = 4.99
        second = measure_increment(**kwargs)
        self.assertAlmostEqual(second["increment_mj"]["mean"], -10)
        self.assertEqual(second["status"], "UNRESOLVED")
        self.assertIn("CONSTANT_STEADY_TRACE", second["reasons"])
        self.assertEqual(second["steady_levels"]["longest_run"], 60)
        self.assertEqual(second["steady_levels"]["adjacent_equal"], 59)
        self.assertIn("SIGN_REVERSAL", compare_increments([first, second])["reasons"])

    def test_isolation_and_baseline_dependence(self):
        bad = measure_increment(**self.example(post=5.18))
        self.assertEqual(bad["status"], "ISOLATED")
        self.assertGreater(bad["total_mj"], 0)
        sensitive = measure_increment(**self.example(pre=5.92, post=6.02))
        self.assertGreater(sensitive["increment_w"]["mean"], 0)
        self.assertLess(sensitive["increment_w"]["post"], 0)
        self.assertIn("NONPOSITIVE_OR_BASELINE_SENSITIVE", sensitive["reasons"])

    def test_interleaved_samples_alias_and_quantization(self):
        kwargs = self.example()
        for i, row in enumerate(kwargs["workload_ina_rows"]):
            row["vdd_in_w"] = (4 if i % 2 else 8)
        audit = measure_increment(**kwargs)
        self.assertIn("WITHIN_OBSERVED_LEVEL_SPACING", audit["reasons"])
        self.assertIn("PHASE_THINNING_UNRESOLVED", audit["reasons"])
        self.assertEqual(audit["steady_levels"]["min_observed_step_w"], 4)

    def test_frozen_identity_and_raw_trace_failures(self):
        for alter in (
            lambda x: x.update(phase_shift_ms=50),
            lambda x: x["idle_pre_rows"].clear(),
            lambda x: x["workload_ina_rows"][3].update(vdd_in_w="nan"),
            lambda x: x["idle_post_rows"][0].update(vdd_in_w=0),
            lambda x: x["idle_pre_rows"].reverse(),
            lambda x: x["idle_post_rows"][0].update(t_mono_ns=6000*10**6),
            lambda x: x["workload_ina_rows"][0].update(phase="cooldown"),
            lambda x: x["workload_ina_rows"].__delitem__(slice(10, 20)),
            lambda x: x["workload_ina_rows"].__delitem__(slice(-6, None)),
            lambda x: x["windows"][0].update(in_steady=0),
            lambda x: x["windows"][1].update(t_begin_ns=3000*10**6),
            lambda x: x["windows"][1].update(t_end_ns=3999*10**6),
        ):
            trial = self.example()
            alter(trial)
            with self.subTest(alter=alter), self.assertRaises(ValueError):
                measure_increment(**trial)

    def test_missing_grid_point_is_not_independent_evidence(self):
        trial = self.example()
        trial["workload_ina_rows"].pop(11)
        audit = measure_increment(**trial)
        self.assertEqual(audit["load"]["gaps_above_1_5_periods"], 1)
        self.assertIn("SAMPLING_IRREGULAR", audit["reasons"])

    def test_cross_trial_phase_and_duplicate_guards(self):
        group = [measure_increment(**self.example(iv, shift))
                 for iv in (50, 100) for shift in (0, iv//2)]
        check = compare_increments(group)
        self.assertEqual(check["status"], "CANDIDATE_POSITIVE")
        self.assertIsNone(check["selected_interval_ms"])
        self.assertEqual(compare_increments(group[:2])["status"], "UNRESOLVED")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare_increments(group+[dict(group[0], task_id="alias")])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            compare_increments(group[:3]+[dict(group[3], mode="10W")])
        # Different nominal phases can land near the same point on the sensor clock.
        other = measure_increment(**self.example(100, 99))
        self.assertIn("INSUFFICIENT_PHASE_SEPARATION", compare_increments(group[:3]+[other])["reasons"])
