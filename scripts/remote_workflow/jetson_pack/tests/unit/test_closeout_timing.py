"""R2 window timing regressions. No device, assets or pilot authorizations required."""
from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.benchmark import runner, pilot_executors as executors
from scripts.remote_workflow.jetson_pack.measurement import timing_core as tc


def _measure(timer):
    timer.begin_window(0)
    for name in "ABC":
        timer.mark(name)
    timer.end_window(pred_range_km=1.0, window_center_s=3602.5)
    return timer.finalize()


class BoundaryTests(unittest.TestCase):
    def test_decreasing_and_opposite_pairs_preserve_sign_and_magnitude(self):
        pairs = [([3., 3.], [2., 2.]), ([2., 2.], [3., 3.])]
        aa = tc.analyze_aa_noise(pairs)
        ab = tc.analyze_observer_ab_ba(pairs, orders=["AB", "BA"])
        for metric in ("mean", "p99"):
            self.assertEqual(aa[metric]["pair_delta_ms"], [-1., 1.])
            self.assertEqual(aa[metric]["pair_abs_delta_ms"], [1., 1.])
            self.assertEqual(ab[metric]["mean_delta_ms"], 0.)
            self.assertEqual(ab[metric]["mean_abs_delta_ms"], 1.)
            for doc in (aa, ab):
                self.assertEqual(doc[metric]["pairs"][0]["delta_ms"], -1.)
                self.assertEqual(doc[metric]["pairs"][0]["abs_delta_ms"], 1.)

    def test_native_workers_share_even_without_functional_capture(self):
        # Isolated worker logic only. Never authorize a formal run.
        for kind, count in (("pilot", 200), ("verification", 5), ("run", 701)):
            with self.subTest(kind=kind), TemporaryDirectory() as d:
                reply = runner._worker_r2_latency({
                    "kind": kind, "backend": "cpu1", "fixture_mode": True,
                    "execution_env": "simulation", "attempt_dir": d,
                    "window_indices": [i % 700 for i in range(count)],
                })
                self.assertEqual(reply["status"], "PASS")
                self.assertTrue(reply["timing_meta"]["clocks"]["shared_boundaries"])
                rows = executors._timing_csv_to_schema_rows(Path(d) / "per_window.csv")
                self.assertEqual(len(rows), count)
                for row in rows:
                    span = row["t_end_ns"] - row["t_begin_ns"]
                    self.assertEqual(span, round(row["wall_ms"] * 1e6))
                    parts = sum(round(row[f"stage_{s}_ms"] * 1e6) for s in "abc")
                    self.assertEqual(span, parts + row["gap_ns"])

    def test_incompatible_native_pair_fail_closed(self):
        for conflict in ({"monotonic": False}, {"adjustable": True}, {"implementation": "different"}):
            perf = time.get_clock_info("perf_counter")
            mono = SimpleNamespace(**{**vars(perf), **conflict})
            with self.subTest(conflict=conflict), patch.object(time, "get_clock_info", side_effect=[perf, mono]):
                with self.assertRaisesRegex(tc.TimingError, "TM-CLOCK"):
                    tc.WindowTimer(1)
        with self.assertRaisesRegex(tc.TimingError, "TM-CLOCK"):
            tc.WindowTimer(1, shared_boundaries=False)

    def test_double_read_overhead_retained_only_for_injected_clocks(self):
        # A 2,000 ns cost on each side recreates rejected P0 geometry.
        result = _measure(tc.WindowTimer(
            1, clock_ns=iter([3000, 3100, 3200, 3300, 3400]).__next__,
            mono_ns=iter([1000, 5400]).__next__,
        ))
        self.assertEqual(result.wall_ns(), (400,))
        self.assertEqual(result.gap_ns(), (100,))
        self.assertFalse(result.shared_boundaries)
        with TemporaryDirectory() as d:
            meta = tc.write_outputs(d, result, kind="pilot", r2_id="test", plan_id="test")
            self.assertEqual(meta["clocks"]["alignment"], "injected")
            with self.assertRaisesRegex(ValueError, "E_TIMING_SPAN"):
                executors._timing_csv_to_schema_rows(Path(d) / "per_window.csv")

    def test_bad_device_event_cannot_be_clamped_to_wall(self):
        ctx = dict(mode="direct_stages", is_cuda=True, stage_a=lambda p, i: i,
                   stage_b_h2d=lambda x: x, stage_c_cuda=lambda x: (x, 10**12),
                   stage_b_d2h=lambda y: 1.0)
        timer = tc.WindowTimer(1, stages=("A",))
        runner._infer_one_window_timed(ctx, None, 0, timer)
        result = timer.finalize()
        self.assertEqual(result.stage_c_device_ns, (10**12,))
        self.assertLess(result.gap_ns()[0], 0)
        with TemporaryDirectory() as d, self.assertRaisesRegex(tc.TimingError, "TM-GAP"):
            tc.write_outputs(d, result, kind="run", r2_id="test", plan_id="test")

    def test_shifted_endpoints_and_corrupted_worker_rows(self):
        result = _measure(tc.WindowTimer(1))
        shifted = replace(result, mono_begin_ns=(result.begin_ns[0] + 1,), mono_end_ns=(result.end_ns[0] + 1,))
        self.assertIn("TM-CLOCK", [code for code, *_ in shifted.validate()])
        with TemporaryDirectory() as d:
            tc.write_outputs(d, result, kind="pilot", r2_id="test", plan_id="test")
            path = Path(d) / "per_window.csv"
            with path.open(newline="") as f:
                original = next(csv.DictReader(f))
            end_ns = result.end_ns[0]
            for field, change, rejected in (
                ("t_mono_end_ns", end_ns + 2100, False),
                ("t_mono_end_ns", end_ns + 2101, True),
                ("t_perf_begin_ns", result.begin_ns[0] + 1, True),
                ("gap_ms", "-0.000001", True),
                ("stage_a_ms", "", True),
                ("stage_b_ms", "NaN", True),
                ("stage_c_ms", "999999.000000", True),
            ):
                with self.subTest(field=field, value=change):
                    with path.open("w", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=original)
                        writer.writeheader()
                        writer.writerow({**original, field: change})
                    if rejected:
                        with self.assertRaises(ValueError):
                            executors._timing_csv_to_schema_rows(path)
                    else:
                        self.assertEqual(executors._timing_csv_to_schema_rows(path)[0]["t_end_ns"], change)

    def test_resolution_raw_blocks_and_monotonicity(self):
        readings = [10, 15, 18, 20, 25, 30, 36, 40, 60, 70, 100, 110, 118, 120, 166]
        def probe():
            return tc.resolution_probe(lambda: None, block_len=2, n_blocks=2, tick_reads=2,
                                       clock_ns=iter(readings).__next__).to_dict()

        r = probe()
        self.assertEqual(r["tick_samples_ns"], readings[:3])
        self.assertEqual(r["clock_tick_ns"], 3)
        self.assertEqual(r["empty_bounds_ns"], [[20, 25], [30, 36]])
        self.assertEqual(r["a_bounds_ns"], [[40, 60], [70, 100]])
        self.assertEqual(r["b_bounds_ns"], [[110, 118], [120, 166]])
        for observed, expected in zip(r["repeat_abs_diff_ms"], (6e-6, 8e-6)):
            self.assertAlmostEqual(observed, expected)
        for i in (1, 3, 4, 7, 11):
            with self.subTest(i=i), self.assertRaisesRegex(tc.TimingError, "TM-MONO"):
                previous = readings[i]
                readings[i] = 1
                try:
                    probe()
                finally:
                    readings[i] = previous


if __name__ == "__main__":
    unittest.main()
