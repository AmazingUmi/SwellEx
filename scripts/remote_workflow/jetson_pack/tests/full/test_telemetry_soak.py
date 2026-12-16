"""Longer simulated soak for Topic 11 R2 telemetry/timing (run on its own, not via tests/ discovery).

    python3 -B scripts/remote_workflow/jetson_pack/tests/full/test_telemetry_soak.py -v
"""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import threading
import time
import unittest

PROJECT = Path(__file__).resolve().parents[5]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.remote_workflow.jetson_pack.measurement import telemetry_collector as tcol
from scripts.remote_workflow.jetson_pack.measurement import timing_core as tc

S = 1_000_000_000
MS = 1_000_000


class _Clock:
    def __init__(self):
        self.now = 10 * S

    def now_ns(self):
        return self.now

    def wait_until(self, target, stop_check):
        r = stop_check()
        if r:
            return r
        self.now = max(self.now, target)
        return None


class _Reader:
    def __init__(self, clock, rng):
        self.clock, self.rng, self.i = clock, rng, 0

    def read(self):
        self.i += 1
        # 2% of reads are slow (outage-like), rest cost 0.5-3 ms
        self.clock.now += int((self.rng.choice((120, 240)) if self.rng.random() < 0.002 else self.rng.uniform(0.5, 3.0)) * MS)
        return {"vdd_in_w": 8.0 + 0.5 * ((self.i // 40) % 2), "tj_c": 50.0}


class SoakTests(unittest.TestCase):
    def test_one_simulated_hour_at_50ms(self):
        rng = random.Random(7)
        spec = tcol.SamplerSpec(
            kind="pilot", r2_id="soak", plan_id="soak", interval_s=0.05, max_gap_s=0.2,
            output_csv="/x/s.csv", ready_path="/x/r", stop_path="/x/st", done_path="/x/d", parent_pid=1,
        )
        clock = _Clock()
        reader = _Reader(clock, rng)
        rows = []
        end = clock.now + 3600 * S
        stats = tcol.run_sampling_loop(spec, reader, rows.append, clock, lambda: "stop_file" if clock.now >= end else None)
        self.assertGreater(len(rows), 70_000)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.csv"
            with open(p, "w", newline="") as fh:
                w = csv.writer(fh, lineterminator="\n")
                w.writerow(tcol.CSV_COLUMNS)
                w.writerows(rows)
            a = tcol.analyze_samples(p, max_gap_s=spec.max_gap_s)
            self.assertAlmostEqual(a["interval_median_ms"], 50.0, places=6)
            self.assertEqual(a["gap_count"], stats.gap_limit_exceeded + sum(1 for r in rows[1:] if int(r[3]) > 75 * MS and int(r[3]) <= spec.max_gap_ns))
            self.assertGreater(a["coverage"], 0.99)
            samples = tcol.load_power_samples(p)
            t0, t1 = samples[100][0], samples[-100][0]
            r = tcol.integrate_window_power(samples, [(t0, t1)], 3.0, max_gap_ns=int(1.0 * S))
            self.assertEqual(r["status"], "OK")
            self.assertAlmostEqual(r["mean_power_w"], 8.25, delta=0.05)

    def test_hundred_thousand_windows_timer(self):
        n = 100_000
        t = tc.WindowTimer(n)
        for i in range(n):
            t.begin_window(i % 700)
            t.mark("A")
            t.mark("B")
            t.mark("C")
            t.end_window()
        res = t.finalize()
        self.assertEqual(res.validate(expected_windows=n), [])
        self.assertEqual(sum(res.wrap_flags()), n // 700 if n % 700 == 0 else (n - 1) // 700)
        with tempfile.TemporaryDirectory() as d:
            tc.write_outputs(d, res, kind="pilot", r2_id="soak", plan_id="soak", expected_windows=n)
            csv_path = Path(d) / "per_window.csv"
            self.assertGreater(csv_path.stat().st_size, 1_000_000)
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.reader(fh)
                header = next(reader)
                self.assertEqual(header, list(tc.PER_WINDOW_HEADER))
                col = {name: idx for idx, name in enumerate(header)}
                row_count = 0
                prev_begin = -1
                prev_end = -1
                for idx, row in enumerate(reader):
                    self.assertEqual(len(row), len(header))
                    self.assertEqual(int(row[col["seq"]]), idx)
                    self.assertEqual(int(row[col["window_idx"]]), idx % 700)
                    t_beg = int(row[col["t_mono_begin_ns"]])
                    t_end = int(row[col["t_mono_end_ns"]])
                    self.assertGreaterEqual(t_beg, prev_begin)
                    self.assertGreaterEqual(t_end, prev_end)
                    self.assertGreaterEqual(t_end, t_beg)
                    for mcol in ("stage_a_ms", "stage_b_ms", "stage_c_ms", "wall_ms", "gap_ms"):
                        val = float(row[col[mcol]])
                        self.assertTrue(math.isfinite(val) and val >= 0.0)
                    prev_begin = t_beg
                    prev_end = t_end
                    row_count += 1
                self.assertEqual(row_count, n)

    def test_real_collector_20s_with_flapping_sysfs(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            from scripts.remote_workflow.jetson_pack.tests.unit.test_telemetry_collector import make_spec, make_sysfs, put

            make = make_sysfs(tmp / "sys")
            spec = make_spec(tmp, interval_s=0.05, max_gap_s=0.5)
            stop = threading.Event()

            def flap():
                k = 0
                while not stop.wait(0.01):
                    k += 1
                    # Hold corrupt value across a 60 ms window every 250 ms so the 50 ms
                    # collector deterministically observes read errors while staying well
                    # below max_gap_s=0.5 s.
                    put(make["curr1"], "garbage\n" if (k % 25) < 6 else f"{1000 + k % 500}\n")

            threading.Thread(target=flap, daemon=True).start()
            h = tcol.TelemetryCollectorHandle(spec)
            try:
                h.start()
                time.sleep(20.0)
                res = h.stop()
            finally:
                stop.set()
                h.kill_own_only()
            self.assertEqual(res.status, "COMPLETED")
            a = tcol.analyze_samples(res.samples_path, max_gap_s=0.5)
            self.assertGreater(a["n_samples"], 300)
            self.assertFalse(a["max_gap_exceeded"])
            self.assertGreater(res.done["read_errors"]["ina3221"], 0)


if __name__ == "__main__":
    unittest.main()
