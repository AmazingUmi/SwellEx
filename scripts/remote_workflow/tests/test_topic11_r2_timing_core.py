"""Tests for Topic 11 R2 timing_core (stdlib only, no Jetson/GPU/numpy)."""
from __future__ import annotations

import ast
import csv
import gc
import inspect
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[3]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.remote_workflow.edge_benchmark import jetson_runner, sha256_file
from scripts.remote_workflow.edge_benchmark import timing_core as tc
from scripts.remote_workflow.edge_benchmark.timing_core import TimingError, WindowTimer

MODULE_PATH = PROJECT / "scripts/remote_workflow/edge_benchmark/timing_core.py"


def read_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


class Seq:
    """Deterministic fake clock returning a scripted sequence of readings."""

    def __init__(self, values):
        self.it = iter(values)

    def __call__(self):
        return next(self.it)


def make_timer(perf, mono, **kw):
    return WindowTimer(8, clock_ns=Seq(perf), mono_ns=Seq(mono), **kw)


def one_window(timer, idx):
    timer.begin_window(idx)
    timer.mark("A")
    timer.mark("B")
    timer.mark("C")
    timer.end_window()


class QuantileTests(unittest.TestCase):
    def test_r7_hand_values(self):
        self.assertAlmostEqual(tc.quantile_r7([1, 2, 3, 4], 0.5), 2.5, places=12)
        self.assertAlmostEqual(tc.quantile_r7([1, 2, 3, 4], 0.99), 3.97, places=12)
        self.assertEqual(tc.quantile_r7([1, 2, 3, 4], 0.0), 1.0)
        self.assertEqual(tc.quantile_r7([1, 2, 3, 4], 1.0), 4.0)
        self.assertEqual(tc.quantile_r7([10], 0.99), 10.0)
        self.assertAlmostEqual(tc.quantile_r7([3, 1, 2], 0.25), 1.5, places=12)  # unsorted input
        self.assertAlmostEqual(tc.quantile_r7(list(range(700)), 0.99), 692.01, places=9)

    def test_r7_rejects_bad_input_with_codes(self):
        with self.assertRaises(TimingError) as c:
            tc.quantile_r7([], 0.5)
        self.assertEqual(c.exception.code, "TM-EMPTY")
        with self.assertRaises(TimingError) as c:
            tc.quantile_r7([1.0, float("nan")], 0.5)
        self.assertEqual(c.exception.code, "TM-NONFINITE")
        with self.assertRaises(TimingError) as c:
            tc.quantile_r7([1.0], 1.1)
        self.assertEqual(c.exception.code, "TM-QUANTILE")

    def test_pooled_vs_mean_of_round_hand_data(self):
        rounds = [[1, 2, 3], [10, 20, 30]]
        self.assertAlmostEqual(tc.pooled_quantile(rounds, 0.5), 6.5, places=12)
        self.assertAlmostEqual(tc.mean_of_round_quantiles(rounds, 0.5), 11.0, places=12)
        self.assertAlmostEqual(tc.pooled_quantile(rounds, 0.99), 29.5, places=12)
        self.assertAlmostEqual(tc.mean_of_round_quantiles(rounds, 0.99), (2.98 + 29.8) / 2, places=12)

    def test_legacy_mean_of_round_p99_differs_from_pooled(self):
        # One round carries 10 slow windows: mean-of-round-P99 (old column) vs pooled R7.
        r1 = [100.0] * 690 + [200.0] * 10
        r2 = [100.0] * 700
        r3 = [100.0] * 700
        self.assertAlmostEqual(tc.mean_of_round_quantiles([r1, r2, r3], 0.99), 400.0 / 3, places=9)
        self.assertAlmostEqual(tc.pooled_quantile([r1, r2, r3], 0.99), 100.0, places=12)


class CvAndRealtimeTests(unittest.TestCase):
    def test_cv_ddof1_and_strict_threshold(self):
        cv = tc.cv_sample([9.0, 10.0, 11.0])
        self.assertAlmostEqual(cv, 0.1, places=12)
        self.assertFalse(tc.cv_passes(cv))  # exactly 0.10 fails
        self.assertTrue(tc.cv_passes(tc.cv_sample([9.5, 10.0, 10.5])))

    def test_cv_errors(self):
        with self.assertRaises(TimingError) as c:
            tc.cv_sample([1.0])
        self.assertEqual(c.exception.code, "TM-CV-N")
        with self.assertRaises(TimingError) as c:
            tc.cv_sample([-1.0, 1.0])
        self.assertEqual(c.exception.code, "TM-CV-MEAN")

    def test_overrun_is_inclusive_at_1000ms(self):
        self.assertFalse(tc.is_overrun(999.999999))
        self.assertTrue(tc.is_overrun(1000.0))

    def test_three_round_summary_cv_exact_010_fails_and_realtime(self):
        s = tc.three_round_summary([[100.0] * 700, [110.0] * 700, [90.0] * 700])
        self.assertAlmostEqual(s["cv"], 0.1, places=12)
        self.assertFalse(s["cv_pass"])
        self.assertTrue(s["realtime_pass"])
        self.assertAlmostEqual(s["pooled"]["p99_ms"], 110.0, places=9)

    def test_three_round_summary_overrun_and_shape_errors(self):
        bad = [100.0] * 699 + [1000.0]
        s = tc.three_round_summary([bad, [100.0] * 700, [100.0] * 700])
        self.assertEqual(s["overrun_total"], 1)
        self.assertFalse(s["realtime_pass"])
        with self.assertRaises(TimingError) as c:
            tc.three_round_summary([[1.0] * 699, [1.0] * 700, [1.0] * 700])
        self.assertEqual(c.exception.code, "TM-COUNT")
        with self.assertRaises(TimingError) as c:
            tc.three_round_summary([[1.0] * 700, [1.0] * 700])
        self.assertEqual(c.exception.code, "TM-ROUNDS")

    def test_tail_sensitivity_hand_data(self):
        rnd = [200.0] * 400 + [100.0] * 300
        r = tc.tail_sensitivity([rnd, rnd, rnd], tail=300)
        self.assertEqual(r["full"]["n_windows"], 2100)
        self.assertEqual(r["tail_only"]["n_windows"], 900)
        self.assertAlmostEqual(r["full"]["mean_ms"], 110000.0 / 700, places=9)
        self.assertAlmostEqual(r["tail_only"]["mean_ms"], 100.0, places=12)
        self.assertAlmostEqual(r["full"]["pooled_p99_ms"], 200.0, places=12)
        self.assertAlmostEqual(r["tail_only"]["pooled_p99_ms"], 100.0, places=12)
        self.assertAlmostEqual(r["delta"]["pooled_p99_ms_abs"], -100.0, places=12)
        self.assertAlmostEqual(r["delta"]["pooled_p99_ms_rel"], -0.5, places=12)
        with self.assertRaises(TimingError) as c:
            tc.tail_sensitivity([[1.0] * 100] * 3, tail=300)
        self.assertEqual(c.exception.code, "TM-TAIL")


class WindowTimerTests(unittest.TestCase):
    def test_stage_and_gap_arithmetic(self):
        t = make_timer([1000, 1100, 1300, 1700, 1750], [10_000, 10_750])
        one_window(t, 5)
        r = t.finalize()
        self.assertEqual(r.stage_ns(), {"A": (100,), "B": (200,), "C": (400,)})
        self.assertEqual(r.wall_ns(), (750,))
        self.assertEqual(r.gap_ns(), (50,))  # wall - (A+B+C)
        self.assertEqual(r.validate(expected_windows=1), [])

    def test_csv_columns_exact_ns_text_and_done_marker(self):
        t = make_timer([1000, 1100, 1300, 1700, 1750], [10_000, 10_750])
        one_window(t, 5)
        r = t.finalize()
        with tempfile.TemporaryDirectory() as d:
            done = tc.write_outputs(d, r, kind="pilot", r2_id="r2x", plan_id="p1", expected_windows=1)
            rows = read_rows(Path(d) / "per_window.csv")
            self.assertEqual(list(rows[0].keys()), list(tc.PER_WINDOW_HEADER))
            row = rows[0]
            self.assertEqual(row["stage_a_ms"], "0.000100")
            self.assertEqual(row["stage_b_ms"], "0.000200")
            self.assertEqual(row["stage_c_ms"], "0.000400")
            self.assertEqual(row["wall_ms"], "0.000750")
            self.assertEqual(row["gap_ms"], "0.000050")
            self.assertEqual(row["idle_before_ms"], "")
            self.assertEqual((row["window_idx"], row["wrap"], row["overrun"]), ("5", "0", "0"))
            self.assertEqual(row["t_mono_begin_ns"], "10000")
            self.assertEqual(done["files"]["per_window.csv"]["sha256"], sha256_file(Path(d) / "per_window.csv"))
            marker = json.loads((Path(d) / "timing.done.json").read_text())
            self.assertEqual((marker["kind"], marker["r2_id"], marker["plan_id"]), ("pilot", "r2x", "p1"))
            self.assertIn("pid", marker)
            self.assertIn("t_mono_ns", marker)

    def test_wrap_prefill_boundary_block_events(self):
        perf = []
        mono = []
        # window seq: 698, 699, 0 ; boundary falls inside window 699
        t0 = 0
        for _ in range(3):
            perf += [t0, t0 + 100, t0 + 200, t0 + 300, t0 + 4_000_300]
            t0 += 5_000_000
        mono = [0, 5_000_000 + 1, 5_000_000 + 2, 10_000_000, 10_000_000 + 4_000_300 + 1]
        # begin0, end0 | begin1, boundary, end1 | begin2, end2  -> script explicitly
        mono = [10, 20, 100, 150, 200, 250, 1000, 1010]
        t = make_timer(perf, mono, block_threshold_ms=1.0)
        t.begin_window(698)
        for s in ("A", "B", "C"):
            t.mark(s)
        t.end_window()
        t.begin_window(699)
        t.mark_boundary("phase_x")
        for s in ("A", "B", "C"):
            t.mark(s)
        t.end_window()
        t.event("q3_prefill", 0, {"snapshots": 15})
        t.begin_window(0)
        for s in ("A", "B", "C"):
            t.mark(s)
        t.end_window()
        r = t.finalize()
        self.assertEqual(r.wrap_flags(), (0, 0, 1))
        self.assertEqual(r.cross_boundary_flags(), (0, 1, 0))
        kinds = [(e[1], e[2]) for e in r.all_events()]
        self.assertIn(("wrap", 0), kinds)
        self.assertIn(("q3_prefill", 0), kinds)
        self.assertIn(("cross_boundary", 699), kinds)
        self.assertEqual(sum(1 for k, _ in kinds if k == "block"), 3)  # 4 ms gap > 1 ms threshold
        with tempfile.TemporaryDirectory() as d:
            tc.write_outputs(d, r, kind="verification", r2_id="r", plan_id="p")
            lines = [json.loads(x) for x in (Path(d) / "events.jsonl").read_text().splitlines()]
            self.assertEqual([x["t_mono_ns"] for x in lines], sorted(x["t_mono_ns"] for x in lines))
            self.assertTrue(any(x["kind"] == "wrap" and x["detail"] == {"from": 699, "to": 0, "seq": 2} for x in lines))

    def test_non_monotonic_marks_rejected_and_nothing_written(self):
        t = make_timer([1000, 900, 1300, 1700, 1750], [10, 20])  # mark A earlier than begin
        one_window(t, 0)
        r = t.finalize()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(TimingError) as c:
                tc.write_outputs(d, r, kind="run", r2_id="r", plan_id="p")
            self.assertEqual(c.exception.code, "TM-MONO")
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_window_overlap_and_count_and_missing_stage(self):
        t = make_timer([1000, 1100, 1300, 1700, 1750, 1700, 1800, 1900, 2000, 2100], [1, 2, 3, 4])
        one_window(t, 0)
        one_window(t, 1)  # begins at 1700 < previous end 1750
        r = t.finalize()
        self.assertEqual(r.validate()[0][0], "TM-MONO")
        t = make_timer([1000, 1100, 1300, 1700, 1750], [1, 2])
        one_window(t, 0)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(TimingError) as c:
                tc.write_outputs(d, t.finalize(), kind="run", r2_id="r", plan_id="p", expected_windows=700)
            self.assertEqual(c.exception.code, "TM-COUNT")
        t = make_timer([1000, 1100, 1700, 1750], [1, 2])
        t.begin_window(0)
        t.mark("A")
        t.mark("C")  # B never marked
        t.end_window()
        self.assertEqual(t.finalize().validate()[0][0], "TM-STAGE-MISSING")

    def test_state_errors_and_tags(self):
        t = make_timer([1, 2, 3, 4, 5, 6], [1, 2, 3])
        with self.assertRaises(TimingError) as c:
            t.mark("A")
        self.assertEqual(c.exception.code, "TM-STATE")
        t.begin_window(0)
        with self.assertRaises(TimingError) as c:
            t.begin_window(1)
        self.assertEqual(c.exception.code, "TM-STATE")
        with self.assertRaises(TimingError) as c:
            t.finalize()
        self.assertEqual(c.exception.code, "TM-OPEN")
        with self.assertRaises(TimingError) as c:
            t.event("bogus")
        self.assertEqual(c.exception.code, "TM-EVENT-KIND")
        small = WindowTimer(1, clock_ns=Seq([1, 2, 3, 4, 5, 6]), mono_ns=Seq([1, 2, 3, 4]))
        small.begin_window(0)
        small.end_window()
        with self.assertRaises(TimingError) as c:
            small.begin_window(1)
        self.assertEqual(c.exception.code, "TM-OVERFLOW")
        with self.assertRaises(TimingError) as c:
            tc.write_outputs(tempfile.gettempdir(), small.finalize(), kind="trial", r2_id="r", plan_id="p")
        self.assertEqual(c.exception.code, "TM-KIND")
        with self.assertRaises(TimingError) as c:
            WindowTimer(4, stages=("B", "A"))
        self.assertEqual(c.exception.code, "TM-STAGES")

    def test_subset_stages_leave_blank_columns(self):
        t = make_timer([100, 120, 150, 180], [1, 2], stages=("A", "C"))
        t.begin_window(3)
        t.mark("A")
        t.mark("C")
        t.end_window()
        r = t.finalize()
        self.assertEqual(r.gap_ns(), (30,))
        with tempfile.TemporaryDirectory() as d:
            tc.write_outputs(d, r, kind="pilot", r2_id="r", plan_id="p")
            row = read_rows(Path(d) / "per_window.csv")[0]
            self.assertEqual(row["stage_b_ms"], "")
            self.assertEqual(row["stage_c_ms"], "0.000030")

    def test_idle_before_and_overrun_columns(self):
        perf = [0, 10, 20, 30, 1_000_000_000, 1_000_000_500, 1_000_000_600, 1_000_000_700, 1_000_000_800, 1_000_000_900]
        t = make_timer(perf, [1, 2, 3, 4])
        one_window(t, 0)
        one_window(t, 1)
        with tempfile.TemporaryDirectory() as d:
            tc.write_outputs(d, t.finalize(), kind="pilot", r2_id="r", plan_id="p")
            rows = read_rows(Path(d) / "per_window.csv")
            self.assertEqual(rows[0]["overrun"], "1")  # 1000 ms wall counts as overrun
            self.assertEqual(rows[1]["idle_before_ms"], "0.000500")

    def test_gc_hook_records_events_without_formatting(self):
        t = WindowTimer(2)
        t.install_gc_hook()
        t.begin_window(0)
        gc.collect()
        t.mark("A")
        t.mark("B")
        t.mark("C")
        t.end_window()
        r = t.finalize()
        phases = [e[3][0] for e in r.events if e[1] == "gc"]
        self.assertIn("start", phases)
        self.assertIn("stop", phases)
        self.assertNotIn(t._gc_hook, gc.callbacks)

    def test_hot_loop_methods_are_allocation_and_io_free(self):
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WindowTimer")
        hot = {
            n.name: n
            for n in cls.body
            if isinstance(n, ast.FunctionDef)
            and n.name in ("begin_window", "mark", "record_device_stage", "end_window")
        }
        self.assertEqual(set(hot), {"begin_window", "mark", "record_device_stage", "end_window"})
        allowed_calls = {"_mono", "_perf", "_fail_overflow", "_fail_state"}
        for name, fn in hot.items():
            for node in ast.walk(fn):
                self.assertNotIsInstance(node, (ast.JoinedStr, ast.List, ast.Dict, ast.Set, ast.Tuple, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.Lambda), f"{name}: forbidden node {type(node).__name__}")
                if isinstance(node, ast.BinOp):
                    self.assertNotIsInstance(node.op, ast.Mod, f"{name}: % formatting")
                if isinstance(node, ast.Call):
                    f = node.func
                    self.assertIsInstance(f, ast.Attribute, f"{name}: bare call")
                    self.assertIn(f.attr, allowed_calls, f"{name}: calls {f.attr}")

    def test_split_stage_b_cuda_stage_c_and_pred_metadata_csv(self):
        # GPU/TRT path: host marks A only; split B (H2D + D2H) and CUDA event C recorded via record_device_stage/end_window.
        t = make_timer([1000, 1100, 1900, 2000, 2150, 3000], [10_000, 10_900, 20_000, 21_000], stages=("A",))
        t.begin_window(0)
        t.mark("A")
        t.record_device_stage(stage_b_h2d_ns=120, stage_c_device_ns=450, stage_b_d2h_ns=80)
        t.end_window(pred_range_km=2.345, window_center_s=3602.5)
        t.begin_window(1)
        t.mark("A")
        t.end_window(
            pred_range_km=2.456,
            window_center_s=3603.5,
            stage_b_h2d_ns=100,
            stage_b_d2h_ns=50,
            stage_c_device_ns=500,
        )
        r = t.finalize()
        self.assertTrue(r.has_extended_fields)
        self.assertEqual(r.stage_b_total_ns(), (200, 150))
        self.assertEqual(r.stage_ns(), {"A": (100, 150), "B": (200, 150), "C": (450, 500)})
        # wall=(900, 1000); A+B+C=(750, 800) => gap=(150, 200)
        self.assertEqual(r.gap_ns(), (150, 200))
        self.assertEqual(r.pred_range_km, (2.345, 2.456))
        self.assertEqual(r.window_center_s, (3602.5, 3603.5))
        self.assertEqual(r.validate(expected_windows=2), [])
        self.assertEqual(tc.per_window_header(r), tc.PER_WINDOW_EXTENDED_HEADER)
        self.assertEqual(tc.per_window_header(r, extended=False), tc.PER_WINDOW_HEADER)
        with tempfile.TemporaryDirectory() as d:
            done = tc.write_outputs(d, r, kind="pilot", r2_id="r2-gpu", plan_id="p1", expected_windows=2)
            self.assertTrue(done["has_extended_fields"])
            rows = read_rows(Path(d) / "per_window.csv")
            self.assertEqual(list(rows[0].keys()), list(tc.PER_WINDOW_EXTENDED_HEADER))
            self.assertEqual(rows[0]["stage_a_ms"], "0.000100")
            self.assertEqual(rows[0]["stage_b_ms"], "0.000200")
            self.assertEqual(rows[0]["stage_c_ms"], "0.000450")
            self.assertEqual(rows[0]["stage_b_h2d_ms"], "0.000120")
            self.assertEqual(rows[0]["stage_b_d2h_ms"], "0.000080")
            self.assertEqual(rows[0]["stage_c_device_ms"], "0.000450")
            self.assertEqual(float(rows[0]["pred_range_km"]), 2.345)
            self.assertEqual(float(rows[0]["window_center_s"]), 3602.5)
            self.assertEqual(rows[1]["gap_ms"], "0.000200")

    def test_extended_fields_validation_rejects_negative_and_nonfinite(self):
        t = make_timer([1000, 1100, 1500], [10, 20], stages=("A",))
        t.begin_window(0)
        t.mark("A")
        t.end_window(stage_b_h2d_ns=-5, pred_range_km=float("nan"))
        problems = t.finalize().validate()
        codes = {p[0] for p in problems}
        self.assertIn("TM-MONO", codes)
        self.assertIn("TM-NONFINITE", codes)

    def test_wrap_flags_distinguish_legal_wrap_from_backward_jump(self):
        # Sequence: 50 -> 10 (backward), 698 -> 0 (backward), 699 -> 1 (backward), 699 -> 0 (legal wrap)
        seq = (50, 10, 698, 0, 699, 1, 699, 0)
        perf = []
        mono = []
        for i in range(len(seq)):
            b = i * 1000
            perf += [b, b + 10, b + 20, b + 30, b + 40]
            mono += [b, b + 40]
        t = WindowTimer(len(seq), clock_ns=Seq(perf), mono_ns=Seq(mono))
        for w in seq:
            one_window(t, w)
        r = t.finalize()
        self.assertEqual(r.wrap_flags(), (0, 0, 0, 0, 0, 0, 0, 1))
        self.assertEqual(r.backward_jump_flags(), (0, 1, 0, 1, 0, 1, 0, 0))
        self.assertEqual(
            r.transition_kinds(),
            ("backward", "jump", "backward", "jump", "backward", "jump", "wrap"),
        )
        derived_kinds = [(e[1], e[2]) for e in r.derived_events()]
        self.assertEqual(derived_kinds.count(("wrap", 0)), 1)
        self.assertEqual(sum(1 for k, _ in derived_kinds if k == "backward_jump"), 3)

    def test_legacy_runner_formats_strings_inside_timed_loop(self):
        # Counter-example kept from R1: row strings are formatted between timed windows.
        src = inspect.getsource(jetson_runner._worker_latency)
        self.assertIn("rows_csv.append", src)
        self.assertIn(":.6f}", src)
        new_hot = inspect.getsource(WindowTimer.end_window)
        self.assertNotIn(":.6f", new_hot)

    def test_real_clock_smoke(self):
        t = WindowTimer(2000)
        for i in range(2000):
            t.begin_window(i % 700)
            t.mark("A")
            t.mark("B")
            t.mark("C")
            t.end_window()
        r = t.finalize()
        self.assertEqual(r.validate(expected_windows=2000), [])
        self.assertTrue(all(g >= 0 for g in r.gap_ns()))


class WarmupTests(unittest.TestCase):
    @staticmethod
    def series(values, step_s=0.1):
        ts = [int(round(i * step_s * 1e9)) for i in range(len(values))]
        return list(values), ts

    def test_insufficient_windows_and_span(self):
        w, ts = self.series([10.0] * 10)
        v = tc.WarmupPolicy().evaluate(w, ts)
        self.assertEqual(v.status, "insufficient")
        self.assertEqual(len(v.reasons), 2)
        self.assertFalse(v.p99_assessed)
        w, ts = self.series([10.0] * 40, step_s=0.05)  # 40 windows but only 2 s
        v = tc.WarmupPolicy().evaluate(w, ts)
        self.assertEqual(v.status, "insufficient")
        self.assertIn("span", v.reasons[0])

    def test_p99_not_claimed_with_small_segments(self):
        w, ts = self.series([10.0] * 120)  # 3 segments of 40 windows < 100
        v = tc.WarmupPolicy().evaluate(w, ts)
        self.assertEqual(v.status, "insufficient")
        self.assertIsNone(v.p99_converged)
        self.assertIn("P99", v.reasons[-1])
        v2 = tc.WarmupPolicy(require_p99=False).evaluate(w, ts)
        self.assertEqual(v2.status, "stable")
        self.assertIsNone(v2.p99_converged)
        self.assertFalse(v2.p99_assessed)

    def test_stable_with_p99_assessed(self):
        w, ts = self.series([10.0] * 120)
        v = tc.WarmupPolicy(p99_min_windows=20).evaluate(w, ts)
        self.assertEqual(v.status, "stable")
        self.assertTrue(v.p99_assessed and v.p99_converged)
        self.assertEqual(v.params["parameter_status"], "candidate")

    def test_ramp_is_unstable(self):
        w, ts = self.series([20.0] * 40 + [10.0] * 80)
        v = tc.WarmupPolicy(p99_min_windows=20).evaluate(w, ts)
        self.assertEqual(v.status, "unstable")
        self.assertIn("mean differs beyond tolerance", v.reasons)

    def test_head_versus_longer_tail_catches_slow_drift(self):
        w, ts = self.series([10.0] * 40 + [10.4] * 40 + [10.8] * 40)
        v = tc.WarmupPolicy(p99_min_windows=20).evaluate(w, ts)
        by = {c["pair"]: c for c in v.comparisons}
        self.assertTrue(by["seg0-seg1"]["mean_ok"] and by["seg1-seg2"]["mean_ok"])
        self.assertFalse(by["head-vs-later"]["mean_ok"])
        self.assertEqual(v.status, "unstable")

    def test_frequency_attribution_only_when_recorded(self):
        w, ts = self.series([10.0] * 120)
        v = tc.WarmupPolicy(p99_min_windows=20).evaluate(w, ts)
        self.assertFalse(v.freq_assessed)
        self.assertFalse(v.freq_attribution_allowed)
        freq = [600.0] * 40 + [1000.0] * 80
        v = tc.WarmupPolicy(p99_min_windows=20).evaluate(w, ts, freq_hz=freq)
        self.assertTrue(v.freq_assessed)
        self.assertEqual(v.status, "unstable")
        self.assertIn("recorded frequency not settled", v.reasons)
        v = tc.WarmupPolicy(p99_min_windows=20).evaluate(w, ts, freq_hz=[1000.0] * 120)
        self.assertEqual(v.status, "stable")
        self.assertTrue(v.freq_attribution_allowed)

    def test_bad_inputs(self):
        with self.assertRaises(TimingError) as c:
            tc.WarmupPolicy().evaluate([1.0, 2.0], [5, 4])
        self.assertEqual(c.exception.code, "TM-MONO")
        with self.assertRaises(TimingError) as c:
            tc.WarmupPolicy().evaluate([1.0, 2.0], [10, 20], t_end_ns=[9, 25])
        self.assertEqual(c.exception.code, "TM-MONO")
        with self.assertRaises(TimingError) as c:
            tc.WarmupPolicy(n_segments=1)
        self.assertEqual(c.exception.code, "TM-WARMUP-PARAM")

    def test_span_never_mixes_perf_wall_with_monotonic_begin(self):
        # Counterexample: walls[-1] is 6000 ms (6s), but monotonic begin timestamps are identical => span MUST be 0s.
        w = [6000.0] * 120
        ts = [1_000_000] * 120
        v = tc.WarmupPolicy(min_seconds=5.0, p99_min_windows=20).evaluate(w, ts)
        self.assertEqual(v.status, "insufficient")
        self.assertEqual(v.span_s, 0.0)
        self.assertTrue(any("span" in r for r in v.reasons))
        # Using monotonic t_end_ns on the same clock properly reports monotonic span.
        te = [1_000_000 + (i + 1) * 50_000_000 for i in range(120)]
        v2 = tc.WarmupPolicy(min_seconds=5.0, p99_min_windows=20).evaluate([10.0] * 120, ts, t_end_ns=te)
        self.assertAlmostEqual(v2.span_s, 6.0, places=6)
        self.assertEqual(v2.status, "stable")

    def test_coinciding_timestamps_do_not_collapse_to_segment_zero(self):
        # With min_seconds=0 and all identical begin timestamps, windows distribute evenly across segments.
        ts = [5_000_000] * 120
        v_flat = tc.WarmupPolicy(min_seconds=0.0, p99_min_windows=20).evaluate([10.0] * 120, ts)
        self.assertEqual(v_flat.status, "stable")
        self.assertEqual([(c["n_a"], c["n_b"]) for c in v_flat.comparisons[:2]], [(40, 40), (40, 40)])
        v_ramp = tc.WarmupPolicy(min_seconds=0.0, p99_min_windows=20).evaluate([20.0] * 40 + [10.0] * 80, ts)
        self.assertEqual(v_ramp.status, "unstable")


class ObserverOverheadTests(unittest.TestCase):
    @staticmethod
    def _run(mean_ms: float, p99_ms: float | None = None, n: int = 100) -> list[float]:
        if p99_ms is None or p99_ms == mean_ms:
            return [mean_ms] * n
        # Place tail at last element so R7 P99 is controlled while mean stays predictable.
        xs = [mean_ms] * (n - 1) + [p99_ms]
        return xs

    def test_aa_noise_mean_and_p99_separate(self):
        aa = tc.analyze_aa_noise(
            [
                ([10.0] * 98 + [20.0, 20.0], [10.0] * 98 + [20.6, 20.6]),  # mean ~+0.12%, p99 = +3.0%
                ([10.0] * 100, [10.05] * 100),  # mean +0.5%, p99 +0.5%
            ],
            tol_pct=2.0,
        )
        self.assertFalse(aa["mean"]["covers_tolerance"])
        self.assertTrue(aa["p99"]["covers_tolerance"])
        self.assertTrue(aa["covers_tolerance_any"])
        self.assertAlmostEqual(aa["mean"]["max_abs_rel_pct"], 0.5, places=6)
        self.assertAlmostEqual(aa["p99"]["max_abs_rel_pct"], 3.0, places=6)

    def test_balanced_ab_ba_pass_with_low_aa_noise(self):
        aa = tc.analyze_aa_noise([([10.0] * 100, [10.05] * 100), ([10.0] * 100, [9.97] * 100)], tol_pct=2.0)
        pairs = [
            ([10.0] * 100, [10.04] * 100),  # +0.4%
            ([10.0] * 100, [10.06] * 100),  # +0.6%
            ([10.0] * 100, [10.05] * 100),  # +0.5%
            ([10.0] * 100, [10.05] * 100),  # +0.5%
        ]
        res = tc.analyze_observer_ab_ba(pairs, aa_noise=aa, tol_pct=2.0)
        self.assertEqual(res["overall_status"], tc.OBSERVER_PASS)
        self.assertEqual(res["mean"]["status"], tc.OBSERVER_PASS)
        self.assertEqual(res["p99"]["status"], tc.OBSERVER_PASS)
        self.assertTrue(res["is_canonical_abba"])
        self.assertFalse(res["overhead_subtraction_allowed"])
        self.assertEqual(res["orders"], ["AB", "BA", "BA", "AB"])
        self.assertAlmostEqual(res["mean"]["worst_pair"]["rel_pct"], 0.6, places=6)

    def test_aa_noise_dominates_blocks_pass(self):
        aa = tc.analyze_aa_noise([([10.0] * 100, [10.25] * 100)], tol_pct=2.0)  # 2.5% A/A noise >= 2% tol
        pairs = [([10.0] * 100, [10.02] * 100) for _ in range(4)]
        res = tc.analyze_observer_ab_ba(pairs, aa_noise=aa, tol_pct=2.0)
        self.assertEqual(res["overall_status"], tc.OBSERVER_INCONCLUSIVE_NOISE_DOMINATED)
        self.assertEqual(res["mean"]["status"], tc.OBSERVER_INCONCLUSIVE_NOISE_DOMINATED)

    def test_fail_exceeds_tolerance_and_crosses_boundary(self):
        aa = tc.analyze_aa_noise([([10.0] * 100, [10.01] * 100)], tol_pct=2.0)
        # All pairs strictly > +2% => FAIL_EXCEEDS_TOLERANCE
        high = [([10.0] * 100, [10.30] * 100), ([10.0] * 100, [10.25] * 100), ([10.0] * 100, [10.35] * 100), ([10.0] * 100, [10.28] * 100)]
        r_fail = tc.analyze_observer_ab_ba(high, aa_noise=aa, tol_pct=2.0)
        self.assertEqual(r_fail["overall_status"], tc.OBSERVER_FAIL_EXCEEDS_TOLERANCE)
        # Straddles +2% boundary => INCONCLUSIVE_CROSSES_BOUNDARY
        straddle = [([10.0] * 100, [10.05] * 100), ([10.0] * 100, [10.10] * 100), ([10.0] * 100, [10.15] * 100), ([10.0] * 100, [10.25] * 100)]
        r_cross = tc.analyze_observer_ab_ba(straddle, aa_noise=aa, tol_pct=2.0)
        self.assertEqual(r_cross["overall_status"], tc.OBSERVER_INCONCLUSIVE_CROSSES_BOUNDARY)

    def test_anti_cancellation_never_passes_canceling_pairs(self):
        aa = tc.analyze_aa_noise([([10.0] * 100, [10.01] * 100)], tol_pct=2.0)
        # Mean rel_pct is 0.0%, yet every pair is ±3.0% => MUST FAIL, never PASS!
        cancel_all = [
            ([10.0] * 100, [10.30] * 100),
            ([10.0] * 100, [9.70] * 100),
            ([10.0] * 100, [9.70] * 100),
            ([10.0] * 100, [10.30] * 100),
        ]
        res = tc.analyze_observer_ab_ba(cancel_all, aa_noise=aa, tol_pct=2.0)
        self.assertAlmostEqual(res["mean"]["mean_rel_pct"], 0.0, places=9)
        self.assertTrue(res["mean"]["sign_cancellation_detected"])
        self.assertEqual(res["mean"]["status"], tc.OBSERVER_FAIL_EXCEEDS_TOLERANCE)
        self.assertEqual(res["overall_status"], tc.OBSERVER_FAIL_EXCEEDS_TOLERANCE)
        # Mixed cancellation straddling boundary: [-2.5%, +0.5%, -0.5%, +2.5%] => INCONCLUSIVE_CROSSES_BOUNDARY
        cancel_mix = [
            ([10.0] * 100, [9.75] * 100),
            ([10.0] * 100, [10.05] * 100),
            ([10.0] * 100, [9.95] * 100),
            ([10.0] * 100, [10.25] * 100),
        ]
        res2 = tc.analyze_observer_ab_ba(cancel_mix, aa_noise=aa, tol_pct=2.0)
        self.assertNotEqual(res2["overall_status"], tc.OBSERVER_PASS)
        self.assertTrue(res2["mean"]["sign_cancellation_detected"])
        self.assertEqual(res2["mean"]["status"], tc.OBSERVER_INCONCLUSIVE_CROSSES_BOUNDARY)

    def test_p99_failure_not_masked_by_passing_mean_and_forbids_subtraction_and_unbalanced(self):
        aa = tc.analyze_aa_noise([([10.0] * 100, [10.01] * 100)], tol_pct=2.0)
        # Mean delta is tiny (~+0.20%) while P99 jumps +5.0% on every pair
        pairs = [([10.0] * 98 + [20.0, 20.0], [10.0] * 98 + [21.0, 21.0]) for _ in range(4)]
        res = tc.analyze_observer_ab_ba(pairs, aa_noise=aa, tol_pct=2.0)
        self.assertEqual(res["mean"]["status"], tc.OBSERVER_PASS)
        self.assertEqual(res["p99"]["status"], tc.OBSERVER_FAIL_EXCEEDS_TOLERANCE)
        self.assertEqual(res["overall_status"], tc.OBSERVER_FAIL_EXCEEDS_TOLERANCE)
        with self.assertRaises(TimingError) as c:
            tc.analyze_observer_ab_ba(pairs, allow_overhead_subtraction=True)
        self.assertEqual(c.exception.code, "TM-OBS-NO-SUBTRACT")
        with self.assertRaises(TimingError) as c:
            tc.analyze_observer_ab_ba(pairs, orders=("AB", "AB", "AB", "BA"))
        self.assertEqual(c.exception.code, "TM-OBS-ORDER")


class ResolutionProbeTests(unittest.TestCase):
    class World:
        def __init__(self, read_cost, call_costs):
            self.t = 0
            self.read_cost = read_cost
            self.costs = iter(call_costs)

        def clock(self):
            v = self.t
            self.t += self.read_cost
            return v

        def workload(self):
            self.t += next(self.costs)

    def test_bound_is_max_of_empty_p95_and_repeat_diff_p95(self):
        w = self.World(0, [1000, 1000, 1000, 1000, 1000, 1200, 1000, 1400])
        res = tc.resolution_probe(w.workload, block_len=1, n_blocks=4, clock_ns=w.clock, tick_reads=10)
        self.assertEqual(res.empty_p95_ms, 0.0)
        self.assertAlmostEqual(res.repeat_abs_diff_p95_ms, 3.7e-4, places=12)
        self.assertAlmostEqual(res.bound_ms, 3.7e-4, places=12)
        self.assertIsNone(res.clock_tick_ns)
        self.assertEqual(res.to_dict()["n_blocks"], 4)

    def test_empty_block_overhead_dominates_and_scales_by_block_len(self):
        w = self.World(100, [5000] * 40)
        res = tc.resolution_probe(w.workload, block_len=10, n_blocks=2, clock_ns=w.clock, tick_reads=10)
        # empty block: two reads 100 ns apart -> 100 ns / 10 calls = 1e-5 ms per window
        self.assertAlmostEqual(res.empty_p95_ms, 1e-5, places=12)
        self.assertEqual(res.clock_tick_ns, 100)
        self.assertAlmostEqual(res.bound_ms, 1e-5, places=12)

    def test_probe_needs_two_blocks(self):
        with self.assertRaises(TimingError) as c:
            tc.resolution_probe(lambda: None, block_len=1, n_blocks=1)
        self.assertEqual(c.exception.code, "TM-PROBE-PARAM")

    def test_classify_paired_difference(self):
        self.assertEqual(tc.classify_paired_difference([0.5, 0.6, 0.7], 0.1), "RESOLVED")
        self.assertEqual(tc.classify_paired_difference([0.05, 0.06, -0.04], 0.1), "UNRESOLVED_WITHIN_BOUND")
        self.assertEqual(tc.classify_paired_difference([0.5, 0.6, -0.4], 0.1), "UNRESOLVED_DIRECTION")


class FunctionalSequenceTests(unittest.TestCase):
    def test_sequence_and_transition_kinds(self):
        self.assertEqual(tc.functional_window_sequence(), (0, 1, 2, 57, 698, 699, 0))
        r = tc.validate_functional_sequence((0, 1, 2, 57, 698, 699, 0), wrap_events=[6])
        self.assertEqual(r["transitions"], ["step", "step", "jump", "jump", "step", "wrap"])

    def test_error_codes(self):
        with self.assertRaises(TimingError) as c:
            tc.validate_functional_sequence((0, 1, 2, 57, 698, 699))
        self.assertEqual(c.exception.code, "FS-LEN")
        with self.assertRaises(TimingError) as c:
            tc.validate_functional_sequence((0, 1, 2, 698, 57, 699, 0))
        self.assertEqual(c.exception.code, "FS-ORDER")
        with self.assertRaises(TimingError) as c:
            tc.validate_functional_sequence((0, 1, 2, 57, 698, 700, 0))
        self.assertEqual(c.exception.code, "FS-RANGE")
        with self.assertRaises(TimingError) as c:
            tc.validate_functional_sequence((0, 1, 2, 57, 698, 699, 0), wrap_events=[])
        self.assertEqual(c.exception.code, "FS-WRAP-MISSING")

    def test_run_through_timer(self):
        n = len(tc.FUNCTIONAL_WINDOW_SEQUENCE)
        perf = []
        for i in range(n):
            b = i * 1000
            perf += [b, b + 1, b + 2, b + 3, b + 4]
        t = make_timer(perf, list(range(1, 2 * n + 1)))
        for idx in tc.FUNCTIONAL_WINDOW_SEQUENCE:
            one_window(t, idx)
        r = tc.validate_functional_run(t.finalize())
        self.assertTrue(r["ok"])


class StaticChecks(unittest.TestCase):
    def test_python310_syntax_and_stdlib_only(self):
        text = MODULE_PATH.read_text(encoding="utf-8")
        tree = ast.parse(text, feature_version=(3, 10))
        stdlib = set(sys.stdlib_module_names)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    self.assertTrue(top in stdlib or top == "scripts", a.name)
                    self.assertNotEqual(top, "tomllib")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertTrue(top in stdlib or top == "scripts", node.module)
                self.assertNotEqual(top, "tomllib")
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, ("file_digest", "trapezoid", "UTC"))
            elif isinstance(node, ast.Match if hasattr(ast, "Match") else ()):
                self.fail("match statement is not allowed")
            elif isinstance(node, ast.TryStar if hasattr(ast, "TryStar") else ()):
                self.fail("except* is not allowed")


if __name__ == "__main__":
    unittest.main()
