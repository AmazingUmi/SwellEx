"""Offline evidence and rejection checks for the P2 timing gates."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.remote_workflow.jetson_pack.verification import observer as pt, artifacts as pp


class WarmupTests(unittest.TestCase):
    candidates = [dict(windows=100, min_seconds=10), dict(windows=20, min_seconds=5)]

    def trace(self, n=1500, step=10):
        rows = [dict(t_begin_ns=i * step * 10**6, t_end_ns=(i + 1) * step * 10**6, wall_ms=step)
                for i in range(n)]
        freq = [dict(t_mono_ns=i * 100_000_000, gpu_freq_hz=600_000_000)
                for i in range(n * step // 100 + 1)]
        return rows, freq

    def evaluate(self, rows, freq):
        return pp.evaluate_warmup(rows, freq, self.candidates, interval_ms=100)

    def test_both_thresholds_and_shortest(self):
        rows, freq = self.trace()
        got = self.evaluate(rows, freq)
        self.assertEqual(got["selected_warmup"], self.candidates[1])
        for i, candidate in enumerate(got["candidate_verdicts"]):
            self.assertEqual(candidate["warmup_windows"], [1000, 500][i])
            self.assertEqual(candidate["evaluation_start_ns"], [10, 5][i] * 10**9)
            self.assertEqual(candidate["verdict"]["n_windows"], [500, 1000][i])
            self.assertTrue(candidate["verdict"]["p99_converged"])
        got = pp.evaluate_warmup(rows, freq, [800], interval_ms=100)
        self.assertEqual(got["candidate_verdicts"][0]["evaluation_start_ns"], 8 * 10**9)

    def test_timing_and_sample_shortfalls(self):
        for n, step in [(300, 4), (1499, 10), (300, 50)]:
            got = self.evaluate(*self.trace(n, step))
            self.assertIsNone(got["selected_warmup"])
            self.assertTrue(all(r["verdict"]["status"] == "insufficient" for r in got["candidate_verdicts"]))
        got = self.evaluate(*self.trace(750, 20))
        first, second = got["candidate_verdicts"]
        self.assertIsNone(first["verdict"]["p99_converged"])
        self.assertEqual(second["verdict"]["status"], "stable")

    def test_early_drift_rejects_only_affected_candidate(self):
        rows, freq = self.trace()
        for p in freq[:100]:
            p["gpu_freq_hz"] = 300_000_000
        # Ignore high loading/teardown frequencies outside the evaluation slice.
        freq.append(dict(t_mono_ns=16 * 10**9, gpu_freq_hz=999_000_000))
        got = self.evaluate(rows, freq)
        self.assertEqual(got["selected_warmup"], self.candidates[0])
        self.assertEqual(got["candidate_verdicts"][1]["verdict"]["status"], "unstable")
        self.assertEqual(got["candidate_verdicts"][0]["verdict"]["max_match_distance_ns"], 45_000_000)

    def test_drift_in_latency_detected(self):
        rows, freq = self.trace()
        for i in range(1100, 1500):
            rows[i].update(t_begin_ns=(11000 + (i - 1100) * 8) * 10**6,
                           t_end_ns=(11000 + (i - 1099) * 8) * 10**6, wall_ms=8)
        for i in range(100):
            rows.append(dict(t_begin_ns=(14200 + i * 8) * 10**6,
                             t_end_ns=(14208 + i * 8) * 10**6, wall_ms=8))
        verdict = self.evaluate(rows, freq)["candidate_verdicts"][0]["verdict"]
        self.assertEqual(verdict["status"], "unstable")
        self.assertFalse(verdict["p99_converged"])

    def test_missing_frequency_or_gaps(self):
        rows, freq = self.trace()
        for trace in ([], freq[:30], freq[::8], freq[:130] + freq[136:]):
            got = self.evaluate(rows, trace)
            self.assertIsNone(got["selected_warmup"])
            self.assertFalse(got["candidate_verdicts"][0]["verdict"]["freq_attribution_allowed"])

    def test_reject_tampering(self):
        rows, freq = self.trace()
        with self.assertRaises(ValueError):
            self.evaluate(rows, freq[::-1])
        rows[30]["t_begin_ns"] = rows[0]["t_begin_ns"]
        with self.assertRaises(ValueError):
            self.evaluate(rows, freq)


class ObserverTests(unittest.TestCase):
    @staticmethod
    def pairs():
        def worker(pid, flag):
            return dict(worker_pid=pid, start_ticks=pid * 10, observer=flag, start_tj_c=51.0,
                        process_cpu_ns=1_500_000_000, process_wall_ns=2_500_000_000,
                        backend="cpu1", precision_info={"torch_num_threads": 1})

        return [dict(order=order, a_ms=[3.] * 600, b_ms=[3.] * 600,
                     a_worker=worker(2*i + 1, "off"), b_worker=worker(2*i + 2, "off" if i < 2 else "on"))
                for i, order in enumerate(["AA", "AA", "AB", "BA", "BA", "AB"])]

    def test_complete_and_incomplete(self):
        pairs = self.pairs()
        got = pt.evaluate_observer(pairs)
        self.assertEqual(got["recommendation"], "candidate")
        self.assertEqual(got["workers"][0]["a"]["worker_cpu_pct_one_core"], 60.)
        self.assertEqual(pt.evaluate_observer(pairs[:-1])["recommendation"], "separate_latency_power")
        pairs[2], pairs[3] = pairs[3], pairs[2]
        self.assertTrue(pt.evaluate_observer(pairs)["evidence_errors"])

    def test_bad_worker_evidence(self):
        for field, value in (("start_tj_c", 54.1), ("start_tj_c", None), ("process_cpu_ns", 0),
                             ("process_wall_ns", 1), ("observer", "off"), ("backend", "trt_accel"),
                             ("precision_info", {"torch_num_threads": 2})):
            pairs = self.pairs()
            pairs[4]["b_worker"][field] = value
            got = pt.evaluate_observer(pairs)
            self.assertTrue(got["evidence_errors"])
            self.assertEqual(got["recommendation"], "separate_latency_power")

    def test_noise_and_cancellation(self):
        pairs = self.pairs()
        pairs[0]["b_ms"] = [3.09] * 600
        got = pt.evaluate_observer(pairs)
        self.assertTrue(got["analysis"]["mean"]["aa_covers_tolerance"])
        self.assertEqual(got["recommendation"], "separate_latency_power")
        pairs = self.pairs()
        for pair, delta in zip(pairs[2:], [.09, -.09, .09, -.09]):
            pair["b_ms"] = [3. + delta] * 600
        got = pt.evaluate_observer(pairs)
        self.assertTrue(got["analysis"]["mean"]["sign_cancellation_detected"])
        self.assertEqual(got["recommendation"], "separate_latency_power")

    def test_p99_independent_gate(self):
        pairs = self.pairs()
        for pair in pairs[2:]:
            pair["b_ms"][-10:] = [3.2] * 10
        got = pt.evaluate_observer(pairs)
        self.assertEqual(got["analysis"]["mean"]["status"], "PASS")
        self.assertNotEqual(got["analysis"]["p99"]["status"], "PASS")
        self.assertEqual(got["recommendation"], "separate_latency_power")

    def test_published_aa_prefix(self):
        with TemporaryDirectory() as root:
            tid = "aa"
            directory = Path(root) / tid
            directory.mkdir()
            item = dict(task_id=tid, experiment_kind="observer_aa", order="AA", backend="cpu1",
                        loader="legacy_checkpoint", mode="15W", config_id="cpk_Q3_sparse",
                        calibration_parameters=dict(observer_v2=True), window_indices=dict(start=0, count=600),
                        warmup_policy=dict(windows=20, min_seconds=5))
            meta = dict(backend="cpu1", config_id="cpk_Q3_sparse", a1_pid=1, a2_pid=2, loader_variant=item["loader"],
                        window_count=600, window_start=0, warmup_windows=20,
                        warmup_min_seconds=5, virtual_clock=True, order="AA")
            pair = self.pairs()[0]
            summary = dict(task_id=tid, status="PASS", mode="15W", execution_env="simulation",
                           r2_id="r2", plan_id="plan", effective_parameters=meta,
                           passes=[pair["a_worker"], pair["b_worker"]], files={})
            for i, name in enumerate(("per_window.csv", "repeat_per_window.csv")):
                path = directory / name
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["seq_idx", "window_idx", "wall_ms", "t_begin_ns", "t_end_ns"])
                    for k in range(600):
                        begin = (i * 600 + k) * 3_000_000
                        writer.writerow([k, k, 3, begin, begin + 3_000_000])
                summary["files"][name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            (directory / "timing.done.json").write_text(json.dumps(summary))
            self.assertEqual(pt.observer_report([{}], Path(root)), {})
            got = pt.observer_report([item], Path(root))
            self.assertEqual(got["cpu1"]["recommendation"], "separate_latency_power")
            (directory / "per_window.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                pt.observer_report([item], Path(root))
