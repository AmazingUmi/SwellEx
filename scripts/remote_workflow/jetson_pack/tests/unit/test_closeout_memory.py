"""Offline tests for whole-read coverage of Topic 11 memory observations."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.remote_workflow.jetson_pack.verification import artifacts as ea
from scripts.remote_workflow.jetson_pack.dispatch import plan as ep
from scripts.remote_workflow.jetson_pack.benchmark import runner
from scripts.remote_workflow.jetson_pack.measurement import memory_probe as mp


# Keep the low bit significant beyond the range of exact binary64 integers.
ORIGIN = (1 << 54) + 1
MS = 1_000_000


def row(ms, rss=100, *, read_ns=MS, **kwargs):
    return dict(t_mono_ns=ORIGIN + ms * MS, read_ns=read_ns, vm_rss_bytes=rss,
                vm_hwm_bytes=1000, mem_available_bytes=2000, swap_free_bytes=500,
                pid=7, pid_ok=1, proc_gone=0, threads=1, start_ticks=44,
                requested_interval_ms=10, **kwargs)


def events(**times):
    return [dict(phase=phase, t_mono_ns=ORIGIN + ms * MS, pid=7)
            for phase, ms in times.items()]


def as_csv(rows):
    return [{k: str(v) for k, v in r.items()} for r in rows]


class CompleteReadTests(unittest.TestCase):
    def test_backend_table_separates_cuda_rss_and_low_system_available(self):
        records = [dict(pid=i, start_ticks=44, status="ok", round=i, mem_available_min_bytes=free,
                        startup_sampled_rss_max_bytes=100, torch_cuda_allocated_bytes=20,
                        torch_cuda_allocated_peak_bytes=35, torch_cuda_reserved_bytes=40,
                        torch_cuda_reserved_peak_bytes=45) for i, free in enumerate((120, 155), start=1)]
        summary, = mp.memory_by_backend_rows(records)
        self.assertEqual(summary["startup_max_is_sampling_lower_bound"], 1)
        self.assertEqual(summary["mem_available_min_worst_bytes"], 120)
        self.assertEqual(summary["startup_sampled_rss_max_worst_bytes"], 100)
        self.assertEqual(summary["torch_cuda_allocated_typical_bytes"], 20)
        self.assertEqual(summary["torch_cuda_reserved_typical_bytes"], 40)
        self.assertEqual(summary["torch_cuda_allocated_peak_worst_bytes"], 35)
        self.assertEqual(summary["torch_cuda_reserved_peak_worst_bytes"], 45)

    def test_exact_edges_and_crossings_hold_to_nanosecond_precision(self):
        rows = [row(9), row(9, read_ns=MS+1), row(10, 12, read_ns=20*MS),
                row(20, 13), row(29, read_ns=MS+1), row(30)]
        bounds = (ORIGIN + 10*MS, ORIGIN + 30*MS)
        self.assertEqual([mp.sample_coverage(r, *bounds) for r in rows],
                         ["outside", "partial", "complete", "complete", "partial", "outside"])
        values, counts = ea._rss_window(as_csv(rows), *bounds)
        self.assertEqual(values, [12, 13])
        self.assertEqual(counts, mp.coverage_counts(rows, *bounds))

    def test_empty_trace_never_confirms_a_window(self):
        self.assertIn(mp.F_NO_SAMPLES, mp.analyze_trace([], [])["failure_codes"])
        self.assertEqual(ea._rss_window([], 0, 1)[0], [])
        with self.assertRaises(ValueError):
            ea._check_rss_process([], 7, 44, 10)

    def test_missing_invalid_and_overflowed_durations_fail_closed(self):
        missing = row(15)
        del missing["read_ns"]
        bad = (0, -1, None, "", "NaN", "1.0", True, 1.25, float("inf"), 2**63-1)
        for r in [missing] + [row(15, read_ns=v) for v in bad]:
            with self.subTest(duration=r.get("read_ns")):
                self.assertEqual(mp.sample_coverage(r, ORIGIN, ORIGIN+30*MS), "invalid")
                self.assertIn(mp.F_MISSING_FIELD, mp.analyze_trace([r], [])["failure_codes"])
                with self.assertRaises(ValueError):
                    ea._rss_span(as_csv([r])[0])

    def test_pid_change_and_same_pid_new_start_ticks_rejected(self):
        for bad in (dict(pid=8), dict(start_ticks=45), dict(start_ticks=""), dict(pid_ok=0)):
            with self.subTest(bad=bad):
                rows = [row(0, final_read=0), dict(row(10, final_read=1), **bad)]
                result = mp.analyze_trace(rows, [], expected_pid=7, expected_start_ticks=44)
                self.assertIn(mp.F_PID_MISMATCH, result["failure_codes"])
                with self.assertRaises(ValueError):
                    ea._check_rss_process(as_csv(rows), 7, 44, 10)

    def test_partial_startup_and_steady_reads_do_not_inflate_phase_statistics(self):
        phases = dict(process_start=0, ready_for_input=20, steady_start=40, pre_exit=80)
        rows = [row(5), row(19, 800, read_ns=MS+1), row(39, 850, read_ns=MS+1),
                row(50, 150), row(70, 170), row(79, 900, read_ns=MS+1), row(81, final_read=1)]
        result = mp.analyze_trace(rows, events(**phases), required_phases=tuple(phases))
        self.assertTrue(result["ok"], result["failures"])
        self.assertTrue(result["startup_max_is_sampling_lower_bound"])
        self.assertEqual(result["startup_sampled_max_bytes"], 100)
        self.assertEqual(result["startup_coverage"]["partial"], 1)
        self.assertEqual(result["steady_coverage"]["partial"], 2)
        self.assertEqual(result["steady_state"]["rss_median_bytes"], 160)
        self.assertEqual(result["steady_state"]["rss_p95_bytes"], 169)
        self.assertEqual(result["phase_sampled_max"]["steady_start"]["rss_max_bytes"], 170)
        self.assertEqual(result["sampled_rss_max_bytes"], 900)
        self.assertEqual(result["vmhwm_final_bytes"], 1000)
        self.assertEqual(result["peak_coverage"]["unobserved_gap_bytes"], 100)
        no_steady = mp.analyze_trace(rows[:3]+rows[-2:], events(**phases), required_phases=tuple(phases))
        self.assertIn(mp.F_NO_SAMPLES, no_steady["failure_codes"])
        self.assertIsNone(no_steady["steady_state"])

    def test_short_pulse_is_missed_when_only_partial_reads_see_the_step(self):
        cal = mp.PulseCalibrator(hold_ms_grid=(20,), repeats=1)
        spec = cal.cpu_specs()[0]
        marker = events(interpreter_ready=0, pulse_alloc_begin=20, pulse_hold_begin=30,
                        pulse_release=50, pulse_release_done=60, pre_exit=80)
        rows = [row(0), row(10), row(19, 200, read_ns=MS+1), row(29, 200, read_ns=MS+1),
                row(49, 200, read_ns=MS+1), row(59, 200, read_ns=MS+1), row(70)]
        missed = cal.evaluate_pulse(rows, marker, spec, expected_bytes=100)
        self.assertFalse(missed["detected"])
        self.assertEqual(missed["n_samples_in_window"], 0)
        self.assertEqual(missed["baseline_rss_bytes"], 100)
        self.assertEqual(missed["coverage"]["hold"]["partial"], 2)
        self.assertEqual(missed["coverage"]["post"]["partial"], 1)
        self.assertEqual(missed["coverage"]["post"]["complete"], 1)
        rows.insert(4, row(40, 200))
        self.assertTrue(cal.evaluate_pulse(rows, marker, spec, expected_bytes=100)["detected"])
        rows[4]["start_ticks"] += 1
        self.assertFalse(cal.evaluate_pulse(rows, marker, spec, expected_bytes=100)["detected"])

    def test_cpu_validator_recomputes_coverage_even_with_resealed_hashes(self):
        plan_path = Path(__file__).resolve().parents[5] / "scripts/remote_workflow/jetson_pack/configs/pilot-plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        task = next(t for t in ep.expand_tasks(plan, "15W", profile="pilot", include_conditional=True)
                    if t["task_id"] == "15W__P0__pulse_cal__cpu_128mib__001")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            req = dict(work_dir=str(work), r2_id="20261215T074500Z-topic11-r2", pilot_id="pilot_recheck",
                       plan_id=plan["plan_id"], mode="15W", task=task, fixture_mode=True, virtual_clock=True)
            rc, reply = runner.cmd_r2_pilot_collect(req)
            self.assertEqual(rc, 0, reply.get("error"))
            folder = work / "pilot" / req["pilot_id"] / task["task_id"]
            valid = ea.validate_task_artifacts(folder, task)
            self.assertTrue(valid["ok"], valid["errors"])
            path = folder / "rss_trace.csv"
            cal_path = folder / "cpu_pulse_calibration.json"
            result_path = folder / "pilot_result.json"
            cal = json.loads(cal_path.read_bytes())
            result = json.loads(result_path.read_bytes())
            pulse = next(p for p in cal["cpu_pulses"] if p["interval_ms"] == p["hold_ms"] == 20)
            times = pulse["event_times_ns"]
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            target = next(r for r in rows if int(r["pid"]) == pulse["pid"]
                          and times["pulse_hold_begin"] <= int(r["t_mono_ns"]) < times["pulse_release"])
            target["read_ns"] = str(times["pulse_release"] - int(target["t_mono_ns"]) + 1)
            path.write_bytes(ea.render_csv_bytes(tuple(rows[0]), rows))
            cal["rss_trace_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            cal_path.write_bytes(ea.render_json_bytes(cal))
            for f in (path, cal_path):
                result["raw_sha256"][f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
            result_path.write_bytes(ea.render_json_bytes(result))
            with self.assertRaisesRegex(ValueError, "coverage"):
                ea._verify_pulse_trace(folder, cal, task, True)
            self.assertFalse(ea.validate_task_artifacts(folder, task)["ok"])

    def test_allocator_hit_cannot_substitute_for_gpu_pre_hold_and_post_coverage(self):
        # Synthetic validator inputs only. No device probe or CUDA calls.
        size = 256 * 1024**2
        pulse = dict(size_bytes=size, repeat_index=0, hold_ms=20, pre_idle_ms=10, post_idle_ms=10,
                     adapter="torch_cuda", device_info={"cuda_available": True},
                     allocated_before_bytes=0, allocated_during_bytes=size,
                     max_allocated_during_bytes=size, observed_delta_bytes=size, peak_delta_bytes=size,
                     allocated_after_del_bytes=0, allocated_after_release_bytes=0)
        windows = (("t_pre_idle_ns", "t_alloc_ns", 0, 10),
                   ("t_hold_ns", "t_release_ns", 20, 40),
                   ("t_release_done_ns", "t_post_idle_end_ns", 50, 60))
        counts = {}
        for a, b, start, end in windows:
            pulse[a], pulse[b] = ORIGIN+start*MS, ORIGIN+end*MS
            counts[a] = dict(complete=1, partial=0, outside=3, invalid=0)
        eff = dict(rss_n_rows=4, sample_interval_ms=10, child_pid=7, start_ticks=44, child_exit_code=0)
        doc = dict(effective_parameters=eff, execution_env="pilot", pulse_mib=256, durations_ms=[20],
                   repeats=1, coverage_errors=[], coverage_by_pulse=[counts], gpu_pulses=[pulse])
        rows = [row(ms, final_read=int(i==3), actual_interval_ms=gap)
                for i, (ms, gap) in enumerate(((9, ""), (39, 30), (59, 20), (70, "")))]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rss_trace.csv"
            path.write_bytes(ea.render_csv_bytes(tuple(rows[0]), rows))
            ea._verify_pulse_trace(path.parent, doc, {}, False)
            for index, (key, *_) in enumerate(windows):
                with self.subTest(phase=key):
                    changed = [dict(r) for r in rows]
                    changed[index]["read_ns"] += 1
                    path.write_bytes(ea.render_csv_bytes(tuple(rows[0]), changed))
                    with self.assertRaisesRegex(ValueError, key):
                        ea._verify_pulse_trace(path.parent, doc, {}, False)
