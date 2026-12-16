"""Topic 11 R2 memory_probe tests (stdlib only, no Jetson/GPU/numpy).

Uses a fake /proc tree in a temp directory (modified from another thread) plus
synthetic traces.  One Linux-only test samples the real /proc of this process.
"""
from __future__ import annotations

import ast
import csv
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from scripts.remote_workflow.jetson_pack.measurement import memory_probe as mp

MODULE_PATH = Path(mp.__file__)
TAG = mp.EvidenceTag("pilot", "r2-test", "plan-test", "fixture-host")
KIB = 1024
MIB = 1024 * 1024


# ---------------------------------------------------------------------------
# fake /proc
# ---------------------------------------------------------------------------


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".w")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class FakeProc:
    def __init__(self, root: Path, pid: int = 4242, start_ticks: int = 123456, rss_kb: int = 20000, with_smaps: bool = True):
        self.root = Path(root)
        self.pid = pid
        self.start_ticks = start_ticks
        self.rss_kb = rss_kb
        self.hwm_kb = rss_kb
        self.threads = 3
        self.avail_kb = 3_000_000
        self.swap_kb = 2_000_000
        self.with_smaps = with_smaps
        self.state = "S"
        self.dir = self.root / str(pid)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.flush()

    def flush(self, *, status_text: str | None = None) -> None:
        tail = ["0"] * 50
        tail[0] = self.state
        tail[19] = str(self.start_ticks)
        _atomic_write(self.dir / "stat", f"{self.pid} (py thon) ({'x'}) " + " ".join(tail) + "\n")
        _atomic_write(
            self.dir / "status",
            status_text
            if status_text is not None
            else f"Name:\tpython\nPid:\t{self.pid}\nVmHWM:\t{self.hwm_kb} kB\nVmRSS:\t{self.rss_kb} kB\nThreads:\t{self.threads}\n",
        )
        _atomic_write(
            self.root / "meminfo",
            f"MemTotal:       8000000 kB\nMemAvailable:   {self.avail_kb} kB\nSwapTotal:      4000000 kB\nSwapFree:       {self.swap_kb} kB\n",
        )
        if self.with_smaps:
            _atomic_write(
                self.dir / "smaps_rollup",
                f"00400000-ffffffff ---p 00000000 00:00 0   [rollup]\nRss:  {self.rss_kb} kB\nPss:  {self.rss_kb - 100} kB\nPss_Anon:  5 kB\n",
            )

    def set_rss(self, kb: int) -> None:
        self.rss_kb = kb
        self.hwm_kb = max(self.hwm_kb, kb)
        self.flush()

    def remove(self) -> None:
        shutil.rmtree(self.dir)


# ---------------------------------------------------------------------------
# synthetic rows
# ---------------------------------------------------------------------------

T0 = 10_000_000_000


def mk_row(
    t_ms: float,
    rss_mib: float,
    *,
    hwm_mib: float | None = None,
    pid: int = 7,
    final: int = 0,
    gone: int = 0,
    pid_ok: int = 1,
    boundary: str = "",
    smaps: int = 0,
    smaps_ok: bool = True,
    avail_mib: float = 2000,
    swap_mib: float = 1024,
    interval: float = 10.0,
    read_ns: int = 20_000,
) -> dict:
    row = {c: "" for c in mp.RSS_TRACE_COLUMNS}
    row.update(
        pid=pid,
        t_mono_ns=int(T0 + t_ms * 1e6),
        requested_interval_ms=interval,
        pid_ok=pid_ok,
        proc_gone=gone,
        final_read=final,
        boundary_phase=boundary,
        smaps_attempted=smaps,
        read_ns=read_ns,
        proc_state="S",
    )
    if not gone:
        row.update(
            vm_rss_bytes=int(rss_mib * MIB),
            vm_hwm_bytes=int((hwm_mib if hwm_mib is not None else rss_mib) * MIB),
            threads=4,
            mem_available_bytes=int(avail_mib * MIB),
            swap_free_bytes=int(swap_mib * MIB),
        )
        if smaps and smaps_ok:
            row.update(smaps_rss_bytes=int(rss_mib * MIB), smaps_pss_bytes=int(rss_mib * MIB) - 4096, smaps_read_ns=900_000)
    return row


def mk_events(spec: dict, pid: int = 7, ru: int | None = None) -> list:
    return [
        {"t_mono_ns": int(T0 + t * 1e6), "t_wall_utc": "2026-12-15T00:00:00Z", "pid": pid, "phase": ph,
         "detail": ({} if ru is None else {"ru_maxrss_bytes_crosscheck_only": ru})}
        for ph, t in spec.items()
    ]


FULL_PHASES = {
    "process_start": 0,
    "interpreter_ready": 50,
    "ready_for_input": 200,
    "first_window_start": 210,
    "first_window_end": 260,
    "steady_start": 300,
    "pre_exit": 500,
}


def good_trace(interval: float = 10.0) -> list:
    rows = []
    t = 5.0
    while t <= 495:
        if t < 200:
            r = 50 + t / 10.0
        elif t < 300:
            r = 120
        else:
            r = 100 + (t % 7)
        rows.append(mk_row(t, r, hwm_mib=max(r, 125), interval=interval, boundary="", smaps=0))
        t += interval
    rows.append(mk_row(498, 101, hwm_mib=125, final=1, smaps=1, boundary="final", interval=interval))
    return rows


# ---------------------------------------------------------------------------
# parsers / snapshots
# ---------------------------------------------------------------------------


class ParserTests(unittest.TestCase):
    def test_parse_stat_comm_with_spaces_and_parens(self) -> None:
        tail = ["0"] * 50
        tail[0] = "R"
        tail[19] = "987654"
        st = mp.parse_stat("77 (a (b) c) " + " ".join(tail))
        self.assertEqual((st["pid"], st["comm"], st["state"], st["start_ticks"]), (77, "a (b) c", "R", 987654))
        with self.assertRaises(ValueError):
            mp.parse_stat("garbage")
        with self.assertRaises(ValueError):
            mp.parse_stat("1 (x) S 1 2")

    def test_parse_status_meminfo_smaps(self) -> None:
        st = mp.parse_status("Pid:\t9\nVmHWM:\t2048 kB\nVmRSS:\t1024 kB\nThreads:\t5\n")
        self.assertEqual((st["vm_rss_bytes"], st["vm_hwm_bytes"], st["threads"], st["status_pid"]), (1024 * KIB, 2048 * KIB, 5, 9))
        self.assertIsNone(mp.parse_status("Name:\tx\n")["vm_rss_bytes"])
        mi = mp.parse_meminfo("MemAvailable:   100 kB\nSwapFree:  7 kB\n")
        self.assertEqual((mi["mem_available_bytes"], mi["swap_free_bytes"]), (100 * KIB, 7 * KIB))
        sm = mp.parse_smaps_rollup("00-ff ---p 0 0:0 0 [rollup]\nRss:  10 kB\nPss:  8 kB\nPss_Anon:  3 kB\n")
        self.assertEqual((sm["smaps_rss_bytes"], sm["smaps_pss_bytes"]), (10 * KIB, 8 * KIB))


class SnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = Path(self._td.name)

    def test_normal_sample_all_fields(self) -> None:
        fp = FakeProc(self.root, rss_kb=30000)
        # Add a foreign PID directory and a fake sysfs thermal zone
        (self.root / "9999").mkdir()
        tz = self.root / "sys" / "class" / "thermal" / "thermal_zone0"
        tz.mkdir(parents=True)
        (tz / "type").write_text("tj-thermal\n", encoding="utf-8")
        (tz / "temp").write_text("47250\n", encoding="utf-8")
        row = mp.read_process_snapshot(
            fp.pid,
            proc_root=self.root,
            expected_start_ticks=fp.start_ticks,
            read_smaps=True,
            sysfs_root=self.root / "sys",
            count_foreign_processes=True,
        )
        self.assertEqual(row["vm_rss_bytes"], 30000 * KIB)
        self.assertEqual(row["vm_hwm_bytes"], 30000 * KIB)
        self.assertEqual(row["threads"], 3)
        self.assertEqual(row["mem_total_bytes"], 8_000_000 * KIB)
        self.assertEqual(row["mem_available_bytes"], 3_000_000 * KIB)
        self.assertEqual(row["swap_total_bytes"], 4_000_000 * KIB)
        self.assertEqual(row["swap_free_bytes"], 2_000_000 * KIB)
        self.assertAlmostEqual(row["tj_c"], 47.25, places=3)
        self.assertEqual(row["foreign_process_count"], 1)
        self.assertEqual(row["smaps_rss_bytes"], 30000 * KIB)
        self.assertEqual(row["smaps_pss_bytes"], 29900 * KIB)
        self.assertEqual((row["pid_ok"], row["proc_gone"], row["missing"], row["sampler_error"]), (1, 0, "", ""))
        self.assertGreaterEqual(row["read_ns"], 0)
        self.assertGreaterEqual(row["smaps_read_ns"], 0)
        self.assertEqual(set(row), set(mp.RSS_TRACE_COLUMNS))
        mp.assert_no_forbidden_fields(row)

    def test_stat_recheck_error_is_propagated_never_swallowed(self) -> None:
        fp = FakeProc(self.root, rss_kb=25000)
        orig_parse = mp.parse_stat
        calls = {"n": 0}

        def corrupt_second(text: str):
            calls["n"] += 1
            if calls["n"] == 2:
                raise ValueError("corrupted post-read stat")
            return orig_parse(text)

        from unittest import mock

        with mock.patch.object(mp, "parse_stat", side_effect=corrupt_second):
            row = mp.read_process_snapshot(fp.pid, proc_root=self.root, expected_start_ticks=fp.start_ticks, read_smaps=False)
        self.assertEqual(row["pid_ok"], 0)
        self.assertIn("stat_recheck_error", row["missing"])
        self.assertIn("stat_recheck:ValueError", row["sampler_error"])
        res = mp.analyze_trace([row], [], expected_pid=fp.pid, required_phases=())
        self.assertIn(mp.F_SAMPLER_ERROR, res["failure_codes"])
        self.assertFalse(res["ok"])

    def test_pid_reuse_start_time_change(self) -> None:
        fp = FakeProc(self.root)
        bound = mp.read_start_ticks(fp.pid, self.root)
        fp.start_ticks += 17  # another process now owns this PID
        fp.flush()
        row = mp.read_process_snapshot(fp.pid, proc_root=self.root, expected_start_ticks=bound, read_smaps=False)
        self.assertEqual(row["pid_ok"], 0)
        self.assertIn("start_ticks_changed", row["missing"])
        self.assertEqual(row["vm_rss_bytes"], "")  # nothing from the impostor is recorded
        res = mp.analyze_trace([row], [], expected_pid=fp.pid, required_phases=())
        self.assertIn(mp.F_PID_MISMATCH, res["failure_codes"])
        self.assertFalse(res["ok"])

    def test_bind_rejects_wrong_expected_start_time_and_missing_pid(self) -> None:
        fp = FakeProc(self.root)
        s = mp.ProcessMemorySampler(fp.pid, proc_root=self.root, expected_start_ticks=fp.start_ticks + 1)
        with self.assertRaises(mp.PidBindingError):
            s.bind()
        with self.assertRaises(mp.PidBindingError):
            mp.read_start_ticks(999999, self.root)
        ok = mp.ProcessMemorySampler(fp.pid, proc_root=self.root, expected_start_ticks=fp.start_ticks)
        self.assertEqual(ok.bind(), fp.start_ticks)

    def test_missing_smaps_rollup_is_recorded(self) -> None:
        fp = FakeProc(self.root, with_smaps=False)
        row = mp.read_process_snapshot(fp.pid, proc_root=self.root, expected_start_ticks=fp.start_ticks, read_smaps=True)
        self.assertEqual(row["smaps_attempted"], 1)
        self.assertIn("smaps_rollup", row["missing"])
        self.assertEqual(row["smaps_rss_bytes"], "")
        self.assertEqual(row["vm_rss_bytes"], 20000 * KIB)  # other fields unaffected
        # at a boundary this is a failure; as a low-frequency read only a warning
        base = good_trace()
        bad_boundary = base + [mk_row(250, 120, boundary="first_window_end", smaps=1, smaps_ok=False)]
        res = mp.analyze_trace(sorted(bad_boundary, key=lambda r: r["t_mono_ns"]), mk_events(FULL_PHASES))
        self.assertIn(mp.F_SMAPS_MISSING, res["failure_codes"])
        low_freq = base + [mk_row(250, 120, boundary="", smaps=1, smaps_ok=False)]
        res2 = mp.analyze_trace(sorted(low_freq, key=lambda r: r["t_mono_ns"]), mk_events(FULL_PHASES))
        self.assertNotIn(mp.F_SMAPS_MISSING, res2["failure_codes"])
        self.assertIn(mp.W_SMAPS_PARTIAL, res2["warning_codes"])

    def test_truncated_status_gives_missing_required_fields(self) -> None:
        fp = FakeProc(self.root)
        fp.flush(status_text=f"Name:\tpython\nPid:\t{fp.pid}\nThreads:\t3\n")
        row = mp.read_process_snapshot(fp.pid, proc_root=self.root, expected_start_ticks=fp.start_ticks, read_smaps=False)
        self.assertIn("vm_rss_bytes", row["missing"])
        self.assertIn("vm_hwm_bytes", row["missing"])
        res = mp.analyze_trace([row], [], required_phases=())
        self.assertIn(mp.F_MISSING_FIELD, res["failure_codes"])
        detail = next(f["detail"] for f in res["failures"] if f["code"] == mp.F_MISSING_FIELD)
        self.assertEqual(set(detail), {"vm_rss_bytes", "vm_hwm_bytes"})

    def test_process_gone_and_zombie(self) -> None:
        fp = FakeProc(self.root)
        fp.state = "Z"
        fp.flush()
        zrow = mp.read_process_snapshot(fp.pid, proc_root=self.root, expected_start_ticks=fp.start_ticks, read_smaps=False)
        self.assertEqual(zrow["proc_gone"], 1)
        fp.remove()
        grow = mp.read_process_snapshot(fp.pid, proc_root=self.root, expected_start_ticks=fp.start_ticks, read_smaps=False)
        self.assertEqual((grow["proc_gone"], grow["pid_ok"]), (1, 1))


# ---------------------------------------------------------------------------
# sampler thread + phase reporter handshake
# ---------------------------------------------------------------------------


class SamplerThreadTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = Path(self._td.name)

    def test_scripted_target_normal_run_with_final_read_handshake(self) -> None:
        fp = FakeProc(self.root, pid=7001, rss_kb=20000)
        events = self.root / "phase_events.jsonl"
        rep = mp.PhaseReporter(events, pid=7001, evidence=TAG)
        sampler = mp.ProcessMemorySampler(
            7001, interval_ms=10, proc_root=self.root, phase_events_path=events, smaps_period_s=0.05, tag=TAG
        )
        sampler.start()
        try:
            rep.emit("process_start")
            time.sleep(0.03)
            rep.emit("interpreter_ready")
            fp.set_rss(40000)
            time.sleep(0.06)
            rep.emit("ready_for_input")
            fp.set_rss(80000)
            rep.emit("first_window_start")
            time.sleep(0.06)
            fp.set_rss(90000)
            time.sleep(0.06)
            rep.emit("first_window_end")
            fp.set_rss(85000)
            rep.emit("steady_start")
            time.sleep(0.2)
            acked = rep.pre_exit(ack_timeout_s=3.0)
        finally:
            rows = sampler.stop(final_read=False)
            rep.close()
        self.assertTrue(acked, "sampler must perform the final read and write the ack before exit")
        finals = [r for r in rows if r["final_read"] == 1]
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0]["vm_hwm_bytes"], 90000 * KIB)
        self.assertEqual(finals[0]["smaps_attempted"], 1)
        boundary = {b for r in rows if r["boundary_phase"] for b in r["boundary_phase"].split(";")}
        self.assertTrue({"interpreter_ready", "ready_for_input", "first_window_end", "steady_start"} <= boundary, boundary)
        ev, bad = mp.load_phase_events(events)
        self.assertEqual(bad, 0)
        self.assertEqual([e["phase"] for e in ev][0], "process_start")
        self.assertEqual(ev[0]["detail"]["evidence"]["kind"], "pilot")
        res = mp.analyze_trace(rows, ev, requested_interval_ms=10, interval_tolerance=100, gap_factor=300)
        self.assertTrue(res["ok"], res["failures"])
        self.assertEqual(res["vmhwm_final_bytes"], 90000 * KIB)
        self.assertEqual(res["steady_state"]["rss_median_bytes"], 85000 * KIB)
        self.assertEqual(res["steady_state"]["rss_last_bytes"], 85000 * KIB)
        self.assertEqual(res["rss_last_bytes"], 85000 * KIB)
        self.assertIn("first_window_start", res["phase_sampled_max"])
        # thread count and tag columns are carried per row
        self.assertEqual({r["kind"] for r in rows}, {"pilot"})

    def test_oom_disappearance_without_final_read(self) -> None:
        fp = FakeProc(self.root, pid=7002, rss_kb=20000)
        events = self.root / "phase_events.jsonl"
        rep = mp.PhaseReporter(events, pid=7002)
        sampler = mp.ProcessMemorySampler(7002, interval_ms=10, proc_root=self.root, phase_events_path=events, smaps_period_s=0)
        sampler.start()
        rep.emit("process_start")
        rep.emit("interpreter_ready")
        time.sleep(0.08)
        fp.set_rss(60000)
        time.sleep(0.05)
        fp.remove()  # killed: no pre_exit, no final read possible
        time.sleep(0.1)
        rows = sampler.stop(final_read=True)
        rep.close()
        ev, _ = mp.load_phase_events(events)
        self.assertEqual(sampler._thread.is_alive(), False)
        self.assertEqual(rows[-1]["proc_gone"], 1)
        res = mp.analyze_trace(rows, ev, required_phases=SHELL_PHASES, interval_tolerance=100, gap_factor=300)
        self.assertIn(mp.F_VANISHED_NO_FINAL, res["failure_codes"])
        detail = next(f["detail"] for f in res["failures"] if f["code"] == mp.F_VANISHED_NO_FINAL)
        self.assertTrue(detail["oom_suspected"])
        self.assertEqual(detail["last_phase"], "interpreter_ready")

    def test_pid_reuse_mid_run_stops_sampler_and_flags(self) -> None:
        fp = FakeProc(self.root, pid=7003)
        sampler = mp.ProcessMemorySampler(7003, interval_ms=10, proc_root=self.root, smaps_period_s=0)
        sampler.start()
        time.sleep(0.05)
        fp.start_ticks += 1
        fp.flush()
        time.sleep(0.08)
        rows = sampler.stop(final_read=True)
        self.assertFalse(sampler._thread.is_alive())
        self.assertEqual(rows[-1]["pid_ok"], 0)
        res = mp.analyze_trace(rows, [], required_phases=(), interval_tolerance=100, gap_factor=300)
        self.assertIn(mp.F_PID_MISMATCH, res["failure_codes"])

    def test_pre_exit_without_sampler_ack_times_out(self) -> None:
        rep = mp.PhaseReporter(self.root / "ev.jsonl", pid=1)
        self.assertFalse(rep.pre_exit(ack_timeout_s=0.05))
        rep.close()

    def test_sampler_thread_exception_persisted_and_rejected_by_analyze(self) -> None:
        fp = FakeProc(self.root, pid=7004)
        calls = {"n": 0}

        def exploding_clock() -> int:
            calls["n"] += 1
            if calls["n"] >= 3:
                raise RuntimeError("injected clock failure")
            return 1_000_000 * calls["n"]

        sampler = mp.ProcessMemorySampler(7004, interval_ms=5, proc_root=self.root, clock_ns=exploding_clock)
        with self.assertRaisesRegex(mp.MemoryProbeError, "injected clock failure"):
            sampler.start()  # first-read barrier must reject a failed observer before launch
        rows = sampler.stop(final_read=False)
        self.assertEqual(rows, [])
        self.assertIsNotNone(sampler.error)
        self.assertIn("RuntimeError", sampler.error)
        self.assertTrue(sampler.errors)
        res = mp.analyze_trace(rows or good_trace(), mk_events(FULL_PHASES), sampler_error=sampler.error)
        self.assertIn(mp.F_SAMPLER_ERROR, res["failure_codes"])
        self.assertFalse(res["ok"])

    def test_pre_import_launch_handshake_barrier(self) -> None:
        fp = FakeProc(self.root, pid=7010, start_ticks=88888, rss_kb=20000)
        hdir = self.root / "handshake"
        hs = mp.LaunchHandshake(hdir)
        timeline: list[tuple[str, int]] = []
        worker_err: list[Exception] = []

        def fake_worker() -> None:
            try:
                hs.signal_ready(pid=fp.pid, start_ticks=fp.start_ticks, proc_root=self.root)
                timeline.append(("worker_ready", time.monotonic_ns()))
                att = hs.wait_for_observer_attach(pid=fp.pid, expected_start_ticks=fp.start_ticks, timeout_s=3.0)
                timeline.append(("framework_import", time.monotonic_ns()))
                self.assertEqual(att["start_ticks"], fp.start_ticks)
            except Exception as exc:  # noqa: BLE001
                worker_err.append(exc)

        th = threading.Thread(target=fake_worker)
        th.start()
        sampler = mp.ProcessMemorySampler(fp.pid, interval_ms=10, proc_root=self.root, expected_start_ticks=fp.start_ticks)
        try:
            res = hs.observer_attach_sampler(sampler, timeout_s=3.0)
            th.join(timeout=3.0)
        finally:
            sampler.stop(final_read=False)
        self.assertEqual(worker_err, [])
        self.assertFalse(th.is_alive())
        t_att = res["observer_attached"]["t_mono_ns"]
        t_imp = dict(timeline)["framework_import"]
        self.assertGreaterEqual(t_imp, t_att, "worker must not import heavy framework before observer attach")
        # Timeout when observer never confirms
        hs2 = mp.LaunchHandshake(self.root / "handshake_timeout")
        hs2.signal_ready(pid=fp.pid, start_ticks=fp.start_ticks, proc_root=self.root)
        with self.assertRaises(mp.MemoryProbeError):
            hs2.wait_for_observer_attach(pid=fp.pid, timeout_s=0.03)


SHELL_PHASES = mp.SHELL_REQUIRED_PHASES[:2]


# ---------------------------------------------------------------------------
# phase reporter
# ---------------------------------------------------------------------------


class PhaseReporterTests(unittest.TestCase):
    def test_event_schema_unknown_phase_and_ru_maxrss_crosscheck_field(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "phase_events.jsonl"
            ticks = iter(range(100, 200))
            with mp.PhaseReporter(p, pid=55, clock_ns=lambda: next(ticks), wall=lambda: "2026-12-15T00:00:00Z") as rep:
                ev = rep.emit("process_start")
                rep.emit("deserialize", bytes=123)
                with self.assertRaises(ValueError):
                    rep.emit("not_a_phase")
                rep.emit("x_custom")
            lines = p.read_text().splitlines()
            self.assertEqual(len(lines), 3)
            d = json.loads(lines[1])
            self.assertEqual(set(d), {"t_mono_ns", "t_wall_utc", "pid", "phase", "detail"})
            self.assertEqual((d["pid"], d["phase"], d["detail"]["bytes"], d["t_mono_ns"]), (55, "deserialize", 123, 101))
            self.assertIn("ru_maxrss_bytes_crosscheck_only", d["detail"])
            self.assertEqual(ev["t_mono_ns"], 100)
            with self.assertRaises(ValueError):
                rep.emit("process_start")  # closed

    def test_load_phase_events_skips_partial_tail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "e.jsonl"
            p.write_text('{"t_mono_ns": 1, "phase": "process_start", "pid": 1}\n{"t_mono_ns": 2, "pha')
            ev, bad = mp.load_phase_events(p)
            self.assertEqual((len(ev), bad), (1, 1))


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------


class AnalysisTests(unittest.TestCase):
    def test_good_trace_is_ok_and_reports_separate_peaks(self) -> None:
        rows = good_trace()
        res = mp.analyze_trace(rows, mk_events(FULL_PHASES, ru=130 * MIB))
        self.assertTrue(res["ok"], res["failures"])
        # whole-run high-water vs sampled maxima are separate numbers
        self.assertEqual(res["vmhwm_final_bytes"], 125 * MIB)
        self.assertEqual(res["sampled_rss_max_bytes"], 120 * MIB)
        self.assertTrue(res["peak_coverage"]["peak_not_covered_by_sampling"])
        self.assertEqual(res["peak_coverage"]["unobserved_gap_bytes"], 5 * MIB)
        self.assertIn("sampling lower bound", res["peak_coverage"]["statement"])
        self.assertIn(mp.W_PEAK_LOWER_BOUND, res["warning_codes"])
        self.assertTrue(all(v["rss_max_is_sampling_lower_bound"] for v in res["phase_sampled_max"].values()))
        self.assertEqual(res["phase_sampled_max"]["ready_for_input"]["rss_max_bytes"], 120 * MIB)
        self.assertEqual(res["startup_sampled_max_bytes"], int(round(res["startup_sampled_max_bytes"])))
        self.assertLessEqual(res["startup_sampled_max_bytes"], 120 * MIB)
        # ru_maxrss is only a cross-check
        self.assertFalse(res["ru_maxrss_crosscheck"]["used_for_phase_peaks"])
        self.assertAlmostEqual(res["ru_maxrss_crosscheck"]["relative_gap"], 5 / 125.0)

    def test_steady_state_statistics(self) -> None:
        rows = [mk_row(300 + i * 10, v, hwm_mib=300) for i, v in enumerate([100, 101, 102, 103, 104, 105, 106, 107, 108, 140])]
        rows += [mk_row(5, 50, hwm_mib=300), mk_row(498, 109, hwm_mib=300, final=1, smaps=1, boundary="final")]
        rows.sort(key=lambda r: r["t_mono_ns"])
        res = mp.analyze_trace(rows, mk_events(FULL_PHASES))
        st = res["steady_state"]
        # Incorporates both regular samples (10) AND final read inside [steady_start, pre_exit] (1) => 11 samples.
        self.assertEqual(st["n_samples"], 11)
        self.assertEqual(st["n_regular_samples"], 10)
        self.assertTrue(st["includes_final_read"])
        self.assertAlmostEqual(st["rss_median_bytes"], 105.0 * MIB)
        self.assertAlmostEqual(st["rss_p95_bytes"], (109 + (140 - 109) * 0.5) * MIB, places=3)  # R-7: h = 9.5
        self.assertEqual(st["rss_sampled_peak_bytes"], 140 * MIB)
        self.assertEqual(st["rss_last_bytes"], 109 * MIB)
        self.assertEqual(st["smaps_n_samples"], 1)
        self.assertEqual(st["smaps_rss_last_bytes"], 109 * MIB)
        self.assertEqual(st["smaps_pss_last_bytes"], 109 * MIB - 4096)
        # Even if ONLY a final read falls inside [steady_start, pre_exit], steady_state is populated with RSS + smaps!
        short_rows = [
            mk_row(5, 50, hwm_mib=120),
            mk_row(250, 120, hwm_mib=120),
            mk_row(450, 110, hwm_mib=120, final=1, smaps=1, boundary="final"),
        ]
        res_short = mp.analyze_trace(short_rows, mk_events(FULL_PHASES), interval_tolerance=100, gap_factor=100)
        self.assertIsNotNone(res_short["steady_state"])
        self.assertEqual(res_short["steady_state"]["n_samples"], 1)
        self.assertTrue(res_short["steady_state"]["includes_final_read"])
        self.assertEqual(res_short["steady_state"]["smaps_rss_median_bytes"], 110 * MIB)
        self.assertEqual(res_short["steady_state"]["smaps_pss_median_bytes"], 110 * MIB - 4096)

    def test_read_gap_and_interval_exceeded_are_distinct(self) -> None:
        gap = [mk_row(t, 100, hwm_mib=100) for t in (0, 10, 20, 30, 500, 510)] + [mk_row(515, 100, hwm_mib=100, final=1, smaps=1, boundary="final")]
        res = mp.analyze_trace(gap, [], required_phases=())
        self.assertIn(mp.F_READ_GAP, res["failure_codes"])
        d = next(f["detail"] for f in res["failures"] if f["code"] == mp.F_READ_GAP)
        self.assertAlmostEqual(d["max_gap_ms"], 470.0)
        slow = [mk_row(t, 100, hwm_mib=100) for t in range(0, 400, 40)] + [mk_row(401, 100, hwm_mib=100, final=1, smaps=1, boundary="final")]
        res2 = mp.analyze_trace(slow, [], required_phases=())  # 40 ms actual vs 10 ms requested, no big gap
        self.assertIn(mp.F_INTERVAL_EXCEEDED, res2["failure_codes"])
        self.assertNotIn(mp.F_READ_GAP, res2["failure_codes"])
        d2 = next(f["detail"] for f in res2["failures"] if f["code"] == mp.F_INTERVAL_EXCEEDED)
        self.assertEqual(d2["requested_ms"], 10.0)

    def test_swap_growth_and_tolerance(self) -> None:
        rows = good_trace()
        rows[40]["swap_free_bytes"] = int((1024 - 8) * MIB)  # 8 MiB more swap used
        res = mp.analyze_trace(rows, mk_events(FULL_PHASES))
        self.assertIn(mp.F_SWAP_GROWTH, res["failure_codes"])
        d = next(f["detail"] for f in res["failures"] if f["code"] == mp.F_SWAP_GROWTH)
        self.assertEqual(d["swap_used_increase_bytes"], 8 * MIB)
        rows2 = good_trace()
        rows2[40]["swap_free_bytes"] = int(1024 * MIB - 512 * KIB)  # within the 1 MiB tolerance
        self.assertNotIn(mp.F_SWAP_GROWTH, mp.analyze_trace(rows2, mk_events(FULL_PHASES))["failure_codes"])

    def test_oom_vanish_and_missing_final_read(self) -> None:
        rows = [mk_row(t, 100, hwm_mib=100) for t in range(0, 100, 10)] + [mk_row(110, 0, gone=1)]
        res = mp.analyze_trace(rows, mk_events({"process_start": 0, "interpreter_ready": 20, "ready_for_input": 50}), required_phases=("process_start",))
        self.assertIn(mp.F_VANISHED_NO_FINAL, res["failure_codes"])
        det = next(f["detail"] for f in res["failures"] if f["code"] == mp.F_VANISHED_NO_FINAL)
        self.assertTrue(det["oom_suspected"])
        # clean exit announced by pre_exit but the final read is missing
        res2 = mp.analyze_trace(rows, mk_events({"process_start": 0, "pre_exit": 90}), required_phases=("process_start",))
        det2 = next(f["detail"] for f in res2["failures"] if f["code"] == mp.F_VANISHED_NO_FINAL)
        self.assertFalse(det2["oom_suspected"])
        # still alive but sampler stopped without the final read
        alive = [mk_row(t, 100, hwm_mib=100) for t in range(0, 100, 10)]
        res3 = mp.analyze_trace(alive, [], required_phases=())
        self.assertIn(mp.F_NO_FINAL, res3["failure_codes"])
        self.assertNotIn(mp.F_VANISHED_NO_FINAL, res3["failure_codes"])

    def test_hwm_decrease_non_monotonic_empty_and_incomplete_phases(self) -> None:
        rows = good_trace()
        rows[50]["vm_hwm_bytes"] = 1 * MIB
        self.assertIn(mp.F_HWM_DECREASED, mp.analyze_trace(rows, mk_events(FULL_PHASES))["failure_codes"])
        rows = good_trace()
        rows[10]["t_mono_ns"], rows[11]["t_mono_ns"] = rows[11]["t_mono_ns"], rows[10]["t_mono_ns"]
        self.assertIn(mp.F_NON_MONOTONIC, mp.analyze_trace(rows, mk_events(FULL_PHASES))["failure_codes"])
        self.assertEqual(mp.analyze_trace([], [])["failure_codes"], [mp.F_NO_SAMPLES])
        res = mp.analyze_trace(good_trace(), mk_events({"process_start": 0, "pre_exit": 500}))
        d = next(f["detail"] for f in res["failures"] if f["code"] == mp.F_PHASES_INCOMPLETE)
        self.assertEqual(set(d["missing_phases"]), {"ready_for_input", "first_window_start", "first_window_end", "steady_start"})
        wrong = mk_events(FULL_PHASES, pid=999)
        self.assertIn(mp.F_PHASE_PID, mp.analyze_trace(good_trace(), wrong, expected_pid=7)["failure_codes"])

    def test_csv_roundtrip_strings_are_accepted(self) -> None:
        rows = good_trace()
        with tempfile.TemporaryDirectory() as td:
            p = mp.write_csv_rows(Path(td) / "rss_trace.csv", mp.RSS_TRACE_COLUMNS, rows)
            self.assertFalse(list(Path(td).glob(".*.tmp")))
            loaded = mp.load_rss_trace_csv(p)
        self.assertEqual(list(loaded[0]), list(mp.RSS_TRACE_COLUMNS))
        direct = mp.analyze_trace(rows, mk_events(FULL_PHASES))
        viacsv = mp.analyze_trace(loaded, mk_events(FULL_PHASES))
        self.assertEqual(direct["vmhwm_final_bytes"], viacsv["vmhwm_final_bytes"])
        self.assertEqual(direct["steady_state"], viacsv["steady_state"])
        self.assertEqual(direct["failure_codes"], viacsv["failure_codes"])

    def test_no_rss_plus_cuda_or_difference_fields_exist(self) -> None:
        res = mp.analyze_trace(good_trace(), mk_events(FULL_PHASES, ru=125 * MIB))
        mp.assert_no_forbidden_fields(res)

        def keys(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    yield str(k).lower()
                    yield from keys(v)
            elif isinstance(o, list):
                for v in o:
                    yield from keys(v)

        for k in keys(res):
            self.assertFalse("rss" in k and "cuda" in k, k)
            self.assertFalse(any(w in k for w in ("minus", "delta", "diff", "net_")), k)
        for column in mp.RSS_TRACE_COLUMNS + mp.MEMORY_STARTUP_COLUMNS + mp.MEMORY_BY_BACKEND_COLUMNS:
            c = column.lower()
            self.assertFalse("rss" in c and "cuda" in c, c)
            self.assertFalse(any(frag in c for frag in mp.FORBIDDEN_FIELD_FRAGMENTS), c)
        for bad in ("rss_plus_cuda_bytes", "combined_mib", {"a": {"net_rss_bytes": 1}}, [{"hwm_delta": 1}]):
            with self.assertRaises(mp.ForbiddenFieldError):
                mp.assert_no_forbidden_fields(bad if isinstance(bad, (dict, list)) else {bad: 1})


# ---------------------------------------------------------------------------
# pulse calibration
# ---------------------------------------------------------------------------


def simulate_pulse_rows(*, interval_ms: float, hold_ms: float, size_mib: float = 128, phase_ms: float = 0.0, rise_mib: float | None = None, base_mib: float = 30):
    """Perfect step: baseline, then +size during [hold_begin, release]; sampled every interval_ms."""
    t_alloc, t_hold, t_rel = 500.0, 600.0, 600.0 + hold_ms
    amp = size_mib if rise_mib is None else rise_mib
    rows = []
    t = phase_ms
    while t < t_rel + 400:
        rss = base_mib + (amp if t_hold <= t <= t_rel else 0.0)
        rows.append(mk_row(t, rss, hwm_mib=base_mib + amp, interval=interval_ms))
        t += interval_ms
    events = mk_events({"process_start": 0, "pulse_alloc_begin": t_alloc, "pulse_hold_begin": t_hold, "pulse_release": t_rel})
    return rows, events


class PulseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cal = mp.PulseCalibrator(repeats=3, hold_ms_grid=(20, 100, 500), shortest_target_hold_ms=100)

    def test_defaults_are_candidates_not_frozen(self) -> None:
        d = mp.PulseCalibrator()
        self.assertEqual(d.cpu_size_bytes, 128 * MIB)
        self.assertEqual(d.gpu_size_bytes, 256 * MIB)
        self.assertEqual(d.intervals_ms, (10.0, 20.0, 50.0))
        self.assertEqual((d.max_bias_pct, d.min_detections), (5.0, 3))
        self.assertTrue(d.thresholds["parameters_are_candidates"])
        self.assertFalse(d.thresholds["frozen"])
        self.assertEqual(len(d.cpu_specs()), 5 * 3)

    def test_detected_pulse_and_known_step_numbers(self) -> None:
        rows, ev = simulate_pulse_rows(interval_ms=10, hold_ms=100)
        r = self.cal.evaluate_pulse(rows, ev, mp.PulseSpec("cpu_page_write", 128 * MIB, 100, 0))
        self.assertTrue(r["detected"])
        self.assertAlmostEqual(r["increment_bias_pct"], 0.0, places=6)
        self.assertAlmostEqual(r["peak_error_bytes"], 0.0)
        self.assertGreaterEqual(r["n_samples_in_window"], 9)

    def test_missed_pulse_when_step_shorter_than_interval(self) -> None:
        rows, ev = simulate_pulse_rows(interval_ms=50, hold_ms=20, phase_ms=7.0)  # samples at 607? 600<=607 -> inside; shift to miss
        rows, ev = simulate_pulse_rows(interval_ms=50, hold_ms=20, phase_ms=21.0)  # samples at 571, 621(no: 621>620) -> miss
        r = self.cal.evaluate_pulse(rows, ev, mp.PulseSpec("cpu_page_write", 128 * MIB, 20, 0))
        self.assertFalse(r["detected"])
        self.assertEqual(r["n_samples_in_window"], 0)
        self.assertIn("missed", r["reason"])
        self.assertIsNone(r["increment_bias_pct"])

    def test_partial_rise_detected_but_biased(self) -> None:
        rows, ev = simulate_pulse_rows(interval_ms=10, hold_ms=100, rise_mib=115)  # page-touch visible only 115/128
        r = self.cal.evaluate_pulse(rows, ev, mp.PulseSpec("cpu_page_write", 128 * MIB, 100, 0))
        self.assertTrue(r["detected"])
        self.assertAlmostEqual(r["increment_bias_pct"], 100.0 * (115 - 128) / 128.0, places=6)
        j = self.cal.judge_interval(10, [dict(r, repeat_index=i) for i in range(3)])
        self.assertFalse(j["meets"])
        self.assertTrue(any("increment bias" in x for x in j["reasons"]))

    def test_judge_interval_requires_three_of_three_and_bias(self) -> None:
        def results(interval, hold, phases):
            out = []
            for i, ph in enumerate(phases):
                rows, ev = simulate_pulse_rows(interval_ms=interval, hold_ms=hold, phase_ms=ph)
                out.append(self.cal.evaluate_pulse(rows, ev, mp.PulseSpec("cpu_page_write", 128 * MIB, hold, i)))
            return out

        good = results(10, 100, (0.0, 3.0, 7.0))
        j = self.cal.judge_interval(10, good, {"rss_range_bytes": 256 * KIB})
        self.assertTrue(j["meets"], j["reasons"])
        self.assertEqual(j["n_detected"], 3)
        # 100 ms hold at a 50 ms interval with a shifted phase: one of the three repeats misses
        mixed = results(50, 100, (0.0, 3.0, 49.0))
        # (phase 49: samples 49,99,...; 599 -> before, 649 inside -> detected;) force a miss explicitly
        mixed[2] = dict(mixed[2], detected=False, n_samples_in_window=0, increment_bias_pct=None)
        jm = self.cal.judge_interval(50, mixed)
        self.assertFalse(jm["meets"])
        self.assertTrue(any("detected 2/3" in x for x in jm["reasons"]), jm["reasons"])
        # noise: blank fluctuation larger than the 5 % allowance of the step makes it unresolvable
        jn = self.cal.judge_interval(10, good, {"rss_range_bytes": 20 * MIB})
        self.assertFalse(jn["meets"])
        self.assertTrue(any("PULSE_NOT_RESOLVABLE_VS_NOISE" in x for x in jn["reasons"]))

    def test_select_interval_prefers_sparsest_meeting(self) -> None:
        js = [{"interval_ms": 10.0, "meets": True}, {"interval_ms": 20.0, "meets": True}, {"interval_ms": 50.0, "meets": False}]
        self.assertEqual(mp.PulseCalibrator.select_interval(js)["interval_ms"], 20.0)
        self.assertIsNone(mp.PulseCalibrator.select_interval([{"interval_ms": 50.0, "meets": False}]))

    def test_blank_fluctuation_and_build_report(self) -> None:
        rows = [mk_row(i * 10, 30 + (i % 3) * 0.01, hwm_mib=31) for i in range(50)]
        blank = mp.PulseCalibrator.blank_fluctuation(rows)
        self.assertEqual(blank["n_samples"], 50)
        self.assertGreater(blank["rss_range_bytes"], 0)
        self.assertLess(blank["rss_range_bytes"], 64 * KIB)
        results = {}
        for interval in (10, 20, 50):
            lst = []
            for i in range(3):
                rows_i, ev = simulate_pulse_rows(interval_ms=interval, hold_ms=100, phase_ms=float(i))
                lst.append(self.cal.evaluate_pulse(rows_i, ev, mp.PulseSpec("cpu_page_write", 128 * MIB, 100, i)))
            results[interval] = lst
        rep = self.cal.build_report(tag=TAG, blank=blank, results_by_interval=results)
        self.assertEqual(rep["selected_interval"]["interval_ms"], 50.0)
        self.assertEqual(rep["kind"], "pilot")
        self.assertEqual(rep["gpu_pulse"]["status"], "not_executed")
        self.assertTrue(rep["thresholds"]["parameters_are_candidates"])

    def test_cpu_script_is_valid_and_has_no_reclaim(self) -> None:
        spec = mp.PulseSpec("cpu_page_write", 128 * MIB, 200, 0)
        script = self.cal.cpu_pulse_script(spec, "/tmp/x/phase_events.jsonl")
        compile(script, "<pulse>", "exec")
        self.assertIn("buf[off] = 1", script)  # every page is written
        self.assertIn("134217728", script)
        mp.assert_no_reclaim(script)
        with self.assertRaises(ValueError):
            self.cal.cpu_pulse_script(mp.PulseSpec("gpu_write", 1, 1, 0), "/x")

    def test_gpu_pulse_executable_plan_and_simulated_adapter_pass(self) -> None:
        cal = mp.PulseCalibrator(gpu_size_mib=256, hold_ms_grid=(50, 100), repeats=2, min_detections=2)
        spec = cal.gpu_specs()[0]
        self.assertEqual(spec.size_bytes, 256 * MIB)
        plan = cal.gpu_pulse_plan(spec)
        self.assertEqual(plan["status"], "executable_plan")
        self.assertEqual(plan["parameters"]["target_size_mib"], 256.0)
        self.assertEqual(plan["parameters"]["repeats"], 2)
        self.assertIn("synchronize", " ".join(plan["steps"]))
        with self.assertRaises(ValueError):
            cal.gpu_pulse_plan(mp.PulseSpec("cpu_page_write", 1, 1, 0))
        self.assertNotIn("torch", sys.modules.get("scripts.remote_workflow.jetson_pack.measurement.memory_probe").__dict__)

        adapter = mp.SimulatedGpuPulseAdapter()
        self.assertIsInstance(adapter, mp.GpuPulseAdapter)
        suite = cal.run_calibration_suite(tag=TAG, gpu_adapter=adapter, sleep_fn=lambda _s: None)
        self.assertEqual(suite["status"], "PASS")
        self.assertEqual(suite["gpu_pulse"]["status"], "PASS")
        self.assertEqual(suite["gpu_pulse"]["n_executed"], 4)
        self.assertEqual(suite["gpu_pulse"]["n_passed"], 4)
        first = suite["gpu_pulse"]["rows"][0]
        self.assertTrue(first["passed"] and first["detected"] and first["released_ok"])
        self.assertAlmostEqual(first["peak_delta_mib"], 256.0, places=6)
        self.assertAlmostEqual(first["increment_error_pct"], 0.0, places=6)
        # Allocator cache retention before clear_cache vs cleared after clear_cache
        self.assertGreater(first["reserved_after_del_bytes"], first["reserved_before_bytes"])
        self.assertEqual(first["reserved_after_release_bytes"], first["reserved_before_bytes"])
        mp.assert_no_forbidden_fields(suite)

    def test_gpu_pulse_fail_gates_bias_leak_missing_fields_and_metadata_mismatch(self) -> None:
        cal = mp.PulseCalibrator(gpu_size_mib=256, hold_ms_grid=(50,), repeats=2, min_detections=2)
        spec = cal.gpu_specs()[0]

        # 1. Biased allocation (-12% > 5%) => FAIL
        biased = mp.SimulatedGpuPulseAdapter(allocation_scale=0.88)
        r_bias = cal.run_gpu_pulse(spec, adapter=biased, sleep_fn=lambda _s: None)
        self.assertFalse(r_bias["passed"])
        self.assertIn(mp.F_INCREMENT_ERROR_EXCEEDED, r_bias["failure_codes"])

        # 2. Release leak => FAIL
        leaker = mp.SimulatedGpuPulseAdapter(leak_bytes_on_release=16 * MIB)
        r_leak = cal.run_gpu_pulse(spec, adapter=leaker, sleep_fn=lambda _s: None)
        self.assertFalse(r_leak["passed"])
        self.assertIn(mp.F_RELEASE_NOT_VERIFIED, r_leak["failure_codes"])

        # 3. Missing required observations (e.g. peak_delta_mib / increment_error_pct) MUST FAIL, never silently pass!
        missing_obs = mp.SimulatedGpuPulseAdapter(omit_fields=("max_allocated_bytes",))
        r_miss = cal.run_gpu_pulse(spec, adapter=missing_obs, sleep_fn=lambda _s: None)
        self.assertFalse(r_miss["passed"])
        self.assertIn(mp.F_MISSING_OBSERVATION, r_miss["failure_codes"])
        # Direct skeleton evaluation MUST FAIL too
        skel_row = mp.PulseCalibrator.gpu_pulse_report_skeleton([spec])["rows"][0]
        r_skel = cal.evaluate_gpu_pulse(skel_row, expected_spec=spec)
        self.assertFalse(r_skel["passed"])
        self.assertIn(mp.F_MISSING_OBSERVATION, r_skel["failure_codes"])

        # 4. Metadata mismatch against calibrator defaults (wrong size_bytes)
        bad_spec = mp.PulseSpec("gpu_write", 128 * MIB, 50, 0)
        r_bad_meta = cal.evaluate_gpu_pulse(
            cal.run_gpu_pulse(bad_spec, adapter=mp.SimulatedGpuPulseAdapter(), sleep_fn=lambda _s: None)
        )
        self.assertFalse(r_bad_meta["passed"])
        self.assertIn(mp.F_PULSE_METADATA_MISMATCH, r_bad_meta["failure_codes"])

        # 5. Unavailable adapter => FAIL
        unavail = mp.SimulatedGpuPulseAdapter(available=False)
        r_unavail = cal.run_gpu_pulse(spec, adapter=unavail, sleep_fn=lambda _s: None)
        self.assertFalse(r_unavail["passed"])
        self.assertIn(mp.F_GPU_ADAPTER_UNAVAILABLE, r_unavail["failure_codes"])

        # 6. judge_interval MUST FAIL when a detected CPU pulse is missing increment_bias_pct / peak_error_pct
        missing_cpu = [
            {"hold_ms": 100, "repeat_index": i, "expected_bytes": 128 * MIB, "detected": True, "increment_bias_pct": None, "peak_error_pct": None}
            for i in range(3)
        ]
        j_miss = self.cal.judge_interval(10, missing_cpu)
        self.assertFalse(j_miss["meets"])
        self.assertTrue(any(mp.F_MISSING_OBSERVATION in msg for msg in j_miss["reasons"]))


# ---------------------------------------------------------------------------
# startup / by-backend tables
# ---------------------------------------------------------------------------


def _analysis(hwm_mib: float, steady_mib: float, ok: bool = True) -> dict:
    rows = good_trace()
    res = mp.analyze_trace(rows, mk_events(FULL_PHASES))
    res = json.loads(json.dumps(res))
    res["vmhwm_final_bytes"] = int(hwm_mib * MIB)
    res["steady_state"]["rss_median_bytes"] = int(steady_mib * MIB)
    if not ok:
        res["ok"] = False
        res["failure_codes"] = [mp.F_SWAP_GROWTH]
    return res


class TableTests(unittest.TestCase):
    def _row(self, rnd, hwm, steady, *, config="cpk_Q3_full", backend="cpu1", row_type="asset", ok=True, attempt=1):
        return mp.memory_startup_row(
            tag=TAG,
            power_mode="15W",
            round_index=rnd,
            backend=backend,
            config_id=config,
            pid=100 + rnd,
            start_ticks=555,
            exit_code=0,
            analysis=_analysis(hwm, steady, ok),
            phase_events=mk_events({**FULL_PHASES}, pid=100 + rnd),
            row_type=row_type,
            attempt=attempt,
            payload_file_bytes=4 * MIB,
            device_fields={"torch_cuda_allocated_peak": 10 * MIB, "torch_cuda_reserved_peak": 20 * MIB},
            launch_t_mono_ns=T0 - 5_000_000,
        )

    def test_startup_row_bytes_and_mib_and_separation(self) -> None:
        r = self._row(1, 125, 100)
        self.assertEqual(r["vmhwm_final_bytes"], 125 * MIB)
        self.assertEqual(r["vmhwm_final_mib"], 125.0)
        self.assertEqual(r["steady_rss_median_mib"], 100.0)
        self.assertEqual(r["torch_cuda_allocated_peak_mib"], 10.0)
        self.assertEqual(r["torch_cuda_reserved_peak_bytes"], 20 * MIB)
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["row_type"], "asset")
        self.assertEqual(r["peak_is_sampling_lower_bound"], 1)
        self.assertEqual(r["startup_to_ready_ms"], 200.0)
        self.assertEqual(r["first_window_ms"], 50.0)
        self.assertEqual(r["launch_to_first_scalar_ms"], 265.0)
        self.assertIn("never be added", r["device_fields_note"])
        self.assertEqual(r["kind"], "pilot")
        self.assertEqual(set(r), set(mp.MEMORY_STARTUP_COLUMNS))
        # device and RSS columns are separate; no sum column exists
        mp.assert_no_forbidden_fields(r)
        with self.assertRaises(ValueError):
            mp.memory_startup_row(
                tag=TAG, power_mode="15W", round_index=1, backend="cpu1", config_id="x", pid=1, start_ticks=1, exit_code=0,
                analysis=_analysis(1, 1), device_fields={"rss_plus_cuda": 1},
            )
        with self.assertRaises(ValueError):
            mp.memory_startup_row(
                tag=TAG, power_mode="15W", round_index=1, backend="cpu1", config_id="x", pid=1, start_ticks=1, exit_code=0,
                analysis=_analysis(1, 1), row_type="bogus",
            )

    def test_failed_analysis_or_exit_code_marks_failed(self) -> None:
        self.assertEqual(self._row(1, 125, 100, ok=False)["status"], "failed")
        self.assertIn(mp.F_SWAP_GROWTH, self._row(1, 125, 100, ok=False)["failure_codes"])
        r = mp.memory_startup_row(
            tag=TAG, power_mode="15W", round_index=1, backend="cpu1", config_id="x", pid=1, start_ticks=1, exit_code=137,
            analysis=_analysis(1, 1),
        )
        self.assertEqual(r["status"], "failed")

    def test_by_backend_rows_typical_worst_and_shell_separate(self) -> None:
        startups = [
            self._row(1, 120, 100),
            self._row(2, 140, 110),
            self._row(3, 130, 105),
            self._row(1, 50, 45, config="empty_shell_cpu", row_type="empty_shell_control"),
            self._row(1, 300, 250, config="cpk_Q3_sparse", backend="trt_accel"),
        ]
        rows = mp.memory_by_backend_rows(startups)
        self.assertEqual(len(rows), 3)
        g = next(r for r in rows if r["config_id"] == "cpk_Q3_full")
        self.assertEqual((g["n_starts"], g["n_ok"], g["n_failed"], g["single_observation"]), (3, 3, 0, 0))
        self.assertEqual(json.loads(g["vmhwm_final_raw_bytes_by_round"]), [120 * MIB, 140 * MIB, 130 * MIB])
        self.assertEqual(g["vmhwm_final_typical_bytes"], 130 * MIB)
        self.assertEqual(g["vmhwm_final_worst_bytes"], 140 * MIB)
        self.assertEqual(g["vmhwm_final_worst_mib"], 140.0)
        self.assertEqual(json.loads(g["rounds"]), [1, 2, 3])
        shell = next(r for r in rows if r["row_type"] == "empty_shell_control")
        self.assertEqual(shell["config_id"], "empty_shell_cpu")
        self.assertEqual(shell["vmhwm_final_worst_bytes"], 50 * MIB)
        single = next(r for r in rows if r["backend"] == "trt_accel")
        self.assertEqual(single["single_observation"], 1)
        for r in rows:  # no naive subtraction fields
            mp.assert_no_forbidden_fields(r)
            self.assertFalse(any("net" in k.split("_") for k in r), r.keys())
        self.assertEqual(set(g), set(mp.MEMORY_BY_BACKEND_COLUMNS))

    def test_by_backend_failures_excluded_from_typical_but_counted(self) -> None:
        rows = mp.memory_by_backend_rows([self._row(1, 100, 90), self._row(2, 999, 999, ok=False), self._row(3, 110, 95)])
        (g,) = rows
        self.assertEqual((g["n_starts"], g["n_ok"], g["n_failed"], g["group_status"]), (3, 2, 1, "has_failures"))
        self.assertEqual(g["vmhwm_final_worst_bytes"], 110 * MIB)
        self.assertEqual(json.loads(g["vmhwm_final_raw_bytes_by_round"])[1], 999 * MIB)  # raw value kept

    def test_csv_writers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = mp.write_csv_rows(Path(td) / "memory_startup.csv", mp.MEMORY_STARTUP_COLUMNS, [self._row(1, 125, 100)])
            with p.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["vmhwm_final_mib"], "125.0")
            q = mp.write_csv_rows(Path(td) / "memory_by_backend.csv", mp.MEMORY_BY_BACKEND_COLUMNS, mp.memory_by_backend_rows([self._row(1, 125, 100)]))
            self.assertTrue(q.is_file())
            with q.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, list(mp.MEMORY_BY_BACKEND_COLUMNS))
                by_rows = list(reader)
            self.assertEqual(len(by_rows), 1)
            self.assertEqual(by_rows[0]["n_starts"], "1")
            self.assertEqual(by_rows[0]["n_ok"], "1")
            self.assertEqual(by_rows[0]["group_status"], "ok")
            self.assertEqual(by_rows[0]["vmhwm_final_typical_mib"], "125.0")
            self.assertEqual(by_rows[0]["vmhwm_final_worst_mib"], "125.0")
            self.assertEqual(by_rows[0]["steady_rss_median_typical_mib"], "100.0")

    def test_by_backend_rejects_duplicate_pid_and_repeat_count_mismatch(self) -> None:
        r1 = self._row(1, 120, 100)
        r2_dup = dict(self._row(2, 125, 102), pid=r1["pid"], start_ticks=r1["start_ticks"])
        r3 = self._row(3, 130, 105)
        (g_dup,) = mp.memory_by_backend_rows([r1, r2_dup, r3], expected_repeats=3)
        self.assertEqual(g_dup["group_status"], "failed")
        self.assertEqual(g_dup["duplicate_pid_detected"], 1)
        self.assertEqual(g_dup["distinct_pid_starts"], 2)
        self.assertIn(mp.F_DUPLICATE_PID_REPEAT, g_dup["group_failure_codes"])

        # Expected repeat count mismatch (only 2 launches when 3 expected)
        (g_cnt,) = mp.memory_by_backend_rows([r1, r3], expected_repeats=3)
        self.assertEqual(g_cnt["group_status"], "failed")
        self.assertEqual(g_cnt["duplicate_pid_detected"], 0)
        self.assertIn(mp.F_REPEAT_COUNT_MISMATCH, g_cnt["group_failure_codes"])

        # Distinct PIDs + matching repeat count passes
        (g_ok,) = mp.memory_by_backend_rows([self._row(1, 120, 100), self._row(2, 125, 102), self._row(3, 130, 105)], expected_repeats=3)
        self.assertEqual(g_ok["group_status"], "ok")
        self.assertEqual(g_ok["distinct_pid_starts"], 3)
        self.assertEqual(g_ok["group_failure_codes"], "")

    def test_bartlett_last_order_and_post_exit_recovery(self) -> None:
        items = [
            {"round": 1, "config_id": "bartlett_Q3_fixed", "backend": "gpu_native"},
            {"round": 1, "config_id": "cpk_Q3_full", "backend": "gpu_native"},
            {"round": 1, "config_id": "bartlett_Q3_fixed", "backend": "cpu4"},
            {"round": 2, "config_id": "bartlett_Q3_fixed", "backend": "trt_accel"},
            {"round": 2, "config_id": "ld_Q3_full", "backend": "gpu_native"},
        ]
        self.assertFalse(mp.is_bartlett_last_ordered(items))
        ordered = mp.enforce_bartlett_last_order(items)
        self.assertTrue(mp.is_bartlett_last_ordered(ordered))
        r1_ids = [(x["config_id"], x["backend"]) for x in ordered if x["round"] == 1]
        r2_ids = [(x["config_id"], x["backend"]) for x in ordered if x["round"] == 2]
        # Bartlett CPU stays in order; Bartlett GPU/TRT moved strictly last in each round
        self.assertEqual(r1_ids, [("cpk_Q3_full", "gpu_native"), ("bartlett_Q3_fixed", "cpu4"), ("bartlett_Q3_fixed", "gpu_native")])
        self.assertEqual(r2_ids, [("ld_Q3_full", "gpu_native"), ("bartlett_Q3_fixed", "trt_accel")])

        # Post-exit recovery: pass vs memory/temp/swap drift vs missing baseline
        ok = mp.check_post_exit_recovery(
            {"mem_available_mib": 4000.0, "tj_c": 45.0, "swap_free_mib": 2000.0},
            {"mem_available_mib": 3990.0, "tj_c": 47.0, "swap_free_mib": 2000.0},
            max_rss_drift_mib=32.0,
            max_temp_drift_c=3.0,
        )
        self.assertTrue(ok["recovered"])
        self.assertFalse(ok["pause_next_round"])

        bad = mp.check_post_exit_recovery(
            {"mem_available_mib": 4000.0, "tj_c": 45.0, "swap_free_mib": 2000.0},
            {"mem_available_mib": 3900.0, "tj_c": 51.0, "swap_free_mib": 1990.0},
            max_rss_drift_mib=32.0,
            max_temp_drift_c=3.0,
            max_swap_drift_mib=1.0,
        )
        self.assertFalse(bad["recovered"])
        self.assertTrue(bad["pause_next_round"])
        self.assertEqual(
            set(bad["failure_codes"]),
            {mp.F_MEM_RECOVERY_EXCEEDED, mp.F_TEMP_RECOVERY_EXCEEDED, mp.F_SWAP_RECOVERY_EXCEEDED},
        )
        miss = mp.check_post_exit_recovery({}, {"tj_c": 45.0})
        self.assertFalse(miss["recovered"])
        self.assertIn(mp.F_MISSING_RECOVERY_BASELINE, miss["failure_codes"])

    def test_bartlett_last_order_groups_5tuple_list_keys_by_round(self) -> None:
        keys_list = [
            ["15W", 1, "latency", "gpu_native", "bartlett_Q3_fixed"],
            ["15W", 1, "latency", "gpu_native", "cpk_Q3_full"],
            ["15W", 1, "latency", "cpu4", "bartlett_Q3_fixed"],
            ["15W", 2, "latency", "gpu_native", "bartlett_Q1_fixed"],
            ["15W", 2, "latency", "gpu_static", "cpk_Q3_sparse"],
            ["10W", 1, "power", "gpu_native", "bartlett_Q3_fixed"],
            ["10W", 1, "power", "cpu1", "cpk_Q3_sparse"],
        ]
        self.assertFalse(mp.is_bartlett_last_ordered(keys_list, group_by_round=True))
        ordered_list = mp.enforce_bartlett_last_order(keys_list, group_by_round=True)
        self.assertTrue(mp.is_bartlett_last_ordered(ordered_list, group_by_round=True))
        # Round 1 Bartlett stays at the end of (15W, 1) — never pushed after (15W, 2) or (10W, 1)
        self.assertEqual(
            ordered_list,
            [
                ["15W", 1, "latency", "gpu_native", "cpk_Q3_full"],
                ["15W", 1, "latency", "cpu4", "bartlett_Q3_fixed"],
                ["15W", 1, "latency", "gpu_native", "bartlett_Q3_fixed"],
                ["15W", 2, "latency", "gpu_static", "cpk_Q3_sparse"],
                ["15W", 2, "latency", "gpu_native", "bartlett_Q1_fixed"],
                ["10W", 1, "power", "cpu1", "cpk_Q3_sparse"],
                ["10W", 1, "power", "gpu_native", "bartlett_Q3_fixed"],
            ],
        )
        # Tuple 5-element keys behave identically
        keys_tuple = [tuple(k) for k in keys_list]
        ordered_tuple = mp.enforce_bartlett_last_order(keys_tuple, group_by_round=True)
        self.assertEqual([list(k) for k in ordered_tuple], ordered_list)

        # Mapping items also separate distinct modes within the same phase/round
        mode_items = [
            {"mode": "15W", "phase": "P2", "round": 1, "config_id": "bartlett_Q3_fixed", "backend": "gpu_native"},
            {"mode": "15W", "phase": "P2", "round": 1, "config_id": "cpk_Q3_full", "backend": "gpu_native"},
            {"mode": "10W", "phase": "P2", "round": 1, "config_id": "bartlett_Q3_fixed", "backend": "gpu_native"},
            {"mode": "10W", "phase": "P2", "round": 1, "config_id": "ld_Q3_full", "backend": "gpu_native"},
        ]
        ordered_maps = mp.enforce_bartlett_last_order(mode_items, group_by_round=True)
        self.assertEqual(
            [(x["mode"], x["config_id"]) for x in ordered_maps],
            [
                ("15W", "cpk_Q3_full"),
                ("15W", "bartlett_Q3_fixed"),
                ("10W", "ld_Q3_full"),
                ("10W", "bartlett_Q3_fixed"),
            ],
        )

    def test_torch_cuda_gpu_pulse_adapter_resets_peak_memory_stats(self) -> None:
        from types import SimpleNamespace

        # 1. Deterministic mock verifying reset_peak_memory_stats(dev) is invoked BEFORE allocation
        events_log: list[str] = []
        state = {"alloc": 0, "res": 0, "max_alloc": 64 * MIB, "max_res": 64 * MIB}

        class _FakeTensor:
            def __init__(self, nbytes: int) -> None:
                self._nbytes = nbytes

            def fill_(self, _v: Any) -> "_FakeTensor":
                return self

            def add_(self, _v: Any) -> "_FakeTensor":
                return self

        def _fake_empty(shape: tuple[int, ...], *, dtype: str, device: Any) -> _FakeTensor:
            events_log.append("empty")
            nbytes = shape[0] * (4 if dtype == "float32" else 1)
            state["alloc"] += nbytes
            state["res"] = max(state["res"], state["alloc"])
            state["max_alloc"] = max(state["max_alloc"], state["alloc"])
            state["max_res"] = max(state["max_res"], state["res"])
            return _FakeTensor(nbytes)

        def _fake_reset(dev: Any) -> None:
            events_log.append(f"reset:{dev}")
            state["max_alloc"] = state["alloc"]
            state["max_res"] = state["res"]

        fake_cuda = SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            get_device_properties=lambda _idx: SimpleNamespace(name="FakeGPU", total_memory=8192 * MIB),
            synchronize=lambda _dev: None,
            mem_get_info=lambda _dev: (4096 * MIB, 8192 * MIB),
            memory_allocated=lambda _dev: state["alloc"],
            memory_reserved=lambda _dev: state["res"],
            max_memory_allocated=lambda _dev: state["max_alloc"],
            max_memory_reserved=lambda _dev: state["max_res"],
            reset_peak_memory_stats=_fake_reset,
            empty_cache=lambda: state.update(res=state["alloc"]),
        )
        fake_torch = SimpleNamespace(
            float32="float32",
            uint8="uint8",
            device=lambda d: SimpleNamespace(index=0, __str__=lambda self: str(d)),
            empty=_fake_empty,
            cuda=fake_cuda,
        )

        adapter = mp.TorchCudaGpuPulseAdapter("cuda:0")
        adapter._import_torch = lambda: fake_torch  # type: ignore[method-assign]
        tok = adapter.allocate_and_write(16 * MIB)
        self.assertGreaterEqual(len(events_log), 2)
        self.assertTrue(events_log[0].startswith("reset:"), events_log)
        self.assertEqual(events_log[1], "empty")
        snap = adapter.snapshot()
        # Earlier 64 MiB peak was reset so max_allocated_bytes reflects only the 16 MiB pulse
        self.assertEqual(snap["max_allocated_bytes"], 16 * MIB)
        adapter._allocations.pop(tok, None)

        # 2. Live CUDA test when running on a CUDA host (e.g. haiqin RTX A5000)
        try:
            import torch  # type: ignore
        except ImportError:
            torch = None
        if torch is not None and torch.cuda.is_available():
            live_adapter = mp.TorchCudaGpuPulseAdapter("cuda:0")
            cal = mp.PulseCalibrator(gpu_size_mib=32, hold_ms_grid=(20,), repeats=1)
            r_big = cal.run_gpu_pulse(
                mp.PulseSpec("gpu_write", 32 * MIB, 20, 0),
                adapter=live_adapter,
                sleep_fn=lambda _s: None,
            )
            r_small = cal.run_gpu_pulse(
                mp.PulseSpec("gpu_write", 8 * MIB, 20, 1),
                adapter=live_adapter,
                sleep_fn=lambda _s: None,
            )
            self.assertTrue(r_big["passed"], r_big)
            self.assertTrue(r_small["passed"], r_small)
            # Peak delta of 8 MiB pulse must NOT be contaminated by earlier 32 MiB pulse
            self.assertLess(r_small["peak_delta_mib"], 12.0, r_small)


# ---------------------------------------------------------------------------
# static guards
# ---------------------------------------------------------------------------


class StaticGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = MODULE_PATH.read_text(encoding="utf-8")
        self.tree = ast.parse(self.source, feature_version=(3, 10))

    def test_only_stdlib_and_no_torch_or_numpy(self) -> None:
        allowed_top = set(sys.stdlib_module_names) | {"scripts"}
        # Top-level imports MUST be strictly stdlib + scripts.remote_workflow.jetson_pack.benchmark (no top-level torch!)
        for node in self.tree.body:
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or ""]
            for m in mods:
                top = m.split(".")[0]
                self.assertIn(top, allowed_top, m)
                self.assertNotIn(top, {"torch", "numpy", "scipy", "psutil", "pynvml"})
                if top == "scripts":
                    self.assertEqual(m, "scripts.remote_workflow.jetson_pack.benchmark")
        # Lazy torch import is ONLY allowed inside TorchCudaGpuPulseAdapter methods; numpy/scipy/psutil/pynvml forbidden everywhere.
        cuda_cls = next(
            n for n in self.tree.body if isinstance(n, ast.ClassDef) and n.name == "TorchCudaGpuPulseAdapter"
        )
        cuda_nodes = set(ast.walk(cuda_cls))
        for node in ast.walk(self.tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or ""]
            for m in mods:
                top = m.split(".")[0]
                self.assertNotIn(top, {"numpy", "scipy", "psutil", "pynvml"}, m)
                if top == "torch":
                    self.assertIn(node, cuda_nodes, "lazy torch import allowed only inside TorchCudaGpuPulseAdapter")
                else:
                    self.assertIn(top, allowed_top, m)

    def test_no_python_311_plus_apis(self) -> None:
        for bad in ("file_digest", "tomllib", "trapezoid", "datetime.UTC", "ExceptionGroup", "StrEnum"):
            self.assertNotIn(bad, self.source)
        self.assertFalse([n for n in ast.walk(self.tree) if isinstance(n, getattr(ast, "TryStar", ()) )] if hasattr(ast, "TryStar") else [])

    def test_no_reclaim_or_counter_reset_call_paths(self) -> None:
        """All measurement/sampler code is free of reclaim tokens; CUDA adapter only releases its own calibration pulse."""
        toks = [t.lower() for t in mp._RECLAIM_TOKENS]
        self.assertGreaterEqual(len(toks), 8)
        cuda_cls = next(
            n for n in self.tree.body if isinstance(n, ast.ClassDef) and n.name == "TorchCudaGpuPulseAdapter"
        )
        cuda_nodes = set(ast.walk(cuda_cls))
        os_reclaim_toks = [t for t in toks if t != "empty" + "_cache"]
        for node in ast.walk(self.tree):
            texts = []
            if isinstance(node, ast.Attribute):
                texts.append(node.attr)
            elif isinstance(node, ast.Name):
                texts.append(node.id)
            elif isinstance(node, ast.Call):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        texts.append(sub.value)
            check_toks = os_reclaim_toks if node in cuda_nodes else toks
            for text in texts:
                if text.startswith("_RECLAIM") or text == "tok":
                    continue
                for t in check_toks:
                    self.assertNotIn(t, text.lower(), f"{t!r} in {text!r}")
        # the pulse script template (the only generated code) is clean
        mp.assert_no_reclaim(mp._CPU_PULSE_TEMPLATE)
        injected = "".join(("echo ", "3 > /proc/sys/vm/", "drop", "_caches"))
        with self.assertRaises(mp.ForbiddenReclaimError):
            mp.assert_no_reclaim("print(1)\n" + injected)
        with self.assertRaises(mp.ForbiddenReclaimError):
            mp.assert_no_reclaim("torch.cuda." + "empty" + "_cache()")

    def test_no_dispatch_layer_imports(self) -> None:
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom):
                modules = [f"{node.module}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            for module in modules:
                for forbidden in ("jetson_pack.dispatch", "benchmark.runner"):
                    self.assertNotIn(forbidden, module)


# ---------------------------------------------------------------------------
# real /proc (Linux only)
# ---------------------------------------------------------------------------


@unittest.skipUnless(sys.platform.startswith("linux") and Path("/proc/self/status").exists(), "needs Linux /proc")
class RealProcTests(unittest.TestCase):
    def test_self_sampling_real_proc(self) -> None:
        events = None
        pid = os.getpid()
        ticks = mp.read_start_ticks(pid)
        s = mp.ProcessMemorySampler(pid, interval_ms=10, expected_start_ticks=ticks, smaps_period_s=0.05)
        s.start()
        ballast = bytearray(16 * MIB)
        for off in range(0, len(ballast), 4096):
            ballast[off] = 1
        time.sleep(0.25)
        rows = s.stop(final_read=True)
        del ballast
        self.assertGreater(len(rows), 5)
        self.assertTrue(all(r["pid_ok"] == 1 and r["proc_gone"] == 0 for r in rows))
        self.assertTrue(all(r["vm_rss_bytes"] > 0 and r["vm_hwm_bytes"] >= r["vm_rss_bytes"] for r in rows))
        bg_rows = [r for r in rows if not r["final_read"]]
        self.assertGreater(len(bg_rows), 0)
        self.assertTrue(all(r["threads"] >= 2 for r in bg_rows))  # main + sampler thread during background sampling
        self.assertGreaterEqual(rows[-1]["threads"], 1)  # final_read runs after sampler thread joins
        self.assertTrue(all(r["mem_available_bytes"] > 0 for r in rows))
        self.assertEqual(rows[-1]["final_read"], 1)
        if Path("/proc/self/smaps_rollup").exists():
            self.assertGreater(rows[-1]["smaps_rss_bytes"], 0)
            self.assertGreater(rows[-1]["smaps_pss_bytes"], 0)
        self.assertEqual(events, None)

    def test_real_cpu_pulse_subprocess_structure(self) -> None:
        cal = mp.PulseCalibrator(cpu_size_mib=32, hold_ms_grid=(300,), repeats=1)
        spec = cal.cpu_specs()[0]
        spec = mp.PulseSpec(spec.kind, spec.size_bytes, spec.hold_ms, 0, pre_idle_ms=150, post_idle_ms=100)
        with tempfile.TemporaryDirectory() as td:
            out = cal.run_cpu_pulse(spec, work_dir=td, interval_ms=10)
        self.assertEqual(out["returncode"], 0)
        phases = [e["phase"] for e in out["events"]]
        for ph in ("pulse_alloc_begin", "pulse_hold_begin", "pulse_release", "pre_exit"):
            self.assertIn(ph, phases)
        self.assertTrue(any(r["final_read"] == 1 for r in out["rows"]), "pre_exit handshake must yield a final read")
        self.assertTrue(out["pulse_result"]["detected"], out["pulse_result"])
        self.assertGreater(out["pulse_result"]["n_samples_in_window"], 0, out["pulse_result"])
        self.assertGreater(out["pulse_result"]["observed_increment_bytes"], 0, out["pulse_result"])


if __name__ == "__main__":
    unittest.main()
