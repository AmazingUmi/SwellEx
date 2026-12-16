"""Tests for Topic 11 R2 telemetry_collector (stdlib only; simulated sysfs; no Jetson)."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

PROJECT = Path(__file__).resolve().parents[5]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.remote_workflow.jetson_pack.benchmark import sha256_file
from scripts.remote_workflow.jetson_pack.measurement import telemetry_collector as tcol
from scripts.remote_workflow.jetson_pack.measurement.telemetry_collector import (
    CollectorStartError,
    IdleBaseline,
    SamplerSpec,
    TelemetryError,
)

MODULE_PATH = PROJECT / "scripts/remote_workflow/jetson_pack/measurement/telemetry_collector.py"
S = 1_000_000_000
MS = 1_000_000


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def put(path: Path, text: str) -> None:
    """Atomic write so a concurrent reader never sees a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".w")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def make_sysfs(root: Path, *, mv: int = 5000, ma: int = 1500, tj_mc: int = 45500) -> dict[str, Path]:
    hw = root / "class" / "hwmon" / "hwmon0"
    put(hw / "name", "ina3221\n")
    for i, label in enumerate(("VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"), start=1):
        put(hw / f"in{i}_label", label + "\n")
        put(hw / f"in{i}_input", f"{mv}\n")
        put(hw / f"curr{i}_input", f"{ma}\n")
    tz = root / "class" / "thermal" / "thermal_zone0"
    put(tz / "type", "tj-thermal\n")
    put(tz / "temp", f"{tj_mc}\n")
    put(root / "class" / "devfreq" / "17000000.gpu" / "cur_freq", "612000000\n")
    put(root / "devices" / "system" / "cpu" / "online", "0-1\n")
    put(root / "devices" / "system" / "cpu" / "cpu0" / "cpufreq" / "scaling_cur_freq", "1190400\n")
    put(root / "devices" / "system" / "cpu" / "cpu1" / "cpufreq" / "scaling_cur_freq", "1497600\n")
    return {"curr1": hw / "curr1_input", "tj": tz / "temp"}


def make_spec(tmp: Path, **over) -> SamplerSpec:
    out = tmp / "out"
    kw = dict(
        kind="pilot",
        r2_id="r2-test",
        plan_id="plan-test",
        interval_s=0.05,
        max_gap_s=0.5,
        output_csv=str(out / "samples.csv"),
        ready_path=str(out / "ready.json"),
        stop_path=str(out / "stop.flag"),
        done_path=str(out / "done.json"),
        parent_pid=os.getpid(),
        sysfs_root=str(tmp / "sys"),
        handshake_timeout_s=8.0,
    )
    kw.update(over)
    return SamplerSpec(**kw)


def write_samples_csv(path: Path, times_ns, req_ns=50 * MS, watts=None, read_ns=None):
    watts = watts if watts is not None else [None] * len(times_ns)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(tcol.CSV_COLUMNS)
        for i, t in enumerate(times_ns):
            row = [""] * len(tcol.CSV_COLUMNS)
            row[0] = str(i)
            row[1] = str(t)
            row[2] = "" if req_ns is None else str(req_ns)
            row[4] = "" if read_ns is None else str(read_ns)
            row[tcol.CSV_COLUMNS.index("vdd_in_w")] = "" if watts[i] is None else repr(watts[i])
            w.writerow(row)


class FakeClock:
    def __init__(self, start: int = 1_000_000_000) -> None:
        self.now = start

    def now_ns(self) -> int:
        return self.now

    def wait_until(self, target, stop_check):
        reason = stop_check()
        if reason:
            return reason
        if target > self.now:
            self.now = target
        return None


class FakeReader:
    def __init__(self, clock, cost=lambda i: 0):
        self.clock, self.cost, self.i = clock, cost, 0

    def read(self):
        self.clock.now += self.cost(self.i)
        self.i += 1
        return {"vdd_in_w": 5.0, "tj_c": 40.0}


def run_fake(spec, n, cost=lambda i: 0):
    clock = FakeClock()
    reader = FakeReader(clock, cost)
    rows: list[list[str]] = []
    stop = lambda: "stop_file" if len(rows) >= n else None  # noqa: E731
    stats = tcol.run_sampling_loop(spec, reader, rows.append, clock, stop)
    return stats, rows, clock


# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------


class SpecTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def assertSpecError(self, **over):
        with self.assertRaises(TelemetryError) as c:
            make_spec(self.dir, **over)
        self.assertEqual(c.exception.code, "TC-SPEC")

    def test_roundtrip_json(self):
        spec = make_spec(self.dir, sources=("ina3221", "tj"), phase_offset_s=0.01)
        again = SamplerSpec.from_json(spec.to_json())
        self.assertEqual(again, spec)
        self.assertEqual(json.loads(spec.to_json())["sources"], ["ina3221", "tj"])
        self.assertEqual(spec.interval_ns, 50 * MS)

    def test_rejections(self):
        self.assertSpecError(interval_s=0.001)
        self.assertSpecError(interval_s=11.0)
        self.assertSpecError(interval_s=True)
        self.assertSpecError(interval_s=float("nan"))
        self.assertSpecError(sources=())
        self.assertSpecError(sources=("ina3221", "bogus"))
        self.assertSpecError(sources=("tj", "tj"))
        self.assertSpecError(rails=("VDD_X",))
        self.assertSpecError(output_csv="relative/samples.csv")
        self.assertSpecError(ready_path=str(self.dir / "out" / "samples.csv"))  # duplicate path
        self.assertSpecError(handshake_timeout_s=0.01)
        self.assertSpecError(handshake_timeout_s=500)
        self.assertSpecError(max_gap_s=0.05)  # < 1.5 x interval
        self.assertSpecError(phase_offset_s=0.05)  # must be < interval
        self.assertSpecError(max_runtime_s=0.0)
        self.assertSpecError(kind="trial")
        self.assertSpecError(r2_id=" ")
        with self.assertRaises(TelemetryError):
            make_spec(self.dir, parent_pid=True)
        with self.assertRaises(TelemetryError):
            make_spec(self.dir, parent_pid=0)

    def test_from_dict_strict(self):
        d = make_spec(self.dir).to_dict()
        with self.assertRaises(TelemetryError) as c:
            SamplerSpec.from_dict({**d, "extra": 1})
        self.assertIn("unknown", c.exception.message)
        d2 = dict(d)
        d2.pop("interval_s")
        with self.assertRaises(TelemetryError) as c:
            SamplerSpec.from_dict(d2)
        self.assertIn("missing", c.exception.message)
        with self.assertRaises(TelemetryError):
            SamplerSpec.from_json("{not json")
        with self.assertRaises(TelemetryError):
            SamplerSpec.from_json("[1]")


# ---------------------------------------------------------------------------
# sysfs reader
# ---------------------------------------------------------------------------


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_reads_all_sources(self):
        make_sysfs(self.dir / "sys")
        r = tcol.SysfsReader(make_spec(self.dir))
        v = r.read()
        self.assertAlmostEqual(v["vdd_in_w"], 5000 * 1500 * 1e-6, places=9)
        self.assertEqual(v["vdd_in_mv"], 5000.0)
        self.assertEqual(v["gpu_cur_freq_hz"], 612000000.0)
        self.assertEqual(v["cpu_max_cur_khz"], 1497600.0)
        self.assertAlmostEqual(v["tj_c"], 45.5, places=9)
        self.assertEqual(r.discovery()["cpu_freq_cores"], 2)

    def test_missing_fields_stay_none_not_zero(self):
        # no sysfs at all
        r = tcol.SysfsReader(make_spec(self.dir))
        v = r.read()
        self.assertTrue(all(x is None for x in v.values()))
        # one rail without its current file
        root = self.dir / "sys"
        make_sysfs(root)
        os.remove(root / "class/hwmon/hwmon0/curr3_input")
        v = tcol.SysfsReader(make_spec(self.dir)).read()
        self.assertIsNone(v["vdd_soc_w"])
        self.assertIsNotNone(v["vdd_in_w"])

    def test_garbage_value_is_none_and_counted(self):
        root = self.dir / "sys"
        make_sysfs(root)
        put(root / "class/hwmon/hwmon0/curr1_input", "oops\n")
        r = tcol.SysfsReader(make_spec(self.dir))
        v = r.read()
        self.assertIsNone(v["vdd_in_w"])
        self.assertEqual(r.errors["ina3221"], 1)

    def test_source_subset_only_reads_selected(self):
        make_sysfs(self.dir / "sys")
        v = tcol.SysfsReader(make_spec(self.dir, sources=("tj",))).read()
        self.assertEqual(set(v), {"tj_c"})

    def test_multi_ina3221_devices_hardware_metadata_and_optional_fan(self):
        root = self.dir / "sys"
        # Split rails across two ina3221 hwmon devices (regression test for premature break!)
        hw0 = root / "class" / "hwmon" / "hwmon0"
        put(hw0 / "name", "ina3221\n")
        put(hw0 / "samples", "4\n")
        put(hw0 / "update_interval", "16\n")
        put(hw0 / "in1_label", "VDD_IN\n")
        put(hw0 / "in1_input", "5000\n")
        put(hw0 / "curr1_input", "1200\n")
        put(hw0 / "in1_shunt", "5000\n")
        put(hw0 / "in2_label", "VDD_CPU_GPU_CV\n")
        put(hw0 / "in2_input", "5000\n")
        put(hw0 / "curr2_input", "400\n")

        hw1 = root / "class" / "hwmon" / "hwmon1"
        put(hw1 / "name", "ina3221\n")
        put(hw1 / "shunt_resistor", "10000\n")
        put(hw1 / "in1_label", "VDD_SOC\n")
        put(hw1 / "in1_input", "5000\n")
        put(hw1 / "curr1_input", "300\n")

        # Optional fan hwmon + thermal cooling device
        hw_fan = root / "class" / "hwmon" / "hwmon2"
        put(hw_fan / "name", "pwmfan\n")
        put(hw_fan / "pwm1", "128\n")
        put(hw_fan / "fan1_input", "3200\n")
        cd = root / "class" / "thermal" / "cooling_device0"
        put(cd / "type", "pwm-fan\n")
        put(cd / "cur_state", "2\n")

        r = tcol.SysfsReader(make_spec(self.dir))
        disc = r.discovery()
        self.assertEqual(disc["ina_rails"], ["VDD_CPU_GPU_CV", "VDD_IN", "VDD_SOC"])
        self.assertEqual(len(disc["ina3221_metadata"]), 2)
        m0, m1 = disc["ina3221_metadata"]
        self.assertEqual((m0["hwmon"], m0["samples"], m0["update_interval"]), ("hwmon0", 4.0, 16.0))
        self.assertEqual(m0["channel_shunts"]["VDD_IN"], 5000.0)
        self.assertIsNone(m0["channel_shunts"]["VDD_CPU_GPU_CV"])
        self.assertEqual((m1["hwmon"], m1["shunt_resistor"], m1["rails"]), ("hwmon1", 10000.0, ["VDD_SOC"]))
        self.assertIsNone(m1["samples"])
        self.assertEqual(disc["fan"], {"pwm": True, "rpm": True, "cur_state": True})

        vals = r.read()
        self.assertAlmostEqual(vals["vdd_in_w"], 6.0, places=9)
        self.assertAlmostEqual(vals["vdd_cpu_gpu_cv_w"], 2.0, places=9)
        self.assertAlmostEqual(vals["vdd_soc_w"], 1.5, places=9)
        self.assertEqual(vals["fan_pwm"], 128.0)
        self.assertEqual(vals["fan_rpm"], 3200.0)
        self.assertEqual(vals["fan_cur_state"], 2.0)

        # Missing fan files stay None (never fabricated as 0)
        os.remove(hw_fan / "fan1_input")
        r2 = tcol.SysfsReader(make_spec(self.dir))
        v2 = r2.read()
        self.assertIsNone(v2["fan_rpm"])
        self.assertEqual(v2["fan_pwm"], 128.0)

    def test_jetson_pwm_tach_rpm_and_ina3221_metadata(self):
        root = self.dir / "sys_jetson"
        hw0 = root / "class" / "hwmon" / "hwmon0"
        put(hw0 / "name", "ina3221\n")
        put(hw0 / "samples", "16\n")
        put(hw0 / "update_interval", "32\n")
        put(hw0 / "shunt_resistor", "5000\n")
        put(hw0 / "in1_label", "VDD_IN\n")
        put(hw0 / "in1_input", "19000\n")
        put(hw0 / "curr1_input", "400\n")
        put(hw0 / "in1_shunt", "5000\n")

        # Separate pwmfan + Jetson Orin NX pwm_tach with 'rpm' file (no fan1_input)
        hw1 = root / "class" / "hwmon" / "hwmon1"
        put(hw1 / "name", "pwmfan\n")
        put(hw1 / "pwm1", "64\n")
        hw2 = root / "class" / "hwmon" / "hwmon2"
        put(hw2 / "name", "pwm_tach\n")
        put(hw2 / "rpm", "2100\n")

        spec = make_spec(self.dir, sysfs_root=str(root), rails=("VDD_IN",))
        r = tcol.SysfsReader(spec)
        disc = r.discovery()
        self.assertEqual(disc["fan"], {"pwm": True, "rpm": True, "cur_state": False})
        self.assertEqual(len(disc["ina3221_metadata"]), 1)
        meta = disc["ina3221_metadata"][0]
        self.assertEqual(meta["samples"], 16.0)
        self.assertEqual(meta["update_interval"], 32.0)
        self.assertEqual(meta["shunt_resistor"], 5000.0)
        self.assertEqual(meta["channel_shunts"]["VDD_IN"], 5000.0)
        vals = r.read()
        self.assertEqual(vals["fan_pwm"], 64.0)
        self.assertEqual(vals["fan_rpm"], 2100.0)
        self.assertEqual(tcol._fmt("fan_rpm", vals["fan_rpm"]), "2100")

        # Also verify fallback fan*_input (e.g., fan2_input) when rpm and fan1_input absent
        os.remove(hw2 / "rpm")
        put(hw2 / "fan2_input", "1850\n")
        r2 = tcol.SysfsReader(spec)
        self.assertTrue(r2.discovery()["fan"]["rpm"])
        self.assertEqual(r2.read()["fan_rpm"], 1850.0)


# ---------------------------------------------------------------------------
# Sampling loop (deterministic fake clock)
# ---------------------------------------------------------------------------


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_configured_intervals_land_on_absolute_grid(self):
        for interval_s in (0.05, 0.097, 0.2):
            with self.subTest(interval_s=interval_s):
                spec = make_spec(self.dir, interval_s=interval_s, max_gap_s=1.0)
                stats, rows, clock = run_fake(spec, 20, cost=lambda i: 3 * MS)  # reads cost 3 ms
                ts = [int(r[1]) for r in rows]
                step = spec.interval_ns
                self.assertEqual([b - a for a, b in zip(ts, ts[1:])], [step] * 19)  # no drift
                self.assertEqual({r[2] for r in rows}, {str(step)})
                self.assertEqual(rows[0][3], "")
                self.assertEqual(rows[5][3], str(step))
                self.assertEqual(rows[3][4], str(3 * MS))  # read_ns
                self.assertEqual(stats.missed_grid_points, 0)
                self.assertEqual(stats.exit_reason, "stop_file")

    def test_phase_offset_shifts_first_grid_point(self):
        spec = make_spec(self.dir, phase_offset_s=0.02)
        _stats, rows, clock = run_fake(spec, 3)
        self.assertEqual(int(rows[0][1]), 1_000_000_000 + 20 * MS)
        self.assertEqual(rows[0][5], "0")  # sched lag is measured against the grid

    def test_slow_read_skips_grid_points_without_burst(self):
        spec = make_spec(self.dir, interval_s=0.05, max_gap_s=0.1)
        stats, rows, _clock = run_fake(spec, 8, cost=lambda i: 130 * MS if i == 3 else 0)
        ts = [int(r[1]) for r in rows]
        diffs = [b - a for a, b in zip(ts, ts[1:])]
        self.assertEqual(diffs, [50 * MS, 50 * MS, 50 * MS, 150 * MS, 50 * MS, 50 * MS, 50 * MS])
        self.assertEqual(stats.missed_grid_points, 2)
        self.assertEqual(stats.gap_limit_exceeded, 1)
        self.assertEqual(stats.max_actual_interval_ns, 150 * MS)

    def test_blank_cells_for_missing_values(self):
        spec = make_spec(self.dir)
        _s, rows, _c = run_fake(spec, 1)
        header = list(tcol.CSV_COLUMNS)
        row = dict(zip(header, rows[0]))
        self.assertEqual(row["vdd_in_w"], "5.000000")
        self.assertEqual(row["gpu_cur_freq_hz"], "")  # not provided -> blank, never 0
        self.assertEqual(row["tj_c"], "40.000")

    def test_stop_monitor_reasons_and_priority(self):
        spec = make_spec(self.dir, max_runtime_s=10.0)
        t = [0]
        ppid = [spec.parent_pid]
        exists = [False]
        mon = tcol.StopMonitor(spec, lambda: t[0], getppid=lambda: ppid[0], exists=lambda p: exists[0])
        self.assertIsNone(mon())
        exists[0] = True
        self.assertEqual(mon(), "stop_file")
        mon.sigint.set()
        self.assertEqual(mon(), "sigint")
        mon.sigterm.set()
        self.assertEqual(mon(), "sigterm")
        mon.stdin_eof.set()
        self.assertEqual(mon(), "parent_gone")
        mon2 = tcol.StopMonitor(spec, lambda: t[0], getppid=lambda: 1, exists=lambda p: False)
        self.assertEqual(mon2(), "parent_gone")
        mon3 = tcol.StopMonitor(spec, lambda: t[0], getppid=lambda: ppid[0], exists=lambda p: False)
        t[0] = 10 * S
        self.assertEqual(mon3(), "max_runtime")


# ---------------------------------------------------------------------------
# Real subprocess collector
# ---------------------------------------------------------------------------


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class SubprocessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.handles: list[tcol.TelemetryCollectorHandle] = []
        self.addCleanup(self._reap)

    def _reap(self):
        for h in self.handles:
            h.kill_own_only()

    def handle(self, spec, **kw):
        h = tcol.TelemetryCollectorHandle(spec, **kw)
        self.handles.append(h)
        return h

    def run_real(self, interval_s: float, seconds: float, *, mutate: bool = True):
        make = make_sysfs(self.dir / "sys")
        spec = make_spec(self.dir, interval_s=interval_s, max_gap_s=max(0.5, 4 * interval_s))
        stop_evt = threading.Event()

        def writer():
            k = 0
            while not stop_evt.wait(0.01):
                k += 1
                put(make["curr1"], f"{1000 + 100 * (k % 7)}\n")

        th = threading.Thread(target=writer, daemon=True)
        if mutate:
            th.start()
        h = self.handle(spec)
        try:
            r = h.start()
            self.assertEqual(r.status, "STARTED")
            self.assertEqual(r.ready["state"], "READY")
            self.assertEqual(r.ready["pid"], h.pid)
            time.sleep(seconds)
            res = h.stop()
        finally:
            stop_evt.set()
        return spec, h, res

    def test_collects_with_changing_values_and_clean_completion(self):
        spec, h, res = self.run_real(0.05, 1.2)
        self.assertEqual(res.status, "COMPLETED")
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(res.exit_reason, "stop_file")
        self.assertFalse(res.killed)
        self.assertFalse(pid_alive(h.pid))
        self.assertEqual((res.kind, res.r2_id, res.plan_id), ("pilot", "r2-test", "plan-test"))
        a = tcol.analyze_samples(res.samples_path, max_gap_s=spec.max_gap_s)
        self.assertGreaterEqual(a["n_samples"], 12)
        self.assertLess(abs(a["rel_dev_median"]), 0.25)
        self.assertTrue(a["interval_conformant"])
        self.assertFalse(a["max_gap_exceeded"])
        self.assertLess(a["read_median_ms"], 20.0)
        samples = tcol.load_power_samples(res.samples_path)
        self.assertGreaterEqual(len({p for _t, p in samples if p is not None}), 2)  # sysfs changes were seen
        done = res.done
        self.assertEqual(done["status"], "COMPLETED")
        self.assertEqual(done["n_samples"], a["n_samples"])
        self.assertEqual(done["files"]["samples.csv"]["sha256"], sha256_file(res.samples_path))
        self.assertEqual(done["pid"], h.pid)
        self.assertEqual(done["interval_s"], 0.05)
        self.assertTrue(done["discovery"]["tj"])

    def test_configured_interval_97_and_200_ms(self):
        for interval in (0.097, 0.2):
            with self.subTest(interval=interval):
                self.tearDown_dir()
                spec, h, res = self.run_real(interval, 1.0)
                a = tcol.analyze_samples(res.samples_path)
                self.assertEqual(a["requested_interval_ms"], interval * 1000.0)
                self.assertLess(abs(a["rel_dev_median"]), 0.3)
                self.assertGreaterEqual(a["n_samples"], 4)

    def tearDown_dir(self):
        # fresh output directory for repeated runs inside one test
        import shutil

        shutil.rmtree(self.dir / "out", ignore_errors=True)
        self.handles.clear()

    def test_observer_off_collects_nothing_and_never_zero(self):
        make_sysfs(self.dir / "sys")
        spec = make_spec(self.dir)
        h = tcol.TelemetryCollectorHandle(spec, observer="off")
        r = h.start()
        self.assertEqual(r.status, tcol.NOT_COLLECTED)
        self.assertIsNone(r.pid)
        res = h.stop()
        self.assertEqual(res.status, tcol.NOT_COLLECTED)
        self.assertIsNone(res.samples_path)
        self.assertIsNone(res.done)
        self.assertFalse((self.dir / "out").exists())  # no power file, no directory
        self.assertIsNone(h.pid)
        with self.assertRaises(TelemetryError) as c:
            tcol.TelemetryCollectorHandle(spec, observer="maybe")
        self.assertEqual(c.exception.code, "TC-OBSERVER")

    def test_handshake_timeout_reaps_only_own_process(self):
        spec = make_spec(self.dir, handshake_timeout_s=0.3)
        bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(lambda: (bystander.kill(), bystander.wait()))
        h = self.handle(spec, command=[sys.executable, "-c", "import time; time.sleep(60)"])
        t0 = time.monotonic()
        with self.assertRaises(CollectorStartError) as c:
            h.start()
        self.assertEqual(c.exception.code, "TC-HANDSHAKE-TIMEOUT")
        self.assertLess(time.monotonic() - t0, 5.0)
        self.assertFalse(h.is_running())
        self.assertIsNone(bystander.poll())  # unrelated process untouched

    def test_child_exit_before_ready(self):
        spec = make_spec(self.dir)
        h = self.handle(spec, command=[sys.executable, "-c", "raise SystemExit(7)"])
        with self.assertRaises(CollectorStartError) as c:
            h.start()
        self.assertEqual(c.exception.code, "TC-EXIT-EARLY")
        self.assertIn("7", c.exception.message)

    def test_bad_ready_marker_rejected(self):
        spec = make_spec(self.dir)
        code = (
            "import json,sys,time; "
            f"open({spec.ready_path!r},'w').write(json.dumps({{'state':'READY','pid':1}})); time.sleep(30)"
        )
        Path(spec.ready_path).parent.mkdir(parents=True, exist_ok=True)
        h = self.handle(spec, command=[sys.executable, "-c", code])
        with self.assertRaises(CollectorStartError) as c:
            h.start()
        self.assertEqual(c.exception.code, "TC-READY-BAD")
        self.assertFalse(h.is_running())

    def test_stale_files_refused(self):
        spec = make_spec(self.dir)
        Path(spec.output_csv).parent.mkdir(parents=True)
        Path(spec.output_csv).write_text("old\n")
        h = self.handle(spec)
        with self.assertRaises(CollectorStartError) as c:
            h.start()
        self.assertEqual(c.exception.code, "TC-STALE")
        self.assertEqual(Path(spec.output_csv).read_text(), "old\n")  # old evidence untouched

    def test_kill_own_only_leaves_bystander(self):
        spec = make_spec(self.dir)
        code = (
            "import json,os,time; "
            f"open({spec.ready_path!r},'w').write(json.dumps({{'state':'READY','pid':os.getpid()}})); time.sleep(60)"
        )
        Path(spec.ready_path).parent.mkdir(parents=True, exist_ok=True)
        bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(lambda: (bystander.kill(), bystander.wait()))
        h = self.handle(spec, command=[sys.executable, "-c", code])
        h.start()
        own = h.pid
        self.assertTrue(h.is_running())
        self.assertTrue(h.kill_own_only())
        self.assertFalse(pid_alive(own) and h.is_running())
        self.assertFalse(h.kill_own_only())  # idempotent
        self.assertIsNone(bystander.poll())
        res = h.stop()
        self.assertEqual(res.status, "KILLED")
        self.assertTrue(res.killed)

    def test_sigterm_stops_gracefully_with_marker(self):
        make_sysfs(self.dir / "sys")
        h = self.handle(make_spec(self.dir))
        h.start()
        time.sleep(0.3)
        h._proc.send_signal(signal.SIGTERM)
        res = h.stop()
        self.assertEqual(res.status, "COMPLETED")
        self.assertEqual(res.exit_reason, "sigterm")
        self.assertEqual(res.exit_code, 0)

    def test_sigint_reported_distinctly_from_sigterm(self):
        make_sysfs(self.dir / "sys")
        h = self.handle(make_spec(self.dir))
        h.start()
        time.sleep(0.2)
        h._proc.send_signal(signal.SIGINT)
        res = h.stop()
        self.assertEqual(res.status, "COMPLETED")
        self.assertEqual(res.exit_reason, "sigint")
        self.assertEqual(res.exit_code, 0)

    def test_stop_preserves_parent_gone_status_never_clobbers_with_completed(self):
        make_sysfs(self.dir / "sys")
        h = self.handle(make_spec(self.dir))
        h.start()
        time.sleep(0.2)
        # Closing stdin triggers parent_gone in child without killing parent
        assert h._proc is not None and h._proc.stdin is not None
        h._proc.stdin.close()
        h._proc.wait(timeout=5.0)
        res = h.stop()
        self.assertEqual(res.status, "PARENT_GONE")
        self.assertEqual(res.exit_reason, "parent_gone")
        self.assertEqual(res.exit_code, tcol.RC_PARENT_GONE)

    def test_parent_exit_makes_child_exit_and_record_it(self):
        make_sysfs(self.dir / "sys")
        spec = make_spec(self.dir)
        spec_file = self.dir / "parent_spec.json"
        spec_file.write_text(spec.to_json())
        helper = (
            "import os, sys\n"
            "from scripts.remote_workflow.jetson_pack.measurement import telemetry_collector as t\n"
            "spec = t.SamplerSpec.from_file(sys.argv[1])\n"
            "h = t.TelemetryCollectorHandle(spec, spec_path=sys.argv[2])\n"
            "print(h.start().pid, flush=True)\n"
            "os._exit(0)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", helper, str(spec_file), str(self.dir / "used_spec.json")],
            cwd=str(PROJECT), capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        child = int(proc.stdout.strip())
        try:
            deadline = time.monotonic() + 6.0
            while time.monotonic() < deadline and not Path(spec.done_path).exists():
                time.sleep(0.05)
            self.assertTrue(Path(spec.done_path).exists(), "collector did not notice parent exit")
            done = json.loads(Path(spec.done_path).read_text())
            self.assertEqual(done["status"], "PARENT_GONE")
            self.assertEqual(done["exit_code"], tcol.RC_PARENT_GONE)
            self.assertEqual(done["exit_reason"], "parent_gone")
            self.assertEqual(done["files"]["samples.csv"]["sha256"], sha256_file(spec.output_csv))
            time.sleep(0.3)
            self.assertFalse(pid_alive(child))
        finally:
            if pid_alive(child):
                os.kill(child, signal.SIGKILL)  # test cleanup of the process this test started

    def run_cli(self, spec_text: str):
        p = self.dir / "cli_spec.json"
        p.write_text(spec_text)
        return subprocess.run(
            [sys.executable, "-B", "-m", tcol.MODULE_NAME, "--spec", str(p)],
            cwd=str(PROJECT), capture_output=True, text=True, timeout=15,
        )

    def test_cli_exit_codes(self):
        h = subprocess.run([sys.executable, "-B", "-m", tcol.MODULE_NAME, "--help"], cwd=str(PROJECT), capture_output=True, text=True, timeout=15)
        self.assertEqual(h.returncode, 0)
        self.assertIn("--spec", h.stdout)
        r = self.run_cli("{broken")
        self.assertEqual(r.returncode, tcol.RC_BAD_SPEC)
        # parent_pid does not match the real parent (this test process) -> refuse before any file is made
        wrong = make_spec(self.dir, parent_pid=os.getpid() + 7)
        r = self.run_cli(wrong.to_json())
        self.assertEqual(r.returncode, tcol.RC_PARENT_GONE)
        self.assertFalse(Path(wrong.output_csv).exists())
        # existing output is never overwritten
        ok = make_spec(self.dir)
        Path(ok.output_csv).parent.mkdir(parents=True, exist_ok=True)
        Path(ok.output_csv).write_text("keep\n")
        r = self.run_cli(ok.to_json())
        self.assertEqual(r.returncode, tcol.RC_OUTPUT_EXISTS)
        self.assertEqual(Path(ok.output_csv).read_text(), "keep\n")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


class AnalyzeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.csv = Path(self.tmp.name) / "s.csv"

    def assertCode(self, code, fn, *a, **kw):
        with self.assertRaises(TelemetryError) as c:
            fn(*a, **kw)
        self.assertEqual(c.exception.code, code)

    def test_perfect_50ms(self):
        write_samples_csv(self.csv, [i * 50 * MS for i in range(21)], read_ns=2 * MS)
        a = tcol.analyze_samples(self.csv)
        self.assertEqual(a["n_samples"], 21)
        self.assertAlmostEqual(a["interval_median_ms"], 50.0)
        self.assertAlmostEqual(a["interval_p95_ms"], 50.0)
        self.assertAlmostEqual(a["interval_max_ms"], 50.0)
        self.assertEqual((a["gap_count"], a["missing_sample_estimate"]), (0, 0))
        self.assertEqual(a["coverage"], 1.0)
        self.assertAlmostEqual(a["rel_dev_median"], 0.0)
        self.assertAlmostEqual(a["effective_rate_hz"], 20.0)
        self.assertTrue(a["interval_conformant"])
        self.assertAlmostEqual(a["read_median_ms"], 2.0)

    def test_gap_hand_data(self):
        ts = [0, 50 * MS, 100 * MS, 250 * MS, 300 * MS]  # 150 ms hole = 2 missing samples
        write_samples_csv(self.csv, ts)
        a = tcol.analyze_samples(self.csv, max_gap_s=0.1)
        self.assertEqual(a["gap_count"], 1)
        self.assertEqual(a["missing_sample_estimate"], 2)
        self.assertAlmostEqual(a["coverage"], 5 / 7)
        self.assertAlmostEqual(a["max_gap_ms"], 150.0)
        self.assertAlmostEqual(a["interval_median_ms"], 50.0)
        self.assertAlmostEqual(a["interval_p95_ms"], 135.0)  # R7: 50 + 0.85*(150-50)
        self.assertTrue(a["max_gap_exceeded"])
        self.assertAlmostEqual(a["rel_dev_mean"], (300 / 4 - 50) / 50)

    def test_gap_threshold_is_strictly_above_1p5x(self):
        write_samples_csv(self.csv, [0, 75 * MS, 150 * MS])  # exactly 1.5x -> not a gap
        self.assertEqual(tcol.analyze_samples(self.csv)["gap_count"], 0)
        write_samples_csv(self.csv, [0, 76 * MS, 152 * MS])
        self.assertEqual(tcol.analyze_samples(self.csv)["gap_count"], 2)

    def test_fake_1hz_sequence_flagged(self):
        # requested 50 ms but the series is a 1 Hz sequence (or a 45 s blackout between two samples)
        write_samples_csv(self.csv, [i * S for i in range(30)])
        a = tcol.analyze_samples(self.csv)
        self.assertFalse(a["interval_conformant"])
        self.assertAlmostEqual(a["rel_dev_median"], 19.0)
        self.assertEqual(a["gap_count"], 29)
        self.assertAlmostEqual(a["coverage"], 30 / (30 + 29 * 19))
        write_samples_csv(self.csv, [0, 45 * S])
        b = tcol.analyze_samples(self.csv)
        self.assertEqual(b["missing_sample_estimate"], 899)
        self.assertLess(b["coverage"], 0.01)

    def test_timestamp_defects_rejected(self):
        write_samples_csv(self.csv, [0, 50 * MS, 40 * MS, 90 * MS])
        self.assertCode("TL-NONMONO", tcol.analyze_samples, self.csv)
        write_samples_csv(self.csv, [0, 50 * MS, 2**63 - 1, 3])  # counter wrap-around
        self.assertCode("TL-NONMONO", tcol.analyze_samples, self.csv)
        write_samples_csv(self.csv, [0, 50 * MS, 50 * MS, 100 * MS])
        self.assertCode("TL-DUP", tcol.analyze_samples, self.csv)
        self.assertCode("TL-DUP", tcol.load_power_samples, self.csv)

    def test_format_defects_rejected(self):
        self.csv.write_text("a,b\n1,2\n")
        self.assertCode("TL-HEADER", tcol.analyze_samples, self.csv)
        self.csv.write_text("t_mono_ns,requested_interval_ns\n")
        self.assertCode("TL-EMPTY", tcol.analyze_samples, self.csv)
        self.csv.write_text("t_mono_ns,requested_interval_ns\n12.5,50000000\n99,50000000\n")
        self.assertCode("TL-PARSE", tcol.analyze_samples, self.csv)
        write_samples_csv(self.csv, [0], req_ns=50 * MS)
        self.assertCode("TL-TOO-FEW", tcol.analyze_samples, self.csv)
        write_samples_csv(self.csv, [0, 50 * MS], req_ns=50 * MS)
        self.assertCode("TL-INTERVAL", tcol.analyze_samples, self.csv, requested_interval_s=0.1)
        self.csv.write_text("t_mono_ns,requested_interval_ns\n0,50000000\n50000000,97000000\n")
        self.assertCode("TL-INTERVAL", tcol.analyze_samples, self.csv)
        write_samples_csv(self.csv, [0, 50 * MS], req_ns=None)
        self.assertCode("TL-INTERVAL", tcol.analyze_samples, self.csv)
        self.assertEqual(tcol.analyze_samples(self.csv, requested_interval_s=0.05)["n_samples"], 2)

    def test_blank_power_cells_load_as_none(self):
        write_samples_csv(self.csv, [0, 50 * MS, 100 * MS], watts=[5.0, None, 6.5])
        self.assertEqual(tcol.load_power_samples(self.csv), [(0, 5.0), (50 * MS, None), (100 * MS, 6.5)])
        self.assertCode("TL-HEADER", tcol.load_power_samples, self.csv, "nope_w")


class IntegrationTests(unittest.TestCase):
    @staticmethod
    def ramp(ts_s=(0, 1, 2, 3, 4)):
        return [(int(t * S), 10.0 + t) for t in ts_s]

    @staticmethod
    def wins(*pairs):
        return [(int(a * S), int(b * S)) for a, b in pairs]

    def assertCode(self, code, fn, *a, **kw):
        with self.assertRaises(TelemetryError) as c:
            fn(*a, **kw)
        self.assertEqual(c.exception.code, code)

    def test_constant_power(self):
        s = [(int(t * S), 10.0) for t in range(5)]
        r = tcol.integrate_window_power(s, self.wins((0.5, 1.5), (1.5, 2.5)), max_gap_ns=2 * S)
        self.assertEqual(r["status"], "OK")
        self.assertAlmostEqual(r["total_mj_per_window"], 10000.0, places=6)  # 1000*20 J/2
        self.assertAlmostEqual(r["mean_power_w"], 10.0)
        self.assertEqual(r["increment_status"], "BASELINE_NOT_MEASURED")
        self.assertIsNone(r["increment_mj_per_window"])

    def test_ramp_interpolated_trapezoid_and_baselines(self):
        w = self.wins((0.5, 1.5), (1.5, 2.5))
        r = tcol.integrate_window_power(self.ramp(), w, 4.0, max_gap_ns=2 * S)
        self.assertAlmostEqual(r["total_mj_per_window"], 11500.0, places=6)  # 23 J * 1000 / 2
        self.assertAlmostEqual(r["increment_mj_per_window"], 7500.0, places=6)  # (23-8) J
        lin = IdleBaseline("linear", pre_w=4.0, post_w=6.0, t_pre_ns=0, t_post_ns=4 * S)
        r = tcol.integrate_window_power(self.ramp(), w, lin, max_gap_ns=2 * S)
        self.assertAlmostEqual(r["increment_mj_per_window"], 6750.0, places=6)  # (23-9.5) J
        self.assertAlmostEqual(r["idle_drift_w"], 2.0)
        self.assertAlmostEqual(r["mean_idle_w"], 4.75)
        mean = IdleBaseline("mean", pre_w=4.0, post_w=6.0)
        r = tcol.integrate_window_power(self.ramp(), w, mean, max_gap_ns=2 * S)
        self.assertAlmostEqual(r["increment_mj_per_window"], 6500.0, places=6)

    def test_negative_increment_keeps_sign(self):
        r = tcol.integrate_window_power(self.ramp(), self.wins((0.5, 1.5), (1.5, 2.5)), 20.0, max_gap_ns=2 * S)
        self.assertAlmostEqual(r["increment_mj_per_window"], -8500.0, places=6)  # (23-40) J / 2
        self.assertAlmostEqual(r["legacy_increment_mj_per_window"], -8500.0, places=6)
        self.assertLess(r["delta_power_w"], 0.0)

    def test_window_power_outputs_legacy_and_integral_side_by_side_and_refuses_obs_subtraction(self):
        # 2 windows of 0.5s and 1.0s over a 2.0s span (0.5s gap => 0.25 unaccounted_wall_fraction)
        s = [(int(t * S), 10.0) for t in range(5)]
        r = tcol.integrate_window_power(s, self.wins((0.5, 1.0), (1.5, 2.5)), 4.0, max_gap_ns=2 * S)
        self.assertEqual(r["status"], "OK")
        self.assertAlmostEqual(r["raw_power_w"], 10.0)
        self.assertAlmostEqual(r["delta_power_w"], 6.0)
        self.assertAlmostEqual(r["unaccounted_wall_fraction"], 0.25)
        self.assertAlmostEqual(r["mean_window_wall_ms"], 750.0)
        # Full-span trapezoid integral: 10 W * 2.0 s / 2 = 10000 mJ/win; increment: 6 W * 2.0 s / 2 = 6000 mJ/win
        self.assertAlmostEqual(r["total_mj_per_window"], 10000.0, places=6)
        self.assertAlmostEqual(r["increment_mj_per_window"], 6000.0, places=6)
        # R1 legacy product formula: 10 W * 750 ms = 7500 mJ/win; increment: 6 W * 750 ms = 4500 mJ/win
        self.assertAlmostEqual(r["legacy_total_mj_per_window"], 7500.0, places=6)
        self.assertAlmostEqual(r["legacy_increment_mj_per_window"], 4500.0, places=6)
        self.assertFalse(r["observer_overhead_subtracted"])
        self.assertCode(
            "TL-NO-OBS-SUBTRACT",
            tcol.integrate_window_power,
            s,
            self.wins((0.5, 1.5)),
            4.0,
            max_gap_ns=2 * S,
            allow_observer_overhead_subtraction=True,
        )

    def test_unmeasured_or_out_of_range_baseline_is_not_invented(self):
        w = self.wins((0.5, 1.5), (1.5, 2.5))
        r = tcol.integrate_window_power(self.ramp(), w, IdleBaseline("mean", pre_w=4.0), max_gap_ns=2 * S)
        self.assertEqual(r["increment_status"], "BASELINE_NOT_MEASURED")
        self.assertIsNone(r["increment_mj_per_window"])
        self.assertIsNotNone(r["total_mj_per_window"])
        late = IdleBaseline("linear", pre_w=4.0, post_w=6.0, t_pre_ns=1 * S, t_post_ns=4 * S)
        r = tcol.integrate_window_power(self.ramp(), w, late, max_gap_ns=2 * S)
        self.assertEqual(r["increment_status"], "BASELINE_OUT_OF_RANGE")
        self.assertIsNone(r["increment_mj_per_window"])

    def test_busy_and_other_time_fractions(self):
        s = [(int(t * S), 10.0) for t in range(5)]
        r = tcol.integrate_window_power(s, self.wins((0.5, 1.0), (1.5, 2.5)), max_gap_ns=2 * S)
        self.assertAlmostEqual(r["window_busy_fraction"], 0.75)
        self.assertAlmostEqual(r["other_time_fraction"], 0.25)
        self.assertAlmostEqual(r["total_mj_per_window"], 1000.0 * 20.0 / 2)  # interval 0.5..2.5 is 2 s

    def test_boundary_needs_valid_samples_on_both_sides(self):
        s = [(int(t * S), 10.0) for t in range(1, 5)]  # first sample at 1 s
        r = tcol.integrate_window_power(s, self.wins((0.5, 2.5)), max_gap_ns=2 * S)
        self.assertEqual(r["status"], "BOUNDARY_UNBRACKETED")
        self.assertIsNone(r["total_mj_per_window"])
        s = [(0, None), (1 * S, 10.0), (2 * S, 10.0), (3 * S, 10.0)]  # invalid sample cannot bracket
        r = tcol.integrate_window_power(s, self.wins((0.5, 2.5)), max_gap_ns=2 * S)
        self.assertEqual(r["status"], "BOUNDARY_UNBRACKETED")
        s = [(int(t * S), 10.0) for t in range(0, 3)]  # right end after last sample
        r = tcol.integrate_window_power(s, self.wins((0.5, 2.5)), max_gap_ns=2 * S)
        self.assertEqual(r["status"], "BOUNDARY_UNBRACKETED")

    def test_sample_exactly_on_boundary_is_accepted(self):
        s = [(int(0.5 * S), 10.0), (int(1.5 * S), 10.0), (int(2.5 * S), 10.0)]
        r = tcol.integrate_window_power(s, self.wins((0.5, 2.5)), max_gap_ns=2 * S)
        self.assertEqual(r["status"], "OK")
        self.assertAlmostEqual(r["total_mj_per_window"], 20000.0)

    def test_gap_beyond_limit_is_not_integrated_across(self):
        s = [(int(t * S), 10.0) for t in (0, 1, 2, 6, 7)]
        r = tcol.integrate_window_power(s, self.wins((0.5, 6.5)), max_gap_ns=int(1.5 * S))
        self.assertEqual(r["status"], "GAP_EXCEEDED")
        self.assertIsNone(r["total_mj_per_window"])
        self.assertEqual(len(r["gaps"]), 1)
        self.assertEqual(r["gaps"][0]["gap_ns"], 4 * S)
        self.assertAlmostEqual(r["covered_s"], 2.0)
        # an invalid (None) sample merges two intervals; allowed only while the merged gap fits the limit
        s = [(0, 10.0), (1 * S, 10.0), (2 * S, 10.0), (3 * S, None), (4 * S, 10.0), (5 * S, 10.0)]
        self.assertEqual(tcol.integrate_window_power(s, self.wins((0.5, 4.5)), max_gap_ns=int(1.5 * S))["status"], "GAP_EXCEEDED")
        ok = tcol.integrate_window_power(s, self.wins((0.5, 4.5)), max_gap_ns=int(2.5 * S))
        self.assertEqual(ok["status"], "OK")
        self.assertAlmostEqual(ok["mean_power_w"], 10.0)

    def test_periodic_includes_sleep(self):
        s = [(int(t * S), 5.0) for t in range(6)]
        r = tcol.integrate_periodic_power(s, [0, 1 * S, 2 * S, 3 * S], 1 * S, max_gap_ns=2 * S)
        self.assertEqual(r["status"], "OK")
        self.assertEqual((r["t0_ns"], r["t1_ns"]), (0, 4 * S))
        self.assertAlmostEqual(r["total_mj_per_window"], 5000.0)  # 5 W * 1 s per schedule period
        self.assertEqual(r["overrun_count"], 0)
        self.assertAlmostEqual(r["actual_hz"], 1.0)
        self.assertAlmostEqual(r["raw_total_power_w"], 5.0)
        self.assertIsNone(r["mean_delta_power_w"])
        self.assertCode("TL-NONMONO", tcol.integrate_periodic_power, s, [0, 2 * S, 1 * S], 1 * S, max_gap_ns=2 * S)

    def test_periodic_overrun_validation_and_non_negative_other_fraction(self):
        s = [(int(t * S), 6.0) for t in range(7)]
        # Validation: length mismatch, end <= start, overlapping windows
        self.assertCode("TL-WINDOWS", tcol.integrate_periodic_power, s, [0, 1 * S], 1 * S, max_gap_ns=2 * S, window_ends_ns=[500 * MS])
        self.assertCode("TL-WINDOWS", tcol.integrate_periodic_power, s, [0, 1 * S], 1 * S, max_gap_ns=2 * S, window_ends_ns=[0, 1500 * MS])
        self.assertCode("TL-WINDOWS", tcol.integrate_periodic_power, s, [0, 1 * S], 1 * S, max_gap_ns=2 * S, window_ends_ns=[1200 * MS, 1500 * MS])
        # Overrun on last window: starts=[0, 1s], ends=[0.5s, 2.5s] => dur=[0.5s, 1.5s], t1=2.5s
        r = tcol.integrate_periodic_power(
            s, [0, 1 * S], 1 * S, 8.0, max_gap_ns=2 * S, window_ends_ns=[500 * MS, 2500 * MS]
        )
        self.assertEqual(r["status"], "OK")
        self.assertEqual(r["overrun_count"], 1)
        self.assertAlmostEqual(r["actual_hz"], 2.0 / 2.5, places=6)
        self.assertGreaterEqual(r["other_time_fraction"], 0.0)
        self.assertAlmostEqual(r["other_time_fraction"], 0.2, places=6)
        self.assertAlmostEqual(r["idle_sleep_fraction"], 0.2, places=6)
        self.assertAlmostEqual(r["raw_total_power_w"], 6.0, places=6)
        self.assertAlmostEqual(r["mean_delta_power_w"], -2.0, places=6)  # negative delta preserved
        self.assertCode(
            "TL-NO-OBS-SUBTRACT",
            tcol.integrate_periodic_power,
            s,
            [0, 1 * S],
            1 * S,
            max_gap_ns=2 * S,
            allow_observer_overhead_subtraction=True,
        )

    def test_input_validation(self):
        s = [(int(t * S), 10.0) for t in range(5)]
        self.assertCode("TL-WINDOWS", tcol.integrate_window_power, s, [], max_gap_ns=S)
        self.assertCode("TL-WINDOWS", tcol.integrate_window_power, s, [(2 * S, 2 * S)], max_gap_ns=S)
        self.assertCode("TL-WINDOWS", tcol.integrate_window_power, s, [(0, 2 * S), (1 * S, 3 * S)], max_gap_ns=S)
        self.assertCode("TL-GAP-LIMIT", tcol.integrate_window_power, s, [(0, S)], max_gap_ns=0)
        bad = [(0, 1.0), (2 * S, 1.0), (1 * S, 1.0)]
        self.assertCode("TL-NONMONO", tcol.integrate_window_power, bad, [(0, 2 * S)], max_gap_ns=3 * S)
        self.assertCode("TL-BASELINE", tcol.integrate_window_power, s, [(0, S)], float("nan"), max_gap_ns=2 * S)
        self.assertCode("TL-BASELINE", tcol.integrate_window_power, s, [(0, S)], IdleBaseline("quad", pre_w=1.0), max_gap_ns=2 * S)

    def test_from_collected_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.csv"
            write_samples_csv(p, [i * 100 * MS for i in range(31)], watts=[8.0] * 31)
            samples = tcol.load_power_samples(p)
            r = tcol.integrate_window_power(samples, [(500 * MS, 1500 * MS), (1500 * MS, 2500 * MS)], 3.0, max_gap_ns=300 * MS)
            self.assertAlmostEqual(r["total_mj_per_window"], 8000.0 * 2 / 2, places=6)
            self.assertAlmostEqual(r["increment_mj_per_window"], 5000.0, places=6)


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------


class StaticChecks(unittest.TestCase):
    def test_python310_syntax_stdlib_only_and_no_foreign_kill(self):
        text = MODULE_PATH.read_text(encoding="utf-8")
        tree = ast.parse(text, feature_version=(3, 10))
        stdlib = set(sys.stdlib_module_names)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    self.assertTrue(top in stdlib or top == "scripts", a.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertTrue(top in stdlib or top == "scripts", node.module)
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, ("file_digest", "trapezoid", "UTC", "killpg"))
        # the only process-signalling calls are on the handle's own Popen object
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("kill", "terminate", "send_signal"):
                    base = node.func.value
                    self.assertIsInstance(base, ast.Name)
                    self.assertEqual(base.id, "proc")
                self.assertNotEqual((getattr(node.func.value, "id", None), node.func.attr), ("os", "kill"))

    def test_collector_writes_no_system_files(self):
        text = MODULE_PATH.read_text(encoding="utf-8")
        for token in ("nvpmodel", "jetson_clocks", "/etc/", "shutil.rmtree"):
            self.assertNotIn(token, text)


class EdgeArtifactsContractTests(unittest.TestCase):
    def setUp(self) -> None:
        from scripts.remote_workflow.jetson_pack.verification import artifacts as ea

        self.ea = ea

    def test_pure_stdlib_35_schemas_and_statuses(self) -> None:
        src = (PROJECT / "scripts/remote_workflow/jetson_pack/verification/artifacts.py").read_text(encoding="utf-8")
        tree = ast.parse(src, feature_version=(3, 10))
        stdlib = set(sys.stdlib_module_names)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.assertIn(a.name.split(".")[0], stdlib, a.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split(".")[0], stdlib, node.module)
        self.assertEqual(len(self.ea.ARTIFACT_SCHEMAS), 35)
        self.assertEqual(self.ea.ARTIFACT_SCHEMAS["repeat_per_window.csv"], self.ea.ARTIFACT_SCHEMAS["per_window.csv"])
        self.assertEqual(len(self.ea.TASK_STATUSES), 11)
        self.assertIn("LEGAL_SKIP", self.ea.TASK_STATUSES)
        self.assertIn("PAUSED_COOLDOWN", self.ea.TASK_STATUSES)

    def test_slim_independent_vectors_and_wrap(self) -> None:
        checker = self.ea._verify_slim_arrays
        eq = {"legacy_km": [1.0] * 701, "slim_km": [1.0] * 701, "checked": True,
              "status": "PASS", "report": {"PASS": True, "wraparound_checked": True,
                                           "max_abs_diff": 0.0, "max_abs_diff_tol": 1e-5}}
        checker(eq)
        for i in (349, 700):
            bad = [1.0] * 701
            bad[i] = 1.001
            with self.assertRaises(ValueError):
                checker(dict(eq, slim_km=bad))
        with self.assertRaises(ValueError):
            checker(dict(eq, legacy_km=[1.0] * 700))

    def test_renderers_and_extension_binding_reject_corrupt_payloads(self) -> None:
        ea = self.ea
        # NaN/Inf rejected in CSV, JSONL, JSON
        with self.assertRaises(ValueError) as ctx_csv:
            ea.render_csv_bytes(["a", "b"], [{"a": 1, "b": float("nan")}])
        self.assertIn("E_ARTIFACT_NON_FINITE", str(ctx_csv.exception))
        with self.assertRaises(ValueError) as ctx_jsonl:
            ea.render_jsonl_bytes([{"a": float("inf")}])
        self.assertIn("E_ARTIFACT_NON_FINITE", str(ctx_jsonl.exception))
        with self.assertRaises(ValueError) as ctx_json:
            ea.render_json_bytes({"x": float("-inf")})
        self.assertIn("E_ARTIFACT_NON_FINITE", str(ctx_json.exception))

        # Legally empty fields allowed in CSV
        b = ea.render_csv_bytes(["a", "b"], [{"a": 1, "b": ""}, {"a": 2, "b": None}])
        self.assertEqual(b.decode("utf-8"), "a,b\n1,\n2,\n")

        # JSON payload written to .csv must be rejected
        errs_csv = ea.check_content_matches_extension("per_window.csv", b'{"status": "PASS"}\n')
        self.assertTrue(any("E_ARTIFACT_FORMAT" in e for e in errs_csv), errs_csv)
        # Pretty-printed multi-line JSON written to .jsonl must be rejected
        errs_jsonl = ea.check_content_matches_extension("phase_events.jsonl", b'{\n  "phase": "pre_exit"\n}\n')
        self.assertTrue(any("E_ARTIFACT_FORMAT" in e for e in errs_jsonl), errs_jsonl)
        # NaN in JSON rejected
        errs_json = ea.check_content_matches_extension("mode_check.json", b'{"x": NaN}\n')
        self.assertTrue(any("E_ARTIFACT_NON_FINITE" in e for e in errs_json), errs_json)

    def test_validate_task_artifacts_ab_ba_power_memory_and_anti_cloning(self) -> None:
        ea = self.ea
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Anti-cloning: identical bytes across distinct expected_outputs rejected
            clone_dir = root / "cloned"
            clone_dir.mkdir()
            same_json = ea.render_json_bytes(
                {
                    "schema": "s",
                    "task_id": "T1",
                    "mode": "15W",
                    "execution_env": "pilot",
                    "effective_parameters": {},
                    "status": "PASS",
                    "config_id": "c",
                    "backend": "cpu1",
                    "block_sizes": [16],
                    "repeats": 1,
                    "results_by_block_size": {},
                    "a3_gate_decision": "PASS",
                }
            )
            (clone_dir / "a.json").write_bytes(same_json)
            (clone_dir / "b.json").write_bytes(same_json)
            res_clone = ea.validate_task_artifacts(
                clone_dir,
                {"task_id": "T1", "mode": "15W", "expected_outputs": ["a.json", "b.json"]},
            )
            self.assertFalse(res_clone["ok"])
            self.assertTrue(any("E_ARTIFACT_CLONED_PAYLOAD" in e for e in res_clone["errors"]), res_clone["errors"])

            # 2. AB/BA paired latency recomputation (BA order: B runs slot 1 BEFORE A slot 2)
            ab_dir = root / "ba_task"
            ab_dir.mkdir()
            cols_pair = ea.ARTIFACT_SCHEMAS["pair_A_per_window.csv"]["required_columns"]
            rows_b = [
                {
                    "seq_idx": i, "window_idx": i,
                    "t_begin_ns": 1_000_000 + i * 20_000_000,
                    "t_end_ns": 1_000_000 + i * 20_000_000 + 11_000_000,
                    "wall_ms": 11.0, "stage_a_ms": 1.0, "stage_b_ms": 2.0, "stage_c_ms": 8.0,
                    "gap_ns": 0, "pred_range_km": 2.5, "window_center_s": 3600.0 + i,
                    "overrun": 0, "wrap_flag": 0, "leg": "B", "observer": "on", "execution_slot": 1,
                }
                for i in range(4)
            ]
            rows_a = [
                {
                    "seq_idx": i, "window_idx": i,
                    "t_begin_ns": 200_000_000 + i * 20_000_000,
                    "t_end_ns": 200_000_000 + i * 20_000_000 + 10_000_000,
                    "wall_ms": 10.0, "stage_a_ms": 1.0, "stage_b_ms": 2.0, "stage_c_ms": 7.0,
                    "gap_ns": 0, "pred_range_km": 2.5, "window_center_s": 3600.0 + i,
                    "overrun": 0, "wrap_flag": 0, "leg": "A", "observer": "off", "execution_slot": 2,
                }
                for i in range(4)
            ]
            pa_bytes = ea.render_csv_bytes(cols_pair, rows_a)
            pb_bytes = ea.render_csv_bytes(cols_pair, rows_b)
            (ab_dir / "pair_A_per_window.csv").write_bytes(pa_bytes)
            (ab_dir / "pair_B_per_window.csv").write_bytes(pb_bytes)
            (ab_dir / "pair_summary.json").write_bytes(
                ea.render_json_bytes(
                    {
                        "schema": "s", "task_id": "BA1", "mode": "15W", "execution_env": "pilot",
                        "effective_parameters": {}, "status": "PASS",
                        "order": "BA", "execution_sequence": ["B_on", "A_off"],
                        "a_mean_ms": 10.0, "a_p99_ms": 10.0,
                        "b_mean_ms": 11.0, "b_p99_ms": 11.0,
                        "delta_mean_pct": 10.0, "delta_p99_pct": 10.0,
                        "ab_ba_analysis": {}, "sandwich_idle": {},
                        "pair_a_sha256": hashlib.sha256(pa_bytes).hexdigest(),
                        "pair_b_sha256": hashlib.sha256(pb_bytes).hexdigest(),
                    }
                )
            )
            ba_task = {
                "task_id": "BA1", "mode": "15W", "experiment_kind": "observer_ab", "order": "BA",
                "window_indices": {"mode": "contiguous", "start": 0, "count": 4},
                "expected_outputs": ["pair_A_per_window.csv", "pair_B_per_window.csv", "pair_summary.json"],
            }
            ba_res = ea.validate_task_artifacts(ab_dir, ba_task)
            self.assertTrue(ba_res["ok"], ba_res["errors"])
            self.assertAlmostEqual(ba_res["recomputed"]["observer_ab"]["delta_mean_pct"], 10.0, places=6)

            # Tamper order to AB without changing timestamps/slots -> must fail recomputation
            bad_ba_task = dict(ba_task, order="AB")
            raw_sum = json.loads((ab_dir / "pair_summary.json").read_text(encoding="utf-8"))
            raw_sum["order"] = "AB"
            (ab_dir / "pair_summary.json").write_bytes(ea.render_json_bytes(raw_sum))
            bad_res = ea.validate_task_artifacts(ab_dir, bad_ba_task)
            self.assertFalse(bad_res["ok"])
            self.assertTrue(any("E_SUMMARY_RAW_MISMATCH" in e for e in bad_res["errors"]), bad_res["errors"])

            # 3. Power recomputation (sustained + LEGAL_SKIP 1 Hz)
            pw_dir = root / "power_sust"
            pw_dir.mkdir()
            idle_cols = ea.ARTIFACT_SCHEMAS["idle_pre.csv"]["required_columns"]
            ina_cols = ea.ARTIFACT_SCHEMAS["ina_trace.csv"]["required_columns"]
            sust_cols = ea.ARTIFACT_SCHEMAS["sustained_windows.csv"]["required_columns"]
            cool_cols = ea.ARTIFACT_SCHEMAS["cooldown.csv"]["required_columns"]
            (pw_dir / "idle_pre.csv").write_bytes(
                ea.render_csv_bytes(
                    idle_cols,
                    [
                        {"sample_idx": 0, "t_mono_ns": 100_000_000, "t_wall_utc": "2026-12-15T00:00:00Z", "vdd_in_w": 4.0, "vdd_cpu_gpu_cv_w": 1.0, "vdd_soc_w": 1.0, "tj_c": 40.0, "gpu_freq_hz": 306000000, "fan_rpm": 2000},
                        {"sample_idx": 1, "t_mono_ns": 300_000_000, "t_wall_utc": "2026-12-15T00:00:01Z", "vdd_in_w": 4.0, "vdd_cpu_gpu_cv_w": 1.0, "vdd_soc_w": 1.0, "tj_c": 40.0, "gpu_freq_hz": 306000000, "fan_rpm": 2000},
                    ],
                )
            )
            (pw_dir / "idle_post.csv").write_bytes(
                ea.render_csv_bytes(
                    idle_cols,
                    [
                        {"sample_idx": 0, "t_mono_ns": 4_000_000_000, "t_wall_utc": "2026-12-15T00:00:04Z", "vdd_in_w": 4.2, "vdd_cpu_gpu_cv_w": 1.0, "vdd_soc_w": 1.0, "tj_c": 41.0, "gpu_freq_hz": 306000000, "fan_rpm": 2000},
                        {"sample_idx": 1, "t_mono_ns": 4_200_000_000, "t_wall_utc": "2026-12-15T00:00:05Z", "vdd_in_w": 4.2, "vdd_cpu_gpu_cv_w": 1.0, "vdd_soc_w": 1.0, "tj_c": 41.0, "gpu_freq_hz": 306000000, "fan_rpm": 2000},
                    ],
                )
            )
            (pw_dir / "ina_trace.csv").write_bytes(
                ea.render_csv_bytes(
                    ina_cols,
                    [
                        {"sample_idx": i, "t_mono_ns": 900_000_000 + i * 200_000_000, "t_wall_utc": "2026-12-15T00:00:01Z", "vdd_in_w": 10.0, "vdd_cpu_gpu_cv_w": 4.0, "vdd_soc_w": 2.0, "tj_c": 45.0, "gpu_freq_hz": 612000000, "fan_rpm": 2100, "phase": "steady"}
                        for i in range(10)
                    ],
                )
            )
            # 2 steady windows covering [1.0s, 2.0s], each 500 ms -> mean 10W * 500ms = 5000 mJ/win
            (pw_dir / "sustained_windows.csv").write_bytes(
                ea.render_csv_bytes(
                    sust_cols,
                    [
                        {"seq_idx": 0, "window_idx": 0, "t_begin_ns": 1_000_000_000, "t_end_ns": 1_500_000_000, "wall_ms": 500.0, "stage_a_ms": 50.0, "stage_b_ms": 50.0, "stage_c_ms": 400.0, "gap_ns": 0, "pred_range_km": 2.0, "in_steady": 1, "wrap_flag": 0},
                        {"seq_idx": 1, "window_idx": 1, "t_begin_ns": 1_500_000_000, "t_end_ns": 2_000_000_000, "wall_ms": 500.0, "stage_a_ms": 50.0, "stage_b_ms": 50.0, "stage_c_ms": 400.0, "gap_ns": 0, "pred_range_km": 2.1, "in_steady": 1, "wrap_flag": 0},
                    ],
                )
            )
            (pw_dir / "cooldown.csv").write_bytes(
                ea.render_csv_bytes(
                    cool_cols,
                    [
                        {"sample_idx": 0, "t_mono_ns": 2_500_000_000, "t_wall_utc": "2026-12-15T00:00:02Z", "elapsed_s": 0.0, "tj_c": 46.0, "idle_tj_c": 40.0, "margin_c": 6.0, "vdd_in_w": 5.0},
                        {"sample_idx": 1, "t_mono_ns": 3_500_000_000, "t_wall_utc": "2026-12-15T00:00:03Z", "elapsed_s": 30.0, "tj_c": 42.0, "idle_tj_c": 40.0, "margin_c": 2.0, "vdd_in_w": 4.2},
                    ],
                )
            )
            (pw_dir / "confirm_power.json").write_bytes(
                ea.render_json_bytes(
                    {
                        "schema": "s", "task_id": "PW1", "mode": "15W", "execution_env": "pilot",
                        "effective_parameters": {}, "status": "PASS",
                        "power_mode_kind": "sustained", "interval_ms": 200.0, "phase_shift_ms": 66.0,
                        "idle_pre_w": 4.0, "idle_post_w": 4.2, "baseline_drift_w": 0.2,
                        "legacy_energy_mj_per_win": 5000.0, "trapezoid_energy_mj_per_win": 5000.0,
                        "steady_window_count": 2, "cooldown_s": 30.0, "legal_skip_reason": "",
                    }
                )
            )
            pw_res = ea.validate_task_artifacts(
                pw_dir,
                {
                    "task_id": "PW1", "mode": "15W", "experiment_kind": "power_interval",
                    "expected_outputs": ["sustained_windows.csv", "ina_trace.csv", "idle_pre.csv", "idle_post.csv", "cooldown.csv", "confirm_power.json"],
                },
            )
            self.assertTrue(pw_res["ok"], pw_res["errors"])
            self.assertAlmostEqual(pw_res["recomputed"]["power"]["trapezoid_energy_mj_per_win"], 5000.0, places=4)

            # 4. Memory recomputation + lifecycle phases
            mem_dir = root / "mem_task"
            mem_dir.mkdir()
            rss_cols = ea.ARTIFACT_SCHEMAS["rss_trace.csv"]["required_columns"]
            rss_bytes = ea.render_csv_bytes(
                rss_cols,
                [
                    {"t_mono_ns": 1000, "pid": 99, "start_ticks": 123, "read_ns": 50, "vm_rss_bytes": 10000, "vm_hwm_bytes": 12000, "pss_bytes": 9000, "mem_available_bytes": 500000, "swap_free_bytes": 100000, "threads": 2, "boundary_phase": "process_start"},
                    {"t_mono_ns": 5000, "pid": 99, "start_ticks": 123, "read_ns": 50, "vm_rss_bytes": 14000, "vm_hwm_bytes": 16000, "pss_bytes": 13000, "mem_available_bytes": 490000, "swap_free_bytes": 100000, "threads": 2, "boundary_phase": "steady_start"},
                    {"t_mono_ns": 5900, "pid": 99, "start_ticks": 123, "read_ns": 50, "vm_rss_bytes": 16000, "vm_hwm_bytes": 16000, "pss_bytes": 15000, "mem_available_bytes": 490000, "swap_free_bytes": 100000, "threads": 2, "boundary_phase": "pre_exit"},
                ],
            )
            pe_bytes = ea.render_jsonl_bytes(
                [
                    {"t_mono_ns": 1000, "t_wall_utc": "2026-12-15T00:00:00Z", "pid": 99, "phase": "process_start"},
                    {"t_mono_ns": 2000, "t_wall_utc": "2026-12-15T00:00:00Z", "pid": 99, "phase": "ready_for_input"},
                    {"t_mono_ns": 3000, "t_wall_utc": "2026-12-15T00:00:00Z", "pid": 99, "phase": "first_window_start"},
                    {"t_mono_ns": 4000, "t_wall_utc": "2026-12-15T00:00:00Z", "pid": 99, "phase": "first_window_end"},
                    {"t_mono_ns": 5000, "t_wall_utc": "2026-12-15T00:00:00Z", "pid": 99, "phase": "steady_start"},
                    {"t_mono_ns": 6000, "t_wall_utc": "2026-12-15T00:00:00Z", "pid": 99, "phase": "pre_exit"},
                ]
            )
            (mem_dir / "rss_trace.csv").write_bytes(rss_bytes)
            (mem_dir / "phase_events.jsonl").write_bytes(pe_bytes)
            (mem_dir / "memory_startup_row.json").write_bytes(
                ea.render_json_bytes(
                    {
                        "schema": "s", "task_id": "15W__P1__memory_startup__cpk_Q3_sparse__cpu4__r1",
                        "mode": "15W", "execution_env": "pilot", "effective_parameters": {}, "status": "PASS",
                        "pid": 99, "start_ticks": 123, "backend": "cpu4", "config_id": "cpk_Q3_sparse",
                        "loader_variant": "legacy_checkpoint", "n_rows": 3, "vm_hwm_bytes": 16000,
                        "steady_rss_median_bytes": 15000, "device_fields": {}, "phase_durations_ms": {},
                        "prediction_ok": True,
                        "rss_trace_sha256": hashlib.sha256(rss_bytes).hexdigest(),
                        "phase_events_sha256": hashlib.sha256(pe_bytes).hexdigest(),
                    }
                )
            )
            mem_res = ea.validate_task_artifacts(
                mem_dir,
                {
                    "task_id": "15W__P1__memory_startup__cpk_Q3_sparse__cpu4__r1",
                    "mode": "15W", "experiment_kind": "memory_startup",
                    "expected_outputs": ["rss_trace.csv", "phase_events.jsonl", "memory_startup_row.json"],
                },
            )
            self.assertTrue(mem_res["ok"], mem_res["errors"])
            self.assertEqual(mem_res["recomputed"]["memory"]["vm_hwm_bytes"], 16000)
            self.assertAlmostEqual(mem_res["recomputed"]["memory"]["steady_rss_median_bytes"], 15000.0, places=3)

            # Missing phase must fail
            (mem_dir / "phase_events.jsonl").write_bytes(
                ea.render_jsonl_bytes(
                    [{"t_mono_ns": 1000, "t_wall_utc": "2026-12-15T00:00:00Z", "pid": 99, "phase": "process_start"}]
                )
            )
            bad_mem = ea.validate_artifact_file(
                mem_dir / "phase_events.jsonl",
                expected_task_id="15W__P1__memory_startup__cpk_Q3_sparse__cpu4__r1",
            )
            self.assertFalse(bad_mem["ok"])
            self.assertTrue(any("E_ARTIFACT_MISSING_PHASE" in e for e in bad_mem["errors"]), bad_mem["errors"])

            # 5. LEGAL_SKIP 1 Hz power replay (header-only replay_1hz_windows.csv + proof reason)
            skip_dir = root / "power_skip"
            skip_dir.mkdir()
            replay_cols = ea.ARTIFACT_SCHEMAS["replay_1hz_windows.csv"]["required_columns"]
            (skip_dir / "replay_1hz_windows.csv").write_bytes(ea.render_csv_bytes(replay_cols, []))
            (skip_dir / "confirm_power.json").write_bytes(
                ea.render_json_bytes(
                    {
                        "schema": "s", "task_id": "PW_SKIP", "mode": "15W", "execution_env": "pilot",
                        "effective_parameters": {}, "status": "LEGAL_SKIP",
                        "power_mode_kind": "replay_1hz", "interval_ms": 97.0, "phase_shift_ms": 32.0,
                        "idle_pre_w": None, "idle_post_w": None, "baseline_drift_w": None,
                        "legacy_energy_mj_per_win": None, "trapezoid_energy_mj_per_win": None,
                        "steady_window_count": 0, "cooldown_s": None,
                        "legal_skip_reason": "sustained_mean_ms=1250.0>=1000 and fast10_mean_ms=1240.0>=1000",
                    }
                )
            )
            skip_task = {
                "task_id": "PW_SKIP", "mode": "15W", "experiment_kind": "power_interval",
                "expected_outputs": ["replay_1hz_windows.csv", "confirm_power.json"],
            }
            skip_res = ea.validate_task_artifacts(skip_dir, skip_task, legal_skip=True)
            self.assertTrue(skip_res["ok"], skip_res["errors"])
            # Without legal_skip=True, header-only replay_1hz_windows.csv MUST fail
            noskip_res = ea.validate_task_artifacts(skip_dir, skip_task, legal_skip=False)
            self.assertFalse(noskip_res["ok"])
            self.assertTrue(any("E_ARTIFACT_ROW_COUNT" in e for e in noskip_res["errors"]), noskip_res["errors"])

            # 6. Single-stream per_window.csv vs timing.done.json recomputation & mismatch detection
            aa_dir = root / "aa_task"
            aa_dir.mkdir()
            pw_cols = ea.ARTIFACT_SCHEMAS["per_window.csv"]["required_columns"]
            pw_bytes = ea.render_csv_bytes(
                pw_cols,
                [
                    {
                        "seq_idx": i, "window_idx": i,
                        "t_begin_ns": 10_000_000 + i * 30_000_000,
                        "t_end_ns": 10_000_000 + i * 30_000_000 + (10 + i) * 1_000_000,
                        "wall_ms": float(10 + i), "stage_a_ms": 1.0, "stage_b_ms": 2.0, "stage_c_ms": float(7 + i),
                        "gap_ns": 0, "pred_range_km": 3.0, "window_center_s": 3600.0 + i,
                        "overrun": 0, "wrap_flag": 0,
                    }
                    for i in range(5)
                ],
            )
            ev_bytes = ea.render_jsonl_bytes(
                [{"t_mono_ns": 10_000_000, "event_type": "warmup_end", "window_idx": 0, "detail": {}}]
            )
            (aa_dir / "per_window.csv").write_bytes(pw_bytes)
            (aa_dir / "events.jsonl").write_bytes(ev_bytes)
            (aa_dir / "timing.done.json").write_bytes(
                ea.render_json_bytes(
                    {
                        "schema": "s", "task_id": "AA1", "mode": "15W", "execution_env": "pilot",
                        "effective_parameters": {}, "status": "PASS",
                        "r2_id": "r2", "plan_id": "p", "expected_windows": 5, "actual_windows": 5,
                        "aa_noise_analysis": {"mean_wall_ms": 12.0, "max_wall_ms": 14.0, "overrun_count": 0},
                        "files": {
                            "per_window.csv": {"sha256": hashlib.sha256(pw_bytes).hexdigest()},
                            "events.jsonl": {"sha256": hashlib.sha256(ev_bytes).hexdigest()},
                        },
                    }
                )
            )
            aa_task = {
                "task_id": "AA1", "mode": "15W", "experiment_kind": "observer_aa",
                "window_indices": {"mode": "contiguous", "start": 0, "count": 5},
                "expected_outputs": ["per_window.csv", "events.jsonl", "timing.done.json"],
            }
            aa_res = ea.validate_task_artifacts(aa_dir, aa_task)
            self.assertTrue(aa_res["ok"], aa_res["errors"])
            self.assertAlmostEqual(aa_res["recomputed"]["per_window"]["mean_wall_ms"], 12.0, places=6)


if __name__ == "__main__":
    unittest.main()
