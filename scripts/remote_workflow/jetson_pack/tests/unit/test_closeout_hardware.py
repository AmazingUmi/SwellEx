"""Both P0 contracts through production parsing. All hardware inputs are test doubles."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.verification import artifacts as ea
from scripts.remote_workflow.jetson_pack.benchmark import runner as jr, pilot_executors as pe


# Expectations independent of POWER_MODE_CONTRACTS. EMC=-1 is a template value.
MODES = {"15W": (2, 1_420_800, -1), "10W": (1, 1_190_400, 2_133_000_000)}
PLAN = Path(__file__).resolve().parents[5] / "scripts/remote_workflow/jetson_pack/configs/pilot-plan.json"


class DualModePrecheckTests(unittest.TestCase):
    def invoke(self, root: Path, mode: str, fault: str = ""):
        ident, cpu, emc = MODES[mode]
        task, = (t for t in json.loads(PLAN.read_text())["task_manifest"]["tasks"]
                 if t["mode"] == mode and t["experiment_kind"] == "hardware_precheck")
        self.assertIs(task["telemetry_policy"]["record_tegrastats"], True)
        self.assertIs(task["telemetry_policy"]["record_ina"], True)
        # Only shorten waits in this isolated temporary copy.
        task["calibration_parameters"].update(settle_s=.10, idle_s=.45)
        fs = jr._create_synthetic_sysfs(root / "sys", mode=mode)
        conf, active = jr._create_synthetic_nvpmodel_conf(root / "etc", mode)
        for i in range(4, 8):
            policy = fs / f"devices/system/cpu/cpu{i}/cpufreq"
            policy.mkdir(parents=True)
            (policy / "scaling_max_freq").write_text("1984000")
        hw = fs / "class/hwmon/hwmon0"
        (hw / "samples").write_text("4")
        (hw / "update_interval").write_text("12")
        (hw / "shunt_resistor").write_text("5000")
        changed = {
            "online": ("devices/system/cpu/online", "0-5"),
            "cpu_low": ("devices/system/cpu/cpu1/cpufreq/scaling_max_freq", str(cpu - 1)),
            "cpu_high": ("devices/system/cpu/cpu2/cpufreq/scaling_max_freq", str(cpu + 1)),
            "cpu_missing": ("devices/system/cpu/cpu3/cpufreq/scaling_max_freq", None),
            "governor": ("devices/system/cpu/cpu1/cpufreq/scaling_governor", None),
            "gpu": ("class/devfreq/17000000.gpu/max_freq", "612000001"),
            "gpu_governor": ("class/devfreq/17000000.gpu/governor", None),
            "fan": ("class/hwmon/hwmon2/rpm", None),
            "fan_invalid": ("class/hwmon/hwmon1/pwm1", "unreadable"),
            "ina_channel": ("class/hwmon/hwmon0/curr3_input", None),
            "ina_missing": ("class/hwmon/hwmon0/name", None),
        }
        if fault in changed:
            rel, value = changed[fault]
            if value is None:
                (fs / rel).unlink()
            else:
                (fs / rel).write_text(value)
        if fault == "default":
            conf = jr._create_synthetic_nvpmodel_conf(root / "other", mode)[0]
        if fault == "basename":
            other = conf.with_name("wrong.conf")
            other.write_bytes(conf.read_bytes())
            active.write_text(str(other))
            conf = other
        substitutions = {
            "emc": (f"EMC MAX_FREQ {emc}", f"EMC MAX_FREQ {2133000000 if mode == '15W' else -1}"),
            "mask": ("TPC_PG_MASK 252", "TPC_PG_MASK 0"),
            "template_gpu": ("GPU MAX_FREQ 612000000", "GPU MAX_FREQ 900000000"),
        }
        if fault in substitutions:
            conf.write_text(conf.read_text().replace(*substitutions[fault]))

        def command(cmd):
            if cmd == ["systemctl", "is-active", "nvfancontrol"]:
                return 0, "active", ""
            self.assertEqual(cmd, ["nvpmodel", "-q"])
            if fault == "query_failure":
                return 1, "", "device unavailable"
            label = ("10W" if mode == "15W" else "15W") if fault == "mode" else mode
            return 0, f"NV Power Mode: {label}\n{99 if fault == 'mode_id' else ident}", ""

        def environment(**kwargs):
            state = jr.read_nvpmodel_state(sysfs_root=fs, etc_nvpmodel_conf=conf, var_conf_file_path=active)
            return {"nvpmodel": state, "cuda": {"available": True, "cuda_sm_count": 4}}

        process = subprocess.Popen
        def launch(argv, **kwargs):
            if argv[0] != "stdbuf":
                self.assertEqual(argv[0], sys.executable)
                return process(argv, **kwargs)
            self.assertEqual(argv, ["stdbuf", "-oL", "tegrastats", "--interval", "200"])
            if fault == "missing":
                raise FileNotFoundError("missing tegrastats")
            if fault == "empty":
                program = "pass"
            elif fault == "early":
                program = "print('RAM 1/2MB CPU [0%]')"
            else:
                program = "import time\nwhile True:\n print('RAM 1/2MB CPU [0%]')\n time.sleep(.01)"
            return process([sys.executable, "-u", "-c", program], **kwargs)

        sm = [{"available": True, "cuda_sm_count": 8 if fault == name else 4}
              for name in ("initial_sm", "second_sm")]
        req = dict(sysfs_root=str(fs), etc_nvpmodel_conf=str(conf), var_conf_file_path=str(active),
                   project_root=str(root / "no_sources"))
        with patch.object(jr, "_run_cmd_readonly", side_effect=command), \
                patch.object(jr, "_probe_cuda_sm_count_subprocess", side_effect=sm), \
                patch.object(jr, "collect_env_manifest", side_effect=environment), \
                patch.object(pe.subprocess, "Popen", side_effect=launch):
            return pe.execute_hardware_precheck(req, work_dir=root, task_dir=root, raw_dir=root, task=task,
                                                r2_id="offline", plan_id="offline", mode=mode,
                                                fixture_mode=False, clock=pe.RealExecutionClock())

    def test_both_modes_record_ina_and_tegrastats_with_offline_policy_noise(self):
        for mode, (ident, cpu, emc) in MODES.items():
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                result = self.invoke(root, mode)
                self.assertEqual(result["status"], "PASS")
                artifacts = result["artifacts"]
                actual = json.loads(artifacts["mode_check.json"])
                self.assertEqual((actual["mode_id"], actual["cpu_max_khz"], actual["emc_max_hz"]), (ident, cpu, emc))
                self.assertEqual((actual["online_cpus"], actual["gpu_max_freq_hz"], actual["cuda_sm_count"]),
                                 ("0-3", 612000000, 4))
                self.assertEqual(json.loads((root / "probe.json").read_text())["status"], "PASS")
                self.assertEqual(json.loads((root / "sm_probe.json").read_text())["cuda_sm_count"], 4)
                env = json.loads(artifacts["environment.json"])
                ina = env["ina3221_meta"]
                self.assertEqual((ina["samples"], ina["update_interval"]), (4, 12))
                self.assertEqual(set(ina["channels"]), {"VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"})
                self.assertEqual(ina["shunt_resistors"]["VDD_IN"], 5000)
                rows = list(csv.DictReader(io.StringIO(artifacts["idle_baseline_pre.csv"].decode())))
                self.assertGreaterEqual(len(rows), 2)
                self.assertTrue(all(float(r["fan_rpm"]) == 2100 and float(r["vdd_in_w"]) > 0 for r in rows))
                params = env["effective_parameters"]
                spec = dict(mode=mode, telemetry_policy=dict(interval_ms=200),
                            calibration_parameters=dict(settle_s=.10, idle_s=.45))
                def verify(document):
                    ea._verify_hardware_stream(document, actual, result["summary"]["probe"], params, spec)
                verify(env)
                for key in ("tegrastats_raw", "tegrastats_receipts"):
                    with self.assertRaises(ValueError):
                        verify({**env, key: env[key][:-1]})
                rec = env["tegrastats"]
                self.assertEqual(rec, json.loads((root / "tegrastats_exit.json").read_text()))
                self.assertIn(rec["exit_code"], (0, -15))
                self.assertFalse(Path(f"/proc/{rec['pid']}").exists())
                for file, key in (("tegrastats.txt", "raw_sha256"), ("tegrastats_receipt.jsonl", "receipt_sha256")):
                    data = (root / file).read_bytes()
                    self.assertEqual(hashlib.sha256(data).hexdigest(), rec[key])
                    self.assertEqual(len(data.splitlines()), rec["valid_lines"])
                ts = [json.loads(line)["receipt_mono_ns"] for line in data.splitlines()]
                self.assertTrue(all(a < b for a, b in zip(ts, ts[1:])))
                self.assertTrue(any(rec["settle_start_ns"] <= t < rec["idle_start_ns"] for t in ts))
                self.assertTrue(any(rec["idle_start_ns"] <= t <= rec["idle_end_ns"] for t in ts))

    def test_mismatched_or_unreadable_hardware_preserves_probe_before_wait(self):
        faults = ("mode", "mode_id", "query_failure", "default", "basename", "online", "cpu_low", "cpu_high",
                  "cpu_missing", "gpu", "mask", "emc", "template_gpu", "initial_sm", "second_sm", "governor",
                  "gpu_governor", "fan", "fan_invalid", "ina_missing", "ina_channel")
        for mode in MODES:
            for fault in faults:
                with self.subTest(mode=mode, fault=fault), tempfile.TemporaryDirectory() as d, \
                        patch.object(pe, "_p0_tegrastats", side_effect=AssertionError("reached settle phase")):
                    with self.assertRaisesRegex((RuntimeError, FileNotFoundError),
                                                "E_HARDWARE_PRECHECK_FAILED|E_MISSING_SYSFS|E_SM_COUNT"):
                        self.invoke(Path(d), mode, fault)
                    probe = json.loads((Path(d) / "probe.json").read_text())
                    self.assertEqual(probe["requested_mode"], mode)
                    self.assertIn("nvpmodel", probe["env_manifest"])
                    if fault == "query_failure":
                        self.assertEqual(probe["status"], "FAIL")
                        self.assertIn("device unavailable", str(probe["failures"]))

    def test_missing_empty_or_early_recorder_fails_both_modes(self):
        for mode in MODES:
            for fault in ("missing", "empty", "early"):
                with self.subTest(mode=mode, fault=fault), tempfile.TemporaryDirectory() as d:
                    with self.assertRaisesRegex((RuntimeError, FileNotFoundError),
                                                "missing tegrastats|E_TEGRASTATS_START|E_TEGRASTATS_EXIT"):
                        self.invoke(Path(d), mode, fault)
                    if fault != "missing":
                        info = json.loads((Path(d) / "tegrastats_exit.json").read_text())
                        self.assertFalse(Path(f"/proc/{info['pid']}").exists())

    def test_idle_collector_error_cannot_leave_recorder_or_claim_success(self):
        for mode in MODES:
            for code, reason in ((1, "error"), (0, "parent_lost")):
                with self.subTest(mode=mode, code=code), tempfile.TemporaryDirectory() as d, \
                        patch.object(pe.tc, "TelemetryCollectorHandle") as collector:
                    path = Path(d) / "samples.csv"
                    path.write_text("t_mono_ns,vdd_in_w\n1,4\n2,4\n")
                    collector.return_value.stop.return_value = SimpleNamespace(
                        samples_path=str(path), exit_code=code, status="COMPLETED", exit_reason=reason)
                    with self.assertRaisesRegex(RuntimeError, "E_TELEMETRY_COLLECTOR_FAILED|E_IDLE_COLLECTOR"):
                        self.invoke(Path(d), mode)
                    info = json.loads((Path(d) / "tegrastats_exit.json").read_text())
                    self.assertFalse(Path(f"/proc/{info['pid']}").exists())
