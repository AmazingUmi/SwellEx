"""Offline P0 regression tests. No SSH, device queries or measurement credentials."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts.remote_workflow.edge_benchmark import jetson_runner as jr, pilot_executors as pe


class HardwarePrecheckTests(unittest.TestCase):
    def test_orin_offline_cpufreq_policies_are_not_online_ceilings(self):
        # R2 15W first attempt. Offline CPUs 4-7 still expose their sysfs files.
        state = {"cpu_online": "0-3", "cpu_freqs": {
            f"cpu{i}": {"scaling_max_freq_khz": 1420800 if i < 4 else 1984000}
            for i in range(8)}}
        self.assertEqual(jr._online_cpu_max_khz(state), 1420800)
        state["cpu_online"] = "0-3,5"
        self.assertEqual(jr._online_cpu_max_khz(state), 1984000)
        state["cpu_online"] = "0-3"
        del state["cpu_freqs"]["cpu1"]
        self.assertIsNone(jr._online_cpu_max_khz(state))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.clock = pe.RealExecutionClock()

    def test_strict_idle_preserves_missing_rpm_and_rejects_dropped_power(self):
        path = self.root / "samples.csv"
        rpm = self.root / "rpm"
        rpm.write_text("4500")
        def read():
            with patch.object(jr, "discover_fan_sensors", return_value={"rpm_path": str(rpm)}):
                return pe._convert_collector_csv_to_schema_rows(
                    path, clock=self.clock, phase_label="idle", sysfs_root=self.root, strict_idle=True)
        header = "t_mono_ns,vdd_in_w,fan_rpm\n"
        path.write_text(header + "10,4,\n20,3,5000\n")
        self.assertEqual([r["fan_rpm"] for r in read()], ["", 5000.0])
        for value in ("", "0", "-1", "NaN"):
            path.write_text(header + f"10,4,\n15,{value},\n20,3,5000\n")
            with self.assertRaisesRegex(RuntimeError, "E_IDLE_POWER"):
                read()

    def test_default_template_and_independent_sm_stop_before_settle(self):
        active = "/etc/nvpmodel/nvpmodel_p3767_0000_super.conf"
        for default, expected in (("/other", "E_TEMPLATE_MISMATCH"), (active, "E_SM_COUNT")):
            raw = self.root / expected
            raw.mkdir()
            nvp = {"etc_nvpmodel_conf_resolved": default, "active_conf_resolved": active,
                   "template_section": {"tpc_pg_mask": 252, "emc_max_freq": -1}}
            probe = {"status": "PASS", "mode": "15W", "cuda_sm_count": 4, "template_path": active,
                     "env_manifest": {"nvpmodel": nvp}}
            with patch.object(jr, "cmd_r2_probe", return_value=(0, probe)), \
                    patch.object(pe, "_read_ina3221_meta", return_value={"found": True}), \
                    patch.object(jr, "_probe_cuda_sm_count_subprocess",
                                 return_value={"available": True, "cuda_sm_count": 8}), \
                    patch.object(self.clock, "sleep", side_effect=AssertionError("must not settle")), \
                    self.assertRaisesRegex(RuntimeError, expected):
                pe.execute_hardware_precheck({}, work_dir=self.root, task_dir=raw, raw_dir=raw,
                                             task={"phase": "P0"}, r2_id="test", plan_id="test",
                                             mode="15W", fixture_mode=False, clock=self.clock)
            self.assertEqual(json.loads((raw / "probe.json").read_text()), probe)

    @unittest.skipUnless(sys.platform == "linux", "requires procfs for child identities")
    def test_recorder_receipt_hash_and_cleanup(self):
        popen = subprocess.Popen
        def launch(cmd, **kwargs):
            self.assertEqual(cmd, ["stdbuf", "-oL", "tegrastats", "--interval", "200"])
            return popen([sys.executable, "-u", "-c",
                          "import time\nwhile True:\n print('RAM 1/2MB CPU [0%]')\n time.sleep(0.01)"], **kwargs)
        with patch.object(pe.subprocess, "Popen", side_effect=launch):
            with pe._p0_tegrastats(self.root, 200, self.clock) as info:
                info["settle_start_ns"] = time.monotonic_ns()
                time.sleep(0.15)
                info["idle_start_ns"] = time.monotonic_ns()
                time.sleep(0.15)
                info["idle_end_ns"] = time.monotonic_ns()
        self.assertEqual(json.loads((self.root / "tegrastats_exit.json").read_text()), info)
        for name, key in (("tegrastats.txt", "raw_sha256"), ("tegrastats_receipt.jsonl", "receipt_sha256")):
            data = (self.root / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), info[key])
            self.assertEqual(len(data.splitlines()), info["valid_lines"])
        self.assertFalse(Path(f"/proc/{info['pid']}").exists())
