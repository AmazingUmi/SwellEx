"""Offline boundary controls for the diagnostic swap sweep and failed task retention."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.remote_workflow.jetson_pack.measurement import memory_probe as mp
from scripts.remote_workflow.jetson_pack.benchmark import pilot_executors as pe


MIB = 1024**2
MS = 10**6


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SwapRetentionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name)
        self.task = dict(backend="gpu_static", config_id="cpk_Q3_sparse",
                         window_indices={"count": 1}, task_id="offline_swap")
        self.kw = dict(task=self.task, mode="15W", r2_id="batch", plan_id="plan", work_dir=self.raw,
                       task_dir=self.raw, raw_dir=self.raw, fixture_mode=True, clock=pe.RealExecutionClock())
        self.req = dict(proc_root=str(self.raw), sysfs_root=str(self.raw))
        self.tag = mp.EvidenceTag("pilot", "batch", "plan", "fixture")
        self.samples = [
            dict(pid=47, start_ticks=123, pid_ok=1, proc_gone=0, vm_rss_bytes=128, vm_hwm_bytes=256,
                 swap_free_bytes=64*MIB, mem_available_bytes=10**9, t_mono_ns=t*MS,
                 read_ns=MS, threads=1, final_read=int(t==130), requested_interval_ms=20,
                 boundary_phase="", sampler_error="")
            for t in (10, 30, 50, 70, 90, 110, 130)
        ]
        self.events = [
            dict(pid=47, t_mono_ns=t*MS, phase=phase, detail={})
            for phase, t in zip(pe.ea.REQUIRED_MEMORY_PHASES, (5, 25, 35, 45, 65, 125))
        ]

    def capture(self, growth):
        # The transient minimum returns to baseline before the final sample.
        self.samples[3]["swap_free_bytes"] = 64*MIB - growth
        proc = Mock(pid=47, returncode=0)
        (self.raw / "phase_events.jsonl").write_bytes(pe.ea.render_jsonl_bytes(self.events))
        pe._save_parent_capture(self.raw, tag=self.tag, req=self.req, proc=proc,
                                start_ticks=123, rows=self.samples, sampler_error=None, error=None)
        return pe._analyze_parent_capture(self.raw, self.samples, self.events, interval_ms=20,
                                          child_pid=47, start_ticks=123, fixture_mode=False,
                                          swap_calibration=True)

    def check_retained(self):
        cap = read(self.raw / "parent_capture.json")
        self.assertEqual((cap["child_pid"], cap["start_ticks"], cap["n_rows"]), (47, 123, len(self.samples)))
        for name, sha in cap["sha256s"].items():
            self.assertEqual(sha, digest(self.raw / name))
        raw = (self.raw / "parent_samples.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(r) for r in raw], self.samples)
        self.assertEqual((self.raw / "phase_events.jsonl").read_bytes(), pe.ea.render_jsonl_bytes(self.events))
        return cap

    def test_warning_and_stop_use_strict_exceedance_and_not_net_change(self):
        for growth in (0, MIB-1, MIB, MIB+1, 1835008, 32*MIB-1, 32*MIB, 32*MIB+1):
            with self.subTest(growth=growth):
                if growth > 32*MIB:
                    with self.assertRaisesRegex(RuntimeError, "SWAP_GROWTH"):
                        self.capture(growth)
                else:
                    analysis, policy = self.capture(growth)
                    self.assertTrue(analysis["ok"])
                    self.assertEqual(policy["swap_warning"], growth > MIB)
                self.check_retained()
                report = read(self.raw / "parent_analysis.json")
                self.assertEqual(report["parent_capture_sha256"], digest(self.raw / "parent_capture.json"))
                self.assertEqual(report["swap_growth_bytes"], growth)
                self.assertEqual(report["swap_limit_bytes"], 32*MIB)
                self.assertEqual(report["analysis"]["swap_free_shift_bytes"], 0)
                self.assertEqual(report["analysis"]["ok"], growth <= 32*MIB)

    def test_default_tasks_do_not_honor_wire_override_and_retain_failure(self):
        self.capture(1835008)
        self.req.update(swap_calibration=True, swap_growth_tolerance_bytes=32*MIB)
        self.task["calibration_parameters"] = self.req.copy()
        reply = (47, 0, 123, {}, self.samples, self.events)
        with patch.object(pe, "_run_parent_monitored_child", return_value=reply):
            for fn in (pe.execute_empty_shell, pe.execute_memory_startup):
                with self.assertRaisesRegex(RuntimeError, "SWAP_GROWTH"):
                    fn(self.req, **self.kw)
                self.check_retained()
                info = read(self.raw / "parent_analysis.json")
                self.assertEqual(info["swap_limit_bytes"], MIB)
                self.assertFalse(info["swap_calibration"])
                self.assertFalse(info["analysis"]["ok"])

    def test_only_dedicated_keyword_enables_warning_and_other_failures_still_stop(self):
        self.capture(1835008)
        pred = dict(seq_idx=0, window_idx=0, pred_range_km=1.0, is_finite=1, loader_variant="legacy_checkpoint",
                    config_id="cpk_Q3_sparse", backend="gpu_static")
        reply = (47, 0, 123, dict(status="PASS", prediction_ok=True, predictions=[pred]), self.samples, self.events)
        with patch.object(pe, "_run_parent_monitored_child", return_value=reply):
            result = pe.execute_memory_startup(self.req, swap_calibration=True, **self.kw)
            self.assertEqual(result["status"], "PASS")
            self.assertTrue(result["effective_parameters"]["swap_warning"])
            self.samples[-1]["final_read"] = 0
            with self.assertRaisesRegex(RuntimeError, "NO_FINAL_READ"):
                pe.execute_memory_startup(self.req, swap_calibration=True, **self.kw)
            self.assertIn(mp.F_NO_FINAL, read(self.raw / "parent_analysis.json")["analysis"]["failure_codes"])

    def test_calibration_rejects_formal_other_mode_and_unknown_backend(self):
        for req, overrides in (({"execution_env": "formal"}, {}), ({}, {"mode": "10W"}),
                               ({}, {"task": {"backend": "cpu1"}}),
                               ({}, {"task": {"config_id": "cpk_Q3_full"}})):
            with self.assertRaisesRegex(ValueError, "E_SWAP_CALIBRATION_SCOPE"):
                pe.execute_memory_startup(req, swap_calibration=True, **{**self.kw, **overrides})

    def test_timeout_reaps_child_and_preserves_partial_rows_and_events(self):
        self.events = self.events[:3]
        self.samples = self.samples[:2]
        (self.raw / "47").mkdir()
        (self.raw / "47/stat").touch()
        proc = Mock(pid=47, returncode=None)
        proc.poll.side_effect = lambda: proc.returncode

        def launch(*args, **kwargs):
            mp.LaunchHandshake(self.raw / "handshake").signal_ready(pid=47, start_ticks=123)
            (self.raw / "phase_events.jsonl").write_bytes(pe.ea.render_jsonl_bytes(self.events))
            return proc

        def wait(timeout):
            if not proc.terminate.called:
                raise subprocess.TimeoutExpired("fixture", timeout)
            proc.returncode = -15
            return proc.returncode

        proc.wait.side_effect = wait
        sampler = Mock(start_ticks=123, error=None)
        sampler.rows.return_value = self.samples
        identity = dict(pid=12, start_ticks=456, boot_id="boot")
        with patch.object(pe._jr(), "_current_process_identity", return_value=identity), \
             patch.object(pe.subprocess, "Popen", side_effect=launch), \
             patch.object(mp, "ProcessMemorySampler", return_value=sampler):
            with self.assertRaisesRegex(TimeoutError, "E_CHILD_TIMEOUT"):
                pe._run_parent_monitored_child("_worker-memory-startup", {}, raw_dir=self.raw, interval_ms=20,
                                               proc_root=self.raw, sysfs_root=self.raw, tag=self.tag,
                                               fixture_mode=True, hide_gpu=True)
        sampler.stop.assert_called_once_with(final_read=False)
        cap = self.check_retained()
        self.assertEqual(cap["child_exit_code"], -15)
        self.assertIn("E_CHILD_TIMEOUT", cap["error"])
        self.assertFalse((self.raw / "parent_analysis.json").exists())
