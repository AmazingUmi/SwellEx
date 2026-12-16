"""Offline regression checks for the Topic 11 P0 pulse evidence contract."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from scripts.remote_workflow.jetson_pack.measurement import memory_probe as mp


class PulseEvidenceTests(unittest.TestCase):
    @unittest.skipUnless(Path("/proc/self/stat").is_file(), "requires Linux procfs")
    def test_cpu_binding_and_final_ack_survive_child_exit(self):
        cal = mp.PulseCalibrator(cpu_size_mib=8, hold_ms_grid=(50,), repeats=1)
        spec = replace(cal.cpu_specs()[0], pre_idle_ms=100, post_idle_ms=100)
        with tempfile.TemporaryDirectory() as td:
            result = cal.run_cpu_pulse(spec, work_dir=td, interval_ms=10)
            self.assertEqual(result["returncode"], 0)
            self.assertTrue(result["final_ack"])
            self.assertIsNone(result["sampler_error"])
            self.assertGreater(result["start_ticks"], 0)
            self.assertEqual({r["pid"] for r in result["rows"] + result["events"]}, {result["pid"]})
            self.assertTrue(all(r["pid_ok"] and not r["proc_gone"] for r in result["rows"]))
            self.assertTrue(result["rows"][-1]["final_read"])
            self.assertEqual({r["start_ticks"] for r in result["rows"]}, {result["start_ticks"]})
            stamps = {e["phase"]: e["t_mono_ns"] for e in result["events"]}
            self.assertLessEqual(stamps["pulse_release"], stamps["pulse_release_done"])
            for name in ("baseline", "hold", "post"):
                coverage = result["pulse_result"]["coverage"][name]
                self.assertEqual(sum(coverage.values()), len(result["rows"]))
                self.assertEqual(coverage["invalid"], 0)
                self.assertGreater(coverage["complete"], 0)
            with self.assertRaises(FileExistsError):
                cal.run_cpu_pulse(spec, work_dir=td, interval_ms=10)

    def test_gpu_distinct_idle_and_hold_windows(self):
        cal = mp.PulseCalibrator(hold_ms_grid=(20,), repeats=1)
        spec = replace(cal.gpu_specs()[0], pre_idle_ms=31, post_idle_ms=47)
        # Only test the timing contract here. No simulated data enters pilot results.
        row = cal.run_gpu_pulse(spec, adapter=mp.SimulatedGpuPulseAdapter())
        for begin, end, ms in (
            ("t_pre_idle_ns", "t_alloc_ns", spec.pre_idle_ms),
            ("t_hold_ns", "t_release_ns", spec.hold_ms),
            ("t_release_done_ns", "t_post_idle_end_ns", spec.post_idle_ms),
        ):
            self.assertGreaterEqual(row[end] - row[begin], ms * 1_000_000)
        self.assertLessEqual(row["t_alloc_ns"], row["t_hold_ns"])
        self.assertLessEqual(row["t_release_ns"], row["t_release_done_ns"])
        self.assertGreater(row["reserved_after_del_bytes"], row["reserved_before_bytes"])
        self.assertTrue(row["released_ok"])
        bad = dict(row, allocated_after_del_bytes=row["allocated_during_bytes"])
        self.assertIn(mp.F_RELEASE_NOT_VERIFIED, cal.evaluate_gpu_pulse(bad)["failure_codes"])
        missing = dict(row, reserved_after_del_bytes=None)
        self.assertIn(mp.F_MISSING_OBSERVATION, cal.evaluate_gpu_pulse(missing)["failure_codes"])

    def test_cuda_live_tensor_and_cache_after_release(self):
        adapter = mp.TorchCudaGpuPulseAdapter()
        if not adapter.is_available():
            self.skipTest("requires CUDA")
        cal = mp.PulseCalibrator(gpu_size_mib=8, hold_ms_grid=(20,), repeats=1)
        spec = replace(cal.gpu_specs()[0], pre_idle_ms=50, post_idle_ms=50)
        row = cal.run_gpu_pulse(spec, adapter=adapter)
        self.assertTrue(row["passed"], row)
        self.assertEqual(row["delete_residual_bytes"], 0)
        self.assertEqual(row["release_residual_bytes"], 0)
        self.assertGreaterEqual(row["max_allocated_after_release_bytes"], row["allocated_during_bytes"])
        self.assertGreaterEqual(row["max_reserved_after_release_bytes"], row["reserved_during_bytes"])
        with self.assertRaises(mp.MemoryProbeError):
            adapter.release(-1)


if __name__ == "__main__":
    unittest.main()
