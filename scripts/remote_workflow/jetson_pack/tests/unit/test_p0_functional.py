"""Offline P0 regressions only. No measurements or device connections."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import weakref

from scripts.remote_workflow.jetson_pack.benchmark import runner as jr


class PilotEvidenceTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "native monotonic clocks on the deployment hosts")
    def test_p0_native_shared_boundary_samples(self):
        timer = jr.tcore.WindowTimer(17, shared_boundaries=True)
        for i in [0, 1, 2, 57, 698, 699, 0, *range(10)]:
            timer.begin_window(i)
            for stage in "ABC":
                timer.mark(stage)
            timer.end_window()
        result = timer.finalize()
        self.assertTrue(result.shared_boundaries)
        self.assertEqual(result.mono_begin_ns, result.begin_ns)
        self.assertEqual(result.mono_end_ns, result.end_ns)
        for i, gap in enumerate(result.gap_ns()):
            self.assertEqual(result.mono_end_ns[i] - result.mono_begin_ns[i],
                             sum(v[i] for v in result.stage_ns().values()) + gap)
        with self.assertRaises(jr.tcore.TimingError):
            jr.tcore.WindowTimer(1, shared_boundaries=True, clock_ns=lambda: 0)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("scipy"),
                         "requires numerical environment")
    def test_last_contiguous_window_is_checked_and_retained_even_on_failure(self):
        import numpy as np

        indices = [0, 1, 2, 57, 698, 699, 0, *range(10)]
        # Zero pressure gives exact zero cold references even for repeated windows.
        pressure = np.broadcast_to(np.float64(0), (21, 1062000))
        ring = np.zeros((17, 1, 2, 231, 64), dtype=np.float32)
        for distance in (1, 2):
            ring[-1].view(np.uint32).flat[0] = distance
            record = jr._record_pilot_q3_inputs(self.root, pressure, indices, ring)
            self.assertEqual(record["status"], "PASS" if distance == 1 else "FAIL")
            self.assertEqual(record["max_ulp"], distance)
            self.assertEqual([s["ulp"] for s in record["steps"]], [0] * 16 + [distance])
            path = self.root / "q3_inputs.npz"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record["q3_inputs_sha256"])
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(data["window_indices"].tolist(), indices)
                np.testing.assert_array_equal(data["ring"], ring)
                self.assertFalse(data["cold"].any())
        with self.assertRaisesRegex(ValueError, "E_Q3_CAPTURE_COUNT"):
            jr._record_pilot_q3_inputs(self.root, pressure, indices, ring[:-1])

    @unittest.skipUnless(sys.platform == "linux", "requires procfs")
    def test_trt_lifetime_extends_through_last_read(self):
        runtimes = []

        class Runtime:
            def __init__(self, logger):
                runtimes.append(weakref.ref(self))

        class Logger:
            WARNING = 1

            def __init__(self, level):
                pass

        def check_lifetime(*args, **kwargs):
            self.assertIsNotNone(runtimes[0]())
            return True

        trt = types.SimpleNamespace(Logger=Logger, Runtime=Runtime)
        with patch.dict(sys.modules, tensorrt=trt), patch.object(jr.mp.PhaseReporter, "pre_exit", check_lifetime):
            result = jr._worker_memory_startup({"out_dir": str(self.root), "backend": "trt_shell",
                                                "empty_shell": True, "local_sampler": False})
        self.assertTrue(result["precision_info"]["runtime_alive_at_pre_exit"])
        self.assertEqual(result["precision_info"]["process_identity"]["pid"], os.getpid())
        self.assertIsNone(result["device_fields"]["trt_context_requested"])

    @unittest.skipUnless(sys.platform == "linux", "requires procfs")
    def test_cpu_shell_rejects_missing_mask_even_if_cuda_not_available(self):
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False), __version__="test")
        with patch.dict(sys.modules, torch=torch), patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"):
            with self.assertRaisesRegex(RuntimeError, "E_GPU_VISIBLE_IN_CPU_SHELL"):
                jr._worker_memory_startup({"out_dir": str(self.root), "backend": "cpu_shell",
                                           "empty_shell": True, "local_sampler": False})
