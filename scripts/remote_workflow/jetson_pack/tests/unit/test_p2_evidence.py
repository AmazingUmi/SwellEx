"""P2 retains worker timings before checking the frozen warmup policy."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.benchmark import pilot_executors as pe


class P2EvidenceTests(TestCase):
    def test_trajectory(self):
        warm = dict(record_trajectory=True, windows=2, min_seconds=5)
        for bounds in ([[1, 2], [3, 5000000001]], [[1, 2], [3, 5000000000]],
                       [[1, 4], [3, 5000000001]], [[1, 5000000001]], []):
            with self.subTest(bounds=bounds), TemporaryDirectory() as temp:
                worker = dict(warmup_bounds_ns=bounds, warmup_executed=len(bounds))
                if bounds == [[1, 2], [3, 5000000001]]:
                    pe._save_worker_evidence(Path(temp), worker, warm)
                else:
                    with self.assertRaisesRegex(RuntimeError, "E_P2_WARMUP"):
                        pe._save_worker_evidence(Path(temp), worker, warm)
                self.assertEqual(json.loads((Path(temp) / "worker_evidence.json").read_text()), worker)

    def test_recorder_scope(self):
        policy = dict(interval_ms=97, record_tegrastats=True)
        with patch.object(pe, "_p0_tegrastats") as recorder:
            for phase, live in (("P0", True), ("P1", True), ("P2", False), ("P3", True), ("P2", True)):
                pe._p2_recorder(dict(physical_pilot=live), dict(phase=phase, telemetry_policy=policy), "root", "clock")
            recorder.assert_called_once_with("root", 97, "clock", workload=True)
