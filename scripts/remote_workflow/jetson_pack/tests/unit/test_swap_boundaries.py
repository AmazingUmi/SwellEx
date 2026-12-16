"""Separate per-trace rejection from the advisory pilot-wide net change."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.dispatch import cli as ed
from scripts.remote_workflow.jetson_pack.benchmark import runner as jr


class SwapBoundaries(unittest.TestCase):
    def test_signed_growth_including_gaps_and_recovery(self):
        history = []
        mib = 1024**2

        def point(t, growth):
            return dict(t_mono_ns=t, swap_free_bytes=4*mib-growth)

        with patch.object(ed, "_eprint") as log:
            ed._record_swap_boundaries(history, "first", dict(pre=point(1, 0), post=point(2, mib)))
            log.assert_not_called()
            ed._record_swap_boundaries(history, "second", dict(pre=point(3, mib+1), post=point(4, -10)))
            log.assert_called_once()
        self.assertEqual([r["net_growth_bytes"] for r in history], [0, mib, mib+1, -10])
        self.assertEqual([r["warning"] for r in history], [False, False, True, False])
        for bad in (point(4, 0), point(5, 5*mib), dict(t_mono_ns=5, swap_free_bytes=True)):
            with self.assertRaises(ValueError):
                ed._record_swap_boundaries(history, "invalid", dict(pre=bad, post=point(6, 0)))

    def test_supervisor_preserves_failed_status_and_snapshots(self):
        for status in ("PASS", "FAIL", "TIMEOUT"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as root:
                folder = Path(root) / "pilot" / "trial" / "one"
                folder.mkdir(parents=True)
                req = dict(work_dir=root, pilot_id="trial", task=dict(task_id="one"),
                           mode="15W", physical_pilot=True)
                samples = [dict(t_mono_ns=i, swap_free_bytes=100-i) for i in (1, 2)]
                with patch.object(jr.mp, "system_swap_snapshot", side_effect=samples), patch.object(
                        jr, "_supervise_pilot_child", return_value=(0, dict(status=status))):
                    rc, reply = jr._supervise_pilot(req)
                self.assertEqual((rc, reply["status"]), (0, status))
                self.assertEqual(reply["swap_boundaries"], dict(pre=samples[0], post=samples[1]))
                self.assertEqual(json.loads((folder / "swap_boundaries.json").read_text()),
                                 reply["swap_boundaries"])
