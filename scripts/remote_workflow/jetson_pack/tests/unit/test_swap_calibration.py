"""Offline calibration checks. Never open a board connection."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.remote_workflow.jetson_pack.dispatch import cli as ed
from scripts.remote_workflow.jetson_pack.measurement import swap_calibration as sc


class CalibrationTests(unittest.TestCase):
    def test_retired_command_unavailable(self):
        args = ["swap-calibration", "--mode", "15W", "--plan", "plan", "--remote-project-root",
                "/example/project", "--bundle-dir", "/example/bundle"]
        for bad in (args, args[:5]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                ed.parse_edge_args(bad)

    def test_order(self):
        seq = sc.schedule()
        self.assertEqual(len(seq), 40)
        for i in range(10):
            block = seq[4*i:4*i+4]
            self.assertEqual(set(block), {(i+1, k) for k in sc.BACKENDS})
            self.assertEqual(block[0][1], sc.BACKENDS[i%4])

    def test_live_linux_idle_and_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp)
            tag = sc.mp.EvidenceTag(kind="pilot", r2_id="offline", plan_id=sc.PLAN_ID, host="lab")
            sc.idle(raw, tag, 1, duration=0.6)
            self.assertIn("peak_bytes",sc.judge(raw))
            f = raw / "parent_samples.jsonl"
            rows = [json.loads(r) for r in f.read_text().splitlines()]
            for row in rows:
                row["swap_free_bytes"] = 100*sc.MIB
            for n in (1,2,32,33):
                rows[2]["swap_free_bytes"] = (100-n)*sc.MIB
                f.write_text("".join(json.dumps(x)+"\n" for x in rows))
                if n<=32:
                    self.assertEqual(sc.judge(raw)["warning"],n>1)
                else:
                    with self.assertRaisesRegex(RuntimeError,"SWAP_GROWTH"):
                        sc.judge(raw)
