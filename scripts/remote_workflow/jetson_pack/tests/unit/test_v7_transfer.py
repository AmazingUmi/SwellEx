"""V7 uploads can resume, but the independent calculation is single-shot."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import indent
import unittest
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.dispatch import plan, transfer
from scripts.remote_workflow.jetson_pack.verification import haiqin


class V7TransferTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.vdir = Path(temp.name).resolve() / "verify-test"
        self.vdir.mkdir()
        self.log = self.vdir.parent / "verify-test.transfers" / "V7.jsonl"
        self.files = {"raw/V1_evidence.json": {"sha256": "a" * 64, "size": 42}}
        self.ctx = dict(verification_id=self.vdir.name, r2_id="test", vdir=self.vdir,
                        contract={"branch": plan.PLAN_B}, local_manifest=self.files)
        self.calls = []

    def _verify(self, codes, *, fail_compute=False):
        attempts = iter(codes)

        def run(cmd, **kwargs):
            self.calls.append(cmd)
            if cmd[0] == "rsync":
                self.assertIsNone(kwargs.get("timeout"))
                code = next(attempts)
                return subprocess.CompletedProcess(cmd, code, "", "connection lost" if code else "")
            self.assertEqual(cmd[0], "ssh")
            self.assertEqual(kwargs["timeout"], 300)
            if fail_compute:
                raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
            row = dict(task_id="H-01", run_id=self.vdir.name, host="haiqin", exit_code=0,
                       status="SUCCESS", started_at="start", finished_at="end",
                       source_sha256=shlex.split(cmd[-1])[-1],
                       outputs={name: entry["sha256"] for name, entry in self.files.items()})
            output = dict(files=self.files, task_record=row, recomputed={"test": True})
            return subprocess.CompletedProcess(cmd, 0, json.dumps(output), "")

        with patch.object(transfer.time, "sleep"):
            return haiqin.SshHaiqinVerifier(runner=run)(self.ctx)

    def test_upload_retry_preserves_identity_and_single_calculation(self):
        result = self._verify([255, 0])
        self.assertEqual(result["files"], self.files)
        self.assertEqual([cmd[0] for cmd in self.calls], ["rsync", "rsync", "ssh"])
        cmd, retry = self.calls[:2]
        self.assertEqual(cmd, retry)
        for option in ("--checksum", "--partial", "--partial-dir=.rsync-partial", "--timeout=120"):
            self.assertIn(option, cmd)
        receiver = cmd[cmd.index("--rsync-path") + 1]
        self.assertIn("flock", receiver)
        self.assertIn("records/H-01/verify-test/task.json", receiver)
        self.assertEqual(cmd[-1], f"haiqin:{plan.HAIQIN_ROOT}/results/H-01/verify-test/data/")
        rows = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual([row["returncode"] for row in rows], [255, 0])
        self.assertTrue(all(row["elapsed_s"] >= 0 for row in rows))

    def test_failed_upload_never_reaches_compute(self):
        with self.assertRaises(haiqin.HaiqinVerifierError) as caught:
            self._verify([255] * 5)
        self.assertEqual(caught.exception.code, "E_V7_STAGE_FAILED")
        self.assertEqual([cmd[0] for cmd in self.calls], ["rsync"] * 5)

    def test_compute_timeout_is_not_retried(self):
        with self.assertRaises(haiqin.HaiqinVerifierError) as caught:
            self._verify([0], fail_compute=True)
        self.assertEqual(caught.exception.code, "E_V7_VERIFY_FAILED")
        self.assertEqual([cmd[0] for cmd in self.calls], ["rsync", "ssh"])

    def test_partial_or_duplicate_paths_prevent_recompute(self):
        scope = {}
        exec("def verify():\n" + indent(haiqin._REMOTE_VERIFY_SCRIPT, "    "), scope)
        raw = self.vdir / "raw"
        raw.mkdir()
        (raw / "V1_evidence.json").write_text("{}")
        for name in ("duplicate", "partial"):
            rels = list(self.files)
            if name == "duplicate":
                rels *= 2
            else:
                (raw / ".rsync-partial").mkdir()
                (raw / ".rsync-partial/V3.bin").write_bytes(b"short")
            args = ["verify", str(self.vdir), json.dumps(rels), json.dumps(self.ctx["contract"])]
            with self.subTest(name=name), patch.object(sys, "argv", args):
                output, rc = scope["verify"]()
                self.assertEqual(rc, 2)
                self.assertIn("E_V7_RAW_INVENTORY", str(output["errors"]))
                self.assertFalse(output["recomputed"])
