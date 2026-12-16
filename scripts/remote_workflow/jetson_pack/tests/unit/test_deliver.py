"""Offline check of the one-command source delivery: the remote script runs locally in temp roots."""
import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.dispatch import deliver


class DeliverTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve()
        self.local, self.root = base / "local", base / "remote"
        (self.root / "project/doc").mkdir(parents=True)
        (self.root / "project/doc/old.md").write_text("old")
        for rel, text in (("scripts/a.py", "A = 1\n"), ("doc/说明.md", "x")):
            (self.local / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.local / rel).write_text(text)
        subprocess.run(["git", "init", "-q"], cwd=self.local, check=True)

    def run_one(self, host="haiqin", **kw):
        def runner(argv, **options):
            self.assertEqual((argv[0], argv[-2]), ("ssh", host))
            return subprocess.run([sys.executable, *shlex.split(argv[-1])[1:]], **options)
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(deliver.ROOTS, {host: self.root}), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            rc = deliver.deliver(host, self.local, runner=runner, **kw)
        return rc, json.loads(out.getvalue() or "{}"), err.getvalue()

    def test_delivers_removes_stale_and_detects_drift(self):
        self.assertEqual(self.run_one(check=True)[0], 1)
        self.assertTrue((self.root / "project/doc/old.md").exists())
        rc, report, _ = self.run_one()
        self.assertEqual((rc, report["removed"], report["files"]), (0, ["doc/old.md"], 2))
        self.assertEqual(self.run_one(check=True)[0], 0)
        (self.root / "project/scripts/a.py").write_text("A = 2\n")
        rc, report, _ = self.run_one(check=True)
        self.assertEqual((rc, report["different"]), (1, ["scripts/a.py"]))

    def test_refuses_while_a_task_is_active(self):
        lock = self.root / ".r2_device.lock"
        lock.write_text("{}")
        rc, _, err = self.run_one("jetson")
        self.assertEqual(rc, 1)
        self.assertIn("E_BUSY", err)
        record = self.root / "records/I-01/j1"
        record.mkdir(parents=True)
        (record / "task.json").write_text("{}")
        fd = os.open(record, os.O_RDONLY)
        self.addCleanup(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX)
        rc, _, err = self.run_one("haiqin")
        self.assertEqual(rc, 1)
        self.assertIn("E_BUSY", err)
        self.assertTrue((self.root / "project/doc/old.md").exists())

    def test_refuses_redirected_project(self):
        (self.root / "project").rename(self.root / "other")
        (self.root / "project").symlink_to(self.root / "other")
        rc, _, err = self.run_one()
        self.assertEqual(rc, 1)
        self.assertIn("E_DEPLOYMENT", err)

    def test_stale_temporary_symlink_cannot_redirect_deployment(self):
        outside = self.root / "keep"
        outside.write_text("original")
        (self.root / "project/doc/._part-说明.md").symlink_to(outside)
        rc, report, _ = self.run_one()
        self.assertEqual(rc, 0)
        self.assertEqual(outside.read_text(), "original")
        expected = deliver.ep.code_digest_layers(self.local)["snapshot"]["digest"]
        self.assertEqual(report["snapshot"], expected)


if __name__ == "__main__":
    unittest.main()
