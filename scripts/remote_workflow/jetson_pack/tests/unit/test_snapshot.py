"""File-only regressions for the dispatch, freeze and deployed V1 inventories."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.remote_workflow import remote
from scripts.remote_workflow.jetson_pack.dispatch import plan


class SnapshotParityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "checkout"
        self.root.mkdir()
        self.board = self.root.parent / "copy"
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        self.put(".gitignore", "/doc/papers_reference/selected_papers/\n"
                               "/doc/papers_reference/architecture_papers/*.pdf\n*.scratch\n")
        self.put("scripts/remote_workflow/worker.py")
        self.put("scripts/old.py")
        subprocess.run(["git", "add", "scripts"], cwd=self.root, check=True)
        (self.root / "scripts/old.py").unlink()
        self.put("scripts/remote_workflow/worker.py", "VALUE = 2\n")
        self.put("scripts/remote_workflow/jetson_pack/measurement/new.py")
        self.put("doc/papers_reference/architecture_papers/README.md")
        self.put("doc/papers_reference/architecture_papers/local.pdf")
        self.put("doc/papers_reference/selected_papers/local.pdf")
        self.put("doc/other/keep.pdf")
        self.put("scripts/notes.scratch")

    def put(self, rel, text=""):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def test_frozen_inventory_matches_package_and_unpacked_copy(self):
        package = remote.source_paths(self.root)
        expected = {".gitignore", "scripts/remote_workflow/worker.py",
                    "scripts/remote_workflow/jetson_pack/measurement/new.py",
                    "doc/papers_reference/architecture_papers/README.md", "doc/other/keep.pdf"}
        self.assertEqual({p.as_posix() for p in package}, expected)
        frozen = plan.enumerate_snapshot(self.root)
        self.assertEqual(set(frozen), expected)
        self.assertEqual(frozen["scripts/remote_workflow/worker.py"], plan.sha256_bytes(b"VALUE = 2\n"))
        for rel in package:
            (self.board / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.root / rel, self.board / rel)
        original = plan.layer_digests(plan.code_digest_layers(self.root))
        with patch.object(subprocess, "run", side_effect=AssertionError("no Git on device")):
            self.assertEqual(plan.enumerate_snapshot(self.board), frozen)
            self.assertEqual(plan.layer_digests(plan.code_digest_layers(self.board)), original)
            worker = self.board / "scripts/remote_workflow/worker.py"
            worker.write_text("VALUE = 3\n")
            self.assertNotEqual(plan.layer_digests(plan.code_digest_layers(self.board)), original)
            worker.unlink()
            self.assertNotEqual(plan.layer_digests(plan.code_digest_layers(self.board)), original)
            worker.write_text("VALUE = 2\n")
            self.assertEqual(plan.layer_digests(plan.code_digest_layers(self.board)), original)
            # A real extra file in the deployed tree must not disappear behind .gitignore.
            (self.board / "scripts/extra.scratch").write_text("unexpected")
            self.assertNotEqual(plan.layer_digests(plan.code_digest_layers(self.board)), original)

    def test_no_fallback_when_checkout_inventory_fails(self):
        with patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "git")):
            with self.assertRaises(plan.FreezeError) as ctx:
                plan.enumerate_snapshot(self.root)
        self.assertEqual(ctx.exception.code, "E_SNAPSHOT_INVENTORY")

    def test_inaccessible_deployed_directory_fails_closed(self):
        (self.board / "scripts").mkdir(parents=True)
        with patch("os.scandir", side_effect=PermissionError("unreadable")):
            with self.assertRaises(plan.FreezeError) as ctx:
                plan.enumerate_snapshot(self.board)
        self.assertEqual(ctx.exception.code, "E_SNAPSHOT_INVENTORY")

    def test_symlink_rejected_in_checkout_and_copy(self):
        for root in (self.root, self.board):
            (root / "scripts").mkdir(parents=True, exist_ok=True)
            (root / "scripts/linked").symlink_to(self.root.parent, target_is_directory=True)
            with self.assertRaises(plan.FreezeError) as ctx:
                plan.enumerate_snapshot(root)
            self.assertEqual(ctx.exception.code, "E_SNAPSHOT_SYMLINK")
