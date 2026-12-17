"""H-01 transfer regressions. All paths and both command endpoints are isolated fixtures."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from scripts.remote_workflow.jetson_pack.dispatch import cli, plan as ep, transfer


class VerificationTransfer(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.vdir = root / "local" / "verify-test"
        self.guard = ep.PathGuard(root, [self.vdir.parent])
        self.board = root / "board"
        (self.board / "project").mkdir(parents=True)
        patch = mock.patch.object(ep, "JETSON_ROOT", self.board)
        patch.start()
        self.addCleanup(patch.stop)
        self.identity = dict(mode="15W", r2_id="batch", plan_id="plan", execution_env="formal",
                             verification_id=self.vdir.name)
        self.device = cli.SshDevice(r2_id="batch", runner=mock.Mock())
        self.device.assignment = dict(self.identity, profile="full", project_root=str(self.board / "project"),
                                      bundle_dir=str(self.board / "bundle"))
        self.source = self.board / "results/verification" / self.vdir.name

    def reply(self, step="V5"):
        meta = f"raw/{step}_evidence.json"
        body = json.dumps(dict(self.identity, step=step, verdict="PASS", file_count=len(transfer._expected(step))))
        files, device = [], []
        folder = transfer.FOLDERS[step]
        for name in [meta, *(f"raw/{folder}/{n}" for n in sorted(transfer._expected(step)))]:
            data = (body if name == meta else f"fixture:{name}").encode()
            path = self.source / (f"steps/{step}/{Path(meta).name}" if name == meta else name)
            ep.atomic_write_bytes(path, data)
            files.append(dict(relpath=name, size_bytes=len(data), sha256=ep.sha256_bytes(data),
                              step=step, raw_artifact=True))
            device.append(dict(files[-1], relpath=path.relative_to(self.board).as_posix()))
        return dict(status="PASS", step=step, execution_env="formal", evidence_transport="rsync-v1",
                    evidence_payloads={meta: body}, evidence_files=files, device_evidence_files=device)

    def receive(self, reply):
        return cli._collect_and_verify_step_evidence(reply["step"], reply, self.vdir, self.guard,
                                                      plan_b=True, ssh_device=self.device)

    def copy(self, cmd, **kwargs):
        self.assertEqual(cmd[0], "rsync")
        self.assertNotIn("timeout", kwargs)
        self.assertIn("--partial", cmd)
        self.assertIn("--checksum", cmd)
        self.assertIn("--timeout=120", cmd)
        src = cmd[-2].removeprefix("jetson:")
        self.assertTrue(src.startswith(str(self.source / "raw") + "/"))
        # No SSH. Exercise the exact remote path checks and real recursive rsync on temp directories.
        remote = cmd[cmd.index("--rsync-path") + 1]
        return subprocess.run(["sh", "-c", remote + ' "$@"', "sh", *cmd[1:cmd.index("-e")],
                               src, cmd[-1]], **kwargs)

    def test_step_once_then_resumable_nested_transfer(self):
        reply = self.reply()
        commands = []

        def invoke(cmd, **kwargs):
            commands.append(cmd)
            if cmd[0] == "ssh":
                self.assertEqual(json.loads(kwargs["input"])["evidence_transport"], "rsync-v1")
                return subprocess.CompletedProcess(cmd, 0, json.dumps(reply), "")
            partial = Path(cmd[-1]) / "cpk_Q3_full__cpu1" / "rss_trace.csv"
            if len(commands) == 2:
                ep.atomic_write_bytes(partial, b"fixture:")
                return subprocess.CompletedProcess(cmd, 12, "", "disconnected")
            self.assertEqual(partial.read_bytes(), b"fixture:")
            return self.copy(cmd, **kwargs)

        self.device._runner.side_effect = invoke
        response = self.device.run_step("V5", dict(self.identity, plan={"branch": ep.PLAN_B}))
        with mock.patch.object(transfer.time, "sleep"):
            refs, errors = self.receive(response)
        self.assertEqual([c[0] for c in commands], ["ssh", "rsync", "rsync"])
        self.assertEqual(commands[1], commands[2])
        self.assertEqual(errors, [])
        self.assertEqual(len(refs), 25)
        for ref in refs:
            self.assertEqual(ep.sha256_file(self.vdir / ref["relpath"]), ref["sha256"])
        log = self.vdir.parent / "verify-test.transfers" / "V5.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual([r["returncode"] for r in rows], [12, 0])
        self.assertFalse(list(self.vdir.rglob("*.partial")))

    def test_wrong_transfer_rejected_before_copy(self):
        for step in transfer.FOLDERS:
            for change in (
                lambda r: r.pop("evidence_transport"),
                lambda r: r["evidence_payloads"].update({"raw/extra.bin": "unexpected"}),
                lambda r: r["device_evidence_files"][-1].update(relpath="results/verification/other/raw/x"),
                lambda r: r["evidence_files"][-1].update(relpath="raw/../occupied"),
                lambda r: r["evidence_files"].append(r["evidence_files"][-1]),
                lambda r: (r["evidence_files"].pop(), r["device_evidence_files"].pop()),
            ):
                with self.subTest(step=step, change=change):
                    reply = self.reply(step)
                    change(reply)
                    with self.assertRaisesRegex(cli.DeviceError, "E_TRANSFER"):
                        self.receive(reply)
        self.device._runner.assert_not_called()

    def test_content_drift_stops_before_publication(self):
        reply = self.reply("V4")
        (self.source / reply["evidence_files"][1]["relpath"]).write_text("drift")
        self.device._runner.side_effect = self.copy
        with self.assertRaisesRegex(cli.DeviceError, "SHA-256 differ"):
            self.receive(reply)
        self.device._runner.assert_called_once()
        self.assertFalse((self.vdir / "raw/fidelity").exists())

    def test_incomplete_transfer_retained_outside_verification(self):
        self.device._runner.return_value = subprocess.CompletedProcess([], 255, "", "ssh: disconnected")
        with mock.patch.object(transfer.time, "sleep"), self.assertRaisesRegex(cli.DeviceError, "rsync exit 255"):
            self.receive(self.reply("V3"))
        self.assertEqual(self.device._runner.call_count, 5)
        self.assertTrue((self.vdir.parent / "verify-test.transfers/v3.partial").is_dir())
        self.assertFalse((self.vdir / "raw/v3").exists())

    def test_does_not_retry_execution_or_a_redirected_destination(self):
        self.device._runner.return_value = subprocess.CompletedProcess([], 255, "", "ssh: disconnected")
        with self.assertRaises(cli.DeviceDisconnected):
            self.device.run_step("V3", dict(self.identity, plan={"branch": ep.PLAN_B}))
        (self.vdir / "raw").mkdir(parents=True)
        (self.vdir / "raw/v3").symlink_to(self.board, target_is_directory=True)
        with self.assertRaisesRegex(cli.DeviceError, "E_TRANSFER"):
            self.receive(self.reply("V3"))
        self.device._runner.assert_called_once()
