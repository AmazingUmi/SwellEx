"""Local scripts and synthetic files only. Neither SSH nor a measurement is launched."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from scripts.remote_workflow.jetson_pack.dispatch import cli, plan
from scripts.remote_workflow.jetson_pack.verification import artifacts, haiqin, task_record


class TaskRecordTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.hq = self.root / "SwellEx-topic11"
        (self.hq / "project").mkdir(parents=True)
        patch = mock.patch.object(plan, "HAIQIN_ROOT", self.hq)
        patch.start()
        self.addCleanup(patch.stop)
        self.job = "offline-15W-seg001"
        self.run = "offline"
        self.keys = [["15W", 1, "memory", "cpu1", "test"]]
        self.state = dict(task_id="I-01", job_id=self.job, run_id=self.run, host="jetson",
                          mode="15W", r2_id="batch", plan_id="plan", verification_id="verify",
                          status="SUCCESS", exit_code=0, completed_keys=1, elapsed_s=60, started_at="2026-01-01T00:00:00Z",
                          finished_at="2026-01-01T00:01:00Z", source_sha256="f"*64)
        self.entries = [dict(valid=True, key=self.keys[0], result={})]

    def make_job(self, directory):
        directory.mkdir(parents=True)
        self.state["verdict"] = "FAIL" if self.state["exit_code"] else "PASS"
        self.seal = plan.canonical_sha256(self.entries)
        payload = dict(job_id=self.job, run_id=self.run, mode="15W", sealed_sha256=self.seal)
        if self.state.get("stop_reason"):
            payload["stop_reason"] = self.state["stop_reason"]
        (directory / "results.json").write_text(json.dumps(dict(
            **payload, r2_id="batch", plan_id="plan", entries=self.entries,
            completed_keys=self.state["completed_keys"], measurement_exit=self.state["exit_code"])))
        (directory / "trace.csv").write_text("test\n")
        files = {p.name: dict(size=p.stat().st_size, sha256=task_record.digest(p)) for p in directory.iterdir()}
        (directory / "manifest.json").write_text(json.dumps(dict(**payload, files=files, file_count=len(files))))
        self.state["outputs"] = {f: task_record.digest(directory / f) for f in ("manifest.json", "results.json")}
        (directory / "job_state.json").write_text(json.dumps(self.state))

    def verifier(self):
        def local(argv, **kwargs):
            self.assertEqual(argv[0], "ssh")
            self.assertEqual(argv[-2], "haiqin")
            script = shlex.split(argv[-1])
            self.assertEqual(script[:2], ["cd", str(self.hq / "project")])
            self.assertEqual(Path(script[-2]), plan.JETSON_ROOT)
            return subprocess.run(["sh", "-c", argv[-1]], **kwargs)

        return haiqin.SshHaiqinVerifier(runner=local, base_python=sys.executable)

    def test_haiqin_receives_sealed_job_and_rejects_changed_raw_file(self):
        directory = self.hq / "records/I-01" / self.job
        data = self.hq / "results/I-01" / self.job / "data"
        self.make_job(data)
        verifier = self.verifier()
        row = verifier.receive_collection(self.state, self.seal)
        self.assertEqual(row["status"], "SUCCESS")
        self.assertEqual(row, json.loads((directory / "task.json").read_text()))
        (data / "trace.csv").write_text("lost\n")
        with self.assertRaises(haiqin.HaiqinVerifierError):
            verifier.receive_collection(self.state, self.seal)
        failed = json.loads((directory / "task.json").read_text())
        self.assertEqual((failed["status"], failed["exit_code"]), ("FAILED", 1))
        self.assertEqual(json.loads(next(directory.glob("attempt-*")).read_text()), row)

    def test_haiqin_preserves_failed_segment_and_recounts_only_valid_keys(self):
        self.state.update(status="FAILED", exit_code=137)
        self.entries.append(dict(key=["15W", 2, "memory", "cpu1", "test"], valid=False))
        data = self.hq / "results/I-01" / self.job / "data"
        self.make_job(data)
        row = self.verifier().receive_collection(self.state, self.seal)
        self.assertEqual((row["job_id"], row["completed_keys"]), (self.job, 1))
        self.assertEqual((row["status"], row["exit_code"], row["measurement_exit"]), ("SUCCESS", 0, 137))
        self.assertEqual(json.loads((data / "job_state.json").read_text()), self.state)
        for change in (dict(exit_code=0, status="SUCCESS"), dict(completed_keys=2),
                       dict(measurement_exit=0), dict(elapsed_s=-1)):
            state = dict(self.state, **change)
            (data / "job_state.json").write_text(json.dumps(state))
            with self.subTest(change=change), self.assertRaises(ValueError):
                task_record.check_job(data, state)

    def test_haiqin_rejects_another_workspace_and_linked_paths(self):
        with self.assertRaises(TypeError):
            haiqin.SshHaiqinVerifier(workspace="/tmp/other")
        with self.assertRaises(plan.EdgePlanError):
            self.verifier().build_stage_command(self.root, "../other")
        for name in ("project", "results", "records"):
            path = self.hq / name
            if name == "project":
                path.rmdir()
            path.symlink_to(self.root, target_is_directory=True)
            with self.subTest(name=name), self.assertRaises(haiqin.HaiqinVerifierError):
                self.verifier().receive_collection(self.state, "0" * 64)
            path.unlink()
            if name == "project":
                path.mkdir()

    def test_failed_segment_cannot_count_a_key_twice(self):
        self.state.update(status="FAILED", exit_code=1, completed_keys=2)
        self.entries *= 2
        data = self.root / "duplicate"
        self.make_job(data)
        with self.assertRaisesRegex(ValueError, "completed keys"):
            task_record.check_job(data, self.state)

    def test_only_one_receiver_until_rsync_releases_the_job(self):
        records = self.hq / "records/I-01" / self.job
        dest = self.hq / "results/I-01" / self.job
        target = records / "task.json"
        held = []

        def fetch():
            return task_record.recorded(records, "I-01", self.run, "test",
                lambda fd: task_record.receive_job(dest, str(plan.JETSON_ROOT), self.state, fd), pass_lock=True)

        def interrupt(argv, *, check, pass_fds):
            held.append(os.dup(pass_fds[0]))  # simulate rsync retaining the descriptor
            partial = Path(argv[-1]) / "trace.csv"
            partial.write_text("unfinished")
            original = target.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "already running"):
                fetch()
            self.assertEqual(target.read_bytes(), original)
            self.assertEqual(partial.read_text(), "unfinished")
            raise subprocess.CalledProcessError(23, "rsync")

        with mock.patch.object(task_record.subprocess, "run", side_effect=interrupt) as copy:
            try:
                with self.assertRaises(subprocess.CalledProcessError):
                    fetch()
                with self.assertRaisesRegex(RuntimeError, "already running"):
                    fetch()
                copy.assert_called_once()
                self.assertFalse(list(records.glob("attempt-*")))
            finally:
                for fd in held:
                    os.close(fd)

    def test_old_running_record_is_archived_once_the_lock_is_free(self):
        """The lock, not a PID that may have been reused, shows whether the owner has left."""
        records = self.hq / "records/I-01" / self.job
        records.mkdir(parents=True)
        target = records / "task.json"
        self.make_job(self.hq / "results/I-01" / self.job / "data")
        old = dict(task_id="I-01", host="haiqin", run_id=self.run, job_id=self.job, status="RUNNING", pid=os.getpid())
        for change in (dict(run_id="another"), dict(status="LOST")):
            target.write_text(json.dumps({**old, **change}))
            with self.subTest(change=change), self.assertRaises(haiqin.HaiqinVerifierError):
                self.verifier().receive_collection(self.state, self.seal)
            self.assertEqual(json.loads(target.read_text()), {**old, **change})
        target.write_text(json.dumps(old))
        row = self.verifier().receive_collection(self.state, self.seal)
        self.assertEqual(row["status"], "SUCCESS")
        self.assertEqual([json.loads(p.read_text()) for p in records.glob("attempt-*")], [old])

    def test_pause_reason_must_match_both_board_files(self):
        self.state.update(status="FAILED", exit_code=plan.PAUSE_EXIT)
        data = self.root / "pause"
        self.make_job(data)
        self.state["stop_reason"] = plan.PAUSE_REASON
        (data / "job_state.json").write_text(json.dumps(self.state))
        with self.assertRaisesRegex(ValueError, "stop reason"):
            task_record.check_job(data, self.state)

    def test_direct_transfer_failure_cannot_publish_incomplete_data(self):
        self.make_job(self.root / "original")
        dest = self.root / "dest"
        dest.mkdir()
        def interrupt(argv, **kwargs):
            self.assertIn("--partial", argv)
            (Path(argv[-1]) / "trace.csv").write_text("test\n")
            raise subprocess.CalledProcessError(23, "rsync")

        with mock.patch.object(task_record.subprocess, "run", side_effect=interrupt):
            with self.assertRaises(subprocess.CalledProcessError):
                task_record.receive_job(dest, str(plan.JETSON_ROOT), self.state)
        self.assertFalse((dest / "data").exists())

        def copy(argv, **kwargs):
            import shutil
            self.assertEqual(argv[-3], f"jetson:{plan.JETSON_ROOT}/results/runs/{self.job}/")
            self.assertEqual(argv[-2], f"jetson:{plan.JETSON_ROOT}/records/runs/{self.job}/job_state.json")
            self.assertEqual((Path(argv[-1]) / "trace.csv").read_text(), "test\n")
            shutil.copytree(self.root / "original", argv[-1], dirs_exist_ok=True)
        with mock.patch.object(task_record.subprocess, "run", side_effect=copy):
            result, code = task_record.receive_job(dest, str(plan.JETSON_ROOT), self.state)
        self.assertEqual((result["sealed_sha256"], code), (self.seal, 0))
        with self.assertRaises(ValueError):
            task_record.check_job(dest / "data", dict(self.state, run_id="other"))

    def test_two_segments_require_original_failed_job_receipt_before_sealing(self):
        """Run the actual transfer and audit logic on synthetic files with no SSH."""
        project = plan.JETSON_ROOT / "project"
        record = plan.RunRecord(self.root)
        identity = {k: self.state[k] for k in ("run_id", "r2_id", "plan_id", "verification_id")}
        plan.atomic_write_json(self.root / "run_manifest.json", dict(
            **identity, budget_s=120, binding=dict(code=dict(snapshot=self.state["source_sha256"])),
            assignment=dict(project_root=str(project))))
        device = cli.SshDevice(r2_id="batch", remote_project_root=project, runner=mock.Mock())
        expected = [["15W", n, "memory_startup", "cpu1", "test"] for n in (1, 2)]
        events = "\n".join(json.dumps(dict(phase=p, pid=1, t_mono_ns=n, t_wall_utc="TEST_ONLY"))
                           for n, p in enumerate(artifacts.REQUIRED_MEMORY_PHASES))
        raw = {"phase_events.jsonl": events, "rss_trace.csv": "pid,t_mono_ns,vm_rss_bytes\n1,1,200\n"}
        blobs = {k: dict(text=v, sha256=plan.sha256_bytes(v.encode())) for k, v in raw.items()}
        first = self.root / "records" / self.job / "haiqin.json"
        with mock.patch.object(haiqin, "SshHaiqinVerifier", return_value=self.verifier()):
            for i, code in enumerate((plan.PAUSE_EXIT, 0)):
                key = expected[i]
                result = dict(**identity, task=dict(key=key), key=key, execution_env="formal", status="PASS",
                              raw_evidence=blobs, summary=dict(n_rows=1))
                self.entries = [dict(key=key, valid=True, status="PASS", result=result,
                                     result_sha256=plan.canonical_sha256(result))]
                self.job = f"offline-15W-seg{i+1:03d}"
                self.state.update(job_id=self.job, status="FAILED" if code else "SUCCESS", exit_code=code)
                if code:
                    self.state["stop_reason"] = plan.PAUSE_REASON
                else:
                    self.state.pop("stop_reason")
                data = self.hq / "results/I-01" / self.job / "data"
                self.make_job(data)
                device.fetch_results = mock.Mock(return_value=json.loads((data / "results.json").read_text()))
                status = dict(self.state, state="FAILED" if code else "COMPLETED", measurement_exit=code)
                args = dict(job_id=self.job, segment=record.begin_segment(), keys=expected[i:], expected=expected,
                            run_id=self.run, mode="15W", is_sim=False)
                if i == 0:
                    self.assertEqual(cli._finish_job(device, record, status, **args), cli.EXIT_FAIL)
                    self.assertEqual(cli._prior_seconds(record), 60)
                    altered = record.read_segment(1)
                    altered["measurement_exit"]["detail"]["elapsed_s"] = 0
                    with mock.patch.object(record, "read_segment", return_value=altered):
                        with self.assertRaises(plan.ResumeError):
                            cli._prior_seconds(record)
                    saved = first.read_bytes()
                    first.unlink()
                else:
                    with self.assertRaises(plan.ResumeError):
                        cli._finish_job(device, record, status, **args)
                    self.assertFalse(record.is_sealed())
                    self.assertIsNone(record.summary()["scientific_verdict"])
                    first.write_bytes(saved)
                    self.assertEqual(cli._finish_job(device, record, status, **args), 0)
        self.assertTrue(record.is_sealed())
        self.assertEqual(record.read_segment(1)["measurement_exit"]["exit_code"], plan.PAUSE_EXIT)
        self.assertEqual(cli._prior_seconds(record), 120)
        device._runner.assert_not_called()

    def test_handoff_needs_both_hosts_and_a_recorded_source(self):
        self.make_job(self.hq / "results/I-01" / self.job / "data")
        record = plan.RunRecord(self.root)
        (self.root / "run_manifest.json").write_text(json.dumps(
            dict(binding=dict(code=dict(snapshot=self.state["source_sha256"])),
                 verification_id="verify", plan_id="plan", r2_id="batch")))
        device = cli.SshDevice(r2_id="batch",
                               remote_project_root=plan.JETSON_ROOT / "project", runner=mock.Mock())
        device.fetch_results = mock.Mock(return_value=dict(sealed_sha256=self.seal, measurement_exit=0,
                                                           completed_keys=1, entries=self.entries))
        def get(state):
            return cli._receive_segment(device, record, state, self.keys, job_id=self.job, run_id=self.run, mode="15W")
        finished = dict(self.state, state="COMPLETED", measurement_exit=0)
        with mock.patch.object(haiqin.SshHaiqinVerifier, "receive_collection") as receive:
            with self.assertRaises(cli.DeviceError):
                get(dict(finished, source_sha256="unknown"))
            with self.assertRaises(cli.DeviceError):
                get(dict(finished, verification_id="previous"))
            receive.assert_not_called()
            receive.side_effect = haiqin.HaiqinVerifierError("missing")
            with self.assertRaises(cli.DeviceDisconnected):
                get(finished)
            self.assertFalse((self.root / "records").exists())
        with mock.patch.object(haiqin, "SshHaiqinVerifier", return_value=self.verifier()):
            # The snapshot may differ after a docs change. It is recorded, not compared with the freeze.
            (self.root / "run_manifest.json").write_text(json.dumps(
                dict(binding=dict(code=dict(snapshot="0"*64)), verification_id="verify", plan_id="plan", r2_id="batch")))
            get(finished)
            for host in ("jetson", "haiqin"):
                row = json.loads((self.root / "records" / self.job / (host + ".json")).read_text())
                self.assertEqual((row["host"], row["run_id"]), (host, self.run))
                if host == "jetson":
                    self.assertEqual(row["source_sha256"], self.state["source_sha256"])
        device._runner.assert_not_called()
