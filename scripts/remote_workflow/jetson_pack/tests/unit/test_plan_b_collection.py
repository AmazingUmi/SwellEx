"""F-05 #36. Three isolated trees, the F-03 transport interface and real disk receipts."""
import fcntl
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from scripts.remote_workflow.jetson_pack.dispatch import cli, plan as ep
from scripts.remote_workflow.jetson_pack.verification import artifacts, collection, plan_b_audit


def read(path):
    return json.loads(path.read_bytes())


class CollectionTransport(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.jetson, self.hq = root / "jetson", root / "haiqin"
        (self.hq / "project").mkdir(parents=True)
        self.record = ep.RunRecord(root / "local")
        self.keys = [["15W", r, "memory_startup", b, "cpk_Q3_" + d]
                     for r in (1, 2, 3) for d in ("full", "sparse") for b in ("cpu1", "trt_accel")]
        self.v4 = self.hq / "results/H-01/verify/data/raw/V4_evidence.json"
        plan = self.make_plan()
        self.identity = dict(mode="15W", r2_id=plan["r2_id"], run_id="demo", plan_id=plan["plan_id"], verification_id="verify")
        self.binding = dict(verification_id="verify", execution_env="formal", tasks=[], freeze_manifest={},
                            credential=dict(verification_id="verify", expires_utc="2000-01-01T00:00:00Z"),
                            plan=plan)
        assignment = dict(self.identity, branch=ep.PLAN_B, project_root=str(ep.JETSON_ROOT / "project"),
                          bundle_dir=str(ep.JETSON_ROOT / "bundle"), ordered_keys=self.keys,
                          command="fetch", profile="collection")
        for name in ("plan", "credential", "tasks"):
            assignment[name + "_sha256"] = ep.canonical_sha256(self.binding[name])
        manifest = dict(self.identity, assignment=assignment, budget_s=4200, execution_env="formal",
                        simulated=False, expected_count=12, expected_keys_sha256=ep.keys_digest(self.keys))
        ep.write_once_json(self.record.dir / "run_manifest.json", dict(manifest, manifest_sha256=ep.run_manifest_digest(manifest)))
        self.device = cli.SshDevice(r2_id=plan["r2_id"], runner=self.fetch)
        self.device.assignment = assignment
        ep.atomic_write_json(self.hq / "records/H-01/verify/task.json", dict(
            task_id="H-01", run_id="verify", host="haiqin", status="SUCCESS", exit_code=0,
            outputs={p.relative_to(self.v4.parents[1]).as_posix(): ep.sha256_file(p)
                     for p in self.v4.parent.rglob("*") if p.is_file()}))
        self.pulls = []
        self.interrupt = self.interrupt_local = False
        self.change_local = lambda target: None
        self.change_haiqin = lambda directory: None

    def prepare(self, start=0, stop=4, code=75):
        self.number = self.record.begin_segment()
        self.job = f"demo-15W-seg{self.number:03d}"
        self.segment = self.record.dir / "segments" / f"seg_{self.number:03d}"
        self.source = self.jetson / "results/runs" / self.job
        self.state_file = self.jetson / "records/runs" / self.job / "job_state.json"
        self.remote = self.hq / "results/I-01" / self.job
        self.receipt = self.hq / "records/I-01" / self.job / "task.json"
        self.todo, self.done = self.keys[start:], self.keys[start:stop]
        cli._select_segment(self.device, "demo", "15W", self.number, self.todo)
        spec = dict(self.identity, job_id=self.job, fixture_mode=False, keys=self.todo)
        ep.atomic_write_json(self.source / "job_spec.json", {**spec, **self.binding})
        entries = []
        for i, key in enumerate(self.done):
            unit = self.source / "units" / ep.key_name(key) / "attempt_1"
            raw = unit / "raw"
            fields = self.make_startup(raw, key, i)
            blobs = {p.name: dict(text=p.read_bytes().decode(), sha256=ep.sha256_file(p)) for p in raw.iterdir()}
            result = dict(self.identity, key=key, task=dict(key=key, mode="15W"), attempt=1, raw_evidence=blobs,
                          execution_env="formal", status="PASS")
            result.update(fields)
            entry = dict(result=result, result_sha256=ep.canonical_sha256(result), valid=True,
                         status="PASS", attempt=1, key=key)
            entries.append(entry)
            self.save_unit(entry)
        common = dict(self.identity, job_id=self.job, elapsed_s=90, completed_keys=len(entries), failed_keys=0,
                      measurement_exit=code, measurement_exit_code=code, budget_exceeded=False)
        if code == 75:
            common["stop_reason"] = ep.PAUSE_REASON
        self.results = dict(common, entries=entries, results=entries)
        self.board = dict(common, task_id="I-01", host="jetson", branch=ep.PLAN_B, execution_env="formal",
                          exit_code=code, worker_exit=code, state="FAILED" if code else "COMPLETED",
                          status="FAILED" if code else "SUCCESS", started_at="start", finished_at="finish",
                          request_sha256=ep.canonical_sha256(self.binding), source_sha256="a"*64,
                          exited=True, lock_released=True)
        (self.source / "worker.log").write_text(f"{self.job} returncode={code}\n")
        self.seal()

    def save_unit(self, entry):
        key = entry["key"]
        name = ep.key_name(key)
        base = self.source / "units" / name
        unit = base / "attempt_1"
        sha = ep.atomic_write_json(unit / "result.json", entry)
        raw = unit / "raw"
        files = {p.relative_to(raw).as_posix(): dict(size=p.stat().st_size, sha256=ep.sha256_file(p))
                 for p in raw.rglob("*") if p.is_file()}
        ep.atomic_write_json(base / f"{name}.done.json", dict(
            key=key, valid=True, attempt=1, attempt_dir="attempt_1", result_sha256=entry["result_sha256"],
            result_file_sha256=sha, raw_files=files))

    def seal(self):
        self.results["sealed_sha256"] = ep.canonical_sha256(self.results["entries"])
        ep.atomic_write_json(self.source / "results.json", self.results)
        files = {p.relative_to(self.source).as_posix(): dict(size=p.stat().st_size, sha256=ep.sha256_file(p))
                 for p in self.source.rglob("*") if p.is_file() and p.name not in ("manifest.json", "worker.log")}
        ep.atomic_write_json(self.source / "manifest.json", dict(
            job_id=self.job, run_id="demo", mode="15W", files=files, file_count=len(files),
            sealed_sha256=self.results["sealed_sha256"]))
        self.board["outputs"] = {k: ep.sha256_file(self.source / k) for k in ("manifest.json", "results.json", "worker.log")}
        ep.atomic_write_json(self.state_file, self.board)
        self.status = dict(self.board, alive=False, lock_live=False, manifest_present=True, results_present=True)

    def fetch(self, argv, **kwargs):
        self.assertEqual(argv[0], "ssh")
        request = json.loads(kwargs["input"])
        self.assertEqual((request["job_id"], request["keys"]), (self.job, self.todo))
        self.assertIn("fetch", argv[-1])
        return subprocess.CompletedProcess(argv, 0, json.dumps(self.results), "")

    def transport(self, argv, **kwargs):
        if argv[0] == "ssh":
            self.assertEqual(argv[-2], "haiqin")
            command = shlex.split(argv[-1])
            self.assertEqual(command[-1], ep.sha256_bytes(command[-2].encode()))
            self.assertIn("--frozen", command)
            self.assertIn("--offline", command)
            with mock.patch.object(Path, "cwd", return_value=self.hq / "project"):
                try:
                    row = collection.receive_on_haiqin(json.loads(kwargs["input"]), command[-1])
                except (KeyError, ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                    return subprocess.CompletedProcess(argv, 1, "", str(exc))
            self.change_haiqin(self.remote)
            return subprocess.CompletedProcess(argv, 0, json.dumps(row), "")
        self.assertEqual(argv[0], "rsync")
        self.assertIn("--checksum", argv)
        self.assertIn("--partial", argv)
        dst = Path(argv[-1])
        if "pass_fds" in kwargs:
            self.pulls.append(self.job)
            self.assertEqual(argv[-3:-1], [f"jetson:{ep.JETSON_ROOT}/results/runs/{self.job}/",
                                         f"jetson:{ep.JETSON_ROOT}/records/runs/{self.job}/job_state.json"])
            self.assertEqual(dst, self.remote / ".partial")
            shutil.copyfile(self.state_file, dst / "job_state.json")
            if self.interrupt:
                raise subprocess.CalledProcessError(23, argv)
            shutil.copytree(self.source, dst, dirs_exist_ok=True)
        else:
            self.assertEqual(dst, self.segment / ".partial")
            for item in argv:
                if item.startswith("haiqin:"):
                    path = self.hq / Path(item.split(":", 1)[1]).relative_to(ep.HAIQIN_ROOT)
                    if path.is_dir():
                        shutil.copytree(path, dst / path.name, dirs_exist_ok=True)
                    else:
                        shutil.copyfile(path, dst / path.name)
            self.change_local(dst)
            if self.interrupt_local:
                return subprocess.CompletedProcess(argv, 23, "", "lost")
        return subprocess.CompletedProcess(argv, 0, "", "")

    def finish(self):
        with mock.patch.object(subprocess, "run", self.transport):
            return cli._finish_job(self.device, self.record, self.status, segment=self.number,
                                   job_id=self.job, keys=self.todo, expected=self.keys,
                                   run_id="demo", mode="15W", is_sim=False)

    def refused(self):
        self.assertEqual(self.finish(), 1)
        self.assertFalse((self.segment / "delivery.json").exists())
        self.assertFalse(self.record.is_sealed())
        self.assertEqual(self.record.read_segment(self.number)["measurement_exit"]["exit_code"], self.board["exit_code"])


class CollectionTests(CollectionTransport):
    def make_plan(self):
        # Full startup/V4 bytes are exercised in tests/full/test_plan_b_collection.py.
        ep.atomic_write_json(self.v4, {"source": "offline"})
        audit = mock.patch.object(plan_b_audit, "audit_segment", self.audit)
        audit.start()
        self.addCleanup(audit.stop)
        return dict(branch=ep.PLAN_B, r2_id="b1", plan_id="d"*64)

    def audit(self, data, verification, plan):
        self.assertEqual(verification, self.v4.parents[1])
        self.assertEqual(plan, self.binding["plan"])
        return [ep.key_name(key) for key in self.done]

    def make_startup(self, raw, key, i):
        raw.mkdir(parents=True)
        for name, text in {
            "rss_trace.csv": f"pid,t_mono_ns,vm_rss_bytes\n{i+12},100,800\n",
            "phase_events.jsonl": "".join(json.dumps(dict(phase=x, pid=i+12, t_wall_utc="utc", t_mono_ns=j)) + "\n"
                                           for j, x in enumerate(artifacts.REQUIRED_MEMORY_PHASES)),
            "memory_startup_row.json": "{}", "post_exit_recovery.json": "{}",
            "prediction_check.csv": "window_idx\n300\n",
        }.items():
            (raw / name).write_text(text)
        return dict(summary=dict(n_rows=1))

    def test_pause_receipts_and_final_reconciliation(self):
        self.prepare()
        first = self.segment
        self.assertEqual(self.finish(), 1)
        self.assertEqual(self.record.read_segment(1)["audit_exit"]["exit_code"], 1)
        self.assertEqual(cli._prior_seconds(self.record), 90)
        self.assertEqual(read(self.receipt), read(self.record.dir / "records" / self.job / "haiqin.json"))
        self.assertEqual(read(self.receipt)["measurement_exit"], 75)
        self.assertEqual(read(self.receipt)["exit_code"], 0)
        self.assertEqual(read(first / "data/job_state.json")["stop_reason"], ep.PAUSE_REASON)
        self.assertEqual(read(first / "recompute.json")["completed_keys"], 4)
        snapshot = (first / "delivery.json").read_bytes()
        self.prepare(4, 12, 0)
        self.assertEqual(self.finish(), 0)
        self.assertTrue(self.record.is_sealed())
        self.assertEqual((first / "delivery.json").read_bytes(), snapshot)
        self.assertEqual(self.record.read_segment(1)["measurement_exit"]["exit_code"], 75)
        self.assertEqual(self.pulls, ["demo-15W-seg001", "demo-15W-seg002"])

    def test_failed_measurement_keeps_original(self):
        self.prepare(stop=1, code=137)
        self.assertEqual(self.finish(), 1)
        self.assertEqual(read(self.receipt)["measurement_exit"], 137)
        self.assertEqual(read(self.receipt)["exit_code"], 0)
        self.assertEqual(read(self.segment / "recompute.json")["verdict"], "FAIL")
        self.assertTrue((self.segment / "data/worker.log").is_file())
        with self.assertRaises(ep.ResumeError):
            cli._prior_seconds(self.record)

    def test_interrupted_copies_reuse_original_receipt(self):
        self.prepare()
        self.interrupt = True
        self.refused()
        self.assertTrue((self.remote / ".partial/job_state.json").is_file())
        self.assertEqual(read(self.receipt)["status"], "FAILED")
        self.interrupt = False
        self.interrupt_local = True
        self.refused()
        self.assertEqual(read(next(self.receipt.parent.glob("attempt-*")))["status"], "FAILED")
        original = self.receipt.read_bytes()
        self.interrupt_local = False
        self.assertEqual(self.finish(), 1)
        self.assertEqual(cli._prior_seconds(self.record), 90)
        self.assertEqual(self.receipt.read_bytes(), original)
        self.assertEqual(self.pulls, [self.job, self.job])
        self.assertEqual(self.record.segments(), [1])

    def test_live_receiver_cannot_reenter(self):
        self.prepare()
        self.receipt.parent.mkdir(parents=True)
        import os
        fd = os.open(self.receipt.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.refused()
            self.assertFalse(self.pulls)
            self.assertFalse(self.receipt.exists())
        finally:
            os.close(fd)

    def test_original_trace_absent_even_after_reseal(self):
        self.prepare()
        next(self.source.rglob("rss_trace.csv")).unlink()
        for entry in self.results["entries"]:
            self.save_unit(entry)
        self.seal()
        self.refused()
        self.assertTrue((self.remote / ".partial/results.json").exists())

    def test_changed_haiqin_log(self):
        self.prepare()
        self.change_haiqin = lambda root: (root / "data/worker.log").write_text("swapped")
        self.refused()

    def test_missing_local_files_and_mismatched_task(self):
        self.prepare()
        for name in ("rss_trace.csv", "phase_events.jsonl", "prediction_check.csv", "memory_startup_row.json",
                     "post_exit_recovery.json", "worker.log", "recompute.json", "task.json"):
            with self.subTest(name=name):
                self.change_local = lambda stage: next(stage.rglob(name)).unlink()
                self.refused()
        self.change_local = lambda stage: ep.atomic_write_json(stage / "task.json", dict(read(self.receipt), measurement_exit=0))
        self.refused()
        self.assertEqual(self.pulls, [self.job])

    def test_changed_recomputation(self):
        self.prepare()
        self.change_local = lambda stage: ep.atomic_write_json(
            stage / "recompute.json", dict(read(stage / "recompute.json"), completed_keys=12))
        self.refused()

    def test_changed_v4_cannot_be_replaced_by_v7_pass(self):
        self.prepare()
        self.v4.write_text("{}")
        self.refused()
        self.assertEqual(read(self.segment / "recompute.json")["verdict"], "FAIL")
        self.assertEqual(read(self.record.dir / "records" / self.job / "haiqin.json"), read(self.receipt))

    def test_preexisting_record_is_not_overwritten(self):
        self.prepare()
        path = self.record.dir / "records" / self.job / "haiqin.json"
        ep.atomic_write_json(path, {"prior": "preserve"})
        self.refused()
        self.assertEqual(read(path), {"prior": "preserve"})

    def test_first_segment_change_blocks_seal(self):
        self.prepare()
        first = self.segment
        self.assertEqual(self.finish(), 1)
        self.prepare(4, 12, 0)
        next((first / "data").rglob("rss_trace.csv")).unlink()
        with self.assertRaises(ep.ResumeError):
            self.finish()
        self.assertFalse(self.record.is_sealed())

    def test_missing_required_key_despite_clean_exit(self):
        self.prepare(stop=11, code=0)
        self.refused()
        self.assertFalse(self.pulls)

    def test_resigned_duplicate_valid_key(self):
        self.prepare()
        self.results["entries"].append(self.results["entries"][0])
        self.seal()
        self.refused()
        self.assertIn("completed keys", read(self.receipt)["error"])

    def test_wrong_batch(self):
        self.prepare()
        self.results["r2_id"] = "other"
        self.seal()
        self.refused()
        self.assertIn("job identity", read(self.receipt)["error"])

    def test_resigned_wrong_round(self):
        self.prepare(stop=8)
        entries = self.results["entries"]
        entries[0], entries[4] = entries[4], entries[0]
        self.seal()
        self.refused()
        self.assertIn("not a clean prefix", read(self.segment / "recompute.json")["error"])

    def test_illegal_skip(self):
        self.prepare()
        entry = self.results["entries"][0]
        entry["status"] = entry["result"]["status"] = "LEGAL_SKIP"
        entry["result_sha256"] = ep.canonical_sha256(entry["result"])
        self.save_unit(entry)
        self.seal()
        self.refused()
        self.assertIn(ep.key_name(entry["key"]), read(self.receipt)["error"])

    def test_replaced_credential(self):
        self.prepare()
        spec = read(self.source / "job_spec.json")
        self.binding["credential"]["verification_id"] = "other"
        self.board["request_sha256"] = ep.canonical_sha256(self.binding)
        ep.atomic_write_json(self.source / "job_spec.json", {**spec, **self.binding})
        self.seal()
        self.refused()
        self.assertIn("changed assignment credential", (self.segment / "transfer_attempts.jsonl").read_text())
