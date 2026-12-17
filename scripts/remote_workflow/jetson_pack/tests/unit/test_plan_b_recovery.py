"""Exercise the real local I-01 commit path with isolated files, no network or board process."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from scripts.remote_workflow.jetson_pack.dispatch import cli, plan as ep, recovery
from scripts.remote_workflow.jetson_pack.verification import artifacts


class SegmentTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.record = ep.RunRecord(Path(temp.name).resolve())
        self.keys = [["15W", r, "memory_startup", b, "cpk_Q3_" + d]
                     for r in (1, 2, 3) for d in ("full", "sparse") for b in ("cpu1", "trt_accel")]
        self.identity = dict(mode="15W", r2_id="b1", run_id="demo", plan_id="d"*64, verification_id="verify")
        self.device = cli.SshDevice(r2_id="b1", runner=mock.Mock(side_effect=AssertionError("no network")))
        assignment = dict(branch="plan_b_v01", project_root=str(ep.JETSON_ROOT / "project"),
                          bundle_dir=str(ep.JETSON_ROOT / "bundle"), ordered_keys=self.keys)
        manifest = dict(self.identity, assignment=assignment, budget_s=4200, execution_env="formal",
                        simulated=False, expected_count=12, expected_keys_sha256=ep.keys_digest(self.keys))
        ep.write_once_json(self.record.dir / "run_manifest.json", dict(manifest, manifest_sha256=ep.run_manifest_digest(manifest)))

    def prepare(self, keys, code=0, elapsed=100):
        n = self.record.begin_segment()
        job = f"demo-15W-seg{n:03d}"
        segment = self.record.dir / "segments" / f"seg_{n:03d}"
        raw = segment / "data"
        entries = []
        for k in keys:
            path = raw / "units" / ep.key_name(k) / "attempt_1/raw"
            path.mkdir(parents=True)
            blobs = {}
            for name, text in {
                "rss_trace.csv": "pid,t_mono_ns,vm_rss_bytes\n12,100,800\n",
                "phase_events.jsonl": "".join(json.dumps(dict(phase=x, pid=12, t_wall_utc="utc",
                                                              t_mono_ns=i))+"\n"
                                               for i, x in enumerate(artifacts.REQUIRED_MEMORY_PHASES)),
                "memory_startup_row.json": "{}", "post_exit_recovery.json": "{}",
                "prediction_check.csv": "window_idx\n300\n",
            }.items():
                (path / name).write_text(text)
                blobs[name] = dict(text=text, sha256=ep.sha256_file(path/name))
            result = dict(self.identity, key=k, task=dict(key=k), raw_evidence=blobs, summary=dict(n_rows=1),
                          execution_env="formal", status="PASS")
            entries.append(dict(result=result, result_sha256=ep.canonical_sha256(result), valid=True,
                                status="PASS", attempt=1, key=k))
        seal = ep.canonical_sha256(entries)
        results = dict(self.identity, job_id=job, entries=entries, measurement_exit=code, completed_keys=len(keys),
                       sealed_sha256=seal)
        if code == 75:
            results["stop_reason"] = "requested_between_keys"
        ep.atomic_write_json(raw / "results.json", results)

        def inventory():
            return {f.relative_to(raw).as_posix(): dict(size=f.stat().st_size, sha256=ep.sha256_file(f))
                    for f in raw.rglob("*") if f.is_file()}
        files = inventory()
        ep.atomic_write_json(raw / "manifest.json", dict(files=files, file_count=len(files), sealed_sha256=seal))
        (raw / "worker.log").write_text("exited")
        outputs = {k: ep.sha256_file(raw/k) for k in ("manifest.json", "results.json", "worker.log")}
        state = dict(self.identity, task_id="I-01", host="jetson", job_id=job, exit_code=code,
                     status="FAILED" if code else "SUCCESS", started_at="start", finished_at="finish",
                     completed_keys=len(keys), elapsed_s=elapsed, source_sha256="a"*64, exited=True,
                     lock_released=True, worker_exit=code, outputs=outputs)
        if code == 75:
            state["stop_reason"] = results["stop_reason"]
        ep.atomic_write_json(raw / "job_state.json", state)
        checked = dict(files=inventory(), job_id=job, completed_keys=len(keys), sealed_sha256=seal, verdict="PASS")
        sha = ep.atomic_write_json(segment / "recompute.json", checked)
        row = dict(host="haiqin", task_id="I-01", exit_code=0, measurement_exit=code, job_id=job, run_id="demo",
                   outputs={**outputs, "recompute.json": sha}, status="SUCCESS", completed_keys=len(keys))
        self.device.fetch_results = mock.Mock(return_value=results)
        self.receiver = mock.Mock(return_value=row)
        self.status = dict(state, state="FAILED" if code else "COMPLETED", alive=False, lock_live=False,
                           manifest_present=True, results_present=True)
        return segment

    def finish(self, offset=0):
        with mock.patch.object(cli.ehv.SshHaiqinVerifier, "receive_collection", self.receiver):
            return cli._finish_job(self.device, self.record, self.status, segment=self.record.segments()[-1],
                                   job_id=self.status["job_id"], keys=self.keys[offset:], expected=self.keys,
                                   run_id="demo", mode="15W", is_sim=False)

    def pause(self, elapsed=100):
        segment = self.prepare(self.keys[:4], 75, elapsed)
        self.assertEqual(self.finish(), 1)
        self.assertEqual(self.record.summary()["audit_exit_code"], 1)
        self.assertEqual(cli._prior_seconds(self.record), elapsed)
        return segment

    def test_pause_preserves_original_codes_on_completion(self):
        first = self.pause()
        original = (first/"delivery.json").read_bytes()
        self.prepare(self.keys[4:])
        self.assertEqual(self.finish(4), 0)
        self.assertTrue(self.record.is_sealed())
        self.assertEqual((first/"delivery.json").read_bytes(), original)
        receipt = self.record.dir/"records/demo-15W-seg001/haiqin.json"
        self.assertEqual(json.loads(receipt.read_bytes())["exit_code"], 0)
        self.assertEqual(self.record.read_segment(1)["measurement_exit"]["exit_code"], 75)

    def test_changed_first_log_blocks_final_seal(self):
        first = self.pause()
        self.prepare(self.keys[4:])
        (first/"data/worker.log").write_text("changed")
        with self.assertRaises(ep.ResumeError):
            self.finish(4)
        self.assertFalse(self.record.is_sealed())

    def test_final_segment_over_cap(self):
        self.pause(900)
        self.prepare(self.keys[4:], elapsed=3301)
        self.assertEqual(self.finish(4), 1)
        self.assertFalse(self.record.is_sealed())
        self.assertIn("E_RUN_BUDGET", str(self.record.read_segment(2)["audit_exit"]))

    def test_wrong_prefix_is_not_resumable(self):
        self.prepare(self.keys[1:4], 75)
        self.assertEqual(self.finish(), 1)
        with self.assertRaises(ep.ResumeError):
            cli._prior_seconds(self.record)

    def test_killed_worker_not_resumable(self):
        self.prepare(self.keys[:1], 137)
        self.assertEqual(self.finish(), 1)
        with self.assertRaises(ep.ResumeError):
            cli._prior_seconds(self.record)

    def test_disconnect_and_fetch_use_same_segment(self):
        self.prepare(self.keys)
        self.device.fetch_results.side_effect = cli.DeviceDisconnected("lost")
        self.assertEqual(self.finish(), 1)
        self.device.fetch_results.assert_called_once()
        pending = cli._recorded_job(self.record, "demo", "15W", self.keys)
        self.assertTrue(pending["transfer_pending"])
        self.device.fetch_results.side_effect = None
        self.device.run_status = mock.Mock(return_value=self.status)
        with mock.patch.object(cli.ehv.SshHaiqinVerifier, "receive_collection", self.receiver):
            self.assertEqual(cli._refetch_pending_transfer(record=self.record, device=self.device, pending=pending,
                                                          expected=self.keys, run_id="demo", mode="15W", is_sim=False), 0)
        self.assertEqual(self.record.segments(), [1])
        self.device._runner.assert_not_called()

    def test_no_inference_from_manifest_or_return_code(self):
        self.prepare(self.keys)
        for change in ({"alive": True}, {"lock_live": True}, {"results_present": False}):
            with self.subTest(change=change), mock.patch.dict(self.status, change), self.assertRaises(ep.ResumeError):
                self.finish()
        self.receiver.assert_not_called()
        self.device.fetch_results.assert_not_called()

    def test_budget_is_for_entire_ordered_suffix(self):
        recovery.require_budget(2400, self.keys[4:])
        with self.assertRaises(ep.ResumeError):
            recovery.require_budget(2399.9, self.keys[4:])

    def test_unstarted_requires_idle_and_no_evidence(self):
        status = dict(state="absent", job_id="job", alive=False, lock_live=False)
        self.assertTrue(recovery.unstarted(status, "job"))
        for change in (dict(state="UNKNOWN"), dict(lock_live=True), dict(job_id="other"),
                       dict(results_present=True), dict(measurement_exit=0)):
            self.assertFalse(recovery.unstarted({**status, **change}, "job"))

    def test_status_does_not_offer_fetch_when_original_is_unknown_or_unsealed(self):
        import argparse
        from contextlib import redirect_stdout
        import io

        self.prepare(self.keys)
        plan = dict(kind="formal", branch=ep.PLAN_B, budget={"total_max_s":4200},
                    r2_id="b1", plan_id="d"*64)
        args = argparse.Namespace(run="demo", mode="15W", edge_command="status", simulate_device=None)
        layout = mock.Mock()
        layout.run_dir.return_value = self.record.dir
        manifest = self.record.read_manifest()
        manifest["assignment"].update(origin="task_assignment", command="run", run_id="demo", profile="collection",
                                      mode="15W", r2_id="b1", plan_id=plan["plan_id"], verification_id="verify",
                                      plan_sha256=ep.canonical_sha256(plan), allowed_keys_sha256=ep.keys_digest(self.keys))
        manifest["manifest_sha256"] = ep.run_manifest_digest(manifest)
        ep.atomic_write_json(self.record.dir/"run_manifest.json", manifest)
        self.device.run_status = mock.Mock()
        absent = dict(job_id=self.status["job_id"], state="absent", lock_live=False, alive=False)
        for reply, expected, transfer in (
            (self.status, "OK", True),
            (absent, "NOT_STARTED", False),
            (dict(absent, lock_live=True), "UNKNOWN", False),
            (dict(absent, state="UNKNOWN"), "UNKNOWN", False),
            (dict(self.status, exit_code=None, state="INTERRUPTED"), "INTERRUPTED", False),
            (dict(self.status, results_present=False), "UNSEALED", False),
            (dict(self.status, manifest_present=False), "UNSEALED", False),
            (cli.DeviceDisconnected("offline"), "REMOTE_UNREACHABLE", False),
        ):
            output = io.StringIO()
            self.device.run_status.side_effect = reply if isinstance(reply, Exception) else None
            self.device.run_status.return_value = reply
            with self.subTest(status=expected), mock.patch.object(ep,"order_keys",return_value=self.keys), \
                    mock.patch.object(cli,"POLL_SLEEP"), redirect_stdout(output):
                rc = cli._status_command(plan, args, layout, self.record.dir, lambda *a, **kw: self.device)
                doc = json.loads(output.getvalue())
                self.assertEqual((rc, doc["status"], doc["transfer_pending"]),
                                 (int(expected not in ("OK", "NOT_STARTED")), expected, transfer))
        self.device._runner.assert_not_called()
        self.assertIsNone(self.record.read_segment(1)["measurement_exit"])

    def test_missing_original_and_mismatched_receiver_fail_closed(self):
        segment = self.prepare(self.keys)
        trace = next((segment/"data").rglob("rss_trace.csv"))
        raw = trace.read_bytes()
        trace.unlink()
        self.assertEqual(self.finish(), 1)
        self.assertFalse((segment/"delivery.json").exists())
        trace.write_bytes(raw)
        self.receiver.return_value["measurement_exit"] = 137
        self.assertEqual(self.finish(), 1)
        self.assertFalse((segment/"delivery.json").exists())
