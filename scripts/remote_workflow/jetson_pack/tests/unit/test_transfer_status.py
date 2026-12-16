"""Offline recovery when the job finished before the local exit record arrived."""
import json
from unittest import mock

from scripts.remote_workflow.jetson_pack.benchmark import runner
from scripts.remote_workflow.jetson_pack.dispatch import cli
from scripts.remote_workflow.jetson_pack.tests.unit import test_dispatch as dispatch


class TransferStatusTests(dispatch.Env):
    def test_missing_seal_blocks_fetch_before_and_after_local_exit_record(self):
        credential = self.issue("15W")
        with mock.patch.object(cli, "_finish_job", return_value=cli.EXIT_FAIL):
            self.assertEqual(self.do_run(credential)[0], cli.EXIT_FAIL)
        run = self.only_run()
        measurement = run / "segments/seg_001/measurement_exit.json"
        job = self.dispatch_log()[0]["job_id"]
        files = {"manifest.json": "a" * 64, "results.json": "b" * 64}
        status = dict(job_id=job, state="FAILED", measurement_exit=1, exit_code=1,
                      completed_keys=0, alive=False, manifest_present=True, outputs=files)

        def command(name):
            return dispatch.run_main(name, "--plan", str(self.plan_path), "--mode", "15W",
                                     "--run", run.parent.name, "--simulate-device", str(self.sim),
                                     project_root=self.root)

        def check_unsealed():
            rc, out, err = command("status")
            doc = json.loads(out)
            self.assertEqual((rc, doc["status"], doc["measurement_exit_code"]), (1, "UNSEALED", 1))
            self.assertFalse(doc["transfer_pending"])
            self.assertEqual(doc["remote_status"], status)
            self.assertIn("E_UNSEALED", err)
            self.assertIn(job, err)

        with mock.patch.object(cli.SimulatedDevice, "run_status", return_value=status), \
                mock.patch.object(cli.SimulatedDevice, "fetch_results") as fetch:
            # A failure with a sealed segment can still be transferred.
            rc, out, _ = command("status")
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(out)["transfer_pending"])
            for change in ({"manifest_present": False}, {"results_present": False},
                           {"outputs": {}}, {"outputs": {"manifest.json": "a" * 64}}):
                with self.subTest(change=change), mock.patch.dict(status, change):
                    check_unsealed()
                    self.assertFalse(measurement.exists())
            status.update(manifest_present=False, outputs={})
            rc, _, err = command("fetch")
            self.assertEqual(rc, 1)
            self.assertIn("E_UNSEALED", err)
            saved = measurement.read_bytes()
            self.assertEqual(json.loads(saved)["exit_code"], 1)
            check_unsealed()
            self.assertEqual(measurement.read_bytes(), saved)
            fetch.assert_not_called()
        self.assertEqual(len(self.dispatch_log()), 1)

    def test_completed_before_local_receipt(self):
        credential = self.issue("15W")
        with mock.patch.object(cli, "_finish_job", return_value=cli.EXIT_FAIL):
            self.assertEqual(self.do_run(credential)[0], cli.EXIT_FAIL)
        run = self.only_run()
        job = self.dispatch_log()[0]["job_id"]

        def command(name):
            rc, out, err = dispatch.run_main(
                name, "--plan", str(self.plan_path), "--mode", "15W", "--run", run.parent.name,
                "--simulate-device", str(self.sim), project_root=self.root)
            self.assertEqual(rc, 0, err)
            return out

        before = json.loads(command("status"))
        self.assertEqual((before["completed_keys"], before["remote_completed_keys"]), (0, 10))
        self.assertEqual(before["measurement_exit_code"], 0)
        self.assertTrue(before["transfer_pending"])
        self.assertEqual(before["latest_job_id"], job)
        self.assertFalse((run / "segments/seg_001/measurement_exit.json").exists())
        command("fetch")
        after = json.loads(command("status"))
        self.assertEqual((after["completed_keys"], after["remote_completed_keys"]), (10, 10))
        self.assertFalse(after["transfer_pending"])
        self.assertTrue(after["sealed"])
        self.assertEqual(after["segments"], 1)
        self.assertEqual([item["job_id"] for item in self.dispatch_log()], [job])

    def test_board_states_without_an_exit_code_are_reported_not_guessed(self):
        """The replies come from the actual board status command, so the simulator cannot drift from it."""
        credential = self.issue("15W")
        with mock.patch.object(cli, "_finish_job", return_value=cli.EXIT_FAIL):
            self.assertEqual(self.do_run(credential)[0], cli.EXIT_FAIL)
        run = self.only_run()
        job = self.dispatch_log()[0]["job_id"]
        board = self.tmp / "board"
        folder = runner._result_dir(board, "runs", job)

        def reply(_device, job_id, **_):
            code, status = runner.cmd_r2_run_status({"work_dir": str(board), "job_id": job_id})
            self.assertEqual(code, 0)
            return status

        def command(name, *extra):
            return dispatch.run_main(name, "--plan", str(self.plan_path), "--mode", "15W", "--run", run.parent.name,
                                     "--simulate-device", str(self.sim), *extra, project_root=self.root)

        def check(expected, rc):
            got, out, err = command("status")
            doc = json.loads(out)
            self.assertEqual((got, doc["status"], doc["measurement_exit_code"], doc["transfer_pending"]),
                             (rc, expected, None, False))
            self.assertEqual(doc["latest_job_id"], job)
            return err

        with mock.patch.object(cli.SimulatedDevice, "run_status", reply), \
                mock.patch.object(cli.SimulatedDevice, "fetch_results") as fetch:
            check("NOT_STARTED", 0)
            folder.mkdir(parents=True)
            spec = folder / "job_spec.json"
            spec.write_text("{}")
            states = {"UNKNOWN": None, "INTERRUPTED": dict(
                state="RUNNING", status="RUNNING", pid=2**22 + 1, start_identity="gone", boot_id="gone",
                exit_code=None, measurement_exit=None, outputs={}, completed_keys=3)}
            for name, record in states.items():
                with self.subTest(name=name):
                    if record:
                        runner._state_file(board, folder).write_text(json.dumps(record))
                    err = check(name, 1)
                    self.assertIn("E_MEASUREMENT_STATE", err)
                    rc, _, err = command("fetch")
                    self.assertEqual(rc, 1)
                    self.assertIn(f"{job} is {name}", err)
                    rc, _, err = self.do_run(credential, extra=("--resume-run", run.parent.name))
                    self.assertEqual(rc, 1)
                    self.assertIn("E_MEASUREMENT_STATE", err)
            fetch.assert_not_called()
        self.assertFalse((run / "segments/seg_001/measurement_exit.json").exists())
        self.assertEqual(len(self.dispatch_log()), 1)

    def test_lock_held_by_another_job_is_not_reported_as_not_started(self):
        credential = self.issue("15W")
        with mock.patch.object(cli, "_finish_job", return_value=cli.EXIT_FAIL):
            self.do_run(credential)
        run = self.only_run()
        for busy in ({"lock_live": True}, {"manifest_present": True}):
            status = dict(job_id=self.dispatch_log()[0]["job_id"], state="absent", **busy)
            with mock.patch.object(cli.SimulatedDevice, "run_status", return_value=status):
                rc, out, _ = dispatch.run_main(
                    "status", "--plan", str(self.plan_path), "--mode", "15W", "--run", run.parent.name,
                    "--simulate-device", str(self.sim), project_root=self.root)
            self.assertEqual((rc, json.loads(out)["status"]), (0, "OK"))

    def test_unknown_reply_passes_the_transport_but_only_for_the_same_job(self):
        device = cli.SshDevice(r2_id="batch", runner=mock.Mock())
        board = self.tmp / "board"
        folder = runner._result_dir(board, "runs", "job")
        folder.mkdir(parents=True)
        (folder / "job_spec.json").write_text("{}")
        _, unknown = runner.cmd_r2_run_status({"work_dir": str(board), "job_id": "job"})
        with mock.patch.object(device, "_exec", return_value=unknown):
            self.assertEqual(device.run_status("job", run_id="run", mode="15W")["state"], "UNKNOWN")
            with self.assertRaises(cli.DeviceError):
                device.run_status("other", run_id="run", mode="15W")

    def test_simulated_abort_has_no_exit_code_like_the_board(self):
        self.set_sim("15W", {"running_forever": True})
        device = cli.SimulatedDevice(self.sim)
        device.dispatch_run({"job_id": "job", "keys": [["15W", 1, "latency", "cpu1", "test"]]})
        device.abort_job("job")
        status = device.run_status("job")
        self.assertEqual((status["state"], status["measurement_exit"]), ("INTERRUPTED", None))
