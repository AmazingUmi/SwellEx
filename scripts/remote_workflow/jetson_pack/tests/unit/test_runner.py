"""Topic 11 R2 Stage 2 tests for runner.py wire protocol, workers, and R1 bug fixes.

Strictly offline: never connects to Jetson, never runs real model training/inference,
never modifies hardware state, and keeps total runtime well under 10 seconds.
"""
from __future__ import annotations

import ast
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence
import unittest
from unittest import mock

PROJECT = Path(__file__).resolve().parents[5]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.remote_workflow.jetson_pack.verification import artifacts as ea
from scripts.remote_workflow.jetson_pack.dispatch import cli as ed
from scripts.remote_workflow.jetson_pack.dispatch import plan as ep
from scripts.remote_workflow.jetson_pack.benchmark import WINDOW_COUNT, deploy_loader as dl, runner as jr, pilot_executors as pe
from scripts.remote_workflow.jetson_pack.measurement import memory_probe as mp, telemetry_collector as tc
from scripts.remote_workflow.jetson_pack.verification import precision_audit as pa
from scripts.remote_workflow.jetson_pack.tests.unit.test_plan import (
    DEPS,
    R2_ID,
    _sample_task,
    make_plan,
    make_project,
    prep_validations,
    write,
)


def _runner_env(work_dir: Path, *, fixture_mode: bool = True) -> dict[str, str]:
    env = os.environ.copy()
    cur_pp = env.get("PYTHONPATH", "")
    repo = str(PROJECT)
    if repo not in cur_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{repo}{os.pathsep}{cur_pp}" if cur_pp else repo
    env["TOPIC11_R2_WORK_DIR"] = str(work_dir)
    if fixture_mode:
        env["TOPIC11_R2_FIXTURE_MODE"] = "1"
    return env


def _invoke_runner_subprocess(
    subcmd: str,
    payload: Mapping[str, Any],
    *,
    work_dir: Path,
    fixture_mode: bool = True,
    timeout_s: float = 30.0,
) -> tuple[int, dict[str, Any], str]:
    """Execute the ACTUAL runner CLI subprocess with stdin '--req-json -'."""
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.remote_workflow.jetson_pack.benchmark.runner",
            subcmd,
            "--req-json",
            "-",
        ],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=_runner_env(work_dir, fixture_mode=fixture_mode),
        timeout=timeout_s,
        check=False,
    )
    stdout = proc.stdout.strip()
    parsed = json.loads(stdout) if stdout else {}
    return int(proc.returncode), parsed, proc.stderr


def _invoke_runner_main(subcmd: str, req_path: Path) -> tuple[int, dict[str, Any]]:
    buf = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        rc = jr.main([subcmd, "--req-json", str(req_path)])
    return int(rc), json.loads(buf.getvalue())


class LocalSubprocessRunnerDevice:
    """Real dispatch.cli <-> runner wire adapter over local subprocess stdin/stdout.

    Implements the exact same command protocol as ``dispatch.cli.SshDevice`` (``--req-json -``
    stdin JSON -> single stdout JSON object), pointed at an isolated temporary ``work_dir``.
    ``fixture_mode`` defaults to ``False`` (never silently forced True or silently rewriting
    ``execution_env="formal"`` to ``"simulation"``).
    """

    name = "local-subprocess-runner"

    def __init__(
        self,
        work_dir: Path,
        *,
        r2_id: str,
        mock_probe: Mapping[str, Any] | None = None,
        fixture_mode: bool = False,
        virtual_clock: bool = False,
    ) -> None:
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.r2_id = r2_id
        self.fixture_mode = bool(fixture_mode)
        self.virtual_clock = bool(virtual_clock)
        self.is_simulated = bool(fixture_mode)
        self.calls: list[tuple[str, str]] = []
        if mock_probe is not None:
            (self.work_dir / "mock_probe.json").write_text(json.dumps(dict(mock_probe)), encoding="utf-8")

    def _exec(self, action: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        subcmd = ed.RUNNER_SUBCOMMANDS[action]
        self.calls.append((action, subcmd))
        req: dict[str, Any] = {
            "r2_id": self.r2_id,
            "work_dir": str(self.work_dir),
            **dict(payload),
        }
        if "fixture_mode" not in req:
            req["fixture_mode"] = self.fixture_mode
        if self.virtual_clock and "virtual_clock" not in req:
            req["virtual_clock"] = True
        rc, data, stderr = _invoke_runner_subprocess(
            subcmd,
            req,
            work_dir=self.work_dir,
            fixture_mode=bool(req.get("fixture_mode", False)),
        )
        if rc != 0:
            raise ed.DeviceError(f"{subcmd} exited {rc}: {stderr.strip()[:200]}")
        return data

    def probe(self, *, mode: str | None = None, plan_id: str | None = None, **extra: Any) -> dict[str, Any]:
        req: dict[str, Any] = dict(extra)
        if mode is not None:
            req["mode"] = mode
        if plan_id is not None:
            req["plan_id"] = plan_id
        return self._exec("probe", req)

    def run_step(self, step: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._exec("step", {"step": step, **dict(payload)})

    def pilot_collect(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._exec("pilot", dict(payload))

    def dispatch_run(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        return self._exec("dispatch", dict(spec))

    def run_status(self, job_id: str, *, run_id: str | None = None, mode: str | None = None) -> dict[str, Any]:
        req: dict[str, Any] = {"job_id": job_id}
        if run_id is not None:
            req["run_id"] = run_id
        if mode is not None:
            req["mode"] = mode
        return self._exec("status", req)

    def fetch_results(
        self,
        job_id: str,
        *,
        run_id: str | None = None,
        mode: str | None = None,
        keys: Sequence[Any] | None = None,
        scope: str = "results",
    ) -> dict[str, Any]:
        req: dict[str, Any] = {"job_id": job_id, "scope": scope}
        if run_id is not None:
            req["run_id"] = run_id
        if mode is not None:
            req["mode"] = mode
        if keys is not None:
            req["keys"] = [list(k) if isinstance(k, (list, tuple)) else k for k in keys]
        return self._exec("fetch", req)

    def fetch_manifest(
        self,
        scope: str = "manifest",
        *,
        job_id: str | None = None,
        run_id: str | None = None,
        mode: str | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {"scope": "manifest", "manifest_scope": scope}
        if job_id is not None:
            req["job_id"] = job_id
        if run_id is not None:
            req["run_id"] = run_id
        if mode is not None:
            req["mode"] = mode
        return self._exec("fetch", req)

    def abort_job(self, job_id: str, holder: Mapping[str, Any] | None = None) -> dict[str, Any]:
        req: dict[str, Any] = {"job_id": str(job_id)}
        if isinstance(holder, Mapping):
            for field in ("pid", "pgid", "start_ticks", "start_identity", "boot_id"):
                if holder.get(field) is not None:
                    req[field] = holder[field]
        return self._exec("abort", req)

    def close(self) -> None:
        return None


def _write_hist_csv(path: Path, preds_km: Sequence[float], true_km: Sequence[float]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["source_segment_idx", "window_center_s", "pred_range_km", "true_range_km"])
        for i, (p, t) in enumerate(zip(preds_km, true_km)):
            w.writerow([i, f"{5.0 + i:.1f}", f"{p:.9f}", f"{t:.9f}"])
    return path


class R2SubcommandCliAndProtocolTests(unittest.TestCase):
    """Direct tests of all 6 R2 subcommands via both runner.main() and subprocess stdin."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(os.path.realpath(self._tmp.name))
        self.work = self.tmp / "device_work"
        self.work.mkdir(parents=True)

    def test_resumable_verification_seals_bytes_without_inline_copy(self):
        from scripts.remote_workflow.jetson_pack.benchmark import plan_b_verification as pbv

        def stub_worker(req, folder, deadline, evidence, files, outcomes):
            file = folder / "example.csv"
            file.write_bytes(b"index,value\n0,1\n")
            files["raw/fidelity/example.csv"] = file

        req = dict(step="V4", execution_env="formal", verification_id="sealed",
                   work_dir=str(self.work), plan=dict(branch=ep.PLAN_B), evidence_transport="rsync-v1")
        with mock.patch.object(pbv, "prepare_step", return_value={}), \
                mock.patch.object(pbv, "verify_v4", side_effect=stub_worker) as worker:
            rc, reply = jr.cmd_r2_verification_step(req)
            self.assertEqual((rc, reply["status"], reply["evidence_transport"]), (0, "PASS", "rsync-v1"))
            self.assertEqual(set(reply["evidence_payloads"]), {"raw/V4_evidence.json"})
            root = self.work / "verification/sealed"
            rel = "raw/fidelity/example.csv"
            self.assertEqual((root / rel).read_bytes(), b"index,value\n0,1\n")
            state = json.loads((root / "steps/V4/job_state.json").read_bytes())
            self.assertEqual(state["outputs"][rel], ep.sha256_file(root / rel))
            self.assertEqual(reply["evidence_files"][1]["sha256"], state["outputs"][rel])
            self.assertEqual(jr.cmd_r2_verification_step(req)[1]["failures"], ["E_VERIFICATION_REPLAY_OR_FIXTURE"])
            for change in (dict(step="V1"), dict(plan={}), dict(evidence_transport="unknown")):
                rc, bad = jr.cmd_r2_verification_step({**req, **change})
                self.assertEqual((rc, bad["failures"]), (2, ["E_EVIDENCE_TRANSPORT"]))
            worker.assert_called_once()

    def test_fixed_project_uses_one_state_and_rejects_mismatched_paths(self):
        base = self.tmp / "SwellEx-topic11"
        project = base / "project"
        with mock.patch.object(ep, "JETSON_ROOT", base), mock.patch.object(Path, "cwd", return_value=project):
            for batch in ("r2", "r3"):
                self.assertEqual(jr._resolve_r2_work_dir({"r2_id": batch}), base)
            for kw in (dict(work_dir="/other"), dict(bundle_dir="/other"), dict(project_root="/other"),
                       dict(work_dir=str(base / "state")), dict(plan_id=ep.P3_CONFIRMATION_ID), dict(plan_path="../bad"),
                       dict(engine_path="/old/engine"), dict(task=dict(slim_payload_path="/old/slim")),
                       dict(fixture_mode=True), dict(job_id="../other/escaped"), dict(verification_id="..")):
                with self.assertRaisesRegex(ValueError, "E_DEPLOYMENT"):
                    jr._resolve_r2_work_dir(kw)
            base.mkdir()
            (base / "tmp").symlink_to(self.work, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "E_DEPLOYMENT"):
                jr._resolve_r2_work_dir({})
        with mock.patch.object(ep, "JETSON_ROOT", base), self.assertRaisesRegex(ValueError, "E_DEPLOYMENT"):
            jr._resolve_r2_work_dir({"work_dir": str(base)})
        with mock.patch.object(jr, "_on_jetson", return_value=True), self.assertRaisesRegex(ValueError, "E_DEPLOYMENT"):
            jr._resolve_r2_work_dir({"work_dir": str(self.work), "fixture_mode": True})

    def test_retired_commands_are_gone_and_board_rejects_redirected_bundle(self):
        project = self.tmp / "project"
        source = project / "scripts/remote_workflow/jetson_pack/benchmark/runner.py"
        with mock.patch.object(ep, "JETSON_ROOT", self.tmp), mock.patch.object(Path, "cwd", return_value=project), \
                mock.patch.object(jr, "__file__", str(source)), mock.patch.object(jr, "_on_jetson", return_value=True):
            for cmd in ("env-check", "check-mode", "plan", "trial", "fidelity", "benchmark", "status", "seal",
                        "_worker-static-resource", "_worker-trt-build", "_worker-latency", "_worker-power"):
                with self.subTest(cmd), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    jr.main([cmd])
            with self.assertRaisesRegex(ValueError, "E_DEPLOYMENT: worker files"):
                jr.main(["_worker-fidelity", "--req-json", str(self.tmp / "req.json"),
                         "--out-json", str(self.tmp / "old.json")])
            bundle = self.tmp / "bundle"
            bundle.mkdir()
            (bundle / "supplementary").symlink_to(self.work, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "E_DEPLOYMENT"):
                jr._require_valid_bundle_dir({"bundle_dir": str(bundle)})

    def test_fixed_records_are_separate_from_pilot_verification_and_run_results(self):
        results, records = self.tmp / "results", self.tmp / "records"
        pilot = Path("pilot/demo/item")
        verification = Path("verification/demo/steps")
        run = Path("runs/first")
        def collect(*args, **kwargs):
            ep.atomic_write_json(kwargs["task_dir"] / "pilot_task.done.json", {})
            return dict(status="PASS", pub=dict(files={}))
        with mock.patch.object(ep, "JETSON_ROOT", self.tmp), mock.patch.object(
                Path, "cwd", return_value=self.tmp / "project"), mock.patch.object(
                ep, "enumerate_snapshot", return_value={}), mock.patch.object(pe, "execute_pilot_task", side_effect=collect):
            jr.cmd_r2_pilot_collect(dict(pilot_id="demo", task=dict(task_id="item")))
            drills = {name: {"rejected": True} for name in jr.R2_FAILURE_DRILLS}
            with mock.patch.object(jr, "_run_v6_drills", return_value=drills):
                jr.cmd_r2_verification_step(dict(verification_id="demo", step="V6"))
            _, reply = jr.cmd_r2_verification_step(dict(verification_id="demo", step="V7"))
            self.assertEqual(set(reply["manifests"]["jetson"]), {"raw/V6_evidence.json"})
            with mock.patch.object(jr, "_require_valid_bundle_dir", side_effect=FileNotFoundError("synthetic")):
                self.assertEqual(jr._worker_r2_run(dict(job_id="first"))["state"], "FAILED")
        self.assertFalse(list(results.rglob("job_state.json")))
        for relative, task, name in [(pilot, "G-01", "pilot_task.done.json"),
                                    (verification / "V6", "H-01", "V6_evidence.json"),
                                    (verification / "V7", "H-01", "V7_evidence.json"),
                                    (run, "I-01", "results.json")]:
            state = json.loads((records / relative / "job_state.json").read_text())
            self.assertEqual(state["task_id"], task)
            self.assertEqual(state["outputs"][name], jr.sha256_file(results / relative / name))

    def test_fixed_v6_failure_cleans_only_its_own_temporary_directory(self):
        parent = self.tmp / "tmp"
        parent.mkdir()
        keep = parent / "other"
        keep.touch()
        def fail(folder, mode):
            self.assertEqual(folder.parent, parent)
            (folder / "partial").touch()
            raise RuntimeError("synthetic interruption")
        with mock.patch.object(ep, "JETSON_ROOT", self.tmp), mock.patch.object(jr, "_run_v6_drills", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                jr._run_v6_isolated_drills(self.work, mode="15W", work_dir=self.tmp)
        self.assertEqual(list(parent.iterdir()), [keep])

    def test_fixed_project_refuses_duplicate_verification_under_another_run(self):
        req = dict(run_id="first", job_id="first-seg001", r2_id=R2_ID, mode="15W",
                   plan_id="plan", verification_id="verification-1")
        state = self.tmp / "records"
        path = state / "runs" / req["job_id"] / "job_state.json"
        path.parent.mkdir(parents=True)
        ep.atomic_write_json(path, dict(req, state="COMPLETED"))
        with mock.patch.object(ep, "JETSON_ROOT", self.tmp), mock.patch.object(
                Path, "cwd", return_value=self.tmp / "project"), mock.patch.object(jr, "subprocess") as transport:
            self.assertTrue(jr.cmd_r2_run_dispatch(req)[1]["already_running"])
            for changes in (dict(job_id="second-seg001", run_id="second"),
                            dict(job_id="first-seg002", verification_id="verification-2")):
                rc, reply = jr.cmd_r2_run_dispatch({**req, **changes})
                self.assertEqual((rc, reply["error_code"]), (3, "E_RUN_BINDING"))
            with ep.ExclusiveLock(self.tmp / ".r2_device.lock", run_id="other", session="other"):
                _, reply = jr.cmd_r2_run_dispatch(dict(req, job_id="first-seg002"))
                self.assertEqual(reply["state"], "LOCK_HELD")
            transport.Popen.assert_not_called()

    def _assert_timed_out_step_is_closed(self, step, reply):
        self.assertEqual(reply["status"], "FAIL")
        self.assertTrue(any(f.startswith("E_STEP_TIMEOUT") for f in reply["failures"]), reply["failures"])
        record = json.loads((self.work / f"verification/limit/steps/{step}/job_state.json").read_text())
        self.assertEqual(record["verdict"], "FAIL")
        self.assertIsNotNone(record["finished_at"])
        self.assertEqual(record["pid"], os.getpid())
        self.assertTrue(set(jr._current_process_identity()) <= set(record))
        self.assertNotIn("state", record)
        self.assertFalse(jr.inspect_lock_state(jr._device_lock_path(self.work))["exists"])

    def test_v1_ignores_snapshot_only_changes_but_not_unclassified_code(self):
        code = {k: "a" * 64 for k in (*ep.CODE_IDENTITY, "snapshot")}
        for changed, status in (("snapshot", "PASS"), ("unclassified", "FAIL")):
            with self.subTest(changed):
                _, reply = jr.cmd_r2_verification_step(dict(
                    work_dir=str(self.work), verification_id="v1-" + changed, step="V1", fixture_mode=True,
                    expected=dict(code=code),
                    mock_probe=dict(observed_digests=dict(code={**code, changed: "b" * 64}))))
                self.assertEqual(reply["status"], status, reply["failures"])
                self.assertEqual("E_V1_DRIFT:code" in reply["failures"], status == "FAIL")

    def test_v5_children_share_the_step_limit_and_the_record_is_closed(self):
        req = dict(work_dir=str(self.work), verification_id="limit", step="V5", fixture_mode=True)
        real_run = subprocess.run
        hang = lambda cmd, **kw: real_run(["sleep", "60"] if "--out-json" in cmd else cmd, **kw)
        with mock.patch.object(ep, "VERIFICATION_STEP_MAX_S", 1), mock.patch.object(
                ep, "enumerate_snapshot", return_value={}), mock.patch.object(jr.subprocess, "run", side_effect=hang):
            rc, reply = jr.cmd_r2_verification_step(req)
        self.assertEqual(rc, 0)
        self.assertIn("timed out", next(f for f in reply["failures"] if f.startswith("E_V5_LATENCY")))
        for name in ("E_V5_POWER", "E_V5_PULSE"):  # no new child once the time is used up
            self.assertIn("E_STEP_TIMEOUT", next(f for f in reply["failures"] if f.startswith(name)))
        self._assert_timed_out_step_is_closed("V5", reply)

    def test_v4_dependencies_share_one_step_limit(self):
        deps = [dict(dep_id=cid, required=True, allowed_methods=["execute_r2"],
                     binding=dict(method="execute_r2", config_id=cid, backend="cpu1", threads=1))
                for cid in ("asset_a", "asset_b", "asset_c")]
        clock, limits = [100.], []

        def child(*_, timeout_s, **__):
            limits.append(timeout_s)
            clock[0] += min(timeout_s, 2000)
            raise subprocess.TimeoutExpired("child", timeout_s)

        row = dict(prediction_relpath="ref.csv", discrete=False)
        with mock.patch.object(jr, "_require_valid_bundle_dir", return_value=self.tmp), \
                mock.patch.object(jr, "_resolve_config_row", return_value=row), \
                mock.patch.object(jr, "_run_isolated_worker", side_effect=child), \
                mock.patch.object(jr.time, "monotonic", side_effect=lambda: clock[0]):
            rc, reply = jr.cmd_r2_verification_step(dict(work_dir=str(self.work), verification_id="limit",
                                                         step="V4", dependencies=deps))
        self.assertEqual(rc, 0)
        self.assertEqual(limits, [ep.VERIFICATION_STEP_MAX_S, ep.VERIFICATION_STEP_MAX_S - 2000])
        self._assert_timed_out_step_is_closed("V4", reply)

    def test_unknown_worker_is_not_a_known_exit_or_permission_to_rerun(self):
        req = dict(work_dir=str(self.work), job_id="interrupted")
        path = self.work / "runs" / req["job_id"] / "job_state.json"
        path.parent.mkdir(parents=True)
        ep.atomic_write_json(path, dict(state="RUNNING", status="RUNNING", pid=123, exit_code=None))
        original = path.read_bytes()
        with mock.patch.object(ep, "assess_lock_holder", return_value="dead"):
            rc, reply = jr.cmd_r2_run_status(req)
            self.assertEqual((rc, reply["status"]), (0, "INTERRUPTED"))
            self.assertIsNone(reply["exit_code"])
            self.assertIsNone(reply["measurement_exit"])
            self.assertEqual(path.read_bytes(), original)
            with mock.patch.object(jr, "subprocess") as transport:
                rc, reply = jr.cmd_r2_run_dispatch(req)
                self.assertNotEqual(rc, 0)
                self.assertFalse(reply["accepted"])
                transport.Popen.assert_not_called()

    def test_status_checks_current_files_without_changing_original_record(self):
        req = dict(work_dir=str(self.work), job_id="finished")
        job = self.work / "runs/finished"
        state = job / "job_state.json"
        outputs = {name: ep.atomic_write_json(job / name, {}) for name in ("manifest.json", "results.json")}
        ep.atomic_write_json(state, dict(state="COMPLETED", measurement_exit=0, outputs=outputs))
        original = state.read_bytes()
        self.assertTrue(jr.cmd_r2_run_status(req)[1]["results_present"])
        (job / "results.json").unlink()
        _, status = jr.cmd_r2_run_status(req)
        self.assertTrue(status["manifest_present"])
        self.assertFalse(status["results_present"])
        self.assertEqual(state.read_bytes(), original)

    def test_fixed_budget_survives_restart_and_unknown_previous_elapsed(self):
        keys = [["15W", n, "memory_startup", "cpu1", "cpk_full"] for n in (1, 2, 3)]
        req = dict(run_id="first", job_id="first-seg002", r2_id=R2_ID, mode="15W",
                   plan_id="plan", verification_id="verify", plan={"budget": {"total_max_s": 20}}, keys=keys[1:])
        path = self.tmp / "records/runs/first-seg001/job_state.json"
        path.parent.mkdir(parents=True)
        original = self.tmp / "results/runs/first-seg001"
        outputs = {f: ep.atomic_write_json(original / f, {"job_id":"first-seg001"})
                   for f in ("results.json", "manifest.json")}
        previous = dict(req, job_id="first-seg001", state="FAILED", outputs=outputs, exit_code=ep.PAUSE_EXIT,
                        stop_reason=ep.PAUSE_REASON, completed_keys=1, failed_keys=0)
        with mock.patch.object(ep, "JETSON_ROOT", self.tmp), mock.patch.object(
                Path, "cwd", return_value=self.tmp / "project"), mock.patch.object(
                ep, "order_keys", return_value=keys), mock.patch.object(jr, "subprocess") as transport:
            spawn = transport.Popen
            for used, request in ((15, 20), (20, 1), (None, 1), (-1, 1), (0, None), (0, True)):
                ep.atomic_write_json(path, dict(previous, elapsed_s=used))
                rc, reply = jr.cmd_r2_run_dispatch(dict(req, remaining_budget_s=request))
                self.assertEqual((rc, reply["error_code"]), (3, "E_RUN_BUDGET"))
            for changes in (dict(exit_code=137), dict(stop_reason=None), dict(failed_keys=1), dict(completed_keys=0)):
                ep.atomic_write_json(path, dict(previous, elapsed_s=15, **changes))
                self.assertEqual(jr.cmd_r2_run_dispatch(dict(req, remaining_budget_s=5))[0], 3)
            ep.atomic_write_json(path, dict(previous, elapsed_s=15))
            for invalid in (keys, keys[2:], keys[:1], keys[1:][::-1], []):
                rc, reply = jr.cmd_r2_run_dispatch(dict(req, remaining_budget_s=5, keys=invalid))
                self.assertEqual((rc, reply["error_code"]), (3, "E_RUN_BINDING"))
            manifest = original / "manifest.json"
            saved = manifest.read_bytes()
            for damaged in (None, b"changed"):
                if damaged is None:
                    manifest.unlink()
                else:
                    manifest.write_bytes(damaged)
                rc, reply = jr.cmd_r2_run_dispatch(dict(req, remaining_budget_s=5))
                self.assertEqual((rc, reply["error_code"]), (3, "E_RUN_BINDING"))
            manifest.write_bytes(saved)
            spawn.assert_not_called()
            spawn.return_value.poll.return_value = None
            rc, reply = jr.cmd_r2_run_dispatch(dict(req, remaining_budget_s=5, startup_wait_s=0))
            self.assertEqual((rc, reply["accepted"]), (0, True))
            job_dir = self.tmp / "results/runs" / req["job_id"]
            self.assertEqual(json.loads((job_dir / "job_spec.json").read_text())["remaining_budget_s"], 5)
            self.assertFalse((job_dir / "job_state.json").exists())
            self.assertEqual(jr.cmd_r2_run_status(req)[1]["state"], "UNKNOWN")
            self.assertEqual(jr.cmd_r2_run_status(previous)[1]["state"], "FAILED")

    def test_formal_worker_stop_seals_only_valid_prefix_and_allows_ordered_suffix(self):
        """Use the actual worker and wire formats. Replace only hardware, observation and process boundaries."""
        tasks = [_sample_task(f"key-{n}", profile="run", loader="legacy_checkpoint", order=n, round=n,
                              expected_outputs=["phase_events.jsonl", "rss_trace.csv"]) for n in (1, 2)]
        plan = make_plan(modes=("15W",), task_manifest=tasks)
        keys = [list(k) for k in ep.order_keys(plan, "15W")]
        req = dict(plan=plan, r2_id=plan["r2_id"], plan_id=plan["plan_id"], mode="15W",
                   run_id="run", execution_env="formal", tasks=ep.expand_tasks(plan, "15W", profile="run"),
                   credential={"verification_id":"verify"}, verification_id="verify", freeze_manifest={},
                   project_root=str(self.tmp / "project"), plan_path="plan.json", bundle_dir=str(self.tmp / "bundle"))
        probe = dict(status="PASS", mode="15W", cuda_sm_count=4, observed_digests={})
        observed = []
        def measure(*args, task, **kwargs):
            observed.append(task["key"])
            # Request a stop while this key is still active. Never signal the test process.
            sig, callback = installed.call_args.args
            self.assertEqual(sig, jr.signal.SIGUSR1)
            callback(sig, None)
            if task["round"] == 1 and len(observed) > 2:
                raise RuntimeError("E_MEASURE: rejected unit")
            events = "".join(json.dumps(dict(phase=p, pid=1, t_mono_ns=i, t_wall_utc="TEST_ONLY")) + "\n"
                             for i, p in enumerate(ea.REQUIRED_MEMORY_PHASES))
            return dict(status="PASS", summary={"n_rows":1},
                        artifacts={"phase_events.jsonl":events, "rss_trace.csv":"pid,t_mono_ns,vm_rss_bytes\n1,1,200\n"})

        with (mock.patch.object(ep, "JETSON_ROOT", self.tmp),
              mock.patch.object(Path, "cwd", return_value=self.tmp / "project"),
              mock.patch.object(jr, "__file__", str(self.tmp / "project/scripts/remote_workflow/jetson_pack/benchmark/runner.py")),
              mock.patch.object(jr, "_on_jetson", return_value=True),
              mock.patch.object(jr.os, "getsid", return_value=os.getpid()),
              mock.patch.object(jr.signal, "signal") as installed,
              mock.patch.object(ep, "enumerate_snapshot", return_value={}),
              mock.patch.object(jr, "_require_valid_bundle_dir", return_value=self.tmp / "bundle"),
              mock.patch.object(jr, "load_asset_plan", return_value=[{"config_id":"cpk_full"}]),
              mock.patch.object(jr, "cmd_r2_probe", return_value=(0, probe)),
              mock.patch.object(ep, "compute_local_digests"), mock.patch.object(ep, "merge_verified_digests"),
              mock.patch.object(ep, "verify_credential"),
              mock.patch.object(pe, "execute_memory_startup", side_effect=measure)):
            for job, todo, code in (("first", keys, ep.PAUSE_EXIT), ("last", keys[1:], 0), ("failed", keys, 1)):
                directory = self.tmp / "results/runs" / job
                spec = directory / "job_spec.json"
                ep.atomic_write_json(spec, dict(req, job_id=job, keys=todo))
                argv = ["runner", "_r2-run-worker", "--req-json", str(spec), "--out-json", str(directory / "worker_result.json")]
                with mock.patch.object(sys, "argv", argv):
                    self.assertEqual(jr.main(), code)
                state = json.loads((self.tmp / "records/runs" / job / "job_state.json").read_text())
                results = json.loads((directory / "results.json").read_text())
                with mock.patch.object(ep, "assess_lock_holder", return_value="dead"):
                    _, status = jr.cmd_r2_run_status(dict(job_id=job))
                for doc in (state, status, results):
                    self.assertEqual(doc["measurement_exit"], code)
                    self.assertEqual(doc.get("stop_reason"), ep.PAUSE_REASON if job == "first" else None)
                self.assertEqual(state["exit_code"], code)
                self.assertEqual(state["outputs"]["results.json"], ep.sha256_file(directory / "results.json"))
                _, fetched = jr.cmd_r2_run_fetch(dict(job_id=job, keys=todo))
                valid, defects = ed._audit_results(todo, fetched, require_formal=True, identity=req)
                if job == "failed":
                    self.assertFalse(valid)
                    self.assertTrue(any(d.startswith("E_AUDIT_INVALID_ATTEMPT") for d in defects))
                else:
                    self.assertEqual(list(valid), [ep.key_name(todo[0])])
                    self.assertEqual(defects, ["E_AUDIT_MISSING_KEYS:1"] if job == "first" else [])
            self.assertEqual(observed, keys + keys[:1])

    def test_worker_tail_error_never_publishes_success(self):
        req = dict(work_dir=str(self.work), job_id="tail", fixture_mode=True,
                   keys=[["15W", 1, "latency", "cpu1", "cpk_full"]])
        path = self.work / "runs/tail/job_state.json"
        def fail_write(*args):
            self.assertEqual(json.loads(path.read_text())["status"], "RUNNING")
            raise OSError("no space")
        with mock.patch.object(jr, "atomic_write_json", side_effect=fail_write), self.assertRaisesRegex(OSError, "no space"):
            jr._worker_r2_run(req, self.work / "worker_result.json")
        record = json.loads(path.read_text())
        self.assertEqual((record["status"], record["exit_code"], record["verdict"]), ("FAILED", 1, "FAIL"))
        self.assertGreaterEqual(record["elapsed_s"], 0)

    def test_pilot_failure_and_timeout_distinguish_script_exit_from_measurement(self):
        req = dict(work_dir=str(self.work), pilot_id="pilot", fixture_mode=True,
                   task=dict(task_id="item", max_seconds=10, experiment_kind="memory_startup"))
        folder = self.work / "pilot/pilot/item"
        def failed_task(*args, **kwargs):
            ep.atomic_write_json(folder / "pilot_task.done.json", {})
            return dict(status="FAIL", pub=dict(files={}))
        with mock.patch.object(pe, "execute_pilot_task", side_effect=failed_task):
            rc, reply = jr.cmd_r2_pilot_collect(req)
        state = json.loads((folder / "job_state.json").read_text())
        self.assertEqual((rc, reply["status"], reply["measurement_exit"]), (0, "FAIL", 1))
        self.assertEqual((state["exit_code"], state["verdict"], state["measurement_exit"]), (0, "FAIL", 1))
        with mock.patch.object(jr, "subprocess") as transport, mock.patch.object(jr.os, "killpg"):
            transport.TimeoutExpired = subprocess.TimeoutExpired
            child = transport.Popen.return_value.__enter__.return_value
            child.communicate.side_effect = [subprocess.TimeoutExpired("pilot", 1), ("", "")]
            child.returncode = -9
            jr._supervise_pilot_child(dict(req, pilot_id="timeout"))
        state = json.loads((self.work / "pilot/timeout/item/job_state.json").read_text())
        self.assertEqual((state["exit_code"], state["verdict"], state["measurement_exit"]), (-9, "TIMEOUT", 124))

    def test_probe_readonly_file_and_stdin_and_lock_busy_detection(self) -> None:
        req = {
            "work_dir": str(self.work),
            "r2_id": R2_ID,
            "mode": "15W",
            "plan_id": "plan-probe",
            "fixture_mode": True,
            "mock_probe": {"mode": "15W", "cuda_sm_count": 8, "observed_digests": {"device": "d" * 64}},
        }
        req_file = self.tmp / "probe_req.json"
        req_file.write_text(json.dumps(req), encoding="utf-8")

        rc_cli, rep_cli = _invoke_runner_main("probe", req_file)
        self.assertEqual(rc_cli, 0)
        for key in (
            "mode",
            "status",
            "template_path",
            "cuda_sm_count",
            "boot_id",
            "observed_digests",
            "lock_busy",
            "disk_free_bytes",
            "env_manifest",
            "failures",
        ):
            self.assertIn(key, rep_cli)
        self.assertEqual(rep_cli["status"], "PASS")
        self.assertEqual(rep_cli["mode"], "15W")
        self.assertEqual(rep_cli["cuda_sm_count"], 8)
        self.assertFalse(rep_cli["lock_busy"])
        # Strictly read-only: probe must NEVER create a device lock file
        self.assertFalse((self.work / ".r2_device.lock").exists())

        # Hold active ExclusiveLock -> subprocess stdin probe MUST report lock_busy=True without touching lock
        active_lock = ep.ExclusiveLock(self.work / ".r2_device.lock", run_id="busy-job", session="s-busy")
        with active_lock:
            rc_sub, rep_sub, _stderr = _invoke_runner_subprocess("probe", req, work_dir=self.work)
            self.assertEqual(rc_sub, 0)
            self.assertTrue(rep_sub["lock_busy"])
            self.assertEqual(rep_sub["lock_state"], "live")

    def test_verification_steps_v1_through_v7_real_evidence_and_lock_rejection(self) -> None:
        vid = "verify_unit_001"
        expected = {
            "code": {"numeric": "1" * 64, "measurement": "2" * 64, "analysis": "3" * 64, "unclassified": "0" * 64},
            "plan": "4" * 64,
            "params": "5" * 64,
            "assets": "6" * 64,
            "weights": "7" * 64,
            "references": "8" * 64,
            "device": "9" * 64,
            "runtime": "a" * 64,
            "engines": "b" * 64,
            "engine": "b" * 64,
        }
        local_manifest: dict[str, dict[str, Any]] = {}
        for step in ("V1", "V2", "V3", "V4", "V5", "V6"):
            req = {
                "work_dir": str(self.work),
                "r2_id": R2_ID,
                "plan_id": "plan-v",
                "verification_id": vid,
                "mode": "15W",
                "step": step,
                "expected": expected,
                "dependencies": DEPS,
                "fixture_mode": True,
                "mock_probe": {"mode": "15W", "observed_digests": expected},
            }
            req_p = self.tmp / f"{step}.json"
            req_p.write_text(json.dumps(req), encoding="utf-8")
            rc, rep = _invoke_runner_main("verification-step", req_p)
            self.assertEqual(rc, 0, f"{step} failed: {rep}")
            self.assertEqual(rep["step"], step)
            self.assertEqual(rep["status"], "PASS", f"{step} status != PASS: {rep}")
            self.assertTrue(rep["evidence_files"], f"{step} missing evidence_files")
            dev_ev = self.work / "verification" / vid / "steps" / step / f"{step}_evidence.json"
            self.assertTrue(dev_ev.is_file())
            state = json.loads((dev_ev.parent / "job_state.json").read_text())
            self.assertEqual((state["task_id"], state["run_id"], state["step"]), ("H-01", vid, step))
            self.assertEqual(state["outputs"][dev_ev.name], ep.sha256_file(dev_ev))
            self.assertEqual((state["exit_code"], state["verdict"]), (0, rep["status"]))
            self.assertFalse(ep._is_bare_pass_stub(dev_ev), f"{step} evidence must not be a bare PASS stub")
            ev_meta = rep["evidence_files"][0]
            self.assertEqual(ev_meta["sha256"], ep.sha256_file(dev_ev))
            self.assertEqual(ev_meta["size_bytes"], dev_ev.stat().st_size)
            local_manifest[ev_meta["relpath"]] = {"sha256": ev_meta["sha256"], "size": ev_meta["size_bytes"]}
            if step == "V6":
                drills = rep["detail"]["drills"]
                for drill_name in jr.R2_FAILURE_DRILLS:
                    self.assertTrue(drills[drill_name]["rejected"], f"V6 drill {drill_name} not rejected")

        # V7 via real subprocess stdin: matches un-tampered local_manifest and detects tampering
        rc7, rep7, _ = _invoke_runner_subprocess(
            "verification-step",
            {
                "work_dir": str(self.work),
                "r2_id": R2_ID,
                "plan_id": "plan-v",
                "verification_id": vid,
                "mode": "15W",
                "step": "V7",
                "local_manifest": local_manifest,
                "fixture_mode": True,
            },
            work_dir=self.work,
        )
        self.assertEqual(rc7, 0)
        self.assertEqual(rep7["status"], "PASS")
        jetson_m = rep7["manifests"]["jetson"]
        self.assertEqual(ep.three_end_verify(local_manifest, local_manifest, jetson_m)["status"], "PASS")

        # Tampered coordinator manifest entry for V1 evidence MUST be caught by device's authoritative hash
        tampered = {**local_manifest, "raw/V1_evidence.json": {"sha256": "0" * 64, "size": 1}}
        self.assertEqual(ep.three_end_verify(tampered, tampered, jetson_m)["status"], "FAIL")

        # Held device lock MUST reject verification-step
        with ep.ExclusiveLock(self.work / ".r2_device.lock", run_id="other", session="s1"):
            rc_blk, rep_blk, _ = _invoke_runner_subprocess(
                "verification-step",
                {"work_dir": str(self.work), "step": "V1", "fixture_mode": True},
                work_dir=self.work,
            )
            self.assertEqual(rc_blk, 3)
            self.assertEqual(rep_blk["status"], "FAIL")

    def test_pilot_collect_all_11_kinds_isolated_from_runs(self) -> None:
        pilot_id = "pilot_all11"
        kind_specs: dict[str, dict[str, Any]] = {
            "hardware_precheck": {
                "config_id": None,
                "backend": None,
                "expected_outputs": ["environment.json", "mode_check.json", "idle_baseline_pre.csv", "phase_events.jsonl"],
                "calibration_parameters": {"settle_s": 5.0, "idle_s": 10.0},
                "telemetry_policy": {"interval_ms": 200.0},
            },
            "empty_shell": {
                "config_id": "empty_shell",
                "backend": "cpu_shell",
                "expected_outputs": ["rss_trace.csv", "phase_events.jsonl", "memory_startup_row.json"],
                "calibration_parameters": {"sample_interval_ms": 10.0, "observe_s": 2.0, "pre_import_handshake": True},
            },
            "pulse_calibration": {
                "config_id": None,
                "backend": "cpu_pulse",
                "expected_outputs": ["cpu_pulse_calibration.json", "rss_trace.csv"],
                "calibration_parameters": {"pulse_mib": 128, "durations_ms": [20, 50, 200], "repeats": 3, "candidate_intervals_ms": [10, 20, 50]},
            },
            "functional_check": {
                "config_id": "cpk_Q3_full",
                "backend": "cpu1",
                "expected_outputs": ["functional_check.json", "per_window.csv"],
                "window_indices": {"indices": [0, 1, 2, 57, 698, 699, 0], "contiguous_check_count": 10},
            },
            "observer_aa": {
                "config_id": "cpk_Q3_full",
                "backend": "cpu1",
                "expected_outputs": ["per_window.csv", "repeat_per_window.csv", "events.jsonl", "timing.done.json"],
                "window_indices": {"start": 0, "count": 20},
                "warmup_policy": {"windows": 5, "min_seconds": 0.5},
            },
            "observer_ab": {
                "config_id": "cpk_Q3_full",
                "backend": "cpu1",
                "order": "AB",
                "expected_outputs": ["pair_A_per_window.csv", "pair_B_per_window.csv", "observer_telemetry.csv",
                                     "pair_summary.json", "idle_pre.csv", "idle_post.csv"],
                "calibration_parameters": {"sandwich_idle_s": 2.0, "pair_order": "AB"},
                "window_indices": {"start": 0, "count": 20},
                "warmup_policy": {"windows": 5, "min_seconds": 0.5},
                "telemetry_policy": {"interval_ms": 200.0},
            },
            "warmup_traj": {
                "config_id": "cpk_Q3_full",
                "backend": "cpu1",
                "expected_outputs": ["per_window.csv", "warmup_verdict.json"],
                "window_indices": {"start": 0, "count": 30},
                "calibration_parameters": {"candidate_warmups": [5, 10, 15]},
            },
            "power_interval": {
                "config_id": "cpk_Q3_full",
                "backend": "cpu4",
                "expected_outputs": ["sustained_windows.csv", "ina_trace.csv", "idle_pre.csv", "idle_post.csv", "cooldown.csv"],
                "calibration_parameters": {"sandwich_idle_s": 5.0, "sustained_s": 10.0, "steady_last_s": 6.0, "cooldown_min_s": 5.0},
                "telemetry_policy": {"interval_ms": 200.0},
            },
            "baseline_drift": {
                "config_id": None,
                "backend": None,
                "expected_outputs": ["baseline_drift.json"],
                "calibration_parameters": {"sandwich_idle_s": 3.0},
                "telemetry_policy": {"interval_ms": 200.0},
            },
            "memory_startup": {
                "config_id": "cpk_Q3_full",
                "backend": "cpu1",
                "loader": "legacy_checkpoint",
                "expected_outputs": ["rss_trace.csv", "phase_events.jsonl", "memory_startup_row.json", "prediction_check.csv"],
                "window_indices": {"start": 0, "count": 10},
                "telemetry_policy": {"interval_ms": 20.0},
            },
            "timing_resolution": {
                "config_id": "grnn_Q3_sparse",
                "backend": "cpu1",
                "expected_outputs": ["timing_resolution_probe.json"],
                "calibration_parameters": {"block_sizes": [16, 32, 64], "repeats": 5},
            },
        }
        for idx, pkind in enumerate(jr.R2_PILOT_KINDS):
            spec = kind_specs[pkind]
            task = {
                "task_id": f"t_{idx:02d}_{pkind}",
                "experiment_kind": pkind,
                "phase": "P0",
                "profile": "pilot",
                "mode": "15W",
                "variant": "default",
                "round": 1,
                **spec,
            }
            req = {
                "work_dir": str(self.work),
                "r2_id": R2_ID,
                "pilot_id": pilot_id,
                "plan_id": "plan-pilot",
                "mode": "15W",
                "task": task,
                "fixture_mode": True,
                "virtual_clock": True,
            }
            req_p = self.tmp / f"pilot_{pkind}.json"
            req_p.write_text(json.dumps(req), encoding="utf-8")
            rc, rep = _invoke_runner_main("pilot-collect", req_p)
            self.assertEqual(rc, 0, f"pilot kind {pkind} failed: {rep}")
            self.assertEqual(rep["status"], "PASS", f"pilot kind {pkind}: {rep}")
            self.assertEqual(rep["measurement_exit"], 0)
            self.assertEqual(rep["execution_env"], "pilot")
            self.assertIsInstance(rep["pid"], int)
            self.assertIn("boot_id", rep)
            self.assertTrue(rep["outputs"])
            self.assertTrue(rep["sha256s"])
            self.assertTrue(rep["output_payloads"])
            tdir = self.work / "pilot" / pilot_id / task["task_id"]
            self.assertTrue((tdir / "pilot_task.done.json").is_file())
            state = json.loads((tdir / "job_state.json").read_text())
            self.assertEqual((state["task_id"], state["run_id"], state["item_id"]), ("G-01", pilot_id, task["task_id"]))
            self.assertEqual(state["exit_code"], rep["measurement_exit"])
            self.assertEqual(state["outputs"]["pilot_task.done.json"], ep.sha256_file(tdir / "pilot_task.done.json"))
            self.assertEqual(ep.verify_published(tdir, marker="pilot_task"), [])
            if pkind != "baseline_drift":
                val = ea.validate_task_artifacts(tdir, task)
                self.assertTrue(val["ok"], f"{pkind} artifact validation failed: {val['errors']}")

            if pkind == "observer_aa":
                self.assertEqual(val["recomputed"]["observer_aa"]["second"]["n_win"], 20)
                f = tdir / "timing.done.json"
                doc = json.loads(f.read_text(encoding="utf-8"))
                doc["aa_noise_analysis"]["mean"]["noise_bound_pct"] += 20.0
                f.write_bytes(ea.render_json_bytes(doc))
                self.assertFalse(ea.validate_task_artifacts(tdir, task)["ok"])
            elif pkind == "observer_ab":
                # An internally consistent AB report cannot satisfy a BA request.
                self.assertFalse(ea.validate_task_artifacts(tdir, dict(task, order="BA"))["ok"])
                f = tdir / "idle_post.csv"
                lines = f.read_text(encoding="utf-8").splitlines()
                f.write_text("\n".join(lines[:-1])+"\n", encoding="utf-8")
                self.assertFalse(ea.validate_task_artifacts(tdir, task)["ok"])
            elif pkind == "power_interval":
                f = tdir / "ina_trace.csv"
                f.write_bytes(b"".join(f.read_bytes().splitlines(keepends=True)[:5]))
                self.assertFalse(ea.validate_task_artifacts(tdir, task)["ok"])

        # Pilot must NEVER create runs/ directory
        self.assertFalse((self.work / "runs").exists())

    def test_run_dispatch_idempotency_status_lock_conflict_and_fetch_readonly(self) -> None:
        job_id = "job-wire-001"
        keys = [
            ["15W", 1, "latency", "gpu_native", "bartlett_Q1_fixed"],
            ["15W", 1, "latency", "gpu_native", "cpk_Q3_full"],
        ]
        # 1. Status before dispatch is absent
        rc0, st0, _ = _invoke_runner_subprocess(
            "run-status", {"work_dir": str(self.work), "job_id": job_id}, work_dir=self.work
        )
        self.assertEqual(rc0, 0)
        self.assertEqual(st0["state"], "absent")
        self.assertFalse(st0["alive"])
        self.assertFalse(st0["lock_live"])

        # 2. Dispatch detached worker (with tiny fixture delay so we can test live contention & idempotency)
        rc1, d1, _ = _invoke_runner_subprocess(
            "run-dispatch",
            {
                "work_dir": str(self.work),
                "r2_id": R2_ID,
                "plan_id": "plan-run",
                "run_id": "run-001",
                "job_id": job_id,
                "mode": "15W",
                "keys": keys,
                "fixture_mode": True,
                "fixture_delay_s": 0.15,
            },
            work_dir=self.work,
        )
        self.assertEqual(rc1, 0, f"dispatch failed: {d1}")
        self.assertFalse(d1["already_running"])
        self.assertIsInstance(d1["pid"], int)
        self.assertIn("boot_id", d1)

        # 3. Duplicate run-dispatch for SAME job_id MUST be idempotent (already_running=True)
        rc2, d2, _ = _invoke_runner_subprocess(
            "run-dispatch",
            {"work_dir": str(self.work), "job_id": job_id, "keys": keys, "fixture_mode": True},
            work_dir=self.work,
        )
        self.assertEqual(rc2, 0)
        self.assertTrue(d2["already_running"])
        self.assertEqual(d2["pid"], d1["pid"])

        # 4. Poll run-status until COMPLETED
        deadline = time.monotonic() + 10.0
        st = {}
        while time.monotonic() < deadline:
            rc_s, st, _ = _invoke_runner_subprocess(
                "run-status", {"work_dir": str(self.work), "job_id": job_id}, work_dir=self.work
            )
            self.assertEqual(rc_s, 0)
            if st["state"] == "COMPLETED":
                break
            time.sleep(0.05)
        self.assertEqual(st["state"], "COMPLETED", f"final status: {st}")
        self.assertEqual(st["completed_keys"], 2)
        self.assertEqual(st["failed_keys"], 0)
        self.assertEqual(st["measurement_exit"], 0)
        self.assertFalse(st["alive"])
        self.assertFalse(st["lock_live"])

        # Verify Bartlett-last ordering inside sealed results!
        res_file = self.work / "runs" / job_id / "results.json"
        mtime_before = res_file.stat().st_mtime_ns
        state = json.loads((res_file.parent / "job_state.json").read_text())
        for k in ("task_id", "run_id", "job_id", "r2_id", "plan_id", "mode", "host", "started_at",
                  "finished_at", "status", "exit_code", "source_sha256", "outputs", "elapsed_s", "verdict"):
            self.assertEqual(st[k], state[k])
        self.assertGreater(st["elapsed_s"], 0)
        self.assertEqual(st["verdict"], "PASS")
        self.assertEqual((st["task_id"], st["run_id"], st["host"]), ("I-01", "run-001", "jetson"))
        self.assertEqual((st["status"], st["exit_code"]), ("SUCCESS", 0))
        self.assertEqual(st["source_sha256"], ep.canonical_sha256(ep.enumerate_snapshot(PROJECT)))
        self.assertLessEqual(st["started_at"], st["finished_at"])
        self.assertEqual(set(st["outputs"]), {"manifest.json", "results.json"})
        for name, digest in st["outputs"].items():
            self.assertEqual(ep.sha256_file(res_file.parent / name), digest)
        files = json.loads((res_file.parent / "manifest.json").read_text())["files"]
        self.assertIn("results.json", files)
        self.assertNotIn("job_state.json", files)
        for name, info in files.items():
            self.assertEqual(ep.sha256_file(res_file.parent / name), info["sha256"])
        rc_fr, fetch_res, _ = _invoke_runner_subprocess(
            "run-fetch", {"work_dir": str(self.work), "job_id": job_id, "scope": "results"}, work_dir=self.work
        )
        self.assertEqual(rc_fr, 0)
        self.assertEqual(fetch_res["scope"], "results")
        self.assertEqual(len(fetch_res["results"]), 2)
        self.assertEqual(fetch_res["results"][0]["key"][4], "cpk_Q3_full")
        self.assertEqual(fetch_res["results"][1]["key"][4], "bartlett_Q1_fixed")
        self.assertIn("results.json", fetch_res["files"])
        self.assertEqual(fetch_res["files"]["results.json"]["sha256"], ep.sha256_file(res_file))

        # Fetch manifest scope & confirm zero re-measurement
        rc_fm, fetch_man, _ = _invoke_runner_subprocess(
            "run-fetch", {"work_dir": str(self.work), "job_id": job_id, "scope": "manifest"}, work_dir=self.work
        )
        self.assertEqual(rc_fm, 0)
        self.assertEqual(fetch_man["scope"], "manifest")
        self.assertIn("results.json", fetch_man["files"])
        self.assertEqual(res_file.stat().st_mtime_ns, mtime_before)

        # 5. Another job_id while device lock is held MUST be rejected with LOCK_HELD
        with ep.ExclusiveLock(self.work / ".r2_device.lock", run_id="holder", session="s-hold"):
            rc_busy, rep_busy, _ = _invoke_runner_subprocess(
                "run-dispatch",
                {"work_dir": str(self.work), "job_id": "job-blocked-002", "keys": keys, "fixture_mode": True},
                work_dir=self.work,
            )
            self.assertEqual(rc_busy, 3)
            self.assertEqual(rep_busy["state"], "LOCK_HELD")
            self.assertFalse(rep_busy["accepted"])


class RealEdgeDispatchWireIntegrationTests(unittest.TestCase):
    """End-to-end wire integration: dispatch.cli.main() <-> real runner subprocess."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        orig_poll, orig_retry = ed.POLL_INTERVAL_S, ed.RETRY_BACKOFF_S
        ed.POLL_INTERVAL_S, ed.RETRY_BACKOFF_S = 0.05, 0.0
        self.addCleanup(setattr, ed, "POLL_INTERVAL_S", orig_poll)
        self.addCleanup(setattr, ed, "RETRY_BACKOFF_S", orig_retry)

        self.tmp = Path(os.path.realpath(self._tmp.name))
        self.root = make_project(self.tmp / "proj")
        self.work = self.tmp / "jetson_work"
        self.selection = {"config_ids": ["cpk_full"], "rounds": [1]}
        self.plan = make_plan(deps=DEPS, selection=self.selection)
        self.plan_path = write(self.tmp / "plan.json", json.dumps(self.plan))
        raw_pilot_v2 = json.loads((PROJECT / "scripts/remote_workflow/jetson_pack/configs" / "pilot-plan.json").read_text(encoding="utf-8"))
        t_p0 = dict(raw_pilot_v2["task_manifest"]["tasks"][0])
        t_p1 = dict(
            next(
                t
                for t in raw_pilot_v2["task_manifest"]["tasks"]
                if t["mode"] == "15W" and t["experiment_kind"] == "observer_aa"
            )
        )
        t_p1["dependencies"] = [t_p0["task_id"]]
        self.pilot_plan = {
            **raw_pilot_v2,
            "r2_id": R2_ID,
            "modes": ["15W"],
            "task_manifest": {
                **raw_pilot_v2["task_manifest"],
                "tasks": [t_p0, t_p1],
            },
        }
        self.pilot_plan.pop("plan_id", None)
        self.pilot_plan["plan_id"] = ep.compute_plan_id(self.pilot_plan)
        self.pilot_path = write(self.tmp / "pilot.json", json.dumps(self.pilot_plan))
        self.prod_layout = ep.OutputLayout(self.root, R2_ID)
        self.sim_layout = ep.OutputLayout(self.root, R2_ID, simulated=True)
        self.freeze_path, self.freeze, self.freeze_sha = ep.freeze(
            out_dir=self.prod_layout.frozen_dir(self.plan["plan_id"]),
            guard=self.prod_layout.guard,
            project_root=self.root,
            plan=self.plan,
            plan_files={"plan": self.plan_path},
            parameter_files={},
            input_signatures={"axes": "sig"},
            weights={"w": "a" * 64},
            references={"r": "b" * 64},
            engines={"e": "c" * 64},
            environment={"device": {"d": 1}, "runtime": {"r": 1}},
            preparation_validations=prep_validations(),
        )
        self.mock_probe = {
            "mode": "15W",
            "cuda_sm_count": 8,
            "observed_digests": dict(self.freeze["digests"]),
        }

    def _run_ed(
        self,
        *argv: str,
        device: LocalSubprocessRunnerDevice,
        haiqin_verifier=None,
        allow_simulated_credential: bool = False,
    ) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ed.main(
                list(argv),
                project_root=self.root,
                device_factory=lambda *a, **kw: device,
                haiqin_verifier=haiqin_verifier,
                allow_simulated_credential=allow_simulated_credential,
            )
        return int(code), out.getvalue(), err.getvalue()

    def test_end_to_end_pilot_verification_formal_run_fetch_and_lock_busy(self) -> None:
        dev = LocalSubprocessRunnerDevice(
            self.work, r2_id=R2_ID, mock_probe=self.mock_probe, fixture_mode=True, virtual_clock=True
        )

        # 1. Pilot verification over real subprocess wire protocol
        rc_p, out_p, err_p = self._run_ed(
            "verification", "--plan", str(self.pilot_path), "--mode", "15W", "--profile", "pilot",
            device=dev,
        )
        self.assertEqual(rc_p, 0, out_p + err_p)
        pilot_files = list((self.sim_layout.root / "pilot").glob("*/pilot_materials.json"))
        self.assertEqual(len(pilot_files), 1)
        pilot_doc = json.loads(pilot_files[0].read_text(encoding="utf-8"))
        self.assertEqual(pilot_doc["status"], "PILOT")
        self.assertFalse(pilot_doc["formal_credential"])

        # 2. Full V1..V7 verification with independent haiqin verifier over real subprocess wire protocol
        def independent_haiqin(ctx: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
            return {rel: dict(info) for rel, info in ctx["local_manifest"].items()}

        rc_v, out_v, err_v = self._run_ed(
            "verification", "--plan", str(self.plan_path), "--mode", "15W",
            device=dev, haiqin_verifier=independent_haiqin,
        )
        self.assertEqual(rc_v, 0, out_v + err_v)
        creds = list((self.sim_layout.root / "verification").glob("*/verification.json"))
        self.assertEqual(len(creds), 1)
        cred_path = creds[0]
        cred = json.loads(cred_path.read_text(encoding="utf-8"))
        self.assertEqual(cred["status"], "PASS")
        self.assertEqual(cred["execution_env"], "simulation")
        self.assertFalse(cred["authorizes_real_device"])
        self.assertEqual(len(cred["evidence_refs"]), 7)

        # 3. Active remote device lock MUST reject dispatch.cli run BEFORE creating any run directory
        with ep.ExclusiveLock(self.work / ".r2_device.lock", run_id="external-busy", session="s-ext"):
            rc_busy, out_busy, err_busy = self._run_ed(
                "run", "--plan", str(self.plan_path), "--mode", "15W",
                "--verification", str(cred_path),
                device=dev, allow_simulated_credential=True,
            )
            self.assertNotEqual(rc_busy, 0)
            self.assertIn("E_DEVICE_BUSY", err_busy)
            run_dirs_busy = [
                p for p in (self.sim_layout.run_root().glob("*/15W")) if p.parent.name != "_rejected"
            ] if self.sim_layout.run_root().is_dir() else []
            self.assertEqual(run_dirs_busy, [])

        # 4. Run over real subprocess wire protocol (probe -> status -> dispatch -> status -> fetch -> seal)
        rc_r, out_r, err_r = self._run_ed(
            "run", "--plan", str(self.plan_path), "--mode", "15W",
            "--verification", str(cred_path),
            device=dev, allow_simulated_credential=True,
        )
        self.assertEqual(rc_r, 0, out_r + err_r)
        run_dirs = [p for p in self.sim_layout.run_root().glob("*/15W") if p.parent.name != "_rejected"]
        self.assertEqual(len(run_dirs), 1)
        rec = ep.RunRecord(run_dirs[0])
        self.assertTrue(rec.is_sealed())
        summary = rec.summary()
        self.assertEqual(summary["measurement_exit_code"], 0)
        self.assertEqual(summary["audit_exit_code"], 0)
        self.assertEqual(summary["scientific_verdict"], "PASS")

        # 5. Read-only `status` and `fetch` via dispatch.cli MUST NOT re-dispatch any measurement
        run_id = run_dirs[0].parent.name
        dispatch_count_before = sum(1 for a, _s in dev.calls if a == "dispatch")
        rc_st, out_st, err_st = self._run_ed(
            "status", "--plan", str(self.plan_path), "--mode", "15W",
            "--run", run_id,
            device=dev,
        )
        self.assertEqual(rc_st, 0, out_st + err_st)
        rc_ft, out_ft, err_ft = self._run_ed(
            "fetch", "--plan", str(self.plan_path), "--mode", "15W",
            "--run", run_id,
            device=dev, allow_simulated_credential=True,
        )
        self.assertEqual(rc_ft, 0, out_ft + err_ft)
        dispatch_count_after = sum(1 for a, _s in dev.calls if a == "dispatch")
        self.assertEqual(dispatch_count_after, dispatch_count_before)

        # Confirm all 6 wire actions were actually exercised via subprocess
        exercised = {action for action, _sub in dev.calls}
        self.assertTrue({"probe", "step", "pilot", "dispatch", "status", "fetch"} <= exercised)


class R2WorkerIntegrationTests(unittest.TestCase):
    """Tests for R2 workers: timing_core, telemetry_collector, memory_probe, deploy_loader."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(os.path.realpath(self._tmp.name))

    def test_worker_r2_latency_observer_off_and_on(self) -> None:
        off_dir = self.tmp / "lat_off"
        res_off = jr._worker_r2_latency(
            {
                "attempt_dir": str(off_dir),
                "kind": "run",
                "r2_id": R2_ID,
                "plan_id": "plan-lat",
                "backend": "cpu1",
                "loader_variant": "legacy_checkpoint",
                "observer": "off",
                "fixture_mode": True,
                "window_indices": list(range(8)),
            }
        )
        self.assertEqual(res_off["status"], "PASS")
        self.assertEqual(res_off["observer"], "off")
        self.assertEqual(res_off["telemetry_status"], tc.NOT_COLLECTED)
        self.assertEqual(res_off["telemetry_analysis"], tc.NOT_COLLECTED)
        self.assertEqual(res_off["n_win"], 8)
        per_win = (off_dir / "per_window.csv").read_text(encoding="utf-8")
        self.assertIn("pred_range_km", per_win.splitlines()[0])

        on_dir = self.tmp / "lat_on"
        res_on = jr._worker_r2_latency(
            {
                "attempt_dir": str(on_dir),
                "kind": "run",
                "r2_id": R2_ID,
                "plan_id": "plan-lat",
                "backend": "cpu4",
                "loader_variant": "slim_deploy",
                "observer": "on",
                "fixture_mode": True,
                "window_indices": list(range(6)),
                "telemetry_interval_s": 0.05,
            }
        )
        self.assertEqual(res_on["status"], "PASS")
        self.assertEqual(res_on["loader_variant"], "slim_deploy")
        self.assertEqual(res_on["observer"], "on")
        self.assertIsInstance(res_on["telemetry_analysis"], dict)
        self.assertIn("telemetry/samples.csv", res_on["file_sha256s"])

    def test_worker_r2_power_external_collector_and_integration(self) -> None:
        pwr_dir = self.tmp / "pwr"
        res = jr._worker_r2_power(
            {
                "attempt_dir": str(pwr_dir),
                "kind": "run",
                "r2_id": R2_ID,
                "plan_id": "plan-pwr",
                "backend": "cpu4",
                "fixture_mode": True,
                "sustained_s": 0.2,
                "telemetry_interval_s": 0.05,
                "period_s": 0.1,
                "max_windows": 4,
                "idle_vdd_in_w": 5.15,
            }
        )
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["collector_exit_code"], 0)
        self.assertNotEqual(res["collector_pid"], os.getpid())
        self.assertIn("window_power_integration", res)
        self.assertIn("periodic_power_integration", res)
        self.assertIn("telemetry/power_samples.csv", res["file_sha256s"])

    def test_worker_memory_startup_legacy_vs_slim_and_bartlett_post_exit(self) -> None:
        for variant, cid in (("legacy_checkpoint", "cpk_Q3_full"), ("slim_deploy", "bartlett_Q1_fixed")):
            mdir = self.tmp / f"mem_{variant}"
            res = jr._worker_memory_startup(
                {
                    "out_dir": str(mdir),
                    "kind": "pilot",
                    "r2_id": R2_ID,
                    "plan_id": "plan-mem",
                    "mode": "15W",
                    "backend": "cpu1",
                    "config_id": cid,
                    "loader_variant": variant,
                    "fixture_mode": True,
                }
            )
            self.assertEqual(res["status"], "PASS")
            self.assertTrue(res["single_backend_enforced"])
            self.assertEqual(res["loader_variant"], variant)
            self.assertEqual(res["memory_startup_row"]["loader_variant"], variant)
            if variant == "slim_deploy":
                self.assertTrue(res["loader_equivalence"]["PASS"])
            if cid == "bartlett_Q1_fixed":
                self.assertTrue(res["post_exit_recheck"])
                self.assertTrue(res["post_exit_recovery"]["recovered"])

    def test_worker_gpu_pulse_pass_and_leak_detection(self) -> None:
        ok_res = jr._worker_gpu_pulse(
            {
                "out_dir": str(self.tmp / "pulse_ok"),
                "fixture_mode": True,
                "cpu_size_mib": 128,
                "gpu_size_mib": 256,
                "hold_ms_grid": [100, 200],
                "repeats": 1,
            }
        )
        self.assertEqual(ok_res["status"], "PASS")
        self.assertEqual(ok_res["gpu_size_mib"], 256.0)

        leak_res = jr._worker_gpu_pulse(
            {
                "out_dir": str(self.tmp / "pulse_leak"),
                "fixture_mode": True,
                "hold_ms_grid": [100],
                "repeats": 1,
                "leak_bytes_on_release": 32 * 1024 * 1024,
            }
        )
        self.assertEqual(leak_res["status"], "FAIL")


class R1CriticalBugFixRegressionTests(unittest.TestCase):
    """Explicit regression tests for S2-01/02/03/07 R1 bugs fixed in runner.py."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(os.path.realpath(self._tmp.name))

    def test_f05c_auto_waiver_removed_in_evaluate_ieee_dual_ref(self) -> None:
        true_km = [3.0 + 0.002 * i for i in range(WINDOW_COUNT)]
        preds_km = [t + 0.001 for t in true_km]
        ieee_csv = _write_hist_csv(self.tmp / "ieee_ref.csv", preds_km, true_km)

        res = jr._evaluate_ieee_dual_ref(
            preds_km,
            true_km,
            ieee_csv,
            num_windows=WINDOW_COUNT,
            discrete=False,
            score_ok=True,
            historical_tf32_provenance_gap=True,
            hist_passed=False,
            hist_fail_reason="abs_delta_mae_m=0.4200, max_diff_m=4.1000",
        )
        # Historical FAIL MUST NOT be auto-waived into PASS even when IEEE passes & provenance gap is True!
        self.assertEqual(res["status"], "FAIL")
        self.assertEqual(res["status_vs_historical_csv"], "FAIL")
        self.assertEqual(res["status_vs_haiqin_ieee_fp32"], "PASS")
        self.assertEqual(res["gate_basis"], "historical_csv")
        self.assertFalse(res["auto_waiver_applied"])
        self.assertEqual(res["fail_reason"], "abs_delta_mae_m=0.4200, max_diff_m=4.1000")

    def test_inplace_historical_fidelity_rewrite_disabled(self) -> None:
        # Resume read-only verifier refuses silent restamp on bundle SHA mismatch or missing gate_basis
        csv_p = self.tmp / "pred.csv"
        csv_p.write_text("window_idx,pred_range_km\n0,3.0\n", encoding="utf-8")
        rpath = self.tmp / "rec.json"
        rec_old = {
            "status": "PASS",
            "bundle_manifest_sha256": "1" * 64,
            "gate_basis": "historical_csv",
            "pred_csv_sha256": ep.sha256_file(csv_p),
        }
        rpath.write_text(json.dumps(rec_old), encoding="utf-8")
        raw_before = rpath.read_bytes()

        with self.assertRaises(RuntimeError) as sha_ctx:
            jr._verify_existing_fidelity_record_readonly(
                rpath, rec_old, expected_bundle_sha="2" * 64, expected_csv_path=csv_p
            )
        self.assertIn("E_IMMUTABLE_FIDELITY_HISTORY", str(sha_ctx.exception))
        self.assertEqual(rpath.read_bytes(), raw_before)

        rec_no_gb = {k: v for k, v in rec_old.items() if k != "gate_basis"}
        with self.assertRaises(RuntimeError) as gb_ctx:
            jr._verify_existing_fidelity_record_readonly(
                rpath, rec_no_gb, expected_bundle_sha="1" * 64, expected_csv_path=csv_p
            )
        self.assertIn("E_IMMUTABLE_FIDELITY_HISTORY", str(gb_ctx.exception))

        ok, reason = jr._verify_existing_fidelity_record_readonly(
            rpath, rec_old, expected_bundle_sha="1" * 64, expected_csv_path=csv_p
        )
        self.assertTrue(ok, reason)

    def test_trt_record_metadata_includes_no_tf32_command_paths_and_audit_summary(self) -> None:
        bdir = self.tmp / "trt_build"
        bdir.mkdir(parents=True)
        eng_p = bdir / "m.engine"
        eng_p.write_bytes(b"fake-trt-engine-bytes")
        eng_sha = ep.sha256_file(eng_p)
        onnx_sha = "c" * 64
        layer_info_p = bdir / "layer_info.json"
        layer_info_p.write_text(
            json.dumps(
                {
                    "Bindings": ["scm", "pred_range_km"],
                    "Layers": [
                        {
                            "Name": "conv0",
                            "LayerType": "Convolution",
                            "TacticName": "cudnn_fp32_kernel",
                            "Inputs": [{"Name": "scm", "Format/Dimension": "Float"}],
                            "Outputs": [{"Name": "pred_range_km", "Format/Dimension": "Float"}],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        log_p = bdir / "build.log"
        cmd_list = [jr.DEFAULT_TRTEXEC, "--onnx=m.onnx", f"--saveEngine={eng_p}", "--noTF32"]
        log_p.write_text(
            f"&&&& RUNNING TensorRT.trtexec [TensorRT v100300] # {' '.join(cmd_list)}\n"
            "[I] Precision: FP32\n"
            "[I] Engine built in 1.23 sec.\n"
            f"&&&& PASSED TensorRT.trtexec [TensorRT v100300] # {' '.join(cmd_list)}\n",
            encoding="utf-8",
        )
        build_meta = {
            "mode": "fp32",
            "command": cmd_list,
            "exit_code": 0,
            "onnx_path": "m.onnx",
            "onnx_sha256": onnx_sha,
            "engine_path": str(eng_p),
            "engine_sha256": eng_sha,
            "engine_size_bytes": eng_p.stat().st_size,
            "status": "BUILT",
            "no_tf32": True,
            "layer_info_path": str(layer_info_p),
            "build_log_path": str(log_p),
            "layer_summary": {"total_layers": 1},
        }
        (bdir / "build_meta.json").write_text(json.dumps(build_meta), encoding="utf-8")

        meta_out = jr._build_trt_record_metadata("cpk_Q3_full", build_meta, expected_mode="fp32", onnx_sha256=onnx_sha)
        self.assertTrue(meta_out["no_tf32"])
        self.assertIn("--noTF32", meta_out["command"])
        self.assertEqual(meta_out["build_meta_path"], str(bdir / "build_meta.json"))
        self.assertEqual(meta_out["layer_info_path"], str(layer_info_p))
        self.assertEqual(meta_out["precision_audit_summary"]["status"], "PASS")

        # Missing --noTF32 must FAIL precision_audit_summary
        bad_meta = {**build_meta, "no_tf32": False, "command": [jr.DEFAULT_TRTEXEC, "--onnx=m.onnx", "--saveEngine=m.engine"]}
        bad_out = jr._build_trt_record_metadata("cpk_Q3_full", bad_meta, expected_mode="fp32", onnx_sha256=onnx_sha)
        self.assertEqual(bad_out["precision_audit_summary"]["status"], "FAIL")

    def test_fidelity_index_mutually_exclusive_80_12_24_buckets(self) -> None:
        records: list[dict[str, Any]] = []
        for i in range(80):
            records.append(
                {
                    "config_id": f"cfg_{i:02d}",
                    "backend": "gpu_native_fp32",
                    "status": "PASS",
                    "status_vs_historical_csv": "PASS",
                    "gate_basis": "historical_csv",
                    "ref_source": "haiqin_historical_csv",
                }
            )
        for i in range(12):
            records.append(
                {
                    "config_id": f"gap_{i:02d}",
                    "backend": "gpu_native_fp32",
                    "status": "FAIL",
                    "status_vs_historical_csv": "FAIL",
                    "status_vs_haiqin_ieee_fp32": "PASS",
                    "gate_basis": "historical_csv",
                    "ref_source": "haiqin_historical_csv",
                    "fail_reason": "PA-DELTA-MAE",
                }
            )
        for i in range(24):
            records.append(
                {
                    "config_id": f"trt_{i:02d}",
                    "backend": "trt_accel",
                    "status": "PASS",
                    "gate_basis": "jetson_gpu_native_fp32",
                    "ref_source": "jetson_gpu_native_fp32",
                }
            )

        summary = jr._summarize_fidelity_buckets(records)
        self.assertEqual(summary["formal_total"], 116)
        # Strict mutual exclusivity: 24 trt_accel are NEVER lumped into formal_passed_vs_historical_csv!
        self.assertEqual(summary["formal_passed_vs_historical_csv"], 80)
        self.assertEqual(summary["formal_failed_vs_historical_csv"], 12)
        self.assertEqual(summary["formal_failed_historical_supplementary_ieee_pass"], 12)
        self.assertEqual(summary["formal_passed_vs_gpu_native_fp32"], 24)
        self.assertEqual(summary["formal_failed_vs_gpu_native_fp32"], 0)
        self.assertEqual(sum(summary["bucket_counts"]["buckets"].values()), 116)

    def test_lock_inspection_wire_subcommands_and_read_only_posture(self) -> None:
        lp = self.tmp / ".runner.lock"
        with ep.ExclusiveLock(lp, run_id="b1", session="s1"):
            data = json.loads(lp.read_text(encoding="utf-8"))
            self.assertEqual(data["schema"], ep.LOCK_SCHEMA)
            self.assertIn("boot_id", data)
            self.assertIn("pgid", data)
            self.assertIn("start_identity", data)
            self.assertTrue(jr.inspect_lock_state(lp)["lock_busy"])
        self.assertFalse(jr.inspect_lock_state(lp)["lock_busy"])

        # All R2 subcommands parse cleanly
        parser = jr.build_parser()
        for argv in (
            ["probe", "--req-json", "-"],
            ["verification-step", "--req-json", "-"],
            ["pilot-collect", "--req-json", "-"],
            ["run-dispatch", "--req-json", "-"],
            ["run-status", "--req-json", "-"],
            ["run-fetch", "--req-json", "-"],
        ):
            ns = parser.parse_args(argv)
            self.assertEqual(ns.cmd, argv[0])

        # Static posture check: runner.py never executes nvpmodel -m / jetson_clocks / reboot
        src = Path(jr.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.List):
                lits = [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
                if lits:
                    joined = " ".join(lits)
                    self.assertNotIn("nvpmodel -m", joined)
                    self.assertNotIn("jetson_clocks", joined)
                    self.assertIsNone(re.search(r"\breboot\b", joined))


class Blk01AdversarialFailClosedTests(unittest.TestCase):
    """Adversarial negative tests closing all 5 BLK-01 fail-closed & timing defects."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(os.path.realpath(self._tmp.name))
        self.work = self.tmp / "device_work"
        self.work.mkdir(parents=True)

    def test_worker_r2_run_formal_never_fabricates_and_forbids_fixture_mode(self) -> None:
        keys = [["15W", 1, "latency", "cpu1", "cpk_Q3_full"]]

        # 1. Formal run with missing bundle_dir MUST fail closed (never synthesize PASS or value=1.000)
        res_missing = jr._worker_r2_run(
            {
                "work_dir": str(self.work),
                "job_id": "job-formal-no-bundle",
                "run_id": "run-formal-1",
                "mode": "15W",
                "r2_id": R2_ID,
                "plan_id": "plan-formal",
                "execution_env": "formal",
                "fixture_mode": False,
                "keys": keys,
            }
        )
        self.assertEqual(res_missing["state"], "FAILED")
        self.assertEqual(res_missing["error_code"], "E_MISSING_BUNDLE_DIR")
        self.assertEqual(res_missing["completed_keys"], 0)
        request = {"work_dir": str(self.work), "job_id": "job-formal-no-bundle"}
        with mock.patch.object(ep, "assess_lock_holder", return_value="live"):
            _, live = jr.cmd_r2_run_status(request)
            self.assertEqual((live["alive"], live["state"], live["exit_code"]), (True, "RUNNING", None))
        with mock.patch.object(ep, "assess_lock_holder", return_value="stale"):
            _, state = jr.cmd_r2_run_status(request)
        self.assertEqual((state["task_id"], state["run_id"], state["status"]), ("I-01", "run-formal-1", "FAILED"))
        self.assertEqual(state["exit_code"], res_missing["measurement_exit"])
        self.assertEqual(set(state["outputs"]), {"manifest.json", "results.json"})
        self.assertEqual(res_missing["failed_keys"], 1)
        self.assertNotEqual(res_missing["measurement_exit"], 0)
        sealed = json.loads((self.work / "runs/job-formal-no-bundle/results.json").read_text(encoding="utf-8"))
        self.assertEqual(sealed["results"][0]["status"], "FAIL")
        self.assertFalse(sealed["results"][0]["valid"])
        self.assertNotIn("value", sealed["results"][0]["result"])

        # 2. Formal run with fixture_mode=True MUST be rejected at both dispatch and worker layers
        rc_disp, rep_disp = jr.cmd_r2_run_dispatch(
            {
                "work_dir": str(self.work),
                "job_id": "job-formal-fixture-forbidden",
                "execution_env": "formal",
                "fixture_mode": True,
                "keys": keys,
            }
        )
        self.assertEqual(rc_disp, 2)
        self.assertFalse(rep_disp["accepted"])
        self.assertEqual(rep_disp["error_code"], "E_FORMAL_FIXTURE_FORBIDDEN")

        res_forbid = jr._worker_r2_run(
            {
                "work_dir": str(self.work),
                "job_id": "job-formal-fixture-worker",
                "execution_env": "formal",
                "fixture_mode": True,
                "keys": keys,
            }
        )
        self.assertEqual(res_forbid["state"], "FAILED")
        self.assertEqual(res_forbid["error_code"], "E_FORMAL_FIXTURE_FORBIDDEN")
        self.assertNotEqual(res_forbid["measurement_exit"], 0)

    def test_pilot_collect_non_fixture_fails_closed_across_all_kinds(self) -> None:
        empty_sysfs = self.tmp / "empty_sysfs"
        empty_sysfs.mkdir()
        missing_proc = self.tmp / "missing_proc"
        missing_proc.mkdir()

        non_fixture_kinds = (
            "empty_shell",
            "pulse_calibration",
            "functional_check",
            "observer_aa",
            "observer_ab",
            "warmup_traj",
            "power_interval",
            "baseline_drift",
            "memory_startup",
            "timing_resolution",
            "latency",
        )
        for idx, pkind in enumerate(non_fixture_kinds):
            task = {
                "task_id": f"nf_{idx:02d}_{pkind}",
                "experiment_kind": pkind,
                "phase": "pilot",
                "profile": "pilot",
                "mode": "15W",
                "variant": "default",
                "config_id": "cpk_Q3_full",
                "backend": "cpu1",
                "round": 1,
            }
            # Omit fixture_mode (default MUST be False!) and pass no bundle_dir / empty sysfs / missing proc
            rc, rep = jr.cmd_r2_pilot_collect(
                {
                    "work_dir": str(self.work),
                    "r2_id": R2_ID,
                    "pilot_id": "pilot_fail_closed",
                    "plan_id": "plan-pilot",
                    "mode": "15W",
                    "task": task,
                    "sysfs_root": str(empty_sysfs),
                    "proc_root": str(missing_proc),
                }
            )
            self.assertEqual(rc, 0)
            self.assertEqual(rep["status"], "FAIL", f"non-fixture pilot {pkind} MUST fail closed, got: {rep}")
            self.assertNotEqual(rep["measurement_exit"], 0, f"non-fixture pilot {pkind} exit must be non-zero")
            p_doc = json.loads((Path(rep["pilot_dir"]) / "pilot_result.json").read_text(encoding="utf-8"))
            self.assertFalse(p_doc["fixture_mode"])
            if pkind == "baseline_drift":
                self.assertNotIn("baseline_drift", p_doc)
                self.assertEqual(p_doc.get("error_code"), "E_MISSING_SYSFS")
            elif pkind == "timing_resolution":
                self.assertNotIn("timing_resolution", p_doc)
                self.assertEqual(p_doc.get("error_code"), "E_MISSING_BUNDLE_DIR")

    def test_verification_step_v3_v4_v5_non_fixture_fail_closed(self) -> None:
        empty_sysfs = self.tmp / "empty_sysfs_v"
        empty_sysfs.mkdir()

        # Formal + fixture_mode=True forbidden
        rc_forbid, rep_forbid = jr.cmd_r2_verification_step(
            {
                "work_dir": str(self.work),
                "step": "V4",
                "execution_env": "formal",
                "fixture_mode": True,
            }
        )
        self.assertEqual(rc_forbid, 2)
        self.assertEqual(rep_forbid["status"], "FAIL")
        self.assertTrue(any("E_FORMAL_FIXTURE_FORBIDDEN" in f for f in rep_forbid["failures"]))

        for step in ("V3", "V4", "V5"):
            rc, rep = jr.cmd_r2_verification_step(
                {
                    "work_dir": str(self.work),
                    "r2_id": R2_ID,
                    "plan_id": "plan-nf",
                    "verification_id": "verify_nf",
                    "mode": "15W",
                    "step": step,
                    "dependencies": DEPS,
                    "sysfs_root": str(empty_sysfs),
                }
            )
            self.assertEqual(rc, 0)
            self.assertEqual(rep["status"], "FAIL", f"non-fixture {step} without real bundle MUST fail closed: {rep}")
            self.assertTrue(rep["failures"], f"non-fixture {step} must record failure reasons")
            if step == "V4":
                self.assertTrue(all(d["status"] == "FAIL" for d in rep["dependencies"]))
                ev = json.loads(rep["evidence_payloads"]["raw/V4_evidence.json"])
                self.assertNotIn("continuous_verdict", ev)
                self.assertEqual(ev["fidelity_audit"]["error_code"], "E_MISSING_FIDELITY_EVIDENCE")

    def test_non_fixture_r2_latency_and_power_stage_abc_timing_and_non_negative_gap(self) -> None:
        # Lightweight pure-Python non-fixture direct_stages runner with real measurable Stage A, B, C sleeps
        def _busy_sleep_ms(ms: float) -> None:
            target = time.perf_counter_ns() + int(ms * 1_000_000)
            while time.perf_counter_ns() < target:
                pass

        cpu_ctx = {
            "mode": "direct_stages",
            "is_cuda": False,
            "fp32_info": {"api": pa.API_CPU_ONLY, "torch_num_threads": 1},
            "stage_a": lambda _p, k: (_busy_sleep_ms(1.5), k)[1],
            "stage_b": lambda fe: (_busy_sleep_ms(0.8), fe)[1],
            "stage_c": lambda inp: (_busy_sleep_ms(1.5), 3.0 + inp * 0.01)[1],
        }
        lat_cpu_dir = self.tmp / "nf_lat_cpu"
        res_cpu = jr._worker_r2_latency(
            {
                "attempt_dir": str(lat_cpu_dir),
                "kind": "run",
                "r2_id": R2_ID,
                "plan_id": "plan-timing",
                "backend": "cpu1",
                "observer": "off",
                "fixture_mode": False,
                "window_indices": [0, 1, 2],
                "_runner_ctx": cpu_ctx,
            }
        )
        self.assertEqual(res_cpu["status"], "PASS")
        with (lat_cpu_dir / "per_window.csv").open("r", encoding="utf-8", newline="") as f:
            rows_cpu = list(csv.DictReader(f))
        self.assertEqual(len(rows_cpu), 3)
        for row in rows_cpu:
            a_ms = float(row["stage_a_ms"])
            b_ms = float(row["stage_b_ms"])
            c_ms = float(row["stage_c_ms"])
            gap_ms = float(row["gap_ms"])
            wall_ms = float(row["wall_ms"])
            self.assertGreater(a_ms, 0.5, f"Stage A collapsed: {row}")
            self.assertGreater(b_ms, 0.3, f"Stage B collapsed: {row}")
            self.assertGreater(c_ms, 0.5, f"Stage C collapsed: {row}")
            self.assertGreaterEqual(gap_ms, 0.0, f"CPU gap_ms negative: {row}")
            self.assertAlmostEqual(a_ms + b_ms + c_ms + gap_ms, wall_ms, places=4)

        # CUDA split-B (H2D + D2H) + device-event Stage C path: gap_ms MUST be >= 0!
        def _cuda_forward(x: Any) -> tuple[Any, int]:
            t0 = time.perf_counter_ns()
            _busy_sleep_ms(1.5)
            t1 = time.perf_counter_ns()
            return x, max(1, (t1 - t0) - 50_000)

        cuda_ctx = {
            "mode": "direct_stages",
            "is_cuda": True,
            "fp32_info": {"api": pa.API_LEGACY},
            "stage_a": lambda _p, k: (_busy_sleep_ms(1.2), k)[1],
            "stage_b_h2d": lambda fe: (_busy_sleep_ms(0.6), fe)[1],
            "stage_c_cuda": _cuda_forward,
            "stage_b_d2h": lambda out: (_busy_sleep_ms(0.4), 3.5 + out * 0.01)[1],
        }
        lat_cuda_dir = self.tmp / "nf_lat_cuda"
        res_cuda = jr._worker_r2_latency(
            {
                "attempt_dir": str(lat_cuda_dir),
                "kind": "run",
                "r2_id": R2_ID,
                "plan_id": "plan-timing",
                "backend": "gpu_native",
                "observer": "off",
                "fixture_mode": False,
                "window_indices": [0, 1, 2],
                "_runner_ctx": cuda_ctx,
            }
        )
        self.assertEqual(res_cuda["status"], "PASS")
        with (lat_cuda_dir / "per_window.csv").open("r", encoding="utf-8", newline="") as f:
            rows_cuda = list(csv.DictReader(f))
        self.assertEqual(len(rows_cuda), 3)
        for row in rows_cuda:
            a_ms = float(row["stage_a_ms"])
            b_ms = float(row["stage_b_ms"])
            c_ms = float(row["stage_c_ms"])
            gap_ms = float(row["gap_ms"])
            wall_ms = float(row["wall_ms"])
            self.assertGreater(a_ms, 0.5, f"CUDA Stage A collapsed: {row}")
            self.assertGreater(b_ms, 0.5, f"CUDA Stage B collapsed: {row}")
            self.assertGreater(c_ms, 0.5, f"CUDA Stage C collapsed: {row}")
            self.assertGreaterEqual(gap_ms, 0.0, f"CUDA gap_ms negative: {row}")
            self.assertAlmostEqual(a_ms + b_ms + c_ms + gap_ms, wall_ms, places=4)

        # Direct integer-ns WindowTimer invariant check on CUDA path
        from scripts.remote_workflow.jetson_pack.measurement import timing_core as tcore

        t_direct = tcore.WindowTimer(capacity=2, stages=("A",), window_count=WINDOW_COUNT)
        jr._infer_one_window_timed(cuda_ctx, None, 0, t_direct)
        jr._infer_one_window_timed(cuda_ctx, None, 1, t_direct)
        tr_direct = t_direct.finalize()
        self.assertEqual(tr_direct.validate(expected_windows=2), [])
        st_ns = tr_direct.stage_ns()
        for i in range(2):
            self.assertGreater(st_ns["A"][i], 500_000)
            self.assertGreater(st_ns["B"][i], 500_000)
            self.assertGreater(st_ns["C"][i], 500_000)
            self.assertGreaterEqual(tr_direct.gap_ns()[i], 0)
            self.assertEqual(st_ns["A"][i] + st_ns["B"][i] + st_ns["C"][i] + tr_direct.gap_ns()[i], tr_direct.wall_ns()[i])

        # Power worker non-fixture timing path with synthetic sysfs and explicit measured idle baseline
        syn_sysfs = jr._create_synthetic_sysfs(self.tmp / "pwr_sysfs")
        ina_s = jr.read_ina3221_sample(jr.discover_ina3221_sensors(syn_sysfs))
        pwr_dir = self.tmp / "nf_pwr_cuda"
        res_pwr = jr._worker_r2_power(
            {
                "attempt_dir": str(pwr_dir),
                "kind": "run",
                "r2_id": R2_ID,
                "plan_id": "plan-timing",
                "backend": "gpu_native",
                "fixture_mode": False,
                "sysfs_root": str(syn_sysfs),
                "sustained_s": 0.1,
                "telemetry_interval_s": 0.05,
                "max_windows": 2,
                "idle_vdd_in_w": float(ina_s["VDD_IN_w"]),
                "_runner_ctx": cuda_ctx,
            }
        )
        self.assertEqual(res_pwr["status"], "PASS")
        with (pwr_dir / "per_window.csv").open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                self.assertGreaterEqual(float(row["gap_ms"]), 0.0, f"Power CUDA gap_ms negative: {row}")
                self.assertGreater(float(row["stage_c_ms"]), 0.5)

    def test_non_fixture_memory_startup_post_exit_recheck_never_fabricates_baselines(self) -> None:
        # 1. Non-fixture empty_shell with proc stat present, but missing meminfo & thermal zone -> FAIL CLOSED
        pid = os.getpid()
        proc_no_mem = jr._create_synthetic_proc_root(self.tmp / "proc_no_mem", pid)
        (proc_no_mem / "meminfo").unlink()
        empty_sysfs = self.tmp / "empty_sysfs_mem"
        empty_sysfs.mkdir()

        res_fail = jr._worker_memory_startup(
            {
                "out_dir": str(self.tmp / "mem_nf_fail"),
                "kind": "pilot",
                "r2_id": R2_ID,
                "plan_id": "plan-mem",
                "mode": "15W",
                "backend": "cpu1",
                "config_id": "empty_shell",
                "empty_shell": True,
                "post_exit_recheck": True,
                "fixture_mode": False,
                "proc_root": str(proc_no_mem),
                "sysfs_root": str(empty_sysfs),
            }
        )
        self.assertEqual(res_fail["status"], "FAIL")
        self.assertFalse(res_fail["post_exit_recovery"]["recovered"])
        self.assertEqual(res_fail["post_exit_recovery"]["error_code"], "E_MISSING_POST_EXIT_BASELINE")

        # 2. When real meminfo + real thermal zone ARE present -> reads real baselines and passes!
        proc_real = jr._create_synthetic_proc_root(self.tmp / "proc_real", pid)
        sysfs_real = jr._create_synthetic_sysfs(self.tmp / "sysfs_real", tj_mc=43200)
        res_ok = jr._worker_memory_startup(
            {
                "out_dir": str(self.tmp / "mem_nf_ok"),
                "kind": "pilot",
                "r2_id": R2_ID,
                "plan_id": "plan-mem",
                "mode": "15W",
                "backend": "cpu1",
                "config_id": "empty_shell",
                "empty_shell": True,
                "post_exit_recheck": True,
                "fixture_mode": False,
                "proc_root": str(proc_real),
                "sysfs_root": str(sysfs_real),
            }
        )
        self.assertEqual(res_ok["status"], "PASS")
        self.assertTrue(res_ok["post_exit_recovery"]["recovered"])
        self.assertEqual(res_ok["post_exit_recovery"]["temp_drift_c"], 0.0)


class Stage2SecondRemediationTests(unittest.TestCase):
    """Comprehensive tests for stage2-recheck Pilot executors, runner fixes, abort, and partial_units."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pilot_plan_doc = json.loads((PROJECT / "scripts/remote_workflow/jetson_pack/configs" / "pilot-plan.json").read_text(encoding="utf-8"))
        cls.pilot_tasks_15w = {
            t["task_id"]: t
            for t in ep.expand_tasks(cls.pilot_plan_doc, "15W", profile="pilot", include_conditional=True)
        }

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(os.path.realpath(self._tmp.name))
        self.work = self.tmp / "device_work"
        self.work.mkdir(parents=True)

    def _run_pilot_task(
        self,
        task: Mapping[str, Any],
        *,
        pilot_id: str = "pilot_recheck",
        fixture_mode: bool = True,
        virtual_clock: bool = True,
        extra_req: Mapping[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any], Path]:
        req: dict[str, Any] = {
            "work_dir": str(self.work),
            "r2_id": R2_ID,
            "pilot_id": pilot_id,
            "plan_id": str(self.pilot_plan_doc["plan_id"]),
            "mode": str(task.get("mode") or "15W"),
            "task": dict(task),
            "fixture_mode": fixture_mode,
            "virtual_clock": virtual_clock,
            **(dict(extra_req) if extra_req else {}),
        }
        rc, rep = jr.cmd_r2_pilot_collect(req)
        tdir = self.work / "pilot" / pilot_id / str(task["task_id"])
        return rc, rep, tdir

    def test_all_10_pilot_experiment_kinds_from_frozen_pilot_plan_validate_artifacts(self) -> None:
        """All 10 Pilot v2 experiment_kinds produce real typed raw artifacts validated by verification.artifacts."""
        selected_ids = [
            "15W__P0__hw_precheck__001",
            "15W__P0__empty_shell__cpu_shell__001",
            "15W__P0__empty_shell__gpu_shell__002",
            "15W__P0__empty_shell__trt_shell__003",
            "15W__P0__pulse_cal__cpu_128mib__001",
            "15W__P0__pulse_cal__gpu_256mib__002",
            "15W__P0__func_check__cpk_Q3_sparse__cpu1__001",
            "15W__P1__observer_aa__cpk_Q3_sparse__cpu1__rep1",
            "15W__P2__observer_ab__cpk_Q3_sparse__cpu1__r1_p1_AB",
            "15W__P2__warmup_traj__ld_Q3_full__gpu_native__r1",
            "15W__P2__power_interval__sust_200ms__cpk_Q3_sparse__cpu1__r1",
            "15W__P2__power_interval__replay1hz_50ms__cpk_Q3_sparse__cpu1__r1",
            "15W__P1__memory_startup__cpk_Q3_sparse__gpu_static__r1",
            "15W__P3__confirm_memory__bartlett_Q3_fixed__gpu_native__c1",
            "15W__P1__timing_resolution__cpk_Q3_full__cpu1__r1",
        ]
        seen_kinds: set[str] = set()
        for tid in selected_ids:
            task = self.pilot_tasks_15w[tid]
            seen_kinds.add(task["experiment_kind"])
            rc, rep, tdir = self._run_pilot_task(task)
            self.assertEqual(rc, 0, f"{tid} rc!=0: {rep}")
            self.assertEqual(rep["status"], "PASS", f"{tid} failed: {rep}")
            self.assertEqual(rep["measurement_exit"], 0)
            self.assertTrue(rep["effective_parameters"], f"{tid} missing effective_parameters")

            # Verify output_payloads match sha256s and contain zero cloned payloads across distinct outputs
            payloads = rep["output_payloads"]
            sha_map = rep["sha256s"]
            for fname in task["expected_outputs"]:
                self.assertIn(fname, payloads, f"{tid} missing {fname} in output_payloads")
                self.assertEqual(
                    ep.sha256_bytes(payloads[fname].encode("utf-8")),
                    sha_map[fname],
                    f"{tid} sha mismatch for {fname}",
                )
            exp_shas = [sha_map[fname] for fname in task["expected_outputs"]]
            self.assertEqual(
                len(exp_shas),
                len(set(exp_shas)),
                f"{tid} cloned identical bytes across distinct expected_outputs!",
            )

            # Independent full verification.artifacts validation (extension match, schema, recomputation, anti-cloning)
            val = ea.validate_task_artifacts(tdir, task)
            self.assertTrue(val["ok"], f"{tid} verification.artifacts validation failed: {val['errors']}")

        self.assertEqual(
            seen_kinds,
            {
                "hardware_precheck",
                "empty_shell",
                "pulse_calibration",
                "functional_check",
                "observer_aa",
                "observer_ab",
                "warmup_traj",
                "power_interval",
                "memory_startup",
                "timing_resolution",
            },
        )

    def test_observer_ab_honors_ab_vs_ba_execution_order_and_timestamps(self) -> None:
        t_ab = self.pilot_tasks_15w["15W__P2__observer_ab__cpk_Q3_sparse__cpu1__r1_p1_AB"]
        t_ba = self.pilot_tasks_15w["15W__P2__observer_ab__cpk_Q3_sparse__cpu1__r1_p2_BA"]

        rc_ab, rep_ab, dir_ab = self._run_pilot_task(t_ab, pilot_id="pilot_ab_order")
        self.assertEqual(rc_ab, 0)
        self.assertEqual(rep_ab["status"], "PASS", rep_ab)
        self.assertTrue(ea.validate_task_artifacts(dir_ab, t_ab)["ok"])

        with (dir_ab / "pair_A_per_window.csv").open("r", encoding="utf-8", newline="") as f:
            ab_a = list(csv.DictReader(f))
        with (dir_ab / "pair_B_per_window.csv").open("r", encoding="utf-8", newline="") as f:
            ab_b = list(csv.DictReader(f))
        ab_sum = json.loads((dir_ab / "pair_summary.json").read_text(encoding="utf-8"))
        exp_ab_n = int(t_ab["window_indices"]["count"])
        self.assertEqual(len(ab_a), exp_ab_n)
        self.assertEqual(len(ab_b), exp_ab_n)
        self.assertTrue(all(int(r["execution_slot"]) == 1 and r["observer"] == "off" for r in ab_a))
        self.assertTrue(all(int(r["execution_slot"]) == 2 and r["observer"] == "on" for r in ab_b))
        self.assertLessEqual(max(int(r["t_end_ns"]) for r in ab_a), min(int(r["t_begin_ns"]) for r in ab_b))
        self.assertEqual(ab_sum["execution_sequence"], ["A_off", "B_on"])
        self.assertEqual(ab_sum["order"], "AB")

        rc_ba, rep_ba, dir_ba = self._run_pilot_task(t_ba, pilot_id="pilot_ab_order")
        self.assertEqual(rc_ba, 0)
        self.assertEqual(rep_ba["status"], "PASS", rep_ba)
        self.assertTrue(ea.validate_task_artifacts(dir_ba, t_ba)["ok"])

        with (dir_ba / "pair_A_per_window.csv").open("r", encoding="utf-8", newline="") as f:
            ba_a = list(csv.DictReader(f))
        with (dir_ba / "pair_B_per_window.csv").open("r", encoding="utf-8", newline="") as f:
            ba_b = list(csv.DictReader(f))
        ba_sum = json.loads((dir_ba / "pair_summary.json").read_text(encoding="utf-8"))
        exp_ba_n = int(t_ba["window_indices"]["count"])
        self.assertEqual(len(ba_a), exp_ba_n)
        self.assertEqual(len(ba_b), exp_ba_n)
        self.assertTrue(all(int(r["execution_slot"]) == 1 and r["observer"] == "on" for r in ba_b))
        self.assertTrue(all(int(r["execution_slot"]) == 2 and r["observer"] == "off" for r in ba_a))
        self.assertLessEqual(max(int(r["t_end_ns"]) for r in ba_b), min(int(r["t_begin_ns"]) for r in ba_a))
        self.assertEqual(ba_sum["execution_sequence"], ["B_on", "A_off"])
        self.assertEqual(ba_sum["order"], "BA")

    def test_pulse_calibration_cpu_128mib_vs_gpu_256mib_and_rss_trace(self) -> None:
        t_cpu = self.pilot_tasks_15w["15W__P0__pulse_cal__cpu_128mib__001"]
        t_gpu = self.pilot_tasks_15w["15W__P0__pulse_cal__gpu_256mib__002"]

        rc_c, rep_c, dir_c = self._run_pilot_task(t_cpu, pilot_id="pilot_pulse")
        self.assertEqual(rc_c, 0)
        self.assertEqual(rep_c["status"], "PASS", rep_c)
        self.assertTrue(ea.validate_task_artifacts(dir_c, t_cpu)["ok"])
        cpu_doc = json.loads((dir_c / "cpu_pulse_calibration.json").read_text(encoding="utf-8"))
        self.assertEqual(cpu_doc["pulse_mib"], 128)
        self.assertEqual(cpu_doc["durations_ms"], [20, 50, 200])
        self.assertEqual(cpu_doc["repeats"], 3)
        self.assertEqual(cpu_doc["candidate_intervals_ms"], [10, 20, 50])
        self.assertEqual(len(cpu_doc["cpu_pulses"]), 27)
        self.assertIn(cpu_doc["selected_interval_ms"], [10, 20, 50])
        with (dir_c / "rss_trace.csv").open("r", encoding="utf-8", newline="") as f:
            self.assertGreater(len(list(csv.DictReader(f))), 0)

        rc_g, rep_g, dir_g = self._run_pilot_task(t_gpu, pilot_id="pilot_pulse")
        self.assertEqual(rc_g, 0)
        self.assertEqual(rep_g["status"], "PASS", rep_g)
        self.assertTrue(ea.validate_task_artifacts(dir_g, t_gpu)["ok"])
        gpu_doc = json.loads((dir_g / "gpu_pulse_calibration.json").read_text(encoding="utf-8"))
        self.assertEqual(gpu_doc["pulse_mib"], 256)
        self.assertEqual(gpu_doc["durations_ms"], [20, 50, 200])
        self.assertEqual(gpu_doc["repeats"], 3)
        self.assertEqual(len(gpu_doc["gpu_pulses"]), 9)
        self.assertGreater(gpu_doc["uma_rss_summary"]["n_rows"], 0)
        with (dir_g / "rss_trace.csv").open("r", encoding="utf-8", newline="") as f:
            self.assertGreater(len(list(csv.DictReader(f))), 0)

    def test_power_interval_sustained_replay1hz_legal_skip_missing_idle_and_cooldown_pause(self) -> None:
        # 1. Missing idle baseline in _worker_r2_power MUST fail closed (no silent 5.0 W fallback!)
        with self.assertRaises(ValueError) as ctx_idle:
            jr._worker_r2_power(
                {
                    "attempt_dir": str(self.tmp / "pwr_no_idle"),
                    "kind": "run",
                    "r2_id": R2_ID,
                    "plan_id": "plan-pwr",
                    "backend": "cpu4",
                    "fixture_mode": True,
                    "sustained_s": 0.1,
                    "telemetry_interval_s": 0.05,
                    "max_windows": 2,
                }
            )
        self.assertIn("E_MISSING_IDLE_BASELINE", str(ctx_idle.exception))

        # 2. 1 Hz replay dual-proof LEGAL_SKIP (sustained >= 1000 ms AND 10-window fast-check >= 1000 ms)
        t_rep = self.pilot_tasks_15w["15W__P2__power_interval__replay1hz_50ms__cpk_Q3_sparse__cpu1__r1"]
        rc_sk, rep_sk, dir_sk = self._run_pilot_task(
            t_rep,
            pilot_id="pilot_power_skip",
            extra_req={"sustained_mean_ms": 1250.0, "fast_check_10win_mean_ms": 1150.0},
        )
        self.assertEqual(rc_sk, 0)
        self.assertEqual(rep_sk["status"], "LEGAL_SKIP", rep_sk)
        self.assertEqual(rep_sk["measurement_exit"], 0)
        self.assertTrue(isinstance(rep_sk["legal_skip_reason"], str) and len(rep_sk["legal_skip_reason"]) > 10)
        with (dir_sk / "replay_1hz_windows.csv").open("r", encoding="utf-8", newline="") as f:
            self.assertEqual(list(csv.DictReader(f)), [])  # header-only CSV
        val_sk = ea.validate_task_artifacts(dir_sk, t_rep, legal_skip=True)
        self.assertTrue(val_sk["ok"], f"LEGAL_SKIP validation failed: {val_sk['errors']}")

        # 3. Cooldown > 120 s MUST pause with status="PAUSED_COOLDOWN" and write cooldown.csv
        t_sust = self.pilot_tasks_15w["15W__P2__power_interval__sust_200ms__cpk_Q3_sparse__cpu1__r1"]
        hot_sysfs = jr._create_synthetic_sysfs(self.tmp / "sysfs_cd", mode="15W", tj_mc=41500)
        with mock.patch.object(jr, "read_tj_c", return_value=85.0):
            rc_cd, rep_cd, dir_cd = self._run_pilot_task(
                t_sust,
                pilot_id="pilot_power_cd",
                extra_req={"sysfs_root": str(hot_sysfs)},
            )
        self.assertEqual(rc_cd, 0)
        self.assertEqual(rep_cd["status"], "PAUSED_COOLDOWN", rep_cd)
        self.assertTrue(rep_cd["cooldown_exceeded"])
        self.assertGreater(float(rep_cd["cooldown_s"]), 120.0)
        self.assertTrue((dir_cd / "cooldown.csv").is_file())
        with (dir_cd / "cooldown.csv").open("r", encoding="utf-8", newline="") as f:
            self.assertGreater(len(list(csv.DictReader(f))), 120)

    def test_memory_startup_parent_sampler_gpu_device_fields_bartlett_post_exit_and_slim_deploy(self) -> None:
        # 1. GPU memory_startup: parent external sampler (n_rows > 0, child_pid != parent) & canonical GPU device_fields
        t_gpu = self.pilot_tasks_15w["15W__P1__memory_startup__cpk_Q3_sparse__gpu_static__r1"]
        rc_g, rep_g, dir_g = self._run_pilot_task(t_gpu, pilot_id="pilot_mem")
        self.assertEqual(rc_g, 0)
        self.assertEqual(rep_g["status"], "PASS", rep_g)
        self.assertTrue(ea.validate_task_artifacts(dir_g, t_gpu)["ok"])
        row_g = json.loads((dir_g / "memory_startup_row.json").read_text(encoding="utf-8"))
        self.assertNotEqual(int(row_g["pid"]), os.getpid())
        self.assertGreater(int(row_g["n_rows"]), 0)
        self.assertIn("torch_cuda_allocated_peak", row_g["device_fields"])
        self.assertIn("torch_cuda_reserved_peak", row_g["device_fields"])
        self.assertIn("trt_context_requested", row_g["device_fields"])
        self.assertIsNotNone(row_g["device_fields"]["torch_cuda_allocated_peak"])

        # 2. Bartlett Pilot distinguishes host drift from a mandatory recovery pause.
        t_bart = self.pilot_tasks_15w["15W__P3__confirm_memory__bartlett_Q3_fixed__gpu_native__c1"]
        base_pre = {"mem_available_bytes": 8 * 1024**3, "swap_free_bytes": 4 * 1024**3, "tj_c": 42.0}
        with mock.patch.object(jr, "_read_system_recovery_baseline", side_effect=[base_pre, base_pre]):
            rc_b, rep_b, dir_b = self._run_pilot_task(t_bart, pilot_id="pilot_mem")
        self.assertEqual(rc_b, 0)
        self.assertEqual(rep_b["status"], "PASS", rep_b)
        self.assertTrue(ea.validate_task_artifacts(dir_b, t_bart)["ok"])
        rec_b = json.loads((dir_b / "post_exit_recovery.json").read_text(encoding="utf-8"))
        self.assertTrue(rec_b["measured_after_child_exit"])
        self.assertEqual(rec_b["child_exit_code"], 0)
        self.assertTrue(rec_b["recovered"])

        base_post_drift = {"mem_available_bytes": 8 * 1024**3 - 256 * 1024**2, "swap_free_bytes": 4 * 1024**3, "tj_c": 42.0}
        with mock.patch.object(jr, "_read_system_recovery_baseline", side_effect=[base_pre, base_post_drift]):
            rc_bd, rep_bd, drift_dir = self._run_pilot_task(t_bart, pilot_id="pilot_mem_drift")
        self.assertEqual(rc_bd, 0)
        self.assertEqual(rep_bd["status"], "PASS", rep_bd)
        self.assertFalse(rep_bd["post_exit_recovery"]["recovered"])
        self.assertFalse(rep_bd["post_exit_recovery"]["pause_next_round"])
        self.assertEqual(rep_bd["post_exit_recovery"]["details"]["warning_codes"], ["MEM_AVAILABLE_DROP"])
        self.assertTrue(ea.validate_task_artifacts(drift_dir, t_bart)["ok"])
        hot = dict(base_post_drift, tj_c=46.0)
        with mock.patch.object(jr, "_read_system_recovery_baseline", side_effect=[base_pre, hot]):
            _, blocked, _ = self._run_pilot_task(t_bart, pilot_id="pilot_mem_hot")
        self.assertEqual(blocked["status"], "PAUSED_RECOVERY", blocked)
        self.assertTrue(blocked["post_exit_recovery"]["pause_next_round"])

        # 3. slim_deploy MUST fail closed without slim payload in non-fixture mode (even with valid bundle!),
        # and PASS with real slim payload
        syn_proc_slim = jr._create_synthetic_proc_root(self.tmp / "proc_slim_missing", os.getpid())
        slim_bdir = self.tmp / "bundle_no_slim"
        (slim_bdir / "supplementary").mkdir(parents=True, exist_ok=True)
        (slim_bdir / "supplementary" / "s5_pressure_3598_4306_f64.npy").write_bytes(b"fake-npy")
        (slim_bdir / "supplementary" / "topic11-asset-plan.csv").write_text(
            (PROJECT / "scripts/remote_workflow/jetson_pack/configs/asset-plan.csv").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        with self.assertRaises(FileNotFoundError) as ctx_slim:
            jr._worker_memory_startup(
                {
                    "out_dir": str(self.tmp / "slim_missing"),
                    "kind": "pilot",
                    "r2_id": R2_ID,
                    "plan_id": "plan-slim",
                    "mode": "15W",
                    "backend": "cpu4",
                    "config_id": "cpk_Q3_sparse",
                    "loader_variant": "slim_deploy",
                    "fixture_mode": False,
                    "proc_root": str(syn_proc_slim),
                    "bundle_dir": str(slim_bdir),
                    "config_row": {"config_id": "cpk_Q3_sparse"},
                }
            )
        self.assertIn("E_MISSING_SLIM_PAYLOAD", str(ctx_slim.exception))

        # Export a real deploy_loader-verified slim payload JSON and run slim_deploy Pilot task
        slim_file = self.tmp / "cpk_Q3_sparse_slim.json"
        fake_ckpt = {
            "model_state": {
                "encoder.weight": dl.BytesTensor(shape=(4,), dtype="float32", raw_bytes=b"\x01\x02\x03\x04" * 4),
                "proto_bank": dl.BytesTensor(shape=(4,), dtype="float32", raw_bytes=b"\x05\x06\x07\x08" * 4),
                "bn.num_batches_tracked": dl.BytesTensor(shape=(), dtype="int64", raw_bytes=b"\x00" * 8),
            },
            "optimizer_state_dict": {"state": {}},
            "input_signature": {"freq_hz": [49.0, 64.0], "depths_m": [94.125]},
            "config_id": "cpk_Q3_sparse",
        }
        dl.export_slim_payload(fake_ckpt, slim_file, config_row={"config_id": "cpk_Q3_sparse"})
        t_slim = self.pilot_tasks_15w["15W__P3__cond_slim_loader_mem__cpk_Q3_sparse__cpu4__r2"]
        rc_sl, rep_sl, dir_sl = self._run_pilot_task(
            t_slim,
            pilot_id="pilot_mem_slim",
            extra_req={"slim_payload_path": str(slim_file)},
        )
        self.assertEqual(rc_sl, 0)
        self.assertEqual(rep_sl["status"], "PASS", rep_sl)
        self.assertTrue(ea.validate_task_artifacts(dir_sl, t_slim)["ok"])
        sm_chk = json.loads((dir_sl / "slim_manifest_check.json").read_text(encoding="utf-8"))
        self.assertEqual(sm_chk["status"], "PASS")
        self.assertEqual(sm_chk["manifest_comparison"], "PASS")
        self.assertTrue(sm_chk["manifest_detail"]["PASS"])

    def test_run_abort_wire_command_identity_verification_and_partial_units_fetch(self) -> None:
        # 1. Dispatch a slow detached worker so we can test run-abort identity check + real PGID termination
        job_id = "job-abort-001"
        keys = [
            ["15W", 1, "latency", "cpu1", f"cfg_{i}"]
            for i in range(4)
        ]
        rc_d, d_rep, _ = _invoke_runner_subprocess(
            "run-dispatch",
            {
                "work_dir": str(self.work),
                "r2_id": R2_ID,
                "plan_id": "plan-abort",
                "run_id": "run-abort",
                "job_id": job_id,
                "mode": "15W",
                "keys": keys,
                "fixture_mode": True,
                "fixture_delay_s": 0.6,
            },
            work_dir=self.work,
        )
        self.assertEqual(rc_d, 0, d_rep)
        worker_pid = int(d_rep["pid"])

        # Wrong boot_id MUST refuse to kill the live worker!
        rc_bad, ab_bad, _ = _invoke_runner_subprocess(
            "run-abort",
            {
                "work_dir": str(self.work),
                "job_id": job_id,
                "pid": worker_pid,
                "pgid": d_rep["pgid"],
                "start_ticks": d_rep["start_ticks"],
                "start_identity": d_rep["start_identity"],
                "boot_id": "WRONG-BOOT-ID-0000",
            },
            work_dir=self.work,
        )
        self.assertEqual(rc_bad, 0)
        self.assertFalse(ab_bad["aborted"])
        self.assertEqual(ab_bad["terminated_pids"], [])

        # Real matching (pid, pgid, start_ticks, boot_id) MUST terminate worker & mark INTERRUPTED!
        rc_ok, ab_ok, _ = _invoke_runner_subprocess(
            "run-abort",
            {
                "work_dir": str(self.work),
                "job_id": job_id,
                "pid": worker_pid,
                "pgid": d_rep["pgid"],
                "start_ticks": d_rep["start_ticks"],
                "start_identity": d_rep["start_identity"],
                "boot_id": d_rep["boot_id"],
            },
            work_dir=self.work,
        )
        self.assertEqual(rc_ok, 0, ab_ok)
        self.assertTrue(ab_ok["aborted"])
        self.assertIn(worker_pid, ab_ok["terminated_pids"])
        self.assertEqual(ab_ok["state"], "INTERRUPTED")

        # Confirm worker is dead and lock is no longer live
        rc_st, st_after, _ = _invoke_runner_subprocess(
            "run-status", {"work_dir": str(self.work), "job_id": job_id}, work_dir=self.work
        )
        self.assertEqual(rc_st, 0)
        self.assertFalse(st_after["alive"])
        self.assertFalse(st_after["lock_live"])

        # 2. run-fetch scope="partial_units" recovers verified completed unit markers even when results.json is absent!
        crash_job = "job-crash-partial"
        crash_dir = self.work / "runs" / crash_job
        units_root = crash_dir / "units"
        good_keys = [
            ["15W", 1, "latency", "cpu1", "cpk_Q3_full"],
            ["15W", 1, "latency", "cpu4", "cpk_Q3_full"],
        ]
        for k in good_keys:
            kn = ep.key_name(k)
            att_d = units_root / kn / "attempt_1"
            (att_d / "raw").mkdir(parents=True, exist_ok=True)
            (att_d / "raw" / "per_window.csv").write_text("seq_idx,wall_ms\n0,1.2\n", encoding="utf-8")
            res_payload = {"key": k, "status": "PASS", "mean_wall_ms": 1.2}
            entry = {
                "key": k,
                "status": "PASS",
                "valid": True,
                "attempt": 1,
                "result": res_payload,
                "result_sha256": ep.canonical_sha256(res_payload),
            }
            ep.atomic_write_json(att_d / "result.json", entry)
            ep.atomic_write_json(
                units_root / kn / f"{kn}.done.json",
                {
                    "schema": ep.DONE_SCHEMA,
                    "key": k,
                    "key_name": kn,
                    "valid": True,
                    "attempt": 1,
                    "attempt_dir": "attempt_1",
                    "result_file_sha256": jr.sha256_file(att_d / "result.json"),
                    "result_sha256": entry["result_sha256"],
                },
            )
        # Add a tampered 3rd unit whose result.json SHA does not match done marker -> MUST be skipped
        bad_k = ["15W", 1, "latency", "gpu_native", "cpk_Q3_full"]
        bad_kn = ep.key_name(bad_k)
        bad_att = units_root / bad_kn / "attempt_1"
        bad_att.mkdir(parents=True, exist_ok=True)
        ep.atomic_write_json(bad_att / "result.json", {"key": bad_k, "result": {}, "result_sha256": "0" * 64})
        ep.atomic_write_json(
            units_root / bad_kn / f"{bad_kn}.done.json",
            {
                "schema": ep.DONE_SCHEMA,
                "key": bad_k,
                "key_name": bad_kn,
                "valid": True,
                "attempt": 1,
                "attempt_dir": "attempt_1",
                "result_file_sha256": "f" * 64,
                "result_sha256": "0" * 64,
            },
        )

        # scope="results" MUST fail with E_RESULTS_NOT_FOUND
        rc_r, rep_r, _ = _invoke_runner_subprocess(
            "run-fetch", {"work_dir": str(self.work), "job_id": crash_job, "scope": "results"}, work_dir=self.work
        )
        self.assertEqual(rc_r, 2)
        self.assertEqual(rep_r["error_code"], "E_RESULTS_NOT_FOUND")

        # scope="partial_units" MUST return exactly the 2 verified entries + partial=True + unit_artifacts!
        rc_pu, rep_pu, _ = _invoke_runner_subprocess(
            "run-fetch", {"work_dir": str(self.work), "job_id": crash_job, "scope": "partial_units"}, work_dir=self.work
        )
        self.assertEqual(rc_pu, 0, rep_pu)
        self.assertTrue(rep_pu["partial"])
        self.assertEqual(rep_pu["scope"], "partial_units")
        self.assertEqual(len(rep_pu["entries"]), 2)
        self.assertEqual(sorted(rep_pu["unit_artifacts"].keys()), sorted(ep.key_name(k) for k in good_keys))

    def test_v5_isolated_subprocesses_and_v7_disk_only_manifest_rejects_poisoned_local(self) -> None:
        vid = "verify_recheck_v5_v7"
        # Run V1..V6 first so real evidence files exist on Jetson disk
        for step in ("V1", "V2", "V3", "V4", "V5", "V6"):
            rc, rep = jr.cmd_r2_verification_step(
                {
                    "work_dir": str(self.work),
                    "r2_id": R2_ID,
                    "plan_id": "plan-v57",
                    "mode": "15W",
                    "step": step,
                    "verification_id": vid,
                    "fixture_mode": True,
                    "mock_probe": {"mode": "15W", "cuda_sm_count": 8},
                }
            )
            self.assertEqual(rc, 0, f"{step} rc!=0: {rep}")
            self.assertEqual(rep["status"], "PASS", f"{step} failed: {rep}")
            if step == "V5":
                pids = rep["detail"]["isolated_worker_pids"]
                self.assertIsInstance(pids["latency"], int)
                self.assertIsInstance(pids["power"], int)
                self.assertIsInstance(pids["pulse"], int)
                # Every V5 sub-check ran in its own isolated child process distinct from parent & each other!
                self.assertNotEqual(pids["latency"], os.getpid())
                self.assertNotEqual(pids["power"], os.getpid())
                self.assertNotEqual(pids["pulse"], os.getpid())
                self.assertEqual(len({pids["latency"], pids["power"], pids["pulse"]}), 3)

        # V7 with a poisoned local_manifest containing a fake file MUST ignore local_manifest completely!
        poisoned_local = {
            "raw/FAKE_INJECTED_FROM_MAC.json": {"sha256": "a" * 64, "size": 999},
            "raw/V1_evidence.json": {"sha256": "0" * 64, "size": 1},
        }
        rc7, rep7 = jr.cmd_r2_verification_step(
            {
                "work_dir": str(self.work),
                "r2_id": R2_ID,
                "plan_id": "plan-v57",
                "mode": "15W",
                "step": "V7",
                "verification_id": vid,
                "fixture_mode": True,
                "local_manifest": poisoned_local,
            }
        )
        self.assertEqual(rc7, 0)
        self.assertEqual(rep7["status"], "PASS", rep7)
        jm = rep7["manifests"]["jetson"]
        self.assertNotIn("raw/FAKE_INJECTED_FROM_MAC.json", jm)
        self.assertEqual(sorted(jm.keys()), [f"raw/V{i}_evidence.json" for i in range(1, 7)])
        self.assertEqual(ep.three_end_verify(poisoned_local, poisoned_local, jm)["status"], "FAIL")

    @mock.patch.object(jr, "_probe_cuda_sm_count_subprocess", return_value={"cuda_sm_count": 4})
    def test_local_subprocess_device_defaults_non_fixture_strict_unit_kind_and_probe_live_digests(self, _sm) -> None:
        # 1. LocalSubprocessRunnerDevice defaults to fixture_mode=False and NEVER rewrites formal -> simulation!
        dev_nf = LocalSubprocessRunnerDevice(self.work, r2_id=R2_ID)
        self.assertFalse(dev_nf.fixture_mode)
        self.assertFalse(dev_nf.is_simulated)
        # Explicit fixture_mode=True under execution_env="formal" MUST be rejected (no silent rewrite!)
        dev_fix = LocalSubprocessRunnerDevice(self.work, r2_id=R2_ID, fixture_mode=True)
        with self.assertRaises(ed.DeviceError) as ctx_f:
            dev_fix.dispatch_run({"job_id": "job-formal-reject", "execution_env": "formal", "keys": []})
        self.assertIn("E_FORMAL_FIXTURE_FORBIDDEN", str(ctx_f.exception))

        # 2. _worker_r2_run rejects unknown u_kind with E_UNKNOWN_UNIT_KIND instead of routing to power!
        bdir = self.tmp / "bundle_live"
        (bdir / "supplementary").mkdir(parents=True, exist_ok=True)
        (bdir / "supplementary" / "s5_pressure_3598_4306_f64.npy").write_bytes(b"fake-npy-for-digest")
        (bdir / "supplementary" / "topic11-asset-plan.csv").write_text(
            (PROJECT / "scripts/remote_workflow/jetson_pack/configs/asset-plan.csv").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (bdir / "weights").mkdir(parents=True, exist_ok=True)
        (bdir / "weights" / "cpk.pt").write_bytes(b"weights-bytes")
        (bdir / "references").mkdir(parents=True, exist_ok=True)
        (bdir / "references" / "ref.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        eng_dir = self.tmp / "engines_live"
        eng_dir.mkdir(parents=True, exist_ok=True)
        (eng_dir / "cpk_Q3_full_fp32.engine").write_bytes(b"trt-engine-bytes")

        run_out = jr._worker_r2_run(
            {
                "work_dir": str(self.work),
                "job_id": "job-unknown-kind",
                "mode": "15W",
                "r2_id": R2_ID,
                "plan_id": "plan-uk",
                "execution_env": "formal",
                "fixture_mode": False,
                "bundle_dir": str(bdir),
                "keys": [["15W", 1, "bogus_measurement_kind", "cpu1", "cpk_Q3_full"]],
            }
        )
        self.assertEqual(run_out["state"], "FAILED")
        res_doc = json.loads((self.work / "runs" / "job-unknown-kind" / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(res_doc["entries"][0]["invalid_reason"], "E_UNKNOWN_UNIT_KIND")

        # 3. Non-fixture cmd_r2_probe computes real live observed_digests across all board categories!
        syn_sysfs = jr._create_synthetic_sysfs(self.tmp / "probe_sysfs", mode="15W")
        etc_c, var_c = jr._create_synthetic_nvpmodel_conf(self.tmp / "probe_nvp", mode="15W")
        rc_p, rep_p = jr.cmd_r2_probe(
            {
                "work_dir": str(self.work),
                "r2_id": R2_ID,
                "mode": "15W",
                "plan_id": "plan-probe-live",
                "fixture_mode": False,
                "sysfs_root": str(syn_sysfs),
                "etc_nvpmodel_conf": str(etc_c),
                "var_conf_file_path": str(var_c),
                "nvpmodel_query_output": "NV Power Mode: 15W\n2\n",
                "project_root": str(PROJECT),
                "bundle_dir": str(bdir),
                "engines_dir": str(eng_dir),
            }
        )
        self.assertEqual(rc_p, 0)
        self.assertEqual(rep_p["status"], "PASS", rep_p)
        obs = rep_p["observed_digests"]
        for cat in ("code", "device", "runtime", "inputs", "weights", "references", "engines", "engine"):
            self.assertIn(cat, obs, f"missing live observed_digest category {cat!r}: {obs}")
        self.assertEqual(obs["engines"], obs["engine"])


if __name__ == "__main__":
    unittest.main()
