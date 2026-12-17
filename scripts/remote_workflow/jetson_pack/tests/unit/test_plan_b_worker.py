"""Offline evidence and hand-off checks. Never start a device worker."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts.remote_workflow.jetson_pack.benchmark import plan_b_memory as bm
from scripts.remote_workflow.jetson_pack.benchmark import plan_b_verification as bv
from scripts.remote_workflow.jetson_pack.benchmark import runner as jr
from scripts.remote_workflow.jetson_pack.dispatch import plan as ep


def threads(gpu=False):
    return dict(intra=1, inter=1, cuda_visible=gpu, cuda_visible_devices=None if gpu else "",
                thread_env=dict.fromkeys(bv.THREAD_VARS, "1"), library_threads={"blas": 1},
                autocast=False, torch_version="test")


def capture(backend="cpu1"):
    gpu = backend.startswith("trt")
    info = dict(process_identity=dict(pid=11, start_ticks=42, boot_id="b"), loaded_backends=[backend],
                single_backend_enforced=True, threads_actual=threads(gpu), frontend="q3_scm",
                runtime_alive_at_pre_exit=gpu)
    child = dict(status="PASS", backend=backend, precision_info=info)
    rows = [dict(pid=11, start_ticks=42, pid_ok=True, proc_gone=False, t_mono_ns=i*20_000_000,
                 vm_rss_bytes=1234567, read_ns=200000, final_read=i == 660) for i in range(1, 661)]
    events = []

    def emit(ms, name, **detail):
        ns = ms * 1_000_000
        if name in ("first_window_end", "x_predict_end"):
            detail.update(sync="cuda" if gpu else "cpu", counter_start_ns=ns-1_000_000, counter_end_ns=ns-1)
        events.append(dict(t_mono_ns=ns, pid=11, phase=name, detail=detail))

    emit(1, "process_start")
    emit(2, "interpreter_ready")
    emit(5, "framework_import")
    emit(80, "x_load_start")
    emit(100, "ready_for_input")
    emit(110, "x_cold_reset", window_idx=300, snapshots=17)
    emit(120, "first_window_start", window_idx=300)
    emit(130, "first_window_end", window_idx=300)
    emit(140, "x_warmup_start")
    emit(2200, "x_warmup_end", windows=10)
    emit(2250, "x_reset")
    emit(2260, "x_steady_seed", window_idx=300)
    emit(2300, "steady_start")
    for i in range(1, 50):
        emit(2300+i*15, "x_predict_start", seq_idx=i, window_idx=300+i)
        emit(2310+i*15, "x_predict_end", seq_idx=i, window_idx=300+i)
    emit(3100, "x_active_end")
    emit(13190, "pre_exit")
    return child, rows, events, 11, 42, backend


class WorkerContract(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name).resolve()
        pilot = Path(__file__).resolve().parents[2] / "configs/pilot-plan-b-v01.json"
        self.tasks = json.loads(pilot.read_bytes())["task_manifest"]["tasks"][-4:]
        self.req = dict(verification_id="v01", r2_id="r2", mode="15W", plan_id="pid",
                        execution_env="formal", step="V5", plan=dict(
                            plan_id="pid", branch=bm.BRANCH, kind="formal", power_exclusion="off"))

    def test_pid_ticks_missing_trace_exit_and_timing(self):
        for route in ("cpu1", "trt_accel"):
            bm.check_capture(*capture(route))
        for change in (
            lambda c, r, e: r[10].update(pid=12),
            lambda c, r, e: r[10].update(start_ticks=43),
            lambda c, r, e: r.clear(),
            lambda c, r, e: r[-1].update(final_read=False),
            lambda c, r, e: r[3].update(t_mono_ns=300),
            lambda c, r, e: c.update(status="FAILED"),
            lambda c, r, e: c["precision_info"].update(loaded_backends=["cpu1","trt_accel"]),
            lambda c, r, e: e.pop(5),
            lambda c, r, e: e.pop(11),
            lambda c, r, e: e.pop(13),
            lambda c, r, e: e[7]["detail"].update(sync="cuda"),
            lambda c, r, e: e[-3]["detail"].update(counter_start_ns=0),
        ):
            args = capture()
            change(*args[:3])
            with self.assertRaises(ValueError):
                bm.check_capture(*args)

    def test_both_shells_check_live_stack_and_threads(self):
        for backend in ("cpu_shell", "trt_shell"):
            args = capture(backend)
            bm.check_capture(*args, shell=True)
            args[0]["precision_info"]["threads_actual"].update(intra=4)
            with self.assertRaises(ValueError):
                bm.check_capture(*args, shell=True)
            args = capture(backend)
            args[0]["precision_info"]["threads_actual"].update(cuda_visible=backend == "cpu_shell")
            with self.assertRaises(ValueError):
                bm.check_capture(*args, shell=True)

    def test_shell_must_match_service_inter_and_stack(self):
        service = dict(threads_actual=threads(True), service_stack={"device": "cuda", "tensorrt_version": "10"})
        control = dict(status="PASS", backend="trt_shell", loader_variant="trt_host", precision_info=service)
        task = self.tasks[1]
        bm.match_control(service, control, task)
        for diff in (dict(threads_actual=dict(threads(True), inter=4)), dict(service_stack={"device": "cpu"})):
            with self.assertRaises(ValueError):
                bm.match_control(dict(service, **diff), control, task)
        with self.assertRaises(ValueError):
            bm.shell_observation([10, 10 + 7*2**20], "cpu1")

    def test_v4_prediction_identity_and_every_index(self):
        task = self.tasks[0]
        root = self.root / "results/verification/v01"
        path = root / "steps/V4/V4_evidence.json"
        path.parent.mkdir(parents=True)
        rel = "raw/fidelity/cpk_Q3_full__cpu1.csv"
        ref = root / rel
        ref.parent.mkdir(parents=True)
        ref.write_text("window_idx,pred_range_km\n" + "".join(f"{i},{i/100}\n" for i in range(700)))
        info = dict(asset_identity=dict(weight_sha256="W", config_id=task["config_id"], backend="cpu1"),
                    threads_actual=threads())
        dep = dict(config_id=task["config_id"], backend="cpu1", prediction_file=rel,
                   prediction_sha256=jr.sha256_file(ref), status="PASS", **info)
        ep.atomic_write_json(path, dict(self.req, step="V4", dependencies=[dep]))
        state = self.root / "records/verification/v01/steps/V4/job_state.json"
        state.parent.mkdir(parents=True)
        ep.atomic_write_json(state, dict(outputs={path.name: jr.sha256_file(path)}, verdict="PASS", exit_code=0))
        pred = [dict(seq_idx=i, window_idx=300+i, config_id=task["config_id"], backend="cpu1",
                     loader_variant="legacy_checkpoint", is_finite=1, pred_range_km=(300+i)/100) for i in range(50)]

        def check():
            return bm.verify_predictions(self.req, root, task, dict(precision_info=info), pred)

        self.assertEqual(check(), dep["prediction_sha256"])
        orig = pred[49]
        for diff in (dict(backend="trt_accel"), dict(window_idx=300), dict(pred_range_km=3.490002)):
            pred[49] = dict(orig, **diff)
            with self.assertRaises(ValueError):
                check()
        pred[49] = orig
        info["asset_identity"]["weight_sha256"] = "other"
        with self.assertRaises(ValueError):
            check()
        info["asset_identity"]["weight_sha256"] = "W"
        ref.write_text("changed")
        with self.assertRaises(ValueError):
            check()

    def test_v5_four_paths_no_power(self):
        called = []

        def execute(req, **kwargs):
            t = kwargs["task"]
            called.append((t["config_id"], t["backend"]))
            return dict(status="PASS", artifacts={
                "rss_trace.csv": "pid,rss\n11,900\n", "phase_events.jsonl": '{"phase":"pre_exit"}\n',
                "memory_startup_row.json": dict(precision_info=dict(threads_actual=threads(), asset_identity={})),
                "prediction_check.csv": "window_idx,pred\n300,3\n",
                "post_exit_recovery.json": dict(status="PASS")})

        def run():
            doc, raw = {"idle_baseline": {"mean_tj_c": 40}}, {}
            jr._plan_b_v5(self.req, self.root, self.root, jr.time.monotonic()+3000, doc, raw)
            return doc, raw

        with mock.patch.object(ep, "validate_plan", return_value=self.req["plan"]), \
             mock.patch.object(ep, "expand_tasks", return_value=self.tasks*3), \
             mock.patch.object(jr.pe, "execute_memory_startup", side_effect=execute), \
             mock.patch.object(bm, "cooldown", return_value={"elapsed_s": 30}) as cool:
            self.req["virtual_clock"] = True
            with self.assertRaises(ValueError):
                run()
            self.req.pop("virtual_clock")
            doc, raw = run()
            self.assertEqual(called, bm.ROUTES)
            self.assertEqual((len(doc["memory"]), len(raw), cool.call_count), (4, 24, 4))
            self.assertEqual(doc["power_exclusion"], "off")

    def test_reject_slim_cpu4_and_missing_prediction(self):
        for task in self.tasks:
            bm.check_task(task)
            for diff in (dict(loader="slim_deploy"), dict(backend="cpu4"),
                         dict(expected_outputs=list(bm.REQUIRED - {"prediction_check.csv"}))):
                with self.assertRaises(ValueError):
                    bm.check_task(dict(task, **diff))
        with self.assertRaises(ValueError):
            jr._finish_memory(self.root, bm.REQUIRED - {"prediction_check.csv"}, {}, 0)

    def test_cooldown_minimum_and_120s_stop(self):
        with mock.patch.object(bm, "_temperature", return_value=lambda: 43), \
             mock.patch.object(bm.time, "monotonic_ns", side_effect=[0, 29*10**9, 30*10**9]), \
             mock.patch.object(bm.time, "sleep"):
            self.assertEqual(bm.cooldown({"mean_tj_c": 40})["elapsed_s"], 30)
        with mock.patch.object(bm, "_temperature", return_value=lambda: 44), \
             mock.patch.object(bm.time, "monotonic_ns", side_effect=[0, 30*10**9, 120*10**9]), \
             mock.patch.object(bm.time, "sleep"):
            with self.assertRaises(TimeoutError):
                bm.cooldown({"mean_tj_c": 40})

    def _segment(self, code, elapsed, live=False, locked=False, actual=None):
        req = dict(self.req, job_id="run-15W-seg001", run_id="run", keys=[["k1"], ["k2"]],
                   remaining_budget_s=4200, credential="c", freeze_manifest={}, tasks=self.tasks)
        job = jr._result_dir(self.root, "runs", req["job_id"])
        job.mkdir(parents=True, exist_ok=True)
        path = jr._state_file(self.root, job)
        entries = [dict(key=["k1"], status="PASS", valid=True, result={}, result_sha256=ep.canonical_sha256({}))]
        sealed = ep.canonical_sha256(entries)
        ep.atomic_write_json(job/"results.json", dict(measurement_exit=code, job_id=req["job_id"],
                             stop_reason=ep.PAUSE_REASON, entries=entries, sealed_sha256=sealed))
        ep.atomic_write_json(job/"manifest.json", dict(files={"results.json": {}}, sealed_sha256=sealed))
        (job/"worker.log").write_text("shutdown")
        ep.atomic_write_json(path, dict(job_id=req["job_id"], request_sha256=jr._assignment_digest(req),
                             state="SEALING", measurement_exit=code, completed_keys=1,
                             outputs={n: jr.sha256_file(job/n) for n in ("results.json", "manifest.json")}))
        if locked:
            jr._device_lock_path(self.root).touch()
        with mock.patch.object(ep, "assess_lock_holder", return_value="live" if live else "stale"):
            jr._seal_exited_worker(req, self.root, code if actual is None else actual, elapsed)
        return req, json.loads(path.read_bytes()), job

    def test_reject_unsealed_originals(self):
        for change in (dict(live=True), dict(actual=137), dict(locked=True)):
            _, state, _ = self._segment(0, 11, **change)
            self.assertEqual(state["state"], "INTERRUPTED")
            self.assertEqual(state["worker_exit"], change.get("actual", 0))

    def test_budget_failure_separate_from_measurement(self):
        _, state, _ = self._segment(0, 4201)
        self.assertEqual((state["worker_exit"], state["state"], state["verdict"]), (0, "COMPLETED", "FAIL"))

    def test_pause_resumes_only_exact_suffix_within_balance(self):
        req, state, job = self._segment(ep.PAUSE_EXIT, 300)
        expected = req["keys"]
        jr._check_b_segments(req, self.root, [], expected)
        second = dict(req, job_id="run-15W-seg002", keys=[["k2"]], remaining_budget_s=3900)
        jr._check_b_segments(second, self.root, [state], expected)
        for diff in (dict(keys=[["k1"]]), dict(remaining_budget_s=4200), dict(credential="other")):
            with self.assertRaises(ValueError):
                jr._check_b_segments(dict(second, **diff), self.root, [state], expected)
        (job/"worker.log").write_text("changed")
        with self.assertRaises(ValueError):
            jr._check_b_segments(second, self.root, [state], expected)
        _, state, _ = self._segment(ep.PAUSE_EXIT, 3901)
        with self.assertRaises(ValueError):
            jr._check_b_segments(dict(second, remaining_budget_s=299), self.root, [state], expected)
