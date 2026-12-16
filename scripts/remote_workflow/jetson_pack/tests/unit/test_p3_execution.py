"""P3 v2.5 measurement contracts. No device, network or GPU required."""
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.verification import artifacts as ea
from scripts.remote_workflow.jetson_pack.dispatch import plan as ep
from scripts.remote_workflow.jetson_pack.benchmark import runner as jr, pilot_executors as pe


class P3FilesTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        work = Path(temp.name).resolve()
        self.bundle = work / "assets"
        self.flat_engine = "engines/cpk_Q3_sparse__trt_accel.engine"
        self.files = {}
        for name in [self.flat_engine, *(f"runs/asset{i}" for i in range(12))]:
            path = self.bundle / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            self.files[name] = hashlib.sha256(name.encode()).hexdigest()
        self.req = dict(work_dir=str(work), bundle_dir=str(self.bundle), fixture_mode=True, mode="15W",
                        p3_files=self.files, mock_probe={"observed_digests": {"p3_files": {"fake": "ignored"}}})

    def test_probe_reads_actual_bytes_and_does_not_fall_back_to_mock(self):
        self.assertEqual(jr.cmd_r2_probe(self.req)[1]["observed_digests"]["p3_files"], self.files)
        (self.bundle / "runs/asset0").write_bytes(b"drift")
        reply = jr.cmd_r2_probe(self.req)[1]
        self.assertEqual(reply["status"], "FAIL")
        self.assertIn("E_P3_ASSET", reply["failures"][0])
        self.assertNotIn("p3_files", reply["observed_digests"])

    def test_inventory_and_link_rejection(self):
        for bad in ("../x", "/tmp/x", "runs/../runs/asset0", "runs//asset0", ""):
            files = self.files.copy()
            files[bad] = files.pop("runs/asset0")
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                jr._check_p3_files(self.bundle, files)
        with self.assertRaises(ValueError):
            jr._check_p3_files(self.bundle, {})
        extra = self.bundle / "extra"
        extra.write_bytes(b"unbound")
        with self.assertRaises(ValueError):
            jr._check_p3_files(self.bundle, self.files)
        extra.unlink()
        member = self.bundle / "runs/asset0"
        backup = member.rename(self.bundle.parent / "backup")
        for link in (os.link, os.symlink):
            link(backup, member)
            with self.assertRaises(ValueError):
                jr._check_p3_files(self.bundle, self.files)
            member.unlink()
        with self.assertRaises(ValueError):
            jr._check_p3_files(self.bundle, self.files)
        backup.rename(member)
        runs = member.parent
        runs.symlink_to(runs.rename(self.bundle.parent / "external"), target_is_directory=True)
        with self.assertRaises(ValueError):
            jr._check_p3_files(self.bundle, self.files)

    def test_trt_is_bound_to_flat_engine_without_probe_or_workdir_fallback(self):
        task = dict(phase="P3", task_id="15W__P3__v25_memory_startup")
        def resolve(**kw):
            return jr._resolve_trt_engine({"physical_pilot": True, "p3_files": self.files, **kw},
                                          task, "cpk_Q3_sparse", "trt_accel", bundle_dir=self.bundle)
        path = self.bundle / self.flat_engine
        self.assertEqual(resolve(), (str(path), self.files[self.flat_engine]))
        alternate = self.bundle.parent / "engine"
        alternate.write_bytes(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "E_P3_ENGINE_PATH"):
            resolve(engine_path=str(alternate))
        with self.assertRaisesRegex(ValueError, "E_P3_ENGINE_BINDING"):
            resolve(p3_files={})
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "E_TRT_ENGINE_SHA_MISMATCH"):
            resolve()


class P3AnchorTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name).resolve()
        rel = Path("scripts/remote_workflow/jetson_pack/configs/pilot-plan-15w-p3-v2.5.json")
        source = Path(__file__).resolve().parents[5] / rel
        plan = ep.load_plan(source)
        self.tasks = plan["task_manifest"]["tasks"]
        self.batch = home / "cpk_edge_bench/r2" / plan["r2_id"]
        self.anchor = self.batch / ".p3-v25"
        self.project = self.batch / "isolated" / "project"
        self.bundle = self.project.parent / "bundle"
        self.bundle.mkdir(parents=True)
        (self.project / rel).parent.mkdir(parents=True)
        (self.project / rel).write_bytes(source.read_bytes())
        self.req = dict(plan_id=plan["plan_id"], r2_id=plan["r2_id"], mode="15W", p3_boot_id="boot",
                        pilot_id=f"20261216T200000Z-pilot-15W-{plan['plan_id'][:8]}-aaaa",
                        project_root=str(self.project), bundle_dir=str(self.bundle), task=self.tasks[0],
                        p3_files=plan["confirmation"]["p3_files"], physical_pilot=True, execution_env="pilot")
        self.ident = dict(boot_id="boot", pid=99, start_ticks=200)
        for method, folder in (("home", home), ("cwd", self.project)):
            mocked = patch.object(Path, method, return_value=folder)
            mocked.start()
            self.addCleanup(mocked.stop)

    def finish(self, req, ident):
        jr._finish_p3_task(req, dict(ident, status="PASS", measurement_exit=0, swap_boundaries={},
                                     task_id=req["task"]["task_id"]))

    def test_no_anchor_on_bad_scope_or_out_of_order(self):
        for change in (dict(plan_id="f"*64), dict(mode="10W"), dict(p3_boot_id="other"),
                       dict(task=dict(self.tasks[0], repeat=8)), dict(task=self.tasks[1]),
                       dict(p3_files={}), dict(project_root=str(self.project.parent))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                jr._begin_p3_task(dict(self.req, **change), self.ident)
        self.bundle.rename(self.batch / "external")
        self.bundle.symlink_to(self.batch / "external", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "E_P3_DEPLOYMENT"):
            jr._begin_p3_task(self.req, self.ident)
        self.assertFalse(self.anchor.exists())

    def test_incomplete_child_blocks_replay_and_successor(self):
        jr._begin_p3_task(self.req, self.ident)
        with self.assertRaises(FileExistsError):
            jr._begin_p3_task(self.req, self.ident)
        with self.assertRaisesRegex(ValueError, "E_P3_HISTORY"):
            self.finish(self.req, dict(self.ident, pid=98))
        with self.assertRaisesRegex(ValueError, "E_P3_HISTORY"):
            jr._begin_p3_task(dict(self.req, task=self.tasks[1]), self.ident)
        self.assertEqual([p.name for p in self.anchor.iterdir()], ["01.intent.json"])

    def test_complete_chain_rejects_cross_pilot_reboot_and_repetition(self):
        for i, task in enumerate(self.tasks):
            req = dict(self.req, task=task)
            ident = dict(self.ident, pid=30+i)
            if i == 1:
                with self.assertRaisesRegex(ValueError, "E_P3_HISTORY"):
                    jr._begin_p3_task(dict(req, pilot_id=req["pilot_id"][:-4]+"bbbb"), ident)
                with self.assertRaisesRegex(ValueError, "E_P3_HISTORY"):
                    jr._begin_p3_task(dict(req, p3_boot_id="next"), dict(ident, boot_id="next"))
            jr._begin_p3_task(req, ident)
            self.finish(req, ident)
            with self.assertRaises(FileExistsError):
                self.finish(req, ident)
            with self.assertRaises((FileExistsError, ValueError)):
                jr._begin_p3_task(req, ident)
        self.assertEqual(len(list(self.anchor.iterdir())), 22)


class P3ExecutionTests(TestCase):
    def test_primary_drift_never_promotes_a_stable_control(self):
        rows = [dict(t_begin_ns=i*10_000_000, t_end_ns=(i+1)*10_000_000, wall_ms=10) for i in range(1600)]
        # A frequency step after 10 s affects only the short candidate's evaluation.
        freq = [dict(t_mono_ns=i*200_000_000, gpu_freq_hz=300_000_000 if i < 50 else 600_000_000)
                for i in range(81)]
        choices = [dict(windows=20, min_seconds=5), dict(windows=100, min_seconds=10)]
        p3 = ea.evaluate_warmup(rows, freq, choices, primary_only=True)
        p2 = ea.evaluate_warmup(rows, freq, choices)
        self.assertEqual(p3["candidate_verdicts"], p2["candidate_verdicts"])
        self.assertEqual([v["verdict"]["status"] for v in p3["candidate_verdicts"]], ["unstable", "stable"])
        self.assertIsNone(p3["selected_warmup"])
        self.assertEqual(p2["selected_warmup"], choices[1])

    def test_live_recorder_scope(self):
        task = dict(phase="P3", task_id="15W__P3__v25_warmup_traj",
                    telemetry_policy=dict(interval_ms=200, record_tegrastats=True))
        with patch.object(pe, "_p0_tegrastats") as recorder:
            pe._p2_recorder({}, task, "root", "clock")
            pe._p2_recorder({"physical_pilot": True}, dict(task, task_id="15W__P3__legacy"), "root", "clock")
            pe._p2_recorder({"physical_pilot": True}, task, "root", "clock")
            recorder.assert_called_once_with("root", 200, "clock", workload=True)

    def test_first_prefill_and_wrap_are_outside_timed_windows(self):
        raw = [dict(window_idx=(300+i) % 700, wrap_flag=int(i in (400, 1100)),
                    t_begin_ns=i*10+4, t_end_ns=i*10+9) for i in range(1400)]
        win = dict(start=300, count=len(raw))
        ea._verify_warmup_wraps(raw, win)
        for i in (0, 400, 700, 1100):
            with self.subTest(i=i), self.assertRaisesRegex(ValueError, "warmup wraps"):
                ea._verify_warmup_wraps(raw[:i] + [dict(raw[i], wrap_flag=1-raw[i]["wrap_flag"])] + raw[i+1:], win)
        events = [dict(seq_idx=i, window_idx=raw[i]["window_idx"], begin_ns=10*i+1, end_ns=10*i+3)
                  for i in (0, 400, 1100)]
        worker = dict(frontend_kind="q3_scm", prefill_events=events)
        ea._verify_p3_prefill(raw, worker, "cpk_Q3_sparse", True)
        ea._verify_p3_prefill(raw, dict(frontend_kind="ld_native", prefill_events=[]), "ld_Q3_full", True)
        for malformed in (events[1:], events[:-1], [dict(events[0], window_idx=0)] + events[1:],
                          [events[0], dict(events[1], begin_ns=3998), events[2]],
                          [dict(events[0], end_ns=5)] + events[1:]):
            with self.assertRaisesRegex(ValueError, "P3"):
                ea._verify_p3_prefill(raw, dict(worker, prefill_events=malformed), "cpk_Q3_sparse", True)
        with self.assertRaisesRegex(ValueError, "P3"):
            ea._verify_p3_prefill(raw, worker, "ld_Q3_full", True)

    def test_cold_first_and_steady_seed_are_distinct(self):
        phases = ["ready_for_input", "x_cold_reset", "first_window_start", "first_window_end",
                  "x_warmup_start", "x_warmup_end", "x_steady_seed", "steady_start",
                  "x_predict_start", "x_predict_end", "x_active_end", "pre_exit"]
        events = [dict(phase=p, t_mono_ns=i, detail=dict(window_idx=301 if p.startswith("x_predict") else 300,
                                                       seq_idx=1, frontend_kind="q3_scm"))
                  for i, p in enumerate(phases)]
        win = dict(start=300, count=2)
        ea._verify_p3_memory_indices(events, win)
        for i in (1, 2, 3, 6, 8, 9):
            with self.subTest(i=i), self.assertRaisesRegex(ValueError, "P3"):
                bad = dict(events[i], detail=dict(events[i]["detail"], window_idx=0))
                ea._verify_p3_memory_indices(events[:i] + [bad] + events[i+1:], win)
        with self.assertRaisesRegex(ValueError, "P3"):
            ea._verify_p3_memory_indices(events[:6] + events[7:], win)

    def test_physical_warmup_requires_completed_worker_and_recorders(self):
        identity = dict(backend="gpu_native", config_id="ld_Q3_full")
        tel = dict(interval_ms=200, observer="on", record_tegrastats=True, record_ina=True)
        task = dict(**identity, loader="legacy_checkpoint", telemetry_policy=tel, window_indices=dict(start=300, count=1))
        counts = dict(window_start=300, window_count=1, warmup_windows=0, warmup_min_seconds=0)
        effective = dict(**identity, **tel, **counts, virtual_clock=False, worker_pid=31, actual_windows=1,
                         loader_variant=task["loader"], n_freq_samples=2)
        tegra = dict(argv=["stdbuf", "-oL", "tegrastats", "--interval", "200"], exit_code=-15, errors=[],
                     valid_lines=4, raw_sha256="a"*64, receipt_sha256="b"*64)
        result = dict(effective_parameters=effective, fixture_mode=False, tegrastats_exit=tegra)
        worker = dict(worker_pid=31, start_ticks=201, backend=task["backend"], loader_variant=task["loader"],
                      n_win=1, warmup_executed=0, warmup_bounds_ns=[], frontend_kind="ld_native", prefill_events=[],
                      observer="on", observer_sources=list(jr.tc.ALL_SOURCES), observer_rails=list(jr.tc.ALL_RAILS),
                      precision_info=dict(torch_num_threads=1), telemetry_start_status="STARTED",
                      telemetry_status="COMPLETED", file_sha256s={"telemetry/samples.csv": "c"*64})
        verdict = dict(**counts, effective_parameters=effective, worker=worker)
        ea._verify_p3_warmup(task, result, verdict, [{}], [{}, {}])
        for change in (dict(observer_rails=[]), dict(telemetry_status="ERROR"), dict(warmup_executed=1),
                       dict(start_ticks=None), dict(worker_pid=99), dict(observer_sources=["gpu_freq"])):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "P3"):
                ea._verify_p3_warmup(task, result, dict(verdict, worker={**worker, **change}), [{}], [{}, {}])
        with self.assertRaisesRegex(ValueError, "P3"):
            ea._verify_p3_warmup(task, dict(result, tegrastats_exit=dict(tegra, exit_code=1)), verdict, [{}], [{}, {}])
