"""F-03 offline contracts. No physical runner or study is invoked."""
import base64
import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from scripts.remote_workflow.jetson_pack.dispatch import cli, plan as ep
from scripts.remote_workflow.model_plan import expected_phases
from scripts.remote_workflow.paper_study import study_code_sha256

ROOT = Path(__file__).resolve().parents[5]
PILOT = ROOT / ep.CONFIG_DIR / "pilot-plan-b-v01.json"
ASSETS = ("cpk_Q3_full", "cpk_Q3_sparse")
KEYS = [("15W", r, "memory_startup", b, a)
        for r in (1, 2, 3) for a in ASSETS for b in ("cpu1", "trt_accel")]


def formal_plan():
    """Offline G-03 shape for testing only. Never create a candidate formal file."""
    plan = ep.load_plan(PILOT)
    plan.update(kind="formal", version="plan_b_v01-formal", rounds=[1, 2, 3],
                budget=dict(plan["budget"], per_item_max_s=300, total_max_s=4200, credential_ttl_s=86400))
    for asset in ASSETS:
        for backend in ("cpu1", "gpu_native_fp32", "trt_accel"):
            binding = dict(config_id=asset, backend=backend, threads=1, method="execute_r2")
            if backend == "trt_accel":
                binding["build_meta_path"] = f"fidelity/trt_builds/{asset}__fp16_probe/build_meta.json"
            plan["dependencies"].append(dict(dep_id=f"{asset}__{backend}", required=True,
                                             allowed_methods=["execute_r2"], binding=binding,
                                             description="offline 700-window V4"))
    tasks = []
    for i, key in enumerate(KEYS, 1):
        _, rnd, _, backend, asset = key
        deps = [f"{asset}__cpu1"] if backend == "cpu1" else [f"{asset}__gpu_native_fp32", f"{asset}__trt_accel"]
        tasks.append(dict(plan["task_manifest"]["tasks"][5 + (i-1) % 4], phase="run", profile="run",
                          round=rnd, order=i, task_id=f"15W__run__plan_b_v01__{i:02d}", dependencies=deps,
                          key=list(key), estimate_basis="formula_estimate"))
    plan["task_manifest"] = {"tasks": tasks}
    return ep.finalize_plan(plan)


class PlanBDispatchTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.pilot = ep.load_plan(PILOT)

    def test_mem_available_policy_is_bound_to_formal_plan(self):
        original = formal_plan()
        revised = ep.finalize_plan(dict(original, mem_available_policy="record_only"))
        self.assertNotEqual(revised["plan_id"], original["plan_id"])
        self.assertEqual(revised["budget"], original["budget"])
        self.assertEqual(revised["task_manifest"], original["task_manifest"])
        for altered in (dict(original, mem_available_policy="off"),
                        dict(self.pilot, mem_available_policy="record_only")):
            with self.assertRaises(ep.PlanError):
                ep.finalize_plan(altered)

    def test_old_five_files_and_identity(self):
        for name, digest in {
            "": "391d43b05b5ed7d4cd4912806c7ea18cebda0cdc12b8ca9ab1c161ef03f5e70b",
            "-15w-p2-v2.2": "bfaf8fca114277d9bf1d680d3a03916b501b638b1f202661ce91843cf0d5be08",
            "-15w-p2-v2.3": "cb6efe3fbb994fff5612e460be91979a478343b654127715cf0ce74e65e757aa",
            "-15w-p2-v2.4": "4dd73e04e89981c6d7e3607c1e5e14977fcfcd98baac442573f411c350f7090f",
            "-15w-p3-v2.5": "245e3e88ac021593a1e78895c660616f2523d40d7143e5352bcbcfbfa9b3fa5e",
        }.items():
            path = PILOT.with_name("pilot-plan" + name + ".json")
            with self.subTest(path=path):
                self.assertEqual(ep.sha256_file(path), digest)
                legacy = ep.load_plan(path)
                with self.assertRaises(ep.PlanError):
                    ep.validate_plan(dict(legacy, version="changed"))
                with self.assertRaises(ep.PlanError):
                    ep.finalize_plan(dict(legacy, branch=ep.PLAN_B, r2_id=self.pilot["r2_id"]))

    def test_pilot_identity_and_limits(self):
        p = self.pilot
        tasks = ep.expand_tasks(p, "15W", profile="pilot")
        self.assertEqual([t["backend"] for t in tasks], ["-", "cpu_shell", "trt_shell", "cpu_pulse",
                                                       "gpu_pulse", "cpu1", "trt_accel", "cpu1", "trt_accel"])
        self.assertEqual([t["config_id"] for t in tasks[-4:]], [k[-1] for k in KEYS[:4]])
        budget = ep.compute_plan_budget(p)
        self.assertEqual((budget["typical_with_coordination_s"], budget["conservative_with_coordination_s"],
                          budget["worst_case_s"]), (610, 1810, 2700))
        for edit in (lambda p: p.pop("branch"), lambda p: p.pop("source_pilot"),
                     lambda p: p["source_pilot"].update(parameters_sha256="a"*64),
                     lambda p: p["source_pilot"].update(source_pilot_id="old"),
                     lambda p: p.update(modes=["10W"]), lambda p: p.pop("budget"),
                     lambda p: p.update(signature="copied"),
                     lambda p: p["budget"].update(cumulative_policy="record_only"),
                     lambda p: p["task_manifest"]["tasks"].pop()):
            copy_p = copy.deepcopy(p)
            edit(copy_p)
            with self.assertRaises(ep.PlanError):
                ep.finalize_plan(copy_p)

    def test_inventory_before_first_item(self):
        local = ep.enumerate_snapshot(ROOT)
        needed = cli._pilot_source_paths(ROOT, local, plan_b=True)
        self.assertIn(ep.PACK_DIR + "/dispatch/recovery.py", needed)
        observed = dict(bundle_files=self.pilot["bundle_files"],
                        source_files={name: local[name] for name in needed})

        def check(raw):
            raw["code"] = ep.layer_digests(ep.code_digest_layers(ROOT, snapshot=raw["source_files"]))
            cli._verify_pilot_inventory(ROOT, {"observed_digests": raw}, None, selected_plan=PILOT, plan=self.pilot)

        check(observed)
        engines = list(ep.plan_b_groups(self.pilot)["engines"])
        self.assertEqual(len(engines), 2)
        for path in (PILOT.relative_to(ROOT).as_posix(), ep.PACK_DIR + "/dispatch/recovery.py",
                     ep.PACK_DIR + "/benchmark/runner.py"):
            changed = copy.deepcopy(observed)
            del changed["source_files"][path]
            with self.assertRaises(ValueError):
                check(changed)
        for operation in ("single", "swapped"):
            changed = copy.deepcopy(observed)
            files = changed["bundle_files"]
            a, b = engines
            if operation == "single":
                del files[b]
            else:
                files[a], files[b] = files[b], files[a]
            with self.assertRaises(ValueError):
                check(changed)
        observed["code"].pop("unclassified")
        with self.assertRaises(ValueError):
            cli._verify_pilot_inventory(ROOT, {"observed_digests": observed}, None, selected_plan=PILOT,
                                        plan=self.pilot)

    def test_formal_scope_after_rehash(self):
        good = formal_plan()
        self.assertEqual(ep.order_keys(good, "15W"), KEYS)
        self.assertEqual(ep.compute_plan_budget(good)["worst_case_s"], 4200)
        for change in (
                lambda p, t: p.pop("task_manifest"), lambda p, t: t.pop(8),
                lambda p, t: t.reverse(), lambda p, t: t.append(t[0]),
                lambda p, t: t[0].update(repeat=2), lambda p, t: t[0].update(backend="gpu_native_fp32"),
                lambda p, t: t[0].update(experiment_kind="cpu_shell"),
                lambda p, t: p["dependencies"].pop(),
                lambda p, t: p["dependencies"][0]["binding"].update(method="recheck_r1"),
                lambda p, t: p["dependencies"][1]["binding"].update(backend="power"),
                lambda p, t: p["sampling"]["power_interval_ms"].update(selected=50),
                lambda p, t: p["sampling"]["replay_interval_ms"].update(selected=97),
                lambda p, t: p["sampling"]["memory_interval_ms"].update(selected=None),
                lambda p, t: p["sampling"]["telemetry_interval_ms"].update(selected=None),
                lambda p, t: p.pop("power_exclusion"), lambda p, t: p.pop("branch")):
            plan = copy.deepcopy(good)
            change(plan, plan["task_manifest"]["tasks"])
            with self.assertRaises(ep.PlanError):
                ep.finalize_plan(plan)

    def test_assignment_cannot_collect_or_change_suffix(self):
        args = cli.parse_edge_args(["verification", "--plan", str(PILOT), "--profile", "pilot", "--mode", "15W"])
        device = cli.SshDevice(r2_id=self.pilot["r2_id"], runner=mock.Mock(side_effect=AssertionError("network")))
        task = device.assignment = cli._test_assignment(args, self.pilot)
        with self.assertRaises(cli.ConnectionNotAuthorized):
            device._authorise("dispatch", task)
        plan = formal_plan()
        args.edge_command = "run"
        with self.assertRaises(ep.CredentialError):
            cli._bind_collection(device, args, plan, "demo", credential={"execution_env": "pilot"})
        cred = dict(verification_id="verify", allowed_keys_sha256=ep.keys_digest(KEYS), execution_env="formal",
                    simulated=False, authorizes_real_device=True)
        cli._bind_collection(device, args, plan, "demo", credential=cred)
        device._active_job = "demo-15W-seg002"
        device._segment_budget_s = 900
        device._segment_keys = device.assignment["ordered_keys"][-3:]
        request = dict(device.assignment, job_id=device._active_job, credential=cred, execution_env="formal",
                       plan=plan, tasks=ep.expand_tasks(plan, "15W", profile="run"), keys=device._segment_keys,
                       remaining_budget_s=900)
        device._authorise("dispatch", request)
        for patch in (dict(run_id="other"), dict(project_root="/tmp"), dict(remaining_budget_s=901),
                      dict(remaining_budget_s=899), dict(remaining_budget_s=4201)):
            with self.assertRaises(cli.ConnectionNotAuthorized):
                device._authorise("dispatch", dict(request, **patch))
        device._segment_keys = device._segment_keys[::-1]
        with self.assertRaises(cli.ConnectionNotAuthorized):
            device._authorise("dispatch", dict(request, keys=device._segment_keys))
        device._runner.assert_not_called()

    def _prepared(self):
        plan = formal_plan()
        config = self.root / ep.CONFIG_DIR / "offline.json"
        config.parent.mkdir(parents=True)
        config.write_bytes(ep.canonical_bytes(plan))
        (self.root / "uv.lock").write_text("lock")
        unclassified = self.root / "scripts/unknown.py"
        unclassified.write_text("value = 1")
        files = [dict(path=k, sha256=v, size=(self.root / k).stat().st_size)
                 for k, v in ep.enumerate_snapshot(self.root).items()]
        source = ep.canonical_sha256(files)
        gates = []
        for suite in ("quick", "smoke"):
            run = "offline-" + suite
            directory = self.root / "output/data" / run
            directory.mkdir(parents=True)
            manifest = dict(files=files, suite=suite, pack="base_pack", run_id=run, source_sha256=source)
            ep.atomic_write_json(directory / "manifest.json", manifest)
            phases = expected_phases(suite)
            if suite == "smoke":
                phases.update(["train_RBD_complex_cnn_range", "predict_RBD_complex_cnn_range",
                               "train_SCM_scm_complex_cnn_range", "predict_SCM_scm_complex_cnn_range",
                               "grnn_RBD_build", "grnn_RBD_predict", "grnn_SCM_build", "grnn_SCM_predict"])
            checks = [dict(name=n, status="PASS") for n in sorted(phases)]
            if suite == "smoke":
                skip = next(item for item in checks if item["name"] == "data_generation")
                skip.update(status="SKIP", detail="Reusing hash-verified datasets: RBD from offline, SCM from offline")
            report = dict(suite=suite, run_id=run, pack="base_pack", checks=checks, source_sha256=source,
                          uv_lock_sha256=ep.sha256_file(self.root / "uv.lock"), status="PASS", exit_code=0,
                          not_run=[], purpose="engineering_validation")
            ep.atomic_write_json(directory / "report.json", report)
            gates.append(dict(status="PASS", suite=suite, source_sha256=source,
                              code_sha256=study_code_sha256(manifest), validation_id=run))
        groups = ep.plan_b_groups(plan)
        freeze = ep.build_freeze_manifest(
            project_root=self.root, plan=plan, plan_files={"plan": config}, parameter_files={},
            preparation_validations=gates, environment={"device": {"A": 1}, "runtime": {"R": 2}},
            input_signatures=groups.pop("inputs"), **groups)
        return plan, config, freeze

    def test_freeze_reopens_native_quick_and_smoke(self):
        plan, config, freeze = self._prepared()
        directory = self.root / "output/data/offline-smoke"
        report = json.loads((directory / "report.json").read_bytes())
        unclassified = self.root / "scripts/unknown.py"
        for edit in (lambda f: f["code_digest_layers"].pop("unclassified"),
                     lambda f: f["digests"]["code"].pop("unclassified"),
                     lambda f: f["expected_keys"]["15W"].update(count=11),
                     lambda f: f["preparation_validations"][1].update(validation_id="offline-quick"),
                     lambda f: f.update(plan_id="e"*64), lambda f: f["input_signatures"].clear()):
            bad = copy.deepcopy(freeze)
            edit(bad)
            with self.assertRaises(ep.FreezeError):
                ep.check_b_preparation(self.root, plan, bad)
        for change in (dict(detail="not tested"), dict(status="PASS")):
            altered = copy.deepcopy(report)
            next(c for c in altered["checks"] if c["name"] == "data_generation").update(change)
            ep.atomic_write_json(directory / "report.json", altered)
            with self.assertRaises(ep.FreezeError):
                ep.check_b_preparation(self.root, plan, freeze)
        ep.atomic_write_json(directory / "report.json", report)
        original = config.read_bytes()
        config.write_bytes(original + b" ")
        with self.assertRaises(ep.FreezeError):
            ep.check_b_preparation(self.root, plan, freeze)
        config.write_bytes(original)
        ep.check_b_preparation(self.root, plan, freeze)
        unclassified.write_text("value = 2")
        with self.assertRaises(ep.FreezeError):
            ep.check_b_preparation(self.root, plan, freeze)

    def test_v3_transport_arrays_and_signed_zero(self):
        arrays = {"platform": dict(host="host", machine="arm", python="3", numpy="2",
                                   source_sha256="a"*64, pressure_sha256="b"*64, h5_sha256="c"*64)}
        zeros = {"left": bytes.fromhex("00000080 0000803f 000080bf"),
                 "right": bytes.fromhex("00000000 0100803f 010080bf")}
        refs, bodies = [], {}
        for name, indices in (("h5", list(range(700))), ("continuous", [*range(50), 57]),
                              ("wrap", [0, 1, 2, 57, 698, 699, 0]), ("zeros", [0, 1, 2])):
            group = arrays[name] = dict(indices=indices, max_abs=[0] * len(indices))
            shape = [len(indices), 1, 2, 231, 64]
            if name != "h5":
                group["max_ulp"] = [0] * len(indices)
            if name == "zeros":
                shape = [3]
                group.update(max_ulp=[0, 1, 1], max_abs=[0, 2**-23, 2**-23])
            for side in zeros:
                path = f"raw/v3/{name}_{side}.bin"
                data = zeros[side] if name == "zeros" else bytes.fromhex("0000803f") * math.prod(shape)
                ref = dict(relpath=path, size_bytes=len(data), sha256=ep.sha256_bytes(data))
                refs.append(ref)
                group[side] = dict(ref, shape=shape, dtype="<f4")
                bodies[path] = dict(encoding="base64", data=base64.b64encode(data).decode())
        meta = "raw/V3_evidence.json"
        doc = ep.canonical_bytes({"v3_arrays": arrays})
        bodies[meta] = doc.decode()
        refs.append(dict(relpath=meta, size_bytes=len(doc), sha256=ep.sha256_bytes(doc)))
        guard = ep.PathGuard(self.root, [self.root])
        verified, errors = cli._collect_and_verify_step_evidence(
            "V3", dict(evidence_files=refs, evidence_payloads=bodies), self.root, guard, plan_b=True)
        self.assertEqual(errors, [])
        self.assertEqual(len(verified), 9)
        for rel, payload in bodies.items():
            self.assertEqual((self.root / rel).read_bytes(), doc if rel == meta else base64.b64decode(payload["data"]))
        self.assertEqual(json.loads((self.root / meta).read_bytes())["v3_arrays"], arrays)
        del bodies["raw/v3/h5_left.bin"]
        with self.assertRaises((ValueError, KeyError)):
            cli._check_b_v3(self.root, refs, bodies)
        bodies["raw/v3/h5_left.bin"] = dict(encoding="base64")
        for change in (lambda a: a["wrap"]["indices"].pop(), lambda a: a.pop("h5")):
            bad = copy.deepcopy(arrays)
            change(bad)
            ep.atomic_write_json(self.root / meta, {"v3_arrays": bad})
            with self.assertRaises((ValueError, KeyError)):
                cli._check_b_v3(self.root, refs, bodies)
        ep.atomic_write_json(self.root / meta, {"max_ulp": 1})
        with self.assertRaises(KeyError):
            cli._check_b_v3(self.root, refs, bodies)
        raw = self.root / "raw/v3/zeros_left.bin"
        raw.write_bytes(bytes(4) + zeros["left"][4:])
        arrays["zeros"]["left"]["sha256"] = ep.sha256_file(raw)
        ep.atomic_write_json(self.root / meta, {"v3_arrays": arrays})
        with self.assertRaisesRegex(ValueError, "zeros_left"):
            cli._check_b_v3(self.root, refs, bodies)

    def test_new_run_pause_duplicate_resume_and_expired_fetch(self):
        """Real local CLI and authorization. Both network links end at temporary fixture directories."""
        from datetime import timedelta
        import shutil
        from subprocess import CompletedProcess
        from scripts.remote_workflow.jetson_pack.tests.unit.test_plan_b_recovery import SegmentTests

        plan, config, frozen = self._prepared()
        layout = ep.OutputLayout(self.root, plan["r2_id"])
        sha = ep.write_once_json(layout.frozen_dir(plan["plan_id"]) / "freeze_manifest.json", frozen)
        directory = layout.verification_dir("verify")
        refs, checks = [], {}
        for step in ep.VERIFICATION_STEPS:
            name = f"raw/{step}.json"
            path = directory / name
            digest = ep.write_once_json(path, dict(step=step, offline_fixture=True, samples=700))
            checks[step] = dict(status="PASS", evidence=[dict(path=name, sha256=digest)])
            refs.append(dict(relpath=name, step=step, raw_artifact=True, size_bytes=path.stat().st_size, sha256=digest))
        deps = [dict(dep_id=d["dep_id"], status="PASS", method="execute_r2", evidence=checks["V4"]["evidence"])
                for d in plan["dependencies"]]
        credential = ep.build_credential(profile="full", mode="15W", plan=plan, verification_id="verify",
                                         freeze_manifest=frozen, freeze_manifest_sha256=sha, digests=frozen["digests"],
                                         checks=checks, dependencies=deps, evidence_refs=refs, scope_status="PASS")
        cred = ep.write_credential(directory, credential)
        fixture = SegmentTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.identity.update(r2_id=plan["r2_id"], plan_id=plan["plan_id"])
        jobs, dispatches, fetches = {}, [], []
        for part, code in ((fixture.keys[:4], 75), (fixture.keys[4:], 0)):
            source = fixture.prepare(part, code)
            jobs[fixture.status["job_id"]] = (source, fixture.status, fixture.receiver.return_value)

        def receive(state, seal, destination):
            source, _, row = jobs[state["job_id"]]
            self.assertEqual(seal, json.loads((source / "recompute.json").read_bytes())["sealed_sha256"])
            shutil.copytree(source / "data", destination / "data")
            shutil.copyfile(source / "recompute.json", destination / "recompute.json")
            return row

        def transport(argv, **kwargs):
            req = json.loads(kwargs["input"])
            job = req.get("job_id")
            if " run-dispatch " in argv[-1]:
                self.assertIn(job, jobs)
                dispatches.append(req)
                reply = dict(job_id=job, accepted=True)
            elif " run-status " in argv[-1]:
                reply = (jobs[job][1] if any(d["job_id"] == job for d in dispatches)
                         else dict(job_id=job, state="absent", alive=False, lock_live=False))
            elif " run-fetch " in argv[-1]:
                fetches.append(job)
                if len(fetches) == 2:
                    return CompletedProcess(argv, 255, "", "disconnected")
                reply = json.loads((jobs[job][0] / "data/results.json").read_bytes())
            else:
                self.assertIn(" probe ", argv[-1])
                self.assertEqual(req["plan"], plan)
                hw = ep.POWER_MODE_CONTRACTS["15W"]
                reply = dict(hw, status="PASS", cuda_sm_count=4, lock_busy=False, mode="15W",
                             template_path=hw["conf_basename"], observed_digests=frozen["digests"])
            return CompletedProcess(argv, 0, json.dumps(reply), "")

        def invoke(action, *args):
            device = cli.SshDevice(r2_id=plan["r2_id"], local_project_root=self.root, runner=transport)
            return cli.main([action, "--plan", str(config), "--mode", "15W", *args], project_root=self.root,
                            device_factory=lambda *a, **kw: device)

        run = ("run", "--verification", str(cred))
        resume = (*run, "--resume-run", "demo")
        record = ep.RunRecord(layout.run_dir("demo", "15W"))
        expired = ep.parse_utc(credential["expires_utc"]) + timedelta(seconds=1)
        with mock.patch.object(cli.ehv.SshHaiqinVerifier, "receive_collection", side_effect=receive):
            with mock.patch.object(cli, "new_id", return_value="demo"):
                self.assertEqual(invoke(*run), 1)
            self.assertEqual(record.summary()["measurement_exit_code"], 75)
            with mock.patch.object(cli, "new_id", return_value="another"):
                self.assertEqual(invoke(*run), 1)
            self.assertTrue(list((layout.run_root() / "_rejected").glob("*E_EXISTING_RUN*")))
            self.assertFalse(layout.run_dir("another", "15W").exists())
            self.assertEqual(invoke(*resume), 1)
            self.assertEqual([(d["keys"], d["remaining_budget_s"]) for d in dispatches],
                             [(fixture.keys, 4200), (fixture.keys[4:], 4100)])
            self.assertFalse(record.is_sealed())
            with mock.patch.object(cli, "_now", return_value=expired):
                self.assertEqual(invoke(*resume), 1)
                self.assertTrue(list((layout.run_root() / "_rejected").glob("*E_CRED_EXPIRED*")))
                self.assertEqual(invoke("fetch", "--run", "demo"), 0)
        self.assertEqual(fetches, ["demo-15W-seg001", "demo-15W-seg002", "demo-15W-seg002"])
        self.assertEqual(len(dispatches), 2)
        self.assertEqual(record.segments(), [1, 2])
        self.assertTrue(record.is_sealed())
