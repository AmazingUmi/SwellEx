"""Topic 11 R2 dispatch_cli: CLI strictness, verification/run flow on a simulated device, ssh guard.

No Jetson, no ssh, no GPU, no numpy.  The real ``SshDevice`` is only exercised with a mocked runner.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from datetime import timedelta
from unittest import mock

PROJECT = Path(__file__).resolve().parents[5]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.remote_workflow.jetson_pack.verification import artifacts as ea
from scripts.remote_workflow.jetson_pack.dispatch import cli as ed
from scripts.remote_workflow.jetson_pack.verification import haiqin as ehv
from scripts.remote_workflow.jetson_pack.dispatch import plan as ep
from scripts.remote_workflow.jetson_pack.tests.unit.test_plan import (  # helpers only, no TestCase classes
    DEPS, R2_ID, _sample_task, make_plan, make_project, prep_validations, write)

SELECTION = {"config_ids": ["cpk_full"], "rounds": [1]}          # 10 keys per mode


def run_main(*argv, project_root, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = ed.main(list(argv), project_root=project_root, **kwargs)
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class Env(unittest.TestCase):
    """A temporary project + frozen plan + simulated Jetson directory."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        # Keep unit tests fast while preserving real positive defaults in production
        orig_poll, orig_retry = ed.POLL_INTERVAL_S, ed.RETRY_BACKOFF_S
        ed.POLL_INTERVAL_S, ed.RETRY_BACKOFF_S = 0.0, 0.0
        self.addCleanup(setattr, ed, "POLL_INTERVAL_S", orig_poll)
        self.addCleanup(setattr, ed, "RETRY_BACKOFF_S", orig_retry)
        self.tmp = Path(os.path.realpath(self._tmp.name))
        self.root = make_project(self.tmp / "proj")
        (self.root / "output/data/topic11-jetson-edge-summary").mkdir(parents=True)
        write(self.root / "output/data/topic11-jetson-edge-summary/summary.json", "{}")
        self.plan = make_plan(deps=DEPS, selection=SELECTION)
        self.plan_path = write(self.tmp / "plan.json", json.dumps(self.plan))
        self.pilot = make_plan(kind="pilot", selection=SELECTION)
        self.pilot_path = write(self.tmp / "pilot.json", json.dumps(self.pilot))
        self.prod_layout = ep.OutputLayout(self.root, R2_ID)
        self.layout = ep.OutputLayout(self.root, R2_ID, simulated=True)
        self.freeze_path, self.freeze, self.freeze_sha = ep.freeze(
            out_dir=self.prod_layout.frozen_dir(self.plan["plan_id"]), guard=self.prod_layout.guard,
            project_root=self.root, plan=self.plan, plan_files={"plan": self.plan_path}, parameter_files={},
            input_signatures={"axes": "sig"}, weights={"w": "a" * 64}, references={"r": "b" * 64},
            engines={"e": "c" * 64}, environment={"device": {"d": 1}, "runtime": {"r": 1}},
            preparation_validations=prep_validations())
        self.sim = self.tmp / "sim"
        self.set_sim("15W")
        self.keys = ep.expand_keys(self.plan, "15W")

    # -- helpers
    def set_sim(self, mode, faults=None):
        write(self.sim / "device.json", json.dumps({"mode": mode, "faults": faults or {}}))

    def dispatch_log(self):
        path = self.sim / "state" / "dispatch_log.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []

    def verify(self, mode="15W", plan_path=None, extra=(), **kwargs):
        return run_main("verification", "--plan", str(plan_path or self.plan_path), "--mode", mode,
                        "--simulate-device", str(self.sim), *extra, project_root=self.root, **kwargs)

    def credential_paths(self):
        base = self.layout.root / "verification"
        return sorted(base.glob("*/verification.json")) if base.is_dir() else []

    def assert_production_trees_untouched(self):
        for name in ("pilot", "verification", "run"):
            self.assertFalse(
                (self.prod_layout.root / name).exists(),
                f"simulated execution must never create production {name}/ directory",
            )

    def issue(self, mode="15W"):
        before = set(self.credential_paths())
        code, out, err = self.verify(mode)
        self.assertEqual(code, 0, out + err)
        (path,) = set(self.credential_paths()) - before
        return path

    def do_run(self, credential, mode="15W", extra=(), plan_path=None,
               allow_simulated_credential=True, **kwargs):
        return run_main("run", "--plan", str(plan_path or self.plan_path), "--mode", mode, "--verification",
                        str(credential), "--simulate-device", str(self.sim),
                        *extra, project_root=self.root,
                        allow_simulated_credential=allow_simulated_credential, **kwargs)

    def rejections(self):
        base = self.layout.run_root() / "_rejected"
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(base.glob("*.json"))] if base.is_dir() else []

    def run_dirs(self, mode="15W"):
        base = self.layout.run_root()
        return sorted(p for p in base.glob(f"*/{mode}") if p.parent.name != "_rejected") if base.is_dir() else []

    def only_run(self, mode="15W"):
        (path,) = self.run_dirs(mode)
        return path

    def protected_snapshot(self):
        root = self.root / "output/data/topic11-jetson-edge-summary"
        return {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}


# ---------------------------------------------------------------------------
class CommandLineTests(Env):
    def assert_usage_error(self, *argv):
        with mock.patch.object(subprocess, "run", side_effect=AssertionError("no subprocess allowed")):
            code, out, err = run_main(*argv, project_root=self.root)
        self.assertEqual(code, 2, (argv, out, err))
        self.assertEqual(self.credential_paths(), [])
        return err

    def test_empty_misspelled_missing_duplicate_and_unknown_are_rejected_with_exit_2(self):
        plan, sim = str(self.plan_path), str(self.sim)
        cases = [
            [],
            ["verifcation", "--plan", plan, "--mode", "15W"],
            ["verification"],
            ["verification", "--plan", plan],
            ["verification", "--mode", "15W"],
            ["verification", "--plan", plan, "--plan", plan, "--mode", "15W"],
            ["verification", "--plan", plan, "--mode", "15W", "--mode", "10W"],
            ["verification", "--plan", plan, "--mode", "15W", "--bogus"],
            ["verification", "--plan", plan, "--mode", "20W"],
            ["verification", "--plan", plan, "--mode", "15W", "--profile", "trial"],
            ["verification", "--plan", plan, "--mode", "15W", "extra"],
            ["verification", "--plan", plan, "--mod", "15W"],                    # abbreviations are not accepted
            ["run", "--plan", plan, "--mode", "15W"],                                           # no --verification
            ["run", "--plan", plan, "--mode", "15W", "--verification", "v.json", "--verification", "w.json"],
            ["run", "--plan", plan, "--mode", "15W", "--verification", "v.json", "--profile", "pilot"],
            ["run", "--plan", plan, "--mode", "15W", "--verification", "v.json", "--include-conditional"],
            ["verification", "--plan", plan, "--mode", "15W", "--author-confirmation", "c.json"],  # retired
            ["status", "--plan", plan, "--mode", "15W"],                                        # missing --run
            ["fetch", "--plan", plan, "--mode", "15W"],                                         # missing --run
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                self.assert_usage_error(*argv)
        self.assertTrue(sim)

    def test_real_commands_have_no_deployment_overrides(self):
        for cmd in ("verification", "run", "status", "fetch"):
            args = [cmd, "--plan", str(self.plan_path), "--mode", "15W"]
            if cmd == "run":
                args.extend(["--verification", "v.json"])
            if cmd in ("status", "fetch"):
                args.extend(["--run", "old"])
            for option in ("--remote-project-root", "--bundle-dir", "--haiqin-host", "--haiqin-workspace"):
                with self.subTest(cmd=cmd, option=option):
                    self.assertIn("unrecognized arguments", self.assert_usage_error(*args, option, "/other"))

    def test_help_does_not_touch_a_device(self):
        for argv in (["--help"], ["verification", "--help"], ["run", "--help"], ["status", "--help"], ["fetch", "--help"]):
            with mock.patch.object(ed.subprocess, "run", side_effect=AssertionError("no ssh")):
                code, out, err = run_main(*argv, project_root=self.root)
            self.assertEqual(code, 0)
            self.assertIn("--plan", out + err) if argv[0] != "--help" else self.assertIn("verification", out)
            if argv == ["--help"]:
                self.assertIn("$PLAN_JSON", out)
                self.assertNotIn("configs/experiment-plan.json", out)
            elif argv[0] == "run":
                self.assertIn("Ctrl+C", out)
            elif argv[0] == "fetch":
                self.assertIn("delivery.json", out)
        self.assertNotIn("simulate", run_main("run", "--help", project_root=self.root)[1])   # fixture switch stays hidden

    def test_include_conditional_cli_flag_on_verification_and_pack_cli(self):
        from scripts.remote_workflow import pack_cli
        default_ns = ed.parse_edge_args(["verification", "--plan", str(self.plan_path), "--mode", "15W"])
        self.assertFalse(default_ns.include_conditional)
        enabled_ns = ed.parse_edge_args([
            "verification", "--plan", str(self.pilot_path), "--mode", "15W",
            "--profile", "pilot", "--include-conditional",
        ])
        self.assertTrue(enabled_ns.include_conditional)
        code, out, err = run_main("verification", "--help", project_root=self.root)
        self.assertEqual(code, 0, err)
        self.assertIn("--include-conditional", out)
        self.assertIn("--include-conditional", pack_cli.EDGE_VERIFICATION_OPTIONS)
        parser = pack_cli.make_pack_parser(
            "base_pack", PROJECT / "scripts/remote_workflow/presets/full.toml", *_pack_axes(),
        )
        parsed = parser.parse_args(
            ["edge-benchmark", "verification", "--plan", str(self.pilot_path), "--mode", "10W",
             "--profile", "pilot", "--include-conditional"],
        )
        self.assertEqual(parsed.command, "edge-benchmark")
        self.assertIn("--include-conditional", parsed.edge_argv)

    def test_public_entry_points_reject_bad_edge_commands_without_dispatching(self):
        from scripts.remote_workflow import remote
        bad = [["edge-benchmark"], ["edge-benchmark", "verifcation"], ["edge-benchmark", "run", "--plan", "x"],
               ["--preset", "full", "edge-benchmark"], ["edge-benchmark", "verification", "--plan", "x", "--plan", "y",
                                                         "--mode", "15W"]]
        names = ("dispatch", "fetch", "status", "validate", "selected_run", "dispatch_paper_study")
        with contextlib.ExitStack() as stack:
            mocks = [stack.enter_context(mock.patch.object(remote, n)) for n in names]
            for argv in bad:
                with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        remote.main(argv)
                    self.assertEqual(ctx.exception.code, 2)
            for m in mocks:
                m.assert_not_called()

    def test_public_entry_hands_valid_command_to_the_dispatcher_only(self):
        from scripts.remote_workflow import remote
        for argv in (
            ["edge-benchmark", "verification", "--plan", "p.json", "--mode", "15W"],
            ["edge-benchmark", "status", "--plan", "p.json", "--mode", "15W", "--run", "run-001"],
            ["edge-benchmark", "fetch", "--plan", "p.json", "--mode", "15W", "--run", "run-001"],
        ):
            with self.subTest(argv=argv), \
                    mock.patch.object(ed, "main", return_value=0) as edge_main, \
                    mock.patch.object(remote, "load_config", side_effect=AssertionError("no config load")), \
                    mock.patch.object(remote, "dispatch", side_effect=AssertionError("no remote dispatch")):
                self.assertEqual(remote.main(argv), 0)
            self.assertEqual(edge_main.call_count, 1)
            self.assertEqual(edge_main.call_args.args, (argv[1:],))
            self.assertIsInstance(edge_main.call_args.kwargs.get("haiqin_verifier"), ehv.SshHaiqinVerifier)

    def test_old_commands_parse_exactly_as_before(self):
        from scripts.remote_workflow import pack_cli
        parser = pack_cli.make_pack_parser("base_pack", PROJECT / "scripts/remote_workflow/presets/full.toml",
                                           *_pack_axes())
        self.assertIsNone(parser.parse_args([]).command)
        self.assertEqual(parser.parse_args(["validate", "--suite", "quick"]).suite, "quick")
        self.assertEqual(parser.parse_args(["status", "--run", "R"]).run, "R")
        self.assertEqual(parser.parse_args(["paper-study", "--plan", "p.json"]).command, "paper-study")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["validate", "--method", "RBD"])           # still rejected as before
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["status"])

    def test_pack_inventory_resolves_before_dispatch(self):
        snapshot = ep.enumerate_snapshot(PROJECT)
        required = ed._pilot_source_paths(PROJECT, snapshot)
        self.assertFalse(required - snapshot.keys())
        self.assertIn(ed.RUNNER_MODULE.replace(".", "/") + ".py", required)
        self.assertIn(ep.ASSET_PLAN, required)
        self.assertIn(f"{ep.CONFIG_DIR}/pilot-plan.json", required)
        self.assertFalse(any(path.startswith(f"{ep.PACK_DIR}/tests/") for path in required))
        self.assertEqual(ed.PROJECT, PROJECT)

    def test_dispatcher_modules_respect_layer_isolation(self):
        def top_level_imports(path):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            names = set()
            for node in tree.body:
                if isinstance(node, ast.Import):
                    names.update(a.name for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    names.add(node.module or "")
                    names.update(f"{node.module}.{a.name}" for a in node.names)
            return names

        stdlib = set(sys.stdlib_module_names)
        allowed_prefixes = (
            "scripts.remote_workflow.jetson_pack.dispatch.plan",
            "scripts.remote_workflow.jetson_pack.verification.artifacts",
            "scripts.remote_workflow.jetson_pack.verification.haiqin",
            "scripts.remote_workflow.jetson_pack.verification.observer",
        )
        dispatch_cli = PROJECT / "scripts/remote_workflow/jetson_pack/dispatch/cli.py"
        for node in ast.walk(ast.parse(dispatch_cli.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for name in modules:
                    self.assertTrue(name.split(".")[0] in stdlib or name.startswith(allowed_prefixes)
                                    or name in {"scripts.remote_workflow.jetson_pack.dispatch",
                                                "scripts.remote_workflow.jetson_pack.verification"}, name)
                    self.assertNotIn("jetson_pack.benchmark", name)
        for module in ("pack_cli.py", "remote.py"):
            self.assertFalse(any("jetson_pack.dispatch.cli" in n or "jetson_pack.verification.haiqin" in n
                                 for n in top_level_imports(PROJECT / "scripts/remote_workflow" / module)),
                             f"{module} must import dispatch.cli/verification.haiqin lazily")
        code = ("import sys\nfrom scripts.remote_workflow.run import main\n"
                "try:\n    main(['base_pack', 'edge-benchmark', '--help'])\nexcept SystemExit as e:\n    assert e.code == 0\n"
                "assert 'scripts.remote_workflow.jetson_pack.benchmark' not in sys.modules\n"
                "assert not any(m.split('.')[0] in {'torch','numpy','scipy','h5py'} for m in sys.modules)\n")
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=PROJECT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


def _pack_axes():
    from scripts.remote_workflow.model_plan import ARCHITECTURES, METHODS
    return METHODS, ARCHITECTURES


# ---------------------------------------------------------------------------
class VerificationTests(Env):
    def load(self, path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def test_success_issues_scoped_credential_and_never_starts_run(self):
        before = self.protected_snapshot()
        code, out, err = self.verify()
        self.assertEqual(code, 0, err)
        (path,) = self.credential_paths()
        cred = self.load(path)
        self.assertEqual((cred["status"], cred["profile"], cred["mode"]), ("PASS", "full", "15W"))
        self.assertEqual((cred["execution_env"], cred["simulated"], cred["authorizes_real_device"]),
                         ("simulation", True, False))
        self.assertTrue(len(cred["evidence_refs"]) >= len(ep.VERIFICATION_STEPS))
        self.assertEqual(sorted(json.dumps(k) for k in cred["allowed_keys"]), sorted(json.dumps(list(k)) for k in self.keys))
        self.assertTrue(all(cred["checks"][s]["status"] == "PASS" for s in ep.VERIFICATION_STEPS))
        self.assertEqual({d["dep_id"]: d["method"] for d in cred["dependencies"]},
                         {"dep-frontend": "recheck_r1", "dep-extra": "recheck_r1"})
        # Default formal verification MUST reject simulated credential!
        with self.assertRaises(ep.CredentialError) as ctx:
            ep.verify_credential(path, plan=self.plan, mode="15W", freeze_manifest=self.freeze,
                                 freeze_manifest_sha256=self.freeze_sha, evidence_root=path.parent)
        self.assertEqual(ctx.exception.code, "E_SIMULATED_CREDENTIAL_REJECTED")
        # Offline simulation verification succeeds when require_formal_real_device=False
        ep.verify_credential(path, plan=self.plan, mode="15W", freeze_manifest=self.freeze,
                             freeze_manifest_sha256=self.freeze_sha, evidence_root=path.parent,
                             require_formal_real_device=False)
        self.assertEqual(self.run_dirs(), [])                          # run was NOT started
        self.assertEqual(self.dispatch_log(), [])
        self.assertIn("NOT started", out)
        self.assertEqual(self.protected_snapshot(), before)           # R1 delivery untouched
        self.assert_production_trees_untouched()                      # production verification/run/pilot untouched!
        self.assertEqual(sorted(p.name for p in (path.parent / "steps").iterdir()), [f"{s}.json" for s in ep.VERIFICATION_STEPS])

    def test_credential_is_only_valid_for_its_own_mode(self):
        path = self.issue("15W")
        self.set_sim("10W")
        code, out, err = self.do_run(path, mode="10W")
        self.assertEqual(code, 1)
        self.assertEqual([r["code"] for r in self.rejections()], ["E_MODE_MISMATCH"])
        self.assertEqual(self.dispatch_log(), [])

    def test_pilot_profile_produces_material_that_run_rejects(self):
        code, out, err = run_main("verification", "--profile", "pilot", "--plan", str(self.pilot_path), "--mode", "15W",
                                  "--simulate-device", str(self.sim), project_root=self.root)
        self.assertEqual(code, 0, err)
        (material,) = (self.layout.root / "pilot").glob("*/pilot_materials.json")
        data = self.load(material)
        self.assertEqual((data["status"], data["profile"], data["formal_credential"]), ("PILOT", "pilot", False))
        self.assertEqual(self.credential_paths(), [])
        with self.assertRaises(ep.CredentialError) as ctx:
            ep.verify_credential(material, plan=self.plan, mode="15W")
        self.assertEqual(ctx.exception.code, "E_PILOT_REJECTED")
        code, _, _ = self.do_run(material)
        self.assertEqual(code, 1)
        self.assertEqual([r["code"] for r in self.rejections()], ["E_PILOT_REJECTED"])

    def test_pilot_profile_is_bound_to_pilot_plan_and_budget(self):
        code, _, err = run_main("verification", "--profile", "pilot", "--plan", str(self.plan_path), "--mode", "15W",
                                "--simulate-device", str(self.sim), project_root=self.root)
        self.assertEqual(code, 1)
        self.assertIn("kind=pilot", err)
        code, _, err = self.verify(plan_path=self.pilot_path)               # formal verification of a pilot plan
        self.assertEqual(code, 1)
        self.assertEqual(self.credential_paths(), [])
        self.set_sim("15W", {"pilot_overrun": True})
        code, _, err = run_main("verification", "--profile", "pilot", "--plan", str(self.pilot_path), "--mode", "15W",
                                "--simulate-device", str(self.sim), project_root=self.root)
        self.assertEqual(code, 1)
        material = next((self.layout.root / "pilot").glob("*/pilot_materials.json"))
        self.assertTrue(any("E_PILOT_BUDGET" in e for e in self.load(material)["errors"]))

    def test_failure_still_writes_a_credential_and_exits_non_zero(self):
        cases = {
            "fail_step": ({"fail_step": "V5"}, "V5"),
            "bad_digest": ({"bad_digest": True}, "V1"),
            "wrong_runtime": ({"wrong_runtime": True}, "V2"),
            "wrong_mode": ({"wrong_mode": True}, "V2"),
            "tamper_three_end": ({"tamper_three_end": True}, "V7"),
        }
        for name, (faults, step) in cases.items():
            with self.subTest(name):
                self.set_sim("15W", faults)
                before = set(self.credential_paths())
                code, out, err = self.verify()
                self.assertEqual(code, 1, err)
                (path,) = set(self.credential_paths()) - before
                cred = self.load(path)
                self.assertEqual(cred["status"], "FAIL")
                self.assertEqual(cred["checks"][step]["status"], "FAIL")
                later = ep.VERIFICATION_STEPS[ep.VERIFICATION_STEPS.index(step) + 1:]
                self.assertTrue(all(cred["checks"][s]["status"] == "NOT_RUN" for s in later))
                with self.assertRaises(ep.CredentialError) as ctx:
                    ep.verify_credential(path, plan=self.plan, mode="15W", freeze_manifest=self.freeze,
                                         require_formal_real_device=False)
                self.assertEqual(ctx.exception.code, "E_CRED_STATUS")

    def test_dependency_failures_block_the_credential(self):
        for faults in ({"dep_fail": "dep-frontend"}, {"dep_method": {"dep-frontend": "not_applicable"}}):
            with self.subTest(faults=faults):
                self.set_sim("15W", faults)
                before = set(self.credential_paths())
                code, _, _ = self.verify()
                self.assertEqual(code, 1)
                (path,) = set(self.credential_paths()) - before
                self.assertEqual(self.load(path)["status"], "FAIL")

    def test_missing_freeze_manifest_writes_failure_record(self):
        self.freeze_path.unlink()
        code, out, err = self.verify()
        self.assertEqual(code, 1)
        self.assertIn("E_FREEZE_MISSING", err)
        (path,) = self.credential_paths()
        self.assertEqual(self.load(path)["status"], "FAIL")
        self.assertEqual(self.dispatch_log(), [])

    def test_code_changes_after_freeze_block_by_layer(self):
        write(self.root / "scripts/remote_workflow/jetson_pack/measurement/timing_core.py", "T = 2\n")
        code, out, err = self.verify()
        self.assertEqual(code, 1)
        (path,) = self.credential_paths()
        step = self.load(path.parent / "steps" / "V1.json")
        self.assertEqual(step["status"], "FAIL")
        self.assertEqual(step["detail"]["classification"]["redo"], ["V1", "V5", "V6", "V7"])
        self.assertEqual(self.load(path)["checks"]["V2"]["status"], "NOT_RUN")

    def test_unclassified_new_file_blocks_verification(self):
        write(self.root / "scripts/remote_workflow/mystery.py", "x = 1\n")
        code, _, _ = self.verify()
        self.assertEqual(code, 1)
        (path,) = self.credential_paths()
        self.assertEqual(self.load(path.parent / "steps" / "V1.json")["detail"]["classification"]["unclassified"],
                         ["scripts/remote_workflow/mystery.py"])

    def test_plan_file_not_in_freeze_is_rejected(self):
        other = make_plan(deps=DEPS, selection=SELECTION, version="not-frozen")
        # Same plan_id directory name is impossible; a re-serialised plan file differs from the frozen bytes.
        altered = write(self.tmp / "plan2.json", json.dumps(self.plan, indent=4))
        code, _, _ = self.verify(plan_path=altered)
        self.assertEqual(code, 1)
        self.assertTrue(other)

    def test_transient_disconnect_is_retried_without_losing_the_step(self):
        self.set_sim("15W", {"disconnect_on_call": 2})
        code, out, err = self.verify()
        self.assertEqual(code, 0, err)

    def test_simulate_dir_inside_protected_output_is_refused(self):
        protected = self.root / "output/data/topic11-jetson-edge-summary/sim"
        write(protected / "device.json", json.dumps({"mode": "15W"}))
        code, _, err = run_main("verification", "--plan", str(self.plan_path), "--mode", "15W",
                                "--simulate-device", str(protected), project_root=self.root)
        self.assertEqual(code, 1)
        self.assertIn("E_PROTECTED", err)
        self.assertFalse((protected / "state").exists())


# ---------------------------------------------------------------------------
class InterruptedVerificationTests(Env):
    def test_interrupt_or_timeout_leaves_a_failed_record_and_no_redispatch(self):
        cases = (("V1", KeyboardInterrupt(), "E_INTERRUPTED"), ("V5", KeyboardInterrupt(), "E_INTERRUPTED"),
                 ("V1", ed.DeviceTimeout("step timed out"), "DeviceTimeout"),
                 ("V4", ed.DeviceTimeout("step timed out"), "DeviceTimeout"),
                 ("V7", ed.DeviceTimeout("step timed out"), "DeviceTimeout"))
        real = ed.SimulatedDevice.run_step
        for stop, error, label in cases:
            called = []

            def run_step(device, step, payload):
                called.append(step)
                if step == stop:
                    raise error
                return real(device, step, payload)

            before = set(self.credential_paths())
            with self.subTest(step=stop, error=label), \
                    mock.patch.object(ed.SimulatedDevice, "run_step", run_step), \
                    mock.patch.object(ed.SimulatedDevice, "abort_job") as abort:
                rc, out, err = self.verify()
                self.assertEqual(rc, 1)
                abort.assert_not_called()
                (path,) = set(self.credential_paths()) - before
                self.assertIn(str(path), out)
                cred = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(cred["status"], "FAIL")
                self.assertEqual(cred["checks"][stop]["status"], "FAIL")
                self.assertIn(label, cred["errors"][0])
                self.assertEqual(called, list(ep.VERIFICATION_STEPS[:ep.VERIFICATION_STEPS.index(stop) + 1]))
                self.assertIn(f"records/verification/{path.parent.name}/steps/{stop}/job_state.json", err)
                if stop == "V7":
                    self.assertIn(f"records/H-01/{path.parent.name}/task.json", err)
                self.assertIn("Do not redispatch", err)
                rc, _, err = self.do_run(path)
                self.assertEqual(rc, 1)
                self.assertIn("E_CRED_STATUS", err)
        self.assertEqual(self.dispatch_log(), [])
        self.assertFalse((self.layout.verification_root() / ".verify.lock").exists())

    def test_v7_board_timeout_preserves_reason_and_stops_before_haiqin(self):
        real = ed.SimulatedDevice.run_step
        def run_step(device, step, payload):
            reply = real(device, step, payload)
            if step == "V7":
                reply.update(status="FAIL", failures=["E_STEP_TIMEOUT: V7"])
            return reply

        verifier = mock.Mock()
        with mock.patch.object(ed.SimulatedDevice, "run_step", run_step):
            rc, _, err = self.verify(haiqin_verifier=verifier)
        verifier.assert_not_called()
        self.assertEqual(rc, 1)
        self.assertIn("E_STEP_TIMEOUT: V7", err)
        self.assertIn("steps/V7/job_state.json", err)

    def test_step_transport_outlasts_the_board_limit(self):
        device = ed.SshDevice(r2_id=R2_ID, runner=mock.Mock(
            return_value=mock.Mock(returncode=0, stdout='{"status": "PASS"}', stderr="")))
        device._authorise = mock.Mock()
        for step in ("V1", "V5"):
            device.run_step(step, {})
            self.assertEqual(device._runner.call_args.kwargs["timeout"], ep.VERIFICATION_STEP_MAX_S + 60)


class RunTests(Env):
    def setUp(self):
        super().setUp()
        self.cred = self.issue("15W")

    def only_rejection(self):
        rejections = self.rejections()
        self.assertEqual(len(rejections), 1, rejections)
        return rejections[0]["code"]

    def test_assigned_run_resume_and_later_mode_need_no_personal_file(self):
        def assigned(cred, mode, *tail):
            return run_main("run", "--plan", str(self.plan_path), "--mode", mode, "--verification", str(cred),
                            "--simulate-device", str(self.sim), *tail, project_root=self.root,
                            allow_simulated_credential=True)

        other = self.issue_10()
        self.set_sim("15W", {"corrupt_fetch_once": True})
        self.assertEqual(assigned(self.cred, "15W")[0], 1)
        first = self.only_run().parent.name
        rc, out, err = assigned(self.cred, "15W", "--resume-run", first)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(len(self.dispatch_log()), 1)
        self.set_sim("10W")
        self.assertEqual(assigned(other, "10W")[0], 1)
        rc, out, err = assigned(other, "10W", "--previous-run", first)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(len(self.dispatch_log()), 2)
        self.assertFalse(list(self.tmp.glob("confirm-*")))
        self.assert_production_trees_untouched()

    def test_no_personal_file_does_not_relax_real_device_verification(self):
        argv = ["run", "--plan", str(self.plan_path), "--mode", "15W", "--verification", str(self.cred)]
        with mock.patch.object(ed.SshDevice, "_exec") as wire:
            rc, _, err = run_main(*argv, project_root=self.root)
            self.assertEqual(rc, 1)
            self.assertIn("E_SIMULATED_CREDENTIAL_REJECTED", err)
            wire.assert_not_called()

    def test_assigned_transport_binds_run_segment_and_fetch(self):
        run_id = "offline"
        args = ed.parse_edge_args(["run", "--plan", str(self.plan_path), "--mode", "15W",
                                   "--verification", str(self.cred)])
        def transport(args):
            device = ed.default_device_factory(args, r2_id=R2_ID, project_root=self.root)
            device._runner = mock.Mock(return_value=mock.Mock(returncode=0, stdout='{"state": "absent"}', stderr=""))
            return device

        device = transport(args)
        cred = json.loads(self.cred.read_text())
        with self.assertRaises(ep.CredentialError):
            ed._bind_collection(device, args, self.plan, run_id, credential=cred)
        # Transport-only stub, never submitted to the credential verifier or written to disk.
        cred = dict(verification_id="offline", execution_env="formal", simulated=False,
                    authorizes_real_device=True, allowed_keys_sha256=ep.keys_digest(self.keys))
        ed._bind_collection(device, args, self.plan, run_id, credential=cred)
        self.assertEqual(device.assignment["origin"], "task_assignment")
        self.assertNotIn("confirmed_by", device.assignment)
        keys = [list(k) for k in ep.order_keys(self.plan, "15W")]
        job = "offline-15W-seg001"
        ed._select_segment(device, run_id, "15W", 1, keys)
        identity = dict(run_id=run_id, mode="15W")
        device.probe(mode="15W", plan_id=self.plan["plan_id"])
        device.run_status(job, **identity)
        spec = dict(**identity, job_id=job, plan_id=self.plan["plan_id"], keys=keys,
                    plan=self.plan, verification_id=cred["verification_id"], credential=cred,
                    tasks=ep.expand_tasks(self.plan, "15W", profile="run", include_conditional=True))
        device.dispatch_run(spec)
        device.abort_job(job)
        for change in (dict(job_id="other"), dict(mode="10W"), dict(run_id="other"), dict(credential={}),
                       dict(keys=keys[:-1]), dict(tasks=[]), dict(execution_env="simulation"),
                       dict(project_root="/other/project"), dict(verification_id="wrong")):
            with self.assertRaises(ed.ConnectionNotAuthorized):
                device.dispatch_run({**spec, **change})
        self.assertEqual(device._runner.call_count, 4)
        for call in device._runner.call_args_list:
            self.assertEqual(json.loads(call.kwargs["input"])["work_dir"], str(ep.JETSON_ROOT))
        manifest = dict(assignment=device.assignment, execution_env="formal", simulated=False, **identity,
                        budget_s=ep.mode_hard_cap_s(self.plan, "15W"),
                        r2_id=R2_ID, plan_id=self.plan["plan_id"], verification_id=cred["verification_id"])
        manifest["manifest_sha256"] = ep.run_manifest_digest(manifest)
        fetch = ed.parse_edge_args(["fetch", "--plan", str(self.plan_path), "--mode", "15W", "--run", run_id])
        reader = transport(fetch)
        ed._bind_collection(reader, fetch, self.plan, run_id, manifest=manifest)
        self.assertEqual(reader.remote_project_root, str(ep.JETSON_ROOT / "project"))
        ed._select_segment(reader, run_id, "15W", 1, keys)
        reader.run_status(job, **identity)
        reader._runner.return_value.stdout = json.dumps(dict(job_id=job, sealed_sha256="a"*64, entries=[]))
        reader.fetch_results(job, keys=keys, **identity)
        with self.assertRaises(ed.ConnectionNotAuthorized):
            reader.dispatch_run(spec)
        with self.assertRaises(ed.ConnectionNotAuthorized):
            reader.abort_job(job)
        with self.assertRaises(ed.ConnectionNotAuthorized):
            reader.fetch_results("other", keys=keys, **identity)
        for change in ({"assignment": dict(device.assignment, project_root="/other/project")},
                       {"assignment": dict(device.assignment, bundle_dir="/other/bundle")},
                       {"assignment": None}, {"budget_s": None}, {"budget_s": manifest["budget_s"] + 1}):
            bad = dict(manifest, **change)
            bad["manifest_sha256"] = ep.run_manifest_digest(bad)
            with self.assertRaises(ep.CredentialError):
                ed._bind_collection(reader, fetch, self.plan, run_id, manifest=bad)
        self.assertEqual(reader._runner.call_count, 2)

    def test_full_single_mode_run(self):
        before = self.protected_snapshot()
        code, out, err = self.do_run(self.cred)
        self.assertEqual(code, 0, out + err)
        run_dir = self.only_run()
        record = ep.RunRecord(run_dir)
        summary = record.summary()
        self.assertEqual((summary["measurement_exit_code"], summary["audit_exit_code"], summary["scientific_verdict"]),
                         (0, 0, "PASS"))
        self.assertTrue(record.is_sealed())
        self.assertEqual(len(list((run_dir / "results").glob("*.json"))), len(self.keys))
        self.assertEqual(len(self.dispatch_log()), 1)
        self.assertEqual(self.dispatch_log()[0]["keys"], len(self.keys))
        self.assertTrue((run_dir / "first_check.json").is_file())
        manifest = record.read_manifest()
        self.assertEqual((manifest["kind"], manifest["mode"], manifest["plan_id"]), ("run", "15W", self.plan["plan_id"]))
        lock = self.layout.run_root() / ".dispatch.lock"
        self.assertFalse(lock.exists())
        archived = list(self.layout.run_root().glob(".dispatch.lock.released.*.json"))
        self.assertEqual(json.loads(archived[0].read_text(encoding="utf-8"))["exit_code"], 0)
        self.assertEqual(self.protected_snapshot(), before)
        self.assertEqual([p.name for p in self.layout.root.iterdir() if p.is_dir()].count("run"), 1)

    def test_run_never_happens_twice_in_one_mode_dir(self):
        self.assertEqual(self.do_run(self.cred)[0], 0)
        run_id = self.only_run().parent.name
        code, out, err = self.do_run(self.cred, extra=("--resume-run", run_id))
        self.assertEqual(code, 1)
        self.assertEqual(self.only_rejection(), "E_RESUME_SEALED")
        self.assertEqual(len(self.dispatch_log()), 1)

    def test_credential_defects_are_rejected_before_any_connection(self):
        tampered = json.loads(self.cred.read_text(encoding="utf-8"))
        tampered["host"] = "forged"
        forged = write(self.tmp / "forged.json", json.dumps(tampered))
        code, _, _ = self.do_run(forged)
        self.assertEqual((code, self.only_rejection()), (1, "E_CRED_TAMPERED"))
        self.assertEqual(self.dispatch_log(), [])
        self.assertEqual(self.run_dirs(), [])
        for path, expect in ((self.tmp / "missing.json", "E_CRED_UNREADABLE"),):
            for old in (self.layout.run_root() / "_rejected",):
                for p in old.glob("*.json"):
                    p.unlink()
            code, _, _ = self.do_run(path)
            self.assertEqual((code, self.only_rejection()), (1, expect))

    def test_expired_credential(self):
        later = ed._now() + timedelta(seconds=self.plan["budget"]["credential_ttl_s"] + 600)
        with mock.patch.object(ed, "_now", return_value=later):
            code, _, _ = self.do_run(self.cred)
        self.assertEqual((code, self.only_rejection()), (1, "E_CRED_EXPIRED"))
        self.assertEqual(self.dispatch_log(), [])

    def test_wrong_physical_mode_is_not_dispatched(self):
        self.set_sim("15W", {"wrong_mode": True})
        code, _, _ = self.do_run(self.cred)
        self.assertEqual((code, self.only_rejection()), (1, "E_WRONG_MODE"))
        self.assertEqual(self.dispatch_log(), [])
        self.assertEqual(self.run_dirs(), [])

    def test_code_changed_after_verification(self):
        write(self.root / "scripts/network_training/neural/model.py", "REG = {'new': 1}\n")
        code, _, _ = self.do_run(self.cred)
        self.assertEqual((code, self.only_rejection()), (1, "E_CODE_CHANGED"))
        self.assertEqual(self.dispatch_log(), [])

    def test_docs_change_neither_blocks_verification_nor_run(self):
        write(self.root / "doc/new-report.md", "written after the freeze\n")
        board = ep.layer_digests(ep.code_digest_layers(self.root))
        frozen = self.freeze["digests"]["code"]
        self.assertNotEqual(board["snapshot"], frozen["snapshot"])
        self.set_sim("15W", {"drift_digest": {"code": board}})
        cred = self.issue()
        write(self.root / "doc/readme.md", "edited after verification\n")
        rc, out, err = self.do_run(cred)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(len(self.dispatch_log()), 1)

    def test_changed_code_identity_is_refused_on_both_sides(self):
        frozen = self.freeze["digests"]["code"]
        for layer in ep.CODE_IDENTITY:
            with self.subTest(board=layer):
                self.set_sim("15W", {"drift_digest": {"code": {**frozen, layer: "9" * 64}}})
                rc, _, err = self.verify()
                self.assertEqual(rc, 1)
                self.assertIn("E_V1_DEPLOYED_DIGEST", err)
                rc, _, err = self.do_run(self.cred)
                self.assertEqual(rc, 1)
                self.assertIn("E_DIGEST_MISMATCH", err)
        self.set_sim("15W")
        path = self.root / "scripts/remote_workflow/jetson_pack/measurement/telemetry_collector.py"
        for target in (path, self.root / "scripts/remote_workflow/mystery.py"):
            original = target.read_bytes() if target.is_file() else None
            write(target, "changed = 1\n")
            with self.subTest(local=target.name):
                rc, _, err = self.do_run(self.cred)
                self.assertEqual(rc, 1)
                self.assertIn("E_CODE_CHANGED", err)
            target.write_bytes(original) if original is not None else target.unlink()
        self.assertEqual(self.dispatch_log(), [])
        self.assertEqual(self.run_dirs(), [])

    def test_pilot_plan_cannot_run(self):
        code, _, err = self.do_run(self.cred, plan_path=self.pilot_path)
        self.assertEqual(code, 1)
        self.assertIn("E_PILOT_REJECTED", err)
        self.assertEqual(self.dispatch_log(), [])

    def test_live_lock_blocks_a_second_writer(self):
        holder = ep.ExclusiveLock(self.layout.run_root() / ".dispatch.lock", run_id="other-run", session="other",
                                  guard=self.layout.guard).acquire()
        try:
            code, _, _ = self.do_run(self.cred)
        finally:
            holder.release(0)
        self.assertEqual((code, self.only_rejection()), (1, "LOCK_HELD"))
        self.assertEqual(self.dispatch_log(), [])
        self.assertEqual(self.run_dirs(), [])

    def test_dead_holder_lock_is_reclaimed(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        write(self.layout.run_root() / ".dispatch.lock",
              json.dumps({"pid": child.pid, "boot_id": ep.DEFAULT_PROBE.boot_id(), "start_identity": "x"}))
        self.assertEqual(self.do_run(self.cred)[0], 0)
        self.assertEqual(len(list(self.layout.run_root().glob(".dispatch.lock.stale.*"))), 1)

    def test_second_mode_requires_a_verified_first_mode(self):
        cred10 = self.issue_10()
        code, _, _ = self.do_run(cred10, mode="10W")
        self.assertEqual((code, self.only_rejection()), (1, "E_PREVIOUS_MODE_UNVERIFIED"))
        self.assertEqual(self.dispatch_log(), [])
        # 15W run that failed (abnormal exit) is not an acceptable predecessor
        self.set_sim("15W", {"abnormal_exit": True})
        self.assertEqual(self.do_run(self.cred)[0], 1)
        bad_run = self.only_run("15W").parent.name
        for p in (self.layout.run_root() / "_rejected").glob("*.json"):
            p.unlink()
        self.set_sim("10W")
        code, _, _ = self.do_run(cred10, mode="10W", extra=("--previous-run", bad_run))
        self.assertEqual((code, self.only_rejection()), (1, "E_PREVIOUS_MODE_UNVERIFIED"))
        self.assertEqual(len(self.dispatch_log()), 1)                      # only the failed 15W job

    def test_second_mode_runs_after_first_mode_is_sealed_and_reviewed(self):
        cred10 = self.issue_10()
        self.assertEqual(self.do_run(self.cred)[0], 0)
        first = self.only_run("15W").parent.name
        self.set_sim("10W")
        code, out, err = self.do_run(cred10, mode="10W", extra=("--previous-run", first))
        self.assertEqual(code, 0, out + err)
        self.assertEqual(len(self.dispatch_log()), 2)
        self.assertEqual(len(self.run_dirs("10W")), 1)

    def issue_10(self):
        self.set_sim("10W")
        path = self.issue("10W")
        self.set_sim("15W")
        return path

    # -- failures and recovery ------------------------------------------------------------
    def test_refetch_interrupted_again_keeps_the_same_job_without_a_cache(self):
        self.set_sim("15W", {"disconnect_on_fetch": True})
        self.assertEqual(self.do_run(self.cred)[0], 1)
        run = self.only_run()
        original = self.dispatch_log()[0]["job_id"]
        resume = ("--resume-run", run.parent.name)
        self.assertFalse((run / "transfer_pending.json").exists())
        measurement = run / "segments/seg_001/measurement_exit.json"
        before = measurement.read_bytes()
        self.set_sim("15W")
        with mock.patch.object(ep.RunRecord, "record_delivery", side_effect=KeyboardInterrupt):
            self.assertEqual(self.do_run(self.cred, extra=resume)[0], 1)
        self.assertEqual(ep.collect_results(run), {})
        rc, _, err = self.do_run(self.cred, extra=resume)
        self.assertEqual(rc, 0, err)
        self.assertEqual(measurement.read_bytes(), before)
        self.assertEqual(len(self.dispatch_log()), 1)
        self.assertEqual(ep.RunRecord(run).segments(), [1])
        rc, out, err = run_main("status", "--plan", str(self.plan_path), "--mode", "15W",
                                "--run", run.parent.name, "--simulate-device", str(self.sim),
                                project_root=self.root)
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["latest_job_id"], original)
        self.assertFalse(json.loads(out)["transfer_pending"])

    def test_corrupt_transfer_does_not_publish_partial_index(self):
        self.set_sim("15W", {"corrupt_fetch_once": True})
        self.assertEqual(self.do_run(self.cred)[0], 1)
        run = self.only_run()
        self.assertEqual(ep.collect_results(run), {})
        rc, _, err = self.do_run(self.cred, extra=("--resume-run", run.parent.name))
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(self.dispatch_log()), 1)
        self.assertTrue(ep.RunRecord(run).is_sealed())

    def test_final_segment_over_budget_cannot_pass_or_seal(self):
        cap = ep.mode_hard_cap_s(self.plan, "15W")
        self.set_sim("15W", {"abnormal_exit": True, "elapsed_s": cap - 1})
        self.assertEqual(self.do_run(self.cred)[0], 1)
        record = ep.RunRecord(self.only_run())
        self.set_sim("15W", {"elapsed_s": 1.25})
        code, _, err = self.do_run(self.cred, extra=("--resume-run", record.dir.parent.name))
        self.assertEqual(code, 1)
        self.assertIn("E_RUN_BUDGET", err)
        self.assertFalse(record.is_sealed())
        self.assertNotEqual(record.summary()["scientific_verdict"], "PASS")
        self.assertEqual(record.summary()["measurement_exit_code"], 0)
        self.assertEqual(record.summary()["audit_exit_code"], 1)

    def test_resume_only_gets_unused_run_budget(self):
        cap = ep.mode_hard_cap_s(self.plan, "15W")
        budgets = []
        class Capture(ed.SimulatedDevice):
            def dispatch_run(self, spec):
                budgets.append(spec["remaining_budget_s"])
                return super().dispatch_run(spec)

        factory = lambda *a, **kw: Capture(self.sim)
        self.set_sim("15W", {"abnormal_exit": True, "elapsed_s": cap-3.25})
        self.assertEqual(self.do_run(self.cred, device_factory=factory)[0], 1)
        resume = ("--resume-run", self.only_run().parent.name)
        self.set_sim("15W", {"abnormal_exit": True, "elapsed_s": 3.25})
        self.assertEqual(self.do_run(self.cred, device_factory=factory, extra=resume)[0], 1)
        self.set_sim("15W")
        code, _, err = self.do_run(self.cred, device_factory=factory, extra=resume)
        self.assertEqual(code, 1)
        self.assertIn("E_RUN_BUDGET", err)
        self.assertEqual(budgets, [cap, 3.25])

    def test_closed_audit_failure_never_becomes_a_transfer_or_new_job(self):
        self.set_sim("15W", {"cooldown_exceeded": True})
        self.assertEqual(self.do_run(self.cred)[0], 1)
        run = self.only_run()
        self.set_sim("15W")
        code, _, err = self.do_run(self.cred, extra=("--resume-run", run.parent.name))
        self.assertEqual(code, 1)
        self.assertIn("E_RESUME_UNVERIFIED", err)
        self.assertEqual(len(self.dispatch_log()), 1)

    def test_changed_valid_count_cannot_publish_any_key_or_redispatch(self):
        class ExtraValid(ed.SimulatedDevice):
            def fetch_results(self, *args, **kwargs):
                data = super().fetch_results(*args, **kwargs)
                data["entries"].append(dict(data["entries"][0], key=["foreign"]))
                data["sealed_sha256"] = ep.canonical_sha256(data["entries"])
                return data

        for attempt in range(2):
            resume = ("--resume-run", self.only_run().parent.name) if attempt else ()
            code, _, err = self.do_run(self.cred, extra=resume, device_factory=lambda *a, **kw: ExtraValid(self.sim))
            self.assertEqual(code, 1)
            self.assertIn("completed_keys", err)
            self.assertEqual(ep.collect_results(self.only_run()), {})
            self.assertEqual(len(self.dispatch_log()), 1)

    def test_read_legacy_pending_measurement_then_finish_in_place(self):
        self.set_sim("15W", {"disconnect_on_fetch": True})
        self.assertEqual(self.do_run(self.cred)[0], 1)
        record = ep.RunRecord(self.only_run())
        original = record.dir / "segments/seg_001/measurement_exit.json"
        data = json.loads(original.read_text())
        data["detail"]["transfer_pending"] = True
        original.write_text(json.dumps(data))
        record.record_audit_exit(1, 1, {"transfer_pending": True})
        record.record_scientific_verdict(1, "UNVERIFIED")
        self.set_sim("15W")
        code, _, err = self.do_run(self.cred, extra=("--resume-run", record.dir.parent.name))
        self.assertEqual(code, 0, err)
        self.assertEqual(record.segments(), [1])
        self.assertEqual(record.summary()["audit_exit_code"], 0)
        self.assertEqual(json.loads(original.read_text()), data)
        self.assertEqual(len(self.dispatch_log()), 1)

    def test_complete_keys_never_replace_failed_exits_on_resume(self):
        class FailedJob(ed.SimulatedDevice):
            def run_status(self, *args, **kwargs):
                status = super().run_status(*args, **kwargs)
                if status["state"] == "COMPLETED":
                    status.update(state="FAILED", measurement_exit=137, measurement_exit_code=137)
                return status

            def fetch_results(self, *args, **kwargs):
                data = super().fetch_results(*args, **kwargs)
                return dict(data, measurement_exit=137, measurement_exit_code=137)

        class ExtraKey(ed.SimulatedDevice):
            def fetch_results(self, *args, **kwargs):
                data = super().fetch_results(*args, **kwargs)
                data["entries"].append(dict(data["entries"][0], key=["foreign"], valid=False))
                data["sealed_sha256"] = ep.canonical_sha256(data["entries"])
                return data

        for i, (device, exits) in enumerate(((FailedJob, (137, 0)), (ExtraKey, (0, 1))), 1):
            with self.subTest(device=device):
                rc, _, err = self.do_run(self.cred, device_factory=lambda *a, **kw: device(self.sim))
                self.assertEqual(rc, 1, err)
                run_id = self.dispatch_log()[-1]["job_id"].rsplit("-15W-seg", 1)[0]
                record = ep.RunRecord(self.layout.run_dir(run_id, "15W"))
                self.assertEqual(len(ep.collect_results(record.dir)), len(self.keys))
                rc, _, err = self.do_run(self.cred, extra=("--resume-run", run_id))
                self.assertEqual(rc, 1)
                self.assertIn("E_RESUME_UNVERIFIED", err)
                self.assertEqual(record.segments(), [1])
                self.assertFalse(record.is_sealed())
                summary = record.summary()
                self.assertEqual((summary["measurement_exit_code"], summary["audit_exit_code"]), exits)
                self.assertNotEqual(summary["scientific_verdict"], "PASS")
                self.assertEqual(len(self.dispatch_log()), i)

    def test_only_explicit_matching_terminal_status_can_supply_measurement_exit(self):
        status = dict(job_id="job", state="COMPLETED", measurement_exit=0)
        for change in (dict(job_id="other"), dict(state="UNKNOWN"), dict(state="FAILED"),
                       dict(measurement_exit=None), dict(measurement_exit=False), dict(measurement_exit_code=137)):
            with self.subTest(change=change), self.assertRaises(ep.ResumeError):
                ed._extract_measurement_exit({"measurement_exit": 0}, {**status, **change}, "job")
        with self.assertRaises(ep.ResumeError):
            ed._extract_measurement_exit({"measurement_exit": 137}, status, "job")

    def test_abnormal_exit_records_three_states_and_resume_fills_only_missing_keys(self):
        self.set_sim("15W", {"abnormal_exit": True})
        code, out, err = self.do_run(self.cred)
        self.assertEqual(code, 1)
        run_dir = self.only_run()
        record = ep.RunRecord(run_dir)
        summary = record.summary()
        self.assertEqual((summary["measurement_exit_code"], summary["audit_exit_code"], summary["scientific_verdict"]),
                         (137, 1, "PARTIAL"))
        self.assertFalse(record.is_sealed())
        done = len(list((run_dir / "results").glob("*.json")))
        self.assertEqual(done, len(self.keys) // 2)
        first_check = (run_dir / "first_check.json").read_bytes()
        first_segment = (run_dir / "segments/seg_001/measurement_exit.json").read_bytes()
        # the original lock is released with a non-zero exit code
        archived = sorted(self.layout.run_root().glob(".dispatch.lock.released.*.json"))
        self.assertEqual(json.loads(archived[-1].read_text(encoding="utf-8"))["exit_code"], 1)
        # resume on a healthy device
        self.set_sim("15W")
        code, out, err = self.do_run(self.cred, extra=("--resume-run", run_dir.parent.name))
        self.assertEqual(code, 0, out + err)
        log = self.dispatch_log()
        self.assertEqual([entry["keys"] for entry in log], [len(self.keys), len(self.keys) - done])
        self.assertEqual(len(list((run_dir / "results").glob("*.json"))), len(self.keys))
        self.assertEqual((run_dir / "first_check.json").read_bytes(), first_check)
        self.assertEqual((run_dir / "segments/seg_001/measurement_exit.json").read_bytes(), first_segment)
        self.assertEqual(ep.RunRecord(run_dir).summary()["measurement_exit_code"], 0)
        events = (run_dir / "resume_environment.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(events), 1)
        self.assertEqual(json.loads(events[0])["environment"]["mode"], "15W")

    def test_result_defects_fail_the_audit(self):
        cases = {"duplicate_key": "E_AUDIT_DUPLICATE_VALID_KEY", "wrong_result_sha": "E_AUDIT_SEALED_DIGEST",
                 "cooldown_exceeded": "E_AUDIT_INVALID_ATTEMPT"}
        for fault, defect in cases.items():
            with self.subTest(fault):
                for p in self.layout.run_root().glob("*"):
                    if p.is_dir() and p.name != "_rejected":
                        import shutil
                        shutil.rmtree(p)
                for p in self.sim.joinpath("state").glob("*"):
                    shutil_rm(p)
                self.set_sim("15W", {fault: True})
                code, out, err = self.do_run(self.cred)
                self.assertEqual(code, 1)
                self.assertIn(defect, err)
                summary = ep.RunRecord(self.only_run()).summary()
                self.assertEqual(summary["audit_exit_code"], None if fault == "wrong_result_sha" else 1)
                self.assertEqual(summary["measurement_exit_code"], 0)
                self.assertNotEqual(summary["scientific_verdict"], "PASS")

    def test_lost_link_after_dispatch_attaches_to_the_original_job(self):
        self.set_sim("15W", {"disconnect_after_dispatch": True})
        code, out, err = self.do_run(self.cred)
        self.assertEqual(code, 0, out + err)
        self.assertEqual(len(self.dispatch_log()), 1)                       # never relaunched

    def test_lost_link_before_job_exists_resumes_without_duplicates(self):
        self.set_sim("15W", {"disconnect_on_call": 4})                      # probe, pre-lock status, seg status, dispatch
        code, out, err = self.do_run(self.cred)
        self.assertEqual(code, 1)
        self.assertEqual(self.dispatch_log(), [])
        run_id = self.only_run().parent.name
        self.assertIn(f"status --plan {self.plan_path} --mode 15W --run {run_id}", err)
        self.assertNotIn("--resume-run", err)
        code, out, err = self.do_run(self.cred, extra=("--resume-run", run_id))
        self.assertEqual(code, 0, out + err)
        self.assertEqual(len(self.dispatch_log()), 1)
        self.assertEqual(ep.RunRecord(self.only_run()).segments(), [1])      # the unfinished segment was adopted

    def test_ctrl_c_requests_abort_and_prints_only_a_read_only_status_command(self):
        self.set_sim("15W", {"running_forever": True})
        with mock.patch.object(ed, "POLL_SLEEP", side_effect=KeyboardInterrupt), \
                mock.patch.object(ed, "_safe_abort_remote_job") as abort:
            rc, _, err = self.do_run(self.cred)
        self.assertEqual(rc, 1)
        abort.assert_called_once()
        self.assertIn("abort", err)
        self.assertNotIn("--resume-run", err)
        cmd = shlex.split(err.splitlines()[-1])
        self.assertEqual(cmd[:4], ["./scripts/run.sh", "base_pack", "edge-benchmark", "status"])
        self.assertIn("--simulate-device", cmd)
        rc, out, _ = run_main(*cmd[3:], project_root=self.root)
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["run_id"], self.only_run().parent.name)
        self.assertEqual(len(self.dispatch_log()), 1)

    def test_running_job_is_never_redispatched(self):
        self.set_sim("15W", {"running_forever": True})
        with mock.patch.object(ed, "MAX_POLLS", 3):
            code, out, err = self.do_run(self.cred)
            self.assertEqual(code, 1)
            self.assertEqual(len(self.dispatch_log()), 1)
            run_id = self.only_run().parent.name
            code, out, err = self.do_run(self.cred, extra=("--resume-run", run_id))
        self.assertEqual(code, 1)
        self.assertIn("NOT redispatched", err)
        self.assertIn("status --plan", err)
        self.assertNotIn("--resume-run", err)
        self.assertEqual(len(self.dispatch_log()), 1)
        self.assertEqual(ep.RunRecord(self.only_run()).summary()["measurement_exit_code"], None)

    def test_resume_refusals(self):
        code, _, _ = self.do_run(self.cred, extra=("--resume-run", "run-does-not-exist"))
        self.assertEqual((code, self.only_rejection()), (1, "E_RESUME_NO_RUN"))
        self.set_sim("15W", {"abnormal_exit": True})
        self.do_run(self.cred)
        run_dir = self.only_run()
        run_id = run_dir.parent.name
        for p in (self.layout.run_root() / "_rejected").glob("*.json"):
            p.unlink()
        manifest_path = run_dir / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["expected_count"] += 1
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.set_sim("15W")
        code, _, _ = self.do_run(self.cred, extra=("--resume-run", run_id))
        self.assertEqual((code, self.only_rejection()), (1, "E_RESUME_MANIFEST_TAMPERED"))
        self.assertEqual(len(self.dispatch_log()), 1)

    def test_cross_batch_resume_is_refused(self):
        self.set_sim("15W", {"abnormal_exit": True})
        self.do_run(self.cred)
        run_dir = self.only_run()
        copy_dir = self.layout.run_root() / "run-copied-0001"
        import shutil
        shutil.copytree(run_dir.parent, copy_dir)
        self.set_sim("15W")
        for p in (self.layout.run_root() / "_rejected").glob("*.json"):
            p.unlink()
        code, _, _ = self.do_run(self.cred, extra=("--resume-run", "run-copied-0001"))
        self.assertEqual((code, self.only_rejection()), (1, "E_RESUME_CROSS_BATCH"))
        self.assertEqual(len(self.dispatch_log()), 1)

    def test_nothing_is_written_to_protected_or_historic_locations(self):
        before = self.protected_snapshot()
        self.do_run(self.cred)
        self.assertEqual(self.protected_snapshot(), before)
        data = self.root / "output/data"
        self.assertEqual(sorted(p.name for p in data.iterdir()),
                         ["topic11-jetson-edge-summary", "topic11-jetson-supplement-r2"])


def shutil_rm(path: Path) -> None:
    import shutil
    shutil.rmtree(path) if path.is_dir() else path.unlink()


# ---------------------------------------------------------------------------
class SshGuardTests(unittest.TestCase):
    def test_every_action_is_refused_without_an_assignment(self):
        runner = mock.Mock()
        device = ed.SshDevice("jetson", r2_id=R2_ID, runner=runner)
        calls = [lambda: device.probe(), lambda: device.run_step("V1", {}), lambda: device.pilot_collect({}),
                 lambda: device.dispatch_run({"job_id": "j"}), lambda: device.run_status("j"),
                 lambda: device.fetch_results("j"), lambda: device.fetch_manifest("run")]
        for call in calls:
            with self.assertRaises(ed.ConnectionNotAuthorized):
                call()
        runner.assert_not_called()

    def test_command_construction(self):
        device = ed.SshDevice("jetson", r2_id=R2_ID, runner=mock.Mock())
        argv = device.build_command("step")
        self.assertEqual(argv[0], "ssh")
        self.assertIn("BatchMode=yes", argv)
        self.assertIn("jetson", argv)
        self.assertIn(f"cd {ep.JETSON_ROOT / 'project'} &&", argv[-1])
        with self.assertRaises(ed.ConnectionNotAuthorized):
            ed.SshDevice("jetson", r2_id=R2_ID, remote_project_root="/other")
        self.assertIn("scripts.remote_workflow.jetson_pack.benchmark.runner verification-step --req-json -", argv[-1])
        self.assertTrue(all(device.build_command(a)[-1] for a in ed.RUNNER_SUBCOMMANDS))

    def test_authorised_calls_use_the_injected_runner_only(self):
        reply = mock.Mock(returncode=0, stdout=json.dumps({"mode": "15W"}), stderr="")
        runner = mock.Mock(return_value=reply)
        device = ed.SshDevice("jetson", r2_id=R2_ID, runner=runner)
        device._authorise = mock.Mock()
        self.assertEqual(device.probe(), {"mode": "15W"})
        self.assertEqual(runner.call_count, 1)
        self.assertEqual(runner.call_args.args[0][0], "ssh")
        runner.return_value = mock.Mock(returncode=255, stdout="", stderr="Connection timed out")
        with self.assertRaises(ed.DeviceDisconnected):
            device.probe()
        runner.return_value = mock.Mock(returncode=3, stdout="", stderr="bad step")
        with self.assertRaises(ed.DeviceError):
            device.run_step("V1", {})
        runner.return_value = mock.Mock(returncode=0, stdout="not json", stderr="")
        with self.assertRaises(ed.DeviceError):
            device.probe()
        runner.side_effect = OSError("no ssh binary")
        with self.assertRaises(ed.DeviceDisconnected):
            device.probe()

    def test_default_factory_builds_ssh_device_only_without_simulation(self):
        args = mock.Mock(simulate_device=None)
        device = ed.default_device_factory(args, r2_id=R2_ID, project_root=PROJECT)
        self.assertIsInstance(device, ed.SshDevice)
        self.assertFalse(device.is_simulated)
        with mock.patch.object(ed.subprocess, "run", side_effect=AssertionError("must not connect")):
            with self.assertRaises(ed.ConnectionNotAuthorized):
                device.probe()

    def test_ssh_device_payloads_match_interface_contract_section_5(self):
        captured = []

        def fake_runner(argv, *, input, **kwargs):
            captured.append((argv, json.loads(input)))
            reply = {"status": "PASS", "job_id": json.loads(input).get("job_id"), "sealed_sha256": ep.canonical_sha256([])}
            return mock.Mock(returncode=0, stdout=json.dumps(reply), stderr="")

        device = ed.SshDevice(
            "jetson", r2_id=R2_ID, runner=fake_runner,
            project_root="/remote/proj", bundle_dir="/remote/bundle",
        )
        device._authorise = mock.Mock()
        device.probe(mode="15W", plan_id="p" * 64, plan_path="/remote/plan.json", fixture_mode=True)
        device.run_step("V1", {"mode": "15W", "plan_path": "/remote/plan.json", "fixture_mode": True})
        device.pilot_collect({"mode": "15W", "plan_path": "/remote/plan.json", "fixture_mode": True})
        device.dispatch_run({"job_id": "job-1", "mode": "15W", "plan_path": "/remote/plan.json", "fixture_mode": True})
        device.run_status("job-1", run_id="run-1", mode="15W")
        device.fetch_results("job-1", run_id="run-1", mode="15W", keys=[["15W", 1, "latency", "cpu1", "cpk"]])
        device.fetch_manifest("run", job_id="job-1", run_id="run-1", mode="15W")
        # Real SSH transport MUST always enforce fixture_mode=False and forward context fields
        for idx in (0, 1, 2, 3):
            payload = captured[idx][1]
            self.assertIs(payload["fixture_mode"], False, (idx, payload))
            self.assertEqual(payload["project_root"], "/remote/proj")
            self.assertEqual(payload["plan_path"], "/remote/plan.json")
            self.assertEqual(payload["bundle_dir"], "/remote/bundle")
        self.assertEqual(captured[0][1]["mode"], "15W")
        self.assertEqual(captured[0][1]["plan_id"], "p" * 64)
        self.assertEqual(captured[3][1]["execution_env"], "formal")
        self.assertEqual(captured[4][1], {"r2_id": R2_ID, "job_id": "job-1", "run_id": "run-1", "mode": "15W"})
        self.assertEqual(captured[5][1]["scope"], "results")
        self.assertEqual(captured[5][1]["job_id"], "job-1")
        self.assertEqual(captured[6][1]["scope"], "manifest")
        self.assertEqual(captured[6][1]["manifest_scope"], "run")


class Stage2HardeningTests(Env):
    def load(self, path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def test_simulated_credential_rejected_by_real_ssh_run_even_with_override_flag(self):
        sim_cred = self.issue("15W")

        with mock.patch.object(ed.subprocess, "run", side_effect=AssertionError("real ssh must never be called")):
            for extra in ((), ("--allow-simulated-credential",)):
                with self.subTest(extra=extra):
                    code, out, err = run_main(
                        "run", "--plan", str(self.plan_path), "--mode", "15W",
                        "--verification", str(sim_cred),
                        *extra, project_root=self.root, allow_simulated_credential=True,
                    )
                    self.assertEqual(code, 1)
                    self.assertIn("E_SIMULATED_CREDENTIAL_REJECTED", err)
        # Production run directory must remain empty (only _rejected recorded if any, zero actual run_ids)
        prod_run = self.prod_layout.root / "run"
        actual_prod_runs = [p for p in prod_run.glob("*/15W") if p.parent.name != "_rejected"] if prod_run.is_dir() else []
        self.assertEqual(actual_prod_runs, [])

    def test_simulated_credential_rejected_on_simulated_device_without_explicit_allow(self):
        sim_cred = self.issue("15W")
        code, out, err = self.do_run(sim_cred, allow_simulated_credential=False)
        self.assertEqual(code, 1)
        self.assertIn("E_SIMULATED_CREDENTIAL_REJECTED", err)
        self.assertEqual(self.dispatch_log(), [])
        self.assert_production_trees_untouched()

    def test_verification_records_actual_observed_digests_and_rejects_drift_and_stubs(self):
        # 1. Board digest drift is recorded truthfully (not copied from freeze) and fails V1
        self.set_sim("15W", {"drift_digest": {"weights": "9" * 64}})
        code, out, err = self.verify()
        self.assertEqual(code, 1)
        (path,) = self.credential_paths()
        cred = self.load(path)
        self.assertEqual(cred["status"], "FAIL")
        self.assertEqual(cred["digests"]["weights"], "9" * 64)
        self.assertNotEqual(cred["digests"]["weights"], self.freeze["digests"]["weights"])
        # 2. Bare {"status":"PASS"} raw evidence stub rejected at V3
        self.set_sim("15W", {"stub_evidence": "V3"})
        before = set(self.credential_paths())
        code, out, err = self.verify()
        self.assertEqual(code, 1)
        (stub_path,) = set(self.credential_paths()) - before
        self.assertEqual(self.load(stub_path)["checks"]["V3"]["status"], "FAIL")
        self.assertIn("E_EVIDENCE_STUB", err)
        # 3. Missing raw evidence rejected at V3
        self.set_sim("15W", {"missing_evidence": "V3"})
        before = set(self.credential_paths())
        code, out, err = self.verify()
        self.assertEqual(code, 1)
        (miss_path,) = set(self.credential_paths()) - before
        self.assertEqual(self.load(miss_path)["checks"]["V3"]["status"], "FAIL")
        self.assertIn("E_EVIDENCE_MISSING", err)

    def test_v7_queries_independent_haiqin_verifier_and_real_device_requires_it(self):
        calls = []

        def bad_haiqin(ctx):
            calls.append(ctx["verification_id"])
            files = {k: dict(v) for k, v in ctx["local_manifest"].items()}
            first = sorted(files)[0]
            files[first]["sha256"] = "f" * 64
            return {"files": files}

        code, out, err = self.verify(haiqin_verifier=bad_haiqin)
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 1)
        self.assertIn("E_V7_THREE_END", err)

        def good_haiqin(ctx):
            calls.append(ctx["verification_id"])
            return {"files": {k: dict(v) for k, v in ctx["local_manifest"].items()}}

        code, out, err = self.verify(haiqin_verifier=good_haiqin)
        self.assertEqual(code, 0, err)
        self.assertEqual(len(calls), 2)

        # Real (non-simulated) device WITHOUT haiqin_verifier MUST fail V7 even if Jetson returns manifests.haiqin!
        class FakeRealDevice:
            name = "fake-real"
            is_simulated = False

            def __init__(self, root):
                self._inner = ed.SimulatedDevice(root)

            def probe(self, **kw):
                return {**self._inner.probe(**kw), "simulated": False}

            def run_step(self, step, payload):
                res = self._inner.run_step(step, payload)
                if step == "V7":
                    jetson_m = dict(res.get("manifests", {}).get("jetson", {}))
                    res["manifests"] = {"jetson": jetson_m, "haiqin": jetson_m}  # Jetson tries to self-attest haiqin!
                return res

            def close(self):
                self._inner.close()

        code, out, err = run_main(
            "verification", "--plan", str(self.plan_path), "--mode", "15W",
            project_root=self.root,
            device_factory=lambda *a, **kw: FakeRealDevice(self.sim),
        )
        self.assertEqual(code, 1)
        self.assertIn("E_V7_NO_HAIQIN_VERIFIER", err)
        # With an independent haiqin_verifier, a real device issues a formal real-device PASS credential!
        code, out, err = run_main(
            "verification", "--plan", str(self.plan_path), "--mode", "15W",
            project_root=self.root,
            device_factory=lambda *a, **kw: FakeRealDevice(self.sim),
            haiqin_verifier=good_haiqin,
        )
        self.assertEqual(code, 0, out + err)
        prod_creds = sorted((self.prod_layout.root / "verification").glob("*/verification.json"))
        pass_creds = [p for p in prod_creds if self.load(p)["status"] == "PASS"]
        self.assertEqual(len(pass_creds), 1)
        formal_cred = self.load(pass_creds[0])
        self.assertEqual((formal_cred["execution_env"], formal_cred["simulated"], formal_cred["authorizes_real_device"]),
                         ("formal", False, True))
        ep.verify_credential(
            pass_creds[0], plan=self.plan, mode="15W",
            freeze_manifest=self.freeze, freeze_manifest_sha256=self.freeze_sha,
            current_digests=self.freeze["digests"], evidence_root=pass_creds[0].parent,
            require_formal_real_device=True,
        )

    def test_pilot_task_manifest_dispatches_exact_tasks_with_bartlett_last_and_consistency(self):
        tasks = [
            _sample_task("p-bartlett-gpu", config_id="bartlett", backend="gpu_native", order=0,
                         estimated_seconds=10.0, max_seconds=60.0),
            _sample_task("p-cpk-cpu1", config_id="cpk_full", backend="cpu1", order=1,
                         estimated_seconds=10.0, max_seconds=60.0),
            _sample_task("p-cond", config_id="aca_sparse", backend="cpu1", order=2, tier="conditional",
                         estimated_seconds=10.0, max_seconds=60.0),
        ]
        pilot_plan = make_plan(kind="pilot", modes=("15W",), task_manifest=tasks)
        pilot_path = write(self.tmp / "pilot_v2.json", json.dumps(pilot_plan))
        code, out, err = run_main(
            "verification", "--profile", "pilot", "--plan", str(pilot_path), "--mode", "15W",
            "--simulate-device", str(self.sim), project_root=self.root,
        )
        self.assertEqual(code, 0, out + err)
        (mat_path,) = (self.layout.root / "pilot").glob("*/pilot_materials.json")
        mat = self.load(mat_path)
        self.assertEqual(mat["dispatched_task_ids"], ["p-cpk-cpu1", "p-bartlett-gpu"])
        self.assertEqual(mat["accepted_task_ids"], ["p-cpk-cpu1", "p-bartlett-gpu"])
        self.assertEqual(mat["task_consistency"]["status"], "PASS")
        self.assertEqual((mat["execution_env"], mat["simulated"], mat["authorizes_real_device"]),
                         ("simulation", True, False))
        self.assertTrue((mat_path.parent / "pilot_expected.csv").is_file())
        self.assert_production_trees_untouched()
        # Wrong variant reported by device MUST fail consistency check
        self.set_sim("15W", {"pilot_wrong_variant": "p-cpk-cpu1"})
        code, out, err = run_main(
            "verification", "--profile", "pilot", "--plan", str(pilot_path), "--mode", "15W",
            "--simulate-device", str(self.sim), project_root=self.root,
        )
        self.assertEqual(code, 1)

    def test_previous_mode_gate_rejects_fail_verdict_and_simulated_seal(self):
        cred15 = self.issue("15W")
        self.set_sim("10W")
        cred10 = self.issue("10W")
        self.set_sim("15W")
        # Build a sealed 15W run whose scientific_verdict is FAIL
        run_id = "run-15w-fail-0001"
        run_dir = self.layout.run_dir(run_id, "15W")
        rec = ep.RunRecord(run_dir, guard=self.layout.guard)
        rec.write_manifest(
            run_id=run_id, mode="15W", plan=self.plan, verification_id="verify-0001",
            binding=ep.build_binding(run_id=run_id, r2_id=R2_ID, plan=self.plan, freeze_manifest=self.freeze),
            expected_keys=[list(k) for k in ep.order_keys(self.plan, "15W")],
            execution_env="simulation", simulated=True,
        )
        seg = rec.begin_segment()
        rec.record_measurement_exit(seg, 0)
        rec.record_audit_exit(seg, 0)
        rec.record_scientific_verdict(seg, "FAIL", {"reason": "fidelity failure"})
        rec.seal(execution_env="simulation", simulated=True)
        # 1. A sealed FAIL never unlocks the next mode
        self.set_sim("10W")
        code, out, err = self.do_run(cred10, mode="10W", extra=("--previous-run", run_id))
        self.assertEqual(code, 1)
        self.assertIn("E_PREVIOUS_MODE_FAIL", err)
        # 2. Real-device previous_mode_gate MUST reject simulated seal even if PASS
        with self.assertRaises(ep.CredentialError) as ctx:
            ed._previous_mode_gate(self.plan, "10W", self.layout, run_id, allow_simulated=False)
        self.assertEqual(ctx.exception.code, "E_SIMULATED_CREDENTIAL_REJECTED")
        self.assertTrue(cred15)

    def test_transfer_corruption_and_disconnect_refetch_without_remeasurement(self):
        cred = self.issue("15W")
        # Scenario A: transfer digest corruption -> --resume-run re-fetches same job_id with 0 extra dispatches!
        self.set_sim("15W", {"corrupt_fetch_once": True})
        code, out, err = self.do_run(cred)
        self.assertEqual(code, 1)
        self.assertIn("E_AUDIT_SEALED_DIGEST", err)
        self.assertEqual(len(self.dispatch_log()), 1)
        run_dir = self.only_run()
        run_id = run_dir.parent.name
        record = ep.RunRecord(run_dir)
        self.assertFalse((run_dir / "transfer_pending.json").exists())
        self.assertEqual(record.summary()["measurement_exit_code"], 0)
        self.assertIsNone(record.summary()["audit_exit_code"])
        # Resume recovers via re-fetch ONLY (0 new dispatch_run calls!)
        code, out, err = self.do_run(cred, extra=("--resume-run", run_id))
        self.assertEqual(code, 0, out + err)
        self.assertEqual(len(self.dispatch_log()), 1)
        self.assertTrue(ep.RunRecord(run_dir).is_sealed())
        self.assertEqual(len(ep.collect_results(run_dir)), len(self.keys))

        # Scenario B: fetch transport disconnect -> status + fetch CLI recovers with 0 extra dispatches!
        shutil_rm(self.layout.run_root())
        shutil_rm(self.sim / "state")
        self.set_sim("15W", {"disconnect_on_fetch": True})
        code, out, err = self.do_run(cred)
        self.assertEqual(code, 1)
        self.assertIn("E_FETCH_TRANSPORT", err)
        self.assertEqual(len(self.dispatch_log()), 1)
        run_dir = self.only_run()
        run_id = run_dir.parent.name
        # `status` subcommand is read-only and reports transfer_pending=True
        code, out, err = run_main(
            "status", "--plan", str(self.plan_path), "--mode", "15W", "--run", run_id,
            "--simulate-device", str(self.sim), project_root=self.root,
        )
        self.assertEqual(code, 0, err)
        status_doc = json.loads(out)
        self.assertTrue(status_doc["transfer_pending"])
        self.assertFalse(status_doc["sealed"])
        self.assertEqual(len(self.dispatch_log()), 1)
        # Clear transport fault and invoke `fetch` subcommand -> seals with 0 extra dispatches!
        self.set_sim("15W", {})
        code, out, err = run_main(
            "fetch", "--plan", str(self.plan_path), "--mode", "15W", "--run", run_id,
            "--simulate-device", str(self.sim), project_root=self.root,
        )
        self.assertEqual(code, 0, out + err)
        self.assertEqual(len(self.dispatch_log()), 1)
        self.assertTrue(ep.RunRecord(run_dir).is_sealed())
        self.assertEqual(len(ep.collect_results(run_dir)), len(self.keys))
        # Repeat `fetch` on already-sealed run is an idempotent no-op
        code, out, err = run_main(
            "fetch", "--plan", str(self.plan_path), "--mode", "15W", "--run", run_id,
            "--simulate-device", str(self.sim), project_root=self.root,
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(len(self.dispatch_log()), 1)

    def test_double_interrupt_appends_to_interrupts_jsonl_without_crash(self):
        cred = self.issue("15W")
        self.set_sim("15W", {"running_forever": True})
        with mock.patch.object(ed, "MAX_POLLS", 2):
            code1, _, _ = self.do_run(cred)
        self.assertEqual(code1, 1)
        run_dir = self.only_run()
        run_id = run_dir.parent.name
        # Second interrupt with a different MAX_POLLS -> different reason, MUST append (never E_RECORD_EXISTS!)
        with mock.patch.object(ed, "MAX_POLLS", 3):
            code2, _, err2 = self.do_run(cred, extra=("--resume-run", run_id))
        self.assertEqual(code2, 1)
        self.assertNotIn("E_RECORD_EXISTS", err2)
        self.assertEqual(len(self.dispatch_log()), 1)
        lines = [json.loads(ln) for ln in (run_dir / "segments/seg_001/interrupts.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertNotEqual(lines[0]["reason"], lines[1]["reason"])

    def test_remote_device_busy_refuses_before_creating_run_dir(self):
        cred = self.issue("15W")
        self.set_sim("15W", {"device_busy": True})
        code, out, err = self.do_run(cred)
        self.assertEqual(code, 1)
        self.assertIn("E_DEVICE_BUSY", err)
        self.assertEqual(self.run_dirs(), [])
        self.assertEqual(self.dispatch_log(), [])

    def test_poll_backoff_uses_positive_intervals_not_busy_spin(self):
        cred = self.issue("15W")
        self.set_sim("15W", {"running_forever": True})
        sleeps = []
        with mock.patch.object(ed, "POLL_INTERVAL_S", ed.DEFAULT_POLL_INTERVAL_S), \
                mock.patch.object(ed, "POLL_SLEEP", side_effect=lambda s: sleeps.append(s)), \
                mock.patch.object(ed, "MAX_POLLS", 3):
            code, _, _ = self.do_run(cred)
        self.assertEqual(code, 1)
        self.assertEqual(len(sleeps), 3)
        self.assertTrue(all(s >= ed.DEFAULT_POLL_INTERVAL_S for s in sleeps), sleeps)
        self.assertLessEqual(sleeps[0], sleeps[-1])

    def test_unhandled_device_disconnect_during_poll_returns_structured_json(self):
        cred = self.issue("15W")

        class DroppingDevice(ed.SimulatedDevice):
            def run_status(self, job_id, *, run_id=None, mode=None):
                if self.dispatch_calls >= 1:
                    raise ed.DeviceDisconnected("hard link drop")
                return super().run_status(job_id, run_id=run_id, mode=mode)

        code, out, err = self.do_run(cred, device_factory=lambda *a, **kw: DroppingDevice(self.sim))
        self.assertEqual(code, 1)
        self.assertIn("E_DEVICE_TRANSPORT", err)
        parsed = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(parsed["code"], "E_DEVICE_TRANSPORT")
        self.assertIn("status --plan", parsed["resume_hint"])
        self.assertNotIn("--resume-run", parsed["resume_hint"])

    def test_blk04_per_mode_pilot_hard_cap_enforced_10w_vs_15w(self):
        tasks = [
            _sample_task("p-15w-1", mode="15W", config_id="cpk_full", backend="cpu1", order=0,
                         estimated_seconds=100.0, max_seconds=3500.0),
            _sample_task("p-15w-2", mode="15W", config_id="aca_sparse", backend="cpu1", order=1,
                         estimated_seconds=100.0, max_seconds=3500.0),
            _sample_task("p-10w-1", mode="10W", config_id="cpk_full", backend="cpu1", order=0,
                         estimated_seconds=100.0, max_seconds=3500.0),
            _sample_task("p-10w-2", mode="10W", config_id="aca_sparse", backend="cpu1", order=1,
                         estimated_seconds=100.0, max_seconds=3500.0),
        ]
        pilot_plan = make_plan(
            kind="pilot",
            modes=("15W", "10W"),
            task_manifest=tasks,
            budget={
                "per_item_max_s": 3600.0,
                "total_max_s": 7200.0,
                "total_max_s_by_mode": {"15W": 7200.0, "10W": 5400.0},
                "disk_max_bytes": 50 * 1024 ** 3,
                "safety_margin_frac": 0.2,
                "credential_ttl_s": 86400,
            },
        )
        pilot_path = write(self.tmp / "pilot_caps.json", json.dumps(pilot_plan))

        class FixedElapsedSimDevice(ed.SimulatedDevice):
            def pilot_collect(self, payload):
                res = super().pilot_collect(payload)
                res["elapsed_s"] = 3000.0  # 2 tasks = 6000 s (> 5400 s 10W cap, <= 7200 s 15W cap)
                return res

        # 10W MUST hard-stop at 5400 s
        self.set_sim("10W")
        code10, out10, err10 = run_main(
            "verification", "--profile", "pilot", "--plan", str(pilot_path), "--mode", "10W",
            "--simulate-device", str(self.sim), project_root=self.root,
            device_factory=lambda *a, **kw: FixedElapsedSimDevice(self.sim),
        )
        self.assertEqual(code10, 1)
        self.assertIn("E_PILOT_BUDGET", err10)
        (mat10_path,) = (self.layout.root / "pilot").glob("*/pilot_materials.json")
        mat10 = self.load(mat10_path)
        self.assertEqual(mat10["status"], "FAIL")
        self.assertEqual(mat10["hard_cap_s"], 5400.0)
        self.assertEqual(mat10["budget"]["cap_s"], 5400.0)
        self.assertTrue(any("E_PILOT_BUDGET" in e and "5400.0" in e for e in mat10["errors"]), mat10["errors"])

        # 15W MUST pass at 6000 s <= 7200 s
        self.set_sim("15W")
        before = set((self.layout.root / "pilot").glob("*/pilot_materials.json"))
        code15, out15, err15 = run_main(
            "verification", "--profile", "pilot", "--plan", str(pilot_path), "--mode", "15W",
            "--simulate-device", str(self.sim), project_root=self.root,
            device_factory=lambda *a, **kw: FixedElapsedSimDevice(self.sim),
        )
        self.assertEqual(code15, 0, out15 + err15)
        (mat15_path,) = set((self.layout.root / "pilot").glob("*/pilot_materials.json")) - before
        mat15 = self.load(mat15_path)
        self.assertEqual(mat15["status"], "PILOT")
        self.assertEqual(mat15["hard_cap_s"], 7200.0)
        self.assertEqual(mat15["budget"]["cap_s"], 7200.0)
        self.assertEqual(mat15["elapsed_s"], 6000.0)

    def test_blk01_real_device_requests_pass_context_and_never_force_fixture_mode(self):
        bundle_dir = "/opt/swellex/topic11_r2_bundle"
        formal_plan = make_plan(deps=DEPS, selection=SELECTION)
        formal_plan["bundle_dir"] = bundle_dir
        formal_plan = ep.finalize_plan(formal_plan)
        formal_path = write(self.tmp / "formal_bundle.json", json.dumps(formal_plan))
        _f_path, formal_freeze, _f_sha = ep.freeze(
            out_dir=self.prod_layout.frozen_dir(formal_plan["plan_id"]),
            guard=self.prod_layout.guard,
            project_root=self.root,
            plan=formal_plan,
            plan_files={"plan": formal_path},
            parameter_files={},
            input_signatures={"axes": "sig"},
            weights={"w": "a" * 64},
            references={"r": "b" * 64},
            engines={"e": "c" * 64},
            environment={"device": {"d": 1}, "runtime": {"r": 1}},
            preparation_validations=prep_validations(),
        )
        pilot_plan = make_plan(
            kind="pilot", modes=("15W",),
            task_manifest=[_sample_task("p-real-1", config_id="cpk_full", backend="cpu1", order=0)],
        )
        pilot_plan["bundle_dir"] = bundle_dir
        pilot_plan = ep.finalize_plan(pilot_plan)
        pilot_path = write(self.tmp / "pilot_bundle.json", json.dumps(pilot_plan))

        recorded: list[tuple[str, dict]] = []

        class RecordingRealDevice:
            name = "recording-real"
            is_simulated = False

            def __init__(self, root):
                self._inner = ed.SimulatedDevice(root)

            def probe(self, **kw):
                recorded.append(("probe", dict(kw)))
                return {
                    **self._inner.probe(**kw),
                    "simulated": False,
                    "observed_digests": dict(formal_freeze["digests"]),
                }

            def run_step(self, step, payload):
                recorded.append(("verification-step", {"step": step, **dict(payload)}))
                return self._inner.run_step(step, payload)

            def pilot_collect(self, payload):
                recorded.append(("pilot-collect", dict(payload)))
                return self._inner.pilot_collect(payload)

            def dispatch_run(self, spec):
                recorded.append(("run-dispatch", dict(spec)))
                return self._inner.dispatch_run(spec)

            def run_status(self, job_id, **kw):
                return self._inner.run_status(job_id, **kw)

            def fetch_results(self, job_id, **kw):
                return self._inner.fetch_results(job_id, **kw)

            def fetch_manifest(self, scope="manifest", **kw):
                return self._inner.fetch_manifest(scope, **kw)

            def close(self):
                self._inner.close()

        good_haiqin = lambda ctx: {"files": {k: dict(v) for k, v in ctx["local_manifest"].items()}}

        code, out, err = run_main(
            "verification", "--profile", "pilot", "--plan", str(pilot_path), "--mode", "15W",
            project_root=self.root,
            device_factory=lambda *a, **kw: RecordingRealDevice(self.sim),
        )
        self.assertEqual(code, 0, out + err)

        code, out, err = run_main(
            "verification", "--plan", str(formal_path), "--mode", "15W",
            project_root=self.root,
            device_factory=lambda *a, **kw: RecordingRealDevice(self.sim),
            haiqin_verifier=good_haiqin,
        )
        self.assertEqual(code, 0, out + err)
        (formal_cred,) = sorted((self.prod_layout.root / "verification").glob("*/verification.json"))

        code, out, err = run_main(
            "run", "--plan", str(formal_path), "--mode", "15W",
            "--verification", str(formal_cred), project_root=self.root,
            device_factory=lambda *a, **kw: RecordingRealDevice(self.sim),
        )
        # The outbound request is real, but the simulated reply cannot be sealed as formal.
        self.assertEqual(code, 1, out + err)
        self.assertIn("E_AUDIT_EVIDENCE", err)

        actions = {action for action, _ in recorded}
        self.assertEqual(actions, {"probe", "pilot-collect", "verification-step", "run-dispatch"})
        for action, payload in recorded:
            self.assertIs(payload.get("fixture_mode"), False, (action, payload))
            self.assertEqual(payload.get("project_root"), str(self.root), (action, payload))
            self.assertIn("plan_path", payload, (action, payload))
            self.assertEqual(payload.get("bundle_dir"), bundle_dir, (action, payload))
        dispatches = [payload for action, payload in recorded if action == "run-dispatch"]
        self.assertEqual(len(dispatches), 1)
        self.assertEqual(dispatches[0]["execution_env"], "formal")

        # Contrasting simulated run MUST pass fixture_mode=True and execution_env="simulation"
        sim_recorded: list[tuple[str, dict]] = []

        class RecordingSimDevice(ed.SimulatedDevice):
            def probe(self, **kw):
                sim_recorded.append(("probe", dict(kw)))
                return super().probe(**kw)

            def dispatch_run(self, spec):
                sim_recorded.append(("run-dispatch", dict(spec)))
                return super().dispatch_run(spec)

        sim_cred = self.issue("15W")
        code, out, err = self.do_run(sim_cred, device_factory=lambda *a, **kw: RecordingSimDevice(self.sim))
        self.assertEqual(code, 0, out + err)
        sim_dispatches = [payload for action, payload in sim_recorded if action == "run-dispatch"]
        self.assertEqual(len(sim_dispatches), 1)
        self.assertIs(sim_dispatches[0]["fixture_mode"], True)
        self.assertEqual(sim_dispatches[0]["execution_env"], "simulation")

    def test_obs03_pilot_include_conditional_flag_controls_conditional_tasks(self):
        tasks = [
            _sample_task("p-bartlett-gpu", config_id="bartlett", backend="gpu_native", order=0,
                         estimated_seconds=10.0, max_seconds=60.0),
            _sample_task("p-cpk-cpu1", config_id="cpk_full", backend="cpu1", order=1,
                         estimated_seconds=10.0, max_seconds=60.0),
            _sample_task("p-cond-p3", config_id="aca_sparse", backend="cpu1", order=2, tier="conditional",
                         estimated_seconds=10.0, max_seconds=60.0),
        ]
        pilot_plan = make_plan(kind="pilot", modes=("15W",), task_manifest=tasks)
        pilot_path = write(self.tmp / "pilot_cond.json", json.dumps(pilot_plan))

        # Default (without --include-conditional): excludes conditional task
        code, out, err = run_main(
            "verification", "--profile", "pilot", "--plan", str(pilot_path), "--mode", "15W",
            "--simulate-device", str(self.sim), project_root=self.root,
        )
        self.assertEqual(code, 0, out + err)
        (mat_default_path,) = (self.layout.root / "pilot").glob("*/pilot_materials.json")
        mat_default = self.load(mat_default_path)
        self.assertFalse(mat_default["include_conditional"])
        self.assertEqual(mat_default["dispatched_task_ids"], ["p-cpk-cpu1", "p-bartlett-gpu"])
        self.assertEqual(mat_default["accepted_task_ids"], ["p-cpk-cpu1", "p-bartlett-gpu"])

        # With --include-conditional: activates conditional P3 task while keeping Bartlett last
        before = set((self.layout.root / "pilot").glob("*/pilot_materials.json"))
        code, out, err = run_main(
            "verification", "--profile", "pilot", "--plan", str(pilot_path), "--mode", "15W",
            "--include-conditional", "--simulate-device", str(self.sim), project_root=self.root,
        )
        self.assertEqual(code, 0, out + err)
        (mat_cond_path,) = set((self.layout.root / "pilot").glob("*/pilot_materials.json")) - before
        mat_cond = self.load(mat_cond_path)
        self.assertTrue(mat_cond["include_conditional"])
        self.assertEqual(mat_cond["dispatched_task_ids"], ["p-cpk-cpu1", "p-cond-p3", "p-bartlett-gpu"])
        self.assertEqual(mat_cond["accepted_task_ids"], ["p-cpk-cpu1", "p-cond-p3", "p-bartlett-gpu"])
        self.assertEqual(mat_cond["task_consistency"]["status"], "PASS")
        csv_lines = (mat_cond_path.parent / "pilot_expected.csv").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(csv_lines), 4)  # header + 3 tasks

        # Live read-only check on workspace scripts/remote_workflow/jetson_pack/configs/pilot-plan.json (45 vs 52 on 15W, 26 vs 31 on 10W)
        live_pilot_path = PROJECT / "scripts/remote_workflow/jetson_pack/configs/pilot-plan.json"
        if live_pilot_path.is_file():
            live_plan = json.loads(live_pilot_path.read_text(encoding="utf-8"))
            live_layout = ep.OutputLayout(self.root, live_plan["r2_id"], simulated=True)
            for mode, default_n, full_n in (("15W", 45, 52), ("10W", 26, 31)):
                self.set_sim(mode)
                prev = set((live_layout.root / "pilot").glob("*/pilot_materials.json")) if (live_layout.root / "pilot").is_dir() else set()
                code, out, err = run_main(
                    "verification", "--profile", "pilot", "--plan", str(live_pilot_path), "--mode", mode,
                    "--simulate-device", str(self.sim), project_root=self.root,
                )
                self.assertEqual(code, 0, out + err)
                (p_def,) = set((live_layout.root / "pilot").glob("*/pilot_materials.json")) - prev
                m_def = self.load(p_def)
                self.assertEqual(len(m_def["dispatched_task_ids"]), default_n)
                self.assertEqual(len(m_def["accepted_task_ids"]), default_n)
                self.assertFalse(m_def["include_conditional"])

                prev = set((live_layout.root / "pilot").glob("*/pilot_materials.json"))
                code, out, err = run_main(
                    "verification", "--profile", "pilot", "--plan", str(live_pilot_path), "--mode", mode,
                    "--include-conditional", "--simulate-device", str(self.sim), project_root=self.root,
                )
                self.assertEqual(code, 0, out + err)
                (p_all,) = set((live_layout.root / "pilot").glob("*/pilot_materials.json")) - prev
                m_all = self.load(p_all)
                self.assertEqual(len(m_all["dispatched_task_ids"]), full_n)
                self.assertEqual(len(m_all["accepted_task_ids"]), full_n)
                self.assertTrue(m_all["include_conditional"])


class Stage2SecondRemediationDispatchTests(Env):
    """Comprehensive tests for Stage 2 Second Remediation (P0-01..P0-05, NEW-04..08, NEW-17)."""

    def load(self, path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def _phased_pilot_plan(self):
        tasks = [
            _sample_task("p0-1", phase="P0", order=0, estimated_seconds=5.0, max_seconds=30.0),
            _sample_task("p0-2", phase="P0", order=1, estimated_seconds=5.0, max_seconds=30.0, dependencies=["p0-1"]),
            _sample_task("p1-1", phase="P1", order=2, estimated_seconds=5.0, max_seconds=30.0, dependencies=["p0-2"]),
            _sample_task("p2-1", phase="P2", order=3, estimated_seconds=5.0, max_seconds=30.0, dependencies=["p1-1"]),
            _sample_task("p3-1", phase="P3", order=4, tier="conditional", estimated_seconds=5.0, max_seconds=30.0, dependencies=["p2-1"]),
        ]
        plan = make_plan(kind="pilot", modes=("15W",), task_manifest=tasks)
        path = write(self.tmp / "phased_pilot.json", json.dumps(plan))
        return plan, path

    def test_phase_subset_cannot_bypass_p0(self):
        _, path = self._phased_pilot_plan()
        rc, _, err = run_main("verification", "--profile", "pilot", "--phase", "P1", "--mode", "15W",
                              "--plan", str(path), "--simulate-device", str(self.sim), project_root=self.root)
        self.assertEqual(rc, 1)
        self.assertIn("E_PHASE_PREREQUISITE", err)

    def test_probe_rejects_wrong_template_and_missing_status_sm(self):
        probe = ed.SimulatedDevice(self.sim).probe(mode="15W")
        self.assertFalse(ed._probe_failed(probe, "15W", simulated=False))
        for key, bad in (("cuda_sm_count", 8), ("template_path", "wrong.conf"), ("status", None)):
            self.assertTrue(ed._probe_failed({**probe, key: bad}, "15W", simulated=False))

    def test_ssh_pilot_rejects_sealed_artifacts_from_a_different_pilot(self):
        task = _sample_task("task-1", phase="P0")
        identity = dict(plan_id="a" * 64, r2_id=R2_ID, pilot_id="pilot-current")
        meta = {**task, **identity, "pilot_id": "pilot-old", "schema": "topic11-pilot-result-v2",
                "fixture_mode": False, "execution_env": "pilot", "status": "PASS"}
        content = json.dumps(meta)
        reply = {"status": "PASS", "outputs": ["pilot_result.json"],
                 "output_payloads": {"pilot_result.json": content},
                 "sha256s": {"pilot_result.json": ep.sha256_bytes(content.encode())}}
        _, errors = ed._persist_and_validate_pilot_artifacts(
            local_task_dir=self.tmp, task=task, res=reply, guard=self.layout.guard,
            device=ed.SshDevice("unused", r2_id=R2_ID, runner=mock.Mock()),
            legal_skip=False, expected_identity=identity)
        self.assertIn("metadata mismatch for pilot_id", errors[0])

    def test_phase_p0_and_stop_after_phase_p0_cli_and_automatic_stop(self):
        _plan, ppath = self._phased_pilot_plan()
        # 1. --phase P0 executes ONLY P0 tasks and stops cleanly
        code, out, err = run_main(
            "verification", "--profile", "pilot", "--phase", "P0",
            "--plan", str(ppath), "--mode", "15W",
            "--simulate-device", str(self.sim), project_root=self.root,
        )
        self.assertEqual(code, 0, out + err)
        (mat_p0,) = (self.layout.root / "pilot").glob("*/pilot_materials.json")
        doc_p0 = self.load(mat_p0)
        self.assertEqual(doc_p0["phases_requested"], ["P0"])
        self.assertEqual(doc_p0["dispatched_task_ids"], ["p0-1", "p0-2"])
        self.assertEqual(doc_p0["accepted_task_ids"], ["p0-1", "p0-2"])
        self.assertEqual(doc_p0["status"], "PILOT")

        # 2. --stop-after-phase P0 also executes ONLY P0 and stops before P1-P3
        before = set((self.layout.root / "pilot").glob("*/pilot_materials.json"))
        code2, out2, err2 = run_main(
            "verification", "--profile", "pilot", "--stop-after-phase", "P0",
            "--plan", str(ppath), "--mode", "15W",
            "--simulate-device", str(self.sim), project_root=self.root,
        )
        self.assertEqual(code2, 0, out2 + err2)
        (mat_stop,) = set((self.layout.root / "pilot").glob("*/pilot_materials.json")) - before
        doc_stop = self.load(mat_stop)
        self.assertEqual(doc_stop["phases_requested"], ["P0"])
        self.assertEqual(doc_stop["dispatched_task_ids"], ["p0-1", "p0-2"])

        # 3. --phase and --stop-after-phase are mutually exclusive & require --profile pilot
        for bad_argv in (
            ["verification", "--profile", "pilot", "--phase", "P0", "--stop-after-phase", "P1", "--plan", str(ppath), "--mode", "15W"],
            ["verification", "--phase", "P0", "--plan", str(self.plan_path), "--mode", "15W"],
            ["verification", "--profile", "pilot", "--phase", "P0", "P0", "--plan", str(ppath), "--mode", "15W"],
            ["fetch", "--plan", str(self.plan_path), "--mode", "15W", "--run", "r1", "--allow-simulated-credential"],
        ):
            with self.subTest(bad_argv=bad_argv):
                c_bad, _, _ = run_main(*bad_argv, project_root=self.root)
                self.assertEqual(c_bad, 2)

    def test_p0_failure_hard_stops_before_p1_p3(self):
        _plan, ppath = self._phased_pilot_plan()
        self.set_sim("15W", {"pilot_fail_task": "p0-1"})
        code, out, err = run_main(
            "verification", "--profile", "pilot", "--plan", str(ppath), "--mode", "15W",
            "--simulate-device", str(self.sim), project_root=self.root,
        )
        self.assertEqual(code, 1)
        self.assertIn("E_PILOT_STEP:p0-1", err)
        (mat_path,) = (self.layout.root / "pilot").glob("*/pilot_materials.json")
        doc = self.load(mat_path)
        self.assertEqual(doc["dispatched_task_ids"], ["p0-1"])
        self.assertEqual(doc["task_statuses"]["p0-1"], "ENGINEERING_FAIL")
        self.assertEqual(doc["task_statuses"]["p1-1"], "STOPPED_P0_GATE")
        self.assertEqual(doc["task_statuses"]["p2-1"], "STOPPED_P0_GATE")
        self.assertIn("E_P0_HARD_STOP", doc["stop_reason"])

    def test_per_task_device_timeout_calls_abort_job_with_zero_retry(self):
        _plan, ppath = self._phased_pilot_plan()
        pilot_calls = []
        aborted = []

        class TimeoutSimDevice(ed.SimulatedDevice):
            def pilot_collect(self, payload):
                pilot_calls.append(payload["task"]["task_id"])
                raise ed.DeviceTimeout("timed out after 30.0s")

            def abort_job(self, job_id, holder=None):
                aborted.append(job_id)
                return super().abort_job(job_id, holder)

        code, out, err = run_main(
            "verification", "--profile", "pilot", "--plan", str(ppath), "--mode", "15W",
            "--simulate-device", str(self.sim), project_root=self.root,
            device_factory=lambda *a, **kw: TimeoutSimDevice(self.sim),
        )
        self.assertEqual(code, 1)
        self.assertIn("E_PILOT_TIMEOUT:p0-1", err)
        # MUST NOT retry pilot_collect on DeviceTimeout!
        self.assertEqual(pilot_calls, ["p0-1"])
        self.assertEqual(len(aborted), 1)
        self.assertIn("p0-1", aborted[0])
        (mat_path,) = (self.layout.root / "pilot").glob("*/pilot_materials.json")
        doc = self.load(mat_path)
        self.assertEqual(doc["task_statuses"]["p0-1"], "TIMEOUT")
        self.assertEqual(doc["task_statuses"]["p1-1"], "STOPPED_P0_GATE")

    def test_pre_task_remaining_budget_check_with_controllable_clock_stops_budget(self):
        tasks = [
            _sample_task("p0-1", phase="P0", order=0, estimated_seconds=10.0, max_seconds=60.0),
            _sample_task("p0-2", phase="P0", order=1, estimated_seconds=10.0, max_seconds=60.0),
        ]
        plan = make_plan(
            kind="pilot", modes=("15W",), task_manifest=tasks,
            budget={
                "per_item_max_s": 60.0, "total_max_s": 100.0, "total_max_s_by_mode": {"15W": 100.0},
                "disk_max_bytes": 50 * 1024 ** 3, "safety_margin_frac": 0.2, "credential_ttl_s": 86400,
            },
        )
        ppath = write(self.tmp / "budget_clock.json", json.dumps(plan))
        ticks = iter([0.0, 0.0, 5.0, 15.0, 15.0, 105.0])  # task 1 finishes at 15 s; before task 2 wall clock exceeds 100 s!

        class ShortSimDevice(ed.SimulatedDevice):
            def pilot_collect(self, payload):
                res = super().pilot_collect(payload)
                res["elapsed_s"] = 10.0
                return res

        with mock.patch.object(ed, "PILOT_CLOCK", side_effect=lambda: next(ticks, 105.0)):
            code, out, err = run_main(
                "verification", "--profile", "pilot", "--plan", str(ppath), "--mode", "15W",
                "--simulate-device", str(self.sim), project_root=self.root,
                device_factory=lambda *a, **kw: ShortSimDevice(self.sim),
            )
        self.assertEqual(code, 1)
        self.assertIn("E_PILOT_BUDGET_EXHAUSTED:p0-2", err)
        (mat_path,) = (self.layout.root / "pilot").glob("*/pilot_materials.json")
        doc = self.load(mat_path)
        self.assertEqual(doc["dispatched_task_ids"], ["p0-1"])
        self.assertEqual(doc["task_statuses"]["p0-1"], "PASS")
        self.assertEqual(doc["task_statuses"]["p0-2"], "STOPPED_BUDGET")

    def test_cooldown_overrun_bartlett_recovery_and_dependency_failure_gates(self):
        # 1. Cooldown > 120 s -> PAUSED_COOLDOWN
        _plan, ppath = self._phased_pilot_plan()

        class CooldownDevice(ed.SimulatedDevice):
            def pilot_collect(self, payload):
                res = super().pilot_collect(payload)
                res["cooldown_s"] = 145.0
                return res

        code, _, err = run_main(
            "verification", "--profile", "pilot", "--plan", str(ppath), "--mode", "15W",
            "--simulate-device", str(self.sim), project_root=self.root,
            device_factory=lambda *a, **kw: CooldownDevice(self.sim),
        )
        self.assertEqual(code, 1)
        self.assertIn("E_COOLDOWN_OVERRUN:p0-1", err)
        (mat_cd,) = (self.layout.root / "pilot").glob("*/pilot_materials.json")
        self.assertEqual(self.load(mat_cd)["task_statuses"]["p0-1"], "PAUSED_COOLDOWN")

        # 2. Bartlett post_exit_recovery.recovered == False -> PAUSED_RECOVERY
        class RecoveryFailDevice(ed.SimulatedDevice):
            def pilot_collect(self, payload):
                res = super().pilot_collect(payload)
                res["post_exit_recovery"] = {"recovered": False, "reasons": ["temp +6.2C"]}
                return res

        before = set((self.layout.root / "pilot").glob("*/pilot_materials.json"))
        code2, _, err2 = run_main(
            "verification", "--profile", "pilot", "--plan", str(ppath), "--mode", "15W",
            "--simulate-device", str(self.sim), project_root=self.root,
            device_factory=lambda *a, **kw: RecoveryFailDevice(self.sim),
        )
        self.assertEqual(code2, 1)
        self.assertIn("E_BARTLETT_RECOVERY_FAILED:p0-1", err2)
        (mat_rec,) = set((self.layout.root / "pilot").glob("*/pilot_materials.json")) - before
        self.assertEqual(self.load(mat_rec)["task_statuses"]["p0-1"], "PAUSED_RECOVERY")

        # 3. Non-P0 dependency failure -> STOPPED_DEPENDENCY for downstream dependent task
        dep_tasks = [
            _sample_task("p1-parent", phase="P1", order=0, estimated_seconds=5.0, max_seconds=30.0),
            _sample_task("p2-child", phase="P2", order=1, estimated_seconds=5.0, max_seconds=30.0, dependencies=["p1-parent"]),
        ]
        dep_plan = make_plan(kind="pilot", modes=("15W",), task_manifest=dep_tasks)
        dep_path = write(self.tmp / "dep_pilot.json", json.dumps(dep_plan))
        self.set_sim("15W", {"pilot_fail_task": "p1-parent"})
        before2 = set((self.layout.root / "pilot").glob("*/pilot_materials.json"))
        code3, _, err3 = run_main(
            "verification", "--profile", "pilot", "--plan", str(dep_path), "--mode", "15W",
            "--simulate-device", str(self.sim), project_root=self.root,
        )
        self.assertEqual(code3, 1)
        self.assertIn("E_DEPENDENCY_FAILED:p2-child:p1-parent", err3)
        (mat_dep,) = set((self.layout.root / "pilot").glob("*/pilot_materials.json")) - before2
        doc_dep = self.load(mat_dep)
        self.assertEqual(doc_dep["dispatched_task_ids"], ["p1-parent"])
        self.assertEqual(doc_dep["task_statuses"]["p2-child"], "STOPPED_DEPENDENCY")

    def test_pilot_raw_artifact_validation_rejects_json_in_csv_payload(self):
        tasks = [
            _sample_task(
                "p0-csv", phase="P0", order=0, experiment_kind="observer_aa",
                expected_outputs=["per_window.csv"], estimated_seconds=5.0, max_seconds=30.0,
            ),
        ]
        plan = make_plan(kind="pilot", modes=("15W",), task_manifest=tasks)
        ppath = write(self.tmp / "pilot_csv.json", json.dumps(plan))

        class ForgedCsvDevice(ed.SimulatedDevice):
            def pilot_collect(self, payload):
                res = super().pilot_collect(payload)
                bad_csv = json.dumps({"status": "PASS"})
                res["output_payloads"] = {"per_window.csv": bad_csv}
                res["sha256s"] = {"per_window.csv": ep.sha256_bytes(bad_csv.encode("utf-8"))}
                return res

        code, _, err = run_main(
            "verification", "--profile", "pilot", "--plan", str(ppath), "--mode", "15W",
            "--simulate-device", str(self.sim), project_root=self.root,
            device_factory=lambda *a, **kw: ForgedCsvDevice(self.sim),
        )
        self.assertEqual(code, 1)
        self.assertIn("E_ARTIFACT_VALIDATION:p0-csv", err)
        (mat_path,) = (self.layout.root / "pilot").glob("*/pilot_materials.json")
        self.assertEqual(self.load(mat_path)["task_statuses"]["p0-csv"], "ENGINEERING_FAIL")

    def test_ssh_device_timeout_abort_and_remote_paths(self):
        # 1. TimeoutExpired maps to DeviceTimeout (NOT DeviceDisconnected)
        def timeout_runner(*args, **kwargs):
            raise subprocess.TimeoutExpired(cmd=args[0], timeout=5)

        dev_to = ed.SshDevice("jetson", r2_id=R2_ID, runner=timeout_runner)
        dev_to._authorise = mock.Mock()
        with self.assertRaises(ed.DeviceTimeout) as ctx:
            dev_to.pilot_collect({"task": {"task_id": "t1"}, "per_item_max_s": 5.0})
        self.assertNotIsInstance(ctx.exception, ed.DeviceDisconnected)

        # 2. Remote path hygiene: Mac /Volumes/... and /Users/... paths are NEVER sent to Jetson; abort_job uses run-abort
        sent = []

        def cap_runner(argv, *, input, **kwargs):
            sent.append((argv, json.loads(input), kwargs.get("timeout")))
            return mock.Mock(returncode=0, stdout=json.dumps({"status": "PASS", "aborted": True}), stderr="")

        dev_hyg = ed.SshDevice(
            "jetson", r2_id=R2_ID, runner=cap_runner,
            local_project_root="/Volumes/exDateDisk/projects/SwellEx",
        )
        dev_hyg._authorise = mock.Mock()
        dev_hyg.probe(
            mode="15W",
            project_root="/Volumes/exDateDisk/projects/SwellEx",
            plan_path="/Volumes/exDateDisk/projects/SwellEx/scripts/remote_workflow/jetson_pack/configs/pilot-plan.json",
            bundle_dir="/Users/alice/local_bundle",
        )
        dev_hyg.abort_job("job-99", {"pid": 1234, "pgid": 1234, "start_ticks": "99", "boot_id": "b1"})
        probe_payload = sent[0][1]
        self.assertFalse(probe_payload["project_root"].startswith(("/Volumes/", "/Users/")))
        self.assertEqual(probe_payload["plan_path"], "scripts/remote_workflow/jetson_pack/configs/pilot-plan.json")
        self.assertFalse(probe_payload["bundle_dir"].startswith(("/Volumes/", "/Users/")))
        self.assertIn("run-abort --req-json -", sent[1][0][-1])
        self.assertEqual(sent[1][1]["job_id"], "job-99")
        self.assertEqual(sent[1][1]["pid"], 1234)

    def test_ssh_and_local_haiqin_verifiers(self):
        vdir = self.tmp / "vdir_hq"
        ev_file = write(vdir / "raw/V1_evidence.json", json.dumps({"step": "V1", "samples": 42}))
        ev_sha = ep.sha256_file(ev_file)
        ev_sz = ev_file.stat().st_size
        local_manifest = {"raw/V1_evidence.json": {"sha256": ev_sha, "size": ev_sz}}

        cmds = []

        def fake_hq_runner(argv, **kwargs):
            cmds.append(argv)
            if argv[0] == "rsync":
                return mock.Mock(returncode=0, stdout="", stderr="")
            return mock.Mock(
                returncode=0,
                stdout=json.dumps({
                    "files": {"raw/V1_evidence.json": {"sha256": ev_sha, "size": ev_sz}},
                    "host": "haiqin-node",
                    "verified_count": 1,
                    "errors": [],
                }),
                stderr="",
            )

        ssh_v = ehv.SshHaiqinVerifier(runner=fake_hq_runner)
        res = ssh_v({
            "r2_id": R2_ID, "plan_id": self.plan["plan_id"], "verification_id": "verify-hq-1",
            "mode": "15W", "local_manifest": local_manifest, "vdir": vdir,
        })
        self.assertEqual(res["host"], "haiqin-node")
        self.assertEqual(res["files"]["raw/V1_evidence.json"]["sha256"], ev_sha)
        self.assertEqual(cmds[0][:3], ["rsync", "-a", "--checksum"])
        self.assertEqual(cmds[1][0], "ssh")
        self.assertIn("BatchMode=yes", cmds[1])
        self.assertIn("python3 -B -c", cmds[1][-1])
        self.assertIn(f"haiqin:{ep.HAIQIN_ROOT}/results/H-01/verify-hq-1/data", cmds[0][-1])
        self.assertIn(f"cd {ep.HAIQIN_ROOT / 'project'} &&", cmds[1][-1])

        # LocalHaiqinVerifier passes clean evidence, injects tamper cleanly, and rejects corrupt/stub evidence
        local_v = ehv.LocalHaiqinVerifier()
        ok_res = local_v({"vdir": vdir, "local_manifest": local_manifest})
        self.assertEqual(ok_res["host"], "local_haiqin_verifier")
        self.assertEqual(ok_res["files"]["raw/V1_evidence.json"]["sha256"], ev_sha)

        tamper_v = ehv.LocalHaiqinVerifier(inject_tamper_relpath="raw/V1_evidence.json")
        tamp_res = tamper_v({"vdir": vdir, "local_manifest": local_manifest})
        self.assertNotEqual(tamp_res["files"]["raw/V1_evidence.json"]["sha256"], ev_sha)
        self.assertEqual(ep.three_end_verify(local_manifest, tamp_res, local_manifest)["status"], "FAIL")

        # Malformed CSV rejected by LocalHaiqinVerifier
        bad_csv = write(vdir / "raw/bad.csv", '{"status":"PASS"}')
        with self.assertRaises(ehv.HaiqinVerifierError):
            local_v({"vdir": vdir, "local_manifest": {"raw/bad.csv": {"sha256": ep.sha256_file(bad_csv), "size": bad_csv.stat().st_size}}})

    def test_real_run_fails_closed_when_probe_missing_board_digests(self):
        # Issue a formal real-device credential first (composition, NOT subclass of SimulatedDevice!)
        freeze_digests = dict(self.freeze["digests"])

        class FullBoardRealDevice:
            is_simulated = False
            name = "real-missing-probe"

            def __init__(self, root, *, provide_probe_digests: bool):
                self._inner = ed.SimulatedDevice(root)
                self._provide_probe_digests = provide_probe_digests

            def probe(self, **kw):
                out = {**self._inner.probe(**kw), "simulated": False}
                out["observed_digests"] = dict(freeze_digests) if self._provide_probe_digests else {}
                return out

            def run_step(self, step, payload):
                return self._inner.run_step(step, payload)

            def dispatch_run(self, spec):
                return self._inner.dispatch_run(spec)

            def run_status(self, job_id, **kw):
                return self._inner.run_status(job_id, **kw)

            def fetch_results(self, job_id, **kw):
                return self._inner.fetch_results(job_id, **kw)

            def fetch_manifest(self, scope="manifest", **kw):
                return self._inner.fetch_manifest(scope, **kw)

            def close(self):
                self._inner.close()

        code_v, out_v, err_v = run_main(
            "verification", "--plan", str(self.plan_path), "--mode", "15W",
            project_root=self.root,
            device_factory=lambda *a, **kw: FullBoardRealDevice(self.sim, provide_probe_digests=True),
            haiqin_verifier=ehv.LocalHaiqinVerifier(),
        )
        self.assertEqual(code_v, 0, out_v + err_v)
        (formal_cred,) = sorted((self.prod_layout.root / "verification").glob("*/verification.json"))

        code_r, out_r, err_r = run_main(
            "run", "--plan", str(self.plan_path), "--mode", "15W",
            "--verification", str(formal_cred), project_root=self.root,
            device_factory=lambda *a, **kw: FullBoardRealDevice(self.sim, provide_probe_digests=False),
        )
        self.assertEqual(code_r, 1)
        self.assertIn("E_BOARD_DIGEST_MISSING", err_r)

    def test_unsealed_partial_units_cannot_be_adopted_or_remeasured(self):
        cred = self.issue("15W")

        class CrashNoResultsDevice(ed.SimulatedDevice):
            def dispatch_run(self, spec):
                reply = super().dispatch_run(spec)
                job_dir = self._job(spec["job_id"])
                if self.dispatch_calls == 1:
                    # Simulate SIGKILL before results.json is sealed, leaving 2 partial_units!
                    data = json.loads((job_dir / "results.json").read_text(encoding="utf-8"))
                    (job_dir / "partial_units.json").write_text(
                        json.dumps({"entries": data["entries"][:2], "measurement_exit": 137}),
                        encoding="utf-8",
                    )
                    (job_dir / "results.json").unlink()
                    st = json.loads((job_dir / "state.json").read_text(encoding="utf-8"))
                    st.update({"state": "INTERRUPTED", "measurement_exit": 137, "measurement_exit_code": 137, "alive": False})
                    (job_dir / "state.json").write_text(json.dumps(st), encoding="utf-8")
                return reply

        dev = CrashNoResultsDevice(self.sim)
        code1, out1, err1 = self.do_run(cred, device_factory=lambda *a, **kw: dev)
        self.assertEqual(code1, 1)
        run_dir = self.only_run()
        run_id = run_dir.parent.name
        rec = ep.RunRecord(run_dir)
        seg1 = rec.read_segment(1)
        self.assertEqual(seg1["measurement_exit"]["exit_code"], 137)
        self.assertIsNone(seg1["audit_exit"])
        self.assertIsNone(seg1["scientific_verdict"])
        self.assertEqual(ep.collect_results(run_dir), {})
        code2, _, err2 = self.do_run(cred, extra=("--resume-run", run_id), device_factory=lambda *a, **kw: dev)
        self.assertEqual(code2, 1)
        self.assertIn("E_RESULTS_NOT_FOUND", err2)
        self.assertEqual(rec.segments(), [1])
        self.assertFalse(rec.is_sealed())
        self.assertEqual(len(self.dispatch_log()), 1)

    def test_multisegment_fetch_uses_delta_keys_and_verifies_disk_before_sealing(self):
        cred = self.issue("15W")
        # Segment 1 completes half keys via abnormal_exit
        self.set_sim("15W", {"abnormal_exit": True})
        self.assertEqual(self.do_run(cred)[0], 1)
        run_dir = self.only_run()
        run_id = run_dir.parent.name
        half_done = len(ep.collect_results(run_dir))

        # Segment 2 completes remaining keys on board, but the transfer drops.
        self.set_sim("15W", {"disconnect_on_fetch": True})
        self.assertEqual(self.do_run(cred, extra=("--resume-run", run_id))[0], 1)
        self.assertFalse((run_dir / "transfer_pending.json").exists())

        # Tamper a seg_001 disk result file -> fetch MUST refuse BEFORE sealing!
        victim = sorted((run_dir / "results").glob("*.json"))[0]
        orig_bytes = victim.read_bytes()
        victim.write_text('{"corrupt": true}\n', encoding="utf-8")
        self.set_sim("15W", {})
        code_bad, _, err_bad = run_main(
            "fetch", "--plan", str(self.plan_path), "--mode", "15W", "--run", run_id,
            "--simulate-device", str(self.sim), project_root=self.root,
        )
        self.assertEqual(code_bad, 1)
        self.assertIn("E_RESUME_RESULT_HASH", err_bad)
        self.assertFalse(ep.RunRecord(run_dir).is_sealed())

        # Restore seg_001 file -> fetch computes exact delta keys and seals cleanly with 0 extra dispatches!
        victim.write_bytes(orig_bytes)
        code_ok, out_ok, err_ok = run_main(
            "fetch", "--plan", str(self.plan_path), "--mode", "15W", "--run", run_id,
            "--simulate-device", str(self.sim), project_root=self.root,
        )
        self.assertEqual(code_ok, 0, out_ok + err_ok)
        self.assertTrue(ep.RunRecord(run_dir).is_sealed())
        self.assertEqual(len(ep.collect_results(run_dir)), len(self.keys))
        self.assertEqual(len(self.dispatch_log()), 2)
        self.assertGreater(half_done, 0)

    def test_legacy_transfer_hint_has_no_authority(self):
        cred = self.issue("15W")
        self.set_sim("15W", {"disconnect_on_fetch": True})
        self.assertEqual(self.do_run(cred)[0], 1)
        run_dir = self.only_run()
        cache = run_dir / "transfer_pending.json"
        cache.write_text("{corrupt json", encoding="utf-8")
        self.set_sim("15W", {})
        code, _, err = self.do_run(cred, extra=("--resume-run", run_dir.parent.name))
        self.assertEqual(code, 0, err)
        self.assertEqual(cache.read_text(), "{corrupt json")
        self.assertEqual(len(self.dispatch_log()), 1)

    def test_audit_legal_skip_invalid_then_valid_retry_and_truncated_fetch(self):
        k0, k1 = list(self.keys[0]), list(self.keys[1])
        r0, r1 = {"key": k0, "value": 1.0}, {"key": k1, "value": 2.0}
        # 1. Invalid attempt followed by valid retry + LEGAL_SKIP entry -> PASS with 0 defects!
        entries = [
            {"key": k0, "status": "INVALID", "valid": False, "invalid_reason": "cooldown", "result": r0, "result_sha256": ep.canonical_sha256(r0)},
            {"key": k0, "status": "PASS", "valid": True, "result": r0, "result_sha256": ep.canonical_sha256(r0)},
            {"key": k1, "status": "LEGAL_SKIP", "valid": True, "result": r1, "result_sha256": ep.canonical_sha256(r1)},
        ]
        fetched = {"entries": entries, "sealed_sha256": ep.canonical_sha256(entries)}
        valid, defects = ed._audit_results([k0, k1], fetched)
        self.assertEqual(defects, [])
        self.assertEqual(set(valid), {ep.key_name(k0), ep.key_name(k1)})
        # Missing entries are reported separately from raw evidence defects.
        trunc_entries = [entries[1]]
        _, trunc_defects = ed._audit_results([k0, k1], {"entries": trunc_entries})
        self.assertTrue(any(d.startswith("E_AUDIT_MISSING_KEYS:") for d in trunc_defects))

    def test_status_reports_local_state_when_remote_unreachable(self):
        cred = self.issue("15W")
        self.assertEqual(self.do_run(cred)[0], 0)
        run_id = self.only_run().parent.name

        class UnreachableStatusDevice(ed.SimulatedDevice):
            def run_status(self, job_id, *, run_id=None, mode=None):
                raise ed.DeviceDisconnected("ssh timed out")

        code, out, err = run_main(
            "status", "--plan", str(self.plan_path), "--mode", "15W", "--run", run_id,
            "--simulate-device", str(self.sim), project_root=self.root,
            device_factory=lambda *a, **kw: UnreachableStatusDevice(self.sim),
        )
        self.assertEqual(code, 1)
        self.assertIn("E_DEVICE_TRANSPORT", err)
        doc = json.loads(out)
        self.assertEqual(doc["run_id"], run_id)
        self.assertEqual(doc["completed_keys"], len(self.keys))
        self.assertTrue(doc["sealed"])
        self.assertIn("error", doc["remote_status"])

    def test_run_polling_budget_exceeded_calls_remote_abort_job(self):
        cred = self.issue("15W")
        self.set_sim("15W", {"running_forever": True})
        aborted = []

        class AbortTrackDevice(ed.SimulatedDevice):
            def abort_job(self, job_id, holder=None):
                aborted.append((job_id, dict(holder or {})))
                return super().abort_job(job_id, holder)

        ticks = iter([0.0, 999999.0])
        with mock.patch.object(ed, "PILOT_CLOCK", side_effect=lambda: next(ticks, 999999.0)):
            code, _, err = self.do_run(cred, device_factory=lambda *a, **kw: AbortTrackDevice(self.sim))
        self.assertEqual(code, 1)
        self.assertIn("E_RUN_BUDGET_EXCEEDED", err)
        self.assertEqual(len(aborted), 1)
        run_dir = self.only_run()
        interrupts = (run_dir / "segments/seg_001/interrupts.jsonl").read_text(encoding="utf-8")
        self.assertIn("E_RUN_BUDGET_EXCEEDED", interrupts)


if __name__ == "__main__":
    unittest.main()
