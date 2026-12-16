"""Offline admission checks using a temporary historical ledger and a forbidden transport."""
from argparse import Namespace
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts.remote_workflow.jetson_pack.dispatch import cli as ed, plan as ep


PLAN = Path(__file__).resolve().parents[5] / "scripts/remote_workflow/jetson_pack/configs/pilot-plan-15w-p2-v2.3.json"


class PilotBudgetAdmission(unittest.TestCase):
    def test_policy_revision_preserves_tasks_and_budget(self):
        old = ep.load_plan(PLAN.with_name("pilot-plan-15w-p2-v2.2.json"))
        new = ep.load_plan(PLAN)
        self.assertNotEqual(old["plan_id"], new["plan_id"])
        self.assertIn(old["plan_id"], new["description"])
        self.assertEqual(new["task_manifest"], old["task_manifest"])
        self.assertEqual(new["budget"], old["budget"])
        tasks = new["task_manifest"]["tasks"]
        self.assertEqual(tasks[-1]["config_id"], "bartlett_Q3_fixed")
        self.assertTrue(tasks[-1]["post_exit_recheck"])
        valid = new["criteria"]["valid"][-1]
        self.assertIn("超过 40 MiB 时告警", valid)
        self.assertIn("recovered=false、pause_next_round=false", valid)
        stop = next(s["condition"] for s in new["stop_conditions"] if s["id"] == "residual_process")
        self.assertNotIn("未回落先停", stop)
        for rule in ("温升超过 3 °C", "交换空间净增超过 1 MiB", "RSS 增长超过 32 MiB"):
            self.assertIn(rule, stop)

    def test_revised_prefix_rejected_before_any_probe(self):
        plan = ep.load_plan(PLAN)
        args = Namespace(mode="15W", plan=PLAN, stop_after_phase="P2")
        # Actual historical charge and a case that fits only without the 25% reserve.
        for elapsed in (4469.57527524999, 1571.0):
            with self.subTest(elapsed=elapsed), TemporaryDirectory() as tmp:
                layout = ep.OutputLayout(Path(tmp), plan["r2_id"])
                root = layout.pilot_root()
                history = root / "old-pilot-15W-4a8e0803-test"
                history.mkdir(parents=True)
                prior = dict(pilot_id=history.name, r2_id=plan["r2_id"], mode="15W",
                             plan_id="4a8e0803" + "0"*56, execution_env="pilot", simulated=False,
                             physical_pilot=True, status="FAIL", elapsed_s=elapsed,
                             prior_elapsed_s=0, total_elapsed_s=elapsed, material={"elapsed_s": elapsed})
                prior["credential_sha256"] = ep.credential_digest(prior)
                path = history / "pilot_materials.json"
                path.write_text(json.dumps(prior))
                transport = Mock(side_effect=AssertionError("unexpected transport"))
                device = ed.SshDevice("offline.invalid", r2_id=plan["r2_id"],
                                      runner=transport)
                stderr = StringIO()
                with patch.object(device, "probe") as probe, redirect_stderr(stderr):
                    self.assertEqual(ed._verification_pilot(plan, args, layout, device, Path(tmp)), ed.EXIT_FAIL)
                probe.assert_not_called()
                transport.assert_not_called()
                self.assertIn("E_PILOT_BUDGET_PREFLIGHT", stderr.getvalue())
                self.assertIn("5630.000 s", stderr.getvalue())
                self.assertEqual([d for d in root.iterdir() if d.is_dir()], [history])
                self.assertEqual(path.read_text(), json.dumps(prior))
                self.assertEqual(ed._prior_pilot_seconds(root, plan["r2_id"], "15W"), elapsed)
                self.assertFalse((root / ".pilot.lock").exists())
                released, = root.glob(".pilot.lock.released.*.json")
                self.assertEqual(json.loads(released.read_text())["exit_code"], ed.EXIT_FAIL)


RECORD_PLAN = PLAN.with_name("pilot-plan-15w-p2-v2.4.json")


class PilotRecordOnly(unittest.TestCase):
    def test_budget_and_scope(self):
        plan = ep.load_plan(RECORD_PLAN)
        old = ep.load_plan(PLAN)
        self.assertEqual(plan["task_manifest"], old["task_manifest"])
        self.assertEqual(ep.mode_hard_cap_s(old, "15W"), 7200)
        self.assertIsNone(ep.mode_hard_cap_s(plan, "15W"))
        report = ep.compute_plan_budget(plan)
        self.assertEqual(report["task_count"], 41)
        self.assertEqual(report["with_safety_margin_s"], 5630)
        self.assertEqual(report["cap_s_by_mode"], {"15W": None})
        for key in ("cap_s", "total_cap_s", "within_cap"):
            self.assertIsNone(report[key])
        json.dumps(report, allow_nan=False)
        with self.assertRaises(ep.PlanError):
            ep.mode_hard_cap_s(plan, "10W")
        for mutate in (
            lambda p: p["budget"].pop("cumulative_policy"),
            lambda p: p["budget"].pop("total_max_s_by_mode"),
            lambda p: p["budget"].update(total_max_s=7200),
            lambda p: p["budget"].update(total_max_s_by_mode={"15W": 7200}),
            lambda p: p["budget"].update(per_item_max_s=None),
            lambda p: p["budget"].update(cumulative_policy=True),
            lambda p: p.update(modes=["15W", "10W"]),
            lambda p: p.update(kind="formal"),
            lambda p: p["task_manifest"]["tasks"][-1].update(phase="P3"),
            lambda p: p["task_manifest"]["tasks"][-1].update(tier="conditional"),
        ):
            with self.subTest(line=mutate.__code__.co_firstlineno), self.assertRaises(ep.PlanError):
                bad = ep.load_plan(RECORD_PLAN)
                mutate(bad)
                ep.finalize_plan(bad)

    def test_history_still_required_and_item_timeout_still_stops(self):
        plan = ep.load_plan(RECORD_PLAN)
        args = Namespace(mode="15W", plan=RECORD_PLAN, stop_after_phase="P2")
        first = plan["task_manifest"]["tasks"][0]
        for spent, corrupt in ((4469.57527524999, False), (20000., False), (20000., True)):
            with self.subTest(spent=spent, corrupt=corrupt), TemporaryDirectory() as tmp:
                layout = ep.OutputLayout(Path(tmp), plan["r2_id"])
                root = layout.pilot_root()
                previous = root / "old-pilot-15W-4a8e0803-test"
                previous.mkdir(parents=True)
                prior = dict(pilot_id=previous.name, r2_id=plan["r2_id"], mode="15W",
                             execution_env="pilot", simulated=False, physical_pilot=True,
                             status="FAIL", elapsed_s=spent, prior_elapsed_s=0, total_elapsed_s=spent,
                             material={"elapsed_s": spent})
                prior["credential_sha256"] = ep.credential_digest(prior)
                if corrupt:
                    prior["elapsed_s"] = 0
                (previous/"pilot_materials.json").write_text(json.dumps(prior))
                transport = Mock(side_effect=AssertionError("unexpected network access"))
                device = ed.SshDevice("offline.invalid", r2_id=plan["r2_id"], runner=transport)
                err = StringIO()
                with (patch.object(device, "probe", return_value={"mode":"15W", "lock_busy":False}) as probe,
                      patch.object(ed, "_verify_pilot_inventory"), patch.object(ed, "_probe_failed", return_value=False),
                      patch.object(device, "pilot_collect", return_value={"status":"TIMEOUT",
                                   "elapsed_s": first["max_seconds"]+1}) as collect, redirect_stderr(err)):
                    rc = ed._verification_pilot(plan, args, layout, device, RECORD_PLAN.parents[4])
                self.assertEqual(rc, ed.EXIT_FAIL)
                transport.assert_not_called()
                if corrupt:
                    probe.assert_not_called()
                    collect.assert_not_called()
                    self.assertIn("E_PILOT_BUDGET_HISTORY", err.getvalue())
                    continue
                probe.assert_called_once()
                collect.assert_called_once()
                req = collect.call_args.args[0]
                self.assertIsNone(req["remaining_budget_s"])
                self.assertIsNone(req["budget_total_s"])
                self.assertEqual(req["call_timeout_s"], first["max_seconds"])
                self.assertIn("E_PILOT_ITEM_BUDGET", err.getvalue())
                mat = json.loads((root/req["pilot_id"]/"pilot_materials.json").read_text())
                self.assertEqual(mat["prior_elapsed_s"], spent)
                self.assertIsNone(mat["hard_cap_s"])
                self.assertEqual(mat["total_elapsed_s"], spent + mat["elapsed_s"])
                self.assertEqual(ed._prior_pilot_seconds(root, plan["r2_id"], "15W"), mat["total_elapsed_s"])

    def test_remote_watchdog_retains_task_deadline(self):
        from scripts.remote_workflow.jetson_pack.benchmark import runner
        req = dict(task={"max_seconds": 60}, call_timeout_s=60, per_item_max_s=60,
                   remaining_budget_s=None, budget_total_s=None)
        with patch.object(runner.subprocess, "Popen") as popen:
            child = popen.return_value.__enter__.return_value
            child.communicate.return_value = ("{}", "")
            child.returncode = 0
            self.assertEqual(runner._supervise_pilot_child(req), (0, {}))
            timeout = child.communicate.call_args.kwargs["timeout"]
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, 60)

    def test_assigned_task_is_the_permission_and_other_modes_stay_refused(self):
        with TemporaryDirectory() as tmp, patch.object(
                ed, "default_device_factory", side_effect=ep.PlanError("E_TEST", "no transport here")) as factory:
            args = ["verification", "--profile", "pilot", "--plan", str(RECORD_PLAN),
                    "--stop-after-phase", "P2", "--mode"]
            err = StringIO()
            with redirect_stderr(err):
                self.assertEqual(ed.main(args+["10W"], project_root=tmp), ed.EXIT_FAIL)
                factory.assert_not_called()
                self.assertIn("E_PLAN_MODE", err.getvalue())
                self.assertEqual(ed.main(args+["15W"], project_root=tmp), ed.EXIT_FAIL)
            factory.assert_called_once()
            assignment = factory.call_args.args[0]._test_assignment
            self.assertEqual((assignment["origin"], assignment["mode"]), ("task_assignment", "15W"))
            self.assertEqual(assignment["plan_id"], ep.load_plan(RECORD_PLAN)["plan_id"])

    def test_exception_cannot_be_carried_into_a_resealed_copy(self):
        for mutate in (lambda p: p.update(r2_id="another-batch"),
                       lambda p: p["task_manifest"]["tasks"].pop(),
                       lambda p: p["budget"].pop("record_only_scope_sha256")):
            bad = ep.load_plan(RECORD_PLAN)
            mutate(bad)
            with self.assertRaisesRegex(ep.PlanError, "record_only scope"):
                ep.finalize_plan(bad)

    def test_required_board_plan(self):
        root = RECORD_PLAN.parents[4]
        local = ep.enumerate_snapshot(root)
        files = {k: local[k] for k in ed._pilot_source_paths(root, local)}
        observed = dict(source_files=files, code=ep.layer_digests(ep.code_digest_layers(root, snapshot=files)))
        probe = dict(observed_digests=observed)
        with self.assertRaisesRegex(ValueError, "selected Pilot plan"):
            ed._verify_pilot_inventory(root, probe, None, selected_plan=RECORD_PLAN)
        key = RECORD_PLAN.relative_to(root).as_posix()
        files[key] = local[key]
        observed["code"] = ep.layer_digests(ep.code_digest_layers(root, snapshot=files))
        ed._verify_pilot_inventory(root, probe, None, selected_plan=RECORD_PLAN)
        files[key] = local[PLAN.relative_to(root).as_posix()]
        with self.assertRaisesRegex(ValueError, "deployed file differs"):
            ed._verify_pilot_inventory(root, probe, None, selected_plan=RECORD_PLAN)
