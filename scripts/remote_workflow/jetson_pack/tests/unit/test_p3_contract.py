"""Offline scope, provenance, and task-permission checks. No physical transport."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.remote_workflow.jetson_pack.dispatch import cli as ed, plan as ep

ROOT = Path(__file__).resolve().parents[5]
CONFIG_DIR = ROOT / "scripts/remote_workflow/jetson_pack/configs"
PLAN = CONFIG_DIR / "pilot-plan-15w-p3-v2.5.json"
ARGS = ["verification", "--profile", "pilot", "--mode", "15W", "--plan", str(PLAN),
        "--phase", "P3"]


class P3Contract(unittest.TestCase):
    def setUp(self):
        self.plan = ep.load_plan(PLAN)
        self.tasks = self.plan["task_manifest"]["tasks"]
        self.args = ed.parse_edge_args(ARGS)

    def test_locked_plan_and_bound_evidence(self):
        p = self.plan
        self.assertEqual(p["plan_id"], ep.P3_CONFIRMATION_ID)
        self.assertEqual(len(self.tasks), 11)
        self.assertIsNone(ep.mode_hard_cap_s(p, "15W"))
        self.assertEqual(ep.sha256_file(CONFIG_DIR / "recommended_parameters.json"), p["confirmation"]["parameters_sha256"])
        self.assertEqual(len(p["confirmation"]["p3_files"]), 13)
        for key in ("replay_interval_ms", "power_interval_ms"):
            self.assertIsNone(p["sampling"][key]["selected"])
        for change in (
            lambda x: x["confirmation"].update(parameters_sha256="0"*64),
            lambda x: x["task_manifest"]["tasks"].reverse(),
            lambda x: x["task_manifest"]["tasks"][0].update(max_seconds=900),
            lambda x: x["sampling"]["power_interval_ms"].update(selected=50.0),
            lambda x: x.update(modes=["10W"]),
        ):
            attempted = ep.load_plan(PLAN)
            change(attempted)
            attempted["budget"]["record_only_scope_sha256"] = ep.canonical_sha256(
                dict(r2_id=p["r2_id"], task_manifest=attempted["task_manifest"]))
            with self.assertRaises(ep.PlanError):
                ep.finalize_plan(attempted)

    def test_assignment_is_scoped_without_author_identity(self):
        with self.assertRaisesRegex(ValueError, "E_ARCHIVE_ONLY"):
            ed._test_assignment(self.args, self.plan)
        pilot = CONFIG_DIR / "pilot-plan.json"
        plan = ep.load_plan(pilot)
        args = ed.parse_edge_args([*ARGS[:6], str(pilot), "--phase", "P0"])
        args._test_assignment = ed._test_assignment(args, plan)
        device = ed.default_device_factory(args, r2_id=plan["r2_id"], project_root=ROOT)
        device._runner = Mock(return_value=Mock(returncode=0, stdout='{"status":"PASS"}', stderr=""))
        self.assertNotIn("confirmed_by", device.assignment)
        self.assertEqual(device.assignment["origin"], "task_assignment")
        identity = dict(plan_id=plan["plan_id"], mode="15W")
        device.probe(**identity)
        self.assertEqual(json.loads(device._runner.call_args.kwargs["input"])["work_dir"], str(ep.JETSON_ROOT))
        task = ep.expand_tasks(plan, "15W", profile="pilot", phases=["P0"])[0]
        payload = dict(identity, task=task, pilot_id="offline", execution_env="pilot", physical_pilot=True)
        device.pilot_collect(payload)
        for bad in (dict(mode="10W"), dict(plan_id="f"*64), dict(physical_pilot=False),
                    dict(task=dict(task, repeat=-1)), dict(bundle_dir="/other/bundle")):
            with self.assertRaises(ed.ConnectionNotAuthorized):
                device.pilot_collect({**payload, **bad})
        with self.assertRaises(ed.ConnectionNotAuthorized):
            device.dispatch_run(identity)
        with self.assertRaises(ed.ConnectionNotAuthorized):
            device.abort_job("foreign")
        self.assertEqual(device._runner.call_count, 2)

    def test_archived_plan_never_opens_transport(self):
        for tail in ([], ["--phase", "P0"], ["--stop-after-phase", "P3"],
                     ["--phase", "P3", "--include-conditional"], ["--phase", "P3"]):
            with tempfile.TemporaryDirectory() as tmp, patch.object(ed.SshDevice, "_exec") as wire:
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    self.assertEqual(ed.main(ARGS[:7]+tail, project_root=tmp), ed.EXIT_USAGE)
                self.assertIn("E_ARCHIVE_ONLY", err.getvalue())
                wire.assert_not_called()
                self.assertFalse(list(Path(tmp).rglob("pilot_materials.json")))

    def test_unstable_primary_is_not_promoted(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for task in self.tasks[6:9]:
                directory = d / "tasks" / task["task_id"]
                directory.mkdir(parents=True)
                rows = [dict(candidate=c, verdict=dict(status=s)) for c, s in zip(
                    self.plan["warmup"]["candidates"], ("unstable", "stable"))]
                (directory / "warmup_verdict.json").write_text(json.dumps(dict(candidate_verdicts=rows)))
            for physical, expected in ((True, "UNRESOLVED"), (False, "OFFLINE_ONLY")):
                result = ed._p3_review(self.plan, d, physical, True)
                self.assertEqual(result["status"], expected)
                self.assertFalse(result["automatic_reselection"])
                self.assertFalse(result["formal_credential"])

    def test_fixed_rss_20ms_not_sparsest(self):
        pulse = dict(selected_interval_ms=50, interval_evaluations=[dict(interval_ms=20, meets=True)],
                     cpu_pulses=[dict(interval_ms=20, hold_ms=20, detected=True, increment_bias_pct=5)
                                 for _ in range(3)])
        self.assertTrue(ed._p3_rss_met(pulse, 20))
        pulse["cpu_pulses"][1]["increment_bias_pct"] = -5.01
        self.assertFalse(ed._p3_rss_met(pulse, 20))

    def test_physical_worker_reuse_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rss_trace.csv").write_text("pid,start_ticks\n9,100\n9,100\n")
            seen = set()
            ed._p3_fresh_processes(self.tasks[1], root, dict(boot_id="a", pid=8, start_ticks=90), seen)
            with self.assertRaisesRegex(ValueError, "reused"):
                ed._p3_fresh_processes(self.tasks[2], root, dict(boot_id="a", pid=11, start_ticks=200), seen)
