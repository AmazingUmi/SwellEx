"""Unit tests verifying scripts/remote_workflow/jetson_pack/configs/pilot-plan.json (pilot-v2.1) single-source manifest & budgets."""
from __future__ import annotations

import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts.remote_workflow.jetson_pack.dispatch import plan as ep

PROJECT_ROOT = Path(__file__).resolve().parents[5]
PILOT_PLAN_PATH = PROJECT_ROOT / "scripts/remote_workflow/jetson_pack/configs" / "pilot-plan.json"


class Topic11R2PilotPlanV2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.plan = ep.load_plan(PILOT_PLAN_PATH)

    def test_plan_is_valid_pilot_v2_with_unified_task_manifest(self) -> None:
        self.assertEqual(self.plan["kind"], "pilot")
        self.assertEqual(self.plan["version"], "pilot-v2.1")
        self.assertIn("task_manifest", self.plan)
        self.assertEqual(self.plan["pilot"]["max_rounds"], 2)
        self.assertEqual(self.plan["version"], self.plan["task_manifest_version"])
        self.assertEqual(self.plan["version"], self.plan["task_manifest"]["version"])
        tasks = self.plan["task_manifest"]["tasks"]
        self.assertEqual(len(tasks), 83)
        # Derived from the preserved v2 ordered list, independent of the v2.1 plan ID.
        keys = "\n".join(t["task_id"] for t in tasks)
        self.assertEqual(hashlib.sha256(keys.encode()).hexdigest(),
                         "177bd11b1726c345db2b68fd5762c838289bc26ffa8ebfb6d219cc7aab5a5ab4")

    def test_calibration_parameters_and_raw_publication_are_explicit(self) -> None:
        tasks = self.plan["task_manifest"]["tasks"]
        p3 = []
        for task in tasks:
            kind = task["experiment_kind"]
            c, outputs = task["calibration_parameters"], set(task["expected_outputs"])
            warm = task["warmup_policy"]["min_seconds"]
            with self.subTest(task_id=task["task_id"]):
                if kind == "observer_ab":
                    self.assertEqual(c["pair_order"], task["order"])
                    self.assertIn("observer_telemetry.csv", outputs)
                    self.assertEqual(c["sandwich_idle_s"], 30)
                    self.assertGreater(task["estimated_seconds"], 2 * (warm + c["sandwich_idle_s"]))
                elif kind == "memory_startup":
                    self.assertTrue({"prediction_check.csv", "phase_events.jsonl", "rss_trace.csv"} <= outputs)
                    self.assertTrue(c["pre_import_handshake"])
                    if task.get("post_exit_recheck"):
                        self.assertIn("post_exit_recovery.json", outputs)
                elif kind == "power_interval":
                    replay = "replay1hz" in task["variant"]
                    self.assertEqual("replay_s" in c, replay)
                    self.assertEqual("sustained_s" in c, not replay)
                    duration = c["replay_s" if replay else "sustained_s"]
                    self.assertEqual(duration, 60)
                    self.assertEqual(c["steady_last_s"], 45)
                    self.assertEqual(c["sandwich_idle_s"], 30)
                    self.assertEqual(c["cooldown_min_s"], self.plan["cooldown"]["min_s"])
                    self.assertEqual(c["cooldown_max_s"], self.plan["cooldown"]["max_s"])
                    self.assertEqual(c["cooldown_margin_c"], self.plan["cooldown"]["temp_margin_c"])
                    required = warm + 2*c["sandwich_idle_s"] + duration + c["cooldown_min_s"]
                    self.assertGreater(task["estimated_seconds"], required)
                    self.assertTrue({"idle_pre.csv", "idle_post.csv", "cooldown.csv", "ina_trace.csv"} <= outputs)
                    self.assertIn("replay_1hz_windows.csv" if replay else "sustained_windows.csv", outputs)
                    wi = task["window_indices"]
                    if replay:
                        self.assertEqual(wi["count"], duration)
                    else:
                        self.assertEqual(wi["mode"], "full_700_wrap")
                        self.assertNotIn("count", wi)
                    interval = task["telemetry_policy"]["interval_ms"]
                    self.assertTrue(0 <= c["phase_shift_ms"] < interval)
                    if task["phase"] == "P3":
                        p3.append(task)
                        self.assertGreater(c["phase_shift_ms"], interval / 2)
        self.assertEqual(len(p3), 6)

    def test_single_source_expected_dispatched_accepted_consistency(self) -> None:
        for mode in ("15W", "10W"):
            rec = ep.expand_tasks(self.plan, mode, profile="pilot", include_conditional=False)
            all_t = ep.expand_tasks(self.plan, mode, profile="pilot", include_conditional=True)
            self.assertGreater(len(rec), 0)
            self.assertGreaterEqual(len(all_t), len(rec))
            ep.verify_task_set_consistency(rec, [t["task_id"] for t in rec], [t["task_id"] for t in rec])
            ep.verify_task_set_consistency(all_t, [t["task_id"] for t in all_t], [t["task_id"] for t in all_t])
            with tempfile.TemporaryDirectory() as td:
                out_csv = Path(td) / f"pilot_expected_{mode}.csv"
                exported = ep.export_expected_csv(self.plan, mode, out_csv, profile="pilot", include_conditional=True)
                with out_csv.open("r", encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), len(all_t))
                self.assertEqual([r["task_id"] for r in rows], [t["task_id"] for t in all_t])
                self.assertEqual(len(exported), len(all_t))

    def test_phase_ordering_bartlett_last_and_scope_guardrails(self) -> None:
        t15 = ep.expand_tasks(self.plan, "15W", profile="pilot", include_conditional=True)
        t10 = ep.expand_tasks(self.plan, "10W", profile="pilot", include_conditional=True)

        # P0 hardware precheck is first in both modes
        self.assertEqual(t15[0]["phase"], "P0")
        self.assertEqual(t15[0]["experiment_kind"], "hardware_precheck")
        self.assertEqual(t10[0]["phase"], "P0")
        self.assertEqual(t10[0]["experiment_kind"], "hardware_precheck")

        # Empty shell and pulse calibration occur in P0 BEFORE P1/P2 memory_startup
        idx_pulse = [i for i, t in enumerate(t15) if t["experiment_kind"] == "pulse_calibration"]
        idx_mem = [i for i, t in enumerate(t15) if t["experiment_kind"] == "memory_startup"]
        self.assertTrue(idx_pulse and idx_mem)
        self.assertLess(max(idx_pulse), min(idx_mem))

        # A/A noise occurs in P1 BEFORE P2 AB/BA observer pairing
        for tasks in (t15, t10):
            idx_aa = [i for i, t in enumerate(tasks) if t["experiment_kind"] == "observer_aa"]
            idx_ab = [i for i, t in enumerate(tasks) if t["experiment_kind"] == "observer_ab"]
            self.assertTrue(idx_aa and idx_ab)
            self.assertLess(max(idx_aa), min(idx_ab))

        # 10W does NOT duplicate memory_startup, pulse_calibration, or timing_resolution
        t10_kinds = {t["experiment_kind"] for t in t10}
        self.assertNotIn("memory_startup", t10_kinds)
        self.assertNotIn("pulse_calibration", t10_kinds)
        self.assertNotIn("timing_resolution", t10_kinds)

        # Bartlett GPU is last within its (phase, round) and has post_exit_recheck
        by_pr: dict[tuple[str, int], list[dict]] = {}
        for t in t15:
            by_pr.setdefault((t["phase"], int(t["round"])), []).append(t)
        bart_seen = 0
        for grp in by_pr.values():
            barts = [i for i, t in enumerate(grp) if "bartlett" in t["config_id"].lower() and "gpu" in t["backend"].lower()]
            if barts:
                bart_seen += len(barts)
                self.assertEqual(barts[-1], len(grp) - 1)
                self.assertTrue(grp[barts[-1]].get("post_exit_recheck"))
        self.assertGreaterEqual(bart_seen, 2)

        # No CPU4 intervention or 4-SM engine rebuild tasks enabled by default
        for t in t15 + t10:
            self.assertNotIn("cpu4_diag", t["experiment_kind"])
            self.assertNotIn("rebuild_4sm", t["experiment_kind"])
            self.assertLessEqual(int(t["round"]), 2)

    def test_budget_within_hard_caps_and_explicit_estimate_bases(self) -> None:
        b15 = ep.compute_plan_budget(self.plan, mode="15W")
        b10 = ep.compute_plan_budget(self.plan, mode="10W")
        # Per-mode hard caps must come directly from single-source plan budget (BLK-04)
        self.assertEqual(b15["cap_s"], 7200.0)
        self.assertEqual(b10["cap_s"], 5400.0)
        # Expected full (including conditional) + 25% safety margin stays strictly under hard stop caps (2.0 h / 1.5 h)
        self.assertLessEqual(b15["conditional_s"] * 1.25, b15["cap_s"])
        self.assertLessEqual(b10["conditional_s"] * 1.25, b10["cap_s"])
        self.assertGreater(b15["minimal_s"], 0.0)
        self.assertGreater(b15["recommended_s"], b15["minimal_s"])
        self.assertGreater(b15["conditional_s"], b15["recommended_s"])
        self.assertGreaterEqual(b15["worst_case_s"], b15["conditional_s"])
        self.assertTrue(set(b15["by_estimate_basis"].keys()).issubset({"r1_measured", "formula_estimate", "pending_hardware_confirm"}))
        # Combined multi-mode task list must also pass verify_task_set_consistency (OBS-02)
        t_all = ep.expand_tasks(self.plan, "15W", profile="pilot", include_conditional=True) + ep.expand_tasks(
            self.plan, "10W", profile="pilot", include_conditional=True
        )
        ep.verify_task_set_consistency(t_all, [t["task_id"] for t in t_all], [t["task_id"] for t in t_all])


if __name__ == "__main__":
    unittest.main()
