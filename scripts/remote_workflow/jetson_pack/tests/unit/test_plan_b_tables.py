"""Cross-segment memory coverage. Per-window recomputation has its own #32 tests."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from scripts.remote_workflow.jetson_pack.analysis import plan_b_tables, summary
from scripts.remote_workflow.jetson_pack.tests.unit.test_plan_b_dispatch import formal_plan


class MemoryCoverage(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.plan = formal_plan()
        self.keys = [t["key"] for t in self.plan["task_manifest"]["tasks"]]
        self.ids = dict(run_id="fixture", verification_id="test")
        self.files = []

    def segment(self, start, end, number=1, *, pause=False):
        data = self.root / f"seg_{number:03d}" / "data"
        entries = []
        ids = dict(r2_id=self.plan["r2_id"], plan_id=self.plan["plan_id"])
        for i in range(start, end):
            k = self.keys[i]
            mode, rnd, _, backend, config = k
            name = "__".join(map(str, k))
            raw = data / "units" / name / "attempt_1/raw"
            raw.mkdir(parents=True)
            entries.append(dict(key=k, valid=True, status="PASS", attempt=1))
            pid = dict(pid=54, start_ticks=9000+i)
            identity = dict(**ids, **pid, backend=backend, config_id=config)
            startup = (10000, 20000, 15000)[rnd-1] + i
            steady = 5000+i
            row = dict(**identity, kind="run", power_mode=mode, round=rnd, attempt=1, exit_code=0,
                       row_type="asset", startup_sampled_rss_max_bytes=startup, steady_rss_median_bytes=steady)
            doc = dict(**identity, status="PASS", mode=mode, execution_env="formal",
                       effective_parameters=dict(kind="run"), memory_startup_row=row,
                       precision_info=dict(process_identity=dict(**pid, boot_id="fixture")),
                       steady_rss_median_bytes=steady, trace_analysis=dict(startup_sampled_max_bytes=startup,
                       steady_state=dict(rss_median_bytes=steady)))
            path = raw / "memory_startup_row.json"
            path.write_text(json.dumps(doc))
            self.files.append(path)
        results = dict(**ids, **self.ids, mode="15W", entries=entries, completed_keys=len(entries),
                       failed_keys=0, job_id=f"fixture-15W-seg{number:03d}", measurement_exit=75 if pause else 0,
                       stop_reason="requested_between_keys" if pause else None)
        (data / "results.json").write_text(json.dumps(results))
        return data

    def analyze(self, *segments):
        # Model only the independent raw checker boundary. Never use its output as coverage.
        def verified_names(data, verification, plan):
            return ["__".join(map(str, e["key"])) for e in json.loads((data / "results.json").read_bytes())["entries"]]

        with mock.patch.object(plan_b_tables.audit, "audit_segment", side_effect=verified_names):
            return plan_b_tables.audit_memory(segments, self.root / "test", self.plan, **self.ids)

    def test_three_starts_per_route_across_pause(self):
        first = self.segment(0, 5, pause=True)
        last = self.segment(5, 12, 2)
        report = self.analyze(first, last)
        self.assertEqual(report["mode"], "15W")
        self.assertEqual([s["key"] for s in report["starts"]], self.keys)
        self.assertEqual(len(report["paths"]), 4)
        for i, p in enumerate(report["paths"]):
            self.assertEqual([p["backend"], p["config_id"]], self.keys[i][3:])
            self.assertEqual(p["startup_bytes"], dict(rounds=[10000+i, 20004+i, 15008+i],
                                                       median=15008+i, maximum=20004+i))
            self.assertEqual(p["steady_bytes"]["median"], 5004+i)
        self.assertTrue(report["startup_peak_is_sampling_lower_bound"])
        with self.assertRaisesRegex(ValueError, "segment exit"):
            self.analyze(first)

    def test_reject_incomplete_duplicate_wrong_batch_round_or_skip(self):
        data = self.segment(0, 12)
        path = data / "results.json"
        for change in ("missing", "duplicate", "round", "batch", "skip", "mode", "verification", "reference"):
            with self.subTest(change=change):
                results = json.loads(path.read_bytes())
                entries = results["entries"]
                if change == "missing":
                    entries.pop()
                    results["completed_keys"] -= 1
                elif change == "duplicate":
                    entries[-1] = entries[0]
                elif change == "round":
                    entries[2]["key"][1] = 3
                elif change == "batch":
                    results["r2_id"] = "old"
                elif change == "skip":
                    entries[2]["status"] = "LEGAL_SKIP"
                elif change == "mode":
                    entries[2]["key"][0] = "10W"
                elif change == "verification":
                    results["verification_id"] = "old"
                else:
                    entries[3]["key"][3] = "gpu_native_fp32"
                original = path.read_bytes()
                path.write_text(json.dumps(results))
                with self.assertRaisesRegex(ValueError, "segment identity|memory keys|incomplete 12-key"):
                    self.analyze(data)
                path.write_bytes(original)

    def test_reject_process_reuse_across_segments(self):
        first = self.segment(0, 5, pause=True)
        last = self.segment(5, 12, 2)
        path = self.files[-1]
        row = json.loads(path.read_bytes())
        for part in (row, row["memory_startup_row"], row["precision_info"]["process_identity"]):
            part["start_ticks"] = 9000
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "repeated or inconsistent process"):
            self.analyze(first, last)

    def test_only_startups_cannot_satisfy_old_audit(self):
        data = self.segment(0, 12)
        for n, options in ((2, {}), (1, {"modes": ["15W"]})):
            with self.subTest(modes=n):
                report = summary.audit_topic11_results(raw_dir=data, output_dir=self.root / f"r1-{n}", **options)
                coverage = report["coverage"]
                self.assertEqual(report["audited_modes"], ["15W", "10W"][:n])
                self.assertEqual(report["r1_strict_original_spec_status"], "FAIL")
                self.assertEqual(coverage["static_footprint_expected"], 30)
                self.assertEqual(coverage["fidelity_formal_expected"], 116)
                self.assertEqual(coverage["latency_expected_records"], 333*n)
                self.assertEqual(coverage["power_expected_records"], 138*n)
                self.assertEqual(coverage["total_valid_records"], 0)
