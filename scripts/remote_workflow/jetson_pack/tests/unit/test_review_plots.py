"""Synthetic CSV contract tests. No model, plotting library, or network required."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.analysis import review_plots as review


class ReviewContract(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.hq = Path(tmp.name).resolve()
        self.script = self.hq / "project/scripts/remote_workflow/jetson_pack/analysis/review_plots.py"
        self.script.parent.mkdir(parents=True)
        self.script.write_bytes(Path(review.__file__).read_bytes())
        for stub in (patch.object(review.ep, "HAIQIN_ROOT", self.hq),
                     patch.object(review, "__file__", str(self.script)),
                     patch.object(Path, "cwd", return_value=self.hq / "project")):
            stub.start()
            self.addCleanup(stub.stop)
        self.root = self.hq / "tmp/test/input"
        self.root.mkdir(parents=True)
        self.out = self.root.parent / "data"
        self.args = ["--input-dir", str(self.root), "--data-dir", str(self.out)]
        self.table, self.plots = [], []
        for cid, backend, mode in review.TABLE_KEYS:
            self.add("table", cid, backend, mode)
        self.add("tradeoff", "cpk_Q3_sparse", "cpu1", "15W")
        self.add("tradeoff", "freq_Q3_full", "cpu1", "15W")
        for mode in ("10W", "15W"):
            self.add("replay", "cpk_Q3_full", "cpu1", mode)

    def add(self, panel, cid, backend, mode):
        rows = self.table if panel == "table" else self.plots
        spec = review.plots.PARETO_BY_CONFIG.get(cid, {})
        for metric in review.PANELS[panel]:
            rows.append(dict(panel=panel, config_id=cid, backend=backend, mode=mode, metric=metric,
                             method=spec.get("method", "CPK-Net"), density=cid.split("_")[-1],
                             unit=review.METRICS[metric][1], value="1", status="OK",
                             proxy=str(int(spec.get("is_proxy", False))), sampled="0", cv_failed="0",
                             batch="synthetic", precision_source="fixture", measurement="fixture",
                             claim_id="C", source_key=f"{panel}-{len(rows)}"))

    def write(self, release="REVIEW"):
        claims = [dict(claim_id=row["claim_id"], source_key=row["source_key"], release=release)
                  for row in self.table + self.plots]
        for name, rows in (("claims", claims), ("table-data", self.table), ("plot-data", self.plots)):
            with (self.root / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

    def test_export_pins_workspace_revision_and_scratch(self):
        source = self.hq / "bundle/J-01/v01"
        target = self.hq / "results/J-02/v01"
        review._check_paths(source, [target / "data", target / "figure"])
        with patch.object(review, "__file__", str(self.hq / "old" / self.script.relative_to(self.hq / "project"))), \
                self.assertRaisesRegex(ValueError, "deployed"):
            review._check_paths(source, [target / "data", target / "figure"])
        with patch.object(Path, "cwd", return_value=self.hq), self.assertRaises(ValueError):
            review._check_paths(source, [target / "data"])
        for path in (self.hq / "project/output", self.hq / "results/J-02/v02/data", self.out):
            with self.assertRaises(ValueError):
                review._check_paths(source, [path])
        for path in (target / "data", self.hq / "tmp/other/data"):
            with self.assertRaises(ValueError):
                review._check_paths(self.root, [path])

    def test_table_preview_cannot_consume_revision_and_full_export_is_recorded(self):
        self.write()
        dest = self.hq / "results/J-02/v01"
        # The lexical path crosses the formal directory before resolving into scratch.
        preview = dest / "data/../../../../tmp/test/data"
        review.main(self.args[:-1] + [str(preview)])
        self.assertTrue((self.out / "table.md").is_file())
        self.assertFalse((self.hq / "results").exists())
        self.assertFalse((self.hq / "records").exists())
        self.root = self.hq / "bundle/J-01/v01"
        self.root.mkdir(parents=True)
        self.write()
        args = ["--input-dir", str(self.root), "--data-dir", str(dest / "data")]
        with self.assertRaisesRegex(ValueError, "tmp/"):
            review.main(args)
        self.assertFalse(dest.exists())
        args += ["--figure-dir", str(dest / "figure"), "--allow-review-render"]
        record = self.hq / "records/J-02/v01/task.json"

        def simulate(panel, group, path):
            self.assertEqual(json.loads(record.read_text())["status"], "RUNNING")
            path.write_text(panel)

        with patch.object(review, "_render", side_effect=simulate):
            review.main(args)
        row = json.loads(record.read_text())
        self.assertEqual((row["task_id"], row["run_id"], row["status"], row["exit_code"]),
                         ("J-02", "v01", "SUCCESS", 0))
        self.assertEqual(row["source_sha256"], review.task_record.digest(self.script))
        self.assertTrue(row["started_at"] and row["finished_at"])
        self.assertEqual(row["outputs"], {name: review.task_record.digest(dest / name) for name in
                                          ("data/table.md", "data/figure-data.csv", "figure/tradeoff.png", "figure/replay.png")})
        with self.assertRaises(FileExistsError):
            review.main(args)
        self.assertEqual(json.loads(record.read_text()), row)

    def test_preview_only_uses_project_or_same_test_snapshot(self):
        self.write()
        module = self.script.relative_to(self.hq / "project")
        for checkout in (self.hq / "old", self.hq / "tmp/other"):
            with self.subTest(checkout=checkout), patch.object(review, "__file__", str(checkout / module)), \
                    self.assertRaisesRegex(ValueError, "script"):
                review.main(self.args)
            self.assertFalse(self.out.exists())
        with patch.object(review, "__file__", str(self.root.parent / module)):
            review.main(self.args)
        self.assertTrue((self.out / "table.md").is_file())

    def test_incomplete_revision_keeps_failure_record(self):
        self.root = self.hq / "bundle/J-01/v02"
        self.root.mkdir(parents=True)
        self.write()
        dest = self.hq / "results/J-02/v02"
        with patch.object(review, "_render", side_effect=RuntimeError("interrupted")), self.assertRaises(RuntimeError):
            review.main(["--input-dir", str(self.root), "--data-dir", str(dest / "data"),
                         "--figure-dir", str(dest / "figure"), "--allow-review-render"])
        row = json.loads((self.hq / "records/J-02/v02/task.json").read_text())
        self.assertEqual((row["status"], row["exit_code"]), ("FAILED", 1))
        self.assertTrue(row["finished_at"] and (dest / "data/table.md").exists())

    def test_redirected_inputs_and_outputs(self):
        self.write()
        link = self.root.parent / "link"
        link.symlink_to(self.root.parent.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "redirected"):
            review._check_paths(self.root, [link / "../data"])
        claims = self.root / "claims.csv"
        claims.rename(self.root.parent / claims.name)
        claims.symlink_to(self.root.parent / claims.name)
        with self.assertRaisesRegex(ValueError, "redirected"):
            review.main(self.args)
        self.assertFalse(self.out.exists())

    def test_data_only_audit_and_no_overwrite(self):
        self.table[0]["value"] = "1.23499"
        self.table[1].update(status="MISSING", value="")
        self.table[2].update(status="NA", value="")
        self.table[3]["status"] = "FAIL"
        self.write()
        with patch.object(review, "_render", side_effect=AssertionError):
            review.main(self.args)
        md = (self.out / "table.md").read_text(encoding="utf-8")
        for expected in ("REVIEW RENDER", "NOT approved", "1.23", "缺测", "不适用", "未通过", "gpu_native"):
            self.assertIn(expected, md)
        with (self.out / "figure-data.csv").open(encoding="utf-8") as stream:
            cells = list(csv.DictReader(stream))
        self.assertEqual(len(cells), 60 + 6 + 12)
        self.assertEqual(next(r for r in cells if r["source_key"] == "table-0")["value"], "1.23499")
        self.assertTrue(all(r["eligible"] == "0" for r in cells if r["proxy"] == "1" or r["status"] != "OK"))
        with self.assertRaises(FileExistsError):
            review.main(self.args)
        self.assertEqual((self.out / "table.md").read_text(encoding="utf-8"), md)

    def test_bad_inputs_rejected_before_export(self):
        for row, mutation in [
            (self.table[0], dict(unit="s")), (self.table[1], dict(value="NaN")),
            (self.table[2], dict(status="MISSING")), (self.table[8], dict(value="10")),
            (self.plots[0], dict(mode="10W")), (self.plots[1], dict(config_id="cpk_Q1_sparse")),
            (self.plots[3], dict(proxy="0")), (self.plots[-1], dict(metric="power_w")),
        ]:
            with self.subTest(change=mutation), patch.dict(row, mutation):
                self.write()
                with self.assertRaises(ValueError):
                    review.main(self.args)
        self.write("HOLD")
        with self.assertRaisesRegex(ValueError, "REVIEW"):
            review.main(self.args)
        self.assertFalse(self.out.exists())

    def test_plot_cannot_drop_failed_cv_warning(self):
        for row in self.table:
            if (row["config_id"], row["backend"]) == ("cpk_Q3_sparse", "cpu1"):
                row["cv_failed"] = "1"
                if row["metric"] == "cv_pct":
                    row["value"] = "12"
        self.write()
        with self.assertRaisesRegex(ValueError, "inconsistent path flags"):
            review.prepare(self.root)
        for row in self.plots[:3]:
            row["cv_failed"] = "1"
        self.write()
        paths = review.prepare(self.root)
        group = paths["tradeoff"][("cpk_Q3_sparse", "cpu1", "15W")]
        self.assertTrue(all(r["eligible"] == 0 for r in group.values()))

    def test_same_evidence_cannot_change_status_across_panels(self):
        row = self.plots[0]
        original = next(r for r in self.table if r["config_id"] == row["config_id"]
                        and r["backend"] == row["backend"] and r["metric"] == row["metric"])
        row.update(source_key=original["source_key"], claim_id="other", status="FAIL")
        self.write()
        with self.assertRaisesRegex(ValueError, "conflicting value or status"):
            review.prepare(self.root)

    def test_replay_pair_and_explicit_missing(self):
        self.plots[-1].update(value="", status="MISSING")
        self.write()
        review.prepare(self.root)
        del self.plots[-6:]
        self.write()
        with self.assertRaisesRegex(ValueError, "unpaired"):
            review.prepare(self.root)

    def test_nested_outputs_rejected_before_write(self):
        self.write()
        for path in (self.root, self.root / "graphs", self.out / "graphs", self.out.parent):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "disjoint"):
                review.main(self.args + ["--figure-dir", str(path), "--allow-review-render"])
        self.assertFalse(self.out.exists())
        self.assertFalse((self.root / "graphs").exists())

    def test_review_render_dispatch_only(self):
        self.write()
        figures = self.out.parent / "figures"
        with patch.dict("sys.modules", {"matplotlib": None, "matplotlib.figure": None}), \
                patch.object(review, "_render") as render:
            review.main(self.args + ["--figure-dir", str(figures), "--allow-review-render"])
        self.assertEqual([(c.args[0], c.args[2]) for c in render.call_args_list],
                         [("tradeoff", figures / "tradeoff.png"), ("replay", figures / "replay.png")])
        self.assertEqual(list(figures.iterdir()), [])
