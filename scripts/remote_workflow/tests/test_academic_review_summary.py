"""Explicit-ledger integrity/statistics checks; execute on haiqin only."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from scripts.remote_workflow import academic_review_summary as review
from scripts.remote_workflow.metrics_contract import PREDICTION_FIELDS, compute_prediction_metrics, parse_prediction_file
from scripts.remote_workflow.model_plan import expected_phases, model_plan


class AcademicReviewSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runs = self.root / "runs"
        self.runs.mkdir()

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def lfd_summary(self, method="SCM", version=review.LFD_ALGORITHM_VERSION):
        history = []
        for index in range(3):
            row = {"refinement": index, "num_cells": 2 ** index,
                   "num_nodes": 8 * 2 ** index, "cell_width_m": 2. / 2 ** index}
            if index:
                row.update(max_relative_pair_cost_difference_bound=1e-7,
                           max_pair_cost_difference_bound_m=2e-7,
                           max_auto_frobenius_difference_m=1e-8,
                           max_cross_frobenius_difference_m=1e-8, passed=True)
            history.append(row)
        return {"architecture": "LFDMFP", "method": method, "algorithm_version": version,
                "water_bottom_m": 2., "integration_depth_grid_m": [(i + .5) / 16 for i in range(32)],
                "integration_weights_m": [1 / 16] * 32,
                "lfd_quadrature": {"rule": "composite_gauss_legendre_open_8", "order": 8,
                    "metric": "max_pair_unit_pressure_cost_difference_bound_over_water_depth",
                    "matrix_norm": "frobenius", "operator_dtype": "complex128",
                    "coverage": "all_ranges_frequencies_and_pairs", "status": "passed",
                    "required_consecutive_passes": 2, "continuous_error_bound_claimed": False,
                    "interval_m": [0., 2.], "initial_max_cell_m": 2., "initial_num_cells": 1,
                    "num_cells": 4, "refinement": 2, "max_refinements": 4, "rtol": 1e-5,
                    "history": history}}

    def fixture(self, protocol="Q1", seed=2026, network="NiuFNN", method="SCM", run_id=None):
        run_id = run_id or f"fixture-{protocol}-{method}-{network}-{seed}"
        run = self.runs / run_id
        selection = {"methods": [method], "networks": [network]}
        plan = model_plan("selected", selection)
        config = {"validation": {"seed": seed, "device": "cuda"}, "training": {"epochs": 1}}
        source = b"# frozen source\n"
        inventory = [{"path": "scripts/frozen.py", "size": len(source), "sha256": review.sha256(source)}]
        source_hash = review.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode())
        config_hash = review.sha256(json.dumps(config, sort_keys=True).encode())
        model_dir = run / "project/outputs/networks_results" / method / plan[0]["model"]
        prediction = model_dir / "test_outputs/example_predictions_1109_100000.csv"
        prediction.parent.mkdir(parents=True)
        with prediction.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(PREDICTION_FIELDS)
            writer.writerow([0, 1, .5, 1.1, 1., .1])
            writer.writerow([1, 2, 1.5, 2.1, 2., .1])
        metric = {"method": method, "model": plan[0]["model"],
                  **compute_prediction_metrics(parse_prediction_file(prediction))}
        if review.architecture_family(network) == "neural":
            metric["epochs"] = 1
            self.write(model_dir / "train_outputs/example_history_1109_100000.json",
                       [{"epoch": 1, "lr": .01, "loss_space": "km", "train_loss": .2,
                         "val_loss": .3, "train_mae_km": .2, "val_mae_km": .3,
                         "train_rmse_km": .3, "val_rmse_km": .4}])
            self.write(model_dir / "train_outputs/example_summary_1109_100000.json",
                       {"method": method, "model_name": plan[0]["model"], "seed": seed,
                        "training_stage": "supervised_training", "paper_status": "fixture",
                        "end_epoch": 1, "start_epoch": 1})
        elif network == "LFDMFP":
            self.write(model_dir / "reference_outputs/example_mfp_summary_1109_100000.json",
                       self.lfd_summary(method))
        checks = [{"name": name, "status": "PASS"} for name in sorted(expected_phases("selected", selection))]
        report = {"schema_version": 1, "pack": "base_pack", "status": "PASS", "exit_code": 0,
                  "not_run": [], "run_id": run_id, "suite": "selected", "selection": selection,
                  "purpose": "configured_model_selection_without_accuracy_acceptance_threshold",
                  "model_plan": plan, "checks": checks, "metrics": [metric],
                  "source_sha256": source_hash, "config_sha256": config_hash}
        self.write(run / "report.json", report)
        self.write(run / "reports/metrics.json", {"status": "PASS", "purpose": report["purpose"], "metrics": [metric]})
        self.write(run / "request.json", {"pack": "base_pack", "run_id": run_id, "suite": "selected",
                                          "config": config, "selection": selection})
        self.write(run / "manifest.json", {"pack": "base_pack", "run_id": run_id, "suite": "selected",
                                           "selection": selection, "source_sha256": source_hash,
                                           "config_sha256": config_hash, "files": inventory})
        frozen = run / "project/scripts/frozen.py"
        frozen.parent.mkdir(parents=True, exist_ok=True)
        frozen.write_bytes(source)
        return {"protocol": protocol, "method": method, "seed": seed, "run_id": run_id,
                "expected_networks": [network]}

    def ledger(self, entries):
        return {"schema_version": 1, "pack": "base_pack", "expected_slots": sum(len(e["expected_networks"]) for e in entries), "entries": entries}

    def supersession_fixture(self):
        old = self.fixture(run_id="original-mixed-pass")
        replacement = self.fixture(network="LFDMFP", run_id="replacement-v2-pass")
        old_run = self.runs / old["run_id"]
        new_run = self.runs / replacement["run_id"]
        lf_model = review.resolve_selection("SCM", "LFDMFP")["model"]
        shutil.copytree(new_run / "project/outputs/networks_results/SCM" / lf_model,
                        old_run / "project/outputs/networks_results/SCM" / lf_model)
        physics = old_run / "project/outputs/networks_results/SCM" / lf_model / "reference_outputs/example_mfp_summary_1109_100000.json"
        self.write(physics, self.lfd_summary(version="legacy_v1_not_accepted"))
        report = json.loads((old_run / "report.json").read_text())
        report["selection"]["networks"].append("LFDMFP")
        report["model_plan"] = model_plan("selected", report["selection"])
        report["checks"] = [{"name": n, "status": "PASS"} for n in sorted(expected_phases("selected", report["selection"]))]
        new_report = json.loads((new_run / "report.json").read_text())
        report["metrics"].extend(new_report["metrics"])
        self.write(old_run / "report.json", report)
        for name in ("request.json", "manifest.json"):
            doc = json.loads((old_run / name).read_text())
            doc["selection"] = report["selection"]
            self.write(old_run / name, doc)
        self.write(old_run / "reports/metrics.json", {"status": "PASS", "purpose": report["purpose"], "metrics": report["metrics"]})
        old["excluded_networks"] = [{"network": "LFDMFP", "reason": "v1 quadrature not accepted",
                                      "replacement_run_id": replacement["run_id"]}]
        return old, replacement

    def test_superseded_original_is_retained_and_only_replacement_is_active(self):
        old, replacement = self.supersession_fixture()
        ledger = self.ledger([old, replacement])
        review.validate_ledger(ledger)
        retired, sources = [], {}
        active = review.read_entry(old, self.runs, "delivery", sources, retired)
        active.extend(review.read_entry(replacement, self.runs, "delivery", sources, retired))
        review.validate_replacements(active, retired)
        self.assertEqual(len(active), 2)
        self.assertEqual(len(retired), 1)
        self.assertEqual(retired[0]["reported_metric"]["model"], "scm_lfdmfp_range")
        self.assertEqual(retired[0]["physics_summary"]["algorithm_version"], "legacy_v1_not_accepted")
        self.assertEqual(retired[0]["replacement_run_id"], replacement["run_id"])
        ledger_path = self.root / "ledger-final.json"
        self.write(ledger_path, ledger)
        output = self.root / "superseded-output"
        self.assertEqual(review.main(["--ledger", str(ledger_path), "--runs-root", str(self.runs),
                                     "--layout", "delivery", "--output-dir", str(output)]), 0)
        self.assertEqual(len(json.loads((output / "slots.json").read_text())), 2)
        for suffix in ("json", "csv", "md"):
            self.assertTrue((output / f"superseded.{suffix}").is_file())

    def test_superseded_ledger_rejects_missing_duplicate_and_illegal_exclusions(self):
        old, replacement = self.supersession_fixture()
        with self.assertRaisesRegex(ValueError, "Missing matching active replacement"):
            review.validate_ledger(self.ledger([old]))
        cases = []
        for field, value in (("network", "NiuFNN"), ("reason", " "), ("replacement_run_id", old["run_id"])):
            bad = copy.deepcopy(old)
            bad["excluded_networks"][0][field] = value
            cases.append(bad)
        bad = copy.deepcopy(old)
        bad["excluded_networks"] *= 2
        cases.append(bad)
        for bad in cases:
            with self.subTest(exclusions=bad["excluded_networks"]), self.assertRaises(ValueError):
                review.validate_ledger(self.ledger([bad, replacement]))
        with self.assertRaisesRegex(ValueError, "Duplicate ledger slot"):
            review.validate_ledger(self.ledger([old, replacement, copy.deepcopy(replacement)]))

    def test_exclusions_cannot_hide_failed_or_unplanned_original_models(self):
        old, replacement = self.supersession_fixture()
        run = self.runs / old["run_id"]
        report = json.loads((run / "report.json").read_text())
        report["status"] = "FAIL"
        self.write(run / "report.json", report)
        with self.assertRaisesRegex(ValueError, "terminal PASS"):
            review.read_entry(old, self.runs, "delivery", {}, [])
        report["status"] = "PASS"
        report["model_plan"] = report["model_plan"][:1]
        self.write(run / "report.json", report)
        with self.assertRaisesRegex(ValueError, "active plus excluded"):
            review.read_entry(old, self.runs, "delivery", {}, [])

    def test_replacement_rejects_old_version_unconverged_and_incomplete_certificate(self):
        summary = self.lfd_summary()
        variants = []
        old = copy.deepcopy(summary)
        old["algorithm_version"] = "legacy_v1"
        variants.append(old)
        missing = copy.deepcopy(summary)
        del missing["lfd_quadrature"]
        variants.append(missing)
        for field, value in (("status", "failed"), ("continuous_error_bound_claimed", True)):
            bad = copy.deepcopy(summary)
            bad["lfd_quadrature"][field] = value
            variants.append(bad)
        bad = copy.deepcopy(summary)
        bad["lfd_quadrature"]["history"][-2]["passed"] = False
        bad["lfd_quadrature"]["history"][-2]["max_relative_pair_cost_difference_bound"] = .1
        bad["lfd_quadrature"]["history"][-2]["max_pair_cost_difference_bound_m"] = .2
        variants.append(bad)
        for bad in variants:
            with self.subTest(summary=bad), self.assertRaises(ValueError):
                review.validate_lfd_summary(bad)
        self.assertIsNone(review.validate_lfd_summary(summary))

    def test_replacement_must_match_original_test_identity(self):
        old, replacement = self.supersession_fixture()
        retired = []
        active = review.read_entry(old, self.runs, "delivery", {}, retired)
        active.extend(review.read_entry(replacement, self.runs, "delivery", {}, retired))
        active[-1]["test_identity_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "same original test windows"):
            review.validate_replacements(active, retired)

    def test_ledger_rejects_duplicate_slots_and_wrong_count_and_path_escape(self):
        entry = self.fixture()
        for entries in ([entry, copy.deepcopy(entry)],):
            with self.assertRaisesRegex(ValueError, "Duplicate ledger slot"):
                review.validate_ledger(self.ledger(entries))
        ledger = self.ledger([entry])
        ledger["expected_slots"] = 59
        with self.assertRaisesRegex(ValueError, "enumerates 1"):
            review.validate_ledger(ledger)
        ledger = self.ledger([{**entry, "run_id": "../history"}])
        with self.assertRaisesRegex(ValueError, "directory name"):
            review.validate_ledger(ledger)

    def test_one_seed_sd_is_null_and_training_stage_is_observed(self):
        row = review.read_entry(self.fixture(), self.runs, "delivery", {})[0]
        summary, equal = review.aggregate([row])
        self.assertEqual(summary[0]["n"], 1)
        self.assertIsNone(summary[0]["mae_m"]["sample_sd"])
        self.assertEqual(row["training_stage"], "supervised_training")
        self.assertEqual(equal[0]["status"], "unavailable_incomplete_protocol_seed_grid")
        self.assertIsNone(equal[0]["mae_m"])

    def test_equal_weight_is_paired_protocol_mean_then_sample_sd(self):
        rows = []
        for seed, offset in ((2026, 0), (2027, 4)):
            for i, protocol in enumerate(("Q1", "Q2", "Q3", "Q4"), 1):
                rows.append({"protocol": protocol, "method": "SCM", "network": "NiuFNN",
                             "model": "scm_niu_fnn_range", "seed": seed, "run_id": f"{protocol}-{seed}",
                             "mae_m": i + offset, "rmse_m": 2 * i + offset})
        _, equal = review.aggregate(rows)
        self.assertEqual(equal[0]["n"], 2)
        self.assertAlmostEqual(equal[0]["mae_m"]["mean"], 4.5)
        self.assertAlmostEqual(equal[0]["mae_m"]["sample_sd"], 8 ** .5)
        self.assertAlmostEqual(equal[0]["rmse_m"]["mean"], 7.)

    def test_missing_or_duplicate_reported_model_is_rejected(self):
        entry = self.fixture()
        run = self.runs / entry["run_id"]
        report = json.loads((run / "report.json").read_text())
        original = copy.deepcopy(report["metrics"])
        for metrics in ([], original * 2):
            report["metrics"] = metrics
            self.write(run / "report.json", report)
            self.write(run / "reports/metrics.json", {"status": "PASS", "purpose": report["purpose"], "metrics": metrics})
            with self.assertRaisesRegex(ValueError, "metrics differ|no model results"):
                review.read_entry(entry, self.runs, "delivery", {})

    def test_config_tamper_failed_phase_and_seed_pin_are_rejected(self):
        entry = self.fixture()
        run = self.runs / entry["run_id"]
        request = json.loads((run / "request.json").read_text())
        request["config"]["validation"]["seed"] = 3
        self.write(run / "request.json", request)
        with self.assertRaisesRegex(ValueError, "config_sha256 mismatch"):
            review.read_entry(entry, self.runs, "delivery", {})
        request["config"]["validation"]["seed"] = entry["seed"]
        self.write(run / "request.json", request)
        report = json.loads((run / "report.json").read_text())
        report["checks"][0]["status"] = "RUNNING"
        self.write(run / "report.json", report)
        with self.assertRaisesRegex(ValueError, "Unsuccessful phase"):
            review.read_entry(entry, self.runs, "delivery", {})

    def test_remote_export_and_frozen_source_are_verified(self):
        entry = self.fixture()
        run = self.runs / entry["run_id"]
        with self.assertRaisesRegex(ValueError, "exported evidence"):
            review.read_entry(entry, self.runs, "remote", {})
        delivery = run / "export/data"
        delivery.mkdir(parents=True)
        for name in ("report.json", "request.json", "manifest.json", "reports", "project"):
            source = run / name
            if source.is_dir():
                shutil.copytree(source, delivery / name)
            else:
                shutil.copyfile(source, delivery / name)
        self.assertEqual(len(review.read_entry(entry, self.runs, "remote", {})), 1)
        (run / "project/scripts/frozen.py").write_text("# tampered\n")
        with self.assertRaisesRegex(ValueError, "Frozen remote source differs"):
            review.read_entry(entry, self.runs, "remote", {})

    def test_only_explicit_runs_and_failure_retains_diagnostics(self):
        entry = self.fixture()
        self.write(self.runs / "unrelated-broken-run/report.json", {"status": "FAIL"})
        ledger_path = self.root / "ledger.json"
        ledger = self.ledger([entry])
        ledger.update(attempts=[], status="complete", predeclared_configs={})
        self.write(ledger_path, ledger)
        output = self.root / "summary"
        args = ["--ledger", str(ledger_path), "--runs-root", str(self.runs), "--layout", "delivery", "--output-dir", str(output)]
        self.assertEqual(review.main(args), 0)
        self.assertEqual(json.loads((output / "diagnostics.json").read_text())["status"], "PASS")
        (self.runs / entry["run_id"] / "reports/metrics.json").unlink()
        failed = self.root / "failed"
        args[-1] = str(failed)
        self.assertEqual(review.main(args), 1)
        self.assertEqual(json.loads((failed / "diagnostics.json").read_text())["status"], "FAIL")
        self.assertFalse((failed / "summary.csv").exists())


if __name__ == "__main__":
    unittest.main()
