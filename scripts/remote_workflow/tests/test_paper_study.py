"""Plan, launch, and delivery regression checks without training."""
from __future__ import annotations

from contextlib import redirect_stderr
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.remote_workflow import remote
from scripts.remote_workflow.paper_study import (
    DELIVERY, load_plan, plan_sha256, sha256_file, study_code_sha256, study_selection,
    validate_frozen_plan_input, validate_plan, verify_study_delivery,
)
from scripts.remote_workflow.paper_study_aca import AcaStudyWorker
from scripts.remote_workflow.paper_study_transfer import LdStudyWorker, MtclStudyWorker
from scripts.remote_workflow.paper_study_worker import worker_class


RUN = "20261109T120000Z-base-full-SCM-LD_Paper-01234567"


def plan_fixture():
    stage = {"seed": 2026, "epochs": 1, "train_batch_size": 8, "validation_batch_size": 8,
             "shuffle_training": True, "select_by": "rmse_km", "gradient_clip_norm": None,
             "optimizer": {"name": "Adam", "parameters": {"lr": 1e-4, "betas": [0.9, 0.999],
                                                            "eps": 1e-8, "weight_decay": 0.0, "amsgrad": False}}}
    return {
        "schema_version": 1, "study": "ld2022", "profile": "gate", "purpose": "test gate",
        "data": {"plan": {"path": "simulation/ld2022/gate.json", "sha256": "1" * 64},
                 "inputs": [{"path": "/test/Origindata/file.mat", "sha256": "2" * 64}]},
        "model": {"input_pairs": 231, "input_freq_bins": 9, "base_channels": 128, "dropout": 0.3,
                  "num_classes": 165, "hidden_features": 2048, "sigma_km": 0.04,
                  "smoothing_alpha": 0.5, "relative_margin": 0.1},
        "class_grid_km": {"first": 1.0, "last": 10.0},
        "source": copy.deepcopy(stage), "target": copy.deepcopy(stage),
        "approved_changed_axes": [], "gate": None,
    }


class PaperStudyTests(unittest.TestCase):
    def test_method_specific_plans_and_workers(self):
        ld = plan_fixture()
        self.assertIs(worker_class("ld2022"), LdStudyWorker)
        self.assertIs(worker_class("aca2025"), AcaStudyWorker)
        self.assertIs(worker_class("mtcl2026"), MtclStudyWorker)
        self.assertEqual(study_selection("aca2025")["networks"], ["ACA_Author"])
        self.assertEqual(study_selection("mtcl2026")["networks"], ["MTCL_Paper"])
        aca = {key: ld[key] for key in ("schema_version", "profile", "purpose", "data", "gate")}
        aca.update(study="aca2025", training={"seed": 2026, "source_epochs": 1, "target_epochs": 1})
        self.assertEqual(validate_plan(aca), aca)
        with self.assertRaisesRegex(ValueError, "ACA gate"):
            validate_plan(aca | {"training": aca["training"] | {"source_epochs": 2}})
        mtcl = copy.deepcopy(ld)
        del mtcl["class_grid_km"]
        mtcl.update(study="mtcl2026", model={"input_pairs": 231, "input_freq_bins": 12, "base_channels": 64,
            "dropout": 0.0, "task_channels": 64, "hidden_features": 256, "contrastive_margin": 1.0,
            "contrastive_weight": 0.1, "range_neighborhood_km": 0.03, "depth_neighborhood_m": 25.0})
        mtcl["source"]["scheduler"] = {"name": "StepLR", "step_size": 100, "gamma": 0.1}
        mtcl["target"]["scheduler"] = {"name": "StepLR", "step_size": 10, "gamma": 0.9}
        for name in ("source", "target"):
            mtcl[name].update(train_batch_size=200, validation_batch_size=200)
            mtcl[name]["optimizer"]["parameters"]["lr"] = 1e-3
        self.assertEqual(validate_plan(mtcl), mtcl)
        mtcl["target"]["scheduler"]["step_size"] = 100
        with self.assertRaisesRegex(ValueError, "MTCL target scheduler"):
            validate_plan(mtcl)

    def test_strict_schema_and_budgets(self):
        candidate = plan_fixture()
        self.assertEqual(validate_plan(candidate), candidate)
        for alter in (
            lambda plan: plan.update(arbitrary_command="echo"),
            lambda plan: plan.update(study="not-allowlisted"),
            lambda plan: plan.update(profile="formal"),
            lambda plan: plan["source"].update(epochs=20),
            lambda plan: plan["target"].update(select_by="heldout"),
            lambda plan: plan["data"]["plan"].update(path="simulation/../outside.json"),
            lambda plan: plan["data"]["inputs"].append(plan["data"]["inputs"][0]),
            lambda plan: plan["data"]["inputs"][0].update(path="relative/file"),
            lambda plan: plan["model"].update(stage="simulation_pretrain"),
            lambda plan: plan["model"].update(hidden_features=32),
            lambda plan: plan["class_grid_km"].update(first=2.0),
            lambda plan: plan.update(approved_changed_axes=["frequency_hz"]),
        ):
            invalid = copy.deepcopy(candidate)
            alter(invalid)
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_plan(invalid)
        candidate.update(profile="formal", gate={"run_id": RUN, "report_sha256": "1" * 64})
        candidate["source"]["epochs"] = 20
        candidate["target"]["epochs"] = 30
        self.assertEqual(validate_plan(candidate), candidate)

    def test_data_plan_hash_is_checked_inside_frozen_snapshot(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            candidate = plan_fixture()
            path = root / candidate["data"]["plan"]["path"]
            path.parent.mkdir(parents=True)
            data = {"schema": "swellex-ld2022-data-plan-v1", "profile": "gate",
                    "inputs": {item["path"]: item["sha256"] for item in candidate["data"]["inputs"]}}
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                validate_frozen_plan_input(root, candidate)
            candidate["data"]["plan"]["sha256"] = sha256_file(path)
            self.assertEqual(validate_frozen_plan_input(root, candidate), path.resolve())
            path.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                validate_frozen_plan_input(root, candidate)
            path.write_text(json.dumps(data | {"profile": "formal"}))
            candidate["data"]["plan"]["sha256"] = sha256_file(path)
            with self.assertRaisesRegex(ValueError, "profile or inputs"):
                validate_frozen_plan_input(root, candidate)

    def test_public_entry_builds_frozen_plan_request_and_keeps_status_id(self):
        with tempfile.TemporaryDirectory() as name:
            plan = Path(name) / "plan.json"
            candidate = plan_fixture()
            plan.write_text(json.dumps(candidate))
            with (
                patch.object(remote, "_launch_request", return_value=0) as launch,
                patch.object(remote, "make_run_id", return_value=RUN) as identity,
            ):
                self.assertEqual(remote.main(["paper-study", "--plan", str(plan)]), 0)
            config, request, data = launch.call_args.args
            identity.assert_called_once_with("base_pack", config, study_selection("ld2022"))
            self.assertEqual(request["suite"], "paper-study")
            self.assertEqual(request["run_id"], RUN)
            self.assertEqual(request["study_plan"], candidate)
            self.assertEqual(request["study_plan_sha256"], plan_sha256(candidate))
            self.assertEqual(data, candidate["data"])
            self.assertTrue(remote.run_dir(config, RUN).endswith("/runs/" + RUN))
            with redirect_stderr(io.StringIO()):
                for args in (["paper-study"], ["paper-study", "--plan", str(plan), "--no-cache"],
                             ["check", "--plan", str(plan)]):
                    with self.subTest(args=args), self.assertRaises(SystemExit):
                        remote.make_parser().parse_args(args)
            plan.write_text('{"study":"ld2022","study":"other"}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_plan(plan)

    def test_formal_gate_rechecks_passing_same_code(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            other = root / RUN
            other.mkdir()
            gate_plan = plan_fixture()
            gate_digest = plan_sha256(gate_plan)
            (other / "request.json").write_text(json.dumps({"study_plan": gate_plan}))
            manifest = {"files": [{"path": "scripts/remote_workflow/paper_study_worker.py",
                                  "size": 1, "sha256": "3" * 64}],
                        "suite": "paper-study", "run_id": RUN, "source_sha256": "4" * 64,
                        "study_plan_sha256": gate_digest}
            code_hash = study_code_sha256(manifest)
            (other / "manifest.json").write_text(json.dumps(manifest))
            report = {"status": "PASS", "suite": "paper-study", "pack": "base_pack", "run_id": RUN,
                      "study": "ld2022", "profile": "gate", "code_sha256": code_hash,
                      "source_sha256": "4" * 64, "study_plan_sha256": gate_digest,
                      "checks": [{"name": phase, "status": "PASS"} for phase in LdStudyWorker(root / RUN).phases]}
            path = other / "report.json"
            path.write_text(json.dumps(report))
            worker = LdStudyWorker(root / RUN.replace("01234567", "89abcdef"))
            worker.plan = plan_fixture() | {"gate": {"run_id": RUN, "report_sha256": sha256_file(path)}}
            worker.report["code_sha256"] = code_hash
            self.assertTrue(worker.check_engineering_gate()["required"])
            worker.plan["source"]["optimizer"]["parameters"]["lr"] = 5e-4
            with self.assertRaisesRegex(ValueError, "training choices"):
                worker.check_engineering_gate()
            worker.report["code_sha256"] = "6" * 64
            with self.assertRaisesRegex(ValueError, "same executable"):
                worker.check_engineering_gate()
            path.write_text(json.dumps(report | {"status": "FAIL"}))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                worker.check_engineering_gate()

    def test_failed_finetune_never_calls_heldout(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            run = root / "runs" / RUN
            run.mkdir(parents=True)
            worker = LdStudyWorker(run)
            worker.config = {"remote": {"workspace": str(root)}}
            calls = []
            worker.setup = Mock(side_effect=lambda: calls.append("setup"))
            worker.environment = Mock()
            worker.check_engineering_gate = Mock()
            worker.generate = Mock()
            worker._train = Mock(return_value={"checkpoint": "source-only"})
            worker.target = Mock(side_effect=ValueError("target failure"))
            worker.predict_heldout = Mock()
            worker.export_study = Mock()
            self.assertEqual(worker.execute(), 1)
            self.assertEqual(calls, ["setup"])
            worker._train.assert_called_once_with("source")
            worker.target.assert_called_once()
            worker.predict_heldout.assert_not_called()
            worker.export_study.assert_called_once_with("FAIL")
            self.assertIn("heldout_prediction", worker.report["not_run"])

    def test_delivery_requires_complete_identity_and_hashes(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            report = {"run_id": RUN, "study": "ld2022", "profile": "gate", "status": "PASS",
                      "study_plan_sha256": "1" * 64, "source_sha256": "2" * 64}
            items = []
            for filename in ("manifest.json", "request.json", "reports/study-artifacts.json", "reports/source-stage.json",
                             "reports/data-result.json", "reports/data-plan.json", "reports/partitions.json", "reports/source-bank.json",
                             "reports/target-stage.json", "reports/heldout-stage.json", "reports/heldout-predictions.csv"):
                path = root / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(filename)
                items.append({"path": filename, "size": path.stat().st_size, "sha256": sha256_file(path)})
            (root / DELIVERY).write_text(json.dumps({"schema_version": 1, "pack": "base_pack", **report, "files": items}))
            self.assertEqual(verify_study_delivery(root, report)["files_verified"], 11)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                verify_study_delivery(root, report | {"run_id": "foreign"})
            (root / "reports/heldout-predictions.csv").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "invalid study delivery file"):
                verify_study_delivery(root, report)
