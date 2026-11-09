"""Stdlib routing and heldout boundaries for the native Niu2019 study."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.data_processing.input_contract import METHODS
from scripts.network_training.catalog import ARCHITECTURES
from scripts.remote_workflow.paper_study import (
    required_delivery, study_fit_policy, study_selection, validate_frozen_plan_input, validate_plan,
)
from scripts.remote_workflow.paper_study_identity import (
    make_study_run_id, parse_study_run_id, validate_study_run_id, verify_study_report_route,
)
from scripts.remote_workflow.paper_study_niu import MEASURED_FILES, NiuStudyWorker
from scripts.remote_workflow.paper_study_niu_plan import (
    EVENT_MANIFEST, EVENT_SHA256, PHYSICAL_PLAN, PHYSICAL_SHA256, RECIPE, STAGE_ROLES,
)
from scripts.remote_workflow.paper_study_worker import worker_class
from scripts.remote_workflow.paper_study_runtime import artifact_identity
from scripts.remote_workflow.run_identity import parse_run_id


RUN = "20261109T120000Z-base-full-MAG-Niu2019-01234567"
CONFIG = {"dataset": {"split_strategy": "full_interleaved"}}


def _plan(profile):
    return {
        "schema_version": 1, "study": "niu2019", "profile": profile, "purpose": "Niu2019 full MAG hierarchy",
        "gate": {"run_id": RUN, "report_sha256": "0" * 64} if profile == "formal" else None,
        "training": {"recipe": RECIPE},
        "data": {
            "physical_plan": {"path": PHYSICAL_PLAN, "sha256": PHYSICAL_SHA256},
            "event_manifest": {"path": EVENT_MANIFEST, "sha256": EVENT_SHA256},
            "source": {"result": {"path": "/validation/audits/source/data-result.json", "sha256": "1" * 64},
                       "bank": {"path": "/validation/audits/source/source.h5", "sha256": "2" * 64}},
            "measured": {"result": {"path": "/validation/audits/measured/result.json", "sha256": "3" * 64},
                         "holdout": {"path": "/validation/audits/measured/heldout.h5", "sha256": "4" * 64}},
        },
    }


class NiuPaperStudyTests(unittest.TestCase):
    def test_dedicated_identity_preserves_default_catalog(self):
        self.assertNotIn("MAG", METHODS)
        self.assertNotIn("Niu2019", ARCHITECTURES)
        with self.assertRaises(ValueError):
            parse_run_id(RUN)
        selection = study_selection("niu2019")
        self.assertEqual(selection, {"methods": ["MAG"], "networks": ["Niu2019"]})
        self.assertIs(worker_class("niu2019"), NiuStudyWorker)
        self.assertEqual(parse_study_run_id(RUN)["study"], "niu2019")
        validate_study_run_id(RUN, CONFIG, "niu2019", selection)
        self.assertEqual(parse_study_run_id(make_study_run_id(CONFIG, "niu2019", selection))["method"], "MAG")
        for altered in (RUN.replace("MAG", "SCM"), RUN.replace("Niu2019", "NiuFNN"), RUN.replace("full", "before")):
            with self.assertRaises(ValueError):
                parse_study_run_id(altered)
        with self.assertRaises(ValueError):
            verify_study_report_route(RUN, {"suite": "experiment", "study": "niu2019"})
        verify_study_report_route(RUN, {"suite": "paper-study", "study": "niu2019"})

    def test_plan_fixed_resource_recipe_and_distinct_artifacts(self):
        gate, formal = _plan("gate"), _plan("formal")
        self.assertEqual(validate_plan(gate), gate)
        self.assertEqual(validate_plan(formal), formal)
        self.assertEqual(study_fit_policy(gate), study_fit_policy(formal))
        physical_root = Path(__file__).resolve().parents[3]
        self.assertEqual(validate_frozen_plan_input(physical_root, gate), physical_root / PHYSICAL_PLAN)
        for change in (
            lambda p: p["data"]["physical_plan"].update(sha256="2" * 64),
            lambda p: p["training"].update(updates=2),
            lambda p: p["data"]["measured"]["holdout"].update(sha256="2" * 64),
            lambda p: p["data"]["source"]["result"].update(path="/external/result.json"),
            lambda p: p["gate"].update(run_id=RUN.replace("MAG-Niu2019", "SCM-NiuFNN")),
        ):
            bad = _plan("formal")
            change(bad)
            with self.assertRaises(ValueError):
                validate_plan(bad)

    def test_runner_boundary_uses_path_artifacts_and_checks_all_nine(self):
        @dataclass
        class Artifact:
            path: Path
            sha256: str

        def runner(*, source_bank, measured_holdout, code_manifest, output_dir, profile, run_id, device_index):
            for record in (source_bank, measured_holdout, code_manifest):
                self.assertIsInstance(record.path, Path)
            self.assertEqual(profile, "gate")
            self.assertEqual(device_index, 0)
            stages = {}
            for role in STAGE_ROLES:
                directory = output_dir / role
                directory.mkdir(parents=True)
                checkpoint = directory / "best.pt"
                checkpoint.write_text(role)
                manifest = directory / "manifest.json"
                manifest.write_text(json.dumps({
                    "status": "PASS", "identity": {"role": role}, "target_optimizer_updates": 1,
                    "completed_optimizer_updates": 1, "selected_update": 1,
                    "checkpoint": artifact_identity(checkpoint),
                }))
                stages[role] = artifact_identity(manifest)
            summary = output_dir / "summary.json"
            summary.write_text(json.dumps({
                "status": "PASS", "stages": stages, "measured_finetune": False,
                "selected_checkpoints_reloaded": True,
                "identity": {"run_id": run_id, "profile": profile, "method": "MAG", "physical_plan_sha256": PHYSICAL_SHA256,
                             "source_bank": {"path": str(source_bank.path), "sha256": source_bank.sha256},
                             "declared_measured_holdout": {"path": str(measured_holdout.path), "sha256": measured_holdout.sha256},
                             "code_manifest": artifact_identity(code_manifest.path)},
            }))
            return {"status": "PASS", "summary": artifact_identity(summary), "stages": stages,
                    "simulation": None, "measured": None}

        prefix = "scripts.network_training.neural.transfer"
        modules = {prefix + ".contracts": SimpleNamespace(Artifact=Artifact),
                   prefix + ".niu2019_runner": SimpleNamespace(run_niu2019=runner)}
        with TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
            root = Path(directory) / RUN
            (root / "reports").mkdir(parents=True)
            (root / "manifest.json").write_text("{}")
            worker = NiuStudyWorker(root)
            worker.plan = _plan("gate")
            worker.device_index = 0
            result = worker.fit()
            self.assertEqual(set(result["stages"]), set(STAGE_ROLES))
            self.assertEqual(len(list((root / "reports").glob("*-stage.json"))), 9)

    def test_gate_dispatch_never_calls_heldout_delivery(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "reports").mkdir()
            worker = NiuStudyWorker(root)
            worker.plan = _plan("gate")
            worker.prerequisites = Mock(return_value={"measured_hdf5_opened": False})
            worker.fit = Mock(return_value={"profile": "gate"})
            worker.heldout_delivery = Mock(side_effect=AssertionError("gate opened heldout"))
            self.assertEqual(worker.run_study(), {"models": 9, "heldout_evaluated": False})
            worker.heldout_delivery.assert_not_called()
            self.assertNotIn("heldout_delivery", worker.phases)
        self.assertNotIn("reports/measured-range-predictions.csv", required_delivery("niu2019", "gate"))
        self.assertIn("reports/measured-range-predictions.csv", required_delivery("niu2019", "formal"))

    def test_formal_measured_manifest_rejects_a_previous_recipe_or_producer(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            worker = NiuStudyWorker(root / RUN)
            worker.plan = _plan("formal")
            producers = worker.project / "scripts/data_processing"
            producers.mkdir(parents=True)
            for name in MEASURED_FILES:
                (producers / name).write_text(name)
            data = worker.plan["data"]["measured"]
            result_path = root / "data-result.json"
            report = {"schema": "swellex-niu2019-measured-result-v1", "status": "PASS",
                      "physical_plan_sha256": PHYSICAL_SHA256, "event_manifest_sha256": EVENT_SHA256,
                      "sample_counts": {"heldout": 36, "groups": 6},
                      "implementation_sha256": worker.producer_hashes(MEASURED_FILES),
                      "heldout": {**data["holdout"], "rows": list(range(36))}}
            for override in ({}, {"physical_plan_sha256": "f" * 64},
                             {"implementation_sha256": report["implementation_sha256"] | {"niu2019_measured.py": "f" * 64}}):
                result_path.write_text(json.dumps(report | override))
                data["result"] = artifact_identity(result_path)
                if override:
                    with self.assertRaisesRegex(ValueError, "frozen producer"):
                        worker.measured_result()
                else:
                    self.assertEqual(worker.measured_result(), result_path.read_bytes())


if __name__ == "__main__":
    unittest.main()
