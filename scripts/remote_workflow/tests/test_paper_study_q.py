"""Public native-Q plan and fit-only gate contracts, without training."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from scripts.remote_workflow.paper_study import (
    _LD2022_MODEL, required_delivery, study_fit_policy, study_selection, validate_plan,
)
from scripts.remote_workflow.paper_study_q_data import NativeQLdSourceWorker, NativeQPrepareWorker, phase_evidence
from scripts.remote_workflow.paper_study_q_plan import q_stage_settings
from scripts.remote_workflow.paper_study_q_target import NativeQTargetWorker
from scripts.remote_workflow.paper_study_worker import worker_class


def _run(network, split="full"):
    return f"20261109T022500Z-base-{split}-SCM-{network}-123abcde"


def _plan(model="ACA_Author", profile="gate"):
    return {
        "schema_version": 1, "study": "nativeq-target", "profile": profile,
        "purpose": "Q engineering or formal fit",
        "gate": None if profile == "gate" else {"run_id": _run(model), "report_sha256": "a" * 64},
        "case": {"protocol": "Q2", "model": model, "seed": 2026, "epochs": 1 if profile == "gate" else 100},
        "data": {
            "prepared": {"run_id": _run("ACA_Author+LD_Paper+MTCL_Paper"),
                         "manifest": {"path": "/frozen/data/manifest.json", "sha256": "b" * 64}},
            "warm_start": None if model == "ACA_Author" else {
                "run_id": _run(model), "manifest": {"path": "/frozen/source/manifest.json", "sha256": "c" * 64},
                "checkpoint": {"path": "/frozen/source/best.pt", "sha256": "d" * 64},
            },
        },
    }


class NativeQWorkflowTests(unittest.TestCase):
    def test_roles_and_selection_are_explicit(self):
        self.assertIs(worker_class("nativeq-prepare"), NativeQPrepareWorker)
        self.assertIs(worker_class("nativeq-ld-source"), NativeQLdSourceWorker)
        self.assertIs(worker_class("nativeq-target"), NativeQTargetWorker)
        self.assertNotEqual(NativeQPrepareWorker.resource_lock, NativeQTargetWorker.resource_lock)
        self.assertEqual(NativeQLdSourceWorker.resource_lock, NativeQTargetWorker.resource_lock)
        for model in ("ACA_Author", "LD_Paper", "MTCL_Paper"):
            gate, formal = _plan(model), _plan(model, "formal")
            formal["case"].update(seed=2028, protocol="Q4")
            self.assertEqual(validate_plan(gate), gate)
            self.assertEqual(validate_plan(formal), formal)
            self.assertEqual(study_selection(gate["study"], gate)["networks"], [model])
            self.assertEqual(study_fit_policy(gate), study_fit_policy(formal))

    def test_rejects_wrong_case_source_or_gate_identity(self):
        for alter in (
            lambda plan: plan.update(case=[]),
            lambda plan: plan["case"].update(epochs=100),
            lambda plan: plan["case"].update(seed=2027),
            lambda plan: plan["case"].update(protocol="Q5"),
            lambda plan: plan["data"].update(warm_start=None),
            lambda plan: plan["data"]["warm_start"].update(run_id=_run("MTCL_Paper")),
            lambda plan: plan["data"]["prepared"].update(run_id=_run("LD_Paper")),
            lambda plan: plan["data"]["prepared"]["manifest"].update(path="/frozen/../manifest.json"),
        ):
            plan = _plan("LD_Paper")
            alter(plan)
            with self.assertRaises(ValueError):
                validate_plan(plan)
        formal = _plan("ACA_Author", "formal")
        formal["gate"]["run_id"] = _run("LD_Paper")
        with self.assertRaises(ValueError):
            validate_plan(formal)

    def test_source_gate_and_formal_policy(self):
        data = {"plan": {"path": "scripts/ld-q-plan.json", "sha256": "a" * 64},
                "inputs": [{"path": "/test/solver.env", "sha256": "b" * 64}]}
        source = {"schema_version": 1, "study": "nativeq-ld-source", "profile": "gate", "purpose": "pure sim",
                  "gate": None, "data": data, "model": _LD2022_MODEL,
                  "class_grid_km": {"first": 0.5, "last": 10.0},
                  "source": q_stage_settings("LD_Paper", seed=2026, epochs=1)}
        self.assertEqual(validate_plan(source), source)
        formal = copy.deepcopy(source)
        formal.update(profile="formal", gate={"run_id": _run("LD_Paper"), "report_sha256": "c" * 64})
        formal["source"]["epochs"] = 20
        self.assertEqual(validate_plan(formal), formal)
        formal["class_grid_km"]["first"] = 1.0
        with self.assertRaises(ValueError):
            validate_plan(formal)

    def test_gate_execution_never_calls_heldout(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "reports").mkdir()
            worker = NativeQTargetWorker(root)
            worker.plan = _plan("MTCL_Paper")
            worker.case, worker.formal = worker.plan["case"], False
            worker.prerequisites = Mock(return_value={"heldout_opened": False})
            worker.fit_target = Mock(return_value={"best_epoch": 1, "epochs": 1})
            worker.heldout_delivery = Mock(side_effect=AssertionError("heldout opened during gate"))
            result = worker.run_study()
            self.assertFalse(result["heldout_evaluated"])
            self.assertNotIn("heldout_delivery", worker.phases)
            self.assertIsNone(json.loads((root / "reports/study-artifacts.json").read_bytes())["heldout"])
            worker.heldout_delivery.assert_not_called()
        self.assertNotIn("reports/heldout-predictions.csv", required_delivery("nativeq-target", "gate"))
        self.assertIn("reports/heldout-predictions.csv", required_delivery("nativeq-target", "formal"))

    def test_historical_dataset_link_cannot_escape_dataset_cache(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            history = root / "runs" / _run("NiuFNN", "before") / "project/outputs/Datasets"
            history.mkdir(parents=True)
            cache = root / "datasets/SCM/frozen/data.h5"
            cache.parent.mkdir(parents=True)
            cache.touch()
            reference = history / "fit.h5"
            reference.symlink_to(cache)
            worker = NativeQPrepareWorker(root)
            worker.config = {"remote": {"workspace": str(root)}}
            self.assertTrue(worker.additional_input_path(reference))
            reference.unlink()
            reference.symlink_to(root / "outside.h5")
            self.assertFalse(worker.additional_input_path(reference))

    def test_prerequisite_evidence_requires_passing_phase(self):
        report = {"checks": [{"name": "source_pretraining", "status": "PASS", "result": {"epochs": 20}}]}
        self.assertEqual(phase_evidence(report, "source_pretraining"), {"epochs": 20})
        with self.assertRaises(ValueError):
            phase_evidence(report, "heldout_prediction")


if __name__ == "__main__":
    unittest.main()
