"""Public native-Q plan and fit-only gate contracts, without training."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.data_processing.native_q_contract import DATA_SCHEMA, Q_CONTRACTS, STUDY
from scripts.remote_workflow.paper_study import (
    _LD2022_MODEL, required_delivery, sha256_file, study_fit_policy, study_selection, validate_plan,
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
            live_scm = root / "datasets/SCM/frozen/data.h5"
            live_scm.parent.mkdir(parents=True)
            live_scm.touch()
            archived_scm = root / "datasets/archive/SCM/frozen/data.h5"
            archived_scm.parent.mkdir(parents=True)
            archived_scm.touch()
            rbd_cache = root / "datasets/archive/RBD/frozen/data.h5"
            rbd_cache.parent.mkdir(parents=True)
            rbd_cache.touch()
            reference = history / "fit.h5"
            worker = NativeQPrepareWorker(root)
            worker.config = {"remote": {"workspace": str(root)}}
            for target in (live_scm, archived_scm):
                if reference.is_symlink() or reference.exists():
                    reference.unlink()
                reference.symlink_to(target)
                self.assertTrue(worker.additional_input_path(reference))
            for blocked in (rbd_cache, root / "outside.h5"):
                reference.unlink()
                reference.symlink_to(blocked)
                self.assertFalse(worker.additional_input_path(reference))

    def test_nativeq_target_reads_migrated_paper_studies_and_remaps_aca_manifest(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory).resolve()
            prep_id = _run("ACA_Author+LD_Paper+MTCL_Paper")
            prep_run = workspace / "runs" / prep_id
            prep_run.mkdir(parents=True)
            old_data_root = prep_run / "study/data"
            migrated_root = workspace / "datasets/paper_studies/native_q/v1"
            case_dir = migrated_root / "Q2/ACA_Author"
            case_dir.mkdir(parents=True)
            target_h5 = case_dir / "target.h5"
            heldout_h5 = case_dir / "heldout.h5"
            target_h5.write_bytes(b"migrated-target-h5")
            heldout_h5.write_bytes(b"migrated-heldout-h5")

            _, train, val, test, purged, _ = Q_CONTRACTS["Q2"]
            train_count = train - purged
            sig = {"method": "SCM", "input_shape": [2, 231, 9], "frequency_hz": [1.0]}
            native_sig = {"representation": "aca21"}
            manifest_payload = {
                "schema": DATA_SCHEMA, "pack": "base_pack", "study": STUDY, "profile": "formal", "status": "PASS",
                "protocols": {
                    "Q2": {
                        "full_counts": {"train": train_count, "validation": val, "heldout": test},
                        "emitted_counts": {"train": train_count, "validation": val, "heldout": test},
                        "partitions": {"train": {}, "validation": {}, "heldout": {}},
                        "models": {
                            "ACA_Author": {
                                "target": {
                                    "path": str(old_data_root / "Q2/ACA_Author/target.h5"),
                                    "sha256": sha256_file(target_h5),
                                    "samples": train_count + val,
                                    "train_rows": list(range(train_count)),
                                    "validation_rows": list(range(train_count, train_count + val)),
                                    "input_signature": sig,
                                    "native_input_signature": native_sig,
                                },
                                "heldout": {
                                    "path": str(old_data_root / "Q2/ACA_Author/heldout.h5"),
                                    "sha256": sha256_file(heldout_h5),
                                    "samples": test,
                                    "rows": list(range(test)),
                                    "input_signature": sig,
                                    "native_input_signature": native_sig,
                                },
                            },
                        },
                    },
                },
            }
            migrated_manifest = migrated_root / "manifest.json"
            migrated_manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")
            manifest_sha = sha256_file(migrated_manifest)
            old_manifest_ref = {"path": str(old_data_root / "manifest.json"), "sha256": manifest_sha}
            (prep_run / "report.json").write_text(json.dumps({
                "run_id": prep_id, "pack": "base_pack", "status": "PASS",
                "suite": "paper-study", "study": "nativeq-prepare", "profile": "formal",
                "checks": [{"name": "data_generation", "status": "PASS", "result": {"manifest": old_manifest_ref}}],
            }), encoding="utf-8")

            seen_manifests = []

            def fake_run_aca_q(*, manifest_path, manifest_sha256, protocol, output_dir, **kwargs):
                loaded = json.loads(Path(manifest_path).read_bytes())
                self.assertEqual(hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(), manifest_sha256)
                seen_manifests.append(loaded["protocols"][protocol]["models"]["ACA_Author"])
                output_dir.mkdir(parents=True)
                fit_dir = output_dir / "fit"
                fit_dir.mkdir()
                stage_path = fit_dir / "manifest.json"
                stage_path.write_text(json.dumps({
                    "status": "PASS", "history": [{"epoch": 1}],
                    "checkpoint": {"path": str(fit_dir / "best.pt"), "sha256": "e" * 64},
                    "best_epoch": 1, "epochs": 1,
                }), encoding="utf-8")
                summary_path = output_dir / "summary.json"
                summary_path.write_text(json.dumps({
                    "status": "PASS", "heldout_evaluated": False,
                    "stage": {"path": str(stage_path), "sha256": sha256_file(stage_path)},
                    "result": None,
                }), encoding="utf-8")
                return {
                    "status": "PASS",
                    "summary": {"path": str(summary_path), "sha256": sha256_file(summary_path)},
                    "predictions": None,
                }

            target_run = workspace / "runs" / _run("ACA_Author")
            (target_run / "reports").mkdir(parents=True)
            worker = NativeQTargetWorker(target_run)
            worker.config = {"remote": {"workspace": str(workspace)}}
            worker.device_index = 0
            worker.study_dir.mkdir()
            worker.plan = _plan("ACA_Author", profile="gate")
            worker.plan["data"]["prepared"] = {"run_id": prep_id, "manifest": old_manifest_ref}

            prereq = worker.prerequisites()
            self.assertEqual(prereq["data_root"], str(migrated_root))
            self.assertEqual(worker.fit["path"], str(target_h5))
            self.assertEqual(worker.heldout["path"], str(heldout_h5))
            self.assertFalse(prereq["heldout_opened"])

            module_name = "scripts.network_training.neural.transfer.aca_q_runner"
            with patch.dict(sys.modules, {module_name: SimpleNamespace(run_aca_q=fake_run_aca_q)}):
                fit_res = worker.fit_aca()
            self.assertEqual(fit_res["best_epoch"], 1)
            self.assertEqual(seen_manifests[-1]["target"]["path"], str(target_h5))
            self.assertEqual(seen_manifests[-1]["heldout"]["path"], str(heldout_h5))

            # Explicit migrated manifest path with matching SHA256 also works.
            direct_run = workspace / "runs" / _run("ACA_Author").replace("123abcde", "abcdef01")
            (direct_run / "reports").mkdir(parents=True)
            direct_worker = NativeQTargetWorker(direct_run)
            direct_worker.config = {"remote": {"workspace": str(workspace)}}
            direct_worker.plan = _plan("ACA_Author", profile="gate")
            direct_worker.plan["data"]["prepared"] = {
                "run_id": prep_id, "manifest": {"path": str(migrated_manifest), "sha256": manifest_sha},
            }
            self.assertEqual(direct_worker.prerequisites()["data_root"], str(migrated_root))

            # Reject tampered SHA256, non-versioned / escaped manifest path, and symlinked HDF5.
            bad_worker = NativeQTargetWorker(direct_run)
            bad_worker.config = {"remote": {"workspace": str(workspace)}}
            bad_worker.plan = copy.deepcopy(direct_worker.plan)
            bad_worker.plan["data"]["prepared"]["manifest"]["sha256"] = "f" * 64
            with self.assertRaisesRegex(ValueError, "preparation report"):
                bad_worker.prerequisites()

            migrated_manifest.write_text(json.dumps(manifest_payload | {"status": "FAIL"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing or ambiguous|SHA-256 mismatch"):
                worker.prerequisites()
            migrated_manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")

            escape_h5 = workspace / "outside_target.h5"
            escape_h5.write_bytes(target_h5.read_bytes())
            target_h5.unlink()
            target_h5.symlink_to(escape_h5)
            with self.assertRaisesRegex(ValueError, "regular file"):
                worker.prerequisites()

    def test_prerequisite_evidence_requires_passing_phase(self):
        report = {"checks": [{"name": "source_pretraining", "status": "PASS", "result": {"epochs": 20}}]}
        self.assertEqual(phase_evidence(report, "source_pretraining"), {"epochs": 20})
        with self.assertRaises(ValueError):
            phase_evidence(report, "heldout_prediction")


if __name__ == "__main__":
    unittest.main()
