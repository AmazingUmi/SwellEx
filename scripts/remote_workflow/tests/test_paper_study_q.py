"""Public native-Q plan and fit-only gate contracts, without training."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.data_processing.native_q_contract import (
    DATA_SCHEMA, Q_CONTRACTS, STUDY, SUPPORTED_SUBSAMPLE_STRIDES,
    compact_int_sha256, subsample_chronological_rows,
)
from scripts.remote_workflow.paper_study import (
    _LD2022_MODEL, required_delivery, sha256_file, study_fit_policy, study_selection, validate_plan,
)
from scripts.remote_workflow.paper_study_q_data import NativeQLdSourceWorker, NativeQPrepareWorker, phase_evidence
from scripts.remote_workflow.paper_study_q_plan import q_stage_settings
from scripts.remote_workflow.paper_study_q_target import NativeQTargetWorker
from scripts.remote_workflow.paper_study_worker import worker_class

PROJECT = Path(__file__).resolve().parents[3]
TOPIC10_GRID_FIXTURE = Path(__file__).resolve().parent / "fixtures/topic10_nativeq_grid_fixture.json"
HISTORICAL_FORMAL_PLANS_DIR = PROJECT / "output/data/topic02-full-methods-20261109/native-q-formal-plans"
HISTORICAL_NATIVEQ_MANIFEST = (
    PROJECT
    / "output/data/20261109T023115Z-base-full-SCM-ACA_Author+LD_Paper+MTCL_Paper-33ba4966"
    / "reports/native-q-data-manifest.json"
)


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
            train_ids_synth = [3603 + i for i in range(train_count)]
            train_centers_synth = [3602.5 + float(i) for i in range(train_count)]
            val_ids_synth = [5000 + i for i in range(val)]
            val_centers_synth = [5000.5 + float(i) for i in range(val)]
            manifest_payload = {
                "schema": DATA_SCHEMA, "pack": "base_pack", "study": STUDY, "profile": "formal", "status": "PASS",
                "protocols": {
                    "Q2": {
                        "full_counts": {"train": train_count, "validation": val, "heldout": test},
                        "emitted_counts": {"train": train_count, "validation": val, "heldout": test},
                        "partitions": {
                            "train": {
                                "legacy_source_segment_idx": train_ids_synth,
                                "window_center_s": train_centers_synth,
                            },
                            "validation": {
                                "legacy_source_segment_idx": val_ids_synth,
                                "window_center_s": val_centers_synth,
                            },
                            "heldout": {},
                        },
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

            def fake_run_aca_q(*, manifest_path, manifest_sha256, protocol, output_dir, train_subsample_stride=1, **kwargs):
                loaded = json.loads(Path(manifest_path).read_bytes())
                self.assertEqual(hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(), manifest_sha256)
                seen_manifests.append((loaded["protocols"][protocol]["models"]["ACA_Author"], train_subsample_stride))
                output_dir.mkdir(parents=True)
                fit_dir = output_dir / "fit"
                fit_dir.mkdir()
                stage_path = fit_dir / "manifest.json"
                stage_path.write_text(json.dumps({
                    "status": "PASS", "history": [{"epoch": 1}],
                    "checkpoint": {"path": str(fit_dir / "best.pt"), "sha256": "e" * 64},
                    "best_epoch": 1, "epochs": 1,
                }), encoding="utf-8")
                active_rows = subsample_chronological_rows(
                    list(range(train_count)), train_centers_synth, train_ids_synth, train_subsample_stride,
                )
                active_ids = [train_ids_synth[r] for r in active_rows]
                summary_path = output_dir / "summary.json"
                summary_path.write_text(json.dumps({
                    "status": "PASS", "heldout_evaluated": False,
                    "stage": {"path": str(stage_path), "sha256": sha256_file(stage_path)},
                    "result": None,
                    "train_subsample_stride": train_subsample_stride,
                    "full_train_count": train_count,
                    "active_train_count": len(active_rows),
                    "active_train_source_segment_idx_sha256": compact_int_sha256(active_ids),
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
            self.assertEqual(prereq["train_subsample_stride"], 1)
            self.assertEqual(prereq["active_train_count"], train_count)

            module_name = "scripts.network_training.neural.transfer.aca_q_runner"
            with patch.dict(sys.modules, {module_name: SimpleNamespace(run_aca_q=fake_run_aca_q)}):
                fit_res = worker.fit_aca()
            self.assertEqual(fit_res["best_epoch"], 1)
            self.assertEqual(seen_manifests[-1][0]["target"]["path"], str(target_h5))
            self.assertEqual(seen_manifests[-1][0]["heldout"]["path"], str(heldout_h5))
            self.assertEqual(seen_manifests[-1][1], 1)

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

    def test_subsample_chronological_rows_contract_and_rejections(self):
        rows = [10, 20, 30, 40, 50, 60, 70]
        centers = [7.5, 1.5, 3.5, 2.5, 6.5, 4.5, 5.5]
        ids = [107, 101, 103, 102, 106, 104, 105]
        # Chronological order: [20, 40, 30, 60, 70, 50, 10]
        self.assertEqual(subsample_chronological_rows(rows, centers, ids, 1), [20, 40, 30, 60, 70, 50, 10])
        self.assertEqual(subsample_chronological_rows(rows, centers, ids, 2), [20, 30, 70, 10])
        # Stride 4: indices 0, 4 -> [20, 70], then endpoint 6 -> [20, 70, 10]
        self.assertEqual(subsample_chronological_rows(rows, centers, ids, 4), [20, 70, 10])
        # Stride 8: index 0 -> [20], then endpoint 6 -> [20, 10]
        self.assertEqual(subsample_chronological_rows(rows, centers, ids, 8), [20, 10])

        for bad_stride in (True, False, 0, -1, 3, 5, 16, 2.0, "2"):
            with self.assertRaises(ValueError):
                subsample_chronological_rows(rows, centers, ids, bad_stride)
        with self.assertRaises(ValueError):
            subsample_chronological_rows([], [], [], 1)
        with self.assertRaises(ValueError):
            subsample_chronological_rows([1, 1], [1.5, 2.5], [10, 11], 1)
        with self.assertRaises(ValueError):
            subsample_chronological_rows([1, 2], [1.5, 2.5], [10, 10], 1)
        with self.assertRaises(ValueError):
            subsample_chronological_rows([1, 2], [1.5, float("nan")], [10, 11], 1)

    def test_validate_plan_optional_stride_policy_and_legacy_36_plans(self):
        for model in ("ACA_Author", "LD_Paper", "MTCL_Paper"):
            gate = _plan(model, "gate")
            gate["case"].update(protocol="Q4", train_subsample_stride=8)
            self.assertEqual(validate_plan(gate), gate)
            for stride in SUPPORTED_SUBSAMPLE_STRIDES:
                formal = _plan(model, "formal")
                formal["case"].update(protocol="Q1", seed=2027, train_subsample_stride=stride)
                self.assertEqual(validate_plan(formal), formal)
                self.assertEqual(study_fit_policy(gate), study_fit_policy(formal))
            for bad in (True, False, 0, 3, 16, 4.0, "8"):
                broken = _plan(model, "formal")
                broken["case"]["train_subsample_stride"] = bad
                with self.assertRaises(ValueError):
                    validate_plan(broken)
            extra = _plan(model, "formal")
            extra["case"]["unexpected_key"] = 1
            with self.assertRaises(ValueError):
                validate_plan(extra)

        if HISTORICAL_FORMAL_PLANS_DIR.is_dir():
            legacy_plans = sorted(HISTORICAL_FORMAL_PLANS_DIR.glob("*.json"))
            self.assertEqual(len(legacy_plans), 36)
            for path in legacy_plans:
                payload = json.loads(path.read_text(encoding="utf-8"))
                self.assertNotIn("train_subsample_stride", payload["case"])
                self.assertEqual(validate_plan(payload), payload)

    def test_16_cell_equivalence_periodic_blocked_vs_native_q_fixture(self):
        self.assertTrue(TOPIC10_GRID_FIXTURE.is_file(), f"Missing fixture: {TOPIC10_GRID_FIXTURE}")
        fixture = json.loads(TOPIC10_GRID_FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(
            fixture["native_q_manifest_sha256"],
            "c80e5186cd75468115a28475e1c43ad295cc471a164801b824a27ab3f479ed22",
        )
        expected_counts = {
            ("Q1", 1): 630, ("Q1", 2): 316, ("Q1", 4): 159, ("Q1", 8): 80,
            ("Q2", 1): 550, ("Q2", 2): 276, ("Q2", 4): 139, ("Q2", 8): 70,
            ("Q3", 1): 560, ("Q3", 2): 281, ("Q3", 4): 141, ("Q3", 8): 71,
            ("Q4", 1): 480, ("Q4", 2): 241, ("Q4", 4): 121, ("Q4", 8): 61,
        }
        has_torch = importlib.util.find_spec("torch") is not None
        if has_torch:
            import torch
            from scripts.network_training.common.h5_utils import periodic_blocked_split_indices
            from scripts.network_training.neural.data import DatasetBundle
            from scripts.network_training.neural.training import subsample_train_bundle

        real_manifest = None
        if HISTORICAL_NATIVEQ_MANIFEST.is_file():
            self.assertEqual(sha256_file(HISTORICAL_NATIVEQ_MANIFEST), fixture["native_q_manifest_sha256"])
            real_manifest = json.loads(HISTORICAL_NATIVEQ_MANIFEST.read_bytes())

        for protocol in ("Q1", "Q2", "Q3", "Q4"):
            entry = fixture["protocols"][protocol]
            pool_ids = entry["fit_pool_source_segment_idx"]
            pool_centers = entry["fit_pool_window_center_s"]
            pool_starts = entry["fit_pool_window_start_s"]
            pool_stops = entry["fit_pool_window_stop_s"]
            val_gap_s = entry["val_gap_s_aligned"]

            if has_torch:
                pb_train_idx, pb_val_idx = periodic_blocked_split_indices(
                    pool_centers,
                    val_fraction=0.20,
                    val_gap_s=val_gap_s,
                    window_start_s=pool_starts,
                    window_stop_s=pool_stops,
                )
                pb_train_ids = [pool_ids[i] for i in pb_train_idx]
                pb_val_ids = [pool_ids[i] for i in pb_val_idx]
                self.assertEqual(pb_train_ids, entry["native_q_train_source_segment_idx"])
                self.assertEqual(pb_val_ids, entry["native_q_val_source_segment_idx"])
                self.assertEqual([pool_centers[i] for i in pb_train_idx], entry["native_q_train_window_center_s"])
                self.assertEqual([pool_centers[i] for i in pb_val_idx], entry["native_q_val_window_center_s"])

                if protocol in ("Q1", "Q2"):
                    legacy_train_idx, legacy_val_idx = periodic_blocked_split_indices(
                        pool_centers,
                        val_fraction=0.20,
                        val_gap_s=1.0,
                        window_start_s=pool_starts,
                        window_stop_s=pool_stops,
                    )
                    self.assertEqual(legacy_val_idx, pb_val_idx)
                    purged_positions = sorted(set(legacy_train_idx) - set(pb_train_idx))
                    self.assertEqual(purged_positions, entry["purged_legacy_fit_positions"])
                    self.assertEqual([pool_ids[i] for i in purged_positions], entry["purged_source_segment_idx"])
            else:
                id_to_pos = {seg_id: pos for pos, seg_id in enumerate(pool_ids)}
                pb_train_idx = [id_to_pos[seg_id] for seg_id in entry["native_q_train_source_segment_idx"]]
                pb_val_idx = [id_to_pos[seg_id] for seg_id in entry["native_q_val_source_segment_idx"]]
                pb_train_ids = [pool_ids[i] for i in pb_train_idx]
                pb_val_ids = [pool_ids[i] for i in pb_val_idx]

            if real_manifest is not None:
                rm_proto = real_manifest["protocols"][protocol]
                self.assertEqual(pb_train_ids, rm_proto["partitions"]["train"]["legacy_source_segment_idx"])
                self.assertEqual(pb_val_ids, rm_proto["partitions"]["validation"]["legacy_source_segment_idx"])

            native_rows = list(range(len(entry["native_q_train_source_segment_idx"])))
            for stride in SUPPORTED_SUBSAMPLE_STRIDES:
                sub_native_rows = subsample_chronological_rows(
                    native_rows,
                    entry["native_q_train_window_center_s"],
                    entry["native_q_train_source_segment_idx"],
                    stride,
                )
                sub_native_ids = [entry["native_q_train_source_segment_idx"][r] for r in sub_native_rows]
                sub_native_centers = [entry["native_q_train_window_center_s"][r] for r in sub_native_rows]

                # Pure base_pack chronological subsampling formula from training.subsample_train_bundle
                ordered_pb = sorted(pb_train_idx, key=lambda i: (pool_centers[i], i))
                picked_pb = ordered_pb[::stride]
                if ordered_pb[-1] != picked_pb[-1]:
                    picked_pb.append(ordered_pb[-1])
                sub_pb_ids = [pool_ids[i] for i in picked_pb]
                self.assertEqual(sub_native_ids, sub_pb_ids)
                self.assertEqual(len(sub_native_ids), expected_counts[(protocol, stride)])

                exp_cell = fixture["expected_16_cells"][f"{protocol}_s{stride}"]
                self.assertEqual(len(sub_native_ids), exp_cell["count"])
                self.assertEqual(compact_int_sha256(sub_native_ids), exp_cell["ids_sha256"])
                self.assertEqual([sub_native_ids[0], sub_native_ids[-1]], exp_cell["ids_endpoints"])
                self.assertEqual([sub_native_centers[0], sub_native_centers[-1]], exp_cell["centers_endpoints"])

                if has_torch:
                    class _FakeDataset:
                        def __init__(self, centers_seq, n):
                            self.window_center_s = list(centers_seq)
                            self.labels = [1.0 + 0.001 * i for i in range(n)]

                        def __len__(self):
                            return len(self.labels)

                    ds = _FakeDataset(pool_centers, len(pool_centers))
                    bundle = DatasetBundle(
                        dataset=ds,
                        train_dataset=None,
                        val_dataset=None,
                        train_idx=list(pb_train_idx),
                        val_idx=list(pb_val_idx),
                        train_labels=torch.zeros((len(pb_train_idx), 1), dtype=torch.float32),
                        input_shape=(2, 231, 22),
                        split_mode="periodic_blocked",
                        source_paths=[],
                        input_signature={},
                    )
                    sub_bundle = subsample_train_bundle(bundle, stride)
                    self.assertEqual([pool_ids[i] for i in sub_bundle.train_idx], sub_native_ids)
                    self.assertEqual(sub_bundle.val_idx, pb_val_idx)

    def test_nativeq_target_worker_subsampling_isolation_all_models(self):
        fixture = json.loads(TOPIC10_GRID_FIXTURE.read_text(encoding="utf-8"))
        q4 = fixture["protocols"]["Q4"]
        tr_ids = q4["native_q_train_source_segment_idx"]
        tr_centers = q4["native_q_train_window_center_s"]
        va_ids = q4["native_q_val_source_segment_idx"]
        va_centers = q4["native_q_val_window_center_s"]
        train_count, val_count, test_count = len(tr_ids), len(va_ids), 800
        expected_s8_rows = subsample_chronological_rows(list(range(train_count)), tr_centers, tr_ids, 8)
        expected_s8_ids = [tr_ids[r] for r in expected_s8_rows]
        self.assertEqual(len(expected_s8_rows), 61)

        with TemporaryDirectory() as directory:
            workspace = Path(directory).resolve()
            prep_id = _run("ACA_Author+LD_Paper+MTCL_Paper")
            prep_run = workspace / "runs" / prep_id
            prep_run.mkdir(parents=True)
            migrated_root = workspace / "datasets/paper_studies/native_q/v1"

            sig = {"method": "SCM", "input_shape": [2, 231, 9], "frequency_hz": [1.0]}
            native_sig = {"representation": "packed_scm"}
            models_dict = {}
            for model in ("ACA_Author", "LD_Paper", "MTCL_Paper"):
                mdir = migrated_root / "Q4" / model
                mdir.mkdir(parents=True)
                t_h5 = mdir / "target.h5"
                h_h5 = mdir / "heldout.h5"
                t_h5.write_bytes(f"{model}-target".encode())
                h_h5.write_bytes(f"{model}-heldout".encode())
                models_dict[model] = {
                    "target": {
                        "path": str(t_h5),
                        "sha256": sha256_file(t_h5),
                        "samples": train_count + val_count,
                        "train_rows": list(range(train_count)),
                        "validation_rows": list(range(train_count, train_count + val_count)),
                        "input_signature": sig,
                        "native_input_signature": native_sig,
                    },
                    "heldout": {
                        "path": str(h_h5),
                        "sha256": sha256_file(h_h5),
                        "samples": test_count,
                        "rows": list(range(test_count)),
                        "input_signature": sig,
                        "native_input_signature": native_sig,
                    },
                }
            manifest_payload = {
                "schema": DATA_SCHEMA, "pack": "base_pack", "study": STUDY, "profile": "formal", "status": "PASS",
                "protocols": {
                    "Q4": {
                        "full_counts": {"train": train_count, "validation": val_count, "heldout": test_count},
                        "emitted_counts": {"train": train_count, "validation": val_count, "heldout": test_count},
                        "partitions": {
                            "train": {"legacy_source_segment_idx": tr_ids, "window_center_s": tr_centers},
                            "validation": {"legacy_source_segment_idx": va_ids, "window_center_s": va_centers},
                            "heldout": {},
                        },
                        "models": models_dict,
                    },
                },
            }
            manifest_path = migrated_root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")
            manifest_sha = sha256_file(manifest_path)
            manifest_ref = {"path": str(manifest_path), "sha256": manifest_sha}
            (prep_run / "report.json").write_text(json.dumps({
                "run_id": prep_id, "pack": "base_pack", "status": "PASS",
                "suite": "paper-study", "study": "nativeq-prepare", "profile": "formal",
                "checks": [{"name": "data_generation", "status": "PASS", "result": {"manifest": manifest_ref}}],
            }), encoding="utf-8")

            # 1. ACA_Author passes train_subsample_stride=8 and rejects tampered active_train_count
            aca_run = workspace / "runs" / _run("ACA_Author")
            (aca_run / "reports").mkdir(parents=True)
            aca_worker = NativeQTargetWorker(aca_run)
            aca_worker.config = {"remote": {"workspace": str(workspace)}}
            aca_worker.device_index = 0
            aca_worker.study_dir.mkdir()
            aca_worker.plan = _plan("ACA_Author", profile="gate")
            aca_worker.plan["case"].update(protocol="Q4", train_subsample_stride=8)
            aca_worker.plan["data"]["prepared"] = {"run_id": prep_id, "manifest": manifest_ref}
            aca_prereq = aca_worker.prerequisites()
            self.assertEqual(aca_prereq["active_train_count"], 61)
            self.assertEqual(aca_worker.active_train_rows, expected_s8_rows)

            captured_aca = {}

            def fake_aca(*, output_dir, train_subsample_stride=1, **kwargs):
                captured_aca["stride"] = train_subsample_stride
                output_dir.mkdir(parents=True)
                (output_dir / "fit").mkdir()
                st = output_dir / "fit/manifest.json"
                st.write_text(json.dumps({
                    "status": "PASS", "history": [{"epoch": 1}],
                    "checkpoint": {"path": str(output_dir / "fit/best.pt"), "sha256": "e" * 64},
                    "best_epoch": 1, "epochs": 1,
                }), encoding="utf-8")
                sm = output_dir / "summary.json"
                sm.write_text(json.dumps({
                    "status": "PASS", "heldout_evaluated": False,
                    "stage": {"path": str(st), "sha256": sha256_file(st)},
                    "result": None,
                    "train_subsample_stride": train_subsample_stride,
                    "full_train_count": 480,
                    "active_train_count": 61,
                    "active_train_source_segment_idx_sha256": compact_int_sha256(expected_s8_ids),
                }), encoding="utf-8")
                return {"status": "PASS", "summary": {"path": str(sm), "sha256": sha256_file(sm)}, "predictions": None}

            with patch.dict(sys.modules, {"scripts.network_training.neural.transfer.aca_q_runner": SimpleNamespace(run_aca_q=fake_aca)}):
                aca_worker.run_study()
            self.assertEqual(captured_aca["stride"], 8)
            artifacts = json.loads((aca_run / "reports/study-artifacts.json").read_text(encoding="utf-8"))
            self.assertEqual(artifacts["train_subsample_stride"], 8)
            self.assertEqual(artifacts["full_train_count"], 480)
            self.assertEqual(artifacts["active_train_count"], 61)
            self.assertEqual(artifacts["active_train_source_segment_idx"], expected_s8_ids)
            self.assertEqual(artifacts["active_train_source_segment_idx_sha256"], compact_int_sha256(expected_s8_ids))
            self.assertEqual(artifacts["active_train_window_center_s_endpoints"], [3602.5, 4301.5])

            # 2. LD_Paper and MTCL_Paper pass active_train_rows (61) and full validation_rows (140) to StageData
            for model in ("LD_Paper", "MTCL_Paper"):
                m_run = workspace / "runs" / _run(model).replace("123abcde", "99887766")
                (m_run / "reports").mkdir(parents=True)
                (m_run / "manifest.json").write_text("{}", encoding="utf-8")
                m_worker = NativeQTargetWorker(m_run)
                m_worker.config = {"remote": {"workspace": str(workspace)}}
                m_worker.device_index = 0
                m_worker.study_dir.mkdir()
                m_worker.plan = _plan(model, profile="gate")
                m_worker.plan["case"].update(protocol="Q4", train_subsample_stride=8)
                m_worker.plan["data"]["prepared"] = {"run_id": prep_id, "manifest": manifest_ref}
                m_worker.class_grid = tuple(0.5 + i * 0.05 for i in range(165))
                captured_stage = {}

                def fake_transfer(worker_obj, stage_name, config_obj, data_obj, warm_obj):
                    captured_stage["train_rows"] = data_obj.train.standard_rows
                    captured_stage["val_rows"] = data_obj.validation.standard_rows
                    return {"best_epoch": 1, "epochs": 1, "checkpoint": {"path": "x", "sha256": "a" * 64}, "manifest": {"path": "y", "sha256": "b" * 64}}

                fake_artifact = SimpleNamespace(verify=lambda: None)
                fake_transfer_mod = SimpleNamespace(
                    Artifact=lambda p, s: SimpleNamespace(path=p, sha256=s, verify=lambda: None),
                    DataSource=lambda art, sig_, nsig_: SimpleNamespace(artifact=art, input_signature=sig_, native_input_signature=nsig_),
                    OptimizerSpec=lambda **kw: kw,
                    Partition=lambda std, pert: SimpleNamespace(standard_rows=std, perturbed_rows=pert),
                    ScheduleSpec=lambda **kw: kw,
                    StageConfig=lambda **kw: kw,
                    StageData=lambda std, pert, tr, va: SimpleNamespace(standard=std, perturbed=pert, train=tr, validation=va),
                )
                fake_configs_mod = SimpleNamespace(
                    LabelDistributionConfig=lambda **kw: kw,
                    MtclPaperConfig=lambda **kw: kw,
                )
                with (
                    patch("scripts.remote_workflow.paper_study_q_target._artifact", return_value=fake_artifact),
                    patch("scripts.remote_workflow.paper_study_q_target._verified_rows", return_value={}),
                    patch.object(NativeQTargetWorker, "load_source", return_value=SimpleNamespace()),
                    patch("scripts.remote_workflow.paper_study_q_target.run_transfer_stage", side_effect=fake_transfer),
                    patch.dict(sys.modules, {
                        "scripts.network_training.neural.transfer": fake_transfer_mod,
                        "scripts.network_training.neural.paper_models.configs": fake_configs_mod,
                    }),
                ):
                    m_worker.run_study()
                self.assertEqual(captured_stage["train_rows"], tuple(expected_s8_rows))
                self.assertEqual(captured_stage["val_rows"], tuple(range(train_count, train_count + val_count)))

            # 3. Validation time-support overlap is rejected in prerequisites()
            bad_payload = copy.deepcopy(manifest_payload)
            bad_payload["protocols"]["Q4"]["partitions"]["validation"]["window_center_s"][0] = tr_centers[0] + 1.0
            manifest_path.write_text(json.dumps(bad_payload), encoding="utf-8")
            bad_sha = sha256_file(manifest_path)
            bad_ref = {"path": str(manifest_path), "sha256": bad_sha}
            (prep_run / "report.json").write_text(json.dumps({
                "run_id": prep_id, "pack": "base_pack", "status": "PASS",
                "suite": "paper-study", "study": "nativeq-prepare", "profile": "formal",
                "checks": [{"name": "data_generation", "status": "PASS", "result": {"manifest": bad_ref}}],
            }), encoding="utf-8")
            overlap_worker = NativeQTargetWorker(aca_run)
            overlap_worker.config = {"remote": {"workspace": str(workspace)}}
            overlap_worker.plan = _plan("ACA_Author", profile="gate")
            overlap_worker.plan["case"].update(protocol="Q4", train_subsample_stride=8)
            overlap_worker.plan["data"]["prepared"] = {"run_id": prep_id, "manifest": bad_ref}
            with self.assertRaisesRegex(ValueError, "overlaps validation time support"):
                overlap_worker.prerequisites()

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "requires torch")
    def test_aca_q_runner_subsampling_stride_and_summary_identity(self):
        from scripts.network_training.neural.transfer import aca_q_runner
        from scripts.data_processing.aca2025_contract import CARRIER_HZ
        import struct

        fixture = json.loads(TOPIC10_GRID_FIXTURE.read_text(encoding="utf-8"))
        q4 = fixture["protocols"]["Q4"]
        tr_ids = q4["native_q_train_source_segment_idx"]
        tr_centers = q4["native_q_train_window_center_s"]
        va_ids = q4["native_q_val_source_segment_idx"]
        va_centers = q4["native_q_val_window_center_s"]
        ho_centers = [2725.5 + float(i) for i in range(800)]
        tr_labels = [1.0 + 0.001 * i for i in range(len(tr_ids))]
        va_labels = [1.5 + 0.001 * i for i in range(len(va_ids))]
        tr_lsha = hashlib.sha256(struct.pack(f"<{len(tr_labels)}f", *tr_labels)).hexdigest()
        va_lsha = hashlib.sha256(struct.pack(f"<{len(va_labels)}f", *va_labels)).hexdigest()

        expected_rows = subsample_chronological_rows(list(range(len(tr_ids))), tr_centers, tr_ids, 8)
        expected_phys_ids = [tr_ids[r] for r in expected_rows]
        expected_raw_ids = [seg_id - 1 for seg_id in expected_phys_ids]
        expected_ids_sha = compact_int_sha256(expected_phys_ids)

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            fit_h5 = root / "target.h5"
            ho_h5 = root / "heldout.h5"
            fit_h5.write_bytes(b"fit")
            ho_h5.write_bytes(b"heldout")
            manifest = {
                "schema": DATA_SCHEMA, "pack": "base_pack", "study": STUDY, "profile": "formal", "status": "PASS",
                "protocols": {
                    p: {
                        "full_counts": {"train": len(tr_ids), "validation": len(va_ids), "heldout": 800},
                        "emitted_counts": {"train": len(tr_ids), "validation": len(va_ids), "heldout": 800},
                        "partitions": {
                            "train": {"legacy_source_segment_idx": tr_ids, "window_center_s": tr_centers, "label_float32_sha256": tr_lsha},
                            "validation": {"legacy_source_segment_idx": va_ids, "window_center_s": va_centers, "label_float32_sha256": va_lsha},
                            "heldout": {"window_center_s": ho_centers},
                        },
                        "models": {
                            "ACA_Author": {
                                "target": {
                                    "path": str(fit_h5), "sha256": sha256_file(fit_h5),
                                    "samples": len(tr_ids) + len(va_ids),
                                    "train_rows": list(range(len(tr_ids))),
                                    "validation_rows": list(range(len(tr_ids), len(tr_ids) + len(va_ids))),
                                },
                                "heldout": {"path": str(ho_h5), "sha256": sha256_file(ho_h5), "samples": 800, "rows": list(range(800))},
                            }
                        },
                    }
                    for p in Q_CONTRACTS
                },
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            manifest_sha = sha256_file(manifest_path)

            class _FakeFitting:
                def __init__(self):
                    self.source_segment_idx = tr_ids + va_ids
                    self.window_center_s = tr_centers + va_centers
                    self.window_start_s = [c - 0.5 for c in self.window_center_s]
                    self.window_stop_s = [c + 0.5 for c in self.window_center_s]
                    self.labels = tr_labels + va_labels
                    self.input_signature = {"method": "SCM", "frequency_hz": list(CARRIER_HZ)}
                    self.native_input_signature = {"representation": "aca21"}

                def __len__(self):
                    return len(self.labels)

                def close(self):
                    pass

            captured = {}

            def fake_fit(*, train_rows, val_rows, identity, output, **kwargs):
                captured["train_rows"] = list(train_rows)
                captured["val_rows"] = list(val_rows)
                captured["identity"] = dict(identity)
                output.mkdir(parents=True)
                mp = output / "manifest.json"
                mp.write_text(json.dumps({"status": "PASS", "history": [{"epoch": 1}]}), encoding="utf-8")
                return {"status": "PASS"}, {"path": str(mp), "sha256": sha256_file(mp)}

            fake_artifact = SimpleNamespace(sha256=sha256_file(fit_h5), verify=lambda: fit_h5)
            with (
                patch.object(aca_q_runner.torch.cuda, "is_available", return_value=True),
                patch.object(aca_q_runner.torch.cuda, "device_count", return_value=1),
                patch.object(aca_q_runner, "_open_data", return_value=(_FakeFitting(), fake_artifact)),
                patch.object(aca_q_runner, "_fit", side_effect=fake_fit),
            ):
                # Reject unsupported stride
                with self.assertRaises(ValueError):
                    aca_q_runner.run_aca_q(
                        manifest_path=manifest_path, manifest_sha256=manifest_sha, protocol="Q4",
                        output_dir=root / "bad_out", device_index=0, seed=2026, epochs=1,
                        run_id="test-aca-bad", evaluate_heldout=False, train_subsample_stride=3,
                    )
                res = aca_q_runner.run_aca_q(
                    manifest_path=manifest_path, manifest_sha256=manifest_sha, protocol="Q4",
                    output_dir=root / "out_s8", device_index=0, seed=2026, epochs=1,
                    run_id="test-aca-s8", evaluate_heldout=False, train_subsample_stride=8,
                )
            self.assertEqual(res["status"], "PASS")
            self.assertEqual(captured["train_rows"], expected_raw_ids)
            self.assertEqual(len(captured["train_rows"]), 61)
            self.assertEqual(captured["identity"]["train_subsample_stride"], 8)
            self.assertEqual(captured["identity"]["full_train_count"], 480)
            self.assertEqual(captured["identity"]["active_train_count"], 61)
            self.assertEqual(captured["identity"]["active_train_source_segment_idx_sha256"], expected_ids_sha)
            summary = json.loads((root / "out_s8/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["train_subsample_stride"], 8)
            self.assertEqual(summary["full_train_count"], 480)
            self.assertEqual(summary["active_train_count"], 61)
            self.assertEqual(summary["active_train_source_segment_idx_sha256"], expected_ids_sha)
            self.assertEqual(summary["identity"]["active_train_source_segment_idx_sha256"], expected_ids_sha)


if __name__ == "__main__":
    unittest.main()
