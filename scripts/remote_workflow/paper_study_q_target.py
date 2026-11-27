"""Run one native Q target case using its pinned data and source lineage."""
from __future__ import annotations

from bisect import bisect_left
import copy
import hashlib
import math
from pathlib import Path
import re
import shutil

from scripts.data_processing.native_q_contract import (
    DATA_SCHEMA, MODEL_SECONDS, Q_CONTRACTS, STUDY, SUPPORTED_SUBSAMPLE_STRIDES,
    compact_int_sha256, subsample_chronological_rows,
)
from scripts.remote_workflow.paper_study import (
    _LD2022_MODEL, _MTCL2026_MODEL, artifact_record, sha256_file,
)
from scripts.remote_workflow.paper_study_q_data import phase_evidence, prior_run, verified_json
from scripts.remote_workflow.paper_study_q_plan import q_stage_settings
from scripts.remote_workflow.paper_study_runtime import PREFIX_PHASES, SUFFIX_PHASE, PaperStudyWorker, artifact_identity
from scripts.remote_workflow.paper_study_transfer import run_transfer_stage
from scripts.remote_workflow.worker import PACK, prediction_metrics, write_json


def _verified_rows(path: Path, roles: dict, proofs: dict) -> dict:
    import h5py

    verified = {}
    with h5py.File(path, "r") as h5:
        ids = h5["split/source_segment_idx"][:].reshape(-1)
        centers = h5["time/window_center_s"][:].reshape(-1)
        labels = h5["y_range_km"][:].reshape(-1)
        all_rows = [index for rows in roles.values() for index in rows]
        if sorted(all_rows) != list(range(len(ids))):
            raise ValueError("Native-Q data rows must cover exactly their separate role file")
        for role, rows in roles.items():
            proof = proofs[role]
            actual_labels = labels[rows].astype("<f4")
            if (ids[rows].tolist() != proof["legacy_source_segment_idx"]
                    or centers[rows].tolist() != proof["window_center_s"]
                    or hashlib.sha256(actual_labels.tobytes()).hexdigest() != proof["label_float32_sha256"]):
                raise ValueError(f"Native-Q {role} centers, indices or labels differ from the historical proof")
            verified[role] = list(zip(ids[rows].tolist(), centers[rows].tolist(), actual_labels.tolist(), strict=True))
    return verified


def _artifact(record):
    from scripts.network_training.neural.transfer import Artifact

    return Artifact(Path(record["path"]), record["sha256"])


def _source(record):
    from scripts.network_training.neural.transfer import DataSource

    return DataSource(_artifact(record), record["input_signature"], record["native_input_signature"])


def _resolve_prepared_manifest(
    data_record: dict,
    expected_manifest: dict,
    run_data_root: Path,
    migrated_base: Path,
) -> tuple[Path, dict]:
    """Resolve the verified prepared manifest under study/data or migrated paper_studies."""
    if data_record["sha256"] != expected_manifest["sha256"]:
        raise ValueError("Native-Q prepared pin differs from the public preparation report")
    run_manifest = run_data_root / "manifest.json"
    if data_record == expected_manifest:
        if run_manifest.is_file():
            return run_data_root, data_record
        if not migrated_base.is_dir() or migrated_base.resolve() != migrated_base:
            raise ValueError("Native-Q prepared manifest is absent from study/data and migrated paper_studies")
        matches = [
            candidate
            for child in sorted(migrated_base.iterdir())
            if re.fullmatch(r"v[0-9]+", child.name)
            and child.is_dir()
            and child.resolve() == child
            for candidate in (child / "manifest.json",)
            if candidate.is_file()
            and candidate.resolve() == candidate
            and sha256_file(candidate) == data_record["sha256"]
        ]
        if len(matches) != 1:
            raise ValueError("Native-Q migrated prepared manifest is missing or ambiguous")
        resolved_manifest = matches[0]
        return resolved_manifest.parent, {"path": str(resolved_manifest), "sha256": data_record["sha256"]}

    declared = Path(data_record["path"])
    if expected_manifest["path"] not in {str(run_manifest), data_record["path"]}:
        raise ValueError("Native-Q prepared pin differs from the public preparation report")
    if (
        not migrated_base.is_dir()
        or migrated_base.resolve() != migrated_base
        or declared.parent.parent != migrated_base
        or not re.fullmatch(r"v[0-9]+", declared.parent.name)
        or declared.name != "manifest.json"
        or declared.parent.resolve() != declared.parent
    ):
        raise ValueError("Native-Q prepared pin differs from the public preparation report")
    return declared.parent, data_record


class NativeQTargetWorker(PaperStudyWorker):
    study = "nativeq-target"

    def phases_for(self, profile):
        return (*PREFIX_PHASES, "prerequisites", "target_fit",
                *(("heldout_delivery",) if profile == "formal" else ()), SUFFIX_PHASE)

    def prerequisites(self):
        self.case = self.plan["case"]
        self.formal = self.plan["profile"] == "formal"
        prepared = self.plan["data"]["prepared"]
        run = self.run.parent / prepared["run_id"]
        data_report = prior_run(run, study="nativeq-prepare")
        data_record = prepared["manifest"]
        expected_manifest = phase_evidence(data_report, "data_generation")["manifest"]
        run_data_root = run / "study/data"
        workspace = Path(self.config["remote"]["workspace"])
        migrated_base = workspace / "datasets/paper_studies/native_q"
        data_root, manifest_record = _resolve_prepared_manifest(
            data_record, expected_manifest, run_data_root, migrated_base,
        )
        manifest_path = data_root / "manifest.json"
        info = verified_json(manifest_record, manifest_path)
        expected = {"schema": DATA_SCHEMA, "study": STUDY, "pack": PACK, "profile": "formal", "status": "PASS"}
        if any(info.get(key) != value for key, value in expected.items()):
            raise ValueError("Native-Q targets require the shared formal data preparation")
        protocol, model = self.case["protocol"], self.case["model"]
        selected = info["protocols"][protocol]
        _, train, val, test, purged, _ = Q_CONTRACTS[protocol]
        counts = {"train": train - purged, "validation": val, "heldout": test}
        if selected["full_counts"] != counts or selected["emitted_counts"] != counts:
            raise ValueError("Native-Q data must retain the complete historical protocol counts")
        records = selected["models"][model]
        allowed_roots = {data_root} | ({run_data_root} if data_root != run_data_root else set())
        resolved_records = {}
        needs_aca_manifest_remap = manifest_record["path"] != data_record["path"]
        for role, record in records.items():
            path = artifact_record({key: record[key] for key in ("path", "sha256")}, role, absolute=True)
            if Path(path) not in {root / protocol / model / f"{role}.h5" for root in allowed_roots}:
                raise ValueError("Native-Q feature artifact escaped the model and protocol namespace")
            actual_path = data_root / protocol / model / f"{role}.h5"
            if actual_path.resolve() != actual_path or not actual_path.is_file():
                raise ValueError(f"Native-Q {role} HDF5 must be a regular file in the prepared study")
            if str(actual_path) != str(path):
                needs_aca_manifest_remap = True
            resolved_records[role] = {**record, "path": str(actual_path)}
        self.fit, self.heldout = resolved_records["target"], resolved_records["heldout"]
        self.proofs = selected["partitions"]
        self._manifest_path = manifest_path
        self._manifest_sha256 = manifest_record["sha256"]
        self._manifest_info = info
        self._needs_aca_manifest_remap = needs_aca_manifest_remap
        if (self.fit["sha256"] == self.heldout["sha256"] or self.fit["samples"] != train - purged + val
                or len(self.fit["train_rows"]) != train - purged or len(self.fit["validation_rows"]) != val
                or self.heldout["samples"] != test or self.heldout["rows"] != list(range(test))
                or any(self.fit[key] != self.heldout[key] for key in ("input_signature", "native_input_signature"))):
            raise ValueError("Native-Q requires separate complete fit and heldout artifacts with matching signatures")
        fit_path = Path(self.fit["path"])
        if fit_path.resolve() != fit_path:
            raise ValueError("Native-Q fit HDF5 must be a regular file in the prepared study")
        if model != "ACA_Author":
            _artifact(self.fit).verify()
            _verified_rows(fit_path, {"train": self.fit["train_rows"], "validation": self.fit["validation_rows"]},
                           self.proofs)
            self.warm = self.load_source()
        stride = self.case.get("train_subsample_stride", 1)
        if type(stride) is not int or stride not in SUPPORTED_SUBSAMPLE_STRIDES:
            raise ValueError(f"Invalid native-Q train_subsample_stride: {stride!r}")
        full_train_rows = list(self.fit["train_rows"])
        train_proof = self.proofs.get("train") if isinstance(self.proofs, dict) else None
        val_proof = self.proofs.get("validation") if isinstance(self.proofs, dict) else None
        if (not isinstance(train_proof, dict) or not isinstance(val_proof, dict)
                or "legacy_source_segment_idx" not in train_proof or "window_center_s" not in train_proof
                or "window_center_s" not in val_proof):
            raise ValueError("Native-Q manifest proofs must define train/validation indices and window centers")
        train_ids = train_proof["legacy_source_segment_idx"]
        train_centers = train_proof["window_center_s"]
        val_centers = val_proof["window_center_s"]
        if len(train_ids) != len(full_train_rows) or len(train_centers) != len(full_train_rows) or len(val_centers) != val:
            raise ValueError("Native-Q manifest proofs disagree with full train/validation counts")
        active_train_rows = subsample_chronological_rows(full_train_rows, train_centers, train_ids, stride)
        pos_by_row = {row: idx for idx, row in enumerate(full_train_rows)}
        active_ids = [int(train_ids[pos_by_row[row]]) for row in active_train_rows]
        active_centers = [float(train_centers[pos_by_row[row]]) for row in active_train_rows]
        full_order = sorted(range(len(full_train_rows)), key=lambda i: (float(train_centers[i]), int(train_ids[i])))
        if (not active_train_rows
                or len(set(active_train_rows)) != len(active_train_rows)
                or not set(active_train_rows).issubset(set(full_train_rows))
                or any((active_centers[i], active_ids[i]) >= (active_centers[i + 1], active_ids[i + 1])
                       for i in range(len(active_ids) - 1))
                or active_ids[0] != int(train_ids[full_order[0]])
                or active_ids[-1] != int(train_ids[full_order[-1]])
                or active_centers[0] != float(train_centers[full_order[0]])
                or active_centers[-1] != float(train_centers[full_order[-1]])):
            raise ValueError("Native-Q active train rows failed non-empty, monotonic, or endpoint contract")
        safety_s = max(Q_CONTRACTS[protocol][5], *MODEL_SECONDS.values())
        val_centers_sorted = sorted(float(c) for c in val_centers)
        for tc in active_centers:
            pos = bisect_left(val_centers_sorted, tc)
            if pos < len(val_centers_sorted) and abs(val_centers_sorted[pos] - tc) < safety_s - 1e-9:
                raise ValueError("Native-Q active train window overlaps validation time support")
            if pos > 0 and abs(tc - val_centers_sorted[pos - 1]) < safety_s - 1e-9:
                raise ValueError("Native-Q active train window overlaps validation time support")
        self.train_subsample_stride = stride
        self.active_train_rows = active_train_rows
        self.subsampling_metadata = {
            "train_subsample_stride": stride,
            "full_train_count": len(full_train_rows),
            "active_train_count": len(active_train_rows),
            "active_train_source_segment_idx": active_ids,
            "active_train_source_segment_idx_sha256": compact_int_sha256(active_ids),
            "active_train_window_center_s_endpoints": [active_centers[0], active_centers[-1]],
        }
        shutil.copyfile(manifest_path, self.run / "reports/native-q-data-manifest.json")
        return {"prepared": prepared, "data_root": str(data_root), "warm_start": self.plan["data"]["warm_start"],
                "counts": counts, "heldout_opened": False, **self.subsampling_metadata}

    def load_source(self):
        from scripts.network_training.neural.transfer import WarmStart

        record = self.plan["data"]["warm_start"]
        run = self.run.parent / record["run_id"]
        is_ld = self.case["model"] == "LD_Paper"
        study = "nativeq-ld-source" if is_ld else "mtcl2026"
        report = prior_run(run, study=study)
        phase = phase_evidence(report, "source_pretraining")
        if any(phase[key] != record[key] for key in ("checkpoint", "manifest")):
            raise ValueError("Native-Q source pin differs from the public source stage")
        directory = run / "study/source"
        info = verified_json(record["manifest"], directory / "manifest.json")
        if (record["checkpoint"]["path"] != str(directory / "best.pt")
                or (directory / "best.pt").resolve() != directory / "best.pt"):
            raise ValueError("Native-Q source checkpoint escaped its public source stage")
        metadata = info["metadata"]
        epochs = 20 if is_ld else 200
        fit = q_stage_settings(self.case["model"], seed=2026, epochs=epochs)
        if not is_ld:
            fit["scheduler"] = {"name": "StepLR", "step_size": 100, "gamma": 0.1}
        fit["scheduler"] = fit.get("scheduler")
        expected = {"status": "PASS", "epochs": epochs, "seed": 2026,
                    "checkpoint_sha256": record["checkpoint"]["sha256"], **fit}
        if (any(info.get(key) != value for key, value in expected.items()) or len(info["history"]) != epochs
                or metadata.get("run_id") != run.name + "-source"
                or metadata.get("stage") != "simulation_pretrain" or metadata.get("domain") != "simulation"
                or metadata.get("family") != ("LD" if is_ld else "MTCL")
                or metadata.get("input_signature") != self.fit["input_signature"]
                or metadata.get("native_input_signature") != self.fit["native_input_signature"]):
            raise ValueError("Native-Q source is not the complete compatible pure simulation stage")
        if is_ld:
            grid = metadata["physical_class_grid_km"]
            if len(grid) != 165 or grid[0] != 0.5 or grid[-1] != 10.0:
                raise ValueError("Native-Q LD source must use all 165 classes on the [.5,10] km grid")
            self.class_grid = tuple(grid)
        elif (metadata["perturbed_h5"]["sha256"] == metadata["standard_h5"]["sha256"]
              or not metadata["perturbation_manifest"]):
            raise ValueError("Native-Q MTCL source must contain independent standard and perturbed banks")
        return WarmStart(
            checkpoint=_artifact(record["checkpoint"]), run_manifest=_artifact(record["manifest"]),
            source_run_id=metadata["run_id"], source_h5_sha256=metadata["standard_h5"]["sha256"],
            source_perturbed_h5_sha256=None if is_ld else metadata["perturbed_h5"]["sha256"],
            source_perturbation_sha256=None if is_ld else metadata["perturbation_manifest"]["sha256"],
            source_input_signature=metadata["input_signature"], source_native_input_signature=metadata["native_input_signature"],
            approved_changed_axes=(),
        )

    def fit_target(self):
        if self.case["model"] == "ACA_Author":
            return self.fit_aca()

        from scripts.network_training.neural.paper_models.configs import LabelDistributionConfig, MtclPaperConfig
        from scripts.network_training.neural.transfer import OptimizerSpec, Partition, ScheduleSpec, StageConfig, StageData

        is_ld = self.case["model"] == "LD_Paper"
        settings = q_stage_settings(self.case["model"], seed=self.case["seed"], epochs=self.case["epochs"])
        optimizer = OptimizerSpec(**settings.pop("optimizer"))
        scheduler = ScheduleSpec(**settings.pop("scheduler")) if not is_ld else None
        config = StageConfig(
            run_id=self.run.name + "-target", stage="finetune", purpose=self.plan["purpose"],
            code_manifest=_artifact(artifact_identity(self.run / "manifest.json")), device_index=self.device_index,
            model=LabelDistributionConfig(**_LD2022_MODEL) if is_ld else MtclPaperConfig(**_MTCL2026_MODEL),
            class_grid_km=self.class_grid if is_ld else None, target_head=None if is_ld else "S",
            perturbation_manifest=None, optimizer=optimizer, scheduler=scheduler, **settings,
        )
        active_rows = getattr(self, "active_train_rows", self.fit["train_rows"])
        data = StageData(_source(self.fit), None, Partition(tuple(active_rows), None),
                         Partition(tuple(self.fit["validation_rows"]), None))
        return run_transfer_stage(self, "target", config, data, self.warm)

    def fit_aca(self):
        from scripts.network_training.neural.transfer.aca_q_runner import run_aca_q

        if hasattr(self, "_manifest_info") and getattr(self, "_needs_aca_manifest_remap", False):
            staged_info = copy.deepcopy(self._manifest_info)
            models = staged_info["protocols"][self.case["protocol"]]["models"]
            models["ACA_Author"]["target"]["path"] = self.fit["path"]
            models["ACA_Author"]["heldout"]["path"] = self.heldout["path"]
            manifest_path = self.study_dir / "resolved-data-manifest.json"
            write_json(manifest_path, staged_info)
            manifest_sha256 = sha256_file(manifest_path)
        elif hasattr(self, "_manifest_path"):
            manifest_path = self._manifest_path
            manifest_sha256 = self._manifest_sha256
        else:
            prepared = self.plan["data"]["prepared"]["manifest"]
            manifest_path = Path(prepared["path"])
            manifest_sha256 = prepared["sha256"]
        output = self.study_dir / "target"
        stride = getattr(self, "train_subsample_stride", self.case.get("train_subsample_stride", 1))
        result = run_aca_q(
            manifest_path=manifest_path, manifest_sha256=manifest_sha256,
            protocol=self.case["protocol"], output_dir=output, device_index=self.device_index,
            seed=self.case["seed"], epochs=self.case["epochs"], run_id=self.run.name + "-target",
            evaluate_heldout=self.formal, train_subsample_stride=stride,
        )
        summary = verified_json(result["summary"], output / "summary.json")
        stage = verified_json(summary["stage"], output / "fit/manifest.json")
        if (result.get("status") != "PASS" or summary.get("status") != "PASS"
                or stage.get("status") != "PASS" or summary["heldout_evaluated"] is not self.formal
                or len(stage["history"]) != self.case["epochs"]
                or ((result["predictions"] is not None) != self.formal)):
            raise ValueError("Native-Q ACA did not complete its fixed fitting and holdout policy")
        sub = getattr(self, "subsampling_metadata", None)
        if sub is not None:
            for key in ("train_subsample_stride", "full_train_count", "active_train_count",
                        "active_train_source_segment_idx_sha256"):
                if summary.get(key) != sub[key]:
                    raise ValueError(f"Native-Q ACA summary {key} disagrees with worker subsampling proof")
        shutil.copyfile(output / "fit/manifest.json", self.run / "reports/target-stage.json")
        shutil.copyfile(output / "summary.json", self.run / "reports/aca-summary.json")
        self.aca_result = summary["result"]
        return {"manifest": summary["stage"], "checkpoint": stage["checkpoint"],
                "best_epoch": stage["best_epoch"], "epochs": stage["epochs"], "summary": result["summary"]}

    def heldout_delivery(self, fit):
        heldout_path = Path(self.heldout["path"])
        if heldout_path.resolve() != heldout_path:
            raise ValueError("Native-Q heldout HDF5 must be a regular file in the prepared study")
        model = self.case["model"]
        if model == "ACA_Author":
            prediction = self.aca_result["prediction"]
            path = self.study_dir / "target/heldout.csv"
            metrics = self.aca_result["metrics"]
            if prediction != artifact_identity(path):
                raise ValueError("Native-Q ACA heldout prediction identity mismatch")
            write_json(self.run / "reports/heldout-stage.json", self.aca_result)
        else:
            from scripts.network_training.neural.transfer import evaluate_ld_heldout
            from scripts.network_training.neural.transfer.mtcl_heldout import evaluate_mtcl_heldout

            evaluate = evaluate_ld_heldout if model == "LD_Paper" else evaluate_mtcl_heldout
            result = evaluate(
                source=self.warm, target_checkpoint=_artifact(fit["checkpoint"]),
                target_manifest=_artifact(fit["manifest"]), heldout=_source(self.heldout),
                output_dir=self.study_dir / "heldout", device_index=self.device_index,
            )
            path = result.predictions
            prediction = artifact_identity(path)
            info = verified_json(artifact_identity(result.manifest), self.study_dir / "heldout/manifest.json")
            if info["status"] != "PASS" or prediction["sha256"] != info["predictions_sha256"]:
                raise ValueError("Native-Q heldout prediction identity mismatch")
            metrics = info["metrics"]
            shutil.copyfile(result.manifest, self.run / "reports/heldout-stage.json")
        heldout_path = _artifact(self.heldout).verify()
        expected = _verified_rows(heldout_path, {"heldout": self.heldout["rows"]}, self.proofs)["heldout"]
        delivered = prediction_metrics(path, expected=expected)
        if (metrics["samples"] != delivered["samples"] or metrics["samples"] != len(expected)
                or any(not math.isclose(metrics[key], delivered[key], rel_tol=0, abs_tol=1.1e-6)
                       for key in ("mae_km", "rmse_km"))):
            raise ValueError("Native-Q heldout CSV does not reproduce frozen rows and metrics")
        shutil.copyfile(path, self.run / "reports/heldout-predictions.csv")
        return {"predictions": prediction, "metrics": metrics,
                "label_float32_sha256": self.proofs["heldout"]["label_float32_sha256"]}

    def run_study(self):
        prerequisites = self.phase("prerequisites", self.prerequisites)
        write_json(self.run / "reports/case.json", self.case)
        fit = self.phase("target_fit", self.fit_target)
        heldout = self.phase("heldout_delivery", lambda: self.heldout_delivery(fit)) if self.formal else None
        sub = getattr(self, "subsampling_metadata", {})
        write_json(self.run / "reports/study-artifacts.json", {
            "status": "PASS", "case": self.case, "prerequisites": prerequisites, "target": fit, "heldout": heldout,
            **sub,
        })
        metrics = {"best_epoch": fit["best_epoch"], "epochs": fit["epochs"], "heldout_evaluated": self.formal}
        if sub:
            metrics["train_subsample_stride"] = sub["train_subsample_stride"]
            metrics["active_train_count"] = sub["active_train_count"]
        return {**metrics, **(heldout["metrics"] if self.formal else {})}

    def copy_study_reports(self):
        self.copy_reports({"target/manifest.json": "target-stage.json",
                           "target/fit/manifest.json": "target-stage.json", "target/summary.json": "aca-summary.json",
                           "heldout/manifest.json": "heldout-stage.json"})
