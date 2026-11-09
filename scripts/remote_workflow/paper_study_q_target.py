"""Run one native Q target case using its pinned data and source lineage."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import shutil

from scripts.data_processing.native_q_contract import DATA_SCHEMA, Q_CONTRACTS, STUDY
from scripts.remote_workflow.paper_study import (
    _LD2022_MODEL, _MTCL2026_MODEL, artifact_record,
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
        if phase_evidence(data_report, "data_generation")["manifest"] != data_record:
            raise ValueError("Native-Q prepared pin differs from the public preparation report")
        data_root = run / "study/data"
        info = verified_json(data_record, data_root / "manifest.json")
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
        self.fit, self.heldout = records["target"], records["heldout"]
        self.proofs = selected["partitions"]
        for role, record in records.items():
            path = artifact_record({key: record[key] for key in ("path", "sha256")}, role, absolute=True)
            if path != data_root / protocol / model / f"{role}.h5":
                raise ValueError("Native-Q feature artifact escaped the model and protocol namespace")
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
        shutil.copyfile(data_root / "manifest.json", self.run / "reports/native-q-data-manifest.json")
        return {"prepared": prepared, "warm_start": self.plan["data"]["warm_start"], "counts": counts,
                "heldout_opened": False}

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
        data = StageData(_source(self.fit), None, Partition(tuple(self.fit["train_rows"]), None),
                         Partition(tuple(self.fit["validation_rows"]), None))
        return run_transfer_stage(self, "target", config, data, self.warm)

    def fit_aca(self):
        from scripts.network_training.neural.transfer.aca_q_runner import run_aca_q

        prepared = self.plan["data"]["prepared"]["manifest"]
        output = self.study_dir / "target"
        result = run_aca_q(
            manifest_path=Path(prepared["path"]), manifest_sha256=prepared["sha256"],
            protocol=self.case["protocol"], output_dir=output, device_index=self.device_index,
            seed=self.case["seed"], epochs=self.case["epochs"], run_id=self.run.name + "-target",
            evaluate_heldout=self.formal,
        )
        summary = verified_json(result["summary"], output / "summary.json")
        stage = verified_json(summary["stage"], output / "fit/manifest.json")
        if (result.get("status") != "PASS" or summary.get("status") != "PASS"
                or stage.get("status") != "PASS" or summary["heldout_evaluated"] is not self.formal
                or len(stage["history"]) != self.case["epochs"]
                or ((result["predictions"] is not None) != self.formal)):
            raise ValueError("Native-Q ACA did not complete its fixed fitting and holdout policy")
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
        write_json(self.run / "reports/study-artifacts.json", {
            "status": "PASS", "case": self.case, "prerequisites": prerequisites, "target": fit, "heldout": heldout,
        })
        return {"best_epoch": fit["best_epoch"], "epochs": fit["epochs"], "heldout_evaluated": self.formal,
                **(heldout["metrics"] if self.formal else {})}

    def copy_study_reports(self):
        self.copy_reports({"target/manifest.json": "target-stage.json",
                           "target/fit/manifest.json": "target-stage.json", "target/summary.json": "aca-summary.json",
                           "heldout/manifest.json": "heldout-stage.json"})
