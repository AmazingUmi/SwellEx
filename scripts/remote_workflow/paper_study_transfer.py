"""Public two-stage orchestration for LD and MTCL source-to-measured transfer."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
from threading import Event, Thread

from scripts.remote_workflow.paper_study import artifact_record, object_fields, sha256_file
from scripts.remote_workflow.paper_study_runtime import PaperStudyWorker, artifact_identity
from scripts.remote_workflow.worker import prediction_metrics, write_json


def _mirror_epoch_log(manifest: Path, done: Event, phase: str) -> None:
    printed = 0
    while True:
        finished = done.wait(3)
        if manifest.is_file():
            report = json.loads(manifest.read_bytes())
            history = report["history"]
            for item in history[printed:]:
                print(f"{phase} epoch {item['epoch']}/{report['epochs']} "
                      f"validation_rmse_km={item['validation']['rmse_km']:.6f}", flush=True)
            printed = len(history)
        if finished:
            return


def run_transfer_stage(worker, name, config, data, warm_start=None):
    from scripts.network_training.neural.transfer import train_stage

    destination = worker.study_dir / name
    done = Event()
    mirror = Thread(target=_mirror_epoch_log, args=(destination / "manifest.json", done, name), daemon=True)
    mirror.start()
    try:
        result = train_stage(data=data, config=config, output_dir=destination, warm_start=warm_start)
    finally:
        done.set()
        mirror.join()
    info = json.loads(result.manifest.read_bytes())
    checkpoint = artifact_identity(result.checkpoint)
    if (info.get("status") != "PASS" or info.get("checkpoint_sha256") != checkpoint["sha256"]
            or info.get("metadata", {}).get("run_id") != config.run_id
            or len(info.get("history", [])) != config.epochs):
        raise ValueError(f"Invalid completed {name} training stage")
    shutil.copyfile(result.manifest, worker.run / "reports" / f"{name}-stage.json")
    return {"checkpoint": checkpoint, "manifest": artifact_identity(result.manifest),
            "best_epoch": info["best_epoch"], "epochs": config.epochs, "stage_run_id": config.run_id}


class TransferStudyWorker(PaperStudyWorker):
    study_phases = ("data_generation", "source_pretraining", "target_finetuning", "heldout_prediction")
    source_role = "source"
    paired_source = False

    def prepare_data(self, output, inputs):
        raise NotImplementedError

    def generate(self) -> dict:
        inputs = self.input_identities()
        output = self.study_dir / "data"
        artifacts = self.prepare_data(output, inputs)
        if (artifacts.get("status") != "PASS" or artifacts.get("inputs") != inputs
                or artifacts.get("profile") != self.plan["profile"]
                or artifacts.get("plan_sha256") != self.plan["data"]["plan"]["sha256"]):
            raise ValueError("Generated data do not match the frozen study plan and input identities")
        roles = (self.source_role, "target", "heldout")
        if self.paired_source:
            roles = (*roles, "perturbed", "pair_manifest")
        for name in roles:
            row = artifacts[name]
            keys = {"path", "sha256"}
            if name != "pair_manifest":
                keys.add("input_signature")
                keys |= {"rows"} if name == "heldout" else {"train_rows", "validation_rows"}
                if name == "target" and "unused_rows" in row:
                    keys.add("unused_rows")
            object_fields(row, keys, name + " generated artifact")
            path = Path(row["path"])
            artifact_record({"path": str(path), "sha256": row["sha256"]}, name, absolute=True)
            if not path.is_relative_to(output) or path.resolve() != path or not path.is_file():
                raise ValueError(f"Generated {name} HDF5 escaped the study data directory")
        if len({artifacts[name]["sha256"] for name in roles}) != len(roles):
            raise ValueError("Source, target fitting, and heldout HDF5 artifacts must be distinct")
        self.products = artifacts
        write_json(self.run / "reports/data-artifacts.json", artifacts)
        return {**{name: {key: artifacts[name][key] for key in ("path", "sha256")} for name in roles},
                "sample_counts": artifacts["sample_counts"]}

    def _data_source(self, name):
        from scripts.network_training.neural.transfer import Artifact, DataSource, packed_scm_signature

        record = self.products[name]
        return DataSource(Artifact(Path(record["path"]), record["sha256"]),
                          record["input_signature"], packed_scm_signature())

    def _train(self, name: str, warm_start=None):
        from scripts.network_training.neural.transfer import Artifact, OptimizerSpec, Partition, StageConfig, StageData

        stage = "simulation_pretrain" if name == "source" else "finetune"
        settings = dict(self.plan[name])
        optimizer = OptimizerSpec(**settings.pop("optimizer"))
        specific = self.stage_fields(name, settings)
        code = self.run / "manifest.json"
        config = StageConfig(run_id=f"{self.run.name}-{name}", stage=stage, purpose=self.plan["purpose"],
                             code_manifest=Artifact(code, sha256_file(code)), device_index=self.device_index,
                             optimizer=optimizer, **settings, **specific)
        role = self.source_role if name == "source" else "target"
        record = self.products[role]
        paired = self.products["perturbed"] if self.paired_source and name == "source" else None
        data = StageData(
            self._data_source(role), self._data_source("perturbed") if paired else None,
            Partition(tuple(record["train_rows"]), tuple(paired["train_rows"]) if paired else None),
            Partition(tuple(record["validation_rows"]), tuple(paired["validation_rows"]) if paired else None),
        )
        return run_transfer_stage(self, name, config, data, warm_start)

    def target(self):
        from scripts.network_training.neural.transfer import Artifact, WarmStart

        source_data = self._data_source(self.source_role)
        artifacts = self.source
        self.warm_start = WarmStart(
            checkpoint=Artifact(Path(artifacts["checkpoint"]["path"]), artifacts["checkpoint"]["sha256"]),
            run_manifest=Artifact(Path(artifacts["manifest"]["path"]), artifacts["manifest"]["sha256"]),
            source_run_id=artifacts["stage_run_id"], source_h5_sha256=source_data.artifact.sha256,
            source_perturbed_h5_sha256=self.products["perturbed"]["sha256"] if self.paired_source else None,
            source_perturbation_sha256=self.products["pair_manifest"]["sha256"] if self.paired_source else None,
            source_input_signature=source_data.input_signature, source_native_input_signature=source_data.native_input_signature,
            approved_changed_axes=tuple(self.plan["approved_changed_axes"]),
        )
        return self._train("target", self.warm_start)

    def predict_heldout(self):
        from scripts.network_training.neural.transfer import Artifact

        checkpoint, manifest = self.target_fit["checkpoint"], self.target_fit["manifest"]
        result = self.evaluate_heldout(
            source=self.warm_start,
            target_checkpoint=Artifact(Path(checkpoint["path"]), checkpoint["sha256"]),
            target_manifest=Artifact(Path(manifest["path"]), manifest["sha256"]),
            heldout=self._data_source("heldout"), output_dir=self.study_dir / "heldout",
            device_index=self.device_index,
        )
        info = json.loads(result.manifest.read_bytes())
        prediction_identity = artifact_identity(result.predictions)
        if info.get("status") != "PASS" or info["metrics"]["samples"] != len(self.products["heldout"]["rows"]):
            raise ValueError("Heldout prediction did not complete all frozen rows")
        delivered = prediction_metrics(result.predictions)
        if (prediction_identity["sha256"] != info["predictions_sha256"]
                or delivered["samples"] != info["metrics"]["samples"]
                or any(not math.isclose(delivered[key], info["metrics"][key], rel_tol=0.0, abs_tol=1.1e-6)
                       for key in ("mae_km", "rmse_km"))):
            raise ValueError("Heldout CSV does not reproduce the report within its output precision")
        shutil.copyfile(result.manifest, self.run / "reports/heldout-stage.json")
        shutil.copyfile(result.predictions, self.run / "reports/heldout-predictions.csv")
        write_json(self.run / "reports/study-artifacts.json", {
            "status": "PASS", "study_plan_sha256": self.report["study_plan_sha256"],
            "source": self.source, "target": self.target_fit,
            "heldout": {"manifest": artifact_identity(result.manifest), "predictions": prediction_identity,
                        "metrics": info["metrics"]},
        })
        return info["metrics"]

    def run_study(self) -> dict:
        self.phase("data_generation", self.generate)
        self.source = self.phase("source_pretraining", lambda: self._train("source"))
        self.target_fit = self.phase("target_finetuning", self.target)
        return self.phase("heldout_prediction", self.predict_heldout)

    def copy_study_reports(self) -> None:
        self.copy_reports({
            **{f"data/{name}": name for name in ("data-result.json", "data-plan.json", "partitions.json")},
            **{f"{role}/manifest.json": f"{role}-stage.json" for role in ("source", "target", "heldout")},
            **self.bank_reports,
        })


class LdStudyWorker(TransferStudyWorker):
    study = "ld2022"
    bank_reports = {"data/source/bank_manifest.json": "source-bank.json"}

    def prepare_data(self, output, inputs):
        from scripts.data_processing.ld2022_study import generate_ld2022

        return generate_ld2022(self.data_plan, output, inputs=inputs)

    def stage_fields(self, name, settings):
        import torch
        from scripts.network_training.neural.paper_models.configs import LabelDistributionConfig

        model = LabelDistributionConfig(**self.plan["model"])
        grid = self.plan["class_grid_km"]
        values = tuple(torch.linspace(grid["first"], grid["last"], model.num_classes, dtype=torch.float32).tolist())
        return {"model": model, "class_grid_km": values, "target_head": None, "perturbation_manifest": None}

    def evaluate_heldout(self, **arguments):
        from scripts.network_training.neural.transfer import evaluate_ld_heldout

        return evaluate_ld_heldout(**arguments)


class MtclStudyWorker(TransferStudyWorker):
    study = "mtcl2026"
    source_role = "standard"
    paired_source = True
    bank_reports = {"data/simulation/standard/bank_manifest.json": "standard-bank.json",
                    "data/simulation/perturbed/bank_manifest.json": "perturbed-bank.json",
                    "data/simulation/paired/pair_manifest.json": "pair-manifest.json"}

    def prepare_data(self, output, inputs):
        from scripts.data_processing.mtcl2026_study import generate_mtcl2026

        return generate_mtcl2026(self.data_plan, output, inputs=inputs)

    def stage_fields(self, name, settings):
        from scripts.network_training.neural.paper_models.configs import MtclPaperConfig
        from scripts.network_training.neural.transfer.contracts import Artifact, ScheduleSpec

        pairing = self.products["pair_manifest"]
        pair_manifest = Artifact(Path(pairing["path"]), pairing["sha256"]) if name == "source" else None
        scheduler = ScheduleSpec(**settings.pop("scheduler"))
        return {"model": MtclPaperConfig(**self.plan["model"]), "class_grid_km": None,
                "target_head": "S" if name == "target" else None,
                "perturbation_manifest": pair_manifest, "scheduler": scheduler}

    def evaluate_heldout(self, **arguments):
        from scripts.network_training.neural.transfer.mtcl_heldout import evaluate_mtcl_heldout

        return evaluate_mtcl_heldout(**arguments)
