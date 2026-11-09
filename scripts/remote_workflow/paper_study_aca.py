"""Public orchestration for the full ACA S5 to S59 study."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil

from scripts.remote_workflow.metrics_contract import compute_prediction_metrics, parse_prediction_file
from scripts.remote_workflow.paper_study import artifact_record, object_fields, sha256_file
from scripts.remote_workflow.paper_study_runtime import PaperStudyWorker
from scripts.remote_workflow.worker import write_json


_ROLES = {"S5": "s5-heldout", "S59-0": "s59-0pct", "S59-15": "s59-15pct", "S59-30": "s59-30pct"}
_STAGES = {"S5": "aca-source-stage.json", "S59-15": "aca-target-15-stage.json",
           "S59-30": "aca-target-30-stage.json"}


def _checked_artifact(identity, root: Path) -> Path:
    artifact_record(identity, "ACA study artifact", absolute=True)
    path = Path(identity["path"])
    if not path.is_relative_to(root) or path.resolve() != path or not path.is_file() or sha256_file(path) != identity["sha256"]:
        raise ValueError(f"ACA study artifact escaped its work directory or failed its hash: {path}")
    return path


class AcaStudyWorker(PaperStudyWorker):
    study = "aca2025"
    study_phases = ("data_generation", "aca_training_and_heldout")

    def generate(self):
        from scripts.data_processing.aca2025_study import prepare_aca2025

        inputs = self.input_identities()
        output = self.study_dir / "data"
        config = json.loads(self.data_plan.read_bytes())
        if config["inputs"] != inputs:
            raise ValueError("ACA data plan and public inputs differ")
        shutil.copyfile(self.data_plan, self.run / "reports/data-plan.json")
        result = prepare_aca2025(config=config, output_dir=output)
        object_fields(result, {"status", "manifest"}, "ACA data result")
        self.data_manifest = result["manifest"]
        path = _checked_artifact(self.data_manifest, output)
        data = json.loads(path.read_bytes())
        if (result["status"] != "PASS" or data.get("status") != "PASS" or data.get("profile") != self.plan["profile"]
                or data.get("inputs") != inputs):
            raise ValueError("ACA generated data do not match the frozen plan")
        shutil.copyfile(path, self.run / "reports/data-result.json")
        self.partitions = data["partitions"]
        return {"manifest": self.data_manifest}

    def fit_and_predict(self):
        from scripts.network_training.neural.transfer.aca_runner import run_aca2025

        output = self.study_dir / "model"
        result = run_aca2025(
            manifest_path=Path(self.data_manifest["path"]), manifest_sha256=self.data_manifest["sha256"],
            output_dir=output, device_index=self.device_index, **self.plan["training"],
        )
        object_fields(result, {"status", "summary", "predictions"}, "ACA stage result")
        summary_path = _checked_artifact(result["summary"], output)
        summary = json.loads(summary_path.read_bytes())
        if (result["status"] != "PASS" or summary.get("status") != "PASS"
                or summary.get("study") != self.study or summary.get("profile") != self.plan["profile"]
                or summary.get("data_manifest_sha256") != self.data_manifest["sha256"]
                or set(summary["stages"]) != set(_STAGES) or set(summary["results"]) != set(_ROLES)):
            raise ValueError("ACA study result has inconsistent frozen identity")
        stages = {}
        for role, filename in _STAGES.items():
            path = _checked_artifact(summary["stages"][role], output)
            stage = json.loads(path.read_bytes())
            epochs = self.plan["training"]["source_epochs" if role == "S5" else "target_epochs"]
            if (stage["status"] != "PASS" or len(stage["history"]) != epochs
                    or stage["parameters"] != 40_502_545 or stage["grad_clip_max_norm"] != 0.0):
                raise ValueError(f"ACA stage did not complete its full fixed budget: {role}")
            if (stage["optimizer"], stage["lr"], stage["weight_decay"], stage["lr_schedule"], stage["batch_size"]) != (
                    "Adam", 1e-4, 0.0, "constant", 32):
                raise ValueError(f"ACA stage did not use the fixed optimization policy: {role}")
            _checked_artifact(stage["checkpoint"], output)
            stages[role] = stage
            shutil.copyfile(path, self.run / "reports" / filename)
        source_hash = stages["S5"]["checkpoint"]["sha256"]
        if any(stages[role]["metadata"].get("source_checkpoint_sha256") != source_hash for role in ("S59-15", "S59-30")):
            raise ValueError("ACA fine-tuning arms did not independently start from the selected S5 checkpoint")
        target = self.partitions["target"]
        if (summary["target_zero_shot_validation_samples"] != 0
                or summary["target_label_budgets_including_validation"] != target["label_budget_including_validation"]
                or summary["target_shared_validation_samples_used_for_finetuning"] != len(target["validation"])
                or summary["target_gradient_samples"] != {key: len(rows) for key, rows in target["train"].items()}):
            raise ValueError("ACA target label accounting differs from the frozen partition")
        if result["predictions"] != [summary["results"][role]["prediction"] for role in _ROLES]:
            raise ValueError("ACA prediction artifact list disagrees with the completed summary")
        metrics = {}
        for role, filename in _ROLES.items():
            record = summary["results"][role]
            fitted = stages["S5" if role == "S59-0" else role]
            if record["checkpoint_sha256"] != fitted["checkpoint"]["sha256"]:
                raise ValueError(f"ACA held-out arm did not use its selected checkpoint: {role}")
            path = _checked_artifact(record["prediction"], output)
            rows = parse_prediction_file(path)
            partition = self.partitions["source" if role == "S5" else "target"]["heldout"]
            # Original source_segment_idx follows the project convention of 1-based windows.
            if [row.source_index for row in rows] != [index + 1 for index in partition]:
                raise ValueError(f"ACA prediction differs from frozen held-out rows: {role}")
            delivered = compute_prediction_metrics(rows)
            expected = record["metrics"]
            # Each CSV range is rounded to six decimals, so a PCL threshold
            # crossing within 1.025e-6 km is ambiguous in the exported CSV.
            margins = [abs(row.residual_km) - 0.05 * row.true_km for row in rows]
            pcl_min = 100.0 * sum(value < -1.025e-6 for value in margins) / len(rows)
            pcl_max = 100.0 * sum(value <= 1.025e-6 for value in margins) / len(rows)
            if (delivered["samples"] != expected["samples"]
                    or any(not math.isclose(delivered[key], expected[key], rel_tol=0.0, abs_tol=1.1e-6)
                           for key in ("mae_km", "rmse_km"))
                    or not math.isclose(expected["rmse_km"] ** 2, expected["mse_km2"], rel_tol=1e-12)
                    or not pcl_min <= expected["pcl_5_percent"] <= pcl_max):
                raise ValueError(f"ACA prediction metrics disagree with its CSV: {role}")
            metrics[role] = expected
            shutil.copyfile(path, self.run / "reports" / f"{filename}.csv")
        shutil.copyfile(summary_path, self.run / "reports/aca-summary.json")
        write_json(self.run / "reports/study-artifacts.json", {
            "status": "PASS", "study_plan_sha256": self.report["study_plan_sha256"],
            "data": self.data_manifest, "summary": result["summary"], "stages": summary["stages"],
            "predictions": result["predictions"], "metrics": metrics,
        })
        return metrics

    def run_study(self) -> dict:
        self.phase("data_generation", self.generate)
        return self.phase("aca_training_and_heldout", self.fit_and_predict)

    def copy_study_reports(self) -> None:
        self.copy_reports({"data/manifest.json": "data-result.json",
                           "model/source/manifest.json": _STAGES["S5"],
                           "model/target-15/manifest.json": _STAGES["S59-15"],
                           "model/target-30/manifest.json": _STAGES["S59-30"]})
