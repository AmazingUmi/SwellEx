"""Public SwellEx MAG study for the complete Niu2019 hierarchy."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import shutil

from scripts.remote_workflow.paper_study import sha256_file
from scripts.remote_workflow.paper_study_niu_plan import EVENT_SHA256, PHYSICAL_SHA256, STAGE_ROLES
from scripts.remote_workflow.paper_study_runtime import PREFIX_PHASES, SUFFIX_PHASE, PaperStudyWorker, artifact_identity
from scripts.remote_workflow.worker import prediction_metrics, write_json


SOURCE_COUNTS = {"train": 46080, "val": 11520, "test": 11520, "gate": 0}
SOURCE_FILES = ("niu2019_source.py", "niu2019_frontend.py", "niu2019_contract.py", "kraken.py")
MEASURED_FILES = ("niu2019_measured.py", "niu2019_frontend.py", "niu2019_contract.py")


def _verified_bytes(record, expected: Path) -> bytes:
    if record["path"] != str(expected) or expected.resolve() != expected or not expected.is_file():
        raise ValueError(f"Unsafe Niu2019 artifact path: {expected}")
    raw = expected.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"Niu2019 artifact SHA-256 mismatch: {expected}")
    return raw


def _scoped_preparation(path: Path, workspace: Path) -> bool:
    if path.is_relative_to(workspace / "datasets/paper_studies/niu2019"):
        return True
    study = workspace / "studies/topic02-full-methods-20261109/niu2019"
    if path.is_relative_to(study):
        return True
    audits = workspace / "audits"
    return (path.is_relative_to(audits) and len(path.relative_to(audits).parts) >= 2
            and path.relative_to(audits).parts[0].startswith("topic02-niu2019-"))


def _resolve_migrated_niu_path(path: Path, workspace: Path) -> Path:
    """Resolve migrated Niu2019 artifacts when historical audit HDF5s moved to paper_studies."""
    if path.exists() or not path.is_relative_to(workspace / "audits"):
        return path
    parts = path.relative_to(workspace / "audits").parts
    if len(parts) < 2 or not parts[0].startswith("topic02-niu2019-"):
        return path
    match = re.search(r"-(v[0-9]+)(?:-|$)", parts[0])
    if match is None:
        return path
    candidate = workspace / "datasets/paper_studies/niu2019" / match.group(1) / Path(*parts[1:])
    if candidate.is_file() and candidate.resolve() == candidate:
        return candidate
    return path


def _artifact_ref(path: Path, workspace: Path | None) -> tuple[str, tuple[str, ...]] | None:
    if workspace is None:
        return None
    migrated = workspace / "datasets/paper_studies/niu2019"
    if path.is_relative_to(migrated):
        rel = path.relative_to(migrated).parts
        if len(rel) >= 3 and re.fullmatch(r"v[0-9]+", rel[0]):
            return rel[0], rel[1:]
        return None
    audits = workspace / "audits"
    if path.is_relative_to(audits):
        rel = path.relative_to(audits).parts
        if len(rel) >= 3 and rel[0].startswith("topic02-niu2019-"):
            match = re.search(r"-(v[0-9]+)(?:-|$)", rel[0])
            if match is not None:
                return match.group(1), rel[1:]
    return None


def _matches_niu_artifact(recorded: dict | None, planned: dict, *, workspace: Path | None) -> bool:
    if not isinstance(recorded, dict):
        return False
    if any(recorded.get(key) != value for key, value in planned.items() if key != "path"):
        return False
    if recorded.get("path") == planned["path"]:
        return True
    if workspace is None or not isinstance(recorded.get("path"), str):
        return False
    rec_path = Path(recorded["path"])
    plan_path = Path(planned["path"])
    if not (_scoped_preparation(rec_path, workspace) and _scoped_preparation(plan_path, workspace)):
        return False
    rec_ref = _artifact_ref(rec_path, workspace)
    plan_ref = _artifact_ref(plan_path, workspace)
    return rec_ref is not None and rec_ref == plan_ref


class NiuStudyWorker(PaperStudyWorker):
    study = "niu2019"

    def phases_for(self, profile):
        return (*PREFIX_PHASES, "prerequisites", "nine_classifiers",
                *(("heldout_delivery",) if profile == "formal" else ()), SUFFIX_PHASE)

    def producer_hashes(self, files):
        return {name: sha256_file(self.project / "scripts/data_processing" / name) for name in files}

    def prerequisites(self):
        data = self.plan["data"]
        workspace = Path(self.config["remote"]["workspace"])
        resolved_paths: dict[tuple[str, str], Path] = {}
        for role, key in (("source", "bank"), ("measured", "holdout")):
            for field in ("result", key):
                raw_path = Path(data[role][field]["path"])
                if not _scoped_preparation(raw_path, workspace) or raw_path.resolve() != raw_path:
                    raise ValueError(f"Unsafe Niu2019 {role} preparation identity")
                resolved = _resolve_migrated_niu_path(raw_path, workspace)
                if not _scoped_preparation(resolved, workspace) or resolved.resolve() != resolved:
                    raise ValueError(f"Unsafe Niu2019 {role} preparation identity")
                resolved_paths[(role, field)] = resolved
        source = data["source"]
        source_result_path = resolved_paths[("source", "result")]
        source_result_record = {"path": str(source_result_path), "sha256": source["result"]["sha256"]}
        raw = _verified_bytes(source_result_record, source_result_path.with_name("data-result.json"))
        report = json.loads(raw)
        resolved_source_bank = {"path": str(resolved_paths[("source", "bank")]), "sha256": source["bank"]["sha256"]}
        resolved_measured_holdout = {
            "path": str(resolved_paths[("measured", "holdout")]),
            "sha256": data["measured"]["holdout"]["sha256"],
        }
        self._resolved_artifacts = {
            **resolved_paths,
            "source_bank": resolved_source_bank,
            "measured_holdout": resolved_measured_holdout,
        }
        expected = {"schema": "swellex-niu2019-source-result-v1", "status": "PASS", "profile": "formal",
                    "physical_plan_sha256": PHYSICAL_SHA256, "all_measured_inputs_unread": True,
                    "sample_counts": SOURCE_COUNTS, "total_samples": 69120, "solver_calls": 4824}
        if (any(report.get(key) != value for key, value in expected.items())
                or report.get("implementation_sha256") != self.producer_hashes(SOURCE_FILES)
                or not _matches_niu_artifact(report.get("source"), resolved_source_bank, workspace=workspace)
                or not resolved_paths[("source", "bank")].is_file()):
            raise ValueError("Niu2019 needs the complete passed pure-simulation bank and its matching executable producer")
        rows = report["source"]
        groups = [rows[key] for key in ("train_rows", "validation_rows", "simulation_test_rows")]
        if [len(group) for group in groups] != [46080, 11520, 11520] or sorted(sum(groups, [])) != list(range(69120)):
            raise ValueError("Niu2019 simulation roles do not partition the complete source bank")
        if self.plan["profile"] == "formal":
            self.measured_result()
        (self.run / "reports/source-result.json").write_bytes(raw)
        shutil.copyfile(self.data_plan, self.run / "reports/physical-plan.json")
        shutil.copyfile(self.project / data["event_manifest"]["path"], self.run / "reports/measured-events-v3.json")
        return {
            "source": {"result": source_result_record, "bank": resolved_source_bank},
            "measured": {
                "result": {"path": str(resolved_paths[("measured", "result")]), "sha256": data["measured"]["result"]["sha256"]},
                "holdout": resolved_measured_holdout,
            },
            "sample_counts": SOURCE_COUNTS,
            "measured_hdf5_opened": False,
        }

    def fit(self):
        from scripts.network_training.neural.transfer.contracts import Artifact
        from scripts.network_training.neural.transfer.niu2019_runner import run_niu2019

        data = self.plan["data"]
        resolved_artifacts = getattr(self, "_resolved_artifacts", None)
        source_bank_record = resolved_artifacts["source_bank"] if resolved_artifacts else data["source"]["bank"]
        measured_holdout_record = resolved_artifacts["measured_holdout"] if resolved_artifacts else data["measured"]["holdout"]
        output = self.study_dir / "fit"
        code = artifact_identity(self.run / "manifest.json")

        def artifact(record):
            return Artifact(Path(record["path"]), record["sha256"])

        self.result = run_niu2019(
            source_bank=artifact(source_bank_record), measured_holdout=artifact(measured_holdout_record),
            code_manifest=artifact(code), output_dir=output, profile=self.plan["profile"], run_id=self.run.name,
            device_index=self.device_index,
        )
        result = self.result
        if result.get("status") != "PASS" or set(result["stages"]) != set(STAGE_ROLES):
            raise ValueError("Niu2019 requires all nine passing independent classifier stages")
        formal = self.plan["profile"] == "formal"
        if any((result[key] is not None) != formal for key in ("simulation", "measured")):
            raise ValueError("Niu2019 test outputs are restricted to formal post-training evaluation")
        for role, record in result["stages"].items():
            path = output / role / "manifest.json"
            raw = _verified_bytes(record, path)
            stage = json.loads(raw)
            updates = 1 if not formal else (1000 if role == "coarse" else 2000 if role.startswith("range_") else 500)
            checkpoint = output / role / "best.pt"
            expected = {"status": "PASS", "target_optimizer_updates": updates, "completed_optimizer_updates": updates}
            if (any(stage.get(key) != value for key, value in expected.items())
                    or stage["identity"].get("role") != role
                    or not 1 <= stage["selected_update"] <= updates
                    or checkpoint.resolve() != checkpoint
                    or stage["checkpoint"] != artifact_identity(checkpoint)):
                raise ValueError(f"Niu2019 incomplete classifier role or checkpoint identity: {role}")
            (self.run / "reports" / f"{role}-stage.json").write_bytes(raw)
        raw = _verified_bytes(result["summary"], output / "summary.json")
        summary = json.loads(raw)
        identity = summary["identity"]
        expected_identity = {"run_id": self.run.name, "profile": self.plan["profile"], "method": "MAG",
                             "physical_plan_sha256": PHYSICAL_SHA256, "source_bank": source_bank_record,
                             "declared_measured_holdout": measured_holdout_record, "code_manifest": code}
        if (summary.get("status") != "PASS" or summary.get("stages") != result["stages"]
                or summary.get("selected_checkpoints_reloaded") is not True
                or summary.get("measured_finetune") is not False
                or any(identity.get(key) != value for key, value in expected_identity.items())):
            raise ValueError("Niu2019 runner summary differs from the frozen study identities")
        (self.run / "reports/niu2019-summary.json").write_bytes(raw)
        return {"summary": result["summary"], "stages": result["stages"], "profile": self.plan["profile"]}

    def measured_result(self):
        data = self.plan["data"]["measured"]
        resolved_artifacts = getattr(self, "_resolved_artifacts", None)
        path = resolved_artifacts[("measured", "result")] if resolved_artifacts else Path(data["result"]["path"])
        result_record = {"path": str(path), "sha256": data["result"]["sha256"]}
        holdout_record = resolved_artifacts["measured_holdout"] if resolved_artifacts else data["holdout"]
        workspace_raw = (getattr(self, "config", None) or {}).get("remote", {}).get("workspace")
        workspace = Path(workspace_raw) if workspace_raw else None
        raw = _verified_bytes(result_record, path)
        record = json.loads(raw)
        expected = {"schema": "swellex-niu2019-measured-result-v1", "status": "PASS",
                    "physical_plan_sha256": PHYSICAL_SHA256,
                    "implementation_sha256": self.producer_hashes(MEASURED_FILES),
                    "event_manifest_sha256": EVENT_SHA256, "sample_counts": {"heldout": 36, "groups": 6}}
        if (any(record.get(key) != value for key, value in expected.items())
                or not _matches_niu_artifact(record.get("heldout"), holdout_record, workspace=workspace)
                or record["heldout"].get("rows") != list(range(36))):
            raise ValueError("Niu2019 measured preparation differs from the frozen producer, plan or HDF5 identities")
        return raw

    def heldout_delivery(self):
        (self.run / "reports/measured-result.json").write_bytes(self.measured_result())
        simulation, measured = self.result["simulation"], self.result["measured"]
        fit = self.study_dir / "fit"
        for artifact, name in (
            (simulation["predictions"], "simulation-predictions.csv"),
            (measured["range_predictions"], "measured-range-predictions.csv"),
            (measured["routed_predictions"], "measured-routed-predictions.csv"),
        ):
            content = _verified_bytes(artifact, fit / name)
            (self.run / "reports" / name).write_bytes(content)
        csv_metrics = prediction_metrics(fit / "measured-range-predictions.csv")
        actual = measured["metrics"]
        if (csv_metrics["samples"] != 36 or actual["samples"] != csv_metrics["samples"]
                or any(not math.isclose(actual[key], csv_metrics[key], rel_tol=0.0, abs_tol=1.1e-6)
                       for key in ("mae_km", "rmse_km", "bias_km"))):
            raise ValueError("Niu2019 measured range predictions do not reproduce the report")
        return {"simulation": simulation, "measured": measured, "csv_range_metrics": csv_metrics}

    def run_study(self):
        prepared = self.phase("prerequisites", self.prerequisites)
        fit = self.phase("nine_classifiers", self.fit)
        heldout = self.phase("heldout_delivery", self.heldout_delivery) if self.plan["profile"] == "formal" else None
        write_json(self.run / "reports/study-artifacts.json",
                   {"status": "PASS", "prepared": prepared, "fitting": fit, "heldout": heldout})
        return {"models": len(STAGE_ROLES), "heldout_evaluated": heldout is not None,
                **({"simulation": heldout["simulation"]["metrics"], "measured": heldout["measured"]["metrics"]}
                   if heldout is not None else {})}

    def copy_study_reports(self):
        self.copy_reports({"fit/summary.json": "niu2019-summary.json",
                           **{f"fit/{role}/manifest.json": f"{role}-stage.json" for role in STAGE_ROLES}})
