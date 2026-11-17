"""Public preparation and pure-simulation pretraining for native Q."""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.data_processing.native_q_contract import DATA_SCHEMA, MODEL_SECONDS, Q_CONTRACTS, STUDY
from scripts.remote_workflow.paper_study_runtime import PaperStudyWorker, artifact_identity
from scripts.remote_workflow.paper_study_transfer import LdStudyWorker
from scripts.remote_workflow.run_identity import parse_run_id
from scripts.remote_workflow.worker import PACK, write_json


def verified_json(record, path: Path) -> dict:
    if record["path"] != str(path) or path.resolve() != path or not path.is_file():
        raise ValueError(f"Unexpected native-Q artifact path: {path}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"Native-Q artifact SHA-256 mismatch: {path}")
    return json.loads(raw)


def prior_run(run: Path, *, study: str) -> dict:
    report = run / "report.json"
    if not report.is_file() or report.resolve() != report:
        raise ValueError(f"Missing native-Q prerequisite report: {run.name}")
    info = json.loads(report.read_bytes())
    expected = {"run_id": run.name, "pack": PACK, "status": "PASS", "suite": "paper-study",
                "study": study, "profile": "formal"}
    if any(info.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Native-Q requires a passing formal {study} prerequisite")
    return info


def phase_evidence(report, name):
    checks = [check for check in report["checks"] if check["name"] == name and check["status"] == "PASS"]
    if len(checks) != 1:
        raise ValueError(f"Missing passing prerequisite phase {name}")
    return checks[0]["result"]


class NativeQPrepareWorker(PaperStudyWorker):
    study = "nativeq-prepare"
    study_phases = ("data_generation",)
    resource_lock = "native-q-data-preparation.lock"

    def environment(self):
        # Explicit CPU data preparation. Only numerical data packages are loaded.
        threads = str(self.config["validation"]["threads"])
        if threads != "4":
            raise ValueError("Native-Q data preparation requires four configured CPU threads")
        info = {"resource_mode": "cpu_data_preparation", "threads": 4, "python": sys.version,
                "dependencies": {name: version(name) for name in ("numpy", "scipy", "h5py")},
                "uv_lock_sha256": self.lock_hash, "uv_environment": str(Path(sys.prefix)),
                "uv_version": subprocess.check_output([self.config["remote"]["uv"], "--version"], text=True).strip()}
        write_json(self.run / "environment.json", info)
        self.report["resource_mode"] = info["resource_mode"]
        return info

    def additional_input_path(self, path: Path) -> bool:
        workspace = Path(self.config["remote"]["workspace"])
        runs = workspace / "runs"
        if not path.is_relative_to(runs):
            return False
        relative = path.relative_to(runs).parts
        if len(relative) < 5 or relative[1:3] != ("project", "outputs"):
            return False
        try:
            identity = parse_run_id(relative[0], PACK)
        except ValueError:
            return False
        if identity["method"] != "SCM" or identity["split"] not in {"before", "after"}:
            return False
        resolved = path.resolve()
        if relative[3] == "Datasets":
            return path.suffix == ".h5" and (
                resolved.is_relative_to(workspace / "datasets" / "SCM")
                or resolved.is_relative_to(workspace / "datasets" / "archive" / "SCM")
                or resolved == path
            )
        return (len(relative) == 8
                and relative[3:7] == ("networks_results", "SCM", "scm_niu_fnn_range", "train_outputs")
                and path.suffix in {".json", ".pt"} and resolved == path)

    def generate(self):
        from scripts.data_processing.native_q_study import prepare_native_q

        inputs = self.input_identities()
        output = self.study_dir / "data"
        result = prepare_native_q(config=json.loads(self.data_plan.read_bytes()), output_dir=output)
        info = verified_json(result["manifest"], output / "manifest.json")
        expected = {"schema": DATA_SCHEMA, "pack": PACK, "study": STUDY, "profile": self.plan["profile"],
                    "status": "PASS", "inputs": inputs}
        if (result.get("status") != "PASS" or any(info.get(key) != value for key, value in expected.items())
                or set(info["protocols"]) != set(Q_CONTRACTS)
                or any(set(record["models"]) != set(MODEL_SECONDS) for record in info["protocols"].values())):
            raise ValueError("Native-Q prepared data and frozen plan identities differ")
        return {"manifest": result["manifest"],
                "counts": {q: record["emitted_counts"] for q, record in info["protocols"].items()}}

    def run_study(self):
        data = self.phase("data_generation", self.generate)
        write_json(self.run / "reports/study-artifacts.json", {"status": "PASS", "prepared": data})
        return {"prepared_counts": data["counts"], "heldout_inference": False}

    def copy_study_reports(self):
        self.copy_reports({"data/manifest.json": "native-q-data-manifest.json"})
        if getattr(self, "data_plan", None):
            shutil.copyfile(self.data_plan, self.run / "reports/data-plan.json")


class NativeQLdSourceWorker(LdStudyWorker):
    study = "nativeq-ld-source"
    study_phases = ("data_generation", "source_pretraining")

    def generate(self):
        from scripts.data_processing.native_q_ld_source import generate_ld_q_source

        inputs = self.input_identities()
        output = self.study_dir / "data"
        products = generate_ld_q_source(self.data_plan, output, inputs=inputs)
        source = products["source"]
        path = output / "source/bank.h5"
        if (products.get("status") != "PASS" or products.get("inputs") != inputs
                or products.get("profile") != self.plan["profile"]
                or products.get("plan_sha256") != self.plan["data"]["plan"]["sha256"]
                or source["path"] != str(path) or path.resolve() != path or not path.is_file()):
            raise ValueError("Generated LD Q source bank differs from the frozen study plan")
        self.products = products
        return {"bank": {key: source[key] for key in ("path", "sha256")},
                "sample_counts": products["sample_counts"]}

    def run_study(self):
        data = self.phase("data_generation", self.generate)
        source = self.phase("source_pretraining", lambda: self._train("source"))
        write_json(self.run / "reports/study-artifacts.json",
                   {"status": "PASS", "simulation": data, "source": source})
        return {"samples": data["sample_counts"], "best_epoch": source["best_epoch"]}

    def copy_study_reports(self):
        self.copy_reports({**self.bank_reports, "data/data-result.json": "data-result.json",
                           "data/data-plan.json": "data-plan.json", "data/partitions.json": "partitions.json",
                           "source/manifest.json": "source-stage.json"})
