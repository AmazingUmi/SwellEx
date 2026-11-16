"""Shared frozen execution and delivery for explicit paper studies."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


from scripts.remote_workflow.config import validate_config
from scripts.remote_workflow.paper_study import (
    DELIVERY, object_fields, plan_sha256, required_delivery, study_fit_policy, study_selection,
    sha256_file, study_code_sha256, validate_frozen_plan_input, validate_plan,
    validate_study_runtime,
)
from scripts.remote_workflow.paper_study_identity import validate_study_run_id
from scripts.remote_workflow.worker import (
    PACK, Worker, stamp, verify_snapshot, workspace_environment, write_json,
)


PREFIX_PHASES = ("snapshot_integrity", "environment", "engineering_gate")
SUFFIX_PHASE = "source_unchanged_after_validation"


def artifact_identity(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path)}


class PaperStudyWorker(Worker):
    study: str | None = None
    study_phases: tuple[str, ...] = ()
    resource_lock = "validation.lock"

    @property
    def phases(self):
        return self.phases_for(getattr(self, "plan", {}).get("profile"))

    def phases_for(self, profile):
        return (*PREFIX_PHASES, *self.study_phases, SUFFIX_PHASE)

    def __init__(self, run: Path):
        super().__init__(run)
        self.report.update(suite="paper-study", study=self.study)
        self.study_dir = self.run / "study"

    def setup(self) -> dict:
        request = json.loads((self.run / "request.json").read_bytes())
        object_fields(request, {"schema_version", "pack", "run_id", "suite", "config",
                                "study_plan", "study_plan_sha256"}, "paper-study request")
        if (type(request["schema_version"]) is not int or request["schema_version"] != 1
                or request["suite"] != "paper-study" or request["run_id"] != self.run.name or request["pack"] != PACK):
            raise ValueError("Paper-study request identity mismatch")
        self.request = request
        self.config = validate_config(request["config"])
        validate_study_runtime(self.config)
        workspace = Path(self.config["remote"]["workspace"])
        if self.run != workspace / "runs" / self.run.name or self.project.resolve() != self.project:
            raise ValueError("Paper-study run is outside its isolated workspace")

        self.plan = validate_plan(request["study_plan"])
        if self.plan["study"] != self.study:
            raise ValueError("Paper-study worker and plan method differ")
        validate_study_run_id(self.run.name, self.config, self.study, study_selection(self.study, self.plan))
        digest = plan_sha256(self.plan)
        self.report.update(study=self.plan["study"], profile=self.plan["profile"],
                           study_plan_sha256=digest, purpose=self.plan["purpose"])
        manifest = json.loads((self.run / "manifest.json").read_bytes())
        if (manifest.get("schema_version") != 1 or manifest.get("pack") != PACK
                or manifest.get("run_id") != self.run.name or manifest.get("suite") != "paper-study"
                or manifest.get("study_plan_sha256") != digest or request["study_plan_sha256"] != digest):
            raise ValueError("Paper-study plan/manifest identity mismatch")
        config_hash = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()
        if manifest.get("config_sha256") != config_hash:
            raise ValueError("Paper-study runtime configuration differs from snapshot")
        if json.loads((self.run / "generation_config.json").read_bytes()) != self.plan["data"]:
            raise ValueError("Paper-study generation identity differs from frozen plan")
        verify_snapshot(self.project, manifest)
        self.data_plan = validate_frozen_plan_input(self.project, self.plan)
        self.manifest = manifest
        self.lock_hash = sha256_file(self.project / "uv.lock")
        if Path(sys.prefix).resolve() != workspace_environment(self.config, self.lock_hash).resolve():
            raise ValueError("Paper-study requires the frozen lockfile environment")
        self.device_index = int(self.config["validation"]["device"].partition(":")[2] or 0)
        threads = str(self.config["validation"]["threads"])
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = self.env[key] = threads
        self.report.update(source_sha256=manifest["source_sha256"], code_sha256=study_code_sha256(manifest),
                           git_head=manifest["git_head"], uv_lock_sha256=self.lock_hash,
                           plan_frozen_at_utc=manifest["created_at"])
        self.study_dir.mkdir(exist_ok=False)
        return {"files": len(manifest["files"]), "data_plan": self.plan["data"].get("plan", self.plan["data"])}

    def check_engineering_gate(self) -> dict:
        gate = self.plan["gate"]
        if gate is None:
            return {"required": False, "profile": self.plan["profile"]}
        other = self.run.parent / gate["run_id"] / "report.json"
        if other.resolve() != other or not other.is_file():
            raise ValueError("Frozen engineering gate report SHA-256 mismatch or unsafe path")
        raw = other.read_bytes()
        if hashlib.sha256(raw).hexdigest() != gate["report_sha256"]:
            raise ValueError("Frozen engineering gate report SHA-256 mismatch or unsafe path")
        report = json.loads(raw)
        other_manifest = other.with_name("manifest.json")
        if not other_manifest.is_file() or other_manifest.is_symlink():
            raise ValueError("Engineering gate source manifest is absent")
        manifest = json.loads(other_manifest.read_bytes())
        other_request = other.with_name("request.json")
        if not other_request.is_file() or other_request.is_symlink():
            raise ValueError("Engineering gate request is absent")
        gate_plan = validate_plan(json.loads(other_request.read_bytes())["study_plan"])
        checks = {row["name"]: row["status"] for row in report["checks"]}
        if (report.get("status") != "PASS" or report.get("suite") != "paper-study"
                or report.get("pack") != PACK or report.get("run_id") != gate["run_id"]
                or report.get("study") != self.plan["study"] or report.get("profile") != "gate"
                or report.get("code_sha256") != self.report["code_sha256"]
                or manifest.get("source_sha256") != report.get("source_sha256")
                or manifest.get("study_plan_sha256") != report.get("study_plan_sha256")
                or plan_sha256(gate_plan) != report.get("study_plan_sha256")
                or manifest.get("suite") != "paper-study" or manifest.get("run_id") != gate["run_id"]
                or study_code_sha256(manifest) != report["code_sha256"]
                or checks != dict.fromkeys(self.phases_for("gate"), "PASS")):
            raise ValueError("Formal study needs a passing short gate for the same executable source and environment")
        if study_fit_policy(gate_plan) != study_fit_policy(self.plan):
            raise ValueError("Formal training choices differ from the validated gate")
        before = gate_plan["data"].get("inputs", gate_plan["data"])
        after = self.plan["data"].get("inputs", self.plan["data"])
        if before != after:
            raise ValueError("Formal study input identities differ from the validated gate")
        return {"required": True, **gate, "code_sha256": report["code_sha256"]}

    def input_identities(self) -> dict:
        repository = Path(self.config["remote"]["repository"])
        environment = repository / "simulation/kraken/input_kraken.env"
        allowed = (repository / "Origindata",
                   Path(self.config["remote"]["workspace"]) / "studies",
                   Path(self.config["remote"]["workspace"]) / "audits",
                   Path(self.config["remote"]["workspace"]) / "datasets/paper_studies")
        records = {}
        for item in self.plan["data"]["inputs"]:
            path = Path(item["path"])
            safe = (path == environment or any(path.is_relative_to(root) for root in allowed)) and path.resolve() == path
            if not path.is_file() or (not safe and not self.additional_input_path(path)):
                raise ValueError(f"Unpinned, changed or unsafe paper-study data input: {path}")
            records[str(path)] = item["sha256"]
        return records

    def additional_input_path(self, path: Path) -> bool:
        return False

    def run_study(self) -> dict:
        raise NotImplementedError("A paper-study worker requires an explicit method")

    def copy_study_reports(self) -> None:
        pass

    def copy_reports(self, paths: dict[str, str]) -> None:
        for source, target in paths.items():
            path = self.study_dir / source
            destination = self.run / "reports" / target
            if path.is_file() and not destination.exists():
                shutil.copyfile(path, destination)

    def export_study(self, terminal: str) -> None:
        self.copy_study_reports()
        self.export()
        export = self.run / "export" / "data"
        self.report.update(status=terminal, updated_at=stamp())
        write_json(export / "report.json", self.report)
        files = [{"path": path.relative_to(export).as_posix(), "size": path.stat().st_size, "sha256": sha256_file(path)}
                 for path in sorted(export.rglob("*")) if path.is_file()]
        manifest = {"schema_version": 1, "pack": PACK, "run_id": self.run.name, "status": terminal,
                    **{key: self.report.get(key) for key in ("study", "profile", "study_plan_sha256", "source_sha256")},
                    "files": files}
        if terminal == "PASS" and not required_delivery(self.study, self.plan["profile"]) <= {item["path"] for item in files}:
            raise ValueError("Study completed without its required delivery artifacts")
        write_json(export / DELIVERY, manifest)
        write_json(self.run / "report.json", self.report)

    def execute(self) -> int:
        self.save()
        lock = None
        code = 1
        try:
            self.phase("snapshot_integrity", self.setup)
            workspace = Path(self.config["remote"]["workspace"])
            lock = (workspace / self.resource_lock).open("a")
            self.report["status"] = "WAITING_FOR_RESOURCE"
            self.save()
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.report["status"] = "RUNNING"
            self.save()
            self.phase("environment", self.environment)
            self.phase("engineering_gate", self.check_engineering_gate)
            self.report["metrics"] = self.run_study()
            self.phase("source_unchanged_after_validation", lambda: verify_snapshot(self.project, self.manifest))
            code = 0
        except BaseException as exc:
            self.report["error"] = f"{type(exc).__name__}: {exc}"
            print(self.report["error"], flush=True)
        finally:
            self.report.update(status="EXPORTING", exit_code=code, finished_at=stamp(),
                               not_run=sorted(set(self.phases) - {row["name"] for row in self.report["checks"]}))
            self.save()
            try:
                self.export_study("PASS" if code == 0 else "FAIL")
            except Exception as exc:
                code = 1
                self.report.update(status="FAIL", exit_code=1, error=f"Paper-study delivery failed: {exc}")
                self.save()
            finally:
                if lock is not None:
                    lock.close()
        return code
