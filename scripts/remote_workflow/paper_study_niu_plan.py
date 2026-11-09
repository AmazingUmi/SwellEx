"""Plan and artifact contract for the independent Niu2019 MAG study."""
from __future__ import annotations

from pathlib import Path

from scripts.remote_workflow.paper_study import (
    artifact_record, object_fields, sha256_file, validate_plan_header,
)


PHYSICAL_PLAN = "scripts/remote_workflow/presets/academic_baselines/full_methods_20261109/niu2019/physical-plan-accepted-v2.json"
PHYSICAL_SHA256 = "4a754f32f13b84297ab3e867ab701f99e83108a5b5475b14e0f7d88a8c9d4a2a"
EVENT_MANIFEST = str(Path(PHYSICAL_PLAN).with_name("measured-events-v3.json"))
EVENT_SHA256 = "bb536d3834d0df19a00c25abe471bbdcd21a646c28fc1e248bd7ed3a7d72f95c"
RECIPE = "swellex-niu2019-fixed-v1"
STAGE_ROLES = ("coarse", *(f"{kind}_{group}" for group in range(1, 5) for kind in ("range", "depth")))


def validate_niu_plan(plan: dict, common: set[str], selection: dict) -> dict:
    object_fields(plan, common | {"training"}, "Niu2019 study")
    validate_plan_header(plan, selection)
    if plan["training"] != {"recipe": RECIPE}:
        raise ValueError("Niu2019 requires the complete fixed nine-classifier training recipe")
    data = plan["data"]
    object_fields(data, {"physical_plan", "event_manifest", "source", "measured"}, "Niu2019 data")
    physical = artifact_record(data["physical_plan"], "Niu2019 physical plan")
    if str(physical) != PHYSICAL_PLAN or data["physical_plan"]["sha256"] != PHYSICAL_SHA256:
        raise ValueError("Niu2019 physical plan differs from the accepted version")
    events = artifact_record(data["event_manifest"], "Niu2019 event manifest")
    if str(events) != EVENT_MANIFEST or data["event_manifest"]["sha256"] != EVENT_SHA256:
        raise ValueError("Niu2019 event manifest differs from the frozen label-blind adjudication")
    for key, file_key, expected_name in (("source", "bank", "source.h5"), ("measured", "holdout", None)):
        object_fields(data[key], {"result", file_key}, f"Niu2019 {key} data")
        result = artifact_record(data[key]["result"], f"Niu2019 {key} result", absolute=True)
        file = artifact_record(data[key][file_key], f"Niu2019 {key} HDF5", absolute=True)
        if (result.parent != file.parent or result.suffix != ".json" or file.suffix != ".h5"
                or (expected_name is not None and file.name != expected_name)):
            raise ValueError(f"Niu2019 {key} result and HDF5 must identify the same preparation directory")
    if data["source"]["bank"]["sha256"] == data["measured"]["holdout"]["sha256"]:
        raise ValueError("Niu2019 simulated and measured MAG inputs must be distinct")
    return plan


def niu_fit_policy(plan: dict) -> dict:
    return {"recipe": plan["training"]["recipe"], "physical_plan_sha256": plan["data"]["physical_plan"]["sha256"]}


def validate_niu_frozen_input(project: Path, plan: dict) -> Path:
    root = project.resolve()
    for record in (plan["data"]["physical_plan"], plan["data"]["event_manifest"]):
        path = root / record["path"]
        if path.resolve() != path or not path.is_file() or sha256_file(path) != record["sha256"]:
            raise ValueError(f"Frozen Niu2019 resource failed its accepted SHA-256: {record['path']}")
    return root / PHYSICAL_PLAN


def niu_delivery(profile: str | None) -> set[str]:
    files = {"reports/niu2019-summary.json", "reports/physical-plan.json", "reports/source-result.json", "reports/measured-events-v3.json",
             *{f"reports/{role}-stage.json" for role in STAGE_ROLES}}
    if profile == "formal":
        files |= {"reports/measured-result.json", "reports/simulation-predictions.csv",
                  "reports/measured-range-predictions.csv", "reports/measured-routed-predictions.csv"}
    elif profile != "gate":
        raise ValueError("Niu2019 delivery requires an explicit profile")
    return files
