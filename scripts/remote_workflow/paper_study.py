"""Standard-library plan and delivery contracts for staged paper studies."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

from scripts.remote_workflow.packs import DEFAULT_PACK
from scripts.remote_workflow.paper_study_identity import native_study_selection, parse_study_run_id


_NETWORKS = {"ld2022": ("LD_Paper",), "aca2025": ("ACA_Author",), "mtcl2026": ("MTCL_Paper",),
             "nativeq-prepare": ("ACA_Author", "LD_Paper", "MTCL_Paper"),
             "nativeq-ld-source": ("LD_Paper",)}
DELIVERY = "paper-study-delivery.json"
_STAGE_FIELDS = {"seed", "epochs", "train_batch_size", "validation_batch_size",
                 "shuffle_training", "select_by", "optimizer", "gradient_clip_norm"}
_LD2022_MODEL = {"input_pairs": 231, "input_freq_bins": 9, "base_channels": 128, "dropout": 0.3,
                 "num_classes": 165, "hidden_features": 2048, "sigma_km": 0.04,
                 "smoothing_alpha": 0.5, "relative_margin": 0.1}
_MTCL2026_MODEL = {"input_pairs": 231, "input_freq_bins": 12, "base_channels": 64, "dropout": 0.0,
                   "task_channels": 64, "hidden_features": 256, "contrastive_margin": 1.0,
                   "contrastive_weight": 0.1, "range_neighborhood_km": 0.03, "depth_neighborhood_m": 25.0}
_ADAM_OPTIONS = {"lr", "betas", "eps", "weight_decay", "amsgrad"}
_SGD_OPTIONS = {"lr", "momentum", "dampening", "weight_decay", "nesterov"}
_MTCL2026_FIT = {"seed": 2026, "train_batch_size": 200, "validation_batch_size": 200,
                 "shuffle_training": True, "select_by": "rmse_km", "gradient_clip_norm": None,
                 "optimizer": {"name": "Adam", "parameters": {"lr": 1e-3, "betas": [0.9, 0.999],
                                                                "eps": 1e-8, "weight_decay": 0.0, "amsgrad": False}}}


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def plan_sha256(plan: dict) -> str:
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def study_selection(study: str, plan: dict | None = None) -> dict:
    if study == "nativeq-target":
        case = plan.get("case") if isinstance(plan, dict) else None
        model = case.get("model") if isinstance(case, dict) else None
        if model not in _NETWORKS["nativeq-prepare"]:
            raise ValueError("Unknown native-Q target model")
        return {"methods": ["SCM"], "networks": [model]}
    if isinstance(study, str):
        if study in _NETWORKS:
            return {"methods": ["SCM"], "networks": list(_NETWORKS[study])}
        native = native_study_selection(study)
        if native is not None:
            return native
    raise ValueError("Unknown paper-study method")


def object_fields(value, expected: set[str], context: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{context} must contain exactly {sorted(expected)}")


def digest(value, context: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{context} requires a lowercase SHA-256 digest")
    return value


def safe_path(value, context: str, *, absolute: bool = False) -> PurePosixPath:
    if not isinstance(value, str) or not value or any(ord(char) < 32 for char in value):
        raise ValueError(f"{context} requires a safe path")
    path = PurePosixPath(value)
    if path.is_absolute() != absolute or path.as_posix() != value or ".." in path.parts or path.name in {"", "."}:
        raise ValueError(f"{context} requires a canonical {'absolute' if absolute else 'relative'} path")
    return path


def artifact_record(value, context: str, *, absolute: bool = False) -> PurePosixPath:
    object_fields(value, {"path", "sha256"}, context)
    digest(value["sha256"], context)
    return safe_path(value["path"], context, absolute=absolute)


def _number(value, name: str, *, minimum=0, maximum=None, integer=False, positive=False) -> None:
    if (type(value) not in ({int} if integer else {int, float}) or not math.isfinite(value)
            or value < minimum or (positive and value <= 0) or (maximum is not None and value > maximum)):
        raise ValueError(f"Invalid paper-study number: {name}")


def _optimizer(value, name):
    object_fields(value, {"name", "parameters"}, name)
    algorithm, params = value["name"], value["parameters"]
    if algorithm in ("Adam", "AdamW"):
        object_fields(params, _ADAM_OPTIONS, name + ".parameters")
        _number(params["eps"], name + ".eps", positive=True)
        betas = params["betas"]
        if (not isinstance(betas, list) or len(betas) != 2
                or any(type(beta) not in {int, float} or not 0 <= beta < 1 for beta in betas)
                or type(params["amsgrad"]) is not bool):
            raise ValueError(f"Invalid Adam betas or amsgrad: {name}")
    elif algorithm == "SGD":
        object_fields(params, _SGD_OPTIONS, name + ".parameters")
        _number(params["momentum"], name + ".momentum")
        _number(params["dampening"], name + ".dampening")
        if type(params["nesterov"]) is not bool or (params["nesterov"] and
                (params["momentum"] <= 0 or params["dampening"] != 0)):
            raise ValueError(f"Invalid SGD nesterov: {name}")
    else:
        raise ValueError(f"Unknown paper-study optimizer: {algorithm!r}")
    _number(params["lr"], name + ".lr", positive=True)
    _number(params["weight_decay"], name + ".weight_decay")


def validate_plan(plan: dict) -> dict:
    study = plan.get("study") if isinstance(plan, dict) else None
    selection = study_selection(study, plan)
    common = {"schema_version", "study", "profile", "purpose", "data", "gate"}
    if study.startswith("nativeq-"):
        from scripts.remote_workflow.paper_study_q_plan import validate_q_plan
        return validate_q_plan(plan, common, selection)
    if study == "niu2019":
        from scripts.remote_workflow.paper_study_niu_plan import validate_niu_plan
        return validate_niu_plan(plan, common, selection)
    fitting = {"model", "source", "target", "approved_changed_axes"}
    fields = {"ld2022": fitting | {"class_grid_km"}, "mtcl2026": fitting, "aca2025": {"training"}}[study]
    object_fields(plan, common | fields, "paper-study plan")
    validate_plan_header(plan, selection)
    validate_data_plan_record(plan["data"])

    if study == "aca2025":
        settings = plan["training"]
        object_fields(settings, {"seed", "source_epochs", "target_epochs"}, "ACA study training")
        _number(settings["seed"], "training.seed", maximum=2**32 - 1, integer=True)
        for key, epochs in (("source_epochs", 100), ("target_epochs", 30)):
            _epochs(settings[key], key, plan["profile"], epochs)
            if plan["profile"] == "gate" and settings[key] != 1:
                raise ValueError("ACA gate requires one epoch per fitted arm")
        return plan
    expected = _LD2022_MODEL if study == "ld2022" else _MTCL2026_MODEL
    model = plan["model"]
    object_fields(model, set(expected), "paper-study model")
    if any(model[name] != value or type(model[name]) is not type(value) for name, value in expected.items()):
        raise ValueError(f"{study} requires its complete fixed architecture and objective settings")
    if study == "ld2022":
        grid = plan["class_grid_km"]
        object_fields(grid, {"first", "last"}, "class grid")
        for key, value in grid.items():
            _number(value, "class_grid_km." + key)
        if grid != {"first": 1.0, "last": 10.0}:
            raise ValueError("ld2022 requires the fixed [1, 10] km class grid")
    if plan["approved_changed_axes"] not in ([], ["depth_m"]):
        raise ValueError("Transfer permits only an explicit depth_m transition")
    source_epochs, target_epochs = (20, 30) if study == "ld2022" else (200, 50)
    for name, formal_epochs in (("source", source_epochs), ("target", target_epochs)):
        stage = plan[name]
        schedule_fields = {"scheduler"} if study == "mtcl2026" else set()
        object_fields(stage, _STAGE_FIELDS | schedule_fields, name + " stage")
        if study == "mtcl2026":
            expected = {"name": "StepLR", "step_size": 100 if name == "source" else 10,
                        "gamma": 0.1 if name == "source" else 0.9}
            if stage["scheduler"] != expected:
                raise ValueError(f"Invalid fixed MTCL {name} scheduler")
        for key in ("train_batch_size", "validation_batch_size"):
            _number(stage[key], name + "." + key, integer=True, positive=True)
        _epochs(stage["epochs"], name, plan["profile"], formal_epochs)
        _number(stage["seed"], name + ".seed", maximum=2**32 - 1, integer=True)
        if type(stage["shuffle_training"]) is not bool or stage["select_by"] not in ("loss", "mae_km", "rmse_km"):
            raise ValueError(f"Invalid explicit train/validation policy: {name}")
        if stage["gradient_clip_norm"] is not None:
            _number(stage["gradient_clip_norm"], name + ".gradient_clip_norm", positive=True)
        _optimizer(stage["optimizer"], name + ".optimizer")
        if study == "mtcl2026" and any(stage[key] != value for key, value in _MTCL2026_FIT.items()):
            raise ValueError(f"Invalid fixed MTCL {name} fitting policy")
    return plan


def _epochs(value: int, name: str, profile: str, formal: int) -> None:
    _number(value, name + ".epochs", integer=True, positive=True)
    if (profile == "formal" and value != formal) or (profile == "gate" and value > 2):
        raise ValueError(f"Invalid {profile} epoch budget: {name}")


def validate_plan_header(plan: dict, selection: dict, *, requires_gate: bool = True) -> None:
    if type(plan["schema_version"]) is not int or plan["schema_version"] != 1:
        raise ValueError("Only paper-study schema version 1 is supported")
    if plan["profile"] not in ("gate", "formal") or not isinstance(plan["purpose"], str) or not plan["purpose"].strip():
        raise ValueError("paper-study requires an explicit profile and purpose")
    gate = plan["gate"]
    if plan["profile"] == "formal" and requires_gate:
        object_fields(gate, {"run_id", "report_sha256"}, "formal engineering gate")
        identity = parse_study_run_id(gate["run_id"])
        if (identity["method"] != "+".join(selection["methods"])
                or identity["network"] != "+".join(selection["networks"])):
            raise ValueError("Formal engineering gate must identify the same method and network")
        digest(gate["report_sha256"], "formal engineering gate")
    elif gate is not None:
        raise ValueError("This paper-study profile cannot reference an engineering gate")


def validate_data_plan_record(data: dict) -> None:
    object_fields(data, {"plan", "inputs"}, "paper-study data")
    data_plan = artifact_record(data["plan"], "data plan")
    if data_plan.parts[0] not in {"scripts", "simulation"} or data_plan.suffix != ".json":
        raise ValueError("Data plan must be a JSON resource in the frozen scripts/simulation tree")
    if not isinstance(data["inputs"], list) or not data["inputs"]:
        raise ValueError("paper-study requires explicitly pinned remote input files")
    paths = [artifact_record(record, "data input", absolute=True) for record in data["inputs"]]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate paper-study data input")


def study_fit_policy(plan: dict) -> dict:
    """The gate and formal plan may differ only in declared data scale and epoch budgets."""
    if plan["study"] == "aca2025":
        return {"seed": plan["training"]["seed"]}
    if plan["study"].startswith("nativeq-"):
        from scripts.remote_workflow.paper_study_q_plan import q_fit_policy
        return q_fit_policy(plan)
    if plan["study"] == "niu2019":
        from scripts.remote_workflow.paper_study_niu_plan import niu_fit_policy
        return niu_fit_policy(plan)
    common = {key: plan[key] for key in ("model", "approved_changed_axes")}
    if plan["study"] == "ld2022":
        common["class_grid_km"] = plan["class_grid_km"]
    return common | {name: {key: value for key, value in plan[name].items() if key != "epochs"}
                     for name in ("source", "target")}


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key in paper-study JSON")
    return obj


def load_plan(path: Path) -> dict:
    return validate_plan(json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object))


def validate_study_runtime(config: dict) -> None:
    if config["remote"]["host"] != "haiqin" or not re.fullmatch(r"cuda(?::[0-9]+)?", config["validation"]["device"]):
        raise ValueError("paper-study requires haiqin and an explicit CUDA runtime")


def validate_frozen_plan_input(project: Path, plan: dict) -> Path | None:
    if plan["study"] == "niu2019":
        from scripts.remote_workflow.paper_study_niu_plan import validate_niu_frozen_input
        return validate_niu_frozen_input(project, plan)
    if plan["study"] == "nativeq-target":
        return None  # The prepared data and source checkpoint are pinned remote artifacts.
    identity = plan["data"]["plan"]
    path = project.resolve() / identity["path"]
    if not path.is_file() or path.resolve() != path:
        raise ValueError("Frozen paper-study data plan SHA-256 mismatch or unsafe source")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != identity["sha256"]:
        raise ValueError("Frozen paper-study data plan SHA-256 mismatch or unsafe source")
    data = json.loads(raw, object_pairs_hook=_unique_object)
    study = "native-q" if plan["study"] == "nativeq-prepare" else plan["study"]
    if (not isinstance(data, dict) or data.get("schema") != f"swellex-{study}-data-plan-v1"
            or data.get("profile") != plan["profile"]
            or data.get("inputs") != {item["path"]: item["sha256"] for item in plan["data"]["inputs"]}):
        raise ValueError("Frozen data plan profile or inputs differ from the outer study")
    return path


def study_code_sha256(manifest: dict) -> str:
    """Pin executable study sources and environment without tying the gate to prose."""
    files = [record for record in manifest["files"] if
             (record["path"].startswith("scripts/") and record["path"].endswith(".py"))
             or record["path"] in {"uv.lock", "pyproject.toml", ".python-version"}]
    return plan_sha256({"files": files})


def required_delivery(study: str, profile: str | None = None) -> set[str]:
    common = {"manifest.json", "request.json", "reports/study-artifacts.json"}
    if isinstance(study, str) and study.startswith("nativeq-"):
        from scripts.remote_workflow.paper_study_q_plan import q_delivery
        return common | q_delivery(study, profile)
    study_selection(study)
    if study == "niu2019":
        from scripts.remote_workflow.paper_study_niu_plan import niu_delivery
        return common | niu_delivery(profile)
    if study == "aca2025":
        return common | {"reports/data-result.json", "reports/data-plan.json", "reports/aca-summary.json",
                         "reports/aca-source-stage.json", "reports/aca-target-15-stage.json",
                         "reports/aca-target-30-stage.json",
                         *{f"reports/{role}.csv" for role in ("s5-heldout", "s59-0pct", "s59-15pct", "s59-30pct")}}
    bank_files = ({"reports/source-bank.json"} if study == "ld2022" else
                  {"reports/standard-bank.json", "reports/perturbed-bank.json", "reports/pair-manifest.json"})
    return common | bank_files | {
        "reports/data-result.json", "reports/data-plan.json", "reports/partitions.json",
        "reports/source-stage.json", "reports/target-stage.json",
        "reports/heldout-stage.json", "reports/heldout-predictions.csv",
    }


def verify_study_delivery(local: Path, report: dict) -> dict | None:
    path = local / DELIVERY
    if not path.exists() and report["status"] == "FAIL":
        return None  # Early dispatch failure can precede worker export.
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing or unsafe paper-study delivery manifest")
    manifest = json.loads(path.read_bytes())
    object_fields(manifest, {"schema_version", "pack", "run_id", "study", "profile", "status",
                             "study_plan_sha256", "source_sha256", "files"}, "study delivery")
    if manifest["schema_version"] != 1 or manifest["pack"] != DEFAULT_PACK:
        raise ValueError("Paper-study delivery version or pack mismatch")
    if any(manifest[key] != report.get(key) for key in
           ("run_id", "study", "profile", "status", "study_plan_sha256", "source_sha256")):
        raise ValueError("Paper-study delivery identity mismatch")
    records = manifest["files"]
    if not isinstance(records, list) or not records:
        raise ValueError("Paper-study delivery inventory must be nonempty")
    seen = set()
    for item in records:
        object_fields(item, {"path", "size", "sha256"}, "study delivery file")
        relative = safe_path(item["path"], "study delivery")
        payload = local / relative
        _number(item["size"], "study delivery size", integer=True)
        digest(item["sha256"], "study delivery")
        if (relative in seen or not payload.is_file() or payload.resolve() != local.resolve() / relative
                or payload.stat().st_size != item["size"] or sha256_file(payload) != item["sha256"]):
            raise ValueError(f"Duplicate, missing or invalid study delivery file: {relative}")
        seen.add(relative)
    if report["status"] == "PASS" and not {
        PurePosixPath(name) for name in required_delivery(report["study"], report["profile"])
    } <= seen:
        raise ValueError("Passing paper-study delivery is missing required staged evidence")
    return {"schema_version": 1, "status": "PASS", "run_id": report["run_id"],
            "scope": "paper_study_manifest_files", "files_verified": len(seen), "manifest_sha256": sha256_file(path)}
