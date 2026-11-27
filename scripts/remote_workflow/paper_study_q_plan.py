"""Fixed plans for the method-native Q extension."""
from __future__ import annotations

from scripts.data_processing.native_q_contract import Q_CONTRACTS, SUPPORTED_SUBSAMPLE_STRIDES
from scripts.remote_workflow.paper_study import (
    _LD2022_MODEL, _MTCL2026_FIT, artifact_record, object_fields, study_selection,
    validate_data_plan_record, validate_plan_header,
)
from scripts.remote_workflow.packs import DEFAULT_PACK
from scripts.remote_workflow.run_identity import parse_run_id, resolve_selection_lists


def q_stage_settings(model: str, *, seed: int, epochs: int) -> dict:
    batch = {"ACA_Author": 32, "LD_Paper": 64, "MTCL_Paper": 200}[model]
    settings = {
        **_MTCL2026_FIT, "seed": seed, "epochs": epochs,
        "train_batch_size": batch, "validation_batch_size": batch,
        "optimizer": {"name": "Adam", "parameters": {
            **_MTCL2026_FIT["optimizer"]["parameters"], "betas": [0.9, 0.999],
            "lr": 1e-4 if model == "ACA_Author" else 1e-3,
        }},
    }
    if model == "MTCL_Paper":
        settings["scheduler"] = {"name": "StepLR", "step_size": 10, "gamma": 0.9}
    return settings


def _artifact_run(record, study, *, network=None) -> dict:
    identity = parse_run_id(record["run_id"], DEFAULT_PACK)
    if network is None:
        _, networks = resolve_selection_lists(DEFAULT_PACK, study_selection(study))
        network = "+".join(networks)
    if identity["method"] != "SCM" or identity["network"] != network:
        raise ValueError(f"Incorrect run identity for Q prerequisite {study}")
    return identity


def validate_q_plan(plan: dict, common: set[str], selection: dict) -> dict:
    study = plan["study"]
    extra = {"nativeq-prepare": set(), "nativeq-ld-source": {"model", "class_grid_km", "source"},
             "nativeq-target": {"case"}}[study]
    object_fields(plan, common | extra, "native-Q study plan")
    validate_plan_header(plan, selection, requires_gate=study != "nativeq-prepare")
    formal = plan["profile"] == "formal"
    if study == "nativeq-target":
        case = plan["case"]
        required_case = {"protocol", "model", "seed", "epochs"}
        allowed_case = required_case | {"train_subsample_stride"}
        if not isinstance(case, dict) or not (required_case <= set(case) <= allowed_case):
            raise ValueError(
                f"native-Q target case must contain {sorted(required_case)} and optional 'train_subsample_stride'"
            )
        if "train_subsample_stride" in case:
            stride = case["train_subsample_stride"]
            if type(stride) is not int or stride not in SUPPORTED_SUBSAMPLE_STRIDES:
                raise ValueError(
                    f"Invalid native-Q train_subsample_stride: expected int in {SUPPORTED_SUBSAMPLE_STRIDES}"
                )
        if (not isinstance(case["protocol"], str) or case["protocol"] not in Q_CONTRACTS
                or type(case["seed"]) is not int or case["seed"] not in ((2026, 2027, 2028) if formal else (2026,))
                or type(case["epochs"]) is not int or case["epochs"] != (100 if formal else 1)):
            raise ValueError("Invalid native-Q protocol, seed or epoch budget")
        data = plan["data"]
        object_fields(data, {"prepared", "warm_start"}, "native-Q target data")
        prepared = data["prepared"]
        object_fields(prepared, {"run_id", "manifest"}, "native-Q prepared identity")
        _artifact_run(prepared, "nativeq-prepare")
        artifact_record(prepared["manifest"], "native-Q prepared manifest", absolute=True)
        warm = data["warm_start"]
        if case["model"] == "ACA_Author":
            if warm is not None:
                raise ValueError("ACA Q must fit from scratch")
        else:
            object_fields(warm, {"run_id", "checkpoint", "manifest"}, "native-Q source identity")
            _artifact_run(warm, "simulation source", network=case["model"])
            for role in ("checkpoint", "manifest"):
                artifact_record(warm[role], f"native-Q source {role}", absolute=True)
        return plan
    validate_data_plan_record(plan["data"])
    if study == "nativeq-ld-source":
        expected = q_stage_settings("LD_Paper", seed=2026, epochs=20 if formal else 1)
        if (plan["model"] != _LD2022_MODEL or plan["class_grid_km"] != {"first": 0.5, "last": 10.0}
                or type(plan["source"]) is not dict or type(plan["source"].get("epochs")) is not int
                or plan["source"] != expected):
            raise ValueError("LD Q source requires the fixed full model, [.5,10] km grid and source fitting policy")
    return plan


def q_fit_policy(plan: dict) -> dict:
    if plan["study"] == "nativeq-target":
        model = plan["case"]["model"]
        stage = q_stage_settings(model, seed=2026, epochs=1)
        return {"model": model, "fit": {key: value for key, value in stage.items() if key not in {"epochs", "seed"}}}
    if plan["study"] == "nativeq-ld-source":
        return {"model": plan["model"], "class_grid_km": plan["class_grid_km"],
                "source": {key: value for key, value in plan["source"].items() if key != "epochs"}}
    return {}


def q_delivery(study: str, profile: str | None) -> set[str]:
    if study == "nativeq-prepare":
        return {"reports/native-q-data-manifest.json", "reports/data-plan.json"}
    if study == "nativeq-ld-source":
        return {"reports/data-result.json", "reports/data-plan.json", "reports/source-bank.json",
                "reports/source-stage.json"}
    if study == "nativeq-target":
        if profile not in {"gate", "formal"}:
            raise ValueError("Native-Q target delivery requires a profile")
        return {"reports/target-stage.json", "reports/case.json", "reports/native-q-data-manifest.json"} | (
            {"reports/heldout-stage.json", "reports/heldout-predictions.csv"} if profile == "formal" else set()
        )
    raise ValueError("Unknown native-Q delivery method")
