"""Canonical execution plans (suite -> ordered model list) shared by the stdlib dispatcher and worker."""
from __future__ import annotations

from scripts.network_training.catalog import (
    ARCHITECTURES,
    METHODS,
    MFP_MODELS,
    NEURAL_MODELS,
    architecture_family,
    entry_script,
    resolve_selection,
    validate_selection,
)
from scripts.remote_workflow.packs import DEFAULT_PACK
from scripts.remote_workflow.run_identity import resolve_selection_lists

SUITES = ("quick", "smoke", "experiment", "selected")
__all__ = [
    "ARCHITECTURES",
    "METHODS",
    "SUITES",
    "architecture_family",
    "entry_script",
    "expected_phases",
    "model_plan",
    "resolve_selection",
    "validate_selection",
]


def model_plan(suite: str, selection: dict | None = None) -> list[dict]:
    if not isinstance(suite, str) or suite not in SUITES:
        raise ValueError(f"Unknown execution suite: {suite}")
    if suite == "selected":
        methods, networks = resolve_selection_lists(DEFAULT_PACK, selection)
        return [resolve_selection(method, network) for method in methods for network in networks]
    if selection is not None:
        raise ValueError("Selection is allowed only for the selected suite")
    if suite == "quick":
        return []
    if suite == "smoke":
        return [resolve_selection(method, "complex_CNN") for method in METHODS] + [
            resolve_selection(method, "GRNN") for method in METHODS
        ]
    return (
        [
            resolve_selection(method, architecture)
            for method in METHODS
            for architecture in NEURAL_MODELS
        ]
        + [resolve_selection(method, "GRNN") for method in METHODS]
        + [
            resolve_selection(method, architecture)
            for method in METHODS
            for architecture in MFP_MODELS
        ]
    )


def expected_phases(suite: str, selection: dict | None = None) -> set[str]:
    plan = model_plan(suite, selection)
    phases = {"snapshot_integrity", "environment", "source_unchanged_after_validation"}
    if suite != "selected":
        phases.update({"python_quick", "data_numerical"})
    if suite != "quick":
        phases.update({"original_data_identity", "data_generation", "dataset_contract", "visualization"})
        phases.update(f"evaluate_{item['method']}_{item['model']}" for item in plan)
    if suite in {"smoke", "experiment"} and any(architecture_family(item["architecture"]) == "neural" for item in plan):
        phases.add("checkpoint_resume")
    return phases
