"""Stdlib-only Topic 03 ablation & small-sample delivery auditor and summarizer.

Validates an explicit JSON ledger of local ``output/data/<run_id>`` slots without
importing numerical or neural-training libraries, verifies intra-quadrant test
window identity and neural/GRNN window-budget parity, and emits structured
Topic 03 tables:

- ``summary.json``, ``summary.csv``, ``summary.md``
- ``grnn_small_sample.csv``, ``grnn_small_sample.md``
- ``diagnostics.json``

CLI::

    python3 -B scripts/remote_workflow/topic03_ablation_summary.py \\
        --ledger PATH --output-dir PATH [--project-root PATH]

Example ledger::

    {
      "schema_version": 1,
      "pack": "base_pack",
      "expected_slots": 2,
      "slots": [
        {
          "quadrant": "Q1",
          "method": "SCM",
          "network": "complex_FreqResNet",
          "variant": "complex_FreqResNet",
          "seed": 2026,
          "stride": 1,
          "run_id": "20261106T173706Z-base-before-SCM-complex_FreqResNet-74f8631a"
        },
        {
          "quadrant": "Q1",
          "method": "SCM",
          "network": "GRNN",
          "variant": "GRNN_periodic_blocked",
          "grnn_mode": "periodic_blocked",
          "seed": 2026,
          "stride": 1,
          "run_id": "20261108T162920Z-base-before-SCM-GRNN+LFDMFP+NiuFNN+ACA_Paper+LD_Paper+MTCL_Paper-412a73ab"
        }
      ]
    }
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import sys

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.network_training.catalog import ARCHITECTURES, architecture_family, resolve_selection
from scripts.remote_workflow.config import subsampled_endpoint_count
from scripts.remote_workflow.metrics_contract import (
    TIME_TOLERANCE,
    compute_prediction_metrics,
    parse_prediction_bytes,
)
from scripts.remote_workflow.packs import DEFAULT_PACK

QUADRANTS = ("Q1", "Q2", "Q3", "Q4", "Q5")
SCM_QUADRANTS = ("Q1", "Q2", "Q3", "Q4")
ALL_SCOPES = (*QUADRANTS, "SCM_Q1_Q4", "Q1_Q5")
VALID_STRIDES = (1, 2, 4, 8)
STRIDE_RATIO_LABELS = {1: "100%", 2: "50%", 4: "25%", 8: "12.5%"}
CANONICAL_BASE_TRAIN_WINDOWS = {
    "Q1": 640,
    "Q2": 560,
    "Q3": 560,
    "Q4": 480,
    "Q5": 640,
}
METRIC_KEYS = ("mae", "rmse", "debiased_rmse", "bias", "p95_abs")
RAW_METRIC_FIELD_BY_KEY = {
    "mae": "mae_km",
    "rmse": "rmse_km",
    "debiased_rmse": "debiased_rmse_km",
    "bias": "bias_km",
    "p95_abs": "p95_abs_km",
}
NONNEGATIVE_METRIC_KEYS = {"mae", "rmse", "debiased_rmse", "p95_abs"}
LFD_ALGORITHM_VERSION = "song2024_eq3_5_11_pressure_gl8_operators_v2"
OUTPUT_FILENAMES = (
    "summary.json",
    "summary.csv",
    "summary.md",
    "grnn_small_sample.csv",
    "grnn_small_sample.md",
    "diagnostics.json",
)

TABLE_A_SPECS = (
    ("complex_FreqResNet", "(0,0) complex_FreqResNet", 0, 0),
    ("mtcl_Net_cl020", "(0,1) mtcl_Net(lambda_cl=0.20)", 0, 1),
    ("complex_FreqResNet_LD", "(1,0) complex_FreqResNet_LD", 1, 0),
    ("complex_FreqResNet_LD_MTCL", "(1,1) complex_FreqResNet_LD_MTCL(lambda_cl=0.20)", 1, 1),
    ("mtcl_Net_cl025", "[Hist] mtcl_Net(lambda_cl=0.25)", 0, "hist_0.25"),
)

TABLE_B_SPECS = (
    ("complex_FreqResNet_LD_MTCL", "Base: complex_FreqResNet_LD_MTCL"),
    ("wo_StriationConformer", "w/o StriationConformer"),
    ("wo_ContrastCal", "w/o ContrastCal"),
    ("wo_HybridReadout", "w/o HybridReadout (unified LD/CL)"),
    ("complex_FreqConformer_LD", "Full: complex_FreqConformer_LD"),
)

VARIANT_ALIASES: dict[str, tuple[str, str]] = {
    "complex_FreqResNet": ("complex_FreqResNet", "complex_FreqResNet"),
    "mtcl_Net_cl020": ("mtcl_Net_cl020", "mtcl_Net"),
    "mtcl_Net(lambda_cl=0.20)": ("mtcl_Net_cl020", "mtcl_Net"),
    "mtcl_cl020": ("mtcl_Net_cl020", "mtcl_Net"),
    "mtcl_Net_cl025": ("mtcl_Net_cl025", "mtcl_Net"),
    "mtcl_Net": ("mtcl_Net_cl025", "mtcl_Net"),
    "mtcl_Net(lambda_cl=0.25)": ("mtcl_Net_cl025", "mtcl_Net"),
    "mtcl_cl025": ("mtcl_Net_cl025", "mtcl_Net"),
    "complex_FreqResNet_LD": ("complex_FreqResNet_LD", "complex_FreqResNet_LD"),
    "complex_FreqResNet_LD_MTCL": ("complex_FreqResNet_LD_MTCL", "complex_FreqResNet_LD_MTCL"),
    "complex_FreqResNet_LD_MTCL(lambda_cl=0.20)": (
        "complex_FreqResNet_LD_MTCL",
        "complex_FreqResNet_LD_MTCL",
    ),
    "complex_FreqConformer_LD": ("complex_FreqConformer_LD", "complex_FreqConformer_LD"),
    "full_complex_FreqConformer_LD": ("complex_FreqConformer_LD", "complex_FreqConformer_LD"),
    "wo_StriationConformer": ("wo_StriationConformer", "complex_FreqConformer_LD"),
    "w/o StriationConformer": ("wo_StriationConformer", "complex_FreqConformer_LD"),
    "no_striation": ("wo_StriationConformer", "complex_FreqConformer_LD"),
    "conformer_no_striation": ("wo_StriationConformer", "complex_FreqConformer_LD"),
    "wo_ContrastCal": ("wo_ContrastCal", "complex_FreqConformer_LD"),
    "w/o ContrastCal": ("wo_ContrastCal", "complex_FreqConformer_LD"),
    "no_contrast": ("wo_ContrastCal", "complex_FreqConformer_LD"),
    "no_contrast_cal": ("wo_ContrastCal", "complex_FreqConformer_LD"),
    "conformer_no_contrast": ("wo_ContrastCal", "complex_FreqConformer_LD"),
    "wo_HybridReadout": ("wo_HybridReadout", "complex_FreqConformer_LD"),
    "w/o HybridReadout": ("wo_HybridReadout", "complex_FreqConformer_LD"),
    "w/o HybridReadout (unified LD/CL)": ("wo_HybridReadout", "complex_FreqConformer_LD"),
    "no_hybrid_readout": ("wo_HybridReadout", "complex_FreqConformer_LD"),
    "unified_ld_cl": ("wo_HybridReadout", "complex_FreqConformer_LD"),
    "GRNN_periodic_blocked": ("GRNN_periodic_blocked", "GRNN"),
    "periodic_blocked_GRNN": ("GRNN_periodic_blocked", "GRNN"),
    "GRNN_legacy": ("GRNN_legacy", "GRNN"),
    "legacy_GRNN": ("GRNN_legacy", "GRNN"),
}
for _arch in ARCHITECTURES:
    if _arch not in VARIANT_ALIASES and _arch != "GRNN":
        VARIANT_ALIASES[_arch] = (_arch, _arch)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def parse_strict_json(raw: bytes) -> object:
    return json.loads(
        raw,
        object_pairs_hook=unique_object,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {value}")),
    )


def read_evidence_bytes(path: Path, sources: dict[str, dict], root: Path | None = None) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or symlinked evidence file: {path}")
    resolved = path.resolve()
    if root is not None and not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Evidence path escapes root {root}: {path}")
    raw = resolved.read_bytes()
    sources[str(resolved)] = {
        "path": str(resolved),
        "size_bytes": len(raw),
        "sha256": sha256_bytes(raw),
    }
    return raw


def read_evidence_json(path: Path, sources: dict[str, dict], root: Path | None = None) -> object:
    return parse_strict_json(read_evidence_bytes(path, sources, root))


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            serialized: dict[str, object] = {}
            for key in columns:
                val = row.get(key)
                if isinstance(val, (dict, list)):
                    serialized[key] = json.dumps(val, ensure_ascii=False, sort_keys=True)
                else:
                    serialized[key] = val
            writer.writerow(serialized)


def finite_float(value: object, label: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    out = float(value)
    if nonnegative and out < 0.0:
        raise ValueError(f"{label} must be nonnegative")
    return out


def _resolve_architecture_from_model(method: str, model_name: str) -> str:
    for arch in ARCHITECTURES:
        try:
            resolved = resolve_selection(method, arch)
        except ValueError:
            continue
        if resolved["model"] == model_name:
            return arch
    raise ValueError(f"Unknown model {model_name!r} for method {method}")


def _normalize_slot(raw_slot: object, index: int) -> dict[str, object]:
    if not isinstance(raw_slot, dict):
        raise ValueError(f"Ledger slot #{index} must be an object")
    allowed = {
        "quadrant",
        "protocol",
        "method",
        "network",
        "model",
        "variant",
        "grnn_mode",
        "seed",
        "stride",
        "run_id",
        "expected_source_sha256",
        "expected_config_sha256",
    }
    unknown = set(raw_slot) - allowed
    if unknown:
        raise ValueError(f"Ledger slot #{index} contains unknown fields: {sorted(unknown)}")
    if "quadrant" in raw_slot and "protocol" in raw_slot and raw_slot["quadrant"] != raw_slot["protocol"]:
        raise ValueError(f"Ledger slot #{index} has conflicting quadrant and protocol")
    quadrant = raw_slot.get("quadrant", raw_slot.get("protocol"))
    if quadrant not in QUADRANTS:
        raise ValueError(f"Ledger slot #{index} quadrant must be one of {QUADRANTS}, got {quadrant!r}")
    method = raw_slot.get("method")
    if method not in {"RBD", "SCM"}:
        raise ValueError(f"Ledger slot #{index} method must be RBD or SCM, got {method!r}")
    if quadrant == "Q5" and method != "RBD":
        raise ValueError(f"Ledger slot #{index} Q5 requires method='RBD'")
    if quadrant in {"Q1", "Q3", "Q4"} and method != "SCM":
        raise ValueError(f"Ledger slot #{index} {quadrant} requires method='SCM'")

    network = raw_slot.get("network")
    model_field = raw_slot.get("model")
    if network is None and model_field is None:
        raise ValueError(f"Ledger slot #{index} requires network or model")
    if network is not None:
        if not isinstance(network, str):
            raise ValueError(f"Ledger slot #{index} network must be a string")
        resolved = resolve_selection(method, network)
        if model_field is not None and model_field != resolved["model"]:
            raise ValueError(
                f"Ledger slot #{index} model {model_field!r} disagrees with {method}/{network} -> {resolved['model']!r}"
            )
        canonical_model = resolved["model"]
    else:
        if not isinstance(model_field, str):
            raise ValueError(f"Ledger slot #{index} model must be a string")
        network = _resolve_architecture_from_model(method, model_field)
        canonical_model = model_field

    grnn_mode = raw_slot.get("grnn_mode")
    raw_variant = raw_slot.get("variant")
    if network == "GRNN":
        if grnn_mode is not None and grnn_mode not in {"periodic_blocked", "legacy"}:
            raise ValueError(f"Ledger slot #{index} grnn_mode must be 'periodic_blocked' or 'legacy'")
        if raw_variant is None or raw_variant == "GRNN":
            effective_mode = grnn_mode if grnn_mode is not None else "periodic_blocked"
            canonical_variant = "GRNN_periodic_blocked" if effective_mode == "periodic_blocked" else "GRNN_legacy"
        else:
            if not isinstance(raw_variant, str) or raw_variant not in VARIANT_ALIASES:
                raise ValueError(f"Ledger slot #{index} has unsupported GRNN variant: {raw_variant!r}")
            canonical_variant, expected_net = VARIANT_ALIASES[raw_variant]
            if expected_net != "GRNN":
                raise ValueError(f"Ledger slot #{index} variant {raw_variant!r} does not belong to GRNN")
            inferred_mode = "periodic_blocked" if canonical_variant == "GRNN_periodic_blocked" else "legacy"
            if grnn_mode is not None and grnn_mode != inferred_mode:
                raise ValueError(f"Ledger slot #{index} has conflicting variant={raw_variant!r} and grnn_mode={grnn_mode!r}")
            effective_mode = inferred_mode
        grnn_mode = effective_mode
    else:
        if grnn_mode is not None:
            raise ValueError(f"Ledger slot #{index} grnn_mode is only valid for GRNN slots")
        variant_key = network if raw_variant is None else raw_variant
        if not isinstance(variant_key, str) or variant_key not in VARIANT_ALIASES:
            raise ValueError(f"Ledger slot #{index} has unsupported variant: {variant_key!r}")
        canonical_variant, expected_net = VARIANT_ALIASES[variant_key]
        if expected_net != network:
            raise ValueError(
                f"Ledger slot #{index} variant {variant_key!r} requires network={expected_net!r}, got {network!r}"
            )

    seed = raw_slot.get("seed")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"Ledger slot #{index} seed must be a nonnegative integer")
    stride = raw_slot.get("stride", 1)
    if type(stride) is not int or stride not in VALID_STRIDES:
        raise ValueError(f"Ledger slot #{index} stride must be one of {VALID_STRIDES}, got {stride!r}")
    if architecture_family(network) == "mfp" and stride != 1:
        raise ValueError(f"Ledger slot #{index} MFP evaluator only supports stride=1")

    run_id = raw_slot.get("run_id")
    if (
        not isinstance(run_id, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+\-]*", run_id)
        or run_id in {".", ".."}
    ):
        raise ValueError(f"Ledger slot #{index} run_id must be a literal directory name")

    normalized: dict[str, object] = {
        "quadrant": quadrant,
        "method": method,
        "network": network,
        "model": canonical_model,
        "variant": canonical_variant,
        "grnn_mode": grnn_mode,
        "seed": seed,
        "stride": stride,
        "run_id": run_id,
    }
    for pin_key in ("expected_source_sha256", "expected_config_sha256"):
        if pin_key in raw_slot:
            pin = raw_slot[pin_key]
            if not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin):
                raise ValueError(f"Ledger slot #{index} {pin_key} must be a lowercase SHA256 hex digest")
            normalized[pin_key] = pin
    return normalized


def validate_ledger(raw: object) -> tuple[list[dict[str, object]], dict[str, int]]:
    if not isinstance(raw, dict):
        raise ValueError("Ledger root must be a JSON object")
    allowed_top = {
        "schema_version",
        "pack",
        "slots",
        "entries",
        "expected_slots",
        "expected_base_train_windows",
        "description",
        "created_at",
        "status",
        "attempts",
        "predeclared_configs",
    }
    unknown_top = set(raw) - allowed_top
    if unknown_top:
        raise ValueError(f"Ledger contains unknown top-level keys: {sorted(unknown_top)}")
    if type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
        raise ValueError("Ledger requires schema_version=1")
    if raw.get("pack") != DEFAULT_PACK:
        raise ValueError(f"Ledger requires pack={DEFAULT_PACK!r}")
    if "slots" in raw and "entries" in raw:
        raise ValueError("Ledger cannot specify both 'slots' and 'entries'")
    raw_slots = raw.get("slots", raw.get("entries"))
    if not isinstance(raw_slots, list) or not raw_slots:
        raise ValueError("Ledger requires a nonempty 'slots' list")

    base_windows = dict(CANONICAL_BASE_TRAIN_WINDOWS)
    if "expected_base_train_windows" in raw:
        custom_windows = raw["expected_base_train_windows"]
        if not isinstance(custom_windows, dict) or not set(custom_windows).issubset(set(QUADRANTS)):
            raise ValueError(f"expected_base_train_windows keys must be a subset of {QUADRANTS}")
        for q, count in custom_windows.items():
            if type(count) is not int or count < 1:
                raise ValueError(f"expected_base_train_windows[{q!r}] must be a positive integer")
            base_windows[q] = count

    slots: list[dict[str, object]] = []
    seen: set[tuple[object, ...]] = set()
    for index, item in enumerate(raw_slots):
        slot = _normalize_slot(item, index)
        identity = (slot["quadrant"], slot["method"], slot["variant"], slot["stride"], slot["seed"])
        if identity in seen:
            raise ValueError(f"Duplicate ledger slot identity: {identity}")
        seen.add(identity)
        slots.append(slot)

    if "expected_slots" in raw:
        expected_slots = raw["expected_slots"]
        if type(expected_slots) is not int or expected_slots != len(slots):
            raise ValueError(f"Ledger expected_slots={expected_slots!r} differs from enumerated count {len(slots)}")
    return slots, base_windows


def validate_lfd_summary(summary: dict[str, object]) -> None:
    if summary.get("algorithm_version") != LFD_ALGORITHM_VERSION:
        raise ValueError("Active LFDMFP requires accepted v2 algorithm_version")
    quad = summary.get("lfd_quadrature")
    if not isinstance(quad, dict):
        raise ValueError("Active LFDMFP lacks quadrature convergence certificate")
    fixed = {
        "rule": "composite_gauss_legendre_open_8",
        "order": 8,
        "metric": "max_pair_unit_pressure_cost_difference_bound_over_water_depth",
        "matrix_norm": "frobenius",
        "operator_dtype": "complex128",
        "coverage": "all_ranges_frequencies_and_pairs",
        "status": "passed",
        "required_consecutive_passes": 2,
        "continuous_error_bound_claimed": False,
    }
    for key, expected in fixed.items():
        if quad.get(key) != expected or type(quad.get(key)) is not type(expected):
            raise ValueError(f"Active LFDMFP quadrature gate mismatch on {key}")
    history = quad.get("history")
    if not isinstance(history, list) or len(history) < 3 or not all(
        isinstance(r, dict) and r.get("passed") is True for r in history[-2:]
    ):
        raise ValueError("Active LFDMFP quadrature requires two consecutive passing refinements")


def _check_manifest_if_present(
    run_dir: Path,
    report: dict[str, object],
    request: dict[str, object] | None,
    sources: dict[str, dict],
) -> None:
    manifest_path = run_dir / "manifest.json"
    if request is not None:
        for key in ("pack", "run_id"):
            if key in request and request.get(key) != report.get(key):
                raise ValueError(f"Request/report {key} mismatch in {run_dir.name}")
        if "config" in request and "config_sha256" in report:
            digest = sha256_bytes(json.dumps(request["config"], sort_keys=True).encode("utf-8"))
            if digest != report.get("config_sha256"):
                raise ValueError(f"Frozen request config_sha256 mismatch in {run_dir.name}")
    if manifest_path.exists():
        manifest = read_evidence_json(manifest_path, sources, run_dir)
        if not isinstance(manifest, dict):
            raise ValueError(f"Invalid manifest.json in {run_dir.name}")
        for key in ("pack", "run_id", "source_sha256", "config_sha256"):
            if key in report and manifest.get(key) != report.get(key):
                raise ValueError(f"Manifest/report {key} mismatch in {run_dir.name}")
        inventory = manifest.get("files")
        if not isinstance(inventory, list) or not inventory:
            raise ValueError(f"Missing frozen source inventory in {run_dir.name}")
        seen_paths: set[str] = set()
        for item in inventory:
            if not isinstance(item, dict) or set(item) != {"path", "size", "sha256"}:
                raise ValueError(f"Invalid source inventory record in {run_dir.name}")
            rel = PurePosixPath(str(item["path"]))
            if rel.is_absolute() or ".." in rel.parts or str(rel) in seen_paths:
                raise ValueError(f"Invalid/duplicate source inventory path in {run_dir.name}")
            seen_paths.add(str(rel))
        if "source_sha256" in report:
            inv_hash = sha256_bytes(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            if inv_hash != report.get("source_sha256"):
                raise ValueError(f"Frozen source inventory SHA256 mismatch in {run_dir.name}")


def _optional_single_glob(directory: Path, pattern: str) -> Path | None:
    if not directory.is_dir():
        return None
    matches = sorted(p for p in directory.glob(pattern) if not p.name.startswith("._"))
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f"Expected at most one {pattern} in {directory}, found {len(matches)}")
    return matches[0]


def _consensus_value(observations: list[tuple[str, object]], label: str, *, required: bool = True) -> object:
    present = [(src, val) for src, val in observations if val is not None]
    if not present:
        if required:
            raise ValueError(f"Missing verifiable {label}")
        return None
    first_src, first_val = present[0]
    for src, val in present[1:]:
        if type(val) is not type(first_val) and not (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and isinstance(first_val, (int, float))
            and not isinstance(first_val, bool)
            and math.isclose(float(val), float(first_val), rel_tol=0.0, abs_tol=1e-9)
        ):
            raise ValueError(f"Conflicting {label} between {first_src}={first_val!r} and {src}={val!r}")
        if isinstance(first_val, float) and isinstance(val, float):
            if not math.isclose(first_val, val, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"Conflicting {label} between {first_src}={first_val!r} and {src}={val!r}")
        elif val != first_val:
            raise ValueError(f"Conflicting {label} between {first_src}={first_val!r} and {src}={val!r}")
    return first_val


def _verify_neural_variant_config(
    variant: str,
    training_summary: dict[str, object] | None,
    training_cfg: dict[str, object] | None,
    metric_entry: dict[str, object],
) -> dict[str, object]:
    model_cfg: dict[str, object] = {}
    if training_summary is not None and isinstance(training_summary.get("model_config"), dict):
        model_cfg = dict(training_summary["model_config"])
    elif isinstance(metric_entry.get("model_config"), dict):
        model_cfg = dict(metric_entry["model_config"])

    if variant in {"mtcl_Net_cl020", "mtcl_Net_cl025"}:
        obs_lambda: list[tuple[str, object]] = [
            ("summary.model_config.lambda_cl", model_cfg.get("lambda_cl")),
            (
                "request.training.mtcl_lambda_cl",
                training_cfg.get("mtcl_lambda_cl") if training_cfg is not None else None,
            ),
            ("report.metric.mtcl_lambda_cl", metric_entry.get("mtcl_lambda_cl")),
        ]
        if variant == "mtcl_Net_cl020":
            lam = _consensus_value(obs_lambda, "mtcl lambda_cl", required=True)
            if not math.isclose(finite_float(lam, "lambda_cl", nonnegative=True), 0.20, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"Variant mtcl_Net_cl020 requires lambda_cl=0.20, got {lam!r}")
            return {"lambda_cl": 0.20}
        lam_opt = _consensus_value(obs_lambda, "mtcl lambda_cl", required=False)
        lam_val = 0.25 if lam_opt is None else finite_float(lam_opt, "lambda_cl", nonnegative=True)
        if not math.isclose(lam_val, 0.25, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"Variant mtcl_Net_cl025 requires lambda_cl=0.25, got {lam_val!r}")
        return {"lambda_cl": 0.25}

    if variant in {
        "complex_FreqConformer_LD",
        "wo_StriationConformer",
        "wo_ContrastCal",
        "wo_HybridReadout",
    }:
        expected_flags = {
            "complex_FreqConformer_LD": (True, True, True),
            "wo_StriationConformer": (False, True, True),
            "wo_ContrastCal": (True, False, True),
            "wo_HybridReadout": (True, True, False),
        }[variant]
        flag_pairs = (
            ("use_striation_branch", "conformer_striation_branch", expected_flags[0]),
            ("use_contrast_calibration", "conformer_contrast_calibration", expected_flags[1]),
            ("use_hybrid_readout", "conformer_hybrid_readout", expected_flags[2]),
        )
        resolved_flags: dict[str, bool] = {}
        for model_key, train_key, expected_bool in flag_pairs:
            obs = [
                (f"summary.model_config.{model_key}", model_cfg.get(model_key)),
                (
                    f"request.training.{train_key}",
                    training_cfg.get(train_key) if training_cfg is not None else None,
                ),
                (f"report.metric.{train_key}", metric_entry.get(train_key)),
            ]
            # Disabling a Conformer component MUST be explicitly recorded in run evidence.
            raw_flag = _consensus_value(obs, model_key, required=not expected_bool)
            actual_bool = True if raw_flag is None else raw_flag
            if type(actual_bool) is not bool or actual_bool is not expected_bool:
                raise ValueError(
                    f"Variant {variant} requires {model_key}={expected_bool}, observed {actual_bool!r}"
                )
            resolved_flags[model_key] = actual_bool
        return resolved_flags
    return model_cfg


def verify_slot(
    slot: dict[str, object],
    data_root: Path,
    base_windows: dict[str, int],
    sources: dict[str, dict],
) -> dict[str, object]:
    run_id = str(slot["run_id"])
    raw_run_dir = data_root / run_id
    if raw_run_dir.is_symlink() or not raw_run_dir.is_dir():
        raise ValueError(f"Missing or symlinked run directory: {raw_run_dir}")
    run_dir = raw_run_dir.resolve()
    if not run_dir.is_relative_to(data_root.resolve()):
        raise ValueError(f"Run directory escapes output/data root: {raw_run_dir}")

    report_obj = read_evidence_json(run_dir / "report.json", sources, run_dir)
    if not isinstance(report_obj, dict):
        raise ValueError(f"report.json in {run_id} must be a JSON object")
    if report_obj.get("status") != "PASS":
        raise ValueError(f"Run {run_id} report status must be PASS, got {report_obj.get('status')!r}")
    if report_obj.get("pack", DEFAULT_PACK) != DEFAULT_PACK:
        raise ValueError(f"Run {run_id} pack mismatch: {report_obj.get('pack')!r}")
    if report_obj.get("run_id") != run_id:
        raise ValueError(f"Run {run_id} report.run_id mismatch: {report_obj.get('run_id')!r}")
    if "exit_code" in report_obj and report_obj.get("exit_code") != 0:
        raise ValueError(f"Run {run_id} exit_code must be 0, got {report_obj.get('exit_code')!r}")
    if "not_run" in report_obj and report_obj.get("not_run") != []:
        raise ValueError(f"Run {run_id} has unexecuted phases: {report_obj.get('not_run')!r}")

    for pin_field, report_field in (
        ("expected_source_sha256", "source_sha256"),
        ("expected_config_sha256", "config_sha256"),
    ):
        if pin_field in slot and report_obj.get(report_field) != slot[pin_field]:
            raise ValueError(f"Run {run_id} {report_field} differs from ledger pin")

    request_obj: dict[str, object] | None = None
    if (run_dir / "request.json").exists():
        loaded_req = read_evidence_json(run_dir / "request.json", sources, run_dir)
        if not isinstance(loaded_req, dict):
            raise ValueError(f"Invalid request.json in {run_id}")
        request_obj = loaded_req
    _check_manifest_if_present(run_dir, report_obj, request_obj, sources)

    if (run_dir / "reports/metrics.json").exists():
        metrics_doc = read_evidence_json(run_dir / "reports/metrics.json", sources, run_dir)
        if not isinstance(metrics_doc, dict) or metrics_doc.get("status") != "PASS":
            raise ValueError(f"reports/metrics.json is not PASS in {run_id}")
        if metrics_doc.get("metrics") != report_obj.get("metrics"):
            raise ValueError(f"reports/metrics.json differs from report.json metrics in {run_id}")

    if (run_dir / "delivery-verification.json").exists():
        delivery = read_evidence_json(run_dir / "delivery-verification.json", sources, run_dir)
        if not isinstance(delivery, dict) or delivery.get("status") != "PASS" or delivery.get("run_id") != run_id:
            raise ValueError(f"delivery-verification.json is not PASS in {run_id}")

    method = str(slot["method"])
    model = str(slot["model"])
    network = str(slot["network"])
    variant = str(slot["variant"])
    quadrant = str(slot["quadrant"])
    stride = int(slot["stride"])
    seed = int(slot["seed"])
    family = architecture_family(network)

    if "checks" in report_obj:
        checks = report_obj["checks"]
        if not isinstance(checks, list) or any(not isinstance(c, dict) for c in checks):
            raise ValueError(f"Invalid checks list in {run_id}")
        for check in checks:
            st = check.get("status")
            if st not in {"PASS", "SKIP"} or (st == "SKIP" and check.get("name") != "data_generation"):
                raise ValueError(f"Unsuccessful check {check.get('name')!r}={st!r} in {run_id}")
        eval_phase = f"evaluate_{method}_{model}"
        if not any(c.get("name") == eval_phase and c.get("status") == "PASS" for c in checks):
            raise ValueError(f"Missing PASS phase {eval_phase} in {run_id}")

    raw_metrics = report_obj.get("metrics")
    if not isinstance(raw_metrics, list) or not raw_metrics:
        raise ValueError(f"report.json in {run_id} contains no model metrics")
    matched_metrics = [
        m for m in raw_metrics if isinstance(m, dict) and m.get("method") == method and m.get("model") == model
    ]
    if len(matched_metrics) != 1:
        raise ValueError(f"Expected exactly 1 metric entry for {method}/{model} in {run_id}, found {len(matched_metrics)}")
    metric_entry = matched_metrics[0]

    samples = metric_entry.get("samples")
    if type(samples) is not int or samples < 1:
        raise ValueError(f"Invalid test sample count in {run_id} {method}/{model}")
    indices = metric_entry.get("source_segment_indices")
    if (
        not isinstance(indices, list)
        or len(indices) != samples
        or any(type(idx) is not int or idx < 1 for idx in indices)
        or any(left >= right for left, right in zip(indices, indices[1:]))
    ):
        raise ValueError(f"Invalid or unsorted source_segment_indices in {run_id} {method}/{model}")

    km_values: dict[str, float] = {}
    for key, raw_field in RAW_METRIC_FIELD_BY_KEY.items():
        km_values[key] = finite_float(
            metric_entry.get(raw_field),
            f"{run_id}:{raw_field}",
            nonnegative=key in NONNEGATIVE_METRIC_KEYS,
        )
    max_error_km = finite_float(metric_entry.get("max_error_km"), f"{run_id}:max_error_km", nonnegative=True)
    mape_pct = finite_float(metric_entry.get("mape_pct"), f"{run_id}:mape_pct", nonnegative=True)

    model_dir = run_dir / "project/outputs/networks_results" / method / model
    pred_csv = _optional_single_glob(model_dir / "test_outputs", "*_predictions_*.csv")
    prediction_triplets: list[tuple[int, float, float]] | None = None
    if pred_csv is not None:
        pred_rows = parse_prediction_bytes(read_evidence_bytes(pred_csv, sources, run_dir), source=pred_csv)
        recomputed = compute_prediction_metrics(pred_rows)
        if recomputed["samples"] != samples or recomputed["source_segment_indices"] != indices:
            raise ValueError(f"Prediction CSV indices/samples differ from report.json in {run_id} {method}/{model}")
        for raw_field in ("mae_km", "rmse_km", "bias_km", "debiased_rmse_km", "p95_abs_km", "max_error_km"):
            if not math.isclose(
                finite_float(metric_entry[raw_field], raw_field),
                recomputed[raw_field],
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError(f"Recomputed {raw_field} from prediction CSV differs from report in {run_id}")
        prediction_triplets = [(r.source_index, r.time_s, r.true_km) for r in pred_rows]

    req_cfg = request_obj.get("config") if request_obj is not None and isinstance(request_obj.get("config"), dict) else None
    req_val = req_cfg.get("validation") if req_cfg is not None and isinstance(req_cfg.get("validation"), dict) else None
    req_train = req_cfg.get("training") if req_cfg is not None and isinstance(req_cfg.get("training"), dict) else None
    req_grnn = req_cfg.get("grnn") if req_cfg is not None and isinstance(req_cfg.get("grnn"), dict) else None

    if req_val is not None and "device" in req_val and not str(req_val["device"]).startswith("cuda"):
        raise ValueError(f"Run {run_id} violates CUDA execution contract: device={req_val['device']!r}")

    expected_windows = subsampled_endpoint_count(base_windows[quadrant], stride)
    train_or_ref_windows: int | None = None
    val_windows: int | None = None
    train_indices: list[int] | None = None
    val_indices: list[int] | None = None
    observed_val_split_mode: str | None = None
    variant_details: dict[str, object] = {}

    if family == "neural":
        summary_path = _optional_single_glob(model_dir / "train_outputs", "*_summary_*.json")
        training_summary: dict[str, object] | None = None
        if summary_path is not None:
            loaded_sum = read_evidence_json(summary_path, sources, run_dir)
            if not isinstance(loaded_sum, dict):
                raise ValueError(f"Invalid neural training summary in {run_id}")
            if loaded_sum.get("method") != method or loaded_sum.get("model_name") != model:
                raise ValueError(f"Neural summary method/model mismatch in {run_id}")
            training_summary = loaded_sum

        epochs = metric_entry.get("epochs")
        if type(epochs) is not int or epochs < 1:
            raise ValueError(f"Neural slot {run_id} {method}/{model} requires positive integer epochs")
        if training_summary is not None and training_summary.get("end_epoch") != epochs:
            raise ValueError(f"Neural summary end_epoch differs from reported epochs in {run_id}")
        if req_train is not None and req_train.get("epochs") != epochs:
            raise ValueError(f"Configured epochs differs from reported epochs in {run_id}")
        hist_path = _optional_single_glob(model_dir / "train_outputs", "*_history_*.json")
        if hist_path is not None:
            hist = read_evidence_json(hist_path, sources, run_dir)
            if not isinstance(hist, list) or len(hist) != epochs:
                raise ValueError(f"Training history length differs from epochs in {run_id}")

        obs_seed = _consensus_value(
            [
                ("summary.seed", training_summary.get("seed") if training_summary else None),
                ("request.validation.seed", req_val.get("seed") if req_val else None),
                ("report.metric.seed", metric_entry.get("seed")),
                ("report.seed", report_obj.get("seed")),
            ],
            f"{run_id} seed",
            required=True,
        )
        if obs_seed != seed:
            raise ValueError(f"Run {run_id} seed={obs_seed!r} differs from ledger seed={seed}")

        obs_split = _consensus_value(
            [
                ("summary.val_split_mode", training_summary.get("val_split_mode") if training_summary else None),
                ("request.training.val_split_mode", req_train.get("val_split_mode") if req_train else None),
                ("report.metric.val_split_mode", metric_entry.get("val_split_mode")),
            ],
            f"{run_id} neural val_split_mode",
            required=True,
        )
        if obs_split != "periodic_blocked":
            raise ValueError(f"Neural slot in {run_id} requires val_split_mode='periodic_blocked', got {obs_split!r}")
        observed_val_split_mode = "periodic_blocked"

        obs_stride = _consensus_value(
            [
                (
                    "summary.train_subsample_stride",
                    training_summary.get("train_subsample_stride") if training_summary else None,
                ),
                (
                    "request.training.train_subsample_stride",
                    int(req_train.get("train_subsample_stride", 1)) if req_train is not None else None,
                ),
                ("report.metric.train_subsample_stride", metric_entry.get("train_subsample_stride")),
            ],
            f"{run_id} train_subsample_stride",
            required=True,
        )
        if obs_stride != stride:
            raise ValueError(f"Run {run_id} train_subsample_stride={obs_stride!r} differs from ledger stride={stride}")

        log_train_count: int | None = None
        log_val_count: int | None = None
        train_log = run_dir / f"logs/train_{method}_{model}.log"
        if train_log.is_file():
            log_text = read_evidence_bytes(train_log, sources, run_dir).decode("utf-8", errors="replace")
            match = re.search(r"Train/val samples:\s*(\d+)/(\d+)", log_text)
            if match:
                log_train_count = int(match.group(1))
                log_val_count = int(match.group(2))

        raw_train_count = _consensus_value(
            [
                (
                    "summary.train_sample_count",
                    training_summary.get("train_sample_count") if training_summary else None,
                ),
                ("log.train_sample_count", log_train_count),
                ("report.metric.train_sample_count", metric_entry.get("train_sample_count")),
            ],
            f"{run_id} train_sample_count",
            required=True,
        )
        if type(raw_train_count) is not int or raw_train_count != expected_windows:
            raise ValueError(
                f"Neural slot {run_id} {quadrant} stride={stride} train_sample_count={raw_train_count!r} "
                f"differs from expected {expected_windows}"
            )
        train_or_ref_windows = raw_train_count

        raw_val_count = _consensus_value(
            [
                ("summary.val_sample_count", training_summary.get("val_sample_count") if training_summary else None),
                ("log.val_sample_count", log_val_count),
                ("report.metric.val_sample_count", metric_entry.get("val_sample_count")),
            ],
            f"{run_id} val_sample_count",
            required=False,
        )
        if raw_val_count is not None:
            if type(raw_val_count) is not int or raw_val_count < 1:
                raise ValueError(f"Invalid val_sample_count in {run_id}")
            val_windows = raw_val_count

        if training_summary is not None and isinstance(training_summary.get("train_indices"), list):
            t_idx = training_summary["train_indices"]
            if len(t_idx) != train_or_ref_windows or any(type(x) is not int for x in t_idx):
                raise ValueError(f"Invalid summary train_indices in {run_id}")
            train_indices = list(t_idx)
        if training_summary is not None and isinstance(training_summary.get("val_indices"), list):
            v_idx = training_summary["val_indices"]
            if any(type(x) is not int for x in v_idx):
                raise ValueError(f"Invalid summary val_indices in {run_id}")
            val_indices = list(v_idx)

        variant_details = _verify_neural_variant_config(variant, training_summary, req_train, metric_entry)

    elif family == "grnn":
        grnn_summary_path = _optional_single_glob(model_dir / "reference_outputs", "*_summary*.json")
        grnn_summary: dict[str, object] | None = None
        if grnn_summary_path is not None:
            loaded_gsum = read_evidence_json(grnn_summary_path, sources, run_dir)
            if not isinstance(loaded_gsum, dict):
                raise ValueError(f"Invalid GRNN summary JSON in {run_id}")
            if loaded_gsum.get("method") != method or loaded_gsum.get("model_name") != model:
                raise ValueError(f"GRNN summary method/model mismatch in {run_id}")
            grnn_summary = loaded_gsum

        sigma_search_path = _optional_single_glob(model_dir / "reference_outputs", "*_sigma_search*.json")
        sigma_has_cv_fields = False
        if sigma_search_path is not None:
            sigma_rows = read_evidence_json(sigma_search_path, sources, run_dir)
            if not isinstance(sigma_rows, list) or not sigma_rows:
                raise ValueError(f"Invalid GRNN sigma_search JSON in {run_id}")
            sigma_has_cv_fields = any(isinstance(r, dict) and "mean_mape_pct" in r for r in sigma_rows)

        obs_seed = _consensus_value(
            [
                ("request.validation.seed", req_val.get("seed") if req_val else None),
                ("report.metric.seed", metric_entry.get("seed")),
                ("report.seed", report_obj.get("seed")),
            ],
            f"{run_id} seed",
            required=True,
        )
        if obs_seed != seed:
            raise ValueError(f"GRNN run {run_id} seed={obs_seed!r} differs from ledger seed={seed}")

        obs_stride = _consensus_value(
            [
                (
                    "summary.reference_subsample_stride",
                    grnn_summary.get("reference_subsample_stride") if grnn_summary else None,
                ),
                (
                    "request.grnn.reference_subsample_stride",
                    int(req_grnn.get("reference_subsample_stride", 1)) if req_grnn is not None else None,
                ),
                ("report.metric.reference_subsample_stride", metric_entry.get("reference_subsample_stride")),
            ],
            f"{run_id} reference_subsample_stride",
            required=True,
        )
        if obs_stride != stride:
            raise ValueError(
                f"GRNN run {run_id} reference_subsample_stride={obs_stride!r} differs from ledger stride={stride}"
            )

        log_pattern_count: int | None = None
        log_sigma_source: str | None = None
        grnn_log = run_dir / f"logs/grnn_{method}_build.log"
        if grnn_log.is_file():
            glog_text = read_evidence_bytes(grnn_log, sources, run_dir).decode("utf-8", errors="replace")
            m_pat = re.search(r"Pattern layer size:\s*(\d+)", glog_text)
            if m_pat:
                log_pattern_count = int(m_pat.group(1))
            m_src = re.search(r"Spread sigma:\s*[0-9.eE+-]+\s*\(([^)]+)\)", glog_text)
            if m_src:
                log_sigma_source = m_src.group(1).strip()

        mode_obs = [
            ("summary.val_split_mode", grnn_summary.get("val_split_mode") if grnn_summary else None),
            (
                "request.grnn.val_split_mode",
                str(req_grnn.get("val_split_mode", "legacy")) if req_grnn is not None else None,
            ),
            ("report.metric.val_split_mode", metric_entry.get("val_split_mode")),
        ]
        expected_grnn_mode = str(slot["grnn_mode"])
        if expected_grnn_mode == "periodic_blocked":
            obs_mode = _consensus_value(mode_obs, f"{run_id} GRNN val_split_mode", required=True)
            if obs_mode != "periodic_blocked":
                raise ValueError(
                    f"GRNN slot in {run_id} claims periodic_blocked but observed val_split_mode={obs_mode!r}"
                )
            if sigma_has_cv_fields or log_sigma_source == "cross_validation":
                raise ValueError(f"GRNN slot in {run_id} used cross_validation (legacy), not periodic_blocked")
            if grnn_summary is not None and grnn_summary.get("sigma_source") not in {
                None,
                "periodic_blocked_validation",
            }:
                raise ValueError(
                    f"GRNN periodic_blocked summary in {run_id} has invalid sigma_source={grnn_summary.get('sigma_source')!r}"
                )
            observed_val_split_mode = "periodic_blocked"
        else:
            obs_mode_opt = _consensus_value(mode_obs, f"{run_id} GRNN val_split_mode", required=False)
            obs_mode_final = "legacy" if obs_mode_opt is None else str(obs_mode_opt)
            if obs_mode_final != "legacy":
                raise ValueError(
                    f"GRNN slot in {run_id} claims legacy but observed val_split_mode={obs_mode_final!r}"
                )
            observed_val_split_mode = "legacy"

        raw_ref_count = _consensus_value(
            [
                (
                    "summary.reference_sample_count",
                    grnn_summary.get("reference_sample_count") if grnn_summary else None,
                ),
                ("summary.train_sample_count", grnn_summary.get("train_sample_count") if grnn_summary else None),
                ("log.pattern_layer_size", log_pattern_count),
                ("report.metric.reference_sample_count", metric_entry.get("reference_sample_count")),
            ],
            f"{run_id} GRNN reference_sample_count",
            required=True,
        )
        if type(raw_ref_count) is not int or raw_ref_count < 1:
            raise ValueError(f"Invalid GRNN reference_sample_count in {run_id}")
        if expected_grnn_mode == "periodic_blocked" and raw_ref_count != expected_windows:
            raise ValueError(
                f"Periodic-blocked GRNN {run_id} {quadrant} stride={stride} reference_sample_count={raw_ref_count} "
                f"differs from expected {expected_windows}"
            )
        train_or_ref_windows = raw_ref_count

        if grnn_summary is not None:
            if isinstance(grnn_summary.get("val_sample_count"), int):
                val_windows = int(grnn_summary["val_sample_count"])
            if isinstance(grnn_summary.get("train_indices"), list):
                g_t_idx = grnn_summary["train_indices"]
                if len(g_t_idx) != train_or_ref_windows or any(type(x) is not int for x in g_t_idx):
                    raise ValueError(f"Invalid GRNN summary train_indices in {run_id}")
                train_indices = list(g_t_idx)
            if isinstance(grnn_summary.get("val_indices"), list):
                g_v_idx = grnn_summary["val_indices"]
                if any(type(x) is not int for x in g_v_idx):
                    raise ValueError(f"Invalid GRNN summary val_indices in {run_id}")
                val_indices = list(g_v_idx)
            if "spread" in grnn_summary:
                variant_details["spread"] = finite_float(grnn_summary["spread"], "grnn.spread", nonnegative=True)

    elif family == "mfp":
        obs_seed = _consensus_value(
            [
                ("request.validation.seed", req_val.get("seed") if req_val else None),
                ("report.metric.seed", metric_entry.get("seed")),
                ("report.seed", report_obj.get("seed")),
            ],
            f"{run_id} seed",
            required=True,
        )
        if obs_seed != seed:
            raise ValueError(f"MFP run {run_id} seed={obs_seed!r} differs from ledger seed={seed}")
        mfp_sum_path = _optional_single_glob(model_dir / "reference_outputs", "*_mfp_summary_*.json")
        mfp_summary: dict[str, object] | None = None
        if mfp_sum_path is not None:
            loaded_mfp = read_evidence_json(mfp_sum_path, sources, run_dir)
            if not isinstance(loaded_mfp, dict):
                raise ValueError(f"Invalid MFP summary JSON in {run_id}")
            if loaded_mfp.get("method") != method or loaded_mfp.get("architecture") != network:
                raise ValueError(f"MFP summary method/architecture mismatch in {run_id}")
            mfp_summary = loaded_mfp
        elif isinstance(metric_entry.get("physics_summary"), dict):
            mfp_summary = dict(metric_entry["physics_summary"])
        if network == "LFDMFP":
            if mfp_summary is None:
                raise ValueError(f"Active LFDMFP in {run_id} requires v2 mfp_summary certificate")
            validate_lfd_summary(mfp_summary)
            variant_details["algorithm_version"] = LFD_ALGORITHM_VERSION

    indices_sha256 = sha256_bytes(json.dumps(indices, separators=(",", ":")).encode("utf-8"))
    return {
        "quadrant": quadrant,
        "method": method,
        "network": network,
        "model": model,
        "variant": variant,
        "family": family,
        "grnn_mode": slot["grnn_mode"],
        "seed": seed,
        "stride": stride,
        "nominal_ratio": STRIDE_RATIO_LABELS[stride],
        "run_id": run_id,
        "status": "PASS",
        "test_samples": samples,
        "train_or_ref_windows": train_or_ref_windows,
        "val_windows": val_windows,
        "expected_same_budget_windows": expected_windows if family in {"neural", "grnn"} else None,
        "same_budget_as_neural": (
            True if family == "neural" else (slot["grnn_mode"] == "periodic_blocked" if family == "grnn" else False)
        ),
        "val_split_mode": observed_val_split_mode,
        "mae_km": km_values["mae"],
        "rmse_km": km_values["rmse"],
        "debiased_rmse_km": km_values["debiased_rmse"],
        "bias_km": km_values["bias"],
        "p95_abs_km": km_values["p95_abs"],
        "max_error_km": max_error_km,
        "mape_pct": mape_pct,
        "mae_m": km_values["mae"] * 1000.0,
        "rmse_m": km_values["rmse"] * 1000.0,
        "debiased_rmse_m": km_values["debiased_rmse"] * 1000.0,
        "bias_m": km_values["bias"] * 1000.0,
        "p95_abs_m": km_values["p95_abs"] * 1000.0,
        "max_error_m": max_error_km * 1000.0,
        "source_segment_indices": indices,
        "test_indices_sha256": indices_sha256,
        "source_sha256": report_obj.get("source_sha256"),
        "config_sha256": report_obj.get("config_sha256"),
        "variant_details": variant_details,
        "_train_indices": train_indices,
        "_val_indices": val_indices,
        "_prediction_triplets": prediction_triplets,
    }


def verify_cross_slot_consistency(
    verified_slots: list[dict[str, object]],
    base_windows: dict[str, int],
) -> tuple[dict[str, dict[str, object]], list[dict[str, object]]]:
    by_quadrant: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in verified_slots:
        by_quadrant[str(row["quadrant"])].append(row)

    quadrant_identities: dict[str, dict[str, object]] = {}
    for quadrant in sorted(by_quadrant):
        rows = by_quadrant[quadrant]
        anchor = rows[0]
        anchor_indices = anchor["source_segment_indices"]
        anchor_triplets = anchor["_prediction_triplets"]
        for other in rows[1:]:
            if other["source_segment_indices"] != anchor_indices:
                raise ValueError(
                    f"Test source_segment_indices mismatch in {quadrant}: "
                    f"{anchor['run_id']} ({anchor['variant']}) vs {other['run_id']} ({other['variant']})"
                )
            other_triplets = other["_prediction_triplets"]
            if anchor_triplets is not None and other_triplets is not None:
                if len(anchor_triplets) != len(other_triplets) or any(
                    a[0] != b[0]
                    or abs(a[1] - b[1]) > TIME_TOLERANCE
                    or abs(a[2] - b[2]) > TIME_TOLERANCE
                    for a, b in zip(anchor_triplets, other_triplets)
                ):
                    raise ValueError(
                        f"Prediction CSV timestamps/targets differ in {quadrant}: "
                        f"{anchor['run_id']} vs {other['run_id']}"
                    )
            elif anchor_triplets is None and other_triplets is not None:
                anchor_triplets = other_triplets
        quadrant_identities[quadrant] = {
            "quadrant": quadrant,
            "slot_count": len(rows),
            "test_samples": anchor["test_samples"],
            "first_source_segment_idx": anchor_indices[0],
            "last_source_segment_idx": anchor_indices[-1],
            "test_indices_sha256": anchor["test_indices_sha256"],
        }

    by_q_stride: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for row in verified_slots:
        by_q_stride[(str(row["quadrant"]), int(row["stride"]))].append(row)

    budget_audit: list[dict[str, object]] = []
    for (quadrant, stride), rows in sorted(by_q_stride.items()):
        expected_windows = subsampled_endpoint_count(base_windows[quadrant], stride)
        neural_rows = [r for r in rows if r["family"] == "neural"]
        periodic_grnn_rows = [r for r in rows if r["variant"] == "GRNN_periodic_blocked"]
        legacy_grnn_rows = [r for r in rows if r["variant"] == "GRNN_legacy"]

        for nrow in neural_rows:
            if nrow["train_or_ref_windows"] != expected_windows:
                raise ValueError(
                    f"Neural window count mismatch at {quadrant} stride={stride}: "
                    f"{nrow['run_id']} has {nrow['train_or_ref_windows']}, expected {expected_windows}"
                )
        for grow in periodic_grnn_rows:
            if grow["train_or_ref_windows"] != expected_windows:
                raise ValueError(
                    f"Periodic-blocked GRNN window count mismatch at {quadrant} stride={stride}: "
                    f"{grow['run_id']} has {grow['train_or_ref_windows']}, expected {expected_windows}"
                )
            for nrow in neural_rows:
                if grow["train_or_ref_windows"] != nrow["train_or_ref_windows"]:
                    raise ValueError(
                        f"GRNN reference windows ({grow['train_or_ref_windows']}) != neural train windows "
                        f"({nrow['train_or_ref_windows']}) at {quadrant} stride={stride}"
                    )
                if grow["_train_indices"] is not None and nrow["_train_indices"] is not None:
                    if grow["_train_indices"] != nrow["_train_indices"]:
                        raise ValueError(
                            f"GRNN train_indices differ from neural train_indices at {quadrant} stride={stride}: "
                            f"{grow['run_id']} vs {nrow['run_id']}"
                        )
                if grow["_val_indices"] is not None and nrow["_val_indices"] is not None:
                    if grow["_val_indices"] != nrow["_val_indices"]:
                        raise ValueError(
                            f"GRNN val_indices differ from neural val_indices at {quadrant} stride={stride}: "
                            f"{grow['run_id']} vs {nrow['run_id']}"
                        )

        budget_audit.append(
            {
                "quadrant": quadrant,
                "stride": stride,
                "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                "expected_same_budget_windows": expected_windows,
                "neural_slot_count": len(neural_rows),
                "neural_windows": neural_rows[0]["train_or_ref_windows"] if neural_rows else None,
                "periodic_grnn_windows": (
                    periodic_grnn_rows[0]["train_or_ref_windows"] if periodic_grnn_rows else None
                ),
                "legacy_grnn_windows": legacy_grnn_rows[0]["train_or_ref_windows"] if legacy_grnn_rows else None,
                "parity_verified": bool(periodic_grnn_rows and neural_rows),
            }
        )

    return quadrant_identities, budget_audit


def describe_km(values_km: list[float]) -> dict[str, object]:
    if not values_km:
        raise ValueError("Cannot describe empty metric sequence")
    n = len(values_km)
    values_m = [v * 1000.0 for v in values_km]
    mean_km = math.fsum(values_km) / n
    mean_m = math.fsum(values_m) / n
    sd_km = statistics.stdev(values_km) if n > 1 else None
    sd_m = statistics.stdev(values_m) if n > 1 else None
    return {
        "n": n,
        "mean_m": mean_m,
        "sd_m": sd_m,
        "mean_km": mean_km,
        "sd_km": sd_km,
        "values_km": list(values_km),
        "values_m": values_m,
    }


def _difference_stats(
    lhs_by_seed: dict[int, float] | None,
    rhs_by_seed: dict[int, float] | None,
    lhs_stat: dict[str, object],
    rhs_stat: dict[str, object],
) -> dict[str, object]:
    if lhs_by_seed and rhs_by_seed and set(lhs_by_seed) == set(rhs_by_seed):
        seeds = sorted(lhs_by_seed)
        diffs_km = [lhs_by_seed[s] - rhs_by_seed[s] for s in seeds]
        out = describe_km(diffs_km)
        out["paired_seeds"] = seeds
        return out
    diff_km = float(lhs_stat["mean_km"]) - float(rhs_stat["mean_km"])
    return {
        "n": min(int(lhs_stat["n"]), int(rhs_stat["n"])),
        "mean_m": diff_km * 1000.0,
        "sd_m": None,
        "mean_km": diff_km,
        "sd_km": None,
        "paired_seeds": None,
    }


def build_scope_cells(
    verified_slots: list[dict[str, object]],
) -> tuple[
    dict[tuple[str, str, int], dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    grouped: dict[tuple[str, str, int], list[dict[str, object]]] = defaultdict(list)
    for row in verified_slots:
        quadrant = str(row["quadrant"])
        # Q2 cross-carrier RBD diagnostic slots (if any) stay in slot records without
        # polluting canonical SCM Q1-Q4 quadrant cells.
        if quadrant in SCM_QUADRANTS and row["method"] != "SCM":
            continue
        grouped[(quadrant, str(row["variant"]), int(row["stride"]))].append(row)

    scope_map: dict[tuple[str, str, int], dict[str, object]] = {}
    quadrant_rows: list[dict[str, object]] = []

    for (quadrant, variant, stride), rows in sorted(grouped.items()):
        rows_sorted = sorted(rows, key=lambda r: int(r["seed"]))
        seeds = [int(r["seed"]) for r in rows_sorted]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seed in ({quadrant}, {variant}, stride={stride})")
        metrics_bundle: dict[str, dict[str, object]] = {}
        seed_metric_map: dict[str, dict[int, float]] = {}
        for mkey, raw_field in RAW_METRIC_FIELD_BY_KEY.items():
            seq = [float(r[raw_field]) for r in rows_sorted]
            metrics_bundle[mkey] = describe_km(seq)
            seed_metric_map[mkey] = {int(r["seed"]): float(r[raw_field]) for r in rows_sorted}
        first = rows_sorted[0]
        cell = {
            "scope": quadrant,
            "quadrant": quadrant,
            "method": first["method"],
            "network": first["network"],
            "model": first["model"],
            "variant": variant,
            "family": first["family"],
            "grnn_mode": first["grnn_mode"],
            "same_budget_as_neural": first["same_budget_as_neural"],
            "stride": stride,
            "nominal_ratio": STRIDE_RATIO_LABELS[stride],
            "train_or_ref_windows": first["train_or_ref_windows"],
            "expected_same_budget_windows": first["expected_same_budget_windows"],
            "n": len(rows_sorted),
            "seeds": seeds,
            "run_ids": [str(r["run_id"]) for r in rows_sorted],
            "metrics": metrics_bundle,
            "_seed_metrics_km": seed_metric_map,
        }
        scope_map[(quadrant, variant, stride)] = cell
        quadrant_rows.append(cell)

    variants_strides = sorted({(c["variant"], c["stride"]) for c in quadrant_rows})
    equal_weight_rows: list[dict[str, object]] = []
    for scope_name, target_quadrants in (("SCM_Q1_Q4", SCM_QUADRANTS), ("Q1_Q5", QUADRANTS)):
        for variant, stride in variants_strides:
            sub_cells = [scope_map.get((q, variant, stride)) for q in target_quadrants]
            if any(c is None for c in sub_cells):
                continue
            valid_cells = [c for c in sub_cells if c is not None]
            seed_sets = [set(c["seeds"]) for c in valid_cells]
            paired = bool(seed_sets[0]) and all(s == seed_sets[0] for s in seed_sets[1:])
            metrics_bundle = {}
            seed_metric_map = {}
            if paired:
                seeds = sorted(seed_sets[0])
                for mkey in METRIC_KEYS:
                    per_seed_km = [
                        math.fsum(c["_seed_metrics_km"][mkey][s] for c in valid_cells) / len(valid_cells)
                        for s in seeds
                    ]
                    metrics_bundle[mkey] = describe_km(per_seed_km)
                    seed_metric_map[mkey] = dict(zip(seeds, per_seed_km))
                n_val = len(seeds)
                pairing_mode = "paired_by_seed_equal_quadrant_weight"
            else:
                seeds = sorted(set().union(*seed_sets))
                for mkey in METRIC_KEYS:
                    mean_km = math.fsum(float(c["metrics"][mkey]["mean_km"]) for c in valid_cells) / len(valid_cells)
                    metrics_bundle[mkey] = {
                        "n": len(valid_cells),
                        "mean_m": mean_km * 1000.0,
                        "sd_m": None,
                        "mean_km": mean_km,
                        "sd_km": None,
                    }
                    seed_metric_map[mkey] = {}
                n_val = min(int(c["n"]) for c in valid_cells)
                pairing_mode = "unpaired_quadrant_means"
            first = valid_cells[0]
            run_ids = sorted({rid for c in valid_cells for rid in c["run_ids"]})
            eq_cell = {
                "scope": scope_name,
                "quadrants": list(target_quadrants),
                "method": "SCM" if scope_name == "SCM_Q1_Q4" else "SCM+RBD",
                "network": first["network"],
                "variant": variant,
                "family": first["family"],
                "grnn_mode": first["grnn_mode"],
                "same_budget_as_neural": first["same_budget_as_neural"],
                "stride": stride,
                "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                "train_or_ref_windows": None,
                "expected_same_budget_windows": None,
                "n": n_val,
                "seeds": seeds,
                "pairing_mode": pairing_mode,
                "run_ids": run_ids,
                "metrics": metrics_bundle,
                "_seed_metrics_km": seed_metric_map,
            }
            scope_map[(scope_name, variant, stride)] = eq_cell
            equal_weight_rows.append(eq_cell)

    return scope_map, quadrant_rows, equal_weight_rows


def build_table_a(scope_map: dict[tuple[str, str, int], dict[str, object]]) -> dict[str, object]:
    scopes_out: dict[str, object] = {}
    for scope in ALL_SCOPES:
        rows: list[dict[str, object]] = []
        cell_lookup: dict[tuple[int, object], dict[str, object]] = {}
        for variant, label, ld_flag, cl_flag in TABLE_A_SPECS:
            cell = scope_map.get((scope, variant, 1))
            if cell is None:
                continue
            row = {
                "scope": scope,
                "variant": variant,
                "label": label,
                "ld": ld_flag,
                "cl": cl_flag,
                "n": cell["n"],
                "seeds": cell["seeds"],
                "run_ids": cell["run_ids"],
                "metrics": cell["metrics"],
            }
            rows.append(row)
            cell_lookup[(ld_flag, cl_flag)] = cell
        if not rows:
            continue

        effects: dict[str, object] = {}
        core_keys = ((0, 0), (0, 1), (1, 0), (1, 1))
        if all(k in cell_lookup for k in core_keys):
            c00, c01, c10, c11 = (cell_lookup[k] for k in core_keys)
            seed_sets = [set(c["seeds"]) for c in (c00, c01, c10, c11)]
            paired = bool(seed_sets[0]) and all(s == seed_sets[0] for s in seed_sets[1:])
            seeds = sorted(seed_sets[0]) if paired else []
            for mkey in METRIC_KEYS:
                if paired and all(c["_seed_metrics_km"].get(mkey) for c in (c00, c01, c10, c11)):
                    s00 = c00["_seed_metrics_km"][mkey]
                    s01 = c01["_seed_metrics_km"][mkey]
                    s10 = c10["_seed_metrics_km"][mkey]
                    s11 = c11["_seed_metrics_km"][mkey]
                    delta_ld = describe_km([0.5 * ((s10[s] - s00[s]) + (s11[s] - s01[s])) for s in seeds])
                    delta_cl = describe_km([0.5 * ((s01[s] - s00[s]) + (s11[s] - s10[s])) for s in seeds])
                    interaction = describe_km([(s11[s] - s10[s]) - (s01[s] - s00[s]) for s in seeds])
                    ld_cl0 = describe_km([s10[s] - s00[s] for s in seeds])
                    ld_cl1 = describe_km([s11[s] - s01[s] for s in seeds])
                    cl_ld0 = describe_km([s01[s] - s00[s] for s in seeds])
                    cl_ld1 = describe_km([s11[s] - s10[s] for s in seeds])
                else:
                    m00 = float(c00["metrics"][mkey]["mean_km"])
                    m01 = float(c01["metrics"][mkey]["mean_km"])
                    m10 = float(c10["metrics"][mkey]["mean_km"])
                    m11 = float(c11["metrics"][mkey]["mean_km"])

                    def _scalar(val_km: float) -> dict[str, object]:
                        return {
                            "n": 1,
                            "mean_m": val_km * 1000.0,
                            "sd_m": None,
                            "mean_km": val_km,
                            "sd_km": None,
                        }

                    delta_ld = _scalar(0.5 * ((m10 - m00) + (m11 - m01)))
                    delta_cl = _scalar(0.5 * ((m01 - m00) + (m11 - m10)))
                    interaction = _scalar((m11 - m10) - (m01 - m00))
                    ld_cl0 = _scalar(m10 - m00)
                    ld_cl1 = _scalar(m11 - m01)
                    cl_ld0 = _scalar(m01 - m00)
                    cl_ld1 = _scalar(m11 - m10)
                metric_effects: dict[str, object] = {
                    "delta_ld": delta_ld,
                    "delta_cl": delta_cl,
                    "interaction": interaction,
                    "simple_ld_at_cl0": ld_cl0,
                    "simple_ld_at_cl1": ld_cl1,
                    "simple_cl_at_ld0": cl_ld0,
                    "simple_cl_at_ld1": cl_ld1,
                }
                if (0, "hist_0.25") in cell_lookup:
                    chist = cell_lookup[(0, "hist_0.25")]
                    metric_effects["cl020_minus_hist_cl025"] = _difference_stats(
                        c01["_seed_metrics_km"].get(mkey),
                        chist["_seed_metrics_km"].get(mkey),
                        c01["metrics"][mkey],
                        chist["metrics"][mkey],
                    )
                effects[mkey] = metric_effects

        scopes_out[scope] = {
            "scope": scope,
            "rows": rows,
            "factorial_complete": all(k in cell_lookup for k in core_keys),
            "effects": effects,
        }
    return {
        "definition": (
            "Equal-weight 2x2 factorial ablation (+-LD x +-CL@0.20) at stride=1; "
            "delta_LD = 0.5*((M10-M00)+(M11-M01)), delta_CL = 0.5*((M01-M00)+(M11-M10)), "
            "interaction I = (M11-M10)-(M01-M00)."
        ),
        "scopes": scopes_out,
    }


def build_table_b(scope_map: dict[tuple[str, str, int], dict[str, object]]) -> dict[str, object]:
    scopes_out: dict[str, object] = {}
    for scope in ALL_SCOPES:
        full_cell = scope_map.get((scope, "complex_FreqConformer_LD", 1))
        rows: list[dict[str, object]] = []
        for variant, label in TABLE_B_SPECS:
            cell = scope_map.get((scope, variant, 1))
            if cell is None:
                continue
            delta_mae = None
            delta_rmse = None
            if full_cell is not None:
                delta_mae = _difference_stats(
                    cell["_seed_metrics_km"].get("mae"),
                    full_cell["_seed_metrics_km"].get("mae"),
                    cell["metrics"]["mae"],
                    full_cell["metrics"]["mae"],
                )
                delta_rmse = _difference_stats(
                    cell["_seed_metrics_km"].get("rmse"),
                    full_cell["_seed_metrics_km"].get("rmse"),
                    cell["metrics"]["rmse"],
                    full_cell["metrics"]["rmse"],
                )
            rows.append(
                {
                    "scope": scope,
                    "variant": variant,
                    "label": label,
                    "n": cell["n"],
                    "seeds": cell["seeds"],
                    "run_ids": cell["run_ids"],
                    "metrics": cell["metrics"],
                    "delta_mae_vs_full": delta_mae,
                    "delta_rmse_vs_full": delta_rmse,
                }
            )
        if rows:
            scopes_out[scope] = {
                "scope": scope,
                "full_model_present": full_cell is not None,
                "rows": rows,
            }
    return {
        "definition": (
            "Leave-One-Out component ablation on complex_FreqConformer_LD at stride=1; "
            "delta_MAE = MAE(variant) - MAE(full complex_FreqConformer_LD), where positive "
            "values indicate error increase when removing that component."
        ),
        "scopes": scopes_out,
    }


def build_table_c(
    scope_map: dict[tuple[str, str, int], dict[str, object]],
    budget_audit: list[dict[str, object]],
) -> dict[str, object]:
    excluded_variants = {
        "mtcl_Net_cl020",
        "wo_StriationConformer",
        "wo_ContrastCal",
        "wo_HybridReadout",
    }
    preferred_order = [
        "GRNN_periodic_blocked",
        "GRNN_legacy",
        "complex_FreqConformer_LD",
        "complex_FreqResNet_LD_MTCL",
        "complex_FreqResNet_LD",
        "complex_FreqResNet",
        "mtcl_Net_cl025",
        "aca_ResConformer",
        "niu_Classifier",
        "complex_CNN",
    ]
    all_variants = sorted(
        {
            variant
            for (_, variant, _) in scope_map
            if variant not in excluded_variants
            and scope_map.get(next(k for k in scope_map if k[1] == variant))["family"] in {"grnn", "neural"}
        },
        key=lambda v: (preferred_order.index(v) if v in preferred_order else len(preferred_order), v),
    )

    rows: list[dict[str, object]] = []
    for scope in ALL_SCOPES:
        for variant in all_variants:
            base_100 = scope_map.get((scope, variant, 1))
            for stride in VALID_STRIDES:
                cell = scope_map.get((scope, variant, stride))
                if cell is None:
                    continue
                periodic_grnn = scope_map.get((scope, "GRNN_periodic_blocked", stride))
                legacy_grnn = scope_map.get((scope, "GRNN_legacy", stride))
                delta_vs_100 = None
                if base_100 is not None:
                    delta_vs_100 = _difference_stats(
                        cell["_seed_metrics_km"].get("mae"),
                        base_100["_seed_metrics_km"].get("mae"),
                        cell["metrics"]["mae"],
                        base_100["metrics"]["mae"],
                    )
                delta_vs_periodic = None
                if periodic_grnn is not None:
                    delta_vs_periodic = _difference_stats(
                        cell["_seed_metrics_km"].get("mae"),
                        periodic_grnn["_seed_metrics_km"].get("mae"),
                        cell["metrics"]["mae"],
                        periodic_grnn["metrics"]["mae"],
                    )
                periodic_minus_legacy = None
                if variant == "GRNN_periodic_blocked" and legacy_grnn is not None:
                    periodic_minus_legacy = _difference_stats(
                        cell["_seed_metrics_km"].get("mae"),
                        legacy_grnn["_seed_metrics_km"].get("mae"),
                        cell["metrics"]["mae"],
                        legacy_grnn["metrics"]["mae"],
                    )
                rows.append(
                    {
                        "scope": scope,
                        "method": cell["method"],
                        "variant": variant,
                        "family": cell["family"],
                        "grnn_mode": cell["grnn_mode"],
                        "same_budget_as_neural": cell["same_budget_as_neural"],
                        "stride": stride,
                        "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                        "actual_windows": cell["train_or_ref_windows"],
                        "expected_same_budget_windows": cell["expected_same_budget_windows"],
                        "n": cell["n"],
                        "seeds": cell["seeds"],
                        "run_ids": cell["run_ids"],
                        "metrics": cell["metrics"],
                        "delta_mae_vs_100pct": delta_vs_100,
                        "delta_mae_vs_periodic_grnn": delta_vs_periodic,
                        "periodic_minus_legacy_mae": periodic_minus_legacy,
                    }
                )

    return {
        "definition": (
            "Same-index periodic_blocked GRNN small-sample degradation across 100%/50%/25%/12.5% "
            "(stride=1/2/4/8), contrasted against non-same-budget legacy CV GRNN and same-budget "
            "project neural networks."
        ),
        "window_budget_audit": budget_audit,
        "rows": rows,
    }


def _strip_private(obj: object) -> object:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def format_stat_m(stat: dict[str, object] | None, *, signed: bool = False) -> str:
    if stat is None:
        return "—"
    mean_m = float(stat["mean_m"])
    sd_m = stat.get("sd_m")
    mean_str = f"{mean_m:+.2f}" if signed else f"{mean_m:.2f}"
    if sd_m is None:
        return mean_str
    return f"{mean_str} ± {float(sd_m):.2f}"


def render_summary_markdown(payload: dict[str, object]) -> str:
    lines: list[str] = [
        "# 专题 03 补充消融与同预算小样本复核汇总",
        "",
        f"- 状态：`{payload['status']}`；实验包：`{payload['pack']}`；已核验槽位数：`{len(payload['slots'])}`",
        "- 统计口径：距离误差统一换算为 `m`（`summary.json` 同时保留原始 `km` 浮点）；多种子报告 `mean ± sample_sd`（`ddof=1`），`n=1` 不估计标准差。",
        "- 测试集对齐：同一象限（`Q1`–`Q5`）内全部参评模型的 `source_segment_indices` 逐窗严格一致。",
        "",
        "## 1. 表 A：严格等权 `2×2` 因素消融（`±LD × ±CL@0.20`）与历史对照",
        "",
        r"主效应定义：$\Delta_{\text{LD}} = \frac{1}{2}[(M_{10}-M_{00}) + (M_{11}-M_{01})]$，$\Delta_{\text{CL}} = \frac{1}{2}[(M_{01}-M_{00}) + (M_{11}-M_{10})]$，交互项 $I = (M_{11}-M_{10}) - (M_{01}-M_{00})$。",
        "",
    ]

    table_a = payload["table_a_factorial"]["scopes"]
    if table_a:
        lines.extend(
            [
                "### 1.1 跨象限 MAE 概览（单位：`m`）",
                "",
                "| 因素槽位 | Q1 | Q2 | Q3 | Q4 | SCM Q1–Q4 均 MAE | Q5 (RBD) | Q1–Q5 均 MAE |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for variant, label, _, _ in TABLE_A_SPECS:
            cells = []
            present_any = False
            for sc in ("Q1", "Q2", "Q3", "Q4", "SCM_Q1_Q4", "Q5", "Q1_Q5"):
                sc_block = table_a.get(sc, {})
                matched = next((r for r in sc_block.get("rows", []) if r["variant"] == variant), None)
                if matched is not None:
                    present_any = True
                    cells.append(format_stat_m(matched["metrics"]["mae"]))
                else:
                    cells.append("—")
            if present_any:
                lines.append(f"| `{label}` | " + " | ".join(cells) + " |")
        for eff_key, eff_label in (
            ("delta_ld", "Δ_LD (主效应)"),
            ("delta_cl", "Δ_CL@0.20 (主效应)"),
            ("interaction", "I (二因素交互项)"),
        ):
            eff_cells = []
            eff_any = False
            for sc in ("Q1", "Q2", "Q3", "Q4", "SCM_Q1_Q4", "Q5", "Q1_Q5"):
                eff_stat = table_a.get(sc, {}).get("effects", {}).get("mae", {}).get(eff_key)
                if eff_stat is not None:
                    eff_any = True
                    eff_cells.append(format_stat_m(eff_stat, signed=True))
                else:
                    eff_cells.append("—")
            if eff_any:
                lines.append(f"| **{eff_label}** | " + " | ".join(eff_cells) + " |")
        lines.append("")

        lines.extend(
            [
                "### 1.2 逐范围全五项指标与交互效应明细（单位：`m`）",
                "",
                "| 范围 | 槽位 / 效应 | n | MAE | RMSE | Debiased RMSE | Bias | P95 |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sc in ALL_SCOPES:
            sc_block = table_a.get(sc)
            if not sc_block:
                continue
            for r in sc_block["rows"]:
                m = r["metrics"]
                lines.append(
                    f"| {sc} | `{r['label']}` | {r['n']} | "
                    f"{format_stat_m(m['mae'])} | {format_stat_m(m['rmse'])} | "
                    f"{format_stat_m(m['debiased_rmse'])} | {format_stat_m(m['bias'], signed=True)} | "
                    f"{format_stat_m(m['p95_abs'])} |"
                )
            eff = sc_block.get("effects", {})
            for eff_key, eff_label in (
                ("delta_ld", "Δ_LD"),
                ("delta_cl", "Δ_CL@0.20"),
                ("interaction", "Interaction I"),
            ):
                if "mae" in eff and eff_key in eff["mae"]:
                    n_eff = eff["mae"][eff_key]["n"]
                    lines.append(
                        f"| {sc} | **{eff_label}** | {n_eff} | "
                        f"{format_stat_m(eff['mae'][eff_key], signed=True)} | "
                        f"{format_stat_m(eff['rmse'][eff_key], signed=True)} | "
                        f"{format_stat_m(eff['debiased_rmse'][eff_key], signed=True)} | "
                        f"{format_stat_m(eff['bias'][eff_key], signed=True)} | "
                        f"{format_stat_m(eff['p95_abs'][eff_key], signed=True)} |"
                    )
        lines.append("")
    else:
        lines.extend(["*当前台账未包含表 A 相关槽位。*", ""])

    lines.extend(
        [
            "## 2. 表 B：`complex_FreqConformer_LD` 逐组件 Leave-One-Out 消融",
            "",
            r"$\Delta\text{MAE} = \text{MAE}(\text{variant}) - \text{MAE}(\text{Full})$，正值表示去掉该组件后误差升高（即该组件的净贡献）。",
            "",
        ]
    )
    table_b = payload["table_b_conformer_loo"]["scopes"]
    if table_b:
        lines.extend(
            [
                "| 消融配置 | Q1 MAE | Q2 MAE | Q3 MAE | Q4 MAE | SCM Q1–Q4 均 MAE | SCM Q1–Q4 均 RMSE | Q5 MAE | Q1–Q5 均 MAE | Q1–Q5 ΔMAE |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for variant, label in TABLE_B_SPECS:
            present_any = False

            def _cell_b(sc: str, metric_name: str = "mae", *, delta: bool = False) -> str:
                nonlocal present_any
                row_b = next((r for r in table_b.get(sc, {}).get("rows", []) if r["variant"] == variant), None)
                if row_b is None:
                    return "—"
                present_any = True
                if delta:
                    return format_stat_m(row_b.get("delta_mae_vs_full"), signed=True)
                return format_stat_m(row_b["metrics"][metric_name])

            row_vals = [
                _cell_b("Q1"),
                _cell_b("Q2"),
                _cell_b("Q3"),
                _cell_b("Q4"),
                _cell_b("SCM_Q1_Q4", "mae"),
                _cell_b("SCM_Q1_Q4", "rmse"),
                _cell_b("Q5"),
                _cell_b("Q1_Q5", "mae"),
                _cell_b("Q1_Q5", delta=True),
            ]
            if present_any:
                lines.append(f"| `{label}` | " + " | ".join(row_vals) + " |")
        lines.extend(
            [
                "",
                "### 2.1 逐象限 ΔMAE 明细（相对完整 `complex_FreqConformer_LD`，单位：`m`）",
                "",
                "| 范围 | 消融配置 | n | MAE | RMSE | ΔMAE vs Full | ΔRMSE vs Full |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for sc in ALL_SCOPES:
            sc_block = table_b.get(sc)
            if not sc_block:
                continue
            for r in sc_block["rows"]:
                lines.append(
                    f"| {sc} | `{r['label']}` | {r['n']} | "
                    f"{format_stat_m(r['metrics']['mae'])} | {format_stat_m(r['metrics']['rmse'])} | "
                    f"{format_stat_m(r['delta_mae_vs_full'], signed=True)} | "
                    f"{format_stat_m(r['delta_rmse_vs_full'], signed=True)} |"
                )
        lines.append("")
    else:
        lines.extend(["*当前台账未包含表 B 相关槽位。*", ""])

    lines.extend(
        [
            "## 3. 表 C 概览：同索引 `periodic_blocked GRNN` 小样本退化",
            "",
            "完整分档与窗口数核验表见同目录 `grnn_small_sample.md` 与 `grnn_small_sample.csv`。",
            "",
        ]
    )
    return "\n".join(lines)


def render_grnn_markdown(table_c: dict[str, object]) -> str:
    lines: list[str] = [
        "# 表 C：同索引 `periodic_blocked GRNN` 小样本退化与窗口预算核验",
        "",
        "- `GRNN_periodic_blocked` 与神经网络共享完全相同的 `periodic_blocked` 训练/验证隔离带与保端点抽稀步长（`stride = 1, 2, 4, 8`）。",
        "- `GRNN_legacy` 为历史全参考集随机 CV 基线（未扣除验证与隔离带，非同预算），仅列作历史对照。",
        "",
        "## 1. 各象限各档位实际参考库窗数与神经训练窗数核验表",
        "",
        "| 象限 | 比例 (`stride`) | 预期同预算窗数 | 神经网络实际训练窗数 | `periodic_blocked GRNN` 参考窗数 | 历史 `legacy GRNN` 参考窗数 | 同预算逐档一致 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for item in table_c["window_budget_audit"]:
        lines.append(
            f"| {item['quadrant']} | {item['nominal_ratio']} (`s={item['stride']}`) | "
            f"{item['expected_same_budget_windows']} | "
            f"{item['neural_windows'] if item['neural_windows'] is not None else '—'} | "
            f"{item['periodic_grnn_windows'] if item['periodic_grnn_windows'] is not None else '—'} | "
            f"{item['legacy_grnn_windows'] if item['legacy_grnn_windows'] is not None else '—'} | "
            f"{'PASS' if item['parity_verified'] else 'SINGLE_FAMILY_CHECKED'} |"
        )
    lines.extend(
        [
            "",
            "## 2. 小样本退化与同预算对照表（MAE，单位：`m`）",
            "",
            "| 范围 | 模型槽位 | 同预算 | `100%` (`s=1`) | `50%` (`s=2`) | `25%` (`s=4`) | `12.5%` (`s=8`) | `25% vs 100%` ΔMAE | `12.5% vs 100%` ΔMAE |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    by_scope_var: dict[tuple[str, str], dict[int, dict[str, object]]] = defaultdict(dict)
    ordered_pairs: list[tuple[str, str]] = []
    for row in table_c["rows"]:
        key = (str(row["scope"]), str(row["variant"]))
        if key not in by_scope_var:
            ordered_pairs.append(key)
        by_scope_var[key][int(row["stride"])] = row

    for scope, variant in ordered_pairs:
        stride_map = by_scope_var[(scope, variant)]
        sample_row = next(iter(stride_map.values()))
        same_flag = "是" if sample_row["same_budget_as_neural"] else "否 (legacy)"
        c1 = format_stat_m(stride_map[1]["metrics"]["mae"]) if 1 in stride_map else "—"
        c2 = format_stat_m(stride_map[2]["metrics"]["mae"]) if 2 in stride_map else "—"
        c4 = format_stat_m(stride_map[4]["metrics"]["mae"]) if 4 in stride_map else "—"
        c8 = format_stat_m(stride_map[8]["metrics"]["mae"]) if 8 in stride_map else "—"
        d4 = format_stat_m(stride_map[4]["delta_mae_vs_100pct"], signed=True) if 4 in stride_map else "—"
        d8 = format_stat_m(stride_map[8]["delta_mae_vs_100pct"], signed=True) if 8 in stride_map else "—"
        lines.append(f"| {scope} | `{variant}` | {same_flag} | {c1} | {c2} | {c4} | {c8} | {d4} | {d8} |")
    lines.append("")
    return "\n".join(lines)


def _flatten_summary_csv_rows(
    quadrant_rows: list[dict[str, object]],
    equal_weight_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "scope",
        "method",
        "network",
        "variant",
        "family",
        "grnn_mode",
        "same_budget_as_neural",
        "stride",
        "nominal_ratio",
        "train_or_ref_windows",
        "n",
        "seeds",
        "mae_m_mean",
        "mae_m_sd",
        "rmse_m_mean",
        "rmse_m_sd",
        "debiased_rmse_m_mean",
        "debiased_rmse_m_sd",
        "bias_m_mean",
        "bias_m_sd",
        "p95_abs_m_mean",
        "p95_abs_m_sd",
        "run_ids",
    ]
    out: list[dict[str, object]] = []
    for cell in [*quadrant_rows, *equal_weight_rows]:
        flat: dict[str, object] = {
            "scope": cell["scope"],
            "method": cell["method"],
            "network": cell["network"],
            "variant": cell["variant"],
            "family": cell["family"],
            "grnn_mode": cell["grnn_mode"],
            "same_budget_as_neural": cell["same_budget_as_neural"],
            "stride": cell["stride"],
            "nominal_ratio": cell["nominal_ratio"],
            "train_or_ref_windows": cell["train_or_ref_windows"],
            "n": cell["n"],
            "seeds": cell["seeds"],
            "run_ids": cell["run_ids"],
        }
        for mkey in METRIC_KEYS:
            stat = cell["metrics"][mkey]
            flat[f"{mkey}_m_mean"] = stat["mean_m"]
            flat[f"{mkey}_m_sd"] = stat["sd_m"]
        out.append(flat)
    return out, columns


def _flatten_grnn_csv_rows(table_c: dict[str, object]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "scope",
        "method",
        "variant",
        "family",
        "grnn_mode",
        "same_budget_as_neural",
        "stride",
        "nominal_ratio",
        "actual_windows",
        "expected_same_budget_windows",
        "n",
        "mae_m_mean",
        "mae_m_sd",
        "rmse_m_mean",
        "rmse_m_sd",
        "debiased_rmse_m_mean",
        "bias_m_mean",
        "p95_abs_m_mean",
        "delta_mae_vs_100pct_m",
        "delta_mae_vs_periodic_grnn_m",
        "periodic_minus_legacy_mae_m",
        "run_ids",
    ]
    out: list[dict[str, object]] = []
    for row in table_c["rows"]:
        m = row["metrics"]
        d100 = row["delta_mae_vs_100pct"]
        dp = row["delta_mae_vs_periodic_grnn"]
        dpl = row["periodic_minus_legacy_mae"]
        out.append(
            {
                "scope": row["scope"],
                "method": row["method"],
                "variant": row["variant"],
                "family": row["family"],
                "grnn_mode": row["grnn_mode"],
                "same_budget_as_neural": row["same_budget_as_neural"],
                "stride": row["stride"],
                "nominal_ratio": row["nominal_ratio"],
                "actual_windows": row["actual_windows"],
                "expected_same_budget_windows": row["expected_same_budget_windows"],
                "n": row["n"],
                "mae_m_mean": m["mae"]["mean_m"],
                "mae_m_sd": m["mae"]["sd_m"],
                "rmse_m_mean": m["rmse"]["mean_m"],
                "rmse_m_sd": m["rmse"]["sd_m"],
                "debiased_rmse_m_mean": m["debiased_rmse"]["mean_m"],
                "bias_m_mean": m["bias"]["mean_m"],
                "p95_abs_m_mean": m["p95_abs"]["mean_m"],
                "delta_mae_vs_100pct_m": d100["mean_m"] if d100 else None,
                "delta_mae_vs_periodic_grnn_m": dp["mean_m"] if dp else None,
                "periodic_minus_legacy_mae_m": dpl["mean_m"] if dpl else None,
                "run_ids": row["run_ids"],
            }
        )
    return out, columns


def summarize_topic03(
    ledger_path: Path,
    output_dir: Path,
    *,
    project_root: Path = PROJECT,
) -> int:
    resolved_project = project_root.resolve()
    data_root = (resolved_project / "output" / "data").resolve()
    output = output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    existing = [name for name in OUTPUT_FILENAMES if (output / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing summary artifacts in {output}: {existing}")

    sources: dict[str, dict] = {}
    errors: list[dict[str, object]] = []
    ledger_raw: object = None
    normalized_slots: list[dict[str, object]] = []
    base_windows = dict(CANONICAL_BASE_TRAIN_WINDOWS)

    try:
        ledger_raw = read_evidence_json(ledger_path, sources)
        normalized_slots, base_windows = validate_ledger(ledger_raw)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        errors.append({"scope": "ledger", "error": f"{type(exc).__name__}: {exc}"})

    verified_slots: list[dict[str, object]] = []
    if not errors:
        if not data_root.is_dir():
            errors.append({"scope": "data_root", "error": f"Missing output/data directory: {data_root}"})
        else:
            for slot in normalized_slots:
                try:
                    verified_slots.append(verify_slot(slot, data_root, base_windows, sources))
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    errors.append({"scope": "slot", "slot": slot, "error": f"{type(exc).__name__}: {exc}"})

    quadrant_identities: dict[str, dict[str, object]] = {}
    budget_audit: list[dict[str, object]] = []
    if not errors:
        try:
            quadrant_identities, budget_audit = verify_cross_slot_consistency(verified_slots, base_windows)
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({"scope": "cross_slot_consistency", "error": f"{type(exc).__name__}: {exc}"})

    status = "FAIL" if errors else "PASS"
    diagnostics_payload = {
        "schema_version": 1,
        "status": status,
        "pack": DEFAULT_PACK,
        "project_root": str(resolved_project),
        "data_root": str(data_root),
        "expected_slots": len(normalized_slots),
        "verified_slots": len(verified_slots),
        "quadrant_test_identities": quadrant_identities,
        "window_budget_audit": budget_audit,
        "errors": errors,
        "sources": list(sources.values()),
    }
    write_json(output / "diagnostics.json", diagnostics_payload)
    if errors:
        print(
            f"FAIL: {len(errors)} diagnostic error(s); see {output / 'diagnostics.json'}",
            file=sys.stderr,
        )
        return 1

    scope_map, quadrant_rows, equal_weight_rows = build_scope_cells(verified_slots)
    table_a = build_table_a(scope_map)
    table_b = build_table_b(scope_map)
    table_c = build_table_c(scope_map, budget_audit)

    clean_payload = _strip_private(
        {
            "schema_version": 1,
            "status": "PASS",
            "pack": DEFAULT_PACK,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "script_sha256": sha256_bytes(Path(__file__).resolve().read_bytes()),
            "units": {
                "display": "m",
                "raw_retained": "km",
                "sd_definition": "sample standard deviation across seeds (ddof=1); null when n=1",
            },
            "ledger": ledger_raw,
            "quadrant_test_identities": quadrant_identities,
            "slots": verified_slots,
            "quadrant_summary": quadrant_rows,
            "equal_weight_summary": equal_weight_rows,
            "table_a_factorial": table_a,
            "table_b_conformer_loo": table_b,
            "table_c_grnn_small_sample": table_c,
            "sources": list(sources.values()),
        }
    )
    assert isinstance(clean_payload, dict)

    write_json(output / "summary.json", clean_payload)
    sum_csv_rows, sum_csv_cols = _flatten_summary_csv_rows(quadrant_rows, equal_weight_rows)
    write_csv(output / "summary.csv", sum_csv_rows, sum_csv_cols)
    (output / "summary.md").write_text(render_summary_markdown(clean_payload), encoding="utf-8")

    grnn_csv_rows, grnn_csv_cols = _flatten_grnn_csv_rows(clean_payload["table_c_grnn_small_sample"])
    write_csv(output / "grnn_small_sample.csv", grnn_csv_rows, grnn_csv_cols)
    (output / "grnn_small_sample.md").write_text(
        render_grnn_markdown(clean_payload["table_c_grnn_small_sample"]),
        encoding="utf-8",
    )

    print(f"PASS: verified {len(verified_slots)} Topic 03 slot(s) -> {output}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--ledger", type=Path, required=True, help="Path to explicit Topic 03 JSON ledger")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for structured summary outputs")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT,
        help="Repository root containing output/data/<run_id> (default: project root)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return summarize_topic03(args.ledger, args.output_dir, project_root=args.project_root)


if __name__ == "__main__":
    raise SystemExit(main())
