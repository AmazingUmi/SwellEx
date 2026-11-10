"""Stdlib-only Topic 04 few-shot audio-adapted delivery auditor and summarizer.

Validates an explicit JSON ledger of local ``output/data/<run_id>`` slots without
importing numerical or neural-training libraries, verifies intra-quadrant test
window identity, range-zone (Near/Mid/Far) partitioning, neural/GRNN window-budget
parity, epoch/batch-size contracts, and ``audio_ProtoKernelNet`` Leave-One-Out
ablation flags, and emits structured Topic 04 artifacts:

- ``summary.json``
- ``main_matrix.csv``, ``main_matrix.md``
- ``proto_ablation.csv``, ``proto_ablation.md`` (when LOO ablation slots are present)
- ``batch_sensitivity.csv``, ``batch_sensitivity.md`` (when ``batch_size=16`` slots are present)
- ``diagnostics.json``

CLI::

    python3 -B scripts/remote_workflow/topic04_audio_summary.py \\
        --ledger PATH --output-dir PATH [--project-root PATH]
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

from scripts.network_training.catalog import (
    ARCHITECTURES,
    TOPIC04_NEURAL_MODELS,
    architecture_family,
    resolve_selection,
)
from scripts.remote_workflow.config import subsampled_endpoint_count
from scripts.remote_workflow.metrics_contract import (
    PredictionRow,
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
STRIDE_LOG2 = {1: 0.0, 2: 1.0, 4: 2.0, 8: 3.0}
VALID_NEURAL_BATCH_SIZES = (64, 16)
MAIN_NEURAL_BATCH_SIZE = 64
SENSITIVITY_NEURAL_BATCH_SIZE = 16
CANONICAL_EPOCHS = 100

CANONICAL_BASE_TRAIN_WINDOWS = {
    "Q1": 640,
    "Q2": 560,
    "Q3": 560,
    "Q4": 480,
    "Q5": 640,
}
CANONICAL_TEST_WINDOWS = {
    "Q1": 700,
    "Q2": 800,
    "Q3": 700,
    "Q4": 800,
    "Q5": 700,
}

NEAR_UPPER_KM = 1.15
FAR_LOWER_KM = 1.65

METRIC_KEYS = (
    "mae",
    "rmse",
    "debiased_rmse",
    "bias",
    "p95_abs",
    "near_mae",
    "mid_mae",
    "far_mae",
)
REPORT_METRIC_FIELD_BY_KEY = {
    "mae": "mae_km",
    "rmse": "rmse_km",
    "debiased_rmse": "debiased_rmse_km",
    "bias": "bias_km",
    "p95_abs": "p95_abs_km",
}
SLOT_KM_FIELD_BY_KEY = {
    "mae": "mae_km",
    "rmse": "rmse_km",
    "debiased_rmse": "debiased_rmse_km",
    "bias": "bias_km",
    "p95_abs": "p95_abs_km",
    "near_mae": "near_mae_km",
    "mid_mae": "mid_mae_km",
    "far_mae": "far_mae_km",
}
NONNEGATIVE_METRIC_KEYS = {
    "mae",
    "rmse",
    "debiased_rmse",
    "p95_abs",
    "near_mae",
    "mid_mae",
    "far_mae",
}
LFD_ALGORITHM_VERSION = "song2024_eq3_5_11_pressure_gl8_operators_v2"

ALL_OUTPUT_FILENAMES = (
    "summary.json",
    "main_matrix.csv",
    "main_matrix.md",
    "proto_ablation.csv",
    "proto_ablation.md",
    "batch_sensitivity.csv",
    "batch_sensitivity.md",
    "diagnostics.json",
)

PROTO_ABLATION_SPECS = (
    ("audio_ProtoKernelNet", "Full: audio_ProtoKernelNet"),
    ("wo_bc_backbone", "w/o BCBackbone (proto_bc_backbone=false)"),
    ("wo_filter_mix", "w/o FilterMix (proto_filter_mix=false)"),
    ("wo_rnc_loss", "w/o RnCLoss (proto_rnc_loss=false)"),
    ("wo_local_residual", "w/o LocalResidual (proto_local_residual=false)"),
)
PROTO_ABLATION_ONLY_VARIANTS = {
    "wo_bc_backbone",
    "wo_filter_mix",
    "wo_rnc_loss",
    "wo_local_residual",
}
TOPIC03_ABLATION_ONLY_VARIANTS = {
    "mtcl_Net_cl020",
    "wo_StriationConformer",
    "wo_ContrastCal",
    "wo_HybridReadout",
}
ABLATION_ONLY_VARIANTS = PROTO_ABLATION_ONLY_VARIANTS | TOPIC03_ABLATION_ONLY_VARIANTS

PROTO_VARIANT_FLAGS: dict[str, tuple[bool, bool, bool, bool]] = {
    "audio_ProtoKernelNet": (True, True, True, True),
    "wo_bc_backbone": (False, True, True, True),
    "wo_filter_mix": (True, False, True, True),
    "wo_rnc_loss": (True, True, False, True),
    "wo_local_residual": (True, True, True, False),
}

PREFERRED_MAIN_VARIANT_ORDER = (
    "audio_ProtoKernelNet",
    "audio_FilterMixNet",
    "audio_BCSubSpecNet",
    "audio_SpecMAENet",
    "complex_FreqConformer_LD",
    "complex_FreqResNet_LD_MTCL",
    "complex_FreqResNet_LD",
    "complex_FreqResNet",
    "aca_ResConformer",
    "mtcl_Net_cl025",
    "niu_Classifier",
    "complex_CNN",
    "ResNet18",
    "ResNet50",
    "GRNN_periodic_blocked",
    "GRNN_legacy",
    "LFDMFP",
    "Bartlett_MFP",
)

PREFERRED_BATCH_SENSITIVITY_ORDER = (
    "complex_FreqResNet",
    "complex_FreqConformer_LD",
    "audio_ProtoKernelNet",
)

VARIANT_ALIASES: dict[str, tuple[str, str]] = {
    # Topic 04 models & audio_ProtoKernelNet LOO ablations
    "audio_FilterMixNet": ("audio_FilterMixNet", "audio_FilterMixNet"),
    "audio_BCSubSpecNet": ("audio_BCSubSpecNet", "audio_BCSubSpecNet"),
    "audio_SpecMAENet": ("audio_SpecMAENet", "audio_SpecMAENet"),
    "audio_ProtoKernelNet": ("audio_ProtoKernelNet", "audio_ProtoKernelNet"),
    "full_audio_ProtoKernelNet": ("audio_ProtoKernelNet", "audio_ProtoKernelNet"),
    "wo_bc_backbone": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "w/o BCBackbone": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "w/o bc_backbone": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "no_bc_backbone": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "proto_wo_bc_backbone": ("wo_bc_backbone", "audio_ProtoKernelNet"),
    "wo_filter_mix": ("wo_filter_mix", "audio_ProtoKernelNet"),
    "w/o FilterMix": ("wo_filter_mix", "audio_ProtoKernelNet"),
    "w/o filter_mix": ("wo_filter_mix", "audio_ProtoKernelNet"),
    "no_filter_mix": ("wo_filter_mix", "audio_ProtoKernelNet"),
    "proto_wo_filter_mix": ("wo_filter_mix", "audio_ProtoKernelNet"),
    "wo_rnc_loss": ("wo_rnc_loss", "audio_ProtoKernelNet"),
    "w/o RnCLoss": ("wo_rnc_loss", "audio_ProtoKernelNet"),
    "w/o rnc_loss": ("wo_rnc_loss", "audio_ProtoKernelNet"),
    "no_rnc_loss": ("wo_rnc_loss", "audio_ProtoKernelNet"),
    "proto_wo_rnc_loss": ("wo_rnc_loss", "audio_ProtoKernelNet"),
    "wo_local_residual": ("wo_local_residual", "audio_ProtoKernelNet"),
    "w/o LocalResidual": ("wo_local_residual", "audio_ProtoKernelNet"),
    "w/o local_residual": ("wo_local_residual", "audio_ProtoKernelNet"),
    "no_local_residual": ("wo_local_residual", "audio_ProtoKernelNet"),
    "proto_wo_local_residual": ("wo_local_residual", "audio_ProtoKernelNet"),
    # Topic 03 baselines & ablations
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
    "wo_ContrastCal": ("wo_ContrastCal", "complex_FreqConformer_LD"),
    "w/o ContrastCal": ("wo_ContrastCal", "complex_FreqConformer_LD"),
    "no_contrast": ("wo_ContrastCal", "complex_FreqConformer_LD"),
    "wo_HybridReadout": ("wo_HybridReadout", "complex_FreqConformer_LD"),
    "w/o HybridReadout": ("wo_HybridReadout", "complex_FreqConformer_LD"),
    "no_hybrid_readout": ("wo_HybridReadout", "complex_FreqConformer_LD"),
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


def compute_zone_mae_metrics(rows: list[PredictionRow]) -> dict[str, object]:
    if not rows:
        raise ValueError("Cannot compute range-zone metrics on empty prediction rows")
    near_errors = [abs(r.residual_km) for r in rows if r.true_km < NEAR_UPPER_KM]
    mid_errors = [abs(r.residual_km) for r in rows if NEAR_UPPER_KM <= r.true_km < FAR_LOWER_KM]
    far_errors = [abs(r.residual_km) for r in rows if r.true_km >= FAR_LOWER_KM]
    if len(near_errors) + len(mid_errors) + len(far_errors) != len(rows):
        raise ValueError("Range-zone partition did not cover all prediction rows")
    if not near_errors or not mid_errors or not far_errors:
        raise ValueError(
            "Prediction rows must cover Near (<1.15 km), Mid (1.15-1.65 km), and Far (>=1.65 km): "
            f"counts=({len(near_errors)}, {len(mid_errors)}, {len(far_errors)})"
        )
    return {
        "near_samples": len(near_errors),
        "mid_samples": len(mid_errors),
        "far_samples": len(far_errors),
        "near_mae_km": math.fsum(near_errors) / len(near_errors),
        "mid_mae_km": math.fsum(mid_errors) / len(mid_errors),
        "far_mae_km": math.fsum(far_errors) / len(far_errors),
    }


def effective_steps_per_epoch(sample_count: int, batch_size: int) -> int:
    if sample_count < 1 or batch_size < 1:
        raise ValueError("sample_count and batch_size must be positive")
    drop_last = sample_count > batch_size and sample_count % batch_size == 1
    if drop_last:
        return sample_count // batch_size
    return math.ceil(sample_count / batch_size)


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
        "batch_size",
        "group",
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

    family = architecture_family(network)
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
                raise ValueError(
                    f"Ledger slot #{index} has conflicting variant={raw_variant!r} and grnn_mode={grnn_mode!r}"
                )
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
    if family == "mfp" and stride != 1:
        raise ValueError(f"Ledger slot #{index} MFP evaluator only supports stride=1")

    raw_group = raw_slot.get("group")
    if raw_group is not None and raw_group not in {"main_matrix", "proto_ablation", "batch_sensitivity"}:
        raise ValueError(
            f"Ledger slot #{index} group must be 'main_matrix', 'proto_ablation', or 'batch_sensitivity', got {raw_group!r}"
        )

    raw_bs = raw_slot.get("batch_size")
    if family == "neural":
        if raw_bs is None:
            batch_size: int | None = SENSITIVITY_NEURAL_BATCH_SIZE if raw_group == "batch_sensitivity" else MAIN_NEURAL_BATCH_SIZE
        else:
            if type(raw_bs) is not int or raw_bs not in VALID_NEURAL_BATCH_SIZES:
                raise ValueError(
                    f"Ledger slot #{index} neural batch_size must be one of {VALID_NEURAL_BATCH_SIZES}, got {raw_bs!r}"
                )
            batch_size = raw_bs
        if batch_size == SENSITIVITY_NEURAL_BATCH_SIZE:
            if raw_group in {"main_matrix", "proto_ablation"}:
                raise ValueError(
                    f"Ledger slot #{index} batch_size=16 cannot be placed in group={raw_group!r}; must be 'batch_sensitivity'"
                )
            if canonical_variant in ABLATION_ONLY_VARIANTS:
                raise ValueError(
                    f"Ledger slot #{index} ablation variant {canonical_variant!r} requires batch_size=64"
                )
            effective_group = "batch_sensitivity"
        else:
            if raw_group == "batch_sensitivity":
                raise ValueError(f"Ledger slot #{index} group='batch_sensitivity' requires batch_size=16")
            if canonical_variant in PROTO_ABLATION_ONLY_VARIANTS:
                if raw_group == "main_matrix":
                    raise ValueError(
                        f"Ledger slot #{index} LOO ablation variant {canonical_variant!r} cannot be group='main_matrix'"
                    )
                effective_group = "proto_ablation"
            else:
                effective_group = raw_group if raw_group is not None else "main_matrix"
    else:
        if raw_bs is not None:
            raise ValueError(f"Ledger slot #{index} batch_size is only valid for neural slots")
        if raw_group in {"proto_ablation", "batch_sensitivity"}:
            raise ValueError(f"Ledger slot #{index} non-neural slot cannot belong to group={raw_group!r}")
        batch_size = None
        effective_group = "main_matrix"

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
        "batch_size": batch_size,
        "group": effective_group,
        "run_id": run_id,
    }
    for pin_key in ("expected_source_sha256", "expected_config_sha256"):
        if pin_key in raw_slot:
            pin = raw_slot[pin_key]
            if not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin):
                raise ValueError(f"Ledger slot #{index} {pin_key} must be a lowercase SHA256 hex digest")
            normalized[pin_key] = pin
    return normalized


def validate_ledger(
    raw: object,
) -> tuple[list[dict[str, object]], dict[str, int], dict[str, int], int]:
    if not isinstance(raw, dict):
        raise ValueError("Ledger root must be a JSON object")
    allowed_top = {
        "schema_version",
        "pack",
        "slots",
        "entries",
        "expected_slots",
        "expected_base_train_windows",
        "expected_test_windows",
        "expected_epochs",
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

    test_windows = dict(CANONICAL_TEST_WINDOWS)
    if "expected_test_windows" in raw:
        custom_test = raw["expected_test_windows"]
        if not isinstance(custom_test, dict) or not set(custom_test).issubset(set(QUADRANTS)):
            raise ValueError(f"expected_test_windows keys must be a subset of {QUADRANTS}")
        for q, count in custom_test.items():
            if type(count) is not int or count < 3:
                raise ValueError(f"expected_test_windows[{q!r}] must be an integer >= 3")
            test_windows[q] = count

    expected_epochs = raw.get("expected_epochs", CANONICAL_EPOCHS)
    if type(expected_epochs) is not int or expected_epochs < 1:
        raise ValueError("expected_epochs must be a positive integer")

    slots: list[dict[str, object]] = []
    seen: set[tuple[object, ...]] = set()
    for index, item in enumerate(raw_slots):
        slot = _normalize_slot(item, index)
        identity = (
            slot["quadrant"],
            slot["method"],
            slot["variant"],
            slot["stride"],
            slot["batch_size"],
            slot["seed"],
        )
        if identity in seen:
            raise ValueError(f"Duplicate ledger slot identity: {identity}")
        seen.add(identity)
        slots.append(slot)

    if "expected_slots" in raw:
        expected_slots = raw["expected_slots"]
        if type(expected_slots) is not int or expected_slots != len(slots):
            raise ValueError(f"Ledger expected_slots={expected_slots!r} differs from enumerated count {len(slots)}")
    return slots, base_windows, test_windows, expected_epochs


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


def _check_manifest_and_request(
    run_dir: Path,
    report: dict[str, object],
    request: dict[str, object] | None,
    sources: dict[str, dict],
) -> None:
    manifest_path = run_dir / "manifest.json"
    manifest = read_evidence_json(manifest_path, sources, run_dir)
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid manifest.json in {run_dir.name}")
    if manifest.get("pack") != DEFAULT_PACK:
        raise ValueError(f"Manifest pack must be {DEFAULT_PACK!r} in {run_dir.name}, got {manifest.get('pack')!r}")
    if manifest.get("run_id") != run_dir.name:
        raise ValueError(f"Manifest run_id mismatch in {run_dir.name}: {manifest.get('run_id')!r}")
    for key in ("pack", "run_id", "source_sha256", "config_sha256"):
        if key in report and key in manifest and manifest.get(key) != report.get(key):
            raise ValueError(f"Manifest/report {key} mismatch in {run_dir.name}")
    if "files" in manifest:
        inventory = manifest["files"]
        if not isinstance(inventory, list) or not inventory:
            raise ValueError(f"Empty frozen source inventory in {run_dir.name}")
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

    if request is not None:
        for key in ("pack", "run_id"):
            if key in request and request.get(key) != report.get(key):
                raise ValueError(f"Request/report {key} mismatch in {run_dir.name}")
        if "config" in request and "config_sha256" in report:
            digest = sha256_bytes(json.dumps(request["config"], sort_keys=True).encode("utf-8"))
            if digest != report.get("config_sha256"):
                raise ValueError(f"Frozen request config_sha256 mismatch in {run_dir.name}")


def _optional_single_glob(directory: Path, pattern: str) -> Path | None:
    if not directory.is_dir():
        return None
    matches = sorted(p for p in directory.glob(pattern) if not p.name.startswith("._"))
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f"Expected at most one {pattern} in {directory}, found {len(matches)}")
    return matches[0]


def _required_single_glob(directory: Path, pattern: str, label: str) -> Path:
    match = _optional_single_glob(directory, pattern)
    if match is None:
        raise ValueError(f"Missing required {label} ({pattern}) in {directory}")
    return match


def _parse_cli_option_int(argv: list[str], flag: str) -> int | None:
    if flag not in argv:
        return None
    idx = argv.index(flag)
    if idx + 1 >= len(argv):
        raise ValueError(f"CLI flag {flag} lacks value in command.json")
    return int(argv[idx + 1])


def _parse_cli_option_str(argv: list[str], flag: str) -> str | None:
    if flag not in argv:
        return None
    idx = argv.index(flag)
    if idx + 1 >= len(argv):
        raise ValueError(f"CLI flag {flag} lacks value in command.json")
    return str(argv[idx + 1])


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
    *,
    run_id: str,
    network: str,
    variant: str,
    training_summary: dict[str, object] | None,
    training_cfg: dict[str, object] | None,
    cmd_argv: list[str] | None,
    metric_entry: dict[str, object],
) -> dict[str, object]:
    model_cfg: dict[str, object] = {}
    if training_summary is not None and isinstance(training_summary.get("model_config"), dict):
        model_cfg = dict(training_summary["model_config"])
    elif isinstance(metric_entry.get("model_config"), dict):
        model_cfg = dict(metric_entry["model_config"])

    if network == "audio_ProtoKernelNet" or variant in PROTO_VARIANT_FLAGS:
        if training_summary is None or not isinstance(training_summary.get("model_config"), dict):
            raise ValueError(f"Run {run_id} audio_ProtoKernelNet requires model_config in train_outputs summary JSON")
        expected_flags = PROTO_VARIANT_FLAGS[variant]
        proto_pairs = (
            ("use_bc_backbone", "proto_bc_backbone", "--no-proto-bc-backbone", expected_flags[0]),
            ("use_filter_mix", "proto_filter_mix", "--no-proto-filter-mix", expected_flags[1]),
            ("use_rnc_loss", "proto_rnc_loss", "--no-proto-rnc-loss", expected_flags[2]),
            ("use_local_residual", "proto_local_residual", "--no-proto-local-residual", expected_flags[3]),
        )
        resolved_proto: dict[str, bool] = {}
        for model_key, train_key, cli_no_flag, expected_bool in proto_pairs:
            if model_key not in model_cfg or type(model_cfg[model_key]) is not bool:
                raise ValueError(
                    f"Run {run_id} summary model_config missing boolean {model_key!r} for variant {variant!r}"
                )
            req_val: object = None
            if training_cfg is not None:
                if train_key in training_cfg:
                    req_val = training_cfg[train_key]
                elif not expected_bool:
                    raise ValueError(
                        f"Run {run_id} variant {variant!r} requires request.training.{train_key}=False, but field was omitted"
                    )
            cmd_val: bool | None = (cli_no_flag not in cmd_argv) if cmd_argv is not None else None
            obs = [
                (f"summary.model_config.{model_key}", model_cfg[model_key]),
                (f"request.training.{train_key}", req_val),
                (f"command.{cli_no_flag}", cmd_val),
                (f"report.metric.{train_key}", metric_entry.get(train_key)),
            ]
            actual_bool = _consensus_value(obs, f"{run_id} {model_key}", required=True)
            if type(actual_bool) is not bool or actual_bool is not expected_bool:
                raise ValueError(
                    f"Run {run_id} variant {variant!r} requires {model_key}={expected_bool}, observed {actual_bool!r}"
                )
            resolved_proto[model_key] = actual_bool
        return resolved_proto

    # Non-ProtoKernelNet models must not set proto_* ablation switches to False.
    if training_cfg is not None:
        for proto_key in ("proto_bc_backbone", "proto_filter_mix", "proto_rnc_loss", "proto_local_residual"):
            if training_cfg.get(proto_key) is False:
                raise ValueError(
                    f"Run {run_id} network={network!r} unexpectedly disables {proto_key}=False"
                )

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
            lam = _consensus_value(obs_lambda, f"{run_id} mtcl lambda_cl", required=True)
            if not math.isclose(finite_float(lam, "lambda_cl", nonnegative=True), 0.20, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"Variant mtcl_Net_cl020 requires lambda_cl=0.20, got {lam!r}")
            return {"lambda_cl": 0.20}
        lam_opt = _consensus_value(obs_lambda, f"{run_id} mtcl lambda_cl", required=False)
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
        expected_conformer = {
            "complex_FreqConformer_LD": (True, True, True),
            "wo_StriationConformer": (False, True, True),
            "wo_ContrastCal": (True, False, True),
            "wo_HybridReadout": (True, True, False),
        }[variant]
        flag_pairs = (
            ("use_striation_branch", "conformer_striation_branch", expected_conformer[0]),
            ("use_contrast_calibration", "conformer_contrast_calibration", expected_conformer[1]),
            ("use_hybrid_readout", "conformer_hybrid_readout", expected_conformer[2]),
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
            raw_flag = _consensus_value(obs, f"{run_id} {model_key}", required=not expected_bool)
            actual_bool = True if raw_flag is None else raw_flag
            if type(actual_bool) is not bool or actual_bool is not expected_bool:
                raise ValueError(
                    f"Run {run_id} variant {variant!r} requires {model_key}={expected_bool}, observed {actual_bool!r}"
                )
            resolved_flags[model_key] = actual_bool
        return resolved_flags

    return model_cfg


def verify_slot(
    slot: dict[str, object],
    data_root: Path,
    base_windows: dict[str, int],
    sources: dict[str, dict],
    *,
    test_windows: dict[str, int] | None = None,
    expected_epochs: int = CANONICAL_EPOCHS,
) -> dict[str, object]:
    effective_test_windows = CANONICAL_TEST_WINDOWS if test_windows is None else test_windows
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
    if report_obj.get("pack") != DEFAULT_PACK:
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
    _check_manifest_and_request(run_dir, report_obj, request_obj, sources)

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
    expected_batch_size = slot["batch_size"]
    group = str(slot["group"])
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
    expected_test_count = effective_test_windows[quadrant]
    if type(samples) is not int or samples != expected_test_count:
        raise ValueError(
            f"Test sample count mismatch in {run_id} {quadrant} {method}/{model}: "
            f"got {samples!r}, expected {expected_test_count}"
        )
    indices = metric_entry.get("source_segment_indices")
    if (
        not isinstance(indices, list)
        or len(indices) != samples
        or any(type(idx) is not int or idx < 1 for idx in indices)
        or any(left >= right for left, right in zip(indices, indices[1:]))
    ):
        raise ValueError(f"Invalid or unsorted source_segment_indices in {run_id} {method}/{model}")

    km_values: dict[str, float] = {}
    for key, raw_field in REPORT_METRIC_FIELD_BY_KEY.items():
        km_values[key] = finite_float(
            metric_entry.get(raw_field),
            f"{run_id}:{raw_field}",
            nonnegative=key in NONNEGATIVE_METRIC_KEYS,
        )
    max_error_km = finite_float(metric_entry.get("max_error_km"), f"{run_id}:max_error_km", nonnegative=True)
    mape_pct = finite_float(metric_entry.get("mape_pct"), f"{run_id}:mape_pct", nonnegative=True)

    model_dir = run_dir / "project/outputs/networks_results" / method / model
    pred_csv = _required_single_glob(model_dir / "test_outputs", "*_predictions_*.csv", f"{run_id} prediction CSV")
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
    zone_metrics = compute_zone_mae_metrics(pred_rows)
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
    observed_batch_size: int | None = None
    train_indices: list[int] | None = None
    val_indices: list[int] | None = None
    observed_val_split_mode: str | None = None
    variant_details: dict[str, object] = {}

    if family == "neural":
        assert isinstance(expected_batch_size, int)
        require_summary_json = (
            network in TOPIC04_NEURAL_MODELS
            or variant in PROTO_ABLATION_ONLY_VARIANTS
            or expected_batch_size != MAIN_NEURAL_BATCH_SIZE
            or stride > 1
        )
        summary_path = _optional_single_glob(model_dir / "train_outputs", "*_summary_*.json")
        if summary_path is None and require_summary_json:
            raise ValueError(f"Missing required neural train_outputs/*_summary_*.json in {run_id} {method}/{model}")
        training_summary: dict[str, object] | None = None
        if summary_path is not None:
            loaded_sum = read_evidence_json(summary_path, sources, run_dir)
            if not isinstance(loaded_sum, dict):
                raise ValueError(f"Invalid neural training summary in {run_id}")
            if loaded_sum.get("method") != method or loaded_sum.get("model_name") != model:
                raise ValueError(f"Neural summary method/model mismatch in {run_id}")
            training_summary = loaded_sum

        cmd_argv: list[str] | None = None
        cmd_path = run_dir / f"logs/train_{method}_{model}.command.json"
        if cmd_path.is_file():
            cmd_doc = read_evidence_json(cmd_path, sources, run_dir)
            if isinstance(cmd_doc, dict) and isinstance(cmd_doc.get("argv"), list):
                cmd_argv = [str(x) for x in cmd_doc["argv"]]

        epochs = metric_entry.get("epochs")
        if type(epochs) is not int or epochs != expected_epochs:
            raise ValueError(
                f"Neural slot {run_id} {method}/{model} requires epochs={expected_epochs}, got {epochs!r}"
            )
        if training_summary is not None:
            start_ep = training_summary.get("start_epoch")
            end_ep = training_summary.get("end_epoch")
            if type(start_ep) is not int or type(end_ep) is not int or start_ep < 1 or end_ep < start_ep:
                raise ValueError(
                    f"Neural summary in {run_id} has invalid start_epoch={start_ep!r}, end_epoch={end_ep!r}"
                )
            span_epochs = end_ep - start_ep + 1
            if span_epochs != expected_epochs or end_ep != epochs:
                raise ValueError(
                    f"Neural summary epoch span mismatch in {run_id}: "
                    f"start_epoch={start_ep}, end_epoch={end_ep} (span={span_epochs}), expected {expected_epochs}"
                )
        if req_train is not None and req_train.get("epochs") != expected_epochs:
            raise ValueError(
                f"Configured request.training.epochs={req_train.get('epochs')!r} != {expected_epochs} in {run_id}"
            )
        if cmd_argv is not None:
            cmd_ep = _parse_cli_option_int(cmd_argv, "--epochs")
            if cmd_ep is not None and cmd_ep != expected_epochs:
                raise ValueError(f"CLI --epochs={cmd_ep} != {expected_epochs} in {run_id}")

        hist_path = _optional_single_glob(model_dir / "train_outputs", "*_history_*.json")
        if hist_path is not None:
            hist = read_evidence_json(hist_path, sources, run_dir)
            if not isinstance(hist, list) or len(hist) != expected_epochs:
                raise ValueError(f"Training history length differs from epochs={expected_epochs} in {run_id}")

        obs_seed = _consensus_value(
            [
                ("summary.seed", training_summary.get("seed") if training_summary else None),
                ("request.validation.seed", req_val.get("seed") if req_val else None),
                ("command.seed", _parse_cli_option_int(cmd_argv, "--seed") if cmd_argv else None),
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
                ("command.val_split_mode", _parse_cli_option_str(cmd_argv, "--val-split-mode") if cmd_argv else None),
                ("report.metric.val_split_mode", metric_entry.get("val_split_mode")),
            ],
            f"{run_id} neural val_split_mode",
            required=True,
        )
        if obs_split != "periodic_blocked":
            raise ValueError(f"Neural slot in {run_id} requires val_split_mode='periodic_blocked', got {obs_split!r}")
        observed_val_split_mode = "periodic_blocked"

        cmd_stride = (
            (_parse_cli_option_int(cmd_argv, "--train-subsample-stride") or 1) if cmd_argv is not None else None
        )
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
                ("command.train_subsample_stride", cmd_stride),
                ("report.metric.train_subsample_stride", metric_entry.get("train_subsample_stride")),
            ],
            f"{run_id} train_subsample_stride",
            required=True,
        )
        if obs_stride != stride:
            raise ValueError(f"Run {run_id} train_subsample_stride={obs_stride!r} differs from ledger stride={stride}")

        obs_bs = _consensus_value(
            [
                ("summary.batch_size", training_summary.get("batch_size") if training_summary else None),
                ("request.training.batch_size", req_train.get("batch_size") if req_train else None),
                ("command.batch_size", _parse_cli_option_int(cmd_argv, "--batch-size") if cmd_argv else None),
                ("report.metric.batch_size", metric_entry.get("batch_size")),
            ],
            f"{run_id} neural batch_size",
            required=True,
        )
        if type(obs_bs) is not int or obs_bs != expected_batch_size:
            raise ValueError(
                f"Run {run_id} neural batch_size={obs_bs!r} differs from declared slot batch_size={expected_batch_size} "
                f"(group={group!r}; batch_size=16 runs are strictly barred from batch_size=64 main_matrix/proto_ablation)"
            )
        observed_batch_size = obs_bs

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

        variant_details = _verify_neural_variant_config(
            run_id=run_id,
            network=network,
            variant=variant,
            training_summary=training_summary,
            training_cfg=req_train,
            cmd_argv=cmd_argv,
            metric_entry=metric_entry,
        )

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
    near_mae_km = float(zone_metrics["near_mae_km"])
    mid_mae_km = float(zone_metrics["mid_mae_km"])
    far_mae_km = float(zone_metrics["far_mae_km"])

    return {
        "quadrant": quadrant,
        "method": method,
        "network": network,
        "model": model,
        "variant": variant,
        "family": family,
        "group": group,
        "grnn_mode": slot["grnn_mode"],
        "seed": seed,
        "stride": stride,
        "nominal_ratio": STRIDE_RATIO_LABELS[stride],
        "batch_size": observed_batch_size,
        "epochs": expected_epochs if family == "neural" else None,
        "run_id": run_id,
        "status": "PASS",
        "test_samples": samples,
        "near_samples": zone_metrics["near_samples"],
        "mid_samples": zone_metrics["mid_samples"],
        "far_samples": zone_metrics["far_samples"],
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
        "near_mae_km": near_mae_km,
        "mid_mae_km": mid_mae_km,
        "far_mae_km": far_mae_km,
        "max_error_km": max_error_km,
        "mape_pct": mape_pct,
        "mae_m": km_values["mae"] * 1000.0,
        "rmse_m": km_values["rmse"] * 1000.0,
        "debiased_rmse_m": km_values["debiased_rmse"] * 1000.0,
        "bias_m": km_values["bias"] * 1000.0,
        "p95_abs_m": km_values["p95_abs"] * 1000.0,
        "near_mae_m": near_mae_km * 1000.0,
        "mid_mae_m": mid_mae_km * 1000.0,
        "far_mae_m": far_mae_km * 1000.0,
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
        anchor_zones = (anchor["near_samples"], anchor["mid_samples"], anchor["far_samples"])
        for other in rows[1:]:
            if other["source_segment_indices"] != anchor_indices:
                raise ValueError(
                    f"Test source_segment_indices mismatch in {quadrant}: "
                    f"{anchor['run_id']} ({anchor['variant']}) vs {other['run_id']} ({other['variant']})"
                )
            other_triplets = other["_prediction_triplets"]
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
            other_zones = (other["near_samples"], other["mid_samples"], other["far_samples"])
            if other_zones != anchor_zones:
                raise ValueError(
                    f"Range-zone sample counts differ in {quadrant}: {anchor_zones} vs {other_zones}"
                )
        quadrant_identities[quadrant] = {
            "quadrant": quadrant,
            "slot_count": len(rows),
            "test_samples": anchor["test_samples"],
            "near_samples": anchor["near_samples"],
            "mid_samples": anchor["mid_samples"],
            "far_samples": anchor["far_samples"],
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
        if len(neural_rows) >= 2:
            anchor_neural = next((r for r in neural_rows if r["_train_indices"] is not None), None)
            if anchor_neural is not None:
                for other_n in neural_rows:
                    if other_n["_train_indices"] is not None and other_n["_train_indices"] != anchor_neural["_train_indices"]:
                        raise ValueError(
                            f"Neural train_indices differ across models at {quadrant} stride={stride}: "
                            f"{anchor_neural['run_id']} vs {other_n['run_id']}"
                        )
                    if other_n["_val_indices"] is not None and anchor_neural["_val_indices"] is not None:
                        if other_n["_val_indices"] != anchor_neural["_val_indices"]:
                            raise ValueError(
                                f"Neural val_indices differ across models at {quadrant} stride={stride}: "
                                f"{anchor_neural['run_id']} vs {other_n['run_id']}"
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
                "neural_bs64_slot_count": sum(1 for r in neural_rows if r["batch_size"] == MAIN_NEURAL_BATCH_SIZE),
                "neural_bs16_slot_count": sum(
                    1 for r in neural_rows if r["batch_size"] == SENSITIVITY_NEURAL_BATCH_SIZE
                ),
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


def _ols_log2_slope_km(stride_to_km: dict[int, float]) -> float | None:
    if len(stride_to_km) < 2 or 1 not in stride_to_km:
        return None
    strides = sorted(stride_to_km)
    xs = [STRIDE_LOG2[s] for s in strides]
    ys = [stride_to_km[s] for s in strides]
    x_mean = math.fsum(xs) / len(xs)
    y_mean = math.fsum(ys) / len(ys)
    denom = math.fsum((x - x_mean) ** 2 for x in xs)
    if denom <= 0.0:
        return None
    numer = math.fsum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    return numer / denom


def _compute_degradation_slope(
    cells_by_stride: dict[int, dict[str, object]],
    metric_key: str,
) -> dict[str, object] | None:
    if len(cells_by_stride) < 2 or 1 not in cells_by_stride:
        return None
    strides = sorted(cells_by_stride)
    seed_maps = [cells_by_stride[s]["_seed_metrics_km"].get(metric_key, {}) for s in strides]
    seed_sets = [set(m) for m in seed_maps]
    if seed_sets[0] and all(st == seed_sets[0] for st in seed_sets[1:]):
        seeds = sorted(seed_sets[0])
        slopes_km: list[float] = []
        for sd in seeds:
            slp = _ols_log2_slope_km({st: cells_by_stride[st]["_seed_metrics_km"][metric_key][sd] for st in strides})
            assert slp is not None
            slopes_km.append(slp)
        out = describe_km(slopes_km)
        out["strides"] = strides
        out["paired_seeds"] = seeds
        return out
    mean_map = {st: float(cells_by_stride[st]["metrics"][metric_key]["mean_km"]) for st in strides}
    slope_km = _ols_log2_slope_km(mean_map)
    if slope_km is None:
        return None
    return {
        "n": min(int(cells_by_stride[st]["n"]) for st in strides),
        "mean_m": slope_km * 1000.0,
        "sd_m": None,
        "mean_km": slope_km,
        "sd_km": None,
        "strides": strides,
        "paired_seeds": None,
    }


def build_scope_cells(
    verified_slots: list[dict[str, object]],
) -> tuple[
    dict[tuple[str, str, int, int | None], dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    grouped: dict[tuple[str, str, int, int | None], list[dict[str, object]]] = defaultdict(list)
    for row in verified_slots:
        quadrant = str(row["quadrant"])
        if quadrant in SCM_QUADRANTS and row["method"] != "SCM":
            continue
        bs = int(row["batch_size"]) if row["batch_size"] is not None else None
        grouped[(quadrant, str(row["variant"]), int(row["stride"]), bs)].append(row)

    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]] = {}
    quadrant_rows: list[dict[str, object]] = []

    def _cell_sort_key(item: tuple[tuple[str, str, int, int | None], list[dict[str, object]]]) -> tuple[object, ...]:
        q, var, st, bs = item[0]
        return (q, var, st, 0 if bs is None else bs)

    for (quadrant, variant, stride, batch_size), rows in sorted(grouped.items(), key=_cell_sort_key):
        rows_sorted = sorted(rows, key=lambda r: int(r["seed"]))
        seeds = [int(r["seed"]) for r in rows_sorted]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seed in ({quadrant}, {variant}, stride={stride}, batch_size={batch_size})")
        metrics_bundle: dict[str, dict[str, object]] = {}
        seed_metric_map: dict[str, dict[int, float]] = {}
        for mkey, raw_field in SLOT_KM_FIELD_BY_KEY.items():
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
            "group": first["group"],
            "grnn_mode": first["grnn_mode"],
            "same_budget_as_neural": first["same_budget_as_neural"],
            "stride": stride,
            "nominal_ratio": STRIDE_RATIO_LABELS[stride],
            "batch_size": batch_size,
            "train_or_ref_windows": first["train_or_ref_windows"],
            "expected_same_budget_windows": first["expected_same_budget_windows"],
            "n": len(rows_sorted),
            "seeds": seeds,
            "run_ids": [str(r["run_id"]) for r in rows_sorted],
            "metrics": metrics_bundle,
            "_seed_metrics_km": seed_metric_map,
        }
        scope_map[(quadrant, variant, stride, batch_size)] = cell
        quadrant_rows.append(cell)

    combos = sorted(
        {(str(c["variant"]), int(c["stride"]), c["batch_size"]) for c in quadrant_rows},
        key=lambda t: (t[0], t[1], 0 if t[2] is None else int(t[2])),
    )
    equal_weight_rows: list[dict[str, object]] = []
    for scope_name, target_quadrants in (("SCM_Q1_Q4", SCM_QUADRANTS), ("Q1_Q5", QUADRANTS)):
        for variant, stride, batch_size in combos:
            sub_cells = [scope_map.get((q, variant, stride, batch_size)) for q in target_quadrants]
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
                "group": first["group"],
                "grnn_mode": first["grnn_mode"],
                "same_budget_as_neural": first["same_budget_as_neural"],
                "stride": stride,
                "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                "batch_size": batch_size,
                "train_or_ref_windows": None,
                "expected_same_budget_windows": None,
                "n": n_val,
                "seeds": seeds,
                "pairing_mode": pairing_mode,
                "run_ids": run_ids,
                "metrics": metrics_bundle,
                "_seed_metrics_km": seed_metric_map,
            }
            scope_map[(scope_name, variant, stride, batch_size)] = eq_cell
            equal_weight_rows.append(eq_cell)

    return scope_map, quadrant_rows, equal_weight_rows


def _main_matrix_batch_key(cell_family: str) -> int | None:
    return MAIN_NEURAL_BATCH_SIZE if cell_family == "neural" else None


def build_main_matrix(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    variant_families: dict[str, str] = {}
    for (_, variant, _, batch_size), cell in scope_map.items():
        if variant in ABLATION_ONLY_VARIANTS:
            continue
        fam = str(cell["family"])
        if fam == "neural" and batch_size != MAIN_NEURAL_BATCH_SIZE:
            continue
        variant_families[variant] = fam

    ordered_variants = sorted(
        variant_families,
        key=lambda v: (
            PREFERRED_MAIN_VARIANT_ORDER.index(v)
            if v in PREFERRED_MAIN_VARIANT_ORDER
            else len(PREFERRED_MAIN_VARIANT_ORDER),
            v,
        ),
    )

    detail_rows: list[dict[str, object]] = []
    degradation_rows: list[dict[str, object]] = []

    for scope in ALL_SCOPES:
        for variant in ordered_variants:
            fam = variant_families[variant]
            bs_key = _main_matrix_batch_key(fam)
            cells_by_stride = {
                st: scope_map[(scope, variant, st, bs_key)]
                for st in VALID_STRIDES
                if (scope, variant, st, bs_key) in scope_map
            }
            if not cells_by_stride:
                continue

            base_100 = cells_by_stride.get(1)
            for stride in VALID_STRIDES:
                cell = cells_by_stride.get(stride)
                if cell is None:
                    continue
                delta_mae_vs_100 = None
                delta_rmse_vs_100 = None
                if base_100 is not None:
                    delta_mae_vs_100 = _difference_stats(
                        cell["_seed_metrics_km"].get("mae"),
                        base_100["_seed_metrics_km"].get("mae"),
                        cell["metrics"]["mae"],
                        base_100["metrics"]["mae"],
                    )
                    delta_rmse_vs_100 = _difference_stats(
                        cell["_seed_metrics_km"].get("rmse"),
                        base_100["_seed_metrics_km"].get("rmse"),
                        cell["metrics"]["rmse"],
                        base_100["metrics"]["rmse"],
                    )

                ref_resnet = scope_map.get((scope, "complex_FreqResNet", stride, MAIN_NEURAL_BATCH_SIZE))
                delta_mae_vs_freq_resnet = None
                if ref_resnet is not None:
                    delta_mae_vs_freq_resnet = _difference_stats(
                        cell["_seed_metrics_km"].get("mae"),
                        ref_resnet["_seed_metrics_km"].get("mae"),
                        cell["metrics"]["mae"],
                        ref_resnet["metrics"]["mae"],
                    )

                ref_conformer = scope_map.get((scope, "complex_FreqConformer_LD", stride, MAIN_NEURAL_BATCH_SIZE))
                delta_mae_vs_conformer = None
                if ref_conformer is not None:
                    delta_mae_vs_conformer = _difference_stats(
                        cell["_seed_metrics_km"].get("mae"),
                        ref_conformer["_seed_metrics_km"].get("mae"),
                        cell["metrics"]["mae"],
                        ref_conformer["metrics"]["mae"],
                    )

                detail_rows.append(
                    {
                        "scope": scope,
                        "method": cell["method"],
                        "network": cell["network"],
                        "variant": variant,
                        "family": fam,
                        "grnn_mode": cell["grnn_mode"],
                        "same_budget_as_neural": cell["same_budget_as_neural"],
                        "batch_size": cell["batch_size"],
                        "stride": stride,
                        "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                        "train_or_ref_windows": cell["train_or_ref_windows"],
                        "n": cell["n"],
                        "seeds": cell["seeds"],
                        "run_ids": cell["run_ids"],
                        "metrics": cell["metrics"],
                        "delta_mae_vs_100pct": delta_mae_vs_100,
                        "delta_rmse_vs_100pct": delta_rmse_vs_100,
                        "delta_mae_vs_freq_resnet": delta_mae_vs_freq_resnet,
                        "delta_mae_vs_conformer_ld": delta_mae_vs_conformer,
                    }
                )

            sample_cell = next(iter(cells_by_stride.values()))
            deg_50_mae = None
            deg_25_mae = None
            deg_12p5_mae = None
            deg_25_rmse = None
            deg_12p5_rmse = None
            ratio_12p5_over_100 = None
            if base_100 is not None:
                if 2 in cells_by_stride:
                    deg_50_mae = _difference_stats(
                        cells_by_stride[2]["_seed_metrics_km"].get("mae"),
                        base_100["_seed_metrics_km"].get("mae"),
                        cells_by_stride[2]["metrics"]["mae"],
                        base_100["metrics"]["mae"],
                    )
                if 4 in cells_by_stride:
                    deg_25_mae = _difference_stats(
                        cells_by_stride[4]["_seed_metrics_km"].get("mae"),
                        base_100["_seed_metrics_km"].get("mae"),
                        cells_by_stride[4]["metrics"]["mae"],
                        base_100["metrics"]["mae"],
                    )
                    deg_25_rmse = _difference_stats(
                        cells_by_stride[4]["_seed_metrics_km"].get("rmse"),
                        base_100["_seed_metrics_km"].get("rmse"),
                        cells_by_stride[4]["metrics"]["rmse"],
                        base_100["metrics"]["rmse"],
                    )
                if 8 in cells_by_stride:
                    deg_12p5_mae = _difference_stats(
                        cells_by_stride[8]["_seed_metrics_km"].get("mae"),
                        base_100["_seed_metrics_km"].get("mae"),
                        cells_by_stride[8]["metrics"]["mae"],
                        base_100["metrics"]["mae"],
                    )
                    deg_12p5_rmse = _difference_stats(
                        cells_by_stride[8]["_seed_metrics_km"].get("rmse"),
                        base_100["_seed_metrics_km"].get("rmse"),
                        cells_by_stride[8]["metrics"]["rmse"],
                        base_100["metrics"]["rmse"],
                    )
                    m100 = float(base_100["metrics"]["mae"]["mean_km"])
                    if m100 > 0.0:
                        ratio_12p5_over_100 = float(cells_by_stride[8]["metrics"]["mae"]["mean_km"]) / m100

            slope_mae = _compute_degradation_slope(cells_by_stride, "mae")
            slope_rmse = _compute_degradation_slope(cells_by_stride, "rmse")

            degradation_rows.append(
                {
                    "scope": scope,
                    "method": sample_cell["method"],
                    "network": sample_cell["network"],
                    "variant": variant,
                    "family": fam,
                    "batch_size": sample_cell["batch_size"],
                    "available_strides": sorted(cells_by_stride),
                    "mae_100pct": cells_by_stride[1]["metrics"]["mae"] if 1 in cells_by_stride else None,
                    "mae_50pct": cells_by_stride[2]["metrics"]["mae"] if 2 in cells_by_stride else None,
                    "mae_25pct": cells_by_stride[4]["metrics"]["mae"] if 4 in cells_by_stride else None,
                    "mae_12p5pct": cells_by_stride[8]["metrics"]["mae"] if 8 in cells_by_stride else None,
                    "delta_mae_50_vs_100": deg_50_mae,
                    "delta_mae_25_vs_100": deg_25_mae,
                    "delta_mae_12p5_vs_100": deg_12p5_mae,
                    "delta_rmse_25_vs_100": deg_25_rmse,
                    "delta_rmse_12p5_vs_100": deg_12p5_rmse,
                    "mae_degradation_slope_per_halving": slope_mae,
                    "rmse_degradation_slope_per_halving": slope_rmse,
                    "mae_ratio_12p5_over_100": ratio_12p5_over_100,
                }
            )

    return {
        "definition": (
            "Main Topic 04 model matrix strictly at batch_size=64 for neural models and same-index "
            "periodic_blocked holdout for GRNN; batch_size=16 and Leave-One-Out ablation variants "
            "are strictly excluded."
        ),
        "degradation_slope_definition": (
            "OLS slope of metric vs log2(stride) over available strides in {1,2,4,8} "
            "(units: m per 2x window halving), computed per seed and summarized as mean ± sample_sd (ddof=1)."
        ),
        "rows": detail_rows,
        "degradation_summary": degradation_rows,
    }


def build_proto_ablation(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    has_loo = any(
        variant in PROTO_ABLATION_ONLY_VARIANTS and bs == MAIN_NEURAL_BATCH_SIZE
        for (_, variant, _, bs) in scope_map
    )
    rows: list[dict[str, object]] = []
    if has_loo:
        target_strides = sorted(
            {
                stride
                for (_, variant, stride, bs) in scope_map
                if variant in PROTO_VARIANT_FLAGS and bs == MAIN_NEURAL_BATCH_SIZE
            }
        )
        for scope in ALL_SCOPES:
            full_100 = scope_map.get((scope, "audio_ProtoKernelNet", 1, MAIN_NEURAL_BATCH_SIZE))
            full_12p5 = scope_map.get((scope, "audio_ProtoKernelNet", 8, MAIN_NEURAL_BATCH_SIZE))
            for stride in target_strides:
                full_at_stride = scope_map.get((scope, "audio_ProtoKernelNet", stride, MAIN_NEURAL_BATCH_SIZE))
                for variant, label in PROTO_ABLATION_SPECS:
                    cell = scope_map.get((scope, variant, stride, MAIN_NEURAL_BATCH_SIZE))
                    if cell is None:
                        continue
                    delta_mae = None
                    delta_rmse = None
                    delta_debiased = None
                    delta_p95 = None
                    if full_at_stride is not None:
                        delta_mae = _difference_stats(
                            cell["_seed_metrics_km"].get("mae"),
                            full_at_stride["_seed_metrics_km"].get("mae"),
                            cell["metrics"]["mae"],
                            full_at_stride["metrics"]["mae"],
                        )
                        delta_rmse = _difference_stats(
                            cell["_seed_metrics_km"].get("rmse"),
                            full_at_stride["_seed_metrics_km"].get("rmse"),
                            cell["metrics"]["rmse"],
                            full_at_stride["metrics"]["rmse"],
                        )
                        delta_debiased = _difference_stats(
                            cell["_seed_metrics_km"].get("debiased_rmse"),
                            full_at_stride["_seed_metrics_km"].get("debiased_rmse"),
                            cell["metrics"]["debiased_rmse"],
                            full_at_stride["metrics"]["debiased_rmse"],
                        )
                        delta_p95 = _difference_stats(
                            cell["_seed_metrics_km"].get("p95_abs"),
                            full_at_stride["_seed_metrics_km"].get("p95_abs"),
                            cell["metrics"]["p95_abs"],
                            full_at_stride["metrics"]["p95_abs"],
                        )

                    deg_vs_self_100_mae = None
                    excess_deg_vs_full_mae = None
                    if stride == 8:
                        self_100 = scope_map.get((scope, variant, 1, MAIN_NEURAL_BATCH_SIZE))
                        if self_100 is not None:
                            deg_vs_self_100_mae = _difference_stats(
                                cell["_seed_metrics_km"].get("mae"),
                                self_100["_seed_metrics_km"].get("mae"),
                                cell["metrics"]["mae"],
                                self_100["metrics"]["mae"],
                            )
                            if full_100 is not None and full_12p5 is not None:
                                s_c8 = cell["_seed_metrics_km"].get("mae", {})
                                s_c1 = self_100["_seed_metrics_km"].get("mae", {})
                                s_f8 = full_12p5["_seed_metrics_km"].get("mae", {})
                                s_f1 = full_100["_seed_metrics_km"].get("mae", {})
                                if s_c8 and set(s_c8) == set(s_c1) == set(s_f8) == set(s_f1):
                                    seeds = sorted(s_c8)
                                    dd_km = [(s_c8[s] - s_c1[s]) - (s_f8[s] - s_f1[s]) for s in seeds]
                                    excess_deg_vs_full_mae = describe_km(dd_km)
                                    excess_deg_vs_full_mae["paired_seeds"] = seeds

                    rows.append(
                        {
                            "scope": scope,
                            "method": cell["method"],
                            "variant": variant,
                            "label": label,
                            "stride": stride,
                            "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                            "batch_size": MAIN_NEURAL_BATCH_SIZE,
                            "train_windows": cell["train_or_ref_windows"],
                            "n": cell["n"],
                            "seeds": cell["seeds"],
                            "run_ids": cell["run_ids"],
                            "metrics": cell["metrics"],
                            "delta_mae_vs_full": delta_mae,
                            "delta_rmse_vs_full": delta_rmse,
                            "delta_debiased_rmse_vs_full": delta_debiased,
                            "delta_p95_abs_vs_full": delta_p95,
                            "degradation_mae_12p5_vs_100": deg_vs_self_100_mae,
                            "excess_degradation_mae_vs_full": excess_deg_vs_full_mae,
                        }
                    )

    return {
        "present": has_loo,
        "definition": (
            "Leave-One-Out orthogonal ablation on audio_ProtoKernelNet at batch_size=64 across 100% (stride=1) "
            "and 12.5% (stride=8); delta_MAE = MAE(variant) - MAE(Full audio_ProtoKernelNet), where positive "
            "values indicate error increase when removing that component."
        ),
        "rows": rows,
    }


def build_batch_sensitivity(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    bs16_variants = sorted(
        {
            variant
            for (_, variant, _, bs) in scope_map
            if bs == SENSITIVITY_NEURAL_BATCH_SIZE
        },
        key=lambda v: (
            PREFERRED_BATCH_SENSITIVITY_ORDER.index(v)
            if v in PREFERRED_BATCH_SENSITIVITY_ORDER
            else len(PREFERRED_BATCH_SENSITIVITY_ORDER),
            v,
        ),
    )
    bs16_strides = sorted(
        {
            stride
            for (_, _, stride, bs) in scope_map
            if bs == SENSITIVITY_NEURAL_BATCH_SIZE
        }
    )

    rows: list[dict[str, object]] = []
    for scope in ALL_SCOPES:
        for stride in bs16_strides:
            for variant in bs16_variants:
                cell_16 = scope_map.get((scope, variant, stride, SENSITIVITY_NEURAL_BATCH_SIZE))
                if cell_16 is None:
                    continue
                cell_64 = scope_map.get((scope, variant, stride, MAIN_NEURAL_BATCH_SIZE))
                delta_mae = None
                delta_rmse = None
                delta_debiased = None
                delta_p95 = None
                if cell_64 is not None:
                    delta_mae = _difference_stats(
                        cell_16["_seed_metrics_km"].get("mae"),
                        cell_64["_seed_metrics_km"].get("mae"),
                        cell_16["metrics"]["mae"],
                        cell_64["metrics"]["mae"],
                    )
                    delta_rmse = _difference_stats(
                        cell_16["_seed_metrics_km"].get("rmse"),
                        cell_64["_seed_metrics_km"].get("rmse"),
                        cell_16["metrics"]["rmse"],
                        cell_64["metrics"]["rmse"],
                    )
                    delta_debiased = _difference_stats(
                        cell_16["_seed_metrics_km"].get("debiased_rmse"),
                        cell_64["_seed_metrics_km"].get("debiased_rmse"),
                        cell_16["metrics"]["debiased_rmse"],
                        cell_64["metrics"]["debiased_rmse"],
                    )
                    delta_p95 = _difference_stats(
                        cell_16["_seed_metrics_km"].get("p95_abs"),
                        cell_64["_seed_metrics_km"].get("p95_abs"),
                        cell_16["metrics"]["p95_abs"],
                        cell_64["metrics"]["p95_abs"],
                    )

                win = cell_16["train_or_ref_windows"]
                steps_64 = effective_steps_per_epoch(int(win), MAIN_NEURAL_BATCH_SIZE) if isinstance(win, int) else None
                steps_16 = (
                    effective_steps_per_epoch(int(win), SENSITIVITY_NEURAL_BATCH_SIZE) if isinstance(win, int) else None
                )

                rows.append(
                    {
                        "scope": scope,
                        "method": cell_16["method"],
                        "network": cell_16["network"],
                        "variant": variant,
                        "stride": stride,
                        "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                        "train_windows": win,
                        "steps_per_epoch_bs64": steps_64,
                        "steps_per_epoch_bs16": steps_16,
                        "n_bs16": cell_16["n"],
                        "seeds_bs16": cell_16["seeds"],
                        "run_ids_bs16": cell_16["run_ids"],
                        "run_ids_bs64": cell_64["run_ids"] if cell_64 is not None else None,
                        "metrics_bs16": cell_16["metrics"],
                        "metrics_bs64": cell_64["metrics"] if cell_64 is not None else None,
                        "delta_mae_bs16_minus_bs64": delta_mae,
                        "delta_rmse_bs16_minus_bs64": delta_rmse,
                        "delta_debiased_rmse_bs16_minus_bs64": delta_debiased,
                        "delta_p95_abs_bs16_minus_bs64": delta_p95,
                    }
                )

    return {
        "present": bool(rows),
        "definition": (
            "Controlled gradient-step / batch-size sensitivity diagnostic comparing batch_size=16 vs "
            "main-matrix batch_size=64 at identical epochs=100, lr=3e-4, and window indices; "
            "delta_MAE = MAE(bs=16) - MAE(bs=64), where negative values indicate improvement from "
            "restoring ~4-5 gradient steps per epoch."
        ),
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


def render_main_matrix_markdown(payload: dict[str, object]) -> str:
    mm = payload["main_matrix"]
    lines: list[str] = [
        "# 专题 04 主实验矩阵与小样本退化汇总（`batch_size = 64` / 同预算 `periodic_blocked GRNN`）",
        "",
        f"- 核验状态：`{payload['status']}`；实验包：`{payload['pack']}`；总核验槽位数：`{len(payload['slots'])}`",
        "- 统计口径：距离误差统一以 `m` 展示（`summary.json` 同时保留原始 `km` 精度）；先对单种子求 `SCM Q1–Q4` 四象限等权均值或 `Q1–Q5` 五象限等权均值，再对多种子求均值与样本标准差 `sample_sd`（`ddof=1`；`n=1` 不估计标准差）。",
        f"- 距离分区定义：Near `< {NEAR_UPPER_KM:.2f} km`、Mid `{NEAR_UPPER_KM:.2f}–{FAR_LOWER_KM:.2f} km`、Far `>= {FAR_LOWER_KM:.2f} km`；同一象限跨所有模型与所有 `stride` 测试窗口 `source_segment_indices` 逐窗严格一致。",
        "- 隔离规则：`batch_size = 16` 敏感性槽位与 `wo_*` 消融槽位已严格隔离于主表之外。",
        "",
        "## 1. 四档采样率退化与 `log2(stride)` 斜率汇总表（MAE，单位：`m`）",
        "",
        "| 范围 | 模型 | `100%` (`s=1`) | `50%` (`s=2`) | `25%` (`s=4`) | `12.5%` (`s=8`) | `25% vs 100%` ΔMAE | `12.5% vs 100%` ΔMAE | 退化斜率 (`m / halving`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for deg in mm["degradation_summary"]:
        lines.append(
            f"| {deg['scope']} | `{deg['variant']}` | "
            f"{format_stat_m(deg['mae_100pct'])} | "
            f"{format_stat_m(deg['mae_50pct'])} | "
            f"{format_stat_m(deg['mae_25pct'])} | "
            f"{format_stat_m(deg['mae_12p5pct'])} | "
            f"{format_stat_m(deg['delta_mae_25_vs_100'], signed=True)} | "
            f"{format_stat_m(deg['delta_mae_12p5_vs_100'], signed=True)} | "
            f"{format_stat_m(deg['mae_degradation_slope_per_halving'], signed=True)} |"
        )

    lines.extend(
        [
            "",
            "## 2. 全五象限 + `SCM Q1–Q4` + `Q1–Q5` 分档全指标与 Near-Mid-Far 明细表（单位：`m`）",
            "",
            "| 范围 | 模型 | 密度 (`stride`) | 窗数 | n | MAE | RMSE | Debiased RMSE | Bias | P95 | Near MAE | Mid MAE | Far MAE |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in mm["rows"]:
        m = row["metrics"]
        win_str = str(row["train_or_ref_windows"]) if row["train_or_ref_windows"] is not None else "—"
        lines.append(
            f"| {row['scope']} | `{row['variant']}` | {row['nominal_ratio']} (`s={row['stride']}`) | "
            f"{win_str} | {row['n']} | "
            f"{format_stat_m(m['mae'])} | {format_stat_m(m['rmse'])} | "
            f"{format_stat_m(m['debiased_rmse'])} | {format_stat_m(m['bias'], signed=True)} | "
            f"{format_stat_m(m['p95_abs'])} | "
            f"{format_stat_m(m['near_mae'])} | {format_stat_m(m['mid_mae'])} | {format_stat_m(m['far_mae'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_proto_ablation_markdown(proto_ablation: dict[str, object]) -> str:
    lines: list[str] = [
        "# `audio_ProtoKernelNet` 四组件 Leave-One-Out 正交消融汇总（`100%` vs `12.5%`）",
        "",
        r"- 定义：$\Delta\text{MAE} = \text{MAE}(\text{variant}) - \text{MAE}(\text{Full } \texttt{audio\_ProtoKernelNet})$，正值表示剥离该组件后误差上升（即该组件的有效贡献）。",
        r"- 超额小样本退化：$\Delta\Delta\text{MAE}_{12.5\% - 100\%} = [\text{MAE}(\text{variant}, 12.5\%) - \text{MAE}(\text{variant}, 100\%)] - [\text{MAE}(\text{Full}, 12.5\%) - \text{MAE}(\text{Full}, 100\%)]$。",
        "",
        "| 范围 | 密度 (`stride`) | 消融配置 | n | MAE (`m`) | RMSE (`m`) | Debiased RMSE (`m`) | P95 (`m`) | ΔMAE vs Full | ΔRMSE vs Full | 12.5% vs 100% 退化 | 超额退化 ΔΔMAE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in proto_ablation["rows"]:
        m = row["metrics"]
        lines.append(
            f"| {row['scope']} | {row['nominal_ratio']} (`s={row['stride']}`) | `{row['label']}` | "
            f"{row['n']} | {format_stat_m(m['mae'])} | {format_stat_m(m['rmse'])} | "
            f"{format_stat_m(m['debiased_rmse'])} | {format_stat_m(m['p95_abs'])} | "
            f"{format_stat_m(row['delta_mae_vs_full'], signed=True)} | "
            f"{format_stat_m(row['delta_rmse_vs_full'], signed=True)} | "
            f"{format_stat_m(row['degradation_mae_12p5_vs_100'], signed=True)} | "
            f"{format_stat_m(row['excess_degradation_mae_vs_full'], signed=True)} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_batch_sensitivity_markdown(batch_sens: dict[str, object]) -> str:
    lines: list[str] = [
        "# 小样本梯度步数 / 批大小敏感性诊断汇总（`batch_size = 16` vs `batch_size = 64`）",
        "",
        r"- 定义：固定 `epochs = 100`、`lr = 3e-4` 与完全相同的抽稀训练窗口索引，仅将训练批大小从 `64` 降至 `16`；$\Delta\text{MAE} = \text{MAE}(\text{bs}=16) - \text{MAE}(\text{bs}=64)$（负值表示恢复每轮梯度步数降低了误差）。",
        "- 审计边界：所有 `bs=16` 槽位仅供本诊断表使用，严禁混入 `main_matrix` 或 `proto_ablation`。",
        "",
        "| 范围 | 密度 (`stride`) | 模型 | 窗数 (`steps@64 -> steps@16`) | `bs=64` MAE (`m`) | `bs=16` MAE (`m`) | `bs=16 - bs=64` ΔMAE | `bs=64` RMSE (`m`) | `bs=16` RMSE (`m`) | `bs=16 - bs=64` ΔRMSE |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in batch_sens["rows"]:
        m16 = row["metrics_bs16"]
        m64 = row["metrics_bs64"]
        if row["train_windows"] is not None:
            win_info = f"{row['train_windows']} ({row['steps_per_epoch_bs64']} -> {row['steps_per_epoch_bs16']})"
        else:
            win_info = "—"
        lines.append(
            f"| {row['scope']} | {row['nominal_ratio']} (`s={row['stride']}`) | `{row['variant']}` | "
            f"{win_info} | "
            f"{format_stat_m(m64['mae']) if m64 else '—'} | "
            f"{format_stat_m(m16['mae'])} | "
            f"{format_stat_m(row['delta_mae_bs16_minus_bs64'], signed=True)} | "
            f"{format_stat_m(m64['rmse']) if m64 else '—'} | "
            f"{format_stat_m(m16['rmse'])} | "
            f"{format_stat_m(row['delta_rmse_bs16_minus_bs64'], signed=True)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _flatten_main_matrix_csv(main_matrix: dict[str, object]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "scope",
        "method",
        "network",
        "variant",
        "family",
        "grnn_mode",
        "same_budget_as_neural",
        "batch_size",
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
        "near_mae_m_mean",
        "near_mae_m_sd",
        "mid_mae_m_mean",
        "mid_mae_m_sd",
        "far_mae_m_mean",
        "far_mae_m_sd",
        "delta_mae_vs_100pct_m_mean",
        "delta_mae_vs_100pct_m_sd",
        "delta_rmse_vs_100pct_m_mean",
        "delta_rmse_vs_100pct_m_sd",
        "mae_degradation_slope_m_per_halving_mean",
        "mae_degradation_slope_m_per_halving_sd",
        "run_ids",
    ]
    slope_lookup: dict[tuple[str, str], dict[str, object] | None] = {
        (str(d["scope"]), str(d["variant"])): d["mae_degradation_slope_per_halving"]
        for d in main_matrix["degradation_summary"]
    }
    out: list[dict[str, object]] = []
    for row in main_matrix["rows"]:
        m = row["metrics"]
        dm = row["delta_mae_vs_100pct"]
        dr = row["delta_rmse_vs_100pct"]
        slp = slope_lookup.get((str(row["scope"]), str(row["variant"])))
        flat: dict[str, object] = {
            "scope": row["scope"],
            "method": row["method"],
            "network": row["network"],
            "variant": row["variant"],
            "family": row["family"],
            "grnn_mode": row["grnn_mode"],
            "same_budget_as_neural": row["same_budget_as_neural"],
            "batch_size": row["batch_size"],
            "stride": row["stride"],
            "nominal_ratio": row["nominal_ratio"],
            "train_or_ref_windows": row["train_or_ref_windows"],
            "n": row["n"],
            "seeds": row["seeds"],
            "delta_mae_vs_100pct_m_mean": dm["mean_m"] if dm else None,
            "delta_mae_vs_100pct_m_sd": dm["sd_m"] if dm else None,
            "delta_rmse_vs_100pct_m_mean": dr["mean_m"] if dr else None,
            "delta_rmse_vs_100pct_m_sd": dr["sd_m"] if dr else None,
            "mae_degradation_slope_m_per_halving_mean": slp["mean_m"] if slp else None,
            "mae_degradation_slope_m_per_halving_sd": slp["sd_m"] if slp else None,
            "run_ids": row["run_ids"],
        }
        for mkey in METRIC_KEYS:
            flat[f"{mkey}_m_mean"] = m[mkey]["mean_m"]
            flat[f"{mkey}_m_sd"] = m[mkey]["sd_m"]
        out.append(flat)
    return out, columns


def _flatten_proto_ablation_csv(proto_ablation: dict[str, object]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "scope",
        "method",
        "variant",
        "label",
        "stride",
        "nominal_ratio",
        "batch_size",
        "train_windows",
        "n",
        "seeds",
        "mae_m_mean",
        "mae_m_sd",
        "rmse_m_mean",
        "rmse_m_sd",
        "debiased_rmse_m_mean",
        "p95_abs_m_mean",
        "near_mae_m_mean",
        "mid_mae_m_mean",
        "far_mae_m_mean",
        "delta_mae_vs_full_m_mean",
        "delta_mae_vs_full_m_sd",
        "delta_rmse_vs_full_m_mean",
        "delta_rmse_vs_full_m_sd",
        "degradation_mae_12p5_vs_100_m_mean",
        "degradation_mae_12p5_vs_100_m_sd",
        "excess_degradation_mae_vs_full_m_mean",
        "excess_degradation_mae_vs_full_m_sd",
        "run_ids",
    ]
    out: list[dict[str, object]] = []
    for row in proto_ablation["rows"]:
        m = row["metrics"]
        dm = row["delta_mae_vs_full"]
        dr = row["delta_rmse_vs_full"]
        deg = row["degradation_mae_12p5_vs_100"]
        ex = row["excess_degradation_mae_vs_full"]
        out.append(
            {
                "scope": row["scope"],
                "method": row["method"],
                "variant": row["variant"],
                "label": row["label"],
                "stride": row["stride"],
                "nominal_ratio": row["nominal_ratio"],
                "batch_size": row["batch_size"],
                "train_windows": row["train_windows"],
                "n": row["n"],
                "seeds": row["seeds"],
                "mae_m_mean": m["mae"]["mean_m"],
                "mae_m_sd": m["mae"]["sd_m"],
                "rmse_m_mean": m["rmse"]["mean_m"],
                "rmse_m_sd": m["rmse"]["sd_m"],
                "debiased_rmse_m_mean": m["debiased_rmse"]["mean_m"],
                "p95_abs_m_mean": m["p95_abs"]["mean_m"],
                "near_mae_m_mean": m["near_mae"]["mean_m"],
                "mid_mae_m_mean": m["mid_mae"]["mean_m"],
                "far_mae_m_mean": m["far_mae"]["mean_m"],
                "delta_mae_vs_full_m_mean": dm["mean_m"] if dm else None,
                "delta_mae_vs_full_m_sd": dm["sd_m"] if dm else None,
                "delta_rmse_vs_full_m_mean": dr["mean_m"] if dr else None,
                "delta_rmse_vs_full_m_sd": dr["sd_m"] if dr else None,
                "degradation_mae_12p5_vs_100_m_mean": deg["mean_m"] if deg else None,
                "degradation_mae_12p5_vs_100_m_sd": deg["sd_m"] if deg else None,
                "excess_degradation_mae_vs_full_m_mean": ex["mean_m"] if ex else None,
                "excess_degradation_mae_vs_full_m_sd": ex["sd_m"] if ex else None,
                "run_ids": row["run_ids"],
            }
        )
    return out, columns


def _flatten_batch_sensitivity_csv(batch_sens: dict[str, object]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "scope",
        "method",
        "network",
        "variant",
        "stride",
        "nominal_ratio",
        "train_windows",
        "steps_per_epoch_bs64",
        "steps_per_epoch_bs16",
        "n_bs16",
        "seeds_bs16",
        "bs64_mae_m_mean",
        "bs64_mae_m_sd",
        "bs16_mae_m_mean",
        "bs16_mae_m_sd",
        "delta_mae_bs16_minus_bs64_m_mean",
        "delta_mae_bs16_minus_bs64_m_sd",
        "bs64_rmse_m_mean",
        "bs64_rmse_m_sd",
        "bs16_rmse_m_mean",
        "bs16_rmse_m_sd",
        "delta_rmse_bs16_minus_bs64_m_mean",
        "delta_rmse_bs16_minus_bs64_m_sd",
        "run_ids_bs16",
        "run_ids_bs64",
    ]
    out: list[dict[str, object]] = []
    for row in batch_sens["rows"]:
        m16 = row["metrics_bs16"]
        m64 = row["metrics_bs64"]
        dm = row["delta_mae_bs16_minus_bs64"]
        dr = row["delta_rmse_bs16_minus_bs64"]
        out.append(
            {
                "scope": row["scope"],
                "method": row["method"],
                "network": row["network"],
                "variant": row["variant"],
                "stride": row["stride"],
                "nominal_ratio": row["nominal_ratio"],
                "train_windows": row["train_windows"],
                "steps_per_epoch_bs64": row["steps_per_epoch_bs64"],
                "steps_per_epoch_bs16": row["steps_per_epoch_bs16"],
                "n_bs16": row["n_bs16"],
                "seeds_bs16": row["seeds_bs16"],
                "bs64_mae_m_mean": m64["mae"]["mean_m"] if m64 else None,
                "bs64_mae_m_sd": m64["mae"]["sd_m"] if m64 else None,
                "bs16_mae_m_mean": m16["mae"]["mean_m"],
                "bs16_mae_m_sd": m16["mae"]["sd_m"],
                "delta_mae_bs16_minus_bs64_m_mean": dm["mean_m"] if dm else None,
                "delta_mae_bs16_minus_bs64_m_sd": dm["sd_m"] if dm else None,
                "bs64_rmse_m_mean": m64["rmse"]["mean_m"] if m64 else None,
                "bs64_rmse_m_sd": m64["rmse"]["sd_m"] if m64 else None,
                "bs16_rmse_m_mean": m16["rmse"]["mean_m"],
                "bs16_rmse_m_sd": m16["rmse"]["sd_m"],
                "delta_rmse_bs16_minus_bs64_m_mean": dr["mean_m"] if dr else None,
                "delta_rmse_bs16_minus_bs64_m_sd": dr["sd_m"] if dr else None,
                "run_ids_bs16": row["run_ids_bs16"],
                "run_ids_bs64": row["run_ids_bs64"],
            }
        )
    return out, columns


def summarize_topic04(
    ledger_path: Path,
    output_dir: Path,
    *,
    project_root: Path = PROJECT,
) -> dict[str, object]:
    """Audit Topic 04 ledger & runs and emit summary artifacts; raises ValueError on audit failure."""
    resolved_project = project_root.resolve()
    data_root = (resolved_project / "output" / "data").resolve()
    output = output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    existing = [name for name in ALL_OUTPUT_FILENAMES if (output / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing summary artifacts in {output}: {existing}")

    sources: dict[str, dict] = {}
    errors: list[dict[str, object]] = []
    ledger_raw: object = None
    normalized_slots: list[dict[str, object]] = []
    base_windows = dict(CANONICAL_BASE_TRAIN_WINDOWS)
    test_windows = dict(CANONICAL_TEST_WINDOWS)
    expected_epochs = CANONICAL_EPOCHS

    try:
        ledger_raw = read_evidence_json(ledger_path, sources)
        normalized_slots, base_windows, test_windows, expected_epochs = validate_ledger(ledger_raw)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        errors.append({"scope": "ledger", "error": f"{type(exc).__name__}: {exc}"})

    verified_slots: list[dict[str, object]] = []
    if not errors:
        if not data_root.is_dir():
            errors.append({"scope": "data_root", "error": f"Missing output/data directory: {data_root}"})
        else:
            for slot in normalized_slots:
                try:
                    verified_slots.append(
                        verify_slot(
                            slot,
                            data_root,
                            base_windows,
                            sources,
                            test_windows=test_windows,
                            expected_epochs=expected_epochs,
                        )
                    )
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    errors.append({"scope": "slot", "slot": slot, "error": f"{type(exc).__name__}: {exc}"})

    quadrant_identities: dict[str, dict[str, object]] = {}
    budget_audit: list[dict[str, object]] = []
    if not errors:
        try:
            quadrant_identities, budget_audit = verify_cross_slot_consistency(verified_slots, base_windows)
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({"scope": "cross_slot_consistency", "error": f"{type(exc).__name__}: {exc}"})

    slot_budget_records = [
        {
            "run_id": r["run_id"],
            "quadrant": r["quadrant"],
            "method": r["method"],
            "network": r["network"],
            "variant": r["variant"],
            "group": r["group"],
            "seed": r["seed"],
            "stride": r["stride"],
            "batch_size": r["batch_size"],
            "epochs": r["epochs"],
            "train_or_ref_windows": r["train_or_ref_windows"],
            "expected_same_budget_windows": r["expected_same_budget_windows"],
            "test_samples": r["test_samples"],
            "near_samples": r["near_samples"],
            "mid_samples": r["mid_samples"],
            "far_samples": r["far_samples"],
            "test_indices_sha256": r["test_indices_sha256"],
        }
        for r in verified_slots
    ]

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
        "slot_audits": slot_budget_records,
        "errors": errors,
        "sources": list(sources.values()),
    }
    write_json(output / "diagnostics.json", diagnostics_payload)
    if errors:
        joined = "; ".join(str(item["error"]) for item in errors)
        raise ValueError(f"Topic 04 audit failed with {len(errors)} error(s): {joined}")

    scope_map, quadrant_rows, equal_weight_rows = build_scope_cells(verified_slots)
    main_matrix = build_main_matrix(scope_map)
    proto_ablation = build_proto_ablation(scope_map)
    batch_sens = build_batch_sensitivity(scope_map)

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
                "range_zones_km": {
                    "near": f"< {NEAR_UPPER_KM:.2f}",
                    "mid": f"[{NEAR_UPPER_KM:.2f}, {FAR_LOWER_KM:.2f})",
                    "far": f">= {FAR_LOWER_KM:.2f}",
                },
            },
            "ledger": ledger_raw,
            "quadrant_test_identities": quadrant_identities,
            "window_budget_audit": budget_audit,
            "slots": verified_slots,
            "quadrant_summary": quadrant_rows,
            "equal_weight_summary": equal_weight_rows,
            "main_matrix": main_matrix,
            "proto_ablation": proto_ablation,
            "batch_sensitivity": batch_sens,
            "sources": list(sources.values()),
        }
    )
    assert isinstance(clean_payload, dict)

    write_json(output / "summary.json", clean_payload)
    mm_rows, mm_cols = _flatten_main_matrix_csv(clean_payload["main_matrix"])
    write_csv(output / "main_matrix.csv", mm_rows, mm_cols)
    (output / "main_matrix.md").write_text(render_main_matrix_markdown(clean_payload), encoding="utf-8")

    if clean_payload["proto_ablation"]["present"]:
        pa_rows, pa_cols = _flatten_proto_ablation_csv(clean_payload["proto_ablation"])
        write_csv(output / "proto_ablation.csv", pa_rows, pa_cols)
        (output / "proto_ablation.md").write_text(
            render_proto_ablation_markdown(clean_payload["proto_ablation"]),
            encoding="utf-8",
        )

    if clean_payload["batch_sensitivity"]["present"]:
        bs_rows, bs_cols = _flatten_batch_sensitivity_csv(clean_payload["batch_sensitivity"])
        write_csv(output / "batch_sensitivity.csv", bs_rows, bs_cols)
        (output / "batch_sensitivity.md").write_text(
            render_batch_sensitivity_markdown(clean_payload["batch_sensitivity"]),
            encoding="utf-8",
        )

    return clean_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--ledger", type=Path, required=True, help="Path to explicit Topic 04 JSON ledger")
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
    try:
        payload = summarize_topic04(args.ledger, args.output_dir, project_root=args.project_root)
    except ValueError as exc:
        print(
            f"FAIL: {exc}; see {args.output_dir.resolve() / 'diagnostics.json'}",
            file=sys.stderr,
        )
        return 1
    print(f"PASS: verified {len(payload['slots'])} Topic 04 slot(s) -> {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
