#!/usr/bin/env python3
"""Pure-stdlib Topic 10 complete field methods vs CPK-Net cross-density auditor and summarizer.

Audits Topic 10 strict window-aligned matrices across two execution modes:
- ``--mode endpoints`` (96 slots = 48 new [36 nativeq_target + 12 base_pack] +
  48 reused [36 topic02_reused + 12 topic06_reused]) on strides {1, 8} (100% vs 12.5%).
- ``--mode full4`` (192 slots = 132 new [108 nativeq_target + 24 base_pack] +
  60 reused [36 topic02_reused + 24 topic06_reused]) on strides {1, 2, 4, 8}.

Strictly uses Python standard library + pure-stdlib helpers in ``scripts.remote_workflow``
and ``scripts.data_processing.native_q_contract`` (zero torch/numpy/scipy/h5py/matplotlib).
Directly reuses ``_zone_decomposition``, ``compute_zone_metrics``, ``PredictionRow``,
``NEAR_UPPER_KM``, and ``FAR_LOWER_KM`` from ``topic07_full_matrix_summary``.
Refuses to write inside any protected historical summary directory.

CLI::

    python3 -B scripts/remote_workflow/topic10_complete_sparse_summary.py \\
        --ledger PATH \\
        --sample-identity PATH \\
        --mode {endpoints,full4} \\
        [--output-dir PATH] \\
        [--project-root PATH] \\
        [--runs-root PATH] \\
        [--historical-cpk-q1-q2-ledger PATH]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct
import sys

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.data_processing.native_q_contract import (
    Q_CONTRACTS,
    SUPPORTED_SUBSAMPLE_STRIDES,
    compact_int_sha256,
)
from scripts.remote_workflow.metrics_contract import (
    PredictionRow,
    compute_prediction_metrics,
    parse_prediction_bytes,
)
from scripts.remote_workflow.paper_study import DELIVERY, plan_sha256, verify_study_delivery
from scripts.remote_workflow.topic06_bridge_sota_summary import (
    STRIDE_RATIO_LABELS,
    describe_km,
    describe_ratio,
    format_stat_m,
    parse_strict_json,
    read_evidence_bytes,
    read_evidence_json,
    write_csv,
    write_json,
)
from scripts.remote_workflow.topic07_full_matrix_summary import (
    FAR_LOWER_KM,
    NEAR_UPPER_KM,
    _zone_decomposition,
    compute_zone_metrics,
)
from scripts.remote_workflow.topic10_complete_sparse_presets import (
    ALIGNED_CPK_PROTOCOLS,
    COMPLETE_MODELS,
    FROZEN_LIVE_SCM_CACHE_KEYS,
    NATIVE_Q_PREPARED_DATA,
    PROTOCOLS,
    SEEDS,
)

DEFAULT_OUTPUT_REL = Path("output/data/topic10-complete-sparse-summary")
DEFAULT_OUTPUT_DIR = PROJECT / DEFAULT_OUTPUT_REL

PROTECTED_OUTPUT_REL_DIRS: tuple[str, ...] = (
    "output/data/topic02-review-20261109",
    "output/data/topic02-full-methods-20261109",
    "output/data/topic06-bridge-sota-summary",
    "output/data/topic07-full-matrix-summary",
    "output/data/topic08-supplemental-summary",
    "output/data/topic09-field-baselines-summary",
)
PROTECTED_OUTPUT_DIRS: tuple[Path, ...] = tuple(
    (PROJECT / rel).resolve() for rel in PROTECTED_OUTPUT_REL_DIRS
)

EXPECTED_NATIVE_Q_MANIFEST_SHA256: str = str(NATIVE_Q_PREPARED_DATA["manifest"]["sha256"])

ALL_MODELS: tuple[str, ...] = ("CPK-Net", *COMPLETE_MODELS)
MODEL_ORDER: dict[str, int] = {m: idx for idx, m in enumerate(ALL_MODELS)}
PROTOCOL_ORDER: dict[str, int] = {q: idx for idx, q in enumerate(PROTOCOLS)}

PROTOCOL_DIRECTION: dict[str, str] = {
    "Q1": "forward",
    "Q2": "reverse",
    "Q3": "forward",
    "Q4": "reverse",
}

SCOPES: tuple[str, ...] = (
    "Q1",
    "Q2",
    "Q3",
    "Q4",
    "Forward_Q1_Q3",
    "Reverse_Q2_Q4",
    "Macro_Q1_Q4",
)
SCOPE_PROTOCOLS: dict[str, tuple[str, ...]] = {
    "Q1": ("Q1",),
    "Q2": ("Q2",),
    "Q3": ("Q3",),
    "Q4": ("Q4",),
    "Forward_Q1_Q3": ("Q1", "Q3"),
    "Reverse_Q2_Q4": ("Q2", "Q4"),
    "Macro_Q1_Q4": ("Q1", "Q2", "Q3", "Q4"),
}

MODE_STRIDES: dict[str, tuple[int, ...]] = {
    "endpoints": (1, 8),
    "full4": (1, 2, 4, 8),
}

EXPECTED_MODE_COUNTS: dict[str, dict[str, int]] = {
    "endpoints": {
        "total": 96,
        "new": 48,
        "new_nativeq": 36,
        "new_base_pack": 12,
        "reused": 48,
        "reused_topic02": 36,
        "reused_topic06": 12,
        "historical_cpk_q1_q2": 12,
    },
    "full4": {
        "total": 192,
        "new": 132,
        "new_nativeq": 108,
        "new_base_pack": 24,
        "reused": 60,
        "reused_topic02": 36,
        "reused_topic06": 24,
        "historical_cpk_q1_q2": 24,
    },
}

EXPECTED_ALIGNED_TRAIN_WINDOWS: dict[str, dict[int, int]] = {
    "Q1": {1: 630, 2: 316, 4: 159, 8: 80},
    "Q2": {1: 550, 2: 276, 4: 139, 8: 70},
    "Q3": {1: 560, 2: 281, 4: 141, 8: 71},
    "Q4": {1: 480, 2: 241, 4: 121, 8: 61},
}

EXPECTED_HISTORICAL_Q1_Q2_TRAIN_WINDOWS: dict[str, dict[int, int]] = {
    "Q1": {1: 640, 2: 321, 4: 161, 8: 81},
    "Q2": {1: 560, 2: 281, 4: 141, 8: 71},
}

EXPECTED_VAL_WINDOWS: dict[str, int] = {
    "Q1": 160,
    "Q2": 140,
    "Q3": 160,
    "Q4": 140,
}

EXPECTED_TEST_SAMPLES: dict[str, int] = {
    "Q1": 700,
    "Q2": 800,
    "Q3": 700,
    "Q4": 800,
}

# Cross-check Q_CONTRACTS consistency at import time
for _q, (_pool, _tr, _va, _te, _purged, _win_s) in Q_CONTRACTS.items():
    assert EXPECTED_ALIGNED_TRAIN_WINDOWS[_q][1] == _tr - _purged
    assert EXPECTED_VAL_WINDOWS[_q] == _va
    assert EXPECTED_TEST_SAMPLES[_q] == _te

METHOD_SPECS: dict[str, dict[str, object]] = {
    "CPK-Net": {
        "channel": "base_pack",
        "parameter_count": 168084,
        "batch_size": 16,
        "target_epochs": 100,
        "pretrain_domain": "none",
        "pretrain_samples": 0,
        "pretrain_epochs": 0,
        "drop_last_singleton_tail_rule": True,
        "notes": "SCM complex_BridgeProtoNet Full (bs=16, drop_last when N_tr > 16 and N_tr % 16 == 1, i.e. Q4 @ 50%).",
    },
    "ACA_Author": {
        "channel": "nativeq_target",
        "parameter_count": 40502545,
        "batch_size": 32,
        "target_epochs": 100,
        "pretrain_domain": "none",
        "pretrain_samples": 0,
        "pretrain_epochs": 0,
        "drop_last_singleton_tail_rule": False,
        "notes": "21-element 0-750 Hz Log-Mel + GCC-PHAT from-scratch training (Adam lr=1e-4, bs=32, drop_last=False).",
    },
    "LD_Paper": {
        "channel": "nativeq_target",
        "parameter_count": 30017573,
        "batch_size": 64,
        "target_epochs": 100,
        "pretrain_domain": "KRAKEN_sim_0.5_10km",
        "pretrain_samples": 47817,
        "pretrain_val_samples": 5313,
        "pretrain_epochs": 20,
        "drop_last_singleton_tail_rule": False,
        "notes": "KRAKEN simulation pretraining (47,817 train + 5,313 val = 53,130 samples, 165 classes, 20 ep); target finetune (bs=64).",
    },
    "MTCL_Paper": {
        "channel": "nativeq_target",
        "parameter_count": 12288771,
        "trainable_finetune_params": 348801,
        "all_three_task_heads_params": 1046403,
        "batch_size": 200,
        "target_epochs": 100,
        "pretrain_domain": "dual_env_sim_1_10km",
        "pretrain_samples": 32440,
        "pretrain_val_pairs": 3600,
        "pretrain_epochs": 200,
        "drop_last_singleton_tail_rule": False,
        "notes": (
            "Dual-env simulation pretraining (32,440 train pairs + 3,600 val pairs, 200 ep); "
            "ResNet18 backbone, BN, head_p, and head_sps frozen in target finetune "
            "(only head_s=348,801 trainable; all three task heads total 1,046,403; bs=200)."
        ),
    },
}

CANONICAL_EPOCHS = 100
NATIVEQ_METRIC_ABS_TOL_KM = 1.1e-6
BASE_PACK_METRIC_TOL = 1e-9
ORTHOGONAL_DECOMP_TOL = 1e-9

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+\-]*$")

CPK_MODEL_NAME = "scm_complex_bridge_proto_net_range"
CPK_PARAM_COUNT = 168084

SLOT_MATRIX_COLUMNS: list[str] = [
    "run_id",
    "source_origin",
    "channel",
    "model",
    "protocol",
    "direction",
    "stride",
    "density_label",
    "seed",
    "epochs",
    "batch_size",
    "parameter_count",
    "full_train_windows",
    "active_train_windows",
    "val_windows",
    "test_samples",
    "total_label_retention",
    "val_share_of_used_labels",
    "steps_per_epoch",
    "tail_batch_size",
    "total_updates",
    "near_samples",
    "mid_samples",
    "far_samples",
    "mae_m",
    "rmse_m",
    "debiased_rmse_m",
    "bias_m",
    "abs_bias_m",
    "bias_energy_share",
    "p95_abs_m",
    "max_error_m",
    "mape_pct",
    "near_mae_m",
    "mid_mae_m",
    "far_mae_m",
    "near_rmse_m",
    "mid_rmse_m",
    "far_rmse_m",
    "near_debiased_rmse_m",
    "mid_debiased_rmse_m",
    "far_debiased_rmse_m",
    "near_bias_m",
    "mid_bias_m",
    "far_bias_m",
    "near_abs_bias_m",
    "mid_abs_bias_m",
    "far_abs_bias_m",
    "train_ids_sha256",
    "val_ids_sha256",
    "heldout_ids_sha256",
    "train_label_sha256",
    "val_label_sha256",
    "heldout_label_sha256",
    "mapping_source",
    "code_or_source_sha256",
]

AGGREGATED_METRICS_COLUMNS: list[str] = [
    "scope",
    "model",
    "stride",
    "density_label",
    "n_seeds",
    "mae_mean_m",
    "mae_sd_m",
    "rmse_mean_m",
    "rmse_sd_m",
    "debiased_rmse_mean_m",
    "debiased_rmse_sd_m",
    "bias_mean_m",
    "bias_sd_m",
    "abs_bias_mean_m",
    "abs_bias_sd_m",
    "bias_energy_share_mean",
    "near_mae_mean_m",
    "near_mae_sd_m",
    "mid_mae_mean_m",
    "mid_mae_sd_m",
    "far_mae_mean_m",
    "far_mae_sd_m",
    "near_bias_mean_m",
    "mid_bias_mean_m",
    "far_bias_mean_m",
    "delta_vs_100pct_mae_mean_m",
    "delta_vs_100pct_mae_sd_m",
]

PAIRED_DIFFERENCES_COLUMNS: list[str] = [
    "scope",
    "comparator",
    "stride",
    "density_label",
    "n_seeds",
    "diff_mae_mean_m",
    "diff_mae_sd_m",
    "diff_seed_2026_m",
    "diff_seed_2027_m",
    "diff_seed_2028_m",
    "cpk_wins_count",
    "sign_consistent",
    "comparator_overtakes_cpk",
]

DEGRADATION_SLOPES_COLUMNS: list[str] = [
    "scope",
    "model",
    "n_seeds",
    "slope_mae_mean_m_per_halving",
    "slope_mae_sd_m_per_halving",
    "mae_100pct_mean_m",
    "mae_12p5pct_mean_m",
    "total_degradation_m",
    "total_degradation_pct",
    "slope_r2_mean",
]

WINDOW_SENSITIVITY_COLUMNS: list[str] = [
    "protocol",
    "stride",
    "density_label",
    "comparison_type",
    "old_train_windows",
    "new_train_windows",
    "shared_train_windows",
    "old_only_windows",
    "new_only_windows",
    "n_seeds",
    "old_mae_mean_m",
    "old_mae_sd_m",
    "new_mae_mean_m",
    "new_mae_sd_m",
    "delta_new_minus_old_mean_m",
    "delta_new_minus_old_sd_m",
    "delta_seed_2026_m",
    "delta_seed_2027_m",
    "delta_seed_2028_m",
]

METHOD_BUDGETS_COLUMNS: list[str] = [
    "model",
    "protocol",
    "stride",
    "density_label",
    "parameter_count",
    "pretrain_domain",
    "pretrain_samples",
    "pretrain_epochs",
    "batch_size",
    "target_epochs",
    "active_train_windows",
    "val_windows",
    "full_train_plus_val",
    "total_label_retention",
    "val_share_of_used_labels",
    "steps_per_epoch",
    "tail_batch_size",
    "total_updates",
    "full_batch_degenerated",
]

OUTPUT_FILENAMES: tuple[str, ...] = (
    "summary.json",
    "new_slots.csv",
    "reused_anchors.csv",
    "complete_methods_matrix.csv",
    "aggregated_metrics.csv",
    "aggregated_metrics.md",
    "paired_differences.csv",
    "paired_differences.md",
    "degradation_slopes.csv",
    "degradation_slopes.md",
    "window_sensitivity_q1_q2.csv",
    "window_sensitivity_q1_q2.md",
    "method_budgets.csv",
    "method_budgets.md",
)


# ---------------------------------------------------------------------------
# Basic validation, safety, hashing, and math utilities
# ---------------------------------------------------------------------------


def assert_safe_output_dir(output_dir: Path, *, project_root: Path | None = None) -> Path:
    """Reject writing into or inside any protected historical summary directory."""
    resolved = output_dir.resolve()
    protected_paths = list(PROTECTED_OUTPUT_DIRS)
    if project_root is not None:
        root_resolved = project_root.resolve()
        for rel in PROTECTED_OUTPUT_REL_DIRS:
            candidate = (root_resolved / rel).resolve()
            if candidate not in protected_paths:
                protected_paths.append(candidate)
    for protected in protected_paths:
        if resolved == protected or resolved.is_relative_to(protected):
            raise ValueError(
                f"Refusing to write inside protected historical summary directory {protected}: {resolved}"
            )
    return resolved


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _float64_sha256(values: list[float]) -> str:
    payload = struct.pack(f"<{len(values)}d", *(float(v) for v in values))
    return hashlib.sha256(payload).hexdigest()


def _float32_sha256(values: list[float]) -> str:
    payload = struct.pack(f"<{len(values)}f", *(float(v) for v in values))
    return hashlib.sha256(payload).hexdigest()


def _require_hex64(value: object, label: str) -> str:
    if not isinstance(value, str) or not HEX64_RE.fullmatch(value):
        raise ValueError(f"{label} must be a 64-char lowercase SHA256 hex digest, got {value!r}")
    return value


def _require_run_id(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or not RUN_ID_RE.fullmatch(value) or value in {".", ".."}:
        raise ValueError(f"{label} must be a valid single-segment run_id, got {value!r}")
    return value


def _require_int(value: object, label: str, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise ValueError(f"{label} must be an integer, got {value!r} ({type(value).__name__})")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be >= {minimum}, got {value}")
    return value


def _require_finite_float(value: object, label: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if nonnegative and out < 0.0:
        raise ValueError(f"{label} must be nonnegative, got {out!r}")
    return out


def _required_single_glob(directory: Path, pattern: str, label: str) -> Path:
    if not directory.is_dir():
        raise ValueError(f"Missing directory for {label}: {directory}")
    matches = sorted(
        p for p in directory.glob(pattern) if not p.name.startswith("._") and p.is_file()
    )
    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 file matching {pattern} for {label} in {directory}, found {len(matches)}")
    return matches[0]


def compute_method_step_budget(model: str, active_train_windows: int, target_epochs: int = CANONICAL_EPOCHS) -> dict[str, object]:
    """Compute exact per-epoch steps, tail batch size, total updates, and full-batch degeneration."""
    spec = METHOD_SPECS[model]
    batch_size = int(spec["batch_size"])
    drop_last_rule = bool(spec["drop_last_singleton_tail_rule"])
    tail_batch_size = active_train_windows % batch_size
    drop_last = drop_last_rule and active_train_windows > batch_size and tail_batch_size == 1
    if drop_last:
        steps_per_epoch = active_train_windows // batch_size
    else:
        steps_per_epoch = (active_train_windows + batch_size - 1) // batch_size
    total_updates = steps_per_epoch * target_epochs
    return {
        "batch_size": batch_size,
        "steps_per_epoch": steps_per_epoch,
        "tail_batch_size": tail_batch_size,
        "drop_last_singleton_tail": drop_last,
        "total_updates": total_updates,
        "full_batch_degenerated": steps_per_epoch == 1,
    }


def _ols_slope_and_r2(x_vals: list[float], y_vals: list[float]) -> tuple[float, float | None]:
    """Exact ordinary least-squares slope and R^2 (returns R^2=None when len < 3)."""
    n = len(x_vals)
    if n != len(y_vals) or n < 2:
        raise ValueError("OLS requires equal-length x and y sequences of length >= 2")
    x_mean = math.fsum(x_vals) / n
    y_mean = math.fsum(y_vals) / n
    s_xx = math.fsum((x - x_mean) ** 2 for x in x_vals)
    if s_xx <= 0.0:
        raise ValueError("OLS x values must not be constant")
    s_xy = math.fsum((x - x_mean) * (y - y_mean) for x, y in zip(x_vals, y_vals))
    slope = s_xy / s_xx
    if n < 3:
        return slope, None
    intercept = y_mean - slope * x_mean
    ss_tot = math.fsum((y - y_mean) ** 2 for y in y_vals)
    ss_res = math.fsum((y - (intercept + slope * x)) ** 2 for x, y in zip(x_vals, y_vals))
    if ss_tot <= 1e-15:
        r2 = 1.0
    else:
        r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot))
    return slope, r2


# ---------------------------------------------------------------------------
# Ledger & sample-identity manifest validation
# ---------------------------------------------------------------------------


def _normalize_run_entry(raw: object, *, label: str, expected_origin: str | None) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a JSON object")
    run_id = _require_run_id(raw.get("run_id"), f"{label}.run_id")
    channel = raw.get("channel")
    if channel not in ("nativeq_target", "base_pack"):
        raise ValueError(f"{label}.channel must be 'nativeq_target' or 'base_pack', got {channel!r}")
    model = raw.get("model")
    if model not in ALL_MODELS:
        raise ValueError(f"{label}.model must be one of {ALL_MODELS}, got {model!r}")
    protocol = raw.get("protocol")
    if protocol not in PROTOCOLS:
        raise ValueError(f"{label}.protocol must be one of {PROTOCOLS}, got {protocol!r}")
    stride = _require_int(raw.get("stride"), f"{label}.stride")
    if stride not in SUPPORTED_SUBSAMPLE_STRIDES:
        raise ValueError(f"{label}.stride must be in {SUPPORTED_SUBSAMPLE_STRIDES}, got {stride!r}")
    seed = _require_int(raw.get("seed"), f"{label}.seed")
    if seed not in SEEDS:
        raise ValueError(f"{label}.seed must be in {SEEDS}, got {seed!r}")

    if expected_origin == "topic10_new":
        source_origin = raw.get("source_origin", "topic10_new")
        if source_origin != "topic10_new":
            raise ValueError(f"{label}.source_origin in new_runs must be 'topic10_new', got {source_origin!r}")
    else:
        source_origin = raw.get("source_origin")
        if source_origin not in ("topic02_reused", "topic06_reused"):
            raise ValueError(
                f"{label}.source_origin in reused_runs must be 'topic02_reused' or 'topic06_reused', "
                f"got {source_origin!r}"
            )

    # Enforce strict channel / model / protocol / stride / origin mapping
    expected_channel = METHOD_SPECS[model]["channel"]
    if channel != expected_channel:
        raise ValueError(f"{label}: model {model!r} requires channel {expected_channel!r}, got {channel!r}")
    if model == "CPK-Net":
        if protocol in ALIGNED_CPK_PROTOCOLS:
            if source_origin != "topic10_new":
                raise ValueError(f"{label}: aligned CPK-Net on {protocol} must belong to new_runs ('topic10_new')")
        else:
            if source_origin != "topic06_reused":
                raise ValueError(f"{label}: CPK-Net on {protocol} must belong to reused_runs ('topic06_reused')")
    else:
        if stride == 1:
            if source_origin != "topic02_reused":
                raise ValueError(f"{label}: {model} stride=1 must belong to reused_runs ('topic02_reused')")
        else:
            if source_origin != "topic10_new":
                raise ValueError(f"{label}: {model} stride={stride} must belong to new_runs ('topic10_new')")

    return {
        "run_id": run_id,
        "source_origin": source_origin,
        "channel": channel,
        "model": model,
        "protocol": protocol,
        "stride": stride,
        "seed": seed,
    }


def _normalize_historical_entry(raw: object, *, label: str) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a JSON object")
    run_id = _require_run_id(raw.get("run_id"), f"{label}.run_id")
    protocol = raw.get("protocol")
    if protocol not in ALIGNED_CPK_PROTOCOLS:
        raise ValueError(f"{label}.protocol must be Q1 or Q2, got {protocol!r}")
    stride = _require_int(raw.get("stride"), f"{label}.stride")
    if stride not in SUPPORTED_SUBSAMPLE_STRIDES:
        raise ValueError(f"{label}.stride must be in {SUPPORTED_SUBSAMPLE_STRIDES}, got {stride!r}")
    seed = _require_int(raw.get("seed"), f"{label}.seed")
    if seed not in SEEDS:
        raise ValueError(f"{label}.seed must be in {SEEDS}, got {seed!r}")
    return {
        "run_id": run_id,
        "protocol": protocol,
        "stride": stride,
        "seed": seed,
    }


def load_and_validate_ledger(
    ledger_path: Path,
    *,
    mode: str,
    sources: dict[str, dict],
    historical_ledger_path: Path | None = None,
) -> dict[str, object]:
    """Load, validate, and mode-filter the Topic 10 run ledger."""
    if mode not in MODE_STRIDES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(MODE_STRIDES)}")
    active_strides = MODE_STRIDES[mode]
    raw = read_evidence_json(ledger_path, sources)
    if not isinstance(raw, dict):
        raise ValueError(f"Ledger must be a JSON object: {ledger_path}")
    if _require_int(raw.get("schema_version"), "ledger.schema_version") != 1:
        raise ValueError(f"Ledger schema_version must be 1, got {raw.get('schema_version')!r}")

    anchors_raw = raw.get("frozen_anchors")
    if not isinstance(anchors_raw, dict):
        raise ValueError("Ledger missing 'frozen_anchors' object")
    code_sha = _require_hex64(anchors_raw.get("topic10_code_sha256"), "frozen_anchors.topic10_code_sha256")
    source_sha = _require_hex64(anchors_raw.get("topic10_source_sha256"), "frozen_anchors.topic10_source_sha256")
    uv_lock_sha = _require_hex64(anchors_raw.get("uv_lock_sha256"), "frozen_anchors.uv_lock_sha256")
    gates_raw = anchors_raw.get("gates")
    if not isinstance(gates_raw, dict) or set(gates_raw) != set(COMPLETE_MODELS):
        raise ValueError(f"frozen_anchors.gates must map exactly {list(COMPLETE_MODELS)}")
    gates: dict[str, dict[str, str]] = {}
    gate_run_ids: set[str] = set()
    for model in COMPLETE_MODELS:
        grec = gates_raw[model]
        if not isinstance(grec, dict):
            raise ValueError(f"frozen_anchors.gates[{model!r}] must be an object")
        gid = _require_run_id(grec.get("run_id"), f"frozen_anchors.gates.{model}.run_id")
        gsha = _require_hex64(grec.get("report_sha256"), f"frozen_anchors.gates.{model}.report_sha256")
        if gid in gate_run_ids:
            raise ValueError(f"Duplicate gate run_id {gid!r} across models")
        gate_run_ids.add(gid)
        gates[model] = {"run_id": gid, "report_sha256": gsha}

    raw_new = raw.get("new_runs")
    raw_reused = raw.get("reused_runs")
    if not isinstance(raw_new, list) or not isinstance(raw_reused, list):
        raise ValueError("Ledger 'new_runs' and 'reused_runs' must be lists")

    all_new = [
        _normalize_run_entry(item, label=f"new_runs[{idx}]", expected_origin="topic10_new")
        for idx, item in enumerate(raw_new)
    ]
    all_reused = [
        _normalize_run_entry(item, label=f"reused_runs[{idx}]", expected_origin=None)
        for idx, item in enumerate(raw_reused)
    ]

    # Strict global duplicate & disjointness checks across the entire ledger BEFORE mode filtering
    seen_run_ids: set[str] = set()
    seen_slot_keys: set[tuple[str, str, int, int]] = set()
    new_run_ids: set[str] = set()
    new_slot_keys: set[tuple[str, str, int, int]] = set()
    for entry in all_new:
        rid = str(entry["run_id"])
        skey = (str(entry["model"]), str(entry["protocol"]), int(entry["stride"]), int(entry["seed"]))
        if rid in gate_run_ids:
            raise ValueError(f"new_runs contains gate run_id {rid!r}")
        if rid in seen_run_ids:
            raise ValueError(f"Duplicate run_id in new_runs: {rid!r}")
        if skey in seen_slot_keys:
            raise ValueError(f"Duplicate (model, protocol, stride, seed) slot in new_runs: {skey}")
        seen_run_ids.add(rid)
        seen_slot_keys.add(skey)
        new_run_ids.add(rid)
        new_slot_keys.add(skey)

    for entry in all_reused:
        rid = str(entry["run_id"])
        skey = (str(entry["model"]), str(entry["protocol"]), int(entry["stride"]), int(entry["seed"]))
        if rid in gate_run_ids:
            raise ValueError(f"reused_runs contains gate run_id {rid!r}")
        if rid in new_run_ids:
            raise ValueError(f"run_id {rid!r} appears in both new_runs and reused_runs")
        if skey in new_slot_keys:
            raise ValueError(f"Slot {skey} appears in both new_runs and reused_runs")
        if rid in seen_run_ids:
            raise ValueError(f"Duplicate run_id in reused_runs: {rid!r}")
        if skey in seen_slot_keys:
            raise ValueError(f"Duplicate (model, protocol, stride, seed) slot in reused_runs: {skey}")
        seen_run_ids.add(rid)
        seen_slot_keys.add(skey)

    # Filter cleanly to the active mode's strides
    active_stride_set = set(active_strides)
    active_new = [e for e in all_new if int(e["stride"]) in active_stride_set]
    active_reused = [e for e in all_reused if int(e["stride"]) in active_stride_set]

    # Build exact expected slot sets for active mode
    expected_new_keys: set[tuple[str, str, int, int]] = set()
    expected_reused_keys: set[tuple[str, str, int, int]] = set()
    for model in ALL_MODELS:
        for protocol in PROTOCOLS:
            for stride in active_strides:
                for seed in SEEDS:
                    skey = (model, protocol, stride, seed)
                    if model == "CPK-Net":
                        if protocol in ALIGNED_CPK_PROTOCOLS:
                            expected_new_keys.add(skey)
                        else:
                            expected_reused_keys.add(skey)
                    else:
                        if stride == 1:
                            expected_reused_keys.add(skey)
                        else:
                            expected_new_keys.add(skey)

    actual_new_keys = {
        (str(e["model"]), str(e["protocol"]), int(e["stride"]), int(e["seed"])) for e in active_new
    }
    actual_reused_keys = {
        (str(e["model"]), str(e["protocol"]), int(e["stride"]), int(e["seed"])) for e in active_reused
    }
    if actual_new_keys != expected_new_keys:
        missing = sorted(expected_new_keys - actual_new_keys)[:5]
        extra = sorted(actual_new_keys - expected_new_keys)[:5]
        raise ValueError(
            f"Mode '{mode}' new_runs slot mismatch: got {len(actual_new_keys)}/{len(expected_new_keys)} "
            f"(missing={missing}, extra={extra})"
        )
    if actual_reused_keys != expected_reused_keys:
        missing = sorted(expected_reused_keys - actual_reused_keys)[:5]
        extra = sorted(actual_reused_keys - expected_reused_keys)[:5]
        raise ValueError(
            f"Mode '{mode}' reused_runs slot mismatch: got {len(actual_reused_keys)}/{len(expected_reused_keys)} "
            f"(missing={missing}, extra={extra})"
        )

    expected_counts = EXPECTED_MODE_COUNTS[mode]
    new_nq = sum(1 for e in active_new if e["channel"] == "nativeq_target")
    new_bp = sum(1 for e in active_new if e["channel"] == "base_pack")
    reused_t02 = sum(1 for e in active_reused if e["source_origin"] == "topic02_reused")
    reused_t06 = sum(1 for e in active_reused if e["source_origin"] == "topic06_reused")
    if (
        len(active_new) != expected_counts["new"]
        or new_nq != expected_counts["new_nativeq"]
        or new_bp != expected_counts["new_base_pack"]
        or len(active_reused) != expected_counts["reused"]
        or reused_t02 != expected_counts["reused_topic02"]
        or reused_t06 != expected_counts["reused_topic06"]
    ):
        raise ValueError(f"Mode '{mode}' channel/origin counts failed sanity check")

    # Historical Q1/Q2 CPK-Net runs (for window sensitivity)
    raw_hist: object = None
    if historical_ledger_path is not None:
        hist_doc = read_evidence_json(historical_ledger_path, sources)
        if isinstance(hist_doc, list):
            raw_hist = hist_doc
        elif isinstance(hist_doc, dict):
            raw_hist = (
                hist_doc.get("historical_cpk_q1_q2_runs")
                if "historical_cpk_q1_q2_runs" in hist_doc
                else hist_doc.get("runs", hist_doc.get("slots"))
            )
        else:
            raise ValueError(f"Invalid historical CPK Q1/Q2 ledger format: {historical_ledger_path}")
    elif "historical_cpk_q1_q2_runs" in raw and raw["historical_cpk_q1_q2_runs"] is not None:
        raw_hist = raw["historical_cpk_q1_q2_runs"]

    active_hist: list[dict[str, object]] = []
    if raw_hist is not None:
        if not isinstance(raw_hist, list):
            raise ValueError("historical_cpk_q1_q2_runs must be a list")
        all_hist = [
            _normalize_historical_entry(item, label=f"historical_cpk_q1_q2_runs[{idx}]")
            for idx, item in enumerate(raw_hist)
        ]
        hist_run_ids: set[str] = set()
        hist_keys: set[tuple[str, int, int]] = set()
        for entry in all_hist:
            rid = str(entry["run_id"])
            hkey = (str(entry["protocol"]), int(entry["stride"]), int(entry["seed"]))
            if rid in seen_run_ids or rid in gate_run_ids:
                raise ValueError(f"historical_cpk_q1_q2_runs run_id {rid!r} collides with matrix or gate run_id")
            if rid in hist_run_ids:
                raise ValueError(f"Duplicate run_id in historical_cpk_q1_q2_runs: {rid!r}")
            if hkey in hist_keys:
                raise ValueError(f"Duplicate (protocol, stride, seed) in historical_cpk_q1_q2_runs: {hkey}")
            hist_run_ids.add(rid)
            hist_keys.add(hkey)

        if all_hist:
            active_hist = [e for e in all_hist if int(e["stride"]) in active_stride_set]
            expected_hist_keys = {
                (q, s, sd)
                for q in ALIGNED_CPK_PROTOCOLS
                for s in active_strides
                for sd in SEEDS
            }
            actual_hist_keys = {(str(e["protocol"]), int(e["stride"]), int(e["seed"])) for e in active_hist}
            if actual_hist_keys != expected_hist_keys:
                missing = sorted(expected_hist_keys - actual_hist_keys)[:5]
                raise ValueError(
                    f"Mode '{mode}' historical_cpk_q1_q2_runs incomplete: "
                    f"got {len(actual_hist_keys)}/{len(expected_hist_keys)} (missing={missing})"
                )

    return {
        "mode": mode,
        "active_strides": active_strides,
        "frozen_anchors": {
            "topic10_code_sha256": code_sha,
            "topic10_source_sha256": source_sha,
            "uv_lock_sha256": uv_lock_sha,
            "gates": gates,
        },
        "new_runs": active_new,
        "reused_runs": active_reused,
        "historical_cpk_q1_q2_runs": active_hist,
    }


def _validate_partition_digest(raw: object, label: str) -> tuple[int, str, str, str]:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be an object")
    count = _require_int(raw.get("count"), f"{label}.count", minimum=1)
    ids_sha = _require_hex64(raw.get("ids_sha256"), f"{label}.ids_sha256")
    centers_sha = _require_hex64(raw.get("centers_float64_sha256"), f"{label}.centers_float64_sha256")
    label_sha = _require_hex64(raw.get("label_float32_sha256"), f"{label}.label_float32_sha256")
    return count, ids_sha, centers_sha, label_sha


def load_and_validate_sample_identity(
    manifest_path: Path,
    *,
    sources: dict[str, dict],
) -> dict[str, object]:
    """Load and validate sample_identity_manifest.json from remote HDF5 extraction."""
    doc = read_evidence_json(manifest_path, sources)
    if not isinstance(doc, dict):
        raise ValueError(f"sample_identity_manifest must be a JSON object: {manifest_path}")
    if _require_int(doc.get("schema_version"), "sample_identity.schema_version") != 1:
        raise ValueError(f"Unsupported sample_identity schema_version: {doc.get('schema_version')!r}")
    if doc.get("status") != "PASS":
        raise ValueError(f"sample_identity_manifest status must be 'PASS', got {doc.get('status')!r}")
    if doc.get("native_q_manifest_sha256") != EXPECTED_NATIVE_Q_MANIFEST_SHA256:
        raise ValueError(
            f"sample_identity_manifest native_q_manifest_sha256={doc.get('native_q_manifest_sha256')!r} "
            f"!= frozen {EXPECTED_NATIVE_Q_MANIFEST_SHA256!r}"
        )

    cache_integrity = doc.get("cache_integrity")
    if not isinstance(cache_integrity, dict):
        raise ValueError("sample_identity_manifest missing 'cache_integrity'")
    for label, proto in (("Q1_SCM", "Q1"), ("Q2_SCM", "Q2")):
        entry = cache_integrity.get(label)
        if not isinstance(entry, dict):
            raise ValueError(f"sample_identity_manifest cache_integrity missing {label!r}")
        if entry.get("matches_wave0_baseline") is not True:
            raise ValueError(f"Cache integrity {label} failed Wave 0 baseline check")
        if entry.get("cache_key") != FROZEN_LIVE_SCM_CACHE_KEYS[proto]:
            raise ValueError(
                f"Cache integrity {label} cache_key={entry.get('cache_key')!r} "
                f"!= frozen {FROZEN_LIVE_SCM_CACHE_KEYS[proto]!r}"
            )
        _require_hex64(entry.get("train_h5_sha256"), f"cache_integrity.{label}.train_h5_sha256")
        _require_hex64(entry.get("test_h5_sha256"), f"cache_integrity.{label}.test_h5_sha256")

    proto_refs = doc.get("protocol_references")
    if not isinstance(proto_refs, dict) or set(PROTOCOLS) - set(proto_refs):
        raise ValueError(f"sample_identity_manifest protocol_references must contain {PROTOCOLS}")
    parsed_refs: dict[str, dict[str, object]] = {}
    for q in PROTOCOLS:
        pref = proto_refs[q]
        if not isinstance(pref, dict):
            raise ValueError(f"protocol_references[{q!r}] must be an object")
        expected_n = EXPECTED_TEST_SAMPLES[q]
        ho_count = _require_int(pref.get("heldout_count"), f"protocol_references.{q}.heldout_count", minimum=1)
        if ho_count != expected_n:
            raise ValueError(f"protocol_references.{q}.heldout_count={ho_count} != {expected_n}")
        ho_ids_sha = _require_hex64(pref.get("heldout_ids_sha256"), f"protocol_references.{q}.heldout_ids_sha256")
        ho_centers_sha = _require_hex64(
            pref.get("heldout_centers_float64_sha256"),
            f"protocol_references.{q}.heldout_centers_float64_sha256",
        )
        ho_label_sha = _require_hex64(
            pref.get("heldout_label_float32_sha256"),
            f"protocol_references.{q}.heldout_label_float32_sha256",
        )
        raw_rows = pref.get("heldout_rows")
        if not isinstance(raw_rows, list) or len(raw_rows) != expected_n:
            raise ValueError(f"protocol_references.{q}.heldout_rows must have {expected_n} rows")
        ids: list[int] = []
        centers: list[float] = []
        labels: list[float] = []
        expected_tuples: list[tuple[int, float, float]] = []
        for idx, r in enumerate(raw_rows):
            if not isinstance(r, list) or len(r) != 3:
                raise ValueError(f"protocol_references.{q}.heldout_rows[{idx}] must be [id, center, label]")
            seg_id = _require_int(r[0], f"protocol_references.{q}.heldout_rows[{idx}][0]", minimum=1)
            center = _require_finite_float(r[1], f"protocol_references.{q}.heldout_rows[{idx}][1]")
            label_km = _require_finite_float(r[2], f"protocol_references.{q}.heldout_rows[{idx}][2]", nonnegative=True)
            if ids and ((center, seg_id) <= (centers[-1], ids[-1]) or seg_id <= ids[-1]):
                raise ValueError(f"protocol_references.{q}.heldout_rows must strictly increase by center & id")
            ids.append(seg_id)
            centers.append(center)
            labels.append(label_km)
            expected_tuples.append((seg_id, center, label_km))
        if len(set(ids)) != expected_n:
            raise ValueError(f"Duplicate source_segment_idx in protocol_references.{q}.heldout_rows")
        if (
            compact_int_sha256(ids) != ho_ids_sha
            or _float64_sha256(centers) != ho_centers_sha
            or _float32_sha256(labels) != ho_label_sha
        ):
            raise ValueError(f"protocol_references.{q}.heldout_rows digest mismatch against declared SHA256s")
        parsed_refs[q] = {
            "digest_tuple": (ho_count, ho_ids_sha, ho_centers_sha, ho_label_sha),
            "expected_tuples": expected_tuples,
        }

    runs_map = doc.get("runs")
    if not isinstance(runs_map, dict) or not runs_map:
        raise ValueError("sample_identity_manifest missing non-empty 'runs' map")

    return {
        "raw": doc,
        "cache_integrity": cache_integrity,
        "protocol_references": parsed_refs,
        "runs": runs_map,
        "aligned_cpk_q1_q2_train_ids": doc.get("aligned_cpk_q1_q2_train_ids", {}),
        "historical_cpk_q1_q2_train_ids": doc.get("historical_cpk_q1_q2_train_ids", {}),
    }


# ---------------------------------------------------------------------------
# Hard verification gates: Native-Q gates, Native-Q formal/reused, base_pack
# ---------------------------------------------------------------------------


def verify_nativeq_gates(
    frozen_anchors: dict[str, object],
    runs_root: Path,
    sources: dict[str, dict],
) -> dict[str, dict[str, object]]:
    """Verify all 3 Wave 0 1-epoch Q4 stride=8 Native-Q gates."""
    expected_code_sha = str(frozen_anchors["topic10_code_sha256"])
    expected_uv_lock = str(frozen_anchors["uv_lock_sha256"])
    gates = frozen_anchors["gates"]
    assert isinstance(gates, dict)

    verified_gates: dict[str, dict[str, object]] = {}
    for model in COMPLETE_MODELS:
        gate_info = gates[model]
        gate_run_id = str(gate_info["run_id"])
        expected_report_sha = str(gate_info["report_sha256"])
        gate_dir = runs_root / gate_run_id
        if not gate_dir.is_dir():
            raise ValueError(f"Native-Q gate directory missing for {model}: {gate_dir}")

        report_raw = read_evidence_bytes(gate_dir / "report.json", sources, gate_dir)
        actual_report_sha = _sha256_bytes(report_raw)
        if actual_report_sha != expected_report_sha:
            raise ValueError(
                f"Gate {model} ({gate_run_id}) report.json SHA256={actual_report_sha} "
                f"!= frozen {expected_report_sha}"
            )
        report = parse_strict_json(report_raw)
        if not isinstance(report, dict):
            raise ValueError(f"Gate {gate_run_id} report.json must be an object")
        if (
            report.get("pack") != "base_pack"
            or report.get("run_id") != gate_run_id
            or report.get("status") != "PASS"
            or report.get("suite") != "paper-study"
            or report.get("study") != "nativeq-target"
            or report.get("profile") != "gate"
        ):
            raise ValueError(f"Gate {gate_run_id} report.json identity/status mismatch")
        if "exit_code" in report and report.get("exit_code") != 0:
            raise ValueError(f"Gate {gate_run_id} exit_code != 0")
        if "not_run" in report and report.get("not_run") != []:
            raise ValueError(f"Gate {gate_run_id} has non-empty not_run: {report.get('not_run')!r}")
        if report.get("code_sha256") != expected_code_sha:
            raise ValueError(
                f"Gate {gate_run_id} code_sha256={report.get('code_sha256')!r} != frozen {expected_code_sha!r}"
            )
        if report.get("uv_lock_sha256") != expected_uv_lock:
            raise ValueError(
                f"Gate {gate_run_id} uv_lock_sha256={report.get('uv_lock_sha256')!r} != frozen {expected_uv_lock!r}"
            )

        metrics = report.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError(f"Gate {gate_run_id} report.json missing metrics object")
        if metrics.get("heldout_evaluated") is not False:
            raise ValueError(f"Gate {gate_run_id} must have heldout_evaluated=False, got {metrics.get('heldout_evaluated')!r}")
        if _require_int(metrics.get("epochs"), f"gate {gate_run_id} metrics.epochs") != 1:
            raise ValueError(f"Gate {gate_run_id} must have epochs=1, got {metrics.get('epochs')!r}")

        dv = read_evidence_json(gate_dir / "delivery-verification.json", sources, gate_dir)
        if not isinstance(dv, dict) or dv.get("status") != "PASS" or dv.get("run_id") != gate_run_id:
            raise ValueError(f"Gate {gate_run_id} delivery-verification.json must be PASS for {gate_run_id}")
        psd_raw = read_evidence_bytes(gate_dir / DELIVERY, sources, gate_dir)
        if dv.get("manifest_sha256") != _sha256_bytes(psd_raw):
            raise ValueError(f"Gate {gate_run_id} delivery-verification manifest_sha256 mismatch")
        verify_study_delivery(gate_dir, report)

        request = read_evidence_json(gate_dir / "request.json", sources, gate_dir)
        if not isinstance(request, dict) or request.get("run_id") != gate_run_id:
            raise ValueError(f"Gate {gate_run_id} request.json invalid")
        plan = request.get("study_plan")
        if (
            not isinstance(plan, dict)
            or plan.get("study") != "nativeq-target"
            or plan.get("profile") != "gate"
            or plan.get("gate") is not None
        ):
            raise ValueError(f"Gate {gate_run_id} request.json study_plan invalid")
        if "study_plan_sha256" in report and plan_sha256(plan) != report["study_plan_sha256"]:
            raise ValueError(f"Gate {gate_run_id} study_plan SHA256 disagrees with report.json")
        gate_case = plan.get("case")
        expected_gate_case = {
            "protocol": "Q4",
            "model": model,
            "seed": 2026,
            "epochs": 1,
            "train_subsample_stride": 8,
        }
        if gate_case != expected_gate_case:
            raise ValueError(f"Gate {gate_run_id} study_plan.case={gate_case!r} != {expected_gate_case!r}")
        gate_data = plan.get("data")
        if not isinstance(gate_data, dict):
            raise ValueError(f"Gate {gate_run_id} study_plan.data missing")

        study_art = read_evidence_json(gate_dir / "reports/study-artifacts.json", sources, gate_dir)
        if not isinstance(study_art, dict) or study_art.get("status") != "PASS":
            raise ValueError(f"Gate {gate_run_id} reports/study-artifacts.json invalid")
        art_case = study_art.get("case")
        if not isinstance(art_case, dict) or art_case.get("protocol") != "Q4" or art_case.get("model") != model:
            raise ValueError(f"Gate {gate_run_id} study-artifacts.json case mismatch")
        if _require_int(study_art.get("train_subsample_stride"), f"gate {gate_run_id} train_subsample_stride") != 8:
            raise ValueError(f"Gate {gate_run_id} study-artifacts train_subsample_stride != 8")
        if _require_int(study_art.get("active_train_count"), f"gate {gate_run_id} active_train_count") != 61:
            raise ValueError(f"Gate {gate_run_id} study-artifacts active_train_count != 61")

        target_stage = read_evidence_json(gate_dir / "reports/target-stage.json", sources, gate_dir)
        if (
            not isinstance(target_stage, dict)
            or target_stage.get("status") != "PASS"
            or not isinstance(target_stage.get("history"), list)
            or len(target_stage["history"]) != 1
        ):
            raise ValueError(f"Gate {gate_run_id} reports/target-stage.json must be PASS with 1-epoch history")

        verified_gates[model] = {
            "run_id": gate_run_id,
            "report_sha256": actual_report_sha,
            "code_sha256": expected_code_sha,
            "uv_lock_sha256": expected_uv_lock,
            "study_plan_data": gate_data,
        }

    return verified_gates


def _compute_verified_prediction_metrics(
    pred_csv: Path,
    *,
    expected_tuples: list[tuple[int, float, float]],
    sources: dict[str, dict],
    run_dir: Path,
    run_id: str,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """Parse prediction CSV against canonical heldout rows and verify orthogonal decomposition."""
    raw = read_evidence_bytes(pred_csv, sources, run_dir)
    pred_rows: list[PredictionRow] = parse_prediction_bytes(
        raw,
        expected=expected_tuples,
        source=pred_csv,
    )
    recomputed = compute_prediction_metrics(pred_rows)
    global_decomp = _zone_decomposition([r.residual_km for r in pred_rows], "global")
    zone_metrics = compute_zone_metrics(pred_rows)

    total_samples = int(recomputed["samples"])
    zone_sum = (
        int(zone_metrics["near_samples"])
        + int(zone_metrics["mid_samples"])
        + int(zone_metrics["far_samples"])
    )
    if zone_sum != total_samples:
        raise ValueError(
            f"Near+Mid+Far sample sum ({zone_sum}) != total samples ({total_samples}) in {run_id}"
        )

    # Verify global & zone RMSE^2 == Debiased_RMSE^2 + Bias^2
    g_rmse = float(recomputed["rmse_km"])
    g_deb = float(recomputed["debiased_rmse_km"])
    g_bias = float(recomputed["bias_km"])
    if not math.isclose(
        g_rmse * g_rmse,
        g_deb * g_deb + g_bias * g_bias,
        rel_tol=ORTHOGONAL_DECOMP_TOL,
        abs_tol=ORTHOGONAL_DECOMP_TOL,
    ):
        raise ValueError(f"Global RMSE^2 != Debiased_RMSE^2 + Bias^2 in {run_id}")

    for prefix in ("near", "mid", "far"):
        z_rmse = float(zone_metrics[f"{prefix}_rmse_km"])
        z_deb = float(zone_metrics[f"{prefix}_debiased_rmse_km"])
        z_bias = float(zone_metrics[f"{prefix}_bias_km"])
        if not math.isclose(
            z_rmse * z_rmse,
            z_deb * z_deb + z_bias * z_bias,
            rel_tol=ORTHOGONAL_DECOMP_TOL,
            abs_tol=ORTHOGONAL_DECOMP_TOL,
        ):
            raise ValueError(f"Zone {prefix} RMSE^2 != Debiased_RMSE^2 + Bias^2 in {run_id}")

    return recomputed, global_decomp, zone_metrics


def _build_slot_row(
    *,
    run_id: str,
    source_origin: str,
    channel: str,
    model: str,
    protocol: str,
    stride: int,
    seed: int,
    recomputed: dict[str, object],
    global_decomp: dict[str, object],
    zone_metrics: dict[str, object],
    identity_rec: dict[str, object],
    code_or_source_sha256: str,
) -> dict[str, object]:
    full_train = EXPECTED_ALIGNED_TRAIN_WINDOWS[protocol][1]
    active_train = EXPECTED_ALIGNED_TRAIN_WINDOWS[protocol][stride]
    val_win = EXPECTED_VAL_WINDOWS[protocol]
    test_n = EXPECTED_TEST_SAMPLES[protocol]
    budget = compute_method_step_budget(model, active_train, CANONICAL_EPOCHS)
    total_retention = (active_train + val_win) / (full_train + val_win)
    val_share = val_win / (active_train + val_win)

    tr_d = identity_rec["train"]
    va_d = identity_rec["validation"]
    ho_d = identity_rec["heldout"]
    assert isinstance(tr_d, dict) and isinstance(va_d, dict) and isinstance(ho_d, dict)

    return {
        "run_id": run_id,
        "source_origin": source_origin,
        "channel": channel,
        "model": model,
        "protocol": protocol,
        "direction": PROTOCOL_DIRECTION[protocol],
        "stride": stride,
        "density_label": STRIDE_RATIO_LABELS[stride],
        "seed": seed,
        "epochs": CANONICAL_EPOCHS,
        "batch_size": int(budget["batch_size"]),
        "parameter_count": int(METHOD_SPECS[model]["parameter_count"]),
        "full_train_windows": full_train,
        "active_train_windows": active_train,
        "val_windows": val_win,
        "test_samples": test_n,
        "total_label_retention": total_retention,
        "val_share_of_used_labels": val_share,
        "steps_per_epoch": int(budget["steps_per_epoch"]),
        "tail_batch_size": int(budget["tail_batch_size"]),
        "total_updates": int(budget["total_updates"]),
        "near_samples": int(zone_metrics["near_samples"]),
        "mid_samples": int(zone_metrics["mid_samples"]),
        "far_samples": int(zone_metrics["far_samples"]),
        "mae_m": float(recomputed["mae_km"]) * 1000.0,
        "rmse_m": float(recomputed["rmse_km"]) * 1000.0,
        "debiased_rmse_m": float(recomputed["debiased_rmse_km"]) * 1000.0,
        "bias_m": float(recomputed["bias_km"]) * 1000.0,
        "abs_bias_m": float(global_decomp["global_abs_bias_km"]) * 1000.0,
        "bias_energy_share": float(global_decomp["global_bias_energy_share"]),
        "p95_abs_m": float(recomputed["p95_abs_km"]) * 1000.0,
        "max_error_m": float(recomputed["max_error_km"]) * 1000.0,
        "mape_pct": float(recomputed["mape_pct"]),
        "near_mae_m": float(zone_metrics["near_mae_km"]) * 1000.0,
        "mid_mae_m": float(zone_metrics["mid_mae_km"]) * 1000.0,
        "far_mae_m": float(zone_metrics["far_mae_km"]) * 1000.0,
        "near_rmse_m": float(zone_metrics["near_rmse_km"]) * 1000.0,
        "mid_rmse_m": float(zone_metrics["mid_rmse_km"]) * 1000.0,
        "far_rmse_m": float(zone_metrics["far_rmse_km"]) * 1000.0,
        "near_debiased_rmse_m": float(zone_metrics["near_debiased_rmse_km"]) * 1000.0,
        "mid_debiased_rmse_m": float(zone_metrics["mid_debiased_rmse_km"]) * 1000.0,
        "far_debiased_rmse_m": float(zone_metrics["far_debiased_rmse_km"]) * 1000.0,
        "near_bias_m": float(zone_metrics["near_bias_km"]) * 1000.0,
        "mid_bias_m": float(zone_metrics["mid_bias_km"]) * 1000.0,
        "far_bias_m": float(zone_metrics["far_bias_km"]) * 1000.0,
        "near_abs_bias_m": float(zone_metrics["near_abs_bias_km"]) * 1000.0,
        "mid_abs_bias_m": float(zone_metrics["mid_abs_bias_km"]) * 1000.0,
        "far_abs_bias_m": float(zone_metrics["far_abs_bias_km"]) * 1000.0,
        "train_ids_sha256": str(tr_d["ids_sha256"]),
        "val_ids_sha256": str(va_d["ids_sha256"]),
        "heldout_ids_sha256": str(ho_d["ids_sha256"]),
        "train_label_sha256": str(tr_d["label_float32_sha256"]),
        "val_label_sha256": str(va_d["label_float32_sha256"]),
        "heldout_label_sha256": str(ho_d["label_float32_sha256"]),
        "mapping_source": str(identity_rec["mapping_source"]),
        "code_or_source_sha256": code_or_source_sha256,
        # Internal high-precision km cache (stripped on CSV serialization)
        "_metrics_km": {
            "mae": float(recomputed["mae_km"]),
            "rmse": float(recomputed["rmse_km"]),
            "debiased_rmse": float(recomputed["debiased_rmse_km"]),
            "bias": float(recomputed["bias_km"]),
            "abs_bias": float(global_decomp["global_abs_bias_km"]),
            "bias_energy_share": float(global_decomp["global_bias_energy_share"]),
            "near_mae": float(zone_metrics["near_mae_km"]),
            "mid_mae": float(zone_metrics["mid_mae_km"]),
            "far_mae": float(zone_metrics["far_mae_km"]),
            "near_bias": float(zone_metrics["near_bias_km"]),
            "mid_bias": float(zone_metrics["mid_bias_km"]),
            "far_bias": float(zone_metrics["far_bias_km"]),
        },
    }


def _reconcile_nativeq_metrics(
    reported: dict[str, object],
    recomputed: dict[str, object],
    *,
    expected_samples: int,
    label: str,
) -> None:
    samples = _require_int(reported.get("samples"), f"{label}.samples", minimum=1)
    if samples != expected_samples or samples != int(recomputed["samples"]):
        raise ValueError(f"{label}.samples={samples} != expected {expected_samples}")
    rep_mae = _require_finite_float(reported.get("mae_km"), f"{label}.mae_km", nonnegative=True)
    rep_rmse = _require_finite_float(reported.get("rmse_km"), f"{label}.rmse_km", nonnegative=True)
    if not math.isclose(rep_mae, float(recomputed["mae_km"]), rel_tol=0.0, abs_tol=NATIVEQ_METRIC_ABS_TOL_KM):
        raise ValueError(
            f"{label}.mae_km={rep_mae} disagrees with CSV recomputed {recomputed['mae_km']}"
        )
    if not math.isclose(rep_rmse, float(recomputed["rmse_km"]), rel_tol=0.0, abs_tol=NATIVEQ_METRIC_ABS_TOL_KM):
        raise ValueError(
            f"{label}.rmse_km={rep_rmse} disagrees with CSV recomputed {recomputed['rmse_km']}"
        )
    if "mse_km2" in reported and reported["mse_km2"] is not None:
        mse_km2 = _require_finite_float(reported["mse_km2"], f"{label}.mse_km2", nonnegative=True)
        if not math.isclose(
            math.sqrt(mse_km2),
            float(recomputed["rmse_km"]),
            rel_tol=0.0,
            abs_tol=NATIVEQ_METRIC_ABS_TOL_KM,
        ):
            raise ValueError(
                f"{label} sqrt(mse_km2)={math.sqrt(mse_km2)} disagrees with CSV recomputed rmse_km={recomputed['rmse_km']}"
            )


def verify_nativeq_run(
    entry: dict[str, object],
    *,
    runs_root: Path,
    frozen_anchors: dict[str, object],
    verified_gates: dict[str, dict[str, object]],
    expected_tuples: list[tuple[int, float, float]],
    identity_rec: dict[str, object],
    sources: dict[str, dict],
) -> dict[str, object]:
    """Verify one Native-Q formal run (`topic10_new` or `topic02_reused`)."""
    run_id = str(entry["run_id"])
    source_origin = str(entry["source_origin"])
    model = str(entry["model"])
    protocol = str(entry["protocol"])
    stride = int(entry["stride"])
    seed = int(entry["seed"])
    is_new = source_origin == "topic10_new"

    run_dir = runs_root / run_id
    if not run_dir.is_dir():
        raise ValueError(f"Native-Q run directory missing: {run_dir}")

    report = read_evidence_json(run_dir / "report.json", sources, run_dir)
    if not isinstance(report, dict):
        raise ValueError(f"{run_id}/report.json must be an object")
    if (
        report.get("pack") != "base_pack"
        or report.get("run_id") != run_id
        or report.get("status") != "PASS"
        or report.get("suite") != "paper-study"
        or report.get("study") != "nativeq-target"
        or report.get("profile") != "formal"
    ):
        raise ValueError(f"Native-Q run {run_id} report.json identity/status mismatch")
    if "exit_code" in report and report.get("exit_code") != 0:
        raise ValueError(f"Native-Q run {run_id} exit_code != 0")
    if "not_run" in report and report.get("not_run") != []:
        raise ValueError(f"Native-Q run {run_id} has non-empty not_run")

    code_sha = _require_hex64(report.get("code_sha256"), f"{run_id}:report.code_sha256")
    uv_lock_sha = _require_hex64(report.get("uv_lock_sha256"), f"{run_id}:report.uv_lock_sha256")
    if uv_lock_sha != str(frozen_anchors["uv_lock_sha256"]):
        raise ValueError(
            f"Native-Q run {run_id} uv_lock_sha256={uv_lock_sha} != frozen {frozen_anchors['uv_lock_sha256']}"
        )
    if is_new and code_sha != str(frozen_anchors["topic10_code_sha256"]):
        raise ValueError(
            f"New Native-Q run {run_id} code_sha256={code_sha} != frozen {frozen_anchors['topic10_code_sha256']}"
        )

    rep_metrics = report.get("metrics")
    if not isinstance(rep_metrics, dict):
        raise ValueError(f"Native-Q run {run_id} report.json missing metrics dict")
    if _require_int(rep_metrics.get("epochs"), f"{run_id}:report.metrics.epochs") != CANONICAL_EPOCHS:
        raise ValueError(f"Native-Q run {run_id} requires epochs={CANONICAL_EPOCHS}")
    if rep_metrics.get("heldout_evaluated") is not True:
        raise ValueError(f"Native-Q run {run_id} requires heldout_evaluated=True")

    dv = read_evidence_json(run_dir / "delivery-verification.json", sources, run_dir)
    if not isinstance(dv, dict) or dv.get("status") != "PASS" or dv.get("run_id") != run_id:
        raise ValueError(f"Native-Q run {run_id} delivery-verification.json must be PASS")
    psd_raw = read_evidence_bytes(run_dir / DELIVERY, sources, run_dir)
    if dv.get("manifest_sha256") != _sha256_bytes(psd_raw):
        raise ValueError(f"Native-Q run {run_id} delivery-verification manifest_sha256 mismatch")
    verify_study_delivery(run_dir, report)

    request = read_evidence_json(run_dir / "request.json", sources, run_dir)
    if not isinstance(request, dict) or request.get("run_id") != run_id:
        raise ValueError(f"Native-Q run {run_id} request.json invalid")
    plan = request.get("study_plan")
    if not isinstance(plan, dict) or plan.get("study") != "nativeq-target" or plan.get("profile") != "formal":
        raise ValueError(f"Native-Q run {run_id} study_plan invalid")
    if "study_plan_sha256" in report and plan_sha256(plan) != report["study_plan_sha256"]:
        raise ValueError(f"Native-Q run {run_id} study_plan SHA256 disagrees with report.json")
    case = plan.get("case")
    if not isinstance(case, dict):
        raise ValueError(f"Native-Q run {run_id} study_plan.case missing")

    if is_new:
        expected_gate = frozen_anchors["gates"][model]
        if plan.get("gate") != expected_gate:
            raise ValueError(f"New Native-Q run {run_id} study_plan.gate mismatch: {plan.get('gate')!r} != {expected_gate!r}")
        expected_case = {
            "protocol": protocol,
            "model": model,
            "seed": seed,
            "epochs": CANONICAL_EPOCHS,
            "train_subsample_stride": stride,
        }
        if case != expected_case:
            raise ValueError(f"New Native-Q run {run_id} study_plan.case={case!r} != {expected_case!r}")
        if plan.get("data") != verified_gates[model]["study_plan_data"]:
            raise ValueError(f"New Native-Q run {run_id} study_plan.data differs from verified {model} gate")
    else:
        if (
            case.get("protocol") != protocol
            or case.get("model") != model
            or case.get("seed") != seed
            or case.get("epochs") != CANONICAL_EPOCHS
            or case.get("train_subsample_stride", 1) != 1
        ):
            raise ValueError(f"Reused Native-Q run {run_id} study_plan.case mismatch: {case!r}")
        prep_manifest = (plan.get("data") or {}).get("prepared", {}).get("manifest", {})
        if prep_manifest.get("sha256") != EXPECTED_NATIVE_Q_MANIFEST_SHA256:
            raise ValueError(f"Reused Native-Q run {run_id} prepared manifest SHA mismatch")

    target_stage = read_evidence_json(run_dir / "reports/target-stage.json", sources, run_dir)
    if (
        not isinstance(target_stage, dict)
        or target_stage.get("status") != "PASS"
        or not isinstance(target_stage.get("history"), list)
        or len(target_stage["history"]) != CANONICAL_EPOCHS
    ):
        raise ValueError(
            f"Native-Q run {run_id} reports/target-stage.json must be PASS with history length {CANONICAL_EPOCHS}"
        )

    study_art = read_evidence_json(run_dir / "reports/study-artifacts.json", sources, run_dir)
    if not isinstance(study_art, dict) or study_art.get("status") != "PASS":
        raise ValueError(f"Native-Q run {run_id} reports/study-artifacts.json must be PASS")
    expected_train_n = EXPECTED_ALIGNED_TRAIN_WINDOWS[protocol][stride]
    if is_new:
        if _require_int(study_art.get("train_subsample_stride"), f"{run_id}:study-artifacts.stride") != stride:
            raise ValueError(f"New Native-Q run {run_id} study-artifacts train_subsample_stride != {stride}")
        if _require_int(study_art.get("active_train_count"), f"{run_id}:study-artifacts.active_train_count") != expected_train_n:
            raise ValueError(
                f"New Native-Q run {run_id} study-artifacts active_train_count != {expected_train_n}"
            )
        if "active_train_source_segment_idx_sha256" in study_art:
            if study_art["active_train_source_segment_idx_sha256"] != identity_rec["train"]["ids_sha256"]:
                raise ValueError(
                    f"New Native-Q run {run_id} study-artifacts active_train_source_segment_idx_sha256 "
                    "disagrees with sample_identity_manifest"
                )
        if "train_subsample_stride" in rep_metrics and rep_metrics["train_subsample_stride"] != stride:
            raise ValueError(f"New Native-Q run {run_id} report.metrics.train_subsample_stride != {stride}")
        if "active_train_count" in rep_metrics and rep_metrics["active_train_count"] != expected_train_n:
            raise ValueError(f"New Native-Q run {run_id} report.metrics.active_train_count != {expected_train_n}")
        if model == "ACA_Author" and (run_dir / "reports/aca-summary.json").exists():
            aca_summary = read_evidence_json(run_dir / "reports/aca-summary.json", sources, run_dir)
            if not isinstance(aca_summary, dict) or aca_summary.get("status") != "PASS":
                raise ValueError(f"New ACA run {run_id} reports/aca-summary.json must be PASS")
            if aca_summary.get("train_subsample_stride") != stride:
                raise ValueError(f"New ACA run {run_id} aca-summary train_subsample_stride != {stride}")
            if aca_summary.get("active_train_count") != expected_train_n:
                raise ValueError(f"New ACA run {run_id} aca-summary active_train_count != {expected_train_n}")
            if (
                "active_train_source_segment_idx_sha256" in aca_summary
                and aca_summary["active_train_source_segment_idx_sha256"] != identity_rec["train"]["ids_sha256"]
            ):
                raise ValueError(f"New ACA run {run_id} aca-summary active_train_source_segment_idx_sha256 mismatch")

    heldout_stage = read_evidence_json(run_dir / "reports/heldout-stage.json", sources, run_dir)
    if not isinstance(heldout_stage, dict) or not isinstance(heldout_stage.get("metrics"), dict):
        raise ValueError(f"Native-Q run {run_id} reports/heldout-stage.json missing metrics")
    if "status" in heldout_stage and heldout_stage.get("status") != "PASS":
        raise ValueError(f"Native-Q run {run_id} reports/heldout-stage.json status != PASS")

    recomputed, global_decomp, zone_metrics = _compute_verified_prediction_metrics(
        run_dir / "reports/heldout-predictions.csv",
        expected_tuples=expected_tuples,
        sources=sources,
        run_dir=run_dir,
        run_id=run_id,
    )
    expected_samples = EXPECTED_TEST_SAMPLES[protocol]
    _reconcile_nativeq_metrics(
        rep_metrics,
        recomputed,
        expected_samples=expected_samples,
        label=f"{run_id}:report.metrics",
    )
    _reconcile_nativeq_metrics(
        heldout_stage["metrics"],
        recomputed,
        expected_samples=expected_samples,
        label=f"{run_id}:heldout-stage.metrics",
    )

    return _build_slot_row(
        run_id=run_id,
        source_origin=source_origin,
        channel="nativeq_target",
        model=model,
        protocol=protocol,
        stride=stride,
        seed=seed,
        recomputed=recomputed,
        global_decomp=global_decomp,
        zone_metrics=zone_metrics,
        identity_rec=identity_rec,
        code_or_source_sha256=code_sha,
    )


def verify_base_pack_run(
    entry: dict[str, object],
    *,
    runs_root: Path,
    frozen_anchors: dict[str, object],
    expected_tuples: list[tuple[int, float, float]],
    identity_rec: dict[str, object] | None,
    sources: dict[str, dict],
    historical_mode: bool = False,
) -> dict[str, object]:
    """Verify one `base_pack` CPK-Net run (`topic10_new`, `topic06_reused`, or `historical_cpk_q1_q2`)."""
    run_id = str(entry["run_id"])
    source_origin = "historical_cpk_q1_q2" if historical_mode else str(entry["source_origin"])
    protocol = str(entry["protocol"])
    stride = int(entry["stride"])
    seed = int(entry["seed"])
    is_new = source_origin == "topic10_new"

    run_dir = runs_root / run_id
    if not run_dir.is_dir():
        raise ValueError(f"base_pack run directory missing: {run_dir}")

    report = read_evidence_json(run_dir / "report.json", sources, run_dir)
    if not isinstance(report, dict):
        raise ValueError(f"{run_id}/report.json must be an object")
    if (
        report.get("pack") != "base_pack"
        or report.get("run_id") != run_id
        or report.get("status") != "PASS"
    ):
        raise ValueError(f"base_pack run {run_id} report.json pack/run_id/status mismatch")
    if "exit_code" in report and report.get("exit_code") != 0:
        raise ValueError(f"base_pack run {run_id} exit_code != 0")
    if "not_run" in report and report.get("not_run") != []:
        raise ValueError(f"base_pack run {run_id} has non-empty not_run")

    source_sha = _require_hex64(report.get("source_sha256"), f"{run_id}:report.source_sha256")
    uv_lock_sha = _require_hex64(report.get("uv_lock_sha256"), f"{run_id}:report.uv_lock_sha256")
    if uv_lock_sha != str(frozen_anchors["uv_lock_sha256"]):
        raise ValueError(
            f"base_pack run {run_id} uv_lock_sha256={uv_lock_sha} != frozen {frozen_anchors['uv_lock_sha256']}"
        )

    if is_new:
        if source_sha != str(frozen_anchors["topic10_source_sha256"]):
            raise ValueError(
                f"New base_pack run {run_id} source_sha256={source_sha} != frozen {frozen_anchors['topic10_source_sha256']}"
            )
        checks = report.get("checks")
        if not isinstance(checks, list):
            raise ValueError(f"New base_pack run {run_id} missing checks list")
        dg_checks = [c for c in checks if isinstance(c, dict) and c.get("name") == "data_generation"]
        if len(dg_checks) != 1 or dg_checks[0].get("status") != "SKIP":
            raise ValueError(
                f"New base_pack run {run_id} requires data_generation status == 'SKIP', "
                f"got {dg_checks!r}"
            )
        for chk in checks:
            if isinstance(chk, dict) and chk.get("name") != "data_generation" and chk.get("status") != "PASS":
                raise ValueError(
                    f"New base_pack run {run_id} check {chk.get('name')!r} has status {chk.get('status')!r} != 'PASS'"
                )
        ds_cache = report.get("dataset_cache")
        if not isinstance(ds_cache, dict) or ds_cache.get("reused") is not True:
            raise ValueError(f"New base_pack run {run_id} requires dataset_cache.reused == True")

    dv = read_evidence_json(run_dir / "delivery-verification.json", sources, run_dir)
    if not isinstance(dv, dict) or dv.get("status") != "PASS" or dv.get("run_id") != run_id:
        raise ValueError(f"base_pack run {run_id} delivery-verification.json must be PASS")

    # Data identity & cache key verification
    di = read_evidence_json(run_dir / "data_identity.json", sources, run_dir)
    if not isinstance(di, dict) or not isinstance(di.get("method_cache_keys"), dict):
        raise ValueError(f"base_pack run {run_id} data_identity.json missing method_cache_keys")
    recorded_scm_key = _require_hex64(
        di["method_cache_keys"].get("SCM"),
        f"{run_id}:data_identity.method_cache_keys.SCM",
    )
    expected_live_key = FROZEN_LIVE_SCM_CACHE_KEYS[protocol]
    if is_new:
        if recorded_scm_key != expected_live_key:
            raise ValueError(
                f"New base_pack run {run_id} ({protocol}) SCM cache key={recorded_scm_key} != frozen {expected_live_key}"
            )
    elif not historical_mode:
        assert identity_rec is not None
        if recorded_scm_key != expected_live_key:
            rekey_binding = identity_rec.get("rekey_binding")
            if (
                not isinstance(rekey_binding, dict)
                or rekey_binding.get("historical_cache_key") != recorded_scm_key
                or rekey_binding.get("live_cache_key") != expected_live_key
                or rekey_binding.get("hdf5_sha_verified_equal") is not True
            ):
                raise ValueError(
                    f"Reused topic06 run {run_id} ({protocol}) cache key {recorded_scm_key} lacks verified HDF5 rekey binding"
                )

    # Request & training summary contract checks
    request = read_evidence_json(run_dir / "request.json", sources, run_dir)
    if not isinstance(request, dict) or request.get("run_id") != run_id or request.get("pack") != "base_pack":
        raise ValueError(f"base_pack run {run_id} request.json identity mismatch")
    req_cfg = request.get("config")
    if not isinstance(req_cfg, dict):
        raise ValueError(f"base_pack run {run_id} request.json missing config")
    req_val = req_cfg.get("validation")
    req_tr = req_cfg.get("training")
    if not isinstance(req_val, dict) or not isinstance(req_tr, dict):
        raise ValueError(f"base_pack run {run_id} request.json missing validation/training")
    if _require_int(req_val.get("seed"), f"{run_id}:request.validation.seed") != seed:
        raise ValueError(f"base_pack run {run_id} request seed mismatch")

    expected_val_gap = 1.0 if historical_mode else (2.0 if protocol in ALIGNED_CPK_PROTOCOLS else 9.0)
    req_gap = _require_finite_float(req_tr.get("val_gap_s"), f"{run_id}:request.training.val_gap_s", nonnegative=True)
    if not math.isclose(req_gap, expected_val_gap, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"base_pack run {run_id} request val_gap_s={req_gap} != {expected_val_gap}")
    if _require_int(req_tr.get("batch_size"), f"{run_id}:request.training.batch_size") != 16:
        raise ValueError(f"base_pack run {run_id} request batch_size != 16")
    if _require_int(req_tr.get("epochs"), f"{run_id}:request.training.epochs") != CANONICAL_EPOCHS:
        raise ValueError(f"base_pack run {run_id} request epochs != {CANONICAL_EPOCHS}")
    if req_tr.get("val_split_mode") != "periodic_blocked":
        raise ValueError(f"base_pack run {run_id} request val_split_mode != 'periodic_blocked'")
    req_vfrac = _require_finite_float(req_tr.get("val_fraction"), f"{run_id}:request.training.val_fraction")
    if not math.isclose(req_vfrac, 0.20, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"base_pack run {run_id} request val_fraction={req_vfrac} != 0.20")
    req_stride = req_tr.get("train_subsample_stride")
    if stride == 1:
        if req_stride is not None and _require_int(req_stride, f"{run_id}:request.stride") != 1:
            raise ValueError(f"base_pack run {run_id} stride=1 has invalid request train_subsample_stride={req_stride!r}")
    else:
        if _require_int(req_stride, f"{run_id}:request.stride") != stride:
            raise ValueError(f"base_pack run {run_id} request train_subsample_stride={req_stride!r} != {stride}")
    for bflag in ("bproto_radial_clean", "bproto_striation_product", "bproto_hybrid_ld_readout", "bproto_batch_renorm"):
        if bflag in req_tr and req_tr[bflag] is not True:
            raise ValueError(f"base_pack run {run_id} CPK-Net requires {bflag}=True")

    model_dir = run_dir / "project/outputs/networks_results/SCM" / CPK_MODEL_NAME
    summary_path = _required_single_glob(model_dir / "train_outputs", "*_summary_*.json", f"{run_id} training summary")
    tr_summary = read_evidence_json(summary_path, sources, run_dir)
    if not isinstance(tr_summary, dict):
        raise ValueError(f"base_pack run {run_id} training summary must be an object")
    if tr_summary.get("method") != "SCM" or tr_summary.get("model_name") != CPK_MODEL_NAME:
        raise ValueError(f"base_pack run {run_id} summary method/model_name mismatch")
    if _require_int(tr_summary.get("parameter_count"), f"{run_id}:summary.parameter_count") != CPK_PARAM_COUNT:
        raise ValueError(
            f"base_pack run {run_id} parameter_count={tr_summary.get('parameter_count')!r} != {CPK_PARAM_COUNT}"
        )
    if _require_int(tr_summary.get("seed"), f"{run_id}:summary.seed") != seed:
        raise ValueError(f"base_pack run {run_id} summary seed mismatch")
    sum_gap = _require_finite_float(tr_summary.get("val_gap_s"), f"{run_id}:summary.val_gap_s", nonnegative=True)
    if not math.isclose(sum_gap, expected_val_gap, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"base_pack run {run_id} summary val_gap_s={sum_gap} != {expected_val_gap}")
    if tr_summary.get("val_split_mode") != "periodic_blocked":
        raise ValueError(f"base_pack run {run_id} summary val_split_mode != 'periodic_blocked'")
    sum_vfrac = _require_finite_float(tr_summary.get("val_fraction"), f"{run_id}:summary.val_fraction")
    if not math.isclose(sum_vfrac, 0.20, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"base_pack run {run_id} summary val_fraction={sum_vfrac} != 0.20")
    if "batch_size" in tr_summary and tr_summary["batch_size"] is not None:
        if _require_int(tr_summary["batch_size"], f"{run_id}:summary.batch_size") != 16:
            raise ValueError(f"base_pack run {run_id} summary batch_size != 16")
    if "epochs" in tr_summary and tr_summary["epochs"] is not None:
        if _require_int(tr_summary["epochs"], f"{run_id}:summary.epochs") != CANONICAL_EPOCHS:
            raise ValueError(f"base_pack run {run_id} summary epochs != {CANONICAL_EPOCHS}")
    start_ep = _require_int(tr_summary.get("start_epoch"), f"{run_id}:summary.start_epoch", minimum=1)
    end_ep = _require_int(tr_summary.get("end_epoch"), f"{run_id}:summary.end_epoch", minimum=1)
    if end_ep - start_ep + 1 != CANONICAL_EPOCHS:
        raise ValueError(f"base_pack run {run_id} summary epoch span ({start_ep}..{end_ep}) != {CANONICAL_EPOCHS}")
    sum_stride = tr_summary.get("train_subsample_stride", 1)
    if _require_int(sum_stride, f"{run_id}:summary.train_subsample_stride") != stride:
        raise ValueError(f"base_pack run {run_id} summary train_subsample_stride={sum_stride!r} != {stride}")

    expected_train_n = (
        EXPECTED_HISTORICAL_Q1_Q2_TRAIN_WINDOWS[protocol][stride]
        if historical_mode
        else EXPECTED_ALIGNED_TRAIN_WINDOWS[protocol][stride]
    )
    expected_val_n = EXPECTED_VAL_WINDOWS[protocol]
    if "train_sample_count" in tr_summary:
        if _require_int(tr_summary["train_sample_count"], f"{run_id}:summary.train_sample_count") != expected_train_n:
            raise ValueError(f"base_pack run {run_id} summary train_sample_count != {expected_train_n}")
    if "train_indices" in tr_summary:
        if not isinstance(tr_summary["train_indices"], list) or len(tr_summary["train_indices"]) != expected_train_n:
            raise ValueError(f"base_pack run {run_id} summary train_indices count != {expected_train_n}")
    if "val_sample_count" in tr_summary:
        if _require_int(tr_summary["val_sample_count"], f"{run_id}:summary.val_sample_count") != expected_val_n:
            raise ValueError(f"base_pack run {run_id} summary val_sample_count != {expected_val_n}")
    if "val_indices" in tr_summary:
        if not isinstance(tr_summary["val_indices"], list) or len(tr_summary["val_indices"]) != expected_val_n:
            raise ValueError(f"base_pack run {run_id} summary val_indices count != {expected_val_n}")

    hist_matches = sorted(
        p for p in (model_dir / "train_outputs").glob("*_history_*.json")
        if not p.name.startswith("._") and p.is_file()
    )
    if hist_matches:
        if len(hist_matches) != 1:
            raise ValueError(f"base_pack run {run_id} expected single history JSON, found {len(hist_matches)}")
        hist_doc = read_evidence_json(hist_matches[0], sources, run_dir)
        if not isinstance(hist_doc, list) or len(hist_doc) != CANONICAL_EPOCHS:
            raise ValueError(f"base_pack run {run_id} training history length != {CANONICAL_EPOCHS}")

    # Verify report.json metrics entry & prediction CSV (exact Topic 07 rule: rel_tol=1e-9, abs_tol=1e-9)
    raw_metrics = report.get("metrics")
    if not isinstance(raw_metrics, list) or not raw_metrics:
        raise ValueError(f"base_pack run {run_id} report.json missing metrics list")
    matched = [
        m for m in raw_metrics
        if isinstance(m, dict) and m.get("method") == "SCM" and m.get("model") == CPK_MODEL_NAME
    ]
    if len(matched) != 1:
        raise ValueError(f"base_pack run {run_id} expected 1 SCM/{CPK_MODEL_NAME} metric entry, found {len(matched)}")
    metric_entry = matched[0]
    if _require_int(metric_entry.get("epochs"), f"{run_id}:report.metric.epochs") != CANONICAL_EPOCHS:
        raise ValueError(f"base_pack run {run_id} report metric epochs != {CANONICAL_EPOCHS}")
    expected_samples = EXPECTED_TEST_SAMPLES[protocol]
    if _require_int(metric_entry.get("samples"), f"{run_id}:report.metric.samples") != expected_samples:
        raise ValueError(f"base_pack run {run_id} report metric samples != {expected_samples}")

    pred_csv = _required_single_glob(model_dir / "test_outputs", "*_predictions_*.csv", f"{run_id} prediction CSV")
    recomputed, global_decomp, zone_metrics = _compute_verified_prediction_metrics(
        pred_csv,
        expected_tuples=expected_tuples,
        sources=sources,
        run_dir=run_dir,
        run_id=run_id,
    )

    if recomputed["samples"] != expected_samples:
        raise ValueError(f"base_pack run {run_id} CSV sample count mismatch")
    if metric_entry.get("source_segment_indices") != recomputed["source_segment_indices"]:
        raise ValueError(f"base_pack run {run_id} report source_segment_indices disagrees with prediction CSV")
    for raw_field in ("mae_km", "rmse_km", "bias_km", "debiased_rmse_km", "p95_abs_km", "max_error_km"):
        rep_val = _require_finite_float(metric_entry.get(raw_field), f"{run_id}:report.{raw_field}")
        if not math.isclose(
            rep_val,
            float(recomputed[raw_field]),
            rel_tol=BASE_PACK_METRIC_TOL,
            abs_tol=BASE_PACK_METRIC_TOL,
        ):
            raise ValueError(
                f"base_pack run {run_id} recomputed {raw_field}={recomputed[raw_field]} != report {rep_val}"
            )

    if historical_mode:
        return {
            "run_id": run_id,
            "protocol": protocol,
            "stride": stride,
            "seed": seed,
            "mae_km": float(recomputed["mae_km"]),
            "mae_m": float(recomputed["mae_km"]) * 1000.0,
            "train_windows": expected_train_n,
        }

    assert identity_rec is not None
    return _build_slot_row(
        run_id=run_id,
        source_origin=source_origin,
        channel="base_pack",
        model="CPK-Net",
        protocol=protocol,
        stride=stride,
        seed=seed,
        recomputed=recomputed,
        global_decomp=global_decomp,
        zone_metrics=zone_metrics,
        identity_rec=identity_rec,
        code_or_source_sha256=source_sha,
    )


def verify_cross_method_sample_parity(
    entries: list[dict[str, object]],
    sample_identity: dict[str, object],
    *,
    active_strides: tuple[int, ...],
) -> dict[str, dict[str, object]]:
    """Enforce exact cross-method (train, validation, heldout) sample-identity parity for every (Q, stride) cell."""
    runs_map = sample_identity["runs"]
    proto_refs = sample_identity["protocol_references"]
    assert isinstance(runs_map, dict) and isinstance(proto_refs, dict)

    cell_digests: dict[tuple[str, int], dict[str, tuple[int, str, str, str]]] = {}
    verified_records: dict[str, dict[str, object]] = {}

    for entry in entries:
        run_id = str(entry["run_id"])
        rec = runs_map.get(run_id)
        if not isinstance(rec, dict):
            raise ValueError(f"Run {run_id!r} missing from sample_identity_manifest['runs']")
        for field in ("run_id", "channel", "source_origin", "model", "protocol", "stride", "seed"):
            if rec.get(field) != entry[field]:
                raise ValueError(
                    f"sample_identity_manifest['runs'][{run_id!r}].{field}={rec.get(field)!r} "
                    f"!= ledger {entry[field]!r}"
                )
        train_h5_sha = _require_hex64(rec.get("train_h5_sha256"), f"{run_id}.train_h5_sha256")
        heldout_h5_sha = _require_hex64(rec.get("heldout_h5_sha256"), f"{run_id}.heldout_h5_sha256")
        if train_h5_sha == heldout_h5_sha:
            raise ValueError(f"Run {run_id!r} has identical train_h5_sha256 and heldout_h5_sha256")
        if not isinstance(rec.get("mapping_source"), str) or not str(rec["mapping_source"]).strip():
            raise ValueError(f"Run {run_id!r} missing mapping_source in sample_identity_manifest")

        protocol = str(entry["protocol"])
        stride = int(entry["stride"])
        tr_tuple = _validate_partition_digest(rec.get("train"), f"{run_id}.train")
        va_tuple = _validate_partition_digest(rec.get("validation"), f"{run_id}.validation")
        ho_tuple = _validate_partition_digest(rec.get("heldout"), f"{run_id}.heldout")

        exp_tr = EXPECTED_ALIGNED_TRAIN_WINDOWS[protocol][stride]
        exp_va = EXPECTED_VAL_WINDOWS[protocol]
        exp_ho = EXPECTED_TEST_SAMPLES[protocol]
        if tr_tuple[0] != exp_tr:
            raise ValueError(f"Run {run_id} ({protocol} s{stride}) train count={tr_tuple[0]} != {exp_tr}")
        if va_tuple[0] != exp_va:
            raise ValueError(f"Run {run_id} ({protocol} s{stride}) val count={va_tuple[0]} != {exp_va}")
        if ho_tuple[0] != exp_ho:
            raise ValueError(f"Run {run_id} ({protocol} s{stride}) heldout count={ho_tuple[0]} != {exp_ho}")
        if ho_tuple != proto_refs[protocol]["digest_tuple"]:
            raise ValueError(
                f"Run {run_id} ({protocol}) heldout digest {ho_tuple} != canonical protocol_references digest"
            )

        cell_key = (protocol, stride)
        current = {"train": tr_tuple, "validation": va_tuple, "heldout": ho_tuple}
        if cell_key not in cell_digests:
            cell_digests[cell_key] = current
        else:
            ref = cell_digests[cell_key]
            for part in ("train", "validation", "heldout"):
                if current[part] != ref[part]:
                    raise ValueError(
                        f"Cross-method sample-identity mismatch at ({protocol}, stride={stride}) "
                        f"in partition '{part}' for run {run_id} ({entry['model']}, seed={entry['seed']}): "
                        f"{current[part]} != {ref[part]}"
                    )
        verified_records[run_id] = rec

    expected_cells = {(q, s) for q in PROTOCOLS for s in active_strides}
    if set(cell_digests) != expected_cells:
        raise ValueError(f"Verified parity cells mismatch: {sorted(set(cell_digests) ^ expected_cells)}")
    return verified_records


# ---------------------------------------------------------------------------
# Statistical aggregation, paired differences, slopes, window sensitivity
# ---------------------------------------------------------------------------


def _seed_scoped_values(
    slots: list[dict[str, object]],
    *,
    scope: str,
    model: str,
    stride: int,
    metric_key: str,
) -> dict[int, float]:
    """Within each seed, equal-weight average across scope protocols (Q1..Q4 / Forward / Reverse / Macro)."""
    protocols = SCOPE_PROTOCOLS[scope]
    lookup: dict[tuple[str, int], float] = {}
    for row in slots:
        if row["model"] == model and int(row["stride"]) == stride and str(row["protocol"]) in protocols:
            lookup[(str(row["protocol"]), int(row["seed"]))] = float(row["_metrics_km"][metric_key])
    out: dict[int, float] = {}
    for seed in SEEDS:
        vals = [lookup[(q, seed)] for q in protocols]
        out[seed] = math.fsum(vals) / len(vals)
    return out


def build_aggregated_metrics(
    slots: list[dict[str, object]],
    *,
    active_strides: tuple[int, ...],
) -> tuple[list[dict[str, object]], dict[str, dict[str, dict[str, dict[str, object]]]]]:
    """Build aggregated_metrics rows using strict within-seed-then-across-seeds protocol averaging."""
    rows: list[dict[str, object]] = []
    nested: dict[str, dict[str, dict[str, dict[str, object]]]] = {}

    for scope in SCOPES:
        nested[scope] = {}
        for model in ALL_MODELS:
            nested[scope][model] = {}
            mae_100_by_seed = _seed_scoped_values(slots, scope=scope, model=model, stride=1, metric_key="mae")
            for stride in active_strides:
                dlabel = STRIDE_RATIO_LABELS[stride]
                mae_s = _seed_scoped_values(slots, scope=scope, model=model, stride=stride, metric_key="mae")
                rmse_s = _seed_scoped_values(slots, scope=scope, model=model, stride=stride, metric_key="rmse")
                deb_s = _seed_scoped_values(slots, scope=scope, model=model, stride=stride, metric_key="debiased_rmse")
                bias_s = _seed_scoped_values(slots, scope=scope, model=model, stride=stride, metric_key="bias")
                abias_s = _seed_scoped_values(slots, scope=scope, model=model, stride=stride, metric_key="abs_bias")
                bshare_s = _seed_scoped_values(
                    slots, scope=scope, model=model, stride=stride, metric_key="bias_energy_share"
                )
                nmae_s = _seed_scoped_values(slots, scope=scope, model=model, stride=stride, metric_key="near_mae")
                mmae_s = _seed_scoped_values(slots, scope=scope, model=model, stride=stride, metric_key="mid_mae")
                fmae_s = _seed_scoped_values(slots, scope=scope, model=model, stride=stride, metric_key="far_mae")
                nbias_s = _seed_scoped_values(slots, scope=scope, model=model, stride=stride, metric_key="near_bias")
                mbias_s = _seed_scoped_values(slots, scope=scope, model=model, stride=stride, metric_key="mid_bias")
                fbias_s = _seed_scoped_values(slots, scope=scope, model=model, stride=stride, metric_key="far_bias")

                mae_stat = describe_km([mae_s[sd] for sd in SEEDS])
                rmse_stat = describe_km([rmse_s[sd] for sd in SEEDS])
                deb_stat = describe_km([deb_s[sd] for sd in SEEDS])
                bias_stat = describe_km([bias_s[sd] for sd in SEEDS])
                abias_stat = describe_km([abias_s[sd] for sd in SEEDS])
                bshare_stat = describe_ratio([bshare_s[sd] for sd in SEEDS])
                nmae_stat = describe_km([nmae_s[sd] for sd in SEEDS])
                mmae_stat = describe_km([mmae_s[sd] for sd in SEEDS])
                fmae_stat = describe_km([fmae_s[sd] for sd in SEEDS])
                nbias_stat = describe_km([nbias_s[sd] for sd in SEEDS])
                mbias_stat = describe_km([mbias_s[sd] for sd in SEEDS])
                fbias_stat = describe_km([fbias_s[sd] for sd in SEEDS])

                delta_vals_km = [mae_s[sd] - mae_100_by_seed[sd] for sd in SEEDS]
                delta_stat = describe_km(delta_vals_km)

                row = {
                    "scope": scope,
                    "model": model,
                    "stride": stride,
                    "density_label": dlabel,
                    "n_seeds": len(SEEDS),
                    "mae_mean_m": float(mae_stat["mean_m"]),
                    "mae_sd_m": float(mae_stat["sd_m"]),
                    "rmse_mean_m": float(rmse_stat["mean_m"]),
                    "rmse_sd_m": float(rmse_stat["sd_m"]),
                    "debiased_rmse_mean_m": float(deb_stat["mean_m"]),
                    "debiased_rmse_sd_m": float(deb_stat["sd_m"]),
                    "bias_mean_m": float(bias_stat["mean_m"]),
                    "bias_sd_m": float(bias_stat["sd_m"]),
                    "abs_bias_mean_m": float(abias_stat["mean_m"]),
                    "abs_bias_sd_m": float(abias_stat["sd_m"]),
                    "bias_energy_share_mean": float(bshare_stat["mean"]),
                    "near_mae_mean_m": float(nmae_stat["mean_m"]),
                    "near_mae_sd_m": float(nmae_stat["sd_m"]),
                    "mid_mae_mean_m": float(mmae_stat["mean_m"]),
                    "mid_mae_sd_m": float(mmae_stat["sd_m"]),
                    "far_mae_mean_m": float(fmae_stat["mean_m"]),
                    "far_mae_sd_m": float(fmae_stat["sd_m"]),
                    "near_bias_mean_m": float(nbias_stat["mean_m"]),
                    "mid_bias_mean_m": float(mbias_stat["mean_m"]),
                    "far_bias_mean_m": float(fbias_stat["mean_m"]),
                    "delta_vs_100pct_mae_mean_m": float(delta_stat["mean_m"]),
                    "delta_vs_100pct_mae_sd_m": float(delta_stat["sd_m"]),
                }
                rows.append(row)
                nested[scope][model][dlabel] = row

    return rows, nested


def build_paired_differences(
    slots: list[dict[str, object]],
    *,
    active_strides: tuple[int, ...],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Compute per-seed paired MAE differences (CPK-Net - Comparator), overtakes, and sign changes."""
    rows: list[dict[str, object]] = []
    overtakes: list[dict[str, object]] = []
    sign_changes: list[dict[str, object]] = []

    for scope in SCOPES:
        for comparator in COMPLETE_MODELS:
            stride_means: list[tuple[int, float]] = []
            for stride in active_strides:
                dlabel = STRIDE_RATIO_LABELS[stride]
                cpk_by_seed = _seed_scoped_values(slots, scope=scope, model="CPK-Net", stride=stride, metric_key="mae")
                cmp_by_seed = _seed_scoped_values(slots, scope=scope, model=comparator, stride=stride, metric_key="mae")
                diffs_km = [cpk_by_seed[sd] - cmp_by_seed[sd] for sd in SEEDS]
                diff_stat = describe_km(diffs_km)
                diffs_m = [float(v) for v in diff_stat["values_m"]]
                diff_mean_m = float(diff_stat["mean_m"])
                diff_sd_m = float(diff_stat["sd_m"])
                cpk_wins = sum(1 for d in diffs_m if d < 0.0)
                sign_consistent = all(d < 0.0 for d in diffs_m) or all(d > 0.0 for d in diffs_m)
                overtakes_cpk = diff_mean_m > 0.0

                row = {
                    "scope": scope,
                    "comparator": comparator,
                    "stride": stride,
                    "density_label": dlabel,
                    "n_seeds": len(SEEDS),
                    "diff_mae_mean_m": diff_mean_m,
                    "diff_mae_sd_m": diff_sd_m,
                    "diff_seed_2026_m": diffs_m[0],
                    "diff_seed_2027_m": diffs_m[1],
                    "diff_seed_2028_m": diffs_m[2],
                    "cpk_wins_count": cpk_wins,
                    "sign_consistent": sign_consistent,
                    "comparator_overtakes_cpk": overtakes_cpk,
                }
                rows.append(row)
                stride_means.append((stride, diff_mean_m))
                if overtakes_cpk:
                    overtakes.append(dict(row))

            # Detect sign flips between adjacent measured densities
            for (s_prev, d_prev), (s_next, d_next) in zip(stride_means, stride_means[1:]):
                if d_prev * d_next < 0.0:
                    sign_changes.append(
                        {
                            "scope": scope,
                            "comparator": comparator,
                            "from_stride": s_prev,
                            "to_stride": s_next,
                            "from_density": STRIDE_RATIO_LABELS[s_prev],
                            "to_density": STRIDE_RATIO_LABELS[s_next],
                            "from_diff_mae_mean_m": d_prev,
                            "to_diff_mae_mean_m": d_next,
                            "direction": "cpk_to_comparator" if d_prev < 0.0 < d_next else "comparator_to_cpk",
                        }
                    )

    return rows, overtakes, sign_changes


def build_degradation_slopes(
    slots: list[dict[str, object]],
    *,
    active_strides: tuple[int, ...],
) -> list[dict[str, object]]:
    """Compute per-seed OLS degradation slopes over x = log2(stride) (m / halving) and R^2."""
    x_vals = [math.log2(float(s)) for s in active_strides]
    rows: list[dict[str, object]] = []
    for scope in SCOPES:
        for model in ALL_MODELS:
            by_stride = {
                s: _seed_scoped_values(slots, scope=scope, model=model, stride=s, metric_key="mae")
                for s in active_strides
            }
            slopes_km: list[float] = []
            r2_vals: list[float] = []
            for sd in SEEDS:
                y_km = [by_stride[s][sd] for s in active_strides]
                slope_km, r2 = _ols_slope_and_r2(x_vals, y_km)
                slopes_km.append(slope_km)
                if r2 is not None:
                    r2_vals.append(r2)
            slope_stat = describe_km(slopes_km)
            mae_100_stat = describe_km([by_stride[1][sd] for sd in SEEDS])
            mae_12p5_stat = describe_km([by_stride[8][sd] for sd in SEEDS])
            mae_100_mean_m = float(mae_100_stat["mean_m"])
            mae_12p5_mean_m = float(mae_12p5_stat["mean_m"])
            total_deg_m = mae_12p5_mean_m - mae_100_mean_m
            total_deg_pct = (total_deg_m / mae_100_mean_m * 100.0) if mae_100_mean_m > 0.0 else 0.0
            r2_mean: float | str = (math.fsum(r2_vals) / len(r2_vals)) if r2_vals else ""

            rows.append(
                {
                    "scope": scope,
                    "model": model,
                    "n_seeds": len(SEEDS),
                    "slope_mae_mean_m_per_halving": float(slope_stat["mean_m"]),
                    "slope_mae_sd_m_per_halving": float(slope_stat["sd_m"]),
                    "mae_100pct_mean_m": mae_100_mean_m,
                    "mae_12p5pct_mean_m": mae_12p5_mean_m,
                    "total_degradation_m": total_deg_m,
                    "total_degradation_pct": total_deg_pct,
                    "slope_r2_mean": r2_mean,
                }
            )
    return rows


def _extract_verified_id_set(
    mapping: object,
    *,
    protocol: str,
    stride: int,
    expected_count: int,
    label: str,
) -> set[int]:
    if not isinstance(mapping, dict) or protocol not in mapping or not isinstance(mapping[protocol], dict):
        raise ValueError(f"sample_identity_manifest missing {label}[{protocol!r}]")
    entry = mapping[protocol].get(str(stride))
    if not isinstance(entry, dict):
        raise ValueError(f"sample_identity_manifest missing {label}[{protocol!r}][{str(stride)!r}]")
    ids = entry.get("ids")
    if not isinstance(ids, list) or len(ids) != expected_count:
        raise ValueError(
            f"{label}[{protocol}][{stride}].ids length={len(ids) if isinstance(ids, list) else None} != {expected_count}"
        )
    int_ids = [_require_int(v, f"{label}[{protocol}][{stride}].ids", minimum=1) for v in ids]
    if len(set(int_ids)) != expected_count:
        raise ValueError(f"{label}[{protocol}][{stride}].ids contains duplicates")
    if _require_int(entry.get("count"), f"{label}[{protocol}][{stride}].count") != expected_count:
        raise ValueError(f"{label}[{protocol}][{stride}].count != {expected_count}")
    if _require_hex64(entry.get("ids_sha256"), f"{label}[{protocol}][{stride}].ids_sha256") != compact_int_sha256(int_ids):
        raise ValueError(f"{label}[{protocol}][{stride}].ids_sha256 mismatch")
    return set(int_ids)


def build_window_sensitivity_q1_q2(
    slots: list[dict[str, object]],
    historical_records: list[dict[str, object]],
    sample_identity: dict[str, object],
    *,
    active_strides: tuple[int, ...],
) -> list[dict[str, object]]:
    """Compute exact Q1, Q2, and Q1_Q2_Mean window-sensitivity comparison (val_gap_s=2.0 vs 1.0)."""
    if not historical_records:
        return []

    aligned_lookup: dict[tuple[str, int, int], float] = {}
    aligned_train_sha: dict[tuple[str, int], str] = {}
    for row in slots:
        if row["model"] == "CPK-Net" and str(row["protocol"]) in ALIGNED_CPK_PROTOCOLS:
            q = str(row["protocol"])
            s = int(row["stride"])
            sd = int(row["seed"])
            aligned_lookup[(q, s, sd)] = float(row["_metrics_km"]["mae"])
            aligned_train_sha[(q, s)] = str(row["train_ids_sha256"])

    hist_lookup: dict[tuple[str, int, int], float] = {
        (str(r["protocol"]), int(r["stride"]), int(r["seed"])): float(r["mae_km"])
        for r in historical_records
    }

    aligned_ids_map = sample_identity["aligned_cpk_q1_q2_train_ids"]
    hist_ids_map = sample_identity["historical_cpk_q1_q2_train_ids"]

    per_q_sets: dict[tuple[str, int], tuple[set[int], set[int]]] = {}
    rows: list[dict[str, object]] = []

    for protocol in ALIGNED_CPK_PROTOCOLS:
        for stride in active_strides:
            old_set = _extract_verified_id_set(
                hist_ids_map,
                protocol=protocol,
                stride=stride,
                expected_count=EXPECTED_HISTORICAL_Q1_Q2_TRAIN_WINDOWS[protocol][stride],
                label="historical_cpk_q1_q2_train_ids",
            )
            new_set = _extract_verified_id_set(
                aligned_ids_map,
                protocol=protocol,
                stride=stride,
                expected_count=EXPECTED_ALIGNED_TRAIN_WINDOWS[protocol][stride],
                label="aligned_cpk_q1_q2_train_ids",
            )
            if compact_int_sha256(sorted(new_set)) != aligned_train_sha[(protocol, stride)]:
                raise ValueError(
                    f"aligned_cpk_q1_q2_train_ids[{protocol}][{stride}] disagrees with verified CPK-Net run train_ids_sha256"
                )
            per_q_sets[(protocol, stride)] = (old_set, new_set)

            shared = len(old_set & new_set)
            old_only = len(old_set - new_set)
            new_only = len(new_set - old_set)
            if stride == 1 and (shared != len(new_set) or old_only != 10 or new_only != 0):
                raise ValueError(
                    f"Full-density (stride=1) {protocol} window purge must remove exactly 10 windows "
                    f"(shared={shared}, old_only={old_only}, new_only={new_only})"
                )

            old_km = [hist_lookup[(protocol, stride, sd)] for sd in SEEDS]
            new_km = [aligned_lookup[(protocol, stride, sd)] for sd in SEEDS]
            deltas_km = [n - o for n, o in zip(new_km, old_km)]
            old_stat = describe_km(old_km)
            new_stat = describe_km(new_km)
            delta_stat = describe_km(deltas_km)
            deltas_m = [float(v) for v in delta_stat["values_m"]]

            rows.append(
                {
                    "protocol": protocol,
                    "stride": stride,
                    "density_label": STRIDE_RATIO_LABELS[stride],
                    "comparison_type": "10_window_purge_only" if stride == 1 else "gap_change_plus_re_subsampling",
                    "old_train_windows": len(old_set),
                    "new_train_windows": len(new_set),
                    "shared_train_windows": shared,
                    "old_only_windows": old_only,
                    "new_only_windows": new_only,
                    "n_seeds": len(SEEDS),
                    "old_mae_mean_m": float(old_stat["mean_m"]),
                    "old_mae_sd_m": float(old_stat["sd_m"]),
                    "new_mae_mean_m": float(new_stat["mean_m"]),
                    "new_mae_sd_m": float(new_stat["sd_m"]),
                    "delta_new_minus_old_mean_m": float(delta_stat["mean_m"]),
                    "delta_new_minus_old_sd_m": float(delta_stat["sd_m"]),
                    "delta_seed_2026_m": deltas_m[0],
                    "delta_seed_2027_m": deltas_m[1],
                    "delta_seed_2028_m": deltas_m[2],
                }
            )

    # Pooled Q1_Q2_Mean rows (within-seed equal-weight average across Q1 & Q2, then across-seed mean ± SD)
    for stride in active_strides:
        old_q1, new_q1 = per_q_sets[("Q1", stride)]
        old_q2, new_q2 = per_q_sets[("Q2", stride)]
        old_km = [
            0.5 * (hist_lookup[("Q1", stride, sd)] + hist_lookup[("Q2", stride, sd)])
            for sd in SEEDS
        ]
        new_km = [
            0.5 * (aligned_lookup[("Q1", stride, sd)] + aligned_lookup[("Q2", stride, sd)])
            for sd in SEEDS
        ]
        deltas_km = [n - o for n, o in zip(new_km, old_km)]
        old_stat = describe_km(old_km)
        new_stat = describe_km(new_km)
        delta_stat = describe_km(deltas_km)
        deltas_m = [float(v) for v in delta_stat["values_m"]]

        rows.append(
            {
                "protocol": "Q1_Q2_Mean",
                "stride": stride,
                "density_label": STRIDE_RATIO_LABELS[stride],
                "comparison_type": "10_window_purge_only" if stride == 1 else "gap_change_plus_re_subsampling",
                "old_train_windows": len(old_q1) + len(old_q2),
                "new_train_windows": len(new_q1) + len(new_q2),
                "shared_train_windows": len(old_q1 & new_q1) + len(old_q2 & new_q2),
                "old_only_windows": len(old_q1 - new_q1) + len(old_q2 - new_q2),
                "new_only_windows": len(new_q1 - old_q1) + len(new_q2 - old_q2),
                "n_seeds": len(SEEDS),
                "old_mae_mean_m": float(old_stat["mean_m"]),
                "old_mae_sd_m": float(old_stat["sd_m"]),
                "new_mae_mean_m": float(new_stat["mean_m"]),
                "new_mae_sd_m": float(new_stat["sd_m"]),
                "delta_new_minus_old_mean_m": float(delta_stat["mean_m"]),
                "delta_new_minus_old_sd_m": float(delta_stat["sd_m"]),
                "delta_seed_2026_m": deltas_m[0],
                "delta_seed_2027_m": deltas_m[1],
                "delta_seed_2028_m": deltas_m[2],
            }
        )

    return rows


def build_method_budgets(*, active_strides: tuple[int, ...]) -> list[dict[str, object]]:
    """Build complete method parameter, simulation pretraining, and update-step budget table."""
    rows: list[dict[str, object]] = []
    for model in ALL_MODELS:
        spec = METHOD_SPECS[model]
        for protocol in PROTOCOLS:
            full_train = EXPECTED_ALIGNED_TRAIN_WINDOWS[protocol][1]
            val_win = EXPECTED_VAL_WINDOWS[protocol]
            full_total = full_train + val_win
            for stride in active_strides:
                active_train = EXPECTED_ALIGNED_TRAIN_WINDOWS[protocol][stride]
                budget = compute_method_step_budget(model, active_train, CANONICAL_EPOCHS)
                rows.append(
                    {
                        "model": model,
                        "protocol": protocol,
                        "stride": stride,
                        "density_label": STRIDE_RATIO_LABELS[stride],
                        "parameter_count": int(spec["parameter_count"]),
                        "pretrain_domain": str(spec["pretrain_domain"]),
                        "pretrain_samples": int(spec["pretrain_samples"]),
                        "pretrain_epochs": int(spec["pretrain_epochs"]),
                        "batch_size": int(budget["batch_size"]),
                        "target_epochs": CANONICAL_EPOCHS,
                        "active_train_windows": active_train,
                        "val_windows": val_win,
                        "full_train_plus_val": full_total,
                        "total_label_retention": (active_train + val_win) / full_total,
                        "val_share_of_used_labels": val_win / (active_train + val_win),
                        "steps_per_epoch": int(budget["steps_per_epoch"]),
                        "tail_batch_size": int(budget["tail_batch_size"]),
                        "total_updates": int(budget["total_updates"]),
                        "full_batch_degenerated": bool(budget["full_batch_degenerated"]),
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# Markdown renderers
# ---------------------------------------------------------------------------


def _fmt_pm(mean_m: float, sd_m: float, *, signed: bool = False) -> str:
    return format_stat_m({"mean_m": mean_m, "sd_m": sd_m}, signed=signed)


def render_aggregated_metrics_md(rows: list[dict[str, object]], *, mode: str) -> str:
    lines = [
        f"# Topic 10 Aggregated Metrics (`mode={mode}`)",
        "",
        "> Aggregation rule: equal-weight average across scope protocols within each seed `{2026, 2027, 2028}` first, "
        "then mean ± sample SD (`ddof=1`) across the 3 seeds. All distance metrics in meters.",
        "",
        "| Scope | Model | Density | MAE (m) | RMSE (m) | Debiased RMSE (m) | Bias (m) | |Bias| (m) | Bias Share | Near MAE (m) | Mid MAE (m) | Far MAE (m) | Δ vs 100% MAE (m) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['scope']}` | `{r['model']}` | `{r['density_label']}` | "
            f"{_fmt_pm(r['mae_mean_m'], r['mae_sd_m'])} | "
            f"{_fmt_pm(r['rmse_mean_m'], r['rmse_sd_m'])} | "
            f"{_fmt_pm(r['debiased_rmse_mean_m'], r['debiased_rmse_sd_m'])} | "
            f"{_fmt_pm(r['bias_mean_m'], r['bias_sd_m'], signed=True)} | "
            f"{_fmt_pm(r['abs_bias_mean_m'], r['abs_bias_sd_m'])} | "
            f"{float(r['bias_energy_share_mean']) * 100.0:.1f}% | "
            f"{_fmt_pm(r['near_mae_mean_m'], r['near_mae_sd_m'])} | "
            f"{_fmt_pm(r['mid_mae_mean_m'], r['mid_mae_sd_m'])} | "
            f"{_fmt_pm(r['far_mae_mean_m'], r['far_mae_sd_m'])} | "
            f"{_fmt_pm(r['delta_vs_100pct_mae_mean_m'], r['delta_vs_100pct_mae_sd_m'], signed=True)} |"
        )
    return "\n".join(lines) + "\n"


def render_paired_differences_md(
    rows: list[dict[str, object]],
    overtakes: list[dict[str, object]],
    sign_changes: list[dict[str, object]],
    *,
    mode: str,
) -> str:
    lines = [
        f"# Topic 10 Paired MAE Differences: `CPK-Net - Comparator` (`mode={mode}`)",
        "",
        "> Negative values indicate `CPK-Net` has lower MAE (wins); positive values indicate the comparator overtakes `CPK-Net`.",
        "",
        "| Scope | Comparator | Density | Diff Mean ± SD (m) | s2026 (m) | s2027 (m) | s2028 (m) | CPK Wins | Sign Consistent | Comparator Overtakes |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['scope']}` | `{r['comparator']}` | `{r['density_label']}` | "
            f"{_fmt_pm(r['diff_mae_mean_m'], r['diff_mae_sd_m'], signed=True)} | "
            f"{float(r['diff_seed_2026_m']):+.2f} | "
            f"{float(r['diff_seed_2027_m']):+.2f} | "
            f"{float(r['diff_seed_2028_m']):+.2f} | "
            f"{r['cpk_wins_count']}/3 | {r['sign_consistent']} | {r['comparator_overtakes_cpk']} |"
        )
    lines.extend(["", f"## Overtake Summary ({len(overtakes)} entries)", ""])
    if not overtakes:
        lines.append("No comparator achieved lower mean MAE than `CPK-Net` in any audited scope/density cell.")
    else:
        for ov in overtakes:
            lines.append(
                f"- `{ov['scope']}` @ `{ov['density_label']}` vs `{ov['comparator']}`: "
                f"`{_fmt_pm(ov['diff_mae_mean_m'], ov['diff_mae_sd_m'], signed=True)} m` "
                f"(CPK wins {ov['cpk_wins_count']}/3, sign_consistent={ov['sign_consistent']})"
            )
    lines.extend(["", f"## Adjacent-Density Sign Changes ({len(sign_changes)} transitions)", ""])
    if not sign_changes:
        lines.append("No sign change in `CPK-Net - Comparator` mean MAE occurred between adjacent measured densities.")
    else:
        for sc in sign_changes:
            lines.append(
                f"- `{sc['scope']}` vs `{sc['comparator']}`: `{sc['from_density']} -> {sc['to_density']}` "
                f"(`{float(sc['from_diff_mae_mean_m']):+.2f} m -> {float(sc['to_diff_mae_mean_m']):+.2f} m`, "
                f"`{sc['direction']}`)"
            )
    return "\n".join(lines) + "\n"


def render_degradation_slopes_md(rows: list[dict[str, object]], *, mode: str) -> str:
    note = (
        "OLS over `x = log2(stride) in {0, 1, 2, 3}` per seed, then mean ± SD (`ddof=1`)."
        if mode == "full4"
        else "Two-point endpoint slope `(MAE_12.5% - MAE_100%) / 3.0` per seed (`R^2` omitted for 2 points)."
    )
    lines = [
        f"# Topic 10 Cross-Density Degradation Slopes (`mode={mode}`)",
        "",
        f"> {note}",
        "",
        "| Scope | Model | Slope (m / halving) | 100% MAE (m) | 12.5% MAE (m) | Total Δ (m) | Total Δ (%) | Mean R² |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        r2_str = f"{float(r['slope_r2_mean']):.4f}" if r["slope_r2_mean"] != "" else "—"
        lines.append(
            f"| `{r['scope']}` | `{r['model']}` | "
            f"{_fmt_pm(r['slope_mae_mean_m_per_halving'], r['slope_mae_sd_m_per_halving'], signed=True)} | "
            f"{float(r['mae_100pct_mean_m']):.2f} | "
            f"{float(r['mae_12p5pct_mean_m']):.2f} | "
            f"{float(r['total_degradation_m']):+.2f} | "
            f"{float(r['total_degradation_pct']):+.2f}% | "
            f"{r2_str} |"
        )
    return "\n".join(lines) + "\n"


def render_window_sensitivity_md(rows: list[dict[str, object]], *, mode: str) -> str:
    lines = [
        f"# Topic 10 Q1/Q2 Window-Alignment Sensitivity (`mode={mode}`)",
        "",
        "> Compares aligned `CPK-Net` (`val_gap_s = 2.0`) against historical Topic 06 `CPK-Net` (`val_gap_s = 1.0`). "
        "At `100%` (`stride=1`), difference isolates the exact 10-window purge (`640->630`, `560->550`); "
        "at sparse densities (`stride>1`), difference reflects both safety-gap change and re-subsampling from the purged pool. "
        "`Q1_Q2_Mean` reports pooled Q1+Q2 window counts and equal-weight within-seed-then-across-seeds MAE averages.",
        "",
    ]
    if not rows:
        lines.append("No historical Q1/Q2 CPK-Net runs were supplied in the ledger.")
        return "\n".join(lines) + "\n"
    lines.extend(
        [
            "| Protocol | Density | Comparison Type | Old / New / Shared (Old-Only / New-Only) | Old MAE (m) | New MAE (m) | Δ (New - Old) (m) |",
            "|---|---|---|---|---:|---:|---:|",
        ]
    )
    for r in rows:
        win_str = (
            f"{r['old_train_windows']} / {r['new_train_windows']} / {r['shared_train_windows']} "
            f"({r['old_only_windows']} / {r['new_only_windows']})"
        )
        lines.append(
            f"| `{r['protocol']}` | `{r['density_label']}` | `{r['comparison_type']}` | {win_str} | "
            f"{_fmt_pm(r['old_mae_mean_m'], r['old_mae_sd_m'])} | "
            f"{_fmt_pm(r['new_mae_mean_m'], r['new_mae_sd_m'])} | "
            f"{_fmt_pm(r['delta_new_minus_old_mean_m'], r['delta_new_minus_old_sd_m'], signed=True)} |"
        )
    return "\n".join(lines) + "\n"


def render_method_budgets_md(rows: list[dict[str, object]], *, mode: str) -> str:
    lines = [
        f"# Topic 10 Method Capacity, Pretraining, and Target-Domain Update Budgets (`mode={mode}`)",
        "",
        "> Disclosures:",
        f"> - `CPK-Net`: `168,084` params (`bs=16`); at `Q4 @ 50%` (`N_tr=241`), `241 % 16 == 1` triggers `drop_last=True` (`15` steps/epoch, `1,500` total updates).",
        "> - `ACA_Author`: `40,502,545` params (`bs=32`, from scratch, zero pretraining).",
        "> - `LD_Paper`: `30,017,573` params (`bs=64`), KRAKEN simulation pretraining `47,817` train + `5,313` val = `53,130` samples (`20` epochs).",
        "> - `MTCL_Paper`: `12,288,771` total params (only `head_s` `348,801` trainable in target finetune; all three task heads total `1,046,403` with `head_p`/`head_sps`, ResNet18 backbone, and BN explicitly frozen; `bs=200`), dual-environment simulation pretraining `32,440` train pairs + `3,600` val pairs (`200` epochs).",
        "",
        "| Model | Protocol | Density | Params | Pretrain Domain | Pretrain N (ep) | BS | Train / Val | Label Retention | Val Share | Steps/ep (Tail) | Total Updates | Full-Batch |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['model']}` | `{r['protocol']}` | `{r['density_label']}` | "
            f"{int(r['parameter_count']):,} | `{r['pretrain_domain']}` | "
            f"{int(r['pretrain_samples']):,} ({r['pretrain_epochs']}) | {r['batch_size']} | "
            f"{r['active_train_windows']} / {r['val_windows']} | "
            f"{float(r['total_label_retention']) * 100.0:.1f}% | "
            f"{float(r['val_share_of_used_labels']) * 100.0:.1f}% | "
            f"{r['steps_per_epoch']} ({r['tail_batch_size']}) | "
            f"{int(r['total_updates']):,} | {r['full_batch_degenerated']} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main orchestrator & CLI
# ---------------------------------------------------------------------------


def summarize_topic10(
    *,
    ledger_path: Path,
    sample_identity_path: Path,
    mode: str,
    output_dir: Path | None = None,
    project_root: Path | None = None,
    runs_root: Path | None = None,
    historical_cpk_q1_q2_ledger_path: Path | None = None,
) -> dict[str, object]:
    """Execute complete Topic 10 audit, statistical aggregation, and deliverable emission."""
    proj_root = (project_root if project_root is not None else PROJECT).resolve()
    target_out = output_dir if output_dir is not None else (proj_root / DEFAULT_OUTPUT_REL)
    safe_out = assert_safe_output_dir(target_out, project_root=proj_root)
    data_root = (runs_root if runs_root is not None else (proj_root / "output/data")).resolve()

    sources: dict[str, dict] = {}

    # 1. Load & validate ledger and remote sample-identity manifest
    ledger = load_and_validate_ledger(
        ledger_path,
        mode=mode,
        sources=sources,
        historical_ledger_path=historical_cpk_q1_q2_ledger_path,
    )
    active_strides: tuple[int, ...] = ledger["active_strides"]
    frozen_anchors: dict[str, object] = ledger["frozen_anchors"]
    new_entries: list[dict[str, object]] = ledger["new_runs"]
    reused_entries: list[dict[str, object]] = ledger["reused_runs"]
    hist_entries: list[dict[str, object]] = ledger["historical_cpk_q1_q2_runs"]

    sample_identity = load_and_validate_sample_identity(sample_identity_path, sources=sources)
    proto_refs = sample_identity["protocol_references"]

    # 2. Verify all 3 Wave 0 Native-Q gates
    verified_gates = verify_nativeq_gates(frozen_anchors, data_root, sources)

    # 3. Verify exact cross-method sample-identity parity across all active matrix runs
    all_entries = [*new_entries, *reused_entries]
    verified_identity_by_run = verify_cross_method_sample_parity(
        all_entries,
        sample_identity,
        active_strides=active_strides,
    )

    # 4. Verify every run's delivery, training contract, cache/code anchor, and prediction CSV
    new_slots: list[dict[str, object]] = []
    reused_slots: list[dict[str, object]] = []

    for bucket, entries in ((new_slots, new_entries), (reused_slots, reused_entries)):
        for entry in entries:
            run_id = str(entry["run_id"])
            protocol = str(entry["protocol"])
            expected_tuples = proto_refs[protocol]["expected_tuples"]
            id_rec = verified_identity_by_run[run_id]
            if entry["channel"] == "nativeq_target":
                slot_row = verify_nativeq_run(
                    entry,
                    runs_root=data_root,
                    frozen_anchors=frozen_anchors,
                    verified_gates=verified_gates,
                    expected_tuples=expected_tuples,
                    identity_rec=id_rec,
                    sources=sources,
                )
            else:
                slot_row = verify_base_pack_run(
                    entry,
                    runs_root=data_root,
                    frozen_anchors=frozen_anchors,
                    expected_tuples=expected_tuples,
                    identity_rec=id_rec,
                    sources=sources,
                    historical_mode=False,
                )
            bucket.append(slot_row)

    # 5. Verify historical Q1/Q2 CPK-Net runs (if supplied) for exact window sensitivity
    historical_records: list[dict[str, object]] = []
    for hentry in hist_entries:
        protocol = str(hentry["protocol"])
        expected_tuples = proto_refs[protocol]["expected_tuples"]
        historical_records.append(
            verify_base_pack_run(
                hentry,
                runs_root=data_root,
                frozen_anchors=frozen_anchors,
                expected_tuples=expected_tuples,
                identity_rec=None,
                sources=sources,
                historical_mode=True,
            )
        )

    # Deterministic canonical sorting
    def _slot_sort_key(row: dict[str, object]) -> tuple[int, int, int, int]:
        return (
            MODEL_ORDER[str(row["model"])],
            PROTOCOL_ORDER[str(row["protocol"])],
            int(row["stride"]),
            int(row["seed"]),
        )

    new_slots.sort(key=_slot_sort_key)
    reused_slots.sort(key=_slot_sort_key)
    complete_slots = sorted([*new_slots, *reused_slots], key=_slot_sort_key)

    # 6. Compute statistical tables
    agg_rows, agg_nested = build_aggregated_metrics(complete_slots, active_strides=active_strides)
    paired_rows, overtakes, sign_changes = build_paired_differences(complete_slots, active_strides=active_strides)
    slope_rows = build_degradation_slopes(complete_slots, active_strides=active_strides)
    win_sens_rows = build_window_sensitivity_q1_q2(
        complete_slots,
        historical_records,
        sample_identity,
        active_strides=active_strides,
    )
    budget_rows = build_method_budgets(active_strides=active_strides)

    # 7. All hard verification gates passed -> write outputs atomically to safe output dir
    safe_out.mkdir(parents=True, exist_ok=True)
    write_csv(safe_out / "new_slots.csv", new_slots, SLOT_MATRIX_COLUMNS)
    write_csv(safe_out / "reused_anchors.csv", reused_slots, SLOT_MATRIX_COLUMNS)
    write_csv(safe_out / "complete_methods_matrix.csv", complete_slots, SLOT_MATRIX_COLUMNS)

    write_csv(safe_out / "aggregated_metrics.csv", agg_rows, AGGREGATED_METRICS_COLUMNS)
    (safe_out / "aggregated_metrics.md").write_text(
        render_aggregated_metrics_md(agg_rows, mode=mode), encoding="utf-8"
    )

    write_csv(safe_out / "paired_differences.csv", paired_rows, PAIRED_DIFFERENCES_COLUMNS)
    (safe_out / "paired_differences.md").write_text(
        render_paired_differences_md(paired_rows, overtakes, sign_changes, mode=mode),
        encoding="utf-8",
    )

    write_csv(safe_out / "degradation_slopes.csv", slope_rows, DEGRADATION_SLOPES_COLUMNS)
    (safe_out / "degradation_slopes.md").write_text(
        render_degradation_slopes_md(slope_rows, mode=mode), encoding="utf-8"
    )

    write_csv(safe_out / "window_sensitivity_q1_q2.csv", win_sens_rows, WINDOW_SENSITIVITY_COLUMNS)
    (safe_out / "window_sensitivity_q1_q2.md").write_text(
        render_window_sensitivity_md(win_sens_rows, mode=mode), encoding="utf-8"
    )

    write_csv(safe_out / "method_budgets.csv", budget_rows, METHOD_BUDGETS_COLUMNS)
    (safe_out / "method_budgets.md").write_text(
        render_method_budgets_md(budget_rows, mode=mode), encoding="utf-8"
    )

    slopes_by_scope: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for sr in slope_rows:
        slopes_by_scope[str(sr["scope"])][str(sr["model"])] = {
            **sr,
            "slope_r2_mean": None if sr["slope_r2_mean"] == "" else float(sr["slope_r2_mean"]),
        }

    window_sens_summary: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for wr in win_sens_rows:
        window_sens_summary[str(wr["protocol"])][str(wr["density_label"])] = wr

    summary_payload: dict[str, object] = {
        "schema_version": 1,
        "status": "PASS",
        "mode": mode,
        "active_strides": list(active_strides),
        "frozen_anchors": {
            "topic10_code_sha256": frozen_anchors["topic10_code_sha256"],
            "topic10_source_sha256": frozen_anchors["topic10_source_sha256"],
            "uv_lock_sha256": frozen_anchors["uv_lock_sha256"],
            "native_q_manifest_sha256": EXPECTED_NATIVE_Q_MANIFEST_SHA256,
            "gates": frozen_anchors["gates"],
            "live_scm_cache_keys": FROZEN_LIVE_SCM_CACHE_KEYS,
            "method_budget_disclosures": {
                m: {
                    "parameter_count": METHOD_SPECS[m]["parameter_count"],
                    "batch_size": METHOD_SPECS[m]["batch_size"],
                    "pretrain_domain": METHOD_SPECS[m]["pretrain_domain"],
                    "pretrain_samples": METHOD_SPECS[m]["pretrain_samples"],
                    "pretrain_epochs": METHOD_SPECS[m]["pretrain_epochs"],
                    **({
                        "trainable_finetune_params": METHOD_SPECS[m]["trainable_finetune_params"],
                        "all_three_task_heads_params": METHOD_SPECS[m]["all_three_task_heads_params"],
                        "pretrain_val_pairs": METHOD_SPECS[m]["pretrain_val_pairs"],
                    } if m == "MTCL_Paper" else {}),
                    **({
                        "pretrain_val_samples": METHOD_SPECS[m]["pretrain_val_samples"],
                    } if m == "LD_Paper" else {}),
                    "notes": METHOD_SPECS[m]["notes"],
                }
                for m in ALL_MODELS
            },
        },
        "counts": {
            "total_slots": len(complete_slots),
            "new_slots": len(new_slots),
            "new_nativeq_slots": sum(1 for r in new_slots if r["channel"] == "nativeq_target"),
            "new_base_pack_slots": sum(1 for r in new_slots if r["channel"] == "base_pack"),
            "reused_slots": len(reused_slots),
            "reused_topic02_slots": sum(1 for r in reused_slots if r["source_origin"] == "topic02_reused"),
            "reused_topic06_slots": sum(1 for r in reused_slots if r["source_origin"] == "topic06_reused"),
            "gates_verified": len(verified_gates),
            "historical_cpk_q1_q2_slots": len(historical_records),
            "evidence_files_hashed": len(sources),
        },
        "checks": {
            "gates_pass": True,
            "single_code_sha256_new_nativeq": True,
            "single_source_sha256_new_base_pack": True,
            "all_new_base_pack_skip_cache": True,
            "sample_identity_cross_method_parity": True,
            "cache_integrity_wave0_baseline": True,
            "prediction_csv_reconciled": True,
            "orthogonal_rmse_decomposition_pass": True,
            "zone_counts_exhaustive_pass": True,
            "new_vs_reused_disjoint": True,
            "zone_boundaries_km": {"near_upper_km": NEAR_UPPER_KM, "far_lower_km": FAR_LOWER_KM},
        },
        "overtakes": overtakes,
        "sign_changes": sign_changes,
        "macro_summary": {
            "metrics_by_scope": agg_nested,
            "degradation_slopes_by_scope": dict(slopes_by_scope),
        },
        "window_sensitivity_summary": {
            "historical_cpk_q1_q2_provided": bool(historical_records),
            "by_protocol": dict(window_sens_summary),
        },
        "cache_integrity": sample_identity["cache_integrity"],
        "outputs": list(OUTPUT_FILENAMES),
    }
    write_json(safe_out / "summary.json", summary_payload)
    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit Topic 10 complete field methods vs CPK-Net cross-density benchmark and emit deliverables."
    )
    parser.add_argument("--ledger", type=Path, required=True, help="Path to Topic 10 ledger JSON.")
    parser.add_argument(
        "--sample-identity",
        type=Path,
        required=True,
        help="Path to HDF5-verified sample_identity_manifest.json.",
    )
    parser.add_argument(
        "--mode",
        choices=("endpoints", "full4"),
        required=True,
        help="Audit completeness mode: 'endpoints' (96 slots) or 'full4' (192 slots).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Output summary directory (default: <project-root>/{DEFAULT_OUTPUT_REL}).",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT,
        help="Project root path (defaults to repository root).",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Directory holding local fetched run folders (default: <project-root>/output/data).",
    )
    parser.add_argument(
        "--historical-cpk-q1-q2-ledger",
        type=Path,
        default=None,
        help="Optional separate JSON ledger for historical Topic 06 Q1/Q2 val_gap_s=1.0 CPK-Net runs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = summarize_topic10(
        ledger_path=args.ledger,
        sample_identity_path=args.sample_identity,
        mode=args.mode,
        output_dir=args.output_dir,
        project_root=args.project_root,
        runs_root=args.runs_root,
        historical_cpk_q1_q2_ledger_path=args.historical_cpk_q1_q2_ledger,
    )
    counts = result["counts"]
    print(
        f"PASS: Topic 10 ({result['mode']}) audited {counts['total_slots']} slots "
        f"(new={counts['new_slots']}, reused={counts['reused_slots']}, "
        f"historical_q1_q2={counts['historical_cpk_q1_q2_slots']}, "
        f"overtakes={len(result['overtakes'])}, sign_changes={len(result['sign_changes'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
