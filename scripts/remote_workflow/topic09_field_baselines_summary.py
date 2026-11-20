#!/usr/bin/env python3
"""Pure-stdlib Topic 09 field-baseline cross-density auditor and statistical summarizer.

Audits Topic 09 newly executed runs:
- Task 9.1 (mandatory): SCM Q1-Q4 x {NiuFNN, ACA_Paper, LD_Paper, MTCL_Paper}
  x 4 densities (strides 1/2/4/8) x 3 seeds (2026/2027/2028) at batch_size=16
  (48 runs / 192 training slots; 4 first-build `aca` caches + 44 SKIP).
- Task 9.2 (mandatory): RBD Q5 x {NiuFNN} x 4 densities x 3 seeds at batch_size=16
  (12 runs / 12 training slots; 12/12 SKIP hitting frozen Q5 RBD cache key).
- Task 9.3 (optional): SCM Q1-Q4 x 4 neural baselines x sparse strides {2, 4, 8}
  x 3 seeds at batch_size=64 (36 runs / 144 slots; 36/36 SKIP reusing Task 9.1).

Strictly uses Python standard library + pure-stdlib helpers in `scripts.remote_workflow`
and `scripts.network_training.catalog` (zero torch/numpy/scipy/h5py/matplotlib).
Directly reuses `_zone_decomposition`, `compute_zone_metrics`, and `PredictionRow`
from `scripts.remote_workflow.topic07_full_matrix_summary`.
Refuses to write inside protected summary directories (`topic02`, `topic06`, `topic07`,
`topic08`), never modifies upstream read-only `ledger.json` during normal summarization,
and strictly isolates Topic 09 slots (`slot_metrics.csv`) from read-only reference rows
(`reference_rows.csv`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import tomllib

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.network_training.catalog import SCM_ONLY_MODELS, resolve_selection
from scripts.remote_workflow.metrics_contract import (
    PREDICTION_FIELDS,
    compute_prediction_metrics,
    parse_prediction_bytes,
)
from scripts.remote_workflow.topic06_bridge_sota_summary import (
    ALL_SCOPES,
    QUADRANTS,
    SCM_QUADRANTS,
    STRIDE_RATIO_LABELS,
    VALID_STRIDES,
    _compute_degradation_slope,
    _difference_stats,
    describe_km,
    describe_ratio,
    format_stat_m,
    read_evidence_bytes,
    read_evidence_json,
    write_csv,
    write_json,
)
from scripts.remote_workflow.topic07_full_matrix_summary import (
    FAR_LOWER_KM,
    NEAR_UPPER_KM,
    PredictionRow,
    _zone_decomposition,
    compute_zone_metrics,
)

DEFAULT_OUTPUT_DIR = PROJECT / "output/data/topic09-field-baselines-summary"
DEFAULT_TOPIC02_SLOTS = PROJECT / "output/data/topic02-review-20261109/final-59/slots.csv"
DEFAULT_TOPIC08_LEDGER = PROJECT / "output/data/topic08-supplemental-summary/ledger.json"
DEFAULT_TOPIC09_PRESETS_ROOT = (
    PROJECT / "scripts/remote_workflow/presets/academic_baselines/topic09_field_baselines"
)

PROTECTED_OUTPUT_DIRS: tuple[Path, ...] = (
    (PROJECT / "output/data/topic02-review-20261109").resolve(),
    (PROJECT / "output/data/topic06-bridge-sota-summary").resolve(),
    (PROJECT / "output/data/topic07-full-matrix-summary").resolve(),
    (PROJECT / "output/data/topic08-supplemental-summary").resolve(),
)

# Frozen Topic 07/08 live non-aca SCM dataset cache keys (MUST stay strictly disjoint
# from Task 9.1 new SCM `aca` cache keys).
FROZEN_TOPIC07_08_SCM_CACHE_KEYS: dict[str, str] = {
    "Q1": "f698683363a60709e8b35f632cc4cafa912df9ddb7376acd3b622fb1492c5879",
    "Q2": "22e7e86fb5f7ae88ac24d9bf61b25c3c3f5c423eeca5951be768bca1959a2ee2",
    "Q3": "7d0756ce09ef89f5eec4ba3f57f400949cced41a975f9317bb4435aa8e61a11b",
    "Q4": "2ba63a9ae9b01a191beef0826dc725e77189ab4e33a6f02f02b6e934e8c85877",
}

# Frozen Topic 09 expected method cache keys (Q1-Q4 SCM with `aca`; Q5 RBD reusing live cache).
FROZEN_TOPIC09_CACHE_KEYS: dict[str, tuple[str, str]] = {
    "Q1": ("SCM", "1b5ce94c8440694b5a46fff55ee00f14eef504541657defbe7290c2c95326274"),
    "Q2": ("SCM", "45953aa538564c6ffc420e9f8987d1547eb102c7af147e6b92f4759c81a08387"),
    "Q3": ("SCM", "db53089a6756cb599325648aeeee845bd8fdc6f78a754bde7456d0b02d3b85fd"),
    "Q4": ("SCM", "5bce8eb4a954beeafd9454c189c9bc8b954f711830e8ab9d9d634a3a54e53439"),
    "Q5": ("RBD", "58e8e1c3be535307fd7b3f2d9edf90a81d91f61362c5ce139839536ca0dcafbb"),
}

assert set(
    key for _, (method, key) in FROZEN_TOPIC09_CACHE_KEYS.items() if method == "SCM"
).isdisjoint(FROZEN_TOPIC07_08_SCM_CACHE_KEYS.values()), (
    "Topic 09 SCM cache keys must be strictly disjoint from Topic 07/08 non-aca SCM keys"
)

QUADRANT_METHOD: dict[str, str] = {q: m for q, (m, _) in FROZEN_TOPIC09_CACHE_KEYS.items()}

FROZEN_TEST_INDICES_SHA256: dict[str, str] = {
    "Q1": "1f263cf0807ba1f810ac1e6cf93c8e359f1cf7b250f9e8fc0a59e5b83fb81031",
    "Q2": "c56803fa1fb597effb092cba8d9e94196d5e0f6ddcbc6fb72aabb41bb2c2e854",
    "Q3": "3c0755debcc26b0289c5e0d63598407e09e23933f0a3d6023c1c6651c70d232e",
    "Q4": "7898aeee4ea31f418bb19d027bfa45f5976c6f24b98dcdda48090391a2c1a0cf",
    "Q5": "1f263cf0807ba1f810ac1e6cf93c8e359f1cf7b250f9e8fc0a59e5b83fb81031",
}

EXPECTED_PARAMETER_COUNTS: dict[tuple[str, str], int] = {
    ("Q1", "NiuFNN"): 10474560,
    ("Q2", "NiuFNN"): 10474560,
    ("Q3", "NiuFNN"): 30344256,
    ("Q4", "NiuFNN"): 30344256,
    ("Q5", "NiuFNN"): 1012800,
    ("Q1", "ACA_Paper"): 1628809,
    ("Q2", "ACA_Paper"): 1628809,
    ("Q3", "ACA_Paper"): 1628809,
    ("Q4", "ACA_Paper"): 1628809,
    ("Q1", "LD_Paper"): 30025893,
    ("Q2", "LD_Paper"): 30025893,
    ("Q3", "LD_Paper"): 30052773,
    ("Q4", "LD_Paper"): 30052773,
    ("Q1", "MTCL_Paper"): 12351491,
    ("Q2", "MTCL_Paper"): 12351491,
    ("Q3", "MTCL_Paper"): 12614915,
    ("Q4", "MTCL_Paper"): 12614915,
}

EXPECTED_TRAIN_WINDOWS: dict[str, dict[int, int]] = {
    "Q1": {1: 640, 2: 321, 4: 161, 8: 81},
    "Q2": {1: 560, 2: 281, 4: 141, 8: 71},
    "Q3": {1: 560, 2: 281, 4: 141, 8: 71},
    "Q4": {1: 480, 2: 241, 4: 121, 8: 61},
    "Q5": {1: 640, 2: 321, 4: 161, 8: 81},
}

EXPECTED_VAL_WINDOWS: dict[str, int] = {
    "Q1": 160,
    "Q2": 140,
    "Q3": 160,
    "Q4": 140,
    "Q5": 160,
}

EXPECTED_TEST_SAMPLES: dict[str, int] = {
    "Q1": 700,
    "Q2": 800,
    "Q3": 700,
    "Q4": 800,
    "Q5": 700,
}

EXPECTED_VAL_GAP_S: dict[str, float] = {
    "Q1": 1.0,
    "Q2": 1.0,
    "Q3": 9.0,
    "Q4": 9.0,
    "Q5": 1.0,
}

CANONICAL_MODELS: dict[tuple[str, str], str] = {
    ("SCM", "NiuFNN"): "scm_niu_fnn_range",
    ("RBD", "NiuFNN"): "niu_fnn_range",
    ("SCM", "ACA_Paper"): "scm_aca_paper_range",
    ("SCM", "LD_Paper"): "scm_ld_paper_range",
    ("SCM", "MTCL_Paper"): "scm_mtcl_paper_range",
}

TOPIC09_SCM_NETWORKS: tuple[str, ...] = ("NiuFNN", "ACA_Paper", "LD_Paper", "MTCL_Paper")
TOPIC09_RBD_NETWORKS: tuple[str, ...] = ("NiuFNN",)
TOPIC09_SEEDS: tuple[int, ...] = (2026, 2027, 2028)
TOPIC09_VALID_TASKS: tuple[str, ...] = ("task91", "task92", "task93")
CANONICAL_EPOCHS = 100
CANONICAL_DROPOUT = 0.5
METRIC_ABS_TOL_KM = 1e-6

EXPECTED_TASK_RUN_COUNTS: dict[str, int] = {
    "task91": 48,
    "task92": 12,
    "task93": 36,
}
EXPECTED_TASK_SLOT_COUNTS: dict[str, int] = {
    "task91": 192,
    "task92": 12,
    "task93": 144,
}

FORBIDDEN_SLOT_VARIANTS: frozenset[str] = frozenset(
    {
        "GRNN",
        "GRNN_periodic_blocked",
        "GRNN_legacy",
        "Bartlett_MFP",
        "LFDMFP",
        "complex_BridgeProtoNet",
    }
)

VERIFIED_BARTLETT_RUNS: tuple[tuple[str, str, str], ...] = (
    ("Q1", "SCM", "20261107T104940Z-base-before-SCM-Bartlett_MFP-5451d329"),
    ("Q2", "SCM", "20261107T105110Z-base-after-SCM-Bartlett_MFP-68c716de"),
    ("Q3", "SCM", "20261107T105244Z-base-before-SCM-Bartlett_MFP-ca50dcd2"),
    ("Q4", "SCM", "20261107T105444Z-base-after-SCM-Bartlett_MFP-90f93cb7"),
    ("Q5", "RBD", "20261107T105619Z-base-before-RBD-Bartlett_MFP-11ad9fcf"),
)

SLOT_METRICS_COLUMNS: list[str] = [
    "run_id",
    "task",
    "quadrant",
    "method",
    "network",
    "model",
    "variant",
    "batch_size",
    "stride",
    "nominal_ratio",
    "seed",
    "epochs",
    "parameter_count",
    "train_or_ref_windows",
    "val_windows",
    "test_samples",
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
    "near_bias_m",
    "mid_bias_m",
    "far_bias_m",
    "near_rmse_m",
    "mid_rmse_m",
    "far_rmse_m",
    "near_debiased_rmse_m",
    "mid_debiased_rmse_m",
    "far_debiased_rmse_m",
    "test_indices_sha256",
    "data_generation",
    "dataset_cache_reused",
    "method_cache_key",
    "source_sha256",
    "config_sha256",
]

REFERENCE_ROW_COLUMNS: list[str] = [
    "reference_source",
    "run_id",
    "quadrant",
    "method",
    "network",
    "model",
    "variant",
    "batch_size",
    "stride",
    "nominal_ratio",
    "seed",
    "epochs",
    "test_samples",
    "mae_m",
    "rmse_m",
    "debiased_rmse_m",
    "bias_m",
    "abs_bias_m",
    "bias_energy_share",
    "near_mae_m",
    "mid_mae_m",
    "far_mae_m",
    "near_bias_m",
    "mid_bias_m",
    "far_bias_m",
    "test_indices_sha256",
    "source_sha256",
]

MAIN_MATRIX_COLUMNS: list[str] = [
    "scope",
    "variant",
    "batch_size",
    "display_label",
    "mae_100pct_m",
    "mae_50pct_m",
    "mae_25pct_m",
    "mae_12p5pct_m",
    "drop_12p5_vs_100_m",
    "slope_per_halving_m",
]

BS16_VS_BS64_COLUMNS: list[str] = [
    "scope",
    "variant",
    "display_label",
    "bs16_n",
    "bs16_mae_100pct_m",
    "bs16_mae_100pct_sd_m",
    "bs64_n",
    "bs64_mae_100pct_m",
    "bs64_mae_100pct_sd_m",
    "delta_bs16_minus_bs64_m",
    "delta_bs16_minus_bs64_sd_m",
    "rel_diff_pct",
]

CACHE_AUDIT_COLUMNS: list[str] = [
    "run_id",
    "task",
    "quadrant",
    "method",
    "networks",
    "network_count",
    "batch_size",
    "stride",
    "seed",
    "data_generation",
    "dataset_cache_reused",
    "producer_run_id",
    "method_cache_key",
    "expected_cache_key",
    "cache_key_match",
    "disjoint_from_topic07_08_scm",
    "source_sha256",
    "config_sha256",
]

MAIN_MATRIX_CURVE_SPECS: tuple[tuple[str, int | None, str], ...] = (
    ("complex_BridgeProtoNet", 16, "ComplexBridgeProtoNet (Full, bs=16)"),
    ("MTCL_Paper", 16, "MTCL_Paper (single-domain adapted, bs=16)"),
    ("NiuFNN", 16, "NiuFNN (adapted, bs=16)"),
    ("LD_Paper", 16, "LD_Paper (from-scratch adapted, bs=16)"),
    ("ACA_Paper", 16, "ACA_Paper (4-elem adapted, bs=16)"),
    ("MTCL_Paper", 64, "MTCL_Paper (single-domain adapted, bs=64)"),
    ("NiuFNN", 64, "NiuFNN (adapted, bs=64)"),
    ("LD_Paper", 64, "LD_Paper (from-scratch adapted, bs=64)"),
    ("ACA_Paper", 64, "ACA_Paper (4-elem adapted, bs=64)"),
    ("GRNN_periodic_blocked", None, "GRNN (periodic_blocked)"),
    ("Bartlett_MFP", None, "Bartlett_MFP (density-independent)"),
    ("LFDMFP", None, "LFDMFP v2 (density-independent)"),
)

SANITY_VARIANT_LABELS: dict[str, str] = {
    "NiuFNN": "NiuFNN (adapted)",
    "ACA_Paper": "ACA_Paper (4-elem adapted)",
    "LD_Paper": "LD_Paper (from-scratch adapted)",
    "MTCL_Paper": "MTCL_Paper (single-domain adapted)",
}

OUTPUT_FILENAMES: tuple[str, ...] = (
    "slot_metrics.csv",
    "reference_rows.csv",
    "main_matrix_completed.csv",
    "main_matrix_completed.md",
    "bs16_vs_bs64_sanity.csv",
    "bs16_vs_bs64_sanity.md",
    "cache_audit.csv",
    "cache_audit.md",
    "summary.json",
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+\-]*$")

_KM_METRIC_FIELDS: tuple[tuple[str, str], ...] = (
    ("mae", "mae_km"),
    ("rmse", "rmse_km"),
    ("debiased_rmse", "debiased_rmse_km"),
    ("bias", "bias_km"),
    ("abs_bias", "abs_bias_km"),
    ("near_mae", "near_mae_km"),
    ("mid_mae", "mid_mae_km"),
    ("far_mae", "far_mae_km"),
    ("near_bias", "near_bias_km"),
    ("mid_bias", "mid_bias_km"),
    ("far_bias", "far_bias_km"),
    ("near_rmse", "near_rmse_km"),
    ("mid_rmse", "mid_rmse_km"),
    ("far_rmse", "far_rmse_km"),
    ("near_debiased_rmse", "near_debiased_rmse_km"),
    ("mid_debiased_rmse", "mid_debiased_rmse_km"),
    ("far_debiased_rmse", "far_debiased_rmse_km"),
)
_RATIO_METRIC_FIELDS: tuple[str, ...] = ("bias_energy_share",)


def assert_safe_output_dir(output_dir: Path) -> Path:
    """Reject writing into or inside any protected historical summary directory."""
    resolved = output_dir.resolve()
    for protected in PROTECTED_OUTPUT_DIRS:
        if resolved == protected or resolved.is_relative_to(protected):
            raise ValueError(
                f"Refusing to write inside protected summary directory {protected}: {resolved}"
            )
    return resolved


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _require_finite_float(value: object, label: str, *, nonnegative: bool = False) -> float:
    if not _is_finite_number(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if nonnegative and out < 0.0:
        raise ValueError(f"{label} must be nonnegative, got {out!r}")
    return out


def _optional_float(raw: object) -> float | None:
    if raw is None or raw == "":
        return None
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Nonfinite numeric value: {raw!r}")
    return val


def _optional_int(raw: object) -> int | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise ValueError(f"Boolean is not a valid int: {raw!r}")
    return int(raw)


def compute_test_indices_sha256(indices: list[int]) -> str:
    """Canonical SHA256 over compact JSON list of integer `source_segment_idx` values."""
    payload = json.dumps([int(i) for i in indices], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _parse_prediction_csv_bytes(raw: bytes, *, source: Path) -> list[PredictionRow]:
    """Validate prediction CSV header & parse rows into `PredictionRow` instances."""
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Prediction CSV is not valid UTF-8: {source}") from exc

    reader = csv.DictReader(io.StringIO(decoded, newline=""))
    fieldnames = tuple(reader.fieldnames or ())
    required_cols = {"source_segment_idx", "window_center_s", "true_range_km", "pred_range_km"}
    missing_cols = sorted(required_cols - set(fieldnames))
    if missing_cols:
        raise ValueError(
            f"Prediction CSV missing required columns {missing_cols} in {source}; got {list(fieldnames)}"
        )

    if fieldnames == PREDICTION_FIELDS:
        return parse_prediction_bytes(raw, source=source)

    rows: list[PredictionRow] = []
    for idx, row in enumerate(reader):
        if None in row or any(row[col] is None for col in required_cols):
            raise ValueError(f"Malformed prediction CSV row #{idx} in {source}")
        try:
            sample = int(row["sample"]) if "sample" in row and row["sample"] not in {None, ""} else idx
            seg_idx = int(row["source_segment_idx"])
            moment = float(row["window_center_s"])
            true_km = float(row["true_range_km"])
            pred_km = float(row["pred_range_km"])
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid prediction value at row #{idx} in {source}") from exc
        if not all(math.isfinite(x) for x in (moment, true_km, pred_km)):
            raise ValueError(f"Nonfinite prediction value at row #{idx} in {source}")
        if seg_idx < 1:
            raise ValueError(f"Invalid source_segment_idx={seg_idx} at row #{idx} in {source}")
        if rows and (seg_idx <= rows[-1].source_index or moment <= rows[-1].time_s):
            raise ValueError(f"source_segment_idx/window_center_s must strictly increase in {source}")
        rows.append(
            PredictionRow(
                sample=sample,
                source_index=seg_idx,
                time_s=moment,
                predicted_km=pred_km,
                true_km=true_km,
            )
        )
    if not rows:
        raise ValueError(f"Empty prediction CSV: {source}")
    return rows


# ---------------------------------------------------------------------------
# Expected matrix & ledger validation
# ---------------------------------------------------------------------------


def expected_topic09_slot_keys(
    *,
    include_task93: bool = False,
) -> set[tuple[str, str, int, int, int]]:
    """Return all expected 5-tuples `(quadrant, variant, batch_size, stride, seed)`."""
    keys: set[tuple[str, str, int, int, int]] = set()
    # Task 9.1: Q1-Q4 SCM x 4 networks x 4 strides x 3 seeds @ bs=16 (192 slots)
    for quadrant in SCM_QUADRANTS:
        for variant in TOPIC09_SCM_NETWORKS:
            for stride in VALID_STRIDES:
                for seed in TOPIC09_SEEDS:
                    keys.add((quadrant, variant, 16, stride, seed))
    # Task 9.2: Q5 RBD x NiuFNN x 4 strides x 3 seeds @ bs=16 (12 slots)
    for stride in VALID_STRIDES:
        for seed in TOPIC09_SEEDS:
            keys.add(("Q5", "NiuFNN", 16, stride, seed))
    if include_task93:
        # Task 9.3: Q1-Q4 SCM x 4 networks x sparse strides {2, 4, 8} x 3 seeds @ bs=64 (144 slots)
        for quadrant in SCM_QUADRANTS:
            for variant in TOPIC09_SCM_NETWORKS:
                for stride in (2, 4, 8):
                    for seed in TOPIC09_SEEDS:
                        keys.add((quadrant, variant, 64, stride, seed))
    return keys


def _validate_run_id(run_id: object, label: str) -> str:
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(f"{label} requires a non-empty string run_id")
    if not RUN_ID_RE.fullmatch(run_id) or run_id in {".", ".."}:
        raise ValueError(f"{label} run_id must be a literal directory name, got {run_id!r}")
    return run_id


def _validate_network_for_method(task: str, quadrant: str, method: str, network: str, label: str) -> str:
    if network in FORBIDDEN_SLOT_VARIANTS:
        raise ValueError(
            f"{label} forbids reference/non-Topic-09 variant {network!r} in Topic 09 ledger"
        )
    if method == "RBD" and network in SCM_ONLY_MODELS:
        raise ValueError(
            f"{label} rejects SCM-only model {network!r} on RBD/{quadrant} "
            f"(only {TOPIC09_RBD_NETWORKS} is valid on Q5 RBD)"
        )
    if (method, network) not in CANONICAL_MODELS:
        raise ValueError(
            f"{label} unsupported (method={method!r}, network={network!r}) for Topic 09 {task}"
        )
    resolved = resolve_selection(method, network)
    canonical_model = CANONICAL_MODELS[(method, network)]
    if resolved["model"] != canonical_model:
        raise ValueError(
            f"{label} catalog model mismatch for ({method}, {network}): "
            f"{resolved['model']!r} != {canonical_model!r}"
        )
    return canonical_model


def _validate_task_cell(
    task: str,
    quadrant: str,
    method: str,
    batch_size: int,
    stride: int,
    seed: int,
    label: str,
) -> None:
    if task not in TOPIC09_VALID_TASKS:
        raise ValueError(f"{label} invalid task {task!r}; expected one of {TOPIC09_VALID_TASKS}")
    if quadrant not in FROZEN_TOPIC09_CACHE_KEYS:
        raise ValueError(f"{label} invalid quadrant {quadrant!r}")
    expected_method = QUADRANT_METHOD[quadrant]
    if method != expected_method:
        raise ValueError(f"{label} quadrant {quadrant} requires method {expected_method!r}, got {method!r}")
    if type(stride) is not int or stride not in VALID_STRIDES:
        raise ValueError(f"{label} invalid stride {stride!r}; expected one of {VALID_STRIDES}")
    if type(seed) is not int or seed not in TOPIC09_SEEDS:
        raise ValueError(f"{label} invalid seed {seed!r}; expected one of {TOPIC09_SEEDS}")
    if type(batch_size) is not int or batch_size not in (16, 64):
        raise ValueError(f"{label} invalid batch_size {batch_size!r}; expected 16 or 64")

    if task == "task91":
        if quadrant not in SCM_QUADRANTS or method != "SCM" or batch_size != 16:
            raise ValueError(
                f"{label} task91 requires Q1-Q4 SCM batch_size=16, got ({quadrant}, {method}, bs={batch_size})"
            )
    elif task == "task92":
        if quadrant != "Q5" or method != "RBD" or batch_size != 16:
            raise ValueError(
                f"{label} task92 requires Q5 RBD batch_size=16, got ({quadrant}, {method}, bs={batch_size})"
            )
    elif task == "task93":
        if quadrant not in SCM_QUADRANTS or method != "SCM" or batch_size != 64 or stride not in (2, 4, 8):
            raise ValueError(
                f"{label} task93 requires Q1-Q4 SCM batch_size=64 stride in (2,4,8), "
                f"got ({quadrant}, {method}, bs={batch_size}, stride={stride})"
            )


def normalize_topic09_ledger(
    ledger_raw: object,
    *,
    allow_partial: bool = False,
) -> tuple[list[dict[str, object]], str | None]:
    """Validate a Topic 09 ledger (supporting `'runs'` or `'slots'`) into canonical run records.

    Returns `(normalized_runs, ledger_declared_source_sha256)`.
    """
    if not isinstance(ledger_raw, dict):
        raise ValueError("Topic 09 ledger must be a JSON object")
    if "pack" in ledger_raw and ledger_raw["pack"] != "base_pack":
        raise ValueError(f"Topic 09 ledger pack must be 'base_pack', got {ledger_raw['pack']!r}")

    declared_sha = ledger_raw.get("topic09_source_sha256")
    if declared_sha is not None:
        if not isinstance(declared_sha, str) or not HEX64_RE.fullmatch(declared_sha):
            raise ValueError(f"Topic 09 ledger topic09_source_sha256 invalid: {declared_sha!r}")

    has_runs = isinstance(ledger_raw.get("runs"), list)
    has_slots = isinstance(ledger_raw.get("slots"), list)
    if has_runs == has_slots:
        raise ValueError("Topic 09 ledger must contain exactly one of 'runs' or 'slots' list")

    normalized_runs: list[dict[str, object]] = []
    seen_run_ids: set[str] = set()
    seen_slot_keys: set[tuple[str, str, int, int, int]] = set()

    if has_runs:
        for idx, item in enumerate(ledger_raw["runs"]):
            label = f"Topic 09 ledger run #{idx}"
            if not isinstance(item, dict):
                raise ValueError(f"{label} must be a JSON object")
            task = str(item.get("task") or item.get("wave") or "")
            quadrant = str(item.get("quadrant") or "")
            method = str(item.get("method") or "")
            batch_size = item.get("batch_size")
            stride = item.get("stride", 1)
            seed = item.get("seed")
            run_id = _validate_run_id(item.get("run_id"), label)
            _validate_task_cell(task, quadrant, method, batch_size, stride, seed, label)

            raw_networks = item.get("networks")
            if not isinstance(raw_networks, list) or not raw_networks:
                raise ValueError(f"{label} requires a non-empty 'networks' list")
            networks: list[str] = []
            seen_in_run: set[str] = set()
            for net_obj in raw_networks:
                if not isinstance(net_obj, str) or not net_obj.strip():
                    raise ValueError(f"{label} contains invalid network entry {net_obj!r}")
                _validate_network_for_method(task, quadrant, method, net_obj, label)
                if net_obj in seen_in_run:
                    raise ValueError(f"{label} duplicate network {net_obj!r} inside run {run_id}")
                seen_in_run.add(net_obj)
                networks.append(net_obj)
                slot_key = (quadrant, net_obj, int(batch_size), int(stride), int(seed))
                if slot_key in seen_slot_keys:
                    raise ValueError(f"Duplicate Topic 09 slot 5-tuple {slot_key} (run_id={run_id})")
                seen_slot_keys.add(slot_key)

            if run_id in seen_run_ids:
                raise ValueError(f"Duplicate Topic 09 run_id in ledger: {run_id}")
            seen_run_ids.add(run_id)
            normalized_runs.append(
                {
                    "task": task,
                    "quadrant": quadrant,
                    "method": method,
                    "networks": networks,
                    "batch_size": int(batch_size),
                    "stride": int(stride),
                    "seed": int(seed),
                    "run_id": run_id,
                    "preset": item.get("preset") or item.get("rel_toml"),
                }
            )
    else:
        grouped_runs: dict[str, dict[str, object]] = {}
        run_order: list[str] = []
        for idx, item in enumerate(ledger_raw["slots"]):
            label = f"Topic 09 ledger slot #{idx}"
            if not isinstance(item, dict):
                raise ValueError(f"{label} must be a JSON object")
            task = str(item.get("task") or item.get("wave") or "")
            quadrant = str(item.get("quadrant") or "")
            method = str(item.get("method") or "")
            batch_size = item.get("batch_size")
            stride = item.get("stride", 1)
            seed = item.get("seed")
            run_id = _validate_run_id(item.get("run_id"), label)
            _validate_task_cell(task, quadrant, method, batch_size, stride, seed, label)

            net = str(item.get("network") or item.get("variant") or "")
            variant = str(item.get("variant") or net)
            if net != variant:
                raise ValueError(f"{label} network={net!r} disagrees with variant={variant!r}")
            _validate_network_for_method(task, quadrant, method, net, label)
            if item.get("model") is not None and str(item["model"]) != CANONICAL_MODELS[(method, net)]:
                raise ValueError(
                    f"{label} model={item['model']!r} != canonical {CANONICAL_MODELS[(method, net)]!r}"
                )

            slot_key = (quadrant, net, int(batch_size), int(stride), int(seed))
            if slot_key in seen_slot_keys:
                raise ValueError(f"Duplicate Topic 09 slot 5-tuple {slot_key} (run_id={run_id})")
            seen_slot_keys.add(slot_key)

            meta = (task, quadrant, method, int(batch_size), int(stride), int(seed))
            if run_id not in grouped_runs:
                grouped_runs[run_id] = {
                    "task": task,
                    "quadrant": quadrant,
                    "method": method,
                    "networks": [net],
                    "batch_size": int(batch_size),
                    "stride": int(stride),
                    "seed": int(seed),
                    "run_id": run_id,
                    "preset": item.get("preset") or item.get("rel_toml"),
                    "_meta": meta,
                }
                run_order.append(run_id)
            else:
                rec = grouped_runs[run_id]
                if rec["_meta"] != meta:
                    raise ValueError(
                        f"{label} run_id={run_id} has conflicting run metadata {meta} vs {rec['_meta']}"
                    )
                nets = rec["networks"]
                assert isinstance(nets, list)
                if net in nets:
                    raise ValueError(f"{label} duplicate network {net!r} inside run {run_id}")
                nets.append(net)

        for rid in run_order:
            rec = dict(grouped_runs[rid])
            rec.pop("_meta", None)
            normalized_runs.append(rec)

    if not normalized_runs:
        raise ValueError("Topic 09 ledger contains zero runs/slots")

    has_task93 = any(r["task"] == "task93" for r in normalized_runs)
    expected_keys = expected_topic09_slot_keys(include_task93=has_task93)
    unexpected = seen_slot_keys - expected_keys
    if unexpected:
        raise ValueError(f"Topic 09 ledger contains out-of-spec slot keys: {sorted(unexpected)[:5]}")

    if not allow_partial:
        if seen_slot_keys != expected_keys:
            missing = sorted(expected_keys - seen_slot_keys)
            raise ValueError(
                f"Incomplete Topic 09 ledger: got {len(seen_slot_keys)}/{len(expected_keys)} slots; "
                f"first missing: {missing[:5]}"
            )
        task_run_counts: dict[str, int] = defaultdict(int)
        for r in normalized_runs:
            task_run_counts[str(r["task"])] += 1
        if task_run_counts["task91"] != EXPECTED_TASK_RUN_COUNTS["task91"]:
            raise ValueError(
                f"Task 9.1 requires exactly {EXPECTED_TASK_RUN_COUNTS['task91']} runs, "
                f"got {task_run_counts['task91']}"
            )
        if task_run_counts["task92"] != EXPECTED_TASK_RUN_COUNTS["task92"]:
            raise ValueError(
                f"Task 9.2 requires exactly {EXPECTED_TASK_RUN_COUNTS['task92']} runs, "
                f"got {task_run_counts['task92']}"
            )
        if has_task93 and task_run_counts["task93"] != EXPECTED_TASK_RUN_COUNTS["task93"]:
            raise ValueError(
                f"Task 9.3 requires exactly {EXPECTED_TASK_RUN_COUNTS['task93']} runs when present, "
                f"got {task_run_counts['task93']}"
            )

    return normalized_runs, declared_sha


# ---------------------------------------------------------------------------
# Per-run and per-slot strict evidence verification
# ---------------------------------------------------------------------------


def _infer_task_from_rel_toml(rel_toml: str) -> str:
    lower = rel_toml.lower()
    if "task91" in lower:
        return "task91"
    if "task92" in lower:
        return "task92"
    if "task93" in lower:
        return "task93"
    raise ValueError(f"Cannot infer Topic 09 task from preset path: {rel_toml!r}")


def _infer_quadrant_from_rel_toml(rel_toml: str) -> str:
    match = re.search(r"(?:^|/)(q[1-5])_", rel_toml.lower())
    if not match:
        raise ValueError(f"Cannot infer quadrant Q1-Q5 from preset path: {rel_toml!r}")
    return match.group(1).upper()


def build_ledger_from_dispatch_state(
    dispatch_state_path: Path,
    output_ledger_path: Path,
    *,
    presets_root: Path | None = None,
) -> Path:
    """Convert dispatch runner state JSON into canonical Topic 09 `ledger.json`.

    Only invoked when explicitly requested (e.g. via `--build-ledger-from-dispatch`).
    Refuses to write inside protected summary directories.
    """
    assert_safe_output_dir(output_ledger_path.parent)
    state = json.loads(dispatch_state_path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError(f"Dispatch state must be a JSON object: {dispatch_state_path}")

    root = (presets_root if presets_root is not None else DEFAULT_TOPIC09_PRESETS_ROOT).resolve()
    raw_entries: list[tuple[str, dict[str, object]]] = []
    container = state.get("runs") if "runs" in state else state.get("slots")
    if isinstance(container, dict):
        for key, rec in sorted(container.items()):
            if not isinstance(rec, dict):
                raise ValueError(f"Dispatch entry {key!r} must be a JSON object")
            raw_entries.append((str(key), rec))
    elif isinstance(container, list):
        for idx, rec in enumerate(container):
            if not isinstance(rec, dict):
                raise ValueError(f"Dispatch entry #{idx} must be a JSON object")
            raw_entries.append((str(rec.get("preset") or rec.get("rel_toml") or idx), rec))
    else:
        raise ValueError(
            f"Dispatch state must contain a 'runs' or 'slots' dict/list: {dispatch_state_path}"
        )

    runs_out: list[dict[str, object]] = []
    for key, rec in raw_entries:
        rel_toml = str(rec.get("rel_toml") or rec.get("preset") or key.split("::")[0])
        toml_path = Path(rel_toml)
        if not toml_path.is_absolute():
            toml_path = root / rel_toml

        cfg: dict[str, object] | None = None
        if toml_path.is_file():
            cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))

        if cfg is not None:
            exp = cfg["experiment"]
            tr = cfg["training"]
            val = cfg["validation"]
            assert isinstance(exp, dict) and isinstance(tr, dict) and isinstance(val, dict)
            method = str(rec.get("method") or exp["methods"][0])
            networks = [str(n) for n in exp["networks"]]
            batch_size = int(tr["batch_size"])
            stride = int(tr.get("train_subsample_stride", 1))
            seed = int(val["seed"])
        else:
            method = str(rec["method"])
            raw_nets = rec.get("networks")
            if isinstance(raw_nets, list) and raw_nets:
                networks = [str(n) for n in raw_nets]
            elif rec.get("network"):
                networks = [str(rec["network"])]
            else:
                raise ValueError(f"Dispatch entry {key!r} missing TOML file and networks list")
            batch_size = int(rec["batch_size"])
            stride = int(rec.get("stride", 1))
            seed = int(rec["seed"])

        task = str(rec.get("task") or rec.get("wave") or _infer_task_from_rel_toml(rel_toml))
        quadrant = str(rec.get("quadrant") or _infer_quadrant_from_rel_toml(rel_toml))
        run_id = _validate_run_id(rec.get("run_id"), f"Dispatch entry {key!r}")

        runs_out.append(
            {
                "task": task,
                "quadrant": quadrant,
                "method": method,
                "networks": networks,
                "batch_size": batch_size,
                "stride": stride,
                "seed": seed,
                "run_id": run_id,
                "preset": rel_toml,
            }
        )

    runs_out.sort(
        key=lambda r: (
            str(r["task"]),
            str(r["quadrant"]),
            int(r["batch_size"]),
            int(r["stride"]),
            int(r["seed"]),
            str(r["run_id"]),
        )
    )
    payload: dict[str, object] = {
        "schema_version": 1,
        "pack": "base_pack",
        "topic09_source_sha256": state.get("topic09_source_sha256") or state.get("expected_source_sha256"),
        "runs": runs_out,
    }
    output_ledger_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_ledger_path, payload)
    return output_ledger_path


def _extract_report_metrics_map(
    report: dict[str, object],
    run_dir: Path,
    sources: dict[str, dict],
) -> dict[tuple[str, str], dict[str, object]]:
    raw_metrics = report.get("metrics")
    if not isinstance(raw_metrics, list) or not raw_metrics:
        metrics_path = run_dir / "reports/metrics.json"
        if metrics_path.is_file():
            metrics_doc = read_evidence_json(metrics_path, sources, run_dir)
            if isinstance(metrics_doc, dict) and isinstance(metrics_doc.get("metrics"), list):
                raw_metrics = metrics_doc["metrics"]
    if not isinstance(raw_metrics, list) or not raw_metrics:
        raise ValueError(f"Run {run_dir.name} missing metrics list in report.json / reports/metrics.json")

    by_key: dict[tuple[str, str], dict[str, object]] = {}
    for entry in raw_metrics:
        if not isinstance(entry, dict):
            continue
        m = entry.get("method")
        model = entry.get("model")
        if isinstance(m, str) and isinstance(model, str):
            by_key[(m, model)] = entry
    return by_key


def verify_topic09_run(
    run_spec: dict[str, object],
    data_root: Path,
    sources: dict[str, dict],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Verify one Topic 09 run directory and all of its neural baseline slots."""
    task = str(run_spec["task"])
    quadrant = str(run_spec["quadrant"])
    method = str(run_spec["method"])
    networks = [str(n) for n in run_spec["networks"]]
    batch_size = int(run_spec["batch_size"])
    stride = int(run_spec["stride"])
    seed = int(run_spec["seed"])
    run_id = str(run_spec["run_id"])

    run_dir = (data_root / run_id).resolve()
    if not run_dir.is_dir():
        raise ValueError(f"Topic 09 run directory does not exist: {run_dir}")

    # 1. delivery-verification.json
    delivery_path = run_dir / "delivery-verification.json"
    delivery = read_evidence_json(delivery_path, sources, run_dir)
    if not isinstance(delivery, dict) or delivery.get("status") != "PASS" or delivery.get("run_id") != run_id:
        raise ValueError(f"Topic 09 run {run_id} delivery-verification.json must be PASS with matching run_id")

    # 2. report.json
    report_path = run_dir / "report.json"
    report = read_evidence_json(report_path, sources, run_dir)
    if not isinstance(report, dict):
        raise ValueError(f"Topic 09 run {run_id} report.json must be a JSON object")
    if report.get("status") != "PASS":
        raise ValueError(f"Topic 09 run {run_id} report.json status={report.get('status')!r} != 'PASS'")
    if report.get("pack") != "base_pack":
        raise ValueError(f"Topic 09 run {run_id} report.json pack={report.get('pack')!r} != 'base_pack'")
    if "run_id" in report and report["run_id"] != run_id:
        raise ValueError(f"Topic 09 run {run_id} report.json run_id={report['run_id']!r} mismatch")
    if "exit_code" in report and report["exit_code"] != 0:
        raise ValueError(f"Topic 09 run {run_id} report.json exit_code={report['exit_code']!r} != 0")
    if "not_run" in report and report["not_run"] != []:
        raise ValueError(f"Topic 09 run {run_id} report.json has non-empty not_run={report['not_run']!r}")

    source_sha = report.get("source_sha256")
    if not isinstance(source_sha, str) or not HEX64_RE.fullmatch(source_sha):
        raise ValueError(f"Topic 09 run {run_id} report.json missing valid 64-hex source_sha256: {source_sha!r}")

    config_sha = report.get("config_sha256")
    if config_sha is None:
        manifest_path = run_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = read_evidence_json(manifest_path, sources, run_dir)
            if isinstance(manifest, dict):
                config_sha = manifest.get("config_sha256")
    if not isinstance(config_sha, str) or not HEX64_RE.fullmatch(config_sha):
        raise ValueError(f"Topic 09 run {run_id} missing valid 64-hex config_sha256: {config_sha!r}")

    checks = report.get("checks")
    if not isinstance(checks, list):
        raise ValueError(f"Topic 09 run {run_id} report.json missing 'checks' list")
    dg_checks = [c for c in checks if isinstance(c, dict) and c.get("name") == "data_generation"]
    if len(dg_checks) != 1 or dg_checks[0].get("status") not in {"PASS", "SKIP"}:
        raise ValueError(
            f"Topic 09 run {run_id} report.json must have exactly one data_generation check "
            f"with status PASS or SKIP, got {dg_checks!r}"
        )
    data_gen_status = str(dg_checks[0]["status"])

    dataset_cache = report.get("dataset_cache")
    if not isinstance(dataset_cache, dict) or not isinstance(dataset_cache.get("reused"), bool):
        raise ValueError(f"Topic 09 run {run_id} report.json missing boolean dataset_cache.reused")
    dataset_cache_reused = bool(dataset_cache["reused"])
    if data_gen_status == "SKIP" and not dataset_cache_reused:
        raise ValueError(f"Topic 09 run {run_id} data_generation=='SKIP' requires dataset_cache.reused==True")
    if data_gen_status == "PASS" and dataset_cache_reused:
        raise ValueError(f"Topic 09 run {run_id} data_generation=='PASS' requires dataset_cache.reused==False")

    # 3. data_identity.json & cache key disjointness
    identity_path = run_dir / "data_identity.json"
    identity = read_evidence_json(identity_path, sources, run_dir)
    if not isinstance(identity, dict) or not isinstance(identity.get("method_cache_keys"), dict):
        raise ValueError(f"Topic 09 run {run_id} data_identity.json missing method_cache_keys")
    actual_cache_key = identity["method_cache_keys"].get(method)
    if not isinstance(actual_cache_key, str) or not HEX64_RE.fullmatch(actual_cache_key):
        raise ValueError(
            f"Topic 09 run {run_id} data_identity.json invalid method_cache_keys[{method!r}]: {actual_cache_key!r}"
        )

    if method == "SCM" and actual_cache_key in FROZEN_TOPIC07_08_SCM_CACHE_KEYS.values():
        raise ValueError(
            f"Topic 09 SCM run {run_id} ({quadrant}) cache key {actual_cache_key} collides with "
            f"frozen Topic 07/08 non-aca SCM cache keys"
        )

    expected_cache_key = FROZEN_TOPIC09_CACHE_KEYS[quadrant][1]
    if actual_cache_key != expected_cache_key:
        raise ValueError(
            f"Topic 09 run {run_id} ({quadrant}/{method}) method_cache_key={actual_cache_key!r} "
            f"!= expected {expected_cache_key!r}"
        )
    if isinstance(dataset_cache.get("method_cache_keys"), dict):
        dc_key = dataset_cache["method_cache_keys"].get(method)
        if dc_key is not None and dc_key != actual_cache_key:
            raise ValueError(
                f"Topic 09 run {run_id} dataset_cache.method_cache_keys[{method!r}]={dc_key!r} "
                f"!= data_identity.json {actual_cache_key!r}"
            )

    reused_methods = dataset_cache.get("reused_methods")
    producer_run_id = ""
    if isinstance(reused_methods, dict) and isinstance(reused_methods.get(method), str):
        producer_run_id = reused_methods[method]
    elif isinstance(dataset_cache.get("producer_run_id"), str):
        producer_run_id = str(dataset_cache["producer_run_id"])
    elif data_gen_status == "PASS":
        producer_run_id = run_id

    # 4. request.json
    request_path = run_dir / "request.json"
    request_obj = read_evidence_json(request_path, sources, run_dir)
    if not isinstance(request_obj, dict) or not isinstance(request_obj.get("config"), dict):
        raise ValueError(f"Topic 09 run {run_id} request.json missing config object")
    req_cfg = request_obj["config"]
    req_train = req_cfg.get("training")
    req_val = req_cfg.get("validation")
    if not isinstance(req_train, dict) or not isinstance(req_val, dict):
        raise ValueError(f"Topic 09 run {run_id} request.json missing training/validation sections")

    if type(req_train.get("batch_size")) is not int or req_train["batch_size"] != batch_size:
        raise ValueError(
            f"Topic 09 run {run_id} request.training.batch_size={req_train.get('batch_size')!r} != {batch_size}"
        )
    req_dropout = _require_finite_float(req_train.get("dropout"), f"{run_id}:request.training.dropout")
    if not math.isclose(req_dropout, CANONICAL_DROPOUT, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"Topic 09 run {run_id} request.training.dropout={req_dropout!r} != {CANONICAL_DROPOUT}"
        )
    if req_train.get("val_split_mode") != "periodic_blocked":
        raise ValueError(
            f"Topic 09 run {run_id} request.training.val_split_mode={req_train.get('val_split_mode')!r} != 'periodic_blocked'"
        )
    req_val_gap = _require_finite_float(req_train.get("val_gap_s"), f"{run_id}:request.training.val_gap_s")
    expected_val_gap = EXPECTED_VAL_GAP_S[quadrant]
    if not math.isclose(req_val_gap, expected_val_gap, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"Topic 09 run {run_id} ({quadrant}) request.training.val_gap_s={req_val_gap} != {expected_val_gap}"
        )
    raw_req_stride = req_train.get("train_subsample_stride", 1)
    if type(raw_req_stride) is not int or raw_req_stride != stride:
        raise ValueError(
            f"Topic 09 run {run_id} request.training.train_subsample_stride={raw_req_stride!r} != {stride}"
        )
    if "epochs" in req_train and (type(req_train["epochs"]) is not int or req_train["epochs"] != CANONICAL_EPOCHS):
        raise ValueError(
            f"Topic 09 run {run_id} request.training.epochs={req_train['epochs']!r} != {CANONICAL_EPOCHS}"
        )
    if type(req_val.get("seed")) is not int or req_val["seed"] != seed:
        raise ValueError(
            f"Topic 09 run {run_id} request.validation.seed={req_val.get('seed')!r} != {seed}"
        )
    if "device" in req_val and not str(req_val["device"]).startswith("cuda"):
        raise ValueError(
            f"Topic 09 run {run_id} violates CUDA contract: request.validation.device={req_val['device']!r}"
        )

    metrics_by_model = _extract_report_metrics_map(report, run_dir, sources)
    expected_train_n = EXPECTED_TRAIN_WINDOWS[quadrant][stride]
    expected_val_n = EXPECTED_VAL_WINDOWS[quadrant]
    expected_test_n = EXPECTED_TEST_SAMPLES[quadrant]
    expected_indices_sha = FROZEN_TEST_INDICES_SHA256[quadrant]

    slot_records: list[dict[str, object]] = []
    for network in networks:
        model = CANONICAL_MODELS[(method, network)]
        model_dir = run_dir / "project/outputs/networks_results" / method / model

        # 5a. Training summary JSON (exact 1 or latest)
        train_out_dir = model_dir / "train_outputs"
        summary_hits = sorted(
            [p for p in train_out_dir.glob("*_summary_*.json") if p.is_file() and not p.name.startswith("._")],
            key=lambda p: (p.stat().st_mtime, p.name),
        )
        if not summary_hits:
            raise ValueError(f"Topic 09 run {run_id} {method}/{model} missing train_outputs/*_summary_*.json")
        summary_path = summary_hits[-1]
        train_summary = read_evidence_json(summary_path, sources, run_dir)
        if not isinstance(train_summary, dict):
            raise ValueError(f"Topic 09 run {run_id} {method}/{model} summary JSON must be an object")
        if train_summary.get("method") != method or train_summary.get("model_name") != model:
            raise ValueError(
                f"Topic 09 run {run_id} {method}/{model} summary method/model_name mismatch: "
                f"({train_summary.get('method')!r}, {train_summary.get('model_name')!r})"
            )

        expected_params = EXPECTED_PARAMETER_COUNTS[(quadrant, network)]
        obs_params = train_summary.get("parameter_count")
        if type(obs_params) is not int or obs_params != expected_params:
            raise ValueError(
                f"Topic 09 run {run_id} ({quadrant}/{network}) parameter_count={obs_params!r} "
                f"!= expected {expected_params}"
            )

        obs_train_n = train_summary.get("train_sample_count")
        if type(obs_train_n) is not int or obs_train_n != expected_train_n:
            raise ValueError(
                f"Topic 09 run {run_id} ({quadrant}/{network}, stride={stride}) "
                f"train_sample_count={obs_train_n!r} != expected {expected_train_n}"
            )

        obs_val_n = train_summary.get("val_sample_count")
        if type(obs_val_n) is not int or obs_val_n != expected_val_n:
            raise ValueError(
                f"Topic 09 run {run_id} ({quadrant}/{network}) "
                f"val_sample_count={obs_val_n!r} != expected {expected_val_n}"
            )

        obs_stride = train_summary.get("train_subsample_stride")
        if type(obs_stride) is not int or obs_stride != stride:
            raise ValueError(
                f"Topic 09 run {run_id} ({quadrant}/{network}) "
                f"summary.train_subsample_stride={obs_stride!r} != {stride}"
            )

        obs_seed = train_summary.get("seed")
        if type(obs_seed) is not int or obs_seed != seed:
            raise ValueError(
                f"Topic 09 run {run_id} ({quadrant}/{network}) summary.seed={obs_seed!r} != {seed}"
            )

        if train_summary.get("val_split_mode") != "periodic_blocked":
            raise ValueError(
                f"Topic 09 run {run_id} ({quadrant}/{network}) "
                f"summary.val_split_mode={train_summary.get('val_split_mode')!r} != 'periodic_blocked'"
            )

        obs_val_gap = _require_finite_float(
            train_summary.get("val_gap_s"), f"{run_id}:{model}:summary.val_gap_s"
        )
        if not math.isclose(obs_val_gap, expected_val_gap, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"Topic 09 run {run_id} ({quadrant}/{network}) "
                f"summary.val_gap_s={obs_val_gap} != {expected_val_gap}"
            )

        obs_end_epoch = train_summary.get("end_epoch")
        if type(obs_end_epoch) is not int or obs_end_epoch != CANONICAL_EPOCHS:
            raise ValueError(
                f"Topic 09 run {run_id} ({quadrant}/{network}) "
                f"summary.end_epoch={obs_end_epoch!r} != {CANONICAL_EPOCHS}"
            )
        if "start_epoch" in train_summary and train_summary["start_epoch"] != 1:
            raise ValueError(
                f"Topic 09 run {run_id} ({quadrant}/{network}) "
                f"summary.start_epoch={train_summary['start_epoch']!r} != 1"
            )

        # 5b. Prediction CSV — STRICTLY len(hits) == 1
        test_out_dir = model_dir / "test_outputs"
        pred_hits = sorted(
            p for p in test_out_dir.glob("*_predictions_*.csv") if p.is_file() and not p.name.startswith("._")
        )
        if len(pred_hits) != 1:
            raise ValueError(
                f"Topic 09 run {run_id} {method}/{model} requires strictly 1 prediction CSV "
                f"in {test_out_dir}, found {len(pred_hits)}: {[p.name for p in pred_hits]}"
            )
        pred_csv = pred_hits[0]
        pred_rows = _parse_prediction_csv_bytes(read_evidence_bytes(pred_csv, sources, run_dir), source=pred_csv)
        if len(pred_rows) != expected_test_n:
            raise ValueError(
                f"Topic 09 run {run_id} ({quadrant}/{network}) prediction CSV rows={len(pred_rows)} "
                f"!= expected {expected_test_n}"
            )

        test_indices = [r.source_index for r in pred_rows]
        test_indices_sha = compute_test_indices_sha256(test_indices)
        if test_indices_sha != expected_indices_sha:
            raise ValueError(
                f"Topic 09 run {run_id} ({quadrant}/{network}) test_indices_sha256={test_indices_sha} "
                f"!= frozen {expected_indices_sha}"
            )

        # 5c. Direct reuse of Topic 07 `_zone_decomposition` & `compute_zone_metrics`
        all_residuals_km = [r.residual_km for r in pred_rows]
        overall_decomp = _zone_decomposition(all_residuals_km, "overall")
        zone_metrics = compute_zone_metrics(pred_rows)
        recomputed = compute_prediction_metrics(pred_rows)

        # 5d. Reconcile against report.json metric entry (<= 1e-6 km tolerance)
        metric_entry = metrics_by_model.get((method, model))
        if metric_entry is None:
            raise ValueError(f"Topic 09 run {run_id} report.json missing metric entry for ({method}, {model})")
        if "samples" in metric_entry and metric_entry["samples"] != expected_test_n:
            raise ValueError(
                f"Topic 09 run {run_id} ({method}/{model}) report metric samples={metric_entry['samples']!r} "
                f"!= {expected_test_n}"
            )
        if "source_segment_indices" in metric_entry and metric_entry["source_segment_indices"] != test_indices:
            raise ValueError(
                f"Topic 09 run {run_id} ({method}/{model}) report source_segment_indices differ from prediction CSV"
            )
        for rep_field, decomp_field in (
            ("mae_km", "overall_mae_km"),
            ("rmse_km", "overall_rmse_km"),
            ("bias_km", "overall_bias_km"),
        ):
            rep_val = _require_finite_float(metric_entry.get(rep_field), f"{run_id}:{model}:{rep_field}")
            csv_val = float(overall_decomp[decomp_field])
            if abs(csv_val - rep_val) > METRIC_ABS_TOL_KM:
                raise ValueError(
                    f"Topic 09 run {run_id} ({method}/{model}) CSV vs report.json mismatch on {rep_field}: "
                    f"csv={csv_val:.9f}, report={rep_val:.9f}, diff={abs(csv_val - rep_val):.3e} > {METRIC_ABS_TOL_KM}"
                )

        slot_records.append(
            {
                "run_id": run_id,
                "task": task,
                "quadrant": quadrant,
                "method": method,
                "network": network,
                "model": model,
                "variant": network,
                "batch_size": batch_size,
                "stride": stride,
                "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                "seed": seed,
                "epochs": CANONICAL_EPOCHS,
                "parameter_count": obs_params,
                "train_or_ref_windows": obs_train_n,
                "val_windows": obs_val_n,
                "test_samples": int(overall_decomp["overall_samples"]),
                "near_samples": int(zone_metrics["near_samples"]),
                "mid_samples": int(zone_metrics["mid_samples"]),
                "far_samples": int(zone_metrics["far_samples"]),
                # km fields (internal canonical representation for aggregations)
                "mae_km": float(overall_decomp["overall_mae_km"]),
                "rmse_km": float(overall_decomp["overall_rmse_km"]),
                "debiased_rmse_km": float(overall_decomp["overall_debiased_rmse_km"]),
                "bias_km": float(overall_decomp["overall_bias_km"]),
                "abs_bias_km": float(overall_decomp["overall_abs_bias_km"]),
                "bias_energy_share": float(overall_decomp["overall_bias_energy_share"]),
                "p95_abs_km": float(recomputed["p95_abs_km"]),
                "max_error_km": float(recomputed["max_error_km"]),
                "mape_pct": float(recomputed["mape_pct"]),
                "near_mae_km": float(zone_metrics["near_mae_km"]),
                "mid_mae_km": float(zone_metrics["mid_mae_km"]),
                "far_mae_km": float(zone_metrics["far_mae_km"]),
                "near_bias_km": float(zone_metrics["near_bias_km"]),
                "mid_bias_km": float(zone_metrics["mid_bias_km"]),
                "far_bias_km": float(zone_metrics["far_bias_km"]),
                "near_rmse_km": float(zone_metrics["near_rmse_km"]),
                "mid_rmse_km": float(zone_metrics["mid_rmse_km"]),
                "far_rmse_km": float(zone_metrics["far_rmse_km"]),
                "near_debiased_rmse_km": float(zone_metrics["near_debiased_rmse_km"]),
                "mid_debiased_rmse_km": float(zone_metrics["mid_debiased_rmse_km"]),
                "far_debiased_rmse_km": float(zone_metrics["far_debiased_rmse_km"]),
                # meter fields for CSV export
                "mae_m": float(overall_decomp["overall_mae_km"]) * 1000.0,
                "rmse_m": float(overall_decomp["overall_rmse_km"]) * 1000.0,
                "debiased_rmse_m": float(overall_decomp["overall_debiased_rmse_km"]) * 1000.0,
                "bias_m": float(overall_decomp["overall_bias_km"]) * 1000.0,
                "abs_bias_m": float(overall_decomp["overall_abs_bias_km"]) * 1000.0,
                "p95_abs_m": float(recomputed["p95_abs_km"]) * 1000.0,
                "max_error_m": float(recomputed["max_error_km"]) * 1000.0,
                "near_mae_m": float(zone_metrics["near_mae_km"]) * 1000.0,
                "mid_mae_m": float(zone_metrics["mid_mae_km"]) * 1000.0,
                "far_mae_m": float(zone_metrics["far_mae_km"]) * 1000.0,
                "near_bias_m": float(zone_metrics["near_bias_km"]) * 1000.0,
                "mid_bias_m": float(zone_metrics["mid_bias_km"]) * 1000.0,
                "far_bias_m": float(zone_metrics["far_bias_km"]) * 1000.0,
                "near_rmse_m": float(zone_metrics["near_rmse_km"]) * 1000.0,
                "mid_rmse_m": float(zone_metrics["mid_rmse_km"]) * 1000.0,
                "far_rmse_m": float(zone_metrics["far_rmse_km"]) * 1000.0,
                "near_debiased_rmse_m": float(zone_metrics["near_debiased_rmse_km"]) * 1000.0,
                "mid_debiased_rmse_m": float(zone_metrics["mid_debiased_rmse_km"]) * 1000.0,
                "far_debiased_rmse_m": float(zone_metrics["far_debiased_rmse_km"]) * 1000.0,
                "test_indices_sha256": test_indices_sha,
                "data_generation": data_gen_status,
                "dataset_cache_reused": dataset_cache_reused,
                "method_cache_key": actual_cache_key,
                "source_sha256": source_sha,
                "config_sha256": config_sha,
            }
        )

    cache_row = {
        "run_id": run_id,
        "task": task,
        "quadrant": quadrant,
        "method": method,
        "networks": "+".join(networks),
        "network_count": len(networks),
        "batch_size": batch_size,
        "stride": stride,
        "seed": seed,
        "data_generation": data_gen_status,
        "dataset_cache_reused": dataset_cache_reused,
        "producer_run_id": producer_run_id,
        "method_cache_key": actual_cache_key,
        "expected_cache_key": expected_cache_key,
        "cache_key_match": True,
        "disjoint_from_topic07_08_scm": (
            actual_cache_key not in FROZEN_TOPIC07_08_SCM_CACHE_KEYS.values()
            if method == "SCM"
            else True
        ),
        "source_sha256": source_sha,
        "config_sha256": config_sha,
    }
    return slot_records, cache_row


# ---------------------------------------------------------------------------
# Strict cache audit
# ---------------------------------------------------------------------------


def audit_topic09_cache(
    cache_rows: list[dict[str, object]],
    *,
    strict_cache_audit: bool,
    allow_partial: bool,
) -> dict[str, object]:
    """Audit Topic 09 cache generation/reuse invariants across Task 9.1 / 9.2 / 9.3."""
    by_task: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_task_quad: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in cache_rows:
        t = str(row["task"])
        q = str(row["quadrant"])
        by_task[t].append(row)
        by_task_quad[(t, q)].append(row)

    task_stats: dict[str, dict[str, int]] = {}
    for task in TOPIC09_VALID_TASKS:
        rows = by_task.get(task, [])
        if not rows:
            continue
        gen_n = sum(1 for r in rows if r["data_generation"] == "PASS" and r["dataset_cache_reused"] is False)
        skip_n = sum(1 for r in rows if r["data_generation"] == "SKIP" and r["dataset_cache_reused"] is True)
        task_stats[task] = {
            "runs": len(rows),
            "generated_pass": gen_n,
            "reused_skip": skip_n,
        }

    t91_quad_stats: dict[str, dict[str, object]] = {}
    t91_keys: dict[str, str] = {}
    for q in SCM_QUADRANTS:
        rows = by_task_quad.get(("task91", q), [])
        gen_n = sum(1 for r in rows if r["data_generation"] == "PASS")
        skip_n = sum(1 for r in rows if r["data_generation"] == "SKIP")
        keys = sorted({str(r["method_cache_key"]) for r in rows})
        if len(keys) == 1:
            t91_keys[q] = keys[0]
        t91_quad_stats[q] = {
            "runs": len(rows),
            "generated_pass": gen_n,
            "reused_skip": skip_n,
            "cache_keys": keys,
            "expected_cache_key": FROZEN_TOPIC09_CACHE_KEYS[q][1],
            "disjoint_from_topic07_08_scm": all(
                k not in FROZEN_TOPIC07_08_SCM_CACHE_KEYS.values() for k in keys
            ),
        }

    q5_rows = by_task.get("task92", [])
    q5_all_skip = all(
        r["data_generation"] == "SKIP"
        and r["dataset_cache_reused"] is True
        and r["method_cache_key"] == FROZEN_TOPIC09_CACHE_KEYS["Q5"][1]
        for r in q5_rows
    )

    t93_rows = by_task.get("task93", [])
    t93_all_skip = all(
        r["data_generation"] == "SKIP"
        and r["dataset_cache_reused"] is True
        and r["method_cache_key"] == FROZEN_TOPIC09_CACHE_KEYS[str(r["quadrant"])][1]
        for r in t93_rows
    )

    all_scm_disjoint = all(
        bool(r["disjoint_from_topic07_08_scm"]) for r in cache_rows if r["method"] == "SCM"
    )
    if not all_scm_disjoint:
        raise ValueError("Cache audit FAILED: SCM cache key collides with Topic 07/08 non-aca SCM key")

    if strict_cache_audit:
        if not allow_partial:
            t91 = task_stats.get("task91", {"runs": 0, "generated_pass": 0, "reused_skip": 0})
            if t91["runs"] != EXPECTED_TASK_RUN_COUNTS["task91"]:
                raise ValueError(
                    f"Strict cache audit: Task 9.1 requires 48 runs, got {t91['runs']}"
                )
            for q in SCM_QUADRANTS:
                qs = t91_quad_stats[q]
                if qs["generated_pass"] != 1 or qs["reused_skip"] != 11:
                    raise ValueError(
                        f"Strict cache audit: Task 9.1 {q} requires exactly 1 generated (PASS) and 11 SKIP, "
                        f"got generated={qs['generated_pass']}, skip={qs['reused_skip']}"
                    )
            if t91["generated_pass"] != 4 or t91["reused_skip"] != 44:
                raise ValueError(
                    f"Strict cache audit: Task 9.1 requires 4 generated + 44 SKIP, "
                    f"got {t91['generated_pass']} generated + {t91['reused_skip']} SKIP"
                )
            if len(set(t91_keys.values())) != 4:
                raise ValueError(
                    f"Strict cache audit: Task 9.1 requires 4 distinct SCM cache keys, got {t91_keys}"
                )

            t92 = task_stats.get("task92", {"runs": 0, "generated_pass": 0, "reused_skip": 0})
            if t92["runs"] != EXPECTED_TASK_RUN_COUNTS["task92"] or not q5_all_skip or t92["reused_skip"] != 12:
                raise ValueError(
                    f"Strict cache audit: Task 9.2 requires 12/12 SKIP matching Q5 RBD key "
                    f"{FROZEN_TOPIC09_CACHE_KEYS['Q5'][1]}, got {t92}"
                )

            if t93_rows:
                t93 = task_stats["task93"]
                if t93["runs"] != EXPECTED_TASK_RUN_COUNTS["task93"] or not t93_all_skip or t93["reused_skip"] != 36:
                    raise ValueError(
                        f"Strict cache audit: Task 9.3 requires 36/36 SKIP reusing Task 9.1 keys, got {t93}"
                    )
        else:
            # Partial strict audit: still enforce zero rebuilds on Q5/Task9.3 and <=1 build per Q1-Q4.
            for q in SCM_QUADRANTS:
                qs = t91_quad_stats[q]
                if int(qs["generated_pass"]) > 1:
                    raise ValueError(
                        f"Strict cache audit (partial): Task 9.1 {q} generated more than once: {qs['generated_pass']}"
                    )
            if q5_rows and not q5_all_skip:
                raise ValueError("Strict cache audit (partial): Task 9.2 Q5 runs must all be SKIP")
            if t93_rows and not t93_all_skip:
                raise ValueError("Strict cache audit (partial): Task 9.3 runs must all be SKIP")

    return {
        "strict_cache_audit": strict_cache_audit,
        "allow_partial": allow_partial,
        "total_runs": len(cache_rows),
        "by_task": task_stats,
        "task91_by_quadrant": t91_quad_stats,
        "all_scm_keys_disjoint_from_topic07_08": all_scm_disjoint,
        "q5_all_skip_frozen_key": q5_all_skip,
        "task93_all_skip_matching_task91": t93_all_skip if t93_rows else None,
        "rows": cache_rows,
    }


# ---------------------------------------------------------------------------
# Read-only reference loaders (NEVER written to slot_metrics.csv)
# ---------------------------------------------------------------------------


def load_topic08_reference_rows(topic08_ledger_path: Path | None) -> list[dict[str, object]]:
    """Load read-only `complex_BridgeProtoNet (bs=16)` and `GRNN_periodic_blocked` rows from Topic 08."""
    if topic08_ledger_path is None:
        return []
    slot_csv = topic08_ledger_path.parent / "slot_metrics.csv"
    if not slot_csv.is_file():
        return []

    rows: list[dict[str, object]] = []
    with slot_csv.open("r", encoding="utf-8", newline="") as stream:
        for rec in csv.DictReader(stream):
            quadrant = str(rec.get("quadrant", ""))
            method = str(rec.get("method", ""))
            if quadrant not in QUADRANT_METHOD or method != QUADRANT_METHOD[quadrant]:
                continue
            variant = str(rec.get("variant", ""))
            bs = _optional_int(rec.get("batch_size"))
            is_bproto_bs16 = variant == "complex_BridgeProtoNet" and bs == 16
            is_grnn_pb = variant == "GRNN_periodic_blocked"
            if not (is_bproto_bs16 or is_grnn_pb):
                continue

            stride = int(rec["stride"])
            seed = int(rec["seed"])
            mae_m = float(rec["mae_m"])
            rmse_m = float(rec["rmse_m"])
            deb_m = _optional_float(rec.get("debiased_rmse_m"))
            bias_m = _optional_float(rec.get("bias_m"))
            abs_bias_m = _optional_float(rec.get("abs_bias_m"))
            bes = _optional_float(rec.get("bias_energy_share"))
            near_mae_m = _optional_float(rec.get("near_mae_m"))
            mid_mae_m = _optional_float(rec.get("mid_mae_m"))
            far_mae_m = _optional_float(rec.get("far_mae_m"))
            near_bias_m = _optional_float(rec.get("near_bias_m"))
            mid_bias_m = _optional_float(rec.get("mid_bias_m"))
            far_bias_m = _optional_float(rec.get("far_bias_m"))

            rows.append(
                {
                    "reference_source": "topic08_slot_metrics",
                    "run_id": str(rec["run_id"]),
                    "quadrant": quadrant,
                    "method": method,
                    "network": str(rec.get("network") or variant),
                    "model": str(rec.get("model") or ""),
                    "variant": variant,
                    "batch_size": bs,
                    "stride": stride,
                    "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                    "seed": seed,
                    "epochs": _optional_int(rec.get("epochs")),
                    "test_samples": _optional_int(rec.get("test_samples")),
                    "mae_m": mae_m,
                    "rmse_m": rmse_m,
                    "debiased_rmse_m": deb_m,
                    "bias_m": bias_m,
                    "abs_bias_m": abs_bias_m,
                    "bias_energy_share": bes,
                    "near_mae_m": near_mae_m,
                    "mid_mae_m": mid_mae_m,
                    "far_mae_m": far_mae_m,
                    "near_bias_m": near_bias_m,
                    "mid_bias_m": mid_bias_m,
                    "far_bias_m": far_bias_m,
                    "test_indices_sha256": str(rec.get("test_indices_sha256") or ""),
                    "source_sha256": str(rec.get("source_sha256") or ""),
                    "mae_km": mae_m / 1000.0,
                    "rmse_km": rmse_m / 1000.0,
                    "debiased_rmse_km": deb_m / 1000.0 if deb_m is not None else None,
                    "bias_km": bias_m / 1000.0 if bias_m is not None else None,
                    "abs_bias_km": abs_bias_m / 1000.0 if abs_bias_m is not None else None,
                    "near_mae_km": near_mae_m / 1000.0 if near_mae_m is not None else None,
                    "mid_mae_km": mid_mae_m / 1000.0 if mid_mae_m is not None else None,
                    "far_mae_km": far_mae_m / 1000.0 if far_mae_m is not None else None,
                    "near_bias_km": near_bias_m / 1000.0 if near_bias_m is not None else None,
                    "mid_bias_km": mid_bias_m / 1000.0 if mid_bias_m is not None else None,
                    "far_bias_km": far_bias_m / 1000.0 if far_bias_m is not None else None,
                }
            )
    return rows


def load_topic02_reference_rows(topic02_slots_path: Path | None) -> list[dict[str, object]]:
    """Load read-only `LFDMFP` (Q1-Q4 SCM) and `bs=64 @ 100%` field baselines from Topic 02."""
    if topic02_slots_path is None or not topic02_slots_path.is_file():
        return []

    rows: list[dict[str, object]] = []
    with topic02_slots_path.open("r", encoding="utf-8", newline="") as stream:
        for rec in csv.DictReader(stream):
            if str(rec.get("status", "PASS")) != "PASS":
                continue
            quadrant = str(rec.get("protocol") or rec.get("quadrant") or "")
            method = str(rec.get("method") or "")
            network = str(rec.get("network") or "")
            if quadrant not in QUADRANT_METHOD or method != QUADRANT_METHOD[quadrant]:
                continue

            if network == "LFDMFP":
                if quadrant not in SCM_QUADRANTS:
                    continue
                bs: int | None = None
                variant = "LFDMFP"
            elif network in TOPIC09_SCM_NETWORKS:
                if quadrant == "Q5" and network != "NiuFNN":
                    continue
                bs = 64
                variant = network
            else:
                continue

            mae_m = float(rec["mae_m"])
            rmse_m = float(rec["rmse_m"])
            seed = int(rec["seed"])
            rows.append(
                {
                    "reference_source": "topic02_final59",
                    "run_id": str(rec["run_id"]),
                    "quadrant": quadrant,
                    "method": method,
                    "network": network,
                    "model": str(rec.get("model") or ""),
                    "variant": variant,
                    "batch_size": bs,
                    "stride": 1,
                    "nominal_ratio": "100%",
                    "seed": seed,
                    "epochs": _optional_int(rec.get("epochs")),
                    "test_samples": _optional_int(rec.get("samples")),
                    "mae_m": mae_m,
                    "rmse_m": rmse_m,
                    "debiased_rmse_m": None,
                    "bias_m": None,
                    "abs_bias_m": None,
                    "bias_energy_share": None,
                    "near_mae_m": None,
                    "mid_mae_m": None,
                    "far_mae_m": None,
                    "near_bias_m": None,
                    "mid_bias_m": None,
                    "far_bias_m": None,
                    "test_indices_sha256": "",
                    "source_sha256": str(rec.get("source_sha256") or ""),
                    "mae_km": mae_m / 1000.0,
                    "rmse_km": rmse_m / 1000.0,
                    "debiased_rmse_km": None,
                }
            )
    return rows


def load_bartlett_reference_rows(data_root: Path) -> list[dict[str, object]]:
    """Load the 5 verified Bartlett_MFP runs if present under `data_root` (gracefully skipping if absent)."""
    rows: list[dict[str, object]] = []
    for quadrant, method, run_id in VERIFIED_BARTLETT_RUNS:
        run_dir = (data_root / run_id).resolve()
        if not run_dir.is_dir():
            continue
        report_path = run_dir / "report.json"
        if not report_path.is_file():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or report.get("status") != "PASS":
            continue
        model = resolve_selection(method, "Bartlett_MFP")["model"]
        test_out_dir = run_dir / "project/outputs/networks_results" / method / model / "test_outputs"
        pred_hits = sorted(
            p for p in test_out_dir.glob("*_predictions_*.csv") if p.is_file() and not p.name.startswith("._")
        )
        if len(pred_hits) != 1:
            continue
        pred_rows = _parse_prediction_csv_bytes(pred_hits[0].read_bytes(), source=pred_hits[0])
        overall = _zone_decomposition([r.residual_km for r in pred_rows], "overall")
        zones = compute_zone_metrics(pred_rows)
        indices_sha = compute_test_indices_sha256([r.source_index for r in pred_rows])
        rows.append(
            {
                "reference_source": "verified_bartlett_mfp",
                "run_id": run_id,
                "quadrant": quadrant,
                "method": method,
                "network": "Bartlett_MFP",
                "model": model,
                "variant": "Bartlett_MFP",
                "batch_size": None,
                "stride": 1,
                "nominal_ratio": "100%",
                "seed": 2026,
                "epochs": None,
                "test_samples": int(overall["overall_samples"]),
                "mae_m": float(overall["overall_mae_km"]) * 1000.0,
                "rmse_m": float(overall["overall_rmse_km"]) * 1000.0,
                "debiased_rmse_m": float(overall["overall_debiased_rmse_km"]) * 1000.0,
                "bias_m": float(overall["overall_bias_km"]) * 1000.0,
                "abs_bias_m": float(overall["overall_abs_bias_km"]) * 1000.0,
                "bias_energy_share": float(overall["overall_bias_energy_share"]),
                "near_mae_m": float(zones["near_mae_km"]) * 1000.0,
                "mid_mae_m": float(zones["mid_mae_km"]) * 1000.0,
                "far_mae_m": float(zones["far_mae_km"]) * 1000.0,
                "near_bias_m": float(zones["near_bias_km"]) * 1000.0,
                "mid_bias_m": float(zones["mid_bias_km"]) * 1000.0,
                "far_bias_m": float(zones["far_bias_km"]) * 1000.0,
                "test_indices_sha256": indices_sha,
                "source_sha256": str(report.get("source_sha256") or ""),
                "mae_km": float(overall["overall_mae_km"]),
                "rmse_km": float(overall["overall_rmse_km"]),
                "debiased_rmse_km": float(overall["overall_debiased_rmse_km"]),
                "bias_km": float(overall["overall_bias_km"]),
                "abs_bias_km": float(overall["overall_abs_bias_km"]),
                "near_mae_km": float(zones["near_mae_km"]),
                "mid_mae_km": float(zones["mid_mae_km"]),
                "far_mae_km": float(zones["far_mae_km"]),
                "near_bias_km": float(zones["near_bias_km"]),
                "mid_bias_km": float(zones["mid_bias_km"]),
                "far_bias_km": float(zones["far_bias_km"]),
                "near_rmse_km": float(zones["near_rmse_km"]),
                "mid_rmse_km": float(zones["mid_rmse_km"]),
                "far_rmse_km": float(zones["far_rmse_km"]),
                "near_debiased_rmse_km": float(zones["near_debiased_rmse_km"]),
                "mid_debiased_rmse_km": float(zones["mid_debiased_rmse_km"]),
                "far_debiased_rmse_km": float(zones["far_debiased_rmse_km"]),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Aggregation: scope cells, main matrix, bs16 vs bs64 sanity, zone decomposition
# ---------------------------------------------------------------------------


def build_topic09_scope_map(
    rows: list[dict[str, object]],
) -> dict[tuple[str, str, int, int | None], dict[str, object]]:
    """Aggregate per-slot records into `(scope, variant, stride, batch_size)` cells.

    Multi-quadrant macro scopes (`SCM_Q1_Q4`, `Q1_Q5`) follow the exact manuscript /
    Topic 06 / Topic 08 convention: per-seed equal-weight macro-average BEFORE taking
    across-seed mean and sample SD (ddof=1).
    """
    grouped: dict[tuple[str, str, int, int | None], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        q = str(row["quadrant"])
        if q not in QUADRANT_METHOD or row["method"] != QUADRANT_METHOD[q]:
            continue
        bs = int(row["batch_size"]) if row["batch_size"] is not None else None
        grouped[(q, str(row["variant"]), int(row["stride"]), bs)].append(row)

    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]] = {}

    def _sort_key(item: tuple[tuple[str, str, int, int | None], list[dict[str, object]]]) -> tuple[object, ...]:
        q, var, st, bs = item[0]
        return (q, var, st, 0 if bs is None else bs)

    for (q, var, st, bs), cell_rows in sorted(grouped.items(), key=_sort_key):
        cell_rows_sorted = sorted(cell_rows, key=lambda r: int(r["seed"]))
        seeds = [int(r["seed"]) for r in cell_rows_sorted]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seed in scope cell ({q}, {var}, stride={st}, bs={bs})")

        metrics_bundle: dict[str, dict[str, object] | None] = {}
        seed_metrics_km: dict[str, dict[int, float]] = {}
        for mkey, km_field in _KM_METRIC_FIELDS:
            vals = [r.get(km_field) for r in cell_rows_sorted]
            if all(v is not None for v in vals):
                fvals = [float(v) for v in vals]
                metrics_bundle[mkey] = describe_km(fvals)
                seed_metrics_km[mkey] = {int(r["seed"]): float(r[km_field]) for r in cell_rows_sorted}
            else:
                metrics_bundle[mkey] = None
                seed_metrics_km[mkey] = {}

        ratios_bundle: dict[str, dict[str, object] | None] = {}
        seed_ratios: dict[str, dict[int, float]] = {}
        for rkey in _RATIO_METRIC_FIELDS:
            rvals = [r.get(rkey) for r in cell_rows_sorted]
            if all(v is not None for v in rvals):
                frvals = [float(v) for v in rvals]
                ratios_bundle[rkey] = describe_ratio(frvals)
                seed_ratios[rkey] = {int(r["seed"]): float(r[rkey]) for r in cell_rows_sorted}
            else:
                ratios_bundle[rkey] = None
                seed_ratios[rkey] = {}

        scope_map[(q, var, st, bs)] = {
            "scope": q,
            "variant": var,
            "stride": st,
            "nominal_ratio": STRIDE_RATIO_LABELS[st],
            "batch_size": bs,
            "n": len(seeds),
            "seeds": seeds,
            "metrics": metrics_bundle,
            "ratios": ratios_bundle,
            "_seed_metrics_km": seed_metrics_km,
            "_seed_ratios": seed_ratios,
        }

    combos = sorted(
        {(var, st, bs) for (_, var, st, bs) in scope_map},
        key=lambda t: (t[0], t[1], 0 if t[2] is None else int(t[2])),
    )
    for scope_name, target_quads in (("SCM_Q1_Q4", SCM_QUADRANTS), ("Q1_Q5", QUADRANTS)):
        for var, st, bs in combos:
            sub = [scope_map.get((q, var, st, bs)) for q in target_quads]
            if any(c is None for c in sub):
                continue
            valid = [c for c in sub if c is not None]
            seed_sets = [set(c["seeds"]) for c in valid]
            paired = bool(seed_sets[0]) and all(s == seed_sets[0] for s in seed_sets[1:])

            metrics_bundle = {}
            seed_metrics_km = {}
            ratios_bundle = {}
            seed_ratios = {}

            if paired:
                seeds = sorted(seed_sets[0])
                for mkey, _ in _KM_METRIC_FIELDS:
                    if all(c["metrics"].get(mkey) is not None for c in valid):
                        per_seed_km = [
                            math.fsum(c["_seed_metrics_km"][mkey][sd] for c in valid) / len(valid)
                            for sd in seeds
                        ]
                        metrics_bundle[mkey] = describe_km(per_seed_km)
                        seed_metrics_km[mkey] = dict(zip(seeds, per_seed_km))
                    else:
                        metrics_bundle[mkey] = None
                        seed_metrics_km[mkey] = {}
                for rkey in _RATIO_METRIC_FIELDS:
                    if all(c["ratios"].get(rkey) is not None for c in valid):
                        per_seed_r = [
                            math.fsum(c["_seed_ratios"][rkey][sd] for c in valid) / len(valid)
                            for sd in seeds
                        ]
                        ratios_bundle[rkey] = describe_ratio(per_seed_r)
                        seed_ratios[rkey] = dict(zip(seeds, per_seed_r))
                    else:
                        ratios_bundle[rkey] = None
                        seed_ratios[rkey] = {}
                n_val = len(seeds)
            else:
                seeds = sorted(set().union(*seed_sets))
                for mkey, _ in _KM_METRIC_FIELDS:
                    if all(c["metrics"].get(mkey) is not None for c in valid):
                        mean_km = math.fsum(float(c["metrics"][mkey]["mean_km"]) for c in valid) / len(valid)
                        metrics_bundle[mkey] = {
                            "n": len(valid),
                            "mean_m": mean_km * 1000.0,
                            "sd_m": None,
                            "mean_km": mean_km,
                            "sd_km": None,
                        }
                    else:
                        metrics_bundle[mkey] = None
                    seed_metrics_km[mkey] = {}
                for rkey in _RATIO_METRIC_FIELDS:
                    if all(c["ratios"].get(rkey) is not None for c in valid):
                        mean_r = math.fsum(float(c["ratios"][rkey]["mean"]) for c in valid) / len(valid)
                        ratios_bundle[rkey] = {
                            "n": len(valid),
                            "mean": mean_r,
                            "sd": None,
                            "mean_pct": mean_r * 100.0,
                            "sd_pct": None,
                        }
                    else:
                        ratios_bundle[rkey] = None
                    seed_ratios[rkey] = {}
                n_val = min(int(c["n"]) for c in valid)

            scope_map[(scope_name, var, st, bs)] = {
                "scope": scope_name,
                "variant": var,
                "stride": st,
                "nominal_ratio": STRIDE_RATIO_LABELS[st],
                "batch_size": bs,
                "n": n_val,
                "seeds": seeds,
                "metrics": metrics_bundle,
                "ratios": ratios_bundle,
                "_seed_metrics_km": seed_metrics_km,
                "_seed_ratios": seed_ratios,
            }

    return scope_map


def build_main_matrix_completed(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    """Build completed main comparison matrix across Topic 09 field baselines and reference curves."""
    rows: list[dict[str, object]] = []
    for scope in ALL_SCOPES:
        for variant, bs_key, label in MAIN_MATRIX_CURVE_SPECS:
            cells = {
                st: scope_map[(scope, variant, st, bs_key)]
                for st in VALID_STRIDES
                if (scope, variant, st, bs_key) in scope_map
            }
            if not cells:
                continue
            drop_12p5 = (
                _difference_stats(
                    cells[8]["_seed_metrics_km"].get("mae"),
                    cells[1]["_seed_metrics_km"].get("mae"),
                    cells[8]["metrics"]["mae"],
                    cells[1]["metrics"]["mae"],
                )
                if 1 in cells and 8 in cells
                else None
            )
            slope = _compute_degradation_slope(cells, "mae") if 1 in cells else None
            rows.append(
                {
                    "scope": scope,
                    "variant": variant,
                    "batch_size": bs_key,
                    "display_label": label,
                    "available_strides": sorted(cells),
                    "mae_by_density": {
                        STRIDE_RATIO_LABELS[st]: cells[st]["metrics"]["mae"] if st in cells else None
                        for st in VALID_STRIDES
                    },
                    "rmse_by_density": {
                        STRIDE_RATIO_LABELS[st]: cells[st]["metrics"]["rmse"] if st in cells else None
                        for st in VALID_STRIDES
                    },
                    "debiased_rmse_by_density": {
                        STRIDE_RATIO_LABELS[st]: cells[st]["metrics"]["debiased_rmse"] if st in cells else None
                        for st in VALID_STRIDES
                    },
                    "drop_12p5_vs_100": drop_12p5,
                    "slope_per_halving": slope,
                }
            )
    return {"present": bool(rows), "rows": rows}


def _flatten_main_matrix_completed_csv(
    payload: dict[str, object],
) -> tuple[list[dict[str, object]], list[str]]:
    rows: list[dict[str, object]] = []
    for r in payload["rows"]:
        m = r["mae_by_density"]
        rows.append(
            {
                "scope": r["scope"],
                "variant": r["variant"],
                "batch_size": r["batch_size"],
                "display_label": r["display_label"],
                "mae_100pct_m": m["100%"]["mean_m"] if m["100%"] else None,
                "mae_50pct_m": m["50%"]["mean_m"] if m["50%"] else None,
                "mae_25pct_m": m["25%"]["mean_m"] if m["25%"] else None,
                "mae_12p5pct_m": m["12.5%"]["mean_m"] if m["12.5%"] else None,
                "drop_12p5_vs_100_m": r["drop_12p5_vs_100"]["mean_m"] if r["drop_12p5_vs_100"] else None,
                "slope_per_halving_m": r["slope_per_halving"]["mean_m"] if r["slope_per_halving"] else None,
            }
        )
    return rows, list(MAIN_MATRIX_COLUMNS)


def build_bs16_vs_bs64_sanity(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    """Compare Topic 09 `100% @ bs=16` vs Topic 02 `100% @ bs=64` across Q1-Q4, SCM_Q1_Q4, and Q5."""
    rows: list[dict[str, object]] = []
    scope_variants: list[tuple[str, tuple[str, ...]]] = [
        ("Q1", TOPIC09_SCM_NETWORKS),
        ("Q2", TOPIC09_SCM_NETWORKS),
        ("Q3", TOPIC09_SCM_NETWORKS),
        ("Q4", TOPIC09_SCM_NETWORKS),
        ("SCM_Q1_Q4", TOPIC09_SCM_NETWORKS),
        ("Q5", TOPIC09_RBD_NETWORKS),
    ]
    for scope, variants in scope_variants:
        for variant in variants:
            c16 = scope_map.get((scope, variant, 1, 16))
            c64 = scope_map.get((scope, variant, 1, 64))
            if c16 is None and c64 is None:
                continue
            delta = (
                _difference_stats(
                    c16["_seed_metrics_km"].get("mae"),
                    c64["_seed_metrics_km"].get("mae"),
                    c16["metrics"]["mae"],
                    c64["metrics"]["mae"],
                )
                if c16 is not None and c64 is not None
                else None
            )
            rel_diff_pct = None
            if delta is not None and c64 is not None:
                base_m = float(c64["metrics"]["mae"]["mean_m"])
                if abs(base_m) > 1e-12:
                    rel_diff_pct = (float(delta["mean_m"]) / base_m) * 100.0
            rows.append(
                {
                    "scope": scope,
                    "variant": variant,
                    "display_label": SANITY_VARIANT_LABELS[variant],
                    "bs16_100pct_mae": c16["metrics"]["mae"] if c16 is not None else None,
                    "bs64_100pct_mae": c64["metrics"]["mae"] if c64 is not None else None,
                    "delta_bs16_minus_bs64": delta,
                    "rel_diff_pct": rel_diff_pct,
                }
            )
    return {"present": bool(rows), "rows": rows}


def _flatten_bs16_vs_bs64_csv(
    payload: dict[str, object],
) -> tuple[list[dict[str, object]], list[str]]:
    rows: list[dict[str, object]] = []
    for r in payload["rows"]:
        b16 = r["bs16_100pct_mae"]
        b64 = r["bs64_100pct_mae"]
        d = r["delta_bs16_minus_bs64"]
        rows.append(
            {
                "scope": r["scope"],
                "variant": r["variant"],
                "display_label": r["display_label"],
                "bs16_n": b16["n"] if b16 else None,
                "bs16_mae_100pct_m": b16["mean_m"] if b16 else None,
                "bs16_mae_100pct_sd_m": b16["sd_m"] if b16 else None,
                "bs64_n": b64["n"] if b64 else None,
                "bs64_mae_100pct_m": b64["mean_m"] if b64 else None,
                "bs64_mae_100pct_sd_m": b64["sd_m"] if b64 else None,
                "delta_bs16_minus_bs64_m": d["mean_m"] if d else None,
                "delta_bs16_minus_bs64_sd_m": d["sd_m"] if d else None,
                "rel_diff_pct": r["rel_diff_pct"],
            }
        )
    return rows, list(BS16_VS_BS64_COLUMNS)


def build_zone_decomposition_summary(
    topic09_scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    """Summarize Near/Mid/Far and overall orthogonal error decomposition for Topic 09 slots."""
    rows: list[dict[str, object]] = []
    for scope in ALL_SCOPES:
        for variant in TOPIC09_SCM_NETWORKS:
            for bs in (16, 64):
                for stride in VALID_STRIDES:
                    cell = topic09_scope_map.get((scope, variant, stride, bs))
                    if cell is None:
                        continue
                    rows.append(
                        {
                            "scope": scope,
                            "variant": variant,
                            "batch_size": bs,
                            "stride": stride,
                            "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                            "n": cell["n"],
                            "overall_mae": cell["metrics"]["mae"],
                            "overall_rmse": cell["metrics"]["rmse"],
                            "overall_debiased_rmse": cell["metrics"]["debiased_rmse"],
                            "overall_bias": cell["metrics"]["bias"],
                            "overall_abs_bias": cell["metrics"]["abs_bias"],
                            "overall_bias_energy_share": cell["ratios"]["bias_energy_share"],
                            "near_mae": cell["metrics"]["near_mae"],
                            "mid_mae": cell["metrics"]["mid_mae"],
                            "far_mae": cell["metrics"]["far_mae"],
                            "near_bias": cell["metrics"]["near_bias"],
                            "mid_bias": cell["metrics"]["mid_bias"],
                            "far_bias": cell["metrics"]["far_bias"],
                            "near_rmse": cell["metrics"]["near_rmse"],
                            "mid_rmse": cell["metrics"]["mid_rmse"],
                            "far_rmse": cell["metrics"]["far_rmse"],
                            "near_debiased_rmse": cell["metrics"]["near_debiased_rmse"],
                            "mid_debiased_rmse": cell["metrics"]["mid_debiased_rmse"],
                            "far_debiased_rmse": cell["metrics"]["far_debiased_rmse"],
                        }
                    )
    return {
        "near_upper_km": NEAR_UPPER_KM,
        "far_lower_km": FAR_LOWER_KM,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Markdown renderers
# ---------------------------------------------------------------------------


def render_main_matrix_completed_markdown(payload: dict[str, object]) -> str:
    lines = [
        "# 专题 09 领域代表性基线全密度 `bs=16` 对齐主矩阵（`mean ± SD`, m）",
        "",
        "> 命名红线：所有神经领域基线均为本文统一跨航段协议适应版本（非原论文预训练 `LD-TL`、21 阵元 `ACA_Author` 或双域迁移 `MTCL-Net`）。",
        "",
        "| Scope | Model | `bs` | 100% MAE | 50% MAE | 25% MAE | 12.5% MAE | Δ(12.5% - 100%) | Slope |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["rows"]:
        m = r["mae_by_density"]
        bs_str = str(r["batch_size"]) if r["batch_size"] is not None else "n/a"
        lines.append(
            f"| {r['scope']} | {r['display_label']} | {bs_str} | "
            f"{format_stat_m(m['100%'])} | {format_stat_m(m['50%'])} | "
            f"{format_stat_m(m['25%'])} | {format_stat_m(m['12.5%'])} | "
            f"{format_stat_m(r['drop_12p5_vs_100'], signed=True)} | "
            f"{format_stat_m(r['slope_per_halving'], signed=True)} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_bs16_vs_bs64_sanity_markdown(payload: dict[str, object]) -> str:
    lines = [
        "# 专题 09 `100% @ bs=16` vs 专题 02 `100% @ bs=64` 批量口径健全性对照",
        "",
        "> 注：本表仅作 `bs=16` 与历史 `review_20261109` (`bs=64`) 在 `100%` 密度下的健全性核查；不做跨批量正式优劣定论。",
        "",
        "| Scope | Variant | `bs=16` 100% MAE (m) | `bs=64` 100% MAE (m) | Δ(`bs=16 - bs=64`, m) | Rel Diff (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in payload["rows"]:
        rel = f"{r['rel_diff_pct']:+.2f}%" if r["rel_diff_pct"] is not None else "—"
        lines.append(
            f"| {r['scope']} | {r['display_label']} | "
            f"{format_stat_m(r['bs16_100pct_mae'])} | {format_stat_m(r['bs64_100pct_mae'])} | "
            f"{format_stat_m(r['delta_bs16_minus_bs64'], signed=True)} | {rel} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_cache_audit_markdown(
    cache_audit: dict[str, object],
    *,
    source_shas: list[str],
) -> str:
    rows = cache_audit["rows"]
    lines = [
        "# 专题 09 缓存审计与既有活体 SCM 缓存零覆盖核验",
        "",
        f"- 审计运行数：`{len(rows)}`；去重源码 SHA256：`{source_shas}`",
        f"- SCM 缓存键与专题 07/08 非 `aca` 活体键严格互斥：`{cache_audit['all_scm_keys_disjoint_from_topic07_08']}`",
        f"- Task 9.2 (Q5 RBD) 全量 `SKIP` 命中 `58e8e1c3...`：`{cache_audit['q5_all_skip_frozen_key']}`",
        "",
        "## 按任务统计",
        "",
        "| Task | Runs | Generated (`PASS`) | Reused (`SKIP`) |",
        "|---|---:|---:|---:|",
    ]
    for task, st in sorted(cache_audit["by_task"].items()):
        lines.append(f"| {task} | {st['runs']} | {st['generated_pass']} | {st['reused_skip']} |")
    lines.extend(
        [
            "",
            "## 逐运行明细",
            "",
            "| Run ID | Task | Quad | Method | Networks | `bs` | Stride | Seed | `data_generation` | Reused | Disjoint vs T07/08 | Cache Key |",
            "|---|---|---|---|---|---:|---:|---:|---|---|---|---|",
        ]
    )
    for r in rows:
        lines.append(
            f"| `{r['run_id']}` | {r['task']} | {r['quadrant']} | {r['method']} | `{r['networks']}` | "
            f"{r['batch_size']} | {r['stride']} | {r['seed']} | {r['data_generation']} | "
            f"{r['dataset_cache_reused']} | {r['disjoint_from_topic07_08_scm']} | `{str(r['method_cache_key'])[:12]}...` |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main orchestrator & CLI
# ---------------------------------------------------------------------------


def summarize_topic09(
    ledger_path: Path,
    *,
    topic02_slots_path: Path | None = DEFAULT_TOPIC02_SLOTS,
    topic08_ledger_path: Path | None = DEFAULT_TOPIC08_LEDGER,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    runs_root: Path | None = None,
    require_single_source_sha256: bool = False,
    expected_source_sha256: str | None = None,
    strict_cache_audit: bool = False,
    allow_partial: bool = False,
    overwrite: bool = False,
) -> dict[str, object]:
    """Run full Topic 09 audit, statistical aggregation, and artifact emission.

    Upstream `ledger_path` is strictly read-only and never modified.
    """
    out = assert_safe_output_dir(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        existing = [name for name in OUTPUT_FILENAMES if (out / name).exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing files in {out}: {existing}")

    if expected_source_sha256 is not None and not HEX64_RE.fullmatch(expected_source_sha256):
        raise ValueError(f"Invalid expected_source_sha256: {expected_source_sha256!r}")

    data_root = (runs_root if runs_root is not None else PROJECT / "output/data").resolve()
    sources: dict[str, dict] = {}
    errors: list[dict[str, object]] = []

    normalized_runs: list[dict[str, object]] = []
    ledger_declared_sha: str | None = None
    verified_slots: list[dict[str, object]] = []
    cache_rows: list[dict[str, object]] = []

    try:
        ledger_raw = read_evidence_json(ledger_path, sources)
        normalized_runs, ledger_declared_sha = normalize_topic09_ledger(
            ledger_raw, allow_partial=allow_partial
        )
        if (
            expected_source_sha256 is not None
            and ledger_declared_sha is not None
            and expected_source_sha256 != ledger_declared_sha
        ):
            raise ValueError(
                f"CLI expected_source_sha256={expected_source_sha256} disagrees with "
                f"ledger topic09_source_sha256={ledger_declared_sha}"
            )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        errors.append({"scope": "ledger", "error": f"{type(exc).__name__}: {exc}"})

    if not errors:
        seen_slot_keys: set[tuple[str, str, int, int, int]] = set()
        for run_spec in normalized_runs:
            try:
                slots, crow = verify_topic09_run(run_spec, data_root, sources)
                for s in slots:
                    if str(s["variant"]) in FORBIDDEN_SLOT_VARIANTS:
                        raise ValueError(f"Reference variant {s['variant']!r} forbidden in slot_metrics")
                    skey = (
                        str(s["quadrant"]),
                        str(s["variant"]),
                        int(s["batch_size"]),
                        int(s["stride"]),
                        int(s["seed"]),
                    )
                    if skey in seen_slot_keys:
                        raise ValueError(f"Duplicate verified Topic 09 slot key: {skey}")
                    seen_slot_keys.add(skey)
                    verified_slots.append(s)
                cache_rows.append(crow)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                errors.append(
                    {
                        "scope": f"run:{run_spec.get('run_id')}",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    observed_shas = sorted({str(r["source_sha256"]) for r in cache_rows})
    effective_expected_sha = expected_source_sha256 or ledger_declared_sha
    if not errors:
        if effective_expected_sha is not None and any(s != effective_expected_sha for s in observed_shas):
            errors.append(
                {
                    "scope": "source_sha256",
                    "error": f"Observed source_sha256 {observed_shas} != expected {effective_expected_sha}",
                }
            )
        if require_single_source_sha256 and len(observed_shas) != 1:
            errors.append(
                {
                    "scope": "source_sha256",
                    "error": f"--require-single-source-sha256 requires exactly 1 SHA, observed {observed_shas}",
                }
            )

    cache_audit_summary: dict[str, object] = {}
    if not errors:
        try:
            cache_audit_summary = audit_topic09_cache(
                cache_rows,
                strict_cache_audit=strict_cache_audit,
                allow_partial=allow_partial,
            )
        except (ValueError, KeyError, TypeError) as exc:
            errors.append({"scope": "cache_audit", "error": f"{type(exc).__name__}: {exc}"})

    if errors:
        fail_summary = {
            "schema_version": 1,
            "status": "FAIL",
            "pack": "base_pack",
            "run_count": len(cache_rows),
            "slot_count": len(verified_slots),
            "errors": errors,
        }
        write_json(out / "summary.json", fail_summary)
        raise ValueError(f"Topic 09 field-baselines audit FAILED: {errors[0]['error']}")

    # Sort Topic 09 slot_metrics & cache_audit rows deterministically
    verified_slots.sort(
        key=lambda r: (
            str(r["task"]),
            str(r["quadrant"]),
            str(r["variant"]),
            int(r["batch_size"]),
            int(r["stride"]),
            int(r["seed"]),
        )
    )
    cache_rows.sort(
        key=lambda r: (
            str(r["task"]),
            str(r["quadrant"]),
            int(r["batch_size"]),
            int(r["stride"]),
            int(r["seed"]),
            str(r["run_id"]),
        )
    )

    # Gather read-only reference rows (kept strictly out of slot_metrics.csv)
    ref_topic08 = load_topic08_reference_rows(topic08_ledger_path)
    ref_topic02 = load_topic02_reference_rows(topic02_slots_path)
    ref_bartlett = load_bartlett_reference_rows(data_root)
    reference_rows = [*ref_topic08, *ref_topic02, *ref_bartlett]
    reference_rows.sort(
        key=lambda r: (
            str(r["reference_source"]),
            str(r["quadrant"]),
            str(r["variant"]),
            0 if r["batch_size"] is None else int(r["batch_size"]),
            int(r["stride"]),
            int(r["seed"]),
        )
    )

    # Build combined scope map for main matrix & bs16-vs-bs64 sanity (Topic 09 + read-only references)
    combined_for_tables = [*verified_slots, *reference_rows]
    combined_scope_map = build_topic09_scope_map(combined_for_tables)
    topic09_only_scope_map = build_topic09_scope_map(verified_slots)

    main_matrix = build_main_matrix_completed(combined_scope_map)
    bs_sanity = build_bs16_vs_bs64_sanity(combined_scope_map)
    zone_decomp = build_zone_decomposition_summary(topic09_only_scope_map)

    main_csv_rows, main_csv_cols = _flatten_main_matrix_completed_csv(main_matrix)
    sanity_csv_rows, sanity_csv_cols = _flatten_bs16_vs_bs64_csv(bs_sanity)

    # Write deliverables (NEVER touches ledger.json!)
    write_csv(out / "slot_metrics.csv", verified_slots, SLOT_METRICS_COLUMNS)
    write_csv(out / "reference_rows.csv", reference_rows, REFERENCE_ROW_COLUMNS)
    write_csv(out / "main_matrix_completed.csv", main_csv_rows, main_csv_cols)
    (out / "main_matrix_completed.md").write_text(
        render_main_matrix_completed_markdown(main_matrix), encoding="utf-8"
    )
    write_csv(out / "bs16_vs_bs64_sanity.csv", sanity_csv_rows, sanity_csv_cols)
    (out / "bs16_vs_bs64_sanity.md").write_text(
        render_bs16_vs_bs64_sanity_markdown(bs_sanity), encoding="utf-8"
    )
    write_csv(out / "cache_audit.csv", cache_rows, CACHE_AUDIT_COLUMNS)
    (out / "cache_audit.md").write_text(
        render_cache_audit_markdown(cache_audit_summary, source_shas=observed_shas),
        encoding="utf-8",
    )

    task_run_counts: dict[str, int] = defaultdict(int)
    for crow in cache_rows:
        task_run_counts[str(crow["task"])] += 1
    task_slot_counts: dict[str, int] = defaultdict(int)
    for srow in verified_slots:
        task_slot_counts[str(srow["task"])] += 1

    summary_payload = {
        "schema_version": 1,
        "status": "PASS",
        "pack": "base_pack",
        "allow_partial": allow_partial,
        "strict_cache_audit": strict_cache_audit,
        "topic09_source_sha256": observed_shas[0] if len(observed_shas) == 1 else observed_shas,
        "unique_source_sha256s": observed_shas,
        "run_count": len(cache_rows),
        "slot_count": len(verified_slots),
        "task_run_counts": dict(sorted(task_run_counts.items())),
        "task_slot_counts": dict(sorted(task_slot_counts.items())),
        "reference_row_count": len(reference_rows),
        "reference_sources": {
            "topic08_slot_metrics": len(ref_topic08),
            "topic02_final59": len(ref_topic02),
            "verified_bartlett_mfp": len(ref_bartlett),
        },
        "cache_audit_summary": cache_audit_summary,
        "main_matrix_completed": main_matrix,
        "bs16_vs_bs64_sanity": bs_sanity,
        "zone_decomposition": zone_decomp,
        "errors": [],
    }
    write_json(out / "summary.json", summary_payload)
    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Audit Topic 09 field-baseline cross-density runs and emit standardized deliverables."
    )
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--topic02-slots", type=Path, default=DEFAULT_TOPIC02_SLOTS)
    p.add_argument("--topic08-ledger", type=Path, default=DEFAULT_TOPIC08_LEDGER)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--runs-root", type=Path, default=None)
    p.add_argument("--build-ledger-from-dispatch", type=Path, default=None)
    p.add_argument("--require-single-source-sha256", action="store_true")
    p.add_argument("--expected-source-sha256", default=None)
    p.add_argument("--strict-cache-audit", action="store_true")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.build_ledger_from_dispatch is not None:
        build_ledger_from_dispatch_state(args.build_ledger_from_dispatch, args.ledger)
    result = summarize_topic09(
        args.ledger,
        topic02_slots_path=args.topic02_slots,
        topic08_ledger_path=args.topic08_ledger,
        output_dir=args.output_dir,
        runs_root=args.runs_root,
        require_single_source_sha256=args.require_single_source_sha256,
        expected_source_sha256=args.expected_source_sha256,
        strict_cache_audit=args.strict_cache_audit,
        allow_partial=args.allow_partial,
        overwrite=args.overwrite,
    )
    print(
        f"PASS: Topic 09 audited {result['run_count']} runs / {result['slot_count']} slots "
        f"(refs={result['reference_row_count']}, sha={result['topic09_source_sha256']}) -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
