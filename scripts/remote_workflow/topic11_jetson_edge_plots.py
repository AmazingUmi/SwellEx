"""Generate 300-DPI Topic 11 Jetson Orin NX edge-deployment diagnostic figures.

Reads audited deliverables from ``--summary-dir`` (default
``output/data/topic11-jetson-edge-summary/``) and optional raw artifacts from
``--raw-dir`` (default ``<summary-dir>/raw``), plus the three read-only
historical Q3 12.5% MAE reference tables specified in
``doc/topic11-task-spec.md §4.3``:
- ``output/data/topic08-supplemental-summary/main_matrix_completed.csv``
- ``output/data/topic09-field-baselines-summary/main_matrix_completed.csv``
- ``output/data/topic10-complete-sparse-summary/aggregated_metrics.csv``

Outputs three verified 300-DPI PNG figures to ``--output-dir`` (default
``output/figure/topic11-r2-review/``, isolated from formal report figures):
1. ``topic11-edge-pareto-accuracy-latency-footprint.png``
2. ``topic11-cpk-latency-power-breakdown.png``
3. ``topic11-fidelity-and-thermal-stability.png``

Engineering & scientific-integrity invariants:
- 100% pure Python 3.10+ stdlib at top level, during ``--help``, and inside all
  ``load_*`` / ``build_*`` / ``compute_*`` / ``prepare_*`` helpers (never
  imports ``matplotlib``, ``numpy``, ``scipy``, ``torch``, or ``h5py`` until
  rendering).
- Enforces the ``summary.json`` gate status (including R2 4-field signoff
  ``r1_strict_original_spec_status``) unless ``--allow-failed-diagnostic`` or
  ``--allow-review-render`` is explicitly passed (stamping a review/FAIL banner).
- Enforces unique 1-row matches for all 10 verified historical Q3 12.5% MAE
  entries, strictly rejects cross-protocol (Q1) contamination, enforces
  authoritative proxy exclusion even if ``is_proxy=False`` is supplied, tracks
  repeatability ``cv``/``cv_passed``, separates 2D and 3D Pareto frontiers, and
  exposes both all-measured and comparable CV-passing frontiers.
- Never plots fake ``0 W`` bars for unmeasured or skipped-overrun 1 Hz power
  combinations (explicitly omits unmeasured entries and annotates skipped 1 Hz
  overrun combos with ``"N/A (overrun)"``), formats signed deltas without
  ``+-`` or ``-0.00``, and preserves solid/translucent idle-baseline semantics
  even when 1 Hz power <= idle baseline.
- Never emits unverified ``"Pure FP16"`` claims; uses factual requested
  precision + mixed I/O + opaque Myelin disclosure, real monotonic elapsed
  timestamps preserving inter-phase gaps, and linear inclusive R7 quantiles.
- Verifies every rendered PNG exists, is non-empty, and embeds 300-DPI ``pHYs``
  metadata using pure stdlib ``struct``.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path
import statistics
import struct
import sys
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY_DIR = PROJECT / "output" / "data" / "topic11-jetson-edge-summary"
DEFAULT_OUTPUT_DIR = PROJECT / "output" / "figure" / "topic11-r2-review"
CV_MAX_STRICT_LT = 0.10
DEFAULT_TOPIC08_CSV = (
    PROJECT / "output" / "data" / "topic08-supplemental-summary" / "main_matrix_completed.csv"
)
DEFAULT_TOPIC09_CSV = (
    PROJECT / "output" / "data" / "topic09-field-baselines-summary" / "main_matrix_completed.csv"
)
DEFAULT_TOPIC10_CSV = (
    PROJECT / "output" / "data" / "topic10-complete-sparse-summary" / "aggregated_metrics.csv"
)

FIGURE_FILENAMES: tuple[str, str, str] = (
    "topic11-edge-pareto-accuracy-latency-footprint.png",
    "topic11-cpk-latency-power-breakdown.png",
    "topic11-fidelity-and-thermal-stability.png",
)

ALLOWED_GATE_STATUSES: frozenset[str] = frozenset(
    {"PASS", "PENDING_CLOSING_GATE", "PROVISIONAL_PASS"}
)

PROTECTED_OUTPUT_DIRS: tuple[str, ...] = (
    "topic02-review-20261109",
    "topic02-full-methods-20261109",
    "topic03-ablation-20261110",
    "topic04-audio-20261110",
    "topic05-waveguide-proto-summary",
    "topic06-bridge-sota-summary",
    "topic07-full-matrix-summary",
    "topic08-supplemental-summary",
    "topic09-field-baselines-summary",
    "topic10-complete-sparse-summary",
)

REALTIME_DEADLINE_MS = 1000.0
TRT_ACCEL_DELTA_MAE_THRESHOLD_M = 0.50
FP32_DELTA_MAE_THRESHOLD_M = 0.05
STEADY_STATE_START_S = 15.0
STEADY_STATE_END_S = 60.0
COOLDOWN_DELTA_C = 3.0
WINDOW_COUNT = 700
MIB_BYTES = 1024.0 * 1024.0

# Colorblind-safe Okabe-Ito publication palette (aligned with Topic 10 plots)
COLOR_BLUE = "#0072B2"
COLOR_AMBER = "#E69F00"
COLOR_PURPLE = "#CC79A7"
COLOR_VERMILION = "#D55E00"
COLOR_TEAL = "#009E73"
COLOR_SKY = "#56B4E9"
COLOR_SLATE = "#4D5B6B"
COLOR_DARK_GRAY = "#5E5E5E"
COLOR_ALERT_RED = "#B2182B"
COLOR_NAVY = "#1F4E79"
COLOR_OLIVE = "#7A8B2E"

# Exact Q3 12.5% Pareto method classification & config mapping (topic11-task-spec.md §4.3)
PARETO_METHOD_SPECS: tuple[dict[str, Any], ...] = (
    {
        "method": "CPK-Net",
        "short_label": "CPK-Net",
        "config_id": "cpk_Q3_sparse",
        "protocol": "Q3",
        "density": "12.5%",
        "point_class": "direct_sparse",
        "is_proxy": False,
        "mae_type": "3-seed mean",
        "color": COLOR_BLUE,
    },
    {
        "method": "CPK-Base",
        "short_label": "CPK-Base",
        "config_id": "base_Q3_sparse",
        "protocol": "Q3",
        "density": "12.5%",
        "point_class": "direct_sparse",
        "is_proxy": False,
        "mae_type": "3-seed mean",
        "color": COLOR_SKY,
    },
    {
        "method": "GRNN (blocked)",
        "short_label": "GRNN",
        "config_id": "grnn_Q3_sparse",
        "protocol": "Q3",
        "density": "12.5%",
        "point_class": "direct_sparse",
        "is_proxy": False,
        "mae_type": "deterministic",
        "color": COLOR_OLIVE,
    },
    {
        "method": "Bartlett MFP",
        "short_label": "Bartlett MFP",
        "config_id": "bartlett_Q3_fixed",
        "protocol": "Q3",
        "density": "independent",
        "point_class": "density_independent",
        "is_proxy": False,
        "mae_type": "deterministic",
        "color": COLOR_DARK_GRAY,
    },
    {
        "method": "Freq. Conformer (LD)",
        "short_label": "Freq. Conf. (LD)",
        "config_id": "freq_Q3_full",
        "protocol": "Q3",
        "density": "100%",
        "point_class": "isomorphic_proxy",
        "is_proxy": True,
        "mae_type": "3-seed mean",
        "color": COLOR_SLATE,
    },
    {
        "method": "ACA-Net (21-el)",
        "short_label": "ACA-Net (21-el)",
        "config_id": "aca_Q3_full",
        "protocol": "Q3",
        "density": "100%",
        "point_class": "isomorphic_proxy",
        "is_proxy": True,
        "mae_type": "3-seed mean",
        "color": COLOR_AMBER,
    },
    {
        "method": "LD-1D-CNN (FT)",
        "short_label": "LD-1D-CNN (FT)",
        "config_id": "ld_Q3_full",
        "protocol": "Q3",
        "density": "100%",
        "point_class": "isomorphic_proxy",
        "is_proxy": True,
        "mae_type": "3-seed mean",
        "color": COLOR_PURPLE,
    },
    {
        "method": "MTCL-Net (FT)",
        "short_label": "MTCL-Net (FT)",
        "config_id": "mtcl_ft_Q3_full",
        "protocol": "Q3",
        "density": "100%",
        "point_class": "isomorphic_proxy",
        "is_proxy": True,
        "mae_type": "3-seed mean",
        "color": COLOR_VERMILION,
    },
    {
        "method": "MTCL-Net (1-dom.)",
        "short_label": "MTCL (1-dom.)",
        "config_id": "mtcl_1dom_Q3_full",
        "protocol": "Q3",
        "density": "100%",
        "point_class": "isomorphic_proxy",
        "is_proxy": True,
        "mae_type": "3-seed mean",
        "color": COLOR_NAVY,
    },
    {
        "method": "Niu-FNN",
        "short_label": "Niu-FNN",
        "config_id": "niu_Q3_full",
        "protocol": "Q3",
        "density": "100%",
        "point_class": "isomorphic_proxy",
        "is_proxy": True,
        "mae_type": "3-seed mean",
        "color": COLOR_TEAL,
    },
)

PARETO_BY_METHOD: dict[str, dict[str, Any]] = {s["method"]: s for s in PARETO_METHOD_SPECS}
PARETO_BY_CONFIG: dict[str, dict[str, Any]] = {s["config_id"]: s for s in PARETO_METHOD_SPECS}

PROTOTYPE_CONFIG_PREFIXES: tuple[str, ...] = ("cpk_", "base_")
NON_TRT_CONFIG_PREFIXES: tuple[str, ...] = ("grnn_", "bartlett_")

# Canonical 24 neural configs (trt=1 in doc/topic11-asset-plan.csv)
NEURAL_24_CONFIG_ORDER: tuple[tuple[str, str], ...] = (
    ("cpk_Q3_sparse", "CPK-Net Q3 12.5%"),
    ("cpk_Q3_full", "CPK-Net Q3 100%"),
    ("cpk_Q1_sparse", "CPK-Net Q1 12.5%"),
    ("cpk_Q1_full", "CPK-Net Q1 100%"),
    ("base_Q3_sparse", "CPK-Base Q3 12.5%"),
    ("base_Q3_full", "CPK-Base Q3 100%"),
    ("base_Q1_sparse", "CPK-Base Q1 12.5%"),
    ("base_Q1_full", "CPK-Base Q1 100%"),
    ("freq_Q3_full", "Freq. Conf. (LD) Q3"),
    ("freq_Q1_full", "Freq. Conf. (LD) Q1"),
    ("aca_Q3_sparse", "ACA-Net (21-el) Q3 12.5%"),
    ("aca_Q3_full", "ACA-Net (21-el) Q3 100%"),
    ("aca_Q1_sparse", "ACA-Net (21-el) Q1 12.5%"),
    ("aca_Q1_full", "ACA-Net (21-el) Q1 100%"),
    ("ld_Q3_sparse", "LD-1D-CNN (FT) Q3 12.5%"),
    ("ld_Q3_full", "LD-1D-CNN (FT) Q3 100%"),
    ("ld_Q1_sparse", "LD-1D-CNN (FT) Q1 12.5%"),
    ("ld_Q1_full", "LD-1D-CNN (FT) Q1 100%"),
    ("mtcl_ft_Q3_full", "MTCL-Net (FT) Q3"),
    ("mtcl_ft_Q1_full", "MTCL-Net (FT) Q1"),
    ("mtcl_1dom_Q3_full", "MTCL (1-dom.) Q3"),
    ("mtcl_1dom_Q1_full", "MTCL (1-dom.) Q1"),
    ("niu_Q3_full", "Niu-FNN Q3"),
    ("niu_Q1_full", "Niu-FNN Q1"),
)

# Canonical 15 power/breakdown representative configs (13 Q3 + 2 Q1 CPK-Net)
BREAKDOWN_CONFIG_ORDER: tuple[tuple[str, str], ...] = (
    ("cpk_Q3_sparse", "CPK-Net Q3 12.5%"),
    ("cpk_Q3_full", "CPK-Net Q3 100%"),
    ("cpk_Q1_sparse", "CPK-Net Q1 12.5%"),
    ("cpk_Q1_full", "CPK-Net Q1 100%"),
    ("base_Q3_sparse", "CPK-Base Q3 12.5%"),
    ("base_Q3_full", "CPK-Base Q3 100%"),
    ("freq_Q3_full", "Freq. Conf. (LD) Q3"),
    ("mtcl_1dom_Q3_full", "MTCL (1-dom.) Q3"),
    ("mtcl_ft_Q3_full", "MTCL-Net (FT) Q3"),
    ("niu_Q3_full", "Niu-FNN Q3"),
    ("ld_Q3_full", "LD-1D-CNN (FT) Q3"),
    ("aca_Q3_full", "ACA-Net (21-el) Q3"),
    ("grnn_Q3_sparse", "GRNN Q3 12.5%"),
    ("grnn_Q3_full", "GRNN Q3 100%"),
    ("bartlett_Q3_fixed", "Bartlett MFP Q3"),
)
BREAKDOWN_LABEL_MAP: dict[str, str] = dict(BREAKDOWN_CONFIG_ORDER)
NEURAL_24_LABEL_MAP: dict[str, str] = dict(NEURAL_24_CONFIG_ORDER)


# ---------------------------------------------------------------------------
# Pure-stdlib utility helpers
# ---------------------------------------------------------------------------


def _assert_not_protected_output_dir(path: Path | str, project_root: Path = PROJECT) -> None:
    """Reject writing into any of the 10 protected historical summary directories."""
    target = Path(path).resolve()
    output_data = (Path(project_root) / "output" / "data").resolve()
    for name in PROTECTED_OUTPUT_DIRS:
        protected = (output_data / name).resolve()
        if target == protected or protected in target.parents:
            raise PermissionError(
                f"Refusing to write inside protected historical directory: {protected}"
            )


def _read_csv_rows(path: Path | str) -> list[dict[str, str]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Required CSV file not found: {p}")
    with p.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _parse_optional_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip()
    if not text or text.lower() in {"none", "null", "n/a", "na", "nan", "inf", "-inf", "—", "-"}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _parse_optional_int(raw: Any) -> int | None:
    val = _parse_optional_float(raw)
    if val is None:
        return None
    return int(round(val))


def _parse_optional_bool(raw: Any) -> bool | None:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text or text in {"none", "null", "n/a", "na"}:
        return None
    if text in {"1", "true", "yes", "y", "t", "pass", "passed"}:
        return True
    if text in {"0", "false", "no", "n", "f", "fail", "failed"}:
        return False
    return None


def _first_str(row: dict[str, Any], keys: tuple[str, ...], default: str = "") -> str:
    for key in keys:
        if key in row and row[key] is not None:
            text = str(row[key]).strip()
            if text:
                return text
    return default


def _first_float(row: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        if key in row:
            val = _parse_optional_float(row[key])
            if val is not None:
                return val
    return None


def _first_int(row: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        if key in row:
            val = _parse_optional_int(row[key])
            if val is not None:
                return val
    return None


def _first_bool(row: dict[str, Any], keys: tuple[str, ...]) -> bool | None:
    for key in keys:
        if key in row:
            val = _parse_optional_bool(row[key])
            if val is not None:
                return val
    return None


def _infer_protocol(config_id: str, explicit_protocol: str = "") -> str:
    proto = explicit_protocol.strip().upper()
    if proto in {"Q1", "Q2", "Q3", "Q4", "Q5"}:
        return proto
    if "_Q1_" in config_id or config_id.endswith("_Q1"):
        return "Q1"
    if "_Q3_" in config_id or config_id.endswith("_Q3"):
        return "Q3"
    if "_Q2_" in config_id:
        return "Q2"
    if "_Q4_" in config_id:
        return "Q4"
    return proto


def _canonical_backend(raw: str) -> str:
    low = raw.strip().lower()
    mapping = {
        "cpu1": "cpu1",
        "cpu_1t": "cpu1",
        "arm_cpu_1t": "cpu1",
        "cpu4": "cpu4",
        "cpu_4t": "cpu4",
        "arm_cpu_4t": "cpu4",
        "cpu_fp32": "cpu4",
        "cpu": "cpu4",
        "pytorch_cpu_fp32": "cpu4",
        "gpu_native": "gpu_native",
        "gpu_native_fp32": "gpu_native",
        "pytorch_gpu_native": "gpu_native",
        "pytorch_gpu_fp32": "gpu_native",
        "gpu_fp32": "gpu_native",
        "gpu_static": "gpu_static",
        "gpu_static_fp32": "gpu_static",
        "pytorch_gpu_static": "gpu_static",
        "trt_fp32": "trt_fp32",
        "tensorrt_fp32": "trt_fp32",
        "trt_fp16_probe": "trt_fp16_probe",
        "trt_fp16": "trt_fp16_probe",
        "fp16_probe": "trt_fp16_probe",
        "trt_accel": "trt_accel",
        "trt_final": "trt_accel",
        "trt_final_accel": "trt_accel",
        "tensorrt_accel": "trt_accel",
    }
    return mapping.get(low, low)


def _canonical_fidelity_backend(raw: str) -> str:
    """Canonical backend for fidelity display (preserves cpu_fp32 distinct from cpu4)."""
    low = raw.strip().lower()
    if low in {"cpu_fp32", "cpu", "pytorch_cpu_fp32"}:
        return "cpu_fp32"
    return _canonical_backend(low)


def _quantile_linear_r7(values: list[float], q: float) -> float:
    """Pure-stdlib linear inclusive quantile (R7, matching NumPy/SciPy default)."""
    if not values:
        raise ValueError("Cannot compute quantile of empty sequence")
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"Quantile q must be in [0, 1], got {q!r}")
    s = sorted(values)
    n = len(s)
    if n == 1:
        return float(s[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


def _exact_cv_check(
    values: list[float],
    *,
    threshold_str: str = "0.10",
) -> tuple[float | None, bool | None]:
    """Compute sample CV (ddof=1) and exact Decimal `< threshold` check (matches auditor CHK-CV-STRICT)."""
    finite = [v for v in values if math.isfinite(v)]
    if len(finite) < 2:
        return None, None
    mean_v = math.fsum(finite) / len(finite)
    if mean_v <= 0.0:
        return None, False
    sd_v = statistics.stdev(finite)
    cv_float = sd_v / mean_v
    with localcontext() as ctx:
        ctx.prec = 50
        dvals = [Decimal(repr(v)) for v in finite]
        n = Decimal(len(dvals))
        s = sum(dvals)
        if s <= 0:
            return cv_float, False
        t = Decimal(threshold_str)
        sum_sq = sum(x * x for x in dvals)
        lhs = n * (n * sum_sq - s * s)
        rhs = (n - Decimal(1)) * t * t * s * s
        strictly_lt = bool(lhs < rhs)
    return cv_float, strictly_lt


def _format_signed_delta(val: float, decimals: int = 2) -> str:
    """Format a signed delta cleanly without '+-' or '-0.00' (M-BLK-09)."""
    if not math.isfinite(val):
        return "n/a"
    half_step = 0.5 * (10.0 ** (-decimals))
    norm = 0.0 if abs(val) < half_step else float(val)
    return f"{norm:+.{decimals}f}"


def _canonical_mode(raw: str) -> str:
    up = raw.strip().upper().replace(" ", "")
    if up in {"15W", "MODE2", "2"}:
        return "15W"
    if up in {"10W", "MODE1", "1"}:
        return "10W"
    return up


def _filter_non_duplicate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prefer per-round rows when both per-round and pre-aggregated rows coexist."""
    per_round: list[dict[str, Any]] = []
    summary_only: list[dict[str, Any]] = []
    for row in rows:
        row_type = _first_str(row, ("row_type", "record_type", "level")).lower()
        rnd_str = _first_str(row, ("round", "rnd")).lower()
        if row_type in {"summary", "aggregate", "aggregated", "mean", "mode_summary"} or rnd_str in {
            "all",
            "summary",
            "mean",
        }:
            summary_only.append(row)
        elif rnd_str in {"1", "2", "3"}:
            per_round.append(row)
        else:
            summary_only.append(row)
    return per_round if per_round else summary_only


def _mean_safe(values: list[float]) -> float | None:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return None
    return math.fsum(finite) / len(finite)


def _sd_safe(values: list[float]) -> float | None:
    finite = [v for v in values if math.isfinite(v)]
    if len(finite) < 2:
        return 0.0 if len(finite) == 1 else None
    return statistics.stdev(finite)


def _is_fidelity_failed(row: dict[str, Any]) -> bool:
    status = _first_str(row, ("status", "fidelity_status", "verdict", "result")).upper()
    if status in {"FAIL", "FAILED", "ERROR", "BUILD_FAILED", "NONFINITE", "INVALID"}:
        return True
    passed = _first_bool(row, ("passed", "fidelity_pass", "pass", "ok"))
    if passed is False:
        return True
    return False


def _build_fidelity_fail_set(fidelity_rows: list[dict[str, Any]] | None) -> set[tuple[str, str]]:
    """Return set of (config_id, canonical_backend) pairs that failed formal fidelity.

    Explicitly maps fidelity CSV backend identifiers (`cpu_fp32`, `gpu_static_fp32`,
    `gpu_native_fp32`, `trt_fp32`, `trt_accel`) onto all affected runtime backends
    (`cpu_fp32` -> both `cpu1` and `cpu4`; F13c / M-BLK-08).
    """
    failed: set[tuple[str, str]] = set()
    if not fidelity_rows:
        return failed
    for row in fidelity_rows:
        cid = _first_str(row, ("config_id",))
        raw_bk = _first_str(row, ("backend", "runtime_backend", "engine_backend")).strip().lower()
        backend = _canonical_backend(raw_bk)
        role = _first_str(row, ("role", "path_kind", "stage")).lower()
        if not cid or not backend:
            continue
        # Do not disqualify trt_accel due to a separate probe-only failure row
        is_formal = _first_bool(row, ("is_formal",))
        if role == "probe" or backend == "trt_fp16_probe" or is_formal is False:
            continue
        if _is_fidelity_failed(row):
            failed.add((cid, backend))
            if raw_bk in {"cpu_fp32", "cpu", "pytorch_cpu_fp32"}:
                failed.add((cid, "cpu1"))
                failed.add((cid, "cpu4"))
                failed.add((cid, "cpu_fp32"))
            elif raw_bk in {"gpu_static_fp32", "gpu_static"}:
                failed.add((cid, "gpu_static"))
            elif raw_bk in {"gpu_native_fp32", "gpu_native"}:
                failed.add((cid, "gpu_native"))
    return failed


def _extract_footprint_mib(row: dict[str, Any]) -> float | None:
    mib = _first_float(
        row,
        (
            "fp32_active_deploy_mib",
            "active_deploy_mib",
            "deploy_footprint_mib",
            "fp32_deploy_mib",
            "footprint_mib",
            "active_footprint_mib",
        ),
    )
    if mib is not None and mib > 0.0:
        return mib
    nbytes = _first_float(row, ("fp32_active_deploy_bytes", "active_deploy_bytes", "deploy_bytes"))
    if nbytes is not None and nbytes > 0.0:
        return nbytes / MIB_BYTES
    # Fallback reconstruction matching export_wrappers.py (active params + buffers + proto + ref lib)
    parts = [
        _first_float(row, ("active_param_bytes_fp32",)) or 0.0,
        _first_float(row, ("persistent_buffer_bytes",)) or 0.0,
        _first_float(row, ("active_prototype_bytes",)) or 0.0,
        _first_float(row, ("reference_library_bytes",)) or 0.0,
    ]
    total_bytes = math.fsum(parts)
    if total_bytes > 0.0:
        return total_bytes / MIB_BYTES
    return None


def _bubble_size_pt2(footprint_mib: float) -> float:
    """Deterministic bubble area (pt^2) proportional to FP32 footprint (MiB).

    Uses exact linear area ``4.5 * MiB`` above 6 MiB and a minimum legible
    glyph area of ``27 pt^2`` for sub-6 MiB models (explicitly noted in legend).
    """
    if not math.isfinite(footprint_mib) or footprint_mib <= 0.0:
        return 27.0
    return max(27.0, 4.5 * footprint_mib)


# ---------------------------------------------------------------------------
# Gate validation & PNG 300-DPI metadata verifier (100% pure stdlib)
# ---------------------------------------------------------------------------


def validate_summary_gate(
    summary_or_path: dict[str, Any] | Path | str,
    *,
    allow_failed_diagnostic: bool = False,
    allow_review_render: bool = False,
) -> dict[str, Any]:
    """Validate summary.json status gate (including R2 4-field signoff) before rendering figures."""
    if isinstance(summary_or_path, dict):
        data = dict(summary_or_path)
    else:
        p = Path(summary_or_path)
        if p.is_dir():
            p = p / "summary.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing audited summary.json: {p}")
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"summary.json must be a JSON object, got {type(loaded).__name__}")
        data = dict(loaded)

    status = str(data.get("status", "")).strip()
    r1_strict = str(data.get("r1_strict_original_spec_status", "")).strip()
    r2_eng = str(data.get("r2_engineering_status", "")).strip()
    r2_scope = str(data.get("r2_frozen_scope_status", "")).strip()
    paper_elig = str(data.get("paper_eligibility", "")).strip()

    r1_is_fail = (status == "FAIL") or (r1_strict == "FAIL")
    if status in ALLOWED_GATE_STATUSES and not r1_is_fail:
        data["_diagnostic_override"] = False
        data["_review_banner"] = None
        return data
    if allow_failed_diagnostic or allow_review_render:
        data["_diagnostic_override"] = True
        banner_parts = [f"REVIEW RENDER — R1 strict: {r1_strict or status or 'FAIL'}"]
        if r2_eng:
            banner_parts.append(f"R2 eng: {r2_eng}")
        if r2_scope:
            banner_parts.append(f"R2 scope: {r2_scope}")
        if paper_elig:
            banner_parts.append(f"Paper: {paper_elig}")
        data["_review_banner"] = " | ".join(banner_parts) + " (NOT approved for publication)"
        return data
    raise ValueError(
        f"Refusing to render figures: summary.json status={status!r}, "
        f"r1_strict_original_spec_status={r1_strict!r} not in {sorted(ALLOWED_GATE_STATUSES)} "
        "(pass --allow-review-render or --allow-failed-diagnostic to render with review banner)"
    )


def verify_png_dpi(path: Path | str, *, expected_dpi: int = 300, tol_dpi: float = 1.5) -> dict[str, Any]:
    """Verify via pure-stdlib PNG chunk parsing that a PNG exists, is non-empty, and embeds expected DPI."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Rendered PNG missing: {p}")
    size_bytes = p.stat().st_size
    if size_bytes <= 0:
        raise ValueError(f"Rendered PNG is empty: {p}")

    width = 0
    height = 0
    dpi_x: float | None = None
    dpi_y: float | None = None

    with p.open("rb") as handle:
        sig = handle.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Invalid PNG signature in {p}: {sig!r}")
        while True:
            hdr = handle.read(8)
            if len(hdr) < 8:
                break
            chunk_len, chunk_type = struct.unpack(">I4s", hdr)
            chunk_data = handle.read(chunk_len)
            crc = handle.read(4)
            if len(chunk_data) != chunk_len or len(crc) != 4:
                raise ValueError(f"Truncated PNG chunk {chunk_type!r} in {p}")
            if chunk_type == b"IHDR" and chunk_len >= 8:
                width, height = struct.unpack(">II", chunk_data[:8])
            elif chunk_type == b"pHYs" and chunk_len == 9:
                ppu_x, ppu_y, unit = struct.unpack(">IIB", chunk_data)
                if unit == 1:
                    dpi_x = ppu_x * 0.0254
                    dpi_y = ppu_y * 0.0254
            elif chunk_type == b"IEND":
                break

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid PNG dimensions ({width}x{height}) in {p}")
    if dpi_x is None or dpi_y is None:
        raise ValueError(f"Missing meter-unit pHYs DPI metadata chunk in {p}")
    if abs(dpi_x - expected_dpi) > tol_dpi or abs(dpi_y - expected_dpi) > tol_dpi:
        raise ValueError(
            f"PNG DPI mismatch in {p}: embedded ({dpi_x:.2f}, {dpi_y:.2f}) != expected {expected_dpi}"
        )
    return {
        "path": str(p),
        "size_bytes": size_bytes,
        "width": width,
        "height": height,
        "dpi_x": round(dpi_x, 2),
        "dpi_y": round(dpi_y, 2),
    }


# ---------------------------------------------------------------------------
# Pure-stdlib data preparation helpers (unit-testable without matplotlib)
# ---------------------------------------------------------------------------


def load_q3_sparse_historical_mae(
    topic08_csv: Path | str = DEFAULT_TOPIC08_CSV,
    topic09_csv: Path | str = DEFAULT_TOPIC09_CSV,
    topic10_csv: Path | str = DEFAULT_TOPIC10_CSV,
) -> dict[str, dict[str, Any]]:
    """Load verified historical Q3 12.5% MAE for all 10 methods (unique 1-row match).

    Strictly implements the exact source table in ``doc/topic11-task-spec.md §4.3``:
    - Topic 08 ``main_matrix_completed.csv``:
        ``scope=Q3, batch_size=16, variant=wo_bc_backbone`` -> ``mae_12p5pct_m`` (CPK-Base)
        ``scope=Q3, batch_size=16, variant=complex_FreqConformer_LD`` -> ``mae_12p5pct_m``
    - Topic 09 ``main_matrix_completed.csv``:
        ``scope=Q3, batch_size=16, variant=MTCL_Paper`` -> ``mae_12p5pct_m`` (MTCL 1-dom.)
        ``scope=Q3, batch_size=16, variant=NiuFNN`` -> ``mae_12p5pct_m``
        ``scope=Q3, batch_size="", variant=GRNN_periodic_blocked`` -> ``mae_12p5pct_m``
        ``scope=Q3, batch_size="", variant=Bartlett_MFP`` -> ``mae_100pct_m`` (density-indep.)
    - Topic 10 ``aggregated_metrics.csv``:
        ``scope=Q3, stride=8, density_label=12.5%, n_seeds=3`` for
        ``CPK-Net``, ``ACA_Author``, ``LD_Paper``, ``MTCL_Paper`` -> ``mae_mean_m``
    """
    t08_path = Path(topic08_csv)
    t09_path = Path(topic09_csv)
    t10_path = Path(topic10_csv)

    t08_rows = _read_csv_rows(t08_path)
    t09_rows = _read_csv_rows(t09_path)
    t10_rows = _read_csv_rows(t10_path)

    def _select_unique(
        rows: list[dict[str, str]],
        predicate: Any,
        *,
        method: str,
        csv_path: Path,
        mae_col: str,
        sd_col: str | None = None,
        require_blank_col: str | None = None,
        source_tag: str,
    ) -> dict[str, Any]:
        matches = [r for r in rows if predicate(r)]
        if len(matches) != 1:
            raise ValueError(
                f"Expected unique 1-row Q3 match for {method!r} in {csv_path}, found {len(matches)}"
            )
        row = matches[0]
        if row.get("scope", "").strip() != "Q3":
            raise ValueError(f"Cross-protocol violation for {method!r}: scope={row.get('scope')!r}")
        if require_blank_col is not None and row.get(require_blank_col, "").strip():
            raise ValueError(
                f"Expected blank {require_blank_col!r} for density-independent {method!r} in {csv_path}, "
                f"got {row.get(require_blank_col)!r}"
            )
        mae_val = _parse_optional_float(row.get(mae_col))
        if mae_val is None or mae_val <= 0.0:
            raise ValueError(
                f"Missing or invalid {mae_col!r} for {method!r} in {csv_path}: {row.get(mae_col)!r}"
            )
        sd_val = _parse_optional_float(row.get(sd_col)) if sd_col else None
        spec = PARETO_BY_METHOD[method]
        return {
            "method": method,
            "protocol": "Q3",
            "config_id": spec["config_id"],
            "point_class": spec["point_class"],
            "is_proxy": bool(spec["is_proxy"]),
            "mae_m": mae_val,
            "mae_sd_m": sd_val,
            "mae_type": spec["mae_type"],
            "source_tag": source_tag,
            "source_csv": str(csv_path),
            "source_column": mae_col,
        }

    result: dict[str, dict[str, Any]] = {}

    # Topic 08 (2 methods)
    result["CPK-Base"] = _select_unique(
        t08_rows,
        lambda r: (
            r.get("scope", "").strip() == "Q3"
            and r.get("variant", "").strip() == "wo_bc_backbone"
            and r.get("batch_size", "").strip() == "16"
        ),
        method="CPK-Base",
        csv_path=t08_path,
        mae_col="mae_12p5pct_m",
        source_tag="topic08",
    )
    result["Freq. Conformer (LD)"] = _select_unique(
        t08_rows,
        lambda r: (
            r.get("scope", "").strip() == "Q3"
            and r.get("variant", "").strip() == "complex_FreqConformer_LD"
            and r.get("batch_size", "").strip() == "16"
        ),
        method="Freq. Conformer (LD)",
        csv_path=t08_path,
        mae_col="mae_12p5pct_m",
        source_tag="topic08",
    )

    # Topic 09 (4 methods)
    result["MTCL-Net (1-dom.)"] = _select_unique(
        t09_rows,
        lambda r: (
            r.get("scope", "").strip() == "Q3"
            and r.get("variant", "").strip() == "MTCL_Paper"
            and r.get("batch_size", "").strip() == "16"
        ),
        method="MTCL-Net (1-dom.)",
        csv_path=t09_path,
        mae_col="mae_12p5pct_m",
        source_tag="topic09",
    )
    result["Niu-FNN"] = _select_unique(
        t09_rows,
        lambda r: (
            r.get("scope", "").strip() == "Q3"
            and r.get("variant", "").strip() == "NiuFNN"
            and r.get("batch_size", "").strip() == "16"
        ),
        method="Niu-FNN",
        csv_path=t09_path,
        mae_col="mae_12p5pct_m",
        source_tag="topic09",
    )
    result["GRNN (blocked)"] = _select_unique(
        t09_rows,
        lambda r: (
            r.get("scope", "").strip() == "Q3"
            and r.get("variant", "").strip() == "GRNN_periodic_blocked"
            and r.get("batch_size", "").strip() == ""
        ),
        method="GRNN (blocked)",
        csv_path=t09_path,
        mae_col="mae_12p5pct_m",
        source_tag="topic09",
    )
    result["Bartlett MFP"] = _select_unique(
        t09_rows,
        lambda r: (
            r.get("scope", "").strip() == "Q3"
            and r.get("variant", "").strip() == "Bartlett_MFP"
            and r.get("batch_size", "").strip() == ""
        ),
        method="Bartlett MFP",
        csv_path=t09_path,
        mae_col="mae_100pct_m",
        require_blank_col="mae_12p5pct_m",
        source_tag="topic09",
    )

    # Topic 10 (4 complete methods)
    t10_specs = (
        ("CPK-Net", "CPK-Net"),
        ("ACA-Net (21-el)", "ACA_Author"),
        ("LD-1D-CNN (FT)", "LD_Paper"),
        ("MTCL-Net (FT)", "MTCL_Paper"),
    )
    for method_name, model_col_val in t10_specs:
        result[method_name] = _select_unique(
            t10_rows,
            lambda r, mv=model_col_val: (
                r.get("scope", "").strip() == "Q3"
                and r.get("model", "").strip() == mv
                and r.get("stride", "").strip() == "8"
                and r.get("density_label", "").strip() == "12.5%"
                and r.get("n_seeds", "").strip() == "3"
            ),
            method=method_name,
            csv_path=t10_path,
            mae_col="mae_mean_m",
            sd_col="mae_sd_m",
            source_tag="topic10",
        )

    return result


def _aggregate_latency_table(
    latency_rows: list[dict[str, Any]],
    *,
    fidelity_fail_set: set[tuple[str, str]] | None = None,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Aggregate latency rows by (power_mode, backend, config_id)."""
    clean_rows = _filter_non_duplicate_rows(latency_rows)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in clean_rows:
        mode = _canonical_mode(_first_str(row, ("power_mode", "mode")))
        backend = _canonical_backend(_first_str(row, ("backend", "runtime_backend")))
        cid = _first_str(row, ("config_id",))
        if not mode or not backend or not cid:
            continue
        if fidelity_fail_set and (cid, backend) in fidelity_fail_set:
            continue
        grouped.setdefault((mode, backend, cid), []).append(row)

    aggregated: dict[tuple[str, str, str], dict[str, Any]] = {}
    for key, grp in grouped.items():
        mode, backend, cid = key
        # Check protocol consistency inside the group
        explicit_protos = {
            _first_str(r, ("protocol", "scope")).upper()
            for r in grp
            if _first_str(r, ("protocol", "scope"))
        }
        inferred_proto = _infer_protocol(cid)
        if len(explicit_protos) > 1:
            raise ValueError(f"Conflicting protocols {explicit_protos} for latency key {key}")
        proto = next(iter(explicit_protos)) if explicit_protos else inferred_proto
        if inferred_proto and proto and proto != inferred_proto:
            raise ValueError(
                f"Cross-protocol mismatch for {cid!r}: row declares protocol={proto!r}, "
                f"expected {inferred_proto!r}"
            )

        tot_vals = [
            v
            for r in grp
            if (
                v := _first_float(
                    r,
                    (
                        "mean_wall_ms",
                        "total_mean_ms",
                        "e2e_mean_ms",
                        "end_to_end_mean_ms",
                        "wall_mean_ms",
                        "latency_mean_ms",
                        "mean_ms",
                        "latency_ms",
                    ),
                )
            )
            is not None
        ]
        if not tot_vals:
            continue

        a_vals = [
            v
            for r in grp
            if (
                v := _first_float(
                    r, ("stage_a_mean_ms", "a_mean_ms", "frontend_mean_ms", "stage_a_ms", "a_ms")
                )
            )
            is not None
        ]
        b_vals = [
            v
            for r in grp
            if (
                v := _first_float(
                    r, ("stage_b_mean_ms", "b_mean_ms", "transfer_mean_ms", "stage_b_ms", "b_ms")
                )
            )
            is not None
        ]
        c_vals = [
            v
            for r in grp
            if (
                v := _first_float(
                    r, ("stage_c_mean_ms", "c_mean_ms", "inference_mean_ms", "stage_c_ms", "c_ms")
                )
            )
            is not None
        ]
        p99_vals = [
            v
            for r in grp
            if (
                v := _first_float(
                    r,
                    (
                        "pooled_p99_wall_ms",
                        "p99_wall_ms",
                        "total_p99_ms",
                        "e2e_p99_ms",
                        "wall_p99_ms",
                        "p99_ms",
                    ),
                )
            )
            is not None
        ]
        max_vals = [
            v
            for r in grp
            if (v := _first_float(r, ("max_wall_ms", "total_max_ms", "e2e_max_ms", "wall_max_ms", "max_ms")))
            is not None
        ]
        overruns = [
            v
            for r in grp
            if (v := _first_int(r, ("overrun_count", "deadline_overrun_count", "n_overrun")))
            is not None
        ]

        total_mean = _mean_safe(tot_vals)
        if total_mean is None or total_mean <= 0.0:
            continue

        # Repeatability CV computation (F13d): exact Decimal < 0.10 across rounds, or parse explicit columns
        if len(tot_vals) >= 2:
            cv_val, cv_passed = _exact_cv_check(tot_vals, threshold_str="0.10")
        else:
            cv_val = _first_float(grp[0], ("cv", "latency_cv"))
            cv_passed_raw = _first_bool(grp[0], ("cv_passed", "repeatability_passed"))
            if cv_passed_raw is not None:
                cv_passed = cv_passed_raw
            elif cv_val is not None:
                with localcontext() as ctx:
                    ctx.prec = 30
                    cv_passed = bool(Decimal(repr(cv_val)) < Decimal("0.10"))
            else:
                cv_passed = None

        stage_a = _mean_safe(a_vals) or 0.0
        stage_b = 0.0 if backend in {"cpu1", "cpu4"} else (_mean_safe(b_vals) or 0.0)
        stage_c = _mean_safe(c_vals) or max(0.0, total_mean - stage_a - stage_b)
        raw_gap = total_mean - (stage_a + stage_b + stage_c)
        overhead_gap = max(0.0, raw_gap)
        method_name = _first_str(grp[0], ("method",))
        density = _first_str(grp[0], ("density",))

        aggregated[key] = {
            "power_mode": mode,
            "backend": backend,
            "config_id": cid,
            "method": method_name,
            "protocol": proto,
            "density": density,
            "n_rounds": len(tot_vals),
            "stage_a_ms": stage_a,
            "stage_b_ms": stage_b,
            "stage_c_ms": stage_c,
            "raw_gap_ms": raw_gap,
            "overhead_gap_ms": overhead_gap,
            "total_mean_ms": total_mean,
            "total_sd_ms": _sd_safe(tot_vals),
            "cv": cv_val,
            "cv_passed": cv_passed,
            "total_p99_ms": _mean_safe(p99_vals),
            "total_max_ms": max(max_vals) if max_vals else None,
            "overrun_count": sum(overruns) if overruns else 0,
        }
    return aggregated


def _target_backend_for_config(backend_group: str, config_id: str) -> str | None:
    """Resolve logical backend group to exact backend name for a config_id."""
    bg = backend_group.strip().lower()
    if bg in {"cpu1", "cpu4", "gpu_native", "gpu_static", "trt_fp32", "trt_accel"}:
        if bg in {"trt_fp32", "trt_accel"} and config_id.startswith(NON_TRT_CONFIG_PREFIXES):
            return None
        return bg
    if bg == "gpu_fp32":
        return "gpu_static" if config_id.startswith(PROTOTYPE_CONFIG_PREFIXES) else "gpu_native"
    if bg in {"gpu_or_trt", "accel"}:
        return "gpu_native" if config_id.startswith(NON_TRT_CONFIG_PREFIXES) else "trt_accel"
    return _canonical_backend(bg)


def build_pareto_points(
    latency_rows: list[dict[str, Any]],
    footprint_rows: list[dict[str, Any]],
    historical_mae: dict[str, dict[str, Any]],
    *,
    power_mode: str = "15W",
    backend: str = "cpu4",
    fidelity_rows: list[dict[str, Any]] | None = None,
    strict_q3_only: bool = False,
) -> list[dict[str, Any]]:
    """Build Q3 12.5% Pareto scatter points for a single power mode and backend.

    Strict invariants:
    - Rejects cross-protocol (Q1) contamination: any row declaring a protocol
      mismatch with its config_id raises ``ValueError``; if ``strict_q3_only=True``,
      any non-Q3 row in ``latency_rows`` raises ``ValueError``; otherwise Q1 rows
      are strictly excluded and never substituted for missing Q3 entries.
    - Never substitutes full-density latency for direct sparse methods
      (CPK-Net, CPK-Base, GRNN).
    - Classifies every point into ``direct_sparse``, ``density_independent``,
      or ``isomorphic_proxy`` (setting ``is_proxy=True`` on proxies).
    - Excludes fidelity-failed ``(config_id, backend)`` entries when
      ``fidelity_rows`` is provided.
    """
    mode = _canonical_mode(power_mode)
    backend_group = backend.strip().lower()
    if strict_q3_only:
        for row in latency_rows:
            cid = _first_str(row, ("config_id",))
            proto = _infer_protocol(cid, _first_str(row, ("protocol", "scope")))
            if proto and proto != "Q3":
                raise ValueError(
                    f"Cross-protocol Q1/non-Q3 row rejected in Q3 Pareto builder: "
                    f"config_id={cid!r}, protocol={proto!r}"
                )

    fidelity_fail_set = _build_fidelity_fail_set(fidelity_rows)
    agg_latency = _aggregate_latency_table(latency_rows, fidelity_fail_set=fidelity_fail_set)

    # Index footprint strictly by exact config_id (never cross-protocol fallback)
    footprint_by_cid: dict[str, float] = {}
    for row in footprint_rows:
        cid = _first_str(row, ("config_id",))
        if not cid:
            continue
        explicit_proto = _first_str(row, ("protocol", "scope")).upper()
        inferred_proto = _infer_protocol(cid)
        if explicit_proto and inferred_proto and explicit_proto != inferred_proto:
            raise ValueError(
                f"Cross-protocol footprint mismatch for {cid!r}: protocol={explicit_proto!r}"
            )
        fp_mib = _extract_footprint_mib(row)
        if fp_mib is not None and fp_mib > 0.0:
            footprint_by_cid[cid] = fp_mib

    points: list[dict[str, Any]] = []
    for spec in PARETO_METHOD_SPECS:
        method = spec["method"]
        cid = spec["config_id"]
        if method not in historical_mae:
            continue
        hist = historical_mae[method]
        if str(hist.get("protocol", "Q3")).strip().upper() != "Q3":
            raise ValueError(
                f"Cross-protocol historical MAE rejected for {method!r}: {hist.get('protocol')!r}"
            )
        mae_m = _parse_optional_float(hist.get("mae_m"))
        if mae_m is None or mae_m <= 0.0:
            continue

        actual_backend = _target_backend_for_config(backend_group, cid)
        if actual_backend is None:
            continue
        rec = agg_latency.get((mode, actual_backend, cid))
        # For gpu_fp32 logical group, allow gpu_native fallback ONLY if gpu_static wasn't present
        # AND gpu_static did NOT fail formal fidelity (F13c guard!)
        if (
            rec is None
            and backend_group == "gpu_fp32"
            and actual_backend == "gpu_static"
            and (cid, "gpu_static") not in fidelity_fail_set
        ):
            actual_backend = "gpu_native"
            rec = agg_latency.get((mode, actual_backend, cid))
        if rec is None:
            continue

        if rec["protocol"] != "Q3":
            raise ValueError(
                f"Cross-protocol latency entry rejected for {cid!r}: protocol={rec['protocol']!r}"
            )

        fp_mib = footprint_by_cid.get(cid)
        if fp_mib is None or fp_mib <= 0.0:
            continue

        lat_max = rec.get("total_max_ms")
        overruns = int(rec.get("overrun_count", 0))
        realtime_pass = overruns == 0 and (
            lat_max < REALTIME_DEADLINE_MS if lat_max is not None else rec["total_mean_ms"] < REALTIME_DEADLINE_MS
        )

        points.append(
            {
                "method": method,
                "short_label": spec["short_label"],
                "config_id": cid,
                "protocol": "Q3",
                "density": spec["density"],
                "power_mode": mode,
                "backend": backend_group,
                "actual_backend": actual_backend,
                "latency_ms": float(rec["total_mean_ms"]),
                "latency_p99_ms": rec.get("total_p99_ms"),
                "latency_max_ms": lat_max,
                "cv": rec.get("cv"),
                "cv_passed": rec.get("cv_passed"),
                "mae_m": float(mae_m),
                "mae_sd_m": _parse_optional_float(hist.get("mae_sd_m")),
                "mae_type": str(hist.get("mae_type", spec["mae_type"])),
                "mae_source": str(hist.get("source_tag", "")),
                "footprint_mib": float(fp_mib),
                "point_class": spec["point_class"],
                "is_proxy": bool(spec["is_proxy"]),
                "color": spec["color"],
                "overrun_count": overruns,
                "realtime_pass": realtime_pass,
            }
        )

    return points


def _is_authoritative_proxy_point(pt: dict[str, Any]) -> bool:
    """Defense-in-depth proxy exclusion (F13b): checks explicit flags AND authoritative PARETO_BY_CONFIG/density."""
    cid = str(pt.get("config_id", "")).strip()
    pclass = str(pt.get("point_class", "")).strip().lower()
    density = str(pt.get("density", "")).strip().lower()
    if bool(pt.get("is_proxy", False)) or pclass == "isomorphic_proxy" or "proxy" in pclass:
        return True
    spec = PARETO_BY_CONFIG.get(cid)
    if spec is not None and bool(spec.get("is_proxy", False)):
        return True
    if density == "100%" or cid.endswith("_full"):
        return True
    return False


def _is_cv_failed_point(pt: dict[str, Any]) -> bool:
    """Return True if a Pareto point explicitly failed repeatability CV < 0.10 (F13d)."""
    cv_passed = pt.get("cv_passed")
    if cv_passed is False:
        return True
    if cv_passed is True:
        return False
    cv_val = _parse_optional_float(pt.get("cv"))
    if cv_val is not None:
        with localcontext() as ctx:
            ctx.prec = 30
            return not bool(Decimal(repr(cv_val)) < Decimal("0.10"))
    return False


def _validate_and_filter_pareto_candidates(
    points: list[dict[str, Any]],
    *,
    exclude_cv_failed: bool = True,
    require_footprint: bool = False,
) -> list[dict[str, Any]]:
    if not points:
        return []

    seen_modes: set[str] = set()
    seen_backends: set[str] = set()
    eligible: list[dict[str, Any]] = []

    for pt in points:
        cid = str(pt.get("config_id", "")).strip()
        proto = _infer_protocol(cid, str(pt.get("protocol", "")))
        if proto != "Q3":
            raise ValueError(
                f"Cross-protocol point forbidden in Q3 Pareto front: "
                f"config_id={cid!r}, protocol={proto!r}"
            )
        pm = str(pt.get("power_mode", "")).strip()
        if pm:
            seen_modes.add(_canonical_mode(pm))
        bk = str(pt.get("backend", "")).strip().lower()
        if bk:
            seen_backends.add(bk)

        lat = _parse_optional_float(pt.get("latency_ms"))
        mae = _parse_optional_float(pt.get("mae_m"))
        if lat is None or lat <= 0.0 or mae is None or mae <= 0.0:
            raise ValueError(f"Non-finite or non-positive Pareto metrics in point: {pt!r}")
        if require_footprint:
            fp = _parse_optional_float(pt.get("footprint_mib"))
            if fp is None or fp <= 0.0:
                raise ValueError(f"Non-finite or non-positive footprint_mib for 3D Pareto in point: {pt!r}")

        pclass = str(pt.get("point_class", "")).strip().lower()
        if _is_authoritative_proxy_point(pt):
            continue
        if pclass and pclass not in {"direct_sparse", "density_independent"}:
            raise ValueError(f"Unsupported Pareto point_class={pclass!r} for {cid!r}")
        if exclude_cv_failed and _is_cv_failed_point(pt):
            continue
        eligible.append(pt)

    if len(seen_modes) > 1:
        raise ValueError(f"Cannot compute Pareto front across mixed power modes: {sorted(seen_modes)}")
    if len(seen_backends) > 1:
        raise ValueError(f"Cannot compute Pareto front across mixed backends: {sorted(seen_backends)}")
    return eligible


def compute_empirical_pareto_front(
    points: list[dict[str, Any]],
    *,
    exclude_cv_failed: bool = True,
) -> list[dict[str, Any]]:
    """Compute the 2D lower-left empirical Pareto front (min latency_ms, min mae_m).

    Strict invariants:
    - Rejects any non-Q3 (e.g., Q1) point with ``ValueError``.
    - Rejects mixed power modes or mixed backend groups with ``ValueError``.
    - Strictly excludes all isomorphic proxy points via BOTH explicit flags AND
      authoritative ``PARETO_BY_CONFIG`` / ``density=="100%"`` checks (F13b).
    - Excludes CV-failed points (``cv_passed == False`` / ``cv >= 0.10``) by
      default (``exclude_cv_failed=True``) for the comparable repeatability-passing
      frontier (F13d); pass ``exclude_cv_failed=False`` for all measured non-proxy points.
    """
    eligible = _validate_and_filter_pareto_candidates(
        points, exclude_cv_failed=exclude_cv_failed, require_footprint=False
    )
    if not eligible:
        return []

    ordered = sorted(eligible, key=lambda p: (float(p["latency_ms"]), float(p["mae_m"])))
    front: list[dict[str, Any]] = []
    best_mae = math.inf
    for pt in ordered:
        mae = float(pt["mae_m"])
        lat = float(pt["latency_ms"])
        if front and math.isclose(lat, float(front[-1]["latency_ms"]), rel_tol=1e-12, abs_tol=1e-12):
            continue
        if mae < best_mae:
            front.append(pt)
            best_mae = mae
    return front


def compute_empirical_pareto_front_3d(
    points: list[dict[str, Any]],
    *,
    exclude_cv_failed: bool = True,
) -> list[dict[str, Any]]:
    """Compute the 3D empirical Pareto front minimizing (latency_ms, mae_m, footprint_mib) (M-BLK-10)."""
    eligible = _validate_and_filter_pareto_candidates(
        points, exclude_cv_failed=exclude_cv_failed, require_footprint=True
    )
    if not eligible:
        return []

    front: list[dict[str, Any]] = []
    for i, p in enumerate(eligible):
        p_vec = (float(p["latency_ms"]), float(p["mae_m"]), float(p["footprint_mib"]))
        dominated = False
        for j, q in enumerate(eligible):
            if i == j:
                continue
            q_vec = (float(q["latency_ms"]), float(q["mae_m"]), float(q["footprint_mib"]))
            if all(qv <= pv for qv, pv in zip(q_vec, p_vec)) and any(qv < pv for qv, pv in zip(q_vec, p_vec)):
                dominated = True
                break
        if not dominated:
            front.append(p)
    return sorted(front, key=lambda p: (float(p["latency_ms"]), float(p["mae_m"]), float(p["footprint_mib"])))


def compute_pareto_frontiers(points: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Compute both 2D and 3D Pareto frontiers under all-measured and comparable CV-passing scopes."""
    has_fp = all(_parse_optional_float(pt.get("footprint_mib")) not in (None, 0.0) for pt in points)
    return {
        "front_2d_all_measured": compute_empirical_pareto_front(points, exclude_cv_failed=False),
        "front_2d_comparable_cv_passing": compute_empirical_pareto_front(points, exclude_cv_failed=True),
        "front_3d_all_measured": (
            compute_empirical_pareto_front_3d(points, exclude_cv_failed=False) if has_fp else []
        ),
        "front_3d_comparable_cv_passing": (
            compute_empirical_pareto_front_3d(points, exclude_cv_failed=True) if has_fp else []
        ),
        "cv_failed_points": [pt for pt in points if _is_cv_failed_point(pt)],
        "proxy_points": [pt for pt in points if _is_authoritative_proxy_point(pt)],
    }


def prepare_breakdown_data(
    latency_rows: list[dict[str, Any]],
    power_rows: list[dict[str, Any]],
    *,
    modes: tuple[str, ...] = ("15W", "10W"),
    fidelity_rows: list[dict[str, Any]] | None = None,
    expected_power_keys: list[tuple[str, str, str]] | None = None,
) -> dict[str, Any]:
    """Prepare pure-stdlib Figure 2 latency breakdown, energy, and 1 Hz power datasets.

    CRITICAL negative control (§2.1, §4.3):
    - Never emits ``0 W`` bars for unmeasured or skipped-overrun 1 Hz combos!
    - Skipped 1 Hz combos (``replay_1hz_skipped=True`` or overrun-skipped) go
      strictly into ``power_1hz_skipped`` with ``annotation="N/A (overrun)"``.
    - Unmeasured combos go strictly into ``power_unmeasured_omitted`` and are
      omitted from ``power_1hz_bars`` and ``energy_bars``.
    """
    fidelity_fail_set = _build_fidelity_fail_set(fidelity_rows)
    agg_latency = _aggregate_latency_table(latency_rows, fidelity_fail_set=fidelity_fail_set)

    latency_breakdown: list[dict[str, Any]] = []
    for mode in modes:
        cmode = _canonical_mode(mode)
        for (m, b, cid), rec in sorted(agg_latency.items()):
            if m != cmode:
                continue
            latency_breakdown.append(dict(rec))

    # Aggregate power telemetry per (mode, backend, config_id)
    clean_power = _filter_non_duplicate_rows(power_rows)
    grouped_power: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    idle_samples_by_mode: dict[str, list[float]] = {_canonical_mode(m): [] for m in modes}

    for row in clean_power:
        mode = _canonical_mode(_first_str(row, ("power_mode", "mode")))
        backend = _canonical_backend(_first_str(row, ("backend", "runtime_backend")))
        cid = _first_str(row, ("config_id",))
        if not mode or not backend or not cid:
            continue
        if fidelity_fail_set and (cid, backend) in fidelity_fail_set:
            continue
        idle_w = _first_float(row, ("idle_vdd_in_w", "idle_baseline_w", "idle_power_w", "idle_w"))
        if idle_w is not None and idle_w > 0.0 and mode in idle_samples_by_mode:
            idle_samples_by_mode[mode].append(idle_w)
        grouped_power.setdefault((mode, backend, cid), []).append(row)

    idle_baselines_w: dict[str, float | None] = {
        m: _mean_safe(vals) for m, vals in idle_samples_by_mode.items()
    }

    energy_bars: list[dict[str, Any]] = []
    power_1hz_bars: list[dict[str, Any]] = []
    power_1hz_skipped: list[dict[str, Any]] = []
    power_unmeasured_omitted: list[dict[str, Any]] = []

    seen_power_keys: set[tuple[str, str, str]] = set()
    mode_order = [_canonical_mode(m) for m in modes]

    for (mode, backend, cid), grp in sorted(grouped_power.items()):
        if mode not in mode_order:
            continue
        seen_power_keys.add((mode, backend, cid))
        method_name = _first_str(grp[0], ("method",)) or BREAKDOWN_LABEL_MAP.get(cid, cid)
        proto = _infer_protocol(cid, _first_str(grp[0], ("protocol", "scope")))
        density = _first_str(grp[0], ("density",))

        idle_vals = [
            v
            for r in grp
            if (v := _first_float(r, ("idle_vdd_in_w", "idle_baseline_w", "idle_power_w", "idle_w")))
            is not None
            and v > 0.0
        ]
        idle_w = _mean_safe(idle_vals) or idle_baselines_w.get(mode)

        # ---- Sustained full-load incremental energy (mJ/window) ----
        full_w_vals = [
            v
            for r in grp
            if (
                v := _first_float(
                    r,
                    (
                        "sustained_vdd_in_mean_w",
                        "full_load_vdd_in_w",
                        "full_load_total_w",
                        "full_load_mean_w",
                        "sustained_total_w",
                        "sustained_vdd_in_w",
                    ),
                )
            )
            is not None
            and v > 0.0
        ]
        full_inc_vals = [
            v
            for r in grp
            if (
                v := _first_float(
                    r,
                    (
                        "sustained_delta_w",
                        "sustained_delta_w_mean",
                        "full_load_inc_w",
                        "full_load_incremental_w",
                        "sustained_inc_w",
                    ),
                )
            )
            is not None
        ]
        mj_vals = [
            v
            for r in grp
            if (
                v := _first_float(
                    r,
                    (
                        "sustained_energy_mj_per_window",
                        "sustained_energy_mj_per_window_mean",
                        "energy_mj_per_window",
                        "inc_energy_mj_per_window",
                        "full_load_inc_mj_per_window",
                        "mj_per_window",
                    ),
                )
            )
            is not None
        ]

        full_total_w = _mean_safe(full_w_vals)
        full_inc_w = _mean_safe(full_inc_vals)
        if full_inc_w is None and full_total_w is not None and idle_w is not None:
            full_inc_w = full_total_w - idle_w

        fl_ms_vals = [
            v
            for r in grp
            if (
                v := _first_float(
                    r,
                    (
                        "sustained_mean_wall_ms",
                        "full_load_mean_ms",
                        "full_load_window_ms",
                        "sustained_mean_ms",
                    ),
                )
            )
            is not None
            and v > 0.0
        ]
        fl_ms = _mean_safe(fl_ms_vals)

        tot_mj_vals = [
            v
            for r in grp
            if (
                v := _first_float(
                    r,
                    (
                        "sustained_total_energy_mj_per_window",
                        "sustained_total_energy_mj_per_window_mean",
                        "total_energy_mj_per_window",
                    ),
                )
            )
            is not None
        ]
        total_energy_mj = _mean_safe(tot_mj_vals)
        if total_energy_mj is None and full_total_w is not None and fl_ms is not None:
            total_energy_mj = full_total_w * fl_ms

        energy_mj = _mean_safe(mj_vals)
        if energy_mj is None and full_inc_w is not None and fl_ms is not None:
            energy_mj = full_inc_w * fl_ms

        if energy_mj is not None and math.isfinite(energy_mj) and (full_total_w is None or full_total_w > 0.0):
            energy_bars.append(
                {
                    "power_mode": mode,
                    "backend": backend,
                    "config_id": cid,
                    "method": method_name,
                    "protocol": proto,
                    "density": density,
                    "energy_mj_per_window": float(energy_mj),
                    "total_energy_mj_per_window": float(total_energy_mj) if total_energy_mj is not None else None,
                    "energy_sd_mj": _sd_safe(mj_vals),
                    "full_load_total_w": full_total_w,
                    "idle_baseline_w": idle_w,
                    "full_load_inc_w": full_inc_w,
                }
            )

        # ---- 1 Hz Replay Power (STRICT zero-watt anti-pattern prevention) ----
        skipped_flags: list[bool] = []
        overrun_flags: list[bool] = []
        skip_reasons: list[str] = []
        hz1_total_vals: list[float] = []
        hz1_inc_vals: list[float] = []

        for r in grp:
            skip_b = _first_bool(
                r, ("replay_1hz_skipped", "skipped_1hz", "skip_1hz_replay", "replay_skipped")
            )
            status_1hz = _first_str(r, ("replay_1hz_status", "hz1_status")).upper()
            overrun_b = _first_bool(r, ("deadline_overrun", "replay_1hz_deadline_overrun"))
            reason = _first_str(r, ("replay_1hz_skip_reason", "skip_reason"))
            raw_1hz_w = _first_float(
                r,
                (
                    "replay_1hz_vdd_in_mean_w",
                    "replay_1hz_vdd_in_w",
                    "replay_1hz_total_w",
                    "power_1hz_total_w",
                    "hz1_total_w",
                    "replay_1hz_mean_w",
                    "power_1hz_w",
                ),
            )
            raw_1hz_inc = _first_float(
                r,
                (
                    "replay_1hz_delta_w",
                    "replay_1hz_delta_w_mean",
                    "replay_1hz_inc_w",
                    "power_1hz_inc_w",
                    "hz1_inc_w",
                    "replay_1hz_incremental_w",
                ),
            )
            is_skipped = (
                skip_b is True
                or status_1hz in {"SKIPPED", "SKIPPED_OVERRUN", "OVERRUN_SKIPPED", "NA", "N/A"}
                or (overrun_b is True and (raw_1hz_w is None or raw_1hz_w <= 0.0))
            )
            if is_skipped:
                skipped_flags.append(True)
                if reason:
                    skip_reasons.append(reason)
                continue
            if overrun_b is True:
                overrun_flags.append(True)
            # Reject 0 W or negative total board power as unmeasured/invalid!
            if raw_1hz_w is not None and raw_1hz_w > 0.0:
                hz1_total_vals.append(raw_1hz_w)
                if raw_1hz_inc is not None:
                    hz1_inc_vals.append(raw_1hz_inc)
                elif idle_w is not None:
                    hz1_inc_vals.append(raw_1hz_w - idle_w)

        if skipped_flags and not hz1_total_vals:
            power_1hz_skipped.append(
                {
                    "power_mode": mode,
                    "backend": backend,
                    "config_id": cid,
                    "method": method_name,
                    "protocol": proto,
                    "density": density,
                    "reason": skip_reasons[0] if skip_reasons else "deadline_overrun_fast_check",
                    "annotation": "N/A (overrun)",
                }
            )
        elif hz1_total_vals:
            mean_1hz_w = _mean_safe(hz1_total_vals)
            mean_1hz_inc = _mean_safe(hz1_inc_vals)
            if mean_1hz_inc is None and mean_1hz_w is not None and idle_w is not None:
                mean_1hz_inc = mean_1hz_w - idle_w
            assert mean_1hz_w is not None and mean_1hz_w > 0.0
            any_overrun = bool(overrun_flags) or bool(skipped_flags)
            power_1hz_bars.append(
                {
                    "power_mode": mode,
                    "backend": backend,
                    "config_id": cid,
                    "method": method_name,
                    "protocol": proto,
                    "density": density,
                    "total_power_w": float(mean_1hz_w),
                    "total_power_sd_w": _sd_safe(hz1_total_vals),
                    "idle_baseline_w": idle_w,
                    "incremental_power_w": mean_1hz_inc,
                    "deadline_overrun": any_overrun,
                    "status": "measured_with_overrun" if any_overrun else "measured",
                }
            )
        else:
            power_unmeasured_omitted.append(
                {
                    "power_mode": mode,
                    "backend": backend,
                    "config_id": cid,
                    "reason": "missing_or_nonpositive_1hz_telemetry",
                }
            )

    # Record explicitly expected but unmeasured keys (never fabricated as 0 W)
    if expected_power_keys:
        for mode_raw, backend_raw, cid in expected_power_keys:
            key = (_canonical_mode(mode_raw), _canonical_backend(backend_raw), cid)
            if key not in seen_power_keys:
                power_unmeasured_omitted.append(
                    {
                        "power_mode": key[0],
                        "backend": key[1],
                        "config_id": key[2],
                        "reason": "unmeasured",
                    }
                )

    return {
        "modes": tuple(mode_order),
        "latency_breakdown": latency_breakdown,
        "energy_bars": energy_bars,
        "power_1hz_bars": power_1hz_bars,
        "power_1hz_skipped": power_1hz_skipped,
        "power_unmeasured_omitted": power_unmeasured_omitted,
        "idle_baselines_w": idle_baselines_w,
    }


def _read_per_window_deviations_csv(path: Path) -> dict[str, Any] | None:
    """Read per-window |pred - ref| (m) values from a raw prediction CSV using pure stdlib."""
    if not path.is_file():
        return None
    rows = _read_csv_rows(path)
    if not rows:
        return None
    devs: list[float] = []
    nonfinite_indices: list[int] = []
    for idx, row in enumerate(rows):
        dev = _first_float(row, ("abs_diff_ref_m", "abs_dev_m", "abs_err_m", "deviation_m", "abs_diff_m"))
        if dev is None:
            pred_m = _first_float(row, ("pred_range_m", "pred_m", "predicted_range_m"))
            ref_m = _first_float(row, ("ref_range_m", "ref_m", "reference_range_m"))
            if pred_m is None:
                pred_km = _first_float(row, ("pred_range_km", "pred_km", "predicted_range_km"))
                if pred_km is not None:
                    pred_m = pred_km * 1000.0
            if ref_m is None:
                ref_km = _first_float(row, ("ref_range_km", "ref_km", "reference_range_km"))
                if ref_km is not None:
                    ref_m = ref_km * 1000.0
            if pred_m is not None and ref_m is not None:
                dev = abs(pred_m - ref_m)
        if dev is None or not math.isfinite(dev):
            nonfinite_indices.append(idx)
            devs.append(float("nan"))
        else:
            devs.append(abs(float(dev)))
    return {
        "n_windows": len(devs),
        "deviations_m": devs,
        "nonfinite_indices": nonfinite_indices,
        "source_path": str(path),
    }


def _read_telemetry_trajectory_file(path: Path) -> dict[str, Any] | None:
    """Parse raw time-series power/thermal trajectory (CSV or JSON/JSONL) via pure stdlib."""
    if not path.is_file():
        return None
    suffix = path.suffix.lower()
    samples: list[dict[str, Any]] = []
    if suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "t_s" in obj and "vdd_in_w" in obj:
            return obj
        if isinstance(obj, dict) and isinstance(obj.get("samples"), list):
            samples = [s for s in obj["samples"] if isinstance(s, dict)]
        elif isinstance(obj, list):
            samples = [s for s in obj if isinstance(s, dict)]
    elif suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                samples.append(item)
    elif suffix == ".csv":
        samples = _read_csv_rows(path)
    else:
        return None

    if not samples:
        return None

    t_list: list[float] = []
    w_list: list[float] = []
    tj_list: list[float] = []
    phase_list: list[str] = []
    t0: float | None = None

    for s in samples:
        t_val = _first_float(s, ("t_s", "elapsed_s", "rel_time_s", "time_s", "timestamp_s"))
        w_val = _first_float(s, ("vdd_in_w", "power_w", "total_power_w"))
        if w_val is None:
            mw = _first_float(s, ("vdd_in_mw", "power_mw"))
            if mw is not None:
                w_val = mw / 1000.0
        tj_val = _first_float(s, ("tj_c", "temp_tj_c", "junction_temp_c"))
        if tj_val is None:
            mc = _first_float(s, ("tj_mc", "temp_tj_mc"))
            if mc is not None:
                tj_val = mc / 1000.0
        if t_val is None or (w_val is None and tj_val is None):
            continue
        if t0 is None:
            t0 = t_val if t_val > 1e6 else 0.0
        t_list.append(t_val - t0)
        w_list.append(w_val if w_val is not None else float("nan"))
        tj_list.append(tj_val if tj_val is not None else float("nan"))
        phase_list.append(_first_str(s, ("phase", "stage"), default="full_load").lower())

    if not t_list:
        return None
    return {
        "t_s": t_list,
        "vdd_in_w": w_list,
        "tj_c": tj_list,
        "phase": phase_list,
        "source_path": str(path),
    }


def _classify_trt_precision(row: dict[str, Any]) -> str:
    """Classify TensorRT engine precision truthfully without claiming unverified 'Pure FP16' (M-BLK-06)."""
    if _is_fidelity_failed(row):
        return "failed"
    all_fin = _first_bool(row, ("all_finite",))
    if all_fin is False:
        return "failed"
    # Respect explicit precision_audit verdict when attached to row
    claim_allowed = _first_bool(row, ("precision_claim_allowed",))
    prec = _first_str(
        row, ("precision_actual", "actual_precision", "precision", "trt_precision", "build_mode")
    ).lower()
    fallback_used = _first_bool(row, ("fallback_used",))
    prot_cnt = _first_int(
        row, ("protected_fp32_layer_count", "protected_fp32_layers_count", "n_protected_fp32_layers")
    )
    prot_raw = row.get("protected_fp32_layers")
    if prot_cnt is None and isinstance(prot_raw, list):
        prot_cnt = len(prot_raw)
    elif prot_cnt is None and isinstance(prot_raw, str) and prot_raw.strip() not in {"", "0", "[]", "none"}:
        prot_cnt = len([tok for tok in prot_raw.split(",") if tok.strip()])
    if fallback_used is True or "mixed" in prec or "protect" in prec or (prot_cnt is not None and prot_cnt > 0):
        return "fp32_protected_mixed"
    if "fp32" in prec and "fp16" not in prec:
        return "fp32_fallback"
    if claim_allowed is True and ("fp16" in prec or "half" in prec):
        return "fp16_verified_io_and_layers"
    return "fp16_requested_unverified_internal"


def _interp_nearest_series(
    target_ts: list[float],
    src_ts: list[float],
    src_vals: list[float],
) -> list[float]:
    """Pure-stdlib linear/nearest alignment of monotonic timestamped sensor series."""
    if not src_ts or not src_vals or len(src_ts) != len(src_vals):
        return [float("nan")] * len(target_ts)
    out: list[float] = []
    j = 0
    n = len(src_ts)
    for t in target_ts:
        while j + 1 < n and src_ts[j + 1] <= t:
            j += 1
        if j + 1 < n and src_ts[j] <= t <= src_ts[j + 1] and src_ts[j + 1] > src_ts[j]:
            alpha = (t - src_ts[j]) / (src_ts[j + 1] - src_ts[j])
            out.append(src_vals[j] + alpha * (src_vals[j + 1] - src_vals[j]))
        else:
            out.append(src_vals[j])
    return out


def _read_jetson_power_attempt_trajectory(
    raw_root: Path,
    mode: str,
    backend: str,
    config_id: str,
    preferred_round: int = 1,
) -> dict[str, Any] | None:
    """Read sustained full-load, 1 Hz replay, and cooldown telemetry on REAL monotonic elapsed time (M-BLK-08).

    Preserves actual inter-phase gaps (no artificial ``max(60.0, ...)`` or
    ``max(120.0, ...)`` stitching) and records exact steady-state window spans.
    """
    mode_dir = raw_root / mode
    if not mode_dir.is_dir():
        return None

    attempt_dir: Path | None = None
    for rnd in (preferred_round, 1, 2, 3):
        mpath = mode_dir / "markers" / f"power__r{rnd}__{backend}__{config_id}.done.json"
        if mpath.is_file():
            try:
                mk = json.loads(mpath.read_text(encoding="utf-8"))
                rel = mk.get("attempt_relpath")
                if rel:
                    cand = mode_dir / str(rel)
                    if (cand / "meta.json").is_file():
                        attempt_dir = cand
                        break
            except Exception:
                continue

    if attempt_dir is None:
        return None

    meta = json.loads((attempt_dir / "meta.json").read_text(encoding="utf-8"))
    t_list: list[float] = []
    w_list: list[float] = []
    tj_list: list[float] = []
    phase_list: list[str] = []
    phase_spans_s: dict[str, tuple[float, float]] = {}

    # Establish common monotonic origin t0_mono from sustained_start_mono_s or first INA sample
    t0_mono = _parse_optional_float(meta.get("sustained_start_mono_s"))
    sust_ina_path = attempt_dir / "sustained_ina3221.csv"
    if t0_mono is None and sust_ina_path.is_file():
        for r in _read_csv_rows(sust_ina_path):
            tm = _first_float(r, ("mono_s",))
            if tm is not None:
                t0_mono = tm
                break

    def _read_phase_pair_real_mono(
        ina_path: Path,
        gpu_path: Path,
        phase_name: str,
    ) -> tuple[float, float] | None:
        nonlocal t0_mono
        if not ina_path.is_file():
            return None
        ina_rows = _read_csv_rows(ina_path)
        ina_mono: list[float] = []
        ina_w: list[float] = []
        for r in ina_rows:
            tm = _first_float(r, ("mono_s",))
            wv = _first_float(r, ("vdd_in_w",))
            if tm is not None and wv is not None:
                ina_mono.append(tm)
                ina_w.append(wv)
        if not ina_mono:
            return None
        if t0_mono is None:
            t0_mono = ina_mono[0]

        gpu_mono: list[float] = []
        gpu_tj: list[float] = []
        if gpu_path.is_file():
            for r in _read_csv_rows(gpu_path):
                tm = _first_float(r, ("mono_s",))
                tv = _first_float(r, ("tj_c",))
                if tm is not None and tv is not None:
                    gpu_mono.append(tm)
                    gpu_tj.append(tv)

        aligned_tj = _interp_nearest_series(ina_mono, gpu_mono, gpu_tj)
        p_start: float | None = None
        p_end: float | None = None
        for tm, wv, tv in zip(ina_mono, ina_w, aligned_tj):
            rel_t = float(tm - t0_mono)
            if p_start is None:
                p_start = rel_t
            p_end = rel_t
            t_list.append(rel_t)
            w_list.append(wv)
            tj_list.append(tv)
            phase_list.append(phase_name)
        if p_start is not None and p_end is not None:
            phase_spans_s[phase_name] = (p_start, p_end)
            return (p_start, p_end)
        return None

    sust_span = _read_phase_pair_real_mono(
        sust_ina_path,
        attempt_dir / "sustained_gpufreq.csv",
        "full_load",
    )

    replay_skipped = bool(meta.get("replay_1hz_skipped", False))
    replay_span: tuple[float, float] | None = None
    if not replay_skipped:
        replay_span = _read_phase_pair_real_mono(
            attempt_dir / "replay_1hz_ina3221_50ms.csv",
            attempt_dir / "replay_1hz_gpufreq.csv",
            "replay_1hz",
        )

    cd_path = attempt_dir / "cooldown_thermal.csv"
    cd_start_mono = _parse_optional_float(meta.get("cooldown_start_mono_s"))
    cd_span: tuple[float, float] | None = None
    if cd_path.is_file():
        cd_s: float | None = None
        cd_e: float | None = None
        for r in _read_csv_rows(cd_path):
            tm = _first_float(r, ("mono_s",))
            el = _first_float(r, ("elapsed_s",))
            tv = _first_float(r, ("tj_c",))
            wv = _first_float(r, ("vdd_in_w",))
            if tm is not None and t0_mono is not None:
                rel_t = float(tm - t0_mono)
            elif el is not None and cd_start_mono is not None and t0_mono is not None:
                rel_t = float((cd_start_mono - t0_mono) + max(0.0, el))
            elif el is not None and t_list:
                rel_t = float(t_list[-1] + max(0.0, el))
            else:
                continue
            if cd_s is None:
                cd_s = rel_t
            cd_e = rel_t
            t_list.append(rel_t)
            w_list.append(wv if wv is not None else float("nan"))
            tj_list.append(tv if tv is not None else float("nan"))
            phase_list.append("cooldown")
        if cd_s is not None and cd_e is not None:
            cd_span = (cd_s, cd_e)
            phase_spans_s["cooldown"] = cd_span

    if not t_list:
        return None

    # Record actual steady-state windows on the same real monotonic elapsed axis
    steady_spans_s: dict[str, tuple[float, float]] = {}
    if t0_mono is not None:
        st0 = _parse_optional_float(meta.get("steady_start_mono_s"))
        st1 = _parse_optional_float(meta.get("steady_stop_mono_s"))
        if st0 is not None and st1 is not None and st1 > st0:
            steady_spans_s["full_load"] = (float(st0 - t0_mono), float(st1 - t0_mono))
        rt0 = _parse_optional_float(meta.get("replay_steady_start_mono_s"))
        rt1 = _parse_optional_float(meta.get("replay_steady_stop_mono_s"))
        if not replay_skipped and rt0 is not None and rt1 is not None and rt1 > rt0:
            steady_spans_s["replay_1hz"] = (float(rt0 - t0_mono), float(rt1 - t0_mono))

    inter_phase_gaps_s: dict[str, float] = {}
    if sust_span is not None and replay_span is not None:
        inter_phase_gaps_s["full_load_to_replay_1hz"] = float(replay_span[0] - sust_span[1])
    if replay_span is not None and cd_span is not None:
        inter_phase_gaps_s["replay_1hz_to_cooldown"] = float(cd_span[0] - replay_span[1])
    elif sust_span is not None and cd_span is not None:
        inter_phase_gaps_s["full_load_to_cooldown"] = float(cd_span[0] - sust_span[1])

    idle_w: float | None = None
    idle_tj: float | None = None
    b_id = str(meta.get("baseline_id") or "").strip()
    if b_id:
        b_json = mode_dir / "baselines" / f"{b_id}.json"
        if b_json.is_file():
            try:
                b_obj = json.loads(b_json.read_text(encoding="utf-8"))
                idle_w = _parse_optional_float(b_obj.get("vdd_in_w_mean"))
                idle_tj = _parse_optional_float(b_obj.get("tj_c_mean"))
            except Exception:
                pass

    return {
        "t_s": t_list,
        "vdd_in_w": w_list,
        "tj_c": tj_list,
        "phase": phase_list,
        "phase_spans_s": phase_spans_s,
        "steady_spans_s": steady_spans_s,
        "inter_phase_gaps_s": inter_phase_gaps_s,
        "time_axis_mode": "real_monotonic_elapsed",
        "replay_1hz_skipped": replay_skipped,
        "idle_vdd_in_w": idle_w,
        "idle_tj_c": idle_tj,
        "cooldown_target_tj_c": _parse_optional_float(meta.get("cooldown_target_tj_c")),
        "source_path": str(attempt_dir),
    }


def prepare_fidelity_thermal_data(
    fidelity_rows: list[dict[str, Any]],
    power_rows: list[dict[str, Any]],
    *,
    raw_dir: Path | str | None = None,
    per_window_deviations: dict[tuple[str, str], list[float]] | None = None,
    thermal_trajectories: dict[str, dict[str, Any]] | None = None,
    thermal_config: str | None = None,
    thermal_backend: str | None = None,
) -> dict[str, Any]:
    """Prepare pure-stdlib Figure 3 fidelity, FP16 probe diagnostics, and thermal trajectories.

    Strict invariants:
    - All 24 neural configs tracked for FP16 probe vs final TRT accel ``|ΔMAE|``
      against the 0.50 m aggregate threshold, distinguishing requested FP16
      (unverified internal accumulation) vs FP32-protected mixed precision vs failure.
    - Thermal & power trajectories on 15 W and 10 W MUST come from the SAME
      ``(config_id, backend)`` pair; mismatched pairs raise ``ValueError``.
    - Marks steady-state integration window ``[15 s, 60 s]`` and cooldown
      threshold ``idle_tj_c + 3.0 °C``.
    """
    raw_root = Path(raw_dir) if raw_dir is not None else None

    # Index fidelity rows by (config_id, backend)
    fid_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    probe_by_cid: dict[str, dict[str, Any]] = {}
    final_trt_by_cid: dict[str, dict[str, Any]] = {}

    for row in fidelity_rows:
        cid = _first_str(row, ("config_id",))
        raw_bk = _first_str(row, ("backend", "runtime_backend", "engine_backend"))
        backend = _canonical_fidelity_backend(raw_bk)
        role = _first_str(row, ("role", "path_kind", "stage")).lower()
        if not cid or not backend:
            continue
        if backend == "trt_fp16_probe" or role == "probe" or _first_bool(row, ("is_formal",)) is False:
            probe_by_cid[cid] = row
            fid_by_key[(cid, "trt_fp16_probe")] = row
        elif backend == "trt_accel":
            final_trt_by_cid[cid] = row
            fid_by_key[(cid, "trt_accel")] = row
        else:
            fid_by_key[(cid, backend)] = row

    # ---- Panel (a): Per-window range deviation for CPK-Net Q3 + representative baselines ----
    primary_cid = "cpk_Q3_sparse"
    if not any(cid == primary_cid for cid, _ in fid_by_key):
        for candidate in ("cpk_Q3_full", "cpk_Q1_sparse", "cpk_Q1_full"):
            if any(cid == candidate for cid, _ in fid_by_key):
                primary_cid = candidate
                break

    primary_paths_order = (
        ("cpu_fp32", "PyTorch CPU FP32 (vs hist. CSV)", "historical_csv"),
        (
            "gpu_static" if primary_cid.startswith(PROTOTYPE_CONFIG_PREFIXES) else "gpu_native",
            "PyTorch GPU FP32 (vs hist. CSV)",
            "historical_csv",
        ),
        ("trt_fp32", "TensorRT FP32 (vs hist. CSV)", "historical_csv"),
        ("trt_fp16_probe", "TRT FP16 Probe (vs Jetson GPU)", "jetson_gpu_native_fp32"),
        ("trt_accel", "TRT Final Accel (vs Jetson GPU)", "jetson_gpu_native_fp32"),
    )
    primary_series: list[dict[str, Any]] = []
    for bk, label, default_ref_basis in primary_paths_order:
        lookup_bk = bk
        row = fid_by_key.get((primary_cid, lookup_bk))
        if row is None and lookup_bk == "gpu_static":
            lookup_bk = "gpu_native"
            row = fid_by_key.get((primary_cid, lookup_bk))
        devs: list[float] | None = None
        nonfinite_count = 0
        if per_window_deviations is not None:
            for cand_bk in (lookup_bk, bk, f"{lookup_bk}_fp32", f"{bk}_fp32"):
                if (primary_cid, cand_bk) in per_window_deviations:
                    raw_d = list(per_window_deviations[(primary_cid, cand_bk)])
                    devs = raw_d
                    nonfinite_count = sum(1 for v in raw_d if not math.isfinite(v))
                    break

        if devs is None and row is not None and raw_root is not None:
            rel = _first_str(row, ("pred_csv_relpath", "predictions_csv", "per_window_csv", "pred_relpath", "raw_csv_path"))
            candidates: list[Path] = []
            if rel:
                p_rel = Path(rel)
                candidates.append(p_rel if p_rel.is_absolute() else raw_root / p_rel)
            for suffix_bk in dict.fromkeys((lookup_bk, f"{lookup_bk}_fp32", bk, f"{bk}_fp32")):
                candidates.extend(
                    [
                        raw_root / "fidelity" / "predictions" / f"{primary_cid}__{suffix_bk}.csv",
                        raw_root / "fidelity" / primary_cid / f"{suffix_bk}_predictions.csv",
                        raw_root / "fidelity" / f"{primary_cid}__{suffix_bk}.csv",
                        raw_root / "fidelity" / f"{primary_cid}_{suffix_bk}_predictions.csv",
                    ]
                )
            for cand in candidates:
                parsed = _read_per_window_deviations_csv(cand)
                if parsed is not None:
                    devs = parsed["deviations_m"]
                    nonfinite_count = len(parsed["nonfinite_indices"])
                    break

        if row is None and devs is None:
            continue

        finite_devs = [v for v in (devs or []) if math.isfinite(v)]
        if row is not None:
            delta_mae = _first_float(row, ("abs_delta_mae_m", "delta_mae_abs_m", "delta_mae_m"))
            delta_mae = abs(delta_mae) if delta_mae is not None else None
            p99_m = _first_float(
                row, ("p99_abs_diff_m", "win_dev_p99_m", "dev_p99_m", "p99_abs_dev_m", "p99_dev_m")
            )
            max_m = _first_float(
                row, ("max_abs_diff_m", "win_dev_max_m", "dev_max_m", "max_abs_dev_m", "max_dev_m")
            )
            nf_row = _first_int(row, ("nonfinite_count", "n_nonfinite"))
            if nf_row is not None:
                nonfinite_count = max(nonfinite_count, nf_row)
            if _first_bool(row, ("all_finite",)) is False:
                nonfinite_count = max(nonfinite_count, 1)
            failed = _is_fidelity_failed(row) or nonfinite_count > 0
            precision_cls = _classify_trt_precision(row) if "trt" in lookup_bk else "fp32"
            ref_basis = _first_str(row, ("gate_basis",), default=default_ref_basis)
        else:
            delta_mae = None
            p99_m = None
            max_m = None
            failed = nonfinite_count > 0
            precision_cls = "unknown"
            ref_basis = default_ref_basis

        if finite_devs:
            if p99_m is None:
                p99_m = _quantile_linear_r7(finite_devs, 0.99)
            if max_m is None:
                max_m = max(finite_devs)

        primary_series.append(
            {
                "config_id": primary_cid,
                "backend": lookup_bk,
                "label": label,
                "ref_basis": ref_basis,
                "deviations_m": devs,
                "has_per_window_trace": devs is not None and len(devs) > 0,
                "abs_delta_mae_m": delta_mae,
                "p99_dev_m": p99_m,
                "max_dev_m": max_m,
                "nonfinite_count": nonfinite_count,
                "failed": failed,
                "precision_class": precision_cls,
            }
        )

    # Representative Q3 baseline summary stats for Panel (a) inset/comparison
    rep_baselines: list[dict[str, Any]] = []
    for rep_cid, rep_lbl in (
        ("base_Q3_sparse", "CPK-Base Q3"),
        ("aca_Q3_full", "ACA-Net Q3"),
        ("ld_Q3_full", "LD-1D-CNN Q3"),
        ("mtcl_ft_Q3_full", "MTCL (FT) Q3"),
    ):
        r_acc = fid_by_key.get((rep_cid, "trt_accel"))
        if r_acc is None:
            continue
        dm = _first_float(r_acc, ("abs_delta_mae_m", "delta_mae_abs_m", "delta_mae_m"))
        rep_baselines.append(
            {
                "config_id": rep_cid,
                "label": rep_lbl,
                "abs_delta_mae_m": abs(dm) if dm is not None else None,
                "p99_dev_m": _first_float(
                    r_acc, ("p99_abs_diff_m", "win_dev_p99_m", "dev_p99_m", "p99_abs_dev_m", "p99_dev_m")
                ),
                "max_dev_m": _first_float(
                    r_acc, ("max_abs_diff_m", "win_dev_max_m", "dev_max_m", "max_abs_dev_m", "max_dev_m")
                ),
                "precision_class": _classify_trt_precision(r_acc),
                "failed": _is_fidelity_failed(r_acc),
            }
        )

    # ---- Panel (b): FP16 probe vs final TRT accel |ΔMAE| across all 24 neural configs ----
    fp16_diagnostics: list[dict[str, Any]] = []
    seen_diag_cids: set[str] = set()
    ordered_neural_cids = list(NEURAL_24_CONFIG_ORDER)
    # Include any extra TRT configs present in fidelity_rows
    for cid in sorted(set(probe_by_cid.keys()) | set(final_trt_by_cid.keys())):
        if cid not in NEURAL_24_LABEL_MAP:
            ordered_neural_cids.append((cid, cid))

    for cid, disp_label in ordered_neural_cids:
        p_row = probe_by_cid.get(cid)
        f_row = final_trt_by_cid.get(cid)
        if p_row is None and f_row is None:
            continue
        seen_diag_cids.add(cid)

        p_dm = (
            _first_float(p_row, ("abs_delta_mae_m", "delta_mae_abs_m", "delta_mae_m"))
            if p_row is not None
            else None
        )
        p_dm = abs(p_dm) if p_dm is not None else None
        p_nf = (_first_int(p_row, ("nonfinite_count", "n_nonfinite")) or 0) if p_row is not None else 0
        if p_row is not None and _first_bool(p_row, ("all_finite",)) is False:
            p_nf = max(p_nf, 1)
        p_failed = _is_fidelity_failed(p_row) if p_row is not None else False
        if p_dm is not None and p_dm > TRT_ACCEL_DELTA_MAE_THRESHOLD_M:
            p_failed = True
        if p_nf > 0:
            p_failed = True

        f_dm = (
            _first_float(f_row, ("abs_delta_mae_m", "delta_mae_abs_m", "delta_mae_m"))
            if f_row is not None
            else None
        )
        f_dm = abs(f_dm) if f_dm is not None else None
        f_nf = (_first_int(f_row, ("nonfinite_count", "n_nonfinite")) or 0) if f_row is not None else 0
        if f_row is not None and _first_bool(f_row, ("all_finite",)) is False:
            f_nf = max(f_nf, 1)
        f_failed = _is_fidelity_failed(f_row) if f_row is not None else True
        if f_dm is not None and f_dm > TRT_ACCEL_DELTA_MAE_THRESHOLD_M:
            f_failed = True
        if f_nf > 0:
            f_failed = True
        f_prec = _classify_trt_precision(f_row) if f_row is not None else "failed"
        if f_failed:
            f_prec = "failed"
        flips = (
            _first_int(f_row, ("discrete_flip_count", "bin_flip_count", "flip_count"))
            if f_row is not None
            else None
        )

        fp16_diagnostics.append(
            {
                "config_id": cid,
                "label": disp_label,
                "probe_delta_mae_m": p_dm,
                "probe_nonfinite_count": p_nf,
                "probe_failed": p_failed,
                "final_delta_mae_m": f_dm,
                "final_nonfinite_count": f_nf,
                "final_failed": f_failed,
                "final_precision_class": f_prec,  # "fp16_requested_unverified_internal" | "fp32_protected_mixed" | "fp32_fallback" | "failed"
                "discrete_flip_count": flips,
            }
        )

    # ---- Panel (c)/(d): Thermal & Power trajectories for SAME (config_id, backend) on 15W & 10W ----
    thermal_pair: dict[str, dict[str, Any]] = {}
    selected_pair_cid: str | None = thermal_config
    selected_pair_bk: str | None = _canonical_backend(thermal_backend) if thermal_backend else None

    if thermal_trajectories is not None:
        # Strict validation: 15W and 10W MUST represent the same (config_id, backend)!
        pair_identities: set[tuple[str, str]] = set()
        for raw_mode, traj in thermal_trajectories.items():
            cmode = _canonical_mode(raw_mode)
            t_cid = str(traj.get("config_id", "")).strip()
            t_bk = _canonical_backend(str(traj.get("backend", "")).strip())
            if selected_pair_cid and t_cid and t_cid != selected_pair_cid:
                raise ValueError(
                    f"Thermal trajectory config_id mismatch for {cmode}: {t_cid!r} != {selected_pair_cid!r}"
                )
            if selected_pair_bk and t_bk and t_bk != selected_pair_bk:
                raise ValueError(
                    f"Thermal trajectory backend mismatch for {cmode}: {t_bk!r} != {selected_pair_bk!r}"
                )
            if t_cid and t_bk:
                pair_identities.add((t_cid, t_bk))
            thermal_pair[cmode] = dict(traj)
        if len(pair_identities) > 1:
            raise ValueError(
                f"Thermal comparison must use the same (config_id, backend) across 15W and 10W, "
                f"got {sorted(pair_identities)}"
            )
        if pair_identities:
            selected_pair_cid, selected_pair_bk = next(iter(pair_identities))
    else:
        # Discover matched (config_id, backend) across 15W and 10W from power_rows
        clean_power = _filter_non_duplicate_rows(power_rows)
        by_mode_pair: dict[str, dict[tuple[str, str], dict[str, Any]]] = {"15W": {}, "10W": {}}
        for r in clean_power:
            cm = _canonical_mode(_first_str(r, ("power_mode", "mode")))
            bk = _canonical_backend(_first_str(r, ("backend", "runtime_backend")))
            cid = _first_str(r, ("config_id",))
            if cm in by_mode_pair and cid and bk and (cid, bk) not in by_mode_pair[cm]:
                by_mode_pair[cm][(cid, bk)] = r

        shared_pairs = set(by_mode_pair["15W"].keys()) & set(by_mode_pair["10W"].keys())
        if selected_pair_cid and selected_pair_bk:
            chosen: tuple[str, str] | None = (selected_pair_cid, selected_pair_bk)
        else:
            preferred = (
                ("cpk_Q3_sparse", "trt_accel"),
                ("cpk_Q3_sparse", "gpu_static"),
                ("cpk_Q3_sparse", "cpu4"),
                ("cpk_Q3_full", "trt_accel"),
                ("cpk_Q3_full", "gpu_static"),
            )
            chosen = next((p for p in preferred if p in shared_pairs), None)
            if chosen is None and shared_pairs:
                chosen = sorted(shared_pairs)[0]

        if chosen is not None:
            selected_pair_cid, selected_pair_bk = chosen
            for cm in ("15W", "10W"):
                row = by_mode_pair[cm].get(chosen)
                if row is None:
                    continue
                idle_w = _first_float(row, ("idle_vdd_in_w", "idle_baseline_w", "idle_power_w", "idle_w"))
                idle_tj = _first_float(row, ("idle_tj_c", "idle_temp_c", "idle_tj_mean_c"))
                parsed_traj: dict[str, Any] | None = None
                if raw_root is not None:
                    # First try native jetson_runner.py raw attempt directory (sustained + 1 Hz + cooldown)
                    parsed_traj = _read_jetson_power_attempt_trajectory(
                        raw_root, cm, chosen[1], chosen[0]
                    )
                    if parsed_traj is None:
                        rel = _first_str(
                            row,
                            ("trajectory_json", "telemetry_csv", "telemetry_path", "raw_telemetry_relpath"),
                        )
                        candidates: list[Path] = []
                        if rel:
                            p_rel = Path(rel)
                            candidates.append(p_rel if p_rel.is_absolute() else raw_root / p_rel)
                        candidates.extend(
                            [
                                raw_root / cm / "power" / f"{chosen[0]}__{chosen[1]}_round1_telemetry.csv",
                                raw_root / cm / "power" / f"{chosen[0]}__{chosen[1]}_telemetry.csv",
                                raw_root / cm / "power" / f"{chosen[0]}__{chosen[1]}_telemetry.json",
                                raw_root / cm / "power" / chosen[1] / f"{chosen[0]}_round1.csv",
                            ]
                        )
                        for cand in candidates:
                            parsed_traj = _read_telemetry_trajectory_file(cand)
                            if parsed_traj is not None:
                                break
                if parsed_traj is not None:
                    if idle_w is None:
                        idle_w = _parse_optional_float(parsed_traj.get("idle_vdd_in_w"))
                    if idle_tj is None:
                        idle_tj = _parse_optional_float(parsed_traj.get("idle_tj_c"))
                cool_tgt = (
                    _parse_optional_float(parsed_traj.get("cooldown_target_tj_c"))
                    if parsed_traj is not None
                    else None
                )
                if cool_tgt is None and idle_tj is not None:
                    cool_tgt = idle_tj + COOLDOWN_DELTA_C
                entry: dict[str, Any] = {
                    "power_mode": cm,
                    "config_id": chosen[0],
                    "backend": chosen[1],
                    "idle_vdd_in_w": idle_w,
                    "idle_tj_c": idle_tj,
                    "cooldown_target_tj_c": cool_tgt,
                    "full_load_total_w": _first_float(
                        row, ("sustained_vdd_in_mean_w", "full_load_vdd_in_w", "full_load_total_w", "full_load_mean_w")
                    ),
                    "replay_1hz_total_w": _first_float(
                        row, ("replay_1hz_vdd_in_mean_w", "replay_1hz_vdd_in_w", "replay_1hz_total_w", "power_1hz_total_w")
                    ),
                    "replay_1hz_skipped": (
                        bool(parsed_traj.get("replay_1hz_skipped"))
                        if (parsed_traj is not None and "replay_1hz_skipped" in parsed_traj)
                        else (
                            _first_bool(
                                row, ("replay_1hz_skipped", "skipped_1hz", "skip_1hz_replay")
                            )
                            is True
                        )
                    ),
                    "peak_tj_c": _first_float(row, ("max_tj_c", "peak_tj_c", "tj_max_c")),
                    "has_raw_trajectory": parsed_traj is not None,
                    "t_s": parsed_traj["t_s"] if parsed_traj else [],
                    "vdd_in_w": parsed_traj["vdd_in_w"] if parsed_traj else [],
                    "tj_c": parsed_traj["tj_c"] if parsed_traj else [],
                    "phase": parsed_traj.get("phase", []) if parsed_traj else [],
                    "phase_spans_s": parsed_traj.get("phase_spans_s", {}) if parsed_traj else {},
                    "steady_spans_s": parsed_traj.get("steady_spans_s", {}) if parsed_traj else {},
                    "inter_phase_gaps_s": parsed_traj.get("inter_phase_gaps_s", {}) if parsed_traj else {},
                    "time_axis_mode": parsed_traj.get("time_axis_mode", "summary_only") if parsed_traj else "summary_only",
                }
                thermal_pair[cm] = entry

    # Ensure cooldown_target_tj_c is populated on direct-injected thermal_trajectories too
    for cm, entry in thermal_pair.items():
        if entry.get("cooldown_target_tj_c") is None and entry.get("idle_tj_c") is not None:
            entry["cooldown_target_tj_c"] = float(entry["idle_tj_c"]) + COOLDOWN_DELTA_C
        if "has_raw_trajectory" not in entry:
            entry["has_raw_trajectory"] = bool(entry.get("t_s"))

    return {
        "primary_config_id": primary_cid,
        "primary_series": primary_series,
        "representative_baselines": rep_baselines,
        "fp16_diagnostics": fp16_diagnostics,
        "trt_delta_mae_threshold_m": TRT_ACCEL_DELTA_MAE_THRESHOLD_M,
        "thermal_config_id": selected_pair_cid,
        "thermal_backend": selected_pair_bk,
        "thermal_trajectories": thermal_pair,
        "steady_state_window_s": (STEADY_STATE_START_S, STEADY_STATE_END_S),
        "cooldown_delta_c": COOLDOWN_DELTA_C,
    }


def load_summary_inputs(
    summary_dir: Path | str,
    *,
    raw_dir: Path | str | None = None,
    topic08_csv: Path | str = DEFAULT_TOPIC08_CSV,
    topic09_csv: Path | str = DEFAULT_TOPIC09_CSV,
    topic10_csv: Path | str = DEFAULT_TOPIC10_CSV,
    allow_failed_diagnostic: bool = False,
    allow_review_render: bool = False,
) -> dict[str, Any]:
    """Load and gate-check all audited Topic 11 deliverables using pure stdlib."""
    sdir = Path(summary_dir).resolve()
    rdir = Path(raw_dir).resolve() if raw_dir is not None else (sdir / "raw")

    summary = validate_summary_gate(
        sdir / "summary.json",
        allow_failed_diagnostic=allow_failed_diagnostic,
        allow_review_render=allow_review_render,
    )
    static_footprint = _read_csv_rows(sdir / "static_footprint.csv")
    fidelity_s5 = _read_csv_rows(sdir / "fidelity_s5_test.csv")
    latency_summary = _read_csv_rows(sdir / "latency_summary.csv")
    power_telemetry = _read_csv_rows(sdir / "power_telemetry.csv")
    historical_mae = load_q3_sparse_historical_mae(topic08_csv, topic09_csv, topic10_csv)

    return {
        "summary_dir": sdir,
        "raw_dir": rdir if rdir.is_dir() else None,
        "summary": summary,
        "static_footprint": static_footprint,
        "fidelity_s5": fidelity_s5,
        "latency_summary": latency_summary,
        "power_telemetry": power_telemetry,
        "historical_mae": historical_mae,
    }


def assert_figure_self_consistency(
    pareto_panels: list[dict[str, Any]],
    fig2_data: dict[str, Any],
    fig3_data: dict[str, Any],
) -> None:
    """Verify scientific & visual self-consistency invariants before rendering any PNG (§7.2)."""
    # 1. Figure 1: Pareto front strictly excludes proxies & CV-failed points; all points trace to Q3 keys
    for pnl in pareto_panels:
        pts = pnl.get("points", [])
        pt_cids = {str(p.get("config_id", "")) for p in pts}
        for p in pnl.get("pareto_front", []):
            if str(p.get("config_id", "")) not in pt_cids:
                raise ValueError(f"Fig 1 Pareto front member {p.get('config_id')!r} missing from panel points")
            if _is_authoritative_proxy_point(p):
                raise ValueError(f"Fig 1 self-consistency VIOLATION: proxy {p.get('config_id')!r} on Pareto front")
            if _is_cv_failed_point(p):
                raise ValueError(
                    f"Fig 1 self-consistency VIOLATION: CV-failed {p.get('config_id')!r} on comparable Pareto front"
                )
        for p in pnl.get("pareto_front_all_measured", []):
            if _is_authoritative_proxy_point(p):
                raise ValueError(
                    f"Fig 1 self-consistency VIOLATION: proxy {p.get('config_id')!r} on all-measured Pareto front"
                )

    # 2. Figure 2: zero-watt prevention & signed delta formatting check
    for bar in fig2_data.get("power_1hz_bars", []):
        tot_w = float(bar.get("total_power_w", 0.0))
        if not math.isfinite(tot_w) or tot_w <= 0.0:
            raise ValueError(f"Fig 2 self-consistency VIOLATION: non-positive 1 Hz bar {bar!r}")
        inc_w = bar.get("incremental_power_w")
        if inc_w is not None:
            fmt = _format_signed_delta(float(inc_w), 2)
            if "+-" in fmt or fmt == "-0.00":
                raise ValueError(f"Fig 2 self-consistency VIOLATION: malformed signed delta {fmt!r}")

    # 3. Figure 3: forbidden 'pure_fp16' precision claims & monotonic real-time trajectory check
    for d in fig3_data.get("fp16_diagnostics", []):
        pcls = str(d.get("final_precision_class", "")).lower()
        if "pure_fp16" in pcls or "pure fp16" in pcls:
            raise ValueError(f"Fig 3 self-consistency VIOLATION: forbidden precision class {pcls!r}")
    for mode, entry in (fig3_data.get("thermal_trajectories") or {}).items():
        ts = entry.get("t_s") or []
        for idx in range(1, len(ts)):
            if float(ts[idx]) < float(ts[idx - 1]) - 1e-6:
                raise ValueError(
                    f"Fig 3 self-consistency VIOLATION: non-monotonic thermal trajectory t_s in {mode} "
                    f"({ts[idx]} < {ts[idx - 1]})"
                )


# ---------------------------------------------------------------------------
# Lazy Matplotlib rendering helpers (NEVER imported at module top level)
# ---------------------------------------------------------------------------


def _style_axes(ax: Any, *, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(colors="#222222", labelsize=8.6)
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.55, color="#D6D6D6", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def _compute_pareto_label_offsets(
    points: list[dict[str, Any]],
    *,
    x_lo: float | None = None,
    x_hi: float | None = None,
    y_lo: float | None = None,
    y_hi: float | None = None,
    labels: dict[str, str] | None = None,
) -> dict[str, tuple[float, float, str, str]]:
    """Deterministic 2D bounding-box anti-overlap label placement (dx_pt, dy_pt, ha, va)."""
    if not points:
        return {}
    log_xs = [math.log10(max(float(p["latency_ms"]), 1e-3)) for p in points]
    ys = [float(p["mae_m"]) for p in points]

    lx_min = math.log10(max(x_lo, 1e-3)) if (x_lo is not None and x_lo > 0.0) else (min(log_xs) - 0.25)
    lx_max = math.log10(max(x_hi, 1e-3)) if (x_hi is not None and x_hi > 0.0) else (max(log_xs) + 0.35)
    x_span = max(lx_max - lx_min, 1.0)

    yv_min = float(y_lo) if y_lo is not None else (min(ys) - 30.0)
    yv_max = float(y_hi) if y_hi is not None else (max(ys) + 42.0)
    y_span = max(yv_max - yv_min, 30.0)

    # Approximate single-panel inner dimensions in pt (17.6 in / 3 cols, 6.6 in tall)
    panel_w_pt = 365.0
    panel_h_pt = 290.0

    def _rect_overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ix = min(a[2], b[2]) - max(a[0], b[0])
        iy = min(a[3], b[3]) - max(a[1], b[1])
        return max(0.0, ix) * max(0.0, iy)

    # Obstacles: bottom-left front disclosure box, 1000 ms deadline header, and plotted markers
    obstacles: list[tuple[float, float, float, float]] = [
        (0.0, 0.0, 0.50, 0.165),  # Pareto disclosure box
    ]
    nx_dead = (math.log10(REALTIME_DEADLINE_MS) - lx_min) / x_span
    if 0.0 <= nx_dead <= 1.0:
        obstacles.append((max(0.0, nx_dead - 0.17), 0.85, min(1.0, nx_dead + 0.03), 1.0))

    marker_boxes: list[tuple[float, float, float, float]] = []
    for i, pt in enumerate(points):
        nx_p = (log_xs[i] - lx_min) / x_span
        ny_p = (ys[i] - yv_min) / y_span
        r_pt = 0.5 * math.sqrt(_bubble_size_pt2(float(pt.get("footprint_mib", 1.0)))) + 2.5
        rx = r_pt / panel_w_pt
        ry = r_pt / panel_h_pt
        marker_boxes.append((nx_p - rx, ny_p - ry, nx_p + rx, ny_p + ry))

    candidate_slots: tuple[tuple[float, float, str, str], ...] = (
        (10.0, 8.0, "left", "bottom"),
        (10.0, -9.0, "left", "top"),
        (-10.0, 8.0, "right", "bottom"),
        (-10.0, -9.0, "right", "top"),
        (0.0, 14.0, "center", "bottom"),
        (0.0, -15.0, "center", "top"),
        (16.0, 20.0, "left", "bottom"),
        (-16.0, 20.0, "right", "bottom"),
        (16.0, -21.0, "left", "top"),
        (-16.0, -21.0, "right", "top"),
        (24.0, 0.0, "left", "center"),
        (-24.0, 0.0, "right", "center"),
        (8.0, 32.0, "left", "bottom"),
        (-8.0, 32.0, "right", "bottom"),
        (8.0, -32.0, "left", "top"),
        (-8.0, -32.0, "right", "top"),
        (30.0, 36.0, "left", "bottom"),
        (-30.0, 36.0, "right", "bottom"),
        (30.0, -36.0, "left", "top"),
        (-30.0, -36.0, "right", "top"),
        (-12.0, 46.0, "right", "bottom"),
        (12.0, 46.0, "left", "bottom"),
        (-40.0, 16.0, "right", "bottom"),
        (40.0, 16.0, "left", "bottom"),
        (0.0, 52.0, "center", "bottom"),
        (0.0, -45.0, "center", "top"),
    )

    # Place dense / multi-line cluster labels first so they get clean slots
    def _sort_key(i: int) -> tuple[int, float, float]:
        cid = str(points[i]["config_id"])
        txt = (labels or {}).get(cid, str(points[i].get("short_label", cid)))
        has_nl = 0 if ("\n" in txt) else 1
        return (has_nl, ys[i], log_xs[i])

    order = sorted(range(len(points)), key=_sort_key)
    placed_boxes: list[tuple[float, float, float, float]] = []
    offsets: dict[str, tuple[float, float, str, str]] = {}

    for idx in order:
        pt = points[idx]
        cid = str(pt["config_id"])
        txt = (labels or {}).get(cid, str(pt.get("short_label", cid)))
        lines = txt.split("\n")
        max_chars = max((len(ln) for ln in lines), default=8)
        n_lines = max(1, len(lines))
        box_w = (max_chars * 4.25 + 6.0) / panel_w_pt
        box_h = (n_lines * 10.5 + 4.0) / panel_h_pt

        nx_p = (log_xs[idx] - lx_min) / x_span
        ny_p = (ys[idx] - yv_min) / y_span

        best_slot = candidate_slots[0]
        best_cost = float("inf")
        best_box = (nx_p, ny_p, nx_p + box_w, ny_p + box_h)

        for dx, dy, ha, va in candidate_slots:
            ax_x = nx_p + dx / panel_w_pt
            ax_y = ny_p + dy / panel_h_pt
            if ha == "left":
                bx0, bx1 = ax_x, ax_x + box_w
            elif ha == "right":
                bx0, bx1 = ax_x - box_w, ax_x
            else:
                bx0, bx1 = ax_x - 0.5 * box_w, ax_x + 0.5 * box_w

            if va == "bottom":
                by0, by1 = ax_y, ax_y + box_h
            elif va == "top":
                by0, by1 = ax_y - box_h, ax_y
            else:
                by0, by1 = ax_y - 0.5 * box_h, ax_y + 0.5 * box_h

            cand_box = (bx0, by0, bx1, by1)
            cost = 0.0012 * math.hypot(dx, dy)

            # Heavy penalty for crossing any panel boundary
            if bx0 < 0.015:
                cost += 50.0 + 400.0 * (0.015 - bx0)
            if bx1 > 0.985:
                cost += 50.0 + 400.0 * (bx1 - 0.985)
            if by0 < 0.025:
                cost += 50.0 + 400.0 * (0.025 - by0)
            if by1 > 0.975:
                cost += 50.0 + 400.0 * (by1 - 0.975)

            # Overlap with already placed labels (with tiny padding)
            padded = (bx0 - 0.008, by0 - 0.008, bx1 + 0.008, by1 + 0.008)
            for pb in placed_boxes:
                ov = _rect_overlap_area(padded, pb)
                if ov > 0.0:
                    cost += 20.0 + 5000.0 * ov

            # Overlap with static obstacles (front box, 1000 ms deadline text)
            for ob in obstacles:
                ov = _rect_overlap_area(cand_box, ob)
                if ov > 0.0:
                    cost += 12.0 + 3000.0 * ov

            # Overlap with plotted data markers
            for mb in marker_boxes:
                ov = _rect_overlap_area(cand_box, mb)
                if ov > 0.0:
                    cost += 4.0 + 1800.0 * ov

            if cost < best_cost:
                best_cost = cost
                best_slot = (dx, dy, ha, va)
                best_box = cand_box

        placed_boxes.append(best_box)
        offsets[cid] = best_slot
    return offsets


def _stamp_review_banner(fig: Any, review_banner: str | None) -> None:
    """Stamp an unambiguous visual banner when rendering from a FAIL / review-only summary."""
    if not review_banner:
        return
    fig.text(
        0.5,
        0.998,
        review_banner,
        ha="center",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color="white",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": COLOR_ALERT_RED, "edgecolor": "#5A0A14", "lw": 0.9},
        zorder=20,
    )


def _render_figure1(
    panels: list[dict[str, Any]],
    out_path: Path,
    *,
    pareto_mode: str,
    dpi: int = 300,
    review_banner: str | None = None,
) -> None:
    """Render Figure 1: Q3 12.5% accuracy-latency-footprint Pareto panels (M-BLK-10, F13b/c/d)."""
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt

    n_panels = max(1, len(panels))
    fig_w = 17.6 if n_panels >= 3 else 13.6
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, 6.6), sharey=True)
    if n_panels == 1:
        axes = [axes]

    all_maes = [float(pt["mae_m"]) for pnl in panels for pt in pnl["points"]]
    y_lo = max(0.0, (min(all_maes) - 36.0) if all_maes else 40.0)
    y_hi = (max(all_maes) + 46.0) if all_maes else 340.0

    for idx, (ax, pnl) in enumerate(zip(axes, panels)):
        pts: list[dict[str, Any]] = pnl["points"]
        front_comp: list[dict[str, Any]] = pnl["pareto_front"]
        front_all: list[dict[str, Any]] = pnl.get(
            "pareto_front_all_measured",
            compute_empirical_pareto_front(pts, exclude_cv_failed=False),
        )
        front_3d_comp: list[dict[str, Any]] = pnl.get("pareto_front_3d", [])
        title: str = pnl["title"]

        _style_axes(ax, grid_axis="both")
        ax.set_xscale("log")

        if not pts:
            ax.text(
                0.5,
                0.5,
                "No qualifying Q3 records\nfor this backend",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9.5,
                color=COLOR_SLATE,
                style="italic",
            )
            ax.set_title(title, fontsize=10.4, fontweight="bold", pad=8)
            ax.set_xlabel("End-to-End Latency (ms, log scale)", fontsize=9.2)
            if idx == 0:
                ax.set_ylabel("Historical Q3 12.5% Sparse MAE (m)", fontsize=9.5)
            continue

        lats = [float(p["latency_ms"]) for p in pts]
        x_lo = min(min(lats) * 0.55, 0.8)
        x_hi = max(max(lats) * 2.1, REALTIME_DEADLINE_MS * 1.45)

        # Real-time 1,000 ms deadline line & shaded overrun zone
        ax.axvspan(REALTIME_DEADLINE_MS, x_hi, color="#FDECEC", alpha=0.55, zorder=0)
        ax.axvline(
            REALTIME_DEADLINE_MS,
            color=COLOR_ALERT_RED,
            linestyle="--",
            linewidth=1.4,
            zorder=2,
        )
        ax.text(
            REALTIME_DEADLINE_MS * 0.92,
            y_hi - 0.03 * (y_hi - y_lo),
            "1,000 ms\ndeadline",
            ha="right",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color=COLOR_ALERT_RED,
            zorder=6,
        )

        # All-measured non-proxy 2D frontier (dashed amber when it differs from CV-passing comparable front)
        comp_ids = [p["config_id"] for p in front_comp]
        all_ids = [p["config_id"] for p in front_all]
        if all_ids != comp_ids and len(front_all) >= 2:
            ax.plot(
                [float(p["latency_ms"]) for p in front_all],
                [float(p["mae_m"]) for p in front_all],
                color=COLOR_AMBER,
                linestyle="--",
                linewidth=1.6,
                alpha=0.90,
                zorder=3,
            )

        # Comparable CV-passing 2D empirical Pareto front (STRICTLY excludes proxies & CV>=10% FAIL!)
        if len(front_comp) >= 2:
            fx = [float(p["latency_ms"]) for p in front_comp]
            fy = [float(p["mae_m"]) for p in front_comp]
            ax.plot(
                fx,
                fy,
                color=COLOR_BLUE,
                linestyle="-",
                linewidth=1.9,
                alpha=0.88,
                zorder=3,
            )
        elif len(front_comp) == 1:
            ax.scatter(
                [float(front_comp[0]["latency_ms"])],
                [float(front_comp[0]["mae_m"])],
                s=_bubble_size_pt2(float(front_comp[0]["footprint_mib"])) + 95.0,
                facecolors="none",
                edgecolors=COLOR_BLUE,
                linewidths=1.4,
                linestyle="--",
                zorder=3,
            )

        # Plot points strictly by point_class + prominent CV-fail halo (F13d)
        for pt in pts:
            lat = float(pt["latency_ms"])
            mae = float(pt["mae_m"])
            s_pt2 = _bubble_size_pt2(float(pt["footprint_mib"]))
            col = str(pt["color"])
            pclass = str(pt["point_class"])
            is_cpk = pt["method"] == "CPK-Net"
            cv_fail = _is_cv_failed_point(pt)

            if pclass == "direct_sparse":
                ax.scatter(
                    [lat],
                    [mae],
                    s=s_pt2,
                    marker="o",
                    facecolor=col,
                    edgecolor="#111111",
                    linewidths=1.5 if is_cpk else 1.0,
                    alpha=0.92,
                    zorder=5 if is_cpk else 4,
                )
            elif pclass == "density_independent":
                ax.scatter(
                    [lat],
                    [mae],
                    s=s_pt2,
                    marker="D",
                    facecolor=col,
                    edgecolor="#111111",
                    linewidths=1.1,
                    alpha=0.88,
                    zorder=4,
                )
            else:
                # Isomorphic full-density latency proxy -> hollow open square
                ax.scatter(
                    [lat],
                    [mae],
                    s=s_pt2,
                    marker="s",
                    facecolor="white",
                    edgecolor=col,
                    linewidths=1.7,
                    alpha=0.95,
                    zorder=4,
                )

            if cv_fail:
                ax.scatter(
                    [lat],
                    [mae],
                    s=s_pt2 + 125.0,
                    marker="o",
                    facecolors="none",
                    edgecolors=COLOR_ALERT_RED,
                    linewidths=1.9,
                    linestyle="--",
                    zorder=6,
                )

        # Smart non-overlapping annotations (explicitly tagging CV>=10% FAIL)
        point_labels: dict[str, str] = {}
        for pt in pts:
            fp_mib = float(pt["footprint_mib"])
            fp_txt = f"{fp_mib:.2f}" if fp_mib < 2.0 else f"{fp_mib:.1f}"
            cv_fail = _is_cv_failed_point(pt)
            cv_val = _parse_optional_float(pt.get("cv"))
            cv_tag = f"\n[CV={cv_val * 100.0:.1f}% FAIL]" if (cv_fail and cv_val is not None) else ("\n[CV FAIL]" if cv_fail else "")
            point_labels[str(pt["config_id"])] = f"{pt['short_label']} ({fp_txt} MiB){cv_tag}"

        offsets = _compute_pareto_label_offsets(
            pts, x_lo=x_lo, x_hi=x_hi, y_lo=y_lo, y_hi=y_hi, labels=point_labels
        )
        for pt in pts:
            cid = str(pt["config_id"])
            dx, dy, ha, va = offsets.get(cid, (10.0, 8.0, "left", "bottom"))
            cv_fail = _is_cv_failed_point(pt)
            lbl = point_labels[cid]
            is_cpk = pt["method"] == "CPK-Net"
            txt_col = COLOR_ALERT_RED if cv_fail else (COLOR_BLUE if is_cpk else "#222222")
            ax.annotate(
                lbl,
                xy=(float(pt["latency_ms"]), float(pt["mae_m"])),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=7.0 if not is_cpk else 7.6,
                fontweight="bold" if (is_cpk or cv_fail) else "normal",
                color=txt_col,
                arrowprops={"arrowstyle": "-", "color": COLOR_ALERT_RED if cv_fail else "#999999", "lw": 0.6, "shrinkA": 0, "shrinkB": 3},
                zorder=7,
            )

        # Explicit 2D vs 3D frontier member disclosure box (M-BLK-10)
        f2_comp_lbl = ", ".join(p["short_label"] for p in front_comp) or "none"
        f2_all_lbl = ", ".join(p["short_label"] for p in front_all) or "none"
        f3_comp_lbl = ", ".join(p["short_label"] for p in front_3d_comp) or "n/a"
        front_lines = [
            f"2D CV-pass front: {f2_comp_lbl}",
            f"3D CV-pass front: {f3_comp_lbl}",
        ]
        if all_ids != comp_ids:
            front_lines.insert(1, f"2D all-meas. front: {f2_all_lbl}")
        ax.text(
            0.02,
            0.025,
            "\n".join(front_lines),
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=6.5,
            color="#222222",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FAFAFA", "edgecolor": "#C0C0C0", "lw": 0.6},
            zorder=8,
        )

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax.set_xlabel("End-to-End Latency (ms, log scale)", fontsize=9.2)
        if idx == 0:
            ax.set_ylabel("Historical Q3 12.5% Sparse MAE (m)", fontsize=9.5)

    # Shared classification + dual empirical Pareto + CV warning + footprint bubble-size legend
    class_handles = [
        mlines.Line2D(
            [], [], marker="o", linestyle="None", markersize=8.0,
            markerfacecolor=COLOR_BLUE, markeredgecolor="#111111", markeredgewidth=1.1,
            label="Direct measured Q3 12.5% sparse (CPK-Net, CPK-Base, GRNN)",
        ),
        mlines.Line2D(
            [], [], marker="D", linestyle="None", markersize=7.5,
            markerfacecolor=COLOR_DARK_GRAY, markeredgecolor="#111111", markeredgewidth=1.0,
            label="Density-independent (Bartlett MFP, T09 mae_100pct_m)",
        ),
        mlines.Line2D(
            [], [], marker="s", linestyle="None", markersize=8.0,
            markerfacecolor="white", markeredgecolor=COLOR_VERMILION, markeredgewidth=1.7,
            label="Isomorphic 100% latency proxy (excl. from all Pareto fronts)",
        ),
        mlines.Line2D(
            [], [], marker="o", linestyle="None", markersize=9.5,
            markerfacecolor="none", markeredgecolor=COLOR_ALERT_RED, markeredgewidth=1.8,
            label="Repeatability FAIL (CV ≥ 10%, excl. from comparable front)",
        ),
        mlines.Line2D(
            [], [], color=COLOR_BLUE, linestyle="-", linewidth=1.9,
            label="2D Pareto front (comparable CV < 10%, non-proxy)",
        ),
        mlines.Line2D(
            [], [], color=COLOR_AMBER, linestyle="--", linewidth=1.6,
            label="2D Pareto front (all measured non-proxy, incl. CV FAIL)",
        ),
        mlines.Line2D(
            [], [], color=COLOR_ALERT_RED, linestyle="--", linewidth=1.4,
            label="1,000 ms real-time update deadline",
        ),
    ]
    size_handles = [
        mlines.Line2D(
            [], [], marker="o", linestyle="None",
            markersize=math.sqrt(_bubble_size_pt2(val)),
            markerfacecolor="#E0E6EC", markeredgecolor="#444444", markeredgewidth=0.9,
            label=lbl,
        )
        for val, lbl in ((0.7, "≤1 MiB"), (10.0, "10 MiB"), (50.0, "50 MiB"), (150.0, "150 MiB"))
    ]

    fig.legend(
        handles=class_handles,
        loc="lower center",
        bbox_to_anchor=(0.34, -0.06),
        ncol=2,
        fontsize=7.6,
        frameon=True,
        title="Point Classification & Frontiers (T08 bs=16 wo_bc_backbone; T09 mae_100pct_m; T10 3-seed mean; 2D & 3D computed separately)",
        title_fontsize=7.7,
    )
    fig.legend(
        handles=size_handles,
        loc="lower center",
        bbox_to_anchor=(0.83, -0.055),
        ncol=4,
        fontsize=7.8,
        frameon=True,
        borderpad=1.15,
        labelspacing=1.2,
        handlelength=2.4,
        handletextpad=0.95,
        columnspacing=1.45,
        title="FP32 Active Footprint (area ∝ MiB; min glyph ≤6 MiB)\n",
        title_fontsize=7.9,
    )

    fig.suptitle(
        f"Topic 11 ({pareto_mode}): Q3 12.5% Sparse Accuracy–Latency–Footprint Pareto Trade-off on Jetson Orin NX",
        fontsize=12.0,
        fontweight="bold",
        y=0.955 if review_banner else 0.985,
    )
    _stamp_review_banner(fig, review_banner)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86 if review_banner else 0.88, bottom=0.27, wspace=0.12)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure2(
    data: dict[str, Any],
    out_path: Path,
    *,
    dpi: int = 300,
    review_banner: str | None = None,
) -> None:
    """Render Figure 2: 15 W vs 10 W stage latency breakdown, full-load energy, and 1 Hz board power (M-BLK-09)."""
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    lat_rows: list[dict[str, Any]] = data["latency_breakdown"]
    energy_bars: list[dict[str, Any]] = data["energy_bars"]
    power_1hz_bars: list[dict[str, Any]] = data["power_1hz_bars"]
    power_1hz_skipped: list[dict[str, Any]] = data["power_1hz_skipped"]
    idle_w_map: dict[str, float | None] = data["idle_baselines_w"]

    lat_index: dict[tuple[str, str, str], dict[str, Any]] = {
        (r["power_mode"], r["backend"], r["config_id"]): r for r in lat_rows
    }

    fig, axes = plt.subplots(2, 2, figsize=(17.6, 12.2))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    stage_colors = (
        ("stage_a_ms", "Stage A: Acoustic Frontend", COLOR_TEAL),
        ("stage_b_ms", "Stage B: Transfer & Sync", COLOR_SKY),
        ("stage_c_ms", "Stage C: Inference / Search", COLOR_AMBER),
        ("overhead_gap_ms", "Overhead / Sync Gap", COLOR_SLATE),
    )

    def _draw_stacked_latency_panel(
        ax: Any,
        row_specs: list[tuple[str, str, str]],  # (config_id, backend, y_label)
        title: str,
        *,
        divider_before_backend: str | None = None,
        divider_note: str | None = None,
    ) -> None:
        _style_axes(ax, grid_axis="x")
        active_specs = [
            sp
            for sp in row_specs
            if ("15W", sp[1], sp[0]) in lat_index or ("10W", sp[1], sp[0]) in lat_index
        ]
        if not active_specs:
            ax.text(
                0.5, 0.5, "No latency breakdown records available",
                transform=ax.transAxes, ha="center", va="center", color=COLOR_SLATE, style="italic",
            )
            ax.set_title(title, fontsize=10.4, fontweight="bold", pad=8)
            return

        y_positions = list(range(len(active_specs)))
        bar_h = 0.36
        max_x = 0.0
        div_y: float | None = None

        for idx, (cid, bk, _ylbl) in enumerate(active_specs):
            if divider_before_backend and div_y is None and bk == divider_before_backend and idx > 0:
                div_y = idx - 0.5
            for mode, dy, hatch, alpha, m_tag in (
                ("15W", -0.19, "", 0.92, "15W"),
                ("10W", +0.19, "///", 0.68, "10W"),
            ):
                rec = lat_index.get((mode, bk, cid))
                if rec is None:
                    continue
                left = 0.0
                for key, _lbl, col in stage_colors:
                    val = max(0.0, float(rec.get(key, 0.0)))
                    if val > 0.0:
                        ax.barh(
                            idx + dy,
                            val,
                            height=bar_h,
                            left=left,
                            color=col,
                            alpha=alpha,
                            edgecolor="#222222",
                            linewidth=0.45,
                            hatch=hatch,
                            zorder=3,
                        )
                        left += val
                tot = float(rec["total_mean_ms"])
                max_x = max(max_x, max(left, tot))
                ax.text(
                    max(left, tot) + max(0.4, 0.015 * max(max_x, 10.0)),
                    idx + dy,
                    f"{tot:.1f} ms ({m_tag})",
                    va="center",
                    ha="left",
                    fontsize=6.8,
                    color="#222222",
                    zorder=5,
                )

        if div_y is not None:
            ax.axhline(div_y, color=COLOR_NAVY, linestyle="--", linewidth=1.1, zorder=4)
            if divider_note:
                ax.text(
                    0.99,
                    div_y - 0.08,
                    divider_note,
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="bottom",
                    fontsize=6.6,
                    fontweight="bold",
                    color=COLOR_NAVY,
                )

        if max_x >= 350.0:
            ax.axvline(
                REALTIME_DEADLINE_MS,
                color=COLOR_ALERT_RED,
                linestyle="--",
                linewidth=1.3,
                zorder=4,
            )
            ax.text(
                REALTIME_DEADLINE_MS,
                -0.65,
                "1,000 ms",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=COLOR_ALERT_RED,
            )

        ax.set_yticks(y_positions)
        ax.set_yticklabels([sp[2] for sp in active_specs], fontsize=7.8)
        ax.invert_yaxis()
        ax.set_xlim(0.0, max(max_x * 1.35, 10.0))
        ax.set_xlabel("Mean End-to-End Latency Breakdown (ms)", fontsize=9.1)
        ax.set_title(title, fontsize=10.1, fontweight="bold", pad=8)

    # Panel (a): CPU 4T + explicitly separated CPK-Net CPU 1T block (M-BLK-09)
    cpu_specs = [(cid, "cpu4", f"{lbl} [cpu4]") for cid, lbl in BREAKDOWN_CONFIG_ORDER] + [
        ("cpk_Q3_sparse", "cpu1", "CPK-Net Q3 12.5% [cpu1]"),
        ("cpk_Q3_full", "cpu1", "CPK-Net Q3 100% [cpu1]"),
        ("cpk_Q1_sparse", "cpu1", "CPK-Net Q1 12.5% [cpu1]"),
        ("cpk_Q1_full", "cpu1", "CPK-Net Q1 100% [cpu1]"),
    ]
    _draw_stacked_latency_panel(
        ax_a,
        cpu_specs,
        "(a) ARM CPU Stage Latency (cpu4 vs separated CPK cpu1; 15 W solid / 10 W hatched)",
        divider_before_backend="cpu1",
        divider_note="Below: CPK cpu1 (1T) — external cpu1 power unmeasured",
    )

    # Panel (b): GPU Static/Native & TRT Accel breakdown (15 W vs 10 W)
    gpu_trt_specs: list[tuple[str, str, str]] = []
    for cid, lbl in (
        ("cpk_Q3_sparse", "CPK-Net Q3 12.5%"),
        ("cpk_Q3_full", "CPK-Net Q3 100%"),
        ("cpk_Q1_sparse", "CPK-Net Q1 12.5%"),
        ("cpk_Q1_full", "CPK-Net Q1 100%"),
    ):
        gpu_trt_specs.append((cid, "gpu_static", f"{lbl} [GPU static]"))
        gpu_trt_specs.append((cid, "trt_accel", f"{lbl} [TRT accel]"))
    for cid, lbl in (
        ("base_Q3_sparse", "CPK-Base Q3 12.5%"),
        ("freq_Q3_full", "Freq. Conf. (LD) Q3"),
        ("mtcl_1dom_Q3_full", "MTCL (1-dom.) Q3"),
        ("mtcl_ft_Q3_full", "MTCL-Net (FT) Q3"),
        ("niu_Q3_full", "Niu-FNN Q3"),
        ("ld_Q3_full", "LD-1D-CNN (FT) Q3"),
        ("aca_Q3_full", "ACA-Net (21-el) Q3"),
        ("grnn_Q3_sparse", "GRNN Q3 12.5%"),
        ("bartlett_Q3_fixed", "Bartlett MFP Q3"),
    ):
        bk = "gpu_native" if cid.startswith(NON_TRT_CONFIG_PREFIXES) else "trt_accel"
        tag = "GPU native" if bk == "gpu_native" else "TRT accel"
        gpu_trt_specs.append((cid, bk, f"{lbl} [{tag}]"))

    _draw_stacked_latency_panel(
        ax_b,
        gpu_trt_specs,
        "(b) GPU Static/Native & TensorRT Accel Stage Breakdown (15 W vs 10 W)",
    )

    # Stage legend shared above top panels
    stage_handles = [
        mpatches.Patch(facecolor=col, edgecolor="#222222", linewidth=0.5, label=lbl)
        for _k, lbl, col in stage_colors
    ] + [
        mpatches.Patch(facecolor="#CCCCCC", edgecolor="#222222", linewidth=0.5, label="15 W (solid)"),
        mpatches.Patch(facecolor="#CCCCCC", edgecolor="#222222", linewidth=0.5, hatch="///", label="10 W (hatched)"),
    ]
    ax_b.legend(handles=stage_handles, loc="lower right", fontsize=7.4, frameon=True, ncol=2)

    # ---- Build canonical slot list for Panels (c) and (d) (NO random alphabetical overflow; CPK cpu1 separated!) ----
    energy_idx = {(r["power_mode"], r["backend"], r["config_id"]): r for r in energy_bars}
    hz1_idx = {(r["power_mode"], r["backend"], r["config_id"]): r for r in power_1hz_bars}
    skip_idx = {(r["power_mode"], r["backend"], r["config_id"]): r for r in power_1hz_skipped}

    primary_power_slots: list[tuple[str, str, str]] = [
        ("cpk_Q3_sparse", "trt_accel", "CPK Q3 12.5% TRT"),
        ("cpk_Q3_sparse", "gpu_static", "CPK Q3 12.5% GPU-S"),
        ("cpk_Q3_sparse", "cpu4", "CPK Q3 12.5% CPU4"),
        ("cpk_Q3_full", "trt_accel", "CPK Q3 100% TRT"),
        ("cpk_Q3_full", "cpu4", "CPK Q3 100% CPU4"),
        ("cpk_Q1_sparse", "trt_accel", "CPK Q1 12.5% TRT"),
        ("cpk_Q1_sparse", "cpu4", "CPK Q1 12.5% CPU4"),
        ("base_Q3_sparse", "trt_accel", "Base Q3 12.5% TRT"),
        ("freq_Q3_full", "trt_accel", "FreqC Q3 TRT"),
        ("mtcl_ft_Q3_full", "trt_accel", "MTCL-FT TRT"),
        ("ld_Q3_full", "trt_accel", "LD-FT TRT"),
        ("aca_Q3_full", "trt_accel", "ACA-21 TRT"),
        ("aca_Q3_full", "cpu4", "ACA-21 CPU4"),
        ("grnn_Q3_sparse", "gpu_native", "GRNN 12.5% GPU"),
        ("bartlett_Q3_fixed", "gpu_native", "Bartlett GPU"),
        ("bartlett_Q3_fixed", "cpu4", "Bartlett CPU4"),
    ]
    cpk_cpu1_power_slots: list[tuple[str, str, str]] = [
        ("cpk_Q3_sparse", "cpu1", "CPK Q3 12.5% CPU1"),
        ("cpk_Q3_full", "cpu1", "CPK Q3 100% CPU1"),
        ("cpk_Q1_sparse", "cpu1", "CPK Q1 12.5% CPU1"),
        ("cpk_Q1_full", "cpu1", "CPK Q1 100% CPU1"),
    ]
    present_slots_set = {
        (cid, bk)
        for (_m, bk, cid) in set(energy_idx.keys()) | set(hz1_idx.keys()) | set(skip_idx.keys())
    }
    power_slots: list[tuple[str, str, str]] = [
        sp for sp in primary_power_slots if (sp[0], sp[1]) in present_slots_set
    ] + [
        sp for sp in cpk_cpu1_power_slots if (sp[0], sp[1]) in present_slots_set
    ]
    if not power_slots:
        for cid, bk in sorted(present_slots_set)[:16]:
            short_c = BREAKDOWN_LABEL_MAP.get(cid, cid).replace(" ", "\n", 1)
            power_slots.append((cid, bk, f"{short_c}\n[{bk}]"))

    def _find_cpu1_divider(slots: list[tuple[str, str, str]]) -> float | None:
        for i, sp in enumerate(slots):
            if sp[1] == "cpu1" and i > 0:
                return i - 0.5
        return None

    # ---- Panel (c): Sustained Full-Load Signed Incremental & Total Energy per Window (mJ/window) ----
    _style_axes(ax_c, grid_axis="y")
    e_slots = [
        sp
        for sp in power_slots
        if ("15W", sp[1], sp[0]) in energy_idx or ("10W", sp[1], sp[0]) in energy_idx
    ]
    if not e_slots:
        ax_c.text(
            0.5, 0.5, "No measured full-load energy telemetry available",
            transform=ax_c.transAxes, ha="center", va="center", color=COLOR_SLATE, style="italic",
        )
    else:
        xs = list(range(len(e_slots)))
        bw = 0.36
        all_inc_vals: list[float] = []
        all_tot_vals: list[float] = []
        for i, (cid, bk, _lbl) in enumerate(e_slots):
            for mode, dx, col in (("15W", -0.19, COLOR_BLUE), ("10W", +0.19, COLOR_PURPLE)):
                rec = energy_idx.get((mode, bk, cid))
                if rec is None:
                    continue  # Strictly omit unmeasured bars!
                val = float(rec["energy_mj_per_window"])
                tot_e = rec.get("total_energy_mj_per_window")
                all_inc_vals.append(val)
                if tot_e is not None and math.isfinite(float(tot_e)) and float(tot_e) > 0.0:
                    all_tot_vals.append(float(tot_e))
                ax_c.bar(
                    i + dx,
                    val,
                    width=bw,
                    color=col,
                    alpha=0.88,
                    edgecolor="#1A1A1A",
                    linewidth=0.6,
                    zorder=3,
                )
                if tot_e is not None and math.isfinite(float(tot_e)) and float(tot_e) > 0.0:
                    ax_c.scatter(
                        [i + dx],
                        [float(tot_e)],
                        marker="D",
                        s=22.0,
                        facecolor="white",
                        edgecolor=col,
                        linewidths=1.1,
                        zorder=5,
                    )
                txt = (
                    _format_signed_delta(val, 1)
                    if val < 0.0 or abs(val) < 1.0
                    else (f"{val:.1f}" if val < 100.0 else f"{val:.0f}")
                )
                tot_close_above = (
                    val > 0.0
                    and tot_e is not None
                    and math.isfinite(float(tot_e))
                    and float(tot_e) >= val
                    and (float(tot_e) / val) <= 2.3
                )
                if tot_close_above and val >= 20.0:
                    va_align = "top"
                    y_off = -4.0
                    txt_col = "white"
                    txt_fw = "bold"
                else:
                    va_align = "bottom" if val >= 0.0 else "top"
                    y_off = 3.0 if val >= 0.0 else -3.0
                    txt_col = "#222222"
                    txt_fw = "normal"
                ax_c.annotate(
                    txt,
                    xy=(i + dx, val),
                    xytext=(0.0, y_off),
                    textcoords="offset points",
                    ha="center",
                    va=va_align,
                    fontsize=6.0,
                    fontweight=txt_fw,
                    color=txt_col,
                    rotation=90 if len(e_slots) > 8 else 0,
                    zorder=6,
                )

        has_nonpos = any(v <= 0.0 for v in all_inc_vals)
        combined_vals = all_inc_vals + all_tot_vals
        pos_vals = [v for v in combined_vals if v > 0.0]
        if not has_nonpos and pos_vals and (max(pos_vals) / min(pos_vals) > 25.0):
            ax_c.set_yscale("log")
            ax_c.set_ylim(min(pos_vals) * 0.55, max(pos_vals) * 3.2)
        elif combined_vals:
            lo_e = min(0.0, min(combined_vals) * 1.32)
            hi_e = max(1.0, max(combined_vals) * 1.32)
            ax_c.set_ylim(lo_e, hi_e)
            if has_nonpos:
                ax_c.axhline(0.0, color="#222222", linewidth=0.9, zorder=2)

        c_div = _find_cpu1_divider(e_slots)
        if c_div is not None:
            ax_c.axvline(c_div, color=COLOR_NAVY, linestyle="--", linewidth=1.1, zorder=4)
            ax_c.text(
                c_div + 0.15,
                0.97,
                "CPK cpu1\n(ext. cpu1 unmeasured)",
                transform=ax_c.get_xaxis_transform(),
                ha="left",
                va="top",
                fontsize=6.3,
                fontweight="bold",
                color=COLOR_NAVY,
            )

        ax_c.set_xticks(xs)
        ax_c.set_xticklabels(
            [sp[2] for sp in e_slots],
            fontsize=6.9,
            rotation=38,
            ha="right",
            rotation_mode="anchor",
        )
        e_handles = [
            mpatches.Patch(facecolor=COLOR_BLUE, edgecolor="#1A1A1A", label="15 W incremental energy (bar)"),
            mpatches.Patch(facecolor=COLOR_PURPLE, edgecolor="#1A1A1A", label="10 W incremental energy (bar)"),
            mlines.Line2D([], [], marker="D", linestyle="None", markersize=5.5, markerfacecolor="white", markeredgecolor="#333333", label="Total energy / window (◇)"),
        ]
        ax_c.legend(handles=e_handles, loc="upper left", fontsize=7.2, frameon=True)

    ax_c.set_ylabel("Full-Load Energy (mJ / window)", fontsize=9.1)
    ax_c.set_title("(c) Sustained Full-Load Signed Incremental & Total Energy / Window (unmeasured omitted)", fontsize=9.9, fontweight="bold", pad=8)

    # ---- Panel (d): Measured 1 Hz Replay Board Power (Total & Signed Incremental VDD_IN, W) ----
    _style_axes(ax_d, grid_axis="y")
    p_slots = [
        sp
        for sp in power_slots
        if any((m, sp[1], sp[0]) in hz1_idx or (m, sp[1], sp[0]) in skip_idx for m in ("15W", "10W"))
    ]
    if not p_slots:
        ax_d.text(
            0.5, 0.5, "No measured 1 Hz replay power telemetry available",
            transform=ax_d.transAxes, ha="center", va="center", color=COLOR_SLATE, style="italic",
        )
    else:
        xs = list(range(len(p_slots)))
        bw = 0.36
        max_w = 0.0
        for m_idle in ("15W", "10W"):
            iv = idle_w_map.get(m_idle)
            if iv is not None and iv > 0.0:
                max_w = max(max_w, iv)

        for i, (cid, bk, _lbl) in enumerate(p_slots):
            for mode, dx, col in (("15W", -0.19, COLOR_BLUE), ("10W", +0.19, COLOR_PURPLE)):
                rec = hz1_idx.get((mode, bk, cid))
                sk = skip_idx.get((mode, bk, cid))
                if rec is not None:
                    # Strictly measured > 0 W bar: ALWAYS draw min(tot_w, idle_w) translucent; solid cap ONLY when tot_w > idle_w (M-BLK-09!)
                    tot_w = float(rec["total_power_w"])
                    assert tot_w > 0.0
                    idle_w = rec.get("idle_baseline_w")
                    max_w = max(max_w, tot_w)
                    if idle_w is not None and idle_w > 0.0:
                        base_h = min(tot_w, float(idle_w))
                        ax_d.bar(
                            i + dx,
                            base_h,
                            width=bw,
                            color=col,
                            alpha=0.28,
                            edgecolor="#333333",
                            linewidth=0.5,
                            zorder=3,
                        )
                        if tot_w > float(idle_w):
                            ax_d.bar(
                                i + dx,
                                tot_w - float(idle_w),
                                bottom=float(idle_w),
                                width=bw,
                                color=col,
                                alpha=0.92,
                                edgecolor="#1A1A1A",
                                linewidth=0.65,
                                zorder=3,
                            )
                    else:
                        ax_d.bar(
                            i + dx,
                            tot_w,
                            width=bw,
                            color=col,
                            alpha=0.28,
                            edgecolor="#333333",
                            linewidth=0.55,
                            zorder=3,
                        )
                    inc_w = rec.get("incremental_power_w")
                    lbl_w = (
                        f"{tot_w:.2f} ({_format_signed_delta(float(inc_w), 2)})"
                        if inc_w is not None
                        else f"{tot_w:.2f}"
                    )
                    ax_d.annotate(
                        lbl_w,
                        xy=(i + dx, tot_w),
                        xytext=(0.0, 3.0),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=5.8 if len(p_slots) > 10 else 6.3,
                        color="#222222",
                        rotation=90 if len(p_slots) > 8 else 0,
                        zorder=5,
                    )
                elif sk is not None:
                    # CRITICAL NEGATIVE CONTROL: NEVER draw a 0 W bar; annotate "N/A (overrun)"!
                    ax_d.text(
                        i + dx,
                        0.45,
                        "N/A\n(overrun)",
                        ha="center",
                        va="bottom",
                        fontsize=6.0,
                        fontweight="bold",
                        color=COLOR_ALERT_RED,
                        rotation=90,
                        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDECEC", "edgecolor": COLOR_ALERT_RED, "lw": 0.6},
                        zorder=6,
                    )
                # Else: unmeasured combo -> strictly omitted (NO bar, NO 0 W)!

        d_div = _find_cpu1_divider(p_slots)
        if d_div is not None:
            ax_d.axvline(d_div, color=COLOR_NAVY, linestyle="--", linewidth=1.1, zorder=4)
            ax_d.text(
                d_div + 0.15,
                0.97,
                "CPK cpu1\n(ext. cpu1 unmeasured)",
                transform=ax_d.get_xaxis_transform(),
                ha="left",
                va="top",
                fontsize=6.3,
                fontweight="bold",
                color=COLOR_NAVY,
            )

        # Idle baseline horizontal reference lines
        for mode, col, ls in (("15W", COLOR_BLUE, "--"), ("10W", COLOR_PURPLE, ":")):
            iv = idle_w_map.get(mode)
            if iv is not None and iv > 0.0:
                ax_d.axhline(iv, color=col, linestyle=ls, linewidth=1.2, alpha=0.85, zorder=2)

        ax_d.set_xticks(xs)
        ax_d.set_xticklabels(
            [sp[2] for sp in p_slots],
            fontsize=6.9,
            rotation=38,
            ha="right",
            rotation_mode="anchor",
        )
        ax_d.set_ylim(0.0, max(max_w * 1.48, 8.2))
        p_handles = [
            mpatches.Patch(facecolor=COLOR_BLUE, alpha=0.28, edgecolor="#333333", label="15 W idle portion (solid cap = ΔVDD_IN > 0)"),
            mpatches.Patch(facecolor=COLOR_PURPLE, alpha=0.28, edgecolor="#333333", label="10 W idle portion (solid cap = ΔVDD_IN > 0)"),
            mpatches.Patch(facecolor="#FDECEC", edgecolor=COLOR_ALERT_RED, label="N/A (overrun): 1 Hz skipped (no bar)"),
        ]
        ax_d.legend(handles=p_handles, loc="upper left", fontsize=7.0, frameon=True)

    ax_d.set_ylabel("Measured 1 Hz Board Power VDD_IN (W)", fontsize=9.1)
    ax_d.set_title("(d) Measured 1 Hz Replay Board Power — Total & Signed ΔVDD_IN (no 0 W bars)", fontsize=9.9, fontweight="bold", pad=8)

    fig.suptitle(
        "Topic 11: Jetson Orin NX 15 W vs 10 W Stage Latency Breakdown, Full-Load Energy & 1 Hz Power",
        fontsize=12.4,
        fontweight="bold",
        y=0.955 if review_banner else 0.985,
    )
    _stamp_review_banner(fig, review_banner)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.895 if review_banner else 0.915, bottom=0.14, wspace=0.27, hspace=0.40)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure3(
    data: dict[str, Any],
    out_path: Path,
    *,
    dpi: int = 300,
    review_banner: str | None = None,
) -> None:
    """Render Figure 3: Per-window fidelity, 24-config FP16 diagnostics, and real-time trajectories (M-BLK-06/08)."""
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(17.6, 12.6))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    threshold_m = float(data["trt_delta_mae_threshold_m"])

    # ---- Panel (a): Per-window range deviation |pred - ref| (m) over 700 S5 test windows ----
    _style_axes(ax_a, grid_axis="both")
    primary_series: list[dict[str, Any]] = data["primary_series"]
    primary_cid = str(data["primary_config_id"])
    has_any_trace = any(s.get("has_per_window_trace") for s in primary_series)

    path_styles = {
        "cpu_fp32": (COLOR_NAVY, "-.", 1.15, 0.85),
        "gpu_static": (COLOR_BLUE, "-", 1.25, 0.90),
        "gpu_native": (COLOR_BLUE, "-", 1.25, 0.90),
        "trt_fp32": (COLOR_TEAL, "--", 1.2, 0.90),
        "trt_fp16_probe": (COLOR_PURPLE, ":", 1.3, 0.92),
        "trt_accel": (COLOR_AMBER, "-", 1.5, 0.95),
    }

    if has_any_trace:
        max_dev_seen = threshold_m * 1.5
        nonfinite_notes: list[str] = []
        for s in primary_series:
            devs = s.get("deviations_m") or []
            if not devs:
                continue
            bk = str(s["backend"])
            col, ls, lw, alpha = path_styles.get(bk, (COLOR_SLATE, "-", 1.2, 0.85))
            xs = [i for i, v in enumerate(devs) if math.isfinite(v)]
            ys = [max(v, 1e-5) for v in devs if math.isfinite(v)]
            if ys:
                max_dev_seen = max(max_dev_seen, max(ys))
                p99_txt = f", P99={s['p99_dev_m']:.3f} m" if s.get("p99_dev_m") is not None else ""
                ax_a.plot(
                    xs, ys, color=col, linestyle=ls, linewidth=lw, alpha=alpha,
                    label=f"{s['label']}{p99_txt}", zorder=3,
                )
            nf = int(s.get("nonfinite_count", 0))
            if nf > 0:
                nonfinite_notes.append(f"{s['label']}: {nf} NaN/Inf windows")
        ax_a.set_yscale("log")
        ax_a.axhline(
            threshold_m,
            color=COLOR_ALERT_RED,
            linestyle="--",
            linewidth=1.3,
            label=f"{threshold_m:.2f} m FP32 max-win bound (TRT accel uses agg. |ΔMAE| ≤ 0.50 m)",
            zorder=4,
        )
        ax_a.set_xlim(0, WINDOW_COUNT - 1)
        ax_a.set_ylim(1e-5, max(max_dev_seen * 3.5, 2.0))
        ax_a.set_xlabel("Event S5 Holdout Window Index (0–699, 1 s step)", fontsize=9.1)
        ax_a.set_ylabel("|pred − ref| Range Deviation (m, log scale)", fontsize=9.1)
        if nonfinite_notes:
            ax_a.text(
                0.02, 0.96, "\n".join(nonfinite_notes), transform=ax_a.transAxes,
                ha="left", va="top", fontsize=7.6, fontweight="bold", color=COLOR_ALERT_RED,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FDECEC", "edgecolor": COLOR_ALERT_RED, "lw": 0.7},
                zorder=6,
            )
        rep_baselines: list[dict[str, Any]] = data.get("representative_baselines", [])
        if rep_baselines:
            lines = ["Q3 Baselines (TRT Accel vs Jetson GPU: |ΔMAE| / P99):"]
            for rb in rep_baselines:
                dm_s = f"{rb['abs_delta_mae_m']:.3f} m" if rb.get("abs_delta_mae_m") is not None else "FAIL"
                p99_s = f"{rb['p99_dev_m']:.3f} m" if rb.get("p99_dev_m") is not None else "n/a"
                lines.append(f"  {rb['label']}: {dm_s} / {p99_s}")
            ax_a.text(
                0.985, 0.965, "\n".join(lines), transform=ax_a.transAxes,
                ha="right", va="top", fontsize=6.7, color="#222222", family="monospace",
                bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FAFAFA", "edgecolor": "#BDBDBD", "lw": 0.65},
                zorder=6,
            )
        ax_a.legend(loc="lower right", fontsize=6.8, frameon=True)
    elif primary_series:
        # Clean fallback to summary |ΔMAE|, P99, and Max deviation comparison
        xs = list(range(len(primary_series)))
        bw = 0.26
        for i, s in enumerate(primary_series):
            dm = s.get("abs_delta_mae_m")
            p99 = s.get("p99_dev_m")
            mx = s.get("max_dev_m")
            if dm is not None:
                ax_a.bar(i - bw, max(dm, 1e-4), width=bw, color=COLOR_BLUE, edgecolor="#1A1A1A", lw=0.5, label="|ΔMAE|" if i == 0 else None)
            if p99 is not None:
                ax_a.bar(i, max(p99, 1e-4), width=bw, color=COLOR_AMBER, edgecolor="#1A1A1A", lw=0.5, label="P99 |dev|" if i == 0 else None)
            if mx is not None:
                ax_a.bar(i + bw, max(mx, 1e-4), width=bw, color=COLOR_VERMILION, edgecolor="#1A1A1A", lw=0.5, label="Max |dev|" if i == 0 else None)
            if int(s.get("nonfinite_count", 0)) > 0:
                ax_a.text(i, threshold_m * 1.3, f"NaN/Inf\n({s['nonfinite_count']})", ha="center", va="bottom", fontsize=7.2, color=COLOR_ALERT_RED, fontweight="bold")
        ax_a.set_yscale("log")
        ax_a.axhline(threshold_m, color=COLOR_ALERT_RED, linestyle="--", linewidth=1.3, label=f"{threshold_m:.2f} m FP32 max-win / TRT |ΔMAE| ref")
        ax_a.set_xticks(xs)
        ax_a.set_xticklabels([s["label"] for s in primary_series], fontsize=7.2, rotation=10)
        ax_a.set_ylabel("Range Deviation Summary (m, log scale)", fontsize=9.1)
        ax_a.legend(loc="upper left", fontsize=7.2, frameon=True)
    else:
        ax_a.text(
            0.5, 0.5, "No fidelity records available for Panel (a)",
            transform=ax_a.transAxes, ha="center", va="center", color=COLOR_SLATE, style="italic",
        )

    ax_a.set_title(
        f"(a) Per-Window Range Fidelity ({NEURAL_24_LABEL_MAP.get(primary_cid, primary_cid)}: hist. CSV vs Jetson GPU refs)",
        fontsize=9.9,
        fontweight="bold",
        pad=8,
    )

    # ---- Panel (b): FP16 Probe vs Final TRT Accel |ΔMAE| across all 24 neural configs (NO 'Pure FP16'!) ----
    _style_axes(ax_b, grid_axis="x")
    diags: list[dict[str, Any]] = data["fp16_diagnostics"]
    if not diags:
        ax_b.text(
            0.5, 0.5, "No TensorRT FP16 diagnostic records available",
            transform=ax_b.transAxes, ha="center", va="center", color=COLOR_SLATE, style="italic",
        )
    else:
        ys = list(range(len(diags)))
        finite_dms = [
            v
            for d in diags
            for v in (d.get("probe_delta_mae_m"), d.get("final_delta_mae_m"))
            if v is not None and math.isfinite(v)
        ]
        max_dm = max(finite_dms + [threshold_m * 2.5])
        fail_pin_x = max(max_dm * 1.45, 5.0)
        ax_b.set_xscale("symlog", linthresh=0.05)

        ax_b.axvspan(threshold_m, fail_pin_x * 1.35, color="#FDECEC", alpha=0.50, zorder=0)
        ax_b.axvline(threshold_m, color=COLOR_ALERT_RED, linestyle="--", linewidth=1.4, zorder=2)
        ax_b.text(
            threshold_m * 1.06,
            -0.5,
            f"Aggregate limit: {threshold_m:.2f} m",
            ha="left",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=COLOR_ALERT_RED,
        )

        for idx, d in enumerate(diags):
            p_dm = d.get("probe_delta_mae_m")
            p_nf = int(d.get("probe_nonfinite_count", 0))
            f_dm = d.get("final_delta_mae_m")
            f_cls = str(d.get("final_precision_class", "failed"))

            # Probe marker
            probe_x: float | None = None
            if p_nf > 0 or (d.get("probe_failed") and p_dm is None):
                probe_x = fail_pin_x
                ax_b.scatter(
                    [probe_x], [idx], marker="X", s=46, color=COLOR_ALERT_RED,
                    edgecolor="#111111", linewidths=0.5, zorder=5,
                )
            elif p_dm is not None:
                probe_x = float(p_dm)
                ax_b.scatter(
                    [probe_x], [idx], marker="^", s=40, facecolor="white",
                    edgecolor=COLOR_PURPLE, linewidths=1.35, zorder=4,
                )

            # Final TRT accel marker
            final_x: float | None = None
            if f_cls == "failed" or f_dm is None:
                final_x = fail_pin_x
                ax_b.scatter(
                    [final_x], [idx], marker="x", s=48, color=COLOR_ALERT_RED,
                    linewidths=1.6, zorder=5,
                )
            else:
                final_x = float(f_dm)
                if f_cls == "fp32_protected_mixed":
                    ax_b.scatter(
                        [final_x], [idx], marker="s", s=44, facecolor=COLOR_AMBER,
                        edgecolor="#111111", linewidths=0.8, zorder=5,
                    )
                elif f_cls == "fp32_fallback":
                    ax_b.scatter(
                        [final_x], [idx], marker="D", s=42, facecolor=COLOR_SKY,
                        edgecolor="#111111", linewidths=0.8, zorder=5,
                    )
                else:
                    ax_b.scatter(
                        [final_x], [idx], marker="o", s=42, facecolor=COLOR_TEAL,
                        edgecolor="#111111", linewidths=0.8, zorder=5,
                    )

            # Connect probe -> final when they differ meaningfully
            if probe_x is not None and final_x is not None and abs(probe_x - final_x) > 1e-4:
                ax_b.plot(
                    [probe_x, final_x], [idx, idx],
                    color="#666666", linestyle="-", linewidth=0.9, alpha=0.75, zorder=3,
                )

        ax_b.set_yticks(ys)
        ax_b.set_yticklabels([d["label"] for d in diags], fontsize=7.0)
        ax_b.invert_yaxis()
        ax_b.set_xlim(-0.005, fail_pin_x * 1.35)
        ax_b.set_xlabel("|ΔMAE| vs Jetson PyTorch GPU FP32 (m, symlog scale)", fontsize=9.1)

        b_handles = [
            mlines.Line2D([], [], marker="^", linestyle="None", markersize=6.8, markerfacecolor="white", markeredgecolor=COLOR_PURPLE, markeredgewidth=1.3, label="FP16 probe (--fp16)"),
            mlines.Line2D([], [], marker="o", linestyle="None", markersize=6.8, markerfacecolor=COLOR_TEAL, markeredgecolor="#111111", label="Final TRT: FP16 req. (mixed I/O; internal accum. unverified)"),
            mlines.Line2D([], [], marker="s", linestyle="None", markersize=6.8, markerfacecolor=COLOR_AMBER, markeredgecolor="#111111", label="Final TRT: FP32-protected mixed (opaque Myelin)"),
            mlines.Line2D([], [], marker="X", linestyle="None", markersize=6.8, color=COLOR_ALERT_RED, label="Non-finite / Failed"),
        ]
        # Place legend cleanly outside Panel (b) data area so all 24 configs (incl. MTCL 1-dom.) stay 100% unobstructed
        ax_b.legend(
            handles=b_handles,
            loc="upper center",
            bbox_to_anchor=(0.48, -0.145),
            ncol=2,
            fontsize=6.5,
            frameon=True,
            columnspacing=1.0,
            handletextpad=0.5,
        )

    ax_b.set_title("(b) TensorRT FP16 Probe vs Final Accelerated |ΔMAE| (All 24 Neural Configs)", fontsize=10.0, fontweight="bold", pad=8)

    # ---- Panel (c) & (d): Same-(config, backend) 15 W vs 10 W Power & Thermal Trajectories (REAL monotonic time!) ----
    th_cid = data.get("thermal_config_id") or "N/A"
    th_bk = data.get("thermal_backend") or "N/A"
    th_map: dict[str, dict[str, Any]] = data["thermal_trajectories"]
    ss_start, ss_end = data["steady_state_window_s"]
    th_label = f"{BREAKDOWN_LABEL_MAP.get(th_cid, th_cid)} [{th_bk}]"

    _style_axes(ax_c, grid_axis="both")
    _style_axes(ax_d, grid_axis="both")

    has_raw_thermal = any(bool(entry.get("has_raw_trajectory")) for entry in th_map.values())
    mode_styles = (("15W", COLOR_BLUE, "-"), ("10W", COLOR_VERMILION, "-"))

    if has_raw_thermal:
        max_t = 90.0
        sust_steady_span: tuple[float, float] | None = None
        rep_steady_span: tuple[float, float] | None = None
        phase_boundaries: list[float] = []

        for mode, col, ls in mode_styles:
            entry = th_map.get(mode)
            if not entry or not entry.get("t_s"):
                continue
            ts = [float(x) for x in entry["t_s"]]
            ws = [float(x) for x in entry.get("vdd_in_w", [])]
            tjs = [float(x) for x in entry.get("tj_c", [])]
            phases = list(entry.get("phase") or [])
            if ts:
                max_t = max(max_t, max(ts))

            ssp = entry.get("steady_spans_s") or {}
            if sust_steady_span is None and "full_load" in ssp:
                sust_steady_span = tuple(float(v) for v in ssp["full_load"])
            if rep_steady_span is None and "replay_1hz" in ssp:
                rep_steady_span = tuple(float(v) for v in ssp["replay_1hz"])
            psp = entry.get("phase_spans_s") or {}
            if not phase_boundaries and psp:
                for pn in ("full_load", "replay_1hz"):
                    if pn in psp:
                        phase_boundaries.append(float(psp[pn][1]))

            # Plot each phase separately so inter-phase gaps are preserved cleanly without fake connecting lines!
            phase_names = ("full_load", "replay_1hz", "cooldown") if len(phases) == len(ts) else (None,)
            labeled_w = False
            labeled_tj = False
            for ph_filter in phase_names:
                idxs = (
                    [k for k, ph in enumerate(phases) if ph == ph_filter]
                    if ph_filter is not None
                    else list(range(len(ts)))
                )
                if not idxs:
                    continue
                if len(ts) == len(ws):
                    pts_w = [(ts[k], ws[k]) for k in idxs if math.isfinite(ts[k]) and math.isfinite(ws[k])]
                    if pts_w:
                        ax_c.plot(
                            [p[0] for p in pts_w],
                            [p[1] for p in pts_w],
                            color=col,
                            linestyle=ls,
                            linewidth=1.4,
                            label=f"{mode} VDD_IN (W)" if not labeled_w else None,
                            zorder=4,
                        )
                        labeled_w = True
                if len(ts) == len(tjs):
                    pts_tj = [(ts[k], tjs[k]) for k in idxs if math.isfinite(ts[k]) and math.isfinite(tjs[k])]
                    if pts_tj:
                        ax_d.plot(
                            [p[0] for p in pts_tj],
                            [p[1] for p in pts_tj],
                            color=col,
                            linestyle=ls,
                            linewidth=1.4,
                            label=f"{mode} tj (°C)" if not labeled_tj else None,
                            zorder=4,
                        )
                        labeled_tj = True

            idle_w = entry.get("idle_vdd_in_w")
            if idle_w is not None and math.isfinite(float(idle_w)):
                ax_c.axhline(
                    float(idle_w), color=col, linestyle="--", linewidth=1.0, alpha=0.75,
                    label=f"{mode} idle ({float(idle_w):.2f} W)", zorder=2,
                )
            cool_tgt = entry.get("cooldown_target_tj_c")
            if cool_tgt is not None and math.isfinite(float(cool_tgt)):
                ax_d.axhline(
                    float(cool_tgt), color=col, linestyle="--", linewidth=1.1, alpha=0.80,
                    label=f"{mode} idle + {COOLDOWN_DELTA_C:.0f} °C ({float(cool_tgt):.1f} °C)", zorder=2,
                )

        any_replay_ran = any(
            not bool(th_map.get(m, {}).get("replay_1hz_skipped", False))
            for m in ("15W", "10W")
            if m in th_map
        )
        fs0, fs1 = sust_steady_span if sust_steady_span is not None else (ss_start, ss_end)
        rs0, rs1 = (
            rep_steady_span
            if rep_steady_span is not None
            else ((60.0 + ss_start, 60.0 + ss_end) if (any_replay_ran and max_t >= 115.0) else (None, None))
        )

        for ax_t in (ax_c, ax_d):
            ax_t.axvspan(fs0, fs1, color="#DCEEF8", alpha=0.50, zorder=1)
            if rs0 is not None and rs1 is not None:
                ax_t.axvspan(rs0, rs1, color="#E8F5EC", alpha=0.50, zorder=1)
            for bnd in phase_boundaries:
                ax_t.axvline(bnd, color="#666666", linestyle=":", linewidth=1.0, zorder=2)
            ax_t.set_xlim(0.0, max_t)
            ax_t.set_xlabel(
                "Real Monotonic Elapsed Time from Sustained Start (s; actual inter-phase gaps preserved)"
                if any_replay_ran
                else "Real Monotonic Elapsed Time from Sustained Start (s; 1 Hz Replay Skipped: Overrun)",
                fontsize=8.6,
            )

        for ax_t in (ax_c, ax_d):
            yl_lo, yl_hi = ax_t.get_ylim()
            ax_t.set_ylim(yl_lo, yl_lo + (yl_hi - yl_lo) * 1.16)
            _, new_hi = ax_t.get_ylim()
            ax_t.text(
                0.5 * (fs0 + fs1), new_hi - 0.02 * (new_hi - yl_lo),
                f"Full-load steady\n[{fs0:.1f} s, {fs1:.1f} s]", ha="center", va="top", fontsize=7.1,
                fontweight="bold", color=COLOR_NAVY, zorder=6,
            )
            if rs0 is not None and rs1 is not None:
                ax_t.text(
                    0.5 * (rs0 + rs1), new_hi - 0.02 * (new_hi - yl_lo),
                    f"1 Hz steady\n[{rs0:.1f} s, {rs1:.1f} s]", ha="center", va="top", fontsize=7.1,
                    fontweight="bold", color=COLOR_TEAL, zorder=6,
                )
        ax_c.legend(loc="lower right", fontsize=7.3, frameon=True, ncol=2)
        ax_d.legend(loc="lower right", fontsize=7.3, frameon=True, ncol=2)
    else:
        ax_c.text(
            0.5, 0.5,
            f"Summary-only mode (no raw telemetry time-series found)\nMatched pair: {th_label}\nSteady-state window: [15 s, 60 s]",
            transform=ax_c.transAxes, ha="center", va="center", fontsize=8.8, color=COLOR_SLATE, style="italic",
        )
        ax_d.text(
            0.5, 0.5,
            f"Summary-only mode (no raw thermal time-series found)\nMatched pair: {th_label}\nCooldown gate: idle + {COOLDOWN_DELTA_C:.0f} °C",
            transform=ax_d.transAxes, ha="center", va="center", fontsize=8.8, color=COLOR_SLATE, style="italic",
        )

    ax_c.set_ylabel("Board Input Power VDD_IN (W)", fontsize=9.1)
    ax_c.set_title(f"(c) Power Trajectory on Real Monotonic Clock ({th_label})", fontsize=10.0, fontweight="bold", pad=8)
    ax_d.set_ylabel("Junction Temperature tj (°C)", fontsize=9.1)
    ax_d.set_title(f"(d) Junction Thermal Trajectory & Idle + 3 °C Cooldown ({th_label})", fontsize=10.0, fontweight="bold", pad=8)

    fig.suptitle(
        "Topic 11: Deployment Numerical Fidelity, TensorRT Precision Diagnostics & Real-Time Thermal Stability",
        fontsize=12.4,
        fontweight="bold",
        y=0.955 if review_banner else 0.985,
    )
    _stamp_review_banner(fig, review_banner)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.895 if review_banner else 0.915, bottom=0.07, wspace=0.25, hspace=0.44)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# End-to-end figure generation orchestrator
# ---------------------------------------------------------------------------


def generate_all_figures(
    summary_dir: Path | str,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    raw_dir: Path | str | None = None,
    topic08_csv: Path | str = DEFAULT_TOPIC08_CSV,
    topic09_csv: Path | str = DEFAULT_TOPIC09_CSV,
    topic10_csv: Path | str = DEFAULT_TOPIC10_CSV,
    pareto_mode: str = "15W",
    dpi: int = 300,
    allow_failed_diagnostic: bool = False,
    allow_review_render: bool = False,
    thermal_config: str | None = None,
    thermal_backend: str | None = None,
) -> list[dict[str, Any]]:
    """Generate and verify all three 300-DPI Topic 11 PNG figures."""
    if dpi < 72:
        raise ValueError(f"dpi must be >= 72, got {dpi}")
    _assert_not_protected_output_dir(output_dir)

    cmode = _canonical_mode(pareto_mode)
    if cmode not in {"15W", "10W"}:
        raise ValueError(f"--pareto-mode must be '15W' or '10W', got {pareto_mode!r}")

    inputs = load_summary_inputs(
        summary_dir,
        raw_dir=raw_dir,
        topic08_csv=topic08_csv,
        topic09_csv=topic09_csv,
        topic10_csv=topic10_csv,
        allow_failed_diagnostic=allow_failed_diagnostic,
        allow_review_render=allow_review_render,
    )
    review_banner: str | None = inputs["summary"].get("_review_banner")

    # Prepare Figure 1 (pure stdlib): 3 strictly homogeneous-backend Q3 Pareto panels with 2D & 3D frontiers
    pareto_panels: list[dict[str, Any]] = []
    for bk_group, panel_title in (
        ("cpu4", f"(a) {cmode} ARM CPU 4T (cpu4)"),
        ("gpu_fp32", f"(b) {cmode} Orin GPU FP32 (static / native)"),
        ("trt_accel", f"(c) {cmode} TensorRT Accel (8 neural models)"),
    ):
        pts = build_pareto_points(
            inputs["latency_summary"],
            inputs["static_footprint"],
            inputs["historical_mae"],
            power_mode=cmode,
            backend=bk_group,
            fidelity_rows=inputs["fidelity_s5"],
        )
        frontiers = compute_pareto_frontiers(pts)
        pareto_panels.append(
            {
                "backend": bk_group,
                "title": panel_title,
                "points": pts,
                "pareto_front": frontiers["front_2d_comparable_cv_passing"],
                "pareto_front_all_measured": frontiers["front_2d_all_measured"],
                "pareto_front_3d": frontiers["front_3d_comparable_cv_passing"],
                "pareto_front_3d_all_measured": frontiers["front_3d_all_measured"],
            }
        )

    # Prepare Figure 2 & Figure 3 (pure stdlib)
    fig2_data = prepare_breakdown_data(
        inputs["latency_summary"],
        inputs["power_telemetry"],
        modes=("15W", "10W"),
        fidelity_rows=inputs["fidelity_s5"],
    )
    fig3_data = prepare_fidelity_thermal_data(
        inputs["fidelity_s5"],
        inputs["power_telemetry"],
        raw_dir=inputs["raw_dir"],
        thermal_config=thermal_config,
        thermal_backend=thermal_backend,
    )

    # Enforce strict pre-render self-consistency assertions (§7.2)
    assert_figure_self_consistency(pareto_panels, fig2_data, fig3_data)

    # Lazy-import matplotlib ONLY here when rendering
    import matplotlib

    matplotlib.use("Agg")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = out_dir / FIGURE_FILENAMES[0]
    p2 = out_dir / FIGURE_FILENAMES[1]
    p3 = out_dir / FIGURE_FILENAMES[2]

    with matplotlib.rc_context({"font.sans-serif": ["DejaVu Sans"], "axes.unicode_minus": False}):
        _render_figure1(pareto_panels, p1, pareto_mode=cmode, dpi=dpi, review_banner=review_banner)
        _render_figure2(fig2_data, p2, dpi=dpi, review_banner=review_banner)
        _render_figure3(fig3_data, p3, dpi=dpi, review_banner=review_banner)

    # Verify all 3 rendered PNGs exist, are non-empty, and embed exact DPI metadata
    verified: list[dict[str, Any]] = []
    for path in (p1, p2, p3):
        verified.append(verify_png_dpi(path, expected_dpi=dpi))
    return verified


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=DEFAULT_SUMMARY_DIR,
        help="Audited Topic 11 summary directory (default: output/data/topic11-jetson-edge-summary)",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional raw Jetson results directory (default: <summary-dir>/raw)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for Topic 11 PNG figures (default: output/figure/topic11-r2-review; isolated from formal report figures)",
    )
    parser.add_argument(
        "--topic08-csv",
        type=Path,
        default=DEFAULT_TOPIC08_CSV,
        help="Read-only Topic 08 main_matrix_completed.csv for historical Q3 12.5%% MAE",
    )
    parser.add_argument(
        "--topic09-csv",
        type=Path,
        default=DEFAULT_TOPIC09_CSV,
        help="Read-only Topic 09 main_matrix_completed.csv for historical Q3 12.5%% MAE",
    )
    parser.add_argument(
        "--topic10-csv",
        type=Path,
        default=DEFAULT_TOPIC10_CSV,
        help="Read-only Topic 10 aggregated_metrics.csv for historical Q3 12.5%% MAE",
    )
    parser.add_argument(
        "--pareto-mode",
        choices=("15W", "10W"),
        default="15W",
        help="Power mode displayed in Figure 1 Pareto panels (default: 15W)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output PNG resolution in DPI (default: 300)",
    )
    parser.add_argument(
        "--allow-failed-diagnostic",
        action="store_true",
        default=False,
        help="Explicitly permit rendering diagnostic plots with review banner even when summary.json status is FAIL",
    )
    parser.add_argument(
        "--allow-review-render",
        action="store_true",
        default=False,
        help="Render R2 review package figures with explicit FAIL/review watermark when r1_strict_original_spec_status == FAIL",
    )
    parser.add_argument(
        "--thermal-config",
        type=str,
        default=None,
        help="Optional config_id for Figure 3(c)-(d) matched 15W vs 10W thermal trajectories",
    )
    parser.add_argument(
        "--thermal-backend",
        type=str,
        default=None,
        help="Optional backend for Figure 3(c)-(d) matched 15W vs 10W thermal trajectories",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        verified = generate_all_figures(
            args.summary_dir,
            args.output_dir,
            raw_dir=args.raw_dir,
            topic08_csv=args.topic08_csv,
            topic09_csv=args.topic09_csv,
            topic10_csv=args.topic10_csv,
            pareto_mode=args.pareto_mode,
            dpi=args.dpi,
            allow_failed_diagnostic=args.allow_failed_diagnostic,
            allow_review_render=args.allow_review_render,
            thermal_config=args.thermal_config,
            thermal_backend=args.thermal_backend,
        )
    except (OSError, PermissionError, ValueError, KeyError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for info in verified:
        print(
            f"Generated: {info['path']} "
            f"({info['width']}x{info['height']} px, {info['dpi_x']}x{info['dpi_y']} DPI, "
            f"{info['size_bytes']} bytes)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
