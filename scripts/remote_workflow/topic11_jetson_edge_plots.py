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
``doc/report/figures/``):
1. ``topic11-edge-pareto-accuracy-latency-footprint.png``
2. ``topic11-cpk-latency-power-breakdown.png``
3. ``topic11-fidelity-and-thermal-stability.png``

Engineering & scientific-integrity invariants:
- 100% pure Python 3.10+ stdlib at top level, during ``--help``, and inside all
  ``load_*`` / ``build_*`` / ``compute_*`` / ``prepare_*`` helpers (never
  imports ``matplotlib``, ``numpy``, ``scipy``, ``torch``, or ``h5py`` until
  rendering).
- Enforces the ``summary.json`` gate status in
  ``{"PASS", "PENDING_CLOSING_GATE", "PROVISIONAL_PASS"}`` unless
  ``--allow-failed-diagnostic`` is explicitly passed.
- Enforces unique 1-row matches for all 10 verified historical Q3 12.5% MAE
  entries, strictly rejects cross-protocol (Q1) contamination, and excludes all
  isomorphic full-density proxy points from the empirical Pareto front.
- Never plots fake ``0 W`` bars for unmeasured or skipped-overrun 1 Hz power
  combinations (explicitly omits unmeasured entries and annotates skipped 1 Hz
  overrun combos with ``"N/A (overrun)"``).
- Verifies every rendered PNG exists, is non-empty, and embeds 300-DPI ``pHYs``
  metadata using pure stdlib ``struct``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import struct
import sys
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY_DIR = PROJECT / "output" / "data" / "topic11-jetson-edge-summary"
DEFAULT_OUTPUT_DIR = PROJECT / "doc" / "report" / "figures"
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
        "gpu_native": "gpu_native",
        "pytorch_gpu_native": "gpu_native",
        "pytorch_gpu_fp32": "gpu_native",
        "gpu_fp32": "gpu_native",
        "gpu_static": "gpu_static",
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
    """Return set of (config_id, canonical_backend) pairs that failed formal fidelity."""
    failed: set[tuple[str, str]] = set()
    if not fidelity_rows:
        return failed
    for row in fidelity_rows:
        cid = _first_str(row, ("config_id",))
        backend = _canonical_backend(_first_str(row, ("backend", "runtime_backend", "engine_backend")))
        role = _first_str(row, ("role", "path_kind", "stage")).lower()
        if not cid or not backend:
            continue
        # Do not disqualify trt_accel due to a separate probe-only failure row
        is_formal = _first_bool(row, ("is_formal",))
        if role == "probe" or backend == "trt_fp16_probe" or is_formal is False:
            continue
        if _is_fidelity_failed(row):
            failed.add((cid, backend))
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

    Uses exact linear area ``5.8 * MiB`` above ~6 MiB and a minimum legible
    glyph area of ``36 pt^2`` for sub-6 MiB models (explicitly noted in legend).
    """
    if not math.isfinite(footprint_mib) or footprint_mib <= 0.0:
        return 36.0
    return max(36.0, 5.8 * footprint_mib)


# ---------------------------------------------------------------------------
# Gate validation & PNG 300-DPI metadata verifier (100% pure stdlib)
# ---------------------------------------------------------------------------


def validate_summary_gate(
    summary_or_path: dict[str, Any] | Path | str,
    *,
    allow_failed_diagnostic: bool = False,
) -> dict[str, Any]:
    """Validate summary.json status gate before rendering figures."""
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
    if status in ALLOWED_GATE_STATUSES:
        data["_diagnostic_override"] = False
        return data
    if allow_failed_diagnostic:
        data["_diagnostic_override"] = True
        return data
    raise ValueError(
        f"Refusing to render figures: summary.json status={status!r} is not in "
        f"{sorted(ALLOWED_GATE_STATUSES)} (pass --allow-failed-diagnostic to override)"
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
            if (v := _first_float(r, ("p99_wall_ms", "total_p99_ms", "e2e_p99_ms", "wall_p99_ms", "p99_ms")))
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
        if rec is None and backend_group == "gpu_fp32" and actual_backend == "gpu_static":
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


def compute_empirical_pareto_front(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute the 2D lower-left empirical Pareto front (min latency_ms, min mae_m).

    Strict invariants:
    - Rejects any non-Q3 (e.g., Q1) point with ``ValueError``.
    - Rejects mixed power modes or mixed backend groups with ``ValueError``.
    - Strictly excludes all isomorphic proxy points (``is_proxy=True`` or
      ``point_class == "isomorphic_proxy"``) so proxy points NEVER enter the
      empirical Pareto front even if they dominate direct measured points.
    """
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

        pclass = str(pt.get("point_class", "")).strip().lower()
        is_proxy = bool(pt.get("is_proxy", False)) or pclass == "isomorphic_proxy" or "proxy" in pclass
        if is_proxy:
            continue
        if pclass and pclass not in {"direct_sparse", "density_independent"}:
            raise ValueError(f"Unsupported Pareto point_class={pclass!r} for {cid!r}")
        eligible.append(pt)

    if len(seen_modes) > 1:
        raise ValueError(f"Cannot compute Pareto front across mixed power modes: {sorted(seen_modes)}")
    if len(seen_backends) > 1:
        raise ValueError(f"Cannot compute Pareto front across mixed backends: {sorted(seen_backends)}")

    ordered = sorted(eligible, key=lambda p: (float(p["latency_ms"]), float(p["mae_m"])))
    front: list[dict[str, Any]] = []
    best_mae = math.inf
    for pt in ordered:
        mae = float(pt["mae_m"])
        lat = float(pt["latency_ms"])
        if front and math.isclose(lat, float(front[-1]["latency_ms"]), rel_tol=1e-12, abs_tol=1e-12):
            # Same latency: only keep if strictly better MAE (already sorted ascending, so skip ties/worse)
            continue
        if mae < best_mae:
            front.append(pt)
            best_mae = mae
    return front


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

        energy_mj = _mean_safe(mj_vals)
        if energy_mj is None and full_inc_w is not None:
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
            if fl_ms is not None:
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
    if _is_fidelity_failed(row):
        return "failed"
    all_fin = _first_bool(row, ("all_finite",))
    if all_fin is False:
        return "failed"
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
    if "fp16" in prec or "half" in prec:
        return "pure_fp16"
    if "fp32" in prec:
        return "fp32_fallback"
    return "pure_fp16"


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
    """Stitch sustained full-load, 1 Hz replay, and cooldown telemetry from jetson_runner.py raw layout."""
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

    def _read_phase_pair(
        ina_path: Path,
        gpu_path: Path,
        t_ref_mono: float | None,
        t_offset_s: float,
        phase_name: str,
    ) -> float:
        if not ina_path.is_file():
            return t_offset_s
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
            return t_offset_s
        base_mono = t_ref_mono if t_ref_mono is not None else ina_mono[0]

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
        last_t = t_offset_s
        for tm, wv, tv in zip(ina_mono, ina_w, aligned_tj):
            rel_t = max(0.0, tm - base_mono) + t_offset_s
            t_list.append(rel_t)
            w_list.append(wv)
            tj_list.append(tv)
            phase_list.append(phase_name)
            last_t = max(last_t, rel_t)
        return last_t

    sust_t0 = _parse_optional_float(meta.get("sustained_start_mono_s"))
    end_sust = _read_phase_pair(
        attempt_dir / "sustained_ina3221.csv",
        attempt_dir / "sustained_gpufreq.csv",
        sust_t0,
        0.0,
        "full_load",
    )

    replay_skipped = bool(meta.get("replay_1hz_skipped", False))
    replay_offset = max(60.0, end_sust)
    end_replay = replay_offset
    if not replay_skipped:
        rep_t0 = _parse_optional_float(meta.get("replay_start_mono_s"))
        end_replay = _read_phase_pair(
            attempt_dir / "replay_1hz_ina3221_50ms.csv",
            attempt_dir / "replay_1hz_gpufreq.csv",
            rep_t0,
            replay_offset,
            "replay_1hz",
        )

    cd_path = attempt_dir / "cooldown_thermal.csv"
    cd_offset = max(120.0, end_replay) if not replay_skipped else replay_offset
    if cd_path.is_file():
        for r in _read_csv_rows(cd_path):
            el = _first_float(r, ("elapsed_s",))
            tv = _first_float(r, ("tj_c",))
            wv = _first_float(r, ("vdd_in_w",))
            if el is None:
                continue
            t_list.append(cd_offset + max(0.0, el))
            w_list.append(wv if wv is not None else float("nan"))
            tj_list.append(tv if tv is not None else float("nan"))
            phase_list.append("cooldown")

    if not t_list:
        return None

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
      against the 0.50 m hard threshold, distinguishing pure FP16 vs
      FP32-protected mixed precision vs failure.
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
        backend = _canonical_backend(_first_str(row, ("backend", "runtime_backend", "engine_backend")))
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
        ("gpu_static" if primary_cid.startswith(PROTOTYPE_CONFIG_PREFIXES) else "gpu_native", "PyTorch GPU FP32"),
        ("trt_fp32", "TensorRT FP32"),
        ("trt_fp16_probe", "TRT FP16 Probe"),
        ("trt_accel", "TRT Final Accel"),
    )
    primary_series: list[dict[str, Any]] = []
    for bk, label in primary_paths_order:
        lookup_bk = bk
        row = fid_by_key.get((primary_cid, lookup_bk))
        if row is None and lookup_bk == "gpu_static":
            lookup_bk = "gpu_native"
            row = fid_by_key.get((primary_cid, lookup_bk))
        devs: list[float] | None = None
        nonfinite_count = 0
        if per_window_deviations is not None:
            if (primary_cid, lookup_bk) in per_window_deviations:
                raw_d = list(per_window_deviations[(primary_cid, lookup_bk)])
                devs = raw_d
                nonfinite_count = sum(1 for v in raw_d if not math.isfinite(v))
            elif (primary_cid, bk) in per_window_deviations:
                raw_d = list(per_window_deviations[(primary_cid, bk)])
                devs = raw_d
                nonfinite_count = sum(1 for v in raw_d if not math.isfinite(v))

        if devs is None and row is not None and raw_root is not None:
            rel = _first_str(row, ("pred_csv_relpath", "predictions_csv", "per_window_csv", "pred_relpath", "raw_csv_path"))
            candidates: list[Path] = []
            if rel:
                p_rel = Path(rel)
                candidates.append(p_rel if p_rel.is_absolute() else raw_root / p_rel)
            candidates.extend(
                [
                    raw_root / "fidelity" / "predictions" / f"{primary_cid}__{lookup_bk}.csv",
                    raw_root / "fidelity" / primary_cid / f"{lookup_bk}_predictions.csv",
                    raw_root / "fidelity" / f"{primary_cid}__{lookup_bk}.csv",
                    raw_root / "fidelity" / f"{primary_cid}_{lookup_bk}_predictions.csv",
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
        else:
            delta_mae = None
            p99_m = None
            max_m = None
            failed = nonfinite_count > 0
            precision_cls = "unknown"

        if finite_devs:
            s_devs = sorted(finite_devs)
            if p99_m is None:
                idx99 = min(len(s_devs) - 1, int(math.floor(0.99 * (len(s_devs) - 1))))
                p99_m = s_devs[idx99]
            if max_m is None:
                max_m = s_devs[-1]

        primary_series.append(
            {
                "config_id": primary_cid,
                "backend": lookup_bk,
                "label": label,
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
                "final_precision_class": f_prec,  # "pure_fp16" | "fp32_protected_mixed" | "failed"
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
) -> dict[str, Any]:
    """Load and gate-check all audited Topic 11 deliverables using pure stdlib."""
    sdir = Path(summary_dir).resolve()
    rdir = Path(raw_dir).resolve() if raw_dir is not None else (sdir / "raw")

    summary = validate_summary_gate(
        sdir / "summary.json", allow_failed_diagnostic=allow_failed_diagnostic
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


def _compute_pareto_label_offsets(points: list[dict[str, Any]]) -> dict[str, tuple[float, float, str, str]]:
    """Deterministic anti-overlap label placement (dx_pt, dy_pt, ha, va) in log-x / linear-y space."""
    if not points:
        return {}
    log_xs = [math.log10(max(float(p["latency_ms"]), 1e-3)) for p in points]
    ys = [float(p["mae_m"]) for p in points]
    x_span = max(max(log_xs) - min(log_xs), 1.0)
    y_span = max(max(ys) - min(ys), 30.0)

    # Sort by (mae, latency) and assign clean non-overlapping offsets
    order = sorted(range(len(points)), key=lambda i: (ys[i], log_xs[i]))
    placed: list[tuple[float, float]] = []
    offsets: dict[str, tuple[float, float, str, str]] = {}

    candidate_slots: tuple[tuple[float, float, str, str], ...] = (
        (8.0, 7.0, "left", "bottom"),
        (8.0, -9.0, "left", "top"),
        (-8.0, 7.0, "right", "bottom"),
        (-8.0, -9.0, "right", "top"),
        (0.0, 12.0, "center", "bottom"),
        (0.0, -13.0, "center", "top"),
        (13.0, 14.0, "left", "bottom"),
        (-13.0, 14.0, "right", "bottom"),
        (13.0, -16.0, "left", "top"),
        (-13.0, -16.0, "right", "top"),
    )

    for idx in order:
        pt = points[idx]
        lx = log_xs[idx]
        y = ys[idx]
        # Prefer right/up for leftmost points, left for rightmost points
        slots = list(candidate_slots)
        if lx > min(log_xs) + 0.72 * x_span:
            slots = [s for s in slots if s[2] == "right"] + [s for s in slots if s[2] != "right"]

        best_slot = slots[0]
        best_score = -1.0
        for dx, dy, ha, va in slots:
            # Approximate label anchor center in normalized plot coordinates
            nx = (lx - min(log_xs)) / x_span + (dx / 300.0)
            ny = (y - min(ys)) / y_span + (dy / 220.0)
            if not placed:
                best_slot = (dx, dy, ha, va)
                placed.append((nx, ny))
                break
            min_dist = min(math.hypot(nx - px, (ny - py) * 1.45) for px, py in placed)
            if min_dist > best_score:
                best_score = min_dist
                best_slot = (dx, dy, ha, va)
        else:
            dx, dy, ha, va = best_slot
            nx = (lx - min(log_xs)) / x_span + (dx / 300.0)
            ny = (y - min(ys)) / y_span + (dy / 220.0)
            placed.append((nx, ny))
        offsets[str(pt["config_id"])] = best_slot
    return offsets


def _render_figure1(
    panels: list[dict[str, Any]],
    out_path: Path,
    *,
    pareto_mode: str,
    dpi: int = 300,
) -> None:
    """Render Figure 1: Q3 12.5% accuracy-latency-footprint Pareto panels."""
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt

    n_panels = max(1, len(panels))
    fig_w = 17.6 if n_panels >= 3 else 13.6
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, 6.2), sharey=True)
    if n_panels == 1:
        axes = [axes]

    all_maes = [float(pt["mae_m"]) for pnl in panels for pt in pnl["points"]]
    y_lo = max(0.0, (min(all_maes) - 22.0) if all_maes else 40.0)
    y_hi = (max(all_maes) + 38.0) if all_maes else 340.0

    for idx, (ax, pnl) in enumerate(zip(axes, panels)):
        pts: list[dict[str, Any]] = pnl["points"]
        front: list[dict[str, Any]] = pnl["pareto_front"]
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

        # Empirical Pareto front (STRICTLY excludes proxy points!)
        if len(front) >= 2:
            fx = [float(p["latency_ms"]) for p in front]
            fy = [float(p["mae_m"]) for p in front]
            ax.plot(
                fx,
                fy,
                color=COLOR_BLUE,
                linestyle="-",
                linewidth=1.8,
                alpha=0.85,
                zorder=3,
            )
        elif len(front) == 1:
            ax.scatter(
                [float(front[0]["latency_ms"])],
                [float(front[0]["mae_m"])],
                s=_bubble_size_pt2(float(front[0]["footprint_mib"])) + 95.0,
                facecolors="none",
                edgecolors=COLOR_BLUE,
                linewidths=1.4,
                linestyle="--",
                zorder=3,
            )

        # Plot points strictly by point_class
        for pt in pts:
            lat = float(pt["latency_ms"])
            mae = float(pt["mae_m"])
            s_pt2 = _bubble_size_pt2(float(pt["footprint_mib"]))
            col = str(pt["color"])
            pclass = str(pt["point_class"])
            is_cpk = pt["method"] == "CPK-Net"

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

        # Smart non-overlapping annotations
        offsets = _compute_pareto_label_offsets(pts)
        for pt in pts:
            dx, dy, ha, va = offsets.get(str(pt["config_id"]), (8.0, 6.0, "left", "bottom"))
            fp_mib = float(pt["footprint_mib"])
            fp_txt = f"{fp_mib:.2f}" if fp_mib < 2.0 else f"{fp_mib:.1f}"
            lbl = f"{pt['short_label']}\n({fp_txt} MiB)"
            is_cpk = pt["method"] == "CPK-Net"
            ax.annotate(
                lbl,
                xy=(float(pt["latency_ms"]), float(pt["mae_m"])),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=7.3 if not is_cpk else 7.9,
                fontweight="bold" if is_cpk else "normal",
                color=COLOR_BLUE if is_cpk else "#222222",
                arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.55, "shrinkA": 0, "shrinkB": 3},
                zorder=7,
            )

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax.set_xlabel("End-to-End Latency (ms, log scale)", fontsize=9.2)
        if idx == 0:
            ax.set_ylabel("Historical Q3 12.5% Sparse MAE (m)", fontsize=9.5)

    # Shared classification + empirical Pareto + footprint bubble-size legend at bottom
    class_handles = [
        mlines.Line2D(
            [], [], marker="o", linestyle="None", markersize=8.0,
            markerfacecolor=COLOR_BLUE, markeredgecolor="#111111", markeredgewidth=1.1,
            label="Direct measured Q3 sparse (CPK-Net, CPK-Base, GRNN)",
        ),
        mlines.Line2D(
            [], [], marker="D", linestyle="None", markersize=7.5,
            markerfacecolor=COLOR_DARK_GRAY, markeredgecolor="#111111", markeredgewidth=1.0,
            label="Density-independent (Bartlett MFP, 306.6 m)",
        ),
        mlines.Line2D(
            [], [], marker="s", linestyle="None", markersize=8.0,
            markerfacecolor="white", markeredgecolor=COLOR_VERMILION, markeredgewidth=1.7,
            label="Isomorphic full-density latency proxy (excl. from Pareto front)",
        ),
        mlines.Line2D(
            [], [], color=COLOR_BLUE, linestyle="-", linewidth=1.8,
            label="Empirical Pareto front (non-proxy Q3 points only)",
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
        bbox_to_anchor=(0.36, -0.02),
        ncol=2,
        fontsize=8.0,
        frameon=True,
        title="Point Classification & Frontier (Q3 12.5% MAE: 3-seed neural mean / deterministic non-parametric)",
        title_fontsize=8.2,
    )
    fig.legend(
        handles=size_handles,
        loc="lower center",
        bbox_to_anchor=(0.84, -0.005),
        ncol=4,
        fontsize=8.0,
        frameon=True,
        handletextpad=0.6,
        columnspacing=1.1,
        title="FP32 Active Footprint (area ∝ MiB; min glyph ≤6 MiB)",
        title_fontsize=8.2,
    )

    fig.suptitle(
        f"Topic 11 ({pareto_mode}): Q3 12.5% Sparse Accuracy–Latency–Footprint Pareto Trade-off on Jetson Orin NX",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.22, wspace=0.10)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure2(
    data: dict[str, Any],
    out_path: Path,
    *,
    dpi: int = 300,
) -> None:
    """Render Figure 2: 15 W vs 10 W stage latency breakdown, full-load energy, and 1 Hz board power."""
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

    fig, axes = plt.subplots(2, 2, figsize=(17.2, 11.6))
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

        for idx, (cid, bk, _ylbl) in enumerate(active_specs):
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
                    fontsize=6.9,
                    color="#222222",
                    zorder=5,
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
        ax.set_yticklabels([sp[2] for sp in active_specs], fontsize=8.0)
        ax.invert_yaxis()
        ax.set_xlim(0.0, max(max_x * 1.28, 10.0))
        ax.set_xlabel("Mean End-to-End Latency Breakdown (ms)", fontsize=9.1)
        ax.set_title(title, fontsize=10.3, fontweight="bold", pad=8)

    # Panel (a): CPU 4T breakdown across Q3 & Q1 CPK-Net + Q3 baselines (15 W vs 10 W)
    cpu4_specs = [(cid, "cpu4", lbl) for cid, lbl in BREAKDOWN_CONFIG_ORDER]
    _draw_stacked_latency_panel(
        ax_a,
        cpu4_specs,
        "(a) ARM CPU 4T Stage Latency Breakdown (15 W solid vs 10 W hatched)",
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

    # ---- Build canonical slot list for Panels (c) and (d) from ACTUAL measured/skipped entries ONLY ----
    energy_idx = {(r["power_mode"], r["backend"], r["config_id"]): r for r in energy_bars}
    hz1_idx = {(r["power_mode"], r["backend"], r["config_id"]): r for r in power_1hz_bars}
    skip_idx = {(r["power_mode"], r["backend"], r["config_id"]): r for r in power_1hz_skipped}

    # Priority ordering of (config_id, backend) slots that actually exist in power telemetry
    preferred_power_slots: list[tuple[str, str, str]] = [
        ("cpk_Q3_sparse", "trt_accel", "CPK Q3 12.5%\nTRT"),
        ("cpk_Q3_sparse", "gpu_static", "CPK Q3 12.5%\nGPU-S"),
        ("cpk_Q3_sparse", "cpu4", "CPK Q3 12.5%\nCPU4"),
        ("cpk_Q3_full", "trt_accel", "CPK Q3 100%\nTRT"),
        ("cpk_Q3_full", "cpu4", "CPK Q3 100%\nCPU4"),
        ("cpk_Q1_sparse", "trt_accel", "CPK Q1 12.5%\nTRT"),
        ("cpk_Q1_sparse", "cpu4", "CPK Q1 12.5%\nCPU4"),
        ("base_Q3_sparse", "trt_accel", "Base Q3 12.5%\nTRT"),
        ("freq_Q3_full", "trt_accel", "FreqC Q3\nTRT"),
        ("mtcl_ft_Q3_full", "trt_accel", "MTCL-FT\nTRT"),
        ("ld_Q3_full", "trt_accel", "LD-FT\nTRT"),
        ("aca_Q3_full", "trt_accel", "ACA-21\nTRT"),
        ("aca_Q3_full", "cpu4", "ACA-21\nCPU4"),
        ("grnn_Q3_sparse", "gpu_native", "GRNN 12.5%\nGPU"),
        ("bartlett_Q3_fixed", "gpu_native", "Bartlett\nGPU"),
        ("bartlett_Q3_fixed", "cpu4", "Bartlett\nCPU4"),
    ]
    present_slots_set = {
        (cid, bk)
        for (_m, bk, cid) in set(energy_idx.keys()) | set(hz1_idx.keys()) | set(skip_idx.keys())
    }
    power_slots: list[tuple[str, str, str]] = [
        sp for sp in preferred_power_slots if (sp[0], sp[1]) in present_slots_set
    ]
    # Append any additional measured/skipped slots not already in preferred_power_slots (up to 18)
    included_pairs = {(sp[0], sp[1]) for sp in power_slots}
    for cid, bk in sorted(present_slots_set):
        if (cid, bk) not in included_pairs and len(power_slots) < 18:
            short_c = BREAKDOWN_LABEL_MAP.get(cid, cid).replace(" ", "\n", 1)
            power_slots.append((cid, bk, f"{short_c}\n[{bk}]"))

    # ---- Panel (c): Sustained Full-Load Incremental Energy per Window (mJ/window) ----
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
        all_e_vals: list[float] = []
        for i, (cid, bk, _lbl) in enumerate(e_slots):
            for mode, dx, col in (("15W", -0.19, COLOR_BLUE), ("10W", +0.19, COLOR_PURPLE)):
                rec = energy_idx.get((mode, bk, cid))
                if rec is None:
                    continue  # Strictly omit unmeasured bars!
                val = float(rec["energy_mj_per_window"])
                all_e_vals.append(val)
                ax_c.bar(
                    i + dx,
                    val,
                    width=bw,
                    color=col,
                    alpha=0.88,
                    edgecolor="#1A1A1A",
                    linewidth=0.6,
                    label=f"{mode} full-load" if i == 0 else None,
                    zorder=3,
                )
                txt = f"{val:.1f}" if val < 100.0 else f"{val:.0f}"
                ax_c.text(
                    i + dx,
                    val,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    color="#222222",
                    rotation=90 if len(e_slots) > 10 else 0,
                    zorder=5,
                )
        pos_vals = [v for v in all_e_vals if v > 0.0]
        if pos_vals and (max(pos_vals) / min(pos_vals) > 25.0) and all(v > 0.0 for v in all_e_vals):
            ax_c.set_yscale("log")
            ax_c.set_ylim(min(pos_vals) * 0.55, max(pos_vals) * 2.8)
        elif all_e_vals:
            ax_c.set_ylim(0.0, max(all_e_vals) * 1.28)
        ax_c.set_xticks(xs)
        ax_c.set_xticklabels([sp[2] for sp in e_slots], fontsize=7.0)
        e_handles = [
            mpatches.Patch(facecolor=COLOR_BLUE, edgecolor="#1A1A1A", label="15 W mode"),
            mpatches.Patch(facecolor=COLOR_PURPLE, edgecolor="#1A1A1A", label="10 W mode"),
        ]
        ax_c.legend(handles=e_handles, loc="upper left", fontsize=8.0, frameon=True)

    ax_c.set_ylabel("Full-Load Incremental Energy (mJ / window)", fontsize=9.1)
    ax_c.set_title("(c) Sustained Full-Load Incremental Energy per Window (unmeasured omitted)", fontsize=10.3, fontweight="bold", pad=8)

    # ---- Panel (d): Measured 1 Hz Replay Board Power (Total & Incremental VDD_IN, W) ----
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
                    # Strictly measured > 0 W bar: idle translucent base + solid incremental cap
                    tot_w = float(rec["total_power_w"])
                    assert tot_w > 0.0
                    idle_w = rec.get("idle_baseline_w")
                    max_w = max(max_w, tot_w)
                    if idle_w is not None and 0.0 < idle_w < tot_w:
                        ax_d.bar(
                            i + dx,
                            idle_w,
                            width=bw,
                            color=col,
                            alpha=0.28,
                            edgecolor="#333333",
                            linewidth=0.5,
                            zorder=3,
                        )
                        ax_d.bar(
                            i + dx,
                            tot_w - idle_w,
                            bottom=idle_w,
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
                            alpha=0.88,
                            edgecolor="#1A1A1A",
                            linewidth=0.65,
                            zorder=3,
                        )
                    inc_w = rec.get("incremental_power_w")
                    lbl_w = f"{tot_w:.2f}\n(+{inc_w:.2f})" if inc_w is not None else f"{tot_w:.2f}"
                    ax_d.text(
                        i + dx,
                        tot_w + 0.15,
                        lbl_w,
                        ha="center",
                        va="bottom",
                        fontsize=6.2,
                        color="#222222",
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
                        fontsize=6.3,
                        fontweight="bold",
                        color=COLOR_ALERT_RED,
                        rotation=90,
                        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FDECEC", "edgecolor": COLOR_ALERT_RED, "lw": 0.6},
                        zorder=6,
                    )
                # Else: unmeasured combo -> strictly omitted (NO bar, NO 0 W)!

        # Idle baseline horizontal reference lines
        for mode, col, ls in (("15W", COLOR_BLUE, "--"), ("10W", COLOR_PURPLE, ":")):
            iv = idle_w_map.get(mode)
            if iv is not None and iv > 0.0:
                ax_d.axhline(iv, color=col, linestyle=ls, linewidth=1.2, alpha=0.85, zorder=2)

        ax_d.set_xticks(xs)
        ax_d.set_xticklabels([sp[2] for sp in p_slots], fontsize=7.0)
        ax_d.set_ylim(0.0, max(max_w * 1.28, 6.0))
        p_handles = [
            mpatches.Patch(facecolor=COLOR_BLUE, alpha=0.92, edgecolor="#1A1A1A", label="15 W 1 Hz ΔVDD_IN (solid over idle)"),
            mpatches.Patch(facecolor=COLOR_PURPLE, alpha=0.92, edgecolor="#1A1A1A", label="10 W 1 Hz ΔVDD_IN (solid over idle)"),
            mpatches.Patch(facecolor="#FDECEC", edgecolor=COLOR_ALERT_RED, label="N/A (overrun): 1 Hz skipped (no bar)"),
        ]
        ax_d.legend(handles=p_handles, loc="upper left", fontsize=7.4, frameon=True)

    ax_d.set_ylabel("Measured 1 Hz Board Power VDD_IN (W)", fontsize=9.1)
    ax_d.set_title("(d) Measured 1 Hz Replay Board Power — Total & Incremental (no 0 W bars)", fontsize=10.3, fontweight="bold", pad=8)

    fig.suptitle(
        "Topic 11: Jetson Orin NX 15 W vs 10 W Stage Latency Breakdown, Full-Load Energy & 1 Hz Power",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.915, bottom=0.08, wspace=0.28, hspace=0.34)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure3(
    data: dict[str, Any],
    out_path: Path,
    *,
    dpi: int = 300,
) -> None:
    """Render Figure 3: Per-window fidelity, 24-config FP16 diagnostics, and thermal/power trajectories."""
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(17.2, 11.4))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    threshold_m = float(data["trt_delta_mae_threshold_m"])

    # ---- Panel (a): Per-window range deviation |pred - ref| (m) over 700 S5 test windows ----
    _style_axes(ax_a, grid_axis="both")
    primary_series: list[dict[str, Any]] = data["primary_series"]
    primary_cid = str(data["primary_config_id"])
    has_any_trace = any(s.get("has_per_window_trace") for s in primary_series)

    path_styles = {
        "gpu_static": (COLOR_BLUE, "-", 1.2, 0.90),
        "gpu_native": (COLOR_BLUE, "-", 1.2, 0.90),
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
        ax_a.axhline(threshold_m, color=COLOR_ALERT_RED, linestyle="--", linewidth=1.3, label=f"{threshold_m:.2f} m bound", zorder=4)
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
            lines = ["Q3 Baselines (TRT Accel |ΔMAE| / P99):"]
            for rb in rep_baselines:
                dm_s = f"{rb['abs_delta_mae_m']:.3f} m" if rb.get("abs_delta_mae_m") is not None else "FAIL"
                p99_s = f"{rb['p99_dev_m']:.3f} m" if rb.get("p99_dev_m") is not None else "n/a"
                lines.append(f"  {rb['label']}: {dm_s} / {p99_s}")
            ax_a.text(
                0.985, 0.965, "\n".join(lines), transform=ax_a.transAxes,
                ha="right", va="top", fontsize=6.8, color="#222222", family="monospace",
                bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FAFAFA", "edgecolor": "#BDBDBD", "lw": 0.65},
                zorder=6,
            )
        ax_a.legend(loc="lower right", fontsize=7.5, frameon=True)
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
        ax_a.axhline(threshold_m, color=COLOR_ALERT_RED, linestyle="--", linewidth=1.3, label=f"{threshold_m:.2f} m threshold")
        ax_a.set_xticks(xs)
        ax_a.set_xticklabels([s["label"] for s in primary_series], fontsize=8.0)
        ax_a.set_ylabel("Range Deviation Summary (m, log scale)", fontsize=9.1)
        ax_a.legend(loc="upper left", fontsize=7.6, frameon=True)
    else:
        ax_a.text(
            0.5, 0.5, "No fidelity records available for Panel (a)",
            transform=ax_a.transAxes, ha="center", va="center", color=COLOR_SLATE, style="italic",
        )

    ax_a.set_title(
        f"(a) Per-Window Range Fidelity ({NEURAL_24_LABEL_MAP.get(primary_cid, primary_cid)})",
        fontsize=10.3,
        fontweight="bold",
        pad=8,
    )

    # ---- Panel (b): FP16 Probe vs Final TRT Accel |ΔMAE| across all 24 neural configs ----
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
            f"Hard limit: {threshold_m:.2f} m",
            ha="left",
            va="bottom",
            fontsize=7.4,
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
            mlines.Line2D([], [], marker="^", linestyle="None", markersize=6.8, markerfacecolor="white", markeredgecolor=COLOR_PURPLE, markeredgewidth=1.3, label="FP16 probe"),
            mlines.Line2D([], [], marker="o", linestyle="None", markersize=6.8, markerfacecolor=COLOR_TEAL, markeredgecolor="#111111", label="Final TRT: Pure FP16"),
            mlines.Line2D([], [], marker="s", linestyle="None", markersize=6.8, markerfacecolor=COLOR_AMBER, markeredgecolor="#111111", label="Final TRT: FP32-protected mixed"),
            mlines.Line2D([], [], marker="X", linestyle="None", markersize=6.8, color=COLOR_ALERT_RED, label="Non-finite / Failed"),
        ]
        ax_b.legend(handles=b_handles, loc="lower right", fontsize=7.2, frameon=True)

    ax_b.set_title("(b) TensorRT FP16 Probe vs Final Accelerated |ΔMAE| (All 24 Neural Configs)", fontsize=10.3, fontweight="bold", pad=8)

    # ---- Panel (c) & (d): Same-(config, backend) 15 W vs 10 W Power & Thermal Trajectories ----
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
        for mode, col, ls in mode_styles:
            entry = th_map.get(mode)
            if not entry or not entry.get("t_s"):
                continue
            ts = [float(x) for x in entry["t_s"]]
            ws = [float(x) for x in entry.get("vdd_in_w", [])]
            tjs = [float(x) for x in entry.get("tj_c", [])]
            if ts:
                max_t = max(max_t, max(ts))

            if len(ts) == len(ws):
                pts_w = [(t, w) for t, w in zip(ts, ws) if math.isfinite(t) and math.isfinite(w)]
                if pts_w:
                    ax_c.plot(
                        [p[0] for p in pts_w], [p[1] for p in pts_w],
                        color=col, linestyle=ls, linewidth=1.4, label=f"{mode} VDD_IN (W)", zorder=4,
                    )
            idle_w = entry.get("idle_vdd_in_w")
            if idle_w is not None and math.isfinite(float(idle_w)):
                ax_c.axhline(
                    float(idle_w), color=col, linestyle="--", linewidth=1.0, alpha=0.75,
                    label=f"{mode} idle ({float(idle_w):.2f} W)", zorder=2,
                )

            if len(ts) == len(tjs):
                pts_tj = [(t, v) for t, v in zip(ts, tjs) if math.isfinite(t) and math.isfinite(v)]
                if pts_tj:
                    ax_d.plot(
                        [p[0] for p in pts_tj], [p[1] for p in pts_tj],
                        color=col, linestyle=ls, linewidth=1.4, label=f"{mode} tj (°C)", zorder=4,
                    )
            cool_tgt = entry.get("cooldown_target_tj_c")
            if cool_tgt is not None and math.isfinite(float(cool_tgt)):
                ax_d.axhline(
                    float(cool_tgt), color=col, linestyle="--", linewidth=1.1, alpha=0.80,
                    label=f"{mode} idle + {COOLDOWN_DELTA_C:.0f} °C ({float(cool_tgt):.1f} °C)", zorder=2,
                )

        # Shade steady-state integration windows [15, 60] s (and [75, 120] s when 1 Hz replay ran)
        any_replay_ran = any(
            not bool(th_map.get(m, {}).get("replay_1hz_skipped", False))
            for m in ("15W", "10W")
            if m in th_map
        )
        for ax_t in (ax_c, ax_d):
            ax_t.axvspan(ss_start, ss_end, color="#DCEEF8", alpha=0.50, zorder=1)
            ax_t.axvline(60.0, color="#666666", linestyle=":", linewidth=1.1, zorder=2)
            if any_replay_ran and max_t >= 115.0:
                ax_t.axvspan(60.0 + ss_start, 60.0 + ss_end, color="#E8F5EC", alpha=0.50, zorder=1)
                ax_t.axvline(120.0, color="#666666", linestyle=":", linewidth=1.1, zorder=2)
            ax_t.set_xlim(0.0, max_t)
            ax_t.set_xlabel(
                "Elapsed Time (s): Full-Load [0–60] → 1 Hz Replay [60–120] → Cooldown"
                if any_replay_ran
                else "Elapsed Time (s): Full-Load [0–60] → Cooldown (1 Hz Replay Skipped: Overrun)",
                fontsize=8.8,
            )

        # Annotate shaded windows cleanly at top of panels
        for ax_t in (ax_c, ax_d):
            yl_lo, yl_hi = ax_t.get_ylim()
            ax_t.set_ylim(yl_lo, yl_lo + (yl_hi - yl_lo) * 1.15)
            _, new_hi = ax_t.get_ylim()
            ax_t.text(
                0.5 * (ss_start + ss_end), new_hi - 0.02 * (new_hi - yl_lo),
                "Full-load steady\n[15 s, 60 s]", ha="center", va="top", fontsize=7.2,
                fontweight="bold", color=COLOR_NAVY, zorder=6,
            )
            if any_replay_ran and max_t >= 115.0:
                ax_t.text(
                    60.0 + 0.5 * (ss_start + ss_end), new_hi - 0.02 * (new_hi - yl_lo),
                    "1 Hz steady\n[75 s, 120 s]", ha="center", va="top", fontsize=7.2,
                    fontweight="bold", color=COLOR_TEAL, zorder=6,
                )
        ax_c.legend(loc="lower right", fontsize=7.4, frameon=True, ncol=2)
        ax_d.legend(loc="lower right", fontsize=7.4, frameon=True, ncol=2)
    else:
        # Honest degradation when raw time-series files are absent (never fabricate trajectories!)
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
    ax_c.set_title(f"(c) Power Trajectory (15 W vs 10 W, Same Config: {th_label})", fontsize=10.1, fontweight="bold", pad=8)
    ax_d.set_ylabel("Junction Temperature tj (°C)", fontsize=9.1)
    ax_d.set_title(f"(d) Junction Thermal Trajectory & Idle + 3 °C Cooldown ({th_label})", fontsize=10.1, fontweight="bold", pad=8)

    fig.suptitle(
        "Topic 11: Deployment Numerical Fidelity, TensorRT FP16 Diagnostics & Sustained Thermal Stability",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.915, bottom=0.07, wspace=0.25, hspace=0.30)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# End-to-end figure generation orchestrator
# ---------------------------------------------------------------------------


def generate_all_figures(
    summary_dir: Path | str,
    output_dir: Path | str,
    *,
    raw_dir: Path | str | None = None,
    topic08_csv: Path | str = DEFAULT_TOPIC08_CSV,
    topic09_csv: Path | str = DEFAULT_TOPIC09_CSV,
    topic10_csv: Path | str = DEFAULT_TOPIC10_CSV,
    pareto_mode: str = "15W",
    dpi: int = 300,
    allow_failed_diagnostic: bool = False,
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
    )

    # Prepare Figure 1 (pure stdlib): 3 strictly homogeneous-backend Q3 Pareto panels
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
        front = compute_empirical_pareto_front(pts)
        pareto_panels.append(
            {
                "backend": bk_group,
                "title": panel_title,
                "points": pts,
                "pareto_front": front,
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

    # Lazy-import matplotlib ONLY here when rendering
    import matplotlib

    matplotlib.use("Agg")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = out_dir / FIGURE_FILENAMES[0]
    p2 = out_dir / FIGURE_FILENAMES[1]
    p3 = out_dir / FIGURE_FILENAMES[2]

    with matplotlib.rc_context({"font.sans-serif": ["DejaVu Sans"], "axes.unicode_minus": False}):
        _render_figure1(pareto_panels, p1, pareto_mode=cmode, dpi=dpi)
        _render_figure2(fig2_data, p2, dpi=dpi)
        _render_figure3(fig3_data, p3, dpi=dpi)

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
        help="Destination directory for Topic 11 PNG figures (default: doc/report/figures)",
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
        help="Explicitly permit rendering diagnostic plots even when summary.json status is FAIL",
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
