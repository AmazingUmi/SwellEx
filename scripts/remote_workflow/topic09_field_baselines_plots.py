"""Generate 300-DPI Topic 09 field-baseline diagnostic figures from audited outputs.

Reads verified deliverables in ``output/data/topic09-field-baselines-summary/``:
- ``summary.json`` (enforcing ``status == "PASS"``)
- ``slot_metrics.csv`` (Topic 09 new neural field-baseline slots: ``NiuFNN``,
  ``ACA_Paper``, ``LD_Paper``, ``MTCL_Paper``)
- ``reference_rows.csv`` (read-only reference rows: ``complex_BridgeProtoNet`` ``bs=16``,
  ``GRNN_periodic_blocked``, ``Bartlett_MFP``, ``LFDMFP``, and ``bs=64 @ 100%`` baselines)
- ``main_matrix_completed.csv`` (10-column cross-density matrix schema)
- ``bs16_vs_bs64_sanity.csv`` (``100% @ bs=16`` vs ``100% @ bs=64`` sanity reference)
- Optional Task 9.4 factor logits archive (default
  ``<summary-dir>/fig4d_kernel_factors/6cee73f3_factor_logits.npz``)

Outputs up to four publication-ready 300-DPI PNG figures to ``--output-dir``
(default ``doc/report/figures/``):
1. ``topic09-cross-density-field-baselines.png``
2. ``topic09-zone-error-decomposition.png``
3. ``topic09-bs16-vs-bs64-sanity-and-q5.png``
4. ``topic09-fig4d-product-kernel-factors.png`` (generated when ``--factor-logits-npz``
   exists; skipped cleanly with a log note if absent unless ``--require-factor-logits``
   is specified)

All top-level definitions and data preparation helpers (including ``.npz`` parsing)
use only the Python standard library (never loading ``matplotlib``, ``numpy``,
``scipy``, ``h5py``, or ``torch`` on import or ``--help``). Rendering lazy-imports
``matplotlib`` under the ``Agg`` backend without importing ``numpy``.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
from pathlib import Path
import re
import statistics
import struct
import sys
from typing import Iterable
import zipfile

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY_DIR = PROJECT / "output" / "data" / "topic09-field-baselines-summary"
DEFAULT_OUTPUT_DIR = PROJECT / "doc" / "report" / "figures"
DEFAULT_FACTOR_LOGITS_RELPATH = Path("fig4d_kernel_factors") / "6cee73f3_factor_logits.npz"

CORE_FIGURE_FILENAMES: tuple[str, str, str] = (
    "topic09-cross-density-field-baselines.png",
    "topic09-zone-error-decomposition.png",
    "topic09-bs16-vs-bs64-sanity-and-q5.png",
)
OPTIONAL_FIG4D_FILENAME = "topic09-fig4d-product-kernel-factors.png"
FIGURE_FILENAMES: tuple[str, str, str, str] = CORE_FIGURE_FILENAMES + (OPTIONAL_FIG4D_FILENAME,)

DENSITIES: tuple[str, ...] = ("100%", "50%", "25%", "12.5%")
STRIDES: tuple[int, ...] = (1, 2, 4, 8)
STRIDE_TO_DENSITY: dict[int, str] = {1: "100%", 2: "50%", 4: "25%", 8: "12.5%"}
DENSITY_TO_MATRIX_COL: dict[str, str] = {
    "100%": "mae_100pct_m",
    "50%": "mae_50pct_m",
    "25%": "mae_25pct_m",
    "12.5%": "mae_12p5pct_m",
}

QUADRANTS_SCM: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4")
QUADRANTS_ALL: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4", "Q5")
SCM_ONLY_VARIANTS: tuple[str, ...] = ("ACA_Paper", "LD_Paper", "MTCL_Paper")
FIELD_NEURAL_VARIANTS: tuple[str, ...] = ("MTCL_Paper", "NiuFNN", "LD_Paper", "ACA_Paper")

NEAR_ZONE_UPPER_KM = 1.15
FAR_ZONE_LOWER_KM = 1.65

# Colorblind-safe Okabe-Ito publication palette
COLOR_BLUE = "#0072B2"
COLOR_VERMILION = "#D55E00"
COLOR_TEAL = "#009E73"
COLOR_PURPLE = "#CC79A7"
COLOR_AMBER = "#E69F00"
COLOR_SLATE = "#4D5B6B"
COLOR_BROWN = "#7A4B2A"
COLOR_DARK_GRAY = "#5E5E5E"
COLOR_SKY = "#56B4E9"

# (variant, legend_label, short_label, batch_size_filter, color, marker, linestyle, lw)
FIGURE1_CURVE_SPECS: tuple[tuple[str, str, str, int | None, str, str, str, float], ...] = (
    ("complex_BridgeProtoNet", "ComplexBridgeProtoNet (Ours, bs=16)", "BridgeProto\n(Ours)", 16, COLOR_BLUE, "o", "-", 2.5),
    ("MTCL_Paper", "MTCL_Paper (adapted, bs=16)", "MTCL_Paper\n(adapted)", 16, COLOR_VERMILION, "s", "-", 1.9),
    ("NiuFNN", "NiuFNN (adapted, bs=16)", "NiuFNN\n(adapted)", 16, COLOR_TEAL, "^", "-", 1.9),
    ("LD_Paper", "LD_Paper (adapted, bs=16)", "LD_Paper\n(adapted)", 16, COLOR_PURPLE, "D", "-", 1.9),
    ("ACA_Paper", "ACA_Paper (adapted, bs=16)", "ACA_Paper\n(adapted)", 16, COLOR_AMBER, "v", "-", 1.9),
    ("GRNN_periodic_blocked", "GRNN (periodic_blocked, n=1)", "GRNN\n(p-blocked)", None, COLOR_SLATE, "P", "--", 1.7),
)

NEURAL_ZONE_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    ("complex_BridgeProtoNet", "ComplexBridgeProtoNet (Ours)", "BridgeProto\n(Ours)", COLOR_BLUE, "o"),
    ("MTCL_Paper", "MTCL_Paper (adapted)", "MTCL_Paper\n(adapted)", COLOR_VERMILION, "s"),
    ("NiuFNN", "NiuFNN (adapted)", "NiuFNN\n(adapted)", COLOR_TEAL, "^"),
    ("LD_Paper", "LD_Paper (adapted)", "LD_Paper\n(adapted)", COLOR_PURPLE, "D"),
    ("ACA_Paper", "ACA_Paper (adapted)", "ACA_Paper\n(adapted)", COLOR_AMBER, "v"),
)

SANITY_VARIANT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("MTCL_Paper", "MTCL_Paper (adapted)", COLOR_VERMILION),
    ("NiuFNN", "NiuFNN (adapted)", COLOR_TEAL),
    ("LD_Paper", "LD_Paper (adapted)", COLOR_PURPLE),
    ("ACA_Paper", "ACA_Paper (adapted)", COLOR_AMBER),
)

SANITY_SCOPE_SPECS: tuple[tuple[str, str], ...] = (
    ("SCM_Q1_Q4", "SCM Q1-Q4\n(Macro)"),
    ("Q1", "Q1\n(f22 s1)"),
    ("Q2", "Q2\n(f22 s1)"),
    ("Q3", "Q3\n(f64 s9)"),
    ("Q4", "Q4\n(f64 s9)"),
    ("Q5", "Q5 (RBD)\n(NiuFNN)"),
)

QUADRANT_PANEL_TITLES: dict[str, str] = {
    "SCM_Q1_Q4": "(a) SCM Q1-Q4 Macro-Average (bs=16)",
    "Q5": "(b) Q5 RBD (f22 s1, before -> after)",
    "Q1": "(c) Q1 SCM (f22 s1, before -> after)",
    "Q2": "(d) Q2 SCM (f22 s1, after -> before)",
    "Q3": "(e) Q3 SCM (f64 s9, before -> after)",
    "Q4": "(f) Q4 SCM (f64 s9, after -> before)",
}

FACTOR_LOGITS_REQUIRED_KEYS: tuple[str, ...] = (
    "query_indices",
    "query_target_km",
    "query_pred_km",
    "query_w_ld",
    "query_psi",
    "query_gamma_rad",
    "support_range_km",
    "dir_logits",
    "rad_penalty",
    "str_logits_contrib",
    "total_logits",
    "weights",
    "factor_reconstruction_max_abs_diff",
    "softmax_weights_max_abs_diff",
)

_NPY_DTYPE_MAP: dict[str, tuple[str, int]] = {
    "f4": ("f", 4),
    "f8": ("d", 8),
    "i1": ("b", 1),
    "u1": ("B", 1),
    "b1": ("?", 1),
    "i2": ("h", 2),
    "u2": ("H", 2),
    "i4": ("i", 4),
    "u4": ("I", 4),
    "i8": ("q", 8),
    "u8": ("Q", 8),
}


def format_signed_no_neg_zero(value: float, decimals: int = 1, suffix: str = "") -> str:
    """Format a signed float while strictly preventing ``-0.0`` / ``+0.0`` output."""
    if not math.isfinite(value):
        return f"nan{suffix}"
    threshold = 0.5 * (10.0 ** (-decimals))
    if abs(value) < threshold:
        return f"{0.0:.{decimals}f}{suffix}"
    return f"{value:+.{decimals}f}{suffix}"


def format_unsigned_no_neg_zero(value: float, decimals: int = 1, suffix: str = "") -> str:
    """Format an unsigned float while strictly preventing ``-0.0`` output."""
    if not math.isfinite(value):
        return f"nan{suffix}"
    threshold = 0.5 * (10.0 ** (-decimals))
    if abs(value) < threshold:
        return f"{0.0:.{decimals}f}{suffix}"
    return f"{value:.{decimals}f}{suffix}"


def _mean_and_sd(values: list[float]) -> tuple[float, float]:
    """Return sample mean and sample SD (ddof=1, or 0.0 when n == 1)."""
    if not values:
        raise ValueError("Cannot compute mean/SD of empty sequence")
    mean_v = math.fsum(values) / len(values)
    sd_v = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean_v, sd_v


def _parse_optional_float(raw: object) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"none", "null", "n/a", "na", "nan"}:
        return None
    val = float(text)
    return val if math.isfinite(val) else None


def _parse_optional_int(raw: object) -> int | None:
    val = _parse_optional_float(raw)
    if val is None:
        return None
    return int(round(val))


def _canonical_variant(raw: str) -> str:
    text = str(raw).strip()
    if text == "GRNN":
        return "GRNN_periodic_blocked"
    if text == "LFDMFP_v2":
        return "LFDMFP"
    return text


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_npy_bytes_stdlib(raw: bytes, label: str) -> tuple[tuple[int, ...], list[float | int | bool]]:
    """Parse a C-contiguous 0D/1D/2D NumPy ``.npy`` buffer using only the Python standard library."""
    if len(raw) < 10 or raw[:6] != b"\x93NUMPY":
        raise ValueError(f"Invalid NPY header magic in {label}")
    major = raw[6]
    if major == 1:
        header_len = struct.unpack("<H", raw[8:10])[0]
        data_offset = 10 + header_len
    elif major in (2, 3):
        if len(raw) < 12:
            raise ValueError(f"Truncated NPY v{major} header in {label}")
        header_len = struct.unpack("<I", raw[8:12])[0]
        data_offset = 12 + header_len
    else:
        raise ValueError(f"Unsupported NPY version {major} in {label}")
    if data_offset > len(raw):
        raise ValueError(f"Truncated NPY header payload in {label}")

    header = ast.literal_eval(raw[data_offset - header_len : data_offset].decode("latin1").strip())
    if not isinstance(header, dict):
        raise ValueError(f"Malformed NPY header dict in {label}")
    shape_raw = header.get("shape")
    if not isinstance(shape_raw, tuple):
        raise ValueError(f"Invalid NPY shape {shape_raw!r} in {label}")
    shape = tuple(int(dim) for dim in shape_raw)
    if len(shape) > 2:
        raise ValueError(f"Unsupported >2D NPY shape {shape} in {label}")
    if bool(header.get("fortran_order")) and len(shape) == 2 and shape[0] > 1 and shape[1] > 1:
        raise ValueError(f"Fortran-ordered 2D NPY arrays are unsupported in {label}")

    descr = str(header.get("descr", ""))
    if len(descr) < 3:
        raise ValueError(f"Unsupported NPY descr {descr!r} in {label}")
    endian_prefix = descr[0]
    dtype_code = descr[1:]
    if dtype_code not in _NPY_DTYPE_MAP:
        raise ValueError(f"Unsupported NPY dtype {descr!r} in {label}")
    fmt_char, itemsize = _NPY_DTYPE_MAP[dtype_code]

    if endian_prefix == "<":
        endian = "<"
    elif endian_prefix == ">":
        endian = ">"
    elif endian_prefix == "|":
        endian = "<"
    elif endian_prefix == "=":
        endian = "<" if sys.byteorder == "little" else ">"
    else:
        raise ValueError(f"Unsupported NPY endianness {descr!r} in {label}")

    n_elems = 1
    for dim in shape:
        if dim < 0:
            raise ValueError(f"Negative NPY dimension in shape {shape} for {label}")
        n_elems *= dim

    payload = raw[data_offset:]
    expected_bytes = n_elems * itemsize
    if len(payload) != expected_bytes:
        raise ValueError(
            f"Unexpected payload byte count {len(payload)} != {expected_bytes} for shape {shape} in {label}"
        )
    if n_elems == 0:
        return shape, []
    values = list(struct.unpack(f"{endian}{n_elems}{fmt_char}", payload))
    return shape, values


def _read_npz_arrays_stdlib(
    npz_path: Path,
    keys: Iterable[str],
) -> dict[str, tuple[tuple[int, ...], list[float | int | bool]]]:
    """Read specified array keys from a ``.npz`` archive using only stdlib ``zipfile`` + ``struct``."""
    out: dict[str, tuple[tuple[int, ...], list[float | int | bool]]] = {}
    with zipfile.ZipFile(npz_path, "r") as zf:
        names = set(zf.namelist())
        for key in keys:
            member = f"{key}.npy"
            if member not in names:
                raise KeyError(f"Missing required member {member!r} in {npz_path}")
            out[key] = _read_npy_bytes_stdlib(zf.read(member), f"{npz_path}:{member}")
    return out


def _extract_scalar_float(shape: tuple[int, ...], values: list[float | int | bool], key: str) -> float:
    if shape not in ((), (1,)) or len(values) != 1:
        raise ValueError(f"Expected scalar array for {key!r}, got shape={shape}")
    return float(values[0])


def _extract_1d_float(shape: tuple[int, ...], values: list[float | int | bool], key: str) -> list[float]:
    if len(shape) == 1:
        return [float(v) for v in values]
    if len(shape) == 2 and (shape[0] == 1 or shape[1] == 1):
        return [float(v) for v in values]
    raise ValueError(f"Expected 1D array for {key!r}, got shape={shape}")


def _extract_1d_int(shape: tuple[int, ...], values: list[float | int | bool], key: str) -> list[int]:
    if len(shape) == 1:
        return [int(v) for v in values]
    if len(shape) == 2 and (shape[0] == 1 or shape[1] == 1):
        return [int(v) for v in values]
    raise ValueError(f"Expected 1D integer array for {key!r}, got shape={shape}")


def _extract_2d_float(shape: tuple[int, ...], values: list[float | int | bool], key: str) -> list[list[float]]:
    if len(shape) != 2:
        raise ValueError(f"Expected 2D array for {key!r}, got shape={shape}")
    n_rows, n_cols = shape
    return [
        [float(values[r * n_cols + c]) for c in range(n_cols)]
        for r in range(n_rows)
    ]


def load_factor_logits_npz(npz_path: Path) -> dict[str, object]:
    """Load and validate Task 9.4 per-support-slot factor logits ``.npz`` using pure stdlib."""
    resolved = npz_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Factor logits archive not found: {resolved}")

    arrays = _read_npz_arrays_stdlib(resolved, FACTOR_LOGITS_REQUIRED_KEYS)

    query_indices = _extract_1d_int(*arrays["query_indices"], "query_indices")
    query_target_km = _extract_1d_float(*arrays["query_target_km"], "query_target_km")
    query_pred_km = _extract_1d_float(*arrays["query_pred_km"], "query_pred_km")
    query_w_ld = _extract_1d_float(*arrays["query_w_ld"], "query_w_ld")
    query_psi = _extract_1d_float(*arrays["query_psi"], "query_psi")
    query_gamma_rad = _extract_1d_float(*arrays["query_gamma_rad"], "query_gamma_rad")
    support_range_km = _extract_1d_float(*arrays["support_range_km"], "support_range_km")

    dir_logits = _extract_2d_float(*arrays["dir_logits"], "dir_logits")
    rad_penalty = _extract_2d_float(*arrays["rad_penalty"], "rad_penalty")
    str_logits_contrib = _extract_2d_float(*arrays["str_logits_contrib"], "str_logits_contrib")
    total_logits = _extract_2d_float(*arrays["total_logits"], "total_logits")
    weights = _extract_2d_float(*arrays["weights"], "weights")

    factor_max_diff = _extract_scalar_float(
        *arrays["factor_reconstruction_max_abs_diff"],
        "factor_reconstruction_max_abs_diff",
    )
    softmax_max_diff = _extract_scalar_float(
        *arrays["softmax_weights_max_abs_diff"],
        "softmax_weights_max_abs_diff",
    )

    n_queries = len(query_indices)
    n_support = len(support_range_km)
    if n_queries < 1 or n_support < 1:
        raise ValueError(f"Empty factor logits archive {resolved}: n_queries={n_queries}, n_support={n_support}")

    for name, vec in (
        ("query_target_km", query_target_km),
        ("query_pred_km", query_pred_km),
        ("query_w_ld", query_w_ld),
        ("query_psi", query_psi),
        ("query_gamma_rad", query_gamma_rad),
    ):
        if len(vec) != n_queries:
            raise ValueError(f"Length mismatch for {name}: {len(vec)} != {n_queries}")

    for name, mat in (
        ("dir_logits", dir_logits),
        ("rad_penalty", rad_penalty),
        ("str_logits_contrib", str_logits_contrib),
        ("total_logits", total_logits),
        ("weights", weights),
    ):
        if len(mat) != n_queries or any(len(row) != n_support for row in mat):
            raise ValueError(f"Shape mismatch for {name}: expected ({n_queries}, {n_support})")

    if not math.isfinite(factor_max_diff) or factor_max_diff > 1.0e-4:
        raise ValueError(f"Factor reconstruction residual exceeded tolerance: {factor_max_diff}")
    if not math.isfinite(softmax_max_diff) or softmax_max_diff > 1.0e-4:
        raise ValueError(f"Softmax weight residual exceeded tolerance: {softmax_max_diff}")

    return {
        "npz_path": resolved,
        "n_queries": n_queries,
        "n_support": n_support,
        "query_indices": query_indices,
        "query_target_km": query_target_km,
        "query_pred_km": query_pred_km,
        "query_w_ld": query_w_ld,
        "query_psi": query_psi,
        "query_gamma_rad": query_gamma_rad,
        "support_range_km": support_range_km,
        "dir_logits": dir_logits,
        "rad_penalty": rad_penalty,
        "str_logits_contrib": str_logits_contrib,
        "total_logits": total_logits,
        "weights": weights,
        "factor_reconstruction_max_abs_diff": factor_max_diff,
        "softmax_weights_max_abs_diff": softmax_max_diff,
    }


def load_summary_inputs(
    summary_dir: Path,
    *,
    factor_logits_npz: Path | None = None,
    require_factor_logits: bool = False,
) -> dict[str, object]:
    """Load and validate Topic 09 audited summary tables and optional Task 9.4 ``.npz``."""
    sdir = summary_dir.resolve()
    summary_path = sdir / "summary.json"
    slot_metrics_path = sdir / "slot_metrics.csv"
    reference_rows_path = sdir / "reference_rows.csv"
    main_matrix_path = sdir / "main_matrix_completed.csv"
    sanity_path = sdir / "bs16_vs_bs64_sanity.csv"

    required_files = (
        summary_path,
        slot_metrics_path,
        reference_rows_path,
        main_matrix_path,
        sanity_path,
    )
    for req in required_files:
        if not req.is_file():
            raise FileNotFoundError(f"Missing required Topic 09 input: {req}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or summary.get("status") != "PASS":
        status_val = summary.get("status") if isinstance(summary, dict) else type(summary).__name__
        raise ValueError(f"Refusing to plot from non-PASS Topic 09 summary.json (status={status_val!r})")

    resolved_factor_path = (
        factor_logits_npz.resolve()
        if factor_logits_npz is not None
        else (sdir / DEFAULT_FACTOR_LOGITS_RELPATH).resolve()
    )
    factor_logits: dict[str, object] | None = None
    if resolved_factor_path.is_file():
        factor_logits = load_factor_logits_npz(resolved_factor_path)
    elif require_factor_logits:
        raise FileNotFoundError(
            f"Required Task 9.4 factor logits archive not found (--require-factor-logits): {resolved_factor_path}"
        )

    return {
        "summary_dir": sdir,
        "summary": summary,
        "slot_metrics": _read_csv_rows(slot_metrics_path),
        "reference_rows": _read_csv_rows(reference_rows_path),
        "main_matrix": _read_csv_rows(main_matrix_path),
        "bs16_vs_bs64_sanity": _read_csv_rows(sanity_path),
        "factor_logits_path": resolved_factor_path,
        "factor_logits": factor_logits,
    }


def _collect_combined_slot_rows(inputs: dict[str, object]) -> list[dict[str, object]]:
    """Combine ``slot_metrics.csv`` and ``reference_rows.csv`` into typed records."""
    combined: list[dict[str, object]] = []
    for source_tag, key in (("slot_metrics", "slot_metrics"), ("reference_rows", "reference_rows")):
        raw_rows = inputs[key]
        assert isinstance(raw_rows, list)
        for row in raw_rows:
            quad = str(row.get("quadrant", "")).strip()
            variant = _canonical_variant(str(row.get("variant", "")))
            if not quad or not variant:
                continue
            combined.append(
                {
                    "source": source_tag,
                    "quadrant": quad,
                    "method": str(row.get("method", "")).strip(),
                    "variant": variant,
                    "batch_size": _parse_optional_int(row.get("batch_size")),
                    "stride": _parse_optional_int(row.get("stride")),
                    "seed": _parse_optional_int(row.get("seed")),
                    "mae_m": _parse_optional_float(row.get("mae_m")),
                    "rmse_m": _parse_optional_float(row.get("rmse_m")),
                    "debiased_rmse_m": _parse_optional_float(row.get("debiased_rmse_m")),
                    "bias_m": _parse_optional_float(row.get("bias_m")),
                    "abs_bias_m": _parse_optional_float(row.get("abs_bias_m")),
                    "bias_energy_share": _parse_optional_float(row.get("bias_energy_share")),
                    "near_mae_m": _parse_optional_float(row.get("near_mae_m")),
                    "mid_mae_m": _parse_optional_float(row.get("mid_mae_m")),
                    "far_mae_m": _parse_optional_float(row.get("far_mae_m")),
                    "near_bias_m": _parse_optional_float(row.get("near_bias_m")),
                    "mid_bias_m": _parse_optional_float(row.get("mid_bias_m")),
                    "far_bias_m": _parse_optional_float(row.get("far_bias_m")),
                }
            )
    return combined


def _index_main_matrix(rows: list[dict[str, str]]) -> dict[tuple[str, str, int | None], dict[str, str]]:
    indexed: dict[tuple[str, str, int | None], dict[str, str]] = {}
    for row in rows:
        scope = str(row.get("scope", "")).strip()
        variant = _canonical_variant(str(row.get("variant", "")))
        bs = _parse_optional_int(row.get("batch_size"))
        if scope and variant:
            indexed[(scope, variant, bs)] = row
    return indexed


def _aggregate_metric_over_scope(
    records: list[dict[str, object]],
    *,
    scope: str,
    variant: str,
    batch_size: int | None,
    stride: int,
    metric_key: str,
) -> tuple[float, float, int] | None:
    """Compute equal-weight mean and seed-aligned SD for ``metric_key`` over ``scope``."""
    target_quads = QUADRANTS_SCM if scope == "SCM_Q1_Q4" else (scope,)
    matched = [
        r
        for r in records
        if r["quadrant"] in target_quads
        and r["variant"] == variant
        and r["stride"] == stride
        and (batch_size is None or r["batch_size"] == batch_size)
        and r[metric_key] is not None
    ]
    if not matched:
        return None

    if len(target_quads) == 1:
        vals = [float(r[metric_key]) for r in matched]
        mean_v, sd_v = _mean_and_sd(vals)
        return mean_v, sd_v, len(vals)

    by_seed: dict[int | None, dict[str, list[float]]] = {}
    for r in matched:
        seed_val = r["seed"] if isinstance(r["seed"], int) else None
        q = str(r["quadrant"])
        by_seed.setdefault(seed_val, {}).setdefault(q, []).append(float(r[metric_key]))

    complete_seed_macros: list[float] = []
    for seed_key in sorted(by_seed.keys(), key=lambda s: (-1 if s is None else s)):
        q_map = by_seed[seed_key]
        if all(q in q_map for q in target_quads):
            q_means = [math.fsum(q_map[q]) / len(q_map[q]) for q in target_quads]
            complete_seed_macros.append(math.fsum(q_means) / len(target_quads))

    if complete_seed_macros:
        mean_v, sd_v = _mean_and_sd(complete_seed_macros)
        return mean_v, sd_v, len(complete_seed_macros)

    quad_means: list[float] = []
    for q in target_quads:
        q_vals = [float(r[metric_key]) for r in matched if r["quadrant"] == q]
        if not q_vals:
            return None
        quad_means.append(math.fsum(q_vals) / len(q_vals))
    return math.fsum(quad_means) / len(quad_means), 0.0, 1


def _resolve_physical_ref_mae(
    records: list[dict[str, object]],
    matrix_index: dict[tuple[str, str, int | None], dict[str, str]],
    *,
    scope: str,
    variant: str,
) -> float | None:
    """Resolve density-invariant physical baseline MAE (m) for ``Bartlett_MFP`` or ``LFDMFP``."""
    mat_row = matrix_index.get((scope, variant, None))
    if mat_row is not None:
        v = _parse_optional_float(mat_row.get("mae_100pct_m"))
        if v is not None:
            return v

    target_quads = QUADRANTS_SCM if scope == "SCM_Q1_Q4" else (scope,)
    quad_vals: list[float] = []
    for q in target_quads:
        hits = [
            float(r["mae_m"])
            for r in records
            if r["quadrant"] == q and r["variant"] == variant and r["mae_m"] is not None
        ]
        if not hits:
            return None
        quad_vals.append(math.fsum(hits) / len(hits))
    return math.fsum(quad_vals) / len(quad_vals)


def prepare_figure1_data(inputs: dict[str, object]) -> dict[str, object]:
    """Prepare 2x3 cross-density curve data (``SCM_Q1_Q4``, ``Q5``, and ``Q1``-``Q4``)."""
    records = _collect_combined_slot_rows(inputs)
    main_matrix = inputs["main_matrix"]
    assert isinstance(main_matrix, list)
    matrix_index = _index_main_matrix(main_matrix)

    panel_order = ("SCM_Q1_Q4", "Q5", "Q1", "Q2", "Q3", "Q4")
    panels: dict[str, dict[str, object]] = {}

    for scope in panel_order:
        curves: list[dict[str, object]] = []
        excluded_na: list[str] = []

        for variant, legend_label, short_label, bs_filter, color, marker, linestyle, lw in FIGURE1_CURVE_SPECS:
            if scope == "Q5" and variant in SCM_ONLY_VARIANTS:
                excluded_na.append(variant)
                continue

            mat_row = matrix_index.get((scope, variant, bs_filter))
            means_m: list[float] = []
            sds_m: list[float] = []
            ns: list[int] = []

            for density, stride in zip(DENSITIES, STRIDES):
                slot_stats = _aggregate_metric_over_scope(
                    records,
                    scope=scope,
                    variant=variant,
                    batch_size=bs_filter,
                    stride=stride,
                    metric_key="mae_m",
                )
                mat_val = _parse_optional_float(mat_row.get(DENSITY_TO_MATRIX_COL[density])) if mat_row else None

                if mat_val is not None:
                    mean_v = mat_val
                    sd_v = slot_stats[1] if slot_stats is not None else 0.0
                    n_v = slot_stats[2] if slot_stats is not None else (1 if bs_filter is None else 3)
                elif slot_stats is not None:
                    mean_v, sd_v, n_v = slot_stats
                else:
                    raise ValueError(
                        f"Missing Figure 1 MAE data for scope={scope!r}, variant={variant!r}, "
                        f"batch_size={bs_filter!r}, density={density!r}"
                    )
                means_m.append(mean_v)
                sds_m.append(sd_v)
                ns.append(n_v)

            curves.append(
                {
                    "variant": variant,
                    "legend_label": legend_label,
                    "short_label": short_label,
                    "batch_size": bs_filter,
                    "color": color,
                    "marker": marker,
                    "linestyle": linestyle,
                    "linewidth": lw,
                    "is_deterministic": bs_filter is None,
                    "means_m": means_m,
                    "sds_m": sds_m,
                    "ns": ns,
                }
            )

        curve_upper_max = max(
            float(m) + float(s)
            for c in curves
            for m, s in zip(c["means_m"], c["sds_m"])  # type: ignore[arg-type]
        )
        curve_lower_min = min(
            max(0.0, float(m) - float(s))
            for c in curves
            for m, s in zip(c["means_m"], c["sds_m"])  # type: ignore[arg-type]
        )
        inline_ref_limit = max(curve_upper_max * 1.45, curve_upper_max + 85.0)

        physical_refs: list[dict[str, object]] = []
        for ref_var, ref_lbl, ref_color, ref_ls in (
            ("Bartlett_MFP", "Bartlett MFP", COLOR_BROWN, ":"),
            ("LFDMFP", "LFDMFP (v2)", COLOR_DARK_GRAY, "-."),
        ):
            if scope == "Q5" and ref_var == "LFDMFP":
                physical_refs.append(
                    {
                        "variant": ref_var,
                        "label": ref_lbl,
                        "color": ref_color,
                        "linestyle": ref_ls,
                        "mae_m": None,
                        "in_range": False,
                        "note": "LFDMFP: n/a (single physical carrier)",
                    }
                )
                continue
            ref_mae = _resolve_physical_ref_mae(records, matrix_index, scope=scope, variant=ref_var)
            if ref_mae is None:
                physical_refs.append(
                    {
                        "variant": ref_var,
                        "label": ref_lbl,
                        "color": ref_color,
                        "linestyle": ref_ls,
                        "mae_m": None,
                        "in_range": False,
                        "note": f"{ref_lbl}: n/a",
                    }
                )
            else:
                in_range = ref_mae <= inline_ref_limit
                physical_refs.append(
                    {
                        "variant": ref_var,
                        "label": ref_lbl,
                        "color": ref_color,
                        "linestyle": ref_ls,
                        "mae_m": ref_mae,
                        "in_range": in_range,
                        "note": f"{ref_lbl} = {format_unsigned_no_neg_zero(ref_mae, 1)} m",
                    }
                )

        in_range_ref_vals = [float(r["mae_m"]) for r in physical_refs if r["in_range"] and r["mae_m"] is not None]
        y_top_raw = max([curve_upper_max] + in_range_ref_vals)
        y_bot_raw = min([curve_lower_min] + in_range_ref_vals)
        y_span = max(y_top_raw - y_bot_raw, 40.0)
        y_min = max(0.0, y_bot_raw - 0.14 * y_span)
        y_max = y_top_raw + 0.24 * y_span

        panels[scope] = {
            "scope": scope,
            "title": QUADRANT_PANEL_TITLES[scope],
            "densities": list(DENSITIES),
            "curves": curves,
            "physical_refs": physical_refs,
            "excluded_na_variants": [v for v in SCM_ONLY_VARIANTS if v in excluded_na],
            "y_lim": (y_min, y_max),
        }

    return {
        "panel_order": list(panel_order),
        "panels": panels,
    }


def prepare_figure2_data(inputs: dict[str, object]) -> dict[str, object]:
    """Prepare 2x2 range-zone MAE, signed bias, and orthogonal RMSE decomposition (``SCM_Q1_Q4``, ``bs=16``)."""
    records = _collect_combined_slot_rows(inputs)
    zones = ("near", "mid", "far")
    zone_labels = ("Near\n(<1.15 km)", "Mid\n([1.15, 1.65) km)", "Far\n(>=1.65 km)")

    models_data: list[dict[str, object]] = []
    for variant, legend_label, short_label, color, marker in NEURAL_ZONE_SPECS:
        by_density: dict[str, dict[str, object]] = {}
        for density, stride in (("100%", 1), ("12.5%", 8)):
            zone_mae_mean: list[float] = []
            zone_mae_sd: list[float] = []
            zone_bias_mean: list[float] = []
            zone_bias_sd: list[float] = []
            zone_bias_labels: list[str] = []

            for z in zones:
                m_stat = _aggregate_metric_over_scope(
                    records,
                    scope="SCM_Q1_Q4",
                    variant=variant,
                    batch_size=16,
                    stride=stride,
                    metric_key=f"{z}_mae_m",
                )
                b_stat = _aggregate_metric_over_scope(
                    records,
                    scope="SCM_Q1_Q4",
                    variant=variant,
                    batch_size=16,
                    stride=stride,
                    metric_key=f"{z}_bias_m",
                )
                if m_stat is None or b_stat is None:
                    raise ValueError(
                        f"Missing Figure 2 zone metric ({z}) for variant={variant!r}, bs=16, density={density!r}"
                    )
                zone_mae_mean.append(m_stat[0])
                zone_mae_sd.append(m_stat[1])
                zone_bias_mean.append(b_stat[0])
                zone_bias_sd.append(b_stat[1])
                zone_bias_labels.append(format_signed_no_neg_zero(b_stat[0], decimals=1))

            ortho: dict[str, tuple[float, float]] = {}
            for mkey in ("rmse_m", "debiased_rmse_m", "abs_bias_m", "bias_energy_share"):
                stat = _aggregate_metric_over_scope(
                    records,
                    scope="SCM_Q1_Q4",
                    variant=variant,
                    batch_size=16,
                    stride=stride,
                    metric_key=mkey,
                )
                if stat is None:
                    raise ValueError(
                        f"Missing Figure 2 orthogonal metric {mkey!r} for variant={variant!r}, bs=16, density={density!r}"
                    )
                ortho[mkey] = (stat[0], stat[1])

            share_pct = ortho["bias_energy_share"][0] * 100.0
            by_density[density] = {
                "zone_mae_mean_m": zone_mae_mean,
                "zone_mae_sd_m": zone_mae_sd,
                "zone_bias_mean_m": zone_bias_mean,
                "zone_bias_sd_m": zone_bias_sd,
                "zone_bias_labels": zone_bias_labels,
                "rmse_mean_m": ortho["rmse_m"][0],
                "rmse_sd_m": ortho["rmse_m"][1],
                "debiased_rmse_mean_m": ortho["debiased_rmse_m"][0],
                "debiased_rmse_sd_m": ortho["debiased_rmse_m"][1],
                "abs_bias_mean_m": ortho["abs_bias_m"][0],
                "abs_bias_sd_m": ortho["abs_bias_m"][1],
                "bias_energy_share": ortho["bias_energy_share"][0],
                "bias_energy_share_sd": ortho["bias_energy_share"][1],
                "bias_energy_share_pct_label": f"{format_unsigned_no_neg_zero(share_pct, 1)}%",
            }

        models_data.append(
            {
                "variant": variant,
                "legend_label": legend_label,
                "short_label": short_label,
                "color": color,
                "marker": marker,
                "densities": by_density,
            }
        )

    return {
        "scope": "SCM_Q1_Q4",
        "batch_size": 16,
        "zones": list(zones),
        "zone_labels": list(zone_labels),
        "models": models_data,
    }


def prepare_figure3_data(inputs: dict[str, object]) -> dict[str, object]:
    """Prepare 1x2 ``bs=16`` vs ``bs=64`` sanity comparison and cross-density degradation metrics."""
    sanity_rows = inputs["bs16_vs_bs64_sanity"]
    main_matrix = inputs["main_matrix"]
    assert isinstance(sanity_rows, list)
    assert isinstance(main_matrix, list)

    sanity_index: dict[tuple[str, str], dict[str, str]] = {}
    for row in sanity_rows:
        sc = str(row.get("scope", "")).strip()
        var = _canonical_variant(str(row.get("variant", "")))
        if sc and var:
            sanity_index[(sc, var)] = row

    sanity_by_scope: list[dict[str, object]] = []
    macro_summary_lines: list[str] = []
    for scope_key, scope_label in SANITY_SCOPE_SPECS:
        entries: list[dict[str, object]] = []
        for variant, label, color in SANITY_VARIANT_SPECS:
            if scope_key == "Q5" and variant in SCM_ONLY_VARIANTS:
                entries.append(
                    {
                        "variant": variant,
                        "label": label,
                        "color": color,
                        "present": False,
                        "mae_bs16_mean_m": None,
                        "mae_bs16_sd_m": None,
                        "mae_bs64_mean_m": None,
                        "mae_bs64_sd_m": None,
                        "delta_m": None,
                        "delta_label": "n/a",
                    }
                )
                continue
            row = sanity_index.get((scope_key, variant))
            if row is None:
                raise ValueError(f"Missing bs16_vs_bs64_sanity row for scope={scope_key!r}, variant={variant!r}")
            m16 = _parse_optional_float(row.get("bs16_mae_100pct_m") or row.get("mae_bs16_mean_m"))
            s16 = _parse_optional_float(row.get("bs16_mae_100pct_sd_m") or row.get("mae_bs16_sd_m")) or 0.0
            m64 = _parse_optional_float(row.get("bs64_mae_100pct_m") or row.get("mae_bs64_mean_m"))
            s64 = _parse_optional_float(row.get("bs64_mae_100pct_sd_m") or row.get("mae_bs64_sd_m")) or 0.0
            delta = _parse_optional_float(row.get("delta_bs16_minus_bs64_m"))
            if m16 is None or m64 is None:
                raise ValueError(f"Invalid MAE values in bs16_vs_bs64_sanity for ({scope_key}, {variant})")
            if delta is None:
                delta = m16 - m64
            delta_lbl = format_signed_no_neg_zero(delta, decimals=1)
            entries.append(
                {
                    "variant": variant,
                    "label": label,
                    "color": color,
                    "present": True,
                    "n_bs16": _parse_optional_int(row.get("bs16_n") or row.get("n_bs16")) or 3,
                    "n_bs64": _parse_optional_int(row.get("bs64_n") or row.get("n_bs64")) or 3,
                    "mae_bs16_mean_m": m16,
                    "mae_bs16_sd_m": s16,
                    "mae_bs64_mean_m": m64,
                    "mae_bs64_sd_m": s64,
                    "delta_m": delta,
                    "delta_label": delta_lbl,
                }
            )
            if scope_key == "SCM_Q1_Q4":
                macro_summary_lines.append(
                    f"{variant}: {format_unsigned_no_neg_zero(m16, 1)} vs "
                    f"{format_unsigned_no_neg_zero(m64, 1)} m ({delta_lbl} m)"
                )
            elif scope_key == "Q5" and variant == "NiuFNN":
                macro_summary_lines.append(
                    f"Q5 NiuFNN: {format_unsigned_no_neg_zero(m16, 1)} vs "
                    f"{format_unsigned_no_neg_zero(m64, 1)} m ({delta_lbl} m)"
                )
        sanity_by_scope.append(
            {
                "scope": scope_key,
                "scope_label": scope_label,
                "entries": entries,
            }
        )

    matrix_index = _index_main_matrix(main_matrix)
    degradation_methods: list[dict[str, object]] = []
    for variant, legend_label, short_label, bs_filter, color, _marker, _ls, _lw in FIGURE1_CURVE_SPECS:
        row = matrix_index.get(("SCM_Q1_Q4", variant, bs_filter))
        if row is None:
            raise ValueError(
                f"Missing main_matrix_completed row for scope='SCM_Q1_Q4', variant={variant!r}, batch_size={bs_filter!r}"
            )
        m100 = _parse_optional_float(row.get("mae_100pct_m"))
        m125 = _parse_optional_float(row.get("mae_12p5pct_m"))
        drop_m = _parse_optional_float(row.get("drop_12p5_vs_100_m"))
        slope_m = _parse_optional_float(row.get("slope_per_halving_m"))
        if m100 is None or m125 is None or drop_m is None or slope_m is None:
            raise ValueError(
                f"Incomplete degradation metrics in main_matrix_completed for ('SCM_Q1_Q4', {variant!r}, {bs_filter!r})"
            )
        degradation_methods.append(
            {
                "variant": variant,
                "legend_label": legend_label,
                "short_label": short_label,
                "batch_size": bs_filter,
                "color": color,
                "mae_100pct_m": m100,
                "mae_12p5pct_m": m125,
                "drop_12p5_vs_100_m": drop_m,
                "slope_per_halving_m": slope_m,
                "drop_label": format_signed_no_neg_zero(drop_m, decimals=1),
                "slope_label": format_signed_no_neg_zero(slope_m, decimals=1),
            }
        )

    return {
        "panel_a": {
            "scopes": sanity_by_scope,
            "macro_summary_lines": macro_summary_lines,
            "disclaimer": "Sanity reference only (100% density vs review_20261109 bs=64; not a cross-batch claim)",
        },
        "panel_b": {
            "scope": "SCM_Q1_Q4",
            "methods": degradation_methods,
        },
    }


def _select_representative_queries(query_target_km: list[float], max_queries: int = 3) -> list[tuple[int, str]]:
    """Select up to 3 representative queries spanning Near (<1.15 km), Mid [1.15, 1.65), and Far (>=1.65)."""
    n = len(query_target_km)
    if n == 0:
        raise ValueError("Cannot select representative queries from empty target list")

    near_idx = [i for i, r in enumerate(query_target_km) if r < NEAR_ZONE_UPPER_KM]
    mid_idx = [i for i, r in enumerate(query_target_km) if NEAR_ZONE_UPPER_KM <= r < FAR_ZONE_LOWER_KM]
    far_idx = [i for i, r in enumerate(query_target_km) if r >= FAR_ZONE_LOWER_KM]

    if max_queries == 3 and near_idx and mid_idx and far_idx:
        near_med = statistics.median([query_target_km[i] for i in near_idx])
        mid_target = 0.5 * (NEAR_ZONE_UPPER_KM + FAR_ZONE_LOWER_KM)
        far_med = statistics.median([query_target_km[i] for i in far_idx])
        pick_near = min(near_idx, key=lambda i: (abs(query_target_km[i] - near_med), i))
        pick_mid = min(mid_idx, key=lambda i: (abs(query_target_km[i] - mid_target), i))
        pick_far = min(far_idx, key=lambda i: (abs(query_target_km[i] - far_med), i))
        return [(pick_near, "Near"), (pick_mid, "Mid"), (pick_far, "Far")]

    sorted_idx = sorted(range(n), key=lambda i: (query_target_km[i], i))
    if n <= max_queries:
        chosen = sorted_idx
    else:
        chosen = [sorted_idx[0], sorted_idx[n // 2], sorted_idx[-1]]

    def _zone_tag(r_km: float) -> str:
        if r_km < NEAR_ZONE_UPPER_KM:
            return "Near"
        if r_km < FAR_ZONE_LOWER_KM:
            return "Mid"
        return "Far"

    return [(i, _zone_tag(query_target_km[i])) for i in chosen]


def _resolve_checkpoint_label(npz_path: Path, default: str = "6cee73f3") -> str:
    """Derive short checkpoint/run label from sibling JSON metadata or `.npz` filename."""
    meta_path = npz_path.with_suffix(".json")
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = None
        if isinstance(meta, dict):
            ckpt_str = str(meta.get("checkpoint_path") or "")
            match = re.search(r"-([0-9a-f]{8})(?:/|$)", ckpt_str)
            if match:
                return match.group(1)
    stem = npz_path.stem
    if stem.endswith("_factor_logits"):
        prefix = stem[: -len("_factor_logits")].strip("_-")
        if prefix:
            return prefix
    return stem or default


def prepare_figure4_data(inputs: dict[str, object]) -> dict[str, object] | None:
    """Prepare Task 9.4 Fig. 4(d) per-support-slot product-kernel factor profiles (or ``None`` if absent)."""
    fl = inputs.get("factor_logits")
    if fl is None:
        return None
    assert isinstance(fl, dict)

    support_range_km = list(fl["support_range_km"])  # type: ignore[arg-type]
    order = sorted(range(len(support_range_km)), key=lambda j: (support_range_km[j], j))
    sorted_support_km = [float(support_range_km[j]) for j in order]

    query_indices = list(fl["query_indices"])  # type: ignore[arg-type]
    query_target_km = [float(v) for v in fl["query_target_km"]]  # type: ignore[arg-type]
    query_pred_km = [float(v) for v in fl["query_pred_km"]]  # type: ignore[arg-type]
    query_w_ld = [float(v) for v in fl["query_w_ld"]]  # type: ignore[arg-type]
    query_psi = [float(v) for v in fl["query_psi"]]  # type: ignore[arg-type]
    query_gamma_rad = [float(v) for v in fl["query_gamma_rad"]]  # type: ignore[arg-type]

    dir_logits = fl["dir_logits"]
    rad_penalty = fl["rad_penalty"]
    str_logits_contrib = fl["str_logits_contrib"]
    total_logits = fl["total_logits"]
    weights = fl["weights"]
    assert isinstance(dir_logits, list)
    assert isinstance(rad_penalty, list)
    assert isinstance(str_logits_contrib, list)
    assert isinstance(total_logits, list)
    assert isinstance(weights, list)

    picks = _select_representative_queries(query_target_km, max_queries=3)
    selected_rows: list[dict[str, object]] = []

    for q_pos, zone_name in picks:
        d_sorted = [float(dir_logits[q_pos][j]) for j in order]
        neg_r_sorted = [-float(rad_penalty[q_pos][j]) for j in order]
        s_sorted = [float(str_logits_contrib[q_pos][j]) for j in order]
        t_sorted = [float(total_logits[q_pos][j]) for j in order]
        w_sorted = [float(weights[q_pos][j]) for j in order]

        top1_w = max(w_sorted)
        top1_idx = w_sorted.index(top1_w)
        top1_range_km = sorted_support_km[top1_idx]
        sum_w_sq = math.fsum(w * w for w in w_sorted)
        eff_support = (1.0 / sum_w_sq) if sum_w_sq > 0.0 else float("nan")

        target_km = query_target_km[q_pos]
        pred_km = query_pred_km[q_pos]
        signed_err_m = (pred_km - target_km) * 1000.0

        selected_rows.append(
            {
                "zone_label": zone_name,
                "query_index": int(query_indices[q_pos]),
                "target_km": target_km,
                "pred_km": pred_km,
                "signed_err_m": signed_err_m,
                "signed_err_label": format_signed_no_neg_zero(signed_err_m, decimals=1, suffix=" m"),
                "w_ld": query_w_ld[q_pos],
                "psi": query_psi[q_pos],
                "gamma_rad": query_gamma_rad[q_pos],
                "dir_logits": d_sorted,
                "neg_rad_penalty": neg_r_sorted,
                "str_logits_contrib": s_sorted,
                "total_logits": t_sorted,
                "weights": w_sorted,
                "top1_weight": top1_w,
                "top1_support_range_km": top1_range_km,
                "eff_support": eff_support,
            }
        )

    npz_path = Path(str(fl["npz_path"]))
    return {
        "npz_path": str(npz_path),
        "checkpoint_label": _resolve_checkpoint_label(npz_path),
        "n_support": len(sorted_support_km),
        "support_range_km": sorted_support_km,
        "factor_reconstruction_max_abs_diff": float(fl["factor_reconstruction_max_abs_diff"]),
        "softmax_weights_max_abs_diff": float(fl["softmax_weights_max_abs_diff"]),
        "queries": selected_rows,
    }


def _style_axes(ax: object, *, grid_axis: str = "both") -> None:
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _render_figure1(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt

    fig, axes_grid = plt.subplots(
        2,
        3,
        figsize=(17.8, 10.6),
        gridspec_kw={"hspace": 0.34, "wspace": 0.22},
    )
    fig.subplots_adjust(top=0.83, bottom=0.08, left=0.055, right=0.985)

    panel_order = list(fig_data["panel_order"])  # type: ignore[arg-type]
    panels = fig_data["panels"]
    assert isinstance(panels, dict)

    flat_axes = [axes_grid[0][0], axes_grid[0][1], axes_grid[0][2], axes_grid[1][0], axes_grid[1][1], axes_grid[1][2]]
    x_pos = [0, 1, 2, 3]

    for ax, scope in zip(flat_axes, panel_order):
        pdata = panels[scope]
        curves = pdata["curves"]
        physical_refs = pdata["physical_refs"]
        y_min, y_max = pdata["y_lim"]

        for curve in curves:
            means = list(curve["means_m"])
            sds = list(curve["sds_m"])
            color = str(curve["color"])
            marker = str(curve["marker"])
            ls = str(curve["linestyle"])
            lw = float(curve["linewidth"])
            zorder = 6 if curve["variant"] == "complex_BridgeProtoNet" else 4

            if not curve["is_deterministic"] and any(s > 0.0 for s in sds):
                lower = [max(0.0, m - s) for m, s in zip(means, sds)]
                upper = [m + s for m, s in zip(means, sds)]
                ax.fill_between(x_pos, lower, upper, color=color, alpha=0.12, zorder=zorder - 2)
                ax.errorbar(
                    x_pos,
                    means,
                    yerr=sds,
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    markersize=6.2 if curve["variant"] == "complex_BridgeProtoNet" else 5.4,
                    linewidth=lw,
                    capsize=2.6,
                    elinewidth=1.1,
                    zorder=zorder,
                )
            else:
                ax.plot(
                    x_pos,
                    means,
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    markersize=5.8,
                    linewidth=lw,
                    zorder=zorder,
                )

        # Horizontal physical reference lines (in-range drawn directly; off-scale cleanly annotated)
        off_scale_notes: list[str] = []
        for r_idx, ref in enumerate(physical_refs):
            ref_mae = ref["mae_m"]
            if ref_mae is None:
                if scope == "Q5":
                    off_scale_notes.append(str(ref["note"]))
                continue
            if ref["in_range"]:
                ax.axhline(
                    float(ref_mae),
                    color=str(ref["color"]),
                    linestyle=str(ref["linestyle"]),
                    linewidth=1.5,
                    alpha=0.88,
                    zorder=2,
                )
                x_txt = 3.04 if r_idx == 0 else 0.04
                ha_txt = "right" if r_idx == 0 else "left"
                place_below = ref["variant"] == "Bartlett_MFP" and scope in {"Q1", "Q5"}
                y_txt = (
                    float(ref_mae) - 0.018 * (y_max - y_min)
                    if place_below
                    else float(ref_mae) + 0.015 * (y_max - y_min)
                )
                va_txt = "top" if place_below else "bottom"
                ax.text(
                    x_txt,
                    y_txt,
                    str(ref["note"]),
                    fontsize=7.6,
                    fontweight="bold",
                    color=str(ref["color"]),
                    ha=ha_txt,
                    va=va_txt,
                )
            else:
                off_scale_notes.append(f"Off-scale: {ref['note']}")

        if scope == "Q5" and pdata["excluded_na_variants"]:
            na_list = ", ".join(pdata["excluded_na_variants"])
            off_scale_notes.insert(0, f"SCM-only (n/a on RBD): {na_list}")

        if off_scale_notes:
            ax.text(
                0.03,
                0.96,
                "\n".join(off_scale_notes),
                transform=ax.transAxes,
                fontsize=7.4,
                va="top",
                ha="left",
                color="#2E2E2E",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F7F7", "edgecolor": "#BDBDBD", "alpha": 0.92},
                zorder=8,
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(list(DENSITIES), fontsize=9.0)
        ax.set_xlim(-0.22, 3.22)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("Training Support Density", fontsize=9.2)
        ax.set_ylabel("Test Range MAE (m)", fontsize=9.2)
        ax.set_title(str(pdata["title"]), fontsize=10.4, fontweight="bold", pad=7)
        _style_axes(ax)

    # Unified figure-level legend
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=lw,
            markersize=6.2,
            label=legend_label,
        )
        for _var, legend_label, _short, _bs, color, marker, ls, lw in FIGURE1_CURVE_SPECS
    ]
    legend_handles.extend(
        [
            Line2D([0], [0], color=COLOR_BROWN, linestyle=":", linewidth=1.7, label="Bartlett MFP (density-invariant)"),
            Line2D([0], [0], color=COLOR_DARK_GRAY, linestyle="-.", linewidth=1.7, label="LFDMFP v2 (density-invariant, SCM)"),
        ]
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=4,
        fontsize=8.6,
        frameon=True,
    )
    fig.suptitle(
        "Topic 09: Cross-Density Range Localization MAE vs Field-Representative Baselines (bs=16, mean +/- SD over 3 seeds)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure2(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt

    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(
        2,
        2,
        figsize=(16.4, 11.4),
        gridspec_kw={"hspace": 0.34, "wspace": 0.24},
    )
    fig.subplots_adjust(top=0.84, bottom=0.07, left=0.06, right=0.97)

    models = list(fig_data["models"])  # type: ignore[arg-type]
    zone_labels = list(fig_data["zone_labels"])  # type: ignore[arg-type]
    n_models = len(models)
    x_zones = [0, 1, 2]
    bar_w = 0.155
    offsets = [(i - 0.5 * (n_models - 1)) * bar_w for i in range(n_models)]

    # Panels (a) and (b): Near / Mid / Far MAE at 100% and 12.5%
    for ax, density, panel_title in (
        (ax_a, "100%", "(a) Range-Zone MAE at 100% Support Density (SCM Q1-Q4, bs=16)"),
        (ax_b, "12.5%", "(b) Range-Zone MAE at 12.5% Support Density (SCM Q1-Q4, bs=16)"),
    ):
        max_bar = 0.0
        for m_idx, model in enumerate(models):
            dblock = model["densities"][density]
            means = list(dblock["zone_mae_mean_m"])
            sds = list(dblock["zone_mae_sd_m"])
            xs = [xz + offsets[m_idx] for xz in x_zones]
            ax.bar(
                xs,
                means,
                width=bar_w * 0.92,
                yerr=sds,
                capsize=2.4,
                color=str(model["color"]),
                alpha=0.90,
                edgecolor="#222222",
                linewidth=0.5,
                label=str(model["legend_label"]),
            )
            for xv, mv, sv in zip(xs, means, sds):
                max_bar = max(max_bar, mv + sv)
                ax.text(
                    xv,
                    mv + sv + 2.5,
                    format_unsigned_no_neg_zero(mv, 0),
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold",
                    color=str(model["color"]),
                )

        ax.set_xticks(x_zones)
        ax.set_xticklabels(zone_labels, fontsize=9.2)
        ax.set_ylim(0.0, max_bar * 1.18 + 10.0)
        ax.set_ylabel("Range-Zone MAE (m)", fontsize=9.6)
        ax.set_title(panel_title, fontsize=10.5, fontweight="bold", pad=8)
        _style_axes(ax, grid_axis="y")

    # Panel (c): Near / Mid / Far signed bias at 100% (open) -> 12.5% (filled) dumbbell shifts
    ax_c.axhline(0.0, color="#222222", linestyle="--", linewidth=1.1, zorder=2)
    bias_vals: list[float] = []
    for m_idx, model in enumerate(models):
        b100 = list(model["densities"]["100%"]["zone_bias_mean_m"])
        b125 = list(model["densities"]["12.5%"]["zone_bias_mean_m"])
        s100 = list(model["densities"]["100%"]["zone_bias_sd_m"])
        s125 = list(model["densities"]["12.5%"]["zone_bias_sd_m"])
        lbl125 = list(model["densities"]["12.5%"]["zone_bias_labels"])
        color = str(model["color"])
        marker = str(model["marker"])

        for z_idx in x_zones:
            xv = z_idx + offsets[m_idx]
            y0 = float(b100[z_idx])
            y1 = float(b125[z_idx])
            bias_vals.extend([y0 - float(s100[z_idx]), y0 + float(s100[z_idx]), y1 - float(s125[z_idx]), y1 + float(s125[z_idx])])
            ax_c.plot([xv, xv], [y0, y1], color=color, linewidth=1.8, alpha=0.85, zorder=3)
            ax_c.scatter(
                [xv],
                [y0],
                facecolor="white",
                edgecolor=color,
                linewidths=1.8,
                marker=marker,
                s=54,
                zorder=5,
            )
            ax_c.scatter(
                [xv],
                [y1],
                facecolor=color,
                edgecolor="#222222",
                linewidths=0.7,
                marker=marker,
                s=58,
                zorder=6,
            )
            va_pos = "bottom" if y1 >= y0 else "top"
            y_pts = 8.0 if y1 >= y0 else -9.0
            ax_c.annotate(
                str(lbl125[z_idx]),
                xy=(xv, y1),
                xytext=(0.0, y_pts),
                textcoords="offset points",
                ha="center",
                va=va_pos,
                fontsize=6.8,
                fontweight="bold",
                color=color,
                zorder=7,
            )

    b_lo = min(bias_vals + [-20.0])
    b_hi = max(bias_vals + [20.0])
    b_pad = max(24.0, 0.22 * (b_hi - b_lo))
    ax_c.set_xticks(x_zones)
    ax_c.set_xticklabels(zone_labels, fontsize=9.2)
    ax_c.set_ylim(b_lo - b_pad, b_hi + b_pad)
    ax_c.set_ylabel("Signed Range Bias (Pred - True, m)", fontsize=9.6)
    ax_c.set_title("(c) Signed Range-Zone Bias Shift: 100% (open) -> 12.5% (filled)", fontsize=10.5, fontweight="bold", pad=8)
    ax_c.legend(
        handles=[
            Line2D([0], [0], color="#333333", marker="o", markerfacecolor="white", markeredgewidth=1.6, linestyle="None", markersize=6.5, label="100% density"),
            Line2D([0], [0], color="#333333", marker="o", markerfacecolor="#333333", linestyle="None", markersize=6.5, label="12.5% density (labeled)"),
        ],
        loc="upper right",
        fontsize=8.0,
        frameon=True,
    )
    _style_axes(ax_c)

    # Panel (d): Orthogonal RMSE decomposition (debiased_rmse_m vs abs_bias_m + iso-RMSE arcs + bias_energy_share)
    max_x = 0.0
    max_y = 0.0
    for model in models:
        d100 = model["densities"]["100%"]
        d125 = model["densities"]["12.5%"]
        max_x = max(max_x, float(d100["debiased_rmse_mean_m"]), float(d125["debiased_rmse_mean_m"]))
        max_y = max(max_y, float(d100["abs_bias_mean_m"]), float(d125["abs_bias_mean_m"]))

    x_hi = max(160.0, max_x * 1.24)
    y_hi = max(60.0, max_y * 1.38 + 12.0)

    # Draw subtle Pythagorean iso-RMSE contours using pure math (no numpy)
    max_rad = math.hypot(x_hi, y_hi)
    step_r = 50.0 if max_rad <= 450.0 else 100.0
    r_val = step_r
    while r_val < max_rad:
        arc_x: list[float] = []
        arc_y: list[float] = []
        for k in range(61):
            theta = (0.5 * math.pi) * (k / 60.0)
            cx = r_val * math.cos(theta)
            cy = r_val * math.sin(theta)
            if cx <= x_hi and cy <= y_hi:
                arc_x.append(cx)
                arc_y.append(cy)
        if len(arc_x) >= 2:
            ax_d.plot(arc_x, arc_y, color="#CCCCCC", linestyle=":", linewidth=0.95, zorder=1)
            safe_pts = [
                (cx, cy)
                for cx, cy in zip(arc_x, arc_y)
                if cx <= 0.88 * x_hi and cy <= 0.90 * y_hi
            ]
            if safe_pts:
                lx, ly = safe_pts[len(safe_pts) // 2]
                ax_d.text(
                    lx,
                    ly,
                    f"{int(round(r_val))}m",
                    fontsize=7.2,
                    color="#888888",
                    ha="left",
                    va="bottom",
                    clip_on=True,
                )
        r_val += step_r

    for model in models:
        d100 = model["densities"]["100%"]
        d125 = model["densities"]["12.5%"]
        x0 = float(d100["debiased_rmse_mean_m"])
        y0 = float(d100["abs_bias_mean_m"])
        x1 = float(d125["debiased_rmse_mean_m"])
        y1 = float(d125["abs_bias_mean_m"])
        color = str(model["color"])
        marker = str(model["marker"])

        ax_d.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.8, "shrinkA": 4, "shrinkB": 4},
            zorder=4,
        )
        ax_d.scatter([x0], [y0], facecolor="white", edgecolor=color, linewidths=1.9, marker=marker, s=66, zorder=5)
        ax_d.scatter([x1], [y1], facecolor=color, edgecolor="#222222", linewidths=0.8, marker=marker, s=72, zorder=6)
        share_txt = f"{d100['bias_energy_share_pct_label']} -> {d125['bias_energy_share_pct_label']}"
        label_text = f"{str(model['short_label']).splitlines()[0]}\n(bias share: {share_txt})"
        variant_name = str(model["variant"])
        if variant_name == "LD_Paper":
            # Place above-left in open space with a short leader line, cleanly clear of ACA_Paper's arrow.
            ax_d.annotate(
                label_text,
                xy=(x1, y1),
                xytext=(x1 + 0.032 * x_hi, y1 + 0.135 * y_hi),
                fontsize=7.3,
                fontweight="bold",
                color=color,
                ha="right",
                va="bottom",
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.9, "alpha": 0.70, "shrinkA": 2, "shrinkB": 5},
                zorder=7,
            )
        else:
            label_offsets = {
                "NiuFNN": (-0.018 * x_hi, 0.028 * y_hi, "right", "bottom"),
                "MTCL_Paper": (0.016 * x_hi, -0.012 * y_hi, "left", "top"),
                "complex_BridgeProtoNet": (0.016 * x_hi, -0.014 * y_hi, "left", "top"),
                "ACA_Paper": (-0.018 * x_hi, 0.018 * y_hi, "right", "bottom"),
            }
            dx_lbl, dy_lbl, ha_lbl, va_lbl = label_offsets.get(
                variant_name,
                (0.015 * x_hi, 0.015 * y_hi, "left", "bottom"),
            )
            ax_d.text(
                x1 + dx_lbl,
                y1 + dy_lbl,
                label_text,
                fontsize=7.3,
                fontweight="bold",
                color=color,
                ha=ha_lbl,
                va=va_lbl,
                zorder=7,
            )

    ax_d.set_xlim(0.0, x_hi)
    ax_d.set_ylim(0.0, y_hi)
    ax_d.set_xlabel("Debiased RMSE (m)", fontsize=9.6)
    ax_d.set_ylabel("|Bias| (m)", fontsize=9.6)
    ax_d.set_title("(d) Orthogonal RMSE Decomposition (100% open -> 12.5% filled)", fontsize=10.5, fontweight="bold", pad=8)
    _style_axes(ax_d)

    # Unified figure legend for the 5 models
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=str(m["color"]),
            marker=str(m["marker"]),
            linewidth=2.4,
            markersize=6.8,
            label=str(m["legend_label"]),
        )
        for m in models
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=3,
        fontsize=8.8,
        frameon=True,
    )
    fig.suptitle(
        "Topic 09: Range-Zone Error & Orthogonal RMSE Decomposition Across Field Baselines (SCM Q1-Q4, bs=16)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure3(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    import matplotlib.pyplot as plt

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(17.2, 7.0),
        gridspec_kw={"wspace": 0.24},
    )
    fig.subplots_adjust(top=0.82, bottom=0.16, left=0.055, right=0.98)

    # Panel (a): Grouped delta(bs=16 - bs=64) across SCM_Q1_Q4 and Q1-Q5
    pa = fig_data["panel_a"]
    scopes = list(pa["scopes"])
    n_vars = len(SANITY_VARIANT_SPECS)
    x_scopes = list(range(len(scopes)))
    bar_w = 0.18
    offsets = [(i - 0.5 * (n_vars - 1)) * bar_w for i in range(n_vars)]

    ax_a.axhline(0.0, color="#222222", linestyle="--", linewidth=1.1, zorder=2)
    delta_vals: list[float] = [0.0]

    for v_idx, (variant, label, color) in enumerate(SANITY_VARIANT_SPECS):
        xs_present: list[float] = []
        ys_present: list[float] = []
        lbls_present: list[str] = []
        for s_idx, sc in enumerate(scopes):
            entry = sc["entries"][v_idx]
            if not entry["present"]:
                continue
            xv = x_scopes[s_idx] + offsets[v_idx]
            yv = float(entry["delta_m"])
            xs_present.append(xv)
            ys_present.append(yv)
            lbls_present.append(str(entry["delta_label"]))
            delta_vals.append(yv)

        ax_a.bar(
            xs_present,
            ys_present,
            width=bar_w * 0.9,
            color=color,
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.5,
            label=label,
            zorder=3,
        )
        for xv, yv, lbl in zip(xs_present, ys_present, lbls_present):
            va_pos = "bottom" if yv >= 0.0 else "top"
            y_off = 1.0 if yv >= 0.0 else -1.0
            ax_a.text(
                xv,
                yv + y_off,
                lbl,
                ha="center",
                va=va_pos,
                fontsize=6.9,
                fontweight="bold",
                color=color,
            )

    d_lo = min(delta_vals)
    d_hi = max(delta_vals)
    d_span = max(d_hi - d_lo, 24.0)
    ax_a.set_ylim(d_lo - 0.24 * d_span, d_hi + 0.36 * d_span)
    ax_a.set_xticks(x_scopes)
    ax_a.set_xticklabels([str(sc["scope_label"]) for sc in scopes], fontsize=8.8)
    ax_a.set_ylabel("Delta MAE = MAE(bs=16) - MAE(bs=64) (m)", fontsize=9.5)
    ax_a.set_title("(a) 100% Sanity Reference: bs=16 vs review_20261109 bs=64", fontsize=10.5, fontweight="bold", pad=8)

    summary_box = "\n".join(
        [str(pa["disclaimer"]), "SCM Q1-Q4 (100% bs=16 vs bs=64):"] + list(pa["macro_summary_lines"])
    )
    ax_a.text(
        0.02,
        0.97,
        summary_box,
        transform=ax_a.transAxes,
        fontsize=7.3,
        va="top",
        ha="left",
        color="#222222",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FAFAFA", "edgecolor": "#C0C0C0", "alpha": 0.94},
        zorder=7,
    )
    ax_a.text(
        x_scopes[-1],
        d_hi + 0.05 * d_span,
        "LD/MTCL/ACA:\nn/a on RBD",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color="#555555",
    )
    ax_a.legend(loc="lower left", ncol=2, fontsize=7.8, frameon=True)
    _style_axes(ax_a, grid_axis="y")

    # Panel (b): Degradation slope (m / halving) and Delta(12.5% - 100%) (m)
    pb = fig_data["panel_b"]
    methods = list(pb["methods"])
    x_m = list(range(len(methods)))
    w_b = 0.34

    drops = [float(m["drop_12p5_vs_100_m"]) for m in methods]
    slopes = [float(m["slope_per_halving_m"]) for m in methods]
    colors = [str(m["color"]) for m in methods]

    ax_b.axhline(0.0, color="#222222", linestyle="--", linewidth=1.1, zorder=2)
    ax_b.bar(
        [x - 0.5 * w_b for x in x_m],
        drops,
        width=w_b * 0.92,
        color=colors,
        alpha=0.90,
        edgecolor="#222222",
        linewidth=0.6,
        label="Delta MAE (12.5% - 100%, m)",
        zorder=3,
    )
    ax_b.bar(
        [x + 0.5 * w_b for x in x_m],
        slopes,
        width=w_b * 0.92,
        color=colors,
        alpha=0.42,
        edgecolor="#222222",
        linewidth=0.6,
        hatch="//",
        label="OLS Degradation Slope (m / halving)",
        zorder=3,
    )

    all_b = drops + slopes + [0.0]
    b_lo = min(all_b)
    b_hi = max(all_b)
    b_span = max(b_hi - b_lo, 20.0)
    ax_b.set_ylim(b_lo - 0.20 * b_span, b_hi + 0.25 * b_span)

    for idx, m in enumerate(methods):
        dv = float(m["drop_12p5_vs_100_m"])
        sv = float(m["slope_per_halving_m"])
        ax_b.text(
            idx - 0.5 * w_b,
            dv + (0.025 * b_span if dv >= 0.0 else -0.025 * b_span),
            str(m["drop_label"]),
            ha="center",
            va="bottom" if dv >= 0.0 else "top",
            fontsize=7.6,
            fontweight="bold",
            color=str(m["color"]),
        )
        ax_b.text(
            idx + 0.5 * w_b,
            sv + (0.025 * b_span if sv >= 0.0 else -0.025 * b_span),
            str(m["slope_label"]),
            ha="center",
            va="bottom" if sv >= 0.0 else "top",
            fontsize=7.6,
            fontweight="bold",
            color="#333333",
        )

    ax_b.set_xticks(x_m)
    ax_b.set_xticklabels([str(m["short_label"]) for m in methods], fontsize=8.4)
    ax_b.set_ylabel("Sparsification Degradation (m or m / halving)", fontsize=9.5)
    ax_b.set_title("(b) Cross-Density Sparsification Degradation (SCM Q1-Q4, bs=16)", fontsize=10.5, fontweight="bold", pad=8)
    ax_b.legend(loc="upper left", fontsize=8.2, frameon=True)
    _style_axes(ax_b, grid_axis="y")

    fig.suptitle(
        "Topic 09: Batch-Size Sanity Reference (Not a Cross-Batch Claim) & Support-Sparsification Degradation",
        fontsize=12.8,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure4(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt

    queries = list(fig_data["queries"])  # type: ignore[arg-type]
    support_km = list(fig_data["support_range_km"])  # type: ignore[arg-type]
    n_rows = len(queries)

    fig, axes_grid = plt.subplots(
        n_rows,
        2,
        figsize=(16.2, max(4.2, 3.5 * n_rows + 1.2)),
        squeeze=False,
        gridspec_kw={"hspace": 0.42, "wspace": 0.24},
    )
    fig.subplots_adjust(top=0.84, bottom=0.07, left=0.055, right=0.935)

    for row_idx, q in enumerate(queries):
        ax_l = axes_grid[row_idx][0]
        ax_r = axes_grid[row_idx][1]

        dir_l = list(q["dir_logits"])
        neg_rad = list(q["neg_rad_penalty"])
        str_l = list(q["str_logits_contrib"])
        tot_l = list(q["total_logits"])
        wts = list(q["weights"])
        t_km = float(q["target_km"])
        p_km = float(q["pred_km"])

        # Left column: individual additive log-kernel factors + total product logit
        ax_l.axhline(0.0, color="#999999", linestyle=":", linewidth=0.9, zorder=1)
        ax_l.plot(support_km, dir_l, color=COLOR_BLUE, linewidth=1.35, alpha=0.88, label="Directional logit")
        ax_l.plot(support_km, neg_rad, color=COLOR_VERMILION, linewidth=1.35, alpha=0.88, label="-Radial penalty")
        ax_l.plot(support_km, str_l, color=COLOR_TEAL, linewidth=1.35, alpha=0.88, label="+Striation product")
        ax_l.plot(support_km, tot_l, color="#111111", linewidth=2.0, alpha=0.95, label="Total product logit")

        ax_l.axvline(t_km, color="#1B7837", linestyle="--", linewidth=1.5, zorder=6)
        ax_l.axvline(p_km, color=COLOR_VERMILION, linestyle=":", linewidth=1.7, zorder=6)
        all_l_vals = dir_l + neg_rad + str_l + tot_l
        y_lo_l = min(all_l_vals)
        y_hi_l = max(all_l_vals)
        y_span_l = max(y_hi_l - y_lo_l, 4.0)
        ax_l.set_ylim(y_lo_l - 0.08 * y_span_l, y_hi_l + 0.14 * y_span_l)
        ax_l.set_ylabel("Logit Contribution", fontsize=9.0)
        ax_l.set_title(
            f"({chr(97 + 2 * row_idx)}) {q['zone_label']} Query #{q['query_index']}: "
            f"True={t_km:.3f} km, Pred={p_km:.3f} km ({q['signed_err_label']})",
            fontsize=9.8,
            fontweight="bold",
            pad=6,
        )
        # Place parameter box in the top corner opposite the query range so vertical lines & curves never cross it.
        sup_mid = 0.5 * (support_km[0] + support_km[-1])
        place_right = t_km <= sup_mid
        ax_l.text(
            0.98 if place_right else 0.02,
            0.95,
            f"gamma_rad={float(q['gamma_rad']):.3f}, psi={float(q['psi']):.3f}, w_LD={float(q['w_ld']):.3f}",
            transform=ax_l.transAxes,
            fontsize=7.6,
            va="top",
            ha="right" if place_right else "left",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#BDBDBD", "alpha": 0.96},
            zorder=9,
        )
        if row_idx == n_rows - 1:
            ax_l.set_xlabel("Support Prototype Range (km, sorted)", fontsize=9.2)
        _style_axes(ax_l)

        # Right column: final softmax attention weights + twinx total_logits
        ax_r.fill_between(support_km, [0.0] * len(support_km), wts, color=COLOR_BLUE, alpha=0.26, zorder=2)
        ax_r.plot(support_km, wts, color=COLOR_BLUE, linewidth=1.7, zorder=4, label="Attention weights")
        ax_r.axvline(t_km, color="#1B7837", linestyle="--", linewidth=1.5, zorder=6)
        ax_r.axvline(p_km, color=COLOR_VERMILION, linestyle=":", linewidth=1.7, zorder=6)
        ax_r.set_ylim(0.0, max(wts) * 1.25 + 1.0e-4)
        ax_r.set_ylabel("Attention Weight", fontsize=9.0, color=COLOR_BLUE)

        ax_r2 = ax_r.twinx()
        ax_r2.plot(support_km, tot_l, color=COLOR_SLATE, linestyle="--", linewidth=1.2, alpha=0.72, zorder=3)
        ax_r2.set_ylabel("Total Logit", fontsize=8.8, color=COLOR_SLATE)
        ax_r2.spines["top"].set_visible(False)

        ax_r.set_title(
            f"({chr(98 + 2 * row_idx)}) {q['zone_label']} Softmax Weights & Total Logit "
            f"(top1={float(q['top1_weight']):.3f} @ {float(q['top1_support_range_km']):.3f} km, "
            f"N_eff={float(q['eff_support']):.1f})",
            fontsize=9.8,
            fontweight="bold",
            pad=6,
        )
        if row_idx == n_rows - 1:
            ax_r.set_xlabel("Support Prototype Range (km, sorted)", fontsize=9.2)
        _style_axes(ax_r)

    legend_handles = [
        Line2D([0], [0], color=COLOR_BLUE, linewidth=1.8, label="Directional logit / Attention weights"),
        Line2D([0], [0], color=COLOR_VERMILION, linewidth=1.8, label="-Radial log-pressure penalty"),
        Line2D([0], [0], color=COLOR_TEAL, linewidth=1.8, label="+Striation product term"),
        Line2D([0], [0], color="#111111", linewidth=2.1, label="Total product logit (left)"),
        Line2D([0], [0], color=COLOR_SLATE, linestyle="--", linewidth=1.4, label="Total logit (right axis, b/d/f)"),
        Line2D([0], [0], color="#1B7837", linestyle="--", linewidth=1.6, label="True query range"),
        Line2D([0], [0], color=COLOR_VERMILION, linestyle=":", linewidth=1.8, label="Predicted query range"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=4,
        fontsize=8.2,
        frameon=True,
    )
    ckpt_label = str(fig_data.get("checkpoint_label") or "6cee73f3")
    fig.suptitle(
        "Topic 09 Task 9.4 (Fig. 4d): ComplexBridgeProtoNet Product-Kernel Factors Across Support Range "
        f"({ckpt_label}, max |d_logit|={float(fig_data['factor_reconstruction_max_abs_diff']):.2e}, "
        f"max |d_w|={float(fig_data['softmax_weights_max_abs_diff']):.2e})",
        fontsize=11.8,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_all_figures(
    summary_dir: Path,
    output_dir: Path,
    *,
    factor_logits_npz: Path | None = None,
    require_factor_logits: bool = False,
    dpi: int = 300,
) -> list[Path]:
    """Generate the three core 300-DPI Topic 09 figures plus optional Task 9.4 Fig. 4(d)."""
    if dpi < 72:
        raise ValueError(f"dpi must be >= 72, got {dpi}")

    inputs = load_summary_inputs(
        summary_dir,
        factor_logits_npz=factor_logits_npz,
        require_factor_logits=require_factor_logits,
    )
    fig1_data = prepare_figure1_data(inputs)
    fig2_data = prepare_figure2_data(inputs)
    fig3_data = prepare_figure3_data(inputs)
    fig4_data = prepare_figure4_data(inputs)

    import matplotlib

    matplotlib.use("Agg")

    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    targets: list[tuple[Path, object]] = [
        (out_dir / CORE_FIGURE_FILENAMES[0], lambda p: _render_figure1(fig1_data, p, dpi=dpi)),
        (out_dir / CORE_FIGURE_FILENAMES[1], lambda p: _render_figure2(fig2_data, p, dpi=dpi)),
        (out_dir / CORE_FIGURE_FILENAMES[2], lambda p: _render_figure3(fig3_data, p, dpi=dpi)),
    ]
    if fig4_data is not None:
        targets.append((out_dir / OPTIONAL_FIG4D_FILENAME, lambda p: _render_figure4(fig4_data, p, dpi=dpi)))
    else:
        print(
            f"Skipped {OPTIONAL_FIG4D_FILENAME}: optional factor logits archive not found at "
            f"{inputs['factor_logits_path']}"
        )

    written: list[Path] = []
    with matplotlib.rc_context({"font.sans-serif": ["DejaVu Sans"], "axes.unicode_minus": False}):
        for path, render_fn in targets:
            render_fn(path)  # type: ignore[operator]
            written.append(path)
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=DEFAULT_SUMMARY_DIR,
        help="Audited Topic 09 summary directory (default: output/data/topic09-field-baselines-summary)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for Topic 09 PNG figures (default: doc/report/figures)",
    )
    parser.add_argument(
        "--factor-logits-npz",
        type=Path,
        default=None,
        help=(
            "Optional Task 9.4 per-support-slot factor logits .npz "
            "(default: <summary-dir>/fig4d_kernel_factors/6cee73f3_factor_logits.npz)"
        ),
    )
    parser.add_argument(
        "--require-factor-logits",
        action="store_true",
        help="Fail with non-zero exit if the Task 9.4 factor logits .npz is missing instead of skipping Fig. 4d",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG DPI (default: 300)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        written = generate_all_figures(
            args.summary_dir,
            args.output_dir,
            factor_logits_npz=args.factor_logits_npz,
            require_factor_logits=args.require_factor_logits,
            dpi=args.dpi,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"Generated: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
