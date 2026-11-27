"""Generate 300-DPI Topic 10 complete-method sparse-alignment diagnostic figures.

Reads verified deliverables in ``output/data/topic10-complete-sparse-summary/``:
- ``summary.json`` (enforcing ``status == "PASS"``)
- ``aggregated_metrics.csv`` (per-Q, forward/reverse, and Q1-Q4 macro metrics)
- ``paired_differences.csv`` (same-seed ``CPK-Net - Comparator`` contrasts)
- ``degradation_slopes.csv`` (OLS degradation slopes per density halving)
- ``window_sensitivity_q1_q2.csv`` (Q1/Q2 ``val_gap_s=2.0`` vs ``1.0`` alignment audit)
- ``method_budgets.csv`` (parameter, simulation-pretrain, label-retention, and update budgets)
- ``complete_methods_matrix.csv`` (optional per-seed matrix)

Optionally reads read-only Topic 09 adapted field baselines from
``--topic09-summary-dir`` (default ``output/data/topic09-field-baselines-summary/``)
when present, plotting subtle dashed adapted reference curves (``ACA_Paper``,
``LD_Paper``, ``MTCL_Paper``, ``NiuFNN`` at ``bs=16``) in Figures 1 and 3 and
degrading cleanly when absent or omitted.

Outputs three publication-ready 300-DPI PNG figures to ``--output-dir``
(default ``doc/report/figures/``):
1. ``topic10-complete-methods-degradation.png``
2. ``topic10-complete-zone-and-bias.png``
3. ``topic10-protocol-sensitivity-and-budget.png``

All top-level definitions and data preparation helpers use only the Python standard
library (never loading ``matplotlib``, ``numpy``, ``scipy``, ``h5py``, or ``torch`` on
import, ``--help``, or data prep). Rendering lazy-imports ``matplotlib`` under the
``Agg`` backend without importing ``numpy``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY_DIR = PROJECT / "output" / "data" / "topic10-complete-sparse-summary"
DEFAULT_TOPIC09_SUMMARY_DIR = PROJECT / "output" / "data" / "topic09-field-baselines-summary"
DEFAULT_OUTPUT_DIR = PROJECT / "doc" / "report" / "figures"

FIGURE_FILENAMES: tuple[str, str, str] = (
    "topic10-complete-methods-degradation.png",
    "topic10-complete-zone-and-bias.png",
    "topic10-protocol-sensitivity-and-budget.png",
)

DENSITIES: tuple[str, ...] = ("100%", "50%", "25%", "12.5%")
STRIDES: tuple[int, ...] = (1, 2, 4, 8)
STRIDE_TO_DENSITY: dict[int, str] = {1: "100%", 2: "50%", 4: "25%", 8: "12.5%"}
DENSITY_TO_STRIDE: dict[str, int] = {"100%": 1, "50%": 2, "25%": 4, "12.5%": 8}
DENSITY_TO_TOPIC09_COL: dict[str, str] = {
    "100%": "mae_100pct_m",
    "50%": "mae_50pct_m",
    "25%": "mae_25pct_m",
    "12.5%": "mae_12p5pct_m",
}

PROTOCOLS: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4")
COMPLETE_MODELS: tuple[str, ...] = ("CPK-Net", "ACA_Author", "LD_Paper", "MTCL_Paper")
COMPLETE_COMPARATORS: tuple[str, ...] = ("ACA_Author", "LD_Paper", "MTCL_Paper")
TOPIC09_ADAPTED_VARIANTS: tuple[str, ...] = ("ACA_Paper", "LD_Paper", "MTCL_Paper", "NiuFNN")
TOPIC09_FAMILY_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("ACA", "ACA_Author", "ACA_Paper"),
    ("LD", "LD_Paper", "LD_Paper"),
    ("MTCL", "MTCL_Paper", "MTCL_Paper"),
)

# Colorblind-safe Okabe-Ito publication palette
COLOR_BLUE = "#0072B2"
COLOR_AMBER = "#E69F00"
COLOR_PURPLE = "#CC79A7"
COLOR_VERMILION = "#D55E00"
COLOR_TEAL = "#009E73"
COLOR_SKY = "#56B4E9"
COLOR_SLATE = "#4D5B6B"
COLOR_DARK_GRAY = "#5E5E5E"
COLOR_ALERT_RED = "#B2182B"

# (model, legend_label, short_label, color, marker, linewidth)
MODEL_SPECS: tuple[tuple[str, str, str, str, str, float], ...] = (
    ("CPK-Net", "CPK-Net (Ours, bs=16)", "CPK-Net", COLOR_BLUE, "o", 2.5),
    ("ACA_Author", "ACA_Author (Complete 21-elem)", "ACA_Author", COLOR_AMBER, "v", 2.0),
    ("LD_Paper", "LD_Paper (Complete KRAKEN-FT)", "LD_Paper", COLOR_PURPLE, "D", 2.0),
    ("MTCL_Paper", "MTCL_Paper (Complete Sim-FT)", "MTCL_Paper", COLOR_VERMILION, "s", 2.0),
)
MODEL_SPEC_MAP: dict[str, tuple[str, str, str, str, str, float]] = {s[0]: s for s in MODEL_SPECS}

# (topic09_variant, legend_label, short_label, color, marker, linestyle)
TOPIC09_REF_SPECS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("ACA_Paper", "ACA_Paper (T09 adapted, bs=16)", "ACA\n(T09 adapt)", COLOR_AMBER, "v", "--"),
    ("LD_Paper", "LD_Paper (T09 adapted, bs=16)", "LD\n(T09 adapt)", COLOR_PURPLE, "D", "--"),
    ("MTCL_Paper", "MTCL_Paper (T09 adapted, bs=16)", "MTCL\n(T09 adapt)", COLOR_VERMILION, "s", "--"),
    ("NiuFNN", "NiuFNN (T09 adapted, bs=16)", "NiuFNN\n(T09 adapt)", COLOR_TEAL, "^", ":"),
)
TOPIC09_REF_SPEC_MAP: dict[str, tuple[str, str, str, str, str, str]] = {s[0]: s for s in TOPIC09_REF_SPECS}

QUADRANT_PANEL_TITLES: dict[str, str] = {
    "Q1": "(c) Q1 (f22 s1, before\u2192after)",
    "Q2": "(d) Q2 (f22 s1, after\u2192before)",
    "Q3": "(e) Q3 (f64 s9, before\u2192after)",
    "Q4": "(f) Q4 (f64 s9, after\u2192before)",
}

REQUIRED_SUMMARY_FILES: tuple[str, ...] = (
    "summary.json",
    "aggregated_metrics.csv",
    "paired_differences.csv",
    "degradation_slopes.csv",
    "window_sensitivity_q1_q2.csv",
    "method_budgets.csv",
)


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


def format_param_count(count: int | float | None) -> str:
    """Format a parameter count compactly (e.g. ``0.17M``, ``40.5M``)."""
    if count is None or not math.isfinite(float(count)):
        return "n/a"
    val = float(count)
    if val >= 1.0e6:
        return f"{val / 1.0e6:.1f}M"
    if val >= 1.0e4:
        return f"{val / 1.0e6:.2f}M"
    return f"{int(round(val))}"


def format_pretrain_summary(domain: str, samples: int | None, epochs: int | None) -> str:
    """Format simulation pretraining budget compactly for annotations."""
    if samples is None or samples <= 0:
        return "0 sim"
    dom_low = domain.strip().lower()
    is_pairs = "pair" in dom_low or "dual" in dom_low or "mtcl" in dom_low
    if samples >= 1000:
        sample_str = f"{samples / 1000.0:.1f}k"
    else:
        sample_str = str(samples)
    unit = " sim pairs" if is_pairs else " sim"
    if epochs is not None and epochs > 0:
        return f"{sample_str}{unit} ({epochs}ep)"
    return f"{sample_str}{unit}"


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


def _parse_optional_bool(raw: object) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    text = str(raw).strip().lower()
    return text in {"1", "true", "yes", "y", "t"}


def _canonical_model(raw: object) -> str:
    text = str(raw or "").strip()
    if text in {"complex_BridgeProtoNet", "ComplexBridgeProtoNet", "CPK-Net", "CPK_Net"}:
        return "CPK-Net"
    return text


def _canonical_density(stride: int | None, density_label: object) -> str:
    text = str(density_label or "").strip()
    if text in DENSITY_TO_STRIDE:
        return text
    if stride is not None and stride in STRIDE_TO_DENSITY:
        return STRIDE_TO_DENSITY[stride]
    return text


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _load_topic09_adapted_references(topic09_summary_dir: Path | None) -> dict[str, object] | None:
    """Read optional Topic 09 adapted field baseline curves (``bs=16``) read-only.

    Degrades cleanly to ``None`` when ``topic09_summary_dir`` is omitted, missing,
    or lacks both ``main_matrix_completed.csv`` and ``slot_metrics.csv``.
    """
    if topic09_summary_dir is None:
        return None
    raw_text = str(topic09_summary_dir).strip()
    if not raw_text or raw_text.lower() == "none":
        return None
    t09_dir = topic09_summary_dir.resolve()
    if not t09_dir.is_dir():
        return None

    matrix_path = t09_dir / "main_matrix_completed.csv"
    slots_path = t09_dir / "slot_metrics.csv"
    if not matrix_path.is_file() and not slots_path.is_file():
        return None

    t09_summary_path = t09_dir / "summary.json"
    if t09_summary_path.is_file():
        t09_summary = json.loads(t09_summary_path.read_text(encoding="utf-8"))
        if not isinstance(t09_summary, dict) or t09_summary.get("status") != "PASS":
            status_val = t09_summary.get("status") if isinstance(t09_summary, dict) else type(t09_summary).__name__
            raise ValueError(
                f"Refusing to read non-PASS Topic 09 reference summary.json (status={status_val!r})"
            )

    # Index slot_metrics.csv (bs=16) for seed-aligned mean and SD
    slot_values: dict[tuple[str, str, str], dict[int, list[float]]] = {}
    if slots_path.is_file():
        for row in _read_csv_rows(slots_path):
            variant = str(row.get("variant", "")).strip()
            if variant not in TOPIC09_ADAPTED_VARIANTS:
                continue
            bs = _parse_optional_int(row.get("batch_size"))
            if bs != 16:
                continue
            quad = str(row.get("quadrant", "")).strip()
            if quad not in PROTOCOLS:
                continue
            stride = _parse_optional_int(row.get("stride"))
            density = _canonical_density(stride, row.get("nominal_ratio"))
            seed = _parse_optional_int(row.get("seed"))
            mae = _parse_optional_float(row.get("mae_m"))
            if density not in DENSITY_TO_STRIDE or seed is None or mae is None:
                continue
            slot_values.setdefault((quad, variant, density), {}).setdefault(seed, []).append(mae)

    def _slot_stats(scope: str, variant: str, density: str) -> tuple[float, float] | None:
        if scope in PROTOCOLS:
            seed_map = slot_values.get((scope, variant, density))
            if not seed_map:
                return None
            vals = [math.fsum(vs) / len(vs) for _, vs in sorted(seed_map.items())]
            return _mean_and_sd(vals)
        if scope == "Macro_Q1_Q4":
            by_seed: dict[int, list[float]] = {}
            for q in PROTOCOLS:
                seed_map = slot_values.get((q, variant, density))
                if not seed_map:
                    return None
                for s, vs in seed_map.items():
                    by_seed.setdefault(s, []).append(math.fsum(vs) / len(vs))
            complete = [math.fsum(qvals) / len(PROTOCOLS) for _, qvals in sorted(by_seed.items()) if len(qvals) == len(PROTOCOLS)]
            if complete:
                return _mean_and_sd(complete)
        return None

    # Index main_matrix_completed.csv (bs=16)
    matrix_index: dict[tuple[str, str], dict[str, str]] = {}
    if matrix_path.is_file():
        for row in _read_csv_rows(matrix_path):
            variant = str(row.get("variant", "")).strip()
            if variant not in TOPIC09_ADAPTED_VARIANTS:
                continue
            bs = _parse_optional_int(row.get("batch_size"))
            if bs != 16:
                continue
            raw_scope = str(row.get("scope", "")).strip()
            scope = "Macro_Q1_Q4" if raw_scope == "SCM_Q1_Q4" else raw_scope
            if scope in ("Macro_Q1_Q4",) + PROTOCOLS:
                matrix_index[(scope, variant)] = row

    curves: dict[tuple[str, str], dict[str, object]] = {}
    for scope in ("Macro_Q1_Q4",) + PROTOCOLS:
        for variant in TOPIC09_ADAPTED_VARIANTS:
            mat_row = matrix_index.get((scope, variant))
            by_density: dict[str, dict[str, float]] = {}
            for density in DENSITIES:
                mat_mean = (
                    _parse_optional_float(mat_row.get(DENSITY_TO_TOPIC09_COL[density]))
                    if mat_row is not None
                    else None
                )
                s_stats = _slot_stats(scope, variant, density)
                if mat_mean is not None:
                    mean_m = mat_mean
                    sd_m = s_stats[1] if s_stats is not None else 0.0
                elif s_stats is not None:
                    mean_m, sd_m = s_stats
                else:
                    continue
                by_density[density] = {"mae_mean_m": mean_m, "mae_sd_m": sd_m}

            if by_density:
                slope_m = _parse_optional_float(mat_row.get("slope_per_halving_m")) if mat_row else None
                drop_m = _parse_optional_float(mat_row.get("drop_12p5_vs_100_m")) if mat_row else None
                if drop_m is None and "100%" in by_density and "12.5%" in by_density:
                    drop_m = by_density["12.5%"]["mae_mean_m"] - by_density["100%"]["mae_mean_m"]
                curves[(scope, variant)] = {
                    "scope": scope,
                    "variant": variant,
                    "by_density": by_density,
                    "drop_12p5_vs_100_m": drop_m,
                    "slope_per_halving_m": slope_m,
                }

    if not curves:
        return None

    return {
        "available": True,
        "source_dir": str(t09_dir),
        "curves": curves,
    }


def load_summary_inputs(
    summary_dir: Path,
    *,
    topic09_summary_dir: Path | None = None,
) -> dict[str, object]:
    """Load and validate Topic 10 audited summary tables and optional Topic 09 references."""
    sdir = summary_dir.resolve()
    for fname in REQUIRED_SUMMARY_FILES:
        req = sdir / fname
        if not req.is_file():
            raise FileNotFoundError(f"Missing required Topic 10 input: {req}")

    summary = json.loads((sdir / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or summary.get("status") != "PASS":
        status_val = summary.get("status") if isinstance(summary, dict) else type(summary).__name__
        raise ValueError(f"Refusing to plot from non-PASS Topic 10 summary.json (status={status_val!r})")

    matrix_path = sdir / "complete_methods_matrix.csv"
    complete_matrix = _read_csv_rows(matrix_path) if matrix_path.is_file() else []
    topic09_refs = _load_topic09_adapted_references(topic09_summary_dir)

    return {
        "summary_dir": sdir,
        "summary": summary,
        "aggregated_metrics": _read_csv_rows(sdir / "aggregated_metrics.csv"),
        "paired_differences": _read_csv_rows(sdir / "paired_differences.csv"),
        "degradation_slopes": _read_csv_rows(sdir / "degradation_slopes.csv"),
        "window_sensitivity_q1_q2": _read_csv_rows(sdir / "window_sensitivity_q1_q2.csv"),
        "method_budgets": _read_csv_rows(sdir / "method_budgets.csv"),
        "complete_methods_matrix": complete_matrix,
        "topic09_refs": topic09_refs,
    }


def _index_aggregated_metrics(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], dict[str, str]]:
    indexed: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in rows:
        scope = str(row.get("scope", "")).strip()
        model = _canonical_model(row.get("model"))
        stride = _parse_optional_int(row.get("stride"))
        density = _canonical_density(stride, row.get("density_label"))
        if scope and model and density:
            indexed[(scope, model, density)] = row
    return indexed


def _index_paired_differences(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], dict[str, str]]:
    indexed: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in rows:
        scope = str(row.get("scope", "")).strip()
        comp = _canonical_model(row.get("comparator"))
        stride = _parse_optional_int(row.get("stride"))
        density = _canonical_density(stride, row.get("density_label"))
        if scope and comp and density:
            indexed[(scope, comp, density)] = row
    return indexed


def _index_degradation_slopes(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    indexed: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        scope = str(row.get("scope", "")).strip()
        model = _canonical_model(row.get("model"))
        if scope and model:
            indexed[(scope, model)] = row
    return indexed


def _detect_active_densities(agg_index: dict[tuple[str, str, str], dict[str, str]]) -> list[str]:
    present = [
        d
        for d in DENSITIES
        if all(("Macro_Q1_Q4", m, d) in agg_index for m in COMPLETE_MODELS)
    ]
    if "100%" not in present or "12.5%" not in present:
        raise ValueError(
            "aggregated_metrics.csv must contain at least 100% and 12.5% rows for all four models "
            f"in Macro_Q1_Q4; found complete densities={present!r}"
        )
    return present


def prepare_figure1_data(inputs: dict[str, object]) -> dict[str, object]:
    """Prepare 2x3 degradation curves, paired differences, and per-Q panels."""
    agg_rows = inputs["aggregated_metrics"]
    paired_rows = inputs["paired_differences"]
    slope_rows = inputs["degradation_slopes"]
    topic09_refs = inputs.get("topic09_refs")
    assert isinstance(agg_rows, list)
    assert isinstance(paired_rows, list)
    assert isinstance(slope_rows, list)

    agg_index = _index_aggregated_metrics(agg_rows)
    paired_index = _index_paired_differences(paired_rows)
    slope_index = _index_degradation_slopes(slope_rows)
    active_densities = _detect_active_densities(agg_index)

    t09_curves: dict[tuple[str, str], dict[str, object]] = {}
    if isinstance(topic09_refs, dict) and topic09_refs.get("available"):
        raw_curves = topic09_refs.get("curves")
        if isinstance(raw_curves, dict):
            t09_curves = raw_curves  # type: ignore[assignment]

    def _build_scope_curves(scope: str, *, include_adapted_variants: tuple[str, ...]) -> dict[str, object]:
        curves: list[dict[str, object]] = []
        for model, legend_lbl, short_lbl, color, marker, lw in MODEL_SPECS:
            means_m: list[float] = []
            sds_m: list[float] = []
            for d in active_densities:
                row = agg_index.get((scope, model, d))
                if row is None:
                    raise ValueError(
                        f"Missing aggregated_metrics.csv row for scope={scope!r}, model={model!r}, density={d!r}"
                    )
                mean_v = _parse_optional_float(row.get("mae_mean_m"))
                sd_v = _parse_optional_float(row.get("mae_sd_m")) or 0.0
                if mean_v is None:
                    raise ValueError(
                        f"Invalid mae_mean_m for scope={scope!r}, model={model!r}, density={d!r}"
                    )
                means_m.append(mean_v)
                sds_m.append(sd_v)

            srow = slope_index.get((scope, model))
            slope_mean = _parse_optional_float(srow.get("slope_mae_mean_m_per_halving")) if srow else None
            slope_sd = (_parse_optional_float(srow.get("slope_mae_sd_m_per_halving")) or 0.0) if srow else 0.0
            total_deg = _parse_optional_float(srow.get("total_degradation_m")) if srow else None
            if total_deg is None:
                total_deg = means_m[-1] - means_m[0]
            if slope_mean is None:
                slope_mean = total_deg / 3.0

            curves.append(
                {
                    "model": model,
                    "legend_label": legend_lbl,
                    "short_label": short_lbl,
                    "color": color,
                    "marker": marker,
                    "linewidth": lw,
                    "means_m": means_m,
                    "sds_m": sds_m,
                    "slope_mean_m_per_halving": slope_mean,
                    "slope_sd_m_per_halving": slope_sd,
                    "slope_label": format_signed_no_neg_zero(slope_mean, decimals=1),
                    "total_degradation_m": total_deg,
                    "total_degradation_label": format_signed_no_neg_zero(total_deg, decimals=1, suffix=" m"),
                }
            )

        adapted_refs: list[dict[str, object]] = []
        for variant in include_adapted_variants:
            t_entry = t09_curves.get((scope, variant))
            if not isinstance(t_entry, dict):
                continue
            by_d = t_entry.get("by_density")
            if not isinstance(by_d, dict):
                continue
            if not all(d in by_d for d in active_densities):
                continue
            _, leg_lbl, sh_lbl, color, marker, ls = TOPIC09_REF_SPEC_MAP[variant]
            adapted_refs.append(
                {
                    "variant": variant,
                    "legend_label": leg_lbl,
                    "short_label": sh_lbl,
                    "color": color,
                    "marker": marker,
                    "linestyle": ls,
                    "means_m": [float(by_d[d]["mae_mean_m"]) for d in active_densities],
                    "sds_m": [float(by_d[d]["mae_sd_m"]) for d in active_densities],
                }
            )

        # Detect any comparator overtakes on this scope from paired_differences.csv
        overtakes: list[str] = []
        for comp in COMPLETE_COMPARATORS:
            for d in active_densities:
                prow = paired_index.get((scope, comp, d))
                if prow is None:
                    continue
                diff_v = _parse_optional_float(prow.get("diff_mae_mean_m"))
                is_overtake = _parse_optional_bool(prow.get("comparator_overtakes_cpk")) or (
                    diff_v is not None and diff_v > 0.0
                )
                if is_overtake and diff_v is not None:
                    overtakes.append(f"{comp} @{d} ({format_signed_no_neg_zero(diff_v, 1, ' m')})")

        all_upper = [float(m) + float(s) for c in curves for m, s in zip(c["means_m"], c["sds_m"])]  # type: ignore[arg-type]
        all_lower = [max(0.0, float(m) - float(s)) for c in curves for m, s in zip(c["means_m"], c["sds_m"])]  # type: ignore[arg-type]
        primary_max = max(all_upper)
        in_range_adapted_vals: list[float] = []
        for ref in adapted_refs:
            ref_max = max(float(v) for v in ref["means_m"])  # type: ignore[arg-type]
            ref_min = min(float(v) for v in ref["means_m"])  # type: ignore[arg-type]
            if ref_max <= max(primary_max * 1.65, primary_max + 120.0):
                in_range_adapted_vals.extend([ref_max, ref_min])
                ref["in_range"] = True
            else:
                ref["in_range"] = False

        y_top_raw = max(all_upper + in_range_adapted_vals)
        y_bot_raw = min(all_lower + in_range_adapted_vals)
        y_span = max(y_top_raw - y_bot_raw, 35.0)
        top_pad = 0.34 if scope == "Macro_Q1_Q4" else 0.24
        y_min = max(0.0, y_bot_raw - 0.14 * y_span)
        y_max = y_top_raw + top_pad * y_span

        return {
            "scope": scope,
            "densities": list(active_densities),
            "curves": curves,
            "adapted_refs": adapted_refs,
            "overtakes": overtakes,
            "y_lim": (y_min, y_max),
        }

    # Panel (a): Macro Q1-Q4 (include all 4 Topic 09 adapted references when available)
    macro_panel = _build_scope_curves(
        "Macro_Q1_Q4",
        include_adapted_variants=("ACA_Paper", "LD_Paper", "MTCL_Paper", "NiuFNN"),
    )
    macro_panel["title"] = "(a) Q1\u2013Q4 Equal-Weight Macro MAE"

    # Panel (b): Macro Q1-Q4 paired differences (CPK-Net - Comparator)
    paired_series: list[dict[str, object]] = []
    paired_vals: list[float] = [0.0]
    any_macro_overtake = False
    for comp in COMPLETE_COMPARATORS:
        _, leg_lbl, short_lbl, color, marker, lw = MODEL_SPEC_MAP[comp]
        diffs: list[float] = []
        sds: list[float] = []
        labels: list[str] = []
        wins_counts: list[int] = []
        n_seeds_list: list[int] = []
        sign_flags: list[bool] = []
        overtake_flags: list[bool] = []
        for d in active_densities:
            prow = paired_index.get(("Macro_Q1_Q4", comp, d))
            if prow is None:
                raise ValueError(
                    f"Missing paired_differences.csv row for scope='Macro_Q1_Q4', comparator={comp!r}, density={d!r}"
                )
            diff_m = _parse_optional_float(prow.get("diff_mae_mean_m"))
            diff_sd = _parse_optional_float(prow.get("diff_mae_sd_m")) or 0.0
            if diff_m is None:
                raise ValueError(
                    f"Invalid diff_mae_mean_m for ('Macro_Q1_Q4', {comp!r}, {d!r})"
                )
            n_seeds = _parse_optional_int(prow.get("n_seeds")) or 3
            wins = _parse_optional_int(prow.get("cpk_wins_count")) or 0
            s_cons = _parse_optional_bool(prow.get("sign_consistent"))
            ov = _parse_optional_bool(prow.get("comparator_overtakes_cpk")) or (diff_m > 0.0)
            if ov:
                any_macro_overtake = True
            diffs.append(diff_m)
            sds.append(diff_sd)
            labels.append(format_signed_no_neg_zero(diff_m, decimals=1))
            wins_counts.append(wins)
            n_seeds_list.append(n_seeds)
            sign_flags.append(s_cons)
            overtake_flags.append(ov)
            paired_vals.extend([diff_m - diff_sd, diff_m + diff_sd])

        paired_series.append(
            {
                "comparator": comp,
                "legend_label": leg_lbl,
                "short_label": short_lbl,
                "color": color,
                "marker": marker,
                "linewidth": lw,
                "diffs_m": diffs,
                "sds_m": sds,
                "diff_labels": labels,
                "cpk_wins_counts": wins_counts,
                "n_seeds": n_seeds_list,
                "sign_consistent": sign_flags,
                "overtake_flags": overtake_flags,
            }
        )

    p_lo = min(paired_vals)
    p_hi = max(paired_vals)
    p_span = max(p_hi - p_lo, 24.0)
    # Guarantee visible positive and negative bands around y=0
    paired_ylim = (
        min(p_lo - 0.24 * p_span, -0.18 * p_span),
        max(p_hi + 0.26 * p_span, 0.22 * p_span),
    )

    paired_panel = {
        "scope": "Macro_Q1_Q4",
        "title": "(b) Paired MAE Diff (CPK-Net \u2212 Comparator, Macro)",
        "densities": list(active_densities),
        "series": paired_series,
        "any_overtake": any_macro_overtake,
        "y_lim": paired_ylim,
    }

    # Panels (c)-(f): Q1, Q2, Q3, Q4 (include 3 matched Topic 09 adapted references when available)
    quadrant_panels: dict[str, dict[str, object]] = {}
    for q in PROTOCOLS:
        qp = _build_scope_curves(q, include_adapted_variants=("ACA_Paper", "LD_Paper", "MTCL_Paper"))
        qp["title"] = QUADRANT_PANEL_TITLES[q]
        quadrant_panels[q] = qp

    return {
        "active_densities": active_densities,
        "topic09_available": bool(macro_panel["adapted_refs"]),
        "macro_panel": macro_panel,
        "paired_panel": paired_panel,
        "quadrant_panels": quadrant_panels,
        "native_input_note": (
            "Complete methods use fixed native inputs: Q1 & Q3 share the same 700 forward held-out tests; "
            "Q2 & Q4 share the same 800 reverse held-out tests (Q1 vs Q3 / Q2 vs Q4 reflect train-window differences only)."
        ),
    }


def prepare_figure2_data(inputs: dict[str, object]) -> dict[str, object]:
    """Prepare 2x2 Macro Q1-Q4 range-zone MAE, signed bias, and orthogonal RMSE decomposition."""
    agg_rows = inputs["aggregated_metrics"]
    assert isinstance(agg_rows, list)
    agg_index = _index_aggregated_metrics(agg_rows)

    zones = ("near", "mid", "far")
    zone_labels = ("Near\n(<1.15 km)", "Mid\n([1.15, 1.65) km)", "Far\n(\u22651.65 km)")

    models_data: list[dict[str, object]] = []
    max_zone_bar = 0.0
    for model, legend_lbl, short_lbl, color, marker, _lw in MODEL_SPECS:
        by_density: dict[str, dict[str, object]] = {}
        for density in ("100%", "12.5%"):
            row = agg_index.get(("Macro_Q1_Q4", model, density))
            if row is None:
                raise ValueError(
                    f"Missing Figure 2 Macro_Q1_Q4 row for model={model!r}, density={density!r}"
                )

            zone_mae_mean: list[float] = []
            zone_mae_sd: list[float] = []
            zone_mae_labels: list[str] = []
            zone_bias_mean: list[float] = []
            zone_bias_labels: list[str] = []

            for z in zones:
                z_mae = _parse_optional_float(row.get(f"{z}_mae_mean_m"))
                z_mae_sd = _parse_optional_float(row.get(f"{z}_mae_sd_m")) or 0.0
                z_bias = _parse_optional_float(row.get(f"{z}_bias_mean_m"))
                if z_mae is None or z_bias is None:
                    raise ValueError(
                        f"Missing Figure 2 zone metric ({z}) for model={model!r}, density={density!r}"
                    )
                zone_mae_mean.append(z_mae)
                zone_mae_sd.append(z_mae_sd)
                zone_mae_labels.append(format_unsigned_no_neg_zero(z_mae, decimals=1))
                zone_bias_mean.append(z_bias)
                zone_bias_labels.append(format_signed_no_neg_zero(z_bias, decimals=1))
                max_zone_bar = max(max_zone_bar, z_mae + z_mae_sd)

            rmse_m = _parse_optional_float(row.get("rmse_mean_m"))
            deb_rmse_m = _parse_optional_float(row.get("debiased_rmse_mean_m"))
            abs_bias_m = _parse_optional_float(row.get("abs_bias_mean_m"))
            share = _parse_optional_float(row.get("bias_energy_share_mean"))
            if rmse_m is None or deb_rmse_m is None or abs_bias_m is None:
                raise ValueError(
                    f"Missing Figure 2 orthogonal RMSE fields for model={model!r}, density={density!r}"
                )
            if share is None:
                share = (abs_bias_m * abs_bias_m) / max(rmse_m * rmse_m, 1.0e-12)
            share_pct = share * 100.0 if share <= 1.0 + 1.0e-6 else share

            by_density[density] = {
                "zone_mae_mean_m": zone_mae_mean,
                "zone_mae_sd_m": zone_mae_sd,
                "zone_mae_labels": zone_mae_labels,
                "zone_bias_mean_m": zone_bias_mean,
                "zone_bias_labels": zone_bias_labels,
                "rmse_mean_m": rmse_m,
                "rmse_sd_m": _parse_optional_float(row.get("rmse_sd_m")) or 0.0,
                "debiased_rmse_mean_m": deb_rmse_m,
                "debiased_rmse_sd_m": _parse_optional_float(row.get("debiased_rmse_sd_m")) or 0.0,
                "abs_bias_mean_m": abs_bias_m,
                "abs_bias_sd_m": _parse_optional_float(row.get("abs_bias_sd_m")) or 0.0,
                "bias_energy_share": share,
                "bias_energy_share_pct_label": f"{format_unsigned_no_neg_zero(share_pct, 1)}%",
            }

        models_data.append(
            {
                "model": model,
                "legend_label": legend_lbl,
                "short_label": short_lbl,
                "color": color,
                "marker": marker,
                "densities": by_density,
            }
        )

    return {
        "scope": "Macro_Q1_Q4",
        "zones": list(zones),
        "zone_labels": list(zone_labels),
        "models": models_data,
        "shared_zone_mae_ylim": (0.0, max_zone_bar * 1.18 + 10.0),
    }


def prepare_figure3_data(inputs: dict[str, object]) -> dict[str, object]:
    """Prepare 1x3 implementation sensitivity, compute/pretrain budget, and Q1/Q2 window audit."""
    agg_rows = inputs["aggregated_metrics"]
    budget_rows = inputs["method_budgets"]
    win_rows = inputs["window_sensitivity_q1_q2"]
    topic09_refs = inputs.get("topic09_refs")
    assert isinstance(agg_rows, list)
    assert isinstance(budget_rows, list)
    assert isinstance(win_rows, list)

    agg_index = _index_aggregated_metrics(agg_rows)
    active_densities = _detect_active_densities(agg_index)

    t09_curves: dict[tuple[str, str], dict[str, object]] = {}
    if isinstance(topic09_refs, dict) and topic09_refs.get("available"):
        raw_curves = topic09_refs.get("curves")
        if isinstance(raw_curves, dict):
            t09_curves = raw_curves  # type: ignore[assignment]

    # --- Panel (a): Complete vs Adapted Implementation Sensitivity (Macro_Q1_Q4, 100% & 12.5%) ---
    panel_a_entries: list[dict[str, object]] = []
    fidelity_deltas: list[dict[str, object]] = []

    def _macro_endpoints(model: str) -> tuple[float, float, float, float]:
        r100 = agg_index.get(("Macro_Q1_Q4", model, "100%"))
        r125 = agg_index.get(("Macro_Q1_Q4", model, "12.5%"))
        if r100 is None or r125 is None:
            raise ValueError(f"Missing Macro_Q1_Q4 endpoint rows for {model!r}")
        m100 = _parse_optional_float(r100.get("mae_mean_m"))
        s100 = _parse_optional_float(r100.get("mae_sd_m")) or 0.0
        m125 = _parse_optional_float(r125.get("mae_mean_m"))
        s125 = _parse_optional_float(r125.get("mae_sd_m")) or 0.0
        if m100 is None or m125 is None:
            raise ValueError(f"Invalid MAE endpoints for {model!r}")
        return m100, s100, m125, s125

    # CPK-Net first
    cpk_100, cpk_s100, cpk_125, cpk_s125 = _macro_endpoints("CPK-Net")
    panel_a_entries.append(
        {
            "key": "CPK-Net",
            "family": "CPK-Net",
            "kind": "complete",
            "x_label": "CPK-Net\n(Ours)",
            "color": COLOR_BLUE,
            "mae_100_m": cpk_100,
            "sd_100_m": cpk_s100,
            "mae_125_m": cpk_125,
            "sd_125_m": cpk_s125,
            "label_100": format_unsigned_no_neg_zero(cpk_100, 0),
            "label_125": format_unsigned_no_neg_zero(cpk_125, 0),
        }
    )

    topic09_panel_a_available = False
    for family, complete_model, t09_variant in TOPIC09_FAMILY_PAIRS:
        _, _leg, _sh, color, _mk, _lw = MODEL_SPEC_MAP[complete_model]
        cm100, cs100, cm125, cs125 = _macro_endpoints(complete_model)
        complete_idx = len(panel_a_entries)
        panel_a_entries.append(
            {
                "key": complete_model,
                "family": family,
                "kind": "complete",
                "x_label": f"{family}\nComplete",
                "color": color,
                "mae_100_m": cm100,
                "sd_100_m": cs100,
                "mae_125_m": cm125,
                "sd_125_m": cs125,
                "label_100": format_unsigned_no_neg_zero(cm100, 0),
                "label_125": format_unsigned_no_neg_zero(cm125, 0),
            }
        )

        t_entry = t09_curves.get(("Macro_Q1_Q4", t09_variant))
        if isinstance(t_entry, dict):
            by_d = t_entry.get("by_density")
            if isinstance(by_d, dict) and "100%" in by_d and "12.5%" in by_d:
                topic09_panel_a_available = True
                am100 = float(by_d["100%"]["mae_mean_m"])
                as100 = float(by_d["100%"]["mae_sd_m"])
                am125 = float(by_d["12.5%"]["mae_mean_m"])
                as125 = float(by_d["12.5%"]["mae_sd_m"])
                adapted_idx = len(panel_a_entries)
                panel_a_entries.append(
                    {
                        "key": f"{t09_variant}_adapted",
                        "family": family,
                        "kind": "adapted",
                        "x_label": f"{family}\nAdapted",
                        "color": color,
                        "mae_100_m": am100,
                        "sd_100_m": as100,
                        "mae_125_m": am125,
                        "sd_125_m": as125,
                        "label_100": format_unsigned_no_neg_zero(am100, 0),
                        "label_125": format_unsigned_no_neg_zero(am125, 0),
                    }
                )
                delta_100 = cm100 - am100
                delta_125 = cm125 - am125
                fidelity_deltas.append(
                    {
                        "family": family,
                        "complete_idx": complete_idx,
                        "adapted_idx": adapted_idx,
                        "delta_100_m": delta_100,
                        "delta_125_m": delta_125,
                        "delta_100_label": format_signed_no_neg_zero(delta_100, 1, " m"),
                        "delta_125_label": format_signed_no_neg_zero(delta_125, 1, " m"),
                    }
                )

    # Include NiuFNN adapted reference if available in Topic 09
    niu_entry = t09_curves.get(("Macro_Q1_Q4", "NiuFNN"))
    if isinstance(niu_entry, dict):
        by_d = niu_entry.get("by_density")
        if isinstance(by_d, dict) and "100%" in by_d and "12.5%" in by_d:
            topic09_panel_a_available = True
            nm100 = float(by_d["100%"]["mae_mean_m"])
            ns100 = float(by_d["100%"]["mae_sd_m"])
            nm125 = float(by_d["12.5%"]["mae_mean_m"])
            ns125 = float(by_d["12.5%"]["mae_sd_m"])
            panel_a_entries.append(
                {
                    "key": "NiuFNN_adapted",
                    "family": "NiuFNN",
                    "kind": "adapted",
                    "x_label": "NiuFNN\nAdapted",
                    "color": COLOR_TEAL,
                    "mae_100_m": nm100,
                    "sd_100_m": ns100,
                    "mae_125_m": nm125,
                    "sd_125_m": ns125,
                    "label_100": format_unsigned_no_neg_zero(nm100, 0),
                    "label_125": format_unsigned_no_neg_zero(nm125, 0),
                }
            )

    # --- Panel (b): Compute, Parameter & Simulation Pretraining Budget vs Accuracy ---
    grouped_budgets: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in budget_rows:
        model = _canonical_model(row.get("model"))
        stride = _parse_optional_int(row.get("stride"))
        density = _canonical_density(stride, row.get("density_label"))
        if model in COMPLETE_MODELS and density in DENSITY_TO_STRIDE:
            grouped_budgets.setdefault((model, density), []).append(row)

    budget_trajectories: list[dict[str, object]] = []
    min_125_ret: float | None = None
    max_125_ret: float | None = None
    min_125_val_share: float | None = None
    max_125_val_share: float | None = None

    for model, legend_lbl, short_lbl, color, marker, _lw in MODEL_SPECS:
        points: list[dict[str, object]] = []
        param_count: int | None = None
        pretrain_domain = ""
        pretrain_samples: int | None = None
        pretrain_epochs: int | None = None
        batch_size: int | None = None
        target_epochs: int | None = None

        for d in active_densities:
            brows = grouped_budgets.get((model, d), [])
            if not brows:
                raise ValueError(f"Missing method_budgets.csv rows for model={model!r}, density={d!r}")
            agg_row = agg_index.get(("Macro_Q1_Q4", model, d))
            if agg_row is None:
                raise ValueError(f"Missing aggregated_metrics.csv row for ('Macro_Q1_Q4', {model!r}, {d!r})")
            mae_v = _parse_optional_float(agg_row.get("mae_mean_m"))
            if mae_v is None:
                raise ValueError(f"Invalid mae_mean_m for ('Macro_Q1_Q4', {model!r}, {d!r})")

            updates_vals: list[float] = []
            steps_vals: list[int] = []
            degen_protos: list[str] = []
            for br in brows:
                if param_count is None:
                    param_count = _parse_optional_int(br.get("parameter_count"))
                if not pretrain_domain:
                    pretrain_domain = str(br.get("pretrain_domain", "")).strip()
                if pretrain_samples is None:
                    pretrain_samples = _parse_optional_int(br.get("pretrain_samples"))
                if pretrain_epochs is None:
                    pretrain_epochs = _parse_optional_int(br.get("pretrain_epochs"))
                if batch_size is None:
                    batch_size = _parse_optional_int(br.get("batch_size"))
                if target_epochs is None:
                    target_epochs = _parse_optional_int(br.get("target_epochs"))

                upd = _parse_optional_float(br.get("total_updates"))
                spe = _parse_optional_int(br.get("steps_per_epoch"))
                if upd is not None:
                    updates_vals.append(upd)
                if spe is not None:
                    steps_vals.append(spe)
                is_degen = _parse_optional_bool(br.get("full_batch_degenerated")) or (spe == 1)
                if is_degen:
                    proto = str(br.get("protocol", "")).strip()
                    if proto and proto not in degen_protos:
                        degen_protos.append(proto)

                if d == "12.5%":
                    ret = _parse_optional_float(br.get("total_label_retention"))
                    vshare = _parse_optional_float(br.get("val_share_of_used_labels"))
                    if ret is not None:
                        ret_pct = ret * 100.0 if ret <= 1.0 + 1.0e-6 else ret
                        min_125_ret = ret_pct if min_125_ret is None else min(min_125_ret, ret_pct)
                        max_125_ret = ret_pct if max_125_ret is None else max(max_125_ret, ret_pct)
                    if vshare is not None:
                        vs_pct = vshare * 100.0 if vshare <= 1.0 + 1.0e-6 else vshare
                        min_125_val_share = vs_pct if min_125_val_share is None else min(min_125_val_share, vs_pct)
                        max_125_val_share = vs_pct if max_125_val_share is None else max(max_125_val_share, vs_pct)

            if not updates_vals:
                raise ValueError(f"Missing total_updates in method_budgets.csv for ({model!r}, {d!r})")
            mean_upd = math.fsum(updates_vals) / len(updates_vals)
            points.append(
                {
                    "density": d,
                    "mean_total_updates": mean_upd,
                    "min_steps_per_epoch": min(steps_vals) if steps_vals else None,
                    "max_steps_per_epoch": max(steps_vals) if steps_vals else None,
                    "mae_mean_m": mae_v,
                    "degenerated_protocols": degen_protos,
                    "n_degenerated_protocols": len(degen_protos),
                    "any_full_batch_degenerated": bool(degen_protos),
                }
            )

        param_label = format_param_count(param_count)
        pretrain_label = format_pretrain_summary(pretrain_domain, pretrain_samples, pretrain_epochs)
        budget_trajectories.append(
            {
                "model": model,
                "legend_label": legend_lbl,
                "short_label": short_lbl,
                "color": color,
                "marker": marker,
                "parameter_count": param_count,
                "param_label": param_label,
                "pretrain_domain": pretrain_domain,
                "pretrain_samples": pretrain_samples or 0,
                "pretrain_epochs": pretrain_epochs or 0,
                "pretrain_label": pretrain_label,
                "batch_size": batch_size,
                "target_epochs": target_epochs or 100,
                "points": points,
            }
        )

    retention_note = ""
    if (
        min_125_ret is not None
        and max_125_ret is not None
        and min_125_val_share is not None
        and max_125_val_share is not None
    ):
        retention_note = (
            f"12.5% label budget: {format_unsigned_no_neg_zero(min_125_ret, 1)}%"
            f"\u2013{format_unsigned_no_neg_zero(max_125_ret, 1)}% retained "
            f"(val = {format_unsigned_no_neg_zero(min_125_val_share, 1)}%"
            f"\u2013{format_unsigned_no_neg_zero(max_125_val_share, 1)}% of used)"
        )

    # --- Panel (c): Q1/Q2 Window-Alignment & Re-Subsampling Sensitivity ---
    win_index: dict[tuple[str, str], dict[str, str]] = {}
    for row in win_rows:
        proto = str(row.get("protocol", "")).strip()
        stride = _parse_optional_int(row.get("stride"))
        density = _canonical_density(stride, row.get("density_label"))
        if proto in {"Q1", "Q2"} and density in DENSITY_TO_STRIDE:
            win_index[(proto, density)] = row

    win_densities = [d for d in DENSITIES if ("Q1", d) in win_index and ("Q2", d) in win_index]
    if "100%" not in win_densities or "12.5%" not in win_densities:
        raise ValueError(
            "window_sensitivity_q1_q2.csv must contain at least 100% and 12.5% rows for Q1 and Q2; "
            f"found densities={win_densities!r}"
        )

    window_entries: list[dict[str, object]] = []
    for d in win_densities:
        by_proto: dict[str, dict[str, object]] = {}
        for proto in ("Q1", "Q2"):
            wrow = win_index[(proto, d)]
            old_w = _parse_optional_int(wrow.get("old_train_windows"))
            new_w = _parse_optional_int(wrow.get("new_train_windows"))
            sh_w = _parse_optional_int(wrow.get("shared_train_windows"))
            delta_m = _parse_optional_float(wrow.get("delta_new_minus_old_mean_m"))
            delta_sd = _parse_optional_float(wrow.get("delta_new_minus_old_sd_m")) or 0.0
            if old_w is None or new_w is None or sh_w is None or delta_m is None:
                raise ValueError(
                    f"Incomplete window_sensitivity_q1_q2.csv row for protocol={proto!r}, density={d!r}"
                )
            seed_deltas = [
                v
                for col in ("delta_seed_2026_m", "delta_seed_2027_m", "delta_seed_2028_m")
                if (v := _parse_optional_float(wrow.get(col))) is not None
            ]
            by_proto[proto] = {
                "protocol": proto,
                "old_train_windows": old_w,
                "new_train_windows": new_w,
                "shared_train_windows": sh_w,
                "window_tag": f"{old_w}\u2192{new_w} (\u2229{sh_w})",
                "delta_mean_m": delta_m,
                "delta_sd_m": delta_sd,
                "delta_label": format_signed_no_neg_zero(delta_m, decimals=1),
                "seed_deltas_m": seed_deltas,
                "comparison_type": str(wrow.get("comparison_type", "")).strip(),
            }

        is_purge_only = d == "100%"
        regime_tag = "10-window purge only" if is_purge_only else "gap + re-subsampling protocol delta"
        stride_val = DENSITY_TO_STRIDE[d]
        tick_label = (
            f"{d} (s={stride_val})\n"
            f"Q1: {by_proto['Q1']['window_tag']}\n"
            f"Q2: {by_proto['Q2']['window_tag']}"
        )
        window_entries.append(
            {
                "density": d,
                "stride": stride_val,
                "is_purge_only": is_purge_only,
                "regime_tag": regime_tag,
                "tick_label": tick_label,
                "Q1": by_proto["Q1"],
                "Q2": by_proto["Q2"],
            }
        )

    return {
        "panel_a": {
            "topic09_available": topic09_panel_a_available,
            "entries": panel_a_entries,
            "fidelity_deltas": fidelity_deltas,
        },
        "panel_b": {
            "active_densities": active_densities,
            "trajectories": budget_trajectories,
            "retention_note": retention_note,
        },
        "panel_c": {
            "densities": win_densities,
            "entries": window_entries,
        },
    }


def _style_axes(ax: object, *, grid_axis: str = "both") -> None:
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.34)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _select_label_positions_2d(
    anchors: list[tuple[float, float]],
    obstacles: list[tuple[float, float]],
    *,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    log_x: bool = False,
) -> list[tuple[float, float, str, str]]:
    """Choose non-overlapping 2D text positions around ``anchors`` using pure stdlib."""
    x_lo, x_hi = x_bounds
    y_lo, y_hi = y_bounds

    def _to_norm(x: float, y: float) -> tuple[float, float]:
        if log_x:
            lx_lo = math.log10(max(x_lo, 1.0e-9))
            lx_hi = math.log10(max(x_hi, 1.0e-8))
            nx = (math.log10(max(x, 1.0e-9)) - lx_lo) / max(lx_hi - lx_lo, 1.0e-9)
        else:
            nx = (x - x_lo) / max(x_hi - x_lo, 1.0e-9)
        ny = (y - y_lo) / max(y_hi - y_lo, 1.0e-9)
        return nx, ny

    def _from_norm(nx: float, ny: float) -> tuple[float, float]:
        if log_x:
            lx_lo = math.log10(max(x_lo, 1.0e-9))
            lx_hi = math.log10(max(x_hi, 1.0e-8))
            x = 10.0 ** (lx_lo + nx * (lx_hi - lx_lo))
        else:
            x = x_lo + nx * (x_hi - x_lo)
        y = y_lo + ny * (y_hi - y_lo)
        return x, y

    norm_obs = [_to_norm(ox, oy) for ox, oy in obstacles]
    placed: list[tuple[float, float]] = []

    candidates_rel: tuple[tuple[float, float, str, str], ...] = (
        (0.035, 0.055, "left", "bottom"),
        (-0.035, 0.055, "right", "bottom"),
        (0.035, -0.055, "left", "top"),
        (-0.035, -0.055, "right", "top"),
        (0.045, 0.125, "left", "bottom"),
        (-0.045, 0.125, "right", "bottom"),
        (0.045, -0.125, "left", "top"),
        (-0.045, -0.125, "right", "top"),
        (0.0, 0.155, "center", "bottom"),
        (0.0, -0.155, "center", "top"),
    )

    chosen: list[tuple[float, float, str, str]] = []
    for ax_x, ax_y in anchors:
        anx, any_ = _to_norm(ax_x, ax_y)
        best_score = -1.0e9
        best_choice: tuple[float, float, str, str] = (ax_x, ax_y, "left", "bottom")
        best_norm = (anx, any_)

        for dx, dy, ha, va in candidates_rel:
            cx = anx + dx
            cy = any_ + dy
            # Keep text box center comfortably inside axes frame
            x_margin_left = 0.04 if ha == "left" else (0.28 if ha == "right" else 0.16)
            x_margin_right = 0.72 if ha == "left" else (0.96 if ha == "right" else 0.84)
            y_margin_bot = 0.06 if va == "bottom" else 0.15
            y_margin_top = 0.85 if va == "bottom" else 0.94

            penalty = 0.0
            if cx < x_margin_left:
                penalty += 2.5 * (x_margin_left - cx)
            if cx > x_margin_right:
                penalty += 2.5 * (cx - x_margin_right)
            if cy < y_margin_bot:
                penalty += 2.5 * (y_margin_bot - cy)
            if cy > y_margin_top:
                penalty += 2.5 * (cy - y_margin_top)

            # Label center approximation for collision distance
            box_cx = cx + (0.11 if ha == "left" else (-0.11 if ha == "right" else 0.0))
            box_cy = cy + (0.045 if va == "bottom" else -0.045)

            min_obs_d = min(
                (math.hypot(box_cx - ox, box_cy - oy) for ox, oy in norm_obs),
                default=1.0,
            )
            min_lbl_d = min(
                (math.hypot(box_cx - px, (box_cy - py) * 1.45) for px, py in placed),
                default=1.0,
            )
            score = min(min_obs_d, 0.25) + 1.5 * min(min_lbl_d, 0.30) - 0.18 * math.hypot(dx, dy) - penalty
            if score > best_score:
                best_score = score
                wx, wy = _from_norm(max(0.03, min(0.97, cx)), max(0.05, min(0.95, cy)))
                best_choice = (wx, wy, ha, va)
                best_norm = (box_cx, box_cy)

        chosen.append(best_choice)
        placed.append(best_norm)
    return chosen


def _render_figure1(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt

    fig, axes_grid = plt.subplots(
        2,
        3,
        figsize=(18.4, 10.9),
        gridspec_kw={"hspace": 0.36, "wspace": 0.24},
    )
    fig.subplots_adjust(top=0.80, bottom=0.10, left=0.055, right=0.985)

    active_densities = list(fig_data["active_densities"])  # type: ignore[arg-type]
    x_pos = list(range(len(active_densities)))
    x_lim = (-0.24, max(x_pos) + 0.24) if x_pos else (-0.24, 3.24)

    def _draw_curve_panel(ax: object, pdata: dict[str, object], *, is_macro: bool) -> None:
        y_min, y_max = pdata["y_lim"]  # type: ignore[misc]
        # Subtle dashed Topic 09 adapted references underneath
        for ref in pdata["adapted_refs"]:  # type: ignore[union-attr]
            if not ref.get("in_range", True):
                continue
            ax.plot(
                x_pos,
                list(ref["means_m"]),
                color=str(ref["color"]),
                linestyle=str(ref["linestyle"]),
                marker=str(ref["marker"]),
                markerfacecolor="white",
                markeredgecolor=str(ref["color"]),
                markeredgewidth=1.0,
                markersize=4.4 if is_macro else 3.8,
                linewidth=1.35 if is_macro else 1.1,
                alpha=0.58 if is_macro else 0.38,
                zorder=2,
            )

        # Primary Topic 10 complete methods + CPK-Net
        for curve in pdata["curves"]:  # type: ignore[union-attr]
            means = list(curve["means_m"])
            sds = list(curve["sds_m"])
            color = str(curve["color"])
            marker = str(curve["marker"])
            lw = float(curve["linewidth"])
            is_cpk = curve["model"] == "CPK-Net"
            zorder = 6 if is_cpk else 4

            if any(s > 0.0 for s in sds):
                lower = [max(0.0, m - s) for m, s in zip(means, sds)]
                upper = [m + s for m, s in zip(means, sds)]
                ax.fill_between(x_pos, lower, upper, color=color, alpha=0.12, zorder=zorder - 2)
                ax.errorbar(
                    x_pos,
                    means,
                    yerr=sds,
                    color=color,
                    linestyle="-",
                    marker=marker,
                    markersize=6.4 if is_cpk else 5.6,
                    linewidth=lw,
                    capsize=2.8,
                    elinewidth=1.15,
                    zorder=zorder,
                )
            else:
                ax.plot(
                    x_pos,
                    means,
                    color=color,
                    linestyle="-",
                    marker=marker,
                    markersize=6.4 if is_cpk else 5.6,
                    linewidth=lw,
                    zorder=zorder,
                )

        if is_macro:
            slope_lines = ["Slope (m/halving) | \u0394(12.5%\u2212100%):"]
            for c in pdata["curves"]:  # type: ignore[union-attr]
                slope_lines.append(
                    f"{c['short_label']}: {c['slope_label']} m/h ({c['total_degradation_label']})"
                )
            ax.text(
                0.025,
                0.97,
                "\n".join(slope_lines),
                transform=ax.transAxes,
                fontsize=7.3,
                va="top",
                ha="left",
                color="#222222",
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FAFAFA", "edgecolor": "#C0C0C0", "alpha": 0.94},
                zorder=9,
            )
        else:
            overtakes = list(pdata["overtakes"])  # type: ignore[arg-type]
            if overtakes:
                shown = overtakes[:3]
                if len(overtakes) > 3:
                    shown.append(f"+{len(overtakes) - 3} more")
                ax.text(
                    0.025,
                    0.965,
                    "Overtakes CPK-Net:\n" + "\n".join(shown),
                    transform=ax.transAxes,
                    fontsize=7.0,
                    va="top",
                    ha="left",
                    color=COLOR_ALERT_RED,
                    bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FFF7F5", "edgecolor": "#E0B4B4", "alpha": 0.93},
                    zorder=9,
                )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(active_densities, fontsize=9.0)
        ax.set_xlim(*x_lim)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("Training Support Density", fontsize=9.2)
        ax.set_ylabel("Held-Out Range MAE (m)", fontsize=9.2)
        ax.set_title(str(pdata["title"]), fontsize=10.3, fontweight="bold", pad=7)
        _style_axes(ax)

    # (a) Macro Q1-Q4
    _draw_curve_panel(axes_grid[0][0], fig_data["macro_panel"], is_macro=True)  # type: ignore[arg-type]

    # (b) Paired MAE Difference (CPK-Net - Comparator)
    ax_b = axes_grid[0][1]
    pp = fig_data["paired_panel"]
    assert isinstance(pp, dict)
    py_lo, py_hi = pp["y_lim"]  # type: ignore[misc]
    ax_b.axhspan(py_lo, 0.0, color="#E8F4FA", alpha=0.45, zorder=0)
    ax_b.axhspan(0.0, py_hi, color="#FDF0E6", alpha=0.55, zorder=0)
    ax_b.axhline(0.0, color="#222222", linestyle="-", linewidth=1.35, zorder=2)

    endpoint_indices = [0, len(active_densities) - 1] if len(active_densities) > 1 else [0]
    series_list = list(pp["series"])  # type: ignore[arg-type]
    for s_idx, ser in enumerate(series_list):
        diffs = list(ser["diffs_m"])
        sds = list(ser["sds_m"])
        color = str(ser["color"])
        marker = str(ser["marker"])
        lw = float(ser["linewidth"])
        ov_flags = list(ser["overtake_flags"])
        diff_lbls = list(ser["diff_labels"])

        ax_b.errorbar(
            x_pos,
            diffs,
            yerr=sds,
            color=color,
            linestyle="-",
            marker=marker,
            markersize=6.0,
            linewidth=lw,
            capsize=2.8,
            elinewidth=1.1,
            zorder=4,
        )
        # Highlight any point where comparator overtakes CPK-Net
        for xi, dv, is_ov in zip(x_pos, diffs, ov_flags):
            if is_ov:
                ax_b.scatter(
                    [xi],
                    [dv],
                    facecolor=color,
                    edgecolor=COLOR_ALERT_RED,
                    linewidths=2.0,
                    marker=marker,
                    s=88,
                    zorder=7,
                )

        # Clean staggered endpoint value annotations
        for idx_pos in endpoint_indices:
            dv = diffs[idx_pos]
            sdv = sds[idx_pos]
            y_dir = 1.0 if (s_idx % 2 == 0) else -1.0
            y_pts = (8.0 + 3.0 * (s_idx // 2)) * y_dir
            va_txt = "bottom" if y_dir > 0 else "top"
            ha_txt = "left" if idx_pos == 0 else "right"
            x_pts = 4.0 if idx_pos == 0 else -4.0
            ax_b.annotate(
                f"{diff_lbls[idx_pos]}",
                xy=(x_pos[idx_pos], dv + (sdv if y_dir > 0 else -sdv)),
                xytext=(x_pts, y_pts),
                textcoords="offset points",
                ha=ha_txt,
                va=va_txt,
                fontsize=7.2,
                fontweight="bold",
                color=color,
                zorder=8,
            )

    ax_b.text(
        0.025,
        0.965,
        "> 0: Comparator overtakes CPK-Net",
        transform=ax_b.transAxes,
        fontsize=7.6,
        fontweight="bold",
        va="top",
        ha="left",
        color=COLOR_ALERT_RED,
        zorder=8,
    )
    ax_b.text(
        0.025,
        0.035,
        "< 0: Favors CPK-Net",
        transform=ax_b.transAxes,
        fontsize=7.6,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=COLOR_BLUE,
        zorder=8,
    )
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(active_densities, fontsize=9.0)
    ax_b.set_xlim(*x_lim)
    ax_b.set_ylim(py_lo, py_hi)
    ax_b.set_xlabel("Training Support Density", fontsize=9.2)
    ax_b.set_ylabel("Paired \u0394MAE = CPK-Net \u2212 Comp (m)", fontsize=9.2)
    ax_b.set_title(str(pp["title"]), fontsize=10.3, fontweight="bold", pad=7)
    _style_axes(ax_b)

    # (c)-(f) Q1-Q4 panels
    qpanels = fig_data["quadrant_panels"]
    assert isinstance(qpanels, dict)
    q_axes = (
        ("Q1", axes_grid[0][2]),
        ("Q2", axes_grid[1][0]),
        ("Q3", axes_grid[1][1]),
        ("Q4", axes_grid[1][2]),
    )
    for q_key, ax_q in q_axes:
        _draw_curve_panel(ax_q, qpanels[q_key], is_macro=False)

    # Unified figure legend outside subplots
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linestyle="-",
            marker=marker,
            linewidth=lw,
            markersize=6.2,
            label=leg_lbl,
        )
        for _m, leg_lbl, _sh, color, marker, lw in MODEL_SPECS
    ]
    if fig_data.get("topic09_available"):
        for ref in fig_data["macro_panel"]["adapted_refs"]:  # type: ignore[index]
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=str(ref["color"]),
                    linestyle=str(ref["linestyle"]),
                    marker=str(ref["marker"]),
                    markerfacecolor="white",
                    markeredgecolor=str(ref["color"]),
                    linewidth=1.35,
                    markersize=5.0,
                    alpha=0.72,
                    label=str(ref["legend_label"]),
                )
            )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=4,
        fontsize=8.4,
        frameon=True,
    )
    fig.suptitle(
        "Topic 10: Complete Field Methods vs CPK-Net Across Support Densities (Aligned Native-Q Windows, mean \u00b1 SD, 3 seeds)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.016,
        str(fig_data["native_input_note"]),
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#444444",
        style="italic",
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure2(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt

    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(
        2,
        2,
        figsize=(16.6, 11.6),
        gridspec_kw={"hspace": 0.34, "wspace": 0.24},
    )
    fig.subplots_adjust(top=0.84, bottom=0.075, left=0.06, right=0.97)

    models = list(fig_data["models"])  # type: ignore[arg-type]
    zone_labels = list(fig_data["zone_labels"])  # type: ignore[arg-type]
    shared_ylim = fig_data["shared_zone_mae_ylim"]  # type: ignore[assignment]
    n_models = len(models)
    x_zones = [0, 1, 2]
    bar_w = 0.19
    offsets = [(i - 0.5 * (n_models - 1)) * bar_w for i in range(n_models)]

    # Panels (a) and (b): Near / Mid / Far MAE at 100% and 12.5% (shared y-scale)
    for ax, density, panel_title in (
        (ax_a, "100%", "(a) Range-Zone MAE at 100% Support Density (Macro Q1\u2013Q4)"),
        (ax_b, "12.5%", "(b) Range-Zone MAE at 12.5% Support Density (Macro Q1\u2013Q4)"),
    ):
        for m_idx, model in enumerate(models):
            dblock = model["densities"][density]
            means = list(dblock["zone_mae_mean_m"])
            sds = list(dblock["zone_mae_sd_m"])
            lbls = list(dblock["zone_mae_labels"])
            xs = [xz + offsets[m_idx] for xz in x_zones]
            ax.bar(
                xs,
                means,
                width=bar_w * 0.90,
                yerr=sds,
                capsize=2.6,
                color=str(model["color"]),
                alpha=0.90,
                edgecolor="#222222",
                linewidth=0.55,
                label=str(model["legend_label"]),
            )
            for xv, mv, sv, lbl in zip(xs, means, sds, lbls):
                ax.text(
                    xv,
                    mv + sv + 2.5,
                    str(lbl),
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color=str(model["color"]),
                )

        ax.set_xticks(x_zones)
        ax.set_xticklabels(zone_labels, fontsize=9.2)
        ax.set_ylim(*shared_ylim)
        ax.set_ylabel("Range-Zone MAE (m)", fontsize=9.6)
        ax.set_title(panel_title, fontsize=10.5, fontweight="bold", pad=8)
        _style_axes(ax, grid_axis="y")

    # Panel (c): Signed Range-Zone Bias (100% open -> 12.5% filled)
    ax_c.axhline(0.0, color="#222222", linestyle="--", linewidth=1.15, zorder=2)
    bias_vals: list[float] = [0.0]
    for m_idx, model in enumerate(models):
        b100 = list(model["densities"]["100%"]["zone_bias_mean_m"])
        b125 = list(model["densities"]["12.5%"]["zone_bias_mean_m"])
        lbl125 = list(model["densities"]["12.5%"]["zone_bias_labels"])
        color = str(model["color"])
        marker = str(model["marker"])

        for z_idx in x_zones:
            xv = z_idx + offsets[m_idx]
            y0 = float(b100[z_idx])
            y1 = float(b125[z_idx])
            bias_vals.extend([y0, y1])
            ax_c.plot([xv, xv], [y0, y1], color=color, linewidth=1.9, alpha=0.85, zorder=3)
            ax_c.scatter(
                [xv],
                [y0],
                facecolor="white",
                edgecolor=color,
                linewidths=1.9,
                marker=marker,
                s=58,
                zorder=5,
            )
            ax_c.scatter(
                [xv],
                [y1],
                facecolor=color,
                edgecolor="#222222",
                linewidths=0.75,
                marker=marker,
                s=64,
                zorder=6,
            )
            go_up = y1 >= y0
            va_pos = "bottom" if go_up else "top"
            y_pts = 8.0 if go_up else -9.0
            ax_c.annotate(
                str(lbl125[z_idx]),
                xy=(xv, y1),
                xytext=(0.0, y_pts),
                textcoords="offset points",
                ha="center",
                va=va_pos,
                fontsize=7.1,
                fontweight="bold",
                color=color,
                zorder=7,
            )

    b_lo = min(bias_vals + [-20.0])
    b_hi = max(bias_vals + [20.0])
    b_pad = max(22.0, 0.24 * (b_hi - b_lo))
    ax_c.set_xticks(x_zones)
    ax_c.set_xticklabels(zone_labels, fontsize=9.2)
    ax_c.set_ylim(b_lo - b_pad, b_hi + b_pad)
    ax_c.set_ylabel("Signed Range Bias (Pred \u2212 True, m)", fontsize=9.6)
    ax_c.set_title("(c) Signed Range-Zone Bias Shift: 100% (open) \u2192 12.5% (filled)", fontsize=10.5, fontweight="bold", pad=8)
    ax_c.legend(
        handles=[
            Line2D([0], [0], color="#333333", marker="o", markerfacecolor="white", markeredgewidth=1.6, linestyle="None", markersize=6.5, label="100% density"),
            Line2D([0], [0], color="#333333", marker="o", markerfacecolor="#333333", linestyle="None", markersize=6.5, label="12.5% density (labeled)"),
        ],
        loc="upper right",
        fontsize=8.0,
        frameon=True,
    )
    ax_c.text(
        0.02,
        0.96,
        "+ bias: over-prediction\n\u2212 bias: under-prediction",
        transform=ax_c.transAxes,
        fontsize=7.3,
        va="top",
        ha="left",
        color="#555555",
    )
    _style_axes(ax_c)

    # Panel (d): Orthogonal RMSE Decomposition (Debiased RMSE vs |Bias|, 100% -> 12.5%)
    max_x = 0.0
    max_y = 0.0
    for model in models:
        d100 = model["densities"]["100%"]
        d125 = model["densities"]["12.5%"]
        max_x = max(max_x, float(d100["debiased_rmse_mean_m"]), float(d125["debiased_rmse_mean_m"]))
        max_y = max(max_y, float(d100["abs_bias_mean_m"]), float(d125["abs_bias_mean_m"]))

    x_hi = max(140.0, max_x * 1.28)
    y_hi = max(55.0, max_y * 1.42 + 12.0)

    # Concentric Pythagorean constant-RMSE quarter-circles (pure math, no numpy)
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
            safe_pts = [(cx, cy) for cx, cy in zip(arc_x, arc_y) if cx <= 0.94 * x_hi and cy <= 0.90 * y_hi]
            if safe_pts:
                lx, ly = safe_pts[min(2, len(safe_pts) - 1)]
                ax_d.text(
                    lx - 0.01 * x_hi,
                    max(ly, 0.025 * y_hi),
                    f"{int(round(r_val))} m",
                    fontsize=7.2,
                    color="#777777",
                    ha="right",
                    va="bottom",
                    clip_on=True,
                )
        r_val += step_r

    anchors_d: list[tuple[float, float]] = []
    obstacles_d: list[tuple[float, float]] = []
    for model in models:
        d100 = model["densities"]["100%"]
        d125 = model["densities"]["12.5%"]
        x0 = float(d100["debiased_rmse_mean_m"])
        y0 = float(d100["abs_bias_mean_m"])
        x1 = float(d125["debiased_rmse_mean_m"])
        y1 = float(d125["abs_bias_mean_m"])
        anchors_d.append((x1, y1))
        obstacles_d.extend([(x0, y0), (x1, y1), (0.5 * (x0 + x1), 0.5 * (y0 + y1))])

    placed_d = _select_label_positions_2d(
        anchors_d,
        obstacles_d,
        x_bounds=(0.0, x_hi),
        y_bounds=(0.0, y_hi),
        log_x=False,
    )

    for model, (lx, ly, ha_lbl, va_lbl) in zip(models, placed_d):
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
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.9, "shrinkA": 4, "shrinkB": 4},
            zorder=4,
        )
        ax_d.scatter([x0], [y0], facecolor="white", edgecolor=color, linewidths=1.9, marker=marker, s=68, zorder=5)
        ax_d.scatter([x1], [y1], facecolor=color, edgecolor="#222222", linewidths=0.8, marker=marker, s=74, zorder=6)

        share_txt = f"{d100['bias_energy_share_pct_label']}\u2192{d125['bias_energy_share_pct_label']}"
        label_text = f"{model['short_label']}\n(bias share: {share_txt})"
        ax_d.annotate(
            label_text,
            xy=(x1, y1),
            xytext=(lx, ly),
            fontsize=7.4,
            fontweight="bold",
            color=color,
            ha=ha_lbl,
            va=va_lbl,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.85, "alpha": 0.65, "shrinkA": 2, "shrinkB": 5},
            zorder=8,
        )

    ax_d.set_xlim(0.0, x_hi)
    ax_d.set_ylim(0.0, y_hi)
    ax_d.set_xlabel("Mean Debiased RMSE (m)", fontsize=9.6)
    ax_d.set_ylabel("Mean |Bias| (m)", fontsize=9.6)
    ax_d.set_title("(d) Error Components: 100% open \u2192 12.5% filled (arcs: $\\sqrt{x^2+y^2}$)", fontsize=10.0, fontweight="bold", pad=8)
    _style_axes(ax_d)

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
        ncol=4,
        fontsize=8.6,
        frameon=True,
    )
    fig.suptitle(
        "Topic 10: Range-Zone MAE, Signed Boundary Bias & Mean Error Components (Macro Q1\u2013Q4, 100% vs 12.5%)",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure3(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import matplotlib.pyplot as plt

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1,
        3,
        figsize=(21.0, 7.6),
        gridspec_kw={"wspace": 0.25},
    )
    fig.subplots_adjust(top=0.82, bottom=0.22, left=0.045, right=0.985)

    # --- Panel (a): Complete vs Adapted Implementation Sensitivity (Macro Q1-Q4, 100% & 12.5%) ---
    pa = fig_data["panel_a"]
    assert isinstance(pa, dict)
    entries = list(pa["entries"])  # type: ignore[arg-type]
    fidelity_deltas = list(pa["fidelity_deltas"])  # type: ignore[arg-type]

    # Build grouped x-coordinates with tighter spacing inside Complete/Adapted pairs
    x_slots: list[float] = []
    cursor = 0.0
    for idx, entry in enumerate(entries):
        if idx > 0:
            prev = entries[idx - 1]
            same_family = prev["family"] == entry["family"]
            cursor += 0.98 if same_family else 1.28
        x_slots.append(cursor)

    bar_w_a = 0.38
    max_a = 0.0
    for xv, entry in zip(x_slots, entries):
        is_adapted = entry["kind"] == "adapted"
        color = str(entry["color"])
        m100 = float(entry["mae_100_m"])
        s100 = float(entry["sd_100_m"])
        m125 = float(entry["mae_125_m"])
        s125 = float(entry["sd_125_m"])
        edge_ls = "--" if is_adapted else "-"
        edge_col = "#555555" if is_adapted else "#1A1A1A"
        a100 = 0.56 if is_adapted else 0.92
        a125 = 0.34 if is_adapted else 0.54

        ax_a.bar(
            [xv - 0.5 * bar_w_a],
            [m100],
            width=bar_w_a * 0.92,
            yerr=[s100] if s100 > 0.0 else None,
            capsize=2.2,
            color=color,
            alpha=a100,
            edgecolor=edge_col,
            linestyle=edge_ls,
            linewidth=0.85,
            zorder=3,
        )
        ax_a.bar(
            [xv + 0.5 * bar_w_a],
            [m125],
            width=bar_w_a * 0.92,
            yerr=[s125] if s125 > 0.0 else None,
            capsize=2.2,
            color=color,
            alpha=a125,
            edgecolor=edge_col,
            linestyle=edge_ls,
            linewidth=0.85,
            hatch="//",
            zorder=3,
        )
        top100 = m100 + s100
        top125 = m125 + s125
        max_a = max(max_a, top100, top125)
        ax_a.text(
            xv - 0.5 * bar_w_a,
            top100 + 2.0,
            str(entry["label_100"]),
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            color=color if not is_adapted else "#444444",
        )
        ax_a.text(
            xv + 0.5 * bar_w_a,
            top125 + 2.0,
            str(entry["label_125"]),
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            color=color if not is_adapted else "#444444",
        )

    # Subtle pair brackets showing Complete - Adapted delta at 100%
    if fidelity_deltas:
        y_bracket_pad = max(12.0, 0.08 * max_a)
        for fd in fidelity_deltas:
            ci = int(fd["complete_idx"])
            ai = int(fd["adapted_idx"])
            ce = entries[ci]
            ae = entries[ai]
            pair_top = max(
                float(ce["mae_100_m"]) + float(ce["sd_100_m"]),
                float(ce["mae_125_m"]) + float(ce["sd_125_m"]),
                float(ae["mae_100_m"]) + float(ae["sd_100_m"]),
                float(ae["mae_125_m"]) + float(ae["sd_125_m"]),
            )
            yb = pair_top + y_bracket_pad
            max_a = max(max_a, yb + 12.0)
            ax_a.plot(
                [x_slots[ci], x_slots[ci], x_slots[ai], x_slots[ai]],
                [yb - 3.0, yb, yb, yb - 3.0],
                color="#666666",
                linewidth=0.85,
                zorder=5,
            )
            ax_a.text(
                0.5 * (x_slots[ci] + x_slots[ai]),
                yb + 2.2,
                f"100%: {fd['delta_100_label']}",
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color="#333333",
            )
    else:
        ax_a.text(
            0.03,
            0.96,
            "Topic 09 adapted reference not loaded;\nshowing Topic 10 complete methods only.",
            transform=ax_a.transAxes,
            fontsize=7.3,
            va="top",
            ha="left",
            color="#555555",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8F8F8", "edgecolor": "#CCCCCC", "alpha": 0.92},
        )

    ax_a.set_xticks(x_slots)
    ax_a.set_xticklabels([str(e["x_label"]) for e in entries], fontsize=7.6)
    ax_a.set_ylim(0.0, max_a * 1.18 + 14.0)
    ax_a.set_ylabel("Macro Q1\u2013Q4 MAE (m)", fontsize=9.5)
    ax_a.set_title("(a) Complete vs Adapted Implementation Sensitivity", fontsize=10.3, fontweight="bold", pad=8)
    legend_a = [
        Patch(facecolor="#666666", alpha=0.90, edgecolor="#1A1A1A", label="100% density (solid)"),
        Patch(facecolor="#666666", alpha=0.45, edgecolor="#1A1A1A", hatch="//", label="12.5% density (hatched)"),
    ]
    if pa["topic09_available"]:
        legend_a.append(
            Patch(facecolor="#AAAAAA", alpha=0.45, edgecolor="#555555", linestyle="--", label="T09 adapted (dashed edge)")
        )
    ax_a.legend(handles=legend_a, loc="upper left" if pa["topic09_available"] else "upper right", fontsize=7.3, frameon=True)
    _style_axes(ax_a, grid_axis="y")

    # --- Panel (b): Compute, Parameter & Simulation Pretraining Budget vs Accuracy ---
    pb = fig_data["panel_b"]
    assert isinstance(pb, dict)
    trajectories = list(pb["trajectories"])  # type: ignore[arg-type]

    all_upd = [float(pt["mean_total_updates"]) for tr in trajectories for pt in tr["points"]]
    all_mae = [float(pt["mae_mean_m"]) for tr in trajectories for pt in tr["points"]]
    x_lo_b = min(52.0, min(all_upd) * 0.55)
    x_hi_b = max(5500.0, max(all_upd) * 1.65)
    y_lo_b = max(0.0, min(all_mae) - max(18.0, 0.22 * (max(all_mae) - min(all_mae))))
    y_hi_b = max(all_mae) + max(28.0, 0.34 * (max(all_mae) - min(all_mae)))

    # Highlight full-batch single-step degeneration zone (<= 100 updates for 100 epochs)
    ax_b.axvspan(x_lo_b, 108.0, color="#FDECEB", alpha=0.62, zorder=0)
    ax_b.axvline(100.0, color=COLOR_ALERT_RED, linestyle=":", linewidth=1.25, zorder=2)
    ax_b.text(
        106.0,
        y_hi_b - 0.03 * (y_hi_b - y_lo_b),
        "1 step/ep\n(full-batch\ndegeneration)",
        fontsize=7.0,
        fontweight="bold",
        color=COLOR_ALERT_RED,
        ha="left",
        va="top",
        zorder=8,
    )

    log_x_lo = math.log10(max(x_lo_b, 1.0e-9))
    log_x_hi = math.log10(max(x_hi_b, 1.0e-8))
    # Staircase non-overlapping callout positions in upper-right whitespace
    staircase_layout: dict[str, tuple[float, float, int]] = {
        "MTCL_Paper": (0.37, 0.83, -1),
        "LD_Paper": (0.44, 0.64, -1),
        "ACA_Author": (0.52, 0.45, -1),
        "CPK-Net": (0.61, 0.27, 0),
    }

    anchors_b: list[tuple[float, float]] = []
    obstacles_b: list[tuple[float, float]] = [(100.0, y_hi_b * 0.88)]
    for tr in trajectories:
        pts = list(tr["points"])
        anchors_b.append((float(pts[0]["mean_total_updates"]), float(pts[0]["mae_mean_m"])))
        for pt in pts:
            obstacles_b.append((float(pt["mean_total_updates"]), float(pt["mae_mean_m"])))

    placed_b = _select_label_positions_2d(
        anchors_b,
        obstacles_b,
        x_bounds=(x_lo_b, x_hi_b),
        y_bounds=(y_lo_b, y_hi_b),
        log_x=True,
    )

    for tr, (lx, ly, ha_lbl, va_lbl) in zip(trajectories, placed_b):
        pts = list(tr["points"])
        xs = [float(p["mean_total_updates"]) for p in pts]
        ys = [float(p["mae_mean_m"]) for p in pts]
        color = str(tr["color"])
        marker = str(tr["marker"])
        pcount = tr["parameter_count"]
        size_scale = 54.0 + 18.0 * max(0.0, math.log10(max(float(pcount or 1.7e5), 1.0e5) / 1.0e5))

        ax_b.plot(xs, ys, color=color, linewidth=2.0, alpha=0.88, zorder=4)
        # Arrow head on last non-degenerate segment toward 12.5%
        if len(xs) >= 2:
            src_idx = len(xs) - 2
            while src_idx > 0 and abs(xs[-1] - xs[src_idx]) <= 1e-6 and abs(ys[-1] - ys[src_idx]) <= 1e-6:
                src_idx -= 1
            if abs(xs[-1] - xs[src_idx]) > 1e-6 or abs(ys[-1] - ys[src_idx]) > 1e-6:
                ax_b.annotate(
                    "",
                    xy=(xs[-1], ys[-1]),
                    xytext=(xs[src_idx], ys[src_idx]),
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 1.8, "shrinkA": 4, "shrinkB": 5},
                    zorder=5,
                )

        # Open marker at 100%, small intermediate dots, filled marker at 12.5%
        ax_b.scatter([xs[0]], [ys[0]], facecolor="white", edgecolor=color, linewidths=2.0, marker=marker, s=size_scale, zorder=6)
        if len(xs) > 2:
            ax_b.scatter(xs[1:-1], ys[1:-1], facecolor=color, edgecolor="white", linewidths=0.7, marker=marker, s=size_scale * 0.55, alpha=0.85, zorder=5)
        ax_b.scatter([xs[-1]], [ys[-1]], facecolor=color, edgecolor="#1A1A1A", linewidths=0.9, marker=marker, s=size_scale * 1.08, zorder=6)

        # Ring any full-batch degenerated point
        for pt in pts:
            if pt["any_full_batch_degenerated"]:
                ax_b.scatter(
                    [float(pt["mean_total_updates"])],
                    [float(pt["mae_mean_m"])],
                    facecolor="none",
                    edgecolor=COLOR_ALERT_RED,
                    linewidths=1.8,
                    marker="o",
                    s=size_scale * 2.0,
                    zorder=7,
                )

        degen_tag = ""
        last_pt = pts[-1]
        if last_pt["any_full_batch_degenerated"]:
            n_deg = int(last_pt["n_degenerated_protocols"])
            degen_tag = f"\n[1 step/ep: {n_deg}/4 Qs @12.5%]"
        lbl = (
            f"{tr['short_label']} ({tr['param_label']})\n"
            f"{tr['pretrain_label']} | {int(round(xs[0]))}\u2192{int(round(xs[-1]))} upd"
            f"{degen_tag}"
        )
        model_key = str(tr["model"])
        if model_key in staircase_layout and len(trajectories) == 4:
            nx_t, ny_t, anchor_idx = staircase_layout[model_key]
            ax_xy = (xs[anchor_idx], ys[anchor_idx])
            tx = 10.0 ** (log_x_lo + nx_t * (log_x_hi - log_x_lo))
            ty = y_lo_b + ny_t * (y_hi_b - y_lo_b)
            ha_use, va_use = "left", "center"
        else:
            ax_xy = (xs[0], ys[0])
            tx, ty, ha_use, va_use = lx, ly, ha_lbl, va_lbl
        ax_b.annotate(
            lbl,
            xy=ax_xy,
            xytext=(tx, ty),
            fontsize=6.8,
            fontweight="bold",
            color=color,
            ha=ha_use,
            va=va_use,
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#E0E0E0", "linewidth": 0.5, "alpha": 0.92},
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.85, "alpha": 0.65, "shrinkA": 2, "shrinkB": 5},
            zorder=8,
        )

    ax_b.set_xscale("log")
    ax_b.set_xlim(x_lo_b, x_hi_b)
    ax_b.set_ylim(y_lo_b, y_hi_b)
    ax_b.set_xlabel("Mean Target Gradient Updates (100 ep, log scale)", fontsize=9.3)
    ax_b.set_ylabel("Macro Q1\u2013Q4 MAE (m)", fontsize=9.5)
    ax_b.set_title("(b) Optimization, Parameter & Pretrain Budget vs Accuracy", fontsize=10.3, fontweight="bold", pad=8)
    ax_b.legend(
        handles=[
            Line2D([0], [0], color="#333333", marker="o", markerfacecolor="white", markeredgewidth=1.6, linestyle="None", markersize=6.2, label="100% density"),
            Line2D([0], [0], color="#333333", marker="o", markerfacecolor="#333333", linestyle="None", markersize=6.2, label="12.5% density"),
            Line2D([0], [0], color=COLOR_ALERT_RED, marker="o", markerfacecolor="none", markeredgewidth=1.7, linestyle="None", markersize=7.5, label="Full-batch 1 step/ep"),
        ],
        loc="lower left",
        fontsize=7.2,
        frameon=True,
    )
    if pb["retention_note"]:
        ax_b.text(
            0.98,
            0.03,
            str(pb["retention_note"]),
            transform=ax_b.transAxes,
            fontsize=6.9,
            ha="right",
            va="bottom",
            color="#333333",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8F8F8", "edgecolor": "#CCCCCC", "alpha": 0.92},
            zorder=8,
        )
    _style_axes(ax_b)

    # --- Panel (c): Q1/Q2 Window-Alignment & Re-Subsampling Sensitivity ---
    pc = fig_data["panel_c"]
    assert isinstance(pc, dict)
    win_entries = list(pc["entries"])  # type: ignore[arg-type]
    x_w = list(range(len(win_entries)))
    bar_w_c = 0.32

    ax_c.axhline(0.0, color="#222222", linestyle="--", linewidth=1.15, zorder=2)

    q1_means = [float(e["Q1"]["delta_mean_m"]) for e in win_entries]
    q1_sds = [float(e["Q1"]["delta_sd_m"]) for e in win_entries]
    q2_means = [float(e["Q2"]["delta_mean_m"]) for e in win_entries]
    q2_sds = [float(e["Q2"]["delta_sd_m"]) for e in win_entries]

    xs_q1 = [x - 0.5 * bar_w_c for x in x_w]
    xs_q2 = [x + 0.5 * bar_w_c for x in x_w]

    ax_c.bar(
        xs_q1,
        q1_means,
        width=bar_w_c * 0.90,
        yerr=q1_sds,
        capsize=2.6,
        color=COLOR_BLUE,
        alpha=0.88,
        edgecolor="#1A1A1A",
        linewidth=0.6,
        label="Q1 (f22 s1, before\u2192after)",
        zorder=3,
    )
    ax_c.bar(
        xs_q2,
        q2_means,
        width=bar_w_c * 0.90,
        yerr=q2_sds,
        capsize=2.6,
        color=COLOR_TEAL,
        alpha=0.88,
        edgecolor="#1A1A1A",
        linewidth=0.6,
        label="Q2 (f22 s1, after\u2192before)",
        zorder=3,
    )

    c_vals: list[float] = [0.0]
    for idx, e in enumerate(win_entries):
        for proto, xv, col in (("Q1", xs_q1[idx], COLOR_BLUE), ("Q2", xs_q2[idx], COLOR_TEAL)):
            block = e[proto]
            dm = float(block["delta_mean_m"])
            ds = float(block["delta_sd_m"])
            seeds_d = list(block["seed_deltas_m"])
            c_vals.extend([dm - ds, dm + ds] + seeds_d)
            if seeds_d:
                jitter = [xv + (j - 0.5 * (len(seeds_d) - 1)) * 0.045 for j in range(len(seeds_d))]
                ax_c.scatter(
                    jitter,
                    seeds_d,
                    facecolor="white",
                    edgecolor="#222222",
                    linewidths=0.8,
                    s=20,
                    zorder=5,
                )
            va_txt = "bottom" if dm >= 0.0 else "top"
            y_anchor = (dm + ds) if dm >= 0.0 else (dm - ds)
            y_pts = 5.0 if dm >= 0.0 else -6.0
            ax_c.annotate(
                str(block["delta_label"]),
                xy=(xv, y_anchor),
                xytext=(0.0, y_pts),
                textcoords="offset points",
                ha="center",
                va=va_txt,
                fontsize=7.2,
                fontweight="bold",
                color=col,
                zorder=7,
            )

    c_lo = min(c_vals)
    c_hi = max(c_vals)
    c_span = max(c_hi - c_lo, 10.0)
    cy_lo = c_lo - 0.24 * c_span
    cy_hi = c_hi + 0.34 * c_span

    # Regime separator between 100% (10-window purge only) and sparse densities (gap + re-subsampling)
    if len(x_w) >= 2:
        ax_c.axvspan(-0.52, 0.50, color="#EEF5FA", alpha=0.45, zorder=0)
        ax_c.axvspan(0.50, x_w[-1] + 0.52, color="#FBF6EE", alpha=0.45, zorder=0)
        ax_c.axvline(0.50, color="#777777", linestyle=":", linewidth=1.2, zorder=2)
        ax_c.text(
            0.0,
            cy_hi - 0.03 * (cy_hi - cy_lo),
            "10-window\npurge only",
            ha="center",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            color=COLOR_BLUE,
            zorder=8,
        )
        sparse_regime_lbl = (
            "gap + re-subsampling\nprotocol delta"
            if len(x_w) == 2
            else "gap + re-subsampling protocol delta"
        )
        ax_c.text(
            0.5 * (1.0 + x_w[-1]),
            cy_hi - 0.03 * (cy_hi - cy_lo),
            sparse_regime_lbl,
            ha="center",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            color="#8A5A00",
            zorder=8,
        )

    ax_c.set_xticks(x_w)
    ax_c.set_xticklabels([str(e["tick_label"]) for e in win_entries], fontsize=7.2)
    ax_c.set_xlim(-0.52, x_w[-1] + 0.52)
    ax_c.set_ylim(cy_lo, cy_hi)
    ax_c.set_ylabel("\u0394MAE = new (gap=2s) \u2212 old (gap=1s) (m)", fontsize=9.3)
    ax_c.set_title("(c) Q1/Q2 Window-Alignment & Re-Subsampling Sensitivity", fontsize=10.3, fontweight="bold", pad=8)
    ax_c.legend(loc="lower left", fontsize=7.4, frameon=True)
    _style_axes(ax_c, grid_axis="y")

    fig.suptitle(
        "Topic 10: Implementation Sensitivity, Training/Pretraining Budget & Q1/Q2 Window-Alignment Audit",
        fontsize=13.0,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_all_figures(
    summary_dir: Path,
    output_dir: Path,
    *,
    topic09_summary_dir: Path | None = None,
    dpi: int = 300,
) -> list[Path]:
    """Generate all three 300-DPI Topic 10 diagnostic figures."""
    if dpi < 72:
        raise ValueError(f"dpi must be >= 72, got {dpi}")

    inputs = load_summary_inputs(summary_dir, topic09_summary_dir=topic09_summary_dir)
    fig1_data = prepare_figure1_data(inputs)
    fig2_data = prepare_figure2_data(inputs)
    fig3_data = prepare_figure3_data(inputs)

    import matplotlib

    matplotlib.use("Agg")

    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    targets: tuple[tuple[Path, object], ...] = (
        (out_dir / FIGURE_FILENAMES[0], lambda p: _render_figure1(fig1_data, p, dpi=dpi)),
        (out_dir / FIGURE_FILENAMES[1], lambda p: _render_figure2(fig2_data, p, dpi=dpi)),
        (out_dir / FIGURE_FILENAMES[2], lambda p: _render_figure3(fig3_data, p, dpi=dpi)),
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
        help="Audited Topic 10 summary directory (default: output/data/topic10-complete-sparse-summary)",
    )
    parser.add_argument(
        "--topic09-summary-dir",
        type=Path,
        default=DEFAULT_TOPIC09_SUMMARY_DIR,
        help=(
            "Optional read-only Topic 09 summary directory for adapted baseline reference curves "
            "(default: output/data/topic09-field-baselines-summary; degrades cleanly if absent)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for Topic 10 PNG figures (default: doc/report/figures)",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG DPI (default: 300)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        written = generate_all_figures(
            args.summary_dir,
            args.output_dir,
            topic09_summary_dir=args.topic09_summary_dir,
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
