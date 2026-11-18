"""Generate the four 300-DPI Topic 08 supplemental diagnostic figures from audited outputs.

Reads verified deliverables in ``output/data/topic08-supplemental-summary/``:
- ``summary.json`` (enforcing ``status == "PASS"``)
- ``internal_diagnostics/task84_summary.json``
- ``internal_diagnostics/run_diagnostics.csv``
- ``internal_diagnostics/analysis_1_radial_clean_paired_contrasts.csv``
- ``internal_diagnostics/analysis_2_contrast_striation_scales.csv``
- ``internal_diagnostics/analysis_3_regime_saturation.csv``
- ``internal_diagnostics/analysis_4_attention_structure.csv``
- ``internal_diagnostics/analysis_5_s1_vs_s9_matched_rho_sup.csv``
and optional ``internal_diagnostics/per_sample/*.csv`` and ``internal_diagnostics/weights/*.npz``
(falling back cleanly to aggregated CSV tables when per-sample artifacts are absent).

Outputs four publication-ready 300-DPI figures:
1. ``topic08-bs16-dense-and-loo-symmetry.png``
2. ``topic08-renorm-2x2-and-q4-regime.png``
3. ``topic08-radial-clean-and-striation-mechanisms.png``
4. ``topic08-s1-vs-s9-matched-rho-sup.png``

All top-level definitions and data preparation helpers use only the Python standard
library (never loading ``matplotlib``, ``numpy``, ``scipy``, or ``torch`` on import
or ``--help``). Rendering lazy-imports ``matplotlib`` under the ``Agg`` backend.
"""
from __future__ import annotations

import argparse
import array
import ast
import csv
import json
import math
from pathlib import Path
import shutil
import statistics
import struct
import sys
import zipfile

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY_DIR = PROJECT / "output" / "data" / "topic08-supplemental-summary"
DEFAULT_OUTPUT_DIR = PROJECT / "doc" / "report" / "figures"

FIGURE_FILENAMES = (
    "topic08-bs16-dense-and-loo-symmetry.png",
    "topic08-renorm-2x2-and-q4-regime.png",
    "topic08-radial-clean-and-striation-mechanisms.png",
    "topic08-s1-vs-s9-matched-rho-sup.png",
)

LEGACY_FIGURE_FILENAMES = (
    "topic08_bs16_dense_and_loo_symmetry.png",
    "topic08_renorm_2x2_and_q4_regime.png",
    "topic08_radial_clean_and_striation_mechanisms.png",
    "topic08_s1_vs_s9_matched_rho_sup.png",
)

DENSITIES = ("100%", "50%", "25%", "12.5%")

# Colorblind-safe Okabe-Ito / publication palette
COLOR_BLUE = "#0072B2"
COLOR_VERMILION = "#D55E00"
COLOR_TEAL = "#009E73"
COLOR_AMBER = "#E69F00"
COLOR_PURPLE = "#CC79A7"
COLOR_SKY = "#56B4E9"
COLOR_SLATE = "#4D5B6B"
COLOR_GOLD = "#C88A00"

DENSE_CURVE_SPECS: tuple[tuple[str, str, bool, str, str], ...] = (
    ("complex_BridgeProtoNet", "ComplexBridgeProtoNet", True, COLOR_BLUE, "o"),
    ("complex_FreqConformer_LD", "FreqConformer_LD", True, COLOR_VERMILION, "s"),
    ("wo_bc_backbone", "Bridge A", True, COLOR_TEAL, "D"),
    ("audio_ProtoKernelNet", "ProtoKernelNet", False, COLOR_PURPLE, "^"),
    ("complex_FreqResNet", "FreqResNet", False, COLOR_GOLD, "v"),
    ("complex_ConformerProtoNet", "ConformerProtoNet", False, COLOR_SLATE, "P"),
)

LOO_VARIANT_SPECS: tuple[tuple[str, str], ...] = (
    ("bproto_wo_radial_clean", "w/o RadialClean"),
    ("bproto_wo_striation_product", "w/o StriationProduct"),
    ("bproto_wo_hybrid_ld", "w/o HybridLDReadout"),
    ("bproto_wo_batch_renorm", "w/o BatchRenorm"),
    ("wo_bc_backbone", "Bridge A (All 4 OFF)"),
)

STRIATION_STRATA_ORDER: tuple[tuple[str, str, str], ...] = (
    ("f64", "s9", "SCM"),
    ("f64", "s1", "SCM"),
    ("f64", "s1", "RBD"),
    ("f64", "s9", "RBD"),
    ("f22", "s1", "SCM"),
    ("f22", "s9", "SCM"),
    ("f22", "s1", "RBD"),
    ("f22", "s9", "RBD"),
)


def format_signed_no_neg_zero(value: float, decimals: int = 3, suffix: str = "") -> str:
    """Format a signed float while strictly preventing ``-0.000`` / ``+0.000`` output."""
    threshold = 0.5 * (10.0 ** (-decimals))
    if abs(value) < threshold:
        return f"{0.0:.{decimals}f}{suffix}"
    return f"{value:+.{decimals}f}{suffix}"


def _mean_and_sd(values: list[float]) -> tuple[float, float]:
    """Return sample mean and sample SD (ddof=1, or 0.0 when n == 1)."""
    if not values:
        raise ValueError("Cannot compute mean/SD of empty sequence")
    mean_v = math.fsum(values) / len(values)
    sd_v = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean_v, sd_v


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_npz_float2d_stdlib(npz_path: Path, member: str = "weights.npy") -> tuple[int, int, array.array]:
    """Read a 2D little-endian float32/float64 ``.npy`` member inside a ``.npz`` archive using pure stdlib."""
    with zipfile.ZipFile(npz_path, "r") as zf:
        raw = zf.read(member)
    if raw[:6] != b"\x93NUMPY":
        raise ValueError(f"Invalid NPY header magic in {npz_path}:{member}")
    major = raw[6]
    if major == 1:
        header_len = struct.unpack("<H", raw[8:10])[0]
        data_offset = 10 + header_len
    elif major in (2, 3):
        header_len = struct.unpack("<I", raw[8:12])[0]
        data_offset = 12 + header_len
    else:
        raise ValueError(f"Unsupported NPY version {major} in {npz_path}:{member}")
    header = ast.literal_eval(raw[data_offset - header_len : data_offset].decode("latin1").strip())
    if bool(header.get("fortran_order")):
        raise ValueError(f"Fortran-ordered NPY arrays are unsupported in {npz_path}:{member}")
    shape = header["shape"]
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise ValueError(f"Expected 2D array in {npz_path}:{member}, got shape={shape}")
    n_rows, n_cols = int(shape[0]), int(shape[1])
    descr = str(header["descr"])
    if descr.endswith("f4"):
        typecode = "f"
    elif descr.endswith("f8"):
        typecode = "d"
    else:
        raise ValueError(f"Unsupported NPY dtype {descr} in {npz_path}:{member}")
    buf = array.array(typecode)
    buf.frombytes(raw[data_offset:])
    is_big_endian_host = struct.pack("<H", 1) != struct.pack("=H", 1)
    if (descr.startswith("<") and is_big_endian_host) or (descr.startswith(">") and not is_big_endian_host):
        buf.byteswap()
    if len(buf) != n_rows * n_cols:
        raise ValueError(f"Unexpected element count {len(buf)} != {n_rows * n_cols} in {npz_path}:{member}")
    return n_rows, n_cols, buf


def load_summary_inputs(summary_dir: Path) -> dict[str, object]:
    """Load and validate ``summary.json`` and ``internal_diagnostics/`` tables."""
    sdir = summary_dir.resolve()
    diag_dir = sdir / "internal_diagnostics"
    summary_path = sdir / "summary.json"
    task84_path = diag_dir / "task84_summary.json"
    run_diag_path = diag_dir / "run_diagnostics.csv"
    a1_path = diag_dir / "analysis_1_radial_clean_paired_contrasts.csv"
    a2_path = diag_dir / "analysis_2_contrast_striation_scales.csv"
    a3_path = diag_dir / "analysis_3_regime_saturation.csv"
    a4_path = diag_dir / "analysis_4_attention_structure.csv"
    a5_path = diag_dir / "analysis_5_s1_vs_s9_matched_rho_sup.csv"

    required_files = (
        summary_path,
        task84_path,
        run_diag_path,
        a1_path,
        a2_path,
        a3_path,
        a4_path,
        a5_path,
    )
    for req in required_files:
        if not req.is_file():
            raise FileNotFoundError(f"Missing required Topic 08 input: {req}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "PASS":
        raise ValueError(f"Refusing to plot from non-PASS Topic 08 summary.json (status={summary.get('status')!r})")

    task84 = json.loads(task84_path.read_text(encoding="utf-8"))
    if int(task84.get("n_skipped_missing", -1)) != 0:
        raise ValueError(f"Refusing to plot with skipped Task 8.4 runs: {task84}")
    if float(task84.get("max_parity_abs_diff", 1.0)) > 1e-5:
        raise ValueError(f"Task 8.4 parity check exceeded tolerance: {task84}")

    return {
        "summary_dir": sdir,
        "diag_dir": diag_dir,
        "summary": summary,
        "task84_summary": task84,
        "run_diagnostics": _read_csv_rows(run_diag_path),
        "analysis_1": _read_csv_rows(a1_path),
        "analysis_2": _read_csv_rows(a2_path),
        "analysis_3": _read_csv_rows(a3_path),
        "analysis_4": _read_csv_rows(a4_path),
        "analysis_5": _read_csv_rows(a5_path),
    }


def prepare_figure1_data(inputs: dict[str, object]) -> dict[str, object]:
    """Prepare 4-density bs=16 vs bs=64 curves (SCM Q1-Q4 & All Q1-Q5) and symmetric LOO bars."""
    summary = inputs["summary"]
    if not isinstance(summary, dict):
        raise ValueError("Invalid summary payload")

    db_block = summary.get("bs16_dense_baselines")
    loo_block = summary.get("bs16_loo_symmetry")
    if not isinstance(db_block, dict) or not db_block.get("present"):
        raise ValueError("Missing bs16_dense_baselines block in summary.json")
    if not isinstance(loo_block, dict) or not loo_block.get("present"):
        raise ValueError("Missing bs16_loo_symmetry block in summary.json")

    db_rows = list(db_block["rows"])
    loo_rows = list(loo_block["rows"])

    dense_panels: dict[str, list[dict[str, object]]] = {}
    for scope_key in ("SCM_Q1_Q4", "Q1_Q5"):
        panel_curves: list[dict[str, object]] = []
        for variant, short_name, include_bs64, color, marker in DENSE_CURVE_SPECS:
            match = next(
                (r for r in db_rows if r["scope"] == scope_key and r["variant"] == variant),
                None,
            )
            if match is None:
                raise ValueError(f"Missing dense baseline row for scope={scope_key}, variant={variant}")
            if not match.get("complete_4density_bs16"):
                raise ValueError(f"Incomplete 4-density bs=16 curve for ({scope_key}, {variant})")
            bs16_means = [float(match["bs16_mae"][d]["mean_m"]) for d in DENSITIES]
            bs16_sds = [float(match["bs16_mae"][d]["sd_m"]) for d in DENSITIES]
            bs64_means: list[float] | None = None
            bs64_sds: list[float] | None = None
            if include_bs64:
                if not match.get("complete_4density_bs64"):
                    raise ValueError(f"Incomplete 4-density bs=64 curve for ({scope_key}, {variant})")
                bs64_means = [float(match["bs64_mae"][d]["mean_m"]) for d in DENSITIES]
                bs64_sds = [float(match["bs64_mae"][d]["sd_m"]) for d in DENSITIES]
            panel_curves.append(
                {
                    "variant": variant,
                    "short_name": short_name,
                    "include_bs64": include_bs64,
                    "color": color,
                    "marker": marker,
                    "bs16_means_m": bs16_means,
                    "bs16_sds_m": bs16_sds,
                    "bs64_means_m": bs64_means,
                    "bs64_sds_m": bs64_sds,
                }
            )
        dense_panels[scope_key] = panel_curves

    loo_panels: dict[str, dict[str, object]] = {}
    for ratio in ("100%", "12.5%"):
        full_row = next(
            (
                r
                for r in loo_rows
                if r["scope"] == "SCM_Q1_Q4"
                and r["nominal_ratio"] == ratio
                and r["variant"] == "complex_BridgeProtoNet"
            ),
            None,
        )
        if full_row is None:
            raise ValueError(f"Missing Full LOO anchor for SCM_Q1_Q4 @ {ratio}")
        full_bs16_m = float(full_row["mae_bs16"]["mean_m"])
        full_bs64_m = float(full_row["mae_bs64"]["mean_m"])
        bars: list[dict[str, object]] = []
        for variant, label in LOO_VARIANT_SPECS:
            row = next(
                (
                    r
                    for r in loo_rows
                    if r["scope"] == "SCM_Q1_Q4" and r["nominal_ratio"] == ratio and r["variant"] == variant
                ),
                None,
            )
            if row is None:
                raise ValueError(f"Missing LOO row for SCM_Q1_Q4 @ {ratio}, variant={variant}")
            bars.append(
                {
                    "variant": variant,
                    "label": label,
                    "mae_bs16_m": float(row["mae_bs16"]["mean_m"]),
                    "delta_bs16_m": float(row["delta_vs_full_bs16"]["mean_m"]),
                    "mae_bs64_m": float(row["mae_bs64"]["mean_m"]),
                    "delta_bs64_m": float(row["delta_vs_full_bs64"]["mean_m"]),
                }
            )
        loo_panels[ratio] = {
            "ratio": ratio,
            "full_bs16_m": full_bs16_m,
            "full_bs64_m": full_bs64_m,
            "legend_title": f"Full: {full_bs16_m:.2f} m (bs=16) / {full_bs64_m:.2f} m (bs=64)",
            "bars": bars,
        }

    return {
        "densities": list(DENSITIES),
        "dense_scm_q1_q4": dense_panels["SCM_Q1_Q4"],
        "dense_all_q1_q5": dense_panels["Q1_Q5"],
        "loo_100pct": loo_panels["100%"],
        "loo_12p5pct": loo_panels["12.5%"],
    }


def prepare_figure2_data(inputs: dict[str, object]) -> dict[str, object]:
    """Prepare 25% BatchRenorm x BatchSize 2x2 interaction, cross-quadrant I bars, and Q4 BN vs BR decomposition."""
    summary = inputs["summary"]
    a3_rows = inputs["analysis_3"]
    if not isinstance(summary, dict) or not isinstance(a3_rows, list):
        raise ValueError("Invalid inputs for Figure 2")

    ren_block = summary.get("renorm_factorial")
    if not isinstance(ren_block, dict) or not ren_block.get("complete_2x2_present"):
        raise ValueError("Incomplete or missing renorm_factorial block in summary.json")
    ren_rows = list(ren_block["rows"])

    def _find_ren(scope: str, ratio: str) -> dict[str, object]:
        row = next((r for r in ren_rows if r["scope"] == scope and r["nominal_ratio"] == ratio), None)
        if row is None or not row.get("complete_2x2"):
            raise ValueError(f"Missing complete 2x2 renorm_factorial row for ({scope}, {ratio})")
        return row

    q4_25 = _find_ren("Q4", "25%")
    scm_25 = _find_ren("SCM_Q1_Q4", "25%")

    panel_a = {
        "q4_full_m": [float(q4_25["renorm_bs64"]["mae"]["mean_m"]), float(q4_25["renorm_bs16"]["mae"]["mean_m"])],
        "q4_bn_m": [float(q4_25["batchnorm_bs64"]["mae"]["mean_m"]), float(q4_25["batchnorm_bs16"]["mae"]["mean_m"])],
        "q4_bridge_a_m": [float(q4_25["bridge_a_bs64"]["mae"]["mean_m"]), float(q4_25["bridge_a_bs16"]["mae"]["mean_m"])],
        "scm_full_m": [float(scm_25["renorm_bs64"]["mae"]["mean_m"]), float(scm_25["renorm_bs16"]["mae"]["mean_m"])],
        "scm_bn_m": [float(scm_25["batchnorm_bs64"]["mae"]["mean_m"]), float(scm_25["batchnorm_bs16"]["mae"]["mean_m"])],
        "scm_bridge_a_m": [float(scm_25["bridge_a_bs64"]["mae"]["mean_m"]), float(scm_25["bridge_a_bs16"]["mae"]["mean_m"])],
        "q4_renorm_at_16_m": float(q4_25["effect_mae_renorm_at_bs16"]["mean_m"]),
        "q4_interaction_I_m": float(q4_25["interaction_I_mae"]["mean_m"]),
    }

    scope_specs = (
        ("Q1", "Q1"),
        ("Q2", "Q2"),
        ("Q3", "Q3"),
        ("Q4", "Q4"),
        ("Q5", "Q5"),
        ("SCM_Q1_Q4", "Q1-Q4"),
        ("Q1_Q5", "Q1-Q5"),
    )
    panel_b_rows: list[dict[str, object]] = []
    for scope_key, display_lbl in scope_specs:
        r25 = _find_ren(scope_key, "25%")
        r125 = _find_ren(scope_key, "12.5%")
        panel_b_rows.append(
            {
                "scope": scope_key,
                "label": display_lbl,
                "ren25_m": float(r25["effect_mae_renorm_at_bs16"]["mean_m"]),
                "int25_m": float(r25["interaction_I_mae"]["mean_m"]),
                "ren125_m": float(r125["effect_mae_renorm_at_bs16"]["mean_m"]),
                "int125_m": float(r125["interaction_I_mae"]["mean_m"]),
            }
        )

    # Panel (c): Q4 dual-branch decomposition including explicit 25% BN (wo_batch_renorm) vs BR (Full)
    q4_branch_specs = (
        ("100%", "16", "Full", "100% Full\nbs=16"),
        ("25%", "64", "wo_batch_renorm", "25% BN\nbs=64"),
        ("25%", "16", "wo_batch_renorm", "25% BN\nbs=16"),
        ("25%", "64", "Full", "25% BR\nbs=64"),
        ("25%", "16", "Full", "25% BR\nbs=16"),
        ("12.5%", "16", "Full", "12.5% Full\nbs=16"),
    )
    panel_c_groups: list[dict[str, object]] = []
    for density, bs_str, variant, x_label in q4_branch_specs:
        row = next(
            (
                r
                for r in a3_rows
                if r["quadrant"] == "Q4"
                and r["regime_type"] == "overall"
                and r["density"] == density
                and r["batch_size"] == bs_str
                and r["variant"] == variant
            ),
            None,
        )
        if row is None:
            raise ValueError(f"Missing Q4 overall row in analysis_3 for ({density}, bs={bs_str}, {variant})")
        panel_c_groups.append(
            {
                "density": density,
                "batch_size": int(bs_str),
                "variant": variant,
                "label": x_label,
                "proto_mae_m": float(row["proto_abs_err_km_mean"]) * 1000.0,
                "blend_mae_m": float(row["mae_km_mean"]) * 1000.0,
                "ld_mae_m": float(row["ld_abs_err_km_mean"]) * 1000.0,
                "w_ld": float(row["w_ld_mean"]),
            }
        )

    return {
        "panel_a": panel_a,
        "panel_b": panel_b_rows,
        "panel_c": panel_c_groups,
    }


def prepare_figure3_data(inputs: dict[str, object]) -> dict[str, object]:
    """Prepare RadialClean range-bin contrasts, Q4 mismatch scatter/fallback, attention concentration, and balanced bs=16 striation scales."""
    diag_dir = inputs["diag_dir"]
    run_diag = inputs["run_diagnostics"]
    a1_rows = inputs["analysis_1"]
    a2_rows = inputs["analysis_2"]
    a4_rows = inputs["analysis_4"]
    if not isinstance(diag_dir, Path):
        raise ValueError("Invalid diag_dir")

    # Panel (a): Range-bin paired contrasts (Full - w/o RadialClean) and within-100m kernel penalty (pen)
    range_bins = (("[0,1)", "Near [0,1) km"), ("[1,2)", "Mid [1,2) km"), ("[2,3]", "Far [2,3] km"))
    series_specs = (
        ("Q1", "100%", "64", "Q1@100% bs=64", COLOR_BLUE),
        ("Q4", "12.5%", "64", "Q4@12.5% bs=64", COLOR_VERMILION),
        ("Q4", "12.5%", "16", "Q4@12.5% bs=16", COLOR_AMBER),
    )
    panel_a_series: list[dict[str, object]] = []
    for quad, den, bs_str, label, color in series_specs:
        deltas_m: list[float] = []
        pens_100m: list[float] = []
        pens_nearest: list[float] = []
        e_diffs: list[float] = []
        e_diff_sds: list[float] = []
        pen_100m_sds: list[float] = []
        for bin_key, _ in range_bins:
            row = next(
                (
                    r
                    for r in a1_rows
                    if r["quadrant"] == quad
                    and r["density"] == den
                    and r["batch_size"] == bs_str
                    and r["slice_type"] == "range_bin"
                    and r["slice_value"] == bin_key
                ),
                None,
            )
            if row is None:
                raise ValueError(f"Missing analysis_1 range_bin row for ({quad}, {den}, bs={bs_str}, {bin_key})")
            deltas_m.append(float(row["delta_mae_km_mean"]) * 1000.0)
            pens_100m.append(float(row["full_rad_penalty_within_100m_mean"]))
            pens_nearest.append(float(row["full_rad_penalty_nearest_mean"]))
            e_diffs.append(float(row["full_nearest_e_diff_mean"]))
            e_diff_sds.append(float(row["full_nearest_e_diff_sd"]))
            pen_100m_sds.append(float(row["full_rad_penalty_within_100m_sd"]))
        panel_a_series.append(
            {
                "quadrant": quad,
                "density": den,
                "batch_size": int(bs_str),
                "label": label,
                "color": color,
                "deltas_m": deltas_m,
                "pens_within_100m": pens_100m,
                "pens_nearest": pens_nearest,
                "e_diffs": e_diffs,
                "e_diff_sds": e_diff_sds,
                "pen_within_100m_sds": pen_100m_sds,
            }
        )

    # Panel (b): Optional per_sample scatter for Q4@12.5% (Full vs w/o RadialClean) + range-bin fallback
    per_sample_dir = diag_dir / "per_sample"
    scatter_payload: dict[str, object] | None = None
    if per_sample_dir.is_dir():
        for pref_bs in ("64", "16"):
            full_candidates = sorted(
                (
                    r
                    for r in run_diag
                    if r["quadrant"] == "Q4"
                    and r["density"] == "12.5%"
                    and r["batch_size"] == pref_bs
                    and r["variant"] == "Full"
                    and (per_sample_dir / f"{r['run_id']}_samples.csv").is_file()
                ),
                key=lambda r: int(r["seed"]),
            )
            worc_by_seed = {
                int(r["seed"]): r
                for r in run_diag
                if r["quadrant"] == "Q4"
                and r["density"] == "12.5%"
                and r["batch_size"] == pref_bs
                and r["variant"] == "wo_radial_clean"
                and (per_sample_dir / f"{r['run_id']}_samples.csv").is_file()
            }
            paired_full = next((r for r in full_candidates if int(r["seed"]) in worc_by_seed), None)
            if paired_full is not None:
                seed_val = int(paired_full["seed"])
                paired_worc = worc_by_seed[seed_val]
                s_full = _read_csv_rows(per_sample_dir / f"{paired_full['run_id']}_samples.csv")
                s_worc = _read_csv_rows(per_sample_dir / f"{paired_worc['run_id']}_samples.csv")
                if len(s_full) == len(s_worc) and s_full:
                    scatter_payload = {
                        "batch_size": int(pref_bs),
                        "seed": seed_val,
                        "full_run_id": paired_full["run_id"],
                        "wo_rc_run_id": paired_worc["run_id"],
                        "target_km": [float(r["target_km"]) for r in s_full],
                        "nearest_e_diff": [float(r["nearest_true_range_e_diff"]) for r in s_full],
                        "delta_abs_err_m": [
                            (float(rf["abs_err_km"]) - float(rw["abs_err_km"])) * 1000.0
                            for rf, rw in zip(s_full, s_worc)
                        ],
                    }
                    break

    # Panel (c): Attention concentration (optional weights/*.npz top-k curves + analysis_4 summary/hull callout)
    def _find_a4(quad: str, den: str, bs_str: str, variant: str, ztype: str, zval: str) -> dict[str, str]:
        row = next(
            (
                r
                for r in a4_rows
                if r["quadrant"] == quad
                and r["density"] == den
                and r["batch_size"] == bs_str
                and r["variant"] == variant
                and r["zone_type"] == ztype
                and r["zone_value"] == zval
            ),
            None,
        )
        if row is None:
            raise ValueError(f"Missing analysis_4 row for ({quad}, {den}, bs={bs_str}, {variant}, {ztype}={zval})")
        return row

    q4_density_progression: list[dict[str, object]] = []
    max_hull_outside_m = 0.0
    for den in DENSITIES:
        ov = _find_a4("Q4", den, "16", "Full", "overall", "all")
        far = _find_a4("Q4", den, "16", "Full", "range_zone", "far")
        hull_out_m = max(
            float(ov["support_hull_outside_dist_km_mean"]) * 1000.0,
            float(far["support_hull_outside_dist_km_mean"]) * 1000.0,
        )
        max_hull_outside_m = max(max_hull_outside_m, hull_out_m)
        q4_density_progression.append(
            {
                "density": den,
                "support_count": float(ov["support_valid_count_mean"]),
                "top5_pct": float(ov["top5_weight_sum_mean"]) * 100.0,
                "within_100m_pct": float(ov["within_100m_weight_mean"]) * 100.0,
                "overall_inward_pull_m": float(ov["inward_pull_km_mean"]) * 1000.0,
                "far_inward_pull_m": float(far["inward_pull_km_mean"]) * 1000.0,
                "far_within_100m_pct": float(far["within_100m_weight_mean"]) * 100.0,
                "hull_outside_m": hull_out_m,
            }
        )

    weights_dir = diag_dir / "weights"
    topk_curves: list[dict[str, object]] = []
    if weights_dir.is_dir():
        curve_candidates = (
            ("Q1", "100%", "Full", "Q1@100% Full", COLOR_BLUE, "-"),
            ("Q4", "100%", "Full", "Q4@100% Full", COLOR_SKY, "-"),
            ("Q4", "12.5%", "Full", "Q4@12.5% Full", COLOR_VERMILION, "-"),
            ("Q4", "12.5%", "wo_radial_clean", "Q4@12.5% w/o RadialClean", COLOR_TEAL, "--"),
        )
        # Prefer uniform bs=16 when all 4 representative weights exist, else bs=64
        chosen_bs: str | None = None
        for cand_bs in ("16", "64"):
            ok = all(
                any(
                    r["quadrant"] == q
                    and r["density"] == den
                    and r["batch_size"] == cand_bs
                    and r["variant"] == var
                    and (weights_dir / f"{r['run_id']}_weights.npz").is_file()
                    for r in run_diag
                )
                for q, den, var, _, _, _ in curve_candidates
            )
            if ok:
                chosen_bs = cand_bs
                break
        if chosen_bs is not None:
            for q, den, var, base_lbl, color, ls in curve_candidates:
                matched_run = sorted(
                    (
                        r
                        for r in run_diag
                        if r["quadrant"] == q
                        and r["density"] == den
                        and r["batch_size"] == chosen_bs
                        and r["variant"] == var
                        and (weights_dir / f"{r['run_id']}_weights.npz").is_file()
                    ),
                    key=lambda r: int(r["seed"]),
                )[0]
                n_q, n_sup, flat_w = _read_npz_float2d_stdlib(weights_dir / f"{matched_run['run_id']}_weights.npz")
                max_k = min(20, n_sup)
                cum_sums = [0.0] * max_k
                for qi in range(n_q):
                    top_vals = sorted(flat_w[qi * n_sup : (qi + 1) * n_sup], reverse=True)[:max_k]
                    running = 0.0
                    for ki, w_val in enumerate(top_vals):
                        running += float(w_val)
                        cum_sums[ki] += running
                far_row = _find_a4(q, den, chosen_bs, var, "range_zone", "far")
                far_w100 = float(far_row["within_100m_weight_mean"]) * 100.0
                topk_curves.append(
                    {
                        "label": f"{base_lbl} (N={n_sup}, far w100={far_w100:.1f}%)",
                        "batch_size": int(chosen_bs),
                        "seed": int(matched_run["seed"]),
                        "n_support": n_sup,
                        "ks": list(range(1, max_k + 1)),
                        "cum_mass_pct": [100.0 * c / n_q for c in cum_sums],
                        "color": color,
                        "linestyle": ls,
                    }
                )

    hull_display_m = 0.0 if max_hull_outside_m < 0.05 else max_hull_outside_m
    far_inward_100 = float(q4_density_progression[0]["far_inward_pull_m"])
    far_inward_125 = float(q4_density_progression[-1]["far_inward_pull_m"])
    hull_callout = (
        f"Pure NW readout y_nw strictly convex-hull bounded\n"
        f"(outside-hull dist = {hull_display_m:.2f} m); Q4 far-zone\n"
        f"inward_pull: {far_inward_100:.1f} m (100%) -> {far_inward_125:.1f} m (12.5%)"
    )

    # Panel (d): Strictly balanced bs=16 (n=24 runs = 8 cells x 3 seeds per physical stratum)
    a2_bs16_cells = [
        r
        for r in a2_rows
        if r["group_level"] == "cell" and r["batch_size"] == "16" and r["variant"] == "Full"
    ]
    striation_strata: list[dict[str, object]] = []
    for bw, win, mth in STRIATION_STRATA_ORDER:
        cells = [
            r
            for r in a2_bs16_cells
            if r["bandwidth"] == bw and r["window"] == win and r["method"] == mth
        ]
        if len(cells) != 8:
            raise ValueError(
                f"Expected 8 cells (2 dirs x 4 densities) at bs=16 for ({bw}, {win}, {mth}), got {len(cells)}"
            )
        n_runs = sum(int(r["n_runs"]) for r in cells)
        if n_runs != 24:
            raise ValueError(f"Expected balanced n=24 runs at bs=16 for ({bw}, {win}, {mth}), got {n_runs}")
        str_nw_mae_m = math.fsum(float(r["str_nw_abs_err_km_mean"]) * int(r["n_runs"]) for r in cells) / n_runs * 1000.0
        full_mae_m = math.fsum(float(r["mae_km_mean"]) * int(r["n_runs"]) for r in cells) / n_runs * 1000.0
        dir_nw_mae_m = math.fsum(float(r["convex_hull_abs_err_km_mean"]) * int(r["n_runs"]) for r in cells) / n_runs * 1000.0
        striation_strata.append(
            {
                "bandwidth": bw,
                "window": win,
                "method": mth,
                "short_label": f"{bw} {win}\n{mth}",
                "flat_label": f"{bw} {win} {mth}",
                "n_runs": n_runs,
                "str_nw_mae_m": str_nw_mae_m,
                "full_mae_m": full_mae_m,
                "dir_nw_mae_m": dir_nw_mae_m,
                "str_advantage_vs_full_m": str_nw_mae_m - full_mae_m,
            }
        )

    return {
        "range_bin_labels": [lbl for _, lbl in range_bins],
        "panel_a": panel_a_series,
        "panel_b_scatter": scatter_payload,
        "panel_c_topk": topk_curves,
        "panel_c_xticks": [1, 5, 10, 15, 20],
        "panel_c_density_fallback": q4_density_progression,
        "panel_c_callout": hull_callout,
        "panel_d_strata": striation_strata,
    }


def prepare_figure4_data(inputs: dict[str, object]) -> dict[str, object]:
    """Prepare f64 SCM vs f64 RBD s9 - s1 contrasts (same-leg pooled + cross-leg exact), stem coherence, and gate gain."""
    a5_rows = inputs["analysis_5"]
    run_diag = inputs["run_diagnostics"]
    if not isinstance(a5_rows, list) or not isinstance(run_diag, list):
        raise ValueError("Invalid analysis_5 or run_diagnostics rows")

    f64_bs16 = [r for r in a5_rows if r["bandwidth"] == "f64" and r["batch_size"] == "16"]
    rd_f64_bs16_full = [
        r
        for r in run_diag
        if r.get("bandwidth") == "f64" and r.get("batch_size") == "16" and r.get("variant") == "Full"
    ]

    # Map the 4 density tiers in same_cell_rho_bin (equal-weight pooling 'before' and 'after' per seed, ddof=1 across seeds)
    same_leg_bins = (
        ("exact_1.0", 1, "100%\n(d_rho=0)"),
        ("mid_(0.45,1.0)", 2, "50%\n(same-leg)"),
        ("low_(0,0.45]", 4, "25%\n(same-leg)"),
        ("exact_0.0", 8, "12.5%\n(d_rho=0)"),
    )
    same_leg_by_method: dict[str, dict[str, list[float]]] = {}
    coherence_by_method: dict[str, dict[str, float]] = {}

    for mth in ("SCM", "RBD"):
        d_mae_means: list[float] = []
        d_mae_sds: list[float] = []
        d_gate_means: list[float] = []
        d_gate_sds: list[float] = []
        for rho_bin, stride_val, _ in same_leg_bins:
            legs = [
                r
                for r in f64_bs16
                if r["match_mode"] == "same_cell_rho_bin"
                and r["method"] == mth
                and r["rho_bin"] == rho_bin
            ]
            if len(legs) != 2:
                raise ValueError(f"Expected 2 directions for same_cell_rho_bin ({mth}, {rho_bin}), got {len(legs)}")
            # Pair by seed across equal-weighted (before, after) legs when run_diagnostics is complete
            rd_stride = [r for r in rd_f64_bs16_full if r["method"] == mth and int(r["stride"]) == stride_val]
            seeds = sorted({int(r["seed"]) for r in rd_stride})
            seed_d_mae: list[float] = []
            seed_d_gate: list[float] = []
            for sd_id in seeds:
                s1_pair = [r for r in rd_stride if int(r["seed"]) == sd_id and r["window"] == "s1"]
                s9_pair = [r for r in rd_stride if int(r["seed"]) == sd_id and r["window"] == "s9"]
                if len(s1_pair) == 2 and len(s9_pair) == 2:
                    m_s1 = math.fsum(float(x["mae_km"]) * 1000.0 for x in s1_pair) / 2.0
                    m_s9 = math.fsum(float(x["mae_km"]) * 1000.0 for x in s9_pair) / 2.0
                    g_s1 = math.fsum(float(x["ld_gate_sigmoid"]) for x in s1_pair) / 2.0
                    g_s9 = math.fsum(float(x["ld_gate_sigmoid"]) for x in s9_pair) / 2.0
                    seed_d_mae.append(m_s9 - m_s1)
                    seed_d_gate.append(g_s9 - g_s1)
            if len(seed_d_mae) >= 2:
                mean_d_mae, sd_d_mae = _mean_and_sd(seed_d_mae)
                mean_d_gate, sd_d_gate = _mean_and_sd(seed_d_gate)
            else:
                total_w = sum(int(r["n_paired_seeds"]) for r in legs)
                mean_d_mae = (
                    math.fsum(float(r["delta_abs_err_km_s9_minus_s1_mean"]) * 1000.0 * int(r["n_paired_seeds"]) for r in legs)
                    / total_w
                )
                sd_d_mae = math.fsum(float(r["delta_abs_err_km_s9_minus_s1_sd"]) * 1000.0 for r in legs) / len(legs)
                mean_d_gate = (
                    math.fsum(float(r["delta_ld_gate_sigmoid_s9_minus_s1_mean"]) * int(r["n_paired_seeds"]) for r in legs)
                    / total_w
                )
                sd_d_gate = math.fsum(float(r["delta_ld_gate_sigmoid_s9_minus_s1_sd"]) for r in legs) / len(legs)
            d_mae_means.append(mean_d_mae)
            d_mae_sds.append(sd_d_mae)
            d_gate_means.append(mean_d_gate)
            d_gate_sds.append(sd_d_gate)

        same_leg_by_method[mth] = {
            "delta_mae_m": d_mae_means,
            "delta_mae_sd_m": d_mae_sds,
            "delta_gate_sigmoid": d_gate_means,
            "delta_gate_sigmoid_sd": d_gate_sds,
            "delta_gate_labels": [format_signed_no_neg_zero(v, decimals=3) for v in d_gate_means],
        }

        # Deterministic stem input coherence shifts on identical test sets (exact_1.0 legs: before + after)
        coh_legs = [
            r
            for r in f64_bs16
            if r["match_mode"] == "same_cell_rho_bin"
            and r["method"] == mth
            and r["rho_bin"] == "exact_1.0"
        ]
        fcoh_vals = [float(r["delta_freq_coh_s9_minus_s1_mean"]) for r in coh_legs]
        scoh_vals = [float(r["delta_spatial_coh_s9_minus_s1_mean"]) for r in coh_legs]
        fcoh_mean, fcoh_sd = _mean_and_sd(fcoh_vals)
        scoh_mean, scoh_sd = _mean_and_sd(scoh_vals)
        coherence_by_method[mth] = {
            "delta_freq_coh": fcoh_mean,
            "delta_freq_coh_sd": fcoh_sd,
            "delta_spatial_coh": scoh_mean,
            "delta_spatial_coh_sd": scoh_sd,
        }

    # Cross-leg exact rho_sup in {0.6907 (x_index=1), 0.2924 (x_index=2)}
    cross_leg_specs = (
        ("exact_0.6907", 1, 0.6907),
        ("exact_0.2924", 2, 0.2924),
    )
    cross_leg_by_method: dict[str, list[dict[str, float | int | str]]] = {"SCM": [], "RBD": []}
    for mth in ("SCM", "RBD"):
        for rho_bin, x_idx, rho_val in cross_leg_specs:
            row = next(
                (
                    r
                    for r in f64_bs16
                    if r["match_mode"] == "pooled_exact_rho"
                    and r["method"] == mth
                    and r["rho_bin"] == rho_bin
                ),
                None,
            )
            if row is None:
                raise ValueError(f"Missing pooled_exact_rho row for ({mth}, {rho_bin})")
            cross_leg_by_method[mth].append(
                {
                    "rho_bin": rho_bin,
                    "rho_sup": rho_val,
                    "x_index": x_idx,
                    "delta_mae_m": float(row["delta_abs_err_km_s9_minus_s1_mean"]) * 1000.0,
                    "delta_mae_sd_m": float(row["delta_abs_err_km_s9_minus_s1_sd"]) * 1000.0,
                }
            )

    return {
        "x_labels_panel_a": [lbl for _, _, lbl in same_leg_bins],
        "x_labels_panel_c": ["100%\n(d_rho=0)", "50%\n(active)", "25%\n(active)", "12.5%\n(d_rho=0, w=0)"],
        "same_leg": same_leg_by_method,
        "cross_leg_exact": cross_leg_by_method,
        "coherence": coherence_by_method,
    }


def _style_axes(ax: object, *, grid_axis: str = "both") -> None:
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.38)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _render_figure1(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt

    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(
        2,
        2,
        figsize=(16.5, 11.4),
        gridspec_kw={"hspace": 0.34, "wspace": 0.24},
    )
    fig.subplots_adjust(top=0.81)

    x_vals = [0, 1, 2, 3]
    densities = fig_data["densities"]

    for ax, curves, panel_title in (
        (ax_a, fig_data["dense_scm_q1_q4"], "(a) Unified SCM Q1-Q4: 4-Density Degradation (bs=16 vs bs=64)"),
        (ax_b, fig_data["dense_all_q1_q5"], "(b) All Five Quadrants Q1-Q5: 4-Density Degradation (bs=16 vs bs=64)"),
    ):
        all_pts: list[float] = []
        for c in curves:
            color = str(c["color"])
            marker = str(c["marker"])
            bs16 = list(c["bs16_means_m"])
            all_pts.extend(bs16)
            ax.plot(
                x_vals,
                bs16,
                color=color,
                linestyle="-",
                marker=marker,
                markersize=6.2,
                linewidth=2.3,
                zorder=3,
            )
            if c["include_bs64"] and c["bs64_means_m"] is not None:
                bs64 = list(c["bs64_means_m"])
                all_pts.extend(bs64)
                ax.plot(
                    x_vals,
                    bs64,
                    color=color,
                    linestyle="--",
                    marker=marker,
                    markerfacecolor="white",
                    markeredgewidth=1.8,
                    markersize=6.2,
                    linewidth=1.9,
                    zorder=2,
                )
        ymin, ymax = min(all_pts), max(all_pts)
        ax.set_ylim(ymin - 6.0, ymax + 11.0)
        ax.set_xticks(x_vals)
        ax.set_xticklabels(densities, fontsize=9.5)
        ax.set_xlabel("Training Sampling Density", fontsize=9.8)
        ax.set_ylabel("Held-out Test MAE (m)", fontsize=9.8)
        ax.set_title(panel_title, fontsize=10.8, fontweight="bold", pad=8)
        _style_axes(ax)

    legend_handles: list[Line2D] = []
    for c in fig_data["dense_scm_q1_q4"]:
        color = str(c["color"])
        marker = str(c["marker"])
        short_name = str(c["short_name"])
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linestyle="-",
                marker=marker,
                markersize=6.0,
                lw=2.2,
                label=f"{short_name} (bs=16, solid)",
            )
        )
        if c["include_bs64"]:
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linestyle="--",
                    marker=marker,
                    markerfacecolor="white",
                    markeredgewidth=1.7,
                    markersize=6.0,
                    lw=1.9,
                    label=f"{short_name} (bs=64, dashed)",
                )
            )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=5,
        fontsize=8.5,
        frameon=True,
        title="6 Architectures at bs=16 (solid) + 3 Reference Curves with bs=64 (dashed)",
        title_fontsize=8.8,
    )

    for ax, loo_data, panel_title, xlim in (
        (
            ax_c,
            fig_data["loo_100pct"],
            "(c) SCM Q1-Q4 @ 100%: LOO Delta MAE vs Respective Full",
            (-7.0, 16.8),
        ),
        (
            ax_d,
            fig_data["loo_12p5pct"],
            "(d) SCM Q1-Q4 @ 12.5%: LOO Delta MAE vs Respective Full",
            (-7.4, 11.2),
        ),
    ):
        bars = list(loo_data["bars"])
        y_pos = list(range(len(bars)))
        d16 = [float(b["delta_bs16_m"]) for b in bars]
        d64 = [float(b["delta_bs64_m"]) for b in bars]
        full16 = float(loo_data["full_bs16_m"])
        full64 = float(loo_data["full_bs64_m"])

        ax.barh(
            [y - 0.18 for y in y_pos],
            d16,
            height=0.35,
            color=COLOR_BLUE,
            label=f"bs=16 (Full = {full16:.2f} m)",
        )
        ax.barh(
            [y + 0.18 for y in y_pos],
            d64,
            height=0.35,
            color=COLOR_AMBER,
            label=f"bs=64 (Full = {full64:.2f} m)",
        )
        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([str(b["label"]) for b in bars], fontsize=9.2)
        ax.invert_yaxis()
        ax.set_xlim(*xlim)
        ax.set_xlabel("Delta MAE vs Respective Full Model (m)", fontsize=9.8)
        ax.set_title(panel_title, fontsize=10.8, fontweight="bold", pad=8)
        _style_axes(ax, grid_axis="x")

        pad_x = 0.015 * (xlim[1] - xlim[0])
        for idx, b in enumerate(bars):
            for offset_y, d_val, mae_val, fw, txt_col in (
                (-0.18, float(b["delta_bs16_m"]), float(b["mae_bs16_m"]), "bold", "#111111"),
                (0.18, float(b["delta_bs64_m"]), float(b["mae_bs64_m"]), "normal", "#444444"),
            ):
                txt = f"{d_val:+.2f} ({mae_val:.1f})"
                if d_val >= 0.0:
                    ax.text(d_val + pad_x, idx + offset_y, txt, va="center", ha="left", fontsize=8.3, fontweight=fw, color=txt_col)
                else:
                    ax.text(d_val - pad_x, idx + offset_y, txt, va="center", ha="right", fontsize=8.3, fontweight=fw, color=txt_col)

        ax.legend(
            loc="upper right",
            fontsize=8.2,
            frameon=True,
            title=str(loo_data["legend_title"]),
            title_fontsize=8.2,
        )

    fig.suptitle(
        "Topic 08 Supplemental Matrix: Complete bs=16 Dense Baselines and Orthogonal LOO Symmetry",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure2(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    import matplotlib.pyplot as plt

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1,
        3,
        figsize=(18.5, 6.5),
        gridspec_kw={"width_ratios": [0.96, 1.12, 1.22], "wspace": 0.24},
    )
    fig.subplots_adjust(top=0.84)

    # Panel (a): 25% BatchRenorm x BatchSize 2x2 interaction
    pa = fig_data["panel_a"]
    x_2x2 = [0, 1]
    line_specs = (
        (pa["q4_full_m"], COLOR_BLUE, "-", "o", 2.5, False, "Q4: Full (BatchRenorm)"),
        (pa["q4_bn_m"], COLOR_VERMILION, "--", "s", 2.3, False, "Q4: w/o BatchRenorm (BN)"),
        (pa["q4_bridge_a_m"], COLOR_TEAL, ":", "D", 2.2, False, "Q4: Bridge A"),
        (pa["scm_full_m"], COLOR_SKY, "-", "o", 1.9, True, "SCM Q1-Q4: Full (BatchRenorm)"),
        (pa["scm_bn_m"], COLOR_AMBER, "--", "s", 1.9, True, "SCM Q1-Q4: w/o BatchRenorm (BN)"),
        (pa["scm_bridge_a_m"], "#5AAE61", ":", "D", 1.9, True, "SCM Q1-Q4: Bridge A"),
    )
    for y_pair, color, ls, marker, lw, hollow, lbl in line_specs:
        ax_a.plot(
            x_2x2,
            y_pair,
            color=color,
            linestyle=ls,
            marker=marker,
            markerfacecolor="white" if hollow else color,
            markeredgewidth=1.7,
            markersize=6.5,
            linewidth=lw,
            label=lbl,
        )
    ax_a.annotate(
        f"Q4@25%: Ren@16 = {pa['q4_renorm_at_16_m']:+.2f} m,\nI_MAE = {pa['q4_interaction_I_m']:+.2f} m",
        xy=(1.0, float(pa["q4_full_m"][1])),
        xytext=(0.02, 68.8),
        ha="left",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#0A3D62",
        arrowprops={"arrowstyle": "->", "color": COLOR_BLUE, "lw": 1.5},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#EEF6FC", "edgecolor": COLOR_BLUE, "lw": 1.0},
    )
    ax_a.set_xticks(x_2x2)
    ax_a.set_xticklabels(["bs=64\n(2-3 steps/ep)", "bs=16\n(8-10 steps/ep)"], fontsize=9.2)
    ax_a.set_xlim(-0.18, 1.20)
    ax_a.set_ylim(65.5, 105.0)
    ax_a.set_ylabel("Test MAE at 25% Density (m)", fontsize=9.8)
    ax_a.set_title("(a) 25% BatchRenorm x BatchSize 2x2", fontsize=10.8, fontweight="bold", pad=8)
    ax_a.legend(loc="upper right", fontsize=7.8, frameon=True)
    _style_axes(ax_a)

    # Panel (b): Renorm@16 & Interaction I (25% vs 12.5%) — generous ylim(-10.5, 6.2) & top legend
    pb = fig_data["panel_b"]
    x_b = list(range(len(pb)))
    w_b = 0.19
    series_b = (
        (-1.5 * w_b, [float(r["ren25_m"]) for r in pb], COLOR_TEAL, "25% Renorm@16 (BR - BN)"),
        (-0.5 * w_b, [float(r["int25_m"]) for r in pb], COLOR_PURPLE, "25% Interaction I"),
        (0.5 * w_b, [float(r["ren125_m"]) for r in pb], COLOR_BLUE, "12.5% Renorm@16 (BR - BN)"),
        (1.5 * w_b, [float(r["int125_m"]) for r in pb], COLOR_AMBER, "12.5% Interaction I"),
    )
    for dx, vals, color, lbl in series_b:
        ax_b.bar([x + dx for x in x_b], vals, width=w_b, color=color, label=lbl)
    ax_b.axhline(0.0, color="#222222", linewidth=1.0)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([str(r["label"]) for r in pb], fontsize=9.0)
    ax_b.set_ylim(-10.5, 6.2)
    ax_b.set_ylabel("Effect / Interaction Delta MAE (m)", fontsize=9.8)
    ax_b.set_title("(b) Renorm@16 & Interaction I (25% vs 12.5%)", fontsize=10.8, fontweight="bold", pad=8)
    ax_b.legend(loc="upper right", ncol=2, fontsize=7.7, frameon=True)
    _style_axes(ax_b, grid_axis="y")

    # Annotate key extremal bars cleanly outside tips without touching legend or -10.5 floor
    q4_row = next(r for r in pb if r["scope"] == "Q4")
    q3_row = next(r for r in pb if r["scope"] == "Q3")
    ax_b.text(3 - 1.5 * w_b - 0.04, float(q4_row["ren25_m"]) - 0.22, f"{float(q4_row['ren25_m']):+.2f}", ha="right", va="top", fontsize=7.9, fontweight="bold", color=COLOR_TEAL)
    ax_b.text(3 - 0.5 * w_b, float(q4_row["int25_m"]) - 0.22, f"{float(q4_row['int25_m']):+.2f}m", ha="center", va="top", fontsize=8.1, fontweight="bold", color="#8E2968")
    ax_b.text(3 + 1.5 * w_b + 0.03, float(q4_row["int125_m"]) - 0.22, f"{float(q4_row['int125_m']):+.2f}", ha="left", va="top", fontsize=7.9, fontweight="bold", color="#9A6700")
    ax_b.text(2 + 1.5 * w_b, float(q3_row["int125_m"]) + 0.18, f"{float(q3_row['int125_m']):+.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#9A6700")

    # Panel (c): Q4 Dual-Branch MAE (|y_branch - r|) & w_LD including 25% BN vs 25% BR
    pc = fig_data["panel_c"]
    x_c = list(range(len(pc)))
    w_c = 0.25
    cap_m = 158.0

    proto_vals = [float(g["proto_mae_m"]) for g in pc]
    blend_vals = [float(g["blend_mae_m"]) for g in pc]
    ld_vals = [float(g["ld_mae_m"]) for g in pc]
    ld_clipped = [min(v, cap_m) for v in ld_vals]

    ax_c.bar([x - w_c for x in x_c], proto_vals, width=w_c, color=COLOR_TEAL, label="Prototype Branch |y_proto - r|")
    ax_c.bar(x_c, blend_vals, width=w_c, color=COLOR_BLUE, label="Blended Output |r_hat - r|")
    ax_c.bar([x + w_c for x in x_c], ld_clipped, width=w_c, color=COLOR_VERMILION, label="Parametric LD |y_ld - r|")

    for idx, g in enumerate(pc):
        p_v = float(g["proto_mae_m"])
        b_v = float(g["blend_mae_m"])
        l_v = float(g["ld_mae_m"])
        w_ld = float(g["w_ld"])
        if l_v > cap_m:
            ax_c.text(idx + w_c, cap_m + 2.2, f"^{l_v:.0f}m", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9E2A00")
            ax_c.text(idx - 0.65 * w_c, max(p_v, b_v) + 3.5, f"w={w_ld:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#222222")
        elif int(g["batch_size"]) == 16 and g["density"] == "25%":
            # Highlight exact 25% BN bs=16 vs 25% BR bs=16 branch MAEs with vertical stagger when close
            b_y_off = 6.2 if abs(p_v - b_v) < 4.5 else 1.8
            ax_c.text(idx - w_c, p_v + 1.8, f"{p_v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COLOR_TEAL)
            ax_c.text(idx, b_v + b_y_off, f"{b_v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COLOR_BLUE)
            ax_c.text(idx + w_c, l_v + 1.8, f"{l_v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COLOR_VERMILION)
            badge_y = max(p_v, b_v) + 14.5 if g["variant"] == "wo_batch_renorm" else max(p_v, b_v + b_y_off, l_v) + 10.5
            badge_x = idx - 0.65 * w_c if g["variant"] == "wo_batch_renorm" else idx
            ax_c.text(badge_x, badge_y, f"w={w_ld:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#111111")
        else:
            ax_c.text(idx, max(p_v, b_v, l_v) + 2.8, f"w={w_ld:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#222222")

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([str(g["label"]) for g in pc], fontsize=8.6)
    ax_c.set_ylim(0.0, 198.0)
    ax_c.set_ylabel("Branch MAE on Q4 (m)", fontsize=9.8)
    ax_c.set_title("(c) Q4 Dual-Branch MAE (BN vs BR) & w_LD", fontsize=10.8, fontweight="bold", pad=8)
    ax_c.legend(loc="upper left", fontsize=8.0, frameon=True)
    _style_axes(ax_c, grid_axis="y")

    fig.suptitle(
        "Topic 08 Task 8.1 & 8.4: Closed 25% BatchRenorm x BatchSize Factorial and Q4 Dual-Branch Regime",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure3(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    import matplotlib.pyplot as plt

    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(
        2,
        2,
        figsize=(16.5, 11.4),
        gridspec_kw={"hspace": 0.34, "wspace": 0.25},
    )
    fig.subplots_adjust(top=0.90)

    # Panel (a): RadialClean range-bin effect & within-100m kernel penalty (pen=...)
    pa_series = fig_data["panel_a"]
    bin_labels = fig_data["range_bin_labels"]
    x_a = list(range(len(bin_labels)))
    w_a = 0.27
    placed_pos_y_by_bin: dict[int, list[float]] = {b: [] for b in x_a}
    for s_idx, s in enumerate(pa_series):
        dx = (s_idx - 1) * w_a
        deltas = list(s["deltas_m"])
        pens = list(s["pens_within_100m"])
        ax_a.bar([x + dx for x in x_a], deltas, width=w_a, color=str(s["color"]), label=str(s["label"]))
        for b_idx, (d_v, pen_v) in enumerate(zip(deltas, pens)):
            txt = f"{d_v:+.1f}m\n(pen={pen_v:.2f})"
            if d_v >= 0.0:
                y_lbl = d_v + 0.55
                for prev_y in placed_pos_y_by_bin[b_idx]:
                    if abs(y_lbl - prev_y) < 4.0:
                        y_lbl = max(y_lbl, prev_y + 4.0)
                placed_pos_y_by_bin[b_idx].append(y_lbl)
                ax_a.text(b_idx + dx, y_lbl, txt, ha="center", va="bottom", fontsize=7.4, fontweight="bold")
            else:
                ax_a.text(b_idx + dx, d_v - 0.55, txt, ha="center", va="top", fontsize=7.4, fontweight="bold")

    ax_a.axhline(0.0, color="#222222", linewidth=1.0)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(bin_labels, fontsize=9.5)
    ax_a.set_xlim(-0.56, 2.56)
    ax_a.set_ylim(-12.5, 32.5)
    ax_a.set_ylabel("MAE(Full) - MAE(w/o RadialClean) (m)", fontsize=9.6)
    ax_a.set_title("(a) RadialClean Range-Bin Effect & True-Neighbor Penalty (pen)", fontsize=10.6, fontweight="bold", pad=8)
    ax_a.legend(loc="upper left", fontsize=8.4, frameon=True)
    _style_axes(ax_a, grid_axis="y")

    # Panel (b): Per-sample Q4@12.5% cross-CPA log-energy mismatch scatter (or aggregated range-bin fallback)
    scatter_data = fig_data["panel_b_scatter"]
    if scatter_data is not None:
        sc = ax_b.scatter(
            scatter_data["target_km"],
            scatter_data["nearest_e_diff"],
            c=scatter_data["delta_abs_err_m"],
            cmap="coolwarm",
            vmin=-40.0,
            vmax=40.0,
            s=18.0,
            alpha=0.82,
            edgecolors="none",
        )
        ax_b.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
        cbar = fig.colorbar(sc, ax=ax_b, fraction=0.046, pad=0.03)
        cbar.set_label("Per-Sample d|Err| (Full - w/o RC, m)", fontsize=9.0)
        ax_b.set_xlabel("True Source Range on Q4@12.5% Test Track (km)", fontsize=9.6)
        ax_b.set_ylabel("Log-Energy Mismatch e_diff = e_q - s_e[nearest]", fontsize=9.6)
        ax_b.set_title(
            f"(b) Q4@12.5% (bs={scatter_data['batch_size']}, seed={scatter_data['seed']}) Energy Mismatch vs Far Penalty",
            fontsize=10.4,
            fontweight="bold",
            pad=8,
        )
        _style_axes(ax_b)
    else:
        # Clean range-bin fallback when per_sample CSVs are absent
        ax_b_r = ax_b.twinx()
        q4_series = [s for s in pa_series if s["quadrant"] == "Q4"]
        for idx_s, s in enumerate(q4_series):
            dx = -0.08 if idx_s == 0 else 0.08
            ax_b.errorbar(
                [x + dx for x in x_a],
                s["e_diffs"],
                yerr=s["e_diff_sds"],
                color=str(s["color"]),
                linestyle="-",
                marker="o",
                capsize=4.0,
                lw=2.0,
                label=f"{s['label']} e_diff",
            )
            ax_b_r.plot(
                [x + dx for x in x_a],
                s["pens_within_100m"],
                color=str(s["color"]),
                linestyle="--",
                marker="s",
                lw=1.8,
                label=f"{s['label']} rad_100m",
            )
        ax_b.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
        ax_b.set_xticks(x_a)
        ax_b.set_xticklabels(bin_labels, fontsize=9.4)
        ax_b.set_ylabel("Nearest Log-Energy Mismatch e_diff", fontsize=9.4)
        ax_b_r.set_ylabel("Within-100m Kernel Penalty (rad_100m)", fontsize=9.4)
        ax_b.set_title("(b) Q4@12.5% Range-Bin Energy Mismatch & Penalty (Aggregated)", fontsize=10.4, fontweight="bold", pad=8)
        h1, l1 = ax_b.get_legend_handles_labels()
        h2, l2 = ax_b_r.get_legend_handles_labels()
        ax_b.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.8, frameon=True)
        _style_axes(ax_b)
        ax_b_r.spines["top"].set_visible(False)

    # Panel (c): Support attention sharpening & inward pull (discrete integer ticks x=[1,5,10,15,20])
    topk_curves = fig_data["panel_c_topk"]
    callout_txt = str(fig_data["panel_c_callout"])
    if topk_curves:
        for c in topk_curves:
            ax_c.plot(
                c["ks"],
                c["cum_mass_pct"],
                color=str(c["color"]),
                linestyle=str(c["linestyle"]),
                marker="o",
                markersize=4.2,
                linewidth=2.1,
                label=str(c["label"]),
            )
        ax_c.set_xticks(fig_data["panel_c_xticks"])
        ax_c.set_xticklabels([str(k) for k in fig_data["panel_c_xticks"]], fontsize=9.5)
        ax_c.set_xlim(0.5, 20.5)
        ax_c.set_ylim(0.0, 114.0)
        ax_c.set_xlabel("Top-k Support Prototype Rank (Integer k)", fontsize=9.6)
        ax_c.set_ylabel("Cumulative Attention Mass (%)", fontsize=9.6)
        ax_c.set_title("(c) Support Attention Sharpening & Convex-Hull Inward Pull", fontsize=10.6, fontweight="bold", pad=8)
        # Empty upper-left zone (k <= 8, y >= 80) holds callout; empty mid-right band (k >= 9, 40 <= y <= 70) holds legend
        ax_c.text(
            0.03,
            0.96,
            callout_txt,
            transform=ax_c.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            color="#1A252F",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8F9FA", "edgecolor": "#7F8C8D", "lw": 0.9},
        )
        ax_c.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=7.6, frameon=True)
        _style_axes(ax_c)
    else:
        prog = fig_data["panel_c_density_fallback"]
        x_prog = list(range(len(prog)))
        ax_c_r = ax_c.twinx()
        ax_c.plot(
            x_prog,
            [float(p["top5_pct"]) for p in prog],
            color=COLOR_VERMILION,
            marker="o",
            lw=2.2,
            label="Top-5 Weight Sum (%)",
        )
        ax_c.plot(
            x_prog,
            [float(p["within_100m_pct"]) for p in prog],
            color=COLOR_BLUE,
            marker="s",
            lw=2.2,
            label="Within-100m Weight (%)",
        )
        ax_c_r.plot(
            x_prog,
            [float(p["far_inward_pull_m"]) for p in prog],
            color=COLOR_TEAL,
            linestyle="--",
            marker="^",
            lw=2.1,
            label="Far-Zone Inward Pull (m)",
        )
        ax_c.set_xticks(x_prog)
        ax_c.set_xticklabels([str(p["density"]) for p in prog], fontsize=9.4)
        ax_c.set_ylim(0.0, 92.0)
        ax_c_r.set_ylim(30.0, 118.0)
        ax_c.set_xlabel("Training Sampling Density (Q4 Full, bs=16)", fontsize=9.6)
        ax_c.set_ylabel("Attention Weight Share (%)", fontsize=9.5)
        ax_c_r.set_ylabel("Far-Zone Inward Pull (m)", fontsize=9.5)
        ax_c.set_title("(c) Support Attention Sharpening & Convex-Hull Inward Pull", fontsize=10.6, fontweight="bold", pad=8)
        ax_c.text(
            0.03,
            0.96,
            callout_txt,
            transform=ax_c.transAxes,
            ha="left",
            va="top",
            fontsize=7.9,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8F9FA", "edgecolor": "#7F8C8D", "lw": 0.9},
        )
        h1, l1 = ax_c.get_legend_handles_labels()
        h2, l2 = ax_c_r.get_legend_handles_labels()
        ax_c.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.8, frameon=True)
        _style_axes(ax_c)
        ax_c_r.spines["top"].set_visible(False)

    # Panel (d): Balanced bs=16 (n=24/stratum) 8 physical strata striation comparison
    strata = fig_data["panel_d_strata"]
    x_d = list(range(len(strata)))
    w_d = 0.36
    str_vals = [float(s["str_nw_mae_m"]) for s in strata]
    full_vals = [float(s["full_mae_m"]) for s in strata]

    ax_d.bar([x - 0.5 * w_d for x in x_d], str_vals, width=w_d, color=COLOR_PURPLE, label="Pure Striation NW |y_str_nw - r|")
    ax_d.bar([x + 0.5 * w_d for x in x_d], full_vals, width=w_d, color=COLOR_BLUE, label="Full Model MAE |r_hat - r|")

    for idx, (sv, fv) in enumerate(zip(str_vals, full_vals)):
        fmt_s = f"{sv:.2f}" if idx == 0 else f"{sv:.1f}"
        fmt_f = f"{fv:.2f}" if idx == 0 else f"{fv:.1f}"
        fw = "bold" if idx == 0 else "normal"
        f_y_off = 5.4 if abs(sv - fv) < 4.5 else 1.8
        ax_d.text(idx - 0.5 * w_d, sv + 1.8, fmt_s, ha="center", va="bottom", fontsize=7.4, fontweight=fw, color="#7A2858")
        ax_d.text(idx + 0.5 * w_d, fv + f_y_off, fmt_f, ha="center", va="bottom", fontsize=7.4, fontweight=fw, color="#004C78")

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([str(s["short_label"]) for s in strata], fontsize=8.6)
    ax_d.set_ylim(0.0, 178.0)
    ax_d.set_ylabel("Mean Absolute Range Error (m)", fontsize=9.6)
    ax_d.set_title("(d) Striation Kernel Across 8 Strata (Balanced bs=16, n=24/stratum)", fontsize=10.5, fontweight="bold", pad=8)
    ax_d.legend(loc="upper left", fontsize=8.3, frameon=True)
    _style_axes(ax_d, grid_axis="y")

    fig.suptitle(
        "Topic 08 Task 8.4 Mechanistic Probes: RadialClean Mismatch, Hull-Bounded Attention & Striation Scale",
        fontsize=13.2,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure4(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    import matplotlib.pyplot as plt

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1,
        3,
        figsize=(18.4, 6.4),
        gridspec_kw={"width_ratios": [1.20, 0.88, 1.08], "wspace": 0.25},
    )
    fig.subplots_adjust(top=0.84)

    # Panel (a): s9 - s1 Delta MAE for both f64 SCM and f64 RBD (Same-leg Pooled + Cross-leg Exact overlay)
    x_a = [0, 1, 2, 3]
    scm_sl = fig_data["same_leg"]["SCM"]
    rbd_sl = fig_data["same_leg"]["RBD"]
    scm_cl = fig_data["cross_leg_exact"]["SCM"]
    rbd_cl = fig_data["cross_leg_exact"]["RBD"]

    ax_a.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    ax_a.errorbar(
        x_a,
        scm_sl["delta_mae_m"],
        yerr=scm_sl["delta_mae_sd_m"],
        color=COLOR_BLUE,
        linestyle="-",
        marker="o",
        markersize=6.5,
        lw=2.3,
        capsize=3.8,
        label="f64 SCM: Same-leg Pooled (bs=16)",
    )
    ax_a.errorbar(
        x_a,
        rbd_sl["delta_mae_m"],
        yerr=rbd_sl["delta_mae_sd_m"],
        color=COLOR_VERMILION,
        linestyle="-",
        marker="s",
        markersize=6.5,
        lw=2.3,
        capsize=3.8,
        label="f64 RBD: Same-leg Pooled (bs=16)",
    )

    scm_cl_x = [int(p["x_index"]) + 0.16 for p in scm_cl]
    scm_cl_y = [float(p["delta_mae_m"]) for p in scm_cl]
    rbd_cl_x = [int(p["x_index"]) - 0.16 for p in rbd_cl]
    rbd_cl_y = [float(p["delta_mae_m"]) for p in rbd_cl]

    ax_a.scatter(
        scm_cl_x,
        scm_cl_y,
        color="white",
        edgecolors=COLOR_BLUE,
        linewidths=2.1,
        marker="D",
        s=58,
        zorder=5,
        label="f64 SCM: Cross-leg Exact rho={0.691, 0.292}",
    )
    ax_a.scatter(
        rbd_cl_x,
        rbd_cl_y,
        color="white",
        edgecolors=COLOR_VERMILION,
        linewidths=2.1,
        marker="D",
        s=58,
        zorder=5,
        label="f64 RBD: Cross-leg Exact rho={0.691, 0.292}",
    )

    for xi, (sm, ssd, rm, rsd) in enumerate(
        zip(
            scm_sl["delta_mae_m"],
            scm_sl["delta_mae_sd_m"],
            rbd_sl["delta_mae_m"],
            rbd_sl["delta_mae_sd_m"],
        )
    ):
        ax_a.text(
            xi - 0.06,
            float(sm) - float(ssd) - 2.2,
            f"{float(sm):+.1f}m",
            ha="center",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color=COLOR_BLUE,
        )
        ax_a.text(
            xi - 0.06,
            float(rm) - float(rsd) - 2.2,
            f"{float(rm):+.1f}m",
            ha="center",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color=COLOR_VERMILION,
        )

    for p in scm_cl:
        ax_a.text(int(p["x_index"]) + 0.23, float(p["delta_mae_m"]), f"{float(p['delta_mae_m']):+.1f}m", ha="left", va="center", fontsize=7.7, fontweight="bold", color="#004C78")
    for p in rbd_cl:
        ax_a.text(int(p["x_index"]) - 0.16, float(p["delta_mae_m"]) + 3.8, f"{float(p['delta_mae_m']):+.1f}m", ha="center", va="bottom", fontsize=7.7, fontweight="bold", color="#9E2A00")

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(fig_data["x_labels_panel_a"], fontsize=8.8)
    ax_a.set_xlim(-0.38, 3.48)
    ax_a.set_ylim(-74.0, 94.0)
    ax_a.set_ylabel("Window Gain Delta MAE (s9 - s1, m; <0 favors s9)", fontsize=9.5)
    ax_a.set_title("(a) f64 SCM vs RBD Window Effect (s9 - s1, bs=16)", fontsize=10.6, fontweight="bold", pad=8)
    ax_a.legend(loc="upper left", fontsize=7.7, frameon=True)
    _style_axes(ax_a)

    # Panel (b): Deterministic stem input coherence shift (s9 - s1) on identical test windows
    coh = fig_data["coherence"]
    x_b = [0, 1]
    w_b = 0.32
    scm_coh = [float(coh["SCM"]["delta_freq_coh"]), float(coh["SCM"]["delta_spatial_coh"])]
    rbd_coh = [float(coh["RBD"]["delta_freq_coh"]), float(coh["RBD"]["delta_spatial_coh"])]

    ax_b.axhline(0.0, color="#222222", linewidth=1.0)
    ax_b.bar([x - 0.5 * w_b for x in x_b], scm_coh, width=w_b, color=COLOR_BLUE, label="f64 SCM (17x1s avg)")
    ax_b.bar([x + 0.5 * w_b for x in x_b], rbd_coh, width=w_b, color=COLOR_VERMILION, label="f64 RBD (9s FFT)")

    for idx, (sv, rv) in enumerate(zip(scm_coh, rbd_coh)):
        s_lbl = format_signed_no_neg_zero(sv, decimals=3)
        r_lbl = format_signed_no_neg_zero(rv, decimals=3)
        ax_b.text(idx - 0.5 * w_b, sv + (0.006 if sv >= 0 else -0.006), s_lbl, ha="center", va="bottom" if sv >= 0 else "top", fontsize=8.2, fontweight="bold", color=COLOR_BLUE)
        ax_b.text(idx + 0.5 * w_b, rv + (0.006 if rv >= 0 else -0.006), r_lbl, ha="center", va="bottom" if rv >= 0 else "top", fontsize=8.2, fontweight="bold", color=COLOR_VERMILION)

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(["Freq Coherence\nDelta freq_coh", "Spatial Coherence\nDelta spatial_coh"], fontsize=9.0)
    ax_b.set_ylim(-0.22, 0.22)
    ax_b.set_ylabel("Stem Coherence Shift (s9 - s1)", fontsize=9.6)
    ax_b.set_title("(b) Deterministic Stem Coherence Shift (s9 - s1)", fontsize=10.6, fontweight="bold", pad=8)
    ax_b.legend(loc="upper right", fontsize=8.2, frameon=True)
    _style_axes(ax_b, grid_axis="y")

    # Panel (c): Grouped bar chart of conditional gate response gain Delta sigma(g_LD) (strictly NO lines, NO -0.000)
    x_c = [0, 1, 2, 3]
    w_c = 0.34
    scm_gate = [0.0 if abs(float(v)) < 5e-4 else float(v) for v in scm_sl["delta_gate_sigmoid"]]
    rbd_gate = [0.0 if abs(float(v)) < 5e-4 else float(v) for v in rbd_sl["delta_gate_sigmoid"]]
    scm_gate_lbls = list(scm_sl["delta_gate_labels"])
    rbd_gate_lbls = list(rbd_sl["delta_gate_labels"])

    ax_c.axhline(0.0, color="#222222", linewidth=1.0)
    ax_c.bar([x - 0.5 * w_c for x in x_c], scm_gate, width=w_c, color=COLOR_BLUE, label="f64 SCM (bs=16)")
    ax_c.bar([x + 0.5 * w_c for x in x_c], rbd_gate, width=w_c, color=COLOR_VERMILION, label="f64 RBD (bs=16)")

    for idx, (sv, slbl, rv, rlbl) in enumerate(zip(scm_gate, scm_gate_lbls, rbd_gate, rbd_gate_lbls)):
        dx_lbl = 0.56 * w_c if (sv == 0.0 and rv == 0.0) else 0.5 * w_c
        ax_c.text(idx - dx_lbl, max(0.0, sv) + 0.00055, slbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COLOR_BLUE)
        ax_c.text(idx + dx_lbl, max(0.0, rv) + 0.00055, rlbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COLOR_VERMILION)

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(fig_data["x_labels_panel_c"], fontsize=8.7)
    ax_c.set_ylim(-0.0025, 0.024)
    ax_c.set_ylabel("Conditional Gate Shift Delta sigma(g_LD) (s9 - s1)", fontsize=9.5)
    ax_c.set_title("(c) Gate Response Gain Across Regimes (Grouped Bars)", fontsize=10.6, fontweight="bold", pad=8)
    ax_c.legend(loc="upper right", fontsize=8.2, frameon=True)
    _style_axes(ax_c, grid_axis="y")

    fig.suptitle(
        "Topic 08 Task 8.4 (v): Multi-Snapshot SCM Gain vs Long-Window RBD Smearing at Controlled Support Density",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_all_figures(
    summary_dir: Path,
    output_dir: Path,
    *,
    mirror_legacy_dir: Path | None = None,
    dpi: int = 300,
) -> list[Path]:
    """Generate all four 300-DPI Topic 08 figures (plus optional legacy underscore mirror)."""
    if dpi < 72:
        raise ValueError(f"dpi must be >= 72, got {dpi}")
    inputs = load_summary_inputs(summary_dir)
    fig1_data = prepare_figure1_data(inputs)
    fig2_data = prepare_figure2_data(inputs)
    fig3_data = prepare_figure3_data(inputs)
    fig4_data = prepare_figure4_data(inputs)

    import matplotlib

    matplotlib.use("Agg")

    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        (out_dir / FIGURE_FILENAMES[0], lambda p: _render_figure1(fig1_data, p, dpi=dpi)),
        (out_dir / FIGURE_FILENAMES[1], lambda p: _render_figure2(fig2_data, p, dpi=dpi)),
        (out_dir / FIGURE_FILENAMES[2], lambda p: _render_figure3(fig3_data, p, dpi=dpi)),
        (out_dir / FIGURE_FILENAMES[3], lambda p: _render_figure4(fig4_data, p, dpi=dpi)),
    ]
    written: list[Path] = []
    with matplotlib.rc_context({"font.sans-serif": ["DejaVu Sans"], "axes.unicode_minus": False}):
        for path, render_fn in targets:
            render_fn(path)
            written.append(path)

    if mirror_legacy_dir is not None:
        legacy_dir = mirror_legacy_dir.resolve()
        legacy_dir.mkdir(parents=True, exist_ok=True)
        for src_path, legacy_name in zip(written[:4], LEGACY_FIGURE_FILENAMES):
            dst_path = legacy_dir / legacy_name
            if dst_path != src_path:
                shutil.copy2(src_path, dst_path)
            written.append(dst_path)

    return written


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=DEFAULT_SUMMARY_DIR,
        help="Audited Topic 08 summary directory (default: output/data/topic08-supplemental-summary)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for Topic 08 PNG figures (default: doc/report/figures)",
    )
    parser.add_argument(
        "--mirror-legacy-dir",
        type=Path,
        default=None,
        help="Optional directory to mirror underscore-named legacy PNGs (e.g. output/figure/topic08-supplemental-summary)",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG DPI (default: 300)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        written = generate_all_figures(
            args.summary_dir,
            args.output_dir,
            mirror_legacy_dir=args.mirror_legacy_dir,
            dpi=args.dpi,
        )
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"Generated: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
