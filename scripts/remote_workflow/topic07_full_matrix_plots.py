"""Generate the four 300-DPI Topic 07 full-matrix diagnostic figures from audited outputs.

Reads verified deliverables in ``output/data/topic07-full-matrix-summary/``
(``summary.json``, ``diagnostics.json``, ``slot_metrics.csv``) and outputs:

1. ``topic07-five-way-variance-decomposition.png``
2. ``topic07-full-matrix-degradation.png``
3. ``topic07-window-vs-bandwidth-interaction.png``
4. ``topic07-boundary-bias-and-zones.png``

Data preparation helpers are pure stdlib so importing this module or invoking
``--help`` does not load ``matplotlib``. Rendering lazy-imports ``matplotlib``
under the ``Agg`` backend.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics
import sys

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY_DIR = PROJECT / "output" / "data" / "topic07-full-matrix-summary"
DEFAULT_OUTPUT_DIR = PROJECT / "doc" / "report" / "figures"

BANDWIDTHS = ("f22", "f64")
WINDOWS = ("s1", "s9")
DIRECTIONS = ("before", "after")
METHODS = ("SCM", "RBD")
STRIDES = (1, 2, 4, 8)
STRIDE_LABELS = ["100%\n(s=1)", "50%\n(s=2)", "25%\n(s=4)", "12.5%\n(s=8)"]

COLOR_SCM = "#b2182b"
COLOR_RBD = "#2166ac"
COLOR_MAIN = "#b83241"
COLOR_INTER = "#437bb2"
COLOR_POS = "#e07b39"
COLOR_NEG = "#3ca03c"
COLOR_DEB2 = "#4c8ec2"
COLOR_BIAS2 = "#d6604d"

FIGURE_FILENAMES = (
    "topic07-five-way-variance-decomposition.png",
    "topic07-full-matrix-degradation.png",
    "topic07-window-vs-bandwidth-interaction.png",
    "topic07-boundary-bias-and-zones.png",
)


def _mean_and_sd(values: list[float]) -> tuple[float, float]:
    """Return sample mean and sample SD (ddof=1, or 0.0 when n == 1)."""
    if not values:
        raise ValueError("Cannot compute mean/SD of empty sequence")
    mean_v = math.fsum(values) / len(values)
    sd_v = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean_v, sd_v


def load_summary_inputs(summary_dir: Path) -> tuple[dict[str, object], dict[str, object], list[dict[str, object]]]:
    """Load and validate ``summary.json``, ``diagnostics.json``, and ``slot_metrics.csv``."""
    sdir = summary_dir.resolve()
    summary_path = sdir / "summary.json"
    diag_path = sdir / "diagnostics.json"
    slots_path = sdir / "slot_metrics.csv"
    for req in (summary_path, diag_path, slots_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required Topic 07 summary input: {req}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    diagnostics = json.loads(diag_path.read_text(encoding="utf-8"))
    if summary.get("status") != "PASS" or diagnostics.get("status") != "PASS":
        raise ValueError("Refusing to plot from non-PASS Topic 07 summary/diagnostics")

    slot_rows: list[dict[str, object]] = []
    float_cols = (
        "mae_m",
        "rmse_m",
        "debiased_rmse_m",
        "bias_m",
        "abs_bias_m",
        "bias_sq_m2",
        "bias_energy_share",
        "near_mae_m",
        "mid_mae_m",
        "far_mae_m",
    )
    int_cols = ("stride", "seed", "train_samples", "val_samples", "test_samples", "steps_per_epoch")
    with slots_path.open("r", encoding="utf-8", newline="") as stream:
        for raw in csv.DictReader(stream):
            row: dict[str, object] = dict(raw)
            for col in int_cols:
                row[col] = int(raw[col])
            for col in float_cols:
                row[col] = float(raw[col])
            slot_rows.append(row)
    if len(slot_rows) != 192:
        raise ValueError(f"Expected 192 rows in {slots_path}, got {len(slot_rows)}")
    return summary, diagnostics, slot_rows


def prepare_figure1_data(summary: dict[str, object]) -> dict[str, object]:
    """Prepare 5-way ANOVA bar chart (MAE) and 5-metric variance-share heatmap."""
    anova = summary["anova_five_way"]
    if not isinstance(anova, dict) or not anova.get("available"):
        raise ValueError("5-way ANOVA is not available in summary.json")
    responses = anova["responses"]
    mae_block = responses["mae_m"]
    terms = list(mae_block["terms"])

    main_terms = sorted((t for t in terms if int(t["order"]) == 1), key=lambda t: int(t["mask"]))
    inter_terms = sorted(
        (t for t in terms if int(t["order"]) >= 2),
        key=lambda t: (-float(t["variance_share_pct"]), int(t["mask"])),
    )[:8]
    selected_terms = main_terms + inter_terms

    bar_rows = []
    for t in selected_terms:
        bar_rows.append(
            {
                "term": str(t["term"]),
                "term_code": str(t["term_code"]),
                "order": int(t["order"]),
                "df": int(t["df"]),
                "label": f"{t['term_code']} ({t['term']}, df={t['df']})",
                "variance_share_pct": float(t["variance_share_pct"]),
                "partial_eta2": float(t["partial_eta2"]),
            }
        )

    metric_specs = (
        ("mae_m", "MAE"),
        ("rmse_m", "RMSE"),
        ("debiased_rmse_m", "Debiased RMSE"),
        ("abs_bias_m", "|Bias|"),
        ("bias_energy_share", "Bias^2/RMSE^2"),
    )
    heatmap_rows = [
        {"code": str(t["term_code"]), "label": str(t["term_code"]), "kind": "term", "term": str(t["term"])}
        for t in selected_terms
    ] + [
        {"code": "4way+5way", "label": "4way+5way (df=16)", "kind": "summary", "term": "higher_order_4_5_way_pooled"},
        {"code": "ERROR", "label": "ERROR (df=128)", "kind": "summary", "term": "within_cell_seed_error"},
    ]

    matrix: list[list[float]] = []
    for hr in heatmap_rows:
        row_vals: list[float] = []
        for resp_key, _ in metric_specs:
            block = responses[resp_key]
            if hr["kind"] == "term":
                match = next(t for t in block["terms"] if t["term"] == hr["term"])
            else:
                match = next(s for s in block["summary_rows"] if s["term"] == hr["term"])
            row_vals.append(float(match["variance_share_pct"]))
        matrix.append(row_vals)

    return {
        "n_observations": int(anova["n_observations"]),
        "df_total": int(anova["df_total"]),
        "bar_rows": bar_rows,
        "heatmap_row_labels": [r["label"] for r in heatmap_rows],
        "heatmap_col_labels": [lbl for _, lbl in metric_specs],
        "heatmap_matrix": matrix,
    }


def prepare_figure2_data(slot_rows: list[dict[str, object]]) -> dict[str, object]:
    """Prepare 8-panel 4x2x4x2 MAE degradation curves (mean ± 1 SD across 3 seeds)."""
    panels: list[dict[str, object]] = []
    for win in WINDOWS:
        for bw in BANDWIDTHS:
            for dr in DIRECTIONS:
                panel_rows = [r for r in slot_rows if r["window"] == win and r["bandwidth"] == bw and r["direction"] == dr]
                t100 = sorted({int(r["train_samples"]) for r in panel_rows if r["stride"] == 1})
                t125 = sorted({int(r["train_samples"]) for r in panel_rows if r["stride"] == 8})
                if len(t100) != 1 or len(t125) != 1:
                    raise ValueError(f"Inconsistent train_samples in ({bw}, {win}, {dr})")

                curves: dict[str, dict[str, object]] = {}
                for mth in METHODS:
                    m_rows = [r for r in panel_rows if r["method"] == mth]
                    cohorts = sorted({str(r["cohort"]) for r in m_rows})
                    if len(cohorts) != 1:
                        raise ValueError(f"Expected single cohort in ({bw}, {win}, {dr}, {mth}), got {cohorts}")
                    means: list[float] = []
                    sds: list[float] = []
                    for st in STRIDES:
                        vals = [float(r["mae_m"]) for r in m_rows if r["stride"] == st]
                        if len(vals) != 3:
                            raise ValueError(f"Expected 3 seeds in ({bw}, {win}, {dr}, {mth}, stride={st})")
                        m_v, sd_v = _mean_and_sd(vals)
                        means.append(m_v)
                        sds.append(sd_v)
                    curves[mth] = {
                        "cohort": cohorts[0],
                        "means": means,
                        "sds": sds,
                    }
                bw_title = "f64 (mel)" if bw == "f64" else "f22"
                win_title = "1s" if win == "s1" else "9s"
                panels.append(
                    {
                        "bandwidth": bw,
                        "window": win,
                        "direction": dr,
                        "title": f"{bw_title} | {win} ({win_title}) | {dr}\n(train {t100[0]}->{t125[0]} win)",
                        "curves": curves,
                    }
                )
    return {"panels": panels}


def prepare_figure3_data(
    slot_rows: list[dict[str, object]],
    summary: dict[str, object],
) -> dict[str, object]:
    """Prepare Panel A (8-cell-mean SD error bars) and Panels B-D (paired 95% CI contrasts)."""
    # Panel A: group into 8 cell means (2 directions x 4 strides) per (method, bandwidth, window)
    panel_a_series: list[dict[str, object]] = []
    for mth, bw, label in (
        ("SCM", "f22", "SCM f22 (s9 = 17x1s snapshot avg)"),
        ("SCM", "f64", "SCM f64 (s9 = 17x1s snapshot avg)"),
        ("RBD", "f22", "RBD f22 (s9 = 9s coherent FFT)"),
        ("RBD", "f64", "RBD f64 (s9 = 9s coherent FFT)"),
    ):
        means: list[float] = []
        sds_8cells: list[float] = []
        for win in WINDOWS:
            cell_means: list[float] = []
            for dr in DIRECTIONS:
                for st in STRIDES:
                    vals = [
                        float(r["mae_m"])
                        for r in slot_rows
                        if r["method"] == mth
                        and r["bandwidth"] == bw
                        and r["window"] == win
                        and r["direction"] == dr
                        and r["stride"] == st
                    ]
                    if len(vals) != 3:
                        raise ValueError(f"Expected 3 seeds for ({mth}, {bw}, {win}, {dr}, {st})")
                    cell_means.append(math.fsum(vals) / len(vals))
            m_val, sd_val = _mean_and_sd(cell_means)
            means.append(m_val)
            sds_8cells.append(sd_val)
        panel_a_series.append(
            {
                "method": mth,
                "bandwidth": bw,
                "short_label": f"{mth} {bw}",
                "legend_label": label,
                "means": means,
                "sds_8cells": sds_8cells,
            }
        )

    pcs = summary["paired_contrasts"]
    panel_b: list[dict[str, object]] = []
    for win in WINDOWS:
        for bw in BANDWIDTHS:
            for dr in DIRECTIONS:
                stratum = f"window={win} | bandwidth={bw} | direction={dr}"
                match = next(
                    r
                    for r in pcs
                    if r["contrast"] == "RBD_vs_SCM"
                    and r["stratum_kind"] == "by_window_bandwidth_direction"
                    and r["stratum"] == stratum
                    and r["metric"] == "mae_m"
                )
                panel_b.append(
                    {
                        "label": f"{bw}_{win}_{dr}",
                        "mean_diff": float(match["mean_diff"]),
                        "ci95_low": float(match["ci95_low"]),
                        "ci95_high": float(match["ci95_high"]),
                        "wins_text": str(match["sign_consistency"]),
                    }
                )

    panel_c: list[dict[str, object]] = []
    panel_d: list[dict[str, object]] = []
    for win in WINDOWS:
        for bw in BANDWIDTHS:
            for mth in ("RBD", "SCM"):
                stratum = f"method={mth} | window={win} | bandwidth={bw}"
                mc = next(
                    r
                    for r in pcs
                    if r["contrast"] == "after_vs_before"
                    and r["stratum_kind"] == "by_method_window_bandwidth"
                    and r["stratum"] == stratum
                    and r["metric"] == "mae_m"
                )
                md = next(
                    r
                    for r in pcs
                    if r["contrast"] == "s8_vs_s1"
                    and r["stratum_kind"] == "by_method_window_bandwidth"
                    and r["stratum"] == stratum
                    and r["metric"] == "mae_m"
                )
                lbl = f"{mth}_{bw}_{win}"
                panel_c.append(
                    {
                        "label": lbl,
                        "mean_diff": float(mc["mean_diff"]),
                        "ci95_low": float(mc["ci95_low"]),
                        "ci95_high": float(mc["ci95_high"]),
                    }
                )
                panel_d.append(
                    {
                        "label": lbl,
                        "method": mth,
                        "mean_diff": float(md["mean_diff"]),
                        "ci95_low": float(md["ci95_low"]),
                        "ci95_high": float(md["ci95_high"]),
                    }
                )

    return {
        "panel_a": panel_a_series,
        "panel_b": panel_b,
        "panel_c": panel_c,
        "panel_d": panel_d,
    }


def prepare_figure4_data(slot_rows: list[dict[str, object]]) -> dict[str, object]:
    """Prepare exact MSE energy decomposition ``mean(Deb^2) + mean(Bias^2) = mean(RMSE^2)`` and zone MAEs."""
    rows_out: list[dict[str, object]] = []
    for bw in BANDWIDTHS:
        for win in WINDOWS:
            for dr in DIRECTIONS:
                for mth in METHODS:
                    grp = [
                        r
                        for r in slot_rows
                        if r["bandwidth"] == bw
                        and r["window"] == win
                        and r["direction"] == dr
                        and r["method"] == mth
                    ]
                    if len(grp) != 12:
                        raise ValueError(f"Expected 12 slots for ({bw}, {win}, {dr}, {mth}), got {len(grp)}")
                    n = len(grp)
                    mean_deb_sq_m2 = math.fsum(float(r["debiased_rmse_m"]) ** 2 for r in grp) / n
                    mean_bias_sq_m2 = math.fsum(float(r["bias_m"]) ** 2 for r in grp) / n
                    mean_mse_m2 = math.fsum(float(r["rmse_m"]) ** 2 for r in grp) / n
                    orth_err = abs((mean_deb_sq_m2 + mean_bias_sq_m2) - mean_mse_m2)
                    if orth_err > 1e-6 * max(1.0, mean_mse_m2):
                        raise ValueError(
                            f"MSE orthogonality check failed for ({bw}, {win}, {dr}, {mth}): "
                            f"{mean_deb_sq_m2 + mean_bias_sq_m2} != {mean_mse_m2}"
                        )
                    rms_m = math.sqrt(mean_mse_m2)
                    bias2_share_pct = 100.0 * mean_bias_sq_m2 / mean_mse_m2

                    near_mae = math.fsum(float(r["near_mae_m"]) for r in grp) / n
                    mid_mae = math.fsum(float(r["mid_mae_m"]) for r in grp) / n
                    far_mae = math.fsum(float(r["far_mae_m"]) for r in grp) / n

                    rows_out.append(
                        {
                            "label": f"{bw}_{win}_{dr[:3]}_{mth}",
                            "debiased_sq_1e3": mean_deb_sq_m2 / 1000.0,
                            "bias_sq_1e3": mean_bias_sq_m2 / 1000.0,
                            "mse_1e3": mean_mse_m2 / 1000.0,
                            "rms_m": rms_m,
                            "bias2_share_pct": bias2_share_pct,
                            "near_mae_m": near_mae,
                            "mid_mae_m": mid_mae,
                            "far_mae_m": far_mae,
                        }
                    )
    return {"rows": rows_out}


def _render_figure1(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    import matplotlib.pyplot as plt

    bar_rows = fig_data["bar_rows"]
    row_labels = [r["label"] for r in bar_rows]
    vals = [r["variance_share_pct"] for r in bar_rows]
    etas = [r["partial_eta2"] for r in bar_rows]
    colors = [COLOR_MAIN if r["order"] == 1 else COLOR_INTER for r in bar_rows]

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(15.5, 6.8),
        gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.28},
    )

    y_pos = list(range(len(bar_rows)))
    ax_a.barh(y_pos, vals, color=colors, height=0.72, edgecolor="none")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(row_labels, fontsize=9)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 35.5)
    ax_a.set_xlabel("Share of Total MAE Variance (% of SS_total)", fontsize=10)
    ax_a.set_title("A. Five-Way ANOVA Variance Explained (Test MAE)", fontsize=11, fontweight="bold", pad=10)
    ax_a.grid(axis="x", linestyle="--", alpha=0.45)
    ax_a.set_axisbelow(True)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    for idx, (v, eta) in enumerate(zip(vals, etas)):
        ax_a.text(v + 0.45, idx, f"{v:.1f}% (eta_p^2={eta:.2f})", va="center", ha="left", fontsize=8.5)

    matrix = fig_data["heatmap_matrix"]
    vmax = max(max(row) for row in matrix)
    im = ax_b.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(75.0, vmax))
    ax_b.set_yticks(list(range(len(fig_data["heatmap_row_labels"]))))
    ax_b.set_yticklabels(fig_data["heatmap_row_labels"], fontsize=9)
    col_labels = fig_data["heatmap_col_labels"]
    ax_b.set_xticks(list(range(len(col_labels))))
    ax_b.set_xticklabels(col_labels, rotation=24, ha="right", fontsize=9)
    ax_b.set_title("B. Variance Share (%) Across Error & Bias Metrics", fontsize=11, fontweight="bold", pad=10)
    for r_i, row in enumerate(matrix):
        for c_i, val in enumerate(row):
            txt_color = "white" if val >= 42.0 else "black"
            ax_b.text(c_i, r_i, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontsize=8.5)

    cbar = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.03)
    cbar.set_label("% of SS_total", fontsize=9.5)

    fig.subplots_adjust(top=0.87)
    fig.suptitle(
        f"Topic 07 Five-Way Balanced Fixed-Effects ANOVA ({fig_data['n_observations']} Slots, df_total={fig_data['df_total']})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure2(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.6), gridspec_kw={"hspace": 0.45, "wspace": 0.25})
    fig.subplots_adjust(top=0.83, bottom=0.11)
    x_vals = [0, 1, 2, 3]

    for ax, panel in zip(axes.flat, fig_data["panels"]):
        scm = panel["curves"]["SCM"]
        rbd = panel["curves"]["RBD"]
        for mth, curve, color, marker in (
            ("SCM", scm, COLOR_SCM, "o"),
            ("RBD", rbd, COLOR_RBD, "s"),
        ):
            ls = "--" if curve["cohort"] == "topic06_main_bs16" else "-"
            means = curve["means"]
            sds = curve["sds"]
            lo = [m - s for m, s in zip(means, sds)]
            hi = [m + s for m, s in zip(means, sds)]
            ax.fill_between(x_vals, lo, hi, color=color, alpha=0.14)
            ax.plot(x_vals, means, color=color, linestyle=ls, marker=marker, markersize=5.5, linewidth=2.0)

        all_vals = [
            m + s for m, s in zip(scm["means"], scm["sds"])
        ] + [
            m - s for m, s in zip(scm["means"], scm["sds"])
        ] + [
            m + s for m, s in zip(rbd["means"], rbd["sds"])
        ] + [
            m - s for m, s in zip(rbd["means"], rbd["sds"])
        ]
        ymin, ymax = min(all_vals), max(all_vals)
        pad = max(6.0, 0.14 * (ymax - ymin))
        ax.set_ylim(ymin - pad, ymax + pad)
        y_span = (ymax + pad) - (ymin - pad)

        for xi in x_vals:
            sm, rm = scm["means"][xi], rbd["means"][xi]
            if sm >= rm:
                ax.text(xi, sm + 0.032 * y_span, f"{sm:.1f}", color=COLOR_SCM, ha="center", va="bottom", fontsize=8, fontweight="bold")
                ax.text(xi, rm - 0.045 * y_span, f"{rm:.1f}", color=COLOR_RBD, ha="center", va="top", fontsize=8, fontweight="bold")
            else:
                ax.text(xi, rm + 0.032 * y_span, f"{rm:.1f}", color=COLOR_RBD, ha="center", va="bottom", fontsize=8, fontweight="bold")
                ax.text(xi, sm - 0.045 * y_span, f"{sm:.1f}", color=COLOR_SCM, ha="center", va="top", fontsize=8, fontweight="bold")

        ax.set_xticks(x_vals)
        ax.set_xticklabels(STRIDE_LABELS, fontsize=8.5)
        ax.set_ylabel("Test MAE (m)", fontsize=9)
        ax.set_title(panel["title"], fontsize=10, fontweight="bold", pad=6)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    legend_handles = [
        Line2D([0], [0], color=COLOR_SCM, linestyle="-", marker="o", lw=2.0, label="SCM (Topic 07 Completion)"),
        Line2D([0], [0], color=COLOR_SCM, linestyle="--", marker="o", lw=2.0, label="SCM (Topic 06 PartA2 Anchor)"),
        Line2D([0], [0], color=COLOR_RBD, linestyle="-", marker="s", lw=2.0, label="RBD (Topic 07 Completion)"),
        Line2D([0], [0], color=COLOR_RBD, linestyle="--", marker="s", lw=2.0, label="RBD (Topic 06 PartA2 Anchor)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, fontsize=9, frameon=True)
    fig.suptitle(
        "Topic 07 Balanced 4x2x4x2 Matrix: complex_BridgeProtoNet (bs=16, 192 Slots, 3 Seeds +/- 1 SD)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.015,
        "Note: s9 = 17x1s incoherent outer-product average (df=1 Hz) for SCM vs. 9s coherent long-window FFT (df=1/9 Hz) for RBD.",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#333333",
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _spread_label_positions(values: list[float], *, min_gap: float) -> list[float]:
    """Spread vertical label coordinates so adjacent labels keep at least ``min_gap`` spacing."""
    if not values:
        return []
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    placed = [y for _, y in indexed]
    for i in range(1, len(placed)):
        if placed[i] - placed[i - 1] < min_gap:
            placed[i] = placed[i - 1] + min_gap
    shift = 0.5 * (sum(values) / len(values) - sum(placed) / len(placed))
    out = [0.0] * len(values)
    for (orig_idx, _), y_val in zip(indexed, placed):
        out[orig_idx] = y_val + shift
    return out


def _plot_contrast_barh(
    ax: object,
    rows: list[dict[str, object]],
    *,
    colors: list[str],
    xlabel: str,
    title: str,
    xlim: tuple[float, float],
    text_pad: float,
    include_wins: bool,
) -> None:
    """Render a horizontal paired-contrast bar chart with 95% CI error bars."""
    y_pos = list(range(len(rows)))
    diffs = [float(r["mean_diff"]) for r in rows]
    xerr = [
        [float(r["mean_diff"]) - float(r["ci95_low"]) for r in rows],
        [float(r["ci95_high"]) - float(r["mean_diff"]) for r in rows],
    ]
    ax.barh(y_pos, diffs, xerr=xerr, color=colors, height=0.68, capsize=3.5, error_kw={"elinewidth": 1.2})
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([str(r["label"]) for r in rows], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for idx, r in enumerate(rows):
        d = float(r["mean_diff"])
        txt = f"{d:+.1f}m ({r['wins_text']})" if include_wins else f"{d:+.1f}m"
        if d >= 0.0:
            ax.text(float(r["ci95_high"]) + text_pad, idx, txt, va="center", ha="left", fontsize=8.3)
        else:
            ax.text(float(r["ci95_low"]) - text_pad, idx, txt, va="center", ha="right", fontsize=8.3)


def _render_figure3(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    import matplotlib.pyplot as plt

    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(
        2,
        2,
        figsize=(15.0, 10.2),
        gridspec_kw={"hspace": 0.30, "wspace": 0.24},
    )
    fig.subplots_adjust(top=0.88)

    # Panel A: Interaction plot with explicit n=8 cell-mean SD error bars & zero-overlap labels
    x_pts = [0, 1]
    panel_a = fig_data["panel_a"]
    s1_label_y = _spread_label_positions([float(s["means"][0]) for s in panel_a], min_gap=7.2)
    s9_label_y = _spread_label_positions([float(s["means"][1]) for s in panel_a], min_gap=7.2)

    for idx, series in enumerate(panel_a):
        mth = series["method"]
        bw = series["bandwidth"]
        color = COLOR_SCM if mth == "SCM" else COLOR_RBD
        ls = "-" if bw == "f22" else "--"
        marker = "o" if mth == "SCM" else "s"
        means = series["means"]
        sds = series["sds_8cells"]

        ax_a.errorbar(
            x_pts,
            means,
            yerr=sds,
            color=color,
            linestyle=ls,
            marker=marker,
            markersize=6.5,
            linewidth=2.2,
            capsize=4.5,
            elinewidth=1.4,
            label=series["legend_label"],
        )

        ax_a.annotate(
            f"{series['short_label']}: {means[0]:.1f}m",
            xy=(0.0, means[0]),
            xytext=(-0.065, s1_label_y[idx]),
            ha="right",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.85, "alpha": 0.75},
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
        ax_a.annotate(
            f"{series['short_label']}: {means[1]:.1f}m",
            xy=(1.0, means[1]),
            xytext=(1.065, s9_label_y[idx]),
            ha="left",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.85, "alpha": 0.75},
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )

    ax_a.set_xticks(x_pts)
    ax_a.set_xticklabels(["s1 (1s Window)", "s9 (9s Window)"], fontsize=9.5)
    ax_a.set_xlim(-0.46, 1.44)
    ax_a.set_ylim(54.0, 180.0)
    ax_a.set_ylabel("Mean Test MAE across 2 dirs x 4 strides (m)", fontsize=9.5)
    ax_a.set_title(
        "A. Bandwidth x Window Interaction by Feature Route\n(Error bars: ±1 SD across n=8 cell means)",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_a.legend(loc="upper left", fontsize=7.8, frameon=True, title="Route & Bandwidth (±1 SD, n=8 cells)", title_fontsize=7.8)
    ax_a.grid(True, linestyle="--", alpha=0.45)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    pb = fig_data["panel_b"]
    _plot_contrast_barh(
        ax_b,
        pb,
        colors=[COLOR_MAIN if float(r["mean_diff"]) > 0 else COLOR_RBD for r in pb],
        xlabel="Paired MAE Difference: RBD - SCM (m, 95% CI, n=12)",
        title="B. Route Advantage Across All 8 Regimes (<0 favors RBD)",
        xlim=(-46.0, 122.0),
        text_pad=2.2,
        include_wins=True,
    )

    pc = fig_data["panel_c"]
    _plot_contrast_barh(
        ax_c,
        pc,
        colors=[COLOR_POS if float(r["mean_diff"]) > 0 else COLOR_NEG for r in pc],
        xlabel="Paired MAE Difference: after - before (m, 95% CI, n=12)",
        title="C. Directional Track Asymmetry (<0: outbound 'after' easier)",
        xlim=(-48.0, 44.0),
        text_pad=1.3,
        include_wins=False,
    )

    pd_rows = fig_data["panel_d"]
    _plot_contrast_barh(
        ax_d,
        pd_rows,
        colors=[COLOR_INTER if r["method"] == "RBD" else COLOR_MAIN for r in pd_rows],
        xlabel="Paired Degradation: 12.5% (s=8) - 100% (s=1) MAE (m, 95% CI, n=6)",
        title="D. Few-Shot Sparsity Penalty Across Feature & Scale Regimes",
        xlim=(-24.0, 114.0),
        text_pad=1.8,
        include_wins=False,
    )

    fig.suptitle("Topic 07 Controlled Paired Factor Contrasts & Physical Mechanism Dissection", fontsize=13, fontweight="bold", y=0.96)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_figure4(fig_data: dict[str, object], out_path: Path, *, dpi: int) -> None:
    import matplotlib.pyplot as plt

    rows = fig_data["rows"]
    labels = [r["label"] for r in rows]
    deb2 = [r["debiased_sq_1e3"] for r in rows]
    bias2 = [r["bias_sq_1e3"] for r in rows]
    mse = [r["mse_1e3"] for r in rows]
    y_pos = list(range(len(rows)))

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(16.0, 7.2),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.25},
    )

    ax_a.barh(
        y_pos,
        deb2,
        color=COLOR_DEB2,
        height=0.72,
        label="mean(Debiased_RMSE^2) [Stochastic, 10^3 m^2]",
    )
    ax_a.barh(
        y_pos,
        bias2,
        left=deb2,
        color=COLOR_BIAS2,
        height=0.72,
        label="mean(Bias^2) [Systematic, 10^3 m^2]",
    )
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels, fontsize=9)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.0, max(mse) * 1.46)
    ax_a.set_xlabel("Mean MSE Energy Decomposition: mean(RMSE^2) (10^3 m^2)", fontsize=9.8)
    ax_a.set_title("A. Orthogonal Decomposition (mean(RMSE^2) = mean(Debiased_RMSE^2) + mean(Bias^2))", fontsize=10.5, fontweight="bold", pad=10)
    ax_a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.115),
        ncol=2,
        fontsize=8.2,
        frameon=True,
    )
    ax_a.grid(axis="x", linestyle="--", alpha=0.45)
    ax_a.set_axisbelow(True)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    for idx, r in enumerate(rows):
        ax_a.text(
            r["mse_1e3"] + 0.8,
            idx,
            f"RMS={r['rms_m']:.1f}m | Bias2={r['bias2_share_pct']:.1f}%",
            va="center",
            ha="left",
            fontsize=8.3,
        )

    zone_mat = [[r["near_mae_m"], r["mid_mae_m"], r["far_mae_m"]] for r in rows]
    vmin = min(min(row) for row in zone_mat)
    vmax = max(max(row) for row in zone_mat)
    im = ax_b.imshow(zone_mat, cmap="YlOrRd", aspect="auto", vmin=min(20.0, vmin), vmax=max(240.0, vmax))
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels, fontsize=9)
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels(["Near\n(<1.15 km)", "Mid\n([1.15, 1.65) km)", "Far\n(>=1.65 km)"], fontsize=9)
    ax_b.set_title("B. Range-Zone MAE (m) Across All 16 Cells", fontsize=10.5, fontweight="bold", pad=10)
    for r_i, row in enumerate(zone_mat):
        for c_i, val in enumerate(row):
            txt_color = "white" if val >= 145.0 else "black"
            ax_b.text(c_i, r_i, f"{val:.1f}", ha="center", va="center", color=txt_color, fontsize=8.8, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.03)
    cbar.set_label("Zone MAE (m)", fontsize=9.5)

    fig.subplots_adjust(top=0.87)
    fig.suptitle(
        "Topic 07 Boundary Systematic Bias & Range-Zone Error Structure (All 16 Datasets)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_all_figures(
    summary_dir: Path,
    output_dir: Path,
    *,
    dpi: int = 300,
) -> list[Path]:
    """Generate all four 300-DPI Topic 07 diagnostic figures and return output paths."""
    if dpi < 72:
        raise ValueError(f"dpi must be >= 72, got {dpi}")
    summary, _diag, slot_rows = load_summary_inputs(summary_dir)
    fig1_data = prepare_figure1_data(summary)
    fig2_data = prepare_figure2_data(slot_rows)
    fig3_data = prepare_figure3_data(slot_rows, summary)
    fig4_data = prepare_figure4_data(slot_rows)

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
    with matplotlib.rc_context({"font.sans-serif": ["DejaVu Sans"], "axes.unicode_minus": False}):
        written: list[Path] = []
        for path, fn in targets:
            fn(path)
            written.append(path)
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=DEFAULT_SUMMARY_DIR,
        help="Audited Topic 07 summary directory (default: output/data/topic07-full-matrix-summary)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for Topic 07 PNG figures (default: doc/report/figures)",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG DPI (default: 300)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        written = generate_all_figures(args.summary_dir, args.output_dir, dpi=args.dpi)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"Generated: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
