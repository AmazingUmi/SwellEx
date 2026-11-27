"""Pure-stdlib unit tests for Topic 10 complete-method sparse-alignment plotting."""
from __future__ import annotations

import ast
import contextlib
import csv
import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from scripts.remote_workflow.topic10_complete_sparse_plots import (
    COMPLETE_COMPARATORS,
    COMPLETE_MODELS,
    DEFAULT_TOPIC09_SUMMARY_DIR,
    DENSITIES,
    FIGURE_FILENAMES,
    PROTOCOLS,
    REQUIRED_SUMMARY_FILES,
    STRIDES,
    build_arg_parser,
    format_param_count,
    format_pretrain_summary,
    format_signed_no_neg_zero,
    format_unsigned_no_neg_zero,
    generate_all_figures,
    load_summary_inputs,
    main,
    prepare_figure1_data,
    prepare_figure2_data,
    prepare_figure3_data,
)

PROJECT = Path(__file__).resolve().parents[3]
PLOT_SCRIPT = PROJECT / "scripts" / "remote_workflow" / "topic10_complete_sparse_plots.py"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _read_png_metadata_stdlib(raw: bytes) -> dict[str, object]:
    """Parse PNG IHDR dimensions and pHYs DPI metadata using only the standard library."""
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG signature")
    pos = 8
    width = 0
    height = 0
    dpi_x: float | None = None
    dpi_y: float | None = None
    while pos + 8 <= len(raw):
        chunk_len = struct.unpack(">I", raw[pos : pos + 4])[0]
        chunk_type = raw[pos + 4 : pos + 8]
        chunk_data = raw[pos + 8 : pos + 8 + chunk_len]
        pos += 12 + chunk_len
        if chunk_type == b"IHDR" and len(chunk_data) >= 8:
            width, height = struct.unpack(">II", chunk_data[:8])
        elif chunk_type == b"pHYs" and len(chunk_data) == 9:
            ppu_x, ppu_y, unit = struct.unpack(">IIB", chunk_data)
            if unit == 1:
                dpi_x = ppu_x * 0.0254
                dpi_y = ppu_y * 0.0254
        elif chunk_type == b"IEND":
            break
    return {"width": width, "height": height, "dpi_x": dpi_x, "dpi_y": dpi_y}


def _create_synthetic_topic09_summary_dir(root: Path) -> Path:
    """Create a minimal PASS Topic 09 summary directory with adapted bs=16 reference baselines."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(
        json.dumps({"schema_version": 1, "status": "PASS", "topic": "topic09_field_baselines"}, indent=2),
        encoding="utf-8",
    )
    matrix_fields = [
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
    slot_fields = ["quadrant", "variant", "batch_size", "stride", "nominal_ratio", "seed", "mae_m"]

    base_map = {
        "ACA_Paper": (143.75, 22.33),
        "LD_Paper": (139.20, 1.80),
        "MTCL_Paper": (112.62, 1.30),
        "NiuFNN": (127.32, 0.10),
    }
    q_shift = {"Q1": 10.0, "Q2": 18.0, "Q3": -14.0, "Q4": -14.0}
    matrix_rows: list[dict[str, object]] = []
    slot_rows: list[dict[str, object]] = []

    for var, (base, slope) in base_map.items():
        for q in PROTOCOLS:
            ys = [base + q_shift[q] + slope * step for step in range(4)]
            matrix_rows.append(
                {
                    "scope": q,
                    "variant": var,
                    "batch_size": "16",
                    "display_label": f"{var} (adapted, bs=16)",
                    "mae_100pct_m": f"{ys[0]:.6f}",
                    "mae_50pct_m": f"{ys[1]:.6f}",
                    "mae_25pct_m": f"{ys[2]:.6f}",
                    "mae_12p5pct_m": f"{ys[3]:.6f}",
                    "drop_12p5_vs_100_m": f"{ys[3] - ys[0]:.6f}",
                    "slope_per_halving_m": f"{slope:.6f}",
                }
            )
            for step, (stride, d_lbl) in enumerate(zip(STRIDES, DENSITIES)):
                for seed, s_off in ((2026, -2.5), (2027, 0.0), (2028, 2.5)):
                    slot_rows.append(
                        {
                            "quadrant": q,
                            "variant": var,
                            "batch_size": "16",
                            "stride": str(stride),
                            "nominal_ratio": d_lbl,
                            "seed": str(seed),
                            "mae_m": f"{ys[step] + s_off:.6f}",
                        }
                    )

        macro_ys = [base + slope * step for step in range(4)]
        matrix_rows.append(
            {
                "scope": "SCM_Q1_Q4",
                "variant": var,
                "batch_size": "16",
                "display_label": f"{var} (adapted, bs=16)",
                "mae_100pct_m": f"{macro_ys[0]:.6f}",
                "mae_50pct_m": f"{macro_ys[1]:.6f}",
                "mae_25pct_m": f"{macro_ys[2]:.6f}",
                "mae_12p5pct_m": f"{macro_ys[3]:.6f}",
                "drop_12p5_vs_100_m": f"{macro_ys[3] - macro_ys[0]:.6f}",
                "slope_per_halving_m": f"{slope:.6f}",
            }
        )

    _write_csv(root / "main_matrix_completed.csv", matrix_fields, matrix_rows)
    _write_csv(root / "slot_metrics.csv", slot_fields, slot_rows)
    return root


def _create_synthetic_topic10_summary_dir(
    root: Path,
    *,
    mode: str = "full4",
    include_complete_matrix: bool = True,
) -> Path:
    """Create a complete synthetic Topic 10 summary directory matching exact CSV contracts."""
    if mode not in {"full4", "endpoints"}:
        raise ValueError(f"Unsupported mode: {mode}")
    root.mkdir(parents=True, exist_ok=True)
    active_pairs = (
        [(1, "100%"), (2, "50%"), (4, "25%"), (8, "12.5%")]
        if mode == "full4"
        else [(1, "100%"), (8, "12.5%")]
    )

    summary_obj = {
        "schema_version": 1,
        "status": "PASS",
        "topic": "topic10_complete_sparse",
        "mode": mode,
        "n_slots": 192 if mode == "full4" else 96,
    }
    (root / "summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")

    # Model MAE baselines (100% base, slope per halving)
    # Intentionally make ACA_Author overtake CPK-Net on Q1 @ 100% and LD_Paper overtake CPK-Net on Macro @ 12.5%
    # so negative/overtake paths are explicitly exercised!
    model_params = {
        "CPK-Net": (80.5, 4.2),
        "ACA_Author": (92.9, 10.5),
        "LD_Paper": (101.0, -3.5),  # improves/stays flat -> overtakes CPK-Net at 12.5% (90.5 vs 93.1)
        "MTCL_Paper": (122.0, 5.0),
    }
    quad_offsets = {
        "Q1": {"CPK-Net": 10.0, "ACA_Author": -19.8, "LD_Paper": 14.0, "MTCL_Paper": 8.0},  # Q1@100: ACA 73.1 < CPK 90.5
        "Q2": {"CPK-Net": 24.0, "ACA_Author": 16.0, "LD_Paper": -17.0, "MTCL_Paper": 22.0},
        "Q3": {"CPK-Net": -11.0, "ACA_Author": -3.0, "LD_Paper": 1.0, "MTCL_Paper": -14.0},
        "Q4": {"CPK-Net": -23.0, "ACA_Author": 6.8, "LD_Paper": 2.0, "MTCL_Paper": -16.0},
    }

    def _mae_for(proto: str, model: str, stride: int, seed: int) -> float:
        step = {1: 0, 2: 1, 4: 2, 8: 3}[stride]
        base, slope = model_params[model]
        seed_shift = {2026: -1.8, 2027: 0.0, 2028: 1.8}[seed]
        return base + quad_offsets[proto][model] + slope * step + seed_shift

    agg_fields = [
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
    scope_quads = {
        "Q1": ("Q1",),
        "Q2": ("Q2",),
        "Q3": ("Q3",),
        "Q4": ("Q4",),
        "Forward_Q1_Q3": ("Q1", "Q3"),
        "Reverse_Q2_Q4": ("Q2", "Q4"),
        "Macro_Q1_Q4": ("Q1", "Q2", "Q3", "Q4"),
    }

    agg_rows: list[dict[str, object]] = []
    for scope, qs in scope_quads.items():
        for model in COMPLETE_MODELS:
            mae100_by_seed = [
                math.fsum(_mae_for(q, model, 1, s) for q in qs) / len(qs)
                for s in (2026, 2027, 2028)
            ]
            for stride, d_lbl in active_pairs:
                step = {1: 0, 2: 1, 4: 2, 8: 3}[stride]
                seed_maes = [
                    math.fsum(_mae_for(q, model, stride, s) for q in qs) / len(qs)
                    for s in (2026, 2027, 2028)
                ]
                mean_mae = math.fsum(seed_maes) / 3.0
                sd_mae = math.sqrt(math.fsum((v - mean_mae) ** 2 for v in seed_maes) / 2.0)
                deltas = [a - b for a, b in zip(seed_maes, mae100_by_seed)]
                delta_mean = math.fsum(deltas) / 3.0
                delta_sd = math.sqrt(math.fsum((v - delta_mean) ** 2 for v in deltas) / 2.0)

                # Intentional tiny negative zero for CPK-Net mid bias at 12.5% to verify -0.0 guard
                bias = -6.0 - 2.0 * step if model == "CPK-Net" else (-18.0 - 4.0 * step)
                abs_bias = abs(bias)
                deb_rmse = mean_mae * 1.22
                rmse = math.hypot(deb_rmse, abs_bias)
                share = (abs_bias * abs_bias) / (rmse * rmse)
                near_bias = 12.0 + 3.0 * step
                mid_bias = -1.0e-9 if (model == "CPK-Net" and stride == 8) else (-3.0 - 0.8 * step)
                far_bias = -24.0 - 5.0 * step

                agg_rows.append(
                    {
                        "scope": scope,
                        "model": model,
                        "stride": stride,
                        "density_label": d_lbl,
                        "n_seeds": 3,
                        "mae_mean_m": f"{mean_mae:.6f}",
                        "mae_sd_m": f"{sd_mae:.6f}",
                        "rmse_mean_m": f"{rmse:.6f}",
                        "rmse_sd_m": "2.400000",
                        "debiased_rmse_mean_m": f"{deb_rmse:.6f}",
                        "debiased_rmse_sd_m": "2.100000",
                        "bias_mean_m": f"{bias:.6f}",
                        "bias_sd_m": "1.500000",
                        "abs_bias_mean_m": f"{abs_bias:.6f}",
                        "abs_bias_sd_m": "1.500000",
                        "bias_energy_share_mean": f"{share:.6f}",
                        "near_mae_mean_m": f"{mean_mae * 0.90:.6f}",
                        "near_mae_sd_m": "1.900000",
                        "mid_mae_mean_m": f"{mean_mae * 0.84:.6f}",
                        "mid_mae_sd_m": "1.600000",
                        "far_mae_mean_m": f"{mean_mae * 1.26:.6f}",
                        "far_mae_sd_m": "2.800000",
                        "near_bias_mean_m": f"{near_bias:.6f}",
                        "mid_bias_mean_m": f"{mid_bias:.9f}",
                        "far_bias_mean_m": f"{far_bias:.6f}",
                        "delta_vs_100pct_mae_mean_m": f"{delta_mean:.6f}",
                        "delta_vs_100pct_mae_sd_m": f"{delta_sd:.6f}",
                    }
                )
    _write_csv(root / "aggregated_metrics.csv", agg_fields, agg_rows)

    # paired_differences.csv
    paired_fields = [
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
    paired_rows: list[dict[str, object]] = []
    for scope, qs in scope_quads.items():
        for comp in COMPLETE_COMPARATORS:
            for stride, d_lbl in active_pairs:
                diffs: list[float] = []
                for idx_s, s in enumerate((2026, 2027, 2028)):
                    cpk_m = math.fsum(_mae_for(q, "CPK-Net", stride, s) for q in qs) / len(qs)
                    cmp_m = math.fsum(_mae_for(q, comp, stride, s) for q in qs) / len(qs)
                    # Add tiny seed spread so paired SD > 0
                    diffs.append((cpk_m - cmp_m) + (idx_s - 1) * 0.6)
                d_mean = math.fsum(diffs) / 3.0
                d_sd = math.sqrt(math.fsum((v - d_mean) ** 2 for v in diffs) / 2.0)
                wins = sum(1 for v in diffs if v < 0.0)
                sign_cons = wins in (0, 3)
                overtakes = d_mean > 0.0
                paired_rows.append(
                    {
                        "scope": scope,
                        "comparator": comp,
                        "stride": stride,
                        "density_label": d_lbl,
                        "n_seeds": 3,
                        "diff_mae_mean_m": f"{d_mean:.6f}",
                        "diff_mae_sd_m": f"{d_sd:.6f}",
                        "diff_seed_2026_m": f"{diffs[0]:.6f}",
                        "diff_seed_2027_m": f"{diffs[1]:.6f}",
                        "diff_seed_2028_m": f"{diffs[2]:.6f}",
                        "cpk_wins_count": wins,
                        "sign_consistent": str(sign_cons),
                        "comparator_overtakes_cpk": str(overtakes),
                    }
                )
    _write_csv(root / "paired_differences.csv", paired_fields, paired_rows)

    # degradation_slopes.csv
    slope_fields = [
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
    slope_rows: list[dict[str, object]] = []
    for scope, qs in scope_quads.items():
        for model in COMPLETE_MODELS:
            m100 = math.fsum(_mae_for(q, model, 1, 2027) for q in qs) / len(qs)
            m125 = math.fsum(_mae_for(q, model, 8, 2027) for q in qs) / len(qs)
            tot = m125 - m100
            slope_val = tot / 3.0
            slope_rows.append(
                {
                    "scope": scope,
                    "model": model,
                    "n_seeds": 3,
                    "slope_mae_mean_m_per_halving": f"{slope_val:.6f}",
                    "slope_mae_sd_m_per_halving": "0.450000",
                    "mae_100pct_mean_m": f"{m100:.6f}",
                    "mae_12p5pct_mean_m": f"{m125:.6f}",
                    "total_degradation_m": f"{tot:.6f}",
                    "total_degradation_pct": f"{(tot / m100) * 100.0:.4f}",
                    "slope_r2_mean": "0.960000",
                }
            )
    _write_csv(root / "degradation_slopes.csv", slope_fields, slope_rows)

    # window_sensitivity_q1_q2.csv (exact Topic 10 §3.2 window counts)
    win_fields = [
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
    win_counts = {
        ("Q1", 1): (640, 630, 630, -1.0e-9),  # Intentional tiny negative zero to test -0.0 guard
        ("Q1", 2): (321, 316, 160, 1.4),
        ("Q1", 4): (161, 159, 48, -2.1),
        ("Q1", 8): (81, 80, 24, 3.6),
        ("Q2", 1): (560, 550, 550, 0.8),
        ("Q2", 2): (281, 276, 140, -1.2),
        ("Q2", 4): (141, 139, 42, 2.5),
        ("Q2", 8): (71, 70, 21, -3.1),
    }
    win_rows: list[dict[str, object]] = []
    for proto in ("Q1", "Q2"):
        for stride, d_lbl in active_pairs:
            old_w, new_w, shared_w, delta_m = win_counts[(proto, stride)]
            comp_type = "10_window_purge_only" if stride == 1 else "gap_plus_resubsampling_protocol_delta"
            win_rows.append(
                {
                    "protocol": proto,
                    "stride": stride,
                    "density_label": d_lbl,
                    "comparison_type": comp_type,
                    "old_train_windows": old_w,
                    "new_train_windows": new_w,
                    "shared_train_windows": shared_w,
                    "old_only_windows": old_w - shared_w,
                    "new_only_windows": new_w - shared_w,
                    "n_seeds": 3,
                    "old_mae_mean_m": "95.000000",
                    "old_mae_sd_m": "2.000000",
                    "new_mae_mean_m": f"{95.0 + delta_m:.6f}",
                    "new_mae_sd_m": "2.100000",
                    "delta_new_minus_old_mean_m": f"{delta_m:.9f}",
                    "delta_new_minus_old_sd_m": "0.900000",
                    "delta_seed_2026_m": f"{delta_m - 0.9:.6f}",
                    "delta_seed_2027_m": f"{delta_m:.6f}",
                    "delta_seed_2028_m": f"{delta_m + 0.9:.6f}",
                }
            )
    _write_csv(root / "window_sensitivity_q1_q2.csv", win_fields, win_rows)

    # method_budgets.csv (exact Topic 10 §2.2 table values)
    budget_fields = [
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
    model_meta = {
        "CPK-Net": (169840, "none", 0, 0, 16),
        "ACA_Author": (40502545, "none", 0, 0, 32),
        "LD_Paper": (30025893, "kraken_sim", 47817, 20, 64),
        "MTCL_Paper": (12351491, "dual_env_sim_pairs", 32400, 200, 200),
    }
    train_counts = {
        "Q1": {1: 630, 2: 316, 4: 159, 8: 80},
        "Q2": {1: 550, 2: 276, 4: 139, 8: 70},
        "Q3": {1: 560, 2: 281, 4: 141, 8: 71},
        "Q4": {1: 480, 2: 241, 4: 121, 8: 61},
    }
    val_counts = {"Q1": 160, "Q2": 140, "Q3": 160, "Q4": 140}
    budget_rows: list[dict[str, object]] = []
    for model in COMPLETE_MODELS:
        pcount, pdom, psamp, pep, bs = model_meta[model]
        for proto in PROTOCOLS:
            val_w = val_counts[proto]
            full_total = train_counts[proto][1] + val_w
            for stride, d_lbl in active_pairs:
                tr_w = train_counts[proto][stride]
                used = tr_w + val_w
                if model == "CPK-Net" and tr_w % bs == 1:
                    steps = tr_w // bs
                    tail = 1
                else:
                    steps = (tr_w + bs - 1) // bs
                    tail = tr_w % bs
                budget_rows.append(
                    {
                        "model": model,
                        "protocol": proto,
                        "stride": stride,
                        "density_label": d_lbl,
                        "parameter_count": pcount,
                        "pretrain_domain": pdom,
                        "pretrain_samples": psamp,
                        "pretrain_epochs": pep,
                        "batch_size": bs,
                        "target_epochs": 100,
                        "active_train_windows": tr_w,
                        "val_windows": val_w,
                        "full_train_plus_val": full_total,
                        "total_label_retention": f"{used / full_total:.6f}",
                        "val_share_of_used_labels": f"{val_w / used:.6f}",
                        "steps_per_epoch": steps,
                        "tail_batch_size": tail,
                        "total_updates": steps * 100,
                        "full_batch_degenerated": str(steps == 1),
                    }
                )
    _write_csv(root / "method_budgets.csv", budget_fields, budget_rows)

    if include_complete_matrix:
        mat_fields = ["protocol", "model", "stride", "density_label", "seed", "mae_m"]
        mat_rows = [
            {
                "protocol": proto,
                "model": model,
                "stride": stride,
                "density_label": d_lbl,
                "seed": seed,
                "mae_m": f"{_mae_for(proto, model, stride, seed):.6f}",
            }
            for proto in PROTOCOLS
            for model in COMPLETE_MODELS
            for stride, d_lbl in active_pairs
            for seed in (2026, 2027, 2028)
        ]
        _write_csv(root / "complete_methods_matrix.csv", mat_fields, mat_rows)

    return root


def _build_fake_matplotlib_modules(
    recorded_texts: list[str],
    recorded_titles: list[str],
    recorded_ticklabels: list[str],
) -> dict[str, object]:
    """Build lightweight stdlib stub modules for headless matplotlib rendering tests."""

    class _FakeSpines(dict):
        def __getitem__(self, key: str) -> mock.MagicMock:
            if key not in self:
                self[key] = mock.MagicMock()
            return super().__getitem__(key)

    class _FakeAxes:
        def __init__(self) -> None:
            self.spines = _FakeSpines()
            self.transAxes = object()

        def plot(self, *args: object, **kwargs: object) -> list[object]:
            return [object()]

        def bar(self, *args: object, **kwargs: object) -> list[object]:
            return [object()]

        def errorbar(self, *args: object, **kwargs: object) -> object:
            return object()

        def scatter(self, *args: object, **kwargs: object) -> object:
            return object()

        def fill_between(self, *args: object, **kwargs: object) -> object:
            return object()

        def axhline(self, *args: object, **kwargs: object) -> object:
            return object()

        def axvline(self, *args: object, **kwargs: object) -> object:
            return object()

        def axhspan(self, *args: object, **kwargs: object) -> object:
            return object()

        def axvspan(self, *args: object, **kwargs: object) -> object:
            return object()

        def text(self, _x: object, _y: object, s: object, **kwargs: object) -> None:
            recorded_texts.append(str(s))

        def annotate(self, s: object, *args: object, **kwargs: object) -> None:
            if str(s):
                recorded_texts.append(str(s))

        def set_title(self, s: object, **kwargs: object) -> None:
            recorded_titles.append(str(s))

        def set_xticklabels(self, labels: object, **kwargs: object) -> None:
            if isinstance(labels, (list, tuple)):
                for lbl in labels:
                    recorded_ticklabels.append(str(lbl))

        def legend(self, *args: object, **kwargs: object) -> None:
            if "title" in kwargs and kwargs["title"] is not None:
                recorded_texts.append(str(kwargs["title"]))

        def __getattr__(self, _name: str) -> object:
            return lambda *args, **kwargs: None

    class _FakeFig:
        def subplots_adjust(self, **kwargs: object) -> None:
            pass

        def suptitle(self, s: object, **kwargs: object) -> None:
            recorded_titles.append(str(s))

        def text(self, _x: object, _y: object, s: object, **kwargs: object) -> None:
            recorded_texts.append(str(s))

        def legend(self, *args: object, **kwargs: object) -> None:
            if "title" in kwargs and kwargs["title"] is not None:
                recorded_texts.append(str(kwargs["title"]))

        def savefig(self, out_path: Path, **kwargs: object) -> None:
            Path(out_path).write_bytes(b"\x89PNG\r\n\x1a\nstub")

    fake_mpl = types.ModuleType("matplotlib")
    fake_mpl.use = lambda *_a, **_k: None  # type: ignore[attr-defined]
    fake_mpl.rc_context = lambda *_a, **_k: contextlib.nullcontext()  # type: ignore[attr-defined]

    fake_plt = types.ModuleType("matplotlib.pyplot")

    def _fake_subplots(nrows: int = 1, ncols: int = 1, squeeze: bool = True, **kwargs: object) -> tuple[_FakeFig, object]:
        fig = _FakeFig()
        if not squeeze:
            return fig, tuple(tuple(_FakeAxes() for _ in range(ncols)) for _ in range(nrows))
        if nrows == 1 and ncols > 1:
            return fig, tuple(_FakeAxes() for _ in range(ncols))
        if nrows > 1 and ncols > 1:
            return fig, tuple(tuple(_FakeAxes() for _ in range(ncols)) for _ in range(nrows))
        return fig, _FakeAxes()

    fake_plt.subplots = _fake_subplots  # type: ignore[attr-defined]
    fake_plt.close = lambda *_a, **_k: None  # type: ignore[attr-defined]

    fake_lines = types.ModuleType("matplotlib.lines")
    fake_lines.Line2D = lambda *_a, **_k: object()  # type: ignore[attr-defined]

    fake_patches = types.ModuleType("matplotlib.patches")
    fake_patches.Patch = lambda *_a, **_k: object()  # type: ignore[attr-defined]

    return {
        "matplotlib": fake_mpl,
        "matplotlib.pyplot": fake_plt,
        "matplotlib.lines": fake_lines,
        "matplotlib.patches": fake_patches,
    }


class Topic10CompleteSparsePlotsTests(unittest.TestCase):
    def test_ast_no_heavy_top_level_or_prep_imports(self) -> None:
        source = PLOT_SCRIPT.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(PLOT_SCRIPT))
        forbidden_roots = {"matplotlib", "numpy", "scipy", "h5py", "torch"}
        always_forbidden = {"numpy", "scipy", "h5py", "torch"}
        render_funcs = {
            "_render_figure1",
            "_render_figure2",
            "_render_figure3",
            "generate_all_figures",
        }

        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in render_funcs:
                for child in ast.walk(node):
                    if isinstance(child, ast.Import):
                        for alias in child.names:
                            self.assertNotIn(alias.name.split(".")[0], always_forbidden)
                    elif isinstance(child, ast.ImportFrom) and child.module:
                        self.assertNotIn(child.module.split(".")[0], always_forbidden)
                continue

            for child in ast.walk(node):
                if isinstance(child, ast.Import):
                    for alias in child.names:
                        self.assertNotIn(
                            alias.name.split(".")[0],
                            forbidden_roots,
                            f"Forbidden top-level/prep import: {alias.name}",
                        )
                elif isinstance(child, ast.ImportFrom) and child.module:
                    self.assertNotIn(
                        child.module.split(".")[0],
                        forbidden_roots,
                        f"Forbidden top-level/prep from-import: {child.module}",
                    )

    def test_cli_help_and_import_succeed_with_heavy_modules_blocked(self) -> None:
        code = """import importlib.abc, sys
class BlockHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy', 'scipy', 'h5py', 'matplotlib'}:
            raise AssertionError(f'Forbidden heavy import during CLI --help: {fullname}')
sys.meta_path.insert(0, BlockHeavy())
from scripts.remote_workflow.topic10_complete_sparse_plots import build_arg_parser, main
parser = build_arg_parser()
args = parser.parse_args(['--dpi', '300'])
assert args.dpi == 300
try:
    main(['--help'])
except SystemExit as exc:
    assert exc.code == 0
"""
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=PROJECT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_figure_filenames_and_formatting_guards(self) -> None:
        self.assertEqual(
            FIGURE_FILENAMES,
            (
                "topic10-complete-methods-degradation.png",
                "topic10-complete-zone-and-bias.png",
                "topic10-protocol-sensitivity-and-budget.png",
            ),
        )
        self.assertEqual(format_signed_no_neg_zero(-5.96e-8, decimals=1), "0.0")
        self.assertEqual(format_signed_no_neg_zero(-0.04, decimals=1), "0.0")
        self.assertEqual(format_signed_no_neg_zero(0.04, decimals=1), "0.0")
        self.assertEqual(format_signed_no_neg_zero(-1.26, decimals=1, suffix=" m"), "-1.3 m")
        self.assertEqual(format_signed_no_neg_zero(3.44, decimals=1, suffix=" m"), "+3.4 m")
        self.assertEqual(format_unsigned_no_neg_zero(-1.0e-9, decimals=1), "0.0")
        self.assertEqual(format_unsigned_no_neg_zero(-0.04, decimals=1), "0.0")
        self.assertEqual(format_param_count(169840), "0.17M")
        self.assertEqual(format_param_count(40502545), "40.5M")
        self.assertEqual(format_param_count(30025893), "30.0M")
        self.assertEqual(format_param_count(12351491), "12.4M")
        self.assertEqual(format_pretrain_summary("none", 0, 0), "0 sim")
        self.assertEqual(format_pretrain_summary("kraken_sim", 47817, 20), "47.8k sim (20ep)")
        self.assertEqual(format_pretrain_summary("dual_env_sim_pairs", 32400, 200), "32.4k sim pairs (200ep)")

    def test_refuses_non_pass_summary_and_missing_required_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sdir = _create_synthetic_topic10_summary_dir(tmp_path / "t10")
            t09_dir = _create_synthetic_topic09_summary_dir(tmp_path / "t09")

            # Non-PASS Topic 10 summary.json
            bad = json.loads((sdir / "summary.json").read_text(encoding="utf-8"))
            bad["status"] = "FAIL"
            (sdir / "summary.json").write_text(json.dumps(bad), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "non-PASS"):
                load_summary_inputs(sdir)

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = main(
                    [
                        "--summary-dir",
                        str(sdir),
                        "--topic09-summary-dir",
                        str(tmp_path / "missing_t09"),
                        "--output-dir",
                        str(tmp_path / "out"),
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("non-PASS", err_buf.getvalue())

            # Restore Topic 10 PASS; corrupt Topic 09 summary.json -> also rejected
            bad["status"] = "PASS"
            (sdir / "summary.json").write_text(json.dumps(bad), encoding="utf-8")
            bad09 = json.loads((t09_dir / "summary.json").read_text(encoding="utf-8"))
            bad09["status"] = "FAIL"
            (t09_dir / "summary.json").write_text(json.dumps(bad09), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-PASS"):
                load_summary_inputs(sdir, topic09_summary_dir=t09_dir)

            # Invalid DPI guard
            with self.assertRaisesRegex(ValueError, "dpi"):
                generate_all_figures(sdir, tmp_path / "out", dpi=30)

            # Missing required CSV file -> FileNotFoundError
            for req_name in REQUIRED_SUMMARY_FILES:
                if req_name == "summary.json":
                    continue
                sub = _create_synthetic_topic10_summary_dir(tmp_path / f"miss_{req_name}")
                (sub / req_name).unlink()
                with self.assertRaises(FileNotFoundError):
                    load_summary_inputs(sub)

    def test_prepare_figures_full4_with_and_without_topic09(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sdir = _create_synthetic_topic10_summary_dir(tmp_path / "t10", mode="full4")
            t09_dir = _create_synthetic_topic09_summary_dir(tmp_path / "t09")

            # Case 1: With Topic 09 adapted references
            inputs_with = load_summary_inputs(sdir, topic09_summary_dir=t09_dir)
            self.assertIsNotNone(inputs_with["topic09_refs"])

            fig1 = prepare_figure1_data(inputs_with)
            self.assertEqual(fig1["active_densities"], list(DENSITIES))
            self.assertTrue(fig1["topic09_available"])
            self.assertEqual(len(fig1["macro_panel"]["curves"]), 4)
            self.assertEqual(len(fig1["macro_panel"]["adapted_refs"]), 4)
            # Verify paired panel captures Macro overtake (LD_Paper at 12.5%)
            self.assertTrue(fig1["paired_panel"]["any_overtake"])
            ld_ser = next(s for s in fig1["paired_panel"]["series"] if s["comparator"] == "LD_Paper")
            self.assertTrue(ld_ser["overtake_flags"][-1])
            # Verify Q1 panel captures ACA_Author overtake at 100%
            q1_overtakes = fig1["quadrant_panels"]["Q1"]["overtakes"]
            self.assertTrue(any("ACA_Author" in ov and "100%" in ov for ov in q1_overtakes))

            # Figure 2 checks
            fig2 = prepare_figure2_data(inputs_with)
            self.assertEqual(len(fig2["models"]), 4)
            cpk_f2 = fig2["models"][0]
            self.assertEqual(cpk_f2["model"], "CPK-Net")
            # Near-zero mid bias at 12.5% must format as "0.0", never "-0.0"
            self.assertEqual(cpk_f2["densities"]["12.5%"]["zone_bias_labels"][1], "0.0")
            for m in fig2["models"]:
                for d in ("100%", "12.5%"):
                    for lbl in m["densities"][d]["zone_bias_labels"]:
                        self.assertNotIn("-0.0", lbl)
                    self.assertTrue(str(m["densities"][d]["bias_energy_share_pct_label"]).endswith("%"))

            # Figure 3 checks (with Topic 09)
            fig3 = prepare_figure3_data(inputs_with)
            self.assertTrue(fig3["panel_a"]["topic09_available"])
            self.assertEqual(len(fig3["panel_a"]["entries"]), 8)  # CPK + 3*(Complete+Adapted) + NiuFNN
            self.assertEqual(len(fig3["panel_a"]["fidelity_deltas"]), 3)

            # Panel (b) budget verification
            tr_map = {t["model"]: t for t in fig3["panel_b"]["trajectories"]}
            self.assertEqual(tr_map["CPK-Net"]["param_label"], "0.17M")
            self.assertEqual(tr_map["ACA_Author"]["param_label"], "40.5M")
            self.assertEqual(tr_map["LD_Paper"]["param_label"], "30.0M")
            self.assertEqual(tr_map["MTCL_Paper"]["param_label"], "12.4M")
            self.assertTrue(tr_map["MTCL_Paper"]["points"][-1]["any_full_batch_degenerated"])
            self.assertEqual(tr_map["MTCL_Paper"]["points"][-1]["n_degenerated_protocols"], 4)
            self.assertTrue(tr_map["LD_Paper"]["points"][-1]["any_full_batch_degenerated"])
            self.assertEqual(tr_map["LD_Paper"]["points"][-1]["n_degenerated_protocols"], 1)
            self.assertFalse(tr_map["CPK-Net"]["points"][-1]["any_full_batch_degenerated"])
            self.assertIn("30.4%", str(fig3["panel_b"]["retention_note"]))

            # Panel (c) Q1/Q2 window sensitivity verification
            win_entries = fig3["panel_c"]["entries"]
            self.assertEqual([e["density"] for e in win_entries], list(DENSITIES))
            self.assertEqual(win_entries[0]["Q1"]["window_tag"], "640\u2192630 (\u2229630)")
            self.assertEqual(win_entries[0]["Q2"]["window_tag"], "560\u2192550 (\u2229550)")
            self.assertEqual(win_entries[0]["Q1"]["delta_label"], "0.0")  # -1e-9 guard
            self.assertEqual(win_entries[0]["regime_tag"], "10-window purge only")
            self.assertEqual(win_entries[-1]["Q1"]["window_tag"], "81\u219280 (\u222924)")
            self.assertEqual(win_entries[-1]["Q2"]["window_tag"], "71\u219270 (\u222921)")
            self.assertEqual(win_entries[-1]["regime_tag"], "gap + re-subsampling protocol delta")

            # Case 2: Without Topic 09 (omitted and nonexistent path both degrade cleanly)
            for absent_t09 in (None, tmp_path / "does_not_exist"):
                inputs_no = load_summary_inputs(sdir, topic09_summary_dir=absent_t09)
                self.assertIsNone(inputs_no["topic09_refs"])
                fig1_no = prepare_figure1_data(inputs_no)
                self.assertFalse(fig1_no["topic09_available"])
                self.assertEqual(fig1_no["macro_panel"]["adapted_refs"], [])
                fig3_no = prepare_figure3_data(inputs_no)
                self.assertFalse(fig3_no["panel_a"]["topic09_available"])
                self.assertEqual(len(fig3_no["panel_a"]["entries"]), 4)  # 4 complete methods only
                self.assertEqual(fig3_no["panel_a"]["fidelity_deltas"], [])

    def test_endpoints_mode_and_real_topic09_readonly_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sdir_ep = _create_synthetic_topic10_summary_dir(
                tmp_path / "t10_ep",
                mode="endpoints",
                include_complete_matrix=False,
            )
            t09_path = DEFAULT_TOPIC09_SUMMARY_DIR if DEFAULT_TOPIC09_SUMMARY_DIR.is_dir() else None
            inputs_ep = load_summary_inputs(sdir_ep, topic09_summary_dir=t09_path)
            self.assertEqual(inputs_ep["complete_methods_matrix"], [])

            fig1_ep = prepare_figure1_data(inputs_ep)
            self.assertEqual(fig1_ep["active_densities"], ["100%", "12.5%"])
            if t09_path is not None:
                self.assertTrue(fig1_ep["topic09_available"])
                aca_ref = next(r for r in fig1_ep["macro_panel"]["adapted_refs"] if r["variant"] == "ACA_Paper")
                self.assertEqual(len(aca_ref["means_m"]), 2)
                self.assertAlmostEqual(aca_ref["means_m"][0], 143.75352, places=3)
                self.assertAlmostEqual(aca_ref["means_m"][1], 214.72491, places=3)

            fig2_ep = prepare_figure2_data(inputs_ep)
            self.assertEqual(len(fig2_ep["models"]), 4)

            fig3_ep = prepare_figure3_data(inputs_ep)
            self.assertEqual(fig3_ep["panel_c"]["densities"], ["100%", "12.5%"])

    def test_headless_render_pipeline_with_and_without_topic09_and_endpoints(self) -> None:
        recorded_texts: list[str] = []
        recorded_titles: list[str] = []
        recorded_ticks: list[str] = []
        fake_modules = _build_fake_matplotlib_modules(recorded_texts, recorded_titles, recorded_ticks)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sdir_full = _create_synthetic_topic10_summary_dir(tmp_path / "full4", mode="full4")
            sdir_ep = _create_synthetic_topic10_summary_dir(tmp_path / "ep", mode="endpoints")
            t09_dir = _create_synthetic_topic09_summary_dir(tmp_path / "t09")

            with mock.patch.dict(sys.modules, fake_modules):
                written_with = generate_all_figures(sdir_full, tmp_path / "out_with", topic09_summary_dir=t09_dir, dpi=300)
                self.assertEqual([p.name for p in written_with], list(FIGURE_FILENAMES))
                for p in written_with:
                    self.assertTrue(p.is_file())

                written_no = generate_all_figures(sdir_full, tmp_path / "out_no", topic09_summary_dir=None, dpi=300)
                self.assertEqual([p.name for p in written_no], list(FIGURE_FILENAMES))

                written_ep = generate_all_figures(sdir_ep, tmp_path / "out_ep", topic09_summary_dir=t09_dir, dpi=300)
                self.assertEqual([p.name for p in written_ep], list(FIGURE_FILENAMES))

        joined_all = "\n".join(recorded_texts + recorded_titles + recorded_ticks)
        self.assertNotIn("-0.0", joined_all)
        self.assertIn("640\u2192630 (\u2229630)", joined_all)
        self.assertIn("560\u2192550 (\u2229550)", joined_all)
        self.assertIn("81\u219280 (\u222924)", joined_all)
        self.assertIn("71\u219270 (\u222921)", joined_all)
        self.assertIn("10-window", joined_all)
        self.assertIn("gap + re-subsampling", joined_all)
        self.assertIn("1 step/ep", joined_all)
        self.assertIn("Overtakes CPK-Net", joined_all)
        self.assertIn("share the same 700 forward held-out tests", joined_all)

    def test_end_to_end_png_rendering_300dpi_when_matplotlib_available(self) -> None:
        if importlib.util.find_spec("matplotlib") is None:
            self.skipTest("matplotlib is not installed in this Python environment")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sdir = _create_synthetic_topic10_summary_dir(tmp_path / "synth_t10", mode="full4")
            t09_dir = _create_synthetic_topic09_summary_dir(tmp_path / "synth_t09")

            # With Topic 09 adapted references at 300 DPI
            out_with = tmp_path / "figures_with_t09"
            written_with = generate_all_figures(sdir, out_with, topic09_summary_dir=t09_dir, dpi=300)
            self.assertEqual([p.name for p in written_with], list(FIGURE_FILENAMES))
            for p in written_with:
                self.assertTrue(p.is_file(), f"Missing rendered PNG: {p}")
                raw = p.read_bytes()
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(raw), 4096)
                meta = _read_png_metadata_stdlib(raw)
                self.assertGreater(int(meta["width"]), 1000)
                self.assertGreater(int(meta["height"]), 500)
                self.assertIsNotNone(meta["dpi_x"], f"Missing pHYs DPI chunk in {p.name}")
                self.assertAlmostEqual(float(meta["dpi_x"]), 300.0, delta=1.5)
                self.assertAlmostEqual(float(meta["dpi_y"]), 300.0, delta=1.5)

            # Without Topic 09 adapted references (degraded mode)
            out_without = tmp_path / "figures_no_t09"
            written_without = generate_all_figures(sdir, out_without, topic09_summary_dir=None, dpi=300)
            self.assertEqual([p.name for p in written_without], list(FIGURE_FILENAMES))
            for p in written_without:
                raw = p.read_bytes()
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(raw), 4096)


if __name__ == "__main__":
    unittest.main()
