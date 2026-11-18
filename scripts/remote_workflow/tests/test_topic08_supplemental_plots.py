"""Pure-stdlib unit tests for Topic 08 supplemental figure data preparation and CLI contracts."""
from __future__ import annotations

import array
import ast
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile

from scripts.remote_workflow.topic08_supplemental_plots import (
    DEFAULT_SUMMARY_DIR,
    DENSITIES,
    FIGURE_FILENAMES,
    LEGACY_FIGURE_FILENAMES,
    LOO_VARIANT_SPECS,
    STRIATION_STRATA_ORDER,
    _read_npz_float2d_stdlib,
    build_arg_parser,
    format_signed_no_neg_zero,
    generate_all_figures,
    load_summary_inputs,
    main,
    prepare_figure1_data,
    prepare_figure2_data,
    prepare_figure3_data,
    prepare_figure4_data,
)

PROJECT = Path(__file__).resolve().parents[3]
PLOT_SCRIPT = PROJECT / "scripts" / "remote_workflow" / "topic08_supplemental_plots.py"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_npy_v1_float32(rows: int, cols: int, values: list[float]) -> bytes:
    header_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}"
    raw_hdr = header_dict.encode("latin1")
    pad_len = (16 - ((10 + len(raw_hdr) + 1) % 16)) % 16
    padded_hdr = raw_hdr + (b" " * pad_len) + b"\n"
    buf = array.array("f", values)
    if struct.pack("<H", 1) != struct.pack("=H", 1):
        buf.byteswap()
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(padded_hdr)) + padded_hdr + buf.tobytes()


def _stat_m(val_m: float, sd_m: float = 1.0) -> dict[str, object]:
    return {"n": 3, "mean_m": val_m, "sd_m": sd_m, "mean_km": val_m / 1000.0, "sd_km": sd_m / 1000.0}


def _create_minimal_topic08_summary_dir(root: Path, *, include_per_sample: bool = False) -> Path:
    """Create a self-contained synthetic Topic 08 summary + internal_diagnostics directory."""
    diag = root / "internal_diagnostics"
    diag.mkdir(parents=True, exist_ok=True)

    # 1. summary.json
    db_rows = []
    variants = (
        "complex_BridgeProtoNet",
        "complex_FreqConformer_LD",
        "wo_bc_backbone",
        "audio_ProtoKernelNet",
        "complex_FreqResNet",
        "complex_ConformerProtoNet",
    )
    for scope in ("SCM_Q1_Q4", "Q1_Q5"):
        for idx, var in enumerate(variants):
            db_rows.append(
                {
                    "scope": scope,
                    "variant": var,
                    "display_label": var,
                    "complete_4density_bs16": True,
                    "complete_4density_bs64": True,
                    "bs16_mae": {d: _stat_m(80.0 + idx * 4.0 + di * 3.0) for di, d in enumerate(DENSITIES)},
                    "bs64_mae": {d: _stat_m(83.0 + idx * 5.0 + di * 6.0) for di, d in enumerate(DENSITIES)},
                }
            )

    loo_rows = []
    for ratio, full16, full64 in (("100%", 80.17, 82.76), ("12.5%", 92.05, 93.05)):
        loo_rows.append(
            {
                "scope": "SCM_Q1_Q4",
                "stride": 1 if ratio == "100%" else 8,
                "nominal_ratio": ratio,
                "variant": "complex_BridgeProtoNet",
                "label": "Full: complex_BridgeProtoNet",
                "mae_bs16": _stat_m(full16),
                "mae_bs64": _stat_m(full64),
                "delta_vs_full_bs16": _stat_m(0.0),
                "delta_vs_full_bs64": _stat_m(0.0),
            }
        )
        for vi, (var, lbl) in enumerate(LOO_VARIANT_SPECS):
            d16 = -2.8 + vi * 1.6
            d64 = -0.5 + vi * 2.1
            loo_rows.append(
                {
                    "scope": "SCM_Q1_Q4",
                    "stride": 1 if ratio == "100%" else 8,
                    "nominal_ratio": ratio,
                    "variant": var,
                    "label": lbl,
                    "mae_bs16": _stat_m(full16 + d16),
                    "mae_bs64": _stat_m(full64 + d64),
                    "delta_vs_full_bs16": _stat_m(d16),
                    "delta_vs_full_bs64": _stat_m(d64),
                }
            )

    ren_rows = []
    for scope in ("Q1", "Q2", "Q3", "Q4", "Q5", "SCM_Q1_Q4", "Q1_Q5"):
        for ratio in ("25%", "12.5%"):
            is_q4_25 = scope == "Q4" and ratio == "25%"
            ren_rows.append(
                {
                    "scope": scope,
                    "method": "RBD" if scope == "Q5" else "SCM",
                    "stride": 4 if ratio == "25%" else 8,
                    "nominal_ratio": ratio,
                    "complete_2x2": True,
                    "batchnorm_bs64": {"mae": _stat_m(74.78 if is_q4_25 else 92.0)},
                    "batchnorm_bs16": {"mae": _stat_m(75.42 if is_q4_25 else 90.0)},
                    "renorm_bs64": {"mae": _stat_m(76.46 if is_q4_25 else 91.0)},
                    "renorm_bs16": {"mae": _stat_m(68.62 if is_q4_25 else 87.5)},
                    "bridge_a_bs64": {"mae": _stat_m(79.02 if is_q4_25 else 92.5)},
                    "bridge_a_bs16": {"mae": _stat_m(76.80 if is_q4_25 else 90.4)},
                    "effect_mae_renorm_at_bs16": _stat_m(-6.79 if is_q4_25 else -2.5),
                    "interaction_I_mae": _stat_m(-8.47 if is_q4_25 else -1.2),
                }
            )

    summary_obj = {
        "schema_version": 1,
        "status": "PASS",
        "pack": "base_pack",
        "bs16_dense_baselines": {"present": True, "rows": db_rows},
        "bs16_loo_symmetry": {"present": True, "rows": loo_rows},
        "renorm_factorial": {"present": True, "complete_2x2_present": True, "rows": ren_rows},
    }
    (root / "summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
    (diag / "task84_summary.json").write_text(
        json.dumps({"n_diagnosed_runs": 64, "n_skipped_missing": 0, "max_parity_abs_diff": 0.0}),
        encoding="utf-8",
    )

    # 2. run_diagnostics.csv
    rd_rows = [
        {"run_id": "run_q1_100_16_full", "quadrant": "Q1", "density": "100%", "batch_size": "16", "variant": "Full", "seed": "2026"},
        {"run_id": "run_q4_100_16_full", "quadrant": "Q4", "density": "100%", "batch_size": "16", "variant": "Full", "seed": "2026"},
        {"run_id": "run_q4_125_16_full", "quadrant": "Q4", "density": "12.5%", "batch_size": "16", "variant": "Full", "seed": "2026"},
        {"run_id": "run_q4_125_16_worc", "quadrant": "Q4", "density": "12.5%", "batch_size": "16", "variant": "wo_radial_clean", "seed": "2026"},
    ]
    _write_csv(diag / "run_diagnostics.csv", ["run_id", "quadrant", "density", "batch_size", "variant", "seed"], rd_rows)

    # 3. analysis_1
    a1_rows = []
    for quad, den, bs in (("Q1", "100%", "64"), ("Q4", "12.5%", "64"), ("Q4", "12.5%", "16")):
        for b_idx, rbin in enumerate(("[0,1)", "[1,2)", "[2,3]")):
            a1_rows.append(
                {
                    "quadrant": quad,
                    "density": den,
                    "batch_size": bs,
                    "slice_type": "range_bin",
                    "slice_value": rbin,
                    "delta_mae_km_mean": str(0.002 + 0.005 * b_idx),
                    "full_rad_penalty_within_100m_mean": "1.42" if (quad == "Q4" and rbin == "[2,3]") else "0.85",
                    "full_rad_penalty_within_100m_sd": "0.05",
                    "full_rad_penalty_nearest_mean": "1.42" if (quad == "Q4" and rbin == "[2,3]") else "0.80",
                    "full_nearest_e_diff_mean": str(-1.2 - 0.8 * b_idx),
                    "full_nearest_e_diff_sd": "0.25",
                }
            )
    _write_csv(
        diag / "analysis_1_radial_clean_paired_contrasts.csv",
        [
            "quadrant",
            "density",
            "batch_size",
            "slice_type",
            "slice_value",
            "delta_mae_km_mean",
            "full_rad_penalty_within_100m_mean",
            "full_rad_penalty_within_100m_sd",
            "full_rad_penalty_nearest_mean",
            "full_nearest_e_diff_mean",
            "full_nearest_e_diff_sd",
        ],
        a1_rows,
    )

    # 4. analysis_2 (8 strata x 2 directions x 4 densities = 64 cells at bs=16, n_runs=3 each -> n=24/stratum)
    a2_rows = []
    for s_idx, (bw, win, mth) in enumerate(STRIATION_STRATA_ORDER):
        for direction in ("before", "after"):
            for den in DENSITIES:
                a2_rows.append(
                    {
                        "group_level": "cell",
                        "bandwidth": bw,
                        "window": win,
                        "method": mth,
                        "direction": direction,
                        "density": den,
                        "batch_size": "16",
                        "variant": "Full",
                        "n_runs": "3",
                        "mae_km_mean": str(0.06814 + 0.010 * s_idx),
                        "str_nw_abs_err_km_mean": str(0.05927 + 0.012 * s_idx),
                        "convex_hull_abs_err_km_mean": str(0.06969 + 0.010 * s_idx),
                    }
                )
    _write_csv(
        diag / "analysis_2_contrast_striation_scales.csv",
        [
            "group_level",
            "bandwidth",
            "window",
            "method",
            "direction",
            "density",
            "batch_size",
            "variant",
            "n_runs",
            "mae_km_mean",
            "str_nw_abs_err_km_mean",
            "convex_hull_abs_err_km_mean",
        ],
        a2_rows,
    )

    # 5. analysis_3
    a3_rows = []
    for den, bs, var, p_km, b_km, l_km, w_ld in (
        ("100%", "16", "Full", 0.0554, 0.0531, 0.0501, 0.251),
        ("25%", "64", "wo_batch_renorm", 0.0665, 0.0748, 0.2615, 0.052),
        ("25%", "16", "wo_batch_renorm", 0.0723, 0.0754, 0.1431, 0.052),
        ("25%", "64", "Full", 0.0682, 0.0765, 0.2622, 0.052),
        ("25%", "16", "Full", 0.0680, 0.0686, 0.0856, 0.052),
        ("12.5%", "16", "Full", 0.0735, 0.0735, 0.3327, 0.0),
    ):
        a3_rows.append(
            {
                "quadrant": "Q4",
                "regime_type": "overall",
                "density": den,
                "batch_size": bs,
                "variant": var,
                "proto_abs_err_km_mean": str(p_km),
                "mae_km_mean": str(b_km),
                "ld_abs_err_km_mean": str(l_km),
                "w_ld_mean": str(w_ld),
            }
        )
    _write_csv(
        diag / "analysis_3_regime_saturation.csv",
        ["quadrant", "regime_type", "density", "batch_size", "variant", "proto_abs_err_km_mean", "mae_km_mean", "ld_abs_err_km_mean", "w_ld_mean"],
        a3_rows,
    )

    # 6. analysis_4
    a4_rows = []
    for quad in ("Q1", "Q4"):
        for di, den in enumerate(DENSITIES):
            for var in ("Full", "wo_radial_clean"):
                for ztype, zval in (("overall", "all"), ("range_zone", "far")):
                    a4_rows.append(
                        {
                            "quadrant": quad,
                            "density": den,
                            "batch_size": "16",
                            "variant": var,
                            "zone_type": ztype,
                            "zone_value": zval,
                            "support_valid_count_mean": str(480 // (2**di)),
                            "top5_weight_sum_mean": str(0.10 + 0.14 * di),
                            "within_100m_weight_mean": str(0.65 - 0.04 * di),
                            "support_hull_outside_dist_km_mean": "0.0",
                            "inward_pull_km_mean": str(0.0473 + 0.015 * di),
                        }
                    )
    _write_csv(
        diag / "analysis_4_attention_structure.csv",
        [
            "quadrant",
            "density",
            "batch_size",
            "variant",
            "zone_type",
            "zone_value",
            "support_valid_count_mean",
            "top5_weight_sum_mean",
            "within_100m_weight_mean",
            "support_hull_outside_dist_km_mean",
            "inward_pull_km_mean",
        ],
        a4_rows,
    )

    # 7. analysis_5
    a5_rows = []
    for mth, sign in (("SCM", -1.0), ("RBD", 1.0)):
        for direction in ("before", "after"):
            for bi, rbin in enumerate(("exact_1.0", "mid_(0.45,1.0)", "low_(0,0.45]", "exact_0.0")):
                gate_v = -5.96e-8 if rbin == "exact_0.0" else (0.016 if mth == "SCM" else 0.002)
                a5_rows.append(
                    {
                        "match_mode": "same_cell_rho_bin",
                        "bandwidth": "f64",
                        "direction": direction,
                        "method": mth,
                        "rho_bin": rbin,
                        "batch_size": "16",
                        "n_paired_seeds": "3",
                        "delta_abs_err_km_s9_minus_s1_mean": str(sign * (0.022 + 0.008 * bi)),
                        "delta_abs_err_km_s9_minus_s1_sd": "0.004",
                        "delta_ld_gate_sigmoid_s9_minus_s1_mean": str(gate_v),
                        "delta_ld_gate_sigmoid_s9_minus_s1_sd": "0.001",
                        "delta_freq_coh_s9_minus_s1_mean": "0.148" if mth == "SCM" else "0.003",
                        "delta_spatial_coh_s9_minus_s1_mean": "-0.174" if mth == "SCM" else "-0.003",
                    }
                )
        for rbin, d_km in (("exact_0.6907", sign * 0.015), ("exact_0.2924", sign * 0.040)):
            a5_rows.append(
                {
                    "match_mode": "pooled_exact_rho",
                    "bandwidth": "f64",
                    "direction": "POOLED_DIRECTIONS",
                    "method": mth,
                    "rho_bin": rbin,
                    "batch_size": "16",
                    "n_paired_seeds": "3",
                    "delta_abs_err_km_s9_minus_s1_mean": str(d_km),
                    "delta_abs_err_km_s9_minus_s1_sd": "0.005",
                    "delta_ld_gate_sigmoid_s9_minus_s1_mean": "0.012",
                    "delta_ld_gate_sigmoid_s9_minus_s1_sd": "0.001",
                    "delta_freq_coh_s9_minus_s1_mean": "0.169" if mth == "SCM" else "0.022",
                    "delta_spatial_coh_s9_minus_s1_mean": "-0.164" if mth == "SCM" else "-0.003",
                }
            )
    _write_csv(
        diag / "analysis_5_s1_vs_s9_matched_rho_sup.csv",
        [
            "match_mode",
            "bandwidth",
            "direction",
            "method",
            "rho_bin",
            "batch_size",
            "n_paired_seeds",
            "delta_abs_err_km_s9_minus_s1_mean",
            "delta_abs_err_km_s9_minus_s1_sd",
            "delta_ld_gate_sigmoid_s9_minus_s1_mean",
            "delta_ld_gate_sigmoid_s9_minus_s1_sd",
            "delta_freq_coh_s9_minus_s1_mean",
            "delta_spatial_coh_s9_minus_s1_mean",
        ],
        a5_rows,
    )

    if include_per_sample:
        ps_dir = diag / "per_sample"
        w_dir = diag / "weights"
        ps_dir.mkdir(parents=True, exist_ok=True)
        w_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(
            ps_dir / "run_q4_125_16_full_samples.csv",
            ["target_km", "nearest_true_range_e_diff", "abs_err_km"],
            [
                {"target_km": "1.05", "nearest_true_range_e_diff": "-1.2", "abs_err_km": "0.045"},
                {"target_km": "1.85", "nearest_true_range_e_diff": "-3.1", "abs_err_km": "0.120"},
            ],
        )
        _write_csv(
            ps_dir / "run_q4_125_16_worc_samples.csv",
            ["target_km", "nearest_true_range_e_diff", "abs_err_km"],
            [
                {"target_km": "1.05", "nearest_true_range_e_diff": "-1.2", "abs_err_km": "0.050"},
                {"target_km": "1.85", "nearest_true_range_e_diff": "-3.1", "abs_err_km": "0.095"},
            ],
        )
        # Create 4 tiny valid .npz weight matrices (4 queries x 25 support prototypes, uniform 0.04 weights)
        npy_bytes = _write_npy_v1_float32(4, 25, [1.0 / 25.0] * 100)
        for rid in ("run_q1_100_16_full", "run_q4_100_16_full", "run_q4_125_16_full", "run_q4_125_16_worc"):
            with zipfile.ZipFile(w_dir / f"{rid}_weights.npz", "w") as zf:
                zf.writestr("weights.npy", npy_bytes)

    return root


class Topic08SupplementalPlotsTests(unittest.TestCase):
    def test_ast_top_level_and_data_prep_have_zero_heavy_imports(self) -> None:
        source = PLOT_SCRIPT.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(PLOT_SCRIPT))
        forbidden_roots = {"matplotlib", "numpy", "scipy", "torch", "h5py"}
        render_funcs = {
            "_render_figure1",
            "_render_figure2",
            "_render_figure3",
            "_render_figure4",
            "generate_all_figures",
        }

        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in render_funcs:
                # Even inside render functions, numpy/scipy/torch/h5py remain forbidden
                for child in ast.walk(node):
                    if isinstance(child, ast.Import):
                        for alias in child.names:
                            self.assertNotIn(alias.name.split(".")[0], {"numpy", "scipy", "torch", "h5py"})
                    elif isinstance(child, ast.ImportFrom) and child.module:
                        self.assertNotIn(child.module.split(".")[0], {"numpy", "scipy", "torch", "h5py"})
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
from scripts.remote_workflow.topic08_supplemental_plots import build_arg_parser
parser = build_arg_parser()
args = parser.parse_args(['--dpi', '300'])
assert args.dpi == 300
assert args.mirror_legacy_dir is None
"""
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=PROJECT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_negative_zero_formatting_and_visual_contract_guards(self) -> None:
        self.assertEqual(format_signed_no_neg_zero(-5.960464477539063e-08, decimals=3), "0.000")
        self.assertEqual(format_signed_no_neg_zero(0.00016, decimals=3), "0.000")
        self.assertEqual(format_signed_no_neg_zero(0.01625, decimals=3), "+0.016")
        self.assertEqual(format_signed_no_neg_zero(-0.1742, decimals=3), "-0.174")

        source = PLOT_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("(pen=", source)
        self.assertNotIn("(p={", source)
        self.assertIn("ax_b.set_ylim(-10.5, 6.2)", source)
        self.assertIn("[1, 5, 10, 15, 20]", source)
        self.assertIn("ax_c.bar(", source)
        self.assertNotIn("ax_c.plot([x - 0.5", source)
        # Verify _render_figure4 never calls ax_c.plot(...) on discrete gate regimes
        tree = ast.parse(source, filename=str(PLOT_SCRIPT))
        fn4 = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_render_figure4")
        ax_c_methods = [
            call.func.attr
            for call in ast.walk(fn4)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "ax_c"
        ]
        self.assertIn("bar", ax_c_methods)
        self.assertNotIn("plot", ax_c_methods)
        self.assertEqual(
            FIGURE_FILENAMES,
            (
                "topic08-bs16-dense-and-loo-symmetry.png",
                "topic08-renorm-2x2-and-q4-regime.png",
                "topic08-radial-clean-and-striation-mechanisms.png",
                "topic08-s1-vs-s9-matched-rho-sup.png",
            ),
        )
        self.assertEqual(
            LEGACY_FIGURE_FILENAMES,
            (
                "topic08_bs16_dense_and_loo_symmetry.png",
                "topic08_renorm_2x2_and_q4_regime.png",
                "topic08_radial_clean_and_striation_mechanisms.png",
                "topic08_s1_vs_s9_matched_rho_sup.png",
            ),
        )

    def test_rejects_non_pass_summary_and_handles_missing_per_sample_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = _create_minimal_topic08_summary_dir(Path(tmp) / "synth_fallback", include_per_sample=False)
            inputs = load_summary_inputs(sdir)
            fig3 = prepare_figure3_data(inputs)
            self.assertIsNone(fig3["panel_b_scatter"])
            self.assertEqual(fig3["panel_c_topk"], [])
            self.assertEqual(len(fig3["panel_c_density_fallback"]), 4)
            self.assertIn("0.00 m", str(fig3["panel_c_callout"]))
            self.assertIn("inward_pull", str(fig3["panel_c_callout"]))

            # Mutate summary.json status to FAIL -> must raise ValueError
            bad_summary = json.loads((sdir / "summary.json").read_text(encoding="utf-8"))
            bad_summary["status"] = "FAIL"
            (sdir / "summary.json").write_text(json.dumps(bad_summary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-PASS"):
                load_summary_inputs(sdir)
            with contextlib.redirect_stderr(io.StringIO()) as err_buf:
                rc = main(["--summary-dir", str(sdir), "--output-dir", str(Path(tmp) / "out")])
            self.assertEqual(rc, 1)
            self.assertIn("non-PASS", err_buf.getvalue())

    def test_stdlib_npz_reader_and_per_sample_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = _create_minimal_topic08_summary_dir(Path(tmp) / "synth_ps", include_per_sample=True)
            npz_path = sdir / "internal_diagnostics" / "weights" / "run_q4_125_16_full_weights.npz"
            n_r, n_c, buf = _read_npz_float2d_stdlib(npz_path)
            self.assertEqual((n_r, n_c), (4, 25))
            self.assertAlmostEqual(sum(buf), 4.0, places=5)

            inputs = load_summary_inputs(sdir)
            fig3 = prepare_figure3_data(inputs)
            self.assertIsNotNone(fig3["panel_b_scatter"])
            deltas = fig3["panel_b_scatter"]["delta_abs_err_m"]
            self.assertEqual(len(deltas), 2)
            self.assertAlmostEqual(deltas[0], -5.0, places=9)
            self.assertAlmostEqual(deltas[1], 25.0, places=9)
            self.assertEqual(len(fig3["panel_c_topk"]), 4)
            # Uniform 1/25 = 4% per rank -> Top-5 = 20%, Top-20 = 80%
            cum_pct = fig3["panel_c_topk"][0]["cum_mass_pct"]
            self.assertAlmostEqual(cum_pct[0], 4.0, places=4)
            self.assertAlmostEqual(cum_pct[4], 20.0, places=4)
            self.assertAlmostEqual(cum_pct[19], 80.0, places=4)

    def test_audited_topic08_empirical_values_exact(self) -> None:
        if not (DEFAULT_SUMMARY_DIR / "summary.json").is_file():
            self.skipTest(f"Audited Topic 08 summary directory not present at {DEFAULT_SUMMARY_DIR}")

        inputs = load_summary_inputs(DEFAULT_SUMMARY_DIR)
        fig1 = prepare_figure1_data(inputs)
        fig2 = prepare_figure2_data(inputs)
        fig3 = prepare_figure3_data(inputs)
        fig4 = prepare_figure4_data(inputs)

        # Figure 1 assertions: 6 bs=16 curves, 3 with bs=64 dashed, decoupled Full LOO headers
        self.assertEqual(len(fig1["dense_scm_q1_q4"]), 6)
        self.assertEqual(
            [c["variant"] for c in fig1["dense_scm_q1_q4"] if c["include_bs64"]],
            ["complex_BridgeProtoNet", "complex_FreqConformer_LD", "wo_bc_backbone"],
        )
        self.assertEqual(fig1["loo_100pct"]["legend_title"], "Full: 80.17 m (bs=16) / 82.76 m (bs=64)")
        self.assertEqual(fig1["loo_12p5pct"]["legend_title"], "Full: 92.05 m (bs=16) / 93.05 m (bs=64)")

        # Figure 2 assertions: Q4@25% Ren@16 = -6.79 m, I = -8.47 m, and BN vs BR dual-branch MAE
        self.assertAlmostEqual(fig2["panel_a"]["q4_renorm_at_16_m"], -6.79, places=2)
        self.assertAlmostEqual(fig2["panel_a"]["q4_interaction_I_m"], -8.47, places=2)

        pc_by_key = {(g["density"], g["batch_size"], g["variant"]): g for g in fig2["panel_c"]}
        bn16 = pc_by_key[("25%", 16, "wo_batch_renorm")]
        br16 = pc_by_key[("25%", 16, "Full")]
        self.assertAlmostEqual(bn16["proto_mae_m"], 72.30, places=1)
        self.assertAlmostEqual(bn16["blend_mae_m"], 75.42, places=1)
        self.assertAlmostEqual(bn16["ld_mae_m"], 143.13, places=1)
        self.assertAlmostEqual(br16["proto_mae_m"], 67.97, places=1)
        self.assertAlmostEqual(br16["blend_mae_m"], 68.62, places=1)
        self.assertAlmostEqual(br16["ld_mae_m"], 85.55, places=1)

        # Figure 3 assertions: pen=1.42 on Q4@12.5% Far, discrete ticks, and balanced bs=16 n=24 striation
        q4_bs64_a = next(s for s in fig3["panel_a"] if s["quadrant"] == "Q4" and s["batch_size"] == 64)
        self.assertAlmostEqual(q4_bs64_a["deltas_m"][2], 23.47, places=2)
        self.assertAlmostEqual(q4_bs64_a["pens_within_100m"][2], 1.42, places=2)
        self.assertAlmostEqual(q4_bs64_a["pens_nearest"][2], 1.42, places=2)
        self.assertEqual(fig3["panel_c_xticks"], [1, 5, 10, 15, 20])
        self.assertIn("0.00 m", str(fig3["panel_c_callout"]))

        strata = fig3["panel_d_strata"]
        self.assertEqual(len(strata), 8)
        for st in strata:
            self.assertEqual(st["n_runs"], 24)
        f64_s9_scm = strata[0]
        self.assertEqual(f64_s9_scm["flat_label"], "f64 s9 SCM")
        self.assertAlmostEqual(f64_s9_scm["full_mae_m"], 68.14, places=2)
        self.assertAlmostEqual(f64_s9_scm["str_nw_mae_m"], 59.27, places=2)

        # Figure 4 assertions: Same-leg pooled + Cross-leg exact for both SCM and RBD, coherence, no -0.000
        scm_d_mae = [round(v, 1) for v in fig4["same_leg"]["SCM"]["delta_mae_m"]]
        rbd_d_mae = [round(v, 1) for v in fig4["same_leg"]["RBD"]["delta_mae_m"]]
        self.assertEqual(scm_d_mae, [-20.5, -24.9, -44.7, -51.5])
        self.assertEqual(rbd_d_mae, [27.7, 31.7, 35.6, 45.8])

        scm_cl = [round(float(p["delta_mae_m"]), 1) for p in fig4["cross_leg_exact"]["SCM"]]
        rbd_cl = [round(float(p["delta_mae_m"]), 1) for p in fig4["cross_leg_exact"]["RBD"]]
        self.assertEqual(scm_cl, [-14.1, -40.7])
        self.assertEqual(rbd_cl, [44.1, 39.1])

        self.assertAlmostEqual(fig4["coherence"]["SCM"]["delta_freq_coh"], 0.148, places=3)
        self.assertAlmostEqual(fig4["coherence"]["SCM"]["delta_spatial_coh"], -0.174, places=3)
        self.assertAlmostEqual(fig4["coherence"]["RBD"]["delta_freq_coh"], 0.003, places=3)
        self.assertAlmostEqual(fig4["coherence"]["RBD"]["delta_spatial_coh"], -0.003, places=3)

        for mth in ("SCM", "RBD"):
            for lbl in fig4["same_leg"][mth]["delta_gate_labels"]:
                self.assertNotIn("-0.000", lbl)
                self.assertNotIn("+0.000", lbl)
            self.assertEqual(fig4["same_leg"][mth]["delta_gate_labels"][3], "0.000")

    def test_render_pipeline_and_mirror_legacy_via_stub_when_headless(self) -> None:
        if not (DEFAULT_SUMMARY_DIR / "summary.json").is_file():
            self.skipTest(f"Audited Topic 08 summary directory not present at {DEFAULT_SUMMARY_DIR}")

        recorded_texts: list[str] = []
        recorded_titles: list[str] = []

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

            def barh(self, *args: object, **kwargs: object) -> list[object]:
                return [object()]

            def errorbar(self, *args: object, **kwargs: object) -> object:
                return object()

            def scatter(self, *args: object, **kwargs: object) -> object:
                return object()

            def text(self, _x: object, _y: object, s: object, **kwargs: object) -> None:
                recorded_texts.append(str(s))

            def annotate(self, s: object, *args: object, **kwargs: object) -> None:
                recorded_texts.append(str(s))

            def set_title(self, s: object, **kwargs: object) -> None:
                recorded_titles.append(str(s))

            def legend(self, *args: object, **kwargs: object) -> None:
                if "title" in kwargs and kwargs["title"] is not None:
                    recorded_texts.append(str(kwargs["title"]))

            def get_legend_handles_labels(self) -> tuple[list[object], list[str]]:
                return ([], [])

            def twinx(self) -> "_FakeAxes":
                return _FakeAxes()

            def __getattr__(self, _name: str) -> object:
                return lambda *args, **kwargs: None

        class _FakeFig:
            def subplots_adjust(self, **kwargs: object) -> None:
                pass

            def suptitle(self, s: object, **kwargs: object) -> None:
                recorded_titles.append(str(s))

            def legend(self, *args: object, **kwargs: object) -> None:
                if "title" in kwargs and kwargs["title"] is not None:
                    recorded_texts.append(str(kwargs["title"]))

            def colorbar(self, *args: object, **kwargs: object) -> mock.MagicMock:
                return mock.MagicMock()

            def savefig(self, out_path: Path, **kwargs: object) -> None:
                Path(out_path).write_bytes(b"\x89PNG\r\n\x1a\nstub")

        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.use = lambda *_a, **_k: None  # type: ignore[attr-defined]
        fake_mpl.rc_context = lambda *_a, **_k: contextlib.nullcontext()  # type: ignore[attr-defined]

        fake_plt = types.ModuleType("matplotlib.pyplot")

        def _fake_subplots(nrows: int = 1, ncols: int = 1, **kwargs: object) -> tuple[_FakeFig, object]:
            fig = _FakeFig()
            if nrows == 1 and ncols > 1:
                return fig, tuple(_FakeAxes() for _ in range(ncols))
            if nrows > 1 and ncols > 1:
                return fig, tuple(tuple(_FakeAxes() for _ in range(ncols)) for _ in range(nrows))
            return fig, _FakeAxes()

        fake_plt.subplots = _fake_subplots  # type: ignore[attr-defined]
        fake_plt.close = lambda *_a, **_k: None  # type: ignore[attr-defined]

        fake_lines = types.ModuleType("matplotlib.lines")
        fake_lines.Line2D = lambda *_a, **_k: object()  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "figures"
            mirror_dir = tmp_path / "legacy"
            with mock.patch.dict(
                sys.modules,
                {
                    "matplotlib": fake_mpl,
                    "matplotlib.pyplot": fake_plt,
                    "matplotlib.lines": fake_lines,
                },
            ):
                written = generate_all_figures(DEFAULT_SUMMARY_DIR, out_dir, mirror_legacy_dir=mirror_dir, dpi=300)
                self.assertEqual(len(written), 8)
                self.assertEqual([p.name for p in written[:4]], list(FIGURE_FILENAMES))
                self.assertEqual([p.name for p in written[4:]], list(LEGACY_FIGURE_FILENAMES))

                # Also exercise fallback rendering path without per_sample / weights
                sdir_fb = _create_minimal_topic08_summary_dir(tmp_path / "fb", include_per_sample=False)
                written_fb = generate_all_figures(sdir_fb, tmp_path / "out_fb", dpi=300)
                self.assertEqual(len(written_fb), 4)

        joined_texts = "\n".join(recorded_texts)
        joined_titles = "\n".join(recorded_titles)
        self.assertIn("Full: 80.17 m (bs=16) / 82.76 m (bs=64)", joined_texts)
        self.assertIn("Full: 92.05 m (bs=16) / 93.05 m (bs=64)", joined_texts)
        self.assertIn("(pen=1.42)", joined_texts)
        self.assertNotIn("(p=1.42)", joined_texts)
        self.assertIn("59.27", joined_texts)
        self.assertIn("68.14", joined_texts)
        self.assertIn("(Balanced bs=16, n=24/stratum)", joined_titles)
        self.assertNotIn("-0.000", joined_texts)

    def test_end_to_end_png_rendering_when_matplotlib_available(self) -> None:
        if importlib.util.find_spec("matplotlib") is None:
            self.skipTest("matplotlib is not installed in this Python environment")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sdir = _create_minimal_topic08_summary_dir(tmp_path / "synth", include_per_sample=True)
            out_dir = tmp_path / "figures"
            mirror_dir = tmp_path / "legacy"
            written = generate_all_figures(sdir, out_dir, mirror_legacy_dir=mirror_dir, dpi=120)
            self.assertEqual(len(written), 8)
            for p in written:
                self.assertTrue(p.is_file(), f"Missing rendered PNG: {p}")
                raw = p.read_bytes()
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(raw), 4096)

            # Also verify fallback rendering path without per_sample / weights
            shutil.rmtree(sdir / "internal_diagnostics" / "per_sample")
            shutil.rmtree(sdir / "internal_diagnostics" / "weights")
            out_fb = tmp_path / "figures_fb"
            written_fb = generate_all_figures(sdir, out_fb, dpi=120)
            self.assertEqual([p.name for p in written_fb], list(FIGURE_FILENAMES))


if __name__ == "__main__":
    unittest.main()
