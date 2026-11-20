"""Pure-stdlib unit tests for Topic 09 field-baseline plotting and Fig. 4(d) factor prep."""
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
import zipfile

from scripts.remote_workflow.topic09_field_baselines_plots import (
    CORE_FIGURE_FILENAMES,
    DEFAULT_FACTOR_LOGITS_RELPATH,
    DENSITIES,
    FACTOR_LOGITS_REQUIRED_KEYS,
    FIGURE_FILENAMES,
    OPTIONAL_FIG4D_FILENAME,
    QUADRANTS_SCM,
    SCM_ONLY_VARIANTS,
    STRIDES,
    _read_npy_bytes_stdlib,
    _read_npz_arrays_stdlib,
    build_arg_parser,
    format_signed_no_neg_zero,
    format_unsigned_no_neg_zero,
    generate_all_figures,
    load_factor_logits_npz,
    load_summary_inputs,
    main,
    prepare_figure1_data,
    prepare_figure2_data,
    prepare_figure3_data,
    prepare_figure4_data,
)

PROJECT = Path(__file__).resolve().parents[3]
PLOT_SCRIPT = PROJECT / "scripts" / "remote_workflow" / "topic09_field_baselines_plots.py"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _pack_npy_bytes(
    shape: tuple[int, ...],
    values: list[float | int],
    *,
    descr: str = "<f4",
    version: int = 1,
) -> bytes:
    """Create a valid C-contiguous NumPy ``.npy`` v1/v2 payload using pure stdlib."""
    fmt_map = {"<f4": "<f", "<f8": "<d", "<i4": "<i", "<i8": "<q"}
    fmt_char = fmt_map[descr]
    shape_str = "()" if len(shape) == 0 else (f"({shape[0]},)" if len(shape) == 1 else str(shape))
    header_dict = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}"
    raw_hdr = header_dict.encode("latin1")
    if version == 1:
        preamble_len = 10
        pad_len = (16 - ((preamble_len + len(raw_hdr) + 1) % 16)) % 16
        padded_hdr = raw_hdr + (b" " * pad_len) + b"\n"
        preamble = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(padded_hdr))
    elif version == 2:
        preamble_len = 12
        pad_len = (16 - ((preamble_len + len(raw_hdr) + 1) % 16)) % 16
        padded_hdr = raw_hdr + (b" " * pad_len) + b"\n"
        preamble = b"\x93NUMPY\x02\x00" + struct.pack("<I", len(padded_hdr))
    else:
        raise ValueError(f"Unsupported test version {version}")
    payload = struct.pack(f"{fmt_char[0]}{len(values)}{fmt_char[1]}", *values)
    return preamble + padded_hdr + payload


def _create_synthetic_factor_logits_npz(
    npz_path: Path,
    *,
    factor_max_diff: float = 2.4e-7,
    softmax_max_diff: float = 1.1e-7,
) -> Path:
    """Write a synthetic Task 9.4 ``6cee73f3_factor_logits.npz`` archive using pure stdlib."""
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    # Deliberately unsorted support ranges (12 prototypes spanning 0.65 -> 2.45 km)
    support_range_km = [1.80, 0.70, 2.30, 1.25, 0.95, 2.05, 1.50, 0.65, 2.45, 1.10, 1.65, 1.40]
    # 5 queries spanning Near (<1.15), Mid [1.15, 1.65), Far (>=1.65)
    query_indices = [12, 88, 240, 410, 690]
    query_target_km = [0.78, 0.96, 1.42, 1.95, 2.32]
    query_pred_km = [0.80, 0.95, 1.44, 1.92, 2.28]
    query_w_ld = [0.18, 0.21, 0.25, 0.30, 0.34]
    query_psi = [0.62, 0.68, 0.74, 0.71, 0.65]
    query_gamma_rad = [0.85, 0.90, 0.95, 1.05, 1.12]

    n_q = len(query_indices)
    n_s = len(support_range_km)
    dir_flat: list[float] = []
    rad_flat: list[float] = []
    str_flat: list[float] = []
    tot_flat: list[float] = []
    w_flat: list[float] = []

    for q_idx in range(n_q):
        t_km = query_target_km[q_idx]
        row_tot: list[float] = []
        for s_km in support_range_km:
            dist = abs(s_km - t_km)
            d_val = 4.5 * math.exp(-2.2 * dist * dist)
            r_val = query_gamma_rad[q_idx] * min(4.0, (dist * 1.4) ** 2)
            s_val = query_psi[q_idx] * 2.0 * math.exp(-3.0 * dist * dist)
            tot = d_val - r_val + s_val
            dir_flat.append(d_val)
            rad_flat.append(r_val)
            str_flat.append(s_val)
            tot_flat.append(tot)
            row_tot.append(tot)
        m_max = max(row_tot)
        exps = [math.exp(v - m_max) for v in row_tot]
        denom = math.fsum(exps)
        w_flat.extend([e / denom for e in exps])

    with zipfile.ZipFile(npz_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("query_indices.npy", _pack_npy_bytes((n_q,), query_indices, descr="<i8"))
        zf.writestr("query_target_km.npy", _pack_npy_bytes((n_q,), query_target_km, descr="<f4"))
        zf.writestr("query_pred_km.npy", _pack_npy_bytes((n_q,), query_pred_km, descr="<f4"))
        zf.writestr("query_w_ld.npy", _pack_npy_bytes((n_q,), query_w_ld, descr="<f4"))
        zf.writestr("query_psi.npy", _pack_npy_bytes((n_q,), query_psi, descr="<f4"))
        zf.writestr("query_gamma_rad.npy", _pack_npy_bytes((n_q,), query_gamma_rad, descr="<f4"))
        zf.writestr("support_range_km.npy", _pack_npy_bytes((n_s,), support_range_km, descr="<f8", version=2))
        zf.writestr("dir_logits.npy", _pack_npy_bytes((n_q, n_s), dir_flat, descr="<f4"))
        zf.writestr("rad_penalty.npy", _pack_npy_bytes((n_q, n_s), rad_flat, descr="<f4"))
        zf.writestr("str_logits_contrib.npy", _pack_npy_bytes((n_q, n_s), str_flat, descr="<f4"))
        zf.writestr("total_logits.npy", _pack_npy_bytes((n_q, n_s), tot_flat, descr="<f4"))
        zf.writestr("weights.npy", _pack_npy_bytes((n_q, n_s), w_flat, descr="<f4"))
        zf.writestr(
            "factor_reconstruction_max_abs_diff.npy",
            _pack_npy_bytes((), [factor_max_diff], descr="<f8"),
        )
        zf.writestr(
            "softmax_weights_max_abs_diff.npy",
            _pack_npy_bytes((1,), [softmax_max_diff], descr="<f8"),
        )
    return npz_path


def _ols_slope(ys: list[float]) -> float:
    """Compute ordinary least-squares slope per halving step x = [0, 1, 2, 3]."""
    xs = [0.0, 1.0, 2.0, 3.0]
    mx = 1.5
    my = math.fsum(ys) / 4.0
    num = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.fsum((x - mx) ** 2 for x in xs)
    return num / den


def _create_synthetic_topic09_summary_dir(
    root: Path,
    *,
    include_factor_logits: bool = True,
    include_task93_bs64_slots: bool = True,
) -> Path:
    """Create a complete synthetic Topic 09 summary directory matching the data contract."""
    root.mkdir(parents=True, exist_ok=True)
    summary_obj = {
        "schema_version": 1,
        "status": "PASS",
        "pack": "base_pack",
        "topic": "topic09_field_baselines",
        "n_required_runs": 60,
        "n_required_slots": 204,
    }
    (root / "summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")

    slot_fields = [
        "run_id",
        "quadrant",
        "method",
        "variant",
        "batch_size",
        "stride",
        "seed",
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
    ]

    quad_offset = {"Q1": 8.0, "Q2": 22.0, "Q3": -10.0, "Q4": -14.0, "Q5": 11.0}
    variant_base = {
        "complex_BridgeProtoNet": (78.0, 4.0),
        "MTCL_Paper": (114.0, 12.0),
        "NiuFNN": (124.0, 10.0),
        "LD_Paper": (146.0, 14.0),
        "ACA_Paper": (158.0, 16.0),
    }

    slot_rows: list[dict[str, object]] = []
    ref_rows: list[dict[str, object]] = []

    def _make_slot_row(quad: str, var: str, bs: int, stride: int, seed: int) -> dict[str, object]:
        step = {1: 0, 2: 1, 4: 2, 8: 3}[stride]
        base, slope = variant_base[var]
        seed_shift = {2026: -2.0, 2027: 0.0, 2028: 2.0}[seed]
        bs_shift = 5.0 if bs == 64 else 0.0
        mae = base + quad_offset[quad] + slope * step + seed_shift + bs_shift
        # Introduce an intentional near-zero bias on Mid for BridgeProtoNet to verify -0.0 guard
        bias = -1e-9 if (var == "complex_BridgeProtoNet" and stride == 1) else (-12.0 - 2.5 * step + (seed - 2027))
        abs_bias = abs(bias)
        debiased_rmse = mae * 1.25
        rmse = math.hypot(debiased_rmse, abs_bias)
        share = (abs_bias * abs_bias) / max(rmse * rmse, 1e-12)
        near_bias = 10.0 + 3.0 * step
        mid_bias = -1e-9 if (var == "complex_BridgeProtoNet" and stride == 8) else (-2.0 - 0.5 * step)
        far_bias = -18.0 - 4.0 * step
        return {
            "run_id": f"run_{quad}_{var}_bs{bs}_s{stride}_{seed}",
            "quadrant": quad,
            "method": "RBD" if quad == "Q5" else "SCM",
            "variant": var,
            "batch_size": bs,
            "stride": stride,
            "seed": seed,
            "mae_m": f"{mae:.6f}",
            "rmse_m": f"{rmse:.6f}",
            "debiased_rmse_m": f"{debiased_rmse:.6f}",
            "bias_m": f"{bias:.9f}",
            "abs_bias_m": f"{abs_bias:.6f}",
            "bias_energy_share": f"{share:.6f}",
            "near_mae_m": f"{mae * 0.92:.6f}",
            "mid_mae_m": f"{mae * 0.85:.6f}",
            "far_mae_m": f"{mae * 1.22:.6f}",
            "near_bias_m": f"{near_bias:.6f}",
            "mid_bias_m": f"{mid_bias:.9f}",
            "far_bias_m": f"{far_bias:.6f}",
        }

    # Topic 09 new slots: Task 9.1 (Q1-Q4 x 4 neural x 4 densities x 3 seeds, bs=16)
    for quad in QUADRANTS_SCM:
        for var in ("NiuFNN", "ACA_Paper", "LD_Paper", "MTCL_Paper"):
            for stride in STRIDES:
                for seed in (2026, 2027, 2028):
                    slot_rows.append(_make_slot_row(quad, var, 16, stride, seed))
                    if include_task93_bs64_slots and stride in (2, 4, 8):
                        slot_rows.append(_make_slot_row(quad, var, 64, stride, seed))

    # Topic 09 new slots: Task 9.2 (Q5 RBD x NiuFNN x 4 densities x 3 seeds, bs=16)
    for stride in STRIDES:
        for seed in (2026, 2027, 2028):
            slot_rows.append(_make_slot_row("Q5", "NiuFNN", 16, stride, seed))

    # Reference rows: complex_BridgeProtoNet (bs=16, Q1-Q5 x 4 densities x 3 seeds)
    for quad in ("Q1", "Q2", "Q3", "Q4", "Q5"):
        for stride in STRIDES:
            for seed in (2026, 2027, 2028):
                ref_rows.append(_make_slot_row(quad, "complex_BridgeProtoNet", 16, stride, seed))

    # Reference rows: GRNN_periodic_blocked (Q1-Q5 x 4 densities, deterministic)
    grnn_base = {"Q1": 163.09, "Q2": 143.23, "Q3": 85.40, "Q4": 79.88, "Q5": 127.38}
    for quad, val in grnn_base.items():
        for step, stride in enumerate(STRIDES):
            ref_rows.append(
                {
                    "run_id": f"ref_grnn_{quad}_s{stride}",
                    "quadrant": quad,
                    "method": "RBD" if quad == "Q5" else "SCM",
                    "variant": "GRNN_periodic_blocked",
                    "batch_size": "",
                    "stride": stride,
                    "seed": "",
                    "mae_m": f"{val + 0.15 * step:.6f}",
                    "rmse_m": "",
                    "debiased_rmse_m": "",
                    "bias_m": "",
                    "abs_bias_m": "",
                    "bias_energy_share": "",
                    "near_mae_m": "",
                    "mid_mae_m": "",
                    "far_mae_m": "",
                    "near_bias_m": "",
                    "mid_bias_m": "",
                    "far_bias_m": "",
                }
            )

    # Reference rows: Bartlett_MFP (Q1-Q5) & LFDMFP (Q1-Q4 only)
    bartlett_vals = {"Q1": 89.58, "Q2": 338.67, "Q3": 306.60, "Q4": 345.68, "Q5": 96.75}
    for quad, val in bartlett_vals.items():
        ref_rows.append(
            {
                "run_id": f"ref_bartlett_{quad}",
                "quadrant": quad,
                "method": "RBD" if quad == "Q5" else "SCM",
                "variant": "Bartlett_MFP",
                "batch_size": "",
                "stride": "",
                "seed": "",
                "mae_m": f"{val:.6f}",
                "rmse_m": "",
                "debiased_rmse_m": "",
                "bias_m": "",
                "abs_bias_m": "",
                "bias_energy_share": "",
                "near_mae_m": "",
                "mid_mae_m": "",
                "far_mae_m": "",
                "near_bias_m": "",
                "mid_bias_m": "",
                "far_bias_m": "",
            }
        )

    lfdmfp_vals = {"Q1": 211.48, "Q2": 294.93, "Q3": 917.67, "Q4": 887.25}
    for quad, val in lfdmfp_vals.items():
        ref_rows.append(
            {
                "run_id": f"ref_lfdmfp_{quad}",
                "quadrant": quad,
                "method": "SCM",
                "variant": "LFDMFP",
                "batch_size": "",
                "stride": "",
                "seed": "",
                "mae_m": f"{val:.6f}",
                "rmse_m": "",
                "debiased_rmse_m": "",
                "bias_m": "",
                "abs_bias_m": "",
                "bias_energy_share": "",
                "near_mae_m": "",
                "mid_mae_m": "",
                "far_mae_m": "",
                "near_bias_m": "",
                "mid_bias_m": "",
                "far_bias_m": "",
            }
        )

    # Reference rows: review_20261109 bs=64 @ 100%
    for quad in QUADRANTS_SCM:
        for var in ("NiuFNN", "ACA_Paper", "LD_Paper", "MTCL_Paper"):
            for seed in (2026, 2027, 2028):
                ref_rows.append(_make_slot_row(quad, var, 64, 1, seed))
    ref_rows.append(_make_slot_row("Q5", "NiuFNN", 64, 1, 2026))

    _write_csv(root / "slot_metrics.csv", slot_fields, slot_rows)
    _write_csv(root / "reference_rows.csv", slot_fields, ref_rows)

    # main_matrix_completed.csv (exact 10-column schema)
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
    all_rows = slot_rows + ref_rows
    matrix_rows: list[dict[str, object]] = []
    for scope in ("SCM_Q1_Q4", "Q1", "Q2", "Q3", "Q4", "Q5"):
        quads = QUADRANTS_SCM if scope == "SCM_Q1_Q4" else (scope,)
        specs = [
            ("complex_BridgeProtoNet", 16),
            ("MTCL_Paper", 16),
            ("NiuFNN", 16),
            ("LD_Paper", 16),
            ("ACA_Paper", 16),
            ("GRNN_periodic_blocked", None),
        ]
        for var, bs in specs:
            if scope == "Q5" and var in SCM_ONLY_VARIANTS:
                continue
            ys: list[float] = []
            for stride in STRIDES:
                q_means = []
                for q in quads:
                    vals = [
                        float(r["mae_m"])
                        for r in all_rows
                        if r["quadrant"] == q
                        and r["variant"] == var
                        and str(r["stride"]) == str(stride)
                        and ((bs is None and r["batch_size"] == "") or (bs is not None and r["batch_size"] == bs))
                    ]
                    q_means.append(math.fsum(vals) / len(vals))
                ys.append(math.fsum(q_means) / len(q_means))
            drop_m = ys[3] - ys[0]
            slope_m = _ols_slope(ys)
            matrix_rows.append(
                {
                    "scope": scope,
                    "variant": var,
                    "batch_size": "" if bs is None else str(bs),
                    "display_label": var if bs is None else f"{var} (bs={bs})",
                    "mae_100pct_m": f"{ys[0]:.6f}",
                    "mae_50pct_m": f"{ys[1]:.6f}",
                    "mae_25pct_m": f"{ys[2]:.6f}",
                    "mae_12p5pct_m": f"{ys[3]:.6f}",
                    "drop_12p5_vs_100_m": f"{drop_m:.6f}",
                    "slope_per_halving_m": f"{slope_m:.6f}",
                }
            )
    _write_csv(root / "main_matrix_completed.csv", matrix_fields, matrix_rows)

    # bs16_vs_bs64_sanity.csv (canonical BS16_VS_BS64_COLUMNS schema)
    sanity_fields = [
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
    sanity_rows: list[dict[str, object]] = []
    for scope in ("SCM_Q1_Q4", "Q1", "Q2", "Q3", "Q4", "Q5"):
        variants = ("NiuFNN",) if scope == "Q5" else ("MTCL_Paper", "NiuFNN", "LD_Paper", "ACA_Paper")
        for idx, var in enumerate(variants):
            m16 = variant_base[var][0] + (quad_offset[scope] if scope in quad_offset else 1.5)
            # Intentional tiny negative zero on (Q1, NiuFNN) to test -0.0 guard
            delta = -1e-9 if (scope == "Q1" and var == "NiuFNN") else (-4.5 + 1.8 * idx)
            m64 = m16 - delta
            rel_pct = (delta / m64) * 100.0 if abs(m64) > 1e-12 else 0.0
            sanity_rows.append(
                {
                    "scope": scope,
                    "variant": var,
                    "display_label": f"{var} (adapted)",
                    "bs16_n": "3",
                    "bs16_mae_100pct_m": f"{m16:.6f}",
                    "bs16_mae_100pct_sd_m": "2.000000",
                    "bs64_n": "1" if scope == "Q5" else "3",
                    "bs64_mae_100pct_m": f"{m64:.6f}",
                    "bs64_mae_100pct_sd_m": "" if scope == "Q5" else "2.500000",
                    "delta_bs16_minus_bs64_m": f"{delta:.9f}",
                    "delta_bs16_minus_bs64_sd_m": "" if scope == "Q5" else "1.200000",
                    "rel_diff_pct": f"{rel_pct:.6f}",
                }
            )
    _write_csv(root / "bs16_vs_bs64_sanity.csv", sanity_fields, sanity_rows)

    if include_factor_logits:
        _create_synthetic_factor_logits_npz(root / DEFAULT_FACTOR_LOGITS_RELPATH)

    return root


def _build_fake_matplotlib_modules(recorded_texts: list[str], recorded_titles: list[str]) -> dict[str, object]:
    """Build lightweight stdlib stub modules for headless matplotlib pipeline testing."""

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

        def fill_between(self, *args: object, **kwargs: object) -> object:
            return object()

        def axhline(self, *args: object, **kwargs: object) -> object:
            return object()

        def axvline(self, *args: object, **kwargs: object) -> object:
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

    return {
        "matplotlib": fake_mpl,
        "matplotlib.pyplot": fake_plt,
        "matplotlib.lines": fake_lines,
    }


class Topic09FieldBaselinesPlotsTests(unittest.TestCase):
    def test_ast_no_heavy_top_level_or_prep_imports(self) -> None:
        source = PLOT_SCRIPT.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(PLOT_SCRIPT))
        forbidden_roots = {"matplotlib", "numpy", "scipy", "h5py", "torch"}
        always_forbidden = {"numpy", "scipy", "h5py", "torch"}
        render_funcs = {
            "_render_figure1",
            "_render_figure2",
            "_render_figure3",
            "_render_figure4",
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
from scripts.remote_workflow.topic09_field_baselines_plots import build_arg_parser, main
parser = build_arg_parser()
args = parser.parse_args(['--dpi', '300'])
assert args.dpi == 300
assert args.factor_logits_npz is None
assert args.require_factor_logits is False
try:
    main(['--help'])
except SystemExit as exc:
    assert exc.code == 0
"""
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=PROJECT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_figure_filenames_and_negative_zero_guards(self) -> None:
        self.assertEqual(
            CORE_FIGURE_FILENAMES,
            (
                "topic09-cross-density-field-baselines.png",
                "topic09-zone-error-decomposition.png",
                "topic09-bs16-vs-bs64-sanity-and-q5.png",
            ),
        )
        self.assertEqual(OPTIONAL_FIG4D_FILENAME, "topic09-fig4d-product-kernel-factors.png")
        self.assertEqual(FIGURE_FILENAMES, CORE_FIGURE_FILENAMES + (OPTIONAL_FIG4D_FILENAME,))

        self.assertEqual(format_signed_no_neg_zero(-5.96e-8, decimals=1), "0.0")
        self.assertEqual(format_signed_no_neg_zero(-0.04, decimals=1), "0.0")
        self.assertEqual(format_signed_no_neg_zero(0.04, decimals=1), "0.0")
        self.assertEqual(format_signed_no_neg_zero(-1.26, decimals=1, suffix=" m"), "-1.3 m")
        self.assertEqual(format_signed_no_neg_zero(3.44, decimals=1, suffix=" m"), "+3.4 m")
        self.assertEqual(format_unsigned_no_neg_zero(-1.0e-9, decimals=1), "0.0")
        self.assertEqual(format_unsigned_no_neg_zero(-0.04, decimals=1), "0.0")

    def test_refuses_non_pass_summary_and_missing_required_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = _create_synthetic_topic09_summary_dir(Path(tmp) / "synth", include_factor_logits=False)

            bad = json.loads((sdir / "summary.json").read_text(encoding="utf-8"))
            bad["status"] = "FAIL"
            (sdir / "summary.json").write_text(json.dumps(bad), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "non-PASS"):
                load_summary_inputs(sdir)

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = main(["--summary-dir", str(sdir), "--output-dir", str(Path(tmp) / "out")])
            self.assertEqual(rc, 1)
            self.assertIn("non-PASS", err_buf.getvalue())

            # Restore PASS and remove required CSV
            bad["status"] = "PASS"
            (sdir / "summary.json").write_text(json.dumps(bad), encoding="utf-8")
            (sdir / "bs16_vs_bs64_sanity.csv").unlink()
            with self.assertRaises(FileNotFoundError):
                load_summary_inputs(sdir)

    def test_prepare_figures_1_2_3_data_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = _create_synthetic_topic09_summary_dir(
                Path(tmp) / "synth",
                include_factor_logits=False,
                include_task93_bs64_slots=True,
            )
            inputs = load_summary_inputs(sdir)
            self.assertIsNone(inputs["factor_logits"])

            # Figure 1 checks
            fig1 = prepare_figure1_data(inputs)
            self.assertEqual(fig1["panel_order"], ["SCM_Q1_Q4", "Q5", "Q1", "Q2", "Q3", "Q4"])

            macro_panel = fig1["panels"]["SCM_Q1_Q4"]
            self.assertEqual(len(macro_panel["curves"]), 6)
            bridge_curve = next(c for c in macro_panel["curves"] if c["variant"] == "complex_BridgeProtoNet")
            self.assertEqual(len(bridge_curve["means_m"]), 4)
            # Verify Task 9.3 bs=64 rows did NOT contaminate bs=16 NiuFNN curve
            niu_curve = next(c for c in macro_panel["curves"] if c["variant"] == "NiuFNN")
            self.assertAlmostEqual(niu_curve["means_m"][0], 125.5, places=3)
            self.assertAlmostEqual(niu_curve["means_m"][3], 155.5, places=3)
            self.assertAlmostEqual(niu_curve["sds_m"][0], 2.0, places=3)

            # Q5 checks: only BridgeProto, NiuFNN, GRNN; SCM-only excluded; LFDMFP n/a
            q5_panel = fig1["panels"]["Q5"]
            self.assertEqual(
                [c["variant"] for c in q5_panel["curves"]],
                ["complex_BridgeProtoNet", "NiuFNN", "GRNN_periodic_blocked"],
            )
            self.assertEqual(q5_panel["excluded_na_variants"], list(SCM_ONLY_VARIANTS))
            q5_lfd = next(r for r in q5_panel["physical_refs"] if r["variant"] == "LFDMFP")
            self.assertIsNone(q5_lfd["mae_m"])
            self.assertIn("n/a", str(q5_lfd["note"]))
            q5_bart = next(r for r in q5_panel["physical_refs"] if r["variant"] == "Bartlett_MFP")
            self.assertTrue(q5_bart["in_range"])

            # Q3/Q4 off-scale LFDMFP check (~917 m / ~887 m should not crush neural axes)
            q3_lfd = next(r for r in fig1["panels"]["Q3"]["physical_refs"] if r["variant"] == "LFDMFP")
            self.assertFalse(q3_lfd["in_range"])
            self.assertAlmostEqual(float(q3_lfd["mae_m"]), 917.67, places=2)

            # Figure 2 checks
            fig2 = prepare_figure2_data(inputs)
            self.assertEqual(len(fig2["models"]), 5)
            bp_model = fig2["models"][0]
            self.assertEqual(bp_model["variant"], "complex_BridgeProtoNet")
            # Near-zero mid bias at 12.5% must format as "0.0", never "-0.0"
            self.assertEqual(bp_model["densities"]["12.5%"]["zone_bias_labels"][1], "0.0")
            for m in fig2["models"]:
                for d in ("100%", "12.5%"):
                    for lbl in m["densities"][d]["zone_bias_labels"]:
                        self.assertNotIn("-0.0", lbl)
                    self.assertTrue(str(m["densities"][d]["bias_energy_share_pct_label"]).endswith("%"))

            # Figure 3 checks
            fig3 = prepare_figure3_data(inputs)
            self.assertIn("not a cross-batch claim", str(fig3["panel_a"]["disclaimer"]).lower())
            scopes = fig3["panel_a"]["scopes"]
            self.assertEqual([s["scope"] for s in scopes], ["SCM_Q1_Q4", "Q1", "Q2", "Q3", "Q4", "Q5"])
            q1_niu = next(e for e in scopes[1]["entries"] if e["variant"] == "NiuFNN")
            self.assertEqual(q1_niu["delta_label"], "0.0")
            q5_entries = {e["variant"]: e for e in scopes[5]["entries"]}
            self.assertTrue(q5_entries["NiuFNN"]["present"])
            for scm_only in SCM_ONLY_VARIANTS:
                self.assertFalse(q5_entries[scm_only]["present"])
                self.assertEqual(q5_entries[scm_only]["delta_label"], "n/a")

            pb_methods = fig3["panel_b"]["methods"]
            self.assertEqual(len(pb_methods), 6)
            self.assertEqual(pb_methods[0]["variant"], "complex_BridgeProtoNet")
            self.assertAlmostEqual(float(pb_methods[0]["drop_12p5_vs_100_m"]), 12.0, places=3)
            self.assertAlmostEqual(float(pb_methods[0]["slope_per_halving_m"]), 4.0, places=3)

            # Fig 4 returns None cleanly when absent
            self.assertIsNone(prepare_figure4_data(inputs))

            # Legacy alias column names in bs16_vs_bs64_sanity remain accepted
            legacy_rows = [
                {
                    "scope": r["scope"],
                    "variant": r["variant"],
                    "n_bs16": r["bs16_n"],
                    "mae_bs16_mean_m": r["bs16_mae_100pct_m"],
                    "mae_bs16_sd_m": r["bs16_mae_100pct_sd_m"],
                    "n_bs64": r["bs64_n"],
                    "mae_bs64_mean_m": r["bs64_mae_100pct_m"],
                    "mae_bs64_sd_m": r["bs64_mae_100pct_sd_m"],
                    "delta_bs16_minus_bs64_m": r["delta_bs16_minus_bs64_m"],
                }
                for r in inputs["bs16_vs_bs64_sanity"]  # type: ignore[union-attr]
            ]
            fig3_legacy = prepare_figure3_data({**inputs, "bs16_vs_bs64_sanity": legacy_rows})
            self.assertEqual(len(fig3_legacy["panel_a"]["scopes"]), 6)

    def test_stdlib_npz_parser_and_fig4d_data_prep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sdir = _create_synthetic_topic09_summary_dir(tmp_path / "synth", include_factor_logits=True)
            npz_path = sdir / DEFAULT_FACTOR_LOGITS_RELPATH

            # Direct low-level parser check (covers v1, v2, 0D, 1D int64/float, 2D float)
            raw_arrays = _read_npz_arrays_stdlib(npz_path, FACTOR_LOGITS_REQUIRED_KEYS)
            self.assertEqual(set(raw_arrays.keys()), set(FACTOR_LOGITS_REQUIRED_KEYS))
            self.assertEqual(raw_arrays["query_indices"][0], (5,))
            self.assertEqual(raw_arrays["dir_logits"][0], (5, 12))
            self.assertEqual(raw_arrays["factor_reconstruction_max_abs_diff"][0], ())

            # Invalid NPY magic must raise ValueError
            with self.assertRaises(ValueError):
                _read_npy_bytes_stdlib(b"NOT_NPY_DATA", "bad.npy")

            loaded = load_factor_logits_npz(npz_path)
            self.assertEqual(loaded["n_queries"], 5)
            self.assertEqual(loaded["n_support"], 12)

            inputs = load_summary_inputs(sdir)
            fig4 = prepare_figure4_data(inputs)
            self.assertIsNotNone(fig4)
            assert fig4 is not None
            self.assertEqual(fig4["checkpoint_label"], "6cee73f3")

            # Custom .npz filename derives checkpoint_label dynamically (and sibling JSON takes precedence)
            custom_npz = _create_synthetic_factor_logits_npz(tmp_path / "deadbeef_factor_logits.npz")
            fig4_custom = prepare_figure4_data(load_summary_inputs(sdir, factor_logits_npz=custom_npz))
            self.assertIsNotNone(fig4_custom)
            assert fig4_custom is not None
            self.assertEqual(fig4_custom["checkpoint_label"], "deadbeef")
            custom_npz.with_suffix(".json").write_text(
                json.dumps({"checkpoint_path": "/runs/20261120T000000Z-base-after-SCM-model-cafebabe/ckpt.pt"}),
                encoding="utf-8",
            )
            fig4_meta = prepare_figure4_data(load_summary_inputs(sdir, factor_logits_npz=custom_npz))
            self.assertIsNotNone(fig4_meta)
            assert fig4_meta is not None
            self.assertEqual(fig4_meta["checkpoint_label"], "cafebabe")

            # Support range must be sorted ascending
            sup = fig4["support_range_km"]
            self.assertEqual(sup, sorted(sup))
            self.assertEqual(len(sup), 12)

            # 3 representative queries spanning Near, Mid, Far
            queries = fig4["queries"]
            self.assertEqual(len(queries), 3)
            self.assertEqual([q["zone_label"] for q in queries], ["Near", "Mid", "Far"])
            for q in queries:
                self.assertAlmostEqual(math.fsum(q["weights"]), 1.0, places=5)
                for d, neg_r, s, t in zip(
                    q["dir_logits"],
                    q["neg_rad_penalty"],
                    q["str_logits_contrib"],
                    q["total_logits"],
                ):
                    self.assertLessEqual(neg_r, 0.0)
                    self.assertAlmostEqual(d + neg_r + s, t, places=5)

            # Tolerance guard: excessive reconstruction error must be rejected
            bad_npz = _create_synthetic_factor_logits_npz(tmp_path / "bad.npz", factor_max_diff=5.0e-3)
            with self.assertRaisesRegex(ValueError, "Factor reconstruction residual"):
                load_factor_logits_npz(bad_npz)

            # Strict --require-factor-logits fails when file is missing
            missing_npz = tmp_path / "does_not_exist.npz"
            with self.assertRaises(FileNotFoundError):
                load_summary_inputs(sdir, factor_logits_npz=missing_npz, require_factor_logits=True)
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = main(
                    [
                        "--summary-dir",
                        str(sdir),
                        "--output-dir",
                        str(tmp_path / "out"),
                        "--factor-logits-npz",
                        str(missing_npz),
                        "--require-factor-logits",
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("require-factor-logits", err_buf.getvalue())

    def test_headless_render_pipeline_with_and_without_fig4d(self) -> None:
        recorded_texts: list[str] = []
        recorded_titles: list[str] = []
        fake_modules = _build_fake_matplotlib_modules(recorded_texts, recorded_titles)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sdir_full = _create_synthetic_topic09_summary_dir(tmp_path / "full", include_factor_logits=True)
            sdir_core = _create_synthetic_topic09_summary_dir(tmp_path / "core", include_factor_logits=False)

            with mock.patch.dict(sys.modules, fake_modules):
                written_full = generate_all_figures(sdir_full, tmp_path / "out_full", dpi=300)
                self.assertEqual([p.name for p in written_full], list(FIGURE_FILENAMES))
                for p in written_full:
                    self.assertTrue(p.is_file())

                out_buf = io.StringIO()
                with contextlib.redirect_stdout(out_buf):
                    written_core = generate_all_figures(sdir_core, tmp_path / "out_core", dpi=300)
                self.assertEqual([p.name for p in written_core], list(CORE_FIGURE_FILENAMES))
                self.assertIn("Skipped topic09-fig4d-product-kernel-factors.png", out_buf.getvalue())

        joined_texts = "\n".join(recorded_texts)
        joined_titles = "\n".join(recorded_titles)
        self.assertNotIn("-0.0", joined_texts)
        self.assertIn("SCM-only (n/a on RBD): ACA_Paper, LD_Paper, MTCL_Paper", joined_texts)
        self.assertIn("not a cross-batch claim", joined_texts.lower())
        self.assertIn("6cee73f3", joined_titles)
        self.assertIn("Near", joined_titles)
        self.assertIn("Mid", joined_titles)
        self.assertIn("Far", joined_titles)

    def test_end_to_end_png_rendering_when_matplotlib_available(self) -> None:
        if importlib.util.find_spec("matplotlib") is None:
            self.skipTest("matplotlib is not installed in this Python environment")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sdir = _create_synthetic_topic09_summary_dir(tmp_path / "synth", include_factor_logits=True)
            out_full = tmp_path / "figures_full"
            written_full = generate_all_figures(sdir, out_full, dpi=120)
            self.assertEqual([p.name for p in written_full], list(FIGURE_FILENAMES))
            for p in written_full:
                self.assertTrue(p.is_file(), f"Missing rendered PNG: {p}")
                raw = p.read_bytes()
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(raw), 4096)

            # Remove optional .npz -> clean 3-figure output
            (sdir / DEFAULT_FACTOR_LOGITS_RELPATH).unlink()
            out_core = tmp_path / "figures_core"
            written_core = generate_all_figures(sdir, out_core, dpi=120)
            self.assertEqual([p.name for p in written_core], list(CORE_FIGURE_FILENAMES))
            for p in written_core:
                self.assertTrue(p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
