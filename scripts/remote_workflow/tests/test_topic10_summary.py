"""Comprehensive unit tests for Topic 10 pure-stdlib auditor and summarizer."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[3]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.data_processing.native_q_contract import (
    compact_int_sha256,
    subsample_chronological_rows,
)
from scripts.remote_workflow.paper_study import DELIVERY, plan_sha256
from scripts.remote_workflow.topic10_complete_sparse_presets import (
    ALIGNED_CPK_PROTOCOLS,
    COMPLETE_MODELS,
    FROZEN_LIVE_SCM_CACHE_KEYS,
    NATIVE_Q_PREPARED_DATA,
    NATIVE_Q_WARM_STARTS,
    PROTOCOLS,
    SEEDS,
)
from scripts.remote_workflow.topic10_complete_sparse_summary import (
    AGGREGATED_METRICS_COLUMNS,
    ALL_MODELS,
    CPK_MODEL_NAME,
    CPK_PARAM_COUNT,
    DEGRADATION_SLOPES_COLUMNS,
    EXPECTED_ALIGNED_TRAIN_WINDOWS,
    EXPECTED_HISTORICAL_Q1_Q2_TRAIN_WINDOWS,
    EXPECTED_NATIVE_Q_MANIFEST_SHA256,
    EXPECTED_TEST_SAMPLES,
    EXPECTED_VAL_WINDOWS,
    METHOD_BUDGETS_COLUMNS,
    OUTPUT_FILENAMES,
    PAIRED_DIFFERENCES_COLUMNS,
    PROTECTED_OUTPUT_REL_DIRS,
    SLOT_MATRIX_COLUMNS,
    WINDOW_SENSITIVITY_COLUMNS,
    assert_safe_output_dir,
    compute_method_step_budget,
    main,
    summarize_topic10,
)

TOPIC10_CODE_SHA = "a" * 64
TOPIC10_SOURCE_SHA = "b" * 64
TOPIC02_CODE_SHA = "c" * 64
TOPIC06_SOURCE_SHA = "d" * 64
UV_LOCK_SHA = "f" * 64
REKEY_OLD_Q3_KEY = "3" * 64
REKEY_OLD_Q4_KEY = "4" * 64

# Exact SwellEx Q1/Q2 10-window purge indices from doc/topic10-task-spec.md §2.2
Q1_PURGED_POS = {63, 96, 223, 256, 383, 416, 543, 576, 703, 736}
Q2_PURGED_POS = {55, 84, 195, 224, 335, 364, 475, 504, 615, 644}


def _write_json(path: Path, payload: object) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return raw


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _float64_sha256(values: list[float]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *(float(v) for v in values))).hexdigest()


def _float32_sha256(values: list[float]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(values)}f", *(float(v) for v in values))).hexdigest()


def _partition_digest(ids: list[int], centers: list[float], labels: list[float]) -> dict[str, object]:
    order = sorted(range(len(ids)), key=lambda i: (float(centers[i]), int(ids[i])))
    s_ids = [int(ids[i]) for i in order]
    s_centers = [float(centers[i]) for i in order]
    s_labels = [float(labels[i]) for i in order]
    return {
        "count": len(s_ids),
        "ids_sha256": compact_int_sha256(s_ids),
        "centers_float64_sha256": _float64_sha256(s_centers),
        "label_float32_sha256": _float32_sha256(s_labels),
        "ids_endpoints": [s_ids[0], s_ids[-1]],
        "centers_endpoints": [s_centers[0], s_centers[-1]],
    }


def _build_synthetic_partitions() -> dict[str, object]:
    """Construct exact SwellEx-like Q1..Q4 partitions including exact Q1/Q2 10-window purge."""
    # Q1: pool=800 (val=160 in 5 periodic blocks of 32, unpurged train=640, purged train=630)
    # Place 5 val blocks at [64..95], [224..255], [384..415], [544..575], [704..735]
    # Notice adjacent positions are exactly Q1_PURGED_POS = {63, 96, 223, 256, ...}!
    q1_val_pos = {p for start in (64, 224, 384, 544, 704) for p in range(start, start + 32)}
    q1_hist_train_pos = [p for p in range(800) if p not in q1_val_pos]
    q1_aligned_train_pos = [p for p in q1_hist_train_pos if p not in Q1_PURGED_POS]
    assert len(q1_val_pos) == 160 and len(q1_hist_train_pos) == 640 and len(q1_aligned_train_pos) == 630

    # Q2: pool=700 (val=140 in 5 periodic blocks of 28 at [56..83], [196..223], [336..363], [476..503], [616..643])
    # Adjacent positions are exactly Q2_PURGED_POS = {55, 84, 195, 224, ...}!
    q2_val_pos = {p for start in (56, 196, 336, 476, 616) for p in range(start, start + 28)}
    q2_hist_train_pos = [p for p in range(700) if p not in q2_val_pos]
    q2_aligned_train_pos = [p for p in q2_hist_train_pos if p not in Q2_PURGED_POS]
    assert len(q2_val_pos) == 140 and len(q2_hist_train_pos) == 560 and len(q2_aligned_train_pos) == 550

    # Q3: aligned train=560, val=160; Q4: aligned train=480, val=140
    q3_train_pos = list(range(560))
    q3_val_pos = list(range(600, 760))
    q4_train_pos = list(range(480))
    q4_val_pos = list(range(520, 660))

    # Build heldout rows covering Near (<1.15), Mid [1.15, 1.65), Far (>=1.65)
    def make_heldout_rows(count: int, id_offset: int, t_offset: float) -> list[list[object]]:
        rows: list[list[object]] = []
        for i in range(count):
            # Linearly sweep range from 0.90 km to 2.00 km so all 3 zones are richly populated
            frac = i / max(count - 1, 1)
            r_km = round(0.90 + 1.10 * frac, 6)
            rows.append([id_offset + i, round(t_offset + float(i), 6), r_km])
        return rows

    ho_forward = make_heldout_rows(700, 3603, 3602.5)
    ho_reverse = make_heldout_rows(800, 2726, 2725.5)

    proto_data: dict[str, dict[str, object]] = {}
    specs = {
        "Q1": (2726, 2725.5, q1_aligned_train_pos, sorted(q1_val_pos), q1_hist_train_pos, ho_forward),
        "Q2": (3603, 3602.5, q2_aligned_train_pos, sorted(q2_val_pos), q2_hist_train_pos, ho_reverse),
        "Q3": (2730, 2729.5, q3_train_pos, q3_val_pos, None, ho_forward),
        "Q4": (3607, 3606.5, q4_train_pos, q4_val_pos, None, ho_reverse),
    }

    for q, (id0, t0, tr_pos, va_pos, hist_pos, ho_rows) in specs.items():
        tr_ids_full = [id0 + p for p in tr_pos]
        tr_c_full = [t0 + float(p) for p in tr_pos]
        tr_y_full = [round(0.95 + 0.001 * p, 6) for p in tr_pos]
        va_ids = [id0 + p for p in va_pos]
        va_c = [t0 + float(p) for p in va_pos]
        va_y = [round(1.10 + 0.001 * p, 6) for p in va_pos]

        tr_by_stride: dict[int, dict[str, object]] = {}
        tr_ids_by_stride: dict[int, list[int]] = {}
        for s in (1, 2, 4, 8):
            picked = subsample_chronological_rows(list(range(len(tr_pos))), tr_c_full, tr_ids_full, s)
            s_ids = [tr_ids_full[i] for i in picked]
            s_c = [tr_c_full[i] for i in picked]
            s_y = [tr_y_full[i] for i in picked]
            tr_by_stride[s] = _partition_digest(s_ids, s_c, s_y)
            tr_ids_by_stride[s] = s_ids

        hist_ids_by_stride: dict[int, list[int]] = {}
        if hist_pos is not None:
            h_ids_full = [id0 + p for p in hist_pos]
            h_c_full = [t0 + float(p) for p in hist_pos]
            for s in (1, 2, 4, 8):
                picked = subsample_chronological_rows(list(range(len(hist_pos))), h_c_full, h_ids_full, s)
                hist_ids_by_stride[s] = [h_ids_full[i] for i in picked]

        ho_ids = [int(r[0]) for r in ho_rows]
        ho_c = [float(r[1]) for r in ho_rows]
        ho_y = [float(r[2]) for r in ho_rows]
        proto_data[q] = {
            "train_digests": tr_by_stride,
            "train_ids": tr_ids_by_stride,
            "hist_train_ids": hist_ids_by_stride,
            "val_digest": _partition_digest(va_ids, va_c, va_y),
            "heldout_digest": _partition_digest(ho_ids, ho_c, ho_y),
            "heldout_rows": ho_rows,
        }
    return proto_data


def _target_mae_km(model: str, protocol: str, stride: int, seed: int, *, historical: bool = False) -> float:
    """Deterministic planted MAE (km) designed to test within-seed aggregation, overtakes, sign flips, and OLS slopes."""
    x = math.log2(float(stride))  # 0, 1, 2, 3
    seed_delta = {2026: -0.002, 2027: 0.0, 2028: 0.003}[seed]
    # Protocol-specific offsets that depend on seed in opposite ways on Q1/Q3 vs Q2/Q4 so
    # within-seed macro averaging cancels protocol noise cleanly (proving within-seed != pooled-12 SD!)
    proto_cancel = {
        "Q1": 0.010 if seed == 2026 else (-0.008 if seed == 2027 else 0.004),
        "Q2": -0.010 if seed == 2026 else (0.008 if seed == 2027 else -0.004),
        "Q3": 0.006 if seed == 2026 else (-0.004 if seed == 2027 else 0.002),
        "Q4": -0.006 if seed == 2026 else (0.004 if seed == 2027 else -0.002),
    }[protocol]

    if historical:
        # Slightly lower MAE for val_gap_s=1.0 historical CPK-Net
        base = {"Q1": 0.078, "Q2": 0.088}[protocol]
        return base + 0.008 * x + seed_delta

    if model == "CPK-Net":
        # Linear in log2(stride): exact R^2 = 1.0!
        base = {"Q1": 0.082, "Q2": 0.092, "Q3": 0.072, "Q4": 0.076}[protocol]
        slope = {"Q1": 0.008, "Q2": 0.009, "Q3": 0.007, "Q4": 0.008}[protocol]
        return base + slope * x + seed_delta + proto_cancel

    if model == "ACA_Author":
        # Planted overtake on Q1 @ 100% (0.072 < 0.082) & 50% (0.086 < 0.090),
        # flipping sign between 50% -> 25% (0.106 > 0.098) and 12.5% (0.130 > 0.106)!
        if protocol == "Q1":
            vals = {1: 0.072, 2: 0.086, 4: 0.106, 8: 0.130}
            return vals[stride] + seed_delta + proto_cancel
        base = {"Q2": 0.105, "Q3": 0.092, "Q4": 0.102}[protocol]
        slope = 0.022
        return base + slope * x + seed_delta + proto_cancel

    if model == "LD_Paper":
        # Planted overtake on Q2 @ 100% (0.084 < 0.092), flipping sign between 100% -> 50% (0.104 > 0.101)!
        if protocol == "Q2":
            vals = {1: 0.084, 2: 0.104, 4: 0.120, 8: 0.140}
            return vals[stride] + seed_delta + proto_cancel
        base = {"Q1": 0.120, "Q3": 0.115, "Q4": 0.108}[protocol]
        slope = 0.015
        return base + slope * x + seed_delta + proto_cancel

    # MTCL_Paper
    base = {"Q1": 0.128, "Q2": 0.132, "Q3": 0.130, "Q4": 0.124}[protocol]
    slope = 0.012
    return base + slope * x + seed_delta + proto_cancel


def _write_prediction_csv_and_stats(
    dest: Path,
    heldout_rows: list[list[object]],
    target_mae_km: float,
) -> dict[str, object]:
    """Write a canonical 6-column prediction CSV with constant magnitude residuals (mixed signs for non-trivial bias/variance)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = ["sample,source_segment_idx,window_center_s,pred_range_km,true_range_km,abs_error_km"]
    residuals: list[float] = []
    errors: list[float] = []
    indices: list[int] = []
    trues: list[float] = []
    centers: list[float] = []

    # Use alternating +target_mae_km (60%) and -target_mae_km (40%) so exact |residual| == target_mae_km,
    # non-zero bias == +0.2 * target_mae_km, non-zero debiased_rmse == sqrt(0.96) * target_mae_km!
    for idx, (seg_id, center_s, true_km) in enumerate(heldout_rows):
        sign = 1.0 if (idx % 5) < 3 else -1.0
        # Round pred to 6 decimals just like real exported CSVs
        pred_km = round(float(true_km) + sign * target_mae_km, 6)
        true_rounded = round(float(true_km), 6)
        abs_err = round(abs(pred_km - true_rounded), 6)
        lines.append(
            f"{idx},{int(seg_id)},{float(center_s):.6f},{pred_km:.6f},{true_rounded:.6f},{abs_err:.6f}"
        )
        res = pred_km - true_rounded
        residuals.append(res)
        errors.append(abs(res))
        indices.append(int(seg_id))
        trues.append(true_rounded)
        centers.append(float(center_s))

    raw = ("\n".join(lines) + "\n").encode("utf-8")
    dest.write_bytes(raw)

    n = len(residuals)
    mae_km = math.fsum(errors) / n
    mse_km2 = math.fsum(r * r for r in residuals) / n
    rmse_km = math.sqrt(mse_km2)
    bias_km = math.fsum(residuals) / n
    deb_rmse_km = math.sqrt(math.fsum((r - bias_km) ** 2 for r in residuals) / n)
    mape_pct = math.fsum(e / max(abs(t), 1e-12) for e, t in zip(errors, trues)) / n * 100.0
    ordered_err = sorted(errors)
    pos = (n - 1) * 0.95
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    p95_abs_km = ordered_err[lo] + (ordered_err[hi] - ordered_err[lo]) * (pos - lo)
    worst = max(range(n), key=errors.__getitem__)
    return {
        "samples": n,
        "mae_km": mae_km,
        "rmse_km": rmse_km,
        "mse_km2": mse_km2,
        "bias_km": bias_km,
        "debiased_rmse_km": deb_rmse_km,
        "mape_pct": mape_pct,
        "p95_abs_km": p95_abs_km,
        "max_error_km": errors[worst],
        "max_error_window_center_s": centers[worst],
        "first_window_center_s": centers[0],
        "last_window_center_s": centers[-1],
        "source_segment_indices": indices,
    }


def _finalize_paper_study_delivery(run_dir: Path, report: dict[str, object]) -> bytes:
    """Write report.json, paper-study-delivery.json, and delivery-verification.json matching real fetch()."""
    report_raw = _write_json(run_dir / "report.json", report)
    files = []
    for p in sorted(run_dir.rglob("*")):
        if p.is_file() and p.name not in {DELIVERY, "delivery-verification.json"}:
            rel = p.relative_to(run_dir).as_posix()
            raw = p.read_bytes()
            files.append({"path": rel, "size": len(raw), "sha256": _sha256_bytes(raw)})
    delivery_manifest = {
        "schema_version": 1,
        "pack": "base_pack",
        "run_id": report["run_id"],
        "study": report["study"],
        "profile": report["profile"],
        "status": report["status"],
        "study_plan_sha256": report["study_plan_sha256"],
        "source_sha256": report["source_sha256"],
        "files": files,
    }
    psd_raw = _write_json(run_dir / DELIVERY, delivery_manifest)
    _write_json(
        run_dir / "delivery-verification.json",
        {
            "schema_version": 1,
            "status": "PASS",
            "run_id": report["run_id"],
            "scope": "paper_study_manifest_files",
            "files_verified": len(files),
            "manifest_sha256": _sha256_bytes(psd_raw),
        },
    )
    return report_raw


def _build_synthetic_fixture(root: Path) -> dict[str, object]:
    """Create a complete 192-slot (+ 3 gates + 24 historical Q1/Q2) synthetic Topic 10 workspace."""
    runs_root = root / "output/data"
    runs_root.mkdir(parents=True, exist_ok=True)
    partitions = _build_synthetic_partitions()

    # 1. Create 3 passing Wave 0 Native-Q gates (Q4, stride=8, seed=2026, epochs=1)
    gates_anchor: dict[str, dict[str, str]] = {}
    for model in COMPLETE_MODELS:
        gate_rid = f"20261126T010000Z-base-full-SCM-{model}-gate{model[:2].lower()}"
        gdir = runs_root / gate_rid
        gate_plan = {
            "schema_version": 1,
            "study": "nativeq-target",
            "profile": "gate",
            "gate": None,
            "purpose": f"Synthetic Topic 10 gate for {model}",
            "data": {
                "prepared": NATIVE_Q_PREPARED_DATA,
                "warm_start": NATIVE_Q_WARM_STARTS[model],
            },
            "case": {
                "protocol": "Q4",
                "model": model,
                "seed": 2026,
                "epochs": 1,
                "train_subsample_stride": 8,
            },
        }
        p_sha = plan_sha256(gate_plan)
        _write_json(gdir / "manifest.json", {"schema_version": 1, "run_id": gate_rid, "source_sha256": TOPIC10_SOURCE_SHA})
        _write_json(
            gdir / "request.json",
            {
                "schema_version": 1,
                "pack": "base_pack",
                "run_id": gate_rid,
                "suite": "paper-study",
                "study_plan": gate_plan,
                "study_plan_sha256": p_sha,
            },
        )
        _write_json(gdir / "reports/case.json", gate_plan["case"])
        _write_json(gdir / "reports/native-q-data-manifest.json", {"sha256": EXPECTED_NATIVE_Q_MANIFEST_SHA256})
        _write_json(
            gdir / "reports/target-stage.json",
            {"status": "PASS", "epochs": 1, "history": [{"epoch": 1, "val_rmse_km": 0.25}]},
        )
        _write_json(
            gdir / "reports/study-artifacts.json",
            {
                "status": "PASS",
                "case": gate_plan["case"],
                "train_subsample_stride": 8,
                "full_train_count": 480,
                "active_train_count": 61,
            },
        )
        gate_report = {
            "schema_version": 1,
            "pack": "base_pack",
            "run_id": gate_rid,
            "suite": "paper-study",
            "study": "nativeq-target",
            "profile": "gate",
            "status": "PASS",
            "exit_code": 0,
            "not_run": [],
            "study_plan_sha256": p_sha,
            "source_sha256": TOPIC10_SOURCE_SHA,
            "code_sha256": TOPIC10_CODE_SHA,
            "uv_lock_sha256": UV_LOCK_SHA,
            "metrics": {
                "best_epoch": 1,
                "epochs": 1,
                "heldout_evaluated": False,
                "train_subsample_stride": 8,
                "active_train_count": 61,
            },
        }
        gate_rep_raw = _finalize_paper_study_delivery(gdir, gate_report)
        gates_anchor[model] = {
            "run_id": gate_rid,
            "report_sha256": _sha256_bytes(gate_rep_raw),
        }

    # 2. Populate all 192 formal matrix runs (132 new + 60 reused) and sample_identity_manifest
    new_runs: list[dict[str, object]] = []
    reused_runs: list[dict[str, object]] = []
    identity_runs: dict[str, dict[str, object]] = {}

    for model in ALL_MODELS:
        for protocol in PROTOCOLS:
            pdata = partitions[protocol]
            ho_rows = pdata["heldout_rows"]
            for stride in (1, 2, 4, 8):
                tr_digest = pdata["train_digests"][stride]
                va_digest = pdata["val_digest"]
                ho_digest = pdata["heldout_digest"]
                active_train_n = EXPECTED_ALIGNED_TRAIN_WINDOWS[protocol][stride]
                val_n = EXPECTED_VAL_WINDOWS[protocol]

                for seed in SEEDS:
                    mae_km = _target_mae_km(model, protocol, stride, seed)

                    if model == "CPK-Net":
                        is_new = protocol in ALIGNED_CPK_PROTOCOLS
                        origin = "topic10_new" if is_new else "topic06_reused"
                        rid = f"20261126T020000Z-base-cpk-{protocol}-s{stride}-seed{seed}-{origin[:3]}"
                        rdir = runs_root / rid
                        model_dir = rdir / "project/outputs/networks_results/SCM" / CPK_MODEL_NAME
                        pred_stats = _write_prediction_csv_and_stats(
                            model_dir / f"test_outputs/{protocol}_predictions_s{seed}.csv",
                            ho_rows,
                            mae_km,
                        )
                        val_gap = 2.0 if is_new else 9.0
                        drop_last_flag = (active_train_n > 16 and active_train_n % 16 == 1)
                        _write_json(
                            model_dir / f"train_outputs/{protocol}_summary_s{seed}.json",
                            {
                                "method": "SCM",
                                "model_name": CPK_MODEL_NAME,
                                "parameter_count": CPK_PARAM_COUNT,
                                "seed": seed,
                                "start_epoch": 1,
                                "end_epoch": 100,
                                "val_split_mode": "periodic_blocked",
                                "val_fraction": 0.20,
                                "val_gap_s": val_gap,
                                "train_subsample_stride": stride,
                                "train_sample_count": active_train_n,
                                "val_sample_count": val_n,
                                "train_indices": list(range(active_train_n)),
                                "val_indices": list(range(val_n)),
                                "drop_last_singleton_tail": drop_last_flag,
                            },
                        )
                        _write_json(
                            model_dir / f"train_outputs/{protocol}_history_s{seed}.json",
                            [{"epoch": ep} for ep in range(1, 101)],
                        )

                        tr_cfg = {
                            "epochs": 100,
                            "batch_size": 16,
                            "val_split_mode": "periodic_blocked",
                            "val_fraction": 0.20,
                            "val_gap_s": val_gap,
                            "bproto_radial_clean": True,
                            "bproto_striation_product": True,
                            "bproto_hybrid_ld_readout": True,
                            "bproto_batch_renorm": True,
                        }
                        if stride != 1:
                            tr_cfg["train_subsample_stride"] = stride
                        _write_json(
                            rdir / "request.json",
                            {
                                "schema_version": 1,
                                "pack": "base_pack",
                                "run_id": rid,
                                "suite": "selected",
                                "config": {
                                    "validation": {"seed": seed, "device": "cuda"},
                                    "training": tr_cfg,
                                },
                            },
                        )
                        # Test rekeyed historical cache key for topic06 Q3/Q4 runs
                        recorded_key = (
                            FROZEN_LIVE_SCM_CACHE_KEYS[protocol]
                            if is_new
                            else (REKEY_OLD_Q3_KEY if protocol == "Q3" else REKEY_OLD_Q4_KEY)
                        )
                        _write_json(
                            rdir / "data_identity.json",
                            {"method_cache_keys": {"SCM": recorded_key}},
                        )
                        _write_json(
                            rdir / "delivery-verification.json",
                            {
                                "schema_version": 1,
                                "status": "PASS",
                                "run_id": rid,
                                "scope": "visualization_manifest_files",
                            },
                        )
                        _write_json(
                            rdir / "report.json",
                            {
                                "schema_version": 1,
                                "pack": "base_pack",
                                "run_id": rid,
                                "status": "PASS",
                                "exit_code": 0,
                                "not_run": [],
                                "source_sha256": TOPIC10_SOURCE_SHA if is_new else TOPIC06_SOURCE_SHA,
                                "uv_lock_sha256": UV_LOCK_SHA,
                                "checks": [
                                    {"name": "snapshot_integrity", "status": "PASS"},
                                    {"name": "data_generation", "status": "SKIP"},
                                    {"name": "train_SCM_scm_complex_bridge_proto_net_range", "status": "PASS"},
                                ],
                                "dataset_cache": {"reused": True, "method_cache_keys": {"SCM": recorded_key}},
                                "metrics": [
                                    {
                                        "method": "SCM",
                                        "model": CPK_MODEL_NAME,
                                        "epochs": 100,
                                        **{k: v for k, v in pred_stats.items() if k != "mse_km2"},
                                    }
                                ],
                            },
                        )
                        entry = {
                            "run_id": rid,
                            "channel": "base_pack",
                            "model": "CPK-Net",
                            "protocol": protocol,
                            "stride": stride,
                            "seed": seed,
                        }
                        if is_new:
                            new_runs.append(entry)
                        else:
                            reused_runs.append({**entry, "source_origin": origin})

                        rekey_binding = (
                            None
                            if is_new
                            else {
                                "historical_cache_key": recorded_key,
                                "live_cache_key": FROZEN_LIVE_SCM_CACHE_KEYS[protocol],
                                "rekey_report_mapped": True,
                                "hdf5_sha_verified_equal": True,
                            }
                        )
                        identity_runs[rid] = {
                            "run_id": rid,
                            "channel": "base_pack",
                            "source_origin": origin,
                            "model": "CPK-Net",
                            "protocol": protocol,
                            "stride": stride,
                            "seed": seed,
                            "mapping_source": (
                                "summary_train_val_indices_via_live_cache_symlink"
                                if is_new
                                else "summary_train_val_indices_via_rekeyed_live_cache_symlink"
                            ),
                            "train_h5_path": f"/synthetic/{protocol}_train.h5",
                            "train_h5_sha256": _sha256_bytes(f"bp-train-{protocol}".encode()),
                            "heldout_h5_path": f"/synthetic/{protocol}_test.h5",
                            "heldout_h5_sha256": _sha256_bytes(f"bp-test-{protocol}".encode()),
                            "rekey_binding": rekey_binding,
                            "train": copy.deepcopy(tr_digest),
                            "validation": copy.deepcopy(va_digest),
                            "heldout": copy.deepcopy(ho_digest),
                        }
                    else:
                        is_new = stride != 1
                        origin = "topic10_new" if is_new else "topic02_reused"
                        rid = f"20261126T030000Z-base-nq-{model}-{protocol}-s{stride}-seed{seed}"
                        rdir = runs_root / rid
                        pred_stats = _write_prediction_csv_and_stats(
                            rdir / "reports/heldout-predictions.csv",
                            ho_rows,
                            mae_km,
                        )
                        case_dict: dict[str, object] = {
                            "protocol": protocol,
                            "model": model,
                            "seed": seed,
                            "epochs": 100,
                        }
                        if is_new:
                            case_dict["train_subsample_stride"] = stride

                        study_plan = {
                            "schema_version": 1,
                            "study": "nativeq-target",
                            "profile": "formal",
                            "gate": (
                                gates_anchor[model]
                                if is_new
                                else {"run_id": f"20261109T020000Z-oldgate-{model}", "report_sha256": "9" * 64}
                            ),
                            "purpose": "Synthetic Topic 10 formal Native-Q run",
                            "data": {
                                "prepared": NATIVE_Q_PREPARED_DATA,
                                "warm_start": NATIVE_Q_WARM_STARTS[model],
                            },
                            "case": case_dict,
                        }
                        p_sha = plan_sha256(study_plan)
                        _write_json(
                            rdir / "manifest.json",
                            {
                                "schema_version": 1,
                                "run_id": rid,
                                "source_sha256": TOPIC10_SOURCE_SHA if is_new else TOPIC02_CODE_SHA,
                            },
                        )
                        _write_json(
                            rdir / "request.json",
                            {
                                "schema_version": 1,
                                "pack": "base_pack",
                                "run_id": rid,
                                "suite": "paper-study",
                                "study_plan": study_plan,
                                "study_plan_sha256": p_sha,
                            },
                        )
                        _write_json(rdir / "reports/case.json", case_dict)
                        _write_json(
                            rdir / "reports/native-q-data-manifest.json",
                            {"sha256": EXPECTED_NATIVE_Q_MANIFEST_SHA256},
                        )
                        _write_json(
                            rdir / "reports/target-stage.json",
                            {
                                "status": "PASS",
                                "epochs": 100,
                                "history": [{"epoch": ep} for ep in range(1, 101)],
                            },
                        )
                        ho_metrics: dict[str, object] = {
                            "samples": pred_stats["samples"],
                            "mae_km": pred_stats["mae_km"],
                            "rmse_km": pred_stats["rmse_km"],
                        }
                        if model == "ACA_Author":
                            ho_metrics["mse_km2"] = pred_stats["mse_km2"]
                        _write_json(
                            rdir / "reports/heldout-stage.json",
                            {"status": "PASS", "metrics": ho_metrics},
                        )
                        art_payload: dict[str, object] = {
                            "status": "PASS",
                            "case": case_dict,
                        }
                        if is_new:
                            art_payload.update(
                                {
                                    "train_subsample_stride": stride,
                                    "full_train_count": EXPECTED_ALIGNED_TRAIN_WINDOWS[protocol][1],
                                    "active_train_count": active_train_n,
                                    "active_train_source_segment_idx_sha256": tr_digest["ids_sha256"],
                                }
                            )
                        _write_json(rdir / "reports/study-artifacts.json", art_payload)
                        if is_new and model == "ACA_Author":
                            _write_json(
                                rdir / "reports/aca-summary.json",
                                {
                                    "status": "PASS",
                                    "train_subsample_stride": stride,
                                    "full_train_count": EXPECTED_ALIGNED_TRAIN_WINDOWS[protocol][1],
                                    "active_train_count": active_train_n,
                                    "active_train_source_segment_idx_sha256": tr_digest["ids_sha256"],
                                },
                            )
                        rep_metrics: dict[str, object] = {
                            "best_epoch": 90,
                            "epochs": 100,
                            "heldout_evaluated": True,
                            **ho_metrics,
                        }
                        if is_new:
                            rep_metrics["train_subsample_stride"] = stride
                            rep_metrics["active_train_count"] = active_train_n
                        nq_report = {
                            "schema_version": 1,
                            "pack": "base_pack",
                            "run_id": rid,
                            "suite": "paper-study",
                            "study": "nativeq-target",
                            "profile": "formal",
                            "status": "PASS",
                            "exit_code": 0,
                            "not_run": [],
                            "study_plan_sha256": p_sha,
                            "source_sha256": TOPIC10_SOURCE_SHA if is_new else TOPIC02_CODE_SHA,
                            "code_sha256": TOPIC10_CODE_SHA if is_new else TOPIC02_CODE_SHA,
                            "uv_lock_sha256": UV_LOCK_SHA,
                            "metrics": rep_metrics,
                        }
                        _finalize_paper_study_delivery(rdir, nq_report)

                        entry = {
                            "run_id": rid,
                            "channel": "nativeq_target",
                            "model": model,
                            "protocol": protocol,
                            "stride": stride,
                            "seed": seed,
                        }
                        if is_new:
                            new_runs.append(entry)
                        else:
                            reused_runs.append({**entry, "source_origin": origin})

                        identity_runs[rid] = {
                            "run_id": rid,
                            "channel": "nativeq_target",
                            "source_origin": origin,
                            "model": model,
                            "protocol": protocol,
                            "stride": stride,
                            "seed": seed,
                            "mapping_source": (
                                "target_stage_train_validation_rows"
                                if model != "ACA_Author"
                                else (
                                    "aca_summary_and_study_artifacts_active_train_ids"
                                    if is_new
                                    else "historical_full_manifest_verified_rows_and_frozen_entrypoint"
                                )
                            ),
                            "train_h5_path": f"/synthetic/native_q/{protocol}/{model}/target.h5",
                            "train_h5_sha256": _sha256_bytes(f"nq-target-{protocol}-{model}".encode()),
                            "heldout_h5_path": f"/synthetic/native_q/{protocol}/{model}/heldout.h5",
                            "heldout_h5_sha256": _sha256_bytes(f"nq-heldout-{protocol}-{model}".encode()),
                            "rekey_binding": None,
                            "train": copy.deepcopy(tr_digest),
                            "validation": copy.deepcopy(va_digest),
                            "heldout": copy.deepcopy(ho_digest),
                        }

    # 3. Populate 24 historical Q1/Q2 val_gap_s=1.0 CPK-Net runs for exact window sensitivity
    historical_cpk_q1_q2_runs: list[dict[str, object]] = []
    for protocol in ALIGNED_CPK_PROTOCOLS:
        ho_rows = partitions[protocol]["heldout_rows"]
        for stride in (1, 2, 4, 8):
            hist_train_n = EXPECTED_HISTORICAL_Q1_Q2_TRAIN_WINDOWS[protocol][stride]
            val_n = EXPECTED_VAL_WINDOWS[protocol]
            for seed in SEEDS:
                rid = f"20261112T040000Z-hist-cpk-{protocol}-s{stride}-seed{seed}"
                rdir = runs_root / rid
                model_dir = rdir / "project/outputs/networks_results/SCM" / CPK_MODEL_NAME
                mae_km = _target_mae_km("CPK-Net", protocol, stride, seed, historical=True)
                pred_stats = _write_prediction_csv_and_stats(
                    model_dir / f"test_outputs/{protocol}_predictions_s{seed}.csv",
                    ho_rows,
                    mae_km,
                )
                _write_json(
                    model_dir / f"train_outputs/{protocol}_summary_s{seed}.json",
                    {
                        "method": "SCM",
                        "model_name": CPK_MODEL_NAME,
                        "parameter_count": CPK_PARAM_COUNT,
                        "seed": seed,
                        "start_epoch": 1,
                        "end_epoch": 100,
                        "val_split_mode": "periodic_blocked",
                        "val_fraction": 0.20,
                        "val_gap_s": 1.0,
                        "train_subsample_stride": stride,
                        "train_sample_count": hist_train_n,
                        "val_sample_count": val_n,
                        "train_indices": list(range(hist_train_n)),
                        "val_indices": list(range(val_n)),
                    },
                )
                _write_json(
                    model_dir / f"train_outputs/{protocol}_history_s{seed}.json",
                    [{"epoch": ep} for ep in range(1, 101)],
                )
                tr_cfg = {
                    "epochs": 100,
                    "batch_size": 16,
                    "val_split_mode": "periodic_blocked",
                    "val_fraction": 0.20,
                    "val_gap_s": 1.0,
                }
                if stride != 1:
                    tr_cfg["train_subsample_stride"] = stride
                _write_json(
                    rdir / "request.json",
                    {
                        "schema_version": 1,
                        "pack": "base_pack",
                        "run_id": rid,
                        "suite": "selected",
                        "config": {"validation": {"seed": seed}, "training": tr_cfg},
                    },
                )
                _write_json(
                    rdir / "data_identity.json",
                    {"method_cache_keys": {"SCM": FROZEN_LIVE_SCM_CACHE_KEYS[protocol]}},
                )
                _write_json(
                    rdir / "delivery-verification.json",
                    {"schema_version": 1, "status": "PASS", "run_id": rid},
                )
                _write_json(
                    rdir / "report.json",
                    {
                        "schema_version": 1,
                        "pack": "base_pack",
                        "run_id": rid,
                        "status": "PASS",
                        "exit_code": 0,
                        "not_run": [],
                        "source_sha256": TOPIC06_SOURCE_SHA,
                        "uv_lock_sha256": UV_LOCK_SHA,
                        "metrics": [
                            {
                                "method": "SCM",
                                "model": CPK_MODEL_NAME,
                                "epochs": 100,
                                **{k: v for k, v in pred_stats.items() if k != "mse_km2"},
                            }
                        ],
                    },
                )
                historical_cpk_q1_q2_runs.append(
                    {"run_id": rid, "protocol": protocol, "stride": stride, "seed": seed}
                )

    # 4. Build sample_identity_manifest.json and ledger.json
    protocol_references = {}
    for q in PROTOCOLS:
        hd = partitions[q]["heldout_digest"]
        protocol_references[q] = {
            "heldout_count": hd["count"],
            "heldout_ids_sha256": hd["ids_sha256"],
            "heldout_centers_float64_sha256": hd["centers_float64_sha256"],
            "heldout_label_float32_sha256": hd["label_float32_sha256"],
            "heldout_rows": partitions[q]["heldout_rows"],
        }

    aligned_q1_q2_ids = {
        q: {
            str(s): {
                "count": len(partitions[q]["train_ids"][s]),
                "ids_sha256": compact_int_sha256(partitions[q]["train_ids"][s]),
                "ids": partitions[q]["train_ids"][s],
            }
            for s in (1, 2, 4, 8)
        }
        for q in ALIGNED_CPK_PROTOCOLS
    }
    hist_q1_q2_ids = {
        q: {
            str(s): {
                "count": len(partitions[q]["hist_train_ids"][s]),
                "ids_sha256": compact_int_sha256(partitions[q]["hist_train_ids"][s]),
                "ids": partitions[q]["hist_train_ids"][s],
            }
            for s in (1, 2, 4, 8)
        }
        for q in ALIGNED_CPK_PROTOCOLS
    }

    sample_identity = {
        "schema_version": 1,
        "status": "PASS",
        "native_q_manifest_sha256": EXPECTED_NATIVE_Q_MANIFEST_SHA256,
        "cache_integrity": {
            "Q1_SCM": {
                "cache_key": FROZEN_LIVE_SCM_CACHE_KEYS["Q1"],
                "train_h5_path": "/synthetic/Q1_train.h5",
                "train_h5_sha256": _sha256_bytes(b"q1-train-h5"),
                "test_h5_path": "/synthetic/Q1_test.h5",
                "test_h5_sha256": _sha256_bytes(b"q1-test-h5"),
                "matches_wave0_baseline": True,
            },
            "Q2_SCM": {
                "cache_key": FROZEN_LIVE_SCM_CACHE_KEYS["Q2"],
                "train_h5_path": "/synthetic/Q2_train.h5",
                "train_h5_sha256": _sha256_bytes(b"q1-test-h5"),
                "test_h5_path": "/synthetic/Q2_test.h5",
                "test_h5_sha256": _sha256_bytes(b"q1-train-h5"),
                "matches_wave0_baseline": True,
            },
        },
        "protocol_references": protocol_references,
        "runs": identity_runs,
        "aligned_cpk_q1_q2_train_ids": aligned_q1_q2_ids,
        "historical_cpk_q1_q2_train_ids": hist_q1_q2_ids,
    }

    ledger = {
        "schema_version": 1,
        "frozen_anchors": {
            "topic10_code_sha256": TOPIC10_CODE_SHA,
            "topic10_source_sha256": TOPIC10_SOURCE_SHA,
            "uv_lock_sha256": UV_LOCK_SHA,
            "gates": gates_anchor,
        },
        "new_runs": new_runs,
        "reused_runs": reused_runs,
        "historical_cpk_q1_q2_runs": historical_cpk_q1_q2_runs,
    }

    ledger_path = root / "ledger.json"
    identity_path = root / "sample_identity_manifest.json"
    _write_json(ledger_path, ledger)
    _write_json(identity_path, sample_identity)

    return {
        "root": root,
        "runs_root": runs_root,
        "ledger_path": ledger_path,
        "identity_path": identity_path,
        "ledger": ledger,
        "sample_identity": sample_identity,
    }


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


class Topic10SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="swellex-topic10-summary-test-")
        cls.base_root = Path(cls._tmpdir.name).resolve() / "fixture"
        cls.fixture = _build_synthetic_fixture(cls.base_root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _clone_fixture(self) -> tuple[tempfile.TemporaryDirectory[str], Path, Path, Path, Path]:
        tmp = tempfile.TemporaryDirectory(prefix="swellex-topic10-mut-")
        cloned = Path(tmp.name).resolve() / "ws"
        shutil.copytree(self.base_root, cloned)
        return (
            tmp,
            cloned,
            cloned / "ledger.json",
            cloned / "sample_identity_manifest.json",
            cloned / "output/data/topic10-complete-sparse-summary",
        )

    def test_pure_stdlib_imports_block_heavy_libraries(self) -> None:
        code = """import importlib.abc, sys
class BlockHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy', 'scipy', 'h5py', 'matplotlib', 'pandas'}:
            raise AssertionError(f'Forbidden heavy import: {fullname}')
sys.meta_path.insert(0, BlockHeavy())
import scripts.remote_workflow.topic10_complete_sparse_summary as mod
parser = mod.build_parser()
b = mod.compute_method_step_budget('CPK-Net', 241, 100)
assert b['steps_per_epoch'] == 15 and b['tail_batch_size'] == 1 and b['total_updates'] == 1500
"""
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=PROJECT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_protected_output_directories_refused(self) -> None:
        for rel in PROTECTED_OUTPUT_REL_DIRS:
            # Against real repo root
            for target in (PROJECT / rel, PROJECT / rel / "nested_subdir"):
                with self.assertRaisesRegex(ValueError, "protected historical summary directory"):
                    assert_safe_output_dir(target)
            # Against custom project_root inside summarize_topic10
            custom_target = self.base_root / rel
            with self.assertRaisesRegex(ValueError, "protected historical summary directory"):
                summarize_topic10(
                    ledger_path=self.fixture["ledger_path"],
                    sample_identity_path=self.fixture["identity_path"],
                    mode="endpoints",
                    output_dir=custom_target,
                    project_root=self.base_root,
                    runs_root=self.fixture["runs_root"],
                )
            self.assertFalse(custom_target.exists())

    def test_full4_mode_end_to_end_and_exact_statistics(self) -> None:
        with tempfile.TemporaryDirectory(prefix="swellex-topic10-out-full4-") as out_tmp:
            out_dir = Path(out_tmp).resolve() / "summary_full4"
            rc = main(
                [
                    "--ledger",
                    str(self.fixture["ledger_path"]),
                    "--sample-identity",
                    str(self.fixture["identity_path"]),
                    "--mode",
                    "full4",
                    "--output-dir",
                    str(out_dir),
                    "--project-root",
                    str(self.base_root),
                    "--runs-root",
                    str(self.fixture["runs_root"]),
                ]
            )
            self.assertEqual(rc, 0)

            for fname in OUTPUT_FILENAMES:
                self.assertTrue((out_dir / fname).is_file(), f"Missing output file: {fname}")

            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["mode"], "full4")
            self.assertEqual(summary["active_strides"], [1, 2, 4, 8])
            self.assertEqual(
                summary["counts"],
                {
                    **summary["counts"],
                    "total_slots": 192,
                    "new_slots": 132,
                    "new_nativeq_slots": 108,
                    "new_base_pack_slots": 24,
                    "reused_slots": 60,
                    "reused_topic02_slots": 36,
                    "reused_topic06_slots": 24,
                    "gates_verified": 3,
                    "historical_cpk_q1_q2_slots": 24,
                },
            )
            self.assertTrue(all(v is True for k, v in summary["checks"].items() if k != "zone_boundaries_km"))
            self.assertEqual(
                summary["frozen_anchors"]["method_budget_disclosures"]["MTCL_Paper"]["trainable_finetune_params"],
                348801,
            )

            # Verify exact column schemas and strict new vs reused isolation
            new_cols, new_rows = _read_csv_rows(out_dir / "new_slots.csv")
            reused_cols, reused_rows = _read_csv_rows(out_dir / "reused_anchors.csv")
            all_cols, all_rows = _read_csv_rows(out_dir / "complete_methods_matrix.csv")
            self.assertEqual(new_cols, SLOT_MATRIX_COLUMNS)
            self.assertEqual(reused_cols, SLOT_MATRIX_COLUMNS)
            self.assertEqual(all_cols, SLOT_MATRIX_COLUMNS)
            self.assertEqual(len(new_rows), 132)
            self.assertEqual(len(reused_rows), 60)
            self.assertEqual(len(all_rows), 192)
            self.assertTrue(all(r["source_origin"] == "topic10_new" for r in new_rows))
            self.assertTrue(all(r["source_origin"] in {"topic02_reused", "topic06_reused"} for r in reused_rows))
            self.assertTrue({r["run_id"] for r in new_rows}.isdisjoint({r["run_id"] for r in reused_rows}))
            self.assertEqual(
                {r["run_id"] for r in new_rows} | {r["run_id"] for r in reused_rows},
                {r["run_id"] for r in all_rows},
            )

            # Verify orthogonal RMSE decomposition & exhaustive zone counts across all 192 slots
            for r in all_rows:
                self.assertEqual(
                    int(r["near_samples"]) + int(r["mid_samples"]) + int(r["far_samples"]),
                    int(r["test_samples"]),
                )
                for prefix in ("", "near_", "mid_", "far_"):
                    rmse = float(r[f"{prefix}rmse_m"])
                    deb = float(r[f"{prefix}debiased_rmse_m"])
                    bias = float(r[f"{prefix}bias_m"])
                    self.assertTrue(
                        math.isclose(rmse * rmse, deb * deb + bias * bias, rel_tol=1e-7, abs_tol=1e-6),
                        f"Orthogonal check failed on {r['run_id']} {prefix}",
                    )

            # Verify within-seed-then-across-seeds aggregation on Macro_Q1_Q4 for CPK-Net @ 100%
            agg_cols, agg_rows = _read_csv_rows(out_dir / "aggregated_metrics.csv")
            self.assertEqual(agg_cols, AGGREGATED_METRICS_COLUMNS)
            macro_cpk_100 = next(
                r for r in agg_rows
                if r["scope"] == "Macro_Q1_Q4" and r["model"] == "CPK-Net" and r["stride"] == "1"
            )
            slot_maes = {
                (r["protocol"], int(r["seed"])): float(r["mae_m"])
                for r in all_rows
                if r["model"] == "CPK-Net" and r["stride"] == "1"
            }
            within_seed_means = [
                sum(slot_maes[(q, sd)] for q in PROTOCOLS) / 4.0
                for sd in SEEDS
            ]
            expected_macro_mean = sum(within_seed_means) / 3.0
            expected_macro_sd = statistics.stdev(within_seed_means)
            naive_pooled_12_sd = statistics.stdev(slot_maes.values())
            self.assertAlmostEqual(float(macro_cpk_100["mae_mean_m"]), expected_macro_mean, places=6)
            self.assertAlmostEqual(float(macro_cpk_100["mae_sd_m"]), expected_macro_sd, places=6)
            # Confirm our fixture genuinely distinguishes within-seed SD from naive pooled-12 SD!
            self.assertGreater(abs(expected_macro_sd - naive_pooled_12_sd), 2.0)

            # Verify paired differences, overtakes, and exact adjacent sign changes
            pair_cols, pair_rows = _read_csv_rows(out_dir / "paired_differences.csv")
            self.assertEqual(pair_cols, PAIRED_DIFFERENCES_COLUMNS)
            q1_aca_100 = next(
                r for r in pair_rows
                if r["scope"] == "Q1" and r["comparator"] == "ACA_Author" and r["stride"] == "1"
            )
            self.assertEqual(q1_aca_100["comparator_overtakes_cpk"], "True")
            self.assertEqual(q1_aca_100["cpk_wins_count"], "0")
            self.assertEqual(q1_aca_100["sign_consistent"], "True")
            self.assertAlmostEqual(float(q1_aca_100["diff_mae_mean_m"]), 10.0, places=3)

            overtake_keys = {(o["scope"], o["comparator"], o["stride"]) for o in summary["overtakes"]}
            self.assertIn(("Q1", "ACA_Author", 1), overtake_keys)
            self.assertIn(("Q1", "ACA_Author", 2), overtake_keys)
            self.assertIn(("Q2", "LD_Paper", 1), overtake_keys)

            sign_keys = {
                (s["scope"], s["comparator"], s["from_stride"], s["to_stride"], s["direction"])
                for s in summary["sign_changes"]
            }
            self.assertIn(("Q1", "ACA_Author", 2, 4, "comparator_to_cpk"), sign_keys)
            self.assertIn(("Q2", "LD_Paper", 1, 2, "comparator_to_cpk"), sign_keys)

            # Verify OLS slopes & R^2
            slope_cols, slope_rows = _read_csv_rows(out_dir / "degradation_slopes.csv")
            self.assertEqual(slope_cols, DEGRADATION_SLOPES_COLUMNS)
            macro_cpk_slope = next(
                r for r in slope_rows if r["scope"] == "Macro_Q1_Q4" and r["model"] == "CPK-Net"
            )
            # Planted CPK slopes: Q1=8, Q2=9, Q3=7, Q4=8 -> exact macro mean = 8.0 m / halving, R^2 = 1.0
            self.assertAlmostEqual(float(macro_cpk_slope["slope_mae_mean_m_per_halving"]), 8.0, places=3)
            self.assertAlmostEqual(float(macro_cpk_slope["slope_r2_mean"]), 1.0, places=5)

            # Verify exact Q1/Q2 window sensitivity set intersections (matching SwellEx §3.2 numbers!)
            ws_cols, ws_rows = _read_csv_rows(out_dir / "window_sensitivity_q1_q2.csv")
            self.assertEqual(ws_cols, WINDOW_SENSITIVITY_COLUMNS)
            self.assertEqual(len(ws_rows), 12)  # (Q1, Q2, Q1_Q2_Mean) x 4 strides
            ws_by_key = {(r["protocol"], int(r["stride"])): r for r in ws_rows}
            self.assertEqual(
                (
                    int(ws_by_key[("Q1", 1)]["old_train_windows"]),
                    int(ws_by_key[("Q1", 1)]["new_train_windows"]),
                    int(ws_by_key[("Q1", 1)]["shared_train_windows"]),
                    int(ws_by_key[("Q1", 1)]["old_only_windows"]),
                    int(ws_by_key[("Q1", 1)]["new_only_windows"]),
                ),
                (640, 630, 630, 10, 0),
            )
            self.assertEqual(
                (
                    int(ws_by_key[("Q1", 8)]["old_train_windows"]),
                    int(ws_by_key[("Q1", 8)]["new_train_windows"]),
                    int(ws_by_key[("Q1", 8)]["shared_train_windows"]),
                    int(ws_by_key[("Q1", 8)]["old_only_windows"]),
                    int(ws_by_key[("Q1", 8)]["new_only_windows"]),
                ),
                (81, 80, 24, 57, 56),
            )
            self.assertEqual(
                (
                    int(ws_by_key[("Q2", 1)]["old_train_windows"]),
                    int(ws_by_key[("Q2", 1)]["new_train_windows"]),
                    int(ws_by_key[("Q2", 1)]["shared_train_windows"]),
                    int(ws_by_key[("Q2", 1)]["old_only_windows"]),
                    int(ws_by_key[("Q2", 1)]["new_only_windows"]),
                ),
                (560, 550, 550, 10, 0),
            )
            self.assertEqual(
                (
                    int(ws_by_key[("Q2", 8)]["old_train_windows"]),
                    int(ws_by_key[("Q2", 8)]["new_train_windows"]),
                    int(ws_by_key[("Q2", 8)]["shared_train_windows"]),
                    int(ws_by_key[("Q2", 8)]["old_only_windows"]),
                    int(ws_by_key[("Q2", 8)]["new_only_windows"]),
                ),
                (71, 70, 21, 50, 49),
            )
            self.assertEqual(ws_by_key[("Q1", 1)]["comparison_type"], "10_window_purge_only")
            self.assertEqual(ws_by_key[("Q1", 8)]["comparison_type"], "gap_change_plus_re_subsampling")
            self.assertEqual(int(ws_by_key[("Q1_Q2_Mean", 8)]["shared_train_windows"]), 45)

            # Verify method_budgets.csv (Q4 @ 50% CPK drop_last=True -> 15 steps; MTCL 25%/12.5% & LD Q4 12.5% full-batch)
            b_cols, b_rows = _read_csv_rows(out_dir / "method_budgets.csv")
            self.assertEqual(b_cols, METHOD_BUDGETS_COLUMNS)
            self.assertEqual(len(b_rows), 64)
            b_map = {(r["model"], r["protocol"], int(r["stride"])): r for r in b_rows}
            cpk_q4_50 = b_map[("CPK-Net", "Q4", 2)]
            self.assertEqual(int(cpk_q4_50["steps_per_epoch"]), 15)
            self.assertEqual(int(cpk_q4_50["tail_batch_size"]), 1)
            self.assertEqual(int(cpk_q4_50["total_updates"]), 1500)
            self.assertEqual(cpk_q4_50["full_batch_degenerated"], "False")
            self.assertEqual(b_map[("LD_Paper", "Q4", 8)]["full_batch_degenerated"], "True")
            self.assertEqual(b_map[("LD_Paper", "Q1", 8)]["full_batch_degenerated"], "False")
            for q in PROTOCOLS:
                self.assertEqual(b_map[("MTCL_Paper", q, 4)]["full_batch_degenerated"], "True")
                self.assertEqual(b_map[("MTCL_Paper", q, 8)]["full_batch_degenerated"], "True")
                self.assertEqual(b_map[("MTCL_Paper", q, 2)]["full_batch_degenerated"], "False")

    def test_endpoints_mode_filters_full_ledger_and_external_historical_ledger(self) -> None:
        with tempfile.TemporaryDirectory(prefix="swellex-topic10-out-ep-") as out_tmp:
            tmp_path = Path(out_tmp).resolve()
            out_dir = tmp_path / "summary_endpoints"
            # Split historical runs into separate CLI ledger to verify --historical-cpk-q1-q2-ledger
            stripped_ledger = copy.deepcopy(self.fixture["ledger"])
            hist_only = stripped_ledger.pop("historical_cpk_q1_q2_runs")
            ledger_no_hist = tmp_path / "ledger_no_hist.json"
            hist_ledger_path = tmp_path / "hist_ledger.json"
            _write_json(ledger_no_hist, stripped_ledger)
            _write_json(hist_ledger_path, {"historical_cpk_q1_q2_runs": hist_only})

            rc = main(
                [
                    "--ledger",
                    str(ledger_no_hist),
                    "--sample-identity",
                    str(self.fixture["identity_path"]),
                    "--mode",
                    "endpoints",
                    "--output-dir",
                    str(out_dir),
                    "--project-root",
                    str(self.base_root),
                    "--runs-root",
                    str(self.fixture["runs_root"]),
                    "--historical-cpk-q1-q2-ledger",
                    str(hist_ledger_path),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["mode"], "endpoints")
            self.assertEqual(summary["active_strides"], [1, 8])
            self.assertEqual(summary["counts"]["total_slots"], 96)
            self.assertEqual(summary["counts"]["new_slots"], 48)
            self.assertEqual(summary["counts"]["new_nativeq_slots"], 36)
            self.assertEqual(summary["counts"]["new_base_pack_slots"], 12)
            self.assertEqual(summary["counts"]["reused_slots"], 48)
            self.assertEqual(summary["counts"]["reused_topic02_slots"], 36)
            self.assertEqual(summary["counts"]["reused_topic06_slots"], 12)
            self.assertEqual(summary["counts"]["historical_cpk_q1_q2_slots"], 12)

            _, slope_rows = _read_csv_rows(out_dir / "degradation_slopes.csv")
            self.assertTrue(all(r["slope_r2_mean"] == "" for r in slope_rows))
            _, ws_rows = _read_csv_rows(out_dir / "window_sensitivity_q1_q2.csv")
            self.assertEqual(len(ws_rows), 6)  # (Q1, Q2, Q1_Q2_Mean) x {1, 8}
            sign_keys = {
                (s["scope"], s["comparator"], s["from_stride"], s["to_stride"], s["direction"])
                for s in summary["sign_changes"]
            }
            self.assertIn(("Q1", "ACA_Author", 1, 8, "comparator_to_cpk"), sign_keys)
            self.assertIn(("Q2", "LD_Paper", 1, 8, "comparator_to_cpk"), sign_keys)

    # ------------------------------------------------------------------
    # Comprehensive negative controls
    # ------------------------------------------------------------------

    def test_negative_mismatched_code_sha256_on_new_nativeq(self) -> None:
        tmp, ws, ledger_p, id_p, out_dir = self._clone_fixture()
        try:
            ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
            target_run = next(r for r in ledger["new_runs"] if r["channel"] == "nativeq_target" and r["stride"] == 8)
            rdir = ws / "output/data" / target_run["run_id"]
            rep = json.loads((rdir / "report.json").read_text(encoding="utf-8"))
            rep["code_sha256"] = "0" * 64
            _finalize_paper_study_delivery(rdir, rep)
            with self.assertRaisesRegex(ValueError, "code_sha256"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )
        finally:
            tmp.cleanup()

    def test_negative_mismatched_source_sha256_on_new_base_pack(self) -> None:
        tmp, ws, ledger_p, id_p, out_dir = self._clone_fixture()
        try:
            ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
            target_run = next(r for r in ledger["new_runs"] if r["channel"] == "base_pack" and r["stride"] == 8)
            rdir = ws / "output/data" / target_run["run_id"]
            rep = json.loads((rdir / "report.json").read_text(encoding="utf-8"))
            rep["source_sha256"] = "1" * 64
            _write_json(rdir / "report.json", rep)
            with self.assertRaisesRegex(ValueError, "source_sha256"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )
        finally:
            tmp.cleanup()

    def test_negative_data_generation_not_skip_and_cache_not_reused(self) -> None:
        tmp, ws, ledger_p, id_p, out_dir = self._clone_fixture()
        try:
            ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
            target_run = next(r for r in ledger["new_runs"] if r["channel"] == "base_pack" and r["stride"] == 1)
            rdir = ws / "output/data" / target_run["run_id"]
            rep = json.loads((rdir / "report.json").read_text(encoding="utf-8"))
            rep["checks"][1]["status"] = "PASS"
            _write_json(rdir / "report.json", rep)
            with self.assertRaisesRegex(ValueError, "data_generation"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )
            # Restore SKIP, break dataset_cache.reused
            rep["checks"][1]["status"] = "SKIP"
            rep["dataset_cache"]["reused"] = False
            _write_json(rdir / "report.json", rep)
            with self.assertRaisesRegex(ValueError, "dataset_cache.reused"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )
        finally:
            tmp.cleanup()

    def test_negative_mismatched_hdf5_partition_digest_across_methods(self) -> None:
        tmp, ws, ledger_p, id_p, out_dir = self._clone_fixture()
        try:
            manifest = json.loads(id_p.read_text(encoding="utf-8"))
            ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
            target_run = next(
                r for r in ledger["new_runs"]
                if r["model"] == "LD_Paper" and r["protocol"] == "Q1" and r["stride"] == 8 and r["seed"] == 2026
            )
            manifest["runs"][target_run["run_id"]]["train"]["ids_sha256"] = "e" * 64
            _write_json(id_p, manifest)
            with self.assertRaisesRegex(ValueError, "Cross-method sample-identity mismatch"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )
        finally:
            tmp.cleanup()

    def test_negative_tampered_prediction_csv_metric_label_id_and_aca_mse(self) -> None:
        # 1) Tampered prediction value (metric mismatch vs report.json)
        tmp, ws, ledger_p, id_p, out_dir = self._clone_fixture()
        try:
            ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
            bp_run = next(r for r in ledger["new_runs"] if r["channel"] == "base_pack" and r["stride"] == 8)
            pcsv = next(
                (ws / "output/data" / bp_run["run_id"] / "project/outputs/networks_results/SCM" / CPK_MODEL_NAME / "test_outputs")
                .glob("*_predictions_*.csv")
            )
            lines = pcsv.read_text(encoding="utf-8").splitlines()
            parts = lines[1].split(",")
            new_pred = float(parts[3]) + 0.5
            parts[3] = f"{new_pred:.6f}"
            parts[5] = f"{abs(new_pred - float(parts[4])):.6f}"
            lines[1] = ",".join(parts)
            pcsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "recomputed mae_km"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )
        finally:
            tmp.cleanup()

        # 2) Tampered true_range_km label vs protocol_references
        tmp, ws, ledger_p, id_p, out_dir = self._clone_fixture()
        try:
            ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
            bp_run = next(r for r in ledger["new_runs"] if r["channel"] == "base_pack" and r["stride"] == 8)
            pcsv = next(
                (ws / "output/data" / bp_run["run_id"] / "project/outputs/networks_results/SCM" / CPK_MODEL_NAME / "test_outputs")
                .glob("*_predictions_*.csv")
            )
            lines = pcsv.read_text(encoding="utf-8").splitlines()
            parts = lines[1].split(",")
            new_true = float(parts[4]) + 0.05
            parts[4] = f"{new_true:.6f}"
            parts[5] = f"{abs(float(parts[3]) - new_true):.6f}"
            lines[1] = ",".join(parts)
            pcsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Prediction rows differ from the test dataset"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )
        finally:
            tmp.cleanup()

        # 3) Tampered source_segment_idx
        tmp, ws, ledger_p, id_p, out_dir = self._clone_fixture()
        try:
            ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
            bp_run = next(r for r in ledger["new_runs"] if r["channel"] == "base_pack" and r["stride"] == 8)
            pcsv = next(
                (ws / "output/data" / bp_run["run_id"] / "project/outputs/networks_results/SCM" / CPK_MODEL_NAME / "test_outputs")
                .glob("*_predictions_*.csv")
            )
            lines = pcsv.read_text(encoding="utf-8").splitlines()
            parts = lines[1].split(",")
            parts[1] = str(int(parts[1]) - 1)
            lines[1] = ",".join(parts)
            pcsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Prediction rows differ from the test dataset"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )
        finally:
            tmp.cleanup()

        # 4) Tampered ACA mse_km2 disagreeing with recomputed RMSE
        tmp, ws, ledger_p, id_p, out_dir = self._clone_fixture()
        try:
            ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
            aca_run = next(
                r for r in ledger["new_runs"] if r["model"] == "ACA_Author" and r["stride"] == 8
            )
            rdir = ws / "output/data" / aca_run["run_id"]
            rep = json.loads((rdir / "report.json").read_text(encoding="utf-8"))
            rep["metrics"]["mse_km2"] = float(rep["metrics"]["mse_km2"]) + 0.01
            _finalize_paper_study_delivery(rdir, rep)
            with self.assertRaisesRegex(ValueError, "sqrt\\(mse_km2\\)"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )
        finally:
            tmp.cleanup()

    def test_negative_duplicate_slot_duplicate_run_id_and_overlap(self) -> None:
        tmp, ws, ledger_p, id_p, out_dir = self._clone_fixture()
        try:
            base_ledger = json.loads(ledger_p.read_text(encoding="utf-8"))

            # Duplicate slot with distinct run_id
            dup_slot = copy.deepcopy(base_ledger)
            cloned = copy.deepcopy(dup_slot["new_runs"][0])
            cloned["run_id"] = cloned["run_id"] + "-dup"
            dup_slot["new_runs"].append(cloned)
            _write_json(ledger_p, dup_slot)
            with self.assertRaisesRegex(ValueError, "Duplicate \\(model, protocol, stride, seed\\)"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )

            # Duplicate run_id across slots
            dup_rid = copy.deepcopy(base_ledger)
            dup_rid["new_runs"][1]["run_id"] = dup_rid["new_runs"][0]["run_id"]
            _write_json(ledger_p, dup_rid)
            with self.assertRaisesRegex(ValueError, "Duplicate run_id"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )

            # Overlap between new_runs and reused_runs on run_id
            overlap = copy.deepcopy(base_ledger)
            overlap["reused_runs"][0]["run_id"] = overlap["new_runs"][0]["run_id"]
            _write_json(ledger_p, overlap)
            with self.assertRaisesRegex(ValueError, "both new_runs and reused_runs"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )
        finally:
            tmp.cleanup()

    def test_negative_gate_tamper_and_wave0_cache_drift(self) -> None:
        tmp, ws, ledger_p, id_p, out_dir = self._clone_fixture()
        try:
            ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
            gate_rid = ledger["frozen_anchors"]["gates"]["LD_Paper"]["run_id"]
            gdir = ws / "output/data" / gate_rid
            grep = json.loads((gdir / "report.json").read_text(encoding="utf-8"))
            grep["metrics"]["heldout_evaluated"] = True
            new_raw = _finalize_paper_study_delivery(gdir, grep)
            # First test gate SHA mismatch before updating anchor
            with self.assertRaisesRegex(ValueError, "report.json SHA256"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )
            # Even if anchor SHA is updated, heldout_evaluated=True MUST fail
            ledger["frozen_anchors"]["gates"]["LD_Paper"]["report_sha256"] = _sha256_bytes(new_raw)
            _write_json(ledger_p, ledger)
            with self.assertRaisesRegex(ValueError, "heldout_evaluated=False"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )
        finally:
            tmp.cleanup()

        # Wave 0 cache drift rejection
        tmp, ws, ledger_p, id_p, out_dir = self._clone_fixture()
        try:
            manifest = json.loads(id_p.read_text(encoding="utf-8"))
            manifest["cache_integrity"]["Q1_SCM"]["matches_wave0_baseline"] = False
            _write_json(id_p, manifest)
            with self.assertRaisesRegex(ValueError, "Wave 0 baseline"):
                summarize_topic10(
                    ledger_path=ledger_p,
                    sample_identity_path=id_p,
                    mode="endpoints",
                    output_dir=out_dir,
                    project_root=ws,
                )
        finally:
            tmp.cleanup()

    def test_method_step_budget_edge_cases(self) -> None:
        # Q4 @ 50% (241): 241 % 16 == 1 -> drop_last=True -> 15 steps/ep, tail=1
        b = compute_method_step_budget("CPK-Net", 241, 100)
        self.assertEqual((b["steps_per_epoch"], b["tail_batch_size"], b["total_updates"], b["drop_last_singleton_tail"]), (15, 1, 1500, True))
        # Q1 @ 12.5% (80): exact multiple of 16 -> 5 steps/ep, tail=0
        b2 = compute_method_step_budget("CPK-Net", 80, 100)
        self.assertEqual((b2["steps_per_epoch"], b2["tail_batch_size"], b2["total_updates"], b2["drop_last_singleton_tail"]), (5, 0, 500, False))
        # LD_Paper Q4 @ 12.5% (61): 1 step/ep -> full_batch_degenerated=True
        b3 = compute_method_step_budget("LD_Paper", 61, 100)
        self.assertEqual((b3["steps_per_epoch"], b3["tail_batch_size"], b3["total_updates"], b3["full_batch_degenerated"]), (1, 61, 100, True))


if __name__ == "__main__":
    unittest.main()
