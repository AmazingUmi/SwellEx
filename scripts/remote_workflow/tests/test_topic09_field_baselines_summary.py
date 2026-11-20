"""Pure-stdlib unit tests for Topic 09 field-baseline cross-density auditor and summarizer."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics
import tempfile
import unittest

import scripts.remote_workflow.topic07_full_matrix_summary as t07
import scripts.remote_workflow.topic09_field_baselines_summary as t09
from scripts.remote_workflow.topic09_field_baselines_summary import (
    CANONICAL_MODELS,
    EXPECTED_PARAMETER_COUNTS,
    EXPECTED_TEST_SAMPLES,
    EXPECTED_TRAIN_WINDOWS,
    EXPECTED_VAL_GAP_S,
    EXPECTED_VAL_WINDOWS,
    FORBIDDEN_SLOT_VARIANTS,
    FROZEN_TEST_INDICES_SHA256,
    FROZEN_TOPIC07_08_SCM_CACHE_KEYS,
    FROZEN_TOPIC09_CACHE_KEYS,
    MAIN_MATRIX_COLUMNS,
    OUTPUT_FILENAMES,
    PROJECT,
    QUADRANT_METHOD,
    SLOT_METRICS_COLUMNS,
    TOPIC09_RBD_NETWORKS,
    TOPIC09_SCM_NETWORKS,
    TOPIC09_SEEDS,
    VERIFIED_BARTLETT_RUNS,
    assert_safe_output_dir,
    build_ledger_from_dispatch_state,
    compute_test_indices_sha256,
    main as cli_main,
    summarize_topic09,
)

SHA_MAIN = "a" * 64
SHA_OTHER = "b" * 64
CFG_SHA = "c" * 64

# Exact real contiguous source_segment_idx starts verified against SwellEx Q1-Q5 test sets.
_QUAD_SEG_START: dict[str, int] = {
    "Q1": 3603,
    "Q2": 2726,
    "Q3": 3599,
    "Q4": 2722,
    "Q5": 3603,
}


def _build_quadrant_template(quadrant: str) -> tuple[list[int], list[float], list[float]]:
    n = EXPECTED_TEST_SAMPLES[quadrant]
    start = _QUAD_SEG_START[quadrant]
    seg_indices = list(range(start, start + n))
    times = [float(idx) - 0.5 for idx in seg_indices]
    n_near = n // 3
    n_mid = n // 3
    n_far = n - n_near - n_mid
    trues = [0.95] * n_near + [1.40] * n_mid + [1.85] * n_far
    return seg_indices, times, trues


_QUAD_TEMPLATES: dict[str, tuple[list[int], list[float], list[float]]] = {
    q: _build_quadrant_template(q) for q in ("Q1", "Q2", "Q3", "Q4", "Q5")
}


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _cell_scale_km(quadrant: str, network: str, batch_size: int, stride: int, seed: int) -> float:
    q_base = {"Q1": 0.130, "Q2": 0.150, "Q3": 0.090, "Q4": 0.085, "Q5": 0.120}[quadrant]
    n_off = {"NiuFNN": 0.010, "ACA_Paper": 0.035, "LD_Paper": 0.025, "MTCL_Paper": 0.000}[network]
    st_off = {1: 0.000, 2: 0.006, 4: 0.015, 8: 0.028}[stride]
    bs_off = 0.004 if batch_size == 64 else 0.000
    sd_off = (seed - 2026) * 0.002
    return round(q_base + n_off + st_off + bs_off + sd_off, 6)


def _generate_prediction_csv_and_metrics(
    quadrant: str,
    scale_km: float,
    *,
    corrupt_first_seg_idx: bool = False,
) -> tuple[str, dict[str, object], list[t07.PredictionRow]]:
    seg_indices, times, trues = _QUAD_TEMPLATES[quadrant]
    seg_list = list(seg_indices)
    if corrupt_first_seg_idx:
        seg_list[0] = seg_list[0] - 1

    # Non-symmetric residual pattern so bias != 0, debiased_rmse > 0, and Near/Mid/Far differ.
    n = len(seg_list)
    n_near = n // 3
    n_mid = n // 3
    lines = ["sample,source_segment_idx,window_center_s,pred_range_km,true_range_km,abs_error_km"]
    pred_rows: list[t07.PredictionRow] = []
    residuals: list[float] = []
    abs_errors: list[float] = []
    rel_errors: list[float] = []

    for i in range(n):
        t = trues[i]
        if i < n_near:
            res = scale_km * (0.40 if i % 2 == 0 else -0.10)
        elif i < n_near + n_mid:
            res = scale_km * (-0.80 if i % 2 == 0 else 0.20)
        else:
            res = scale_km * (-1.50 if i % 2 == 0 else -0.90)
        pred = round(t + res, 6)
        actual_res = pred - t
        abs_err = abs(actual_res)
        residuals.append(actual_res)
        abs_errors.append(abs_err)
        rel_errors.append(abs_err / t)
        pred_rows.append(
            t07.PredictionRow(
                sample=i,
                source_index=seg_list[i],
                time_s=times[i],
                predicted_km=pred,
                true_km=t,
            )
        )
        lines.append(f"{i},{seg_list[i]},{times[i]:.6f},{pred:.6f},{t:.6f},{abs_err:.6f}")

    overall = t07._zone_decomposition(residuals, "overall")
    sorted_abs = sorted(abs_errors)
    pos = (n - 1) * 0.95
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    p95_km = sorted_abs[lo] + (sorted_abs[hi] - sorted_abs[lo]) * (pos - lo)

    metric = {
        "samples": n,
        "mae_km": overall["overall_mae_km"],
        "rmse_km": overall["overall_rmse_km"],
        "bias_km": overall["overall_bias_km"],
        "debiased_rmse_km": overall["overall_debiased_rmse_km"],
        "p95_abs_km": p95_km,
        "max_error_km": max(abs_errors),
        "mape_pct": (math.fsum(rel_errors) / n) * 100.0,
        "source_segment_indices": seg_list,
    }
    return "\n".join(lines) + "\n", metric, pred_rows


def _create_synthetic_topic09_run(
    runs_root: Path,
    *,
    run_id: str,
    quadrant: str,
    method: str,
    networks: list[str],
    batch_size: int,
    stride: int,
    seed: int,
    data_generation: str = "SKIP",
    reused: bool = True,
    method_cache_key: str | None = None,
    source_sha256: str = SHA_MAIN,
    param_override: dict[str, int] | None = None,
    extra_pred_csv_for: str | None = None,
    omit_pred_csv_for: str | None = None,
    corrupt_seg_idx_for: str | None = None,
    report_mae_bump_for: dict[str, float] | None = None,
) -> dict[str, list[t07.PredictionRow]]:
    run_dir = runs_root / run_id
    cache_key = method_cache_key if method_cache_key is not None else FROZEN_TOPIC09_CACHE_KEYS[quadrant][1]
    train_n = EXPECTED_TRAIN_WINDOWS[quadrant][stride]
    val_n = EXPECTED_VAL_WINDOWS[quadrant]
    val_gap_s = EXPECTED_VAL_GAP_S[quadrant]

    metrics_list: list[dict[str, object]] = []
    pred_rows_by_net: dict[str, list[t07.PredictionRow]] = {}

    for net in networks:
        model = CANONICAL_MODELS[(method, net)]
        model_dir = run_dir / f"project/outputs/networks_results/{method}/{model}"
        scale_km = _cell_scale_km(quadrant, net, batch_size, stride, seed)
        csv_text, metric, pred_rows = _generate_prediction_csv_and_metrics(
            quadrant,
            scale_km,
            corrupt_first_seg_idx=(corrupt_seg_idx_for == net),
        )
        pred_rows_by_net[net] = pred_rows

        test_out = model_dir / "test_outputs"
        test_out.mkdir(parents=True, exist_ok=True)
        if omit_pred_csv_for != net:
            (test_out / "ds_predictions_1120_000001.csv").write_text(csv_text, encoding="utf-8")
        if extra_pred_csv_for == net:
            (test_out / "ds_predictions_1120_000002.csv").write_text(csv_text, encoding="utf-8")

        params = (
            param_override[net]
            if param_override and net in param_override
            else EXPECTED_PARAMETER_COUNTS[(quadrant, net)]
        )
        _write_json(
            model_dir / "train_outputs/ds_summary_1120_000001.json",
            {
                "method": method,
                "model_name": model,
                "parameter_count": params,
                "train_sample_count": train_n,
                "val_sample_count": val_n,
                "train_subsample_stride": stride,
                "seed": seed,
                "val_split_mode": "periodic_blocked",
                "val_gap_s": val_gap_s,
                "start_epoch": 1,
                "end_epoch": 100,
            },
        )

        entry = dict(metric)
        entry.update({"method": method, "model": model, "epochs": 100})
        if report_mae_bump_for and net in report_mae_bump_for:
            entry["mae_km"] = float(entry["mae_km"]) + report_mae_bump_for[net]
        metrics_list.append(entry)

    _write_json(
        run_dir / "delivery-verification.json",
        {"schema_version": 1, "status": "PASS", "run_id": run_id, "files_verified": 4},
    )
    _write_json(
        run_dir / "data_identity.json",
        {
            "schema_version": 1,
            "pack": "base_pack",
            "methods": [method],
            "method_cache_keys": {method: cache_key},
        },
    )
    _write_json(
        run_dir / "request.json",
        {
            "schema_version": 1,
            "pack": "base_pack",
            "run_id": run_id,
            "config": {
                "validation": {"seed": seed, "device": "cuda"},
                "training": {
                    "epochs": 100,
                    "batch_size": batch_size,
                    "predict_batch_size": 64,
                    "dropout": 0.5,
                    "val_split_mode": "periodic_blocked",
                    "val_gap_s": val_gap_s,
                    **({"train_subsample_stride": stride} if stride != 1 else {}),
                },
            },
        },
    )
    _write_json(
        run_dir / "report.json",
        {
            "schema_version": 1,
            "pack": "base_pack",
            "run_id": run_id,
            "status": "PASS",
            "exit_code": 0,
            "not_run": [],
            "source_sha256": source_sha256,
            "config_sha256": CFG_SHA,
            "checks": [
                {"name": "snapshot_integrity", "status": "PASS"},
                {"name": "data_generation", "status": data_generation},
            ],
            "dataset_cache": {
                "reused": reused,
                "reused_methods": {method: f"producer-{quadrant}"} if reused else {},
                "generated_methods": [] if reused else [method],
                "producer_run_id": f"producer-{quadrant}" if reused else run_id,
                "method_cache_keys": {method: cache_key},
            },
            "metrics": metrics_list,
        },
    )
    return pred_rows_by_net


def _create_synthetic_reference_sources(
    tmp_root: Path,
    runs_root: Path,
) -> tuple[Path, Path]:
    """Create synthetic Topic 02 `slots.csv`, Topic 08 `ledger.json` + `slot_metrics.csv`, and 5 Bartlett runs."""
    # 1. Synthetic Topic 02 final-59 slots.csv
    t02_csv = tmp_root / "topic02_slots.csv"
    t02_cols = [
        "protocol", "method", "network", "model", "seed", "run_id", "status",
        "samples", "mae_m", "rmse_m", "epochs", "source_sha256",
    ]
    t02_rows: list[dict[str, object]] = []
    for q in ("Q1", "Q2", "Q3", "Q4"):
        for net in TOPIC09_SCM_NETWORKS:
            for sd in TOPIC09_SEEDS:
                mae_m = _cell_scale_km(q, net, 64, 1, sd) * 1000.0
                t02_rows.append(
                    {
                        "protocol": q,
                        "method": "SCM",
                        "network": net,
                        "model": CANONICAL_MODELS[("SCM", net)],
                        "seed": sd,
                        "run_id": f"t02-{q}-{net}-s{sd}",
                        "status": "PASS",
                        "samples": EXPECTED_TEST_SAMPLES[q],
                        "mae_m": mae_m,
                        "rmse_m": mae_m * 1.15,
                        "epochs": 100,
                        "source_sha256": "d" * 64,
                    }
                )
        t02_rows.append(
            {
                "protocol": q,
                "method": "SCM",
                "network": "LFDMFP",
                "model": "scm_lfdmfp_range",
                "seed": 2026,
                "run_id": f"t02-{q}-LFDMFP",
                "status": "PASS",
                "samples": EXPECTED_TEST_SAMPLES[q],
                "mae_m": 250.0,
                "rmse_m": 310.0,
                "epochs": "",
                "source_sha256": "d" * 64,
            }
        )
    # Q5 single-seed NiuFNN @ bs=64
    t02_rows.append(
        {
            "protocol": "Q5",
            "method": "RBD",
            "network": "NiuFNN",
            "model": "niu_fnn_range",
            "seed": 2026,
            "run_id": "t02-Q5-NiuFNN-s2026",
            "status": "PASS",
            "samples": 700,
            "mae_m": 123.39,
            "rmse_m": 154.05,
            "epochs": 100,
            "source_sha256": "d" * 64,
        }
    )
    with t02_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=t02_cols)
        w.writeheader()
        w.writerows(t02_rows)

    # 2. Synthetic Topic 08 ledger + sibling slot_metrics.csv
    t08_dir = tmp_root / "topic08_ref"
    t08_dir.mkdir(parents=True, exist_ok=True)
    t08_ledger = t08_dir / "ledger.json"
    _write_json(t08_ledger, {"schema_version": 1, "slots": []})
    t08_cols = [
        "run_id", "quadrant", "method", "network", "model", "variant", "batch_size",
        "stride", "seed", "epochs", "test_samples", "mae_m", "rmse_m", "debiased_rmse_m",
        "bias_m", "abs_bias_m", "bias_energy_share", "near_mae_m", "mid_mae_m", "far_mae_m",
        "near_bias_m", "mid_bias_m", "far_bias_m", "test_indices_sha256", "source_sha256",
    ]
    t08_rows: list[dict[str, object]] = []
    for q in ("Q1", "Q2", "Q3", "Q4", "Q5"):
        m = QUADRANT_METHOD[q]
        for st in (1, 2, 4, 8):
            for sd in TOPIC09_SEEDS:
                mae_m = 72.0 + st * 1.5 + (sd - 2026) * 0.8
                t08_rows.append(
                    {
                        "run_id": f"t08-bproto-{q}-st{st}-s{sd}",
                        "quadrant": q,
                        "method": m,
                        "network": "complex_BridgeProtoNet",
                        "model": "scm_complex_bridge_proto_net_range" if m == "SCM" else "complex_bridge_proto_net_range",
                        "variant": "complex_BridgeProtoNet",
                        "batch_size": 16,
                        "stride": st,
                        "seed": sd,
                        "epochs": 100,
                        "test_samples": EXPECTED_TEST_SAMPLES[q],
                        "mae_m": mae_m,
                        "rmse_m": mae_m * 1.2,
                        "debiased_rmse_m": mae_m * 1.1,
                        "bias_m": -15.0,
                        "abs_bias_m": 15.0,
                        "bias_energy_share": 0.10,
                        "near_mae_m": 40.0,
                        "mid_mae_m": 70.0,
                        "far_mae_m": 105.0,
                        "near_bias_m": -5.0,
                        "mid_bias_m": -15.0,
                        "far_bias_m": -25.0,
                        "test_indices_sha256": FROZEN_TEST_INDICES_SHA256[q],
                        "source_sha256": "e" * 64,
                    }
                )
            # Deterministic GRNN_periodic_blocked
            t08_rows.append(
                {
                    "run_id": f"t08-grnn-{q}-st{st}",
                    "quadrant": q,
                    "method": m,
                    "network": "GRNN",
                    "model": "scm_grnn_range" if m == "SCM" else "rbd_grnn_range",
                    "variant": "GRNN_periodic_blocked",
                    "batch_size": "",
                    "stride": st,
                    "seed": 2026,
                    "epochs": "",
                    "test_samples": EXPECTED_TEST_SAMPLES[q],
                    "mae_m": 118.0,
                    "rmse_m": 135.0,
                    "debiased_rmse_m": 80.0,
                    "bias_m": -108.0,
                    "abs_bias_m": 108.0,
                    "bias_energy_share": 0.64,
                    "near_mae_m": 60.0,
                    "mid_mae_m": 115.0,
                    "far_mae_m": 180.0,
                    "near_bias_m": -50.0,
                    "mid_bias_m": -105.0,
                    "far_bias_m": -170.0,
                    "test_indices_sha256": FROZEN_TEST_INDICES_SHA256[q],
                    "source_sha256": "e" * 64,
                }
            )
    with (t08_dir / "slot_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=t08_cols)
        w.writeheader()
        w.writerows(t08_rows)

    # 3. Synthetic 5 Bartlett_MFP runs under runs_root
    for q, m, rid in VERIFIED_BARTLETT_RUNS:
        run_dir = runs_root / rid
        model = "scm_bartlett_mfp_range" if m == "SCM" else "rbd_bartlett_mfp_range"
        csv_text, _, _ = _generate_prediction_csv_and_metrics(q, 0.220)
        out_csv = run_dir / f"project/outputs/networks_results/{m}/{model}/test_outputs/ds_predictions_1107_100000.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out_csv.write_text(csv_text, encoding="utf-8")
        _write_json(run_dir / "report.json", {"status": "PASS", "source_sha256": "f" * 64})

    return t02_csv, t08_ledger


def _build_full_synthetic_matrix(
    runs_root: Path,
    ledger_path: Path,
    *,
    include_task93: bool = False,
    task91_gen_strides: dict[str, tuple[int, int]] | None = None,
    task92_force_pass_first: bool = False,
    task93_force_pass_first: bool = False,
) -> list[dict[str, object]]:
    """Populate a complete 60-run (or 96-run with Task 9.3) synthetic Topic 09 workspace & ledger."""
    # By default, Q1-Q4 each generate once on (stride=8, seed=2026) and SKIP on the other 11 runs.
    gen_map = task91_gen_strides or {q: (8, 2026) for q in ("Q1", "Q2", "Q3", "Q4")}
    runs_entries: list[dict[str, object]] = []

    # Task 9.1: 48 runs / 192 slots
    for q in ("Q1", "Q2", "Q3", "Q4"):
        for st in (1, 2, 4, 8):
            for sd in TOPIC09_SEEDS:
                is_gen = gen_map.get(q) == (st, sd)
                rid = f"20261120T000000Z-base-t91-{q}-st{st}-s{sd}"
                _create_synthetic_topic09_run(
                    runs_root,
                    run_id=rid,
                    quadrant=q,
                    method="SCM",
                    networks=list(TOPIC09_SCM_NETWORKS),
                    batch_size=16,
                    stride=st,
                    seed=sd,
                    data_generation="PASS" if is_gen else "SKIP",
                    reused=not is_gen,
                )
                runs_entries.append(
                    {
                        "task": "task91",
                        "quadrant": q,
                        "method": "SCM",
                        "networks": list(TOPIC09_SCM_NETWORKS),
                        "batch_size": 16,
                        "stride": st,
                        "seed": sd,
                        "run_id": rid,
                        "preset": f"task91_scm_bs16/{q.lower()}/{q.lower()}_f{st}_s{sd}.toml",
                    }
                )

    # Task 9.2: 12 runs / 12 slots (12/12 SKIP)
    first_t92 = True
    for st in (1, 2, 4, 8):
        for sd in TOPIC09_SEEDS:
            is_gen = task92_force_pass_first and first_t92
            first_t92 = False
            rid = f"20261120T010000Z-base-t92-Q5-st{st}-s{sd}"
            _create_synthetic_topic09_run(
                runs_root,
                run_id=rid,
                quadrant="Q5",
                method="RBD",
                networks=list(TOPIC09_RBD_NETWORKS),
                batch_size=16,
                stride=st,
                seed=sd,
                data_generation="PASS" if is_gen else "SKIP",
                reused=not is_gen,
            )
            runs_entries.append(
                {
                    "task": "task92",
                    "quadrant": "Q5",
                    "method": "RBD",
                    "networks": list(TOPIC09_RBD_NETWORKS),
                    "batch_size": 16,
                    "stride": st,
                    "seed": sd,
                    "run_id": rid,
                    "preset": f"task92_rbd_q5_bs16/q5_f{st}_s{sd}.toml",
                }
            )

    # Optional Task 9.3: 36 runs / 144 slots (36/36 SKIP)
    if include_task93:
        first_t93 = True
        for q in ("Q1", "Q2", "Q3", "Q4"):
            for st in (2, 4, 8):
                for sd in TOPIC09_SEEDS:
                    is_gen = task93_force_pass_first and first_t93
                    first_t93 = False
                    rid = f"20261120T020000Z-base-t93-{q}-st{st}-s{sd}"
                    _create_synthetic_topic09_run(
                        runs_root,
                        run_id=rid,
                        quadrant=q,
                        method="SCM",
                        networks=list(TOPIC09_SCM_NETWORKS),
                        batch_size=64,
                        stride=st,
                        seed=sd,
                        data_generation="PASS" if is_gen else "SKIP",
                        reused=not is_gen,
                    )
                    runs_entries.append(
                        {
                            "task": "task93",
                            "quadrant": q,
                            "method": "SCM",
                            "networks": list(TOPIC09_SCM_NETWORKS),
                            "batch_size": 64,
                            "stride": st,
                            "seed": sd,
                            "run_id": rid,
                            "preset": f"task93_scm_bs64_sparse/{q.lower()}/{q.lower()}_f{st}_s{sd}.toml",
                        }
                    )

    _write_json(
        ledger_path,
        {
            "schema_version": 1,
            "pack": "base_pack",
            "topic09_source_sha256": SHA_MAIN,
            "runs": runs_entries,
        },
    )
    return runs_entries


class Topic09FieldBaselinesSummaryTests(unittest.TestCase):
    def test_protected_output_directories_refused(self):
        protected = [
            PROJECT / "output/data/topic02-review-20261109",
            PROJECT / "output/data/topic02-review-20261109/final-59",
            PROJECT / "output/data/topic06-bridge-sota-summary",
            PROJECT / "output/data/topic06-bridge-sota-summary/nested",
            PROJECT / "output/data/topic07-full-matrix-summary",
            PROJECT / "output/data/topic08-supplemental-summary",
            PROJECT / "output/data/topic08-supplemental-summary/sub",
        ]
        for path in protected:
            with self.subTest(path=str(path)):
                with self.assertRaises(ValueError):
                    assert_safe_output_dir(path)

    def test_direct_reuse_of_topic07_zone_decomposition_and_exact_numerical_match(self):
        # Verify direct function identity (never re-implemented).
        self.assertIs(t09._zone_decomposition, t07._zone_decomposition)
        self.assertIs(t09.compute_zone_metrics, t07.compute_zone_metrics)
        self.assertIs(t09.PredictionRow, t07.PredictionRow)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runs_root = tmp / "runs"
            out_dir = tmp / "out"
            ledger = tmp / "ledger.json"

            pred_map = _create_synthetic_topic09_run(
                runs_root,
                run_id="run-q1-zone-check",
                quadrant="Q1",
                method="SCM",
                networks=["NiuFNN"],
                batch_size=16,
                stride=1,
                seed=2026,
                data_generation="PASS",
                reused=False,
            )
            _write_json(
                ledger,
                {
                    "schema_version": 1,
                    "pack": "base_pack",
                    "topic09_source_sha256": SHA_MAIN,
                    "runs": [
                        {
                            "task": "task91",
                            "quadrant": "Q1",
                            "method": "SCM",
                            "networks": ["NiuFNN"],
                            "batch_size": 16,
                            "stride": 1,
                            "seed": 2026,
                            "run_id": "run-q1-zone-check",
                        }
                    ],
                },
            )
            summarize_topic09(
                ledger,
                topic02_slots_path=None,
                topic08_ledger_path=None,
                output_dir=out_dir,
                runs_root=runs_root,
                allow_partial=True,
            )

            with (out_dir / "slot_metrics.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            row = rows[0]

            pred_rows = pred_map["NiuFNN"]
            expected_overall = t07._zone_decomposition([r.residual_km for r in pred_rows], "overall")
            expected_zones = t07.compute_zone_metrics(pred_rows)

            self.assertAlmostEqual(float(row["mae_m"]), expected_overall["overall_mae_km"] * 1000.0, places=9)
            self.assertAlmostEqual(float(row["rmse_m"]), expected_overall["overall_rmse_km"] * 1000.0, places=9)
            self.assertAlmostEqual(
                float(row["debiased_rmse_m"]), expected_overall["overall_debiased_rmse_km"] * 1000.0, places=9
            )
            self.assertAlmostEqual(float(row["bias_m"]), expected_overall["overall_bias_km"] * 1000.0, places=9)
            self.assertAlmostEqual(
                float(row["bias_energy_share"]), expected_overall["overall_bias_energy_share"], places=12
            )
            # Verify orthogonal identity RMSE^2 == Debiased_RMSE^2 + Bias^2
            self.assertAlmostEqual(
                float(row["rmse_m"]) ** 2,
                float(row["debiased_rmse_m"]) ** 2 + float(row["bias_m"]) ** 2,
                places=6,
            )
            for zone in ("near", "mid", "far"):
                self.assertEqual(int(row[f"{zone}_samples"]), expected_zones[f"{zone}_samples"])
                self.assertAlmostEqual(float(row[f"{zone}_mae_m"]), expected_zones[f"{zone}_mae_km"] * 1000.0, places=9)
                self.assertAlmostEqual(float(row[f"{zone}_bias_m"]), expected_zones[f"{zone}_bias_km"] * 1000.0, places=9)
                self.assertAlmostEqual(float(row[f"{zone}_rmse_m"]), expected_zones[f"{zone}_rmse_km"] * 1000.0, places=9)
                self.assertAlmostEqual(
                    float(row[f"{zone}_debiased_rmse_m"]),
                    expected_zones[f"{zone}_debiased_rmse_km"] * 1000.0,
                    places=9,
                )

    def test_duplicate_slot_5tuple_and_scm_only_on_rbd_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runs_root = tmp / "runs"

            # Duplicate (quadrant, variant, batch_size, stride, seed) across two run_ids
            dup_ledger = tmp / "dup_ledger.json"
            _write_json(
                dup_ledger,
                {
                    "schema_version": 1,
                    "pack": "base_pack",
                    "runs": [
                        {
                            "task": "task91",
                            "quadrant": "Q1",
                            "method": "SCM",
                            "networks": ["NiuFNN"],
                            "batch_size": 16,
                            "stride": 1,
                            "seed": 2026,
                            "run_id": "run-a",
                        },
                        {
                            "task": "task91",
                            "quadrant": "Q1",
                            "method": "SCM",
                            "networks": ["NiuFNN"],
                            "batch_size": 16,
                            "stride": 1,
                            "seed": 2026,
                            "run_id": "run-b",
                        },
                    ],
                },
            )
            with self.assertRaisesRegex(ValueError, "Duplicate Topic 09 slot 5-tuple"):
                summarize_topic09(
                    dup_ledger,
                    topic02_slots_path=None,
                    topic08_ledger_path=None,
                    output_dir=tmp / "out_dup",
                    runs_root=runs_root,
                    allow_partial=True,
                )

            # Reject SCM-only models on Q5 RBD
            for bad_net in ("ACA_Paper", "LD_Paper", "MTCL_Paper"):
                bad_ledger = tmp / f"bad_q5_{bad_net}.json"
                _write_json(
                    bad_ledger,
                    {
                        "schema_version": 1,
                        "pack": "base_pack",
                        "runs": [
                            {
                                "task": "task92",
                                "quadrant": "Q5",
                                "method": "RBD",
                                "networks": [bad_net],
                                "batch_size": 16,
                                "stride": 1,
                                "seed": 2026,
                                "run_id": f"run-q5-{bad_net}",
                            }
                        ],
                    },
                )
                with self.assertRaisesRegex(ValueError, "rejects SCM-only model"):
                    summarize_topic09(
                        bad_ledger,
                        topic02_slots_path=None,
                        topic08_ledger_path=None,
                        output_dir=tmp / f"out_q5_{bad_net}",
                        runs_root=runs_root,
                        allow_partial=True,
                    )

            # Reject sneaking reference variant into Topic 09 ledger
            for ref_var in ("GRNN_periodic_blocked", "Bartlett_MFP", "LFDMFP", "complex_BridgeProtoNet"):
                ref_ledger = tmp / f"bad_ref_{ref_var}.json"
                _write_json(
                    ref_ledger,
                    {
                        "schema_version": 1,
                        "pack": "base_pack",
                        "runs": [
                            {
                                "task": "task91",
                                "quadrant": "Q1",
                                "method": "SCM",
                                "networks": [ref_var],
                                "batch_size": 16,
                                "stride": 1,
                                "seed": 2026,
                                "run_id": f"run-ref-{ref_var}",
                            }
                        ],
                    },
                )
                with self.assertRaisesRegex(ValueError, "forbids reference"):
                    summarize_topic09(
                        ref_ledger,
                        topic02_slots_path=None,
                        topic08_ledger_path=None,
                        output_dir=tmp / f"out_ref_{ref_var}",
                        runs_root=runs_root,
                        allow_partial=True,
                    )

    def test_parameter_count_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runs_root = tmp / "runs"
            ledger = tmp / "ledger.json"
            _create_synthetic_topic09_run(
                runs_root,
                run_id="run-bad-params",
                quadrant="Q1",
                method="SCM",
                networks=["NiuFNN"],
                batch_size=16,
                stride=1,
                seed=2026,
                param_override={"NiuFNN": 9999999},
            )
            _write_json(
                ledger,
                {
                    "schema_version": 1,
                    "pack": "base_pack",
                    "runs": [
                        {
                            "task": "task91",
                            "quadrant": "Q1",
                            "method": "SCM",
                            "networks": ["NiuFNN"],
                            "batch_size": 16,
                            "stride": 1,
                            "seed": 2026,
                            "run_id": "run-bad-params",
                        }
                    ],
                },
            )
            with self.assertRaisesRegex(ValueError, "parameter_count"):
                summarize_topic09(
                    ledger,
                    topic02_slots_path=None,
                    topic08_ledger_path=None,
                    output_dir=tmp / "out",
                    runs_root=runs_root,
                    allow_partial=True,
                )

    def test_single_prediction_csv_guard_zero_and_two_files_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runs_root = tmp / "runs"

            # 0 prediction CSVs
            _create_synthetic_topic09_run(
                runs_root,
                run_id="run-zero-csv",
                quadrant="Q1",
                method="SCM",
                networks=["NiuFNN"],
                batch_size=16,
                stride=1,
                seed=2026,
                omit_pred_csv_for="NiuFNN",
            )
            l0 = tmp / "l0.json"
            _write_json(
                l0,
                {
                    "schema_version": 1,
                    "pack": "base_pack",
                    "runs": [
                        {
                            "task": "task91",
                            "quadrant": "Q1",
                            "method": "SCM",
                            "networks": ["NiuFNN"],
                            "batch_size": 16,
                            "stride": 1,
                            "seed": 2026,
                            "run_id": "run-zero-csv",
                        }
                    ],
                },
            )
            with self.assertRaisesRegex(ValueError, "strictly 1 prediction CSV.*found 0"):
                summarize_topic09(
                    l0,
                    topic02_slots_path=None,
                    topic08_ledger_path=None,
                    output_dir=tmp / "out0",
                    runs_root=runs_root,
                    allow_partial=True,
                )

            # 2 prediction CSVs
            _create_synthetic_topic09_run(
                runs_root,
                run_id="run-two-csv",
                quadrant="Q1",
                method="SCM",
                networks=["NiuFNN"],
                batch_size=16,
                stride=1,
                seed=2026,
                extra_pred_csv_for="NiuFNN",
            )
            l2 = tmp / "l2.json"
            _write_json(
                l2,
                {
                    "schema_version": 1,
                    "pack": "base_pack",
                    "runs": [
                        {
                            "task": "task91",
                            "quadrant": "Q1",
                            "method": "SCM",
                            "networks": ["NiuFNN"],
                            "batch_size": 16,
                            "stride": 1,
                            "seed": 2026,
                            "run_id": "run-two-csv",
                        }
                    ],
                },
            )
            with self.assertRaisesRegex(ValueError, "strictly 1 prediction CSV.*found 2"):
                summarize_topic09(
                    l2,
                    topic02_slots_path=None,
                    topic08_ledger_path=None,
                    output_dir=tmp / "out2",
                    runs_root=runs_root,
                    allow_partial=True,
                )

    def test_test_indices_sha256_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runs_root = tmp / "runs"
            ledger = tmp / "ledger.json"
            _create_synthetic_topic09_run(
                runs_root,
                run_id="run-bad-idx-sha",
                quadrant="Q2",
                method="SCM",
                networks=["ACA_Paper"],
                batch_size=16,
                stride=1,
                seed=2026,
                corrupt_seg_idx_for="ACA_Paper",
            )
            _write_json(
                ledger,
                {
                    "schema_version": 1,
                    "pack": "base_pack",
                    "runs": [
                        {
                            "task": "task91",
                            "quadrant": "Q2",
                            "method": "SCM",
                            "networks": ["ACA_Paper"],
                            "batch_size": 16,
                            "stride": 1,
                            "seed": 2026,
                            "run_id": "run-bad-idx-sha",
                        }
                    ],
                },
            )
            with self.assertRaisesRegex(ValueError, "test_indices_sha256"):
                summarize_topic09(
                    ledger,
                    topic02_slots_path=None,
                    topic08_ledger_path=None,
                    output_dir=tmp / "out",
                    runs_root=runs_root,
                    allow_partial=True,
                )

    def test_prediction_csv_vs_report_metric_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runs_root = tmp / "runs"
            ledger = tmp / "ledger.json"
            _create_synthetic_topic09_run(
                runs_root,
                run_id="run-metric-drift",
                quadrant="Q3",
                method="SCM",
                networks=["LD_Paper"],
                batch_size=16,
                stride=2,
                seed=2027,
                report_mae_bump_for={"LD_Paper": 5e-6},  # > 1e-6 km tolerance
            )
            _write_json(
                ledger,
                {
                    "schema_version": 1,
                    "pack": "base_pack",
                    "runs": [
                        {
                            "task": "task91",
                            "quadrant": "Q3",
                            "method": "SCM",
                            "networks": ["LD_Paper"],
                            "batch_size": 16,
                            "stride": 2,
                            "seed": 2027,
                            "run_id": "run-metric-drift",
                        }
                    ],
                },
            )
            with self.assertRaisesRegex(ValueError, "CSV vs report.json mismatch on mae_km"):
                summarize_topic09(
                    ledger,
                    topic02_slots_path=None,
                    topic08_ledger_path=None,
                    output_dir=tmp / "out",
                    runs_root=runs_root,
                    allow_partial=True,
                )

    def test_scm_cache_key_collision_with_topic07_08_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runs_root = tmp / "runs"
            ledger = tmp / "ledger.json"
            _create_synthetic_topic09_run(
                runs_root,
                run_id="run-t07-collision",
                quadrant="Q1",
                method="SCM",
                networks=["NiuFNN"],
                batch_size=16,
                stride=1,
                seed=2026,
                method_cache_key=FROZEN_TOPIC07_08_SCM_CACHE_KEYS["Q1"],
            )
            _write_json(
                ledger,
                {
                    "schema_version": 1,
                    "pack": "base_pack",
                    "runs": [
                        {
                            "task": "task91",
                            "quadrant": "Q1",
                            "method": "SCM",
                            "networks": ["NiuFNN"],
                            "batch_size": 16,
                            "stride": 1,
                            "seed": 2026,
                            "run_id": "run-t07-collision",
                        }
                    ],
                },
            )
            with self.assertRaisesRegex(ValueError, "collides with frozen Topic 07/08 non-aca SCM"):
                summarize_topic09(
                    ledger,
                    topic02_slots_path=None,
                    topic08_ledger_path=None,
                    output_dir=tmp / "out",
                    runs_root=runs_root,
                    allow_partial=True,
                )

    def test_strict_cache_audit_rejects_bad_gen_counts_on_full_matrix(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runs_root = tmp / "runs"
            ledger = tmp / "ledger.json"
            # Force Task 9.2 first run to be PASS instead of SKIP -> must fail strict cache audit!
            _build_full_synthetic_matrix(runs_root, ledger, task92_force_pass_first=True)
            with self.assertRaisesRegex(ValueError, "Task 9.2 requires 12/12 SKIP"):
                summarize_topic09(
                    ledger,
                    topic02_slots_path=None,
                    topic08_ledger_path=None,
                    output_dir=tmp / "out_bad_t92",
                    runs_root=runs_root,
                    strict_cache_audit=True,
                    allow_partial=False,
                )

            # Force Q1 to have 0 generated (all 12 SKIP) -> must fail strict cache audit!
            runs_root_2 = tmp / "runs2"
            ledger_2 = tmp / "ledger2.json"
            _build_full_synthetic_matrix(
                runs_root_2,
                ledger_2,
                task91_gen_strides={"Q2": (8, 2026), "Q3": (8, 2026), "Q4": (8, 2026)},
            )
            with self.assertRaisesRegex(ValueError, "Task 9.1 Q1 requires exactly 1 generated"):
                summarize_topic09(
                    ledger_2,
                    topic02_slots_path=None,
                    topic08_ledger_path=None,
                    output_dir=tmp / "out_bad_q1",
                    runs_root=runs_root_2,
                    strict_cache_audit=True,
                    allow_partial=False,
                )

    def test_end_to_end_full_60_runs_204_slots_and_readonly_ledger_and_schema(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runs_root = tmp / "runs"
            out_dir = tmp / "topic09_out"
            out_dir.mkdir(parents=True, exist_ok=True)
            # Place ledger.json directly inside --output-dir (exact spec layout!)
            ledger_path = out_dir / "ledger.json"

            _build_full_synthetic_matrix(runs_root, ledger_path, include_task93=False)
            t02_csv, t08_ledger = _create_synthetic_reference_sources(tmp, runs_root)

            # Snapshot ledger bytes and mtime BEFORE summarizing
            before_bytes = ledger_path.read_bytes()
            before_mtime_ns = ledger_path.stat().st_mtime_ns

            result = summarize_topic09(
                ledger_path,
                topic02_slots_path=t02_csv,
                topic08_ledger_path=t08_ledger,
                output_dir=out_dir,
                runs_root=runs_root,
                require_single_source_sha256=True,
                strict_cache_audit=True,
                allow_partial=False,
                overwrite=False,  # Must succeed even though ledger.json already exists in out_dir!
            )

            # 1. Upstream ledger.json strictly untouched
            self.assertEqual(ledger_path.read_bytes(), before_bytes)
            self.assertEqual(ledger_path.stat().st_mtime_ns, before_mtime_ns)

            # 2. All 9 expected deliverables created
            for fname in OUTPUT_FILENAMES:
                self.assertTrue((out_dir / fname).is_file(), f"Missing deliverable {fname}")

            # 3. Summary counts and cache audit
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["run_count"], 60)
            self.assertEqual(result["slot_count"], 204)
            self.assertEqual(result["task_run_counts"], {"task91": 48, "task92": 12})
            self.assertEqual(result["task_slot_counts"], {"task91": 192, "task92": 12})
            self.assertEqual(result["topic09_source_sha256"], SHA_MAIN)
            ca = result["cache_audit_summary"]
            self.assertEqual(ca["by_task"]["task91"], {"runs": 48, "generated_pass": 4, "reused_skip": 44})
            self.assertEqual(ca["by_task"]["task92"], {"runs": 12, "generated_pass": 0, "reused_skip": 12})
            self.assertTrue(ca["all_scm_keys_disjoint_from_topic07_08"])
            self.assertTrue(ca["q5_all_skip_frozen_key"])

            # 4. slot_metrics.csv exact 46 columns, 204 rows, ZERO reference variants
            with (out_dir / "slot_metrics.csv").open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(list(reader.fieldnames or []), SLOT_METRICS_COLUMNS)
                slot_rows = list(reader)
            self.assertEqual(len(slot_rows), 204)
            slot_variants = {r["variant"] for r in slot_rows}
            self.assertEqual(slot_variants, set(TOPIC09_SCM_NETWORKS))
            self.assertTrue(slot_variants.isdisjoint(FORBIDDEN_SLOT_VARIANTS))

            # 5. reference_rows.csv holds all reference rows (80 topic08 + 53 topic02 + 5 Bartlett = 138)
            with (out_dir / "reference_rows.csv").open(encoding="utf-8", newline="") as f:
                ref_rows = list(csv.DictReader(f))
            self.assertEqual(len(ref_rows), 138)
            ref_variants = {r["variant"] for r in ref_rows}
            self.assertIn("complex_BridgeProtoNet", ref_variants)
            self.assertIn("GRNN_periodic_blocked", ref_variants)
            self.assertIn("Bartlett_MFP", ref_variants)
            self.assertIn("LFDMFP", ref_variants)

            # 6. main_matrix_completed.csv STRICT 10-column schema + exact macro-average & OLS slope check
            with (out_dir / "main_matrix_completed.csv").open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(list(reader.fieldnames or []), MAIN_MATRIX_COLUMNS)
                mm_rows = list(reader)
            self.assertEqual(len(MAIN_MATRIX_COLUMNS), 10)

            # Recompute SCM_Q1_Q4 NiuFNN bs=16 macro-average directly from slot_metrics.csv
            niufnn_scm = [
                r for r in slot_rows
                if r["variant"] == "NiuFNN" and r["quadrant"] in {"Q1", "Q2", "Q3", "Q4"} and int(r["batch_size"]) == 16
            ]
            by_stride_seed: dict[tuple[int, int], list[float]] = {}
            for r in niufnn_scm:
                by_stride_seed.setdefault((int(r["stride"]), int(r["seed"])), []).append(float(r["mae_m"]))
            per_seed_macro_by_stride: dict[int, list[float]] = {}
            for st in (1, 2, 4, 8):
                per_seed_macro_by_stride[st] = [
                    sum(by_stride_seed[(st, sd)]) / 4.0 for sd in TOPIC09_SEEDS
                ]
            # Per-seed OLS slope on x = [0, 1, 2, 3]
            xs = [0.0, 1.0, 2.0, 3.0]
            x_bar = 1.5
            denom = sum((x - x_bar) ** 2 for x in xs)
            seed_slopes = []
            for idx_s in range(len(TOPIC09_SEEDS)):
                ys = [per_seed_macro_by_stride[st][idx_s] for st in (1, 2, 4, 8)]
                y_bar = sum(ys) / 4.0
                seed_slopes.append(sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys)) / denom)
            expected_slope_mean = sum(seed_slopes) / len(seed_slopes)

            mm_lookup = {(r["scope"], r["variant"], r["batch_size"]): r for r in mm_rows}
            row_macro = mm_lookup[("SCM_Q1_Q4", "NiuFNN", "16")]
            self.assertAlmostEqual(
                float(row_macro["mae_100pct_m"]),
                sum(per_seed_macro_by_stride[1]) / 3.0,
                places=8,
            )
            self.assertAlmostEqual(
                float(row_macro["slope_per_halving_m"]),
                expected_slope_mean,
                places=8,
            )
            # Confirm SD in summary.json matches sample SD (ddof=1) of per-seed macro averages
            mm_json_row = next(
                r for r in result["main_matrix_completed"]["rows"]
                if r["scope"] == "SCM_Q1_Q4" and r["variant"] == "NiuFNN" and r["batch_size"] == 16
            )
            self.assertAlmostEqual(
                mm_json_row["mae_by_density"]["100%"]["sd_m"],
                statistics.stdev(per_seed_macro_by_stride[1]),
                places=8,
            )
            # ACA_Paper/LD_Paper/MTCL_Paper must NOT appear in Q5 or Q1_Q5
            for scm_only in ("ACA_Paper", "LD_Paper", "MTCL_Paper"):
                self.assertNotIn(("Q5", scm_only, "16"), mm_lookup)
                self.assertNotIn(("Q1_Q5", scm_only, "16"), mm_lookup)
            # NiuFNN DOES appear in Q5 and Q1_Q5
            self.assertIn(("Q5", "NiuFNN", "16"), mm_lookup)
            self.assertIn(("Q1_Q5", "NiuFNN", "16"), mm_lookup)

            # 7. bs16_vs_bs64_sanity.csv covers Q1-Q4 + SCM_Q1_Q4 (4 nets = 20 rows) + Q5 (NiuFNN = 1 row) = 21 rows
            with (out_dir / "bs16_vs_bs64_sanity.csv").open(encoding="utf-8", newline="") as f:
                sanity_rows = list(csv.DictReader(f))
            self.assertEqual(len(sanity_rows), 21)

    def test_slots_schema_ledger_and_task93_strict_cache_audit(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runs_root = tmp / "runs"
            ledger_runs = tmp / "ledger_runs.json"
            runs_entries = _build_full_synthetic_matrix(runs_root, ledger_runs, include_task93=True)

            # Convert to per-slot schema ("slots" list) and verify full 96 runs / 348 slots passes!
            slots_entries = []
            for r in runs_entries:
                for net in r["networks"]:
                    slots_entries.append(
                        {
                            "task": r["task"],
                            "quadrant": r["quadrant"],
                            "method": r["method"],
                            "network": net,
                            "variant": net,
                            "batch_size": r["batch_size"],
                            "stride": r["stride"],
                            "seed": r["seed"],
                            "run_id": r["run_id"],
                        }
                    )
            ledger_slots = tmp / "ledger_slots.json"
            _write_json(
                ledger_slots,
                {
                    "schema_version": 1,
                    "pack": "base_pack",
                    "topic09_source_sha256": SHA_MAIN,
                    "slots": slots_entries,
                },
            )
            res = summarize_topic09(
                ledger_slots,
                topic02_slots_path=None,
                topic08_ledger_path=None,
                output_dir=tmp / "out_t93",
                runs_root=runs_root,
                require_single_source_sha256=True,
                strict_cache_audit=True,
                allow_partial=False,
            )
            self.assertEqual(res["run_count"], 96)
            self.assertEqual(res["slot_count"], 348)
            self.assertEqual(res["task_run_counts"], {"task91": 48, "task92": 12, "task93": 36})
            self.assertTrue(res["cache_audit_summary"]["task93_all_skip_matching_task91"])

    def test_build_ledger_from_dispatch_and_cli_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            presets_root = tmp / "presets"
            runs_root = tmp / "runs"
            out_dir = tmp / "out_cli"

            # Create two synthetic TOMLs (1 task91 Q4 + 1 task92 Q5)
            q4_rel = "task91_scm_bs16/q4/q4_f012_s2026.toml"
            q5_rel = "task92_rbd_q5_bs16/q5_f012_s2026.toml"
            (presets_root / q4_rel).parent.mkdir(parents=True, exist_ok=True)
            (presets_root / q4_rel).write_text(
                '[experiment]\nmethods = ["SCM"]\nnetworks = ["NiuFNN", "ACA_Paper", "LD_Paper", "MTCL_Paper"]\n'
                '[validation]\nseed = 2026\n'
                '[training]\nbatch_size = 16\ntrain_subsample_stride = 8\ndropout = 0.5\n',
                encoding="utf-8",
            )
            (presets_root / q5_rel).parent.mkdir(parents=True, exist_ok=True)
            (presets_root / q5_rel).write_text(
                '[experiment]\nmethods = ["RBD"]\nnetworks = ["NiuFNN"]\n'
                '[validation]\nseed = 2026\n'
                '[training]\nbatch_size = 16\ntrain_subsample_stride = 8\ndropout = 0.5\n',
                encoding="utf-8",
            )

            _create_synthetic_topic09_run(
                runs_root,
                run_id="run-disp-q4",
                quadrant="Q4",
                method="SCM",
                networks=list(TOPIC09_SCM_NETWORKS),
                batch_size=16,
                stride=8,
                seed=2026,
                data_generation="PASS",
                reused=False,
            )
            _create_synthetic_topic09_run(
                runs_root,
                run_id="run-disp-q5",
                quadrant="Q5",
                method="RBD",
                networks=list(TOPIC09_RBD_NETWORKS),
                batch_size=16,
                stride=8,
                seed=2026,
                data_generation="SKIP",
                reused=True,
            )

            dispatch_state = tmp / "dispatch_state.json"
            _write_json(
                dispatch_state,
                {
                    "expected_source_sha256": SHA_MAIN,
                    "runs": {
                        q4_rel: {"rel_toml": q4_rel, "run_id": "run-disp-q4"},
                        q5_rel: {"rel_toml": q5_rel, "run_id": "run-disp-q5"},
                    },
                },
            )
            ledger_out = out_dir / "ledger.json"
            built = build_ledger_from_dispatch_state(dispatch_state, ledger_out, presets_root=presets_root)
            self.assertEqual(built, ledger_out)
            loaded = json.loads(ledger_out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["pack"], "base_pack")
            self.assertEqual(loaded["topic09_source_sha256"], SHA_MAIN)
            self.assertEqual(len(loaded["runs"]), 2)
            self.assertEqual(loaded["runs"][0]["task"], "task91")
            self.assertEqual(loaded["runs"][0]["quadrant"], "Q4")
            self.assertEqual(loaded["runs"][0]["networks"], list(TOPIC09_SCM_NETWORKS))
            self.assertEqual(loaded["runs"][1]["task"], "task92")
            self.assertEqual(loaded["runs"][1]["quadrant"], "Q5")
            self.assertEqual(loaded["runs"][1]["networks"], ["NiuFNN"])

            # Refuse writing ledger into a protected summary dir
            with self.assertRaises(ValueError):
                build_ledger_from_dispatch_state(
                    dispatch_state,
                    PROJECT / "output/data/topic08-supplemental-summary/ledger.json",
                    presets_root=presets_root,
                )

            # CLI roundtrip using the built ledger (read-only)
            rc = cli_main(
                [
                    "--ledger", str(ledger_out),
                    "--topic02-slots", str(tmp / "nonexistent_t02.csv"),
                    "--topic08-ledger", str(tmp / "nonexistent_t08.json"),
                    "--output-dir", str(out_dir),
                    "--runs-root", str(runs_root),
                    "--require-single-source-sha256",
                    "--strict-cache-audit",
                    "--allow-partial",
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["run_count"], 2)
            self.assertEqual(summary["slot_count"], 5)


            # CLI roundtrip using --build-ledger-from-dispatch with inline fields
            cli_dispatch = tmp / "dispatch_inline.json"
            _write_json(
                cli_dispatch,
                {
                    "expected_source_sha256": SHA_MAIN,
                    "runs": [
                        {
                            "task": "task92",
                            "quadrant": "Q5",
                            "method": "RBD",
                            "networks": ["NiuFNN"],
                            "batch_size": 16,
                            "stride": 8,
                            "seed": 2026,
                            "run_id": "run-disp-q5",
                            "preset": q5_rel,
                        }
                    ],
                },
            )
            out_dir_2 = tmp / "out_cli_2"
            rc2 = cli_main(
                [
                    "--build-ledger-from-dispatch", str(cli_dispatch),
                    "--ledger", str(out_dir_2 / "ledger.json"),
                    "--topic02-slots", str(tmp / "nonexistent_t02.csv"),
                    "--topic08-ledger", str(tmp / "nonexistent_t08.json"),
                    "--output-dir", str(out_dir_2),
                    "--runs-root", str(runs_root),
                    "--require-single-source-sha256",
                    "--strict-cache-audit",
                    "--allow-partial",
                ]
            )
            self.assertEqual(rc2, 0)
            self.assertTrue((out_dir_2 / "ledger.json").is_file())
            summary2 = json.loads((out_dir_2 / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary2["status"], "PASS")
            self.assertEqual(summary2["run_count"], 1)
            self.assertEqual(summary2["slot_count"], 1)

    def test_pure_stdlib_imports_only(self):
        import subprocess
        import sys

        code = """import importlib.abc, sys
class BlockHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy', 'scipy', 'h5py', 'matplotlib', 'pandas'}:
            raise AssertionError(f'Forbidden heavy import: {fullname}')
sys.meta_path.insert(0, BlockHeavy())
import scripts.remote_workflow.topic09_field_baselines_summary as mod
assert hasattr(mod, 'summarize_topic09')
"""
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=PROJECT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
