"""Unit tests for stdlib-only Topic 03 ablation & small-sample summarizer."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest

from scripts.network_training.catalog import architecture_family, resolve_selection
from scripts.remote_workflow import topic03_ablation_summary as t03
from scripts.remote_workflow.config import subsampled_endpoint_count
from scripts.remote_workflow.metrics_contract import PREDICTION_FIELDS, compute_prediction_metrics


class Topic03AblationSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data_root = self.root / "output" / "data"
        self.data_root.mkdir(parents=True)

    def _write_json(self, path: Path, payload: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _make_predictions_csv(
        self,
        csv_path: Path,
        *,
        quadrant: str,
        bias_km: float,
        spread_km: float,
        index_shift: int = 0,
    ) -> dict[str, object]:
        base_start = {"Q1": 3603, "Q2": 2001, "Q3": 3603, "Q4": 2001, "Q5": 3603}[quadrant]
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(PREDICTION_FIELDS)
            for sample_idx in range(4):
                seg_idx = base_start + sample_idx + index_shift
                time_s = 100.5 + float(sample_idx)
                true_km = 1.0 + 0.25 * sample_idx
                offset = bias_km + spread_km * (-1.0 if sample_idx % 2 else 1.0)
                pred_km = true_km + offset
                writer.writerow([sample_idx, seg_idx, time_s, pred_km, true_km, abs(pred_km - true_km)])
        rows = t03.parse_prediction_bytes(csv_path.read_bytes(), source=csv_path)
        return compute_prediction_metrics(rows)

    def _create_run(
        self,
        *,
        run_id: str,
        quadrant: str,
        method: str,
        network: str,
        seed: int = 2026,
        stride: int = 1,
        bias_km: float = 0.08,
        spread_km: float = 0.02,
        status: str = "PASS",
        index_shift: int = 0,
        training_overrides: dict[str, object] | None = None,
        model_cfg_overrides: dict[str, object] | None = None,
        grnn_val_split_mode: str | None = "periodic_blocked",
        grnn_ref_windows_override: int | None = None,
        grnn_sigma_cv: bool = False,
        train_indices_override: list[int] | None = None,
    ) -> Path:
        run_dir = self.data_root / run_id
        sel = resolve_selection(method, network)
        model_name = sel["model"]
        family = architecture_family(network)

        model_dir = run_dir / "project/outputs/networks_results" / method / model_name
        pred_metrics = self._make_predictions_csv(
            model_dir / "test_outputs/synth_predictions_1110_100000.csv",
            quadrant=quadrant,
            bias_km=bias_km,
            spread_km=spread_km,
            index_shift=index_shift,
        )

        base_train = t03.CANONICAL_BASE_TRAIN_WINDOWS[quadrant]
        expected_win = subsampled_endpoint_count(base_train, stride)
        default_indices = list(range(expected_win))
        t_indices = train_indices_override if train_indices_override is not None else default_indices
        v_indices = list(range(1000, 1140))

        train_cfg: dict[str, object] = {
            "epochs": 2,
            "val_split_mode": "periodic_blocked",
            "val_fraction": 0.2,
            "val_gap_s": 1.0,
            "train_subsample_stride": stride,
        }
        if training_overrides:
            train_cfg.update(training_overrides)

        grnn_cfg: dict[str, object] = {
            "cv_folds": 5,
            "reference_subsample_stride": stride,
        }
        if grnn_val_split_mode is not None:
            grnn_cfg["val_split_mode"] = grnn_val_split_mode

        metric_row: dict[str, object] = {
            "method": method,
            "model": model_name,
            **pred_metrics,
        }
        if family == "neural":
            metric_row["epochs"] = 2
            model_cfg: dict[str, object] = {"base_channels": 16, "dropout": 0.15}
            if network == "mtcl_Net":
                model_cfg["lambda_cl"] = float(train_cfg.get("mtcl_lambda_cl", 0.25))
            elif network == "complex_FreqConformer_LD":
                model_cfg["use_striation_branch"] = bool(train_cfg.get("conformer_striation_branch", True))
                model_cfg["use_contrast_calibration"] = bool(
                    train_cfg.get("conformer_contrast_calibration", True)
                )
                model_cfg["use_hybrid_readout"] = bool(train_cfg.get("conformer_hybrid_readout", True))
            if model_cfg_overrides:
                model_cfg.update(model_cfg_overrides)

            self._write_json(
                model_dir / "train_outputs/synth_history_1110_100000.json",
                [
                    {
                        "epoch": ep,
                        "lr": 3e-4,
                        "loss_space": "km",
                        "train_loss": 0.1,
                        "val_loss": 0.1,
                        "train_mae_km": 0.08,
                        "val_mae_km": 0.09,
                        "train_rmse_km": 0.10,
                        "val_rmse_km": 0.11,
                    }
                    for ep in (1, 2)
                ],
            )
            self._write_json(
                model_dir / "train_outputs/synth_summary_1110_100000.json",
                {
                    "method": method,
                    "model_name": model_name,
                    "seed": seed,
                    "val_split_mode": "periodic_blocked",
                    "train_subsample_stride": stride,
                    "train_sample_count": len(t_indices),
                    "val_sample_count": len(v_indices),
                    "train_indices": t_indices,
                    "val_indices": v_indices,
                    "start_epoch": 1,
                    "end_epoch": 2,
                    "model_config": model_cfg,
                },
            )
        elif family == "grnn":
            ref_count = grnn_ref_windows_override if grnn_ref_windows_override is not None else len(t_indices)
            if grnn_val_split_mode == "periodic_blocked" and not grnn_sigma_cv:
                self._write_json(
                    model_dir / "reference_outputs/synth_summary_1110_100000.json",
                    {
                        "artifact_type": f"{method.lower()}_grnn_reference",
                        "method": method,
                        "model_name": model_name,
                        "reference_sample_count": ref_count,
                        "reference_subsample_stride": stride,
                        "spread": 0.5,
                        "sigma_source": "periodic_blocked_validation",
                        "val_split_mode": "periodic_blocked",
                        "train_sample_count": ref_count,
                        "val_sample_count": len(v_indices),
                        "train_indices": t_indices[:ref_count],
                        "val_indices": v_indices,
                    },
                )
                self._write_json(
                    model_dir / "reference_outputs/synth_sigma_search_1110_100000.json",
                    [{"sigma": 0.5, "mae_km": 0.10, "rmse_km": 0.12, "mape_pct": 6.5}],
                )
            else:
                self._write_json(
                    model_dir / "reference_outputs/synth_sigma_search_1110_100000.json",
                    [{"sigma": 0.5, "mean_mae_km": 0.10, "mean_rmse_km": 0.12, "mean_mape_pct": 6.5}],
                )
                (run_dir / "logs").mkdir(parents=True, exist_ok=True)
                (run_dir / f"logs/grnn_{method}_build.log").write_text(
                    f"Pattern layer size: {ref_count} (stride={stride})\nSpread sigma: 0.5 (cross_validation)\n",
                    encoding="utf-8",
                )

        req_config = {
            "validation": {"seed": seed, "device": "cuda"},
            "training": train_cfg,
            "grnn": grnn_cfg,
        }
        cfg_sha = t03.sha256_bytes(json.dumps(req_config, sort_keys=True).encode("utf-8"))
        report = {
            "schema_version": 1,
            "pack": "base_pack",
            "run_id": run_id,
            "status": status,
            "exit_code": 0 if status == "PASS" else 1,
            "not_run": [],
            "suite": "selected",
            "selection": {"methods": [method], "networks": [network]},
            "config_sha256": cfg_sha,
            "checks": [
                {"name": "dataset_contract", "status": "PASS"},
                {"name": f"evaluate_{method}_{model_name}", "status": status},
            ],
            "metrics": [metric_row],
        }
        self._write_json(run_dir / "report.json", report)
        self._write_json(
            run_dir / "request.json",
            {
                "pack": "base_pack",
                "run_id": run_id,
                "suite": "selected",
                "config": req_config,
            },
        )
        self._write_json(
            run_dir / "reports/metrics.json",
            {"status": status, "metrics": [metric_row]},
        )
        return run_dir

    def test_full_summary_ddof1_factorial_loo_and_grnn_window_parity(self) -> None:
        slots: list[dict[str, object]] = []
        seeds = (2026, 2027, 2028)
        seed_shift_km = {2026: -0.004, 2027: 0.0, 2028: 0.007}

        # Non-additive 2x2 factorial + LOO synthetic bias_km (> spread_km so MAE == bias_km exactly)
        # M00=0.100, M01=0.094 (-6m), M10=0.086 (-14m), M11=0.072 (-28m) =>
        # simple CL@LD=0 = -6m, simple CL@LD=1 = -14m => I = (-14) - (-6) = -8.0m
        # delta_LD = 0.5*((-14) + (-22)) = -18.0m; delta_CL = 0.5*((-6) + (-14)) = -10.0m
        q_offset_km = {"Q1": 0.000, "Q2": 0.020, "Q3": -0.010, "Q4": 0.010, "Q5": 0.005}
        variant_specs = [
            ("complex_FreqResNet", "complex_FreqResNet", 0.100, {}),
            ("mtcl_Net", "mtcl_Net_cl020", 0.094, {"mtcl_lambda_cl": 0.20}),
            ("mtcl_Net", "mtcl_Net_cl025", 0.097, {}),
            ("complex_FreqResNet_LD", "complex_FreqResNet_LD", 0.086, {}),
            ("complex_FreqResNet_LD_MTCL", "complex_FreqResNet_LD_MTCL", 0.072, {}),
            (
                "complex_FreqConformer_LD",
                "wo_StriationConformer",
                0.068,
                {"conformer_striation_branch": False},
            ),
            (
                "complex_FreqConformer_LD",
                "wo_ContrastCal",
                0.065,
                {"conformer_contrast_calibration": False},
            ),
            (
                "complex_FreqConformer_LD",
                "wo_HybridReadout",
                0.063,
                {"conformer_hybrid_readout": False},
            ),
            ("complex_FreqConformer_LD", "complex_FreqConformer_LD", 0.055, {}),
        ]

        for q in t03.QUADRANTS:
            method = "RBD" if q == "Q5" else "SCM"
            for network, variant, base_km, overrides in variant_specs:
                for s in seeds:
                    rid = f"synth-{q}-{variant}-s{s}"
                    # Make seed shifts slightly variant-dependent to verify non-zero paired SD on effects.
                    extra = 0.001 * (s - 2027) if variant == "complex_FreqResNet_LD_MTCL" else 0.0
                    self._create_run(
                        run_id=rid,
                        quadrant=q,
                        method=method,
                        network=network,
                        seed=s,
                        stride=1,
                        bias_km=base_km + q_offset_km[q] + seed_shift_km[s] + extra,
                        spread_km=0.005,
                        training_overrides=overrides,
                    )
                    slots.append(
                        {
                            "quadrant": q,
                            "method": method,
                            "network": network,
                            "variant": variant,
                            "seed": s,
                            "stride": 1,
                            "run_id": rid,
                        }
                    )

            # Small-sample strides 2, 4, 8 for neural anchor + periodic_blocked GRNN (1..8) + legacy GRNN (1..8)
            raw_legacy_full = 800 if q in {"Q1", "Q3", "Q5"} else 700
            for stride in t03.VALID_STRIDES:
                if stride > 1:
                    for s in seeds:
                        n_rid = f"synth-{q}-complex_FreqResNet-sub{stride}-s{s}"
                        self._create_run(
                            run_id=n_rid,
                            quadrant=q,
                            method=method,
                            network="complex_FreqResNet",
                            seed=s,
                            stride=stride,
                            bias_km=0.100 + q_offset_km[q] + 0.003 * stride + seed_shift_km[s],
                            spread_km=0.005,
                        )
                        slots.append(
                            {
                                "quadrant": q,
                                "method": method,
                                "network": "complex_FreqResNet",
                                "variant": "complex_FreqResNet",
                                "seed": s,
                                "stride": stride,
                                "run_id": n_rid,
                            }
                        )

                gp_rid = f"synth-{q}-grnn-periodic-sub{stride}"
                self._create_run(
                    run_id=gp_rid,
                    quadrant=q,
                    method=method,
                    network="GRNN",
                    seed=2026,
                    stride=stride,
                    bias_km=0.120 + q_offset_km[q] + 0.004 * stride,
                    spread_km=0.005,
                    grnn_val_split_mode="periodic_blocked",
                )
                slots.append(
                    {
                        "quadrant": q,
                        "method": method,
                        "network": "GRNN",
                        "variant": "GRNN_periodic_blocked",
                        "grnn_mode": "periodic_blocked",
                        "seed": 2026,
                        "stride": stride,
                        "run_id": gp_rid,
                    }
                )

                gl_rid = f"synth-{q}-grnn-legacy-sub{stride}"
                self._create_run(
                    run_id=gl_rid,
                    quadrant=q,
                    method=method,
                    network="GRNN",
                    seed=2026,
                    stride=stride,
                    bias_km=0.135 + q_offset_km[q] + 0.002 * stride,
                    spread_km=0.005,
                    grnn_val_split_mode="legacy",
                    grnn_ref_windows_override=subsampled_endpoint_count(raw_legacy_full, stride),
                    grnn_sigma_cv=True,
                )
                slots.append(
                    {
                        "quadrant": q,
                        "method": method,
                        "network": "GRNN",
                        "variant": "GRNN_legacy",
                        "grnn_mode": "legacy",
                        "seed": 2026,
                        "stride": stride,
                        "run_id": gl_rid,
                    }
                )

        ledger_path = self.root / "ledger.json"
        self._write_json(
            ledger_path,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "expected_slots": len(slots),
                "slots": slots,
            },
        )
        out_dir = self.root / "summary_out"
        rc = t03.main(
            [
                "--ledger",
                str(ledger_path),
                "--output-dir",
                str(out_dir),
                "--project-root",
                str(self.root),
            ]
        )
        self.assertEqual(rc, 0)
        for fname in t03.OUTPUT_FILENAMES:
            self.assertTrue((out_dir / fname).is_file(), f"Missing output {fname}")

        diag = json.loads((out_dir / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(diag["status"], "PASS")
        self.assertEqual(diag["errors"], [])

        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        q1_a = summary["table_a_factorial"]["scopes"]["Q1"]
        self.assertTrue(q1_a["factorial_complete"])

        # Verify exact ddof=1 SD on Q1 complex_FreqResNet:
        # bias_km for seeds 2026, 2027, 2028 = 0.096, 0.100, 0.107 -> m = 96.0, 100.0, 107.0
        base_row = next(r for r in q1_a["rows"] if r["variant"] == "complex_FreqResNet")
        expected_vals_m = [96.0, 100.0, 107.0]
        self.assertAlmostEqual(base_row["metrics"]["mae"]["mean_m"], statistics.mean(expected_vals_m), places=9)
        self.assertAlmostEqual(base_row["metrics"]["mae"]["sd_m"], statistics.stdev(expected_vals_m), places=9)
        self.assertAlmostEqual(base_row["metrics"]["mae"]["mean_km"], statistics.mean(expected_vals_m) / 1000.0, places=12)

        # Verify 2x2 factorial effects on Q1:
        # Per-seed M11 has extra (-1, 0, +1) m whose mean is 0, so mean effects are exact:
        # delta_LD = -18.0 m, delta_CL = -10.0 m, interaction I = -8.0 m, with ddof=1 SD on I = 1.0 m!
        q1_eff_mae = q1_a["effects"]["mae"]
        self.assertAlmostEqual(q1_eff_mae["delta_ld"]["mean_m"], -18.0, places=9)
        self.assertAlmostEqual(q1_eff_mae["delta_cl"]["mean_m"], -10.0, places=9)
        self.assertAlmostEqual(q1_eff_mae["interaction"]["mean_m"], -8.0, places=9)
        self.assertAlmostEqual(q1_eff_mae["interaction"]["sd_m"], 1.0, places=9)

        # Verify SCM Q1-Q4 and Q1-Q5 equal-weight averages are present and consistent
        self.assertIn("SCM_Q1_Q4", summary["table_a_factorial"]["scopes"])
        self.assertIn("Q1_Q5", summary["table_a_factorial"]["scopes"])

        # Verify Table B Leave-One-Out delta_MAE (positive when removing component increases MAE)
        q1_b_rows = {
            r["variant"]: r for r in summary["table_b_conformer_loo"]["scopes"]["Q1"]["rows"]
        }
        self.assertAlmostEqual(q1_b_rows["complex_FreqConformer_LD"]["delta_mae_vs_full"]["mean_m"], 0.0, places=9)
        self.assertAlmostEqual(q1_b_rows["wo_StriationConformer"]["delta_mae_vs_full"]["mean_m"], 13.0, places=9)
        self.assertAlmostEqual(q1_b_rows["wo_ContrastCal"]["delta_mae_vs_full"]["mean_m"], 10.0, places=9)
        self.assertAlmostEqual(q1_b_rows["wo_HybridReadout"]["delta_mae_vs_full"]["mean_m"], 8.0, places=9)
        self.assertAlmostEqual(q1_b_rows["complex_FreqResNet_LD_MTCL"]["delta_mae_vs_full"]["mean_m"], 17.0, places=9)

        # Verify Table C window counts across Q1-Q5 x strides 1/2/4/8
        audit_map = {
            (item["quadrant"], item["stride"]): item
            for item in summary["table_c_grnn_small_sample"]["window_budget_audit"]
        }
        expected_grid = {
            "Q1": (640, 321, 161, 81),
            "Q2": (560, 281, 141, 71),
            "Q3": (560, 281, 141, 71),
            "Q4": (480, 241, 121, 61),
            "Q5": (640, 321, 161, 81),
        }
        for q, counts in expected_grid.items():
            for stride, exp_win in zip(t03.VALID_STRIDES, counts):
                rec = audit_map[(q, stride)]
                self.assertEqual(rec["expected_same_budget_windows"], exp_win)
                self.assertEqual(rec["neural_windows"], exp_win)
                self.assertEqual(rec["periodic_grnn_windows"], exp_win)
                self.assertTrue(rec["parity_verified"])
                self.assertGreater(rec["legacy_grnn_windows"], exp_win)

    def test_rejects_mismatched_source_segment_indices_within_quadrant(self) -> None:
        self._create_run(
            run_id="run-q1-a",
            quadrant="Q1",
            method="SCM",
            network="complex_FreqResNet",
            seed=2026,
            index_shift=0,
        )
        self._create_run(
            run_id="run-q1-b",
            quadrant="Q1",
            method="SCM",
            network="complex_FreqResNet_LD",
            seed=2026,
            index_shift=1,
        )
        ledger_path = self.root / "bad_idx_ledger.json"
        self._write_json(
            ledger_path,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_FreqResNet",
                        "seed": 2026,
                        "run_id": "run-q1-a",
                    },
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_FreqResNet_LD",
                        "seed": 2026,
                        "run_id": "run-q1-b",
                    },
                ],
            },
        )
        out_dir = self.root / "bad_idx_out"
        rc = t03.main(["--ledger", str(ledger_path), "--output-dir", str(out_dir), "--project-root", str(self.root)])
        self.assertEqual(rc, 1)
        diag = json.loads((out_dir / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(diag["status"], "FAIL")
        self.assertTrue(any("source_segment_indices mismatch" in e["error"] for e in diag["errors"]))
        self.assertFalse((out_dir / "summary.json").exists())

    def test_rejects_failed_run_status_and_writes_diagnostics(self) -> None:
        self._create_run(
            run_id="run-fail-q1",
            quadrant="Q1",
            method="SCM",
            network="complex_FreqResNet",
            seed=2026,
            status="FAIL",
        )
        ledger_path = self.root / "fail_ledger.json"
        self._write_json(
            ledger_path,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_FreqResNet",
                        "seed": 2026,
                        "run_id": "run-fail-q1",
                    }
                ],
            },
        )
        out_dir = self.root / "fail_out"
        rc = t03.main(["--ledger", str(ledger_path), "--output-dir", str(out_dir), "--project-root", str(self.root)])
        self.assertEqual(rc, 1)
        diag = json.loads((out_dir / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(diag["status"], "FAIL")
        self.assertTrue(any("status must be PASS" in e["error"] for e in diag["errors"]))
        self.assertFalse((out_dir / "summary.md").exists())

    def test_rejects_legacy_grnn_misrepresented_as_periodic_blocked_and_window_mismatch(self) -> None:
        # Case 1: legacy GRNN run (no val_split_mode='periodic_blocked', CV sigma search, 800 windows)
        self._create_run(
            run_id="grnn-legacy-spoof",
            quadrant="Q1",
            method="SCM",
            network="GRNN",
            seed=2026,
            stride=1,
            grnn_val_split_mode=None,
            grnn_ref_windows_override=800,
            grnn_sigma_cv=True,
        )
        ledger_spoof = self.root / "spoof_ledger.json"
        self._write_json(
            ledger_spoof,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "GRNN",
                        "grnn_mode": "periodic_blocked",
                        "seed": 2026,
                        "stride": 1,
                        "run_id": "grnn-legacy-spoof",
                    }
                ],
            },
        )
        out_spoof = self.root / "spoof_out"
        self.assertEqual(
            t03.main(
                ["--ledger", str(ledger_spoof), "--output-dir", str(out_spoof), "--project-root", str(self.root)]
            ),
            1,
        )
        diag_spoof = json.loads((out_spoof / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(diag_spoof["status"], "FAIL")
        self.assertTrue(any("periodic_blocked" in e["error"] for e in diag_spoof["errors"]))

        # Case 2: periodic_blocked GRNN with mismatched train_indices vs neural model at same stride
        self._create_run(
            run_id="neural-q1-sub2",
            quadrant="Q1",
            method="SCM",
            network="complex_FreqResNet",
            seed=2026,
            stride=2,
            train_indices_override=list(range(321)),
        )
        self._create_run(
            run_id="grnn-q1-sub2-bad-idx",
            quadrant="Q1",
            method="SCM",
            network="GRNN",
            seed=2026,
            stride=2,
            grnn_val_split_mode="periodic_blocked",
            train_indices_override=list(range(1, 322)),
        )
        ledger_idx = self.root / "grnn_idx_ledger.json"
        self._write_json(
            ledger_idx,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_FreqResNet",
                        "seed": 2026,
                        "stride": 2,
                        "run_id": "neural-q1-sub2",
                    },
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "GRNN",
                        "grnn_mode": "periodic_blocked",
                        "seed": 2026,
                        "stride": 2,
                        "run_id": "grnn-q1-sub2-bad-idx",
                    },
                ],
            },
        )
        out_idx = self.root / "grnn_idx_out"
        self.assertEqual(
            t03.main(["--ledger", str(ledger_idx), "--output-dir", str(out_idx), "--project-root", str(self.root)]),
            1,
        )
        diag_idx = json.loads((out_idx / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(diag_idx["status"], "FAIL")
        self.assertTrue(any("train_indices differ" in e["error"] for e in diag_idx["errors"]))

    def test_rejects_mislabeled_mtcl_weight_and_conformer_ablation_flags(self) -> None:
        # Default mtcl_Net (0.25) cannot be claimed as mtcl_Net_cl020
        self._create_run(
            run_id="mtcl-default-025",
            quadrant="Q1",
            method="SCM",
            network="mtcl_Net",
            seed=2026,
        )
        # Full Conformer cannot be claimed as wo_StriationConformer
        self._create_run(
            run_id="conformer-full",
            quadrant="Q1",
            method="SCM",
            network="complex_FreqConformer_LD",
            seed=2026,
        )
        for bad_slot, tag in (
            (
                {
                    "quadrant": "Q1",
                    "method": "SCM",
                    "network": "mtcl_Net",
                    "variant": "mtcl_Net_cl020",
                    "seed": 2026,
                    "run_id": "mtcl-default-025",
                },
                "bad_cl020",
            ),
            (
                {
                    "quadrant": "Q1",
                    "method": "SCM",
                    "network": "complex_FreqConformer_LD",
                    "variant": "wo_StriationConformer",
                    "seed": 2026,
                    "run_id": "conformer-full",
                },
                "bad_loo",
            ),
        ):
            ledger_p = self.root / f"{tag}.json"
            self._write_json(ledger_p, {"schema_version": 1, "pack": "base_pack", "slots": [bad_slot]})
            out_p = self.root / f"{tag}_out"
            self.assertEqual(
                t03.main(["--ledger", str(ledger_p), "--output-dir", str(out_p), "--project-root", str(self.root)]),
                1,
            )
            diag = json.loads((out_p / "diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(diag["status"], "FAIL")

    def test_stdlib_only_isolation_under_blocked_heavy_and_neural_imports(self) -> None:
        self._create_run(
            run_id="iso-q1",
            quadrant="Q1",
            method="SCM",
            network="complex_FreqResNet",
            seed=2026,
        )
        ledger_p = self.root / "iso_ledger.json"
        self._write_json(
            ledger_p,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_FreqResNet",
                        "seed": 2026,
                        "run_id": "iso-q1",
                    }
                ],
            },
        )
        out_p = self.root / "iso_out"
        code = f"""import importlib.abc, sys
class BlockForbidden(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split('.')[0]
        if root in {{'torch', 'numpy', 'scipy', 'h5py', 'matplotlib'}} or fullname.startswith('scripts.network_training.neural'):
            raise AssertionError(f'Forbidden import in topic03_ablation_summary: {{fullname}}')
sys.meta_path.insert(0, BlockForbidden())
from scripts.remote_workflow.topic03_ablation_summary import main
assert main(['--ledger', {str(ledger_p)!r}, '--output-dir', {str(out_p)!r}, '--project-root', {str(self.root)!r}]) == 0
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=t03.PROJECT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
