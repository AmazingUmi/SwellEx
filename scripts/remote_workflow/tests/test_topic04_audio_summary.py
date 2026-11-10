"""Unit tests for Topic 04 presets and stdlib-only delivery auditor."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest

from scripts.network_training.catalog import TOPIC04_NEURAL_MODELS, architecture_family, resolve_selection
from scripts.remote_workflow import config, topic04_audio_summary as t04
from scripts.remote_workflow.config import subsampled_endpoint_count
from scripts.remote_workflow.metrics_contract import PREDICTION_FIELDS, compute_prediction_metrics

PRESETS_DIR = Path(__file__).resolve().parents[1] / "presets"
TOPIC04_DIR = PRESETS_DIR / "small_sample_generalization/topic04_audio_fewshot"
SSG_PROTOCOLS = PRESETS_DIR / "small_sample_generalization/protocols"
AB_PROTOCOLS = PRESETS_DIR / "academic_baselines/protocols"
FULL_PRESET = PRESETS_DIR / "full.toml"

_QUADRANT_TEST_TEMPLATES: dict[str, list[tuple[int, float, float]]] = {}
for _q, _count in t04.CANONICAL_TEST_WINDOWS.items():
    _base_seg = 3603 if _q in {"Q1", "Q3", "Q5"} else 2001
    _rows: list[tuple[int, float, float]] = []
    for _i in range(_count):
        # Span 0.92 km .. 2.12 km smoothly across Near (<1.15), Mid (1.15-1.65), Far (>=1.65)
        _true_km = 0.92 + 1.20 * (_i / (_count - 1))
        _rows.append((_base_seg + _i, 100.5 + float(_i), _true_km))
    _QUADRANT_TEST_TEMPLATES[_q] = _rows


class Topic04PresetsContractTests(unittest.TestCase):
    def test_proto_ablation_boolean_fields_accept_valid_and_reject_non_boolean(self) -> None:
        baseline = config.load_config(FULL_PRESET)
        proto_keys = (
            "proto_bc_backbone",
            "proto_filter_mix",
            "proto_rnc_loss",
            "proto_local_residual",
        )
        for key in proto_keys:
            self.assertNotIn(key, baseline["training"])

        for val in (True, False):
            candidate = copy.deepcopy(baseline)
            for key in proto_keys:
                candidate["training"][key] = val
            snapshot = copy.deepcopy(candidate)
            self.assertEqual(config.validate_config(candidate), snapshot)

        for key in proto_keys:
            for bad in ("false", "true", 0, 1, 0.0, None, [], {}):
                candidate = copy.deepcopy(baseline)
                candidate["training"][key] = bad
                with self.subTest(field=key, value=bad):
                    with self.assertRaisesRegex(ValueError, rf"training\.{key} must be boolean"):
                        config.validate_config(candidate)

    def test_all_168_topic04_presets_validate_and_match_origin_generation_payload_bytes(self) -> None:
        all_tomls = sorted(p for p in TOPIC04_DIR.rglob("*.toml") if not p.name.startswith("._"))
        self.assertEqual(len(all_tomls), 168)

        main_paths = sorted(p for p in (TOPIC04_DIR / "main_matrix").glob("*.toml") if not p.name.startswith("._"))
        self.assertEqual(len(main_paths), 48)
        main_100 = [p for p in main_paths if "_sub" not in p.name]
        main_sub = [p for p in main_paths if "_sub" in p.name]
        self.assertEqual(len(main_100), 12)
        self.assertEqual(len(main_sub), 36)

        ablation_flags = {
            "wo_bc_backbone": "proto_bc_backbone",
            "wo_filter_mix": "proto_filter_mix",
            "wo_rnc_loss": "proto_rnc_loss",
            "wo_local_residual": "proto_local_residual",
        }
        for ab_dir_name in ablation_flags:
            ab_paths = sorted(
                p for p in (TOPIC04_DIR / "ablations" / ab_dir_name).glob("*.toml") if not p.name.startswith("._")
            )
            self.assertEqual(len(ab_paths), 24, f"Expected 24 TOMLs in ablations/{ab_dir_name}")
            self.assertEqual(sum(1 for p in ab_paths if "_sub" not in p.name), 12)
            self.assertEqual(sum(1 for p in ab_paths if "_sub12p5_" in p.name), 12)

        bs_paths = sorted(
            p for p in (TOPIC04_DIR / "batch_sensitivity").glob("*.toml") if not p.name.startswith("._")
        )
        self.assertEqual(len(bs_paths), 24)
        self.assertEqual(sum(1 for p in bs_paths if "_sub25_" in p.name), 12)
        self.assertEqual(sum(1 for p in bs_paths if "_sub12p5_" in p.name), 12)

        expected_main_networks = [
            "audio_FilterMixNet",
            "audio_BCSubSpecNet",
            "audio_SpecMAENet",
            "audio_ProtoKernelNet",
        ]
        expected_bs_networks = [
            "complex_FreqResNet",
            "complex_FreqConformer_LD",
            "audio_ProtoKernelNet",
        ]

        for path in all_tomls:
            origin_dir = SSG_PROTOCOLS if "_sub" in path.name else AB_PROTOCOLS
            origin_path = origin_dir / path.name
            self.assertTrue(origin_path.is_file(), f"Missing origin preset for {path}: {origin_path}")
            rel = path.relative_to(TOPIC04_DIR)
            with self.subTest(preset=str(rel)):
                cfg = config.load_config(path)
                origin_cfg = config.load_config(origin_path)
                self.assertEqual(cfg["dataset"]["manual_dataset_variant_tag"], "")
                self.assertNotIn("supplemental_features", cfg["dataset"])
                self.assertEqual(cfg["experiment"]["methods"], ["SCM"])
                self.assertEqual(cfg["training"]["epochs"], 100)
                self.assertEqual(cfg["training"]["predict_batch_size"], 64)
                self.assertEqual(cfg["training"]["lr"], 3e-4)
                self.assertEqual(cfg["training"]["val_split_mode"], "periodic_blocked")
                self.assertEqual(
                    config.train_subsample_stride(cfg),
                    config.train_subsample_stride(origin_cfg),
                )

                top_group = rel.parts[0]
                if top_group == "main_matrix":
                    self.assertEqual(cfg["experiment"]["networks"], expected_main_networks)
                    self.assertEqual(cfg["training"], origin_cfg["training"])
                    self.assertEqual(cfg["training"]["batch_size"], 64)
                elif top_group == "ablations":
                    ab_name = rel.parts[1]
                    target_flag = ablation_flags[ab_name]
                    self.assertEqual(cfg["experiment"]["networks"], ["audio_ProtoKernelNet"])
                    self.assertEqual(cfg["training"]["batch_size"], 64)
                    self.assertIs(cfg["training"][target_flag], False)
                    for other_flag in set(ablation_flags.values()) - {target_flag}:
                        self.assertNotIn(other_flag, cfg["training"])
                elif top_group == "batch_sensitivity":
                    self.assertEqual(cfg["experiment"]["networks"], expected_bs_networks)
                    self.assertEqual(cfg["training"]["batch_size"], 16)
                    expected_train = dict(origin_cfg["training"])
                    expected_train["batch_size"] = 16
                    self.assertEqual(cfg["training"], expected_train)
                else:
                    self.fail(f"Unexpected directory group: {top_group}")

                for methods in (None, ("SCM",), ("RBD",), ("RBD", "SCM")):
                    t04_bytes = json.dumps(
                        config.generation_payload(cfg, methods=methods),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                    origin_bytes = json.dumps(
                        config.generation_payload(origin_cfg, methods=methods),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                    self.assertEqual(t04_bytes, origin_bytes)


class Topic04AudioSummaryTests(unittest.TestCase):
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
        spread_km: float = 0.004,
        far_extra_km: float = 0.0,
        index_shift: int = 0,
        sample_limit: int | None = None,
    ) -> dict[str, object]:
        template = _QUADRANT_TEST_TEMPLATES[quadrant]
        if sample_limit is not None:
            template = template[:sample_limit]
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [",".join(PREDICTION_FIELDS)]
        for sample_idx, (seg_idx, time_s, true_km) in enumerate(template):
            z_add = far_extra_km if true_km >= t04.FAR_LOWER_KM else 0.0
            offset = bias_km + z_add + spread_km * (-1.0 if sample_idx % 2 else 1.0)
            pred_km = true_km + offset
            abs_err = abs(pred_km - true_km)
            lines.append(
                f"{sample_idx},{seg_idx + index_shift},{time_s:.6f},{pred_km:.9f},{true_km:.9f},{abs_err:.9f}"
            )
        raw_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        csv_path.write_bytes(raw_bytes)
        rows = t04.parse_prediction_bytes(raw_bytes, source=csv_path)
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
        batch_size: int = 64,
        cmd_batch_size: int | None = None,
        epochs: int = 100,
        start_epoch: int = 1,
        end_epoch: int | None = None,
        bias_km: float = 0.080,
        spread_km: float = 0.004,
        far_extra_km: float = 0.0,
        status: str = "PASS",
        index_shift: int = 0,
        test_sample_limit: int | None = None,
        train_sample_override: int | None = None,
        training_overrides: dict[str, object] | None = None,
        model_cfg_overrides: dict[str, object] | None = None,
        grnn_val_split_mode: str = "periodic_blocked",
    ) -> Path:
        run_dir = self.data_root / run_id
        sel = resolve_selection(method, network)
        model_name = sel["model"]
        family = architecture_family(network)

        model_dir = run_dir / "project/outputs/networks_results" / method / model_name
        pred_metrics = self._make_predictions_csv(
            model_dir / "test_outputs/synth_predictions_1110_120000.csv",
            quadrant=quadrant,
            bias_km=bias_km,
            spread_km=spread_km,
            far_extra_km=far_extra_km,
            index_shift=index_shift,
            sample_limit=test_sample_limit,
        )

        base_train = t04.CANONICAL_BASE_TRAIN_WINDOWS[quadrant]
        expected_win = subsampled_endpoint_count(base_train, stride)
        actual_train_win = train_sample_override if train_sample_override is not None else expected_win
        t_indices = list(range(actual_train_win))
        v_indices = list(range(1000, 1140))

        train_cfg: dict[str, object] = {
            "epochs": epochs,
            "batch_size": batch_size,
            "predict_batch_size": 64,
            "lr": 3e-4,
            "weight_decay": 1e-4,
            "base_channels": 16,
            "dropout": 0.15,
            "loss_space": "km",
            "huber_beta": 0.5,
            "normalize_input": False,
            "val_split_mode": "periodic_blocked",
            "val_fraction": 0.20,
            "val_gap_s": 1.0 if quadrant in {"Q1", "Q2", "Q5"} else 9.0,
            "num_workers": 0,
            "train_subsample_stride": stride,
        }
        if training_overrides:
            train_cfg.update(training_overrides)

        grnn_cfg: dict[str, object] = {
            "cv_folds": 5,
            "reference_subsample_stride": stride,
            "val_split_mode": grnn_val_split_mode,
        }

        metric_row: dict[str, object] = {
            "method": method,
            "model": model_name,
            **pred_metrics,
        }
        if family == "neural":
            eff_end_epoch = epochs if end_epoch is None else end_epoch
            metric_row["epochs"] = epochs
            model_cfg: dict[str, object] = {"base_channels": 16, "dropout": 0.15}
            if network == "audio_ProtoKernelNet":
                model_cfg["use_bc_backbone"] = bool(train_cfg.get("proto_bc_backbone", True))
                model_cfg["use_filter_mix"] = bool(train_cfg.get("proto_filter_mix", True))
                model_cfg["use_rnc_loss"] = bool(train_cfg.get("proto_rnc_loss", True))
                model_cfg["use_local_residual"] = bool(train_cfg.get("proto_local_residual", True))
            elif network == "complex_FreqConformer_LD":
                model_cfg["use_striation_branch"] = bool(train_cfg.get("conformer_striation_branch", True))
                model_cfg["use_contrast_calibration"] = bool(train_cfg.get("conformer_contrast_calibration", True))
                model_cfg["use_hybrid_readout"] = bool(train_cfg.get("conformer_hybrid_readout", True))
            elif network == "mtcl_Net":
                model_cfg["lambda_cl"] = float(train_cfg.get("mtcl_lambda_cl", 0.25))
            if model_cfg_overrides:
                model_cfg.update(model_cfg_overrides)

            self._write_json(
                model_dir / "train_outputs/synth_summary_1110_120000.json",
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
                    "start_epoch": start_epoch,
                    "end_epoch": eff_end_epoch,
                    "model_config": model_cfg,
                },
            )
            eff_cmd_bs = int(train_cfg["batch_size"]) if cmd_batch_size is None else cmd_batch_size
            cmd_argv = [
                "python3",
                "-B",
                "scripts/network_training/neural/main.py",
                "train",
                "--method",
                method,
                "--model",
                model_name,
                "--epochs",
                str(epochs),
                "--batch-size",
                str(eff_cmd_bs),
                "--val-split-mode",
                "periodic_blocked",
                "--seed",
                str(seed),
            ]
            if stride > 1:
                cmd_argv.extend(["--train-subsample-stride", str(stride)])
            if not train_cfg.get("proto_bc_backbone", True):
                cmd_argv.append("--no-proto-bc-backbone")
            if not train_cfg.get("proto_filter_mix", True):
                cmd_argv.append("--no-proto-filter-mix")
            if not train_cfg.get("proto_rnc_loss", True):
                cmd_argv.append("--no-proto-rnc-loss")
            if not train_cfg.get("proto_local_residual", True):
                cmd_argv.append("--no-proto-local-residual")
            self._write_json(
                run_dir / f"logs/train_{method}_{model_name}.command.json",
                {"argv": cmd_argv, "cwd": str(run_dir / "project"), "timeout_s": 7200},
            )
        elif family == "grnn":
            self._write_json(
                model_dir / "reference_outputs/synth_summary_1110_120000.json",
                {
                    "artifact_type": f"{method.lower()}_grnn_reference",
                    "method": method,
                    "model_name": model_name,
                    "reference_sample_count": len(t_indices),
                    "reference_subsample_stride": stride,
                    "spread": 0.4,
                    "sigma_source": "periodic_blocked_validation",
                    "val_split_mode": grnn_val_split_mode,
                    "train_sample_count": len(t_indices),
                    "val_sample_count": len(v_indices),
                    "train_indices": t_indices,
                    "val_indices": v_indices,
                },
            )
            self._write_json(
                model_dir / "reference_outputs/synth_sigma_search_1110_120000.json",
                [{"sigma": 0.4, "mae_km": 0.11, "rmse_km": 0.13, "mape_pct": 7.0}],
            )

        req_config = {
            "validation": {"seed": seed, "device": "cuda"},
            "training": train_cfg,
            "grnn": grnn_cfg,
        }
        cfg_sha = t04.sha256_bytes(json.dumps(req_config, sort_keys=True).encode("utf-8"))
        inv = [{"path": "scripts/remote_workflow/config.py", "size": 100, "sha256": "a" * 64}]
        src_sha = t04.sha256_bytes(json.dumps(inv, sort_keys=True, separators=(",", ":")).encode("utf-8"))

        report = {
            "schema_version": 1,
            "pack": "base_pack",
            "run_id": run_id,
            "status": status,
            "exit_code": 0 if status == "PASS" else 1,
            "not_run": [],
            "suite": "selected",
            "selection": {"methods": [method], "networks": [network]},
            "source_sha256": src_sha,
            "config_sha256": cfg_sha,
            "checks": [
                {"name": "dataset_contract", "status": "PASS"},
                {"name": f"evaluate_{method}_{model_name}", "status": status},
            ],
            "metrics": [metric_row],
        }
        self._write_json(run_dir / "report.json", report)
        self._write_json(
            run_dir / "manifest.json",
            {
                "pack": "base_pack",
                "run_id": run_id,
                "suite": "selected",
                "selection": {"methods": [method], "networks": [network]},
                "source_sha256": src_sha,
                "config_sha256": cfg_sha,
                "files": inv,
            },
        )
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

    def test_full_topic04_matrix_ablation_batch_sensitivity_and_exact_math(self) -> None:
        slots: list[dict[str, object]] = []
        seeds = (2026, 2027, 2028)
        seed_shift_km = {2026: -0.003, 2027: 0.000, 2028: 0.006}
        q_offset_km = {"Q1": 0.000, "Q2": 0.020, "Q3": -0.010, "Q4": 0.010, "Q5": 0.005}

        # (network, base_100pct_km, slope_per_halving_km)
        # Keep bias_km >= 0.050 and spread_km = 0.004 so pred_km - true_km > 0 for every window,
        # making MAE == bias_km (plus exact zone contribution if any) to machine precision!
        neural_main_models = (
            ("complex_FreqResNet", 0.095, 0.004),
            ("complex_FreqConformer_LD", 0.075, 0.028),
            ("audio_FilterMixNet", 0.088, 0.006),
            ("audio_BCSubSpecNet", 0.084, 0.007),
            ("audio_SpecMAENet", 0.082, 0.009),
            ("audio_ProtoKernelNet", 0.070, 0.005),
        )
        self.assertTrue(set(TOPIC04_NEURAL_MODELS).issubset({m[0] for m in neural_main_models}))

        log2_map = {1: 0, 2: 1, 4: 2, 8: 3}

        for q in t04.QUADRANTS:
            method = "RBD" if q == "Q5" else "SCM"
            # 1) Main matrix neural models across all 4 strides x 3 seeds
            for net, base_km, halving_km in neural_main_models:
                for stride in t04.VALID_STRIDES:
                    k_halv = log2_map[stride]
                    for s in seeds:
                        # Give audio_ProtoKernelNet a seed-dependent slope perturbation (+1m*(s-2027) per halving)
                        # to verify non-zero ddof=1 paired SD on degradation slopes!
                        slope_seed_adj = 0.001 * (s - 2027) * k_halv if net == "audio_ProtoKernelNet" else 0.0
                        far_extra = 0.012 if net == "complex_FreqResNet" else 0.0
                        rid = f"main-{q}-{net}-s{stride}-seed{s}"
                        self._create_run(
                            run_id=rid,
                            quadrant=q,
                            method=method,
                            network=net,
                            seed=s,
                            stride=stride,
                            batch_size=64,
                            bias_km=base_km + q_offset_km[q] + halving_km * k_halv + seed_shift_km[s] + slope_seed_adj,
                            far_extra_km=far_extra,
                        )
                        slots.append(
                            {
                                "quadrant": q,
                                "method": method,
                                "network": net,
                                "variant": net,
                                "seed": s,
                                "stride": stride,
                                "run_id": rid,
                            }
                        )

            # 2) Same-budget GRNN_periodic_blocked across all 4 strides
            for stride in t04.VALID_STRIDES:
                grid = f"grnn-{q}-s{stride}"
                self._create_run(
                    run_id=grid,
                    quadrant=q,
                    method=method,
                    network="GRNN",
                    seed=2026,
                    stride=stride,
                    bias_km=0.120 + q_offset_km[q] + 0.002 * log2_map[stride],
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
                        "run_id": grid,
                    }
                )

            # 3) audio_ProtoKernelNet 4-component LOO ablations at 100% (s=1) and 12.5% (s=8)
            # Full audio_ProtoKernelNet has base=0.070 at s=1 and 0.070 + 3*0.005 = 0.085 at s=8 (deg = +15m).
            ablation_defs = (
                ("wo_bc_backbone", {"proto_bc_backbone": False}, 0.008, 0.019),      # +8m @100%, +19m @12.5% (excess +11m)
                ("wo_filter_mix", {"proto_filter_mix": False}, 0.003, 0.015),        # +3m @100%, +15m @12.5% (excess +12m)
                ("wo_rnc_loss", {"proto_rnc_loss": False}, 0.005, 0.014),            # +5m @100%, +14m @12.5% (excess +9m)
                ("wo_local_residual", {"proto_local_residual": False}, 0.004, 0.011),  # +4m @100%, +11m @12.5% (excess +7m)
            )
            for var_name, ovr, pen_s1, pen_s8 in ablation_defs:
                for stride, pen_km in ((1, pen_s1), (8, pen_s8)):
                    k_halv = log2_map[stride]
                    for s in seeds:
                        slope_seed_adj = 0.001 * (s - 2027) * k_halv
                        arid = f"ab-{q}-{var_name}-s{stride}-seed{s}"
                        self._create_run(
                            run_id=arid,
                            quadrant=q,
                            method=method,
                            network="audio_ProtoKernelNet",
                            seed=s,
                            stride=stride,
                            batch_size=64,
                            bias_km=0.070 + q_offset_km[q] + 0.005 * k_halv + pen_km + seed_shift_km[s] + slope_seed_adj,
                            training_overrides=ovr,
                        )
                        slots.append(
                            {
                                "quadrant": q,
                                "method": method,
                                "network": "audio_ProtoKernelNet",
                                "variant": var_name,
                                "seed": s,
                                "stride": stride,
                                "run_id": arid,
                            }
                        )

            # 4) Controlled batch_size=16 sensitivity runs at 25% (s=4) and 12.5% (s=8)
            bs16_shifts = (
                ("complex_FreqResNet", 0.095, 0.004, 0.002),       # +2m worse with noisy bs=16
                ("complex_FreqConformer_LD", 0.075, 0.028, -0.018),  # -18m better when step starvation relieved
                ("audio_ProtoKernelNet", 0.070, 0.005, -0.003),    # -3m slight gain with bs=16
            )
            for net, base_km, halving_km, bs16_delta_km in bs16_shifts:
                for stride in (4, 8):
                    k_halv = log2_map[stride]
                    for s in seeds:
                        slope_seed_adj = 0.001 * (s - 2027) * k_halv if net == "audio_ProtoKernelNet" else 0.0
                        far_extra = 0.012 if net == "complex_FreqResNet" else 0.0
                        brid = f"bs16-{q}-{net}-s{stride}-seed{s}"
                        self._create_run(
                            run_id=brid,
                            quadrant=q,
                            method=method,
                            network=net,
                            seed=s,
                            stride=stride,
                            batch_size=16,
                            bias_km=(
                                base_km
                                + q_offset_km[q]
                                + halving_km * k_halv
                                + bs16_delta_km
                                + seed_shift_km[s]
                                + slope_seed_adj
                            ),
                            far_extra_km=far_extra,
                        )
                        slots.append(
                            {
                                "quadrant": q,
                                "method": method,
                                "network": net,
                                "variant": net,
                                "seed": s,
                                "stride": stride,
                                "batch_size": 16,
                                "group": "batch_sensitivity",
                                "run_id": brid,
                            }
                        )

        ledger_path = self.root / "topic04_ledger.json"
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
        rc = t04.main(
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
        for fname in t04.ALL_OUTPUT_FILENAMES:
            self.assertTrue((out_dir / fname).is_file(), f"Missing expected output artifact {fname}")

        diag = json.loads((out_dir / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(diag["status"], "PASS")
        self.assertEqual(diag["errors"], [])
        self.assertEqual(diag["verified_slots"], len(slots))

        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

        # Verify no bs=16 or LOO ablation slots leaked into main_matrix
        for mm_row in summary["main_matrix"]["rows"]:
            self.assertNotIn(mm_row["variant"], t04.ABLATION_ONLY_VARIANTS)
            if mm_row["family"] == "neural":
                self.assertEqual(mm_row["batch_size"], 64)

        # Verify exact paired-seed multi-quadrant mean & ddof=1 SD on SCM_Q1_Q4 for audio_ProtoKernelNet @ 100%
        # Q1..Q4 offsets: 0, +20, -10, +10 m => average Q1..Q4 offset = +5.0 m!
        # Base = 70.0 m => SCM_Q1_Q4 per-seed values = 75.0 + (-3, 0, +6) = [72.0, 75.0, 81.0] m
        proto_scm_100 = next(
            r
            for r in summary["main_matrix"]["rows"]
            if r["scope"] == "SCM_Q1_Q4" and r["variant"] == "audio_ProtoKernelNet" and r["stride"] == 1
        )
        exp_scm_seeds_m = [72.0, 75.0, 81.0]
        self.assertAlmostEqual(
            proto_scm_100["metrics"]["mae"]["mean_m"],
            statistics.mean(exp_scm_seeds_m),
            places=9,
        )
        self.assertAlmostEqual(
            proto_scm_100["metrics"]["mae"]["sd_m"],
            statistics.stdev(exp_scm_seeds_m),
            places=9,
        )

        # Verify Near / Mid / Far MAE partitioning on Q1 complex_FreqResNet @ 100%:
        # Near & Mid have bias_km only (95 + (-3,0,6) -> mean 96.0 m), while Far has +12.0 m -> 108.0 m!
        resnet_q1_100 = next(
            r
            for r in summary["main_matrix"]["rows"]
            if r["scope"] == "Q1" and r["variant"] == "complex_FreqResNet" and r["stride"] == 1
        )
        self.assertAlmostEqual(resnet_q1_100["metrics"]["near_mae"]["mean_m"], 96.0, places=9)
        self.assertAlmostEqual(resnet_q1_100["metrics"]["mid_mae"]["mean_m"], 96.0, places=9)
        self.assertAlmostEqual(resnet_q1_100["metrics"]["far_mae"]["mean_m"], 108.0, places=9)

        # Verify exact degradation deltas & OLS log2(stride) slope on SCM_Q1_Q4 audio_ProtoKernelNet:
        # Per-seed slopes: base 5.0 m/halving + (-1, 0, +1) m/halving = [4.0, 5.0, 6.0] m/halving => mean=5.0, sd=1.0!
        # 12.5% vs 100% (3 halvings): [12.0, 15.0, 18.0] m => mean=15.0, sd=3.0!
        proto_deg = next(
            d
            for d in summary["main_matrix"]["degradation_summary"]
            if d["scope"] == "SCM_Q1_Q4" and d["variant"] == "audio_ProtoKernelNet"
        )
        self.assertAlmostEqual(proto_deg["delta_mae_25_vs_100"]["mean_m"], 10.0, places=9)
        self.assertAlmostEqual(proto_deg["delta_mae_25_vs_100"]["sd_m"], 2.0, places=9)
        self.assertAlmostEqual(proto_deg["delta_mae_12p5_vs_100"]["mean_m"], 15.0, places=9)
        self.assertAlmostEqual(proto_deg["delta_mae_12p5_vs_100"]["sd_m"], 3.0, places=9)
        self.assertAlmostEqual(proto_deg["mae_degradation_slope_per_halving"]["mean_m"], 5.0, places=9)
        self.assertAlmostEqual(proto_deg["mae_degradation_slope_per_halving"]["sd_m"], 1.0, places=9)

        # Verify LOO ablation paired effects on Q1_Q5 at 100% and 12.5%, plus excess degradation!
        ab_rows = {
            (r["scope"], r["variant"], r["stride"]): r
            for r in summary["proto_ablation"]["rows"]
        }
        self.assertAlmostEqual(ab_rows[("Q1_Q5", "wo_bc_backbone", 1)]["delta_mae_vs_full"]["mean_m"], 8.0, places=9)
        self.assertAlmostEqual(ab_rows[("Q1_Q5", "wo_bc_backbone", 8)]["delta_mae_vs_full"]["mean_m"], 19.0, places=9)
        self.assertAlmostEqual(
            ab_rows[("Q1_Q5", "wo_bc_backbone", 8)]["excess_degradation_mae_vs_full"]["mean_m"],
            11.0,
            places=9,
        )
        self.assertAlmostEqual(ab_rows[("Q1_Q5", "wo_filter_mix", 8)]["delta_mae_vs_full"]["mean_m"], 15.0, places=9)
        self.assertAlmostEqual(ab_rows[("Q1_Q5", "wo_rnc_loss", 8)]["delta_mae_vs_full"]["mean_m"], 14.0, places=9)
        self.assertAlmostEqual(
            ab_rows[("Q1_Q5", "wo_local_residual", 8)]["delta_mae_vs_full"]["mean_m"],
            11.0,
            places=9,
        )

        # Verify batch_sensitivity paired effects (bs=16 minus bs=64) and gradient step counts!
        bs_rows = {
            (r["scope"], r["variant"], r["stride"]): r
            for r in summary["batch_sensitivity"]["rows"]
        }
        self.assertAlmostEqual(
            bs_rows[("SCM_Q1_Q4", "complex_FreqConformer_LD", 8)]["delta_mae_bs16_minus_bs64"]["mean_m"],
            -18.0,
            places=9,
        )
        self.assertAlmostEqual(
            bs_rows[("SCM_Q1_Q4", "complex_FreqResNet", 8)]["delta_mae_bs16_minus_bs64"]["mean_m"],
            2.0,
            places=9,
        )
        self.assertAlmostEqual(
            bs_rows[("Q1_Q5", "audio_ProtoKernelNet", 8)]["delta_mae_bs16_minus_bs64"]["mean_m"],
            -3.0,
            places=9,
        )
        # Step counts at stride=8: Q1 (81 windows -> 2 vs 5 due to drop_last singleton), Q4 (61 windows -> 1 vs 4)
        self.assertEqual(bs_rows[("Q1", "audio_ProtoKernelNet", 8)]["steps_per_epoch_bs64"], 2)
        self.assertEqual(bs_rows[("Q1", "audio_ProtoKernelNet", 8)]["steps_per_epoch_bs16"], 5)
        self.assertEqual(bs_rows[("Q4", "audio_ProtoKernelNet", 8)]["steps_per_epoch_bs64"], 1)
        self.assertEqual(bs_rows[("Q4", "audio_ProtoKernelNet", 8)]["steps_per_epoch_bs16"], 4)

    def test_rejects_tampered_test_window_indices_and_sample_count_mismatch(self) -> None:
        self._create_run(
            run_id="q1-anchor",
            quadrant="Q1",
            method="SCM",
            network="audio_ProtoKernelNet",
            seed=2026,
            index_shift=0,
        )
        self._create_run(
            run_id="q1-shifted",
            quadrant="Q1",
            method="SCM",
            network="audio_FilterMixNet",
            seed=2026,
            index_shift=1,
        )
        ledger_idx = self.root / "tampered_idx.json"
        self._write_json(
            ledger_idx,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "audio_ProtoKernelNet",
                        "seed": 2026,
                        "run_id": "q1-anchor",
                    },
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "audio_FilterMixNet",
                        "seed": 2026,
                        "run_id": "q1-shifted",
                    },
                ],
            },
        )
        out_idx = self.root / "tampered_idx_out"
        with self.assertRaisesRegex(ValueError, "source_segment_indices mismatch"):
            t04.summarize_topic04(ledger_idx, out_idx, project_root=self.root)
        diag_idx = json.loads((out_idx / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(diag_idx["status"], "FAIL")
        self.assertFalse((out_idx / "summary.json").exists())

        # Wrong test sample count (699 instead of 700 on Q1)
        self._create_run(
            run_id="q1-short-test",
            quadrant="Q1",
            method="SCM",
            network="audio_ProtoKernelNet",
            seed=2026,
            test_sample_limit=699,
        )
        ledger_test_cnt = self.root / "bad_test_cnt.json"
        self._write_json(
            ledger_test_cnt,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "audio_ProtoKernelNet",
                        "seed": 2026,
                        "run_id": "q1-short-test",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "Test sample count mismatch"):
            t04.summarize_topic04(ledger_test_cnt, self.root / "bad_test_cnt_out", project_root=self.root)

        # Wrong train sample count (80 instead of 81 on Q1 stride=8)
        self._create_run(
            run_id="q1-bad-train-cnt",
            quadrant="Q1",
            method="SCM",
            network="audio_ProtoKernelNet",
            seed=2026,
            stride=8,
            train_sample_override=80,
        )
        ledger_train_cnt = self.root / "bad_train_cnt.json"
        self._write_json(
            ledger_train_cnt,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "audio_ProtoKernelNet",
                        "seed": 2026,
                        "stride": 8,
                        "run_id": "q1-bad-train-cnt",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "train_sample_count=80 differs from expected 81"):
            t04.summarize_topic04(ledger_train_cnt, self.root / "bad_train_cnt_out", project_root=self.root)

    def test_rejects_bs16_disguised_as_main_matrix_bs64(self) -> None:
        # 1) Actual bs=16 run placed in ledger without batch_size=16 (attempting to enter bs=64 main matrix)
        self._create_run(
            run_id="spoof-bs16-as-main",
            quadrant="Q1",
            method="SCM",
            network="audio_ProtoKernelNet",
            seed=2026,
            stride=8,
            batch_size=16,
        )
        ledger_spoof = self.root / "spoof_bs16.json"
        self._write_json(
            ledger_spoof,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "audio_ProtoKernelNet",
                        "seed": 2026,
                        "stride": 8,
                        "run_id": "spoof-bs16-as-main",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "batch_size=16 differs from declared slot batch_size=64"):
            t04.summarize_topic04(ledger_spoof, self.root / "spoof_bs16_out", project_root=self.root)

        # 2) Tampered request.json claiming batch_size=64 while CLI command used --batch-size 16
        self._create_run(
            run_id="conflicting-bs-evidence",
            quadrant="Q1",
            method="SCM",
            network="audio_ProtoKernelNet",
            seed=2026,
            stride=8,
            batch_size=64,
            cmd_batch_size=16,
        )
        ledger_conflict = self.root / "conflict_bs.json"
        self._write_json(
            ledger_conflict,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "audio_ProtoKernelNet",
                        "seed": 2026,
                        "stride": 8,
                        "run_id": "conflicting-bs-evidence",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "Conflicting .* batch_size"):
            t04.summarize_topic04(ledger_conflict, self.root / "conflict_bs_out", project_root=self.root)

        # 3) Explicit ledger group="main_matrix" combined with batch_size=16
        ledger_explicit_bad = self.root / "explicit_bad_group.json"
        self._write_json(
            ledger_explicit_bad,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "audio_ProtoKernelNet",
                        "seed": 2026,
                        "stride": 8,
                        "batch_size": 16,
                        "group": "main_matrix",
                        "run_id": "spoof-bs16-as-main",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "batch_size=16 cannot be placed in group='main_matrix'"):
            t04.summarize_topic04(ledger_explicit_bad, self.root / "explicit_bad_out", project_root=self.root)

    def test_rejects_ablation_flag_mismatch_with_model_config_and_epoch_span(self) -> None:
        # 1) Full audio_ProtoKernelNet run claimed as wo_rnc_loss
        self._create_run(
            run_id="proto-full-run",
            quadrant="Q1",
            method="SCM",
            network="audio_ProtoKernelNet",
            seed=2026,
        )
        ledger_full_as_ab = self.root / "full_as_ab.json"
        self._write_json(
            ledger_full_as_ab,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "audio_ProtoKernelNet",
                        "variant": "wo_rnc_loss",
                        "seed": 2026,
                        "run_id": "proto-full-run",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "wo_rnc_loss"):
            t04.summarize_topic04(ledger_full_as_ab, self.root / "full_as_ab_out", project_root=self.root)

        # 2) model_config has use_bc_backbone=True while request.training has proto_bc_backbone=False
        self._create_run(
            run_id="proto-cfg-mismatch",
            quadrant="Q1",
            method="SCM",
            network="audio_ProtoKernelNet",
            seed=2026,
            training_overrides={"proto_bc_backbone": False},
            model_cfg_overrides={"use_bc_backbone": True},
        )
        ledger_cfg_mismatch = self.root / "cfg_mismatch.json"
        self._write_json(
            ledger_cfg_mismatch,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "audio_ProtoKernelNet",
                        "variant": "wo_bc_backbone",
                        "seed": 2026,
                        "run_id": "proto-cfg-mismatch",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "Conflicting .* use_bc_backbone"):
            t04.summarize_topic04(ledger_cfg_mismatch, self.root / "cfg_mismatch_out", project_root=self.root)

        # 3) Epoch span mismatch (start_epoch=51, end_epoch=100 -> span=50 != 100)
        self._create_run(
            run_id="proto-bad-span",
            quadrant="Q1",
            method="SCM",
            network="audio_ProtoKernelNet",
            seed=2026,
            start_epoch=51,
            end_epoch=100,
        )
        ledger_span = self.root / "bad_span.json"
        self._write_json(
            ledger_span,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "audio_ProtoKernelNet",
                        "seed": 2026,
                        "run_id": "proto-bad-span",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "epoch span mismatch"):
            t04.summarize_topic04(ledger_span, self.root / "bad_span_out", project_root=self.root)

    def test_stdlib_only_isolation_under_blocked_heavy_and_neural_imports(self) -> None:
        self._create_run(
            run_id="iso-proto-q1",
            quadrant="Q1",
            method="SCM",
            network="audio_ProtoKernelNet",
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
                        "network": "audio_ProtoKernelNet",
                        "seed": 2026,
                        "run_id": "iso-proto-q1",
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
            raise AssertionError(f'Forbidden import in topic04_audio_summary: {{fullname}}')
sys.meta_path.insert(0, BlockForbidden())
from scripts.remote_workflow.topic04_audio_summary import main
assert main(['--ledger', {str(ledger_p)!r}, '--output-dir', {str(out_p)!r}, '--project-root', {str(self.root)!r}]) == 0
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=t04.PROJECT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
