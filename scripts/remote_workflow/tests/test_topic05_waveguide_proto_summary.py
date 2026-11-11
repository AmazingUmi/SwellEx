"""Unit tests for Topic 05 waveguide-prototype presets and stdlib-only cross-topic auditor."""
from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest

from scripts.network_training.catalog import (
    TOPIC05_NEURAL_MODELS,
    architecture_family,
    resolve_selection,
)
from scripts.remote_workflow import config, topic05_waveguide_proto_summary as t05
from scripts.remote_workflow.config import subsampled_endpoint_count
from scripts.remote_workflow.metrics_contract import (
    PREDICTION_FIELDS,
    PredictionRow,
    compute_prediction_metrics,
)

PRESETS_DIR = Path(__file__).resolve().parents[1] / "presets"
TOPIC05_DIR = PRESETS_DIR / "small_sample_generalization/topic05_waveguide_proto"
SSG_PROTOCOLS = PRESETS_DIR / "small_sample_generalization/protocols"
AB_PROTOCOLS = PRESETS_DIR / "academic_baselines/protocols"
FULL_PRESET = PRESETS_DIR / "full.toml"
REAL_TOPIC04_LEDGER = t05.PROJECT / "output/data/topic04-audio-20261110/ledger.json"

_QUADRANT_TEST_TEMPLATES: dict[str, list[tuple[int, float, float]]] = {}
for _q, _count in t05.CANONICAL_TEST_WINDOWS.items():
    _base_seg = 3603 if _q in {"Q1", "Q3", "Q5"} else 2001
    _rows: list[tuple[int, float, float]] = []
    for _i in range(_count):
        # Span 0.92 km .. 2.12 km smoothly across Near (<1.15), Mid (1.15-1.65), Far (>=1.65)
        _true_km = 0.92 + 1.20 * (_i / (_count - 1))
        _rows.append((_base_seg + _i, 100.5 + float(_i), _true_km))
    _QUADRANT_TEST_TEMPLATES[_q] = _rows


class Topic05PresetsContractTests(unittest.TestCase):
    def test_cproto_ablation_boolean_fields_accept_valid_and_reject_non_boolean(self) -> None:
        baseline = config.load_config(FULL_PRESET)
        cproto_keys = (
            "cproto_striation_branch",
            "cproto_contrast_calibration",
            "cproto_memory_rnc",
            "cproto_multiscale_tangent",
        )
        for key in cproto_keys:
            self.assertNotIn(key, baseline["training"])

        for val in (True, False):
            candidate = copy.deepcopy(baseline)
            for key in cproto_keys:
                candidate["training"][key] = val
            snapshot = copy.deepcopy(candidate)
            self.assertEqual(config.validate_config(candidate), snapshot)

        for key in cproto_keys:
            for bad in ("false", "true", 0, 1, 0.0, None, [], {}):
                candidate = copy.deepcopy(baseline)
                candidate["training"][key] = bad
                with self.subTest(field=key, value=bad):
                    with self.assertRaisesRegex(ValueError, rf"training\.{key} must be boolean"):
                        config.validate_config(candidate)

    def test_all_228_topic05_presets_validate_and_match_origin_generation_payload_bytes(self) -> None:
        self.assertIn("complex_ConformerProtoNet", TOPIC05_NEURAL_MODELS)
        self.assertTrue((TOPIC05_DIR / "README.md").is_file())

        all_tomls = sorted(p for p in TOPIC05_DIR.rglob("*.toml") if not p.name.startswith("._"))
        self.assertEqual(len(all_tomls), 228)

        # 1) bridge_a: bs64 (24) + bs16 (24) = 48
        ba_bs64 = sorted(p for p in (TOPIC05_DIR / "bridge_a/bs64").glob("*.toml") if not p.name.startswith("._"))
        ba_bs16 = sorted(p for p in (TOPIC05_DIR / "bridge_a/bs16").glob("*.toml") if not p.name.startswith("._"))
        self.assertEqual(len(ba_bs64), 24)
        self.assertEqual(sum(1 for p in ba_bs64 if "_sub50_" in p.name), 12)
        self.assertEqual(sum(1 for p in ba_bs64 if "_sub25_" in p.name), 12)
        self.assertEqual(len(ba_bs16), 24)
        self.assertEqual(sum(1 for p in ba_bs16 if "_sub25_" in p.name), 12)
        self.assertEqual(sum(1 for p in ba_bs16 if "_sub12p5_" in p.name), 12)

        # 2) main_matrix: 48 (12 100% + 36 sub{50,25,12p5})
        mm_paths = sorted(p for p in (TOPIC05_DIR / "main_matrix").glob("*.toml") if not p.name.startswith("._"))
        self.assertEqual(len(mm_paths), 48)
        self.assertEqual(sum(1 for p in mm_paths if "_sub" not in p.name), 12)
        self.assertEqual(sum(1 for p in mm_paths if "_sub" in p.name), 36)

        # 3) ablation_loo: 4 * 24 = 96
        ablation_flags = {
            "wo_striation": "cproto_striation_branch",
            "wo_contrast": "cproto_contrast_calibration",
            "wo_memrnc": "cproto_memory_rnc",
            "wo_mstangent": "cproto_multiscale_tangent",
        }
        for ab_dir_name in ablation_flags:
            ab_paths = sorted(
                p for p in (TOPIC05_DIR / "ablation_loo" / ab_dir_name).glob("*.toml") if not p.name.startswith("._")
            )
            self.assertEqual(len(ab_paths), 24, f"Expected 24 TOMLs in ablation_loo/{ab_dir_name}")
            self.assertEqual(sum(1 for p in ab_paths if "_sub" not in p.name), 12)
            self.assertEqual(sum(1 for p in ab_paths if "_sub12p5_" in p.name), 12)

        # 4) batch_factorial: full_bs16 (24) + wo_memrnc_bs16 (12) = 36
        bf_full = sorted(
            p for p in (TOPIC05_DIR / "batch_factorial/full_bs16").glob("*.toml") if not p.name.startswith("._")
        )
        bf_wo_mem = sorted(
            p for p in (TOPIC05_DIR / "batch_factorial/wo_memrnc_bs16").glob("*.toml") if not p.name.startswith("._")
        )
        self.assertEqual(len(bf_full), 24)
        self.assertEqual(sum(1 for p in bf_full if "_sub25_" in p.name), 12)
        self.assertEqual(sum(1 for p in bf_full if "_sub12p5_" in p.name), 12)
        self.assertEqual(len(bf_wo_mem), 12)
        self.assertEqual(sum(1 for p in bf_wo_mem if "_sub12p5_" in p.name), 12)

        for path in all_tomls:
            origin_dir = SSG_PROTOCOLS if "_sub" in path.name else AB_PROTOCOLS
            origin_path = origin_dir / path.name
            self.assertTrue(origin_path.is_file(), f"Missing origin preset for {path}: {origin_path}")
            rel = path.relative_to(TOPIC05_DIR)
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
                if top_group == "bridge_a":
                    sub_bs = rel.parts[1]
                    self.assertEqual(cfg["experiment"]["networks"], ["audio_ProtoKernelNet"])
                    self.assertIs(cfg["training"]["proto_bc_backbone"], False)
                    if sub_bs == "bs64":
                        self.assertEqual(cfg["training"]["batch_size"], 64)
                    elif sub_bs == "bs16":
                        self.assertEqual(cfg["training"]["batch_size"], 16)
                    else:
                        self.fail(f"Unexpected bridge_a subdir: {sub_bs}")
                elif top_group == "main_matrix":
                    self.assertEqual(cfg["experiment"]["networks"], ["complex_ConformerProtoNet"])
                    self.assertEqual(cfg["training"], origin_cfg["training"])
                    self.assertEqual(cfg["training"]["batch_size"], 64)
                    for flag in ablation_flags.values():
                        self.assertNotIn(flag, cfg["training"])
                elif top_group == "ablation_loo":
                    ab_name = rel.parts[1]
                    target_flag = ablation_flags[ab_name]
                    self.assertEqual(cfg["experiment"]["networks"], ["complex_ConformerProtoNet"])
                    self.assertEqual(cfg["training"]["batch_size"], 64)
                    self.assertIs(cfg["training"][target_flag], False)
                    for other_flag in set(ablation_flags.values()) - {target_flag}:
                        self.assertNotIn(other_flag, cfg["training"])
                elif top_group == "batch_factorial":
                    sub_bf = rel.parts[1]
                    self.assertEqual(cfg["experiment"]["networks"], ["complex_ConformerProtoNet"])
                    self.assertEqual(cfg["training"]["batch_size"], 16)
                    if sub_bf == "full_bs16":
                        expected_train = dict(origin_cfg["training"])
                        expected_train["batch_size"] = 16
                        self.assertEqual(cfg["training"], expected_train)
                    elif sub_bf == "wo_memrnc_bs16":
                        self.assertIs(cfg["training"]["cproto_memory_rnc"], False)
                        for other_flag in set(ablation_flags.values()) - {"cproto_memory_rnc"}:
                            self.assertNotIn(other_flag, cfg["training"])
                    else:
                        self.fail(f"Unexpected batch_factorial subdir: {sub_bf}")
                else:
                    self.fail(f"Unexpected directory group: {top_group}")

                for methods in (None, ("SCM",), ("RBD",), ("RBD", "SCM")):
                    t05_bytes = json.dumps(
                        config.generation_payload(cfg, methods=methods),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                    origin_bytes = json.dumps(
                        config.generation_payload(origin_cfg, methods=methods),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                    self.assertEqual(t05_bytes, origin_bytes)


class Topic05WaveguideProtoSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data_root = self.root / "output" / "data"
        self.data_root.mkdir(parents=True)

    def _write_json(self, path: Path, payload: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def test_zone_bias_and_debiased_rmse_orthogonal_decomposition(self) -> None:
        rows: list[PredictionRow] = []
        idx = 0
        # Near: residuals [+0.08, +0.10] -> bias = +0.09, debiased_rmse = 0.01
        for true_km, res_km in ((0.95, 0.08), (1.05, 0.10)):
            pred_km = true_km + res_km
            rows.append(
                PredictionRow(
                    sample=idx,
                    source_index=100 + idx,
                    time_s=float(idx),
                    predicted_km=pred_km,
                    true_km=true_km,
                )
            )
            idx += 1
        # Mid: residuals [-0.02, +0.02] -> bias = 0.00, debiased_rmse = 0.02
        for true_km, res_km in ((1.30, -0.02), (1.50, 0.02)):
            pred_km = true_km + res_km
            rows.append(
                PredictionRow(
                    sample=idx,
                    source_index=100 + idx,
                    time_s=float(idx),
                    predicted_km=pred_km,
                    true_km=true_km,
                )
            )
            idx += 1
        # Far: residuals [-0.15, -0.09] -> bias = -0.12, debiased_rmse = 0.03
        for true_km, res_km in ((1.80, -0.15), (2.00, -0.09)):
            pred_km = true_km + res_km
            rows.append(
                PredictionRow(
                    sample=idx,
                    source_index=100 + idx,
                    time_s=float(idx),
                    predicted_km=pred_km,
                    true_km=true_km,
                )
            )
            idx += 1

        zm = t05.compute_zone_metrics(rows)
        self.assertEqual((zm["near_samples"], zm["mid_samples"], zm["far_samples"]), (2, 2, 2))
        self.assertAlmostEqual(zm["near_bias_km"], 0.09, places=12)
        self.assertAlmostEqual(zm["near_abs_bias_km"], 0.09, places=12)
        self.assertAlmostEqual(zm["near_debiased_rmse_km"], 0.01, places=12)
        self.assertAlmostEqual(zm["mid_bias_km"], 0.0, places=12)
        self.assertAlmostEqual(zm["mid_debiased_rmse_km"], 0.02, places=12)
        self.assertAlmostEqual(zm["far_bias_km"], -0.12, places=12)
        self.assertAlmostEqual(zm["far_abs_bias_km"], 0.12, places=12)
        self.assertAlmostEqual(zm["far_debiased_rmse_km"], 0.03, places=12)

        for z in ("near", "mid", "far"):
            rmse = float(zm[f"{z}_rmse_km"])
            deb = float(zm[f"{z}_debiased_rmse_km"])
            bias = float(zm[f"{z}_bias_km"])
            share = float(zm[f"{z}_bias_energy_share"])
            self.assertAlmostEqual(rmse * rmse, deb * deb + bias * bias, places=12)
            self.assertAlmostEqual(share, (bias * bias) / max(rmse * rmse, 1e-12), places=12)

    def _make_predictions_csv(
        self,
        csv_path: Path,
        *,
        quadrant: str,
        bias_km: float,
        spread_km: float = 0.004,
        near_extra_km: float = 0.0,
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
            z_add = 0.0
            if true_km < t05.NEAR_UPPER_KM:
                z_add = near_extra_km
            elif true_km >= t05.FAR_LOWER_KM:
                z_add = far_extra_km
            offset = bias_km + z_add + spread_km * (-1.0 if sample_idx % 2 else 1.0)
            pred_km = true_km + offset
            abs_err = abs(pred_km - true_km)
            lines.append(
                f"{sample_idx},{seg_idx + index_shift},{time_s:.6f},{pred_km:.9f},{true_km:.9f},{abs_err:.9f}"
            )
        raw_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        csv_path.write_bytes(raw_bytes)
        rows = t05.parse_prediction_bytes(raw_bytes, source=csv_path)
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
        near_extra_km: float = 0.0,
        far_extra_km: float = 0.0,
        status: str = "PASS",
        index_shift: int = 0,
        test_sample_limit: int | None = None,
        train_sample_override: int | None = None,
        training_overrides: dict[str, object] | None = None,
        model_cfg_overrides: dict[str, object] | None = None,
        omit_negative_cli_flags: bool = False,
        source_fill_char: str = "a",
        parameter_count: int | None = None,
    ) -> tuple[Path, str]:
        run_dir = self.data_root / run_id
        sel = resolve_selection(method, network)
        model_name = sel["model"]
        family = architecture_family(network)

        model_dir = run_dir / "project/outputs/networks_results" / method / model_name
        pred_metrics = self._make_predictions_csv(
            model_dir / "test_outputs/synth_predictions_1111_120000.csv",
            quadrant=quadrant,
            bias_km=bias_km,
            spread_km=spread_km,
            near_extra_km=near_extra_km,
            far_extra_km=far_extra_km,
            index_shift=index_shift,
            sample_limit=test_sample_limit,
        )

        base_train = t05.CANONICAL_BASE_TRAIN_WINDOWS[quadrant]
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
            "val_split_mode": "periodic_blocked",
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
            if network == "complex_ConformerProtoNet":
                model_cfg["use_striation_branch"] = bool(train_cfg.get("cproto_striation_branch", True))
                model_cfg["use_contrast_calibration"] = bool(train_cfg.get("cproto_contrast_calibration", True))
                model_cfg["use_memory_rnc"] = bool(train_cfg.get("cproto_memory_rnc", True))
                model_cfg["use_multiscale_tangent"] = bool(train_cfg.get("cproto_multiscale_tangent", True))
            elif network == "audio_ProtoKernelNet":
                model_cfg["use_bc_backbone"] = bool(train_cfg.get("proto_bc_backbone", True))
                model_cfg["use_filter_mix"] = bool(train_cfg.get("proto_filter_mix", True))
                model_cfg["use_rnc_loss"] = bool(train_cfg.get("proto_rnc_loss", True))
                model_cfg["use_local_residual"] = bool(train_cfg.get("proto_local_residual", True))
            elif network == "complex_FreqConformer_LD":
                model_cfg["use_striation_branch"] = bool(train_cfg.get("conformer_striation_branch", True))
                model_cfg["use_contrast_calibration"] = bool(train_cfg.get("conformer_contrast_calibration", True))
                model_cfg["use_hybrid_readout"] = bool(train_cfg.get("conformer_hybrid_readout", True))
            if model_cfg_overrides:
                model_cfg.update(model_cfg_overrides)

            default_pc = (174600 if method == "SCM" else 174360) if network == "complex_ConformerProtoNet" else 73634
            eff_pc = default_pc if parameter_count is None else parameter_count
            self._write_json(
                model_dir / "train_outputs/synth_summary_1111_120000.json",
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
                    "parameter_count": eff_pc,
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
            if not omit_negative_cli_flags:
                if not train_cfg.get("proto_bc_backbone", True):
                    cmd_argv.append("--no-proto-bc-backbone")
                if not train_cfg.get("proto_filter_mix", True):
                    cmd_argv.append("--no-proto-filter-mix")
                if not train_cfg.get("proto_rnc_loss", True):
                    cmd_argv.append("--no-proto-rnc-loss")
                if not train_cfg.get("proto_local_residual", True):
                    cmd_argv.append("--no-proto-local-residual")
                if not train_cfg.get("cproto_striation_branch", True):
                    cmd_argv.append("--no-cproto-striation-branch")
                if not train_cfg.get("cproto_contrast_calibration", True):
                    cmd_argv.append("--no-cproto-contrast-calibration")
                if not train_cfg.get("cproto_memory_rnc", True):
                    cmd_argv.append("--no-cproto-memory-rnc")
                if not train_cfg.get("cproto_multiscale_tangent", True):
                    cmd_argv.append("--no-cproto-multiscale-tangent")
            self._write_json(
                run_dir / f"logs/train_{method}_{model_name}.command.json",
                {"argv": cmd_argv, "cwd": str(run_dir / "project"), "timeout_s": 7200},
            )
        elif family == "grnn":
            self._write_json(
                model_dir / "reference_outputs/synth_summary_1111_120000.json",
                {
                    "artifact_type": f"{method.lower()}_grnn_reference",
                    "method": method,
                    "model_name": model_name,
                    "reference_sample_count": len(t_indices),
                    "reference_subsample_stride": stride,
                    "spread": 0.4,
                    "sigma_source": "periodic_blocked_validation",
                    "val_split_mode": "periodic_blocked",
                    "train_sample_count": len(t_indices),
                    "val_sample_count": len(v_indices),
                    "train_indices": t_indices,
                    "val_indices": v_indices,
                },
            )
            self._write_json(
                model_dir / "reference_outputs/synth_sigma_search_1111_120000.json",
                [{"sigma": 0.4, "mae_km": 0.11, "rmse_km": 0.13, "mape_pct": 7.0}],
            )

        req_config = {
            "validation": {"seed": seed, "device": "cuda"},
            "training": train_cfg,
            "grnn": grnn_cfg,
        }
        cfg_sha = t05.sha256_bytes(json.dumps(req_config, sort_keys=True).encode("utf-8"))
        inv = [{"path": "scripts/remote_workflow/config.py", "size": 100, "sha256": source_fill_char * 64}]
        src_sha = t05.sha256_bytes(json.dumps(inv, sort_keys=True, separators=(",", ":")).encode("utf-8"))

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
        return run_dir, src_sha

    def test_full_cross_topic_matrix_2x2_factorial_bridge_a_loo_and_boundary_bias(self) -> None:
        slots: list[dict[str, object]] = []
        seeds = (2026, 2027, 2028)
        seed_shift_km = {2026: -0.003, 2027: 0.000, 2028: 0.006}
        q_offset_km = {"Q1": 0.000, "Q2": 0.015, "Q3": -0.010, "Q4": 0.010, "Q5": 0.005}
        log2_map = {1: 0, 2: 1, 4: 2, 8: 3}

        t05_expected_sha: str | None = None

        for q in t05.QUADRANTS:
            method = "RBD" if q == "Q5" else "SCM"

            # 1) Historical Topic 03 baselines (allowed multiple historical source_sha256s)
            for net, base_km, slope_km, fill_ch in (
                ("complex_FreqResNet", 0.092, 0.005, "1"),
                ("complex_FreqConformer_LD", 0.068, 0.025, "2"),
            ):
                for stride in t05.VALID_STRIDES:
                    for s in seeds:
                        rid = f"t03-{q}-{net}-s{stride}-seed{s}"
                        self._create_run(
                            run_id=rid,
                            quadrant=q,
                            method=method,
                            network=net,
                            seed=s,
                            stride=stride,
                            batch_size=64,
                            bias_km=base_km + q_offset_km[q] + slope_km * log2_map[stride] + seed_shift_km[s],
                            source_fill_char=fill_ch,
                        )
                        slots.append(
                            {
                                "quadrant": q,
                                "method": method,
                                "network": net,
                                "seed": s,
                                "stride": stride,
                                "run_id": rid,
                            }
                        )

            for stride in t05.VALID_STRIDES:
                grid = f"t03-grnn-{q}-s{stride}"
                self._create_run(
                    run_id=grid,
                    quadrant=q,
                    method=method,
                    network="GRNN",
                    seed=2026,
                    stride=stride,
                    bias_km=0.110 + q_offset_km[q] + 0.003 * log2_map[stride],
                    near_extra_km=0.025,
                    far_extra_km=-0.060,
                    source_fill_char="3",
                )
                slots.append(
                    {
                        "quadrant": q,
                        "method": method,
                        "network": "GRNN",
                        "variant": "GRNN_periodic_blocked",
                        "seed": 2026,
                        "stride": stride,
                        "run_id": grid,
                    }
                )

            # 2) Historical Topic 04 audio_ProtoKernelNet (4 strides bs=64 + bs=16 {4,8}) + Bridge A {1, 8} at bs=64
            for stride in t05.VALID_STRIDES:
                for s in seeds:
                    rid = f"t04-{q}-proto-s{stride}-seed{s}"
                    self._create_run(
                        run_id=rid,
                        quadrant=q,
                        method=method,
                        network="audio_ProtoKernelNet",
                        seed=s,
                        stride=stride,
                        batch_size=64,
                        bias_km=0.082 + q_offset_km[q] + 0.006 * log2_map[stride] + seed_shift_km[s],
                        source_fill_char="4",
                    )
                    slots.append(
                        {
                            "quadrant": q,
                            "method": method,
                            "network": "audio_ProtoKernelNet",
                            "seed": s,
                            "stride": stride,
                            "run_id": rid,
                        }
                    )

            for stride in (1, 8):
                for s in seeds:
                    rid = f"t04-{q}-nobc-s{stride}-seed{s}"
                    self._create_run(
                        run_id=rid,
                        quadrant=q,
                        method=method,
                        network="audio_ProtoKernelNet",
                        seed=s,
                        stride=stride,
                        batch_size=64,
                        bias_km=0.072 + q_offset_km[q] + 0.005 * log2_map[stride] + seed_shift_km[s],
                        training_overrides={"proto_bc_backbone": False},
                        source_fill_char="4",
                    )
                    slots.append(
                        {
                            "quadrant": q,
                            "method": method,
                            "network": "audio_ProtoKernelNet",
                            "variant": "wo_bc_backbone",
                            "group": "proto_ablation",
                            "seed": s,
                            "stride": stride,
                            "run_id": rid,
                        }
                    )

            # 3) Topic 05 runs — ALL must share single frozen source_sha256 (source_fill_char="5")
            # 3a) Bridge A completions: bs=64 {2, 4} and bs=16 {4, 8}
            for stride in (2, 4):
                for s in seeds:
                    rid = f"t05-ba-bs64-{q}-s{stride}-seed{s}"
                    _, sha5 = self._create_run(
                        run_id=rid,
                        quadrant=q,
                        method=method,
                        network="audio_ProtoKernelNet",
                        seed=s,
                        stride=stride,
                        batch_size=64,
                        bias_km=0.072 + q_offset_km[q] + 0.005 * log2_map[stride] + seed_shift_km[s],
                        training_overrides={"proto_bc_backbone": False},
                        source_fill_char="5",
                    )
                    t05_expected_sha = sha5
                    slots.append(
                        {
                            "quadrant": q,
                            "method": method,
                            "network": "audio_ProtoKernelNet",
                            "variant": "bridge_a",
                            "group": "bridge_a",
                            "seed": s,
                            "stride": stride,
                            "batch_size": 64,
                            "run_id": rid,
                        }
                    )

            for stride in (4, 8):
                # Bridge A degrades under bs=16 due to in-batch RnC collapse (+0.014 km at s=8, +0.006 km at s=4)
                ba_bs16_shift = 0.014 if stride == 8 else 0.006
                for s in seeds:
                    rid = f"t05-ba-bs16-{q}-s{stride}-seed{s}"
                    self._create_run(
                        run_id=rid,
                        quadrant=q,
                        method=method,
                        network="audio_ProtoKernelNet",
                        seed=s,
                        stride=stride,
                        batch_size=16,
                        bias_km=0.072 + q_offset_km[q] + 0.005 * log2_map[stride] + ba_bs16_shift + seed_shift_km[s],
                        training_overrides={"proto_bc_backbone": False},
                        source_fill_char="5",
                    )
                    slots.append(
                        {
                            "quadrant": q,
                            "method": method,
                            "network": "audio_ProtoKernelNet",
                            "variant": "wo_bc_backbone",
                            "group": "bridge_a",
                            "seed": s,
                            "stride": stride,
                            "batch_size": 16,
                            "run_id": rid,
                        }
                    )

            # 3b) complex_ConformerProtoNet Full across all 4 strides at bs=64
            # Base = 0.064 km, slope = 0.004 km/halving -> at s=8 (k=3), MAE = 0.076 + q_offset + seed_shift
            for stride in t05.VALID_STRIDES:
                for s in seeds:
                    rid = f"t05-cproto-full-{q}-s{stride}-seed{s}"
                    self._create_run(
                        run_id=rid,
                        quadrant=q,
                        method=method,
                        network="complex_ConformerProtoNet",
                        seed=s,
                        stride=stride,
                        batch_size=64,
                        bias_km=0.064 + q_offset_km[q] + 0.004 * log2_map[stride] + seed_shift_km[s],
                        source_fill_char="5",
                    )
                    slots.append(
                        {
                            "quadrant": q,
                            "method": method,
                            "network": "complex_ConformerProtoNet",
                            "seed": s,
                            "stride": stride,
                            "batch_size": 64,
                            "run_id": rid,
                        }
                    )

            # 3c) 4 LOO ablations on complex_ConformerProtoNet at {1, 8}, bs=64
            loo_defs = (
                ("cproto_wo_striation", "cproto_striation_branch", 0.008, 0.015, 0.0),
                ("cproto_wo_contrast", "cproto_contrast_calibration", 0.005, 0.011, 0.0),
                ("cproto_wo_memrnc", "cproto_memory_rnc", 0.003, 0.007, 0.0),
                # w/o MultiScaleTangent incurs extra boundary bias (+0.018 km at 12.5%)
                ("cproto_wo_mstangent", "cproto_multiscale_tangent", 0.004, 0.018, 0.0),
            )
            for var_name, cfg_flag, pen_100, pen_12p5, _ in loo_defs:
                for stride in (1, 8):
                    pen = pen_100 if stride == 1 else pen_12p5
                    for s in seeds:
                        rid = f"t05-{var_name}-{q}-s{stride}-seed{s}"
                        self._create_run(
                            run_id=rid,
                            quadrant=q,
                            method=method,
                            network="complex_ConformerProtoNet",
                            seed=s,
                            stride=stride,
                            batch_size=64,
                            bias_km=0.064 + q_offset_km[q] + 0.004 * log2_map[stride] + pen + seed_shift_km[s],
                            training_overrides={cfg_flag: False},
                            source_fill_char="5",
                            parameter_count=(
                                (169000 if method == "SCM" else 168760)
                                if var_name == "cproto_wo_mstangent"
                                else None
                            ),
                        )
                        slots.append(
                            {
                                "quadrant": q,
                                "method": method,
                                "network": "complex_ConformerProtoNet",
                                "variant": var_name,
                                "group": "cproto_ablation",
                                "seed": s,
                                "stride": stride,
                                "batch_size": 64,
                                "run_id": rid,
                            }
                        )

            # 3d) 2x2 Batch Factorial at bs=16:
            # - Full complex_ConformerProtoNet (MemRnC) IMPROVES by -0.009 km at s=8 (and -0.005 km at s=4)
            # - cproto_wo_memrnc (InBatch RnC) DEGRADES by +0.015 km vs its bs=64 counterpart at s=8!
            # Exact interaction at s=8: I = (-0.009) - (+0.015) = -0.024 km = -24.0 m!
            for stride in (4, 8):
                memrnc_bs16_delta = -0.009 if stride == 8 else -0.005
                for s in seeds:
                    seed_inter_jitter = 0.001 * (s - 2027) if stride == 8 else 0.0
                    rid = f"t05-cproto-bs16-{q}-s{stride}-seed{s}"
                    self._create_run(
                        run_id=rid,
                        quadrant=q,
                        method=method,
                        network="complex_ConformerProtoNet",
                        seed=s,
                        stride=stride,
                        batch_size=16,
                        bias_km=(
                            0.064
                            + q_offset_km[q]
                            + 0.004 * log2_map[stride]
                            + memrnc_bs16_delta
                            + seed_inter_jitter
                            + seed_shift_km[s]
                        ),
                        source_fill_char="5",
                    )
                    slots.append(
                        {
                            "quadrant": q,
                            "method": method,
                            "network": "complex_ConformerProtoNet",
                            "group": "batch_factorial",
                            "seed": s,
                            "stride": stride,
                            "batch_size": 16,
                            "run_id": rid,
                        }
                    )

            for s in seeds:
                rid = f"t05-womemrnc-bs16-{q}-s8-seed{s}"
                # At s=8, bs=64 cproto_wo_memrnc had pen_12p5 = +0.007; at bs=16 add +0.015 on top -> +0.022
                self._create_run(
                    run_id=rid,
                    quadrant=q,
                    method=method,
                    network="complex_ConformerProtoNet",
                    seed=s,
                    stride=8,
                    batch_size=16,
                    bias_km=0.064 + q_offset_km[q] + 0.004 * 3 + 0.007 + 0.015 + seed_shift_km[s],
                    training_overrides={"cproto_memory_rnc": False},
                    source_fill_char="5",
                )
                slots.append(
                    {
                        "quadrant": q,
                        "method": method,
                        "network": "complex_ConformerProtoNet",
                        "variant": "cproto_wo_memrnc",
                        "group": "batch_factorial",
                        "seed": s,
                        "stride": 8,
                        "batch_size": 16,
                        "run_id": rid,
                    }
                )

        assert t05_expected_sha is not None
        ledger_path = self.root / "topic05_ledger.json"
        self._write_json(
            ledger_path,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "expected_slots": len(slots),
                "topic05_source_sha256": t05_expected_sha,
                "slots": slots,
            },
        )
        out_dir = self.root / "summary_out"
        rc = t05.main(
            [
                "--ledger",
                str(ledger_path),
                "--output-dir",
                str(out_dir),
                "--project-root",
                str(self.root),
                "--require-topic05-single-source-sha256",
            ]
        )
        self.assertEqual(rc, 0)

        for fname in t05.ALL_OUTPUT_FILENAMES:
            self.assertTrue((out_dir / fname).is_file(), f"Missing output artifact: {fname}")

        # Refuses overwriting existing artifacts
        with self.assertRaises(FileExistsError):
            t05.summarize_topic05(ledger_path, out_dir, project_root=self.root)

        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        diag = json.loads((out_dir / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(diag["status"], "PASS")
        self.assertEqual(diag["verified_slots"], len(slots))

        # Source SHA256 audit check: 285 Topic 05 slots all sharing t05_expected_sha!
        src_audit = summary["source_sha256_audit"]
        self.assertEqual(src_audit["topic_slot_counts"]["topic05"], 285)
        self.assertTrue(src_audit["topic05_single_source_verified"])
        self.assertEqual(src_audit["topic05_observed_source_sha256"], t05_expected_sha)

        # Parameter parity check (< +/-2% of 174,627 SCM / 174,387 RBD)
        cproto_parity = summary["parameter_counts"]["cproto_1to1_parity"]
        self.assertTrue(cproto_parity["SCM"]["within_2pct_budget"])
        self.assertTrue(cproto_parity["RBD"]["within_2pct_budget"])

        # Main matrix isolation: includes complex_ConformerProtoNet & Bridge A (wo_bc_backbone), excludes LOO & bs=16
        mm_variants = {r["variant"] for r in summary["main_matrix"]["rows"]}
        self.assertIn("complex_ConformerProtoNet", mm_variants)
        self.assertIn("wo_bc_backbone", mm_variants)
        for loo_var in t05.CPROTO_ABLATION_ONLY_VARIANTS:
            self.assertNotIn(loo_var, mm_variants)
        for r in summary["main_matrix"]["rows"]:
            if r["family"] == "neural":
                self.assertEqual(r["batch_size"], 64)

        # Bridge A table: 7 scopes * 6 regimes = 42 rows
        self.assertEqual(len(summary["bridge_a"]["rows"]), 42)
        ba_scm_s4_bs64 = next(
            r
            for r in summary["bridge_a"]["rows"]
            if r["scope"] == "SCM_Q1_Q4" and r["stride"] == 4 and r["batch_size"] == 64
        )
        # Bridge A (base 72 + 2*5 = 82) vs ProtoKernel (base 82 + 2*6 = 94) -> -12.0 m
        self.assertAlmostEqual(ba_scm_s4_bs64["delta_mae_bridge_minus_proto"]["mean_m"], -12.0, places=6)
        # CProto Full (base 64 + 2*4 = 72) vs Bridge A (82) -> -10.0 m
        self.assertAlmostEqual(ba_scm_s4_bs64["delta_mae_cproto_minus_bridge"]["mean_m"], -10.0, places=6)

        # CProto LOO ablation: 7 scopes * 2 strides * 5 specs = 70 rows
        self.assertEqual(len(summary["cproto_ablation"]["rows"]), 70)
        ab_striation_8 = next(
            r
            for r in summary["cproto_ablation"]["rows"]
            if r["scope"] == "SCM_Q1_Q4" and r["variant"] == "cproto_wo_striation" and r["stride"] == 8
        )
        # pen_100 = 8.0 m, pen_12p5 = 15.0 m -> excess degradation ΔΔMAE = +7.0 m
        self.assertAlmostEqual(ab_striation_8["delta_mae_vs_full"]["mean_m"], 15.0, places=6)
        self.assertAlmostEqual(ab_striation_8["excess_degradation_mae_vs_full"]["mean_m"], 7.0, places=6)

        # Exact 2x2 Memory-RnC x Batch-Size Factorial at 12.5% (stride=8)
        self.assertTrue(summary["memory_rnc_factorial"]["complete_2x2_present"])
        self.assertEqual(len(summary["memory_rnc_factorial"]["rows"]), 7)
        fac_scm = next(r for r in summary["memory_rnc_factorial"]["rows"] if r["scope"] == "SCM_Q1_Q4")
        self.assertTrue(fac_scm["complete_2x2"])
        # MemRnC (bs=16 - bs=64): per-seed [-10.0, -9.0, -8.0] m -> mean = -9.0 m, sd = 1.0 m
        self.assertAlmostEqual(fac_scm["delta_mae_memrnc_bs16_minus_bs64"]["mean_m"], -9.0, places=6)
        self.assertAlmostEqual(fac_scm["delta_mae_memrnc_bs16_minus_bs64"]["sd_m"], 1.0, places=6)
        # InBatch (bs=16 - bs=64): +15.0 m across all seeds
        self.assertAlmostEqual(fac_scm["delta_mae_inbatch_bs16_minus_bs64"]["mean_m"], 15.0, places=6)
        # Interaction I = (-9.0) - (+15.0) = -24.0 m, sd = 1.0 m
        self.assertAlmostEqual(fac_scm["interaction_I_mae"]["mean_m"], -24.0, places=6)
        self.assertAlmostEqual(fac_scm["interaction_I_mae"]["sd_m"], 1.0, places=6)
        # Simple effects of MemRnC vs InBatch:
        # at bs=64: -7.0 m; at bs=16: -7.0 + (-24.0) = -31.0 m; main effect = 0.5*(-7 - 31) = -19.0 m
        self.assertAlmostEqual(fac_scm["effect_mae_memrnc_at_bs64"]["mean_m"], -7.0, places=6)
        self.assertAlmostEqual(fac_scm["effect_mae_memrnc_at_bs16"]["mean_m"], -31.0, places=6)
        self.assertAlmostEqual(fac_scm["main_effect_mae_memrnc"]["mean_m"], -19.0, places=6)

        # Verify CSV files parse cleanly and match JSON numbers
        with (out_dir / "memory_rnc_factorial.csv").open("r", encoding="utf-8", newline="") as f:
            fac_csv_rows = list(csv.DictReader(f))
        self.assertEqual(len(fac_csv_rows), 7)
        fac_csv_q1q5 = next(r for r in fac_csv_rows if r["scope"] == "Q1_Q5")
        self.assertAlmostEqual(float(fac_csv_q1q5["interaction_I_mae_m_mean"]), -24.0, places=6)

        # Boundary bias table check: Q1 stride=8 cproto_wo_mstangent has +18.0 m higher |Bias| than Full
        bb_full_q1 = next(
            r
            for r in summary["boundary_bias"]["rows"]
            if r["scope"] == "Q1" and r["variant"] == "complex_ConformerProtoNet" and r["stride"] == 8 and r["batch_size"] == 64
        )
        self.assertAlmostEqual(bb_full_q1["delta_abs_bias_vs_wo_mstangent"]["mean_m"], -18.0, places=6)
        # Algebraic orthogonality on Q1 GRNN slot
        bb_grnn_q1 = next(
            r
            for r in summary["boundary_bias"]["rows"]
            if r["scope"] == "Q1" and r["variant"] == "GRNN_periodic_blocked" and r["stride"] == 8
        )
        rmse_m = bb_grnn_q1["metrics"]["rmse"]["mean_m"]
        deb_m = bb_grnn_q1["metrics"]["debiased_rmse"]["mean_m"]
        bias_m = bb_grnn_q1["metrics"]["bias"]["mean_m"]
        self.assertAlmostEqual(rmse_m * rmse_m, deb_m * deb_m + bias_m * bias_m, places=5)

    def test_rejects_cproto_ablation_flag_mismatches_and_illegal_bs16_loo(self) -> None:
        # 1) Full complex_ConformerProtoNet run claimed as cproto_wo_memrnc
        self._create_run(
            run_id="cproto-full-run",
            quadrant="Q1",
            method="SCM",
            network="complex_ConformerProtoNet",
            seed=2026,
        )
        ledger_full_as_loo = self.root / "full_as_loo.json"
        self._write_json(
            ledger_full_as_loo,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_ConformerProtoNet",
                        "variant": "cproto_wo_memrnc",
                        "seed": 2026,
                        "run_id": "cproto-full-run",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "cproto_wo_memrnc"):
            t05.summarize_topic05(ledger_full_as_loo, self.root / "out1", project_root=self.root)

        # 2) model_config has use_striation_branch=True while request.training has cproto_striation_branch=False
        self._create_run(
            run_id="cproto-cfg-conflict",
            quadrant="Q1",
            method="SCM",
            network="complex_ConformerProtoNet",
            seed=2026,
            training_overrides={"cproto_striation_branch": False},
            model_cfg_overrides={"use_striation_branch": True},
        )
        ledger_cfg_conflict = self.root / "cfg_conflict.json"
        self._write_json(
            ledger_cfg_conflict,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_ConformerProtoNet",
                        "variant": "cproto_wo_striation",
                        "seed": 2026,
                        "run_id": "cproto-cfg-conflict",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "Conflicting .* use_striation_branch"):
            t05.summarize_topic05(ledger_cfg_conflict, self.root / "out2", project_root=self.root)

        # 3) Missing --no-cproto-multiscale-tangent CLI flag when request.training sets False
        self._create_run(
            run_id="cproto-missing-cli-flag",
            quadrant="Q1",
            method="SCM",
            network="complex_ConformerProtoNet",
            seed=2026,
            training_overrides={"cproto_multiscale_tangent": False},
            omit_negative_cli_flags=True,
        )
        ledger_cli_conflict = self.root / "cli_conflict.json"
        self._write_json(
            ledger_cli_conflict,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_ConformerProtoNet",
                        "variant": "cproto_wo_mstangent",
                        "seed": 2026,
                        "run_id": "cproto-missing-cli-flag",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "Conflicting .* use_multiscale_tangent"):
            t05.summarize_topic05(ledger_cli_conflict, self.root / "out3", project_root=self.root)

        # 4) Illegal bs=16 LOO variant (cproto_wo_striation is only allowed at bs=64)
        ledger_illegal_bs16 = self.root / "illegal_bs16_loo.json"
        self._write_json(
            ledger_illegal_bs16,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_ConformerProtoNet",
                        "variant": "cproto_wo_striation",
                        "batch_size": 16,
                        "seed": 2026,
                        "stride": 8,
                        "run_id": "cproto-full-run",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "requires batch_size=64"):
            t05.summarize_topic05(ledger_illegal_bs16, self.root / "out4", project_root=self.root)

    def test_enforces_topic05_single_source_sha256_gate(self) -> None:
        _, sha_a = self._create_run(
            run_id="t05-sha-a",
            quadrant="Q1",
            method="SCM",
            network="complex_ConformerProtoNet",
            seed=2026,
            source_fill_char="a",
        )
        self._create_run(
            run_id="t05-sha-b",
            quadrant="Q1",
            method="SCM",
            network="complex_ConformerProtoNet",
            seed=2027,
            source_fill_char="b",
        )
        # 1) Mixed source_sha256 across Topic 05 slots fails automatically
        ledger_mixed = self.root / "mixed_sha.json"
        self._write_json(
            ledger_mixed,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_ConformerProtoNet",
                        "seed": 2026,
                        "run_id": "t05-sha-a",
                    },
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_ConformerProtoNet",
                        "seed": 2027,
                        "run_id": "t05-sha-b",
                    },
                ],
            },
        )
        out_mixed = self.root / "out_mixed"
        with self.assertRaisesRegex(ValueError, "single-source-SHA256 gate violated"):
            t05.summarize_topic05(ledger_mixed, out_mixed, project_root=self.root)
        diag_mixed = json.loads((out_mixed / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(diag_mixed["status"], "FAIL")
        self.assertFalse((out_mixed / "summary.json").exists())

        # 2) Single source_sha256 that disagrees with pinned topic05_source_sha256 fails
        wrong_sha = "f" * 64
        self.assertNotEqual(sha_a, wrong_sha)
        ledger_pin_mismatch = self.root / "pin_mismatch.json"
        self._write_json(
            ledger_pin_mismatch,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "topic05_source_sha256": wrong_sha,
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_ConformerProtoNet",
                        "seed": 2026,
                        "run_id": "t05-sha-a",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "Topic 05 source_sha256 mismatch"):
            t05.summarize_topic05(ledger_pin_mismatch, self.root / "out_pin", project_root=self.root)

        # 3) --require-topic05-single-source-sha256 rejects ledger with 0 Topic 05 slots
        self._create_run(
            run_id="t04-only-slot",
            quadrant="Q1",
            method="SCM",
            network="audio_ProtoKernelNet",
            seed=2026,
            source_fill_char="c",
        )
        ledger_no_t05 = self.root / "no_t05.json"
        self._write_json(
            ledger_no_t05,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "audio_ProtoKernelNet",
                        "seed": 2026,
                        "run_id": "t04-only-slot",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "contains 0 Topic 05 slots"):
            t05.summarize_topic05(
                ledger_no_t05,
                self.root / "out_no_t05",
                project_root=self.root,
                require_topic05_single_source_sha256=True,
            )

    def test_stdlib_only_isolation_under_blocked_heavy_and_neural_imports(self) -> None:
        self._create_run(
            run_id="iso-cproto-q1",
            quadrant="Q1",
            method="SCM",
            network="complex_ConformerProtoNet",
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
                        "network": "complex_ConformerProtoNet",
                        "seed": 2026,
                        "run_id": "iso-cproto-q1",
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
            raise AssertionError(f'Forbidden import in topic05_waveguide_proto_summary: {{fullname}}')
sys.meta_path.insert(0, BlockForbidden())
from scripts.remote_workflow.topic05_waveguide_proto_summary import main
assert main(['--ledger', {str(ledger_p)!r}, '--output-dir', {str(out_p)!r}, '--project-root', {str(self.root)!r}]) == 0
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=t05.PROJECT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_rejects_tampered_test_indices_train_budget_and_bs16_spoofing(self) -> None:
        # 1) Test window index mismatch across models in Q1
        self._create_run(
            run_id="q1-anchor-cproto",
            quadrant="Q1",
            method="SCM",
            network="complex_ConformerProtoNet",
            seed=2026,
        )
        self._create_run(
            run_id="q1-shifted-bridge-a",
            quadrant="Q1",
            method="SCM",
            network="audio_ProtoKernelNet",
            seed=2026,
            training_overrides={"proto_bc_backbone": False},
            index_shift=1,
        )
        ledger_idx = self.root / "bad_idx.json"
        self._write_json(
            ledger_idx,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_ConformerProtoNet",
                        "seed": 2026,
                        "run_id": "q1-anchor-cproto",
                    },
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "audio_ProtoKernelNet",
                        "variant": "wo_bc_backbone",
                        "seed": 2026,
                        "run_id": "q1-shifted-bridge-a",
                    },
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "source_segment_indices mismatch"):
            t05.summarize_topic05(ledger_idx, self.root / "bad_idx_out", project_root=self.root)

        # 2) Train window budget mismatch (80 instead of 81 at Q1 stride=8)
        self._create_run(
            run_id="q1-bad-train-80",
            quadrant="Q1",
            method="SCM",
            network="complex_ConformerProtoNet",
            seed=2026,
            stride=8,
            train_sample_override=80,
        )
        ledger_budget = self.root / "bad_budget.json"
        self._write_json(
            ledger_budget,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_ConformerProtoNet",
                        "seed": 2026,
                        "stride": 8,
                        "run_id": "q1-bad-train-80",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "train_sample_count=80 differs from expected 81"):
            t05.summarize_topic05(ledger_budget, self.root / "bad_budget_out", project_root=self.root)

        # 3) bs=16 run disguised as default bs=64 main_matrix slot
        self._create_run(
            run_id="q1-spoof-bs16",
            quadrant="Q1",
            method="SCM",
            network="complex_ConformerProtoNet",
            seed=2026,
            stride=8,
            batch_size=16,
        )
        ledger_spoof = self.root / "bad_spoof.json"
        self._write_json(
            ledger_spoof,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_ConformerProtoNet",
                        "seed": 2026,
                        "stride": 8,
                        "run_id": "q1-spoof-bs16",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "batch_size=16 differs from declared slot batch_size=64"):
            t05.summarize_topic05(ledger_spoof, self.root / "bad_spoof_out", project_root=self.root)

    def test_real_topic04_959_slot_ledger_on_disk_compatibility(self) -> None:
        if not REAL_TOPIC04_LEDGER.is_file():
            self.skipTest(f"Historical Topic 04 ledger not present at {REAL_TOPIC04_LEDGER}")
        out_real = self.root / "real_t04_compat"
        rc = t05.main(["--ledger", str(REAL_TOPIC04_LEDGER), "--output-dir", str(out_real)])
        self.assertEqual(rc, 0)
        diag = json.loads((out_real / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(diag["status"], "PASS")
        self.assertEqual(diag["verified_slots"], 959)
        self.assertEqual(
            diag["source_sha256_audit"]["topic_slot_counts"],
            {"topic03": 509, "topic04": 450, "topic05": 0},
        )
        for fname in t05.ALL_OUTPUT_FILENAMES:
            self.assertTrue((out_real / fname).is_file(), f"Missing output file on real ledger: {fname}")


if __name__ == "__main__":
    unittest.main()
