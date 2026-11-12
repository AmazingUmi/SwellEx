"""Unit tests for Topic 06 Bridge-Prototype SOTA presets and stdlib-only cross-topic auditor."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest

from scripts.network_training.catalog import (
    TOPIC06_NEURAL_MODELS,
    architecture_family,
    resolve_selection,
)
from scripts.remote_workflow import config, topic06_bridge_sota_summary as t06
from scripts.remote_workflow.config import subsampled_endpoint_count
from scripts.remote_workflow.metrics_contract import (
    PREDICTION_FIELDS,
    PredictionRow,
    compute_prediction_metrics,
)

PRESETS_DIR = Path(__file__).resolve().parents[1] / "presets"
TOPIC06_DIR = PRESETS_DIR / "small_sample_generalization/topic06_bridge_sota"
TOPIC05_MAIN_DIR = PRESETS_DIR / "small_sample_generalization/topic05_waveguide_proto/main_matrix"
FULL_PRESET = PRESETS_DIR / "full.toml"
REAL_TOPIC05_LEDGER = t06.PROJECT / "output/data/topic05-waveguide-proto-summary/ledger.json"

_QUADRANT_TEST_TEMPLATES: dict[str, list[tuple[int, float, float]]] = {}
for _q, _count in t06.CANONICAL_TEST_WINDOWS.items():
    _base_seg = 3603 if _q in {"Q1", "Q3", "Q5"} else 2001
    _rows: list[tuple[int, float, float]] = []
    for _i in range(_count):
        _true_km = 0.92 + 1.20 * (_i / (_count - 1))
        _rows.append((_base_seg + _i, 100.5 + float(_i), _true_km))
    _QUADRANT_TEST_TEMPLATES[_q] = _rows

_Q_PREFIX_IN_T05 = {
    "q1": "q1_s1_before",
    "q2": "q2_s1_after",
    "q3": "q3_mel64_w9_before",
    "q4": "q4_mel64_w9_after",
}
_FRAC_SUFFIX_IN_T05 = {
    "f100": "",
    "f050": "_sub50",
    "f025": "_sub25",
    "f012": "_sub12p5",
}


class Topic06PresetsContractTests(unittest.TestCase):
    def test_constants_and_part_specs_match_spec(self) -> None:
        self.assertEqual(t06.EXPECTED_TOPIC03_SLOTS, 509)
        self.assertEqual(t06.EXPECTED_TOPIC04_SLOTS, 450)
        self.assertEqual(t06.EXPECTED_TOPIC05_SLOTS, 285)
        self.assertEqual(t06.EXPECTED_TOPIC06_SLOTS, 270)
        self.assertEqual(t06.EXPECTED_TOTAL_SLOTS, 1514)
        for part_key in (
            "Part03_A1",
            "Part03_A2",
            "Part03_B",
            "Part04_A",
            "Part04_B",
            "Part04_C",
            "Part05_A1",
            "Part05_A2",
            "Part05_B",
            "Part05_C",
            "PartA1",
            "PartA2",
            "PartB",
            "PartC",
        ):
            self.assertIn(part_key, t06.PART_SPECS)

    def test_bproto_ablation_boolean_fields_accept_valid_and_reject_non_boolean(self) -> None:
        baseline = config.load_config(FULL_PRESET)
        bproto_keys = (
            "bproto_radial_clean",
            "bproto_striation_product",
            "bproto_hybrid_ld_readout",
            "bproto_batch_renorm",
        )
        for key in bproto_keys:
            self.assertNotIn(key, baseline["training"])

        for val in (True, False):
            candidate = copy.deepcopy(baseline)
            for key in bproto_keys:
                candidate["training"][key] = val
            snapshot = copy.deepcopy(candidate)
            self.assertEqual(config.validate_config(candidate), snapshot)

        for key in bproto_keys:
            for bad in ("false", "true", 0, 1, 0.0, None, [], {}):
                candidate = copy.deepcopy(baseline)
                candidate["training"][key] = bad
                with self.subTest(field=key, value=bad):
                    with self.assertRaisesRegex(ValueError, rf"training\.{key} must be boolean"):
                        config.validate_config(candidate)

    def test_all_216_topic06_presets_validate_and_match_origin_generation_payload_bytes(self) -> None:
        self.assertIn("complex_BridgeProtoNet", TOPIC06_NEURAL_MODELS)
        self.assertTrue((TOPIC06_DIR / "README.md").is_file())

        all_tomls = sorted(p for p in TOPIC06_DIR.rglob("*.toml") if not p.name.startswith("._"))
        self.assertEqual(len(all_tomls), 216)

        main_bs64 = sorted(p for p in (TOPIC06_DIR / "main_bs64").glob("*.toml") if not p.name.startswith("._"))
        main_bs16 = sorted(p for p in (TOPIC06_DIR / "main_bs16").glob("*.toml") if not p.name.startswith("._"))
        renorm_fac = sorted(
            p for p in (TOPIC06_DIR / "renorm_factorial").glob("*.toml") if not p.name.startswith("._")
        )
        self.assertEqual(len(main_bs64), 48)
        self.assertEqual(len(main_bs16), 48)
        self.assertEqual(len(renorm_fac), 24)

        ablation_flags = {
            "wo_radial_clean": "bproto_radial_clean",
            "wo_striation_product": "bproto_striation_product",
            "wo_hybrid_ld": "bproto_hybrid_ld_readout",
            "wo_batch_renorm": "bproto_batch_renorm",
        }
        for ab_dir_name in ablation_flags:
            ab_paths = sorted(
                p for p in (TOPIC06_DIR / "ablation_loo" / ab_dir_name).glob("*.toml") if not p.name.startswith("._")
            )
            self.assertEqual(len(ab_paths), 24, f"Expected 24 TOMLs in ablation_loo/{ab_dir_name}")

        total_slot_runs = 0
        bproto_keys = tuple(ablation_flags.values())
        for path in all_tomls:
            raw_toml = tomllib.loads(path.read_text(encoding="utf-8"))
            self.assertIn("training", raw_toml)
            for k in bproto_keys:
                self.assertIn(k, raw_toml["training"], f"Missing explicit {k} in {path}")
                self.assertIsInstance(raw_toml["training"][k], bool)

            stem_parts = path.stem.split("_")
            self.assertEqual(len(stem_parts), 3, f"Unexpected filename stem in {path}")
            q_tag, f_tag, s_tag = stem_parts
            origin_name = f"{_Q_PREFIX_IN_T05[q_tag]}{_FRAC_SUFFIX_IN_T05[f_tag]}_{s_tag}.toml"
            origin_path = TOPIC05_MAIN_DIR / origin_name
            self.assertTrue(origin_path.is_file(), f"Missing origin preset for {path}: {origin_path}")

            rel = path.relative_to(TOPIC06_DIR)
            with self.subTest(preset=str(rel)):
                cfg = config.load_config(path)
                origin_cfg = config.load_config(origin_path)

                expected_methods = ["RBD", "SCM"] if q_tag == "q1" else ["SCM"]
                self.assertEqual(cfg["experiment"]["methods"], expected_methods)
                self.assertEqual(cfg["experiment"]["networks"], ["complex_BridgeProtoNet"])
                total_slot_runs += len(expected_methods)

                self.assertEqual(cfg["training"]["epochs"], 100)
                self.assertEqual(cfg["training"]["predict_batch_size"], 64)
                self.assertEqual(cfg["training"]["lr"], 3e-4)
                self.assertEqual(cfg["training"]["val_split_mode"], "periodic_blocked")
                self.assertEqual(
                    config.train_subsample_stride(cfg),
                    config.train_subsample_stride(origin_cfg),
                )

                top_group = rel.parts[0]
                if top_group == "main_bs64":
                    self.assertEqual(cfg["training"]["batch_size"], 64)
                    for k in bproto_keys:
                        self.assertIs(cfg["training"][k], True)
                elif top_group == "main_bs16":
                    self.assertEqual(cfg["training"]["batch_size"], 16)
                    for k in bproto_keys:
                        self.assertIs(cfg["training"][k], True)
                elif top_group == "ablation_loo":
                    ab_name = rel.parts[1]
                    target_flag = ablation_flags[ab_name]
                    self.assertEqual(cfg["training"]["batch_size"], 64)
                    self.assertIn(f_tag, {"f100", "f012"})
                    self.assertIs(cfg["training"][target_flag], False)
                    for other_flag in set(bproto_keys) - {target_flag}:
                        self.assertIs(cfg["training"][other_flag], True)
                elif top_group == "renorm_factorial":
                    self.assertEqual(cfg["training"]["batch_size"], 16)
                    self.assertIn(f_tag, {"f025", "f012"})
                    self.assertIs(cfg["training"]["bproto_batch_renorm"], False)
                    for other_flag in set(bproto_keys) - {"bproto_batch_renorm"}:
                        self.assertIs(cfg["training"][other_flag], True)
                else:
                    self.fail(f"Unexpected directory group: {top_group}")

                for methods in (None, ("SCM",), ("RBD",), ("RBD", "SCM")):
                    t06_bytes = json.dumps(
                        config.generation_payload(cfg, methods=methods),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                    origin_bytes = json.dumps(
                        config.generation_payload(origin_cfg, methods=methods),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                    self.assertEqual(t06_bytes, origin_bytes)

        self.assertEqual(total_slot_runs, 270)


class Topic06BridgeSotaSummaryTests(unittest.TestCase):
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
        for true_km, res_km in ((0.95, 0.08), (1.05, 0.10)):
            rows.append(
                PredictionRow(
                    sample=idx,
                    source_index=100 + idx,
                    time_s=float(idx),
                    predicted_km=true_km + res_km,
                    true_km=true_km,
                )
            )
            idx += 1
        for true_km, res_km in ((1.30, -0.02), (1.50, 0.02)):
            rows.append(
                PredictionRow(
                    sample=idx,
                    source_index=100 + idx,
                    time_s=float(idx),
                    predicted_km=true_km + res_km,
                    true_km=true_km,
                )
            )
            idx += 1
        for true_km, res_km in ((1.80, -0.15), (2.00, -0.09)):
            rows.append(
                PredictionRow(
                    sample=idx,
                    source_index=100 + idx,
                    time_s=float(idx),
                    predicted_km=true_km + res_km,
                    true_km=true_km,
                )
            )
            idx += 1

        zm = t06.compute_zone_metrics(rows)
        self.assertEqual((zm["near_samples"], zm["mid_samples"], zm["far_samples"]), (2, 2, 2))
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
            if true_km < t06.NEAR_UPPER_KM:
                z_add = near_extra_km
            elif true_km >= t06.FAR_LOWER_KM:
                z_add = far_extra_km
            offset = bias_km + z_add + spread_km * (-1.0 if sample_idx % 2 else 1.0)
            pred_km = true_km + offset
            abs_err = abs(pred_km - true_km)
            lines.append(
                f"{sample_idx},{seg_idx + index_shift},{time_s:.6f},{pred_km:.9f},{true_km:.9f},{abs_err:.9f}"
            )
        raw_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        csv_path.write_bytes(raw_bytes)
        rows = t06.parse_prediction_bytes(raw_bytes, source=csv_path)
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

        base_train = t06.CANONICAL_BASE_TRAIN_WINDOWS[quadrant]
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
        if network == "complex_BridgeProtoNet":
            train_cfg["bproto_radial_clean"] = True
            train_cfg["bproto_striation_product"] = True
            train_cfg["bproto_hybrid_ld_readout"] = True
            train_cfg["bproto_batch_renorm"] = True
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
            if network == "complex_BridgeProtoNet":
                model_cfg["use_radial_clean"] = bool(train_cfg.get("bproto_radial_clean", True))
                model_cfg["use_striation_product"] = bool(train_cfg.get("bproto_striation_product", True))
                model_cfg["use_hybrid_ld_readout"] = bool(train_cfg.get("bproto_hybrid_ld_readout", True))
                model_cfg["use_batch_renorm"] = bool(train_cfg.get("bproto_batch_renorm", True))
            elif network == "complex_ConformerProtoNet":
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

            if network == "complex_BridgeProtoNet":
                default_pc = 171200 if method == "SCM" else 170960
            elif network == "complex_ConformerProtoNet":
                default_pc = 174600 if method == "SCM" else 174360
            else:
                default_pc = 120834 if method == "SCM" else 120594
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
                if not train_cfg.get("bproto_radial_clean", True):
                    cmd_argv.append("--no-bproto-radial-clean")
                if not train_cfg.get("bproto_striation_product", True):
                    cmd_argv.append("--no-bproto-striation-product")
                if not train_cfg.get("bproto_hybrid_ld_readout", True):
                    cmd_argv.append("--no-bproto-hybrid-ld-readout")
                if not train_cfg.get("bproto_batch_renorm", True):
                    cmd_argv.append("--no-bproto-batch-renorm")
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
        cfg_sha = t06.sha256_bytes(json.dumps(req_config, sort_keys=True).encode("utf-8"))
        inv = [{"path": "scripts/remote_workflow/config.py", "size": 100, "sha256": source_fill_char * 64}]
        src_sha = t06.sha256_bytes(json.dumps(inv, sort_keys=True, separators=(",", ":")).encode("utf-8"))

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
        self._write_json(run_dir / "resolved_config.json", {"config": req_config})
        self._write_json(
            run_dir / "dataset_manifest.json",
            {
                "pack": "base_pack",
                "split_mode": "periodic_blocked",
                "train_windows": len(t_indices),
                "test_windows": t06.CANONICAL_TEST_WINDOWS[quadrant] if test_sample_limit is None else test_sample_limit,
            },
        )
        self._write_json(
            run_dir / "reports/metrics.json",
            {"status": status, "metrics": [metric_row]},
        )
        return run_dir, src_sha

    def test_full_cross_topic_matrix_270_topic06_slots_loo_and_renorm_factorial(self) -> None:
        slots: list[dict[str, object]] = []
        seeds = (2026, 2027, 2028)
        seed_shift_km = {2026: -0.003, 2027: 0.000, 2028: 0.006}
        q_offset_km = {"Q1": 0.000, "Q2": 0.015, "Q3": -0.010, "Q4": 0.010, "Q5": 0.005}
        log2_map = {1: 0, 2: 1, 4: 2, 8: 3}

        t06_expected_sha: str | None = None

        for q in t06.QUADRANTS:
            method = "RBD" if q == "Q5" else "SCM"

            # 1) Historical Topic 03 baselines
            for net, base_km, slope_km, fill_ch in (
                ("complex_FreqResNet", 0.092, 0.005, "1"),
                ("complex_FreqConformer_LD", 0.084, 0.018, "2"),
            ):
                for stride in t06.VALID_STRIDES:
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

            for stride in t06.VALID_STRIDES:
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

            # 2) Bridge A across {1, 2, 4, 8} at bs=64 and {4, 8} at bs=16
            for stride in t06.VALID_STRIDES:
                for s in seeds:
                    rid = f"ba-bs64-{q}-s{stride}-seed{s}"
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
                        source_fill_char="5" if stride in {2, 4} else "4",
                    )
                    slots.append(
                        {
                            "quadrant": q,
                            "method": method,
                            "network": "audio_ProtoKernelNet",
                            "variant": "wo_bc_backbone",
                            "seed": s,
                            "stride": stride,
                            "batch_size": 64,
                            "run_id": rid,
                        }
                    )

            for stride in (4, 8):
                ba_bs16_shift = 0.005 if stride == 8 else -0.002
                for s in seeds:
                    rid = f"ba-bs16-{q}-s{stride}-seed{s}"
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

            # 3) Topic 06: 270 formal slots (Part A1: 60, Part A2: 60, Part B: 120, Part C: 30)
            # 3a) Part A1: BProto_Full_bs64 across strides {1, 2, 4, 8}
            for stride in t06.VALID_STRIDES:
                for s in seeds:
                    rid = f"t06-bproto-bs64-{q}-s{stride}-seed{s}"
                    _, sha6 = self._create_run(
                        run_id=rid,
                        quadrant=q,
                        method=method,
                        network="complex_BridgeProtoNet",
                        seed=s,
                        stride=stride,
                        batch_size=64,
                        bias_km=0.060 + q_offset_km[q] + 0.003 * log2_map[stride] + seed_shift_km[s],
                        source_fill_char="6",
                    )
                    t06_expected_sha = sha6
                    slots.append(
                        {
                            "quadrant": q,
                            "method": method,
                            "network": "complex_BridgeProtoNet",
                            "variant": "BProto_Full_bs64",
                            "part": "PartA1",
                            "seed": s,
                            "stride": stride,
                            "batch_size": 64,
                            "run_id": rid,
                        }
                    )

            # 3b) Part A2: BProto_Full_bs16 across strides {1, 2, 4, 8}
            # BatchRenorm unlocks gradient step gains: -0.004 km at s=8, -0.003 km at s=4
            for stride in t06.VALID_STRIDES:
                renorm_bs16_delta = -0.004 if stride == 8 else (-0.003 if stride == 4 else -0.001)
                for s in seeds:
                    rid = f"t06-bproto-bs16-{q}-s{stride}-seed{s}"
                    self._create_run(
                        run_id=rid,
                        quadrant=q,
                        method=method,
                        network="complex_BridgeProtoNet",
                        seed=s,
                        stride=stride,
                        batch_size=16,
                        bias_km=0.060 + q_offset_km[q] + 0.003 * log2_map[stride] + renorm_bs16_delta + seed_shift_km[s],
                        source_fill_char="6",
                    )
                    slots.append(
                        {
                            "quadrant": q,
                            "method": method,
                            "network": "complex_BridgeProtoNet",
                            "variant": "BProto_Full_bs16",
                            "part": "PartA2",
                            "seed": s,
                            "stride": stride,
                            "batch_size": 16,
                            "run_id": rid,
                        }
                    )

            # 3c) Part B: 4 LOO ablations at bs=64 across strides {1, 8}
            loo_defs = (
                ("BProto_wo_radial_clean", "bproto_radial_clean", 0.007, 0.012, 169000),
                ("BProto_wo_striation_product", "bproto_striation_product", 0.009, 0.014, 132000),
                ("BProto_wo_hybrid_ld", "bproto_hybrid_ld_readout", 0.006, 0.001, 158000),
                ("BProto_wo_batch_renorm", "bproto_batch_renorm", 0.001, 0.003, 171200),
            )
            for var_name, cfg_flag, pen_100, pen_12p5, pc_scm in loo_defs:
                for stride in (1, 8):
                    pen = pen_100 if stride == 1 else pen_12p5
                    for s in seeds:
                        rid = f"t06-{var_name}-{q}-s{stride}-seed{s}"
                        self._create_run(
                            run_id=rid,
                            quadrant=q,
                            method=method,
                            network="complex_BridgeProtoNet",
                            seed=s,
                            stride=stride,
                            batch_size=64,
                            bias_km=0.060 + q_offset_km[q] + 0.003 * log2_map[stride] + pen + seed_shift_km[s],
                            training_overrides={cfg_flag: False},
                            source_fill_char="6",
                            parameter_count=pc_scm if method == "SCM" else pc_scm - 240,
                        )
                        slots.append(
                            {
                                "quadrant": q,
                                "method": method,
                                "network": "complex_BridgeProtoNet",
                                "variant": var_name,
                                "part": "PartB",
                                "seed": s,
                                "stride": stride,
                                "batch_size": 64,
                                "run_id": rid,
                            }
                        )

            # 3d) Part C: BProto_wo_batch_renorm_bs16 across strides {4, 8} at bs=16
            # At s=8: bs=64 wo_batch_renorm had pen_12p5 = +0.003; at bs=16 tail-batch noise adds +0.011 -> +0.014
            # Whereas Full (Renorm) at s=8 improved by -0.004 at bs=16 vs bs=64.
            # Exact interaction I at s=8: (-0.004) - (+0.011) = -0.015 km = -15.0 m!
            for stride in (4, 8):
                bn_bs16_extra = 0.014 if stride == 8 else 0.006
                for s in seeds:
                    rid = f"t06-worenorm-bs16-{q}-s{stride}-seed{s}"
                    self._create_run(
                        run_id=rid,
                        quadrant=q,
                        method=method,
                        network="complex_BridgeProtoNet",
                        seed=s,
                        stride=stride,
                        batch_size=16,
                        bias_km=0.060 + q_offset_km[q] + 0.003 * log2_map[stride] + bn_bs16_extra + seed_shift_km[s],
                        training_overrides={"bproto_batch_renorm": False},
                        source_fill_char="6",
                        parameter_count=171200 if method == "SCM" else 170960,
                    )
                    slots.append(
                        {
                            "quadrant": q,
                            "method": method,
                            "network": "complex_BridgeProtoNet",
                            "variant": "BProto_wo_batch_renorm_bs16",
                            "part": "PartC",
                            "seed": s,
                            "stride": stride,
                            "batch_size": 16,
                            "run_id": rid,
                        }
                    )

        assert t06_expected_sha is not None
        ledger_path = self.root / "topic06_ledger.json"
        self._write_json(
            ledger_path,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "expected_slots": len(slots),
                "topic06_source_sha256": t06_expected_sha,
                "slots": slots,
            },
        )
        out_dir = self.root / "summary_out"
        rc = t06.main(
            [
                "--ledger",
                str(ledger_path),
                "--output-dir",
                str(out_dir),
                "--project-root",
                str(self.root),
                "--require-topic06-single-source-sha256",
            ]
        )
        self.assertEqual(rc, 0)

        for fname in t06.CORE_OUTPUT_FILENAMES:
            self.assertTrue((out_dir / fname).is_file(), f"Missing core output artifact: {fname}")

        with self.assertRaises(FileExistsError):
            t06.summarize_topic06(ledger_path, out_dir, project_root=self.root)

        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        diag = json.loads((out_dir / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(diag["status"], "PASS")
        self.assertEqual(diag["verified_slots"], len(slots))

        src_audit = summary["source_sha256_audit"]
        self.assertEqual(src_audit["topic_slot_counts"]["topic06"], 270)
        self.assertEqual(src_audit["part_slot_counts"]["PartA1"], 60)
        self.assertEqual(src_audit["part_slot_counts"]["PartA2"], 60)
        self.assertEqual(src_audit["part_slot_counts"]["PartB"], 120)
        self.assertEqual(src_audit["part_slot_counts"]["PartC"], 30)
        self.assertTrue(src_audit["topic06_single_source_verified"])
        self.assertEqual(src_audit["topic06_observed_source_sha256"], t06_expected_sha)

        bproto_cap = summary["parameter_counts"]["bproto_capacity_bounds"]
        self.assertTrue(bproto_cap["SCM"]["within_upper_bound"])
        self.assertTrue(bproto_cap["RBD"]["within_upper_bound"])

        # Slot metrics CSV check
        with (out_dir / "slot_metrics.csv").open("r", encoding="utf-8", newline="") as f:
            slot_csv_rows = list(csv.DictReader(f))
        self.assertEqual(len(slot_csv_rows), len(slots))

        # Main matrix curves & leaderboard check
        mm_curves = {r["curve_id"] for r in summary["main_matrix"]["rows"]}
        self.assertIn("BProto_Full_bs64", mm_curves)
        self.assertIn("BProto_Full_bs16", mm_curves)
        self.assertIn("Bridge_A_bs64", mm_curves)
        self.assertIn("Bridge_A_bs16", mm_curves)
        for loo_var in t06.BPROTO_ABLATION_ONLY_VARIANTS:
            self.assertNotIn(loo_var, mm_curves)

        lb_rows = summary["main_matrix"]["single_subject_leaderboard"]
        self.assertEqual(len(lb_rows), 28)  # 7 scopes * 4 strides
        lb_scm_s8 = next(r for r in lb_rows if r["scope"] == "SCM_Q1_Q4" and r["stride"] == 8)
        self.assertEqual(lb_scm_s8["overall_champion_curve"], "BProto_Full_bs16")
        self.assertEqual(lb_scm_s8["bs64_champion_curve"], "BProto_Full_bs64")

        # BProto LOO ablation + Bridge A anchor: 7 scopes * 2 strides * 6 specs = 84 rows
        self.assertEqual(len(summary["bproto_ablation"]["rows"]), 84)
        ab_rad_8 = next(
            r
            for r in summary["bproto_ablation"]["rows"]
            if r["scope"] == "SCM_Q1_Q4" and r["variant"] == "bproto_wo_radial_clean" and r["stride"] == 8
        )
        # pen_100 = 7.0 m, pen_12p5 = 12.0 m -> excess degradation = +5.0 m
        self.assertAlmostEqual(ab_rad_8["delta_mae_vs_full"]["mean_m"], 12.0, places=6)
        self.assertAlmostEqual(ab_rad_8["excess_degradation_mae_vs_full"]["mean_m"], 5.0, places=6)

        # Renorm 2x2 factorial at 12.5% (stride=8)
        self.assertTrue(summary["renorm_factorial"]["complete_2x2_present"])
        fac_scm_8 = next(
            r for r in summary["renorm_factorial"]["rows"] if r["scope"] == "SCM_Q1_Q4" and r["stride"] == 8
        )
        self.assertTrue(fac_scm_8["complete_2x2"])
        self.assertAlmostEqual(fac_scm_8["delta_mae_renorm_bs16_minus_bs64"]["mean_m"], -4.0, places=6)
        self.assertAlmostEqual(fac_scm_8["delta_mae_batchnorm_bs16_minus_bs64"]["mean_m"], 11.0, places=6)
        self.assertAlmostEqual(fac_scm_8["interaction_I_mae"]["mean_m"], -15.0, places=6)

    def test_rejects_bproto_flag_mismatches_capacity_overflow_and_illegal_bs16_loo(self) -> None:
        # 1) Full complex_BridgeProtoNet run claimed as bproto_wo_radial_clean
        self._create_run(
            run_id="bproto-full-run",
            quadrant="Q1",
            method="SCM",
            network="complex_BridgeProtoNet",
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
                        "network": "complex_BridgeProtoNet",
                        "variant": "bproto_wo_radial_clean",
                        "seed": 2026,
                        "run_id": "bproto-full-run",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "bproto_wo_radial_clean"):
            t06.summarize_topic06(ledger_full_as_loo, self.root / "out1", project_root=self.root)

        # 2) Capacity overflow (> 174,627 for SCM)
        self._create_run(
            run_id="bproto-over-cap",
            quadrant="Q1",
            method="SCM",
            network="complex_BridgeProtoNet",
            seed=2026,
            parameter_count=174628,
        )
        ledger_over_cap = self.root / "over_cap.json"
        self._write_json(
            ledger_over_cap,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_BridgeProtoNet",
                        "seed": 2026,
                        "run_id": "bproto-over-cap",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "exceeds capacity upper bound 174627"):
            t06.summarize_topic06(ledger_over_cap, self.root / "out2", project_root=self.root)

        # 3) Illegal bs=16 LOO variant (bproto_wo_radial_clean is only allowed at bs=64)
        ledger_illegal_bs16 = self.root / "illegal_bs16.json"
        self._write_json(
            ledger_illegal_bs16,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "slots": [
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_BridgeProtoNet",
                        "variant": "bproto_wo_radial_clean",
                        "batch_size": 16,
                        "seed": 2026,
                        "stride": 8,
                        "run_id": "bproto-full-run",
                    }
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "requires batch_size=64"):
            t06.summarize_topic06(ledger_illegal_bs16, self.root / "out3", project_root=self.root)

    def test_enforces_topic06_single_source_sha256_gate_and_allow_multiple_flag(self) -> None:
        self._create_run(
            run_id="t06-sha-a",
            quadrant="Q1",
            method="SCM",
            network="complex_BridgeProtoNet",
            seed=2026,
            source_fill_char="a",
        )
        self._create_run(
            run_id="t06-sha-b",
            quadrant="Q1",
            method="SCM",
            network="complex_BridgeProtoNet",
            seed=2027,
            source_fill_char="b",
        )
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
                        "network": "complex_BridgeProtoNet",
                        "seed": 2026,
                        "run_id": "t06-sha-a",
                    },
                    {
                        "quadrant": "Q1",
                        "method": "SCM",
                        "network": "complex_BridgeProtoNet",
                        "seed": 2027,
                        "run_id": "t06-sha-b",
                    },
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "Topic 06 single-source-SHA256 gate violated"):
            t06.summarize_topic06(ledger_mixed, self.root / "out_mixed_fail", project_root=self.root)

        # With --allow-multiple-topic06-sha, multi-SHA is permitted
        out_mixed_ok = self.root / "out_mixed_ok"
        rc = t06.main(
            [
                "--ledger",
                str(ledger_mixed),
                "--output-dir",
                str(out_mixed_ok),
                "--project-root",
                str(self.root),
                "--allow-multiple-topic06-sha",
            ]
        )
        self.assertEqual(rc, 0)
        summary_ok = json.loads((out_mixed_ok / "summary.json").read_text(encoding="utf-8"))
        self.assertFalse(summary_ok["source_sha256_audit"]["topic06_single_source_verified"])
        self.assertTrue(summary_ok["source_sha256_audit"]["allow_multiple_topic06_sha"])

    def test_stdlib_only_isolation_under_blocked_heavy_and_neural_imports(self) -> None:
        self._create_run(
            run_id="iso-bproto-q1",
            quadrant="Q1",
            method="SCM",
            network="complex_BridgeProtoNet",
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
                        "network": "complex_BridgeProtoNet",
                        "seed": 2026,
                        "run_id": "iso-bproto-q1",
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
            raise AssertionError(f'Forbidden import in topic06_bridge_sota_summary: {{fullname}}')
sys.meta_path.insert(0, BlockForbidden())
from scripts.remote_workflow.topic06_bridge_sota_summary import main
assert main(['--ledger', {str(ledger_p)!r}, '--output-dir', {str(out_p)!r}, '--project-root', {str(self.root)!r}]) == 0
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=t06.PROJECT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_real_topic05_1244_slot_ledger_on_disk_compatibility(self) -> None:
        if not REAL_TOPIC05_LEDGER.is_file():
            self.skipTest(f"Historical Topic 05 ledger not present at {REAL_TOPIC05_LEDGER}")
        out_real = self.root / "real_t05_compat"
        rc = t06.main(["--ledger", str(REAL_TOPIC05_LEDGER), "--output-dir", str(out_real)])
        self.assertEqual(rc, 0)
        diag = json.loads((out_real / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(diag["status"], "PASS")
        self.assertEqual(diag["verified_slots"], 1244)
        self.assertEqual(
            diag["source_sha256_audit"]["topic_slot_counts"],
            {"topic03": 509, "topic04": 450, "topic05": 285, "topic06": 0},
        )
        for fname in t06.CORE_OUTPUT_FILENAMES:
            self.assertTrue((out_real / fname).is_file(), f"Missing output file on real ledger: {fname}")


if __name__ == "__main__":
    unittest.main()
