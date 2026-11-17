"""Unit tests for pure-stdlib Topic 07 full 5-factor matrix auditor and summarizer."""
from __future__ import annotations

import csv
import importlib.abc
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.network_training.catalog import resolve_selection
from scripts.remote_workflow import topic07_full_matrix_plots as t07_plots
from scripts.remote_workflow import topic07_full_matrix_summary as t07
from scripts.remote_workflow.config import subsampled_endpoint_count
from scripts.remote_workflow.metrics_contract import (
    PREDICTION_FIELDS,
    compute_prediction_metrics,
    parse_prediction_bytes,
)

REAL_TOPIC06_LEDGER = t07.PROJECT / "output/data/topic06-bridge-sota-summary/ledger.json"

_DEEP_FREQS = [49, 64, 79, 94, 112, 130, 148, 166, 201, 235, 283, 338, 388]
_SHALLOW_FREQS = [109, 127, 145, 163, 198, 232, 280, 335, 385]


def _make_test_templates() -> dict[str, list[tuple[int, float, float]]]:
    """Build deterministic Near/Mid/Far test trajectories matching before (700) and after (800)."""
    templates: dict[str, list[tuple[int, float, float]]] = {}
    for direction, count, base_time in (("before", 700, 3602.5), ("after", 800, 2000.5)):
        rows: list[tuple[int, float, float]] = []
        for idx in range(count):
            true_km = 0.91 + 1.22 * (idx / (count - 1))
            rows.append((int(base_time - 0.5) + 1 + idx, base_time + float(idx), true_km))
        templates[direction] = rows
    return templates


_TEST_TEMPLATES = _make_test_templates()


class Topic07FullMatrixSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data_root = self.root / "output" / "data"
        self.data_root.mkdir(parents=True)

    def _write_json(self, path: Path, payload: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def _build_dataset_tables(self, *, bandwidth: str, window: str, direction: str) -> tuple[dict, dict, dict]:
        if bandwidth == "f22":
            freq_modes = ["deep", "shallow"]
        else:
            freq_modes = ["mel"]
        if window == "s1":
            seg_dur, seg_step, ns, ov, val_gap = 1.0, 1.0, 1, 0, 1.0
        else:
            # For tests: RBD uses dur=9.0, step=1.0; SCM uses dur=1.0, step=0.5, ns=17, ov=15
            # When generating unified config tables, callers specify method-specific dur/step if needed.
            seg_dur, seg_step, ns, ov, val_gap = 1.0, 0.5, 17, 15, 9.0
        dataset_tbl = {
            "event_name": "S5",
            "ctd_file": "i9605.prn",
            "fs": 1500,
            "segment_start_s": 0.0,
            "segment_end_s": 4499.0,
            "segment_duration_s": seg_dur,
            "segment_step_s": seg_step,
            "signal_centering": "per_window",
            "fft_window": "hann",
            "frequency_selection_modes": freq_modes,
            "frequency_selection_config": {
                "mel_num_bins": 64,
                "mel_min_freq_hz": 1.0,
                "mel_max_freq_hz": 750.0,
                "deep_target_freq_hz": list(_DEEP_FREQS),
                "shallow_target_freq_hz": list(_SHALLOW_FREQS),
                "adapt_num_bins": 16,
                "adapt_min_freq_hz": 1.0,
                "adapt_max_freq_hz": 750.0,
                "adapt_max_num_segments": 0,
            },
            "split_strategy": "range_overlap",
            "train_test_ratio": [4, 1],
            "train_side": direction,
            "half_duration_s": 800.0,
            "gap_s": 15.0,
            "test_step_s": None,
            "manual_dataset_variant_tag": "",
            "supplemental_features": [],
        }
        rbd_tbl = {
            "beam_selection": "best",
            "frequency_estimation": "selected",
            "use_plane_wave": False,
            "normalize_spectrum": False,
            "angle_min_deg": -90.0,
            "angle_max_deg": 90.0,
            "num_angles": 181,
            "multipath_options": {
                "peak_threshold_db": -6.0,
                "min_separation_deg": 2.0,
                "max_num_peaks": 181,
                "sidelobe_reject_db": 3.0,
            },
        }
        scm_tbl = {
            "num_snapshots_per_segment": ns,
            "snapshot_overlap_count": ov,
            "norm_floor": 1e-12,
        }
        _ = val_gap
        return dataset_tbl, rbd_tbl, scm_tbl

    def _create_run(
        self,
        *,
        run_id: str,
        bandwidth: str,
        window: str,
        direction: str,
        methods: tuple[str, ...],
        stride: int,
        seed: int,
        bias_km_by_method: dict[str, float],
        spread_km_by_method: dict[str, float] | None = None,
        near_extra_km: float = 0.0,
        far_extra_km: float = 0.0,
        generated_methods: tuple[str, ...] = (),
        reused_methods: dict[str, str] | None = None,
        source_fill_char: str = "a",
        status: str = "PASS",
        delivery_status: str | None = "PASS",
        batch_size: int = 16,
        parameter_count_override: dict[str, int] | None = None,
        bproto_overrides: dict[str, bool] | None = None,
        epochs: int = 100,
    ) -> str:
        run_dir = self.data_root / run_id
        dataset_tbl, rbd_tbl, scm_tbl = self._build_dataset_tables(
            bandwidth=bandwidth, window=window, direction=direction
        )
        # For RBD s9, segment_duration_s=9.0 and segment_step_s=1.0
        if window == "s9" and "RBD" in methods:
            if "SCM" in methods:
                raise ValueError("RBD s9 and SCM s9 cannot share a single TOML generation_config")
            dataset_tbl["segment_duration_s"] = 9.0
            dataset_tbl["segment_step_s"] = 1.0

        val_gap_s = 1.0 if window == "s1" else 9.0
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
            "val_gap_s": val_gap_s,
            "num_workers": 0,
            "bproto_radial_clean": True,
            "bproto_striation_product": True,
            "bproto_hybrid_ld_readout": True,
            "bproto_batch_renorm": True,
        }
        if stride > 1:
            train_cfg["train_subsample_stride"] = stride
        if bproto_overrides:
            train_cfg.update(bproto_overrides)

        req_config = {
            "schema_version": 1,
            "experiment": {"methods": list(methods), "networks": ["complex_BridgeProtoNet"]},
            "validation": {"seed": seed, "device": "cuda"},
            "dataset": dataset_tbl,
            "rbd": rbd_tbl,
            "scm": scm_tbl,
            "training": train_cfg,
        }
        cfg_sha = t07.sha256_bytes(json.dumps(req_config, sort_keys=True).encode("utf-8"))
        inv = [{"path": "scripts/remote_workflow/config.py", "size": 100, "sha256": source_fill_char * 64}]
        src_sha = t07.sha256_bytes(json.dumps(inv, sort_keys=True, separators=(",", ":")).encode("utf-8"))

        gen_cfg = {
            "schema_version": 1,
            "dataset": dataset_tbl,
            "rbd": rbd_tbl,
            "scm": scm_tbl,
            "result_path": "outputs/validation/generation_result.json",
        }
        self._write_json(run_dir / "generation_config.json", gen_cfg)

        method_identities: dict[str, object] = {}
        method_cache_keys: dict[str, str] = {}
        for m in methods:
            m_ds = dict(dataset_tbl) if m == "RBD" else {k: v for k, v in dataset_tbl.items() if k != "ctd_file"}
            m_est = {"rbd": rbd_tbl} if m == "RBD" else {"scm": scm_tbl}
            m_id = {
                "schema_version": 1,
                "pack": "base_pack",
                "method": m,
                "dataset": m_ds,
                **m_est,
                "generator_sources": inv,
            }
            method_identities[m] = m_id
            method_cache_keys[m] = t07.sha256_bytes(json.dumps(m_id, sort_keys=True).encode("utf-8"))

        overall_key = t07.sha256_bytes(
            json.dumps({"methods": list(methods), "method_cache_keys": method_cache_keys}, sort_keys=True).encode("utf-8")
        )
        self._write_json(
            run_dir / "data_identity.json",
            {
                "schema_version": 1,
                "pack": "base_pack",
                "cache_key": overall_key,
                "methods": list(methods),
                "method_cache_keys": method_cache_keys,
                "method_identities": method_identities,
            },
        )

        # Dataset contract report
        ds_checks: list[dict[str, object]] = []
        pool_train = t07.EXPECTED_POOL_WINDOWS[direction]
        pool_test = t07.EXPECTED_TEST_WINDOWS[direction]
        cand_win = 4492 if window == "s9" else 4500
        for m in methods:
            fdim = t07.EXPECTED_FEATURE_DIM[m]
            fbins = t07.EXPECTED_FREQ_BINS[bandwidth]
            ds_checks.append(
                {
                    "name": f"dataset.file.synth_{m}/test.h5",
                    "status": "PASS",
                    "details": {
                        "method": m,
                        "split": "test",
                        "samples": pool_test,
                        "logical_shape": [pool_test, fdim, fbins, 2],
                    },
                }
            )
            ds_checks.append(
                {
                    "name": f"dataset.file.synth_{m}/train.h5",
                    "status": "PASS",
                    "details": {
                        "method": m,
                        "split": "train",
                        "samples": pool_train,
                        "logical_shape": [pool_train, fdim, fbins, 2],
                    },
                }
            )
            ds_checks.append(
                {
                    "name": f"dataset.splits.{m}.synth_{m}",
                    "status": "PASS",
                    "details": {
                        "expected_config": {
                            "strategy": "range_overlap",
                            "candidate_windows": cand_win,
                            "expected_train": pool_train,
                            "expected_test": pool_test,
                        }
                    },
                }
            )
        self._write_json(
            run_dir / "reports/datasets.json",
            {"schema_version": 1, "status": "PASS", "checks": ds_checks},
        )

        base_train = t07.BASE_TRAIN_WINDOWS[(window, direction)]
        train_count = subsampled_endpoint_count(base_train, stride)
        val_count = t07.EXPECTED_VAL_WINDOWS[(window, direction)]
        t_indices = list(range(train_count))
        v_indices = list(range(1000, 1000 + val_count))

        idx_shift = -4 if window == "s9" else 0
        template = _TEST_TEMPLATES[direction]

        reused_map = dict(reused_methods or {})
        gen_list = list(generated_methods)
        if not gen_list and not reused_map:
            reused_map = {m: f"producer-{m}" for m in methods}
        ds_reused_flag = len(gen_list) == 0
        if ds_reused_flag and len(set(reused_map.values())) == 1:
            producer_rid = next(iter(reused_map.values()))
        else:
            producer_rid = run_id

        checks: list[dict[str, object]] = [
            {"name": "snapshot_integrity", "status": "PASS"},
            {"name": "environment", "status": "PASS"},
            {"name": "original_data_identity", "status": "PASS"},
            {
                "name": "data_generation",
                "status": "SKIP" if ds_reused_flag else "PASS",
            },
            {"name": "dataset_contract", "status": "PASS"},
        ]
        metrics_list: list[dict[str, object]] = []
        model_plan: list[dict[str, str]] = []

        for m in methods:
            sel = resolve_selection(m, "complex_BridgeProtoNet")
            model_name = sel["model"]
            model_plan.append(sel)
            model_dir = run_dir / "project/outputs/networks_results" / m / model_name

            bias_km = bias_km_by_method[m]
            spread_km = (spread_km_by_method or {}).get(m, 0.004)
            csv_path = model_dir / "test_outputs/synth_predictions_1117_020000.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            lines = [",".join(PREDICTION_FIELDS)]
            for s_idx, (seg_idx, time_s, true_km) in enumerate(template):
                z_add = 0.0
                if true_km < t07.NEAR_UPPER_KM:
                    z_add = near_extra_km
                elif true_km >= t07.FAR_LOWER_KM:
                    z_add = far_extra_km
                offset = bias_km + z_add + spread_km * (-1.0 if s_idx % 2 else 1.0)
                pred_km = true_km + offset
                abs_err = abs(pred_km - true_km)
                lines.append(
                    f"{s_idx},{seg_idx + idx_shift},{time_s:.6f},{pred_km:.9f},{true_km:.9f},{abs_err:.9f}"
                )
            raw_csv = ("\n".join(lines) + "\n").encode("utf-8")
            csv_path.write_bytes(raw_csv)
            pred_metrics = compute_prediction_metrics(parse_prediction_bytes(raw_csv, source=csv_path))

            metric_row = {
                "method": m,
                "model": model_name,
                "epochs": epochs,
                **pred_metrics,
            }
            metrics_list.append(metric_row)
            checks.append({"name": f"evaluate_{m}_{model_name}", "status": status})

            pc = (parameter_count_override or {}).get(m, t07.EXPECTED_PARAMETER_COUNTS[m])
            self._write_json(
                model_dir / "train_outputs/synth_summary_1117_020000.json",
                {
                    "method": m,
                    "model_name": model_name,
                    "seed": seed,
                    "val_split_mode": "periodic_blocked",
                    "val_gap_s": val_gap_s,
                    "val_fraction": 0.20,
                    "train_subsample_stride": stride,
                    "train_sample_count": train_count,
                    "val_sample_count": val_count,
                    "train_indices": t_indices,
                    "val_indices": v_indices,
                    "start_epoch": 1,
                    "end_epoch": epochs,
                    "parameter_count": pc,
                    "model_config": {
                        "base_channels": 16,
                        "dropout": 0.15,
                        "use_radial_clean": bool(train_cfg["bproto_radial_clean"]),
                        "use_striation_product": bool(train_cfg["bproto_striation_product"]),
                        "use_hybrid_ld_readout": bool(train_cfg["bproto_hybrid_ld_readout"]),
                        "use_batch_renorm": bool(train_cfg["bproto_batch_renorm"]),
                    },
                },
            )
            self._write_json(
                model_dir / "train_outputs/synth_history_1117_020000.json",
                [{"epoch": ep + 1, "val_rmse_km": 0.05} for ep in range(epochs)],
            )
            cmd_argv = [
                "python3",
                "-B",
                "scripts/network_training/neural/main.py",
                "train",
                "--method",
                m,
                "--model",
                model_name,
                "--epochs",
                str(epochs),
                "--batch-size",
                str(batch_size),
                "--val-split-mode",
                "periodic_blocked",
                "--val-gap-s",
                str(val_gap_s),
                "--seed",
                str(seed),
            ]
            if stride > 1:
                cmd_argv.extend(["--train-subsample-stride", str(stride)])
            if not train_cfg["bproto_radial_clean"]:
                cmd_argv.append("--no-bproto-radial-clean")
            if not train_cfg["bproto_striation_product"]:
                cmd_argv.append("--no-bproto-striation-product")
            if not train_cfg["bproto_hybrid_ld_readout"]:
                cmd_argv.append("--no-bproto-hybrid-ld-readout")
            if not train_cfg["bproto_batch_renorm"]:
                cmd_argv.append("--no-bproto-batch-renorm")
            self._write_json(
                run_dir / f"logs/train_{m}_{model_name}.command.json",
                {"argv": cmd_argv, "cwd": str(run_dir / "project"), "timeout_s": 7200},
            )

        self._write_json(
            run_dir / "report.json",
            {
                "schema_version": 1,
                "pack": "base_pack",
                "run_id": run_id,
                "status": status,
                "exit_code": 0 if status == "PASS" else 1,
                "not_run": [],
                "suite": "selected",
                "selection": {"methods": list(methods), "networks": ["complex_BridgeProtoNet"]},
                "model_plan": model_plan,
                "source_sha256": src_sha,
                "config_sha256": cfg_sha,
                "dataset_cache": {
                    "reused": ds_reused_flag,
                    "reused_methods": reused_map,
                    "generated_methods": gen_list,
                    "producer_run_id": producer_rid,
                    "cache_key": overall_key,
                    "method_cache_keys": method_cache_keys,
                },
                "checks": checks,
                "metrics": metrics_list,
            },
        )
        self._write_json(
            run_dir / "manifest.json",
            {
                "schema_version": 1,
                "pack": "base_pack",
                "run_id": run_id,
                "suite": "selected",
                "source_sha256": src_sha,
                "config_sha256": cfg_sha,
                "files": inv,
            },
        )
        self._write_json(
            run_dir / "request.json",
            {
                "schema_version": 1,
                "pack": "base_pack",
                "run_id": run_id,
                "suite": "selected",
                "config": req_config,
            },
        )
        self._write_json(
            run_dir / "reports/metrics.json",
            {"status": status, "metrics": metrics_list},
        )
        if delivery_status is not None:
            self._write_json(
                run_dir / "delivery-verification.json",
                {
                    "schema_version": 1,
                    "status": delivery_status,
                    "run_id": run_id,
                    "scope": "visualization_manifest_files",
                    "files_verified": 9,
                },
            )
        return src_sha

    def _build_full_192_fixture(
        self,
        *,
        dual_f64_s1: bool = False,
        break_cache_count: bool = False,
        add_seed_noise: bool = False,
    ) -> tuple[Path, str, str]:
        """Build a complete 192-slot synthetic dataset (60 Topic 06 + 132 Topic 07) with known linear effects."""
        # Zero-centered analytical linear effects (in km) for exact ANOVA recovery verification:
        # bias_km > spread_km guarantees mae_m == bias_m exactly!
        base_km = 0.080
        bw_eff = {"f22": +0.006, "f64": -0.006}          # f64 - f22 = -12.0 m
        win_eff = {"s1": +0.008, "s9": -0.008}           # s9 - s1 = -16.0 m
        dir_eff = {"before": +0.003, "after": -0.003}    # after - before = -6.0 m
        mth_eff = {"RBD": +0.010, "SCM": -0.010}         # RBD - SCM = +20.0 m
        st_eff = {1: -0.009, 2: -0.003, 4: +0.003, 8: +0.009}  # s8 - s1 = +18.0 m

        def _inter_bw_mth(bw: str, mth: str) -> float:
            # Orthogonal 2-way interaction: (+1/-1)*(+1/-1)*0.004 km
            s_bw = 1.0 if bw == "f64" else -1.0
            s_mth = 1.0 if mth == "RBD" else -1.0
            return 0.004 * s_bw * s_mth

        def _seed_noise(bw: str, win: str, dr: str, mth: str, st: int, sd: int) -> float:
            if not add_seed_noise:
                return 0.0
            seed_delta = {2026: -0.002, 2027: 0.0, 2028: +0.002}[sd]
            sign = 1.0 if ((bw == "f64") ^ (win == "s9") ^ (dr == "after") ^ (mth == "RBD") ^ (st in {2, 8})) else -1.0
            return seed_delta * sign + (0.0005 if sd == 2028 else (-0.0005 if sd == 2026 else 0.0))

        def _bias_for(bw: str, win: str, dr: str, mth: str, st: int, sd: int) -> float:
            return (
                base_km
                + bw_eff[bw]
                + win_eff[win]
                + dir_eff[dr]
                + mth_eff[mth]
                + st_eff[st]
                + _inter_bw_mth(bw, mth)
                + _seed_noise(bw, win, dr, mth, st, sd)
            )

        slots: list[dict[str, object]] = []
        t06_sha: str | None = None
        t07_sha: str | None = None
        t07_producers: dict[tuple[str, str, str, str], str] = {}

        # 1) 60 Topic 06 slots (Q1..Q5)
        for q, (bw, win, dr, mth) in sorted(t07.TOPIC06_QUADRANT_CELLS.items()):
            for st in t07.STRIDES:
                for sd in t07.SEEDS:
                    rid = f"t06-{q}-{mth}-s{st}-seed{sd}"
                    sha = self._create_run(
                        run_id=rid,
                        bandwidth=bw,
                        window=win,
                        direction=dr,
                        methods=(mth,),
                        stride=st,
                        seed=sd,
                        bias_km_by_method={mth: _bias_for(bw, win, dr, mth, st, sd)},
                        generated_methods=(),
                        reused_methods={mth: f"t06-parta1-{q}"},
                        source_fill_char="6",
                    )
                    t06_sha = sha
                    slots.append(
                        {
                            "cohort": "topic06_main_bs16",
                            "topic": "topic06",
                            "quadrant": q,
                            "cell": t07.canonical_cell_name(bw, win, dr, mth),
                            "bandwidth": bw,
                            "window": win,
                            "direction": dr,
                            "method": mth,
                            "stride": st,
                            "seed": sd,
                            "network": "complex_BridgeProtoNet",
                            "batch_size": 16,
                            "run_id": rid,
                            "expected_source_sha256": sha,
                            "expected_dataset_reused": True,
                        }
                    )

        # 2) 132 Topic 07 slots (remaining 11 cells)
        t07_cells = [
            (bw, win, dr, mth)
            for bw, win, dr, mth in itertools.product(
                t07.BANDWIDTHS, t07.WINDOWS, t07.DIRECTIONS, t07.METHODS_CANONICAL
            )
            if (bw, win, dr, mth) not in t07.CELL_TO_TOPIC06_QUADRANT
        ]
        self.assertEqual(len(t07_cells), 11)

        if dual_f64_s1:
            # Handle f64 + s1 as 24 dual-method runs (RBD+SCM in same run_id)
            f64_s1_cells = [(bw, win, dr) for bw, win, dr, _ in t07_cells if bw == "f64" and win == "s1"]
            for dr in sorted({x[2] for x in f64_s1_cells}):
                for i_ss, (st, sd) in enumerate(itertools.product(t07.STRIDES, t07.SEEDS)):
                    rid = f"t07-f64-s1-{dr}-all-s{st}-seed{sd}"
                    is_first = i_ss == 0
                    if is_first:
                        gen_m: tuple[str, ...] = ("RBD", "SCM")
                        reuse_m: dict[str, str] = {}
                        t07_producers[("f64", "s1", dr, "RBD")] = rid
                        t07_producers[("f64", "s1", dr, "SCM")] = rid
                    else:
                        gen_m = ()
                        reuse_m = {
                            "RBD": t07_producers[("f64", "s1", dr, "RBD")],
                            "SCM": t07_producers[("f64", "s1", dr, "SCM")],
                        }
                    sha = self._create_run(
                        run_id=rid,
                        bandwidth="f64",
                        window="s1",
                        direction=dr,
                        methods=("RBD", "SCM"),
                        stride=st,
                        seed=sd,
                        bias_km_by_method={
                            "RBD": _bias_for("f64", "s1", dr, "RBD", st, sd),
                            "SCM": _bias_for("f64", "s1", dr, "SCM", st, sd),
                        },
                        generated_methods=gen_m,
                        reused_methods=reuse_m,
                        source_fill_char="7",
                    )
                    t07_sha = sha
                    for mth in ("RBD", "SCM"):
                        slots.append(
                            {
                                "cohort": "topic07_completion",
                                "topic": "topic07",
                                "cell": t07.canonical_cell_name("f64", "s1", dr, mth),
                                "bandwidth": "f64",
                                "window": "s1",
                                "direction": dr,
                                "method": mth,
                                "stride": st,
                                "seed": sd,
                                "network": "complex_BridgeProtoNet",
                                "batch_size": 16,
                                "run_id": rid,
                                "expected_source_sha256": sha,
                                "expected_dataset_reused": not is_first,
                            }
                        )
            remaining_cells = [c for c in t07_cells if not (c[0] == "f64" and c[1] == "s1")]
        else:
            remaining_cells = t07_cells

        for bw, win, dr, mth in remaining_cells:
            for i_ss, (st, sd) in enumerate(itertools.product(t07.STRIDES, t07.SEEDS)):
                rid = f"t07-{bw}-{win}-{dr}-{mth}-s{st}-seed{sd}"
                is_gen = (i_ss == 0) or (break_cache_count and bw == "f22" and win == "s9" and dr == "before" and mth == "RBD" and i_ss == 1)
                if i_ss == 0:
                    t07_producers[(bw, win, dr, mth)] = rid
                gen_m = (mth,) if is_gen else ()
                reuse_m = {} if is_gen else {mth: t07_producers[(bw, win, dr, mth)]}
                sha = self._create_run(
                    run_id=rid,
                    bandwidth=bw,
                    window=win,
                    direction=dr,
                    methods=(mth,),
                    stride=st,
                    seed=sd,
                    bias_km_by_method={mth: _bias_for(bw, win, dr, mth, st, sd)},
                    generated_methods=gen_m,
                    reused_methods=reuse_m,
                    source_fill_char="7",
                )
                t07_sha = sha
                slots.append(
                    {
                        "cohort": "topic07_completion",
                        "topic": "topic07",
                        "cell": t07.canonical_cell_name(bw, win, dr, mth),
                        "bandwidth": bw,
                        "window": win,
                        "direction": dr,
                        "method": mth,
                        "stride": st,
                        "seed": sd,
                        "network": "complex_BridgeProtoNet",
                        "batch_size": 16,
                        "run_id": rid,
                        "expected_source_sha256": sha,
                        "expected_dataset_reused": not is_gen,
                    }
                )

        assert t06_sha is not None and t07_sha is not None
        ledger_path = self.root / "topic07_ledger.json"
        self._write_json(
            ledger_path,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "expected_slots": 192,
                "topic06_source_sha256": t06_sha,
                "topic07_source_sha256": t07_sha,
                "slots": slots,
            },
        )
        return ledger_path, t06_sha, t07_sha

    def test_pure_stdlib_special_functions_accuracy(self) -> None:
        # Compare t_{0.975, df} against textbook reference values
        self.assertAlmostEqual(t07.student_t_crit_95(1), 12.7062047364, places=7)
        self.assertAlmostEqual(t07.student_t_crit_95(10), 2.2281388519, places=7)
        self.assertAlmostEqual(t07.student_t_crit_95(47), 2.0117405137, places=6)
        self.assertAlmostEqual(t07.student_t_crit_95(95), 1.9852510045, places=6)
        # F(1, 10) at t^2 = 2.22813885^2 = 4.9646027 -> p == 0.05
        self.assertAlmostEqual(t07.f_test_p_value(2.2281388519 ** 2, 1, 10), 0.05, places=7)
        self.assertAlmostEqual(t07.f_test_p_value(0.0, 3, 128), 1.0, places=12)

    def test_stdlib_only_isolation_under_blocked_third_party_imports(self) -> None:
        ledger_p, t06_sha, t07_sha = self._build_full_192_fixture()
        out_p = self.root / "iso_out"
        code = f"""import importlib.abc, sys
class BlockForbidden(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split('.')[0]
        if root in {{'numpy', 'scipy', 'torch', 'pandas', 'matplotlib', 'h5py'}} or fullname.startswith('scripts.network_training.neural'):
            raise AssertionError(f'Forbidden import in topic07_full_matrix_summary: {{fullname}}')
sys.meta_path.insert(0, BlockForbidden())
from scripts.remote_workflow.topic07_full_matrix_summary import main
rc = main([
    '--ledger', {str(ledger_p)!r},
    '--roots', {str(self.data_root)!r},
    '--output-dir', {str(out_p)!r},
    '--strict-source-sha',
    '--strict-cache-audit',
    '--topic06-source-sha256', {t06_sha!r},
    '--topic07-source-sha256', {t07_sha!r},
])
assert rc == 0
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=t07.PROJECT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((out_p / "summary.json").is_file())

    def test_full_192_matrix_pass_exact_anova_recovery_and_orthogonal_metrics(self) -> None:
        ledger_p, t06_sha, t07_sha = self._build_full_192_fixture(dual_f64_s1=False)
        out_dir = self.root / "full_out"
        rc = t07.main(
            [
                "--ledger",
                str(ledger_p),
                "--roots",
                str(self.data_root),
                "--output-dir",
                str(out_dir),
                "--strict-source-sha",
                "--strict-cache-audit",
            ]
        )
        self.assertEqual(rc, 0)
        for fname in t07.ALL_OUTPUT_FILENAMES:
            self.assertTrue((out_dir / fname).is_file(), f"Missing output artifact: {fname}")

        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(len(summary["slots"]), 192)
        self.assertEqual(len(summary["cell_summary"]), 64)

        sa = summary["source_sha256_audit"]
        self.assertEqual(sa["topic06_slot_count"], 60)
        self.assertEqual(sa["topic07_slot_count"], 132)
        self.assertEqual(sa["topic06_observed_source_sha256"], t06_sha)
        self.assertEqual(sa["topic07_observed_source_sha256"], t07_sha)
        self.assertTrue(sa["topic06_single_source_verified"])
        self.assertTrue(sa["topic07_single_source_verified"])

        ca = summary["cache_audit"]
        self.assertEqual(ca["total_unique_datasets"], 16)
        self.assertEqual(ca["topic07_unique_datasets"], 11)
        self.assertEqual(ca["topic07_method_generated_events"], 11)
        self.assertEqual(ca["topic07_method_generated_rbd"], 7)
        self.assertEqual(ca["topic07_method_generated_scm"], 4)
        self.assertEqual(ca["topic07_method_reused_events"], 121)
        self.assertEqual(ca["topic07_run_reused_false_slots"], 11)
        self.assertEqual(ca["topic07_run_reused_true_slots"], 121)

        # Verify RMSE^2 = Debiased_RMSE^2 + Bias^2 across all 192 slots (global + Near/Mid/Far)
        for s in summary["slots"]:
            self.assertAlmostEqual(s["rmse_km"] ** 2, s["debiased_rmse_km"] ** 2 + s["bias_km"] ** 2, places=9)
            for zp in ("near", "mid", "far"):
                self.assertAlmostEqual(
                    s[f"{zp}_rmse_km"] ** 2,
                    s[f"{zp}_debiased_rmse_km"] ** 2 + s[f"{zp}_bias_km"] ** 2,
                    places=9,
                )

        # Verify exact ANOVA orthogonality and analytical SS recovery on mae_m:
        # Injected zero-mean effects (m):
        # bw: +/-6 (SS = 192 * 36 = 6912), win: +/-8 (SS = 192 * 64 = 12288),
        # dir: +/-3 (SS = 192 * 9 = 1728), mth: +/-10 (SS = 192 * 100 = 19200),
        # stride: [-9, -3, +3, +9] (SS = 48 * (81+9+9+81) = 8640),
        # bw*mth: +/-4 (SS = 192 * 16 = 3072), all other terms = 0, error = 0!
        anova = summary["anova_five_way"]
        self.assertTrue(anova["available"])
        for resp, block in anova["responses"].items():
            sum_terms = math.fsum(float(t["ss"]) for t in block["terms"])
            self.assertAlmostEqual(sum_terms + float(block["ss_error"]), float(block["ss_total"]), places=9, msg=resp)
            self.assertLessEqual(float(block["orthogonality_error"]), 1e-9)

        mae_block = anova["responses"]["mae_m"]
        ss_map = {t["term"]: float(t["ss"]) for t in mae_block["terms"]}
        self.assertAlmostEqual(ss_map["bandwidth"], 192.0 * 36.0, places=9)
        self.assertAlmostEqual(ss_map["window"], 192.0 * 64.0, places=9)
        self.assertAlmostEqual(ss_map["direction"], 192.0 * 9.0, places=9)
        self.assertAlmostEqual(ss_map["method"], 192.0 * 100.0, places=9)
        self.assertAlmostEqual(ss_map["stride"], 48.0 * (81.0 + 9.0 + 9.0 + 81.0), places=9)
        self.assertAlmostEqual(ss_map["bandwidth*method"], 192.0 * 16.0, places=9)
        for term_name, ss_val in ss_map.items():
            if term_name not in {"bandwidth", "window", "direction", "method", "stride", "bandwidth*method"}:
                self.assertAlmostEqual(ss_val, 0.0, places=9, msg=f"Unexpected non-zero SS on {term_name}")

        # Verify paired contrasts recover exact injected differences and pair counts (96 / 48)
        contrasts = summary["paired_contrasts"]
        expected_global_diffs = {
            ("f64_vs_f22", 96, -12.0),
            ("s9_vs_s1", 96, -16.0),
            ("RBD_vs_SCM", 96, +20.0),
            ("after_vs_before", 96, -6.0),
            ("s8_vs_s1", 48, +18.0),
        }
        for cname, exp_n, exp_diff in expected_global_diffs:
            row = next(
                r for r in contrasts
                if r["contrast"] == cname and r["stratum_kind"] == "global" and r["metric"] == "mae_m"
            )
            self.assertEqual(row["n_pairs"], exp_n)
            self.assertAlmostEqual(row["mean_diff"], exp_diff, places=9)

        # Verify CSV row counts
        with (out_dir / "slot_metrics.csv").open(encoding="utf-8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 192)
        with (out_dir / "cell_summary.csv").open(encoding="utf-8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 64)
        with (out_dir / "cache_audit.csv").open(encoding="utf-8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 16)

    def test_dual_method_f64_s1_dispatch_also_passes_strict_cache_audit(self) -> None:
        ledger_p, _, _ = self._build_full_192_fixture(dual_f64_s1=True)
        out_dir = self.root / "dual_out"
        rc = t07.main(
            [
                "--ledger",
                str(ledger_p),
                "--roots",
                str(self.data_root),
                "--output-dir",
                str(out_dir),
                "--strict-source-sha",
                "--strict-cache-audit",
            ]
        )
        self.assertEqual(rc, 0)
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        ca = summary["cache_audit"]
        self.assertEqual(ca["topic07_unique_datasets"], 11)
        self.assertEqual(ca["topic07_method_generated_events"], 11)
        self.assertEqual(ca["topic07_method_generated_rbd"], 7)
        self.assertEqual(ca["topic07_method_generated_scm"], 4)
        self.assertEqual(ca["topic07_method_reused_events"], 121)

    def test_rejections_partial_mixed_sha_bad_cache_missing_dv_bad_pc_bad_bs(self) -> None:
        ledger_p, t06_sha, t07_sha = self._build_full_192_fixture()
        full_ledger = json.loads(ledger_p.read_text(encoding="utf-8"))

        # (a) Reject < 192 slots without --allow-partial (while --allow-partial succeeds cleanly)
        partial_ledger_p = self.root / "partial_60.json"
        self._write_json(
            partial_ledger_p,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "expected_slots": 60,
                "topic06_source_sha256": t06_sha,
                "slots": [s for s in full_ledger["slots"] if s["cohort"] == "topic06_main_bs16"],
            },
        )
        with self.assertRaisesRegex(ValueError, "192"):
            t07.summarize_topic07(
                partial_ledger_p, self.root / "fail_partial", roots=[self.data_root], allow_partial=False
            )
        partial_payload = t07.summarize_topic07(
            partial_ledger_p, self.root / "ok_partial", roots=[self.data_root], allow_partial=True
        )
        self.assertFalse(partial_payload["anova_five_way"]["available"])
        self.assertEqual(len(partial_payload["slots"]), 60)

        # (b) Reject two distinct topic07_source_sha256 values under --strict-source-sha
        bad_sha_ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
        target_slot = next(s for s in bad_sha_ledger["slots"] if s["cohort"] == "topic07_completion")
        self._create_run(
            run_id=target_slot["run_id"],
            bandwidth=target_slot["bandwidth"],
            window=target_slot["window"],
            direction=target_slot["direction"],
            methods=(target_slot["method"],),
            stride=target_slot["stride"],
            seed=target_slot["seed"],
            bias_km_by_method={target_slot["method"]: 0.08},
            generated_methods=(target_slot["method"],),
            source_fill_char="8",
        )
        target_slot.pop("expected_source_sha256", None)
        bad_sha_ledger.pop("topic07_source_sha256", None)
        bad_sha_p = self.root / "bad_sha.json"
        self._write_json(bad_sha_p, bad_sha_ledger)
        with self.assertRaisesRegex(ValueError, "Topic 07 single source_sha256 gate violated"):
            t07.summarize_topic07(
                bad_sha_p,
                self.root / "fail_sha",
                roots=[self.data_root],
                strict_source_sha=True,
            )

        # Rebuild clean fixture for remaining negative checks
        self.setUp()
        ledger_bad_cache_p, _, _ = self._build_full_192_fixture(break_cache_count=True)
        # Remove expected_dataset_reused pin so we specifically test --strict-cache-audit count check
        bc_doc = json.loads(ledger_bad_cache_p.read_text(encoding="utf-8"))
        for s in bc_doc["slots"]:
            s.pop("expected_dataset_reused", None)
        bc_p = self.root / "bad_cache.json"
        self._write_json(bc_p, bc_doc)
        # (c) Reject wrong generated count (!= 11) under --strict-cache-audit
        with self.assertRaisesRegex(ValueError, "strict-cache-audit"):
            t07.summarize_topic07(
                bc_p,
                self.root / "fail_cache",
                roots=[self.data_root],
                strict_cache_audit=True,
            )

        # (d) Reject missing delivery-verification.json or non-PASS status
        self.setUp()
        ledger_p, _, _ = self._build_full_192_fixture()
        dv_ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
        s0 = dv_ledger["slots"][0]
        (self.data_root / s0["run_id"] / "delivery-verification.json").unlink()
        dv_p = self.root / "missing_dv.json"
        self._write_json(dv_p, dv_ledger)
        with self.assertRaisesRegex(ValueError, "delivery-verification.json"):
            t07.summarize_topic07(dv_p, self.root / "fail_missing_dv", roots=[self.data_root])

        # Non-PASS delivery-verification.json
        self._write_json(
            self.data_root / s0["run_id"] / "delivery-verification.json",
            {"schema_version": 1, "status": "FAIL", "run_id": s0["run_id"]},
        )
        with self.assertRaisesRegex(ValueError, "delivery-verification.json"):
            t07.summarize_topic07(dv_p, self.root / "fail_status_dv", roots=[self.data_root])

        # (e) Reject wrong parameter_count or batch_size != 16
        self.setUp()
        ledger_p, _, _ = self._build_full_192_fixture()
        pc_ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
        s1 = pc_ledger["slots"][0]
        self._create_run(
            run_id=s1["run_id"],
            bandwidth=s1["bandwidth"],
            window=s1["window"],
            direction=s1["direction"],
            methods=(s1["method"],),
            stride=s1["stride"],
            seed=s1["seed"],
            bias_km_by_method={s1["method"]: 0.08},
            generated_methods=(),
            reused_methods={s1["method"]: f"t06-parta1-{s1['quadrant']}"},
            source_fill_char="6",
            parameter_count_override={s1["method"]: 170000},
        )
        s1.pop("expected_source_sha256", None)
        pc_p = self.root / "bad_pc.json"
        self._write_json(pc_p, pc_ledger)
        with self.assertRaisesRegex(ValueError, "parameter_count"):
            t07.summarize_topic07(pc_p, self.root / "fail_pc", roots=[self.data_root])

        # Wrong batch_size != 16
        self._create_run(
            run_id=s1["run_id"],
            bandwidth=s1["bandwidth"],
            window=s1["window"],
            direction=s1["direction"],
            methods=(s1["method"],),
            stride=s1["stride"],
            seed=s1["seed"],
            bias_km_by_method={s1["method"]: 0.08},
            generated_methods=(),
            reused_methods={s1["method"]: f"t06-parta1-{s1['quadrant']}"},
            source_fill_char="6",
            batch_size=64,
        )
        with self.assertRaisesRegex(ValueError, "batch_size=16"):
            t07.summarize_topic07(pc_p, self.root / "fail_bs", roots=[self.data_root])

        # (f) Reject mislabeled Q3 factor (claiming Q3 is f22 instead of f64)
        bad_q3 = json.loads(ledger_p.read_text(encoding="utf-8"))
        q3_slot = next(s for s in bad_q3["slots"] if s.get("quadrant") == "Q3")
        q3_slot["bandwidth"] = "f22"
        q3_p = self.root / "bad_q3.json"
        self._write_json(q3_p, bad_q3)
        with self.assertRaisesRegex(ValueError, "Q3|contradicts|belongs to"):
            t07.summarize_topic07(q3_p, self.root / "fail_q3", roots=[self.data_root])

    def test_real_topic06_parta2_60_slots_on_disk_compatibility(self) -> None:
        if not REAL_TOPIC06_LEDGER.is_file():
            self.skipTest(f"Topic 06 ledger not present at {REAL_TOPIC06_LEDGER}")
        raw_t06 = json.loads(REAL_TOPIC06_LEDGER.read_text(encoding="utf-8"))
        parta2 = [s for s in raw_t06["slots"] if s.get("part") == "PartA2"]
        if len(parta2) != 60:
            self.skipTest(f"Expected 60 PartA2 slots, found {len(parta2)}")
        # Check whether first run dir exists locally
        if not (t07.PROJECT / "output/data" / parta2[0]["run_id"]).is_dir():
            self.skipTest("Topic 06 PartA2 run directories not present on disk")

        converted_slots: list[dict[str, object]] = []
        for s in parta2:
            bw, win, dr, mth = t07.TOPIC06_QUADRANT_CELLS[s["quadrant"]]
            converted_slots.append(
                {
                    "cohort": "topic06_main_bs16",
                    "topic": "topic06",
                    "quadrant": s["quadrant"],
                    "cell": t07.canonical_cell_name(bw, win, dr, mth),
                    "bandwidth": bw,
                    "window": win,
                    "direction": dr,
                    "method": mth,
                    "stride": s["stride"],
                    "seed": s["seed"],
                    "network": s["network"],
                    "batch_size": 16,
                    "run_id": s["run_id"],
                    "expected_source_sha256": s["expected_source_sha256"],
                    "expected_config_sha256": s["expected_config_sha256"],
                    "expected_dataset_reused": True,
                }
            )
        t06_subset_p = self.root / "real_t06_parta2.json"
        self._write_json(
            t06_subset_p,
            {
                "schema_version": 1,
                "pack": "base_pack",
                "expected_slots": 60,
                "topic06_source_sha256": raw_t06.get("topic06_source_sha256"),
                "slots": converted_slots,
            },
        )
        out_real = self.root / "real_t06_out"
        rc = t07.main(
            [
                "--ledger",
                str(t06_subset_p),
                "--roots",
                str(t07.PROJECT / "output/data"),
                "--output-dir",
                str(out_real),
                "--allow-partial",
                "--strict-source-sha",
            ]
        )
        self.assertEqual(rc, 0)
        summary = json.loads((out_real / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(summary["slots"]), 60)
        self.assertEqual(len(summary["cell_summary"]), 20)
        self.assertTrue(summary["source_sha256_audit"]["topic06_single_source_verified"])
        self.assertEqual(summary["cache_audit"]["topic06_unique_datasets"], 5)

    def test_nonzero_seed_variance_anova_f_pvalues_paired_t_ci_and_extra_rejections(self) -> None:
        ledger_p, _, _ = self._build_full_192_fixture(add_seed_noise=True)
        out_dir = self.root / "noisy_out"
        rc = t07.main(
            [
                "--ledger",
                str(ledger_p),
                "--roots",
                str(self.data_root),
                "--output-dir",
                str(out_dir),
                "--strict-source-sha",
                "--strict-cache-audit",
            ]
        )
        self.assertEqual(rc, 0)
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        mae_block = summary["anova_five_way"]["responses"]["mae_m"]
        self.assertGreater(mae_block["ss_error"], 0.0)
        self.assertGreater(mae_block["seed_block_check"]["ss_seed"], 0.0)
        self.assertIsNotNone(mae_block["seed_block_check"]["f_seed"])
        sum_terms = math.fsum(float(t["ss"]) for t in mae_block["terms"])
        self.assertAlmostEqual(sum_terms + float(mae_block["ss_error"]), float(mae_block["ss_total"]), places=9)

        method_term = next(t for t in mae_block["terms"] if t["term"] == "method")
        self.assertIsNotNone(method_term["f_stat"])
        self.assertIsNotNone(method_term["p_value"])
        self.assertLess(method_term["p_value"], 1e-6)
        self.assertGreater(method_term["partial_eta2"], 0.9)

        # Verify paired contrast finite t-stat and 95% CI bracketing mean_diff
        c_row = next(
            r for r in summary["paired_contrasts"]
            if r["contrast"] == "RBD_vs_SCM" and r["stratum_kind"] == "global" and r["metric"] == "mae_m"
        )
        self.assertIsNotNone(c_row["t_stat"])
        self.assertIsNotNone(c_row["p_value"])
        self.assertLess(c_row["ci95_low"], c_row["mean_diff"])
        self.assertGreater(c_row["ci95_high"], c_row["mean_diff"])

        # Reject bproto_radial_clean=False
        ledger_obj = json.loads(ledger_p.read_text(encoding="utf-8"))
        s0 = ledger_obj["slots"][0]
        self._create_run(
            run_id=s0["run_id"],
            bandwidth=s0["bandwidth"],
            window=s0["window"],
            direction=s0["direction"],
            methods=(s0["method"],),
            stride=s0["stride"],
            seed=s0["seed"],
            bias_km_by_method={s0["method"]: 0.08},
            generated_methods=(),
            reused_methods={s0["method"]: f"t06-parta1-{s0['quadrant']}"},
            source_fill_char="6",
            bproto_overrides={"bproto_radial_clean": False},
        )
        s0.pop("expected_source_sha256", None)
        bad_bp_p = self.root / "bad_bproto.json"
        self._write_json(bad_bp_p, ledger_obj)
        with self.assertRaisesRegex(ValueError, "bproto_radial_clean"):
            t07.summarize_topic07(bad_bp_p, self.root / "fail_bp", roots=[self.data_root])

        # Reject duplicate (run_id, method)
        dup_ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
        dup_ledger["slots"][1]["run_id"] = dup_ledger["slots"][0]["run_id"]
        dup_p = self.root / "dup_rid.json"
        self._write_json(dup_p, dup_ledger)
        with self.assertRaisesRegex(ValueError, "Duplicate|cannot be reused"):
            t07.summarize_topic07(dup_p, self.root / "fail_dup", roots=[self.data_root])

    def test_strict_cache_audit_rejects_out_of_ledger_producer(self) -> None:
        ledger_p, _, _ = self._build_full_192_fixture()
        ledger_obj = json.loads(ledger_p.read_text(encoding="utf-8"))
        reused_t07 = next(
            s
            for s in ledger_obj["slots"]
            if s["cohort"] == "topic07_completion" and s["expected_dataset_reused"] is True
        )
        rep_path = self.data_root / reused_t07["run_id"] / "report.json"
        rep_doc = json.loads(rep_path.read_text(encoding="utf-8"))
        rep_doc["dataset_cache"]["reused_methods"][reused_t07["method"]] = "external-unlisted-producer-run"
        self._write_json(rep_path, rep_doc)
        with self.assertRaisesRegex(ValueError, "producer mismatch"):
            t07.summarize_topic07(
                ledger_p,
                self.root / "fail_ext_prod",
                roots=[self.data_root],
                strict_source_sha=True,
                strict_cache_audit=True,
            )

    def test_plot_data_preparation_mse_and_error_bar_math_without_matplotlib(self) -> None:
        # Verify help / import stays pure stdlib without importing matplotlib
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import importlib.abc, sys\n"
                    "class BlockPlot(importlib.abc.MetaPathFinder):\n"
                    "    def find_spec(self, fullname, path=None, target=None):\n"
                    "        if fullname.split('.')[0] == 'matplotlib':\n"
                    "            raise AssertionError('matplotlib imported during --help')\n"
                    "sys.meta_path.insert(0, BlockPlot())\n"
                    "from scripts.remote_workflow.topic07_full_matrix_plots import main\n"
                    "try:\n"
                    "    main(['--help'])\n"
                    "except SystemExit as exc:\n"
                    "    assert exc.code == 0\n"
                ),
            ],
            cwd=t07.PROJECT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        # Verify Figure 1-4 data prep on synthetic 192-slot output
        ledger_p, _, _ = self._build_full_192_fixture(add_seed_noise=True)
        out_dir = self.root / "plot_prep_out"
        t07.summarize_topic07(
            ledger_p,
            out_dir,
            roots=[self.data_root],
            strict_source_sha=True,
            strict_cache_audit=True,
        )
        summary, _diag, slot_rows = t07_plots.load_summary_inputs(out_dir)
        f1 = t07_plots.prepare_figure1_data(summary)
        self.assertEqual(len(f1["bar_rows"]), 13)
        self.assertEqual(len(f1["heatmap_row_labels"]), 15)
        f2 = t07_plots.prepare_figure2_data(slot_rows)
        self.assertEqual(len(f2["panels"]), 8)
        f3 = t07_plots.prepare_figure3_data(slot_rows, summary)
        self.assertEqual(len(f3["panel_a"]), 4)
        self.assertEqual(len(f3["panel_b"]), 8)
        f4 = t07_plots.prepare_figure4_data(slot_rows)
        self.assertEqual(len(f4["rows"]), 16)
        for row in f4["rows"]:
            self.assertAlmostEqual(row["debiased_sq_1e3"] + row["bias_sq_1e3"], row["mse_1e3"], places=9)
            self.assertAlmostEqual(math.sqrt(row["mse_1e3"] * 1000.0), row["rms_m"], places=9)
            self.assertAlmostEqual(100.0 * row["bias_sq_1e3"] / row["mse_1e3"], row["bias2_share_pct"], places=9)

        # Also cross-check real Topic 07 summary directory if present on disk
        real_t07_dir = t07.PROJECT / "output/data/topic07-full-matrix-summary"
        if (real_t07_dir / "summary.json").is_file() and (real_t07_dir / "slot_metrics.csv").is_file():
            r_summary, _r_diag, r_slots = t07_plots.load_summary_inputs(real_t07_dir)
            r_f3 = t07_plots.prepare_figure3_data(r_slots, r_summary)
            rbd_f64 = next(s for s in r_f3["panel_a"] if s["method"] == "RBD" and s["bandwidth"] == "f64")
            self.assertAlmostEqual(rbd_f64["means"][1], 138.0248, places=2)
            self.assertAlmostEqual(rbd_f64["sds_8cells"][1], 30.0882, places=2)
            r_f4 = t07_plots.prepare_figure4_data(r_slots)
            bef_rbd = next(r for r in r_f4["rows"] if r["label"] == "f64_s9_bef_RBD")
            self.assertAlmostEqual(bef_rbd["debiased_sq_1e3"] + bef_rbd["bias_sq_1e3"], bef_rbd["mse_1e3"], places=9)
            self.assertAlmostEqual(bef_rbd["rms_m"], 250.84, places=1)
            self.assertAlmostEqual(bef_rbd["bias2_share_pct"], 21.74, places=1)


if __name__ == "__main__":
    unittest.main()
