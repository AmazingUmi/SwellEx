"""Unit tests for pure-inference mechanistic diagnostics of `ComplexBridgeProtoNet`."""
from __future__ import annotations

import ast
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from scripts.network_training.catalog import resolve_selection
from scripts.network_training.neural.checkpoints import CHECKPOINT_VERSION
from scripts.network_training.neural.data import DATASET_CLASSES
from scripts.network_training.neural.diagnose_bridge_proto import (
    PER_SAMPLE_COLUMNS,
    _select_representative_query_indices,
    _verify_factor_logits_consistency,
    build_analysis_1_radial_clean,
    build_analysis_2_contrast_striation,
    build_analysis_3_regime_saturation,
    build_analysis_4_attention_structure,
    build_analysis_5_s1_vs_s9_matched_rho_sup,
    diagnose_checkpoint,
    main as diagnose_main,
)
from scripts.network_training.neural.model import (
    build_model,
    build_model_config,
    serialize_model_config,
)
from scripts.network_training.neural.native_data import dataset_class_for_model


DIAGNOSE_SOURCE_PATH = (
    Path(__file__).resolve().parents[1] / "diagnose_bridge_proto.py"
)


def _write_synthetic_h5(
    path: Path,
    *,
    method: str,
    n_samples: int,
    elements: int,
    freq_bins: int,
    ranges_km: np.ndarray,
    segment_start_idx: int,
    time_start_s: float,
    freq_offset_hz: float = 0.0,
    seed: int = 101,
) -> tuple[int, int, int]:
    rng = np.random.default_rng(seed)
    pairs = [(i, j) for j in range(1, elements + 1) for i in range(1, j + 1)]
    rows = elements if method == "RBD" else len(pairs)
    # Encode gentle range-dependent amplitude + phase structure into synthetic features.
    base = rng.normal(0.0, 0.25, size=(n_samples, rows, freq_bins, 2)).astype(np.float32)
    scale = (1.5 / np.maximum(ranges_km, 0.3))[:, None, None, None].astype(np.float32)
    x_data = base * scale
    for s_idx in range(n_samples):
        phase = float(ranges_km[s_idx]) * 1.3
        x_data[s_idx, :, :, 0] += 0.2 * math.cos(phase)
        x_data[s_idx, :, :, 1] += 0.2 * math.sin(phase)

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        ds = h5.create_dataset("X", data=x_data)
        logical = f"sample,{'element' if method == 'RBD' else 'pair'},frequency,real_imag"
        ds.attrs["axis_order"] = logical
        ds.attrs["storage_axis_order"] = logical
        h5["y_range_km"] = ranges_km.astype(np.float32).reshape(-1, 1)
        h5["valid_sample"] = np.ones((n_samples, 1), dtype=np.uint8)
        h5["array/depth_m"] = (np.arange(elements, dtype=np.float64) * 5.0 + 90.0).reshape(-1, 1)
        h5["array/element_idx"] = np.arange(1, elements + 1, dtype=np.uint16).reshape(-1, 1)
        h5["frequency/freq_hz"] = (np.arange(freq_bins, dtype=np.float64) * 12.0 + 40.0 + freq_offset_hz).reshape(-1, 1)
        h5["split/source_segment_idx"] = (np.arange(n_samples, dtype=np.uint64) + segment_start_idx).reshape(-1, 1)
        h5["time/window_center_s"] = (np.arange(n_samples, dtype=np.float64) + time_start_s).reshape(-1, 1)
        h5["time/window_start_s"] = (np.arange(n_samples, dtype=np.float64) + time_start_s - 0.5).reshape(-1, 1)
        h5["time/window_stop_s"] = (np.arange(n_samples, dtype=np.float64) + time_start_s + 0.5).reshape(-1, 1)
        if method == "SCM":
            h5["pair/numerator_element_idx"] = np.asarray([p[0] for p in pairs], dtype=np.uint16).reshape(-1, 1)
            h5["pair/denominator_element_idx"] = np.asarray([p[1] for p in pairs], dtype=np.uint16).reshape(-1, 1)
    return (2, rows, freq_bins)


def _train_and_save_bridge_ckpt(
    ckpt_path: Path,
    *,
    method: str,
    train_h5: Path,
    dataset_name: str,
    use_radial_clean: bool = True,
    use_striation_product: bool = True,
    use_hybrid_ld_readout: bool = True,
    use_batch_renorm: bool = True,
    train_indices: list[int] | None = None,
    stride: int = 1,
    val_gap_s: float = 1.0,
    seed: int = 2026,
    override_rho_sup: float | None = None,
    override_source_h5_paths: list[str] | None = None,
) -> dict:
    torch.manual_seed(seed)
    model_name = resolve_selection(method, "complex_BridgeProtoNet")["model"]
    ds_cls = dataset_class_for_model(model_name, DATASET_CLASSES[method])
    train_ds = ds_cls([train_h5], normalize_input=False)
    try:
        assert train_ds.input_shape is not None
        assert train_ds.input_signature is not None
        if train_indices is None:
            train_indices = list(range(len(train_ds)))
        cfg = build_model_config(
            model_name,
            train_ds.input_shape,
            base_channels=8,
            dropout=0.1,
            use_radial_clean=use_radial_clean,
            use_striation_product=use_striation_product,
            use_hybrid_ld_readout=use_hybrid_ld_readout,
            use_batch_renorm=use_batch_renorm,
        )
        net = build_model(model_name, cfg)
        labels = torch.tensor([train_ds.labels[i] for i in train_indices], dtype=torch.float32).reshape(-1, 1)
        y_mean = float(labels.mean())
        y_std = max(float(labels.std(unbiased=False)), 1.0e-3)
        net.configure_training(labels, y_mean, y_std, train_indices=train_indices)
        if override_rho_sup is not None:
            net.rho_sup.fill_(float(override_rho_sup))

        feats_list = []
        ids_list = []
        for idx in train_indices:
            item, _ = train_ds[idx]
            feats_list.append(item["features"])
            ids_list.append(item["sample_id"])
        feats = torch.stack(feats_list, dim=0)
        ids_t = torch.stack(ids_list, dim=0)
        y_norm = (labels - y_mean) / y_std

        optimizer = torch.optim.AdamW(net.parameters(), lr=1.0e-3)
        for _ in range(2):
            net.train()
            pred, aux = net.forward_with_aux({"features": feats, "sample_id": ids_t})
            loss = net.compute_loss(aux, y_norm, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            net.on_epoch_end()

        net.eval()
        checkpoint = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "method": method,
            "input_signature": train_ds.input_signature,
            "native_input_signature": None,
            "input_shape": list(train_ds.input_shape),
            "seed": seed,
            "model_state": net.state_dict(),
            "dataset_name": dataset_name,
            "model_name": model_name,
            "model_config": serialize_model_config(cfg),
            "target_mean_km": y_mean,
            "target_std_km": y_std,
            "loss_space": "km",
            "huber_beta": 0.5,
            "input_normalized_per_sample": False,
            "split_mode": "dataset_train_periodic_blocked_split",
            "val_split_mode": "periodic_blocked",
            "val_gap_s": val_gap_s,
            "train_subsample_stride": stride,
            "source_h5_paths": override_source_h5_paths
            if override_source_h5_paths is not None
            else [str(train_h5)],
            "train_indices": list(train_indices),
            "val_indices": [],
            "epoch": 2,
        }
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, ckpt_path)
        return checkpoint
    finally:
        train_ds.close()


class DiagnoseBridgeProtoTests(unittest.TestCase):
    def test_layer_isolation_and_no_forbidden_imports_or_strings(self) -> None:
        source_text = DIAGNOSE_SOURCE_PATH.read_text(encoding="utf-8")
        forbidden_token = "Origin" + "data"
        self.assertNotIn(forbidden_token, source_text)
        tree = ast.parse(source_text, filename=str(DIAGNOSE_SOURCE_PATH))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name.split(".")[0], "scipy")
                    self.assertFalse(alias.name.startswith("scripts.remote_workflow"))
                    if alias.name.startswith("scripts.data_processing."):
                        self.assertTrue(alias.name.rsplit(".", 1)[-1].endswith("_contract"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotEqual(node.module.split(".")[0], "scipy")
                self.assertFalse(node.module.startswith("scripts.remote_workflow"))
                if node.module == "scripts.data_processing" or node.module.startswith("scripts.data_processing."):
                    self.assertTrue(node.module.rsplit(".", 1)[-1].endswith("_contract"))

    def test_diagnose_one_scm_rbd_full_and_all_loo_flags_with_parity_and_npz(self) -> None:
        with tempfile.TemporaryDirectory(prefix="diag-bproto-") as tmp:
            root = Path(tmp)
            test_ranges = np.array(
                [0.55, 0.75, 0.92, 1.08, 1.25, 1.48, 1.62, 1.85, 2.15, 2.45, 2.75, 2.95],
                dtype=np.float32,
            )
            train_ranges = np.linspace(0.60, 2.85, 14, dtype=np.float32)

            variants = (
                ("SCM", "Full", (True, True, True, True)),
                ("RBD", "Full", (True, True, True, True)),
                ("SCM", "wo_radial_clean", (False, True, True, True)),
                ("SCM", "wo_striation_product", (True, False, True, True)),
                ("SCM", "wo_hybrid_ld", (True, True, False, True)),
                ("SCM", "wo_batch_renorm", (True, True, True, False)),
            )

            for method, variant_name, (rc, sp, ld, br) in variants:
                with self.subTest(method=method, variant=variant_name):
                    ds_dir = root / f"{method}_{variant_name}_ds"
                    train_h5 = ds_dir / f"{method}_sample_train.h5"
                    test_h5 = ds_dir / f"{method}_sample_test.h5"
                    _write_synthetic_h5(
                        train_h5,
                        method=method,
                        n_samples=14,
                        elements=4,
                        freq_bins=12,
                        ranges_km=train_ranges,
                        segment_start_idx=101,
                        time_start_s=100.5,
                        seed=200,
                    )
                    _write_synthetic_h5(
                        test_h5,
                        method=method,
                        n_samples=len(test_ranges),
                        elements=4,
                        freq_bins=12,
                        ranges_km=test_ranges,
                        segment_start_idx=501,
                        time_start_s=500.5,
                        seed=300,
                    )
                    ckpt_path = root / f"{method}_{variant_name}.pt"
                    _train_and_save_bridge_ckpt(
                        ckpt_path,
                        method=method,
                        train_h5=train_h5,
                        dataset_name=str(ds_dir),
                        use_radial_clean=rc,
                        use_striation_product=sp,
                        use_hybrid_ld_readout=ld,
                        use_batch_renorm=br,
                    )

                    out_dir = root / f"out_{method}_{variant_name}"
                    npz_path = out_dir / "weights.npz"
                    exit_code = diagnose_main(
                        [
                            "diagnose-one",
                            "--checkpoint",
                            str(ckpt_path),
                            "--output-dir",
                            str(out_dir),
                            "--save-weights-npz",
                            str(npz_path),
                            "--batch-size",
                            "5",
                            "--device",
                            "cpu",
                        ]
                    )
                    self.assertEqual(exit_code, 0)
                    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
                    self.assertEqual(summary["variant"], variant_name)
                    self.assertEqual(summary["method"], method)
                    self.assertEqual(summary["n_test_samples"], len(test_ranges))
                    self.assertLessEqual(summary["parity_max_abs_diff"], 1.0e-6)
                    self.assertEqual(summary["n_overlapping_source_segments"], 0)
                    for rb in ("[0,1)", "[1,2)", "[2,3]"):
                        self.assertIn(rb, summary["by_range_bin"])
                    for rz in ("near", "mid", "far"):
                        self.assertIn(rz, summary["by_range_zone"])
                    for rt in ("T1_near", "T2_mid", "T3_far"):
                        self.assertIn(rt, summary["by_range_tertile"])
                    self.assertIn("running_cv", summary["buffers"])
                    self.assertIn("contrast_ready", summary["buffers"])
                    self.assertIn("rho_sup_low", summary["buffers"])
                    self.assertIn("rho_sup_high", summary["buffers"])
                    self.assertIn("radial_mean", summary["buffers"])
                    self.assertIn("radial_std", summary["buffers"])
                    self.assertIn("logit_scale", summary["buffers"])

                    with (out_dir / "samples.csv").open("r", encoding="utf-8") as handle:
                        csv_rows = list(csv.DictReader(handle))
                    self.assertEqual(len(csv_rows), len(test_ranges))
                    self.assertEqual(tuple(csv_rows[0].keys()), PER_SAMPLE_COLUMNS)

                    for row in csv_rows:
                        y_nw = float(row["y_nw_km"])
                        delta_km = float(row["delta_norm_km"])
                        y_proto = float(row["y_proto_km"])
                        target_km = float(row["target_km"])
                        self.assertAlmostEqual(y_proto, y_nw + delta_km, places=5)
                        self.assertAlmostEqual(
                            float(row["convex_hull_abs_err_km"]),
                            abs(y_nw - target_km),
                            places=5,
                        )
                        self.assertGreaterEqual(float(row["eff_support"]), 1.0 - 1e-6)
                        self.assertLessEqual(float(row["eff_support"]), 14.0 + 1e-6)
                        self.assertEqual(float(row["same_segment_weight"]), 0.0)
                        if rc:
                            self.assertTrue(math.isfinite(float(row["gamma_rad"])))
                            self.assertTrue(math.isfinite(float(row["e_q"])))
                            self.assertTrue(math.isfinite(float(row["rad_penalty_mean"])))
                        else:
                            self.assertTrue(math.isnan(float(row["gamma_rad"])))
                            self.assertTrue(math.isnan(float(row["e_q"])))
                        if sp:
                            self.assertTrue(math.isfinite(float(row["psi"])))
                            self.assertTrue(math.isfinite(float(row["y_str_nw_km"])))
                            self.assertTrue(math.isfinite(float(row["gain"])))
                        else:
                            self.assertTrue(math.isnan(float(row["psi"])))
                            self.assertTrue(math.isnan(float(row["y_str_nw_km"])))
                            self.assertTrue(math.isnan(float(row["gain"])))
                        if ld:
                            self.assertTrue(math.isfinite(float(row["w_ld"])))
                            self.assertTrue(math.isfinite(float(row["y_ld_km"])))
                        else:
                            self.assertTrue(math.isnan(float(row["w_ld"])))
                            self.assertTrue(math.isnan(float(row["y_ld_km"])))

                    with np.load(npz_path) as npz:
                        w = npz["weights"]
                        self.assertEqual(w.dtype, np.float32)
                        self.assertEqual(w.shape, (len(test_ranges), 14))
                        np.testing.assert_allclose(w.sum(axis=1), np.ones(len(test_ranges)), atol=1e-5)
                        np.testing.assert_array_equal(npz["support_segment_idx"], np.arange(101, 115))
                        if rc:
                            self.assertIn("support_radial_e", npz)
                        else:
                            self.assertNotIn("support_radial_e", npz)

    def test_dataset_fallback_resolution_signature_rejection_and_parity_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="diag-fallback-") as tmp:
            root = Path(tmp)
            h5_root = root / "remote_datasets"
            variant_dir = "range_overlap_train_before_800s_gap15s_scm_testvar_abc123"
            ds_dir = h5_root / "SCM" / "cachekey_1" / "Datasets" / variant_dir
            train_h5 = ds_dir / "SCM_sample_train.h5"
            test_h5 = ds_dir / "SCM_sample_test.h5"

            train_ranges = np.linspace(0.8, 2.2, 8, dtype=np.float32)
            test_ranges = np.linspace(0.9, 2.1, 6, dtype=np.float32)
            _write_synthetic_h5(
                train_h5,
                method="SCM",
                n_samples=8,
                elements=4,
                freq_bins=12,
                ranges_km=train_ranges,
                segment_start_idx=1,
                time_start_s=1.0,
            )
            _write_synthetic_h5(
                test_h5,
                method="SCM",
                n_samples=6,
                elements=4,
                freq_bins=12,
                ranges_km=test_ranges,
                segment_start_idx=100,
                time_start_s=100.0,
            )
            ckpt_path = root / "remote_ckpt.pt"
            ckpt = _train_and_save_bridge_ckpt(
                ckpt_path,
                method="SCM",
                train_h5=train_h5,
                dataset_name=f"/nonexistent/runs/run_001/project/outputs/Datasets/{variant_dir}",
                override_source_h5_paths=[
                    f"/nonexistent/runs/run_001/project/outputs/Datasets/{variant_dir}/SCM_sample_train.h5"
                ],
            )

            # Fails without fallback roots
            with self.assertRaises(FileNotFoundError):
                diagnose_checkpoint(ckpt_path, device="cpu")

            # Resolves via --dataset-dir
            res_ddir = diagnose_checkpoint(ckpt_path, dataset_dir=ds_dir, device="cpu")
            self.assertEqual(res_ddir["summary"]["n_test_samples"], 6)
            self.assertLessEqual(res_ddir["summary"]["parity_max_abs_diff"], 1.0e-6)

            # Resolves via --h5-root
            res_h5r = diagnose_checkpoint(ckpt_path, h5_roots=[h5_root], device="cpu")
            self.assertEqual(res_h5r["summary"]["n_test_samples"], 6)

            # Signature mismatch on test HDF5 is strictly rejected
            bad_test_h5 = root / "bad_freq_test.h5"
            _write_synthetic_h5(
                bad_test_h5,
                method="SCM",
                n_samples=6,
                elements=4,
                freq_bins=12,
                ranges_km=test_ranges,
                segment_start_idx=100,
                time_start_s=100.0,
                freq_offset_hz=5.0,
            )
            with self.assertRaisesRegex(ValueError, "input signature mismatch"):
                diagnose_checkpoint(
                    ckpt_path,
                    train_h5=[train_h5],
                    test_h5=[bad_test_h5],
                    device="cpu",
                )

            # Non-BridgeProtoNet checkpoint is rejected
            non_bridge_ckpt = dict(ckpt)
            non_bridge_ckpt["model_name"] = "scm_complex_cnn_range"
            non_bridge_path = root / "non_bridge.pt"
            torch.save(non_bridge_ckpt, non_bridge_path)
            with self.assertRaisesRegex(ValueError, "does not match requested"):
                diagnose_checkpoint(non_bridge_path, dataset_dir=ds_dir, device="cpu")

            # Parity failure raises RuntimeError
            with patch(
                "scripts.network_training.neural.models.complex_bridge_proto_net.ComplexBridgeProtoNet.forward",
                return_value=torch.full((6, 1), 99.0),
            ):
                with self.assertRaisesRegex(RuntimeError, "parity check failed"):
                    diagnose_checkpoint(ckpt_path, dataset_dir=ds_dir, device="cpu")

    def test_diagnose_manifest_and_five_task84_analyses(self) -> None:
        with tempfile.TemporaryDirectory(prefix="diag-manifest-") as tmp:
            root = Path(tmp)
            runs_root = root / "runs"
            out_dir = root / "manifest_out"
            weights_dir = root / "weights_out"

            def _make_run(
                run_id: str,
                *,
                method: str,
                freq_bins: int,
                stride: int,
                val_gap_s: float,
                seed: int,
                use_radial_clean: bool = True,
                override_rho_sup: float | None = None,
            ) -> Path:
                ds_dir = runs_root / run_id / "project" / "outputs" / "Datasets" / f"ds_{method}_{freq_bins}"
                train_h5 = ds_dir / f"{method}_train.h5"
                test_h5 = ds_dir / f"{method}_test.h5"
                n_train = 12 if stride == 1 else 6
                _write_synthetic_h5(
                    train_h5,
                    method=method,
                    n_samples=n_train,
                    elements=4,
                    freq_bins=freq_bins,
                    ranges_km=np.linspace(0.65, 2.65, n_train, dtype=np.float32),
                    segment_start_idx=1,
                    time_start_s=1.0,
                    seed=seed,
                )
                _write_synthetic_h5(
                    test_h5,
                    method=method,
                    n_samples=9,
                    elements=4,
                    freq_bins=freq_bins,
                    ranges_km=np.array([0.7, 0.9, 1.1, 1.3, 1.5, 1.8, 2.1, 2.4, 2.7], dtype=np.float32),
                    segment_start_idx=200,
                    time_start_s=200.0,
                    seed=seed + 1000,
                )
                model_name = resolve_selection(method, "complex_BridgeProtoNet")["model"]
                ckpt_path = (
                    runs_root
                    / run_id
                    / "project"
                    / "outputs"
                    / "networks_results"
                    / method
                    / model_name
                    / "train_outputs"
                    / f"ds_best_0101_000001.pt"
                )
                _train_and_save_bridge_ckpt(
                    ckpt_path,
                    method=method,
                    train_h5=train_h5,
                    dataset_name=str(ds_dir),
                    use_radial_clean=use_radial_clean,
                    stride=stride,
                    val_gap_s=val_gap_s,
                    seed=seed,
                    override_rho_sup=override_rho_sup,
                )
                metrics_path = runs_root / run_id / "reports" / "metrics.json"
                metrics_path.parent.mkdir(parents=True, exist_ok=True)
                metrics_path.write_text(
                    json.dumps(
                        {
                            "status": "PASS",
                            "metrics": [
                                {
                                    "method": method,
                                    "model": model_name,
                                    "checkpoint": str(ckpt_path),
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                return ckpt_path

            slots = []
            # Q1@100% (f22, s1, before, SCM, stride=1): Full & wo_radial_clean
            for variant, rc in (("complex_BridgeProtoNet", True), ("bproto_wo_radial_clean", False)):
                rid = f"run_q1_s1_{variant}"
                _make_run(rid, method="SCM", freq_bins=22, stride=1, val_gap_s=1.0, seed=2026, use_radial_clean=rc, override_rho_sup=1.0)
                slots.append({
                    "topic": "topic06", "quadrant": "Q1", "method": "SCM",
                    "network": "complex_BridgeProtoNet", "variant": variant,
                    "seed": 2026, "stride": 1, "batch_size": 64, "run_id": rid,
                })
            # Q4@12.5% (f64, s9, after, SCM, stride=8): Full & wo_radial_clean
            for variant, rc in (("complex_BridgeProtoNet", True), ("bproto_wo_radial_clean", False)):
                rid = f"run_q4_s8_{variant}"
                _make_run(rid, method="SCM", freq_bins=64, stride=8, val_gap_s=9.0, seed=2026, use_radial_clean=rc, override_rho_sup=0.0)
                slots.append({
                    "topic": "topic06", "quadrant": "Q4", "method": "SCM",
                    "network": "complex_BridgeProtoNet", "variant": variant,
                    "seed": 2026, "stride": 8, "batch_size": 64, "run_id": rid,
                })
            # Topic 07 s1 vs s9 matched at identical rho_sup = 0.6907 (mid) and 1.0 / 0.0 across f22/f64 x s1/s9
            for bw, fbins in (("f22", 22), ("f64", 64)):
                for win, gap in (("s1", 1.0), ("s9", 9.0)):
                    rid = f"run_{bw}_{win}_rho069"
                    _make_run(rid, method="SCM", freq_bins=fbins, stride=2, val_gap_s=gap, seed=2026, use_radial_clean=True, override_rho_sup=0.6907)
                    slots.append({
                        "topic": "topic07", "bandwidth": bw, "window": win,
                        "direction": "before", "method": "SCM",
                        "network": "complex_BridgeProtoNet", "seed": 2026,
                        "stride": 2, "batch_size": 16, "run_id": rid,
                    })
            # Non-BridgeProtoNet slot should be skipped cleanly by default
            slots.append({
                "topic": "topic06", "quadrant": "Q1", "method": "SCM",
                "network": "complex_CNN", "seed": 2026, "stride": 1, "batch_size": 64,
                "run_id": "ignored_cnn_run",
            })

            manifest_a = root / "manifest_a.json"
            manifest_b = root / "manifest_b.json"
            manifest_a.write_text(json.dumps({"slots": slots[:5]}), encoding="utf-8")
            # Duplicate first slot in manifest_b to verify deduplication
            manifest_b.write_text(json.dumps({"slots": [slots[0], *slots[5:]]}), encoding="utf-8")

            rc_code = diagnose_main(
                [
                    "diagnose-manifest",
                    "--manifest",
                    str(manifest_a),
                    str(manifest_b),
                    "--output-dir",
                    str(out_dir),
                    "--runs-root",
                    str(runs_root),
                    "--save-weights-dir",
                    str(weights_dir),
                    "--weights-filter",
                    "Q4@12.5%",
                    "--infer-batch-size",
                    "4",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(rc_code, 0)
            t84 = json.loads((out_dir / "task84_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(t84["n_diagnosed_runs"], 8)
            self.assertLessEqual(t84["max_parity_abs_diff"], 1.0e-6)

            # Verify filtered weights export saved only Q4@12.5% runs (2 runs: Full & wo_radial_clean)
            saved_npz = sorted(p.name for p in weights_dir.glob("*.npz"))
            self.assertEqual(
                saved_npz,
                ["run_q4_s8_bproto_wo_radial_clean_weights.npz", "run_q4_s8_complex_BridgeProtoNet_weights.npz"],
            )

            a1 = json.loads((out_dir / "analysis_1_radial_clean_q4_vs_q1.json").read_text(encoding="utf-8"))
            self.assertGreater(len(a1["rows"]), 0)
            self.assertGreater(len(a1["paired_contrasts"]), 0)
            paired_quads = {(r["quadrant"], r["stride"]) for r in a1["paired_contrasts"]}
            self.assertIn(("Q1", 1), paired_quads)
            self.assertIn(("Q4", 8), paired_quads)

            a2 = json.loads((out_dir / "analysis_2_contrast_striation_scales.json").read_text(encoding="utf-8"))
            bw_win_cells = {(r["bandwidth"], r["window"]) for r in a2["rows"] if r["group_level"] == "bw_x_window"}
            self.assertEqual(bw_win_cells, {("f22", "s1"), ("f22", "s9"), ("f64", "s1"), ("f64", "s9")})

            a3 = json.loads((out_dir / "analysis_3_regime_saturation.json").read_text(encoding="utf-8"))
            self.assertGreater(len(a3["rows"]), 0)

            a4 = json.loads((out_dir / "analysis_4_attention_structure.json").read_text(encoding="utf-8"))
            self.assertGreater(len(a4["rows"]), 0)

            a5 = json.loads((out_dir / "analysis_5_s1_vs_s9_matched_rho_sup.json").read_text(encoding="utf-8"))
            exact_rows = [r for r in a5["rows"] if r["match_mode"] == "same_cell_exact_rho"]
            self.assertEqual(len(exact_rows), 2)  # f22 and f64 matched at rho_sup=0.6907
            for row in exact_rows:
                self.assertAlmostEqual(row["delta_rho_sup_s9_minus_s1_mean"], 0.0, places=5)
                self.assertTrue(math.isfinite(row["delta_w_ld_s9_minus_s1_mean"]))
                self.assertTrue(math.isfinite(row["delta_psi_s9_minus_s1_mean"]))
                self.assertTrue(math.isfinite(row["delta_gamma_rad_s9_minus_s1_mean"]))
                self.assertTrue(math.isfinite(row["delta_abs_err_km_s9_minus_s1_mean"]))

            # Also check direct unit calls to analysis builders return matching schema
            diag_runs = json.loads((out_dir / "run_diagnostics.json").read_text(encoding="utf-8"))["runs"]
            self.assertEqual(len(build_analysis_1_radial_clean(diag_runs)["rows"]), len(a1["rows"]))
            self.assertEqual(len(build_analysis_2_contrast_striation(diag_runs)["rows"]), len(a2["rows"]))
            self.assertEqual(len(build_analysis_3_regime_saturation(diag_runs)["rows"]), len(a3["rows"]))
            self.assertEqual(len(build_analysis_4_attention_structure(diag_runs)["rows"]), len(a4["rows"]))
            self.assertEqual(len(build_analysis_5_s1_vs_s9_matched_rho_sup(diag_runs)["rows"]), len(a5["rows"]))

    def test_diagnose_one_factor_logits_explicit_and_auto_queries(self) -> None:
        with tempfile.TemporaryDirectory(prefix="diag-factors-") as tmp:
            root = Path(tmp)
            test_ranges = np.array(
                [0.55, 0.78, 0.96, 1.10, 1.24, 1.45, 1.60, 1.82, 2.10, 2.40, 2.70, 2.92],
                dtype=np.float32,
            )
            train_ranges = np.linspace(0.60, 2.85, 14, dtype=np.float32)

            ds_dir = root / "SCM_factor_ds"
            train_h5 = ds_dir / "SCM_sample_train.h5"
            test_h5 = ds_dir / "SCM_sample_test.h5"
            _write_synthetic_h5(
                train_h5,
                method="SCM",
                n_samples=14,
                elements=4,
                freq_bins=12,
                ranges_km=train_ranges,
                segment_start_idx=101,
                time_start_s=100.5,
                seed=210,
            )
            _write_synthetic_h5(
                test_h5,
                method="SCM",
                n_samples=len(test_ranges),
                elements=4,
                freq_bins=12,
                ranges_km=test_ranges,
                segment_start_idx=501,
                time_start_s=500.5,
                seed=310,
            )

            expected_keys = {
                "query_indices",
                "query_target_km",
                "query_pred_km",
                "query_abs_err_km",
                "query_y_nw_km",
                "query_y_proto_km",
                "query_y_ld_km",
                "query_w_ld",
                "query_psi",
                "query_gamma_rad",
                "query_segment_idx",
                "query_window_center_s",
                "support_ids",
                "support_range_km",
                "support_segment_idx",
                "support_window_center_s",
                "dir_logits",
                "rad_penalty",
                "str_logits_contrib",
                "total_logits",
                "weights",
                "use_radial_clean",
                "use_striation_product",
                "factor_reconstruction_max_abs_diff",
                "softmax_weights_max_abs_diff",
                "parity_max_abs_diff",
            }

            variants = (
                ("Full", True, True),
                ("wo_radial_clean", False, True),
                ("wo_striation_product", True, False),
            )
            for variant_name, rc, sp in variants:
                with self.subTest(variant=variant_name):
                    ckpt_path = root / f"SCM_{variant_name}.pt"
                    _train_and_save_bridge_ckpt(
                        ckpt_path,
                        method="SCM",
                        train_h5=train_h5,
                        dataset_name=str(ds_dir),
                        use_radial_clean=rc,
                        use_striation_product=sp,
                        use_hybrid_ld_readout=True,
                        use_batch_renorm=True,
                    )

                    # Explicit non-sorted --query-indices preserves caller order
                    explicit_dir = root / f"out_explicit_{variant_name}"
                    explicit_npz = explicit_dir / "factors_explicit.npz"
                    explicit_json = explicit_dir / "factors_explicit.json"
                    exit_code = diagnose_main(
                        [
                            "diagnose-one",
                            "--checkpoint",
                            str(ckpt_path),
                            "--output-dir",
                            str(explicit_dir),
                            "--save-factor-logits",
                            str(explicit_npz),
                            "--save-factor-logits-json",
                            str(explicit_json),
                            "--query-indices",
                            "9",
                            "2",
                            "5",
                            "--batch-size",
                            "4",
                            "--device",
                            "cpu",
                        ]
                    )
                    self.assertEqual(exit_code, 0)
                    self.assertTrue(explicit_npz.is_file())
                    self.assertTrue(explicit_json.is_file())

                    with np.load(explicit_npz) as npz:
                        self.assertEqual(set(npz.files), expected_keys)
                        np.testing.assert_array_equal(npz["query_indices"], np.array([9, 2, 5], dtype=np.int64))
                        self.assertEqual(npz["query_indices"].dtype, np.int64)
                        self.assertEqual(npz["query_segment_idx"].dtype, np.int64)
                        self.assertEqual(npz["support_ids"].dtype, np.int64)
                        self.assertEqual(npz["support_segment_idx"].dtype, np.int64)
                        for mat_key in ("dir_logits", "rad_penalty", "str_logits_contrib", "total_logits", "weights"):
                            self.assertEqual(npz[mat_key].shape, (3, 14))
                            self.assertEqual(npz[mat_key].dtype, np.float64)
                        self.assertEqual(bool(npz["use_radial_clean"]), rc)
                        self.assertEqual(bool(npz["use_striation_product"]), sp)
                        if not rc:
                            np.testing.assert_array_equal(npz["rad_penalty"], np.zeros((3, 14), dtype=np.float64))
                        if not sp:
                            np.testing.assert_array_equal(npz["str_logits_contrib"], np.zeros((3, 14), dtype=np.float64))

                        recon = npz["dir_logits"] - npz["rad_penalty"] + npz["str_logits_contrib"]
                        np.testing.assert_allclose(recon, npz["total_logits"], rtol=1.0e-6, atol=1.0e-6)
                        max_logit_mag = float(np.max(np.abs(npz["total_logits"])))
                        self.assertLessEqual(
                            float(npz["factor_reconstruction_max_abs_diff"]),
                            1.0e-6 + 1.0e-6 * max_logit_mag,
                        )
                        self.assertLessEqual(float(npz["softmax_weights_max_abs_diff"]), 1.0e-6)
                        self.assertLessEqual(float(npz["parity_max_abs_diff"]), 1.0e-6)
                        np.testing.assert_allclose(npz["weights"].sum(axis=1), np.ones(3), atol=1.0e-6)
                        np.testing.assert_allclose(
                            npz["query_target_km"],
                            test_ranges[[9, 2, 5]].astype(np.float64),
                            atol=1.0e-6,
                        )

                    meta = json.loads(explicit_json.read_text(encoding="utf-8"))
                    self.assertEqual(meta["variant"], variant_name)
                    self.assertEqual(meta["query_selection_mode"], "explicit")
                    self.assertEqual(meta["query_indices"], [9, 2, 5])
                    self.assertEqual(meta["n_support"], 14)
                    self.assertEqual(meta["n_selected_queries"], 3)
                    self.assertEqual(len(meta["selected_queries"]), 3)
                    self.assertLessEqual(
                        meta["factor_reconstruction_max_abs_diff"],
                        1.0e-6 + 1.0e-6 * max_logit_mag,
                    )
                    self.assertLessEqual(meta["factor_reconstruction_f32_max_abs_diff"], 1.0e-6)
                    self.assertLessEqual(meta["softmax_weights_max_abs_diff"], 1.0e-6)
                    self.assertLessEqual(meta["parity_max_abs_diff"], 1.0e-6)

            # Auto-selected queries (no --query-indices) span near/mid/far with K=5
            full_ckpt = root / "SCM_Full.pt"
            auto_npz = root / "out_auto" / "factors_auto.npz"
            auto_json = root / "out_auto" / "factors_auto.json"
            exit_code = diagnose_main(
                [
                    "diagnose-one",
                    "--checkpoint",
                    str(full_ckpt),
                    "--save-factor-logits",
                    str(auto_npz),
                    "--save-factor-logits-json",
                    str(auto_json),
                    "--batch-size",
                    "5",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(exit_code, 0)
            with np.load(auto_npz) as npz:
                self.assertEqual(npz["query_indices"].shape, (5,))
                self.assertEqual(len(set(npz["query_indices"].tolist())), 5)
                self.assertEqual(npz["total_logits"].shape, (5, 14))
                auto_max_logit_mag = float(np.max(np.abs(npz["total_logits"])))
                self.assertLessEqual(
                    float(npz["factor_reconstruction_max_abs_diff"]),
                    1.0e-6 + 1.0e-6 * auto_max_logit_mag,
                )
                self.assertLessEqual(float(npz["softmax_weights_max_abs_diff"]), 1.0e-6)
                self.assertLessEqual(float(npz["parity_max_abs_diff"]), 1.0e-6)
            auto_meta = json.loads(auto_json.read_text(encoding="utf-8"))
            self.assertEqual(auto_meta["query_selection_mode"], "auto_quantiles")
            zones = {q["range_zone"] for q in auto_meta["selected_queries"]}
            self.assertEqual(zones, {"near", "mid", "far"})

            # Validation errors: --query-indices or --save-factor-logits-json without --save-factor-logits
            with self.assertRaisesRegex(ValueError, "--query-indices requires --save-factor-logits"):
                diagnose_main(
                    [
                        "diagnose-one",
                        "--checkpoint",
                        str(full_ckpt),
                        "--query-indices",
                        "0",
                        "1",
                        "--device",
                        "cpu",
                    ]
                )
            with self.assertRaisesRegex(ValueError, "--save-factor-logits-json requires --save-factor-logits"):
                diagnose_main(
                    [
                        "diagnose-one",
                        "--checkpoint",
                        str(full_ckpt),
                        "--save-factor-logits-json",
                        str(root / "orphan.json"),
                        "--device",
                        "cpu",
                    ]
                )
            # Out-of-range and duplicate --query-indices
            for bad_args, pattern in (
                (["-1"], "non-negative|out of range"),
                (["12"], "out of range"),
                (["2", "5", "2"], "Duplicate index"),
            ):
                with self.subTest(bad_args=bad_args):
                    with self.assertRaisesRegex(ValueError, pattern):
                        diagnose_main(
                            [
                                "diagnose-one",
                                "--checkpoint",
                                str(full_ckpt),
                                "--save-factor-logits",
                                str(root / "bad.npz"),
                                "--query-indices",
                                *bad_args,
                                "--device",
                                "cpu",
                            ]
                        )
            with self.assertRaisesRegex(ValueError, "non-empty"):
                diagnose_checkpoint(
                    full_ckpt,
                    return_factor_logits=True,
                    factor_query_indices=[],
                    device="cpu",
                )
            with self.assertRaisesRegex(ValueError, "return_factor_logits=True"):
                diagnose_checkpoint(
                    full_ckpt,
                    return_factor_logits=False,
                    factor_query_indices=[0],
                    device="cpu",
                )

    def test_representative_query_selection_edge_cases_and_consistency_guards(self) -> None:
        # Small test set (n < 5) deduplicates cleanly
        small = np.array([2.0, 0.8, 1.4], dtype=np.float64)
        sel_small = _select_representative_query_indices(small)
        self.assertEqual(sel_small, [1, 2, 0])

        # Skewed test set (18 near, 1 mid, 1 far) still represents all three zones
        skewed = np.concatenate(
            [
                np.linspace(0.55, 1.10, 18, dtype=np.float64),
                np.array([1.40, 2.05], dtype=np.float64),
            ]
        )
        sel_skewed = _select_representative_query_indices(skewed)
        self.assertEqual(len(sel_skewed), 5)
        self.assertEqual(len(set(sel_skewed)), 5)
        self.assertIn(18, sel_skewed)  # mid sample included
        self.assertIn(19, sel_skewed)  # far sample included

        # Consistency guard raises RuntimeError on factor mismatch or softmax mismatch
        dir_l = np.array([[2.0, 1.0, 0.5]], dtype=np.float64)
        rad_p = np.array([[0.1, 0.2, 0.3]], dtype=np.float64)
        str_c = np.array([[0.4, -0.1, 0.2]], dtype=np.float64)
        tot_l = dir_l - rad_p + str_c
        shifted = tot_l - np.max(tot_l, axis=1, keepdims=True)
        w_ok = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)

        d64, d32, sw = _verify_factor_logits_consistency(dir_l, rad_p, str_c, tot_l, w_ok)
        self.assertLessEqual(d64, 1.0e-6)
        self.assertLessEqual(d32, 1.0e-6)
        self.assertLessEqual(sw, 1.0e-6)

        with self.assertRaisesRegex(RuntimeError, "reconstruction check failed"):
            _verify_factor_logits_consistency(dir_l, rad_p, str_c, tot_l + 1.0e-3, w_ok)
        with self.assertRaisesRegex(RuntimeError, "softmax weight parity check failed"):
            _verify_factor_logits_consistency(dir_l, rad_p, str_c, tot_l, w_ok + 1.0e-3)


if __name__ == "__main__":
    unittest.main()
