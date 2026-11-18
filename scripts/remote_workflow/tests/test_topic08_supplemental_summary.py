"""Pure-stdlib unit tests for Topic 08 supplemental auditor and summarizer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.network_training.catalog import resolve_selection
from scripts.remote_workflow.topic06_bridge_sota_summary import (
    sha256_bytes,
    subsampled_endpoint_count,
)
from scripts.remote_workflow.topic08_supplemental_summary import (
    DEFAULT_TOPIC06_LEDGER,
    DEFAULT_TOPIC07_LEDGER,
    EXPECTED_PARAMETER_COUNTS,
    EXPECTED_TOPIC08_SLOTS,
    FROZEN_Q_CACHE_KEYS,
    assert_safe_output_dir,
    build_ledger_from_dispatch_state,
    expected_topic08_slot_keys,
    summarize_topic08,
)

_INV_A = [{"path": "scripts/remote_workflow/config.py", "size": 100, "sha256": "a" * 64}]
_INV_B = [{"path": "scripts/remote_workflow/config.py", "size": 100, "sha256": "b" * 64}]
SHA_A = sha256_bytes(json.dumps(_INV_A, sort_keys=True, separators=(",", ":")).encode("utf-8"))
SHA_B = sha256_bytes(json.dumps(_INV_B, sort_keys=True, separators=(",", ":")).encode("utf-8"))
SYNTH_BASE_WINDOWS = {"Q1": 32, "Q2": 32, "Q3": 32, "Q4": 32, "Q5": 32}
SYNTH_TEST_WINDOWS = {"Q1": 6, "Q2": 6, "Q3": 6, "Q4": 6, "Q5": 6}
SYNTH_VAL_WINDOWS = {"Q1": 8, "Q2": 8, "Q3": 8, "Q4": 8, "Q5": 8}
SYNTH_EPOCHS = 10


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _mae_for_cell(quadrant: str, variant: str, batch_size: int, stride: int, seed: int) -> float:
    """Deterministic synthetic MAE (km) yielding non-trivial factorial & LOO deltas."""
    q_off = {"Q1": 0.010, "Q2": 0.025, "Q3": -0.005, "Q4": -0.015, "Q5": 0.015}[quadrant]
    v_off = {
        "complex_BridgeProtoNet": 0.080,
        "bproto_wo_batch_renorm": 0.084 if batch_size == 16 else 0.083,
        "bproto_wo_radial_clean": 0.081,
        "bproto_wo_striation_product": 0.092,
        "bproto_wo_hybrid_ld": 0.086,
        "wo_bc_backbone": 0.090 if batch_size == 64 else 0.094,
        "audio_ProtoKernelNet": 0.095,
        "complex_ConformerProtoNet": 0.110,
        "complex_FreqConformer_LD": 0.084 if stride == 1 else (0.125 if batch_size == 64 else 0.095),
        "complex_FreqResNet": 0.105,
        "complex_CNN": 0.112,
    }[variant]
    st_off = {1: 0.0, 2: 0.003, 4: 0.008, 8: 0.014}[stride]
    bs_off = -0.003 if (variant == "complex_BridgeProtoNet" and batch_size == 16) else 0.0
    sd_off = (seed - 2026) * 0.001
    return round(max(0.020, v_off + q_off + st_off + bs_off + sd_off), 6)


def _create_synthetic_run(
    runs_root: Path,
    *,
    run_id: str,
    quadrant: str,
    method: str,
    variant: str,
    network: str,
    batch_size: int,
    stride: int,
    seed: int,
    source_sha256: str = SHA_A,
    data_generation_status: str = "SKIP",
    reused: bool = True,
    method_cache_key: str | None = None,
) -> None:
    run_dir = runs_root / run_id
    model = resolve_selection(method, network)["model"]
    train_n = subsampled_endpoint_count(SYNTH_BASE_WINDOWS[quadrant], stride)
    val_n = SYNTH_VAL_WINDOWS[quadrant]
    test_n = SYNTH_TEST_WINDOWS[quadrant]
    cache_key = method_cache_key if method_cache_key is not None else FROZEN_Q_CACHE_KEYS[quadrant][1]

    # Build deterministic prediction CSV with exact Near / Mid / Far samples (2 each = 6).
    mae_target = _mae_for_cell(quadrant, variant, batch_size, stride, seed)
    trues = [1.00, 1.05, 1.35, 1.45, 1.80, 1.90]
    biases = [mae_target, -mae_target, mae_target, -mae_target, mae_target, -mae_target]
    preds = [t + b for t, b in zip(trues, biases)]
    errs = [p - t for p, t in zip(preds, trues)]
    abs_errs = [abs(e) for e in errs]
    rmse = (sum(e * e for e in errs) / len(errs)) ** 0.5
    bias = sum(errs) / len(errs)
    deb_rmse = max(0.0, rmse * rmse - bias * bias) ** 0.5
    sorted_abs = sorted(abs_errs)
    p95 = sorted_abs[int(0.95 * (len(sorted_abs) - 1))]
    indices = [10, 20, 30, 40, 50, 60]

    pred_csv = run_dir / f"project/outputs/networks_results/{method}/{model}/test_outputs/ds_predictions_0101_000001.csv"
    pred_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_lines = ["sample,source_segment_idx,window_center_s,pred_range_km,true_range_km,abs_error_km"]
    for sample_idx, (seg_idx, t, p, err) in enumerate(zip(indices, trues, preds, abs_errs)):
        csv_lines.append(f"{sample_idx},{seg_idx},{float(seg_idx):.6f},{p:.6f},{t:.6f},{err:.6f}")
    pred_csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    # Model config flags aligned with variant
    training_flags: dict[str, object] = {}
    model_cfg: dict[str, object] = {
        "epochs": SYNTH_EPOCHS,
        "batch_size": batch_size,
        "val_split_mode": "periodic_blocked",
    }
    if network == "complex_BridgeProtoNet":
        flags = {
            "complex_BridgeProtoNet": (True, True, True, True),
            "bproto_wo_radial_clean": (False, True, True, True),
            "bproto_wo_striation_product": (True, False, True, True),
            "bproto_wo_hybrid_ld": (True, True, False, True),
            "bproto_wo_batch_renorm": (True, True, True, False),
        }[variant]
        model_cfg.update({
            "use_radial_clean": flags[0],
            "use_striation_product": flags[1],
            "use_hybrid_ld_readout": flags[2],
            "use_batch_renorm": flags[3],
        })
        training_flags.update({
            "bproto_radial_clean": flags[0],
            "bproto_striation_product": flags[1],
            "bproto_hybrid_ld_readout": flags[2],
            "bproto_batch_renorm": flags[3],
        })
    elif network == "complex_ConformerProtoNet":
        model_cfg.update({
            "use_striation_branch": True,
            "use_contrast_calibration": True,
            "use_memory_rnc": True,
            "use_multiscale_tangent": True,
        })
    elif network == "audio_ProtoKernelNet":
        is_ba = variant == "wo_bc_backbone"
        model_cfg.update({
            "use_bc_backbone": not is_ba,
            "use_filter_mix": True,
            "use_rnc_loss": True,
            "use_local_residual": True,
        })
        if is_ba:
            training_flags["proto_bc_backbone"] = False

    param_count = EXPECTED_PARAMETER_COUNTS.get((method, variant), 100000)
    metric_entry = {
        "method": method,
        "model": model,
        "architecture": network,
        "epochs": SYNTH_EPOCHS,
        "seed": seed,
        "batch_size": batch_size,
        "train_subsample_stride": stride,
        "val_split_mode": "periodic_blocked",
        "train_sample_count": train_n,
        "val_sample_count": val_n,
        "samples": test_n,
        "source_segment_indices": indices,
        "mae_km": mae_target,
        "rmse_km": rmse,
        "bias_km": bias,
        "debiased_rmse_km": deb_rmse,
        "p95_abs_km": p95,
        "max_error_km": max(abs_errs),
        "mape_pct": 100.0 * sum(a / t for a, t in zip(abs_errs, trues)) / len(trues),
    }

    req_config = {
        "validation": {"seed": seed, "device": "cuda:0"},
        "training": {
            "epochs": SYNTH_EPOCHS,
            "batch_size": batch_size,
            "predict_batch_size": 64,
            "train_subsample_stride": stride,
            "val_split_mode": "periodic_blocked",
            **training_flags,
        },
        "dataset": {"train_side": "before" if quadrant in {"Q1", "Q3", "Q5"} else "after"},
    }
    cfg_sha = sha256_bytes(json.dumps(req_config, sort_keys=True).encode("utf-8"))

    _write_json(
        run_dir / "manifest.json",
        {
            "schema_version": 1,
            "pack": "base_pack",
            "run_id": run_id,
            "source_sha256": source_sha256,
            "config_sha256": cfg_sha,
            "files": _INV_A if source_sha256 == SHA_A else _INV_B,
        },
    )
    _write_json(
        run_dir / "resolved_config.json",
        {"config": req_config},
    )
    _write_json(
        run_dir / "dataset_manifest.json",
        {
            "pack": "base_pack",
            "split_mode": "periodic_blocked",
            "train_windows": train_n,
            "test_windows": test_n,
        },
    )
    _write_json(
        run_dir / "request.json",
        {"schema_version": 1, "pack": "base_pack", "run_id": run_id, "suite": "selected", "config": req_config},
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
    _write_json(run_dir / "reports/metrics.json", {"schema_version": 1, "status": "PASS", "metrics": [metric_entry]})
    _write_json(
        run_dir / "delivery-verification.json",
        {"schema_version": 1, "status": "PASS", "run_id": run_id, "scope": "visualization_manifest_files", "files_verified": 1},
    )
    _write_json(
        run_dir / f"project/outputs/networks_results/{method}/{model}/train_outputs/ds_summary_0101_000001.json",
        {
            "method": method,
            "model_name": model,
            "seed": seed,
            "start_epoch": 1,
            "end_epoch": SYNTH_EPOCHS,
            "batch_size": batch_size,
            "train_subsample_stride": stride,
            "val_split_mode": "periodic_blocked",
            "train_sample_count": train_n,
            "val_sample_count": val_n,
            "parameter_count": param_count,
            "model_config": model_cfg,
            "train_indices": list(range(train_n)),
            "val_indices": list(range(train_n, train_n + val_n)),
        },
    )
    _write_json(
        run_dir / f"project/outputs/networks_results/{method}/{model}/train_outputs/ds_history_0101_000001.json",
        [{"epoch": ep + 1, "train_loss": 0.1, "val_rmse_km": mae_target} for ep in range(SYNTH_EPOCHS)],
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
            "seed": seed,
            "source_sha256": source_sha256,
            "config_sha256": cfg_sha,
            "checks": [
                {"name": "snapshot_integrity", "status": "PASS", "result": {"source_sha256": source_sha256}},
                {"name": "data_generation", "status": data_generation_status, "detail": "Reused hash-verified dataset"},
                {"name": "dataset_contract", "status": "PASS"},
                {"name": f"evaluate_{method}_{model}", "status": "PASS"},
            ],
            "dataset_cache": {
                "reused": reused,
                "generated_methods": [] if reused else [method],
                "reused_methods": {method: "upstream-producer-run"} if reused else {},
                "method_cache_keys": {method: cache_key},
            },
            "metrics": [metric_entry],
        },
    )


def _build_fixture_tree(root: Path, *, sha_override_first: str | None = None, dg_override_first: str | None = None, cache_key_override_first: str | None = None, drop_last_slot: bool = False) -> tuple[Path, Path, Path, Path]:
    runs_root = root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    quad_methods = (("Q1", "SCM"), ("Q2", "SCM"), ("Q3", "SCM"), ("Q4", "SCM"), ("Q5", "RBD"))
    seeds = (2026, 2027, 2028)

    t06_slots = []
    # Minimal Topic 06 baseline covering:
    # - complex_BridgeProtoNet Full @ bs=64 & bs=16 across 100%, 50%, 25%, 12.5%
    # - bproto LOO @ bs=64 across 100% & 12.5% (+ 25% bs=16 wo_batch_renorm & 12.5% bs=16 wo_batch_renorm)
    # - Bridge A @ bs=64 (100,50,25,12.5) and bs=16 (25,12.5)
    # - complex_FreqConformer_LD @ bs=64 (100,50,25,12.5) and bs=16 (25,12.5)
    # - complex_CNN @ bs=64 (100% Q1-Q5 + SPARSE 12.5% Q5 ONLY to verify the 100%-only guard!)
    t06_specs = [
        ("complex_BridgeProtoNet", "complex_BridgeProtoNet", 64, (1, 2, 4, 8), "main_bs64", "PartA1"),
        ("complex_BridgeProtoNet", "complex_BridgeProtoNet", 16, (1, 2, 4, 8), "main_bs16", "PartA2"),
        ("bproto_wo_radial_clean", "complex_BridgeProtoNet", 64, (1, 8), "bproto_ablation", "PartB"),
        ("bproto_wo_striation_product", "complex_BridgeProtoNet", 64, (1, 8), "bproto_ablation", "PartB"),
        ("bproto_wo_hybrid_ld", "complex_BridgeProtoNet", 64, (1, 8), "bproto_ablation", "PartB"),
        ("bproto_wo_batch_renorm", "complex_BridgeProtoNet", 64, (1, 8), "bproto_ablation", "PartB"),
        ("bproto_wo_batch_renorm", "complex_BridgeProtoNet", 16, (4, 8), "renorm_factorial", "PartC"),
        ("wo_bc_backbone", "audio_ProtoKernelNet", 64, (1, 2, 4, 8), "bridge_a", "Part05_A1"),
        ("wo_bc_backbone", "audio_ProtoKernelNet", 16, (4, 8), "bridge_a", "Part05_A2"),
        ("complex_FreqConformer_LD", "complex_FreqConformer_LD", 64, (1, 2, 4, 8), "main_matrix", "Part03_A2"),
        ("complex_FreqConformer_LD", "complex_FreqConformer_LD", 16, (4, 8), "batch_sensitivity", "Part04_C"),
        ("complex_CNN", "complex_CNN", 64, (1,), "main_matrix", "Part03_A1"),
    ]
    cnt = 0
    for var, net, bs, strides, grp, part in t06_specs:
        for q, m in quad_methods:
            for st in strides:
                for sd in seeds:
                    cnt += 1
                    rid = f"t06-{cnt:04d}-{q}-{var}-bs{bs}-s{st}-{sd}"
                    _create_synthetic_run(runs_root, run_id=rid, quadrant=q, method=m, variant=var, network=net, batch_size=bs, stride=st, seed=sd)
                    t06_slots.append({
                        "quadrant": q, "method": m, "network": net, "variant": var,
                        "seed": sd, "stride": st, "batch_size": bs, "group": grp,
                        "topic": (
                            "topic06"
                            if (part.startswith("PartA") or part in {"PartB", "PartC"})
                            else ("topic05" if part.startswith("Part05") else ("topic04" if part.startswith("Part04") else "topic03"))
                        ),
                        "part": part, "run_id": rid,
                    })
    # Add sparse Q5-only complex_CNN slots at 12.5% (must never leak as Q1-Q5!)
    for sd in seeds:
        cnt += 1
        rid = f"t06-{cnt:04d}-Q5-complex_CNN-sparse-{sd}"
        _create_synthetic_run(runs_root, run_id=rid, quadrant="Q5", method="RBD", variant="complex_CNN", network="complex_CNN", batch_size=64, stride=8, seed=sd)
        t06_slots.append({
            "quadrant": "Q5", "method": "RBD", "network": "complex_CNN", "variant": "complex_CNN",
            "seed": sd, "stride": 8, "batch_size": 64, "group": "main_matrix", "topic": "topic03", "part": "Part03_A2", "run_id": rid,
        })

    t06_ledger = root / "t06_ledger.json"
    _write_json(
        t06_ledger,
        {
            "schema_version": 1,
            "pack": "base_pack",
            "expected_slots": len(t06_slots),
            "expected_base_train_windows": SYNTH_BASE_WINDOWS,
            "expected_test_windows": SYNTH_TEST_WINDOWS,
            "expected_epochs": SYNTH_EPOCHS,
            "slots": t06_slots,
        },
    )

    t07_ledger = root / "t07_ledger.json"
    _write_json(t07_ledger, {"schema_version": 1, "pack": "base_pack", "slots": []})

    variant_to_net_and_task = {
        ("bproto_wo_batch_renorm", 64): ("complex_BridgeProtoNet", "task81"),
        ("complex_FreqConformer_LD", 16): ("complex_FreqConformer_LD", "task82_core"),
        ("wo_bc_backbone", 16): ("audio_ProtoKernelNet", "task82_core"),
        ("audio_ProtoKernelNet", 16): ("audio_ProtoKernelNet", "task82_ext"),
        ("complex_ConformerProtoNet", 16): ("complex_ConformerProtoNet", "task82_ext"),
        ("complex_FreqResNet", 16): ("complex_FreqResNet", "task82_ext"),
        ("bproto_wo_radial_clean", 16): ("complex_BridgeProtoNet", "task83_tier2a"),
        ("bproto_wo_striation_product", 16): ("complex_BridgeProtoNet", "task83_tier2b"),
        ("bproto_wo_hybrid_ld", 16): ("complex_BridgeProtoNet", "task83_tier2b"),
        ("bproto_wo_batch_renorm", 16): ("complex_BridgeProtoNet", "task83_tier2b"),
    }
    t08_keys = sorted(expected_topic08_slot_keys())
    if drop_last_slot:
        t08_keys = t08_keys[:-1]
    t08_slots = []
    for idx, (q, m, var, bs, st, sd) in enumerate(t08_keys):
        net, task = variant_to_net_and_task[(var, bs)]
        rid = f"t08-{idx:04d}-{task}-{q}-{var}-bs{bs}-s{st}-{sd}"
        sha = sha_override_first if (idx == 0 and sha_override_first) else SHA_A
        dg = dg_override_first if (idx == 0 and dg_override_first) else "SKIP"
        reused = (dg == "SKIP")
        ckey = cache_key_override_first if (idx == 0 and cache_key_override_first) else None
        _create_synthetic_run(
            runs_root,
            run_id=rid,
            quadrant=q,
            method=m,
            variant=var,
            network=net,
            batch_size=bs,
            stride=st,
            seed=sd,
            source_sha256=sha,
            data_generation_status=dg,
            reused=reused,
            method_cache_key=ckey,
        )
        t08_slots.append({
            "task": task,
            "quadrant": q,
            "method": m,
            "network": net,
            "variant": var,
            "seed": sd,
            "stride": st,
            "batch_size": bs,
            "run_id": rid,
        })

    t08_ledger = root / "t08_ledger.json"
    _write_json(
        t08_ledger,
        {
            "schema_version": 1,
            "pack": "base_pack",
            "expected_slots": len(t08_slots),
            "expected_base_train_windows": SYNTH_BASE_WINDOWS,
            "expected_test_windows": SYNTH_TEST_WINDOWS,
            "expected_val_windows": SYNTH_VAL_WINDOWS,
            "expected_epochs": SYNTH_EPOCHS,
            "slots": t08_slots,
        },
    )
    return runs_root, t06_ledger, t07_ledger, t08_ledger


class Topic08SupplementalSummaryTests(unittest.TestCase):
    def test_protected_directories_refused(self) -> None:
        with self.assertRaises(ValueError):
            assert_safe_output_dir(DEFAULT_TOPIC06_LEDGER.parent)
        with self.assertRaises(ValueError):
            assert_safe_output_dir(DEFAULT_TOPIC07_LEDGER.parent / "nested")

    def test_full_270_slot_audit_pass_and_math_parity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="swellex-t08-sum-") as tmp:
            root = Path(tmp)
            runs_root, t06_path, t07_path, t08_path = _build_fixture_tree(root)
            out_dir = root / "topic08-out"

            t06_digest_before = hashlib.sha256(t06_path.read_bytes()).hexdigest()
            t07_digest_before = hashlib.sha256(t07_path.read_bytes()).hexdigest()

            summary = summarize_topic08(
                t08_path,
                topic06_ledger_path=t06_path,
                topic07_ledger_path=t07_path,
                output_dir=out_dir,
                runs_root=runs_root,
                require_single_source_sha256=True,
                expected_source_sha256=SHA_A,
            )

            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["topic08_slots"], EXPECTED_TOPIC08_SLOTS)
            self.assertEqual(summary["topic08_source_sha256"], SHA_A)
            self.assertTrue(summary["all_data_generation_skip"])
            self.assertTrue(summary["complete_2x2_25pct"])
            self.assertTrue(summary["cnn_guard"]["complex_cnn_100pct_only_guarded"])

            # Verify read-only preservation
            self.assertEqual(hashlib.sha256(t06_path.read_bytes()).hexdigest(), t06_digest_before)
            self.assertEqual(hashlib.sha256(t07_path.read_bytes()).hexdigest(), t07_digest_before)

            # Check 25% 2x2 factorial closed on SCM_Q1_Q4:
            # At 25% (stride=4): RN16=0.077+0.008=0.085 (avg_q=0.00375 -> 88.75m),
            # BN16=0.084+0.008=0.092+0.00375, RN64=0.080+0.008+0.00375, BN64=0.083+0.008+0.00375
            # I = (RN16 - RN64) - (BN16 - BN64) = (-3m) - (+1m) = -4.0 m
            row_25 = next(
                r for r in summary["renorm_factorial"]["rows"]
                if r["scope"] == "SCM_Q1_Q4" and r["stride"] == 4
            )
            self.assertTrue(row_25["complete_2x2"])
            self.assertAlmostEqual(row_25["interaction_I_mae"]["mean_m"], -4.0, places=3)

            # Check complex_CNN strictly 100%-only even though sparse Q5 existed in Topic 06 fixture
            cnn_rows = [r for r in summary["main_matrix_completed"]["rows"] if r["variant"] == "complex_CNN"]
            for cr in cnn_rows:
                self.assertEqual(cr["available_strides"], [1])
                self.assertIsNone(cr["mae_by_density"]["50%"])
                self.assertIsNone(cr["mae_by_density"]["25%"])
                self.assertIsNone(cr["mae_by_density"]["12.5%"])

            # Check bs=16 LOO symmetry includes all 6 variants across 100% and 12.5%
            loo_scm_12 = [
                r["variant"]
                for r in summary["bs16_loo_symmetry"]["rows"]
                if r["scope"] == "SCM_Q1_Q4" and r["stride"] == 8
            ]
            self.assertEqual(len(loo_scm_12), 6)

    def test_rejects_non_skip_data_generation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="swellex-t08-dg-") as tmp:
            root = Path(tmp)
            runs_root, t06_path, t07_path, t08_path = _build_fixture_tree(root, dg_override_first="PASS")
            with self.assertRaisesRegex(ValueError, "data_generation"):
                summarize_topic08(
                    t08_path,
                    topic06_ledger_path=t06_path,
                    topic07_ledger_path=t07_path,
                    output_dir=root / "out",
                    runs_root=runs_root,
                    require_single_source_sha256=True,
                )

    def test_rejects_wrong_cache_key(self) -> None:
        with tempfile.TemporaryDirectory(prefix="swellex-t08-ck-") as tmp:
            root = Path(tmp)
            runs_root, t06_path, t07_path, t08_path = _build_fixture_tree(
                root, cache_key_override_first="f" * 64
            )
            with self.assertRaisesRegex(ValueError, "cache key"):
                summarize_topic08(
                    t08_path,
                    topic06_ledger_path=t06_path,
                    topic07_ledger_path=t07_path,
                    output_dir=root / "out",
                    runs_root=runs_root,
                )

    def test_rejects_mixed_source_sha256(self) -> None:
        with tempfile.TemporaryDirectory(prefix="swellex-t08-sha-") as tmp:
            root = Path(tmp)
            runs_root, t06_path, t07_path, t08_path = _build_fixture_tree(root, sha_override_first=SHA_B)
            with self.assertRaisesRegex(ValueError, "require-single-source-sha256"):
                summarize_topic08(
                    t08_path,
                    topic06_ledger_path=t06_path,
                    topic07_ledger_path=t07_path,
                    output_dir=root / "out",
                    runs_root=runs_root,
                    require_single_source_sha256=True,
                )

    def test_rejects_incomplete_unless_allow_partial(self) -> None:
        with tempfile.TemporaryDirectory(prefix="swellex-t08-part-") as tmp:
            root = Path(tmp)
            runs_root, t06_path, t07_path, t08_path = _build_fixture_tree(root, drop_last_slot=True)
            with self.assertRaisesRegex(ValueError, "Incomplete Topic 08 ledger"):
                summarize_topic08(
                    t08_path,
                    topic06_ledger_path=t06_path,
                    topic07_ledger_path=t07_path,
                    output_dir=root / "out_strict",
                    runs_root=runs_root,
                )
            res = summarize_topic08(
                t08_path,
                topic06_ledger_path=t06_path,
                topic07_ledger_path=t07_path,
                output_dir=root / "out_partial",
                runs_root=runs_root,
                allow_partial=True,
                require_single_source_sha256=True,
            )
            self.assertEqual(res["topic08_slots"], EXPECTED_TOPIC08_SLOTS - 1)

    def test_build_ledger_from_dispatch_state(self) -> None:
        with tempfile.TemporaryDirectory(prefix="swellex-t08-disp-") as tmp:
            root = Path(tmp)
            state_path = root / "dispatch_state.json"
            out_ledger = root / "ledger.json"
            state_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "expected_source_sha256": SHA_A,
                        "slots": {
                            "task81_renorm_25pct_bs64/q1_f025_s2026.toml::SCM": {
                                "wave": "task81",
                                "quadrant": "Q1",
                                "method": "SCM",
                                "rel_toml": "task81_renorm_25pct_bs64/q1_f025_s2026.toml",
                                "run_id": "20261118T000000Z-base-before-SCM-complex_BridgeProtoNet-12345678",
                            },
                            "task82_bs16_dense_baselines/core/bridge_a/q2_f100_s2026.toml::SCM": {
                                "wave": "task82_core",
                                "quadrant": "Q2",
                                "method": "SCM",
                                "rel_toml": "task82_bs16_dense_baselines/core/bridge_a/q2_f100_s2026.toml",
                                "run_id": "20261118T000001Z-base-after-SCM-audio_ProtoKernelNet-87654321",
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            build_ledger_from_dispatch_state(state_path, out_ledger)
            doc = json.loads(out_ledger.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["slots"]), 2)
            self.assertEqual(doc["slots"][0]["variant"], "bproto_wo_batch_renorm")
            self.assertEqual(doc["slots"][1]["variant"], "wo_bc_backbone")


if __name__ == "__main__":
    unittest.main()
