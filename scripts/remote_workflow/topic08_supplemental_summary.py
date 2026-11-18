#!/usr/bin/env python3
"""Pure-stdlib Topic 08 supplemental auditor and cross-topic statistical summarizer.

Combines:
1. Immutable read-only Topic 06 baseline ledger (`output/data/topic06-bridge-sota-summary/ledger.json`,
   1,514 slots) and optional read-only Topic 07 cross-check (`192` slots);
2. Newly executed Topic 08 supplemental runs (`270` slots across Task 8.1 `15`, Task 8.2 Core
   `60`, Task 8.2 Ext `90`, Task 8.3 Tier 2A `30`, Task 8.3 Tier 2B `75`).

Strictly uses Python standard library modules + pure-stdlib workflow helpers in
`scripts.remote_workflow` and `scripts.network_training.catalog`. Never modifies
`output/data/topic06-bridge-sota-summary/` or `output/data/topic07-full-matrix-summary/`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import tomllib

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.network_training.catalog import resolve_selection
from scripts.remote_workflow.config import subsampled_endpoint_count
from scripts.remote_workflow.topic06_bridge_sota_summary import (
    ALL_SCOPES,
    BPROTO_ABLATION_SPECS,
    CANONICAL_BASE_TRAIN_WINDOWS,
    CANONICAL_EPOCHS,
    CANONICAL_TEST_WINDOWS,
    MAIN_NEURAL_BATCH_SIZE,
    METRIC_KEYS,
    QUADRANTS,
    RATIO_METRIC_KEYS,
    SCM_QUADRANTS,
    SENSITIVITY_NEURAL_BATCH_SIZE,
    STRIDE_RATIO_LABELS,
    VALID_STRIDES,
    VARIANT_ALIASES,
    _build_loo_ablation_table,
    _compute_degradation_slope,
    _difference_stats,
    _flatten_loo_ablation_csv,
    _flatten_renorm_factorial_csv,
    _flatten_slot_metrics_csv,
    build_renorm_factorial,
    build_scope_cells,
    describe_km,
    effective_steps_per_epoch,
    format_stat_m,
    read_evidence_json,
    render_bproto_ablation_markdown,
    render_renorm_factorial_markdown,
    validate_ledger as validate_topic06_ledger,
    verify_cross_slot_consistency,
    verify_slot as verify_topic06_slot,
    write_csv,
    write_json,
)

DEFAULT_TOPIC06_LEDGER = PROJECT / "output/data/topic06-bridge-sota-summary/ledger.json"
DEFAULT_TOPIC07_LEDGER = PROJECT / "output/data/topic07-full-matrix-summary/ledger.json"
DEFAULT_OUTPUT_DIR = PROJECT / "output/data/topic08-supplemental-summary"

PROTECTED_OUTPUT_DIRS = (
    (PROJECT / "output/data/topic06-bridge-sota-summary").resolve(),
    (PROJECT / "output/data/topic07-full-matrix-summary").resolve(),
)

FROZEN_Q_CACHE_KEYS: dict[str, tuple[str, str]] = {
    "Q1": ("SCM", "f698683363a60709e8b35f632cc4cafa912df9ddb7376acd3b622fb1492c5879"),
    "Q2": ("SCM", "22e7e86fb5f7ae88ac24d9bf61b25c3c3f5c423eeca5951be768bca1959a2ee2"),
    "Q3": ("SCM", "7d0756ce09ef89f5eec4ba3f57f400949cced41a975f9317bb4435aa8e61a11b"),
    "Q4": ("SCM", "2ba63a9ae9b01a191beef0826dc725e77189ab4e33a6f02f02b6e934e8c85877"),
    "Q5": ("RBD", "58e8e1c3be535307fd7b3f2d9edf90a81d91f61362c5ce139839536ca0dcafbb"),
}

EXPECTED_VAL_WINDOWS: dict[str, int] = {
    "Q1": 160,
    "Q2": 140,
    "Q3": 160,
    "Q4": 140,
    "Q5": 160,
}

EXPECTED_TASK_SLOT_COUNTS: dict[str, int] = {
    "task81": 15,
    "task82_core": 60,
    "task82_ext": 90,
    "task83_tier2a": 30,
    "task83_tier2b": 75,
}
EXPECTED_TOPIC08_SLOTS = sum(EXPECTED_TASK_SLOT_COUNTS.values())  # 270

TASK_TO_TOPIC06_GROUP: dict[str, str] = {
    "task81": "renorm_factorial",
    "task82_core": "main_bs16",
    "task82_ext": "main_bs16",
    "task83_tier2a": "bproto_ablation",
    "task83_tier2b": "bproto_ablation",
}

EXPECTED_PARAMETER_COUNTS: dict[tuple[str, str], int] = {
    ("RBD", "audio_ProtoKernelNet"): 73634,
    ("SCM", "audio_ProtoKernelNet"): 73698,
    ("RBD", "wo_bc_backbone"): 120594,
    ("SCM", "wo_bc_backbone"): 120834,
    ("RBD", "complex_BridgeProtoNet"): 167844,
    ("SCM", "complex_BridgeProtoNet"): 168084,
    ("RBD", "bproto_wo_batch_renorm"): 167844,
    ("SCM", "bproto_wo_batch_renorm"): 168084,
    ("RBD", "bproto_wo_hybrid_ld"): 156222,
    ("SCM", "bproto_wo_hybrid_ld"): 156462,
    ("RBD", "bproto_wo_radial_clean"): 167774,
    ("SCM", "bproto_wo_radial_clean"): 168014,
    ("RBD", "bproto_wo_striation_product"): 129118,
    ("SCM", "bproto_wo_striation_product"): 129358,
    ("RBD", "complex_ConformerProtoNet"): 174374,
    ("SCM", "complex_ConformerProtoNet"): 174614,
    ("RBD", "complex_FreqConformer_LD"): 174387,
    ("SCM", "complex_FreqConformer_LD"): 174627,
    ("RBD", "complex_FreqResNet"): 107793,
    ("SCM", "complex_FreqResNet"): 108033,
}

FOCAL_BS16_COMPARISON_SPECS: tuple[tuple[str, str], ...] = (
    ("complex_BridgeProtoNet", "ComplexBridgeProtoNet (Full)"),
    ("complex_FreqConformer_LD", "complex_FreqConformer_LD"),
    ("wo_bc_backbone", "Bridge A (anchor)"),
    ("audio_ProtoKernelNet", "audio_ProtoKernelNet"),
    ("complex_ConformerProtoNet", "complex_ConformerProtoNet"),
    ("complex_FreqResNet", "complex_FreqResNet"),
)

COMPLETED_MAIN_MATRIX_CURVE_SPECS: tuple[tuple[str, int | None, str], ...] = (
    ("complex_BridgeProtoNet", 16, "ComplexBridgeProtoNet (Full, bs=16)"),
    ("complex_BridgeProtoNet", 64, "ComplexBridgeProtoNet (Full, bs=64)"),
    ("wo_bc_backbone", 16, "Bridge A (anchor, bs=16)"),
    ("wo_bc_backbone", 64, "Bridge A (anchor, bs=64)"),
    ("audio_ProtoKernelNet", 16, "audio_ProtoKernelNet (bs=16)"),
    ("audio_ProtoKernelNet", 64, "audio_ProtoKernelNet (bs=64)"),
    ("complex_ConformerProtoNet", 16, "complex_ConformerProtoNet (bs=16)"),
    ("complex_ConformerProtoNet", 64, "complex_ConformerProtoNet (bs=64)"),
    ("complex_FreqConformer_LD", 16, "complex_FreqConformer_LD (bs=16)"),
    ("complex_FreqConformer_LD", 64, "complex_FreqConformer_LD (bs=64)"),
    ("complex_FreqResNet", 16, "complex_FreqResNet (bs=16)"),
    ("complex_FreqResNet", 64, "complex_FreqResNet (bs=64)"),
    ("complex_FreqResNet_LD", 64, "complex_FreqResNet_LD (bs=64)"),
    ("complex_FreqResNet_LD_MTCL", 64, "complex_FreqResNet_LD_MTCL (bs=64)"),
    ("complex_CNN", 64, "complex_CNN (bs=64, 100%-only)"),
    ("GRNN_periodic_blocked", None, "GRNN (periodic_blocked)"),
)

LOO_SYMMETRY_ABLATION_SPECS: tuple[tuple[str, str], ...] = (
    ("complex_BridgeProtoNet", "Full: complex_BridgeProtoNet"),
    ("bproto_wo_radial_clean", "w/o RadialClean"),
    ("bproto_wo_striation_product", "w/o StriationProduct"),
    ("bproto_wo_hybrid_ld", "w/o HybridLDReadout"),
    ("bproto_wo_batch_renorm", "w/o BatchRenorm"),
    ("wo_bc_backbone", "Bridge A Anchor (all 4 off)"),
)

OUTPUT_FILENAMES = (
    "summary.json",
    "slot_metrics.csv",
    "cache_audit.csv",
    "cache_audit.md",
    "renorm_factorial.csv",
    "renorm_factorial.md",
    "bs16_dense_baselines.csv",
    "bs16_dense_baselines.md",
    "main_matrix_completed.csv",
    "main_matrix_completed.md",
    "bs16_loo_symmetry.csv",
    "bs16_loo_symmetry.md",
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def assert_safe_output_dir(output_dir: Path) -> Path:
    resolved = output_dir.resolve()
    for protected in PROTECTED_OUTPUT_DIRS:
        if resolved == protected or resolved.is_relative_to(protected):
            raise ValueError(
                f"Refusing to write inside protected summary directory {protected}: {resolved}"
            )
    return resolved


def expected_topic08_slot_keys() -> set[tuple[str, str, str, int, int, int]]:
    """Return all 270 expected `(quadrant, method, variant, batch_size, stride, seed)` tuples."""
    keys: set[tuple[str, str, str, int, int, int]] = set()
    quad_methods = (("Q1", "SCM"), ("Q2", "SCM"), ("Q3", "SCM"), ("Q4", "SCM"), ("Q5", "RBD"))
    seeds = (2026, 2027, 2028)

    def _add(variant: str, bs: int, strides: tuple[int, ...]) -> None:
        for q, m in quad_methods:
            for st in strides:
                for sd in seeds:
                    keys.add((q, m, variant, bs, st, sd))

    # Task 8.1: 25% w/o BatchRenorm @ bs=64
    _add("bproto_wo_batch_renorm", 64, (4,))
    # Task 8.2 Core: bs=16 @ 100%/50%
    _add("complex_FreqConformer_LD", 16, (1, 2))
    _add("wo_bc_backbone", 16, (1, 2))
    # Task 8.2 Ext: bs=16 @ 100%/50%
    _add("audio_ProtoKernelNet", 16, (1, 2))
    _add("complex_ConformerProtoNet", 16, (1, 2))
    _add("complex_FreqResNet", 16, (1, 2))
    # Task 8.3 Tier 2A & 2B: bs=16 LOO
    _add("bproto_wo_radial_clean", 16, (1, 8))
    _add("bproto_wo_striation_product", 16, (1, 8))
    _add("bproto_wo_hybrid_ld", 16, (1, 8))
    _add("bproto_wo_batch_renorm", 16, (1,))
    assert len(keys) == EXPECTED_TOPIC08_SLOTS
    return keys


def normalize_topic08_slot(raw: object, index: int) -> tuple[dict[str, object], dict[str, object]]:
    """Validate one Topic 08 ledger entry and map it to `(topic08_slot, topic06_verify_slot)`."""
    if not isinstance(raw, dict):
        raise ValueError(f"Topic 08 slot #{index} must be a JSON object")
    task = str(raw.get("task") or raw.get("wave") or raw.get("group") or "")
    if task not in EXPECTED_TASK_SLOT_COUNTS:
        raise ValueError(
            f"Topic 08 slot #{index} invalid task {task!r}; expected one of {sorted(EXPECTED_TASK_SLOT_COUNTS)}"
        )

    quadrant = str(raw.get("quadrant", ""))
    method = str(raw.get("method", ""))
    if quadrant not in FROZEN_Q_CACHE_KEYS:
        raise ValueError(f"Topic 08 slot #{index} invalid quadrant {quadrant!r}")
    if method != FROZEN_Q_CACHE_KEYS[quadrant][0]:
        raise ValueError(
            f"Topic 08 slot #{index} quadrant {quadrant} requires method {FROZEN_Q_CACHE_KEYS[quadrant][0]}, got {method!r}"
        )

    raw_variant = str(raw.get("variant") or raw.get("network") or "")
    if raw_variant not in VARIANT_ALIASES:
        raise ValueError(f"Topic 08 slot #{index} unsupported variant {raw_variant!r}")
    canonical_variant, canonical_network = VARIANT_ALIASES[raw_variant]
    if raw.get("network") is not None and str(raw["network"]) != canonical_network:
        raise ValueError(
            f"Topic 08 slot #{index} network {raw['network']!r} disagrees with variant {canonical_variant!r}"
        )

    stride = raw.get("stride")
    seed = raw.get("seed")
    batch_size = raw.get("batch_size")
    run_id = raw.get("run_id")
    if type(stride) is not int or stride not in VALID_STRIDES:
        raise ValueError(f"Topic 08 slot #{index} invalid stride {stride!r}")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"Topic 08 slot #{index} invalid seed {seed!r}")
    if type(batch_size) is not int or batch_size not in (16, 64):
        raise ValueError(f"Topic 08 slot #{index} invalid batch_size {batch_size!r}")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(f"Topic 08 slot #{index} requires non-empty run_id")

    resolved = resolve_selection(method, canonical_network)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+\-]*", run_id) or run_id in {".", ".."}:
        raise ValueError(f"Topic 08 slot #{index} run_id must be a literal directory name, got {run_id!r}")
    mapped: dict[str, object] = {
        "quadrant": quadrant,
        "method": method,
        "network": canonical_network,
        "model": resolved["model"],
        "variant": canonical_variant,
        "grnn_mode": None,
        "seed": seed,
        "stride": stride,
        "batch_size": batch_size,
        "group": TASK_TO_TOPIC06_GROUP[task],
        "topic": "topic06",
        "part": "PartC" if task == "task81" else "PartA2",
        "run_id": run_id,
    }
    for pin_key in ("expected_source_sha256", "expected_config_sha256"):
        if pin_key in raw:
            pin = raw[pin_key]
            if not isinstance(pin, str) or not HEX64_RE.fullmatch(pin):
                raise ValueError(f"Topic 08 slot #{index} {pin_key} must be a lowercase 64-char SHA256 hex")
            mapped[pin_key] = pin
    t08_slot = {
        "task": task,
        "quadrant": quadrant,
        "method": method,
        "network": canonical_network,
        "variant": canonical_variant,
        "seed": seed,
        "stride": stride,
        "batch_size": batch_size,
        "run_id": run_id,
        "preset": raw.get("preset") or raw.get("rel_toml"),
    }
    return t08_slot, mapped


def validate_topic08_ledger(
    ledger_raw: object,
    *,
    allow_partial: bool = False,
) -> list[tuple[dict[str, object], dict[str, object]]]:
    if not isinstance(ledger_raw, dict) or not isinstance(ledger_raw.get("slots"), list):
        raise ValueError("Topic 08 ledger must be a JSON object with a 'slots' list")
    raw_slots = ledger_raw["slots"]
    normalized: list[tuple[dict[str, object], dict[str, object]]] = []
    seen_keys: set[tuple[str, str, str, int, int, int]] = set()
    seen_run_ids: set[str] = set()

    expected_keys = expected_topic08_slot_keys()
    for idx, item in enumerate(raw_slots):
        t08_slot, mapped = normalize_topic08_slot(item, idx)
        key = (
            str(t08_slot["quadrant"]),
            str(t08_slot["method"]),
            str(t08_slot["variant"]),
            int(t08_slot["batch_size"]),
            int(t08_slot["stride"]),
            int(t08_slot["seed"]),
        )
        if key not in expected_keys:
            raise ValueError(f"Topic 08 slot #{idx} key {key} is outside the frozen Topic 08 matrix")
        if key in seen_keys:
            raise ValueError(f"Duplicate Topic 08 slot key: {key}")
        rid = str(t08_slot["run_id"])
        if rid in seen_run_ids:
            raise ValueError(f"Duplicate Topic 08 run_id: {rid}")
        seen_keys.add(key)
        seen_run_ids.add(rid)
        normalized.append((t08_slot, mapped))

    if not allow_partial and seen_keys != expected_keys:
        missing = sorted(expected_keys - seen_keys)
        raise ValueError(
            f"Incomplete Topic 08 ledger: got {len(seen_keys)}/{EXPECTED_TOPIC08_SLOTS} slots; "
            f"first missing: {missing[:5]}"
        )
    return normalized


def verify_topic08_slot(
    t08_slot: dict[str, object],
    mapped_slot: dict[str, object],
    data_root: Path,
    base_windows: dict[str, int],
    sources: dict[str, dict],
    *,
    test_windows: dict[str, int] = CANONICAL_TEST_WINDOWS,
    expected_epochs: int = CANONICAL_EPOCHS,
    expected_val_windows: dict[str, int] = EXPECTED_VAL_WINDOWS,
) -> tuple[dict[str, object], dict[str, object]]:
    """Run strict Topic 06 + Topic 08 gates on one run directory."""
    verified = verify_topic06_slot(
        mapped_slot,
        data_root,
        base_windows,
        sources,
        test_windows=test_windows,
        expected_epochs=expected_epochs,
    )
    run_id = str(t08_slot["run_id"])
    method = str(t08_slot["method"])
    quadrant = str(t08_slot["quadrant"])
    variant = str(t08_slot["variant"])
    task = str(t08_slot["task"])
    run_dir = (data_root / run_id).resolve()

    delivery_path = run_dir / "delivery-verification.json"
    if not delivery_path.is_file():
        raise ValueError(f"Topic 08 run {run_id} missing mandatory delivery-verification.json")
    delivery = read_evidence_json(delivery_path, sources, run_dir)
    if not isinstance(delivery, dict) or delivery.get("status") != "PASS" or delivery.get("run_id") != run_id:
        raise ValueError(f"Topic 08 run {run_id} delivery-verification.json is not PASS")

    report = read_evidence_json(run_dir / "report.json", sources, run_dir)
    assert isinstance(report, dict)
    dg_checks = [c for c in report.get("checks", []) if isinstance(c, dict) and c.get("name") == "data_generation"]
    if len(dg_checks) != 1 or dg_checks[0].get("status") != "SKIP":
        raise ValueError(f"Topic 08 run {run_id} requires data_generation=='SKIP', got {dg_checks}")

    dc = report.get("dataset_cache")
    if not isinstance(dc, dict) or dc.get("reused") is not True:
        raise ValueError(f"Topic 08 run {run_id} requires dataset_cache.reused==True, got {dc!r}")
    reused_map = dc.get("reused_methods")
    if not isinstance(reused_map, dict) or not isinstance(reused_map.get(method), str) or not reused_map[method]:
        raise ValueError(f"Topic 08 run {run_id} dataset_cache.reused_methods missing {method}")

    identity_path = run_dir / "data_identity.json"
    if not identity_path.is_file():
        raise ValueError(f"Topic 08 run {run_id} missing data_identity.json")
    identity = read_evidence_json(identity_path, sources, run_dir)
    actual_cache_key = (
        identity.get("method_cache_keys", {}).get(method) if isinstance(identity, dict) else None
    )
    expected_cache_key = FROZEN_Q_CACHE_KEYS[quadrant][1]
    if actual_cache_key != expected_cache_key:
        raise ValueError(
            f"Topic 08 run {run_id} ({quadrant}/{method}) cache key {actual_cache_key!r} != frozen {expected_cache_key!r}"
        )
    if isinstance(dc.get("method_cache_keys"), dict) and dc["method_cache_keys"].get(method) != expected_cache_key:
        raise ValueError(f"Topic 08 run {run_id} dataset_cache.method_cache_keys mismatch vs data_identity.json")

    expected_pc = EXPECTED_PARAMETER_COUNTS.get((method, variant))
    observed_pc = verified.get("parameter_count")
    if expected_pc is not None and observed_pc != expected_pc:
        raise ValueError(
            f"Topic 08 run {run_id} ({method}/{variant}) parameter_count={observed_pc!r} != expected {expected_pc}"
        )

    expected_val_n = expected_val_windows[quadrant]
    if verified.get("val_windows") is not None and verified["val_windows"] != expected_val_n:
        raise ValueError(
            f"Topic 08 run {run_id} ({quadrant}) val_windows={verified['val_windows']} != expected {expected_val_n}"
        )

    src_sha = verified.get("source_sha256")
    if not isinstance(src_sha, str) or not HEX64_RE.fullmatch(src_sha):
        raise ValueError(f"Topic 08 run {run_id} missing valid source_sha256")

    # Annotate provenance distinctly from historical Topic 06 slots while preserving group semantics.
    verified["topic"] = "topic08"
    verified["part"] = task
    verified["group"] = task

    cache_row = {
        "run_id": run_id,
        "task": task,
        "quadrant": quadrant,
        "method": method,
        "variant": variant,
        "batch_size": verified["batch_size"],
        "stride": verified["stride"],
        "seed": verified["seed"],
        "data_generation_status": "SKIP",
        "dataset_cache_reused": True,
        "reused_from_run_id": reused_map[method],
        "method_cache_key": actual_cache_key,
        "expected_cache_key": expected_cache_key,
        "cache_key_match": True,
        "source_sha256": src_sha,
        "parameter_count": observed_pc,
        "train_windows": verified["train_or_ref_windows"],
        "val_windows": verified["val_windows"],
        "test_samples": verified["test_samples"],
    }
    return verified, cache_row


def _guard_complex_cnn_cells(scope_map: dict[tuple[str, str, int, int | None], dict[str, object]]) -> dict[str, object]:
    """Never allow sparse Q5-only complex_CNN slices (stride > 1) into dense/sparse tables."""
    dropped: list[dict[str, object]] = []
    for key in sorted(list(scope_map)):
        scope, variant, stride, _ = key
        if variant == "complex_CNN" and stride != 1:
            dropped.append({"scope": scope, "stride": stride, "n": scope_map[key]["n"]})
            scope_map.pop(key)
    return {"complex_cnn_100pct_only_guarded": True, "dropped_sparse_cnn_cells": dropped}


def build_bs16_dense_baselines(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    """Build completed bs=16 vs bs=64 cross-density comparison across 100%/50%/25%/12.5%."""
    comparison_rows: list[dict[str, object]] = []
    for scope in ALL_SCOPES:
        for variant, display_name in FOCAL_BS16_COMPARISON_SPECS:
            c16 = {st: scope_map.get((scope, variant, st, 16)) for st in VALID_STRIDES}
            c64 = {st: scope_map.get((scope, variant, st, 64)) for st in VALID_STRIDES}
            if not any(c16.values()) and not any(c64.values()):
                continue
            avail_16 = [st for st in VALID_STRIDES if c16[st] is not None]
            avail_64 = [st for st in VALID_STRIDES if c64[st] is not None]

            delta_bs = {
                st: (
                    _difference_stats(
                        c16[st]["_seed_metrics_km"].get("mae"),
                        c64[st]["_seed_metrics_km"].get("mae"),
                        c16[st]["metrics"]["mae"],
                        c64[st]["metrics"]["mae"],
                    )
                    if c16[st] is not None and c64[st] is not None
                    else None
                )
                for st in VALID_STRIDES
            }
            deg_16 = (
                _difference_stats(
                    c16[8]["_seed_metrics_km"].get("mae"),
                    c16[1]["_seed_metrics_km"].get("mae"),
                    c16[8]["metrics"]["mae"],
                    c16[1]["metrics"]["mae"],
                )
                if c16[1] is not None and c16[8] is not None
                else None
            )
            deg_64 = (
                _difference_stats(
                    c64[8]["_seed_metrics_km"].get("mae"),
                    c64[1]["_seed_metrics_km"].get("mae"),
                    c64[8]["metrics"]["mae"],
                    c64[1]["metrics"]["mae"],
                )
                if c64[1] is not None and c64[8] is not None
                else None
            )
            slope_16 = _compute_degradation_slope({st: c16[st] for st in avail_16}, "mae") if 1 in avail_16 else None
            slope_64 = _compute_degradation_slope({st: c64[st] for st in avail_64}, "mae") if 1 in avail_64 else None
            comparison_rows.append(
                {
                    "scope": scope,
                    "variant": variant,
                    "display_label": display_name,
                    "complete_4density_bs16": avail_16 == list(VALID_STRIDES),
                    "complete_4density_bs64": avail_64 == list(VALID_STRIDES),
                    "bs16_mae": {STRIDE_RATIO_LABELS[st]: c16[st]["metrics"]["mae"] if c16[st] else None for st in VALID_STRIDES},
                    "bs64_mae": {STRIDE_RATIO_LABELS[st]: c64[st]["metrics"]["mae"] if c64[st] else None for st in VALID_STRIDES},
                    "delta_bs16_minus_bs64_mae": {STRIDE_RATIO_LABELS[st]: delta_bs[st] for st in VALID_STRIDES},
                    "bs16_drop_12p5_vs_100": deg_16,
                    "bs64_drop_12p5_vs_100": deg_64,
                    "bs16_slope_per_halving": slope_16,
                    "bs64_slope_per_halving": slope_64,
                }
            )
    return {
        "present": bool(comparison_rows),
        "complete_core_curves_4density": all(
            r["complete_4density_bs16"]
            for r in comparison_rows
            if r["scope"] == "SCM_Q1_Q4" and r["variant"] in {"complex_BridgeProtoNet", "complex_FreqConformer_LD", "wo_bc_backbone"}
        ),
        "rows": comparison_rows,
    }


def build_main_matrix_completed(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    """Build Table III completed matrix across all densities and both batch sizes (with CNN guard)."""
    rows: list[dict[str, object]] = []
    for scope in ALL_SCOPES:
        for variant, bs_key, label in COMPLETED_MAIN_MATRIX_CURVE_SPECS:
            cells = {
                st: scope_map[(scope, variant, st, bs_key)]
                for st in VALID_STRIDES
                if (scope, variant, st, bs_key) in scope_map
                and not (variant == "complex_CNN" and st != 1)
            }
            if not cells:
                continue
            drop_12p5 = (
                _difference_stats(
                    cells[8]["_seed_metrics_km"].get("mae"),
                    cells[1]["_seed_metrics_km"].get("mae"),
                    cells[8]["metrics"]["mae"],
                    cells[1]["metrics"]["mae"],
                )
                if 1 in cells and 8 in cells
                else None
            )
            slope = _compute_degradation_slope(cells, "mae") if 1 in cells else None
            rows.append(
                {
                    "scope": scope,
                    "variant": variant,
                    "batch_size": bs_key,
                    "display_label": label,
                    "available_strides": sorted(cells),
                    "mae_by_density": {STRIDE_RATIO_LABELS[st]: cells[st]["metrics"]["mae"] if st in cells else None for st in VALID_STRIDES},
                    "rmse_by_density": {STRIDE_RATIO_LABELS[st]: cells[st]["metrics"]["rmse"] if st in cells else None for st in VALID_STRIDES},
                    "debiased_rmse_by_density": {STRIDE_RATIO_LABELS[st]: cells[st]["metrics"]["debiased_rmse"] if st in cells else None for st in VALID_STRIDES},
                    "drop_12p5_vs_100": drop_12p5,
                    "slope_per_halving": slope,
                }
            )
    return {"present": bool(rows), "rows": rows}


def build_bs16_loo_symmetry(
    scope_map: dict[tuple[str, str, int, int | None], dict[str, object]],
) -> dict[str, object]:
    """Compare bs=16 vs bs=64 LOO component ablation side-by-side across 100%, 25% (renorm), and 12.5%."""
    rows: list[dict[str, object]] = []
    for scope in ALL_SCOPES:
        for stride in (1, 4, 8):
            full_16 = scope_map.get((scope, "complex_BridgeProtoNet", stride, 16))
            full_64 = scope_map.get((scope, "complex_BridgeProtoNet", stride, 64))
            ba_16 = scope_map.get((scope, "wo_bc_backbone", stride, 16))
            ba_64 = scope_map.get((scope, "wo_bc_backbone", stride, 64))
            for variant, label in LOO_SYMMETRY_ABLATION_SPECS:
                if stride == 4 and variant not in {"complex_BridgeProtoNet", "bproto_wo_batch_renorm", "wo_bc_backbone"}:
                    continue
                c16 = scope_map.get((scope, variant, stride, 16))
                c64 = scope_map.get((scope, variant, stride, 64))
                if c16 is None and c64 is None:
                    continue

                d_full_16 = (
                    _difference_stats(
                        c16["_seed_metrics_km"].get("mae"),
                        full_16["_seed_metrics_km"].get("mae"),
                        c16["metrics"]["mae"],
                        full_16["metrics"]["mae"],
                    )
                    if c16 is not None and full_16 is not None
                    else None
                )
                d_full_64 = (
                    _difference_stats(
                        c64["_seed_metrics_km"].get("mae"),
                        full_64["_seed_metrics_km"].get("mae"),
                        c64["metrics"]["mae"],
                        full_64["metrics"]["mae"],
                    )
                    if c64 is not None and full_64 is not None
                    else None
                )
                d_ba_16 = (
                    _difference_stats(
                        c16["_seed_metrics_km"].get("mae"),
                        ba_16["_seed_metrics_km"].get("mae"),
                        c16["metrics"]["mae"],
                        ba_16["metrics"]["mae"],
                    )
                    if c16 is not None and ba_16 is not None
                    else None
                )
                d_ba_64 = (
                    _difference_stats(
                        c64["_seed_metrics_km"].get("mae"),
                        ba_64["_seed_metrics_km"].get("mae"),
                        c64["metrics"]["mae"],
                        ba_64["metrics"]["mae"],
                    )
                    if c64 is not None and ba_64 is not None
                    else None
                )
                loo_shift_16_vs_64 = None
                if d_full_16 is not None and d_full_64 is not None:
                    loo_shift_16_vs_64 = _difference_stats(
                        None,
                        None,
                        d_full_16,
                        d_full_64,
                    )
                rows.append(
                    {
                        "scope": scope,
                        "stride": stride,
                        "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                        "variant": variant,
                        "label": label,
                        "mae_bs16": c16["metrics"]["mae"] if c16 is not None else None,
                        "mae_bs64": c64["metrics"]["mae"] if c64 is not None else None,
                        "delta_vs_full_bs16": d_full_16,
                        "delta_vs_full_bs64": d_full_64,
                        "delta_vs_bridge_a_bs16": d_ba_16,
                        "delta_vs_bridge_a_bs64": d_ba_64,
                        "loo_shift_bs16_minus_bs64": loo_shift_16_vs_64,
                    }
                )
    return {"present": bool(rows), "rows": rows}


def render_bs16_dense_markdown(payload: dict[str, object]) -> str:
    lines = [
        "# 专题 08 `bs=16` vs `bs=64` 四档全密度对比表（100% / 50% / 25% / 12.5%）",
        "",
        "| Scope | Model | `bs` | 100% MAE | 50% MAE | 25% MAE | 12.5% MAE | Δ(12.5% - 100%) | Slope |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["rows"]:
        for bs_label, key, drop_k, slope_k in (
            ("16", "bs16_mae", "bs16_drop_12p5_vs_100", "bs16_slope_per_halving"),
            ("64", "bs64_mae", "bs64_drop_12p5_vs_100", "bs64_slope_per_halving"),
        ):
            d = r[key]
            if not any(d.values()):
                continue
            lines.append(
                f"| {r['scope']} | {r['display_label']} | {bs_label} | "
                f"{format_stat_m(d['100%'])} | {format_stat_m(d['50%'])} | {format_stat_m(d['25%'])} | "
                f"{format_stat_m(d['12.5%'])} | {format_stat_m(r[drop_k], signed=True)} | "
                f"{format_stat_m(r[slope_k], signed=True)} |"
            )
    lines.append("")
    return "\n".join(lines)


def render_main_matrix_completed_markdown(payload: dict[str, object]) -> str:
    lines = [
        "# 专题 08 补全后主实验矩阵（`complex_CNN` 严格限于 `100%`）",
        "",
        "| Scope | Model | 100% MAE | 50% MAE | 25% MAE | 12.5% MAE | Δ(12.5% - 100%) | Slope |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["rows"]:
        m = r["mae_by_density"]
        lines.append(
            f"| {r['scope']} | {r['display_label']} | "
            f"{format_stat_m(m['100%'])} | {format_stat_m(m['50%'])} | {format_stat_m(m['25%'])} | "
            f"{format_stat_m(m['12.5%'])} | {format_stat_m(r['drop_12p5_vs_100'], signed=True)} | "
            f"{format_stat_m(r['slope_per_halving'], signed=True)} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_bs16_loo_markdown(payload: dict[str, object]) -> str:
    lines = [
        "# 专题 08 对称 `bs=16` vs `bs=64` 四组件 LOO 正交消融汇总",
        "",
        "| Scope | Density | Variant | `bs=16` MAE | Δ vs Full (`16`) | Δ vs Bridge A (`16`) | `bs=64` MAE | Δ vs Full (`64`) | ΔLOO (`16 - 64`) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["rows"]:
        lines.append(
            f"| {r['scope']} | {r['nominal_ratio']} | {r['label']} | "
            f"{format_stat_m(r['mae_bs16'])} | {format_stat_m(r['delta_vs_full_bs16'], signed=True)} | "
            f"{format_stat_m(r['delta_vs_bridge_a_bs16'], signed=True)} | {format_stat_m(r['mae_bs64'])} | "
            f"{format_stat_m(r['delta_vs_full_bs64'], signed=True)} | "
            f"{format_stat_m(r['loo_shift_bs16_minus_bs64'], signed=True)} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_cache_audit_markdown(cache_rows: list[dict[str, object]], *, source_shas: list[str]) -> str:
    lines = [
        "# 专题 08 零重生成缓存命中与单源码指纹审计",
        "",
        f"- 审计槽位数：`{len(cache_rows)}`；源码 SHA256（去重）：`{source_shas}`",
        "",
        "| Run ID | Task | Quad | Method | Variant | `bs` | Stride | Seed | `data_generation` | Reused | Cache Key Match | Params |",
        "|---|---|---|---|---|---:|---:|---:|---|---|---|---|---:|",
    ]
    for r in cache_rows:
        lines.append(
            f"| `{r['run_id']}` | {r['task']} | {r['quadrant']} | {r['method']} | {r['variant']} | "
            f"{r['batch_size']} | {r['stride']} | {r['seed']} | {r['data_generation_status']} | "
            f"{r['dataset_cache_reused']} | {r['cache_key_match']} | {r['parameter_count']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _flatten_bs16_dense_csv(payload: dict[str, object]) -> tuple[list[dict[str, object]], list[str]]:
    cols = [
        "scope", "variant", "display_label", "complete_4density_bs16", "complete_4density_bs64",
        "bs16_100pct_mae_m", "bs16_50pct_mae_m", "bs16_25pct_mae_m", "bs16_12p5pct_mae_m",
        "bs64_100pct_mae_m", "bs64_50pct_mae_m", "bs64_25pct_mae_m", "bs64_12p5pct_mae_m",
        "delta_bs16_minus_bs64_100pct_m", "delta_bs16_minus_bs64_50pct_m",
        "delta_bs16_minus_bs64_25pct_m", "delta_bs16_minus_bs64_12p5pct_m",
        "bs16_drop_12p5_vs_100_m", "bs64_drop_12p5_vs_100_m",
        "bs16_slope_m", "bs64_slope_m",
    ]
    rows: list[dict[str, object]] = []
    for r in payload["rows"]:
        rows.append({
            "scope": r["scope"],
            "variant": r["variant"],
            "display_label": r["display_label"],
            "complete_4density_bs16": r["complete_4density_bs16"],
            "complete_4density_bs64": r["complete_4density_bs64"],
            "bs16_100pct_mae_m": r["bs16_mae"]["100%"]["mean_m"] if r["bs16_mae"]["100%"] else None,
            "bs16_50pct_mae_m": r["bs16_mae"]["50%"]["mean_m"] if r["bs16_mae"]["50%"] else None,
            "bs16_25pct_mae_m": r["bs16_mae"]["25%"]["mean_m"] if r["bs16_mae"]["25%"] else None,
            "bs16_12p5pct_mae_m": r["bs16_mae"]["12.5%"]["mean_m"] if r["bs16_mae"]["12.5%"] else None,
            "bs64_100pct_mae_m": r["bs64_mae"]["100%"]["mean_m"] if r["bs64_mae"]["100%"] else None,
            "bs64_50pct_mae_m": r["bs64_mae"]["50%"]["mean_m"] if r["bs64_mae"]["50%"] else None,
            "bs64_25pct_mae_m": r["bs64_mae"]["25%"]["mean_m"] if r["bs64_mae"]["25%"] else None,
            "bs64_12p5pct_mae_m": r["bs64_mae"]["12.5%"]["mean_m"] if r["bs64_mae"]["12.5%"] else None,
            "delta_bs16_minus_bs64_100pct_m": r["delta_bs16_minus_bs64_mae"]["100%"]["mean_m"] if r["delta_bs16_minus_bs64_mae"]["100%"] else None,
            "delta_bs16_minus_bs64_50pct_m": r["delta_bs16_minus_bs64_mae"]["50%"]["mean_m"] if r["delta_bs16_minus_bs64_mae"]["50%"] else None,
            "delta_bs16_minus_bs64_25pct_m": r["delta_bs16_minus_bs64_mae"]["25%"]["mean_m"] if r["delta_bs16_minus_bs64_mae"]["25%"] else None,
            "delta_bs16_minus_bs64_12p5pct_m": r["delta_bs16_minus_bs64_mae"]["12.5%"]["mean_m"] if r["delta_bs16_minus_bs64_mae"]["12.5%"] else None,
            "bs16_drop_12p5_vs_100_m": r["bs16_drop_12p5_vs_100"]["mean_m"] if r["bs16_drop_12p5_vs_100"] else None,
            "bs64_drop_12p5_vs_100_m": r["bs64_drop_12p5_vs_100"]["mean_m"] if r["bs64_drop_12p5_vs_100"] else None,
            "bs16_slope_m": r["bs16_slope_per_halving"]["mean_m"] if r["bs16_slope_per_halving"] else None,
            "bs64_slope_m": r["bs64_slope_per_halving"]["mean_m"] if r["bs64_slope_per_halving"] else None,
        })
    return rows, cols


def _flatten_main_matrix_completed_csv(payload: dict[str, object]) -> tuple[list[dict[str, object]], list[str]]:
    cols = [
        "scope", "variant", "batch_size", "display_label",
        "mae_100pct_m", "mae_50pct_m", "mae_25pct_m", "mae_12p5pct_m",
        "drop_12p5_vs_100_m", "slope_per_halving_m",
    ]
    rows = []
    for r in payload["rows"]:
        m = r["mae_by_density"]
        rows.append({
            "scope": r["scope"],
            "variant": r["variant"],
            "batch_size": r["batch_size"],
            "display_label": r["display_label"],
            "mae_100pct_m": m["100%"]["mean_m"] if m["100%"] else None,
            "mae_50pct_m": m["50%"]["mean_m"] if m["50%"] else None,
            "mae_25pct_m": m["25%"]["mean_m"] if m["25%"] else None,
            "mae_12p5pct_m": m["12.5%"]["mean_m"] if m["12.5%"] else None,
            "drop_12p5_vs_100_m": r["drop_12p5_vs_100"]["mean_m"] if r["drop_12p5_vs_100"] else None,
            "slope_per_halving_m": r["slope_per_halving"]["mean_m"] if r["slope_per_halving"] else None,
        })
    return rows, cols


def _flatten_bs16_loo_csv(payload: dict[str, object]) -> tuple[list[dict[str, object]], list[str]]:
    cols = [
        "scope", "stride", "nominal_ratio", "variant", "label",
        "mae_bs16_m", "mae_bs16_sd_m", "delta_vs_full_bs16_m", "delta_vs_bridge_a_bs16_m",
        "mae_bs64_m", "mae_bs64_sd_m", "delta_vs_full_bs64_m", "delta_vs_bridge_a_bs64_m",
        "loo_shift_bs16_minus_bs64_m",
    ]
    rows = []
    for r in payload["rows"]:
        rows.append({
            "scope": r["scope"],
            "stride": r["stride"],
            "nominal_ratio": r["nominal_ratio"],
            "variant": r["variant"],
            "label": r["label"],
            "mae_bs16_m": r["mae_bs16"]["mean_m"] if r["mae_bs16"] else None,
            "mae_bs16_sd_m": r["mae_bs16"]["sd_m"] if r["mae_bs16"] else None,
            "delta_vs_full_bs16_m": r["delta_vs_full_bs16"]["mean_m"] if r["delta_vs_full_bs16"] else None,
            "delta_vs_bridge_a_bs16_m": r["delta_vs_bridge_a_bs16"]["mean_m"] if r["delta_vs_bridge_a_bs16"] else None,
            "mae_bs64_m": r["mae_bs64"]["mean_m"] if r["mae_bs64"] else None,
            "mae_bs64_sd_m": r["mae_bs64"]["sd_m"] if r["mae_bs64"] else None,
            "delta_vs_full_bs64_m": r["delta_vs_full_bs64"]["mean_m"] if r["delta_vs_full_bs64"] else None,
            "delta_vs_bridge_a_bs64_m": r["delta_vs_bridge_a_bs64"]["mean_m"] if r["delta_vs_bridge_a_bs64"] else None,
            "loo_shift_bs16_minus_bs64_m": r["loo_shift_bs16_minus_bs64"]["mean_m"] if r["loo_shift_bs16_minus_bs64"] else None,
        })
    return rows, cols


def build_ledger_from_dispatch_state(dispatch_state_path: Path, output_ledger_path: Path) -> Path:
    """Convert dispatch runner state JSON into canonical Topic 08 ledger JSON."""
    state = json.loads(dispatch_state_path.read_text(encoding="utf-8"))
    slots_out = []
    for key, rec in sorted(state.get("slots", {}).items()):
        rel_toml = str(rec.get("rel_toml") or key.split("::")[0])
        toml_path = (
            PROJECT
            / "scripts/remote_workflow/presets/small_sample_generalization/topic08_jasa_supplement"
            / rel_toml
        )
        cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        net = str(cfg["experiment"]["networks"][0])
        tr = cfg["training"]
        bs = int(tr["batch_size"])
        stride = int(tr.get("train_subsample_stride", 1))
        seed = int(cfg["validation"]["seed"])
        wave = str(rec["wave"])
        variant = net
        if net == "audio_ProtoKernelNet" and tr.get("proto_bc_backbone") is False:
            variant = "wo_bc_backbone"
        elif net == "complex_BridgeProtoNet":
            if tr.get("bproto_radial_clean") is False:
                variant = "bproto_wo_radial_clean"
            elif tr.get("bproto_striation_product") is False:
                variant = "bproto_wo_striation_product"
            elif tr.get("bproto_hybrid_ld_readout") is False:
                variant = "bproto_wo_hybrid_ld"
            elif tr.get("bproto_batch_renorm") is False:
                variant = "bproto_wo_batch_renorm"
        slots_out.append(
            {
                "task": wave,
                "quadrant": rec["quadrant"],
                "method": rec["method"],
                "network": net,
                "variant": variant,
                "seed": seed,
                "stride": stride,
                "batch_size": bs,
                "run_id": rec["run_id"],
                "preset": rel_toml,
            }
        )
    payload = {
        "schema_version": 1,
        "pack": "base_pack",
        "expected_slots": EXPECTED_TOPIC08_SLOTS,
        "topic08_source_sha256": state.get("expected_source_sha256"),
        "slots": slots_out,
    }
    write_json(output_ledger_path, payload)
    return output_ledger_path


def summarize_topic08(
    ledger_path: Path,
    *,
    topic06_ledger_path: Path = DEFAULT_TOPIC06_LEDGER,
    topic07_ledger_path: Path | None = DEFAULT_TOPIC07_LEDGER,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    runs_root: Path | None = None,
    require_single_source_sha256: bool = False,
    expected_source_sha256: str | None = None,
    allow_partial: bool = False,
    overwrite: bool = False,
) -> dict[str, object]:
    out = assert_safe_output_dir(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        existing = [name for name in OUTPUT_FILENAMES if (out / name).exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing files in {out}: {existing}")

    data_root = (runs_root if runs_root is not None else PROJECT / "output/data").resolve()
    if expected_source_sha256 is not None and not HEX64_RE.fullmatch(expected_source_sha256):
        raise ValueError(f"Invalid expected_source_sha256: {expected_source_sha256!r}")

    sources: dict[str, dict] = {}
    errors: list[dict[str, object]] = []

    t06_slots: list[dict[str, object]] = []
    t06_verified: list[dict[str, object]] = []
    t06_run_ids: set[str] = set()
    try:
        t06_raw = read_evidence_json(topic06_ledger_path, sources)
        t06_slots, t06_bw, t06_tw, t06_ep, _, _ = validate_topic06_ledger(t06_raw)
        for slot in t06_slots:
            t06_run_ids.add(str(slot["run_id"]))
            t06_verified.append(verify_topic06_slot(slot, data_root, t06_bw, sources, test_windows=t06_tw, expected_epochs=t06_ep))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        errors.append({"scope": "topic06_baseline", "error": f"{type(exc).__name__}: {exc}"})

    t07_shared_count = 0
    if topic07_ledger_path is not None and topic07_ledger_path.is_file():
        t07_raw = read_evidence_json(topic07_ledger_path, sources)
        if not isinstance(t07_raw, dict) or not isinstance(t07_raw.get("slots"), list):
            errors.append({"scope": "topic07_readonly_check", "error": "Invalid Topic 07 ledger schema"})
        else:
            t07_shared_count = len(t07_raw["slots"])

    t08_pairs: list[tuple[dict[str, object], dict[str, object]]] = []
    t08_verified: list[dict[str, object]] = []
    cache_rows: list[dict[str, object]] = []

    t08_bw = dict(t06_bw) if not errors else dict(CANONICAL_BASE_TRAIN_WINDOWS)
    t08_tw = dict(t06_tw) if not errors else dict(CANONICAL_TEST_WINDOWS)
    t08_ep = t06_ep if not errors else CANONICAL_EPOCHS
    t08_vw = dict(EXPECTED_VAL_WINDOWS)
    if not errors:
        try:
            t08_raw = read_evidence_json(ledger_path, sources)
            t08_pairs = validate_topic08_ledger(t08_raw, allow_partial=allow_partial)
            if isinstance(t08_raw, dict):
                if isinstance(t08_raw.get("expected_base_train_windows"), dict):
                    t08_bw.update({str(k): int(v) for k, v in t08_raw["expected_base_train_windows"].items()})
                if isinstance(t08_raw.get("expected_test_windows"), dict):
                    t08_tw.update({str(k): int(v) for k, v in t08_raw["expected_test_windows"].items()})
                if isinstance(t08_raw.get("expected_epochs"), int):
                    t08_ep = int(t08_raw["expected_epochs"])
                if isinstance(t08_raw.get("expected_val_windows"), dict):
                    t08_vw.update({str(k): int(v) for k, v in t08_raw["expected_val_windows"].items()})
            for t08_slot, mapped in t08_pairs:
                if str(t08_slot["run_id"]) in t06_run_ids:
                    raise ValueError(f"Topic 08 run_id collides with Topic 06 ledger: {t08_slot['run_id']}")
                ver, crow = verify_topic08_slot(
                    t08_slot,
                    mapped,
                    data_root,
                    t08_bw,
                    sources,
                    test_windows=t08_tw,
                    expected_epochs=t08_ep,
                    expected_val_windows=t08_vw,
                )
                t08_verified.append(ver)
                cache_rows.append(crow)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append({"scope": "topic08_slots", "error": f"{type(exc).__name__}: {exc}"})

    observed_shas = sorted({str(r["source_sha256"]) for r in cache_rows})
    if not errors:
        if expected_source_sha256 is not None and any(s != expected_source_sha256 for s in observed_shas):
            errors.append({
                "scope": "source_sha256",
                "error": f"Observed source_sha256 {observed_shas} != expected {expected_source_sha256}",
            })
        if require_single_source_sha256 and len(observed_shas) != 1:
            errors.append({
                "scope": "source_sha256",
                "error": f"--require-single-source-sha256 requires exactly 1 SHA, observed {observed_shas}",
            })

    if errors:
        fail_summary = {
            "schema_version": 1,
            "status": "FAIL",
            "errors": errors,
            "topic08_slots": len(t08_verified),
            "topic06_slots": len(t06_verified),
        }
        write_json(out / "summary.json", fail_summary)
        raise ValueError(f"Topic 08 supplemental audit FAILED: {errors[0]['error']}")

    combined_slots = [*t06_verified, *t08_verified]
    verify_cross_slot_consistency(combined_slots, t08_bw)
    scope_map, _, _ = build_scope_cells(combined_slots)
    cnn_guard = _guard_complex_cnn_cells(scope_map)

    renorm_factorial = build_renorm_factorial(scope_map)
    bs16_dense = build_bs16_dense_baselines(scope_map)
    main_completed = build_main_matrix_completed(scope_map)
    bs16_loo = build_bs16_loo_symmetry(scope_map)

    renorm_25_rows = [r for r in renorm_factorial["rows"] if r["stride"] == 4 and r["scope"] in {*SCM_QUADRANTS, "SCM_Q1_Q4"}]
    complete_2x2_25pct = bool(renorm_25_rows) and all(bool(r["complete_2x2"]) for r in renorm_25_rows)

    slot_csv_rows, slot_csv_cols = _flatten_slot_metrics_csv(combined_slots)
    ren_csv_rows, ren_csv_cols = _flatten_renorm_factorial_csv(renorm_factorial)
    dense_csv_rows, dense_csv_cols = _flatten_bs16_dense_csv(bs16_dense)
    main_csv_rows, main_csv_cols = _flatten_main_matrix_completed_csv(main_completed)
    loo_csv_rows, loo_csv_cols = _flatten_bs16_loo_csv(bs16_loo)
    cache_cols = [
        "run_id", "task", "quadrant", "method", "variant", "batch_size", "stride", "seed",
        "data_generation_status", "dataset_cache_reused", "reused_from_run_id",
        "method_cache_key", "expected_cache_key", "cache_key_match",
        "source_sha256", "parameter_count", "train_windows", "val_windows", "test_samples",
    ]

    write_csv(out / "slot_metrics.csv", slot_csv_rows, slot_csv_cols)
    write_csv(out / "cache_audit.csv", cache_rows, cache_cols)
    (out / "cache_audit.md").write_text(render_cache_audit_markdown(cache_rows, source_shas=observed_shas), encoding="utf-8")
    write_csv(out / "renorm_factorial.csv", ren_csv_rows, ren_csv_cols)
    (out / "renorm_factorial.md").write_text(render_renorm_factorial_markdown(renorm_factorial), encoding="utf-8")
    write_csv(out / "bs16_dense_baselines.csv", dense_csv_rows, dense_csv_cols)
    (out / "bs16_dense_baselines.md").write_text(render_bs16_dense_markdown(bs16_dense), encoding="utf-8")
    write_csv(out / "main_matrix_completed.csv", main_csv_rows, main_csv_cols)
    (out / "main_matrix_completed.md").write_text(render_main_matrix_completed_markdown(main_completed), encoding="utf-8")
    write_csv(out / "bs16_loo_symmetry.csv", loo_csv_rows, loo_csv_cols)
    (out / "bs16_loo_symmetry.md").write_text(render_bs16_loo_markdown(bs16_loo), encoding="utf-8")

    task_counts: dict[str, int] = defaultdict(int)
    for row in cache_rows:
        task_counts[str(row["task"])] += 1

    summary_payload = {
        "schema_version": 1,
        "status": "PASS",
        "pack": "base_pack",
        "allow_partial": allow_partial,
        "topic08_slots": len(t08_verified),
        "expected_topic08_slots": EXPECTED_TOPIC08_SLOTS,
        "topic06_readonly_slots": len(t06_verified),
        "topic07_readonly_slots": t07_shared_count,
        "combined_total_slots": len(combined_slots),
        "topic08_task_counts": dict(sorted(task_counts.items())),
        "topic08_source_sha256": observed_shas[0] if len(observed_shas) == 1 else observed_shas,
        "all_data_generation_skip": all(r["data_generation_status"] == "SKIP" for r in cache_rows),
        "complete_2x2_25pct": complete_2x2_25pct,
        "cnn_guard": cnn_guard,
        "renorm_factorial": renorm_factorial,
        "bs16_dense_baselines": bs16_dense,
        "main_matrix_completed": main_completed,
        "bs16_loo_symmetry": bs16_loo,
        "errors": [],
    }
    write_json(out / "summary.json", summary_payload)
    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Audit Topic 08 supplemental runs and combine with Topic 06 read-only baseline.")
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--topic06-ledger", type=Path, default=DEFAULT_TOPIC06_LEDGER)
    p.add_argument("--topic07-ledger", type=Path, default=DEFAULT_TOPIC07_LEDGER)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--runs-root", type=Path, default=None)
    p.add_argument("--build-ledger-from-dispatch", type=Path, default=None)
    p.add_argument("--require-single-source-sha256", action="store_true")
    p.add_argument("--expected-source-sha256", default=None)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.build_ledger_from_dispatch is not None:
        build_ledger_from_dispatch_state(args.build_ledger_from_dispatch, args.ledger)
    result = summarize_topic08(
        args.ledger,
        topic06_ledger_path=args.topic06_ledger,
        topic07_ledger_path=args.topic07_ledger,
        output_dir=args.output_dir,
        runs_root=args.runs_root,
        require_single_source_sha256=args.require_single_source_sha256,
        expected_source_sha256=args.expected_source_sha256,
        allow_partial=args.allow_partial,
        overwrite=args.overwrite,
    )
    print(
        f"PASS: Topic 08 audited {result['topic08_slots']}/{result['expected_topic08_slots']} slots "
        f"(combined={result['combined_total_slots']}, complete_2x2_25pct={result['complete_2x2_25pct']}, "
        f"sha={result['topic08_source_sha256']}) -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
