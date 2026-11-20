"""Read-only pure-inference mechanistic diagnostic exporter for `ComplexBridgeProtoNet`.

Reconstructs the exact `eval()` forward decomposition (coherence indicators,
ContrastCal power-law scaling, radial log-pressure penalty, Stage-1 striation
product kernel, hybrid LD blend gate, and support attention weights) without
modifying `complex_bridge_proto_net.py` or mutating checkpoint state, and
verifies `torch.allclose(pred_norm, model(x), atol=1e-6)` on every batch.

Supports:
- `diagnose-one`: single-checkpoint per-sample CSV, summary JSON, optional
  compressed attention-weight `.npz` export, and optional per-support
  factor-logit `.npz`/JSON export (`--save-factor-logits`).
- `diagnose-manifest`: cohort batch inference over `ledger.json` or custom
  manifest files, producing run-level summaries and the five Task 8.4
  mechanistic analysis tables:
  (i)   Q4@12.5% vs Q1@100% (`Full` vs `wo_radial_clean`)
  (ii)  f22/f64 x s1/s9 (`ContrastCal` & `StriationProduct` scale responses)
  (iii) `rho_sup`, `s_max`, `h_norm`, `w_ld` saturation & boundary-regime switching
  (iv)  Support attention `weights` structure & convex-hull pull
  (v)   Topic 07 `s1 vs s9` matched at identical `rho_sup` bins
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable, Sequence

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data_processing.input_contract import (
    METHODS,
    read_input_signature,
    require_matching_input_signature,
)
from scripts.network_training.catalog import resolve_selection
from scripts.network_training.common.h5_utils import resolve_h5_paths
from scripts.network_training.common.paths import (
    DATASETS_DIR,
    latest_time_suffixed_path,
    safe_name,
)
from scripts.network_training.neural.checkpoints import validate_checkpoint
from scripts.network_training.neural.data import DATASET_CLASSES
from scripts.network_training.neural.model import (
    build_model,
    model_config_from_checkpoint,
)
from scripts.network_training.neural.models.complex_bridge_proto_net import (
    ComplexBridgeProtoNet,
)
from scripts.network_training.neural.models.heads import complex_cat
from scripts.network_training.neural.native_data import (
    dataset_class_for_model,
    native_signature,
)
from scripts.network_training.neural.training_utils import move_model_input

BRIDGE_ARCH = "complex_BridgeProtoNet"
BRIDGE_MODEL_NAMES = frozenset(
    resolve_selection(method, BRIDGE_ARCH)["model"] for method in METHODS
)
RHO_SUP_LOW_SAMPLES = 85
RHO_SUP_HIGH_SAMPLES = 480
NEAR_ZONE_UPPER_KM = 1.15
FAR_ZONE_LOWER_KM = 1.65

RANGE_BINS = ("[0,1)", "[1,2)", "[2,3]")
RANGE_ZONES = ("near", "mid", "far")
RANGE_TERTILES = ("T1_near", "T2_mid", "T3_far")

TOPIC06_QUADRANT_CELLS: dict[str, tuple[str, str, str, str]] = {
    "Q1": ("f22", "s1", "before", "SCM"),
    "Q2": ("f22", "s1", "after", "SCM"),
    "Q3": ("f64", "s9", "before", "SCM"),
    "Q4": ("f64", "s9", "after", "SCM"),
    "Q5": ("f22", "s1", "before", "RBD"),
}
CELL_TO_TOPIC06_QUADRANT: dict[tuple[str, str, str, str], str] = {
    val: key for key, val in TOPIC06_QUADRANT_CELLS.items()
}

PER_SAMPLE_COLUMNS: tuple[str, ...] = (
    "sample_idx",
    "target_km",
    "pred_km",
    "abs_err_km",
    "signed_err_km",
    "source_segment_idx",
    "window_center_s",
    "range_bin",
    "range_zone",
    "range_tertile",
    "segment_quartile",
    "y_nw_km",
    "y_str_nw_km",
    "y_proto_km",
    "y_ld_km",
    "delta_norm_km",
    "abs_delta_norm_km",
    "w_ld",
    "ld_gate_sigmoid",
    "w_ld_over_upper",
    "rho_sup",
    "s_max",
    "h_norm",
    "one_minus_h_norm",
    "psi",
    "gamma_rad",
    "e_q",
    "e_ctx",
    "delta_e",
    "abs_delta_e",
    "u_radial",
    "v_cur",
    "v_run",
    "v_ratio",
    "eta",
    "gain",
    "log_energy",
    "spatial_coh",
    "freq_coh",
    "rad_penalty_mean",
    "rad_penalty_weighted",
    "rad_penalty_top1",
    "rad_penalty_within_100m_mean",
    "rad_penalty_nearest_true_range",
    "nearest_true_range_support_diff_km",
    "nearest_true_range_e_diff",
    "nearest_true_range_weight",
    "dir_logit_top1",
    "str_logit_top1",
    "total_logit_top1",
    "eff_support",
    "eff_support_ratio",
    "top1_weight",
    "top5_weight_sum",
    "top1_support_id",
    "top1_support_range_km",
    "top1_support_segment_idx",
    "top1_support_window_center_s",
    "expected_support_range_abs_diff_km",
    "weighted_support_range_std_km",
    "same_segment_weight",
    "within_100m_weight",
    "weights_entropy",
    "convex_hull_abs_err_km",
    "y_nw_signed_err_km",
    "support_hull_outside_dist_km",
    "inward_pull_km",
    "min_support_segment_dist",
    "min_support_time_dist_s",
    "proto_abs_err_km",
    "ld_abs_err_km",
    "proto_signed_err_km",
    "ld_signed_err_km",
    "str_nw_abs_err_km",
    "blend_gain_km",
)

DIAGNOSTIC_METRIC_KEYS: tuple[str, ...] = (
    "abs_err_km",
    "signed_err_km",
    "y_nw_km",
    "y_str_nw_km",
    "y_proto_km",
    "y_ld_km",
    "delta_norm_km",
    "abs_delta_norm_km",
    "w_ld",
    "ld_gate_sigmoid",
    "w_ld_over_upper",
    "rho_sup",
    "s_max",
    "h_norm",
    "one_minus_h_norm",
    "psi",
    "gamma_rad",
    "e_q",
    "e_ctx",
    "delta_e",
    "abs_delta_e",
    "u_radial",
    "v_cur",
    "v_run",
    "v_ratio",
    "eta",
    "gain",
    "log_energy",
    "spatial_coh",
    "freq_coh",
    "rad_penalty_mean",
    "rad_penalty_weighted",
    "rad_penalty_top1",
    "rad_penalty_within_100m_mean",
    "rad_penalty_nearest_true_range",
    "nearest_true_range_support_diff_km",
    "nearest_true_range_e_diff",
    "nearest_true_range_weight",
    "dir_logit_top1",
    "str_logit_top1",
    "total_logit_top1",
    "eff_support",
    "eff_support_ratio",
    "top1_weight",
    "top5_weight_sum",
    "expected_support_range_abs_diff_km",
    "weighted_support_range_std_km",
    "same_segment_weight",
    "within_100m_weight",
    "weights_entropy",
    "convex_hull_abs_err_km",
    "y_nw_signed_err_km",
    "support_hull_outside_dist_km",
    "inward_pull_km",
    "min_support_segment_dist",
    "min_support_time_dist_s",
    "proto_abs_err_km",
    "ld_abs_err_km",
    "proto_signed_err_km",
    "ld_signed_err_km",
    "str_nw_abs_err_km",
    "blend_gain_km",
)


@dataclass(frozen=True)
class LoadedBridgeProto:
    checkpoint: dict[str, Any]
    checkpoint_path: Path
    method: str
    model_name: str
    config: Any
    model: ComplexBridgeProtoNet
    variant: str
    buffers: dict[str, Any]


@dataclass(frozen=True)
class AlignedDatasets:
    train_paths: list[Path]
    test_paths: list[Path]
    train_dataset: Any
    test_dataset: Any
    support_ids: np.ndarray
    support_y_km: np.ndarray
    support_segment_idx: np.ndarray
    support_window_center_s: np.ndarray
    support_radial_e: np.ndarray | None


def _json_sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _json_sanitize(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def write_strict_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(_json_sanitize(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def write_dict_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if rows:
            keys: list[str] = []
            seen: set[str] = set()
            for row in rows:
                for key in row:
                    if key not in seen:
                        seen.add(key)
                        keys.append(key)
            fieldnames = keys
        else:
            fieldnames = ()
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            formatted = {}
            for key in fieldnames:
                val = row.get(key)
                if isinstance(val, float) and math.isnan(val):
                    formatted[key] = "nan"
                elif val is None:
                    formatted[key] = ""
                else:
                    formatted[key] = val
            writer.writerow(formatted)
    tmp.replace(path)


def infer_variant_from_flags(
    use_radial_clean: bool,
    use_striation_product: bool,
    use_hybrid_ld_readout: bool,
    use_batch_renorm: bool,
) -> str:
    flags = (
        bool(use_radial_clean),
        bool(use_striation_product),
        bool(use_hybrid_ld_readout),
        bool(use_batch_renorm),
    )
    mapping = {
        (True, True, True, True): "Full",
        (False, True, True, True): "wo_radial_clean",
        (True, False, True, True): "wo_striation_product",
        (True, True, False, True): "wo_hybrid_ld",
        (True, True, True, False): "wo_batch_renorm",
        (False, False, False, False): "bridge_a_equiv",
    }
    if flags in mapping:
        return mapping[flags]
    tag = "".join("T" if f else "F" for f in flags)
    return f"custom_{tag}"


def extract_checkpoint_buffers(model: ComplexBridgeProtoNet) -> dict[str, Any]:
    state = model._support_state
    if state is None:
        raise ValueError("ComplexBridgeProtoNet support state is missing.")
    valid_mask = state["valid"]
    valid_y_km = state["y_km"][valid_mask].reshape(-1).detach().cpu().numpy().astype(np.float64)
    gamma_dir = float(model.logit_scale.clamp(model.min_log_scale, model.max_log_scale).exp().item())
    gamma_str = (
        float(model.logit_str_scale.clamp(model.min_str_log_scale, model.max_str_log_scale).exp().item())
        if model.logit_str_scale is not None
        else None
    )
    renorm_steps: list[int] = []
    for mod in model.modules():
        if hasattr(mod, "freeze_stats") and hasattr(mod, "num_batches_tracked"):
            renorm_steps.append(int(mod.num_batches_tracked.item()))

    rho_sup_val = float(model.rho_sup.item())
    n_total = int(state["ids"].numel())
    n_valid = int(valid_mask.sum().item())
    return {
        "running_cv": float(model.running_cv.item()),
        "contrast_ready": bool(model.contrast_ready.item()),
        "radial_ready": bool(model.radial_ready.item()),
        "radial_mean": float(model.running_u_mean.item()),
        "radial_std": float(model.running_u_std.item()),
        "running_u_mean": float(model.running_u_mean.item()),
        "running_u_std": float(model.running_u_std.item()),
        "rho_sup": rho_sup_val,
        "rho_sup_expected_from_n": float(model._compute_rho_sup(n_total)),
        "rho_sup_low": RHO_SUP_LOW_SAMPLES,
        "rho_sup_high": RHO_SUP_HIGH_SAMPLES,
        "w_ld_upper_bound": float(model.ld_max_gate * rho_sup_val),
        "eta_weight": [float(v) for v in model.eta_weight.tolist()],
        "eta_bias": float(model.eta_bias.item()),
        "target_mean_km": float(model.target_mean_km.item()),
        "target_std_km": float(model.target_std_km.item()),
        "target_configured": bool(model.target_configured.item()),
        "logit_scale": float(model.logit_scale.item()),
        "gamma_dir": gamma_dir,
        "logit_str_scale": float(model.logit_str_scale.item()) if model.logit_str_scale is not None else None,
        "gamma_str": gamma_str,
        "radial_gate_bias": float(model.radial_gate.bias.item()) if model.radial_gate is not None else None,
        "radial_gate_weight": (
            [float(v) for v in model.radial_gate.weight.reshape(-1).tolist()]
            if model.radial_gate is not None
            else None
        ),
        "psi_gate_bias": float(model.psi_gate.bias.item()) if model.psi_gate is not None else None,
        "psi_gate_weight": (
            [float(v) for v in model.psi_gate.weight.reshape(-1).tolist()]
            if model.psi_gate is not None
            else None
        ),
        "ld_gate_bias": float(model.ld_gate.bias.item()) if model.ld_gate is not None else None,
        "ld_gate_weight": (
            [float(v) for v in model.ld_gate.weight.reshape(-1).tolist()]
            if model.ld_gate is not None
            else None
        ),
        "support_total_count": n_total,
        "support_valid_count": n_valid,
        "support_epochs_updated": int(state["epochs_updated"]),
        "support_range_min_km": float(np.min(valid_y_km)) if valid_y_km.size else float("nan"),
        "support_range_max_km": float(np.max(valid_y_km)) if valid_y_km.size else float("nan"),
        "support_range_mean_km": float(np.mean(valid_y_km)) if valid_y_km.size else float("nan"),
        "batch_renorm_tracked_min": min(renorm_steps) if renorm_steps else None,
        "batch_renorm_tracked_max": max(renorm_steps) if renorm_steps else None,
        "batch_renorm_alpha_max": min(1.0, max(renorm_steps) / 200.0) if renorm_steps else None,
    }


def load_bridge_proto_checkpoint(
    checkpoint_path: Path,
    *,
    device: str | torch.device = "cpu",
) -> LoadedBridgeProto:
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    torch_device = torch.device(device)
    checkpoint = torch.load(ckpt_path, map_location=torch_device, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid checkpoint payload in {ckpt_path}")
    method = str(checkpoint.get("method", ""))
    if method not in METHODS:
        raise ValueError(f"Unsupported checkpoint method {method!r} in {ckpt_path}")
    expected_model_name = resolve_selection(method, BRIDGE_ARCH)["model"]
    dataset_name = str(checkpoint.get("dataset_name", ""))
    validate_checkpoint(
        checkpoint,
        method=method,
        model_name=expected_model_name,
        dataset_name=dataset_name,
    )
    model_name, config = model_config_from_checkpoint(checkpoint)
    if model_name not in BRIDGE_MODEL_NAMES:
        raise ValueError(f"Checkpoint model {model_name!r} is not {BRIDGE_ARCH}")
    model = build_model(model_name, config).to(torch_device)
    if not isinstance(model, ComplexBridgeProtoNet):
        raise TypeError(f"Expected ComplexBridgeProtoNet instance, got {type(model).__name__}")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()

    if not bool(model.target_configured) or model._support_state is None:
        raise ValueError(f"Restored checkpoint {ckpt_path} has no configured support state.")
    if not bool(model._support_state["valid"].any()):
        raise ValueError(f"Restored checkpoint {ckpt_path} has zero valid support prototypes.")
    y_mean_ckpt = float(checkpoint["target_mean_km"])
    y_std_ckpt = float(checkpoint["target_std_km"])
    if not (
        math.isclose(y_mean_ckpt, float(model.target_mean_km.item()), rel_tol=1e-5, abs_tol=1e-6)
        and math.isclose(y_std_ckpt, float(model.target_std_km.item()), rel_tol=1e-5, abs_tol=1e-6)
    ):
        raise ValueError(f"Target normalization buffers disagree with checkpoint scalars in {ckpt_path}")

    variant = infer_variant_from_flags(
        config.use_radial_clean,
        config.use_striation_product,
        config.use_hybrid_ld_readout,
        config.use_batch_renorm,
    )
    buffers = extract_checkpoint_buffers(model)
    return LoadedBridgeProto(
        checkpoint=checkpoint,
        checkpoint_path=ckpt_path.resolve(),
        method=method,
        model_name=model_name,
        config=config,
        model=model,
        variant=variant,
        buffers=buffers,
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matches_signature(path: Path, expected_signature: dict[str, Any], method: str) -> bool:
    try:
        with h5py.File(path, "r") as h5:
            if "/X" not in h5 or "/y_range_km" not in h5:
                return False
            x_shape = tuple(int(v) for v in h5["/X"].shape)
            n_labels = int(np.asarray(h5["/y_range_km"]).reshape(-1).shape[0])
            from scripts.network_training.common.h5_utils import metadata_layout_axes
            from scripts.data_processing.input_contract import FEATURE_AXIS

            axes = metadata_layout_axes(h5, x_shape, n_labels, FEATURE_AXIS[method], path)
            if axes is None:
                return False
            _, feat_ax, freq_ax, _ = axes
            shape_chw = (2, x_shape[feat_ax], x_shape[freq_ax])
            sig = read_input_signature(h5, shape_chw, method)
            return sig == expected_signature
    except Exception:
        return False


def _sort_key_tuple(values: tuple[Any, ...]) -> tuple[tuple[int, Any], ...]:
    return tuple((0, "") if v is None else (1, v) for v in values)


def _search_h5_candidates(
    filename: str,
    variant_dir_name: str,
    method: str,
    h5_roots: Sequence[Path],
    expected_signature: dict[str, Any],
) -> Path:
    candidates: list[Path] = []
    for root in h5_roots:
        if not root.exists():
            continue
        direct_variants = [
            root / variant_dir_name / filename,
            root / "Datasets" / variant_dir_name / filename,
            root / method / variant_dir_name / filename,
        ]
        for cand in direct_variants:
            if cand.is_file():
                candidates.append(cand)
        for pattern in (
            f"*/Datasets/{variant_dir_name}/{filename}",
            f"{method}/*/Datasets/{variant_dir_name}/{filename}",
            f"archive/{method}/*/Datasets/{variant_dir_name}/{filename}",
            f"*/{variant_dir_name}/{filename}",
        ):
            for cand in root.glob(pattern):
                if cand.is_file():
                    candidates.append(cand)
        if not candidates and not (root / "runs").exists():
            search_base = root / method if (root / method).is_dir() else root
            for cand in search_base.rglob(filename):
                if cand.is_file():
                    candidates.append(cand)

    deduped = sorted({p.resolve() for p in candidates})
    if not deduped:
        raise FileNotFoundError(
            f"Unable to locate {filename} (variant={variant_dir_name}, method={method}) under {[str(r) for r in h5_roots]}."
        )
    same_variant = [p for p in deduped if p.parent.name == variant_dir_name]
    pool = same_variant if same_variant else deduped
    sig_matched = [p for p in pool if _matches_signature(p, expected_signature, method)]
    if not sig_matched:
        raise ValueError(
            f"Found candidate HDF5 {filename} under {[str(r) for r in h5_roots]}, but none matched checkpoint input_signature."
        )
    if len(sig_matched) == 1:
        return sig_matched[0]

    # Multiple matches (e.g., active datasets/ and archive/): accept if byte-identical, preferring non-archive.
    hashes = {_file_sha256(p): p for p in sig_matched}
    if len(hashes) > 1:
        raise ValueError(
            f"Ambiguous non-identical HDF5 matches for {filename}: {[str(p) for p in sig_matched]}"
        )
    non_archive = [p for p in sig_matched if "archive" not in p.parts]
    return non_archive[0] if non_archive else sig_matched[0]


def _resolve_existing_path(raw: Path) -> Path | None:
    if raw.is_file():
        return raw.resolve()
    rel = ROOT / raw
    if rel.is_file():
        return rel.resolve()
    return None


def _pair_test_from_train(train_path: Path) -> Path | None:
    if train_path.name.endswith("_train.h5"):
        paired = train_path.with_name(train_path.name[:-9] + "_test.h5")
        if paired.is_file():
            return paired.resolve()
    tests = sorted(p.resolve() for p in train_path.parent.glob("*_test.h5") if p.is_file())
    if len(tests) == 1:
        return tests[0]
    return None


def resolve_dataset_paths(
    checkpoint: dict[str, Any],
    *,
    test_h5: Sequence[Path] | None = None,
    train_h5: Sequence[Path] | None = None,
    dataset_dir: Path | None = None,
    h5_roots: Sequence[Path] | None = None,
) -> tuple[list[Path], list[Path]]:
    method = str(checkpoint["method"])
    expected_signature = checkpoint["input_signature"]
    roots: list[Path] = [Path(r) for r in (h5_roots or ())]
    if test_h5:
        for tpath in test_h5:
            parent = Path(tpath).resolve().parent
            if parent.is_dir() and parent not in roots:
                roots.append(parent)
    if DATASETS_DIR.is_dir() and DATASETS_DIR not in roots:
        roots.append(DATASETS_DIR)

    raw_sources = [Path(p) for p in checkpoint.get("source_h5_paths", [])]
    train_sources = [p for p in raw_sources if not p.name.endswith("_val.h5")]
    if not train_sources and raw_sources:
        train_sources = raw_sources

    resolved_train: list[Path] = []
    if train_h5:
        resolved_train = resolve_h5_paths([str(p) for p in train_h5])
    elif dataset_dir is not None:
        ddir = Path(dataset_dir)
        if not ddir.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {ddir}")
        matched = [ddir / p.name for p in train_sources if (ddir / p.name).is_file()]
        resolved_train = sorted({p.resolve() for p in matched}) if len(matched) == len(train_sources) and train_sources else resolve_h5_paths([str(ddir / "*_train.h5")])
    else:
        direct = [_resolve_existing_path(p) for p in train_sources]
        if train_sources and all(p is not None for p in direct):
            resolved_train = [p for p in direct if p is not None]
        elif train_sources:
            resolved_train = [
                _search_h5_candidates(src.name, src.parent.name, method, roots, expected_signature)
                for src in train_sources
            ]
        else:
            ds_name = str(checkpoint.get("dataset_name", ""))
            ds_path = Path(ds_name)
            if ds_path.is_dir():
                resolved_train = resolve_h5_paths([str(ds_path / "*_train.h5")])
            elif (DATASETS_DIR / ds_name).is_dir():
                resolved_train = resolve_h5_paths([str((DATASETS_DIR / ds_name) / "*_train.h5")])
            else:
                raise FileNotFoundError("Checkpoint lacks source_h5_paths and no --train-h5/--dataset-dir was supplied.")

    resolved_test: list[Path] = []
    if test_h5:
        resolved_test = resolve_h5_paths([str(p) for p in test_h5])
    elif dataset_dir is not None:
        ddir = Path(dataset_dir)
        candidates: list[Path] = []
        for tp in resolved_train:
            if tp.name.endswith("_train.h5"):
                cand = ddir / (tp.name[:-9] + "_test.h5")
                if cand.is_file():
                    candidates.append(cand.resolve())
        resolved_test = sorted(set(candidates)) if candidates else resolve_h5_paths([str(ddir / "*_test.h5")])
    else:
        paired_tests: list[Path] = []
        for tp in resolved_train:
            cand = _pair_test_from_train(tp)
            if cand is not None:
                paired_tests.append(cand)
        if len(paired_tests) == len(resolved_train) and paired_tests:
            resolved_test = sorted(set(paired_tests))
        else:
            searched: list[Path] = []
            for tp in resolved_train:
                if tp.name.endswith("_train.h5"):
                    test_name = tp.name[:-9] + "_test.h5"
                    searched.append(
                        _search_h5_candidates(test_name, tp.parent.name, method, roots, expected_signature)
                    )
            if not searched:
                raise FileNotFoundError(
                    f"Unable to locate *_test.h5 paired with training HDF5 {[str(p) for p in resolved_train]}."
                )
            resolved_test = sorted(set(searched))

    return resolved_train, resolved_test


def load_and_validate_datasets(
    loaded: LoadedBridgeProto,
    *,
    test_h5: Sequence[Path] | None = None,
    train_h5: Sequence[Path] | None = None,
    dataset_dir: Path | None = None,
    h5_roots: Sequence[Path] | None = None,
) -> AlignedDatasets:
    ckpt = loaded.checkpoint
    method = loaded.method
    model_name = loaded.model_name
    config = loaded.config
    normalize_input = bool(ckpt["input_normalized_per_sample"])

    train_paths, test_paths = resolve_dataset_paths(
        ckpt,
        test_h5=test_h5,
        train_h5=train_h5,
        dataset_dir=dataset_dir,
        h5_roots=h5_roots,
    )
    ds_cls = dataset_class_for_model(model_name, DATASET_CLASSES[method])
    train_ds = ds_cls(train_paths, normalize_input=normalize_input)
    test_ds = ds_cls(test_paths, normalize_input=normalize_input)

    try:
        expected_rows = config.input_elements if method == "RBD" else config.input_pairs
        for label, ds in (("train", train_ds), ("test", test_ds)):
            if ds.input_shape is None or (expected_rows, config.input_freq_bins) != ds.input_shape[1:]:
                raise ValueError(
                    f"Checkpoint shape (2, {expected_rows}, {config.input_freq_bins}) disagrees with {label} shape {ds.input_shape}."
                )
            require_matching_input_signature(
                ckpt["input_signature"], ds.input_signature, f"Diagnostics checkpoint/{label}"
            )
            if ckpt.get("native_input_signature") != native_signature(ds):
                raise ValueError(f"Diagnostics {label} native input representation differs from checkpoint")

        state = loaded.model._support_state
        assert state is not None
        all_ids = state["ids"].detach().cpu().numpy().astype(np.int64)
        ckpt_train_idx = ckpt.get("train_indices")
        if ckpt_train_idx is not None:
            expected_ids = np.asarray(sorted(int(v) for v in ckpt_train_idx), dtype=np.int64)
            if all_ids.shape != expected_ids.shape or not np.array_equal(all_ids, expected_ids):
                raise ValueError("Checkpoint train_indices disagree with restored support_state ids.")

        valid_mask = state["valid"].detach().cpu().numpy().astype(bool)
        support_ids = all_ids[valid_mask]
        if np.any(support_ids < 0) or np.any(support_ids >= len(train_ds)):
            raise ValueError(
                f"Support ids out of range for train dataset of length {len(train_ds)}."
            )
        support_y_km = state["y_km"][state["valid"]].reshape(-1).detach().cpu().numpy().astype(np.float64)
        ds_train_labels = np.asarray([train_ds.labels[int(i)] for i in support_ids], dtype=np.float64)
        if not np.allclose(support_y_km, ds_train_labels, rtol=1.0e-4, atol=1.0e-4):
            raise ValueError("Support prototype y_km values disagree with aligned training HDF5 labels.")

        support_segment_idx = np.asarray(
            [train_ds.source_segment_idx[int(i)] for i in support_ids], dtype=np.int64
        )
        support_window_center_s = np.asarray(
            [train_ds.window_center_s[int(i)] for i in support_ids], dtype=np.float64
        )
        support_radial_e = (
            state["radial_e"][state["valid"]].reshape(-1).detach().cpu().numpy().astype(np.float64)
            if loaded.model.use_radial_clean
            else None
        )
    except Exception:
        train_ds.close()
        test_ds.close()
        raise

    return AlignedDatasets(
        train_paths=train_paths,
        test_paths=test_paths,
        train_dataset=train_ds,
        test_dataset=test_ds,
        support_ids=support_ids,
        support_y_km=support_y_km,
        support_segment_idx=support_segment_idx,
        support_window_center_s=support_window_center_s,
        support_radial_e=support_radial_e,
    )


def _assign_range_bin(r_km: float) -> str:
    if r_km < 0.0:
        return "<0"
    if r_km < 1.0:
        return "[0,1)"
    if r_km < 2.0:
        return "[1,2)"
    if r_km <= 3.0:
        return "[2,3]"
    return ">3"


def _assign_range_zone(r_km: float) -> str:
    if r_km < NEAR_ZONE_UPPER_KM:
        return "near"
    if r_km < FAR_ZONE_LOWER_KM:
        return "mid"
    return "far"


def _assign_range_tertiles(targets: np.ndarray) -> list[str]:
    if targets.size == 0:
        return []
    q1, q2 = np.quantile(targets, [1.0 / 3.0, 2.0 / 3.0])
    if math.isclose(float(q1), float(q2), rel_tol=0.0, abs_tol=1e-12):
        return ["T2_mid"] * int(targets.size)
    labels: list[str] = []
    for val in targets.tolist():
        if val <= q1:
            labels.append("T1_near")
        elif val <= q2:
            labels.append("T2_mid")
        else:
            labels.append("T3_far")
    return labels


def _assign_segment_quartiles(n_samples: int) -> list[str]:
    if n_samples <= 0:
        return []
    labels: list[str] = []
    for idx in range(n_samples):
        q = min(3, (idx * 4) // n_samples)
        labels.append(f"seg_q{q + 1}")
    return labels


@torch.no_grad()
def decompose_bridge_proto_batch(
    model: ComplexBridgeProtoNet,
    batch_input: torch.Tensor | dict[str, torch.Tensor],
    *,
    y_mean_km: float,
    y_std_km: float,
    target_km: torch.Tensor,
    query_segment_idx: np.ndarray,
    query_window_center_s: np.ndarray,
    support_ids: np.ndarray,
    support_segment_idx: np.ndarray,
    support_window_center_s: np.ndarray,
    return_factor_tensors: bool = False,
) -> (
    tuple[dict[str, np.ndarray], np.ndarray, float]
    | tuple[dict[str, np.ndarray], np.ndarray, float, dict[str, Any]]
):
    """Replicate ComplexBridgeProtoNet eval() forward step-by-step and verify exact parity."""
    if model.training:
        raise RuntimeError("Model must be in eval() mode for pure-inference diagnostics.")
    features = batch_input["features"] if isinstance(batch_input, dict) else batch_input
    if (
        features.ndim != 4
        or features.shape[0] < 1
        or tuple(features.shape[1:]) != (2, model.expected_rows, model.input_freq_bins)
    ):
        raise ValueError(f"Unexpected input feature shape {tuple(features.shape)}.")

    direct_pred_norm = model(batch_input)

    x_depth_raw, x_lag_raw = model.stem(features)
    c_ind = model._coherence_indicators(x_lag_raw)

    z_d0, z_d_final = model._run_stream(model.depth_backbone, x_depth_raw)
    z_l0, z_l_final = model._run_stream(model.lag_backbone, x_lag_raw)
    z_complex = complex_cat([z_d_final, z_l_final])
    zr, zi = z_complex.chunk(2, dim=1)
    mag = torch.sqrt(zr.square() + zi.square() + 1.0e-8)
    h_raw = model.modal_pool(mag).flatten(start_dim=1)
    u_radial = 0.5 * torch.log(h_raw.square().mean(dim=-1, keepdim=True) + 1.0e-8)

    mu_h = h_raw.mean(dim=-1, keepdim=True)
    std_h = torch.sqrt(h_raw.var(dim=-1, correction=0, keepdim=True) + 1.0e-12)
    v_cur = std_h / (mu_h + 1.0e-5)
    v_run = model.running_cv.to(dtype=h_raw.dtype, device=h_raw.device).clamp_min(1.0e-5)
    v_ratio = (v_run / (v_cur + 1.0e-5)).clamp(0.25, 4.0)

    b = features.shape[0]
    nan_col = torch.full((b, 1), float("nan"), dtype=h_raw.dtype, device=h_raw.device)

    if not model.use_striation_product:
        h_cal = h_raw
        z_str: torch.Tensor | None = None
        eta = nan_col
        gain = nan_col
    else:
        if bool(model.contrast_ready):
            eta_logit = (
                torch.matmul(
                    c_ind.to(dtype=h_raw.dtype),
                    model.eta_weight.to(dtype=h_raw.dtype).unsqueeze(-1),
                )
                + model.eta_bias.to(dtype=h_raw.dtype)
            )
            eta = 1.0 - model.eta_damping * torch.sigmoid(eta_logit)
            gain = torch.pow(v_ratio, model.contrast_exponent * eta).clamp(
                model.contrast_min_gain, model.contrast_max_gain
            )
            h_cal = mu_h * torch.pow((h_raw + 1.0e-6) / (mu_h + 1.0e-6), gain)
        else:
            eta = nan_col
            gain = torch.ones_like(v_cur)
            h_cal = h_raw
        z_early = complex_cat([z_d0, z_l0])
        z_str = model._encode_striation(z_early)

    z_dir = F.normalize(model.embed_proj(h_cal), p=2.0, dim=-1, eps=1.0e-8)
    e_q = model._standardize_radial(u_radial) if model.use_radial_clean else None

    state = model._support_state
    assert state is not None
    valid_mask = state["valid"]
    s_z = state["embeds"][valid_mask].to(dtype=z_dir.dtype, device=z_dir.device)
    s_y = state["y_norm"][valid_mask].to(dtype=z_dir.dtype, device=z_dir.device)
    s_y_km = state["y_km"][valid_mask].to(dtype=z_dir.dtype, device=z_dir.device)
    s_e = (
        state["radial_e"][valid_mask].to(dtype=z_dir.dtype, device=z_dir.device)
        if model.use_radial_clean
        else None
    )
    s_str = (
        state["str_embeds"][valid_mask].to(dtype=z_dir.dtype, device=z_dir.device)
        if model.use_striation_product
        else None
    )

    cos_sim = torch.matmul(z_dir, s_z.transpose(0, 1))
    scale = model.logit_scale.clamp(model.min_log_scale, model.max_log_scale).exp()
    dir_logits = scale * cos_sim
    logits = dir_logits

    if model.use_radial_clean:
        assert model.radial_gate is not None and e_q is not None and s_e is not None
        gamma_rad = 2.0 * torch.sigmoid(model.radial_gate(c_ind.to(dtype=z_dir.dtype)))
        sq_diff_e = (e_q - s_e.transpose(0, 1)).square().clamp(max=4.0)
        rad_penalty = gamma_rad * sq_diff_e
        logits = logits - rad_penalty
    else:
        gamma_rad = nan_col
        rad_penalty = None

    if model.use_striation_product:
        assert (
            model.psi_gate is not None
            and model.logit_str_scale is not None
            and z_str is not None
            and s_str is not None
        )
        gamma_str = model.logit_str_scale.clamp(
            model.min_str_log_scale, model.max_str_log_scale
        ).exp()
        psi = torch.sigmoid(model.psi_gate(c_ind.to(dtype=z_dir.dtype)))
        str_sim = torch.matmul(z_str, s_str.transpose(0, 1))
        str_logits_contrib = (psi * gamma_str) * str_sim
        logits = logits + str_logits_contrib
        logits_str = gamma_str * str_sim
        weights_str = torch.softmax(logits_str, dim=-1)
        y_str_nw = torch.matmul(weights_str, s_y)
    else:
        psi = nan_col
        str_logits_contrib = None
        y_str_nw = None

    weights = torch.softmax(logits, dim=-1)
    y_nw = torch.matmul(weights, s_y)
    z_ctx = torch.matmul(weights, s_z)

    if model.use_radial_clean:
        assert e_q is not None and s_e is not None
        e_ctx = torch.matmul(weights, s_e)
        delta_e = (e_q - e_ctx).clamp(-2.5, 2.5)
        res_in = torch.cat([h_cal, z_dir - z_ctx, delta_e], dim=-1)
    else:
        e_ctx = nan_col
        delta_e = nan_col
        res_in = torch.cat([h_cal, z_dir - z_ctx], dim=-1)

    delta_norm = model.residual_bound * torch.tanh(model.residual_head(res_in))
    y_proto = y_nw + delta_norm

    s_max = cos_sim.max(dim=-1, keepdim=True).values.clamp(-1.0, 1.0)
    m_eff = weights.new_full((weights.shape[0], 1), max(float(weights.shape[1]), 2.0))
    ent = -(weights * torch.log(weights + 1.0e-8)).sum(dim=-1, keepdim=True)
    h_norm = (ent / torch.log(m_eff)).clamp(0.0, 1.0)

    rho = model.rho_sup.to(dtype=h_cal.dtype, device=h_cal.device)
    rho_col = rho.reshape(1, 1).expand(b, 1)

    if model.use_hybrid_ld_readout:
        assert (
            model.ld_feat_norm is not None
            and model.ld_mlp is not None
            and model.ld_head is not None
            and model.ld_gate is not None
        )
        f_raw = (
            torch.cat([h_cal, z_str], dim=-1)
            if (model.use_striation_product and z_str is not None)
            else h_cal
        )
        f_scaled = rho * f_raw + (1.0 - rho) * f_raw.detach()
        y_ld_norm, _ = model.ld_head.forward_with_logits(
            model.ld_mlp(model.ld_feat_norm(f_scaled))
        )
        gate_in = torch.cat([s_max, 1.0 - h_norm, c_ind.to(dtype=f_raw.dtype)], dim=-1)
        ld_gate_sigmoid = torch.sigmoid(model.ld_gate(gate_in))
        w_ld = (model.ld_max_gate * rho) * ld_gate_sigmoid
        pred_norm = (1.0 - w_ld) * y_proto + w_ld * y_ld_norm
    else:
        y_ld_norm = None
        ld_gate_sigmoid = nan_col
        w_ld = nan_col
        pred_norm = y_proto

    if not torch.allclose(pred_norm, direct_pred_norm, atol=1.0e-6):
        max_diff = float((pred_norm - direct_pred_norm).abs().max().item())
        raise RuntimeError(
            f"ComplexBridgeProtoNet pure-inference parity check failed: max_diff={max_diff:.3e} > 1e-6"
        )
    parity_diff = float((pred_norm - direct_pred_norm).abs().max().item())

    # Convert outputs to km and compute attention / radial diagnostics on numpy/CPU.
    target_np = target_km.detach().cpu().numpy().reshape(-1).astype(np.float64)
    pred_km_np = (pred_norm.detach().cpu().numpy().reshape(-1) * y_std_km + y_mean_km).astype(np.float64)
    y_nw_km_np = (y_nw.detach().cpu().numpy().reshape(-1) * y_std_km + y_mean_km).astype(np.float64)
    y_proto_km_np = (y_proto.detach().cpu().numpy().reshape(-1) * y_std_km + y_mean_km).astype(np.float64)
    y_str_nw_km_np = (
        (y_str_nw.detach().cpu().numpy().reshape(-1) * y_std_km + y_mean_km).astype(np.float64)
        if y_str_nw is not None
        else np.full(b, np.nan, dtype=np.float64)
    )
    y_ld_km_np = (
        (y_ld_norm.detach().cpu().numpy().reshape(-1) * y_std_km + y_mean_km).astype(np.float64)
        if y_ld_norm is not None
        else np.full(b, np.nan, dtype=np.float64)
    )
    delta_norm_km_np = (delta_norm.detach().cpu().numpy().reshape(-1) * y_std_km).astype(np.float64)

    w_np = weights.detach().cpu().numpy().astype(np.float64)
    s_y_km_np = s_y_km.detach().cpu().numpy().reshape(-1).astype(np.float64)
    m_valid = w_np.shape[1]

    top1_pos = np.argmax(w_np, axis=1)
    row_idx = np.arange(b)
    top1_weight = w_np[row_idx, top1_pos]
    k_top = min(5, m_valid)
    top5_weight_sum = np.sort(w_np, axis=1)[:, -k_top:].sum(axis=1)
    eff_support = 1.0 / np.maximum(np.sum(w_np * w_np, axis=1), 1.0e-12)

    range_diffs = np.abs(s_y_km_np[None, :] - target_np[:, None])
    expected_range_diff = np.sum(w_np * range_diffs, axis=1)
    within_100m_mask = range_diffs <= 0.100
    within_100m_weight = np.sum(w_np * within_100m_mask, axis=1)
    same_seg_mask = support_segment_idx[None, :] == query_segment_idx[:, None]
    same_segment_weight = np.sum(w_np * same_seg_mask, axis=1)

    weighted_std_km = np.sqrt(
        np.maximum(np.sum(w_np * np.square(s_y_km_np[None, :] - y_nw_km_np[:, None]), axis=1), 0.0)
    )
    s_min_km = float(np.min(s_y_km_np))
    s_max_km = float(np.max(s_y_km_np))
    s_mean_km = float(np.mean(s_y_km_np))
    hull_outside = np.maximum(0.0, np.maximum(s_min_km - target_np, target_np - s_max_km))
    y_nw_signed_err = y_nw_km_np - target_np
    pull_sign = np.where(np.abs(s_mean_km - target_np) > 1.0e-9, np.sign(s_mean_km - target_np), 0.0)
    inward_pull = pull_sign * y_nw_signed_err

    min_seg_dist = np.min(np.abs(support_segment_idx[None, :] - query_segment_idx[:, None]), axis=1).astype(np.int64)
    min_time_dist = np.min(np.abs(support_window_center_s[None, :] - query_window_center_s[:, None]), axis=1)

    nearest_idx = np.argmin(range_diffs, axis=1)
    nearest_diff_km = range_diffs[row_idx, nearest_idx]
    nearest_weight = w_np[row_idx, nearest_idx]

    dir_logits_np = dir_logits.detach().cpu().numpy().astype(np.float64)
    logits_np = logits.detach().cpu().numpy().astype(np.float64)
    dir_logit_top1 = dir_logits_np[row_idx, top1_pos]
    total_logit_top1 = logits_np[row_idx, top1_pos]
    str_logits_np: np.ndarray | None = None
    if str_logits_contrib is not None:
        str_logits_np = str_logits_contrib.detach().cpu().numpy().astype(np.float64)
        str_logit_top1 = str_logits_np[row_idx, top1_pos]
    else:
        str_logit_top1 = np.full(b, np.nan, dtype=np.float64)

    rad_pen_np: np.ndarray | None = None
    if rad_penalty is not None and e_q is not None and s_e is not None:
        rad_pen_np = rad_penalty.detach().cpu().numpy().astype(np.float64)
        e_q_np = e_q.detach().cpu().numpy().reshape(-1).astype(np.float64)
        s_e_np = s_e.detach().cpu().numpy().reshape(-1).astype(np.float64)
        rad_penalty_mean = np.mean(rad_pen_np, axis=1)
        rad_penalty_weighted = np.sum(w_np * rad_pen_np, axis=1)
        rad_penalty_top1 = rad_pen_np[row_idx, top1_pos]
        rad_penalty_nearest = rad_pen_np[row_idx, nearest_idx]
        nearest_e_diff = e_q_np - s_e_np[nearest_idx]
        within_cnt = np.sum(within_100m_mask, axis=1)
        rad_penalty_within_100m = np.where(
            within_cnt > 0,
            np.sum(rad_pen_np * within_100m_mask, axis=1) / np.maximum(within_cnt, 1),
            np.nan,
        )
    else:
        rad_penalty_mean = np.full(b, np.nan, dtype=np.float64)
        rad_penalty_weighted = np.full(b, np.nan, dtype=np.float64)
        rad_penalty_top1 = np.full(b, np.nan, dtype=np.float64)
        rad_penalty_within_100m = np.full(b, np.nan, dtype=np.float64)
        rad_penalty_nearest = np.full(b, np.nan, dtype=np.float64)
        nearest_e_diff = np.full(b, np.nan, dtype=np.float64)

    c_np = c_ind.detach().cpu().numpy().astype(np.float64)
    w_ld_np = w_ld.detach().cpu().numpy().reshape(-1).astype(np.float64)
    rho_np = rho_col.detach().cpu().numpy().reshape(-1).astype(np.float64)
    ld_active_mask = (rho_np > 0.0) if model.use_hybrid_ld_readout else np.zeros(b, dtype=bool)
    w_ld_over_upper = np.where(
        ld_active_mask,
        w_ld_np / np.maximum(model.ld_max_gate * rho_np, 1.0e-12),
        np.nan,
    )
    e_q_out = (
        e_q.detach().cpu().numpy().reshape(-1).astype(np.float64)
        if e_q is not None
        else np.full(b, np.nan, dtype=np.float64)
    )
    e_ctx_out = e_ctx.detach().cpu().numpy().reshape(-1).astype(np.float64)
    delta_e_out = delta_e.detach().cpu().numpy().reshape(-1).astype(np.float64)

    abs_err = np.abs(pred_km_np - target_np)
    proto_abs_err = np.abs(y_proto_km_np - target_np)
    ld_abs_err = np.abs(y_ld_km_np - target_np)
    str_nw_abs_err = np.abs(y_str_nw_km_np - target_np)

    arrays: dict[str, np.ndarray] = {
        "target_km": target_np,
        "pred_km": pred_km_np,
        "abs_err_km": abs_err,
        "signed_err_km": pred_km_np - target_np,
        "y_nw_km": y_nw_km_np,
        "y_str_nw_km": y_str_nw_km_np,
        "y_proto_km": y_proto_km_np,
        "y_ld_km": y_ld_km_np,
        "delta_norm_km": delta_norm_km_np,
        "abs_delta_norm_km": np.abs(delta_norm_km_np),
        "w_ld": w_ld_np,
        "ld_gate_sigmoid": ld_gate_sigmoid.detach().cpu().numpy().reshape(-1).astype(np.float64),
        "w_ld_over_upper": w_ld_over_upper,
        "rho_sup": rho_np,
        "s_max": s_max.detach().cpu().numpy().reshape(-1).astype(np.float64),
        "h_norm": h_norm.detach().cpu().numpy().reshape(-1).astype(np.float64),
        "one_minus_h_norm": (1.0 - h_norm).detach().cpu().numpy().reshape(-1).astype(np.float64),
        "psi": psi.detach().cpu().numpy().reshape(-1).astype(np.float64),
        "gamma_rad": gamma_rad.detach().cpu().numpy().reshape(-1).astype(np.float64),
        "e_q": e_q_out,
        "e_ctx": e_ctx_out,
        "delta_e": delta_e_out,
        "abs_delta_e": np.abs(delta_e_out),
        "u_radial": u_radial.detach().cpu().numpy().reshape(-1).astype(np.float64),
        "v_cur": v_cur.detach().cpu().numpy().reshape(-1).astype(np.float64),
        "v_run": v_run.detach().cpu().numpy().reshape(-1).astype(np.float64).repeat(b) if v_run.numel() == 1 else v_run.detach().cpu().numpy().reshape(-1).astype(np.float64),
        "v_ratio": v_ratio.detach().cpu().numpy().reshape(-1).astype(np.float64),
        "eta": eta.detach().cpu().numpy().reshape(-1).astype(np.float64),
        "gain": gain.detach().cpu().numpy().reshape(-1).astype(np.float64),
        "log_energy": c_np[:, 0],
        "spatial_coh": c_np[:, 1],
        "freq_coh": c_np[:, 2],
        "rad_penalty_mean": rad_penalty_mean,
        "rad_penalty_weighted": rad_penalty_weighted,
        "rad_penalty_top1": rad_penalty_top1,
        "rad_penalty_within_100m_mean": rad_penalty_within_100m,
        "rad_penalty_nearest_true_range": rad_penalty_nearest,
        "nearest_true_range_support_diff_km": nearest_diff_km,
        "nearest_true_range_e_diff": nearest_e_diff,
        "nearest_true_range_weight": nearest_weight,
        "dir_logit_top1": dir_logit_top1,
        "str_logit_top1": str_logit_top1,
        "total_logit_top1": total_logit_top1,
        "eff_support": eff_support,
        "eff_support_ratio": eff_support / float(m_valid),
        "top1_weight": top1_weight,
        "top5_weight_sum": top5_weight_sum,
        "top1_support_id": support_ids[top1_pos].astype(np.int64),
        "top1_support_range_km": s_y_km_np[top1_pos],
        "top1_support_segment_idx": support_segment_idx[top1_pos].astype(np.int64),
        "top1_support_window_center_s": support_window_center_s[top1_pos].astype(np.float64),
        "expected_support_range_abs_diff_km": expected_range_diff,
        "weighted_support_range_std_km": weighted_std_km,
        "same_segment_weight": same_segment_weight,
        "within_100m_weight": within_100m_weight,
        "weights_entropy": ent.detach().cpu().numpy().reshape(-1).astype(np.float64),
        "convex_hull_abs_err_km": np.abs(y_nw_signed_err),
        "y_nw_signed_err_km": y_nw_signed_err,
        "support_hull_outside_dist_km": hull_outside,
        "inward_pull_km": inward_pull,
        "min_support_segment_dist": min_seg_dist,
        "min_support_time_dist_s": min_time_dist,
        "proto_abs_err_km": proto_abs_err,
        "ld_abs_err_km": ld_abs_err,
        "proto_signed_err_km": y_proto_km_np - target_np,
        "ld_signed_err_km": y_ld_km_np - target_np,
        "str_nw_abs_err_km": str_nw_abs_err,
        "blend_gain_km": proto_abs_err - abs_err,
    }
    if not return_factor_tensors:
        return arrays, w_np.astype(np.float32), parity_diff
    factor_dict: dict[str, Any] = {
        "dir_logits": dir_logits_np,
        "rad_penalty": rad_pen_np if rad_pen_np is not None else np.zeros_like(dir_logits_np),
        "str_logits_contrib": (
            str_logits_np if str_logits_np is not None else np.zeros_like(dir_logits_np)
        ),
        "total_logits": logits_np,
        "weights": w_np,
        "has_radial_clean": bool(model.use_radial_clean),
        "has_striation_product": bool(model.use_striation_product),
    }
    return arrays, w_np.astype(np.float32), parity_diff, factor_dict


def _validate_factor_query_indices(
    query_indices: Sequence[int],
    n_test: int | None = None,
) -> list[int]:
    if len(query_indices) == 0:
        raise ValueError("factor_query_indices must be non-empty.")
    validated: list[int] = []
    seen: set[int] = set()
    for raw_idx in query_indices:
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, (int, np.integer)):
            raise ValueError(f"factor_query_indices must contain integers, got {raw_idx!r}.")
        idx = int(raw_idx)
        if idx < 0:
            raise ValueError(
                f"factor_query_indices entry {idx} must be non-negative."
                if n_test is None
                else f"factor_query_indices entry {idx} out of range [0, {n_test})."
            )
        if n_test is not None and idx >= n_test:
            raise ValueError(f"factor_query_indices entry {idx} out of range [0, {n_test}).")
        if idx in seen:
            raise ValueError(f"Duplicate index {idx} in factor_query_indices.")
        seen.add(idx)
        validated.append(idx)
    return validated


def _select_representative_query_indices(
    target_km: np.ndarray,
    *,
    quantiles: Sequence[float] = (0.05, 0.25, 0.50, 0.75, 0.95),
) -> list[int]:
    n_test = int(target_km.shape[0])
    if n_test <= 0:
        raise ValueError("Cannot select representative queries from an empty test set.")
    order = sorted(range(n_test), key=lambda i: (float(target_km[i]), i))
    selected: list[int] = []
    seen: set[int] = set()
    for q in quantiles:
        pos = int(round(float(q) * (n_test - 1)))
        pos = max(0, min(n_test - 1, pos))
        idx = order[pos]
        if idx not in seen:
            seen.add(idx)
            selected.append(idx)

    zone_buckets: dict[str, list[int]] = {z: [] for z in RANGE_ZONES}
    for idx in order:
        zone_buckets[_assign_range_zone(float(target_km[idx]))].append(idx)

    for z_name in RANGE_ZONES:
        bucket = zone_buckets[z_name]
        if not bucket:
            continue
        if any(_assign_range_zone(float(target_km[i])) == z_name for i in selected):
            continue
        cand = bucket[len(bucket) // 2]
        if len(selected) < len(quantiles):
            selected.append(cand)
            seen.add(cand)
            continue
        zone_counts: dict[str, int] = defaultdict(int)
        for i in selected:
            zone_counts[_assign_range_zone(float(target_km[i]))] += 1
        replaceable = [
            pos_i
            for pos_i, i in enumerate(selected)
            if zone_counts[_assign_range_zone(float(target_km[i]))] >= 2
        ]
        if replaceable:
            cand_km = float(target_km[cand])
            replace_pos = min(
                replaceable,
                key=lambda pos_i: (
                    -zone_counts[_assign_range_zone(float(target_km[selected[pos_i]]))],
                    abs(float(target_km[selected[pos_i]]) - cand_km),
                    pos_i,
                ),
            )
            seen.discard(selected[replace_pos])
            selected[replace_pos] = cand
            seen.add(cand)

    selected.sort(key=lambda i: (float(target_km[i]), i))
    return selected


def _verify_factor_logits_consistency(
    dir_logits: np.ndarray,
    rad_penalty: np.ndarray,
    str_logits_contrib: np.ndarray,
    total_logits: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float, float]:
    recon_f64 = dir_logits - rad_penalty + str_logits_contrib
    recon_diff_f64 = float(np.max(np.abs(recon_f64 - total_logits)))
    recon_f32 = (
        dir_logits.astype(np.float32) - rad_penalty.astype(np.float32)
    ) + str_logits_contrib.astype(np.float32)
    recon_diff_f32 = float(np.max(np.abs(recon_f32 - total_logits.astype(np.float32))))
    if (
        not np.isfinite(recon_diff_f64)
        or not np.isfinite(recon_diff_f32)
        or recon_diff_f32 > 1.0e-6
        or not np.allclose(recon_f64, total_logits, rtol=1.0e-6, atol=1.0e-6)
    ):
        raise RuntimeError(
            "Factor logit reconstruction check failed: "
            f"f64_max_abs_diff={recon_diff_f64:.3e}, f32_max_abs_diff={recon_diff_f32:.3e}"
        )

    shifted = total_logits - np.max(total_logits, axis=1, keepdims=True)
    exp_shifted = np.exp(shifted)
    softmax_from_total = exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)
    softmax_diff = float(np.max(np.abs(softmax_from_total - weights)))
    if not np.isfinite(softmax_diff) or softmax_diff > 1.0e-6:
        raise RuntimeError(
            f"Factor softmax weight parity check failed: max_abs_diff={softmax_diff:.3e} > 1e-6"
        )
    return recon_diff_f64, recon_diff_f32, softmax_diff


def _summarize_metric_arrays(
    arrays: dict[str, np.ndarray],
    mask: np.ndarray,
    *,
    keys: Sequence[str] = DIAGNOSTIC_METRIC_KEYS,
) -> dict[str, Any]:
    count = int(np.sum(mask))
    if count == 0:
        return {"n_samples": 0}
    target = arrays["target_km"][mask]
    pred = arrays["pred_km"][mask]
    residuals = pred - target
    abs_err = np.abs(residuals)
    bias_km = float(np.mean(residuals))
    rmse_km = float(np.sqrt(np.mean(np.square(residuals))))
    debiased_rmse_km = float(np.sqrt(np.mean(np.square(residuals - bias_km))))
    metrics: dict[str, float] = {}
    for key in keys:
        vals = arrays[key][mask]
        finite = vals[np.isfinite(vals)]
        if finite.size > 0:
            metrics[key] = float(np.mean(finite))
            metrics[f"{key}__std"] = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
            metrics[f"{key}__median"] = float(np.median(finite))
            metrics[f"{key}__p90"] = float(np.quantile(finite, 0.90))
        else:
            metrics[key] = float("nan")
            metrics[f"{key}__std"] = float("nan")
            metrics[f"{key}__median"] = float("nan")
            metrics[f"{key}__p90"] = float("nan")
    return {
        "n_samples": count,
        "mae_km": float(np.mean(abs_err)),
        "rmse_km": rmse_km,
        "bias_km": bias_km,
        "debiased_rmse_km": debiased_rmse_km,
        "p95_abs_km": float(np.quantile(abs_err, 0.95)),
        "metrics": metrics,
    }


def _build_confidence_regimes(arrays: dict[str, np.ndarray]) -> np.ndarray:
    s_max = arrays["s_max"]
    one_minus_h = arrays["one_minus_h_norm"]
    s_med = float(np.median(s_max))
    c_med = float(np.median(one_minus_h))
    regimes = np.empty(s_max.shape[0], dtype=object)
    for idx in range(s_max.shape[0]):
        s_tag = "high_smax" if s_max[idx] >= s_med else "low_smax"
        h_tag = "sharp_w" if one_minus_h[idx] >= c_med else "flat_w"
        regimes[idx] = f"{s_tag}__{h_tag}"
    return regimes


def diagnose_checkpoint(
    checkpoint_path: Path,
    *,
    test_h5: Sequence[Path] | None = None,
    train_h5: Sequence[Path] | None = None,
    dataset_dir: Path | None = None,
    h5_roots: Sequence[Path] | None = None,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
    return_weights: bool = False,
    return_factor_logits: bool = False,
    factor_query_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Run read-only pure-inference decomposition for a single checkpoint."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if factor_query_indices is not None and not return_factor_logits:
        raise ValueError("factor_query_indices requires return_factor_logits=True.")
    validated_query_indices: list[int] | None = (
        _validate_factor_query_indices(factor_query_indices)
        if factor_query_indices is not None
        else None
    )
    loaded = load_bridge_proto_checkpoint(checkpoint_path, device=device)
    aligned = load_and_validate_datasets(
        loaded,
        test_h5=test_h5,
        train_h5=train_h5,
        dataset_dir=dataset_dir,
        h5_roots=h5_roots,
    )
    try:
        if validated_query_indices is not None:
            validated_query_indices = _validate_factor_query_indices(
                validated_query_indices,
                n_test=len(aligned.test_dataset),
            )
        loader = DataLoader(
            aligned.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        torch_device = torch.device(device)
        y_mean = float(loaded.checkpoint["target_mean_km"])
        y_std = float(loaded.checkpoint["target_std_km"])
        test_segs = np.asarray(aligned.test_dataset.source_segment_idx, dtype=np.int64)
        test_times = np.asarray(aligned.test_dataset.window_center_s, dtype=np.float64)

        per_batch: list[dict[str, np.ndarray]] = []
        weight_chunks: list[np.ndarray] = []
        factor_chunks: dict[str, list[np.ndarray]] = {
            "dir_logits": [],
            "rad_penalty": [],
            "str_logits_contrib": [],
            "total_logits": [],
            "weights": [],
        }
        max_parity_diff = 0.0
        offset = 0

        for batch_x, batch_y in loader:
            bs = int(batch_y.shape[0])
            batch_x_dev = move_model_input(batch_x, torch_device)
            batch_y_dev = batch_y.to(torch_device)
            if return_factor_logits:
                batch_out = decompose_bridge_proto_batch(
                    loaded.model,
                    batch_x_dev,
                    y_mean_km=y_mean,
                    y_std_km=y_std,
                    target_km=batch_y_dev,
                    query_segment_idx=test_segs[offset : offset + bs],
                    query_window_center_s=test_times[offset : offset + bs],
                    support_ids=aligned.support_ids,
                    support_segment_idx=aligned.support_segment_idx,
                    support_window_center_s=aligned.support_window_center_s,
                    return_factor_tensors=True,
                )
                arrays, w_chunk, p_diff, f_dict = batch_out  # type: ignore[misc]
                for fkey in factor_chunks:
                    factor_chunks[fkey].append(f_dict[fkey])
            else:
                arrays, w_chunk, p_diff = decompose_bridge_proto_batch(
                    loaded.model,
                    batch_x_dev,
                    y_mean_km=y_mean,
                    y_std_km=y_std,
                    target_km=batch_y_dev,
                    query_segment_idx=test_segs[offset : offset + bs],
                    query_window_center_s=test_times[offset : offset + bs],
                    support_ids=aligned.support_ids,
                    support_segment_idx=aligned.support_segment_idx,
                    support_window_center_s=aligned.support_window_center_s,
                )
            max_parity_diff = max(max_parity_diff, p_diff)
            per_batch.append(arrays)
            if return_weights:
                weight_chunks.append(w_chunk)
            offset += bs

        merged: dict[str, np.ndarray] = {
            key: np.concatenate([chunk[key] for chunk in per_batch], axis=0)
            for key in per_batch[0]
        }
        n_test = int(merged["target_km"].shape[0])
        range_bins = np.asarray([_assign_range_bin(float(v)) for v in merged["target_km"]], dtype=object)
        range_zones = np.asarray([_assign_range_zone(float(v)) for v in merged["target_km"]], dtype=object)
        range_tertiles = np.asarray(_assign_range_tertiles(merged["target_km"]), dtype=object)
        seg_quartiles = np.asarray(_assign_segment_quartiles(n_test), dtype=object)
        conf_regimes = _build_confidence_regimes(merged)

        rows: list[dict[str, Any]] = []
        for idx in range(n_test):
            row: dict[str, Any] = {
                "sample_idx": idx,
                "source_segment_idx": int(test_segs[idx]),
                "window_center_s": float(test_times[idx]),
                "range_bin": str(range_bins[idx]),
                "range_zone": str(range_zones[idx]),
                "range_tertile": str(range_tertiles[idx]),
                "segment_quartile": str(seg_quartiles[idx]),
            }
            for key, arr in merged.items():
                val = arr[idx]
                row[key] = int(val) if np.issubdtype(arr.dtype, np.integer) else float(val)
            rows.append(row)

        all_mask = np.ones(n_test, dtype=bool)
        overall_summary = _summarize_metric_arrays(merged, all_mask)
        by_range_bin = {
            b_label: _summarize_metric_arrays(merged, range_bins == b_label)
            for b_label in sorted(set(range_bins.tolist()))
        }
        by_range_zone = {
            z_label: _summarize_metric_arrays(merged, range_zones == z_label)
            for z_label in RANGE_ZONES
            if bool(np.any(range_zones == z_label))
        }
        by_range_tertile = {
            t_label: _summarize_metric_arrays(merged, range_tertiles == t_label)
            for t_label in RANGE_TERTILES
            if bool(np.any(range_tertiles == t_label))
        }
        by_segment_quartile = {
            s_label: _summarize_metric_arrays(merged, seg_quartiles == s_label)
            for s_label in sorted(set(seg_quartiles.tolist()))
        }
        by_confidence_regime = {
            c_label: _summarize_metric_arrays(merged, conf_regimes == c_label)
            for c_label in sorted(set(conf_regimes.tolist()))
        }

        summary = {
            "checkpoint_path": str(loaded.checkpoint_path),
            "method": loaded.method,
            "model_name": loaded.model_name,
            "variant": loaded.variant,
            "model_config": loaded.checkpoint["model_config"],
            "seed": int(loaded.checkpoint.get("seed", -1)),
            "train_subsample_stride": int(loaded.checkpoint.get("train_subsample_stride", 1)),
            "val_split_mode": loaded.checkpoint.get("val_split_mode"),
            "val_gap_s": loaded.checkpoint.get("val_gap_s"),
            "epoch": loaded.checkpoint.get("epoch"),
            "train_h5_paths": [str(p) for p in aligned.train_paths],
            "test_h5_paths": [str(p) for p in aligned.test_paths],
            "n_test_samples": n_test,
            "n_overlapping_source_segments": int(np.sum(merged["min_support_segment_dist"] == 0)),
            "min_train_test_segment_dist": int(np.min(merged["min_support_segment_dist"])),
            "min_train_test_time_dist_s": float(np.min(merged["min_support_time_dist_s"])),
            "parity_max_abs_diff": float(max_parity_diff),
            "buffers": loaded.buffers,
            "overall": overall_summary,
            "by_range_bin": by_range_bin,
            "by_range_zone": by_range_zone,
            "by_range_tertile": by_range_tertile,
            "by_segment_quartile": by_segment_quartile,
            "by_confidence_regime": by_confidence_regime,
        }

        result: dict[str, Any] = {
            "summary": summary,
            "rows": rows,
        }
        if return_weights:
            weights_full = np.concatenate(weight_chunks, axis=0).astype(np.float32)
            payload: dict[str, Any] = {
                "weights": weights_full,
                "support_ids": aligned.support_ids.astype(np.int64),
                "support_range_km": aligned.support_y_km.astype(np.float32),
                "support_segment_idx": aligned.support_segment_idx.astype(np.int64),
                "support_window_center_s": aligned.support_window_center_s.astype(np.float64),
                "query_sample_idx": np.arange(n_test, dtype=np.int64),
                "query_target_km": merged["target_km"].astype(np.float32),
                "query_pred_km": merged["pred_km"].astype(np.float32),
                "query_segment_idx": test_segs.astype(np.int64),
                "query_window_center_s": test_times.astype(np.float64),
                "query_e_q": merged["e_q"].astype(np.float32),
                "query_gamma_rad": merged["gamma_rad"].astype(np.float32),
            }
            if aligned.support_radial_e is not None:
                payload["support_radial_e"] = aligned.support_radial_e.astype(np.float32)
            result["weights_payload"] = payload
        if return_factor_logits:
            sel_indices = (
                validated_query_indices
                if validated_query_indices is not None
                else _select_representative_query_indices(merged["target_km"])
            )
            sel_idx_arr = np.asarray(sel_indices, dtype=np.int64)
            dir_sel = np.concatenate(factor_chunks["dir_logits"], axis=0)[sel_idx_arr].astype(np.float64)
            rad_sel = np.concatenate(factor_chunks["rad_penalty"], axis=0)[sel_idx_arr].astype(np.float64)
            str_sel = np.concatenate(factor_chunks["str_logits_contrib"], axis=0)[sel_idx_arr].astype(np.float64)
            total_sel = np.concatenate(factor_chunks["total_logits"], axis=0)[sel_idx_arr].astype(np.float64)
            weights_sel = np.concatenate(factor_chunks["weights"], axis=0)[sel_idx_arr].astype(np.float64)

            (
                recon_diff_f64,
                recon_diff_f32,
                softmax_diff,
            ) = _verify_factor_logits_consistency(
                dir_sel,
                rad_sel,
                str_sel,
                total_sel,
                weights_sel,
            )

            factor_logits_payload: dict[str, Any] = {
                "query_indices": sel_idx_arr,
                "query_target_km": merged["target_km"][sel_idx_arr].astype(np.float64),
                "query_pred_km": merged["pred_km"][sel_idx_arr].astype(np.float64),
                "query_abs_err_km": merged["abs_err_km"][sel_idx_arr].astype(np.float64),
                "query_y_nw_km": merged["y_nw_km"][sel_idx_arr].astype(np.float64),
                "query_y_proto_km": merged["y_proto_km"][sel_idx_arr].astype(np.float64),
                "query_y_ld_km": merged["y_ld_km"][sel_idx_arr].astype(np.float64),
                "query_w_ld": merged["w_ld"][sel_idx_arr].astype(np.float64),
                "query_psi": merged["psi"][sel_idx_arr].astype(np.float64),
                "query_gamma_rad": merged["gamma_rad"][sel_idx_arr].astype(np.float64),
                "query_segment_idx": test_segs[sel_idx_arr].astype(np.int64),
                "query_window_center_s": test_times[sel_idx_arr].astype(np.float64),
                "support_ids": aligned.support_ids.astype(np.int64),
                "support_range_km": aligned.support_y_km.astype(np.float64),
                "support_segment_idx": aligned.support_segment_idx.astype(np.int64),
                "support_window_center_s": aligned.support_window_center_s.astype(np.float64),
                "dir_logits": dir_sel,
                "rad_penalty": rad_sel,
                "str_logits_contrib": str_sel,
                "total_logits": total_sel,
                "weights": weights_sel,
                "use_radial_clean": np.bool_(bool(loaded.model.use_radial_clean)),
                "use_striation_product": np.bool_(bool(loaded.model.use_striation_product)),
                "factor_reconstruction_max_abs_diff": np.float64(recon_diff_f64),
                "softmax_weights_max_abs_diff": np.float64(softmax_diff),
                "parity_max_abs_diff": np.float64(max_parity_diff),
            }
            factor_logits_summary: dict[str, Any] = {
                "checkpoint_path": str(loaded.checkpoint_path),
                "method": loaded.method,
                "model_name": loaded.model_name,
                "variant": loaded.variant,
                "seed": int(loaded.checkpoint.get("seed", -1)),
                "train_subsample_stride": int(loaded.checkpoint.get("train_subsample_stride", 1)),
                "n_test_samples": n_test,
                "n_support": int(aligned.support_ids.shape[0]),
                "n_selected_queries": int(len(sel_indices)),
                "query_selection_mode": (
                    "explicit" if factor_query_indices is not None else "auto_quantiles"
                ),
                "use_radial_clean": bool(loaded.model.use_radial_clean),
                "use_striation_product": bool(loaded.model.use_striation_product),
                "query_indices": [int(i) for i in sel_indices],
                "selected_queries": [
                    {
                        "query_idx": int(i),
                        "target_km": float(merged["target_km"][i]),
                        "pred_km": float(merged["pred_km"][i]),
                        "abs_err_km": float(merged["abs_err_km"][i]),
                        "range_zone": str(range_zones[i]),
                        "source_segment_idx": int(test_segs[i]),
                        "window_center_s": float(test_times[i]),
                        "y_nw_km": float(merged["y_nw_km"][i]),
                        "y_proto_km": float(merged["y_proto_km"][i]),
                        "y_ld_km": float(merged["y_ld_km"][i]),
                        "w_ld": float(merged["w_ld"][i]),
                        "psi": float(merged["psi"][i]),
                        "gamma_rad": float(merged["gamma_rad"][i]),
                    }
                    for i in sel_indices
                ],
                "factor_reconstruction_max_abs_diff": float(recon_diff_f64),
                "factor_reconstruction_f32_max_abs_diff": float(recon_diff_f32),
                "softmax_weights_max_abs_diff": float(softmax_diff),
                "parity_max_abs_diff": float(max_parity_diff),
            }
            result["factor_logits_payload"] = factor_logits_payload
            result["factor_logits_summary"] = factor_logits_summary
        return result
    finally:
        aligned.train_dataset.close()
        aligned.test_dataset.close()


def write_weights_npz(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Manifest loading, slot inference, and Task 8.4 cohort aggregations
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_manifest_entries(
    manifest_paths: Sequence[Path],
    *,
    only_bridge_proto: bool = True,
) -> list[dict[str, Any]]:
    merged_by_key: dict[str, dict[str, Any]] = {}
    ordered_keys: list[str] = []
    for mpath in manifest_paths:
        raw = _read_json(Path(mpath))
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, dict):
            if "slots" in raw and isinstance(raw["slots"], list):
                items = raw["slots"]
            elif "runs" in raw and isinstance(raw["runs"], list):
                items = raw["runs"]
            else:
                raise ValueError(f"Unsupported manifest schema in {mpath}; expected list or dict with 'slots'/'runs'.")
        else:
            raise ValueError(f"Invalid manifest JSON type in {mpath}.")

        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"Manifest entry #{idx} in {mpath} must be a dict.")
            net = item.get("network")
            if only_bridge_proto and net is not None and net != BRIDGE_ARCH:
                continue
            key = str(item.get("run_id") or item.get("checkpoint") or f"{mpath}:{idx}")
            if key not in merged_by_key:
                merged_by_key[key] = dict(item)
                ordered_keys.append(key)
            else:
                existing = merged_by_key[key]
                for k, v in item.items():
                    if k not in existing or existing[k] is None:
                        existing[k] = v
                    elif v is not None and existing[k] != v and k not in {"cohort", "topic"}:
                        raise ValueError(f"Conflicting manifest field {k!r} for key {key}: {existing[k]!r} vs {v!r}")
    return [merged_by_key[k] for k in ordered_keys]


def _rebased_run_subpath(raw_path: Path, run_id: str | None, runs_root: Path | None) -> Path | None:
    if raw_path.is_file():
        return raw_path.resolve()
    if run_id and runs_root is not None:
        parts = raw_path.parts
        if run_id in parts:
            idx = parts.index(run_id)
            candidate = runs_root.joinpath(*parts[idx:])
            if candidate.is_file():
                return candidate.resolve()
    return None


def resolve_manifest_checkpoint(
    entry: dict[str, Any],
    *,
    runs_root: Path | None = None,
    output_data_root: Path | None = None,
    checkpoint_kind: str = "best",
) -> Path:
    explicit = entry.get("checkpoint") or entry.get("checkpoint_path")
    run_id = entry.get("run_id")
    if explicit:
        rebased = _rebased_run_subpath(Path(str(explicit)), run_id, runs_root)
        if rebased is not None:
            return rebased
        if Path(str(explicit)).is_file():
            return Path(str(explicit)).resolve()
        raise FileNotFoundError(f"Explicit checkpoint in manifest not found: {explicit}")

    if not run_id:
        raise ValueError(f"Manifest entry lacks both 'checkpoint' and 'run_id': {entry}")

    method = entry.get("method")
    # Check reports/metrics.json under runs_root or output_data_root.
    metrics_candidates: list[Path] = []
    if runs_root is not None:
        metrics_candidates.append(runs_root / run_id / "reports" / "metrics.json")
    if output_data_root is not None:
        metrics_candidates.append(output_data_root / run_id / "reports" / "metrics.json")

    for mfile in metrics_candidates:
        if not mfile.is_file():
            continue
        mdata = _read_json(mfile)
        for row in mdata.get("metrics", []):
            model_str = str(row.get("model", ""))
            if model_str not in BRIDGE_MODEL_NAMES:
                continue
            if method and row.get("method") != method:
                continue
            ckpt_str = row.get("checkpoint")
            if not ckpt_str:
                continue
            ckpt_path = _rebased_run_subpath(Path(ckpt_str), run_id, runs_root)
            if ckpt_path is None:
                continue
            if checkpoint_kind == "best":
                return ckpt_path
            # Resolve matching _last checkpoint from train_outputs.
            train_dir = ckpt_path.parent
            summary_matches = sorted(train_dir.glob("*_summary*.json"))
            for spath in summary_matches:
                sdata = _read_json(spath)
                last_str = sdata.get("last_checkpoint_path")
                if last_str:
                    last_path = _rebased_run_subpath(Path(last_str), run_id, runs_root)
                    if last_path is not None:
                        return last_path

    # Direct scan under runs_root/<run_id>/project/outputs/networks_results/
    if runs_root is not None:
        methods_to_try = [method] if method in METHODS else list(METHODS)
        for m in methods_to_try:
            model_name = resolve_selection(m, BRIDGE_ARCH)["model"]
            train_dir = runs_root / run_id / "project" / "outputs" / "networks_results" / m / model_name / "train_outputs"
            if not train_dir.is_dir():
                continue
            pattern = f"*_{checkpoint_kind}*.pt"
            matches = sorted(p for p in train_dir.glob(pattern) if p.is_file())
            if matches:
                return matches[-1].resolve()
            # Try unsuffixed base with latest_time_suffixed_path
            for spath in sorted(train_dir.glob("*_summary*.json")):
                sdata = _read_json(spath)
                target_key = "best_checkpoint_path" if checkpoint_kind == "best" else "last_checkpoint_path"
                if sdata.get(target_key):
                    cand = _rebased_run_subpath(Path(sdata[target_key]), run_id, runs_root)
                    if cand is not None:
                        return cand

    raise FileNotFoundError(
        f"Unable to locate {checkpoint_kind} checkpoint for run_id={run_id!r} "
        f"(runs_root={runs_root}, output_data_root={output_data_root})."
    )


def _infer_run_metadata(
    entry: dict[str, Any],
    diag_summary: dict[str, Any],
    *,
    runs_root: Path | None = None,
    output_data_root: Path | None = None,
) -> dict[str, Any]:
    method = diag_summary["method"]
    model_cfg = diag_summary["model_config"]
    freq_bins = int(model_cfg["input_freq_bins"])
    variant = diag_summary["variant"]
    run_id = entry.get("run_id")

    # Inspect generation_config.json / request.json if present for authoritative batch_size, direction, window.
    req_batch_size = entry.get("batch_size")
    gen_direction = entry.get("direction")
    gen_window = entry.get("window")
    gen_bandwidth = entry.get("bandwidth")
    quadrant = entry.get("quadrant")

    if quadrant in TOPIC06_QUADRANT_CELLS:
        qb, qw, qd, qm = TOPIC06_QUADRANT_CELLS[quadrant]
        gen_bandwidth = gen_bandwidth or qb
        gen_window = gen_window or qw
        gen_direction = gen_direction or qd
        if entry.get("method") and entry["method"] != qm:
            raise ValueError(f"Manifest quadrant {quadrant} disagrees with method {entry['method']}")

    meta_roots: list[Path] = []
    if run_id:
        if runs_root is not None:
            meta_roots.append(runs_root / run_id)
        if output_data_root is not None:
            meta_roots.append(output_data_root / run_id)
    for rdir in meta_roots:
        req_path = rdir / "request.json"
        if req_batch_size is None and req_path.is_file():
            req_data = _read_json(req_path)
            req_batch_size = req_data.get("config", {}).get("training", {}).get("batch_size")
        gen_path = rdir / "generation_config.json"
        if gen_path.is_file():
            gdata = _read_json(gen_path)
            ds_cfg = gdata.get("dataset", {})
            gen_direction = gen_direction or ds_cfg.get("train_side")
            if gen_window is None:
                dur = float(ds_cfg.get("segment_duration_s", 1.0))
                ns = int(gdata.get("scm", {}).get("num_snapshots_per_segment", 1))
                if math.isclose(dur, 9.0) or ns == 17:
                    gen_window = "s9"
                elif math.isclose(dur, 1.0) and ns == 1:
                    gen_window = "s1"

    dataset_hint = " ".join(diag_summary["train_h5_paths"] + [str(entry.get("dataset_name", ""))])
    if gen_bandwidth is None:
        gen_bandwidth = "f22" if freq_bins == 22 else ("f64" if freq_bins == 64 else f"f{freq_bins}")
    if gen_direction is None:
        if "train_before" in dataset_hint or "_before_" in dataset_hint:
            gen_direction = "before"
        elif "train_after" in dataset_hint or "_after_" in dataset_hint:
            gen_direction = "after"
        else:
            gen_direction = "unknown"
    if gen_window is None:
        val_gap = diag_summary.get("val_gap_s")
        if "_ns17_" in dataset_hint or "_seg9s_" in dataset_hint or (val_gap is not None and math.isclose(float(val_gap), 9.0)):
            gen_window = "s9"
        elif "_ns1_" in dataset_hint or "_seg1s_" in dataset_hint or (val_gap is not None and math.isclose(float(val_gap), 1.0)):
            gen_window = "s1"
        else:
            gen_window = "unknown"

    if quadrant is None:
        quadrant = CELL_TO_TOPIC06_QUADRANT.get(
            (str(gen_bandwidth), str(gen_window), str(gen_direction), method),
            f"{gen_bandwidth}_{gen_window}_{gen_direction}_{method}",
        )

    stride = int(diag_summary["train_subsample_stride"])
    if entry.get("stride") is not None and int(entry["stride"]) != stride:
        raise ValueError(f"Manifest stride {entry['stride']} disagrees with checkpoint stride {stride} for {run_id}")
    seed = int(diag_summary["seed"])
    if entry.get("seed") is not None and int(entry["seed"]) != seed:
        raise ValueError(f"Manifest seed {entry['seed']} disagrees with checkpoint seed {seed} for {run_id}")

    stride_pct = {1: "100%", 2: "50%", 4: "25%", 8: "12.5%"}.get(stride, f"s{stride}")
    batch_size_val = int(req_batch_size) if req_batch_size is not None else None
    fallback_id = f"{Path(diag_summary['checkpoint_path']).stem}_{hashlib.sha1(diag_summary['checkpoint_path'].encode('utf-8')).hexdigest()[:8]}"
    return {
        "run_id": run_id or fallback_id,
        "topic": entry.get("topic") or "unknown",
        "part": entry.get("part") or "unknown",
        "group": entry.get("group") or entry.get("cohort") or "unknown",
        "cohort": entry.get("cohort") or entry.get("group") or "unknown",
        "quadrant": quadrant,
        "bandwidth": gen_bandwidth,
        "window": gen_window,
        "direction": gen_direction,
        "method": method,
        "stride": stride,
        "density": stride_pct,
        "batch_size": batch_size_val,
        "seed": seed,
        "variant": variant,
        "manifest_variant": entry.get("variant") or variant,
    }


_VARIANT_ALIASES: dict[str, set[str]] = {
    "Full": {"Full", "complex_BridgeProtoNet", "BProto_Full_bs64", "BProto_Full_bs16"},
    "wo_radial_clean": {"wo_radial_clean", "bproto_wo_radial_clean"},
    "wo_striation_product": {"wo_striation_product", "bproto_wo_striation_product"},
    "wo_hybrid_ld": {"wo_hybrid_ld", "bproto_wo_hybrid_ld"},
    "wo_batch_renorm": {"wo_batch_renorm", "bproto_wo_batch_renorm", "BProto_wo_batch_renorm_bs16"},
}


def _canonical_variant_token(name: str) -> str:
    for canonical, aliases in _VARIANT_ALIASES.items():
        if name in aliases:
            return canonical
    return name


def _pre_enrich_entry(entry: dict[str, Any]) -> dict[str, Any]:
    enriched = dict(entry)
    quad = enriched.get("quadrant")
    if quad in TOPIC06_QUADRANT_CELLS:
        bw, win, direction, method = TOPIC06_QUADRANT_CELLS[quad]
        enriched.setdefault("bandwidth", bw)
        enriched.setdefault("window", win)
        enriched.setdefault("direction", direction)
        enriched.setdefault("method", method)
    elif all(enriched.get(k) for k in ("bandwidth", "window", "direction", "method")):
        cell = (
            str(enriched["bandwidth"]),
            str(enriched["window"]),
            str(enriched["direction"]),
            str(enriched["method"]),
        )
        enriched.setdefault(
            "quadrant",
            CELL_TO_TOPIC06_QUADRANT.get(cell, f"{cell[0]}_{cell[1]}_{cell[2]}_{cell[3]}"),
        )
    return enriched


def _entry_matches_filters(entry: dict[str, Any], filters: dict[str, set[Any]], *, strict: bool = False) -> bool:
    enriched = _pre_enrich_entry(entry)
    for key, allowed in filters.items():
        if not allowed:
            continue
        val = enriched.get(key)
        if val is None:
            if strict:
                return False
            continue
        if key == "variant":
            allowed_canon = {_canonical_variant_token(str(a)) for a in allowed}
            raw_manifest = enriched.get("manifest_variant")
            candidates = {_canonical_variant_token(str(val)), str(val)}
            if raw_manifest is not None:
                candidates.update({_canonical_variant_token(str(raw_manifest)), str(raw_manifest)})
            if not (candidates & (allowed | allowed_canon)):
                return False
        elif val not in allowed:
            return False
    return True


def _mean_std_across_runs(values: Iterable[float]) -> tuple[float, float, int]:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(finite)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n == 1:
        return finite[0], 0.0, 1
    return statistics.mean(finite), statistics.stdev(finite), n


def _aggregate_run_slice_group(
    run_records: Sequence[dict[str, Any]],
    *,
    slice_getter: Any,
    metrics: Sequence[str],
) -> dict[str, Any]:
    slice_dicts = [slice_getter(r) for r in run_records]
    valid_slices = [s for s in slice_dicts if s and int(s.get("n_samples", 0)) > 0]
    n_runs = len(valid_slices)
    if n_runs == 0:
        return {"n_runs": 0, "n_samples_total": 0}
    n_samples_total = sum(int(s["n_samples"]) for s in valid_slices)
    out: dict[str, Any] = {
        "n_runs": n_runs,
        "n_samples_total": n_samples_total,
        "n_samples_mean": n_samples_total / float(n_runs),
    }
    for top_key in ("mae_km", "rmse_km", "bias_km", "debiased_rmse_km", "p95_abs_km"):
        m, sd, _ = _mean_std_across_runs(s[top_key] for s in valid_slices if top_key in s)
        out[f"{top_key}_mean"] = m
        out[f"{top_key}_sd"] = sd
    for key in metrics:
        m, sd, _ = _mean_std_across_runs(
            s.get("metrics", {}).get(key, float("nan")) for s in valid_slices
        )
        out[f"{key}_mean"] = m
        out[f"{key}_sd"] = sd
    return out


def _flatten_group_row(group_meta: dict[str, Any], agg: dict[str, Any]) -> dict[str, Any]:
    return {**group_meta, **agg}


def build_analysis_1_radial_clean(run_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Task 8.4 (i): Q4@12.5% vs Q1@100% (`Full` vs `wo_radial_clean`) across range bins & segments."""
    metrics = (
        "abs_err_km",
        "signed_err_km",
        "e_q",
        "e_ctx",
        "delta_e",
        "abs_delta_e",
        "gamma_rad",
        "rad_penalty_mean",
        "rad_penalty_weighted",
        "rad_penalty_top1",
        "rad_penalty_within_100m_mean",
        "rad_penalty_nearest_true_range",
        "nearest_true_range_e_diff",
        "nearest_true_range_weight",
        "delta_norm_km",
        "abs_delta_norm_km",
        "w_ld",
        "y_nw_km",
        "y_proto_km",
        "y_ld_km",
        "convex_hull_abs_err_km",
    )
    relevant = [
        r for r in run_records if r["meta"]["variant"] in {"Full", "wo_radial_clean"}
    ]
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in relevant:
        m = rec["meta"]
        grouped[(m["quadrant"], m["stride"], m["density"], m["batch_size"], m["variant"])].append(rec)

    slice_rows: list[dict[str, Any]] = []
    for (quadrant, stride, density, bs, variant), recs in sorted(grouped.items(), key=lambda kv: _sort_key_tuple(kv[0])):
        base_meta = {
            "quadrant": quadrant,
            "stride": stride,
            "density": density,
            "batch_size": bs,
            "variant": variant,
        }
        slice_rows.append(
            _flatten_group_row(
                {**base_meta, "slice_type": "overall", "slice_value": "all"},
                _aggregate_run_slice_group(recs, slice_getter=lambda r: r["overall"], metrics=metrics),
            )
        )
        for rb in sorted({b for r in recs for b in r["by_range_bin"]}):
            slice_rows.append(
                _flatten_group_row(
                    {**base_meta, "slice_type": "range_bin", "slice_value": rb},
                    _aggregate_run_slice_group(
                        recs, slice_getter=lambda r, k=rb: r["by_range_bin"].get(k), metrics=metrics
                    ),
                )
            )
        for rz in RANGE_ZONES:
            if any(rz in r["by_range_zone"] for r in recs):
                slice_rows.append(
                    _flatten_group_row(
                        {**base_meta, "slice_type": "range_zone", "slice_value": rz},
                        _aggregate_run_slice_group(
                            recs, slice_getter=lambda r, k=rz: r["by_range_zone"].get(k), metrics=metrics
                        ),
                    )
                )
        for sq in sorted({s for r in recs for s in r["by_segment_quartile"]}):
            slice_rows.append(
                _flatten_group_row(
                    {**base_meta, "slice_type": "segment_quartile", "slice_value": sq},
                    _aggregate_run_slice_group(
                        recs, slice_getter=lambda r, k=sq: r["by_segment_quartile"].get(k), metrics=metrics
                    ),
                )
            )

    # Paired Full vs wo_radial_clean contrasts matched by (quadrant, stride, batch_size, seed).
    by_pair: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in relevant:
        m = rec["meta"]
        by_pair[(m["quadrant"], m["stride"], m["density"], m["batch_size"], m["seed"])][m["variant"]] = rec

    paired_deltas: list[dict[str, Any]] = []
    pair_buckets: dict[tuple[Any, ...], list[dict[str, float]]] = defaultdict(list)
    for (quadrant, stride, density, bs, seed), variants in sorted(by_pair.items(), key=lambda kv: _sort_key_tuple(kv[0])):
        if "Full" not in variants or "wo_radial_clean" not in variants:
            continue
        r_full = variants["Full"]
        r_wo = variants["wo_radial_clean"]
        pair_buckets[(quadrant, stride, density, bs, "overall", "all")].append(
            {
                "delta_mae_km": r_full["overall"]["mae_km"] - r_wo["overall"]["mae_km"],
                "delta_rmse_km": r_full["overall"]["rmse_km"] - r_wo["overall"]["rmse_km"],
                "delta_abs_delta_norm_km": r_full["overall"]["metrics"]["abs_delta_norm_km"] - r_wo["overall"]["metrics"]["abs_delta_norm_km"],
                "delta_w_ld": r_full["overall"]["metrics"]["w_ld"] - r_wo["overall"]["metrics"]["w_ld"],
                "full_rad_penalty_within_100m": r_full["overall"]["metrics"]["rad_penalty_within_100m_mean"],
                "full_rad_penalty_nearest": r_full["overall"]["metrics"]["rad_penalty_nearest_true_range"],
                "full_nearest_e_diff": r_full["overall"]["metrics"]["nearest_true_range_e_diff"],
                "full_gamma_rad": r_full["overall"]["metrics"]["gamma_rad"],
            }
        )
        for rb in sorted(set(r_full["by_range_bin"]) & set(r_wo["by_range_bin"])):
            sf = r_full["by_range_bin"][rb]
            sw = r_wo["by_range_bin"][rb]
            if sf["n_samples"] == 0 or sw["n_samples"] == 0:
                continue
            pair_buckets[(quadrant, stride, density, bs, "range_bin", rb)].append(
                {
                    "delta_mae_km": sf["mae_km"] - sw["mae_km"],
                    "delta_rmse_km": sf["rmse_km"] - sw["rmse_km"],
                    "delta_abs_delta_norm_km": sf["metrics"]["abs_delta_norm_km"] - sw["metrics"]["abs_delta_norm_km"],
                    "delta_w_ld": sf["metrics"]["w_ld"] - sw["metrics"]["w_ld"],
                    "full_rad_penalty_within_100m": sf["metrics"]["rad_penalty_within_100m_mean"],
                    "full_rad_penalty_nearest": sf["metrics"]["rad_penalty_nearest_true_range"],
                    "full_nearest_e_diff": sf["metrics"]["nearest_true_range_e_diff"],
                    "full_gamma_rad": sf["metrics"]["gamma_rad"],
                }
            )

    for (quadrant, stride, density, bs, stype, sval), items in sorted(pair_buckets.items(), key=lambda kv: _sort_key_tuple(kv[0])):
        row: dict[str, Any] = {
            "quadrant": quadrant,
            "stride": stride,
            "density": density,
            "batch_size": bs,
            "slice_type": stype,
            "slice_value": sval,
            "n_paired_seeds": len(items),
        }
        for key in items[0]:
            m_val, sd_val, _ = _mean_std_across_runs(item[key] for item in items)
            row[f"{key}_mean"] = m_val
            row[f"{key}_sd"] = sd_val
        paired_deltas.append(row)

    return {"rows": slice_rows, "paired_contrasts": paired_deltas}


def build_analysis_2_contrast_striation(run_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Task 8.4 (ii): f22/f64 x s1/s9 (`ContrastCal` v_cur/v_run/eta/gain & `StriationProduct` psi/y_str_nw/c_ind)."""
    metrics = (
        "abs_err_km",
        "v_cur",
        "v_run",
        "v_ratio",
        "eta",
        "gain",
        "psi",
        "y_str_nw_km",
        "str_nw_abs_err_km",
        "y_nw_km",
        "convex_hull_abs_err_km",
        "log_energy",
        "spatial_coh",
        "freq_coh",
    )
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    marginal_bw_win: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in run_records:
        m = rec["meta"]
        grouped[(m["bandwidth"], m["window"], m["method"], m["direction"], m["stride"], m["density"], m["batch_size"], m["variant"])].append(rec)
        if m["variant"] == "Full":
            marginal_bw_win[(m["bandwidth"], m["window"], m["method"], m["variant"])].append(rec)
            marginal_bw_win[(m["bandwidth"], m["window"], "ALL_METHODS", m["variant"])].append(rec)

    rows: list[dict[str, Any]] = []
    for (bw, win, method, direction, stride, density, bs, variant), recs in sorted(grouped.items(), key=lambda kv: _sort_key_tuple(kv[0])):
        agg = _aggregate_run_slice_group(recs, slice_getter=lambda r: r["overall"], metrics=metrics)
        rc_vals = [r["buffers"]["running_cv"] for r in recs]
        gs_vals = [r["buffers"]["gamma_str"] for r in recs if r["buffers"]["gamma_str"] is not None]
        rc_m, rc_sd, _ = _mean_std_across_runs(rc_vals)
        gs_m, gs_sd, _ = _mean_std_across_runs(gs_vals)
        rows.append(
            _flatten_group_row(
                {
                    "group_level": "cell",
                    "bandwidth": bw,
                    "window": win,
                    "method": method,
                    "direction": direction,
                    "stride": stride,
                    "density": density,
                    "batch_size": bs,
                    "variant": variant,
                    "buffer_running_cv_mean": rc_m,
                    "buffer_running_cv_sd": rc_sd,
                    "buffer_gamma_str_mean": gs_m,
                    "buffer_gamma_str_sd": gs_sd,
                },
                agg,
            )
        )
    for (bw, win, method, variant), recs in sorted(marginal_bw_win.items(), key=lambda kv: _sort_key_tuple(kv[0])):
        agg = _aggregate_run_slice_group(recs, slice_getter=lambda r: r["overall"], metrics=metrics)
        rc_m, rc_sd, _ = _mean_std_across_runs(r["buffers"]["running_cv"] for r in recs)
        gs_m, gs_sd, _ = _mean_std_across_runs(r["buffers"]["gamma_str"] for r in recs if r["buffers"]["gamma_str"] is not None)
        rows.append(
            _flatten_group_row(
                {
                    "group_level": "bw_x_window",
                    "bandwidth": bw,
                    "window": win,
                    "method": method,
                    "direction": "ALL",
                    "stride": -1,
                    "density": "ALL",
                    "batch_size": -1,
                    "variant": variant,
                    "buffer_running_cv_mean": rc_m,
                    "buffer_running_cv_sd": rc_sd,
                    "buffer_gamma_str_mean": gs_m,
                    "buffer_gamma_str_sd": gs_sd,
                },
                agg,
            )
        )
    return {"rows": rows}


def build_analysis_3_regime_saturation(run_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Task 8.4 (iii): `rho_sup`, `s_max`, `h_norm`, `w_ld` saturation & boundary-regime switching."""
    metrics = (
        "abs_err_km",
        "signed_err_km",
        "rho_sup",
        "w_ld",
        "ld_gate_sigmoid",
        "w_ld_over_upper",
        "s_max",
        "h_norm",
        "one_minus_h_norm",
        "y_proto_km",
        "y_ld_km",
        "proto_abs_err_km",
        "ld_abs_err_km",
        "proto_signed_err_km",
        "ld_signed_err_km",
        "blend_gain_km",
    )
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in run_records:
        m = rec["meta"]
        grouped[(m["quadrant"], m["bandwidth"], m["window"], m["direction"], m["method"], m["stride"], m["density"], m["batch_size"], m["variant"])].append(rec)

    rows: list[dict[str, Any]] = []
    for (quad, bw, win, direction, method, stride, density, bs, variant), recs in sorted(grouped.items(), key=lambda kv: _sort_key_tuple(kv[0])):
        base = {
            "quadrant": quad,
            "bandwidth": bw,
            "window": win,
            "direction": direction,
            "method": method,
            "stride": stride,
            "density": density,
            "batch_size": bs,
            "variant": variant,
        }
        rows.append(
            _flatten_group_row(
                {**base, "regime_type": "overall", "regime_value": "all"},
                _aggregate_run_slice_group(recs, slice_getter=lambda r: r["overall"], metrics=metrics),
            )
        )
        for rz in RANGE_ZONES:
            if any(rz in r["by_range_zone"] for r in recs):
                rows.append(
                    _flatten_group_row(
                        {**base, "regime_type": "range_zone", "regime_value": rz},
                        _aggregate_run_slice_group(
                            recs, slice_getter=lambda r, k=rz: r["by_range_zone"].get(k), metrics=metrics
                        ),
                    )
                )
        for rb in sorted({b for r in recs for b in r["by_range_bin"]}):
            rows.append(
                _flatten_group_row(
                    {**base, "regime_type": "range_bin", "regime_value": rb},
                    _aggregate_run_slice_group(
                        recs, slice_getter=lambda r, k=rb: r["by_range_bin"].get(k), metrics=metrics
                    ),
                )
            )
        for cr in sorted({c for r in recs for c in r["by_confidence_regime"]}):
            rows.append(
                _flatten_group_row(
                    {**base, "regime_type": "confidence_regime", "regime_value": cr},
                    _aggregate_run_slice_group(
                        recs, slice_getter=lambda r, k=cr: r["by_confidence_regime"].get(k), metrics=metrics
                    ),
                )
            )
    return {"rows": rows}


def build_analysis_4_attention_structure(run_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Task 8.4 (iv): Attention `weights` matrix structure & convex-hull inward pull across densities."""
    metrics = (
        "abs_err_km",
        "eff_support",
        "eff_support_ratio",
        "h_norm",
        "weights_entropy",
        "top1_weight",
        "top5_weight_sum",
        "same_segment_weight",
        "within_100m_weight",
        "expected_support_range_abs_diff_km",
        "weighted_support_range_std_km",
        "convex_hull_abs_err_km",
        "y_nw_signed_err_km",
        "support_hull_outside_dist_km",
        "inward_pull_km",
    )
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in run_records:
        m = rec["meta"]
        grouped[(m["quadrant"], m["stride"], m["density"], m["batch_size"], m["variant"])].append(rec)

    rows: list[dict[str, Any]] = []
    for (quad, stride, density, bs, variant), recs in sorted(grouped.items(), key=lambda kv: _sort_key_tuple(kv[0])):
        m_valid_m, m_valid_sd, _ = _mean_std_across_runs(
            r["buffers"]["support_valid_count"] for r in recs
        )
        base = {
            "quadrant": quad,
            "stride": stride,
            "density": density,
            "batch_size": bs,
            "variant": variant,
            "support_valid_count_mean": m_valid_m,
            "support_valid_count_sd": m_valid_sd,
        }
        rows.append(
            _flatten_group_row(
                {**base, "zone_type": "overall", "zone_value": "all"},
                _aggregate_run_slice_group(recs, slice_getter=lambda r: r["overall"], metrics=metrics),
            )
        )
        for rz in RANGE_ZONES:
            if any(rz in r["by_range_zone"] for r in recs):
                rows.append(
                    _flatten_group_row(
                        {**base, "zone_type": "range_zone", "zone_value": rz},
                        _aggregate_run_slice_group(
                            recs, slice_getter=lambda r, k=rz: r["by_range_zone"].get(k), metrics=metrics
                        ),
                    )
                )
        for rt in RANGE_TERTILES:
            if any(rt in r["by_range_tertile"] for r in recs):
                rows.append(
                    _flatten_group_row(
                        {**base, "zone_type": "range_tertile", "zone_value": rt},
                        _aggregate_run_slice_group(
                            recs, slice_getter=lambda r, k=rt: r["by_range_tertile"].get(k), metrics=metrics
                        ),
                    )
                )
    return {"rows": rows}


def _rho_sup_bin_label(rho_sup: float) -> str:
    if rho_sup <= 1.0e-9:
        return "exact_0.0"
    if rho_sup >= 1.0 - 1.0e-9:
        return "exact_1.0"
    if rho_sup <= 0.45:
        return "low_(0,0.45]"
    return "mid_(0.45,1.0)"


def build_analysis_5_s1_vs_s9_matched_rho_sup(
    run_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Task 8.4 (v): Compare Topic 07 `s1` vs `s9` matched at identical `rho_sup` bins & exact `rho_sup`."""
    compare_keys = (
        "abs_err_km",
        "w_ld",
        "ld_gate_sigmoid",
        "psi",
        "gamma_rad",
        "log_energy",
        "spatial_coh",
        "freq_coh",
        "rho_sup",
    )

    full_recs = [
        r for r in run_records if r["meta"]["variant"] == "Full" and r["meta"]["window"] in {"s1", "s9"}
    ]

    def _pair_records(
        mode_name: str,
        key_fn: Any,
    ) -> list[dict[str, Any]]:
        buckets: dict[tuple[Any, ...], dict[str, list[dict[str, Any]]]] = defaultdict(
            lambda: {"s1": [], "s9": []}
        )
        for rec in full_recs:
            k = key_fn(rec)
            buckets[k][rec["meta"]["window"]].append(rec)
        grouped_deltas: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for k, pair in sorted(buckets.items(), key=lambda kv: _sort_key_tuple(kv[0])):
            if not pair["s1"] or not pair["s9"]:
                continue
            s1_recs = pair["s1"]
            s9_recs = pair["s9"]
            group_key = k[:-1]  # strip seed
            s1_rho, _, _ = _mean_std_across_runs(float(r["buffers"]["rho_sup"]) for r in s1_recs)
            s9_rho, _, _ = _mean_std_across_runs(float(r["buffers"]["rho_sup"]) for r in s9_recs)
            entry: dict[str, Any] = {
                "s1_rho_sup": s1_rho,
                "s9_rho_sup": s9_rho,
                "delta_rho_sup_s9_minus_s1": s9_rho - s1_rho,
            }
            for metric_key in compare_keys:
                v1, _, _ = _mean_std_across_runs(float(r["overall"]["metrics"][metric_key]) for r in s1_recs)
                v9, _, _ = _mean_std_across_runs(float(r["overall"]["metrics"][metric_key]) for r in s9_recs)
                entry[f"s1_{metric_key}"] = v1
                entry[f"s9_{metric_key}"] = v9
                entry[f"delta_{metric_key}_s9_minus_s1"] = v9 - v1
            grouped_deltas[group_key].append(entry)

        out_rows: list[dict[str, Any]] = []
        for group_key, items in sorted(grouped_deltas.items(), key=lambda kv: _sort_key_tuple(kv[0])):
            row: dict[str, Any] = {
                "match_mode": mode_name,
                "bandwidth": group_key[0],
                "direction": group_key[1],
                "method": group_key[2],
                "rho_bin": group_key[3],
                "batch_size": group_key[4],
                "n_paired_seeds": len(items),
            }
            for field in items[0]:
                m_val, sd_val, _ = _mean_std_across_runs(item[field] for item in items)
                row[f"{field}_mean"] = m_val
                row[f"{field}_sd"] = sd_val
            out_rows.append(row)
        return out_rows

    # Mode 1: same (bandwidth, direction, method, rho_bin, batch_size, seed) — exact at rho=0.0 & 1.0, binned at mid/low.
    rows_same_cell = _pair_records(
        "same_cell_rho_bin",
        lambda r: (
            r["meta"]["bandwidth"],
            r["meta"]["direction"],
            r["meta"]["method"],
            _rho_sup_bin_label(float(r["buffers"]["rho_sup"])),
            r["meta"]["batch_size"],
            r["meta"]["seed"],
        ),
    )
    # Mode 2: exact rounded rho_sup matching within same direction.
    rows_same_dir_exact = _pair_records(
        "same_cell_exact_rho",
        lambda r: (
            r["meta"]["bandwidth"],
            r["meta"]["direction"],
            r["meta"]["method"],
            f"exact_{float(r['buffers']['rho_sup']):.4f}",
            r["meta"]["batch_size"],
            r["meta"]["seed"],
        ),
    )
    # Mode 3: exact rounded rho_sup matching pooled across directions (captures exact 0.6907 & 0.2924 matches too).
    rows_pooled_exact = _pair_records(
        "pooled_exact_rho",
        lambda r: (
            r["meta"]["bandwidth"],
            "POOLED_DIRECTIONS",
            r["meta"]["method"],
            f"exact_{float(r['buffers']['rho_sup']):.4f}",
            r["meta"]["batch_size"],
            r["meta"]["seed"],
        ),
    )
    return {"rows": [*rows_same_cell, *rows_same_dir_exact, *rows_pooled_exact]}


def _matches_weight_filter(meta: dict[str, Any], patterns: Sequence[str] | None) -> bool:
    if not patterns:
        return True
    haystack = " ".join(
        [
            str(meta.get("run_id", "")),
            str(meta.get("quadrant", "")),
            str(meta.get("density", "")),
            f"{meta.get('quadrant')}@{meta.get('density')}",
            str(meta.get("variant", "")),
            str(meta.get("bandwidth", "")),
            str(meta.get("window", "")),
            str(meta.get("direction", "")),
            str(meta.get("method", "")),
            f"bs{meta.get('batch_size')}",
        ]
    )
    return any(pat in haystack for pat in patterns)


def diagnose_manifest(
    manifest_paths: Sequence[Path],
    *,
    output_dir: Path,
    runs_root: Path | None = None,
    output_data_root: Path | None = None,
    h5_roots: Sequence[Path] | None = None,
    checkpoint_kind: str = "best",
    only_bridge_proto: bool = True,
    filters: dict[str, set[Any]] | None = None,
    limit: int | None = None,
    infer_batch_size: int = 64,
    device: str | torch.device = "cpu",
    save_per_sample_dir: Path | None = None,
    save_weights_dir: Path | None = None,
    weights_filter: Sequence[str] | None = None,
    allow_missing_checkpoints: bool = False,
) -> dict[str, Any]:
    entries = load_manifest_entries(manifest_paths, only_bridge_proto=only_bridge_proto)
    if filters:
        entries = [e for e in entries if _entry_matches_filters(e, filters, strict=False)]

    run_records: list[dict[str, Any]] = []
    skipped_missing: list[dict[str, Any]] = []
    want_weights_pass = save_weights_dir is not None

    for entry in entries:
        if limit is not None and limit > 0 and len(run_records) >= limit:
            break
        try:
            ckpt_path = resolve_manifest_checkpoint(
                entry,
                runs_root=runs_root,
                output_data_root=output_data_root,
                checkpoint_kind=checkpoint_kind,
            )
        except FileNotFoundError as exc:
            if allow_missing_checkpoints:
                skipped_missing.append({"entry": entry, "reason": str(exc)})
                continue
            raise

        diag = diagnose_checkpoint(
            ckpt_path,
            h5_roots=h5_roots,
            batch_size=infer_batch_size,
            device=device,
            return_weights=want_weights_pass,
        )
        summary = diag["summary"]
        meta = _infer_run_metadata(
            entry,
            summary,
            runs_root=runs_root,
            output_data_root=output_data_root,
        )
        if filters and not _entry_matches_filters(meta, filters, strict=True):
            continue
        file_stem = safe_name(str(meta["run_id"]))
        if save_weights_dir is not None and _matches_weight_filter(meta, weights_filter):
            npz_path = save_weights_dir / f"{file_stem}_weights.npz"
            write_weights_npz(npz_path, diag["weights_payload"])
        if save_per_sample_dir is not None:
            csv_path = save_per_sample_dir / f"{file_stem}_samples.csv"
            write_dict_csv(csv_path, diag["rows"], PER_SAMPLE_COLUMNS)

        record = {
            "meta": meta,
            "checkpoint_path": summary["checkpoint_path"],
            "n_test_samples": summary["n_test_samples"],
            "parity_max_abs_diff": summary["parity_max_abs_diff"],
            "n_overlapping_source_segments": summary["n_overlapping_source_segments"],
            "min_train_test_segment_dist": summary["min_train_test_segment_dist"],
            "min_train_test_time_dist_s": summary["min_train_test_time_dist_s"],
            "buffers": summary["buffers"],
            "overall": summary["overall"],
            "by_range_bin": summary["by_range_bin"],
            "by_range_zone": summary["by_range_zone"],
            "by_range_tertile": summary["by_range_tertile"],
            "by_segment_quartile": summary["by_segment_quartile"],
            "by_confidence_regime": summary["by_confidence_regime"],
        }
        run_records.append(record)

    run_flat_rows: list[dict[str, Any]] = []
    for rec in run_records:
        flat: dict[str, Any] = {
            **rec["meta"],
            "checkpoint_path": rec["checkpoint_path"],
            "n_test_samples": rec["n_test_samples"],
            "parity_max_abs_diff": rec["parity_max_abs_diff"],
            "n_overlapping_source_segments": rec["n_overlapping_source_segments"],
            "mae_km": rec["overall"]["mae_km"],
            "rmse_km": rec["overall"]["rmse_km"],
            "bias_km": rec["overall"]["bias_km"],
            "debiased_rmse_km": rec["overall"]["debiased_rmse_km"],
            "p95_abs_km": rec["overall"]["p95_abs_km"],
        }
        for bkey in (
            "running_cv",
            "contrast_ready",
            "radial_ready",
            "radial_mean",
            "radial_std",
            "rho_sup",
            "w_ld_upper_bound",
            "gamma_dir",
            "gamma_str",
            "support_total_count",
            "support_valid_count",
            "support_range_min_km",
            "support_range_max_km",
        ):
            flat[f"buf_{bkey}"] = rec["buffers"].get(bkey)
        for mkey, mval in rec["overall"].get("metrics", {}).items():
            if not mkey.endswith("__std") and not mkey.endswith("__median") and not mkey.endswith("__p90"):
                flat[mkey] = mval
        run_flat_rows.append(flat)

    a1 = build_analysis_1_radial_clean(run_records)
    a2 = build_analysis_2_contrast_striation(run_records)
    a3 = build_analysis_3_regime_saturation(run_records)
    a4 = build_analysis_4_attention_structure(run_records)
    a5 = build_analysis_5_s1_vs_s9_matched_rho_sup(run_records)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_dict_csv(out_dir / "run_diagnostics.csv", run_flat_rows)
    write_strict_json(
        out_dir / "run_diagnostics.json",
        {"runs": run_records, "skipped_missing": skipped_missing},
    )
    write_dict_csv(out_dir / "analysis_1_radial_clean_q4_vs_q1.csv", a1["rows"])
    write_dict_csv(out_dir / "analysis_1_radial_clean_paired_contrasts.csv", a1["paired_contrasts"])
    write_strict_json(out_dir / "analysis_1_radial_clean_q4_vs_q1.json", a1)

    write_dict_csv(out_dir / "analysis_2_contrast_striation_scales.csv", a2["rows"])
    write_strict_json(out_dir / "analysis_2_contrast_striation_scales.json", a2)

    write_dict_csv(out_dir / "analysis_3_regime_saturation.csv", a3["rows"])
    write_strict_json(out_dir / "analysis_3_regime_saturation.json", a3)

    write_dict_csv(out_dir / "analysis_4_attention_structure.csv", a4["rows"])
    write_strict_json(out_dir / "analysis_4_attention_structure.json", a4)

    write_dict_csv(out_dir / "analysis_5_s1_vs_s9_matched_rho_sup.csv", a5["rows"])
    write_strict_json(out_dir / "analysis_5_s1_vs_s9_matched_rho_sup.json", a5)

    manifest_summary = {
        "n_diagnosed_runs": len(run_records),
        "n_skipped_missing": len(skipped_missing),
        "max_parity_abs_diff": max((r["parity_max_abs_diff"] for r in run_records), default=0.0),
        "analyses": {
            "analysis_1_rows": len(a1["rows"]),
            "analysis_1_paired_rows": len(a1["paired_contrasts"]),
            "analysis_2_rows": len(a2["rows"]),
            "analysis_3_rows": len(a3["rows"]),
            "analysis_4_rows": len(a4["rows"]),
            "analysis_5_rows": len(a5["rows"]),
        },
    }
    write_strict_json(out_dir / "task84_summary.json", manifest_summary)
    return {
        "summary": manifest_summary,
        "runs": run_records,
        "analysis_1": a1,
        "analysis_2": a2,
        "analysis_3": a3,
        "analysis_4": a4,
        "analysis_5": a5,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only pure-inference diagnostics for ComplexBridgeProtoNet checkpoints.",
        allow_abbrev=False,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_one = sub.add_parser(
        "diagnose-one",
        allow_abbrev=False,
        help="Export per-sample decomposition and summary diagnostics for one checkpoint.",
    )
    p_one.add_argument("--checkpoint", type=Path, required=True)
    p_one.add_argument("--test-h5", type=Path, nargs="+", default=None)
    p_one.add_argument("--train-h5", type=Path, nargs="+", default=None)
    p_one.add_argument("--dataset-dir", type=Path, default=None)
    p_one.add_argument("--h5-root", type=Path, nargs="+", default=None)
    p_one.add_argument("--output-dir", type=Path, default=None)
    p_one.add_argument("--output-csv", type=Path, default=None)
    p_one.add_argument("--output-json", type=Path, default=None)
    p_one.add_argument("--save-weights-npz", type=Path, default=None)
    p_one.add_argument("--save-factor-logits", type=Path, default=None)
    p_one.add_argument("--save-factor-logits-json", type=Path, default=None)
    p_one.add_argument("--query-indices", type=int, nargs="+", default=None)
    p_one.add_argument("--batch-size", type=int, default=64)
    p_one.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p_man = sub.add_parser(
        "diagnose-manifest",
        allow_abbrev=False,
        help="Batch-diagnose checkpoints from ledger/manifest JSON and build Task 8.4 analyses.",
    )
    p_man.add_argument("--manifest", type=Path, nargs="+", required=True)
    p_man.add_argument("--output-dir", type=Path, required=True)
    p_man.add_argument("--runs-root", type=Path, default=None)
    p_man.add_argument("--output-data-root", type=Path, default=ROOT / "output" / "data")
    p_man.add_argument("--h5-root", type=Path, nargs="+", default=None)
    p_man.add_argument("--checkpoint-kind", choices=("best", "last"), default="best")
    p_man.add_argument("--only-bridge-proto", action=argparse.BooleanOptionalAction, default=True)
    p_man.add_argument("--cohort", nargs="+", default=None)
    p_man.add_argument("--variant", nargs="+", default=None)
    p_man.add_argument("--quadrant", nargs="+", default=None)
    p_man.add_argument("--method", nargs="+", choices=METHODS, default=None)
    p_man.add_argument("--stride", type=int, nargs="+", default=None)
    p_man.add_argument("--batch-size-filter", type=int, nargs="+", default=None)
    p_man.add_argument("--bandwidth", nargs="+", default=None)
    p_man.add_argument("--window", nargs="+", default=None)
    p_man.add_argument("--direction", nargs="+", default=None)
    p_man.add_argument("--seed", type=int, nargs="+", default=None)
    p_man.add_argument("--limit", type=int, default=None)
    p_man.add_argument("--infer-batch-size", type=int, default=64)
    p_man.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_man.add_argument("--save-per-sample-dir", type=Path, default=None)
    p_man.add_argument("--save-weights-dir", type=Path, default=None)
    p_man.add_argument("--weights-filter", nargs="+", default=None)
    p_man.add_argument("--allow-missing-checkpoints", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "diagnose-one":
        if args.query_indices is not None and args.save_factor_logits is None:
            raise ValueError("--query-indices requires --save-factor-logits")
        if args.save_factor_logits_json is not None and args.save_factor_logits is None:
            raise ValueError("--save-factor-logits-json requires --save-factor-logits")
        want_weights = args.save_weights_npz is not None
        want_factor_logits = args.save_factor_logits is not None
        res = diagnose_checkpoint(
            args.checkpoint,
            test_h5=args.test_h5,
            train_h5=args.train_h5,
            dataset_dir=args.dataset_dir,
            h5_roots=args.h5_root,
            batch_size=args.batch_size,
            device=args.device,
            return_weights=want_weights,
            return_factor_logits=want_factor_logits,
            factor_query_indices=args.query_indices,
        )
        csv_path = args.output_csv
        json_path = args.output_json
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            if csv_path is None:
                csv_path = args.output_dir / "samples.csv"
            if json_path is None:
                json_path = args.output_dir / "summary.json"
        if csv_path is not None:
            write_dict_csv(csv_path, res["rows"], PER_SAMPLE_COLUMNS)
        if json_path is not None:
            write_strict_json(json_path, res["summary"])
        if args.save_weights_npz is not None:
            write_weights_npz(args.save_weights_npz, res["weights_payload"])
        if args.save_factor_logits is not None:
            write_weights_npz(args.save_factor_logits, res["factor_logits_payload"])
        if args.save_factor_logits_json is not None:
            write_strict_json(args.save_factor_logits_json, res["factor_logits_summary"])
        summary = res["summary"]
        print(
            f"Diagnosed {summary['model_name']} ({summary['variant']}, N={summary['n_test_samples']}) | "
            f"MAE={summary['overall']['mae_km']:.4f} km | parity_max_diff={summary['parity_max_abs_diff']:.2e}"
        )
        return 0

    filters = {
        "cohort": set(args.cohort) if args.cohort else set(),
        "variant": set(args.variant) if args.variant else set(),
        "quadrant": set(args.quadrant) if args.quadrant else set(),
        "method": set(args.method) if args.method else set(),
        "stride": set(args.stride) if args.stride else set(),
        "batch_size": set(args.batch_size_filter) if args.batch_size_filter else set(),
        "bandwidth": set(args.bandwidth) if args.bandwidth else set(),
        "window": set(args.window) if args.window else set(),
        "direction": set(args.direction) if args.direction else set(),
        "seed": set(args.seed) if args.seed else set(),
    }
    out = diagnose_manifest(
        args.manifest,
        output_dir=args.output_dir,
        runs_root=args.runs_root,
        output_data_root=args.output_data_root,
        h5_roots=args.h5_root,
        checkpoint_kind=args.checkpoint_kind,
        only_bridge_proto=args.only_bridge_proto,
        filters=filters,
        limit=args.limit,
        infer_batch_size=args.infer_batch_size,
        device=args.device,
        save_per_sample_dir=args.save_per_sample_dir,
        save_weights_dir=args.save_weights_dir,
        weights_filter=args.weights_filter,
        allow_missing_checkpoints=args.allow_missing_checkpoints,
    )
    ms = out["summary"]
    print(
        f"Diagnosed {ms['n_diagnosed_runs']} runs (skipped={ms['n_skipped_missing']}) | "
        f"max_parity_diff={ms['max_parity_abs_diff']:.2e} -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
