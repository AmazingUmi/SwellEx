"""Read-only model loaders, static inference wrappers, resource profiler, and TRT builder.

Supports all 30 frozen Topic 11 assets across:
  - Regular neural checkpoints (CPK-Net, CPK-Base, Freq. Conformer LD,
    MTCL 1-dom, Niu-FNN)
  - Native-Q target checkpoints (ACA-Author, LD-Paper, MTCL-Paper FT)
  - Reference libraries (GRNN blocked, Bartlett MFP)

Compatible with both haiqin (Python 3.14 / PyTorch 2.11) and Jetson Orin NX
(Python 3.10 / PyTorch 2.5 / TensorRT 10.3 / ONNX 1.18). Optional ONNX/TensorRT
packages are imported lazily so haiqin unit tests never require TensorRT.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from scripts.data_processing.input_contract import require_matching_input_signature
from scripts.network_training.grnn.model import GrnnRegressor
from scripts.network_training.neural.checkpoints import validate_checkpoint
from scripts.network_training.neural.model import build_model, model_config_from_checkpoint
from scripts.network_training.neural.models.heads import build_pair_map
from scripts.network_training.neural.paper_models.aca_author import AcaAuthorNet, _cross_stitch
from scripts.network_training.neural.paper_models.author_configs import AcaAuthorConfig
from scripts.network_training.neural.paper_models.configs import (
    LabelDistributionConfig,
    MtclPaperConfig,
)
from scripts.network_training.neural.paper_models.ld import LabelDistributionCNN
from scripts.network_training.neural.paper_models.mtcl import MtclPaperNet
from scripts.remote_workflow.edge_benchmark import atomic_write_json, sha256_file
from scripts.remote_workflow.edge_benchmark import precision_audit as _pa


def disable_tf32_ieee(
    *,
    torch_mod: Any = None,
    process_role: str = "disable_tf32_ieee",
    kind: str | None = None,
) -> dict[str, Any]:
    """Disable TF32 via ``precision_audit.apply_tf32_setting(..., enabled=False)``.

    Never mixes the legacy ``allow_tf32`` attribute with the newer ``fp32_precision``
    API inside the same process, and captures effective TF32 flags, AMP state, and all
    TF32 environment overrides in one ``PrecisionRecord``.
    """
    tmod = torch if torch_mod is None else torch_mod
    chosen_api = _pa.apply_tf32_setting(tmod, enabled=False)
    env = {k: os.environ.get(k) for k in _pa.ENV_OVERRIDE_KEYS}
    rec = _pa.read_effective_precision(
        tmod,
        chosen_api,
        process_role=process_role,
        pid=os.getpid(),
        interfaces_used=(chosen_api,),
        env=env,
        kind=kind,
    )
    info: dict[str, Any] = {
        "torch_version": rec.torch_version,
        "cuda_available": rec.cuda_used,
        "amp_enabled": rec.amp_enabled,
        "env": dict(env),
        "env_NVIDIA_TF32_OVERRIDE": env["NVIDIA_TF32_OVERRIDE"],
        "env_TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"],
        "env_TORCH_ALLOW_TF32_CUDNN_OVERRIDE": env["TORCH_ALLOW_TF32_CUDNN_OVERRIDE"],
        "precision_api": chosen_api,
        "tf32_evidence_status": _pa.tf32_evidence_status(rec).value,
        "precision_record": rec.to_dict(),
    }
    if chosen_api == _pa.API_NEW:
        info["api"] = "fp32_precision_ieee"
        info["matmul_fp32_precision"] = str(tmod.backends.cuda.matmul.fp32_precision)
        info["cudnn_fp32_precision"] = str(tmod.backends.cudnn.fp32_precision)
        conv = getattr(tmod.backends.cudnn, "conv", None)
        if conv is not None and hasattr(conv, "fp32_precision"):
            info["cudnn_conv_fp32_precision"] = str(conv.fp32_precision)
        rnn = getattr(tmod.backends.cudnn, "rnn", None)
        if rnn is not None and hasattr(rnn, "fp32_precision"):
            info["cudnn_rnn_fp32_precision"] = str(rnn.fp32_precision)
    else:
        info["api"] = "allow_tf32_false"
        info["matmul_allow_tf32"] = rec.matmul_tf32
        info["cudnn_allow_tf32"] = rec.cudnn_tf32
    return info


@dataclass
class LoadedAsset:
    config_id: str
    kind: str  # "neural" | "nativeq-target" | "reference"
    model_key: str
    artifact_path: Path
    artifact_sha256: str
    raw_checkpoint: dict[str, Any]
    model: Any  # nn.Module | GrnnRegressor | dict (Bartlett)
    input_signature: dict[str, Any]
    native_input_signature: dict[str, Any] | None
    target_mean_km: float | None
    target_std_km: float | None
    discrete: bool
    range_grid_km: np.ndarray | None = None
    depth_grid_m: np.ndarray | None = None


def load_frozen_asset(
    config_row: dict[str, Any],
    artifact_path: Path | str,
    *,
    expected_sha256: str | None = None,
    expected_input_signature: dict[str, Any] | None = None,
    device: str | torch.device = "cpu",
) -> LoadedAsset:
    """Strictly verify and load any of the 30 frozen Topic 11 assets."""
    path = Path(artifact_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen artifact: {path}")
    actual_sha = sha256_file(path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"{config_row['config_id']}: artifact SHA256 mismatch "
            f"(expected {expected_sha256}, got {actual_sha})"
        )

    raw = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: checkpoint payload must be a dict")

    cid = str(config_row["config_id"])
    kind = str(config_row["kind"])
    model_key = str(config_row["model"])
    discrete = bool(config_row["discrete"])

    if kind == "neural":
        validate_checkpoint(
            raw,
            method="SCM",
            model_name=model_key,
            dataset_name=str(raw["dataset_name"]),
        )
        if bool(raw["input_normalized_per_sample"]):
            raise ValueError(f"{cid}: expected input_normalized_per_sample=False")
        m_name, cfg = model_config_from_checkpoint(raw)
        if m_name != model_key:
            raise ValueError(f"{cid}: checkpoint model_name {m_name!r} != {model_key!r}")
        model = build_model(m_name, cfg)
        model.load_state_dict(raw["model_state"], strict=True)
        model.to(device).eval()
        input_sig = raw["input_signature"]
        native_sig = raw.get("native_input_signature")
        y_mean = float(raw["target_mean_km"])
        y_std = float(raw["target_std_km"])
        range_grid = None
        if model_key == "scm_niu_fnn_range":
            if not bool(model.grid_initialized):
                raise ValueError(f"{cid}: NiuFNN grid_initialized is False")
            range_grid = model.range_centers_km.detach().cpu().numpy().astype(np.float32)

    elif kind == "nativeq-target":
        meta = raw.get("metadata")
        if not isinstance(meta, dict) or "model_state" not in raw:
            raise ValueError(f"{cid}: nativeq-target checkpoint missing metadata/model_state")
        input_sig = meta["input_signature"]
        native_sig = meta.get("native_input_signature")
        range_grid = None
        if model_key == "ACA_Author":
            if meta.get("stage") != "ACA-Q-scratch":
                raise ValueError(f"{cid}: unexpected ACA stage {meta.get('stage')!r}")
            cfg = AcaAuthorConfig(**meta["model_config"])
            model = AcaAuthorNet(cfg)
            model.load_state_dict(raw["model_state"], strict=True)
            model.to(device).eval()
            y_mean = float(model.target_mean_km.item())
            y_std = float(model.target_std_km.item())
        elif model_key == "LD_Paper":
            if meta.get("family") != "LD" or meta.get("stage") != "finetune":
                raise ValueError(f"{cid}: unexpected LD metadata {meta.get('family')}/{meta.get('stage')}")
            cfg = LabelDistributionConfig(**meta["model_config"])
            model = LabelDistributionCNN(cfg)
            model.load_state_dict(raw["model_state"], strict=True)
            if model.stage != "finetune" or not bool(model.target_configured):
                raise ValueError(f"{cid}: LD restored state invalid")
            expected_grid = torch.tensor(meta["physical_class_grid_km"], dtype=torch.float32)
            if not torch.equal(model.range_grid_km.cpu(), expected_grid):
                raise ValueError(f"{cid}: LD range_grid_km disagrees with metadata")
            model.to(device).eval()
            y_mean = float(model.target_mean_km.item())
            y_std = float(model.target_std_km.item())
            range_grid = model.range_grid_km.detach().cpu().numpy().astype(np.float32)
        elif model_key == "MTCL_Paper":
            if meta.get("family") != "MTCL" or meta.get("stage") != "finetune":
                raise ValueError(f"{cid}: unexpected MTCL metadata {meta.get('family')}/{meta.get('stage')}")
            cfg = MtclPaperConfig(**meta["model_config"])
            model = MtclPaperNet(cfg)
            model.load_state_dict(raw["model_state"], strict=True)
            if model.stage != "finetune":
                raise ValueError(f"{cid}: MTCL restored stage != finetune")
            model.to(device).eval()
            y_mean = float(model.target_mean_km.item())
            y_std = float(model.target_std_km.item())
        else:
            raise ValueError(f"{cid}: unknown nativeq-target model {model_key!r}")

    elif kind == "reference":
        input_sig = raw["input_signature"]
        native_sig = None
        y_mean = None
        y_std = None
        range_grid = None
        depth_grid = None
        if model_key == "scm_grnn_range":
            if raw.get("method") not in ("scm_grnn_range", "SCM") or raw.get("artifact_type") not in ("scm_grnn_reference", "grnn_reference"):
                raise ValueError(
                    f"{cid}: invalid GRNN artifact header (method={raw.get('method')!r}, artifact_type={raw.get('artifact_type')!r})"
                )
            if bool(raw.get("per_sample_channel_norm")):
                raise ValueError(f"{cid}: unexpected per_sample_channel_norm=True")
            model = GrnnRegressor.from_artifact(raw, device=device)
        elif model_key == "scm_bartlett_mfp_range":
            if raw.get("feature_method") != "SCM" or raw.get("processor") != "bartlett":
                raise ValueError(f"{cid}: invalid Bartlett MFP artifact header")
            model = raw
            range_grid = np.asarray(raw["range_grid_km"], dtype=np.float32)
            depth_grid = np.asarray(raw["depth_grid_m"], dtype=np.float32)
        else:
            raise ValueError(f"{cid}: unknown reference model {model_key!r}")
        if expected_input_signature is not None:
            require_matching_input_signature(input_sig, expected_input_signature, cid)
        return LoadedAsset(
            config_id=cid,
            kind=kind,
            model_key=model_key,
            artifact_path=path,
            artifact_sha256=actual_sha,
            raw_checkpoint=raw,
            model=model,
            input_signature=input_sig,
            native_input_signature=native_sig,
            target_mean_km=y_mean,
            target_std_km=y_std,
            discrete=discrete,
            range_grid_km=range_grid,
            depth_grid_m=depth_grid,
        )
    else:
        raise ValueError(f"{cid}: unsupported asset kind {kind!r}")

    if expected_input_signature is not None:
        require_matching_input_signature(input_sig, expected_input_signature, cid)

    return LoadedAsset(
        config_id=cid,
        kind=kind,
        model_key=model_key,
        artifact_path=path,
        artifact_sha256=actual_sha,
        raw_checkpoint=raw,
        model=model,
        input_signature=input_sig,
        native_input_signature=native_sig,
        target_mean_km=y_mean,
        target_std_km=y_std,
        discrete=discrete,
        range_grid_km=range_grid,
        depth_grid_m=None,
    )


_TORCH_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "bool": torch.bool,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
}


def _reconstruct_torch_tensor(value: Any) -> torch.Tensor:
    """Convert a PyTorch tensor, ``BytesTensor``, or serialized slim tensor dict to ``torch.Tensor``."""
    from scripts.remote_workflow.edge_benchmark.deploy_loader import BytesTensor

    if torch.is_tensor(value):
        return value.detach().cpu().contiguous()
    if isinstance(value, Mapping) and (
        "__slim_tensor__" in value
        or ("shape" in value and "dtype" in value and ("data_b64" in value or "raw_bytes" in value))
    ):
        value = BytesTensor.from_dict(value)
    if isinstance(value, BytesTensor):
        tdtype = _TORCH_DTYPE_BY_NAME.get(value.dtype)
        if tdtype is None:
            raise ValueError(f"Unsupported slim tensor dtype: {value.dtype!r}")
        raw_bytes = value.tobytes()
        if len(raw_bytes) == 0:
            return torch.empty(value.shape, dtype=tdtype)
        arr = torch.frombuffer(bytearray(raw_bytes), dtype=tdtype)
        return arr.reshape(value.shape).clone()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(value))
    raise ValueError(f"Cannot reconstruct torch.Tensor from {type(value).__name__}")


def _reconstruct_extra_state(obj: Any) -> Any:
    """Recursively convert any serialized ``BytesTensor`` entries inside ``extra_state``."""
    from scripts.remote_workflow.edge_benchmark.deploy_loader import BytesTensor

    if isinstance(obj, BytesTensor):
        return _reconstruct_torch_tensor(obj)
    if isinstance(obj, Mapping):
        if "__slim_tensor__" in obj or (
            "shape" in obj and "dtype" in obj and ("data_b64" in obj or "raw_bytes" in obj)
        ):
            return _reconstruct_torch_tensor(obj)
        return {k: _reconstruct_extra_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_reconstruct_extra_state(v) for v in obj]
    return obj


def load_slim_asset(
    config_row: Mapping[str, Any],
    slim_payload_path: Path | str,
    device: str | torch.device = "cpu",
    *,
    expected_input_signature: Mapping[str, Any] | None = None,
) -> LoadedAsset:
    """Load an inference asset strictly from a verified slim deployment payload.

    Uses ``deploy_loader.load_slim_payload`` ONLY (never loads a full legacy checkpoint).
    Allows ``strict=False`` missing keys strictly for legally waivable training counters /
    accumulators (e.g. ``num_batches_tracked``, ``pending_*``), rejecting any missing
    active weights, persistent buffers, grids, or prototypes.
    """
    from scripts.remote_workflow.edge_benchmark import deploy_loader as dl

    slim_path = Path(slim_payload_path)
    slim_payload = dl.load_slim_payload(
        slim_path,
        verify_sha256=True,
        expected_input_signature=expected_input_signature,
    )

    cid = str(config_row["config_id"])
    kind = str(config_row["kind"])
    model_key = str(config_row["model"])
    discrete = bool(config_row.get("discrete", False))

    if slim_payload.get("config_id") not in (cid, None):
        raise ValueError(f"{cid}: slim payload belongs to {slim_payload['config_id']!r}")
    scalars = dict(slim_payload.get("scalars") or {})
    model_meta = dict(slim_payload.get("model_meta") or {})
    extra_state_raw = slim_payload.get("extra_state") or {}
    extra_state = _reconstruct_extra_state(extra_state_raw) if isinstance(extra_state_raw, Mapping) else {}

    meta: dict[str, Any] = {}
    if isinstance(extra_state, Mapping) and isinstance(extra_state.get("metadata"), Mapping):
        meta.update(extra_state["metadata"])
    meta.update(scalars)
    meta.update(model_meta)

    model_cfg = meta.get("model_config") or meta.get("config") or config_row.get("model_config")
    if not isinstance(model_cfg, Mapping):
        raise ValueError(f"{cid}: slim payload missing model_config in scalars/model_meta/config_row")

    if kind == "neural":
        m_name_raw = str(meta.get("model_name") or model_key)
        m_name, cfg = model_config_from_checkpoint({"model_name": m_name_raw, "model_config": dict(model_cfg)})
        if m_name != model_key:
            raise ValueError(f"{cid}: slim payload model_name {m_name!r} != {model_key!r}")
        model: nn.Module = build_model(m_name, cfg)
    elif kind == "nativeq-target":
        if model_key == "ACA_Author":
            model = AcaAuthorNet(AcaAuthorConfig(**dict(model_cfg)))
        elif model_key == "LD_Paper":
            model = LabelDistributionCNN(LabelDistributionConfig(**dict(model_cfg)))
        elif model_key == "MTCL_Paper":
            model = MtclPaperNet(MtclPaperConfig(**dict(model_cfg)))
        else:
            raise ValueError(f"{cid}: unknown nativeq-target model {model_key!r} for slim loader")
    else:
        raise ValueError(f"{cid}: unsupported asset kind {kind!r} for load_slim_asset")

    state_dict: dict[str, Any] = {}
    for k, v in (slim_payload.get("tensors") or {}).items():
        state_dict[str(k)] = _reconstruct_torch_tensor(v)
    for k, v in (slim_payload.get("non_persistent") or {}).items():
        if str(k) not in state_dict:
            state_dict[str(k)] = _reconstruct_torch_tensor(v)

    if isinstance(extra_state, Mapping):
        if "_extra_state" in extra_state:
            state_dict["_extra_state"] = extra_state["_extra_state"]
        elif "version" in extra_state and "support_state" in extra_state:
            state_dict["_extra_state"] = dict(extra_state)

    incomp = model.load_state_dict(state_dict, strict=False)
    waived_missing: list[str] = []
    illegal_missing: list[str] = []
    for k in incomp.missing_keys:
        if dl.is_waivable_tensor(k):
            waived_missing.append(k)
        else:
            illegal_missing.append(k)
    if illegal_missing:
        raise ValueError(
            f"{cid}: slim_deploy missing non-waivable weights/buffers/prototypes: {illegal_missing}"
        )
    if incomp.unexpected_keys:
        raise ValueError(f"{cid}: slim_deploy unexpected state_dict keys: {list(incomp.unexpected_keys)}")

    model.to(device).eval()

    input_sig = slim_payload.get("input_signature")
    if expected_input_signature is not None and isinstance(input_sig, Mapping):
        if "frequencies_hz" in expected_input_signature and "frequencies_hz" in input_sig:
            require_matching_input_signature(dict(input_sig), dict(expected_input_signature), cid)

    def _resolve_scalar(name: str) -> float | None:
        for src in (scalars, model_meta, extra_state if isinstance(extra_state, Mapping) else {}):
            val = src.get(name)
            if val is not None and not isinstance(val, bool):
                return float(val)
        attr = getattr(model, name, None)
        if torch.is_tensor(attr) and attr.numel() == 1:
            return float(attr.detach().cpu().item())
        return None

    y_mean = _resolve_scalar("target_mean_km")
    y_std = _resolve_scalar("target_std_km")

    range_grid: np.ndarray | None = None
    raw_grid = slim_payload.get("range_grid_km")
    if raw_grid is not None:
        if torch.is_tensor(raw_grid) or isinstance(raw_grid, dl.BytesTensor) or isinstance(raw_grid, Mapping):
            range_grid = _reconstruct_torch_tensor(raw_grid).detach().cpu().numpy().astype(np.float32)
        else:
            range_grid = np.asarray(raw_grid, dtype=np.float32)
    elif model_key == "scm_niu_fnn_range" and hasattr(model, "range_centers_km"):
        range_grid = model.range_centers_km.detach().cpu().numpy().astype(np.float32)
    elif model_key == "LD_Paper" and hasattr(model, "range_grid_km"):
        range_grid = model.range_grid_km.detach().cpu().numpy().astype(np.float32)

    native_sig = meta.get("native_input_signature")
    return LoadedAsset(
        config_id=cid,
        kind=kind,
        model_key=model_key,
        artifact_path=slim_path,
        artifact_sha256=str(slim_payload["file_sha256"]),
        raw_checkpoint={
            "slim_payload": True,
            "loader_variant": dl.SLIM_LOADER_IDENTITY,
            "loader_version": slim_payload.get("loader_version"),
            "source_checkpoint_sha256": slim_payload.get("source_checkpoint_sha256"),
            "slim_file_bytes": slim_payload.get("file_bytes"),
            "slim_file_sha256": slim_payload.get("file_sha256"),
            "waived_missing_keys": waived_missing,
        },
        model=model,
        input_signature=dict(input_sig) if isinstance(input_sig, Mapping) else {},
        native_input_signature=dict(native_sig) if isinstance(native_sig, Mapping) else None,
        target_mean_km=y_mean,
        target_std_km=y_std,
        discrete=discrete,
        range_grid_km=range_grid,
        depth_grid_m=None,
    )


# ---------------------------------------------------------------------------
# Static, export-safe read-only wrappers
# ---------------------------------------------------------------------------


class _StaticRelativeAttention(nn.Module):
    """Exact matmul replacement of Conformer032._RelativeAttention for fixed steps=15."""

    def __init__(self, src_attn: nn.Module, steps: int = 15) -> None:
        super().__init__()
        self.to_q = src_attn.to_q
        self.to_kv = src_attn.to_kv
        self.to_out = src_attn.to_out
        self.heads = 8
        self.head_width = 64
        self.steps = int(steps)
        self.scale = float(self.head_width ** -0.5)
        positions = torch.arange(self.steps, dtype=torch.long)
        offsets = positions[:, None] - positions[None, :]
        indices = offsets.clamp(-512, 512) + 512
        with torch.no_grad():
            rel = src_attn.rel_pos_emb(indices).detach().float()  # [15, 15, 64]
        # Pre-transpose to [1, 15, 64, 15] for 4D matmul with q_perm [B, 15, 8, 64]
        self.register_buffer("rel_pos_t", rel.transpose(1, 2).unsqueeze(0).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        s = self.steps
        q = self.to_q(x)
        k, v = self.to_kv(x).chunk(2, dim=-1)
        q = q.reshape(b, s, self.heads, self.head_width).transpose(1, 2)  # [B, 8, 15, 64]
        k = k.reshape(b, s, self.heads, self.head_width).transpose(1, 2)
        v = v.reshape(b, s, self.heads, self.head_width).transpose(1, 2)
        content = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        # q_perm: [B, 15, 8, 64] @ rel_pos_t: [1, 15, 64, 15] -> [B, 15, 8, 15] -> [B, 8, 15, 15]
        pos_scores = torch.matmul(q.permute(0, 2, 1, 3), self.rel_pos_t).permute(0, 2, 1, 3) * self.scale
        probs = torch.softmax(content + pos_scores, dim=-1)
        values = torch.matmul(probs, v)
        return self.to_out(values.transpose(1, 2).reshape(b, s, self.heads * self.head_width))


class _StaticConformerBlock(nn.Module):
    def __init__(self, src_block: nn.Module, steps: int = 15) -> None:
        super().__init__()
        self.ff1 = src_block.ff1
        self.attention = _StaticRelativeAttention(src_block.attention, steps=steps)
        self.convolution = src_block.convolution
        self.ff2 = src_block.ff2
        self.attention_norm = src_block.attention_norm
        self.post_norm = src_block.post_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ff1(x) * 0.5 + x
        x = self.attention(self.attention_norm(x)) + x
        x = self.convolution(x) + x
        x = self.ff2(x) * 0.5 + x
        return self.post_norm(x)


class _JointGainModule(nn.Module):
    """Named module for ACA _joint_gain so TRT layer precision constraints can target it."""

    def forward(self, mel: torch.Tensor, gcc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = mel.shape[0]
        mel_frames = mel.transpose(1, 2).reshape(batch, 75, 21 * 64)
        gcc_frames = gcc.transpose(1, 2).reshape(batch, 75, 210 * 64)
        packed = torch.cat((mel_frames, gcc_frames), dim=-1)
        gain = 1.0 / (packed.square().mean(dim=-1, keepdim=True) + 1.0e-6)
        adjusted = packed * gain * 0.2 + packed * 0.8
        mel_out, gcc_out = adjusted.split((21 * 64, 210 * 64), dim=-1)
        return (
            mel_out.contiguous().reshape(batch, 75, 21, 64).transpose(1, 2),
            gcc_out.contiguous().reshape(batch, 75, 210, 64).transpose(1, 2),
        )


class StaticBridgeProtoWrapper(nn.Module):
    """Read-only GPU-static & ONNX-exportable wrapper for CPK-Net (complex_BridgeProtoNet).

    Directly registers only inference submodules/parameters/buffers (omitting training-only
    `filter_mix` and `get_extra_state()` dict), materializes valid support prototypes as
    device-resident buffers once, omits dead eval-only `y_str_nw` softmax, and outputs
    physical range in km [B, 1].
    """

    def __init__(self, model: nn.Module, target_mean_km: float, target_std_km: float) -> None:
        super().__init__()
        state = model._support_state
        if state is None or not bool(model.target_configured):
            raise ValueError("CPK-Net support memory is unconfigured")
        valid_mask = state["valid"].detach().cpu()
        if not bool(valid_mask.any()):
            raise ValueError("CPK-Net has zero valid support prototypes")

        self.use_radial_clean = bool(model.use_radial_clean)
        self.use_striation_product = bool(model.use_striation_product)
        self.use_hybrid_ld_readout = bool(model.use_hybrid_ld_readout)
        self._contrast_ready = bool(model.contrast_ready)

        # Scalar hyperparameters copied from model
        self.min_log_scale = float(model.min_log_scale)
        self.max_log_scale = float(model.max_log_scale)
        self.min_str_log_scale = float(model.min_str_log_scale)
        self.max_str_log_scale = float(model.max_str_log_scale)
        self.eta_damping = float(model.eta_damping)
        self.contrast_exponent = float(model.contrast_exponent)
        self.contrast_min_gain = float(model.contrast_min_gain)
        self.contrast_max_gain = float(model.contrast_max_gain)
        self.residual_bound = float(model.residual_bound)
        self.ld_max_gate = float(model.ld_max_gate)

        # Register inference submodules directly (no self.model -> no _extra_state in state_dict)
        self.stem = model.stem
        self.depth_backbone = model.depth_backbone
        self.lag_backbone = model.lag_backbone
        self.modal_pool = model.modal_pool
        self.embed_proj = model.embed_proj
        self.residual_head = model.residual_head

        if self.use_radial_clean:
            self.radial_gate = model.radial_gate
            self.register_buffer("running_u_mean", model.running_u_mean.detach().clone().float().reshape(1, 1))
            self.register_buffer("running_u_std", model.running_u_std.detach().clone().float().reshape(1, 1))
        if self.use_striation_product:
            if isinstance(model.eta_weight, nn.Parameter):
                self.eta_weight = model.eta_weight
            else:
                self.register_buffer("eta_weight", model.eta_weight.detach().clone().float())
            if isinstance(model.eta_bias, nn.Parameter):
                self.eta_bias = model.eta_bias
            else:
                self.register_buffer("eta_bias", model.eta_bias.detach().clone().float())
            self.seq_proj = model.seq_proj
            self.conformer = model.conformer
            self.attn_pool = model.attn_pool
            self.str_proj = model.str_proj
            self.psi_gate = model.psi_gate
            # Precompute frozen clamped scalar buffers as [1, 1] to avoid 0-D ONNX Clip ops (TRT 10.3 Myelin bug)
            self.register_buffer(
                "v_run_const",
                model.running_cv.detach().clone().float().clamp_min(1.0e-5).reshape(1, 1),
            )
            self.register_buffer(
                "gamma_str_const",
                model.logit_str_scale.detach()
                .clone()
                .float()
                .clamp(self.min_str_log_scale, self.max_str_log_scale)
                .exp()
                .reshape(1, 1),
            )
        if self.use_hybrid_ld_readout:
            self.ld_feat_norm = model.ld_feat_norm
            self.ld_mlp = model.ld_mlp
            self.ld_head = model.ld_head
            self.ld_gate = model.ld_gate
            self.register_buffer("rho_sup", model.rho_sup.detach().clone().float().reshape(1, 1))

        self.register_buffer(
            "scale_const",
            model.logit_scale.detach()
            .clone()
            .float()
            .clamp(self.min_log_scale, self.max_log_scale)
            .exp()
            .reshape(1, 1),
        )
        mem_z = state["embeds"][valid_mask].detach().float().contiguous()
        mem_y = state["y_norm"][valid_mask].detach().float().contiguous()
        self.num_prototypes = int(mem_z.shape[0])
        self.register_buffer("mem_z", mem_z)
        self.register_buffer("mem_y", mem_y)
        if self.use_radial_clean:
            self.register_buffer(
                "mem_e", state["radial_e"][valid_mask].detach().float().contiguous()
            )
        if self.use_striation_product:
            self.register_buffer(
                "mem_str", state["str_embeds"][valid_mask].detach().float().contiguous()
            )
        self.register_buffer("target_mean_km", torch.tensor([[float(target_mean_km)]], dtype=torch.float32))
        self.register_buffer("target_std_km", torch.tensor([[float(target_std_km)]], dtype=torch.float32))
        self._inv_log_m_eff = 1.0 / math.log(max(float(self.num_prototypes), 2.0))

    @staticmethod
    def _safe_l2_normalize(x: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
        """Exact L2 normalization via 2-D MatMul for B=1 (avoids TRT 10.3 Myelin fusion bug)."""
        if x.shape[0] == 1:
            sq = torch.matmul(x, x.transpose(0, 1))
        else:
            sq = (x * x).sum(dim=-1, keepdim=True)
        return x / torch.sqrt(sq).clamp_min(eps)

    @staticmethod
    def _coherence_indicators(x_lag: torch.Tensor) -> torch.Tensor:
        """4-D slice formulation (0.0 ULP identical, avoids TRT 10.3 Myelin Gather rank-drop crash)."""
        b, _, e, f = x_lag.shape
        lr = x_lag[:, 0:1, :, :]
        li = x_lag[:, 2:3, :, :]
        mean_power = (lr * lr + li * li).mean(dim=(2, 3))
        log_energy = torch.tanh(0.25 * torch.log(mean_power + 1.0e-6))
        if e > 1:
            mag0 = torch.sqrt(
                lr[:, :, 0:1, :] * lr[:, :, 0:1, :] + li[:, :, 0:1, :] * li[:, :, 0:1, :] + 1.0e-12
            )
            mag_lags = torch.sqrt(
                lr[:, :, 1:, :] * lr[:, :, 1:, :] + li[:, :, 1:, :] * li[:, :, 1:, :] + 1.0e-12
            )
            spatial_coh = (mag_lags / (mag0 + 1.0e-8)).clamp(0.0, 1.0).mean(dim=(2, 3))
        else:
            spatial_coh = x_lag.new_zeros((b, 1))
        if f > 1:
            lr_sub = lr[:, :, 1:, :] if e > 1 else lr
            li_sub = li[:, :, 1:, :] if e > 1 else li
            lp = (lr_sub * lr_sub + li_sub * li_sub).sum(dim=2)
            coh_r = (
                lr_sub[:, :, :, 1:] * lr_sub[:, :, :, :-1]
                + li_sub[:, :, :, 1:] * li_sub[:, :, :, :-1]
            ).sum(dim=2)
            coh_i = (
                li_sub[:, :, :, 1:] * lr_sub[:, :, :, :-1]
                - lr_sub[:, :, :, 1:] * li_sub[:, :, :, :-1]
            ).sum(dim=2)
            num = torch.sqrt(coh_r * coh_r + coh_i * coh_i + 1.0e-12)
            den = torch.sqrt(lp[:, :, 1:] * lp[:, :, :-1] + 1.0e-12) + 1.0e-8
            freq_coh = (num / den).clamp(0.0, 1.0).mean(dim=2)
        else:
            freq_coh = x_lag.new_zeros((b, 1))
        return torch.cat([log_energy, spatial_coh, freq_coh], dim=1)

    @staticmethod
    def _run_stream(backbone: nn.Sequential, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z0 = backbone[0](x)
        z_final = backbone[3](backbone[2](backbone[1](z0)))
        return z0, z_final

    def _encode_striation(self, z_early: torch.Tensor) -> torch.Tensor:
        sr, si = z_early.chunk(2, dim=1)
        b, c_s, _, f = sr.shape
        log_mag = 0.5 * torch.log(sr.square() + si.square() + 1.0e-6)
        mu_ce = log_mag.mean(dim=(1, 2), keepdim=True)
        std_ce = torch.sqrt(log_mag.var(dim=(1, 2), correction=0, keepdim=True) + 1.0e-6)
        norm_ce = (log_mag - mu_ce) / std_ce
        mag_mean = norm_ce.mean(dim=2)
        mag_std = torch.sqrt(norm_ce.var(dim=2, correction=0) + 1.0e-8)
        mag_std = mag_std - mag_std.mean(dim=-1, keepdim=True)
        if f >= 7:
            smooth_trend = F.avg_pool1d(F.pad(mag_mean, (3, 3), mode="replicate"), kernel_size=7, stride=1)
            mag_osc = mag_mean - smooth_trend
        else:
            mag_osc = mag_mean - mag_mean.mean(dim=-1, keepdim=True)
        power_e = sr.square().sum(dim=2) + si.square().sum(dim=2)
        diff_features: list[torch.Tensor] = []
        for delta in (1, 2):
            if f > delta:
                num_r = (sr[..., delta:] * sr[..., :-delta] + si[..., delta:] * si[..., :-delta]).sum(dim=2)
                num_i = (si[..., delta:] * sr[..., :-delta] - sr[..., delta:] * si[..., :-delta]).sum(dim=2)
                denom = torch.sqrt(power_e[..., delta:] * power_e[..., :-delta] + 1.0e-8)
                dr = F.pad(num_r / denom, (0, delta), mode="replicate")
                di = F.pad(num_i / denom, (0, delta), mode="replicate")
                dr = dr - dr.mean(dim=-1, keepdim=True)
                di = (di - di.mean(dim=-1, keepdim=True)).abs()
            else:
                dr = sr.new_zeros((b, c_s, f))
                di = sr.new_zeros((b, c_s, f))
            diff_features.extend([dr, di])
        spec_seq = torch.cat([mag_mean, mag_osc, mag_std, *diff_features], dim=1).transpose(1, 2)
        seq = self.conformer(self.seq_proj(spec_seq))
        weights = torch.softmax(self.attn_pool(seq), dim=1)
        h_str = 0.5 * ((weights * seq).sum(dim=1) + seq.mean(dim=1))
        return self._safe_l2_normalize(self.str_proj(h_str), eps=1.0e-8)

    def _encode_eval(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        from scripts.network_training.neural.models.heads import complex_cat

        x_depth, x_lag = self.stem(features)
        c_ind = self._coherence_indicators(x_lag)
        z_d0, z_d_final = self._run_stream(self.depth_backbone, x_depth)
        z_l0, z_l_final = self._run_stream(self.lag_backbone, x_lag)
        z_complex = complex_cat([z_d_final, z_l_final])
        zr, zi = z_complex.chunk(2, dim=1)
        mag = torch.sqrt(zr.square() + zi.square() + 1.0e-8)
        h_raw = self.modal_pool(mag).flatten(start_dim=1)
        u_q = 0.5 * torch.log(h_raw.square().mean(dim=-1, keepdim=True) + 1.0e-8)

        if not self.use_striation_product:
            h_cal = h_raw
            z_str: torch.Tensor | None = None
        else:
            if self._contrast_ready:
                mu_h = h_raw.mean(dim=-1, keepdim=True)
                std_h = torch.sqrt(h_raw.var(dim=-1, correction=0, keepdim=True) + 1.0e-12)
                v_cur = std_h / (mu_h + 1.0e-5)
                eta_logit = (
                    torch.matmul(c_ind.to(dtype=h_raw.dtype), self.eta_weight.to(dtype=h_raw.dtype).unsqueeze(-1))
                    + self.eta_bias.to(dtype=h_raw.dtype)
                )
                eta = 1.0 - self.eta_damping * torch.sigmoid(eta_logit)
                v_run = self.v_run_const.to(dtype=h_raw.dtype, device=h_raw.device)
                ratio = (v_run / (v_cur + 1.0e-5)).clamp(0.25, 4.0)
                gain = torch.pow(ratio, self.contrast_exponent * eta).clamp(
                    self.contrast_min_gain, self.contrast_max_gain
                )
                h_cal = mu_h * torch.pow((h_raw + 1.0e-6) / (mu_h + 1.0e-6), gain)
            else:
                h_cal = h_raw
            z_early = complex_cat([z_d0, z_l0])
            z_str = self._encode_striation(z_early)

        z_dir = self._safe_l2_normalize(self.embed_proj(h_cal), eps=1.0e-8)
        if self.use_radial_clean:
            mu = self.running_u_mean.to(dtype=u_q.dtype, device=u_q.device)
            std = self.running_u_std.to(dtype=u_q.dtype, device=u_q.device)
            e_q: torch.Tensor | None = ((u_q - mu) / (std + 1.0e-4)).clamp(-4.0, 4.0)
        else:
            e_q = None
        return h_cal, z_dir, c_ind, e_q, z_str

    def retrieve(self, z_dir, c_ind, e_q, z_str):
        """Only matching and weighted reads. The pilot reuses pre-encoded queries."""
        cos_sim = torch.matmul(z_dir, self.mem_z.transpose(0, 1))
        logits = self.scale_const.to(dtype=cos_sim.dtype, device=cos_sim.device) * cos_sim

        if self.use_radial_clean:
            assert e_q is not None
            gamma_rad = 2.0 * torch.sigmoid(self.radial_gate(c_ind.to(dtype=z_dir.dtype)))
            sq_diff_e = (e_q - self.mem_e.transpose(0, 1)).square().clamp(max=4.0)
            logits = logits - gamma_rad * sq_diff_e

        if self.use_striation_product:
            assert z_str is not None
            gamma_str = self.gamma_str_const.to(dtype=z_dir.dtype, device=z_dir.device)
            psi = torch.sigmoid(self.psi_gate(c_ind.to(dtype=z_dir.dtype)))
            str_sim = torch.matmul(z_str, self.mem_str.transpose(0, 1))
            logits = logits + (psi * gamma_str) * str_sim

        weights = torch.softmax(logits, dim=-1)
        y_nw = torch.matmul(weights, self.mem_y)
        z_ctx = torch.matmul(weights, self.mem_z)

        e_ctx = torch.matmul(weights, self.mem_e) if self.use_radial_clean else None
        return cos_sim, weights, y_nw, z_ctx, e_ctx

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        h_cal, z_dir, c_ind, e_q, z_str = self._encode_eval(features)
        cos_sim, weights, y_nw, z_ctx, e_ctx = self.retrieve(z_dir, c_ind, e_q, z_str)
        if self.use_radial_clean:
            assert e_q is not None and e_ctx is not None
            delta_e = (e_q - e_ctx).clamp(-2.5, 2.5)
            res_in = torch.cat([h_cal, z_dir - z_ctx, delta_e], dim=-1)
        else:
            res_in = torch.cat([h_cal, z_dir - z_ctx], dim=-1)

        delta_norm = self.residual_bound * torch.tanh(self.residual_head(res_in))
        y_proto = y_nw + delta_norm

        if not self.use_hybrid_ld_readout:
            return y_proto * self.target_std_km + self.target_mean_km

        f_raw = torch.cat([h_cal, z_str], dim=-1) if (self.use_striation_product and z_str is not None) else h_cal
        rho = self.rho_sup.to(dtype=f_raw.dtype, device=f_raw.device)
        y_ld_norm, _ = self.ld_head.forward_with_logits(self.ld_mlp(self.ld_feat_norm(f_raw)))
        s_max = cos_sim.max(dim=-1, keepdim=True).values.clamp(-1.0, 1.0)
        ent = -(weights * torch.log(weights + 1.0e-8)).sum(dim=-1, keepdim=True)
        h_norm = (ent * self._inv_log_m_eff).clamp(0.0, 1.0)
        gate_in = torch.cat([s_max, 1.0 - h_norm, c_ind.to(dtype=f_raw.dtype)], dim=-1)
        w_ld = (self.ld_max_gate * rho) * torch.sigmoid(self.ld_gate(gate_in))
        pred_norm = (1.0 - w_ld) * y_proto + w_ld * y_ld_norm
        return pred_norm * self.target_std_km + self.target_mean_km


class StaticAudioProtoWrapper(nn.Module):
    """Read-only GPU-static & ONNX-exportable wrapper for CPK-Base (audio_ProtoKernelNet).

    Directly registers only inference submodules/parameters/buffers (no _extra_state dict).
    """

    def __init__(self, model: nn.Module, target_mean_km: float, target_std_km: float) -> None:
        super().__init__()
        state = model._support_state
        if state is None or not bool(model.target_configured):
            raise ValueError("CPK-Base support memory is unconfigured")
        valid_mask = state["valid"].detach().cpu()
        if not bool(valid_mask.any()):
            raise ValueError("CPK-Base has zero valid support prototypes")

        self.use_bc_backbone = bool(model.use_bc_backbone)
        self.use_local_residual = bool(model.use_local_residual)
        self.min_log_scale = float(model.min_log_scale)
        self.max_log_scale = float(model.max_log_scale)
        self.residual_bound = float(model.residual_bound)

        self.stem = model.stem
        self.depth_backbone = model.depth_backbone
        self.lag_backbone = model.lag_backbone
        self.bc_out_proj = model.bc_out_proj
        self.fallback_pool = model.fallback_pool
        self.embed_proj = model.embed_proj
        self.residual_head = model.residual_head
        self.register_buffer(
            "scale_const",
            model.logit_scale.detach()
            .clone()
            .float()
            .clamp(self.min_log_scale, self.max_log_scale)
            .exp()
            .reshape(1, 1),
        )

        mem_z = state["embeds"][valid_mask].detach().float().contiguous()
        mem_y = state["y_norm"][valid_mask].detach().float().contiguous()
        self.num_prototypes = int(mem_z.shape[0])
        self.register_buffer("mem_z", mem_z)
        self.register_buffer("mem_y", mem_y)
        self.register_buffer("target_mean_km", torch.tensor([[float(target_mean_km)]], dtype=torch.float32))
        self.register_buffer("target_std_km", torch.tensor([[float(target_std_km)]], dtype=torch.float32))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        from scripts.network_training.neural.models.heads import complex_cat

        x_depth, x_lag = self.stem(features)
        z_complex = complex_cat([self.depth_backbone(x_depth), self.lag_backbone(x_lag)])
        zr, zi = z_complex.chunk(2, dim=1)
        mag = torch.sqrt(zr.square() + zi.square() + 1.0e-8)
        if self.use_bc_backbone:
            assert self.bc_out_proj is not None
            mag_mean = mag.mean(dim=(-2, -1))
            freq_prof = mag.mean(dim=-2)
            freq_std = torch.sqrt(freq_prof.var(dim=-1, correction=0) + 1.0e-6)
            h = self.bc_out_proj(torch.cat([mag_mean, freq_std], dim=-1))
        else:
            assert self.fallback_pool is not None
            h = self.fallback_pool(mag).flatten(start_dim=1)
        ep = self.embed_proj(h)
        if ep.shape[0] == 1:
            sq = torch.matmul(ep, ep.transpose(0, 1))
        else:
            sq = (ep * ep).sum(dim=-1, keepdim=True)
        z = ep / torch.sqrt(sq).clamp_min(1.0e-8)

        logits = self.scale_const.to(dtype=z.dtype, device=z.device) * torch.matmul(z, self.mem_z.transpose(0, 1))
        weights = torch.softmax(logits, dim=-1)
        y_nw = torch.matmul(weights, self.mem_y)
        z_ctx = torch.matmul(weights, self.mem_z)
        if self.use_local_residual:
            assert self.residual_head is not None
            delta_norm = self.residual_bound * torch.tanh(
                self.residual_head(torch.cat([h, z - z_ctx], dim=-1))
            )
            pred_norm = y_nw + delta_norm
        else:
            pred_norm = y_nw
        return pred_norm * self.target_std_km + self.target_mean_km


class StaticFreqConformerWrapper(nn.Module):
    """Read-only inference wrapper for ComplexFreqConformerLD outputting physical km [B, 1]."""

    def __init__(self, model: nn.Module, target_mean_km: float, target_std_km: float) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("target_mean_km", torch.tensor(float(target_mean_km), dtype=torch.float32))
        self.register_buffer("target_std_km", torch.tensor(float(target_std_km), dtype=torch.float32))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pred_norm = self.model(features)
        return pred_norm * self.target_std_km + self.target_mean_km


class StaticMtclWrapper(nn.Module):
    """Static Hermitian Gather + sign-mask wrapper for MTCL_Paper (both FT & 1-dom).

    Excludes dead heads `head_p` and `head_sps`; outputs physical km [B, 1].
    """

    def __init__(self, model: MtclPaperNet) -> None:
        super().__init__()
        self.elements = int(model.elements)
        self.input_freq_bins = int(model.input_freq_bins)
        self.backbone = model.backbone
        self.head_s = model.head_s
        pair_map = build_pair_map(self.elements)
        self.register_buffer("pair_idx_flat", pair_map.reshape(-1).long())
        sign = torch.ones((1, 1, 2, self.elements, self.elements), dtype=torch.float32)
        for r in range(self.elements):
            for c in range(self.elements):
                if r > c:
                    sign[0, 0, 1, r, c] = -1.0
        self.register_buffer("hermitian_sign", sign)
        self.register_buffer("target_mean_km", model.target_mean_km.detach().clone().float())
        self.register_buffer("target_std_km", model.target_std_km.detach().clone().float())

    def reconstruct_hermitian(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        e = self.elements
        f = self.input_freq_bins
        gathered = x.index_select(2, self.pair_idx_flat)
        gathered = gathered.view(b, 2, e, e, f).permute(0, 4, 1, 2, 3)
        return (gathered * self.hermitian_sign).reshape(b, 2 * f, e, e)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        full_scm = self.reconstruct_hermitian(x)
        pred_norm = self.head_s(self.backbone(full_scm))
        return pred_norm * self.target_std_km + self.target_mean_km


class StaticAcaAuthorWrapper(nn.Module):
    """Dual-input static matmul wrapper for ACA_Author (excludes unused `fc`)."""

    def __init__(self, model: AcaAuthorNet) -> None:
        super().__init__()
        self.joint_gain = _JointGainModule()
        self.mel_encoder = model.mel_encoder
        self.gcc_encoder = model.gcc_encoder
        self.pools = model.pools
        self.stitch = model.stitch
        self.mel_conformer = nn.Sequential(
            *[_StaticConformerBlock(blk, steps=15) for blk in model.mel_conformer.layers]
        )
        self.gcc_conformer = nn.Sequential(
            *[_StaticConformerBlock(blk, steps=15) for blk in model.gcc_conformer.layers]
        )
        self.fc_combined = model.fc_combined
        self.fc_singleton = model.fc_singleton

    def forward(self, log_mel: torch.Tensor, gcc_phat: torch.Tensor) -> torch.Tensor:
        mel, gcc = self.joint_gain(log_mel, gcc_phat)
        mel = self.pools[0](self.mel_encoder[0](mel))
        gcc = self.pools[0](self.gcc_encoder[0](gcc))
        for idx in range(1, len(self.pools)):
            mel, gcc = _cross_stitch(
                self.mel_encoder[idx](mel), self.gcc_encoder[idx](gcc),
                self.stitch[idx - 1], channel_axis=1,
            )
            mel = self.pools[idx](mel)
            gcc = self.pools[idx](gcc)
        mel = self.pools[2](mel).transpose(1, 2).contiguous().flatten(2)
        gcc = self.pools[2](gcc).transpose(1, 2).contiguous().flatten(2)
        mel, gcc = _cross_stitch(
            self.mel_conformer(mel), self.gcc_conformer(gcc), self.stitch[3], channel_axis=2
        )
        fused = mel.sigmoid() + gcc.tanh()
        return self.fc_singleton(self.fc_combined(fused).squeeze(-1))


class StaticLdLogitsWrapper(nn.Module):
    """Read-only wrapper for LD_Paper outputting pre-argmax logits [B, 165]."""

    def __init__(self, model: LabelDistributionCNN) -> None:
        super().__init__()
        self.input_pairs = int(model.input_pairs)
        self.input_freq_bins = int(model.input_freq_bins)
        self.encoder = model.encoder
        self.classifier = model.classifier
        self.register_buffer("range_grid_km", model.range_grid_km.detach().clone().float())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        seq = features.permute(0, 3, 1, 2).reshape(
            features.shape[0], self.input_freq_bins, 2 * self.input_pairs
        )
        return self.classifier(self.encoder(seq))


class StaticNiuFnnLogitsWrapper(nn.Module):
    """Read-only wrapper for NiuFNN outputting pre-argmax logits [B, 64]."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.backbone = model.backbone
        self.classifier = model.classifier
        self.register_buffer("range_centers_km", model.range_centers_km.detach().clone().float())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.backbone(features.flatten(start_dim=1)))


class SplitGrnnRunner:
    """GRNN inference runner separating H2D/D2H transfers from pure device kernel compute."""

    def __init__(self, grnn: GrnnRegressor, device: str | torch.device) -> None:
        self.device = torch.device(device)
        grnn.to(self.device)
        x_ref, y_ref, mean, std = grnn._require_reference()
        self.x_ref = x_ref.contiguous()
        self.y_ref = y_ref.contiguous()
        self.mean = mean.contiguous()
        self.std_clamped = std.clamp_min(grnn.eps).contiguous()
        self.inv_scale = float(-1.0 / grnn.kernel_scale)
        self.eps = float(grnn.eps)
        self.standardize_input = bool(grnn.standardize_input)

    @torch.no_grad()
    def compute_on_device(self, x_flat_dev: torch.Tensor) -> torch.Tensor:
        if self.standardize_input:
            batch = (x_flat_dev - self.mean) / self.std_clamped
        else:
            batch = x_flat_dev
        dist2 = torch.cdist(batch, self.x_ref, p=2).square()
        dist2 = dist2 - dist2.min(dim=1, keepdim=True).values
        weights = torch.exp(dist2 * self.inv_scale)
        denom = weights.sum(dim=1, keepdim=True).clamp_min(self.eps)
        return (weights @ self.y_ref) / denom


class SplitBartlettRunner:
    """Bartlett SCM runner separating lookup-table expansion from per-window GEMM."""

    def __init__(self, artifact: dict[str, Any], device: str | torch.device) -> None:
        self.device = torch.device(device)
        t0 = time.perf_counter()
        self.range_grid = torch.as_tensor(artifact["range_grid_km"], dtype=torch.float32, device=self.device)
        self.depth_grid = torch.as_tensor(artifact["depth_grid_m"], dtype=torch.float32, device=self.device)
        self.n_depth = int(self.depth_grid.numel())
        self.n_range = int(self.range_grid.numel())
        self.n_grid = self.n_depth * self.n_range
        pair_idx = torch.as_tensor(artifact["scm_pair_indices_zero_based"], dtype=torch.long, device=self.device)
        idx_i, idx_j = pair_idx[:, 0], pair_idx[:, 1]
        pair_weight = torch.where(
            idx_i == idx_j,
            torch.ones_like(idx_i, dtype=torch.float32),
            torch.full_like(idx_i, 2.0, dtype=torch.float32),
        )
        unit_rep = torch.as_tensor(artifact["unit_replica"], dtype=torch.complex64, device=self.device)
        self.n_freq = int(unit_rep.shape[-1])
        self.unit_replica_bytes = int(unit_rep.numel() * unit_rep.element_size())
        unit_rep_flat = unit_rep.reshape(self.n_grid, -1, self.n_freq)
        rep_outer = unit_rep_flat[:, idx_i, :] * unit_rep_flat[:, idx_j, :].conj()
        self.weighted_real = (rep_outer.real * pair_weight[None, :, None]).reshape(self.n_grid, -1).T.contiguous()
        self.weighted_imag = (rep_outer.imag * pair_weight[None, :, None]).reshape(self.n_grid, -1).T.contiguous()
        self.expanded_table_bytes = int(
            self.weighted_real.numel() * self.weighted_real.element_size()
            + self.weighted_imag.numel() * self.weighted_imag.element_size()
        )
        self.inv_f = 1.0 / float(self.n_freq)
        del unit_rep, unit_rep_flat, rep_outer
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.expand_time_ms = (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def compute_surface_on_device(self, x_chw_dev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pred_range_km [B], scores_3d [B, 49, 401])."""
        b = x_chw_dev.shape[0]
        flat_r = x_chw_dev[:, 0].reshape(b, -1)
        flat_i = x_chw_dev[:, 1].reshape(b, -1)
        scores = (flat_r @ self.weighted_real + flat_i @ self.weighted_imag) * self.inv_f
        _, best_idx = torch.max(scores, dim=1)
        r_idx = best_idx % self.n_range
        pred_km = self.range_grid[r_idx]
        return pred_km, scores.reshape(b, self.n_depth, self.n_range)

    @torch.no_grad()
    def compute_range_on_device(self, x_chw_dev: torch.Tensor) -> torch.Tensor:
        b = x_chw_dev.shape[0]
        flat_r = x_chw_dev[:, 0].reshape(b, -1)
        flat_i = x_chw_dev[:, 1].reshape(b, -1)
        scores = (flat_r @ self.weighted_real + flat_i @ self.weighted_imag) * self.inv_f
        _, best_idx = torch.max(scores, dim=1)
        r_idx = best_idx % self.n_range
        return self.range_grid[r_idx]


def build_static_wrapper(asset: LoadedAsset, *, device: str | torch.device = "cpu") -> nn.Module:
    """Wrap any neural or nativeq-target asset into its static read-only inference module."""
    m = asset.model
    mk = asset.model_key
    if mk == "scm_complex_bridge_proto_net_range":
        w: nn.Module = StaticBridgeProtoWrapper(m, asset.target_mean_km, asset.target_std_km)
    elif mk == "scm_audio_proto_kernel_net_range":
        w = StaticAudioProtoWrapper(m, asset.target_mean_km, asset.target_std_km)
    elif mk == "scm_complex_freq_conformer_ld_range":
        w = StaticFreqConformerWrapper(m, asset.target_mean_km, asset.target_std_km)
    elif mk in ("scm_mtcl_paper_range", "MTCL_Paper"):
        w = StaticMtclWrapper(m)
    elif mk == "ACA_Author":
        w = StaticAcaAuthorWrapper(m)
    elif mk == "LD_Paper":
        w = StaticLdLogitsWrapper(m)
    elif mk == "scm_niu_fnn_range":
        w = StaticNiuFnnLogitsWrapper(m)
    else:
        raise ValueError(f"No static wrapper defined for {mk!r}")
    return w.to(device).eval()


def dummy_inputs_for_asset(asset: LoadedAsset, *, device: str | torch.device = "cpu") -> tuple[torch.Tensor, ...]:
    if asset.model_key == "ACA_Author":
        return (
            torch.randn(1, 21, 75, 64, dtype=torch.float32, device=device),
            torch.randn(1, 210, 75, 64, dtype=torch.float32, device=device),
        )
    shape = tuple(int(v) for v in asset.input_signature["input_shape"])
    return (torch.randn(1, *shape, dtype=torch.float32, device=device),)


@torch.no_grad()
def verify_wrapper_equivalence(
    asset: LoadedAsset,
    wrapper: nn.Module,
    *,
    device: str | torch.device = "cpu",
    n_samples: int = 4,
    seed: int = 2026,
) -> dict[str, Any]:
    """Verify FP32 equivalence between raw frozen model and static wrapper before export."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mk = asset.model_key
    m = asset.model.to(device).eval()
    wrapper = wrapper.to(device).eval()
    max_diff = 0.0
    extra: dict[str, Any] = {}

    for _ in range(n_samples):
        if mk == "ACA_Author":
            mel = torch.randn((1, 21, 75, 64), generator=gen).to(device)
            gcc = torch.randn((1, 210, 75, 64), generator=gen).to(device)
            _, aux = m.forward_with_aux({"log_mel": mel, "gcc_phat": gcc})
            ref = aux["prediction_km"]
            got = wrapper(mel, gcc)
        else:
            shape = tuple(int(v) for v in asset.input_signature["input_shape"])
            x = torch.randn((1, *shape), generator=gen).to(device)
            if mk in ("LD_Paper", "scm_niu_fnn_range"):
                _, aux = m.forward_with_aux(x)
                ref = aux["logits"]
                got = wrapper(x)
            elif mk in ("scm_mtcl_paper_range", "MTCL_Paper"):
                from scripts.network_training.neural.paper_models.common import full_scm_channels

                h_ref = full_scm_channels(x, m.elements, m.input_freq_bins)
                h_got = wrapper.reconstruct_hermitian(x)
                h_diff = float((h_ref - h_got).abs().max().item())
                extra["hermitian_max_abs_diff"] = max(extra.get("hermitian_max_abs_diff", 0.0), h_diff)
                ref = m._km(m(x))
                got = wrapper(x)
            else:
                ref = m(x) * float(asset.target_std_km) + float(asset.target_mean_km)
                got = wrapper(x)
        max_diff = max(max_diff, float((ref - got).abs().max().item()))

    passed = max_diff <= 1.0e-5 and extra.get("hermitian_max_abs_diff", 0.0) <= 1.0e-6
    return {"max_abs_diff": max_diff, "status": "PASS" if passed else "FAIL", **extra}


# ---------------------------------------------------------------------------
# Static resource profiling (Appendix B.2)
# ---------------------------------------------------------------------------


def profile_static_resources(asset: LoadedAsset, *, compute_macs: bool = True) -> dict[str, Any]:
    """Compute exact static deployment footprint broken down by component."""
    disk_bytes = int(asset.artifact_path.stat().st_size)
    rec: dict[str, Any] = {
        "config_id": asset.config_id,
        "kind": asset.kind,
        "model_key": asset.model_key,
        "checkpoint_file_bytes": disk_bytes,
        "total_params": 0,
        "active_params": 0,
        "inactive_params": 0,
        "active_param_bytes_fp32": 0,
        "persistent_buffer_count": 0,
        "persistent_buffer_bytes": 0,
        "non_persistent_buffer_bytes": 0,
        "active_prototype_rows": 0,
        "active_prototype_bytes": 0,
        "training_accumulator_bytes": 0,
        "reference_library_bytes": 0,
        "expanded_table_bytes": 0,
        "fp32_active_deploy_bytes": 0,
        "macs_flop_counter": None,
        "macs_thop": None,
        "macs_notes": "",
    }

    if asset.kind in ("neural", "nativeq-target"):
        m: nn.Module = asset.model
        total_p = sum(int(p.numel()) for p in m.parameters())
        inactive_p = 0
        if asset.model_key == "scm_complex_freq_conformer_ld_range":
            inactive_p = sum(int(p.numel()) for p in m.proj_head.parameters())
        elif asset.model_key == "ACA_Author":
            inactive_p = sum(int(p.numel()) for p in m.fc.parameters())
        elif asset.model_key in ("scm_mtcl_paper_range", "MTCL_Paper"):
            inactive_p = sum(int(p.numel()) for p in m.head_p.parameters()) + sum(
                int(p.numel()) for p in m.head_sps.parameters()
            )
        active_p = total_p - inactive_p
        rec["total_params"] = total_p
        rec["active_params"] = active_p
        rec["inactive_params"] = inactive_p
        rec["active_param_bytes_fp32"] = active_p * 4

        # Persistent vs non-persistent buffers (excluding num_batches_tracked training counter)
        state_keys = set(m.state_dict().keys())
        p_buf_bytes = 0
        p_buf_cnt = 0
        np_buf_bytes = 0
        for name, buf in m.named_buffers():
            nbytes = int(buf.numel() * buf.element_size())
            if name in state_keys:
                p_buf_bytes += nbytes
                p_buf_cnt += 1
            else:
                np_buf_bytes += nbytes
        rec["persistent_buffer_count"] = p_buf_cnt
        rec["persistent_buffer_bytes"] = p_buf_bytes
        rec["non_persistent_buffer_bytes"] = np_buf_bytes

        # Prototype memory bank for CPK-Net / CPK-Base
        if asset.model_key in ("scm_complex_bridge_proto_net_range", "scm_audio_proto_kernel_net_range"):
            st = m._support_state
            valid = st["valid"]
            n_valid = int(valid.sum().item())
            proto_bytes = int(st["embeds"][valid].numel() * 4 + st["y_norm"][valid].numel() * 4)
            if asset.model_key == "scm_complex_bridge_proto_net_range":
                if m.use_radial_clean:
                    proto_bytes += int(st["radial_e"][valid].numel() * 4)
                if m.use_striation_product:
                    proto_bytes += int(st["str_embeds"][valid].numel() * 4)
            accum_keys = ("pending_sum", "pending_e_sum", "pending_str_sum", "pending_count")
            accum_bytes = sum(
                int(st[k].numel() * st[k].element_size()) for k in accum_keys if k in st and torch.is_tensor(st[k])
            )
            rec["active_prototype_rows"] = n_valid
            rec["active_prototype_bytes"] = proto_bytes
            rec["training_accumulator_bytes"] = accum_bytes

        rec["fp32_active_deploy_bytes"] = (
            rec["active_param_bytes_fp32"]
            + rec["persistent_buffer_bytes"]
            + rec["active_prototype_bytes"]
        )

        if compute_macs:
            wrapper = build_static_wrapper(asset, device="cpu")
            inputs = dummy_inputs_for_asset(asset, device="cpu")
            # Primary: PyTorch FlopCounterMode (reports FLOPs = 2 * MACs for matmul/conv)
            try:
                from torch.utils.flop_counter import FlopCounterMode

                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    wrapper(*inputs)
                flops = int(fc.get_total_flops())
                rec["macs_flop_counter"] = flops // 2
            except Exception as exc:
                rec["macs_notes"] += f"FlopCounterMode_err={type(exc).__name__}:{exc}; "
            # Cross-check: thop if installed
            try:
                import thop  # type: ignore

                with torch.no_grad():
                    macs_t, _ = thop.profile(wrapper, inputs=inputs, verbose=False)
                rec["macs_thop"] = int(round(float(macs_t)))
            except Exception as exc:
                rec["macs_notes"] += f"thop_unavailable={type(exc).__name__}"

    elif asset.model_key == "scm_grnn_range":
        g: GrnnRegressor = asset.model
        ref_bytes = int(
            g.x_reference.numel() * 4
            + g.y_reference_km.numel() * 4
            + g.feature_mean.numel() * 4
            + g.feature_std.numel() * 4
        )
        rec["reference_library_bytes"] = ref_bytes
        rec["fp32_active_deploy_bytes"] = ref_bytes
        rec["active_prototype_rows"] = int(g.x_reference.shape[0])
        # Analytical MACs for cdist + exp + weighted sum at B=1: N_ref * D + N_ref
        n_ref, d_feat = int(g.x_reference.shape[0]), int(g.x_reference.shape[1])
        rec["macs_flop_counter"] = n_ref * d_feat + n_ref
        rec["macs_notes"] = "analytical_cdist_plus_weighted_sum"

    elif asset.model_key == "scm_bartlett_mfp_range":
        art = asset.raw_checkpoint
        unit_rep = torch.as_tensor(art["unit_replica"], dtype=torch.complex64)
        n_depth = int(len(art["depth_grid_m"]))
        n_range = int(len(art["range_grid_km"]))
        n_grid = n_depth * n_range
        n_freq = int(unit_rep.shape[-1])
        unit_bytes = int(unit_rep.numel() * unit_rep.element_size())
        expanded_bytes = int(2 * 231 * n_freq * n_grid * 4)
        rec["reference_library_bytes"] = unit_bytes
        rec["expanded_table_bytes"] = expanded_bytes
        rec["fp32_active_deploy_bytes"] = unit_bytes
        # Analytical MACs for 2 GEMMs [1, 231*F] @ [231*F, 19649]
        rec["macs_flop_counter"] = 2 * 231 * n_freq * n_grid
        rec["macs_notes"] = "analytical_dual_gemm_2x231xFx19649"

    return rec


# ---------------------------------------------------------------------------
# ONNX export & TensorRT 10.3 engine build/runtime
# ---------------------------------------------------------------------------


def export_wrapper_to_onnx(
    asset: LoadedAsset,
    wrapper: nn.Module,
    onnx_path: Path | str,
    *,
    opset_version: int = 17,
) -> dict[str, Any]:
    """Export static wrapper to fixed B=1 ONNX with MHA fastpath disabled."""
    target = Path(onnx_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    wrapper_cpu = wrapper.to("cpu").eval()
    inputs = dummy_inputs_for_asset(asset, device="cpu")
    input_names = ["log_mel", "gcc_phat"] if asset.model_key == "ACA_Author" else ["scm"]
    output_names = ["logits"] if asset.discrete else ["pred_range_km"]

    prev_mha = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        export_kwargs: dict[str, Any] = {
            "export_params": True,
            "opset_version": int(opset_version),
            "do_constant_folding": True,
            "input_names": input_names,
            "output_names": output_names,
        }
        # PyTorch 2.9+ defaults to dynamo=True which requires onnxscript; keep legacy exporter explicit
        import inspect

        sig = inspect.signature(torch.onnx.export)
        if "dynamo" in sig.parameters:
            export_kwargs["dynamo"] = False
        with torch.no_grad():
            torch.onnx.export(wrapper_cpu, inputs, str(target), **export_kwargs)
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_mha)

    # Validate ONNX graph if onnx package is available
    onnx_checked = False
    try:
        import onnx  # type: ignore

        model_proto = onnx.load(str(target))
        onnx.checker.check_model(model_proto)
        onnx_checked = True
    except ImportError:
        pass

    return {
        "onnx_path": str(target),
        "onnx_sha256": sha256_file(target),
        "onnx_size_bytes": int(target.stat().st_size),
        "opset_version": int(opset_version),
        "input_names": input_names,
        "output_names": output_names,
        "onnx_checker_passed": onnx_checked,
    }


_ONNX_META_RE = re.compile(r"\[ONNX Layer: ([^\]]+)\]")


def inspect_trt_layer_info(
    layer_info_path: Path | str,
    *,
    requested_mode: str | None = None,
    protected_fp32_layers: Sequence[str] | None = None,
    command: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Audit TensorRT ``--exportLayerInfo`` JSON via ``precision_audit``.

    Explicitly separates requested precision, visible I/O tensor formats, verifiable
    weight formats, and opaque Myelin/fused layers (always tagged with
    ``internal_accumulation_precision="unknown"``).  Consults
    ``precision_audit.classify_layer`` and ``precision_audit.precision_claim_allowed``
    and never emits unqualified half-precision claims.
    """
    data = json.loads(Path(layer_info_path).read_text(encoding="utf-8"))
    raw_layers = data.get("Layers", data) if isinstance(data, dict) else data
    layers: list[Mapping[str, Any]] = (
        [layer for layer in raw_layers if isinstance(layer, Mapping)] if isinstance(raw_layers, list) else []
    )
    bindings: list[str] = [str(b) for b in (data.get("Bindings") or ())] if isinstance(data, dict) else []

    tier_counts: dict[str, int] = {}
    io_format_counts: dict[str, int] = {}
    binding_formats: dict[str, set[str]] = {b: set() for b in bindings}
    weight_counts: dict[str, int] = {}
    opaque_const_counts: dict[str, int] = {}
    opaque_layers: list[dict[str, Any]] = []
    fused_layers: list[dict[str, Any]] = []

    for layer in layers:
        name = str(layer.get("Name", ""))
        ltype = str(layer.get("LayerType", ""))
        tier = _pa.classify_layer(layer)
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

        layer_io_fmts: set[str] = set()
        for side in ("Inputs", "Outputs"):
            for tinfo in layer.get(side) or ():
                if not isinstance(tinfo, Mapping):
                    continue
                tname = str(tinfo.get("Name", ""))
                fmt = _pa.normalise_tensor_format(tinfo.get("Format/Datatype"))
                layer_io_fmts.add(fmt)
                io_format_counts[fmt] = io_format_counts.get(fmt, 0) + 1
                if tname in binding_formats:
                    binding_formats[tname].add(fmt)
                if tier == "OPAQUE_MYELIN" and "const" in tname.lower():
                    opaque_const_counts[fmt] = opaque_const_counts.get(fmt, 0) + 1

        for val in layer.values():
            if isinstance(val, Mapping) and "Type" in val and "Count" in val:
                wfmt = _pa.normalise_tensor_format(val.get("Type"))
                weight_counts[wfmt] = weight_counts.get(wfmt, 0) + 1

        onnx_nodes = _ONNX_META_RE.findall(str(layer.get("Metadata") or ""))
        if tier == "OPAQUE_MYELIN":
            opaque_layers.append(
                {
                    "name": name,
                    "layer_type": ltype,
                    "tier": tier,
                    "visible_io_formats": sorted(layer_io_fmts),
                    "internal_accumulation_precision": "unknown",
                }
            )
        if " + " in name or len(onnx_nodes) > 1:
            fused_layers.append(
                {
                    "name": name,
                    "layer_type": ltype,
                    "tier": tier,
                    "onnx_node_count": len(onnx_nodes),
                    "internal_accumulation_precision": "unknown",
                }
            )

    protected_list = list(protected_fp32_layers or ())
    protected_mapping = _pa.map_protected_nodes(protected_list, layers) if protected_list else []
    protected_realisation = {
        verdict: sum(1 for row in protected_mapping if row["verdict"] == verdict)
        for verdict in ("VERIFIED_FP32", "CONTRADICTED_FP16", "UNVERIFIED_OPAQUE", "NOT_FOUND")
    }

    parsed_flags: list[str] = []
    if command:
        parsed_cmd = _pa.parse_trtexec_flags(command)
        for fname in ("--noTF32", "--fp16", "--int8", "--bf16", "--fp8", "--best", "--tf32", "--precisionConstraints"):
            for val in parsed_cmd["flags"].get(fname, ()):
                parsed_flags.append(fname if val is True else f"{fname}={val}")

    protection_verified = bool(protected_mapping) and (
        protected_realisation["VERIFIED_FP32"] == len(protected_mapping)
    )
    claim_probe_report = {
        "claims": {
            "pure_half_graph_claim_allowed": False,
            "protection_fully_verified": protection_verified,
        }
    }
    all_half_allowed = bool(_pa.precision_claim_allowed(claim_probe_report, "all_layers_fp16"))
    half_only_allowed = bool(_pa.precision_claim_allowed(claim_probe_report, "pure_half"))
    protection_claim_allowed = bool(_pa.precision_claim_allowed(claim_probe_report, "protected nodes run in FP32"))

    fp32_count = tier_counts.get("IO_FP32", 0)
    fp16_count = tier_counts.get("IO_FP16", 0)
    mixed_count = tier_counts.get("IO_MIXED", 0)
    opaque_count = tier_counts.get("OPAQUE_MYELIN", 0)
    no_float_count = tier_counts.get("NO_FLOAT_TENSORS", 0)

    mode_label_map = {
        "fp32": "fp32_no_tf32",
        "fp16": "fp16_enabled_io_only",
        "fp16_mixed": "fp16_mixed_constrained",
    }
    precision_label = mode_label_map.get(requested_mode or "", "unspecified")

    return {
        "total_layers": len(layers),
        "precision_label": precision_label,
        "layer_tiers": dict(sorted(tier_counts.items())),
        "precision_counts": dict(sorted(tier_counts.items())),
        "fp32_layer_count": fp32_count,
        "fp16_layer_count": fp16_count,
        "mixed_layer_count": mixed_count,
        "opaque_myelin_count": opaque_count,
        "unknown_precision_count": opaque_count + no_float_count,
        "has_fp16_layers": (fp16_count + mixed_count) > 0,
        "has_fp32_layers": (fp32_count + mixed_count) > 0,
        "internal_accumulation_precision": "unknown",
        "requested_precision": {
            "mode": requested_mode or "unspecified",
            "flags": parsed_flags,
            "protected_fp32_nodes_requested": protected_list,
        },
        "visible_io_formats": {
            "bindings": {k: sorted(v) for k, v in binding_formats.items()},
            "all_layer_io_formats": sorted(io_format_counts.keys()),
            "layer_io_format_counts": dict(sorted(io_format_counts.items())),
        },
        "verifiable_weight_formats": {
            "layer_weight_types": dict(sorted(weight_counts.items())),
            "opaque_layer_constant_formats": dict(sorted(opaque_const_counts.items())),
            "note": "weight formats are verifiable only for non-opaque layers and named constants of opaque layers",
        },
        "opaque_and_fused_layers": {
            "opaque_myelin_count": len(opaque_layers),
            "opaque_myelin_layers": opaque_layers,
            "fused_layer_count": len(fused_layers),
            "fused_layers": fused_layers,
            "internal_accumulation_precision": "unknown",
        },
        "protected_request_realisation": protected_realisation,
        "protected_node_mapping": protected_mapping,
        "claims": {
            "all_half_graph_claim_allowed": all_half_allowed,
            "half_precision_only_claim_allowed": half_only_allowed,
            "protection_fully_verified": protection_claim_allowed,
        },
    }


def extract_sensitive_layer_names_from_onnx(
    onnx_path: Path | str,
    *,
    level: int = 1,
) -> list[str]:
    """Extract ONNX node names whose operations are FP16-sensitive (underflow/overflow).

    Level 1: Log, Sqrt, Pow, Div, Reciprocal, ReduceMean, ReduceSumSquare,
             LayerNormalization, GroupNormalization, Softmax, InstanceNormalization
             + any node inside joint_gain/ghld/ComplexModReLU/classifier scopes.
    Level 2: Level 1 + ReduceSum, Sub, Mul/Add near normalizations, and MatMul/Gemm in readout heads.
    """
    import onnx  # type: ignore

    proto = onnx.load(str(onnx_path))
    l1_ops = {
        "Log",
        "Sqrt",
        "Pow",
        "Div",
        "Reciprocal",
        "ReduceMean",
        "ReduceSum",
        "ReduceL2",
        "ReduceMax",
        "Softmax",
        "LogSoftmax",
        "LayerNormalization",
        "GroupNormalization",
        "InstanceNormalization",
        "LpNormalization",
        "Erf",
        "Exp",
    }
    l1_name_hints = (
        "joint_gain",
        "ModReLU",
        "mod_relu",
        "norm",
        "Norm",
        "ld_head",
        "ld_gate",
        "ld_mlp",
        "radial",
        "coherence",
        "striation",
        "classifier",
        "fc_combined",
        "fc_singleton",
        "head_s",
    )
    selected: list[str] = []
    seen: set[str] = set()
    for node in proto.graph.node:
        name = node.name
        if not name or name in seen:
            continue
        if level >= 3:
            # Protect every non-Conv/Gemm/MatMul op in FP32 while keeping Conv/MatMul/Gemm in FP16 Tensor Cores
            hit = node.op_type not in {"Conv", "ConvTranspose", "Gemm", "MatMul"}
        else:
            hit = node.op_type in l1_ops or any(h in name for h in l1_name_hints)
            if not hit and level >= 2:
                hit = node.op_type in {"Mul", "Add", "Sub", "MatMul", "Gemm"} and (
                    "head" in name.lower() or "proto" in name.lower() or "norm" in name.lower()
                )
        if hit:
            seen.add(name)
            selected.append(name)
    return selected


def build_trt_engine(
    onnx_path: Path | str,
    engine_path: Path | str,
    build_dir: Path | str,
    *,
    mode: str,  # "fp32" | "fp16" | "fp16_mixed"
    fp32_layer_names: list[str] | None = None,
    timing_cache_path: Path | str | None = None,
    trtexec_bin: str = "/usr/src/tensorrt/bin/trtexec",
    builder_opt_level: int = 2,
    timeout_s: int = 1200,
    reuse_existing: bool = False,
) -> dict[str, Any]:
    """Build a TensorRT 10.3 engine via trtexec with --noTF32 and detailed layer info."""
    if mode not in ("fp32", "fp16", "fp16_mixed"):
        raise ValueError(f"Unsupported TRT build mode: {mode!r}")

    if mode == "fp16_mixed":
        if not fp32_layer_names:
            raise ValueError(
                "mode='fp16_mixed' requires non-empty fp32_layer_names so "
                "--precisionConstraints=obey and --layerPrecisions are never silently dropped"
            )
        cleaned_layers: list[str] = []
        for layer_name in fp32_layer_names:
            if not isinstance(layer_name, str) or not layer_name.strip():
                raise ValueError(f"mode='fp16_mixed' received invalid fp32 layer name: {layer_name!r}")
            cleaned_layers.append(layer_name.strip())
    else:
        if fp32_layer_names:
            raise ValueError(f"fp32_layer_names is only permitted for mode='fp16_mixed', got mode={mode!r}")
        cleaned_layers = []

    onnx_p = Path(onnx_path)
    eng_p = Path(engine_path)
    bdir = Path(build_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    eng_p.parent.mkdir(parents=True, exist_ok=True)

    layer_info_path = bdir / "layer_info.json"
    log_path = bdir / "build.log"
    meta_path = bdir / "build_meta.json"

    if reuse_existing and meta_path.is_file() and eng_p.is_file() and layer_info_path.is_file():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cur_onnx_sha = sha256_file(onnx_p)
            old_cmd = old_meta.get("command") or []
            old_parsed = _pa.parse_trtexec_flags(old_cmd) if isinstance(old_cmd, list) else {"flags": {}, "values": {}}
            mixed_flags_ok = (
                mode != "fp16_mixed"
                or (
                    old_parsed["values"].get("--precisionConstraints") == "obey"
                    and "--layerPrecisions" in old_parsed["flags"]
                )
            )
            if (
                old_meta.get("status") == "BUILT"
                and old_meta.get("mode") == mode
                and old_meta.get("no_tf32") is True
                and "--noTF32" in old_parsed["flags"]
                and mixed_flags_ok
                and old_meta.get("onnx_sha256") == cur_onnx_sha
                and list(old_meta.get("protected_fp32_layers") or []) == cleaned_layers
                and old_meta.get("engine_sha256") == sha256_file(eng_p)
            ):
                if not old_meta.get("layer_summary") or "internal_accumulation_precision" not in old_meta["layer_summary"]:
                    old_meta["layer_summary"] = inspect_trt_layer_info(
                        layer_info_path,
                        requested_mode=mode,
                        protected_fp32_layers=cleaned_layers,
                        command=old_cmd if isinstance(old_cmd, list) else None,
                    )
                    atomic_write_json(meta_path, old_meta)
                return old_meta
        except Exception:
            pass

    cmd = [
        trtexec_bin,
        f"--onnx={onnx_p}",
        f"--saveEngine={eng_p}",
        "--noTF32",
        "--skipInference",
        f"--builderOptimizationLevel={int(builder_opt_level)}",
        "--profilingVerbosity=detailed",
        f"--exportLayerInfo={layer_info_path}",
    ]
    if timing_cache_path is not None:
        Path(timing_cache_path).parent.mkdir(parents=True, exist_ok=True)
        cmd.append(f"--timingCacheFile={timing_cache_path}")

    cache_existed = timing_cache_path is not None and Path(timing_cache_path).is_file()

    if mode == "fp32":
        pass
    elif mode == "fp16":
        cmd.append("--fp16")
    elif mode == "fp16_mixed":
        cmd.append("--fp16")
        spec = ",".join(f"{name}:fp32" for name in cleaned_layers)
        cmd.append("--precisionConstraints=obey")
        cmd.append(f"--layerPrecisions={spec}")

    # Hard guard: --noTF32 MUST always be present for fp32, fp16, and fp16_mixed builds.
    if "--noTF32" not in cmd:
        raise RuntimeError("Internal error: --noTF32 missing from trtexec command")
    if mode == "fp16_mixed" and (
        "--precisionConstraints=obey" not in cmd or not any(tok.startswith("--layerPrecisions=") for tok in cmd)
    ):
        raise RuntimeError("Internal error: fp16_mixed missing precision constraints")

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout_s,
    )
    build_s = time.perf_counter() - t0
    log_path.write_text(proc.stdout or "", encoding="utf-8")

    meta: dict[str, Any] = {
        "mode": mode,
        "command": cmd,
        "exit_code": int(proc.returncode),
        "build_time_s": round(build_s, 3),
        "onnx_path": str(onnx_p),
        "onnx_sha256": sha256_file(onnx_p),
        "engine_path": str(eng_p),
        "timing_cache_path": str(timing_cache_path) if timing_cache_path else None,
        "timing_cache_existed_before": cache_existed,
        "protected_fp32_layers": cleaned_layers,
        "layer_info_path": str(layer_info_path),
        "build_log_path": str(log_path),
        "no_tf32": True,
    }

    if proc.returncode == 0 and eng_p.is_file():
        meta["status"] = "BUILT"
        meta["engine_size_bytes"] = int(eng_p.stat().st_size)
        meta["engine_sha256"] = sha256_file(eng_p)
        if layer_info_path.is_file():
            meta["layer_summary"] = inspect_trt_layer_info(
                layer_info_path,
                requested_mode=mode,
                protected_fp32_layers=cleaned_layers,
                command=cmd,
            )
    else:
        meta["status"] = "BUILD_FAILED"
        meta["engine_size_bytes"] = None
        meta["engine_sha256"] = None

    atomic_write_json(bdir / "build_meta.json", meta)
    return meta


class TrtEngineRunner:
    """TensorRT 10.3 Python API runner binding PyTorch CUDA tensors via set_tensor_address."""

    def __init__(self, engine_path: Path | str, *, expected_sha256: str | None = None) -> None:
        import tensorrt as trt  # type: ignore

        p = Path(engine_path)
        actual_sha = sha256_file(p)
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise ValueError(f"TRT engine SHA mismatch: expected {expected_sha256}, got {actual_sha}")
        self.engine_path = p
        self.engine_sha256 = actual_sha
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(p.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TRT engine: {p}")
        raw_ctx_bytes = getattr(
            self.engine,
            "device_memory_size_v2",
            getattr(self.engine, "device_memory_size", None),
        )
        if callable(raw_ctx_bytes):
            raw_ctx_bytes = raw_ctx_bytes()
        self.trt_context_requested_bytes: int | None = (
            int(raw_ctx_bytes)
            if isinstance(raw_ctx_bytes, (int, float)) and not isinstance(raw_ctx_bytes, bool)
            else None
        )
        self.context = self.engine.create_execution_context()
        self.input_names: list[str] = []
        self.output_names: list[str] = []
        self.tensor_shapes: dict[str, tuple[int, ...]] = {}
        self.tensor_dtypes: dict[str, torch.dtype] = {}

        dtype_map = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT32: torch.int32,
            trt.DataType.INT64: torch.int64,
        }
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            shape = tuple(int(d) for d in self.engine.get_tensor_shape(name))
            dt = dtype_map[self.engine.get_tensor_dtype(name)]
            self.tensor_shapes[name] = shape
            self.tensor_dtypes[name] = dt
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        # Preallocate persistent GPU output buffers (B=1 fixed)
        self.output_buffers: dict[str, torch.Tensor] = {
            name: torch.empty(self.tensor_shapes[name], dtype=self.tensor_dtypes[name], device="cuda")
            for name in self.output_names
        }
        for name, buf in self.output_buffers.items():
            self.context.set_tensor_address(name, int(buf.data_ptr()))

    def execute_on_stream(
        self,
        cuda_inputs: dict[str, torch.Tensor],
        stream: torch.cuda.Stream | None = None,
    ) -> dict[str, torch.Tensor]:
        if stream is None:
            stream = torch.cuda.current_stream()
        for name in self.input_names:
            t = cuda_inputs[name]
            if not t.is_cuda or not t.is_contiguous():
                raise ValueError(f"TRT input {name!r} must be contiguous CUDA tensor")
            self.context.set_tensor_address(name, int(t.data_ptr()))
        ok = self.context.execute_async_v3(stream_handle=int(stream.cuda_stream))
        if not ok:
            raise RuntimeError(f"TRT execute_async_v3 failed for {self.engine_path}")
        return self.output_buffers
