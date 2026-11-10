"""Hybrid audio prototype-kernel regressor (`audio_proto_kernel_net`).

This project-designed small-sample architecture integrates four complementary
mechanisms from audio representation learning and metric/non-parametric
regression; it is not a reproduction of any single external paper:
1. Phase-preserving FilterAugment and Frequency-MixStyle (`use_filter_mix`):
   parameter-free training-time piecewise-linear band gain perturbation and
   log-envelope style mixing via bounded positive real multipliers on dual
   `(depth, freq)` and `(lag, freq)` complex streams, keeping complex phases
   and inter-element spatial phase differences intact.
2. Broadcasted Spectro-Spatial Complex Backbone with SubSpectral GroupNorm
   (`use_bc_backbone`): four lightweight complex stages combining factorized 2D
   aperture-frequency convolutions, `torch.tensor_split(..., min(4, F), dim=-1)`
   subband GroupNorm with unified channel affine (compatible with prime `F=23`
   as well as `F=22, 64`), and multi-dilation 1D depthwise-separable frequency
   convolutions broadcast back onto the 2D wavefield stream, summarized by
   global spectro-spatial magnitude mean and frequency-axis fluctuation std.
   Setting `use_bc_backbone=False` falls back to `make_compact_complex_stream`.
3. Scale-Free Rank-N-Contrast (`RnC`) ordinal representation loss
   (`use_rnc_loss`): aligns L2-normalized embedding cosine similarities with
   pairwise physical range ordering without sensitive distance-kernel bandwidth
   tuning.
4. Differentiable episodic leave-one-out Nadaraya-Watson prototype kernel
   attention with a bounded local residual readout (`use_local_residual`):
   maintains a strictly training-partition support prototype memory synchronized
   at epoch boundaries (`on_epoch_end`) and serialized via `get_extra_state` /
   `set_extra_state`. Evaluation queries only frozen training support prototypes
   and never uses batch peers or holdout sample identifiers.

Because four mechanisms operate jointly under the default configuration, causal
claims about individual components require single-factor ablations via the four
orthogonal boolean switches.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .configs import RbdAudioProtoKernelNetConfig, ScmAudioProtoKernelNetConfig
from .heads import (
    ComplexConv2d,
    ComplexModReLU,
    RbdDualStreamStem,
    ScmDualStreamStem,
    complex_cat,
    make_compact_complex_stream,
)


class _PhasePreservingFilterMix(nn.Module):
    """Parameter-free phase-preserving FilterAugment + Freq-MixStyle on complex streams."""

    db_range: float = 3.5
    max_mix_lam: float = 0.35
    max_delta_log: float = 0.80
    min_gain: float = 0.35
    max_gain: float = 2.85

    @staticmethod
    def _mix_envelope_gain(
        stream: torch.Tensor,
        perm: torch.Tensor,
        lam: torch.Tensor,
    ) -> torch.Tensor:
        sr, si = stream.chunk(2, dim=1)
        log_env = 0.5 * torch.log((sr.square() + si.square()).mean(dim=(1, 2), keepdim=True) + 1.0e-6)
        mu = log_env.mean(dim=-1, keepdim=True)
        sig = torch.sqrt(log_env.var(dim=-1, correction=0, keepdim=True) + 1.0e-6)
        norm_env = (log_env - mu) / sig
        mu_mix = (1.0 - lam) * mu + lam * mu[perm]
        sig_mix = (1.0 - lam) * sig + lam * sig[perm]
        delta_log = (norm_env * sig_mix + mu_mix - log_env).clamp(-0.80, 0.80)
        return torch.exp(delta_log)

    def forward(
        self,
        x_depth: torch.Tensor,
        x_lag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training:
            return x_depth, x_lag
        b, _, _, f_bins = x_depth.shape
        device = x_depth.device
        dtype = x_depth.dtype
        with torch.no_grad():
            if f_bins >= 2:
                n_knots = min(f_bins, 4)
                db_knots = torch.empty((b, 1, n_knots), device=device, dtype=dtype).uniform_(
                    -self.db_range, self.db_range
                )
                db_knots = db_knots - db_knots.mean(dim=-1, keepdim=True)
                db_curve = F.interpolate(
                    db_knots, size=f_bins, mode="linear", align_corners=True
                ).unsqueeze(2)
            else:
                db_curve = torch.empty((b, 1, 1, 1), device=device, dtype=dtype).uniform_(
                    -3.0, 3.0
                )
            fa_gain = torch.exp(db_curve * (math.log(10.0) / 20.0))

            if b >= 2:
                perm = torch.randperm(b, device=device)
                lam = torch.empty((b, 1, 1, 1), device=device, dtype=dtype).uniform_(
                    0.0, self.max_mix_lam
                )
                mix_d = self._mix_envelope_gain(x_depth, perm, lam)
                mix_l = self._mix_envelope_gain(x_lag, perm, lam)
                gain_d = (fa_gain * mix_d).clamp(self.min_gain, self.max_gain)
                gain_l = (fa_gain * mix_l).clamp(self.min_gain, self.max_gain)
            else:
                gain_d = fa_gain.clamp(self.min_gain, self.max_gain)
                gain_l = gain_d

        return x_depth * gain_d, x_lag * gain_l


class _ComplexSubSpectralNorm2d(nn.Module):
    """Subband GroupNorm (`tensor_split(..., min(4, F), dim=-1)`) with unified channel affine."""

    def __init__(self, channels: int, max_subbands: int = 4, eps: float = 1.0e-5) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}.")
        self.channels = channels
        self.max_subbands = max(1, int(max_subbands))
        self.num_groups = math.gcd(channels, 4)
        self.eps = float(eps)
        self.weight_r = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias_r = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.weight_i = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias_i = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def _norm_part(self, part: torch.Tensor, num_subbands: int) -> torch.Tensor:
        b = part.shape[0]
        splits = torch.tensor_split(part, num_subbands, dim=-1)
        normed: list[torch.Tensor] = []
        for sb in splits:
            group_elems = sb.numel() // max(1, b * self.num_groups)
            if group_elems > 1:
                normed.append(F.group_norm(sb.contiguous(), self.num_groups, eps=self.eps))
            else:
                rms = torch.sqrt(sb.square().mean(dim=(1, 2, 3), keepdim=True) + self.eps)
                normed.append(sb / rms)
        return torch.cat(normed, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr, xi = x.chunk(2, dim=1)
        num_subbands = min(self.max_subbands, xr.shape[-1])
        nr = self._norm_part(xr, num_subbands) * self.weight_r + self.bias_r
        ni = self._norm_part(xi, num_subbands) * self.weight_i + self.bias_i
        return torch.cat([nr, ni], dim=1)


class _BroadcastedComplexBlock(nn.Module):
    """2D spectro-spatial complex block + multi-dilation 1D frequency broadcast residual."""

    inv_sqrt3: float = 1.0 / math.sqrt(3.0)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int],
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv2d_spatial = ComplexConv2d(
            in_channels,
            out_channels,
            kernel_size=(3, 1),
            stride=stride,
            padding=(1, 0),
            bias=False,
        )
        self.conv2d_freq_dw = ComplexConv2d(
            out_channels,
            out_channels,
            kernel_size=(1, 3),
            stride=(1, 1),
            padding=(0, 1),
            groups=out_channels,
            bias=False,
        )
        self.norm2d = _ComplexSubSpectralNorm2d(out_channels)
        self.act2d = ComplexModReLU(out_channels)

        ch_1d = 2 * out_channels
        gn_groups_1d = math.gcd(ch_1d, 8)
        self.freq_dw1 = nn.Conv1d(
            ch_1d, ch_1d, kernel_size=3, padding=1, dilation=1, groups=ch_1d, bias=False
        )
        self.freq_dw2 = nn.Conv1d(
            ch_1d, ch_1d, kernel_size=3, padding=2, dilation=2, groups=ch_1d, bias=False
        )
        self.freq_dw3 = nn.Conv1d(
            ch_1d, ch_1d, kernel_size=3, padding=3, dilation=3, groups=ch_1d, bias=False
        )
        self.freq_gn = nn.GroupNorm(gn_groups_1d, ch_1d)
        self.freq_act = nn.SiLU()
        self.freq_pw = nn.Conv1d(ch_1d, ch_1d, kernel_size=1, bias=False)
        self.freq_drop: nn.Module = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if stride != (1, 1) or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                ComplexConv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                _ComplexSubSpectralNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.out_act = ComplexModReLU(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_2d = self.act2d(self.norm2d(self.conv2d_freq_dw(self.conv2d_spatial(x))))
        s_1d = z_2d.mean(dim=2)
        ms_1d = (self.freq_dw1(s_1d) + self.freq_dw2(s_1d) + self.freq_dw3(s_1d)) * self.inv_sqrt3
        b_1d = self.freq_drop(self.freq_pw(self.freq_act(self.freq_gn(ms_1d))))
        merged = (self.shortcut(x) + z_2d + b_1d.unsqueeze(2)) * self.inv_sqrt3
        return self.out_act(merged)


def _make_bc_complex_stream(
    in_channels: int,
    base_channels: int,
    dropout: float,
) -> nn.Sequential:
    h1 = max(1, base_channels // 2)
    h2 = base_channels
    h3 = 2 * base_channels
    return nn.Sequential(
        _BroadcastedComplexBlock(in_channels, h1, stride=(1, 1), dropout=0.0),
        _BroadcastedComplexBlock(h1, h2, stride=(2, 1), dropout=dropout * 0.5),
        _BroadcastedComplexBlock(h2, h3, stride=(2, 2), dropout=dropout),
        _BroadcastedComplexBlock(h3, h3, stride=(1, 1), dropout=dropout),
    )


class AudioProtoKernelNet(nn.Module):
    """Differentiable prototype-kernel regressor with BC-SubSpec complex backbone (`[batch, 1]`)."""

    DATASET_INPUT_NORM: bool = False
    proj_dim: int = 64
    rnc_temp: float = 0.20
    rnc_weight: float = 0.15
    nw_anchor_weight: float = 0.25
    residual_bound: float = 0.60
    memory_subsample_ratio: float = 0.75
    ema_prev_weight: float = 0.30
    min_log_scale: float = math.log(2.0)
    max_log_scale: float = math.log(50.0)

    def __init__(
        self,
        config: RbdAudioProtoKernelNetConfig | ScmAudioProtoKernelNetConfig,
    ) -> None:
        super().__init__()
        c = getattr(config, "base_channels", None)
        if isinstance(c, bool) or not isinstance(c, int) or c < 1:
            raise ValueError(f"base_channels must be a positive integer, got {c!r}.")
        dropout = getattr(config, "dropout", None)
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not math.isfinite(dropout)
            or not (0.0 <= float(dropout) < 1.0)
        ):
            raise ValueError(f"dropout must satisfy 0.0 <= dropout < 1.0, got {dropout!r}.")
        f_bins = getattr(config, "input_freq_bins", None)
        if isinstance(f_bins, bool) or not isinstance(f_bins, int) or f_bins < 1:
            raise ValueError(f"input_freq_bins must be a positive integer, got {f_bins!r}.")
        self.input_freq_bins: int = f_bins

        for flag_name in (
            "use_bc_backbone",
            "use_filter_mix",
            "use_rnc_loss",
            "use_local_residual",
        ):
            flag_val = getattr(config, flag_name, None)
            if type(flag_val) is not bool:
                raise ValueError(f"{flag_name} must be a bool, got {flag_val!r}.")

        self.use_bc_backbone: bool = config.use_bc_backbone
        self.use_filter_mix: bool = config.use_filter_mix
        self.use_rnc_loss: bool = config.use_rnc_loss
        self.use_local_residual: bool = config.use_local_residual

        has_elements = hasattr(config, "input_elements")
        has_pairs = hasattr(config, "input_pairs")
        if has_elements == has_pairs:
            raise ValueError(
                "AudioProtoKernelNet config must declare exactly one of input_elements or input_pairs."
            )
        if has_elements:
            input_elements = getattr(config, "input_elements")
            self.stem: RbdDualStreamStem | ScmDualStreamStem = RbdDualStreamStem(input_elements)
            self.expected_rows: int = input_elements
            self.is_rbd: bool = True
        else:
            input_pairs = getattr(config, "input_pairs")
            self.stem = ScmDualStreamStem(input_pairs)
            self.expected_rows = input_pairs
            self.is_rbd = False

        dropout_val = float(dropout)
        feat_dim = 4 * c
        self.feat_dim: int = feat_dim
        self.filter_mix = _PhasePreservingFilterMix()

        if self.use_bc_backbone:
            self.depth_backbone = _make_bc_complex_stream(
                self.stem.depth_in_channels, c, dropout_val
            )
            self.lag_backbone = _make_bc_complex_stream(
                self.stem.lag_in_channels, c, dropout_val
            )
            self.bc_out_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(2 * feat_dim, feat_dim, bias=False),
                nn.LayerNorm(feat_dim),
                nn.SiLU(),
            )
            self.fallback_pool: nn.AdaptiveAvgPool2d | None = None
        else:
            self.depth_backbone = make_compact_complex_stream(self.stem.depth_in_channels, c)
            self.lag_backbone = make_compact_complex_stream(self.stem.lag_in_channels, c)
            self.bc_out_proj = None
            self.fallback_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.embed_proj = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, self.proj_dim),
            nn.SiLU(),
            nn.Linear(self.proj_dim, self.proj_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))

        if self.use_local_residual:
            self.residual_head: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(feat_dim + self.proj_dim),
                nn.Linear(feat_dim + self.proj_dim, feat_dim),
                nn.SiLU(),
                nn.Dropout(dropout_val),
                nn.Linear(feat_dim, 1),
            )
        else:
            self.residual_head = None

        self.register_buffer("target_mean_km", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("target_std_km", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("target_configured", torch.tensor(False, dtype=torch.bool))
        self._support_state: dict[str, Any] | None = None

    def configure_training(
        self,
        train_labels: Any,
        y_mean: float,
        y_std: float,
        train_indices: Any = None,
    ) -> None:
        if (
            isinstance(y_mean, bool)
            or isinstance(y_std, bool)
            or not isinstance(y_mean, (int, float))
            or not isinstance(y_std, (int, float))
            or not (math.isfinite(float(y_mean)) and math.isfinite(float(y_std)) and float(y_std) > 0.0)
        ):
            raise ValueError("Invalid training-only target normalization.")

        raw_labels = torch.as_tensor(train_labels)
        if raw_labels.dtype == torch.bool or raw_labels.is_complex():
            raise ValueError("train_labels must be real numeric values.")
        y = raw_labels.to(dtype=torch.float32).detach().cpu().reshape(-1)
        if y.numel() < 2 or not bool(torch.isfinite(y).all()):
            raise ValueError("AudioProtoKernelNet requires at least 2 finite training labels.")

        if train_indices is None:
            ids = torch.arange(y.numel(), dtype=torch.long)
        else:
            raw_ids = torch.as_tensor(train_indices)
            if raw_ids.dtype == torch.bool or raw_ids.is_floating_point() or raw_ids.is_complex():
                raise ValueError("train_indices must contain integer sample identifiers.")
            ids = raw_ids.to(dtype=torch.long).detach().cpu().reshape(-1)
        if (
            ids.numel() != y.numel()
            or torch.unique(ids).numel() != ids.numel()
            or bool((ids < 0).any())
        ):
            raise ValueError(
                "AudioProtoKernelNet requires one unique nonnegative sample id per training label."
            )

        order = torch.argsort(ids)
        ids = ids[order].contiguous()
        mean_f = float(y_mean)
        std_f = float(y_std)
        y_km = y[order].reshape(-1, 1).contiguous()
        y_norm = ((y_km - mean_f) / std_f).to(dtype=torch.float32).contiguous()
        n = ids.numel()

        self._support_state = {
            "ids": ids,
            "y_km": y_km,
            "y_norm": y_norm,
            "embeds": torch.zeros((n, self.proj_dim), dtype=torch.float32),
            "valid": torch.zeros(n, dtype=torch.bool),
            "pending_sum": torch.zeros((n, self.proj_dim), dtype=torch.float32),
            "pending_count": torch.zeros(n, dtype=torch.long),
            "epochs_updated": 0,
        }
        self.target_mean_km.fill_(mean_f)
        self.target_std_km.fill_(std_f)
        self.target_configured.fill_(True)

    @staticmethod
    def _unpack_input(
        x: torch.Tensor | Mapping[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(x, torch.Tensor):
            return x, None
        if isinstance(x, Mapping) and "features" in x:
            features = x["features"]
            if not isinstance(features, torch.Tensor):
                raise TypeError("Mapping input 'features' must be a torch.Tensor.")
            sample_id = x.get("sample_id")
            if sample_id is not None and not isinstance(sample_id, torch.Tensor):
                sample_id = torch.as_tensor(sample_id)
            return features, sample_id
        raise TypeError(
            "AudioProtoKernelNet input must be a Tensor or Mapping containing 'features'."
        )

    def _positions(self, sample_ids: torch.Tensor, batch_size: int) -> torch.Tensor:
        state = self._support_state
        if state is None:
            raise ValueError(
                "AudioProtoKernelNet support state is missing; configure training or restore checkpoint."
            )
        if (
            sample_ids.dtype == torch.bool
            or sample_ids.is_floating_point()
            or sample_ids.is_complex()
        ):
            raise ValueError("AudioProtoKernelNet sample_id must be integer tensor.")
        ids_cpu = sample_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        if ids_cpu.numel() != batch_size:
            raise ValueError(
                f"AudioProtoKernelNet sample_id length {ids_cpu.numel()} != batch size {batch_size}."
            )
        pos = torch.searchsorted(state["ids"], ids_cpu)
        in_bounds = pos < state["ids"].numel()
        if not bool(in_bounds.all()) or not bool((state["ids"][pos] == ids_cpu).all()):
            raise ValueError(
                "AudioProtoKernelNet training batch contains sample ids outside the training partition."
            )
        return pos

    def _encode_features(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            features.ndim != 4
            or features.shape[0] < 1
            or tuple(features.shape[1:]) != (2, self.expected_rows, self.input_freq_bins)
        ):
            raise ValueError(
                f"AudioProtoKernelNet expected input [B, 2, {self.expected_rows}, "
                f"{self.input_freq_bins}], got {tuple(features.shape)}."
            )
        x_depth, x_lag = self.stem(features)
        if self.training and self.use_filter_mix:
            x_depth, x_lag = self.filter_mix(x_depth, x_lag)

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

        z = F.normalize(self.embed_proj(h), p=2.0, dim=-1, eps=1.0e-8)
        return h, z

    def _combine_readout(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        z_ctx: torch.Tensor,
        y_nw: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_local_residual:
            return y_nw
        assert self.residual_head is not None
        delta_norm = self.residual_bound * torch.tanh(
            self.residual_head(torch.cat([h, z - z_ctx], dim=-1))
        )
        return y_nw + delta_norm

    def forward_with_aux(
        self,
        x: torch.Tensor | Mapping[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not bool(self.target_configured) or self._support_state is None:
            raise ValueError(
                "AudioProtoKernelNet support memory is unconfigured; "
                "call configure_training() or restore a trained checkpoint."
            )
        features, sample_id = self._unpack_input(x)
        h, z = self._encode_features(features)
        state = self._support_state
        scale = self.logit_scale.clamp(self.min_log_scale, self.max_log_scale).exp()

        if self.training:
            if sample_id is None:
                raise ValueError(
                    "AudioProtoKernelNet training requires a Mapping input with 'sample_id'."
                )
            pos = self._positions(sample_id, features.shape[0])
            batch_y_norm = state["y_norm"][pos].to(dtype=z.dtype, device=z.device)
            batch_ids = state["ids"][pos].to(device=z.device)

            s_z = z
            s_y = batch_y_norm
            s_ids = batch_ids

            if bool(state["valid"].any()):
                isin_batch = torch.zeros(state["ids"].numel(), dtype=torch.bool)
                isin_batch[pos] = True
                mem_mask = state["valid"] & (~isin_batch)
                mem_indices = torch.nonzero(mem_mask, as_tuple=False).reshape(-1)
                if mem_indices.numel() > 0:
                    keep_count = max(
                        1, int(round(self.memory_subsample_ratio * float(mem_indices.numel())))
                    )
                    if keep_count < mem_indices.numel():
                        perm = torch.randperm(mem_indices.numel())[:keep_count]
                        mem_indices = mem_indices[perm]
                    mem_z = state["embeds"][mem_indices].to(dtype=z.dtype, device=z.device)
                    mem_y = state["y_norm"][mem_indices].to(dtype=z.dtype, device=z.device)
                    mem_ids = state["ids"][mem_indices].to(device=z.device)
                    s_z = torch.cat([s_z, mem_z], dim=0)
                    s_y = torch.cat([s_y, mem_y], dim=0)
                    s_ids = torch.cat([s_ids, mem_ids], dim=0)

            same_id = batch_ids.unsqueeze(1) == s_ids.unsqueeze(0)
            has_other = (~same_id).any(dim=-1, keepdim=True)
            effective_mask = same_id & has_other
            logits = (scale * torch.matmul(z, s_z.transpose(0, 1))).masked_fill(
                effective_mask, float("-inf")
            )
            weights = torch.softmax(logits, dim=-1)
            y_nw = torch.matmul(weights, s_y)
            z_ctx = torch.matmul(weights, s_z)
            pred_norm = self._combine_readout(h, z, z_ctx, y_nw)
            return pred_norm, {
                "pred_norm": pred_norm,
                "y_nw": y_nw,
                "z": z,
                "pos": pos,
            }

        valid_mask = state["valid"]
        if not bool(valid_mask.any()):
            raise ValueError(
                "AudioProtoKernelNet has no synchronized support prototypes; "
                "complete at least one training epoch and on_epoch_end() before evaluation."
            )
        mem_z = state["embeds"][valid_mask].to(dtype=z.dtype, device=z.device)
        mem_y = state["y_norm"][valid_mask].to(dtype=z.dtype, device=z.device)
        logits = scale * torch.matmul(z, mem_z.transpose(0, 1))
        weights = torch.softmax(logits, dim=-1)
        y_nw = torch.matmul(weights, mem_y)
        z_ctx = torch.matmul(weights, mem_z)
        pred_norm = self._combine_readout(h, z, z_ctx, y_nw)
        return pred_norm, {
            "pred_norm": pred_norm,
            "y_nw": y_nw,
            "z": z,
        }

    def forward(self, x: torch.Tensor | Mapping[str, Any]) -> torch.Tensor:
        return self.forward_with_aux(x)[0]

    def compute_loss(
        self,
        aux: Mapping[str, torch.Tensor],
        y_norm: torch.Tensor,
        y_km: torch.Tensor,
    ) -> torch.Tensor:
        del y_norm
        pred_norm = aux["pred_norm"]
        y_nw = aux["y_nw"]
        z = aux["z"]

        b = pred_norm.shape[0]
        y_km_col = y_km.reshape(b, 1).to(dtype=pred_norm.dtype, device=pred_norm.device)
        mean_km = self.target_mean_km.to(dtype=pred_norm.dtype, device=pred_norm.device)
        std_km = self.target_std_km.to(dtype=pred_norm.dtype, device=pred_norm.device)

        pred_km = pred_norm * std_km + mean_km
        y_nw_km = y_nw * std_km + mean_km

        loss = F.smooth_l1_loss(pred_km, y_km_col, beta=0.5)
        if self.use_local_residual:
            loss = loss + self.nw_anchor_weight * F.smooth_l1_loss(y_nw_km, y_km_col, beta=0.5)

        if self.training:
            state = self._support_state
            if state is None or "pos" not in aux:
                raise ValueError(
                    "AudioProtoKernelNet training loss rejected batch outside the training partition."
                )
            pos = aux["pos"]
            expected_km = state["y_km"][pos].to(dtype=y_km_col.dtype, device=y_km_col.device)
            if not torch.allclose(expected_km, y_km_col, rtol=1.0e-4, atol=1.0e-5):
                raise ValueError("AudioProtoKernelNet sample IDs do not match training labels.")

            z_detached = F.normalize(z.detach(), p=2.0, dim=-1, eps=1.0e-8).to(
                device="cpu", dtype=torch.float32
            )
            state["pending_sum"].index_add_(0, pos, z_detached)
            state["pending_count"].index_add_(0, pos, torch.ones_like(pos, dtype=torch.long))

            if self.use_rnc_loss and b >= 3:
                y_det = y_km_col.detach()
                dist = (y_det - y_det.transpose(0, 1)).abs()
                sim = torch.matmul(z, z.transpose(0, 1)) / self.rnc_temp
                not_self = ~torch.eye(b, dtype=torch.bool, device=z.device)
                denom_mask = (dist.unsqueeze(1) >= dist.unsqueeze(2) - 1.0e-6) & not_self.unsqueeze(1)
                log_denom = torch.logsumexp(
                    sim.unsqueeze(1).masked_fill(~denom_mask, float("-inf")),
                    dim=-1,
                )
                rnc_loss = (log_denom - sim).masked_fill(~not_self, 0.0).sum() / float(b * (b - 1))
                loss = loss + self.rnc_weight * rnc_loss

        return loss

    @torch.no_grad()
    def on_epoch_end(self) -> dict[str, int]:
        state = self._support_state
        if state is None:
            return {"updated_prototypes": 0, "valid_prototypes": 0, "epochs_updated": 0}

        seen = state["pending_count"] > 0
        if bool(seen.any()):
            avg = F.normalize(
                state["pending_sum"][seen]
                / state["pending_count"][seen].unsqueeze(1).to(dtype=torch.float32),
                p=2.0,
                dim=-1,
                eps=1.0e-8,
            )
            prev_embeds = state["embeds"][seen]
            was_valid = state["valid"][seen].unsqueeze(1)
            blended = F.normalize(
                self.ema_prev_weight * prev_embeds + (1.0 - self.ema_prev_weight) * avg,
                p=2.0,
                dim=-1,
                eps=1.0e-8,
            )
            state["embeds"][seen] = torch.where(was_valid, blended, avg)
            state["valid"][seen] = True

        state["pending_sum"].zero_()
        state["pending_count"].zero_()
        state["epochs_updated"] = int(state["epochs_updated"]) + 1
        return {
            "updated_prototypes": int(seen.sum().item()),
            "valid_prototypes": int(state["valid"].sum().item()),
            "epochs_updated": int(state["epochs_updated"]),
        }

    def get_extra_state(self) -> dict[str, Any]:
        if self._support_state is None:
            return {"version": 1, "support_state": None}
        serialized: dict[str, Any] = {
            key: value.detach().to(device="cpu").clone() if torch.is_tensor(value) else int(value)
            for key, value in self._support_state.items()
        }
        return {"version": 1, "support_state": serialized}

    def set_extra_state(self, state: Any) -> None:
        if (
            not isinstance(state, Mapping)
            or state.get("version") != 1
            or "support_state" not in state
        ):
            raise ValueError("Unsupported AudioProtoKernelNet extra-state checkpoint.")
        raw_support = state["support_state"]
        if raw_support is None:
            self._support_state = None
            return
        if not isinstance(raw_support, Mapping):
            raise ValueError("Invalid AudioProtoKernelNet support_state payload.")
        required_keys = {
            "ids",
            "y_km",
            "y_norm",
            "embeds",
            "valid",
            "pending_sum",
            "pending_count",
            "epochs_updated",
        }
        if not required_keys.issubset(raw_support.keys()):
            missing = sorted(required_keys - set(raw_support.keys()))
            raise ValueError(f"AudioProtoKernelNet support_state missing keys: {missing}.")

        ids = raw_support["ids"].detach().to(device="cpu", dtype=torch.long).clone().reshape(-1)
        n = ids.numel()
        if n < 2 or bool((ids < 0).any()) or not bool((ids[1:] > ids[:-1]).all()):
            raise ValueError(
                "AudioProtoKernelNet support_state ids must be strictly increasing nonnegative integers (N >= 2)."
            )
        y_km = raw_support["y_km"].detach().to(device="cpu", dtype=torch.float32).clone().reshape(n, 1)
        y_norm = raw_support["y_norm"].detach().to(device="cpu", dtype=torch.float32).clone().reshape(n, 1)
        embeds = raw_support["embeds"].detach().to(device="cpu", dtype=torch.float32).clone()
        valid = raw_support["valid"].detach().to(device="cpu", dtype=torch.bool).clone().reshape(n)
        pending_sum = raw_support["pending_sum"].detach().to(device="cpu", dtype=torch.float32).clone()
        pending_count = raw_support["pending_count"].detach().to(device="cpu", dtype=torch.long).clone().reshape(n)

        if embeds.shape != (n, self.proj_dim) or pending_sum.shape != (n, self.proj_dim):
            raise ValueError("AudioProtoKernelNet support_state embedding shape mismatch.")
        if not (
            bool(torch.isfinite(y_km).all())
            and bool(torch.isfinite(y_norm).all())
            and bool(torch.isfinite(embeds).all())
            and bool(torch.isfinite(pending_sum).all())
        ):
            raise ValueError("AudioProtoKernelNet support_state contains nonfinite values.")

        self._support_state = {
            "ids": ids,
            "y_km": y_km,
            "y_norm": y_norm,
            "embeds": embeds,
            "valid": valid,
            "pending_sum": pending_sum,
            "pending_count": pending_count,
            "epochs_updated": int(raw_support["epochs_updated"]),
        }
