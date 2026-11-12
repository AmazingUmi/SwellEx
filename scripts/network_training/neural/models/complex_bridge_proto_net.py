"""Bridge-anchored multi-component prototype-kernel and hybrid LD regressor (`complex_BridgeProtoNet`).

This project-designed architecture extends the `Bridge A` baseline
(`audio_ProtoKernelNet` with `use_bc_backbone=False`) with four orthogonal,
individually switchable mechanisms:
1. Clean-Support Prototype Refresh and Radial Log-Pressure Kernel
   (`use_radial_clean`): refreshes training support memory from unaugmented
   complex streams without mutating normalization running statistics, while
   preserving standardized log-pressure radial coordinates `e_i` for a bounded
   radial kernel penalty and local energy-delta residual compensation.
2. Coherence-Protected Power-Law Contrast Calibration and Stage-1 Striation
   Product Kernel (`use_striation_product`): applies evaluation-time power-law
   contrast calibration `(h / mu)^g_i` that resists `LayerNorm` algebraic
   cancellation, paired with a 1-layer Stage-1 dual-stream `StriationConformer`
   branch combined as an orthogonal log-space product kernel.
3. Support-Density and Kernel-Confidence Gated Hybrid `Proto + LD` Readout
   (`use_hybrid_ld_readout`): blends the prototype-kernel prediction with a
   64-anchor Gaussian label distribution (`LD`) head weighted by a training-only
   support-density prior `rho_sup` (`1.0` at full density, `0.0` at `<= 85`
   training windows) and kernel matching confidence, with `rho_sup` gradient
   scaling to prevent sparse-bucket trunk distortion.
4. Tail-Batch-Robust Complex Batch Renormalization (`use_batch_renorm`):
   replaces `ComplexBatchNorm2d` in the 4-stage complex residual streams with
   zero-extra-parameter `_ComplexBatchRenorm2d` (`(r_max, d_max)` warmup).

When all four switches are `False`, the architecture, parameter count
(`120,834` SCM / `120,594` RBD), forward pass, loss, and epoch-end EMA (`0.30`)
reduce to `Bridge A`. Physical component names reflect design motivations rather
than certified environmental invariance; causal attribution requires single-factor
ablations via the four boolean switches.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .configs import RbdComplexBridgeProtoNetConfig, ScmComplexBridgeProtoNetConfig
from .heads import (
    ComplexBatchNorm2d,
    ComplexConv2d,
    ComplexModReLU,
    GaussianLabelDistributionHead,
    RbdDualStreamStem,
    ScmDualStreamStem,
    complex_cat,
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


class _RealBatchRenorm2d(nn.Module):
    """Zero-extra-parameter 2D Batch Renormalization (`Ioffe 2017`) with warmup."""

    def __init__(
        self,
        channels: int,
        eps: float = 1.0e-5,
        momentum: float = 0.1,
        warmup_steps: int = 200,
    ) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}.")
        self.channels = int(channels)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.warmup_steps = max(1, int(warmup_steps))
        self.weight = nn.Parameter(torch.ones(self.channels))
        self.bias = nn.Parameter(torch.zeros(self.channels))
        self.register_buffer("running_mean", torch.zeros(self.channels, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(self.channels, dtype=torch.float32))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))
        self.freeze_stats: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.view(1, -1, 1, 1)
        b = self.bias.view(1, -1, 1, 1)
        run_mean = self.running_mean.to(dtype=x.dtype, device=x.device)
        run_var = self.running_var.to(dtype=x.dtype, device=x.device)

        if not self.training or x.shape[0] < 2:
            x_hat = (x - run_mean.view(1, -1, 1, 1)) / torch.sqrt(
                run_var.view(1, -1, 1, 1) + self.eps
            )
            return x_hat * w + b

        mu_b = x.mean(dim=(0, 2, 3))
        var_b = x.var(dim=(0, 2, 3), correction=0)
        sigma_b = torch.sqrt(var_b + self.eps)

        alpha = min(1.0, float(self.num_batches_tracked.item()) / float(self.warmup_steps))
        r_max = 1.0 + 0.5 * alpha
        d_max = 0.5 * alpha
        sigma_ema = torch.sqrt(run_var + self.eps)

        r = (sigma_b.detach() / sigma_ema).clamp(1.0 / r_max, r_max)
        d = ((mu_b.detach() - run_mean) / sigma_ema).clamp(-d_max, d_max)
        x_hat = (
            (x - mu_b.view(1, -1, 1, 1)) / sigma_b.view(1, -1, 1, 1)
        ) * r.view(1, -1, 1, 1) + d.view(1, -1, 1, 1)

        if not self.freeze_stats:
            with torch.no_grad():
                elems_per_channel = x.numel() // self.channels
                var_unbiased = (
                    x.var(dim=(0, 2, 3), correction=1) if elems_per_channel > 1 else var_b
                )
                self.running_mean.lerp_(
                    mu_b.detach().to(dtype=self.running_mean.dtype), self.momentum
                )
                self.running_var.lerp_(
                    var_unbiased.detach().to(dtype=self.running_var.dtype), self.momentum
                )
                self.num_batches_tracked.add_(1)

        return x_hat * w + b


class _ComplexBatchRenorm2d(nn.Module):
    """Apply `_RealBatchRenorm2d` independently to real and imaginary channels."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.real = _RealBatchRenorm2d(channels)
        self.imag = _RealBatchRenorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr, xi = x.chunk(2, dim=1)
        return torch.cat([self.real(xr), self.imag(xi)], dim=1)


class _BridgeComplexResBlock(nn.Module):
    """Multi-scale complex residual block (`3x3` + `1x5` + `1x1` shortcut) with switchable BatchRenorm."""

    inv_sqrt3: float = 1.0 / math.sqrt(3.0)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int],
        use_batch_renorm: bool = True,
    ) -> None:
        super().__init__()
        norm_cls = _ComplexBatchRenorm2d if use_batch_renorm else ComplexBatchNorm2d
        self.local_branch = nn.Sequential(
            ComplexConv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            norm_cls(out_channels),
        )
        self.freq_branch = nn.Sequential(
            ComplexConv2d(
                in_channels,
                out_channels,
                kernel_size=(1, 5),
                stride=stride,
                padding=(0, 2),
                bias=False,
            ),
            norm_cls(out_channels),
        )
        if stride != (1, 1) or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                ComplexConv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                norm_cls(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.act = ComplexModReLU(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        merged = (self.local_branch(x) + self.freq_branch(x) + self.shortcut(x)) * self.inv_sqrt3
        return self.act(merged)


def _make_bridge_complex_stream(
    in_channels: int,
    base_channels: int,
    use_batch_renorm: bool,
) -> nn.Sequential:
    h1 = max(1, base_channels // 2)
    h2 = base_channels
    h3 = 2 * base_channels
    return nn.Sequential(
        _BridgeComplexResBlock(in_channels, h1, stride=(1, 1), use_batch_renorm=use_batch_renorm),
        _BridgeComplexResBlock(h1, h2, stride=(2, 2), use_batch_renorm=use_batch_renorm),
        _BridgeComplexResBlock(h2, h3, stride=(2, 2), use_batch_renorm=use_batch_renorm),
        _BridgeComplexResBlock(h3, h3, stride=(1, 2), use_batch_renorm=use_batch_renorm),
    )


class _StriationConformerBlock(nn.Module):
    """Position-encoding-free Macaron-FFN + MHSA + GroupNorm depthwise-separable Conv1d block."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        ffn_dim: int = 64,
        conv_kernel: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model < num_heads or d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be a positive multiple of num_heads={num_heads}.")
        if conv_kernel < 1 or conv_kernel % 2 == 0:
            raise ValueError(f"conv_kernel must be a positive odd integer, got {conv_kernel}.")

        self.ffn1_norm = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, ffn_dim, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model, bias=False),
            nn.Dropout(dropout),
        )

        self.mhsa_norm = nn.LayerNorm(d_model)
        self.mhsa = nn.MultiheadAttention(
            d_model,
            num_heads=num_heads,
            dropout=dropout,
            bias=False,
            batch_first=True,
        )
        self.attn_drop = nn.Dropout(dropout)

        self.conv_norm = nn.LayerNorm(d_model)
        self.conv_pw_in = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)
        self.conv_dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2,
            groups=d_model,
            bias=False,
        )
        self.conv_gn = nn.GroupNorm(num_heads, d_model)
        self.conv_act = nn.SiLU()
        self.conv_pw_out = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)
        self.conv_drop = nn.Dropout(dropout)

        self.ffn2_norm = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, ffn_dim, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model, bias=False),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))

        qkv = self.mhsa_norm(x)
        mhsa_out, _ = self.mhsa(qkv, qkv, qkv, need_weights=False)
        x = x + self.attn_drop(mhsa_out)

        conv_x = self.conv_norm(x).transpose(1, 2)
        conv_x = self.conv_pw_in(conv_x)
        conv_x = self.conv_act(self.conv_gn(self.conv_dw(conv_x)))
        conv_x = self.conv_drop(self.conv_pw_out(conv_x)).transpose(1, 2)
        x = x + conv_x

        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        return self.final_norm(x)


class ComplexBridgeProtoNet(nn.Module):
    """Route-symmetric Bridge-A prototype-kernel + striation product + hybrid LD regressor (`[batch, 1]`)."""

    DATASET_INPUT_NORM: bool = False
    num_heads: int = 4
    proj_dim: int = 64
    rnc_temp: float = 0.20
    rnc_weight: float = 0.15
    nw_anchor_weight: float = 0.25
    str_nw_weight: float = 0.04
    str_rnc_weight: float = 0.05
    ld_kl_weight: float = 0.12
    ld_l1_weight: float = 0.10
    ld_max_gate: float = 0.70
    residual_bound: float = 0.60
    memory_subsample_ratio: float = 0.75
    ema_prev_weight_base: float = 0.30
    ema_prev_weight_clean: float = 0.50
    radial_momentum: float = 0.05
    contrast_momentum: float = 0.05
    contrast_exponent: float = 0.65
    contrast_min_gain: float = 0.80
    contrast_max_gain: float = 1.45
    eta_damping: float = 0.40
    min_log_scale: float = math.log(2.0)
    max_log_scale: float = math.log(50.0)
    min_str_log_scale: float = math.log(2.0)
    max_str_log_scale: float = math.log(40.0)

    def __init__(
        self,
        config: RbdComplexBridgeProtoNetConfig | ScmComplexBridgeProtoNetConfig,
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
            "use_radial_clean",
            "use_striation_product",
            "use_hybrid_ld_readout",
            "use_batch_renorm",
        ):
            flag_val = getattr(config, flag_name, None)
            if type(flag_val) is not bool:
                raise ValueError(f"{flag_name} must be a bool, got {flag_val!r}.")

        self.use_radial_clean: bool = config.use_radial_clean
        self.use_striation_product: bool = config.use_striation_product
        self.use_hybrid_ld_readout: bool = config.use_hybrid_ld_readout
        self.use_batch_renorm: bool = config.use_batch_renorm

        has_elements = hasattr(config, "input_elements")
        has_pairs = hasattr(config, "input_pairs")
        if has_elements == has_pairs:
            raise ValueError(
                "ComplexBridgeProtoNet config must declare exactly one of input_elements or input_pairs."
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
        c_early = 2 * max(1, c // 2)
        d_str = max(4, ((3 * c + 3) // 4) * 4)
        self.feat_dim: int = feat_dim
        self.c_early: int = c_early
        self.d_str: int = d_str

        self.filter_mix = _PhasePreservingFilterMix()
        self.depth_backbone = _make_bridge_complex_stream(
            self.stem.depth_in_channels, c, self.use_batch_renorm
        )
        self.lag_backbone = _make_bridge_complex_stream(
            self.stem.lag_in_channels, c, self.use_batch_renorm
        )
        self.modal_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.embed_proj = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, self.proj_dim),
            nn.SiLU(),
            nn.Linear(self.proj_dim, self.proj_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))

        res_in_dim = feat_dim + self.proj_dim + (1 if self.use_radial_clean else 0)
        self.residual_head = nn.Sequential(
            nn.LayerNorm(res_in_dim),
            nn.Linear(res_in_dim, feat_dim),
            nn.SiLU(),
            nn.Dropout(dropout_val),
            nn.Linear(feat_dim, 1),
        )

        if self.use_radial_clean:
            self.radial_gate: nn.Linear | None = nn.Linear(3, 1)
            nn.init.zeros_(self.radial_gate.weight)
            nn.init.constant_(self.radial_gate.bias, -1.5)
        else:
            self.radial_gate = None

        if self.use_striation_product:
            ffn_dim = max(8, 4 * c)
            attn_hidden = max(4, c)
            conformer_drop = min(0.1, dropout_val)
            self.seq_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(7 * c_early, d_str, bias=False),
                nn.LayerNorm(d_str),
            )
            self.conformer: _StriationConformerBlock | None = _StriationConformerBlock(
                d_model=d_str,
                num_heads=self.num_heads,
                ffn_dim=ffn_dim,
                conv_kernel=5,
                dropout=conformer_drop,
            )
            self.attn_pool: nn.Sequential | None = nn.Sequential(
                nn.Linear(d_str, attn_hidden),
                nn.Tanh(),
                nn.Linear(attn_hidden, 1),
            )
            self.str_proj: nn.Linear | None = nn.Linear(d_str, d_str)
            self.psi_gate: nn.Linear | None = nn.Linear(3, 1)
            nn.init.zeros_(self.psi_gate.weight)
            nn.init.constant_(self.psi_gate.bias, -0.5)
            self.logit_str_scale: nn.Parameter | None = nn.Parameter(
                torch.tensor(math.log(10.0), dtype=torch.float32)
            )
        else:
            self.seq_proj = None
            self.conformer = None
            self.attn_pool = None
            self.str_proj = None
            self.psi_gate = None
            self.logit_str_scale = None

        if self.use_hybrid_ld_readout:
            ld_in_dim = feat_dim + (d_str if self.use_striation_product else 0)
            self.ld_feat_norm: nn.LayerNorm | None = nn.LayerNorm(ld_in_dim)
            self.ld_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(ld_in_dim, feat_dim),
                nn.SiLU(),
                nn.Dropout(dropout_val),
            )
            self.ld_head: GaussianLabelDistributionHead | None = GaussianLabelDistributionHead(
                feat_dim,
                num_anchors=64,
                anchor_min=-2.2,
                anchor_max=2.2,
                sigma=0.12,
            )
            self.ld_gate: nn.Linear | None = nn.Linear(5, 1)
            nn.init.zeros_(self.ld_gate.weight)
            nn.init.constant_(self.ld_gate.bias, -0.5)
        else:
            self.ld_feat_norm = None
            self.ld_mlp = None
            self.ld_head = None
            self.ld_gate = None

        self.register_buffer("running_u_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("running_u_std", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("radial_ready", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("running_cv", torch.tensor(0.60, dtype=torch.float32))
        self.register_buffer("contrast_ready", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("eta_weight", torch.tensor([0.5, 2.5, 3.0], dtype=torch.float32))
        self.register_buffer("eta_bias", torch.tensor(-2.2, dtype=torch.float32))
        self.register_buffer("rho_sup", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("target_mean_km", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("target_std_km", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("target_configured", torch.tensor(False, dtype=torch.bool))
        self._support_state: dict[str, Any] | None = None

    @staticmethod
    def _compute_rho_sup(n_train: int) -> float:
        raw = math.log(max(int(n_train), 1) / 85.0) / math.log(480.0 / 85.0)
        return max(0.0, min(1.0, raw))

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
            raise ValueError("ComplexBridgeProtoNet requires at least 2 finite training labels.")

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
                "ComplexBridgeProtoNet requires one unique nonnegative sample id per training label."
            )

        order = torch.argsort(ids)
        ids = ids[order].contiguous()
        mean_f = float(y_mean)
        std_f = float(y_std)
        y_km = y[order].reshape(-1, 1).contiguous()
        y_norm = ((y_km - mean_f) / std_f).to(dtype=torch.float32).contiguous()
        n = int(ids.numel())

        self._support_state = {
            "ids": ids,
            "y_km": y_km,
            "y_norm": y_norm,
            "embeds": torch.zeros((n, self.proj_dim), dtype=torch.float32),
            "radial_e": torch.zeros((n, 1), dtype=torch.float32),
            "str_embeds": torch.zeros((n, self.d_str), dtype=torch.float32),
            "valid": torch.zeros(n, dtype=torch.bool),
            "pending_sum": torch.zeros((n, self.proj_dim), dtype=torch.float32),
            "pending_e_sum": torch.zeros((n, 1), dtype=torch.float32),
            "pending_str_sum": torch.zeros((n, self.d_str), dtype=torch.float32),
            "pending_count": torch.zeros(n, dtype=torch.long),
            "epochs_updated": 0,
        }
        self.rho_sup.fill_(self._compute_rho_sup(n))
        self.target_mean_km.fill_(mean_f)
        self.target_std_km.fill_(std_f)
        self.target_configured.fill_(True)

    @contextmanager
    def _preserve_norm_stats(self) -> Iterator[None]:
        """Freeze and restore all `_RealBatchRenorm2d` and `BatchNorm2d` running stats during clean pass."""
        renorm_saved: list[
            tuple[_RealBatchRenorm2d, bool, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []
        bn_saved: list[tuple[nn.BatchNorm2d, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for m in self.modules():
            if isinstance(m, _RealBatchRenorm2d):
                renorm_saved.append(
                    (
                        m,
                        m.freeze_stats,
                        m.running_mean.detach().clone(),
                        m.running_var.detach().clone(),
                        m.num_batches_tracked.detach().clone(),
                    )
                )
                m.freeze_stats = True
            elif isinstance(m, nn.BatchNorm2d):
                assert (
                    m.running_mean is not None
                    and m.running_var is not None
                    and m.num_batches_tracked is not None
                )
                bn_saved.append(
                    (
                        m,
                        m.running_mean.detach().clone(),
                        m.running_var.detach().clone(),
                        m.num_batches_tracked.detach().clone(),
                    )
                )
        try:
            yield
        finally:
            with torch.no_grad():
                for m, prev_freeze, rm, rv, nbt in renorm_saved:
                    m.freeze_stats = prev_freeze
                    m.running_mean.copy_(rm)
                    m.running_var.copy_(rv)
                    m.num_batches_tracked.copy_(nbt)
                for m, rm, rv, nbt in bn_saved:
                    assert (
                        m.running_mean is not None
                        and m.running_var is not None
                        and m.num_batches_tracked is not None
                    )
                    m.running_mean.copy_(rm)
                    m.running_var.copy_(rv)
                    m.num_batches_tracked.copy_(nbt)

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
            "ComplexBridgeProtoNet input must be a Tensor or Mapping containing 'features'."
        )

    def _positions(self, sample_ids: torch.Tensor, batch_size: int) -> torch.Tensor:
        state = self._support_state
        if state is None:
            raise ValueError(
                "ComplexBridgeProtoNet support state is missing; configure training or restore checkpoint."
            )
        if (
            sample_ids.dtype == torch.bool
            or sample_ids.is_floating_point()
            or sample_ids.is_complex()
        ):
            raise ValueError("ComplexBridgeProtoNet sample_id must be integer tensor.")
        ids_cpu = sample_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        if ids_cpu.numel() != batch_size:
            raise ValueError(
                f"ComplexBridgeProtoNet sample_id length {ids_cpu.numel()} != batch size {batch_size}."
            )
        pos = torch.searchsorted(state["ids"], ids_cpu)
        in_bounds = pos < state["ids"].numel()
        if not bool(in_bounds.all()) or not bool((state["ids"][pos] == ids_cpu).all()):
            raise ValueError(
                "ComplexBridgeProtoNet training batch contains sample ids outside the training partition."
            )
        return pos

    @staticmethod
    def _coherence_indicators(x_lag: torch.Tensor) -> torch.Tensor:
        """Compute detached `[log_energy, spatial_coh, freq_coh]` in `[B, 3]` purely from `x_lag`."""
        with torch.no_grad():
            b, _, e, f = x_lag.shape
            lr = x_lag[:, 0]
            li = x_lag[:, 2]

            mean_power = (lr.square() + li.square()).mean(dim=(1, 2)).unsqueeze(-1)
            log_energy = torch.tanh(0.25 * torch.log(mean_power + 1.0e-6))

            if e > 1:
                mag0 = torch.sqrt(lr[:, :1, :].square() + li[:, :1, :].square() + 1.0e-12)
                mag_lags = torch.sqrt(lr[:, 1:, :].square() + li[:, 1:, :].square() + 1.0e-12)
                spatial_coh = (mag_lags / (mag0 + 1.0e-8)).clamp(0.0, 1.0).mean(dim=(1, 2)).unsqueeze(-1)
            else:
                spatial_coh = x_lag.new_zeros((b, 1))

            if f > 1:
                lr_sub = lr[:, 1:, :] if e > 1 else lr
                li_sub = li[:, 1:, :] if e > 1 else li
                lp = lr_sub.square().sum(dim=1) + li_sub.square().sum(dim=1)
                coh_r = (
                    lr_sub[:, :, 1:] * lr_sub[:, :, :-1] + li_sub[:, :, 1:] * li_sub[:, :, :-1]
                ).sum(dim=1)
                coh_i = (
                    li_sub[:, :, 1:] * lr_sub[:, :, :-1] - lr_sub[:, :, 1:] * li_sub[:, :, :-1]
                ).sum(dim=1)
                num = torch.sqrt(coh_r.square() + coh_i.square() + 1.0e-12)
                den = torch.sqrt(lp[:, 1:] * lp[:, :-1] + 1.0e-12) + 1.0e-8
                freq_coh = (num / den).clamp(0.0, 1.0).mean(dim=-1, keepdim=True)
            else:
                freq_coh = x_lag.new_zeros((b, 1))

            return torch.cat([log_energy, spatial_coh, freq_coh], dim=-1).detach()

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
            smooth_trend = F.avg_pool1d(
                F.pad(mag_mean, (3, 3), mode="replicate"),
                kernel_size=7,
                stride=1,
            )
            mag_osc = mag_mean - smooth_trend
        else:
            mag_osc = mag_mean - mag_mean.mean(dim=-1, keepdim=True)

        power_e = sr.square().sum(dim=2) + si.square().sum(dim=2)
        diff_features: list[torch.Tensor] = []
        for delta in (1, 2):
            if f > delta:
                num_r = (
                    sr[..., delta:] * sr[..., :-delta] + si[..., delta:] * si[..., :-delta]
                ).sum(dim=2)
                num_i = (
                    si[..., delta:] * sr[..., :-delta] - sr[..., delta:] * si[..., :-delta]
                ).sum(dim=2)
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
        assert (
            self.seq_proj is not None
            and self.conformer is not None
            and self.attn_pool is not None
            and self.str_proj is not None
        )
        seq = self.conformer(self.seq_proj(spec_seq))
        weights = torch.softmax(self.attn_pool(seq), dim=1)
        h_str = 0.5 * ((weights * seq).sum(dim=1) + seq.mean(dim=1))
        return F.normalize(self.str_proj(h_str), p=2.0, dim=-1, eps=1.0e-8)

    def _standardize_radial(self, u: torch.Tensor) -> torch.Tensor:
        mu = self.running_u_mean.detach().clone().to(dtype=u.dtype, device=u.device)
        std = self.running_u_std.detach().clone().to(dtype=u.dtype, device=u.device)
        return ((u - mu) / (std + 1.0e-4)).clamp(-4.0, 4.0)

    def _encode_stream_pass(
        self,
        x_depth: torch.Tensor,
        x_lag: torch.Tensor,
        c_ind: torch.Tensor,
        *,
        is_clean_pass: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        z_d0, z_d_final = self._run_stream(self.depth_backbone, x_depth)
        z_l0, z_l_final = self._run_stream(self.lag_backbone, x_lag)

        z_complex = complex_cat([z_d_final, z_l_final])
        zr, zi = z_complex.chunk(2, dim=1)
        mag = torch.sqrt(zr.square() + zi.square() + 1.0e-8)
        h_raw = self.modal_pool(mag).flatten(start_dim=1)
        u = 0.5 * torch.log(h_raw.square().mean(dim=-1, keepdim=True) + 1.0e-8)

        if not self.use_striation_product:
            h_cal = h_raw
            z_str: torch.Tensor | None = None
        else:
            mu_h = h_raw.mean(dim=-1, keepdim=True)
            std_h = torch.sqrt(h_raw.var(dim=-1, correction=0, keepdim=True) + 1.0e-12)
            v_cur = std_h / (mu_h + 1.0e-5)

            if self.training:
                if not is_clean_pass:
                    with torch.no_grad():
                        self.running_cv.lerp_(
                            v_cur.mean().detach().to(dtype=self.running_cv.dtype),
                            self.contrast_momentum,
                        )
                        self.contrast_ready.fill_(True)
                h_cal = h_raw
            elif bool(self.contrast_ready):
                eta_logit = (
                    torch.matmul(
                        c_ind.to(dtype=h_raw.dtype),
                        self.eta_weight.to(dtype=h_raw.dtype).unsqueeze(-1),
                    )
                    + self.eta_bias.to(dtype=h_raw.dtype)
                )
                eta = 1.0 - self.eta_damping * torch.sigmoid(eta_logit)
                v_run = self.running_cv.to(dtype=h_raw.dtype, device=h_raw.device).clamp_min(1.0e-5)
                ratio = (v_run / (v_cur + 1.0e-5)).clamp(0.25, 4.0)
                gain = torch.pow(ratio, self.contrast_exponent * eta).clamp(
                    self.contrast_min_gain, self.contrast_max_gain
                )
                h_cal = mu_h * torch.pow((h_raw + 1.0e-6) / (mu_h + 1.0e-6), gain)
            else:
                h_cal = h_raw

            z_early = complex_cat([z_d0, z_l0])
            z_str = self._encode_striation(z_early)

        z_dir = F.normalize(self.embed_proj(h_cal), p=2.0, dim=-1, eps=1.0e-8)
        return h_cal, z_dir, u, z_str

    def _encode_features(
        self,
        features: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if (
            features.ndim != 4
            or features.shape[0] < 1
            or tuple(features.shape[1:]) != (2, self.expected_rows, self.input_freq_bins)
        ):
            raise ValueError(
                f"ComplexBridgeProtoNet expected input [B, 2, {self.expected_rows}, "
                f"{self.input_freq_bins}], got {tuple(features.shape)}."
            )
        x_depth_raw, x_lag_raw = self.stem(features)
        if self.training:
            x_depth_q, x_lag_q = self.filter_mix(x_depth_raw, x_lag_raw)
        else:
            x_depth_q, x_lag_q = x_depth_raw, x_lag_raw
        c_ind = self._coherence_indicators(x_lag_q)

        if self.use_radial_clean and self.training:
            with torch.no_grad(), self._preserve_norm_stats():
                c_ind_clean = self._coherence_indicators(x_lag_raw)
                _, z_dir_clean, u_clean, z_str_clean = self._encode_stream_pass(
                    x_depth_raw, x_lag_raw, c_ind_clean, is_clean_pass=True
                )
                batch_u_mean = u_clean.mean().to(dtype=self.running_u_mean.dtype)
                if u_clean.numel() > 1:
                    batch_u_std = (
                        torch.sqrt(u_clean.var(correction=0) + 1.0e-6)
                        .to(dtype=self.running_u_std.dtype)
                        .clamp_min(1.0e-3)
                    )
                else:
                    batch_u_std = self.running_u_std.clone()
                if not bool(self.radial_ready):
                    self.running_u_mean.copy_(batch_u_mean)
                    if u_clean.numel() > 1:
                        self.running_u_std.copy_(batch_u_std)
                    self.radial_ready.fill_(True)
                else:
                    self.running_u_mean.lerp_(batch_u_mean, self.radial_momentum)
                    if u_clean.numel() > 1:
                        self.running_u_std.lerp_(batch_u_std, self.radial_momentum)
                e_clean = self._standardize_radial(u_clean).detach()

            h_cal, z_dir, u_q, z_str = self._encode_stream_pass(
                x_depth_q, x_lag_q, c_ind, is_clean_pass=False
            )
            e_q = self._standardize_radial(u_q)
            return (
                h_cal,
                z_dir,
                c_ind,
                e_q,
                z_str,
                z_dir_clean.detach(),
                e_clean,
                z_str_clean.detach() if z_str_clean is not None else None,
            )

        h_cal, z_dir, u_q, z_str = self._encode_stream_pass(
            x_depth_q, x_lag_q, c_ind, is_clean_pass=False
        )

        if not self.use_radial_clean:
            return (
                h_cal,
                z_dir,
                c_ind,
                None,
                z_str,
                z_dir.detach(),
                None,
                z_str.detach() if z_str is not None else None,
            )

        e_q = self._standardize_radial(u_q)
        return (
            h_cal,
            z_dir,
            c_ind,
            e_q,
            z_str,
            z_dir.detach(),
            e_q.detach(),
            z_str.detach() if z_str is not None else None,
        )

    def _query_support_readout(
        self,
        h_cal: torch.Tensor,
        z_dir: torch.Tensor,
        c_ind: torch.Tensor,
        e_q: torch.Tensor | None,
        z_str: torch.Tensor | None,
        s_z: torch.Tensor,
        s_y: torch.Tensor,
        s_e: torch.Tensor | None,
        s_str: torch.Tensor | None,
        effective_mask: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        cos_sim = torch.matmul(z_dir, s_z.transpose(0, 1))
        scale = self.logit_scale.clamp(self.min_log_scale, self.max_log_scale).exp()
        logits = scale * cos_sim

        if self.use_radial_clean:
            assert self.radial_gate is not None and e_q is not None and s_e is not None
            gamma_rad = 2.0 * torch.sigmoid(self.radial_gate(c_ind.to(dtype=z_dir.dtype)))
            sq_diff_e = (e_q - s_e.transpose(0, 1)).square().clamp(max=4.0)
            logits = logits - gamma_rad * sq_diff_e

        if self.use_striation_product:
            assert (
                self.psi_gate is not None
                and self.logit_str_scale is not None
                and z_str is not None
                and s_str is not None
            )
            gamma_str = self.logit_str_scale.clamp(
                self.min_str_log_scale, self.max_str_log_scale
            ).exp()
            psi = torch.sigmoid(self.psi_gate(c_ind.to(dtype=z_dir.dtype)))
            str_sim = torch.matmul(z_str, s_str.transpose(0, 1))
            logits = logits + (psi * gamma_str) * str_sim

            logits_str = gamma_str * str_sim
            if effective_mask is not None:
                logits_str = logits_str.masked_fill(effective_mask, float("-inf"))
            weights_str = torch.softmax(logits_str, dim=-1)
            y_str_nw: torch.Tensor | None = torch.matmul(weights_str, s_y)
        else:
            y_str_nw = None

        if effective_mask is not None:
            logits = logits.masked_fill(effective_mask, float("-inf"))
        weights = torch.softmax(logits, dim=-1)
        y_nw = torch.matmul(weights, s_y)
        z_ctx = torch.matmul(weights, s_z)

        if self.use_radial_clean:
            assert e_q is not None and s_e is not None
            e_ctx = torch.matmul(weights, s_e)
            delta_e = (e_q - e_ctx).clamp(-2.5, 2.5)
            res_in = torch.cat([h_cal, z_dir - z_ctx, delta_e], dim=-1)
        else:
            res_in = torch.cat([h_cal, z_dir - z_ctx], dim=-1)

        delta_norm = self.residual_bound * torch.tanh(self.residual_head(res_in))
        y_proto = y_nw + delta_norm

        if not self.use_hybrid_ld_readout:
            return y_proto, y_nw, y_str_nw, None, None

        assert (
            self.ld_feat_norm is not None
            and self.ld_mlp is not None
            and self.ld_head is not None
            and self.ld_gate is not None
        )
        f_raw = (
            torch.cat([h_cal, z_str], dim=-1)
            if (self.use_striation_product and z_str is not None)
            else h_cal
        )
        rho = self.rho_sup.to(dtype=f_raw.dtype, device=f_raw.device)
        f_scaled = rho * f_raw + (1.0 - rho) * f_raw.detach()
        y_ld_norm, ld_logits = self.ld_head.forward_with_logits(
            self.ld_mlp(self.ld_feat_norm(f_scaled))
        )

        masked_cos = cos_sim.masked_fill(effective_mask, -1.0) if effective_mask is not None else cos_sim
        s_max = masked_cos.max(dim=-1, keepdim=True).values.clamp(-1.0, 1.0).detach()

        if effective_mask is not None:
            m_eff = (~effective_mask).sum(dim=-1, keepdim=True).to(dtype=weights.dtype).clamp_min(2.0)
        else:
            m_eff = weights.new_full((weights.shape[0], 1), max(float(weights.shape[1]), 2.0))
        ent = -(weights * torch.log(weights + 1.0e-8)).sum(dim=-1, keepdim=True)
        h_norm = (ent / torch.log(m_eff)).clamp(0.0, 1.0).detach()

        gate_in = torch.cat([s_max, 1.0 - h_norm, c_ind.to(dtype=f_raw.dtype)], dim=-1)
        w_ld = (self.ld_max_gate * rho) * torch.sigmoid(self.ld_gate(gate_in))
        pred_norm = (1.0 - w_ld) * y_proto + w_ld * y_ld_norm
        return pred_norm, y_nw, y_str_nw, y_ld_norm, ld_logits

    def forward_with_aux(
        self,
        x: torch.Tensor | Mapping[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not bool(self.target_configured) or self._support_state is None:
            raise ValueError(
                "ComplexBridgeProtoNet support memory is unconfigured; "
                "call configure_training() or restore a trained checkpoint."
            )
        features, sample_id = self._unpack_input(x)
        (
            h_cal,
            z_dir,
            c_ind,
            e_q,
            z_str,
            z_sup,
            e_sup,
            z_str_sup,
        ) = self._encode_features(features)
        state = self._support_state

        if self.training:
            if sample_id is None:
                raise ValueError(
                    "ComplexBridgeProtoNet training requires a Mapping input with 'sample_id'."
                )
            b = features.shape[0]
            pos = self._positions(sample_id, b)
            batch_y_norm = state["y_norm"][pos].to(dtype=z_dir.dtype, device=z_dir.device)
            batch_ids = state["ids"][pos].to(device=z_dir.device)

            s_z = z_dir
            s_y = batch_y_norm
            s_ids = batch_ids
            s_e: torch.Tensor | None = e_sup if self.use_radial_clean else None
            s_str: torch.Tensor | None = z_str if self.use_striation_product else None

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
                    mem_z = state["embeds"][mem_indices].to(dtype=z_dir.dtype, device=z_dir.device)
                    mem_y = state["y_norm"][mem_indices].to(dtype=z_dir.dtype, device=z_dir.device)
                    mem_ids = state["ids"][mem_indices].to(device=z_dir.device)
                    s_z = torch.cat([s_z, mem_z], dim=0)
                    s_y = torch.cat([s_y, mem_y], dim=0)
                    s_ids = torch.cat([s_ids, mem_ids], dim=0)
                    if self.use_radial_clean and s_e is not None:
                        mem_e = state["radial_e"][mem_indices].to(
                            dtype=z_dir.dtype, device=z_dir.device
                        )
                        s_e = torch.cat([s_e, mem_e], dim=0)
                    if self.use_striation_product and s_str is not None:
                        mem_str = state["str_embeds"][mem_indices].to(
                            dtype=z_dir.dtype, device=z_dir.device
                        )
                        s_str = torch.cat([s_str, mem_str], dim=0)

            same_id = batch_ids.unsqueeze(1) == s_ids.unsqueeze(0)
            has_other = (~same_id).any(dim=-1, keepdim=True)
            effective_mask = same_id & has_other

            pred_norm, y_nw, y_str_nw, y_ld_norm, ld_logits = self._query_support_readout(
                h_cal,
                z_dir,
                c_ind,
                e_q,
                z_str,
                s_z,
                s_y,
                s_e,
                s_str,
                effective_mask,
            )
            aux: dict[str, torch.Tensor] = {
                "pred_norm": pred_norm,
                "y_nw": y_nw,
                "z": z_dir,
                "z_sup": z_sup,
                "pos": pos,
            }
            if self.use_radial_clean and e_sup is not None:
                aux["e_sup"] = e_sup
            if (
                self.use_striation_product
                and z_str is not None
                and y_str_nw is not None
                and z_str_sup is not None
            ):
                aux["z_str"] = z_str
                aux["y_str_nw"] = y_str_nw
                aux["z_str_sup"] = z_str_sup
            if self.use_hybrid_ld_readout and y_ld_norm is not None and ld_logits is not None:
                aux["y_ld_norm"] = y_ld_norm
                aux["ld_logits"] = ld_logits
            return pred_norm, aux

        valid_mask = state["valid"]
        if not bool(valid_mask.any()):
            raise ValueError(
                "ComplexBridgeProtoNet has no synchronized support prototypes; "
                "complete at least one training epoch and on_epoch_end() before evaluation."
            )
        mem_z = state["embeds"][valid_mask].to(dtype=z_dir.dtype, device=z_dir.device)
        mem_y = state["y_norm"][valid_mask].to(dtype=z_dir.dtype, device=z_dir.device)
        mem_e_eval = (
            state["radial_e"][valid_mask].to(dtype=z_dir.dtype, device=z_dir.device)
            if self.use_radial_clean
            else None
        )
        mem_str_eval = (
            state["str_embeds"][valid_mask].to(dtype=z_dir.dtype, device=z_dir.device)
            if self.use_striation_product
            else None
        )
        pred_norm, y_nw, y_str_nw, y_ld_norm, ld_logits = self._query_support_readout(
            h_cal,
            z_dir,
            c_ind,
            e_q,
            z_str,
            mem_z,
            mem_y,
            mem_e_eval,
            mem_str_eval,
            None,
        )
        eval_aux: dict[str, torch.Tensor] = {
            "pred_norm": pred_norm,
            "y_nw": y_nw,
            "z": z_dir,
        }
        if self.use_striation_product and z_str is not None and y_str_nw is not None:
            eval_aux["z_str"] = z_str
            eval_aux["y_str_nw"] = y_str_nw
        if self.use_hybrid_ld_readout and y_ld_norm is not None and ld_logits is not None:
            eval_aux["y_ld_norm"] = y_ld_norm
            eval_aux["ld_logits"] = ld_logits
        return pred_norm, eval_aux

    def forward(self, x: torch.Tensor | Mapping[str, Any]) -> torch.Tensor:
        return self.forward_with_aux(x)[0]

    @staticmethod
    def _inbatch_rnc_loss(
        z: torch.Tensor,
        y_km_col: torch.Tensor,
        temp: float = 0.20,
    ) -> torch.Tensor:
        b = z.shape[0]
        if b < 3:
            return z.sum() * 0.0
        y_det = y_km_col.detach()
        dist = (y_det - y_det.transpose(0, 1)).abs()
        sim = torch.matmul(z, z.transpose(0, 1)) / temp
        not_self = ~torch.eye(b, dtype=torch.bool, device=z.device)
        denom_mask = (dist.unsqueeze(1) >= dist.unsqueeze(2) - 1.0e-6) & not_self.unsqueeze(1)
        log_denom = torch.logsumexp(
            sim.unsqueeze(1).masked_fill(~denom_mask, float("-inf")),
            dim=-1,
        )
        return (log_denom - sim).masked_fill(~not_self, 0.0).sum() / float(b * (b - 1))

    def compute_loss(
        self,
        aux: Mapping[str, torch.Tensor],
        y_norm: torch.Tensor,
        y_km: torch.Tensor,
    ) -> torch.Tensor:
        pred_norm = aux["pred_norm"]
        y_nw = aux["y_nw"]
        z = aux["z"]

        b = pred_norm.shape[0]
        y_km_col = y_km.reshape(b, 1).to(dtype=pred_norm.dtype, device=pred_norm.device)
        mean_km = self.target_mean_km.to(dtype=pred_norm.dtype, device=pred_norm.device)
        std_km = self.target_std_km.to(dtype=pred_norm.dtype, device=pred_norm.device)
        y_norm_col = (
            y_norm.reshape(b, 1).to(dtype=pred_norm.dtype, device=pred_norm.device)
            if y_norm is not None
            else (y_km_col - mean_km) / std_km
        )

        pred_km = pred_norm * std_km + mean_km
        y_nw_km = y_nw * std_km + mean_km

        loss = F.smooth_l1_loss(pred_km, y_km_col, beta=0.5)
        loss = loss + self.nw_anchor_weight * F.smooth_l1_loss(y_nw_km, y_km_col, beta=0.5)

        if self.training:
            state = self._support_state
            if state is None or "pos" not in aux:
                raise ValueError(
                    "ComplexBridgeProtoNet training loss rejected batch outside the training partition."
                )
            pos = aux["pos"]
            expected_km = state["y_km"][pos].to(dtype=y_km_col.dtype, device=y_km_col.device)
            if not torch.allclose(expected_km, y_km_col, rtol=1.0e-4, atol=1.0e-5):
                raise ValueError("ComplexBridgeProtoNet sample IDs do not match training labels.")

            z_sup = aux.get("z_sup", z.detach())
            z_detached = F.normalize(z_sup.detach(), p=2.0, dim=-1, eps=1.0e-8).to(
                device="cpu", dtype=torch.float32
            )
            state["pending_sum"].index_add_(0, pos, z_detached)
            if self.use_radial_clean and "e_sup" in aux:
                e_detached = aux["e_sup"].detach().to(device="cpu", dtype=torch.float32).reshape(-1, 1)
                state["pending_e_sum"].index_add_(0, pos, e_detached)
            if self.use_striation_product and "z_str_sup" in aux:
                z_str_detached = F.normalize(
                    aux["z_str_sup"].detach(), p=2.0, dim=-1, eps=1.0e-8
                ).to(device="cpu", dtype=torch.float32)
                state["pending_str_sum"].index_add_(0, pos, z_str_detached)
            state["pending_count"].index_add_(0, pos, torch.ones_like(pos, dtype=torch.long))

            if b >= 3:
                loss = loss + self.rnc_weight * self._inbatch_rnc_loss(
                    z, y_km_col, temp=self.rnc_temp
                )

        if self.use_striation_product and "y_str_nw" in aux and "z_str" in aux:
            y_str_nw_km = aux["y_str_nw"] * std_km + mean_km
            loss = loss + self.str_nw_weight * F.smooth_l1_loss(
                y_str_nw_km, y_km_col, beta=0.5
            )
            if self.training and b >= 3:
                loss = loss + self.str_rnc_weight * self._inbatch_rnc_loss(
                    aux["z_str"], y_km_col, temp=self.rnc_temp
                )

        if self.use_hybrid_ld_readout and "y_ld_norm" in aux and "ld_logits" in aux:
            assert self.ld_head is not None
            rho = self.rho_sup.to(dtype=pred_norm.dtype, device=pred_norm.device)
            y_ld_km = aux["y_ld_norm"] * std_km + mean_km
            ld_kl = self.ld_head.kl_loss(aux["ld_logits"], y_norm_col)
            ld_l1 = F.smooth_l1_loss(y_ld_km, y_km_col, beta=0.5)
            loss = loss + rho * (self.ld_kl_weight * ld_kl + self.ld_l1_weight * ld_l1)

        return loss

    @torch.no_grad()
    def on_epoch_end(self) -> dict[str, int]:
        state = self._support_state
        if state is None:
            return {"updated_prototypes": 0, "valid_prototypes": 0, "epochs_updated": 0}

        seen = state["pending_count"] > 0
        if bool(seen.any()):
            ema_prev = (
                self.ema_prev_weight_clean
                if self.use_radial_clean
                else self.ema_prev_weight_base
            )
            count_f = state["pending_count"][seen].unsqueeze(1).to(dtype=torch.float32)
            was_valid = state["valid"][seen].unsqueeze(1)

            avg_z = F.normalize(
                state["pending_sum"][seen] / count_f,
                p=2.0,
                dim=-1,
                eps=1.0e-8,
            )
            prev_embeds = state["embeds"][seen]
            blended_z = F.normalize(
                ema_prev * prev_embeds + (1.0 - ema_prev) * avg_z,
                p=2.0,
                dim=-1,
                eps=1.0e-8,
            )
            state["embeds"][seen] = torch.where(was_valid, blended_z, avg_z)

            if self.use_radial_clean:
                avg_e = (state["pending_e_sum"][seen] / count_f).clamp(-4.0, 4.0)
                prev_e = state["radial_e"][seen]
                blended_e = (ema_prev * prev_e + (1.0 - ema_prev) * avg_e).clamp(-4.0, 4.0)
                state["radial_e"][seen] = torch.where(was_valid, blended_e, avg_e)

            if self.use_striation_product:
                avg_str = F.normalize(
                    state["pending_str_sum"][seen] / count_f,
                    p=2.0,
                    dim=-1,
                    eps=1.0e-8,
                )
                prev_str = state["str_embeds"][seen]
                blended_str = F.normalize(
                    ema_prev * prev_str + (1.0 - ema_prev) * avg_str,
                    p=2.0,
                    dim=-1,
                    eps=1.0e-8,
                )
                state["str_embeds"][seen] = torch.where(was_valid, blended_str, avg_str)

            state["valid"][seen] = True

        state["pending_sum"].zero_()
        state["pending_e_sum"].zero_()
        state["pending_str_sum"].zero_()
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
            raise ValueError("Unsupported ComplexBridgeProtoNet extra-state checkpoint.")
        raw_support = state["support_state"]
        if raw_support is None:
            self._support_state = None
            return
        if not isinstance(raw_support, Mapping):
            raise ValueError("Invalid ComplexBridgeProtoNet support_state payload.")
        required_keys = {
            "ids",
            "y_km",
            "y_norm",
            "embeds",
            "radial_e",
            "str_embeds",
            "valid",
            "pending_sum",
            "pending_e_sum",
            "pending_str_sum",
            "pending_count",
            "epochs_updated",
        }
        if not required_keys.issubset(raw_support.keys()):
            missing = sorted(required_keys - set(raw_support.keys()))
            raise ValueError(f"ComplexBridgeProtoNet support_state missing keys: {missing}.")

        ids = raw_support["ids"].detach().to(device="cpu", dtype=torch.long).clone().reshape(-1)
        n = int(ids.numel())
        if n < 2 or bool((ids < 0).any()) or not bool((ids[1:] > ids[:-1]).all()):
            raise ValueError(
                "ComplexBridgeProtoNet support_state ids must be strictly increasing nonnegative integers (N >= 2)."
            )
        y_km = raw_support["y_km"].detach().to(device="cpu", dtype=torch.float32).clone().reshape(n, 1)
        y_norm = raw_support["y_norm"].detach().to(device="cpu", dtype=torch.float32).clone().reshape(n, 1)
        embeds = raw_support["embeds"].detach().to(device="cpu", dtype=torch.float32).clone()
        radial_e = raw_support["radial_e"].detach().to(device="cpu", dtype=torch.float32).clone().reshape(n, 1)
        str_embeds = raw_support["str_embeds"].detach().to(device="cpu", dtype=torch.float32).clone()
        valid = raw_support["valid"].detach().to(device="cpu", dtype=torch.bool).clone().reshape(n)
        pending_sum = raw_support["pending_sum"].detach().to(device="cpu", dtype=torch.float32).clone()
        pending_e_sum = (
            raw_support["pending_e_sum"].detach().to(device="cpu", dtype=torch.float32).clone().reshape(n, 1)
        )
        pending_str_sum = (
            raw_support["pending_str_sum"].detach().to(device="cpu", dtype=torch.float32).clone()
        )
        pending_count = (
            raw_support["pending_count"].detach().to(device="cpu", dtype=torch.long).clone().reshape(n)
        )

        if (
            embeds.shape != (n, self.proj_dim)
            or pending_sum.shape != (n, self.proj_dim)
            or str_embeds.shape != (n, self.d_str)
            or pending_str_sum.shape != (n, self.d_str)
        ):
            raise ValueError("ComplexBridgeProtoNet support_state embedding shape mismatch.")
        if not (
            bool(torch.isfinite(y_km).all())
            and bool(torch.isfinite(y_norm).all())
            and bool(torch.isfinite(embeds).all())
            and bool(torch.isfinite(radial_e).all())
            and bool(torch.isfinite(str_embeds).all())
            and bool(torch.isfinite(pending_sum).all())
            and bool(torch.isfinite(pending_e_sum).all())
            and bool(torch.isfinite(pending_str_sum).all())
        ):
            raise ValueError("ComplexBridgeProtoNet support_state contains nonfinite values.")

        self._support_state = {
            "ids": ids,
            "y_km": y_km,
            "y_norm": y_norm,
            "embeds": embeds,
            "radial_e": radial_e,
            "str_embeds": str_embeds,
            "valid": valid,
            "pending_sum": pending_sum,
            "pending_e_sum": pending_e_sum,
            "pending_str_sum": pending_str_sum,
            "pending_count": pending_count,
            "epochs_updated": int(raw_support["epochs_updated"]),
        }
