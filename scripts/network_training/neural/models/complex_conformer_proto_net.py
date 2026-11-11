"""Waveguide-striation and global-memory prototype-kernel regressor (`complex_ConformerProtoNet`).

This project-designed architecture unifies full-density waveguide-striation
representation learning with episodic non-parametric prototype-kernel regression;
it is not a reproduction of any single external paper:
1. Shared physical dual-stream stem (`ScmDualStreamStem` / `RbdDualStreamStem`),
   training-time phase-preserving FilterAugment + Frequency-MixStyle, and a
   4-stage `ComplexBatchNorm2d` multi-scale complex residual backbone
   (`make_compact_complex_stream`) with dual `Avg+Max` magnitude pooling that
   preserves inter-sample cylindrical-spreading amplitude cues (`1/sqrt(r)`).
2. Stage-0 waveguide-striation Conformer branch (`use_striation_branch`):
   extracts centered/detrended log-magnitude oscillations and cross-frequency
   conjugate inner products (`delta in {1, 2}`) directly from the full-resolution
   lag-frequency stream, summarizes them via a 1-layer Macaron Conformer block
   (`conv_kernel=7`), fuses via a coherence-conditioned gate, and applies a
   bucket-free continuous prototype probe (`gamma_aux = 16.0`, weight `0.04`).
3. Coherence-damped, `LayerNorm`-free modal contrast calibration
   (`use_contrast_calibration`): tracks training-set coefficient of variation
   `running_cv` via no-grad EMA and applies coherence-protected contrast gain in
   evaluation prior to a `LayerNorm`-free projection (`modal_proj`) so contrast
   gain is never algebraically canceled.
4. Memory-augmented global Rank-N-Contrast and intra-step momentum prototype
   synchronization (`use_memory_rnc`): refreshes seen training-partition slots
   in-step (`0.50` EMA) alongside deterministic epoch-end EMA calibration
   (`0.75` retention) and computes global ordinal `RnC` (`tau_rnc = 0.25`,
   weight `0.20`) across live batch embeddings plus out-of-batch support memory.
5. Coherence-gated multi-scale prototype kernel attention and first-order
   local-linear tangent extrapolation (`use_multiscale_tangent`): synthesizes
   4 learnable inverse-temperature scales (`[4, 10, 20, 40]` init) and mitigates
   convex-hull boundary shrinkage via `<beta, z - z_ctx> / sqrt(d_model) + 0.15 * b0`.

Physical component names describe architectural motivations rather than certified
environmental invariance; isolated causal claims require single-factor ablations
via the four orthogonal boolean switches.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .configs import RbdComplexConformerProtoNetConfig, ScmComplexConformerProtoNetConfig
from .heads import (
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


class _StriationConformerBlock(nn.Module):
    """Position-encoding-free Macaron-FFN + MHSA + GroupNorm depthwise-separable Conv1d block."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        ffn_dim: int = 11,
        conv_kernel: int = 7,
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


class ComplexConformerProtoNet(nn.Module):
    """Route-symmetric waveguide-striation Conformer + global-memory prototype-kernel regressor (`[batch, 1]`)."""

    DATASET_INPUT_NORM: bool = False
    num_heads: int = 4
    rnc_temp: float = 0.25
    rnc_weight: float = 0.20
    nw_anchor_weight: float = 0.20
    aux_striation_weight: float = 0.04
    aux_gamma: float = 16.0
    tangent_bound: float = 0.75
    tangent_intercept_scale: float = 0.15
    fallback_residual_bound: float = 0.60
    episodic_drop_prob: float = 0.25
    min_episodic_support: int = 16
    ema_prev_weight: float = 0.75
    intrastep_prev_weight: float = 0.50
    contrast_momentum: float = 0.05
    contrast_exponent: float = 0.70
    contrast_min_gain: float = 0.75
    contrast_max_gain: float = 1.65
    eta_damping: float = 0.35
    min_log_scale: float = math.log(2.0)
    max_log_scale: float = math.log(60.0)

    def __init__(
        self,
        config: RbdComplexConformerProtoNetConfig | ScmComplexConformerProtoNetConfig,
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
            "use_striation_branch",
            "use_contrast_calibration",
            "use_memory_rnc",
            "use_multiscale_tangent",
        ):
            flag_val = getattr(config, flag_name, None)
            if type(flag_val) is not bool:
                raise ValueError(f"{flag_name} must be a bool, got {flag_val!r}.")

        self.use_striation_branch: bool = config.use_striation_branch
        self.use_contrast_calibration: bool = config.use_contrast_calibration
        self.use_memory_rnc: bool = config.use_memory_rnc
        self.use_multiscale_tangent: bool = config.use_multiscale_tangent

        has_elements = hasattr(config, "input_elements")
        has_pairs = hasattr(config, "input_pairs")
        if has_elements == has_pairs:
            raise ValueError(
                "ComplexConformerProtoNet config must declare exactly one of input_elements or input_pairs."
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
        d_model = max(4, ((4 * c + 3) // 4) * 4)
        self.d_model: int = d_model
        self.modal_dim: int = 8 * c
        modal_hidden = 6 * c

        self.filter_mix = _PhasePreservingFilterMix()
        self.depth_backbone = make_compact_complex_stream(self.stem.depth_in_channels, c)
        self.lag_backbone = make_compact_complex_stream(self.stem.lag_in_channels, c)
        self.modal_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.modal_max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.modal_proj = nn.Sequential(
            nn.Linear(self.modal_dim, modal_hidden),
            nn.SiLU(),
            nn.Linear(modal_hidden, d_model),
        )

        self.register_buffer("running_cv", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("contrast_ready", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("eta_weight", torch.tensor([0.5, 2.5, 3.0], dtype=torch.float32))
        self.register_buffer("eta_bias", torch.tensor(-2.2, dtype=torch.float32))

        if self.use_striation_branch:
            ffn_dim = max(4, (11 * c) // 16)
            attn_hidden = max(4, c)
            conformer_drop = min(0.1, dropout_val)
            self.seq_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(14, d_model, bias=False),
                nn.LayerNorm(d_model),
            )
            self.conformer: _StriationConformerBlock | None = _StriationConformerBlock(
                d_model=d_model,
                num_heads=self.num_heads,
                ffn_dim=ffn_dim,
                conv_kernel=7,
                dropout=conformer_drop,
            )
            self.attn_pool: nn.Sequential | None = nn.Sequential(
                nn.Linear(d_model, attn_hidden),
                nn.Tanh(),
                nn.Linear(attn_hidden, 1),
            )
            self.str_proj: nn.Linear | None = nn.Linear(d_model, d_model, bias=False)
            self.aux_proj: nn.Linear | None = nn.Linear(d_model, d_model, bias=False)
            with torch.no_grad():
                self.aux_proj.weight.copy_(self.str_proj.weight)
            self.alpha_gate: nn.Linear | None = nn.Linear(3, d_model)
            nn.init.constant_(self.alpha_gate.bias, -1.0)
        else:
            self.seq_proj = None
            self.conformer = None
            self.attn_pool = None
            self.str_proj = None
            self.aux_proj = None
            self.alpha_gate = None

        if self.use_multiscale_tangent:
            self.log_scales: nn.Parameter | None = nn.Parameter(
                torch.log(torch.tensor([4.0, 10.0, 20.0, 40.0], dtype=torch.float32))
            )
            self.scale_gate: nn.Linear | None = nn.Linear(d_model + 3, 4)
            self.tangent_net: nn.Sequential | None = nn.Sequential(
                nn.Linear(2 * d_model + 5, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model + 1),
            )
            self.logit_scale: nn.Parameter | None = None
            self.fallback_residual_head: nn.Sequential | None = None
        else:
            self.log_scales = None
            self.scale_gate = None
            self.tangent_net = None
            self.logit_scale = nn.Parameter(torch.tensor(math.log(16.0), dtype=torch.float32))
            self.fallback_residual_head = nn.Sequential(
                nn.LayerNorm(2 * d_model),
                nn.Linear(2 * d_model, d_model),
                nn.SiLU(),
                nn.Dropout(dropout_val),
                nn.Linear(d_model, 1),
            )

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
            raise ValueError("ComplexConformerProtoNet requires at least 2 finite training labels.")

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
                "ComplexConformerProtoNet requires one unique nonnegative sample id per training label."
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
            "embeds": torch.zeros((n, self.d_model), dtype=torch.float32),
            "valid": torch.zeros(n, dtype=torch.bool),
            "pending_sum": torch.zeros((n, self.d_model), dtype=torch.float32),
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
            "ComplexConformerProtoNet input must be a Tensor or Mapping containing 'features'."
        )

    def _positions(self, sample_ids: torch.Tensor, batch_size: int) -> torch.Tensor:
        state = self._support_state
        if state is None:
            raise ValueError(
                "ComplexConformerProtoNet support state is missing; configure training or restore checkpoint."
            )
        if (
            sample_ids.dtype == torch.bool
            or sample_ids.is_floating_point()
            or sample_ids.is_complex()
        ):
            raise ValueError("ComplexConformerProtoNet sample_id must be integer tensor.")
        ids_cpu = sample_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        if ids_cpu.numel() != batch_size:
            raise ValueError(
                f"ComplexConformerProtoNet sample_id length {ids_cpu.numel()} != batch size {batch_size}."
            )
        pos = torch.searchsorted(state["ids"], ids_cpu)
        in_bounds = pos < state["ids"].numel()
        if not bool(in_bounds.all()) or not bool((state["ids"][pos] == ids_cpu).all()):
            raise ValueError(
                "ComplexConformerProtoNet training batch contains sample ids outside the training partition."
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
                coh_r = (lr_sub[:, :, 1:] * lr_sub[:, :, :-1] + li_sub[:, :, 1:] * li_sub[:, :, :-1]).sum(dim=1)
                coh_i = (li_sub[:, :, 1:] * lr_sub[:, :, :-1] - lr_sub[:, :, 1:] * li_sub[:, :, :-1]).sum(dim=1)
                num = torch.sqrt(coh_r.square() + coh_i.square() + 1.0e-12)
                den = torch.sqrt(lp[:, 1:] * lp[:, :-1] + 1.0e-12) + 1.0e-8
                freq_coh = (num / den).clamp(0.0, 1.0).mean(dim=-1, keepdim=True)
            else:
                freq_coh = x_lag.new_zeros((b, 1))

            return torch.cat([log_energy, spatial_coh, freq_coh], dim=-1).detach()

    def _encode_striation(self, x_lag: torch.Tensor) -> torch.Tensor:
        sr, si = x_lag.chunk(2, dim=1)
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
        assert (
            self.seq_proj is not None
            and self.conformer is not None
            and self.attn_pool is not None
        )
        seq = self.conformer(self.seq_proj(spec_seq))
        weights = torch.softmax(self.attn_pool(seq), dim=1)
        return 0.5 * ((weights * seq).sum(dim=1) + seq.mean(dim=1))

    def _encode_features(
        self,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if (
            features.ndim != 4
            or features.shape[0] < 1
            or tuple(features.shape[1:]) != (2, self.expected_rows, self.input_freq_bins)
        ):
            raise ValueError(
                f"ComplexConformerProtoNet expected input [B, 2, {self.expected_rows}, "
                f"{self.input_freq_bins}], got {tuple(features.shape)}."
            )
        x_depth, x_lag = self.stem(features)
        if self.training:
            x_depth, x_lag = self.filter_mix(x_depth, x_lag)
        c_ind = self._coherence_indicators(x_lag)

        z_complex = complex_cat([self.depth_backbone(x_depth), self.lag_backbone(x_lag)])
        zr, zi = z_complex.chunk(2, dim=1)
        mag = torch.sqrt(zr.square() + zi.square() + 1.0e-8)
        h_modal_raw = torch.cat(
            [
                self.modal_avg_pool(mag).flatten(start_dim=1),
                self.modal_max_pool(mag).flatten(start_dim=1),
            ],
            dim=-1,
        )

        if not self.use_contrast_calibration:
            h_modal = h_modal_raw
        elif self.training:
            with torch.no_grad():
                mu_tr = h_modal_raw.mean(dim=-1)
                std_tr = torch.sqrt(h_modal_raw.var(dim=-1, correction=0) + 1.0e-12)
                v_tr = std_tr / (mu_tr + 1.0e-5)
                self.running_cv.lerp_(v_tr.mean().to(dtype=self.running_cv.dtype), self.contrast_momentum)
                self.contrast_ready.fill_(True)
            h_modal = h_modal_raw
        elif bool(self.contrast_ready):
            mu_h = h_modal_raw.mean(dim=-1, keepdim=True)
            std_h = torch.sqrt(h_modal_raw.var(dim=-1, correction=0, keepdim=True) + 1.0e-12)
            v_cur = std_h / (mu_h + 1.0e-5)
            eta_logit = (
                torch.matmul(
                    c_ind.to(dtype=h_modal_raw.dtype),
                    self.eta_weight.to(dtype=h_modal_raw.dtype).unsqueeze(-1),
                )
                + self.eta_bias.to(dtype=h_modal_raw.dtype)
            )
            eta = 1.0 - self.eta_damping * torch.sigmoid(eta_logit)
            v_run = self.running_cv.to(dtype=h_modal_raw.dtype).clamp_min(1.0e-5)
            ratio = (v_run / (v_cur + 1.0e-5)).clamp_min(1.0e-6)
            gain = torch.pow(ratio, self.contrast_exponent * eta).clamp(
                self.contrast_min_gain, self.contrast_max_gain
            )
            h_modal = F.relu(mu_h + gain * (h_modal_raw - mu_h))
        else:
            h_modal = h_modal_raw

        u_modal = self.modal_proj(h_modal)

        if self.use_striation_branch:
            assert self.str_proj is not None and self.alpha_gate is not None
            h_str: torch.Tensor | None = self._encode_striation(x_lag)
            alpha = torch.sigmoid(self.alpha_gate(c_ind.to(dtype=u_modal.dtype)))
            h_fused = u_modal + alpha * self.str_proj(h_str)
        else:
            h_str = None
            h_fused = u_modal

        norm_denom = torch.sqrt(h_fused.square().sum(dim=-1, keepdim=True) + 1.0e-12) + 1.0e-6
        z = h_fused / norm_denom
        return h_fused, z, c_ind, h_str

    def _query_support_readout(
        self,
        h_fused: torch.Tensor,
        z: torch.Tensor,
        c_ind: torch.Tensor,
        s_z: torch.Tensor,
        s_y: torch.Tensor,
        effective_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sim = torch.matmul(z, s_z.transpose(0, 1))

        if self.use_multiscale_tangent:
            assert (
                self.log_scales is not None
                and self.scale_gate is not None
                and self.tangent_net is not None
            )
            scales = self.log_scales.clamp(self.min_log_scale, self.max_log_scale).exp()
            logits_m = scales.view(1, 4, 1) * sim.unsqueeze(1)
            if effective_mask is not None:
                logits_m = logits_m.masked_fill(effective_mask.unsqueeze(1), float("-inf"))
            w_m = torch.softmax(logits_m, dim=-1)
            y_nw_m = torch.matmul(w_m, s_y)
            z_ctx_m = torch.matmul(w_m, s_z)

            pi = torch.softmax(
                self.scale_gate(torch.cat([h_fused, c_ind.to(dtype=h_fused.dtype)], dim=-1)),
                dim=-1,
            )
            y_nw = (pi.unsqueeze(-1) * y_nw_m).sum(dim=1)
            z_ctx = (pi.unsqueeze(-1) * z_ctx_m).sum(dim=1)
            w_bar = (pi.unsqueeze(-1) * w_m).sum(dim=1)

            if effective_mask is not None:
                masked_sim = sim.masked_fill(effective_mask, float("-inf"))
                unmasked_count = (~effective_mask).sum(dim=-1, keepdim=True).to(dtype=w_bar.dtype)
            else:
                masked_sim = sim
                unmasked_count = w_bar.new_full((w_bar.shape[0], 1), float(w_bar.shape[1]))
            max_cos_sim = masked_sim.max(dim=-1, keepdim=True).values
            raw_ent = -(w_bar * torch.log(w_bar.clamp_min(1.0e-8))).sum(dim=-1, keepdim=True)
            ent_denom = torch.log(unmasked_count.clamp_min(2.0))
            norm_ent = torch.where(
                unmasked_count > 1.5,
                (raw_ent / ent_denom).clamp(0.0, 1.0),
                torch.zeros_like(raw_ent),
            )
            q = torch.cat([max_cos_sim, norm_ent], dim=-1)

            tan_in = torch.cat([h_fused, z_ctx, c_ind.to(dtype=h_fused.dtype), q], dim=-1)
            tan_out = self.tangent_net(tan_in)
            beta = tan_out[:, : self.d_model]
            b0 = tan_out[:, self.d_model :]
            delta_tan = self.tangent_bound * torch.tanh(
                (beta * (z - z_ctx)).sum(dim=-1, keepdim=True) / math.sqrt(float(self.d_model))
                + self.tangent_intercept_scale * b0
            )
            return y_nw + delta_tan, y_nw

        assert self.logit_scale is not None and self.fallback_residual_head is not None
        scale = self.logit_scale.clamp(self.min_log_scale, self.max_log_scale).exp()
        logits = scale * sim
        if effective_mask is not None:
            logits = logits.masked_fill(effective_mask, float("-inf"))
        weights = torch.softmax(logits, dim=-1)
        y_nw = torch.matmul(weights, s_y)
        z_ctx = torch.matmul(weights, s_z)
        delta_fallback = self.fallback_residual_bound * torch.tanh(
            self.fallback_residual_head(torch.cat([h_fused, z - z_ctx], dim=-1))
        )
        return y_nw + delta_fallback, y_nw

    def _query_striation_probe(
        self,
        h_str: torch.Tensor,
        s_z_detached: torch.Tensor,
        s_y: torch.Tensor,
        effective_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        assert self.aux_proj is not None
        z_str = F.normalize(self.aux_proj(h_str), p=2.0, dim=-1, eps=1.0e-6)
        aux_logits = self.aux_gamma * torch.matmul(z_str, s_z_detached.transpose(0, 1))
        if effective_mask is not None:
            aux_logits = aux_logits.masked_fill(effective_mask, float("-inf"))
        aux_weights = torch.softmax(aux_logits, dim=-1)
        return torch.matmul(aux_weights, s_y)

    def forward_with_aux(
        self,
        x: torch.Tensor | Mapping[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not bool(self.target_configured) or self._support_state is None:
            raise ValueError(
                "ComplexConformerProtoNet support memory is unconfigured; "
                "call configure_training() or restore a trained checkpoint."
            )
        features, sample_id = self._unpack_input(x)
        h_fused, z, c_ind, h_str = self._encode_features(features)
        state = self._support_state

        if self.training:
            if sample_id is None:
                raise ValueError(
                    "ComplexConformerProtoNet training requires a Mapping input with 'sample_id'."
                )
            b = features.shape[0]
            pos = self._positions(sample_id, b)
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
                mem_count = int(mem_indices.numel())
                if mem_count > 0:
                    min_keep = min(mem_count, max(1, self.min_episodic_support - b))
                    target_keep = int(round((1.0 - self.episodic_drop_prob) * float(mem_count)))
                    keep_count = min(mem_count, max(min_keep, target_keep))
                    if keep_count < mem_count:
                        perm = torch.randperm(mem_count)[:keep_count]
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

            pred_norm, y_nw = self._query_support_readout(
                h_fused, z, c_ind, s_z, s_y, effective_mask
            )
            aux: dict[str, torch.Tensor] = {
                "pred_norm": pred_norm,
                "y_nw": y_nw,
                "z": z,
                "pos": pos,
            }
            if self.use_striation_branch and h_str is not None:
                aux["y_aux_nw"] = self._query_striation_probe(
                    h_str, s_z.detach(), s_y, effective_mask
                )
            return pred_norm, aux

        valid_mask = state["valid"]
        if not bool(valid_mask.any()):
            raise ValueError(
                "ComplexConformerProtoNet has no synchronized support prototypes; "
                "complete at least one training epoch and on_epoch_end() before evaluation."
            )
        mem_z = state["embeds"][valid_mask].to(dtype=z.dtype, device=z.device)
        mem_y = state["y_norm"][valid_mask].to(dtype=z.dtype, device=z.device)
        pred_norm, y_nw = self._query_support_readout(h_fused, z, c_ind, mem_z, mem_y, None)
        eval_aux: dict[str, torch.Tensor] = {
            "pred_norm": pred_norm,
            "y_nw": y_nw,
            "z": z,
        }
        if self.use_striation_branch and h_str is not None:
            eval_aux["y_aux_nw"] = self._query_striation_probe(h_str, mem_z, mem_y, None)
        return pred_norm, eval_aux

    def forward(self, x: torch.Tensor | Mapping[str, Any]) -> torch.Tensor:
        return self.forward_with_aux(x)[0]

    def _compute_rnc_loss(
        self,
        z: torch.Tensor,
        y_batch_norm: torch.Tensor,
        pos: torch.Tensor,
        state: Mapping[str, Any],
    ) -> torch.Tensor:
        b = z.shape[0]
        if self.use_memory_rnc and bool(state["valid"].any()):
            isin_batch = torch.zeros(state["ids"].numel(), dtype=torch.bool)
            isin_batch[pos] = True
            mem_mask = state["valid"] & (~isin_batch)
            if bool(mem_mask.any()):
                z_mem_detached = state["embeds"][mem_mask].to(dtype=z.dtype, device=z.device)
                y_mem_norm = state["y_norm"][mem_mask].to(dtype=z.dtype, device=z.device)
                z_all = torch.cat([z, z_mem_detached], dim=0)
                y_all = torch.cat([y_batch_norm, y_mem_norm], dim=0)
            else:
                z_all = z
                y_all = y_batch_norm
        else:
            z_all = z
            y_all = y_batch_norm

        n_ref = z_all.shape[0]
        if n_ref < 3 or b < 1:
            return z.sum() * 0.0

        y_anchor = y_batch_norm.detach().reshape(b, 1)
        y_ref = y_all.detach().reshape(1, n_ref)
        dist = (y_anchor - y_ref).abs()
        sim = torch.matmul(z, z_all.transpose(0, 1)) / self.rnc_temp

        self_mask = torch.zeros((b, n_ref), dtype=torch.bool, device=z.device)
        arange_b = torch.arange(b, device=z.device)
        self_mask[arange_b, arange_b] = True
        not_self = ~self_mask

        denom_mask = (dist.unsqueeze(1) >= dist.unsqueeze(2) - 1.0e-6) & not_self.unsqueeze(1)
        log_denom = torch.logsumexp(
            sim.unsqueeze(1).masked_fill(~denom_mask, float("-inf")),
            dim=-1,
        )
        return (log_denom - sim).masked_fill(self_mask, 0.0).sum() / float(b * (n_ref - 1))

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

        loss = F.smooth_l1_loss(pred_km, y_km_col, beta=0.5) + self.nw_anchor_weight * F.smooth_l1_loss(
            y_nw_km, y_km_col, beta=0.5
        )
        if self.use_striation_branch:
            y_aux_km = aux["y_aux_nw"] * std_km + mean_km
            loss = loss + self.aux_striation_weight * F.smooth_l1_loss(
                y_aux_km, y_km_col, beta=0.5
            )

        if self.training:
            state = self._support_state
            if state is None or "pos" not in aux:
                raise ValueError(
                    "ComplexConformerProtoNet training loss rejected batch outside the training partition."
                )
            pos = aux["pos"]
            expected_km = state["y_km"][pos].to(dtype=y_km_col.dtype, device=y_km_col.device)
            if not torch.allclose(expected_km, y_km_col, rtol=1.0e-4, atol=1.0e-5):
                raise ValueError("ComplexConformerProtoNet sample IDs do not match training labels.")

            y_batch_norm = state["y_norm"][pos].to(dtype=z.dtype, device=z.device)
            rnc_loss = self._compute_rnc_loss(z, y_batch_norm, pos, state)
            loss = loss + self.rnc_weight * rnc_loss

            with torch.no_grad():
                z_detached = F.normalize(z.detach(), p=2.0, dim=-1, eps=1.0e-6).to(
                    device="cpu", dtype=torch.float32
                )
                state["pending_sum"].index_add_(0, pos, z_detached)
                state["pending_count"].index_add_(0, pos, torch.ones_like(pos, dtype=torch.long))
                if self.use_memory_rnc:
                    prev = state["embeds"][pos]
                    was_valid = state["valid"][pos].unsqueeze(1)
                    blended = F.normalize(
                        self.intrastep_prev_weight * prev
                        + (1.0 - self.intrastep_prev_weight) * z_detached,
                        p=2.0,
                        dim=-1,
                        eps=1.0e-6,
                    )
                    state["embeds"][pos] = torch.where(was_valid, blended, z_detached)
                    state["valid"][pos] = True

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
                eps=1.0e-6,
            )
            prev_embeds = state["embeds"][seen]
            was_valid = state["valid"][seen].unsqueeze(1)
            blended = F.normalize(
                self.ema_prev_weight * prev_embeds + (1.0 - self.ema_prev_weight) * avg,
                p=2.0,
                dim=-1,
                eps=1.0e-6,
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
            raise ValueError("Unsupported ComplexConformerProtoNet extra-state checkpoint.")
        raw_support = state["support_state"]
        if raw_support is None:
            self._support_state = None
            return
        if not isinstance(raw_support, Mapping):
            raise ValueError("Invalid ComplexConformerProtoNet support_state payload.")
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
            raise ValueError(f"ComplexConformerProtoNet support_state missing keys: {missing}.")

        ids = raw_support["ids"].detach().to(device="cpu", dtype=torch.long).clone().reshape(-1)
        n = ids.numel()
        if n < 2 or bool((ids < 0).any()) or not bool((ids[1:] > ids[:-1]).all()):
            raise ValueError(
                "ComplexConformerProtoNet support_state ids must be strictly increasing nonnegative integers (N >= 2)."
            )
        y_km = raw_support["y_km"].detach().to(device="cpu", dtype=torch.float32).clone().reshape(n, 1)
        y_norm = raw_support["y_norm"].detach().to(device="cpu", dtype=torch.float32).clone().reshape(n, 1)
        embeds = raw_support["embeds"].detach().to(device="cpu", dtype=torch.float32).clone()
        valid = raw_support["valid"].detach().to(device="cpu", dtype=torch.bool).clone().reshape(n)
        pending_sum = raw_support["pending_sum"].detach().to(device="cpu", dtype=torch.float32).clone()
        pending_count = raw_support["pending_count"].detach().to(device="cpu", dtype=torch.long).clone().reshape(n)

        if embeds.shape != (n, self.d_model) or pending_sum.shape != (n, self.d_model):
            raise ValueError("ComplexConformerProtoNet support_state embedding shape mismatch.")
        if not (
            bool(torch.isfinite(y_km).all())
            and bool(torch.isfinite(y_norm).all())
            and bool(torch.isfinite(embeds).all())
            and bool(torch.isfinite(pending_sum).all())
        ):
            raise ValueError("ComplexConformerProtoNet support_state contains nonfinite values.")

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
