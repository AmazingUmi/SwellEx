"""Dual-stream complex residual regressor with audio-inspired regularization (`audio_FilterMixNet`).

This project architecture keeps the inference backbone and parameter count of
`ComplexFreqResNet` (`make_split_complex_stream` + global magnitude average pooling +
2-layer scalar regressor) while introducing three zero-parameter training-time
regularizers adapted from audio spectrogram representation learning to channel-split
complex vertical line array `(depth, freq)` and `(lag, freq)` representations:
1. Phase-Preserving Complex FilterAugment (adapted from Nam et al., ICASSP 2022):
   multiplies both real and imaginary channels across array elements and streams by a
   shared smooth piecewise-linear positive frequency gain envelope `g(f) > 0`,
   perturbing broadband source spectral tilt without altering inter-element complex
   phase differences at each frequency bin.
2. Phase-Preserving Complex Freq-MixStyle (adapted from Kim et al. / Schmid et al.,
   DCASE 2021-2023): mixes sub-band log-magnitude mean and standard deviation across
   training batch instances in the full-frequency-resolution early encoder stage and
   rescales complex channels by a bounded positive gain, preserving complex argument
   and fine within-subband modal interference structure.
3. Manifold C-Mixup (adapted from Yao et al., NeurIPS 2022): interpolates pooled
   latent representations and normalized range targets between within-batch samples
   weighted by a Gaussian physical-range kernel (`sigma = 0.18 km`) and gated by range
   proximity so isolated distant samples decay smoothly toward unmixed self-targets.

These mechanisms are project adaptations rather than verbatim waveform/Mel-spectrogram
reproductions; improved cross-track generalization and calibration remain empirical
hypotheses to be evaluated under held-out validation/test protocols.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F_nn

from .configs import RbdAudioFilterMixNetConfig, ScmAudioFilterMixNetConfig
from .heads import (
    RbdDualStreamStem,
    ScmDualStreamStem,
    complex_cat,
    make_split_complex_stream,
)


class AudioFilterMixNet(nn.Module):
    """Dual-stream complex regressor regularized by FilterAugment, Freq-MixStyle and C-Mixup."""

    DATASET_INPUT_NORM: bool = False
    filter_aug_prob: float = 0.80
    filter_aug_max_db_log: float = 0.45
    filter_aug_max_knots: int = 5
    mixstyle_prob: float = 0.50
    mixstyle_alpha: float = 0.30
    mixstyle_num_subbands: int = 4
    mixstyle_log_clamp: float = 1.50
    cmixup_sigma_km: float = 0.18
    cmixup_prox_tau_km: float = 0.30
    cmixup_beta_alpha: float = 0.50
    lambda_cmixup: float = 0.35

    def __init__(self, config: RbdAudioFilterMixNetConfig | ScmAudioFilterMixNetConfig) -> None:
        super().__init__()
        c = config.base_channels
        if isinstance(c, bool) or not isinstance(c, int) or c < 1:
            raise ValueError(f"base_channels must be a positive integer, got {c!r}.")
        dropout = config.dropout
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
        self.input_freq_bins = int(f_bins)

        if hasattr(config, "input_elements"):
            self.stem: RbdDualStreamStem | ScmDualStreamStem = RbdDualStreamStem(config.input_elements)
            self.expected_rows = int(config.input_elements)
        elif hasattr(config, "input_pairs"):
            self.stem = ScmDualStreamStem(config.input_pairs)
            self.expected_rows = int(config.input_pairs)
        else:
            raise ValueError("AudioFilterMixNet config must declare input_elements or input_pairs.")

        self.depth_early, self.depth_late = make_split_complex_stream(self.stem.depth_in_channels, c)
        self.lag_early, self.lag_late = make_split_complex_stream(self.stem.lag_in_channels, c)

        c4 = 4 * c
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.regressor = nn.Sequential(
            nn.Linear(c4, c4),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(c4, 1),
        )

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 4 or x.shape[1] != 2:
            raise ValueError(f"Expected 4D complex input [B, 2, rows, F], got shape {tuple(x.shape)}.")
        if x.shape[2] != self.expected_rows or x.shape[3] != self.input_freq_bins:
            raise ValueError(
                f"Expected input spatial-frequency shape ({self.expected_rows}, {self.input_freq_bins}), "
                f"got ({x.shape[2]}, {x.shape[3]})."
            )

    def _apply_complex_filter_augment(
        self,
        x_depth: torch.Tensor,
        x_lag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scale both streams by a shared positive piecewise-linear frequency gain envelope."""
        b, _, _, f = x_depth.shape
        if not self.training or f < 2:
            return x_depth, x_lag

        k_knots = min(self.filter_aug_max_knots, f)
        knots = torch.empty(
            (b, 1, k_knots),
            device=x_depth.device,
            dtype=x_depth.dtype,
        ).uniform_(-self.filter_aug_max_db_log, self.filter_aug_max_db_log)
        knots = knots - knots.mean(dim=-1, keepdim=True)
        log_g = F_nn.interpolate(knots, size=f, mode="linear", align_corners=True)
        log_g = log_g - log_g.mean(dim=-1, keepdim=True)

        active = (
            torch.rand((b, 1, 1), device=x_depth.device, dtype=x_depth.dtype) < self.filter_aug_prob
        ).to(dtype=x_depth.dtype)
        gain = torch.exp(log_g * active).unsqueeze(2)
        return x_depth * gain, x_lag * gain

    def _mixstyle_single_stream(
        self,
        z: torch.Tensor,
        perm: torch.Tensor,
        lam: torch.Tensor,
    ) -> torch.Tensor:
        """Apply sub-band log-magnitude MixStyle with bounded positive complex rescaling."""
        zr, zi = z.chunk(2, dim=1)
        f_dim = zr.shape[-1]
        log_mag = 0.5 * torch.log(zr.square() + zi.square() + 1.0e-8)

        num_sub = min(self.mixstyle_num_subbands, f_dim)
        mixed_subbands: list[torch.Tensor] = []
        for sub in torch.tensor_split(log_mag, num_sub, dim=-1):
            mu = sub.mean(dim=(2, 3), keepdim=True)
            sig = torch.sqrt(sub.var(dim=(2, 3), unbiased=False, keepdim=True) + 1.0e-6)
            mu_perm = mu.index_select(0, perm).detach()
            sig_perm = sig.index_select(0, perm).detach()
            mu_mix = lam * mu + (1.0 - lam) * mu_perm
            sig_mix = lam * sig + (1.0 - lam) * sig_perm
            mixed_subbands.append(((sub - mu) / sig) * sig_mix + mu_mix)

        log_mag_mix = torch.cat(mixed_subbands, dim=-1)
        delta = (log_mag_mix - log_mag).clamp(-self.mixstyle_log_clamp, self.mixstyle_log_clamp)
        scale = torch.exp(delta)
        return torch.cat([zr * scale, zi * scale], dim=1)

    def _apply_complex_freq_mixstyle(
        self,
        z_depth: torch.Tensor,
        z_lag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Synchronize sub-band log-magnitude MixStyle across early depth and lag streams."""
        b = int(z_depth.shape[0])
        if not self.training or b < 2:
            return z_depth, z_lag

        perm = torch.randperm(b, device=z_depth.device)
        beta_dist = torch.distributions.Beta(self.mixstyle_alpha, self.mixstyle_alpha)
        lam_raw = beta_dist.sample((b, 1, 1, 1)).to(device=z_depth.device, dtype=z_depth.dtype)
        active = (
            torch.rand((b, 1, 1, 1), device=z_depth.device, dtype=z_depth.dtype) < self.mixstyle_prob
        ).to(dtype=z_depth.dtype)
        lam = 1.0 - active * (1.0 - lam_raw)
        return (
            self._mixstyle_single_stream(z_depth, perm, lam),
            self._mixstyle_single_stream(z_lag, perm, lam),
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input(x)
        x_depth, x_lag = self.stem(x)
        x_depth, x_lag = self._apply_complex_filter_augment(x_depth, x_lag)

        z_d_early = self.depth_early(x_depth)
        z_l_early = self.lag_early(x_lag)
        z_d_early, z_l_early = self._apply_complex_freq_mixstyle(z_d_early, z_l_early)

        z_d_late = self.depth_late(z_d_early)
        z_l_late = self.lag_late(z_l_early)
        z = complex_cat([z_d_late, z_l_late])
        zr, zi = z.chunk(2, dim=1)
        mag = torch.sqrt(zr.square() + zi.square() + 1.0e-8)
        return self.pool(mag).flatten(start_dim=1)

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h = self._encode(x)
        pred_norm = self.regressor(h)
        return pred_norm, {"h": h, "pred_norm": pred_norm}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pred_norm, _ = self.forward_with_aux(x)
        return pred_norm

    def auxiliary_loss(
        self,
        aux: dict[str, torch.Tensor],
        y_norm: torch.Tensor,
        y_km: torch.Tensor,
    ) -> torch.Tensor:
        pred_norm = aux["pred_norm"]
        h = aux["h"]
        b = int(h.shape[0])
        if not self.training or b < 2:
            return pred_norm.sum() * 0.0

        y_km_col = y_km.detach().reshape(b, 1).to(dtype=h.dtype)
        y_norm_col = y_norm.detach().reshape(b, 1).to(dtype=h.dtype)
        dist_km = torch.abs(y_km_col - y_km_col.transpose(0, 1))
        eye_mask = torch.eye(b, dtype=torch.bool, device=h.device)

        kernel_logits = (-0.5 * (dist_km / self.cmixup_sigma_km).square()).masked_fill(
            eye_mask,
            float("-inf"),
        )
        affinity = F_nn.softmax(kernel_logits, dim=-1).masked_fill(eye_mask, 0.0)
        partner_idx = torch.multinomial(affinity, num_samples=1).squeeze(-1)

        row_idx = torch.arange(b, device=h.device)
        pair_dist = dist_km[row_idx, partner_idx].unsqueeze(-1)
        prox = torch.exp(-pair_dist / self.cmixup_prox_tau_km)

        beta_dist = torch.distributions.Beta(self.cmixup_beta_alpha, self.cmixup_beta_alpha)
        u = beta_dist.sample((b, 1)).to(device=h.device, dtype=h.dtype)
        lam = 1.0 - 0.5 * u * prox

        h_mix = lam * h + (1.0 - lam) * h.index_select(0, partner_idx)
        y_mix_norm = lam * y_norm_col + (1.0 - lam) * y_norm_col.index_select(0, partner_idx)
        pred_mix_norm = self.regressor(h_mix)
        return self.lambda_cmixup * F_nn.smooth_l1_loss(pred_mix_norm, y_mix_norm, beta=0.5)
