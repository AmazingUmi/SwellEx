"""Joint masked complex wavefield completion and range regressor (`audio_SpecMAENet`).

Inspired by Audio-MAE (Huang et al., NeurIPS 2022) and SpecMAE, this project model
jointly learns supervised range regression and masked spatial-frequency complex
wavefield reconstruction strictly on the labeled training split without external
unlabeled pretraining (`DATASET_INPUT_NORM = False`):
1. Clean inference path (`forward` and the primary branch of `forward_with_aux`):
   maps raw complex array inputs onto `(depth, freq)` and `(lag, freq)` streams via
   `RbdDualStreamStem` / `ScmDualStreamStem`, encodes both streams through shared
   stateless sub-spectral broadcasted complex residual stages (`early` + `late`),
   and predicts normalized range from dual global-mean / frequency-std pooling.
2. Training-only masked wavefield completion path (`forward_with_aux` +
   `auxiliary_loss` when `self.training` is `True`): masks ~25%-30% of the `[E, F]`
   grid across both streams using synchronized frequency bands and spatial-aperture
   patches (strictly enforcing `1 <= masked_cells < E * F` whenever `E * F >= 2`),
   substitutes learnable `depth_mask_token` and `lag_mask_token` embeddings, passes
   the occluded wavefields through the shared early-mid complex encoders, bilinearly
   upsamples to `[E, F]`, and decodes per-sample RMS-normalized complex stream
   targets via a lightweight 2-layer `Conv2d + GroupNorm + SiLU` decoder supervised
   only on masked cells (`lambda_mae = 0.20`).

Running-stat-free sub-spectral normalization prevents clean/masked feature-statistic
interference during joint forward passes. Improved small-sample generalization is an
empirical hypothesis to be tested under held-out validation/test splits.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F_nn

from .configs import RbdAudioSpecMaeNetConfig, ScmAudioSpecMaeNetConfig
from .heads import (
    ComplexConv2d,
    ComplexModReLU,
    RbdDualStreamStem,
    ScmDualStreamStem,
    complex_cat,
)


class _SubSpectralNorm2d(nn.Module):
    """Stateless sub-band group standardization with unified complex channel affine."""

    def __init__(
        self,
        channels: int,
        num_subbands: int = 4,
        max_groups: int = 4,
        eps: float = 1.0e-5,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.num_subbands = int(num_subbands)
        self.num_groups = math.gcd(self.channels, int(max_groups))
        self.group_channels = self.channels // self.num_groups
        self.eps = float(eps)

        self.real_weight = nn.Parameter(torch.ones(1, self.channels, 1, 1))
        self.real_bias = nn.Parameter(torch.zeros(1, self.channels, 1, 1))
        self.imag_weight = nn.Parameter(torch.ones(1, self.channels, 1, 1))
        self.imag_bias = nn.Parameter(torch.zeros(1, self.channels, 1, 1))

    def _norm_part(
        self,
        part: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        b, c, e_dim, f_dim = part.shape
        num_sub = min(self.num_subbands, f_dim)
        normed_subbands: list[torch.Tensor] = []
        for sub in torch.tensor_split(part, num_sub, dim=-1):
            f_s = sub.shape[-1]
            grouped = sub.reshape(b, self.num_groups, self.group_channels, e_dim, f_s)
            mean = grouped.mean(dim=(2, 3, 4), keepdim=True)
            var = grouped.var(dim=(2, 3, 4), unbiased=False, keepdim=True)
            normed = (grouped - mean) * torch.rsqrt(var + self.eps)
            normed_subbands.append(normed.reshape(b, c, e_dim, f_s))
        return torch.cat(normed_subbands, dim=-1) * weight + bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr, xi = x.chunk(2, dim=1)
        yr = self._norm_part(xr, self.real_weight, self.real_bias)
        yi = self._norm_part(xi, self.imag_weight, self.imag_bias)
        return torch.cat([yr, yi], dim=1)


class _BroadcastedComplexBlock(nn.Module):
    """Stateless 2D complex conv + 1D multi-dilation frequency gate + complex shortcut."""

    inv_sqrt2: float = 1.0 / math.sqrt(2.0)

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: tuple[int, int],
        num_subbands: int = 4,
    ) -> None:
        super().__init__()
        self.conv2d = nn.Sequential(
            ComplexConv2d(
                in_ch,
                out_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            _SubSpectralNorm2d(out_ch, num_subbands=num_subbands),
            ComplexModReLU(out_ch),
        )

        self.freq_pw_in = nn.Conv1d(2 * out_ch, out_ch, kernel_size=1, bias=False)
        self.freq_dw_local = nn.Conv1d(
            out_ch,
            out_ch,
            kernel_size=5,
            padding=2,
            groups=out_ch,
            bias=False,
        )
        self.freq_dw_dilated = nn.Conv1d(
            out_ch,
            out_ch,
            kernel_size=3,
            dilation=2,
            padding=2,
            groups=out_ch,
            bias=False,
        )
        self.freq_gn = nn.GroupNorm(math.gcd(out_ch, 4), out_ch)
        self.freq_act = nn.SiLU()
        self.freq_pw_out = nn.Conv1d(out_ch, out_ch, kernel_size=1, bias=True)

        if stride != (1, 1) or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                ComplexConv2d(
                    in_ch,
                    out_ch,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                _SubSpectralNorm2d(out_ch, num_subbands=num_subbands),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_2d = self.conv2d(x)
        zr, zi = z_2d.chunk(2, dim=1)
        mag = torch.sqrt(zr.square() + zi.square() + 1.0e-8)

        m_mean = mag.mean(dim=2)
        m_std = torch.sqrt(mag.var(dim=2, unbiased=False) + 1.0e-8)
        f_mid = self.freq_pw_in(torch.cat([m_mean, m_std], dim=1))
        f_dw = self.freq_dw_local(f_mid) + self.freq_dw_dilated(f_mid)
        f_1d = self.freq_pw_out(self.freq_act(self.freq_gn(f_dw)))

        gate = 1.0 + 0.5 * torch.tanh(f_1d).unsqueeze(2)
        z_bc = torch.cat([zr * gate, zi * gate], dim=1)
        return (z_bc + self.shortcut(x)) * self.inv_sqrt2


def _make_split_bc_stream(
    in_channels: int,
    base_channels: int,
) -> tuple[nn.Sequential, nn.Sequential]:
    h1 = max(1, base_channels // 2)
    h2 = base_channels
    h3 = 2 * base_channels
    early = nn.Sequential(
        _BroadcastedComplexBlock(in_channels, h1, stride=(1, 1)),
        _BroadcastedComplexBlock(h1, h2, stride=(2, 2)),
    )
    late = nn.Sequential(
        _BroadcastedComplexBlock(h2, h3, stride=(2, 1)),
        _BroadcastedComplexBlock(h3, h3, stride=(1, 2)),
    )
    return early, late


class AudioSpecMAENet(nn.Module):
    """Dual-stream broadcasted complex regressor with auxiliary masked wavefield completion."""

    DATASET_INPUT_NORM: bool = False
    lambda_mae: float = 0.20

    def __init__(self, config: RbdAudioSpecMaeNetConfig | ScmAudioSpecMaeNetConfig) -> None:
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
            raise ValueError("AudioSpecMAENet config must declare input_elements or input_pairs.")

        c_d = self.stem.depth_in_channels
        c_l = self.stem.lag_in_channels
        self.depth_early, self.depth_late = _make_split_bc_stream(c_d, c)
        self.lag_early, self.lag_late = _make_split_bc_stream(c_l, c)

        self.depth_mask_token = nn.Parameter(torch.randn(1, 2 * c_d, 1, 1) * 0.02)
        self.lag_mask_token = nn.Parameter(torch.randn(1, 2 * c_l, 1, 1) * 0.02)

        c2 = 2 * c
        c4 = 4 * c
        c8 = 8 * c
        target_channels = 2 * (c_d + c_l)
        dec_groups = math.gcd(c2, 4)
        self.mae_decoder = nn.Sequential(
            nn.Conv2d(c4, c2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(dec_groups, c2),
            nn.SiLU(),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(dec_groups, c2),
            nn.SiLU(),
            nn.Conv2d(c2, target_channels, kernel_size=1, bias=True),
        )

        self.regressor = nn.Sequential(
            nn.LayerNorm(c8),
            nn.Linear(c8, c4),
            nn.SiLU(),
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

    @staticmethod
    def _sample_wavefield_mask(
        batch_size: int,
        e_dim: int,
        f_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Sample ~25%-30% structured band + aperture patch masks (`1.0` = masked)."""
        mask_cpu = torch.zeros((batch_size, 1, e_dim, f_dim), dtype=torch.float32)
        total_cells = e_dim * f_dim
        if total_cells <= 1:
            mask_cpu.fill_(1.0)
            return mask_cpu.to(device=device, dtype=dtype)

        for idx in range(batch_size):
            if f_dim >= 4:
                band_w = max(1, int(round(0.085 * f_dim)))
                for _ in range(2):
                    f0 = int(torch.randint(0, f_dim - band_w + 1, (1,)).item())
                    mask_cpu[idx, 0, :, f0 : f0 + band_w] = 1.0
            elif f_dim >= 2:
                f0 = int(torch.randint(0, f_dim, (1,)).item())
                mask_cpu[idx, 0, :, f0] = 1.0

            if e_dim >= 2:
                patch_h = max(1, int(round(0.24 * e_dim)))
                patch_w = max(1, int(round(0.26 * f_dim)))
                for _ in range(2):
                    e0 = int(torch.randint(0, e_dim - patch_h + 1, (1,)).item())
                    f0 = int(torch.randint(0, f_dim - patch_w + 1, (1,)).item())
                    mask_cpu[idx, 0, e0 : e0 + patch_h, f0 : f0 + patch_w] = 1.0

            masked_cells = int(mask_cpu[idx].sum().item())
            if masked_cells <= 0:
                mask_cpu[idx, 0, 0, 0] = 1.0
            elif masked_cells >= total_cells:
                mask_cpu[idx, 0, -1, -1] = 0.0

        return mask_cpu.to(device=device, dtype=dtype)

    def _forward_clean(self, x_depth: torch.Tensor, x_lag: torch.Tensor) -> torch.Tensor:
        z_d_end = self.depth_late(self.depth_early(x_depth))
        z_l_end = self.lag_late(self.lag_early(x_lag))
        z_final = complex_cat([z_d_end, z_l_end])
        zr, zi = z_final.chunk(2, dim=1)
        mag_final = torch.sqrt(zr.square() + zi.square() + 1.0e-8)

        spatial_mean = mag_final.mean(dim=2)
        global_mean = spatial_mean.mean(dim=-1)
        freq_std = torch.sqrt(spatial_mean.var(dim=-1, unbiased=False) + 1.0e-8)
        features = torch.cat([global_mean, freq_std], dim=1)
        return self.regressor(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input(x)
        x_depth, x_lag = self.stem(x)
        return self._forward_clean(x_depth, x_lag)

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self._validate_input(x)
        x_depth, x_lag = self.stem(x)
        pred_norm = self._forward_clean(x_depth, x_lag)
        if not self.training:
            return pred_norm, {"pred_norm": pred_norm}

        b, _, e_dim, f_dim = x_depth.shape
        mask = self._sample_wavefield_mask(
            b,
            e_dim,
            f_dim,
            device=x_depth.device,
            dtype=x_depth.dtype,
        )
        vis = 1.0 - mask
        x_depth_masked = x_depth * vis + self.depth_mask_token * mask
        x_lag_masked = x_lag * vis + self.lag_mask_token * mask

        z_d_mid = self.depth_early(x_depth_masked)
        z_l_mid = self.lag_early(x_lag_masked)
        z_mid_cat = torch.cat([z_d_mid, z_l_mid], dim=1)
        z_up = F_nn.interpolate(
            z_mid_cat,
            size=(e_dim, f_dim),
            mode="bilinear",
            align_corners=False,
        )
        recon_field = self.mae_decoder(z_up)
        target_field = torch.cat([x_depth, x_lag], dim=1).detach()
        return pred_norm, {
            "pred_norm": pred_norm,
            "recon_field": recon_field,
            "target_field": target_field,
            "mask": mask,
        }

    def auxiliary_loss(
        self,
        aux: dict[str, torch.Tensor],
        y_norm: torch.Tensor,
        y_km: torch.Tensor,
    ) -> torch.Tensor:
        del y_norm, y_km
        pred_norm = aux["pred_norm"]
        if not self.training or "recon_field" not in aux:
            return pred_norm.sum() * 0.0

        recon_field = aux["recon_field"]
        target_field = aux["target_field"]
        mask = aux["mask"]
        rms = target_field.square().mean(dim=(1, 2, 3), keepdim=True).add(1.0e-6).sqrt()
        target_scaled = target_field / rms
        elem_loss = F_nn.smooth_l1_loss(recon_field, target_scaled, beta=0.5, reduction="none")
        denom = (mask.sum() * float(elem_loss.shape[1])).clamp_min(1.0)
        mae_loss = (elem_loss * mask).sum() / denom
        return self.lambda_mae * mae_loss
