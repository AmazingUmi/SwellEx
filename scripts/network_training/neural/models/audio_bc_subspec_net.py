"""Broadcasted complex residual regressor with sub-spectral normalization (`audio_BCSubSpecNet`).

This pure-architecture regressor adapts Broadcasted Residual Learning (Kim et al.,
Interspeech 2021 BC-ResNet) and SubSpectral Normalization (Chang et al., ICASSP 2021
SSN) to channel-split complex vertical line array `(depth, freq)` and `(lag, freq)`
wavefield streams (`DATASET_INPUT_NORM = False`):
1. `ComplexSubSpectralNorm2d` partitions the frequency axis via `torch.tensor_split`
   into `S = min(num_subbands, F')` non-empty sub-bands (compatible with prime band
   counts such as `F = 23`), applies running-stat-free group standardization inside
   each sub-band independently to real and imaginary parts, and scales by unified
   channel-wise affine parameters so all parameters participate at any `F >= 1`.
2. `BroadcastedComplexBlock` couples a 2D spatial-frequency complex local branch with
   a 1D multi-dilation frequency-striation branch (`k=5, d=1` + `k=3, d=2` depthwise
   convolutions over spatially pooled mean and standard deviation), broadcasting a
   bounded positive gate `1 + 0.5 * tanh(f_1d)` across real and imaginary channels
   before adding the complex residual shortcut.
3. Dual-stream 4-stage encoders (`strides = (1,1), (2,2), (2,1), (1,2)`) feed a dual
   global-mean and frequency-fluctuation standard-deviation readout trained under the
   default main `SmoothL1` objective without auxiliary loss terms.

Physical terminology reflects architectural inductive bias rather than a verbatim
audio-classification port or certified environmental invariance.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .configs import RbdAudioBcSubSpecNetConfig, ScmAudioBcSubSpecNetConfig
from .heads import (
    ComplexConv2d,
    ComplexModReLU,
    RbdDualStreamStem,
    ScmDualStreamStem,
    complex_cat,
)


class ComplexSubSpectralNorm2d(nn.Module):
    """Running-stat-free sub-band group standardization with unified complex channel affine."""

    def __init__(
        self,
        channels: int,
        num_subbands: int = 4,
        max_groups: int = 4,
        eps: float = 1.0e-5,
    ) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}.")
        if num_subbands < 1:
            raise ValueError(f"num_subbands must be >= 1, got {num_subbands}.")
        if max_groups < 1:
            raise ValueError(f"max_groups must be >= 1, got {max_groups}.")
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


class BroadcastedComplexBlock(nn.Module):
    """2D complex spatial-frequency conv gated by 1D multi-dilation frequency modulation."""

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
            ComplexSubSpectralNorm2d(out_ch, num_subbands=num_subbands),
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
                ComplexSubSpectralNorm2d(out_ch, num_subbands=num_subbands),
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


def _make_bc_complex_stream(in_channels: int, base_channels: int) -> nn.Sequential:
    h1 = max(1, base_channels // 2)
    h2 = base_channels
    h3 = 2 * base_channels
    return nn.Sequential(
        BroadcastedComplexBlock(in_channels, h1, stride=(1, 1)),
        BroadcastedComplexBlock(h1, h2, stride=(2, 2)),
        BroadcastedComplexBlock(h2, h3, stride=(2, 1)),
        BroadcastedComplexBlock(h3, h3, stride=(1, 2)),
    )


class AudioBCSubSpecNet(nn.Module):
    """Dual-stream broadcasted complex regressor with sub-spectral normalization (`[batch, 1]`)."""

    DATASET_INPUT_NORM: bool = False

    def __init__(self, config: RbdAudioBcSubSpecNetConfig | ScmAudioBcSubSpecNetConfig) -> None:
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
            raise ValueError("AudioBCSubSpecNet config must declare input_elements or input_pairs.")

        self.depth_stream = _make_bc_complex_stream(self.stem.depth_in_channels, c)
        self.lag_stream = _make_bc_complex_stream(self.stem.lag_in_channels, c)

        c4 = 4 * c
        c8 = 8 * c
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input(x)
        x_depth, x_lag = self.stem(x)
        z_final = complex_cat([self.depth_stream(x_depth), self.lag_stream(x_lag)])
        zr, zi = z_final.chunk(2, dim=1)
        mag_final = torch.sqrt(zr.square() + zi.square() + 1.0e-8)

        spatial_mean = mag_final.mean(dim=2)
        global_mean = spatial_mean.mean(dim=-1)
        freq_std = torch.sqrt(spatial_mean.var(dim=-1, unbiased=False) + 1.0e-8)
        features = torch.cat([global_mean, freq_std], dim=1)
        return self.regressor(features)
