"""Physics-structured dual-stream multi-scale complex residual regressor (`complex_FreqResNet`).

Designed as the next-generation counterpart to the historical control `ComplexRangeCNN`
(`complex_cnn.py`):
1. Consumes raw physical HDF5 complex tensors (`MODEL_DATASET_INPUT_NORM = False`) so
   Hermitian positive-semidefiniteness and off-diagonal phases are never distorted by
   independent real/imag scalar z-score shifts.
2. Maps both `RBD` (`[B, 2, E, F]`) and `SCM` (`[B, 2, P, F]`, `P = E*(E+1)//2`) onto two
   clean `[E, F]` physical coordinate streams without packed-pair wrap-around discontinuities
   or noise-amplifying `0/0` divisions:
   - Depth-frequency stream `(z_i, f)`: beam-aligned pressure wavefield (`RBD`) or smooth
     amplitude-compressed multi-baseline vertical cross-spectra (`SCM`, offsets `{0,1,2,4,8}`).
   - Lag-frequency stream `(Delta_z_l, f)`: unbiased Toeplitz spatial-lag interferogram
     across lags `l = 0 .. E-1` (both linear and square-root amplitude scales), preserving
     vertical wavenumber interference at arbitrary grazing angles.
3. Applies a compact 4-stage `ComplexMultiScaleResBlock` backbone per stream (`3x3` local
   aperture-frequency + `1x5` frequency-striation + `1x1` complex shortcut), keeping 100%
   frequency resolution in Stage 1 (`stride=(1, 1)`) while strictly bounding spatial-frequency
   receptive fields below array/band dimensions so zero-padding never memorizes absolute indices.
4. Pools complex filterbank magnitudes globally via `AdaptiveAvgPool2d((1, 1))`, ensuring
   translation invariance to cross-CPA bathymetric frequency shifts and bow/stern spectral tilt.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F_nn


def _complex_cat(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate complex `[real, imag]` channel-split tensors while preserving split order."""
    reals: list[torch.Tensor] = []
    imags: list[torch.Tensor] = []
    for tensor in tensors:
        tr, ti = tensor.chunk(2, dim=1)
        reals.append(tr)
        imags.append(ti)
    return torch.cat([*reals, *imags], dim=1)


def _complex_sqrt_compress(zr: torch.Tensor, zi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map quadratic cross-spectral magnitudes smoothly to linear pressure-amplitude scale."""
    mag = torch.sqrt(zr.square() + zi.square() + 1.0e-8)
    inv_sqrt = torch.rsqrt(mag + 1.0e-6)
    return zr * inv_sqrt, zi * inv_sqrt


def _elements_from_pairs(input_pairs: int) -> int:
    """Invert upper-triangle pair count `P = E * (E + 1) // 2` to array element count `E`."""
    if isinstance(input_pairs, bool) or not isinstance(input_pairs, int) or input_pairs < 1:
        raise ValueError(f"SCM input_pairs must be a positive triangular integer, got {input_pairs!r}.")
    discriminant = 1 + 8 * input_pairs
    root = math.isqrt(discriminant)
    if root * root != discriminant or (root - 1) % 2 != 0:
        raise ValueError(
            f"SCM input_pairs={input_pairs} is not an upper-triangle count E*(E+1)//2."
        )
    return (root - 1) // 2


def _build_lag_tables(elements: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build vectorized `(lag_i, lag_j, lag_weights)` tables for lags `0 .. E-1`."""
    lag_i = torch.zeros((elements, elements), dtype=torch.long)
    lag_j = torch.zeros((elements, elements), dtype=torch.long)
    lag_weights = torch.zeros((1, elements, elements, 1), dtype=torch.float32)
    for lag in range(elements):
        valid_count = elements - lag
        weight = 1.0 / float(valid_count)
        for row in range(valid_count):
            lag_i[lag, row] = row
            lag_j[lag, row] = row + lag
            lag_weights[0, lag, row, 0] = weight
    return lag_i, lag_j, lag_weights


class ComplexConv2d(nn.Module):
    """Complex 2D convolution `(Wr + jWi) * (xr + jxi)` on channel-split `[real, imag]` tensors."""

    def __init__(self, in_channels: int, out_channels: int, **kwargs) -> None:
        super().__init__()
        self.real = nn.Conv2d(in_channels, out_channels, **kwargs)
        self.imag = nn.Conv2d(in_channels, out_channels, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr, xi = x.chunk(2, dim=1)
        yr = self.real(xr) - self.imag(xi)
        yi = self.real(xi) + self.imag(xr)
        return torch.cat([yr, yi], dim=1)


class ComplexBatchNorm2d(nn.Module):
    """Apply real BatchNorm2d independently to real and imaginary channels."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.real = nn.BatchNorm2d(channels)
        self.imag = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr, xi = x.chunk(2, dim=1)
        return torch.cat([self.real(xr), self.imag(xi)], dim=1)


class ComplexModReLU(nn.Module):
    """Magnitude-gated complex activation preserving phase."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr, xi = x.chunk(2, dim=1)
        mag = torch.sqrt(xr.square() + xi.square() + 1.0e-8)
        scale = torch.relu(mag + self.bias) / (mag + 1.0e-8)
        return torch.cat([xr * scale, xi * scale], dim=1)


class ComplexMultiScaleResBlock(nn.Module):
    """Single-stage multi-scale complex residual block (`3x3` + `1x5` + `1x1` shortcut)."""

    inv_sqrt3: float = 1.0 / math.sqrt(3.0)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int],
    ) -> None:
        super().__init__()
        self.local_branch = nn.Sequential(
            ComplexConv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            ComplexBatchNorm2d(out_channels),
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
            ComplexBatchNorm2d(out_channels),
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
                ComplexBatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.act = ComplexModReLU(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        merged = (self.local_branch(x) + self.freq_branch(x) + self.shortcut(x)) * self.inv_sqrt3
        return self.act(merged)


class _ScmDualStreamStem(nn.Module):
    """Map packed SCM upper-triangle pairs onto `(depth, freq)` and `(lag, freq)` `[E, F]` grids."""

    depth_offsets: tuple[int, ...] = (0, 1, 2, 4, 8)
    depth_in_channels: int = 5
    lag_in_channels: int = 2

    def __init__(self, input_pairs: int) -> None:
        super().__init__()
        elements = _elements_from_pairs(input_pairs)
        self.elements = elements

        pair_map = torch.empty((elements, elements), dtype=torch.long)
        idx = 0
        for col in range(elements):
            for row in range(col + 1):
                pair_map[row, col] = idx
                pair_map[col, row] = idx
                idx += 1

        lag_i, lag_j, lag_weights = _build_lag_tables(elements)
        lag_pair_idx = pair_map[lag_i, lag_j].reshape(-1)
        self.register_buffer("lag_pair_idx", lag_pair_idx, persistent=False)
        self.register_buffer("lag_weights", lag_weights, persistent=False)

        for offset in self.depth_offsets:
            valid = max(0, elements - offset)
            if valid > 0:
                rows = torch.arange(valid, dtype=torch.long)
                offset_idx = pair_map[rows, rows + offset]
            else:
                offset_idx = torch.zeros((0,), dtype=torch.long)
            self.register_buffer(f"offset_pair_idx_{offset}", offset_idx, persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, _, f = x.shape
        e = self.elements
        scale_e = float(e)
        xr_scaled = x[:, 0] * scale_e
        xi_scaled = x[:, 1] * scale_e

        depth_reals: list[torch.Tensor] = []
        depth_imags: list[torch.Tensor] = []
        for offset in self.depth_offsets:
            offset_idx = getattr(self, f"offset_pair_idx_{offset}")
            if offset_idx.numel() > 0:
                dr = xr_scaled.index_select(1, offset_idx)
                di = xi_scaled.index_select(1, offset_idx)
                dr, di = _complex_sqrt_compress(dr, di)
                if offset > 0:
                    dr = F_nn.pad(dr, (0, 0, 0, offset))
                    di = F_nn.pad(di, (0, 0, 0, offset))
            else:
                dr = x.new_zeros((b, e, f))
                di = x.new_zeros((b, e, f))
            depth_reals.append(dr)
            depth_imags.append(di)

        x_depth = torch.stack([*depth_reals, *depth_imags], dim=1)

        lag_r = (xr_scaled.index_select(1, self.lag_pair_idx).view(b, e, e, f) * self.lag_weights).sum(dim=2)
        lag_i = (xi_scaled.index_select(1, self.lag_pair_idx).view(b, e, e, f) * self.lag_weights).sum(dim=2)
        lag_sr, lag_si = _complex_sqrt_compress(lag_r, lag_i)
        x_lag = torch.stack([lag_r, lag_sr, lag_i, lag_si], dim=1)
        return x_depth, x_lag


class _RbdDualStreamStem(nn.Module):
    """Construct `(depth, freq)` wavefield+cross-spectrum and `(lag, freq)` Toeplitz streams from RBD."""

    depth_offsets: tuple[int, ...] = (1, 2, 4)
    depth_in_channels: int = 4
    lag_in_channels: int = 2

    def __init__(self, input_elements: int) -> None:
        super().__init__()
        if isinstance(input_elements, bool) or not isinstance(input_elements, int) or input_elements < 1:
            raise ValueError(f"RBD input_elements must be a positive integer, got {input_elements!r}.")
        self.elements = input_elements

        lag_i, lag_j, lag_weights = _build_lag_tables(input_elements)
        self.register_buffer("lag_i_flat", lag_i.reshape(-1), persistent=False)
        self.register_buffer("lag_j_flat", lag_j.reshape(-1), persistent=False)
        self.register_buffer("lag_weights", lag_weights, persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, e, f = x.shape
        if e != self.elements:
            raise ValueError(f"Expected {self.elements} RBD elements, got {e}.")
        scale_e = math.sqrt(float(e))
        xs_r = x[:, 0] * scale_e
        xs_i = x[:, 1] * scale_e

        depth_reals: list[torch.Tensor] = [xs_r]
        depth_imags: list[torch.Tensor] = [xs_i]
        for offset in self.depth_offsets:
            if offset < e:
                r1, i1 = xs_r[:, : e - offset, :], xs_i[:, : e - offset, :]
                r2, i2 = xs_r[:, offset:, :], xs_i[:, offset:, :]
                dr, di = _complex_sqrt_compress(r1 * r2 + i1 * i2, i1 * r2 - r1 * i2)
                dr = F_nn.pad(dr, (0, 0, 0, offset))
                di = F_nn.pad(di, (0, 0, 0, offset))
            else:
                dr = torch.zeros_like(xs_r)
                di = torch.zeros_like(xs_i)
            depth_reals.append(dr)
            depth_imags.append(di)
        x_depth = torch.stack([*depth_reals, *depth_imags], dim=1)

        gi_r = xs_r.index_select(1, self.lag_i_flat).view(b, e, e, f)
        gi_i = xs_i.index_select(1, self.lag_i_flat).view(b, e, e, f)
        gj_r = xs_r.index_select(1, self.lag_j_flat).view(b, e, e, f)
        gj_i = xs_i.index_select(1, self.lag_j_flat).view(b, e, e, f)
        lag_r = ((gi_r * gj_r + gi_i * gj_i) * self.lag_weights).sum(dim=2)
        lag_i = ((gi_i * gj_r - gi_r * gj_i) * self.lag_weights).sum(dim=2)
        lag_sr, lag_si = _complex_sqrt_compress(lag_r, lag_i)
        x_lag = torch.stack([lag_r, lag_sr, lag_i, lag_si], dim=1)
        return x_depth, x_lag


def _make_compact_stream(in_channels: int, c: int) -> nn.Sequential:
    h1 = max(1, c // 2)
    h2 = c
    h3 = 2 * c
    return nn.Sequential(
        ComplexMultiScaleResBlock(in_channels, h1, stride=(1, 1)),
        ComplexMultiScaleResBlock(h1, h2, stride=(2, 2)),
        ComplexMultiScaleResBlock(h2, h3, stride=(2, 2)),
        ComplexMultiScaleResBlock(h3, h3, stride=(1, 2)),
    )


class ComplexFreqResNet(nn.Module):
    """Dual-stream multi-scale complex residual regressor returning `[batch, 1]`."""

    def __init__(self, config) -> None:
        super().__init__()
        c = config.base_channels
        if isinstance(c, bool) or not isinstance(c, int) or c < 1:
            raise ValueError(f"base_channels must be a positive integer, got {c!r}.")
        if hasattr(config, "input_elements"):
            self.stem: _RbdDualStreamStem | _ScmDualStreamStem = _RbdDualStreamStem(config.input_elements)
        elif hasattr(config, "input_pairs"):
            self.stem = _ScmDualStreamStem(config.input_pairs)
        else:
            raise ValueError("ComplexFreqResNet config must declare input_elements or input_pairs.")

        self.depth_backbone = _make_compact_stream(self.stem.depth_in_channels, c)
        self.lag_backbone = _make_compact_stream(self.stem.lag_in_channels, c)

        c4 = 4 * c
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c4, c4),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(c4, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_depth, x_lag = self.stem(x)
        z = _complex_cat([self.depth_backbone(x_depth), self.lag_backbone(x_lag)])
        zr, zi = z.chunk(2, dim=1)
        mag = torch.sqrt(zr.square() + zi.square() + 1.0e-8)
        return self.regressor(self.pool(mag))
