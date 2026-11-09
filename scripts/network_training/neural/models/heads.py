"""Shared project indexing stems, complex layers and historical distribution losses.

The distance-kernel KL and fixed standardized Gaussian head are project variants;
they do not implement Zhao's Siamese margin/dual-domain training or Ge's dynamic
LD-TL transfer stages. Physical indexing does not certify environmental invariance.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F_nn


def elements_from_pairs(input_pairs: int) -> int:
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


def build_pair_map(elements: int) -> torch.Tensor:
    """Build symmetric 0-based `[E, E]` lookup into column-major upper-triangle pairs `i <= j`."""
    pair_map = torch.empty((elements, elements), dtype=torch.long)
    idx = 0
    for col in range(elements):
        for row in range(col + 1):
            pair_map[row, col] = idx
            pair_map[col, row] = idx
            idx += 1
    return pair_map


def build_lag_tables(elements: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build vectorized `(lag_i, lag_j, lag_weights)` tables for spatial lags `0 .. E-1`."""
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


def complex_cat(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate complex `[real, imag]` channel-split tensors while preserving split order."""
    reals: list[torch.Tensor] = []
    imags: list[torch.Tensor] = []
    for tensor in tensors:
        tr, ti = tensor.chunk(2, dim=1)
        reals.append(tr)
        imags.append(ti)
    return torch.cat([*reals, *imags], dim=1)


def complex_sqrt_compress(zr: torch.Tensor, zi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply phase-preserving square-root amplitude compression; do not recover raw pressure."""
    mag = torch.sqrt(zr.square() + zi.square() + 1.0e-8)
    inv_sqrt = torch.rsqrt(mag + 1.0e-6)
    return zr * inv_sqrt, zi * inv_sqrt


def soft_whiten_phase(zr: torch.Tensor, zi: torch.Tensor, eps: float = 1.0e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Decouple spectral amplitude from phase via smooth `C / sqrt(|C|^2 + eps)` whitening."""
    inv_mag = torch.rsqrt(zr.square() + zi.square() + eps)
    return zr * inv_mag, zi * inv_mag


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


class ScmDualStreamStem(nn.Module):
    """Map packed SCM upper-triangle pairs onto `(depth, freq)` and `(lag, freq)` `[E, F]` grids."""

    depth_offsets: tuple[int, ...] = (0, 1, 2, 4, 8)
    depth_in_channels: int = 5
    lag_in_channels: int = 2

    def __init__(self, input_pairs: int) -> None:
        super().__init__()
        elements = elements_from_pairs(input_pairs)
        self.elements = elements
        pair_map = build_pair_map(elements)
        lag_i, lag_j, lag_weights = build_lag_tables(elements)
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
                dr, di = complex_sqrt_compress(dr, di)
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
        lag_sr, lag_si = complex_sqrt_compress(lag_r, lag_i)
        x_lag = torch.stack([lag_r, lag_sr, lag_i, lag_si], dim=1)
        return x_depth, x_lag


class RbdDualStreamStem(nn.Module):
    """Construct `(depth, freq)` wavefield+cross-spectrum and `(lag, freq)` Toeplitz streams from RBD."""

    depth_offsets: tuple[int, ...] = (1, 2, 4)
    depth_in_channels: int = 4
    lag_in_channels: int = 2

    def __init__(self, input_elements: int) -> None:
        super().__init__()
        if isinstance(input_elements, bool) or not isinstance(input_elements, int) or input_elements < 1:
            raise ValueError(f"RBD input_elements must be a positive integer, got {input_elements!r}.")
        self.elements = input_elements
        lag_i, lag_j, lag_weights = build_lag_tables(input_elements)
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
                dr, di = complex_sqrt_compress(r1 * r2 + i1 * i2, i1 * r2 - r1 * i2)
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
        lag_sr, lag_si = complex_sqrt_compress(lag_r, lag_i)
        x_lag = torch.stack([lag_r, lag_sr, lag_i, lag_si], dim=1)
        return x_depth, x_lag


def make_compact_complex_stream(in_channels: int, base_channels: int) -> nn.Sequential:
    h1 = max(1, base_channels // 2)
    h2 = base_channels
    h3 = 2 * base_channels
    return nn.Sequential(
        ComplexMultiScaleResBlock(in_channels, h1, stride=(1, 1)),
        ComplexMultiScaleResBlock(h1, h2, stride=(2, 2)),
        ComplexMultiScaleResBlock(h2, h3, stride=(2, 2)),
        ComplexMultiScaleResBlock(h3, h3, stride=(1, 2)),
    )


def make_split_complex_stream(
    in_ch: int,
    c: int,
) -> tuple[nn.Sequential, nn.Sequential]:
    """Build `(early, late)` complex residual stages keeping 100% frequency resolution in `early`."""
    h1 = max(1, c // 2)
    h2 = c
    h3 = 2 * c
    early = nn.Sequential(
        ComplexMultiScaleResBlock(in_ch, h1, stride=(1, 1)),
        ComplexMultiScaleResBlock(h1, h2, stride=(2, 1)),
    )
    late = nn.Sequential(
        ComplexMultiScaleResBlock(h2, h3, stride=(2, 2)),
        ComplexMultiScaleResBlock(h3, h3, stride=(1, 2)),
    )
    return early, late


def mtcl_contrastive_loss(
    proj: torch.Tensor,
    y_km: torch.Tensor,
    *,
    tau_r: float = 0.08,
    tau_f: float = 0.15,
    training: bool = True,
) -> torch.Tensor:
    """Project within-batch distance-kernel KL on L2-normalized embeddings.

    Target affinity is exp(-abs(delta_range)/tau_r), an exponential absolute-
    distance (Laplacian-type) kernel, not a Gaussian kernel. The historical name
    does not make this Zhao et al. (Remote Sensing 2026) Siamese margin loss;
    neither cross-environment nor source-depth pairing is implemented here.
    """
    b = proj.shape[0]
    if not training or b < 4:
        return proj.sum() * 0.0

    y_col = y_km.detach().reshape(b, 1).to(dtype=proj.dtype)
    dist_km = torch.abs(y_col - y_col.transpose(0, 1))
    eye_mask = torch.eye(b, dtype=torch.bool, device=proj.device)

    target_logits = (-dist_km / tau_r).masked_fill(eye_mask, float("-inf"))
    p_target = F_nn.softmax(target_logits, dim=-1)

    sim_logits = (torch.matmul(proj, proj.transpose(0, 1)) / tau_f).masked_fill(eye_mask, float("-inf"))
    log_q = F_nn.log_softmax(sim_logits, dim=-1)

    p_off = p_target.masked_fill(eye_mask, 0.0)
    log_q_off = log_q.masked_fill(eye_mask, 0.0)
    log_p_off = torch.log(p_off.clamp_min(1.0e-12)).masked_fill(eye_mask, 0.0)
    return (p_off * (log_p_off - log_q_off)).sum(dim=-1).mean()


class GaussianLabelDistributionHead(nn.Module):
    """Fixed standardized anchors, single-Gaussian targets and expectation readout.

    sigma and anchor bounds are normalized target units, so their physical range
    depends on training label statistics. Predicted softmax probabilities may
    have multiple peaks; the supervision is a single Gaussian, not a mixture.
    KL is auxiliary to the historical models' main regression objective. This
    head has no Ge et al. LD-TL dynamic label update or pretrain/finetune stages.
    """

    def __init__(
        self,
        in_features: int,
        *,
        num_anchors: int = 64,
        anchor_min: float = -2.2,
        anchor_max: float = 2.2,
        sigma: float = 0.10,
    ) -> None:
        super().__init__()
        if num_anchors < 4:
            raise ValueError("num_anchors must be >= 4.")
        if anchor_max <= anchor_min:
            raise ValueError("anchor_max must exceed anchor_min.")
        if sigma <= 0.0:
            raise ValueError("sigma must be positive.")
        self.num_anchors = int(num_anchors)
        self.sigma = float(sigma)
        self.logits_proj = nn.Linear(in_features, self.num_anchors)
        anchors = torch.linspace(float(anchor_min), float(anchor_max), self.num_anchors, dtype=torch.float32)
        self.register_buffer("anchors", anchors.view(1, -1), persistent=False)

    def forward_with_logits(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.logits_proj(features)
        probs = torch.softmax(logits, dim=-1)
        pred_norm = torch.sum(probs * self.anchors, dim=-1, keepdim=True)
        return pred_norm, logits

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pred_norm, _ = self.forward_with_logits(features)
        return pred_norm

    def kl_loss(self, logits: torch.Tensor, y_norm: torch.Tensor) -> torch.Tensor:
        target = y_norm.view(-1, 1)
        sq_dist = ((target - self.anchors) / self.sigma).square()
        log_q = F_nn.log_softmax(-0.5 * sq_dist, dim=-1)
        q = log_q.exp()
        log_p = F_nn.log_softmax(logits, dim=-1)
        return F_nn.kl_div(log_p, q, reduction="batchmean")
