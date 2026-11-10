"""Project distance-kernel KL regressor (`mtcl_Net`).

Related paper: Zhao et al., Remote Sensing 2026, 18, 1343. This historical variant
uses a dual-stream complex residual encoder, one scalar regression head, and a
2-layer L2-normalized projection in S^{63}. Its within-batch target affinities are
proportional to exp(-abs(delta_range)/tau_r), an exponential absolute-distance
(Laplacian-type) kernel, with tau_r=0.08 km, tau_f=0.15 and default lambda_cl=0.25
for B>=4.

The objective is not the paper's Siamese margin loss or standard/perturbed-domain
range/depth pairing. Smooth range representations and reduced seed variance are
design hypotheses, not established physical or cross-environment guarantees.
Default `lambda_cl=0.25` preserves historical preset and checkpoint behavior, while
explicitly passing `lambda_cl=0.20` aligns the CL weight with
`ComplexFreqResNetLDMTCL` (`lambda_cl=0.20`) to form a strict equal-weight 2x2
factorial ablation. `MTCL_Paper` is a separate registration.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F_nn

from .heads import (
    RbdDualStreamStem,
    ScmDualStreamStem,
    complex_cat,
    make_compact_complex_stream,
)


class MtclNet(nn.Module):
    """Project scalar regressor with within-batch distance-kernel KL (`[batch, 1]`)."""

    DATASET_INPUT_NORM: bool = False
    tau_r: float = 0.08
    tau_f: float = 0.15
    lambda_cl: float = 0.25
    proj_dim: int = 64

    def __init__(self, config) -> None:
        super().__init__()
        c = config.base_channels
        if isinstance(c, bool) or not isinstance(c, int) or c < 1:
            raise ValueError(f"base_channels must be a positive integer, got {c!r}.")
        lambda_cl = getattr(config, "lambda_cl", 0.25)
        if (
            isinstance(lambda_cl, bool)
            or not isinstance(lambda_cl, (int, float))
            or not math.isfinite(lambda_cl)
            or float(lambda_cl) < 0.0
        ):
            raise ValueError(f"lambda_cl must be a finite nonnegative float, got {lambda_cl!r}.")
        self.lambda_cl = float(lambda_cl)
        if hasattr(config, "input_elements"):
            self.stem: RbdDualStreamStem | ScmDualStreamStem = RbdDualStreamStem(config.input_elements)
        elif hasattr(config, "input_pairs"):
            self.stem = ScmDualStreamStem(config.input_pairs)
        else:
            raise ValueError("MtclNet config must declare input_elements or input_pairs.")

        self.depth_backbone = make_compact_complex_stream(self.stem.depth_in_channels, c)
        self.lag_backbone = make_compact_complex_stream(self.stem.lag_in_channels, c)

        c4 = 4 * c
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.regressor = nn.Sequential(
            nn.Linear(c4, c4),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(c4, 1),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(c4, c4),
            nn.GELU(),
            nn.Linear(c4, self.proj_dim),
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x_depth, x_lag = self.stem(x)
        z = complex_cat([self.depth_backbone(x_depth), self.lag_backbone(x_lag)])
        zr, zi = z.chunk(2, dim=1)
        mag = torch.sqrt(zr.square() + zi.square() + 1.0e-8)
        return self.pool(mag).flatten(start_dim=1)

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h = self._encode(x)
        pred_norm = self.regressor(h)
        proj = F_nn.normalize(self.proj_head(h), p=2.0, dim=-1, eps=1.0e-8)
        return pred_norm, {"proj": proj}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._encode(x)
        return self.regressor(h)

    def auxiliary_loss(
        self,
        aux: dict[str, torch.Tensor],
        y_norm: torch.Tensor,
        y_km: torch.Tensor,
    ) -> torch.Tensor:
        del y_norm
        u = aux["proj"]
        batch_size = int(u.size(0))
        if not self.training or batch_size < 4 or self.lambda_cl == 0.0:
            return u.sum() * 0.0

        y = y_km.view(-1)
        off_mask = ~torch.eye(batch_size, dtype=torch.bool, device=u.device)
        dist = (y[:, None] - y[None, :]).abs().masked_select(off_mask).view(batch_size, batch_size - 1)
        sim = (u @ u.T).masked_select(off_mask).view(batch_size, batch_size - 1)

        log_p = F_nn.log_softmax(-dist / self.tau_r, dim=-1)
        p = log_p.exp()
        log_q = F_nn.log_softmax(sim / self.tau_f, dim=-1)
        pos_cl = torch.sum(p * (log_p - log_q), dim=-1).mean()
        return self.lambda_cl * pos_cl
