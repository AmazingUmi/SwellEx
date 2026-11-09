"""Project combined LD and distance-kernel KL variant (`complex_FreqResNet_LD_MTCL`).

The dual-stream complex residual encoder feeds a K=64 fixed standardized Gaussian
LD head (sigma=0.12, KL weight=0.15, expectation readout) plus an L2-normalized
projection regularized by within-batch distance-kernel KL (lambda_cl=0.20,
tau_r=0.08 km, tau_f=0.15). The affinity is exp(-abs(delta_range)/tau_r), not a
Gaussian distance kernel or the Siamese margin objective of Zhao et al., Remote
Sensing 2026, 18, 1343. LD is inspired by Ge et al., JASA 2022, 151(6), 4140-4149;
this variant does not implement that paper's dynamic labels or transfer stages.

Reduced boundary error or seed variance are hypotheses to test. Historical
`mtcl_Net` uses CL weight=0.25, so the combination is not an equal-weight orthogonal
2x2 design and cannot by itself identify LD/CL interaction or physical causes.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F_nn

from .configs import RbdFreqResNetLdMtclConfig, ScmFreqResNetLdMtclConfig
from .heads import (
    GaussianLabelDistributionHead,
    RbdDualStreamStem,
    ScmDualStreamStem,
    complex_cat,
    make_compact_complex_stream,
    mtcl_contrastive_loss,
)


class ComplexFreqResNetLDMTCL(nn.Module):
    """Project LD expectation regressor with distance-kernel KL regularization."""

    DATASET_INPUT_NORM: bool = False
    kl_weight: float = 0.15
    lambda_cl: float = 0.20
    tau_r: float = 0.08
    tau_f: float = 0.15
    proj_dim: int = 64

    def __init__(self, config: RbdFreqResNetLdMtclConfig | ScmFreqResNetLdMtclConfig) -> None:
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
        if hasattr(config, "input_freq_bins"):
            f_bins = config.input_freq_bins
            if isinstance(f_bins, bool) or not isinstance(f_bins, int) or f_bins < 1:
                raise ValueError(f"input_freq_bins must be a positive integer, got {f_bins!r}.")

        if hasattr(config, "input_elements"):
            self.stem: RbdDualStreamStem | ScmDualStreamStem = RbdDualStreamStem(config.input_elements)
        elif hasattr(config, "input_pairs"):
            self.stem = ScmDualStreamStem(config.input_pairs)
        else:
            raise ValueError("ComplexFreqResNetLDMTCL config must declare input_elements or input_pairs.")

        self.kl_weight = 0.15
        self.lambda_cl = 0.20
        self.tau_r = 0.08
        self.tau_f = 0.15

        self.depth_backbone = make_compact_complex_stream(self.stem.depth_in_channels, c)
        self.lag_backbone = make_compact_complex_stream(self.stem.lag_in_channels, c)

        c4 = 4 * c
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projector = nn.Sequential(
            nn.Linear(c4, c4),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
        )
        self.head = GaussianLabelDistributionHead(
            c4,
            num_anchors=64,
            anchor_min=-2.2,
            anchor_max=2.2,
            sigma=0.12,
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self._encode(x)
        return self.head(self.projector(pooled))

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pooled = self._encode(x)
        pred_norm, logits = self.head.forward_with_logits(self.projector(pooled))
        proj = F_nn.normalize(self.proj_head(pooled), p=2.0, dim=-1, eps=1.0e-8)
        return pred_norm, {"logits": logits, "proj": proj}

    def auxiliary_loss(
        self,
        aux: dict[str, torch.Tensor],
        y_norm: torch.Tensor,
        y_km: torch.Tensor,
    ) -> torch.Tensor:
        ld_loss = self.kl_weight * self.head.kl_loss(aux["logits"], y_norm)
        cl_loss = self.lambda_cl * mtcl_contrastive_loss(
            aux["proj"],
            y_km,
            tau_r=self.tau_r,
            tau_f=self.tau_f,
            training=self.training,
        )
        return ld_loss + cl_loss
