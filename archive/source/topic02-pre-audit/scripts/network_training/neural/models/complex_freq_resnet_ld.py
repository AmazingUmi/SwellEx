"""Complex residual encoder with Gaussian label-distribution head (`complex_FreqResNet_LD`).

Implements the label-distribution-learning (LDL) localization paradigm (Ge et al., JASA
2022, 151(6), 4140-4149) on top of the dual-stream physical complex residual encoder so point-wise
`SmoothL1` regression (`complex_FreqResNet`) vs soft multi-modal Gaussian label-distribution
supervision can be compared under strictly matched backbone capacity (~112k parameters).
"""
from __future__ import annotations

import torch
from torch import nn

from .heads import (
    GaussianLabelDistributionHead,
    RbdDualStreamStem,
    ScmDualStreamStem,
    complex_cat,
    make_compact_complex_stream,
)


class ComplexFreqResNetLD(nn.Module):
    """Dual-stream complex residual regressor with Gaussian label-distribution head."""

    DATASET_INPUT_NORM: bool = False
    kl_weight: float = 0.15

    def __init__(self, config) -> None:
        super().__init__()
        c = config.base_channels
        if isinstance(c, bool) or not isinstance(c, int) or c < 1:
            raise ValueError(f"base_channels must be a positive integer, got {c!r}.")
        if hasattr(config, "input_elements"):
            self.stem: RbdDualStreamStem | ScmDualStreamStem = RbdDualStreamStem(config.input_elements)
        elif hasattr(config, "input_pairs"):
            self.stem = ScmDualStreamStem(config.input_pairs)
        else:
            raise ValueError("ComplexFreqResNetLD config must declare input_elements or input_pairs.")

        self.depth_backbone = make_compact_complex_stream(self.stem.depth_in_channels, c)
        self.lag_backbone = make_compact_complex_stream(self.stem.lag_in_channels, c)

        c4 = 4 * c
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c4, c4),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
        )
        self.head = GaussianLabelDistributionHead(
            c4,
            num_anchors=64,
            anchor_min=-2.2,
            anchor_max=2.2,
            sigma=0.12,
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x_depth, x_lag = self.stem(x)
        z = complex_cat([self.depth_backbone(x_depth), self.lag_backbone(x_lag)])
        zr, zi = z.chunk(2, dim=1)
        mag = torch.sqrt(zr.square() + zi.square() + 1.0e-8)
        return self.projector(self.pool(mag))

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        features = self._encode(x)
        pred_norm, logits = self.head.forward_with_logits(features)
        return pred_norm, {"logits": logits}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pred_norm, _ = self.forward_with_aux(x)
        return pred_norm

    def auxiliary_loss(
        self,
        aux: dict[str, torch.Tensor],
        y_norm: torch.Tensor,
        y_km: torch.Tensor,
    ) -> torch.Tensor:
        del y_km
        return self.kl_weight * self.head.kl_loss(aux["logits"], y_norm)
