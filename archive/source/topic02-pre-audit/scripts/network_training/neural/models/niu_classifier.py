"""Feedforward discrete range-bin classifier (`niu_Classifier`, Niu et al., JASA 2017).

Adapts the classical CSDM feedforward multi-class range localization paradigm to the
unified normalized range-regression contract via `GaussianLabelDistributionHead`:
1. Consumes raw physical HDF5 complex tensors (`DATASET_INPUT_NORM = False`) and applies
   per-sample amplitude compression plus per-sample `LayerNorm` so sample-level CSDM
   structure is preserved without cross-sample dataset z-score distortion.
2. Processes the flattened real/imaginary CSDM or RBD wavefield vector through a 3-layer
   feedforward neural network (`Linear -> LayerNorm -> GELU -> Dropout`) without 2D
   spatial/frequency convolutional priors.
3. Outputs continuous normalized range expectations over `K = 64` discrete range anchors
   (`sigma = 0.08`) while coupling main regression loss with Gaussian KL distribution loss
   statelessly via `forward_with_aux` and `auxiliary_loss`.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .heads import GaussianLabelDistributionHead, complex_sqrt_compress, elements_from_pairs


class NiuClassifierRange(nn.Module):
    """Feedforward discrete-anchor distribution range estimator (`[batch, 1]`)."""

    DATASET_INPUT_NORM: bool = False
    kl_weight: float = 0.15

    def __init__(self, config) -> None:
        super().__init__()
        c = config.base_channels
        if isinstance(c, bool) or not isinstance(c, int) or c < 1:
            raise ValueError(f"base_channels must be a positive integer, got {c!r}.")
        if isinstance(config.input_freq_bins, bool) or not isinstance(config.input_freq_bins, int) or config.input_freq_bins < 1:
            raise ValueError(f"input_freq_bins must be a positive integer, got {config.input_freq_bins!r}.")

        if hasattr(config, "input_elements"):
            if isinstance(config.input_elements, bool) or not isinstance(config.input_elements, int) or config.input_elements < 1:
                raise ValueError(f"RBD input_elements must be a positive integer, got {config.input_elements!r}.")
            rows = config.input_elements
            self.scale_factor = math.sqrt(float(rows))
        elif hasattr(config, "input_pairs"):
            elements = elements_from_pairs(config.input_pairs)
            rows = config.input_pairs
            self.scale_factor = float(elements)
        else:
            raise ValueError("NiuClassifierRange config must declare input_elements or input_pairs.")

        in_dim = 2 * rows * config.input_freq_bins
        h1 = max(16, 8 * c)
        h2 = max(16, 8 * c)
        h3 = max(8, 4 * c)

        self.input_norm = nn.LayerNorm(in_dim)
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(h2, h3),
            nn.LayerNorm(h3),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.head = GaussianLabelDistributionHead(
            h3,
            num_anchors=64,
            anchor_min=-2.2,
            anchor_max=2.2,
            sigma=0.08,
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        xr = x[:, 0] * self.scale_factor
        xi = x[:, 1] * self.scale_factor
        cr, ci = complex_sqrt_compress(xr, xi)
        flat = torch.cat([cr.flatten(start_dim=1), ci.flatten(start_dim=1)], dim=1)
        return self.backbone(self.input_norm(flat))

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
