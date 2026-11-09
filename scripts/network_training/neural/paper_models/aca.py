"""ACA core with native inputs and disclosed compact architecture choices.

Implements Vo et al. (EUSIPCO 2025) energy AGC equations (1)-(2), independent
log-Mel/GCC branches, trainable two-stream mixing, temporal Conformers and MSE.
The paper does not fully specify layer widths; this is NOT its exact 40.5M net.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import nn
import torch.nn.functional as F

from .common import validate_shape_config


class EnergyAGC(nn.Module):
    """Paper equations (1)-(2), energy over all non-batch input dimensions."""

    def __init__(self, target: float = 1.0, alpha: float = 0.2, eps: float = 1e-6):
        super().__init__()
        if not (math.isfinite(target) and target > 0 and math.isfinite(alpha) and 0 <= alpha <= 1):
            raise ValueError("AGC target must be positive and alpha must be in [0,1].")
        self.target, self.alpha, self.eps = float(target), float(alpha), float(eps)

    def forward(self, x):
        energy = x.square().mean(dim=tuple(range(1, x.ndim)), keepdim=True)
        return ((self.target / (energy + self.eps) - 1.0) * self.alpha + 1.0) * x


class _Residual(nn.Module):
    def __init__(self, incoming, outgoing, dropout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False), nn.BatchNorm2d(outgoing), nn.ReLU(),
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False), nn.BatchNorm2d(outgoing),
        )
        self.skip = nn.Identity() if incoming == outgoing else nn.Conv2d(incoming, outgoing, 1, bias=False)
        self.pool = nn.MaxPool2d((2, 2))
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        return self.drop(self.pool(F.relu((self.body(x) + self.skip(x)) / math.sqrt(2.0))))


class _Conformer(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        def ffn():
            return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Dropout(dropout), nn.Linear(2 * width, width), nn.Dropout(dropout))
        self.ff1, self.ff2 = ffn(), ffn()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.conv_norm = nn.LayerNorm(width)
        self.conv_in = nn.Conv1d(width, 2 * width, 1)
        self.conv = nn.Sequential(nn.Conv1d(width, width, 5, padding=2, groups=width), nn.BatchNorm1d(width), nn.SiLU(), nn.Conv1d(width, width, 1), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        q = self.attention_norm(x)
        attended, _ = self.attention(q, q, q, need_weights=False)
        x = x + self.drop(attended)
        x = x + self.conv(F.glu(self.conv_in(self.conv_norm(x).transpose(1, 2)), dim=1)).transpose(1, 2)
        return self.norm(x + 0.5 * self.ff2(x))


class AcaPaperNet(nn.Module):
    DATASET_INPUT_NORM: bool = False
    INPUT_KIND = "aca_native"
    PAPER_STATUS = "native_feature_and_core_operator_adaptation_not_exact_architecture"

    def __init__(self, config):
        super().__init__()
        validate_shape_config(config)
        c = config.base_channels
        if isinstance(c, bool) or not isinstance(c, int) or c < 1 or not 0 <= config.dropout < 1:
            raise ValueError("Invalid ACA width/dropout.")
        if config.mel_channels < 2 or config.gcc_channels != config.mel_channels * (config.mel_channels - 1) // 2:
            raise ValueError("GCC channel count must match all distinct selected-element pairs.")
        width = 4 * c
        if config.num_heads < 1 or width % config.num_heads or config.conformer_layers < 1:
            raise ValueError("Invalid Conformer head/layer configuration.")
        self.mel_channels, self.gcc_channels = config.mel_channels, config.gcc_channels
        self.agc = EnergyAGC(config.agc_target_energy, config.agc_alpha)
        def encoder(channels):
            return nn.Sequential(_Residual(channels, c, config.dropout), _Residual(c, 2*c, config.dropout), _Residual(2*c, width, config.dropout))
        self.mel_encoder, self.gcc_encoder = encoder(config.mel_channels), encoder(config.gcc_channels)
        # Two-by-two cross-stitch mixing is an explicit realization of shared weights.
        self.branch_mix = nn.Parameter(torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=torch.float32))
        self.post_mix = nn.Parameter(torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=torch.float32))
        self.mel_conformer = nn.Sequential(*[_Conformer(width, config.num_heads, config.dropout) for _ in range(config.conformer_layers)])
        self.gcc_conformer = nn.Sequential(*[_Conformer(width, config.num_heads, config.dropout) for _ in range(config.conformer_layers)])
        self.regressor = nn.Sequential(nn.Linear(2*width, width), nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(width, 1))
        self.register_buffer("target_mean_km", torch.tensor(0.0))
        self.register_buffer("target_std_km", torch.tensor(1.0))

    def configure_training(self, train_labels, y_mean, y_std, train_indices=None):
        del train_labels, train_indices
        if not (math.isfinite(y_mean) and math.isfinite(y_std) and y_std > 0):
            raise ValueError("Invalid training-only target statistics.")
        self.target_mean_km.fill_(float(y_mean))
        self.target_std_km.fill_(float(y_std))

    @staticmethod
    def _mix(a, b, weights):
        return weights[0, 0]*a + weights[0, 1]*b, weights[1, 0]*a + weights[1, 1]*b

    def forward_with_aux(self, x):
        if not isinstance(x, Mapping) or "log_mel" not in x or "gcc_phat" not in x:
            raise ValueError("ACA_Paper requires native log_mel and gcc_phat, not SCM-derived substitutes.")
        mel, gcc = x["log_mel"], x["gcc_phat"]
        if mel.ndim != 4 or gcc.ndim != 4 or mel.shape[1] != self.mel_channels or gcc.shape[1] != self.gcc_channels or mel.shape[0] != gcc.shape[0] or mel.shape[-1] != gcc.shape[-1]:
            raise ValueError("ACA native input shapes or frame alignment are invalid.")
        a = self.mel_encoder(self.agc(mel)).mean(dim=2).transpose(1, 2)
        b = self.gcc_encoder(self.agc(gcc)).mean(dim=2).transpose(1, 2)
        a, b = self._mix(a, b, self.branch_mix)
        a, b = self._mix(self.mel_conformer(a), self.gcc_conformer(b), self.post_mix)
        pred = self.regressor(torch.cat((F.relu(a).mean(dim=1), F.relu(b).mean(dim=1)), dim=-1))
        return pred, {"prediction": pred}

    def forward(self, x):
        return self.forward_with_aux(x)[0]

    def compute_loss(self, aux, y_norm, y_km):
        del y_norm
        pred_km = aux["prediction"] * self.target_std_km + self.target_mean_km
        return F.mse_loss(pred_km, y_km)
