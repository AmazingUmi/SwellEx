"""Project energy/phase frequency-Conformer variant (`aca_ResConformer`).

Vo et al. (EUSIPCO 2025, pp. 236-240) supplies architectural inspiration, not a
faithful implementation claim. This model uses normalized SCM diagonal log values
or RBD element log-power, soft-whitened offset/lag phase maps, a learned per-frequency
affine/envelope gate, compact real residual branches, spatial means, and two
frequency-sequence Conformer blocks with attention/mean pooling.

These derived maps are not raw-audio Log-Mel and GCC-PHAT, and the learned gate is
not Vo's energy-AGC formula. Widths and fusion are project choices; source-level
robustness and physical invariance require separate evidence. The `ACA_Paper`
registration supplies a distinct native-feature core adaptation. Neither path
alone establishes the paper's complete domain-adaptation result.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F_nn

from .heads import build_lag_tables, build_pair_map, elements_from_pairs, soft_whiten_phase


class LearnablePerFreqAGC(nn.Module):
    """Project affine/envelope gate; not the ACA paper's energy-AGC formula."""

    def __init__(self, freq_bins: int) -> None:
        super().__init__()
        self.freq_bins = int(freq_bins)
        self.freq_gain = nn.Parameter(torch.ones(1, 1, self.freq_bins))
        self.freq_bias = nn.Parameter(torch.zeros(1, 1, self.freq_bins))
        self.envelope_gate = nn.Sequential(
            nn.Conv1d(2, 8, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(8, 2, kernel_size=1),
        )

    def forward(self, log_power: torch.Tensor) -> torch.Tensor:
        # log_power: [B, E, F]
        b, _, f = log_power.shape
        if f != self.freq_bins:
            raise ValueError(f"Expected {self.freq_bins} frequency bins in AGC, got {f}.")
        mu = log_power.mean(dim=1, keepdim=True)
        std = log_power.std(dim=1, unbiased=False, keepdim=True).clamp_min(1.0e-4)
        centered = (log_power - mu) / std

        env_stats = torch.cat([mu, std], dim=1)  # [B, 2, F]
        dyn = self.envelope_gate(env_stats)  # [B, 2, F]
        gate = torch.sigmoid(dyn[:, 0:1, :])
        shift = 0.25 * torch.tanh(dyn[:, 1:2, :])
        calibrated = gate * (centered * self.freq_gain + self.freq_bias) + shift
        return torch.stack([centered, calibrated], dim=1)  # [B, 2, E, F]


class _ScmEnergyPhaseStem(nn.Module):
    """Extract diagonal log-power `[B, E, F]` and soft-whitened real cos/sin phase `[B, 10, E, F]`."""

    phase_offsets: tuple[int, ...] = (1, 2, 4, 8)
    phase_channels: int = 10

    def __init__(self, input_pairs: int) -> None:
        super().__init__()
        elements = elements_from_pairs(input_pairs)
        self.elements = elements
        pair_map = build_pair_map(elements)
        diag_idx = pair_map[torch.arange(elements), torch.arange(elements)]
        self.register_buffer("diag_pair_idx", diag_idx, persistent=False)

        lag_i, lag_j, lag_weights = build_lag_tables(elements)
        self.register_buffer("lag_pair_idx", pair_map[lag_i, lag_j].reshape(-1), persistent=False)
        self.register_buffer("lag_weights", lag_weights, persistent=False)

        for offset in self.phase_offsets:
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
        xr = x[:, 0] * scale_e
        xi = x[:, 1] * scale_e

        diag_power = torch.clamp(xr.index_select(1, self.diag_pair_idx), min=0.0)
        log_power = torch.log(diag_power + 1.0e-6)  # [B, E, F]

        phase_maps: list[torch.Tensor] = []
        for offset in self.phase_offsets:
            offset_idx = getattr(self, f"offset_pair_idx_{offset}")
            if offset_idx.numel() > 0:
                cr, ci = soft_whiten_phase(
                    xr.index_select(1, offset_idx),
                    xi.index_select(1, offset_idx),
                )
                if offset > 0:
                    cr = F_nn.pad(cr, (0, 0, 0, offset))
                    ci = F_nn.pad(ci, (0, 0, 0, offset))
            else:
                cr = x.new_zeros((b, e, f))
                ci = x.new_zeros((b, e, f))
            phase_maps.extend([cr, ci])

        lag_r = (xr.index_select(1, self.lag_pair_idx).view(b, e, e, f) * self.lag_weights).sum(dim=2)
        lag_i = (xi.index_select(1, self.lag_pair_idx).view(b, e, e, f) * self.lag_weights).sum(dim=2)
        lag_cos, lag_sin = soft_whiten_phase(lag_r, lag_i)
        phase_maps.extend([lag_cos, lag_sin])
        return log_power, torch.stack(phase_maps, dim=1)


class _RbdEnergyPhaseStem(nn.Module):
    """Extract RBD element log-power `[B, E, F]` and soft-whitened cos/sin phase `[B, 10, E, F]`."""

    phase_offsets: tuple[int, ...] = (1, 2, 4, 8)
    phase_channels: int = 10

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
        xr = x[:, 0] * scale_e
        xi = x[:, 1] * scale_e

        power = xr.square() + xi.square()
        log_power = torch.log(power + 1.0e-6)

        phase_maps: list[torch.Tensor] = []
        for offset in self.phase_offsets:
            if offset < e:
                r1, i1 = xr[:, : e - offset, :], xi[:, : e - offset, :]
                r2, i2 = xr[:, offset:, :], xi[:, offset:, :]
                cr, ci = soft_whiten_phase(r1 * r2 + i1 * i2, i1 * r2 - r1 * i2)
                cr = F_nn.pad(cr, (0, 0, 0, offset))
                ci = F_nn.pad(ci, (0, 0, 0, offset))
            else:
                cr = torch.zeros_like(xr)
                ci = torch.zeros_like(xi)
            phase_maps.extend([cr, ci])

        gi_r = xr.index_select(1, self.lag_i_flat).view(b, e, e, f)
        gi_i = xi.index_select(1, self.lag_i_flat).view(b, e, e, f)
        gj_r = xr.index_select(1, self.lag_j_flat).view(b, e, e, f)
        gj_i = xi.index_select(1, self.lag_j_flat).view(b, e, e, f)
        lag_r = ((gi_r * gj_r + gi_i * gj_i) * self.lag_weights).sum(dim=2)
        lag_i = ((gi_i * gj_r - gi_r * gj_i) * self.lag_weights).sum(dim=2)
        lag_cos, lag_sin = soft_whiten_phase(lag_r, lag_i)
        phase_maps.extend([lag_cos, lag_sin])
        return log_power, torch.stack(phase_maps, dim=1)


class RealResBlock2d(nn.Module):
    """Pure real-valued 2D residual block preserving frequency resolution when `stride=(s, 1)`."""

    def __init__(self, in_channels: int, out_channels: int, stride: tuple[int, int]) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != (1, 1) or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class ConformerBlock(nn.Module):
    """Lightweight Macaron-FFN + MHSA + 1D depthwise-separable Conv Conformer block."""

    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        d_ff = 2 * d_model
        self.ffn1_norm = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        self.mhsa_norm = nn.LayerNorm(d_model)
        self.mhsa = nn.MultiheadAttention(d_model, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.mhsa_drop = nn.Dropout(dropout)

        self.conv_norm = nn.LayerNorm(d_model)
        self.pw_in = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.conv_bn = nn.BatchNorm1d(d_model)
        self.pw_out = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.conv_drop = nn.Dropout(dropout)

        self.ffn2_norm = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, F, D]
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))

        qkv = self.mhsa_norm(x)
        attn_out, _ = self.mhsa(qkv, qkv, qkv, need_weights=False)
        x = x + self.mhsa_drop(attn_out)

        conv_in = self.conv_norm(x).transpose(1, 2)  # [B, D, F]
        gated = F_nn.glu(self.pw_in(conv_in), dim=1)  # [B, D, F]
        dw = F_nn.silu(self.conv_bn(self.dw_conv(gated)))
        conv_out = self.pw_out(dw).transpose(1, 2)  # [B, F, D]
        x = x + self.conv_drop(conv_out)

        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        return self.final_norm(x)


class AcaResConformer(nn.Module):
    """Project derived energy/phase + frequency-Conformer regressor (`[batch, 1]`)."""

    DATASET_INPUT_NORM: bool = False

    def __init__(self, config) -> None:
        super().__init__()
        c = config.base_channels
        if isinstance(c, bool) or not isinstance(c, int) or c < 1:
            raise ValueError(f"base_channels must be a positive integer, got {c!r}.")
        if isinstance(config.input_freq_bins, bool) or not isinstance(config.input_freq_bins, int) or config.input_freq_bins < 1:
            raise ValueError(f"input_freq_bins must be a positive integer, got {config.input_freq_bins!r}.")

        if hasattr(config, "input_elements"):
            self.stem: _RbdEnergyPhaseStem | _ScmEnergyPhaseStem = _RbdEnergyPhaseStem(config.input_elements)
        elif hasattr(config, "input_pairs"):
            self.stem = _ScmEnergyPhaseStem(config.input_pairs)
        else:
            raise ValueError("AcaResConformer config must declare input_elements or input_pairs.")

        self.agc = LearnablePerFreqAGC(config.input_freq_bins)
        c2 = 2 * c
        self.energy_encoder = nn.Sequential(
            RealResBlock2d(2, c, stride=(1, 1)),
            RealResBlock2d(c, c2, stride=(2, 1)),
            RealResBlock2d(c2, c2, stride=(2, 1)),
        )
        self.phase_encoder = nn.Sequential(
            RealResBlock2d(self.stem.phase_channels, c, stride=(1, 1)),
            RealResBlock2d(c, c2, stride=(2, 1)),
            RealResBlock2d(c2, c2, stride=(2, 1)),
        )

        num_heads = 4
        d_model = max(num_heads, ((3 * c + num_heads - 1) // num_heads) * num_heads)
        self.seq_proj = nn.Sequential(
            nn.Linear(4 * c, d_model),
            nn.LayerNorm(d_model),
        )
        self.conformer = nn.Sequential(
            ConformerBlock(d_model, num_heads=num_heads, dropout=config.dropout),
            ConformerBlock(d_model, num_heads=num_heads, dropout=config.dropout),
        )
        attn_hidden = max(4, d_model // 2)
        self.attn_gate = nn.Sequential(
            nn.Linear(d_model, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1),
        )
        self.regressor = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        log_power, phase_maps = self.stem(x)
        energy_feat = self.energy_encoder(self.agc(log_power)).mean(dim=2)  # [B, 2C, F]
        phase_feat = self.phase_encoder(phase_maps).mean(dim=2)  # [B, 2C, F]
        seq = torch.cat([energy_feat, phase_feat], dim=1).transpose(1, 2)  # [B, F, 4C]
        seq = self.conformer(self.seq_proj(seq))  # [B, F, D]

        weights = torch.softmax(self.attn_gate(seq), dim=1)  # [B, F, 1]
        attn_pooled = torch.sum(weights * seq, dim=1)
        mean_pooled = seq.mean(dim=1)
        return self.regressor(torch.cat([attn_pooled, mean_pooled], dim=1))
