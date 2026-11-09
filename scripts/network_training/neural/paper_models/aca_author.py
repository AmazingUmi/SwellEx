"""Historical ACA architecture candidate from the author's public ACA_DTNET1.

Reference: https://github.com/qtvo93/spiking-nw-ssl/blob/da7e9329c93622ee87a7ba095075afd85b3ecca5/underwater-ssl/aca_dtnet/model.py
The historical source configuration has 40,502,545 parameters, including its
unused linear layer, matching the parameter count reported in the paper.
This candidate accepts the caller's training seed and does not reset global
RNG state inside its constructor. The published experiment's input dataset,
preprocessing and training protocol require separate evidence.

MIT License

Copyright (c) 2024 Quoc Thinh Vo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from scripts.network_training.neural.paper_models.common import validate_shape_config
from scripts.network_training.neural.paper_models.conformer_032 import Conformer032
from .author_configs import ACA_AUTHOR_STAGE as _AUTHOR_STAGE, AcaAuthorConfig


_MEL_CHANNELS = 21
_GCC_CHANNELS = 210
_FRAMES = 75
_BINS = 64
_WIDTHS = (64, 128, 256, 512)


class _ResidualStage(nn.Module):
    def __init__(self, incoming: int, outgoing: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False), nn.BatchNorm2d(outgoing)
        )
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(outgoing)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(features)) + self.projection(x))


def _encoder(incoming: int) -> nn.ModuleList:
    return nn.ModuleList(_ResidualStage(a, b) for a, b in zip((incoming, *_WIDTHS[:-1]), _WIDTHS))


def _joint_gain(mel: torch.Tensor, gcc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch = mel.shape[0]
    mel_frames = mel.transpose(1, 2).reshape(batch, _FRAMES, _MEL_CHANNELS * _BINS)
    gcc_frames = gcc.transpose(1, 2).reshape(batch, _FRAMES, _GCC_CHANNELS * _BINS)
    packed = torch.cat((mel_frames, gcc_frames), dim=-1)
    gain = 1.0 / (packed.square().mean(dim=-1, keepdim=True) + 1.0e-6)
    adjusted = packed * gain * 0.2 + packed * 0.8
    mel_frames, gcc_frames = adjusted.split((_MEL_CHANNELS * _BINS, _GCC_CHANNELS * _BINS), dim=-1)
    return (
        mel_frames.contiguous().reshape(batch, _FRAMES, _MEL_CHANNELS, _BINS).transpose(1, 2),
        gcc_frames.contiguous().reshape(batch, _FRAMES, _GCC_CHANNELS, _BINS).transpose(1, 2),
    )


def _cross_stitch(
    mel: torch.Tensor, gcc: torch.Tensor, weights: torch.Tensor, *, channel_axis: int
) -> tuple[torch.Tensor, torch.Tensor]:
    broadcast_shape = [1] * mel.ndim
    broadcast_shape[channel_axis] = weights.shape[0]
    updated_mel = weights[:, 0, 0].reshape(broadcast_shape) * mel + weights[:, 0, 1].reshape(broadcast_shape) * gcc
    # The source uses the already updated Mel stream in its GCC update.
    updated_gcc = weights[:, 1, 0].reshape(broadcast_shape) * updated_mel + weights[:, 1, 1].reshape(broadcast_shape) * gcc
    return updated_mel, updated_gcc


class AcaAuthorNet(nn.Module):
    DATASET_INPUT_NORM: bool = False
    INPUT_KIND = "aca_author_native"
    PAPER_STATUS = _AUTHOR_STAGE

    def __init__(self, config: AcaAuthorConfig):
        super().__init__()
        if validate_shape_config(config) != _MEL_CHANNELS:
            raise ValueError("Historical ACA requires the full 21-element SCM carrier.")
        if config.stage != _AUTHOR_STAGE:
            raise ValueError(f"Historical ACA candidate requires stage={_AUTHOR_STAGE!r}.")
        self.mel_encoder = _encoder(_MEL_CHANNELS)
        self.gcc_encoder = _encoder(_GCC_CHANNELS)
        self.pools = nn.ModuleList(nn.MaxPool2d(size) for size in ((5, 4), (1, 4), (1, 2), (1, 1)))
        self.dropout = nn.Dropout2d(p=0.05)
        self.stitch = nn.ParameterList(
            nn.Parameter(torch.empty(width, 2, 2).uniform_(0.1, 0.9))
            for width in (128, 256, 512, 512)
        )
        self.mel_conformer = Conformer032()
        self.gcc_conformer = Conformer032()
        # Present in the historical parameter state but never used in forward.
        self.fc = nn.Linear(512, 128)
        self.fc_combined = nn.Linear(512, 1)
        self.fc_singleton = nn.Linear(15, 1)
        self.register_buffer("target_mean_km", torch.tensor(0.0))
        self.register_buffer("target_std_km", torch.tensor(1.0))

    def configure_training(self, train_labels, y_mean, y_std, train_indices=None):
        del train_labels, train_indices
        if not (math.isfinite(y_mean) and math.isfinite(y_std) and y_std > 0):
            raise ValueError("Historical ACA requires finite training-only target statistics and positive scale.")
        self.target_mean_km.fill_(float(y_mean))
        self.target_std_km.fill_(float(y_std))

    def _predict_km(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if not isinstance(inputs, Mapping):
            raise ValueError("Historical ACA requires a native log_mel/gcc_phat mapping.")
        mel, gcc = inputs.get("log_mel"), inputs.get("gcc_phat")
        if (
            not isinstance(mel, torch.Tensor) or not isinstance(gcc, torch.Tensor)
            or mel.shape[1:] != (_MEL_CHANNELS, _FRAMES, _BINS)
            or gcc.shape[1:] != (_GCC_CHANNELS, _FRAMES, _BINS)
            or mel.shape[0] != gcc.shape[0] or mel.shape[0] == 0
            or not mel.is_floating_point() or not gcc.is_floating_point()
            or mel.dtype != gcc.dtype or mel.device != gcc.device
        ):
            raise ValueError("Historical ACA expects aligned real [B,21,75,64] Mel and [B,210,75,64] GCC.")

        mel, gcc = _joint_gain(mel, gcc)
        mel = self.pools[0](self.mel_encoder[0](mel))
        gcc = self.pools[0](self.gcc_encoder[0](gcc))
        for index in range(1, len(self.pools)):
            pool = self.pools[index]
            mel, gcc = _cross_stitch(
                self.mel_encoder[index](mel), self.gcc_encoder[index](gcc),
                self.stitch[index - 1], channel_axis=1,
            )
            mel, gcc = self.dropout(pool(mel)), self.dropout(pool(gcc))

        mel = self.pools[2](mel).transpose(1, 2).contiguous().flatten(2)
        gcc = self.pools[2](gcc).transpose(1, 2).contiguous().flatten(2)
        mel, gcc = _cross_stitch(self.mel_conformer(mel), self.gcc_conformer(gcc), self.stitch[3], channel_axis=2)
        fused = mel.sigmoid() + gcc.tanh()
        return self.fc_singleton(self.fc_combined(fused).squeeze(-1))

    def forward_with_aux(self, inputs: Mapping[str, torch.Tensor]):
        prediction_km = self._predict_km(inputs)
        prediction_norm = (prediction_km - self.target_mean_km) / self.target_std_km
        return prediction_norm, {"prediction_km": prediction_km}

    def forward(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.forward_with_aux(inputs)[0]

    def compute_loss(self, aux, y_norm, y_km) -> torch.Tensor:
        del y_norm
        return F.mse_loss(aux["prediction_km"], y_km)
