"""Niu et al. (2019), Table I and Fig. 3, full one-dimensional ResNet hierarchy.

Paper: https://doi.org/10.1121/1.5116016 (author manuscript:
https://arxiv.org/abs/1903.12319). The nine classifiers have independent
parameters. Batch normalization, projection shortcuts, symmetric padding, and
first-convolution downsampling follow the cited ResNet v1 design as explicit
reconstruction choices. The paper does not specify the stem/stage strides.
No SwellEx frequency, geometry, class grid, or fitting policy is implied here.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import Tensor, nn


COARSE = "coarse"
EXPERT_ROLES = tuple((f"range_{index}", f"depth_{index}") for index in range(1, 5))
ROLES = (COARSE, *(role for pair in EXPERT_ROLES for role in pair))
STAGE_WIDTHS = (64, 128, 256, 512)
STAGE_BLOCKS = (3, 4, 6, 3)


@dataclass(frozen=True)
class Niu2019Geometry:
    frequency_bins: int
    stem_stride: int
    stage_strides: tuple[int, int, int, int]

    def __post_init__(self):
        if type(self.frequency_bins) is not int or self.frequency_bins < 2:
            raise ValueError("Niu2019 requires at least two magnitude frequencies.")
        if (type(self.stem_stride) is not int or self.stem_stride not in (1, 2)
                or not isinstance(self.stage_strides, tuple) or len(self.stage_strides) != 4
                or any(type(stride) is not int or stride not in (1, 2) for stride in self.stage_strides)):
            raise ValueError("Explicit stem and four stage strides must each be 1 or 2.")


@dataclass(frozen=True)
class Niu2019ClassAxes:
    coarse_range_edges_km: tuple[float, float, float, float, float]
    fine_range_km: tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]
    depth_m: tuple[float, ...]

    def __post_init__(self):
        if len(self.coarse_range_edges_km) != 5 or len(self.fine_range_km) != 4:
            raise ValueError("Niu2019 requires four coarse intervals and four fine range axes.")
        for axis in (self.coarse_range_edges_km, self.depth_m, *self.fine_range_km):
            if (not isinstance(axis, tuple) or len(axis) < 2
                    or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in axis)
                    or any(left >= right for left, right in zip(axis, axis[1:]))):
                raise ValueError("Class axes must have at least two finite, nonnegative, strictly increasing values.")
        for index, axis in enumerate(self.fine_range_km):
            low, high = self.coarse_range_edges_km[index:index + 2]
            if axis[0] > low or axis[-1] < high:
                raise ValueError(f"Fine range axis {index + 1} must cover its entire coarse interval.")

    def class_counts(self) -> dict[str, int]:
        counts = {COARSE: len(EXPERT_ROLES)}
        for axis, (range_role, depth_role) in zip(self.fine_range_km, EXPERT_ROLES, strict=True):
            counts[range_role] = len(axis)
            counts[depth_role] = len(self.depth_m)
        return counts

    def coarse_classes(self, ranges_km: Tensor) -> Tensor:
        """Classify physical labels with half-open interior intervals and an inclusive final edge."""
        if not ranges_km.is_floating_point():
            raise ValueError("Coarse physical range labels must use a floating-point tensor.")
        edges = ranges_km.new_tensor(self.coarse_range_edges_km)
        if not torch.all(torch.isfinite(ranges_km) & (ranges_km >= edges[0]) & (ranges_km <= edges[-1])):
            raise ValueError("A physical range label is outside the explicit coarse search domain.")
        return torch.bucketize(ranges_km.contiguous(), edges[1:-1], right=True)


class _Bottleneck(nn.Module):
    def __init__(self, in_channels: int, width: int, stride: int):
        super().__init__()
        out_channels = 4 * width
        self.conv1 = nn.Conv1d(in_channels, width, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm1d(width)
        self.conv2 = nn.Conv1d(width, width, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(width)
        self.conv3 = nn.Conv1d(width, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(out_channels)
        self.activation = nn.ReLU()
        self.shortcut = nn.Identity()
        if in_channels != out_channels or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x: Tensor) -> Tensor:
        residual = self.activation(self.bn1(self.conv1(x)))
        residual = self.activation(self.bn2(self.conv2(residual)))
        residual = self.bn3(self.conv3(residual))
        return self.activation(residual + self.shortcut(x))


class Niu2019ResNet50(nn.Module):
    """A complete Table I classifier with logits suitable for mean cross-entropy."""

    def __init__(self, geometry: Niu2019Geometry, classes: int):
        super().__init__()
        if type(classes) is not int or classes < 2:
            raise ValueError("Each Niu2019 classifier needs at least two physical classes.")
        self.geometry = geometry
        self.classes = classes
        self.stem = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, stride=geometry.stem_stride, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        stages = []
        in_channels = 64
        for width, blocks, stride in zip(STAGE_WIDTHS, STAGE_BLOCKS, geometry.stage_strides, strict=True):
            stages.append(nn.Sequential(
                _Bottleneck(in_channels, width, stride),
                *(_Bottleneck(width * 4, width, 1) for _ in range(blocks - 1)),
            ))
            in_channels = width * 4
        self.stages = nn.Sequential(*stages)
        self.average_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(in_channels, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv1d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, magnitude: Tensor) -> Tensor:
        if (magnitude.ndim != 3 or tuple(magnitude.shape[1:]) != (1, self.geometry.frequency_bins)
                or not magnitude.is_floating_point()):
            raise ValueError(f"Expected floating-point magnitude [batch,1,{self.geometry.frequency_bins}].")
        return self.classifier(self.average_pool(self.stages(self.stem(magnitude))).flatten(1))

    def probabilities(self, magnitude: Tensor) -> Tensor:
        return self(magnitude).softmax(dim=1)


def build_classifier(role: str, geometry: Niu2019Geometry, axes: Niu2019ClassAxes) -> Niu2019ResNet50:
    """Construct one independently trainable network for the requested Table III role."""
    if role not in ROLES:
        raise ValueError(f"Unknown Niu2019 network role: {role!r}")
    return Niu2019ResNet50(geometry, axes.class_counts()[role])


class Niu2019Prediction(NamedTuple):
    coarse_class: Tensor
    range_km: Tensor
    depth_m: Tensor


def _classify(classifier: nn.Module, magnitude: Tensor, classes: int) -> Tensor:
    logits = classifier(magnitude)
    if logits.shape != (magnitude.shape[0], classes) or not torch.isfinite(logits).all():
        raise ValueError(f"Expected finite [batch,{classes}] Niu2019 logits.")
    return logits.argmax(dim=1)


@torch.inference_mode()
def route_predictions(magnitude: Tensor, classifiers: Mapping[str, nn.Module],
                      axes: Niu2019ClassAxes) -> Niu2019Prediction:
    """Dispatch each row only to the range and depth experts for its coarse prediction."""
    if set(classifiers) != set(ROLES):
        raise ValueError("Routing requires all nine independently fitted classifier roles.")
    if any(model.training for model in classifiers.values()):
        raise ValueError("Set all nine classifiers to evaluation mode before routing.")
    coarse = _classify(classifiers[COARSE], magnitude, len(EXPERT_ROLES))
    range_km = magnitude.new_empty(coarse.shape)
    depth_m = magnitude.new_empty(coarse.shape)
    depth_axis = magnitude.new_tensor(axes.depth_m)
    for index, (range_role, depth_role) in enumerate(EXPERT_ROLES):
        rows = torch.where(coarse == index)[0]
        if rows.numel() == 0:
            continue
        spectra = magnitude.index_select(0, rows)
        range_axis = magnitude.new_tensor(axes.fine_range_km[index])
        range_ids = _classify(classifiers[range_role], spectra, len(range_axis))
        depth_ids = _classify(classifiers[depth_role], spectra, len(depth_axis))
        range_km.index_copy_(0, rows, range_axis[range_ids])
        depth_m.index_copy_(0, rows, depth_axis[depth_ids])
    return Niu2019Prediction(coarse, range_km, depth_m)
