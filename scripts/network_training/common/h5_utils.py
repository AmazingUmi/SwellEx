"""Shared HDF5 dataset helpers."""

from __future__ import annotations

import glob
from bisect import bisect_left
import math
import random
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import torch


def metadata_layout_axes(h5, x_shape: tuple[int, ...], n_labels: int,
                         feature_name: str, path: Path) -> tuple[int, int, int, int] | None:
    """Resolve declared HDF5 axes before using legacy dimension heuristics.

    axis_order describes logical axes; storage_axis_order describes actual
    h5py order when supplied. Without declarations, complete metadata must
    unambiguously match native or reversed storage; dimension guesses are rejected.
    """
    attrs = h5["/X"].attrs
    if len(x_shape) != 4:
        raise ValueError(f"{path} /X must be four-dimensional, got {x_shape}.")

    def text(value) -> str:
        if hasattr(value, "size") and value.size == 1:
            value = value.item()
        return value.decode("utf-8") if isinstance(value, bytes) else str(value)

    logical = ("sample", feature_name, "frequency", "real_imag")
    if "axis_order" in attrs and text(attrs["axis_order"]) != ",".join(logical):
        raise ValueError(f"{path} /X axis_order must be {','.join(logical)}.")
    feature_key = "/array/depth_m" if feature_name == "element" else "/pair/numerator_element_idx"
    if feature_key not in h5 or "/frequency/freq_hz" not in h5:
        return None
    feature_count = int(h5[feature_key].size)
    frequency_count = int(h5["/frequency/freq_hz"].size)
    logical_shape = (n_labels, feature_count, frequency_count, 2)
    if "storage_axis_order" in attrs:
        stored = tuple(text(attrs["storage_axis_order"]).split(","))
        if len(stored) != 4 or set(stored) != set(logical):
            raise ValueError(f"{path} /X storage_axis_order must declare each logical axis once.")
        axes = tuple(stored.index(axis) for axis in logical)
        if tuple(x_shape[axis] for axis in axes) != logical_shape:
            raise ValueError(f"{path} /X shape {x_shape} disagrees with declared axes and metadata {logical_shape}.")
        return axes
    if tuple(x_shape) == logical_shape == logical_shape[::-1]:
        raise ValueError(f"{path} ambiguous native/reversed axes require storage_axis_order.")
    if tuple(x_shape) == logical_shape:
        return (0, 1, 2, 3)
    if tuple(x_shape) == logical_shape[::-1]:
        return (3, 2, 1, 0)
    raise ValueError(f"{path} /X shape {x_shape} differs from logical {logical_shape} and reversed {logical_shape[::-1]}.")


class HasLabels(Protocol):
    labels: list[float]


def resolve_h5_paths(patterns: Iterable[str], required: bool = True) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            paths.extend(Path(m) for m in matches)
        else:
            path = Path(pattern)
            if path.is_file():
                paths.append(path)
    paths = sorted({p.resolve() for p in paths})
    if required and not paths:
        raise FileNotFoundError(
            "No HDF5 files matched. Pass one or more files or glob patterns with --data."
        )
    return paths


def split_indices(n: int, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    if not math.isfinite(val_fraction) or not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be finite and strictly between 0 and 1.")
    if n < 2:
        raise ValueError("Random training/validation split requires at least two valid samples.")
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_val = min(max(1, int(round(n * val_fraction))), n - 1)
    return indices[n_val:], indices[:n_val]


def blocked_split_indices(
    window_center_s: Sequence[float],
    val_fraction: float,
    val_gap_s: float = 0.0,
) -> tuple[list[int], list[int]]:
    if isinstance(val_fraction, bool) or not math.isfinite(val_fraction) or not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be finite and strictly between 0 and 1.")
    if isinstance(val_gap_s, bool) or not math.isfinite(val_gap_s) or val_gap_s < 0.0:
        raise ValueError("val_gap_s must be finite and nonnegative.")
    count = len(window_center_s)
    if count < 2:
        raise ValueError("Blocked training/validation split requires at least two valid samples.")
    times: list[float] = []
    for value in window_center_s:
        if isinstance(value, bool):
            raise ValueError("window_center_s values must be finite.")
        moment = float(value)
        if not math.isfinite(moment):
            raise ValueError("window_center_s values must be finite.")
        times.append(moment)

    ordered = sorted(range(count), key=lambda idx: (times[idx], idx))
    val_count = min(max(1, int(round(count * val_fraction))), count - 1)
    val_idx = ordered[-val_count:]
    val_start_time = times[val_idx[0]]
    if val_gap_s > 0.0:
        train_idx = [
            idx for idx in ordered[:-val_count]
            if val_start_time - times[idx] >= val_gap_s - 1.0e-9
        ]
    else:
        train_idx = ordered[:-val_count]
    if not train_idx or not val_idx:
        raise ValueError(
            "Blocked validation split left an empty train or validation partition "
            "(reduce val_fraction or val_gap_s)."
        )
    return train_idx, val_idx


def periodic_blocked_split_indices(
    window_center_s: Sequence[float],
    val_fraction: float,
    val_gap_s: float = 0.0,
    num_blocks: int = 5,
    *,
    window_start_s: Sequence[float] | None = None,
    window_stop_s: Sequence[float] | None = None,
) -> tuple[list[int], list[int]]:
    """Keep center-time gaps and, when supplied, disjoint half-open windows.

    The dataset bundle always supplies physical boundaries. Optional boundaries
    retain the center-only helper API for callers operating on abstract times.
    """
    if isinstance(val_fraction, bool) or not math.isfinite(val_fraction) or not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be finite and strictly between 0 and 1.")
    if isinstance(val_gap_s, bool) or not math.isfinite(val_gap_s) or val_gap_s < 0.0:
        raise ValueError("val_gap_s must be finite and nonnegative.")
    if isinstance(num_blocks, bool) or not isinstance(num_blocks, int) or num_blocks < 1:
        raise ValueError("num_blocks must be a positive integer.")
    count = len(window_center_s)
    if count < 2:
        raise ValueError("Periodic blocked training/validation split requires at least two valid samples.")
    times: list[float] = []
    for value in window_center_s:
        if isinstance(value, bool):
            raise ValueError("window_center_s values must be finite.")
        moment = float(value)
        if not math.isfinite(moment):
            raise ValueError("window_center_s values must be finite.")
        times.append(moment)

    boundaries = None
    if window_start_s is not None or window_stop_s is not None:
        if window_start_s is None or window_stop_s is None:
            raise ValueError("Periodic split requires both window_start_s and window_stop_s.")
        if len(window_start_s) != count or len(window_stop_s) != count:
            raise ValueError("Periodic split window boundaries must match window_center_s.")
        boundaries = []
        for start, center, stop in zip(window_start_s, times, window_stop_s):
            if isinstance(start, bool) or isinstance(stop, bool) or start is None or stop is None:
                raise ValueError("Periodic split requires finite physical window boundaries.")
            start, stop = float(start), float(stop)
            if not math.isfinite(start) or not math.isfinite(stop) or not start <= center <= stop or start >= stop:
                raise ValueError("Periodic split requires finite start <= center <= stop and start < stop.")
            boundaries.append((start, stop))

    ordered = sorted(range(count), key=lambda idx: (times[idx], idx))
    val_total = min(max(1, int(round(count * val_fraction))), count - 1)
    train_budget = count - val_total
    blocks = min(num_blocks, val_total, max(1, train_budget // 2))

    val_idx: list[int] = []
    val_intervals: list[tuple[float, float]] = []
    cursor = 0
    for block_idx in range(blocks):
        chunk_len = (count // blocks) + (1 if block_idx < count % blocks else 0)
        val_len = (val_total // blocks) + (1 if block_idx < val_total % blocks else 0)
        chunk = ordered[cursor : cursor + chunk_len]
        cursor += chunk_len
        start_offset = (chunk_len - val_len) // 2 if chunk_len - val_len >= 2 else 1
        block_val = chunk[start_offset : start_offset + val_len]
        val_idx.extend(block_val)
        val_intervals.append((times[block_val[0]], times[block_val[-1]]))

    val_positions = set(val_idx)
    if val_gap_s > 0.0:
        min_gap = val_gap_s - 1.0e-9
        train_idx = [
            idx
            for idx in ordered
            if idx not in val_positions
            and all(times[idx] <= low - min_gap or times[idx] >= high + min_gap for low, high in val_intervals)
        ]
    else:
        train_idx = [idx for idx in ordered if idx not in val_positions]
    if boundaries is not None:
        # Merge real validation supports: center gaps alone cannot guarantee
        # disjoint raw samples for overlapping or variable-duration windows.
        merged: list[tuple[float, float]] = []
        for start, stop in sorted(boundaries[idx] for idx in val_idx):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
            else:
                merged.append((start, stop))
        starts = [start for start, _ in merged]

        def disjoint(idx: int) -> bool:
            start, stop = boundaries[idx]
            before_stop = bisect_left(starts, stop)
            return before_stop == 0 or merged[before_stop - 1][1] <= start

        train_idx = [idx for idx in train_idx if disjoint(idx)]
    if not train_idx or not val_idx:
        raise ValueError(
            "Periodic blocked validation split left an empty train or validation partition "
            "(reduce val_fraction or val_gap_s)."
        )
    return train_idx, val_idx


def subset_labels(dataset: HasLabels, indices: list[int]) -> torch.Tensor:
    values = [dataset.labels[i] for i in indices]
    return torch.tensor(values, dtype=torch.float32).view(-1, 1)
