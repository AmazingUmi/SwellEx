"""Pinned reference counts and model-native input roles for the Q extension."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Sequence


STUDY = "native_q"
PLAN_SCHEMA = "swellex-native-q-data-plan-v1"
DATA_SCHEMA = "swellex-native-q-data-v1"
FS = 1500
RECORD_FRAMES = 6_750_000
# Original fit/train/validation/test, extra support purge, original window seconds.
Q_CONTRACTS = {
    "Q1": (800, 640, 160, 700, 10, 1),
    "Q2": (700, 560, 140, 800, 10, 1),
    "Q3": (800, 560, 160, 700, 0, 9),
    "Q4": (700, 480, 140, 800, 0, 9),
}
MODEL_SECONDS = {"ACA_Author": 1, "LD_Paper": 1, "MTCL_Paper": 2}
GATE_COUNTS = {"train": 32, "validation": 8, "heldout": 8}
SUPPORTED_SUBSAMPLE_STRIDES: tuple[int, ...] = (1, 2, 4, 8)


def compact_int_sha256(values: Sequence[int]) -> str:
    """Return SHA-256 of compact UTF-8 JSON integer array (no whitespace)."""
    items: list[int] = []
    for value in values:
        if type(value) is not int:
            raise ValueError(f"Expected integer element for compact digest, got {type(value).__name__}")
        items.append(value)
    payload = json.dumps(items, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def subsample_chronological_rows(
    rows: Sequence[int],
    centers: Sequence[float],
    ids: Sequence[int],
    stride: int,
) -> list[int]:
    """Deterministically subsample rows by (window_center_s, source_segment_idx) ascending, preserving endpoints."""
    if type(stride) is not int or stride not in SUPPORTED_SUBSAMPLE_STRIDES:
        raise ValueError(
            f"train_subsample_stride must be an integer in {SUPPORTED_SUBSAMPLE_STRIDES}, got {stride!r}"
        )
    count = len(rows)
    if count == 0 or len(centers) != count or len(ids) != count:
        raise ValueError("rows, centers, and ids must be non-empty sequences of equal length")
    row_list: list[int] = []
    center_list: list[float] = []
    id_list: list[int] = []
    for row, center, seg_id in zip(rows, centers, ids, strict=True):
        if type(row) is not int or row < 0:
            raise ValueError(f"Row index must be a nonnegative integer, got {row!r}")
        if type(seg_id) is not int or seg_id < 1:
            raise ValueError(f"source_segment_idx must be a positive integer, got {seg_id!r}")
        if isinstance(center, bool) or not isinstance(center, (int, float)) or not math.isfinite(float(center)):
            raise ValueError(f"window_center_s must be finite, got {center!r}")
        row_list.append(row)
        center_list.append(float(center))
        id_list.append(seg_id)
    if len(set(row_list)) != count or len(set(id_list)) != count:
        raise ValueError("rows and ids must not contain duplicates")
    order = sorted(range(count), key=lambda idx: (center_list[idx], id_list[idx]))
    picked = order[::stride]
    if picked[-1] != order[-1]:
        picked.append(order[-1])
    return [row_list[idx] for idx in picked]
