"""Read the prepared single-hydrophone MAG HDF5 contract for Niu2019."""
from __future__ import annotations

from dataclasses import dataclass
import json

import h5py
import numpy as np
import torch
from torch import Tensor

from scripts.data_processing.niu2019_contract import NORMALIZATION, input_signature
from scripts.network_training.neural.paper_models.niu2019 import COARSE, EXPERT_ROLES, Niu2019ClassAxes, Niu2019Geometry


SCHEMA = "swellex-niu2019-mag-v1"
PHYSICAL_PLAN_SHA256 = "4a754f32f13b84297ab3e867ab701f99e83108a5b5475b14e0f7d88a8c9d4a2a"
FREQUENCIES = tuple(range(200, 401))
RANGE_KM = tuple(index / 10 for index in range(5, 101))
DEPTH_M = tuple(range(2, 61, 2))
AXES = Niu2019ClassAxes(
    (.5, 2.5, 5, 7.5, 10),
    tuple(tuple(index / 10 for index in range(low, high + 1))
          for low, high in ((5, 30), (20, 55), (45, 80), (70, 100))),
    DEPTH_M,
)
# ResNet v1-derived choices, recorded in every checkpoint and fit summary.
GEOMETRY = Niu2019Geometry(len(FREQUENCIES), stem_stride=2, stage_strides=(1, 2, 2, 2))
ENVIRONMENTS = {
    "train": tuple(f"env-{index:03d}" for index in range(16)),
    "val": tuple(f"env-{index:03d}" for index in range(16, 20)),
    "test": tuple(f"env-{index:03d}" for index in range(20, 24)),
}
COORDINATES_PER_ENVIRONMENT = len(RANGE_KM) * len(DEPTH_M)


@dataclass(frozen=True)
class SimulationRows:
    features: Tensor
    range_km: Tensor
    depth_m: Tensor
    environments: list[str]
    coordinate_ids: list[str]


@dataclass(frozen=True)
class MeasuredRows:
    features: Tensor
    range_km: np.ndarray
    nominal_depth_m: float
    segment_indices: list[int]
    center_s: list[float]
    event_ids: list[str]
    group_ids: list[str]
    shape_hypotheses: list[str]
    label_provenance: dict


def _required_fields(h5: h5py.File, expected: dict) -> None:
    for field, value in expected.items():
        if h5.attrs.get(field) != value:
            raise ValueError(f"{h5.filename}: invalid MAG identity field {field!r}.")


def validate_mag(h5: h5py.File, *, domain: str, role: str) -> dict:
    _required_fields(h5, {"schema": SCHEMA, "pack": "base_pack", "method": "MAG", "model_family": "Niu2019",
                          "domain": domain, "role": role})
    freq = h5["frequency/freq_hz"]
    if freq.shape != (len(FREQUENCIES),) or freq.dtype != np.dtype("float64") or not np.array_equal(freq[:], FREQUENCIES):
        raise ValueError(f"{h5.filename}: expected all 201 frequency bins at 200–400 Hz, with 1 Hz spacing.")
    signature = input_signature(freq[:])
    if (json.loads(h5.attrs["input_signature_json"]) != signature
            or json.loads(h5.attrs["normalization_policy_json"]) != NORMALIZATION):
        raise ValueError(f"{h5.filename}: MAG receiver/physical-axis or Eq. 3/4 normalization mismatch.")
    features, raw = h5["X"], h5["raw_magnitude"]
    if (features.ndim != 2 or not features.shape[0] or features.shape[1] != len(FREQUENCIES)
            or features.dtype != np.dtype("float32") or raw.dtype != features.dtype or raw.shape != features.shape):
        raise ValueError(f"{h5.filename}: MAG and raw magnitude require float32 [sample,frequency].")
    return signature


def simulation_indices(h5: h5py.File) -> dict[str, slice]:
    _required_fields(h5, {"profile": "formal", "physical_plan_sha256": PHYSICAL_PLAN_SHA256, "source_noise_added": False})
    expected_total = sum(map(len, ENVIRONMENTS.values())) * COORDINATES_PER_ENVIRONMENT
    if h5["X"].shape[0] != expected_total or h5["pressure"].shape != h5["X"].shape or h5["pressure"].dtype != np.dtype("complex64"):
        raise ValueError("Niu2019 requires the complete formal 24-environment MAG bank with complex FIELD provenance.")
    splits = {}
    start = 0
    for role, environments in ENVIRONMENTS.items():
        dataset = h5[f"split/{role}_indices"]
        stop = start + len(environments) * COORDINATES_PER_ENVIRONMENT
        if (dataset.dtype != np.dtype("int64") or dataset.shape != (stop - start,)
                or not np.array_equal(dataset[:], np.arange(start, stop))):
            raise ValueError(f"Invalid ordered/disjoint Niu2019 {role} simulation indices.")
        splits[role] = slice(start, stop)
        start = stop
    return splits


def _normalized_rows(h5: h5py.File, rows) -> Tensor:
    x = h5["X"][rows]
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise ValueError(f"{h5.filename}: stored normalized MAG is nonfinite or outside [0,1].")
    return torch.from_numpy(x).unsqueeze(1)


def _labels(h5: h5py.File, field: str, rows) -> np.ndarray:
    dataset = h5[field]
    if dataset.shape != (h5["X"].shape[0], 1) or dataset.dtype != np.dtype("float32"):
        raise ValueError(f"{h5.filename}: expected float32 [sample,1] labels in {field}.")
    values = dataset[rows, 0]
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError(f"{h5.filename}: nonfinite or nonpositive labels in {field}.")
    return values


def _text_rows(h5: h5py.File, field: str, rows) -> list[str]:
    dataset = h5[field]
    if dataset.shape != (h5["X"].shape[0],) or h5py.check_string_dtype(dataset.dtype) is None:
        raise ValueError(f"{h5.filename}: {field} must be a string vector.")
    values = dataset.asstr()[rows].tolist()
    if any(not value.strip() for value in values):
        raise ValueError(f"{h5.filename}: empty identity in {field}.")
    return values


def class_indices(values: Tensor, support: tuple[float, ...]) -> Tensor:
    """Resolve grid-valued float32 simulation labels without clamping or interpolation."""
    axis = values.new_tensor(support)
    nearest = (values[:, None] - axis[None, :]).abs().argmin(dim=1)
    if not torch.allclose(values, axis[nearest], rtol=0, atol=1e-5):
        raise ValueError("Simulation label differs from its frozen physical class axis.")
    return nearest


def simulation_rows(h5: h5py.File, role: str, rows: slice) -> SimulationRows:
    """Read only the named source partition, with exact environment/coordinate coverage."""
    ranges = torch.from_numpy(_labels(h5, "y_range_km", rows))
    depths = torch.from_numpy(_labels(h5, "source_depth_m", rows))
    ids = _text_rows(h5, "environment_id", rows)
    coordinates = _text_rows(h5, "coordinate_id", rows)
    expected_ids = ENVIRONMENTS[role]
    if set(ids) != set(expected_ids):
        raise ValueError(f"Wrong simulation environments in partition {role}.")
    range_ids = class_indices(ranges, RANGE_KM).tolist()
    depth_ids = class_indices(depths, DEPTH_M).tolist()
    actual = set()
    for env, coordinate, r, d in zip(ids, coordinates, range_ids, depth_ids, strict=True):
        if coordinate != f"depth-{d:03d}-range-{r:03d}" or (env, coordinate) in actual:
            raise ValueError(f"Wrong or duplicate simulation coordinate in partition {role}.")
        actual.add((env, coordinate))
    if len(actual) != len(expected_ids) * COORDINATES_PER_ENVIRONMENT:
        raise ValueError(f"Simulation coordinate coverage is incomplete for partition {role}.")
    return SimulationRows(_normalized_rows(h5, rows), ranges, depths, ids, coordinates)


def classifier_rows(rows: SimulationRows, role: str) -> tuple[Tensor, Tensor]:
    """Use each expert's overlapping true-range training support, independently of coarse predictions."""
    if role == COARSE:
        indices = torch.arange(len(rows.range_km))
        return indices, AXES.coarse_classes(rows.range_km)
    for axis, (range_role, depth_role) in zip(AXES.fine_range_km, EXPERT_ROLES, strict=True):
        if role in (range_role, depth_role):
            indices = torch.where((rows.range_km >= axis[0]) & (rows.range_km <= axis[-1]))[0]
            values, support = (rows.range_km, axis) if role == range_role else (rows.depth_m, AXES.depth_m)
            return indices, class_indices(values[indices], support)
    raise ValueError(f"Unknown Niu2019 classifier role: {role!r}")


def measured_rows(h5: h5py.File) -> MeasuredRows:
    """Read frozen measured chirps and their separate range and nominal-depth proxies."""
    count = h5["X"].shape[0]
    labels = _labels(h5, "y_range_km", slice(None))
    nominal = _labels(h5, "nominal_source_depth_m", slice(None))
    if np.any(nominal != 54) or "source_depth_m" in h5:
        raise ValueError("Measured depth uses the documented 54 m nominal proxy only.")
    indices = h5["split/source_segment_idx"][:]
    starts = h5["time/window_start_s"][:]
    stops = h5["time/window_stop_s"][:]
    centers = h5["time/window_center_s"][:]
    if (count != 36 or any(values.shape != (count,) for values in (indices, starts, stops, centers))
            or indices.dtype != np.dtype("int64") or not np.array_equal(indices, np.arange(1, count + 1))
            or any(not np.isfinite(values).all() for values in (starts, stops, centers))
            or np.any(starts < 0) or np.any(stops[:-1] > starts[1:])
            or not np.allclose(stops - starts, 7.0, rtol=0, atol=1e-9)
            or not np.allclose(centers, (starts + stops) / 2, rtol=0, atol=1e-9)):
        raise ValueError("Measured chirps require ordered positive source IDs and complete receiver-time capture supports.")
    events = _text_rows(h5, "event/event_id", slice(None))
    groups = _text_rows(h5, "event/group_id", slice(None))
    shapes = _text_rows(h5, "event/chirp_shape", slice(None))
    provenance = {"range": str(h5.attrs["range_label_semantics"]), "depth": str(h5.attrs["depth_label_semantics"])}
    if len(set(events)) != count or not all(value.strip() for value in provenance.values()):
        raise ValueError("Measured Niu2019 holdout requires unique event identities and explicit label semantics.")
    return MeasuredRows(
        _normalized_rows(h5, slice(None)), labels, float(nominal[0]), indices.tolist(), centers.tolist(), events, groups, shapes,
        provenance,
    )
