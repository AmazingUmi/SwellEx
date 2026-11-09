"""HDF5-backed, explicitly partitioned training data for transfer."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import json
import re

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from scripts.data_processing.input_contract import read_input_signature, require_matching_input_signature
from scripts.network_training.neural.data import ScmRangeH5Dataset
from scripts.network_training.neural.paper_models.mtcl import spatial_pair_labels
from scripts.network_training.neural.transfer.contracts import Artifact, DataSource, Partition, StageData


def packed_scm_signature() -> dict:
    return {
        "representation": "packed_scm_ri",
        "axis_order": ["real_imag", "pair", "frequency"],
        "pair_order": "upper_triangle_column_major_i_le_j",
        "model_input_normalization": "none",
    }


class SimulationScmDataset:
    """Read the independent simulation-bank schema with no recording timeline."""

    def __init__(self, h5: h5py.File, role: str):
        self.h5 = h5
        attrs = h5.attrs
        if (attrs.get("schema"), attrs.get("pack"), attrs.get("method"), attrs.get("domain_role")) != (
            "swellex-simulation-bank-v1", "base_pack", "SCM", role,
        ):
            raise ValueError(f"Expected a base_pack simulation SCM bank in role {role}.")
        self.domain_id = attrs.get("domain_id")
        self.environment_id = attrs.get("environment_id")
        plan_sha = attrs.get("plan_sha256")
        if (any(not isinstance(value, str) or not value for value in (self.domain_id, self.environment_id))
                or not isinstance(plan_sha, str) or re.fullmatch(r"[0-9a-f]{64}", plan_sha) is None):
            raise ValueError("Simulation bank requires domain, environment and plan identities.")
        features = h5["/X"]
        order = "sample,pair,frequency,real_imag"
        if (features.ndim != 4 or features.shape[-1] != 2 or features.dtype != np.float32
                or features.attrs.get("normalization") != "per-sample per-frequency pressure L2 then p p^H; K=1"
                or any(features.attrs.get(name) != order for name in ("axis_order", "storage_axis_order"))):
            raise ValueError("Expected simulation bank /X float32 [sample,pair,frequency,real_imag].")
        self.features = features
        count, pairs, bins, _ = features.shape
        self.input_signature = read_input_signature(h5, (2, pairs, bins), "SCM")

        def vector(key, *, strings=False):
            data = h5[key]
            if data.shape != (count, 1):
                raise ValueError(f"Expected simulation vector {key} with shape [sample,1].")
            return (data.asstr()[:] if strings else data[:]).reshape(-1)

        self.labels = vector("/y_range_km").astype(np.float32)
        self.depths = vector("/source_depth_m").astype(np.float32)
        if any(not np.isfinite(x).all() or np.any(x < 0) for x in (self.labels, self.depths)):
            raise ValueError("Simulation ranges and source depths must be finite and nonnegative.")
        if not np.all(vector("/valid_sample") == 1):
            raise ValueError("Simulation bank must contain only valid samples.")
        self.group_ids = vector("/split/group_id", strings=True)
        self.coordinate_ids = vector("/coordinate_id", strings=True)
        self.partitions = vector("/split/partition", strings=True)
        if (
            not np.all(vector("/domain_id", strings=True) == self.domain_id)
            or any(not all(values) for values in (self.group_ids, self.coordinate_ids))
            or len(set(self.coordinate_ids)) != count
            or not np.isin(self.partitions, ["train", "validation"]).all()
        ):
            raise ValueError("Invalid simulation sample domain, coordinate identity or split partition.")
        for part in ("train", "validation"):
            indices = h5[f"/split/{part}_indices"][:]
            if indices.ndim != 1 or indices.dtype.kind not in "iu" or not np.array_equal(
                np.sort(indices), np.flatnonzero(self.partitions == part)
            ):
                raise ValueError(f"Simulation {part} indices disagree with its declared partition.")
        if set(self.group_ids[self.partitions == "train"]) & set(self.group_ids[self.partitions == "validation"]):
            raise ValueError("Simulation split group appears in both partitions.")

    def __getitem__(self, row: int):
        return torch.from_numpy(self.features[row]).permute(2, 0, 1).contiguous(), float(self.labels[row])


class _MeasuredRows:
    def __init__(self, dataset: ScmRangeH5Dataset):
        self.dataset = dataset
        self.positions = {row: position for position, (_file, row) in enumerate(dataset.samples)}
        self.input_signature = dataset.input_signature
        self.domain_id = "measured"

    def __getitem__(self, row: int):
        return self.dataset[self.positions[row]]


def _valid_rows(bank, rows: tuple[int, ...], part: str) -> None:
    if not isinstance(rows, tuple) or not rows or any(type(row) is not int or row < 0 for row in rows):
        raise ValueError("Each partition must provide nonempty explicit zero-based HDF5 rows.")
    if isinstance(bank, SimulationScmDataset):
        if max(rows) >= len(bank.labels) or any(bank.partitions[row] != part for row in rows):
            raise ValueError(f"Rows fall outside the simulation bank's {part} partition.")
    elif any(row not in bank.positions for row in rows):
        raise ValueError(f"Invalid or filtered-out measured row in {part} partition.")


def measured_intervals(dataset: ScmRangeH5Dataset, positions) -> list[tuple[float, float]]:
    result = []
    for pos in positions:
        start, stop = dataset.window_start_s[pos], dataset.window_stop_s[pos]
        if start is None or stop is None or not np.isfinite([start, stop]).all() or start >= stop:
            raise ValueError("Measured transfer requires valid source time-window bounds.")
        result.append((start, stop))
    return sorted(result)


def require_disjoint_intervals(left, right, message: str) -> None:
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i][1] <= right[j][0]:
            i += 1
        elif right[j][1] <= left[i][0]:
            j += 1
        else:
            raise ValueError(message)


class TransferPartition(Dataset):
    def __init__(self, standard, perturbed, plan: Partition):
        self.standard, self.perturbed, self.plan = standard, perturbed, plan

    def __len__(self):
        return len(self.plan.rows)

    def __getitem__(self, index):
        row = self.plan.rows[index]
        features, label = self.standard[row]
        target = torch.as_tensor(label, dtype=torch.float32).reshape(1)
        if self.perturbed is None:
            return {"features": features, "sample_id": row}, target
        other_row = self.plan.perturbed_rows[index]
        other, other_label = self.perturbed[other_row]
        return {
            "standard": features, "perturbed": other,
            "range_perturbed_km": torch.tensor(other_label, dtype=torch.float32),
            "depth_standard_m": torch.tensor(self.standard.depths[row], dtype=torch.float32),
            "depth_perturbed_m": torch.tensor(self.perturbed.depths[other_row], dtype=torch.float32),
        }, target

    def training_labels(self):
        rows = self.plan.rows
        if isinstance(self.standard, SimulationScmDataset):
            labels = self.standard.labels[list(rows)]
        else:
            labels = [self.standard.dataset.labels[self.standard.positions[row]] for row in rows]
        return torch.as_tensor(labels, dtype=torch.float32)

    def pair_counts(self, *, range_neighborhood_km: float, depth_neighborhood_m: float) -> dict:
        standard, perturbed = list(self.plan.rows), list(self.plan.perturbed_rows)
        positive = spatial_pair_labels(
            self.standard.labels[standard], self.perturbed.labels[perturbed],
            self.standard.depths[standard], self.perturbed.depths[perturbed],
            range_neighborhood_km=range_neighborhood_km, depth_neighborhood_m=depth_neighborhood_m,
        )
        count = int(positive.sum())
        return {"positive": count, "negative": len(standard) - count}


@contextmanager
def open_partitions(data: StageData, *, stage: str, pair_manifest: Artifact | None):
    paired = pair_manifest is not None
    if (data.perturbed is not None) != paired:
        raise ValueError("Only MTCL simulation pretraining requires two domain banks.")
    with ExitStack() as stack:
        def open_bank(source: DataSource, role: str):
            path = source.artifact.verify()
            if source.native_input_signature != packed_scm_signature():
                raise ValueError("Native input signature mismatch for packed SCM.")
            if stage == "simulation_pretrain":
                bank = SimulationScmDataset(stack.enter_context(h5py.File(path, "r")), role)
            else:
                dataset = ScmRangeH5Dataset([path], normalize_input=False)
                stack.callback(dataset.close)
                bank = _MeasuredRows(dataset)
            require_matching_input_signature(source.input_signature, bank.input_signature, role)
            return bank

        standard = open_bank(data.standard, "standard")
        perturbed = open_bank(data.perturbed, "perturbed") if paired else None
        if paired:
            if (data.standard.artifact.sha256 == data.perturbed.artifact.sha256
                    or standard.domain_id == perturbed.domain_id
                    or standard.environment_id == perturbed.environment_id):
                raise ValueError("Paired pretraining requires distinct domains, environments and HDF5 artifacts.")
            require_matching_input_signature(standard.input_signature, perturbed.input_signature, "Source domains")
            _check_pair_manifest(pair_manifest, data, standard, perturbed)

        groups, coordinates = {}, {}
        for name, plan in (("train", data.train), ("validation", data.validation)):
            _valid_rows(standard, plan.rows, name)
            if paired:
                _valid_rows(perturbed, plan.perturbed_rows, name)
                if len(plan.rows) != len(plan.perturbed_rows) or len(set(zip(plan.rows, plan.perturbed_rows))) != len(plan.rows):
                    raise ValueError("MTCL partitions require aligned unique pairs.")
                groups[name] = set(standard.group_ids[list(plan.rows)]) | set(perturbed.group_ids[list(plan.perturbed_rows)])
                coordinates[name] = set(standard.coordinate_ids[list(plan.rows)]) | set(perturbed.coordinate_ids[list(plan.perturbed_rows)])
            elif plan.perturbed_rows is not None or len(set(plan.rows)) != len(plan.rows):
                raise ValueError("Single-domain partitions require distinct rows and no paired rows.")
        if set(data.train.rows) & set(data.validation.rows):
            raise ValueError("Training and validation rows overlap.")
        if paired and (set(data.train.perturbed_rows) & set(data.validation.perturbed_rows)
                       or groups["train"] & groups["validation"] or coordinates["train"] & coordinates["validation"]):
            raise ValueError("Paired training/validation rows, groups or coordinates overlap.")
        if stage == "finetune":
            train = measured_intervals(standard.dataset, (standard.positions[row] for row in data.train.rows))
            validation = measured_intervals(standard.dataset, (standard.positions[row] for row in data.validation.rows))
            require_disjoint_intervals(train, validation, "Measured training and validation time supports overlap.")
        yield TransferPartition(standard, perturbed, data.train), TransferPartition(standard, perturbed, data.validation)


def _check_pair_manifest(artifact: Artifact, data: StageData, standard, perturbed):
    payload = artifact.verify().read_bytes()
    if hashlib.sha256(payload).hexdigest() != artifact.sha256:
        raise ValueError("Pair manifest changed during read.")
    pair = json.loads(payload)
    expected_groups = standard.group_ids.tolist()
    if (
        pair.get("schema") != "swellex-simulation-pair-manifest-v1" or pair.get("pack") != "base_pack"
        or pair.get("status") != "PASS" or pair.get("coordinate_correspondence") != "same row index"
        or pair.get("standard", {}).get("h5_sha256") != data.standard.artifact.sha256
        or pair.get("perturbed", {}).get("h5_sha256") != data.perturbed.artifact.sha256
        or pair.get("input_signature") != standard.input_signature
        or pair.get("coordinate_ids") != standard.coordinate_ids.tolist()
        or pair.get("partition_groups", {}).get("coordinate_group_ids") != expected_groups
        or not np.array_equal(standard.coordinate_ids, perturbed.coordinate_ids)
        or not np.array_equal(standard.group_ids, perturbed.group_ids)
        or not np.array_equal(standard.partitions, perturbed.partitions)
    ):
        raise ValueError("Pair manifest and source bank identities, coordinates or partitions disagree.")
