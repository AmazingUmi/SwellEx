"""Explicit inputs for the independent LD/MTCL transfer runner."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from scripts.network_training.neural.paper_models.configs import LabelDistributionConfig, MtclPaperConfig


@dataclass(frozen=True)
class Artifact:
    path: Path
    sha256: str

    def verify(self) -> Path:
        if not isinstance(self.sha256, str) or re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise ValueError("Artifact SHA256 must be a lowercase hex digest.")
        path = Path(self.path).resolve(strict=True)
        if not path.is_file() or sha256_file(path) != self.sha256:
            raise ValueError(f"Artifact SHA256 mismatch: {path}")
        return path

    def identity(self) -> dict:
        return {"path": str(Path(self.path).resolve()), "sha256": self.sha256}


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class DataSource:
    artifact: Artifact
    input_signature: dict
    native_input_signature: dict


@dataclass(frozen=True)
class Partition:
    # Zero-based physical rows in the corresponding HDF5. A paired plan may
    # reuse a row within its partition, but may not repeat an identical pair.
    rows: tuple[int, ...]
    perturbed_rows: tuple[int, ...] | None


@dataclass(frozen=True)
class StageData:
    standard: DataSource
    perturbed: DataSource | None
    train: Partition
    validation: Partition


@dataclass(frozen=True)
class OptimizerSpec:
    # Required options: Adam/AdamW lr, betas, eps, weight_decay, amsgrad;
    # SGD lr, momentum, dampening, weight_decay, nesterov.
    name: str
    parameters: dict


@dataclass(frozen=True)
class ScheduleSpec:
    name: str
    step_size: int
    gamma: float


@dataclass(frozen=True)
class StageConfig:
    run_id: str
    stage: str
    purpose: str
    code_manifest: Artifact
    model: LabelDistributionConfig | MtclPaperConfig
    seed: int
    device_index: int
    epochs: int
    train_batch_size: int
    validation_batch_size: int
    shuffle_training: bool
    select_by: str
    optimizer: OptimizerSpec
    gradient_clip_norm: float | None
    class_grid_km: tuple[float, ...] | None
    target_head: str | None
    perturbation_manifest: Artifact | None
    scheduler: ScheduleSpec | None = None


@dataclass(frozen=True)
class WarmStart:
    checkpoint: Artifact
    run_manifest: Artifact
    source_run_id: str
    source_h5_sha256: str
    source_perturbed_h5_sha256: str | None
    source_perturbation_sha256: str | None
    source_input_signature: dict
    source_native_input_signature: dict
    # Only depth geometry can be explicitly changed. All other axes and
    # the native representation must stay identical.
    approved_changed_axes: tuple[str, ...]
