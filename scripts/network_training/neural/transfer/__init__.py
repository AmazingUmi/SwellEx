"""Explicit two-stage training for the independent LD and MTCL cores."""

from scripts.network_training.neural.transfer.contracts import (
    Artifact, DataSource, OptimizerSpec, Partition, ScheduleSpec, StageConfig, StageData, WarmStart,
)
from scripts.network_training.neural.transfer.data import packed_scm_signature
from scripts.network_training.neural.transfer.heldout import HeldoutResult, evaluate_ld_heldout
from scripts.network_training.neural.transfer.runner import StageResult, train_stage

__all__ = [
    "Artifact", "DataSource", "OptimizerSpec", "Partition", "ScheduleSpec", "StageConfig",
    "StageData", "StageResult", "WarmStart", "HeldoutResult", "evaluate_ld_heldout",
    "packed_scm_signature", "train_stage",
]
