"""Explicit optimizer/schedule choices; historical defaults remain AdamW/cosine."""
from __future__ import annotations

import math

import torch


def optimizer_name(value: str) -> str:
    if value not in ("adam", "adamw"):
        raise ValueError("optimizer must be adam or adamw")
    return value


def schedule_name(value: str) -> str:
    if value not in ("constant", "cosine"):
        raise ValueError("lr_schedule must be constant or cosine")
    return value


def make_optimizer(parameters, *, name: str, lr: float, weight_decay: float):
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[optimizer_name(name)]
    return cls(parameters, lr=lr, weight_decay=weight_decay)


def make_scheduler(optimizer, *, name: str, epochs: int):
    if schedule_name(name) == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    return torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=epochs)


def grad_clip_norm(value: int | float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("grad_clip_max_norm must be finite and nonnegative")
    return float(value)


def validate_resume_optimization(
    checkpoint: dict, *, requested: str, requested_schedule: str, requested_grad_clip: float = 5.0,
) -> None:
    """Old shared-runtime checkpoints were unconditionally AdamW.

    Their absent identity is interpreted only as that known historical choice;
    loading AdamW moments into Adam (or vice versa) is never silent.
    """
    previous = optimizer_name(checkpoint.get("optimizer_name", "adamw"))
    if previous != optimizer_name(requested):
        raise ValueError(f"Resume optimizer identity differs: checkpoint={previous}, requested={requested}")
    previous_schedule = schedule_name(checkpoint.get("scheduler_name", "cosine"))
    if previous_schedule != schedule_name(requested_schedule):
        raise ValueError(f"Resume schedule identity differs: checkpoint={previous_schedule}, requested={requested_schedule}")
    previous_clip = grad_clip_norm(checkpoint.get("grad_clip_max_norm", 5.0))
    if previous_clip != grad_clip_norm(requested_grad_clip):
        raise ValueError(f"Resume grad_clip_max_norm differs: checkpoint={previous_clip}, requested={requested_grad_clip}")
