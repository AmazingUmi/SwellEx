"""Pinned reference counts and model-native input roles for the Q extension."""
from __future__ import annotations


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
