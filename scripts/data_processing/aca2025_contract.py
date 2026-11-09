"""Shared, standard-library contracts for the ACA S5 → S59 study."""
from __future__ import annotations

import random


STUDY = "aca2025"
DATA_PLAN_SCHEMA = "swellex-aca2025-data-plan-v1"
DATA_SCHEMA = "swellex-aca2025-data-v1"
WINDOWS = {
    "gate": {"S5": (0, 48), "S59": (60, 108)},
    "formal": {"S5": (0, 4500), "S59": (60, 3900)},
}
CARRIER_HZ = (49, 64, 79, 94, 109, 112, 127, 130, 145, 148, 163, 166, 198, 201, 232, 235, 280, 283, 335, 338, 385, 388)


def study_partitions(profile: str, seed: int) -> dict:
    """Use zero-based original window IDs, with fixed target total label budgets."""
    if profile not in WINDOWS or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("ACA2025 requires a valid profile and explicit split seed.")
    source = list(range(*WINDOWS[profile]["S5"]))
    target = list(range(*WINDOWS[profile]["S59"]))
    eligible = [row for row in target if row % 6 < 4]
    validation_pool = [row for row in target if row % 6 == 4]
    budget = {str(percent): len(target) * percent // 100 for percent in (0, 15, 30)}
    rng = random.Random(seed)
    validation = sorted(rng.sample(validation_pool, budget["15"] // 5))
    rng.shuffle(eligible)
    training = {key: sorted(eligible[:budget[key] - len(validation)]) for key in ("15", "30")}
    return {
        "id_convention": "zero-based original audio seconds, one nonoverlapping window each",
        "split_seed": seed,
        "source": {
            "train": [row for row in source if row % 6 < 4],
            "validation": [row for row in source if row % 6 == 4],
            "heldout": [row for row in source if row % 6 == 5],
        },
        "target": {
            "denominator_eligible_windows": len(target),
            "label_budget_including_validation": budget,
            "train": {"0": [], **training},
            "validation": validation,
            "heldout": [row for row in target if row % 6 == 5],
        },
    }


def dataset_window_ids(partitions: dict, event: str, role: str) -> list[int]:
    if event == "S5":
        source = partitions["source"]
        return source["heldout"] if role == "heldout" else sorted(source["train"] + source["validation"])
    target = partitions["target"]
    return target["heldout"] if role == "heldout" else sorted(target["train"]["30"] + target["validation"])
