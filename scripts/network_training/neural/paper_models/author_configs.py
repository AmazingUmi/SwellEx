"""Serializable configurations for author-source candidate models."""
from dataclasses import dataclass


ACA_AUTHOR_STAGE = "historical_author_architecture_candidate"


@dataclass(frozen=True)
class AcaAuthorConfig:
    """SCM carrier shape for the fixed native audio tensors."""

    input_pairs: int
    input_freq_bins: int
    stage: str = ACA_AUTHOR_STAGE
