"""Serializable configurations for the SCM-only paper-core registrations."""
from dataclasses import dataclass


@dataclass
class AcaPaperConfig:
    # These two fields describe the owning SCM HDF5, not native ACA channel counts.
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 32
    dropout: float = 0.15
    mel_channels: int = 4
    gcc_channels: int = 6
    conformer_layers: int = 2
    num_heads: int = 4
    agc_target_energy: float = 1.0
    agc_alpha: float = 0.2


@dataclass
class LabelDistributionConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 128
    dropout: float = 0.3
    num_classes: int = 165
    hidden_features: int = 2048
    sigma_km: float = 0.04
    smoothing_alpha: float = 0.5
    relative_margin: float = 0.1
    stage: str = "from_scratch_ablation"


@dataclass
class MtclPaperConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 64
    dropout: float = 0.0
    task_channels: int = 64
    hidden_features: int = 256
    contrastive_margin: float = 1.0
    contrastive_weight: float = 0.1
    range_neighborhood_km: float = 0.08
    depth_neighborhood_m: float = 5.0
    stage: str = "single_domain_range_ablation"

