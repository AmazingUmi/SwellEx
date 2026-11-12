"""Model configuration dataclasses; field names are part of the checkpoint contract."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RbdCnnConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass
class ScmCnnConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass
class RbdFreqResNetConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass
class ScmFreqResNetConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass
class RbdResNetConfig:
    input_elements: int
    input_freq_bins: int
    dropout: float = 0.15


@dataclass
class ScmResNetConfig:
    input_pairs: int
    input_freq_bins: int
    dropout: float = 0.15


@dataclass
class RbdNiuClassifierConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass
class ScmNiuClassifierConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass
class RbdNiuFnnConfig:
    input_elements: int
    input_freq_bins: int
    hidden_size: int | None = None
    num_classes: int = 64
    dropout: float = 0.5


@dataclass
class ScmNiuFnnConfig:
    input_pairs: int
    input_freq_bins: int
    hidden_size: int | None = None
    num_classes: int = 64
    dropout: float = 0.5


@dataclass
class RbdFreqResNetLdConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass
class ScmFreqResNetLdConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass
class RbdAcaResConformerConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass
class ScmAcaResConformerConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass
class RbdMtclNetConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15
    lambda_cl: float = 0.25


@dataclass
class ScmMtclNetConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15
    lambda_cl: float = 0.25


@dataclass(frozen=True)
class RbdFreqResNetLdMtclConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass(frozen=True)
class ScmFreqResNetLdMtclConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass(frozen=True)
class RbdFreqConformerLdConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15
    use_striation_branch: bool = True
    use_contrast_calibration: bool = True
    use_hybrid_readout: bool = True


@dataclass(frozen=True)
class ScmFreqConformerLdConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15
    use_striation_branch: bool = True
    use_contrast_calibration: bool = True
    use_hybrid_readout: bool = True


@dataclass(frozen=True)
class RbdAudioFilterMixNetConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass(frozen=True)
class ScmAudioFilterMixNetConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass(frozen=True)
class RbdAudioBcSubSpecNetConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass(frozen=True)
class ScmAudioBcSubSpecNetConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass(frozen=True)
class RbdAudioSpecMaeNetConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass(frozen=True)
class ScmAudioSpecMaeNetConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15


@dataclass(frozen=True)
class RbdAudioProtoKernelNetConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15
    use_bc_backbone: bool = True
    use_filter_mix: bool = True
    use_rnc_loss: bool = True
    use_local_residual: bool = True


@dataclass(frozen=True)
class ScmAudioProtoKernelNetConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15
    use_bc_backbone: bool = True
    use_filter_mix: bool = True
    use_rnc_loss: bool = True
    use_local_residual: bool = True


@dataclass(frozen=True)
class RbdComplexConformerProtoNetConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15
    use_striation_branch: bool = True
    use_contrast_calibration: bool = True
    use_memory_rnc: bool = True
    use_multiscale_tangent: bool = True


@dataclass(frozen=True)
class ScmComplexConformerProtoNetConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15
    use_striation_branch: bool = True
    use_contrast_calibration: bool = True
    use_memory_rnc: bool = True
    use_multiscale_tangent: bool = True


@dataclass(frozen=True)
class RbdComplexBridgeProtoNetConfig:
    input_elements: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15
    use_radial_clean: bool = True
    use_striation_product: bool = True
    use_hybrid_ld_readout: bool = True
    use_batch_renorm: bool = True


@dataclass(frozen=True)
class ScmComplexBridgeProtoNetConfig:
    input_pairs: int
    input_freq_bins: int
    base_channels: int = 16
    dropout: float = 0.15
    use_radial_clean: bool = True
    use_striation_product: bool = True
    use_hybrid_ld_readout: bool = True
    use_batch_renorm: bool = True
