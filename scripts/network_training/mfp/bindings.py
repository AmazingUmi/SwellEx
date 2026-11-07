"""Stdlib-only canonical feature-method and processor bindings for MFP."""
from __future__ import annotations

from scripts.data_processing.input_contract import METHODS

MFP_ARCHITECTURES = ("Bartlett_MFP", "LFDMFP")
PROCESSOR_BY_ARCHITECTURE = {
    "Bartlett_MFP": "bartlett",
    "LFDMFP": "lfdmfp",
}
ARCHITECTURE_BY_PROCESSOR = {value: key for key, value in PROCESSOR_BY_ARCHITECTURE.items()}
MODEL_STEM_BY_ARCHITECTURE = {
    "Bartlett_MFP": "bartlett_mfp",
    "LFDMFP": "lfdmfp",
}


def validate_method(method: str) -> str:
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(f"MFP method must be one of {', '.join(METHODS)}.")
    return method


def validate_architecture(architecture: str) -> str:
    if not isinstance(architecture, str) or architecture not in MFP_ARCHITECTURES:
        raise ValueError(f"MFP architecture must be one of {', '.join(MFP_ARCHITECTURES)}.")
    return architecture


def validate_processor(processor: str) -> str:
    if not isinstance(processor, str) or processor not in ARCHITECTURE_BY_PROCESSOR:
        raise ValueError(f"MFP processor must be one of {', '.join(ARCHITECTURE_BY_PROCESSOR)}.")
    return processor


def architecture_from_processor(processor: str) -> str:
    return ARCHITECTURE_BY_PROCESSOR[validate_processor(processor)]


def processor_from_architecture(architecture: str) -> str:
    return PROCESSOR_BY_ARCHITECTURE[validate_architecture(architecture)]


def model_name(method: str, architecture: str) -> str:
    stem = MODEL_STEM_BY_ARCHITECTURE[validate_architecture(architecture)]
    return f"{validate_method(method).lower()}_{stem}_range"


def artifact_type(method: str, architecture: str) -> str:
    stem = MODEL_STEM_BY_ARCHITECTURE[validate_architecture(architecture)]
    return f"{validate_method(method).lower()}_{stem}_reference"


def is_mfp(method: str, model: str) -> bool:
    return method in METHODS and any(model == model_name(method, arch) for arch in MFP_ARCHITECTURES)
