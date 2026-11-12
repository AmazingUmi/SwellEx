"""Stdlib-only model catalog: feature methods x architecture families -> model names and entry scripts."""
from __future__ import annotations

from scripts.data_processing.input_contract import METHODS
from scripts.network_training.grnn.bindings import model_name as grnn_model_name, validate_method
from scripts.network_training.mfp.bindings import (
    MFP_ARCHITECTURES as MFP_MODELS,
    is_mfp,
    model_name as mfp_model_name,
)

NEURAL_MODELS = {
    "complex_CNN": "complex_cnn_range",
    "complex_FreqResNet": "complex_freq_resnet_range",
    "ResNet18": "resnet18_range",
    "ResNet50": "resnet50_range",
    "niu_Classifier": "niu_classifier_range",
    "complex_FreqResNet_LD": "complex_freq_resnet_ld_range",
    "aca_ResConformer": "aca_res_conformer_range",
    "mtcl_Net": "mtcl_net_range",
    "complex_FreqResNet_LD_MTCL": "complex_freq_resnet_ld_mtcl_range",
    "complex_FreqConformer_LD": "complex_freq_conformer_ld_range",
}
# Opt-in paper-core modules have explicit input requirements and do not silently
# enlarge the historical default 26-slot experiment.
PAPER_NEURAL_MODELS = {
    "NiuFNN": "niu_fnn_range",
    "ACA_Paper": "aca_paper_range",
    "ACA_Author": "aca_author_range",
    "LD_Paper": "ld_paper_range",
    "MTCL_Paper": "mtcl_paper_range",
}
# Opt-in Topic 04 small-sample audio-adapted neural modules (RBD and SCM);
# historical default 13-architecture / 26-slot presets remain unchanged.
TOPIC04_NEURAL_MODELS = {
    "audio_FilterMixNet": "audio_filter_mix_net_range",
    "audio_BCSubSpecNet": "audio_bc_subspec_net_range",
    "audio_SpecMAENet": "audio_spec_mae_net_range",
    "audio_ProtoKernelNet": "audio_proto_kernel_net_range",
}
# Opt-in Topic 05 waveguide-striation + prototype-kernel fusion module (RBD and SCM);
# historical default 13-architecture / 26-slot presets remain unchanged.
TOPIC05_NEURAL_MODELS: dict[str, str] = {
    "complex_ConformerProtoNet": "complex_conformer_proto_net_range",
}
# Opt-in Topic 06 Bridge-A-anchored full-density and all-quadrant SOTA fusion module (RBD and SCM);
# historical default 13-architecture / 26-slot presets remain unchanged.
TOPIC06_NEURAL_MODELS: dict[str, str] = {
    "complex_BridgeProtoNet": "complex_bridge_proto_net_range",
}
ALL_NEURAL_MODELS = {
    **NEURAL_MODELS,
    **PAPER_NEURAL_MODELS,
    **TOPIC04_NEURAL_MODELS,
    **TOPIC05_NEURAL_MODELS,
    **TOPIC06_NEURAL_MODELS,
}
SCM_ONLY_MODELS = {"ACA_Paper", "ACA_Author", "LD_Paper", "MTCL_Paper"}
ARCHITECTURES = (
    *NEURAL_MODELS.keys(),
    "GRNN",
    *MFP_MODELS,
    *PAPER_NEURAL_MODELS.keys(),
    *TOPIC04_NEURAL_MODELS.keys(),
    *TOPIC05_NEURAL_MODELS.keys(),
    *TOPIC06_NEURAL_MODELS.keys(),
)
# Neural registry names: RBD is unprefixed, SCM carries `scm_` (checkpoint/artifact contract).
MODEL_PREFIX = {"RBD": "", "SCM": "scm_"}
NEURAL_ENTRY = "scripts/network_training/neural/main.py"
GRNN_ENTRY = "scripts/network_training/grnn/main.py"
MFP_ENTRY = "scripts/network_training/mfp/main.py"

ENTRY_BY_FAMILY = {
    "neural": NEURAL_ENTRY,
    "grnn": GRNN_ENTRY,
    "mfp": MFP_ENTRY,
}
FAMILY_BY_ARCHITECTURE = {
    **{arch: "neural" for arch in ALL_NEURAL_MODELS},
    "GRNN": "grnn",
    **{arch: "mfp" for arch in MFP_MODELS},
}


def architecture_family(architecture: str) -> str:
    if not isinstance(architecture, str) or architecture not in FAMILY_BY_ARCHITECTURE:
        raise ValueError(f"ARCH must be one of {', '.join(ARCHITECTURES)}")
    return FAMILY_BY_ARCHITECTURE[architecture]


def neural_model_name(method: str, architecture: str) -> str:
    if architecture not in ALL_NEURAL_MODELS:
        raise ValueError(f"Neural architecture must be one of {', '.join(ALL_NEURAL_MODELS)}")
    if method != "SCM" and architecture in SCM_ONLY_MODELS:
        raise ValueError(f"{architecture} requires SCM carrier with its declared native representation")
    return MODEL_PREFIX[validate_method(method)] + ALL_NEURAL_MODELS[architecture]


def model_family(method: str, model: str) -> str:
    validate_method(method)
    if model == grnn_model_name(method):
        return "grnn"
    if is_mfp(method, model):
        return "mfp"
    for arch in ALL_NEURAL_MODELS:
        if method != "SCM" and arch in SCM_ONLY_MODELS:
            continue
        if model == neural_model_name(method, arch):
            return "neural"
    raise ValueError(f"Unknown {method} model: {model}")


def entry_script(selection: dict) -> str:
    """Resolve an already canonical model selection to its sole CLI entry."""
    selected = validate_selection(selection)
    return ENTRY_BY_FAMILY[architecture_family(selected["architecture"])]


def resolve_selection(method: str, architecture: str) -> dict:
    validate_method(method)
    family = architecture_family(architecture)
    if family == "grnn":
        model = grnn_model_name(method)
    elif family == "mfp":
        model = mfp_model_name(method, architecture)
    else:
        model = neural_model_name(method, architecture)
    return {"method": method, "architecture": architecture, "model": model}


def validate_selection(selection: object) -> dict:
    if not isinstance(selection, dict) or set(selection) != {"method", "architecture", "model"}:
        raise ValueError("Selection must contain exactly method, architecture, model")
    canonical = resolve_selection(selection["method"], selection["architecture"])
    if selection != canonical:
        raise ValueError("Selection model does not match its method and architecture")
    return canonical
