"""Model registry and construction helpers for both feature methods.

Registry names follow `scripts.network_training.catalog`: RBD is unprefixed
(`complex_cnn_range`) and SCM carries `scm_` (`scm_complex_cnn_range`).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, fields
import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scripts.network_training.catalog import NEURAL_MODELS, neural_model_name
from .paper_models.author_configs import AcaAuthorConfig
from .paper_models.configs import AcaPaperConfig, LabelDistributionConfig, MtclPaperConfig
from .models.configs import RbdNiuFnnConfig, ScmNiuFnnConfig
from .models.configs import (
    RbdAcaResConformerConfig,
    RbdAudioBcSubSpecNetConfig,
    RbdAudioFilterMixNetConfig,
    RbdAudioProtoKernelNetConfig,
    RbdAudioSpecMaeNetConfig,
    RbdCnnConfig,
    RbdComplexBridgeProtoNetConfig,
    RbdComplexConformerProtoNetConfig,
    RbdFreqConformerLdConfig,
    RbdFreqResNetConfig,
    RbdFreqResNetLdConfig,
    RbdFreqResNetLdMtclConfig,
    RbdMtclNetConfig,
    RbdNiuClassifierConfig,
    RbdResNetConfig,
    ScmAcaResConformerConfig,
    ScmAudioBcSubSpecNetConfig,
    ScmAudioFilterMixNetConfig,
    ScmAudioProtoKernelNetConfig,
    ScmAudioSpecMaeNetConfig,
    ScmCnnConfig,
    ScmComplexBridgeProtoNetConfig,
    ScmComplexConformerProtoNetConfig,
    ScmFreqConformerLdConfig,
    ScmFreqResNetConfig,
    ScmFreqResNetLdConfig,
    ScmFreqResNetLdMtclConfig,
    ScmMtclNetConfig,
    ScmNiuClassifierConfig,
    ScmResNetConfig,
)

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True)
class _ModelSpec:
    module_name: str
    class_name: str
    fallback_input_norm: bool


_MODEL_SPECS: dict[str, _ModelSpec] = {
    "NiuFNN": _ModelSpec(".models.niu_fnn", "NiuFNNRange", False),
    "ACA_Paper": _ModelSpec(".paper_models.aca", "AcaPaperNet", False),
    "ACA_Author": _ModelSpec(".paper_models.aca_author", "AcaAuthorNet", False),
    "LD_Paper": _ModelSpec(".paper_models.ld", "LabelDistributionCNN", False),
    "MTCL_Paper": _ModelSpec(".paper_models.mtcl", "MtclPaperNet", False),
    "complex_CNN": _ModelSpec(".models.complex_cnn", "ComplexRangeCNN", True),
    "complex_FreqResNet": _ModelSpec(".models.complex_freq_resnet", "ComplexFreqResNet", False),
    "ResNet18": _ModelSpec(".models.resnet", "ResNet18Range", True),
    "ResNet50": _ModelSpec(".models.resnet", "ResNet50Range", True),
    "niu_Classifier": _ModelSpec(".models.niu_classifier", "NiuClassifierRange", False),
    "complex_FreqResNet_LD": _ModelSpec(".models.complex_freq_resnet_ld", "ComplexFreqResNetLD", False),
    "aca_ResConformer": _ModelSpec(".models.aca_res_conformer", "AcaResConformer", False),
    "mtcl_Net": _ModelSpec(".models.mtcl_net", "MtclNet", False),
    "complex_FreqResNet_LD_MTCL": _ModelSpec(
        ".models.complex_freq_resnet_ld_mtcl",
        "ComplexFreqResNetLDMTCL",
        False,
    ),
    "complex_FreqConformer_LD": _ModelSpec(
        ".models.complex_freq_conformer_ld",
        "ComplexFreqConformerLD",
        False,
    ),
    "audio_FilterMixNet": _ModelSpec(
        ".models.audio_filter_mix_net",
        "AudioFilterMixNet",
        False,
    ),
    "audio_BCSubSpecNet": _ModelSpec(
        ".models.audio_bc_subspec_net",
        "AudioBCSubSpecNet",
        False,
    ),
    "audio_SpecMAENet": _ModelSpec(
        ".models.audio_spec_mae_net",
        "AudioSpecMAENet",
        False,
    ),
    "audio_ProtoKernelNet": _ModelSpec(
        ".models.audio_proto_kernel_net",
        "AudioProtoKernelNet",
        False,
    ),
    "complex_ConformerProtoNet": _ModelSpec(
        ".models.complex_conformer_proto_net",
        "ComplexConformerProtoNet",
        False,
    ),
    "complex_BridgeProtoNet": _ModelSpec(
        ".models.complex_bridge_proto_net",
        "ComplexBridgeProtoNet",
        False,
    ),
}
_CONFIG_CLASSES: dict[str, dict[str, type]] = {
    "RBD": {
        "NiuFNN": RbdNiuFnnConfig,
        "complex_CNN": RbdCnnConfig,
        "complex_FreqResNet": RbdFreqResNetConfig,
        "ResNet18": RbdResNetConfig,
        "ResNet50": RbdResNetConfig,
        "niu_Classifier": RbdNiuClassifierConfig,
        "complex_FreqResNet_LD": RbdFreqResNetLdConfig,
        "aca_ResConformer": RbdAcaResConformerConfig,
        "mtcl_Net": RbdMtclNetConfig,
        "complex_FreqResNet_LD_MTCL": RbdFreqResNetLdMtclConfig,
        "complex_FreqConformer_LD": RbdFreqConformerLdConfig,
        "audio_FilterMixNet": RbdAudioFilterMixNetConfig,
        "audio_BCSubSpecNet": RbdAudioBcSubSpecNetConfig,
        "audio_SpecMAENet": RbdAudioSpecMaeNetConfig,
        "audio_ProtoKernelNet": RbdAudioProtoKernelNetConfig,
        "complex_ConformerProtoNet": RbdComplexConformerProtoNetConfig,
        "complex_BridgeProtoNet": RbdComplexBridgeProtoNetConfig,
    },
    "SCM": {
        "NiuFNN": ScmNiuFnnConfig,
        "ACA_Paper": AcaPaperConfig,
        "ACA_Author": AcaAuthorConfig,
        "LD_Paper": LabelDistributionConfig,
        "MTCL_Paper": MtclPaperConfig,
        "complex_CNN": ScmCnnConfig,
        "complex_FreqResNet": ScmFreqResNetConfig,
        "ResNet18": ScmResNetConfig,
        "ResNet50": ScmResNetConfig,
        "niu_Classifier": ScmNiuClassifierConfig,
        "complex_FreqResNet_LD": ScmFreqResNetLdConfig,
        "aca_ResConformer": ScmAcaResConformerConfig,
        "mtcl_Net": ScmMtclNetConfig,
        "complex_FreqResNet_LD_MTCL": ScmFreqResNetLdMtclConfig,
        "complex_FreqConformer_LD": ScmFreqConformerLdConfig,
        "audio_FilterMixNet": ScmAudioFilterMixNetConfig,
        "audio_BCSubSpecNet": ScmAudioBcSubSpecNetConfig,
        "audio_SpecMAENet": ScmAudioSpecMaeNetConfig,
        "audio_ProtoKernelNet": ScmAudioProtoKernelNetConfig,
        "complex_ConformerProtoNet": ScmComplexConformerProtoNetConfig,
        "complex_BridgeProtoNet": ScmComplexBridgeProtoNetConfig,
    },
}


def _read_declared_dataset_input_norm(spec: _ModelSpec) -> bool:
    """Resolve class `DATASET_INPUT_NORM` attribute statically without importing torch/torchvision."""
    rel_parts = spec.module_name.lstrip(".").split(".")
    source_path = Path(__file__).resolve().parent.joinpath(*rel_parts).with_suffix(".py")
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == spec.class_name:
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name) and target.id == "DATASET_INPUT_NORM":
                            val = ast.literal_eval(stmt.value)
                            if type(val) is not bool:
                                raise TypeError(f"{spec.class_name}.DATASET_INPUT_NORM must be bool")
                            return val
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    if stmt.target.id == "DATASET_INPUT_NORM" and stmt.value is not None:
                        val = ast.literal_eval(stmt.value)
                        if type(val) is not bool:
                            raise TypeError(f"{spec.class_name}.DATASET_INPUT_NORM must be bool")
                        return val
            return spec.fallback_input_norm
    raise ValueError(f"Class {spec.class_name} not found in {source_path}")


class _LazyModelRegistry(Mapping[str, tuple[type, type]]):
    """Mapping from registry model name to `(config_cls, model_cls)` loaded on demand."""

    def __init__(
        self,
        entries: dict[str, tuple[type, str]],
        specs: dict[str, _ModelSpec],
    ) -> None:
        self._entries = dict(entries)
        self._specs = dict(specs)
        self._class_cache: dict[str, type] = {}
        self._arch_input_norm: dict[str, bool] = {
            arch: _read_declared_dataset_input_norm(spec)
            for arch, spec in self._specs.items()
        }

    def _resolve_model_class(self, architecture: str) -> type:
        cached = self._class_cache.get(architecture)
        if cached is not None:
            return cached
        spec = self._specs[architecture]
        module = importlib.import_module(spec.module_name, package=__package__)
        model_cls = getattr(module, spec.class_name)
        runtime_flag = getattr(model_cls, "DATASET_INPUT_NORM", spec.fallback_input_norm)
        if type(runtime_flag) is not bool or runtime_flag is not self._arch_input_norm[architecture]:
            raise RuntimeError(f"Inconsistent DATASET_INPUT_NORM declaration on {spec.class_name}")
        self._class_cache[architecture] = model_cls
        return model_cls

    def config_class(self, model_name: str) -> type:
        config_cls, _ = self._entries[model_name]
        return config_cls

    def uses_dataset_input_norm(self, model_name: str) -> bool:
        _, architecture = self._entries[model_name]
        return self._arch_input_norm[architecture]

    def __getitem__(self, model_name: str) -> tuple[type, type]:
        config_cls, architecture = self._entries[model_name]
        return config_cls, self._resolve_model_class(architecture)

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __repr__(self) -> str:
        return f"{type(self).__name__}({list(self._entries)!r})"


MODEL_REGISTRY = _LazyModelRegistry(
    {
        neural_model_name(method, architecture): (configs[architecture], architecture)
        for method, configs in _CONFIG_CLASSES.items()
        for architecture in configs
    },
    _MODEL_SPECS,
)
MODEL_METHOD = {
    neural_model_name(method, architecture): method
    for method, configs in _CONFIG_CLASSES.items()
    for architecture in configs
}
MODEL_DATASET_INPUT_NORM = {
    name: MODEL_REGISTRY.uses_dataset_input_norm(name)
    for name in MODEL_REGISTRY
}


def models_for(method: str) -> list[str]:
    return sorted(name for name, owner in MODEL_METHOD.items() if owner == method)


def _lookup(model_name: str, what: str = "model") -> tuple[type, type]:
    try:
        return MODEL_REGISTRY[model_name]
    except KeyError as exc:
        raise ValueError(f"Unknown {what}: {model_name}") from exc


def _lookup_config(model_name: str, what: str = "model") -> type:
    try:
        return MODEL_REGISTRY.config_class(model_name)
    except KeyError as exc:
        raise ValueError(f"Unknown {what}: {model_name}") from exc


def build_model_config(
    model_name: str,
    input_shape: tuple[int, int, int],
    **model_kwargs: Any,
) -> Any:
    config_cls = _lookup_config(model_name)
    _, rows, freq_bins = input_shape
    config_fields = {field.name for field in fields(config_cls)}
    if config_cls in {AcaPaperConfig, LabelDistributionConfig, MtclPaperConfig}:
        # Compact legacy CNN knobs do not overwrite the registered paper-core
        # configuration. The complete effective dataclass is saved in checkpoints.
        model_kwargs = {key: value for key, value in model_kwargs.items()
                        if key not in {"base_channels", "dropout"}}
    count_field = "input_elements" if "input_elements" in config_fields else "input_pairs"
    config_values = {count_field: rows, "input_freq_bins": freq_bins}
    config_values.update(
        {
            key: value
            for key, value in model_kwargs.items()
            if key in config_fields and value is not None
        }
    )
    return config_cls(**config_values)


def build_model(model_name: str, config: Any) -> nn.Module:
    _, model_cls = _lookup(model_name)
    return model_cls(config)


def model_uses_dataset_input_norm(model_name: str) -> bool:
    try:
        return MODEL_DATASET_INPUT_NORM[model_name]
    except KeyError as exc:
        raise ValueError(f"Unknown model: {model_name}") from exc


def model_config_from_checkpoint(checkpoint: dict[str, Any]) -> tuple[str, Any]:
    model_name = str(checkpoint["model_name"])
    config_cls = _lookup_config(model_name, "checkpoint model")
    return model_name, config_cls(**checkpoint["model_config"])


def serialize_model_config(config: Any) -> dict[str, Any]:
    return asdict(config)
