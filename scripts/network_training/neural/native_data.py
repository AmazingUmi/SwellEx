"""Explicit model-owned HDF5 representations; physical /X contracts remain intact."""
from __future__ import annotations

import json

import h5py
import numpy as np
import torch

from scripts.data_processing.aca_author_contract import aca_author_signature

from .data import RbdRangeH5Dataset, ScmRangeH5Dataset


class IndexedRbdDataset(RbdRangeH5Dataset):
    """Attach stable split-global IDs for train-only episodic support memory."""

    def __getitem__(self, idx):
        features, target = super().__getitem__(idx)
        return {"features": features, "sample_id": torch.tensor(idx, dtype=torch.long)}, target


class IndexedScmDataset(ScmRangeH5Dataset):
    """Attach stable split-global IDs for train-only online label distributions."""

    def __getitem__(self, idx):
        features, target = super().__getitem__(idx)
        return {"features": features, "sample_id": torch.tensor(idx, dtype=torch.long)}, target


class _NativeAcaDataset(ScmRangeH5Dataset):
    """Load native log-mel/GCC inputs without deriving them from normalized SCM."""

    def __init__(self, h5_paths, *, normalize_input=True):
        if normalize_input:
            raise ValueError("ACA native features cannot use SCM per-sample normalization")
        super().__init__(h5_paths, normalize_input=False)
        self.native_input_signature = None
        for path in self.h5_paths:
            with h5py.File(path, "r") as handle:
                signature = self._read_native_signature(handle, path)
                if self.native_input_signature is None:
                    self.native_input_signature = signature
                elif self.native_input_signature != signature:
                    raise ValueError("ACA native physical/feature axes differ across HDF5 inputs")

    def __getitem__(self, idx):
        file_idx, sample_idx = self.samples[idx]
        handle = self._h5(file_idx)
        features = {}
        for key in ("log_mel", "gcc_phat"):
            value = np.asarray(handle[f"{self.feature_group}/{key}"][sample_idx], dtype=np.float32)
            if not np.isfinite(value).all():
                raise ValueError(f"Nonfinite native ACA {key}")
            features[key] = torch.from_numpy(value)
        return features, torch.tensor([self.labels[idx]], dtype=torch.float32)


class AcaNativeDataset(_NativeAcaDataset):
    feature_group = "aca"

    def _read_native_signature(self, handle, path):
        if "aca" not in handle:
            raise ValueError(f"{path} requires native /aca log_mel and gcc_phat features")
        group = handle["aca"]
        if ("feature_metadata_json" not in group.attrs
                or any(key not in group for key in ("log_mel", "gcc_phat"))):
            raise ValueError(f"{path} has incomplete native ACA features or metadata")
        signature = json.loads(group.attrs["feature_metadata_json"])
        signature["log_mel_shape"] = list(group["log_mel"].shape[1:])
        signature["gcc_phat_shape"] = list(group["gcc_phat"].shape[1:])
        count = len(handle["y_range_km"])
        if group["log_mel"].shape[0] != count or group["gcc_phat"].shape[0] != count:
            raise ValueError("ACA native features and labels have different sample counts")
        return signature


class AcaAuthorNativeDataset(_NativeAcaDataset):
    feature_group = "aca_author"

    def _read_native_signature(self, handle, path):
        return aca_author_signature(handle, count=len(handle["y_range_km"]),
                                    elements=len(self.input_signature["element_idx"]))


def dataset_class_for_model(model_name, default_class):
    if model_name == "scm_aca_paper_range":
        return AcaNativeDataset
    if model_name == "scm_aca_author_range":
        return AcaAuthorNativeDataset
    if model_name in {
        "scm_ld_paper_range",
        "scm_audio_proto_kernel_net_range",
        "scm_complex_conformer_proto_net_range",
        "scm_complex_bridge_proto_net_range",
    }:
        return IndexedScmDataset
    if model_name in {
        "audio_proto_kernel_net_range",
        "complex_conformer_proto_net_range",
        "complex_bridge_proto_net_range",
    }:
        return IndexedRbdDataset
    return default_class


def native_signature(dataset):
    return getattr(dataset, "native_input_signature", None)
