"""Shared input reconstruction and explicit training-stage provenance guards."""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch


def validate_shape_config(config) -> int:
    p = config.input_pairs
    if isinstance(p, bool) or not isinstance(p, int) or p < 1:
        raise ValueError("input_pairs must be a positive triangular count.")
    e = (math.isqrt(1 + 8 * p) - 1) // 2
    if e * (e + 1) // 2 != p:
        raise ValueError("input_pairs is not triangular.")
    if isinstance(config.input_freq_bins, bool) or not isinstance(config.input_freq_bins, int) or config.input_freq_bins < 1:
        raise ValueError("input_freq_bins must be a positive integer.")
    return e


def unpack_features(x):
    return x["features"] if isinstance(x, Mapping) else x


def full_scm_channels(x: torch.Tensor, elements: int, frequencies: int) -> torch.Tensor:
    """Hermitian-complete column-major packed SCM to ``[B,2F,E,E]``.

    Frequency channels are ``real(f0),imag(f0),real(f1),imag(f1),...``.
    Lower-triangle imaginary signs are negated; the original diagonal is kept.
    """
    p = elements * (elements + 1) // 2
    if x.ndim != 4 or tuple(x.shape[1:]) != (2, p, frequencies):
        raise ValueError(f"Expected SCM [B,2,{p},{frequencies}].")
    rows, cols = [], []
    for col in range(elements):
        for row in range(col + 1):
            rows.append(row)
            cols.append(col)
    ri = torch.tensor(rows, device=x.device)
    ci = torch.tensor(cols, device=x.device)
    out = x.new_zeros((x.shape[0], frequencies, 2, elements, elements))
    out[:, :, 0, ri, ci] = x[:, 0].transpose(1, 2)
    out[:, :, 1, ri, ci] = x[:, 1].transpose(1, 2)
    off = ri != ci
    out[:, :, 0, ci[off], ri[off]] = x[:, 0, off].transpose(1, 2)
    out[:, :, 1, ci[off], ri[off]] = -x[:, 1, off].transpose(1, 2)
    return out.reshape(x.shape[0], 2 * frequencies, elements, elements)


def require_transfer_provenance(provenance: Mapping | None) -> dict:
    """Reject an untraceable claim of pretraining; never synthesize source data.

    Loading the weights remains the runtime's responsibility. It must set
    ``weights_loaded`` only after validating the checkpoint digest/identity.
    """
    if not isinstance(provenance, Mapping):
        raise ValueError("Transfer requires validated pretrained checkpoint provenance.")
    required = ("checkpoint_sha256", "source_dataset_sha256", "source_domain", "pretraining_run_id")
    if any(not isinstance(provenance.get(k), str) or not provenance[k].strip() for k in required):
        raise ValueError(f"Transfer provenance requires nonempty {required}.")
    if provenance.get("weights_loaded") is not True:
        raise ValueError("Transfer is unavailable until pretrained weights have been loaded and verified.")
    for name in ("checkpoint_sha256", "source_dataset_sha256"):
        value = provenance[name]
        if len(value) != 64 or any(c not in "0123456789abcdefABCDEF" for c in value):
            raise ValueError(f"{name} must be an actual SHA-256 hex digest.")
    return dict(provenance)
