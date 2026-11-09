"""Shared HDF5 contract for the historical full ACA native input."""
from __future__ import annotations

import json


ACA_AUTHOR_SHAPES = {"log_mel": (21, 75, 64), "gcc_phat": (210, 75, 64)}
_AXES = {"log_mel": ["element", "frame", "mel"], "gcc_phat": ["pair", "frame", "lag"]}
_METADATA = {
    "feature_version": "aca-author-history-v1",
    "source": "raw_audio",
    "source_code_commit": "da7e9329c93622ee87a7ba095075afd85b3ecca5",
    "source_parameters_commit": "357e8ecbe4e272697087d1f478daa76265de795f",
    "librosa_reference_version": "0.10.2.post1",
    "record_centering": "none",
    "fs_hz": 1500,
    "element_indices_zero_based": list(range(21)),
    "pair_element_indices_zero_based": [[i, j] for i in range(21) for j in range(i + 1, 21)],
    "n_fft": 1024,
    "n_mels": 64,
    "win_length": 40,
    "hop_length": 20,
    "window": "periodic_hann",
    "frame_centered": True,
    "frame_padding": "constant_zero",
    "frame_center_samples": list(range(0, 1500, 20)),
    "frame_start_samples": list(range(-20, 1480, 20)),
    "mel_scale": "slaney_triangular_area_normalized",
    "power_db_reference": 1.0,
    "power_db_amin": 1e-10,
    "power_db_top_db_per_element": 80.0,
    "gcc_cross_spectrum": "conj(first)*second",
    "gcc_phat_definition": "exp(1j*angle(cross_spectrum))",
    "gcc_lag_samples": list(range(-32, 32)),
    **{key + "_axis_order": axes for key, axes in _AXES.items()},
}


def aca_author_signature(handle, *, count: int, elements: int) -> dict:
    """Check physical support, native axes and metadata without scanning feature values."""
    import numpy as np

    if elements != 21 or "aca_author" not in handle:
        raise ValueError("Historical ACA requires native /aca_author and the full 21-element SCM carrier")
    group = handle["aca_author"]
    if "feature_metadata_json" not in group.attrs:
        raise ValueError("Missing /aca_author feature metadata")
    metadata = json.loads(group.attrs["feature_metadata_json"])
    if not isinstance(metadata, dict) or set(metadata) != set(_METADATA) | {"mel_center_hz"}:
        raise ValueError("Invalid /aca_author feature metadata schema")
    for key, expected in _METADATA.items():
        if metadata[key] != expected:
            raise ValueError(f"Invalid /aca_author feature metadata: {key}")
    mel_centers = metadata["mel_center_hz"]
    if (not isinstance(mel_centers, list) or len(mel_centers) != 64
            or any(type(value) not in {int, float} for value in mel_centers)
            or not np.allclose(mel_centers, np.arange(1, 65) * (750.0 / 65), rtol=0.0, atol=1e-10)):
        raise ValueError("Invalid /aca_author Mel frequency axis")

    time_keys = ("time/sample_start_idx", "time/sample_stop_idx", "time/window_start_s", "time/window_stop_s")
    if any(key not in handle for key in time_keys):
        raise ValueError("Historical ACA requires explicit raw window support")
    first, last, start, stop = (np.asarray(handle[key]).reshape(-1) for key in time_keys)
    if (any(values.shape != (count,) for values in (first, last, start, stop))
            or not np.all(first >= 1) or not np.all(last >= first)
            or not np.all(last - first == 1499)
            or not np.allclose(stop - start, 1.0, rtol=0.0, atol=1e-8)):
        raise ValueError("Historical ACA requires exactly 1 s and 1500 raw frames per window")

    signature = dict(metadata)
    for key, shape in ACA_AUTHOR_SHAPES.items():
        if key not in group or group[key].shape != (count, *shape) or group[key].dtype != np.dtype("float32"):
            raise ValueError(f"Invalid /aca_author/{key} shape or dtype")
        if group[key].attrs.get("axis_order") != "sample," + ",".join(_AXES[key]):
            raise ValueError(f"Invalid /aca_author/{key} axis_order")
        signature[key + "_shape"] = list(shape)
    return signature
