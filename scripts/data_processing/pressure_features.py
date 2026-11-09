"""Synchronous complex pressure snapshots for coherent physical processors.

This is an additional HDF5 representation, never inferred from averaged SCM or
beam-projected RBD. Existing /X definitions are unchanged. No cross-frequency or
cross-snapshot averaging is performed here.
"""
from __future__ import annotations

import numpy as np

from scripts.data_processing.feature_math import snapshot_fft

PRESSURE_SCHEMA = "synchronous-pressure-v1"
PRESSURE_AXES = "sample,snapshot,element,frequency,real_imag"


def pressure_snapshots(signal, samples, step, bins, *, fft_window, center_snapshots):
    """Return [snapshot,element,frequency,real_imag] unnormalized FFT values."""
    spectra = snapshot_fft(signal, samples, step, bins,
                           fft_window=fft_window, center_snapshots=center_snapshots)
    spectra = spectra.transpose(2, 0, 1)
    packed = np.stack((spectra.real, spectra.imag), axis=-1).astype(np.float32)
    if not np.isfinite(packed).all():
        raise ValueError("Pressure snapshots contain nonfinite or overflowing FFT values")
    return packed


def create_pressure_datasets(handle, *, count, snapshots, elements, frequencies,
                             snapshot_duration_s, snapshot_step_s, fft_window, centering):
    group = handle.create_group("pressure")
    group.attrs.update(schema=PRESSURE_SCHEMA, normalization="none", axis_order=PRESSURE_AXES,
                       snapshot_duration_s=snapshot_duration_s, snapshot_step_s=snapshot_step_s,
                       fft_window=fft_window, signal_centering=centering)
    values = group.create_dataset("snapshots", shape=(count, snapshots, elements, frequencies, 2),
                                  dtype="float32", chunks=(1, snapshots, elements, frequencies, 2),
                                  compression="gzip", shuffle=True)
    values.attrs["axis_order"] = PRESSURE_AXES
    group.create_dataset("snapshot_start_s", shape=(count, snapshots), dtype="float64")


def validate_pressure_group(handle, *, count, elements, frequencies):
    """Validate the additional representation and its support against /time."""
    group = handle["pressure"]
    if group.attrs.get("schema") != PRESSURE_SCHEMA or group.attrs.get("normalization") != "none":
        raise ValueError("Unsupported pressure schema or normalization")
    data = group["snapshots"]
    if (data.ndim != 5 or data.shape[0] != count or data.shape[1] < 1
            or data.shape[2:] != (elements, frequencies, 2)
            or data.attrs.get("axis_order") != PRESSURE_AXES):
        raise ValueError("Pressure axes disagree with HDF5 physical input signature")
    starts = np.asarray(group["snapshot_start_s"])
    duration = float(group.attrs["snapshot_duration_s"])
    step = float(group.attrs["snapshot_step_s"])
    if not np.isfinite([duration, step]).all() or duration <= 0 or step <= 0:
        raise ValueError("Invalid pressure snapshot duration/step")
    expected = np.asarray(handle["time/window_start_s"]).reshape(-1, 1) + np.arange(data.shape[1]) * step
    stops = np.asarray(handle["time/window_stop_s"]).reshape(-1)
    if (starts.shape != data.shape[:2] or not np.isfinite(starts).all()
            or not np.allclose(starts, expected, rtol=0, atol=1e-8)
            or not np.allclose(starts[:, -1] + duration, stops, rtol=0, atol=1e-8)):
        raise ValueError("Pressure snapshots disagree with sample support")
    for offset in range(0, count, 32):
        if not np.isfinite(data[offset:offset + 32]).all():
            raise ValueError("Pressure snapshots contain nonfinite values")
    return {"schema": PRESSURE_SCHEMA, "shape": list(data.shape)}
