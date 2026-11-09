"""Native log-Mel/GCC-PHAT features for a disclosed ACA-Net input adaptation.

Vo et al. (EUSIPCO 2025), p. 238 specifies Hann length 40 and 50% overlap.
FFT size, Mel filters, lag extent and four-sensor subset below are explicit
implementation choices, not parameters recovered from the paper. No SCM input
is used: these features must be computed from the raw segment.
"""
from __future__ import annotations

import numpy as np


def aca_features(
    signal,
    fs: float,
    *,
    element_indices=None,
    n_fft: int = 256,
    n_mels: int = 64,
    win_length: int = 40,
    hop_length: int = 20,
    gcc_max_lag: int = 64,
    fmin: float = 0.0,
    fmax: float | None = None,
    eps: float = 1.0e-10,
):
    """Return ``(features, metadata)`` from raw real ``[element, sample]``.

    Features are float32 ``log_mel [C,M,T]`` and ``gcc_phat [C(C-1)/2,L,T]``.
    Frames are left-aligned, unpadded and wholly inside the input segment. GCC
    uses ``FFT_i * conj(FFT_j)`` for ``i < j`` and ordered signed sample lags.
    Absolute segment offsets and the full array signature belong to the caller.
    """
    x = np.asarray(signal)
    if x.ndim != 2 or np.iscomplexobj(x) or not np.isfinite(x).all():
        raise ValueError("ACA requires finite real signal [element,sample].")
    if x.shape[0] < 2 or not np.isfinite(fs) or fs <= 0:
        raise ValueError("ACA requires at least two elements and positive finite fs.")
    for name, value in (("n_fft", n_fft), ("n_mels", n_mels), ("win_length", win_length), ("hop_length", hop_length), ("gcc_max_lag", gcc_max_lag)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if n_fft < win_length or x.shape[1] < win_length or hop_length > win_length:
        raise ValueError("Require n_fft >= win_length, a complete frame, and hop <= win_length.")
    if 2 * gcc_max_lag + 1 > n_fft:
        raise ValueError("GCC signed lag interval must not alias modulo n_fft.")
    fmax = float(fs / 2 if fmax is None else fmax)
    if not (np.isfinite(fmin) and np.isfinite(fmax) and 0 <= fmin < fmax <= fs / 2):
        raise ValueError("Require 0 <= fmin < fmax <= fs/2.")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive.")
    if element_indices is None:
        indices = np.rint(np.linspace(0, x.shape[0] - 1, min(4, x.shape[0]))).astype(np.int64)
    else:
        raw = np.asarray(element_indices)
        if raw.ndim != 1 or raw.dtype.kind not in "iu" or raw.dtype.kind == "b":
            raise ValueError("element_indices must be a one-dimensional integer sequence.")
        indices = raw.astype(np.int64)
    if indices.size < 2 or np.any(indices < 0) or np.any(indices >= x.shape[0]) or np.any(np.diff(indices) <= 0):
        raise ValueError("ACA element_indices must be increasing, distinct and in bounds.")

    starts = np.arange(0, x.shape[1] - win_length + 1, hop_length, dtype=np.int64)
    frames = np.lib.stride_tricks.sliding_window_view(x[indices].astype(np.float64), win_length, axis=-1)[:, ::hop_length, :]
    window = np.hanning(win_length)
    spectrum = np.fft.rfft(frames * window, n=n_fft, axis=-1)  # [C,T,K]
    frequencies = np.fft.rfftfreq(n_fft, 1.0 / float(fs))
    mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    inv_mel = lambda value: 700.0 * (10.0 ** (value / 2595.0) - 1.0)
    edges = inv_mel(np.linspace(mel(float(fmin)), mel(fmax), n_mels + 2))
    lower = (frequencies[None, :] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    upper = (edges[2:, None] - frequencies[None, :]) / (edges[2:] - edges[1:-1])[:, None]
    filters = np.maximum(0.0, np.minimum(lower, upper))
    # No per-frame/element energy normalization: log-Mel retains spectral energy.
    power = spectrum.real**2 + spectrum.imag**2
    log_mel = np.log(np.einsum("ctk,mk->cmt", power, filters) + eps)
    pair_i, pair_j = np.triu_indices(indices.size, k=1)
    cross = spectrum[pair_i] * spectrum[pair_j].conj()
    phat = cross / np.maximum(np.abs(cross), eps)
    corr = np.fft.irfft(phat, n=n_fft, axis=-1)
    lags = np.arange(-gcc_max_lag, gcc_max_lag + 1, dtype=np.int64)
    gcc = corr[:, :, lags % n_fft].transpose(0, 2, 1)
    features = {"log_mel": log_mel.astype(np.float32), "gcc_phat": gcc.astype(np.float32)}
    if any(not np.isfinite(value).all() for value in features.values()):
        raise ValueError("ACA feature computation produced nonfinite float32 values.")
    metadata = {
        "feature_version": "aca-native-adaptation-v1",
        "source": "raw_audio",
        "fs_hz": float(fs),
        "original_num_elements": int(x.shape[0]),
        "element_indices_zero_based": indices.tolist(),
        "pair_element_indices_zero_based": np.stack((indices[pair_i], indices[pair_j]), axis=1).tolist(),
        "n_fft": int(n_fft), "n_mels": int(n_mels), "win_length": int(win_length),
        "hop_length": int(hop_length), "gcc_max_lag": int(gcc_max_lag),
        "fmin_hz": float(fmin), "fmax_hz": fmax, "eps": float(eps),
        "window": "symmetric_hann", "frame_centered": False, "frame_padding": "none",
        "log_definition": "natural_log_power_plus_eps", "mel_scale": "htk_triangular_no_area_norm",
        "mel_center_hz": edges[1:-1].tolist(), "gcc_lag_samples": lags.tolist(),
        "frame_start_samples": starts.tolist(),
        "log_mel_axis_order": ["element", "mel", "frame"],
        "gcc_phat_axis_order": ["pair", "lag", "frame"],
        "paper_fidelity": "core_features_with_explicit_fft_mel_lag_and_aperture_adaptation",
    }
    return features, metadata
