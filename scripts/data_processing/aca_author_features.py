"""Native input candidate for the author's historical full ACA implementation.

Feature source: https://github.com/qtvo93/spiking-nw-ssl/blob/da7e9329c93622ee87a7ba095075afd85b3ecca5/underwater-ssl/utils/feature_extraction.py
The historical VLA parameters are from 357e8ecbe4e272697087d1f478daa76265de795f.
The feature source pins librosa 0.10.2.post1. The implementation below uses its
default centering, Slaney filters and decibel scaling with frozen dependencies.
Input is already selected, ordered raw 1 s audio. This frontend does not define
the final paper's channel selection, input calibration or train/test protocol.
"""
from __future__ import annotations

import numpy as np
from scipy.signal.windows import hann


ACA_AUTHOR_FEATURE_VERSION = "aca-author-history-v1"
_CHANNELS = 21
_FS_HZ = 1500
_N_FFT = 1024
_N_BINS = 64
_WIN = 40
_HOP = 20
_FRAMES = _FS_HZ // _HOP


def _slaney_mel_filters() -> tuple[np.ndarray, np.ndarray]:
    # The Slaney scale is linear below 1000 Hz, which covers the entire band.
    hz_per_mel = 200.0 / 3
    edges_hz = hz_per_mel * np.linspace(0.0, (_FS_HZ / 2) / hz_per_mel, _N_BINS + 2)
    fft_hz = np.fft.rfftfreq(_N_FFT, 1.0 / _FS_HZ)
    widths = np.diff(edges_hz)
    rising = (fft_hz[None, :] - edges_hz[:-2, None]) / widths[:-1, None]
    falling = (edges_hz[2:, None] - fft_hz[None, :]) / widths[1:, None]
    filters = np.clip(np.minimum(rising, falling), 0.0, None).astype(np.float32)
    # librosa stores the triangles as float32 before applying area normalization.
    filters *= (2.0 / (edges_hz[2:] - edges_hz[:-2]))[:, None]
    return filters, edges_hz[1:-1]


def aca_author_features(signal, fs: float) -> tuple[dict, dict]:
    """Return native float32 features and feature metadata from real [21,1500].

    Mel and GCC axes are [element,frame,mel] and [pair,frame,lag]. Channels
    follow the supplied raw order. Pair channels are (0,1), (0,2), ..., (19,20),
    ordered by first index and then second, and use conj(X_first) * X_second.
    """
    audio = np.asarray(signal)
    if audio.shape != (_CHANNELS, _FS_HZ) or audio.dtype.kind not in "fiu" or not np.isfinite(audio).all():
        raise ValueError("Historical ACA features require finite real raw audio [21,1500].")
    if not np.isfinite(fs) or fs != _FS_HZ:
        raise ValueError("Historical ACA features require raw audio sampled at exactly 1500 Hz.")

    # Center the periodic Hann inside the FFT window, and the FFT window
    # at each frame's timestamp. The source discards the final centered frame.
    padding = (_N_FFT - _WIN) // 2
    fft_window = np.pad(hann(_WIN, sym=False), (padding, padding))
    padded = np.pad(audio.astype(np.float64), ((0, 0), (_N_FFT // 2, _N_FFT // 2)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, _N_FFT, axis=-1)[:, :_FRAMES * _HOP:_HOP]
    spectrum = np.fft.rfft(frames * fft_window, axis=-1)

    filters, mel_centers = _slaney_mel_filters()
    log_mel = np.empty((_CHANNELS, _FRAMES, _N_BINS), dtype=np.float32)
    for index, spectra in enumerate(spectrum):
        mel_power = np.abs(spectra) ** 2 @ filters.T
        db = 10.0 * np.log10(np.maximum(mel_power, 1e-10))
        log_mel[index] = np.maximum(db, db.max() - 80.0)

    pair_i, pair_j = np.triu_indices(_CHANNELS, k=1)
    lags = np.arange(-_N_BINS // 2, _N_BINS // 2)
    gcc = np.empty((len(pair_i), _FRAMES, _N_BINS), dtype=np.float32)
    for pair, (first, second) in enumerate(zip(pair_i, pair_j, strict=True)):
        cross = spectrum[first].conj() * spectrum[second]
        # The phase-only source transform maps exactly zero cross-power to 1+0j.
        correlation = np.fft.irfft(np.exp(1j * np.angle(cross)), n=_N_FFT, axis=-1)
        gcc[pair] = correlation[:, lags]
    if not (np.isfinite(log_mel).all() and np.isfinite(gcc).all()):
        raise ValueError("Historical ACA feature computation produced nonfinite values.")

    metadata = {
        "feature_version": ACA_AUTHOR_FEATURE_VERSION,
        "source": "raw_audio",
        "source_code_commit": "da7e9329c93622ee87a7ba095075afd85b3ecca5",
        "source_parameters_commit": "357e8ecbe4e272697087d1f478daa76265de795f",
        "librosa_reference_version": "0.10.2.post1",
        "fs_hz": _FS_HZ,
        "element_indices_zero_based": list(range(_CHANNELS)),
        "pair_element_indices_zero_based": np.column_stack((pair_i, pair_j)).tolist(),
        "n_fft": _N_FFT,
        "n_mels": _N_BINS,
        "win_length": _WIN,
        "hop_length": _HOP,
        "window": "periodic_hann",
        "frame_centered": True,
        "frame_padding": "constant_zero",
        "frame_center_samples": (np.arange(_FRAMES) * _HOP).tolist(),
        "frame_start_samples": (np.arange(_FRAMES) * _HOP - _WIN // 2).tolist(),
        "mel_scale": "slaney_triangular_area_normalized",
        "mel_center_hz": mel_centers.tolist(),
        "power_db_reference": 1.0,
        "power_db_amin": 1e-10,
        "power_db_top_db_per_element": 80.0,
        "gcc_cross_spectrum": "conj(first)*second",
        "gcc_phat_definition": "exp(1j*angle(cross_spectrum))",
        "gcc_lag_samples": lags.tolist(),
        "log_mel_axis_order": ["element", "frame", "mel"],
        "gcc_phat_axis_order": ["pair", "frame", "lag"],
    }
    return {"log_mel": log_mel, "gcc_phat": gcc}, metadata
