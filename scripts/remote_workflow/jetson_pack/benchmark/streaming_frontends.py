"""Streaming acoustic frontends for Topic 11 Jetson Orin NX real-time replay.

Implements all five acoustic frontends strictly matching offline haiqin feature
generation, compatible with Python 3.10 + NumPy 1.23.5 + SciPy 1.8.0:
  1. Q1 narrowband SCM (1 s single snapshot, symmetric Hann, demean, 22 tones)
  2. Q3 broadband SCM (9 s = 17 x 1 s snapshots @ 0.5 s hop, 17-slot complex128
     ring buffer + 750-sample tail buffer, 64 HTK Mel-snapped bins)
  3. ACA-Author native (1 s no demean, periodic Hann win=40 hop=20 n_fft=1024,
     75 frames, Slaney float32 area-normalized Log-Mel [21,75,64] + row-major
     i<j GCC-PHAT [210,75,64] with conj(X_i)*X_j)
  4. LD-Paper native (1 s boxcar no demean, rfft 9 shallow tones, unit-L2 SCM)
  5. MTCL-Paper native (2 s no demean, unit-L2 Kaiser beta=8.6, 12 deep tones
     +/-0.5 Hz peak search across 21-element summed power, exact half-second
     3,000-sample slicing)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.signal.windows import hann as scipy_hann

from scripts.remote_workflow.jetson_pack.benchmark import (
    FIRST_WINDOW_CENTER_S,
    FS_HZ,
    NUM_ELEMENTS,
    NUM_SCM_PAIRS,
    SLICE_NUM_SAMPLES,
    SLICE_START_S,
    WINDOW_COUNT,
)

# Exact 0-based FFT bins (= Hz for 1 s FFT at 1500 Hz)
Q1_DEEP_HZ: tuple[int, ...] = (49, 64, 79, 94, 112, 130, 148, 166, 201, 235, 283, 338, 388)
Q1_SHALLOW_HZ: tuple[int, ...] = (109, 127, 145, 163, 198, 232, 280, 335, 385)
Q1_FREQ_BINS: np.ndarray = np.unique(np.asarray(Q1_DEEP_HZ + Q1_SHALLOW_HZ, dtype=np.int64))
assert len(Q1_FREQ_BINS) == 22

LD_FREQ_BINS: np.ndarray = np.asarray(Q1_SHALLOW_HZ, dtype=np.int64)
assert len(LD_FREQ_BINS) == 9

MTCL_NOMINAL_HZ: np.ndarray = np.asarray(
    (49, 64, 79, 94, 112, 130, 148, 166, 201, 235, 283, 338), dtype=np.int64
)
assert len(MTCL_NOMINAL_HZ) == 12


def compute_q3_mel64_bins() -> np.ndarray:
    """Exact HTK Mel 64-bin snap over [1.0, 750.0] Hz matching feature_math.py:189-203."""
    full_freqs = np.arange(FS_HZ // 2 + 1, dtype=np.float64)  # 0..750 Hz
    low, high = 1.0, 750.0
    m_lo = 2595.0 * np.log10(1.0 + low / 700.0)
    m_hi = 2595.0 * np.log10(1.0 + high / 700.0)
    centers = 700.0 * (10.0 ** (np.linspace(m_lo, m_hi, 64) / 2595.0) - 1.0)
    raw_bins = np.asarray([int(np.argmin(np.abs(full_freqs - f))) for f in centers], dtype=np.int64)
    bins = np.unique(raw_bins).astype(np.int64)
    if len(bins) != 64:
        raise RuntimeError(f"Expected 64 unique Q3 Mel bins, got {len(bins)}")
    return bins


Q3_FREQ_BINS: np.ndarray = compute_q3_mel64_bins()


def column_major_upper_pairs(elements: int = NUM_ELEMENTS) -> tuple[np.ndarray, np.ndarray]:
    """Column-major upper-triangle indices i <= j (231 pairs for 21 elements)."""
    pairs = [(i, j) for j in range(elements) for i in range(j + 1)]
    pi = np.asarray([p[0] for p in pairs], dtype=np.int64)
    pj = np.asarray([p[1] for p in pairs], dtype=np.int64)
    return pi, pj


_SCM_PAIR_I, _SCM_PAIR_J = column_major_upper_pairs(NUM_ELEMENTS)
_SCM_DIAG_MASK = _SCM_PAIR_I == _SCM_PAIR_J


def window_center_s(window_idx: int) -> float:
    if not (0 <= window_idx < WINDOW_COUNT):
        raise IndexError(f"window_idx={window_idx} outside [0, {WINDOW_COUNT})")
    return FIRST_WINDOW_CENTER_S + float(window_idx)


def slice_bounds_local(frontend_kind: str, window_idx: int) -> tuple[int, int]:
    """Exact 0-based [start, stop) inside the [3598.0, 4306.0) s buffer (1,062,000 samples).

    Center for window k is 3602.5 + k => local center = (4.5 + k) * 1500 = 6750 + 1500*k.
    """
    if not (0 <= window_idx < WINDOW_COUNT):
        raise IndexError(f"window_idx={window_idx} outside [0, {WINDOW_COUNT})")
    center_local = 6750 + 1500 * window_idx
    if frontend_kind == "q3_scm":
        start, stop = center_local - 6750, center_local + 6750  # 13,500 samples (9 s)
    elif frontend_kind in ("q1_scm", "aca_author", "ld_native"):
        start, stop = center_local - 750, center_local + 750    # 1,500 samples (1 s)
    elif frontend_kind == "mtcl_native":
        start, stop = center_local - 1500, center_local + 1500  # 3,000 samples (2 s, half-sec start)
    else:
        raise ValueError(f"Unknown frontend_kind: {frontend_kind!r}")
    if start < 0 or stop > SLICE_NUM_SAMPLES:
        raise ValueError(f"Local slice [{start}, {stop}) out of bounds for [0, {SLICE_NUM_SAMPLES})")
    return start, stop


def _scm_snapshot_outer(
    snap_21x1500: np.ndarray,
    hann_sym: np.ndarray,
    freq_bins: np.ndarray,
    norm_floor: float = 1.0e-12,
) -> np.ndarray:
    """Compute one normalized snapshot's upper-triangle outer product complex128 [231, F]."""
    if snap_21x1500.shape != (NUM_ELEMENTS, FS_HZ):
        raise ValueError(f"Expected snapshot shape {(NUM_ELEMENTS, FS_HZ)}, got {snap_21x1500.shape}")
    centered = snap_21x1500.astype(np.float64, copy=False)
    centered = centered - np.mean(centered, axis=1, keepdims=True)
    windowed = centered * hann_sym[None, :]
    spec = np.fft.fft(windowed, axis=1)[:, freq_bins]  # complex128 [21, F]
    norms = np.maximum(np.linalg.norm(spec, axis=0, keepdims=True), norm_floor)
    vec = spec / norms
    return vec[_SCM_PAIR_I, :] * vec[_SCM_PAIR_J, :].conj()  # complex128 [231, F]


def _pressure_to_scm_chw(pressure_21xf: np.ndarray) -> np.ndarray:
    """Exact match to simulation_bank.pressure_to_scm, returning CHW float32 [1, 2, 231, F]."""
    p = np.asarray(pressure_21xf, dtype=np.complex128)
    if p.ndim != 2 or p.shape[0] != NUM_ELEMENTS or not np.isfinite(p).all():
        raise ValueError(f"Invalid pressure shape/values: {p.shape}")
    norm = np.sqrt(np.sum(np.abs(p) ** 2, axis=0, keepdims=True))
    if np.any(norm == 0.0) or not np.isfinite(norm).all():
        raise ValueError("Zero or nonfinite array norm in pressure_to_scm")
    normalized = p / norm
    outer = normalized[_SCM_PAIR_I, :] * normalized[_SCM_PAIR_J, :].conj()  # [231, F]
    out = np.empty((1, 2, NUM_SCM_PAIRS, p.shape[1]), dtype=np.float32)
    out[0, 0] = outer.real.astype(np.float32)
    imag = outer.imag.copy()
    imag[_SCM_DIAG_MASK, :] = 0.0
    out[0, 1] = imag.astype(np.float32)
    return out


class Q1ScmFrontend:
    """Q1 narrowband 1 s SCM frontend -> float32 [1, 2, 231, 22]."""

    kind = "q1_scm"

    def __init__(self, norm_floor: float = 1.0e-12) -> None:
        self.norm_floor = float(norm_floor)
        self.hann_sym = np.hanning(FS_HZ).astype(np.float64)
        self.freq_bins = Q1_FREQ_BINS.copy()

    def reset(self) -> None:
        pass

    def process_window_slice(self, wave_21x1500: np.ndarray) -> np.ndarray:
        outer = _scm_snapshot_outer(wave_21x1500, self.hann_sym, self.freq_bins, self.norm_floor)
        out = np.empty((1, 2, NUM_SCM_PAIRS, len(self.freq_bins)), dtype=np.float32)
        out[0, 0] = outer.real.astype(np.float32)
        out[0, 1] = outer.imag.astype(np.float32)
        return out

    def process_buffer_window(self, full_slice: np.ndarray, window_idx: int) -> np.ndarray:
        s, e = slice_bounds_local(self.kind, window_idx)
        return self.process_window_slice(full_slice[:, s:e])


class Q3ScmFrontend:
    """Q3 broadband 9 s (17 x 1 s @ 0.5 s hop) streaming SCM frontend -> float32 [1, 2, 231, 64].

    Maintains a 17-slot complex128 ring buffer and a 750-sample float64 raw tail
    buffer. Each 1 s step reuses 15 previous snapshots and computes only the 2
    newly completed snapshots, then sums all 17 slots in strict chronological
    order (oldest -> newest) before dividing by 17 and casting to float32.
    """

    kind = "q3_scm"
    num_snapshots = 17
    hop_samples = 750  # 0.5 s

    def __init__(self, norm_floor: float = 1.0e-12) -> None:
        self.norm_floor = float(norm_floor)
        self.hann_sym = np.hanning(FS_HZ).astype(np.float64)
        self.freq_bins = Q3_FREQ_BINS.copy()
        self.ring = np.zeros((self.num_snapshots, NUM_SCM_PAIRS, len(self.freq_bins)), dtype=np.complex128)
        self.tail = np.zeros((NUM_ELEMENTS, self.hop_samples), dtype=np.float64)
        self._write_pos = 0
        self._filled = 0
        self._last_window_idx: int | None = None
        self._snap_scratch = np.empty((NUM_ELEMENTS, FS_HZ), dtype=np.float64)

    def reset(self) -> None:
        self.ring.fill(0.0)
        self.tail.fill(0.0)
        self._write_pos = 0
        self._filled = 0
        self._last_window_idx = None

    def _push_snapshot(self, outer_231x64: np.ndarray) -> None:
        self.ring[self._write_pos] = outer_231x64
        self._write_pos = (self._write_pos + 1) % self.num_snapshots
        if self._filled < self.num_snapshots:
            self._filled += 1

    def _reduce_chronological(self) -> np.ndarray:
        if self._filled < self.num_snapshots:
            raise RuntimeError(
                f"Q3 ring buffer underfilled ({self._filled}/{self.num_snapshots}); prefill first."
            )
        # Oldest slot is at _write_pos; sum chronologically to match offline np.einsum order.
        acc = np.zeros((NUM_SCM_PAIRS, len(self.freq_bins)), dtype=np.complex128)
        pos = self._write_pos
        for _ in range(self.num_snapshots):
            acc += self.ring[pos]
            pos = (pos + 1) % self.num_snapshots
        acc /= float(self.num_snapshots)
        out = np.empty((1, 2, NUM_SCM_PAIRS, len(self.freq_bins)), dtype=np.float32)
        out[0, 0] = acc.real.astype(np.float32)
        out[0, 1] = acc.imag.astype(np.float32)
        return out

    def prefill_15_snapshots(self, full_9s_21x13500: np.ndarray, *, window_idx: int | None = None) -> None:
        """Fill the first 15 snapshots [0..12000) and tail [11250..12000) prior to final 1 s arrival."""
        if full_9s_21x13500.shape != (NUM_ELEMENTS, 13_500):
            raise ValueError(f"Expected 9 s slice shape (21, 13500), got {full_9s_21x13500.shape}")
        self.reset()
        for snap_idx in range(15):
            s = snap_idx * self.hop_samples
            outer = _scm_snapshot_outer(
                full_9s_21x13500[:, s : s + FS_HZ], self.hann_sym, self.freq_bins, self.norm_floor
            )
            self._push_snapshot(outer)
        # Tail before the new 1 s block [12000:13500] is [11250:12000]
        self.tail[:] = full_9s_21x13500[:, 11_250:12_000]
        self._last_window_idx = (window_idx - 1) if window_idx is not None else None

    def step_1s(self, new_1s_21x1500: np.ndarray, *, window_idx: int | None = None) -> np.ndarray:
        """Ingest one newly arrived 1 s audio block (1,500 samples), updating 2 snapshots."""
        if new_1s_21x1500.shape != (NUM_ELEMENTS, FS_HZ):
            raise ValueError(f"Expected 1 s block shape (21, 1500), got {new_1s_21x1500.shape}")
        if self._filled < 15:
            raise RuntimeError("Call prefill_15_snapshots() before step_1s().")
        # Snapshot A: [tail(750) | new[:750]]
        self._snap_scratch[:, : self.hop_samples] = self.tail
        self._snap_scratch[:, self.hop_samples :] = new_1s_21x1500[:, : self.hop_samples]
        outer_a = _scm_snapshot_outer(self._snap_scratch, self.hann_sym, self.freq_bins, self.norm_floor)
        # Snapshot B: new[:1500]
        outer_b = _scm_snapshot_outer(new_1s_21x1500, self.hann_sym, self.freq_bins, self.norm_floor)
        # Update tail for next second
        self.tail[:] = new_1s_21x1500[:, self.hop_samples :]
        self._push_snapshot(outer_a)
        self._push_snapshot(outer_b)
        if window_idx is not None:
            self._last_window_idx = window_idx
        return self._reduce_chronological()

    def cold_start_9s(self, full_9s_21x13500: np.ndarray, *, window_idx: int | None = None) -> np.ndarray:
        """Compute all 17 snapshots from an empty ring buffer (cold-start latency measurement)."""
        if full_9s_21x13500.shape != (NUM_ELEMENTS, 13_500):
            raise ValueError(f"Expected 9 s slice shape (21, 13500), got {full_9s_21x13500.shape}")
        self.reset()
        for snap_idx in range(self.num_snapshots):
            s = snap_idx * self.hop_samples
            outer = _scm_snapshot_outer(
                full_9s_21x13500[:, s : s + FS_HZ], self.hann_sym, self.freq_bins, self.norm_floor
            )
            self._push_snapshot(outer)
        self.tail[:] = full_9s_21x13500[:, 12_750:13_500]
        self._last_window_idx = window_idx
        return self._reduce_chronological()

    def process_buffer_window(self, full_slice: np.ndarray, window_idx: int) -> np.ndarray:
        """Process window_idx using incremental step if contiguous, else safe re-prefill."""
        s, e = slice_bounds_local(self.kind, window_idx)
        if self._last_window_idx is None or window_idx != self._last_window_idx + 1 or self._filled < 15:
            self.prefill_15_snapshots(full_slice[:, s:e], window_idx=window_idx)
        return self.step_1s(full_slice[:, e - FS_HZ : e], window_idx=window_idx)


class AcaAuthorFrontend:
    """ACA-Author native frontend -> {'log_mel': [1,21,75,64], 'gcc_phat': [1,210,75,64]}."""

    kind = "aca_author"
    n_fft = 1024
    n_bins = 64
    win_length = 40
    hop_length = 20
    n_frames = FS_HZ // 20  # 75

    def __init__(self) -> None:
        padding = (self.n_fft - self.win_length) // 2
        self.fft_window = np.pad(scipy_hann(self.win_length, sym=False), (padding, padding))
        hz_per_mel = 200.0 / 3.0
        edges_hz = hz_per_mel * np.linspace(0.0, (FS_HZ / 2.0) / hz_per_mel, self.n_bins + 2)
        fft_hz = np.fft.rfftfreq(self.n_fft, 1.0 / FS_HZ)
        widths = np.diff(edges_hz)
        rising = (fft_hz[None, :] - edges_hz[:-2, None]) / widths[:-1, None]
        falling = (edges_hz[2:, None] - fft_hz[None, :]) / widths[1:, None]
        filters = np.clip(np.minimum(rising, falling), 0.0, None).astype(np.float32)
        filters *= (2.0 / (edges_hz[2:] - edges_hz[:-2]))[:, None]
        self.mel_filters_t = filters.T.copy()  # [513, 64]
        self.pair_i, self.pair_j = np.triu_indices(NUM_ELEMENTS, k=1)
        self.lags = np.arange(-self.n_bins // 2, self.n_bins // 2, dtype=np.int64)

    def reset(self) -> None:
        pass

    def process_window_slice(self, wave_21x1500: np.ndarray) -> dict[str, np.ndarray]:
        audio = np.asarray(wave_21x1500, dtype=np.float64)
        if audio.shape != (NUM_ELEMENTS, FS_HZ) or not np.isfinite(audio).all():
            raise ValueError(f"ACA frontend requires finite float64 [21,1500], got {audio.shape}")
        padded = np.pad(audio, ((0, 0), (self.n_fft // 2, self.n_fft // 2)))
        frames = np.lib.stride_tricks.sliding_window_view(padded, self.n_fft, axis=-1)[
            :, : self.n_frames * self.hop_length : self.hop_length
        ]
        spectrum = np.fft.rfft(frames * self.fft_window, axis=-1)  # complex128 [21, 75, 513]

        log_mel = np.empty((1, NUM_ELEMENTS, self.n_frames, self.n_bins), dtype=np.float32)
        for idx in range(NUM_ELEMENTS):
            mel_power = (np.abs(spectrum[idx]) ** 2) @ self.mel_filters_t
            db = 10.0 * np.log10(np.maximum(mel_power, 1.0e-10))
            log_mel[0, idx] = np.maximum(db, db.max() - 80.0)

        gcc = np.empty((1, len(self.pair_i), self.n_frames, self.n_bins), dtype=np.float32)
        for p_idx, (first, second) in enumerate(zip(self.pair_i, self.pair_j, strict=True)):
            cross = spectrum[first].conj() * spectrum[second]
            corr = np.fft.irfft(np.exp(1j * np.angle(cross)), n=self.n_fft, axis=-1)
            gcc[0, p_idx] = corr[:, self.lags]

        return {"log_mel": log_mel, "gcc_phat": gcc}

    def process_buffer_window(self, full_slice: np.ndarray, window_idx: int) -> dict[str, np.ndarray]:
        s, e = slice_bounds_local(self.kind, window_idx)
        return self.process_window_slice(full_slice[:, s:e])


class LdNativeFrontend:
    """LD-Paper native 1 s boxcar uncentered 9-tone SCM frontend -> float32 [1, 2, 231, 9]."""

    kind = "ld_native"

    def __init__(self) -> None:
        self.freq_bins = LD_FREQ_BINS.copy()

    def reset(self) -> None:
        pass

    def process_window_slice(self, wave_21x1500: np.ndarray) -> np.ndarray:
        audio = np.asarray(wave_21x1500, dtype=np.float64)
        if audio.shape != (NUM_ELEMENTS, FS_HZ) or not np.isfinite(audio).all():
            raise ValueError(f"LD frontend requires finite [21,1500], got {audio.shape}")
        spec = np.fft.rfft(audio, axis=-1)[:, self.freq_bins]
        return _pressure_to_scm_chw(spec)

    def process_buffer_window(self, full_slice: np.ndarray, window_idx: int) -> np.ndarray:
        s, e = slice_bounds_local(self.kind, window_idx)
        return self.process_window_slice(full_slice[:, s:e])


class MtclNativeFrontend:
    """MTCL-Paper native 2 s unit-L2 Kaiser(beta=8.6) +/-0.5 Hz peak-search SCM frontend."""

    kind = "mtcl_native"
    window_samples = 3000
    kaiser_beta = 8.6

    def __init__(self) -> None:
        w = np.kaiser(self.window_samples, self.kaiser_beta).astype(np.float64)
        self.window = w / np.linalg.norm(w)
        self.candidates = MTCL_NOMINAL_HZ[:, None] * 2 + np.asarray([-1, 0, 1], dtype=np.int64)[None, :]
        self._tone_idx = np.arange(len(MTCL_NOMINAL_HZ), dtype=np.int64)

    def reset(self) -> None:
        pass

    def process_window_slice_with_bins(
        self, wave_21x3000: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        audio = np.asarray(wave_21x3000, dtype=np.float64)
        if audio.shape != (NUM_ELEMENTS, self.window_samples) or not np.isfinite(audio).all():
            raise ValueError(f"MTCL frontend requires finite [21,3000], got {audio.shape}")
        spectrum = np.fft.rfft(audio * self.window[None, :], axis=1)  # [21, 1501]
        power = np.sum(np.abs(spectrum[:, self.candidates]) ** 2, axis=0)  # [12, 3]
        bins = self.candidates[self._tone_idx, np.argmax(power, axis=1)].astype(np.int64)
        scm_chw = _pressure_to_scm_chw(spectrum[:, bins])
        return scm_chw, bins

    def process_window_slice(self, wave_21x3000: np.ndarray) -> np.ndarray:
        return self.process_window_slice_with_bins(wave_21x3000)[0]

    def process_buffer_window_with_bins(
        self, full_slice: np.ndarray, window_idx: int
    ) -> tuple[np.ndarray, np.ndarray]:
        s, e = slice_bounds_local(self.kind, window_idx)
        return self.process_window_slice_with_bins(full_slice[:, s:e])

    def process_buffer_window(self, full_slice: np.ndarray, window_idx: int) -> np.ndarray:
        return self.process_buffer_window_with_bins(full_slice, window_idx)[0]


def frontend_kind_for_config(config_row: dict[str, Any]) -> str:
    """Map an asset-plan row to its exact acoustic frontend kind."""
    kind = str(config_row["kind"])
    model = str(config_row["model"])
    protocol = str(config_row["protocol"])
    if kind == "nativeq-target":
        if model == "ACA_Author":
            return "aca_author"
        if model == "LD_Paper":
            return "ld_native"
        if model == "MTCL_Paper":
            return "mtcl_native"
        raise ValueError(f"Unknown nativeq-target model: {model!r}")
    if protocol == "Q1":
        return "q1_scm"
    if protocol == "Q3":
        return "q3_scm"
    raise ValueError(f"Unsupported protocol {protocol!r} for config {config_row.get('config_id')!r}")


def make_frontend(frontend_kind: str):
    if frontend_kind == "q1_scm":
        return Q1ScmFrontend()
    if frontend_kind == "q3_scm":
        return Q3ScmFrontend()
    if frontend_kind == "aca_author":
        return AcaAuthorFrontend()
    if frontend_kind == "ld_native":
        return LdNativeFrontend()
    if frontend_kind == "mtcl_native":
        return MtclNativeFrontend()
    raise ValueError(f"Unknown frontend_kind: {frontend_kind!r}")


def _h5_x_to_chw(x_sample: np.ndarray) -> np.ndarray:
    """Convert HDF5 sample [231, F, 2] to model CHW [1, 2, 231, F]."""
    arr = np.asarray(x_sample, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 2:
        raise ValueError(f"Unexpected HDF5 /X sample shape: {arr.shape}")
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...])


DEFAULT_Q3_FUNCTIONAL_SEQUENCE: tuple[int, ...] = (0, 1, 2, 57, 698, 699, 0)


def float32_ordered_keys(a: np.ndarray) -> np.ndarray:
    """Monotonic int64 keys of float32 values: -0.0 and +0.0 share key 0; adjacent floats differ by 1.

    Negative values map to ``-(bits & 0x7FFFFFFF)``.  Round 1 used ``0x80000000 - bits`` on
    int64 values, which made ULP(+0.0, -0.0) = 2**32 and inflated every cross-zero distance.
    """
    arr = np.asarray(a, dtype=np.float32)
    bits = np.ascontiguousarray(arr).view(np.uint32).astype(np.int64)
    return np.where(bits >= 0x80000000, -(bits & 0x7FFFFFFF), bits)


def _validated_float32_pair_and_ulps(
    a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]:
    """Validate two float32 array-likes (exact shape match, non-empty, finite) and compute ULP diffs."""
    fa = np.asarray(a, dtype=np.float32)
    fb = np.asarray(b, dtype=np.float32)
    if fa.shape != fb.shape:
        raise ValueError(
            f"Shape mismatch in ULP calculation (broadcasting forbidden): {fa.shape} vs {fb.shape}"
        )
    if fa.size == 0:
        raise ValueError("Empty arrays are not allowed in ULP calculation")
    if not (np.isfinite(fa).all() and np.isfinite(fb).all()):
        raise ValueError("Nonfinite values in ULP calculation")
    orig_shape = tuple(int(d) for d in fa.shape)
    fa_flat = np.ascontiguousarray(fa).reshape(-1)
    fb_flat = np.ascontiguousarray(fb).reshape(-1)
    ulps = np.abs(float32_ordered_keys(fa_flat) - float32_ordered_keys(fb_flat))
    return fa_flat, fb_flat, ulps, orig_shape


def _float32_ulp_distance(a: np.ndarray, b: np.ndarray) -> int:
    """Maximum ULP distance between two finite, non-empty, same-shape float32 arrays.

    Rejects mismatched shapes (including broadcastable shapes), empty arrays, and NaN/Inf.
    Same-side neighbours are 1 apart, +0/-0 are 0 apart, a cross-zero pair is the sum of
    both sides' distances to zero, and subnormals are continuous with normals.
    """
    _, _, ulps, _ = _validated_float32_pair_and_ulps(a, b)
    return int(np.max(ulps))


def compare_ulp_cross_platform(
    a: np.ndarray,
    b: np.ndarray,
    *,
    near_zero_abs_tol: float = 1.0e-6,
) -> dict[str, Any]:
    """Cross-platform float32 ULP diagnostic (explicitly separate from same-env <= 1 ULP gate).

    Across heterogeneous platforms (e.g. haiqin x86_64 vs Jetson aarch64 FFT/BLAS libraries),
    values near zero can flip sign across 0.0 with negligible absolute error (e.g. +1e-17 vs
    -1e-17) yet huge ULP distance.  This helper reports the exact ULP distribution, near-zero
    pair count, near-zero sign-flip count, away-from-zero max ULP, and ``max_abs_diff``
    without imposing an unverified 1-ULP hard gate across heterogeneous platforms.
    """
    tol = float(near_zero_abs_tol)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"near_zero_abs_tol must be finite and >= 0, got {near_zero_abs_tol!r}")
    fa_flat, fb_flat, ulps, orig_shape = _validated_float32_pair_and_ulps(a, b)
    abs_diff = np.abs(fa_flat.astype(np.float64) - fb_flat.astype(np.float64))
    near_zero_mask = (np.abs(fa_flat) <= tol) & (np.abs(fb_flat) <= tol)
    cross_zero_mask = ((fa_flat > 0.0) & (fb_flat < 0.0)) | ((fa_flat < 0.0) & (fb_flat > 0.0))
    near_zero_sign_flip_mask = near_zero_mask & cross_zero_mask
    away_mask = ~near_zero_mask
    max_ulp_away = int(np.max(ulps[away_mask])) if bool(np.any(away_mask)) else 0
    return {
        "comparison_scope": "cross_platform_diagnostic",
        "hard_1ulp_gate_applied": False,
        "shape": list(orig_shape),
        "element_count": int(fa_flat.size),
        "near_zero_abs_tol": tol,
        "near_zero_pair_count": int(np.sum(near_zero_mask)),
        "sign_flip_count_total": int(np.sum(cross_zero_mask)),
        "sign_flip_count_near_zero": int(np.sum(near_zero_sign_flip_mask)),
        "max_ulp_away_from_zero": max_ulp_away,
        "max_abs_diff": float(np.max(abs_diff)),
        "ulp_distribution": {
            "min_ulp": int(np.min(ulps)),
            "p50_ulp": float(np.percentile(ulps, 50)),
            "p95_ulp": float(np.percentile(ulps, 95)),
            "p99_ulp": float(np.percentile(ulps, 99)),
            "max_ulp": int(np.max(ulps)),
            "count_gt_1_ulp": int(np.sum(ulps > 1)),
        },
    }


def verify_frontend_against_h5(
    frontend_kind: str,
    pressure_slice: np.ndarray,
    h5_path: Path | str,
    *,
    num_windows: int = WINDOW_COUNT,
    capture: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
) -> dict[str, Any]:
    """Compare streaming frontend output across all 700 windows against offline HDF5."""
    import h5py

    if pressure_slice.shape != (NUM_ELEMENTS, SLICE_NUM_SAMPLES):
        raise ValueError(
            f"Expected pressure slice {(NUM_ELEMENTS, SLICE_NUM_SAMPLES)}, got {pressure_slice.shape}"
        )
    fe = make_frontend(frontend_kind)
    fe.reset()

    per_window_max: list[float] = []
    worst_idx = -1
    worst_diff = -1.0
    extra: dict[str, Any] = {}

    with h5py.File(Path(h5_path), "r") as hf:
        centers = np.asarray(hf["time/window_center_s"]).reshape(-1)
        if len(centers) < num_windows:
            raise ValueError(f"{h5_path}: only {len(centers)} rows, need {num_windows}")
        expected_centers = FIRST_WINDOW_CENTER_S + np.arange(num_windows, dtype=np.float64)
        if not np.allclose(centers[:num_windows], expected_centers, atol=1e-9, rtol=0.0):
            raise ValueError(
                f"{h5_path}: window centers mismatch! got [{centers[0]}, {centers[num_windows-1]}]"
            )

        if frontend_kind == "aca_author":
            ref_mel = hf["aca_author/log_mel"]
            ref_gcc = hf["aca_author/gcc_phat"]
            mel_max = 0.0
            gcc_max = 0.0
            for k in range(num_windows):
                out = fe.process_buffer_window(pressure_slice, k)
                dm = float(np.max(np.abs(out["log_mel"][0] - np.asarray(ref_mel[k], dtype=np.float32))))
                dg = float(np.max(np.abs(out["gcc_phat"][0] - np.asarray(ref_gcc[k], dtype=np.float32))))
                mel_max = max(mel_max, dm)
                gcc_max = max(gcc_max, dg)
                d = max(dm, dg)
                per_window_max.append(d)
                if d > worst_diff:
                    worst_diff = d
                    worst_idx = k
            extra["log_mel_max_abs_diff"] = mel_max
            extra["gcc_phat_max_abs_diff"] = gcc_max
            threshold = 1.0e-4
            passed = (mel_max < threshold) and (gcc_max < threshold)
        elif frontend_kind == "mtcl_native":
            ref_x = hf["X"]
            ref_bins = np.asarray(hf["frequency/selected_fft_bin_zero_based"], dtype=np.int64)
            ref_hz = np.asarray(hf["frequency/selected_frequency_hz"], dtype=np.float64)
            bin_mismatches = 0
            hz_mismatches = 0
            for k in range(num_windows):
                out, bins = fe.process_buffer_window_with_bins(pressure_slice, k)
                ref = _h5_x_to_chw(ref_x[k])
                d = float(np.max(np.abs(out - ref)))
                per_window_max.append(d)
                if d > worst_diff:
                    worst_diff = d
                    worst_idx = k
                if not np.array_equal(bins, ref_bins[k]):
                    bin_mismatches += 1
                if not np.allclose(bins / 2.0, ref_hz[k], atol=0.0, rtol=0.0):
                    hz_mismatches += 1
            extra["selected_fft_bin_mismatches"] = bin_mismatches
            extra["selected_freq_hz_mismatches"] = hz_mismatches
            threshold = 1.0e-4
            passed = (worst_diff < threshold) and (bin_mismatches == 0) and (hz_mismatches == 0)
        else:
            ref_x = hf["X"]
            max_ulp = 0
            max_ulp_away = 0
            near_zero_pairs = 0
            near_zero_sign_flips = 0
            for k in range(num_windows):
                out = fe.process_buffer_window(pressure_slice, k)
                ref = _h5_x_to_chw(ref_x[k])
                d = float(np.max(np.abs(out - ref)))
                per_window_max.append(d)
                if d > worst_diff:
                    worst_diff = d
                    worst_idx = k
                if frontend_kind == "q3_scm":
                    if capture is not None:
                        capture(k, out, ref)
                    diag = compare_ulp_cross_platform(out, ref)
                    max_ulp = max(max_ulp, int(diag["ulp_distribution"]["max_ulp"]))
                    max_ulp_away = max(max_ulp_away, int(diag["max_ulp_away_from_zero"]))
                    near_zero_pairs += int(diag["near_zero_pair_count"])
                    near_zero_sign_flips += int(diag["sign_flip_count_near_zero"])
            if frontend_kind == "q3_scm":
                extra["max_ulp_vs_h5"] = max_ulp
                extra["ulp_vs_h5_diagnostic"] = {
                    "comparison_scope": "cross_platform_diagnostic",
                    "hard_1ulp_gate_applied": False,
                    "max_ulp": max_ulp,
                    "max_ulp_away_from_zero": max_ulp_away,
                    "near_zero_pair_count": near_zero_pairs,
                    "sign_flip_count_near_zero": near_zero_sign_flips,
                }
            if frontend_kind in ("q1_scm", "q3_scm"):
                threshold = 1.0e-5
                passed = worst_diff <= threshold
            else:  # ld_native
                threshold = 1.0e-4
                passed = worst_diff < threshold

    arr = np.asarray(per_window_max, dtype=np.float64)
    return {
        "frontend_kind": frontend_kind,
        "h5_path": str(h5_path),
        "num_windows": int(num_windows),
        "max_abs_diff": float(worst_diff),
        "worst_window_idx": int(worst_idx),
        "mean_window_max_diff": float(np.mean(arr)),
        "p99_window_max_diff": float(np.percentile(arr, 99)),
        "threshold": threshold,
        "status": "PASS" if passed else "FAIL",
        **extra,
    }


def verify_q3_functional_sequence(
    pressure_slice: np.ndarray,
    *,
    sequence: Sequence[int] = DEFAULT_Q3_FUNCTIONAL_SEQUENCE,
    capture: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
) -> dict[str, Any]:
    """Same-environment Q3 ring-buffer functional sequence check (jump, last 699, 699->0 wraparound).

    Executes ``sequence`` sequentially on a single stateful ``Q3ScmFrontend`` instance and
    compares every output against an independent cold 17-snapshot calculation, updating both
    ``max_ulp`` and ``max_abs_diff`` at every step and gating on ``max_ulp <= 1``.
    """
    seq = [int(idx) for idx in sequence]
    if not seq:
        raise ValueError("functional_sequence must be non-empty")
    if pressure_slice.ndim != 2 or pressure_slice.shape[0] != NUM_ELEMENTS:
        raise ValueError(f"Expected pressure_slice shape ({NUM_ELEMENTS}, N), got {pressure_slice.shape}")
    for idx in seq:
        _, stop = slice_bounds_local("q3_scm", idx)
        if stop > pressure_slice.shape[1]:
            raise ValueError(
                f"pressure_slice length {pressure_slice.shape[1]} too short for window_idx={idx} (needs >= {stop})"
            )

    stream = Q3ScmFrontend()
    cold = Q3ScmFrontend()
    max_ulp = 0
    max_abs = 0.0
    steps: list[dict[str, Any]] = []
    prev_idx: int | None = None
    for step_i, idx in enumerate(seq):
        s, e = slice_bounds_local("q3_scm", idx)
        out_inc = stream.process_buffer_window(pressure_slice, idx)
        out_cold = cold.cold_start_9s(pressure_slice[:, s:e], window_idx=idx)
        if capture is not None:
            capture(idx, out_inc, out_cold)
        ulp = _float32_ulp_distance(out_inc, out_cold)
        diff = float(np.max(np.abs(out_inc.astype(np.float64) - out_cold.astype(np.float64))))
        max_ulp = max(max_ulp, ulp)
        max_abs = max(max_abs, diff)
        if prev_idx is None:
            transition = "init"
        elif idx == prev_idx + 1:
            transition = "contiguous_step"
        elif idx < prev_idx:
            transition = "wraparound"
        elif idx == prev_idx:
            transition = "repeat"
        else:
            transition = "forward_jump"
        steps.append(
            {
                "step": step_i,
                "window_idx": idx,
                "prev_window_idx": prev_idx,
                "transition": transition,
                "ulp": ulp,
                "max_abs_diff": diff,
            }
        )
        prev_idx = idx

    return {
        "comparison_scope": "same_environment_ring_vs_cold",
        "sequence": seq,
        "num_steps": len(seq),
        "max_ulp": max_ulp,
        "max_abs_diff": max_abs,
        "tested_last_window": (WINDOW_COUNT - 1) in seq,
        "tested_wraparound": any(b < a for a, b in zip(seq, seq[1:])),
        "tested_699_to_0_wraparound": any(a == WINDOW_COUNT - 1 and b == 0 for a, b in zip(seq, seq[1:])),
        "tested_jump": any(b > a + 1 for a, b in zip(seq, seq[1:])),
        "steps": steps,
        "status": "PASS" if max_ulp <= 1 else "FAIL",
    }


def verify_q3_ring_vs_cold_1ulp(
    pressure_slice: np.ndarray,
    *,
    num_windows: int = 20,
    functional_sequence: Sequence[int] | None = None,
    capture: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
) -> dict[str, Any]:
    """Same-environment unit check: Q3 incremental ring buffer vs cold 17-snapshot <= 1 ULP."""
    if num_windows < 1:
        raise ValueError(f"num_windows must be >= 1, got {num_windows}")
    stream = Q3ScmFrontend()
    cold = Q3ScmFrontend()
    max_ulp = 0
    max_abs = 0.0
    for k in range(num_windows):
        s, e = slice_bounds_local("q3_scm", k)
        out_inc = stream.process_buffer_window(pressure_slice, k)
        out_cold = cold.cold_start_9s(pressure_slice[:, s:e], window_idx=k)
        if capture is not None:
            capture(k, out_inc, out_cold)
        ulp = _float32_ulp_distance(out_inc, out_cold)
        diff = float(np.max(np.abs(out_inc.astype(np.float64) - out_cold.astype(np.float64))))
        max_ulp = max(max_ulp, ulp)
        max_abs = max(max_abs, diff)
    # Also test non-adjacent jump recovery (update BOTH max_ulp and max_abs!)
    jump_idx = min(num_windows + 7, WINDOW_COUNT - 1)
    sj, ej = slice_bounds_local("q3_scm", jump_idx)
    out_jump = stream.process_buffer_window(pressure_slice, jump_idx)
    out_jump_cold = cold.cold_start_9s(pressure_slice[:, sj:ej], window_idx=jump_idx)
    if capture is not None:
        capture(jump_idx, out_jump, out_jump_cold)
    jump_ulp = _float32_ulp_distance(out_jump, out_jump_cold)
    jump_diff = float(np.max(np.abs(out_jump.astype(np.float64) - out_jump_cold.astype(np.float64))))
    max_ulp = max(max_ulp, jump_ulp)
    max_abs = max(max_abs, jump_diff)

    result: dict[str, Any] = {
        "comparison_scope": "same_environment_ring_vs_cold",
        "num_windows": num_windows,
        "jump_window_idx": jump_idx,
        "jump_ulp": jump_ulp,
        "jump_max_abs_diff": jump_diff,
        "max_ulp": max_ulp,
        "max_abs_diff": max_abs,
    }
    passed = max_ulp <= 1
    if functional_sequence is not None:
        func_res = verify_q3_functional_sequence(pressure_slice, sequence=functional_sequence)
        max_ulp = max(max_ulp, int(func_res["max_ulp"]))
        max_abs = max(max_abs, float(func_res["max_abs_diff"]))
        result["max_ulp"] = max_ulp
        result["max_abs_diff"] = max_abs
        result["functional_sequence_check"] = func_res
        passed = passed and (func_res["status"] == "PASS")
    result["status"] = "PASS" if passed else "FAIL"
    return result
