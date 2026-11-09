"""Niu2019 Eqs. (3)/(4) magnitude frontend, independent of model and labels.

Numerical work belongs to the frozen remote environment. No source whitening,
array normalization, or discarded singleton tail is part of this contract.
"""
from __future__ import annotations
import numpy as np

from scripts.data_processing.niu2019_contract import NORMALIZATION, input_signature


def normalize_magnitude(magnitude):
    """Return [N,F] float32 and explicit degenerate-case counters.

    Equations (3)/(4) do not define zero denominators. Their zero mappings here
    are disclosed numerical extensions, not quotations of the original method.
    """
    raw = np.asarray(magnitude)
    if raw.ndim != 2 or not raw.shape[0] or not raw.shape[1] or raw.dtype.kind not in 'fiu':
        raise ValueError('MAG must be a nonempty real [sample,frequency] array')
    a = raw.astype(np.float64)
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError('MAG must be finite and nonnegative')
    low = a.min(axis=1, keepdims=True)
    span = a.max(axis=1, keepdims=True)-low
    x = np.divide(a-low, span, out=np.zeros_like(a), where=span != 0)
    count = 0
    for start in range(0, a.shape[1], 20):
        block = x[:, start:start+20]
        maximum = block.max(axis=1, keepdims=True)
        count += int(np.count_nonzero(maximum == 0))
        np.divide(block, maximum, out=block, where=maximum != 0)
    return x.astype(np.float32), {
        'constant_global_rows': int(np.count_nonzero(span == 0)),
        'zero_max_segments': count, 'rows': a.shape[0],
        'frequency_bins': a.shape[1], 'final_segment_bins': (a.shape[1]-1) % 20+1,
    }


def received_magnitude(signal, *, fs_hz, start_sample, stop_sample, frequency_hz):
    """Uncentered rectangular full capture DFT at exact integer frequency bins.

    Seven-second captures cover the observed five-second chirp plus one-second
    guards. This duration is a SwellEx adaptation to the original airgun input.
    Acquisition choices are provenance, not part of the shared MAG signature.
    """
    x = np.asarray(signal)
    if x.ndim != 1 or x.dtype.kind not in 'fiu' or not np.isfinite(x).all():
        raise ValueError('Recording must be a finite real mono vector')
    if not isinstance(start_sample, int) or not isinstance(stop_sample, int) or not 0 <= start_sample < stop_sample <= x.size:
        raise ValueError('Invalid capture sample support')
    f = np.asarray(frequency_hz, np.float64)
    input_signature(f)
    n = stop_sample-start_sample
    bins = f*n/fs_hz
    if not np.allclose(bins, np.round(bins), rtol=0, atol=1e-9) or (f > fs_hz/2).any():
        raise ValueError('Requested frequencies must coincide with supported DFT bins')
    spectrum = np.fft.rfft(x[start_sample:stop_sample].astype(np.float64))
    return (np.abs(spectrum[np.round(bins).astype(np.int64)])/n).astype(np.float32)
