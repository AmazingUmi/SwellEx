"""Pure-standard-library MAG input identity shared by data and HDF5 consumers.

This module performs no numerical preprocessing and imports no numerical,
training, recording, or workflow dependency.
"""
from __future__ import annotations
import math

NORMALIZATION = {
    'name': 'Niu2019_equations_3_4', 'version': 1,
    'input': 'nonnegative_single_hydrophone_DFT_magnitude',
    'global': '(x-min(x))/(max(x)-min(x))',
    'segment_bins': 20, 'segment': 'divide_by_segment_max',
    'tail': 'retain_incomplete_final_segment',
    'constant_global': 'map_to_zeros_and_count',
    'zero_segment_max': 'map_to_zeros_and_count',
    'calculation_dtype': 'float64', 'storage_dtype': 'float32',
}



def input_signature(frequency_hz):
    if isinstance(frequency_hz, (str, bytes)):
        raise ValueError('MAG frequency axis must be a numeric sequence')
    try:
        f = [float(value) for value in frequency_hz]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('MAG frequency axis must be a numeric sequence') from exc
    if not f or any(not math.isfinite(value) or value <= 0 for value in f) or any(b <= a for a, b in zip(f, f[1:])):
        raise ValueError('MAG frequency axis must be finite, positive, strictly increasing')
    return {'method': 'MAG', 'input_shape': [len(f)], 'frequency_hz': f,
            'hydrophone_element_idx': 21, 'hydrophone_depth_m': 212.25,
            'normalization': dict(NORMALIZATION)}
