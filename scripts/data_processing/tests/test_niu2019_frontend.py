import unittest
import numpy as np
from scripts.data_processing.niu2019_frontend import normalize_magnitude, received_magnitude, input_signature


def oracle(row):
    low, high = min(row), max(row)
    scaled = [(v-low)/(high-low) if high > low else 0. for v in row]
    output = []
    for i in range(0, len(row), 20):
        block = scaled[i:i+20]; m = max(block)
        output.extend([v/m if m else 0. for v in block])
    return output


class MagnitudeTests(unittest.TestCase):
    def test_independent_scalar_oracle_original_and_adapted_bins(self):
        for width in (1, 20, 21, 101, 201):
            raw = np.asarray([[((i*7)%23)+2 for i in range(width)], [9]*width], np.float64)
            x, counters = normalize_magnitude(raw)
            np.testing.assert_allclose(x, np.asarray([oracle(row) for row in raw]), rtol=1e-7, atol=1e-7)
            self.assertEqual(x.shape, raw.shape)
            self.assertEqual(counters['final_segment_bins'], (width-1)%20+1)

    def test_singleton_global_min_retained_zero(self):
        raw = np.asarray([[2]*200+[0], [0]*201], np.float64)
        x, stats = normalize_magnitude(raw)
        self.assertEqual(stats['constant_global_rows'], 1)
        self.assertEqual(stats['zero_max_segments'], 12)
        self.assertEqual(x.shape, (2, 201))
        self.assertEqual(float(x[0, -1]), 0)
        np.testing.assert_array_equal(x[0, :200], np.ones(200))
        np.testing.assert_array_equal(x[1], np.zeros(201))

    def test_scale_shift_invariance(self):
        raw = np.arange(402).reshape(2, 201).astype(float)
        np.testing.assert_array_equal(normalize_magnitude(raw)[0], normalize_magnitude(raw*3+19)[0])

    def test_reject_bad_magnitudes(self):
        for raw in ([-1, 2], [[-1, 2]], [[np.nan]], [[np.inf]], [[1j]], np.empty((0, 201)), np.zeros((2, 3, 1))):
            with self.assertRaises(ValueError): normalize_magnitude(raw)

    def test_exact_frequency_capture_matches_direct_dft(self):
        fs = 1500; n = 7*fs; t = np.arange(n)/fs
        signal = 2*np.cos(2*np.pi*200*t)+.6*np.sin(2*np.pi*400*t)
        actual = received_magnitude(signal, fs_hz=fs, start_sample=0, stop_sample=n, frequency_hz=[200, 300, 400])
        expected = [abs(np.sum(signal*np.exp(-2j*np.pi*f*t)))/n for f in (200, 300, 400)]
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        np.testing.assert_allclose(actual, [1, 0, .3], atol=1e-7)

    def test_reject_inexact_bins_and_invalid_support(self):
        raw = np.ones(1501)
        with self.assertRaises(ValueError): received_magnitude(raw, fs_hz=1500, start_sample=0, stop_sample=1501, frequency_hz=[200])
        with self.assertRaises(ValueError): received_magnitude(raw, fs_hz=1500, start_sample=-1, stop_sample=1500, frequency_hz=[200])
        with self.assertRaises(ValueError): input_signature([201, 200])
        with self.assertRaises(ValueError): input_signature([200, 200])


if __name__ == '__main__': unittest.main()
