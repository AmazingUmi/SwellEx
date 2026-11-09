"""Checks for the historical ACA 1 s, 21-element raw-audio feature contract."""

import unittest

import numpy as np

from scripts.data_processing.aca_author_features import ACA_AUTHOR_FEATURE_VERSION, aca_author_features


class HistoricalAcaFeatureTests(unittest.TestCase):
    def test_silence_retains_reference_mel_floor_and_zero_phase(self):
        features, meta = aca_author_features(np.zeros((21, 1500)), 1500)
        log_mel, gcc = features["log_mel"], features["gcc_phat"]
        self.assertEqual(log_mel.shape, (21, 75, 64))
        self.assertEqual(gcc.shape, (210, 75, 64))
        self.assertEqual(log_mel.dtype, np.float32)
        self.assertEqual(gcc.dtype, np.float32)
        np.testing.assert_array_equal(log_mel, -100.0)
        impulse = np.zeros_like(gcc)
        impulse[:, :, 32] = 1.0
        np.testing.assert_array_equal(gcc, impulse)
        self.assertEqual(meta["feature_version"], ACA_AUTHOR_FEATURE_VERSION)
        self.assertEqual(meta["frame_center_samples"], list(range(0, 1500, 20)))
        self.assertEqual(meta["frame_start_samples"][0], -20)
        self.assertEqual(meta["gcc_lag_samples"], list(range(-32, 32)))
        self.assertEqual(meta["pair_element_indices_zero_based"][19:21], [[0, 20], [1, 2]])
        self.assertEqual(meta["pair_element_indices_zero_based"][-1], [19, 20])
        self.assertEqual(meta["log_mel_axis_order"], ["element", "frame", "mel"])
        self.assertEqual(meta["gcc_phat_axis_order"], ["pair", "frame", "lag"])

    def test_known_delays_and_per_element_db_floor(self):
        audio = np.zeros((21, 1500))
        # An impulse at frame 1's center and two delayed copies. All Hann
        # coefficients at the nonzero entries are positive.
        audio[0, 20] = 2.0
        audio[1, 23] = 3.0
        audio[2, 25] = 7.0
        features, meta = aca_author_features(audio, 1500.0)
        pairs = meta["pair_element_indices_zero_based"]
        for first, second, delay in [(0, 1, 3), (0, 2, 5), (1, 2, 2)]:
            actual = features["gcc_phat"][pairs.index([first, second]), 1]
            expected = np.zeros(64)
            expected[32 + delay] = 1.0
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
        log_mel = features["log_mel"]
        self.assertAlmostEqual(float(log_mel[0].max() - log_mel[0].min()), 80.0, places=4)
        self.assertAlmostEqual(float(log_mel[1].max() - log_mel[1].min()), 80.0, places=4)
        self.assertNotEqual(float(log_mel[0].min()), float(log_mel[1].min()))
        np.testing.assert_array_equal(log_mel[3], -100.0)

    def test_rejects_incompatible_or_nonfinite_audio(self):
        for signal, rate in [
            (np.zeros((1500, 21)), 1500),
            (np.zeros((20, 1500)), 1500),
            (np.zeros((21, 1501)), 1500),
            (np.zeros((21, 1500)), 3276.8),
            (np.full((21, 1500), 1j), 1500),
            (np.full((21, 1500), np.nan), 1500),
        ]:
            with self.subTest(shape=signal.shape, rate=rate, dtype=signal.dtype):
                with self.assertRaises(ValueError):
                    aca_author_features(signal, rate)
