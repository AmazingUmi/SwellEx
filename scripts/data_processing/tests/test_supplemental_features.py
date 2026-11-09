"""Native feature conservation and support checks; execute on haiqin only."""
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from scripts.data_processing.aca_features import aca_features
from scripts.data_processing.feature_math import pair_indices, scm_feature
from scripts.data_processing.pressure_features import (
    create_pressure_datasets, pressure_snapshots, validate_pressure_group,
)


class SupplementalFeatureTests(unittest.TestCase):
    def test_pressure_reconstructs_scm_and_keeps_synchronous_snapshots(self):
        x = np.random.default_rng(82).normal(size=(4, 300))
        bins = np.array([3, 5, 7])
        pair_i, pair_j = pair_indices(4, True)
        stored = pressure_snapshots(x, 100, 50, bins, fft_window="hann", center_snapshots=True)
        p = stored[..., 0].astype(np.float64) + 1j * stored[..., 1]
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        reconstructed = np.einsum("sef,sdf->edf", p, p.conj()) / len(p)
        expected, _ = scm_feature(x, 100, 50, bins, pair_i, pair_j, fft_window="hann", center_snapshots=True)
        np.testing.assert_allclose(reconstructed[pair_i, pair_j], expected, atol=3e-8, rtol=2e-7)
        self.assertEqual(stored.shape, (5, 4, 3, 2))

    def test_pressure_schema_rejects_shifted_or_nonfinite_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            with h5py.File(Path(tmp) / "pressure.h5", "w") as h:
                h["time/window_start_s"] = [[10.], [20.]]
                h["time/window_stop_s"] = [[12.], [22.]]
                create_pressure_datasets(h, count=2, snapshots=3, elements=4, frequencies=3,
                                         snapshot_duration_s=1., snapshot_step_s=.5,
                                         fft_window="hann", centering="per_window")
                h["pressure/snapshot_start_s"][:] = [[10., 10.5, 11.], [20., 20.5, 21.]]
                validate_pressure_group(h, count=2, elements=4, frequencies=3)
                h["pressure/snapshot_start_s"][0, 1] = 10.6
                with self.assertRaisesRegex(ValueError, "support"):
                    validate_pressure_group(h, count=2, elements=4, frequencies=3)
                h["pressure/snapshot_start_s"][0, 1] = 10.5
                h["pressure/snapshots"][1, 0, 0, 0, 0] = np.nan
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    validate_pressure_group(h, count=2, elements=4, frequencies=3)

    def test_aca_retains_energy_and_gcc_is_gain_invariant(self):
        rng = np.random.default_rng(2)
        signal = rng.normal(size=(4, 1500))
        first, meta = aca_features(signal, 1500.)
        second, other = aca_features(signal * 3., 1500.)
        self.assertEqual(meta, other)
        self.assertEqual(first["log_mel"].shape, (4, 64, 74))
        self.assertEqual(first["gcc_phat"].shape, (6, 129, 74))
        np.testing.assert_allclose(second["gcc_phat"], first["gcc_phat"], atol=1e-6)
        np.testing.assert_allclose(second["log_mel"] - first["log_mel"], 2 * np.log(3.), atol=2e-6)
        self.assertLessEqual(meta["frame_start_samples"][-1] + meta["win_length"], signal.shape[1])


if __name__ == "__main__":
    unittest.main()
