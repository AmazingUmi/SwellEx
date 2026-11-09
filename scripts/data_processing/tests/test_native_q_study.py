"""Raw support boundaries and paper-native Q feature contracts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

from scripts.data_processing.native_q_study import LegacyRows, _overlaps, _write_dataset


class NativeQTests(unittest.TestCase):
    def test_half_open_integer_support(self):
        centers = np.array([1500, 3000, 4500])
        self.assertEqual(_overlaps(centers, np.array([3000]), 1).tolist(), [False, True, False])
        self.assertEqual(_overlaps(centers, np.array([3000]), 2).tolist(), [True, True, True])
        self.assertEqual(_overlaps(centers, np.array([6000]), 2).tolist(), [False, False, True])

    def test_preserves_legacy_labels_centers_ids_and_native_sample_counts(self):
        legacy = LegacyRows(np.array([4.5, 5.5]), np.array([1.1, 1.2], dtype=np.float32),
                            np.array([1, 2]), np.array([0, 1]), np.array([9, 10]))
        positions = np.column_stack((np.arange(21, 0, -1), np.arange(94, 115)))
        audio = np.random.default_rng(2026).standard_normal((21, 12_000))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for model, seconds, freq in (("ACA_Author", 1, 22), ("LD_Paper", 1, 9), ("MTCL_Paper", 2, 12)):
                with self.subTest(model=model):
                    record = _write_dataset(path / f"{model}.h5", legacy, positions, audio, 0,
                                            model, "Q3", "gate", "heldout", {})
                    with h5py.File(record["path"], "r") as data:
                        np.testing.assert_array_equal(data["y_range_km"][:, 0], legacy.labels)
                        np.testing.assert_array_equal(data["time/window_center_s"][:, 0], legacy.centers)
                        np.testing.assert_array_equal(data["split/source_segment_idx"][:, 0], legacy.ids)
                        np.testing.assert_array_equal(data["time/legacy_window_start_s"][:, 0], legacy.starts)
                        starts = (legacy.centers-seconds/2)*1500
                        np.testing.assert_array_equal(data["time/sample_start_idx"][:, 0], starts+1)
                        np.testing.assert_array_equal(data["time/sample_stop_idx"][:, 0], starts+seconds*1500)
                        self.assertEqual(data["X"].shape, (2, 231, freq, 2))
                        if model == "ACA_Author":
                            self.assertEqual(data["aca_author/gcc_phat"].shape, (2, 210, 75, 64))
                        if model == "MTCL_Paper":
                            self.assertEqual(data["time/window_start_s"][0, 0], 3.5)
                            bins = data["frequency/selected_frequency_hz"][:]
                            self.assertTrue(np.all(np.abs(bins - data["frequency/freq_hz"][:].T) <= .5))
