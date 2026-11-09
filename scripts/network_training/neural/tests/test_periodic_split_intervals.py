"""Physical time-support guards, executed in the frozen haiqin environment."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from scripts.network_training.common.h5_utils import periodic_blocked_split_indices
from scripts.network_training.neural.data import (
    RbdRangeH5Dataset, periodic_blocked_split_bundle, random_split_bundle,
)


class PeriodicIntervalTests(unittest.TestCase):
    def test_overlapping_support_is_removed_when_center_gap_is_zero(self):
        centers = [float(i) for i in range(25)]
        train, val = periodic_blocked_split_indices(
            centers, 0.2, window_start_s=[t - 1 for t in centers],
            window_stop_s=[t + 1 for t in centers],
        )
        self.assertEqual(val, [2, 7, 12, 17, 22])
        self.assertEqual(train, [0, 4, 5, 9, 10, 14, 15, 19, 20, 24])

    def test_variable_duration_checks_each_support_and_keeps_touching_edges(self):
        # The long t=0 window overlaps validation at t=20 despite the center gap.
        train, val = periodic_blocked_split_indices(
            [0., 10., 20., 30., 40.], 0.2, 5., num_blocks=1,
            window_start_s=[-1., 9., 19., 21., 39.],
            window_stop_s=[20., 11., 21., 31., 41.],
        )
        self.assertEqual(val, [2])
        self.assertEqual(train, [1, 3, 4])

    def test_current_protocol_indices_remain_identical(self):
        # Q1/Q2/Q5 use 1 s support; Q3/Q4 use 9 s support at 1 s step.
        for count in (700, 800):
            centers = [i + 0.5 for i in range(count)]
            for duration in (1., 9.):
                with self.subTest(count=count, duration=duration):
                    expected = periodic_blocked_split_indices(centers, 0.2, duration)
                    actual = periodic_blocked_split_indices(
                        centers, 0.2, duration,
                        window_start_s=[t - duration / 2 for t in centers],
                        window_stop_s=[t + duration / 2 for t in centers],
                    )
                    self.assertEqual(actual, expected)

    def test_malformed_or_partial_support_is_rejected(self):
        for starts, stops in (
            ([0., 1.], None), ([0.], [1., 2.]),
            ([None, 0.], [1., 2.]), ([False, 0.], [1., 2.]),
            ([float("nan"), 0.], [1., 2.]),
            ([0., 0.], [float("inf"), 2.]),
            ([1., 0.], [0., 2.]), ([0., 2.], [1., 3.]),
        ):
            with self.subTest(starts=starts, stops=stops), self.assertRaises(ValueError):
                periodic_blocked_split_indices(
                    [0., 1.], 0.5, window_start_s=starts, window_stop_s=stops,
                )

    def test_missing_h5_support_fails_closed_only_for_periodic_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.h5"
            with h5py.File(path, "w") as h5:
                x = h5.create_dataset("X", data=np.zeros((25, 3, 5, 2), dtype=np.float32))
                x.attrs["axis_order"] = "sample,element,frequency,real_imag"
                x.attrs["storage_axis_order"] = "sample,element,frequency,real_imag"
                h5["y_range_km"] = np.arange(25, dtype=float)
                h5["array/depth_m"] = [100., 110., 120.]
                h5["array/element_idx"] = [1, 2, 3]
                h5["frequency/freq_hz"] = np.arange(5, dtype=float)
                h5["time/window_center_s"] = np.arange(25, dtype=float)
            bundle = random_split_bundle(
                RbdRangeH5Dataset, [path], normalize_input=False,
                val_fraction=0.2, seed=2026, split_mode="test_random",
            )
            bundle.dataset.close()
            for missing in ("both", "stop", "center"):
                with self.subTest(missing=missing):
                    if missing == "stop":
                        with h5py.File(path, "r+") as h5:
                            h5["time/window_start_s"] = np.arange(25, dtype=float) - 0.5
                    elif missing == "center":
                        with h5py.File(path, "r+") as h5:
                            h5["time/window_stop_s"] = np.arange(25, dtype=float) + 0.5
                            del h5["time/window_center_s"]
                    with self.assertRaisesRegex(ValueError, "Periodic split requires"):
                        periodic_blocked_split_bundle(
                            RbdRangeH5Dataset, [path], normalize_input=False,
                            val_fraction=0.2, val_gap_s=1., split_mode="test_periodic",
                        )


if __name__ == "__main__":
    unittest.main()
