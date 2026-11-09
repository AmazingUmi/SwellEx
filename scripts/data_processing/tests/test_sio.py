from __future__ import annotations

import gzip
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from scripts.data_processing.sio import read_sio, read_sio_header


def _fixture(byte_order=">", *, floating=False):
    record_bytes, channels = 136, 3
    sample_bytes, encoding = (4, "f") if floating else (2, "h")
    frames_per_record = record_bytes // sample_bytes
    frames = frames_per_record + 5
    data = bytearray(struct.pack(byte_order + "8i", 10, 6, record_bytes, channels, sample_bytes, int(floating), frames, 32677))
    data.extend(b"\0" * (record_bytes - len(data)))
    step = 0.25 if floating else 1
    expected = [[channel * 100 + frame * step for frame in range(frames)] for channel in range(channels)]
    for channel in expected:
        data.extend(struct.pack(byte_order + str(frames_per_record) + encoding, *channel[:frames_per_record]))
    for channel in expected:
        values = channel[frames_per_record:] + [-999] * (frames_per_record - 5)
        data.extend(struct.pack(byte_order + str(frames_per_record) + encoding, *values))
    return bytes(data), np.asarray(expected, dtype=np.float32 if floating else np.int16), frames_per_record


class TestSio(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def _write(self, data, *, compressed=False):
        path = self.root / ("audio.sio.gz" if compressed else "audio.sio")
        path.write_bytes(gzip.compress(data) if compressed else data)
        return path

    def test_endianness_and_encodings_with_interleaving_and_padding(self):
        for byte_order in (">", "<"):
            for floating in (False, True):
                with self.subTest(byte_order=byte_order, floating=floating):
                    data, expected, record_frames = _fixture(byte_order, floating=floating)
                    path = self._write(data)
                    header = read_sio_header(path)
                    self.assertEqual(header.byte_order, byte_order)
                    self.assertEqual(header.record_bytes, 136)
                    self.assertEqual(header.record_count, 6)
                    self.assertEqual(header.channel_count, 3)
                    self.assertEqual(header.frame_count, expected.shape[1])
                    self.assertEqual(header.frames_per_record, record_frames)
                    self.assertEqual(header.sample_dtype, expected.dtype.newbyteorder(byte_order))

                    result = read_sio(path, channels=[2, 0], start=record_frames - 1, stop=expected.shape[1])
                    self.assertEqual(result.dtype, expected.dtype)
                    np.testing.assert_array_equal(result, expected[[2, 0], record_frames - 1:])

    def test_half_open_bounds_at_record_boundary(self):
        data, expected, boundary = _fixture()
        path = self._write(data)
        for start, stop in ((0, boundary), (boundary, boundary + 1), (boundary - 1, boundary + 1), (boundary, boundary)):
            with self.subTest(start=start, stop=stop):
                result = read_sio(path, channels=range(1, 3), start=start, stop=stop)
                np.testing.assert_array_equal(result, expected[1:3, start:stop])

    def test_rejects_invalid_selection(self):
        data, expected, _ = _fixture()
        path = self._write(data)
        for channels in ([], [0, 0], [-1], [3], [True], [1.0]):
            with self.subTest(channels=channels), self.assertRaisesRegex(ValueError, "channels"):
                read_sio(path, channels=channels, start=0, stop=1)
        for start, stop in ((-1, 0), (1, 0), (0, expected.shape[1] + 1), (False, 1), (0.0, 1)):
            with self.subTest(start=start, stop=stop), self.assertRaisesRegex(ValueError, "frame bounds"):
                read_sio(path, channels=[0], start=start, stop=stop)

    def test_rejects_truncated_and_malformed_header(self):
        data, _, _ = _fixture()
        with self.assertRaisesRegex(ValueError, "Truncated SIO header"):
            read_sio_header(self._write(data[:127]))
        for index, value, message in (
            (7, 0, "byte-order"),
            (4, 8, "sample encoding"),
            (5, 1, "sample encoding"),
            (2, 126, "dimensions"),
            (2, 137, "dimensions"),
            (3, 0, "dimensions"),
            (6, -1, "dimensions"),
            (1, 5, "record count"),
        ):
            with self.subTest(index=index, value=value):
                broken = bytearray(data)
                struct.pack_into(">i", broken, 4 * index, value)
                with self.assertRaisesRegex(ValueError, message):
                    read_sio_header(self._write(broken))

    def test_raw_length_checks_unselected_records(self):
        data, _, _ = _fixture()
        for broken in (data[:-1], data + b"\0"):
            with self.assertRaisesRegex(ValueError, "length"):
                read_sio(self._write(broken), channels=[0], start=0, stop=1)

    def test_gzip_record_slicing_and_terminal_checksum(self):
        data, expected, boundary = _fixture("<", floating=True)
        path = self._write(data, compressed=True)
        self.assertEqual(read_sio_header(path).frame_count, expected.shape[1])
        result = read_sio(path, channels=[1, 0], start=boundary, stop=expected.shape[1])
        np.testing.assert_array_equal(result, expected[[1, 0], boundary:])

        broken = bytearray(path.read_bytes())
        broken[-8] ^= 1  # Damage the CRC without changing any sample record.
        path.write_bytes(broken)
        with self.assertRaisesRegex(ValueError, "gzip stream"):
            read_sio(path, channels=[0], start=0, stop=expected.shape[1])
        path.write_bytes(broken[:-7])
        with self.assertRaisesRegex(ValueError, "gzip stream"):
            read_sio(path, channels=[0], start=0, stop=expected.shape[1])

    def test_gzip_payload_length_checks_unselected_records_on_terminal_read(self):
        data, expected, _ = _fixture()
        for broken in (data[:-1], data + b"\0"):
            path = self._write(broken, compressed=True)
            np.testing.assert_array_equal(read_sio(path, channels=[0], start=0, stop=1), expected[[0], :1])
            with self.assertRaisesRegex(ValueError, "payload length"):
                read_sio(path, channels=[0], start=0, stop=expected.shape[1])
