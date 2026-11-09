"""Read record-interleaved SWellEx-96 SIO audio without MATLAB.

The layout follows the experiment's static ``sioread.m`` reference. SIO has
one header record followed by groups of one record per channel. The last
group may contain padding after the declared frame count.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import gzip
from numbers import Integral
import os
from pathlib import Path
import struct
from typing import BinaryIO
import zlib

import numpy as np


_HEADER_BYTES = 128
_BYTE_ORDER_MARKER = 32677
_SAMPLE_TYPES = {(2, 0): "i2", (4, 1): "f4"}


@dataclass(frozen=True)
class SioHeader:
    byte_order: str
    record_bytes: int
    record_count: int
    channel_count: int
    frame_count: int
    sample_dtype: np.dtype

    @property
    def frames_per_record(self) -> int:
        return self.record_bytes // self.sample_dtype.itemsize


@contextmanager
def _open_sio(path: Path):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    try:
        with opener(path, "rb") as handle:
            yield handle
    except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
        raise ValueError(f"{path}: invalid or truncated SIO gzip stream") from exc


def _read_exact(handle: BinaryIO, size: int, context: str) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise ValueError(f"Truncated SIO {context}")
    return data


def _read_header(handle: BinaryIO) -> SioHeader:
    data = _read_exact(handle, _HEADER_BYTES, "header")
    marker = data[28:32]
    if marker == struct.pack(">i", _BYTE_ORDER_MARKER):
        order = ">"
    elif marker == struct.pack("<i", _BYTE_ORDER_MARKER):
        order = "<"
    else:
        raise ValueError("Invalid SIO byte-order marker")

    _, records, record_bytes, channels, sample_bytes, is_real, frames, _ = struct.unpack_from(order + "8i", data)
    sample_type = _SAMPLE_TYPES.get((sample_bytes, is_real))
    if sample_type is None:
        raise ValueError("Unsupported SIO sample encoding. Expected int16 or float32")
    if record_bytes < _HEADER_BYTES or record_bytes % sample_bytes or channels < 1 or frames < 1:
        raise ValueError("Invalid SIO record, channel, or frame dimensions")
    frames_per_record = record_bytes // sample_bytes
    groups = (frames + frames_per_record - 1) // frames_per_record
    if records != groups * channels:
        raise ValueError("SIO record count disagrees with channel and frame dimensions")
    return SioHeader(order, record_bytes, records, channels, frames, np.dtype(order + sample_type))


def read_sio_header(path: str | Path) -> SioHeader:
    """Read header metadata without scanning or decompressing the full audio."""
    with _open_sio(Path(path)) as handle:
        return _read_header(handle)


def read_sio(path: str | Path, *, channels: Sequence[int], start: int, stop: int) -> np.ndarray:
    """Return native-endian audio as ``[channel, frame]``.

    Channels are distinct zero-based indices, returned in the requested order.
    Use ``range(first, last)`` to select a contiguous half-open channel interval.
    Frames use the zero-based half-open interval ``[start, stop)``. Reads from
    gzip decompress the prefix through the requested samples. A nonterminal
    gzip read cannot verify the unread suffix or its checksum.
    """
    path = Path(path)
    with _open_sio(path) as handle:
        header = _read_header(handle)
        selected = tuple(channels)
        if not selected or any(
            isinstance(channel, bool) or not isinstance(channel, Integral) or not 0 <= channel < header.channel_count
            for channel in selected
        ) or len(set(selected)) != len(selected):
            raise ValueError("SIO channels must be distinct zero-based indices within the channel count")
        if any(isinstance(index, bool) or not isinstance(index, Integral) for index in (start, stop)):
            raise ValueError("SIO frame bounds must be integers")
        start, stop = int(start), int(stop)
        if not 0 <= start <= stop <= header.frame_count:
            raise ValueError("SIO frame bounds must satisfy 0 <= start <= stop <= frame count")

        expected_bytes = (1 + header.record_count) * header.record_bytes
        compressed = isinstance(handle, gzip.GzipFile)
        if not compressed and os.fstat(handle.fileno()).st_size != expected_bytes:
            raise ValueError("SIO file length disagrees with the declared record count")

        output = np.empty((len(selected), stop - start), dtype=header.sample_dtype.newbyteorder("="))
        if start < stop:
            frames_per_record = header.frames_per_record
            channel_order = sorted(enumerate(selected), key=lambda row: row[1])
            for group in range(start // frames_per_record, (stop - 1) // frames_per_record + 1):
                group_start = group * frames_per_record
                first, last = max(start, group_start), min(stop, group_start + frames_per_record)
                length = (last - first) * header.sample_dtype.itemsize
                within_record = (first - group_start) * header.sample_dtype.itemsize
                for output_channel, channel in channel_order:
                    record = 1 + group * header.channel_count + int(channel)
                    handle.seek(record * header.record_bytes + within_record)
                    samples = _read_exact(handle, length, "sample record")
                    output[output_channel, first - start:last - start] = np.frombuffer(samples, dtype=header.sample_dtype)

        if compressed and stop == header.frame_count and start < stop:
            # A terminal read verifies the complete last record and gzip trailer,
            # even if the final selected channel precedes other records.
            if handle.seek(expected_bytes) != expected_bytes or handle.read(1):
                raise ValueError("SIO gzip payload length disagrees with the declared record count")
    return output
