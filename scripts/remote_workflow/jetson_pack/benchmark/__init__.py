"""Shared pure-stdlib contracts and utilities for Topic 11 edge benchmarking.

Must remain 100% Python 3.10+ standard-library only (no numpy, scipy, torch,
h5py, matplotlib, tomllib, or hashlib.file_digest) so that both Mac mini,
haiqin (Python 3.14), and Jetson Orin NX (Python 3.10) can import it safely.
"""
from __future__ import annotations

import ast
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from typing import Any, Iterator

BATCH_SCHEMA_VERSION = "topic11-edge-benchmark-v1"

FS_HZ = 1500
SLICE_START_S = 3598.0
SLICE_STOP_S = 4306.0
SLICE_DURATION_S = 708.0
SLICE_SAMPLE_START = 5_397_000  # 3598.0 * 1500
SLICE_SAMPLE_STOP = 6_459_000   # 4306.0 * 1500
SLICE_NUM_SAMPLES = 1_062_000   # 708 * 1500
NUM_ELEMENTS = 21
NUM_SCM_PAIRS = 231

WINDOW_COUNT = 700
FIRST_WINDOW_CENTER_S = 3602.5
LAST_WINDOW_CENTER_S = 4301.5

ROUNDS: tuple[int, int, int] = (1, 2, 3)
BLOCK_SEED_BASE = 2026  # round r -> seed = 2026 + r (2027, 2028, 2029)

PROTECTED_OUTPUT_DIRS: tuple[str, ...] = (
    "topic02-review-20261109",
    "topic02-full-methods-20261109",
    "topic03-ablation-20261110",
    "topic04-audio-20261110",
    "topic05-waveguide-proto-summary",
    "topic06-bridge-sota-summary",
    "topic07-full-matrix-summary",
    "topic08-supplemental-summary",
    "topic09-field-baselines-summary",
    "topic10-complete-sparse-summary",
)

# Hardware power mode hard-check contracts from archive/topic11/archive/task-spec-detailed.md §3.3
POWER_MODE_CONTRACTS: dict[str, dict[str, Any]] = {
    "15W": {
        "mode_name": "15W",
        "mode_id": 2,
        "conf_basename": "nvpmodel_p3767_0000_super.conf",
        "online_cpus": "0-3",
        "cpu_indices": (0, 1, 2, 3),
        "cpu_max_khz": 1_420_800,
        "gpu_max_hz": 612_000_000,
        "tpc_pg_mask": 252,
        "emc_max_hz": -1,
    },
    "10W": {
        "mode_name": "10W",
        "mode_id": 1,
        "conf_basename": "nvpmodel_p3767_0000_super.conf",
        "online_cpus": "0-3",
        "cpu_indices": (0, 1, 2, 3),
        "cpu_max_khz": 1_190_400,
        "gpu_max_hz": 612_000_000,
        "tpc_pg_mask": 252,
        "emc_max_hz": 2_133_000_000,
    },
}

FIDELITY_THRESHOLDS: dict[str, float] = {
    "scm_frontend_max_abs": 1.0e-5,
    "native_frontend_max_abs_strict_lt": 1.0e-4,
    "mtcl_hermitian_max_abs": 1.0e-6,
    "fp32_delta_mae_m": 0.05,
    "fp32_continuous_max_win_m": 0.50,
    "fp32_discrete_score_max_abs": 1.0e-4,
    "trt_accel_delta_mae_m": 0.50,
}

REALTIME_DEADLINE_MS = 1000.0
SLOW_PROBE_THRESHOLD_MS = 100.0
CV_MAX_STRICT_LT = 0.10


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    """Python 3.10-compatible streaming SHA-256 digest."""
    p = Path(path)
    digest = hashlib.sha256()
    with p.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")


def atomic_write_bytes(path: Path | str, data: bytes) -> None:
    """Write bytes atomically within the target directory using fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def atomic_write_text(path: Path | str, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path | str, payload: Any) -> None:
    atomic_write_bytes(path, canonical_json_bytes(payload))


def parse_binary_flag(raw: Any, field: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str) and raw.strip() in ("0", "1"):
        return raw.strip() == "1"
    raise ValueError(f"Expected binary flag '0'/'1' for {field}, got {raw!r}")


def validate_safe_relpath(relpath: str, *, allow_empty: bool = False) -> str:
    if not isinstance(relpath, str):
        raise ValueError(f"Relative path must be str, got {type(relpath).__name__}")
    cleaned = relpath.strip()
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError("Empty relative path is not allowed")
    if os.path.isabs(cleaned) or cleaned.startswith("/") or cleaned.startswith("\\"):
        raise ValueError(f"Absolute path forbidden: {cleaned!r}")
    if any(ch in cleaned for ch in ("*", "?", "[", "]")):
        raise ValueError(f"Wildcard path forbidden: {cleaned!r}")
    parts = Path(cleaned).parts
    if any(part in ("..", "") for part in parts):
        raise ValueError(f"Parent traversal forbidden: {cleaned!r}")
    return cleaned


def assert_not_protected_output_dir(path: Path | str, project_root: Path | str) -> None:
    """Reject writing into any of the 10 protected historical summary directories."""
    target = Path(path).resolve()
    output_data = (Path(project_root) / "output" / "data").resolve()
    for name in PROTECTED_OUTPUT_DIRS:
        protected = (output_data / name).resolve()
        if target == protected or protected in target.parents:
            raise PermissionError(
                f"Refusing to write inside protected historical directory: {protected}"
            )


def load_asset_plan(csv_path: Path | str) -> list[dict[str, Any]]:
    """Parse and strictly validate scripts/remote_workflow/jetson_pack/configs/asset-plan.csv (30 rows, 28 runs)."""
    path = Path(csv_path)
    required_cols = (
        "config_id",
        "method",
        "protocol",
        "density",
        "kind",
        "model",
        "run_id",
        "artifact_relpath",
        "test_h5_relpath",
        "prediction_relpath",
        "prediction_sha256",
        "fidelity",
        "latency",
        "power",
        "trt",
        "static_gpu",
        "discrete",
    )
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or tuple(reader.fieldnames) != required_cols:
            raise ValueError(
                f"Asset plan columns mismatch: got {reader.fieldnames!r}, expected {required_cols!r}"
            )
        rows: list[dict[str, Any]] = []
        for raw in reader:
            row: dict[str, Any] = dict(raw)
            for rel_col in ("artifact_relpath", "test_h5_relpath", "prediction_relpath"):
                row[rel_col] = validate_safe_relpath(row[rel_col])
            sha = row["prediction_sha256"].strip().lower()
            if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise ValueError(f"Invalid prediction_sha256 for {row['config_id']}: {sha!r}")
            row["prediction_sha256"] = sha
            for flag in ("fidelity", "latency", "power", "trt", "static_gpu", "discrete"):
                row[flag] = parse_binary_flag(row[flag], f"{row['config_id']}.{flag}")
            rows.append(row)

    if len(rows) != 30:
        raise ValueError(f"Asset plan must have 30 configs, got {len(rows)}")
    if len({r["config_id"] for r in rows}) != 30:
        raise ValueError("Duplicate config_id in asset plan")
    if len({r["run_id"] for r in rows}) != 28:
        raise ValueError(f"Expected 28 unique run_id, got {len({r['run_id'] for r in rows})}")
    if sum(1 for r in rows if r["protocol"] == "Q1") != 15:
        raise ValueError("Expected 15 Q1 configs")
    if sum(1 for r in rows if r["protocol"] == "Q3") != 15:
        raise ValueError("Expected 15 Q3 configs")
    if sum(1 for r in rows if r["kind"] == "neural") != 14:
        raise ValueError("Expected 14 neural configs")
    if sum(1 for r in rows if r["kind"] == "nativeq-target") != 10:
        raise ValueError("Expected 10 nativeq-target configs")
    if sum(1 for r in rows if r["kind"] == "reference") != 6:
        raise ValueError("Expected 6 reference configs")
    if sum(1 for r in rows if r["fidelity"]) != 30:
        raise ValueError("Expected 30 fidelity configs")
    if sum(1 for r in rows if r["latency"]) != 23:
        raise ValueError("Expected 23 latency configs")
    if sum(1 for r in rows if r["power"]) != 15:
        raise ValueError("Expected 15 power configs")
    if sum(1 for r in rows if r["trt"]) != 24:
        raise ValueError("Expected 24 trt configs")
    if sum(1 for r in rows if r["static_gpu"]) != 8:
        raise ValueError("Expected 8 static_gpu configs")
    if sum(1 for r in rows if r["discrete"]) != 8:
        raise ValueError("Expected 8 discrete configs")
    return rows


def build_expected_keys(
    plan_rows: list[dict[str, Any]],
    *,
    modes: tuple[str, ...] = ("15W", "10W"),
    rounds: tuple[int, ...] = ROUNDS,
) -> list[tuple[str, int, str, str, str]]:
    """Build exact canonical expected keys (power_mode, round, kind, backend, config_id).

    Matches archive/topic11/archive/task-spec-detailed.md §3.1:
      - Per mode x round: 111 latency + 46 power = 157 keys
      - Per mode (3 rounds): 333 latency + 138 power = 471 keys
      - Dual modes (15W + 10W): 666 latency + 276 power = 942 keys
    """
    keys: list[tuple[str, int, str, str, str]] = []
    for mode in modes:
        for rnd in rounds:
            for row in plan_rows:
                name = str(row["config_id"])
                static = parse_binary_flag(row["static_gpu"], "static_gpu")
                trt = parse_binary_flag(row["trt"], "trt")
                if parse_binary_flag(row["latency"], "latency"):
                    backends = ["cpu1", "cpu4", "gpu_native"]
                    if static:
                        backends.append("gpu_static")
                    if trt:
                        backends.extend(["trt_fp32", "trt_accel"])
                    keys.extend((mode, rnd, "latency", b, name) for b in backends)
                if parse_binary_flag(row["power"], "power"):
                    backends = ["cpu4", "gpu_static" if static else "gpu_native"]
                    if trt:
                        backends.append("trt_accel")
                    if row["method"] == "CPK-Net":
                        backends.append("cpu1")
                    keys.extend((mode, rnd, "power", b, name) for b in backends)
    expected_total = len(modes) * len(rounds) * (111 + 46)
    if len(keys) != len(set(keys)) or len(keys) != expected_total:
        raise ValueError(
            f"Expected {expected_total} unique keys, built {len(keys)} ({len(set(keys))} unique)"
        )
    counts = Counter(k[:3] for k in keys)
    for mode in modes:
        for rnd in rounds:
            if counts[(mode, rnd, "latency")] != 111:
                raise ValueError(f"Expected 111 latency keys for {(mode, rnd)}")
            if counts[(mode, rnd, "power")] != 46:
                raise ValueError(f"Expected 46 power keys for {(mode, rnd)}")
    return keys


# ---- Strict stdlib NPY v1.0 <f4 C-order reader/writer (§4.1) ----

_NPY_MAGIC = b"\x93NUMPY"
_MAX_NPY_HEADER_LEN = 4096


def write_npy_v1_f32_bytes(shape: tuple[int, ...], raw_f32_le_bytes: bytes) -> bytes:
    """Serialize raw little-endian float32 C-order buffer into exact NPY v1.0 bytes."""
    if not shape or any(type(d) is not int or d <= 0 for d in shape):
        raise ValueError(f"Invalid NPY shape: {shape!r}")
    numel = 1
    for d in shape:
        numel *= d
    expected_nbytes = numel * 4
    if len(raw_f32_le_bytes) != expected_nbytes:
        raise ValueError(
            f"Byte length {len(raw_f32_le_bytes)} != expected {expected_nbytes} for shape {shape}"
        )
    shape_repr = f"({shape[0]},)" if len(shape) == 1 else str(tuple(shape))
    header_str = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_repr}, }}"
    header_bytes = header_str.encode("latin1")
    # Pad total preamble (6 magic + 2 version + 2 header_len + len(header_bytes) + 1 newline) to 64-byte multiple
    preamble = 10 + len(header_bytes) + 1
    pad = (64 - (preamble % 64)) % 64
    header_padded = header_bytes + (b" " * pad) + b"\n"
    if len(header_padded) > _MAX_NPY_HEADER_LEN:
        raise ValueError(f"NPY header exceeds limit {_MAX_NPY_HEADER_LEN}")
    return _NPY_MAGIC + b"\x01\x00" + struct.pack("<H", len(header_padded)) + header_padded + raw_f32_le_bytes


def write_npy_v1_f32(path: Path | str, shape: tuple[int, ...], raw_f32_le_bytes: bytes) -> None:
    atomic_write_bytes(path, write_npy_v1_f32_bytes(shape, raw_f32_le_bytes))


def read_npy_v1_f32_meta(
    path: Path | str,
    *,
    max_header_bytes: int = _MAX_NPY_HEADER_LEN,
) -> dict[str, Any]:
    """Strictly inspect an NPY v1.0 little-endian float32 C-order file using stdlib only."""
    p = Path(path)
    file_size = p.stat().st_size
    with p.open("rb") as handle:
        magic = handle.read(6)
        if magic != _NPY_MAGIC:
            raise ValueError(f"{p}: invalid NPY magic {magic!r}")
        version = handle.read(2)
        if version != b"\x01\x00":
            raise ValueError(f"{p}: only NPY v1.0 is accepted, got {version!r}")
        header_len_raw = handle.read(2)
        if len(header_len_raw) != 2:
            raise ValueError(f"{p}: truncated NPY header length")
        (header_len,) = struct.unpack("<H", header_len_raw)
        if header_len == 0 or header_len > max_header_bytes:
            raise ValueError(f"{p}: illegal NPY header_len={header_len} (max {max_header_bytes})")
        header_raw = handle.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError(f"{p}: truncated NPY header")
    try:
        header = ast.literal_eval(header_raw.decode("latin1").strip())
    except Exception as exc:
        raise ValueError(f"{p}: unparseable NPY header: {exc}") from exc
    if not isinstance(header, dict) or set(header.keys()) != {"descr", "fortran_order", "shape"}:
        raise ValueError(f"{p}: unexpected NPY header keys: {header!r}")
    if header["descr"] != "<f4":
        raise ValueError(f"{p}: only '<f4' is allowed (no object/pickle/other dtype), got {header['descr']!r}")
    if header["fortran_order"] is not False:
        raise ValueError(f"{p}: only C-order (fortran_order=False) is allowed")
    shape = header["shape"]
    if not isinstance(shape, tuple) or not shape or any(type(d) is not int or d <= 0 for d in shape):
        raise ValueError(f"{p}: invalid NPY shape {shape!r}")
    numel = 1
    for d in shape:
        numel *= d
    data_offset = 10 + header_len
    expected_size = data_offset + numel * 4
    if file_size != expected_size:
        raise ValueError(
            f"{p}: NPY file size {file_size} != expected {expected_size} for shape {shape}"
        )
    return {
        "version": (1, 0),
        "descr": "<f4",
        "fortran_order": False,
        "shape": shape,
        "data_offset": data_offset,
        "numel": numel,
        "size_bytes": file_size,
    }


def iter_npy_v1_f32_rows(
    path: Path | str,
    *,
    expected_shape: tuple[int, ...] | None = None,
) -> Iterator[tuple[int, tuple[float, ...]]]:
    """Stream-read an NPY v1.0 <f4 file one leading-axis row at a time via stdlib struct."""
    meta = read_npy_v1_f32_meta(path)
    shape = meta["shape"]
    if expected_shape is not None and shape != expected_shape:
        raise ValueError(f"{path}: shape {shape} != expected {expected_shape}")
    n_rows = shape[0]
    row_elems = meta["numel"] // n_rows
    row_nbytes = row_elems * 4
    fmt = f"<{row_elems}f"
    with Path(path).open("rb") as handle:
        handle.seek(meta["data_offset"])
        for idx in range(n_rows):
            buf = handle.read(row_nbytes)
            if len(buf) != row_nbytes:
                raise ValueError(f"{path}: truncated row {idx}")
            vals = struct.unpack(fmt, buf)
            yield idx, vals


def read_npy_v1_f32_flat(
    path: Path | str,
    *,
    expected_shape: tuple[int, ...] | None = None,
) -> tuple[tuple[int, ...], list[float]]:
    meta = read_npy_v1_f32_meta(path)
    shape = meta["shape"]
    if expected_shape is not None and shape != expected_shape:
        raise ValueError(f"{path}: shape {shape} != expected {expected_shape}")
    out: list[float] = []
    for _, vals in iter_npy_v1_f32_rows(path, expected_shape=shape):
        out.extend(vals)
    return shape, out


def check_finite_floats(values: list[float] | tuple[float, ...]) -> bool:
    return all(math.isfinite(v) for v in values)


def sample_cv(values: list[float]) -> float:
    """Sample coefficient of variation (ddof=1 std divided by mean)."""
    if len(values) < 2:
        raise ValueError("CV requires at least 2 values")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("Nonfinite value in CV calculation")
    mean = math.fsum(values) / len(values)
    if mean <= 0.0:
        raise ValueError(f"Non-positive mean in CV calculation: {mean}")
    var = math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(var) / mean
