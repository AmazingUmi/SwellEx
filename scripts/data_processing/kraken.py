"""Isolated KRAKEN/FIELD execution and lossless modern SHD pressure reading.

This module supplies no ocean environment, noise law, labels, or paper defaults.
Run numerical work on haiqin. The supported producer is KRAKEN + coherent,
range-independent, omnidirectional, point-source FIELD with zero array offsets.
It consumes fixed .env/.flp bytes and a SHA256-pinned build manifest.

SHD layout follows Acoustics Toolbox misc/RWSHDFile.f90 and
Matlab/ReadWrite/read_shd_bin.m (static references only; MATLAB is not run).
Modern direct-access records use 4-byte integers, double frequency/range axes,
single depth axes and interleaved single complex pressure. Older SHD variants,
FIELD3D/TL compression and irregular receiver layouts are deliberately rejected.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import struct
import subprocess
import sys
from typing import BinaryIO, Sequence

import numpy as np


class ShdFormatError(ValueError):
    """The file does not satisfy the explicitly supported SHD contract."""


@dataclass(frozen=True)
class PressureField:
    """Pressure axes are [frequency, source_depth, receiver_depth, range].

    Preserve FIELD's complex samples; do not conjugate, normalize, or convert to
    transmission loss. Range/depth/Cartesian coordinates are metres, frequency
    is Hz, bearing is degrees. SHD alone does not specify a calibrated Pa scale.
    """

    pressure: np.ndarray
    frequencies_hz: np.ndarray
    source_depths_m: np.ndarray
    receiver_depths_m: np.ndarray
    ranges_m: np.ndarray
    source_x_m: float
    source_y_m: float
    bearing_deg: float
    title: str
    plot_type: str
    byte_order: str
    record_bytes: int
    nominal_frequency_hz: float
    stabilizing_attenuation: float

    def summary(self) -> dict:
        return {
            "axis_order": ["frequency", "source_depth", "receiver_depth", "range"],
            "shape": list(self.pressure.shape), "dtype": str(self.pressure.dtype),
            "frequencies_hz": self.frequencies_hz.tolist(),
            "source_depths_m": self.source_depths_m.tolist(),
            "receiver_depths_m": self.receiver_depths_m.tolist(),
            "ranges_m": self.ranges_m.tolist(), "source_x_m": self.source_x_m,
            "source_y_m": self.source_y_m, "bearing_deg": self.bearing_deg,
            "title": self.title, "plot_type": self.plot_type,
            "byte_order": self.byte_order, "record_bytes": self.record_bytes,
            "nominal_frequency_hz": self.nominal_frequency_hz,
            "stabilizing_attenuation": self.stabilizing_attenuation,
            "pressure_scale": "producer-native complex pressure; SHD alone does not establish Pa",
        }


def sha256_file(path: Path | str) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _record(handle: BinaryIO, index: int, record_bytes: int, size: int) -> bytes:
    if size > record_bytes:
        raise ShdFormatError("SHD payload exceeds its direct-access record")
    handle.seek(index * record_bytes)
    payload = handle.read(size)
    if len(payload) != size:
        raise ShdFormatError("Truncated SHD record")
    return payload


def read_shd(
    path: Path | str, *, allow_field_blank_plot_type: bool = False,
    max_pressure_values: int = 25_000_000,
) -> PressureField:
    """Read every frequency/depth/range of a modern rectilinear 2-D SHD.

    Some FIELD versions write ten spaces as PlotType. Enable that exact variant
    only with known FIELD provenance. It is never a generic unknown-type fallback.
    Only singleton bearing/x/y axes are supported, rather than silently dropping
    additional spatial dimensions as some legacy readers do.
    """
    if isinstance(max_pressure_values, bool) or not isinstance(max_pressure_values, int) or max_pressure_values <= 0:
        raise ValueError("max_pressure_values must be a positive integer")
    with Path(path).open("rb") as handle:
        file_size = os.fstat(handle.fileno()).st_size
        first = handle.read(4)
        if len(first) != 4:
            raise ShdFormatError("Missing SHD record length")
        candidates = []
        for endian in ("<", ">"):
            record_bytes = 4 * struct.unpack(endian + "i", first)[0]
            if record_bytes >= 84 and record_bytes * 11 <= file_size and file_size % record_bytes == 0:
                candidates.append((endian, record_bytes))
        if len(candidates) != 1:
            raise ShdFormatError("Invalid or ambiguous SHD record length/byte order")
        endian, record_bytes = candidates[0]
        title = _record(handle, 0, record_bytes, 84)[4:].decode("ascii", errors="replace").rstrip()
        raw_type = _record(handle, 1, record_bytes, 10)
        supported = raw_type == b"rectilin  " or (allow_field_blank_plot_type and raw_type == b"          ")
        if not supported:
            raise ShdFormatError(f"Unsupported SHD PlotType {raw_type!r}")
        header = struct.unpack(endian + "7i2d", _record(handle, 2, record_bytes, 44))
        nf, nt, nx, ny, ns, nz, nr = header[:7]
        nominal, attenuation = header[7:]
        if min(nf, nt, nx, ny, ns, nz, nr) <= 0:
            raise ShdFormatError("SHD dimensions must be positive")
        if (nt, nx, ny) != (1, 1, 1):
            raise ShdFormatError("Only 2-D SHD with singleton bearing/source x/y is supported")
        count = nf * ns * nz * nr
        if count > max_pressure_values:
            raise ShdFormatError("SHD pressure exceeds configured allocation limit")
        if file_size != (10 + nf * ns * nz) * record_bytes:
            raise ShdFormatError("SHD size is inconsistent with dimensions (truncated, trailing, or unsupported layout)")
        if not math.isfinite(nominal) or not math.isfinite(attenuation):
            raise ShdFormatError("Non-finite SHD scalar metadata")

        def axis(record: int, length: int, dtype: str) -> np.ndarray:
            dt = np.dtype(endian + dtype)
            values = np.frombuffer(_record(handle, record, record_bytes, length * dt.itemsize), dtype=dt).astype(np.float64)
            if not np.isfinite(values).all():
                raise ShdFormatError("Non-finite SHD coordinate axis")
            return values

        frequencies = axis(3, nf, "f8")
        theta, x, y = axis(4, 1, "f8"), axis(5, 1, "f8"), axis(6, 1, "f8")
        sources, receivers, ranges = axis(7, ns, "f4"), axis(8, nz, "f4"), axis(9, nr, "f8")
        if np.any(frequencies <= 0) or np.unique(frequencies).size != nf:
            raise ShdFormatError("SHD frequencies must be positive and unique")
        if any(np.any(values < 0) for values in (sources, receivers, ranges)):
            raise ShdFormatError("Negative SHD depth/range axis")
        pressure = np.empty((nf, ns, nz, nr), dtype=np.complex64)
        rows = pressure.reshape(-1, nr)
        for i, row in enumerate(rows):
            row[:] = np.frombuffer(_record(handle, 10 + i, record_bytes, nr * 8), dtype=endian + "c8")
        if not np.isfinite(pressure).all():
            raise ShdFormatError("Non-finite SHD complex pressure")
    return PressureField(pressure, frequencies, sources, receivers, ranges,
                         float(x[0]), float(y[0]), float(theta[0]), title,
                         raw_type.decode("ascii"), "little" if endian == "<" else "big",
                         record_bytes, nominal, attenuation)


def _check_sha(value: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA256 hex digest")
    return value


def _verified_file(path: Path | str, expected: str) -> Path:
    resolved = Path(path).resolve(strict=True)
    if not resolved.is_file() or sha256_file(resolved) != _check_sha(expected):
        raise ValueError(f"SHA256 mismatch or non-file: {resolved}")
    return resolved


def _toolchain(path: Path, expected_sha256: str) -> tuple[dict, Path, dict[str, Path]]:
    path = _verified_file(path, expected_sha256)
    build = json.loads(path.read_text(encoding="utf-8"))
    if build.get("schema") != "kraken-build-v1" or build.get("solver_identity") != "KRAKEN":
        raise ValueError("Only explicit kraken-build-v1 / KRAKEN identity is supported")
    compiler = build.get("compiler", {})
    if not all(isinstance(compiler.get(key), str) and compiler[key].strip() for key in ("command", "version", "flags")):
        raise ValueError("Build manifest must identify compiler and flags")
    source_info = build["source_manifest"]
    source_path = _verified_file(source_info["path"], source_info["sha256"])
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if source.get("schema") != "kraken-source-v1" or not source.get("origin") or not source.get("files"):
        raise ValueError("Source manifest must list source origin and file hashes")
    seen = set()
    for row in source["files"]:
        name = row["path"]
        if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts or name in seen:
            raise ValueError("Invalid or duplicate source-manifest path")
        _check_sha(row["sha256"])
        seen.add(name)
    binaries = {}
    for role in ("kraken", "field"):
        entry = build["binaries"][role]
        binaries[role] = _verified_file(entry["path"], entry["sha256"])
        if not os.access(binaries[role], os.X_OK):
            raise ValueError(f"Tool is not executable: {binaries[role]}")
    return build, source_path, binaries


def _flp_axes(path: Path) -> dict[str, np.ndarray]:
    """Read the deliberately bounded range-independent FIELD list syntax."""
    lines = [line.split("!", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line]
    if len(lines) < 3:
        raise ValueError("Incomplete FIELD .flp")
    option_tokens = shlex.split(lines[1])
    if len(option_tokens) != 1 or option_tokens[0].rstrip() not in ("RAO", "RAOC", "RCO", "RCOC"):
        raise ValueError("Only coherent omnidirectional cylindrical point-source FIELD is supported")
    if re.fullmatch(r"\d+", lines[2]) is None or int(lines[2]) <= 0:
        raise ValueError("Invalid FIELD mode limit")
    cursor = 3

    def vector() -> np.ndarray:
        nonlocal cursor
        if cursor >= len(lines) or re.fullmatch(r"\d+", lines[cursor]) is None:
            raise ValueError("Expected positive FIELD vector length")
        count = int(lines[cursor])
        cursor += 1
        if not 0 < count <= 1_000_000:
            raise ValueError("Unsupported FIELD vector length")
        values = []
        while cursor < len(lines):
            tokens = lines[cursor].replace(",", " ").replace("/", " / ").split()
            cursor += 1
            slash = "/" in tokens
            if slash and tokens[-1] != "/":
                raise ValueError("Unexpected data after FIELD vector terminator")
            try:
                values.extend(float(token.replace("D", "E").replace("d", "e")) for token in tokens if token != "/")
            except ValueError as exc:
                raise ValueError("Malformed FIELD vector") from exc
            if len(values) == count:
                break
            if len(values) > count:
                raise ValueError("Too many FIELD vector values")
            if slash:
                if len(values) == 1:
                    values = values * count
                elif len(values) == 2:
                    values = np.linspace(values[0], values[1], count).tolist()
                else:
                    raise ValueError("Unsupported partially specified FIELD vector")
                break
        if len(values) != count or not np.isfinite(values).all():
            raise ValueError("Incomplete or non-finite FIELD vector")
        return np.asarray(values, dtype=np.float64)

    profile = vector()
    ranges, sources, receivers, offsets = vector(), vector(), vector(), vector()
    if cursor != len(lines):
        raise ValueError("Unexpected trailing FIELD data")
    if profile.shape != (1,) or profile[0] != 0:
        raise ValueError("Only one mode profile at zero range is supported")
    if offsets.shape != receivers.shape or np.any(offsets != 0):
        raise ValueError("Only zero receiver-range offsets are supported")
    if np.any(ranges <= 0) or np.any(sources < 0) or np.any(receivers < 0):
        raise ValueError("FIELD requires positive ranges and nonnegative depths")
    if any(np.any(np.diff(axis) <= 0) for axis in (ranges, sources, receivers)):
        raise ValueError("FIELD axes must be strictly increasing")
    return {"ranges_m": ranges * 1000.0, "source_depths_m": sources, "receiver_depths_m": receivers}


def run_kraken_field(
    *, env_path: Path | str, flp_path: Path | str, output_dir: Path | str,
    build_manifest: Path | str, build_manifest_sha256: str,
    expected_frequencies_hz: Sequence[float],
    timeout_s: float = 300.0, max_pressure_values: int = 25_000_000,
) -> PressureField:
    """Run pinned tools in a newly owned directory; retain failure evidence.

    No source checkout, original input, previous .mod/.shd or existing output
    directory is modified. Tools and inputs are byte-copied, hashed and rechecked.
    Auxiliary input files and range-dependent profiles are not supported. The
    caller must supply the intended ordered frequency axis; every emitted value
    must match exactly. This is a required output contract, not an ENV parser.
    """
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be positive and finite")
    frequencies = np.asarray(expected_frequencies_hz, dtype=np.float64)
    if (frequencies.ndim != 1 or frequencies.size == 0 or not np.isfinite(frequencies).all()
            or np.any(frequencies <= 0) or np.unique(frequencies).size != frequencies.size):
        raise ValueError("expected_frequencies_hz must be a nonempty positive finite unique vector")
    build_path = Path(build_manifest).resolve(strict=True)
    build, source_path, binaries = _toolchain(build_path, build_manifest_sha256)
    inputs = {"case.env": Path(env_path).resolve(strict=True), "case.flp": Path(flp_path).resolve(strict=True)}
    expected_axes = _flp_axes(inputs["case.flp"])
    output = Path(output_dir).absolute()
    output.mkdir(parents=False, exist_ok=False)
    report = {"schema": "kraken-field-run-v1", "pack": "base_pack", "status": "RUNNING",
              "started_utc": datetime.now(timezone.utc).isoformat(), "solver_identity": "KRAKEN",
              "build_manifest_sha256": build_manifest_sha256, "source_manifest_sha256": build["source_manifest"]["sha256"],
              "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
              "python": sys.executable, "python_version": sys.version, "numpy_version": np.__version__,
              "inputs": {}, "commands": [], "purpose": "engineering pressure-field generation; not a paper reproduction claim",
              "expected_frequencies_hz": frequencies.tolist(),
              "pressure_normalization": "FIELD coherent point-source pressure relative to source at 1 metre",
              "phase_convention": "exp(+i omega t), outgoing exp(-i k r); bytes preserved without conjugation"}
    pinned = {}

    def save_report() -> None:
        temporary = output / "provenance.json.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(output / "provenance.json")

    def copy_pinned(original: Path, target: Path, digest: str) -> None:
        shutil.copyfile(original, target)
        if sha256_file(original) != digest or sha256_file(target) != digest:
            raise ValueError(f"File changed during copy: {original}")
        pinned[target] = (original, digest)

    try:
        (output / "tools").mkdir()
        for name, original in inputs.items():
            digest = sha256_file(original)
            copy_pinned(original, output / name, digest)
            report["inputs"][name] = {"original_path": str(original), "sha256": digest, "size_bytes": original.stat().st_size}
        # Validate the snapshotted FLP, closing the preflight/copy change window.
        copied_axes = _flp_axes(output / "case.flp")
        if any(not np.array_equal(expected_axes[key], copied_axes[key]) for key in expected_axes):
            raise ValueError("FIELD layout changed during snapshot")
        copy_pinned(build_path, output / "build-manifest.json", build_manifest_sha256)
        copy_pinned(source_path, output / "source-manifest.json", build["source_manifest"]["sha256"])
        for role, original in binaries.items():
            target = output / "tools" / (role + ".exe")
            copy_pinned(original, target, build["binaries"][role]["sha256"])
            target.chmod(0o500)
        save_report()
        for role in ("kraken", "field"):
            command = [str(output / "tools" / (role + ".exe")), "case"]
            entry = {"argv": command, "cwd": str(output), "timeout_s": timeout_s}
            report["commands"].append(entry)
            save_report()
            # GFORTRAN_CONVERT_UNIT can silently change direct-access format.
            environment = os.environ.copy()
            environment.pop("GFORTRAN_CONVERT_UNIT", None)
            with (output / (role + ".stdout.log")).open("wb") as stdout, (output / (role + ".stderr.log")).open("wb") as stderr:
                completed = subprocess.run(command, cwd=output, env=environment, stdin=subprocess.DEVNULL,
                                           stdout=stdout, stderr=stderr, timeout=timeout_s, check=False)
            entry["returncode"] = completed.returncode
            if completed.returncode != 0:
                raise RuntimeError(f"{role} failed with exit code {completed.returncode}; see retained logs")
            if role == "kraken" and (not (output / "case.mod").is_file() or (output / "case.mod").stat().st_size == 0):
                raise RuntimeError("KRAKEN did not produce a nonempty mode file")
        field_log = output / "field.prt"
        if not field_log.is_file() or "Field completed successfully" not in field_log.read_text(errors="replace"):
            raise RuntimeError("FIELD completion marker missing; Fortran STOP may return zero on failure")
        field = read_shd(output / "case.shd", allow_field_blank_plot_type=True,
                         max_pressure_values=max_pressure_values)
        if not np.array_equal(field.frequencies_hz, frequencies):
            raise ValueError("SHD frequency axis does not exactly match expected_frequencies_hz in value and order")
        for key, wanted in expected_axes.items():
            actual = getattr(field, key)
            # FIELD stores depths as float32 and receiver ranges as float64.
            wanted = wanted if key == "ranges_m" else wanted.astype(np.float32).astype(np.float64)
            if actual.shape != wanted.shape or not np.allclose(actual, wanted, rtol=1e-7, atol=1e-6):
                raise ValueError(f"SHD {key} does not match requested FLP grid")
        for copied, (original, digest) in pinned.items():
            if sha256_file(copied) != digest or sha256_file(original) != digest:
                raise ValueError(f"Pinned file changed while running: {original}")
        report["field"] = field.summary()
        report["status"] = "PASS"
        return field
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        report["outputs"] = {str(path.relative_to(output)): {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
                             for path in sorted(output.rglob("*")) if path.is_file() and path.name not in ("provenance.json", "provenance.json.tmp")}
        save_report()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect_parser = subparsers.add_parser("inspect", help="Read all modern 2-D SHD pressure axes")
    inspect_parser.add_argument("path", type=Path)
    inspect_parser.add_argument("--allow-field-blank-plot-type", action="store_true")
    run_parser = subparsers.add_parser("run", help="Run fixed .env/.flp in a new directory")
    for option in ("env-path", "flp-path", "output-dir", "build-manifest"):
        run_parser.add_argument("--" + option, required=True, type=Path)
    run_parser.add_argument("--build-manifest-sha256", required=True)
    run_parser.add_argument("--expected-frequencies-hz", required=True, nargs="+", type=float)
    run_parser.add_argument("--timeout-s", type=float, default=300.0)
    for command_parser in (inspect_parser, run_parser):
        command_parser.add_argument("--max-pressure-values", type=int, default=25_000_000)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    result = read_shd(**args) if command == "inspect" else run_kraken_field(**args)
    print(json.dumps(result.summary(), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
