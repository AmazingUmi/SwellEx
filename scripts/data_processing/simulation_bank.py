"""Explicit KRAKEN source-domain banks; no paper parameters are inferred.

Each plan provides fixed, hashed ENV/FLP inputs per frequency, physical grids,
and coordinate-group train/validation partitions. Bank samples are ordered by
source depth, then range. This independent simulation schema has no recording
time axis and must not be passed off as a measured S5 generation result.

Only explicit noiseless FIELD pressure is supported here. No SNR, perturbation
distribution, class mapping, or test-label fitting is invented by this module.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import shutil
from typing import Any

import h5py
import numpy as np

from scripts.data_processing import kraken
from scripts.data_processing.input_contract import read_input_signature

PLAN_SCHEMA = "swellex-simulation-bank-plan-v1"
BANK_SCHEMA = "swellex-simulation-bank-v1"
MANIFEST_SCHEMA = "swellex-simulation-bank-manifest-v1"
PAIR_SCHEMA = "swellex-simulation-pair-manifest-v1"


def _keys(value: Any, expected: set[str], context: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        actual = set(value) if isinstance(value, dict) else set()
        raise ValueError(f"{context}: missing {sorted(expected - actual)}; unknown {sorted(actual - expected)}")


def _identifier(value: Any, context: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", value) is None:
        raise ValueError(f"{context} must be a nonempty identifier")
    return value


def _sha(value: Any) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA256 digest")
    return value


def _verified_path(value: Any, digest: str, base: Path) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("Expected an explicit input path")
    path = Path(value)
    path = (base / path if not path.is_absolute() else path).resolve(strict=True)
    if not path.is_file() or kraken.sha256_file(path) != _sha(digest):
        raise ValueError(f"Input SHA256 mismatch: {path}")
    return path


def _axis(value: Any, context: str, *, positive: bool = False) -> list[float]:
    if not isinstance(value, list) or not value or any(type(x) not in (int, float) for x in value):
        raise ValueError(f"{context} must be an explicit numeric vector")
    result = np.asarray(value, dtype=np.float64)
    if (not np.isfinite(result).all() or np.any(result <= 0 if positive else result < 0)
            or np.any(np.diff(result) <= 0)):
        raise ValueError(f"{context} must be finite, ordered, unique and {'positive' if positive else 'nonnegative'}")
    return result.tolist()


def _partition(value: Any, sample_count: int) -> dict:
    _keys(value, {"coordinate_group_ids", "train_group_ids", "validation_group_ids"}, "partition_groups")
    for key, ids in value.items():
        if not isinstance(ids, list):
            raise ValueError(f"{key} must be a list")
        for group in ids:
            _identifier(group, key)
    coordinates = value["coordinate_group_ids"]
    train, validation = value["train_group_ids"], value["validation_group_ids"]
    if len(coordinates) != sample_count or not train:
        raise ValueError("Every coordinate needs a group and at least one training group is required")
    if len(set(train)) != len(train) or len(set(validation)) != len(validation):
        raise ValueError("Duplicate partition group IDs")
    if set(train) & set(validation):
        raise ValueError("Training/validation group leakage")
    if set(train) | set(validation) != set(coordinates):
        raise ValueError("Partition groups must cover every coordinate exactly; test/unused groups are not permitted")
    return value


def load_plan(path: Path | str) -> dict:
    """Validate exact plan keys and hashed inputs without running a producer."""
    path = Path(path).resolve(strict=True)
    plan = json.loads(path.read_text(encoding="utf-8"))
    _keys(plan, {"schema", "pack", "purpose", "domain", "toolchain", "frequencies", "axes", "partition_groups", "runtime"}, "plan")
    if plan["schema"] != PLAN_SCHEMA or plan["pack"] != "base_pack":
        raise ValueError("Unsupported simulation plan schema/pack")
    if not isinstance(plan["purpose"], str) or not plan["purpose"].strip():
        raise ValueError("An explicit purpose is required")
    domain = plan["domain"]
    _keys(domain, {"id", "role", "environment_id"}, "domain")
    _identifier(domain["id"], "domain.id")
    _identifier(domain["environment_id"], "domain.environment_id")
    if domain["role"] not in ("standard", "perturbed"):
        raise ValueError("domain.role must be standard or perturbed")
    toolchain = plan["toolchain"]
    _keys(toolchain, {"build_manifest", "build_manifest_sha256"}, "toolchain")
    toolchain["build_manifest"] = str(_verified_path(toolchain["build_manifest"], toolchain["build_manifest_sha256"], path.parent))
    axes = plan["axes"]
    _keys(axes, {"source_depths_m", "ranges_m", "receiver_depths_m", "element_idx"}, "axes")
    for key in ("source_depths_m", "receiver_depths_m", "ranges_m"):
        axes[key] = _axis(axes[key], key, positive=key == "ranges_m")
        if key != "ranges_m" and np.any(np.diff(np.asarray(axes[key], dtype=np.float32)) <= 0):
            raise ValueError(f"{key} collapses at FIELD float32 coordinate precision")
    elements = axes["element_idx"]
    if (not isinstance(elements, list) or any(type(x) is not int for x in elements)
            or elements != list(range(1, len(axes["receiver_depths_m"]) + 1))):
        raise ValueError("element_idx must contain ordered 1-based array positions")
    frequencies = plan["frequencies"]
    if not isinstance(frequencies, list) or not frequencies:
        raise ValueError("Explicit per-frequency producer inputs are required")
    for row in frequencies:
        _keys(row, {"frequency_hz", "env_path", "env_sha256", "flp_path", "flp_sha256"}, "frequency input")
        for kind in ("env", "flp"):
            row[kind + "_path"] = str(_verified_path(row[kind + "_path"], row[kind + "_sha256"], path.parent))
    _axis([row["frequency_hz"] for row in frequencies], "frequencies", positive=True)
    _partition(plan["partition_groups"], len(axes["source_depths_m"]) * len(axes["ranges_m"]))
    runtime = plan["runtime"]
    _keys(runtime, {"timeout_s", "max_pressure_values"}, "runtime")
    if type(runtime["timeout_s"]) not in (int, float) or not math.isfinite(runtime["timeout_s"]) or runtime["timeout_s"] <= 0:
        raise ValueError("timeout_s must be finite and positive")
    if type(runtime["max_pressure_values"]) is not int or runtime["max_pressure_values"] <= 0:
        raise ValueError("max_pressure_values must be a positive integer")
    return plan


def coordinate_ids(source_depths_m: np.ndarray, ranges_m: np.ndarray) -> list[str]:
    """Stable IDs from requested SI coordinates, independent of domain/labels."""
    return [hashlib.sha256((float(depth).hex() + ":" + float(distance).hex()).encode("ascii")).hexdigest()
            for depth in source_depths_m for distance in ranges_m]


def pressure_to_scm(pressure: np.ndarray) -> np.ndarray:
    """[sample,element,frequency] -> column-major upper triangle real/imag."""
    pressure = np.asarray(pressure)
    if pressure.ndim != 3 or min(pressure.shape) <= 0 or not np.iscomplexobj(pressure) or not np.isfinite(pressure).all():
        raise ValueError("Pressure must be a finite nonempty complex [sample,element,frequency] tensor")
    normalized = pressure.astype(np.complex128)
    norm = np.sqrt(np.sum(np.abs(normalized) ** 2, axis=1, keepdims=True))
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError("Zero or non-finite array norm cannot form a normalized SCM")
    normalized /= norm
    n, elements, frequencies = pressure.shape
    result = np.empty((n, elements * (elements + 1) // 2, frequencies, 2), dtype=np.float32)
    pair = 0
    for column in range(elements):
        for row in range(column + 1):
            value = normalized[:, row, :] * normalized[:, column, :].conj()
            result[:, pair, :, 0] = value.real
            # The diagonal is mathematically real. Eliminate multiply/FMA
            # roundoff rather than storing a non-Hermitian imaginary diagonal.
            result[:, pair, :, 1] = 0.0 if row == column else value.imag
            pair += 1
    return result


def _environment_definition(path: Path) -> str:
    """Text identity excluding title/frequency/comments; not a physics proof.

    This blocks simply renaming the same environment as a perturbed domain.
    Numerical pressure identity is checked separately when pairing banks.
    """
    lines = [line.split("!", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line]
    if len(lines) < 3:
        raise ValueError("Incomplete ENV definition")
    tokens = shlex.split(" ".join(lines[2:]).replace(",", " ").replace("/", " / "))
    canonical = []
    for token in tokens:
        try:
            value = float(token.replace("D", "E").replace("d", "e"))
            canonical.append(value.hex())
        except ValueError:
            canonical.append(token)
    return hashlib.sha256(json.dumps(canonical, separators=(",", ":")).encode()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_bank(plan_path: Path | str, output_dir: Path | str) -> dict:
    """Generate fixed physical samples into a newly owned bank directory."""
    plan_path = Path(plan_path).resolve(strict=True)
    plan_sha = kraken.sha256_file(plan_path)
    plan = load_plan(plan_path)
    output = Path(output_dir).absolute()
    output.mkdir(parents=False, exist_ok=False)
    manifest = {"schema": MANIFEST_SCHEMA, "bank_schema": BANK_SCHEMA, "status": "RUNNING", "pack": "base_pack",
                "started_utc": datetime.now(timezone.utc).isoformat(), "purpose": plan["purpose"],
                "domain": plan["domain"], "plan_sha256": plan_sha, "plan_original_path": str(plan_path),
                "producer": "KRAKEN/FIELD", "noise_model": "none; native FIELD pressure only",
                "coordinate_order": "source_depth_major,range_minor", "frequency_runs": [],
                "implementation_sha256": {"simulation_bank.py": kraken.sha256_file(Path(__file__)),
                                          "kraken.py": kraken.sha256_file(Path(kraken.__file__))}}
    final_manifest = output / "bank_manifest.json"
    try:
        shutil.copyfile(plan_path, output / "plan.json")
        if kraken.sha256_file(output / "plan.json") != plan_sha:
            raise ValueError("Plan changed while being copied")
        _write_json(final_manifest, manifest)
        axes = plan["axes"]
        requested_sources = np.asarray(axes["source_depths_m"], dtype=np.float64)
        requested_receivers = np.asarray(axes["receiver_depths_m"], dtype=np.float64)
        requested_ranges = np.asarray(axes["ranges_m"], dtype=np.float64)
        ns, nr, ne, nf = len(requested_sources), len(requested_ranges), len(requested_receivers), len(plan["frequencies"])
        n = ns * nr
        pressures = np.empty((n, ne, nf), dtype=np.complex64)
        environment_definitions = []
        for index, row in enumerate(plan["frequencies"]):
            for kind in ("env", "flp"):
                _verified_path(row[kind + "_path"], row[kind + "_sha256"], plan_path.parent)
            run_dir = output / f"frequency-{index:04d}"
            field = kraken.run_kraken_field(
                env_path=row["env_path"], flp_path=row["flp_path"], output_dir=run_dir,
                **plan["toolchain"], expected_frequencies_hz=[row["frequency_hz"]], **plan["runtime"],
            )
            for kind in ("env", "flp"):
                if kraken.sha256_file(run_dir / ("case." + kind)) != row[kind + "_sha256"]:
                    raise ValueError("Producer input snapshot differs from the pinned bank plan")
            wanted = {"source_depths_m": requested_sources.astype(np.float32).astype(np.float64),
                      "receiver_depths_m": requested_receivers.astype(np.float32).astype(np.float64),
                      "ranges_m": requested_ranges, "frequencies_hz": np.asarray([row["frequency_hz"]], dtype=np.float64)}
            for key, expected in wanted.items():
                if not np.array_equal(getattr(field, key), expected):
                    raise ValueError(f"Frequency {index}: {key} differs from explicit bank grid")
            if field.pressure.shape != (1, ns, ne, nr):
                raise ValueError("FIELD pressure axes do not match the requested grid")
            pressures[:, :, index] = field.pressure[0].transpose(0, 2, 1).reshape(n, ne)
            environment_definitions.append(_environment_definition(run_dir / "case.env"))
            manifest["frequency_runs"].append({**row, "run_directory": str(run_dir),
                                                "provenance_sha256": kraken.sha256_file(run_dir / "provenance.json"),
                                                "shd_sha256": kraken.sha256_file(run_dir / "case.shd")})
            _write_json(final_manifest, manifest)
        features = pressure_to_scm(pressures)
        coords = coordinate_ids(requested_sources, requested_ranges)
        groups = plan["partition_groups"]
        train_group_set = set(groups["train_group_ids"])
        partition = ["train" if group in train_group_set else "validation" for group in groups["coordinate_group_ids"]]
        train_idx = np.asarray([i for i, part in enumerate(partition) if part == "train"], dtype=np.int64)
        val_idx = np.asarray([i for i, part in enumerate(partition) if part == "validation"], dtype=np.int64)
        ranges_km = np.tile(requested_ranges / 1000.0, ns)
        depths = np.repeat(requested_sources, nr)
        pairs = np.asarray([(i, j) for j in range(1, ne + 1) for i in range(1, j + 1)], dtype=np.int64)
        training_metadata = {"fit_scope": "train partition only", "sample_count": len(train_idx),
                             "range_min_km": float(ranges_km[train_idx].min()), "range_max_km": float(ranges_km[train_idx].max()),
                             "source_depth_min_m": float(depths[train_idx].min()), "source_depth_max_m": float(depths[train_idx].max())}
        pressure_sha = hashlib.sha256(pressures.astype("<c8", copy=False).tobytes(order="C")).hexdigest()
        h5_temp = output / "bank.h5.tmp"
        with h5py.File(h5_temp, "x") as h5:
            h5.attrs.update(schema=BANK_SCHEMA, pack="base_pack", method="SCM", domain_id=plan["domain"]["id"],
                            domain_role=plan["domain"]["role"], environment_id=plan["domain"]["environment_id"], plan_sha256=plan_sha)
            x = h5.create_dataset("X", data=features)
            x.attrs.update(axis_order="sample,pair,frequency,real_imag", storage_axis_order="sample,pair,frequency,real_imag",
                           normalization="per-sample per-frequency pressure L2 then p p^H; K=1")
            p = h5.create_dataset("pressure", data=pressures)
            p.attrs.update(axis_order="sample,element,frequency", units="FIELD relative point-source complex pressure")
            for key, values in {"y_range_km": ranges_km, "source_depth_m": depths,
                                "frequency/freq_hz": [row["frequency_hz"] for row in plan["frequencies"]],
                                "array/depth_m": requested_receivers, "array/element_idx": axes["element_idx"],
                                "pair/numerator_element_idx": pairs[:, 0], "pair/denominator_element_idx": pairs[:, 1]}.items():
                h5.create_dataset(key, data=np.asarray(values).reshape(-1, 1))
            h5.create_dataset("valid_sample", data=np.ones((n, 1), dtype=np.uint8))
            text_type = h5py.string_dtype("utf-8")
            for key, values in {"coordinate_id": coords, "domain_id": [plan["domain"]["id"]] * n,
                                "split/group_id": groups["coordinate_group_ids"], "split/partition": partition}.items():
                h5.create_dataset(key, data=np.asarray(values, dtype=object).reshape(-1, 1), dtype=text_type)
            h5.create_dataset("split/train_indices", data=train_idx)
            h5.create_dataset("split/validation_indices", data=val_idx)
            h5["split"].attrs["group_plan_json"] = json.dumps(groups)
            h5.create_dataset("simulation/source_depth_axis_m", data=requested_sources)
            h5.create_dataset("simulation/range_axis_m", data=requested_ranges)
            h5.create_dataset("simulation/field_encoded_source_depths_m", data=requested_sources.astype(np.float32))
            h5.create_dataset("simulation/field_encoded_receiver_depths_m", data=requested_receivers.astype(np.float32))
            signature = read_input_signature(h5, (2, len(pairs), nf), "SCM")
            h5.attrs["input_signature_json"] = json.dumps(signature)
            h5.attrs["training_metadata_json"] = json.dumps(training_metadata)
            h5.create_dataset("provenance/plan_json", data=json.dumps(plan), dtype=text_type)
            h5.create_dataset("provenance/frequency_runs_json", data=json.dumps(manifest["frequency_runs"]), dtype=text_type)
            h5.create_dataset("provenance/build_manifest_json", data=Path(plan["toolchain"]["build_manifest"]).read_text(), dtype=text_type)
            h5.create_dataset("provenance/source_manifest_json", data=(output / "frequency-0000/source-manifest.json").read_text(), dtype=text_type)
        if kraken.sha256_file(plan_path) != plan_sha:
            raise ValueError("Plan changed while producing bank")
        h5_path = output / "bank.h5"
        h5_temp.replace(h5_path)
        manifest.update(status="PASS", h5_path=str(h5_path), h5_sha256=kraken.sha256_file(h5_path),
                        input_signature=signature, coordinate_ids=coords, partition_groups=groups,
                        training_metadata=training_metadata, environment_definition_sha256=environment_definitions,
                        pressure_content_sha256=pressure_sha, sample_count=n, axes=axes)
    except Exception as exc:
        manifest.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json(final_manifest, manifest)
    return manifest


def pair_banks(*, standard_manifest: Path | str, standard_manifest_sha256: str,
               perturbed_manifest: Path | str, perturbed_manifest_sha256: str, output_dir: Path | str) -> dict:
    """Pair two pinned banks only when axes/coordinates/partitions agree.

    This records coordinate correspondence, not stochastic SPS sample pairing.
    It rejects identical inputs/pressure instead of presenting a same-domain
    replay as an environmental perturbation. Distinct ENV text is not itself a
    guarantee of physical realism; each manifest retains the actual definition.
    """
    loaded = []
    for role, name, digest in (("standard", standard_manifest, standard_manifest_sha256),
                                ("perturbed", perturbed_manifest, perturbed_manifest_sha256)):
        path = _verified_path(str(name), digest, Path.cwd())
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("status") != "PASS" or manifest.get("pack") != "base_pack":
            raise ValueError("Pairing requires complete simulation-bank manifests")
        if manifest["domain"]["role"] != role:
            raise ValueError("Bank domain role mismatch")
        bank = _verified_path(manifest["h5_path"], manifest["h5_sha256"], path.parent)
        with h5py.File(bank, "r") as h5:
            if h5.attrs.get("schema") != BANK_SCHEMA or h5.attrs.get("domain_id") != manifest["domain"]["id"] or h5.attrs.get("domain_role") != role:
                raise ValueError("HDF5 domain identity disagrees with manifest")
            shape = h5["X"].shape
            if len(shape) != 4 or shape[-1] != 2:
                raise ValueError("HDF5 SCM feature layout is invalid")
            signature = read_input_signature(h5, (2, shape[1], shape[2]), "SCM")
            if signature != manifest["input_signature"]:
                raise ValueError("HDF5 input signature disagrees with manifest")
            coords = h5["coordinate_id"].asstr()[...].reshape(-1).tolist()
            groups = h5["split/group_id"].asstr()[...].reshape(-1).tolist()
            if coords != manifest["coordinate_ids"] or groups != manifest["partition_groups"]["coordinate_group_ids"]:
                raise ValueError("HDF5 coordinate/group identity disagrees with manifest")
            _partition(manifest["partition_groups"], len(coords))
            parts = h5["split/partition"].asstr()[...].reshape(-1).tolist()
            train_groups = set(manifest["partition_groups"]["train_group_ids"])
            if parts != ["train" if group in train_groups else "validation" for group in groups]:
                raise ValueError("HDF5 partition differs from explicit group plan")
            for label, key in (("train", "train_indices"), ("validation", "validation_indices")):
                expected_indices = np.asarray([i for i, part in enumerate(parts) if part == label], dtype=np.int64)
                if not np.array_equal(h5["split/" + key][...], expected_indices):
                    raise ValueError("HDF5 partition indices disagree with group membership")
            axes = manifest["axes"]
            if (coords != coordinate_ids(np.asarray(axes["source_depths_m"]), np.asarray(axes["ranges_m"]))
                    or not np.array_equal(h5["source_depth_m"][...].reshape(-1), np.repeat(axes["source_depths_m"], len(axes["ranges_m"])))
                    or not np.array_equal(h5["y_range_km"][...].reshape(-1), np.tile(np.asarray(axes["ranges_m"]) / 1000.0, len(axes["source_depths_m"])))):
                raise ValueError("HDF5 physical coordinates disagree with coordinate identities")
            pressure_digest = hashlib.sha256()
            raw_pressure = h5["pressure"]
            for start in range(0, raw_pressure.shape[0], 64):
                pressure_digest.update(np.asarray(raw_pressure[start:start + 64], dtype="<c8").tobytes(order="C"))
            if pressure_digest.hexdigest() != manifest["pressure_content_sha256"]:
                raise ValueError("HDF5 pressure content disagrees with manifest")
        loaded.append((path, manifest))
    standard, perturbed = loaded[0][1], loaded[1][1]
    for key in ("input_signature", "coordinate_ids", "axes", "partition_groups"):
        if standard[key] != perturbed[key]:
            raise ValueError(f"Cross-domain {key} mismatch")
    if (standard["domain"]["id"] == perturbed["domain"]["id"]
            or standard["domain"]["environment_id"] == perturbed["domain"]["environment_id"]):
        raise ValueError("Distinct domain and environment identities are required")
    if standard["pressure_content_sha256"] == perturbed["pressure_content_sha256"]:
        raise ValueError("Identical pressure cannot be relabeled as an environmental perturbation")
    for left, right in zip(standard["environment_definition_sha256"], perturbed["environment_definition_sha256"], strict=True):
        if left == right:
            raise ValueError("Identical ENV definition cannot be relabeled as a perturbed domain")
    output = Path(output_dir).absolute()
    output.mkdir(parents=False, exist_ok=False)
    result = {"schema": PAIR_SCHEMA, "pack": "base_pack", "status": "PASS",
              "standard": {"manifest_path": str(loaded[0][0]), "manifest_sha256": standard_manifest_sha256,
                           "h5_path": standard["h5_path"], "h5_sha256": standard["h5_sha256"]},
              "perturbed": {"manifest_path": str(loaded[1][0]), "manifest_sha256": perturbed_manifest_sha256,
                            "h5_path": perturbed["h5_path"], "h5_sha256": perturbed["h5_sha256"]},
              "input_signature": standard["input_signature"], "coordinate_ids": standard["coordinate_ids"],
              "partition_groups": standard["partition_groups"], "coordinate_correspondence": "same row index",
              "scope": "Physical bank correspondence only; no contrastive margin/neighborhood/sampling defaults"}
    _write_json(output / "pair_manifest.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--plan-path", required=True, type=Path)
    build.add_argument("--output-dir", required=True, type=Path)
    pair = sub.add_parser("pair")
    for option in ("standard-manifest", "perturbed-manifest", "output-dir"):
        pair.add_argument("--" + option, required=True, type=Path)
    for option in ("standard-manifest-sha256", "perturbed-manifest-sha256"):
        pair.add_argument("--" + option, required=True)
    args = vars(parser.parse_args(argv))
    result = build_bank(**args) if args.pop("command") == "build" else pair_banks(**args)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
