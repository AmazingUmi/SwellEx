"""Generate an isolated LD2022 two-domain study; never train or inspect errors.

Numerical execution belongs on haiqin's frozen environment. The original paper
does not publish its exact range grid, validation rows, 364 selection or FFT
taper. These decisions are fixed in a hashed plan before any features are read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil

import h5py
import numpy as np

from scripts.data_processing.generation_core import create_h5, load_inputs
from scripts.data_processing.feature_math import pair_indices, segments
from scripts.data_processing.input_contract import read_input_signature
from scripts.data_processing.kraken import sha256_file
from scripts.data_processing.simulation_bank import build_bank, pressure_to_scm, PLAN_SCHEMA

SCHEMA = "swellex-ld2022-data-plan-v1"
FREQUENCIES = [109, 127, 145, 163, 198, 232, 280, 335, 385]
DEPTHS = [94.125, 99.755, 105.38, 111., 116.62, 122.25, 127.88,
          139.12, 144.74, 150.38, 155.99, 161.62, 167.26, 172.88,
          178.49, 184.12, 189.76, 195.38, 200.99, 206.62, 212.25]
FEATURE = {"sample_rate_hz": 1500, "window_s": 1, "hop_s": 1,
           "fft_window": "boxcar", "centering": "none", "snapshots": 1,
           "pressure_convention": "numpy positive-frequency FFT; exp(+i omega t)",
           "normalization": "per-frequency pressure L2 then p p^H", "noise": "none added"}


def _keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{name} requires exactly {sorted(expected)}")


def _write(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    _keys(plan, ("schema", "profile", "purpose", "raw_root", "input_env", "build_manifest",
                 "inputs", "frequencies_hz", "receiver_depths_m", "source", "target", "feature"), "plan")
    if plan["schema"] != SCHEMA or plan["profile"] not in ("gate", "formal") or not plan["purpose"]:
        raise ValueError("Unknown LD study schema/profile or empty purpose")
    if plan["frequencies_hz"] != FREQUENCIES or plan["receiver_depths_m"] != DEPTHS or plan["feature"] != FEATURE:
        raise ValueError("LD study requires the declared nine frequencies, geometry and K1 processing")
    source, target = plan["source"], plan["target"]
    _keys(source, ("depths_m", "range_first_km", "range_last_km", "range_count", "validation_modulus", "validation_remainder"), "source")
    _keys(target, ("event", "seconds", "test_modulus", "test_remainder", "validation_modulus", "validation_remainder", "train_count", "seed", "label_origin"), "target")
    expected_source = {"depths_m": [4, 5, 6, 7, 8, 9, 10], "range_first_km": 1., "range_last_km": 10.,
                       "range_count": 7590 if plan["profile"] == "formal" else 11,
                       "validation_modulus": 10, "validation_remainder": 5}
    expected_target = {"event": "S5", "seconds": 3300 if plan["profile"] == "formal" else 60,
                       "test_modulus": 10, "test_remainder": 9, "validation_modulus": 10,
                       "validation_remainder": 9, "train_count": 364 if plan["profile"] == "formal" else 12,
                       "seed": 2026, "label_origin": "J131 23:15; Sproul-to-VLA ship-range proxy; linear at window center"}
    if source != expected_source or target != expected_target:
        raise ValueError("Unreviewed source grid or target partition; choose the fixed gate/formal plan")
    for key in ("raw_root", "input_env", "build_manifest"):
        if not isinstance(plan[key], str) or not Path(plan[key]).is_absolute():
            raise ValueError(f"{key} must be an absolute path")
    if not isinstance(plan["inputs"], dict) or any(not Path(p).is_absolute() or not isinstance(s, str) or re.fullmatch(r"[0-9a-f]{64}", s) is None for p, s in plan["inputs"].items()):
        raise ValueError("inputs must be absolute paths mapped to SHA256")
    return plan


def partitions(plan):
    """Use indices only: labels/features cannot influence the selection."""
    t = plan["target"]
    all_rows = np.arange(t["seconds"], dtype=np.int64)
    test = all_rows[all_rows % t["test_modulus"] == t["test_remainder"]]
    candidate = all_rows[all_rows % t["test_modulus"] != t["test_remainder"]]
    rows = np.arange(len(candidate), dtype=np.int64)
    val = rows[rows % t["validation_modulus"] == t["validation_remainder"]]
    pool = rows[rows % t["validation_modulus"] != t["validation_remainder"]]
    train = np.sort(np.random.Generator(np.random.PCG64(t["seed"])).choice(pool, t["train_count"], replace=False))
    unused = np.setdiff1d(pool, train)
    source = plan["source"]
    groups = [f"range-{j:05d}" for j in range(source["range_count"])]
    val_groups = [g for j, g in enumerate(groups) if j % source["validation_modulus"] == source["validation_remainder"] and j not in (0, len(groups)-1)]
    val_set = set(val_groups)
    return {"target_original_rows": candidate.tolist(), "heldout_original_rows": test.tolist(),
            "target_train_rows": train.tolist(), "target_validation_rows": val.tolist(),
            "target_unused_rows": unused.tolist(),
            "source_groups": {"coordinate_group_ids": groups * len(source["depths_m"]),
                              "train_group_ids": [g for g in groups if g not in val_set], "validation_group_ids": val_groups}}


def verify_inputs(plan, inputs=None):
    if inputs is not None and inputs != plan["inputs"]:
        raise ValueError("Outer pinned inputs differ from the data plan")
    root = Path(plan["raw_root"]) / "Origindata"
    required = {str(root / "positions/positions_vla.txt"), str(root / "events/range/RangeEventS5/SproulToVLA.S5.txt")}
    required |= {str(root / f"events/S5/vla_matfiles/S5_VLA_NO_{i}.mat") for i in range(1, 22)}
    required |= {plan["input_env"], plan["build_manifest"]}
    # Authenticate the manifest before following any of its referenced paths.
    if plan["inputs"].get(plan["build_manifest"]) != sha256_file(plan["build_manifest"]):
        raise ValueError("Build manifest SHA mismatch")
    build = json.loads(Path(plan["build_manifest"]).read_text())
    for item in [build["source_manifest"], *build["binaries"].values()]:
        required.add(item["path"])
        if plan["inputs"].get(item["path"]) != item["sha256"]:
            raise ValueError("Build dependency SHA missing from study plan")
    if required != set(plan["inputs"]):
        raise ValueError("Pinned input set differs from actual raw/environment/toolchain dependencies")
    for path, expected in plan["inputs"].items():
        if sha256_file(path) != expected:
            raise ValueError(f"Input SHA mismatch: {path}")


def _source_plan(plan, split, output):
    folder = output / "acoustic-inputs"
    folder.mkdir()
    src = plan["source"]
    # Explicit round-trippable km values avoid hidden FIELD grid reconstruction.
    ranges_km = np.linspace(src["range_first_km"], src["range_last_km"], src["range_count"])
    depths = src["depths_m"]
    lines = Path(plan["input_env"]).read_text().splitlines()
    if lines[-4].strip() != "100" or lines[-3].strip() != "2 200 /" or lines[-2].strip() != "21":
        raise ValueError("Pinned original ENV tail differs from reviewed source/receiver layout")
    original_receivers = [float(v) for v in lines[-1].split()]
    if original_receivers != plan["receiver_depths_m"]:
        raise ValueError("Original ENV receiver geometry differs from plan")
    lines[-4], lines[-3] = str(len(depths)), " ".join(map(str, depths)) + " /"
    flp = folder / "ld2022.flp"
    flp.write_text("'LD2022 explicit reconstructed range grid'\n'RAO'\n9999\n1\n0.0 /\n"
                   + str(len(ranges_km)) + "\n" + " ".join(format(x, ".17g") for x in ranges_km) + "\n"
                   + str(len(depths)) + "\n" + " ".join(map(str, depths)) + "\n21\n"
                   + " ".join(map(str, plan["receiver_depths_m"])) + "\n21\n0.0 /\n")
    frequencies = []
    for frequency in plan["frequencies_hz"]:
        env = folder / f"frequency-{frequency}.env"
        lines[1] = str(frequency)
        env.write_text("\n".join(lines) + "\n")
        frequencies.append({"frequency_hz": frequency, "env_path": str(env), "env_sha256": sha256_file(env),
                            "flp_path": str(flp), "flp_sha256": sha256_file(flp)})
    result = {"schema": PLAN_SCHEMA, "pack": "base_pack", "purpose": plan["purpose"],
              "domain": {"id": "ld2022-" + plan["profile"] + "-source", "role": "standard",
                         "environment_id": "swellex3-reconstructed-ld2022"},
              "toolchain": {"build_manifest": plan["build_manifest"], "build_manifest_sha256": plan["inputs"][plan["build_manifest"]]},
              "frequencies": frequencies,
              "axes": {"source_depths_m": depths, "ranges_m": (ranges_km * 1000.).tolist(),
                       "receiver_depths_m": plan["receiver_depths_m"], "element_idx": list(range(1, 22))},
              "partition_groups": split["source_groups"], "runtime": {"timeout_s": 600., "max_pressure_values": 2500000}}
    path = output / "source-plan.json"
    _write(path, result)
    return path


def _write_measured(path, rows, pressure, windows, loaded, plan, split, heldout):
    pair_i, pair_j = pair_indices(21, diagonal=True)
    idx = np.asarray(rows, dtype=np.int64)
    with create_h5(path, "SCM", idx, windows, loaded, FREQUENCIES, 231, pair_i, pair_j) as h5:
        h5["X"][:] = pressure_to_scm(pressure[idx])
        h5.attrs.update(pack="base_pack", method="SCM", study="ld2022", role="heldout" if heldout else "finetune",
                        label_definition=plan["target"]["label_origin"], processing_json=json.dumps(plan["feature"]))
        h5.create_dataset("pressure", data=pressure[idx])
        if not heldout:
            for name in ("train", "validation", "unused"):
                h5.create_dataset(f"split/{name}_indices", data=np.asarray(split[f"target_{name}_rows"], dtype=np.int64))
        signature = read_input_signature(h5, (2, 231, 9), "SCM")
        h5.attrs["input_signature_json"] = json.dumps(signature)
        h5.create_dataset("provenance/input_files_json", data=json.dumps(loaded["input_files"]))
    return {"path": str(path), "sha256": sha256_file(path), "input_signature": signature}


def generate_ld2022(plan_path: Path, output_dir: Path, *, inputs: dict[str, str] | None = None) -> dict:
    """Create a fresh complete bank; holdout never informs plans or fit metadata."""
    plan_path, output = Path(plan_path).resolve(), Path(output_dir).resolve()
    plan = load_plan(plan_path)
    output.mkdir(exist_ok=False)
    report = {"schema": "swellex-ld2022-data-result-v1", "status": "RUNNING", "profile": plan["profile"],
              "plan_sha256": sha256_file(plan_path), "inputs": plan["inputs"]}
    try:
        shutil.copyfile(plan_path, output / "data-plan.json")
        verify_inputs(plan, inputs)
        split = partitions(plan)
        _write(output / "partitions.json", split)  # Before loading features or labels.
        loaded = load_inputs(Path(plan["raw_root"]), {"dataset": {"event_name": "S5", "signal_centering": "none"}}, methods=("SCM",))
        if loaded["depths"].tolist() != plan["receiver_depths_m"]:
            raise ValueError("Measured receiver geometry differs from the pinned plan")
        range_path = Path(loaded["range_path"])
        first = range_path.read_text().splitlines()[1].split()
        if first[:3] != ["131", "23:15", "0"] or loaded["range_times"][0] != 0:
            raise ValueError("S5 range table origin is not J131 23:15, duration zero")
        n = plan["target"]["seconds"]
        if loaded["signal"].shape[1] < n * 1500:
            raise ValueError("S5 recording shorter than the declared first-window interval")
        windows = segments(loaded["signal"], 1500, 1., 1., 0., n-1., loaded["range_times"], loaded["ranges"])
        if len(windows["start"]) != n or not np.all(windows["valid"]):
            raise ValueError("Range coverage does not cover every requested window center")
        pressure = np.empty((n, 21, 9), dtype=np.complex128)
        for row in range(n):
            pressure[row] = np.fft.rfft(loaded["signal"][:, row*1500:(row+1)*1500], axis=1)[:, FREQUENCIES]
        del loaded["signal"]
        target = _write_measured(output / "target.h5", split["target_original_rows"], pressure, windows, loaded, plan, split, False)
        heldout = _write_measured(output / "heldout.h5", split["heldout_original_rows"], pressure, windows, loaded, plan, split, True)
        target.update(train_rows=split["target_train_rows"], validation_rows=split["target_validation_rows"], unused_rows=split["target_unused_rows"])
        heldout["rows"] = list(range(len(split["heldout_original_rows"])))
        del pressure
        source_manifest = build_bank(_source_plan(plan, split, output), output / "source")
        with h5py.File(source_manifest["h5_path"], "r") as h5:
            source = {"path": source_manifest["h5_path"], "sha256": source_manifest["h5_sha256"],
                      "input_signature": source_manifest["input_signature"],
                      "train_rows": h5["split/train_indices"][:].tolist(), "validation_rows": h5["split/validation_indices"][:].tolist()}
        if source["input_signature"] != target["input_signature"] or source["input_signature"] != heldout["input_signature"]:
            raise ValueError("Source/target/heldout axes are not identical")
        verify_inputs(plan, inputs)
        if sha256_file(plan_path) != report["plan_sha256"]:
            raise ValueError("Data plan changed during generation")
        report.update(status="PASS", source=source, target=target, heldout=heldout,
                      partitions_sha256=sha256_file(output / "partitions.json"),
                      sample_counts={"source": source_manifest["sample_count"], "source_train": len(source["train_rows"]),
                                     "source_validation": len(source["validation_rows"]), "target_train": len(target["train_rows"]),
                                     "target_validation": len(target["validation_rows"]), "target_unused": len(target["unused_rows"]), "heldout": len(heldout["rows"])})
    except Exception as exc:
        report.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _write(output / "data-result.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    result = generate_ld2022(args.plan, args.output_dir)
    print(json.dumps({"status": result["status"], "sample_counts": result["sample_counts"]}))


if __name__ == "__main__":
    main()
