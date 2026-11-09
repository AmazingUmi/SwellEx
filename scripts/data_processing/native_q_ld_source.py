"""Pure simulation LD-Q source bank, fixed independently of measured samples.

This source study has no recording inputs or target-label fitting. It reuses the
verified acoustic input constructor, but leaves the original LD2022 plan intact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil

import h5py

from scripts.data_processing.kraken import sha256_file
from scripts.data_processing.ld2022_study import DEPTHS, FREQUENCIES, _source_plan
from scripts.data_processing.simulation_bank import build_bank

SCHEMA = "swellex-nativeq-ld-source-data-plan-v1"
CLASS_GRID = {"first": .5, "last": 10., "count": 165, "construction": "torch.linspace float32"}


def _write(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    required = {"schema", "profile", "purpose", "input_env", "build_manifest", "inputs",
                "frequencies_hz", "receiver_depths_m", "source", "class_grid_km"}
    if not isinstance(plan, dict) or set(plan) != required:
        raise ValueError("Native-Q LD source plan has missing/unknown fields")
    if plan["schema"] != SCHEMA or plan["profile"] not in ("gate", "formal") or not isinstance(plan["purpose"], str) or not plan["purpose"]:
        raise ValueError("Invalid native-Q LD study identity")
    expected = {"depths_m": [4, 5, 6, 7, 8, 9, 10], "range_first_km": .5, "range_last_km": 10.,
                "range_count": 7590 if plan["profile"] == "formal" else 11,
                "validation_modulus": 10, "validation_remainder": 5}
    for key, value in (("source", expected), ("class_grid_km", CLASS_GRID), ("frequencies_hz", FREQUENCIES), ("receiver_depths_m", DEPTHS)):
        if json.dumps(plan[key], sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"Unreviewed native-Q LD {key}")
    for key in ("input_env", "build_manifest"):
        if not isinstance(plan[key], str) or not Path(plan[key]).is_absolute():
            raise ValueError(f"{key} must be absolute")
    if not isinstance(plan["inputs"], dict) or len(plan["inputs"]) != 5:
        raise ValueError("Pure simulation requires exactly five environment/toolchain inputs")
    if any(not Path(p).is_absolute() or not isinstance(s, str) or re.fullmatch(r"[0-9a-f]{64}", s) is None for p, s in plan["inputs"].items()):
        raise ValueError("Invalid pinned input path/SHA256")
    return plan


def verify_inputs(plan, inputs=None):
    if inputs is not None and inputs != plan["inputs"]:
        raise ValueError("Outer pinned source inputs differ from data plan")
    build_path = plan["build_manifest"]
    if plan["inputs"].get(build_path) != sha256_file(build_path):
        raise ValueError("Build manifest SHA mismatch")
    build = json.loads(Path(build_path).read_text())
    required = {plan["input_env"], build_path}
    for item in [build["source_manifest"], *build["binaries"].values()]:
        required.add(item["path"])
        if plan["inputs"].get(item["path"]) != item["sha256"]:
            raise ValueError("Toolchain dependency missing or changed")
    if required != set(plan["inputs"]):
        raise ValueError("Input set is not exactly the acoustic environment and solver toolchain")
    for path, digest in plan["inputs"].items():
        if sha256_file(path) != digest:
            raise ValueError(f"Pinned source input SHA mismatch: {path}")


def partition_groups(plan):
    n = plan["source"]["range_count"]
    groups = [f"range-{i:05d}" for i in range(n)]
    validation = [g for i, g in enumerate(groups) if i % 10 == 5 and i not in (0, n-1)]
    validation_set = set(validation)
    return {"coordinate_group_ids": groups*len(plan["source"]["depths_m"]),
            "train_group_ids": [g for g in groups if g not in validation_set], "validation_group_ids": validation}


def generate_ld_q_source(plan_path, output_dir, *, inputs=None):
    plan_path, output = Path(plan_path).resolve(), Path(output_dir).resolve()
    plan = load_plan(plan_path)
    output.mkdir(exist_ok=False)
    result = {"schema": "swellex-nativeq-ld-source-data-result-v1", "status": "RUNNING",
              "profile": plan["profile"], "plan_sha256": sha256_file(plan_path), "inputs": plan["inputs"]}
    try:
        shutil.copyfile(plan_path, output / "data-plan.json")
        verify_inputs(plan, inputs)
        groups = partition_groups(plan)
        _write(output / "partitions.json", {"source_groups": groups, "class_grid_km": CLASS_GRID})
        generated = _source_plan(plan, {"source_groups": groups}, output)
        bank_plan = json.loads(generated.read_text())
        bank_plan["domain"] = {"id": "native-q-ld-"+plan["profile"]+"-source", "role": "standard",
                               "environment_id": "swellex3-native-q-ld-range-0.5-to-10"}
        bank_plan_path = output / "native-q-bank-plan.json"
        _write(bank_plan_path, bank_plan)
        bank = build_bank(bank_plan_path, output / "source")
        with h5py.File(bank["h5_path"], "r") as h5:
            if "time" in h5:
                raise ValueError("Pure simulation source must not fabricate a measured timeline")
            train = h5["split/train_indices"][:].tolist()
            validation = h5["split/validation_indices"][:].tolist()
            labels = h5["y_range_km"][:].reshape(-1)
            if float(labels[train].min()) != .5 or float(labels[train].max()) != 10.:
                raise ValueError("Training support must retain both frozen class-grid endpoints")
        verify_inputs(plan, inputs)
        if sha256_file(plan_path) != result["plan_sha256"]:
            raise ValueError("Source study plan changed during generation")
        result.update(status="PASS", source={"path": bank["h5_path"], "sha256": bank["h5_sha256"],
                      "input_signature": bank["input_signature"], "train_rows": train, "validation_rows": validation},
                      sample_counts={"source": bank["sample_count"], "source_train": len(train), "source_validation": len(validation)})
    except Exception as exc:
        result.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _write(output / "data-result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    result = generate_ld_q_source(args.plan, args.output_dir)
    print(json.dumps({"status": result["status"], "sample_counts": result["sample_counts"]}))


if __name__ == "__main__":
    main()
