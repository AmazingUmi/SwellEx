"""Full MTCL source ensemble and leakage-free S5 transfer data reconstruction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import h5py
import numpy as np

from scripts.data_processing.feature_math import pair_indices
from scripts.data_processing.generation_core import create_h5, load_inputs
from scripts.data_processing.input_contract import read_input_signature
from scripts.data_processing.kraken import sha256_file
from scripts.data_processing.ld2022_study import DEPTHS, verify_inputs
from scripts.data_processing.mtcl2026_physics import FREQUENCIES, BOUNDS, build_ensemble, write_json
from scripts.data_processing.simulation_bank import pressure_to_scm

SCHEMA = "swellex-mtcl2026-data-plan-v1"
FEATURE = {"sample_rate_hz": 1500, "window_s": 2, "hop_s": 1, "fft_window": "kaiser",
           "kaiser_beta": 8.6, "window_normalization": "L2", "centering": "none", "snapshots": 1,
           "doppler_search_bins": [-1, 0, 1], "doppler_selection": "one bin per nominal tone maximizing summed array power",
           "pressure_convention": "numpy positive-frequency FFT; exp(+i omega t)",
           "normalization": "per-frequency pressure L2 then p p^H", "noise": "none added"}


def _keys(value, required, name):
    if not isinstance(value, dict) or set(value) != set(required):
        raise ValueError(f"{name} requires exactly {sorted(required)}")


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    _keys(plan, ("schema", "profile", "purpose", "raw_root", "input_env", "build_manifest", "inputs",
                 "frequencies_hz", "receiver_depths_m", "source", "target", "feature", "pairs"), "plan")
    if plan["schema"] != SCHEMA or plan["profile"] not in ("formal", "gate") or not isinstance(plan["purpose"], str) or not plan["purpose"]:
        raise ValueError("Invalid MTCL study identity")
    formal = plan["profile"] == "formal"
    expected_source = {"depths_m": list(range(5, 201, 5)) if formal else [5, 10, 50, 100],
                       "range_first_km": 1., "range_step_km": .01, "range_count": 901 if formal else 11,
                       "environment_count": 32 if formal else 2, "environment_seed": 2026,
                       "environment_assignment": "range_index modulo environment_count",
                       "distribution": "independent uniform layer-level draws", "perturbation_bounds": BOUNDS,
                       "validation_modulus": 10, "validation_remainder": 5}
    expected_target = {"event": "S5", "intervals_s": [[1, 1021], [1321, 2280], [2341, 3300], [3600, 4500]] if formal else [[1, 91]],
                       "interval_convention": "half-open absolute recording seconds", "block_s": 30,
                       "block_modulus": 10, "test_remainder": 0, "validation_remainder": 1,
                       "boundary_policy": "drop any 2s window crossing its 30s partition block",
                       "label_origin": "J131 23:15; Sproul-to-VLA ship-range proxy; linear at window center"}
    expected_pairs = {"seed": 2026, "range_neighborhood_km": .03, "depth_neighborhood_m": 25.,
                      "positive_fraction": .5, "pairs_per_standard_sample": 1,
                      "sampling": "uniform within same partition and label class; fixed before training"}
    for key, expected in (("source", expected_source), ("target", expected_target), ("pairs", expected_pairs),
                          ("feature", FEATURE), ("frequencies_hz", FREQUENCIES), ("receiver_depths_m", DEPTHS)):
        if json.dumps(plan[key], sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(f"Unreviewed MTCL {key} configuration")
    for key in ("raw_root", "input_env", "build_manifest"):
        if not isinstance(plan[key], str) or not Path(plan[key]).is_absolute():
            raise ValueError(f"{key} must be an absolute path")
    if not isinstance(plan["inputs"], dict) or len(plan["inputs"]) != 28:
        raise ValueError("Study requires the 28 pinned raw/environment/toolchain inputs")
    return plan


def time_partition(plan):
    """Assign whole time blocks before constructing overlapping feature windows."""
    t = plan["target"]
    starts, roles, group_ids, dropped = [], [], [], []
    for interval, (left, right) in enumerate(t["intervals_s"]):
        for start in range(left, right-1):
            block = (start-left)//t["block_s"]
            block_stop = min(right, left+(block+1)*t["block_s"])
            if start+2 > block_stop:
                dropped.append(start)
                continue
            remainder = block % t["block_modulus"]
            role = "heldout" if remainder == t["test_remainder"] else "validation" if remainder == t["validation_remainder"] else "train"
            starts.append(start); roles.append(role); group_ids.append(f"interval-{interval}-block-{block}")
    target = [i for i, role in enumerate(roles) if role != "heldout"]
    heldout = [i for i, role in enumerate(roles) if role == "heldout"]
    return {"window_starts_s": starts, "window_roles": roles, "window_groups": group_ids, "dropped_window_starts_s": dropped,
            "target_original_rows": target, "heldout_original_rows": heldout,
            "target_train_rows": [j for j, i in enumerate(target) if roles[i] == "train"],
            "target_validation_rows": [j for j, i in enumerate(target) if roles[i] == "validation"]}


def source_groups(plan):
    n = plan["source"]["range_count"]
    groups = [f"range-{i:05d}" for i in range(n)]
    val = [g for i, g in enumerate(groups) if i % 10 == 5 and i not in (0, n-1)]
    return {"coordinate_group_ids": groups*len(plan["source"]["depths_m"]),
            "train_group_ids": [g for g in groups if g not in set(val)], "validation_group_ids": val}


def source_pairs(plan, groups):
    """Exactly balanced pairs; pair labels match the training float32 predicate."""
    ns, nr = len(plan["source"]["depths_m"]), plan["source"]["range_count"]
    ranges = np.tile(1.+np.arange(nr)*.01, ns).astype(np.float32)
    depths = np.repeat(plan["source"]["depths_m"], nr).astype(np.float32)
    rng = np.random.Generator(np.random.PCG64(plan["pairs"]["seed"]))
    result = {}
    for part in ("train", "validation"):
        allowed = set(groups[part+"_group_ids"])
        rows = np.asarray([i for i, g in enumerate(groups["coordinate_group_ids"]) if g in allowed], dtype=np.int64)
        if len(rows) % 2 or not len(rows):
            raise ValueError("Each partition requires an even nonzero pair count")
        positive = np.zeros(len(rows), dtype=bool)
        positive[rng.permutation(len(rows))[:len(rows)//2]] = True
        partners = []
        for row, want in zip(rows, positive):
            # Candidate enumeration is bounded by one bank (36,040), not its Cartesian product.
            near = (np.abs(ranges[rows]-ranges[row]) <= np.float32(.03)) & (np.abs(depths[rows]-depths[row]) <= np.float32(25.))
            candidates = rows[near if want else ~near]
            if not len(candidates):
                raise ValueError("No partner for required spatial pair label in this partition")
            partners.append(int(rng.choice(candidates)))
        result[part] = {"standard_rows": rows.tolist(), "perturbed_rows": partners,
                        "positive_labels": positive.astype(int).tolist(), "positive_count": int(positive.sum()), "negative_count": int((~positive).sum())}
    return result


def extract_pressure(signal, starts, beta=8.6):
    """K=1; one coherent array vector from a common Doppler-selected FFT bin."""
    window = np.kaiser(3000, beta)
    window /= np.linalg.norm(window)
    candidates = np.asarray(FREQUENCIES)[:, None]*2 + np.asarray([-1, 0, 1])[None, :]
    pressure = np.empty((len(starts), 21, 12), dtype=np.complex128)
    selected = np.empty((len(starts), 12), dtype=np.int64)
    for index, start in enumerate(starts):
        block = signal[:, int(start)*1500:int(start)*1500+3000]
        if block.shape != (21, 3000):
            raise ValueError("Requested window outside 21-channel signal")
        spectrum = np.fft.rfft(block*window[None, :], axis=1)
        power = np.sum(np.abs(spectrum[:, candidates])**2, axis=0)
        bins = candidates[np.arange(12), np.argmax(power, axis=1)]
        pressure[index], selected[index] = spectrum[:, bins], bins
    return pressure, selected


def _measured(path, rows, pressure, selected, windows, loaded, plan, split, heldout):
    idx = np.asarray(rows, dtype=np.int64)
    pi, pj = pair_indices(21, diagonal=True)
    with create_h5(path, "SCM", idx, windows, loaded, FREQUENCIES, 231, pi, pj) as h5:
        h5["X"][:] = pressure_to_scm(pressure[idx])
        h5.create_dataset("pressure", data=pressure[idx])
        h5.create_dataset("frequency/selected_fft_bin_zero_based", data=selected[idx])
        h5.create_dataset("frequency/selected_frequency_hz", data=selected[idx]/2.)
        h5.attrs.update(pack="base_pack", method="SCM", study="mtcl2026", role="heldout" if heldout else "finetune",
                        label_definition=plan["target"]["label_origin"], processing_json=json.dumps(plan["feature"]),
                        frequency_axis_definition="nominal source tones; Doppler selected bins retained per sample")
        h5.create_dataset("split/block_id", data=np.asarray(split["window_groups"], dtype=object)[idx].reshape(-1, 1), dtype=h5py.string_dtype("utf-8"))
        if not heldout:
            for name in ("train", "validation"):
                h5.create_dataset("split/"+name+"_indices", data=np.asarray(split["target_"+name+"_rows"], dtype=np.int64))
        signature = read_input_signature(h5, (2, 231, 12), "SCM")
        h5.attrs["input_signature_json"] = json.dumps(signature)
        h5.create_dataset("provenance/input_files_json", data=json.dumps(loaded["input_files"]))
    return {"path": str(path), "sha256": sha256_file(path), "input_signature": signature}


def generate_mtcl2026(plan_path, output_dir, *, inputs=None):
    plan_path, output = Path(plan_path).resolve(), Path(output_dir).resolve()
    plan = load_plan(plan_path)
    output.mkdir(exist_ok=False)
    result = {"schema": "swellex-mtcl2026-data-result-v1", "status": "RUNNING", "profile": plan["profile"],
              "plan_sha256": sha256_file(plan_path), "inputs": plan["inputs"]}
    try:
        shutil.copyfile(plan_path, output / "data-plan.json")
        verify_inputs(plan, inputs)
        split, groups = time_partition(plan), source_groups(plan)
        pairs = source_pairs(plan, groups)
        write_json(output / "partitions.json", {"measured": split, "source_groups": groups, "source_pairs": pairs})
        loaded = load_inputs(plan["raw_root"], {"dataset": {"event_name": "S5", "signal_centering": "none"}}, methods=("SCM",))
        if loaded["depths"].tolist() != DEPTHS or Path(loaded["range_path"]).read_text().splitlines()[1].split()[:3] != ["131", "23:15", "0"]:
            raise ValueError("S5 geometry or absolute label origin differs from plan")
        starts = np.asarray(split["window_starts_s"], dtype=np.float64)
        labels = np.interp(starts+1, loaded["range_times"], loaded["ranges"], left=np.nan, right=np.nan)
        if not np.all(np.isfinite(labels)):
            raise ValueError("Range table does not cover window centers")
        windows = {"labels": labels, "valid": np.ones(len(starts), dtype=bool), "start": starts, "center": starts+1, "stop": starts+2,
                   "sample_start": (starts*1500).astype(np.int64), "sample_stop": ((starts+2)*1500).astype(np.int64)}
        pressure, selected = extract_pressure(loaded["signal"], starts)
        del loaded["signal"]
        target = _measured(output / "target.h5", split["target_original_rows"], pressure, selected, windows, loaded, plan, split, False)
        heldout = _measured(output / "heldout.h5", split["heldout_original_rows"], pressure, selected, windows, loaded, plan, split, True)
        target.update(train_rows=split["target_train_rows"], validation_rows=split["target_validation_rows"], unused_rows=[])
        heldout["rows"] = list(range(len(split["heldout_original_rows"])))
        del pressure
        standard, perturbed, pair_manifest = build_ensemble(plan, output / "simulation", groups)
        artifacts = {}
        for role, bank in (("standard", standard), ("perturbed", perturbed)):
            artifacts[role] = {"path": bank["h5_path"], "sha256": bank["h5_sha256"], "input_signature": bank["input_signature"],
                               "train_rows": pairs["train"][role+"_rows"], "validation_rows": pairs["validation"][role+"_rows"]}
        if any(a["input_signature"] != target["input_signature"] for a in artifacts.values()) or heldout["input_signature"] != target["input_signature"]:
            raise ValueError("MTCL nominal physical axes differ across domains")
        verify_inputs(plan, inputs)
        if sha256_file(plan_path) != result["plan_sha256"]:
            raise ValueError("Plan changed during generation")
        result.update(status="PASS", **artifacts, target=target, heldout=heldout, pair_manifest=pair_manifest,
                      partitions_sha256=sha256_file(output / "partitions.json"),
                      sample_counts={"standard": standard["sample_count"], "perturbed": perturbed["sample_count"],
                                     "source_train_pairs": len(pairs["train"]["standard_rows"]), "source_validation_pairs": len(pairs["validation"]["standard_rows"]),
                                     "environment_count": plan["source"]["environment_count"], "target_train": len(target["train_rows"]),
                                     "target_validation": len(target["validation_rows"]), "target_unused": 0, "heldout": len(heldout["rows"]),
                                     "purged_boundary_windows": len(split["dropped_window_starts_s"])})
    except Exception as exc:
        result.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "data-result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = generate_mtcl2026(args.plan, args.output_dir)
    print(json.dumps({"status": result["status"], "sample_counts": result["sample_counts"]}))


if __name__ == "__main__":
    main()
