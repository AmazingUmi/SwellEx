"""Pinned MTCL2026 environmental ensemble, retaining one sample per coordinate.

The table supplies bounds, not a probability law or draw granularity. Independent
uniform layer-level draws and 32 interleaved range groups are explicit adapters.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import h5py
import numpy as np

from scripts.data_processing.kraken import sha256_file
from scripts.data_processing.simulation_bank import build_bank, pair_banks, PLAN_SCHEMA

FREQUENCIES = [49, 64, 79, 94, 112, 130, 148, 166, 201, 235, 283, 338]
BOUNDS = {"water_cp_fraction": .05, "sediment_cp_fraction": .05, "mudstone_cp_fraction": .05,
          "sediment_rho_fraction": .05, "mudstone_rho_fraction": .05,
          "sediment_attenuation_offset": .05, "sediment_thickness_offset_m": 2.35,
          "mudstone_thickness_offset_m": 20.}


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def environmental_draws(count, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    return [{name: float(rng.uniform(-bound, bound)) for name, bound in BOUNDS.items()} for _ in range(count)]


def render_environment(template, frequency, depths, receivers, draw):
    """Retain measured water SSP shape, change common layer speeds coherently."""
    if set(draw) != set(BOUNDS) or any(not np.isfinite(v) or abs(v) > BOUNDS[k] for k, v in draw.items()):
        raise ValueError("Environmental draw outside declared Table 1 bounds")
    lines = Path(template).read_text().splitlines()
    second = next(i for i, line in enumerate(lines) if line.startswith("100 0 240"))
    if lines[2].split("!")[0].strip() != "3" or lines[4].split("!")[0].split() != ["1000", "0", "216.5"]:
        raise ValueError("Template differs from reviewed three-layer acoustic profile")
    water = []
    for line in lines[5:second]:
        fields = line.split("!")[0].replace("/", "").split()
        if len(fields) != 2:
            raise ValueError("Unexpected water SSP record")
        z, cp = map(float, fields)
        water.append(f"{z:.17g} {cp * (1 + draw['water_cp_fraction']):.17g} /")
    if float(water[-1].split()[0]) != 216.5:
        raise ValueError("Water profile does not reach 216.5 m")
    sedbottom = 216.5 + 23.5 + draw["sediment_thickness_offset_m"]
    mudbottom = sedbottom + 800. + draw["mudstone_thickness_offset_m"]
    sediment_rho = 1.76 * (1 + draw["sediment_rho_fraction"])
    mud_rho = 2.06 * (1 + draw["mudstone_rho_fraction"])
    sediment_atten = .2 + draw["sediment_attenuation_offset"]
    sedcp = 1 + draw["sediment_cp_fraction"]
    mudcp = 1 + draw["mudstone_cp_fraction"]
    result = ["'MTCL2026 explicit reconstructed environment'", str(frequency), "3", "'CVF'", "1000 0 216.5", *water,
              f"100 0 {sedbottom:.17g}", f"216.5 {1572.3*sedcp:.17g} 0 {sediment_rho:.17g} {sediment_atten:.17g} 0",
              f"{sedbottom:.17g} {1593.*sedcp:.17g} 0 {sediment_rho:.17g} {sediment_atten:.17g} 0",
              f"1500 0 {mudbottom:.17g}", f"{sedbottom:.17g} {1881.*mudcp:.17g} 0 {mud_rho:.17g} .06 0",
              f"{mudbottom:.17g} {3245.*mudcp:.17g} 0 {mud_rho:.17g} .06 0", "'A' 0",
              f"{mudbottom:.17g} 5200 0 2.66 .02 0", "100 1650", "10", str(len(depths)),
              " ".join(map(str, depths)) + " /", str(len(receivers)), " ".join(map(str, receivers))]
    return "\n".join(result) + "\n"


def _bank(plan, output, name, role, draw, range_ids, all_ranges_km, groups):
    folder = output / (name + "-inputs")
    folder.mkdir()
    depths, receivers = plan["source"]["depths_m"], plan["receiver_depths_m"]
    ranges_km = all_ranges_km[range_ids]
    selected_groups = [f"range-{j:05d}" for j in range_ids]
    flp = folder / "field.flp"
    flp.write_text("'MTCL2026 explicit coordinates'\n'RAO'\n9999\n1\n0.0 /\n" + str(len(ranges_km)) + "\n"
                   + " ".join(format(v, ".17g") for v in ranges_km) + "\n" + str(len(depths)) + "\n"
                   + " ".join(map(str, depths)) + "\n21\n" + " ".join(map(str, receivers)) + "\n21\n0.0 /\n")
    frequency_rows = []
    for frequency in FREQUENCIES:
        env = folder / f"{frequency}.env"
        env.write_text(render_environment(plan["input_env"], frequency, depths, receivers, draw))
        frequency_rows.append({"frequency_hz": frequency, "env_path": str(env), "env_sha256": sha256_file(env),
                               "flp_path": str(flp), "flp_sha256": sha256_file(flp)})
    valid_groups = set(selected_groups)
    bank_plan = {"schema": PLAN_SCHEMA, "pack": "base_pack", "purpose": plan["purpose"],
                 "domain": {"id": name, "role": role, "environment_id": name + "-environment"},
                 "toolchain": {"build_manifest": plan["build_manifest"], "build_manifest_sha256": plan["inputs"][plan["build_manifest"]]},
                 "frequencies": frequency_rows,
                 "axes": {"source_depths_m": depths, "ranges_m": (ranges_km*1000).tolist(), "receiver_depths_m": receivers, "element_idx": list(range(1, 22))},
                 "partition_groups": {"coordinate_group_ids": selected_groups*len(depths),
                                      "train_group_ids": [g for g in groups["train_group_ids"] if g in valid_groups],
                                      "validation_group_ids": [g for g in groups["validation_group_ids"] if g in valid_groups]},
                 "runtime": {"timeout_s": 600., "max_pressure_values": 2500000}}
    bank_path = folder / "plan.json"
    write_json(bank_path, bank_plan)
    return build_bank(bank_path, output / name)


def build_ensemble(plan, output, groups):
    """Generate a standard bank and a coordinate-complete multi-environment bank."""
    output = Path(output)
    output.mkdir()
    n_range = plan["source"]["range_count"]
    ranges = 1. + np.arange(n_range, dtype=np.float64)*.01
    zero = {name: 0. for name in BOUNDS}
    standard = _bank(plan, output, "standard", "standard", zero, np.arange(n_range), ranges, groups)
    count = plan["source"]["environment_count"]
    draws = environmental_draws(count, plan["source"]["environment_seed"])
    write_json(output / "environment-draws.json", {"bounds": BOUNDS, "distribution": "independent uniform offsets; common multiplier within each layer", "draws": draws})
    merged = output / "perturbed"
    merged.mkdir()
    target = merged / "bank.h5"
    # Copy metadata and bounded storage once; replace every feature/pressure row.
    shutil.copyfile(standard["h5_path"], target)
    n = len(plan["source"]["depths_m"])*n_range
    coverage = np.zeros(n, dtype=np.int64)
    manifests = []
    ensemble_plan = {"schema": "swellex-mtcl2026-ensemble-v1", "study_plan": plan, "draws": draws,
                     "assignment": "range_index modulo environment_count", "partition_groups": groups}
    write_json(merged / "plan.json", ensemble_plan)
    ensemble_plan_sha = sha256_file(merged / "plan.json")
    with h5py.File(target, "r+") as h5:
        env_index = h5.create_dataset("simulation/environment_index", shape=(n, 1), dtype="int32")
        for index, draw in enumerate(draws):
            rids = np.arange(index, n_range, count)
            manifest = _bank(plan, output, f"environment-{index:03d}", "perturbed", draw, rids, ranges, groups)
            rows = (np.arange(len(plan["source"]["depths_m"]))[:, None]*n_range + rids[None, :]).reshape(-1)
            if np.any(coverage[rows]):
                raise ValueError("Environment assignment duplicates source coordinates")
            with h5py.File(manifest["h5_path"], "r") as part:
                if manifest["input_signature"] != standard["input_signature"]:
                    raise ValueError("Ensemble member changes input geometry/frequency axes")
                for key in ("y_range_km", "source_depth_m", "coordinate_id"):
                    if not np.array_equal(part[key][:], h5[key][rows]):
                        raise ValueError("Ensemble member coordinates differ from destination")
                h5["X"][rows] = part["X"][:]
                h5["pressure"][rows] = part["pressure"][:]
            coverage[rows] += 1
            env_index[rows, 0] = index
            manifests.append({"environment_index": index, "draw": draw, "global_rows": rows.tolist(),
                              "manifest_path": str(output / f"environment-{index:03d}/bank_manifest.json"),
                              "manifest_sha256": sha256_file(output / f"environment-{index:03d}/bank_manifest.json"), "bank": manifest})
        if not np.all(coverage == 1):
            raise ValueError("Every coordinate must have exactly one genuinely perturbed field")
        h5.attrs.update(domain_id="mtcl2026-perturbed-ensemble", domain_role="perturbed", environment_id="mtcl2026-uniform-layer-ensemble", plan_sha256=ensemble_plan_sha)
        h5["domain_id"][:] = np.full((n, 1), "mtcl2026-perturbed-ensemble", dtype=object)
        h5["provenance/plan_json"][()] = json.dumps(ensemble_plan)
        frequency_runs = [dict(row, environment_index=m["environment_index"], global_rows=m["global_rows"]) for m in manifests for row in m["bank"]["frequency_runs"]]
        h5["provenance/frequency_runs_json"][()] = json.dumps(frequency_runs)
        h5.create_dataset("provenance/ensemble_json", data=json.dumps(manifests), dtype=h5py.string_dtype("utf-8"))
        pressure_hash = hashlib.sha256()
        for start in range(0, n, 64):
            pressure_hash.update(np.asarray(h5["pressure"][start:start+64], dtype="<c8").tobytes())
    result = dict(standard)
    result.update(domain={"id": "mtcl2026-perturbed-ensemble", "role": "perturbed", "environment_id": "mtcl2026-uniform-layer-ensemble"},
                  h5_path=str(target), h5_sha256=sha256_file(target), pressure_content_sha256=pressure_hash.hexdigest(),
                  plan_sha256=ensemble_plan_sha, plan_original_path=str(merged / "plan.json"), frequency_runs=frequency_runs,
                  producer="native KRAKEN/FIELD environmental ensemble, exactly one draw per coordinate",
                  ensemble_members=manifests, environment_definition_sha256=[hashlib.sha256(json.dumps([m["bank"]["environment_definition_sha256"][f] for m in manifests]).encode()).hexdigest() for f in range(12)])
    result["implementation_sha256"] = dict(result["implementation_sha256"], mtcl2026_physics=sha256_file(Path(__file__)))
    write_json(merged / "bank_manifest.json", result)
    pair_dir = output / "paired"
    pair_banks(standard_manifest=output / "standard/bank_manifest.json", standard_manifest_sha256=sha256_file(output / "standard/bank_manifest.json"),
               perturbed_manifest=merged / "bank_manifest.json", perturbed_manifest_sha256=sha256_file(merged / "bank_manifest.json"), output_dir=pair_dir)
    return standard, result, {"path": str(pair_dir / "pair_manifest.json"), "sha256": sha256_file(pair_dir / "pair_manifest.json")}
