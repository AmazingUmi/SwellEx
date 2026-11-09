"""Summarize only explicitly ledgered academic-review runs, on haiqin.

Example ledger (JSON; architecture names, not checkpoint names)::

    {"schema_version": 1, "pack": "base_pack", "expected_slots": 59,
     "entries": [{"protocol": "Q1", "method": "SCM", "seed": 2026,
                  "run_id": "EXACT_RUN_ID", "expected_networks": ["NiuFNN"]}]}

Each entry may additionally pin expected_source_sha256 / expected_config_sha256.
The count must equal the complete explicit ledger; the abbreviated example must
be expanded before use. No historical run discovery, training, or plotting.
Run numerical aggregation in the frozen remote environment, never locally.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import sys

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.network_training.catalog import architecture_family, resolve_selection
from scripts.remote_workflow.model_plan import expected_phases
from scripts.remote_workflow.visualization.results import load_run

LFD_ALGORITHM_VERSION = "song2024_eq3_5_11_pressure_gl8_operators_v2"


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def read_json(path: Path, sources: dict, root: Path | None = None):
    if (not path.is_file() or path.is_symlink()
            or (root is not None and not path.resolve().is_relative_to(root.resolve()))):
        raise ValueError(f"Missing or external evidence: {path}")
    raw = path.read_bytes()
    sources[str(path.resolve())] = {"path": str(path.resolve()), "size_bytes": len(raw),
                                  "sha256": sha256(raw)}
    return json.loads(raw, object_pairs_hook=unique_object,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {value}")))


def validate_ledger(value: object) -> list[dict]:
    """Validate explicit identities without opening any run or computing metrics."""
    required_keys = {"schema_version", "pack", "expected_slots", "entries"}
    runner_metadata = {"attempts", "status", "predeclared_configs"}
    if not isinstance(value, dict) or not required_keys <= set(value) or set(value) - required_keys - runner_metadata:
        raise ValueError("Ledger requires schema_version, pack, expected_slots, entries; only runner attempts/status/predeclared_configs metadata are optional")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1 or value["pack"] != "base_pack":
        raise ValueError("Ledger must use schema_version=1 and pack=base_pack")
    if type(value["expected_slots"]) is not int or value["expected_slots"] < 1:
        raise ValueError("expected_slots must be a positive integer")
    entries = value["entries"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("Ledger entries must be nonempty")
    required = {"protocol", "method", "seed", "run_id", "expected_networks"}
    optional = {"expected_source_sha256", "expected_config_sha256", "excluded_networks"}
    seen, active_runs, excluded_seen, exclusions, slots = set(), {}, set(), [], 0
    for entry in entries:
        if not isinstance(entry, dict) or not required <= set(entry) or set(entry) - required - optional:
            raise ValueError("Ledger entry requires protocol, method, seed, run_id, expected_networks; only hash pins/excluded_networks are optional")
        protocol, method, seed, run_id = (entry[key] for key in ("protocol", "method", "seed", "run_id"))
        if protocol not in {"Q1", "Q2", "Q3", "Q4", "Q5"} or method not in {"SCM", "RBD"}:
            raise ValueError(f"Unknown protocol/method: {protocol}/{method}")
        if protocol == "Q5" and method != "RBD":
            raise ValueError("Q5 is the RBD carrier comparison")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+\-]*", run_id) or run_id in {".", ".."}:
            raise ValueError("run_id must be one literal directory name")
        networks = entry["expected_networks"]
        excluded = entry.get("excluded_networks", [])
        if not isinstance(excluded, list):
            raise ValueError("excluded_networks must be an explicit list")
        if (not isinstance(networks, list) or (not networks and not excluded) or any(not isinstance(n, str) for n in networks)
                or len(set(networks)) != len(networks)):
            raise ValueError("expected_networks must contain unique architecture names; empty requires explicit exclusions")
        for network in networks:
            resolve_selection(method, network)
            identity = (protocol, method, seed, network)
            if identity in seen:
                raise ValueError(f"Duplicate ledger slot: {identity}")
            seen.add(identity)
            active_runs[identity] = run_id
            slots += 1
        excluded_names = set()
        for item in excluded:
            if not isinstance(item, dict) or set(item) != {"network", "reason", "replacement_run_id"}:
                raise ValueError("Excluded network requires exactly network, reason, replacement_run_id")
            network, reason, replacement = (item[key] for key in ("network", "reason", "replacement_run_id"))
            if network != "LFDMFP":
                raise ValueError("Only LFDMFP may be explicitly superseded in this review")
            if network in networks or network in excluded_names:
                raise ValueError("Duplicate/overlapping active and excluded network")
            excluded_names.add(network)
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("Superseded LFDMFP requires a nonempty reason")
            if (not isinstance(replacement, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+\-]*", replacement)
                    or replacement == run_id):
                raise ValueError("Superseded LFDMFP requires a different literal replacement_run_id")
            identity = (protocol, method, seed, network)
            original = (*identity, run_id)
            if original in excluded_seen:
                raise ValueError("Duplicate superseded ledger slot")
            excluded_seen.add(original)
            exclusions.append((identity, replacement))
        for key in {"expected_source_sha256", "expected_config_sha256"} & set(entry):
            if not isinstance(entry[key], str) or not re.fullmatch(r"[0-9a-f]{64}", entry[key]):
                raise ValueError(f"{key} must be a lowercase SHA256")
    if slots != value["expected_slots"]:
        raise ValueError(f"Ledger declares {value['expected_slots']} slots but enumerates {slots}")
    for identity, replacement in exclusions:
        if active_runs.get(identity) != replacement:
            raise ValueError(f"Missing matching active replacement entry for {identity} at {replacement}")
    return entries


def validate_lfd_summary(summary: dict) -> None:
    """Check the recorded v2 certificate; tensor evidence is validated by the worker.

    This is a certificate for differences between discrete quadrature rules,
    never a continuous-integral error bound or an environmental accuracy claim.
    Do not import the torch artifact validator into this stdlib postprocessor.
    """
    if summary.get("algorithm_version") != LFD_ALGORITHM_VERSION:
        raise ValueError("Active LFDMFP requires the accepted v2 algorithm version")
    q = summary.get("lfd_quadrature")
    if not isinstance(q, dict):
        raise ValueError("Active LFDMFP lacks a quadrature convergence certificate")
    fixed = {"rule": "composite_gauss_legendre_open_8", "order": 8,
             "metric": "max_pair_unit_pressure_cost_difference_bound_over_water_depth",
             "matrix_norm": "frobenius", "operator_dtype": "complex128",
             "coverage": "all_ranges_frequencies_and_pairs", "status": "passed",
             "required_consecutive_passes": 2, "continuous_error_bound_claimed": False}
    if any(q.get(key) != value or type(q.get(key)) is not type(value) for key, value in fixed.items()):
        raise ValueError("Active LFDMFP quadrature gate is not the accepted full-column v2 contract")
    def finite(value, name, *, positive=False):
        if type(value) not in (int, float) or not math.isfinite(value) or (value <= 0 if positive else value < 0):
            raise ValueError(f"Invalid LFDMFP convergence {name}")
        return value
    bottom = finite(summary.get("water_bottom_m"), "water_bottom_m", positive=True)
    width = finite(q.get("initial_max_cell_m"), "initial_max_cell_m", positive=True)
    rtol = finite(q.get("rtol"), "rtol", positive=True)
    if rtol >= 1 or q.get("interval_m") != [0.0, bottom]:
        raise ValueError("Active LFDMFP quadrature interval/rtol mismatch")
    refinement, budget = q.get("refinement"), q.get("max_refinements")
    base = max(1, math.ceil(bottom / width))
    if (type(budget) is not int or not 2 <= budget <= 8 or type(refinement) is not int
            or not 2 <= refinement <= budget or q.get("initial_num_cells") != base
            or q.get("num_cells") != base * 2 ** refinement):
        raise ValueError("Active LFDMFP quadrature refinement metadata mismatch")
    history = q.get("history")
    if not isinstance(history, list) or len(history) != refinement + 1:
        raise ValueError("Active LFDMFP convergence history is incomplete")
    for index, row in enumerate(history):
        if (not isinstance(row, dict) or type(row.get("refinement")) is not int or row["refinement"] != index
                or row.get("num_cells") != base * 2 ** index or row.get("num_nodes") != 8 * base * 2 ** index
                or not math.isclose(finite(row.get("cell_width_m"), "cell_width_m", positive=True), bottom / (base * 2 ** index), rel_tol=1e-12)):
            raise ValueError("Active LFDMFP convergence history grid mismatch")
        if index:
            relative = finite(row.get("max_relative_pair_cost_difference_bound"), "relative_bound")
            bound = finite(row.get("max_pair_cost_difference_bound_m"), "cost_bound")
            finite(row.get("max_auto_frobenius_difference_m"), "auto_difference")
            finite(row.get("max_cross_frobenius_difference_m"), "cross_difference")
            if (type(row.get("passed")) is not bool or row["passed"] != (relative <= rtol)
                    or not math.isclose(relative, bound / bottom, rel_tol=1e-12, abs_tol=1e-15)):
                raise ValueError("Active LFDMFP convergence history bound/pass mismatch")
    if not all(row.get("passed") is True for row in history[-2:]):
        raise ValueError("Active LFDMFP quadrature requires two successive passing comparisons")
    nodes, weights = summary.get("integration_depth_grid_m"), summary.get("integration_weights_m")
    count = 8 * q["num_cells"]
    if not isinstance(nodes, list) or not isinstance(weights, list) or len(nodes) != count or len(weights) != count:
        raise ValueError("Active LFDMFP full-column quadrature nodes/weights missing")
    for index, (node, weight) in enumerate(zip(nodes, weights)):
        finite(node, "interior_node", positive=True)
        finite(weight, "integration_weight", positive=True)
        if node >= bottom or (index and node <= nodes[index - 1]):
            raise ValueError("Active LFDMFP quadrature nodes must be ordered interior nodes")
    if not math.isclose(math.fsum(weights), bottom, rel_tol=1e-12, abs_tol=1e-10):
        raise ValueError("Active LFDMFP quadrature weights must cover the full water column")


def one_json(directory: Path, pattern: str, sources: dict, root: Path):
    paths = sorted(directory.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one {pattern} in explicit model directory {directory}; found {len(paths)}")
    return read_json(paths[0], sources, root)


def check_manifest(report: dict, request: dict, manifest: dict) -> None:
    for key in ("pack", "run_id", "suite", "source_sha256", "config_sha256"):
        if manifest.get(key) != report.get(key):
            raise ValueError(f"Manifest/report {key} mismatch")
    for key in ("pack", "run_id", "suite", "selection"):
        if request.get(key) != report.get(key):
            raise ValueError(f"Request/report {key} mismatch")
    if manifest.get("selection") != report.get("selection"):
        raise ValueError("Manifest selection mismatch")
    config_digest = sha256(json.dumps(request["config"], sort_keys=True).encode())
    if config_digest != report.get("config_sha256"):
        raise ValueError("Frozen request config_sha256 mismatch")
    inventory = manifest.get("files")
    if not isinstance(inventory, list) or not inventory:
        raise ValueError("Missing frozen source inventory")
    paths = set()
    for item in inventory:
        if not isinstance(item, dict) or set(item) != {"path", "size", "sha256"}:
            raise ValueError("Invalid source inventory record")
        path = PurePosixPath(item["path"])
        if path.is_absolute() or ".." in path.parts or str(path) in paths:
            raise ValueError("Invalid/duplicate source inventory path")
        paths.add(str(path))
    if sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()) != report.get("source_sha256"):
        raise ValueError("Frozen source inventory SHA256 mismatch")


def read_entry(entry: dict, runs_root: Path, layout: str, sources: dict,
               superseded: list[dict] | None = None) -> list[dict]:
    run = runs_root / entry["run_id"]
    if run.is_symlink() or not run.resolve().is_relative_to(runs_root.resolve()):
        raise ValueError("Run path escapes explicit runs root")
    report = read_json(run / "report.json", sources, run)
    request = read_json(run / "request.json", sources, run)
    manifest = read_json(run / "manifest.json", sources, run)
    metrics = read_json(run / "reports/metrics.json", sources, run)
    if report.get("status") != "PASS" or report.get("exit_code") != 0 or report.get("not_run") != []:
        raise ValueError("Run must be terminal PASS, exit_code=0, not_run=[]")
    if report.get("pack") != "base_pack" or report.get("run_id") != entry["run_id"]:
        raise ValueError("Run pack/identity mismatch")
    if metrics.get("status") != "PASS" or metrics.get("metrics") != report.get("metrics") or metrics.get("purpose") != report.get("purpose"):
        raise ValueError("reports/metrics.json must be PASS and exactly match report metrics/purpose")
    check_manifest(report, request, manifest)
    config = request["config"]
    if config["validation"]["seed"] != entry["seed"]:
        raise ValueError("Ledger seed differs from frozen request")
    if config["validation"].get("device") != "cuda":
        raise ValueError("Review requires the frozen CUDA execution contract")
    for key in ("source_sha256", "config_sha256"):
        pin = entry.get("expected_" + key)
        if pin is not None and report.get(key) != pin:
            raise ValueError(f"Ledger pin differs: {key}")
    method = entry["method"]
    expected = [resolve_selection(method, name) for name in entry["expected_networks"]]
    exclusions = {item["network"]: item for item in entry.get("excluded_networks", [])}
    complete = expected + [resolve_selection(method, name) for name in exclusions]
    actual = [job for job in report.get("model_plan", []) if job.get("method") == method]
    if len(actual) != len(complete) or {json.dumps(job, sort_keys=True) for job in actual} != {json.dumps(job, sort_keys=True) for job in complete}:
        raise ValueError("Ledger active plus excluded networks differ from complete method model_plan")
    if exclusions and superseded is None:
        raise ValueError("Explicit exclusions require a superseded evidence collector")
    checks = report.get("checks")
    if not isinstance(checks, list) or any(not isinstance(c, dict) for c in checks):
        raise ValueError("Missing phase evidence")
    names = [c.get("name") for c in checks]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate phase evidence")
    for check in checks:
        if check.get("status") != "PASS" and not (check.get("name") == "data_generation" and check.get("status") == "SKIP"):
            raise ValueError(f"Unsuccessful phase: {check.get('name')}={check.get('status')}")
    passed = {c["name"] for c in checks if c["status"] == "PASS"}
    if "data_generation" in names:
        passed.add("data_generation")  # Cache reuse is a recorded, valid SKIP.
    missing = expected_phases(report["suite"], report.get("selection")) - passed
    if missing:
        raise ValueError(f"Missing PASS phases: {sorted(missing)}")
    loaded = load_run(run)
    for item in loaded.sources:
        path = run / item["path"]
        sources[str(path.resolve())] = {"path": str(path.resolve()), "sha256": item["sha256"], "size_bytes": item["size"]}
    rows = []
    for job in complete:
        matched = [m for m in loaded.models if m.method == method and m.model == job["model"]]
        if len(matched) != 1:
            raise ValueError(f"Expected exactly one metric for {method}/{job['model']}")
        result = matched[0]
        metric = next(m for m in report["metrics"] if m["method"] == method and m["model"] == job["model"])
        directory = run / "project/outputs/networks_results" / method / job["model"]
        family = architecture_family(job["architecture"])
        training = None
        physics = None
        if family == "neural":
            training = one_json(directory / "train_outputs", "*_summary_*.json", sources, run)
            if training.get("method") != method or training.get("model_name") != job["model"] or training.get("seed") != entry["seed"]:
                raise ValueError("Training summary identity/seed mismatch")
            if not isinstance(training.get("training_stage"), str) or not training["training_stage"]:
                raise ValueError("Training summary requires observed training_stage")
            if training.get("end_epoch") != metric.get("epochs") or metric.get("epochs") != config["training"]["epochs"]:
                raise ValueError("Configured/reported/summary epoch count differs")
        elif family == "mfp":
            physics = one_json(directory / "reference_outputs", "*_mfp_summary_*.json", sources, run)
            if physics.get("architecture") != job["architecture"] or physics.get("method") != method:
                raise ValueError("Physics summary method/architecture mismatch")
            if job["architecture"] == "LFDMFP" and job["architecture"] not in exclusions:
                validate_lfd_summary(physics)
        identity = [[p.source_index, p.time_s, p.true_km] for p in result.predictions]
        rows.append({"protocol": entry["protocol"], "method": method, "seed": entry["seed"],
                     "run_id": entry["run_id"], "network": job["architecture"], "model": job["model"],
                     "family": family, "status": "PASS", "samples": result.metrics["samples"],
                     "mae_m": result.metrics["mae_km"] * 1000, "rmse_m": result.metrics["rmse_km"] * 1000,
                     "epochs": metric.get("epochs") if family == "neural" else None,
                     "training_stage": training["training_stage"] if training else "no_gradient_build_predict",
                     "paper_status": training.get("paper_status") if training else None,
                     "source_sha256": report["source_sha256"], "config_sha256": report["config_sha256"],
                     "uv_lock_sha256": report.get("uv_lock_sha256"), "git_head": report.get("git_head"),
                     "test_identity_sha256": sha256(json.dumps(identity, separators=(",", ":")).encode()),
                     "request_config": config, "training_summary": training, "physics_summary": physics,
                     "reported_metric": metric, "dataset_cache": report.get("dataset_cache"),
                     "started_at": report.get("started_at"), "finished_at": report.get("finished_at")})
        if job["architecture"] in exclusions:
            rows[-1].update(selection_status="superseded", exclusion_reason=exclusions[job["architecture"]]["reason"],
                            replacement_run_id=exclusions[job["architecture"]]["replacement_run_id"])
    if layout == "remote":
        resolved_run = run.resolve()
        delivery = run / "export/data"
        # Check the actual exported evidence, including training-stage summary.
        for path_text in list(sources):
            path = Path(path_text)
            if path.is_relative_to(resolved_run):
                exported = delivery / path.relative_to(resolved_run)
                raw = exported.read_bytes() if exported.is_file() and not exported.is_symlink() else None
                if raw is None or sha256(raw) != sources[path_text]["sha256"]:
                    raise ValueError(f"Missing/mismatched exported evidence: {exported}")
        for item in manifest["files"]:
            path = run / "project" / item["path"]
            if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to((run / "project").resolve())
                    or path.stat().st_size != item["size"] or sha256(path.read_bytes()) != item["sha256"]):
                raise ValueError(f"Frozen remote source differs from inventory: {path}")
    elif (run / "delivery-verification.json").exists():
        verification = read_json(run / "delivery-verification.json", sources, run)
        if verification.get("status") != "PASS" or verification.get("run_id") != entry["run_id"]:
            raise ValueError("Delivery verification is not PASS for this run")
    active = [row for row in rows if row.get("selection_status") != "superseded"]
    if superseded is not None:
        superseded.extend(row for row in rows if row.get("selection_status") == "superseded")
    return active


def validate_replacements(slots: list[dict], superseded: list[dict]) -> None:
    active = {(r["protocol"], r["method"], r["seed"], r["network"]): r for r in slots}
    if len(active) != len(slots):
        raise ValueError("Duplicate active replacement identity")
    for old in superseded:
        key = tuple(old[k] for k in ("protocol", "method", "seed", "network"))
        replacement = active.get(key)
        if replacement is None or replacement["run_id"] != old["replacement_run_id"]:
            raise ValueError(f"Missing verified replacement for superseded row: {key}")
        if old["status"] != "PASS" or replacement["status"] != "PASS":
            raise ValueError("Supersession requires both original and replacement PASS runs")
        if old["test_identity_sha256"] != replacement["test_identity_sha256"]:
            raise ValueError("Replacement LFDMFP must evaluate the same original test windows, times and labels")
        validate_lfd_summary(replacement["physics_summary"])


def describe(values: list[float]) -> dict:
    return {"n": len(values), "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None}


def aggregate(slots: list[dict]) -> tuple[list[dict], list[dict]]:
    groups = defaultdict(list)
    for row in slots:
        groups[(row["protocol"], row["method"], row["network"], row["model"])].append(row)
    summaries = []
    for key, rows in sorted(groups.items()):
        seeds = sorted(row["seed"] for row in rows)
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seed in aggregate group: {key}")
        item = dict(zip(("protocol", "method", "network", "model"), key))
        item.update(seeds=seeds, run_ids=[r["run_id"] for r in sorted(rows, key=lambda r: r["seed"])])
        item.update(n=len(rows), mae_m=describe([r["mae_m"] for r in rows]), rmse_m=describe([r["rmse_m"] for r in rows]))
        summaries.append(item)
    by_model = defaultdict(dict)
    for row in slots:
        if row["protocol"] in {"Q1", "Q2", "Q3", "Q4"}:
            by_model[(row["method"], row["network"], row["model"])][(row["protocol"], row["seed"])] = row
    equal_weight = []
    protocols = ["Q1", "Q2", "Q3", "Q4"]
    for key, mapping in sorted(by_model.items()):
        seed_sets = [{seed for protocol, seed in mapping if protocol == p} for p in protocols]
        item = dict(zip(("method", "network", "model"), key))
        item.update(protocols=protocols, unit="m", weighting="1/4 per protocol; seeds paired before sample SD")
        if not seed_sets[0] or any(seeds != seed_sets[0] for seeds in seed_sets[1:]):
            item.update(status="unavailable_incomplete_protocol_seed_grid", n=0, mae_m=None, rmse_m=None)
        else:
            seeds = sorted(seed_sets[0])
            item.update(status="PASS", seeds=seeds, n=len(seeds))
            for metric in ("mae_m", "rmse_m"):
                # RMSE here is the arithmetic mean of protocol RMSE, not pooled RMSE.
                values = [statistics.mean(mapping[(p, seed)][metric] for p in protocols) for seed in seeds]
                item[metric] = describe(values)
            item["run_ids"] = sorted({r["run_id"] for r in mapping.values()})
        equal_weight.append(item)
    return summaries, equal_weight


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row[key], ensure_ascii=False, sort_keys=True) if isinstance(row.get(key), (dict, list)) else row.get(key) for key in columns})


def format_stat(value) -> str:
    if value is None:
        return "不可用"
    if value["sample_sd"] is None:
        return f"{value['mean']:.3f}（n=1，SD不可估计）"
    return f"{value['mean']:.3f} ± {value['sample_sd']:.3f}"


def write_outputs(output: Path, payload: dict) -> None:
    slots, summaries, equal_weight = (payload[key] for key in ("slots", "summary", "equal_weight"))
    columns = ["protocol", "method", "network", "model", "seed", "run_id", "status", "samples", "mae_m", "rmse_m",
               "epochs", "training_stage", "paper_status", "source_sha256", "config_sha256", "uv_lock_sha256", "test_identity_sha256"]
    write_json(output / "slots.json", slots)
    write_csv(output / "slots.csv", slots, columns)
    text = ["# 逐槽结果", "", "| 协议 | 特征 | 模型 | seed | MAE (m) | RMSE (m) | 训练阶段 | run_id |", "|---|---|---|---:|---:|---:|---|---|"]
    for r in slots:
        text.append(f"| {r['protocol']} | {r['method']} | {r['network']} | {r['seed']} | {r['mae_m']:.3f} | {r['rmse_m']:.3f} | {r['training_stage']} | {r['run_id']} |")
    (output / "slots.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    retired = payload["superseded"]
    write_json(output / "superseded.json", retired)
    retired_columns = list(dict.fromkeys([*columns, "selection_status", "exclusion_reason", "replacement_run_id",
                                         "reported_metric", "request_config", "physics_summary", "dataset_cache",
                                         "git_head", "started_at", "finished_at"]))
    write_csv(output / "superseded.csv", retired, retired_columns)
    text = ["# 显式替换结果留档", "", "以下原运行均为完整PASS；数值只留档，不进入当前59槽统计。", "",
            "| 协议 | 特征 | 模型 | seed | 原run_id | MAE (m) | RMSE (m) | 替换run_id | 排除原因 |", "|---|---|---|---:|---|---:|---:|---|---|"]
    for r in retired:
        reason = r["exclusion_reason"].replace("|", "\\|").replace("\n", " ")
        text.append(f"| {r['protocol']} | {r['method']} | {r['network']} | {r['seed']} | {r['run_id']} | {r['mae_m']:.3f} | {r['rmse_m']:.3f} | {r['replacement_run_id']} | {reason} |")
        text.extend(["", f"原源码SHA256：`{r['source_sha256']}`；配置SHA256：`{r['config_sha256']}`。", "",
                     "```json", json.dumps(r, ensure_ascii=False, indent=2, allow_nan=False), "```", ""])
    (output / "superseded.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    for name, rows in (("summary", summaries), ("equal_weight", equal_weight)):
        write_json(output / f"{name}.json", rows)
        flat = []
        for row in rows:
            item = {key: value for key, value in row.items() if key not in {"mae_m", "rmse_m"}}
            for metric in ("mae_m", "rmse_m"):
                for field in ("mean", "sample_sd"):
                    item[metric + "_" + field] = row[metric][field] if row[metric] else None
            flat.append(item)
        fields = list(dict.fromkeys(key for row in flat for key in row))
        write_csv(output / f"{name}.csv", flat, fields)
        text = ["# 协议统计" if name == "summary" else "# Q1–Q4 等权统计", "",
                "均值 ± 样本标准差；n为seed数。n=1不估计SD，不输出CI、排名显著性或环境泛化推断。",
                "等权统计先对每个seed的四协议MAE/RMSE各取算术平均，再跨seed计算样本SD；不是合并样本RMSE。", "",
                "| 协议 | 特征 | 模型 | n | MAE (m) | RMSE (m) |", "|---|---|---|---:|---|---|"]
        for r in rows:
            text.append(f"| {r.get('protocol', 'Q1–Q4')} | {r['method']} | {r['network']} | {r['n']} | {format_stat(r['mae_m'])} | {format_stat(r['rmse_m'])} |")
        (output / f"{name}.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    write_json(output / "provenance.json", {key: value for key, value in payload.items() if key not in {"slots", "summary", "equal_weight", "superseded"}})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True, help="Exact remote workspace/runs, or delivery output/data root")
    parser.add_argument("--layout", choices=("remote", "delivery"), default="remote")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; refuses existing outputs")
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources, diagnostics, slots, superseded = {}, [], [], []
    ledger = None
    try:
        ledger = read_json(args.ledger, sources)
        entries = validate_ledger(ledger)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        entries = []
        diagnostics.append({"scope": "ledger", "error": f"{type(exc).__name__}: {exc}"})
    for entry in entries:
        try:
            slots.extend(read_entry(entry, args.runs_root.resolve(), args.layout, sources, superseded))
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            diagnostics.append({"entry": entry, "error": f"{type(exc).__name__}: {exc}"})
    summary, equal_weight = [], []
    if not diagnostics:
        try:
            if len(slots) != ledger["expected_slots"]:
                raise ValueError("Verified slot count differs from expected_slots")
            validate_replacements(slots, superseded)
            identities = defaultdict(set)
            for row in slots:
                identities[(row["protocol"], row["method"])].add(row["test_identity_sha256"])
            if any(len(values) != 1 for values in identities.values()):
                raise ValueError("Models/seeds within each protocol/method must share test windows, times and labels")
            summary, equal_weight = aggregate(slots)
        except (ValueError, TypeError, KeyError) as exc:
            diagnostics.append({"scope": "aggregation", "error": f"{type(exc).__name__}: {exc}"})
    status = "FAIL" if diagnostics else "PASS"
    diagnostic = {"schema_version": 1, "status": status, "ledger": ledger, "verified_slots": len(slots),
                  "errors": diagnostics, "sources": list(sources.values()), "superseded": superseded}
    write_json(output / "diagnostics.json", diagnostic)
    if diagnostics:
        print(f"FAIL: {len(diagnostics)} diagnostic(s); {output / 'diagnostics.json'}", file=sys.stderr)
        return 1
    payload = {"schema_version": 1, "status": "PASS", "pack": "base_pack",
               "created_at": datetime.now(timezone.utc).isoformat(), "ledger": ledger,
               "units": "m", "sd_definition": "sample SD across seeds, ddof=1; null for n=1",
               "execution_scope": "existing ledgered results only; no ranking significance or CI",
               "script_sha256": sha256(Path(__file__).read_bytes()), "sources": list(sources.values()),
               "slots": slots, "summary": summary, "equal_weight": equal_weight, "superseded": superseded}
    write_outputs(output, payload)
    print(f"PASS: {len(slots)} explicit slots; {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
