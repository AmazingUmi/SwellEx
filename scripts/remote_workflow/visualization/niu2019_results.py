"""Audit a formal public Niu2019 MAG delivery and render separate SwellEx reports."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from scripts.remote_workflow.metrics_contract import TIME_TOLERANCE, compute_prediction_metrics, parse_prediction_file
from scripts.remote_workflow.paper_study import (
    plan_sha256, sha256_file, study_code_sha256, study_selection, validate_plan, verify_study_delivery,
)
from scripts.remote_workflow.paper_study_identity import validate_study_run_id
from scripts.remote_workflow.paper_study_niu_plan import RECIPE, STAGE_ROLES


_EXACT_TOLERANCE = 1e-6
_BASE_PREDICTION_FIELDS = (
    "coarse_pred_class", "coarse_true_class", "pred_range_km", "true_range_km", "range_error_km", "pred_depth_m",
)
_SIM_FIELDS = ("sample", "environment_id", "coordinate_id", *_BASE_PREDICTION_FIELDS, "depth_reference_m", "depth_error_m")
_MEASURED_FIELDS = (
    "sample", "source_segment_idx", "window_center_s", "event_id", "group_id", "chirp_shape",
    *_BASE_PREDICTION_FIELDS, "nominal_depth_proxy_m", "nominal_depth_proxy_error_m",
)
_RANGE_METRICS = ("mae_km", "rmse_km", "bias_km")
_PLOT_DPI = 300


@dataclass(frozen=True)
class RoutedRow:
    sample: int
    group: str
    record_id: str
    coarse_pred: int
    coarse_true: int | None
    pred_km: float
    true_km: float
    pred_depth_m: float
    ref_depth_m: float
    center_s: float | None
    source_index: int | None
    chirp_shape: str | None

    @property
    def range_error(self):
        return self.pred_km - self.true_km

    @property
    def depth_error(self):
        return self.pred_depth_m - self.ref_depth_m


def _json(path):
    return json.loads(path.read_bytes())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _artifact(path, record):
    _require(path.is_absolute() and path.resolve() == path and path.is_file() and sha256_file(path) == record["sha256"],
             f"Missing, unsafe or changed artifact: {path}")
    return {"path": str(path), "sha256": record["sha256"]}


def _phase(report, name):
    matches = [item["result"] for item in report["checks"] if item["name"] == name and item["status"] == "PASS"]
    _require(len(matches) == 1, f"{report['run_id']} requires one passing {name} phase")
    return matches[0]


def _public_report(path, profile):
    folder = path.parent
    run = folder.parents[1] if folder.name == "data" and folder.parent.name == "export" else folder
    report = _json(path)
    _require(path.name == "report.json" and not path.is_symlink() and all(report.get(key) == value for key, value in {
        "run_id": run.name, "suite": "paper-study", "study": "niu2019", "profile": profile,
        "status": "PASS", "pack": "base_pack", "exit_code": 0,
    }.items()) and not report.get("not_run") and all(item["status"] == "PASS" for item in report["checks"]),
             f"Expected a complete passing Niu2019 {profile} report: {path}")
    delivery = verify_study_delivery(folder, report)
    request, source = (_json(folder / filename) for filename in ("request.json", "manifest.json"))
    plan = validate_plan(request["study_plan"])
    validate_study_run_id(run.name, request["config"], "niu2019", study_selection("niu2019", plan))
    inventory_sha = hashlib.sha256(json.dumps(source["files"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    config_sha = hashlib.sha256(json.dumps(request["config"], sort_keys=True).encode()).hexdigest()
    _require(all(document.get(key) == report[key] for document in (request, source)
                 for key in ("run_id", "pack", "suite", "study_plan_sha256"))
             and plan_sha256(plan) == report["study_plan_sha256"] and (plan["study"], plan["profile"]) == ("niu2019", profile)
             and source["source_sha256"] == report["source_sha256"] == inventory_sha
             and source["config_sha256"] == config_sha and study_code_sha256(source) == report["code_sha256"]
             and {row["sha256"] for row in source["files"] if row["path"] == "uv.lock"} == {report["uv_lock_sha256"]},
             f"Niu2019 frozen request, code or environment identity mismatch: {path}")
    identity = {"run_id": run.name, "report": {"path": str(path), "sha256": sha256_file(path)},
                "delivery_sha256": delivery["manifest_sha256"], "config_sha256": config_sha,
                **{key: report[key] for key in ("study_plan_sha256", "source_sha256", "code_sha256", "uv_lock_sha256")}}
    return report, plan, identity


def _verify_fit(report, plan, directory, summary, physical):
    identity = summary["identity"]
    data = plan["data"]
    fitting = _phase(report, "nine_classifiers")
    _require(summary["status"] == "PASS" and summary["selected_checkpoints_reloaded"] is True
             and summary["measured_finetune"] is False and summary["gradient_clip_norm"] is None
             and summary["batch_size"] == 384 and summary["lr_schedule"] == "constant"
             and identity["run_id"] == report["run_id"] and identity["recipe"] == RECIPE
             and identity["source_bank"] == data["source"]["bank"]
             and identity["declared_measured_holdout"] == data["measured"]["holdout"]
             and identity["physical_plan_sha256"] == data["physical_plan"]["sha256"]
             and identity["code_manifest"]["sha256"] == sha256_file(directory.parent / "manifest.json")
             and summary["stages"] == fitting["stages"] and set(summary["stages"]) == set(STAGE_ROLES),
             "Niu2019 complete fit summary is incompatible with the frozen run.")
    _artifact(directory / "niu2019-summary.json", fitting["summary"])
    hierarchy = physical["hierarchy"]
    axes = identity["class_axes"]
    fine_ranges = [[index / 10 for index in range(round(low * 10), round(high * 10) + 1)]
                   for low, high in hierarchy["fine_range_supports_km"]]
    _require(axes == {"coarse_range_edges_km": hierarchy["coarse_edges_km"], "fine_range_km": fine_ranges,
                      "depth_m": list(range(2, 61, 2))}, "Niu2019 physical classifier axes differ.")
    results = []
    for index, role in enumerate(STAGE_ROLES):
        path = directory / f"{role}-stage.json"
        _artifact(path, summary["stages"][role])
        stage = _json(path)
        updates = 1000 if role == "coarse" else 2000 if role.startswith("range_") else 500
        range_classes = 96 if role == "coarse" else len(fine_ranges[int(role[-1]) - 1])
        classes = 4 if role == "coarse" else range_classes if role.startswith("range_") else 30
        history = stage["history"]
        losses = [row["simulation_validation_mean_ce"] for row in history]
        _require([row["optimizer_update"] for row in history] == list(range(100, updates + 1, 100))
                 and all(math.isfinite(loss) and loss >= 0 for loss in losses), f"Invalid validation history for {role}.")
        best = min(history, key=lambda row: row["simulation_validation_mean_ce"])
        metadata = stage["identity"]
        _require(stage["status"] == "PASS" and stage["target_optimizer_updates"] == stage["completed_optimizer_updates"] == updates
                 and stage["selected_update"] == best["optimizer_update"]
                 and stage["selected_validation_mean_ce"] == best["simulation_validation_mean_ce"]
                 and stage["optimizer_state_entries_at_start"] == 0 and stage["train_rows"] == 16 * 30 * range_classes
                 and stage["validation_rows"] == 4 * 30 * range_classes
                 and metadata["role"] == role and metadata["classes"] == classes and metadata["seed"] == 2026 + index
                 and all(metadata.get(key) == value for key, value in identity.items()),
                 f"Niu2019 selected stage or independent initialization identity differs: {role}.")
        checkpoint = stage["checkpoint"]
        cp_path = Path(checkpoint["path"])
        _require(cp_path.parts[-5:] == (report["run_id"], "study", "fit", role, "best.pt"),
                 f"Unexpected Niu2019 checkpoint location for {role}.")
        _artifact(cp_path, checkpoint)
        results.append({"role": role, "seed": metadata["seed"], "classes": classes, "updates": updates,
                        "selected_update": stage["selected_update"], "validation_mean_ce": stage["selected_validation_mean_ce"],
                        "checkpoint_sha256": checkpoint["sha256"], "manifest_sha256": summary["stages"][role]["sha256"]})
    _require(len({row["checkpoint_sha256"] for row in results}) == len(STAGE_ROLES),
             "Niu2019 requires nine independent checkpoint identities.")
    return axes, results


def _close(x, y, tolerance=_EXACT_TOLERANCE):
    return math.isclose(x, y, abs_tol=tolerance, rel_tol=0)


def _parse_routing(path, axes, *, measured):
    ref_key, err_key = ("nominal_depth_proxy_m", "nominal_depth_proxy_error_m") if measured else ("depth_reference_m", "depth_error_m")
    records = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _require(tuple(reader.fieldnames or ()) == (_MEASURED_FIELDS if measured else _SIM_FIELDS),
                 f"Unexpected routed prediction CSV columns: {path}")
        for record in reader:
            _require(None not in record and all(value is not None for value in record.values()), f"Malformed routed row: {path}")
            coarse_pred = int(record["coarse_pred_class"])
            coarse_true = int(record["coarse_true_class"]) if record["coarse_true_class"] else None
            row = RoutedRow(
                int(record["sample"]), record["group_id" if measured else "environment_id"],
                record["event_id" if measured else "coordinate_id"], coarse_pred, coarse_true,
                *(float(record[key]) for key in ("pred_range_km", "true_range_km", "pred_depth_m", ref_key)),
                float(record["window_center_s"]) if measured else None,
                int(record["source_segment_idx"]) if measured else None, record["chirp_shape"] if measured else None,
            )
            edges = axes["coarse_range_edges_km"]
            expected_coarse = sum(row.true_km >= edge for edge in edges[1:-1]) if edges[0] <= row.true_km <= edges[-1] else None
            _require(row.sample == len(records) and row.group and row.record_id and coarse_pred in range(4)
                     and all(math.isfinite(value) for value in (row.pred_km, row.true_km, row.pred_depth_m, row.ref_depth_m))
                     and (not measured or math.isfinite(row.center_s)) and coarse_true == expected_coarse
                     and _close(float(record["range_error_km"]), row.range_error)
                     and _close(float(record[err_key]), row.depth_error)
                     and any(_close(row.pred_km, value) for value in axes["fine_range_km"][coarse_pred])
                     and row.pred_depth_m in axes["depth_m"], f"Invalid Niu2019 route or numerical row {row.sample}: {path}")
            records.append(row)
    return records


def _reference_rows(source_path, measured_path, simulation, measured, source_report, measured_report, events, expected_signature):
    import h5py
    import numpy as np

    with h5py.File(source_path, "r") as h5:
        indices = h5["split/test_indices"][:]
        _require(indices.tolist() == source_report["source"]["simulation_test_rows"] == list(range(57600, 69120)),
                 "Simulation evaluation must use only the four frozen independent environments.")
        region = slice(57600, 69120)
        envs = h5["environment_id"].asstr()[region]
        coords = h5["coordinate_id"].asstr()[region]
        ranges, depths = h5["y_range_km"][region, 0], h5["source_depth_m"][region, 0]
        signature = json.loads(h5.attrs["input_signature_json"])
        _require(signature == source_report["source"]["input_signature"] == expected_signature,
                 "Simulation MAG signature differs from the fitted model.")
        _require(set(envs) == {f"env-{index:03d}" for index in range(20, 24)}, "Invalid simulation test environment IDs.")
        for row, env, coord, target_range, target_depth in zip(simulation, envs, coords, ranges, depths, strict=True):
            _require((row.group, row.record_id) == (env, coord) and _close(row.true_km, target_range)
                     and _close(row.ref_depth_m, target_depth), f"Simulation prediction label/coordinate mismatch at {row.sample}.")
    with h5py.File(measured_path, "r") as h5:
        ids = h5["split/source_segment_idx"][:].reshape(-1)
        times = h5["time/window_center_s"][:].reshape(-1)
        ranges = h5["y_range_km"][:, 0]
        depths = h5["nominal_source_depth_m"][:, 0]
        event_ids, groups, shapes = (h5[f"event/{key}"].asstr()[:].reshape(-1)
                                     for key in ("event_id", "group_id", "chirp_shape"))
        _require(signature == json.loads(h5.attrs["input_signature_json"]) == measured_report["heldout"]["input_signature"]
                 and "source_depth_m" not in h5 and np.all(depths == 54) and ids.tolist() == list(range(1, 37)),
                 "Measured data must use the fixed native MAG signature and only the 54 m nominal depth proxy.")
        for row, idx, t, r, d, event_id, group, shape, frozen in zip(
            measured, ids, times, ranges, depths, event_ids, groups, shapes, events["events"], strict=True,
        ):
            _require(row.source_index == idx and _close(row.center_s, t) and _close(row.true_km, r)
                     and row.ref_depth_m == d and (row.record_id, row.group, row.chirp_shape) == (event_id, group, shape)
                     and (row.group, row.chirp_shape) == (frozen["group_id"], frozen["shape_hypothesis"])
                     and _close(row.center_s, (frozen["capture_start_s"] + frozen["capture_stop_s"]) / 2, 1 / 1500),
                     f"Measured route differs from the frozen label/time/event identity at row {row.sample}.")
        provenance = {key: str(h5.attrs[key]) for key in ("range_label_semantics", "depth_label_semantics", "chirp_shape_semantics")}
    return provenance


def _metric_rows(rows, *, measured):
    truth = [row for row in rows if row.coarse_true is not None]
    count = len(rows)
    _require(count > 0, "Cannot score empty routed predictions.")
    depth_key = "nominal_depth_proxy" if measured else "depth"
    range_error = [row.range_error for row in rows]
    depth_error = [row.depth_error for row in rows]
    return {
        "samples": count, "coarse_labeled_samples": len(truth), "coarse_out_of_support_samples": count - len(truth),
        "coarse_accuracy_pct": 100 * sum(row.coarse_true == row.coarse_pred for row in truth) / len(truth) if truth else None,
        "mae_km": math.fsum(abs(e) for e in range_error) / count,
        "rmse_km": math.sqrt(math.fsum(e * e for e in range_error) / count),
        "bias_km": math.fsum(range_error) / count,
        f"{depth_key}_mae_m": math.fsum(abs(e) for e in depth_error) / count,
        f"{depth_key}_rmse_m": math.sqrt(math.fsum(e * e for e in depth_error) / count),
        f"{depth_key}_bias_m": math.fsum(depth_error) / count,
    }


def _groups(rows, *, key, measured):
    split = {}
    for row in rows:
        split.setdefault(getattr(row, key), []).append(row)
    return {name: _metric_rows(subset, measured=measured) for name, subset in split.items()}


def _compare_metrics(actual, expected):
    _require(set(actual) == set(expected) and all(
        actual[key] == value if value is None or type(value) is int else _close(actual[key], value)
        for key, value in expected.items()
    ), "Recomputed Niu2019 routed metrics differ from the delivered report.")


def _compare_groups(actual, expected):
    _require(set(actual) == set(expected), "Niu2019 routed subgroup keys differ from report.")
    for key, metrics in actual.items():
        _compare_metrics(metrics, expected[key])


def _load_formal(path, gate_root):
    report, plan, identity = _public_report(path, "formal")
    data = plan["data"]
    gate_pin = plan["gate"]
    gate_dir = gate_root / gate_pin["run_id"]
    gate_path = gate_dir / ("export/data/report.json" if (gate_dir / "export").is_dir() else "report.json")
    gate_report, gate_plan, gate = _public_report(gate_path, "gate")
    _require(gate["report"]["sha256"] == gate_pin["report_sha256"] and gate["code_sha256"] == identity["code_sha256"]
             and gate["uv_lock_sha256"] == identity["uv_lock_sha256"] and gate_plan["data"] == data
             and gate_plan["training"] == plan["training"] and gate_report["metrics"] == {"models": 9, "heldout_evaluated": False}
             and _phase(report, "engineering_gate") == {"required": True, **gate_pin, "code_sha256": identity["code_sha256"]},
             "Niu2019 formal report lacks a same-source fit-only public engineering gate.")
    directory = path.parent / "reports"
    prep = _phase(report, "prerequisites")
    artifacts = _json(directory / "study-artifacts.json")
    heldout = _phase(report, "heldout_delivery")
    _require(artifacts["status"] == "PASS" and artifacts["prepared"] == prep
             and artifacts["fitting"] == _phase(report, "nine_classifiers") and artifacts["heldout"] == heldout
             and prep["source"] == data["source"] and prep["measured"] == data["measured"]
             and prep["measured_hdf5_opened"] is False, "Niu2019 public prerequisites or held-out phases disagree.")
    for filename, pin in (("physical-plan.json", data["physical_plan"]), ("measured-events-v3.json", data["event_manifest"]),
                          ("source-result.json", data["source"]["result"]), ("measured-result.json", data["measured"]["result"])):
        _artifact(directory / filename, pin)
    physical = _json(directory / "physical-plan.json")
    events = _json(directory / "measured-events-v3.json")
    source_report = _json(directory / "source-result.json")
    measured_report = _json(directory / "measured-result.json")
    source_pin, measured_pin = data["source"]["bank"], data["measured"]["holdout"]
    for record, pin in ((source_report["source"], source_pin), (measured_report["heldout"], measured_pin)):
        _require(all(record[key] == value for key, value in pin.items()), "Niu2019 data preparation artifact pin mismatch.")
    source = Path(source_pin["path"])
    measured_path = Path(measured_pin["path"])
    _artifact(source, source_pin)
    _artifact(measured_path, measured_pin)
    summary = _json(directory / "niu2019-summary.json")
    axes, stages = _verify_fit(report, plan, directory, summary, physical)
    simulation_report, measured_fit = heldout["simulation"], heldout["measured"]
    _require((simulation_report, measured_fit) == (summary["simulation"], summary["measured"])
             and measured_fit["artifact"] == measured_pin
             and report["metrics"] == {"models": 9, "heldout_evaluated": True,
                                       "simulation": simulation_report["metrics"], "measured": measured_fit["metrics"]},
             "Public, fit, and held-out Niu2019 reports disagree.")
    sim_csv = directory / "simulation-predictions.csv"
    mag_csv = directory / "measured-routed-predictions.csv"
    canonical = directory / "measured-range-predictions.csv"
    inputs = [_artifact(file, pin) for file, pin in (
        (sim_csv, simulation_report["predictions"]), (mag_csv, measured_fit["routed_predictions"]),
        (canonical, measured_fit["range_predictions"]),
    )]
    simulation = _parse_routing(sim_csv, axes, measured=False)
    measured = _parse_routing(mag_csv, axes, measured=True)
    _require(len(simulation) == 11520 and len(measured) == 36 and len(events["groups"]) == 6
             and events["all_labels_and_model_errors_unread"] is True,
             "Niu2019 requires 11520 simulated rows and all 36 label-blind frozen measured chirps.")
    provenance = _reference_rows(source, measured_path, simulation, measured, source_report, measured_report, events,
                                 summary["identity"]["input_signature"])
    canonical_rows = parse_prediction_file(canonical, expected=[(row.source_index, row.center_s, row.true_km) for row in measured])
    _require(all(_close(row.predicted_km, reference.pred_km, TIME_TOLERANCE)
                 for row, reference in zip(canonical_rows, measured, strict=True)), "Canonical range predictions differ from routed CSV.")
    canonical_metrics = compute_prediction_metrics(canonical_rows)
    _require(all(_close(canonical_metrics[key], measured_fit["metrics"][key], TIME_TOLERANCE)
                 for key in _RANGE_METRICS), "Canonical range CSV does not reproduce measured range metrics.")
    aggregate = {"simulation": _metric_rows(simulation, measured=False), "measured": _metric_rows(measured, measured=True)}
    groups = {"simulation_environment": _groups(simulation, key="group", measured=False),
              "measured_group": _groups(measured, key="group", measured=True),
              "inferred_chirp_shape": _groups(measured, key="chirp_shape", measured=True)}
    _require(len(groups["simulation_environment"]) == 4 and len(groups["measured_group"]) == 6
             and all(group["samples"] == 2880 for group in groups["simulation_environment"].values())
             and all(group["samples"] == 6 for group in groups["measured_group"].values()),
             "Niu2019 simulation environments or measured groups are incomplete.")
    _compare_metrics(aggregate["simulation"], simulation_report["metrics"])
    _compare_metrics(aggregate["measured"], measured_fit["metrics"])
    for key, expected in (("simulation_environment", simulation_report["by_environment"]),
                          ("measured_group", measured_fit["by_group"]), ("inferred_chirp_shape", measured_fit["by_chirp_shape"])):
        _compare_groups(groups[key], expected)
    identity.update(gate=gate, data=data, prediction_files=inputs, checkpoints=stages)
    return identity, simulation, measured, provenance, aggregate, groups


def _plot_simulation(plt, rows):
    figure, axes = plt.subplots(2, 4, figsize=(12, 5.5), layout="constrained", sharey="row")
    figure.suptitle("Niu2019 · four independent simulated environments", fontweight="bold")
    max_range_error = max(abs(row.range_error) for row in rows)
    max_depth_error = max(abs(row.depth_error) for row in rows)
    for column, env in enumerate(sorted({row.group for row in rows})):
        subset = [row for row in rows if row.group == env]
        range_ax, depth_ax = axes[:, column]
        range_ax.scatter([row.true_km for row in subset], [abs(row.range_error) for row in subset],
                         s=7, color="#0072B2", marker="o", alpha=.25, rasterized=True)
        range_ax.set(title=f"{env} · {len(subset)} coordinates", xlabel="True range (km)",
                     xlim=(0, 10.4), ylim=(0, max(.05, max_range_error * 1.08)))
        depth_ax.scatter([row.ref_depth_m for row in subset], [abs(row.depth_error) for row in subset],
                         s=7, color="#9A5300", marker="s", alpha=.25, rasterized=True)
        depth_ax.set(xlabel="True depth (m)", xlim=(0, 62), ylim=(0, max(1, max_depth_error * 1.08)))
    axes[0, 0].set_ylabel("Absolute range error (km)")
    axes[1, 0].set_ylabel("Absolute depth error (m)")
    return figure


def _plot_measured(plt, rows):
    figure, axes = plt.subplot_mosaic([["time", "proxy", "range_error"], ["depth", "depth", "depth_error"]],
                                     figsize=(12, 6.2), layout="constrained")
    figure.suptitle("Niu2019 · S5 measured chirps · 36 events in six groups", fontweight="bold")
    t = [row.center_s for row in rows]
    r = [row.true_km for row in rows]
    upper_range = max(10, *r, *(row.pred_km for row in rows)) * 1.04
    groups = sorted({row.group for row in rows})
    axes["time"].scatter(t, r, s=18, marker="+", color="#222222", label="Ship-range proxy")
    axes["proxy"].plot([0, upper_range], [0, upper_range], color="#777777", linestyle="--", label="Identity")
    axes["depth"].axhline(54, color="#222222", linestyle="--", label="54 m nominal proxy")
    styles = (("LFM-up", "#0072B2", "o", -.10), ("HFM-up", "#9A5300", "^", .10))
    for name, color, marker, offset in styles:
        items = [row for row in rows if row.chirp_shape == name]
        if not items:
            continue
        axes["time"].scatter([row.center_s for row in items], [row.pred_km for row in items],
                             s=18, marker=marker, color=color, label=f"{name} hypothesis")
        axes["proxy"].scatter([row.true_km for row in items], [row.pred_km for row in items],
                              s=18, marker=marker, color=color)
        axes["depth"].scatter([row.center_s for row in items], [row.pred_depth_m for row in items],
                              s=18, marker=marker, color=color)
        x = [groups.index(row.group) + offset for row in items]
        axes["range_error"].scatter(x, [abs(row.range_error) for row in items], s=18, marker=marker, color=color)
        axes["depth_error"].scatter(x, [abs(row.depth_error) for row in items], s=18, marker=marker, color=color)
    axes["time"].set(xlabel="Receiver recording time (s)", ylabel="Range (km)", ylim=(0, upper_range))
    axes["proxy"].set(xlabel="Ship-range proxy (km)", ylabel="Predicted range (km)",
                      xlim=(0, upper_range), ylim=(0, upper_range), aspect="equal")
    axes["depth"].set(xlabel="Receiver recording time (s)", ylabel="Predicted depth (m)", ylim=(0, 62))
    axes["range_error"].set(ylabel="Absolute range error (km)", ylim=(0, max(.05, max(abs(row.range_error) for row in rows) * 1.1)))
    axes["depth_error"].set(ylabel="Absolute error vs nominal depth (m)",
                           ylim=(0, max(1, max(abs(row.depth_error) for row in rows) * 1.1)))
    for name in ("range_error", "depth_error"):
        axes[name].set(xlabel="Frozen chirp group", xticks=range(len(groups)), xticklabels=groups)
        axes[name].tick_params(axis="x", labelrotation=35)
    axes["time"].legend(loc="best", fontsize=7)
    axes["proxy"].legend(loc="lower right", fontsize=7)
    axes["depth"].legend(loc="best", fontsize=7)
    return figure


def _write_metrics(path, rows):
    keys = tuple(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, keys)
        writer.writeheader()
        writer.writerows(rows)


def build_report(*, report_path, gate_root, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    identity, simulation, measured, labels, aggregate, groups = _load_formal(report_path.absolute(), gate_root.absolute())
    output.mkdir(parents=True, exist_ok=False)
    data_dir, figure_dir = output / "data", output / "figure"
    data_dir.mkdir()
    figure_dir.mkdir()
    metrics = [{"scope": key, "unit": "all", **values} for key, values in aggregate.items()]
    metrics.extend({"scope": key, "unit": name, **values} for key, by_name in groups.items() for name, values in by_name.items())
    _write_metrics(data_dir / "metrics.csv", metrics)
    _write_metrics(data_dir / "classifiers.csv", identity["checkpoints"])
    notes = [
        "# Niu2019 complete MAG study", "",
        "Simulation and measured SwellEx results use separate references and are reported separately.",
        "Measured range uses the Sproul-to-VLA ship proxy at the receiver capture midpoint. Measured depth uses the 54 m nominal source depth proxy.",
        "All 36 events in the six frozen chirp groups are shown. LFM-up and HFM-up are received-shape hypotheses.",
        "These descriptive errors do not estimate sampling uncertainty across independent field deployments.", "",
        "| Scope | Rows | MAE (km) | RMSE (km) |", "| --- | ---: | ---: | ---: |",
    ]
    notes.extend(f"| {scope} | {values['samples']} | {values['mae_km']:.6f} | {values['rmse_km']:.6f} |"
                 for scope, values in aggregate.items())
    (data_dir / "summary.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    sizes = {}
    with matplotlib.rc_context({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False}):
        for name, figure in (("simulation", _plot_simulation(plt, simulation)), ("measured", _plot_measured(plt, measured))):
            sizes[name] = figure.get_size_inches().tolist()
            for ax in figure.axes:
                ax.grid(axis="y", alpha=.2)
                ax.set_axisbelow(True)
            for fmt in ("png", "pdf"):
                figure.savefig(figure_dir / f"niu2019-{name}.{fmt}", dpi=_PLOT_DPI, facecolor="white")
            plt.close(figure)
    manifest = {
        "schema": "swellex-niu2019-verified-results-v1", "status": "PASS", "input": identity,
        "metrics": aggregate, "stratified_metrics": groups, "measured_label_provenance": labels,
        "plot": {"matplotlib": matplotlib.__version__, "dpi": _PLOT_DPI, "sizes_inches": sizes,
                 "simulation_description": "All range/depth errors in four independent simulated environment panels.",
                 "measured_description": "Unconnected receiver-time scatter, range proxy comparison, nominal depth and group error scatter."},
        "report_code_sha256": sha256_file(Path(__file__)),
        "files": [{"path": path.relative_to(output).as_posix(), "sha256": sha256_file(path)}
                  for path in sorted(output.rglob("*")) if path.is_file()],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--report", type=Path, required=True, help="Complete Niu2019 public formal report.json")
    parser.add_argument("--gate-root", type=Path, required=True, help="Directory containing original public run IDs")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    result = build_report(report_path=args.report, gate_root=args.gate_root, output=args.output)
    print(json.dumps({"status": result["status"], "metrics": result["metrics"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
