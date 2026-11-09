"""Verify and plot formal complete-method deliveries using the frozen remote environment."""
from __future__ import annotations

import argparse
import csv
import hashlib
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scripts.data_processing.native_q_contract import DATA_SCHEMA, MODEL_SECONDS, Q_CONTRACTS
from scripts.remote_workflow.metrics_contract import TIME_TOLERANCE, compute_prediction_metrics, parse_prediction_file
from scripts.remote_workflow.paper_study import (
    plan_sha256, sha256_file, study_code_sha256, study_fit_policy, study_selection,
    validate_plan, verify_study_delivery,
)
from scripts.remote_workflow.run_identity import parse_run_id, validate_run_identity


SEEDS = (2026, 2027, 2028)
MODELS = tuple(MODEL_SECONDS)
NATIVE = {
    "ld2022": {"S5": ("heldout-predictions", 330)},
    "aca2025": {"S5": ("s5-heldout", 750), "S59-0": ("s59-0pct", 640),
                "S59-15": ("s59-15pct", 640), "S59-30": ("s59-30pct", 640)},
    "mtcl2026": {"S5": ("heldout-predictions", 435)},
}
METRICS = ("mae_km", "rmse_km")
PROTOCOL_NOTE = (
    "Each four-Q value averages the four protocol metrics within one seed with weight 1/4. "
    "The displayed spread is sample SD across seeds 2026–2028. LD and MTCL use fixed simulation "
    "sources, so their spread reflects target training. ACA trains from scratch. "
    "The Q protocols share held-out windows, and the seeds are training repeats."
)


@dataclass(frozen=True)
class Slot:
    study: str
    protocol: str
    model: str
    seed: int
    role: str
    identity: dict
    metrics: dict
    rows: list


def _read(path):
    return json.loads(path.read_bytes())


def _phase(report, name):
    matching = [item["result"] for item in report["checks"] if item["name"] == name and item["status"] == "PASS"]
    if len(matching) != 1:
        raise ValueError(f"{report['run_id']} requires one passing {name} phase")
    return matching[0]


def _identity(path, profile):
    report = _read(path)
    folder = path.parent
    run = folder.parents[1] if folder.name == "data" and folder.parent.name == "export" else folder
    if (path.name != "report.json" or path.is_symlink()
            or any(report.get(key) != value for key, value in {
                "run_id": run.name, "suite": "paper-study", "pack": "base_pack",
                "status": "PASS", "profile": profile, "exit_code": 0,
            }.items())
            or report.get("not_run") or any(item["status"] != "PASS" for item in report["checks"])):
        raise ValueError(f"Expected completed {profile} paper-study report: {path}")
    delivery = verify_study_delivery(folder, report)
    request = _read(folder / "request.json")
    manifest = _read(folder / "manifest.json")
    plan = validate_plan(request["study_plan"])
    for document in (request, manifest):
        if any(document[key] != report[key] for key in ("run_id", "pack", "suite", "study_plan_sha256")):
            raise ValueError(f"Request/snapshot identity mismatch: {path}")
    if (plan["profile"] != profile or plan["study"] != report["study"]
            or plan_sha256(plan) != report["study_plan_sha256"]
            or manifest["source_sha256"] != report["source_sha256"]
            or study_code_sha256(manifest) != report["code_sha256"]
            or manifest["git_head"] != report["git_head"]
            or {item["sha256"] for item in manifest["files"] if item["path"] == "uv.lock"} != {report["uv_lock_sha256"]}):
        raise ValueError(f"Frozen plan or source identity mismatch: {path}")
    # Source inventory is hashed as a list in the snapshot writer. Config uses default JSON separators.
    for payload, expected in (
        (json.dumps(manifest["files"], sort_keys=True, separators=(",", ":")), report["source_sha256"]),
        (json.dumps(request["config"], sort_keys=True), manifest["config_sha256"]),
    ):
        if hashlib.sha256(payload.encode()).hexdigest() != expected:
            raise ValueError(f"Frozen inventory/config digest mismatch: {path}")
    validate_run_identity(run.name, report["pack"], request["config"], study_selection(plan["study"], plan))
    return report, plan, {
        "run_id": run.name, "report": {"path": str(path), "sha256": sha256_file(path)},
        "delivery_sha256": delivery["manifest_sha256"], "config_sha256": manifest["config_sha256"],
        **{key: report[key] for key in ("study_plan_sha256", "source_sha256", "code_sha256", "git_head", "uv_lock_sha256")},
    }


def _formal(path, gate_root):
    report, plan, identity = _identity(path, "formal")
    gate = plan["gate"]
    if _phase(report, "engineering_gate") != {"required": True, **gate, "code_sha256": report["code_sha256"]}:
        raise ValueError(f"Formal gate identity mismatch: {path}")
    parse_run_id(gate["run_id"], "base_pack")
    gate_folder = gate_root / gate["run_id"]
    gate_path = gate_folder / ("export/data/report.json" if (gate_folder / "export").is_dir() else "report.json")
    gate_report, gate_plan, gate_id = _identity(gate_path, "gate")
    if (gate_id["report"]["sha256"] != gate["report_sha256"] or gate_report["study"] != report["study"]
            or gate_report["code_sha256"] != report["code_sha256"]
            or study_fit_policy(gate_plan) != study_fit_policy(plan)
            or gate_plan["data"].get("inputs", gate_plan["data"]) != plan["data"].get("inputs", plan["data"])):
        raise ValueError(f"Gate does not validate this formal experiment: {path}")
    identity.update(gate=gate_id, frozen_plan=plan)
    artifacts = _read(path.parent / "reports/study-artifacts.json")
    if artifacts["status"] != "PASS":
        raise ValueError(f"Missing passing study artifacts: {path}")
    return report, plan, identity, artifacts


def _slot(path, *, study, role, protocol, model, seed, identity, record, expected, count, expected_rows=None):
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Prediction CSV digest mismatch: {path}")
    rows = parse_prediction_file(path, expected=expected_rows)
    actual = compute_prediction_metrics(rows)
    for metrics in expected:
        if (type(metrics["samples"]) is not int or metrics["samples"] != count or actual["samples"] != count
                or any(not math.isclose(metrics[key], actual[key], rel_tol=0, abs_tol=1.1e-6) for key in METRICS)):
            raise ValueError(f"Prediction CSV does not reproduce report metrics or test count: {path}")
    metrics = {key: actual[key] for key in ("samples", *METRICS)}
    if study == "aca2025":
        # Each prediction and label is printed to six decimals. At a threshold
        # crossing within the rounding bound, the original decision can differ.
        margins = [abs(row.residual_km) - 0.05 * row.true_km for row in rows]
        lower = 100 * sum(value < -1.025e-6 for value in margins) / count
        upper = 100 * sum(value <= 1.025e-6 for value in margins) / count
        pcl = expected[0]["pcl_5_percent"]
        if (not lower <= pcl <= upper
                or any(record["pcl_5_percent"] != pcl for record in expected)):
            raise ValueError(f"Prediction CSV does not reproduce the reported PCL bound: {path}")
        metrics["pcl_5_percent"] = pcl
    identity = {**identity, "prediction": {"path": str(path), "sha256": record["sha256"]},
                "reported_metrics": expected[0]}
    return Slot(study, protocol, model, seed, role, identity, metrics, rows)


def _rows_key(slot):
    return [(row.source_index, row.time_s, row.true_km) for row in slot.rows]


def _native(path, report, plan, identity, artifacts):
    directory = path.parent / "reports"
    data = _read(directory / "data-result.json")
    study = report["study"]
    data_phase = _phase(report, "data_generation")
    if (artifacts["study_plan_sha256"] != identity["study_plan_sha256"] or data["status"] != "PASS"
            or data["profile"] != "formal" or data["inputs"] != {item["path"]: item["sha256"] for item in plan["data"]["inputs"]}
            or sha256_file(directory / "data-plan.json") != plan["data"]["plan"]["sha256"]
            or _phase(report, "snapshot_integrity")["data_plan"] != plan["data"]["plan"]):
        raise ValueError(f"Native data plan identity mismatch: {path}")
    model = study_selection(study)["networks"][0]
    identity = {**identity, "data_manifest_sha256": sha256_file(directory / "data-result.json")}
    slots = []
    if study == "aca2025":
        summary = _read(directory / "aca-summary.json")
        if (data_phase["manifest"] != artifacts["data"]
                or data_phase["manifest"]["sha256"] != identity["data_manifest_sha256"]
                or summary["data_manifest_sha256"] != identity["data_manifest_sha256"]
                or sha256_file(directory / "aca-summary.json") != artifacts["summary"]["sha256"]
                or summary["status"] != "PASS" or _phase(report, "aca_training_and_heldout") != report["metrics"]):
            raise ValueError("ACA source/data or report identity mismatch")
        stages = {"S5": "source", "S59-15": "target-15", "S59-30": "target-30"}
        checkpoints = {}
        for role, stage in stages.items():
            stage_file = directory / f"aca-{stage}-stage.json"
            if sha256_file(stage_file) != artifacts["stages"][role]["sha256"]:
                raise ValueError(f"ACA stage artifact mismatch: {role}")
            stage_data = _read(stage_file)
            checkpoints[role] = stage_data["checkpoint"]
            if (stage_data["status"] != "PASS"
                    or (role != "S5" and stage_data["metadata"]["source_checkpoint_sha256"] != checkpoints["S5"]["sha256"])):
                raise ValueError(f"ACA source lineage mismatch: {role}")
        for role, (filename, count) in NATIVE[study].items():
            result = summary["results"][role]
            checkpoint = checkpoints["S5" if role == "S59-0" else role]
            if result["checkpoint_sha256"] != checkpoint["sha256"] or result["prediction"] not in artifacts["predictions"]:
                raise ValueError(f"ACA prediction lineage mismatch: {role}")
            slots.append(_slot(
                directory / f"{filename}.csv", study=study, role=role, protocol="native", model=model,
                seed=plan["training"]["seed"], identity={**identity, "source_checkpoint": checkpoints["S5"], "checkpoint": checkpoint},
                record=result["prediction"], expected=[report["metrics"][role], artifacts["metrics"][role], result["metrics"]],
                count=count,
            ))
        if len({_label_identity(item) for item in slots if item.role.startswith("S59")}) != 1:
            raise ValueError("ACA S59 arms must share held-out IDs, centers, and labels")
    else:
        stage = _read(directory / "heldout-stage.json")
        heldout = artifacts["heldout"]
        source = _phase(report, "source_pretraining")
        target = _phase(report, "target_finetuning")
        _transfer_identity(directory, stage, source, target)
        if (source != artifacts["source"] or target != artifacts["target"]
                or data["plan_sha256"] != plan["data"]["plan"]["sha256"]
                or stage["predictions_sha256"] != heldout["predictions"]["sha256"]
                or sha256_file(directory / "heldout-stage.json") != heldout["manifest"]["sha256"]
                or stage["heldout_h5"]["sha256"] != data_phase["heldout"]["sha256"]
                or data["heldout"]["sha256"] != data_phase["heldout"]["sha256"]):
            raise ValueError(f"Transfer held-out source/data lineage mismatch: {path}")
        filename, count = NATIVE[study]["S5"]
        slots.append(_slot(
            directory / f"{filename}.csv", study=study, role="S5", protocol="native", model=model, seed=plan["target"]["seed"],
            identity={**identity, "source_checkpoint": source["checkpoint"], "checkpoint": target["checkpoint"]},
            record=heldout["predictions"], count=count,
            expected=[report["metrics"], heldout["metrics"], stage["metrics"], _phase(report, "heldout_prediction")],
        ))
    return slots


def _transfer_identity(directory, stage, source, target):
    for name, record in (("source", source), ("target", target)):
        if (stage[f"{name}_manifest_sha256"] != record["manifest"]["sha256"]
                or stage[f"{name}_checkpoint_sha256"] != record["checkpoint"]["sha256"]):
            raise ValueError(f"Transfer {name} checkpoint/manifest identity mismatch")
    if sha256_file(directory / "target-stage.json") != target["manifest"]["sha256"]:
        raise ValueError("Delivered target stage does not match its frozen manifest")
    if (directory / "source-stage.json").exists() and sha256_file(directory / "source-stage.json") != source["manifest"]["sha256"]:
        raise ValueError("Delivered source stage does not match its frozen manifest")


def _label_identity(slot):
    return plan_sha256({"test_rows": _rows_key(slot)})


def _reference_q_rows(prepared, protocol, partition, count, cache):
    """Independently verify one shared label carrier per protocol."""
    record = partition["models"]["LD_Paper"]["heldout"]
    proof = partition["partitions"]["heldout"]
    path = Path(record["path"])
    expected_path = Path(prepared["manifest"]["path"]).parent / protocol / "LD_Paper/heldout.h5"
    key = (prepared["manifest"]["sha256"], protocol)
    if key not in cache:
        import h5py

        if (not path.is_absolute() or path != expected_path or path.resolve() != path
                or sha256_file(path) != record["sha256"]):
            raise ValueError(f"Q shared held-out HDF5 identity mismatch: {path}")
        with h5py.File(path, "r") as h5:
            ids = h5["split/source_segment_idx"][:].reshape(-1)
            centers = h5["time/window_center_s"][:].reshape(-1)
            labels = h5["y_range_km"][:].reshape(-1).astype("<f4")
        if (len(ids) != count or len(centers) != count or len(labels) != count
                or ids.tolist() != proof["legacy_source_segment_idx"]
                or centers.tolist() != proof["window_center_s"]
                or hashlib.sha256(labels.tobytes()).hexdigest() != proof["label_float32_sha256"]):
            raise ValueError(f"Q shared held-out IDs, centers, or labels do not match the data proof: {path}")
        rows = list(zip(ids.tolist(), centers.tolist(), labels.tolist(), strict=True))
        cache[key] = rows
    return cache[key], record


def _q(path, report, plan, identity, artifacts, reference_cache):
    directory = path.parent / "reports"
    case, prepared, warm = plan["case"], plan["data"]["prepared"], plan["data"]["warm_start"]
    protocol, model = case["protocol"], case["model"]
    proof_file = directory / "native-q-data-manifest.json"
    proof = _read(proof_file)
    before, fit, heldout = (_phase(report, name) for name in ("prerequisites", "target_fit", "heldout_delivery"))
    stage = _read(directory / "heldout-stage.json")
    if (sha256_file(proof_file) != prepared["manifest"]["sha256"]
            or (proof["schema"], proof["status"], proof["profile"], proof["pack"]) != (DATA_SCHEMA, "PASS", "formal", "base_pack")
            or case != artifacts["case"] or case != _read(directory / "case.json")
            or before != artifacts["prerequisites"] or fit != artifacts["target"] or heldout != artifacts["heldout"]
            or before["prepared"] != prepared or before["warm_start"] != warm or before["heldout_opened"] is not False
            or fit["epochs"] != 100 or report["metrics"]["epochs"] != 100
            or report["metrics"]["heldout_evaluated"] is not True
            or sha256_file(directory / "target-stage.json") != fit["manifest"]["sha256"]):
        raise ValueError(f"Q case, source/data identity, or fitting budget mismatch: {path}")
    partition = proof["protocols"][protocol]
    _, train, val, count, purge, _ = Q_CONTRACTS[protocol]
    counts = {"train": train - purge, "validation": val, "heldout": count}
    if before["counts"] != counts or partition["emitted_counts"] != counts or partition["full_counts"] != counts:
        raise ValueError(f"Q shared split count mismatch: {path}")
    data = partition["models"][model]["heldout"]
    rows_proof = partition["partitions"]["heldout"]
    if heldout["label_float32_sha256"] != rows_proof["label_float32_sha256"]:
        raise ValueError(f"Q held-out label identity mismatch: {path}")
    if model == "ACA_Author":
        if (warm is not None or stage["checkpoint_sha256"] != fit["checkpoint"]["sha256"]
                or stage["prediction"] != heldout["predictions"]
                or _read(directory / "target-stage.json")["metadata"]["data_manifest_sha256"] != prepared["manifest"]["sha256"]):
            raise ValueError(f"Q ACA scratch checkpoint/data lineage mismatch: {path}")
    else:
        _transfer_identity(directory, stage, warm, fit)
        if stage["heldout_h5"]["sha256"] != data["sha256"] or stage["predictions_sha256"] != heldout["predictions"]["sha256"]:
            raise ValueError(f"Q transfer held-out lineage mismatch: {path}")
    reference, reference_artifact = _reference_q_rows(prepared, protocol, partition, count, reference_cache)
    return _slot(
        directory / "heldout-predictions.csv", study=report["study"], role="S5", protocol=protocol, model=model, seed=case["seed"],
        identity={**identity, "prepared": prepared, "warm_start": warm, "checkpoint": fit["checkpoint"],
                  "heldout": data, "shared_label_carrier": reference_artifact},
        record=heldout["predictions"], count=count, expected=[report["metrics"], heldout["metrics"], stage["metrics"]],
        expected_rows=reference,
    )


def _q_keys():
    return [(protocol, model, seed) for protocol in Q_CONTRACTS for model in MODELS for seed in SEEDS]


def summarize_q(slots):
    by_key, test_ids, warm_starts = {}, {}, {}
    prepared = None
    executable = None
    expected_keys = _q_keys()
    for slot in slots:
        key = (slot.protocol, slot.model, slot.seed)
        if key not in expected_keys or key in by_key:
            raise ValueError(f"Unexpected or duplicate Q slot: {key}")
        by_key[key] = slot
        prepared = prepared or slot.identity["prepared"]
        run_executable = (slot.identity["code_sha256"], slot.identity["uv_lock_sha256"])
        executable = executable or run_executable
        if executable != run_executable:
            raise ValueError(f"Q executable code or frozen environment digest differs: {key}")
        warm = slot.identity["warm_start"]
        test_id = _label_identity(slot)
        if (prepared != slot.identity["prepared"]
                or warm_starts.setdefault(slot.model, warm) != warm
                or test_ids.setdefault(slot.protocol, test_id) != test_id):
            raise ValueError(f"Q prepared data, source checkpoint, test IDs, times or labels disagree: {key}")
    aggregate = []
    if len(by_key) == len(expected_keys):
        for model in MODELS:
            for metric in METRICS:
                values = [mean(by_key[protocol, model, seed].metrics[metric] for protocol in Q_CONTRACTS) for seed in SEEDS]
                aggregate.append({"model": model, "metric": metric, "n_seeds": len(values),
                                  **dict(zip((f"seed_{seed}" for seed in SEEDS), values, strict=True)),
                                  "mean_km": mean(values), "sample_sd_km": stdev(values)})
    return by_key, aggregate


def _native_figure(plt, slots, study):
    fig, axes = plt.subplots(len(slots), 2, figsize=(10.4, 1.35 + 2.35 * len(slots)),
                             layout="constrained", squeeze=False)
    fig.suptitle(f"{slots[0].model} · paper-derived SwellEx protocol", fontweight="bold")
    max_error = max(abs(row.residual_km) for slot in slots for row in slot.rows)
    ranges = [value for slot in slots for row in slot.rows for value in (row.true_km, row.predicted_km)]
    margin = max(0.05, (max(ranges) - min(ranges)) * .07)
    range_limits = (min(ranges) - margin, max(ranges) + margin)
    for (track, error), slot in zip(axes, slots, strict=True):
        t = [row.time_s for row in slot.rows]
        actual = [row.true_km for row in slot.rows]
        pred = [row.predicted_km for row in slot.rows]
        track.scatter(t, pred, s=8, color="#0072B2", marker="o", label="Prediction", alpha=.76)
        track.scatter(t, actual, s=9, color="#222222", marker="+", label="Reference")
        track.set(title=f"{slot.role} · {len(t)} held-out windows", ylabel="Range (km)",
                  xlabel="Recording time (s)", ylim=range_limits)
        error.scatter(t, [abs(row.residual_km) for row in slot.rows], s=8, color="#9A5300", marker="s", alpha=.76)
        error.set(title=f"MAE {slot.metrics['mae_km']:.3f} km · RMSE {slot.metrics['rmse_km']:.3f} km",
                  ylabel="Absolute error (km)", xlabel="Recording time (s)", ylim=(0, max(0.05, max_error * 1.10)))
        for ax in (track, error):
            ax.grid(axis="y", alpha=.22)
            ax.set_axisbelow(True)
    axes[0, 0].legend(loc="best", ncols=2)
    return fig, f"native-{study}"


def _q_figure(plt, slots, metric):
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7), layout="constrained", sharey=True)
    fig.suptitle(f"Unified Q held-out {metric.split('_')[0].upper()} · all supplied seeds", fontweight="bold")
    markers = ("o", "^", "s")
    colors = ("#0072B2", "#9A5300", "#007A5E")
    top = 0.05
    for ax, protocol in zip(axes.flat, Q_CONTRACTS, strict=True):
        total = sum(key[0] == protocol for key in slots)
        ax.set(title=f"{protocol} · {Q_CONTRACTS[protocol][3]} held-out windows · {total}/9 runs",
               ylabel=f"{metric.split('_')[0].upper()} (km)", xticks=range(len(MODELS)), xticklabels=MODELS,
               xlim=(-0.52, len(MODELS)-0.48))
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        for x, model in enumerate(MODELS):
            values = []
            for seed, offset, marker in zip(SEEDS, (-.19, 0, .19), markers, strict=True):
                slot = slots.get((protocol, model, seed))
                if slot is not None:
                    value = slot.metrics[metric]
                    ax.scatter(x + offset, value, marker=marker, s=38, color=colors[x], zorder=3)
                    values.append(value)
                    top = max(top, value)
            if len(values) == len(SEEDS):
                avg, sd = mean(values), stdev(values)
                if avg < sd:
                    # The metric scale begins at zero. Preserve the numerical SD in the tabular delivery.
                    ax.annotate("SD crosses zero", (x+.33, avg+sd), xytext=(0, 4),
                                textcoords="offset points", ha="center", fontsize=7)
                ax.errorbar(x + .33, avg, yerr=[[min(sd, avg)], [sd]], fmt="D", color="#252525",
                            capsize=3, markersize=4, zorder=4)
                top = max(top, avg + sd)
            elif not values:
                ax.text(x, .07, "Missing", transform=ax.get_xaxis_transform(), ha="center", color="#555555")
    axes.flat[0].set_ylim(0, top * 1.18)
    handles = [Line2D([], [], marker=marker, linestyle="none", color="#252525", label=str(seed))
               for seed, marker in zip(SEEDS, markers, strict=True)]
    handles.append(Line2D([], [], marker="D", linestyle="-", color="#252525", label="Mean ± sample SD (n=3)"))
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    return fig, f"unified-q-{metric}"


def _write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def _format_table_row(row, fields):
    values = (row.get(key) for key in fields)
    return "| " + " | ".join("—" if v is None else f"{v:.6f}" if isinstance(v, float) else str(v) for v in values) + " |"


def _md_table(fields, rows):
    return "\n".join([_format_table_row(dict(zip(fields, fields)), fields),
                      _format_table_row(dict.fromkeys(fields, "---"), fields),
                      *(_format_table_row(row, fields) for row in rows)])


def _slot_row(slot, **key):
    if slot is None:
        return {**key, "status": "MISSING"}
    return {**key, "status": "PASS", **slot.metrics, **{field: slot.identity[field] for field in (
        "run_id", "study_plan_sha256", "config_sha256", "source_sha256")},
        "gate_run_id": slot.identity["gate"]["run_id"],
        "test_identity_sha256": _label_identity(slot),
    }


def build_report(native_reports, q_reports, *, output, gate_root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    native, q = {}, []
    reference_cache = {}
    seen = set()
    for inputs, is_q in ((native_reports, False), (q_reports, True)):
        for path in inputs:
            report, plan, identity, artifacts = _formal(path.absolute(), gate_root.absolute())
            study = report["study"]
            if identity["run_id"] in seen or (is_q and study != "nativeq-target") or (not is_q and study not in NATIVE):
                raise ValueError(f"Duplicate or unexpected study input: {path}")
            seen.add(identity["run_id"])
            if is_q:
                q.append(_q(path, report, plan, identity, artifacts, reference_cache))
            else:
                if study in native:
                    raise ValueError(f"Multiple native runs supplied for {study}")
                native[study] = _native(path, report, plan, identity, artifacts)
    by_key, aggregate = summarize_q(q)
    native_slots = {(slot.study, slot.role): slot for slots in native.values() for slot in slots}
    native_rows = [_slot_row(native_slots.get((study, role)), study=study, role=role)
                   for study, roles in NATIVE.items() for role in roles]
    q_rows = [_slot_row(by_key.get((protocol, model, seed)), protocol=protocol, model=model, seed=seed)
              for protocol, model, seed in _q_keys()]
    fields = ("status", "samples", *METRICS, "run_id", "gate_run_id", "study_plan_sha256", "config_sha256",
              "source_sha256", "test_identity_sha256")
    aggregate_fields = ("model", "metric", "n_seeds", *(f"seed_{seed}" for seed in SEEDS), "mean_km", "sample_sd_km")
    output.mkdir(parents=True, exist_ok=False)
    _write_csv(output / "native-slots.csv", ("study", "role", "pcl_5_percent", *fields), native_rows)
    _write_csv(output / "slots.csv", ("protocol", "model", "seed", *fields), q_rows)
    _write_csv(output / "equal-weight.csv", aggregate_fields, aggregate)
    (output / "native-slots.md").write_text(
        "# Paper-derived SwellEx protocols\n\nEach protocol uses its own held-out selection and model-native input. "
        "The range-time panels use unconnected points at the original recording times.\n\n"
        + _md_table(("study", "role", *fields[:4], "pcl_5_percent", "run_id"), native_rows) + "\n", encoding="utf-8")
    (output / "slots.md").write_text(
        "# Unified Q held-out slots\n\nEach supplied run uses the same executable and environment digests and is verified against the shared protocol labels. "
        "MAE and RMSE are recomputed from the exported prediction CSV in km.\n\n"
        + _md_table(("protocol", "model", "seed", *fields[:4], "run_id"), q_rows) + "\n", encoding="utf-8")
    complete = len(by_key) == len(_q_keys())
    (output / "equal-weight.md").write_text(
        "# Four-protocol equal-weight seed summary\n\n" + PROTOCOL_NOTE + "\n\n"
        + (_md_table(aggregate_fields, aggregate) if complete else
           f"Unavailable. Verified {len(by_key)}/{len(_q_keys())} required slots.") + "\n", encoding="utf-8")
    with matplotlib.rc_context({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False,
                                "axes.spines.right": False, "figure.facecolor": "white"}):
        figures = [_native_figure(plt, native[study], study) for study in NATIVE if study in native]
        if by_key:
            figures.extend(_q_figure(plt, by_key, metric) for metric in METRICS)
        dimensions = {}
        for fig, name in figures:
            dimensions[name] = fig.get_size_inches().tolist()
            for fmt in ("png", "pdf"):
                fig.savefig(output / f"{name}.{fmt}", dpi=300, facecolor="white")
            plt.close(fig)
    manifest = {
        "schema": "swellex-complete-methods-report-v1", "status": "PASS",
        "scope": "Verified paper-study deliveries; formal experiment completeness reported separately",
        "aggregation": PROTOCOL_NOTE,
        "q_label_check": {
            "carrier": "Per-protocol shared LD held-out HDF5 with verified SHA-256 and exact prepared ID/time/float32-label proof",
            "csv_time_absolute_tolerance_s": TIME_TOLERANCE,
            "csv_label_absolute_tolerance_km": TIME_TOLERANCE,
        },
        "metrics_source": "MAE and RMSE recomputed from delivered rounded CSVs; ACA PCL verified within rounding bounds",
        "plot_sd_boundary": "When the SD lower endpoint is negative, the figure marks the crossing and starts at zero.",
        "native_runs_supplied": list(native), "q_slots_expected": len(_q_keys()), "q_slots_verified": len(by_key),
        "q_complete": complete, "q_missing": [list(key) for key in _q_keys() if key not in by_key],
        "inputs": [{"study": slot.study, "protocol": slot.protocol, "model": slot.model, "seed": slot.seed,
                    "role": slot.role, **slot.identity} for slot in [*native_slots.values(), *q]],
        "plot": {"matplotlib": matplotlib.__version__, "dpi": 300, "figure_inches": dimensions,
                 "native_alt_text": "Separate range and absolute-error scatter panels over recording time for each native held-out arm.",
                 "q_alt_text": "Each Q panel shows three methods, individual seed metrics, and mean with sample SD for complete seed groups."},
        "report_code_sha256": sha256_file(Path(__file__)),
        "files": [{"path": path.name, "sha256": sha256_file(path)} for path in sorted(output.iterdir())],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--native-report", type=Path, action="append", default=[])
    parser.add_argument("--q-report", type=Path, action="append", default=[])
    parser.add_argument("--gate-root", type=Path, required=True, help="Directory containing original run-id folders.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.native_report and not args.q_report:
        parser.error("Provide at least one explicit formal report path.")
    result = build_report(args.native_report, args.q_report, output=args.output, gate_root=args.gate_root)
    print(json.dumps({key: result[key] for key in ("status", "native_runs_supplied", "q_slots_verified", "q_complete")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
