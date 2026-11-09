"""Train and evaluate the complete Niu2019 hierarchy from prepared MAG HDF5."""
from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path
import re

import h5py
import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from scripts.network_training.common.prediction_utils import write_predictions_csv
from scripts.network_training.neural.paper_models.niu2019 import (
    COARSE, ROLES, Niu2019Prediction, build_classifier, route_predictions,
)
from scripts.network_training.neural.training_utils import seed_everything
from scripts.network_training.neural.transfer.contracts import Artifact, sha256_file
from scripts.network_training.neural.transfer.niu2019_data import (
    AXES, GEOMETRY, PHYSICAL_PLAN_SHA256, SimulationRows, classifier_rows, measured_rows,
    simulation_indices, simulation_rows, validate_mag,
)


RECIPE = "swellex-niu2019-fixed-v1"
BATCH_SIZE = 384
BASE_SEED = 2026
VALIDATION_INTERVAL = 100
ADAM = {"lr": 1e-3, "betas": (.9, .999), "eps": 1e-8, "weight_decay": 0., "amsgrad": False}
UPDATES = {role: 1000 if role == COARSE else 2000 if role.startswith("range_") else 500 for role in ROLES}


def _record(path):
    return {"path": str(path), "sha256": sha256_file(path)}


def _write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _artifact(path_record):
    return Artifact(Path(path_record["path"]), path_record["sha256"])


@contextmanager
def _full_precision():
    before = (torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        with torch.autocast(device_type="cuda", enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(before[0])
        torch.backends.cudnn.allow_tf32 = before[1]
        torch.backends.cudnn.benchmark = before[2]


def _train_batches(size, batch, seed):
    """Use independent shuffled full cycles, retaining the remainder before each next cycle."""
    if size < 1 or batch < 1:
        raise ValueError("A classifier needs nonempty fitting rows and a positive batch size.")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(size, generator=generator)
    start = 0
    while True:
        chunks = []
        pending = batch
        while pending:
            count = min(pending, size - start)
            chunks.append(order[start:start + count])
            start += count
            pending -= count
            if start == size:
                order = torch.randperm(size, generator=generator)
                start = 0
        yield torch.cat(chunks)


@torch.inference_mode()
def _validation_ce(model, x, y, device):
    model.eval()
    losses = []
    for features, labels in zip(x.split(BATCH_SIZE), y.split(BATCH_SIZE), strict=True):
        losses.append(float(cross_entropy(model(features.to(device)), labels.to(device), reduction="sum")))
    loss = math.fsum(losses) / len(y)
    if not math.isfinite(loss):
        raise ValueError("Nonfinite Niu2019 simulation validation CE.")
    return loss


def _fit_role(role, index, train: SimulationRows, validation: SimulationRows, identity, output, device, updates):
    train_rows, train_labels = classifier_rows(train, role)
    val_rows, val_labels = classifier_rows(validation, role)
    classes = AXES.class_counts()[role]
    if any(len(labels) == 0 or len(labels.unique()) != classes for labels in (train_labels, val_labels)):
        raise ValueError(f"Simulation fitting or validation does not cover all {role} physical classes.")
    features = train.features[train_rows]
    val_features = validation.features[val_rows]
    seed = BASE_SEED + index
    seed_everything(seed)
    model = build_classifier(role, GEOMETRY, AXES).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), **ADAM)
    output.mkdir(exist_ok=False)
    manifest = output / "manifest.json"
    stage_identity = {**identity, "role": role, "seed": seed, "classes": classes,
                      "parameters": sum(parameter.numel() for parameter in model.parameters())}
    stage = {"status": "RUNNING", "identity": stage_identity, "target_optimizer_updates": updates,
             "train_rows": len(train_labels), "validation_rows": len(val_labels), "history": [],
             "optimizer": {"name": "Adam", **ADAM}, "optimizer_state_entries_at_start": len(optimizer.state)}
    _write_json(manifest, stage)
    best_step, best_ce, best = 0, math.inf, None
    batches = _train_batches(len(train_labels), BATCH_SIZE, seed)
    try:
        for step in range(1, updates + 1):
            model.train()
            batch = next(batches)
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(model(features[batch].to(device)), train_labels[batch].to(device))
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite Niu2019 training CE at {role} update {step}.")
            loss.backward()
            optimizer.step()
            if step % VALIDATION_INTERVAL == 0 or step == updates:
                val_ce = _validation_ce(model, val_features, val_labels, device)
                stage["history"].append({"optimizer_update": step, "training_batch_ce": float(loss.detach()),
                                         "simulation_validation_mean_ce": val_ce})
                if val_ce < best_ce:
                    best_step, best_ce = step, val_ce
                    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                _write_json(manifest, stage)
                print(f"niu2019 {role} update={step}/{updates} validation_ce={val_ce:.8g}", flush=True)
        checkpoint = output / "best.pt"
        temporary = output / "best.pt.tmp"
        torch.save({"identity": stage_identity, "selected_update": best_step, "model_state": best}, temporary)
        temporary.replace(checkpoint)
        stage.update(status="PASS", completed_optimizer_updates=updates,
                     selected_update=best_step, selected_validation_mean_ce=best_ce, checkpoint=_record(checkpoint))
    except BaseException as exc:
        stage.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _write_json(manifest, stage)
    return stage, _record(manifest)


def _load_selected(stages, device):
    models = {}
    for role in ROLES:
        stage = stages[role]
        artifact = _artifact(stage["checkpoint"])
        raw = artifact.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != artifact.sha256:
            raise ValueError(f"Selected checkpoint bytes differ for {role}.")
        state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
        if state["identity"] != stage["identity"] or state["selected_update"] != stage["selected_update"]:
            raise ValueError(f"Selected checkpoint metadata differs for {role}.")
        model = build_classifier(role, GEOMETRY, AXES)
        model.load_state_dict(state["model_state"], strict=True)
        models[role] = model.to(device=device, dtype=torch.float32).eval()
    return models


def _predict(x, models, device):
    routed = [route_predictions(batch.to(device), models, AXES) for batch in x.split(BATCH_SIZE)]
    return Niu2019Prediction(*(torch.cat([result[field].cpu() for result in routed]) for field in range(3)))


def _expected_coarse(ranges: Tensor) -> list[int | None]:
    low, *_, high = AXES.coarse_range_edges_km
    covered = (ranges >= low) & (ranges <= high)
    expected = [None] * len(ranges)
    for i, predicted in zip(torch.where(covered)[0].tolist(), AXES.coarse_classes(ranges[covered]).tolist(), strict=True):
        expected[i] = predicted
    return expected


def _prediction_rows(ranges, depths, prediction):
    for true_r, true_d, expected_c, predicted_c, pred_r, pred_d in zip(
        ranges.tolist(), depths.tolist(), _expected_coarse(ranges), prediction.coarse_class.tolist(),
        prediction.range_km.tolist(), prediction.depth_m.tolist(), strict=True,
    ):
        yield {"coarse_pred_class": predicted_c, "coarse_true_class": expected_c,
               "pred_range_km": pred_r, "true_range_km": true_r, "range_error_km": pred_r - true_r,
               "pred_depth_m": pred_d, "depth_reference_m": true_d, "depth_error_m": pred_d - true_d}


def _metrics(rows, *, nominal_depth=False):
    count = len(rows)
    labeled = [row for row in rows if row["coarse_true_class"] is not None]
    coarse_correct = sum(row["coarse_pred_class"] == row["coarse_true_class"] for row in labeled)
    range_error = [row["range_error_km"] for row in rows]
    depth_error = [row["depth_error_m"] for row in rows]
    depth_key = "nominal_depth_proxy" if nominal_depth else "depth"
    return {
        "samples": count, "coarse_labeled_samples": len(labeled),
        "coarse_out_of_support_samples": count - len(labeled),
        "coarse_accuracy_pct": 100 * coarse_correct / len(labeled) if labeled else None,
        "mae_km": math.fsum(map(abs, range_error)) / count,
        "rmse_km": math.sqrt(math.fsum(error * error for error in range_error) / count),
        "bias_km": math.fsum(range_error) / count,
        f"{depth_key}_mae_m": math.fsum(map(abs, depth_error)) / count,
        f"{depth_key}_rmse_m": math.sqrt(math.fsum(error * error for error in depth_error) / count),
        f"{depth_key}_bias_m": math.fsum(depth_error) / count,
    }


def _stratify(rows, field, *, nominal_depth=False):
    groups = {}
    for row in rows:
        groups.setdefault(row[field], []).append(row)
    return {key: _metrics(group, nominal_depth=nominal_depth) for key, group in groups.items()}


def _export_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return _record(path)


def _simulation_evaluation(rows, models, device, output):
    prediction = _predict(rows.features, models, device)
    routed = [{"sample": i, "environment_id": env, "coordinate_id": coord, **estimate}
              for i, (env, coord, estimate) in enumerate(zip(
                  rows.environments, rows.coordinate_ids, _prediction_rows(rows.range_km, rows.depth_m, prediction), strict=True,
              ))]
    return {"predictions": _export_rows(output / "simulation-predictions.csv", routed), "metrics": _metrics(routed),
            "by_environment": _stratify(routed, "environment_id")}


def _measured_evaluation(rows, models, device, output):
    prediction = _predict(rows.features, models, device)
    ranges = torch.from_numpy(rows.range_km)
    depths = torch.full_like(ranges, rows.nominal_depth_m)
    routed = [{"sample": i, "source_segment_idx": segment, "window_center_s": center,
               "event_id": event, "group_id": group, "chirp_shape": shape, **estimate}
              for i, (segment, center, event, group, shape, estimate) in enumerate(zip(
                  rows.segment_indices, rows.center_s, rows.event_ids, rows.group_ids, rows.shape_hypotheses,
                  _prediction_rows(ranges, depths, prediction), strict=True,
              ))]
    measured_metrics = _metrics(routed, nominal_depth=True)
    by_group = _stratify(routed, "group_id", nominal_depth=True)
    by_chirp_shape = _stratify(routed, "chirp_shape", nominal_depth=True)
    for row in routed:
        row["nominal_depth_proxy_m"] = row.pop("depth_reference_m")
        row["nominal_depth_proxy_error_m"] = row.pop("depth_error_m")
    path = output / "measured-range-predictions.csv"
    write_predictions_csv([(row["sample"], row["source_segment_idx"], row["window_center_s"],
                            row["pred_range_km"], row["true_range_km"], abs(row["range_error_km"])) for row in routed], path)
    return {
        "range_predictions": _record(path),
        "routed_predictions": _export_rows(output / "measured-routed-predictions.csv", routed),
        "metrics": measured_metrics, "by_group": by_group,
        "by_chirp_shape": by_chirp_shape, "group_count": len(set(rows.group_ids)),
        "label_provenance": rows.label_provenance, "nominal_depth_m": rows.nominal_depth_m,
    }


def run_niu2019(*, source_bank: Artifact, measured_holdout: Artifact, code_manifest: Artifact,
                output_dir: Path, profile: str, run_id: str, device_index: int) -> dict:
    """Fit all nine independently, then evaluate isolated simulation and measured holdouts."""
    if profile not in ("gate", "formal") or not isinstance(run_id, str) or not run_id:
        raise ValueError("Niu2019 requires an explicit gate/formal profile and run identity.")
    if type(device_index) is not int or device_index < 0 or not torch.cuda.is_available() or device_index >= torch.cuda.device_count():
        raise RuntimeError("Niu2019 requires the selected CUDA device.")
    if (not source_bank.path.is_absolute() or not measured_holdout.path.is_absolute()
            or not isinstance(measured_holdout.sha256, str) or re.fullmatch(r"[0-9a-f]{64}", measured_holdout.sha256) is None
            or source_bank.sha256 == measured_holdout.sha256 or source_bank.path == measured_holdout.path):
        raise ValueError("Niu2019 requires distinct, absolute source and measured holdout artifact pins.")
    device = torch.device(f"cuda:{device_index}")
    code_path = code_manifest.verify()
    code_bytes = code_path.read_bytes()
    if hashlib.sha256(code_bytes).hexdigest() != code_manifest.sha256:
        raise ValueError("Niu2019 code manifest changed while reading.")
    code = json.loads(code_bytes)
    if (code.get("run_id"), code.get("pack"), code.get("suite")) != (run_id, "base_pack", "paper-study"):
        raise ValueError("Niu2019 code manifest must match the frozen public paper-study run.")
    output = Path(output_dir).absolute()
    source_path = source_bank.verify()
    if source_path != source_bank.path:
        raise ValueError("Source bank must use its pinned canonical path.")
    output.mkdir(exist_ok=False)
    summary_path = output / "summary.json"
    identity = {"schema": "swellex-niu2019-checkpoint-v1", "pack": "base_pack", "study": "niu2019",
                "method": "MAG", "run_id": run_id, "profile": profile, "recipe": RECIPE,
                "source_bank": source_bank.identity(), "code_manifest": code_manifest.identity(),
                "declared_measured_holdout": {"path": str(measured_holdout.path), "sha256": measured_holdout.sha256},
                "physical_plan_sha256": PHYSICAL_PLAN_SHA256, "geometry": asdict(GEOMETRY),
                "class_axes": asdict(AXES), "cuda_device": torch.cuda.get_device_name(device),
                "torch_version": str(torch.__version__), "precision": "float32-no-AMP-no-TF32",
                "architecture": "Table I 1D ResNet50 with disclosed ResNet-v1 padding, BN, projections and strides",
                "initialization": "independent networks, Kaiming fan-out normal convolution, default BN and linear",
                "training_sampler": "independent per-role seeded shuffled full cycles; exact full-size optimizer batches",
                "validation_partition": "simulation only; same support as each role's training labels",
                "batch_size": BATCH_SIZE}
    summary = {"status": "RUNNING", "identity": identity, "batch_size": BATCH_SIZE, "stages": {},
               "validation_interval_updates": VALIDATION_INTERVAL, "selection": "minimum simulation validation mean CE; earliest tie",
               "measured_finetune": False, "gradient_clip_norm": None, "lr_schedule": "constant",
               "budget_scope": "Fixed reduced-update SwellEx migration with all nine full networks.",
               "simulation": None, "measured": None}
    _write_json(summary_path, summary)
    stages = {}
    try:
        with _full_precision(), h5py.File(source_path, "r") as source:
            identity["input_signature"] = validate_mag(source, domain="simulation", role="source")
            splits = simulation_indices(source)
            train = simulation_rows(source, "train", splits["train"])
            validation = simulation_rows(source, "val", splits["val"])
            for index, role in enumerate(ROLES):
                updates = UPDATES[role] if profile == "formal" else 1
                stage, record = _fit_role(role, index, train, validation, identity, output / role, device, updates)
                stages[role] = stage
                summary["stages"][role] = record
                _write_json(summary_path, summary)
            models = _load_selected(stages, device)
            summary["selected_checkpoints_reloaded"] = True
            if profile == "formal":
                test = simulation_rows(source, "test", splits["test"])
                summary["simulation"] = _simulation_evaluation(test, models, device, output)
                holdout_path = measured_holdout.verify()
                if holdout_path != measured_holdout.path:
                    raise ValueError("Measured holdout must use its pinned canonical path.")
                with h5py.File(holdout_path, "r") as holdout:
                    if validate_mag(holdout, domain="measured", role="heldout") != identity["input_signature"]:
                        raise ValueError("Measured MAG signature differs from its simulation source bank.")
                    measured = measured_rows(holdout)
                    summary["measured"] = _measured_evaluation(measured, models, device, output)
                measured_holdout.verify()
                summary["measured"]["artifact"] = measured_holdout.identity()
        source_bank.verify()
        summary["status"] = "PASS"
    except BaseException as exc:
        summary.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _write_json(summary_path, summary)
    return {"status": "PASS", "summary": _record(summary_path), "stages": summary["stages"],
            "simulation": summary["simulation"], "measured": summary["measured"]}
