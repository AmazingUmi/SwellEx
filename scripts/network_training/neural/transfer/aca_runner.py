"""ACA2025 S5 fit, S59 zero-shot and two independently warm-started transfers."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path

import h5py
import torch
from torch.utils.data import DataLoader, Subset

from scripts.data_processing.aca2025_contract import CARRIER_HZ, DATA_SCHEMA, STUDY, WINDOWS, dataset_window_ids, study_partitions
from scripts.network_training.common.prediction_utils import write_predictions_csv
from scripts.network_training.neural.native_data import AcaAuthorNativeDataset
from scripts.network_training.neural.optimizers import make_optimizer
from scripts.network_training.neural.paper_models.aca_author import AcaAuthorNet
from scripts.network_training.neural.paper_models.author_configs import AcaAuthorConfig
from scripts.network_training.neural.training_utils import move_model_input, run_epoch, seed_everything, target_stats
from scripts.network_training.neural.transfer.contracts import Artifact, sha256_file


_BATCH_SIZE = 32
_LR = 1e-4


def _record(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path)}


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_manifest(artifact: Artifact) -> dict:
    payload = artifact.verify().read_bytes()
    if hashlib.sha256(payload).hexdigest() != artifact.sha256:
        raise ValueError("ACA2025 data manifest changed during read.")
    data = json.loads(payload)
    if (data.get("schema"), data.get("pack"), data.get("study"), data.get("status")) != (
        DATA_SCHEMA, "base_pack", STUDY, "PASS",
    ) or data.get("profile") not in WINDOWS:
        raise ValueError("ACA2025 requires a passing data manifest.")
    partitions = data["partitions"]
    if partitions != study_partitions(data["profile"], partitions.get("split_seed")):
        raise ValueError("ACA2025 partition plan disagrees with its fixed protocol.")
    return data


def _open_event(stack: ExitStack, manifest: dict, event: str, role: str):
    record = manifest["events"][event][role]
    artifact = Artifact(Path(record["path"]), record["sha256"])
    path = artifact.verify()
    windows = dataset_window_ids(manifest["partitions"], event, role)
    with h5py.File(path, "r") as h5:
        if (h5.attrs.get("schema"), h5.attrs.get("pack"), h5.attrs.get("study"),
                h5.attrs.get("event"), h5.attrs.get("profile"), h5.attrs.get("role")) != (
            DATA_SCHEMA, "base_pack", STUDY, event, manifest["profile"], role,
        ):
            raise ValueError(f"ACA2025 wrong HDF5 identity: {event}-{role}.")
    dataset = AcaAuthorNativeDataset([path], normalize_input=False)
    stack.callback(dataset.close)
    if (dataset.source_segment_idx != [row + 1 for row in windows]
            or dataset.window_start_s != windows
            or dataset.window_center_s != [row + .5 for row in windows]
            or dataset.window_stop_s != [row + 1 for row in windows]
            or record["samples"] != len(dataset)):
        raise ValueError(f"ACA2025 lost its original window IDs or exact support: {event}.")
    if (dataset.input_signature != record["input_signature"]
            or dataset.native_input_signature != record["native_input_signature"]
            or dataset.input_signature["frequency_hz"] != list(CARRIER_HZ)):
        raise ValueError(f"ACA2025 input signature mismatch: {event}.")
    return dataset, artifact


def _indices(dataset, raw_rows):
    lookup = {row - 1: index for index, row in enumerate(dataset.source_segment_idx)}
    if not raw_rows or any(row not in lookup for row in raw_rows):
        raise ValueError("ACA2025 empty or out-of-bounds partition.")
    return [lookup[row] for row in raw_rows]


def _loader(dataset, raw_rows, *, shuffle=False, seed=0):
    indices = _indices(dataset, raw_rows)
    return DataLoader(Subset(dataset, indices), batch_size=_BATCH_SIZE, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed))


def _load_checkpoint(model, record, expected_metadata):
    payload = Path(record["path"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError("ACA2025 checkpoint SHA256 mismatch.")
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if state["metadata"] != expected_metadata:
        raise ValueError("ACA2025 checkpoint identity mismatch.")
    model.load_state_dict(state["model_state"], strict=True)
    return state["epoch"]


def _fit(*, dataset, train_rows, val_rows, model_config, identity, output, epochs,
         seed, device, source=None):
    seed_everything(seed)
    model = AcaAuthorNet(model_config)
    if source is None:
        labels = torch.tensor([dataset.labels[index] for index in _indices(dataset, train_rows)], dtype=torch.float32)
        mean, std = target_stats(labels)
        model.configure_training(labels, mean, std, train_indices=train_rows)
    else:
        _load_checkpoint(model, source["checkpoint"], source["metadata"])
        mean, std = float(model.target_mean_km), float(model.target_std_km)
        if not (math.isfinite(mean) and math.isfinite(std) and std > 0):
            raise ValueError("ACA2025 source state has invalid target statistics.")
    model.to(device)
    optimizer = make_optimizer(model.parameters(), name="adam", lr=_LR, weight_decay=0.0)
    train = _loader(dataset, train_rows, shuffle=True, seed=seed)
    validation = _loader(dataset, val_rows, seed=seed)
    criterion = torch.nn.MSELoss()
    output.mkdir(exist_ok=False)
    report_path, checkpoint_path = output / "manifest.json", output / "best.pt"
    temporary = output / "best.pt.tmp"
    report = {
        "status": "RUNNING", "metadata": identity, "seed": seed, "epochs": epochs,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "optimizer": "Adam", "lr": _LR, "weight_decay": 0.0, "lr_schedule": "constant",
        "batch_size": _BATCH_SIZE, "grad_clip_max_norm": 0.0, "objective": "physical_km_mse",
        "target_mean_km": mean, "target_std_km": std, "optimizer_state_entries_at_start": len(optimizer.state),
        "trained_layers": "all used network layers", "select_by": "validation_rmse_km_then_earliest_epoch",
        "history": [],
    }
    if report["parameters"] != 40_502_545:
        raise ValueError("ACA2025 requires the complete 40,502,545-parameter author candidate.")
    best = math.inf
    try:
        for epoch in range(1, epochs + 1):
            train_metrics = run_epoch(model, train, criterion, device, mean, std, "km", optimizer, grad_clip_max_norm=0.0)
            val_metrics = run_epoch(model, validation, criterion, device, mean, std, "km")
            report["history"].append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
            rmse = val_metrics["rmse_km"]
            if not math.isfinite(rmse):
                raise ValueError("ACA2025 validation RMSE is nonfinite.")
            if rmse < best:
                best = rmse
                report["best_epoch"] = epoch
                torch.save({"metadata": identity, "epoch": epoch, "model_state": model.state_dict()}, temporary)
            _write_json(report_path, report)
            print(f"ACA2025 {identity['stage']} epoch {epoch}/{epochs}: validation RMSE {rmse:.6f} km", flush=True)
        temporary.replace(checkpoint_path)
        report["checkpoint"] = _record(checkpoint_path)
        report["status"] = "PASS"
        _write_json(report_path, report)
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(report_path, report)
        raise
    return report, _record(report_path)


@torch.inference_mode()
def _evaluate(*, stage, dataset, raw_rows, model_config, path, device):
    model = AcaAuthorNet(model_config)
    epoch = _load_checkpoint(model, stage["checkpoint"], stage["metadata"])
    model.to(device).eval()
    rows = []
    for features, labels in _loader(dataset, raw_rows):
        _, aux = model.forward_with_aux(move_model_input(features, device))
        predictions = aux["prediction_km"].reshape(-1).cpu().tolist()
        for pred, target in zip(predictions, labels.reshape(-1).tolist(), strict=True):
            if not math.isfinite(pred) or not math.isfinite(target) or target <= 0:
                raise ValueError("ACA2025 held-out values must be finite and label positive.")
            second = raw_rows[len(rows)]
            rows.append((len(rows), second + 1, second + .5, pred, target, abs(pred - target)))
    write_predictions_csv(rows, path)
    count = len(rows)
    mse = math.fsum(row[-1] ** 2 for row in rows) / count
    return {"prediction": _record(path), "checkpoint_sha256": stage["checkpoint"]["sha256"], "selected_epoch": epoch,
            "metrics": {"samples": count, "mae_km": math.fsum(row[-1] for row in rows) / count,
                        "rmse_km": math.sqrt(mse), "mse_km2": mse,
                        "pcl_5_percent": 100 * sum(row[-1] <= 0.05 * row[4] for row in rows) / count}}


def run_aca2025(*, manifest_path: Path, manifest_sha256: str, output_dir: Path, device_index: int,
                seed: int, source_epochs: int, target_epochs: int) -> dict:
    """Run all fitting before one final shared held-out evaluation per arm."""
    if (type(device_index) is not int or device_index < 0 or not torch.cuda.is_available()
            or device_index >= torch.cuda.device_count()):
        raise RuntimeError("ACA2025 requires the requested CUDA device.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("ACA2025 requires an explicit seed.")
    data = _read_manifest(Artifact(manifest_path, manifest_sha256))
    epochs = (1, 1) if data["profile"] == "gate" else (100, 30)
    if (source_epochs, target_epochs) != epochs or any(type(value) is not int for value in (source_epochs, target_epochs)):
        raise ValueError("ACA2025 requires its preregistered epoch budget.")
    device = torch.device("cuda", device_index)
    model_config = AcaAuthorConfig(231, len(CARRIER_HZ))
    output = Path(output_dir).absolute()
    with ExitStack() as stack:
        source_data, source_artifact = _open_event(stack, data, "S5", "fit")
        target_data, target_artifact = _open_event(stack, data, "S59", "fit")
        if (source_data.input_signature != target_data.input_signature
                or source_data.native_input_signature != target_data.native_input_signature):
            raise ValueError("ACA2025 transfer physical or native input signature mismatch.")
        common = {"schema": "swellex-aca2025-checkpoint-v1", "study": STUDY, "pack": "base_pack",
                  "profile": data["profile"], "model_config": asdict(model_config), "data_manifest_sha256": manifest_sha256,
                  "input_signature": source_data.input_signature, "native_input_signature": source_data.native_input_signature}
        output.mkdir(exist_ok=False)
        source_rows, target_rows = data["partitions"]["source"], data["partitions"]["target"]
        source, source_report = _fit(
            dataset=source_data, train_rows=source_rows["train"], val_rows=source_rows["validation"],
            model_config=model_config, identity={**common, "stage": "S5-source", "dataset_sha256": source_artifact.sha256},
            output=output / "source", epochs=source_epochs, seed=seed, device=device,
        )
        stage_reports = {"S5": source_report}
        targets = {"0": source}
        for percent in ("15", "30"):
            targets[percent], stage_reports["S59-" + percent] = _fit(
                dataset=target_data, train_rows=target_rows["train"][percent], val_rows=target_rows["validation"],
                model_config=model_config,
                identity={**common, "stage": "S59-finetune-" + percent, "dataset_sha256": target_artifact.sha256,
                          "source_checkpoint_sha256": source["checkpoint"]["sha256"]},
                output=output / ("target-" + percent), epochs=target_epochs, seed=seed, device=device, source=source,
            )

        # Only now open physically separate held-out HDF5 files.
        source_heldout, source_test_artifact = _open_event(stack, data, "S5", "heldout")
        target_heldout, target_test_artifact = _open_event(stack, data, "S59", "heldout")
        for heldout in (source_heldout, target_heldout):
            if (heldout.input_signature != source_data.input_signature
                    or heldout.native_input_signature != source_data.native_input_signature):
                raise ValueError("ACA2025 held-out signature differs from fitting inputs.")
        results = {"S5": _evaluate(stage=source, dataset=source_heldout, raw_rows=source_rows["heldout"],
                                  model_config=model_config, path=output / "S5-heldout.csv", device=device)}
        for percent in ("0", "15", "30"):
            results["S59-" + percent] = _evaluate(
                stage=targets[percent], dataset=target_heldout, raw_rows=target_rows["heldout"], model_config=model_config,
                path=output / ("S59-heldout-" + percent + ".csv"), device=device,
            )
        for artifact in (source_artifact, target_artifact, source_test_artifact, target_test_artifact):
            artifact.verify()
    summary = output / "summary.json"
    _write_json(summary, {
        "status": "PASS", "schema": "swellex-aca2025-result-v1", "pack": "base_pack", "study": STUDY,
        "profile": data["profile"], "data_manifest_sha256": manifest_sha256, "stages": stage_reports,
        "target_label_budgets_including_validation": target_rows["label_budget_including_validation"],
        "target_label_budget_denominator": target_rows["denominator_eligible_windows"],
        "target_gradient_samples": {percent: len(rows) for percent, rows in target_rows["train"].items()},
        "target_shared_validation_samples_used_for_finetuning": len(target_rows["validation"]),
        "target_zero_shot_validation_samples": 0, "results": results,
        "scope": "Historical full ACA architecture, explicit SwellEx VLA protocol adaptation, separate from topic02 Q.",
    })
    return {"status": "PASS", "summary": _record(summary),
            "predictions": [result["prediction"] for result in results.values()]}
