"""Independent from-scratch full ACA fit on one frozen native-Q partition."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
import struct

import h5py
import torch

from scripts.data_processing.aca2025_contract import CARRIER_HZ
from scripts.data_processing.native_q_contract import (
    DATA_SCHEMA, GATE_COUNTS, Q_CONTRACTS, STUDY, SUPPORTED_SUBSAMPLE_STRIDES,
    compact_int_sha256, subsample_chronological_rows,
)
from scripts.network_training.common.prediction_utils import write_predictions_csv
from scripts.network_training.neural.native_data import AcaAuthorNativeDataset
from scripts.network_training.neural.paper_models.aca_author import AcaAuthorNet
from scripts.network_training.neural.paper_models.author_configs import AcaAuthorConfig
from scripts.network_training.neural.training_utils import move_model_input
from scripts.network_training.neural.transfer.aca_runner import _fit, _load_checkpoint, _loader, _record, _write_json
from scripts.network_training.neural.transfer.contracts import Artifact
from scripts.network_training.neural.transfer.data import measured_intervals, require_disjoint_intervals


def _load_data_manifest(path, expected, protocol):
    artifact = Artifact(Path(path), expected)
    payload = artifact.verify().read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Native-Q data manifest changed during read.")
    manifest = json.loads(payload)
    if (manifest.get("schema"), manifest.get("pack"), manifest.get("study"), manifest.get("status")) != (
        DATA_SCHEMA, "base_pack", STUDY, "PASS",
    ) or manifest.get("profile") not in ("gate", "formal") or set(manifest["protocols"]) != set(Q_CONTRACTS):
        raise ValueError("ACA-Q requires a passing four-Q data manifest.")
    entry = manifest["protocols"][protocol]
    _, train, validation, test, purge, _ = Q_CONTRACTS[protocol]
    expected_counts = {"train": train-purge, "validation": validation, "heldout": test}
    if (entry["full_counts"] != expected_counts
            or entry["emitted_counts"] != (GATE_COUNTS if manifest["profile"] == "gate" else expected_counts)):
        raise ValueError("ACA-Q split counts differ from the frozen support-safe protocol.")
    return manifest, entry


def _open_data(record, protocol, profile, role):
    artifact = Artifact(Path(record["path"]), record["sha256"])
    path = artifact.verify()
    with h5py.File(path, "r") as h5:
        if tuple(h5.attrs.get(key) for key in ("schema", "pack", "study", "profile", "protocol", "model", "role")) != (
            DATA_SCHEMA, "base_pack", STUDY, profile, protocol, "ACA_Author", role,
        ):
            raise ValueError("ACA-Q HDF5 role/protocol identity mismatch.")
    dataset = AcaAuthorNativeDataset([path], normalize_input=False)
    if (dataset.input_signature != record["input_signature"]
            or dataset.native_input_signature != record["native_input_signature"]
            or dataset.input_signature["frequency_hz"] != list(CARRIER_HZ)
            or record["samples"] != len(dataset)):
        dataset.close()
        raise ValueError("ACA-Q HDF5 signatures or sample count differ from the manifest.")
    return dataset, artifact


def _verify_rows(dataset, rows, proof, count, label):
    if (not isinstance(rows, list) or len(rows) != count or len(set(rows)) != count
            or any(type(row) is not int or not 0 <= row < len(dataset) for row in rows)):
        raise ValueError(f"ACA-Q invalid {label} physical row indices.")
    labels = [dataset.labels[row] for row in rows]
    label_sha = hashlib.sha256(struct.pack(f"<{len(labels)}f", *labels)).hexdigest()
    if (proof["legacy_source_segment_idx"] != [dataset.source_segment_idx[row] for row in rows]
            or proof["window_center_s"] != [dataset.window_center_s[row] for row in rows]
            or proof["label_float32_sha256"] != label_sha):
        raise ValueError(f"ACA-Q {label} differs from frozen centers, labels or source IDs.")
    return [dataset.source_segment_idx[row] - 1 for row in rows]


@torch.inference_mode()
def _predict(stage, dataset, raw_ids, model_config, device, destination):
    model = AcaAuthorNet(model_config)
    epoch = _load_checkpoint(model, stage["checkpoint"], stage["metadata"])
    model.to(device).eval()
    rows = []
    for x, y in _loader(dataset, raw_ids):
        _, aux = model.forward_with_aux(move_model_input(x, device))
        for pred, truth in zip(aux["prediction_km"].reshape(-1).tolist(), y.reshape(-1).tolist(), strict=True):
            pos = len(rows)
            if not math.isfinite(pred) or not math.isfinite(truth) or truth <= 0:
                raise ValueError("ACA-Q held-out predictions and positive labels must be finite.")
            rows.append((pos, dataset.source_segment_idx[pos], dataset.window_center_s[pos], pred, truth, abs(pred-truth)))
    write_predictions_csv(rows, destination)
    n = len(rows)
    mse = math.fsum(row[-1]**2 for row in rows) / n
    return {"checkpoint_sha256": stage["checkpoint"]["sha256"], "selected_epoch": epoch,
            "metrics": {"samples": n, "mae_km": math.fsum(row[-1] for row in rows) / n,
                        "rmse_km": math.sqrt(mse), "mse_km2": mse},
            "prediction": _record(destination)}


def run_aca_q(*, manifest_path: Path, manifest_sha256: str, protocol: str, output_dir: Path,
              device_index: int, seed: int, epochs: int, run_id: str, evaluate_heldout: bool,
              train_subsample_stride: int = 1) -> dict:
    """Fit ACA from scratch. Engineering gates never predict final Q heldout labels."""
    if protocol not in Q_CONTRACTS or not isinstance(run_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", run_id) is None:
        raise ValueError("ACA-Q requires an explicit valid Q/run identity.")
    if type(train_subsample_stride) is not int or train_subsample_stride not in SUPPORTED_SUBSAMPLE_STRIDES:
        raise ValueError(f"ACA-Q requires train_subsample_stride in {SUPPORTED_SUBSAMPLE_STRIDES}.")
    if (type(device_index) is not int or device_index < 0 or not torch.cuda.is_available()
            or device_index >= torch.cuda.device_count()):
        raise RuntimeError("ACA-Q requires an explicit available CUDA device.")
    manifest, partition = _load_data_manifest(manifest_path, manifest_sha256, protocol)
    profile = manifest["profile"]
    if (type(evaluate_heldout) is not bool or (evaluate_heldout and profile != "formal")
            or type(epochs) is not int or epochs != (100 if evaluate_heldout else 1)
            or type(seed) is not int or seed not in ({2026, 2027, 2028} if evaluate_heldout else {2026})):
        raise ValueError("ACA-Q profile has fixed epochs, seeds and held-out access policy.")
    counts = partition["emitted_counts"]
    refs = partition["models"]["ACA_Author"]
    fit, heldout = refs["target"], refs["heldout"]
    if fit["sha256"] == heldout["sha256"] or Path(fit["path"]).resolve() == Path(heldout["path"]).resolve():
        raise ValueError("ACA-Q requires physically separate fitting and held-out HDF5 files.")
    device = torch.device("cuda", device_index)
    output = Path(output_dir).absolute()
    model_config = AcaAuthorConfig(231, len(CARRIER_HZ))
    fitting, fitting_artifact = _open_data(fit, protocol, profile, "finetune")
    try:
        proof = partition["partitions"]
        train_rows, val_rows = fit["train_rows"], fit["validation_rows"]
        _verify_rows(fitting, train_rows, proof["train"], counts["train"], "train")
        val_ids = _verify_rows(fitting, val_rows, proof["validation"], counts["validation"], "validation")
        if set(train_rows) & set(val_rows) or len(train_rows) + len(val_rows) != len(fitting):
            raise ValueError("ACA-Q fit contains duplicate, overlapping or unassigned rows.")
        train_support = measured_intervals(fitting, train_rows)
        val_support = measured_intervals(fitting, val_rows)
        require_disjoint_intervals(train_support, val_support, "ACA-Q fitting windows overlap validation.")
        # Pinned heldout times (not labels/features) can be checked before fit.
        expected_centers = proof["heldout"]["window_center_s"]
        if (len(expected_centers) != counts["heldout"]
                or any(not math.isfinite(c) or (c - .5) % 1 != 0 for c in expected_centers)):
            raise ValueError("ACA-Q invalid frozen held-out timing proof.")
        expected_support = sorted((c - .5, c + .5) for c in expected_centers)
        require_disjoint_intervals(sorted(train_support + val_support), expected_support,
                                   "ACA-Q fit time support overlaps heldout.")
        active_train_rows = subsample_chronological_rows(
            train_rows,
            [fitting.window_center_s[row] for row in train_rows],
            [fitting.source_segment_idx[row] for row in train_rows],
            train_subsample_stride,
        )
        if not active_train_rows or not set(active_train_rows).issubset(set(train_rows)) or set(active_train_rows) & set(val_rows):
            raise ValueError("ACA-Q subsampled training rows failed subset/disjointness contract.")
        active_train_support = measured_intervals(fitting, active_train_rows)
        require_disjoint_intervals(active_train_support, val_support, "ACA-Q active train windows overlap validation.")
        active_train_ids = [fitting.source_segment_idx[row] - 1 for row in active_train_rows]
        active_physical_ids = [raw_id + 1 for raw_id in active_train_ids]
        active_ids_sha256 = compact_int_sha256(active_physical_ids)
        full_train_count = len(train_rows)
        active_train_count = len(active_train_rows)
        output.mkdir(exist_ok=False)
        identity = {
            "schema": "swellex-native-q-aca-checkpoint-v1", "pack": "base_pack", "study": STUDY,
            "run_id": run_id, "protocol": protocol, "profile": profile, "stage": "ACA-Q-scratch",
            "data_manifest_sha256": manifest_sha256, "dataset_sha256": fitting_artifact.sha256,
            "input_signature": fitting.input_signature, "native_input_signature": fitting.native_input_signature,
            "source_checkpoint": None, "model_config": asdict(model_config),
            "train_subsample_stride": train_subsample_stride,
            "full_train_count": full_train_count,
            "active_train_count": active_train_count,
            "active_train_source_segment_idx_sha256": active_ids_sha256,
        }
        stage, stage_manifest = _fit(dataset=fitting, train_rows=active_train_ids, val_rows=val_ids,
                                     model_config=model_config, identity=identity, output=output / "fit",
                                     epochs=epochs, seed=seed, device=device)
        result = None
        if evaluate_heldout:
            testing, testing_artifact = _open_data(heldout, protocol, profile, "heldout")
            try:
                if (testing.input_signature != fitting.input_signature
                        or testing.native_input_signature != fitting.native_input_signature
                        or heldout["rows"] != list(range(len(testing)))):
                    raise ValueError("ACA-Q held-out signatures or complete row set mismatch.")
                raw_ids = _verify_rows(testing, heldout["rows"], proof["heldout"], counts["heldout"], "heldout")
                actual_support = measured_intervals(testing, heldout["rows"])
                if actual_support != expected_support:
                    raise ValueError("ACA-Q held-out support differs from frozen windows.")
                result = _predict(stage, testing, raw_ids, model_config, device, output / "heldout.csv")
            finally:
                testing.close()
            testing_artifact.verify()
    finally:
        fitting.close()
    fitting_artifact.verify()
    summary = output / "summary.json"
    _write_json(summary, {
        "schema": "swellex-native-q-aca-result-v1", "pack": "base_pack", "study": STUDY, "status": "PASS",
        "profile": profile, "run_id": run_id, "protocol": protocol, "seed": seed, "epochs": epochs,
        "data_manifest_sha256": manifest_sha256, "stage": stage_manifest,
        "heldout_evaluated": evaluate_heldout, "result": result,
        "train_subsample_stride": train_subsample_stride,
        "full_train_count": full_train_count,
        "active_train_count": active_train_count,
        "active_train_source_segment_idx_sha256": active_ids_sha256,
        "identity": {
            "train_subsample_stride": train_subsample_stride,
            "full_train_count": full_train_count,
            "active_train_count": active_train_count,
            "active_train_source_segment_idx_sha256": active_ids_sha256,
        },
        "scope": "Full ACA from scratch on common Q alignment; no source checkpoint",
    })
    return {"status": "PASS", "summary": _record(summary),
            "predictions": None if result is None else result["prediction"]}
