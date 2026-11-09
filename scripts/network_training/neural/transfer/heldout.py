"""Final measured LD evaluation from completed, pinned stage checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from scripts.data_processing.input_contract import require_matching_input_signature
from scripts.network_training.common.prediction_utils import write_predictions_csv
from scripts.network_training.neural.data import ScmRangeH5Dataset
from scripts.network_training.neural.paper_models.configs import LabelDistributionConfig
from scripts.network_training.neural.paper_models.ld import LabelDistributionCNN
from scripts.network_training.neural.transfer.contracts import Artifact, DataSource, WarmStart, sha256_file
from scripts.network_training.neural.transfer.data import measured_intervals, packed_scm_signature, require_disjoint_intervals
from scripts.network_training.neural.transfer.runner import (
    _SCHEMA, _load_source, _model_source_hashes, _read_stage_checkpoint, _read_stage_manifest, _write_manifest,
)


@dataclass(frozen=True)
class HeldoutResult:
    predictions: Path
    manifest: Path


def evaluate_ld_heldout(
    *, source: WarmStart, target_checkpoint: Artifact, target_manifest: Artifact,
    heldout: DataSource, output_dir: Path, device_index: int,
) -> HeldoutResult:
    """Predict every valid row of a distinct held-out measured HDF5.

    Held-out and target train/validation supports use the same recording time
    origin. The target's pinned training HDF5 must remain available to check
    actual windows. Only the selected passing checkpoints are used.
    """
    if (type(device_index) is not int or device_index < 0 or not torch.cuda.is_available()
            or device_index >= torch.cuda.device_count()):
        raise RuntimeError("A valid CUDA device is required for held-out LD evaluation.")
    output = Path(output_dir).absolute()
    if output.exists():
        raise FileExistsError(output)
    target = _read_stage_manifest(target_manifest, target_checkpoint, description="Target")
    identity = target["metadata"]
    if any(identity.get(key) != expected for key, expected in {
        "schema": _SCHEMA, "pack": "base_pack", "stage": "finetune", "domain": "measured", "family": "LD",
        "model_input_normalization": "none", "model_source_sha256": _model_source_hashes(is_ld=True),
        "native_input_signature": packed_scm_signature(), "target_head": None,
    }.items()):
        raise ValueError("Target manifest does not identify the supported LD finetuning core.")
    require_matching_input_signature(identity["input_signature"], heldout.input_signature, "Target/held-out")
    if heldout.native_input_signature != identity["native_input_signature"]:
        raise ValueError("Held-out native input signature differs from target.")
    fitted_artifact = Artifact(**identity["standard_h5"])
    if heldout.artifact.sha256 in (source.source_h5_sha256, fitted_artifact.sha256):
        raise ValueError("Held-out HDF5 must be distinct from the stage training artifacts.")

    config = LabelDistributionConfig(**identity["model_config"])
    model = LabelDistributionCNN(config)
    provenance = _load_source(model, config, identity, source)
    grid = torch.tensor(identity["physical_class_grid_km"], dtype=torch.float32)
    if not torch.equal(model.range_grid_km, grid):
        raise ValueError("Source state does not contain the declared physical class grid.")
    checkpoint = _read_stage_checkpoint(target_checkpoint, target, description="Target")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    if (model.stage != "finetune" or not bool(model.target_configured)
            or model.transfer_provenance != provenance or target.get("provenance") != provenance
            or not torch.equal(model.range_grid_km, grid)):
        raise ValueError("Target model stage, source provenance or physical class grid mismatch.")
    mean, std = float(model.target_mean_km), float(model.target_std_km)
    if (not (math.isfinite(mean) and math.isfinite(std) and std > 0)
            or (mean, std) != (target.get("target_mean_km"), target.get("target_std_km"))):
        raise ValueError("Target state does not contain the declared label normalization.")

    fitted_path, test_path = fitted_artifact.verify(), heldout.artifact.verify()
    with_train = ScmRangeH5Dataset([fitted_path], normalize_input=False)
    try:
        test = ScmRangeH5Dataset([test_path], normalize_input=False)
        try:
            require_matching_input_signature(identity["input_signature"], with_train.input_signature, "Target fitted HDF5")
            require_matching_input_signature(identity["input_signature"], test.input_signature, "Held-out HDF5")
            fitted_positions = {row: pos for pos, (_file, row) in enumerate(with_train.samples)}
            used_rows = target["train"]["rows"] + target["validation"]["rows"]
            if not used_rows or len(used_rows) != len(set(used_rows)) or any(row not in fitted_positions for row in used_rows):
                raise ValueError("Target manifest rows are invalid for the pinned fitted HDF5.")
            fit_support = measured_intervals(with_train, (fitted_positions[row] for row in used_rows))
            test_support = measured_intervals(test, range(len(test)))
            require_disjoint_intervals(fit_support, test_support, "Held-out time support overlaps target training or validation.")
            rows = _predict_ld(model, test, target["validation_batch_size"], torch.device("cuda", device_index))
        finally:
            test.close()
    finally:
        with_train.close()
    fitted_artifact.verify()
    heldout.artifact.verify()

    output.mkdir(exist_ok=False)
    predictions = output / "predictions.csv"
    manifest = output / "manifest.json"
    write_predictions_csv(rows, predictions)
    errors = [row[5] for row in rows]
    _write_manifest(manifest, {
        "schema": "swellex-ld-heldout-v1", "pack": "base_pack", "status": "PASS",
        "family": "LD", "source_run_id": source.source_run_id, "target_run_id": identity["run_id"],
        "source_manifest_sha256": source.run_manifest.sha256, "source_checkpoint_sha256": source.checkpoint.sha256,
        "target_manifest_sha256": target_manifest.sha256, "target_checkpoint_sha256": target_checkpoint.sha256,
        "heldout_h5": heldout.artifact.identity(), "input_signature": heldout.input_signature,
        "native_input_signature": heldout.native_input_signature, "physical_class_grid_km": grid.tolist(),
        "target_mean_km": mean, "target_std_km": std, "predictions_sha256": sha256_file(predictions),
        "metrics": {"samples": len(errors), "mae_km": math.fsum(errors) / len(errors),
                    "rmse_km": math.sqrt(math.fsum(error ** 2 for error in errors) / len(errors))},
    })
    return HeldoutResult(predictions, manifest)


@torch.inference_mode()
def _predict_ld(model, dataset, batch_size, device):
    model.to(device).eval()
    rows = []
    for features, target in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        _, auxiliary = model.forward_with_aux(features.to(device))
        logits = auxiliary["logits"]
        if not bool(torch.isfinite(logits).all()) or bool((target < 0).any()):
            raise ValueError("Nonfinite held-out LD logits or negative physical labels.")
        predicted = model.range_grid_km[logits.argmax(dim=-1)].tolist()
        for pred, actual in zip(predicted, target.reshape(-1).tolist(), strict=True):
            pos = len(rows)
            rows.append((pos, dataset.source_segment_idx[pos], dataset.window_center_s[pos],
                         pred, actual, abs(pred - actual)))
    return rows
