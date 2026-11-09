"""Pinned final S-head evaluation after genuine MTCL source/target stages."""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from scripts.data_processing.input_contract import require_matching_input_signature
from scripts.network_training.common.prediction_utils import write_predictions_csv
from scripts.network_training.neural.data import ScmRangeH5Dataset
from scripts.network_training.neural.paper_models.configs import MtclPaperConfig
from scripts.network_training.neural.paper_models.mtcl import MtclPaperNet
from scripts.network_training.neural.transfer.contracts import Artifact, DataSource, WarmStart, sha256_file
from scripts.network_training.neural.transfer.data import measured_intervals, packed_scm_signature, require_disjoint_intervals
from scripts.network_training.neural.transfer.heldout import HeldoutResult
from scripts.network_training.neural.transfer.runner import (
    _SCHEMA, _load_source, _model_source_hashes, _read_stage_checkpoint, _read_stage_manifest, _write_manifest,
)


def evaluate_mtcl_heldout(
    *, source: WarmStart, target_checkpoint: Artifact, target_manifest: Artifact,
    heldout: DataSource, output_dir: Path, device_index: int,
) -> HeldoutResult:
    """Evaluate all valid held-out rows once, without model selection.

    The measured target and held-out file must share the recording time origin.
    Their actual raw time supports, not merely HDF5 row IDs, must be disjoint.
    """
    if (type(device_index) is not int or device_index < 0 or not torch.cuda.is_available()
            or device_index >= torch.cuda.device_count()):
        raise RuntimeError("A valid CUDA device is required for held-out MTCL evaluation.")
    output = Path(output_dir).absolute()
    if output.exists():
        raise FileExistsError(output)
    target = _read_stage_manifest(target_manifest, target_checkpoint, description="Target")
    identity = target["metadata"]
    if any(identity.get(key) != expected for key, expected in {
        "schema": _SCHEMA, "pack": "base_pack", "stage": "finetune", "domain": "measured", "family": "MTCL",
        "model_input_normalization": "none", "model_source_sha256": _model_source_hashes(is_ld=False),
        "native_input_signature": packed_scm_signature(), "target_head": "S", "physical_class_grid_km": None,
    }.items()):
        raise ValueError("Target manifest does not identify the supported MTCL S-head finetuning core.")
    require_matching_input_signature(identity["input_signature"], heldout.input_signature, "Target/held-out")
    if heldout.native_input_signature != identity["native_input_signature"]:
        raise ValueError("Held-out native input signature differs from target.")
    fitted_artifact = Artifact(**identity["standard_h5"])
    if heldout.artifact.sha256 in (source.source_h5_sha256, source.source_perturbed_h5_sha256, fitted_artifact.sha256):
        raise ValueError("Held-out HDF5 must be distinct from both source banks and fitted target.")

    config = MtclPaperConfig(**identity["model_config"])
    model = MtclPaperNet(config)
    provenance = _load_source(model, config, identity, source)
    source_scale = (float(model.target_mean_km), float(model.target_std_km))
    checkpoint = _read_stage_checkpoint(target_checkpoint, target, description="Target")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    scale = (float(model.target_mean_km), float(model.target_std_km))
    if (model.stage != "finetune" or model.transfer_provenance != provenance
            or target.get("provenance") != provenance or scale != source_scale
            or scale != (target.get("target_mean_km"), target.get("target_std_km"))
            or not all(math.isfinite(value) for value in scale) or scale[1] <= 0
            or target.get("target_normalization_source") != "source_checkpoint"):
        raise ValueError("MTCL target state, source provenance or preserved physical output scale mismatch.")
    names = target.get("optimizer_parameters")
    if not names or any(not name.startswith("head_s.") for name in names):
        raise ValueError("MTCL target optimizer must have trained only the declared S head.")

    with_train = ScmRangeH5Dataset([fitted_artifact.verify()], normalize_input=False)
    try:
        test = ScmRangeH5Dataset([heldout.artifact.verify()], normalize_input=False)
        try:
            require_matching_input_signature(identity["input_signature"], with_train.input_signature, "Target fitted HDF5")
            require_matching_input_signature(identity["input_signature"], test.input_signature, "Held-out HDF5")
            positions = {row: pos for pos, (_file, row) in enumerate(with_train.samples)}
            used = target["train"]["rows"] + target["validation"]["rows"]
            if not used or len(used) != len(set(used)) or any(row not in positions for row in used):
                raise ValueError("Target manifest rows are invalid for its fitted HDF5.")
            require_disjoint_intervals(
                measured_intervals(with_train, (positions[row] for row in used)),
                measured_intervals(test, range(len(test))),
                "Held-out time support overlaps target training or validation.",
            )
            rows = _predict(model, test, target["validation_batch_size"], torch.device("cuda", device_index))
        finally:
            test.close()
    finally:
        with_train.close()
    fitted_artifact.verify()
    heldout.artifact.verify()
    output.mkdir(exist_ok=False)
    predictions, manifest = output / "predictions.csv", output / "manifest.json"
    write_predictions_csv(rows, predictions)
    errors = [row[5] for row in rows]
    _write_manifest(manifest, {
        "schema": "swellex-mtcl-heldout-v1", "pack": "base_pack", "status": "PASS", "family": "MTCL",
        "source_run_id": source.source_run_id, "target_run_id": identity["run_id"], "target_head": "S",
        "source_manifest_sha256": source.run_manifest.sha256, "source_checkpoint_sha256": source.checkpoint.sha256,
        "target_manifest_sha256": target_manifest.sha256, "target_checkpoint_sha256": target_checkpoint.sha256,
        "heldout_h5": heldout.artifact.identity(), "input_signature": heldout.input_signature,
        "native_input_signature": heldout.native_input_signature, "target_mean_km": scale[0], "target_std_km": scale[1],
        "predictions_sha256": sha256_file(predictions),
        "metrics": {"samples": len(errors), "mae_km": math.fsum(errors) / len(errors),
                    "rmse_km": math.sqrt(math.fsum(error * error for error in errors) / len(errors))},
    })
    return HeldoutResult(predictions, manifest)


@torch.inference_mode()
def _predict(model, dataset, batch_size, device):
    model.to(device).eval()
    rows = []
    for features, labels in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        predicted = model._km(model(features.to(device))).reshape(-1)
        if not bool(torch.isfinite(predicted).all()) or not bool(torch.isfinite(labels).all()) or bool((labels < 0).any()):
            raise ValueError("Invalid MTCL held-out physical prediction or label.")
        for pred, actual in zip(predicted.tolist(), labels.reshape(-1).tolist(), strict=True):
            pos = len(rows)
            rows.append((pos, dataset.source_segment_idx[pos], dataset.window_center_s[pos],
                         pred, actual, abs(pred - actual)))
    return rows
