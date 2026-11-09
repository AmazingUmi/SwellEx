"""Independent, CUDA-only simulation pretraining and measured finetuning."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import re

import torch
from torch.utils.data import DataLoader

from scripts.data_processing.input_contract import validate_saved_input_signature
from scripts.network_training.neural.paper_models.configs import LabelDistributionConfig, MtclPaperConfig
from scripts.network_training.neural.paper_models.ld import LabelDistributionCNN
from scripts.network_training.neural.paper_models.mtcl import MtclPaperNet
from scripts.network_training.neural.training_utils import move_model_input, seed_everything, target_stats
from scripts.network_training.neural.transfer.contracts import ScheduleSpec, StageConfig, StageData, WarmStart, sha256_file
from scripts.network_training.neural.transfer.data import open_partitions, packed_scm_signature


_SCHEMA = "swellex-transfer-stage-v1"
_OPTIMIZERS = {
    "Adam": (torch.optim.Adam, {"lr", "betas", "eps", "weight_decay", "amsgrad"}),
    "AdamW": (torch.optim.AdamW, {"lr", "betas", "eps", "weight_decay", "amsgrad"}),
    "SGD": (torch.optim.SGD, {"lr", "momentum", "dampening", "weight_decay", "nesterov"}),
}


@dataclass(frozen=True)
class StageResult:
    checkpoint: Path
    manifest: Path


def _validate_config(config: StageConfig, warm_start: WarmStart | None):
    if not isinstance(config.run_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", config.run_id) is None:
        raise ValueError("A safe explicit run ID is required.")
    if config.stage not in ("simulation_pretrain", "finetune") or (warm_start is not None) != (config.stage == "finetune"):
        raise ValueError("Finetuning requires one explicit warm start and simulation pretraining starts fresh.")
    if not isinstance(config.purpose, str) or not config.purpose.strip():
        raise ValueError("Stage purpose is required.")
    for name in ("epochs", "train_batch_size", "validation_batch_size"):
        value = getattr(config, name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if type(config.seed) is not int or not 0 <= config.seed <= 2**32 - 1:
        raise ValueError("seed must be an integer in [0, 2**32-1].")
    if type(config.device_index) is not int or config.device_index < 0:
        raise ValueError("An explicit nonnegative CUDA device index is required.")
    if type(config.shuffle_training) is not bool or config.select_by not in ("loss", "mae_km", "rmse_km"):
        raise ValueError("Explicit train shuffling and validation selection metric are required.")
    clip = config.gradient_clip_norm
    if clip is not None and (type(clip) not in (float, int) or not math.isfinite(clip) or clip <= 0):
        raise ValueError("Gradient clip must be None or finite and positive.")
    if config.optimizer.name not in _OPTIMIZERS:
        raise ValueError("Supported explicitly configured optimizers are Adam, AdamW and SGD.")
    schedule = config.scheduler
    if schedule is not None and (
        not isinstance(schedule, ScheduleSpec) or schedule.name != "StepLR" or type(schedule.step_size) is not int or schedule.step_size < 1
        or type(schedule.gamma) not in (int, float) or not math.isfinite(schedule.gamma)
        or not 0 < schedule.gamma <= 1
    ):
        raise ValueError("Stage scheduler must be explicit StepLR with positive interval and gamma in (0,1].")
    _, names = _OPTIMIZERS[config.optimizer.name]
    if set(config.optimizer.parameters) != names or config.optimizer.parameters["lr"] <= 0:
        raise ValueError(f"Optimizer requires exactly {sorted(names)} and a positive learning rate.")
    model_config = config.model
    if type(model_config) is LabelDistributionConfig:
        grid = config.class_grid_km
        if (not isinstance(grid, tuple) or len(grid) != model_config.num_classes
                or any(type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in grid)
                or any(left >= right for left, right in zip(grid, grid[1:]))):
            raise ValueError("LD requires its explicitly expected ordered physical class grid in km.")
        if config.target_head is not None or config.perturbation_manifest is not None:
            raise ValueError("LD has neither a target head selection nor a paired perturbation artifact.")
        return LabelDistributionCNN
    if type(model_config) is MtclPaperConfig:
        if config.class_grid_km is not None:
            raise ValueError("MTCL uses physical regression and no class grid.")
        if config.stage == "finetune":
            if config.target_head != "S" or config.perturbation_manifest is not None:
                raise ValueError("This MTCL core only supports the explicitly selected target S head.")
        elif config.target_head is not None or config.perturbation_manifest is None:
            raise ValueError("MTCL source requires a perturbation manifest and uses both source heads.")
        return MtclPaperNet
    raise ValueError("Only the existing LD and MTCL stage-capable cores are supported.")


def _source_inputs(config: StageConfig, data: StageData, family: str) -> dict:
    return {
        "schema": _SCHEMA, "pack": "base_pack", "run_id": config.run_id, "stage": config.stage,
        "purpose": config.purpose, "family": family, "model_config": asdict(config.model),
        "model_input_normalization": "none",
        "domain": "simulation" if config.stage == "simulation_pretrain" else "measured",
        "standard_h5": data.standard.artifact.identity(),
        "perturbed_h5": data.perturbed.artifact.identity() if data.perturbed else None,
        "perturbation_manifest": config.perturbation_manifest.identity() if config.perturbation_manifest else None,
        "input_signature": data.standard.input_signature, "native_input_signature": data.standard.native_input_signature,
        "physical_class_grid_km": list(config.class_grid_km) if config.class_grid_km is not None else None,
        "target_head": config.target_head,
    }


def _sha_or_none(artifact):
    return None if artifact is None else artifact["sha256"]


def _read_stage_manifest(manifest, checkpoint, *, description: str) -> dict:
    manifest_path = manifest.verify()
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != manifest.sha256:
        raise ValueError(f"{description} run manifest changed during read.")
    run = json.loads(manifest_bytes)
    if run.get("status") != "PASS" or run.get("checkpoint_sha256") != checkpoint.sha256:
        raise ValueError(f"{description} checkpoint is not the selected artifact of the declared passing run.")
    return run


def _read_stage_checkpoint(artifact, run: dict, *, description: str) -> dict:
    payload = Path(artifact.path).resolve(strict=True).read_bytes()
    if hashlib.sha256(payload).hexdigest() != artifact.sha256:
        raise ValueError(f"{description} checkpoint SHA256 mismatch.")
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if checkpoint.get("metadata") != run["metadata"] or checkpoint.get("epoch") != run.get("best_epoch"):
        raise ValueError(f"{description} checkpoint metadata disagrees with the passing run manifest.")
    return checkpoint


def _model_source_hashes(*, is_ld: bool) -> dict:
    paper_models = Path(__file__).resolve().parents[1] / "paper_models"
    names = ["ld.py" if is_ld else "mtcl.py", "common.py", "configs.py"]
    return {name: sha256_file(paper_models / name) for name in names}


def _load_source(model, model_config, identity, warm: WarmStart) -> dict:
    source_run = _read_stage_manifest(warm.run_manifest, warm.checkpoint, description="Source")
    source_meta = source_run["metadata"]
    if source_meta.get("run_id") != warm.source_run_id:
        raise ValueError("Source run ID disagrees with the declared passing source run.")
    required = {
        "schema": _SCHEMA, "pack": "base_pack", "stage": "simulation_pretrain", "domain": "simulation",
        "family": identity["family"], "model_config": identity["model_config"],
        "model_source_sha256": identity["model_source_sha256"],
        "model_input_normalization": identity["model_input_normalization"],
        "input_signature": warm.source_input_signature,
        "native_input_signature": warm.source_native_input_signature,
        "physical_class_grid_km": identity["physical_class_grid_km"], "target_head": None,
    }
    for key, value in required.items():
        if source_meta.get(key) != value:
            raise ValueError(f"Warm start source metadata mismatch: {key}.")
    if (source_meta["standard_h5"]["sha256"] != warm.source_h5_sha256
            or _sha_or_none(source_meta["perturbed_h5"]) != warm.source_perturbed_h5_sha256
            or _sha_or_none(source_meta["perturbation_manifest"]) != warm.source_perturbation_sha256):
        raise ValueError("Warm start source HDF5 or perturbation identity mismatch.")
    if identity["standard_h5"]["sha256"] in (warm.source_h5_sha256, warm.source_perturbed_h5_sha256):
        raise ValueError("Finetuning target must be distinct from the source banks.")
    if identity["run_id"] == warm.source_run_id:
        raise ValueError("Finetuning requires a new run ID.")

    shape = (2, model_config.input_pairs, model_config.input_freq_bins)
    validate_saved_input_signature(warm.source_input_signature, shape, "SCM")
    changed = {key for key in warm.source_input_signature if warm.source_input_signature[key] != identity["input_signature"][key]}
    approved = warm.approved_changed_axes
    if (not isinstance(approved, tuple) or len(set(approved)) != len(approved)
            or set(approved) != changed or changed - {"depth_m"}):
        raise ValueError("Input signature mismatch: only an exactly declared depth-axis transition can be approved.")
    if source_meta["native_input_signature"] != identity["native_input_signature"]:
        raise ValueError("Warm start native input signature mismatch.")

    source = _read_stage_checkpoint(warm.checkpoint, source_run, description="Source")
    model.load_state_dict(source["model_state"], strict=True)
    if model.stage != "simulation_pretrain":
        raise ValueError("Loaded model does not contain source-pretraining state.")
    embedded = model.transfer_provenance
    if not isinstance(embedded, dict) or embedded.get("source_dataset_sha256") != warm.source_h5_sha256:
        raise ValueError("Loaded source model state disagrees with the declared source HDF5 identity.")
    if identity["family"] == "MTCL" and (
        embedded.get("perturbed_dataset_sha256") != warm.source_perturbed_h5_sha256
        or _sha_or_none(embedded.get("environment_perturbation_manifest")) != warm.source_perturbation_sha256
    ):
        raise ValueError("Loaded MTCL source model state disagrees with paired provenance.")
    provenance = {
        "checkpoint_sha256": warm.checkpoint.sha256,
        "source_run_manifest_sha256": warm.run_manifest.sha256,
        "source_dataset_sha256": warm.source_h5_sha256,
        "source_perturbed_dataset_sha256": warm.source_perturbed_h5_sha256,
        "source_perturbation_sha256": warm.source_perturbation_sha256,
        "source_domain": "simulation",
        "target_domain": "measured",
        "pretraining_run_id": warm.source_run_id,
        "approved_changed_axes": list(approved),
        "source_input_signature": warm.source_input_signature,
        "weights_loaded": True,
    }
    model.prepare_stage("finetune", provenance)
    return provenance


def _optimizer(model, specification):
    named = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not named:
        raise ValueError("Stage has no trainable parameters.")
    optimizer_type, _ = _OPTIMIZERS[specification.name]
    optimizer = optimizer_type(named.values(), **specification.parameters, foreach=False, fused=False)
    return optimizer, list(named)


def _epoch(model, loader, device, mean, std, optimizer, clip) -> dict:
    training = optimizer is not None
    model.train(training)
    samples = 0
    objective = absolute = squared = 0.0
    with torch.set_grad_enabled(training):
        for inputs, y_km in loader:
            inputs = move_model_input(inputs, device)
            y_km = y_km.to(device)
            if y_km.ndim != 2 or y_km.shape[1] != 1 or not bool(torch.isfinite(y_km).all()) or bool((y_km < 0).any()):
                raise ValueError("Stage targets must be finite nonnegative [batch,1] physical km.")
            pred_norm, aux = model.forward_with_aux(inputs)
            if pred_norm.shape != y_km.shape or not bool(torch.isfinite(pred_norm).all()):
                raise ValueError("Model must return finite normalized [batch,1] predictions.")
            loss = model.compute_loss(aux, (y_km - mean) / std, y_km)
            if loss.ndim != 0 or not bool(torch.isfinite(loss)):
                raise ValueError("Stage objective must be a finite scalar.")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        optimizer.param_groups[0]["params"], clip, error_if_nonfinite=True,
                    )
                optimizer.step()
            error = pred_norm.detach() * std + mean - y_km
            batch = y_km.shape[0]
            samples += batch
            objective += float(loss.detach()) * batch
            absolute += float(error.abs().sum())
            squared += float(error.square().sum())
    if samples == 0:
        raise ValueError("A transfer epoch cannot be empty.")
    return {"loss": objective / samples, "mae_km": absolute / samples, "rmse_km": math.sqrt(squared / samples)}


def _write_manifest(path, report):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def train_stage(
    *, data: StageData, config: StageConfig, output_dir: Path, warm_start: WarmStart | None,
) -> StageResult:
    """Train a fixed-epoch stage with validation-only selection in a new directory.

    Builds HDF5-backed train and validation loaders from explicit plans. The
    chosen checkpoint is published only after every epoch and input recheck.
    Finetuning loads the best source model state and constructs a new optimizer.
    This API has no test input, automatic split, or paper-experiment presets.
    """
    model_type = _validate_config(config, warm_start)
    is_ld = model_type is LabelDistributionCNN
    paired = not is_ld and config.stage == "simulation_pretrain"
    shape = (2, config.model.input_pairs, config.model.input_freq_bins)
    validate_saved_input_signature(data.standard.input_signature, shape, "SCM")
    if data.standard.native_input_signature != packed_scm_signature():
        raise ValueError("Native input signature mismatch for packed SCM.")
    inputs = [config.code_manifest, data.standard.artifact]
    if data.perturbed is not None:
        inputs.append(data.perturbed.artifact)
    if config.perturbation_manifest is not None:
        inputs.append(config.perturbation_manifest)
    config.code_manifest.verify()
    if config.perturbation_manifest is not None:
        config.perturbation_manifest.verify()

    if not torch.cuda.is_available() or config.device_index >= torch.cuda.device_count():
        raise RuntimeError("A valid CUDA device is required for transfer stages.")
    device = torch.device("cuda", config.device_index)
    seed_everything(config.seed)
    model = model_type(config.model)
    identity = _source_inputs(config, data, "LD" if is_ld else "MTCL")
    identity["model_source_sha256"] = _model_source_hashes(is_ld=is_ld)
    identity["runner_source_sha256"] = {
        name: sha256_file(Path(__file__).resolve().with_name(name)) for name in ("runner.py", "contracts.py", "data.py")
    }
    identity["code_manifest"] = config.code_manifest.identity()

    with open_partitions(data, stage=config.stage, pair_manifest=config.perturbation_manifest) as (train_data, validation_data):
        pair_balance = None
        if paired:
            neighborhood = {
                "range_neighborhood_km": config.model.range_neighborhood_km,
                "depth_neighborhood_m": config.model.depth_neighborhood_m,
            }
            train_counts = train_data.pair_counts(**neighborhood)
            if not train_counts["positive"] or train_counts["positive"] != train_counts["negative"]:
                raise ValueError("MTCL source training requires nonempty 1:1 positive/negative pairs.")
            pair_balance = {"train": train_counts, "validation": validation_data.pair_counts(**neighborhood)}
        if warm_start is not None:
            provenance = _load_source(model, config.model, identity, warm_start)
        else:
            provenance = {
                "source_dataset_sha256": data.standard.artifact.sha256,
                "source_domain": "simulation",
            }
            if paired:
                provenance.update({
                    "standard_dataset_sha256": data.standard.artifact.sha256,
                    "perturbed_dataset_sha256": data.perturbed.artifact.sha256,
                    "environment_perturbation_manifest": config.perturbation_manifest.identity(),
                })
            model.prepare_stage("simulation_pretrain", provenance)

        labels = train_data.training_labels()
        label_mean, label_std = target_stats(labels)
        normalization_source = "stage_training_labels"
        if not is_ld and config.stage == "finetune":
            # The source head was fitted in this normalized coordinate system.
            # Refitting its buffers would change its physical output before an update.
            mean, std = float(model.target_mean_km), float(model.target_std_km)
            if not (math.isfinite(mean) and math.isfinite(std) and std > 0):
                raise ValueError("Source MTCL checkpoint has invalid output normalization.")
            normalization_source = "source_checkpoint"
        else:
            mean, std = label_mean, label_std
            model.configure_training(labels, mean, std, train_indices=data.train.rows)
        if is_ld and not torch.equal(model.range_grid_km, torch.tensor(config.class_grid_km, dtype=torch.float32)):
            raise ValueError("Configured LD class grid differs from the explicit physical grid.")
        if not is_ld and config.stage == "finetune":
            model.head_p.requires_grad_(False)
            model.head_sps.requires_grad_(False)
        model.to(device)
        optimizer, parameter_names = _optimizer(model, config.optimizer)
        scheduler = None if config.scheduler is None else torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.scheduler.step_size, gamma=config.scheduler.gamma,
        )
        if not is_ld and config.stage == "finetune" and any(not name.startswith("head_s.") for name in parameter_names):
            raise RuntimeError("MTCL target optimizer must contain only the selected S head.")

        train_loader = DataLoader(
            train_data, batch_size=config.train_batch_size, shuffle=config.shuffle_training,
            generator=torch.Generator().manual_seed(config.seed),
        )
        validation_loader = DataLoader(validation_data, batch_size=config.validation_batch_size, shuffle=False)

        output = Path(output_dir).absolute()
        output.mkdir(exist_ok=False)
        manifest_path = output / "manifest.json"
        staging_checkpoint = output / ".best.pt.tmp"
        checkpoint_path = output / "best.pt"
        report = {
            "status": "RUNNING", "metadata": identity, "provenance": provenance,
            "seed": config.seed, "device": str(device), "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda, "cuda_device": torch.cuda.get_device_name(device),
            "epochs": config.epochs, "select_by": config.select_by, "selection_tie_break": "earliest_epoch",
            "train_batch_size": config.train_batch_size, "validation_batch_size": config.validation_batch_size,
            "shuffle_training": config.shuffle_training, "train": asdict(data.train), "validation": asdict(data.validation),
            "optimizer": asdict(config.optimizer), "optimizer_state_entries_at_start": len(optimizer.state),
            "optimizer_parameters": parameter_names, "gradient_clip_norm": config.gradient_clip_norm,
            "scheduler": None if config.scheduler is None else asdict(config.scheduler),
            "target_mean_km": mean, "target_std_km": std,
            "target_normalization_source": normalization_source,
            "training_label_mean_km": label_mean, "training_label_std_km": label_std,
            "pair_balance": pair_balance,
            "history": [],
        }
        try:
            _write_manifest(manifest_path, report)
            best = math.inf
            for epoch in range(1, config.epochs + 1):
                learning_rates = [group["lr"] for group in optimizer.param_groups]
                train_metrics = _epoch(model, train_loader, device, mean, std, optimizer, config.gradient_clip_norm)
                epoch_state = model.on_epoch_end() if is_ld else None
                validation_metrics = _epoch(model, validation_loader, device, mean, std, None, None)
                if scheduler is not None:
                    scheduler.step()
                report["history"].append({
                    "epoch": epoch, "training": train_metrics, "validation": validation_metrics, "epoch_state": epoch_state,
                    "learning_rates": learning_rates,
                    "next_learning_rates": [group["lr"] for group in optimizer.param_groups],
                })
                metric = validation_metrics[config.select_by]
                if not math.isfinite(metric):
                    raise ValueError("Nonfinite validation selection metric.")
                if metric < best:
                    best = metric
                    report["best_epoch"] = epoch
                    torch.save({
                        "metadata": identity, "epoch": epoch, "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": None if scheduler is None else scheduler.state_dict(),
                    }, staging_checkpoint)
                _write_manifest(manifest_path, report)

            for artifact in inputs:
                artifact.verify()
            report["checkpoint_sha256"] = sha256_file(staging_checkpoint)
            staging_checkpoint.replace(checkpoint_path)
            report["status"] = "PASS"
            _write_manifest(manifest_path, report)
        except Exception as exc:
            report["status"] = "FAIL"
            report["error"] = f"{type(exc).__name__}: {exc}"
            _write_manifest(manifest_path, report)
            raise
        return StageResult(checkpoint_path, manifest_path)
