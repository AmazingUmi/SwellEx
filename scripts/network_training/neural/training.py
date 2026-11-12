"""Training loop and metric helpers."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from scripts.network_training.common.h5_utils import resolve_h5_paths
from .data import DatasetBundle
from .training_utils import (
    resolve_resume_checkpoint,
    run_epoch,
    seed_everything,
    target_stats,
)
from .native_data import dataset_class_for_model, native_signature

from .bindings import MethodBindings
from .checkpoints import CHECKPOINT_VERSION, validate_checkpoint
from scripts.data_processing.input_contract import require_matching_input_signature
from scripts.network_training.common.paths import (
    dataset_train_glob, dataset_val_glob, safe_name, time_suffix,
    train_output_dir, with_time_suffix,
)


def subsample_train_bundle(bundle: DatasetBundle, stride: int) -> DatasetBundle:
    """Deterministically subsample post-split training windows while preserving endpoints and validation split."""
    if type(stride) is not int or stride < 1:
        raise ValueError("train_subsample_stride must be a positive integer.")
    if stride == 1:
        return bundle
    if len(bundle.train_idx) < 1:
        raise ValueError("Cannot subsample an empty training split.")

    ordered = sorted(
        bundle.train_idx,
        key=lambda idx: (bundle.dataset.window_center_s[idx], idx),
    )
    sub_idx = ordered[::stride]
    if ordered[-1] != sub_idx[-1]:
        sub_idx.append(ordered[-1])
    sub_labels = torch.tensor(
        [bundle.dataset.labels[i] for i in sub_idx],
        dtype=torch.float32,
    ).view(-1, 1)
    return DatasetBundle(
        dataset=bundle.dataset,
        train_dataset=Subset(bundle.dataset, sub_idx),
        val_dataset=bundle.val_dataset,
        train_idx=sub_idx,
        val_idx=bundle.val_idx,
        train_labels=sub_labels,
        input_shape=bundle.input_shape,
        split_mode=bundle.split_mode,
        source_paths=bundle.source_paths,
        input_signature=bundle.input_signature,
    )


def train(args: argparse.Namespace, bindings: MethodBindings) -> dict[str, object]:
    from .optimizers import (
        grad_clip_norm, make_optimizer, make_scheduler, optimizer_name as checked_optimizer_name,
        schedule_name as checked_schedule_name, validate_resume_optimization,
    )
    optimizer_name = checked_optimizer_name(getattr(args, "optimizer", "adamw"))
    lr_schedule = checked_schedule_name(getattr(args, "lr_schedule", "cosine"))
    grad_clip_max_norm = grad_clip_norm(getattr(args, "grad_clip_max_norm", 5.0))
    if args.no_resume and args.resume_checkpoint is not None:
        raise ValueError("--no-resume and --resume-checkpoint are mutually exclusive.")
    if args.epochs <= 0 or args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("epochs/batch_size must be positive and num_workers nonnegative.")
    train_subsample_stride = getattr(args, "train_subsample_stride", 1)
    if type(train_subsample_stride) is not int or train_subsample_stride < 1:
        raise ValueError("train_subsample_stride must be a positive integer.")
    if not math.isfinite(args.val_fraction) or not 0 < args.val_fraction < 1:
        raise ValueError("val_fraction must be finite and strictly between 0 and 1.")
    val_split_mode = getattr(args, "val_split_mode", "random")
    raw_val_gap_s = getattr(args, "val_gap_s", 0.0)
    if isinstance(raw_val_gap_s, bool):
        raise ValueError("val_gap_s must be finite and nonnegative.")
    val_gap_s = float(raw_val_gap_s)
    if val_split_mode not in {"random", "blocked", "periodic_blocked"}:
        raise ValueError("val_split_mode must be 'random', 'blocked', or 'periodic_blocked'.")
    if not math.isfinite(val_gap_s) or val_gap_s < 0.0:
        raise ValueError("val_gap_s must be finite and nonnegative.")
    for key in ("lr", "weight_decay", "dropout", "huber_beta"):
        if not math.isfinite(getattr(args, key)):
            raise ValueError(f"{key} must be finite.")
    if args.lr <= 0 or args.weight_decay < 0 or args.huber_beta < 0 or not 0 <= args.dropout < 1 or args.base_channels <= 0:
        raise ValueError("Invalid optimizer, loss, or model settings.")
    raw_mtcl_lambda_cl = getattr(args, "mtcl_lambda_cl", None)
    if raw_mtcl_lambda_cl is not None:
        if (
            isinstance(raw_mtcl_lambda_cl, bool)
            or not isinstance(raw_mtcl_lambda_cl, (int, float))
            or not math.isfinite(raw_mtcl_lambda_cl)
            or float(raw_mtcl_lambda_cl) < 0.0
        ):
            raise ValueError("mtcl_lambda_cl must be finite and nonnegative.")
    no_striation_branch = bool(getattr(args, "no_striation_branch", False))
    no_contrast_calibration = bool(getattr(args, "no_contrast_calibration", False))
    no_hybrid_readout = bool(getattr(args, "no_hybrid_readout", False))
    no_proto_bc_backbone = bool(getattr(args, "no_proto_bc_backbone", False))
    no_proto_filter_mix = bool(getattr(args, "no_proto_filter_mix", False))
    no_proto_rnc_loss = bool(getattr(args, "no_proto_rnc_loss", False))
    no_proto_local_residual = bool(getattr(args, "no_proto_local_residual", False))
    no_cproto_striation_branch = bool(getattr(args, "no_cproto_striation_branch", False))
    no_cproto_contrast_calibration = bool(getattr(args, "no_cproto_contrast_calibration", False))
    no_cproto_memory_rnc = bool(getattr(args, "no_cproto_memory_rnc", False))
    no_cproto_multiscale_tangent = bool(getattr(args, "no_cproto_multiscale_tangent", False))
    no_bproto_radial_clean = bool(getattr(args, "no_bproto_radial_clean", False))
    no_bproto_striation_product = bool(getattr(args, "no_bproto_striation_product", False))
    no_bproto_hybrid_ld_readout = bool(getattr(args, "no_bproto_hybrid_ld_readout", False))
    no_bproto_batch_renorm = bool(getattr(args, "no_bproto_batch_renorm", False))
    is_cproto_model = args.model in {
        "complex_conformer_proto_net_range",
        "scm_complex_conformer_proto_net_range",
    }
    ablation_kwargs = {
        "lambda_cl": float(raw_mtcl_lambda_cl) if raw_mtcl_lambda_cl is not None else None,
        "use_striation_branch": (
            (False if no_cproto_striation_branch else None)
            if is_cproto_model
            else (False if no_striation_branch else None)
        ),
        "use_contrast_calibration": (
            (False if no_cproto_contrast_calibration else None)
            if is_cproto_model
            else (False if no_contrast_calibration else None)
        ),
        "use_hybrid_readout": False if no_hybrid_readout else None,
        "use_bc_backbone": False if no_proto_bc_backbone else None,
        "use_filter_mix": False if no_proto_filter_mix else None,
        "use_rnc_loss": False if no_proto_rnc_loss else None,
        "use_local_residual": False if no_proto_local_residual else None,
        "use_memory_rnc": False if no_cproto_memory_rnc else None,
        "use_multiscale_tangent": False if no_cproto_multiscale_tangent else None,
        "use_radial_clean": False if no_bproto_radial_clean else None,
        "use_striation_product": False if no_bproto_striation_product else None,
        "use_hybrid_ld_readout": False if no_bproto_hybrid_ld_readout else None,
        "use_batch_renorm": False if no_bproto_batch_renorm else None,
    }
    seed_everything(args.seed)
    resume_path = resolve_resume_checkpoint(args)
    resume_checkpoint = None
    if resume_path is not None:
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_checkpoint = torch.load(resume_path, map_location=args.device)
        validate_checkpoint(resume_checkpoint, method=bindings.method,
                            model_name=args.model, dataset_name=args.data)
        validate_resume_optimization(resume_checkpoint, requested=optimizer_name,
                                     requested_schedule=lr_schedule, requested_grad_clip=grad_clip_max_norm)
        required = {"optimizer_state", "history", "epoch", "best_rmse_km",
                    "best_checkpoint_path", "train_indices", "val_indices", "split_mode", "seed"}
        if not required.issubset(resume_checkpoint):
            raise ValueError(f"Resume checkpoint missing fields: {sorted(required - resume_checkpoint.keys())}")

    if args.train_data is None:
        train_paths = resolve_h5_paths([dataset_train_glob(args.data)])
    else:
        train_paths = resolve_h5_paths(args.train_data)

    if args.val_data is None:
        val_paths = resolve_h5_paths([dataset_val_glob(args.data)], required=False)
        if not val_paths:
            val_paths = None
    else:
        val_paths = resolve_h5_paths(args.val_data)

    source_paths = train_paths if not val_paths else [*train_paths, *val_paths]

    if resume_checkpoint is None:
        input_normalized = (not args.no_input_norm) and bindings.model.model_uses_dataset_input_norm(
            args.model
        )
    else:
        input_normalized = resume_checkpoint["input_normalized_per_sample"]
    dataset_class = dataset_class_for_model(args.model, bindings.dataset_class)
    if val_paths is None:
        if val_split_mode == "random":
            split_mode = (
                "dataset_train_random_split"
                if args.train_data is None
                else "explicit_train_data_random_split"
            )
            data_bundle = bindings.data.random_split_bundle(
                dataset_class,
                train_paths,
                normalize_input=input_normalized,
                val_fraction=args.val_fraction,
                seed=args.seed,
                split_mode=split_mode,
            )
        elif val_split_mode == "blocked":
            split_mode = (
                "dataset_train_blocked_split"
                if args.train_data is None
                else "explicit_train_data_blocked_split"
            )
            data_bundle = bindings.data.blocked_split_bundle(
                dataset_class,
                train_paths,
                normalize_input=input_normalized,
                val_fraction=args.val_fraction,
                val_gap_s=val_gap_s,
                split_mode=split_mode,
            )
        else:
            split_mode = (
                "dataset_train_periodic_blocked_split"
                if args.train_data is None
                else "explicit_train_data_periodic_blocked_split"
            )
            data_bundle = bindings.data.periodic_blocked_split_bundle(
                dataset_class,
                train_paths,
                normalize_input=input_normalized,
                val_fraction=args.val_fraction,
                val_gap_s=val_gap_s,
                split_mode=split_mode,
            )
    else:
        split_mode = "dataset_explicit_train_val_split"
        if args.train_data is not None or args.val_data is not None:
            split_mode = "explicit_train_val_split"
        data_bundle = bindings.data.fixed_split_bundle(
            dataset_class,
            train_paths,
            val_paths,
            normalize_input=input_normalized,
            split_mode=split_mode,
        )
    data_bundle = subsample_train_bundle(data_bundle, train_subsample_stride)
    input_shape = data_bundle.input_shape
    if resume_checkpoint is not None:
        require_matching_input_signature(resume_checkpoint["input_signature"],
                                         data_bundle.input_signature, "Resume checkpoint/data")
        ckpt_stride = resume_checkpoint.get("train_subsample_stride", 1)
        if ckpt_stride != train_subsample_stride:
            raise ValueError("Resume data split differs from checkpoint: train_subsample_stride.")
        for key, actual in (("train_indices", data_bundle.train_idx),
                            ("val_indices", data_bundle.val_idx),
                            ("split_mode", data_bundle.split_mode), ("seed", args.seed)):
            if resume_checkpoint[key] != actual:
                raise ValueError(f"Resume data split differs from checkpoint: {key}.")
        if "val_gap_s" in resume_checkpoint and resume_checkpoint["val_gap_s"] != val_gap_s:
            raise ValueError("Resume data split differs from checkpoint: val_gap_s.")
    train_count = len(data_bundle.train_idx)
    val_count = len(data_bundle.val_idx)
    if not train_count or not val_count:
        raise ValueError("Training and validation splits must both contain valid samples.")

    if resume_checkpoint is None:
        y_mean, y_std = target_stats(data_bundle.train_labels)
        loss_space = args.loss_space
    else:
        y_mean = float(resume_checkpoint["target_mean_km"])
        y_std = float(resume_checkpoint["target_std_km"])
        loss_space = resume_checkpoint["loss_space"]
        if loss_space != args.loss_space:
            print(
                "Resume checkpoint loss space overrides CLI: "
                f"{loss_space} (CLI requested {args.loss_space})"
            )

    drop_last = (
        len(data_bundle.train_dataset) > args.batch_size
        and len(data_bundle.train_dataset) % args.batch_size == 1
    )
    train_loader = DataLoader(
        data_bundle.train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=drop_last,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        data_bundle.val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    _, feature_count, freq_bins = input_shape
    if resume_checkpoint is None:
        model_name = args.model
        config = bindings.model.build_model_config(
            model_name,
            input_shape,
            base_channels=args.base_channels,
            dropout=args.dropout,
            **ablation_kwargs,
        )
    else:
        model_name, config = bindings.model.model_config_from_checkpoint(resume_checkpoint)
        bindings.check_config_shape(config, input_shape)
        expected_cfg = bindings.model.build_model_config(
            model_name,
            input_shape,
            base_channels=getattr(config, "base_channels", args.base_channels),
            dropout=getattr(config, "dropout", args.dropout),
            **ablation_kwargs,
        )
        for k in (
            "lambda_cl",
            "use_striation_branch",
            "use_contrast_calibration",
            "use_hybrid_readout",
            "use_bc_backbone",
            "use_filter_mix",
            "use_rnc_loss",
            "use_local_residual",
            "use_memory_rnc",
            "use_multiscale_tangent",
            "use_radial_clean",
            "use_striation_product",
            "use_hybrid_ld_readout",
            "use_batch_renorm",
        ):
            if hasattr(config, k) and getattr(config, k) != getattr(expected_cfg, k):
                raise ValueError("Resume model ablation configuration differs from checkpoint.")
    device = torch.device(args.device)
    model = bindings.model.build_model(model_name, config).to(device)
    if resume_checkpoint is None and hasattr(model, "configure_training"):
        model.configure_training(data_bundle.train_labels, y_mean, y_std,
                                 train_indices=data_bundle.train_idx)
    actual_native_signature = native_signature(data_bundle.dataset)
    if resume_checkpoint is not None and resume_checkpoint.get("native_input_signature") != actual_native_signature:
        raise ValueError("Resume native input representation differs from checkpoint")
    huber_beta = args.huber_beta if resume_checkpoint is None else resume_checkpoint["huber_beta"]
    criterion = nn.SmoothL1Loss(beta=huber_beta)
    optimizer = make_optimizer(
        model.parameters(), name=optimizer_name, lr=args.lr, weight_decay=args.weight_decay
    )

    start_epoch = 1
    end_epoch = args.epochs
    best_rmse = float("inf")
    history: list[dict[str, float]] = []

    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])

        completed_epoch = int(resume_checkpoint.get("epoch", 0))
        start_epoch = completed_epoch + 1
        end_epoch = completed_epoch + args.epochs
        best_rmse = float(
            resume_checkpoint.get(
                "best_rmse_km",
                resume_checkpoint.get("metrics", {}).get("val_rmse_km", float("inf")),
            )
        )
        history = list(resume_checkpoint.get("history", []))

    # Additional epochs form an explicit new schedule phase from requested --lr.
    # Restore optimizer momentum, but never continue the old periodic LR curve.
    for group in optimizer.param_groups:
        group["lr"] = args.lr
        group["initial_lr"] = args.lr
    scheduler = make_scheduler(optimizer, name=lr_schedule, epochs=args.epochs)
    scheduler_plan = {"policy": "new_cosine_phase" if lr_schedule == "cosine" else "constant",
                      "start_epoch": start_epoch, "phase_epochs": args.epochs,
                      "initial_lr": float(args.lr), "eta_min": 0.0 if lr_schedule == "cosine" else float(args.lr)}
    run_suffix = time_suffix()
    dataset_name = safe_name(args.data)
    output_dir = train_output_dir(args.output_dir, model_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = with_time_suffix(output_dir / f"{dataset_name}_best.pt", run_suffix)
    last_path = with_time_suffix(output_dir / f"{dataset_name}_last.pt", run_suffix)
    history_path = with_time_suffix(output_dir / f"{dataset_name}_history.json", run_suffix)
    summary_path = with_time_suffix(output_dir / f"{dataset_name}_summary.json", run_suffix)
    actual_best_path = best_path
    if resume_checkpoint is not None:
        actual_best_path = Path(resume_checkpoint["best_checkpoint_path"])
        if not actual_best_path.is_file():
            raise FileNotFoundError(f"Historical best checkpoint not found: {actual_best_path}")
        best_checkpoint = torch.load(actual_best_path, map_location="cpu")
        validate_checkpoint(best_checkpoint, method=bindings.method,
                            model_name=args.model, dataset_name=args.data)
        require_matching_input_signature(data_bundle.input_signature,
                                         best_checkpoint["input_signature"], "Historical best/data")

    print(f"Split mode: {split_mode}")
    print(f"Source files: {len(source_paths)}")
    print(f"Dataset: {args.data}")
    print(f"Model: {model_name}")
    print(f"Train/val samples: {train_count}/{val_count} (train_subsample_stride={train_subsample_stride})")
    print(f"Input: 2 x {feature_count} x {freq_bins} ({bindings.method})")
    print(f"Target normalization: mean={y_mean:.4f} km, std={y_std:.4f} km")
    objective = (f"{type(model).__name__}.compute_loss" if hasattr(model, "compute_loss")
                 else f"SmoothL1(beta={huber_beta:g})+optional_auxiliary_loss")
    print(f"Loss space: {loss_space}; objective: {objective}")
    print(f"Device: {device}")
    print(f"Run suffix: {run_suffix}")
    if resume_checkpoint is not None:
        print(f"Resume checkpoint: {resume_path}")
        print(f"Resume epochs: {start_epoch}-{end_epoch}")
        print(f"Resume scheduler: {scheduler_plan['policy']} from --lr={args.lr:g}; {optimizer_name} momentum/history restored.")

    for epoch in range(start_epoch, end_epoch + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            y_mean,
            y_std,
            loss_space,
            optimizer,
            grad_clip_max_norm=grad_clip_max_norm,
        )
        if hasattr(model, "on_epoch_end"):
            model.on_epoch_end()
        val_metrics = run_epoch(
            model, val_loader, criterion, device, y_mean, y_std, loss_space
        )
        epoch_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": epoch_lr,
            "next_lr": float(optimizer.param_groups[0]["lr"]),
            "loss_space": loss_space,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)
        print(
            f"epoch {epoch:03d} | "
            f"train loss {row['train_loss']:.4f} mae {row['train_mae_km']:.3f} km | "
            f"val loss {row['val_loss']:.4f} mae {row['val_mae_km']:.3f} km "
            f"rmse {row['val_rmse_km']:.3f} km"
        )

        improved = val_metrics["rmse_km"] < best_rmse
        if improved:
            actual_best_path = best_path
        checkpoint = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "method": bindings.method,
            "input_signature": data_bundle.input_signature,
            "native_input_signature": actual_native_signature,
            "input_shape": list(input_shape),
            "seed": args.seed,
            "best_checkpoint_path": str(actual_best_path.resolve()),
            "scheduler_plan": scheduler_plan,
            "model_state": model.state_dict(),
            "dataset_name": args.data,
            "model_name": model_name,
            "model_config": bindings.model.serialize_model_config(config),
            "target_mean_km": y_mean,
            "target_std_km": y_std,
            "loss_space": loss_space,
            "huber_beta": huber_beta,
            "input_normalized_per_sample": input_normalized,
            "split_mode": split_mode,
            "val_split_mode": val_split_mode,
            "val_gap_s": val_gap_s,
            "train_subsample_stride": train_subsample_stride,
            "source_h5_paths": [str(p) for p in source_paths],
            "val_fraction": args.val_fraction,
            "train_indices": data_bundle.train_idx,
            "val_indices": data_bundle.val_idx,
            "epoch": epoch,
            "metrics": row,
            "optimizer_state": optimizer.state_dict(),
            "optimizer_name": optimizer_name,
            "scheduler_name": lr_schedule,
            "grad_clip_max_norm": grad_clip_max_norm,
            "scheduler_state": scheduler.state_dict(),
            "best_rmse_km": min(best_rmse, val_metrics["rmse_km"]),
            "history": history,
        }
        if improved:
            best_rmse = val_metrics["rmse_km"]
            checkpoint["best_rmse_km"] = best_rmse
            torch.save(checkpoint, best_path)
        torch.save(checkpoint, last_path)

        with history_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    summary: dict[str, object] = {
        "method": bindings.method,
        "model_name": model_name,
        "dataset_name": args.data,
        "model_config": bindings.model.serialize_model_config(config),
        "objective": objective,
        "optimizer_name": optimizer_name,
        "scheduler_name": lr_schedule,
        "grad_clip_max_norm": grad_clip_max_norm,
        "optimizer_defaults": {"lr": float(args.lr), "weight_decay": float(args.weight_decay),
                               "betas": [0.9, 0.999], "eps": 1e-8},
        "paper_status": getattr(model, "PAPER_STATUS", "project_baseline_or_inspired_variant"),
        "training_stage": getattr(model, "stage", "supervised_training"),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "native_input_signature": actual_native_signature,
        "train_indices": data_bundle.train_idx,
        "val_indices": data_bundle.val_idx,
        "split_mode": split_mode,
        "val_split_mode": val_split_mode,
        "val_gap_s": val_gap_s,
        "val_fraction": float(args.val_fraction),
        "train_subsample_stride": train_subsample_stride,
        "train_sample_count": train_count,
        "val_sample_count": val_count,
        "drop_last_singleton_tail": drop_last,
        "target_mean_km": y_mean,
        "target_std_km": y_std,
        "loss_space": loss_space,
        "huber_beta": float(huber_beta),
        "seed": int(args.seed),
        "start_epoch": start_epoch,
        "end_epoch": end_epoch,
        "best_rmse_km": best_rmse if math.isfinite(best_rmse) else None,
        "best_checkpoint_path": str(actual_best_path.resolve()),
        "last_checkpoint_path": str(last_path.resolve()),
        "history_path": str(history_path.resolve()),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Best checkpoint: {actual_best_path}")
    print(f"Last checkpoint: {last_path}")
    return summary
