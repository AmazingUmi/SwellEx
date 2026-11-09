"""CLI for method-aware GRNN reference building and prediction."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import numpy as np

from scripts.network_training.grnn.bindings import METHODS, artifact_type, model_name, validate_method
from scripts.network_training.grnn.data import (
    GrnnFeatureBundle, load_grnn_features, subset_grnn_bundle, temporal_split_grnn_bundle,
)
from scripts.network_training.grnn.model import GrnnRegressor, kernel_scale
from scripts.network_training.common.cli_args import default_device, pdf_path, seed_int
from scripts.network_training.common.h5_utils import resolve_h5_paths
from scripts.data_processing.input_contract import read_input_signature, require_matching_input_signature
from scripts.network_training.common.paths import (
    dataset_test_glob, dataset_train_glob, latest_time_suffixed_path,
    safe_name, time_suffix, with_time_suffix,
)
from scripts.network_training.common.prediction_utils import (
    PredictionRow, save_prediction_plot, write_predictions_csv,
)
from scripts.network_training.grnn.paths import (
    default_output_dir, reference_output_dir, test_output_dir,
)


def default_sigma_candidates() -> list[float]:
    return [
        *[round(0.01 * i, 2) for i in range(1, 11)],
        *[round(0.1 * i, 2) for i in range(2, 21)],
    ]


def subsample_grnn_bundle(bundle: GrnnFeatureBundle, stride: int) -> GrnnFeatureBundle:
    """Deterministically subsample GRNN reference windows chronologically while preserving endpoints."""
    if type(stride) is not int or stride < 1:
        raise ValueError("--reference-subsample-stride must be a positive integer.")
    if stride == 1:
        return bundle
    if len(bundle.window_center_s) < 1:
        raise ValueError("Cannot subsample an empty GRNN reference bundle.")
    ordered = sorted(range(len(bundle.window_center_s)), key=lambda i: (bundle.window_center_s[i], i))
    sub_idx = ordered[::stride]
    if ordered[-1] != sub_idx[-1]:
        sub_idx.append(ordered[-1])
    return subset_grnn_bundle(bundle, sub_idx)


def resolve_reference_path(args: argparse.Namespace) -> Path:
    if args.reference is not None:
        path = args.reference
        if not path.is_file():
            raise FileNotFoundError(f"Reference artifact not found: {path}")
        return path

    dataset_name = safe_name(args.data)
    output_dir = args.output_dir if args.output_dir is not None else default_output_dir(args.method)
    base_path = reference_output_dir(output_dir, method=args.method) / f"{dataset_name}_reference.pt"
    if base_path.exists():
        return base_path
    latest_path = latest_time_suffixed_path(base_path)
    if latest_path is not None:
        print(f"Using latest reference artifact: {latest_path}")
        return latest_path
    expected_pattern = base_path.with_name(f"{base_path.stem}_*{base_path.suffix}")
    raise FileNotFoundError(
        "No GRNN reference artifact found. Expected either "
        f"{base_path} or a timestamped file like {expected_pattern}."
    )


def _validate_artifact_signature(signature: object, shape: tuple | list, method: str) -> None:
    required = {"method", "input_shape", "frequency_hz", "element_idx", "depth_m", "pair_indices"}
    if not isinstance(signature, dict) or set(signature) != required:
        raise ValueError("GRNN artifact input_signature must contain the complete physical axes.")
    if signature["method"] != method or signature["input_shape"] != list(shape):
        raise ValueError("GRNN artifact input_signature method/input_shape mismatch.")

    class AxisMetadata(dict):
        filename = "GRNN artifact"

    metadata = AxisMetadata({
        "frequency/freq_hz": np.asarray(signature["frequency_hz"]),
        "array/element_idx": np.asarray(signature["element_idx"]),
        "array/depth_m": np.asarray(signature["depth_m"]),
    })
    pairs = np.asarray(signature["pair_indices"])
    if method == "RBD":
        if signature["pair_indices"] != []:
            raise ValueError("RBD-GRNN artifact cannot contain pair axes.")
    else:
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError(f"{method}-GRNN artifact pair_indices must have shape [P,2].")
        metadata["pair/numerator_element_idx"] = pairs[:, 0]
        metadata["pair/denominator_element_idx"] = pairs[:, 1]
    canonical = read_input_signature(metadata, tuple(shape), method)
    require_matching_input_signature(canonical, signature, "GRNN artifact physical axes")


def load_artifact(path: Path, device: torch.device, *, method: str) -> dict[str, object]:
    method = validate_method(method)
    artifact = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(artifact, dict):
        raise TypeError(f"GRNN artifact must be a dict, got {type(artifact).__name__}.")
    required = {"artifact_type", "method", "input_signature", "input_shape", "feature_dim",
                "reference_sample_count", "per_sample_channel_norm", "spread", "eps",
                "standardize_input", "feature_mean", "feature_std", "x_reference", "y_reference_km"}
    missing = required - artifact.keys()
    if missing:
        raise ValueError(f"GRNN artifact missing required fields: {', '.join(sorted(missing))}.")
    if artifact["artifact_type"] != artifact_type(method) or artifact["method"] != model_name(method):
        raise ValueError(f"Expected a {method}-GRNN reference artifact; method mismatch.")
    shape = artifact["input_shape"]
    if (not isinstance(shape, (tuple, list)) or len(shape) != 3 or shape[0] != 2
            or any(type(value) is not int or value <= 0 for value in shape)):
        raise ValueError("GRNN artifact input_shape must be [2,E|P,F] with positive integer axes.")
    if type(artifact["per_sample_channel_norm"]) is not bool:
        raise ValueError("GRNN artifact per_sample_channel_norm must be a boolean.")
    _validate_artifact_signature(artifact["input_signature"], shape, method)
    expected_dim = math.prod(shape)
    if type(artifact["feature_dim"]) is not int or artifact["feature_dim"] != expected_dim:
        raise ValueError("GRNN artifact feature_dim disagrees with input_shape.")
    x = torch.as_tensor(artifact["x_reference"])
    count = artifact["reference_sample_count"]
    if type(count) is not int or count <= 0 or tuple(x.shape) != (count, expected_dim):
        raise ValueError("GRNN artifact reference_sample_count/feature_dim disagree with x_reference.")
    if "reference_subsample_stride" in artifact:
        stride = artifact["reference_subsample_stride"]
        if type(stride) is not int or stride < 1:
            raise ValueError("GRNN artifact reference_subsample_stride must be a positive integer.")
    return artifact


def metric_summary(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict[str, float]:
    err = y_pred.view(-1) - y_true.view(-1)
    mae = float(err.abs().mean())
    rmse = math.sqrt(float(err.square().mean()))
    mape = float((err.abs() / y_true.view(-1).abs().clamp_min(1.0e-12)).mean() * 100.0)
    return {"mae_km": mae, "rmse_km": rmse, "mape_pct": mape}


def select_sigma_by_validation(
    train_bundle: GrnnFeatureBundle,
    val_bundle: GrnnFeatureBundle,
    *,
    candidates: list[float],
    standardize_input: bool,
    batch_size: int,
    device: torch.device,
) -> tuple[float, list[dict[str, float]]]:
    if not candidates:
        raise ValueError("At least one sigma candidate is required.")
    require_matching_input_signature(train_bundle.input_signature, val_bundle.input_signature, "GRNN validation data")
    model = GrnnRegressor(
        spread=candidates[0],
        standardize_input=standardize_input,
        device=device,
    )
    model.fit_reference(train_bundle.x, train_bundle.y_range_km)
    predictions = model.predict_candidates(val_bundle.x, candidates=candidates, batch_size=batch_size)
    results: list[dict[str, float]] = []
    for sigma, pred in zip(candidates, predictions):
        metrics = metric_summary(val_bundle.y_range_km, pred)
        row = {"sigma": float(sigma), **metrics}
        results.append(row)
        print(
            f"GRNN sigma {sigma:g} | "
            f"val MAE {metrics['mae_km']:.3f} km | "
            f"RMSE {metrics['rmse_km']:.3f} km | "
            f"MAPE {metrics['mape_pct']:.3f}%"
        )
    best = min(results, key=lambda row: row["mape_pct"])
    return float(best["sigma"]), results


def select_sigma_by_cv(
    bundle: GrnnFeatureBundle,
    *,
    candidates: list[float],
    cv_folds: int,
    seed: int,
    standardize_input: bool,
    batch_size: int,
    device: torch.device,
) -> tuple[float, list[dict[str, float]]]:
    n_samples = bundle.x.size(0)
    if not candidates:
        raise ValueError("At least one sigma candidate is required.")
    if type(cv_folds) is not int or cv_folds < 2:
        raise ValueError("Cross-validation requires --cv-folds >= 2.")
    if cv_folds > n_samples:
        raise ValueError(f"--cv-folds ({cv_folds}) cannot exceed samples ({n_samples}).")

    generator = torch.Generator()
    generator.manual_seed(seed)
    shuffled = torch.randperm(n_samples, generator=generator)
    folds = torch.tensor_split(shuffled, cv_folds)

    candidate_metrics: list[list[dict[str, float]]] = [[] for _ in candidates]
    for fold_id in range(cv_folds):
        val_idx = folds[fold_id]
        train_idx = torch.cat([folds[i] for i in range(cv_folds) if i != fold_id])
        model = GrnnRegressor(
            spread=candidates[0],
            standardize_input=standardize_input,
            device=device,
        )
        model.fit_reference(bundle.x[train_idx], bundle.y_range_km[train_idx])
        predictions = model.predict_candidates(bundle.x[val_idx], candidates=candidates, batch_size=batch_size)
        for fold_metrics, pred in zip(candidate_metrics, predictions):
            fold_metrics.append(metric_summary(bundle.y_range_km[val_idx], pred))

    results: list[dict[str, float]] = []
    for sigma, fold_metrics in zip(candidates, candidate_metrics):
        row = {
            "sigma": float(sigma),
            "mean_mae_km": float(sum(m["mae_km"] for m in fold_metrics) / cv_folds),
            "mean_rmse_km": float(sum(m["rmse_km"] for m in fold_metrics) / cv_folds),
            "mean_mape_pct": float(sum(m["mape_pct"] for m in fold_metrics) / cv_folds),
        }
        results.append(row)
        print(
            f"GRNN sigma {sigma:g} | "
            f"CV MAE {row['mean_mae_km']:.3f} km | "
            f"RMSE {row['mean_rmse_km']:.3f} km | "
            f"MAPE {row['mean_mape_pct']:.3f}%"
        )

    best = min(results, key=lambda row: row["mean_mape_pct"])
    return float(best["sigma"]), results


def build_command(args: argparse.Namespace) -> dict[str, object]:
    args.method = validate_method(args.method)
    if args.output_dir is None:
        args.output_dir = default_output_dir(args.method)
    reference_subsample_stride = getattr(args, "reference_subsample_stride", 1)
    if type(reference_subsample_stride) is not int or reference_subsample_stride < 1:
        raise ValueError("--reference-subsample-stride must be positive.")
    val_split_mode = getattr(args, "val_split_mode", "legacy")
    val_fraction = getattr(args, "val_fraction", 0.2)
    val_gap_s = getattr(args, "val_gap_s", 0.0)
    if val_split_mode not in {"legacy", "periodic_blocked"}:
        raise ValueError("--val-split-mode must be legacy or periodic_blocked.")
    if not math.isfinite(val_fraction) or not 0 < val_fraction < 1:
        raise ValueError("--val-fraction must be finite and strictly between 0 and 1.")
    if not math.isfinite(val_gap_s) or val_gap_s < 0:
        raise ValueError("--val-gap-s must be finite and nonnegative.")
    if val_split_mode == "periodic_blocked":
        if args.val_data is not None:
            raise ValueError("--val-data cannot be combined with --val-split-mode periodic_blocked.")
        if args.max_reference_samples is not None or args.max_validation_samples is not None:
            raise ValueError("Periodic split requires complete training HDF5 data; sample caps are not supported.")
    device = torch.device(args.device)
    train_paths = resolve_h5_paths(
        args.train_data if args.train_data is not None else [dataset_train_glob(args.data)]
    )
    val_paths = (
        resolve_h5_paths(args.val_data, required=True)
        if args.val_data is not None
        else []
    )

    print(f"Loading reference HDF5 files: {len(train_paths)}")
    train_bundle = load_grnn_features(
        train_paths,
        method=args.method,
        per_sample_channel_norm=args.per_sample_channel_norm,
        max_samples=args.max_reference_samples,
    )
    val_bundle = None
    if val_split_mode == "periodic_blocked":
        train_bundle, val_bundle = temporal_split_grnn_bundle(
            train_bundle, val_fraction=val_fraction, val_gap_s=val_gap_s,
        )
    split_train_indices = train_bundle.sample_indices or list(range(len(train_bundle.window_center_s)))
    train_bundle = subsample_grnn_bundle(train_bundle, reference_subsample_stride)

    sigma = float(args.spread)
    search_results: list[dict[str, float]] = []
    sigma_source = "cli_spread"
    candidates = (
        [float(value) for value in args.sigma_candidates]
        if args.sigma_candidates is not None
        else default_sigma_candidates()
    )

    if val_bundle is not None:
        sigma, search_results = select_sigma_by_validation(
            train_bundle, val_bundle, candidates=candidates,
            standardize_input=args.standardize_input, batch_size=args.batch_size, device=device,
        )
        sigma_source = "periodic_blocked_validation"
    elif val_paths:
        print(f"Loading validation HDF5 files for sigma selection: {len(val_paths)}")
        val_bundle = load_grnn_features(
            val_paths,
            method=args.method,
            per_sample_channel_norm=args.per_sample_channel_norm,
            max_samples=args.max_validation_samples,
        )
        require_matching_input_signature(
            train_bundle.input_signature, val_bundle.input_signature, "GRNN validation data"
        )
        sigma, search_results = select_sigma_by_validation(
            train_bundle,
            val_bundle,
            candidates=candidates,
            standardize_input=args.standardize_input,
            batch_size=args.batch_size,
            device=device,
        )
        sigma_source = "validation"
    elif args.cv_folds > 1:
        sigma, search_results = select_sigma_by_cv(
            train_bundle,
            candidates=candidates,
            cv_folds=args.cv_folds,
            seed=args.seed,
            standardize_input=args.standardize_input,
            batch_size=args.batch_size,
            device=device,
        )
        sigma_source = "cross_validation"
    elif args.sigma_candidates is not None:
        print("--sigma-candidates were provided but no --val-data or --cv-folds > 1 was set.")
        print(f"Using --spread {sigma:g} without sigma search.")

    model = GrnnRegressor(
        spread=sigma,
        standardize_input=args.standardize_input,
        device=device,
    )
    model.fit_reference(train_bundle.x, train_bundle.y_range_km)

    split_metadata = {
        "val_split_mode": val_split_mode,
        "val_fraction": val_fraction,
        "val_gap_s": val_gap_s,
        "split_train_indices": split_train_indices,
        "train_indices": train_bundle.sample_indices or list(range(len(train_bundle.window_center_s))),
        "val_indices": [] if val_bundle is None else val_bundle.sample_indices,
        "train_source_segment_idx": train_bundle.source_segment_idx,
        "val_source_segment_idx": [] if val_bundle is None else val_bundle.source_segment_idx,
        "train_sample_count": len(train_bundle.window_center_s),
        "val_sample_count": 0 if val_bundle is None else len(val_bundle.window_center_s),
        "validation_source_h5_paths": [] if val_bundle is None else [str(p) for p in val_bundle.source_paths],
    }

    _, feature_count, freq_bins = train_bundle.input_shape
    feature_axis = "elements" if args.method == "RBD" else "pair-vector entries"
    artifact = {
        "artifact_type": artifact_type(args.method),
        "method": model_name(args.method),
        "dataset_name": args.data,
        "input_shape": train_bundle.input_shape,
        "input_signature": train_bundle.input_signature,
        "feature_dim": int(train_bundle.x.size(1)),
        "reference_sample_count": int(train_bundle.x.size(0)),
        "reference_subsample_stride": reference_subsample_stride,
        "source_h5_paths": [str(path) for path in train_bundle.source_paths],
        "per_sample_channel_norm": bool(args.per_sample_channel_norm),
        "sigma_source": sigma_source,
        "sigma_search_results": search_results,
        **split_metadata,
        **model.to_artifact(),
    }

    run_suffix = time_suffix()
    dataset_name = safe_name(args.data)
    ref_dir = reference_output_dir(args.output_dir, method=args.method)
    ref_dir.mkdir(parents=True, exist_ok=True)
    reference_path = with_time_suffix(ref_dir / f"{dataset_name}_reference.pt", run_suffix)
    torch.save(artifact, reference_path)

    summary: dict[str, object] = {
        "artifact_type": artifact["artifact_type"],
        "method": args.method,
        "model_name": artifact["method"],
        "dataset_name": args.data,
        "input_shape": list(train_bundle.input_shape),
        "feature_dim": artifact["feature_dim"],
        "reference_sample_count": artifact["reference_sample_count"],
        "reference_subsample_stride": reference_subsample_stride,
        "spread": sigma,
        "sigma_source": sigma_source,
        "standardize_input": bool(args.standardize_input),
        "per_sample_channel_norm": bool(args.per_sample_channel_norm),
        "reference_path": str(reference_path.resolve()),
        "source_h5_paths": artifact["source_h5_paths"],
        **split_metadata,
    }
    summary_path = with_time_suffix(ref_dir / f"{dataset_name}_summary.json", run_suffix)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if search_results:
        search_path = with_time_suffix(ref_dir / f"{dataset_name}_sigma_search.json", run_suffix)
        with search_path.open("w", encoding="utf-8") as f:
            json.dump(search_results, f, indent=2)
        print(f"Wrote sigma search: {search_path}")

    print(f"Dataset: {args.data}")
    print(f"Reference files: {len(train_paths)}")
    print(
        "Input: "
        f"2 x {feature_count} {feature_axis} x {freq_bins} freq bins "
        f"= {artifact['feature_dim']} GRNN input nodes"
    )
    print(f"Pattern layer size: {artifact['reference_sample_count']} (stride={reference_subsample_stride})")
    print("Summation layer: 1 weighted S node + 1 unweighted D node")
    print("Output layer: 1 range value in km")
    print(f"Spread sigma: {sigma:g} ({sigma_source})")
    print(f"Feature standardization: {args.standardize_input}")
    print(f"Per-sample channel normalization: {args.per_sample_channel_norm}")
    print(f"Device: {device}")
    print(f"Wrote GRNN summary: {summary_path}")
    print(f"Wrote reference artifact: {reference_path}")
    return summary


def predict_command(args: argparse.Namespace) -> None:
    args.method = validate_method(args.method)
    if args.output_dir is None:
        args.output_dir = default_output_dir(args.method)
    device = torch.device(args.device)
    reference_path = resolve_reference_path(args)
    artifact = load_artifact(reference_path, device, method=args.method)
    model = GrnnRegressor.from_artifact(artifact, device=device)

    input_paths = resolve_h5_paths(
        args.input_data if args.input_data is not None else [dataset_test_glob(args.data)]
    )
    bundle = load_grnn_features(
        input_paths,
        method=args.method,
        per_sample_channel_norm=bool(artifact.get("per_sample_channel_norm", False)),
        max_samples=args.max_predict_samples,
    )

    artifact_shape = tuple(int(value) for value in artifact["input_shape"])
    if tuple(bundle.input_shape) != artifact_shape:
        raise ValueError(
            f"Input shape mismatch: reference has {artifact_shape}, "
            f"prediction data has {bundle.input_shape}."
        )

    require_matching_input_signature(
        artifact["input_signature"], bundle.input_signature, "GRNN prediction data"
    )
    pred_km = model.predict(bundle.x, batch_size=args.batch_size).view(-1)
    target_km = bundle.y_range_km.view(-1)
    rows: list[PredictionRow] = []
    total_abs_error = 0.0
    for sample, (pred, target) in enumerate(zip(pred_km.tolist(), target_km.tolist())):
        abs_error = abs(pred - target)
        rows.append(
            (
                sample,
                bundle.source_segment_idx[sample],
                bundle.window_center_s[sample],
                pred,
                target,
                abs_error,
            )
        )
        total_abs_error += abs_error

    run_suffix = time_suffix()
    dataset_name = safe_name(args.data)
    if args.predictions_csv is None:
        csv_base = test_output_dir(args.output_dir, method=args.method) / f"{dataset_name}_predictions.csv"
    else:
        csv_base = args.predictions_csv
    csv_path = with_time_suffix(csv_base, run_suffix)
    write_predictions_csv(rows, csv_path)
    print(f"Wrote predictions: {csv_path}")

    if not args.no_plot:
        if args.plot_path is None:
            plot_base = test_output_dir(args.output_dir, method=args.method) / f"{dataset_name}_range_prediction.pdf"
        else:
            plot_base = args.plot_path
        plot_path = with_time_suffix(plot_base, run_suffix)
        save_prediction_plot(rows, plot_path, title=f"{args.method}-GRNN Source Range Prediction")
        print(f"Wrote prediction plot: {plot_path}")

    mae = total_abs_error / max(1, len(rows))
    print(f"Reference artifact: {reference_path}")
    print(f"Predicted {len(rows)} samples | MAE {mae:.3f} km")
    for row in rows[: args.print_first]:
        print(
            f"sample {row[0]:04d} source_segment_idx={row[1]}: "
            f"t={row[2]:.3f} s, pred={row[3]:.3f} km, "
            f"true={row[4]:.3f} km, abs_error={row[5]:.3f} km"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone GRNN for native or MATLAB-reversed RBD/SCM HDF5 datasets.",
        allow_abbrev=False
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser_ = subparsers.add_parser(
        "build",
        help="Build a GRNN reference artifact from the selected method HDF5 training files.",
        allow_abbrev=False,
    )
    build_parser_.add_argument("--method", required=True, choices=METHODS)
    build_parser_.add_argument("--data", required=True, help="Dataset code under outputs/Datasets.")
    build_parser_.add_argument("--train-data", nargs="+", default=None)
    build_parser_.add_argument("--val-data", nargs="+", default=None)
    build_parser_.add_argument("--output-dir", type=Path, default=None, help="Defaults to outputs/networks_results/<METHOD>.")
    build_parser_.add_argument("--spread", type=float, default=0.01)
    build_parser_.add_argument("--sigma-candidates", nargs="+", type=float, default=None)
    build_parser_.add_argument("--cv-folds", type=int, default=0)
    build_parser_.add_argument("--val-split-mode", choices=("legacy", "periodic_blocked"), default="legacy",
                               help="Use a temporal holdout from training HDF5, or preserve explicit validation/CV behavior.")
    build_parser_.add_argument("--val-fraction", type=float, default=0.2)
    build_parser_.add_argument("--val-gap-s", type=float, default=0.0)
    build_parser_.add_argument("--seed", type=seed_int, default=2026)
    build_parser_.add_argument("--batch-size", type=int, default=128)
    build_parser_.add_argument("--device", default=default_device())
    build_parser_.add_argument("--standardize-input", action="store_true")
    build_parser_.add_argument("--per-sample-channel-norm", action="store_true")
    build_parser_.add_argument("--max-reference-samples", type=int, default=None)
    build_parser_.add_argument("--max-validation-samples", type=int, default=None)
    build_parser_.add_argument(
        "--reference-subsample-stride",
        type=int,
        default=1,
        help=(
            "Deterministic chronological endpoint-preserving subsampling stride "
            "for reference training windows before sigma selection and fitting."
        ),
    )
    build_parser_.set_defaults(func=build_command)

    predict_parser = subparsers.add_parser(
        "predict",
        help="Run a method-matching GRNN reference artifact on HDF5 test files.",
        allow_abbrev=False,
    )
    predict_parser.add_argument("--method", required=True, choices=METHODS)
    predict_parser.add_argument("--data", required=True, help="Dataset code under outputs/Datasets.")
    predict_parser.add_argument("--input-data", nargs="+", default=None)
    predict_parser.add_argument("--reference", type=Path, default=None)
    predict_parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to outputs/networks_results/<METHOD>.")
    predict_parser.add_argument("--batch-size", type=int, default=128)
    predict_parser.add_argument("--device", default=default_device())
    predict_parser.add_argument("--predictions-csv", type=Path, default=None)
    predict_parser.add_argument("--plot-path", type=pdf_path, default=None, help="PDF path for all label and prediction markers.")
    predict_parser.add_argument("--no-plot", action="store_true")
    predict_parser.add_argument("--print-first", type=int, default=10)
    predict_parser.add_argument("--max-predict-samples", type=int, default=None)
    predict_parser.set_defaults(func=predict_command)

    return parser


def validate_arguments(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> None:
    def _fail(message: str) -> None:
        if parser is not None:
            parser.error(message)
        raise ValueError(message)

    try:
        args.method = validate_method(args.method)
    except ValueError as exc:
        _fail(str(exc))
    if args.output_dir is None:
        args.output_dir = default_output_dir(args.method)
    for name in ("batch_size", "max_reference_samples", "max_validation_samples", "max_predict_samples"):
        value = getattr(args, name, None)
        if value is not None and value <= 0:
            _fail(f"--{name.replace('_', '-')} must be positive")
    if getattr(args, "print_first", 0) < 0:
        _fail("--print-first must be nonnegative")
    if args.command == "build":
        if not math.isfinite(args.val_fraction) or not 0 < args.val_fraction < 1:
            _fail("--val-fraction must be finite and strictly between 0 and 1.")
        if not math.isfinite(args.val_gap_s) or args.val_gap_s < 0:
            _fail("--val-gap-s must be finite and nonnegative.")
        if args.val_split_mode == "periodic_blocked":
            if args.val_data is not None:
                _fail("--val-data cannot be combined with --val-split-mode periodic_blocked.")
            if args.max_reference_samples is not None or args.max_validation_samples is not None:
                _fail("Periodic split requires complete training HDF5 data; sample caps are not supported.")
        stride = getattr(args, "reference_subsample_stride", 1)
        if type(stride) is not int or stride < 1:
            _fail("--reference-subsample-stride must be positive.")
        if args.cv_folds < 0 or args.cv_folds == 1:
            _fail("--cv-folds must be 0 or at least 2")
        for name, values in (("spread", [args.spread]), ("sigma-candidates", args.sigma_candidates or [])):
            for value in values:
                try:
                    kernel_scale(value)
                except ValueError as exc:
                    _fail(f"--{name}: {exc}")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        parser.print_help()
        raise SystemExit(2)
    args = parser.parse_args(argv)
    validate_arguments(args, parser)
    args.func(args)
