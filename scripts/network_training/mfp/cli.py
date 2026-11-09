"""CLI for physics-based Bartlett MFP and LFDMFP replica building and prediction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from scripts.data_processing.input_contract import read_input_signature, require_matching_input_signature
from scripts.network_training.common.cli_args import default_device, pdf_path
from scripts.network_training.common.h5_utils import resolve_h5_paths
from scripts.network_training.common.paths import (
    PROJECT_ROOT,
    dataset_test_glob,
    dataset_train_glob,
    latest_time_suffixed_path,
    safe_name,
    time_suffix,
    with_time_suffix,
)
from scripts.network_training.common.prediction_utils import (
    PredictionRow,
    save_prediction_plot,
    write_predictions_csv,
)
from scripts.network_training.mfp.bindings import (
    ARCHITECTURE_BY_PROCESSOR,
    METHODS,
    architecture_from_processor,
    artifact_type,
    model_name,
    validate_method,
    validate_processor,
)
from scripts.network_training.mfp.paths import default_output_dir, reference_output_dir, test_output_dir
from scripts.network_training.mfp.processors import build_mfp_reference, load_mfp_dataset, predict_mfp
from scripts.network_training.mfp.lfdmfp import validate_lfd_artifact
from scripts.network_training.mfp.quadrature import validate_integration_parameters

DEFAULT_ENV_PATH = PROJECT_ROOT / "simulation" / "kraken" / "input_kraken.env"


def resolve_reference_path(args: argparse.Namespace) -> Path:
    if args.reference is not None:
        path = args.reference
        if not path.is_file():
            raise FileNotFoundError(f"MFP reference artifact not found: {path}")
        return path

    architecture = architecture_from_processor(args.processor)
    dataset_name = safe_name(args.data)
    output_dir = args.output_dir if args.output_dir is not None else default_output_dir(args.method)
    base_path = reference_output_dir(output_dir, method=args.method, architecture=architecture) / f"{dataset_name}_reference.pt"
    if base_path.exists():
        return base_path
    latest_path = latest_time_suffixed_path(base_path)
    if latest_path is not None:
        print(f"Using latest MFP reference artifact: {latest_path}")
        return latest_path
    expected_pattern = base_path.with_name(f"{base_path.stem}_*{base_path.suffix}")
    raise FileNotFoundError(
        f"No {architecture} reference artifact found. Expected either {base_path} or {expected_pattern}."
    )


def _validate_artifact_signature(signature: object, shape: tuple | list, method: str) -> None:
    required = {"method", "input_shape", "frequency_hz", "element_idx", "depth_m", "pair_indices"}
    if not isinstance(signature, dict) or set(signature) != required:
        raise ValueError("MFP artifact input_signature must contain the complete physical axes.")
    if signature["method"] != method or signature["input_shape"] != list(shape):
        raise ValueError("MFP artifact input_signature method/input_shape mismatch.")

    class AxisMetadata(dict):
        filename = "MFP artifact"

    metadata = AxisMetadata(
        {
            "frequency/freq_hz": np.asarray(signature["frequency_hz"]),
            "array/element_idx": np.asarray(signature["element_idx"]),
            "array/depth_m": np.asarray(signature["depth_m"]),
        }
    )
    pairs = np.asarray(signature["pair_indices"])
    if method == "RBD":
        if signature["pair_indices"] != []:
            raise ValueError("RBD-MFP artifact cannot contain pair axes.")
    else:
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError(f"{method}-MFP artifact pair_indices must have shape [P,2].")
        metadata["pair/numerator_element_idx"] = pairs[:, 0]
        metadata["pair/denominator_element_idx"] = pairs[:, 1]
    canonical = read_input_signature(metadata, tuple(shape), method)
    require_matching_input_signature(canonical, signature, "MFP artifact physical axes")


def load_artifact(path: Path, device: torch.device, *, method: str, processor: str) -> dict[str, object]:
    method = validate_method(method)
    processor = validate_processor(processor)
    architecture = architecture_from_processor(processor)
    artifact = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(artifact, dict):
        raise TypeError(f"MFP artifact must be a dict, got {type(artifact).__name__}.")
    required = {
        "artifact_type",
        "method",
        "feature_method",
        "architecture",
        "processor",
        "input_shape",
        "input_signature",
        "range_grid_km",
        "depth_grid_m",
        "frequencies_hz",
        "receiver_depths_m",
        "freq_pair_indices",
    }
    missing = required - artifact.keys()
    if missing:
        raise ValueError(f"MFP artifact missing required fields: {', '.join(sorted(missing))}.")
    if (
        artifact["artifact_type"] != artifact_type(method, architecture)
        or artifact["method"] != model_name(method, architecture)
        or artifact["feature_method"] != method
        or artifact["architecture"] != architecture
        or artifact["processor"] != processor
    ):
        raise ValueError(f"Expected a {method}-{architecture} reference artifact; metadata mismatch.")
    shape = artifact["input_shape"]
    if (
        not isinstance(shape, (tuple, list))
        or len(shape) != 3
        or shape[0] != 2
        or any(type(v) is not int or v <= 0 for v in shape)
    ):
        raise ValueError("MFP artifact input_shape must be [2,E|P,F] with positive integer axes.")
    _validate_artifact_signature(artifact["input_signature"], shape, method)
    if processor == "lfdmfp":
        validate_lfd_artifact(artifact)
    elif method == "SCM" and "unit_replica" not in artifact:
        raise ValueError("SCM-MFP artifact missing unit_replica.")
    elif method == "RBD" and ("unit_beam_replica" not in artifact or "steering_matrix" not in artifact):
        raise ValueError("RBD-MFP artifact missing unit_beam_replica or steering_matrix.")
    return artifact


def build_command(args: argparse.Namespace) -> None:
    args.method = validate_method(args.method)
    args.processor = validate_processor(args.processor)
    architecture = architecture_from_processor(args.processor)
    if args.output_dir is None:
        args.output_dir = default_output_dir(args.method)
    device = torch.device(args.device)

    train_paths = resolve_h5_paths(
        args.train_data if args.train_data is not None else [dataset_train_glob(args.data)]
    )
    print(f"Loading HDF5 axis metadata from {len(train_paths)} file(s)")
    bundle = load_mfp_dataset(train_paths, method=args.method, max_samples=1, require_pressure=args.processor == "lfdmfp")
    artifact = build_mfp_reference(
        bundle,
        method=args.method,
        processor=args.processor,
        env_path=args.env_file,
        dataset_name=args.data,
        range_min_km=args.range_min_km,
        range_max_km=args.range_max_km,
        range_step_km=args.range_step_km,
        depth_min_m=args.depth_min_m,
        depth_max_m=args.depth_max_m,
        depth_step_m=args.depth_step_m,
        lfd_max_delta_freq_hz=args.lfd_max_delta_freq_hz,
        lfd_integration_max_cell_m=args.lfd_integration_max_cell_m,
        lfd_integration_rtol=args.lfd_integration_rtol,
        lfd_integration_max_refinements=args.lfd_integration_max_refinements,
        points_per_wavelength=args.points_per_wavelength,
        device=device,
    )

    run_suffix = time_suffix()
    dataset_name = safe_name(args.data)
    ref_dir = reference_output_dir(args.output_dir, method=args.method, architecture=architecture)
    ref_dir.mkdir(parents=True, exist_ok=True)
    reference_path = with_time_suffix(ref_dir / f"{dataset_name}_reference.pt", run_suffix)
    torch.save(artifact, reference_path)

    range_grid = artifact["range_grid_km"]
    depth_grid = artifact["depth_grid_m"]
    freq_pairs = artifact["freq_pair_indices"]
    mode_counts = artifact["mode_counts"]
    summary = {
        "architecture": architecture,
        "processor": args.processor,
        "method": args.method,
        "dataset": args.data,
        "env_path": artifact["env_path"],
        "env_title": artifact["env_title"],
        "water_bottom_m": artifact["water_bottom_m"],
        "num_frequencies": int(artifact["frequencies_hz"].numel()),
        "num_elements": int(artifact["receiver_depths_m"].numel()),
        "num_range_points": int(range_grid.numel()),
        "num_depth_points": int(depth_grid.numel()),
        "range_grid_bounds_km": [float(range_grid[0]), float(range_grid[-1])],
        "depth_grid_bounds_m": [float(depth_grid[0]), float(depth_grid[-1])],
        "min_modes": int(min(mode_counts)),
        "max_modes": int(max(mode_counts)),
        "num_lfd_freq_pairs": int(freq_pairs.size(0)),
        "lfd_max_delta_freq_hz": float(args.lfd_max_delta_freq_hz),
    }
    if args.processor == "lfdmfp":
        summary.update({name: artifact[name] for name in (
            "algorithm_version", "input_representation", "lfd_aggregation", "lfd_score_definition",
            "lfd_depth_estimator", "lfd_endpoint_policy", "excluded_frequency_indices_no_modes", "lfd_quadrature",
        )})
        summary["integration_depth_grid_m"] = artifact["integration_depth_grid_m"].tolist()
        summary["integration_weights_m"] = artifact["integration_weights_m"].tolist()
        summary["frequency_pair_indices"] = freq_pairs.tolist()
    summary_path = with_time_suffix(ref_dir / f"{dataset_name}_mfp_summary.json", run_suffix)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Dataset: {args.data}")
    print(f"Method / Processor: {args.method} / {architecture}")
    print(f"Environment: {artifact['env_path']} ({artifact['env_title']}, bottom={artifact['water_bottom_m']} m)")
    print(
        f"Grid: {depth_grid.numel()} depths [{float(depth_grid[0]):.1f}, {float(depth_grid[-1]):.1f}] m x "
        f"{range_grid.numel()} ranges [{float(range_grid[0]):.3f}, {float(range_grid[-1]):.3f}] km"
    )
    print(
        f"Frequencies: {artifact['frequencies_hz'].numel()} bins | "
        f"modes per bin: {min(mode_counts)}..{max(mode_counts)} | "
        f"LFD pairs: {freq_pairs.size(0)}"
    )
    print(f"Device: {device}")
    print(f"Wrote MFP summary: {summary_path}")
    print(f"Wrote reference artifact: {reference_path}")


def predict_command(args: argparse.Namespace) -> None:
    args.method = validate_method(args.method)
    args.processor = validate_processor(args.processor)
    architecture = architecture_from_processor(args.processor)
    if args.output_dir is None:
        args.output_dir = default_output_dir(args.method)
    device = torch.device(args.device)

    reference_path = resolve_reference_path(args)
    artifact = load_artifact(reference_path, device, method=args.method, processor=args.processor)

    input_paths = resolve_h5_paths(
        args.input_data if args.input_data is not None else [dataset_test_glob(args.data)]
    )
    bundle = load_mfp_dataset(input_paths, method=args.method, max_samples=args.max_predict_samples, require_pressure=args.processor == "lfdmfp")

    artifact_shape = tuple(int(v) for v in artifact["input_shape"])
    if tuple(bundle.input_shape) != artifact_shape:
        raise ValueError(
            f"Input shape mismatch: reference has {artifact_shape}, prediction data has {bundle.input_shape}."
        )
    require_matching_input_signature(
        artifact["input_signature"], bundle.input_signature, f"{args.method}-{architecture} prediction data"
    )

    pred_km, pred_depth_m, peak_score = predict_mfp(
        artifact,
        bundle,
        batch_size=args.batch_size,
        device=device,
    )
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
    out_dir = test_output_dir(args.output_dir, method=args.method, architecture=architecture)
    csv_base = out_dir / f"{dataset_name}_predictions.csv" if args.predictions_csv is None else args.predictions_csv
    csv_path = with_time_suffix(csv_base, run_suffix)
    write_predictions_csv(rows, csv_path)
    if args.processor == "lfdmfp":
        metadata_path = csv_path.with_suffix(".metadata.json")
        metadata_path.write_text(json.dumps({
            "algorithm_version": artifact["algorithm_version"],
            "input_representation": artifact["input_representation"],
            "lfd_aggregation": artifact["lfd_aggregation"],
            "score_definition": artifact["lfd_score_definition"],
            "auxiliary_depth_definition": artifact["lfd_depth_estimator"],
            "lfd_quadrature": artifact["lfd_quadrature"],
            "reference_artifact": str(reference_path),
        }, indent=2), encoding="utf-8")
    print(f"Wrote predictions: {csv_path}")

    if not args.no_plot:
        plot_base = out_dir / f"{dataset_name}_range_prediction.pdf" if args.plot_path is None else args.plot_path
        plot_path = with_time_suffix(plot_base, run_suffix)
        save_prediction_plot(rows, plot_path, title=f"{args.method}-{architecture} Source Range Prediction")
        print(f"Wrote prediction plot: {plot_path}")

    mae = total_abs_error / max(1, len(rows))
    mean_depth = float(pred_depth_m.mean().item()) if pred_depth_m.numel() > 0 else 0.0
    mean_score = float(peak_score.mean().item()) if peak_score.numel() > 0 else 0.0
    print(f"Reference artifact: {reference_path}")
    print(
        f"Predicted {len(rows)} samples | MAE {mae:.3f} km | "
        f"mean est depth {mean_depth:.1f} m | mean processor score {mean_score:.4f}"
    )
    for row in rows[: args.print_first]:
        print(
            f"sample {row[0]:04d} source_segment_idx={row[1]}: "
            f"t={row[2]:.3f} s, pred={row[3]:.3f} km, "
            f"true={row[4]:.3f} km, abs_error={row[5]:.3f} km"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Physics-based Bartlett MFP and LFDMFP for RBD/SCM HDF5 datasets.",
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_p = subparsers.add_parser(
        "build",
        help="Build normal-mode replica reference artifact from `.env` and HDF5 physical axes.",
        allow_abbrev=False,
    )
    build_p.add_argument("--method", required=True, choices=METHODS)
    build_p.add_argument("--processor", required=True, choices=tuple(ARCHITECTURE_BY_PROCESSOR))
    build_p.add_argument("--data", required=True, help="Dataset code under outputs/Datasets.")
    build_p.add_argument("--train-data", nargs="+", default=None)
    build_p.add_argument("--env-file", type=Path, default=DEFAULT_ENV_PATH)
    build_p.add_argument("--output-dir", type=Path, default=None, help="Defaults to outputs/networks_results/<METHOD>.")
    build_p.add_argument("--range-min-km", type=float, default=0.50)
    build_p.add_argument("--range-max-km", type=float, default=2.50)
    build_p.add_argument("--range-step-km", type=float, default=0.005)
    build_p.add_argument("--depth-min-m", type=float, default=4.0)
    build_p.add_argument("--depth-max-m", type=float, default=100.0)
    build_p.add_argument("--depth-step-m", type=float, default=2.0,
                         help="Auxiliary source-depth search spacing, independent of LFDMFP integration accuracy.")
    build_p.add_argument("--lfd-max-delta-freq-hz", type=float, default=25.0)
    build_p.add_argument("--lfd-integration-max-cell-m", type=float, default=2.0)
    build_p.add_argument("--lfd-integration-rtol", type=float, default=1e-5)
    build_p.add_argument("--lfd-integration-max-refinements", type=int, default=6)
    build_p.add_argument("--points-per-wavelength", type=float, default=20.0)
    build_p.add_argument("--device", default=default_device())
    build_p.set_defaults(func=build_command)

    pred_p = subparsers.add_parser(
        "predict",
        help="Evaluate Bartlett MFP or LFDMFP ambiguity surfaces on HDF5 test files.",
        allow_abbrev=False,
    )
    pred_p.add_argument("--method", required=True, choices=METHODS)
    pred_p.add_argument("--processor", required=True, choices=tuple(ARCHITECTURE_BY_PROCESSOR))
    pred_p.add_argument("--data", required=True, help="Dataset code under outputs/Datasets.")
    pred_p.add_argument("--input-data", nargs="+", default=None)
    pred_p.add_argument("--reference", type=Path, default=None)
    pred_p.add_argument("--output-dir", type=Path, default=None, help="Defaults to outputs/networks_results/<METHOD>.")
    pred_p.add_argument("--batch-size", type=int, default=64)
    pred_p.add_argument("--device", default=default_device())
    pred_p.add_argument("--predictions-csv", type=Path, default=None)
    pred_p.add_argument("--plot-path", type=pdf_path, default=None, help="PDF path for label and prediction markers.")
    pred_p.add_argument("--no-plot", action="store_true")
    pred_p.add_argument("--print-first", type=int, default=10)
    pred_p.add_argument("--max-predict-samples", type=int, default=None)
    pred_p.set_defaults(func=predict_command)

    return parser


def validate_arguments(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    try:
        args.method = validate_method(args.method)
        args.processor = validate_processor(args.processor)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output_dir is None:
        args.output_dir = default_output_dir(args.method)
    for name in ("batch_size", "max_predict_samples"):
        val = getattr(args, name, None)
        if val is not None and val <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if getattr(args, "print_first", 0) < 0:
        parser.error("--print-first must be nonnegative")
    if args.command == "build":
        if args.range_min_km <= 0.0 or args.range_step_km <= 0.0 or args.range_max_km < args.range_min_km:
            parser.error("Invalid range grid: require 0 < range-min-km <= range-max-km and range-step-km > 0")
        if args.depth_min_m <= 0.0 or args.depth_step_m <= 0.0 or args.depth_max_m < args.depth_min_m:
            parser.error("Invalid depth grid: require 0 < depth-min-m <= depth-max-m and depth-step-m > 0")
        if args.lfd_max_delta_freq_hz <= 0.0:
            parser.error("--lfd-max-delta-freq-hz must be positive")
        try:
            validate_integration_parameters(args.lfd_integration_max_cell_m, args.lfd_integration_rtol,
                                            args.lfd_integration_max_refinements)
        except ValueError as exc:
            parser.error(str(exc))
        if args.points_per_wavelength < 8.0:
            parser.error("--points-per-wavelength must be >= 8.0")


def main() -> None:
    parser = build_parser()
    if len(sys.argv) == 1:
        parser.print_help()
        raise SystemExit(2)
    args = parser.parse_args()
    validate_arguments(args, parser)
    args.func(args)
