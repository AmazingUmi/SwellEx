"""Strict configuration shared by local dispatch and remote execution."""
from __future__ import annotations

import copy
import math
from pathlib import Path, PurePosixPath
import re
import tomllib

from scripts.data_processing.generation_config import (
    FREQUENCY_KEYS,
    MULTIPATH_DEFAULTS,
    normalize_config,
    validate_generation_tables,
)
from scripts.data_processing.input_contract import METHODS
from scripts.network_training.catalog import ARCHITECTURES

FIELDS = {
    "experiment": {"methods", "networks"},
    "remote": {"host", "repository", "workspace", "base_python", "uv"},
    "validation": {
        "device",
        "seed",
        "threads",
        "quick_timeout_s",
        "generation_timeout_s",
        "training_timeout_s",
    },
    "dataset": {
        "event_name",
        "ctd_file",
        "fs",
        "segment_start_s",
        "segment_end_s",
        "segment_duration_s",
        "segment_step_s",
        "signal_centering",
        "fft_window",
        "frequency_selection_modes",
        "frequency_selection_config",
        "split_strategy",
        "train_test_ratio",
        "train_side",
        "half_duration_s",
        "gap_s",
        "test_step_s",
        "manual_dataset_variant_tag",
    },
    "rbd": {
        "beam_selection",
        "frequency_estimation",
        "use_plane_wave",
        "normalize_spectrum",
        "angle_min_deg",
        "angle_max_deg",
        "num_angles",
        "multipath_options",
    },
    "scm": {
        "num_snapshots_per_segment",
        "snapshot_overlap_count",
        "norm_floor",
    },
    "training": {
        "epochs",
        "batch_size",
        "predict_batch_size",
        "lr",
        "weight_decay",
        "base_channels",
        "dropout",
        "loss_space",
        "huber_beta",
        "normalize_input",
        "val_split_mode",
        "val_fraction",
        "val_gap_s",
        "num_workers",
    },
    "grnn": {
        "cv_folds",
        "spread",
        "sigma_candidates",
        "standardize_input",
        "per_sample_channel_norm",
        "batch_size",
        "predict_batch_size",
        "max_reference_samples",
        "max_validation_samples",
        "max_predict_samples",
    },
}

OPTIONAL_FIELDS = {
    "dataset": {"supplemental_features"},
    "training": {
        "train_subsample_stride",
        "optimizer",
        "lr_schedule",
        "grad_clip_max_norm",
        "mtcl_lambda_cl",
        "conformer_striation_branch",
        "conformer_contrast_calibration",
        "conformer_hybrid_readout",
        "proto_bc_backbone",
        "proto_filter_mix",
        "proto_rnc_loss",
        "proto_local_residual",
        "cproto_striation_branch",
        "cproto_contrast_calibration",
        "cproto_memory_rnc",
        "cproto_multiscale_tangent",
        "bproto_radial_clean",
        "bproto_striation_product",
        "bproto_hybrid_ld_readout",
        "bproto_batch_renorm",
    },
    "grnn": {"reference_subsample_stride", "val_split_mode", "val_fraction", "val_gap_s"},
}

MFP_DEFAULTS = {
    "env_file": "simulation/kraken/input_kraken.env",
    "range_min_km": 0.50,
    "range_max_km": 2.50,
    "range_step_km": 0.005,
    "depth_min_m": 4.0,
    "depth_max_m": 100.0,
    "depth_step_m": 2.0,
    "lfd_max_delta_freq_hz": 25.0,
    "lfd_integration_max_cell_m": 2.0,
    "lfd_integration_rtol": 1e-5,
    "lfd_integration_max_refinements": 6,
    "points_per_wavelength": 20.0,
    "batch_size": 64,
}


def mfp_config(config: dict) -> dict:
    return {**MFP_DEFAULTS, **config.get("mfp", {})}


def train_subsample_stride(config: dict) -> int:
    return int(config["training"].get("train_subsample_stride", 1))


def grnn_reference_subsample_stride(config: dict) -> int:
    return int(config["grnn"].get("reference_subsample_stride", 1))


def subsampled_endpoint_count(total_samples: int, stride: int) -> int:
    if type(total_samples) is not int or total_samples < 0:
        raise ValueError("total_samples must be a nonnegative integer")
    if type(stride) is not int or stride < 1:
        raise ValueError("stride must be a positive integer")
    if total_samples == 0 or stride == 1:
        return total_samples
    stepped = (total_samples - 1) // stride + 1
    return stepped + (1 if (total_samples - 1) % stride != 0 else 0)


def positive(value: object, name: str, *, integer: bool = False, zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < 0 or (value == 0 and not zero):
        raise ValueError(f"{name} must be {'nonnegative' if zero else 'positive'}")


def validate_config(config: dict) -> dict:
    if not isinstance(config, dict):
        raise ValueError("Configuration must contain schema_version and exactly the documented tables")
    expected_top = {"schema_version", *FIELDS} | ({"mfp"} if "mfp" in config else set())
    if set(config) != expected_top:
        raise ValueError("Configuration must contain schema_version and exactly the documented tables")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    for table, fields in FIELDS.items():
        optional = OPTIONAL_FIELDS.get(table, set())
        if not isinstance(config[table], dict) or not (fields <= set(config[table]) <= fields | optional):
            raise ValueError(f"[{table}] fields must be {sorted(fields)} (optional: {sorted(optional)})")

    exp = config["experiment"]
    methods = exp["methods"]
    if (
        not isinstance(methods, list)
        or not methods
        or any(not isinstance(m, str) or m not in METHODS for m in methods)
        or len(set(methods)) != len(methods)
    ):
        raise ValueError(f"experiment.methods must be a nonempty list of unique values from {METHODS}")
    networks = exp["networks"]
    if (
        not isinstance(networks, list)
        or not networks
        or any(not isinstance(n, str) or n not in ARCHITECTURES for n in networks)
        or len(set(networks)) != len(networks)
    ):
        raise ValueError(f"experiment.networks must be a nonempty list of unique values from {ARCHITECTURES}")

    remote = config["remote"]
    if not isinstance(remote["host"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", remote["host"]):
        raise ValueError("remote.host must be an SSH alias or user@host")
    for key in ("repository", "workspace", "base_python", "uv"):
        value = remote[key]
        if not isinstance(value, str) or not re.fullmatch(r"/[A-Za-z0-9_./-]+", value) or ".." in PurePosixPath(value).parts:
            raise ValueError(f"remote.{key} must be a simple absolute POSIX path")
    repo, work = PurePosixPath(remote["repository"]), PurePosixPath(remote["workspace"])
    if work == PurePosixPath("/") or work == repo or work in repo.parents or repo in work.parents:
        raise ValueError("remote.workspace must be separate from the repository")

    v = config["validation"]
    if not isinstance(v["device"], str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", v["device"]):
        raise ValueError("validation.device must be cpu, cuda, or cuda:N")
    for key in ("seed", "threads", "quick_timeout_s", "generation_timeout_s", "training_timeout_s"):
        positive(v[key], f"validation.{key}", integer=True, zero=key == "seed")
    if v["seed"] > 2**32 - 1:
        raise ValueError("validation.seed must be between 0 and 4294967295")

    d = config["dataset"]
    if "ACA_Author" in networks and "aca_author" not in d.get("supplemental_features", []):
        raise ValueError("ACA_Author requires dataset.supplemental_features containing aca_author")
    if not isinstance(d["frequency_selection_modes"], list):
        raise ValueError("dataset.frequency_selection_modes must be a list")
    freq_cfg = d["frequency_selection_config"]
    if not isinstance(freq_cfg, dict) or set(freq_cfg) != set(FREQUENCY_KEYS):
        raise ValueError(f"[dataset.frequency_selection_config] fields must be exactly {sorted(FREQUENCY_KEYS)}")

    r = config["rbd"]
    mp_cfg = r["multipath_options"]
    if not isinstance(mp_cfg, dict) or set(mp_cfg) != set(MULTIPATH_DEFAULTS):
        raise ValueError(f"[rbd.multipath_options] fields must be exactly {sorted(MULTIPATH_DEFAULTS)}")

    s = config["scm"]
    validate_generation_tables(
        copy.deepcopy(d),
        copy.deepcopy(r),
        copy.deepcopy(s),
        methods=tuple(methods),
    )

    t = config["training"]
    if t.get("optimizer", "adamw") not in ("adamw", "adam"):
        raise ValueError("training.optimizer must be adamw or adam")
    if t.get("lr_schedule", "cosine") not in ("cosine", "constant"):
        raise ValueError("training.lr_schedule must be cosine or constant")
    positive(t.get("grad_clip_max_norm", 5.0), "training.grad_clip_max_norm", zero=True)
    for key in ("epochs", "batch_size", "predict_batch_size", "base_channels"):
        positive(t[key], f"training.{key}", integer=True)
    positive(t["num_workers"], "training.num_workers", integer=True, zero=True)
    positive(t["lr"], "training.lr")
    for key in ("weight_decay", "dropout", "huber_beta", "val_gap_s"):
        positive(t[key], f"training.{key}", zero=True)
    if t["dropout"] >= 1:
        raise ValueError("training.dropout must be < 1")
    positive(t["val_fraction"], "training.val_fraction")
    if t["val_fraction"] >= 1:
        raise ValueError("training.val_fraction must be < 1")
    if not isinstance(t["loss_space"], str) or t["loss_space"] not in {"km", "normalized"}:
        raise ValueError("Invalid training.loss_space")
    if not isinstance(t["normalize_input"], bool):
        raise ValueError("training.normalize_input must be boolean")
    if not isinstance(t["val_split_mode"], str) or t["val_split_mode"] not in {"random", "blocked", "periodic_blocked"}:
        raise ValueError("Invalid training.val_split_mode")
    if "train_subsample_stride" in t:
        positive(t["train_subsample_stride"], "training.train_subsample_stride", integer=True)
    if "mtcl_lambda_cl" in t:
        positive(t["mtcl_lambda_cl"], "training.mtcl_lambda_cl", zero=True)
    for key in (
        "conformer_striation_branch",
        "conformer_contrast_calibration",
        "conformer_hybrid_readout",
        "proto_bc_backbone",
        "proto_filter_mix",
        "proto_rnc_loss",
        "proto_local_residual",
        "cproto_striation_branch",
        "cproto_contrast_calibration",
        "cproto_memory_rnc",
        "cproto_multiscale_tangent",
        "bproto_radial_clean",
        "bproto_striation_product",
        "bproto_hybrid_ld_readout",
        "bproto_batch_renorm",
    ):
        if key in t and not isinstance(t[key], bool):
            raise ValueError(f"training.{key} must be boolean")

    g = config["grnn"]
    positive(g["cv_folds"], "grnn.cv_folds", integer=True, zero=True)
    if g["cv_folds"] == 1:
        raise ValueError("grnn.cv_folds must be 0 or >= 2")
    positive(g["spread"], "grnn.spread")
    if not isinstance(g["sigma_candidates"], list):
        raise ValueError("grnn.sigma_candidates must be a list")
    if g["cv_folds"] >= 2 and not g["sigma_candidates"]:
        raise ValueError("grnn.sigma_candidates must be a nonempty list when cv_folds >= 2")
    for value in g["sigma_candidates"]:
        positive(value, "grnn.sigma_candidates")
    for key in ("standardize_input", "per_sample_channel_norm"):
        if not isinstance(g[key], bool):
            raise ValueError(f"grnn.{key} must be boolean")
    for key in ("batch_size", "predict_batch_size"):
        positive(g[key], f"grnn.{key}", integer=True)
    for key in ("max_reference_samples", "max_validation_samples", "max_predict_samples"):
        positive(g[key], f"grnn.{key}", integer=True, zero=True)
    if "reference_subsample_stride" in g:
        positive(g["reference_subsample_stride"], "grnn.reference_subsample_stride", integer=True)
    if g.get("val_split_mode", "legacy") not in {"legacy", "periodic_blocked"}:
        raise ValueError("grnn.val_split_mode must be legacy or periodic_blocked")
    positive(g.get("val_fraction", 0.2), "grnn.val_fraction")
    if g.get("val_fraction", 0.2) >= 1:
        raise ValueError("grnn.val_fraction must be < 1")
    positive(g.get("val_gap_s", 0.0), "grnn.val_gap_s", zero=True)
    if g.get("val_split_mode") == "periodic_blocked":
        if g["max_reference_samples"] or g["max_validation_samples"]:
            raise ValueError("GRNN periodic holdout requires uncapped reference/validation data")
        if not g["sigma_candidates"]:
            raise ValueError("GRNN periodic holdout requires explicit sigma_candidates")

    if "mfp" in config:
        raw_m = config["mfp"]
        if not isinstance(raw_m, dict) or not set(raw_m).issubset(set(MFP_DEFAULTS)):
            raise ValueError(f"[mfp] fields must be a subset of {sorted(MFP_DEFAULTS)}")
        m = mfp_config(config)
        env_rel = m["env_file"]
        if (
            not isinstance(env_rel, str)
            or not env_rel
            or PurePosixPath(env_rel).is_absolute()
            or ".." in PurePosixPath(env_rel).parts
            or not re.fullmatch(r"[A-Za-z0-9_./-]+", env_rel)
        ):
            raise ValueError("mfp.env_file must be a clean relative POSIX path")
        for key in (
            "range_min_km",
            "range_max_km",
            "range_step_km",
            "depth_min_m",
            "depth_max_m",
            "depth_step_m",
            "lfd_max_delta_freq_hz",
            "lfd_integration_max_cell_m",
            "lfd_integration_rtol",
            "points_per_wavelength",
        ):
            positive(m[key], f"mfp.{key}")
        if m["range_max_km"] < m["range_min_km"]:
            raise ValueError("mfp.range_max_km must be >= mfp.range_min_km")
        if m["depth_max_m"] < m["depth_min_m"]:
            raise ValueError("mfp.depth_max_m must be >= mfp.depth_min_m")
        if m["points_per_wavelength"] < 8.0:
            raise ValueError("mfp.points_per_wavelength must be >= 8.0")
        if m["lfd_integration_rtol"] >= 1.0:
            raise ValueError("mfp.lfd_integration_rtol must be < 1.0")
        positive(m["lfd_integration_max_refinements"], "mfp.lfd_integration_max_refinements", integer=True)
        if not 2 <= m["lfd_integration_max_refinements"] <= 8:
            raise ValueError("mfp.lfd_integration_max_refinements must be between 2 and 8")
        positive(m["batch_size"], "mfp.batch_size", integer=True)
    return config


def generation_methods(config: dict, plan: list[dict]) -> list[str]:
    planned = [m for m in METHODS if any(job["method"] == m for job in plan)]
    return planned if planned else list(config["experiment"]["methods"])


def generation_payload(
    config: dict,
    result_path: str = "outputs/validation/generation_result.json",
    *,
    methods: list[str] | tuple[str, ...] | None = None,
) -> dict:
    effective_methods = config["experiment"]["methods"] if methods is None else methods
    return normalize_config(
        {
            "schema_version": 1,
            "dataset": copy.deepcopy(config["dataset"]),
            "rbd": copy.deepcopy(config["rbd"]),
            "scm": copy.deepcopy(config["scm"]),
            "result_path": result_path,
        },
        methods=effective_methods,
    )


def load_config(path: Path) -> dict:
    with path.open("rb") as handle:
        return validate_config(tomllib.load(handle))
