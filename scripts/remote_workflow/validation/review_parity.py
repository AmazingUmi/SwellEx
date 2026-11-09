"""Read-only CPU audit of frozen review datasets and historical split identities.

Run with haiqin's frozen environment Python, outside all frozen source trees.
Outputs contain per-array C-order byte hashes plus exact array comparisons;
HDF5 container bytes may differ because supplemental features were added.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import torch


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def index_evidence(values) -> dict:
    values = [int(value) for value in values]
    payload = json.dumps(values, separators=(",", ":")).encode()
    return {"count": len(values), "sha256_json_indices": hashlib.sha256(payload).hexdigest(),
            "indices": values}


def compare_array(left, right, chunk_rows: int) -> dict:
    same_shape = left.shape == right.shape
    same_dtype = left.dtype == right.dtype
    before, after = hashlib.sha256(), hashlib.sha256()
    equal = same_shape and same_dtype
    equal_nan = same_shape and same_dtype
    first_unequal = None
    for dataset, digest in ((left, before), (right, after)):
        count = dataset.shape[0] if dataset.ndim else 1
        for start in range(0, count, chunk_rows):
            selection = slice(start, start + chunk_rows) if dataset.ndim else ()
            digest.update(np.ascontiguousarray(dataset[selection]).tobytes(order="C"))
    if same_shape:
        count = left.shape[0] if left.ndim else 1
        for start in range(0, count, chunk_rows):
            selection = slice(start, start + chunk_rows) if left.ndim else ()
            a, b = left[selection], right[selection]
            if not np.array_equal(a, b):
                equal = False
            if not np.array_equal(a, b, equal_nan=True):
                equal_nan = False
                if first_unequal is None:
                    first_unequal = start
    return {"old_shape": list(left.shape), "new_shape": list(right.shape),
            "old_dtype": str(left.dtype), "new_dtype": str(right.dtype),
            "old_sha256_c_order_bytes": before.hexdigest(),
            "new_sha256_c_order_bytes": after.hexdigest(), "array_equal": equal,
            "array_equal_equal_nan": equal_nan,
            "byte_hash_equal": before.digest() == after.digest(),
            "first_unequal_chunk_row": first_unequal}


def h5_files(project: Path, method: str) -> dict[str, Path]:
    found = {}
    for split in ("train", "test"):
        candidates = sorted((project / "outputs/Datasets").rglob(f"*_{split}.h5"))
        candidates = [path for path in candidates if path.name.startswith(method + "_")]
        if len(candidates) != 1:
            raise ValueError(f"Expected one {method} {split} HDF5 under {project}, found {candidates}")
        found[split] = candidates[0]
    return found


def load_split_helper(project: Path, name: str):
    path = project / "scripts/network_training/common/h5_utils.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.periodic_blocked_split_indices, {"path": str(path), "sha256": sha_file(path)}


def load_subsample_helper(project: Path, dataset_bundle_class):
    """Execute only the frozen subsample function with unchanged bundle bindings."""
    path = project / "scripts/network_training/neural/training.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == "subsample_train_bundle")
    namespace = {"DatasetBundle": dataset_bundle_class, "torch": torch,
                 "Subset": torch.utils.data.Subset}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[node.name], {"path": str(path), "sha256": sha_file(path),
                                  "function_ast_sha256": hashlib.sha256(ast.dump(node).encode()).hexdigest()}


def expected_models(item: dict, new_run: Path, method: str) -> tuple[set[str], str]:
    if "expected_model_names" in item:
        expected = set(item["expected_model_names"])
        if not expected or any(not isinstance(name, str) or not name for name in expected):
            raise ValueError("expected_model_names must contain at least one model name")
        return expected, "explicit_plan"
    report = json.loads((new_run / "report.json").read_text())
    plan = report.get("model_plan")
    if not isinstance(plan, list):
        raise ValueError("New run model_plan missing; provide expected_model_names explicitly")
    expected = {entry["model"] for entry in plan if entry["method"] == method
                and entry["architecture"] not in {"LFDMFP", "Bartlett_MFP"}}
    if not expected:
        raise ValueError(f"No neural/GRNN model plan entries for {method}")
    return expected, "new_run_report.model_plan_excluding_mfp"


def audit_pair(item: dict, workspace: Path, chunk_rows: int, require_complete: bool) -> dict:
    method = item.get("method", "SCM")
    if method not in {"RBD", "SCM"}:
        raise ValueError(f"Unsupported physical method: {method}")
    old_run = workspace / "runs" / item["old_run_id"]
    new_run = workspace / "runs" / item["new_run_id"]
    old_project, new_project = old_run / "project", new_run / "project"
    old_files, new_files = h5_files(old_project, method), h5_files(new_project, method)
    old_request = json.loads((old_run / "request.json").read_text())
    new_request = json.loads((new_run / "request.json").read_text())
    config = new_request["config"]["training"]
    old_config = old_request["config"]["training"]
    result = {"protocol": item["protocol"], "method": method, "old_run_id": item["old_run_id"],
              "new_run_id": item["new_run_id"], "hdf5": {}, "checks": {},
              "normalization": {"old": old_config["normalize_input"], "new": config["normalize_input"]}}
    for label, request in (("old", old_request), ("new", new_request)):
        methods = request.get("selection", {}).get("methods", request["config"]["experiment"]["methods"])
        if method not in methods:
            raise ValueError(f"{label} run does not contain requested physical method {method}: {methods}")
    for split in ("train", "test"):
        details = {"old_path": str(old_files[split]), "new_path": str(new_files[split]),
                   "old_resolved_path": str(old_files[split].resolve()),
                   "new_resolved_path": str(new_files[split].resolve()), "arrays": {}}
        with h5py.File(old_files[split], "r") as old, h5py.File(new_files[split], "r") as new:
            names = []
            old.visititems(lambda name, value: names.append(name) if isinstance(value, h5py.Dataset) else None)
            for name in names:
                if name not in new:
                    details["arrays"]["/" + name] = {"array_equal": False, "missing_new": True}
                else:
                    details["arrays"]["/" + name] = compare_array(old[name], new[name], chunk_rows)
            details["all_old_arrays_equal"] = all(v.get("array_equal_equal_nan", False) and v.get("byte_hash_equal", False)
                                                       for v in details["arrays"].values())
            details["old_dataset_count"] = len(names)
            details["new_supplemental_groups"] = [name for name in new if name not in old]
        result["hdf5"][split] = details

    old_helper, old_code = load_split_helper(old_project, "review_parity_old_h5")
    new_helper, new_code = load_split_helper(new_project, "review_parity_new_h5")
    result["split_sources"] = {"old": old_code, "new": new_code}
    with h5py.File(old_files["train"], "r") as old, h5py.File(new_files["train"], "r") as new:
        y = np.asarray(new["y_range_km"]).reshape(-1)
        valid = np.isfinite(y) & np.asarray(new["valid_sample"]).reshape(-1).astype(bool)
        centers = np.asarray(new["time/window_center_s"]).reshape(-1)[valid].tolist()
        starts = np.asarray(new["time/window_start_s"]).reshape(-1)[valid].tolist()
        stops = np.asarray(new["time/window_stop_s"]).reshape(-1)[valid].tolist()
        old_y = np.asarray(old["y_range_km"]).reshape(-1)
        old_valid = np.isfinite(old_y) & np.asarray(old["valid_sample"]).reshape(-1).astype(bool)
        old_centers = np.asarray(old["time/window_center_s"]).reshape(-1)[old_valid].tolist()
    historic = old_helper(old_centers, old_config["val_fraction"], old_config["val_gap_s"])
    current = new_helper(centers, config["val_fraction"], config["val_gap_s"],
                         window_start_s=starts, window_stop_s=stops)
    result["historical_split"] = {"train": index_evidence(historic[0]), "val": index_evidence(historic[1])}
    result["current_split"] = {"train": index_evidence(current[0]), "val": index_evidence(current[1])}
    result["checks"]["historical_helper_equals_current"] = historic == current
    result["checks"]["expected_counts"] = [len(v) for v in current] == item["expected_counts"]
    result["checks"]["center_gap_parameters_equal"] = (
        config["val_fraction"] == old_config["val_fraction"]
        and config["val_gap_s"] == old_config["val_gap_s"])
    result["checks"]["physical_support_disjoint"] = all(
        stops[i] <= starts[j] or stops[j] <= starts[i] for i in current[0] for j in current[1])

    old_checkpoints = sorted((old_project / f"outputs/networks_results/{method}").rglob("*_best_*.pt"))
    if len(old_checkpoints) > 1:
        raise ValueError(f"Expected one historical neural best checkpoint: {old_checkpoints}")
    if old_checkpoints:
        old_artifact = torch.load(old_checkpoints[0], map_location="cpu", weights_only=True)
        if old_artifact["method"] != method:
            raise ValueError("Historical checkpoint method disagrees with plan")
        saved_old = old_artifact["train_indices"], old_artifact["val_indices"]
        result["historical_checkpoint"] = {"status": "AVAILABLE", "path": str(old_checkpoints[0]),
                                            "sha256": sha_file(old_checkpoints[0]),
                                            "train": index_evidence(saved_old[0]), "val": index_evidence(saved_old[1])}
        result["checks"]["historical_checkpoint_equals_helper"] = saved_old == historic
    elif item.get("allow_missing_historical_neural_checkpoint", False):
        result["historical_checkpoint"] = {
            "status": "NOT_AVAILABLE",
            "reason": "Archived RBD reverse run contains GRNN only, not a neural checkpoint",
            "historical_grnn_protocol": "legacy_full_training_reference_not_periodic_holdout",
            "comparison_basis": "Frozen historical neural split helper applied to actual historical training HDF5",
        }
    else:
        raise ValueError("Historical neural checkpoint missing without explicit plan disclosure")

    # Import the current frozen runtime only after the independent old/new helper
    # comparison; no training/prediction or CUDA operation occurs in this audit.
    previous_scripts = [name for name in sys.modules if name == "scripts" or name.startswith("scripts.")]
    for name in previous_scripts:
        del sys.modules[name]
    sys.path.insert(0, str(new_project))
    try:
        from scripts.network_training.neural.data import DATASET_CLASSES, DatasetBundle, periodic_blocked_split_bundle
        from scripts.network_training.grnn.data import load_grnn_features, temporal_split_grnn_bundle
        neural = periodic_blocked_split_bundle(
            DATASET_CLASSES[method], [new_files["train"]], normalize_input=False,
            val_fraction=config["val_fraction"], val_gap_s=config["val_gap_s"], split_mode="review_parity")
        try:
            neural_indices = neural.train_idx, neural.val_idx
            result["checks"]["current_neural_bundle_equals_historical"] = neural_indices == historic
            old_neural = periodic_blocked_split_bundle(
                DATASET_CLASSES[method], [old_files["train"]], normalize_input=False,
                val_fraction=old_config["val_fraction"], val_gap_s=old_config["val_gap_s"],
                split_mode="review_parity_historical_input")
            try:
                historical_subsample_project = workspace / "runs" / item["historical_subsample_source_run_id"] / "project"
                old_subsample, old_subsample_code = load_subsample_helper(historical_subsample_project, DatasetBundle)
                new_subsample, new_subsample_code = load_subsample_helper(new_project, DatasetBundle)
                result["small_sample_rule_parity"] = {
                    "scope": "Existing input and stride rule compatibility only; no Topic03 training, prediction or metrics rerun",
                    "old_function_source": old_subsample_code, "new_function_source": new_subsample_code,
                    "historical_subsample_source_run_id": item["historical_subsample_source_run_id"],
                    "bundle_binding": "Frozen function AST executed with the unchanged DatasetBundle field contract",
                    "strides": {},
                }
                for stride in (1, 2, 4, 8):
                    old_subset, new_subset = old_subsample(old_neural, stride), new_subsample(neural, stride)
                    match = (old_subset.train_idx == new_subset.train_idx
                             and old_subset.val_idx == new_subset.val_idx == historic[1])
                    result["small_sample_rule_parity"]["strides"][str(stride)] = {
                        "old_train": index_evidence(old_subset.train_idx),
                        "new_train": index_evidence(new_subset.train_idx),
                        "validation_unchanged": old_subset.val_idx == new_subset.val_idx == historic[1],
                        "indices_equal": match,
                    }
                    result["checks"][f"old_new_stride_{stride}_indices_equal"] = match
            finally:
                old_neural.dataset.close()
        finally:
            neural.dataset.close()
        grnn_config = new_request["config"]["grnn"]
        full = load_grnn_features([new_files["train"]], method=method)
        reference, validation = temporal_split_grnn_bundle(
            full, val_fraction=grnn_config["val_fraction"], val_gap_s=grnn_config["val_gap_s"])
        result["checks"]["current_grnn_bundle_equals_historical"] = (
            reference.sample_indices, validation.sample_indices) == historic
        result["grnn_split"] = {"train": index_evidence(reference.sample_indices),
                                  "val": index_evidence(validation.sample_indices)}
        del full, reference, validation
    finally:
        sys.path.pop(0)

    expected, expected_source = expected_models(item, new_run, method)
    result["expected_model_names"] = sorted(expected)
    result["expected_model_names_source"] = expected_source
    result["new_saved_artifacts"] = []
    for path in sorted((new_project / f"outputs/networks_results/{method}").rglob("*_summary_*.json")):
        model_name = path.parent.parent.name
        if model_name not in expected:
            continue
        summary = json.loads(path.read_text())
        artifact_path = summary.get("best_checkpoint_path", summary.get("reference_path"))
        if artifact_path is None:
            continue
        artifact_path = Path(artifact_path)
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
        if artifact.get("input_signature", {}).get("method") != method:
            raise ValueError(f"Saved artifact physical method mismatch: {artifact_path}")
        indices = artifact["train_indices"], artifact["val_indices"]
        evidence = {"summary_path": str(path), "artifact_path": str(artifact_path),
                    "artifact_sha256": sha_file(artifact_path),
                    "train": index_evidence(indices[0]), "val": index_evidence(indices[1]),
                    "indices_equal_historical_neural": indices == historic,
                    "summary_indices_equal_artifact": (
                        summary.get("train_indices"), summary.get("val_indices")) == indices}
        result["new_saved_artifacts"].append(evidence)
        result["checks"]["saved_indices_" + path.parent.parent.name] = (
            evidence["indices_equal_historical_neural"] and evidence["summary_indices_equal_artifact"])
    result["new_completed_model_names"] = [Path(v["summary_path"]).parent.parent.name
                                           for v in result["new_saved_artifacts"]]
    result["pending_model_artifacts"] = sorted(expected - set(result["new_completed_model_names"]))
    result["saved_artifact_coverage"] = "PARTIAL" if result["pending_model_artifacts"] else "COMPLETE"
    if require_complete:
        result["checks"]["required_saved_artifact_coverage_complete"] = not result["pending_model_artifacts"]
    result["status"] = "PASS" if (all(result["checks"].values()) and all(
        item["all_old_arrays_equal"] for item in result["hdf5"].values())) else "FAIL"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=Path("/mnt/SDD/project/SwellEx_validation"))
    parser.add_argument("--protocol", nargs="+", default=None)
    parser.add_argument("--new-run", action="append", default=[], metavar="Q1=RUN_ID")
    parser.add_argument("--chunk-rows", type=int, default=16)
    parser.add_argument("--require-complete", action="store_true",
                        help="Fail unless every expected neural/GRNN saved artifact is audited.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite existing audit evidence: {args.output}")
    torch.set_num_threads(1)
    if args.chunk_rows < 1:
        parser.error("--chunk-rows must be positive")
    overrides = dict(value.split("=", 1) for value in args.new_run)
    plan = json.loads(args.plan.read_text())
    items = plan["pairs"]
    if args.protocol is not None:
        known = {item["protocol"] for item in items}
        if not set(args.protocol).issubset(known):
            parser.error(f"Unknown protocol(s): {sorted(set(args.protocol) - known)}")
    results = []
    for item in items:
        if args.protocol is not None and item["protocol"] not in args.protocol:
            continue
        item["new_run_id"] = overrides.get(item["protocol"], item.get("new_run_id"))
        item.setdefault("historical_subsample_source_run_id", plan.get("historical_subsample_source_run_id"))
        if item["new_run_id"] is None:
            results.append({**item, "status": "FAIL" if args.require_complete else "PENDING",
                            "reason": "New run has not been dispatched"})
            continue
        try:
            result = audit_pair(item, args.workspace, args.chunk_rows, args.require_complete)
        except Exception as exc:
            result = {**item, "status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
        results.append(result)
        print(item["protocol"], result["status"], flush=True)
    report = {"schema_version": 2, "purpose": "shared_X_temporal_split_and_subsample_rule_parity_only_not_topic03_metrics_rerun",
              "created_at": datetime.now(timezone.utc).isoformat(), "host": os.uname().nodename,
              "python": sys.executable, "script_path": str(Path(__file__).resolve()),
              "script_sha256": sha_file(Path(__file__)), "plan_sha256": sha_file(args.plan),
              "cpu_policy": "CPU tensors and checkpoint map_location=cpu; no CUDA operations or environment mutation",
              "cuda_visible_devices_inherited": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "require_complete": args.require_complete, "chunk_rows": args.chunk_rows,
              "numpy": np.__version__, "h5py": h5py.__version__, "torch": torch.__version__,
              "results": results}
    report["status"] = ("FAIL" if any(v["status"] == "FAIL" for v in results)
                         else "PENDING" if any(v["status"] == "PENDING" for v in results) else "PASS")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "output": str(args.output)}), flush=True)
    return int(report["status"] == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
