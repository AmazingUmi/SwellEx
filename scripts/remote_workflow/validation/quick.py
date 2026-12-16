"""Remote Python, loader, model, and numerical contract checks."""
from __future__ import annotations
import ast
import importlib
import os
from pathlib import Path
import sys
import tempfile
from scripts.data_processing.dataset_validation import validator_controls_check
from scripts.data_processing.fixtures import write_fixture
from scripts.data_processing.reporting import require
from scripts.network_training.common.paths import PROJECT_ROOT as ROOT
from scripts.remote_workflow.processes import run_process
from scripts.remote_workflow.model_plan import (
    METHODS,
    architecture_family,
    entry_script,
    resolve_selection,
)

NETWORK_TRAINING = "scripts.network_training"


def data_module():
    return importlib.import_module(f"{NETWORK_TRAINING}.neural.data")


def model_module():
    return importlib.import_module(f"{NETWORK_TRAINING}.neural.model")


def grnn_module(name):
    return importlib.import_module(f"{NETWORK_TRAINING}.grnn.{name}")


def mfp_module(name):
    return importlib.import_module(f"{NETWORK_TRAINING}.mfp.{name}")


def _python_sources(root):
    return sorted(p for p in root.rglob("*.py")
                  if "matlab_reference" not in p.parts and "__pycache__" not in p.parts and not p.name.startswith("._"))


def syntax_check():
    paths = _python_sources(ROOT / "scripts")
    failures = []
    for path in paths:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeError) as exc:
            failures.append(f"{path}: {exc}")
    require(not failures, "\n".join(failures))
    return {"files": len(paths)}


def imports_check():
    names = [
        "scripts.data_processing.generation_config",
        "scripts.remote_workflow.config",
        "scripts.remote_workflow.metrics_contract",
    ]
    for package in ("common", "neural", "grnn", "mfp"):
        for path in _python_sources(ROOT / "scripts" / "network_training" / package):
            if "tests" in path.parts:
                continue
            parts = path.relative_to(ROOT).with_suffix("").parts
            names.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    failures = []
    for name in sorted(set(names)):
        try:
            importlib.import_module(name)
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
    require(not failures, "\n".join(failures))
    return {"modules": len(set(names))}


def cli_check(method, *, grnn=False, mfp=False):
    if mfp:
        selection = resolve_selection(method, "Bartlett_MFP")
        commands = ([], ["build"], ["predict"])
        parser_module = mfp_module("cli")
    elif grnn:
        selection = resolve_selection(method, "GRNN")
        commands = ([], ["build"], ["predict"])
        parser_module = grnn_module("cli")
    else:
        selection = resolve_selection(method, "complex_CNN")
        commands = ([], ["train"], ["predict"])
        parser_module = importlib.import_module(f"{NETWORK_TRAINING}.neural.cli")
    entry = ROOT / entry_script(selection)
    results = []
    for command in commands:
        proc = run_process([sys.executable, str(entry), *command, "--help"], cwd=ROOT,
                              text=True, capture_output=True, timeout=90)
        require(proc.returncode == 0 and "usage:" in proc.stdout.lower(),
                f"{entry} {' '.join(command)} --help: exit={proc.returncode}\n{proc.stdout}\n{proc.stderr}")
        results.append({"arguments": [*command, "--help"], "exit_code": proc.returncode})
    parser = parser_module.build_parser()
    if mfp:
        for command, processor in (("build", "bartlett"), ("predict", "lfdmfp")):
            parsed = parser.parse_args([command, "--method", method, "--processor", processor, "--data", "fixture"])
            parser_module.validate_arguments(parsed, parser)
            require(parsed.method == method and parsed.output_dir.name == method, "MFP CLI lost explicit feature method")
    elif not grnn:
        models = model_module().models_for(method)
        parsed = parser.parse_args(["train", "--method", method, "--model", models[0], "--data", "fixture"])
        require(parsed.method == method and parsed.output_dir.name == method, "neural CLI lost explicit feature method")
    else:
        for command in ("build", "predict"):
            parsed = parser.parse_args([command, "--method", method, "--data", "fixture"])
            parser_module.validate_arguments(parsed, parser)
            require(parsed.method == method, "GRNN CLI lost explicit feature method")
    return {"method": method, "commands": results}


def device_check(device):
    import torch
    chosen = torch.device(device)
    if chosen.type == "cuda":
        require(torch.cuda.is_available(), "CUDA requested but unavailable; no CPU fallback")
    tensor = torch.ones(1, device=chosen)
    require(tensor.device.type == chosen.type, f"device mismatch: {tensor.device}")
    return {"requested": device, "actual": str(tensor.device), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(chosen) if chosen.type == "cuda" else None,
            "cpu_threads": torch.get_num_threads()}


def threads_check():
    import torch
    threads = max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    torch.set_num_threads(threads)
    return {"cpu_threads": torch.get_num_threads()}


def package_tests_check(relative):
    directory = ROOT / relative
    require(directory.is_dir() and list(directory.glob("test*.py")), f"missing test files: {relative}")
    proc = run_process([sys.executable, "-m", "unittest", "discover", "-s", str(directory), "-p", "test*.py", "-v"],
                       cwd=ROOT, text=True, capture_output=True, timeout=240)
    require(proc.returncode == 0, f"{relative}: exit={proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    return {"exit_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}



def workflow_registry_check():
    from scripts.remote_workflow.model_plan import ARCHITECTURES
    from scripts.network_training.catalog import SCM_ONLY_MODELS

    neural = [name for name in ARCHITECTURES if architecture_family(name) == "neural"]
    non_neural = [name for name in ARCHITECTURES if architecture_family(name) != "neural"]
    selections = []
    for method in METHODS:
        registry = model_module().models_for(method)
        mapped = [resolve_selection(method, name) for name in neural
                  if method == "SCM" or name not in SCM_ONLY_MODELS]
        require({row["model"] for row in mapped} == set(registry),
                f"{method} public architecture mapping differs from its actual model registry")
        require(not any(name.endswith("_grnn_range") or "mfp" in name for name in registry),
                "GRNN and MFP must remain outside trainable registries")
        selections.extend(mapped)
    for arch in non_neural:
        selections.extend(resolve_selection(method, arch) for method in METHODS)
    return {"selections": selections, "count": len(selections)}


def visualization_tests_check():
    directory = ROOT / "scripts" / "remote_workflow" / "visualization" / "tests"
    require(directory.is_dir() and list(directory.glob("test*.py")), "visualization unittest files are missing")
    proc = run_process([sys.executable, "-m", "unittest", "discover", "-s", str(directory), "-p", "test*.py", "-v"],
                          cwd=ROOT, text=True, capture_output=True, timeout=180)
    require(proc.returncode == 0, f"visualization unittest exit={proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    return {"exit_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def model_check(method, name, device):
    import torch
    module = model_module()
    # Real registered classes and defaults, including full ResNet-50.
    height = {"RBD": 21, "SCM": 231}[method]
    shape = (2, height, 23)
    torch.manual_seed(2026)
    if name in {"niu_fnn_range", "scm_niu_fnn_range", "scm_aca_paper_range",
                "scm_aca_author_range", "scm_ld_paper_range", "scm_mtcl_paper_range",
                "audio_proto_kernel_net_range", "scm_audio_proto_kernel_net_range",
                "complex_conformer_proto_net_range", "scm_complex_conformer_proto_net_range",
                "complex_bridge_proto_net_range", "scm_complex_bridge_proto_net_range"}:
        return complete_objective_model_check(method, name, device, shape)
    config = module.build_model_config(name, shape, dropout=0.0)
    model = module.build_model(name, config).to(device)
    require(isinstance(model, module.MODEL_REGISTRY[name][1]), "registry did not construct its registered class")
    model.train()
    x = torch.randn(2, *shape, device=device, requires_grad=True)
    prediction = model(x)
    require(tuple(prediction.shape) == (2, 1), f"prediction shape {tuple(prediction.shape)}")
    require(bool(torch.isfinite(prediction).all()), "nonfinite predictions")
    loss = torch.nn.functional.mse_loss(prediction, torch.tensor([[0.4], [-0.6]], device=device))
    loss.backward()
    require(x.grad is not None and bool(torch.isfinite(x.grad).all()), "input gradients missing/nonfinite")
    has_aux = hasattr(model, "forward_with_aux") and hasattr(model, "auxiliary_loss")
    gradients = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad]
    require(gradients, "model has no trainable parameters")
    if not has_aux:
        require(all(g is not None and bool(torch.isfinite(g).all()) for _, g in gradients),
                "parameter gradients missing/nonfinite: " + ", ".join(n for n, g in gradients if g is None or not bool(torch.isfinite(g).all())))
    else:
        present = [(n, g) for n, g in gradients if g is not None]
        require(present and all(bool(torch.isfinite(g).all()) for _, g in present),
                "inference-branch gradients nonfinite")
    require(any(bool((g != 0).any()) for _, g in gradients if g is not None), "all parameter gradients zero")
    require(not any(k.startswith("_last") for k in model.__dict__), "model cached batch state on instance")
    if has_aux:
        model.zero_grad(set_to_none=True)
        x4 = torch.randn(4, *shape, device=device, requires_grad=True)
        pred_aux, aux = model.forward_with_aux(x4)
        require(tuple(pred_aux.shape) == (4, 1) and bool(torch.isfinite(pred_aux).all()), "invalid forward_with_aux output")
        require(isinstance(aux, dict), "forward_with_aux must return an aux dict")
        y4_norm = torch.tensor([[-0.9], [-0.2], [0.3], [1.1]], device=device)
        y4_km = torch.tensor([[0.9], [1.2], [1.5], [1.9]], device=device)
        aux_loss = model.auxiliary_loss(aux, y4_norm, y4_km)
        require(bool(torch.isfinite(aux_loss).all()), "nonfinite auxiliary_loss")
        total_loss = torch.nn.functional.mse_loss(pred_aux, y4_norm) + aux_loss
        total_loss.backward()
        require(x4.grad is not None and bool(torch.isfinite(x4.grad).all()), "aux input gradients missing/nonfinite")
        aux_gradients = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad]
        require(all(g is not None and bool(torch.isfinite(g).all()) for _, g in aux_gradients),
                "aux parameter gradients missing/nonfinite: " + ", ".join(n for n, g in aux_gradients if g is None or not bool(torch.isfinite(g).all())))
        require(not any(k.startswith("_last") for k in model.__dict__), "forward_with_aux cached batch state on instance")
    model.eval()
    with torch.no_grad():
        evaluated = model(x.detach())
    require(tuple(evaluated.shape) == (2, 1) and bool(torch.isfinite(evaluated).all()), "invalid eval predictions")
    details = {"class": f"{type(model).__module__}.{type(model).__name__}", "input_shape": list(x.shape),
               "output_shape": list(prediction.shape), "parameters": sum(p.numel() for p in model.parameters()),
               "loss": float(loss.detach()), "device": str(prediction.device)}
    del model, x, prediction, loss, evaluated, gradients
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return details



def complete_objective_model_check(method, name, device, shape):
    """Backpropagate the declared complete objective, including hard argmax heads."""
    import copy
    import torch
    module = model_module()
    config = module.build_model_config(name, shape)
    model = module.build_model(name, config).to(device)
    require(isinstance(model, module.MODEL_REGISTRY[name][1]), "incorrect registered class")
    model.train()
    # These are fitting labels only. No validation/test ranges initialize grids.
    y_km = torch.tensor([[0.9], [0.94], [1.5], [1.9]], device=device)
    sample_ids = torch.tensor([1, 3, 7, 11], device=device)
    if name == "scm_aca_author_range":
        y_km, sample_ids = y_km[:2], sample_ids[:2]
    mean, std = float(y_km.mean()), float(y_km.std(unbiased=False))
    model.configure_training(y_km, mean, std, train_indices=sample_ids)
    y_norm = (y_km - mean) / std
    if name == "scm_aca_paper_range":
        x = {"log_mel": torch.randn(4, 4, 64, 16, device=device, requires_grad=True),
             "gcc_phat": torch.randn(4, 6, 129, 16, device=device, requires_grad=True)}
        differentiable_inputs = list(x.values())
    elif name == "scm_aca_author_range":
        from scripts.data_processing.aca_author_contract import ACA_AUTHOR_SHAPES
        x = {key: torch.randn(len(y_km), *dims, device=device, requires_grad=True)
             for key, dims in ACA_AUTHOR_SHAPES.items()}
        differentiable_inputs = list(x.values())
    else:
        features = torch.randn(4, *shape, device=device, requires_grad=True)
        differentiable_inputs = [features]
        indexed_names = {
            "scm_ld_paper_range",
            "audio_proto_kernel_net_range",
            "scm_audio_proto_kernel_net_range",
            "complex_conformer_proto_net_range",
            "scm_complex_conformer_proto_net_range",
            "complex_bridge_proto_net_range",
            "scm_complex_bridge_proto_net_range",
        }
        x = {"features": features, "sample_id": sample_ids} if name in indexed_names else features
    prediction, aux = model.forward_with_aux(x)
    require(tuple(prediction.shape) == (len(y_km), 1) and bool(torch.isfinite(prediction).all()),
            "invalid complete-objective prediction")
    require(isinstance(aux, dict), "complete objective requires stateless auxiliary output")
    loss = model.compute_loss(aux, y_norm, y_km)
    require(loss.ndim == 0 and bool(torch.isfinite(loss)), "complete objective is nonfinite/nonscalar")
    loss.backward()
    require(all(v.grad is not None and bool(torch.isfinite(v.grad).all()) for v in differentiable_inputs),
            "complete-objective input gradients missing/nonfinite")
    gradients = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad]
    expected_missing = {"fc.weight", "fc.bias"} if name == "scm_aca_author_range" else set()
    missing = {n for n, g in gradients if g is None}
    nonfinite = [n for n, g in gradients if g is not None and not bool(torch.isfinite(g).all())]
    require(gradients and missing == expected_missing and not nonfinite,
            f"complete-objective gradient mismatch: missing={sorted(missing)}, "
            f"expected_missing={sorted(expected_missing)}, nonfinite={nonfinite}")
    require(any(bool((g != 0).any()) for _, g in gradients), "all complete-objective gradients zero")
    if hasattr(model, "on_epoch_end"):
        model.on_epoch_end()
    require(not any(k.startswith("_last") for k in vars(model)), "model cached batch state")
    model.eval()
    detach = lambda value: {k: v.detach() for k, v in value.items()} if isinstance(value, dict) else value.detach()
    with torch.no_grad():
        expected = model(detach(x))
    # A fresh model restores its physical grid and epoch state without seeing labels.
    restored = module.build_model(name, config).to(device)
    restored.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
    restored.eval()
    with torch.no_grad():
        actual = restored(detach(x))
    require(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5), "checkpoint model-state roundtrip changed predictions")
    details = {"class": f"{type(model).__module__}.{type(model).__name__}",
               "input_shapes": {k: list(v.shape) for k, v in x.items()} if isinstance(x, dict) else list(x.shape),
               "output_shape": list(prediction.shape), "parameters": sum(p.numel() for p in model.parameters()),
               "loss": float(loss.detach()), "device": str(prediction.device), "objective": "compute_loss",
               "unused_parameters": sorted(expected_missing)}
    del restored, model, x, prediction, loss, gradients, differentiable_inputs
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return details


def shared_check():
    import torch
    from scripts.network_training.common import h5_utils, paths
    from scripts.network_training.neural.training_utils import target_stats
    require(paths.PROJECT_ROOT == ROOT, "common project root points outside the checkout root")
    require(grnn_module("paths").default_output_dir("RBD") == ROOT / "outputs" / "networks_results" / "RBD",
            "GRNN output root points outside the checkout root")
    require(mfp_module("paths").default_output_dir("RBD") == ROOT / "outputs" / "networks_results" / "RBD",
            "MFP output root points outside the checkout root")
    for count in (2, 7, 41):
        train, val = h5_utils.split_indices(count, 0.25, 2026)
        require(not set(train) & set(val), f"split overlaps for n={count}")
        require(sorted(train + val) == list(range(count)), f"split loses samples for n={count}")
        require(train and val, f"empty split for n={count}")
        require((train, val) == h5_utils.split_indices(count, 0.25, 2026), "seed is not repeatable")
    for count, fraction in ((1, 0.25), (0, 0.25), (2, 0), (2, 1), (2, float("nan"))):
        try:
            h5_utils.split_indices(count, fraction, 2026)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid split accepted: n={count}, fraction={fraction}")
    require(h5_utils.split_indices(41, 0.25, 2026) != h5_utils.split_indices(41, 0.25, 2027), "seed does not affect split")
    blocked_times = [float(i) for i in range(10)]
    b_train, b_val = h5_utils.blocked_split_indices(blocked_times, 0.2, 2.0)
    require(not set(b_train) & set(b_val) and b_train and b_val, "blocked split overlap or empty")
    require(max(blocked_times[i] for i in b_train) + 2.0 <= min(blocked_times[i] for i in b_val) + 1e-9,
            "blocked split did not enforce temporal gap")
    pb_times = [float(i) for i in range(25)]
    pb_train, pb_val = h5_utils.periodic_blocked_split_indices(pb_times, 0.2, 2.0)
    require(not set(pb_train) & set(pb_val) and pb_train and pb_val, "periodic blocked split overlap or empty")
    require(0 in pb_train and 24 in pb_train, "periodic blocked split lost track endpoints")
    require(all(abs(pb_times[i] - pb_times[v]) >= 2.0 - 1e-9 for i in pb_train for v in pb_val),
            "periodic blocked split did not enforce bidirectional temporal gap")
    labels = type("Labels", (), {"labels": [2.0, 4.0, 7.0]})()
    require(torch.equal(h5_utils.subset_labels(labels, [2, 0]), torch.tensor([[7.0], [2.0]])), "subset labels/order mismatch")
    require(target_stats(torch.full((3, 1), 5.0)) == (5.0, 1.0), "constant target scale must remain usable")
    with tempfile.TemporaryDirectory(prefix="swellex-paths-") as tmp:
        directory = Path(tmp)
        a, b = directory / "a_train.h5", directory / "b_train.h5"
        a.touch(); b.touch()
        resolved = h5_utils.resolve_h5_paths([str(b), str(directory / "*_train.h5"), str(a)])
        require(resolved == [a.resolve(), b.resolve()], "HDF5 resolution not sorted/deduplicated")
        require(h5_utils.resolve_h5_paths([str(directory / "missing*.h5")], required=False) == [], "optional resolution differs")
        try:
            h5_utils.resolve_h5_paths([str(directory / "missing*.h5")])
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("missing required data accepted")
        fixed = directory / "data_best.pt"
        require(paths.latest_time_suffixed_path(fixed) is None, "missing checkpoint should resolve to None")
        old = paths.with_time_suffix(fixed, "0101_010101"); old.touch()
        newer = paths.with_time_suffix(fixed, "0101_010100"); newer.touch()
        os.utime(old, (10, 10)); os.utime(newer, (20, 20))
        junk = paths.with_time_suffix(fixed, "not-a-time"); junk.touch()
        invalid = paths.with_time_suffix(fixed, "0231_250000"); invalid.touch()
        os.utime(junk, (30, 30)); os.utime(invalid, (40, 40))
        require(paths.latest_time_suffixed_path(fixed) == newer, "latest checkpoint must use mtime and only valid timestamp suffixes")
        require(paths.dataset_dir(str(directory)) == directory, "explicit dataset path not honored")
        require(paths.train_output_dir(directory, "model") == directory / "model" / "train_outputs", "training path mismatch")
        require(paths.train_output_dir(directory / "model", "model") == directory / "model" / "train_outputs", "model path duplicated")
    return {"split_sizes": [2, 7, 41], "invalid_splits": "rejected", "path_resolution": "sorted unique, explicit paths, mtime checkpoints"}


def loader_check(method):
    import numpy as np
    import torch
    module = data_module()
    cls = module.DATASET_CLASSES[method]
    variants = []
    with tempfile.TemporaryDirectory(prefix="swellex-h5-") as tmp:
        directory = Path(tmp)
        for reverse in (False, True):
            fixture = directory / f"{method}_{reverse}.h5"
            features, keep = write_fixture(fixture, method, reverse)
            dataset = cls([fixture], normalize_input=False)
            try:
                require(len(dataset) == len(keep), "valid mask/nonfinite label filtering incorrect")
                require(dataset.source_segment_idx == [51 + s for s in keep], "source indices not filtered in sample order")
                require(dataset.window_center_s == [70.5 + s for s in keep], "window times not filtered in sample order")
                for item, source in enumerate(keep):
                    x, y = dataset[item]
                    expected = torch.from_numpy(features[source].transpose(2, 0, 1).copy())
                    require(torch.equal(x, expected), f"{method} reversed={reverse}: feature axes/order changed at sample {source}")
                    require(tuple(y.shape) == (1,) and float(y[0]) == source + 1, "label shape/value incorrect")
            finally:
                dataset.close()
            normalized = cls([fixture], normalize_input=True)
            try:
                x, _ = normalized[0]
                require(bool(torch.isfinite(x).all()), "normalized features nonfinite")
                require(torch.allclose(x.mean((1, 2)), torch.zeros(2), atol=2e-5), "channel means not centered")
                require(torch.allclose(x.std((1, 2)), torch.ones(2), atol=2e-5), "channel scales not normalized")
            finally:
                normalized.close()
            load_grnn_features = grnn_module("data").load_grnn_features
            bundle = load_grnn_features([fixture], method=method)
            expected = np.stack([features[s].transpose(2, 0, 1).reshape(-1) for s in keep])
            require(np.array_equal(bundle.x.numpy(), expected), f"GRNN {method} flatten order differs from CHW contract")
            require(bundle.source_segment_idx == [51 + s for s in keep], "GRNN source filtering incorrect")
            variants.append("MATLAB-reversed" if reverse else "native")
            # Historical files may omit declarations; retain that input contract.
            import h5py
            with h5py.File(fixture, "r+") as h5:
                del h5["X"].attrs["axis_order"]
                del h5["X"].attrs["storage_axis_order"]
            legacy = cls([fixture], normalize_input=False)
            try:
                require(torch.equal(legacy[0][0], torch.from_numpy(features[0].transpose(2, 0, 1).copy())), "legacy undeclared HDF5 axes changed")
            finally:
                legacy.close()
            small = directory / f"small_{reverse}.h5"
            small_features, _ = write_fixture(small, method, reverse)
            with h5py.File(small, "r+") as h5:
                stored = np.asarray(h5["X"])
                attrs = dict(h5["X"].attrs)
                stored = stored[..., :2] if reverse else stored[:2]
                del h5["X"]
                x = h5.create_dataset("X", data=stored)
                for key, value in attrs.items():
                    x.attrs[key] = value
                for key, values in (("y_range_km", [1.0, 2.0]), ("valid_sample", [1, 1]),
                                    ("split/source_segment_idx", [51, 52]), ("time/window_center_s", [70.5, 71.5]),
                                    ("time/window_start_s", [70.0, 71.0]), ("time/window_stop_s", [71.0, 72.0])):
                    if key in h5:
                        del h5[key]
                    h5[key] = values
            tiny = cls([small], normalize_input=False)
            try:
                require(len(tiny) == 2, "declared two-sample fixture lost samples")
                for index in range(2):
                    expected = torch.from_numpy(small_features[index].transpose(2, 0, 1).copy())
                    require(torch.equal(tiny[index][0], expected), "sample axis of length two confused with RI axis")
                small_grnn = load_grnn_features([small], method=method)
                expected_flat = np.stack([small_features[s].transpose(2, 0, 1).reshape(-1) for s in range(2)])
                require(np.array_equal(small_grnn.x.numpy(), expected_flat), "GRNN declared two-sample axes incorrect")
            finally:
                tiny.close()
        constant = directory / "constant.h5"
        write_fixture(constant, method, True, constant=True)
        with h5py.File(constant, "r+") as h5:
            centers = np.asarray(h5["time/window_center_s"])
            h5["time/window_start_s"] = centers - 0.5
            h5["time/window_stop_s"] = centers + 0.5
        dataset = cls([constant])
        try:
            x, _ = dataset[0]
            require(torch.equal(x, torch.zeros_like(x)), "constant input normalization should produce finite zeros")
        finally:
            dataset.close()
        bundle = module.random_split_bundle(cls, [constant], normalize_input=False, val_fraction=0.25, seed=2026, split_mode="validation")
        try:
            require(not set(bundle.train_idx) & set(bundle.val_idx), "bundle split overlaps")
            require(sorted(bundle.train_idx + bundle.val_idx) == list(range(len(bundle.dataset))), "bundle split loses samples")
            require(tuple(bundle.train_labels.shape) == (len(bundle.train_idx), 1), "bundle labels shape incorrect")
            require(bundle.source_paths == [constant] and bundle.split_mode == "validation", "bundle metadata changed")
        finally:
            bundle.dataset.close()
        blocked = module.blocked_split_bundle(cls, [constant], normalize_input=False, val_fraction=0.25, val_gap_s=1.0, split_mode="blocked_validation")
        try:
            require(not set(blocked.train_idx) & set(blocked.val_idx), "blocked bundle split overlaps")
            require(blocked.train_idx and blocked.val_idx, "blocked bundle left empty split")
            require(blocked.split_mode == "blocked_validation", "blocked bundle metadata changed")
        finally:
            blocked.dataset.close()
        pblocked = module.periodic_blocked_split_bundle(cls, [constant], normalize_input=False, val_fraction=0.25, val_gap_s=1.0, split_mode="periodic_blocked_validation")
        try:
            require(not set(pblocked.train_idx) & set(pblocked.val_idx), "periodic blocked bundle split overlaps")
            require(0 in pblocked.train_idx and (len(pblocked.dataset) - 1) in pblocked.train_idx, "periodic blocked bundle lost endpoints")
            require(pblocked.split_mode == "periodic_blocked_validation", "periodic blocked bundle metadata changed")
        finally:
            pblocked.dataset.close()
        fixed = module.fixed_split_bundle(cls, [constant], [constant], normalize_input=False, split_mode="fixed_validation")
        try:
            require(len(fixed.train_dataset) == 5 and len(fixed.val_dataset) == 5, "fixed bundle ignores valid filtering")
            require(fixed.train_idx == list(range(5)) and fixed.val_idx == list(range(5)), "fixed bundle local indices changed")
            require(torch.equal(fixed.train_labels, torch.tensor([[1.0], [3.0], [4.0], [6.0], [7.0]])), "fixed bundle label order incorrect")
        finally:
            fixed.train_dataset.close()
            fixed.val_dataset.close()
        invalid = directory / "invalid.h5"
        write_fixture(invalid, method, True)
        import h5py
        with h5py.File(invalid, "r+") as h5:
            h5["valid_sample"][...] = np.zeros(7, dtype=np.uint8)
        try:
            cls([invalid])
        except ValueError as exc:
            require("No valid samples" in str(exc), f"unexpected all-invalid rejection: {exc}")
        else:
            raise AssertionError("all-invalid file accepted")
    return {"layouts": variants, "pair_semantics": "i<=j" if method == "SCM" else "elements",
            "checks": ["coordinate values", "valid mask", "nonfinite label", "source/time alignment", "normalization", "bundle"]}


def grnn_check(device):
    import torch
    GrnnRegressor = grnn_module("model").GrnnRegressor
    reference = torch.tensor([[-1.0, 2.0], [1.0, 2.0]])
    targets = torch.tensor([[2.0], [8.0]])
    queries = torch.tensor([[-1.0, 2.0], [0.0, 2.0], [1.0, 2.0], [100.0, 2.0]])
    model = GrnnRegressor(spread=0.01, device=device)
    try:
        model.predict(queries)
    except RuntimeError:
        pass
    else:
        raise AssertionError("unfitted GRNN accepted prediction")
    model.fit_reference(reference, targets)
    require(model.x_reference.device.type == torch.device(device).type, "GRNN reference did not use requested device")
    values = model.predict(queries, batch_size=1)
    require(bool(torch.isfinite(values).all()) and tuple(values.shape) == (4, 1), "GRNN nonfinite/wrong-shape outputs")
    require(torch.allclose(values[:3], torch.tensor([[2.0], [5.0], [8.0]]), atol=1e-5), "reference point/symmetry limit incorrect")
    require(bool(((values >= 2.0) & (values <= 8.0)).all()), "positive-kernel regression left reference target convex hull")
    require(torch.equal(values, model.predict(queries, batch_size=4)), "batch size affects predictions")
    restored = GrnnRegressor.from_artifact(model.to_artifact(), device=device)
    require(torch.equal(values, restored.predict(queries)), "artifact round trip changes predictions")
    permuted = GrnnRegressor(spread=0.01, device=device)
    permuted.fit_reference(reference.flip(0), targets.flip(0))
    require(torch.allclose(values, permuted.predict(queries), atol=1e-6), "reference order affects predictions")
    standardized = GrnnRegressor(spread=0.3, standardize_input=True, device=device)
    standardized.fit_reference(reference, targets)
    rescaled = GrnnRegressor(spread=0.3, standardize_input=True, device=device)
    scale = torch.tensor([3.0, 4.0]); shift = torch.tensor([9.0, -7.0])
    rescaled.fit_reference(reference * scale + shift, targets)
    require(torch.allclose(standardized.predict(queries), rescaled.predict(queries * scale + shift), atol=2e-5), "standardized GRNN not invariant under feature units/offset")
    constant = GrnnRegressor(spread=0.1, standardize_input=True, device=device)
    constant.fit_reference(reference, torch.full((2, 1), 3.25))
    require(torch.allclose(constant.predict(queries), torch.full((4, 1), 3.25)), "GRNN does not preserve constant targets")
    for spread in (0.0, -0.1):
        try:
            GrnnRegressor(spread=spread, device=device)
        except ValueError:
            pass
        else:
            raise AssertionError("nonpositive spread accepted")
    return {"device": device, "invariants": ["unfitted rejection", "constant preservation", "symmetry", "reference-point limit",
            "convex hull", "far-query finite", "batch invariance", "reference-order invariance", "standardized affine invariance", "artifact round trip"]}


def quick(report, device):
    report.check("python.syntax", syntax_check)
    report.check("runtime.cpu_threads", threads_check)
    report.check("python.imports", imports_check)
    for method in METHODS:
        report.check(f"cli.{method}", lambda m=method: cli_check(m))
        report.check(f"cli.GRNN.{method}", lambda m=method: cli_check(m, grnn=True))
        report.check(f"cli.MFP.{method}", lambda m=method: cli_check(m, mfp=True))
    usable = report.check("runtime.device", lambda: device_check(device))
    report.check("shared.paths_and_splits", shared_check)
    report.check("workflow.unit_tests", lambda: package_tests_check("scripts/remote_workflow/tests"))
    report.check("workflow.jetson_unit_tests", lambda: package_tests_check("scripts/remote_workflow/jetson_pack/tests/unit"))
    report.check("workflow.model_registry", workflow_registry_check)
    report.check("visualization.unit_tests", visualization_tests_check)
    report.check("network.contract_tests", lambda: package_tests_check("scripts/network_training/neural/tests"))
    report.check("network.paper_model_tests", lambda: package_tests_check("scripts/network_training/neural/paper_models/tests"))
    report.check("network.transfer_tests", lambda: package_tests_check("scripts/network_training/neural/transfer/tests"))
    report.check("grnn.unit_tests", lambda: package_tests_check("scripts/network_training/grnn/tests"))
    report.check("mfp.unit_tests", lambda: package_tests_check("scripts/network_training/mfp/tests"))
    report.check("generation.identity_tests", lambda: package_tests_check("scripts/data_processing/tests"))
    for method in METHODS:
        report.check(f"loader.{method}", lambda m=method: loader_check(m))
        try:
            names = model_module().models_for(method)
            expected_count = {"RBD": 17, "SCM": 21}[method]
            require(len(names) == expected_count, f"{method} registry must contain {expected_count} supported models")
        except Exception as exc:
            report.check(f"models.{method}.registry", lambda: (_ for _ in ()).throw(exc))
            continue
        for name in names:
            def run(m=method, n=name):
                require(usable, "requested runtime device check failed")
                return model_check(m, n, device)
            report.check(f"model.{method}.{name}", run)
    def run_grnn():
        require(usable, "requested runtime device check failed")
        return grnn_check(device)
    report.check("grnn.numerical_invariants", run_grnn)
    report.check("dataset_validator.negative_controls", validator_controls_check)
