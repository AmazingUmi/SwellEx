"""Plan B verification in the measured process. Numerical imports stay lazy."""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import platform
import sys

from scripts.remote_workflow.jetson_pack.benchmark import load_asset_plan, sha256_file
from scripts.remote_workflow.jetson_pack.verification import precision_audit as pa

ASSETS = ("cpk_Q3_full", "cpk_Q3_sparse")
BACKENDS = ("cpu1", "gpu_native_fp32", "trt_accel")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def check_threads(backend, observed):
    cpu = backend == "cpu1"
    if (backend not in BACKENDS or observed["thread_env"] != dict.fromkeys(THREAD_VARS, "1")
            or type(observed["intra"]) is not int or observed["intra"] != 1
            or type(observed["inter"]) is not int or observed["inter"] < 1
            or observed["cuda_visible"] is not (not cpu)
            or cpu and (observed["inter"] != 1 or observed["cuda_visible_devices"] != "")
            or not isinstance(observed.get("library_threads"), dict) or not observed["library_threads"]
            or any(type(n) is not int or n != 1 for n in observed["library_threads"].values())
            or observed["autocast"] is not False):
        raise ValueError("E_V4_THREAD_BINDING")


def _library_threads():
    """Query already loaded pools without loading a different BLAS runtime."""
    import ctypes
    counts = {}
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            paths.add(fields[5])
    for path in sorted(paths):
        lib = Path(path).name.lower()
        if "openblas" in lib:
            symbols = ("openblas_get_num_threads", "openblas_get_num_threads64_",
                       "scipy_openblas_get_num_threads", "scipy_openblas_get_num_threads64_")
        elif lib.startswith(("libgomp", "libiomp", "libomp.")):
            symbols = ("omp_get_max_threads",)
        elif lib.startswith("libmkl_rt"):
            symbols = ("MKL_Get_Max_Threads", "mkl_get_max_threads")
        else:
            continue
        dll = ctypes.CDLL(path, mode=os.RTLD_NOLOAD)
        for symbol in symbols:
            if hasattr(dll, symbol):
                counts[path] = getattr(dll, symbol)()
                break
        else:
            raise ValueError(f"E_LIBRARY_THREADS_UNKNOWN: {lib}")
    if "numexpr" in sys.modules:
        counts["numexpr"] = int(sys.modules["numexpr"].get_num_threads())
    return counts


def thread_identity(backend: str) -> dict:
    import torch
    try:
        autocast = torch.is_autocast_enabled("cpu" if backend == "cpu1" else "cuda")
    except TypeError:  # Older Jetson PyTorch API
        autocast = torch.is_autocast_cpu_enabled() if backend == "cpu1" else torch.is_autocast_enabled()
    observed = dict(thread_env={name: os.environ.get(name) for name in THREAD_VARS},
                    intra=int(torch.get_num_threads()), inter=int(torch.get_num_interop_threads()),
                    cuda_visible=torch.cuda.is_available(), cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
                    torch_version=str(torch.__version__), library_threads=_library_threads(),
                    autocast=autocast)
    check_threads(backend, observed)
    return observed


def build_path(cid):
    return f"fidelity/trt_builds/{cid}__fp16_probe/build_meta.json"


def asset_identity(bundle_dir: Path, cfg: dict, backend: str, engine_path=None, build_meta_path=None) -> dict:
    cid = cfg["config_id"]
    if cid not in ASSETS or backend not in BACKENDS:
        raise ValueError("E_V4_ASSET")
    canonical = load_asset_plan(Path(__file__).parents[1] / "configs/asset-plan.csv")
    if cfg != next(row for row in canonical if row["config_id"] == cid):
        raise ValueError("E_V4_DENSITY")
    weight = bundle_dir / cfg["artifact_relpath"]
    if weight.resolve() != weight or not weight.is_file():
        raise ValueError("E_V4_WEIGHT_PATH")
    ident = dict(config_id=cid, backend=backend, density=cfg["density"],
                 weight_sha256=sha256_file(weight), engine_sha256=None, build_sha256=None)
    if backend != "trt_accel":
        if engine_path or build_meta_path:
            raise ValueError("E_V4_UNEXPECTED_ENGINE")
        return ident
    engine = bundle_dir / f"engines/{cid}__trt_accel.engine"
    meta = bundle_dir / build_path(cid)
    if (not engine_path or Path(engine_path) != engine or engine.resolve() != engine or meta.resolve() != meta
            or build_meta_path and Path(build_meta_path) != meta):
        raise ValueError("E_V4_ENGINE_PATH")
    digest = sha256_file(engine)
    build = json.loads(meta.read_bytes())
    if (Path(build["engine_path"]).name != f"{cid}__fp16_probe.engine"
            or Path(build["onnx_path"]).name != f"{cid}.onnx"
            or build["engine_sha256"] != digest or build["engine_size_bytes"] != engine.stat().st_size
            or build["mode"] != "fp16" or build["status"] != "BUILT" or build["exit_code"] != 0
            or build["no_tf32"] is not True):
        raise ValueError("E_V4_ENGINE_BINDING")
    ident.update(engine_sha256=digest, build_sha256=sha256_file(meta))
    return ident


def audit_build(bundle, identity):
    """Keep the R1 build command unchanged. Hash the deployed flat engine separately."""
    cid = identity["config_id"]
    meta = bundle / build_path(cid)
    build = json.loads(meta.read_bytes())
    engine = bundle / f"engines/{cid}__trt_accel.engine"
    expected = pa.ExpectedEngineBuild(config_id=cid, mode="fp16", engine_sha256=identity["engine_sha256"],
                                      onnx_sha256=build["onnx_sha256"], engine_actual_sha256=sha256_file(engine),
                                      engine_actual_size=engine.stat().st_size)
    result = pa.audit_engine_build(build, meta.with_name("build.log").read_text(errors="replace"), expected,
                                   layer_info=json.loads(meta.with_name("layer_info.json").read_bytes()))
    if result.status != "PASS":
        raise ValueError(f"E_V4_TRT_AUDIT_FAILED: {result.failed_check_ids}")
    return dict(status=result.status, requested_mode=build["mode"], internal_precision="not_fully_known",
                layer_summary=build["layer_summary"], limit_check_ids=list(result.limit_check_ids))


def check_declarations(declarations):
    expected = [(cid, backend) for cid in ASSETS for backend in BACKENDS]
    if len(declarations) != len(expected):
        raise ValueError("E_V4_DEPENDENCY_SET")
    for dep, (cid, backend) in zip(declarations, expected):
        b = dep["binding"]
        if ((b["config_id"], b["backend"]) != (cid, backend) or dep["dep_id"] != f"{cid}__{backend}"
                or dep["required"] is not True or b["method"] not in dep["allowed_methods"]
                or b["method"] not in {"recheck_r1", "execute_r2"}
                or type(b.get("threads")) is not int or b["threads"] != 1
                or backend == "cpu1" and b["method"] != "execute_r2"
                or b["method"] == "recheck_r1" and (not b.get("record_sha256") or not b.get("reason", "").strip())
                or backend == "trt_accel" and b.get("build_meta_path") != build_path(cid)):
            raise ValueError("E_V4_DEPENDENCY_ORDER_OR_METHOD")


def check_drills(drills, names):
    if set(drills) != set(names) or any(drills[n].get("rejected") is not True for n in names):
        raise ValueError("E_V6_NOT_REJECTED")


def capture_v3(pressure_path, h5_path, source_sha256, step_dir, extra_raw, evidence):
    """Write the eight F-02 streams as each actual comparison runs, including failed comparisons."""
    import numpy as np
    from scripts.remote_workflow.jetson_pack.benchmark import streaming_frontends as fe

    pressure = np.load(pressure_path, mmap_mode="r", allow_pickle=False)
    arrays = evidence["v3_arrays"] = {"platform": dict(
        host=platform.node(), machine=platform.machine(), python=platform.python_version(), numpy=np.__version__,
        source_sha256=source_sha256, pressure_sha256=sha256_file(pressure_path), h5_sha256=sha256_file(h5_path))}
    with ExitStack() as stack:
        def recorder(name):
            zeros = name == "zeros"
            group = arrays[name] = {"indices": [], "max_abs": []}
            if name != "h5":
                group["max_ulp"] = []
            streams = []
            for side in ("left", "right"):
                rel = f"raw/v3/{name}_{side}.bin"
                path = step_dir / Path(rel).name
                streams.append(stack.enter_context(path.open("xb")))
                extra_raw[rel] = path
                group[side] = {"relpath": rel, "dtype": "<f4"}

            def record(index, left, right):
                for stream, arr in zip(streams, (left, right)):
                    if (arr.shape != (() if zeros else (1, 2, 231, 64)) or arr.dtype != np.float32
                            or not np.isfinite(arr).all()):
                        raise ValueError(f"E_V3_ARRAY:{name}/{index}")
                    stream.write(arr.astype("<f4", copy=False).tobytes(order="C"))
                group["indices"].append(index)
                group["max_abs"].append(float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)))))
                if name != "h5":
                    group["max_ulp"].append(fe._float32_ulp_distance(left, right))
            return record

        h5 = fe.verify_frontend_against_h5("q3_scm", pressure, h5_path, num_windows=700, capture=recorder("h5"))
        ring = fe.verify_q3_ring_vs_cold_1ulp(pressure, num_windows=50, capture=recorder("continuous"))
        wrap = fe.verify_q3_functional_sequence(pressure, capture=recorder("wrap"))
        zeros = recorder("zeros")
        left = np.array([0x80000000, 0x3f800000, 0xbf800000], dtype=np.uint32).view(np.float32)
        right = np.array([0, 0x3f800001, 0xbf800001], dtype=np.uint32).view(np.float32)
        for i in range(3):
            zeros(i, left[i], right[i])

    evidence.update(q3_functional_sequence=wrap, max_ulp=wrap["max_ulp"])
    for name, indices in (("h5", list(range(700))), ("continuous", [*range(50), 57]),
                          ("wrap", [0, 1, 2, 57, 698, 699, 0]), ("zeros", [0, 1, 2])):
        group = arrays[name]
        if group["indices"] != indices:
            raise ValueError(f"E_V3_SEQUENCE:{name}")
        for side in ("left", "right"):
            item = group[side]
            path = extra_raw[item["relpath"]]
            shape = [3] if name == "zeros" else [len(indices), 1, 2, 231, 64]
            item.update(shape=shape, size_bytes=path.stat().st_size, sha256=sha256_file(path))
    if (any(res["status"] != "PASS" for res in (h5, ring, wrap))
            or max(arrays["h5"]["max_abs"]) > 1e-5
            or max(arrays["continuous"]["max_ulp"] + arrays["wrap"]["max_ulp"]) > 1
            or arrays["zeros"]["max_ulp"] != [0, 1, 1]):
        raise ValueError("E_V3_TOLERANCE")


def check_rows(prediction, reference, *, accel):
    """Check the actual 700 outputs before exposing a GPU reference to the next worker."""
    import csv
    import math
    from scripts.remote_workflow.jetson_pack.benchmark.runner import _read_hist_csv_lists

    with prediction.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    segments, centers, refs, truths = _read_hist_csv_lists(reference)
    if len(rows) != 700 or len(set(segments)) != 700:
        raise ValueError("E_V4_WINDOW_COUNT")
    preds = []
    for i, row in enumerate(rows):
        if (int(row["window_idx"]) != i or int(row["source_segment_idx"]) != segments[i]
                or float(row["window_center_s"]) != centers[i] or centers[i] != 3602.5 + i
                or not math.isclose(float(row["true_range_km"]), truths[i], rel_tol=0, abs_tol=1e-9)
                or not math.isclose(float(row["ref_range_km"]), refs[i], rel_tol=0, abs_tol=1e-9)):
            raise ValueError(f"E_V4_REFERENCE:{i}")
        preds.append(float(row["pred_range_km"]))
    if not all(map(math.isfinite, preds + refs + truths)):
        raise ValueError("E_V4_NONFINITE")
    verdict = (pa.judge_accelerated if accel else pa.judge_continuous_fp32)(preds, refs, truths)
    if verdict.status != "PASS":
        raise ValueError("E_V4_THRESHOLDS")


def gpu_reference(previous, cid, identity, step_dir):
    if (previous.get("config_id") != cid or previous.get("backend") != "gpu_native_fp32"
            or previous.get("status") != "PASS"
            or previous["asset_identity"]["weight_sha256"] != identity["weight_sha256"]):
        raise ValueError("E_V4_GPU_PREREQUISITE")
    path = step_dir / Path(previous["prediction_file"]).name
    if path.is_symlink() or sha256_file(path) != previous["prediction_sha256"]:
        raise ValueError("E_V4_GPU_REFERENCE_DRIFT")
    return path


def verify_v4(req, step_dir, deadline, evidence, extra_raw, outcomes):
    import shutil
    import time
    from scripts.remote_workflow.jetson_pack.benchmark import runner, plan_b_memory
    from scripts.remote_workflow.jetson_pack.dispatch import plan as ep

    plan = req["plan"]
    bundle = runner._require_valid_bundle_dir(req)
    declarations = req["dependencies"]
    check_declarations(declarations)
    if plan["dependencies"] != declarations:
        raise ValueError("E_V4_DEPENDENCY_DRIFT")
    files = plan["bundle_files"]
    evidence["dependencies"] = outcomes
    for dep in declarations:
        begin = time.monotonic()
        if deadline - begin < 600:
            raise TimeoutError("E_V4_BUDGET")
        b, stem = dep["binding"], dep["dep_id"]
        cid, backend, method = b["config_id"], b["backend"], b["method"]
        outcome = dict(dep_id=stem, method=method, config_id=cid, backend=backend, status="FAIL")
        outcomes.append(outcome)
        cfg = runner._resolve_config_row({}, bundle, cid)
        accel = backend == "trt_accel"
        engine = bundle / f"engines/{stem}.engine" if accel else None
        ident = asset_identity(bundle, cfg, backend, engine)
        outcome["asset_identity"] = ident
        if ident["weight_sha256"] != files[cfg["artifact_relpath"]]:
            raise ValueError("E_V4_WEIGHT_DRIFT")
        if accel:
            if (ident["engine_sha256"] != files[f"engines/{stem}.engine"]
                    or ident["build_sha256"] != files[build_path(cid)]):
                raise ValueError("E_V4_ENGINE_DRIFT")
            reference = gpu_reference(outcomes[-2], cid, ident, step_dir)
            outcome["precision_audit_summary"] = audit_build(bundle, ident)
        else:
            reference = bundle / cfg["prediction_relpath"]
            if sha256_file(reference) != cfg["prediction_sha256"]:
                raise ValueError("E_V4_HISTORICAL_REFERENCE")
            extra_raw[f"raw/fidelity/{cid}__historical.csv"] = reference
        pred, record = step_dir / f"{stem}.csv", step_dir / f"{stem}.json"
        if method == "execute_r2":
            payload = dict(branch=plan["branch"], backend=backend, config_row=cfg, bundle_dir=str(bundle),
                           is_trt_accel=accel, num_windows=700, pred_csv_out=str(pred), ref_pred_csv=str(reference),
                           engine_path=str(engine) if accel else None, engine_sha256=ident["engine_sha256"])
            remaining = 480 - (time.monotonic() - begin)
            if remaining <= 0:
                raise TimeoutError("E_V4_BUDGET")
            rec = runner._run_isolated_worker("_worker-fidelity", payload, cpu_threads=1,
                                               hide_gpu=backend == "cpu1", timeout_s=remaining)
            rec.update(is_formal=True, r2_id=evidence["r2_id"], plan_id=evidence["plan_id"], mode="15W",
                       verification_id=evidence["verification_id"], asset_identity=ident,
                       bundle_manifest_sha256=ep.canonical_sha256(files), engine_sha256=ident["engine_sha256"])
            ep.write_once_json(record, rec)
            info = rec["fp32_info"]
            if (pa.tf32_evidence_status(info["precision_record"]) != pa.Tf32Evidence.PROVEN_OFF
                    or info["torch_num_threads"] != rec["threads_actual"]["intra"]
                    or info["torch_num_interop_threads"] != rec["threads_actual"]["inter"]):
                raise ValueError("E_V4_PRECISION_OR_THREADS")
        else:
            # Original R1 record and CSV remain byte-identical. Never regenerate missing thread evidence.
            for path, folder in ((pred, "predictions"), (record, "records")):
                source = bundle / "fidelity" / folder / path.name
                if source.resolve() != source:
                    raise ValueError("E_V4_R1_PATH")
                shutil.copyfile(source, path)
            rec = json.loads(record.read_bytes())
            if (sha256_file(record) != b["record_sha256"] or not b.get("reason", "").strip()
                    or rec["bundle_manifest_sha256"] != "68860c6dc80e82dd5d588a0341c159c8fffec17e65dc6eb7e1d155c0d9a7866a"
                    or rec["fp32_info"]["matmul_allow_tf32"] is not False
                    or rec["fp32_info"]["cudnn_allow_tf32"] is not False):
                raise ValueError("E_V4_R1_IDENTITY")
            outcome["identity_basis"] = b["reason"]
        if not rec.get("threads_actual"):
            raise ValueError(f"E_V4_THREADS_UNPROVEN:{stem}")
        check_threads(backend, rec["threads_actual"])
        if ((rec["config_id"], rec["backend"]) != (cid, backend) or rec["is_formal"] is not True
                or rec["num_windows"] != 700 or rec["status"] != "PASS" or rec["all_finite"] is not True
                or rec["pred_csv_sha256"] != sha256_file(pred) or rec.get("fallback_used")
                or rec.get("auto_waiver_applied") or rec.get("status_vs_historical_csv") == "FAIL"
                or rec["gate_basis"] != ("jetson_gpu_native_fp32" if accel else "historical_csv")
                or accel and rec["engine_sha256"] != ident["engine_sha256"]):
            raise ValueError(f"E_V4_RECORD:{stem}")
        check_rows(pred, reference, accel=accel)
        for path in (record, pred):
            extra_raw[f"raw/fidelity/{path.name}"] = path
        elapsed = time.monotonic() - begin
        if elapsed > 480:
            raise TimeoutError("E_V4_BUDGET")
        outcome.update(prediction_file=f"raw/fidelity/{pred.name}", prediction_sha256=sha256_file(pred),
                       record_file=f"raw/fidelity/{record.name}", record_sha256=sha256_file(record),
                       reference_sha256=sha256_file(reference), threads_actual=rec.get("threads_actual"),
                       discrete=False, mae_m=rec["mae_m"], delta_mae_m=rec["abs_delta_mae_m"], elapsed_s=elapsed,
                       cooldown=plan_b_memory.cooldown(evidence["idle_baseline"]))
        if time.monotonic() - begin > 600:
            raise TimeoutError("E_V4_BUDGET")
        outcome["status"] = "PASS"


def prepare_step(req, work_dir, v_root, step, source_sha):
    """Reopen the deployed, frozen plan and predecessor receipts before each step."""
    import shutil
    from scripts.remote_workflow.jetson_pack.benchmark import runner
    from scripts.remote_workflow.jetson_pack.dispatch import plan as ep

    plan = ep.load_plan(req["plan_path"])
    freeze = req["freeze_manifest"]
    if (plan != req["plan"] or plan["kind"] != "formal" or req["mode"] != "15W"
            or req["execution_env"] != "formal" or req.get("fixture_mode")
            or plan["plan_id"] != req["plan_id"] or plan["r2_id"] != req["r2_id"]
            or freeze["plan_id"] != plan["plan_id"] or freeze["r2_id"] != plan["r2_id"]
            or sha256_file(req["plan_path"]) != freeze["plan_files"]["plan"]["sha256"]
            or shutil.disk_usage(work_dir).free < 8 * 1024 ** 3):
        raise ValueError("E_V1_FROZEN_IDENTITY")
    bundle = runner._require_valid_bundle_dir(req)
    ep.check_plan_b_files(bundle, plan["bundle_files"])
    baseline = None
    for prev in runner.R2_VERIFICATION_STEPS[:runner.R2_VERIFICATION_STEPS.index(step)]:
        path = v_root / "steps" / prev
        state = json.loads(runner._state_file(work_dir, path).read_bytes())
        meta = path / f"{prev}_evidence.json"
        if (state["exit_code"] != 0 or state["verdict"] != "PASS"
                or state["run_id"] != req["verification_id"] or state["source_sha256"] != source_sha
                or state["step"] != prev or state["plan_id"] != req["plan_id"]
                or state["outputs"][meta.name] != sha256_file(meta)):
            raise ValueError(f"E_PREVIOUS_STEP:{prev}")
        if prev == "V1":
            baseline = json.loads(meta.read_bytes())["idle_baseline"]
    return baseline
