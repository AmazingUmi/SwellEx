"""Independent F-02 checks for haiqin. Never import a worker or its statistical helpers."""
import csv
import json
import math
from pathlib import Path
import re
import struct

from scripts.remote_workflow.jetson_pack.dispatch import plan as ep

BRANCH = "plan_b_v01"
ASSETS = ("cpk_Q3_full", "cpk_Q3_sparse")
ROUTES = [(a, b) for a in ASSETS for b in ("cpu1", "trt_accel")]
KEYS = [["15W", r, "memory_startup", b, a] for r in (1, 2, 3) for a, b in ROUTES]
DEPS = [(a, b) for a in ASSETS for b in ("cpu1", "gpu_native_fp32", "trt_accel")]
SEQUENCES = {"h5": list(range(700)), "continuous": [*range(50), 57],
             "wrap": [0, 1, 2, 57, 698, 699, 0], "zeros": [0, 1, 2]}
BINARY = {f"raw/v3/{name}_{side}.bin" for name in SEQUENCES for side in ("left", "right")}


def require(ok, reason):
    if not ok:
        raise ValueError("E_PLAN_B_AUDIT: " + reason)


def document(path):
    return json.loads(path.read_bytes(), object_pairs_hook=ep._unique_object)


def checked(root, rel, files):
    path = root / ep._safe_member(rel)
    require(path.resolve() == path.absolute() and path.is_file(), rel)
    if files is not None:
        require(rel in files and files[rel]["size"] == path.stat().st_size
                and files[rel]["sha256"] == ep.sha256_file(path), "inventory " + rel)
    return path


def _signed_key(bits):
    return -(bits & 0x7fffffff) if bits >> 31 else bits


def _window(pair, ulp):
    # Iterate little-endian binary32 values in native binary64 arithmetic.
    a, b = (struct.iter_unpack("<f", buf) for buf in pair)
    maximum = 0.
    for (x,), (y,) in zip(a, b):
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("V3 nonfinite binary32")
        maximum = max(maximum, abs(x-y))
    distance = None
    if ulp:
        a, b = (struct.iter_unpack("<I", buf) for buf in pair)
        distance = max(abs(_signed_key(x)-_signed_key(y)) for (x,), (y,) in zip(a, b))
    return maximum, distance


def audit_v3(root, evidence, bundle_files, files):
    arrays = evidence["v3_arrays"]
    platform = arrays["platform"]
    require(set(arrays) == set(SEQUENCES) | {"platform"} and
            all(isinstance(platform[k], str) and platform[k].strip() for k in ("host", "machine", "python", "numpy"))
            and re.fullmatch("[0-9a-f]{64}", platform["source_sha256"])
            and platform["pressure_sha256"] == bundle_files["supplementary/s5_pressure_3598_4306_f64.npy"]
            and {platform["h5_sha256"]} == {v for k, v in bundle_files.items() if k.endswith(".h5")},
            "V3 platform or inputs")
    require({k for k in files if k.startswith("raw/v3/")} == BINARY, "V3 binary inventory")
    results = {}
    for name, indices in SEQUENCES.items():
        group = arrays[name]
        count = len(indices)
        shape = [3] if name == "zeros" else [count, 1, 2, 231, 64]
        stride = math.prod(shape[1:])*4
        require(group["indices"] == indices and all(type(i) is int for i in group["indices"])
                and len(group["max_abs"]) == count
                and (name == "h5" or len(group["max_ulp"]) == count), name + " sequence")
        paths = []
        for side in ("left", "right"):
            rel = f"raw/v3/{name}_{side}.bin"
            path = checked(root, rel, files)
            item = group[side]
            require(item == dict(relpath=rel, dtype="<f4", shape=shape, size_bytes=stride*count,
                                 sha256=files[rel]["sha256"]) and path.stat().st_size == stride*count
                    and all(type(x) is int for x in item["shape"]), rel + " format")
            paths.append(path)
        if name == "zeros":
            require([struct.unpack("<III", p.read_bytes()) for p in paths] ==
                    [(0x80000000, 0x3f800000, 0xbf800000), (0, 0x3f800001, 0xbf800001)], "signed zero bits")
        absolute, ulps = [], []
        with paths[0].open("rb") as left, paths[1].open("rb") as right:
            for i, idx in enumerate(indices):
                value, distance = _window((left.read(stride), right.read(stride)), name != "h5")
                require(type(group["max_abs"][i]) in (int, float) and value == group["max_abs"][i]
                        and (name != "h5" or value <= 1e-5), f"{name} max_abs {idx}")
                absolute.append(value)
                if distance is not None:
                    require(type(group["max_ulp"][i]) is int and distance == group["max_ulp"][i] <= 1,
                            f"{name} max_ulp {idx}")
                    ulps.append(distance)
        results[name] = dict(windows=count, max_abs=max(absolute), max_ulp=max(ulps, default=None))
        if name == "wrap":
            trace = evidence["q3_functional_sequence"]
            require(trace["sequence"] == indices and [s["window_idx"] for s in trace["steps"]] == indices
                    and [s["ulp"] for s in trace["steps"]] == ulps
                    and [s["max_abs_diff"] for s in trace["steps"]] == absolute
                    and trace["max_abs_diff"] == max(absolute)
                    and trace["tested_699_to_0_wraparound"] is True and trace["status"] == "PASS"
                    and max(ulps) == trace["max_ulp"] == evidence["max_ulp"], "wrap summary")
    return results


def _rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        rows = list(reader)
        require(rows and len(reader.fieldnames) == len(set(reader.fieldnames))
                and all(None not in r and None not in r.values() for r in rows), path.name)
        return rows


def _r7(values, p):
    values = sorted(values)
    x = p*(len(values)-1)
    i = int(x)
    return values[i] + (x-i)*(values[math.ceil(x)]-values[i])


def _threads(backend, threads, info):
    cpu = backend == "cpu1"
    pools = threads["library_threads"]
    require(threads["thread_env"] == {k+"_NUM_THREADS": "1" for k in ("OPENBLAS", "MKL", "OMP", "NUMEXPR")}
            and pools and all(type(n) is int and n == 1 for n in pools.values())
            and threads["cuda_visible"] is (not cpu) and threads["autocast"] is False
            and type(threads["intra"]) is int and 1 == threads["intra"] == info["torch_num_threads"]
            and type(threads["inter"]) is int and threads["inter"] == info["torch_num_interop_threads"]
            and threads["inter"] > 0 and (not cpu or threads["inter"] == 1 and threads["cuda_visible_devices"] == ""),
            "actual threads or GPU visibility")
    precision = info["precision_record"]
    require(precision["cuda_used"] is (not cpu) and precision.get("amp_enabled") is not True, "CUDA or AMP")
    if cpu:
        require(precision["api"] == "cpu_only", "CPU precision")
    else:
        flags = ["matmul_tf32", "cudnn_tf32"]
        if precision["api"] == "fp32_precision":
            flags.append("cudnn_conv_tf32")
        if precision.get("cudnn_rnn_present") or precision.get("cudnn_rnn_tf32") is not None:
            flags.append("cudnn_rnn_tf32")
        require(precision["api"] in ("allow_tf32", "fp32_precision")
                and all(precision[k] is False for k in flags)
                and not any(str(precision["env"].get("TORCH_ALLOW_TF32_"+lib+"_OVERRIDE")).strip() == "1"
                            for lib in ("CUDNN", "CUBLAS")), "TF32")


def _mean_tj(base):
    rows = base["samples"]
    require(base["idle_start_ns"] - base["settle_start_ns"] >= 60e9
            and base["end_ns"] - base["idle_start_ns"] >= 30e9
            and len(rows) > 1 and base["idle_start_ns"] <= rows[0][0] < rows[-1][0] <= base["end_ns"]
            and all(x[0] < y[0] for x, y in zip(rows, rows[1:])), "idle temperature timestamps")
    mean = math.fsum(v for _, v in rows)/len(rows)
    require(math.isfinite(mean) and mean == base["mean_tj_c"], "idle mean")
    return mean


def _cooldown(doc, mean, after):
    rows = doc["samples"]
    seconds = (doc["end_ns"] - doc["start_ns"])/1e9
    require(30 <= seconds == doc["elapsed_s"] <= 120 and len(rows) >= 2
            and after <= doc["start_ns"] <= rows[0][0] < rows[-1][0] == doc["end_ns"]
            and all(math.isfinite(v) for _, v in rows)
            and all(x[0] < y[0] for x, y in zip(rows, rows[1:]))
            and rows[-1][1] <= doc["target_c"] == mean + 3, "cooldown")


def _metrics(rows, ref, accel, recheck):
    require(len(rows) == len(ref) == len({int(r["source_segment_idx"]) for r in ref}) == 700, "700 windows")
    errors, base, diff, predictions = [], [], [], []
    for i, (row, original) in enumerate(zip(rows, ref)):
        pred = float(row["pred_range_km"])
        truth = float(original["true_range_km"])
        reference = float(original["pred_range_km"])
        tol = 1e-9 if recheck else 0
        require(int(row["window_idx"]) == i
                and int(row["source_segment_idx"]) == int(original["source_segment_idx"])
                and float(row["window_center_s"]) == float(original["window_center_s"]) == 3602.5+i
                and abs(float(row["true_range_km"])-truth) <= tol
                and abs(float(row["ref_range_km"])-reference) <= tol
                and all(map(math.isfinite, (pred, truth, reference))), f"reference window {i}")
        predictions.append(pred)
        errors.append(abs(pred-truth)*1000)
        base.append(abs(reference-truth)*1000)
        diff.append(abs(pred-reference)*1000)
        require(abs(float(row["abs_err_true_m"])-errors[-1]) <= 1.6e-6
                and abs(float(row["abs_diff_ref_m"])-diff[-1]) <= 1.6e-6, f"window errors {i}")
    mae, baseline = math.fsum(errors)/700, math.fsum(base)/700
    delta = abs(mae-baseline)
    require(delta <= (0.50 if accel else 0.05) and (accel or max(diff) <= 0.50), "V4 thresholds")
    return predictions, diff.index(max(diff)), dict(mae_m=mae, ref_mae_m=baseline, abs_delta_mae_m=delta,
                             rmse_m=math.sqrt(math.fsum(x*x for x in errors)/700),
                             p99_abs_diff_m=_r7(diff, .99), max_abs_diff_m=max(diff))


def _configs():
    configs = Path(__file__).resolve().parents[1]/"configs"
    template = document(configs/"pilot-plan-b-v01.json")
    assets = {r["config_id"]: r for r in _rows(configs/"asset-plan.csv")}
    require(template["plan_id"] == ep.PLAN_B_PILOT_ID == ep.compute_plan_id(template), "confirmation template")
    for cid in ASSETS:
        row = assets[cid]
        require(row["prediction_sha256"] == template["bundle_files"][row["prediction_relpath"]], "historical binding")
    return template, assets


def audit_v4(root, ctx, v4, files):
    template, configs = _configs()
    bundle = ctx["bundle_files"]
    require(bundle == template["bundle_files"] and ctx["r2_id"] == template["r2_id"]
            and ctx["mode"] == "15W" and ctx["branch"] == BRANCH, "frozen assets")
    require(all(ctx[k] == v4[k] for k in ("plan_id", "r2_id", "mode", "verification_id"))
            and v4["execution_env"] == "formal" and v4["step"] == "V4"
            and v4["verdict"] == "PASS" and not v4["failures"], "V4 identity")
    expected = [f"{a}__{b}" for a,b in DEPS]
    require(set(ctx["dependencies"]) == set(expected)
            and [d["dep_id"] for d in v4["dependencies"]] == expected, "six ordered dependencies")
    mean = _mean_tj(v4["idle_baseline"])
    after = v4["idle_baseline"]["end_ns"]
    result, refs = {}, {}
    for (cid, backend), dep in zip(DEPS, v4["dependencies"]):
        name = dep["dep_id"]
        cfg, bind = configs[cid], ctx["dependencies"][name]
        method = bind["method"]
        recheck = method == "recheck_r1"
        accel = backend == "trt_accel"
        require((cid, backend) == (bind["config_id"], bind["backend"]) == (dep["config_id"], dep["backend"])
                and dep["status"] == "PASS" and dep["method"] == method
                and (method == "execute_r2" or recheck and backend != "cpu1")
                and bind["threads"] == 1 and dep["discrete"] is False and 0 < dep["elapsed_s"] <= 480,
                "frozen V4 method " + name)
        _cooldown(dep["cooldown"], mean, after)
        after = dep["cooldown"]["end_ns"]
        build = f"fidelity/trt_builds/{cid}__fp16_probe/build_meta.json"
        asset = dict(config_id=cid, backend=backend, density=cfg["density"],
                     weight_sha256=bundle[cfg["artifact_relpath"]],
                     engine_sha256=bundle[f"engines/{name}.engine"] if accel else None,
                     build_sha256=bundle[build] if accel else None)
        require(dep["asset_identity"] == asset, "asset binding " + name)
        pred, record = f"raw/fidelity/{name}.csv", f"raw/fidelity/{name}.json"
        path = checked(root, pred, files)
        rec = document(checked(root, record, files))
        require(dep["prediction_file"] == pred and dep["record_file"] == record
                and dep["prediction_sha256"] == rec["pred_csv_sha256"] == ep.sha256_file(path)
                and dep["record_sha256"] == ep.sha256_file(root/record)
                and rec["status"] == "PASS" and rec["is_formal"] is True and rec["all_finite"] is True
                and rec["num_windows"] == 700 and (rec["config_id"], rec["backend"]) == (cid, backend)
                and not rec.get("fallback_used") and not rec.get("auto_waiver_applied")
                and rec.get("status_vs_historical_csv") != "FAIL"
                and rec["gate_basis"] == ("jetson_gpu_native_fp32" if accel else "historical_csv")
                and rec["threads_actual"] == dep["threads_actual"], "record " + name)
        if recheck:
            require(bind["record_sha256"] == dep["record_sha256"] and bind["reason"].strip()
                    and dep["identity_basis"] == bind["reason"]
                    and rec["bundle_manifest_sha256"] == "68860c6dc80e82dd5d588a0341c159c8fffec17e65dc6eb7e1d155c0d9a7866a"
                    and rec["fp32_info"]["matmul_allow_tf32"] is rec["fp32_info"]["cudnn_allow_tf32"] is False,
                    "R1 evidence")
        else:
            require(all(rec[k] == ctx[k] for k in ("plan_id","r2_id","verification_id","mode"))
                    and rec["asset_identity"] == asset and rec["bundle_manifest_sha256"] == ep.canonical_sha256(bundle),
                    "R2 evidence")
        _threads(backend, dep["threads_actual"], rec["fp32_info"])
        if accel:
            audit = dep["precision_audit_summary"]
            require(bind["build_meta_path"] == build and rec["engine_sha256"] == asset["engine_sha256"]
                    and audit["status"] == "PASS" and audit["requested_mode"] == "fp16"
                    and audit["internal_precision"] == "not_fully_known", "TRT build")
            gpu = refs[(cid, "gpu_native_fp32")][0]
            reference = root/gpu["prediction_file"]
            digest = gpu["prediction_sha256"]
        else:
            reference = checked(root, f"raw/fidelity/{cid}__historical.csv", files)
            digest = cfg["prediction_sha256"]
        require(ep.sha256_file(reference) == digest == dep["reference_sha256"], "reference digest")
        predictions, worst, metrics = _metrics(_rows(path), _rows(reference), accel, recheck)
        require(all(abs(rec[k]-v) <= (2.1e-6 if recheck else 1e-9) for k,v in metrics.items())
                and rec["mae_m"] == dep["mae_m"] and rec["abs_delta_mae_m"] == dep["delta_mae_m"],
                "V4 statistics")
        refs[cid, backend] = dep, predictions
        result[name] = dict(metrics, worst_window=worst)
    return refs, result


START_FILES = {"memory_startup_row.json", "phase_events.jsonl", "rss_trace.csv",
               "prediction_check.csv", "post_exit_recovery.json", "thermal.json"}


def _phases(events, doc, pred, gpu):
    names = ["process_start", "interpreter_ready", "framework_import", "x_load_start", "ready_for_input",
             "x_cold_reset", "first_window_start", "first_window_end", "x_warmup_start", "x_warmup_end",
             "x_reset", "x_steady_seed", "steady_start", *(["x_predict_start", "x_predict_end"]*49),
             "x_active_end", "pre_exit"]
    if gpu:
        for before, name in (("first_window_start", "ready"), ("x_warmup_start", "first"),
                             ("steady_start", "warm"), ("pre_exit", "end")):
            names.insert(names.index(before), "x_device_" + name)
    require([e["phase"] for e in events] == names and all(e["pid"] == doc["pid"] for e in events),
            "phase order or pid")
    times = {e["phase"]: e["t_mono_ns"] for e in events}
    details = {e["phase"]: e["detail"] for e in events}
    launch = doc["effective_parameters"]["launch_ns"]
    tag = details["process_start"]["evidence"]
    require(all(tag[k] == doc["memory_startup_row"][k] for k in ("r2_id","plan_id","kind","host"))
            and details["ready_for_input"]["loader_variant"] == doc["loader_variant"], "worker evidence tag")
    require(0 < launch <= times["process_start"]
            and all(type(e["t_mono_ns"]) is int for e in events)
            and all(details["process_start"][k] == doc[k] for k in ("backend","loader_variant","config_id"))
            and all(details[k]["window_idx"] == 300 for k in
                    ("x_cold_reset", "first_window_start", "first_window_end", "x_steady_seed"))
            and details["x_cold_reset"]["snapshots"] == 17 and details["steady_start"]["steady_windows"] == 49
            and details["first_window_end"]["pred_range_km"] == float(pred[0]["pred_range_km"])
            and details["x_warmup_end"]["windows"] >= 10 and times["x_warmup_end"]-times["x_warmup_start"] >= 2e9
            and times["pre_exit"]-times["steady_start"] >= 10e9, "cold, warm or steady")
    durations, counters = {}, []
    for left, right in zip(events, events[1:]):
        a, b = left["t_mono_ns"], right["t_mono_ns"]
        require(a < b, "non-monotonic phases")
        durations.setdefault(right["phase"]+"_since_prev_ms", (b-a)/1e6)
        if right["phase"] in ("first_window_end", "x_predict_end"):
            d = right["detail"]
            x, y = d["counter_start_ns"], d["counter_end_ns"]
            i = len(counters)
            require(type(x) is type(y) is int and a <= x < y <= b and d["sync"] == ("cuda" if gpu else "cpu")
                    and (not i or all((r["detail"]["seq_idx"],r["detail"]["window_idx"]) == (i,300+i)
                                      for r in (left,right))), "window counter or synchronization")
            counters.append(y-x)
    spans = dict(startup_to_ready_ms=("process_start","ready_for_input"),
                 first_window_ms=("first_window_start","first_window_end"),
                 process_start_to_first_scalar_ms=("process_start","first_window_end"))
    packed = doc["memory_startup_row"]
    for field, (start, end) in spans.items():
        durations[field] = (times[end]-times[start])/1e6
        require(durations[field] == packed[field], field)
    require(durations == doc["phase_durations_ms"]
            and packed["launch_to_first_scalar_ms"] == (times["first_window_end"]-launch)/1e6, "phase durations")
    return times, dict(launch_to_first_scalar_ms=packed["launch_to_first_scalar_ms"],
                       load_ms=(times["ready_for_input"]-times["x_load_start"])/1e6,
                       first_window_ms=durations["first_window_ms"], compute_ns=counters)


def _rss(rows, doc, t):
    data = doc["trace_analysis"]
    packed = doc["memory_startup_row"]
    stamps, costs, rss, hwm, free, available, threads = (
        [int(r[k]) for r in rows] for k in ("t_mono_ns", "read_ns", "vm_rss_bytes", "vm_hwm_bytes",
                                            "swap_free_bytes", "mem_available_bytes", "threads"))
    gaps = [(b-a)/1e6 for a,b in zip(stamps[:-2], stamps[1:-1])]
    require(len(rows) == doc["n_rows"] == doc["effective_parameters"]["n_rows"] and len(rows) > 450
            and all(int(r["pid"]) == doc["pid"] and int(r["start_ticks"]) == doc["start_ticks"]
                    and r["pid_ok"] == "1" and r["proc_gone"] == "0" and float(r["requested_interval_ms"]) == 20
                    and int(r["final_read"]) == (i == len(rows)-1) for i,r in enumerate(rows))
            and min(threads) > 0 and max(threads) == packed["threads_max"]
            and min(rss) > 0 and min(free) >= 0 and free[0]-min(free) <= 2**20
            and t["pre_exit"] <= stamps[-1] > stamps[-2] and min(costs) > 0 and _r7(costs,.95) <= 4e6
            and 0 < min(gaps) and 18 <= _r7(gaps,.5) <= 22 and _r7(gaps,.95) <= 25 and max(gaps) <= 40,
            "RSS identity, interval, final read or swap")
    def complete(begin, end, field):
        vals = [v for a,d,v in zip(stamps,costs,rss) if begin <= a and a+d <= end]
        outside = sum(a >= end or a+d <= begin for a,d in zip(stamps,costs))
        require(data[field+"_coverage"] == dict(complete=len(vals), outside=outside,
                invalid=0, partial=len(rows)-outside-len(vals)), field+" coverage")
        return vals
    startup = complete(0,t["ready_for_input"],"startup")
    steady = complete(t["steady_start"], t["pre_exit"],"steady")
    active = complete(t["steady_start"], t["x_active_end"],"active")
    wait = complete(t["x_active_end"], t["pre_exit"],"waiting")
    require(startup and len(steady) >= 450 and len(active) >= 20, "RSS coverage")
    burst = dict(duration_ns=t["x_active_end"]-t["steady_start"], post_burst_ns=t["pre_exit"]-t["x_active_end"],
                 complete=len(active), rss_median_bytes=_r7(active,.5), rss_p95_bytes=_r7(active,.95))
    stats = dict(rss_median_bytes=_r7(steady,.5), rss_p95_bytes=_r7(steady,.95),
                 rss_sampled_peak_bytes=max(steady), rss_last_bytes=steady[-1])
    require(data["active_burst"] == burst and data["steady_state"]["n_samples"] == len(steady)
            and all(data["steady_state"][k] == v for k,v in stats.items())
            and data["ok"] is True and not data["failures"] and packed["peak_is_sampling_lower_bound"] == 1
            and data["startup_max_is_sampling_lower_bound"] is True
            and data["startup_sampled_max_bytes"] == max(startup)
            and data["vmhwm_final_bytes"] == hwm[-1] == max(hwm) == doc["vm_hwm_bytes"]
            and data["sampled_rss_max_bytes"] == max(rss) and data["rss_last_bytes"] == rss[-1]
            and data["mem_available_min_bytes"] == min(available)
            and doc["steady_rss_median_bytes"] == stats["rss_median_bytes"], "RSS statistics")
    summary = dict(startup_sampled_rss_max_bytes=max(startup), sampled_rss_max_bytes=max(rss),
                   vmhwm_final_bytes=max(hwm), rss_last_bytes=rss[-1], mem_available_min_bytes=min(available),
                   **{"steady_"+k:v for k,v in stats.items()})
    require(all(packed[k] == round(v) for k,v in summary.items()), "packed RSS")
    return dict(**summary, **burst, waiting_samples=len(wait))


def _recovery(ctx, rec):
    """Only a frozen plan may waive the MemAvailable threshold, never the observation."""
    a, b, d = rec["pre_baseline"], rec["post_baseline"], rec["details"]
    require(all(isinstance(s, dict) and type(s.get(k)) is int and s[k] >= 0 for s in (a, b)
                for k in ("mem_available_bytes", "swap_free_bytes", "oom_kill")),
            "recovery counters")
    require(rec["measured_after_child_exit"] is True and rec["recovered"] is True
            and rec["pause_next_round"] is False and d["failure_codes"] == []
            and a["oom_kill"] == b["oom_kill"]
            and a["swap_free_bytes"] - b["swap_free_bytes"] <= 2**20
            and all(type(s["tj_c"]) in (int, float) and math.isfinite(s["tj_c"]) for s in (a, b))
            and b["tj_c"] - a["tj_c"] <= 3, "recovery")
    drop = a["mem_available_bytes"] - b["mem_available_bytes"]
    if "mem_available_policy" not in ctx:
        require("mem_available_policy" not in d and drop <= 32 * 2**20, "legacy MemAvailable recovery")
        return {}
    require(ctx["branch"] == BRANCH and ctx["mem_available_policy"] == "record_only"
            and all("mem_available_mib" not in s for s in (a, b))
            and d.get("mem_available_policy") == "record_only" and not d.get("warning_codes")
            and d["recovered"] is True and d["pause_next_round"] is False
            and d["thresholds"] == dict(max_mem_available_drop_mib=None, max_rss_drift_mib=32,
                                        max_swap_drift_mib=1, max_temp_drift_c=3),
            "MemAvailable policy")
    require(type(d.get("mem_available_drop_bytes")) is int and d["mem_available_drop_bytes"] == drop
            and type(d.get("mem_available_drop_mib")) in (int, float)
            and d["mem_available_drop_mib"] == drop / 2**20, "signed MemAvailable change")
    return dict(mem_available_policy="record_only", mem_available_drop_bytes=drop,
                mem_available_drop_mib=drop / 2**20)


def _recovery_source(raw, result):
    """The formal run seals the parent observation in addition to the V5-format record."""
    rec = document(raw/"post_exit_recovery.json")
    original = document(checked(raw, "worker/recovery_observation.json", None))
    fields = ("measured_after_child_exit", "child_pid", "child_exit_code", "pre_baseline",
              "post_baseline", "recovered", "pause_next_round", "reasons", "details")
    require(ep.canonical_bytes(original) == ep.canonical_bytes(result["post_exit_recovery"])
            == ep.canonical_bytes({name: rec[name] for name in fields}), "recovery observation")


def _startup(folder, key, ctx, refs, mean, kind, seen):
    _, rnd, _, backend, cid = key
    gpu = backend == "trt_accel"
    loader = "trt_host" if gpu else "legacy_checkpoint"
    dep, values = refs[cid,backend]
    doc = document(folder/"memory_startup_row.json")
    rec = document(folder/"post_exit_recovery.json")
    e, p, info = doc["effective_parameters"], doc["memory_startup_row"], doc["precision_info"]
    ident = info["process_identity"]
    pid, ticks = doc["pid"], doc["start_ticks"]
    process = (ident["boot_id"],pid,ticks)
    require(ident["boot_id"] and process not in seen and type(pid) is type(ticks) is int and min(pid,ticks)>0
            and pid == p["pid"] == ident["pid"] == e["child_pid"] == rec["child_pid"]
            and ticks == p["start_ticks"] == ident["start_ticks"] == e["start_ticks"]
            and p["exit_code"] == e["child_exit_code"] == rec["child_exit_code"] == 0, "process identity")
    seen.add(process)
    require(doc["execution_env"] == rec["execution_env"] == "formal" and rec["effective_parameters"] == e
            and all(doc[k] == rec[k] == p[k] == ctx[k] for k in ("r2_id","plan_id"))
            and doc["status"] == rec["status"] == "PASS" and p["status"] == "ok"
            and doc["task_id"] == rec["task_id"] == f"15W__run__plan_b_v01__{KEYS.index(key)+1:02d}"
            and doc["mode"] == rec["mode"] == p["power_mode"] == "15W" and p["kind"] == e["kind"] == kind
            and p["round"] == rnd and p["row_type"] == "asset" and p["attempt"] == 1
            and all((o["backend"],o["config_id"],o["loader_variant"]) == (backend,cid,loader) for o in (p,e,doc))
            and e["virtual_clock"] is False and e["post_exit_recheck"] is True and e["slim_payload_path"] is None
            and (e["window_start"],e["window_count"],e["warmup_windows"],e["warmup_min_seconds"],
                 e["sample_interval_ms"],e["steady_observe_s"]) == (300,50,10,2,20,10), "formal startup identity")
    require(info["loaded_backends"] == [backend] and info["single_backend_enforced"] is True
            and info["threads_actual"] == dep["threads_actual"] and info["asset_identity"] == dep["asset_identity"]
            and e["engine_path"] == (str(ep.JETSON_ROOT/"bundle/engines"/f"{cid}__trt_accel.engine") if gpu else None)
            and e["engine_sha256"] == dep["asset_identity"]["engine_sha256"]
            and doc["v4_prediction_sha256"] == dep["prediction_sha256"] and doc["prediction_ok"] is True,
            "V4 binding")
    _threads(backend, info["threads_actual"], info)
    predictions = _rows(folder/"prediction_check.csv")
    require(len(predictions) == 50 and all(
        (int(r["seq_idx"]),int(r["window_idx"]),r["backend"],r["config_id"],r["loader_variant"],r["is_finite"])
        == (i,300+i,backend,cid,loader,"1") and abs(float(r["pred_range_km"])-values[300+i]) <= 1e-6
        for i,r in enumerate(predictions)), "V4 prediction mismatch")
    for filename, field in (("rss_trace.csv","rss_trace_sha256"), ("phase_events.jsonl","phase_events_sha256")):
        require(ep.sha256_file(folder/filename) == doc[field] == p[field], field)
    events = [json.loads(line, object_pairs_hook=ep._unique_object)
              for line in (folder/"phase_events.jsonl").read_bytes().splitlines()]
    times, summary = _phases(events,doc,predictions,gpu)
    rows = _rows(folder/"rss_trace.csv")
    summary.update(_rss(rows,doc,times))
    summary.update(_recovery(ctx, rec))
    a,b = rec["pre_baseline"], rec["post_baseline"]
    require(a["t_mono_ns"]+a["read_ns"] <= e["launch_ns"] <= int(rows[0]["t_mono_ns"])
            and int(rows[-1]["t_mono_ns"])+int(rows[-1]["read_ns"]) <= b["t_mono_ns"], "recovery")
    _cooldown(document(folder/"thermal.json"), mean, b["t_mono_ns"]+b["read_ns"])
    return summary


def audit_v7(root, ctx, steps, files):
    template, _ = _configs()
    digests = ctx["digests"]
    require(set(digests) == set(ep.REQUIRED_DIGEST_CATEGORIES) | {"engine"}
            and set(digests["code"]) == set(ep.CODE_IDENTITY) | {"snapshot"}
            and all(re.fullmatch("[0-9a-f]{64}",v) for k,v in digests.items() if k != "code")
            and all(re.fullmatch("[0-9a-f]{64}",v) for v in digests["code"].values())
            and digests["engine"] == digests["engines"]
            and all(digests[k] == ep.canonical_sha256(v) for k,v in ep.plan_b_groups(ctx).items())
            and steps["V2"]["probe"]["observed_digests"]["bundle_files"] == ctx["bundle_files"],
            "frozen digest categories")
    require(all(s["verdict"] == "PASS" and not s["failures"] and s["idle_baseline"] == steps["V1"]["idle_baseline"]
                for s in steps.values()) and steps["V3"]["sequence_validation"]["ok"] is True, "step verdict")
    mean = _mean_tj(steps["V1"]["idle_baseline"])
    for step in ("V1","V2","V3","V6"):
        _cooldown(steps[step]["cooldown"], mean, steps[step]["idle_baseline"]["end_ns"])
    sequence = audit_v3(root,steps["V3"],ctx["bundle_files"],files)
    refs, metrics = audit_v4(root,ctx,steps["V4"],files)
    v5 = steps["V5"]
    require(v5["power_exclusion"] == template["power_exclusion"] and len(v5["memory"]) == 4
            and not {"power_check","energy","deploy_loader_equivalence"}.intersection(v5)
            and not any(rel.startswith("raw/power/") for rel in files), "power exclusion or memory routes")
    seen, memory = set(), {}
    for (cid, backend), item, key in zip(ROUTES,v5["memory"],KEYS):
        name = f"{cid}__{backend}"
        prefix = f"raw/memory/{name}/"
        dep = refs[cid,backend][0]
        require((item["config_id"],item["backend"],item["path"]) == (cid,backend,prefix)
                and all(item[k] == dep[k] for k in ("threads_actual","asset_identity"))
                and set(item["files"]) == START_FILES, "V5 identity")
        for fname, digest in item["files"].items():
            require(ep.sha256_file(checked(root,prefix+fname,files)) == digest, "V5 "+fname)
        memory[name] = _startup(root/prefix,key,ctx,refs,mean,"verification",seen)
    require(len(ctx["drills"]) == 8 and all(steps["V6"]["drills"][d]["rejected"] is True for d in ctx["drills"]),
            "V6 drills")
    return dict(v3=sequence, fidelity=metrics, memory=memory, power_exclusion=v5["power_exclusion"])


def audit_segment(data, verification, plan):
    """Audit only a measured segment. The caller verifies the seal and cross-segment prefix."""
    results, spec = document(data/"results.json"), document(data/"job_spec.json")
    ep.validate_plan(plan)
    require(plan == spec["plan"] and plan["kind"] == "formal" and plan["branch"] == BRANCH
            and [t["key"] for t in plan["task_manifest"]["tasks"]] == KEYS
            and spec["execution_env"] == "formal" and spec["fixture_mode"] is False
            and all(results[k] == spec[k] for k in ("job_id","run_id","mode","verification_id","r2_id","plan_id"))
            and results["plan_id"] == plan["plan_id"] and results["r2_id"] == plan["r2_id"]
            and results["budget_exceeded"] is False, "formal segment")
    ctx = dict(plan, mode="15W", verification_id=results["verification_id"],
               dependencies={d["dep_id"]:d["binding"] for d in plan["dependencies"]})
    refs,_ = audit_v4(verification,ctx,document(verification/"raw/V4_evidence.json"),None)
    entries = results["entries"]
    mean = _mean_tj(document(data/"idle_baseline.json"))
    require(entries and len(entries) == results["completed_keys"] and not results["failed_keys"]
            and [e["key"] for e in entries] == spec["keys"][:len(entries)]
            and spec["keys"] == KEYS[-len(spec["keys"]):], "segment keys")
    seen, names = set(), []
    for entry in entries:
        key, result = entry["key"], entry["result"]
        name = ep.key_name(key)
        names.append(name)
        folder = data/"units"/name/"attempt_1"
        require(entry["valid"] is True and entry["status"] == result["status"] == "PASS"
                and entry["attempt"] == result["attempt"] == 1 and result["key"] == key
                and result["execution_env"] == "formal" and result["task"] == plan["task_manifest"]["tasks"][KEYS.index(key)]
                and result["task"]["mode"] == results["mode"] == key[0] == "15W"
                and all(result[k] == results[k] for k in ("run_id","verification_id","r2_id","plan_id"))
                and document(folder/"result.json") == entry and ep.canonical_sha256(result) == entry["result_sha256"],
                "attempt identity")
        raw = folder/"raw"
        for filename in START_FILES:
            require(ep.sha256_file(checked(raw,filename,None)) == result["raw_evidence"][filename]["sha256"],
                    "original "+filename)
        summary = _startup(raw,key,ctx,refs,mean,"run",seen)
        if "mem_available_policy" in plan:
            _recovery_source(raw, result)
        require(result["summary"]["steady_rss_median_bytes"] == summary["steady_rss_median_bytes"]
                and result["effective_parameters"] == document(raw/"memory_startup_row.json")["effective_parameters"]
                and result["cooldown"] == document(raw/"thermal.json") and result["idle_mean_tj_c"] == mean,
                "sealed summary")
    return names
