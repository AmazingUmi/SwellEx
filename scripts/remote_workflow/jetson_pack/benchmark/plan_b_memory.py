"""15 W Q3 measurement gates shared by the pilot, verification and collection workers."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time

from scripts.remote_workflow.jetson_pack.benchmark import sha256_file
from scripts.remote_workflow.jetson_pack.measurement import memory_probe as mp
from scripts.remote_workflow.jetson_pack.measurement.timing_core import quantile_r7

BRANCH = "plan_b_v01"
ROUTES = [(cid, backend) for cid in ("cpk_Q3_full", "cpk_Q3_sparse") for backend in ("cpu1", "trt_accel")]
REQUIRED = {"rss_trace.csv", "phase_events.jsonl", "prediction_check.csv", "memory_startup_row.json",
            "post_exit_recovery.json"}


def selected(req):
    return (req.get("plan") or {}).get("branch") == BRANCH


def require(condition, message):
    if not condition:
        raise ValueError("E_PLAN_B_MEMORY: " + message)


def _temperature():
    from scripts.remote_workflow.jetson_pack.benchmark import runner
    zones = runner.discover_thermal_zones()
    def read():
        tj = runner.read_tj_c(zones)
        require(tj is not None and math.isfinite(tj), "missing Tj")
        return tj
    return read


def idle_baseline():
    read = _temperature()
    start = time.monotonic_ns()
    time.sleep(60)
    idle = time.monotonic_ns()
    samples = []
    while time.monotonic_ns() - idle < 30_000_000_000:
        samples.append([time.monotonic_ns(), read()])
        time.sleep(0.2)
    require(len(samples) > 1, "idle coverage")
    return dict(settle_start_ns=start, idle_start_ns=idle, end_ns=time.monotonic_ns(), samples=samples,
                mean_tj_c=math.fsum(row[1] for row in samples) / len(samples))


def cooldown(baseline):
    target = baseline["mean_tj_c"] + 3
    require(math.isfinite(target), "idle temperature")
    read = _temperature()
    start = time.monotonic_ns()
    samples = []
    while True:
        tj = read()
        now = time.monotonic_ns()
        elapsed = (now - start) / 1e9
        samples.append([now, tj])
        if 30 <= elapsed <= 120 and tj <= target:
            return dict(start_ns=start, end_ns=now, samples=samples, elapsed_s=elapsed, target_c=target)
        if elapsed >= 120:
            raise TimeoutError(f"E_COOLDOWN_OVERRUN: Tj={tj}, target={target}, elapsed={elapsed}")
        time.sleep(0.2)


def check_task(task):
    route = (task["config_id"], task["backend"])
    loader = "legacy_checkpoint" if task["backend"] == "cpu1" else "trt_host"
    require(route in ROUTES and task["experiment_kind"] == "memory_startup", "route")
    require(task["loader"] == loader, "loader requires separate validation with manifests and payload")
    require(REQUIRED <= set(task["expected_outputs"]), "missing startup outputs")
    win, warm = task["window_indices"], task["warmup_policy"]
    require((win["start"], win["count"], warm["windows"], warm["min_seconds"],
             task["telemetry_policy"]["interval_ms"], task["calibration_parameters"]["steady_observe_s"])
            == (300, 50, 10, 2, 20, 10), "frozen window and sampling")


def check_threads(threads, backend):
    from scripts.remote_workflow.jetson_pack.benchmark import plan_b_verification
    plan_b_verification.check_threads(backend, threads)


def service_identity(torch, frontend, backend):
    """Capture the stack after all runtime libraries have loaded, before teardown."""
    from scripts.remote_workflow.jetson_pack.benchmark.plan_b_verification import thread_identity
    service = {"cpu_shell": "cpu1", "trt_shell": "trt_accel"}.get(backend, backend)
    stack = {"frontend_class": type(frontend).__name__, "device": "cpu"}
    if service == "trt_accel":
        import tensorrt
        stack.update(device=torch.cuda.get_device_name(), cuda_version=torch.version.cuda,
                     tensorrt_version=str(tensorrt.__version__))
    return dict(service_stack=stack, threads_actual=thread_identity(service))


def match_control(info, control, task):
    cpu = task["backend"] == "cpu1"
    require(control["backend"] == ("cpu_shell" if cpu else "trt_shell")
            and control["loader_variant"] == task["loader"] and control["status"] == "PASS",
            "wrong shell control")
    for key in ("service_stack", "threads_actual"):
        require(info[key] == control["precision_info"][key], "shell mismatch: " + key)


def sampling(rows):
    ts = [r["t_mono_ns"] for r in rows if not r["final_read"]]
    require(len(ts) >= 2 and all(r["read_ns"] > 0 for r in rows)
            and sum(bool(r["final_read"]) for r in rows) == 1 and rows[-1]["final_read"], "missing trace")
    intervals = [(b - a) / 1e6 for a, b in zip(ts, ts[1:])]
    require(0 < min(intervals) and 18 <= quantile_r7(intervals, .5) <= 22
            and quantile_r7(intervals, .95) <= 25 and max(intervals) <= 40
            and quantile_r7([r["read_ns"] for r in rows], .95) <= 4_000_000, "RSS interval or read cost")


def check_capture(child, rows, events, pid, ticks, backend, *, shell=False):
    info = child["precision_info"]
    ident = info["process_identity"]
    require(ident["boot_id"] and (ident["pid"], ident["start_ticks"]) == (pid, ticks) and ticks
            and rows and all(r["pid"] == pid and r["start_ticks"] == ticks and r["pid_ok"] and not r["proc_gone"]
                             for r in rows) and rows[-1]["final_read"] and all(e["pid"] == pid for e in events),
            "PID, start_ticks or final read")
    require(child["status"] == "PASS" and child["backend"] == backend and info["single_backend_enforced"]
            and info["loaded_backends"] == [backend], "worker exit or loader")
    service = {"cpu_shell":"cpu1", "trt_shell":"trt_accel"}.get(backend, backend)
    check_threads(info["threads_actual"], service)
    sampling(rows)
    stamps = [e["t_mono_ns"] for e in events]
    require(all(a < b for a, b in zip(stamps, stamps[1:])), "non-monotone phases")
    by_name = {}
    for event in events:
        by_name.setdefault(event["phase"], []).append(event)
    def one(name):
        seq = by_name.get(name, ())
        require(len(seq) == 1, "missing or repeated " + name)
        return seq[0]
    def stamp(name):
        return one(name)["t_mono_ns"]
    def complete(a, b):
        begin, end = stamp(a), stamp(b)
        return [r["vm_rss_bytes"] for r in rows if mp.sample_coverage(r, begin, end) == "complete"]
    steady = complete("steady_start", "pre_exit")
    require(rows[-1]["t_mono_ns"] >= stamp("pre_exit")
            and len(steady) >= 450 and stamp("pre_exit") - stamp("steady_start") >= 10_000_000_000,
            "steady observation")
    if shell:
        require(info["frontend"] == "q3_scm" and (service == "cpu1" or info["runtime_alive_at_pre_exit"]),
                "shell stack")
        return shell_observation(steady, service)
    order = ["process_start","interpreter_ready","framework_import","x_load_start","ready_for_input",
             "x_cold_reset","first_window_start","first_window_end","x_warmup_start","x_warmup_end",
             "x_reset","x_steady_seed","steady_start","x_active_end","pre_exit"]
    require([e["phase"] for e in events if e["phase"] in order] == order, "phase order")
    require(all(one(name)["detail"]["window_idx"] == 300 for name in
                ("x_cold_reset","first_window_start","first_window_end","x_steady_seed"))
            and one("x_cold_reset")["detail"]["snapshots"] == 17, "cold or seed")
    require(stamp("x_warmup_end") - stamp("x_warmup_start") >= 2_000_000_000
            and one("x_warmup_end")["detail"]["windows"] >= 10, "warmup")
    require(complete("process_start","ready_for_input") and len(complete("steady_start","x_active_end")) >= 20,
            "startup or active RSS coverage")
    updates = [(e["phase"], e["detail"]["seq_idx"], e["detail"]["window_idx"]) for e in events
               if e["phase"] in ("x_predict_start","x_predict_end")
               and stamp("steady_start") < e["t_mono_ns"] < stamp("x_active_end")]
    require(updates == [(phase,i,300+i) for i in range(1,50) for phase in ("x_predict_start","x_predict_end")],
            "49 updates")
    starts = [one("first_window_start"), *by_name["x_predict_start"]]
    ends = [one("first_window_end"), *by_name["x_predict_end"]]
    require(len(starts) == len(ends) == 50 and all(
        e["detail"]["sync"] == ("cuda" if service == "trt_accel" else "cpu")
        and s["t_mono_ns"] <= e["detail"]["counter_start_ns"] < e["detail"]["counter_end_ns"] <= e["t_mono_ns"]
        for s, e in zip(starts, ends)), "timing or synchronization")


def shell_observation(steady, service):
    spread = max(steady) - min(steady)
    require(service != "cpu1" or spread <= .05*128*2**20, "shell fluctuation")
    return dict(complete=len(steady), rss_range_bytes=spread, rss_median_bytes=quantile_r7(steady, .5),
                rss_sampled_peak_bytes=max(steady))


def verify_predictions(req, v_root: Path, task, row, predictions):
    """Join only the successful V4 step of this verification, never an R1 latency CSV."""
    check_task(task)
    path = v_root / "steps/V4/V4_evidence.json"
    v4 = json.loads(path.read_bytes())
    state_path = v_root.parents[2] / "records/verification" / v_root.name / "steps/V4/job_state.json"
    state = json.loads(state_path.read_bytes())
    require(state["outputs"][path.name] == sha256_file(path) and state["verdict"] == "PASS"
            and state["exit_code"] == 0 and v4["step"] == "V4"
            and all(req[k] == v4[k] for k in ("verification_id","r2_id","plan_id","mode")), "V4 step")
    cid, backend = task["config_id"], task["backend"]
    matching = [d for d in v4["dependencies"] if d["config_id"] == cid and d["backend"] == backend]
    require(len(matching) == 1 and matching[0]["status"] == "PASS", "V4 dependency")
    dep = matching[0]
    info = row["precision_info"]
    check_threads(info["threads_actual"], backend)
    require(info["asset_identity"] == dep["asset_identity"] and info["threads_actual"] == dep["threads_actual"],
            "V4 binding")
    rel = f"raw/fidelity/{cid}__{backend}.csv"
    ref = v_root / rel
    require(dep["prediction_file"] == rel and ref.resolve() == ref
            and sha256_file(ref) == dep["prediction_sha256"], "V4 predictions digest")
    with ref.open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    require([int(r["window_idx"]) for r in rows] == list(range(700)) and len(predictions) == 50, "V4 windows")
    for i, p in enumerate(predictions):
        require((int(p["seq_idx"]), int(p["window_idx"]), p["config_id"], p["backend"], p["loader_variant"])
                == (i,300+i,cid,backend,task["loader"]) and int(p["is_finite"]) == 1
                and abs(float(p["pred_range_km"]) - float(rows[300+i]["pred_range_km"])) <= 1e-6,
                f"V4 mismatch at {300+i}")
    return dep["prediction_sha256"]
