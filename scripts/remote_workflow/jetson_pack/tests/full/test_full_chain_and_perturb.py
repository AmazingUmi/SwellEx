"""Offline Pilot contract regression, not Jetson results. Run as a module on haiqin."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest

from scripts.remote_workflow.jetson_pack.dispatch import cli as ed, plan as ep
from scripts.remote_workflow.jetson_pack.benchmark import deploy_loader, load_asset_plan
from scripts.remote_workflow.jetson_pack.tests.full.pilot_lab import LocalWire

ROOT = Path(__file__).resolve().parents[5]
PLAN = ROOT / "scripts/remote_workflow/jetson_pack/configs/pilot-plan.json"
SUPPORT = "s5_pressure_3598_4306_f64.npy"
CASES = unittest.TestCase()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def make_bundle(tmp, assets, smoke):
    bundle = tmp / "bundle"
    for name in ("supplementary", "engines", "slim_payloads"):
        (bundle / name).mkdir(parents=True)
    csv_path = bundle / "supplementary/topic11-asset-plan.csv"
    shutil.copyfile(ROOT / "scripts/remote_workflow/jetson_pack/configs/asset-plan.csv", csv_path)
    pressure = bundle / "supplementary" / SUPPORT
    if smoke:
        pressure.write_bytes(b"TEST_ONLY")
    else:
        src = assets / "topic11_work/20261212T171211Z-topic11/bundle_audit/supplementary" / SUPPORT
        pressure.symlink_to(src.resolve(strict=True))
    for row in load_asset_plan(csv_path):
        cid = row["config_id"]
        (bundle / "engines" / f"{cid}__trt_accel.engine").write_text("TEST_ONLY " + cid)
        if not smoke and cid in ("cpk_Q3_sparse", "cpk_Q3_full"):
            ckpt = bundle / row["artifact_relpath"]
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.symlink_to((assets / row["artifact_relpath"]).resolve(strict=True))
            if cid == "cpk_Q3_sparse":
                deploy_loader.export_slim_payload(ckpt, bundle / f"slim_payloads/{cid}.pt", config_row=row)
    return bundle


def verify_recovery(data):
    """Independently check that only the Bartlett MemAvailable drop is advisory."""
    rec = data["post_exit_recovery.json"]
    result = data["pilot_result.json"]
    CASES.assertEqual(result["config_id"], "bartlett_Q3_fixed")
    CASES.assertEqual(rec["task_id"], result["task_id"])
    CASES.assertEqual(rec["status"], "PASS")
    CASES.assertIs(rec["measured_after_child_exit"], True)
    CASES.assertEqual(rec["child_pid"], result["effective_parameters"]["child_pid"])
    CASES.assertEqual(rec["child_exit_code"], 0)
    envelope = {"schema", "task_id", "mode", "execution_env", "r2_id", "plan_id",
                "effective_parameters", "status"}
    evidence = {k: v for k, v in rec.items() if k not in envelope}
    CASES.assertEqual(json.dumps(evidence, sort_keys=True, allow_nan=False),
                      json.dumps(result["post_exit_recovery"], sort_keys=True, allow_nan=False))
    CASES.assertIs(data["memory_startup_row.json"]["trace_analysis"]["ok"], True)
    pre, post = rec["pre_baseline"], rec["post_baseline"]
    for sample in (pre, post):
        for key in ("mem_available_bytes", "swap_free_bytes"):
            CASES.assertIs(type(sample[key]), int)
            CASES.assertGreaterEqual(sample[key], 0)
        CASES.assertIn(type(sample["tj_c"]), (int, float))
        CASES.assertTrue(math.isfinite(sample["tj_c"]))
    mib = 1024**2
    drop = (pre["mem_available_bytes"] - post["mem_available_bytes"]) / mib
    swap = (pre["swap_free_bytes"] - post["swap_free_bytes"]) / mib
    temp = post["tj_c"] - pre["tj_c"]
    CASES.assertLessEqual(temp, 3)
    CASES.assertLessEqual(swap, 1)
    for key in ("vm_rss_bytes", "rss_bytes", "rss_mib"):
        if key in pre or key in post:
            for value in (pre[key], post[key]):
                CASES.assertIn(type(value), (int, float))
                CASES.assertTrue(math.isfinite(value) and value >= 0)
            CASES.assertLessEqual(post[key] - pre[key], 32 if key == "rss_mib" else 32 * mib)
    details = rec["details"]
    CASES.assertEqual(details["failure_codes"], [])
    CASES.assertEqual(details["mem_available_drop_mib"], drop)
    CASES.assertEqual(details["temp_drift_c"], temp)
    CASES.assertEqual(details["swap_used_increase_mib"], swap)
    CASES.assertIs(details["above_original_32_mib"], drop > 32)
    CASES.assertEqual(details["thresholds"]["mem_available_warning_mib"], 40)
    CASES.assertEqual(details["warning_codes"], ["MEM_AVAILABLE_DROP"] if drop > 40 else [])
    for record in (rec, details, result["post_exit_recovery"]):
        CASES.assertIs(record["recovered"], drop <= 40)
        CASES.assertIs(record["pause_next_round"], False)


def verify_raw(task, task_dir, shas, children, smoke):
    """Independent of both the runner and verification.artifacts validators."""
    names = set(task["expected_outputs"]) | {"pilot_result.json"}
    CASES.assertEqual(set(shas), names)
    CASES.assertEqual(len(set(shas.values())), len(names))
    data = {}
    for name in names:
        path = task_dir / name
        CASES.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), shas[name])
        with path.open(encoding="utf-8", newline="") as stream:
            if name.endswith(".csv"):
                data[name] = list(csv.DictReader(stream))
                CASES.assertTrue(all(None not in r and None not in r.values() for r in data[name]))
            elif name.endswith(".jsonl"):
                data[name] = [json.loads(line) for line in stream]
            else:
                data[name] = json.load(stream)
            CASES.assertTrue(data[name], name)
    result = data["pilot_result.json"]
    params = result["effective_parameters"]
    kind = task["experiment_kind"]
    win, cal = task["window_indices"], task["calibration_parameters"]
    equal = CASES.assertEqual
    equal(result["status"], "PASS")
    if not smoke:
        equal(result["fixture_mode"], False)
        CASES.assertFalse(any(c["fixture"] for c in children))
    for key in ("task_id", "mode", "config_id", "backend", "order", "variant", "phase"):
        equal(result[key], task[key], key)
    for child in children:
        for rec in child["loaded"]:
            equal((rec["backend"], rec["config_id"], rec["loader"]),
                  (task["backend"], task["config_id"], "legacy_checkpoint" if task["loader"] == "slim_deploy" and child == children[1] else task["loader"]))
    counts = {k: len(v) for k, v in data.items() if isinstance(v, list)}
    for name, rows in data.items():
        if name.endswith(".csv") and "window_idx" in rows[0]:
            indices = [int(row["window_idx"]) for row in rows]
            if "indices" in win:
                equal(indices[:len(win["indices"])], win["indices"])
                equal(len(indices), len(win["indices"]) + win["contiguous_check_count"])
            else:
                equal(indices, [(win.get("start", 0)+i) % 700 for i in range(len(rows))])
                if "count" in win:
                    equal(len(rows), win["count"])
            for row in rows:
                if "t_begin_ns" in row:
                    wall = (int(row["t_end_ns"]) - int(row["t_begin_ns"])) / 1e6
                    CASES.assertGreater(wall, 0)
                    CASES.assertAlmostEqual(wall, float(row["wall_ms"]), delta=0.0021)
        if name.endswith(".csv") and "t_mono_ns" in rows[0]:
            stamps = [int(r["t_mono_ns"]) for r in rows]
            equal(stamps, sorted(stamps))
    if kind == "hardware_precheck":
        equal(data["mode_check.json"]["cuda_sm_count"], 4)
        equal(params["settle_s_actual"], cal["settle_s"])
        equal(params["idle_s_actual"], cal["idle_s"])
    elif kind in ("memory_startup", "empty_shell"):
        equal(len(children), 3 if task["loader"] == "slim_deploy" and not smoke else 1)
        equal(params["n_rows"], len(data["rss_trace.csv"]))
        equal(params["child_pid"], children[0]["pid"])
        equal(params["child_exit_code"], 0)
        phases = [r["phase"] for r in data["phase_events.jsonl"]]
        CASES.assertLess(phases.index("steady_start"), phases.index("pre_exit"))
        if "post_exit_recovery.json" in data:
            verify_recovery(data)
    elif kind == "pulse_calibration":
        for key in ("pulse_mib", "durations_ms", "repeats", "candidate_intervals_ms"):
            equal(params[key], cal[key])
        count = len(cal["durations_ms"]) * cal["repeats"]
        pulse = "cpu" if task["backend"] == "cpu_pulse" else "gpu"
        if pulse == "cpu":
            count *= len(cal["candidate_intervals_ms"])
        equal(len(data[pulse+"_pulse_calibration.json"][pulse+"_pulses"]), count)
    elif kind in ("observer_aa", "observer_ab"):
        sequence = "AA" if kind == "observer_aa" else cal["pair_order"]
        equal([c["observer"] for c in children], ["off" if ch == "A" else "on" for ch in sequence])
        equal(len({c["pid"] for c in children}), 2)
        for child in children:
            equal(child["requested_windows"], win["count"])
            CASES.assertGreaterEqual(child["forward_calls"], win["count"] + task["warmup_policy"]["windows"])
    elif kind == "timing_resolution":
        probe = data["timing_resolution_probe.json"]
        equal(set(probe["results_by_block_size"]), set(map(str, cal["block_sizes"])))
        equal(probe["repeats"], cal["repeats"])
        if not smoke:
            equal(len(probe["query_sha256"]), 64)
    elif kind == "power_interval":
        for key in ("sandwich_idle_s", "steady_last_s", "cooldown_min_s", "phase_shift_ms"):
            equal(params[key], cal[key])
        for name in ("idle_pre.csv", "idle_post.csv"):
            rows = data[name]
            equal(int(rows[1]["t_mono_ns"])-int(rows[0]["t_mono_ns"]),
                  round(task["telemetry_policy"]["interval_ms"]*1e6))
        if "replay_s" in cal:
            rows = data["replay_1hz_windows.csv"]
            equal(len(rows), cal["replay_s"])
            for a,b in zip(rows, rows[1:]):
                equal(int(b["t_begin_ns"]) - int(a["t_begin_ns"]), 10**9)
                CASES.assertAlmostEqual(float(a["sleep_s"]) + float(a["wall_ms"])/1e3, 1)
            ms = 1000.
        else:
            rows = data["sustained_windows.csv"]
            equal(int(rows[-1]["t_end_ns"])-int(rows[0]["t_begin_ns"]), round(cal["sustained_s"]*1e9))
            ms = math.fsum(float(r["wall_ms"]) for r in rows)/len(rows)
        # Constant voltage/current in the isolated sysfs adapter gives an analytic oracle.
        CASES.assertAlmostEqual(result["power"]["total_mj_per_window"], 7.22 * ms, delta=0.01)
    return dict(effective_parameters=params, observed_counts=counts, observed_call_trace=children)


def drive(tmp, bundle, plan, mode, out, smoke, *, perturbed=False, stop_after=None):
    plan_path = tmp / "pilot-plan.json"
    save(plan_path, plan)
    wire = LocalWire(tmp / "board", mode, smoke=smoke, out=out)
    selection = ["--stop-after-phase", stop_after] if stop_after else ["--include-conditional"]
    rc = ed.main(["verification", "--plan",str(plan_path), "--profile", "pilot", "--mode", mode,
                  "--bundle-dir", str(bundle), *selection],
                 device_factory=lambda *_a, **_k: wire, project_root=tmp)
    CASES.assertEqual(rc, 0)
    phases = ep.PILOT_PHASES[:ep.PILOT_PHASES.index(stop_after)+1] if stop_after else None
    tasks = ep.expand_tasks(plan, mode, profile="pilot", phases=phases, include_conditional=not stop_after)
    CASES.assertEqual([call["task"] for call in wire.calls], tasks)
    layout = ep.OutputLayout(tmp, plan["r2_id"])
    records = []
    for task, payload in zip(tasks, wire.calls):
        key = task["task_id"]
        shas, status = wire.results[key]
        CASES.assertEqual(status, "PASS")
        task_dir = layout.pilot_dir(payload["pilot_id"]) / "tasks" / key
        CASES.assertEqual(payload["call_timeout_s"], task["max_seconds"])
        CASES.assertEqual(payload["budget_total_s"], plan["budget"]["total_max_s_by_mode"][mode])
        if plan["budget"].get("cumulative_policy") == "record_only":
            CASES.assertIsNone(payload["remaining_budget_s"])
            CASES.assertEqual(payload["per_item_max_s"], task["max_seconds"])
        try:
            obs = verify_raw(task, task_dir, shas, wire.children.get(key, []), smoke)
        except Exception as exc:
            raise AssertionError(f"{key}: {exc}") from exc
        record = {k:task[k] for k in ("task_id","mode","phase","experiment_kind","expected_outputs")}
        record.update(plan_parameters=task, dispatch_parameters=payload["task"], runner_parameters={
            k:payload[k] for k in ("call_timeout_s","budget_total_s","plan_id","fixture_mode")},
            actual_outputs=sorted(shas), parameter_differences=[], validation_status="SMOKE" if smoke else "OFFLINE_PASS",
            **obs)
        dest = out / "integration/execution_trace" / ("perturb" if perturbed else "baseline") / key
        save(dest/"trace.json", {**record, "sha256s": shas, "TEST_ONLY": True})
        for name in shas:
            shutil.copyfile(task_dir/name, dest/name)
        if mode == "15W" and not perturbed and task["phase"] == "P1":
            shutil.copyfile(wire.root / "work/pilot" / payload["pilot_id"] / key / "pilot_task.done.json",
                            dest / "pilot_task.done.json")
            shutil.copyfile(task_dir.parent.parent / "pilot_materials.json", dest.parent / "15W.pilot_materials.json")
        records.append(record)
    return records


def mutations(plan):
    alt = copy.deepcopy(plan)
    tasks = alt["task_manifest"]["tasks"]
    selected = []
    for kind in ("observer_ab","power_interval","pulse_calibration","timing_resolution"):
        t = next(t for t in tasks if t["mode"] == "15W" and t["experiment_kind"] == kind)
        selected.append(t)
    ab,power,pulse,resolution = selected
    ab["window_indices"]["count"] = 173
    ab["calibration_parameters"]["pair_order"] = ab["order"] = "BA"
    power["telemetry_policy"]["interval_ms"] = 125.
    power["calibration_parameters"].update(sustained_s=9., steady_last_s=7.)
    pulse["calibration_parameters"].update(pulse_mib=64, durations_ms=[30, 55, 220])
    resolution["calibration_parameters"].update(block_sizes=[13, 23], repeats=4)
    for task in selected:
        task["max_seconds"] -= 1
    alt["budget"]["total_max_s_by_mode"]["15W"] -= 10
    # Keep the full dependency closure of the mutated probes.
    by_id = {t["task_id"]: t for t in tasks}
    include = {t["task_id"] for t in selected}
    for t in selected:
        for key in t["dependencies"]:
            if key in by_id and key not in include:
                include.add(key)
                selected.append(by_id[key])
    selected = [t for t in tasks if t["task_id"] in include]

    alt["task_manifest"]["tasks"] = selected
    alt["plan_id"] = ep.compute_plan_id(alt)
    return ep.validate_plan(alt)


def linux_power_checks(tmp, bundle, plan, out):
    """Real independent collector and CPK worker with isolated sysfs signals."""
    wire = LocalWire(tmp, "15W", real_time=True, out=out)
    tasks = ep.expand_tasks(plan, "15W", profile="pilot", include_conditional=True)
    for variant in ("sustained_50ms", "replay1hz_50ms"):
        task = copy.deepcopy(next(t for t in tasks if t["variant"] == variant))
        replay = variant.startswith("replay")
        cal = task["calibration_parameters"]
        cal.update(sandwich_idle_s=.5, steady_last_s=3., cooldown_min_s=1.)
        if replay:
            cal["replay_s"] = task["window_indices"]["count"] = 3
        else:
            cal["sustained_s"] = 2.
        task["warmup_policy"].update(windows=3, min_seconds=0.)
        task["task_id"] = "TEST_ONLY_" + variant
        proof = wire.pilot_collect(dict(mode="15W", task=task, r2_id="test-only",
                                        pilot_id="offline-linux-clock", plan_id=ep.canonical_sha256(task),
                                        fixture_mode=False, execution_env="pilot", bundle_dir=str(bundle)))
        outputs = proof["output_payloads"]
        params = json.loads(outputs["pilot_result.json"])["effective_parameters"]
        CASES.assertFalse(params["virtual_clock"])
        CASES.assertNotEqual(params["collector_pid"], params["worker_pid"])
        file_name = "replay_1hz_windows.csv" if replay else "sustained_windows.csv"
        windows = list(csv.DictReader(outputs[file_name].splitlines()))
        if replay:
            CASES.assertEqual(len(windows), 3)
            for left,right in zip(windows,windows[1:]):
                CASES.assertGreaterEqual(int(right["t_begin_ns"])-int(left["t_begin_ns"]), 999_000_000)
        else:
            CASES.assertGreaterEqual(int(windows[-1]["t_end_ns"])-int(windows[0]["t_begin_ns"]), 1_999_000_000)
        dest = out/"integration/execution_trace/linux_clock"/variant
        save(dest/"test_only.json", dict(test_only=True, task=task, sha256s=proof["sha256s"]))
        for name, raw in outputs.items():
            CASES.assertEqual(hashlib.sha256(raw.encode()).hexdigest(), proof["sha256s"][name])
            (dest/name).write_text(raw)
    wire.close()


def run(out, assets, smoke=False):
    if not __debug__:
        raise RuntimeError("Run tests without Python -O")
    plan = ep.load_plan(PLAN)
    alt = mutations(plan)
    with tempfile.TemporaryDirectory(prefix="pilot-lab-") as tmp_str:
        tmp = Path(tmp_str)
        bundle = make_bundle(tmp, assets, smoke)
        if not smoke:
            linux_power_checks(tmp / "wall_clock", bundle, plan, out)
        records = []
        for mode in ("15W","10W"):
            records.extend(drive(tmp / mode, bundle, plan, mode, out, smoke))
        CASES.assertEqual(len({r["task_id"] for r in records}), 83)
        perturb = drive(tmp / "perturb", bundle, alt, "15W", out, smoke, perturbed=True)
        save(out/"integration/parameter_perturbation.json", perturb)
    dest = out / "pilot" / "task_parameter_trace.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        for r in records:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v for k,v in r.items()})
    print("OFFLINE", "SMOKE" if smoke else "PASS", "83 tasks +",len(perturb),"perturbed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--assets",type=Path,default=Path("/mnt/SDD/project/SwellEx_validation"))
    args = parser.parse_args()
    run(args.out.resolve(), args.assets.resolve())
