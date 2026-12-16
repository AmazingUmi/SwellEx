"""Run the independent P3 plan through LocalWire on haiqin. No Jetson transport."""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile

from scripts.remote_workflow.jetson_pack.verification import artifacts as ea
from scripts.remote_workflow.jetson_pack.benchmark import sha256_file
from scripts.remote_workflow.jetson_pack.tests.full.test_full_chain_and_perturb import (
    ROOT, SUPPORT, LocalWire, ed, ep, save, verify_raw,
)

PLAN = ROOT / "scripts/remote_workflow/jetson_pack/configs/pilot-plan-15w-p3-v2.5.json"
PREVIOUS = ROOT / "scripts/remote_workflow/jetson_pack/configs/pilot-plan-15w-p2-v2.4.json"
CANDIDATES = [{"windows": 20, "min_seconds": 5}, {"windows": 100, "min_seconds": 10}]
FOLLOWUP = [0, 1, 2, 5, 10, 20, 30, 45, 60, 90, 120]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lab_bundle(tmp, assets, plan, out):
    """Bind the real S5 input and config rows. No historical pilot output or model checkpoint is read."""
    bundle = tmp / "bundle"
    (bundle / "supplementary").mkdir(parents=True)
    (bundle / "engines").mkdir()
    (bundle / "supplementary" / SUPPORT).symlink_to(
        (assets / "topic11_work/20261212T171211Z-topic11/bundle_audit/supplementary" / SUPPORT).resolve(strict=True))
    shutil.copyfile(ROOT / "scripts/remote_workflow/jetson_pack/configs/asset-plan.csv", bundle / "supplementary/topic11-asset-plan.csv")
    inputs = {f"supplementary/{name}": sha256_file(bundle / "supplementary" / name)
              for name in (SUPPORT, "topic11-asset-plan.csv")}
    for name, digest in inputs.items():
        assert plan["confirmation"]["p3_files"][name] == digest, name
    engines = {}
    for config in ("cpk_Q3_sparse", "ld_Q3_full"):
        name = f"engines/{config}__trt_accel.engine"
        (bundle / name).write_text("TEST_ONLY " + config)
        engines[name] = sha(bundle / name)
    save(out / "lab_inputs.json", dict(test_only=True, inputs=inputs, placeholder_engines=engines))
    return bundle


def check_plan(plan):
    assert plan["kind"] == "pilot" and plan["modes"] == ["15W"]
    assert plan["budget"]["cumulative_policy"] == "record_only"
    tasks = plan["task_manifest"]["tasks"]
    previous = read(PREVIOUS)
    assert plan["confirmation"]["source_plan_id"] == previous["plan_id"]
    assert plan["confirmation"]["parameters_sha256"] == sha(PLAN.with_name("recommended_parameters.json"))
    source = previous["task_manifest"]["tasks"]
    seen = set()
    for i, (task, number) in enumerate(zip(tasks, (1, 2, 3, 4, 5, 6, 27, 26, 25, 14, 41), strict=True)):
        original = source[number - 1]
        assert task["phase"] == "P3" and task["tier"] != "conditional"
        assert task["task_id"].startswith("15W__P3__v25_") and task["task_id"] not in seen
        assert task["dependencies"] == [tasks[i - 1]["task_id"] if i else "mode_hw_check"]
        seen.add(task["task_id"])
        for key in ("experiment_kind", "mode", "backend", "config_id", "loader", "expected_outputs",
                    "warmup_policy", "max_seconds"):
            assert task[key] == original[key], (i, key)
        windows = dict(original["window_indices"])
        calibration = dict(original["calibration_parameters"])
        telemetry = dict(original["telemetry_policy"])
        if i >= 6:
            windows["start"] = 300
        if 6 <= i <= 8:
            calibration["candidate_warmups"] = CANDIDATES
            telemetry["record_ina"] = True
        assert task["telemetry_policy"] == telemetry
        assert task["window_indices"] == windows and task["calibration_parameters"] == calibration, i
    assert tasks[-1]["calibration_parameters"]["recovery_followup_s"] == FOLLOWUP
    assert tasks[-1]["post_exit_recheck"] is True
    return tasks


def cli(plan, bundle, *, mode="15W", phase="P3"):
    return ["verification", "--plan", str(plan), "--profile", "pilot", "--mode", mode,
            "--bundle-dir", str(bundle), "--phase", phase]


def collect(tmp, out, plan, bundle):
    wire = LocalWire(tmp / "board", "15W", out=out, rpc_dir=out / "rpc")
    controller = tmp / "controller"
    try:
        rc = ed.main(cli(out / "plan.json", bundle), device_factory=lambda *a, **kw: wire,
                     project_root=controller)
    finally:
        # Preserve incomplete attempts too, including the worker's unformatted traces.
        if wire.child_log.is_file():
            shutil.copyfile(wire.child_log, out / "workers.jsonl")
        requests = []
        for call in wire.calls:
            path = out / "rpc" / call["task"]["task_id"] / "request.json"
            if path.is_file():
                requests.append(read(path))
        save(out / "requests.json", requests)
        for path in ep.OutputLayout(controller, plan["r2_id"]).pilot_root().glob("*-pilot-15W-*"):
            if path.is_dir():
                shutil.copytree(path, out / "pilot")
        for path in (wire.root / "work/pilot").glob("*-pilot-15W-*"):
            if path.is_dir():
                shutil.copytree(path, out / "board_raw")
    assert rc == 0, f"LocalWire failed with exit {rc}, see {out}"
    return wire


def check_worker(task, board, params, children):
    raw = board / "_raw_work"
    assert raw.is_dir()
    kind = task["experiment_kind"]
    if kind == "hardware_precheck":
        assert not children
        return
    if task["backend"] == "cpu_pulse":
        events = list(raw.glob("cpu_iv_*/*.phase_events.jsonl"))
        assert not children and len(events) == 27
        assert all(path.with_name(path.name + ".final_ack").is_file() for path in events)
        return
    child, = children
    assert child["test_only"] and child["virtual_clock"] is params["virtual_clock"]
    if kind == "warmup_traj":
        verdict = read(board / "warmup_verdict.json")
        timed, exported = rows(raw / "warmup_worker/per_window.csv"), rows(board / "per_window.csv")
        assert child["worker"] == "_worker-r2-latency" and child["pid"] == params["worker_pid"]
        assert params["window_start"] == 300 and params["virtual_clock"] is True
        count = task["window_indices"]["count"]
        assert child["requested_windows"] == len(timed) == verdict["trajectory_windows"] == count
        worker = read(raw / "warmup_worker/worker_evidence.json")
        assert all(worker[k] == v for k, v in verdict["worker"].items())
        assert worker["frontend_kind"] == child["frontend_kind"] == (
            "q3_scm" if task["config_id"] == "cpk_Q3_sparse" else "ld_native")
        prefills = [[0, 300], [400, 0], [1100, 0]] if worker["frontend_kind"] == "q3_scm" else []
        assert [[e["seq_idx"], e["window_idx"]] for e in worker["prefill_events"]] == prefills
        assert child["frontend_prefills"] == prefills
        assert child["frontend_windows"] == [(300 + i) % 700 for i in range(count)]
        for i, (source, row) in enumerate(zip(timed, exported, strict=True)):
            assert int(source["seq"]) == int(row["seq_idx"]) == i
            assert int(source["window_idx"]) == int(row["window_idx"]) == (300 + i) % 700
            assert int(source["wrap"]) == int(row["wrap_flag"]) == int((300 + i) % 700 == 0)
            for key in ("begin", "end"):
                assert source[f"t_mono_{key}_ns"] == row[f"t_{key}_ns"]
        assert verdict["trajectory_span_s"] < 15 and verdict["selected_warmup"] is None
        assert [c["candidate"] for c in verdict["candidate_verdicts"]] == CANDIDATES
        for c in verdict["candidate_verdicts"]:
            assert c["verdict"]["status"] == "insufficient"
            assert c["verdict"]["p99_converged"] is None and not c["verdict"]["freq_attribution_allowed"]
        return
    capture = read(raw / "parent_capture.json")
    assert capture["child_pid"] == child["pid"] and capture["child_exit_code"] == 0
    assert not capture["sampler_error"] and not capture["error"]
    assert {"parent_samples.jsonl", "phase_events.jsonl", "phase_events.jsonl.final_ack",
            "handshake/worker_ready.json", "handshake/observer_attached.json"} <= capture["sha256s"].keys()
    for name, digest in capture["sha256s"].items():
        assert sha(raw / name) == digest
    if kind == "memory_startup":
        assert params["window_start"] == 300 and params["window_count"] == task["window_indices"]["count"]
        assert params["sample_interval_ms"] == task["telemetry_policy"]["interval_ms"]
        assert params["steady_observe_s"] == task["calibration_parameters"]["steady_observe_s"]
        warm = task["warmup_policy"]["windows"]
        assert child["frontend_kind"] == "q3_scm"
        assert child["frontend_prefills"] == [[0, 300], [1, 300], [1 + warm, 300]]
        assert child["frontend_windows"] == [300, *range(300, 300 + warm), *range(300, 300 + params["window_count"])]
        events = [json.loads(line) for line in (raw / "phase_events.jsonl").read_text().splitlines()]
        phases = [e["phase"] for e in events]
        assert phases.index("x_cold_reset") < phases.index("first_window_start")
        assert phases.index("x_warmup_end") < phases.index("x_steady_seed") < phases.index("steady_start")
        for name in ("x_cold_reset", "x_steady_seed"):
            assert events[phases.index(name)]["detail"]["window_idx"] == 300
        for i, p in enumerate(rows(board / "prediction_check.csv")):
            assert int(p["seq_idx"]) == i and int(p["window_idx"]) == 300 + i
            assert (p["backend"], p["config_id"], p["loader_variant"]) == (
                task["backend"], task["config_id"], task["loader"])
    if task["config_id"] == "bartlett_Q3_fixed":
        trace = read(board / "memory_startup_row.json")["recovery_trace"]
        snapshots = [read(raw / "system_before.json")] + [read(raw / f"system_after_{i:03}.json") for i in FOLLOWUP]
        assert trace["virtual_clock"] is True and trace["snapshots"] == snapshots
        assert [s["offset_s"] for s in snapshots] == [-1, *FOLLOWUP]
        assert read(raw / "recovery_observation.json") == read(board / "pilot_result.json")["post_exit_recovery"]


def check_chain(out, plan, tasks, wire):
    pilot = out / "pilot"
    summary = read(pilot / "pilot_materials.json")
    ids = [t["task_id"] for t in tasks]
    assert summary["status"] == "PILOT" and not summary["errors"] and summary["stop_reason"] is None
    assert summary["execution_env"] == "pilot" and summary["phases_requested"] == ["P3"]
    review = summary["p3_review"]
    assert review["status"] == "OFFLINE_ONLY"
    assert review["formal_credential"] is False and review["automatic_reselection"] is False
    assert review["parameters_sha256"] == plan["confirmation"]["parameters_sha256"]
    assert review["source_pilot_id"] == plan["confirmation"]["source_pilot_id"]
    assert review["power_interval_ms"] is None and review["replay_interval_ms"] is None
    assert review["warmup"] == {tid: dict(primary="insufficient", control="insufficient") for tid in ids[6:9]}
    assert all(summary[k] is False for k in ("physical_pilot", "formal_credential", "authorizes_real_device",
                                             "simulated", "include_conditional"))
    assert summary["plan_id"] == plan["plan_id"] and summary["r2_id"] == plan["r2_id"]
    assert summary["expected_task_count"] == 11 and not summary["stopped_task_ids"]
    assert summary["accepted_task_ids"] == summary["dispatched_task_ids"] == ids
    assert summary["task_statuses"] == dict.fromkeys(ids, "PASS") and not summary["legal_skipped_task_ids"]
    assert summary["hard_cap_s"] is None and summary["budget"]["within_cap"] is None
    assert summary["total_elapsed_s"] == summary["elapsed_s"] and summary["prior_elapsed_s"] == 0
    assert [r["task_id"] for r in rows(pilot / "pilot_expected.csv")] == ids
    assert [r["task"] for r in wire.calls] == tasks
    assert set(p.name for p in (out / "board_raw").iterdir()) == set(ids)
    assert set(p.name for p in (pilot / "tasks").iterdir()) == set(ids)
    assert read(out / "rpc/probe/reply.json") == read(pilot / "probe_reply.json")
    for task, req, rec in zip(tasks, read(out / "requests.json"), summary["material"]["tasks"], strict=True):
        tid = task["task_id"]
        board, dest = out / "board_raw" / tid, pilot / "tasks" / tid
        assert req["task"] == task and req["pilot_id"] == summary["pilot_id"] and req["plan_id"] == plan["plan_id"]
        assert req["fixture_mode"] is False and not req.get("physical_pilot")
        assert req["virtual_clock"] is (task["experiment_kind"] != "pulse_calibration")
        assert req["budget_total_s"] is None and req["remaining_budget_s"] is None
        assert req["call_timeout_s"] == req["per_item_max_s"] == task["max_seconds"]
        assert summary["artifact_validations"][tid]["ok"] is True
        reply = read(out / "rpc" / tid / "reply.json")
        payloads = reply.pop("output_payloads")
        assert reply == rec and rec["task_id"] == tid and rec["physical_pilot"] is False
        marker = read(board / "pilot_task.done.json")
        assert marker == rec["done"] and marker["task_id"] == tid and marker["pilot_id"] == req["pilot_id"]
        assert set(marker["files"]) == set(payloads) == set(rec["sha256s"])
        for name, digest in rec["sha256s"].items():
            data = (board / name).read_bytes()
            assert data == (dest / name).read_bytes() == payloads[name].encode("utf-8")
            assert marker["files"][name] == dict(sha256=digest, size=len(data))
        children = wire.children.get(tid, [])
        report = verify_raw(task, dest, rec["sha256s"], children, False)
        params = report["effective_parameters"]
        assert params == rec["effective_parameters"] and params["virtual_clock"] is req["virtual_clock"]
        check_worker(task, board, params, children)
    return summary


def cli_controls(tmp, out, bundle):
    """Replay a single negative response. The controller cannot call a real worker here."""
    controls = []
    for name, path, mode, phase, fault in (
        ("wrong_mode", PLAN, "10W", "P3", None),
        ("wrong_phase", PLAN, "15W", "P2", None),
        ("legacy_p3", PREVIOUS, "15W", "P3", None),
        ("item_timeout", PLAN, "15W", "P3", "E_PILOT_ITEM_BUDGET"),
        ("mandatory_skip", PLAN, "15W", "P3", "E_LEGAL_SKIP_UNJUSTIFIED"),
    ):
        calls = []

        class RejectDevice:
            def close(self):
                pass

            def probe(self, **kw):
                assert fault, name
                return read(out / "pilot/probe_reply.json")

            def pilot_collect(self, payload):
                assert fault and not calls
                calls.append(payload["task"]["task_id"])
                reply = read(out / "rpc" / calls[0] / "reply.json")
                if fault == "E_PILOT_ITEM_BUDGET":
                    reply["elapsed_s"] = payload["per_item_max_s"] + 1
                else:
                    reply.update(status="LEGAL_SKIP", legal_skip_reason="TEST_ONLY")
                return reply

        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            rc = ed.main(cli(path, bundle, mode=mode, phase=phase), device_factory=lambda *a, **kw: RejectDevice(),
                         project_root=tmp / name)
        reason = errors.getvalue().strip()
        assert rc == ed.EXIT_FAIL and reason and len(calls) == int(bool(fault)), (name, rc, reason)
        if fault:
            assert fault in reason, reason
            material, = (tmp / name).rglob("pilot_materials.json")
            failed = read(material)
            assert failed["dispatched_task_ids"] == calls and not failed["accepted_task_ids"]
            assert len(failed["stopped_task_ids"]) == 10 and failed["p3_review"]["status"] == "INCOMPLETE"
            save(out / "negative" / name / "pilot_materials.json", failed)
        else:
            assert ("E_PLAN_MODE" if name == "wrong_mode" else "E_PHASE_PREREQUISITE") in reason, reason
        controls.append(dict(name=name, rejected=True, reason=reason, calls=calls))
    return controls


def artifact_controls(out, tasks):
    """Re-sign mutated copies so a digest failure cannot mask a missed semantic check."""
    controls = []
    for name, task in (("wrap", tasks[6]), ("window", tasks[6]), ("warmup", tasks[6]),
                       ("followup", tasks[-1]), ("recovery", tasks[-1]),
                       ("prefill", tasks[6]), ("steady_seed", tasks[-2])):
        dest = out / "negative" / name
        shutil.copytree(out / "pilot/tasks" / task["task_id"], dest)
        result = read(dest / "pilot_result.json")
        if name in ("wrap", "window", "warmup", "prefill"):
            path = dest / "warmup_verdict.json"
            verdict = read(path)
            if name == "warmup":
                verdict["candidate_verdicts"][0]["verdict"]["status"] = "stable"
            elif name == "prefill":
                verdict["worker"]["prefill_events"].pop()
            else:
                csv_path = dest / "per_window.csv"
                windows = rows(csv_path)
                if name == "wrap":
                    windows[400]["wrap_flag"] = "0"
                else:
                    windows[1]["window_idx"] = "302"
                with csv_path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=windows[0], lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(windows)
                verdict["per_window_sha256"] = sha(csv_path)
            save(path, verdict)
        elif name == "steady_seed":
            path = dest / "phase_events.jsonl"
            events = [json.loads(line) for line in path.read_text().splitlines()]
            seed, = [e for e in events if e["phase"] == "x_steady_seed"]
            seed["detail"]["window_idx"] = 0
            path.write_text("".join(json.dumps(e) + "\n" for e in events))
            doc = read(dest / "memory_startup_row.json")
            doc["phase_events_sha256"] = sha(path)
            save(dest / "memory_startup_row.json", doc)
        elif name == "followup":
            path = dest / "memory_startup_row.json"
            doc = read(path)
            doc["recovery_trace"]["snapshots"].pop()
            save(path, doc)
        else:
            path = dest / "post_exit_recovery.json"
            doc = read(path)
            for data in (doc, result["post_exit_recovery"]):
                data["post_baseline"]["tj_c"] = data["pre_baseline"]["tj_c"] + 4
                data["details"]["temp_drift_c"] = 4
            save(path, doc)
        result["raw_sha256"] = {k: sha(dest / k) for k in task["expected_outputs"]}
        save(dest / "pilot_result.json", result)
        validation = ea.validate_task_artifacts(dest, task)
        reason = " | ".join(validation["errors"])
        assert not validation["ok"] and "E_PILOT_ENVELOPE" in reason and "raw hash mismatch" not in reason, (name, reason)
        controls.append(dict(name=name, task_id=task["task_id"], rejected=True, reason=reason))
    # Recompute both hashes, so the fixed authorization scope itself must reject the changed manifest.
    altered = read(out / "plan.json")
    altered["task_manifest"]["tasks"][6]["window_indices"]["start"] = 0
    altered["budget"]["record_only_scope_sha256"] = ep.canonical_sha256({
        "r2_id": altered["r2_id"], "task_manifest": altered["task_manifest"]})
    altered["plan_id"] = ep.compute_plan_id(altered)
    save(out / "negative/resealed_plan/plan.json", altered)
    try:
        ep.validate_plan(altered)
    except ep.PlanError as exc:
        assert exc.code == "E_PLAN_SCHEMA" and "confirmation" in str(exc), exc
        controls.append(dict(name="resealed_plan", rejected=True, reason=str(exc)))
    else:
        raise AssertionError("modified P3 plan accepted")
    return controls


def run(out, assets):
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Use a fresh offline evidence directory: {out}")
    shutil.copyfile(PLAN, out / "plan.json")
    plan = ep.load_plan(out / "plan.json")
    tasks = check_plan(plan)
    with tempfile.TemporaryDirectory(prefix="offline-p3-") as temp:
        tmp = Path(temp)
        bundle = lab_bundle(tmp, assets, plan, out)
        wire = collect(tmp, out, plan, bundle)
        summary = check_chain(out, plan, tasks, wire)
        controls = cli_controls(tmp, out, bundle) + artifact_controls(out, tasks)
    save(out / "negative_controls.json", controls)
    save(out / "review.json", dict(test_only=True, transport="LocalWire", physical_pilot=False,
                                    plan_id=plan["plan_id"], pilot_id=summary["pilot_id"], count=len(tasks),
                                    review=summary["p3_review"], negative_count=len(controls),
                                    status="OFFLINE_PASS"))
    print(f"OFFLINE PASS P3 15W LocalWire {len(tasks)} tasks + {len(controls)} negative controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=Path("/mnt/SDD/project/SwellEx_validation"))
    args = parser.parse_args()
    run(args.out.resolve(), args.assets.resolve())
