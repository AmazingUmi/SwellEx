"""Offline regression only. Exercise the revised 15 W prefix via the standard CLI and LocalWire."""
import argparse
import copy
import hashlib
import csv
import json
from pathlib import Path
import tempfile

from scripts.remote_workflow.jetson_pack.tests.full.test_full_chain_and_perturb import (
    ROOT, LocalWire, drive, ep, linux_power_checks, make_bundle, save,
)


def linux_observer_check(root, bundle, tasks, out):
    """Real process clock, CPK CPU1 and independent sampler, isolated sysfs."""
    wire = LocalWire(root, "15W", real_time=True, out=out)
    task = copy.deepcopy(next(t for t in tasks if t["experiment_kind"] == "observer_ab"
                              and t["backend"] == "cpu1" and t["order"] == "AB"))
    task["calibration_parameters"]["sandwich_idle_s"] = 1.
    task["task_id"] = "TEST_ONLY_cpu1_ab"
    proof = wire.pilot_collect(dict(mode="15W", task=task, r2_id="test-only",
                                    pilot_id="offline-linux-clock", plan_id=ep.canonical_sha256(task),
                                    fixture_mode=False, execution_env="pilot", bundle_dir=str(bundle)))
    wire.close()
    dest = out / "integration/execution_trace/linux_clock/cpu1_ab"
    save(dest / "test_only.json", dict(test_only=True, task=task, sha256s=proof["sha256s"]))
    for name, raw in proof["output_payloads"].items():
        assert hashlib.sha256(raw.encode()).hexdigest() == proof["sha256s"][name]
        (dest / name).write_text(raw)
    from scripts.remote_workflow.jetson_pack.verification.observer import _observer_pair
    from scripts.remote_workflow.jetson_pack.verification.artifacts import validate_task_artifacts
    pair, _, simulated = _observer_pair(task, dest, 600)
    assert not simulated and pair["b_worker"]["observer_rails"] == ["VDD_IN"]
    assert all(pair[k]["process_cpu_ns"] > 0 for k in ("a_worker", "b_worker"))
    check = validate_task_artifacts(dest, task)
    assert check["ok"], check["errors"]


def run(out, assets):
    plan = ep.load_plan(ROOT / "scripts/remote_workflow/jetson_pack/configs/pilot-plan-15w-p2-v2.4.json")
    tasks = plan["task_manifest"]["tasks"]
    assert plan["modes"] == ["15W"] and [t["phase"] for t in tasks] == ["P0"]*7 + ["P1"]*9 + ["P2"]*25
    assert all(t["tier"] != "conditional" for t in tasks)
    with tempfile.TemporaryDirectory(prefix="revised-p2-") as tmp:
        root = Path(tmp)
        bundle = make_bundle(root, assets, False)
        linux_observer_check(root / "cpu1_control", bundle, tasks, out)
        linux_power_checks(root / "wall_clock", bundle, plan, out)
        records = drive(root / "candidate", bundle, plan, "15W", out, False, stop_after="P2")
    where = out / "integration/execution_trace/baseline"
    read = lambda f: json.loads(f.read_text())
    material = read(where / "15W.pilot_materials.json")
    assert material["plan_id"] == plan["plan_id"]
    assert material["phases_requested"] == ["P0", "P1", "P2"] and not material["include_conditional"]
    assert material["hard_cap_s"] is None and material["budget"]["within_cap"] is None
    assert material["total_elapsed_s"] == material["prior_elapsed_s"] + material["elapsed_s"]
    review = material["calibration_review"]
    assert len(records) == len(material["accepted_task_ids"]) == 41 and material["formal_credential"] is False
    assert set(review["observer"]) == {"cpu1", "trt_accel"}
    assert all(x["recommendation"] == "separate_latency_power" for x in review["observer"].values())
    assert set(review["power"]) == {"sustained", "replay_1hz"}
    assert all(x["status"] == "UNRESOLVED" for x in review["power"].values())
    for t in tasks:
        d = where / t["task_id"]
        kind = t["experiment_kind"]
        if kind == "warmup_traj":
            verdict = read(d / "warmup_verdict.json")
            with (d / "per_window.csv").open() as src:
                rows = list(csv.DictReader(src))
            assert [i for i,r in enumerate(rows) if int(r["wrap_flag"])] == list(range(700, len(rows), 700))
            assert verdict["trajectory_windows"] == len(rows) == t["window_indices"]["count"]
            assert all(x["verdict"]["status"] == "insufficient" for x in verdict["candidate_verdicts"])
        elif kind == "power_interval":
            audit = read(d / "pilot_result.json")["power"]["increment_audit"]
            assert audit["status"] == "UNRESOLVED" and "CONSTANT_STEADY_TRACE" in audit["reasons"]
            assert abs(audit["increment_w"]["linear"]) < 1e-8
        elif t["config_id"] == "bartlett_Q3_fixed":
            rec = read(d / "post_exit_recovery.json")
            assert rec["measured_after_child_exit"] and rec["child_exit_code"] == 0
            assert rec["pause_next_round"] is False and rec["details"]["failure_codes"] == []
            drop = rec["pre_baseline"]["mem_available_bytes"] - rec["post_baseline"]["mem_available_bytes"]
            assert rec["recovered"] is (drop <= 40 * 2**20)
            assert rec["details"]["warning_codes"] == (["MEM_AVAILABLE_DROP"] if drop > 40 * 2**20 else [])
            follow = read(d / "memory_startup_row.json")["recovery_trace"]
            assert follow["virtual_clock"] and [r["offset_s"] for r in follow["snapshots"]] == [
                -1, 0, 1, 2, 5, 10, 20, 30, 45, 60, 90, 120]
    save(out / "review.json", dict(test_only=True, plan_id=plan["plan_id"], review=review, count=len(records)))
    print("OFFLINE PASS revised 41 tasks + 2 real-clock power controls + CPU1 AB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=Path("/mnt/SDD/project/SwellEx_validation"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    run(args.out.resolve(), args.assets.resolve())
