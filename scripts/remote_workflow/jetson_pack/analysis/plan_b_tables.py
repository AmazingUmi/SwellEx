"""Single-mode coverage of independent Plan B starts after per-segment raw audit.

This is a memory-only analysis. It grants no release, transfer, or R1 status.
"""
import math
from statistics import median

from scripts.remote_workflow.jetson_pack.dispatch import plan as ep
from scripts.remote_workflow.jetson_pack.verification import plan_b_audit as audit


def audit_memory(segments, verification, plan, *, run_id, verification_id):
    """Recheck each original data/ directory in order and retain all three byte values."""
    routes = [(asset, backend) for asset in ("cpk_Q3_full", "cpk_Q3_sparse")
              for backend in ("cpu1", "trt_accel")]
    keys = [["15W", i, "memory_startup", backend, asset]
            for i in (1, 2, 3) for asset, backend in routes]
    ep.validate_plan(plan)
    audit.require(plan["kind"] == "formal" and plan["branch"] == "plan_b_v01"
                  and plan["r2_id"] == "topic11-plan-b-v01" and plan["modes"] == ["15W"]
                  and [t["key"] for t in plan["task_manifest"]["tasks"]] == keys, "formal memory scope")
    identity = dict(run_id=run_id, verification_id=verification_id, mode="15W",
                    r2_id=plan["r2_id"], plan_id=plan["plan_id"])
    processes = set()
    starts = []
    segments = list(segments)
    for i, data in enumerate(segments, 1):
        results = audit.document(data / "results.json")
        job = f"{run_id}-15W-seg{i:03d}"
        audit.require(all(results[k] == v for k, v in identity.items()) and results["job_id"] == job
                      and results["failed_keys"] == 0 and results["completed_keys"] == len(results["entries"]) > 0,
                      "segment identity or attempts")
        code = results["measurement_exit"]
        audit.require(type(code) is int and (
                      (i == len(segments) and code == 0 and not results.get("stop_reason")) or
                      (i < len(segments) and code == 75 and results.get("stop_reason") == "requested_between_keys")),
                      "unexpected segment exit")
        subset = keys[len(starts):len(starts) + len(results["entries"])]
        names = ["__".join(map(str, k)) for k in subset]
        audit.require(ep.canonical_bytes([e["key"] for e in results["entries"]]) == ep.canonical_bytes(subset)
                      and all(e["valid"] is True and e["status"] == "PASS" and e["attempt"] == 1
                              for e in results["entries"]), "unexpected memory keys or invalid attempt")
        # Raw traces and predictions must pass the independent #32 recomputation.
        audit.require(audit.audit_segment(data, verification, plan) == names, "recomputed memory keys")
        for key, name in zip(subset, names):
            path = data / "units" / name / "attempt_1/raw/memory_startup_row.json"
            doc = audit.document(path)
            row = doc["memory_startup_row"]
            proc = doc["precision_info"]["process_identity"]
            pid = proc["boot_id"], proc["pid"], proc["start_ticks"]
            audit.require(pid[0] and pid not in processes and all(type(n) is int and n > 0 for n in pid[1:])
                          and (doc["pid"], doc["start_ticks"]) == (row["pid"], row["start_ticks"]) == pid[1:],
                          "repeated or inconsistent process")
            processes.add(pid)
            audit.require(doc["execution_env"] == "formal" and doc["status"] == "PASS"
                          and doc["effective_parameters"]["kind"] == row["kind"] == "run"
                          and row["row_type"] == "asset" and row["exit_code"] == 0 and row["attempt"] == 1
                          and all(row[k] == doc[k] == identity[k] for k in ("r2_id", "plan_id"))
                          and [row["power_mode"], row["round"], "memory_startup", row["backend"], row["config_id"]] == key
                          and [doc["mode"], doc["backend"], doc["config_id"]] == [key[0], key[3], key[4]],
                          "formal startup row")
            traces = doc["trace_analysis"]
            startup = traces["startup_sampled_max_bytes"]
            steady = traces["steady_state"]["rss_median_bytes"]
            audit.require(all(type(n) in (int, float) and math.isfinite(n) and n > 0 for n in (startup, steady))
                          and startup == row["startup_sampled_rss_max_bytes"]
                          and steady == doc["steady_rss_median_bytes"]
                          and round(steady) == row["steady_rss_median_bytes"],
                          "startup or steady RSS")
            starts.append(dict(job_id=job, key=key, process=pid, startup_bytes=startup, steady_bytes=steady))
    audit.require(len(starts) == 12, "incomplete 12-key memory audit")
    paths = []
    for asset, backend in routes:
        group = [s for s in starts if s["key"][3:] == [backend, asset]]
        path = dict(config_id=asset, backend=backend)
        for field in ("startup_bytes", "steady_bytes"):
            values = [s[field] for s in group]
            path[field] = dict(rounds=values, median=median(values), maximum=max(values))
        paths.append(path)
    return dict(**identity, starts=starts, paths=paths, startup_peak_is_sampling_lower_bound=True)
