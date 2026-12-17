"""Reconcile Plan B deliveries against the original ordered assignment, before reuse or seal."""
import json

from scripts.remote_workflow.jetson_pack.dispatch import plan as ep


def active(manifest):
    return (manifest.get("assignment") or {}).get("branch") == "plan_b_v01"


def require(condition, reason):
    if not condition:
        raise ep.ResumeError("E_RESUME_UNVERIFIED", reason)


def require_budget(remaining, todo):
    # Each still-required startup may consume 180 s and a further 120 s of cooling.
    if remaining < 300 * len(todo):
        raise ep.ResumeError("E_RUN_BUDGET", "insufficient time for the remaining keys including cooldown")


def delivery(record, number, expected, offset, *, current_seal=None):
    """Check local bytes against both receipts. A pause may only remove an ordered suffix."""
    manifest = record.read_manifest()
    job = f"{manifest['run_id']}-{manifest['mode']}-seg{number:03d}"
    folder = record.dir / "records" / job
    segment = record.dir / "segments" / f"seg_{number:03d}"
    raw = segment / "data"

    def read(path):
        require(path.is_file() and path.resolve() == path.absolute(), f"missing or redirected {path}")
        return json.loads(path.read_bytes(), object_pairs_hook=ep._unique_object)

    try:
        board = read(folder / "jetson.json")
        receiver = read(folder / "haiqin.json")
        checked = read(segment / "recompute.json")
        state = read(raw / "job_state.json")
        inventory = read(raw / "manifest.json")
        results = read(raw / "results.json")
        require(all(state[k] == v for k, v in board.items()) and board["job_id"] == job
                and all(board[k] == manifest[k] for k in ("mode", "run_id", "plan_id", "r2_id", "verification_id")),
                "Jetson job identity")
        code = board["exit_code"]
        require(receiver["host"] == "haiqin" and receiver["task_id"] == "I-01"
                and receiver["status"] == "SUCCESS" and receiver["exit_code"] == 0
                and receiver["run_id"] == manifest["run_id"] and receiver["job_id"] == checked["job_id"] == job
                and receiver["measurement_exit"] == code == results["measurement_exit"]
                and receiver["outputs"]["recompute.json"] == ep.sha256_file(segment / "recompute.json"),
                "haiqin receipt or original exit")
        entries = results["entries"]
        seal = ep.canonical_sha256(entries)
        require(seal == checked["sealed_sha256"] == inventory["sealed_sha256"] == results["sealed_sha256"]
                and (current_seal is None or current_seal == seal), "different segment seal")
        count = board["completed_keys"]
        require(count == receiver["completed_keys"] == checked["completed_keys"] == results["completed_keys"]
                == sum(e["valid"] is True for e in entries), "inconsistent key count")
        files = inventory["files"]
        require("results.json" in files and len(files) == inventory["file_count"]
                and set(checked["files"]) == set(files) | {"job_state.json", "manifest.json", "worker.log"},
                "incomplete original inventory")
        for name, meta in checked["files"].items():
            path = raw / ep._safe_member(name)
            require(path.resolve() == path.absolute() and path.is_file() and path.stat().st_size == meta["size"]
                    and ep.sha256_file(path) == meta["sha256"], f"missing or changed {job}/{name}")
            if name in files:
                require(all(meta[k] == files[name][k] for k in ("size", "sha256")), name)
            if name in ("manifest.json", "results.json", "worker.log"):
                require(board["outputs"][name] == receiver["outputs"][name] == meta["sha256"], name)
        for entry in entries:
            if entry["valid"] is not True:
                continue
            prefix = f"units/{ep.key_name(entry['key'])}/attempt_{entry['attempt']}/raw/"
            for name in ("prediction_check.csv", "memory_startup_row.json", "rss_trace.csv",
                         "phase_events.jsonl", "post_exit_recovery.json"):
                require(files[prefix + name]["sha256"] == entry["result"]["raw_evidence"][name]["sha256"],
                        f"key evidence mismatch: {prefix}{name}")
        if current_seal is not None:
            return count  # Record failures too. The audit below is mandatory before reuse.
        saved = record.read_segment(number)
        index = saved["results_index"]["entries"]
        prefix = expected[offset:offset + count]
        require(checked["verdict"] == "PASS" and len(entries) == count > 0
                and [e["key"] for e in entries] == [list(k) for k in prefix]
                and set(index) == {ep.key_name(k) for k in prefix}
                and all(e["status"] == "PASS" and e["valid"] is True
                        and index[ep.key_name(e["key"])]["canonical_sha256"] == e["result_sha256"]
                        == ep.canonical_sha256(e["result"]) for e in entries), "not a verified prefix")
        missing = len(expected) - offset - count
        audit = saved["audit_exit"]
        require((not missing and code == audit["exit_code"] == 0 and not audit["detail"]["defects"])
                or (missing > 0 and code == ep.PAUSE_EXIT and audit["exit_code"] == 1
                    and board.get("stop_reason") == results.get("stop_reason") == ep.PAUSE_REASON
                    and audit["detail"]["defects"] == [f"E_AUDIT_MISSING_KEYS:{missing}"]),
                "not a clean completion or requested pause")
        return count
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ep.ResumeError("E_RESUME_UNVERIFIED", f"{job}: {exc}") from exc


def sealed(status):
    return (status.get("manifest_present") is True and status.get("results_present") is True
            and all((status.get("outputs") or {}).get(k) for k in ("manifest.json", "results.json", "worker.log")))


def unstarted(status, job):
    return (status.get("job_id") == job and status.get("state") == "absent"
            and status.get("lock_live") is False and status.get("alive") is False
            and not any(status.get(k) for k in ("manifest_present", "results_present", "outputs", "completed_keys"))
            and all(status.get(k) is None for k in ("exit_code", "measurement_exit", "measurement_exit_code")))
