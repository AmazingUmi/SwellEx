"""Standalone standard-library code sent from the local checkout to haiqin."""
import fcntl
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import tempfile


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def task_folders(task, name):
    """The SSH command has already verified the physical project directory."""
    root = Path.cwd().parent
    records = root / "records" / task / name
    results = root / "results" / task / name
    for path in (records, results / "data", results / ".partial"):
        if path.resolve() != path:
            raise ValueError(f"unexpected task path: {path}")
    return records, results


def recorded(directory, task, run, source, action, *, pass_lock=False, verify_completed=None):
    """Lock the existing directory, since each save replaces the task.json inode."""
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"task already running: {directory}") from exc
        target = directory / "task.json"
        if verify_completed is not None and target.exists():
            # A local disconnect after a successful pull must not create a second
            # receiver identity. Recheck all original bytes under the same lock.
            if target.is_symlink():
                raise ValueError(f"redirected task record: {target}")
            prior = json.loads(target.read_bytes())
            if prior["status"] == "SUCCESS":
                if (prior["task_id"], prior["run_id"], prior["job_id"], prior["source_sha256"]) != (
                        task, run, directory.name, source):
                    raise ValueError(f"conflicting completed receipt: {target}")
                verify_completed(prior)
                return {"task_record": prior}, 0
        return _record_attempt(directory, task, run, source, (lambda: action(fd)) if pass_lock else action)
    finally:
        # rsync inherits the lock and may outlive this SSH session.
        os.close(fd)


def _record_attempt(directory, task, run, source, action):
    target = directory / "task.json"
    now = lambda: datetime.now(timezone.utc).isoformat()
    row = dict(task_id=task, run_id=run, host="haiqin", started_at=now(), finished_at=None,
               status="RUNNING", pid=os.getpid(), exit_code=None, source_sha256=source, outputs={})
    if task == "I-01":
        row["job_id"] = directory.name

    def save():
        with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as f:
            json.dump(row, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, target)

    if target.exists():
        previous = json.loads(target.read_bytes())
        if any(previous.get(k) != row.get(k) for k in ("task_id", "host", "run_id", "job_id")):
            raise ValueError(f"conflicting task identity: {target}")
        # We hold the directory lock, so the owner of an old RUNNING record (and its rsync) is gone.
        if previous.get("status") not in ("RUNNING", "SUCCESS", "FAILED", "INTERRUPTED"):
            raise ValueError(f"unknown task status: {target}")
        os.link(target, directory / ("attempt-" + row["started_at"].replace(":", "-") + ".json"))
    save()
    try:
        result, code = action()
        if task == "I-01":
            # A successful copy does not change a failed measurement into a success.
            row.update(measurement_exit=result["measurement_exit"], completed_keys=result["completed_keys"])
            if "verdict" in result:
                row["verdict"] = result["verdict"]
        row.update(exit_code=code, status="SUCCESS" if code == 0 else "FAILED",
                   outputs={name: info["sha256"] for name, info in result["files"].items()})
    except BaseException as exc:
        row.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
                   exit_code=130 if isinstance(exc, KeyboardInterrupt) else 1, error=str(exc))
        raise
    finally:
        row["finished_at"] = now()
        save()
    result["task_record"] = row
    return result, code


def receive_job(directory, source_dir, expected, lock_fd=None):
    """Pull one finished Jetson job directly. Never dispatch, modify or remeasure it."""
    data = directory / "data"
    if not data.exists():
        partial = directory / ".partial"
        partial.mkdir(parents=True, exist_ok=True)
        job = expected["job_id"]
        subprocess.run(["rsync", "-rt", "--checksum", "--partial", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10",
                        f"jetson:{source_dir}/results/runs/{job}/",
                        f"jetson:{source_dir}/records/runs/{job}/job_state.json", str(partial) + "/"],
                       check=True, pass_fds=() if lock_fd is None else (lock_fd,))
        summary = check_job(partial, expected)
        partial.rename(data)
        return summary, 0
    return check_job(data, expected), 0


def check_job(root, expected):
    """Recompute the seal and key count from haiqin's own files, not the SSH reply."""
    def require(ok, label):
        if not ok:
            raise ValueError("I-01 mismatch: " + label)

    state = json.loads((root / "job_state.json").read_bytes())
    require(all(state.get(k) == v for k, v in expected.items()), "Jetson record")
    code = state["exit_code"]
    require(state["task_id"] == "I-01" and state["host"] == "jetson" and type(code) is int
            and state["status"] == ("SUCCESS" if code == 0 else "FAILED")
            and state["started_at"] and state["finished_at"], "unconfirmed exit")
    elapsed = state["elapsed_s"]
    require(type(elapsed) in (float, int) and math.isfinite(elapsed) and elapsed >= 0, "elapsed time")
    for name in ("results.json", "manifest.json"):
        require(digest(root / name) == state["outputs"][name], name)
    manifest = json.loads((root / "manifest.json").read_bytes())
    results = json.loads((root / "results.json").read_bytes())
    require(expected.get("stop_reason") == state.get("stop_reason") == results.get("stop_reason"), "stop reason")
    for doc in (manifest, results):
        require(all(doc[k] == state[k] for k in ("job_id", "run_id", "mode")), "run identity")
    require(all(results[k] == state[k] for k in ("plan_id", "r2_id")), "plan identity")
    files = manifest["files"]
    require(len(files) == manifest["file_count"] and "results.json" in files, "inventory")
    for rel, info in files.items():
        path = root / rel
        require(not Path(rel).is_absolute() and ".." not in Path(rel).parts
                and path.resolve() == path.absolute() and path.is_file(), rel)
        require(path.stat().st_size == info["size"] and digest(path) == info["sha256"], rel)
    entries = results["entries"]
    sealed = hashlib.sha256(json.dumps(entries, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                       separators=(",", ":")).encode()).hexdigest()
    require(sealed == results["sealed_sha256"] == manifest["sealed_sha256"], "seal")
    for doc in (state, results):
        for name in ("measurement_exit", "measurement_exit_code"):
            if name in doc:
                require(type(doc[name]) is int and doc[name] == code, name)
    require("measurement_exit" in results and all(type(e["valid"]) is bool for e in entries), "measurement")
    keys = [tuple(e["key"]) for e in entries if e["valid"]]
    require(len(set(keys)) == len(keys) == state["completed_keys"] == results["completed_keys"]
            and (code != 0 or 0 < len(keys) == len(entries)), "completed keys")
    return dict(files={name: {"sha256": digest(root / name)}
                       for name in ("job_state.json", "manifest.json", "results.json")},
                completed_keys=len(keys), measurement_exit=code, sealed_sha256=sealed, job_id=state["job_id"])
