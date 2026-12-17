"""Retry file copies only. SSH step requests and the independent V7 audit are single-shot."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

from scripts.remote_workflow.jetson_pack.dispatch import plan as ep

TRANSPORT = "rsync-v1"
FOLDERS = {"V3": "v3", "V4": "fidelity", "V5": "memory"}


def _transfer_root(vdir: Path) -> Path:
    root = vdir.with_name(vdir.name + ".transfers")
    if root.is_symlink() or root.resolve() != root.absolute():
        raise ValueError("redirected transfer directory")
    return root


def run_rsync(command: list[str], *, vdir: Path, label: str, runner=subprocess.run,
              attempts: int = 5) -> subprocess.CompletedProcess:
    """Wait without a total transfer deadline. Keep every transport result outside V7's file set."""
    if not command or command[0] != "rsync" or label not in (*FOLDERS, "V7") or attempts < 1:
        raise ValueError("invalid verification transfer")
    log = _transfer_root(vdir) / f"{label}.jsonl"
    if log.is_symlink():
        raise ValueError("redirected transfer log")
    for attempt in range(1, attempts + 1):
        delay = min(2 ** (attempt - 2), 8) if attempt > 1 else 0
        record = dict(attempt=attempt, retry_delay_s=delay, command=command,
                      started_utc=datetime.now(timezone.utc).isoformat(), start_ns=time.monotonic_ns())
        try:
            if delay:
                time.sleep(delay)
            proc = runner(command, capture_output=True, text=True, check=False)
            record.update(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        except (OSError, KeyboardInterrupt, subprocess.SubprocessError) as exc:
            record.update(returncode=None, error=repr(exc))
            raise
        finally:
            end = time.monotonic_ns()
            record.update(ended_utc=datetime.now(timezone.utc).isoformat(), end_ns=end,
                          elapsed_s=(end - record["start_ns"]) / 1e9)
            ep.append_jsonl_fsync(log, record)
        # openrsync may use a generic exit status for SSH errors.
        retry = proc.returncode in (10, 12, 30, 35, 255) or any(
            s in (proc.stderr or "").lower() for s in
            ("connection reset", "timed out", "broken pipe", "connection closed", "unexpected eof",
             "unexpected end of file", "connection unexpectedly closed", "network is unreachable",
             "connection refused", "no route to host", "disconnected", "lost connection"))
        if not proc.returncode or not retry or attempt == attempts:
            return proc


def _expected(step):
    if step == "V3":
        return {f"{name}_{side}.bin" for name in ("h5", "continuous", "wrap", "zeros")
                for side in ("left", "right")}
    if step == "V4":
        return {f"{cid}__{backend}.{ext}" for cid in ep.PLAN_B_ASSETS
                for backend in ("cpu1", "gpu_native_fp32", "trt_accel") for ext in ("json", "csv")} | {
                    f"{cid}__historical.csv" for cid in ep.PLAN_B_ASSETS}
    return {f"{cid}__{backend}/{name}" for cid in ep.PLAN_B_ASSETS for backend in ("cpu1", "trt_accel")
            for name in ("rss_trace.csv", "phase_events.jsonl", "prediction_check.csv", "memory_startup_row.json",
                         "post_exit_recovery.json", "thermal.json")}


def fetch_step(step, reply, vdir, guard, *, assignment, runner):
    """Bind a single step to its board tree and publish only after exact byte and set comparison."""
    vid = ep.validate_identifier(vdir.name, "verification_id")
    folder = FOLDERS[step]
    rel = f"raw/{folder}"
    meta = f"raw/{step}_evidence.json"
    bodies = reply.get("evidence_payloads")
    if (reply.get("step") != step or reply.get("execution_env") != "formal"
            or reply.get("evidence_transport") != TRANSPORT or not isinstance(bodies, dict)
            or set(bodies) != {meta} or not isinstance(bodies[meta], str)
            or not assignment or assignment.get("profile") != "full"
            or not ep._ID_RE.fullmatch(vid)):
        raise ValueError("unexpected file transport identity or inline payload")
    header = json.loads(bodies[meta], object_pairs_hook=ep._unique_object)
    if (not isinstance(header, dict) or header.get("verification_id") != vid or header.get("step") != step
            or header.get("execution_env") != "formal" or header.get("verdict") != reply.get("status")
            or any(header.get(k) != assignment[k] for k in ("plan_id", "r2_id", "mode"))):
        raise ValueError("wrong step metadata")
    root = Path("results/verification") / vid
    expected = _expected(step)
    files = {}
    device = []
    for item in reply.get("evidence_files", []):
        if (not isinstance(item, dict) or item.get("step") != step or item.get("raw_artifact") is not True
                or type(item.get("size_bytes")) is not int or item["size_bytes"] <= 0
                or not isinstance(item.get("sha256"), str) or not ep._SHA_RE.fullmatch(item["sha256"])):
            raise ValueError("invalid verification file descriptor")
        path = ep._safe_member(item.get("relpath"))
        if path in files:
            raise ValueError("duplicate verification file")
        source = root / path
        if path == meta:
            source = root / "steps" / step / Path(meta).name
        elif not path.startswith(rel + "/") or path[len(rel)+1:] not in expected:
            raise ValueError("unexpected verification file")
        files[path] = (item["size_bytes"], item["sha256"])
        device.append(dict(item, relpath=str(source)))
    data = bodies[meta].encode()
    if (files.pop(meta, None) != (len(data), ep.sha256_bytes(data))
            or ep.canonical_bytes(device) != ep.canonical_bytes(reply.get("device_evidence_files"))
            or reply.get("status") == "PASS" and len(files) != len(expected)):
        raise ValueError("inconsistent verification manifests")
    if not files:
        return  # Failed before generating any files. Preserve the original step verdict.
    target = guard.check(vdir / rel)
    stage = guard.check(_transfer_root(vdir) / f"{folder}.partial")
    if target.exists():
        raise ValueError("verification destination already exists")
    stage.mkdir(parents=True, exist_ok=False)
    source = ep.JETSON_ROOT / root / rel
    project = ep.JETSON_ROOT / "project"
    remote = (f'cd {project} && test "$(pwd -P)" = {project} && test "$(realpath {source})" = {source} '
              f'&& test -z "$(find {source} -type l -print -quit)" && rsync')
    command = ["rsync", "-rt", "--checksum", "--partial", "--timeout=120", "-e",
               "ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3",
               "--rsync-path", remote, f"jetson:{source}/", f"{stage}/"]
    proc = run_rsync(command, vdir=vdir, label=step, runner=runner)
    if proc.returncode:
        raise ValueError(f"{step} rsync exit {proc.returncode}: {proc.stderr[:300]}")
    have = {}
    for path in stage.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("unsafe verification copy")
        if path.is_file():
            have[f"{rel}/{path.relative_to(stage).as_posix()}"] = (path.stat().st_size, ep.sha256_file(path))
    if have != files:
        raise ValueError(f"{step} transferred files, sizes or SHA-256 differ")
    target.parent.mkdir(parents=True, exist_ok=True)
    stage.rename(target)
