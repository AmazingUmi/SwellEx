"""I-01 Plan B. Verify the closed job independently at each transfer boundary."""
import json
from pathlib import Path
import shlex
import subprocess

from scripts.remote_workflow.jetson_pack.dispatch import plan as ep
from scripts.remote_workflow.jetson_pack.verification import task_record as records


_REQUIRED = {"prediction_check.csv", "memory_startup_row.json", "rss_trace.csv",
             "phase_events.jsonl", "post_exit_recovery.json"}
_OUTPUTS = {"results.json", "manifest.json", "worker.log"}
_IDENTITY = ("job_id", "run_id", "mode", "r2_id", "plan_id", "verification_id")


def require(condition, what):
    if not condition:
        raise ValueError(f"I-01 transfer: {what}")


def read(path):
    require(path.is_file() and path.resolve() == path.absolute(), path)
    return json.loads(path.read_bytes(), object_pairs_hook=ep._unique_object)


def tree(root):
    """Never follow a redirect, including an old partial transfer."""
    require(root.resolve() == root.absolute(), root)
    files = {}
    if root.exists():
        require(root.is_dir(), root)
        for path in root.rglob("*"):
            require(not path.is_symlink(), path)
            if path.is_dir():
                continue
            require(path.is_file(), path)
            files[ep._safe_member(path.relative_to(root).as_posix())] = path
    return files


def check_copy(data, state, seal):
    """Rebuild the file inventory on this host, including the two out-of-manifest files."""
    paths = tree(data)
    board = read(data / "job_state.json")
    manifest = read(data / "manifest.json")
    result = read(data / "results.json")
    spec = read(data / "job_spec.json")
    code = state["exit_code"]
    require(set(paths) == set(manifest["files"]) | {"job_state.json", "worker.log", "manifest.json"}
            and not {"job_state.json", "worker.log", "manifest.json"}.intersection(manifest["files"]),
            "unsealed or absent file")
    require(set(board["outputs"]) == _OUTPUTS and paths["worker.log"].stat().st_size > 0
            and records.digest(paths["worker.log"]) == board["outputs"]["worker.log"], "worker.log")
    require(board["exited"] is True and board["lock_released"] is True
            and type(board["worker_exit"]) is int and board["worker_exit"] == code
            and board["state"] == ("FAILED" if code else "COMPLETED")
            and type(code) is int and type(board["exit_code"]) is int and type(state["completed_keys"]) is int
            and type(manifest["file_count"]) is int and type(result["budget_exceeded"]) is bool
            and all(type(doc[k]) is int for doc in (board, result)
                    for k in ("measurement_exit", "measurement_exit_code", "completed_keys")), "exit or key count")
    require(board["execution_env"] == spec["execution_env"] == "formal" and not spec["fixture_mode"]
            and board["branch"] == spec["plan"]["branch"] == ep.PLAN_B and state["mode"] == "15W"
            and all(result[k] == spec[k] == state[k] for k in _IDENTITY)
            and all(spec["plan"][k] == state[k] for k in ("r2_id", "plan_id"))
            and result["elapsed_s"] == board["elapsed_s"]
            and result["budget_exceeded"] is board["budget_exceeded"], "job identity")
    binding = {k: spec[k] for k in ("plan", "credential", "verification_id", "tasks", "freeze_manifest", "execution_env")}
    require(ep.canonical_sha256(binding) == board["request_sha256"], "assignment digest")
    # Also check every manifest digest/size, both exit fields, the canonical
    # entries seal and the count of distinct valid keys against Jetson status.
    summary = records.check_job(data, state)
    require(summary["sealed_sha256"] == seal, "different Jetson seal")
    files = {name: dict(size=p.stat().st_size, sha256=records.digest(p)) for name, p in paths.items()}
    for name, meta in manifest["files"].items():
        require(type(meta["size"]) is int and meta.get("size_bytes", meta["size"]) == meta["size"], name)
    entries = result["entries"]
    require(result["results"] == entries and board["failed_keys"] == result["failed_keys"]
            == len(entries) - summary["completed_keys"], "attempt counts")
    names = []
    for entry in entries:
        value = entry["result"]
        require(ep.canonical_sha256(value) == entry["result_sha256"], "result digest")
        if not entry["valid"]:
            continue
        key, attempt = entry["key"], entry["attempt"]
        name = ep.key_name(key)
        names.append(name)
        require(type(attempt) is int and attempt > 0 and value["attempt"] == attempt
                and value["key"] == value["task"]["key"] == key
                and entry["status"] == value["status"] == "PASS" and value["execution_env"] == "formal"
                and all(value[k] == state[k] for k in ("r2_id", "plan_id", "run_id", "verification_id")), name)
        unit = f"units/{name}/attempt_{attempt}"
        done = read(paths[f"units/{name}/{name}.done.json"])
        require(read(paths[unit + "/result.json"]) == entry and done["key"] == key
                and done["valid"] is True and done["attempt"] == attempt
                and done["attempt_dir"] == f"attempt_{attempt}"
                and done["result_sha256"] == entry["result_sha256"]
                and done["result_file_sha256"] == files[unit + "/result.json"]["sha256"], name)
        prefix = unit + "/raw/"
        require({path[len(prefix):]: meta for path, meta in manifest["files"].items() if path.startswith(prefix)}
                == done["raw_files"], "incomplete unit " + name)
        raw = value["raw_evidence"]
        require(_REQUIRED <= set(raw), "incomplete startup evidence")
        for rel, blob in raw.items():
            path = unit + "/raw/" + ep._safe_member(rel)
            require(files[path]["size"] > 0 and files[path]["sha256"] == blob["sha256"]
                    == ep.sha256_bytes(blob["text"].encode()), path)
    summary.update(files=files, keys=names)
    return summary, spec


def recompute(data, state, seal, verification):
    """A transport success can carry failed measurements or a failed independent audit."""
    checked, spec = check_copy(data, state, seal)
    checked["verdict"] = "FAIL"
    if state["exit_code"] not in (0, ep.PAUSE_EXIT):
        return checked
    try:
        from scripts.remote_workflow.jetson_pack.verification.plan_b_audit import KEYS, audit_segment

        vid = state["verification_id"]
        h01 = read(verification.parents[3] / "records/H-01" / vid / "task.json")
        require(h01["host"] == "haiqin" and h01["task_id"] == "H-01" and h01["run_id"] == vid
                and h01["status"] == "SUCCESS" and h01["exit_code"] == 0, "V7 receipt")
        require("raw/V4_evidence.json" in h01["outputs"], "V4 missing from V7")
        for name, sha in h01["outputs"].items():
            path = verification / ep._safe_member(name)
            require(path.resolve() == path and records.digest(path) == sha, "changed V7 " + name)
        count = checked["completed_keys"]
        require(count > 0 and len(read(data / "results.json")["entries"]) == count
                and ep.canonical_bytes(spec["keys"]) == ep.canonical_bytes(KEYS[-len(spec["keys"]):])
                and checked["keys"] == [ep.key_name(k) for k in spec["keys"][:count]]
                and ((state["exit_code"] == 0 and count == len(spec["keys"]) and not state.get("stop_reason"))
                     or (state["exit_code"] == ep.PAUSE_EXIT and count < len(spec["keys"])
                         and state.get("stop_reason") == ep.PAUSE_REASON)), "not a clean prefix")
        require(read(data / "job_state.json")["budget_exceeded"] is False, "over budget")
        require(audit_segment(data, verification, spec["plan"]) == checked["keys"], "independent startup keys")
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError, IndexError, ep.EdgePlanError) as exc:
        checked["error"] = str(exc)
    else:
        checked["verdict"] = "PASS"
    return checked


def pull(directory, state, seal, verification, fd):
    data, partial = directory / "data", directory / ".partial"
    job = state["job_id"]
    if not data.exists():
        tree(partial)
        partial.mkdir(parents=True, exist_ok=True)
        # F-04 omits mutable files by basename throughout the tree. Only
        # the top-level manifest, log and separate terminal record are added.
        subprocess.run(["rsync", "-rt", "--checksum", "--partial", "--include=/manifest.json",
                        "--include=/worker.log", "--include=/job_state.json",
                        "--exclude=manifest.json", "--exclude=worker.log", "--exclude=job_state.json",
                        "--exclude=heartbeat.json", "--exclude=worker_result.json",
                        "--exclude=.tmp*", "--exclude=.r2_*",
                        "--exclude=.runner.lock*", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=10",
                        f"jetson:{ep.JETSON_ROOT}/results/runs/{job}/",
                        f"jetson:{ep.JETSON_ROOT}/records/runs/{job}/job_state.json", str(partial) + "/"],
                       check=True, pass_fds=(fd,))
    checked = recompute(data if data.exists() else partial, state, seal, verification)
    if not data.exists():
        partial.rename(data)
    report = directory / "recompute.json"
    if report.exists():
        require(read(report) == checked, "changed recomputation")
    else:
        ep.write_once_json(report, checked)
    return dict(checked, files={**checked["files"], report.name: {"sha256": records.digest(report)}}), 0


def match_receipt(raw, summary, row, state, seal):
    checked, spec = check_copy(raw, state, seal)
    local = read(summary)
    require(ep.canonical_bytes({k: local[k] for k in checked}) == ep.canonical_bytes(checked)
            and local["verdict"] == row["verdict"] in ("PASS", "FAIL")
            and type(row["measurement_exit"]) is int and row["measurement_exit"] == state["exit_code"]
            and type(row["completed_keys"]) is int and row["completed_keys"] == state["completed_keys"]
            and row["outputs"] == {**{k: v["sha256"] for k, v in checked["files"].items()},
                                   summary.name: records.digest(summary)}, "haiqin recomputation")
    return spec, local


def receive_on_haiqin(request, source):
    state = request["state"]
    job = ep.validate_identifier(state["job_id"], "job_id")
    vid = ep.validate_identifier(state["verification_id"], "verification_id")
    directory, results = records.task_folders("I-01", job)
    _, verification = records.task_folders("H-01", vid)
    require(not (results / "recompute.json").is_symlink(), "redirected recomputation")

    def verify_completed(row):
        match_receipt(results / "data", results / "recompute.json", row, state, request["seal"])

    receipt, _ = records.recorded(directory, "I-01", state["run_id"], source,
                                 lambda fd: pull(results, state, request["seal"], verification / "data", fd),
                                 pass_lock=True, verify_completed=verify_completed)
    return receipt["task_record"]


def _receiver_script():
    # Pin the installed modules used by the SSH bootstrap to this checkout.
    modules = {name: records.digest(Path(__file__).with_name(name))
               for name in ("collection.py", "task_record.py", "plan_b_audit.py")}
    return f"""
import json, sys, hashlib
from pathlib import Path
for name, sha in {modules!r}.items():
    if hashlib.sha256((Path("scripts/remote_workflow/jetson_pack/verification")/name).read_bytes()).hexdigest() != sha:
        raise ValueError("unbound I-01 receiver: " + name)
from scripts.remote_workflow.jetson_pack.verification.collection import receive_on_haiqin
print(json.dumps(receive_on_haiqin(json.load(sys.stdin), sys.argv[1])))
"""


def receive_segment(verifier, state, seal, destination):
    """Fetch the two original records and disk bytes. Dispatch publishes both record copies."""
    from scripts.remote_workflow.jetson_pack.verification import haiqin

    job = ep.validate_identifier(state["job_id"], "job_id")
    segment = Path(destination).absolute()
    require(segment.resolve() == segment and segment.is_dir(), "redirected segment")
    stage = segment / ".partial"
    tree(stage)
    stage.mkdir(exist_ok=True)
    script = _receiver_script()
    request = json.dumps(dict(state=state, seal=seal), allow_nan=False)
    cmd = haiqin._frozen_command(script)
    options = dict(capture_output=True, text=True, timeout=verifier.timeout_s, check=False)
    proc = verifier._runner(["ssh", *haiqin.SSH_OPTIONS, verifier.host, cmd], input=request, **options)
    require(not proc.returncode, f"haiqin receiver failed: {proc.stderr[-400:]}")
    row = json.loads(proc.stdout, object_pairs_hook=ep._unique_object)
    require(isinstance(row, dict) and row["task_id"] == "I-01" and row["host"] == "haiqin"
            and row["job_id"] == job and row["run_id"] == state["run_id"]
            and row["source_sha256"] == ep.sha256_bytes(script.encode())
            and row["status"] == "SUCCESS" and row["started_at"] and row["finished_at"]
            and type(row["exit_code"]) is int and row["exit_code"] == 0, "haiqin receipt")
    source = f"{verifier.host}:{ep.HAIQIN_ROOT}"
    data = segment / "data"
    report = segment / "recompute.json"
    sources = [f"{source}/records/I-01/{job}/task.json"]
    for path in (data, report):
        require(path.resolve() == path, path)
        if not path.exists():
            sources.append(f"{source}/results/I-01/{job}/{path.name}")
    copy = verifier._runner(["rsync", "-rt", "--checksum", "--partial", "-e",
                             shlex.join(["ssh", *haiqin.SSH_OPTIONS]), *sources, str(stage) + "/"], **options)
    require(not copy.returncode, f"haiqin copy failed: {copy.stderr[-400:]}")
    require(read(stage / "task.json") == row, "haiqin task.json")
    raw = data if data.exists() else stage / "data"
    summary = report if report.exists() else stage / report.name
    spec, local = match_receipt(raw, summary, row, state, seal)
    run = segment.parents[1]
    assignment = read(run / "run_manifest.json")["assignment"]
    for name, value in (("plan", spec["plan"]), ("credential", spec["credential"]), ("tasks", spec["tasks"])):
        require(assignment[name + "_sha256"] == ep.canonical_sha256(value), "changed assignment " + name)
    for host, receipt in (("jetson", state), ("haiqin", row)):
        target = run / "records" / job / (host + ".json")
        require(target.resolve() == target and (not target.exists() or read(target) == receipt),
                "conflicting original " + host)
    if raw != data:
        raw.rename(data)
    if summary != report:
        summary.rename(report)
    if state["exit_code"] in (0, ep.PAUSE_EXIT) and local["verdict"] != "PASS":
        # Dispatch publishes the two receipts on normal return. Preserve them
        # here as well when transfer worked but the independent audit failed.
        for host, receipt in (("jetson", state), ("haiqin", row)):
            ep.write_once_json(run / "records" / job / (host + ".json"), receipt)
        raise ValueError(local.get("error", "startup audit failed"))
    return row
