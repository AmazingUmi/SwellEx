"""``./scripts/run.sh base_pack edge-benchmark {verification,run,status,fetch}`` for Topic 11 R2 (stdlib only).

Phases are strictly separate commands; none ever starts the next:

* ``verification --profile pilot``  pilot / independent-confirmation tasks only (never a credential).
* ``verification``                 V1-V7 for one power mode, writes ``verification.json`` and exits.
* ``run``                          requires a matching formal verification and an assigned collection.
* ``status``                       read-only status query for an existing run (never dispatches).
* ``fetch``                        re-fetches sealed results from an existing remote job (never re-measures).

All board interaction goes through the ``Device`` abstraction.  ``SimulatedDevice`` (hidden option
``--simulate-device DIR``, offline fixtures only) is quarantined under ``_simulated/`` and produces
credentials with ``execution_env="simulation", simulated=True, authorizes_real_device=False`` that
are unconditionally rejected by formal real-device runs.

This module must not import ``scripts.remote_workflow.jetson_pack.benchmark`` (scheduling-layer isolation).
"""
from __future__ import annotations

import argparse
import ast
import base64
import csv
import io
import json
import math
import os
from pathlib import Path
import secrets
import shlex
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Protocol, Sequence

from scripts.remote_workflow.jetson_pack.verification import artifacts as ea
from scripts.remote_workflow.jetson_pack.verification import haiqin as ehv
from scripts.remote_workflow.jetson_pack.dispatch import plan as ep, recovery, transfer

PROJECT = Path(__file__).resolve().parents[4]

COMMAND = "edge-benchmark"
VERIFICATION_STEP_NAMES = {
    "V1": "frozen_identity", "V2": "environment_inputs", "V3": "frontend", "V4": "fidelity",
    "V5": "measurement_correctness", "V6": "failure_drill", "V7": "cross_review",
}
VERIFICATION_STEPS = ep.VERIFICATION_STEPS
RUNNER_MODULE = "scripts.remote_workflow.jetson_pack.benchmark.runner"
RUNNER_SUBCOMMANDS = {
    "probe": "probe",
    "step": "verification-step",
    "pilot": "pilot-collect",
    "dispatch": "run-dispatch",
    "status": "run-status",
    "fetch": "run-fetch",
    "abort": "run-abort",
}
FAILURE_DRILLS = (
    "disconnect", "interrupt", "wrong_mode", "cooldown_exceeded",
    "duplicate_key", "wrong_digest", "stale_credential", "duplicate_dispatch",
)
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
MAX_RECONNECTS = 3
MAX_POLLS = 100000
DEFAULT_POLL_INTERVAL_S = 2.0
DEFAULT_POLL_MAX_INTERVAL_S = 15.0
DEFAULT_RETRY_BACKOFF_S = 1.0
POLL_INTERVAL_S: float = DEFAULT_POLL_INTERVAL_S
POLL_MAX_INTERVAL_S: float = DEFAULT_POLL_MAX_INTERVAL_S
RETRY_BACKOFF_S: float = DEFAULT_RETRY_BACKOFF_S
POLL_SLEEP: Callable[[float], None] = time.sleep
PILOT_CLOCK: Callable[[], float] = time.monotonic


class DeviceError(Exception):
    """Device-side failure that is not a connection loss."""


class DeviceDisconnected(DeviceError):
    """The transport dropped; the remote task (if any) may still be running."""


class DeviceTimeout(DeviceError):
    """A remote command exceeded its per-call timeout (NOT a disconnect; never retried)."""


class ConnectionNotAuthorized(DeviceError):
    """A real device connection was attempted outside the assigned task."""


def _now() -> Any:
    return ep.utc_now()


def _stamp() -> str:
    return _now().strftime("%Y%m%dT%H%M%SZ")


def new_id(label: str, mode: str, plan_id: str) -> str:
    return f"{_stamp()}-{label}-{mode}-{plan_id[:8]}-{secrets.token_hex(2)}"


def _state_norm(state: Any) -> str:
    return str(state or "").strip().lower()


def _state_is_absent(state: Any) -> bool:
    return _state_norm(state) == "absent"


def _state_is_running(state: Any) -> bool:
    return _state_norm(state) == "running"


def _state_is_terminal(state: Any) -> bool:
    return _state_norm(state) in ("done", "completed", "failed", "interrupted")


def _is_simulated_device(device: Any) -> bool:
    return isinstance(device, SimulatedDevice) or bool(getattr(device, "is_simulated", False))


# ---------------------------------------------------------------------------
# Device abstraction
# ---------------------------------------------------------------------------


class Device(Protocol):
    name: str
    is_simulated: bool

    def probe(
        self,
        *,
        mode: str | None = None,
        plan_id: str | None = None,
        project_root: str | None = None,
        plan_path: str | None = None,
        bundle_dir: str | None = None,
        fixture_mode: bool | None = None,
    ) -> dict[str, Any]: ...
    def run_step(self, step: str, payload: Mapping[str, Any]) -> dict[str, Any]: ...
    def pilot_collect(self, payload: Mapping[str, Any]) -> dict[str, Any]: ...
    def dispatch_run(self, spec: Mapping[str, Any]) -> dict[str, Any]: ...
    def run_status(self, job_id: str, *, run_id: str | None = None, mode: str | None = None) -> dict[str, Any]: ...
    def fetch_results(
        self,
        job_id: str,
        *,
        run_id: str | None = None,
        mode: str | None = None,
        keys: Sequence[Any] | None = None,
        scope: str = "results",
    ) -> dict[str, Any]: ...
    def fetch_manifest(
        self, scope: str = "manifest", *, job_id: str | None = None, run_id: str | None = None, mode: str | None = None
    ) -> dict[str, Any]: ...
    def abort_job(self, job_id: str, holder: Mapping[str, Any] | None = None) -> dict[str, Any]: ...
    def close(self) -> None: ...


HaiqinVerifier = Callable[[Mapping[str, Any]], Mapping[str, Any]]


class SimulatedDevice:
    """Temporary-directory Jetson model.  ``DIR/device.json`` = ``{"mode": "15W", "faults": {...}}``.

    Supported faults (all optional)::

        wrong_mode                  probe reports the other power mode
        disconnect_on_call N        DeviceDisconnected on the N-th device call (one shot)
        disconnect_after_dispatch   job is launched, then the transport drops (one shot)
        disconnect_on_fetch         fetch_results drops transport (every call while active)
        disconnect_on_fetch_once    fetch_results drops transport once
        corrupt_fetch_once          first fetch_results corrupts result_sha256 in transit (one shot)
        fail_step "V5"              that verification step reports FAIL
        bad_digest                  V1 reports a wrong parameter digest
        wrong_runtime               V2 reports a different runtime digest
        drift_digest {cat: sha}     override observed board digest(s) in V1/V2/probe
        stub_evidence "V3"          write bare {"status":"PASS"} stub evidence for that step
        missing_evidence "V3"       omit raw evidence files for that step
        dep_fail "dep-id"           that dependency fails at V4
        dep_method {id: m}          force the reported method of a dependency
        tamper_three_end            independent simulated haiqin manifest alters one hash
        duplicate_key               results repeat one valid key
        wrong_result_sha            fetch_results corrupts one entry digest in transit
        cooldown_exceeded           one key is INVALID (cooldown over limit)
        abnormal_exit               job dies (exit 137) after half of its keys
        running_forever             job never leaves the "running" state
        device_busy                 probe/run_status report an active remote lock
        pilot_overrun               pilot task exceeds the plan budget
        pilot_fail_task "tid"       specific pilot task reports FAIL
        pilot_wrong_variant "tid"   specific pilot task returns a mismatched variant
    """

    name = "simulated"
    is_simulated = True

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        config = json.loads((self.root / "device.json").read_text(encoding="utf-8"))
        self.mode: str = config.get("mode", "15W")
        self.faults: dict[str, Any] = dict(config.get("faults", {}))
        self.state = self.root / "state"
        self.state.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.dispatch_calls = 0
        self.fetch_calls = 0
        self.closed = False

    # -- fault helpers
    def _fired(self) -> dict[str, Any]:
        path = self.state / "fired.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def _fire_once(self, name: str) -> bool:
        fired = self._fired()
        if name in fired:
            return False
        fired[name] = True
        (self.state / "fired.json").write_text(json.dumps(fired), encoding="utf-8")
        return True

    def _call(self) -> None:
        self.calls += 1
        target = self.faults.get("disconnect_on_call")
        if target is not None and self.calls == target and self._fire_once("disconnect_on_call"):
            raise DeviceDisconnected(f"simulated link loss on call {self.calls}")

    def _job(self, job_id: str) -> Path:
        return self.state / "jobs" / job_id

    def _write_raw_evidence(self, evidence_dir: str | None, step: str, payload_obj: Mapping[str, Any]) -> list[dict[str, Any]]:
        if self.faults.get("missing_evidence") == step:
            return []
        if not evidence_dir:
            return []
        raw_dir = Path(evidence_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{step}_raw.json"
        target = raw_dir / filename
        if self.faults.get("stub_evidence") == step:
            data = json.dumps({"status": "PASS"}).encode("utf-8")
        else:
            data = ep._pretty_bytes(payload_obj)
        target.write_bytes(data)
        relpath = f"raw/{filename}"
        return [{
            "relpath": relpath,
            "size_bytes": len(data),
            "sha256": ep.sha256_bytes(data),
            "step": step,
            "raw_artifact": True,
        }]

    # -- Device API
    def probe(
        self,
        *,
        mode: str | None = None,
        plan_id: str | None = None,
        project_root: str | None = None,
        plan_path: str | None = None,
        bundle_dir: str | None = None,
        fixture_mode: bool | None = None,
    ) -> dict[str, Any]:
        self._call()
        actual = self.mode
        if self.faults.get("wrong_mode"):
            actual = "10W" if self.mode == "15W" else "15W"
        contract = ep.POWER_MODE_CONTRACTS[actual]
        drift = dict(self.faults.get("drift_digest") or {})
        return {
            "status": "PASS",
            "host": "sim-jetson",
            "mode": actual,
            "mode_id": contract["mode_id"],
            "template_path": f"/etc/nvpmodel/{contract['conf_basename']}",
            "cuda_sm_count": 4,
            "boot_id": "sim-boot-1",
            "online_cpus": contract["online_cpus"],
            "cpu_max_khz": contract["cpu_max_khz"],
            "lock_busy": bool(self.faults.get("device_busy")),
            "disk_free_bytes": 100 * 1024 ** 3,
            "observed_digests": drift,
            "requested_mode": mode,
            "plan_id": plan_id,
            "project_root": project_root,
            "plan_path": plan_path,
            "bundle_dir": bundle_dir,
            "fixture_mode": True if fixture_mode is None else bool(fixture_mode),
            "simulated": True,
        }

    def run_step(self, step: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._call()
        expected = dict(payload.get("expected", {}))
        drift = dict(self.faults.get("drift_digest") or {})
        evidence_dir = payload.get("evidence_dir")
        result: dict[str, Any] = {
            "step": step,
            "status": "PASS",
            "dependencies": [],
            "digests": {},
            "observed_digests": {},
            "evidence_files": [],
            "failures": [],
            "detail": {},
        }
        if self.faults.get("fail_step") == step:
            result["status"] = "FAIL"
            result["detail"] = {"reason": "injected failure"}
            result["failures"].append("injected failure")
        if step == "V1":
            obs = {
                "code": drift.get("code", expected.get("code")),
                "plan": drift.get("plan", expected.get("plan")),
                "params": ("0" * 64) if self.faults.get("bad_digest") else drift.get("params", expected.get("params")),
                "assets": drift.get("assets", expected.get("assets")),
                "weights": drift.get("weights", expected.get("weights")),
                "references": drift.get("references", expected.get("references")),
            }
            result["digests"] = dict(obs)
            result["observed_digests"] = dict(obs)
            result["evidence_files"] = self._write_raw_evidence(
                evidence_dir, step, {"step": step, "host": "sim-jetson", "observed_digests": obs, "plan_id": payload.get("plan_id")},
            )
        elif step == "V2":
            runtime = ("f" * 64) if self.faults.get("wrong_runtime") else drift.get("runtime", expected.get("runtime"))
            engines = drift.get("engines", drift.get("engine", expected.get("engines") or expected.get("engine")))
            obs = {
                "device": drift.get("device", expected.get("device")),
                "runtime": runtime,
                "engine": engines,
                "engines": engines,
                "inputs": drift.get("inputs", expected.get("inputs")),
                "weights": drift.get("weights", expected.get("weights")),
                "references": drift.get("references", expected.get("references")),
            }
            actual_mode = self.probe_mode()
            result["digests"] = dict(obs)
            result["observed_digests"] = dict(obs)
            result["detail"] = {"mode": actual_mode, "cuda_sm_count": 8}
            result["evidence_files"] = self._write_raw_evidence(
                evidence_dir, step, {"step": step, "mode": actual_mode, "cuda_sm_count": 8, "observed_digests": obs},
            )
        elif step == "V3":
            raw_v3 = {"step": step, "max_ulp": 0, "frontend_checks": ["stft_scm", "streaming_rbd"], "n_windows": 700}
            result["detail"] = {"max_ulp": 0, "windows_checked": 700}
            result["evidence_files"] = self._write_raw_evidence(evidence_dir, step, raw_v3)
        elif step == "V4":
            for dep in payload.get("dependencies", []):
                methods = [m for m in dep["allowed_methods"]]
                method = self.faults.get("dep_method", {}).get(dep["dep_id"]) or (
                    "recheck_r1" if "recheck_r1" in methods else methods[0])
                status = "FAIL" if self.faults.get("dep_fail") == dep["dep_id"] else "PASS"
                result["dependencies"].append({"dep_id": dep["dep_id"], "method": method, "status": status})
            raw_v4 = {"step": step, "dependencies": list(result["dependencies"]), "delta_mae_m": 0.001, "windows": 700}
            result["evidence_files"] = self._write_raw_evidence(evidence_dir, step, raw_v4)
        elif step == "V5":
            raw_v5 = {"step": step, "timing_resolution_us": 2.4, "telemetry_hz": 5.0, "memory_pulse_detected": 3}
            result["detail"] = {"timing_resolution_us": 2.4, "memory_pulse_detected": 3}
            result["evidence_files"] = self._write_raw_evidence(evidence_dir, step, raw_v5)
        elif step == "V6":
            drills = {name: {"rejected": True} for name in FAILURE_DRILLS}
            result["detail"] = {"drills": drills}
            result["evidence_files"] = self._write_raw_evidence(evidence_dir, step, {"step": step, "drills": drills})
        elif step == "V7":
            jetson_disk: dict[str, dict[str, Any]] = {}
            if evidence_dir:
                raw_dir = Path(evidence_dir)
                if raw_dir.is_dir():
                    for fpath in sorted(raw_dir.iterdir()):
                        if fpath.is_file() and not fpath.is_symlink() and fpath.name != "V7_raw.json":
                            jetson_disk[f"raw/{fpath.name}"] = {
                                "sha256": ep.sha256_file(fpath),
                                "size": fpath.stat().st_size,
                            }
            result["manifests"] = {"jetson": jetson_disk}
            result["evidence_files"] = self._write_raw_evidence(
                evidence_dir,
                step,
                {"step": step, "jetson_file_count": len(jetson_disk), "jetson_files": sorted(jetson_disk)},
            )
        return result

    def probe_mode(self) -> str:
        return self.probe()["mode"]

    def pilot_collect(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._call()
        task = payload.get("task")
        budget = payload["budget_total_s"]
        if isinstance(task, Mapping):
            tid = str(task["task_id"])
            est = float(task.get("estimated_seconds", 1.0))
            if budget is None:
                elapsed = float(task["max_seconds"]) * 2 if self.faults.get("pilot_overrun") else est
            else:
                elapsed = budget * 2.0 if self.faults.get("pilot_overrun") else min(est, budget / 20.0)
            status = "FAIL" if self.faults.get("pilot_fail_task") == tid else "PASS"
            variant = str(task.get("variant", "default"))
            if self.faults.get("pilot_wrong_variant") == tid:
                variant = f"{variant}__wrong"
            outputs = list(task.get("expected_outputs") or [f"pilot/{tid}.json"])
            return {
                "task_id": tid,
                "phase": task.get("phase"),
                "mode": self.probe()["mode"],
                "variant": variant,
                "profile": task.get("profile"),
                "config_id": task.get("config_id"),
                "backend": task.get("backend"),
                "round": task.get("round"),
                "status": status,
                "measurement_exit": 0 if status == "PASS" else 1,
                "elapsed_s": elapsed,
                "pid": 90001,
                "pgid": 90001,
                "start_ticks": "sim-ticks-1",
                "boot_id": "sim-boot-1",
                "outputs": outputs,
                "sha256s": {o: ep.canonical_sha256({"task_id": tid, "output": o}) for o in outputs},
            }
        if budget is None:
            raise ValueError("record-only pilot requires a task deadline")
        elapsed = budget * 2 if self.faults.get("pilot_overrun") else budget / 10
        return {
            "status": "PASS",
            "elapsed_s": elapsed,
            "items": [{"item": "sim-trace", "rounds": 1}],
            "mode": self.probe()["mode"],
        }

    def dispatch_run(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        self._call()
        job_id = spec["job_id"]
        job = self._job(job_id)
        if job.exists():
            raise DeviceError(f"job {job_id} already exists on the device; refusing a duplicate dispatch")
        job.mkdir(parents=True)
        self.dispatch_calls += 1
        with (self.state / "dispatch_log.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"job_id": job_id, "keys": len(spec["keys"])}) + "\n")
        keys = [list(k) for k in spec["keys"]]
        measurement_exit = 0
        if self.faults.get("abnormal_exit"):
            keys, measurement_exit = keys[: len(keys) // 2], 137
        entries = []
        for index, key in enumerate(keys):
            result = {"key": key, "value": 1.0 + index / 1000.0, "window_count": 700}
            entry: dict[str, Any] = {
                "key": key,
                "status": "PASS",
                "valid": True,
                "result": result,
                "result_sha256": ep.canonical_sha256(result),
            }
            if index == 0 and self.faults.get("cooldown_exceeded"):
                entry.update(status="INVALID", valid=False, invalid_reason="cooldown_exceeded")
            entries.append(entry)
        if self.faults.get("duplicate_key") and entries:
            entries.append(dict(entries[0]))
        payload = {
            "job_id": job_id,
            "entries": entries,
            "results": entries,
            "measurement_exit_code": measurement_exit,
            "measurement_exit": measurement_exit,
            "sealed_sha256": ep.canonical_sha256(entries),
        }
        (job / "results.json").write_text(json.dumps(payload), encoding="utf-8")
        state = "RUNNING" if self.faults.get("running_forever") else ("COMPLETED" if measurement_exit == 0 else "FAILED")
        (job / "state.json").write_text(json.dumps({
            "job_id": job_id,
            "state": state,
            "measurement_exit_code": measurement_exit,
            "measurement_exit": measurement_exit,
            "heartbeat_utc": ep.utc_text(),
            "elapsed_s": self.faults.get("elapsed_s", 1.0),
            "completed_keys": sum(e["valid"] for e in entries),
            "failed_keys": 0 if measurement_exit == 0 else len(spec["keys"]) - len(entries),
            "alive": state == "RUNNING",
            "lock_live": state == "RUNNING",
            "pid": 91000 + self.dispatch_calls,
            "pgid": 91000 + self.dispatch_calls,
            "start_ticks": f"sim-ticks-{self.dispatch_calls}",
            "boot_id": "sim-boot-1",
        }), encoding="utf-8")
        if self.faults.get("disconnect_after_dispatch") and self._fire_once("disconnect_after_dispatch"):
            raise DeviceDisconnected("simulated link loss after the remote job was launched")
        return {
            "job_id": job_id,
            "state": state,
            "accepted": True,
            "already_running": False,
            "pid": 91000 + self.dispatch_calls,
            "pgid": 91000 + self.dispatch_calls,
            "start_ticks": f"sim-ticks-{self.dispatch_calls}",
            "boot_id": "sim-boot-1",
        }

    def run_status(self, job_id: str, *, run_id: str | None = None, mode: str | None = None) -> dict[str, Any]:
        self._call()
        path = self._job(job_id) / "state.json"
        if not path.is_file():
            return {
                "job_id": job_id,
                "state": "absent",
                "lock_live": bool(self.faults.get("device_busy")),
                "alive": False,
                "manifest_present": self._job(job_id).exists(),
            }
        return {**json.loads(path.read_text(encoding="utf-8")), "manifest_present": True}

    def fetch_results(
        self,
        job_id: str,
        *,
        run_id: str | None = None,
        mode: str | None = None,
        keys: Sequence[Any] | None = None,
        scope: str = "results",
    ) -> dict[str, Any]:
        self._call()
        self.fetch_calls += 1
        if self.faults.get("disconnect_on_fetch"):
            raise DeviceDisconnected(f"simulated fetch link loss for job {job_id}")
        if self.faults.get("disconnect_on_fetch_once") and self._fire_once("disconnect_on_fetch_once"):
            raise DeviceDisconnected(f"simulated one-shot fetch link loss for job {job_id}")
        if scope == "partial_units":
            partial_path = self._job(job_id) / "partial_units.json"
            if partial_path.is_file():
                data = json.loads(partial_path.read_text(encoding="utf-8"))
                entries = [dict(e) for e in data.get("entries", data.get("results", []))]
                return {**data, "scope": "partial_units", "entries": entries, "results": entries}
            return {"job_id": job_id, "scope": "partial_units", "entries": [], "results": []}
        path = self._job(job_id) / "results.json"
        if not path.is_file():
            raise DeviceError(f"E_RESULTS_NOT_FOUND: no results for job {job_id}")
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = [dict(e) for e in data.get("entries", [])]
        corrupt = bool(self.faults.get("wrong_result_sha"))
        if not corrupt and self.faults.get("corrupt_fetch_once") and self._fire_once("corrupt_fetch_once"):
            corrupt = True
        if corrupt and entries:
            entries[0] = {**entries[0], "result_sha256": "d" * 64}
        return {**data, "entries": entries, "results": entries}

    def fetch_manifest(
        self,
        scope: str = "manifest",
        *,
        job_id: str | None = None,
        run_id: str | None = None,
        mode: str | None = None,
    ) -> dict[str, Any]:
        self._call()
        return {"scope": "manifest", "manifest_scope": scope, "job_id": job_id, "files": {}}

    def abort_job(self, job_id: str, holder: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._call()
        with (self.state / "abort_log.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"job_id": str(job_id), "holder": dict(holder or {})}) + "\n")
        state_path = self._job(str(job_id)) / "state.json"
        if state_path.is_file():
            st = json.loads(state_path.read_text(encoding="utf-8"))
            if _state_is_running(st.get("state")):
                st.update({
                    "state": "INTERRUPTED",
                    "alive": False,
                    "lock_live": False,
                    "measurement_exit": None,
                    "measurement_exit_code": None,
                })
                state_path.write_text(json.dumps(st), encoding="utf-8")
        pid = holder.get("pid") if isinstance(holder, Mapping) else None
        return {
            "job_id": str(job_id),
            "aborted": True,
            "signalled_pids": [pid] if isinstance(pid, int) else [],
            "state": "INTERRUPTED",
        }

    def close(self) -> None:
        self.closed = True


def _test_assignment(args: argparse.Namespace, plan: Mapping[str, Any]) -> dict[str, Any]:
    """Bind the owner's standing test permission to this CLI request only. Never a signature."""
    command = args.edge_command
    if command != "verification" or args.simulate_device is not None:
        raise ValueError("only assigned physical tests are eligible")
    if plan["plan_id"] == ep.P3_CONFIRMATION_ID:
        raise ValueError("E_ARCHIVE_ONLY: P3 v2.5 is retired")
    profile = args.profile or "full"
    if (profile == "full") != (plan["kind"] == "formal"):
        raise ValueError("test profile and plan kind disagree")
    assignment = dict(origin="task_assignment", command=command, profile=profile, mode=args.mode,
                      r2_id=plan["r2_id"], plan_id=plan["plan_id"], project_root=str(ep.JETSON_ROOT / "project"),
                      bundle_dir=str(ep.JETSON_ROOT / "bundle"))
    if profile == "pilot":
        phases = _resolve_pilot_phases(args)
        tasks = ep.expand_tasks(plan, args.mode, profile="pilot", phases=phases,
                                include_conditional=args.include_conditional)
        assignment.update(phases=phases, include_conditional=args.include_conditional,
                          tasks={t["task_id"]: ep.canonical_sha256(t) for t in tasks})
    return assignment


class SshDevice:
    """Jetson transport. Test assignments cannot authorize formal collection."""

    name = "ssh"
    is_simulated = False

    def __init__(self, alias: str = "jetson", *, r2_id: str,
                 runner: Callable[..., Any] | None = None,
                 timeout_s: int = 600, project_root: Path | str | None = None,
                 remote_project_root: Path | str | None = None,
                 local_project_root: Path | str | None = None,
                 bundle_dir: Path | str | None = None) -> None:
        self.alias, self.r2_id = alias, r2_id
        self.assignment: dict[str, Any] | None = None
        self._active_job: str | None = None
        self._segment_keys: list[list[Any]] | None = None
        self.pilot_transport_path: Path | None = None
        self.timeout_s = timeout_s
        self.local_project_root = Path(local_project_root).resolve() if local_project_root is not None else None
        self.project_root = self.remote_project_root = str(remote_project_root or project_root or ep.JETSON_ROOT / "project")
        self.bundle_dir = str(bundle_dir or ep.JETSON_ROOT / "bundle")
        if (runner is None or runner is subprocess.run) and (
                alias != "jetson" or self.remote_project_root != str(ep.JETSON_ROOT / "project")
                or self.bundle_dir != str(ep.JETSON_ROOT / "bundle")):
            raise ConnectionNotAuthorized("real execution requires the fixed Jetson workspace")
        self._runner = subprocess.run if runner is None else runner

    def _authorise_collection(self, action: str, payload: Mapping[str, Any], task: Mapping[str, Any]) -> None:
        # Status and fetch use the job identity, not the probe/dispatch wire schema.
        allowed = {"run": ("probe", "dispatch", "status", "fetch", "abort"),
                   "fetch": ("status", "fetch"), "status": ("status",)}
        if (action not in allowed[task["command"]] or self.alias != "jetson"
                or self.r2_id != task["r2_id"] or payload.get("r2_id") != self.r2_id
                or self.remote_project_root != task["project_root"] or self.bundle_dir != task["bundle_dir"]):
            raise ConnectionNotAuthorized("operation outside assigned collection")
        if action != "abort" and payload.get("mode") != task["mode"]:
            raise ConnectionNotAuthorized("different mode")
        if action in ("probe", "dispatch", "abort") and any(
                payload.get(k) != task[k] for k in ("project_root", "bundle_dir")):
            raise ConnectionNotAuthorized("different deployment")
        if action in ("probe", "dispatch") and payload.get("plan_id") != task["plan_id"]:
            raise ConnectionNotAuthorized("different plan")
        if action == "probe":
            return
        if not self._active_job or payload.get("job_id") != self._active_job:
            raise ConnectionNotAuthorized("different job")
        if action != "abort" and payload.get("run_id") != task["run_id"]:
            raise ConnectionNotAuthorized("different run")
        if action in ("dispatch", "fetch") and payload.get("keys") != self._segment_keys:
            raise ConnectionNotAuthorized("different segment keys")
        if action == "dispatch" and task.get("branch") == ep.PLAN_B:
            keys = payload.get("keys")
            remaining = payload.get("remaining_budget_s")
            if (not keys or ep.canonical_bytes(keys) != ep.canonical_bytes(task["ordered_keys"][-len(keys):])
                    or type(remaining) not in (int, float) or not 300 * len(keys) <= remaining <= 4200
                    or remaining != getattr(self, "_segment_budget_s", None)):
                raise ConnectionNotAuthorized("different ordered suffix or remaining budget")
        if action == "dispatch" and (
                payload.get("execution_env") != "formal" or not self._segment_keys
                or payload.get("verification_id") != task["verification_id"]
                or ep.canonical_sha256(payload.get("credential")) != task["credential_sha256"]
                or ep.canonical_sha256(payload.get("tasks")) != task["tasks_sha256"]
                or ep.canonical_sha256(payload.get("plan")) != task["plan_sha256"]):
            raise ConnectionNotAuthorized("different collection request")

    def _authorise(self, action: str, payload: Mapping[str, Any]) -> None:
        assignment = self.assignment
        if assignment is None:
            raise ConnectionNotAuthorized("real execution requires a task assignment")
        if assignment["profile"] == "collection":
            self._authorise_collection(action, payload, assignment)
            return
        allowed = {"pilot": ("probe", "pilot"), "full": ("probe", "step")}
        profile = assignment["profile"]
        if (self.alias != "jetson" or assignment["r2_id"] != self.r2_id
                or self.remote_project_root != assignment["project_root"]
                or self.bundle_dir != assignment["bundle_dir"]
                or any(payload.get(k) != assignment[k] for k in ("r2_id", "project_root", "bundle_dir"))):
            raise ConnectionNotAuthorized("device or deployment differs from assigned test")
        if action == "abort" and self._active_job and payload.get("job_id") == self._active_job:
            return
        if (action not in allowed[profile]
                or any(payload.get(k) != assignment[k] for k in ("mode", "plan_id"))):
            raise ConnectionNotAuthorized("operation outside assigned test")
        if action == "pilot":
            task = payload.get("task") or {}
            tid = task.get("task_id")
            if (payload.get("execution_env") != "pilot" or payload.get("physical_pilot") is not True
                    or assignment["tasks"].get(tid) != ep.canonical_sha256(task)):
                raise ConnectionNotAuthorized("task differs from assigned Pilot manifest")
            self._active_job = f"{payload['pilot_id']}:{tid}"

    def build_command(self, action: str) -> list[str]:
        """The exact ssh argv for a runner action (does not connect)."""
        sub = RUNNER_SUBCOMMANDS[action]
        remote_cd = shlex.quote(self.remote_project_root)
        remote = (f'cd {remote_cd} && test "$(pwd -P)" = {remote_cd} && '
                  f"python3 -B -m {RUNNER_MODULE} {sub} --req-json -")
        return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
                "-o", "ServerAliveCountMax=3", self.alias, remote]

    def _exec(self, action: str, payload: Mapping[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        if self.remote_project_root == str(ep.JETSON_ROOT / "project"):
            payload = dict(payload, work_dir=str(ep.JETSON_ROOT))
        self._authorise(action, payload)
        eff_timeout = float(self.timeout_s) if timeout_s is None else max(0.001, float(timeout_s))
        try:
            proc = self._runner(self.build_command(action), input=json.dumps(payload), capture_output=True,
                                text=True, timeout=eff_timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            if action == "pilot" and self.pilot_transport_path is not None:
                def partial(data):
                    return base64.b64encode(data if isinstance(data, bytes) else (data or "").encode()).decode()
                ep.write_once_json(self.pilot_transport_path, dict(
                    timeout=True, stdout_b64=partial(exc.stdout), stderr_b64=partial(exc.stderr)))
            raise DeviceTimeout(
                f"{RUNNER_SUBCOMMANDS[action]} timed out after {eff_timeout:.1f}s: {exc}"
            ) from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise DeviceDisconnected(str(exc)) from exc
        if action == "pilot" and self.pilot_transport_path is not None:
            ep.write_once_json(self.pilot_transport_path, dict(
                returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr))
        if action == "probe":
            # Keep rejected/non-JSON replies as diagnostic evidence only.
            self.last_probe_transport = dict(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        if proc.returncode == 255:
            raise DeviceDisconnected(f"ssh transport failure: {proc.stderr.strip()[:200]}")
        if proc.returncode != 0:
            raise DeviceError(f"{RUNNER_SUBCOMMANDS[action]} exited {proc.returncode}: {proc.stderr.strip()[:200]}")
        try:
            response = json.loads(proc.stdout, object_pairs_hook=ep._unique_object)
            if not isinstance(response, dict):
                raise DeviceError(f"{action} reply must be a JSON object")
            if response.get("fixture_mode") or response.get("execution_env") == "simulation":
                raise DeviceError(f"{action} rejected simulated reply on real transport")
            return response
        except ValueError as exc:
            raise DeviceError(f"runner returned non-JSON output: {exc}") from exc

    def _sanitize_remote_plan_path(self, raw_path: Any) -> str:
        text = str(raw_path)
        if self.local_project_root is not None:
            try:
                resolved = Path(text).resolve()
                if ep._is_within(resolved, self.local_project_root):
                    return resolved.relative_to(self.local_project_root).as_posix()
            except OSError:
                pass
        if text.startswith(("/Volumes/", "/Users/")):
            for anchor in ("doc/", "scripts/", "simulation/"):
                pos = text.find(f"/{anchor}")
                if pos != -1:
                    return text[pos + 1:]
            return Path(text).name
        return text

    def _with_real_defaults(self, req: dict[str, Any]) -> dict[str, Any]:
        # Real SSH transport must never force fixture_mode=True or leak Mac-local paths to Jetson.
        req["fixture_mode"] = False
        raw_root = req.get("project_root")
        if (raw_root is None
                or str(raw_root).startswith(("/Volumes/", "/Users/"))
                or (self.local_project_root is not None and str(raw_root) == str(self.local_project_root))):
            req["project_root"] = self.remote_project_root
        if "plan_path" in req and req["plan_path"] is not None:
            req["plan_path"] = self._sanitize_remote_plan_path(req["plan_path"])
        raw_bundle = req.get("bundle_dir")
        if raw_bundle is None or str(raw_bundle).startswith(("/Volumes/", "/Users/")):
            req["bundle_dir"] = self.bundle_dir
        if isinstance(req.get("freeze_manifest"), Mapping):
            wire = dict(req["freeze_manifest"])
            for section in ("plan_files", "parameter_files"):
                wire[section] = {
                    name: {**item, "path": self._sanitize_remote_plan_path(item["path"])}
                    for name, item in wire.get(section, {}).items()
                }
            req["freeze_manifest"] = wire
        req.pop("evidence_dir", None)  # runner writes under its own verification_id
        return req

    def probe(
        self,
        *,
        mode: str | None = None,
        plan_id: str | None = None,
        project_root: str | None = None,
        plan_path: str | None = None,
        bundle_dir: str | None = None,
        fixture_mode: bool | None = None,
        pilot_inventory: bool = False,
        p1_bindings: Mapping[str, Any] | None = None,
        p3_files: Mapping[str, str] | None = None,
        plan: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {"r2_id": self.r2_id}
        if plan is not None:
            req.update(plan=plan, branch=plan["branch"], bundle_files=plan["bundle_files"])
        if p3_files is not None:
            req["p3_files"] = p3_files
        if pilot_inventory:
            req["pilot_inventory"] = True
        if p1_bindings:
            req["p1_bindings"] = p1_bindings
        if mode is not None:
            req["mode"] = mode
        if plan_id is not None:
            req["plan_id"] = plan_id
        if project_root is not None:
            req["project_root"] = str(project_root)
        if plan_path is not None:
            req["plan_path"] = str(plan_path)
        if bundle_dir is not None:
            req["bundle_dir"] = str(bundle_dir)
        return self._exec("probe", self._with_real_defaults(req))

    def run_step(self, step: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        req = {"step": step, "r2_id": self.r2_id, **payload}
        if (step in transfer.FOLDERS and payload.get("execution_env") == "formal"
                and payload.get("plan", {}).get("branch") == ep.PLAN_B):
            req["evidence_transport"] = transfer.TRANSPORT
        return self._exec("step", self._with_real_defaults(req), timeout_s=ep.VERIFICATION_STEP_MAX_S + 60)

    def pilot_collect(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        req = {"r2_id": self.r2_id, **payload}
        call_timeout = req.get("call_timeout_s")
        if call_timeout is None:
            call_timeout = req.get("per_item_max_s")
        timeout_arg = float(call_timeout) if isinstance(call_timeout, (int, float)) and not isinstance(call_timeout, bool) else None
        return self._exec("pilot", self._with_real_defaults(req), timeout_s=timeout_arg)

    def dispatch_run(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        req = {"r2_id": self.r2_id, **spec}
        req.setdefault("execution_env", "formal")
        return self._exec("dispatch", self._with_real_defaults(req))

    def run_status(self, job_id: str, *, run_id: str | None = None, mode: str | None = None) -> dict[str, Any]:
        req: dict[str, Any] = {"r2_id": self.r2_id, "job_id": job_id}
        if run_id is not None:
            req["run_id"] = run_id
        if mode is not None:
            req["mode"] = mode
        reply = self._exec("status", req)
        state = _state_norm(reply.get("state"))
        if self.remote_project_root == str(ep.JETSON_ROOT / "project") and state != "absent":
            expected = dict(job_id=job_id)
            if state != "unknown":  # UNKNOWN means the board has files but no record to compare
                expected.update(host="jetson", task_id="I-01", r2_id=self.r2_id, mode=mode, run_id=run_id)
                if self.assignment:
                    expected.update({k: self.assignment[k] for k in ("plan_id", "verification_id")})
            if any(reply.get(k) != v for k, v in expected.items()):
                raise DeviceError("I-01 record differs from assigned job")
        return reply

    def fetch_results(
        self,
        job_id: str,
        *,
        run_id: str | None = None,
        mode: str | None = None,
        keys: Sequence[Any] | None = None,
        scope: str = "results",
    ) -> dict[str, Any]:
        req: dict[str, Any] = {"r2_id": self.r2_id, "job_id": job_id, "scope": scope}
        if run_id is not None:
            req["run_id"] = run_id
        if mode is not None:
            req["mode"] = mode
        if keys is not None:
            req["keys"] = [list(k) if isinstance(k, (list, tuple)) else k for k in keys]
        received = self._exec("fetch", req)
        if received.get("job_id") != job_id or not received.get("sealed_sha256"):
            raise DeviceError("E_FETCH_IDENTITY: wrong job or missing seal")
        for entry in _extract_result_entries(received):
            result = entry.get("result", {})
            if entry.get("valid") and (result.get("execution_env") != "formal" or result.get("run_id") != run_id
                                        or result.get("r2_id") != self.r2_id):
                raise DeviceError("E_FETCH_IDENTITY: wrong run, batch or execution domain")
        return received

    def fetch_manifest(
        self,
        scope: str = "manifest",
        *,
        job_id: str | None = None,
        run_id: str | None = None,
        mode: str | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {"r2_id": self.r2_id, "scope": "manifest"}
        if scope and scope != "manifest":
            req["manifest_scope"] = scope
        if job_id is not None:
            req["job_id"] = job_id
        if run_id is not None:
            req["run_id"] = run_id
        if mode is not None:
            req["mode"] = mode
        return self._exec("fetch", req)

    def abort_job(self, job_id: str, holder: Mapping[str, Any] | None = None) -> dict[str, Any]:
        req: dict[str, Any] = {"r2_id": self.r2_id, "job_id": str(job_id)}
        if isinstance(holder, Mapping):
            for field in ("pid", "pgid", "start_ticks", "start_identity", "boot_id"):
                if holder.get(field) is not None:
                    req[field] = holder[field]
        return self._exec("abort", self._with_real_defaults(req))

    def close(self) -> None:
        return None


DeviceFactory = Callable[..., Device]


def default_device_factory(args: argparse.Namespace, *, r2_id: str, project_root: Path) -> Device:
    if args.simulate_device is not None:
        directory = Path(args.simulate_device)
        ep.PathGuard(project_root, [directory]).check(directory)
        return SimulatedDevice(directory)
    device = SshDevice(r2_id=r2_id, local_project_root=project_root)
    device.assignment = vars(args).get("_test_assignment")
    return device


def _default_simulated_haiqin_verifier(device: SimulatedDevice, ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Independent simulated haiqin disk verification (never trusts Jetson's reply)."""
    haiqin_file = device.root / "haiqin_manifest.json"
    if haiqin_file.is_file():
        return json.loads(haiqin_file.read_text(encoding="utf-8"))
    tamper = "__first__" if device.faults.get("tamper_three_end") else None
    verifier = ehv.LocalHaiqinVerifier(inject_tamper_relpath=tamper)
    return verifier(ctx)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


class EdgeArgumentParser(argparse.ArgumentParser):
    """Strict: duplicate options, unknown options and missing/empty subcommands are errors (exit 2)."""

    def parse_args(self, args: Sequence[str] | None = None, namespace: Any = None) -> argparse.Namespace:
        arguments = list(sys.argv[1:] if args is None else args)
        seen = set()
        for argument in arguments:
            option = argument.partition("=")[0]
            if option.startswith("--") and option not in {"--", "--help"}:
                if option in seen:
                    self.error(f"option {option} may only be supplied once")
                seen.add(option)
        return super().parse_args(arguments, namespace)


def build_parser(*, offline_fixture: bool = False) -> argparse.ArgumentParser:
    parser = EdgeArgumentParser(
        prog=f"./scripts/run.sh base_pack {COMMAND}", allow_abbrev=False,
        description="Topic 11 R2 Jetson edge benchmark.  Verification, run, status and fetch are strictly separate "
                    "commands; each operates on one power mode and never auto-starts the next phase.  "
                    "--help never contacts any device.",
        epilog='Use the original frozen plan ($PLAN_JSON) and matching verification ($VERIFICATION_JSON).\n'
               '  verification --plan "$PLAN_JSON" --mode 15W\n'
               '  run --plan "$PLAN_JSON" --mode 15W --verification "$VERIFICATION_JSON"\n'
               '  status --plan "$PLAN_JSON" --mode 15W --run "$RUN_ID"\n'
               '  fetch --plan "$PLAN_JSON" --mode 15W --run "$RUN_ID"\n'
               'After a disconnect, check status first. See archive/topic11/tasks/I-01.md for recovery.\n'
               'Exit codes: 0 success, 1 incomplete or failed, 2 usage error.',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="edge_command", metavar="{verification,run,status,fetch}", required=True,
                                parser_class=EdgeArgumentParser)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--plan", type=Path, required=True, metavar="PATH", help="frozen topic11-edge-plan-v2 JSON")
    common.add_argument("--mode", choices=ep.MODES, required=True, help="target power mode (one per invocation)")
    common.add_argument("--simulate-device", type=Path, metavar="DIR", help=argparse.SUPPRESS)

    ver = sub.add_parser("verification", parents=[common], allow_abbrev=False,
                         help="V1-V7 for one mode; writes verification.json and exits (never starts run)",
                         description="Without --profile: formal full verification of the frozen plan for one mode. "
                                     "With --profile pilot: pilot/confirmation tasks only; never a credential.")
    ver.add_argument("--profile", choices=ep.PROFILES, help="pilot = limited trial/confirmation; default = full")
    phase_group = ver.add_mutually_exclusive_group()
    phase_group.add_argument("--phase", choices=ep.PILOT_PHASES, nargs="+", default=None,
                             help="pilot only: run only the specified phase(s) (e.g. --phase P0) and stop")
    phase_group.add_argument("--stop-after-phase", choices=ep.PILOT_PHASES, default=None,
                             help="pilot only: run from P0 through the specified phase inclusive and stop")
    ver.add_argument("--include-conditional", action="store_true", default=False,
                     help="pilot only: also activate conditional P3 tasks when triggered by pilot evidence")
    if offline_fixture:
        ver.add_argument("--bundle-dir", type=Path, help=argparse.SUPPRESS)

    run = sub.add_parser("run", parents=[common], allow_abbrev=False,
                         help="formal single-mode collection under a PASS credential",
                         description="Requires a matching formal verification, an assigned collection and an "
                                     "exclusive lock. Check status first after a disconnect. Ctrl+C during polling "
                                     "requests an abort. Only a verified stop between keys permits a partial restart.")
    run.add_argument("--verification", type=Path, required=True, metavar="PATH",
                     help="verification/<verification_id>/verification.json of the same plan and mode")
    run.add_argument("--previous-run", metavar="RUN_ID", help="sealed preceding-mode run for a multi-mode plan")
    run.add_argument("--resume-run", metavar="RUN_ID", help="continue the original run under the I-01 recovery rules")
    run.add_argument("--allow-simulated-credential", action="store_true", help=argparse.SUPPRESS)

    st = sub.add_parser("status", parents=[common], allow_abbrev=False,
                        help="read-only status query for an existing run (never dispatches)",
                        description="Reports local run state, pending transfer status, and optional live remote status.")
    st.add_argument("--run", required=True, metavar="RUN_ID", help="existing run_id to inspect")

    ft = sub.add_parser("fetch", parents=[common], allow_abbrev=False,
                        help="re-fetch sealed results from an existing remote job (never re-measures)",
                        description="Retrieves sealed results without dispatching new work. A delivered partial segment "
                                    "still returns 1. Check delivery.json before retrying.")
    ft.add_argument("--run", required=True, metavar="RUN_ID", help="existing run_id whose remote job results to fetch")

    return parser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _eprint(message: str) -> None:
    print(message, file=sys.stderr)


def _load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=ep._unique_object)


def _write_rejection(layout: ep.OutputLayout, stage: str, mode: str, code: str, message: str,
                     plan: Mapping[str, Any] | None) -> Path | None:
    """Failures before any lock leave a record outside every run directory."""
    try:
        path = layout.run_root() / "_rejected" / f"{_stamp()}-{stage}-{mode}-{code}-{secrets.token_hex(2)}.json"
        ep.write_once_json(path, {
            **ep.provenance("run", layout.r2_id, (plan or {}).get("plan_id", "unknown")),
            "execution_env": "simulation" if layout.simulated else "formal",
            "simulated": layout.simulated,
            "stage": stage, "mode": mode, "code": code, "message": message,
        }, guard=layout.guard)
        return path
    except ep.EdgePlanError:
        return None


def _retry(device: Device, call: Callable[[], Any]) -> Any:
    """Run a read-only device call with exponential backoff; never used for dispatch."""
    last: Exception | None = None
    for attempt in range(MAX_RECONNECTS + 1):
        try:
            return call()
        except DeviceDisconnected as exc:
            last = exc
            if attempt < MAX_RECONNECTS:
                POLL_SLEEP(min(RETRY_BACKOFF_S * (2 ** attempt), POLL_MAX_INTERVAL_S))
    raise DeviceDisconnected(f"device unreachable after {MAX_RECONNECTS + 1} attempts: {last}")


def _file_manifest(directory: Path, names: Sequence[str]) -> dict[str, dict[str, Any]]:
    seen: set[str] = set()
    out: dict[str, dict[str, Any]] = {}
    for n in names:
        if n in seen:
            continue
        seen.add(n)
        target = directory / n
        if target.is_file():
            out[n] = {"sha256": ep.sha256_file(target), "size": target.stat().st_size}
    return out


def _append_interrupt(run_dir: Path, segment: int, job_id: str, reason: str, *,
                      state: Any, polls: int, guard: ep.PathGuard | None) -> dict[str, Any]:
    return ep.append_jsonl_fsync(
        run_dir / "segments" / f"seg_{segment:03d}" / "interrupts.jsonl",
        {
            "kind": "run",
            "segment": segment,
            "job_id": job_id,
            "reason": reason,
            "state": state,
            "polls": polls,
            "t_wall_utc": ep.utc_text(),
            "t_mono_ns": time.monotonic_ns(),
            "pid": os.getpid(),
        },
        guard=guard,
    )


def _safe_abort_remote_job(
    device: Any,
    job_id: str,
    holder: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Invoke remote ``run-abort`` on ``device`` when supported (never kills remote PID on Mac)."""
    abort_fn = getattr(device, "abort_job", None)
    if not callable(abort_fn):
        return None
    try:
        res = abort_fn(str(job_id), holder)
        return dict(res) if isinstance(res, Mapping) else {"aborted": bool(res)}
    except DeviceError as exc:
        _eprint(f"WARN: remote abort_job({job_id}) failed: {exc}")
        return {"aborted": False, "error": str(exc)}


def _decode_payload_bytes(content: Any) -> bytes:
    if isinstance(content, bytes):
        return content
    if isinstance(content, str):
        return content.encode("utf-8")
    if isinstance(content, Mapping) and content.get("encoding") == "base64" and isinstance(content.get("data"), str):
        try:
            return base64.b64decode(content["data"].encode("ascii"), validate=True)
        except Exception as exc:
            raise ep.PublishError("E_ARTIFACT_FORMAT", f"invalid base64 payload: {exc}") from exc
    return ep._as_bytes(content)


def _persist_and_validate_pilot_artifacts(
    *,
    local_task_dir: Path,
    task: Mapping[str, Any],
    res: Mapping[str, Any],
    guard: ep.PathGuard,
    device: Any,
    legal_skip: bool,
    expected_identity: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Persist returned pilot raw artifacts locally and run ``verification.artifacts`` validation + recomputation."""
    tid = str(task["task_id"])
    output_payloads = res.get("output_payloads")
    pilot_dir_raw = res.get("pilot_dir")
    sha256s = res.get("sha256s") if isinstance(res.get("sha256s"), Mapping) else {}
    errors: list[str] = []

    staged = False
    if isinstance(device, SshDevice):
        if not isinstance(output_payloads, Mapping) or not output_payloads:
            return None, [f"E_ARTIFACT_MISSING:{tid}: SSH reply lacks raw payloads"]
        if not expected_identity or "pilot_result.json" not in output_payloads:
            return None, [f"E_ARTIFACT_MISSING:{tid}: pilot_result.json or expected identity missing"]
        try:
            meta = json.loads(_decode_payload_bytes(output_payloads["pilot_result.json"]),
                              object_pairs_hook=ep._unique_object)
            expected = {
                **expected_identity,
                "schema": "topic11-pilot-result-v2", "execution_env": "pilot", "fixture_mode": False,
                "status": res.get("status"), "effective_parameters": res.get("effective_parameters"),
                **{k: task.get(k) for k in ("task_id", "phase", "mode", "config_id", "backend", "loader",
                                            "round", "repeat", "order", "variant", "profile", "experiment_kind")},
            }
            if not isinstance(meta, Mapping) or meta.get("fixture_mode") is not False:
                raise ValueError("invalid result metadata or fixture result")
            for k, value in expected.items():
                if k not in meta or ep.canonical_bytes(meta[k]) != ep.canonical_bytes(value):
                    raise ValueError(f"metadata mismatch for {k}")
            done = res.get("done") or {}
            names = set(task["expected_outputs"]) | {"pilot_result.json"}
            if (set(output_payloads) != names or done.get("marker") != "pilot_task"
                    or done.get("schema") != ep.DONE_SCHEMA or done.get("pilot_id") != expected_identity["pilot_id"]
                    or done.get("task_id") != tid or done.get("execution_env") != "pilot"
                    or done.get("pid") != res.get("pid") or set(done.get("files", {})) != names
                    or any(done["files"][k] != {"sha256": sha256s.get(k), "size": len(_decode_payload_bytes(v))}
                           for k, v in output_payloads.items())):
                raise ValueError("inconsistent completion marker or file inventory")
        except (ValueError, TypeError, ep.EdgePlanError) as exc:
            return None, [f"E_PILOT_REPLY_IDENTITY:{tid}: {exc}"]
        if set(sha256s) != set(output_payloads) or sorted(output_payloads) != sorted(res.get("outputs") or []):
            return None, [f"E_ARTIFACT_DIGEST:{tid}: inconsistent payload/hash/file inventory"]
        if len({Path(name).name for name in output_payloads}) != len(output_payloads):
            return None, [f"E_ARTIFACT_FORMAT:{tid}: duplicate filenames"]
    if isinstance(output_payloads, Mapping) and output_payloads:
        local_task_dir.mkdir(parents=True, exist_ok=True)
        for rel, raw_content in sorted(output_payloads.items()):
            try:
                safe_rel = ep._safe_member(str(rel))
                data = _decode_payload_bytes(raw_content)
            except ep.PublishError as exc:
                errors.append(f"E_ARTIFACT_FORMAT:{tid}:{rel}: {exc.message}")
                continue
            fname = Path(safe_rel).name
            expected_sha = sha256s.get(rel) or sha256s.get(fname)
            actual_sha = ep.sha256_bytes(data)
            if (isinstance(device, SshDevice) or expected_sha) and actual_sha != expected_sha:
                errors.append(f"E_ARTIFACT_DIGEST:{tid}:{fname}: payload SHA-256 differs from reported sha256s")
                continue
            ep.atomic_write_bytes(local_task_dir / fname, data, guard=guard)
        staged = True
    elif isinstance(pilot_dir_raw, (str, Path)) and Path(pilot_dir_raw).is_dir():
        src_dir = Path(pilot_dir_raw)
        local_task_dir.mkdir(parents=True, exist_ok=True)
        for raw_out in (task.get("expected_outputs") or ()):
            safe_out = ep._safe_member(str(raw_out))
            fname = Path(safe_out).name
            src_candidate = src_dir / safe_out if (src_dir / safe_out).is_file() else (src_dir / fname)
            if src_candidate.is_file() and not src_candidate.is_symlink():
                ep.atomic_write_bytes(local_task_dir / fname, src_candidate.read_bytes(), guard=guard)
        if (src_dir / "pilot_result.json").is_file() and not (local_task_dir / "pilot_result.json").exists():
            ep.atomic_write_bytes(
                local_task_dir / "pilot_result.json",
                (src_dir / "pilot_result.json").read_bytes(),
                guard=guard,
            )
        staged = True
    elif isinstance(device, SshDevice):
        return None, [f"E_ARTIFACT_MISSING:{tid}: real SSH runner returned no output_payloads"]

    if errors:
        return {"ok": False, "errors": errors, "files": {}, "recomputed": {}}, errors
    # The built-in schedule simulator generates task counts, never measurement packets.
    counts_only = type(device) is SimulatedDevice and res.get("post_exit_recovery") is None
    if not staged and ea.is_bartlett_pilot(task) and not counts_only:
        return None, [f"E_ARTIFACT_MISSING:{tid}: missing recovery evidence"]
    if not staged:
        return None, []

    validation = ea.validate_task_artifacts(local_task_dir, task, legal_skip=legal_skip)
    if validation["ok"] and ea.is_bartlett_pilot(task) and not legal_skip:
        result = _load_json(local_task_dir / "pilot_result.json")
        if ep.canonical_sha256(result["post_exit_recovery"]) != ep.canonical_sha256(res.get("post_exit_recovery")):
            validation["ok"] = False
            validation["errors"].append("recovery reply differs from pilot_result.json")
    if not validation.get("ok"):
        val_errs = [f"E_ARTIFACT_VALIDATION:{tid}: {e}" for e in (validation.get("errors") or ["validation failed"])]
        return validation, val_errs
    return validation, []


def _recorded_job(record: ep.RunRecord, run_id: str, mode: str,
                  expected: Sequence[Sequence[Any]]) -> dict[str, Any] | None:
    """Each segment identifies one board job. Retry that job until its delivery is committed."""
    segments = record.segments()
    if not segments:
        return None
    latest = record.read_segment(segments[-1])
    measurement = latest["measurement_exit"]
    detail = (measurement or {}).get("detail", {})
    source = segments[-1]
    if detail.get("refetch_only"):  # Read old local refetch segments without allocating new ones.
        source = next((n for n in segments if detail.get("job_id") == f"{run_id}-{mode}-seg{n:03d}"), 0)
        if not source:
            raise ep.ResumeError("E_RESUME_BINDING", "unresolved original measurement job")
    job_id = f"{run_id}-{mode}-seg{source:03d}"
    if measurement is not None and (detail.get("job_id") != job_id or type(measurement.get("exit_code")) is not int):
        raise ep.ResumeError("E_RESUME_BINDING", "invalid measurement record")
    if measurement is None and any(latest[k] for k in ("results_index", "audit_exit", "scientific_verdict")):
        raise ep.ResumeError("E_RESUME_BINDING", "incomplete historical segment, inspect original job")
    before = {name for n in segments if n < source
              for name, item in (record.read_segment(n)["results_index"] or {}).get("entries", {}).items()
              if item.get("valid")}
    pending = measurement is not None and "records" not in latest and (
        detail.get("transfer_pending") or not all(latest[k] for k in ("results_index", "audit_exit", "scientific_verdict")))
    return dict(job_id=job_id, source_segment=source, segment_keys=[list(k) for k in expected if ep.key_name(k) not in before],
                transfer_pending=bool(pending), missing_seal=bool(pending and detail.get("missing_seal")))


def _extract_result_entries(fetched: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = fetched.get("entries")
    if raw is None:
        raw = fetched.get("results")
    return [dict(item) for item in (raw or [])]


def _extract_measurement_exit(fetched: Mapping[str, Any] | None, status: Mapping[str, Any], job_id: str) -> int:
    """Require an explicit terminal board exit; a result payload cannot override it."""
    state = _state_norm(status.get("state"))
    codes = [status[k] for k in ("measurement_exit", "measurement_exit_code", "exit_code") if k in status]
    if (status.get("job_id") != job_id or not _state_is_terminal(state) or not codes or status.get("alive")
            or (fetched and fetched.get("job_id", job_id) != job_id)):
        raise ep.ResumeError("E_MEASUREMENT_STATE", f"no terminal record for {job_id}")
    codes.extend(fetched[k] for k in ("measurement_exit", "measurement_exit_code", "exit_code") if fetched and k in fetched)
    if (any(type(c) is not int or c != codes[0] for c in codes)
            or (codes[0] == 0 and state not in ("done", "completed"))):
        raise ep.ResumeError("E_MEASUREMENT_STATE", f"missing or conflicting exit codes for {job_id}")
    return codes[0]


def _unresolved_state(status: Mapping[str, Any]) -> str | None:
    """The board cannot say how the job ended: a lost worker has no exit code, UNKNOWN has no record."""
    if _state_norm(status.get("state")) == "unknown":
        return "UNKNOWN"
    codes = (status.get(k) for k in ("measurement_exit", "measurement_exit_code", "exit_code"))
    if _state_is_terminal(status.get("state")) and all(c is None for c in codes):
        return "INTERRUPTED"
    return None


def _missing_seal(status: Mapping[str, Any]) -> bool:
    """Simulation and old records may omit outputs. An explicit empty inventory is different."""
    outputs = status.get("outputs")
    if status.get("manifest_present") is False or status.get("results_present") is False:
        return True
    return "outputs" in status and (
        not isinstance(outputs, Mapping) or not outputs.get("results.json") or not outputs.get("manifest.json"))


def _runner_context_fields(
    *,
    is_sim: bool,
    project_root: Path | str | None = None,
    plan_path: Path | str | None = None,
    plan: Mapping[str, Any] | None = None,
    bundle_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Explicit board-runner context fields; real devices always receive ``fixture_mode=False``."""
    fields: dict[str, Any] = {"fixture_mode": bool(is_sim)}
    if not is_sim and plan and plan.get("branch") == ep.PLAN_B:
        fields["plan"] = plan
    if project_root is not None:
        fields["project_root"] = str(project_root)
    if plan_path is not None:
        fields["plan_path"] = str(plan_path)
    effective_bundle = bundle_dir if bundle_dir is not None else (
        plan.get("bundle_dir") if isinstance(plan, Mapping) else None
    )
    if effective_bundle is not None:
        fields["bundle_dir"] = str(effective_bundle)
    return fields


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------


def _resolve_pilot_phases(args: argparse.Namespace) -> list[str] | None:
    phases = getattr(args, "phase", None)
    if isinstance(phases, (list, tuple)) and phases:
        return list(phases)
    stop_after = getattr(args, "stop_after_phase", None)
    if isinstance(stop_after, str) and stop_after in ep.PILOT_PHASES:
        idx = ep.PILOT_PHASES.index(stop_after)
        return list(ep.PILOT_PHASES[: idx + 1])
    return None


def _cli_bundle_dir(args: argparse.Namespace) -> Path | str | None:
    raw = getattr(args, "bundle_dir", None)
    return raw if isinstance(raw, (str, Path)) else None


def _probe_failed(probe: Mapping[str, Any], mode: str, *, simulated: bool) -> bool:
    expected = ep.POWER_MODE_CONTRACTS[mode]
    return bool(
        probe.get("status") != "PASS" or probe.get("failures")
        or probe.get("mode") != mode or probe.get("mode_id") != expected["mode_id"]
        or Path(str(probe.get("template_path", ""))).name != expected["conf_basename"]
        or probe.get("online_cpus") != expected["online_cpus"]
        or probe.get("cpu_max_khz") != expected["cpu_max_khz"]
        or (not simulated and probe.get("cuda_sm_count") != 4)
    )


def _prior_pilot_seconds(root: Path, r2_id: str, mode: str) -> float:
    """Under the Pilot lock, charge all prior physical attempts, even failed or revised plans."""
    seconds = 0.0
    charges = []
    for directory in sorted(root.glob(f"*-pilot-{mode}-*")):
        path = directory / "pilot_materials.json"
        if directory.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError(f"unreconciled Pilot attempt: {directory.name}")
        rec = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=ep._unique_object)
        if (not isinstance(rec, dict) or rec.get("pilot_id") != directory.name
                or rec.get("mode") != mode or rec.get("r2_id") != r2_id
                or rec.get("execution_env") != "pilot" or rec.get("simulated") is not False
                or rec.get("physical_pilot", True) is not True
                or rec.get("credential_sha256") != ep.credential_digest(rec)):
            raise ValueError(f"inconsistent Pilot history: {path}")
        elapsed = rec.get("elapsed_s")
        if type(elapsed) not in (int, float) or elapsed < 0 or not math.isfinite(elapsed):
            raise ValueError(f"invalid historical elapsed_s: {path}")
        prior = rec.get("prior_elapsed_s", 0.0)
        material = rec.get("material")
        if (type(prior) not in (float, int) or not math.isfinite(prior) or prior < 0
                or not isinstance(material, dict) or material.get("elapsed_s") != elapsed
                or rec.get("total_elapsed_s") != prior + elapsed):
            raise ValueError(f"inconsistent elapsed fields: {path}")
        charges.append((prior, elapsed, path))
    # Same-second attempt names have a random suffix. Use the actual ledger order.
    for prior, elapsed, path in sorted(charges):
        if prior != seconds:
            raise ValueError(f"inconsistent elapsed fields: {path}")
        seconds += elapsed
    return seconds


def _pilot_source_paths(root: Path, local: Mapping[str, str], *, plan_b: bool = False) -> set[str]:
    """Reconstruct the runtime minimum locally, including lazy model imports."""
    entries = [f"{ep.PACK_DIR}/{source}.py" for source in (
        "benchmark/runner", "benchmark/pilot_executors", "benchmark/export_wrappers",
        "benchmark/streaming_frontends", "benchmark/deploy_loader", "verification/precision_audit",
        "measurement/timing_core", "measurement/memory_probe", "measurement/telemetry_collector",
        "measurement/recovery_trace",
    )]
    if plan_b:
        entries += [f"{ep.CONFIG_DIR}/recommended_parameters.json", f"{ep.CONFIG_DIR}/pilot-plan-b-v01.json"]
        entries += [name for name in local if name.startswith(ep.PACK_DIR + "/dispatch/") and name.endswith(".py")]
    registry = Path("scripts/network_training/neural/model.py")
    entries.extend([registry.as_posix(), "scripts/network_training/neural/models/complex_bridge_proto_net.py"])
    required = ep.import_closure(entries, root, local) | set(entries)
    for node in ast.walk(ast.parse((root / registry).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_ModelSpec":
            module = ast.literal_eval(node.args[0]).lstrip(".").replace(".", "/")
            required.add((registry.parent / (module + ".py")).as_posix())
    for source in list(required):
        for parent in Path(source).parents:
            init = (parent / "__init__.py").as_posix()
            if init in local:
                required.add(init)
    return required | {"README.md", f"{ep.CONFIG_DIR}/pilot-plan.json", ep.ASSET_PLAN,
                       "pyproject.toml", "uv.lock"}


def _verify_pilot_inventory(root: Path, probe: Mapping[str, Any], bindings: Mapping[str, Any] | None,
                            *, selected_plan: Path | None = None, plan=None) -> None:
    observed = probe["observed_digests"]
    files = observed["source_files"]
    local = ep.enumerate_snapshot(root)
    plan_b = plan is not None and plan.get("branch") == ep.PLAN_B
    if not isinstance(files, dict) or not _pilot_source_paths(root, local, plan_b=plan_b).issubset(files):
        raise ValueError("incomplete board source inventory")
    if selected_plan is not None and selected_plan.resolve().relative_to(root.resolve()).as_posix() not in files:
        raise ValueError("selected Pilot plan is missing from the board inventory")
    if any(local.get(k) != v or not isinstance(v, str) for k, v in files.items()):
        raise ValueError("deployed file differs from coordinator")
    layers = ep.code_digest_layers(root, snapshot={k: local[k] for k in files})
    if observed["code"] != ep.layer_digests(layers):
        raise ValueError("deployment digest differs from actual local file contents")
    if plan_b:
        if (selected_plan is None or ep.load_plan(selected_plan) != plan
                or observed.get("bundle_files") != plan["bundle_files"]
                or files[f"{ep.CONFIG_DIR}/recommended_parameters.json"] != plan["source_pilot"]["parameters_sha256"]):
            raise ValueError("E_B_INVENTORY: missing plan B source, parameter or bundle binding")
    if bindings:
        env = probe["env_manifest"]
        engine = bindings["engine"]
        expected = {k: v["sha256"] for k, v in bindings["files"].items()}
        if (observed.get("p1_files") != expected or env["board_model"] != engine["board_model"]
                or env["packages"]["tensorrt"] != engine["tensorrt"]
                or env["cuda"]["cuda_version"] != engine["cuda_version"]
                or env["cuda"]["compute_capability"] != engine["capability"]
                or engine["precision"] != "fp16" or engine["backend"] != "trt_accel"):
            raise ValueError("P1 assets, engine or target runtime mismatch")


def _check_p1_reply(task, reply, bindings, seen):
    """Reject replayed windows, reused workers and a different engine before admission."""
    effective = reply["effective_parameters"]
    payloads = reply["output_payloads"]

    def document(key):
        return json.loads(_decode_payload_bytes(payloads[key]), object_pairs_hook=ep._unique_object)

    if task["backend"] == "trt_accel":
        engine = bindings["files"]["trt_accel"]
        if (effective["engine_sha256"] != engine["sha256"]
                or not str(effective["engine_path"]).endswith("/" + engine["relpath"])
                or (task["experiment_kind"] == "memory_startup" and
                    document("memory_startup_row.json")["payload_bytes"] != engine["size_bytes"])):
            raise ValueError("P1 engine path, digest or size differs from authenticated inventory")
    if task["experiment_kind"] == "observer_aa":
        for item in document("timing.done.json")["passes"]:
            key = (reply["boot_id"], item["worker_pid"], item["start_ticks"])
            if key in seen:
                raise ValueError("reused P1 AA worker")
            seen.add(key)
        for name in ("per_window.csv", "repeat_per_window.csv"):
            digest = ep.sha256_bytes(_decode_payload_bytes(payloads[name]))
            if digest in seen:
                raise ValueError("cloned P1 AA windows")
            seen.add(digest)


def _record_swap_boundaries(history: list[dict[str, Any]], tid: str, pair: Mapping[str, Any]) -> None:
    """Track signed net growth from the first pre-task snapshot, including gaps."""
    for boundary in ("pre", "post"):
        sample = pair[boundary]
        free, stamp = sample["swap_free_bytes"], sample["t_mono_ns"]
        if (type(free) is not int or free < 0 or type(stamp) is not int or stamp <= 0
                or (history and stamp <= history[-1]["t_mono_ns"])):
            raise ValueError("E_PILOT_SWAP_BOUNDARY")
        growth = history[0]["swap_free_bytes"] - free if history else 0
        warning = growth > 1024**2
        history.append(dict(task_id=tid, boundary=boundary, t_mono_ns=stamp, swap_free_bytes=free,
                            net_growth_bytes=growth, warning=warning))
        if warning:
            _eprint(f"WARNING: cumulative SwapFree loss {growth} bytes > 1 MiB at {tid} {boundary}")


def _check_b_history(root: Path, history: Path, plan: dict) -> None:
    if any(history.glob("*-pilot-15W-*")):
        raise ValueError("E_B_REPEAT: inspect the existing confirmation instead of rerunning it")
    src = plan["source_pilot"]
    origin = root / "output/data" / ep.R2_SUPPLEMENT_DIR / src["r2_id"] / "pilot" / src["source_pilot_id"]
    materials = origin / "pilot_materials.json"
    doc = _load_json(materials)
    if (ep.sha256_file(materials) != src["source_materials_sha256"]
            or doc["plan_id"] != src["source_plan_id"] or doc["pilot_id"] != src["source_pilot_id"]
            or doc["r2_id"] != src["r2_id"] or doc["status"] != "PILOT" or doc["formal_credential"] is not False
            or ep.sha256_file(root / ep.CONFIG_DIR / "recommended_parameters.json") != src["parameters_sha256"]):
        raise ValueError("E_B_SOURCE: inconsistent 6676 or parameter bytes")


def _check_p3_history(root: Path, history: Path, plan: dict, prior_s: float) -> None:
    """Called under the physical Pilot lock, before creating an attempt or contacting the board."""
    binding = plan["confirmation"]
    source = binding["source_pilot_id"]
    configs = root / ep.CONFIG_DIR
    for path, key in ((configs / "recommended_parameters.json", "parameters_sha256"),
                      (configs / "p1-asset-bindings.json", "p1_bindings_sha256"),
                      (history / source / "pilot_materials.json", "source_materials_sha256")):
        if path.is_symlink() or ep.sha256_file(path) != binding[key]:
            raise ValueError(f"P3 evidence mismatch: {path.name}")
    previous = ep.load_plan(configs / "pilot-plan-15w-p2-v2.4.json")
    expected = [t["task_id"] for t in previous["task_manifest"]["tasks"]]
    rec = _load_json(history / source / "pilot_materials.json")
    if (previous["plan_id"] != binding["source_plan_id"] or rec["plan_id"] != previous["plan_id"]
            or rec["pilot_id"] != source or rec["status"] != "PILOT" or rec["errors"]
            or rec["formal_credential"] is not False or rec["physical_pilot"] is not True
            or rec["accepted_task_ids"] != expected or rec["dispatched_task_ids"] != expected
            or len(set(expected)) != 41 or rec["total_elapsed_s"] != prior_s):
        raise ValueError("P3 needs the complete, latest 6676 physical checkpoint")
    for path in history.glob("*-pilot-15W-*/pilot_materials.json"):
        if _load_json(path)["plan_id"] == plan["plan_id"]:
            raise ValueError(f"existing P3 attempt: {path.parent.name}")
    releases = 0
    for path in history.glob(".pilot.lock.*"):
        if not path.name.startswith((".pilot.lock.released.", ".pilot.lock.stale.")):
            continue
        lock = _load_json(path)
        if (lock.get("run_id") == source and lock.get("plan_id") == previous["plan_id"]
                and lock.get("exit_code") == EXIT_OK and lock.get("simulated") is False):
            releases += 1
        # EXIT_USAGE for this lock is reserved for pre-history rejection (no attempt created).
        if lock.get("plan_id") == plan["plan_id"] and lock.get("exit_code") != EXIT_USAGE:
            raise ValueError(f"prior P3 lock needs reconciliation: {path.name}")
    if releases != 1:
        raise ValueError("missing or duplicate 6676 lock release")


def _check_p3_probe(probe: dict, plan: dict) -> None:
    hw = probe["env_manifest"]["nvpmodel"]
    if (not probe.get("boot_id") or probe.get("lock_busy") is not False
            or probe.get("requested_mode") != "15W" or probe.get("plan_id") != plan["plan_id"]
            or probe.get("disk_free_bytes", 0) < plan["budget"]["disk_max_bytes"]
            or probe.get("gpu_max_freq_hz") != 612000000 or hw["gpu_max_freq_hz"] != 612000000
            or hw["active_conf_resolved"] != hw["etc_nvpmodel_conf_resolved"]
            or hw["active_conf_resolved"] != probe["template_path"]
            or probe["observed_digests"].get("p3_files") != plan["confirmation"]["p3_files"]):
        raise ValueError("P3 hardware, lock, space or asset mismatch")


def _p3_fresh_processes(task: dict, folder: Path, reply: dict, seen: set) -> None:
    """Check cross-task process reuse only after the individual traces passed validation."""
    def add(pid, ticks):
        if type(pid) is not int or type(ticks) is not int or min(pid, ticks) <= 0:
            raise ValueError("invalid P3 process identity")
        key = (reply["boot_id"], pid, ticks)
        if key in seen:
            raise ValueError("reused P3 process identity")
        seen.add(key)

    add(reply["pid"], reply["start_ticks"])
    if task["experiment_kind"] == "warmup_traj":
        worker = _load_json(folder / "warmup_verdict.json")["worker"]
        add(worker["worker_pid"], worker["start_ticks"])
    elif "rss_trace.csv" in task["expected_outputs"]:
        with (folder / "rss_trace.csv").open(encoding="utf-8-sig", newline="") as stream:
            workers = {(int(r["pid"]), int(r["start_ticks"])) for r in csv.DictReader(stream)}
        count = 3 if ep.PLAN_B in task["task_id"] else 27
        if len(workers) != (count if task["backend"] == "cpu_pulse" else 1):
            raise ValueError("wrong P3 RSS process count")
        for pid, ticks in workers:
            add(pid, ticks)


def _p3_rss_met(pulse: dict, interval_ms: float) -> bool:
    """Check the preselected interval after raw trace validation, regardless of the sparsest passing rate."""
    holds = [p for p in pulse["cpu_pulses"] if p["interval_ms"] == interval_ms and p["hold_ms"] == 20]
    judgements = [j for j in pulse["interval_evaluations"] if j["interval_ms"] == interval_ms]
    return (len(judgements) == 1 and judgements[0]["meets"] is True and len(holds) == 3
            and all(p["detected"] is True and abs(p["increment_bias_pct"]) <= 5 for p in holds))


def _p3_review(plan: dict, directory: Path, physical: bool, complete: bool) -> dict:
    """A collection PASS cannot select a control, change an interval or authorize a run."""
    result = dict(status="INCOMPLETE", formal_credential=False, automatic_reselection=False,
                  parameters_sha256=plan["confirmation"]["parameters_sha256"],
                  source_pilot_id=plan["confirmation"]["source_pilot_id"],
                  power_interval_ms=None, replay_interval_ms=None, warmup={})
    if not complete:
        return result
    for task in plan["task_manifest"]["tasks"]:
        if task["experiment_kind"] == "warmup_traj":
            tid = task["task_id"]
            verdict = _load_json(directory / "tasks" / tid / "warmup_verdict.json")
            candidates = verdict["candidate_verdicts"]
            if [c["candidate"] for c in candidates] != plan["warmup"]["candidates"]:
                raise ValueError("P3 candidate set changed")
            result["warmup"][tid] = {
                name: c["verdict"]["status"] for name, c in zip(("primary", "control"), candidates)
            }
    stable = len(result["warmup"]) == 3 and all(
        values == {"primary": "stable", "control": "stable"} for values in result["warmup"].values())
    result["status"] = ("OFFLINE_ONLY" if not physical else
                        "PENDING_INDEPENDENT_REVIEW" if stable else "UNRESOLVED")
    return result


def _verification_pilot(
    plan: dict,
    args: argparse.Namespace,
    layout: ep.OutputLayout,
    device: Device,
    project_root: Path | None = None,
) -> int:
    if plan["kind"] != "pilot":
        _eprint(f"ERROR: --profile pilot needs a kind=pilot plan, got {plan['kind']!r}")
        return EXIT_FAIL
    is_sim = _is_simulated_device(device) or layout.simulated
    include_conditional = bool(getattr(args, "include_conditional", False))
    selected_phases = _resolve_pilot_phases(args)
    p3 = plan["plan_id"] == ep.P3_CONFIRMATION_ID
    plan_b = plan.get("branch") == ep.PLAN_B
    if plan_b and (selected_phases is not None or include_conditional):
        _eprint("E_B_SCOPE: the confirmation manifest must run as one complete assignment")
        return EXIT_FAIL
    if p3:
        if args.mode != "15W" or selected_phases != ["P3"] or include_conditional:
            _eprint("ERROR: E_PHASE_PREREQUISITE: v2.5 requires exactly --mode 15W --phase P3")
            return EXIT_FAIL
    elif selected_phases and selected_phases != list(ep.PILOT_PHASES[:len(selected_phases)]):
        _eprint("ERROR: E_PHASE_PREREQUISITE: select consecutive phases beginning at P0")
        return EXIT_FAIL
    hard_cap_s = ep.mode_hard_cap_s(plan, args.mode)
    cooldown_max_s = float(plan["cooldown"]["max_s"])
    disk_min_bytes = int(plan["budget"].get("disk_max_bytes") or 0)
    runner_ctx = _runner_context_fields(
        is_sim=is_sim,
        project_root=project_root,
        plan_path=args.plan,
        plan=plan,
        bundle_dir=_cli_bundle_dir(args),
    )
    pilot_id = new_id("pilot", args.mode, plan["plan_id"])
    lock = ep.ExclusiveLock(
        layout.pilot_root() / ".pilot.lock",
        run_id=pilot_id,
        session=f"{os.getpid()}-{secrets.token_hex(3)}",
        guard=layout.guard,
        extra={"mode": args.mode, "plan_id": plan["plan_id"], "simulated": is_sim},
    )
    try:
        lock.acquire()
    except ep.LockError as exc:
        _eprint(f"ERROR: {exc.code}: {exc.message}")
        return EXIT_FAIL

    exit_code = EXIT_FAIL
    try:
        prior_s = 0.0
        physical = isinstance(device, SshDevice) and not is_sim
        if physical:
            try:
                if p3:
                    exit_code = EXIT_USAGE
                prior_s = _prior_pilot_seconds(layout.pilot_root(), plan["r2_id"], args.mode)
                if plan_b:
                    _check_b_history(Path(project_root), layout.pilot_root(), plan)
                if p3:
                    _check_p3_history(Path(project_root), layout.pilot_root(), plan, prior_s)
                    exit_code = EXIT_FAIL
            except (OSError, ValueError, KeyError, TypeError, OverflowError, ep.EdgePlanError) as exc:
                _eprint(f"ERROR: E_PILOT_BUDGET_HISTORY: {exc}")
                return EXIT_FAIL
            if hard_cap_s is not None and prior_s >= hard_cap_s:
                _eprint(f"ERROR: E_PILOT_BUDGET_EXHAUSTED: {prior_s} s used in {args.mode}")
                return EXIT_FAIL
        directory = layout.pilot_dir(pilot_id)
        errors: list[str] = []
        expected_tasks = ep.expand_tasks(
            plan, args.mode, profile="pilot", phases=selected_phases, include_conditional=include_conditional,
        )
        if physical and hard_cap_s is not None:
            estimate = sum(t["estimated_seconds"] for t in expected_tasks)
            reserved = estimate * (1 + plan["budget"]["safety_margin_frac"])
            if prior_s + reserved > hard_cap_s:
                _eprint(f"ERROR: E_PILOT_BUDGET_PREFLIGHT: {prior_s:.3f} s used, {reserved:.3f} s "
                        f"required with reserve, {hard_cap_s:.3f} s cap")
                return EXIT_FAIL
        ep.export_expected_csv(
            plan, args.mode, directory / "pilot_expected.csv",
            profile="pilot", phases=selected_phases, include_conditional=include_conditional, guard=layout.guard,
        )
        budget = ep.compute_plan_budget(plan, mode=args.mode)
        dispatched_records: list[dict[str, Any]] = []
        accepted_records: list[dict[str, Any]] = []
        legal_skipped_records: list[dict[str, Any]] = []
        stopped_records: list[dict[str, Any]] = []
        task_statuses: dict[str, str] = {}
        artifact_validations: dict[str, Any] = {}
        calibration: dict[str, Any] = {}
        task_results: list[dict[str, Any]] = []
        swap_history: list[dict[str, Any]] = []
        pilot_start_mono = PILOT_CLOCK()
        total_elapsed_s = 0.0
        consistency: dict[str, Any] | None = None
        p0_failed = False
        stop_reason: str | None = None

        def _mark_remaining(start_index: int, status_label: str) -> None:
            for rem in expected_tasks[start_index:]:
                rtid = rem["task_id"]
                if rtid not in task_statuses:
                    task_statuses[rtid] = status_label
                    stopped_records.append({"task_id": rtid, "status": status_label})

        def _write_pilot_materials() -> dict[str, Any]:
            elapsed_s = max(total_elapsed_s, PILOT_CLOCK() - pilot_start_mono) if physical else total_elapsed_s
            if hard_cap_s is not None and prior_s + elapsed_s > hard_cap_s and not errors:
                errors.append(f"E_PILOT_BUDGET: {prior_s + elapsed_s} s > {hard_cap_s} s")
            rec = {
                "schema": "topic11-edge-pilot-v2",
                "profile": "pilot",
                "execution_env": "simulation" if is_sim else "pilot",
                "simulated": is_sim,
                "authorizes_real_device": False,
                "status": "FAIL" if errors else "PILOT",
                **ep.provenance("pilot", plan["r2_id"], plan["plan_id"]),
                "pilot_id": pilot_id,
                "physical_pilot": physical,
                "mode": args.mode,
                "phases_requested": selected_phases,
                "include_conditional": include_conditional,
                "stop_reason": stop_reason,
                "hard_cap_s": hard_cap_s,
                "prior_elapsed_s": prior_s,
                "total_elapsed_s": prior_s + elapsed_s,
                "elapsed_s": elapsed_s,
                "formal_credential": False,
                "expected_task_count": len(expected_tasks),
                "dispatched_task_ids": [r["task_id"] for r in dispatched_records],
                "accepted_task_ids": [r["task_id"] for r in accepted_records],
                "legal_skipped_task_ids": [r["task_id"] for r in legal_skipped_records],
                "stopped_task_ids": [r["task_id"] for r in stopped_records],
                "task_statuses": task_statuses,
                "artifact_validations": artifact_validations,
                "task_consistency": consistency,
                "budget": budget,
                "material": {"tasks": task_results, "elapsed_s": elapsed_s},
                "errors": errors,
            }
            if physical and args.mode == "15W":
                rec["cumulative_swap"] = dict(warning_above_bytes=1024**2, boundaries=swap_history,
                                              warning=any(row["warning"] for row in swap_history))
            if physical:
                rec["authorization"] = device.assignment
            if p3:
                try:
                    rec["p3_review"] = _p3_review(plan, directory, physical, not errors)
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    errors.append(f"E_P3_REVIEW: {exc}")
                    rec["status"] = "FAIL"
            if calibration:
                rec["calibration_review"] = calibration
            rec["credential_sha256"] = ep.credential_digest(rec)
            ep.write_once_json(directory / "pilot_materials.json", rec, guard=layout.guard)
            return rec

        try:
            if not expected_tasks:
                errors.append("E_PILOT_EMPTY: no pilot tasks matched the requested mode/phase filter")
            else:
                bindings = None
                seen_processes = set()
                if physical:
                    runner_ctx["pilot_inventory"] = True
                    if p3:
                        runner_ctx["p3_files"] = plan["confirmation"]["p3_files"]
                    if p3 or any(t["phase"] == "P1" for t in expected_tasks):
                        bindings = json.loads((Path(project_root) / ep.CONFIG_DIR / "p1-asset-bindings.json").read_text())
                        runner_ctx["p1_bindings"] = bindings
                probe = _retry(device, lambda: device.probe(mode=args.mode, plan_id=plan["plan_id"], **runner_ctx))
                ep.write_once_json(directory / "probe_reply.json", probe, guard=layout.guard)
                if physical:
                    runner_ctx["physical_pilot"] = True
                    if p3:
                        _check_p3_probe(probe, plan)
                        runner_ctx["p3_boot_id"] = probe["boot_id"]
                    _verify_pilot_inventory(Path(project_root), probe, bindings,
                                            selected_plan=args.plan if hard_cap_s is None or plan_b else None,
                                            plan=plan if plan_b else None)
                    if plan_b:
                        runner_ctx.update(branch=ep.PLAN_B, bundle_files=plan["bundle_files"])
                        if type(probe.get("disk_free_bytes")) is not int:
                            raise ValueError("E_LOW_DISK: free space not established")
                if probe.get("mode") != args.mode:
                    errors.append(f"E_WRONG_MODE: device reports {probe.get('mode')}, requested {args.mode}")
                elif _probe_failed(probe, args.mode, simulated=is_sim):
                    errors.append(f"E_PROBE_FAILED: device probe failed ({probe.get('failures') or probe.get('status')})")
                elif probe.get("lock_busy"):
                    errors.append("E_DEVICE_BUSY: remote device reports an active lock")
                elif probe.get("disk_free_bytes") is not None and disk_min_bytes > 0 and int(probe["disk_free_bytes"]) < disk_min_bytes:
                    errors.append(
                        f"E_LOW_DISK: device free disk {probe['disk_free_bytes']} B < required {disk_min_bytes} B"
                    )
                else:
                    declared_tasks = {item["task_id"] for item in (ep._extract_raw_task_manifest(plan)[0] or [])}
                    for idx, task in enumerate(expected_tasks):
                        tid = task["task_id"]
                        # 1. P0 Hard-Stop Gate
                        if task["phase"] != "P0" and p0_failed:
                            stop_reason = stop_reason or "E_P0_HARD_STOP"
                            errors.append(f"E_P0_HARD_STOP: refusing to run {tid} (phase {task['phase']}) after P0 failure")
                            _mark_remaining(idx, "STOPPED_P0_GATE")
                            break
                        # 2. Dependency Gate
                        failed_dep = next(
                            (dep for dep in task.get("dependencies", []) if dep in declared_tasks and task_statuses.get(dep) != "PASS"),
                            None,
                        )
                        if failed_dep is not None:
                            stop_reason = f"E_DEPENDENCY_FAILED:{tid}:{failed_dep}"
                            errors.append(
                                f"E_DEPENDENCY_FAILED:{tid}:{failed_dep}: prerequisite ended with {task_statuses.get(failed_dep, 'NOT_RUN')}"
                            )
                            _mark_remaining(idx, "STOPPED_DEPENDENCY")
                            break
                        # 3. Pre-Task Remaining-Budget Check
                        wall_so_far = max(0.0, PILOT_CLOCK() - pilot_start_mono)
                        remaining_s = (None if hard_cap_s is None else
                                       hard_cap_s - prior_s - max(total_elapsed_s, wall_so_far))
                        if plan_b and remaining_s < sum(t["max_seconds"] for t in expected_tasks[idx:]):
                            stop_reason = f"E_PILOT_BUDGET_EXHAUSTED:{tid}"
                            errors.append(f"{stop_reason}: not enough time for remaining items including cooldown")
                            _mark_remaining(idx, "STOPPED_BUDGET")
                            break
                        if remaining_s is not None and remaining_s <= 0.0:
                            stop_reason = f"E_PILOT_BUDGET_EXHAUSTED:{tid}"
                            errors.append(
                                f"E_PILOT_BUDGET_EXHAUSTED:{tid}: remaining mode {args.mode} budget {remaining_s:.3f} s <= 0 (hard cap {hard_cap_s} s)"
                            )
                            _mark_remaining(idx, "STOPPED_BUDGET")
                            break

                        per_call_timeout_s = float(task["max_seconds"])
                        if remaining_s is not None:
                            per_call_timeout_s = min(per_call_timeout_s, remaining_s)
                        dispatched_records.append({
                            "task_id": tid, "phase": task["phase"], "mode": task["mode"],
                            "variant": task["variant"], "profile": task["profile"],
                            "config_id": task["config_id"], "backend": task["backend"], "round": task["round"],
                        })
                        if physical and (p3 or plan_b):
                            device.pilot_transport_path = layout.guard.check(directory / "transport" / f"{tid}.json")
                            ep.write_once_json(directory / "intent" / f"{tid}.json", {
                                "pilot_id": pilot_id, "plan_id": plan["plan_id"], "task_id": tid,
                                "boot_id": probe["boot_id"], "task_sha256": ep.canonical_sha256(task),
                            }, guard=layout.guard)
                        call_t0 = PILOT_CLOCK()
                        try:
                            # Mutating measurement call: NEVER wrap in _retry!
                            res = device.pilot_collect({
                                "r2_id": plan["r2_id"],
                                "pilot_id": pilot_id,
                                "plan_id": plan["plan_id"],
                                "mode": args.mode,
                                "task": task,
                                "budget_total_s": hard_cap_s,
                                "remaining_budget_s": remaining_s,
                                "per_item_max_s": float(task["max_seconds"]),
                                "call_timeout_s": per_call_timeout_s,
                                "execution_env": "simulation" if is_sim else "pilot",
                                **runner_ctx,
                            })
                        except DeviceTimeout as exc:
                            call_wall_s = max(0.0, PILOT_CLOCK() - call_t0)
                            total_elapsed_s += call_wall_s
                            _safe_abort_remote_job(device, f"{pilot_id}:{tid}", None)
                            task_statuses[tid] = "TIMEOUT"
                            stop_reason = f"E_PILOT_TIMEOUT:{tid}"
                            errors.append(f"E_PILOT_TIMEOUT:{tid}: {exc}")
                            if task["phase"] == "P0":
                                p0_failed = True
                                _mark_remaining(idx + 1, "STOPPED_P0_GATE")
                            else:
                                _mark_remaining(idx + 1, "STOPPED_BUDGET")
                            break
                        except KeyboardInterrupt:
                            _safe_abort_remote_job(device, f"{pilot_id}:{tid}", None)
                            task_statuses[tid] = "INTERRUPTED"
                            stop_reason = f"E_PILOT_INTERRUPTED:{tid}"
                            errors.append(f"E_PILOT_INTERRUPTED:{tid}: operator interrupted")
                            if p3:
                                _mark_remaining(idx + 1, "STOPPED_DEPENDENCY")
                            _write_pilot_materials()
                            raise

                        call_wall_s = max(0.0, PILOT_CLOCK() - call_t0)
                        task_results.append({key: val for key, val in res.items() if key != "output_payloads"})
                        if physical and args.mode == "15W" and "swap_boundaries" in res:
                            _record_swap_boundaries(swap_history, tid, res["swap_boundaries"])
                        if isinstance(device, SshDevice) and res.get("status") in ("PASS", "LEGAL_SKIP"):
                            mismatch = [key for key in ("task_id", "mode", "phase", "config_id", "backend", "round",
                                                         "variant", "profile", "experiment_kind", "loader", "order")
                                        if res.get(key) != task.get(key)]
                            if physical:
                                effective = res.get("effective_parameters") or {}
                                if args.mode == "15W" and "swap_boundaries" not in res:
                                    mismatch.append("missing_swap_boundaries")
                                if (res.get("physical_pilot") is not True or res.get("boot_id") != probe["boot_id"]
                                        or effective.get("virtual_clock") is not False
                                        or res.get("repeat") != task.get("repeat")):
                                    mismatch.append("physical_identity")
                                if plan_b and task["backend"] == "trt_accel":
                                    rel = f"engines/{task['config_id']}__trt_accel.engine"
                                    if (effective.get("engine_sha256") != plan["bundle_files"][rel]
                                            or effective.get("engine_path") != str(Path(device.bundle_dir) / rel)):
                                        mismatch.append("plan B engine identity")
                                if p3 and task["backend"] == "trt_accel":
                                    rel = f"engines/{task['config_id']}__trt_accel.engine"
                                    if (effective.get("engine_sha256") != runner_ctx["p3_files"][rel]
                                            or effective.get("engine_path") != str(Path(device.bundle_dir) / rel)):
                                        mismatch.append("P3 engine identity")
                                if bindings and task["phase"] == "P1":
                                    if res.get("p1_files") != probe["observed_digests"]["p1_files"]:
                                        mismatch.append("p1_files")
                                    try:
                                        _check_p1_reply(task, res, bindings, seen_processes)
                                    except (TypeError, ValueError, KeyError, ep.EdgePlanError) as exc:
                                        mismatch.append(str(exc))
                            if mismatch or res.get("execution_env") != "pilot":
                                task_statuses[tid] = "ENGINEERING_FAIL"
                                stop_reason = f"E_PILOT_REPLY_IDENTITY:{tid}"
                                errors.append(f"{stop_reason}: {mismatch}")
                                _mark_remaining(idx + 1, "STOPPED_DEPENDENCY")
                                break

                        # 4. Elapsed & Budget Accounting
                        raw_elapsed = res.get("elapsed_s")
                        if type(raw_elapsed) not in (int, float) or not math.isfinite(float(raw_elapsed)) or float(raw_elapsed) < 0.0:
                            task_statuses[tid] = "ENGINEERING_FAIL"
                            stop_reason = f"E_MISSING_ELAPSED:{tid}"
                            errors.append(f"E_MISSING_ELAPSED:{tid}: pilot reply omitted valid finite elapsed_s")
                            if task["phase"] == "P0":
                                p0_failed = True
                                _mark_remaining(idx + 1, "STOPPED_P0_GATE")
                            break
                        eff_elapsed = max(call_wall_s, float(raw_elapsed))
                        total_elapsed_s += eff_elapsed
                        effective_cumulative = prior_s + max(total_elapsed_s, max(0.0, PILOT_CLOCK() - pilot_start_mono))

                        if eff_elapsed > float(task["max_seconds"]):
                            task_statuses[tid] = "TIMEOUT"
                            stop_reason = f"E_PILOT_ITEM_BUDGET:{tid}"
                            errors.append(f"E_PILOT_ITEM_BUDGET:{tid}: elapsed {eff_elapsed} s > max {task['max_seconds']} s")
                            if hard_cap_s is not None and effective_cumulative > hard_cap_s:
                                errors.append(
                                    f"E_PILOT_BUDGET: cumulative elapsed {effective_cumulative} s exceeds mode {args.mode} hard cap {hard_cap_s} s"
                                )
                            if task["phase"] == "P0":
                                p0_failed = True
                                _mark_remaining(idx + 1, "STOPPED_P0_GATE")
                            else:
                                _mark_remaining(idx + 1, "STOPPED_BUDGET")
                            break
                        if hard_cap_s is not None and effective_cumulative > hard_cap_s:
                            task_statuses[tid] = "STOPPED_BUDGET"
                            stop_reason = f"E_PILOT_BUDGET:{tid}"
                            errors.append(
                                f"E_PILOT_BUDGET: cumulative elapsed {effective_cumulative} s exceeds mode {args.mode} hard cap {hard_cap_s} s"
                            )
                            _mark_remaining(idx + 1, "STOPPED_BUDGET")
                            break

                        # 5. Cooldown & Bartlett Recovery Pause Conditions
                        cooldown_s_raw = res.get("cooldown_s")
                        cooldown_s = float(cooldown_s_raw) if type(cooldown_s_raw) in (int, float) and math.isfinite(float(cooldown_s_raw)) else 0.0
                        if physical and plan_b and res.get("status") == "PASS" and (
                                cooldown_s < plan["cooldown"]["min_s"] or cooldown_s > raw_elapsed
                                or raw_elapsed - cooldown_s > task["calibration_parameters"]["net_max_s"]):
                            task_statuses[tid] = "ENGINEERING_FAIL"
                            stop_reason = f"E_B_ITEM_TIME:{tid}"
                            errors.append(stop_reason)
                            _mark_remaining(idx + 1, "STOPPED_BUDGET")
                            break
                        if res.get("cooldown_exceeded") or cooldown_s > cooldown_max_s:
                            task_statuses[tid] = "PAUSED_COOLDOWN"
                            stop_reason = f"E_COOLDOWN_OVERRUN:{tid}"
                            errors.append(
                                f"E_COOLDOWN_OVERRUN:{tid}: cooldown {cooldown_s:.2f} s > plan max {cooldown_max_s:.2f} s"
                            )
                            _mark_remaining(idx + 1, "PAUSED_COOLDOWN")
                            break
                        post_rec = res.get("post_exit_recovery")
                        # Advisory drift still requires full raw evidence validation below.
                        advisory = (ea.is_bartlett_pilot(task) and res.get("status") == "PASS"
                                    and isinstance(post_rec, Mapping)
                                    and post_rec.get("pause_next_round") is False)
                        if isinstance(post_rec, Mapping) and not advisory and (
                                post_rec.get("recovered") is False or post_rec.get("pause_next_round") is True):
                            task_statuses[tid] = "PAUSED_RECOVERY"
                            stop_reason = f"E_BARTLETT_RECOVERY_FAILED:{tid}"
                            errors.append(
                                f"E_BARTLETT_RECOVERY_FAILED:{tid}: {post_rec.get('reasons') or post_rec.get('error_code') or 'baseline not recovered'}"
                            )
                            _mark_remaining(idx + 1, "PAUSED_RECOVERY")
                            break

                        # 6. Status Taxonomy & Raw Artifact Validation / Recomputation
                        res_status = str(res.get("status") or "ENGINEERING_FAIL")
                        is_legal_skip = res_status == "LEGAL_SKIP"
                        if is_legal_skip:
                            skip_reason = res.get("legal_skip_reason")
                            if (p3 or task["phase"] in ("P0", "P1") or ea.is_bartlett_pilot(task)
                                    or not isinstance(skip_reason, str) or not skip_reason.strip()):
                                task_statuses[tid] = "ENGINEERING_FAIL"
                                stop_reason = f"E_LEGAL_SKIP_UNJUSTIFIED:{tid}"
                                errors.append(f"E_LEGAL_SKIP_UNJUSTIFIED:{tid}: LEGAL_SKIP requires non-empty legal_skip_reason")
                                if task["phase"] == "P0":
                                    p0_failed = True
                                    _mark_remaining(idx + 1, "STOPPED_P0_GATE")
                                break
                        if (res_status in ("PASS", "LEGAL_SKIP") and type(res.get("measurement_exit")) is int
                                and res["measurement_exit"] == 0):
                            safe_tdir = ep._safe_member(tid.replace(":", "_"))
                            val_report, art_errors = _persist_and_validate_pilot_artifacts(
                                local_task_dir=directory / "tasks" / safe_tdir,
                                task=task,
                                res=res,
                                guard=layout.guard,
                                device=device,
                                legal_skip=is_legal_skip,
                                expected_identity={"plan_id": plan["plan_id"], "r2_id": plan["r2_id"],
                                                   "pilot_id": pilot_id},
                            )
                            if val_report is not None:
                                artifact_validations[tid] = val_report
                            if art_errors:
                                task_statuses[tid] = "ENGINEERING_FAIL"
                                stop_reason = f"E_ARTIFACT_VALIDATION:{tid}"
                                errors.extend(art_errors)
                                if task["phase"] == "P0":
                                    p0_failed = True
                                    _mark_remaining(idx + 1, "STOPPED_P0_GATE")
                                break

                            if physical and (p3 or plan_b):
                                try:
                                    _p3_fresh_processes(task, directory / "tasks" / tid, res, seen_processes)
                                except (KeyError, TypeError, ValueError, OSError) as exc:
                                    task_statuses[tid] = "ENGINEERING_FAIL"
                                    stop_reason = f"E_P3_PROCESS:{tid}"
                                    errors.append(f"{stop_reason}: {exc}")
                                    break
                            if p3 and task["backend"] == "cpu_pulse":
                                pulse = _load_json(directory / "tasks" / tid / "cpu_pulse_calibration.json")
                                if not _p3_rss_met(pulse, plan["sampling"]["memory_interval_ms"]["selected"]):
                                    task_statuses[tid] = "SCIENTIFIC_FAIL"
                                    stop_reason = f"E_P3_RSS_INTERVAL:{tid}"
                                    errors.append(stop_reason)
                                    break
                            observed_entry: dict[str, Any] = {}
                            for field in ("task_id", "phase", "mode", "variant", "profile", "config_id", "backend", "round"):
                                if field in res and res[field] is not None:
                                    observed_entry[field] = res[field]
                            if is_legal_skip:
                                task_statuses[tid] = "LEGAL_SKIP"
                                legal_skipped_records.append(observed_entry)
                            else:
                                task_statuses[tid] = "PASS"
                                accepted_records.append(observed_entry)
                                if advisory and post_rec["details"]["warning_codes"]:
                                    drop = post_rec["details"]["mem_available_drop_mib"]
                                    _eprint(f"WARNING: {tid} system MemAvailable drop {drop:.3f} MiB > 40 MiB")
                        else:
                            if res_status in ep.TASK_STATUSES and res_status not in ("PASS", "LEGAL_SKIP"):
                                eff_status = res_status
                            elif res.get("scientific_fail"):
                                eff_status = "SCIENTIFIC_FAIL"
                            else:
                                eff_status = "ENGINEERING_FAIL"
                            task_statuses[tid] = eff_status
                            errors.append(
                                f"E_PILOT_STEP:{tid}: device reported status={res_status!r} "
                                f"(classified={eff_status}, measurement_exit={res.get('measurement_exit')})"
                            )
                            if task["phase"] == "P0":
                                p0_failed = True
                                stop_reason = f"E_P0_HARD_STOP:{tid}"
                                _mark_remaining(idx + 1, "STOPPED_P0_GATE")
                                break
                            if physical or p3 or task["phase"] == "P1":
                                for later in expected_tasks[idx+1:]:
                                    if tid in later.get("dependencies", ()):
                                        errors.append(f"E_DEPENDENCY_FAILED:{later['task_id']}:{tid}")
                                stop_reason = f"E_PILOT_HARD_STOP:{tid}"
                                _mark_remaining(idx + 1, "STOPPED_DEPENDENCY")
                                break
                    if not errors:
                        try:
                            consistency = ep.verify_task_set_consistency(
                                expected_tasks,
                                dispatched_records,
                                accepted_records,
                                legal_skipped_records=legal_skipped_records,
                            )
                            if any(t["calibration_parameters"].get("observer_v2") for t in expected_tasks):
                                from scripts.remote_workflow.jetson_pack.verification.observer import observer_report
                                calibration["observer"] = observer_report(expected_tasks, directory / "tasks")
                            groups = {}
                            for task in expected_tasks:
                                if task["calibration_parameters"].get("increment_v2"):
                                    path = directory / "tasks" / task["task_id"] / "pilot_result.json"
                                    power_result = json.loads(path.read_text())
                                    if power_result["status"] == "LEGAL_SKIP":
                                        calibration.setdefault("skipped_power", []).append(task["task_id"])
                                        continue
                                    audit = power_result["power"]["increment_audit"]
                                    groups.setdefault(audit["workload"], []).append(audit)
                            if groups:
                                calibration["power"] = {k: ea.compare_increments(v) for k, v in groups.items()}
                            if calibration.get("skipped_power"):
                                calibration.setdefault("power", {})["replay_1hz"] = dict(
                                    status="UNRESOLVED", reasons=["LEGAL_SKIP"], selected_interval_ms=None)
                        except ep.PlanValidationError as exc:
                            errors.append(f"{exc.code}: {exc.message}")
        except (DeviceError, ep.EdgePlanError, ValueError, TypeError, KeyError, OSError) as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            if not (directory / "probe_reply.json").exists():
                ep.write_once_json(directory / "probe_error.json", {"errors": errors, "mode": args.mode,
                                   "transport": getattr(device, "last_probe_transport", None),
                                   "plan_id": plan["plan_id"], "pilot_id": pilot_id}, guard=layout.guard)

        if p3 and errors:
            for sent in dispatched_records:
                task_statuses.setdefault(sent["task_id"], "OUTCOME_UNKNOWN")
            stop_reason = stop_reason or errors[0]
            _mark_remaining(0, "STOPPED_DEPENDENCY")
        record = _write_pilot_materials()
        for err_msg in errors:
            _eprint(f"ERROR: {err_msg}")
        print(f"pilot materials: {directory / 'pilot_materials.json'} (status {record['status']}; not a credential)")
        exit_code = EXIT_FAIL if errors else EXIT_OK
        return exit_code
    finally:
        lock.release(exit_code)


def _check_b_v3(vdir, refs, payloads, *, transferred=False):
    """Check transport and bit identity only. V7 independently reconstructs the differences."""
    meta = "raw/V3_evidence.json"
    arrays = json.loads((vdir / meta).read_bytes(), object_pairs_hook=ep._unique_object)["v3_arrays"]
    platform = arrays["platform"]
    if (not all(isinstance(platform[k], str) and platform[k] for k in ("host", "machine", "python", "numpy"))
            or not all(ep._SHA_RE.fullmatch(platform[k]) for k in ("source_sha256", "pressure_sha256", "h5_sha256"))):
        raise ValueError("incomplete platform identity")
    expected = {meta}
    zero_bytes = {"left": bytes.fromhex("00000080 0000803f 000080bf"),
                  "right": bytes.fromhex("00000000 0100803f 010080bf")}
    for name, indices in (("h5", list(range(700))), ("continuous", [*range(50), 57]),
                          ("wrap", [0, 1, 2, 57, 698, 699, 0]), ("zeros", [0, 1, 2])):
        group = arrays[name]
        shape = [3] if name == "zeros" else [len(indices), 1, 2, 231, 64]
        if (ep.canonical_bytes(group["indices"]) != ep.canonical_bytes(indices)
                or not isinstance(group["max_abs"], list) or len(group["max_abs"]) != len(indices)
                or not all(ep._is_num(x) and 0 <= x for x in group["max_abs"])
                or (name == "h5" and max(group["max_abs"]) > 1e-5)):
            raise ValueError(f"wrong window order or absolute differences: {name}")
        if name != "h5":
            ulp = group["max_ulp"]
            if (not isinstance(ulp, list) or len(ulp) != len(indices)
                    or not all(type(x) is int and 0 <= x <= 1 for x in ulp)
                    or (name == "zeros" and ulp != [0, 1, 1])):
                raise ValueError(f"invalid ULP record: {name}")
        for side in ("left", "right"):
            rel = f"raw/v3/{name}_{side}.bin"
            expected.add(rel)
            file = vdir / rel
            descriptor = dict(relpath=rel, dtype="<f4", size_bytes=4 * math.prod(shape),
                              shape=shape, sha256=ep.sha256_file(file))
            if (ep.canonical_bytes(group[side]) != ep.canonical_bytes(descriptor)
                    or file.stat().st_size != descriptor["size_bytes"]
                    or (not transferred and payloads[rel]["encoding"] != "base64")
                    or (name == "zeros" and file.read_bytes() != zero_bytes[side])):
                raise ValueError(f"lost or changed raw array: {rel}")
    if (set(payloads) != ({meta} if transferred else expected)
            or len(refs) != len(expected) or {r["relpath"] for r in refs} != expected):
        raise ValueError("V3 requires metadata and eight individual binary files")


def _collect_and_verify_step_evidence(
    step: str,
    reply: Mapping[str, Any],
    vdir: Path,
    guard: ep.PathGuard,
    *, plan_b: bool = False, ssh_device: SshDevice | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Verify raw evidence files returned by a verification step on disk (rejects missing/tampered/stub files)."""
    errors: list[str] = []
    verified_refs: list[dict[str, Any]] = []
    transferred = plan_b and step in transfer.FOLDERS and ssh_device is not None
    if transferred:
        try:
            transfer.fetch_step(step, reply, vdir, guard, assignment=ssh_device.assignment, runner=ssh_device._runner)
        except (KeyError, TypeError, OSError, ValueError, ep.EdgePlanError, subprocess.SubprocessError) as exc:
            raise DeviceError(f"E_TRANSFER: {step}: {exc}") from exc
    # Optional inline raw payloads (used when remote SSH runner returns evidence bytes/JSON to be persisted locally)
    for rel, content in (reply.get("evidence_payloads") or {}).items():
        safe_rel = ep._safe_member(str(rel))
        if not safe_rel.startswith("raw/") or (vdir / safe_rel).exists():
            raise DeviceError(f"E_EVIDENCE: {step} payload outside raw/ or already present: {safe_rel}")
        ep.atomic_write_bytes(vdir / safe_rel, _decode_payload_bytes(content), guard=guard)
    raw_files = list(reply.get("evidence_files") or [])
    if not raw_files:
        return [], [f"E_EVIDENCE_MISSING: step {step} produced no raw evidence_files"]
    real_vdir = Path(os.path.realpath(vdir))
    for idx, item in enumerate(raw_files):
        if not isinstance(item, Mapping):
            errors.append(f"E_EVIDENCE: {step} evidence_files[{idx}] is not an object")
            continue
        relpath = item.get("relpath")
        expected_sha = item.get("sha256")
        expected_size = item.get("size_bytes")
        if not isinstance(relpath, str) or not isinstance(expected_sha, str) or type(expected_size) is not int:
            errors.append(f"E_EVIDENCE: {step} evidence_files[{idx}] lacks relpath/size_bytes/sha256")
            continue
        try:
            safe_rel = ep._safe_member(relpath)
        except ep.PublishError as exc:
            errors.append(f"E_EVIDENCE: {step} unsafe evidence path: {exc}")
            continue
        target = vdir / safe_rel
        if target.is_symlink() or not target.is_file() or not ep._is_within(Path(os.path.realpath(target)), real_vdir):
            errors.append(f"E_EVIDENCE: {step} raw evidence {safe_rel} missing or unsafe")
            continue
        actual_size = target.stat().st_size
        if actual_size <= 0 or actual_size != expected_size:
            errors.append(f"E_EVIDENCE: {step} raw evidence {safe_rel} size {actual_size} != {expected_size}")
            continue
        actual_sha = ep.sha256_file(target)
        if actual_sha != expected_sha:
            errors.append(f"E_EVIDENCE: {step} raw evidence {safe_rel} SHA-256 differs")
            continue
        if ep._is_bare_pass_stub(target):
            errors.append(f"E_EVIDENCE_STUB: {step} raw evidence {safe_rel} is a bare PASS stub")
            continue
        verified_refs.append({
            "relpath": safe_rel,
            "size_bytes": actual_size,
            "sha256": actual_sha,
            "step": step,
            "raw_artifact": True,
        })
    if plan_b and step == "V3" and not errors:
        try:
            _check_b_v3(vdir, verified_refs, reply["evidence_payloads"], transferred=transferred)
        except (OSError, KeyError, TypeError, ValueError, ep.EdgePlanError) as exc:
            errors.append(f"E_B_V3: {exc}")
    return verified_refs, errors


def _verification_full(
    plan: dict,
    args: argparse.Namespace,
    layout: ep.OutputLayout,
    prod_layout: ep.OutputLayout,
    device: Device,
    project_root: Path,
    *,
    haiqin_verifier: HaiqinVerifier | None = None,
) -> int:
    if plan["kind"] != "formal":
        _eprint("ERROR: a full verification credential can only be issued for a kind=formal plan")
        return EXIT_FAIL
    is_sim = _is_simulated_device(device) or layout.simulated
    runner_ctx = _runner_context_fields(
        is_sim=is_sim,
        project_root=project_root,
        plan_path=args.plan,
        plan=plan,
        bundle_dir=_cli_bundle_dir(args),
    )
    mode = args.mode
    vid = new_id("verify", mode, plan["plan_id"])
    lock = ep.ExclusiveLock(
        layout.verification_root() / ".verify.lock",
        run_id=vid,
        session=f"{os.getpid()}-{secrets.token_hex(3)}",
        guard=layout.guard,
        extra={"mode": mode, "plan_id": plan["plan_id"], "simulated": is_sim},
    )
    try:
        lock.acquire()
    except ep.LockError as exc:
        _eprint(f"ERROR: {exc.code}: {exc.message}")
        return EXIT_FAIL

    exit_code = EXIT_FAIL
    try:
        vdir = layout.verification_dir(vid)
        steps: dict[str, dict[str, Any]] = {}
        errors: list[str] = []
        dependencies: dict[str, dict[str, Any]] = {}
        evidence_refs: list[dict[str, Any]] = []
        freeze_path = prod_layout.frozen_dir(plan["plan_id"]) / "freeze_manifest.json"
        freeze: dict[str, Any] | None = None
        freeze_sha = "0" * 64
        observed_digests: dict[str, Any] = {}

        def record_step(step: str, status: str, detail: Mapping[str, Any]) -> None:
            document = {
                **ep.provenance("verification", plan["r2_id"], plan["plan_id"]),
                "execution_env": "simulation" if is_sim else "formal",
                "simulated": is_sim,
                "step": step,
                "name": VERIFICATION_STEP_NAMES[step],
                "status": status,
                "mode": mode,
                "detail": dict(detail),
            }
            path = vdir / "steps" / f"{step}.json"
            sha = ep.write_once_json(path, document, guard=layout.guard)
            steps[step] = {"status": status, "evidence": [{"path": f"steps/{step}.json", "sha256": sha}]}
            if status != "PASS":
                errors.append(f"{step}: {detail.get('error') or detail.get('reason') or status}")

        try:
            freeze, freeze_sha = ep.load_freeze_manifest(freeze_path)
            freeze = ep.freeze_for_mode(freeze, mode)
        except (OSError, ValueError, ep.EdgePlanError) as exc:
            errors.append(f"E_FREEZE_MISSING: cannot load {freeze_path}: {exc}")

        freeze_wire: dict[str, Any] | None = None
        if freeze is not None:
            freeze_wire = {
                "schema": freeze.get("schema"),
                "r2_id": freeze.get("r2_id"),
                "plan_id": freeze["plan_id"],
                "plan_kind": freeze.get("plan_kind"),
                "modes": freeze.get("modes"),
                "plan_files": freeze.get("plan_files", {}),
                "parameter_files": freeze.get("parameter_files", {}),
                "input_signatures": freeze.get("input_signatures", {}),
                "weights": freeze.get("weights", {}),
                "references": freeze.get("references", {}),
                "engines": freeze.get("engines", {}),
                "environment": freeze.get("environment", {}),
                "digests": freeze["digests"],
            }

        try:
            # V1: frozen identity (live local computation + actual device observed digests) ---
            if freeze is not None and freeze_wire is not None:
                current = ep.code_digest_layers(project_root)
                obs_code = ep.layer_digests(current)
                observed_digests["code"] = obs_code
                change = ep.classify_change(freeze["code_digest_layers"], current)
                plan_sha = ep.sha256_file(args.plan)
                plan_ok = plan_sha in {r["sha256"] for r in freeze["plan_files"].values()}
                keys_ok = freeze["expected_keys"].get(mode, {}).get("sha256") == ep.keys_digest(ep.expand_keys(plan, mode))
                local_digest_ok = True
                local_digest_err = None
                try:
                    ep.check_b_preparation(project_root, plan, freeze)
                    live_local = ep.compute_local_digests(
                        project_root=project_root, plan=plan, plan_path=args.plan, freeze_manifest=freeze,
                    )
                    for cat in ("plan", "params", "assets"):
                        observed_digests[cat] = live_local[cat]
                        if live_local[cat] != ep._get_digest_category(freeze["digests"], cat):
                            local_digest_ok = False
                            local_digest_err = f"E_V1_LOCAL_{cat.upper()}_DRIFT: local {cat} digest differs from freeze"
                            break
                except ep.EdgePlanError as exc:
                    local_digest_ok = False
                    local_digest_err = f"{exc.code}: {exc.message}"
                detail: dict[str, Any] = {
                    "classification": change,
                    "plan_file_in_freeze": plan_ok,
                    "keys_match_freeze": keys_ok,
                    "local_digests_match_freeze": local_digest_ok,
                }
                if change["credentials_valid"] and plan_ok and keys_ok and local_digest_ok and freeze["plan_id"] == plan["plan_id"]:
                    expected = {
                        "code": freeze["digests"]["code"],
                        "plan": freeze["digests"].get("plan"),
                        "params": freeze["digests"]["params"],
                        "assets": freeze["digests"].get("assets"),
                        "weights": freeze["digests"].get("weights"),
                        "references": freeze["digests"].get("references"),
                    }
                    try:
                        # Mutating verification step: NEVER wrap in _retry!
                        reply = device.run_step("V1", {
                            "mode": mode,
                            "verification_id": vid,
                            "plan_id": plan["plan_id"],
                            "plan": plan,
                            "freeze_manifest": freeze_wire,
                            "expected": expected,
                            "evidence_dir": str(vdir / "raw"),
                            "execution_env": "simulation" if is_sim else "formal",
                            **runner_ctx,
                        })
                        deployed = dict(reply.get("observed_digests") or reply.get("digests") or {})
                        for cat in ("params", "plan", "assets", "weights", "references"):
                            if cat in deployed and deployed[cat] is not None:
                                observed_digests[cat] = deployed[cat]
                        if "code" in deployed and isinstance(deployed["code"], dict):
                            observed_digests["code"] = deployed["code"]
                        step_refs, ev_errors = _collect_and_verify_step_evidence("V1", reply, vdir, layout.guard)
                        evidence_refs.extend(step_refs)
                        v1_drift = []
                        if deployed.get("params") != expected["params"]:
                            v1_drift.append("params")
                        if not ep.same_digest("code", deployed.get("code"), expected["code"]):
                            v1_drift.append("code")
                        for opt_cat in ("plan", "assets", "weights", "references"):
                            if expected.get(opt_cat) is not None and deployed.get(opt_cat) != expected[opt_cat]:
                                v1_drift.append(opt_cat)
                        if reply.get("status") == "PASS" and not v1_drift and not ev_errors:
                            record_step("V1", "PASS", {**detail, "observed_digests": deployed})
                        else:
                            err_msg = (
                                str(reply["failures"][0]) if reply.get("failures")
                                else ev_errors[0] if ev_errors
                                else f"E_V1_DEPLOYED_DIGEST: board copy differs from freeze ({v1_drift})"
                            )
                            record_step("V1", "FAIL", {**detail, "observed_digests": deployed, "error": err_msg})
                    except DeviceError as exc:
                        record_step("V1", "FAIL", {**detail, "error": f"{type(exc).__name__}: {exc}"})
                else:
                    err_msg = local_digest_err or "E_V1_LOCAL_CHANGE: code, plan file or key set differs from the freeze"
                    record_step("V1", "FAIL", {**detail, "error": err_msg})
            else:
                record_step("V1", "FAIL", {"error": errors[-1]})

            # V2..V7 only while everything before passed (no silently shrunken scope) ---------
            for step in VERIFICATION_STEPS[1:]:
                if any(s["status"] != "PASS" for s in steps.values()) or freeze is None or freeze_wire is None:
                    break
                expected = {
                    k: freeze["digests"].get(k)
                    for k in ("params", "device", "runtime", "engine", "engines", "inputs", "weights", "references")
                }
                payload: dict[str, Any] = {
                    "expected": expected,
                    "mode": mode,
                    "verification_id": vid,
                    "plan_id": plan["plan_id"],
                    "plan": plan,
                    "freeze_manifest": freeze_wire,
                    "dependencies": plan["dependencies"],
                    **plan.get("verification_paths", {}),
                    "evidence_dir": str(vdir / "raw"),
                    "execution_env": "simulation" if is_sim else "formal",
                    **runner_ctx,
                }
                probe_reply: dict[str, Any] = {}
                try:
                    if step == "V2":
                        probe_reply = _retry(device, lambda: device.probe(mode=mode, plan_id=plan["plan_id"], **runner_ctx))
                        if probe_reply.get("mode") != mode:
                            record_step("V2", "FAIL", {
                                "error": f"E_WRONG_MODE: device reports {probe_reply.get('mode')}, requested {mode}",
                                "probe": probe_reply,
                            })
                            break
                        if _probe_failed(probe_reply, mode, simulated=is_sim):
                            record_step("V2", "FAIL", {
                                "error": f"E_PROBE_FAILED: board probe failed ({probe_reply.get('failures') or probe_reply.get('status')})",
                                "probe": probe_reply,
                            })
                            break
                        if probe_reply.get("lock_busy"):
                            record_step("V2", "FAIL", {
                                "error": "E_DEVICE_BUSY: remote device reports an active lock",
                                "probe": probe_reply,
                            })
                            break
                    # Mutating verification step: NEVER wrap in _retry!
                    reply = device.run_step(step, payload)
                except DeviceError as exc:
                    record_step(step, "FAIL", {"error": f"{type(exc).__name__}: {exc}"})
                    break

                status, detail = reply.get("status", "FAIL"), dict(reply.get("detail", {}))
                try:
                    step_refs, ev_errors = _collect_and_verify_step_evidence(
                        step, reply, vdir, layout.guard, plan_b=plan.get("branch") == ep.PLAN_B,
                        ssh_device=device if isinstance(device, SshDevice) else None)
                except (DeviceError, ep.EdgePlanError, ValueError, OSError) as exc:
                    record_step(step, "FAIL", {"error": f"E_EVIDENCE: {exc}"})
                    break
                evidence_refs.extend(step_refs)
                if status == "PASS" and ev_errors:
                    status = "FAIL"
                    detail["error"] = ev_errors[0]

                if step == "V2":
                    obs_v2 = dict(probe_reply.get("observed_digests") or {})
                    obs_v2.update(reply.get("observed_digests") or reply.get("digests") or {})
                    for name in ("device", "runtime", "inputs", "weights", "references"):
                        if name in obs_v2 and obs_v2[name] is not None:
                            observed_digests[name] = obs_v2[name]
                    obs_eng = obs_v2.get("engines") if obs_v2.get("engines") is not None else obs_v2.get("engine")
                    if obs_eng is not None:
                        observed_digests["engine"] = obs_eng
                        observed_digests["engines"] = obs_eng
                    for name in ("device", "runtime", "engine", "inputs", "weights", "references"):
                        cat = "engines" if name == "engine" else name
                        exp_val = ep._get_digest_category(expected, cat)
                        got_val = ep._get_digest_category(obs_v2, cat)
                        if exp_val is not None and got_val != exp_val:
                            status = "FAIL"
                            detail["error"] = f"E_V2_{name.upper()}_DIGEST: board {name} fingerprint differs from the freeze"
                            break
                    detail["observed_digests"] = obs_v2
                if step == "V4":
                    problems = ep.evaluate_dependencies(plan, reply.get("dependencies", []))
                    if problems:
                        status, detail["error"] = "FAIL", f"E_V4_DEPENDENCIES: {problems}"
                    for dep in reply.get("dependencies", []):
                        prior = dependencies.get(dep["dep_id"])
                        if prior is None or (dep["status"] != "PASS"):
                            dependencies[dep["dep_id"]] = dict(dep)
                if step == "V6":
                    drills = detail.get("drills", {})
                    missing = [d for d in FAILURE_DRILLS if drills.get(d, {}).get("rejected") is not True]
                    if missing:
                        status, detail["error"] = "FAIL", f"E_V6_NOT_REJECTED: {missing}"
                if step == "V7" and status == "PASS":
                    manifests = reply.get("manifests", {})
                    # Compare the shared raw evidence file set across Mac, haiqin, and Jetson (never echo local_manifest to Jetson).
                    local_names = [r["relpath"] for r in evidence_refs if r["step"] != "V7"]
                    local = _file_manifest(vdir, local_names)
                    jetson_manifest = manifests.get("jetson", {})
                    haiqin_manifest: dict[str, Any] | None = None
                    haiqin_error: str | None = None
                    if haiqin_verifier is not None:
                        try:
                            haiqin_manifest = dict(haiqin_verifier({
                                "r2_id": plan["r2_id"], "plan_id": plan["plan_id"],
                                "verification_id": vid, "mode": mode, "local_manifest": local, "vdir": vdir,
                                "contract": None if is_sim else {
                                    "r2_id": plan["r2_id"], "plan_id": plan["plan_id"],
                                    "verification_id": vid, "mode": mode, "digests": freeze["digests"],
                                    "dependencies": {d["dep_id"]: d.get("binding", {}) for d in plan["dependencies"]},
                                    "drills": FAILURE_DRILLS,
                                    **({"mem_available_policy": plan["mem_available_policy"]}
                                       if "mem_available_policy" in plan else {}),
                                    **({"branch": ep.PLAN_B, "bundle_files": plan["bundle_files"]}
                                       if plan.get("branch") == ep.PLAN_B else {}),
                                },
                            }))
                        except (ehv.HaiqinVerifierError, OSError, ValueError, RuntimeError) as exc:
                            haiqin_error = f"E_V7_HAIQIN_VERIFIER: {exc}"
                    elif is_sim and isinstance(device, SimulatedDevice):
                        try:
                            haiqin_manifest = _default_simulated_haiqin_verifier(
                                device, {"local_manifest": local, "vdir": vdir},
                            )
                        except (ehv.HaiqinVerifierError, OSError, ValueError, RuntimeError) as exc:
                            haiqin_error = f"E_V7_HAIQIN_VERIFIER: {exc}"
                    else:
                        haiqin_error = "E_V7_NO_HAIQIN_VERIFIER: independent haiqin verifier is required for V7"
                    if haiqin_error is not None or haiqin_manifest is None:
                        status = "FAIL"
                        detail["error"] = haiqin_error or "E_V7_NO_HAIQIN_VERIFIER: independent haiqin verifier is required for V7"
                    else:
                        report = ep.three_end_verify(local, haiqin_manifest, jetson_manifest)
                        detail["three_end"] = report
                        detail["haiqin_recomputed"] = haiqin_manifest.get("recomputed")
                        if haiqin_manifest.get("task_record"):
                            detail["haiqin_record"] = haiqin_manifest["task_record"]
                        if report["status"] != "PASS":
                            status, detail["error"] = "FAIL", f"E_V7_THREE_END: manifests differ ({report.get('errors') or 'mismatch'})"
                if status != "PASS" and reply.get("failures"):
                    detail["error"] = str(reply["failures"][0])
                record_step(step, status, detail)
        except KeyboardInterrupt:
            unfinished = VERIFICATION_STEPS[min(len(steps), len(VERIFICATION_STEPS) - 1)]
            record_step(unfinished, "FAIL", {"error": "E_INTERRUPTED: Ctrl+C during this step"})

        checks = {s: ({**steps[s]} if s in steps else {"status": "NOT_RUN", "evidence": []}) for s in VERIFICATION_STEPS}
        dep_list = []
        for dep_id, dep in sorted(dependencies.items()):
            evidence = list(steps.get("V4", {}).get("evidence", []))
            dep_list.append({"dep_id": dep_id, "method": dep["method"], "status": dep["status"], "evidence": evidence})
        all_pass = all(c["status"] == "PASS" for c in checks.values())
        if freeze is None:
            record = {
                "schema": ep.CREDENTIAL_SCHEMA, "kind": "verification", "profile": "full",
                "execution_env": "simulation" if is_sim else "formal",
                "simulated": is_sim, "authorizes_real_device": False,
                "status": "FAIL",
                **ep.provenance("verification", plan["r2_id"], plan["plan_id"]),
                "verification_id": vid, "mode": mode, "errors": errors, "checks": checks,
                "evidence_refs": evidence_refs,
            }
            record["credential_sha256"] = ep.credential_digest(record)
            ep.write_once_json(vdir / "verification.json", record, guard=layout.guard)
            _eprint(f"ERROR: {errors[0]}")
            print(f"verification FAILED: {vdir / 'verification.json'}")
            exit_code = EXIT_FAIL
            return exit_code

        # Verify ACTUAL observed_digests via merge_verified_digests against freeze["digests"] (zero freeze backfill!)
        if all_pass:
            local_obs = {k: observed_digests[k] for k in ("code", "plan", "params", "assets") if k in observed_digests}
            board_obs = {
                k: observed_digests[k]
                for k in ("inputs", "weights", "references", "engine", "engines", "device", "runtime")
                if k in observed_digests
            }
            try:
                merged_obs = ep.merge_verified_digests(local_obs, board_obs)
                for category in ep.REQUIRED_DIGEST_CATEGORIES:
                    obs_val = ep._get_digest_category(merged_obs, category)
                    frz_val = ep._get_digest_category(freeze["digests"], category)
                    if not ep.same_digest(category, obs_val, frz_val):
                        errors.append(f"E_DIGEST_DRIFT: observed {category} digest does not match freeze")
                        all_pass = False
            except ep.CredentialError as exc:
                errors.append(f"{exc.code}: {exc.message}")
                all_pass = False

        credential = ep.build_credential(
            profile="full",
            plan=plan,
            mode=mode,
            verification_id=vid,
            freeze_manifest=freeze,
            freeze_manifest_sha256=freeze_sha,
            digests=observed_digests,
            dependencies=dep_list,
            checks=checks,
            scope_status="PASS" if all_pass else "FAIL",
            errors=errors,
            original_scheme={"scheme": "frozen plan", "plan_id": plan["plan_id"]},
            execution_env="simulation" if is_sim else "formal",
            simulated=is_sim,
            evidence_refs=evidence_refs,
        )
        path = ep.write_credential(vdir, credential, guard=layout.guard)
        print(f"verification {credential['status']}: {path}")
        if credential["status"] == "PASS":
            print(f"scope: {len(credential['allowed_keys'])} keys for mode {mode} "
                  f"(execution_env={credential['execution_env']}). 'run' is NOT started; "
                  f"start it separately with --verification {path}")
            exit_code = EXIT_OK
            return exit_code
        for line in errors:
            _eprint(f"FAIL {line}")
        failed = next((s for s, check in steps.items() if check["status"] != "PASS"), None)
        if failed:
            records = f"Jetson records/verification/{vid}/steps/{failed}/job_state.json"
            if failed == "V7":
                records += f" and haiqin records/H-01/{vid}/task.json"
            _eprint(f"{vid} {failed}: check the device lock and, if dispatched, {records}. "
                    "Wait for any active step to finish. Do not redispatch.")
        exit_code = EXIT_FAIL
        return exit_code
    finally:
        lock.release(exit_code)


# ---------------------------------------------------------------------------
# run / status / fetch
# ---------------------------------------------------------------------------


def _previous_mode_gate(
    plan: Mapping[str, Any],
    mode: str,
    layout: ep.OutputLayout,
    previous_run: str | None,
    *,
    allow_simulated: bool = False,
) -> None:
    modes = plan["modes"]
    index = modes.index(mode)
    if index == 0:
        return
    previous = modes[index - 1]
    if not previous_run:
        raise ep.CredentialError(
            "E_PREVIOUS_MODE_UNVERIFIED",
            f"second mode {mode} needs a sealed {previous} record via --previous-run",
        )
    run_dir = layout.run_dir(previous_run, previous)
    if not (run_dir / "run_manifest.json").is_file():
        raise ep.CredentialError("E_PREVIOUS_MODE_UNVERIFIED", f"no run record for {previous_run}/{previous}")
    record = ep.RunRecord(run_dir)
    manifest = record.read_manifest()
    if manifest.get("manifest_sha256") != ep.run_manifest_digest(manifest):
        raise ep.CredentialError("E_PREVIOUS_MODE_UNVERIFIED", "previous mode run_manifest.json is tampered")
    summary = record.summary()
    if manifest.get("plan_id") != plan["plan_id"] or manifest.get("mode") != previous:
        raise ep.CredentialError("E_PREVIOUS_MODE_UNVERIFIED", "previous run belongs to another plan or mode")
    if not record.is_sealed():
        raise ep.CredentialError("E_PREVIOUS_MODE_UNVERIFIED", "previous mode run is not sealed")
    disk_problems = ep.verify_results_on_disk(run_dir)
    if disk_problems:
        raise ep.CredentialError(
            "E_PREVIOUS_MODE_UNVERIFIED",
            f"previous mode results on disk failed verification: {disk_problems[:3]}",
        )
    sealed_doc = record.read_sealed() or {}
    if not allow_simulated:
        if (manifest.get("simulated") is True or manifest.get("execution_env") != "formal"
                or not manifest.get("authorizes_real_device")
                or sealed_doc.get("simulated") is True or sealed_doc.get("execution_env") != "formal"):
            raise ep.CredentialError(
                "E_SIMULATED_CREDENTIAL_REJECTED",
                "previous mode run was simulated and cannot authorise a formal real-device run",
            )
    if summary["measurement_exit_code"] != 0 or summary["audit_exit_code"] != 0 \
            or summary["scientific_verdict"] is None:
        raise ep.CredentialError(
            "E_PREVIOUS_MODE_UNVERIFIED",
            "previous mode exit codes/audit/verdict are not all recorded cleanly",
        )
    verdict = summary["scientific_verdict"]
    if verdict == "PASS":
        if not allow_simulated and not sealed_doc.get("authorizes_real_device"):
            raise ep.CredentialError(
                "E_PREVIOUS_MODE_UNVERIFIED",
                "previous mode SEALED.json does not carry authorizes_real_device=True",
            )
        return
    if verdict == "FAIL":
        raise ep.CredentialError("E_PREVIOUS_MODE_FAIL", f"previous mode {previous} scientific_verdict is FAIL")
    raise ep.CredentialError(
        "E_PREVIOUS_MODE_UNVERIFIED",
        f"previous mode {previous} scientific_verdict is {verdict!r} (expected PASS)",
    )


def _check_run_evidence(result: Mapping[str, Any], key: Sequence[Any]) -> None:
    """Parse sealed raw files before accepting an actual board result."""
    raw = result["raw_evidence"]
    if not raw or result["key"] != list(key) or result["task"]["key"] != list(key):
        raise ValueError("missing observations or inconsistent key")
    for name, blob in raw.items():
        if ep._safe_member(name) != name or ep.sha256_bytes(blob["text"].encode()) != blob["sha256"]:
            raise ValueError(f"raw digest: {name}")

    def rows(path):
        records = list(csv.DictReader(io.StringIO(raw[path]["text"])))
        if not records:
            raise ValueError(f"empty {path}")
        return records

    def series(path):
        values = [(int(r["t_mono_ns"]), float(r["vdd_in_w"])) for r in rows(path)]
        if (len(values) < 2 or any(not math.isfinite(w) or w <= 0 for t,w in values)
                or any(a[0] >= b[0] for a,b in zip(values, values[1:]))):
            raise ValueError(path)
        return values

    if key[2] == "memory_startup":
        trace = rows("rss_trace.csv")
        events = [json.loads(line) for line in raw["phase_events.jsonl"]["text"].splitlines()]
        phases = [e["phase"] for e in events if e["phase"] in ea.REQUIRED_MEMORY_PHASES]
        if (len(trace) != result["summary"]["n_rows"] or tuple(phases) != ea.REQUIRED_MEMORY_PHASES
                or len({int(r["pid"]) for r in trace + events}) != 1
                or any(int(r["pid"]) <= 0 or not r["t_wall_utc"] for r in events)
                or any(int(r["vm_rss_bytes"]) < 0 for r in trace)
                or any(int(a["t_mono_ns"]) > int(b["t_mono_ns"])
                       for seq in (trace, events) for a,b in zip(seq, seq[1:]))):
            raise ValueError("memory trace")
        return
    if key[2] == "timing_resolution":
        doc = json.loads(raw["timing_resolution_worker.json"]["text"])
        params = result["task"]["calibration_parameters"]
        sizes, repeats = params["block_sizes"], params["repeats"]
        if (not sizes or repeats < 2 or doc["repeats"] != repeats or doc["block_sizes"] != sizes
                or doc["backend"] != key[3] or doc["config_id"] != key[4] or doc["status"] != "PASS"
                or doc["query_count"] != max(sizes) or len(doc["query_sha256"]) != 64
                or any(result[k] != value for k, value in doc.items())):
            raise ValueError("timing resolution identity")
        for size in sizes:
            block = doc["results_by_block_size"][str(size)]
            if block["n_blocks"] != repeats or block["block_len"] != size:
                raise ValueError("timing resolution block")
            ea.verify_resolution_block(block, size, repeats)
            bounds = []
            for field in ("empty_per_window_ms", "repeat_abs_diff_ms"):
                xs = sorted(block[field])
                if len(xs) != repeats or any(not math.isfinite(x) or x < 0 for x in xs):
                    raise ValueError("timing resolution samples")
                q = 0.95 * (repeats - 1)
                lo = int(q)
                bounds.append(xs[lo] + (q - lo) * (xs[lo+1] - xs[lo]))
            if not math.isclose(max(bounds), block["bound_ms"], abs_tol=1e-12):
                raise ValueError("timing resolution bound")
        return
    win = rows("per_window.csv")
    intervals = [(int(r["t_mono_begin_ns"]), int(r["t_mono_end_ns"])) for r in win]
    if (len(win) != result["n_win"] or any(a >= b for a,b in intervals)
            or any(a[1] > b[0] for a,b in zip(intervals, intervals[1:]))):
        raise ValueError("window boundaries")
    for (start, end), row in zip(intervals, win):
        wall = float(row["wall_ms"])
        stages = [float(row[k]) for k in ("stage_a_ms", "stage_b_ms", "stage_c_ms", "gap_ms")]
        if (not wall > 0 or abs(wall - (end-start)/1e6) > 1e-6
                or ("t_perf_begin_ns" in row and int(row["t_perf_begin_ns"]) != start)
                or not all(math.isfinite(x) and x >= 0 for x in stages)
                or not math.isclose(math.fsum(stages), wall, abs_tol=3e-6)):
            raise ValueError("wall duration or stage sum inconsistent with raw timestamps")
    if key[2] == "latency":
        policy = result["task"]["window_indices"]
        indices = policy if isinstance(policy, list) else [
            (policy.get("start", 0) + i) % 700 for i in range(policy["count"])]
        if indices != [int(r["window_idx"]) for r in win]:
            raise ValueError("latency window indices")
        mean = math.fsum(float(r["wall_ms"]) for r in win)/len(win)
        if not math.isclose(mean, result["mean_wall_ms"], abs_tol=1e-6):
            raise ValueError("latency mean")
        return
    for phase in ("idle_pre", "idle_post"):
        idle = series(f"tel_{phase}/samples.csv")
        if not math.isclose(math.fsum(w for t,w in idle)/len(idle), result[phase]["mean_w"]):
            raise ValueError(f"idle mean: {phase}")
    samples = series("telemetry/power_samples.csv")
    replay = key[2] == "power_replay_1hz"
    begin = intervals[0][0]
    end = max(intervals[-1][1], intervals[-1][0]+1_000_000_000) if replay else intervals[-1][1]
    integral = ea._trapezoid_power_integral(samples, begin, end)
    if integral is None:
        raise ValueError("power coverage")
    observed = result["periodic_power_integration" if replay else "window_power_integration"]
    total = 1000 * integral[0] / len(win)
    increment = total - (end-begin) * result["idle_pre"]["mean_w"] / len(win) / 1e6
    if (not math.isclose(total, observed["total_mj_per_window"], abs_tol=1e-6)
            or not math.isclose(increment, observed["increment_mj_per_window"], abs_tol=1e-6)):
        raise ValueError("integrated energy")


def _audit_results(todo: Sequence[Sequence[Any]], fetched: Mapping[str, Any], *,
                   require_formal: bool = False, identity: Mapping[str, Any] | None = None
                   ) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Independent local audit of fetched results; returns ``(valid_entries_by_keyname, defects)``."""
    defects: list[str] = []
    todo_names = {ep.key_name(k) for k in todo}
    valid: dict[str, dict[str, Any]] = {}
    seen_valid: set[str] = set()
    seen_invalid: dict[str, str] = {}
    seen_corrupt: set[str] = set()
    duplicated_valid: set[str] = set()
    entries = _extract_result_entries(fetched)
    sealed_sha = fetched.get("sealed_sha256")
    if require_formal or sealed_sha is not None:
        if not isinstance(sealed_sha, str) or sealed_sha != ep.canonical_sha256(entries):
            defects.append("E_AUDIT_SEALED_DIGEST:sealed_sha256")
            if require_formal:
                return {}, defects
    for entry in entries:
        name = ep.key_name(entry["key"])
        if name not in todo_names:
            defects.append(f"E_AUDIT_EXTRA_KEY:{name}")
            continue
        if entry.get("result_sha256") != ep.canonical_sha256(entry.get("result")):
            defects.append(f"E_AUDIT_RESULT_DIGEST:{name}")
            seen_corrupt.add(name)
            continue
        if not entry.get("valid"):
            seen_invalid[name] = str(entry.get("invalid_reason", "unspecified"))
            continue
        if require_formal or entry["result"].get("execution_env") == "formal":
            try:
                result = entry["result"]
                if (entry["valid"] is not True or entry["status"] != "PASS" or result["status"] != "PASS"
                        or result["execution_env"] != "formal" or result.get("simulated")
                        or require_formal and any(not identity or not identity.get(k) or result[k] != identity[k]
                                                  for k in ("plan_id", "r2_id", "run_id", "verification_id"))):
                    raise ValueError("formal result identity or status")
                _check_run_evidence(result, entry["key"])
            except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError, csv.Error, ep.EdgePlanError) as exc:
                defects.append(f"E_AUDIT_EVIDENCE:{name}:{exc}")
                seen_corrupt.add(name)
                continue
        if name in seen_valid:
            defects.append(f"E_AUDIT_DUPLICATE_VALID_KEY:{name}")
            duplicated_valid.add(name)
            valid.pop(name, None)
            continue
        seen_valid.add(name)
        valid[name] = entry
    for dup_name in duplicated_valid:
        valid.pop(dup_name, None)
    for inv_name, reason in sorted(seen_invalid.items()):
        if inv_name not in seen_valid:
            defects.append(f"E_AUDIT_INVALID_ATTEMPT:{inv_name}:{reason}")
    missing = sorted(todo_names - seen_valid - set(seen_invalid) - seen_corrupt)
    if missing:
        defects.append(f"E_AUDIT_MISSING_KEYS:{len(missing)}")
    return valid, defects


def _fixed_run(record: ep.RunRecord) -> bool:
    return (record.read_manifest().get("assignment") or {}).get("project_root") == str(ep.JETSON_ROOT / "project")


def _checked_seconds(value: Any) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ep.ResumeError("E_RUN_BUDGET", "unknown elapsed time, inspect the original job")
    return float(value)


def _prior_seconds(record: ep.RunRecord, before: int | None = None) -> float:
    """Validate previous deliveries before reusing their keys or granting remaining board time."""
    fixed = _fixed_run(record)
    manifest = record.read_manifest()
    strict = recovery.active(manifest)
    offset = 0
    elapsed = []
    for n in record.segments():
        if before is not None and n >= before:
            break
        segment = record.read_segment(n)
        measured = segment["measurement_exit"] or {}
        detail = measured.get("detail", {})
        if not fixed and detail.get("refetch_only"):  # historical recovery, no time on the board
            continue
        job_id = detail.get("job_id")
        if not job_id or not segment["results_index"] or not segment["audit_exit"] or not segment["scientific_verdict"]:
            raise ep.ResumeError("E_RESUME_UNVERIFIED", "incomplete segment, check original job")
        defects = segment["audit_exit"].get("detail", {}).get("defects", [])
        if segment["audit_exit"]["exit_code"] != 0 and not (
            measured["exit_code"] != 0 and defects and all(d.startswith("E_AUDIT_MISSING_KEYS:") for d in defects)
        ):
            raise ep.ResumeError("E_RESUME_UNVERIFIED", "audit failed, only confirmed unmeasured keys may be resumed")
        if fixed:
            if detail.get("completed_keys") != len(segment["results_index"]["entries"]):
                raise ep.ResumeError("E_RESUME_UNVERIFIED", "delivery index differs from original measurement")
            files = segment.get("records", {})
            folder = record.dir / "records" / ep.validate_identifier(job_id, "job_id")
            for host in ("jetson", "haiqin"):
                path = folder / f"{host}.json"
                if not path.is_file() or ep.sha256_file(path) != files.get(host):
                    raise ep.ResumeError("E_RESUME_UNVERIFIED", f"missing or changed {host} record for {job_id}")
            board = _load_json(folder / "jetson.json")
            if (board["exit_code"] != measured["exit_code"]
                    or any(board[k] != detail.get(k) for k in ("job_id", "completed_keys", "elapsed_s"))):
                raise ep.ResumeError("E_RESUME_UNVERIFIED", f"local measurement differs from Jetson for {job_id}")
            if measured["exit_code"] and not (
                measured["exit_code"] == ep.PAUSE_EXIT and board.get("stop_reason") == ep.PAUSE_REASON
                and board["completed_keys"] > 0 and defects and segment["audit_exit"]["exit_code"] != 0
            ):
                raise ep.ResumeError("E_RESUME_UNVERIFIED", "no verified stop between completed keys")
        if strict:
            recovery.require(fixed and n == len(elapsed) + 1, "missing original segment")
            offset += recovery.delivery(record, n, manifest["assignment"]["ordered_keys"], offset)
        elapsed.append(_checked_seconds(detail.get("elapsed_s", None if fixed else 0)))
    return math.fsum(elapsed)


def _seal_run(record: ep.RunRecord, is_sim: bool, expected: Sequence[Sequence[Any]]) -> int:
    """Only the original, fully checked deliveries can close a run."""
    summary = record.summary()
    verdict = summary["scientific_verdict"]
    if (summary["measurement_exit_code"] != 0 or summary["audit_exit_code"] != 0
            or verdict not in ("PASS", "FAIL") or ep.verify_results_on_disk(record.dir)
            or set(ep.collect_results(record.dir)) != {ep.key_name(k) for k in expected}):
        raise ep.ResumeError("E_RESUME_UNVERIFIED", "cannot seal without clean measurement and audit records")
    if _prior_seconds(record) > _checked_seconds(record.read_manifest().get("budget_s")):
        raise ep.ResumeError("E_RUN_BUDGET", "cumulative measured time exceeds the frozen budget")
    record.seal(execution_env="simulation" if is_sim else "formal", simulated=is_sim,
                scientific_verdict=verdict)
    return EXIT_OK


def _finish_job(device: Device, record: ep.RunRecord, status: Mapping[str, Any], *,
                segment: int, job_id: str, keys: Sequence[Sequence[Any]], expected: Sequence[Sequence[Any]],
                run_id: str, mode: str, is_sim: bool) -> int:
    """A transfer failure leaves the original measurement intact and its delivery uncommitted."""
    unresolved = _unresolved_state(status)
    if unresolved:
        raise ep.ResumeError("E_MEASUREMENT_STATE", f"job {job_id} is {unresolved}: the board has no exit code, so "
                             "nothing can be fetched. Inspect the original Jetson record and do not redispatch")
    strict = recovery.active(record.read_manifest())
    if strict:
        recovery.require(status.get("alive") is False and status.get("lock_live") is False,
                         "worker exit or device lock release unconfirmed")
    code = _extract_measurement_exit(None, status, job_id)
    count = status.get("completed_keys")
    if type(count) is not int or count < 0:
        raise ep.ResumeError("E_MEASUREMENT_STATE", f"missing completed key count for {job_id}")
    detail = dict(job_id=job_id, state=status["state"], completed_keys=count,
                  elapsed_s=_checked_seconds(status.get("elapsed_s", None if _fixed_run(record) else 0)))
    if _missing_seal(status) or strict and not recovery.sealed(status):
        detail["missing_seal"] = True
    original = record.read_segment(segment)["measurement_exit"]
    if original is None:
        record.record_measurement_exit(segment, code, detail)
    elif (original["exit_code"] != code or any(original["detail"].get(k, v) != v for k, v in detail.items())):
        raise ep.ResumeError("E_MEASUREMENT_STATE", f"changed measurement for {job_id}")
    if detail.get("missing_seal"):
        raise ep.ResumeError("E_UNSEALED", f"inspect the original Jetson job {job_id} before recovery")
    try:
        fetched = _receive_segment(device, record, status, keys, job_id=job_id, run_id=run_id, mode=mode)
        _extract_measurement_exit(fetched, status, job_id)
        entries = _extract_result_entries(fetched)
        if fetched.get("sealed_sha256") != ep.canonical_sha256(entries):
            raise DeviceError("E_AUDIT_SEALED_DIGEST: incomplete or changed transfer")
        if sum(e.get("valid") is True for e in entries) != count or fetched.get("completed_keys", count) != count:
            raise DeviceError("completed_keys differs from the recorded job")
    except DeviceError as exc:
        ep.append_jsonl_fsync(record.dir / "segments" / f"seg_{segment:03d}" / "transfer_attempts.jsonl",
                              {"job_id": job_id, "error": str(exc), "utc": ep.utc_text()}, guard=record.guard)
        _eprint(f"ERROR: E_FETCH_TRANSPORT: {job_id}: {exc}. Check status and the haiqin receiver "
                f"before retrying fetch for run {run_id}.")
        return EXIT_FAIL

    total_s = _prior_seconds(record, before=segment) + detail["elapsed_s"]
    valid, defects = _audit_results(keys, fetched, require_formal=not is_sim, identity=record.read_manifest())
    if strict and (len(entries) != count or [e["key"] for e in entries] != [list(k) for k in keys[:count]]
                   or (code == ep.PAUSE_EXIT) != (status.get("stop_reason") == ep.PAUSE_REASON)):
        defects.append("E_AUDIT_PREFIX: invalid attempt, order or stop reason")
    if _fixed_run(record) and status.get("stop_reason") == ep.PAUSE_REASON:
        if (code != ep.PAUSE_EXIT or not 0 < count < len(keys) or len(valid) != count
                or [e["key"] for e in entries] != [list(k) for k in keys[:count]]):
            defects.append("E_AUDIT_PAUSE: expected a clean prefix of the assigned keys")
    if total_s > _checked_seconds(record.read_manifest().get("budget_s")):
        defects.append("E_RUN_BUDGET: cumulative measured time exceeds the frozen budget")
    already_done = ep.collect_results(record.dir)
    index = {}
    for name, entry in valid.items():
        path = record.dir / "results" / f"{name}.json"
        sha = ep.write_once_json(path, entry["result"], guard=record.guard)
        index[name] = dict(key=entry["key"], valid=True, status=entry["status"],
                           result_relpath=f"results/{name}.json", result_sha256=sha,
                           canonical_sha256=entry["result_sha256"])
    combined = {**already_done, **index}
    complete = len(valid) == len(keys) and not defects and len(combined) == len(expected)
    if not complete:
        verdict = "PARTIAL" if combined else "NOT_RUN"
    elif code:
        verdict = "UNVERIFIED"
    else:
        verdict = "PASS" if all(e["status"] in ("PASS", "LEGAL_SKIP") for e in combined.values()) else "FAIL"
    records = {}
    if _fixed_run(record):
        records = {host: ep.sha256_file(record.dir / "records" / job_id / f"{host}.json")
                   for host in ("jetson", "haiqin")}
    record.record_delivery(segment, entries=index, defects=defects, verdict=verdict,
                           valid=len(combined), expected=len(expected), records=records)
    print(f"run {run_id} {mode}: measurement_exit={code} audit_exit={int(bool(defects))} verdict={verdict} "
          f"valid={len(combined)}/{len(expected)}")
    for defect in defects:
        _eprint(f"DEFECT {defect}")
    if complete and not code:
        return _seal_run(record, is_sim, expected)
    return EXIT_FAIL


def _bind_collection(device: Device, args: argparse.Namespace, plan: Mapping[str, Any],
                     run_id: str, *, credential: Mapping[str, Any] | None = None,
                     manifest: Mapping[str, Any] | None = None) -> None:
    """Bind one real transport to the verified run. Never create a personal signature."""
    if not isinstance(device, SshDevice):
        return
    if (args.edge_command == "run") != (credential is not None):
        raise ep.CredentialError("E_RESUME_BINDING", "collection requires verified evidence")
    if credential is not None and (credential.get("execution_env") != "formal"
                                   or credential.get("simulated") is not False
                                   or credential.get("authorizes_real_device") is not True):
        raise ep.CredentialError("E_SIMULATED_CREDENTIAL_REJECTED", "not a formal credential")
    previous = (manifest or {}).get("assignment")
    if manifest is not None and (not previous or manifest.get("budget_s") != ep.mode_hard_cap_s(plan, args.mode)):
        raise ep.CredentialError("E_RESUME_BINDING", "historical or unbound runs are archive-only")
    if plan["kind"] != "formal" or (manifest is not None and (
            manifest.get("manifest_sha256") != ep.run_manifest_digest(manifest)
            or manifest.get("execution_env") != "formal" or manifest.get("simulated") is not False
            or manifest.get("run_id") != run_id or manifest.get("mode") != args.mode
            or manifest.get("plan_id") != plan["plan_id"] or manifest.get("r2_id") != plan["r2_id"])):
        raise ep.CredentialError("E_RESUME_BINDING", "not the original formal run")
    if previous is not None and (not isinstance(previous, dict) or not all(
            isinstance(previous.get(k), str) and previous[k] for k in ("project_root", "bundle_dir"))):
        raise ep.CredentialError("E_RESUME_BINDING", "invalid deployment record")
    project, bundle = str(ep.JETSON_ROOT / "project"), str(ep.JETSON_ROOT / "bundle")
    task = dict(origin="task_assignment", command="run", profile="collection", run_id=run_id,
                mode=args.mode, r2_id=plan["r2_id"], plan_id=plan["plan_id"],
                project_root=project, bundle_dir=bundle, plan_sha256=ep.canonical_sha256(plan),
                allowed_keys_sha256=ep.keys_digest(ep.order_keys(plan, args.mode)),
                verification_id=(credential or manifest)["verification_id"])
    if credential is not None:
        if (credential["allowed_keys_sha256"] != task["allowed_keys_sha256"]
                or manifest is not None and manifest.get("verification_id") != credential["verification_id"]):
            raise ep.CredentialError("E_RESUME_BINDING", "different verification or allowed keys")
        task.update(credential_sha256=ep.canonical_sha256(credential), tasks_sha256=ep.canonical_sha256(
            ep.expand_tasks(plan, args.mode, profile="run", include_conditional=True)))
    if plan.get("branch") == "plan_b_v01":
        task.update(branch=plan["branch"], ordered_keys=[list(k) for k in ep.order_keys(plan, args.mode)])
    if previous is not None and any(previous.get(k) != v for k, v in task.items()):
        raise ep.CredentialError("E_RESUME_BINDING", "collection differs from recorded assignment")
    if device.remote_project_root != project or device.bundle_dir != bundle:
        raise ep.CredentialError("E_RESUME_BINDING", "incorrect Jetson workspace")
    device.assignment = dict(task, command=args.edge_command)


def _receive_segment(device: Device, record: ep.RunRecord, status: Mapping[str, Any],
                     keys: Sequence[Sequence[Any]], *, job_id: str, run_id: str, mode: str) -> dict[str, Any]:
    """Read one measured job. A missing haiqin copy is a transfer failure, never a new measurement."""
    strict = recovery.active(record.read_manifest())
    if strict:
        recovery.require(isinstance(device, SshDevice) and device.remote_project_root == str(ep.JETSON_ROOT / "project"),
                         "unbound collection")
        reply = device.fetch_results(job_id, run_id=run_id, mode=mode, keys=keys)
    else:
        reply = _retry(device, lambda: device.fetch_results(job_id, run_id=run_id, mode=mode, keys=keys))
    if not isinstance(device, SshDevice) or device.remote_project_root != str(ep.JETSON_ROOT / "project"):
        return reply  # legacy and offline fixtures
    code = _extract_measurement_exit(reply, status, job_id)
    manifest = record.read_manifest()
    fields = ("job_id", "run_id", "task_id", "host", "mode", "r2_id", "plan_id", "verification_id",
              "started_at", "finished_at", "status", "exit_code", "completed_keys", "outputs", "source_sha256", "elapsed_s")
    if strict:
        fields += ("exited", "lock_released", "worker_exit")
        if (status.get("exited") is not True or status.get("lock_released") is not True
                or type(status.get("worker_exit")) is not int):
            raise DeviceError("E_UNSEALED: no final worker or lock record")
    state = {k: status.get(k) for k in fields}
    if "verdict" in status:
        state["verdict"] = status["verdict"]
    if status.get("stop_reason"):
        state["stop_reason"] = status["stop_reason"]
    if (not ep._SHA_RE.match(str(state["source_sha256"]))  # recorded only: docs may change after the freeze
            or (state["job_id"], state["run_id"], state["mode"]) != (job_id, run_id, mode)
            or any(state[k] != manifest[k] for k in ("verification_id", "plan_id", "r2_id"))
            or state["status"] != ("FAILED" if code else "SUCCESS")
            or state["exit_code"] != code or type(state["completed_keys"]) is not int
            or not 0 <= state["completed_keys"] <= len(keys)
            or (not code and state["completed_keys"] != len(keys))
            or not state["started_at"] or not state["finished_at"] or not state["outputs"]):
        raise DeviceError("inconsistent I-01 measurement record")
    try:
        receiver = ehv.SshHaiqinVerifier()
        if strict:
            number = record.segments()[-1]
            destination = record.dir / "segments" / f"seg_{number:03d}"
            # F-05 supplies the independent receiver. Never substitute an embedded text response.
            row = receiver.receive_collection(state, reply["sealed_sha256"], destination=destination)
        else:
            row = receiver.receive_collection(state, reply["sealed_sha256"])
        folder = record.dir / "records" / job_id
        ep.atomic_write_json(folder / "jetson.json", state, guard=record.guard)
        ep.atomic_write_json(folder / "haiqin.json", row, guard=record.guard)
        if strict:
            recovery.delivery(record, number, keys, 0, current_seal=reply["sealed_sha256"])
    except (ehv.HaiqinVerifierError, subprocess.SubprocessError, OSError, ValueError, KeyError, TypeError,
            ep.EdgePlanError) as exc:
        raise DeviceDisconnected(f"haiqin transfer incomplete for {job_id}: {exc}") from exc
    return reply


def _select_segment(device: Device, run_id: str, mode: str, segment: int,
                    keys: list[list[Any]] | None = None) -> None:
    if isinstance(device, SshDevice) and device.assignment is not None:
        device._active_job = f"{run_id}-{mode}-seg{segment:03d}"
        device._segment_keys = [list(k) for k in keys] if keys is not None else None


def _run_command(
    plan: dict,
    args: argparse.Namespace,
    prod_layout: ep.OutputLayout,
    project_root: Path,
    device_factory: DeviceFactory | None,
    *,
    allow_simulated_credential: bool = False,
) -> int:
    mode = args.mode
    if plan["kind"] != "formal":
        _eprint("ERROR: E_PILOT_REJECTED: run needs a kind=formal plan")
        return EXIT_FAIL

    # Construct device object first (does NOT connect to any host) so simulation isolation applies immediately.
    cli_allow_sim = bool(getattr(args, "allow_simulated_credential", False)) or bool(allow_simulated_credential)
    factory = device_factory or default_device_factory
    try:
        device = factory(args, r2_id=plan["r2_id"], project_root=project_root)
    except ep.EdgePlanError as exc:
        initial_layout = ep.OutputLayout(project_root, plan["r2_id"], simulated=args.simulate_device is not None)
        _write_rejection(initial_layout, "run", mode, exc.code, exc.message, plan)
        _eprint(f"ERROR: {exc.code}: {exc.message}")
        return EXIT_FAIL

    is_sim = _is_simulated_device(device)
    layout = ep.OutputLayout(project_root, plan["r2_id"], simulated=True) if is_sim else prod_layout
    # CRITICAL S2-06 INVARIANT: real devices NEVER honour allow_simulated_credential!
    effective_allow_sim = bool(is_sim and cli_allow_sim)

    def refuse(code: str, message: str) -> int:
        _write_rejection(layout, "run", mode, code, message, plan)
        _eprint(f"ERROR: {code}: {message}")
        return EXIT_FAIL

    try:
        try:
            freeze, freeze_sha = ep.load_freeze_manifest(prod_layout.frozen_dir(plan["plan_id"]) / "freeze_manifest.json")
            freeze = ep.freeze_for_mode(freeze, mode)
            if ep.sha256_file(args.plan) not in {r["sha256"] for r in freeze["plan_files"].values()}:
                raise ep.CredentialError("E_PLAN_MISMATCH", "plan file differs from the one recorded in the freeze manifest")
            current = ep.code_digest_layers(project_root)
            change = ep.classify_change(freeze["code_digest_layers"], current)
            if not change["credentials_valid"]:
                raise ep.CredentialError("E_CODE_CHANGED", f"code changed since the freeze: {change['changed_layers'] or change['unclassified']}")
            ep.check_b_preparation(project_root, plan, freeze)
            local_digests = ep.compute_local_digests(
                project_root=project_root, plan=plan, plan_path=args.plan, freeze_manifest=freeze,
            )
            credential = ep.verify_credential(
                args.verification,
                plan=plan,
                mode=mode,
                freeze_manifest=freeze,
                freeze_manifest_sha256=freeze_sha,
                current_digests=None,
                now=_now(),
                evidence_root=Path(args.verification).resolve().parent,
                require_formal_real_device=not effective_allow_sim,
            )
            for local_cat in ("code", "plan", "params", "assets"):
                if not ep.same_digest(local_cat, local_digests.get(local_cat),
                                      ep._get_digest_category(credential["digests"], local_cat)):
                    raise ep.CredentialError(
                        "E_DIGEST_MISMATCH",
                        f"current local {local_cat} digest differs from credential",
                    )
            if args.previous_run and plan["modes"].index(mode) == 0:
                raise ValueError("--previous-run applies only to a later power mode")
            _previous_mode_gate(plan, mode, layout, args.previous_run, allow_simulated=effective_allow_sim)
            resuming = args.resume_run is not None
            run_id = args.resume_run or new_id("run", mode, plan["plan_id"])
            run_dir = layout.run_dir(run_id, mode)
            if isinstance(device, SshDevice):
                original = ep.RunRecord(run_dir).read_manifest() if resuming else None
                _bind_collection(device, args, plan, run_id, credential=credential, manifest=original)
        except (OSError, ValueError, ep.EdgePlanError) as exc:
            code = exc.code if isinstance(exc, ep.EdgePlanError) else "E_INPUT"
            return refuse(code, getattr(exc, "message", "") or str(exc))

        runner_ctx = _runner_context_fields(
            is_sim=is_sim,
            project_root=project_root,
            plan_path=args.plan,
            plan=plan,
            bundle_dir=_cli_bundle_dir(args),
        )
        # Board probe & live digest/lock pre-checks BEFORE creating any run directory!
        try:
            probe = _retry(device, lambda: device.probe(mode=mode, plan_id=plan["plan_id"], **runner_ctx))
        except DeviceError as exc:
            return refuse("E_DEVICE_UNREACHABLE", str(exc))
        if probe.get("mode") != mode:
            return refuse("E_WRONG_MODE", f"device reports {probe.get('mode')}; requested {mode}")

        if _probe_failed(probe, mode, simulated=is_sim):
            return refuse("E_PROBE_FAILED", "missing or inconsistent status, SM count or power contract")
        # Verify live board digests reported by probe() via merge_verified_digests (NEVER backfill from freeze!)
        board_obs = probe.get("observed_digests")
        try:
            if not is_sim:
                merged_digests = ep.merge_verified_digests(
                    local_digests,
                    board_obs if isinstance(board_obs, Mapping) else {},
                )
                if not ep.same_digest("code", board_obs.get("code"), local_digests["code"]):
                    raise ep.CredentialError("E_DIGEST_MISMATCH", "live board code missing or changed since verification")
                ep.verify_credential(
                    credential,
                    plan=plan,
                    mode=mode,
                    freeze_manifest=freeze,
                    freeze_manifest_sha256=freeze_sha,
                    current_digests=merged_digests,
                    now=_now(),
                    require_formal_real_device=not effective_allow_sim,
                )
            elif isinstance(board_obs, Mapping) and board_obs:
                all_board_present = all(
                    ep._get_digest_category(board_obs, cat) is not None
                    for cat in ep.DEFAULT_REQUIRED_BOARD_DIGEST_CATEGORIES
                )
                if all_board_present:
                    merged_digests = ep.merge_verified_digests(local_digests, board_obs)
                    ep.verify_credential(
                        credential,
                        plan=plan,
                        mode=mode,
                        freeze_manifest=freeze,
                        freeze_manifest_sha256=freeze_sha,
                        current_digests=merged_digests,
                        now=_now(),
                        require_formal_real_device=not effective_allow_sim,
                    )
                else:
                    for section, value in board_obs.items():
                        have = ep._get_digest_category(
                            credential["digests"], "engines" if section == "engine" else section)
                        if value is not None and not ep.same_digest(section, value, have):
                            raise ep.CredentialError(
                                "E_DIGEST_MISMATCH", f"current board {section} digest differs from credential")
        except ep.CredentialError as exc:
            return refuse(exc.code, exc.message)

        binding = ep.build_binding(run_id=run_id, r2_id=plan["r2_id"], plan=plan, freeze_manifest=freeze)
        expected = [list(k) for k in ep.order_keys(plan, mode)]

        status_hint = shlex.join(["./scripts/run.sh", "base_pack", COMMAND, "status", "--plan", str(args.plan),
                                  "--mode", mode, "--run", run_id] +
                                 (["--simulate-device", str(args.simulate_device)] if args.simulate_device else []))
        # Pre-check remote lock BEFORE creating run directory / first_check.json (S2-07)
        if not resuming:
            if probe.get("lock_busy"):
                return refuse("E_DEVICE_BUSY", "remote device reports an active lock; run directory was not created")
            _select_segment(device, run_id, mode, 1)
            initial_job_id = f"{run_id}-{mode}-seg001"
            try:
                pre_status = _retry(device, lambda: device.run_status(initial_job_id, run_id=run_id, mode=mode))
            except DeviceError as exc:
                return refuse("E_DEVICE_UNREACHABLE", str(exc))
            if plan.get("branch") == "plan_b_v01" and not recovery.unstarted(pre_status, initial_job_id):
                return refuse("E_EXISTING_RUN", "unconfirmed initial job, check original records")
            if _state_is_absent(pre_status.get("state")) and pre_status.get("lock_live"):
                return refuse("E_DEVICE_BUSY", "another writer holds the remote device lock; run directory was not created")

        lock = ep.ExclusiveLock(
            layout.run_root() / ".dispatch.lock",
            run_id=run_id,
            session=f"{os.getpid()}-{secrets.token_hex(3)}",
            guard=layout.guard,
            extra={"mode": mode, "plan_id": plan["plan_id"], "simulated": is_sim},
        )
        try:
            lock.acquire()
        except ep.LockError as exc:
            return refuse(exc.code, exc.message)

        exit_code = EXIT_FAIL
        try:
            if not resuming and isinstance(device, SshDevice):
                for previous in layout.run_root().glob(f"*/{mode}/run_manifest.json"):
                    prior = _load_json(previous)
                    if (prior.get("plan_id") == plan["plan_id"]
                            and prior.get("verification_id") == credential["verification_id"]):
                        return refuse("E_EXISTING_RUN", f"check original run {previous.parent.parent.name} before resuming")
            exit_code = _locked_run(
                plan=plan, mode=mode, layout=layout, device=device, probe=probe, run_id=run_id,
                run_dir=run_dir, binding=binding, expected=expected, resuming=resuming, status_hint=status_hint,
                verification_id=credential["verification_id"], is_sim=is_sim, credential=credential, freeze=freeze,
                project_root=project_root, plan_path=args.plan,
                bundle_dir=_cli_bundle_dir(args),
            )
        except (DeviceDisconnected, DeviceError) as exc:
            _eprint(f"ERROR: E_DEVICE_TRANSPORT: {exc}")
            print(json.dumps({
                "status": "FAIL",
                "code": "E_DEVICE_TRANSPORT",
                "run_id": run_id,
                "mode": mode,
                "error": str(exc),
                "resume_hint": status_hint,
            }, sort_keys=True))
            exit_code = EXIT_FAIL
        except KeyboardInterrupt:
            _eprint(f"ERROR: E_INTERRUPTED: check the original job first.\n{status_hint}")
            exit_code = EXIT_FAIL
        finally:
            lock.release(exit_code)
        return exit_code
    except ep.EdgePlanError as exc:
        return refuse(exc.code, exc.message)
    finally:
        device.close()


def _locked_run(*, plan: Mapping[str, Any], mode: str, layout: ep.OutputLayout, device: Device,
                probe: Mapping[str, Any], run_id: str, run_dir: Path, binding: Mapping[str, Any],
                expected: list[list[Any]], resuming: bool, verification_id: str, status_hint: str,
                is_sim: bool, credential: Mapping[str, Any], freeze: Mapping[str, Any],
                project_root: Path | None = None, plan_path: Path | None = None,
                bundle_dir: Path | str | None = None) -> int:
    record = ep.RunRecord(run_dir, guard=layout.guard)
    if resuming:
        decision = ep.check_resume(
            run_dir, resume_run_id=run_id, mode=mode, plan=plan,
            current_binding=binding, expected_keys=expected, simulated=is_sim,
        )
        job = _recorded_job(record, run_id, mode, expected)
        pending_transfer = job if job and job["transfer_pending"] else None
        ep.record_resume_event(
            run_dir,
            {
                "action": "refetch_transfer" if pending_transfer else "resume",
                "skip": decision["completed"],
                "todo": len(decision["todo"]),
                **({"job_id": pending_transfer["job_id"]} if pending_transfer else {}),
            },
            environment=dict(probe),
            guard=layout.guard,
            binding_digest=decision["binding_digest"],
        )
        todo = decision["todo"]
        segments = record.segments()
        if pending_transfer is not None:
            if plan.get("branch") == "plan_b_v01":
                raise ep.ResumeError("E_FETCH_PENDING", "inspect status and fetch the original job first")
            return _refetch_pending_transfer(
                record=record, device=device,
                pending=pending_transfer, expected=expected, run_id=run_id, mode=mode, is_sim=is_sim,
            )
        if not todo:
            return _seal_run(record, is_sim, expected)
        adopt = bool(segments) and record.read_segment(segments[-1])["measurement_exit"] is None
        used = _prior_seconds(record, before=segments[-1] if adopt else None)
        if used >= ep.mode_hard_cap_s(plan, mode):
            raise ep.ResumeError("E_RUN_BUDGET", "no remaining time for the original run")
        if plan.get("branch") == "plan_b_v01":
            recovery.require_budget(ep.mode_hard_cap_s(plan, mode) - used, todo)
        segment = segments[-1] if adopt else record.begin_segment()
    else:
        record.write_manifest(
            run_id=run_id, mode=mode, plan=plan, verification_id=verification_id,
            binding=binding, expected_keys=expected,
            assignment=device.assignment if isinstance(device, SshDevice) else None,
            execution_env="simulation" if is_sim else "formal", simulated=is_sim,
        )
        record.write_first_check({
            "probe": dict(probe),
            "expected_count": len(expected),
            "binding_digest": ep.canonical_sha256(dict(binding)),
        })
        todo, segment = expected, record.begin_segment()
        used = 0.0

    hard_cap_s = ep.mode_hard_cap_s(plan, mode) - used
    job_id = f"{run_id}-{mode}-seg{segment:03d}"
    _select_segment(device, run_id, mode, segment, todo)
    if isinstance(device, SshDevice) and plan.get("branch") == ep.PLAN_B:
        device._segment_budget_s = hard_cap_s
    # Never dispatch twice: ask the device first; a lost link is resolved by status, not by relaunching.
    status = _retry(device, lambda: device.run_status(job_id, run_id=run_id, mode=mode))
    if status.get("job_id") != job_id or not (
            _state_is_absent(status.get("state")) or _state_is_running(status.get("state"))
            or _state_is_terminal(status.get("state"))):
        raise ep.ResumeError("E_MEASUREMENT_STATE", f"unknown or mismatched job {job_id}")
    exists = not _state_is_absent(status.get("state")) or status.get("lock_live") or status.get("manifest_present")
    proc_holder: dict[str, Any] | None = None
    if plan.get("branch") == "plan_b_v01" and not recovery.unstarted(status, job_id):
        raise ep.ResumeError("E_MEASUREMENT_STATE", "job has traces or is not idle, use status and fetch")
    if not exists:
        tasks_payload = ep.expand_tasks(plan, mode, profile="run", include_conditional=True)
        runner_ctx = _runner_context_fields(
            is_sim=is_sim, project_root=project_root, plan_path=plan_path, plan=plan, bundle_dir=bundle_dir,
        )
        try:
            dispatch_reply = device.dispatch_run({
                "r2_id": plan["r2_id"],
                "job_id": job_id,
                "run_id": run_id,
                "mode": mode,
                "plan_id": plan["plan_id"],
                "verification_id": verification_id,
                "execution_env": "simulation" if is_sim else "formal",
                "keys": todo,
                "remaining_budget_s": hard_cap_s,
                "tasks": tasks_payload,
                "credential": dict(credential),
                "freeze_manifest": {k: freeze[k] for k in (
                    "r2_id", "plan_id", "plan_files", "parameter_files", "input_signatures", "digests",
                    "environment", "modes", "preparation_validations", "expected_keys")},
                **plan.get("verification_paths", {}),
                "plan": dict(plan),
                **runner_ctx,
            })
            if plan.get("branch") == "plan_b_v01" and (
                    not isinstance(dispatch_reply, Mapping) or dispatch_reply.get("job_id") != job_id
                    or dispatch_reply.get("accepted") is not True):
                raise DeviceError("E_RUN_BINDING: dispatch not confirmed, check status")
            if isinstance(dispatch_reply, Mapping) and dispatch_reply.get("pid"):
                proc_holder = {
                    "pid": dispatch_reply.get("pid"),
                    "pgid": dispatch_reply.get("pgid"),
                    "start_ticks": dispatch_reply.get("start_ticks"),
                    "boot_id": dispatch_reply.get("boot_id"),
                }
        except DeviceDisconnected:
            if plan.get("branch") == "plan_b_v01":
                raise
            status = _retry(device, lambda: device.run_status(job_id, run_id=run_id, mode=mode))
            if _state_is_absent(status.get("state")) and not status.get("lock_live") and not status.get("manifest_present"):
                _append_interrupt(run_dir, segment, job_id, "link lost before the job was visible",
                                  state=status.get("state"), polls=0, guard=layout.guard)
                _eprint(f"ERROR: dispatch outcome unknown. Check the original job first.\n{status_hint}")
                return EXIT_FAIL
    elif _state_is_absent(status.get("state")) and status.get("lock_live"):
        _eprint("ERROR: E_DEVICE_BUSY: another writer holds the device lock; not dispatching")
        return EXIT_FAIL

    polls = 0
    poll_start_mono = PILOT_CLOCK()
    try:
        while True:
            status = _retry(device, lambda: device.run_status(job_id, run_id=run_id, mode=mode))
            if status.get("pid") and proc_holder is None:
                proc_holder = {
                    "pid": status.get("pid"),
                    "pgid": status.get("pgid"),
                    "start_ticks": status.get("start_ticks"),
                    "boot_id": status.get("boot_id"),
                }
            if _state_is_terminal(status.get("state")):
                break
            elapsed_poll_s = max(0.0, PILOT_CLOCK() - poll_start_mono)
            if elapsed_poll_s > hard_cap_s:
                _append_interrupt(
                    run_dir, segment, job_id,
                    f"E_RUN_BUDGET_EXCEEDED: elapsed {elapsed_poll_s:.1f}s > mode {mode} cap {hard_cap_s}s",
                    state=status.get("state"), polls=polls, guard=layout.guard,
                )
                _safe_abort_remote_job(device, job_id, proc_holder)
                _eprint(f"ERROR: E_RUN_BUDGET_EXCEEDED: job {job_id} exceeded mode {mode} cap {hard_cap_s} s. "
                        f"Remote abort requested. Check status.\n{status_hint}")
                return EXIT_FAIL
            polls += 1
            if polls > MAX_POLLS or not _state_is_running(status.get("state")):
                _append_interrupt(run_dir, segment, job_id, f"state {status.get('state')} after {polls} polls",
                                  state=status.get("state"), polls=polls, guard=layout.guard)
                _eprint(f"ERROR: job {job_id} is {status.get('state')}. It was NOT redispatched. "
                        f"Check status.\n{status_hint}")
                return EXIT_FAIL
            sleep_s = min(POLL_INTERVAL_S * (1.5 ** min(polls - 1, 6)), POLL_MAX_INTERVAL_S)
            POLL_SLEEP(sleep_s)
    except KeyboardInterrupt:
        _append_interrupt(run_dir, segment, job_id, f"keyboard_interrupt after {polls} polls",
                          state=status.get("state"), polls=polls, guard=layout.guard)
        _safe_abort_remote_job(device, job_id, proc_holder)
        _eprint(f"ERROR: E_INTERRUPTED: Ctrl+C during polling requested a remote abort. "
                f"Check the original job first.\n{status_hint}")
        return EXIT_FAIL

    return _finish_job(device, record, status, segment=segment, job_id=job_id, keys=todo,
                       expected=expected, run_id=run_id, mode=mode, is_sim=is_sim)


def _refetch_pending_transfer(
    *,
    record: ep.RunRecord,
    device: Device,
    pending: Mapping[str, Any],
    expected: list[list[Any]],
    run_id: str,
    mode: str,
    is_sim: bool,
) -> int:
    """Re-fetch results from an already-completed remote ``job_id`` with ZERO ``dispatch_run`` calls."""
    job_id = str(pending["job_id"])
    segment_keys = pending["segment_keys"]
    segment = pending["source_segment"]
    _select_segment(device, run_id, mode, segment, segment_keys)
    status = _retry(device, lambda: device.run_status(job_id, run_id=run_id, mode=mode))
    return _finish_job(device, record, status, segment=segment, job_id=job_id, keys=segment_keys,
                       expected=expected, run_id=run_id, mode=mode, is_sim=is_sim)


def _status_command(
    plan: dict,
    args: argparse.Namespace,
    prod_layout: ep.OutputLayout,
    project_root: Path,
    device_factory: DeviceFactory | None,
) -> int:
    mode = args.mode
    run_id = args.run
    is_sim = args.simulate_device is not None
    device: Device | None = None
    if device_factory is not None or args.simulate_device is not None:
        factory = device_factory or default_device_factory
        try:
            device = factory(args, r2_id=plan["r2_id"], project_root=project_root)
            is_sim = is_sim or _is_simulated_device(device)
        except ep.EdgePlanError as exc:
            _eprint(f"ERROR: {exc}")
            return EXIT_FAIL

    layout = ep.OutputLayout(project_root, plan["r2_id"], simulated=True) if is_sim else prod_layout
    try:
        run_dir = layout.run_dir(run_id, mode)
        if not (run_dir / "run_manifest.json").is_file():
            _eprint(f"ERROR: E_STATUS_NO_RUN: no run manifest at {run_dir}")
            return EXIT_FAIL
        record = ep.RunRecord(run_dir)
        manifest = record.read_manifest()
        if manifest.get("manifest_sha256") != ep.run_manifest_digest(manifest):
            _eprint("ERROR: E_RESUME_MANIFEST_TAMPERED: run manifest tampered")
            return EXIT_FAIL
        if manifest.get("plan_id") != plan["plan_id"] or manifest.get("mode") != mode or manifest.get("run_id") != run_id:
            _eprint("ERROR: E_STATUS_MISMATCH: run manifest does not match plan/mode/run_id")
            return EXIT_FAIL
        strict = plan.get("branch") == "plan_b_v01" and not is_sim
        if strict and (not recovery.active(manifest) or not _fixed_run(record)
                       or manifest["assignment"].get("bundle_dir") != str(ep.JETSON_ROOT / "bundle")):
            raise ep.ResumeError("E_RESUME_BINDING", "missing or redirected original assignment")
        summary = record.summary()
        pending = _recorded_job(record, run_id, mode, ep.order_keys(plan, mode))
        latest_job_id = pending["job_id"] if pending else None
        remote_status: dict[str, Any] | None = None
        remote_error = False
        if (device is None and not is_sim and isinstance(manifest.get("assignment"), dict)
                and manifest["assignment"].get("project_root") == str(ep.JETSON_ROOT / "project")
                and manifest["assignment"].get("bundle_dir") == str(ep.JETSON_ROOT / "bundle")
                and manifest.get("budget_s") == ep.mode_hard_cap_s(plan, mode)):
            device = default_device_factory(args, r2_id=plan["r2_id"], project_root=project_root)
        if device is not None and latest_job_id is not None:
            try:
                _bind_collection(device, args, plan, run_id, manifest=manifest)
                _select_segment(device, run_id, mode, pending["source_segment"])
                remote_status = _retry(device, lambda: device.run_status(latest_job_id, run_id=run_id, mode=mode))
            except DeviceError as exc:
                remote_error = True
                remote_status = {"error": str(exc)}
                _eprint(f"ERROR: E_DEVICE_TRANSPORT: {exc}")
        # The link can drop before measurement_exit.json is written. Report the
        # original job's confirmed exit without treating its keys as delivered.
        measurement_exit = summary["measurement_exit_code"]
        transfer_pending = bool((pending or {}).get("transfer_pending"))
        missing_seal = bool((pending or {}).get("missing_seal"))
        remote_state = None
        if pending and remote_status and not remote_error:
            remote_state = _unresolved_state(remote_status)
            if (_state_is_absent(remote_status.get("state")) and measurement_exit is None
                    and not remote_status.get("lock_live") and not remote_status.get("manifest_present")):
                remote_state = "NOT_STARTED"
        if strict:
            if not pending or (not remote_error and not remote_status):
                remote_state = "UNKNOWN"
            elif remote_error:
                transfer_pending = False
            elif _state_is_absent(remote_status.get("state")):
                if measurement_exit is not None or not recovery.unstarted(remote_status, latest_job_id):
                    remote_state = "UNKNOWN"
            elif _state_is_terminal(remote_status.get("state")):
                if remote_status.get("alive") is not False or remote_status.get("lock_live") is not False:
                    remote_state = "UNKNOWN"
            elif not _state_is_running(remote_status.get("state")):
                remote_state = "UNKNOWN"
        if remote_state in ("INTERRUPTED", "UNKNOWN"):
            transfer_pending = missing_seal = False
            _eprint(f"ERROR: E_MEASUREMENT_STATE: job {latest_job_id} is {remote_state}. "
                    "Inspect the original Jetson record and do not redispatch")
        elif pending and remote_status and _state_is_terminal(remote_status.get("state")):
            observed = _extract_measurement_exit(None, remote_status, latest_job_id)
            missing_seal = _missing_seal(remote_status) or strict and not recovery.sealed(remote_status)
            if measurement_exit is None:
                measurement_exit = observed
                transfer_pending = True
            elif measurement_exit != observed:
                raise ep.ResumeError("E_MEASUREMENT_STATE", f"changed measurement for {latest_job_id}")
        if missing_seal:
            transfer_pending = False
            _eprint(f"ERROR: E_UNSEALED: inspect the original Jetson job {latest_job_id} before recovery")
        done_count = len(ep.collect_results(run_dir))
        out = {
            "status": "UNSEALED" if missing_seal else "REMOTE_UNREACHABLE" if remote_error else remote_state or "OK",
            "run_id": run_id,
            "mode": mode,
            "plan_id": manifest.get("plan_id"),
            "execution_env": manifest.get("execution_env"),
            "simulated": bool(manifest.get("simulated", False)),
            "sealed": record.is_sealed(),
            "segments": summary["segments"],
            "completed_keys": done_count,
            "remote_completed_keys": (remote_status or {}).get("completed_keys"),
            "expected_count": manifest.get("expected_count"),
            "measurement_exit_code": measurement_exit,
            "audit_exit_code": summary["audit_exit_code"],
            "scientific_verdict": summary["scientific_verdict"],
            "transfer_pending": transfer_pending,
            "latest_job_id": latest_job_id,
            "remote_status": remote_status,
        }
        print(json.dumps(out, sort_keys=True, ensure_ascii=False))
        return EXIT_FAIL if out["status"] not in ("OK", "NOT_STARTED") else EXIT_OK
    except (OSError, ValueError, ep.EdgePlanError) as exc:
        _eprint(f"ERROR: {getattr(exc, 'code', 'E_STATUS')}: {getattr(exc, 'message', '') or exc}")
        return EXIT_FAIL
    finally:
        if device is not None:
            device.close()


def _fetch_command(
    plan: dict,
    args: argparse.Namespace,
    prod_layout: ep.OutputLayout,
    project_root: Path,
    device_factory: DeviceFactory | None,
) -> int:
    mode = args.mode
    run_id = args.run
    factory = device_factory or default_device_factory
    device: Device | None = None
    try:
        device = factory(args, r2_id=plan["r2_id"], project_root=project_root)
        is_sim = _is_simulated_device(device)
        layout = ep.OutputLayout(project_root, plan["r2_id"], simulated=True) if is_sim else prod_layout
        run_dir = layout.run_dir(run_id, mode)
        if not (run_dir / "run_manifest.json").is_file():
            _eprint(f"ERROR: E_FETCH_NO_RUN: no run manifest at {run_dir}")
            return EXIT_FAIL
        record = ep.RunRecord(run_dir, guard=layout.guard)
        manifest = record.read_manifest()
        if manifest.get("manifest_sha256") != ep.run_manifest_digest(manifest):
            _eprint("ERROR: E_RESUME_MANIFEST_TAMPERED: run manifest tampered")
            return EXIT_FAIL
        if manifest.get("plan_id") != plan["plan_id"] or manifest.get("mode") != mode or manifest.get("run_id") != run_id:
            _eprint("ERROR: E_FETCH_MISMATCH: run manifest does not match plan/mode/run_id")
            return EXIT_FAIL
        if bool(manifest.get("simulated", False)) != is_sim:
            _eprint("ERROR: E_SIMULATED_CREDENTIAL_REJECTED: simulated/formal domain mismatch on fetch")
            return EXIT_FAIL

        _bind_collection(device, args, plan, run_id, manifest=manifest)
        # Verify freeze binding and existing disk results BEFORE allowing seal or idempotent return!
        freeze, _freeze_sha = ep.load_freeze_manifest(prod_layout.frozen_dir(plan["plan_id"]) / "freeze_manifest.json")
        current_binding = ep.build_binding(run_id=run_id, r2_id=plan["r2_id"], plan=plan, freeze_manifest=ep.freeze_for_mode(freeze, mode))
        for field in ep.BINDING_FIELDS:
            if manifest.get("binding", {}).get(field) != current_binding.get(field):
                _eprint(f"ERROR: E_RESUME_BINDING: binding field {field!r} differs from original run")
                return EXIT_FAIL
        disk_problems = ep.verify_results_on_disk(run_dir)
        if disk_problems:
            _eprint(f"ERROR: E_RESUME_RESULT_HASH: existing disk results failed verification: {disk_problems[:3]}")
            return EXIT_FAIL
        expected = [list(k) for k in ep.order_keys(plan, mode)]
        lock = ep.ExclusiveLock(
            layout.run_root() / ".dispatch.lock",
            run_id=run_id,
            session=f"{os.getpid()}-{secrets.token_hex(3)}",
            guard=layout.guard,
            extra={"mode": mode, "plan_id": plan["plan_id"], "action": "fetch"},
        )
        lock.acquire()
        exit_code = EXIT_FAIL
        try:
            if record.is_sealed():
                if _fixed_run(record):
                    if _prior_seconds(record) > _checked_seconds(manifest.get("budget_s")):
                        raise ep.ResumeError("E_RUN_BUDGET", "original run exceeded the frozen budget")
                    if set(ep.collect_results(run_dir)) != {ep.key_name(k) for k in expected}:
                        raise ep.ResumeError("E_RESUME_UNVERIFIED", "sealed deliveries do not cover all keys")
                print(f"run {run_id} {mode}: already sealed; nothing to fetch")
                exit_code = EXIT_OK
                return exit_code
            pending = _recorded_job(record, run_id, mode, expected)
            if pending is None:
                raise ep.ResumeError("E_FETCH_NO_JOB", f"no segment recorded for {run_id}")
            if not pending["transfer_pending"] and record.read_segment(record.segments()[-1])["measurement_exit"]:
                exit_code = _seal_run(record, is_sim, expected)
                return exit_code
            exit_code = _refetch_pending_transfer(
                record=record, device=device,
                pending=pending, expected=expected, run_id=run_id, mode=mode, is_sim=is_sim,
            )
        except (DeviceDisconnected, DeviceError) as exc:
            _eprint(f"ERROR: E_DEVICE_TRANSPORT: {exc}")
            exit_code = EXIT_FAIL
        finally:
            lock.release(exit_code)
        return exit_code
    except (OSError, ValueError, ep.EdgePlanError) as exc:
        _eprint(f"ERROR: {getattr(exc, 'code', 'E_FETCH')}: {getattr(exc, 'message', '') or exc}")
        return EXIT_FAIL
    finally:
        if device is not None:
            device.close()


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------


def parse_edge_args(argv: Sequence[str], *, offline_fixture: bool = False) -> argparse.Namespace:
    parser = build_parser(offline_fixture=offline_fixture)
    args = parser.parse_args(list(argv))
    if args.edge_command == "verification":
        if (args.phase is not None or args.stop_after_phase is not None) and args.profile != "pilot":
            parser.error("--phase and --stop-after-phase require --profile pilot")
        if args.phase is not None and len(set(args.phase)) != len(args.phase):
            parser.error("duplicate --phase values")
    return args


def main(
    argv: Sequence[str] | None = None,
    *,
    device_factory: DeviceFactory | None = None,
    project_root: Path | str | None = None,
    haiqin_verifier: HaiqinVerifier | None = None,
    allow_simulated_credential: bool = False,
) -> int:
    args = parse_edge_args(sys.argv[1:] if argv is None else argv, offline_fixture=device_factory is not None)
    root = Path(project_root) if project_root is not None else PROJECT
    try:
        plan = ep.load_plan(args.plan)
    except (OSError, ep.EdgePlanError) as exc:
        _eprint(f"ERROR: {getattr(exc, 'code', 'E_PLAN')}: {getattr(exc, 'message', '') or exc}")
        return EXIT_FAIL
    if args.mode not in plan["modes"]:
        _eprint(f"ERROR: E_PLAN_MODE: mode {args.mode} is not part of plan modes {plan['modes']}")
        return EXIT_FAIL
    try:
        prod_layout = ep.OutputLayout(root, plan["r2_id"])
    except ep.EdgePlanError as exc:
        _eprint(f"ERROR: {exc}")
        return EXIT_FAIL

    if device_factory is None and args.simulate_device is None:
        args.bundle_dir = ep.JETSON_ROOT / "bundle"
    if args.edge_command == "run":
        return _run_command(
            plan, args, prod_layout, root, device_factory,
            allow_simulated_credential=allow_simulated_credential,
        )
    if args.edge_command == "status":
        return _status_command(plan, args, prod_layout, root, device_factory)
    if args.edge_command == "fetch":
        return _fetch_command(plan, args, prod_layout, root, device_factory)

    if device_factory is None and args.simulate_device is None:
        try:
            args._test_assignment = _test_assignment(args, plan)
        except (ValueError, ep.EdgePlanError) as exc:
            _eprint(f"ERROR: E_NOT_AUTHORISED: {exc}")
            return EXIT_USAGE
    factory = device_factory or default_device_factory
    device = None
    try:
        device = factory(args, r2_id=plan["r2_id"], project_root=root)
        is_sim = _is_simulated_device(device) or args.simulate_device is not None
        layout = ep.OutputLayout(root, plan["r2_id"], simulated=True) if is_sim else prod_layout
        if args.profile == "pilot":
            return _verification_pilot(plan, args, layout, device, project_root=root)
        return _verification_full(
            plan, args, layout, prod_layout, device, root,
            haiqin_verifier=haiqin_verifier,
        )
    except ep.EdgePlanError as exc:
        _eprint(f"ERROR: {exc}")
        return EXIT_FAIL
    finally:
        if device is not None:
            device.close()


if __name__ == "__main__":
    raise SystemExit(main())
