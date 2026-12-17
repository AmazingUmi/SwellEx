"""Topic 11 R2 frozen-plan, verification-credential, lock and recovery contracts.

Pure standard library (Python >= 3.10, no ``tomllib`` / ``hashlib.file_digest``)
and fully self-contained: it deliberately does not import the board-side
``jetson_pack.benchmark`` package.  Constants copied from R1 (power-mode contracts,
protected directories, the key expansion rule) are reconciled against R1 by
``tests/unit/test_plan.py``.

Evidence labels: every record written here carries ``kind`` in
``{pilot, verification, run}``, ``r2_id``, ``plan_id``, host, PID and a
monotonic clock.  Pilot and verification output can never be accepted as
formal ``run`` data.
"""
from __future__ import annotations

import ast
import csv
import fnmatch
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

from scripts.remote_workflow.jetson_pack.verification import artifacts as ea
from scripts.remote_workflow.source_snapshot import SnapshotSymlinkError, source_files

try:  # pragma: no cover - fcntl is always present on Linux/macOS
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

JETSON_ROOT = Path("/home/nvidia/cpk_edge_bench/SwellEx-topic11")
HAIQIN_ROOT = Path("/mnt/SDD/project/SwellEx_validation/SwellEx-topic11")
PAUSE_EXIT = 75
VERIFICATION_STEP_MAX_S = 3600  # one V1-V7 step on the board, including its child processes
PAUSE_REASON = "requested_between_keys"
PLAN_SCHEMA = "topic11-edge-plan-v2"
CREDENTIAL_SCHEMA = "topic11-edge-verification-v2"
FREEZE_SCHEMA = "topic11-edge-freeze-v2"
DONE_SCHEMA = "topic11-edge-done-v2"
RUN_MANIFEST_SCHEMA = "topic11-edge-run-manifest-v2"
LOCK_SCHEMA = "topic11-edge-lock-v2"
TASK_MANIFEST_SCHEMA = "topic11-edge-task-manifest-v2"

MODES = ("15W", "10W")
PLAN_KINDS = ("pilot", "formal")
PROFILES = ("pilot", "full")
PILOT_PHASES = ("P0", "P1", "P2", "P3")
# A standalone record-only confirmation is an exception for one immutable manifest.
P3_CONFIRMATION_ID = "80afde8c21de04bdc3ae581e65a7be7caeb8d02f0521d681360c42c000ee280f"
TASK_PROFILES = ("pilot", "verification", "full", "run")
TASK_TIERS = ("minimal", "recommended", "conditional")
TASK_ESTIMATE_BASES = ("r1_measured", "formula_estimate", "pending_hardware_confirm")
TASK_STATUSES = ea.TASK_STATUSES
EXECUTION_ENVS = ("simulation", "pilot", "formal")
EVIDENCE_KINDS = ("pilot", "verification", "run")
VERIFICATION_STEPS = ("V1", "V2", "V3", "V4", "V5", "V6", "V7")
DEPENDENCY_METHODS = ("recheck_r1", "execute_r2", "not_applicable")
VERDICTS = ("PASS", "FAIL", "PARTIAL", "UNVERIFIED", "NOT_RUN", "N/A")
CODE_LAYERS = ("numeric", "measurement", "analysis")
CODE_IDENTITY = (*CODE_LAYERS, "unclassified")
KINDS = ("latency", "power")
REQUIRED_DIGEST_CATEGORIES = (
    "code", "plan", "params", "assets", "inputs", "weights", "references", "engines", "device", "runtime",
)
DEFAULT_REQUIRED_BOARD_DIGEST_CATEGORIES = (
    "inputs", "weights", "references", "engines", "device", "runtime",
)
TASK_REQUIRED_FIELDS = (
    "task_id", "phase", "profile", "tier", "experiment_kind", "mode", "config_id", "backend",
    "loader", "variant", "round", "repeat", "order", "window_indices", "warmup_policy",
    "telemetry_policy", "calibration_parameters", "dependencies", "expected_outputs",
    "estimated_seconds", "max_seconds", "estimate_basis", "stop_conditions",
)
EXPECTED_CSV_COLUMNS = (*TASK_REQUIRED_FIELDS, "post_exit_recheck")
AUTOMATED_ORIGINS = frozenset({
    "auto", "automated", "script", "agent", "bot", "system", "bundle_manifest", "generated",
})
DEFAULT_MANUAL_MODE_SWITCH_WAIT_S = 600.0

# --- Constants copied from R1 (reconciled by tests, never imported) ---------
R1_LATENCY_BACKEND_ORDER = ("cpu1", "cpu4", "gpu_native", "gpu_static", "trt_fp32", "trt_accel")
R1_POWER_BACKEND_ORDER = ("cpu4", "gpu_static", "gpu_native", "trt_accel", "cpu1")
R1_BLOCK_SEED_BASE = 2026
R1_ROUNDS = (1, 2, 3)
R1_LATENCY_KEYS_PER_MODE_ROUND = 111
R1_POWER_KEYS_PER_MODE_ROUND = 46

PROTECTED_OUTPUT_DIRS = (
    "topic02-review-20261109",
    "topic02-full-methods-20261109",
    "topic03-ablation-20261110",
    "topic04-audio-20261110",
    "topic05-waveguide-proto-summary",
    "topic06-bridge-sota-summary",
    "topic07-full-matrix-summary",
    "topic08-supplemental-summary",
    "topic09-field-baselines-summary",
    "topic10-complete-sparse-summary",
)
# Names directly below ``output/data`` that the R2 dispatcher must never write.
PROTECTED_R1_PATTERNS = (
    "topic11-jetson-edge-summary",       # R1 delivery
    "topic11-jetson-edge-summary-r2",    # R2 recomputation / ledger (other writer)
    "topic11-acceptance-*",              # independent acceptance packages
    "topic11-remediation-review-*",      # review packages
)
R2_SUPPLEMENT_DIR = "topic11-jetson-supplement-r2"

POWER_MODE_CONTRACTS: dict[str, dict[str, Any]] = {
    "15W": {"mode_name": "15W", "mode_id": 2, "conf_basename": "nvpmodel_p3767_0000_super.conf",
            "online_cpus": "0-3", "cpu_indices": (0, 1, 2, 3), "cpu_max_khz": 1_420_800,
            "gpu_max_hz": 612_000_000, "tpc_pg_mask": 252, "emc_max_hz": -1},
    "10W": {"mode_name": "10W", "mode_id": 1, "conf_basename": "nvpmodel_p3767_0000_super.conf",
            "online_cpus": "0-3", "cpu_indices": (0, 1, 2, 3), "cpu_max_khz": 1_190_400,
            "gpu_max_hz": 612_000_000, "tpc_pg_mask": 252, "emc_max_hz": 2_133_000_000},
}

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,95}$")
_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,160}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class EdgePlanError(Exception):
    """Base error; ``code`` is a stable machine-readable identifier."""

    def __init__(self, code: str, message: str = "", *, detail: Any = None) -> None:
        self.code = code
        self.message = message
        self.detail = detail
        super().__init__(f"{code}: {message}" if message else code)


class PlanError(EdgePlanError):
    pass


class PlanValidationError(PlanError):
    """Raised on task-manifest or task-set consistency validation failures."""
    pass


class CredentialError(EdgePlanError):
    pass


class LockError(EdgePlanError):
    pass


class ResumeError(EdgePlanError):
    pass


class PathGuardError(EdgePlanError):
    pass


class PublishError(EdgePlanError):
    pass


class FreezeError(EdgePlanError):
    pass


# ---------------------------------------------------------------------------
# Hashing / canonical JSON / clocks
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, *, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(obj: Any) -> bytes:
    """Canonical compact JSON used for every content digest."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def canonical_sha256(obj: Any) -> str:
    return sha256_bytes(canonical_bytes(obj))


def _pretty_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def utc_text(moment: datetime | None = None) -> str:
    return (moment or utc_now()).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(text: Any) -> datetime:
    if not isinstance(text, str) or not _UTC_RE.match(text):
        raise ValueError(f"not a UTC timestamp (YYYY-MM-DDTHH:MM:SSZ): {text!r}")
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def provenance(kind: str, r2_id: str, plan_id: str) -> dict[str, Any]:
    """Evidence label shared by every record: kind/r2_id/plan_id/host/PID/monotonic clock."""
    if kind not in EVIDENCE_KINDS:
        raise ValueError(f"evidence kind must be one of {EVIDENCE_KINDS}")
    return {"kind": kind, "r2_id": r2_id, "plan_id": plan_id, "host": socket.gethostname(),
            "pid": os.getpid(), "t_mono_ns": time.monotonic_ns(), "t_wall_utc": utc_text()}


# ---------------------------------------------------------------------------
# Strict schema validators (unknown fields are always rejected)
# ---------------------------------------------------------------------------


def _fail(path: str, message: str, code: str = "E_PLAN_SCHEMA") -> None:
    raise PlanError(code, f"{path}: {message}")


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_num(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _v_str(value: Any, path: str) -> None:
    if not isinstance(value, str) or not value.strip():
        _fail(path, "expected a non-empty string")


def _v_id(value: Any, path: str) -> None:
    if not isinstance(value, str) or not _ID_RE.match(value):
        _fail(path, f"expected an identifier matching {_ID_RE.pattern}")


def _v_bool(value: Any, path: str) -> None:
    if type(value) is not bool:
        _fail(path, "expected a boolean")


def _v_sha(value: Any, path: str) -> None:
    if not isinstance(value, str) or not _SHA_RE.match(value):
        _fail(path, "expected a lowercase 64-hex SHA-256")


def _v_int(minimum: int | None = None, maximum: int | None = None) -> Callable[[Any, str], None]:
    def check(value: Any, path: str) -> None:
        if not _is_int(value):
            _fail(path, "expected an integer")
        if minimum is not None and value < minimum:
            _fail(path, f"must be >= {minimum}")
        if maximum is not None and value > maximum:
            _fail(path, f"must be <= {maximum}")
    return check


def _v_num(minimum: float | None = None, *, exclusive: bool = False,
           maximum: float | None = None) -> Callable[[Any, str], None]:
    def check(value: Any, path: str) -> None:
        if not _is_num(value):
            _fail(path, "expected a finite number")
        if minimum is not None and (value <= minimum if exclusive else value < minimum):
            _fail(path, f"must be {'>' if exclusive else '>='} {minimum}")
        if maximum is not None and value > maximum:
            _fail(path, f"must be <= {maximum}")
    return check


def _v_enum(*allowed: Any) -> Callable[[Any, str], None]:
    def check(value: Any, path: str) -> None:
        if value not in allowed or type(value) is bool:
            _fail(path, f"expected one of {list(allowed)}")
    return check


def _v_list(item: Callable[[Any, str], None], *, min_len: int = 0, unique: bool = False
            ) -> Callable[[Any, str], None]:
    def check(value: Any, path: str) -> None:
        if not isinstance(value, list):
            _fail(path, "expected a list")
        if len(value) < min_len:
            _fail(path, f"expected at least {min_len} item(s)")
        for index, element in enumerate(value):
            item(element, f"{path}[{index}]")
        if unique and len({canonical_bytes(v) for v in value}) != len(value):
            _fail(path, "duplicate items")
    return check


def _v_opt(inner: Callable[[Any, str], None]) -> Callable[[Any, str], None]:
    def check(value: Any, path: str) -> None:
        if value is not None:
            inner(value, path)
    return check


def _v_obj(required: Mapping[str, Callable[[Any, str], None]],
           optional: Mapping[str, Callable[[Any, str], None]] | None = None
           ) -> Callable[[Any, str], None]:
    optional = optional or {}

    def check(value: Any, path: str) -> None:
        if not isinstance(value, dict):
            _fail(path, "expected an object")
        unknown = sorted(set(value) - set(required) - set(optional))
        if unknown:
            _fail(path, f"unknown field(s) {unknown}", "E_PLAN_UNKNOWN_FIELD")
        missing = sorted(set(required) - set(value))
        if missing:
            _fail(path, f"missing field(s) {missing}", "E_PLAN_MISSING_FIELD")
        for name, validator in {**required, **optional}.items():
            if name in value:
                validator(value[name], f"{path}.{name}")
    return check


def _v_map(value_check: Callable[[Any, str], None], *, key_check: Callable[[Any, str], None] = _v_str,
           min_len: int = 0) -> Callable[[Any, str], None]:
    def check(value: Any, path: str) -> None:
        if not isinstance(value, dict):
            _fail(path, "expected an object")
        if len(value) < min_len:
            _fail(path, f"expected at least {min_len} entries")
        for key, element in value.items():
            key_check(key, f"{path}.<key {key!r}>")
            value_check(element, f"{path}.{key}")
    return check


def _v_any(value: Any, path: str) -> None:  # noqa: ARG001 - explicit "free-form" marker
    canonical_bytes(value)  # must at least be JSON-serialisable and finite


def _v_task_id(value: Any, path: str) -> None:
    if not isinstance(value, str) or not _TASK_ID_RE.match(value):
        _fail(path, f"expected a task_id matching {_TASK_ID_RE.pattern}")


def _v_dict_any(value: Any, path: str) -> None:
    if not isinstance(value, dict):
        _fail(path, "expected an object")
    canonical_bytes(value)


def _v_policy(value: Any, path: str) -> None:
    if isinstance(value, str):
        if not value.strip():
            _fail(path, "expected a non-empty string or object")
        return
    if isinstance(value, dict):
        canonical_bytes(value)
        return
    _fail(path, "expected a non-empty string or object")


def _v_order(value: Any, path: str) -> None:
    if _is_int(value):
        if value < 0:
            _fail(path, "order integer must be >= 0")
        return
    if isinstance(value, str) and value.strip():
        return
    if isinstance(value, dict) and value:
        canonical_bytes(value)
        return
    _fail(path, "expected a non-negative integer, non-empty string, or non-empty object")


def _v_window_indices(value: Any, path: str) -> None:
    if isinstance(value, list):
        for index, elem in enumerate(value):
            if not _is_int(elem) or elem < 0:
                _fail(f"{path}[{index}]", "expected a non-negative integer window index")
        return
    if isinstance(value, str) and value.strip():
        return
    if isinstance(value, dict) and value:
        canonical_bytes(value)
        return
    _fail(path, "expected a list of non-negative ints, non-empty string, or non-empty object")


def _v_stop_condition_item(value: Any, path: str) -> None:
    if isinstance(value, str) and value.strip():
        return
    if isinstance(value, dict):
        _v_obj({"id": _v_str, "condition": _v_str})(value, path)
        return
    _fail(path, "expected a non-empty string or {id, condition} object")


def _v_safe_output_member(value: Any, path: str) -> None:
    _v_str(value, path)
    try:
        _safe_member(value)
    except PublishError as exc:
        _fail(path, exc.message, "E_PLAN_SCHEMA")


_TASK_SPEC = _v_obj(
    required={
        "task_id": _v_task_id,
        "phase": _v_str,
        "profile": _v_enum(*TASK_PROFILES),
        "tier": _v_enum(*TASK_TIERS),
        "experiment_kind": _v_str,
        "mode": _v_enum(*MODES),
        "config_id": _v_str,
        "backend": _v_str,
        "loader": _v_str,
        "variant": _v_str,
        "round": _v_int(0),
        "repeat": _v_int(1),
        "order": _v_order,
        "window_indices": _v_window_indices,
        "warmup_policy": _v_policy,
        "telemetry_policy": _v_policy,
        "calibration_parameters": _v_dict_any,
        "dependencies": _v_list(_v_str, unique=True),
        "expected_outputs": _v_list(_v_safe_output_member, min_len=1, unique=True),
        "estimated_seconds": _v_num(0, exclusive=True),
        "max_seconds": _v_num(0, exclusive=True),
        "estimate_basis": _v_enum(*TASK_ESTIMATE_BASES),
        "stop_conditions": _v_list(_v_stop_condition_item, min_len=1),
    },
    optional={
        "post_exit_recheck": _v_bool,
        "post_exit_checks": _v_list(_v_str, min_len=1, unique=True),
        "description": _v_str,
        "notes": _v_str,
        "manual_switch_required": _v_bool,
        "order_label": _v_str,
        "key": _v_list(_v_any, min_len=5),
        "threads": _v_int(1),
    },
)

_TASK_MANIFEST_OBJ_SPEC = _v_obj(
    required={"tasks": _v_list(_TASK_SPEC, min_len=1)},
    optional={
        "schema": _v_str,
        "version": _v_str,
        "manual_mode_switch_wait_s": _v_num(0),
        "notes": _v_str,
    },
)


def _v_task_manifest(value: Any, path: str) -> None:
    if isinstance(value, list):
        _v_list(_TASK_SPEC, min_len=1)(value, path)
        return
    if isinstance(value, dict):
        _TASK_MANIFEST_OBJ_SPEC(value, path)
        return
    _fail(path, "expected a non-empty list of tasks or a versioned task_manifest object")


_V_BACKEND = _v_str
_V_STR_LIST = _v_list(_v_str, unique=True)
_V_SAMPLING = _v_obj({"candidates": _v_list(_v_num(0, exclusive=True), min_len=1, unique=True),
                      "selected": _v_opt(_v_num(0, exclusive=True))})

PLAN_SPEC = _v_obj(
    required={
        "schema": _v_enum(PLAN_SCHEMA),
        "kind": _v_enum(*PLAN_KINDS),
        "plan_id": _v_sha,
        "version": _v_str,
        "r2_id": _v_id,
        "modes": _v_list(_v_enum(*MODES), min_len=1, unique=True),
        "assets": _v_list(_v_obj(
            {"config_id": _v_str, "method": _v_str, "latency": _v_bool, "power": _v_bool,
             "trt": _v_bool, "static_gpu": _v_bool},
            {"discrete": _v_bool}), min_len=1),
        "backend_rules": _v_obj({
            "latency": _v_obj({"always": _V_STR_LIST},
                              {"static_gpu": _V_STR_LIST, "trt": _V_STR_LIST}),
            "power": _v_obj({"always": _V_STR_LIST},
                            {"static_gpu": _V_STR_LIST, "not_static_gpu": _V_STR_LIST,
                             "trt": _V_STR_LIST, "method_extra": _v_map(_V_STR_LIST)}),
        }),
        "rounds": _v_list(_v_int(1), min_len=1, unique=True),
        "threads": _v_map(_v_int(1), min_len=1),
        "warmup": _v_obj(
            {"windows": _v_int(0), "min_seconds": _v_num(0), "slow_probe_threshold_ms": _v_num(0, exclusive=True),
             "slow_warmup_windows": _v_int(0)},
            {"candidates": _v_list(_v_obj({"windows": _v_int(0), "min_seconds": _v_num(0)}), unique=True)}),
        "measurement": _v_obj(
            {"windows": _v_int(1), "slow_sampled_windows": _v_int(1), "deadline_ms": _v_num(0, exclusive=True)},
            {"window_candidates": _v_list(_v_int(1), unique=True)}),
        "order": _v_obj(
            {"policy": _v_enum("r1_block_shuffle", "fixed"), "seed_base": _v_int(0),
             "kind_order": _v_list(_v_enum(*KINDS), unique=True),
             "backend_order": _v_obj({"latency": _V_STR_LIST, "power": _V_STR_LIST})},
            {"observer_ab_orders": _v_list(_v_enum("AB", "BA"))}),
        "sampling": _v_obj({"power_interval_ms": _V_SAMPLING, "replay_interval_ms": _V_SAMPLING,
                            "memory_interval_ms": _V_SAMPLING, "telemetry_interval_ms": _V_SAMPLING}),
        "cooldown": _v_obj({"min_s": _v_num(0), "max_s": _v_num(0, exclusive=True),
                            "temp_margin_c": _v_num(0)}),
        "tolerances": _v_obj(
            {"cv_max": _v_num(0, exclusive=True), "observer_overhead_pct": _v_num(0),
             "memory_increment_pct": _v_num(0)},
            {"extra": _v_map(_v_num())}),
        "criteria": _v_obj({"valid": _v_list(_v_str, min_len=1), "invalid": _v_list(_v_str, min_len=1)}),
        "stop_conditions": _v_list(_v_obj({"id": _v_str, "condition": _v_str}), min_len=1),
        "budget": _v_obj(
            {"per_item_max_s": _v_num(0, exclusive=True), "total_max_s": _v_opt(_v_num(0, exclusive=True)),
             "disk_max_bytes": _v_int(1), "safety_margin_frac": _v_num(0, maximum=0.99),
             "credential_ttl_s": _v_int(1)},
            {"total_max_s_by_mode": _v_map(_v_opt(_v_num(0, exclusive=True)), key_check=_v_enum(*MODES), min_len=1),
             "cumulative_policy": _v_enum("record_only"), "record_only_scope_sha256": _v_sha},
        ),
        "dependencies": _v_list(_v_obj(
            {"dep_id": _v_id, "description": _v_str, "required": _v_bool,
             "allowed_methods": _v_list(_v_enum(*DEPENDENCY_METHODS), min_len=1, unique=True)},
            {"binding": _v_obj(
                {"method": _v_enum(*DEPENDENCY_METHODS)},
                {"config_id": _v_id, "backend": _v_id, "record_sha256": _v_sha,
                 "reason": _v_str, "threads": _v_int(1), "build_meta_path": _v_str})}),
            ),
    },
    optional={
        "branch": _v_enum("plan_b_v01"),
        "mem_available_policy": _v_enum("record_only"),
        "source_pilot": _v_obj({"r2_id": _v_id, "source_plan_id": _v_sha, "source_pilot_id": _v_id,
                                "source_materials_sha256": _v_sha, "parameters_sha256": _v_sha}),
        "bundle_files": _v_map(_v_sha, min_len=1),
        "power_exclusion": _v_str,
        "description": _v_str,
        "variants": _v_list(_v_id, min_len=1, unique=True),
        "selection": _v_obj({}, {"config_ids": _V_STR_LIST, "kinds": _v_list(_v_enum(*KINDS), unique=True),
                                 "backends": _V_STR_LIST, "rounds": _v_list(_v_int(1), unique=True)}),
        "pilot": _v_obj({"max_rounds": _v_int(1), "confirmation_rounds": _v_int(0)}),
        "task_manifest": _v_task_manifest,
        "task_manifest_version": _v_str,
        "confirmation": _v_obj({
            "source_plan_id": _v_sha, "source_pilot_id": _v_id,
            "source_materials_sha256": _v_sha, "parameters_sha256": _v_sha,
            "p1_bindings_sha256": _v_sha, "p3_files": _v_map(_v_sha, min_len=13),
        }),
        "bundle_dir": _v_str,
        "verification_paths": _v_obj({}, {
            "fidelity_dir": _v_str, "slim_payload_path": _v_str,
            "full_manifest_path": _v_str, "slim_manifest_path": _v_str,
            "engines_dir": _v_str,
        }),
    },
)


def _extract_raw_task_manifest(plan: Mapping[str, Any]) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
    """Return ``(tasks_or_none, metadata_dict)`` from a plan's optional ``task_manifest``."""
    raw = plan.get("task_manifest")
    if raw is None:
        return None, {}
    if isinstance(raw, list):
        return [dict(t) for t in raw], {"version": plan.get("task_manifest_version")}
    if isinstance(raw, dict):
        meta = {k: v for k, v in raw.items() if k != "tasks"}
        if "version" not in meta and plan.get("task_manifest_version"):
            meta["version"] = plan["task_manifest_version"]
        return [dict(t) for t in raw["tasks"]], meta
    raise PlanValidationError("E_PLAN_SCHEMA", "plan.task_manifest must be a list or versioned object")


def _is_bartlett_gpu_task(task: Mapping[str, Any], asset_methods: Mapping[str, str] | None = None) -> bool:
    """True when a task runs Bartlett MFP on a GPU backend (must execute last in each (phase, round))."""
    cid = str(task.get("config_id", "")).lower()
    method = str((asset_methods or {}).get(str(task.get("config_id", "")), "")).lower()
    is_bartlett = "bartlett" in cid or "bartlett" in method
    backend = str(task.get("backend", "")).lower()
    is_gpu = any(tok in backend for tok in ("gpu", "cuda", "trt"))
    return is_bartlett and is_gpu


def _validate_task_manifest(plan: Mapping[str, Any], known_backends: set[str]) -> None:
    tasks, _meta = _extract_raw_task_manifest(plan)
    if tasks is None:
        return
    asset_ids = {a["config_id"] for a in plan["assets"]}
    asset_methods = {a["config_id"]: a["method"] for a in plan["assets"]}
    plan_modes = set(plan["modes"])
    declared_dep_ids = {d["dep_id"] for d in plan.get("dependencies", [])}
    per_item_cap = float(plan["budget"]["per_item_max_s"])
    allowed_profiles = {"pilot"} if plan["kind"] == "pilot" else {"verification", "full", "run"}
    seen_ids: set[str] = set()
    by_id: dict[str, dict[str, Any]] = {}
    for index, task in enumerate(tasks):
        where = f"plan.task_manifest[{index}]"
        tid = task["task_id"]
        if tid in seen_ids:
            raise PlanValidationError("E_PLAN_DUPLICATE_TASK_ID", f"{where}: duplicate task_id {tid!r}")
        seen_ids.add(tid)
        by_id[tid] = task
        if task["mode"] not in plan_modes:
            raise PlanValidationError(
                "E_PLAN_MODE",
                f"{where} ({tid}): mode {task['mode']!r} not in plan.modes {plan['modes']}",
            )
        if task["config_id"] != "-" and task["config_id"] not in asset_ids:
            raise PlanValidationError(
                "E_PLAN_INVALID_CONFIG_ID",
                f"{where} ({tid}): config_id {task['config_id']!r} not '-' and not in plan.assets",
            )
        if task["profile"] not in allowed_profiles:
            raise PlanValidationError(
                "E_PLAN_PROFILE_MISMATCH",
                f"{where} ({tid}): profile {task['profile']!r} is incompatible with plan.kind={plan['kind']!r}",
            )
        max_s = float(task["max_seconds"])
        est_s = float(task["estimated_seconds"])
        if max_s < est_s:
            raise PlanValidationError(
                "E_PLAN_BUDGET",
                f"{where} ({tid}): max_seconds ({task['max_seconds']}) < estimated_seconds ({task['estimated_seconds']})",
            )
        if max_s > per_item_cap:
            raise PlanValidationError(
                "E_PLAN_BUDGET",
                f"{where} ({tid}): max_seconds ({max_s}) exceeds plan.budget.per_item_max_s ({per_item_cap})",
            )
        mode_cap = mode_hard_cap_s(plan, task["mode"])
        if mode_cap is not None and max_s > mode_cap:
            raise PlanValidationError(
                "E_PLAN_BUDGET",
                f"{where} ({tid}): max_seconds ({max_s}) exceeds mode {task['mode']} hard cap ({mode_cap})",
            )
        if task["experiment_kind"] in KINDS and task["config_id"] != "-" and task["backend"] != "-":
            allowed_backends = known_backends | set(plan["threads"])
            if task["backend"] not in allowed_backends:
                raise PlanValidationError(
                    "E_PLAN_SCHEMA",
                    f"{where} ({tid}): unknown backend {task['backend']!r} for {task['experiment_kind']}",
                )
        if tid in task["dependencies"]:
            raise PlanValidationError("E_PLAN_DEPENDENCY_CYCLE", f"{where} ({tid}): task depends on itself")
        if _is_bartlett_gpu_task(task, asset_methods) and task.get("post_exit_recheck") is False:
            raise PlanValidationError(
                "E_PLAN_BARTLETT_POST_EXIT",
                f"{where} ({tid}): Bartlett GPU tasks must enable post_exit_recheck",
            )
    # Validate all dependency references point to declared plan dep_id or valid manifest task_id
    for index, task in enumerate(tasks):
        tid = task["task_id"]
        where = f"plan.task_manifest[{index}]"
        for dep in task["dependencies"]:
            if dep not in declared_dep_ids and dep not in by_id:
                raise PlanValidationError(
                    "E_PLAN_UNKNOWN_DEPENDENCY",
                    f"{where} ({tid}): dependency {dep!r} is neither a declared plan dep_id nor a task_id in task_manifest",
                )
    # Detect dependency cycles among task_ids
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        if node in visited:
            return
        if node in visiting:
            raise PlanValidationError("E_PLAN_DEPENDENCY_CYCLE", f"cyclic task dependency involving {node!r}")
        visiting.add(node)
        for dep in by_id[node]["dependencies"]:
            if dep in by_id:
                _dfs(dep)
        visiting.remove(node)
        visited.add(node)

    for tid in by_id:
        _dfs(tid)


def compute_plan_id(plan: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of the plan without its own ``plan_id``."""
    body = {k: v for k, v in plan.items() if k != "plan_id"}
    return canonical_sha256(body)


PLAN_B = "plan_b_v01"
PLAN_B_PILOT_ID = "6ab129f4d3a49889f76dcf9d96a03e2363e08510d82565e8a0fa22817634ea25"
PLAN_B_ASSETS = ("cpk_Q3_full", "cpk_Q3_sparse")


def check_plan_b_files(bundle: Path, expected: Mapping[str, str]) -> dict[str, str]:
    """Hash the selected files at their declared physical locations, never aliases."""
    root = bundle.absolute()
    actual = {}
    for rel, digest in expected.items():
        path = root / _safe_member(rel)
        if path.resolve(strict=True) != path or not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"E_BUNDLE_DRIFT: {rel}")
        actual[rel] = digest
    return actual


def plan_b_groups(plan: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    groups = {"inputs": {}, "weights": {}, "references": {}, "engines": {}}
    for rel, digest in plan["bundle_files"].items():
        group = ("inputs" if rel.startswith("supplementary/") or rel.endswith(".h5")
                 else "weights" if rel.endswith(".pt")
                 else "engines" if rel.endswith(".engine") else "references")
        groups[group][rel] = digest
    return groups


def _validate_b(plan):
    # v01 is one immutable instrument confirmation. Its identifier binds both
    # engine paths, the prior batch, parameter bytes and every allowed task.
    if plan["kind"] == "pilot":
        if plan["plan_id"] != PLAN_B_PILOT_ID:
            _fail("plan", "different plan B confirmation or bindings", "E_B_CONFIRMATION")
        return
    template = Path(__file__).parents[1] / "configs/pilot-plan-b-v01.json"
    pilot = json.loads(template.read_bytes(), object_pairs_hook=_unique_object)
    if pilot["plan_id"] != PLAN_B_PILOT_ID or compute_plan_id(pilot) != PLAN_B_PILOT_ID:
        _fail("plan", "untrusted confirmation template")
    variable = {"kind", "version", "plan_id", "budget", "rounds", "dependencies", "task_manifest",
                "verification_paths", "description", "mem_available_policy"}
    if (canonical_bytes({k: v for k, v in plan.items() if k not in variable})
            != canonical_bytes({k: v for k, v in pilot.items() if k not in variable})
            or plan["version"] != "plan_b_v01-formal" or plan["rounds"] != [1, 2, 3]
            or set(plan.get("verification_paths", {})) - {"fidelity_dir", "engines_dir"}):
        _fail("plan", "changed scope, power exclusion, assets or sampling", "E_B_SCOPE")
    budget = plan["budget"]
    if budget != dict(pilot["budget"], per_item_max_s=300, total_max_s=4200,
                      credential_ttl_s=budget["credential_ttl_s"]) or budget["credential_ttl_s"] < 4200:
        _fail("plan.budget", "expected the F-02 acquisition budget", "E_PLAN_BUDGET")
    deps = plan["dependencies"]
    expected = [(a, b) for a in PLAN_B_ASSETS for b in ("cpu1", "gpu_native_fp32", "trt_accel")]
    if len(deps) != len(expected):
        _fail("plan.dependencies", "six fidelity bindings required", "E_B_DEPENDENCIES")
    for dep, (asset, backend) in zip(deps, expected):
        binding = dep.get("binding", {})
        method = binding.get("method")
        if (dep["dep_id"] != f"{asset}__{backend}" or not dep["required"]
                or (binding.get("config_id"), binding.get("backend")) != (asset, backend)
                or dep["allowed_methods"] != [method] or binding.get("threads") != 1
                or (backend == "cpu1" and method != "execute_r2")
                or (method == "recheck_r1" and not (binding.get("record_sha256") and binding.get("reason")))
                or (backend == "trt_accel" and binding.get("build_meta_path") !=
                    f"fidelity/trt_builds/{asset}__fp16_probe/build_meta.json")):
            _fail("plan.dependencies", "wrong V4 method or path order", "E_B_DEPENDENCIES")
    tasks, _ = _extract_raw_task_manifest(plan)
    paths = [(r, a, b) for r in (1, 2, 3) for a in PLAN_B_ASSETS for b in ("cpu1", "trt_accel")]
    if not tasks or len(tasks) != len(paths):
        _fail("task_manifest", "twelve explicit keys required", "E_B_KEYS")
    templates = pilot["task_manifest"]["tasks"][-4:]
    for i, ((rnd, asset, backend), task) in enumerate(zip(paths, tasks)):
        key = ["15W", rnd, "memory_startup", backend, asset]
        dep_ids = [f"{asset}__{backend}"]
        if backend == "trt_accel":
            dep_ids.insert(0, f"{asset}__gpu_native_fp32")
        wanted = dict(templates[i % 4], phase="run", profile="run", round=rnd, order=i+1,
                      task_id=f"15W__run__plan_b_v01__{i+1:02d}", dependencies=dep_ids,
                      config_id=asset, backend=backend, key=key, estimate_basis="formula_estimate")
        if canonical_bytes(task) != canonical_bytes(wanted):
            _fail("task_manifest", f"expected independent startup {key}", "E_B_KEYS")


def validate_plan(plan: Any) -> dict[str, Any]:
    """Strictly validate a ``topic11-edge-plan-v2`` mapping and return it."""
    PLAN_SPEC(plan, "plan")
    if "mem_available_policy" in plan and (plan.get("branch") != PLAN_B or plan["kind"] != "formal"):
        _fail("plan.mem_available_policy", "only allowed for formal plan B")
    if plan["plan_id"] != compute_plan_id(plan):
        raise PlanError("E_PLAN_ID", "plan_id does not equal the SHA-256 of the canonical plan content")
    if plan.get("branch") == PLAN_B:
        _validate_b(plan)
    elif ({"bundle_files", "power_exclusion", "source_pilot"} & plan.keys()
          or plan["r2_id"] == "topic11-plan-b-v01" or plan["version"].startswith(PLAN_B)
          or not plan["order"]["kind_order"]
          or any(PLAN_B in t["task_id"] for t in (_extract_raw_task_manifest(plan)[0] or []))):
        _fail("plan.branch", "missing plan B identity or legacy kind order")
    ids = [asset["config_id"] for asset in plan["assets"]]
    if len(set(ids)) != len(ids):
        raise PlanError("E_PLAN_SCHEMA", "plan.assets: duplicate config_id")
    if plan["kind"] != "pilot" and "pilot" in plan:
        raise PlanError("E_PLAN_SCHEMA", "plan.pilot is only allowed in kind=pilot plans")
    for kind in plan["order"]["kind_order"]:
        if kind not in plan["backend_rules"]:
            raise PlanError("E_PLAN_SCHEMA", f"plan.order.kind_order names unknown kind {kind!r}")
    known_backends = set()
    for kind, rules in plan["backend_rules"].items():
        for name, value in rules.items():
            if name == "method_extra":
                for extra in value.values():
                    known_backends.update(extra)
            else:
                known_backends.update(value)
    missing_threads = sorted(known_backends - set(plan["threads"]))
    if missing_threads:
        raise PlanError("E_PLAN_SCHEMA", f"plan.threads: no thread count for backend(s) {missing_threads}")
    for kind, order in plan["order"]["backend_order"].items():
        if set(order) != set(_rule_backends(plan["backend_rules"][kind], plan["assets"])):
            raise PlanError("E_PLAN_SCHEMA", f"plan.order.backend_order.{kind} must list exactly the {kind} backends")
    cooldown = plan["cooldown"]
    if cooldown["max_s"] < cooldown["min_s"]:
        raise PlanError("E_PLAN_SCHEMA", "plan.cooldown.max_s must be >= min_s")
    budget = plan["budget"]
    mode_limits = budget.get("total_max_s_by_mode", {})
    standalone = plan["plan_id"] == P3_CONFIRMATION_ID
    if not standalone and ("confirmation" in plan or plan["version"] == "2.5-p3" or any(
            t["task_id"].startswith("15W__P3__v25_") for t in (_extract_raw_task_manifest(plan)[0] or []))):
        _fail("plan.confirmation", "changed P3 confirmation plan or parameter binding")
    if budget.get("cumulative_policy") == "record_only":
        tasks, _ = _extract_raw_task_manifest(plan)
        # Re-sealing a copied plan must not silently extend this exception to a different batch or task set.
        scope = canonical_sha256({"r2_id": plan["r2_id"], "task_manifest": plan.get("task_manifest")})
        if budget.get("record_only_scope_sha256") != scope:
            _fail("plan.budget", "record_only scope does not match batch and task manifest")
        if (plan["kind"] != "pilot" or plan["modes"] != ["15W"]
                or budget["total_max_s"] is not None or mode_limits != {"15W": None}
                or not tasks or any(t["phase"] not in (("P3",) if standalone else ("P0", "P1", "P2"))
                                    or t["tier"] == "conditional"
                                    for t in tasks)):
            _fail("plan.budget", "record_only requires explicit null caps and a scoped 15W Pilot manifest")
    elif budget["total_max_s"] is None or None in mode_limits.values() or "record_only_scope_sha256" in budget:
        _fail("plan.budget", "null caps and exceptions require explicit record_only policy")
    elif budget["total_max_s"] < budget["per_item_max_s"]:
        raise PlanError("E_PLAN_SCHEMA", "plan.budget.total_max_s must be >= per_item_max_s")
    for cap_mode, cap_val in mode_limits.items():
        if cap_val is not None and cap_val < budget["per_item_max_s"]:
            raise PlanError(
                "E_PLAN_SCHEMA",
                f"plan.budget.total_max_s_by_mode.{cap_mode} must be >= per_item_max_s",
            )
    for dep in plan["dependencies"]:
        if dep["required"] and "not_applicable" in dep["allowed_methods"]:
            raise PlanError("E_PLAN_SCHEMA", f"required dependency {dep['dep_id']!r} cannot allow not_applicable")
    dep_ids = [dep["dep_id"] for dep in plan["dependencies"]]
    if len(set(dep_ids)) != len(dep_ids):
        raise PlanError("E_PLAN_SCHEMA", "plan.dependencies: duplicate dep_id")
    if plan["kind"] == "formal":
        for name, spec in plan["sampling"].items():
            if plan.get("branch") == PLAN_B and name in ("power_interval_ms", "replay_interval_ms"):
                continue  # _validate_b proved the entire ordered memory-only scope and exclusion.
            if spec["selected"] is None or spec["selected"] not in spec["candidates"]:
                raise PlanError("E_PLAN_PARAMETER_UNDECIDED",
                                f"formal plan needs sampling.{name}.selected chosen from its candidates")
        if plan["measurement"].get("window_candidates") and \
                plan["measurement"]["windows"] not in plan["measurement"]["window_candidates"]:
            raise PlanError("E_PLAN_PARAMETER_UNDECIDED", "formal measurement.windows must be a listed candidate")
        if "pilot" in plan:
            raise PlanError("E_PLAN_SCHEMA", "formal plan cannot carry a pilot section")
    unknown_modes = [m for m in plan["modes"] if m not in POWER_MODE_CONTRACTS]
    if unknown_modes:
        raise PlanError("E_PLAN_SCHEMA", f"unknown power mode(s) {unknown_modes}")
    _validate_task_manifest(plan, known_backends)
    return plan


def load_plan(path: Path | str) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    try:
        plan = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, ValueError) as exc:
        raise PlanError("E_PLAN_JSON", f"{path}: {exc}") from exc
    return validate_plan(plan)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def finalize_plan(body: Mapping[str, Any]) -> dict[str, Any]:
    """Return a validated plan with ``schema`` and a freshly computed ``plan_id``."""
    plan = {**body, "schema": PLAN_SCHEMA}
    plan["plan_id"] = compute_plan_id(plan)
    return validate_plan(plan)


# --- key expansion ----------------------------------------------------------


def _rule_backends(rules: Mapping[str, Any], assets: Sequence[Mapping[str, Any]]) -> list[str]:
    names: list[str] = []
    for asset in assets:
        for backend in _asset_backends(rules, asset):
            if backend not in names:
                names.append(backend)
    return names


def _asset_backends(rules: Mapping[str, Any], asset: Mapping[str, Any]) -> list[str]:
    """Backends for one asset and one kind, in the R1 declaration order."""
    backends = list(rules["always"])
    static = asset["static_gpu"]
    backends.extend(rules.get("static_gpu", []) if static else rules.get("not_static_gpu", []))
    if asset["trt"]:
        backends.extend(rules.get("trt", []))
    backends.extend(rules.get("method_extra", {}).get(asset["method"], []))
    return backends


def _formal_task_keys(plan: Mapping[str, Any], mode: str) -> list[tuple[str, int, str, str, str]] | None:
    if plan.get("branch") == PLAN_B:
        validate_plan(plan)
    if plan["kind"] != "formal" or "task_manifest" not in plan:
        return None
    tasks = expand_tasks(plan, mode, profile="run")
    keys = [tuple(t["key"]) for t in tasks]
    if not keys:
        raise PlanError("E_PLAN_EMPTY", "formal task manifest has no selected run tasks")
    if len(set(keys)) != len(keys):
        raise PlanError("E_PLAN_DUPLICATE_KEY", "formal tasks need distinct round/kind/backend/config keys")
    return keys


def expand_keys(plan: Mapping[str, Any], mode: str) -> list[tuple[str, int, str, str, str]]:
    """Canonical ``(power_mode, round, kind, backend, config_id)`` keys for one mode.

    Equivalent to R1 ``build_expected_keys`` for the R1 default plan (471 keys
    per mode; 942 for two modes).  Honours the optional ``selection`` filter.
    """
    if mode not in plan["modes"]:
        raise PlanError("E_PLAN_MODE", f"mode {mode!r} is not part of plan modes {plan['modes']}")
    manifest_keys = _formal_task_keys(plan, mode)
    if manifest_keys is not None:
        return manifest_keys
    selection = plan.get("selection") or {}
    keys: list[tuple[str, int, str, str, str]] = []
    for rnd in plan["rounds"]:
        if "rounds" in selection and rnd not in selection["rounds"]:
            continue
        for asset in plan["assets"]:
            if "config_ids" in selection and asset["config_id"] not in selection["config_ids"]:
                continue
            for kind in plan["order"]["kind_order"]:
                if not asset.get(kind, False):
                    continue
                if "kinds" in selection and kind not in selection["kinds"]:
                    continue
                for backend in _asset_backends(plan["backend_rules"][kind], asset):
                    if "backends" in selection and backend not in selection["backends"]:
                        continue
                    keys.append((mode, rnd, kind, backend, asset["config_id"]))
    if len(keys) != len(set(keys)):
        raise PlanError("E_PLAN_DUPLICATE_KEY", "key expansion produced duplicate keys")
    if not keys:
        raise PlanError("E_PLAN_EMPTY", "plan expands to no keys for this mode")
    return keys


def key_name(key: Sequence[Any]) -> str:
    """Stable file-system-safe name for a key or unit key."""
    return "__".join(str(part) for part in key)


def keys_digest(keys: Iterable[Sequence[Any]]) -> str:
    return canonical_sha256(sorted([list(k) for k in keys]))


def order_keys(plan: Mapping[str, Any], mode: str) -> list[tuple[str, int, str, str, str]]:
    """Deterministic execution order.  ``r1_block_shuffle`` reproduces R1 ``build_mode_plan``."""
    keys = expand_keys(plan, mode)
    order = plan["order"]
    if order["policy"] == "fixed" or "task_manifest" in plan:
        return keys
    ordered: list[tuple[str, int, str, str, str]] = []
    base = order["seed_base"]
    for rnd in plan["rounds"]:
        seed = base + int(rnd)
        offset = 0
        for kind in order["kind_order"]:
            for index, backend in enumerate(order["backend_order"][kind]):
                cids = [k[4] for k in keys if k[1] == rnd and k[2] == kind and k[3] == backend]
                rng = random.Random(seed * 100 + offset + index)
                rng.shuffle(cids)
                ordered.extend((mode, rnd, kind, backend, cid) for cid in cids)
            offset += 50
    if set(ordered) != set(keys) or len(ordered) != len(keys):
        raise PlanError("E_PLAN_ORDER", "ordered keys differ from expanded keys")
    return ordered


# --- unified task_manifest expansion, CSV export, budget & consistency ------


def _order_tasks_bartlett_last(
    tasks: Sequence[Mapping[str, Any]],
    asset_methods: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return copies of ``tasks`` with Bartlett GPU tasks placed last inside each ``(mode, phase, round)``."""
    result = [dict(t) for t in tasks]
    groups: dict[tuple[str, str, int], list[int]] = {}
    for idx, task in enumerate(result):
        key = (str(task.get("mode", "")), str(task["phase"]), int(task["round"]))
        groups.setdefault(key, []).append(idx)
    for indices in groups.values():
        non_b: list[dict[str, Any]] = []
        bartlett: list[dict[str, Any]] = []
        for idx in indices:
            item = result[idx]
            if _is_bartlett_gpu_task(item, asset_methods):
                item["post_exit_recheck"] = True
                checks = list(item.get("post_exit_checks") or [])
                for required_check in ("memory_baseline", "temperature_baseline"):
                    if required_check not in checks:
                        checks.append(required_check)
                item["post_exit_checks"] = checks
                bartlett.append(item)
            else:
                non_b.append(item)
        reordered = non_b + bartlett
        for slot, item in zip(indices, reordered):
            result[slot] = item
    return result


def _synthesize_legacy_tasks(plan: Mapping[str, Any], mode: str, *, profile: str | None = None) -> list[dict[str, Any]]:
    """Synthesize deterministic task objects from ``order_keys`` for legacy plans lacking ``task_manifest``."""
    plan_kind = plan["kind"]
    if plan_kind == "pilot":
        if profile is not None and profile != "pilot":
            return []
        eff_profile = "pilot"
    else:
        if profile == "pilot":
            return []
        eff_profile = profile if profile in ("verification", "full", "run") else "run"
    keys = order_keys(plan, mode)
    variants = list(plan.get("variants") or ["default"])
    use_variant_suffix = bool(plan.get("variants"))
    per_item_max = float(plan["budget"]["per_item_max_s"])
    est_s = round(min(per_item_max * 0.1, 60.0), 3)
    if est_s <= 0.0:
        est_s = per_item_max
    req_deps = [d["dep_id"] for d in plan.get("dependencies", []) if d.get("required")]
    stop_ids = [s["id"] for s in plan.get("stop_conditions", [])]
    telemetry_policy = {k: v.get("selected") for k, v in plan["sampling"].items()}
    warmup_policy = dict(plan["warmup"])
    win_spec = {
        "count": int(plan["measurement"]["windows"]),
        "slow_sampled": int(plan["measurement"]["slow_sampled_windows"]),
    }
    tasks: list[dict[str, Any]] = []
    order_idx = 0
    for key in keys:
        k_mode, rnd, kind, backend, config_id = key
        for variant in variants:
            tid = key_name((*key, variant)) if use_variant_suffix else key_name(key)
            tasks.append({
                "task_id": tid,
                "phase": kind,
                "profile": eff_profile,
                "tier": "minimal",
                "experiment_kind": kind,
                "mode": k_mode,
                "config_id": config_id,
                "backend": backend,
                "loader": "trt_host" if backend.startswith("trt_") else "legacy_checkpoint",
                "variant": variant,
                "round": int(rnd),
                "repeat": 1,
                "order": order_idx,
                "window_indices": dict(win_spec),
                "warmup_policy": dict(warmup_policy),
                "telemetry_policy": {**telemetry_policy, "interval_ms": telemetry_policy[
                    "power_interval_ms" if kind == "power" else "telemetry_interval_ms"]},
                "calibration_parameters": {"sustained_s": 60, "sandwich_idle_s": 30} if kind == "power" else {},
                "dependencies": list(req_deps),
                "expected_outputs": [f"results/{tid}.json"],
                "estimated_seconds": est_s,
                "max_seconds": per_item_max,
                "estimate_basis": "formula_estimate",
                "stop_conditions": list(stop_ids),
                "key": list(key),
            })
            order_idx += 1
    return tasks


def expand_tasks(
    plan: Mapping[str, Any],
    mode: str,
    *,
    profile: str | None = None,
    phases: Sequence[str] | None = None,
    include_conditional: bool = True,
) -> list[dict[str, Any]]:
    """Single-source task expansion for both v2 ``task_manifest`` plans and legacy plans.

    Always places Bartlett GPU tasks last within each ``(phase, round)`` and attaches
    ``post_exit_recheck=True`` with memory & temperature baseline checks.
    """
    if mode not in plan["modes"]:
        raise PlanError("E_PLAN_MODE", f"mode {mode!r} is not part of plan modes {plan['modes']}")
    if plan.get("branch") == PLAN_B:
        validate_plan(plan)
    phase_set: set[str] | None = None
    if phases is not None:
        if isinstance(phases, str):
            phase_list = [phases]
        else:
            phase_list = list(phases)
        if not phase_list:
            raise PlanValidationError("E_PLAN_PHASE", "phases filter must not be empty")
        invalid_phases = [p for p in phase_list if p not in PILOT_PHASES]
        if invalid_phases:
            raise PlanValidationError(
                "E_PLAN_PHASE",
                f"invalid phase(s) {invalid_phases}; expected values in {list(PILOT_PHASES)}",
            )
        phase_set = set(phase_list)
    asset_methods = {a["config_id"]: a["method"] for a in plan["assets"]}
    raw_tasks, _meta = _extract_raw_task_manifest(plan)
    if raw_tasks is not None:
        known_backends: set[str] = set(plan["threads"])
        _validate_task_manifest(plan, known_backends)
        filtered = [t for t in raw_tasks if t["mode"] == mode]
        if profile is not None:
            filtered = [t for t in filtered if t["profile"] == profile]
        if phase_set is not None:
            filtered = [t for t in filtered if t["phase"] in phase_set]
        if not include_conditional:
            filtered = [t for t in filtered if t["tier"] != "conditional"]
        if plan["kind"] == "formal" and profile == "run":
            for item in filtered:
                kind = item["experiment_kind"]
                if kind not in ("latency", "power_sustained", "power_replay_1hz", "memory_startup", "timing_resolution"):
                    raise PlanError("E_UNKNOWN_UNIT_KIND", f"unsupported formal task {kind}")
                key = [mode, item["round"], kind, item["backend"], item["config_id"]]
                if item.get("key", key) != key or item["repeat"] != 1:
                    raise PlanError("E_PLAN_SCHEMA", "formal key identity mismatch or unexpanded repeat")
                if item["backend"] not in plan["threads"] or item["loader"] not in (
                        "legacy_checkpoint", "slim_deploy", "trt_host", "reference"):
                    raise PlanError("E_PLAN_SCHEMA", "unsupported backend or loader")
                item["key"] = key
        return _order_tasks_bartlett_last(filtered, asset_methods)
    synthesized = _synthesize_legacy_tasks(plan, mode, profile=profile)
    if phase_set is not None:
        synthesized = [t for t in synthesized if t["phase"] in phase_set]
    if not include_conditional:
        synthesized = [t for t in synthesized if t["tier"] != "conditional"]
    return _order_tasks_bartlett_last(synthesized, asset_methods)


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, str)):
        return str(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def export_expected_csv(
    plan: Mapping[str, Any],
    mode: str,
    out_path: Path | str,
    *,
    profile: str | None = None,
    phases: Sequence[str] | None = None,
    include_conditional: bool = True,
    guard: "PathGuard | None" = None,
) -> list[dict[str, Any]]:
    """Export ``{pilot,verification,run}_expected.csv`` directly from ``expand_tasks``."""
    tasks = expand_tasks(plan, mode, profile=profile, phases=phases, include_conditional=include_conditional)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(EXPECTED_CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for task in tasks:
        row = {col: _csv_cell(task.get(col, False if col == "post_exit_recheck" else "")) for col in EXPECTED_CSV_COLUMNS}
        writer.writerow(row)
    atomic_write_bytes(out_path, buf.getvalue().encode("utf-8"), guard=guard)
    return tasks


def mode_hard_cap_s(plan: Mapping[str, Any], mode: str) -> float | None:
    """Return the cumulative limit in seconds, or None for a record-only Pilot."""
    if mode not in MODES:
        raise PlanError("E_PLAN_MODE", f"unknown power mode {mode!r}")
    budget = plan["budget"]
    by_mode = budget.get("total_max_s_by_mode") or {}
    if budget.get("cumulative_policy") == "record_only":
        if mode != "15W" or plan["kind"] != "pilot" or plan["modes"] != [mode]:
            raise PlanError("E_PLAN_MODE", "record_only applies to a 15W Pilot only")
        return None
    return float(by_mode.get(mode, budget["total_max_s"]))


def compute_plan_budget(plan: Mapping[str, Any], *, mode: str | None = None) -> dict[str, Any]:
    """Compute tier, mode, phase, and ``estimate_basis`` budgets directly from ``expand_tasks``."""
    modes = [mode] if mode is not None else list(plan["modes"])
    for m in modes:
        if m not in plan["modes"]:
            raise PlanError("E_PLAN_MODE", f"mode {m!r} is not part of plan modes {plan['modes']}")
    _raw_tasks, meta = _extract_raw_task_manifest(plan)
    safety_margin_frac = float(plan["budget"]["safety_margin_frac"])
    cap_s_by_mode = {m: mode_hard_cap_s(plan, m) for m in modes}
    switch_wait_each = float(meta.get("manual_mode_switch_wait_s", DEFAULT_MANUAL_MODE_SWITCH_WAIT_S))
    manual_mode_switch_count = max(0, len(modes) - 1)
    manual_mode_switch_wait_s = manual_mode_switch_count * switch_wait_each

    by_tier = {t: 0.0 for t in TASK_TIERS}
    by_phase: dict[str, dict[str, Any]] = {}
    by_estimate_basis: dict[str, dict[str, Any]] = {
        b: {"task_count": 0, "estimated_s": 0.0, "max_s": 0.0} for b in TASK_ESTIMATE_BASES
    }
    by_mode: dict[str, dict[str, Any]] = {}
    total_tasks = 0
    total_raw_max_s = 0.0

    for m in modes:
        m_cap_s = cap_s_by_mode[m]
        tasks = expand_tasks(plan, m, include_conditional=True)
        m_tier = {t: 0.0 for t in TASK_TIERS}
        m_phase: dict[str, dict[str, Any]] = {}
        m_basis: dict[str, dict[str, Any]] = {
            b: {"task_count": 0, "estimated_s": 0.0, "max_s": 0.0} for b in TASK_ESTIMATE_BASES
        }
        m_raw_max_s = 0.0
        for task in tasks:
            est = float(task["estimated_seconds"])
            mx = float(task["max_seconds"])
            tier = task["tier"]
            phase = task["phase"]
            basis = task["estimate_basis"]
            m_tier[tier] += est
            by_tier[tier] += est
            m_raw_max_s += mx
            total_raw_max_s += mx
            for target_phase in (m_phase, by_phase):
                slot = target_phase.setdefault(phase, {"task_count": 0, "estimated_s": 0.0, "max_s": 0.0})
                slot["task_count"] += 1
                slot["estimated_s"] = round(slot["estimated_s"] + est, 6)
                slot["max_s"] = round(slot["max_s"] + mx, 6)
            for target_basis in (m_basis, by_estimate_basis):
                slot = target_basis[basis]
                slot["task_count"] += 1
                slot["estimated_s"] = round(slot["estimated_s"] + est, 6)
                slot["max_s"] = round(slot["max_s"] + mx, 6)
        m_minimal = round(m_tier["minimal"], 6)
        m_recommended = round(m_tier["minimal"] + m_tier["recommended"], 6)
        m_conditional = round(m_recommended + m_tier["conditional"], 6)
        m_with_margin = round(m_conditional * (1.0 + safety_margin_frac), 6)
        m_worst = round(max(m_raw_max_s, m_with_margin), 6)
        by_mode[m] = {
            "task_count": len(tasks),
            "minimal_s": m_minimal,
            "recommended_s": m_recommended,
            "conditional_s": m_conditional,
            "raw_max_s": round(m_raw_max_s, 6),
            "with_safety_margin_s": m_with_margin,
            "worst_case_s": m_worst,
            "cap_s": m_cap_s,
            "within_cap": None if m_cap_s is None else m_with_margin <= m_cap_s,
            "by_tier": {k: round(v, 6) for k, v in m_tier.items()},
            "by_phase": m_phase,
            "by_estimate_basis": m_basis,
        }
        total_tasks += len(tasks)

    minimal_s = round(by_tier["minimal"], 6)
    recommended_s = round(by_tier["minimal"] + by_tier["recommended"], 6)
    conditional_s = round(recommended_s + by_tier["conditional"], 6)
    with_safety_margin_s = round(conditional_s * (1.0 + safety_margin_frac), 6)
    worst_case_s = round(max(total_raw_max_s, with_safety_margin_s) + manual_mode_switch_wait_s, 6)
    top_cap_s = cap_s_by_mode[modes[0]] if len(modes) == 1 else float(plan["budget"]["total_max_s"])
    total_cap_s = None if top_cap_s is None else round(sum(cap_s_by_mode.values()), 6)
    overhead = {}
    if plan.get("branch") == PLAN_B:
        pilot = plan["kind"] == "pilot"
        overhead = {"coordination_max_s": 180 if pilot else 600,
                    "typical_with_coordination_s": minimal_s + (60 if pilot else 180),
                    "conservative_with_coordination_s": 1810 if pilot else 2460}
        worst_case_s += overhead["coordination_max_s"]
        by_mode["15W"].update(overhead, worst_case_s=worst_case_s, within_cap=worst_case_s <= top_cap_s)
    return {
        **overhead,
        "plan_id": plan["plan_id"],
        "plan_kind": plan["kind"],
        "modes": modes,
        "task_count": total_tasks,
        "minimal_s": minimal_s,
        "recommended_s": recommended_s,
        "conditional_s": conditional_s,
        "raw_max_s": round(total_raw_max_s, 6),
        "safety_margin_frac": safety_margin_frac,
        "with_safety_margin_s": with_safety_margin_s,
        "worst_case_s": worst_case_s,
        "cap_s": top_cap_s,
        "cap_s_by_mode": cap_s_by_mode,
        "total_cap_s": total_cap_s,
        "within_cap": None if top_cap_s is None else all(info["within_cap"] for info in by_mode.values()),
        "by_tier": {k: round(v, 6) for k, v in by_tier.items()},
        "by_mode": by_mode,
        "by_phase": by_phase,
        "by_estimate_basis": by_estimate_basis,
        "manual_mode_switch_count": manual_mode_switch_count,
        "manual_mode_switch_wait_s": round(manual_mode_switch_wait_s, 6),
        "has_pending_hardware_confirm": by_estimate_basis["pending_hardware_confirm"]["task_count"] > 0,
    }


def _extract_task_entries(items: Sequence[Any], label: str) -> tuple[list[str], list[dict[str, Any]]]:
    ids: list[str] = []
    meta_records: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if isinstance(item, str):
            ids.append(item)
        elif isinstance(item, Mapping):
            tid = item.get("task_id")
            if not isinstance(tid, str) or not tid:
                raise PlanValidationError("E_TASK_SET_MISMATCH", f"{label}[{idx}]: missing string task_id")
            ids.append(tid)
            meta_records.append(dict(item))
        else:
            raise PlanValidationError("E_TASK_SET_MISMATCH", f"{label}[{idx}]: expected task_id str or mapping")
    return ids, meta_records


def _find_duplicates(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    dups: set[str] = set()
    for v in values:
        if v in seen:
            dups.add(v)
        seen.add(v)
    return sorted(dups)


def _check_bartlett_order(ordered_tasks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    seen_bartlett_in_group: dict[tuple[str, str, int], str] = {}
    for task in ordered_tasks:
        group = (str(task.get("mode", "")), str(task.get("phase", "")), int(task.get("round", 0)))
        tid = str(task.get("task_id", ""))
        if _is_bartlett_gpu_task(task):
            seen_bartlett_in_group.setdefault(group, tid)
        elif group in seen_bartlett_in_group:
            violations.append({
                "mode": group[0],
                "phase": group[1],
                "round": group[2],
                "bartlett_task_id": seen_bartlett_in_group[group],
                "following_task_id": tid,
            })
    return violations


def verify_task_set_consistency(
    expected_tasks: Sequence[Mapping[str, Any]],
    dispatched_records: Sequence[Any],
    accepted_records: Sequence[Any],
    *,
    stopped_records: Sequence[Any] | None = None,
    legal_skipped_records: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Assert ``expected == dispatched == accepted (+ legal_skipped)`` with no duplicates,
    missing/drifted metadata, or Bartlett order defects."""
    exp_list = [dict(t) for t in expected_tasks]
    exp_ids = [str(t["task_id"]) for t in exp_list]
    dup_expected = _find_duplicates(exp_ids)
    exp_by_id = {str(t["task_id"]): t for t in exp_list}

    disp_ids, disp_meta = _extract_task_entries(dispatched_records, "dispatched_records")
    acc_ids, acc_meta = _extract_task_entries(accepted_records, "accepted_records")
    skip_ids, skip_meta = _extract_task_entries(legal_skipped_records or (), "legal_skipped_records")
    stop_ids, _stop_meta = _extract_task_entries(stopped_records or (), "stopped_records")

    dup_dispatched = _find_duplicates(disp_ids)
    dup_accepted = _find_duplicates(acc_ids + skip_ids)
    dup_stopped = _find_duplicates(stop_ids)
    overlap_acc_stop = sorted((set(acc_ids) | set(skip_ids)) & set(stop_ids))

    exp_set = set(exp_ids)
    disp_set = set(disp_ids)
    acc_set = set(acc_ids) | set(skip_ids)
    stop_set = set(stop_ids)

    if stop_set:
        missing_dispatched = sorted(exp_set - disp_set - stop_set)
        extra_dispatched = sorted(disp_set - exp_set)
        missing_accepted = sorted(disp_set - acc_set)
        extra_accepted = sorted(acc_set - exp_set)
        extra_stopped = sorted(stop_set - exp_set)
    else:
        missing_dispatched = sorted(exp_set - disp_set)
        extra_dispatched = sorted(disp_set - exp_set)
        missing_accepted = sorted(exp_set - acc_set)
        extra_accepted = sorted(acc_set - exp_set)
        extra_stopped = []

    required_meta_fields = ("task_id", "phase", "mode", "variant", "profile", "config_id", "backend", "round")
    checked_fields = ("phase", "mode", "variant", "profile", "config_id", "backend", "round")
    metadata_mismatches: list[dict[str, Any]] = []
    missing_metadata: list[dict[str, Any]] = []

    for source, records in (("accepted", acc_meta), ("legal_skipped", skip_meta)):
        for rec in records:
            tid = str(rec["task_id"])
            missing_fields = [f for f in required_meta_fields if f not in rec or rec[f] is None]
            if missing_fields:
                missing_metadata.append({
                    "source": source,
                    "task_id": tid,
                    "missing_fields": missing_fields,
                })

    for source, records in (("dispatched", disp_meta), ("accepted", acc_meta), ("legal_skipped", skip_meta)):
        for rec in records:
            tid = str(rec["task_id"])
            expected_rec = exp_by_id.get(tid)
            if expected_rec is None:
                continue
            for field in checked_fields:
                if field in rec and rec[field] is not None and field in expected_rec and rec[field] != expected_rec[field]:
                    metadata_mismatches.append({
                        "source": source,
                        "task_id": tid,
                        "field": field,
                        "expected": expected_rec[field],
                        "actual": rec[field],
                    })

    order_violations = _check_bartlett_order(exp_list)
    if not extra_dispatched and not dup_dispatched:
        disp_tasks = [exp_by_id[tid] for tid in disp_ids if tid in exp_by_id]
        order_violations.extend(_check_bartlett_order(disp_tasks))

    detail = {
        "duplicate_expected": dup_expected,
        "duplicate_dispatched": dup_dispatched,
        "duplicate_accepted": dup_accepted,
        "duplicate_stopped": dup_stopped,
        "overlap_accepted_stopped": overlap_acc_stop,
        "missing_dispatched": missing_dispatched,
        "extra_dispatched": extra_dispatched,
        "missing_accepted": missing_accepted,
        "extra_accepted": extra_accepted,
        "extra_stopped": extra_stopped,
        "metadata_mismatches": metadata_mismatches,
        "missing_metadata": missing_metadata,
        "order_violations": order_violations,
    }
    has_dups = bool(dup_expected or dup_dispatched or dup_accepted or dup_stopped or overlap_acc_stop)
    has_set_diff = bool(missing_dispatched or extra_dispatched or missing_accepted or extra_accepted or extra_stopped)
    if has_dups or has_set_diff or metadata_mismatches or missing_metadata or order_violations:
        if has_dups:
            code = "E_TASK_DUPLICATE"
        elif metadata_mismatches:
            code = "E_TASK_METADATA_MISMATCH"
        elif missing_metadata:
            code = "E_TASK_METADATA_MISSING"
        elif order_violations:
            code = "E_TASK_ORDER"
        else:
            code = "E_TASK_SET_MISMATCH"
        raise PlanValidationError(code, json.dumps(detail, sort_keys=True, ensure_ascii=False), detail=detail)

    return {
        "status": "STOPPED" if stop_set else "PASS",
        "expected_count": len(exp_ids),
        "dispatched_count": len(disp_ids),
        "accepted_count": len(acc_ids),
        "legal_skipped_count": len(skip_ids),
        "stopped_count": len(stop_ids),
        "task_ids_sha256": canonical_sha256(sorted(exp_ids)),
        "expected_order_sha256": canonical_sha256(exp_ids),
    }


def load_asset_rows(csv_path: Path | str) -> list[dict[str, Any]]:
    """Minimal reader for ``scripts/remote_workflow/jetson_pack/configs/asset-plan.csv`` (only the columns expansion needs)."""
    rows = []
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row = {"config_id": raw["config_id"], "method": raw["method"]}
            for flag in ("latency", "power", "trt", "static_gpu", "discrete"):
                value = raw[flag].strip()
                if value not in ("0", "1"):
                    raise PlanError("E_PLAN_SCHEMA", f"asset flag {flag}={value!r} is not 0/1 for {raw['config_id']}")
                row[flag] = value == "1"
            rows.append(row)
    return rows


def r1_default_plan_body(asset_rows: Sequence[Mapping[str, Any]], *, r2_id: str, kind: str = "formal",
                         modes: Sequence[str] = ("15W", "10W"), version: str = "r1-regression") -> dict[str, Any]:
    """Plan body reproducing the R1 matrix rules (used for regression and fixtures)."""
    assets = [{"config_id": r["config_id"], "method": r["method"], "latency": bool(r["latency"]),
               "power": bool(r["power"]), "trt": bool(r["trt"]), "static_gpu": bool(r["static_gpu"]),
               "discrete": bool(r.get("discrete", False))} for r in asset_rows]
    selected = None if kind == "pilot" else None
    sampling = {name: {"candidates": [candidate], "selected": candidate if kind == "formal" else selected}
                for name, candidate in (("power_interval_ms", 200.0), ("replay_interval_ms", 50.0),
                                        ("memory_interval_ms", 20.0), ("telemetry_interval_ms", 100.0))}
    body: dict[str, Any] = {
        "kind": kind, "version": version, "r2_id": r2_id, "modes": list(modes), "assets": assets,
        "backend_rules": {
            "latency": {"always": ["cpu1", "cpu4", "gpu_native"], "static_gpu": ["gpu_static"],
                        "trt": ["trt_fp32", "trt_accel"]},
            "power": {"always": ["cpu4"], "static_gpu": ["gpu_static"], "not_static_gpu": ["gpu_native"],
                      "trt": ["trt_accel"], "method_extra": {"CPK-Net": ["cpu1"]}},
        },
        "rounds": list(R1_ROUNDS),
        "threads": {"cpu1": 1, "cpu4": 4, "gpu_native": 1, "gpu_static": 1, "trt_fp32": 1, "trt_accel": 1},
        "warmup": {"windows": 100, "min_seconds": 5.0, "slow_probe_threshold_ms": 100.0, "slow_warmup_windows": 10},
        "measurement": {"windows": 700, "slow_sampled_windows": 100, "deadline_ms": 1000.0},
        "order": {"policy": "r1_block_shuffle", "seed_base": R1_BLOCK_SEED_BASE, "kind_order": ["latency", "power"],
                  "backend_order": {"latency": list(R1_LATENCY_BACKEND_ORDER), "power": list(R1_POWER_BACKEND_ORDER)}},
        "sampling": sampling,
        "cooldown": {"min_s": 30.0, "max_s": 120.0, "temp_margin_c": 3.0},
        "tolerances": {"cv_max": 0.10, "observer_overhead_pct": 2.0, "memory_increment_pct": 5.0},
        "criteria": {"valid": ["marker complete", "700 unique windows"], "invalid": ["cooldown exceeded"]},
        "stop_conditions": [{"id": "cooldown", "condition": "cooldown > 120 s stops dispatch"}],
        "budget": {"per_item_max_s": 1800.0, "total_max_s": 86400.0, "disk_max_bytes": 50 * 1024 ** 3,
                   "safety_margin_frac": 0.2, "credential_ttl_s": 72 * 3600},
        "dependencies": [],
    }
    if kind == "pilot":
        body["pilot"] = {"max_rounds": 2, "confirmation_rounds": 1}
    return body


# ---------------------------------------------------------------------------
# Output layout and path guard
# ---------------------------------------------------------------------------


def _is_within(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


class PathGuard:
    """Resolve realpath / parents / symlinks before every write.

    ``allowed_roots`` are the only places that may be written.  A symlink on any
    component below an allowed root is refused, as is anything that resolves
    into R1 deliveries, acceptance/review packages or ``PROTECTED_OUTPUT_DIRS``.
    """

    def __init__(self, project_root: Path | str, allowed_roots: Sequence[Path | str] | None = None,
                 extra_protected: Sequence[Path | str] = ()) -> None:
        self.project_root = Path(os.path.abspath(project_root))
        roots = allowed_roots if allowed_roots is not None else [
            self.project_root / "output" / "data" / R2_SUPPLEMENT_DIR]
        self.allowed_roots = [Path(os.path.abspath(r)) for r in roots]
        self.extra_protected = [Path(os.path.abspath(p)) for p in extra_protected]

    def _protected_names(self) -> list[str]:
        return [*PROTECTED_OUTPUT_DIRS, *PROTECTED_R1_PATTERNS]

    def _first_component_under_output_data(self, path: Path) -> str | None:
        base = self.project_root / "output" / "data"
        for candidate_base in (base, Path(os.path.realpath(base))):
            if _is_within(path, candidate_base) and path != candidate_base:
                return path.relative_to(candidate_base).parts[0]
        return None

    def check(self, path: Path | str) -> Path:
        lexical = Path(os.path.abspath(path))
        real = Path(os.path.realpath(lexical))
        for candidate in (lexical, real):
            name = self._first_component_under_output_data(candidate)
            if name is not None and any(fnmatch.fnmatchcase(name, pattern) for pattern in self._protected_names()):
                raise PathGuardError("E_PROTECTED", f"refusing to write protected directory {name!r}: {candidate}")
            for extra in self.extra_protected:
                if _is_within(candidate, extra) or _is_within(candidate, Path(os.path.realpath(extra))):
                    raise PathGuardError("E_PROTECTED", f"refusing to write protected path {extra}: {candidate}")
        root = next((r for r in self.allowed_roots if _is_within(lexical, r)), None)
        if root is None:
            raise PathGuardError("E_OUTSIDE_ROOT", f"{lexical} is outside the allowed R2 output roots")
        current = root
        for part in lexical.relative_to(root).parts:
            current = current / part
            if os.path.islink(current):
                raise PathGuardError("E_SYMLINK", f"symlink on write path: {current}")
        if os.path.islink(root):
            raise PathGuardError("E_SYMLINK", f"allowed root is a symlink: {root}")
        if not _is_within(real, Path(os.path.realpath(root))):
            raise PathGuardError("E_ESCAPE", f"{lexical} resolves outside {root}")
        return lexical


def validate_identifier(value: str, what: str) -> str:
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise PathGuardError("E_BAD_ID", f"{what} {value!r} is not a safe identifier")
    return value


class OutputLayout:
    """``output/data/topic11-jetson-supplement-r2/<r2_id>/{pilot,frozen,verification,run}``.

    When ``simulated=True``, all writable directories are quarantined under
    ``<base>/<r2_id>/_simulated/{pilot,verification,run}`` and the production
    ``pilot``, ``verification`` and ``run`` trees are explicitly protected.
    """

    def __init__(self, project_root: Path | str, r2_id: str, *, base: Path | str | None = None,
                 guard: PathGuard | None = None, simulated: bool = False) -> None:
        validate_identifier(r2_id, "r2_id")
        self.project_root = Path(os.path.abspath(project_root))
        self.r2_id = r2_id
        self.simulated = bool(simulated)
        supplement = Path(base) if base is not None else self.project_root / "output" / "data" / R2_SUPPLEMENT_DIR
        self.base = Path(os.path.abspath(supplement))
        self.prod_root = Path(os.path.abspath(self.base / r2_id))
        if self.simulated:
            sim_root = self.prod_root / "_simulated"
            protected_prod = (
                self.prod_root / "pilot",
                self.prod_root / "verification",
                self.prod_root / "run",
            )
            self.guard = guard or PathGuard(self.project_root, [sim_root], extra_protected=protected_prod)
            self.root = self.guard.check(sim_root)
        else:
            self.guard = guard or PathGuard(self.project_root, [self.base])
            self.root = self.guard.check(self.prod_root)

    def pilot_dir(self, pilot_id: str) -> Path:
        return self.guard.check(self.root / "pilot" / validate_identifier(pilot_id, "pilot_id"))

    def pilot_root(self) -> Path:
        return self.guard.check(self.root / "pilot")

    def frozen_dir(self, plan_id: str) -> Path:
        valid_id = validate_identifier(plan_id, "plan_id")
        if self.simulated:
            # Frozen manifests are read-only inputs under the production frozen tree.
            return Path(os.path.abspath(self.prod_root / "frozen" / valid_id))
        return self.guard.check(self.root / "frozen" / valid_id)

    def verification_dir(self, verification_id: str) -> Path:
        return self.guard.check(self.root / "verification" / validate_identifier(verification_id, "verification_id"))

    def verification_root(self) -> Path:
        return self.guard.check(self.root / "verification")

    def run_dir(self, run_id: str, mode: str) -> Path:
        if mode not in MODES:
            raise PathGuardError("E_BAD_ID", f"unknown mode {mode!r}")
        return self.guard.check(self.root / "run" / validate_identifier(run_id, "run_id") / mode)

    def run_root(self) -> Path:
        return self.guard.check(self.root / "run")


# ---------------------------------------------------------------------------
# Atomic publication
# ---------------------------------------------------------------------------


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _safe_member(name: str) -> str:
    if (not isinstance(name, str) or not name or name.startswith("/") or "\\" in name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise PublishError("E_BAD_NAME", f"unsafe member name {name!r}")
    return name


def atomic_write_bytes(path: Path | str, data: bytes, *, guard: PathGuard | None = None) -> str:
    """tmp -> fsync -> same-volume ``os.replace``; returns the SHA-256 of ``data``."""
    target = guard.check(path) if guard else Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    _fsync_dir(target.parent)
    return sha256_bytes(data)


def atomic_write_json(path: Path | str, obj: Any, *, guard: PathGuard | None = None) -> str:
    return atomic_write_bytes(path, _pretty_bytes(obj), guard=guard)


def write_once_json(path: Path | str, obj: Any, *, guard: PathGuard | None = None) -> str:
    """Write a record that is never rewritten.  An identical re-write is a no-op."""
    target = guard.check(path) if guard else Path(path)
    data = _pretty_bytes(obj)
    if target.exists():
        if target.read_bytes() == data:
            return sha256_bytes(data)
        raise PublishError("E_RECORD_EXISTS", f"{target} already exists with different content; history is never rewritten")
    return atomic_write_bytes(target, data, guard=guard)


def append_jsonl_fsync(path: Path | str, record: Mapping[str, Any], *, guard: PathGuard | None = None) -> dict[str, Any]:
    """Append one canonical JSON line using ``O_APPEND`` + ``os.fsync`` (never overwrites history)."""
    target = guard.check(path) if guard else Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(record)
    line = (json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(str(target), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)
    _fsync_dir(target.parent)
    return payload


def _as_bytes(content: Any) -> bytes:
    if isinstance(content, bytes):
        return content
    if isinstance(content, str):
        return content.encode("utf-8")
    return _pretty_bytes(content)


def atomic_publish(directory: Path | str, files: Mapping[str, Any], *, marker: str = "publish",
                   guard: PathGuard | None = None, extra: Mapping[str, Any] | None = None,
                   overwrite: bool = False, reject_cloned_outputs: bool = True) -> dict[str, Any]:
    """Atomically publish ``files`` then write ``<marker>.done.json`` (digests of the files).

    The marker holds per-file SHA-256/size and provenance but never its own digest.
    Enforces extension/content format binding (rejecting JSON-in-CSV / JSON-in-JSONL)
    and optionally rejects distinct output filenames carrying identical byte payloads.
    Existing members are not replaced unless ``overwrite`` is true.
    """
    target = guard.check(directory) if guard else Path(directory)
    members = {_safe_member(name): _as_bytes(content) for name, content in files.items()}
    seen_digests: dict[str, str] = {}
    for name, data in sorted(members.items()):
        fmt_errors = ea.check_content_matches_extension(name, data)
        if fmt_errors:
            raise PublishError("E_FORMAT_MISMATCH", f"{name}: {'; '.join(fmt_errors)}")
        if reject_cloned_outputs and len(data) > 0:
            digest = sha256_bytes(data)
            prev = seen_digests.get(digest)
            if prev is not None and prev != name:
                raise PublishError(
                    "E_CLONED_OUTPUTS",
                    f"distinct output files {prev!r} and {name!r} share identical SHA-256 {digest}",
                )
            seen_digests[digest] = name
    marker_path = target / f"{marker}.done.json"
    if marker_path.exists() and not overwrite:
        raise PublishError("E_EXISTS", f"{marker_path} already published")
    if not overwrite:
        for name in members:
            if (target / name).exists():
                raise PublishError("E_EXISTS", f"{target / name} already exists")
    target.mkdir(parents=True, exist_ok=True)
    for name, data in members.items():
        atomic_write_bytes(target / name, data, guard=guard)
    record = {"schema": DONE_SCHEMA, "marker": marker,
              "files": {name: {"sha256": sha256_bytes(data), "size": len(data)} for name, data in sorted(members.items())},
              "pid": os.getpid(), "host": socket.gethostname(), "t_mono_ns": time.monotonic_ns(),
              "t_wall_utc": utc_text(), **dict(extra or {})}
    atomic_write_json(marker_path, record, guard=guard)
    return record


def verify_published(directory: Path | str, marker: str = "publish") -> list[str]:
    """Problems found when re-reading a published directory (empty list means intact)."""
    target = Path(directory)
    marker_path = target / f"{marker}.done.json"
    if not marker_path.is_file():
        return ["marker_missing"]
    try:
        record = json.loads(marker_path.read_text(encoding="utf-8"))
    except ValueError:
        return ["marker_corrupt"]
    problems = []
    for name, info in sorted(record.get("files", {}).items()):
        member = target / name
        if not member.is_file():
            problems.append(f"missing:{name}")
        elif sha256_file(member) != info.get("sha256") or member.stat().st_size != info.get("size"):
            problems.append(f"digest_mismatch:{name}")
    return problems


# ---------------------------------------------------------------------------
# Layered code digests
# ---------------------------------------------------------------------------

# Each pattern is ``(fnmatch-pattern, follow_import_closure)``; ``*`` crosses ``/``.
_LOCKS = [("uv.lock", False), ("pyproject.toml", False), (".python-version", False)]
PACK_DIR = "scripts/remote_workflow/jetson_pack"
CONFIG_DIR = f"{PACK_DIR}/configs"
ASSET_PLAN = f"{CONFIG_DIR}/asset-plan.csv"
DEFAULT_LAYER_SPECS: dict[str, list[tuple[str, bool]]] = {
    "numeric": [
        ("scripts/network_training/*.py", True),
        ("scripts/data_processing/*.py", True),
        (f"{PACK_DIR}/benchmark/__init__.py", True),
        (f"{PACK_DIR}/benchmark/export_wrappers.py", True),
        (f"{PACK_DIR}/benchmark/plan_b_verification.py", True),
        (f"{PACK_DIR}/benchmark/streaming_frontends.py", True),
        (f"{PACK_DIR}/verification/precision_audit.py", True),
        (f"{PACK_DIR}/benchmark/deploy_loader.py", True),
        (ASSET_PLAN, False),
        *_LOCKS,
    ],
    "measurement": [
        (f"{PACK_DIR}/benchmark/__init__.py", True),
        (f"{PACK_DIR}/benchmark/runner.py", True),
        (f"{PACK_DIR}/benchmark/pilot_executors.py", True),
        (f"{PACK_DIR}/benchmark/deploy_loader.py", True),
        (f"{PACK_DIR}/measurement/*.py", True),
        (f"{PACK_DIR}/dispatch/*.py", True),
        (f"{PACK_DIR}/verification/artifacts.py", True),
        (f"{PACK_DIR}/verification/observer.py", True),
        (f"{PACK_DIR}/verification/haiqin.py", True),
        (f"{PACK_DIR}/verification/task_record.py", False),
        ("scripts/remote_workflow/run.py", False),
        ("scripts/remote_workflow/remote.py", False),
        ("scripts/remote_workflow/pack_cli.py", False),
        ("scripts/remote_workflow/packs.py", False),
        *_LOCKS,
    ],
    # offline analysis: summaries, plots, reports
    "analysis": [
        (f"{PACK_DIR}/analysis/*.py", True),
        (f"{PACK_DIR}/verification/artifacts.py", True),
        (f"{PACK_DIR}/verification/observer.py", True),
        (f"{PACK_DIR}/verification/haiqin.py", True),
        (f"{PACK_DIR}/verification/task_record.py", False),
    ],
}
# Presentation-only analysis files: a change there only needs recomputation, not re-adjudication.
ANALYSIS_PRESENTATION_PATTERNS = (f"{PACK_DIR}/analysis/plots.py", f"{PACK_DIR}/analysis/review_plots.py")

# Files that may change without touching a layer.  Anything else that is not in a layer is
# "unclassified" and blocks by default.
DEFAULT_EXEMPT_PATTERNS = (
    "scripts/remote_workflow/tests/*", f"{PACK_DIR}/tests/*", f"{CONFIG_DIR}/*.json", "doc/*", "simulation/*",
    "README.md", "AGENTS.md", ".gitignore", ".gitattributes",
    "scripts/remote_workflow/presets/*", "scripts/remote_workflow/validation/*",
    "scripts/remote_workflow/visualization/*", "scripts/remote_workflow/worker.py",
    "scripts/remote_workflow/config.py", "scripts/remote_workflow/model_plan.py",
    "scripts/remote_workflow/run_identity.py", "scripts/remote_workflow/run_monitor.py",
    "scripts/remote_workflow/processes.py", "scripts/remote_workflow/render.py",
    "scripts/remote_workflow/metrics_contract.py", "scripts/remote_workflow/compare_results.py",
    "scripts/remote_workflow/local_grnn.py", "scripts/remote_workflow/paper_study*.py",
    "scripts/remote_workflow/academic_review_summary.py",
    "scripts/remote_workflow/topic0[2-9]_*.py", "scripts/remote_workflow/topic10_*.py",
    "scripts/run.sh", "scripts/__init__.py", "scripts/remote_workflow/__init__.py",
    "scripts/data_processing/matlab_reference/*", "scripts/network_training/*.md",
)

_STR_MODULE_RE = re.compile(r"^scripts(\.[A-Za-z_][A-Za-z0-9_]*)+$")


def enumerate_snapshot(project_root: Path | str) -> dict[str, str]:
    """Hash the dispatch inventory in a checkout, or actual files on a deployed host."""
    root = Path(project_root)
    try:
        paths = source_files(root, use_git=os.path.lexists(root / ".git"))
    except SnapshotSymlinkError as exc:
        raise FreezeError("E_SNAPSHOT_SYMLINK", str(exc)) from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise FreezeError("E_SNAPSHOT_INVENTORY", f"cannot list sources in {root}: {exc}") from exc
    return {p.as_posix(): sha256_file(root / p) for p in sorted(paths, key=Path.as_posix)}


def _module_to_file(module: str, files: Mapping[str, Any]) -> list[str]:
    """Files executed when importing ``module`` (package ``__init__`` chain plus the module itself)."""
    parts = module.split(".")
    found: list[str] = []
    for index in range(1, len(parts) + 1):
        stem = "/".join(parts[:index])
        for candidate in (f"{stem}/__init__.py", f"{stem}.py"):
            if candidate in files:
                found.append(candidate)
    return found


def _imports_of(source: str, rel: str) -> set[str]:
    """Absolute module names a Python file may import (static imports + literal ``import_module``)."""
    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        raise FreezeError("E_SYNTAX", f"cannot parse {rel} for the import closure: {exc}") from exc
    package = rel[:-3].split("/")
    if package[-1] == "__init__":
        package = package[:-1]
    else:
        package = package[:-1]
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)] if node.level > 1 else package
                base_name = ".".join(base + ([node.module] if node.module else []))
            else:
                base_name = node.module or ""
            if base_name:
                modules.add(base_name)
                modules.update(f"{base_name}.{alias.name}" for alias in node.names if alias.name != "*")
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name == "import_module" and node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str):
                modules.add(node.args[0].value)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and _STR_MODULE_RE.match(node.value):
            modules.add(node.value)
    return {m for m in modules if m.split(".")[0] == "scripts"}


def import_closure(roots: Iterable[str], project_root: Path | str, files: Mapping[str, Any]) -> set[str]:
    """Transitive in-repo ``scripts.*`` closure of ``roots`` (relative ``.py`` paths)."""
    root = Path(project_root)
    seen: set[str] = set()
    queue = [r for r in roots if r.endswith(".py")]
    while queue:
        rel = queue.pop()
        if rel in seen or rel not in files:
            continue
        seen.add(rel)
        for module in _imports_of((root / rel).read_text(encoding="utf-8"), rel):
            queue.extend(f for f in _module_to_file(module, files) if f not in seen)
    return seen


def _digest_of_files(mapping: Mapping[str, str]) -> str:
    return canonical_sha256(dict(sorted(mapping.items())))


def code_digest_layers(project_root: Path | str, *, layer_specs: Mapping[str, Sequence[tuple[str, bool]]] | None = None,
                       exempt_patterns: Sequence[str] | None = None,
                       snapshot: Mapping[str, str] | None = None) -> dict[str, Any]:
    """numeric / measurement / analysis digests plus the full-snapshot digest.

    Shared files appear in every layer that reaches them (transitive AST import closure).
    Files in the snapshot that belong to no layer and match no exemption are listed under
    ``unclassified``; ``classify_change`` blocks when one of them changes.
    """
    specs = layer_specs if layer_specs is not None else DEFAULT_LAYER_SPECS
    exempt = tuple(exempt_patterns) if exempt_patterns is not None else DEFAULT_EXEMPT_PATTERNS
    files = dict(snapshot) if snapshot is not None else enumerate_snapshot(project_root)
    membership: dict[str, set[str]] = {}
    layers: dict[str, Any] = {}
    for layer in CODE_LAYERS:
        direct: set[str] = set()
        closure_roots: set[str] = set()
        missing: list[str] = []
        for pattern, follow in specs.get(layer, []):
            matched = {rel for rel in files if fnmatch.fnmatchcase(rel, pattern)}
            if not matched:
                missing.append(pattern)
            direct |= matched
            if follow:
                closure_roots |= matched
        members = direct | import_closure(closure_roots, project_root, files)
        for rel in members:
            membership.setdefault(rel, set()).add(layer)
        layer_files = {rel: files[rel] for rel in sorted(members)}
        layers[layer] = {"files": layer_files, "digest": _digest_of_files(layer_files),
                         "unmatched_patterns": sorted(missing)}
    unclassified = {rel: sha for rel, sha in files.items()
                    if rel not in membership and not any(fnmatch.fnmatchcase(rel, p) for p in exempt)}
    return {"layers": layers, "membership": {rel: sorted(v) for rel, v in sorted(membership.items())},
            "snapshot": {"digest": _digest_of_files(files), "file_count": len(files), "files": files},
            "unclassified": unclassified, "exempt_patterns": list(exempt)}


def layer_digests(digests: Mapping[str, Any]) -> dict[str, str]:
    """Compact code view: the ``CODE_IDENTITY`` digests plus ``snapshot`` for traceability."""
    view = {layer: digests["layers"][layer]["digest"] for layer in CODE_LAYERS}
    view["unclassified"] = _digest_of_files(digests["unclassified"])
    view["snapshot"] = digests["snapshot"]["digest"]
    return view


def same_digest(category: str, left: Any, right: Any) -> bool:
    """Compare one digest category. ``code.snapshot`` also covers docs, so it is recorded but never compared."""
    if category != "code":
        return left == right
    return (isinstance(left, Mapping) and isinstance(right, Mapping)
            and all(left.get(k) is not None and left.get(k) == right.get(k) for k in CODE_IDENTITY))


# Redo sets follow plan section 5.3.
_REDO_ALL = ("V1", "V2", "V3", "V4", "V5", "V6", "V7")
_REDO_MEASUREMENT = ("V1", "V5", "V6", "V7")


def classify_change(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    """Compare two ``code_digest_layers`` results and return what must be re-verified (plan 5.3).

    Unclassified changes (a changed file in no layer and no exemption) are blocking.
    """
    old_files, new_files = old["snapshot"]["files"], new["snapshot"]["files"]
    changed = sorted(rel for rel in set(old_files) | set(new_files) if old_files.get(rel) != new_files.get(rel))
    membership = {rel: set(v) for rel, v in old["membership"].items()}
    for rel, layers in new["membership"].items():
        membership.setdefault(rel, set()).update(layers)
    exempt = tuple(new.get("exempt_patterns") or DEFAULT_EXEMPT_PATTERNS)
    changed_layers: dict[str, list[str]] = {layer: [] for layer in CODE_LAYERS}
    unclassified: list[str] = []
    exempt_changed: list[str] = []
    for rel in changed:
        layers = membership.get(rel)
        if layers:
            for layer in layers:
                changed_layers[layer].append(rel)
        elif any(fnmatch.fnmatchcase(rel, p) for p in exempt):
            exempt_changed.append(rel)
        else:
            unclassified.append(rel)
    redo: set[str] = set()
    actions: list[str] = []
    if changed_layers["numeric"]:
        redo.update(_REDO_ALL)
        actions += ["refreeze", "revoke_existing_credentials"]
    if changed_layers["measurement"]:
        redo.update(_REDO_MEASUREMENT)
        actions += ["recalibrate", "revoke_existing_credentials"]
    if changed_layers["analysis"]:
        actions.append("reissue_affected_credentials")
        if all(any(fnmatch.fnmatchcase(rel, p) for p in ANALYSIS_PRESENTATION_PATTERNS)
               for rel in changed_layers["analysis"]):
            actions.append("recompute_figures_and_engineering_checks")
        else:
            redo.add("V7")
            actions.append("recompute_and_readjudicate")
    if unclassified:
        actions.append("block_unclassified_change")
    return {"changed": changed, "changed_layers": {k: v for k, v in changed_layers.items() if v},
            "exempt_changed": exempt_changed, "unclassified": unclassified,
            "blocking": bool(unclassified), "redo": sorted(redo), "actions": sorted(set(actions)),
            "credentials_valid": not unclassified and not any(changed_layers.values())}


# ---------------------------------------------------------------------------
# Freeze manifest
# ---------------------------------------------------------------------------


def _file_records(files: Mapping[str, Path | str]) -> dict[str, dict[str, Any]]:
    records = {}
    for name, path in sorted(files.items()):
        p = Path(path)
        if not p.is_file():
            raise FreezeError("E_FREEZE_MISSING_FILE", f"{name}: {p} is not a file")
        records[name] = {"path": str(p), "sha256": sha256_file(p), "size": p.stat().st_size}
    return records


def _check_b_preparation(root, plan, frozen):
    """Re-open native validation outputs; summaries alone cannot attest a preparation."""
    # Native reports include nested train/predict phases as well as the public
    # validation phases. Pin this scope independently of the active model catalogue.
    quick = {"snapshot_integrity", "environment", "python_quick", "data_numerical",
             "source_unchanged_after_validation"}
    smoke = quick | {"original_data_identity", "data_generation", "dataset_contract",
                     "checkpoint_resume", "visualization"}
    for method, prefix in (("RBD", ""), ("SCM", "scm_")):
        smoke.update(f"{action}_{method}_{prefix}complex_cnn_range"
                     for action in ("evaluate", "train", "predict"))
        smoke.update({f"evaluate_{method}_{method.lower()}_grnn_range",
                      f"grnn_{method}_build", f"grnn_{method}_predict"})
    reuse = r"Reusing hash-verified datasets: RBD from [A-Za-z0-9_.+-]+, SCM from [A-Za-z0-9_.+-]+"

    def native_hash(value):
        return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())

    def require(ok, message):
        if not ok:
            raise FreezeError("E_FREEZE_PREPARATION", message)

    root = Path(root).resolve()
    gates = frozen["preparation_validations"]
    require(len(gates) == 2 and {g["suite"] for g in gates} == {"quick", "smoke"}
            and len({g["validation_id"] for g in gates}) == 2, "need distinct quick and smoke")
    frozen_files = frozen["code_digest_layers"]["snapshot"]["files"]
    require(frozen["plan_id"] == plan["plan_id"] and frozen["r2_id"] == plan["r2_id"]
            and frozen["expected_keys"] == {"15W": {"count": 12, "sha256": keys_digest(order_keys(plan, "15W"))}},
            "wrong frozen identity or ordered keys")
    for name, files in plan_b_groups(plan).items():
        require(frozen["input_signatures" if name == "inputs" else name] == files
                and frozen["digests"][name] == canonical_sha256(files), f"wrong {name} bindings")
    ref = frozen["plan_files"]["plan"]
    rel = Path(ref["path"]).resolve().relative_to(root).as_posix()
    require(frozen_files.get(rel) == ref["sha256"] == sha256_file(root / rel)
            and load_plan(root / rel) == plan, "selected plan absent from preparation snapshot")
    # Rebuild layer membership from the preparation inventory. Presentation files
    # may have changed after preparation; the current executable code may not.
    prepared = layer_digests(code_digest_layers(root, snapshot=frozen_files))
    require(frozen["digests"]["code"] == prepared == layer_digests(frozen["code_digest_layers"])
            and same_digest("code", prepared, layer_digests(code_digest_layers(root))), "code identity mismatch")
    for gate in gates:
        run, suite = gate["validation_id"], gate["suite"]
        require(isinstance(run, str) and _ID_RE.fullmatch(run), "invalid validation ID")
        folder = root / "output/data" / run
        report, manifest = (folder / "report.json", folder / "manifest.json")
        for path in (report, manifest):
            require(path.is_file() and path.resolve() == path, f"missing or redirected {path}")
        report, manifest = (json.loads(p.read_bytes(), object_pairs_hook=_unique_object) for p in (report, manifest))
        for doc in (report, manifest):
            require((doc["run_id"], doc["suite"], doc["pack"]) == (run, suite, "base_pack"),
                    f"wrong native validation identity {run}")
        checks = report["checks"]
        phases = quick if suite == "quick" else smoke
        require(report["status"] == gate["status"] == "PASS" and type(report["exit_code"]) is int
                and report["exit_code"] == 0 and report["not_run"] == []
                and report["purpose"] == "engineering_validation"
                and len(checks) == len(phases) and {c["name"] for c in checks} == phases
                and all((c["status"] == "SKIP" and re.fullmatch(reuse, c["detail"]))
                        if c["name"] == "data_generation" else c["status"] == "PASS"
                        for c in checks), f"incomplete or failing native report {run}")
        records = manifest["files"]
        source = native_hash(records)
        # Same executable subset as the native study_code_sha256.
        code = native_hash({"files": [r for r in records
                            if (r["path"].startswith("scripts/") and r["path"].endswith(".py"))
                            or r["path"] in {"uv.lock", "pyproject.toml", ".python-version"}]})
        require(source == manifest["source_sha256"] == report["source_sha256"] == gate["source_sha256"]
                == gates[0]["source_sha256"] and code == gate["code_sha256"]
                and report["uv_lock_sha256"] == frozen_files["uv.lock"]
                and len(records) == len(frozen_files)
                and {r["path"]: r["sha256"] for r in records} == frozen_files,
                f"wrong gate source, code or inputs {run}")


def check_b_preparation(root, plan, frozen):
    if plan.get("branch") == PLAN_B:
        try:
            _check_b_preparation(root, plan, frozen)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise FreezeError("E_FREEZE_PREPARATION", f"bad preparation evidence: {exc}") from exc


def build_freeze_manifest(*, project_root: Path | str, plan: Mapping[str, Any],
                          plan_files: Mapping[str, Path | str], parameter_files: Mapping[str, Path | str],
                          input_signatures: Mapping[str, Any], weights: Mapping[str, Any],
                          references: Mapping[str, Any], engines: Mapping[str, Any],
                          environment: Mapping[str, Any], preparation_validations: Sequence[Mapping[str, Any]],
                          asset_plan_path: Path | str | None = None,
                          snapshot: Mapping[str, str] | None = None,
                          layer_specs: Mapping[str, Sequence[tuple[str, bool]]] | None = None,
                          exempt_patterns: Sequence[str] | None = None) -> dict[str, Any]:
    """Assemble ``freeze_manifest.json`` (never contains its own digest).

    Automatically binds ``scripts/remote_workflow/jetson_pack/configs/asset-plan.csv`` (when present under ``project_root``
    or passed explicitly via ``asset_plan_path``) into ``plan_files`` and the ``assets`` /
    ``params`` digests so edits to the asset table are never invisible to freeze.
    """
    validate_plan(dict(plan))
    for section in ("device", "runtime"):
        if not isinstance(environment.get(section), dict) or not environment[section]:
            raise FreezeError("E_FREEZE_ENVIRONMENT", f"environment.{section} fingerprint is required")
    if len(preparation_validations) != 2:
        raise FreezeError("E_FREEZE_PREPARATION", "exactly two preparation validations (quick, smoke) are required")
    suites = [p.get("suite") for p in preparation_validations]
    if sorted(suites) != ["quick", "smoke"]:
        raise FreezeError("E_FREEZE_PREPARATION", f"preparation suites must be quick and smoke, got {suites}")
    ids = [p.get("validation_id") for p in preparation_validations]
    if not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != 2:
        raise FreezeError("E_FREEZE_PREPARATION", "preparation validation ids must be two distinct non-empty strings")
    for item in preparation_validations:
        if item.get("status") != "PASS":
            raise FreezeError("E_FREEZE_PREPARATION", f"preparation {item.get('suite')} did not PASS")
    for field in ("source_sha256", "code_sha256"):
        if len({p.get(field) for p in preparation_validations}) != 1 or not all(
                isinstance(p.get(field), str) and _SHA_RE.match(p[field]) for p in preparation_validations):
            raise FreezeError("E_FREEZE_PREPARATION", f"preparation validations disagree on or lack {field}")
    code = code_digest_layers(project_root, layer_specs=layer_specs, exempt_patterns=exempt_patterns,
                              snapshot=snapshot)
    effective_plan_files: dict[str, Path | str] = dict(plan_files)
    if asset_plan_path is not None:
        effective_plan_files["asset_plan"] = Path(asset_plan_path)
    else:
        default_asset_csv = Path(project_root) / ASSET_PLAN
        if default_asset_csv.is_file() and "asset_plan" not in effective_plan_files:
            resolved_default = default_asset_csv.resolve()
            already_listed = any(
                Path(p).is_file() and Path(p).resolve() == resolved_default
                for p in effective_plan_files.values()
            )
            if not already_listed:
                effective_plan_files["asset_plan"] = default_asset_csv
    plan_records, parameter_records = _file_records(effective_plan_files), _file_records(parameter_files)
    plan_digest = canonical_sha256({
        "plan_id": plan["plan_id"],
        "plan_files": {k: v["sha256"] for k, v in plan_records.items()},
    })
    params_digest = canonical_sha256({"plan": {k: v["sha256"] for k, v in plan_records.items()},
                                      "parameters": {k: v["sha256"] for k, v in parameter_records.items()}})
    asset_csv_sha = plan_records["asset_plan"]["sha256"] if "asset_plan" in plan_records else None
    assets_digest = canonical_sha256({
        "plan_assets": list(plan["assets"]),
        "asset_plan_csv": asset_csv_sha,
        "inputs": dict(input_signatures),
    })
    engines_digest = canonical_sha256(dict(engines))
    frozen = {
        "schema": FREEZE_SCHEMA, "kind": "verification", "r2_id": plan["r2_id"], "plan_id": plan["plan_id"],
        "plan_kind": plan["kind"], "modes": list(plan["modes"]),
        "plan_files": plan_records, "parameter_files": parameter_records,
        "code_digest_layers": code,
        "input_signatures": dict(input_signatures), "weights": dict(weights), "references": dict(references),
        "engines": dict(engines), "environment": dict(environment),
        "preparation_validations": [dict(p) for p in preparation_validations],
        "digests": {
            "code": layer_digests(code),
            "plan": plan_digest,
            "params": params_digest,
            "assets": assets_digest,
            "inputs": canonical_sha256(dict(input_signatures)),
            "weights": canonical_sha256(dict(weights)),
            "references": canonical_sha256(dict(references)),
            "engine": engines_digest,
            "engines": engines_digest,
            "device": canonical_sha256(environment["device"]),
            "runtime": canonical_sha256(environment["runtime"]),
        },
        "expected_keys": {m: {"count": len(expand_keys(dict(plan), m)), "sha256": keys_digest(expand_keys(dict(plan), m))}
                          for m in plan["modes"]},
    }
    check_b_preparation(project_root, plan, frozen)
    return frozen


def freeze_for_mode(manifest: Mapping[str, Any], mode: str) -> dict[str, Any]:
    """Select the board fingerprint for this power mode, preserving the sealed file's hash."""
    environment = manifest.get("environment", {})
    digests = dict(manifest["digests"])
    for category in ("device", "runtime"):
        source = environment.get(category, {})
        if not isinstance(source, Mapping) or "by_mode" not in source:
            continue
        by_mode = source["by_mode"]
        if (not isinstance(by_mode, Mapping) or set(by_mode) != set(manifest["modes"])
                or not isinstance(by_mode.get(mode), Mapping) or not by_mode.get(mode)):
            raise FreezeError("E_FREEZE_ENVIRONMENT", f"invalid {category}.by_mode for {mode}")
        digests[category] = canonical_sha256(by_mode[mode])
    return {**manifest, "digests": digests}


def compute_local_digests(
    *,
    project_root: Path | str,
    plan: Mapping[str, Any],
    plan_path: Path | str,
    freeze_manifest: Mapping[str, Any],
    observed_board_digests: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Recompute live local digests (``code``, ``plan``, ``params``, ``assets``) from disk.

    Includes ONLY keys actually observed and non-None in ``observed_board_digests``.
    NEVER silently backfills board-side categories (``inputs``, ``weights``,
    ``references``, ``engines``, ``device``, ``runtime``) from ``freeze_manifest``.
    """
    current_code = code_digest_layers(project_root)
    frozen_plan_files = dict(freeze_manifest.get("plan_files", {}))
    live_plan_shas: dict[str, str] = {}
    for name, info in sorted(frozen_plan_files.items()):
        p = Path(plan_path) if name == "plan" else Path(info["path"])
        if not p.is_file():
            raise CredentialError("E_DIGEST_MISMATCH", f"frozen plan_file {name!r} missing on disk: {p}")
        live_plan_shas[name] = sha256_file(p)
    default_asset_csv = Path(project_root) / ASSET_PLAN
    if "asset_plan" in live_plan_shas:
        asset_csv_sha: str | None = live_plan_shas["asset_plan"]
    elif default_asset_csv.is_file():
        asset_csv_sha = sha256_file(default_asset_csv)
    else:
        asset_csv_sha = None
    live_param_shas: dict[str, str] = {}
    for name, info in sorted(freeze_manifest.get("parameter_files", {}).items()):
        p = Path(info["path"])
        if not p.is_file():
            raise CredentialError("E_DIGEST_MISMATCH", f"frozen parameter_file {name!r} missing on disk: {p}")
        live_param_shas[name] = sha256_file(p)

    plan_digest = canonical_sha256({"plan_id": plan["plan_id"], "plan_files": live_plan_shas})
    params_digest = canonical_sha256({"plan": live_plan_shas, "parameters": live_param_shas})
    assets_digest = canonical_sha256({
        "plan_assets": list(plan["assets"]),
        "asset_plan_csv": asset_csv_sha,
        "inputs": dict(freeze_manifest.get("input_signatures", {})),
    })
    result: dict[str, Any] = {
        "code": layer_digests(current_code),
        "plan": plan_digest,
        "params": params_digest,
        "assets": assets_digest,
    }
    if isinstance(observed_board_digests, Mapping):
        for cat in ("inputs", "weights", "references", "device", "runtime"):
            val = observed_board_digests.get(cat)
            if val is not None:
                result[cat] = val
        eng_val = _get_digest_category(observed_board_digests, "engines")
        if eng_val is not None:
            result["engine"] = eng_val
            result["engines"] = eng_val
    return result


def merge_verified_digests(
    local_digests: Mapping[str, Any],
    observed_board_digests: Mapping[str, Any],
    *,
    required_board_categories: Sequence[str] = DEFAULT_REQUIRED_BOARD_DIGEST_CATEGORIES,
) -> dict[str, Any]:
    """Merge local and board-observed digests, failing closed if ANY required board digest is missing."""
    if not isinstance(local_digests, Mapping):
        raise CredentialError("E_DIGEST_MISMATCH", "local_digests must be a mapping")
    if not isinstance(observed_board_digests, Mapping):
        raise CredentialError(
            "E_BOARD_DIGEST_MISSING",
            "observed_board_digests must be a non-empty mapping",
        )
    merged = dict(local_digests)
    missing: list[str] = []
    for category in required_board_categories:
        val = _get_digest_category(observed_board_digests, category)
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(category)
            continue
        if category == "engines":
            merged["engine"] = val
            merged["engines"] = val
        else:
            merged[category] = val
    if missing:
        raise CredentialError(
            "E_BOARD_DIGEST_MISSING",
            f"observed_board_digests missing required board categories: {missing}",
        )
    return merged


def freeze(*, out_dir: Path | str, guard: PathGuard | None = None, **kwargs: Any) -> tuple[Path, dict[str, Any], str]:
    """Write ``freeze_manifest.json`` once; returns ``(path, manifest, file_sha256)``."""
    manifest = build_freeze_manifest(**kwargs)
    path = Path(out_dir) / "freeze_manifest.json"
    digest = write_once_json(path, manifest, guard=guard)
    return path, manifest, digest


def load_freeze_manifest(path: Path | str) -> tuple[dict[str, Any], str]:
    raw = Path(path).read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    if manifest.get("schema") != FREEZE_SCHEMA:
        raise FreezeError("E_FREEZE_SCHEMA", f"{path}: not a {FREEZE_SCHEMA} manifest")
    if "manifest_sha256" in manifest:
        raise FreezeError("E_FREEZE_SELF_DIGEST", "the freeze manifest must not contain its own digest")
    return manifest, sha256_bytes(raw)


# ---------------------------------------------------------------------------
# Verification credential
# ---------------------------------------------------------------------------

_EVIDENCE_REF_SPEC = _v_obj(
    required={
        "relpath": _v_str,
        "size_bytes": _v_int(1),
        "sha256": _v_sha,
        "step": _v_enum(*VERIFICATION_STEPS),
        "raw_artifact": _v_bool,
    },
    optional={"content_kind": _v_str, "source": _v_str},
)

_CRED_SPEC = _v_obj(
    required={
        "schema": _v_enum(CREDENTIAL_SCHEMA), "kind": _v_enum("verification"),
        "r2_id": _v_id, "verification_id": _v_id, "profile": _v_enum(*PROFILES),
        "execution_env": _v_enum(*EXECUTION_ENVS), "simulated": _v_bool, "authorizes_real_device": _v_bool,
        "plan_id": _v_sha, "plan_kind": _v_enum(*PLAN_KINDS), "mode": _v_enum(*MODES),
        "status": _v_enum("PASS", "FAIL", "PILOT"),
        "allowed_keys": _v_list(_v_list(_v_any, min_len=5)),
        "allowed_keys_sha256": _v_sha,
        "dependencies": _v_list(_v_obj(
            {"dep_id": _v_id, "method": _v_enum(*DEPENDENCY_METHODS), "status": _v_enum("PASS", "FAIL"),
             "evidence": _v_list(_v_obj({"path": _v_str, "sha256": _v_sha}))},
            {"rationale": _v_str})),
        "preparation_verification_ids": _v_list(_v_str, min_len=2),
        "digests": _v_obj(
            {"code": _v_map(_v_sha, min_len=5)},
            {
                "plan": _v_opt(_v_sha),
                "params": _v_opt(_v_sha),
                "assets": _v_opt(_v_sha),
                "inputs": _v_opt(_v_sha),
                "weights": _v_opt(_v_sha),
                "references": _v_opt(_v_sha),
                "engine": _v_opt(_v_sha),
                "engines": _v_opt(_v_sha),
                "device": _v_opt(_v_sha),
                "runtime": _v_opt(_v_sha),
            },
        ),
        "freeze_manifest_sha256": _v_sha,
        "checks": _v_map(_v_obj({"status": _v_enum("PASS", "FAIL", "NOT_RUN"),
                                 "evidence": _v_list(_v_obj({"path": _v_str, "sha256": _v_sha}))},
                                {"detail": _v_any}), min_len=1),
        "evidence_refs": _v_list(_EVIDENCE_REF_SPEC),
        "scope_status": _v_enum(*VERDICTS),
        "original_scheme": _v_any,
        "author_exceptions": _v_list(_v_any),
        "errors": _v_list(_v_any),
        "issued_utc": _v_str, "expires_utc": _v_str,
        "host": _v_str, "pid": _v_int(0), "t_mono_ns": _v_int(0),
        "credential_sha256": _v_sha,
    })

CANONICAL_EXCEPTION_FIELDS = (
    "exception_id", "decided_date", "asset_ids", "backends", "reference_sha256",
    "original_failure", "rationale", "scope", "authored_by", "origin",
)
LEGACY_EXCEPTION_FIELDS = (
    "exception_id", "date", "asset", "reference_sha256", "original_failure_value",
    "reason", "scope", "approved_by", "origin",
)
EXCEPTION_FIELDS = LEGACY_EXCEPTION_FIELDS
_ALL_EXCEPTION_FIELDS = frozenset(CANONICAL_EXCEPTION_FIELDS) | frozenset(LEGACY_EXCEPTION_FIELDS)


def _is_automated_identity(value: str) -> bool:
    low = value.strip().lower()
    if low in AUTOMATED_ORIGINS:
        return True
    return any(low.startswith(prefix) for prefix in ("auto_", "script_", "bot_", "agent_"))


def validate_exception(item: Any, *, where: str = "author_exception") -> dict[str, Any]:
    """Validate one author exception (supports both canonical ``AuthorException`` and legacy aliases).

    Strictly rejects automated/script origins, wildcard targets, and unknown fields.
    """
    if not isinstance(item, dict):
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: expected an object")
    if item.get("auto_generated") or item.get("generated_by_script"):
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: exception marked as script-generated")
    unknown = sorted(set(item) - _ALL_EXCEPTION_FIELDS)
    if unknown:
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: unknown field(s) {unknown}")

    exc_id = item.get("exception_id")
    if not isinstance(exc_id, str) or not exc_id.strip():
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: missing non-empty exception_id")

    origin = item.get("origin")
    if not isinstance(origin, str) or origin not in ("author_manual", "author"):
        raise CredentialError(
            "E_EXCEPTION_INVALID",
            f"{where}: origin must be 'author_manual' or 'author'; scripts must not generate exceptions",
        )

    # Date (canonical decided_date or legacy date)
    has_decided = "decided_date" in item
    has_legacy_date = "date" in item
    if has_decided and has_legacy_date and item["decided_date"] != item["date"]:
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: conflicting decided_date and date")
    raw_date = item.get("decided_date") if has_decided else item.get("date")
    if not isinstance(raw_date, str) or not _DATE_RE.match(raw_date):
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: decided_date/date must be YYYY-MM-DD")
    try:
        date.fromisoformat(raw_date)
    except ValueError as exc:
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: invalid calendar date {raw_date!r}") from exc

    # Assets (canonical asset_ids or legacy asset)
    is_canonical = any(k in item for k in ("decided_date", "asset_ids", "original_failure", "rationale", "authored_by"))
    if "asset_ids" in item:
        assets_val = item["asset_ids"]
        if (not isinstance(assets_val, list) or not assets_val
                or not all(isinstance(a, str) and a.strip() and a.strip() != "*" for a in assets_val)):
            raise CredentialError("E_EXCEPTION_INVALID", f"{where}: asset_ids must be a non-empty list without '*'")
    elif "asset" in item:
        asset_val = item["asset"]
        if isinstance(asset_val, str):
            if not asset_val.strip() or asset_val.strip() == "*":
                raise CredentialError("E_EXCEPTION_INVALID", f"{where}: asset must be a non-empty non-wildcard string")
        elif isinstance(asset_val, list):
            if not asset_val or not all(isinstance(a, str) and a.strip() and a.strip() != "*" for a in asset_val):
                raise CredentialError("E_EXCEPTION_INVALID", f"{where}: asset list invalid")
        else:
            raise CredentialError("E_EXCEPTION_INVALID", f"{where}: missing valid asset/asset_ids")
    else:
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: missing asset_ids/asset")

    # Backends (required in canonical form; validated whenever present)
    if "backends" in item:
        backends_val = item["backends"]
        if (not isinstance(backends_val, list) or not backends_val
                or not all(isinstance(b, str) and b.strip() and b.strip() != "*" for b in backends_val)):
            raise CredentialError("E_EXCEPTION_INVALID", f"{where}: backends must be a non-empty list without '*'")
    elif is_canonical:
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: canonical AuthorException requires backends")

    # Reference SHA-256
    ref_sha = item.get("reference_sha256")
    if not isinstance(ref_sha, str) or not _SHA_RE.match(ref_sha):
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: reference_sha256 must be a lowercase 64-hex SHA-256")

    # Original failure
    has_of = "original_failure" in item
    has_ofv = "original_failure_value" in item
    if not has_of and not has_ofv:
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: missing original_failure/original_failure_value")
    orig = item["original_failure"] if has_of else item["original_failure_value"]
    if orig is None or orig == "" or orig == [] or orig == {} or type(orig) is bool:
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: original_failure must be non-empty")
    if isinstance(orig, dict):
        for k, v in orig.items():
            if not isinstance(k, str) or not k.strip():
                raise CredentialError("E_EXCEPTION_INVALID", f"{where}: original_failure key must be non-empty string")
            if isinstance(v, (int, float)) and type(v) is not bool:
                if not math.isfinite(float(v)):
                    raise CredentialError("E_EXCEPTION_INVALID", f"{where}: original_failure[{k!r}] not finite")
            elif isinstance(v, str):
                if not v.strip():
                    raise CredentialError("E_EXCEPTION_INVALID", f"{where}: original_failure[{k!r}] empty")
            else:
                raise CredentialError("E_EXCEPTION_INVALID", f"{where}: original_failure[{k!r}] invalid value")
    elif isinstance(orig, (int, float)):
        if not math.isfinite(float(orig)):
            raise CredentialError("E_EXCEPTION_INVALID", f"{where}: original_failure must be finite")
    elif not isinstance(orig, str):
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: original_failure has invalid type")

    # Rationale / reason
    rationale = item.get("rationale") if "rationale" in item else item.get("reason")
    if not isinstance(rationale, str) or not rationale.strip():
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: missing non-empty rationale/reason")

    # Scope
    scope = item.get("scope")
    if isinstance(scope, str):
        if not scope.strip():
            raise CredentialError("E_EXCEPTION_INVALID", f"{where}: scope must be non-empty")
    elif isinstance(scope, list):
        if not scope or not all(isinstance(s, str) and s.strip() for s in scope):
            raise CredentialError("E_EXCEPTION_INVALID", f"{where}: scope list must contain non-empty strings")
    else:
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: missing valid scope")

    # Authored_by / approved_by
    author = item.get("authored_by") if "authored_by" in item else item.get("approved_by")
    if not isinstance(author, str) or not author.strip():
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: missing non-empty authored_by/approved_by")
    if _is_automated_identity(author):
        raise CredentialError("E_EXCEPTION_INVALID", f"{where}: automated author identity {author!r} is forbidden")

    return dict(item)


def validate_author_exceptions(exceptions: Sequence[Any]) -> list[dict[str, Any]]:
    """Exceptions must be author-supplied objects with every required field (never generated)."""
    return [validate_exception(item, where=f"author_exceptions[{index}]") for index, item in enumerate(exceptions)]


def _resolve_execution_flags(
    *,
    profile: str,
    plan_kind: str,
    execution_env: str,
    simulated: bool,
    status: str = "PASS",
) -> tuple[str, bool, bool]:
    """Enforce simulation/pilot/formal isolation invariants; returns ``(execution_env, simulated, authorizes_real_device)``."""
    is_sim = bool(simulated) or execution_env == "simulation"
    is_pilot = profile == "pilot" or plan_kind == "pilot" or execution_env == "pilot"
    if is_sim:
        return "simulation", True, False
    if is_pilot:
        return "pilot", False, False
    if execution_env not in EXECUTION_ENVS:
        raise CredentialError("E_CRED_SCHEMA", f"execution_env must be one of {EXECUTION_ENVS}")
    authorizes = execution_env == "formal" and profile == "full" and plan_kind == "formal" and status == "PASS"
    return execution_env, False, authorizes


_STUB_TRIVIAL_KEYS = frozenset({
    "status", "step", "name", "ok", "passed", "pass", "verdict", "result",
    "note", "notes", "message", "msg", "comment", "comments", "reason",
    "description", "summary", "info", "dummy", "placeholder", "stub",
    "kind", "r2_id", "plan_id", "verification_id", "host", "pid",
    "t_mono_ns", "t_wall_utc", "utc", "timestamp", "created_at", "mode",
    "schema", "execution_env", "simulated", "detail",
})
_STUB_BARE_WORDS = frozenset({
    "", "pass", "passed", "ok", "true", "yes", "stub", "dummy", "placeholder", "n/a", "none",
})


def _has_substantive_payload(value: Any, *, depth: int = 0) -> bool:
    if depth > 6:
        return False
    if type(value) in (int, float) and math.isfinite(float(value)):
        return True
    if type(value) is bool:
        return depth >= 2
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in _STUB_BARE_WORDS:
            return False
        if _SHA_RE.match(stripped):
            return True
        return len(stripped) >= 16 or depth >= 2
    if isinstance(value, list):
        return any(_has_substantive_payload(item, depth=depth + 1) for item in value)
    if isinstance(value, dict):
        for k, v in value.items():
            if str(k) in _STUB_TRIVIAL_KEYS:
                if str(k) == "detail" and isinstance(v, dict) and _has_substantive_payload(v, depth=depth):
                    return True
                continue
            if _has_substantive_payload(v, depth=depth + 1):
                return True
        return False
    return False


def _is_bare_pass_stub(path: Path) -> bool:
    """Detect forged bare ``{"status":"PASS"}`` / dummy-key stub / empty evidence files."""
    try:
        raw = path.read_bytes()
    except OSError:
        return True
    if not raw.strip():
        return True
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return False  # binary raw artifact (e.g. npy/engine metadata) is non-empty
    if text.upper() in {"PASS", "OK", "TRUE", "{}"}:
        return True
    try:
        parsed = json.loads(text)
    except ValueError:
        return False  # non-JSON text log/csv with non-trivial content
    if isinstance(parsed, dict):
        if not parsed:
            return True
        return not _has_substantive_payload(parsed)
    return False


def _get_digest_category(digests: Mapping[str, Any], category: str) -> Any:
    if category == "engines":
        if "engines" in digests and "engine" in digests and digests["engines"] != digests["engine"]:
            raise CredentialError("E_DIGEST_MISMATCH", "conflicting 'engine' and 'engines' digests")
        return digests.get("engines") if digests.get("engines") is not None else digests.get("engine")
    return digests.get(category)


def credential_digest(credential: Mapping[str, Any]) -> str:
    return canonical_sha256({k: v for k, v in credential.items() if k != "credential_sha256"})


def build_credential(*, profile: str, plan: Mapping[str, Any], mode: str, verification_id: str,
                     freeze_manifest: Mapping[str, Any], freeze_manifest_sha256: str,
                     digests: Mapping[str, Any], dependencies: Sequence[Mapping[str, Any]],
                     checks: Mapping[str, Mapping[str, Any]], scope_status: str,
                     author_exceptions: Sequence[Mapping[str, Any]] = (), errors: Sequence[Any] = (),
                     original_scheme: Any = None, now: datetime | None = None,
                     ttl_s: int | None = None,
                     execution_env: str = "formal",
                     simulated: bool = False,
                     evidence_refs: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Assemble a credential and compute its verdict.  Failure is recorded, never raised away."""
    if profile not in PROFILES:
        raise CredentialError("E_CRED_SCHEMA", f"profile must be one of {PROFILES}")
    moment = now or utc_now()
    keys = [list(k) for k in expand_keys(dict(plan), mode)]
    exceptions = validate_author_exceptions(list(author_exceptions))
    validated_refs: list[dict[str, Any]] = []
    for idx, ref in enumerate(evidence_refs):
        try:
            _EVIDENCE_REF_SPEC(dict(ref), f"evidence_refs[{idx}]")
        except PlanError as exc:
            raise CredentialError("E_EVIDENCE", exc.message) from exc
        validated_refs.append(dict(ref))
    checks_ok = all(checks.get(step, {}).get("status") == "PASS" for step in VERIFICATION_STEPS)
    deps_ok = not evaluate_dependencies(plan, dependencies)
    all_ok = checks_ok and deps_ok and scope_status == "PASS" and not errors
    if profile == "pilot":
        status = "PILOT" if all_ok else "FAIL"
    else:
        status = "PASS" if all_ok and plan["kind"] == "formal" else "FAIL"
    eff_env, eff_sim, authorizes = _resolve_execution_flags(
        profile=profile, plan_kind=plan["kind"], execution_env=execution_env, simulated=simulated, status=status,
    )
    ttl = ttl_s if ttl_s is not None else plan["budget"]["credential_ttl_s"]
    digests_copy = dict(digests)
    if "engine" in digests_copy and "engines" not in digests_copy:
        digests_copy["engines"] = digests_copy["engine"]
    elif "engines" in digests_copy and "engine" not in digests_copy:
        digests_copy["engine"] = digests_copy["engines"]
    credential: dict[str, Any] = {
        "schema": CREDENTIAL_SCHEMA, "kind": "verification", "r2_id": plan["r2_id"],
        "verification_id": verification_id, "profile": profile,
        "execution_env": eff_env, "simulated": eff_sim, "authorizes_real_device": authorizes,
        "plan_id": plan["plan_id"],
        "plan_kind": plan["kind"], "mode": mode, "status": status,
        "allowed_keys": keys, "allowed_keys_sha256": keys_digest(keys),
        "dependencies": [dict(d) for d in dependencies],
        "preparation_verification_ids": [p["validation_id"] for p in freeze_manifest["preparation_validations"]],
        "digests": digests_copy, "freeze_manifest_sha256": freeze_manifest_sha256,
        "checks": {k: dict(v) for k, v in checks.items()},
        "evidence_refs": validated_refs,
        "scope_status": scope_status,
        "original_scheme": original_scheme if original_scheme is not None else {"scheme": "plan"},
        "author_exceptions": exceptions, "errors": [e if isinstance(e, (dict, str)) else str(e) for e in errors],
        "issued_utc": utc_text(moment), "expires_utc": utc_text(moment + timedelta(seconds=ttl)),
        "host": socket.gethostname(), "pid": os.getpid(), "t_mono_ns": time.monotonic_ns(),
    }
    credential["credential_sha256"] = credential_digest(credential)
    return credential


def write_credential(directory: Path | str, credential: Mapping[str, Any], *, guard: PathGuard | None = None,
                     filename: str = "verification.json") -> Path:
    """Atomically write ``verification.json`` (once per verification id)."""
    path = Path(directory) / filename
    write_once_json(path, credential, guard=guard)
    return path


def evaluate_dependencies(plan: Mapping[str, Any], dependencies: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return problems in a credential's dependency list measured against the plan."""
    problems: list[str] = []
    by_id = {d["dep_id"]: d for d in dependencies}
    if len(by_id) != len(dependencies):
        problems.append("E_DEP_DUPLICATE")
    for dep in plan["dependencies"]:
        got = by_id.get(dep["dep_id"])
        if got is None:
            problems.append(f"E_DEP_MISSING:{dep['dep_id']}")
        elif dep["required"] and got["method"] == "not_applicable":
            problems.append(f"E_DEP_NA_REQUIRED:{dep['dep_id']}")
        elif got["method"] not in dep["allowed_methods"]:
            problems.append(f"E_DEP_METHOD:{dep['dep_id']}")
        elif got["status"] != "PASS":
            problems.append(f"E_DEP_FAILED:{dep['dep_id']}")
    known = {d["dep_id"] for d in plan["dependencies"]}
    problems.extend(f"E_DEP_UNKNOWN:{d}" for d in sorted(set(by_id) - known))
    return problems


def verify_credential(credential: Mapping[str, Any] | Path | str, *, plan: Mapping[str, Any], mode: str,
                      freeze_manifest: Mapping[str, Any] | None = None,
                      freeze_manifest_sha256: str | None = None,
                      current_digests: Mapping[str, Any] | None = None, now: datetime | None = None,
                      evidence_root: Path | str | None = None,
                      require_formal_real_device: bool = True) -> dict[str, Any]:
    """Validate a credential for a formal ``run``; raise ``CredentialError(code)`` on any defect."""
    if isinstance(credential, (str, Path)):
        try:
            credential = json.loads(Path(credential).read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        except (OSError, ValueError) as exc:
            raise CredentialError("E_CRED_UNREADABLE", f"{credential}: {exc}") from exc
    cred = dict(credential)
    # 1. Pilot material is never accepted, whatever else it contains
    if (cred.get("profile") == "pilot" or cred.get("status") == "PILOT" or cred.get("plan_kind") == "pilot"
            or cred.get("execution_env") == "pilot" or plan.get("kind") == "pilot"):
        raise CredentialError("E_PILOT_REJECTED", "pilot material/credentials can never authorise a formal run")
    # 2. Simulated / non-formal credentials are strictly rejected for real-device formal runs
    if require_formal_real_device:
        if cred.get("simulated") is True or cred.get("execution_env") == "simulation":
            raise CredentialError(
                "E_SIMULATED_CREDENTIAL_REJECTED",
                "simulated credentials can never authorise a formal real-device run",
            )
        if cred.get("execution_env") != "formal":
            raise CredentialError(
                "E_SIMULATED_CREDENTIAL_REJECTED",
                f"credential execution_env={cred.get('execution_env')!r} does not authorise a formal real-device run",
            )
    try:
        _CRED_SPEC(cred, "credential")
    except PlanError as exc:
        raise CredentialError("E_CRED_SCHEMA", exc.message) from exc
    if cred["profile"] != "full" or cred["plan_kind"] != "formal":
        raise CredentialError("E_PILOT_REJECTED", "formal run requires profile='full' and plan_kind='formal'")
    if cred["credential_sha256"] != credential_digest(cred):
        raise CredentialError("E_CRED_TAMPERED", "credential_sha256 does not match the credential content")
    if cred["status"] != "PASS":
        raise CredentialError("E_CRED_STATUS", f"credential status is {cred['status']}")
    if require_formal_real_device and cred.get("authorizes_real_device") is not True:
        raise CredentialError(
            "E_SIMULATED_CREDENTIAL_REJECTED",
            "credential does not carry authorizes_real_device=True",
        )
    if cred["plan_id"] != plan["plan_id"] or cred["r2_id"] != plan["r2_id"]:
        raise CredentialError("E_PLAN_MISMATCH", "credential is bound to a different plan")
    if cred["mode"] != mode or mode not in plan["modes"]:
        raise CredentialError("E_MODE_MISMATCH", f"credential mode {cred['mode']!r} != requested {mode!r}")
    expected = [list(k) for k in expand_keys(dict(plan), mode)]
    allowed = cred["allowed_keys"]
    if len({json.dumps(k) for k in allowed}) != len(allowed) or \
            sorted(json.dumps(k) for k in allowed) != sorted(json.dumps(k) for k in expected) or \
            cred["allowed_keys_sha256"] != keys_digest(allowed):
        raise CredentialError("E_KEYSET_MISMATCH", "allowed key set differs from the frozen plan expansion")
    moment = now or utc_now()
    try:
        issued, expires = parse_utc(cred["issued_utc"]), parse_utc(cred["expires_utc"])
    except ValueError as exc:
        raise CredentialError("E_CRED_SCHEMA", str(exc)) from exc
    if issued > moment + timedelta(seconds=5):
        raise CredentialError("E_CRED_FUTURE", "credential issued in the future")
    if moment > expires:
        raise CredentialError("E_CRED_EXPIRED", f"credential expired at {cred['expires_utc']}")
    failed = [s for s in VERIFICATION_STEPS if cred["checks"].get(s, {}).get("status") != "PASS"]
    if failed:
        raise CredentialError("E_CHECK_FAILED", f"verification step(s) not PASS: {failed}")
    if cred["scope_status"] != "PASS":
        raise CredentialError("E_SCOPE_NOT_PASS", f"current scope status is {cred['scope_status']}")
    if cred["errors"]:
        raise CredentialError("E_CRED_STATUS", "credential carries recorded errors")
    problems = evaluate_dependencies(plan, cred["dependencies"])
    if problems:
        raise CredentialError(problems[0].split(":")[0], "; ".join(problems))
    if len(set(cred["preparation_verification_ids"])) != len(cred["preparation_verification_ids"]) \
            or len(cred["preparation_verification_ids"]) != 2:
        raise CredentialError("E_PREP_IDS", "exactly two distinct preparation verification ids are required")
    validate_author_exceptions(cred["author_exceptions"])

    # Verify all required digest categories are populated on a PASS credential
    for category in REQUIRED_DIGEST_CATEGORIES:
        val = _get_digest_category(cred["digests"], category)
        if category == "code":
            if not isinstance(val, dict) or not {*CODE_IDENTITY, "snapshot"} <= set(val):
                raise CredentialError("E_DIGEST_MISMATCH", "credential code digests lack required layers")
        elif not isinstance(val, str) or not _SHA_RE.match(val):
            raise CredentialError("E_DIGEST_MISMATCH", f"credential lacks valid {category} digest")

    if freeze_manifest is not None:
        if freeze_manifest_sha256 is not None and cred["freeze_manifest_sha256"] != freeze_manifest_sha256:
            raise CredentialError("E_FREEZE_MISMATCH", "credential bound to a different freeze manifest")
        if freeze_manifest.get("plan_id") != plan["plan_id"]:
            raise CredentialError("E_FREEZE_MISMATCH", "freeze manifest belongs to a different plan")
        prep = [p["validation_id"] for p in freeze_manifest["preparation_validations"]]
        if sorted(prep) != sorted(cred["preparation_verification_ids"]):
            raise CredentialError("E_PREP_IDS", "preparation ids differ from the freeze manifest")
        frozen = freeze_for_mode(freeze_manifest, mode)["digests"]
        for category in REQUIRED_DIGEST_CATEGORIES:
            c_val = _get_digest_category(cred["digests"], category)
            f_val = _get_digest_category(frozen, category)
            if not same_digest(category, c_val, f_val):
                raise CredentialError("E_DIGEST_MISMATCH", f"{category} digest differs from the freeze manifest")

    if current_digests is not None:
        # First check every supplied category for value drift
        for section, value in current_digests.items():
            have = _get_digest_category(cred["digests"], "engines" if section == "engine" else section)
            if not same_digest(section, value, have):
                raise CredentialError("E_DIGEST_MISMATCH", f"current {section} digest differs from the credential")
        # Then require ALL bound categories to be covered
        missing_categories = [category for category in REQUIRED_DIGEST_CATEGORIES
                              if _get_digest_category(current_digests, category) is None]
        if missing_categories:
            raise CredentialError(
                "E_DIGEST_MISMATCH",
                f"current_digests missing required categories: {missing_categories}",
            )

    if evidence_root is not None:
        root = Path(evidence_root)
        real_root = Path(os.path.realpath(root))
        evidence = [e for d in cred["dependencies"] for e in d["evidence"]] + \
                   [e for c in cred["checks"].values() for e in c["evidence"]]
        for item in evidence:
            target = root / _safe_member(item["path"])
            if target.is_symlink() or not target.is_file() or not _is_within(Path(os.path.realpath(target)), real_root):
                raise CredentialError("E_EVIDENCE", f"evidence {item['path']} missing or unsafe")
            if sha256_file(target) != item["sha256"]:
                raise CredentialError("E_EVIDENCE", f"evidence {item['path']} SHA-256 differs")
        refs = cred.get("evidence_refs") or []
        if not refs:
            raise CredentialError("E_EVIDENCE", "credential has no raw evidence_refs")
        has_raw = False
        covered_steps: set[str] = set()
        for ref in refs:
            if not ref.get("raw_artifact"):
                raise CredentialError("E_EVIDENCE", f"evidence_ref {ref['relpath']} is not marked raw_artifact=True")
            target = root / _safe_member(ref["relpath"])
            if target.is_symlink() or not target.is_file() or not _is_within(Path(os.path.realpath(target)), real_root):
                raise CredentialError("E_EVIDENCE", f"raw evidence {ref['relpath']} missing or unsafe")
            if target.stat().st_size != ref["size_bytes"]:
                raise CredentialError(
                    "E_EVIDENCE",
                    f"raw evidence {ref['relpath']} size {target.stat().st_size} != {ref['size_bytes']}",
                )
            if sha256_file(target) != ref["sha256"]:
                raise CredentialError("E_EVIDENCE", f"raw evidence {ref['relpath']} SHA-256 differs")
            if _is_bare_pass_stub(target):
                raise CredentialError(
                    "E_EVIDENCE_STUB",
                    f"raw evidence {ref['relpath']} is a bare PASS stub without substantive payload",
                )
            covered_steps.add(ref["step"])
            has_raw = True
        if not has_raw:
            raise CredentialError("E_EVIDENCE", "credential contains no verified raw evidence artifacts")
        if require_formal_real_device or cred.get("profile") == "full":
            missing_steps = [s for s in VERIFICATION_STEPS if s not in covered_steps]
            if missing_steps:
                raise CredentialError(
                    "E_EVIDENCE",
                    f"credential evidence_refs missing raw evidence for step(s): {missing_steps}",
                )
    return cred


# ---------------------------------------------------------------------------
# Three-end manifest comparison
# ---------------------------------------------------------------------------


def _normalise_manifest(manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    if not isinstance(manifest, Mapping):
        return {}
    files = manifest.get("files", manifest)
    if not isinstance(files, Mapping):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for rel, info in files.items():
        if isinstance(info, str):
            info = {"sha256": info}
        elif not isinstance(info, Mapping):
            info = {}
        size_val = info.get("size")
        if size_val is None and "size_bytes" in info:
            size_val = info.get("size_bytes")
        result[str(rel)] = {"sha256": info.get("sha256"), "size": size_val}
    return result


def three_end_verify(local: Mapping[str, Any], haiqin: Mapping[str, Any], jetson: Mapping[str, Any],
                     *, reference: str = "jetson") -> dict[str, Any]:
    """Compare Mac, haiqin and Jetson manifests against the sealed ``reference`` end.

    Fails closed when any end has an empty manifest or any entry lacks a valid
    64-hex SHA-256 digest or non-negative integer byte size.
    """
    ends = {"local": _normalise_manifest(local), "haiqin": _normalise_manifest(haiqin),
            "jetson": _normalise_manifest(jetson)}
    if reference not in ends:
        raise ValueError(f"reference must be one of {sorted(ends)}")
    ref = ends[reference]
    errors: list[str] = []
    for name, files in ends.items():
        if len(files) == 0:
            errors.append(f"E_EMPTY_MANIFEST:{name}")
    missing, extra, mismatched = {}, {}, []
    for name, files in ends.items():
        if name == reference:
            continue
        missing[name] = sorted(set(ref) - set(files))
        extra[name] = sorted(set(files) - set(ref))
    for rel in sorted(set().union(*ends.values())):
        values = {name: files.get(rel) for name, files in ends.items()}
        present = {n: v for n, v in values.items() if v is not None}
        bad_entry = False
        for name, info in present.items():
            sha = info.get("sha256")
            sz = info.get("size")
            if not isinstance(sha, str) or not _SHA_RE.match(sha):
                errors.append(f"E_INVALID_DIGEST:{name}:{rel}")
                bad_entry = True
            if type(sz) is not int or sz < 0:
                errors.append(f"E_MISSING_SIZE:{name}:{rel}")
                bad_entry = True
        ref_entry = ref.get(rel, next(iter(present.values()))) if present else None
        if bad_entry or (len(present) > 1 and ref_entry is not None and any(
                v.get("sha256") != ref_entry.get("sha256") or v.get("size") != ref_entry.get("size")
                for v in present.values())):
            mismatched.append({"path": rel, "values": values})
    ok = not errors and not mismatched and not any(missing.values()) and not any(extra.values())
    return {"status": "PASS" if ok else "FAIL", "reference": reference, "missing": missing, "extra": extra,
            "mismatched": mismatched, "errors": errors, "counts": {n: len(f) for n, f in ends.items()}}


# ---------------------------------------------------------------------------
# Exclusive lock
# ---------------------------------------------------------------------------


class ProcessProbe:
    """Process/boot identity helpers (``/proc`` first, ``ps`` / ``sysctl`` fallbacks; no psutil)."""

    def exists(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    def start_identity(self, pid: int) -> str | None:
        try:
            raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            raw = None
        if raw:
            fields = raw[raw.rindex(")") + 2:].split()
            if len(fields) > 19:
                return f"jiffies:{fields[19]}"
        try:
            out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True,
                                 timeout=5, check=False).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
        return f"ps:{out}" if out else None

    def process_group(self, pid: int) -> int | None:
        try:
            return os.getpgid(pid)
        except OSError:
            return None

    def boot_id(self) -> str:
        try:
            value = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
            if value:
                return value
        except OSError:
            pass
        try:
            out = subprocess.run(["sysctl", "-n", "kern.bootsessionuuid"], capture_output=True, text=True,
                                 timeout=5, check=False).stdout.strip()
            if out:
                return out
            out = subprocess.run(["sysctl", "-n", "kern.boottime"], capture_output=True, text=True,
                                 timeout=5, check=False).stdout.strip()
            if out:
                return f"boottime:{out}"
        except (OSError, subprocess.SubprocessError):
            pass
        return "unknown-boot"


DEFAULT_PROBE = ProcessProbe()


def assess_lock_holder(holder: Mapping[str, Any] | None, probe: ProcessProbe = DEFAULT_PROBE) -> str:
    """``live`` | ``stale`` | ``other_boot`` | ``unverifiable``.  Stale requires: same boot and no such process."""
    if not holder or not isinstance(holder.get("pid"), int) or not holder.get("boot_id"):
        return "unverifiable"
    if holder["boot_id"] != probe.boot_id():
        return "other_boot"
    pid = holder["pid"]
    if not probe.exists(pid):
        return "stale"
    recorded, current = holder.get("start_identity"), probe.start_identity(pid)
    if recorded and current and recorded != current:
        return "stale"  # PID reused by another process
    return "live"


class ExclusiveLock:
    """``O_EXCL`` lock file; a live holder is never pre-empted, two concurrent writers are never both granted."""

    def __init__(self, path: Path | str, *, run_id: str, session: str, probe: ProcessProbe = DEFAULT_PROBE,
                 guard: PathGuard | None = None, extra: Mapping[str, Any] | None = None) -> None:
        self.path = guard.check(path) if guard else Path(path)
        self.run_id, self.session, self.probe = run_id, session, probe
        self.extra = dict(extra or {})
        self.held = False
        self._record: dict[str, Any] | None = None

    # -- helpers
    def _payload(self) -> dict[str, Any]:
        pid = os.getpid()
        return {"schema": LOCK_SCHEMA, "run_id": self.run_id, "session": self.session, "pid": pid,
                "pgid": self.probe.process_group(pid), "start_identity": self.probe.start_identity(pid),
                "boot_id": self.probe.boot_id(), "host": socket.gethostname(), "t_mono_ns": time.monotonic_ns(),
                "acquired_utc": utc_text(), "exit_code": None, **self.extra}

    @staticmethod
    def read(path: Path | str) -> dict[str, Any] | None:
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    def inspect(self) -> str:
        if not self.path.exists():
            return "absent"
        return assess_lock_holder(self.read(self.path), self.probe)

    def _create(self) -> None:
        fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            self._record = self._payload()
            os.write(fd, _pretty_bytes(self._record))
            os.fsync(fd)
        finally:
            os.close(fd)
        _fsync_dir(self.path.parent)

    def acquire(self, *, reclaim_other_boot: bool = False) -> "ExclusiveLock":
        if self.held:
            raise LockError("LOCK_REENTRANT", "this lock object is already held")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        guard_fd = os.open(str(self.path) + ".guard", os.O_CREAT | os.O_RDWR, 0o644)
        try:
            if fcntl is not None:
                fcntl.flock(guard_fd, fcntl.LOCK_EX)  # serialises check-and-reclaim only
            for _ in range(3):
                try:
                    self._create()
                    self.held = True
                    return self
                except FileExistsError:
                    pass
                holder = self.read(self.path)
                state = assess_lock_holder(holder, self.probe)
                detail = f"{self.path} held by {json.dumps(holder, sort_keys=True) if holder else '<unreadable>'}"
                if state == "live":
                    raise LockError("LOCK_HELD", f"live holder never pre-empted: {detail}")
                if state == "unverifiable":
                    raise LockError("LOCK_UNVERIFIABLE", f"lock holder cannot be verified: {detail}")
                if state == "other_boot" and not reclaim_other_boot:
                    raise LockError("LOCK_FOREIGN_BOOT", f"lock written under another boot id: {detail}")
                archive = self.path.with_name(f"{self.path.name}.stale.{utc_text().replace(':', '')}.{os.getpid()}")
                try:
                    os.replace(self.path, archive)
                except FileNotFoundError:
                    continue
            raise LockError("LOCK_RACE", f"could not acquire {self.path}")
        finally:
            os.close(guard_fd)

    def release(self, exit_code: int | None = None) -> Path | None:
        """Archive the lock with its exit code (history is kept, the lock path is freed)."""
        if not self.held:
            return None
        self.held = False
        current = self.read(self.path)
        if not current or current.get("pid") != os.getpid() or current.get("t_mono_ns") != (self._record or {}).get("t_mono_ns"):
            return None  # not ours any more; never touch someone else's lock
        released = {**current, "exit_code": exit_code, "released_utc": utc_text()}
        archive = self.path.with_name(f"{self.path.name}.released.{time.monotonic_ns()}.json")
        atomic_write_json(archive, released)
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        _fsync_dir(self.path.parent)
        return archive

    def __enter__(self) -> "ExclusiveLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release(None if exc_type is None else 1)


def _start_identity_matches(holder: Mapping[str, Any], current_start: str | None) -> bool:
    if not current_start:
        return False
    rec_start = holder.get("start_identity")
    if rec_start is not None:
        rec_str = str(rec_start)
        if rec_str == current_start:
            return True
        if current_start.startswith("jiffies:") and rec_str == current_start.split(":", 1)[1]:
            return True
        return False
    rec_ticks = holder.get("start_ticks")
    if rec_ticks is not None:
        ticks_str = str(rec_ticks)
        return current_start == ticks_str or current_start == f"jiffies:{ticks_str}"
    return False


def terminate_owned_processes(
    holder: Mapping[str, Any],
    *,
    probe: ProcessProbe = DEFAULT_PROBE,
    sender: Callable[[int, int], None] | None = None,
    group_sender: Callable[[int, int], None] | None = None,
    sig: int = 15,
) -> list[int]:
    """Signal only the verified task process/group ``(pid, start_ticks/start_identity, boot_id)``."""
    pid = holder.get("pid")
    if type(pid) is not int or pid <= 1 or pid == os.getpid():
        return []
    recorded_boot = holder.get("boot_id")
    if not recorded_boot or recorded_boot != probe.boot_id():
        return []
    if not probe.exists(pid):
        return []
    if not _start_identity_matches(holder, probe.start_identity(pid)):
        return []
    pgid = holder.get("pgid")
    current_pgid = probe.process_group(pid)
    if pgid is not None:
        if type(pgid) is not int or pgid <= 1 or current_pgid != pgid:
            return []
        if group_sender is not None:
            try:
                group_sender(pgid, sig)
                return [pid]
            except ProcessLookupError:
                return []
            except OSError:
                pass
        elif sender is None:
            try:
                if pgid != os.getpgrp():
                    os.killpg(pgid, sig)
                    return [pid]
            except ProcessLookupError:
                return []
            except OSError:
                pass
    try:
        (sender or os.kill)(pid, sig)
    except ProcessLookupError:
        return []
    return [pid]


# ---------------------------------------------------------------------------
# Run record, resume checks
# ---------------------------------------------------------------------------

BINDING_FIELDS = ("batch", "plan", "code", "environment", "assets", "references", "engines", "policy")


def build_binding(*, run_id: str, r2_id: str, plan: Mapping[str, Any], freeze_manifest: Mapping[str, Any]
                  ) -> dict[str, Any]:
    """The eight things that must all match before any finished key may be skipped."""
    digests = freeze_manifest["digests"]
    policy = {k: plan[k] for k in ("order", "warmup", "measurement", "sampling", "cooldown", "tolerances",
                                    "criteria", "stop_conditions", "threads", "rounds")}
    return {"batch": {"run_id": run_id, "r2_id": r2_id},
            "plan": plan["plan_id"], "code": digests["code"],
            "environment": {"device": digests["device"], "runtime": digests["runtime"]},
            "assets": {"inputs": digests["inputs"], "weights": digests["weights"],
                       **({"assets": digests["assets"]} if "assets" in digests else {})},
            "references": digests["references"], "engines": _get_digest_category(digests, "engines"),
            "policy": canonical_sha256(policy)}


def run_manifest_digest(manifest: Mapping[str, Any]) -> str:
    return canonical_sha256({k: v for k, v in manifest.items() if k != "manifest_sha256"})


class RunRecord:
    """Per-run directory writer: identity, first check, results index, and three separate exit records."""

    def __init__(self, run_dir: Path | str, *, guard: PathGuard | None = None) -> None:
        self.guard = guard
        self.dir = guard.check(run_dir) if guard else Path(run_dir)

    # -- identity
    def write_manifest(self, *, run_id: str, mode: str, plan: Mapping[str, Any], verification_id: str,
                       binding: Mapping[str, Any], expected_keys: Sequence[Sequence[Any]],
                       assignment: Mapping[str, Any] | None = None,
                       execution_env: str = "formal", simulated: bool = False) -> dict[str, Any]:
        eff_env, eff_sim, authorizes = _resolve_execution_flags(
            profile="pilot" if plan.get("kind") == "pilot" else "full",
            plan_kind=str(plan.get("kind", "formal")),
            execution_env=execution_env,
            simulated=simulated,
            status="PASS",
        )
        manifest = {"schema": RUN_MANIFEST_SCHEMA, **provenance("run", plan["r2_id"], plan["plan_id"]),
                    "execution_env": eff_env, "simulated": eff_sim, "authorizes_real_device": authorizes,
                    "run_id": run_id, "mode": mode, "verification_id": verification_id,
                    "binding": dict(binding), "expected_keys_sha256": keys_digest(expected_keys),
                    "expected_count": len(expected_keys), "budget_s": mode_hard_cap_s(plan, mode), "sealed": False}
        if assignment is not None:
            manifest["assignment"] = dict(assignment)
        manifest["manifest_sha256"] = run_manifest_digest(manifest)
        write_once_json(self.dir / "run_manifest.json", manifest, guard=self.guard)
        return manifest

    def read_manifest(self) -> dict[str, Any]:
        return json.loads((self.dir / "run_manifest.json").read_text(encoding="utf-8"))

    def write_first_check(self, record: Mapping[str, Any]) -> None:
        """The first check is written exactly once and never rewritten by a resume."""
        write_once_json(self.dir / "first_check.json", {**record, "kind": "run"}, guard=self.guard)

    # -- segments: a resume opens a new segment, old segments are history
    def segments(self) -> list[int]:
        base = self.dir / "segments"
        if not base.is_dir():
            return []
        return sorted(int(p.name.split("_")[1]) for p in base.iterdir()
                      if p.is_dir() and re.fullmatch(r"seg_\d{3}", p.name))

    def begin_segment(self) -> int:
        number = (self.segments() or [0])[-1] + 1
        (self.dir / "segments" / f"seg_{number:03d}").mkdir(parents=True, exist_ok=False)
        return number

    def _segment_dir(self, segment: int) -> Path:
        return self.dir / "segments" / f"seg_{segment:03d}"

    def record_measurement_exit(self, segment: int, exit_code: int, detail: Mapping[str, Any] | None = None) -> None:
        write_once_json(self._segment_dir(segment) / "measurement_exit.json",
                        {"kind": "run", "segment": segment, "process": "measurement", "exit_code": int(exit_code),
                         "detail": dict(detail or {}), "t_wall_utc": utc_text()}, guard=self.guard)

    def record_audit_exit(self, segment: int, exit_code: int | None, detail: Mapping[str, Any] | None = None) -> None:
        write_once_json(self._segment_dir(segment) / "audit_exit.json",
                        {"kind": "run", "segment": segment, "process": "audit",
                         "exit_code": None if exit_code is None else int(exit_code),
                         "detail": dict(detail or {}), "t_wall_utc": utc_text()}, guard=self.guard)

    def record_scientific_verdict(self, segment: int, verdict: str, detail: Mapping[str, Any] | None = None) -> None:
        if verdict not in VERDICTS:
            raise PublishError("E_BAD_VERDICT", f"verdict must be one of {VERDICTS}")
        write_once_json(self._segment_dir(segment) / "scientific_verdict.json",
                        {"kind": "run", "segment": segment, "verdict": verdict, "detail": dict(detail or {}),
                         "t_wall_utc": utc_text()}, guard=self.guard)

    def record_results_index(self, segment: int, entries: Mapping[str, Mapping[str, Any]]) -> None:
        write_once_json(self._segment_dir(segment) / "results_index.json",
                        {"kind": "run", "segment": segment, "entries": {k: dict(v) for k, v in entries.items()}},
                        guard=self.guard)

    def record_delivery(self, segment: int, *, entries: dict, defects: list[str], verdict: str,
                        valid: int, expected: int, records: dict[str, str]) -> None:
        """Publish the index and audit together, only after the complete transfer."""
        if verdict not in VERDICTS:
            raise PublishError("E_BAD_VERDICT", f"verdict must be one of {VERDICTS}")
        write_once_json(self._segment_dir(segment) / "delivery.json", {
            "results_index": {"entries": entries},
            "audit_exit": {"exit_code": int(bool(defects)), "detail": {"defects": defects}},
            "scientific_verdict": {"verdict": verdict, "detail": {"valid": valid, "expected": expected}},
            "records": records, "t_wall_utc": utc_text(),
        }, guard=self.guard)

    def read_segment(self, segment: int) -> dict[str, Any]:
        base = self._segment_dir(segment)
        out: dict[str, Any] = {"segment": segment}
        for name in ("measurement_exit", "audit_exit", "scientific_verdict", "results_index"):
            path = base / f"{name}.json"
            out[name] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        # Historical runs used separate files, including failed transfer attempts.
        delivery = base / "delivery.json"
        if delivery.is_file():
            data = json.loads(delivery.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
            for name in ("audit_exit", "scientific_verdict", "results_index", "records"):
                out[name] = data[name]
        return out

    def summary(self) -> dict[str, Any]:
        """Latest values of the three separately recorded states (``None`` when not recorded)."""
        segments = [self.read_segment(s) for s in self.segments()]
        latest = segments[-1] if segments else {}
        return {"segments": len(segments),
                "measurement_exit_code": (latest.get("measurement_exit") or {}).get("exit_code"),
                "audit_exit_code": (latest.get("audit_exit") or {}).get("exit_code"),
                "scientific_verdict": (latest.get("scientific_verdict") or {}).get("verdict"),
                "all_segments": segments}

    def seal(
        self,
        *,
        execution_env: str | None = None,
        simulated: bool | None = None,
        scientific_verdict: str | None = None,
    ) -> dict[str, Any]:
        """Mark the run directory complete; later writes/resumes are refused."""
        manifest_path = self.dir / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        m_sim = bool(manifest.get("simulated", False))
        m_env = str(manifest.get("execution_env", "formal"))
        # Never allow seal() to upgrade a simulated or pilot manifest to formal
        req_sim = m_sim or bool(simulated) if simulated is not None else m_sim
        req_env = "simulation" if req_sim else (execution_env or m_env)
        if m_env == "pilot" and req_env == "formal":
            req_env = "pilot"
        eff_verdict = scientific_verdict if scientific_verdict is not None else self.summary().get("scientific_verdict")
        if eff_verdict is not None and eff_verdict not in VERDICTS:
            raise PublishError("E_BAD_VERDICT", f"scientific_verdict must be one of {VERDICTS}")
        eff_status = eff_verdict if eff_verdict is not None else "UNVERIFIED"
        eff_env, eff_sim, _ = _resolve_execution_flags(
            profile="pilot" if req_env == "pilot" else "full",
            plan_kind="pilot" if req_env == "pilot" else "formal",
            execution_env=req_env,
            simulated=req_sim,
            status="PASS" if eff_verdict == "PASS" else "FAIL",
        )
        authorizes = bool(eff_env == "formal" and not eff_sim and eff_verdict == "PASS")
        sealed_record = {
            "kind": "run",
            "execution_env": eff_env,
            "simulated": eff_sim,
            "status": eff_status,
            "scientific_verdict": eff_verdict,
            "authorizes_real_device": authorizes,
            "t_wall_utc": utc_text(),
        }
        write_once_json(self.dir / "SEALED.json", sealed_record, guard=self.guard)
        return sealed_record

    def read_sealed(self) -> dict[str, Any] | None:
        path = self.dir / "SEALED.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def is_sealed(self) -> bool:
        return (self.dir / "SEALED.json").exists()


def record_resume_event(run_dir: Path | str, event: Mapping[str, Any], *, environment: Mapping[str, Any],
                        guard: PathGuard | None = None, binding_digest: str | None = None) -> dict[str, Any]:
    """Append a timestamped resume event to ``resume_environment.jsonl`` (append-only, separate file)."""
    directory = guard.check(run_dir) if guard else Path(run_dir)
    path = directory / "resume_environment.jsonl"
    directory.mkdir(parents=True, exist_ok=True)
    seq = 1
    if path.exists():
        seq = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()) + 1
    record = {"seq": seq, "t_wall_utc": utc_text(), "t_mono_ns": time.monotonic_ns(), "pid": os.getpid(),
              "host": socket.gethostname(), "event": dict(event), "environment": dict(environment),
              "binding_digest": binding_digest}
    return append_jsonl_fsync(path, record, guard=guard)


def collect_results(run_dir: Path | str) -> dict[str, dict[str, Any]]:
    """All completed entries across segments in order; a duplicate valid key is an error."""
    record = RunRecord(run_dir)
    merged: dict[str, dict[str, Any]] = {}
    for number in record.segments():
        index = record.read_segment(number)["results_index"]
        for name, entry in ((index or {}).get("entries") or {}).items():
            if not entry.get("valid"):
                continue
            if name in merged:
                raise ResumeError("E_RESUME_DUP_KEY", f"valid key {name} is recorded more than once")
            merged[name] = entry
    return merged


def verify_results_on_disk(run_dir: Path | str) -> list[str]:
    """Verify every result referenced by ``collect_results(run_dir)`` exists on disk
    and matches both its recorded ``result_sha256`` and canonical content SHA-256."""
    directory = Path(run_dir)
    real_dir = Path(os.path.realpath(directory))
    try:
        done = collect_results(directory)
    except ResumeError as exc:
        return [f"{exc.code}: {exc.message}"]
    problems: list[str] = []
    for name, entry in sorted(done.items()):
        relpath = entry.get("result_relpath")
        expected_sha = entry.get("result_sha256")
        if not isinstance(relpath, str) or not relpath or not isinstance(expected_sha, str) or not _SHA_RE.match(expected_sha):
            problems.append(f"invalid_index_entry:{name}")
            continue
        try:
            safe_rel = _safe_member(relpath)
        except PublishError:
            problems.append(f"unsafe_relpath:{name}")
            continue
        target = directory / safe_rel
        if target.is_symlink() or not target.is_file() or not _is_within(Path(os.path.realpath(target)), real_dir):
            problems.append(f"missing_file:{name}")
            continue
        if sha256_file(target) != expected_sha:
            problems.append(f"file_sha_mismatch:{name}")
            continue
        try:
            parsed = json.loads(target.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        except (OSError, ValueError):
            problems.append(f"corrupt_json:{name}")
            continue
        expected_canon = entry.get("canonical_sha256")
        if expected_canon is not None:
            if not isinstance(expected_canon, str) or canonical_sha256(parsed) != expected_canon:
                problems.append(f"canonical_sha_mismatch:{name}")
    return problems


def check_resume(run_dir: Path | str, *, resume_run_id: str, mode: str, plan: Mapping[str, Any],
                 current_binding: Mapping[str, Any], expected_keys: Sequence[Sequence[Any]],
                 simulated: bool | None = None) -> dict[str, Any]:
    """Decide what a ``--resume-run`` may skip.  Every mismatch raises ``ResumeError`` with a specific code.

    Skipping requires the batch, plan, code, environment, assets, references, engines, policy and the
    per-key result hash to all match.  Nothing is rewritten; the caller appends a resume event.
    """
    directory = Path(run_dir)
    if not (directory / "run_manifest.json").is_file():
        raise ResumeError("E_RESUME_NO_RUN", f"{directory} holds no run manifest")
    record = RunRecord(directory)
    manifest = record.read_manifest()
    if manifest.get("manifest_sha256") != run_manifest_digest(manifest):
        raise ResumeError("E_RESUME_MANIFEST_TAMPERED", "run manifest content differs from its recorded digest")
    if manifest.get("kind") != "run" or manifest.get("schema") != RUN_MANIFEST_SCHEMA or plan.get("kind") != "formal":
        raise ResumeError("E_RESUME_KIND", "only a formal run manifest can be resumed (pilot cannot masquerade)")
    if simulated is not None and bool(manifest.get("simulated", False)) != bool(simulated):
        raise ResumeError(
            "E_RESUME_SIMULATED",
            f"cannot resume simulated={manifest.get('simulated')} run with simulated={simulated}",
        )
    if manifest.get("run_id") != resume_run_id or manifest["binding"]["batch"]["run_id"] != resume_run_id \
            or directory.parent.name != resume_run_id:
        raise ResumeError("E_RESUME_CROSS_BATCH", "run id of the directory/manifest differs from --resume-run")
    if manifest.get("mode") != mode or directory.name != mode:
        raise ResumeError("E_RESUME_MODE", f"run was recorded for mode {manifest.get('mode')!r}, not {mode!r}")
    if record.is_sealed():
        raise ResumeError("E_RESUME_SEALED", "run directory is sealed; writes into an old directory are refused")
    for field in BINDING_FIELDS:
        if manifest["binding"].get(field) != current_binding.get(field):
            raise ResumeError("E_RESUME_BINDING", f"binding field {field!r} differs from the original run")
    if manifest.get("expected_keys_sha256") != keys_digest(expected_keys):
        raise ResumeError("E_RESUME_KEYSET", "expected key set differs from the original run")
    expected_names = {key_name(k) for k in expected_keys}
    done = collect_results(directory)
    extra = sorted(set(done) - expected_names)
    if extra:
        raise ResumeError("E_RESUME_EXTRA_KEY", f"completed keys outside the expected set: {extra[:3]}")
    for name, entry in done.items():
        relpath, expected_sha = entry.get("result_relpath"), entry.get("result_sha256")
        if not relpath or not expected_sha:
            raise ResumeError("E_RESUME_RESULT_HASH", f"{name}: completion entry lacks a result path/hash")
        target = directory / _safe_member(relpath)
        if not target.is_file() or sha256_file(target) != expected_sha:
            raise ResumeError("E_RESUME_RESULT_HASH", f"{name}: result file missing or its SHA-256 differs")
    todo = [k for k in expected_keys if key_name(k) not in done]
    return {"skip": sorted(done), "todo": [list(k) for k in todo], "completed": len(done),
            "binding_digest": canonical_sha256(dict(current_binding))}
