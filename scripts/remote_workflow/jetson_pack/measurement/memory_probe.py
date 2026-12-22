"""Topic 11 R2 external memory probe: /proc sampler, phase events, pulse calibration.

Pure Python 3.10+ standard library at module import time (no top-level numpy /
torch / psutil).  ``TorchCudaGpuPulseAdapter`` imports ``torch`` lazily inside
its methods only when executing a real CUDA 256 MiB calibration pulse; offline
tests use ``SimulatedGpuPulseAdapter`` with zero GPU dependencies.

Design contract (see ``archive/topic11/tasks/remediation.md`` section A.2 and
section 3.3 "memory sampling"):

* ``ProcessMemorySampler`` runs *outside* the measured process (thread of a
  parent/observer process; never inside the target).  It reads
  ``/proc/<pid>/status`` (VmRSS, VmHWM, Threads), ``/proc/meminfo``
  (MemTotal, MemAvailable, SwapTotal, SwapFree) at the configured interval and
  ``/proc/<pid>/smaps_rollup`` (Rss, Pss) at phase boundaries, at a low
  periodic rate, and on the mandatory final read.  The target is bound by
  ``(pid, /proc/<pid>/stat field 22 start time)`` via ``LaunchHandshake`` before
  heavy frameworks are imported; a changed start time (PID reuse) is an
  immediate PID error.
* ``PhaseReporter`` is the target-side writer of ``phase_events.jsonl``.
  ``ru_maxrss`` is stored only as a cross-check field.  Two cumulative peaks
  are never subtracted to obtain a phase peak.
* ``analyze_trace`` separates the whole-run high-water mark (final VmHWM) from
  the sampled per-phase maxima; peaks the sampler cannot cover are reported as
  a *sampling lower bound*.  Unified memory: RSS and CUDA numbers are never
  summed and no field of this module represents such a sum.
* ``PulseCalibrator`` runs known-step CPU (128 MiB) and GPU (256 MiB, via
  ``GpuPulseAdapter``) pulses and judges candidate sampling intervals.
* No measurement path drops page caches, trims the allocator, compacts memory
  or resets kernel peak counters; ``assert_no_reclaim`` guards generated scripts.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence, runtime_checkable

from scripts.remote_workflow.jetson_pack.benchmark import atomic_write_text, utc_now_iso


def system_swap_snapshot() -> dict[str, int]:
    """System counters, with the clock interval of the read."""
    t = time.monotonic_ns()
    mem = {k.rstrip(":"): int(v) for k, v, *_ in
           (line.split() for line in Path("/proc/meminfo").read_text().splitlines())}
    vm = {k: int(v) for k, v in
          (line.split() for line in Path("/proc/vmstat").read_text().splitlines())}
    return dict(t_mono_ns=t, swap_free_bytes=mem["SwapFree"] * 1024,
                mem_available_bytes=mem["MemAvailable"] * 1024,
                pswpin=vm["pswpin"], pswpout=vm["pswpout"], oom_kill=vm["oom_kill"],
                read_ns=time.monotonic_ns() - t)


MEMORY_PROBE_SCHEMA_VERSION = "topic11-r2-memory-probe-v1"

KINDS = ("pilot", "verification", "run")
CANDIDATE_INTERVALS_MS = (10, 20, 50)
DEFAULT_PULSE_CPU_MIB = 128
DEFAULT_PULSE_GPU_MIB = 256
# Candidate defaults (NOT frozen formal values; stage 4 freezes them).
DEFAULT_MAX_BIAS_PCT = 5.0
DEFAULT_MIN_DETECTIONS = 3
DEFAULT_DETECT_FRACTION = 0.8

UNIFIED_MEMORY_NOTE = (
    "Jetson unified memory: process RSS and CUDA allocations overlap physical RAM; "
    "they must never be added, and system MemAvailable differences are not a "
    "single-process exclusive amount."
)

# ---------------------------------------------------------------------------
# Failure codes (analysis + sampler)
# ---------------------------------------------------------------------------

F_NO_SAMPLES = "NO_SAMPLES"
F_MISSING_FIELD = "MISSING_REQUIRED_FIELD"
F_PID_MISMATCH = "PID_MISMATCH"
F_SWAP_GROWTH = "SWAP_GROWTH"
F_VANISHED_NO_FINAL = "PROCESS_VANISHED_NO_FINAL_READ"
F_NO_FINAL = "NO_FINAL_READ"
F_READ_GAP = "READ_GAP"
F_INTERVAL_EXCEEDED = "INTERVAL_EXCEEDED"
F_NON_MONOTONIC = "NON_MONOTONIC_TIME"
F_HWM_DECREASED = "HWM_DECREASED"
F_SMAPS_MISSING = "SMAPS_MISSING_AT_BOUNDARY"
F_PHASES_INCOMPLETE = "PHASE_EVENTS_INCOMPLETE"
F_PHASE_PID = "PHASE_EVENT_PID_MISMATCH"
F_SAMPLER_ERROR = "SAMPLER_ERROR"
F_DUPLICATE_PID_REPEAT = "DUPLICATE_PID_REPEAT"
F_REPEAT_COUNT_MISMATCH = "REPEAT_COUNT_MISMATCH"
F_MISSING_OBSERVATION = "MISSING_REQUIRED_OBSERVATION"
F_PULSE_METADATA_MISMATCH = "PULSE_METADATA_MISMATCH"
F_PULSE_NOT_DETECTED = "PULSE_NOT_DETECTED"
F_INCREMENT_ERROR_EXCEEDED = "INCREMENT_ERROR_EXCEEDED"
F_RELEASE_NOT_VERIFIED = "RELEASE_NOT_VERIFIED"
F_GPU_ADAPTER_UNAVAILABLE = "GPU_ADAPTER_UNAVAILABLE"
F_MEM_RECOVERY_EXCEEDED = "MEM_RECOVERY_EXCEEDED"
F_TEMP_RECOVERY_EXCEEDED = "TEMP_RECOVERY_EXCEEDED"
F_SWAP_RECOVERY_EXCEEDED = "SWAP_RECOVERY_EXCEEDED"
F_MISSING_RECOVERY_BASELINE = "MISSING_RECOVERY_BASELINE"

W_PEAK_LOWER_BOUND = "PEAK_NOT_COVERED_BY_SAMPLING"
W_SMAPS_PARTIAL = "SMAPS_PARTIAL"
W_RU_MAXRSS = "RU_MAXRSS_INCONSISTENT"

REQUIRED_FIELDS = ("vm_rss_bytes", "vm_hwm_bytes", "threads", "mem_available_bytes", "swap_free_bytes")

# ---------------------------------------------------------------------------
# Phase vocabulary
# ---------------------------------------------------------------------------

PHASE_NAMES = (
    "process_start",
    "interpreter_ready",
    "framework_import",
    "frontend_ready",
    "device_init",
    "file_read_verify",
    "deserialize",
    "weight_transfer",
    "engine_context",
    "grid_bartlett_expand",
    "ready_for_input",
    "first_window_start",
    "first_window_end",
    "steady_start",
    "pre_exit",
)
MODEL_REQUIRED_PHASES = (
    "process_start",
    "ready_for_input",
    "first_window_start",
    "first_window_end",
    "steady_start",
    "pre_exit",
)
SHELL_REQUIRED_PHASES = ("process_start", "interpreter_ready", "pre_exit")
# Phases at which one smaps_rollup read is taken (target is between steps).
SMAPS_BOUNDARY_PHASES = (
    "interpreter_ready",
    "framework_import",
    "device_init",
    "ready_for_input",
    "first_window_end",
    "steady_start",
)
PULSE_PHASE_PREFIX = "pulse_"
EXTRA_PHASE_PREFIX = "x_"

# Tokens of forbidden reclaim / counter-reset operations.  They are built from
# fragments so this module's own source never contains the tokens as literals.
_RECLAIM_TOKENS = tuple(
    "".join(parts)
    for parts in (
        ("drop", "_caches"),
        ("compact", "_memory"),
        ("empty", "_cache"),
        ("malloc", "_trim"),
        ("clear", "_refs"),
        ("MADV", "_PAGEOUT"),
        ("MADV", "_DONTNEED"),
        ("vm.", "drop"),
        ("echo ", "3 >"),
    )
)

# Key fragments that would denote a forbidden RSS+CUDA sum or a naive net field.
FORBIDDEN_FIELD_FRAGMENTS = (
    "rss_plus",
    "plus_cuda",
    "cuda_plus",
    "rss_cuda",
    "cuda_rss",
    "combined",
    "unified_total",
    "total_memory",
    "net_memory",
    "net_rss",
    "net_mem",
    "minus",
    "delta_hwm",
    "hwm_delta",
    "hwm_diff",
    "maxrss_diff",
    "maxrss_delta",
    "shell_subtracted",
)

_MIB = 1024 * 1024


class MemoryProbeError(RuntimeError):
    """Base class for memory-probe errors."""


class PidBindingError(MemoryProbeError):
    """PID / start-time binding failed (missing process or PID reuse)."""


class ForbiddenReclaimError(MemoryProbeError):
    """A script or call attempted a forbidden cache-drop / reclaim operation."""


class ForbiddenFieldError(MemoryProbeError):
    """A record contains a field denoting a forbidden sum / subtraction."""


def assert_no_reclaim(text: str) -> None:
    """Raise if ``text`` (e.g. a generated script) contains a reclaim token."""
    low = text.lower()
    for tok in _RECLAIM_TOKENS:
        if tok.lower() in low:
            raise ForbiddenReclaimError(f"forbidden reclaim token {tok!r} in script/text")


def assert_no_forbidden_fields(obj: Any, *, _path: str = "") -> None:
    """Recursively reject keys that denote RSS+CUDA sums, net-memory subtraction or peak differences."""
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            lk = str(key).lower()
            for frag in FORBIDDEN_FIELD_FRAGMENTS:
                if frag in lk:
                    raise ForbiddenFieldError(f"forbidden field {_path}{key!r} (fragment {frag!r})")
            assert_no_forbidden_fields(value, _path=f"{_path}{key}.")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            assert_no_forbidden_fields(item, _path=f"{_path}{i}.")


# ---------------------------------------------------------------------------
# Evidence tag
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceTag:
    kind: str
    r2_id: str
    plan_id: str
    host: str

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        for name in ("r2_id", "plan_id", "host"):
            if not str(getattr(self, name)):
                raise ValueError(f"EvidenceTag.{name} must be non-empty")

    def as_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "r2_id": self.r2_id, "plan_id": self.plan_id, "host": self.host}


# ---------------------------------------------------------------------------
# /proc parsers
# ---------------------------------------------------------------------------

_KB_RE_CACHE: dict[str, "re.Pattern[str]"] = {}


def _kb_value(text: str, key: str) -> int | None:
    pat = _KB_RE_CACHE.get(key)
    if pat is None:
        pat = re.compile(rf"^{re.escape(key)}:\s+(\d+)\s*kB\s*$", re.MULTILINE)
        _KB_RE_CACHE[key] = pat
    m = pat.search(text)
    return int(m.group(1)) * 1024 if m else None


def _plain_int(text: str, key: str) -> int | None:
    m = re.search(rf"^{re.escape(key)}:\s+(\d+)\s*$", text, re.MULTILINE)
    return int(m.group(1)) if m else None


def parse_status(text: str) -> dict[str, int | None]:
    """VmRSS/VmHWM in bytes, Threads and Pid as integers (None when absent)."""
    return {
        "vm_rss_bytes": _kb_value(text, "VmRSS"),
        "vm_hwm_bytes": _kb_value(text, "VmHWM"),
        "threads": _plain_int(text, "Threads"),
        "status_pid": _plain_int(text, "Pid"),
    }


def parse_meminfo(text: str) -> dict[str, int | None]:
    return {
        "mem_available_bytes": _kb_value(text, "MemAvailable"),
        "swap_free_bytes": _kb_value(text, "SwapFree"),
        "swap_total_bytes": _kb_value(text, "SwapTotal"),
        "mem_total_bytes": _kb_value(text, "MemTotal"),
    }


def parse_smaps_rollup(text: str) -> dict[str, int | None]:
    return {"smaps_rss_bytes": _kb_value(text, "Rss"), "smaps_pss_bytes": _kb_value(text, "Pss")}


def parse_stat(text: str) -> dict[str, Any]:
    """Parse ``/proc/<pid>/stat``: pid, comm, state and field 22 (start time, clock ticks).

    ``comm`` may contain spaces and parentheses, so fields are split after the
    *last* ``)``.  Field 3 (state) is index 0 of the tail, field 22 index 19.
    """
    lp = text.find("(")
    rp = text.rfind(")")
    if lp < 0 or rp < lp:
        raise ValueError("malformed /proc/<pid>/stat")
    pid = int(text[:lp].strip())
    tail = text[rp + 1 :].split()
    if len(tail) < 20:
        raise ValueError(f"/proc/<pid>/stat has only {len(tail)} fields after comm")
    return {"pid": pid, "comm": text[lp + 1 : rp], "state": tail[0], "start_ticks": int(tail[19])}


def read_start_ticks(pid: int, proc_root: str | os.PathLike[str] = "/proc") -> int:
    """Return field 22 of ``/proc/<pid>/stat``; raise ``PidBindingError`` when unreadable."""
    path = Path(proc_root) / str(int(pid)) / "stat"
    try:
        stat = parse_stat(path.read_text(encoding="utf-8", errors="replace"))
        if stat["pid"] != int(pid) or stat["start_ticks"] <= 0:
            raise PidBindingError(f"invalid process identity in {path}")
        return int(stat["start_ticks"])
    except (OSError, ValueError) as exc:
        raise PidBindingError(f"cannot bind pid {pid}: {type(exc).__name__}: {exc}") from exc


def ru_maxrss_bytes() -> int | None:
    """Cross-check only.  Linux reports KiB, macOS bytes.  Never subtract two of these."""
    try:
        import resource  # POSIX only; lazy
    except ImportError:
        return None
    ru = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru * 1024 if sys.platform.startswith("linux") else ru


# ---------------------------------------------------------------------------
# Quantile helper (R-7), no numpy
# ---------------------------------------------------------------------------


def quantile_r7(values: Sequence[float], q: float) -> float | None:
    vs = sorted(float(v) for v in values)
    if not vs:
        return None
    if len(vs) == 1:
        return vs[0]
    h = (len(vs) - 1) * q
    lo = int(math.floor(h))
    hi = min(lo + 1, len(vs) - 1)
    return vs[lo] + (h - lo) * (vs[hi] - vs[lo])


def _mib(value: float | int | None) -> float | None:
    return None if value is None else float(value) / _MIB


def _to_int(v: Any) -> int | None:
    if v is None or v == "":
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return int(f) if math.isfinite(f) else None


def _truthy(v: Any) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes")


def _positive_int(value: Any) -> int | None:
    """Accept native integers and decimal CSV fields without float rounding."""
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= 19:
        value = int(value)
    return value if type(value) is int and 0 < value < 2**63 else None


def sample_coverage(row: Mapping[str, Any], begin_ns: int, end_ns: int) -> str:
    """Classify the complete read interval against a half-open observation window."""
    start = _positive_int(row.get("t_mono_ns"))
    duration = _positive_int(row.get("read_ns"))
    if (start is None or duration is None or start + duration >= 2**63
            or not 0 <= begin_ns < end_ns or not _truthy(row.get("pid_ok", 1))
            or _truthy(row.get("proc_gone")) or row.get("sampler_error")):
        return "invalid"
    if start >= end_ns or start + duration <= begin_ns:
        return "outside"
    return "complete" if begin_ns <= start and start + duration <= end_ns else "partial"


def coverage_counts(rows: Sequence[Mapping[str, Any]], begin_ns: int, end_ns: int) -> dict[str, int]:
    counts = dict(complete=0, partial=0, outside=0, invalid=0)
    for row in rows:
        counts[sample_coverage(row, begin_ns, end_ns)] += 1
    return counts


# ---------------------------------------------------------------------------
# rss_trace.csv
# ---------------------------------------------------------------------------

RSS_TRACE_COLUMNS = (
    "kind",
    "r2_id",
    "plan_id",
    "host",
    "pid",
    "start_ticks",
    "t_mono_ns",
    "requested_interval_ms",
    "actual_interval_ms",
    "proc_state",
    "pid_ok",
    "proc_gone",
    "final_read",
    "boundary_phase",
    "vm_rss_bytes",
    "vm_hwm_bytes",
    "threads",
    "smaps_attempted",
    "smaps_rss_bytes",
    "smaps_pss_bytes",
    "smaps_read_ns",
    "mem_total_bytes",
    "mem_available_bytes",
    "swap_total_bytes",
    "swap_free_bytes",
    "tj_c",
    "foreign_process_count",
    "read_ns",
    "missing",
    "sampler_error",
)


def _discover_tj_path(sysfs_root: str | os.PathLike[str]) -> Path | None:
    tz_root = Path(sysfs_root) / "class" / "thermal"
    if not tz_root.is_dir():
        return None
    for tz in sorted(tz_root.glob("thermal_zone*")):
        try:
            if (tz / "type").read_text(encoding="utf-8", errors="replace").strip() == "tj-thermal":
                temp = tz / "temp"
                if temp.is_file():
                    return temp
        except OSError:
            continue
    return None


def _read_tj_c(tj_path: str | os.PathLike[str] | None) -> float | None:
    if tj_path is None:
        return None
    try:
        raw = Path(tj_path).read_text(encoding="utf-8", errors="replace").strip()
        val = float(raw)
        return (val / 1000.0) if math.isfinite(val) else None
    except (OSError, ValueError):
        return None


def _count_foreign_processes(proc_root: Path, exclude_pids: set[int]) -> int | None:
    try:
        count = 0
        for entry in proc_root.iterdir():
            if entry.name.isdigit() and entry.is_dir():
                if int(entry.name) not in exclude_pids:
                    count += 1
        return count
    except OSError:
        return None


def read_process_snapshot(
    pid: int,
    *,
    proc_root: str | os.PathLike[str] = "/proc",
    expected_start_ticks: int | None,
    read_smaps: bool,
    clock_ns: Callable[[], int] = time.monotonic_ns,
    tj_path: str | os.PathLike[str] | None = None,
    sysfs_root: str | os.PathLike[str] | None = None,
    count_foreign_processes: bool = False,
    exclude_pids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """One external read of the target and UMA system fields.

    The read spans the first stat lookup through the final stat recheck,
    including status, meminfo, optional sensors and smaps_rollup. Processing
    and exporting the completed snapshot are outside the read interval.

    ``pid_ok`` is 0 when the start time (field 22) changed between the bind and
    this read, when the status ``Pid`` differs from the bound pid, or when the
    post-read stat re-check fails with an unexpected I/O / parse error.
    """
    root = Path(proc_root)
    pdir = root / str(int(pid))
    t0 = clock_ns()
    row: dict[str, Any] = {c: "" for c in RSS_TRACE_COLUMNS}
    row.update(pid=int(pid), t_mono_ns=t0, pid_ok=1, proc_gone=0, final_read=0, smaps_attempted=0)
    missing: list[str] = []
    sampler_errors: list[str] = []

    def _finish() -> dict[str, Any]:
        row["missing"] = ";".join(missing)
        row["sampler_error"] = ";".join(sampler_errors)
        row["read_ns"] = clock_ns() - t0
        return row

    try:
        stat = parse_stat((pdir / "stat").read_text(encoding="utf-8", errors="replace"))
    except FileNotFoundError:
        row["proc_gone"] = 1
        return _finish()
    except (OSError, ValueError) as exc:
        missing.append("stat")
        sampler_errors.append(f"stat:{type(exc).__name__}:{exc}")
        row["pid_ok"] = 0
        return _finish()
    row["proc_state"] = stat["state"]
    row["start_ticks"] = stat["start_ticks"]
    if stat["pid"] != int(pid):
        row["pid_ok"] = 0
        missing.append("stat_pid_mismatch")
        return _finish()
    if expected_start_ticks is not None and stat["start_ticks"] != int(expected_start_ticks):
        row["pid_ok"] = 0
        missing.append("start_ticks_changed")
        return _finish()
    if stat["state"] in ("Z", "X"):
        row["proc_gone"] = 1  # exited but not yet reaped: Vm* fields no longer exist
        return _finish()

    try:
        st = parse_status((pdir / "status").read_text(encoding="utf-8", errors="replace"))
    except FileNotFoundError:
        row["proc_gone"] = 1
        return _finish()
    except OSError as exc:
        st = {}
        missing.append("status")
        sampler_errors.append(f"status:{type(exc).__name__}:{exc}")
    if st.get("status_pid") is not None and st["status_pid"] != int(pid):
        row["pid_ok"] = 0
        missing.append("status_pid_mismatch")
    for key in ("vm_rss_bytes", "vm_hwm_bytes", "threads"):
        val = st.get(key)
        if val is None:
            if "status" not in missing:
                missing.append(key)
        else:
            row[key] = val

    try:
        mi = parse_meminfo((root / "meminfo").read_text(encoding="utf-8", errors="replace"))
    except OSError as exc:
        mi = {}
        missing.append("meminfo")
        sampler_errors.append(f"meminfo:{type(exc).__name__}:{exc}")
    for key in ("mem_available_bytes", "swap_free_bytes"):
        val = mi.get(key)
        if val is None:
            if "meminfo" not in missing:
                missing.append(key)
        else:
            row[key] = val
    for opt_key in ("mem_total_bytes", "swap_total_bytes"):
        val = mi.get(opt_key)
        if val is not None:
            row[opt_key] = val

    resolved_tj = Path(tj_path) if tj_path is not None else (_discover_tj_path(sysfs_root) if sysfs_root is not None else None)
    if resolved_tj is not None:
        tj_val = _read_tj_c(resolved_tj)
        if tj_val is not None:
            row["tj_c"] = round(tj_val, 3)

    if count_foreign_processes:
        excl = {int(pid), os.getpid()} if exclude_pids is None else {int(x) for x in exclude_pids} | {int(pid)}
        fc = _count_foreign_processes(root, excl)
        if fc is not None:
            row["foreign_process_count"] = fc

    if read_smaps:
        row["smaps_attempted"] = 1
        ts = clock_ns()
        try:
            sm = parse_smaps_rollup((pdir / "smaps_rollup").read_text(encoding="utf-8", errors="replace"))
        except OSError:
            sm = {}
            missing.append("smaps_rollup")
        row["smaps_read_ns"] = clock_ns() - ts
        for key in ("smaps_rss_bytes", "smaps_pss_bytes"):
            val = sm.get(key)
            if val is None:
                if "smaps_rollup" not in missing:
                    missing.append(key)
            else:
                row[key] = val

    # Re-check the binding after the reads (PID reuse mid-sample).
    try:
        stat2 = parse_stat((pdir / "stat").read_text(encoding="utf-8", errors="replace"))
        if stat2["pid"] != int(pid) or stat2["start_ticks"] != stat["start_ticks"]:
            row["pid_ok"] = 0
            missing.append("start_ticks_changed_during_read")
    except FileNotFoundError:
        pass  # exited during the read: the values above were read before exit
    except (OSError, ValueError) as exc:
        row["pid_ok"] = 0
        missing.append(f"stat_recheck_error:{type(exc).__name__}")
        sampler_errors.append(f"stat_recheck:{type(exc).__name__}:{exc}")
    return _finish()


def write_csv_rows(path: str | os.PathLike[str], columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> Path:
    """Atomic CSV write (tmp + fsync + os.replace via ``atomic_write_text``)."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n", extrasaction="raise")
    w.writeheader()
    for r in rows:
        w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in columns})
    atomic_write_text(path, buf.getvalue())
    return Path(path)


def load_rss_trace_csv(path: str | os.PathLike[str]) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_phase_events(path: str | os.PathLike[str]) -> tuple[list[dict[str, Any]], int]:
    """Read ``phase_events.jsonl``; returns (events, malformed_line_count).

    A trailing partial line (writer still active) is counted as malformed and skipped.
    """
    events: list[dict[str, Any]] = []
    bad = 0
    p = Path(path)
    if not p.is_file():
        return events, 0
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if not isinstance(ev, dict) or "phase" not in ev or "t_mono_ns" not in ev:
            bad += 1
            continue
        events.append(ev)
    return events, bad


# ---------------------------------------------------------------------------
# Target-side phase reporter
# ---------------------------------------------------------------------------


class PhaseReporter:
    """Append-only ``phase_events.jsonl`` writer for the *measured* process.

    Pure stdlib and cheap (one ``os.write`` of one JSON line per event).  Each line
    is ``{"t_mono_ns", "t_wall_utc", "pid", "phase", "detail"}``.  ``ru_maxrss``
    (cross-check only) is stored in ``detail.ru_maxrss_bytes_crosscheck_only``.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        pid: int | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        wall: Callable[[], str] = utc_now_iso,
        include_ru_maxrss: bool = True,
        strict: bool = True,
        evidence: EvidenceTag | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.pid = int(os.getpid() if pid is None else pid)
        self._clock = clock_ns
        self._wall = wall
        self._ru = include_ru_maxrss
        self._strict = strict
        self._evidence = evidence
        self._fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        self._closed = False

    @property
    def final_ack_path(self) -> Path:
        return final_ack_path_for(self.path)

    def emit(self, phase: str, **detail: Any) -> dict[str, Any]:
        if self._strict and not (
            phase in PHASE_NAMES or phase.startswith(PULSE_PHASE_PREFIX) or phase.startswith(EXTRA_PHASE_PREFIX)
        ):
            raise ValueError(f"unknown phase {phase!r}; use PHASE_NAMES or a 'x_' prefix")
        if self._closed:
            raise ValueError("PhaseReporter is closed")
        det = dict(detail)
        if self._ru:
            det.setdefault("ru_maxrss_bytes_crosscheck_only", ru_maxrss_bytes())
        if self._evidence is not None and phase == "process_start":
            det.setdefault("evidence", self._evidence.as_dict())
        ev = {
            "t_mono_ns": int(self._clock()),
            "t_wall_utc": self._wall(),
            "pid": self.pid,
            "phase": phase,
            "detail": det,
        }
        os.write(self._fd, (json.dumps(ev, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        return ev

    def pre_exit(self, *, ack_timeout_s: float = 2.0, poll_s: float = 0.005, **detail: Any) -> bool:
        """Emit ``pre_exit`` and wait (bounded) for the sampler's final-read ack file.

        Returns True when the ack appeared.  A False return means the final read was
        not confirmed; the analysis will then report ``NO_FINAL_READ``.
        """
        self.emit("pre_exit", **detail)
        ack = self.final_ack_path
        deadline = time.monotonic() + max(0.0, ack_timeout_s)
        while time.monotonic() < deadline:
            if ack.exists():
                return True
            time.sleep(poll_s)
        return ack.exists()

    def close(self) -> None:
        if not self._closed:
            os.close(self._fd)
            self._closed = True

    def __enter__(self) -> "PhaseReporter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def final_ack_path_for(phase_events_path: str | os.PathLike[str]) -> Path:
    p = Path(phase_events_path)
    return p.with_name(p.name + ".final_ack")


# ---------------------------------------------------------------------------
# Pre-import launch handshake barrier (Appendix A.2)
# ---------------------------------------------------------------------------


class LaunchHandshake:
    """Two-step atomic-file barrier ensuring observer PID+start_ticks attach before framework import.

    Protocol:
      1. Worker (pure stdlib, BEFORE importing torch/tensorrt/numpy) calls
         ``signal_ready(...)`` then blocks in ``wait_for_observer_attach(...)``.
      2. Observer calls ``wait_for_worker_ready(...)`` (or ``observer_attach_sampler(...)``),
         binds ``(pid, start_ticks)``, starts ``ProcessMemorySampler``, and calls
         ``confirm_observer_attached(...)``.
      3. Worker unblocks and ONLY THEN imports heavy frameworks.
    """

    def __init__(
        self,
        handshake_dir: str | os.PathLike[str],
        *,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self.dir = Path(handshake_dir)
        self.ready_path = self.dir / "worker_ready.json"
        self.attached_path = self.dir / "observer_attached.json"
        self._clock = clock_ns

    def signal_ready(
        self,
        *,
        pid: int | None = None,
        start_ticks: int | None = None,
        proc_root: str | os.PathLike[str] = "/proc",
    ) -> dict[str, Any]:
        """Worker-side step 1: publish PID and start_ticks before any heavy import."""
        self.dir.mkdir(parents=True, exist_ok=True)
        resolved_pid = int(os.getpid() if pid is None else pid)
        ticks = start_ticks
        if ticks is None:
            try:
                ticks = read_start_ticks(resolved_pid, proc_root)
            except PidBindingError:
                ticks = None
        payload = {
            "state": "WORKER_READY",
            "pid": resolved_pid,
            "start_ticks": ticks,
            "t_mono_ns": int(self._clock()),
            "t_wall_utc": utc_now_iso(),
        }
        atomic_write_text(self.ready_path, json.dumps(payload, sort_keys=True) + "\n")
        return payload

    def wait_for_worker_ready(
        self,
        *,
        expected_pid: int | None = None,
        timeout_s: float = 10.0,
        poll_s: float = 0.005,
    ) -> dict[str, Any]:
        """Observer-side step 1: wait for worker_ready.json and validate PID."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            if self.ready_path.is_file():
                try:
                    data = json.loads(self.ready_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    data = None
                if isinstance(data, dict) and data.get("state") == "WORKER_READY":
                    if expected_pid is not None and int(data.get("pid", -1)) != int(expected_pid):
                        raise PidBindingError(
                            f"handshake worker PID {data.get('pid')} != expected {expected_pid}"
                        )
                    return data
            if time.monotonic() >= deadline:
                raise MemoryProbeError(
                    f"pre-import handshake timed out after {timeout_s:.3f}s waiting for worker_ready"
                )
            time.sleep(poll_s)

    def confirm_observer_attached(
        self,
        *,
        pid: int,
        start_ticks: int,
        observer_pid: int | None = None,
    ) -> dict[str, Any]:
        """Observer-side step 2: atomically confirm PID+start_ticks attachment."""
        self.dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "state": "OBSERVER_ATTACHED",
            "pid": int(pid),
            "start_ticks": int(start_ticks),
            "observer_pid": int(os.getpid() if observer_pid is None else observer_pid),
            "t_mono_ns": int(self._clock()),
            "t_wall_utc": utc_now_iso(),
        }
        atomic_write_text(self.attached_path, json.dumps(payload, sort_keys=True) + "\n")
        return payload

    def wait_for_observer_attach(
        self,
        *,
        pid: int | None = None,
        expected_start_ticks: int | None = None,
        timeout_s: float = 10.0,
        poll_s: float = 0.005,
    ) -> dict[str, Any]:
        """Worker-side step 2: block until observer confirms PID+start_ticks attachment."""
        expected_pid = int(os.getpid() if pid is None else pid)
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            if self.attached_path.is_file():
                try:
                    data = json.loads(self.attached_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    data = None
                if isinstance(data, dict) and data.get("state") == "OBSERVER_ATTACHED":
                    if int(data.get("pid", -1)) != expected_pid:
                        raise PidBindingError(
                            f"observer attached to PID {data.get('pid')} != worker PID {expected_pid}"
                        )
                    if expected_start_ticks is not None and int(data.get("start_ticks", -1)) != int(expected_start_ticks):
                        raise PidBindingError(
                            f"observer attached start_ticks {data.get('start_ticks')} != {expected_start_ticks}"
                        )
                    return data
            if time.monotonic() >= deadline:
                raise MemoryProbeError(
                    f"pre-import handshake timed out after {timeout_s:.3f}s waiting for observer_attached"
                )
            time.sleep(poll_s)

    def observer_attach_sampler(
        self,
        sampler: "ProcessMemorySampler",
        *,
        timeout_s: float = 10.0,
        poll_s: float = 0.005,
    ) -> dict[str, Any]:
        """Observer helper: wait for worker ready, bind & start sampler, then unblock worker."""
        ready = self.wait_for_worker_ready(expected_pid=sampler.pid, timeout_s=timeout_s, poll_s=poll_s)
        worker_ticks = ready.get("start_ticks")
        sampler.start()
        assert sampler.start_ticks is not None
        if worker_ticks is not None and int(worker_ticks) != int(sampler.start_ticks):
            sampler.stop(final_read=False)
            raise PidBindingError(
                f"worker reported start_ticks {worker_ticks} != observer bound {sampler.start_ticks}"
            )
        attached = self.confirm_observer_attached(pid=sampler.pid, start_ticks=sampler.start_ticks)
        return {"worker_ready": ready, "observer_attached": attached}


# ---------------------------------------------------------------------------
# Observer-side sampler
# ---------------------------------------------------------------------------


class ProcessMemorySampler:
    """External sampler bound to ``(pid, start_ticks)``.

    Host this in the *observer* (parent) process, never in the target.  ``sample_once``
    is deterministic and used by the tests; ``start``/``stop`` run it in a thread at
    ``interval_ms`` with a drift-free schedule.  ``smaps_rollup`` is read (a) once at
    each ``SMAPS_BOUNDARY_PHASES`` event seen in ``phase_events_path`` (carried by the
    next regular sample), (b) every ``smaps_period_s`` seconds (0 disables), and
    (c) in the final read.  ``pre_exit`` in the phase events triggers the final read and
    then the ack file ``<phase_events>.final_ack`` that ``PhaseReporter.pre_exit`` waits for.
    """

    def __init__(
        self,
        pid: int,
        *,
        interval_ms: float = 20.0,
        proc_root: str | os.PathLike[str] = "/proc",
        expected_start_ticks: int | None = None,
        phase_events_path: str | os.PathLike[str] | None = None,
        smaps_period_s: float = 1.0,
        tag: EvidenceTag | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        tj_path: str | os.PathLike[str] | None = None,
        sysfs_root: str | os.PathLike[str] | None = None,
        count_foreign_processes: bool = False,
    ) -> None:
        if interval_ms <= 0:
            raise ValueError("interval_ms must be positive")
        self.pid = int(pid)
        self.interval_ms = float(interval_ms)
        self.proc_root = Path(proc_root)
        self.start_ticks: int | None = None if expected_start_ticks is None else int(expected_start_ticks)
        self._expected_given = expected_start_ticks is not None
        self.phase_events_path = None if phase_events_path is None else Path(phase_events_path)
        self.smaps_period_s = float(smaps_period_s)
        self.tag = tag
        self._clock = clock_ns
        self._tj_path = tj_path
        self._sysfs_root = sysfs_root
        self._count_foreign = bool(count_foreign_processes)
        self._rows: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pending_boundaries: list[str] = []
        self._events_offset = 0
        self._partial = b""
        self._last_smaps_ns: int | None = None
        self._last_regular_ns: int | None = None
        self._first_read = threading.Event()
        self._final_done = False
        self._terminal = False
        self.error: str | None = None
        self.errors: list[str] = []
        self.malformed_event_lines: int = 0

    def _record_error(self, msg: str) -> None:
        with self._lock:
            self.errors.append(msg)
            if self.error is None:
                self.error = msg

    # -- binding -------------------------------------------------------
    def bind(self) -> int:
        """Bind to the current start time (or verify the one supplied by the launcher)."""
        ticks = read_start_ticks(self.pid, self.proc_root)
        if self._expected_given and self.start_ticks != ticks:
            raise PidBindingError(
                f"pid {self.pid} start time {ticks} != expected {self.start_ticks}: PID reused or wrong process"
            )
        self.start_ticks = ticks
        return ticks

    # -- phase event tail ---------------------------------------------
    def _poll_phase_events(self) -> bool:
        """Returns True when ``pre_exit`` has been observed."""
        if self.phase_events_path is None:
            return False
        try:
            with self.phase_events_path.open("rb") as f:
                f.seek(self._events_offset)
                chunk = f.read()
        except FileNotFoundError:
            return False
        except OSError as exc:
            self._record_error(f"phase_events_read:{type(exc).__name__}:{exc}")
            return False
        if not chunk:
            return False
        data = self._partial + chunk
        lines = data.split(b"\n")
        self._partial = lines.pop()  # incomplete tail (may be empty)
        self._events_offset += len(chunk)
        pre_exit = False
        for raw in lines:
            if not raw.strip():
                continue
            try:
                ev = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError:
                self.malformed_event_lines += 1
                continue
            phase = str(ev.get("phase", ""))
            if phase in SMAPS_BOUNDARY_PHASES:
                self._pending_boundaries.append(phase)
            if phase == "pre_exit":
                pre_exit = True
        return pre_exit

    # -- sampling ------------------------------------------------------
    def _append(self, row: dict[str, Any]) -> dict[str, Any]:
        row["requested_interval_ms"] = self.interval_ms
        if self.tag is not None:
            row.update(self.tag.as_dict())
        with self._lock:
            if not row.get("final_read"):
                if self._last_regular_ns is not None:
                    row["actual_interval_ms"] = (int(row["t_mono_ns"]) - self._last_regular_ns) / 1e6
                self._last_regular_ns = int(row["t_mono_ns"])
            self._rows.append(row)
            self._first_read.set()
        return row

    def sample_once(self, *, read_smaps: bool | None = None, boundary_phase: str = "", final: bool = False) -> dict[str, Any]:
        """Take one sample now and append it to the trace."""
        now = self._clock()
        if read_smaps is None:
            due = (
                self.smaps_period_s > 0
                and (self._last_smaps_ns is None or (now - self._last_smaps_ns) >= self.smaps_period_s * 1e9)
            )
            read_smaps = bool(self._pending_boundaries) or due
        if self._pending_boundaries and not boundary_phase:
            # one smaps read per tick covers every boundary queued since the last tick
            boundary_phase = ";".join(self._pending_boundaries)
            del self._pending_boundaries[:]
        row = read_process_snapshot(
            self.pid,
            proc_root=self.proc_root,
            expected_start_ticks=self.start_ticks,
            read_smaps=bool(read_smaps or final),
            clock_ns=self._clock,
            tj_path=self._tj_path,
            sysfs_root=self._sysfs_root,
            count_foreign_processes=self._count_foreign,
        )
        if row.get("sampler_error"):
            self._record_error(str(row["sampler_error"]))
        if row["smaps_attempted"]:
            self._last_smaps_ns = int(row["t_mono_ns"])
        row["boundary_phase"] = boundary_phase
        row["final_read"] = 1 if final else 0
        self._append(row)
        if row["proc_gone"] or not row["pid_ok"]:
            self._terminal = True
        return row

    def final_read(self) -> dict[str, Any] | None:
        """Mandatory last full read (status + meminfo + smaps_rollup) before target exit."""
        if self._final_done:
            return None
        row = self.sample_once(read_smaps=True, final=True, boundary_phase="final")
        self._final_done = True
        if self.phase_events_path is not None and not row["proc_gone"] and row["pid_ok"]:
            try:
                atomic_write_text(final_ack_path_for(self.phase_events_path), json.dumps({"t_mono_ns": row["t_mono_ns"]}))
            except OSError as exc:  # pragma: no cover - environment dependent
                self._record_error(f"final_ack_write:{type(exc).__name__}:{exc}")
        return row

    def _run(self) -> None:
        try:
            interval_ns = int(self.interval_ms * 1e6)
            next_t = self._clock()
            while not self._stop.is_set() and not self._terminal:
                if self._poll_phase_events() and not self._final_done:
                    self.final_read()
                    break  # Never sample a zombie after acknowledging pre_exit.
                if self._terminal:
                    break
                self.sample_once()
                next_t += interval_ns
                now = self._clock()
                if next_t <= now:
                    next_t = now  # behind schedule: do not burst; the gap is visible in the trace
                else:
                    self._stop.wait((next_t - now) / 1e9)
        except Exception as exc:  # noqa: BLE001 - never silently kill the sampler thread
            self._record_error(f"sampler_thread:{type(exc).__name__}:{exc}")
            self._terminal = True
            self._first_read.set()  # release the startup barrier on an immediate failure

    def start(self) -> "ProcessMemorySampler":
        self.bind()
        self._thread = threading.Thread(target=self._run, name="r2-memory-sampler", daemon=True)
        self._thread.start()
        # An observer handshake must mean the sampler has actually read the
        # process, even if the worker's startup phase is very short.
        if not self._first_read.wait(timeout=5.0) or self.error or self._terminal:
            self._stop.set()
            raise MemoryProbeError(self.error or "observer failed to acquire first live memory sample")
        return self

    def stop(self, *, final_read: bool = True, timeout_s: float = 5.0) -> list[dict[str, Any]]:
        """Stop the thread.  ``final_read=True`` takes the mandatory last read when still alive."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout_s)
        if final_read and not self._final_done and not self._terminal:
            self.final_read()
        return self.rows()

    def rows(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._rows]

    def write_trace_csv(self, path: str | os.PathLike[str]) -> Path:
        return write_csv_rows(path, RSS_TRACE_COLUMNS, self.rows())


# ---------------------------------------------------------------------------
# Trace analysis
# ---------------------------------------------------------------------------


def _phase_of(t: int, events: Sequence[Mapping[str, Any]]) -> str:
    cur = "before_first_event"
    for ev in events:
        if int(ev["t_mono_ns"]) <= t:
            cur = str(ev["phase"])
        else:
            break
    return cur


def _to_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def analyze_trace(
    rss_trace: Sequence[Mapping[str, Any]],
    phase_events: Sequence[Mapping[str, Any]],
    *,
    requested_interval_ms: float | None = None,
    expected_pid: int | None = None,
    expected_start_ticks: int | None = None,
    required_phases: Sequence[str] = MODEL_REQUIRED_PHASES,
    interval_tolerance: float = 2.0,
    gap_factor: float = 10.0,
    swap_growth_tolerance_bytes: int = 1 * _MIB,
    ru_maxrss_tolerance: float = 0.10,
    sampler_error: str | None = None,
) -> dict[str, Any]:
    """Derive the memory summary of one process from its external trace and phase events.

    Returns ``{"ok", "failures", "warnings", ...}``.  ``failures`` are dicts with a
    ``code`` (module constants ``F_*``) and a ``detail``.  The summary keeps the
    whole-run high-water mark (``vmhwm_final_bytes``) and the sampled per-phase
    maxima in *separate* keys; a per-phase cumulative VmHWM is never differenced.
    """
    failures: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    def fail(code: str, detail: Any) -> None:
        failures.append({"code": code, "detail": detail})

    def warn(code: str, detail: Any) -> None:
        warnings.append({"code": code, "detail": detail})

    events = sorted((dict(e) for e in phase_events), key=lambda e: int(e["t_mono_ns"]))
    rows = [dict(r) for r in rss_trace]
    out: dict[str, Any] = {
        "schema_version": MEMORY_PROBE_SCHEMA_VERSION,
        "n_rows": len(rows),
        "unified_memory_note": UNIFIED_MEMORY_NOTE,
    }
    if sampler_error:
        fail(F_SAMPLER_ERROR, {"source": "sampler", "error": str(sampler_error)})
    row_sampler_errors = [
        {"t_mono_ns": int(r["t_mono_ns"]), "error": str(r.get("sampler_error", ""))}
        for r in rows
        if str(r.get("sampler_error", "")).strip()
    ]
    if row_sampler_errors:
        fail(F_SAMPLER_ERROR, {"source": "snapshot", "count": len(row_sampler_errors), "first": row_sampler_errors[0]})
    if not rows:
        fail(F_NO_SAMPLES, "empty rss trace")
        return _finish_analysis(out, failures, warnings)

    pid = expected_pid if expected_pid is not None else _to_int(rows[0].get("pid"))
    out["pid"] = pid

    # Time order
    ts = [int(r["t_mono_ns"]) for r in rows]
    if any(b < a for a, b in zip(ts, ts[1:])):
        fail(F_NON_MONOTONIC, "t_mono_ns decreases")

    # Phase event pid consistency
    ev_pids = {_to_int(e.get("pid")) for e in events}
    if pid is not None and ev_pids and ev_pids != {pid}:
        fail(F_PHASE_PID, {"expected": pid, "seen": sorted(p for p in ev_pids if p is not None)})

    # PID binding
    bad_pid = [r for r in rows if not _truthy(r.get("pid_ok", 1)) or (expected_pid is not None and _to_int(r.get("pid")) != expected_pid)]
    if bad_pid:
        fail(F_PID_MISMATCH, {"n_rows": len(bad_pid), "first_t_mono_ns": int(bad_pid[0]["t_mono_ns"]), "missing": bad_pid[0].get("missing", "")})

    gone = [r for r in rows if _truthy(r.get("proc_gone"))]
    live = [r for r in rows if not _truthy(r.get("proc_gone")) and _truthy(r.get("pid_ok", 1))]
    ticks = {_positive_int(r.get("start_ticks")) for r in live}
    if (len(ticks) > 1 or (expected_start_ticks is not None and ticks != {expected_start_ticks})
            or any(_to_int(r.get("pid")) != pid for r in live)):
        fail(F_PID_MISMATCH, "inconsistent PID or start_ticks")
    invalid_reads = [r for r in live if sample_coverage(r, 0, 2**63) == "invalid"]
    if invalid_reads:
        fail(F_MISSING_FIELD, {"invalid_read_interval": len(invalid_reads)})
        live = [r for r in live if sample_coverage(r, 0, 2**63) != "invalid"]
    regular = [r for r in live if not _truthy(r.get("final_read"))]
    finals = [r for r in live if _truthy(r.get("final_read"))]

    # Required fields
    miss_counts: dict[str, int] = {}
    for r in live:
        for f in REQUIRED_FIELDS:
            if _to_int(r.get(f)) is None:
                miss_counts[f] = miss_counts.get(f, 0) + 1
    if miss_counts:
        fail(F_MISSING_FIELD, miss_counts)

    # smaps at boundaries
    attempted = [r for r in live if _truthy(r.get("smaps_attempted"))]
    smaps_missing = [r for r in attempted if _to_int(r.get("smaps_rss_bytes")) is None or _to_int(r.get("smaps_pss_bytes")) is None]
    boundary_missing = [r for r in smaps_missing if str(r.get("boundary_phase", "")) or _truthy(r.get("final_read"))]
    if boundary_missing:
        fail(F_SMAPS_MISSING, {"n_rows": len(boundary_missing), "phases": sorted({str(r.get("boundary_phase", "")) or "final" for r in boundary_missing})})
    elif smaps_missing:
        warn(W_SMAPS_PARTIAL, {"attempted": len(attempted), "missing": len(smaps_missing)})

    # Final read / vanish / OOM
    valid_finals = [r for r in finals if all(_to_int(r.get(f)) is not None for f in REQUIRED_FIELDS)]
    last_phase = str(events[-1]["phase"]) if events else None
    if gone and not valid_finals:
        fail(
            F_VANISHED_NO_FINAL,
            {"last_phase": last_phase, "oom_suspected": last_phase != "pre_exit", "note": "check kernel log for OOM; no final read exists"},
        )
    elif not valid_finals:
        fail(F_NO_FINAL, {"last_phase": last_phase})

    # Required phases
    present = {str(e["phase"]) for e in events}
    absent = [p for p in required_phases if p not in present]
    if absent:
        fail(F_PHASES_INCOMPLETE, {"missing_phases": absent})

    # Swap growth and full UMA system fields
    swaps = [(_to_int(r.get("swap_free_bytes")), int(r["t_mono_ns"])) for r in live if _to_int(r.get("swap_free_bytes")) is not None]
    if swaps:
        first = swaps[0][0]
        lowest = min(s for s, _ in swaps)
        growth = first - lowest
        out["swap_free_first_bytes"] = first
        out["swap_free_min_bytes"] = lowest
        out["swap_free_last_bytes"] = swaps[-1][0]
        out["swap_free_shift_bytes"] = swaps[-1][0] - first
        if growth > swap_growth_tolerance_bytes:
            fail(F_SWAP_GROWTH, {"swap_used_increase_bytes": growth, "tolerance_bytes": swap_growth_tolerance_bytes})
    mems = [_to_int(r.get("mem_available_bytes")) for r in live if _to_int(r.get("mem_available_bytes")) is not None]
    if mems:
        out["mem_available_first_bytes"] = mems[0]
        out["mem_available_min_bytes"] = min(mems)
        out["mem_available_last_bytes"] = mems[-1]
        out["mem_available_shift_bytes"] = mems[-1] - mems[0]
    mem_totals = [_to_int(r.get("mem_total_bytes")) for r in live if _to_int(r.get("mem_total_bytes")) is not None]
    if mem_totals:
        out["mem_total_bytes"] = mem_totals[0]
    swap_totals = [_to_int(r.get("swap_total_bytes")) for r in live if _to_int(r.get("swap_total_bytes")) is not None]
    if swap_totals:
        out["swap_total_bytes"] = swap_totals[0]
    tjs = [_to_float(r.get("tj_c")) for r in live if _to_float(r.get("tj_c")) is not None]
    if tjs:
        out["tj_c_first"] = tjs[0]
        out["tj_c_max"] = max(tjs)
        out["tj_c_last"] = tjs[-1]
        out["tj_c_shift"] = tjs[-1] - tjs[0]
    fprocs = [_to_int(r.get("foreign_process_count")) for r in live if _to_int(r.get("foreign_process_count")) is not None]
    if fprocs:
        out["foreign_process_count_first"] = fprocs[0]
        out["foreign_process_count_max"] = max(fprocs)
        out["foreign_process_count_last"] = fprocs[-1]

    # VmHWM monotone
    hwms = [_to_int(r.get("vm_hwm_bytes")) for r in live if _to_int(r.get("vm_hwm_bytes")) is not None]
    if any(b < a for a, b in zip(hwms, hwms[1:])):
        fail(F_HWM_DECREASED, "VmHWM decreased between consecutive reads")

    # Sampling cadence (regular rows only)
    req = requested_interval_ms
    if req is None:
        req_vals = [float(r["requested_interval_ms"]) for r in rows if str(r.get("requested_interval_ms", "")) != ""]
        req = req_vals[0] if req_vals else None
    rts = [int(r["t_mono_ns"]) for r in regular]
    gaps_ms = [(b - a) / 1e6 for a, b in zip(rts, rts[1:])]
    reads_ns = [int(r["read_ns"]) for r in live if str(r.get("read_ns", "")) != ""]
    sampling: dict[str, Any] = {
        "requested_interval_ms": req,
        "n_regular_rows": len(regular),
        "actual_interval_median_ms": quantile_r7(gaps_ms, 0.5),
        "actual_interval_p95_ms": quantile_r7(gaps_ms, 0.95),
        "actual_interval_max_ms": max(gaps_ms) if gaps_ms else None,
        "read_ns_median": quantile_r7(reads_ns, 0.5),
        "read_ns_p95": quantile_r7(reads_ns, 0.95),
        "smaps_attempted": len(attempted),
        "smaps_missing": len(smaps_missing),
        "smaps_read_ns_max": max((int(r["smaps_read_ns"]) for r in attempted if str(r.get("smaps_read_ns", "")) != ""), default=None),
    }
    out["sampling"] = sampling
    if req and gaps_ms:
        p95 = sampling["actual_interval_p95_ms"]
        if p95 is not None and p95 > req * interval_tolerance:
            fail(F_INTERVAL_EXCEEDED, {"requested_ms": req, "actual_p95_ms": p95, "tolerance_factor": interval_tolerance})
        if max(gaps_ms) > req * gap_factor:
            big = [g for g in gaps_ms if g > req * gap_factor]
            fail(F_READ_GAP, {"requested_ms": req, "max_gap_ms": max(gaps_ms), "n_gaps": len(big), "gap_factor": gap_factor})

    # Peaks: whole-run high-water vs sampled maxima, kept separate
    rss_all = [_to_int(r.get("vm_rss_bytes")) for r in live if _to_int(r.get("vm_rss_bytes")) is not None]
    sampled_max = max(rss_all) if rss_all else None
    vmhwm_final = None
    if valid_finals:
        vmhwm_final = _to_int(valid_finals[-1].get("vm_hwm_bytes"))
    elif hwms:
        vmhwm_final = hwms[-1]
    out["vmhwm_final_bytes"] = vmhwm_final
    out["sampled_rss_max_bytes"] = sampled_max
    if vmhwm_final is not None and sampled_max is not None:
        gap = max(0, vmhwm_final - sampled_max)
        not_covered = gap > 0
        out["peak_coverage"] = {
            "vmhwm_final_bytes": vmhwm_final,
            "sampled_rss_max_bytes": sampled_max,
            "unobserved_gap_bytes": gap,
            "peak_not_covered_by_sampling": not_covered,
            "statement": (
                "sampling lower bound: the true transient peak is at least the sampled maximum; "
                "whole-run VmHWM is the kernel high-water mark but cannot be attributed to a phase"
                if not_covered
                else "sampled maximum equals the kernel high-water mark at the final read"
            ),
        }
        if not_covered:
            warn(W_PEAK_LOWER_BOUND, {"unobserved_gap_bytes": gap})

    # Per-phase sampled maxima
    phase_stats: dict[str, dict[str, Any]] = {}
    boundaries = [int(e["t_mono_ns"]) for e in events]
    crossing = []
    for r in regular + finals:
        rss = _to_int(r.get("vm_rss_bytes"))
        if rss is None:
            continue
        if any(int(r["t_mono_ns"]) < b < int(r["t_mono_ns"]) + int(r["read_ns"]) for b in boundaries):
            crossing.append(int(r["t_mono_ns"]))
            continue
        ph = _phase_of(int(r["t_mono_ns"]), events)
        st = phase_stats.setdefault(ph, {"n_samples": 0, "rss_max_bytes": 0, "rss_first_t_mono_ns": int(r["t_mono_ns"])})
        st["n_samples"] += 1
        st["rss_max_bytes"] = max(st["rss_max_bytes"], rss)
        st["rss_last_t_mono_ns"] = int(r["t_mono_ns"])
        hw = _to_int(r.get("vm_hwm_bytes"))
        if hw is not None:
            st["cumulative_vmhwm_at_phase_last_sample_bytes"] = hw  # cumulative; never differenced
    for st in phase_stats.values():
        st["rss_max_mib"] = _mib(st["rss_max_bytes"])
        st["rss_max_is_sampling_lower_bound"] = True
    out["phase_sampled_max"] = phase_stats
    out["partial_phase_read_starts_ns"] = crossing

    ev_t: dict[str, int] = {}  # first occurrence of each phase wins
    for e in events:
        ev_t.setdefault(str(e["phase"]), int(e["t_mono_ns"]))
    t_ready = ev_t.get("ready_for_input")
    # Startup includes observations while the worker waits for observer attach.
    start_rows = [r for r in live if t_ready is not None and sample_coverage(r, 0, t_ready) == "complete"
                  and _to_int(r.get("vm_rss_bytes")) is not None]
    out["startup_coverage"] = coverage_counts(rows, 0, t_ready) if t_ready is not None else None
    out["startup_max_is_sampling_lower_bound"] = True
    out["startup_sampled_max_bytes"] = max((_to_int(r["vm_rss_bytes"]) for r in start_rows), default=None)
    if "ready_for_input" in required_phases and not start_rows:
        fail(F_NO_SAMPLES, "no complete startup read")

    # Steady state (incorporates both regular samples and finals, plus smaps_rollup RSS/PSS)
    t_steady = ev_t.get("steady_start")
    t_pre = ev_t.get("pre_exit")
    steady: dict[str, Any] | None = None
    if t_steady is not None and t_pre is not None:
        out["steady_coverage"] = coverage_counts(rows, t_steady, t_pre)
        srows = sorted(
            (
                r
                for r in (regular + finals)
                if sample_coverage(r, t_steady, t_pre) == "complete"
                and _to_int(r.get("vm_rss_bytes")) is not None
            ),
            key=lambda r: int(r["t_mono_ns"]),
        )
        vals = [_to_int(r["vm_rss_bytes"]) for r in srows]
        if vals:
            smaps_rss = [_to_int(r["smaps_rss_bytes"]) for r in srows if _to_int(r.get("smaps_rss_bytes")) is not None]
            smaps_pss = [_to_int(r["smaps_pss_bytes"]) for r in srows if _to_int(r.get("smaps_pss_bytes")) is not None]
            steady = {
                "n_samples": len(vals),
                "n_regular_samples": sum(1 for r in srows if not _truthy(r.get("final_read"))),
                "includes_final_read": any(_truthy(r.get("final_read")) for r in srows),
                "rss_median_bytes": quantile_r7(vals, 0.5),
                "rss_p95_bytes": quantile_r7(vals, 0.95),
                "rss_sampled_peak_bytes": max(vals),
                "rss_last_bytes": vals[-1],
                "smaps_n_samples": len(smaps_rss),
                "smaps_rss_median_bytes": quantile_r7(smaps_rss, 0.5) if smaps_rss else None,
                "smaps_rss_p95_bytes": quantile_r7(smaps_rss, 0.95) if smaps_rss else None,
                "smaps_rss_last_bytes": smaps_rss[-1] if smaps_rss else None,
                "smaps_pss_median_bytes": quantile_r7(smaps_pss, 0.5) if smaps_pss else None,
                "smaps_pss_p95_bytes": quantile_r7(smaps_pss, 0.95) if smaps_pss else None,
                "smaps_pss_last_bytes": smaps_pss[-1] if smaps_pss else None,
            }
    out["steady_state"] = steady
    # A fixed-size inference burst can finish before the end of the observation.
    # Keep the full steady interval and report the active subset independently.
    active_end = ev_t.get("x_active_end")
    if active_end is not None:
        if t_steady is None or t_pre is None or not t_steady < active_end <= t_pre:
            fail(F_NO_SAMPLES, "invalid active observation bounds")
        else:
            active = [int(r["vm_rss_bytes"]) for r in regular + finals
                      if sample_coverage(r, t_steady, active_end) == "complete"
                      and _to_int(r.get("vm_rss_bytes")) is not None]
            out["active_burst"] = {
                "duration_ns": active_end - t_steady,
                "post_burst_ns": t_pre - active_end,
                "complete": len(active),
                "rss_median_bytes": quantile_r7(active, 0.5) if active else None,
                "rss_p95_bytes": quantile_r7(active, 0.95) if active else None,
            }
    if "steady_start" in required_phases and steady is None:
        fail(F_NO_SAMPLES, "no complete steady read")

    last_rss = [_to_int(r.get("vm_rss_bytes")) for r in (valid_finals or live) if _to_int(r.get("vm_rss_bytes")) is not None]
    out["rss_last_bytes"] = last_rss[-1] if last_rss else None
    out["threads_max"] = max((_to_int(r.get("threads")) for r in live if _to_int(r.get("threads")) is not None), default=None)
    out["smaps_last"] = {
        "rss_bytes": next((_to_int(r["smaps_rss_bytes"]) for r in reversed(attempted) if _to_int(r.get("smaps_rss_bytes")) is not None), None),
        "pss_bytes": next((_to_int(r["smaps_pss_bytes"]) for r in reversed(attempted) if _to_int(r.get("smaps_pss_bytes")) is not None), None),
    }

    # ru_maxrss cross-check (informational only)
    ru_vals = [
        _to_int(e.get("detail", {}).get("ru_maxrss_bytes_crosscheck_only")) for e in events if isinstance(e.get("detail"), Mapping)
    ]
    ru_vals = [v for v in ru_vals if v is not None]
    if ru_vals and vmhwm_final:
        ru_last = ru_vals[-1]
        rel = abs(ru_last - vmhwm_final) / float(vmhwm_final)
        out["ru_maxrss_crosscheck"] = {
            "ru_maxrss_last_event_bytes": ru_last,
            "vmhwm_final_bytes": vmhwm_final,
            "relative_gap": rel,
            "used_for_phase_peaks": False,
        }
        if rel > ru_maxrss_tolerance:
            warn(W_RU_MAXRSS, {"relative_gap": rel})
    else:
        out["ru_maxrss_crosscheck"] = None

    return _finish_analysis(out, failures, warnings)


def _finish_analysis(out: dict[str, Any], failures: list[dict[str, Any]], warnings: list[dict[str, Any]]) -> dict[str, Any]:
    out["failures"] = failures
    out["warnings"] = warnings
    out["failure_codes"] = sorted({f["code"] for f in failures})
    out["warning_codes"] = sorted({w["code"] for w in warnings})
    out["ok"] = not failures
    assert_no_forbidden_fields(out)
    return out


def phase_durations_ms(phase_events: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Milliseconds from the previous event to each event (first occurrence), plus derived spans."""
    evs = sorted((dict(e) for e in phase_events), key=lambda e: int(e["t_mono_ns"]))
    out: dict[str, float] = {}
    prev: int | None = None
    first: dict[str, int] = {}
    for e in evs:
        t = int(e["t_mono_ns"])
        ph = str(e["phase"])
        first.setdefault(ph, t)
        if prev is not None and f"{ph}_since_prev_ms" not in out:
            out[f"{ph}_since_prev_ms"] = (t - prev) / 1e6
        prev = t
    if "process_start" in first and "ready_for_input" in first:
        out["startup_to_ready_ms"] = (first["ready_for_input"] - first["process_start"]) / 1e6
    if "first_window_start" in first and "first_window_end" in first:
        out["first_window_ms"] = (first["first_window_end"] - first["first_window_start"]) / 1e6
    if "process_start" in first and "first_window_end" in first:
        out["process_start_to_first_scalar_ms"] = (first["first_window_end"] - first["process_start"]) / 1e6
    return out


# ---------------------------------------------------------------------------
# Pulse calibration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PulseSpec:
    kind: str  # "cpu_page_write" | "gpu_write"
    size_bytes: int
    hold_ms: int
    repeat_index: int
    pre_idle_ms: int = 500
    post_idle_ms: int = 500
    page_bytes: int = 4096

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "size_bytes": self.size_bytes,
            "size_mib": self.size_bytes / _MIB,
            "hold_ms": self.hold_ms,
            "repeat_index": self.repeat_index,
            "pre_idle_ms": self.pre_idle_ms,
            "post_idle_ms": self.post_idle_ms,
            "page_bytes": self.page_bytes,
        }


_CPU_PULSE_TEMPLATE = '''\
import json, os, sys, time
EVENTS = {events!r}
ACK = EVENTS + ".final_ack"
SIZE = {size}
PAGE = {page}
HOLD_NS = {hold_ns}
PRE_S = {pre_s}
POST_S = {post_s}
PID = os.getpid()
fd = os.open(EVENTS, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
def emit(phase, **detail):
    ev = {{"t_mono_ns": time.monotonic_ns(), "t_wall_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "pid": PID, "phase": phase, "detail": detail}}
    os.write(fd, (json.dumps(ev) + "\\n").encode("utf-8"))
emit("process_start")
emit("interpreter_ready")
time.sleep(PRE_S)
emit("pulse_alloc_begin", size_bytes=SIZE)
buf = bytearray(SIZE)
for off in range(0, SIZE, PAGE):
    buf[off] = 1
emit("pulse_hold_begin", size_bytes=SIZE)
t_end = time.monotonic_ns() + HOLD_NS
while time.monotonic_ns() < t_end:
    time.sleep(0.0005)
emit("pulse_release")
del buf
emit("pulse_release_done")
time.sleep(POST_S)
emit("pre_exit")
deadline = time.monotonic() + 2.0
while time.monotonic() < deadline and not os.path.exists(ACK):
    time.sleep(0.005)
os.close(fd)
if not os.path.exists(ACK):
    sys.exit(2)
'''


# ---------------------------------------------------------------------------
# GPU Pulse Adapter protocol + real CUDA & simulated offline adapters
# ---------------------------------------------------------------------------


@runtime_checkable
class GpuPulseAdapter(Protocol):
    """Pluggable GPU 256 MiB write-pulse device adapter."""

    @property
    def adapter_name(self) -> str: ...

    def is_available(self) -> bool: ...

    def device_info(self) -> dict[str, Any]: ...

    def snapshot(self) -> dict[str, int | None]: ...

    def allocate_and_write(self, size_bytes: int, *, fill_value: float = 1.0) -> int: ...

    def release(self, token: int, *, clear_cache: bool = True) -> dict[str, dict[str, int | None]]: ...


class TorchCudaGpuPulseAdapter:
    """Real CUDA GPU pulse adapter with lazy ``torch`` import (never imported at module top-level)."""

    def __init__(self, device: str = "cuda:0", *, clear_cache_on_release: bool = True) -> None:
        self.device = str(device)
        self.clear_cache_on_release = bool(clear_cache_on_release)
        self._allocations: dict[int, Any] = {}
        self._next_token = 1

    @property
    def adapter_name(self) -> str:
        return "torch_cuda"

    @staticmethod
    def _import_torch() -> Any:
        try:
            import torch  # lazy: module top-level remains pure stdlib
        except ImportError as exc:
            raise MemoryProbeError("torch is required for TorchCudaGpuPulseAdapter") from exc
        return torch

    def is_available(self) -> bool:
        try:
            torch = self._import_torch()
        except MemoryProbeError:
            return False
        return bool(torch.cuda.is_available())

    def device_info(self) -> dict[str, Any]:
        torch = self._import_torch()
        if not torch.cuda.is_available():
            return {"adapter": self.adapter_name, "device": self.device, "cuda_available": False}
        dev = torch.device(self.device)
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        return {
            "adapter": self.adapter_name,
            "device": self.device,
            "cuda_available": True,
            "device_name": str(props.name),
            "cuda_device_capacity_bytes": int(props.total_memory),
        }

    def snapshot(self) -> dict[str, int | None]:
        torch = self._import_torch()
        dev = torch.device(self.device)
        torch.cuda.synchronize(dev)
        free_b: int | None = None
        try:
            free_raw, _tot_raw = torch.cuda.mem_get_info(dev)
            free_b = int(free_raw)
        except Exception:  # noqa: BLE001
            free_b = None
        return {
            "allocated_bytes": int(torch.cuda.memory_allocated(dev)),
            "reserved_bytes": int(torch.cuda.memory_reserved(dev)),
            "max_allocated_bytes": int(torch.cuda.max_memory_allocated(dev)),
            "max_reserved_bytes": int(torch.cuda.max_memory_reserved(dev)),
            "device_free_bytes": free_b,
        }

    def allocate_and_write(self, size_bytes: int, *, fill_value: float = 1.0) -> int:
        if size_bytes <= 0:
            raise ValueError(f"size_bytes must be positive, got {size_bytes!r}")
        torch = self._import_torch()
        dev = torch.device(self.device)
        if hasattr(torch.cuda, "reset_peak_memory_stats"):
            torch.cuda.reset_peak_memory_stats(dev)
        if size_bytes % 4 == 0:
            buf = torch.empty((size_bytes // 4,), dtype=torch.float32, device=dev)
            buf.fill_(float(fill_value))
            buf.add_(0.25)
        else:
            buf = torch.empty((size_bytes,), dtype=torch.uint8, device=dev)
            buf.fill_(1)
            buf.add_(1)
        torch.cuda.synchronize(dev)
        tok = self._next_token
        self._next_token += 1
        self._allocations[tok] = buf
        return tok

    def release(self, token: int, *, clear_cache: bool | None = None) -> dict[str, dict[str, int | None]]:
        torch = self._import_torch()
        dev = torch.device(self.device)
        if token not in self._allocations:
            raise MemoryProbeError(f"Unknown or already released CUDA pulse token {token}")
        buf = self._allocations.pop(token)
        del buf
        torch.cuda.synchronize(dev)
        after_del = self.snapshot()
        use_clear = self.clear_cache_on_release if clear_cache is None else bool(clear_cache)
        if use_clear:
            torch.cuda.empty_cache()
            torch.cuda.synchronize(dev)
        after_release = self.snapshot()
        return {"after_del": after_del, "after_release": after_release}


class SimulatedGpuPulseAdapter:
    """Deterministic offline GPU adapter for unit testing pulse timing, peak detection & gates."""

    def __init__(
        self,
        *,
        available: bool = True,
        base_allocated_bytes: int = 32 * _MIB,
        base_reserved_bytes: int = 64 * _MIB,
        device_total_bytes: int = 8 * 1024 * _MIB,
        allocation_scale: float = 1.0,
        allocation_offset_bytes: int = 0,
        leak_bytes_on_release: int = 0,
        retain_cache_before_clear: bool = True,
        omit_fields: Sequence[str] = (),
        fail_on_allocate: Exception | None = None,
        rss_hook: Callable[[int], None] | None = None,
    ) -> None:
        self._available = bool(available)
        self._base_alloc = int(base_allocated_bytes)
        self._base_res = int(base_reserved_bytes)
        self._device_total = int(device_total_bytes)
        self._scale = float(allocation_scale)
        self._offset = int(allocation_offset_bytes)
        self._leak = int(leak_bytes_on_release)
        self._retain_cache = bool(retain_cache_before_clear)
        self._omit = frozenset(omit_fields)
        self._fail_on_allocate = fail_on_allocate
        self._rss_hook = rss_hook
        self._allocated = self._base_alloc
        self._reserved = self._base_res
        self._max_allocated = self._base_alloc
        self._max_reserved = self._base_res
        self._allocations: dict[int, int] = {}
        self._next_token = 1
        self.history: list[str] = []

    @property
    def adapter_name(self) -> str:
        return "simulated_gpu"

    def is_available(self) -> bool:
        return self._available

    def device_info(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter_name,
            "device": "sim:0",
            "cuda_available": self._available,
            "simulated": True,
            "device_name": "Simulated-Jetson-UMA",
        }

    def snapshot(self) -> dict[str, int | None]:
        raw: dict[str, int | None] = {
            "allocated_bytes": self._allocated,
            "reserved_bytes": self._reserved,
            "max_allocated_bytes": self._max_allocated,
            "max_reserved_bytes": self._max_reserved,
            "device_free_bytes": max(0, self._device_total - self._reserved),
        }
        for k in self._omit:
            if k in raw:
                raw[k] = None
        return raw

    def allocate_and_write(self, size_bytes: int, *, fill_value: float = 1.0) -> int:
        if size_bytes <= 0:
            raise ValueError(f"size_bytes must be positive, got {size_bytes!r}")
        if self._fail_on_allocate is not None:
            raise self._fail_on_allocate
        actual = max(0, int(round(size_bytes * self._scale)) + self._offset)
        self._allocated += actual
        self._reserved = max(self._reserved, self._allocated)
        self._max_allocated = max(self._max_allocated, self._allocated)
        self._max_reserved = max(self._max_reserved, self._reserved)
        tok = self._next_token
        self._next_token += 1
        self._allocations[tok] = actual
        self.history.append(f"alloc:{actual}:fill={fill_value}")
        if self._rss_hook is not None:
            self._rss_hook(self._allocated)
        return tok

    def release(self, token: int, *, clear_cache: bool = True) -> dict[str, dict[str, int | None]]:
        actual = self._allocations.pop(token, 0)
        freed = max(0, actual - self._leak)
        self._allocated = max(0, self._allocated - freed)
        if not self._retain_cache:
            self._reserved = max(self._base_res, self._allocated)
        after_del = self.snapshot()
        self.history.append(f"del:{freed}")
        if clear_cache:
            self._reserved = max(self._base_res, self._allocated)
            self.history.append("clear_cache")
        if self._rss_hook is not None:
            self._rss_hook(self._allocated)
        after_release = self.snapshot()
        return {"after_del": after_del, "after_release": after_release}


class PulseCalibrator:
    """Known-pulse calibration of the external memory sampler (CPU 128 MiB + GPU 256 MiB).

    CPU pulses are real subprocesses that touch every page of a ``bytearray`` for a
    fixed hold time.  GPU pulses run through a pluggable ``GpuPulseAdapter``
    (``TorchCudaGpuPulseAdapter`` on CUDA boards, ``SimulatedGpuPulseAdapter`` in
    offline unit tests).
    """

    def __init__(
        self,
        *,
        cpu_size_mib: float = DEFAULT_PULSE_CPU_MIB,
        gpu_size_mib: float = DEFAULT_PULSE_GPU_MIB,
        hold_ms_grid: Sequence[int] = (100, 200, 500, 1000, 2000),
        repeats: int = 3,
        intervals_ms: Sequence[float] = CANDIDATE_INTERVALS_MS,
        detect_fraction: float = DEFAULT_DETECT_FRACTION,
        max_bias_pct: float = DEFAULT_MAX_BIAS_PCT,
        min_detections: int = DEFAULT_MIN_DETECTIONS,
        shortest_target_hold_ms: int | None = None,
    ) -> None:
        if repeats < 1:
            raise ValueError("repeats must be >= 1")
        if not hold_ms_grid:
            raise ValueError("hold_ms_grid must not be empty")
        self.cpu_size_bytes = int(cpu_size_mib * _MIB)
        self.gpu_size_bytes = int(gpu_size_mib * _MIB)
        self.hold_ms_grid = tuple(sorted(int(h) for h in hold_ms_grid))
        self.repeats = int(repeats)
        self.intervals_ms = tuple(float(i) for i in intervals_ms)
        self.detect_fraction = float(detect_fraction)
        self.max_bias_pct = float(max_bias_pct)
        self.min_detections = int(min_detections)
        self.shortest_target_hold_ms = int(shortest_target_hold_ms) if shortest_target_hold_ms is not None else self.hold_ms_grid[0]

    @property
    def thresholds(self) -> dict[str, Any]:
        return {
            "cpu_size_mib": self.cpu_size_bytes / _MIB,
            "gpu_size_mib": self.gpu_size_bytes / _MIB,
            "hold_ms_grid": list(self.hold_ms_grid),
            "repeats": self.repeats,
            "detect_fraction": self.detect_fraction,
            "max_bias_pct": self.max_bias_pct,
            "min_detections": self.min_detections,
            "shortest_target_hold_ms": self.shortest_target_hold_ms,
            "parameters_are_candidates": True,
            "frozen": False,
        }

    # -- specs -----------------------------------------------------------
    def cpu_specs(self) -> list[PulseSpec]:
        return [PulseSpec("cpu_page_write", self.cpu_size_bytes, h, i) for h in self.hold_ms_grid for i in range(self.repeats)]

    def gpu_specs(self) -> list[PulseSpec]:
        return [PulseSpec("gpu_write", self.gpu_size_bytes, h, i) for h in self.hold_ms_grid for i in range(self.repeats)]

    def cpu_pulse_script(self, spec: PulseSpec, events_path: str | os.PathLike[str]) -> str:
        if spec.kind != "cpu_page_write":
            raise ValueError("cpu_pulse_script requires a cpu_page_write spec")
        script = _CPU_PULSE_TEMPLATE.format(
            events=str(events_path),
            size=int(spec.size_bytes),
            page=int(spec.page_bytes),
            hold_ns=int(spec.hold_ms) * 1_000_000,
            pre_s=spec.pre_idle_ms / 1000.0,
            post_s=spec.post_idle_ms / 1000.0,
        )
        assert_no_reclaim(script)
        return script

    def gpu_pulse_plan(self, spec: PulseSpec) -> dict[str, Any]:
        """Executable GPU pulse plan consistent with this calibrator's defaults."""
        if spec.kind != "gpu_write":
            raise ValueError("gpu_pulse_plan requires a gpu_write spec")
        return {
            "status": "executable_plan",
            "spec": spec.as_dict(),
            "parameters": {
                "target_size_mib": self.gpu_size_bytes / _MIB,
                "hold_ms_grid": list(self.hold_ms_grid),
                "repeats": self.repeats,
                "detect_fraction": self.detect_fraction,
                "max_bias_pct": self.max_bias_pct,
                "min_detections": self.min_detections,
            },
            "executor": "PulseCalibrator.run_gpu_pulse(spec, adapter=TorchCudaGpuPulseAdapter|SimulatedGpuPulseAdapter)",
            "steps": [
                "capture allocated, reserved, max_allocated, max_reserved before allocation",
                "allocate size_bytes on device, write non-zero deterministic pattern (fill_ + add_), then synchronize",
                "hold for hold_ms on monotonic clock and record during-pulse snapshots",
                "free tensor reference, record after_del reserved state, release allocator cache + synchronize, verify release",
            ],
            "records_required": [
                "allocated_before_bytes / allocated_during_bytes / allocated_after_release_bytes",
                "reserved_before_bytes / reserved_during_bytes / reserved_after_del_bytes / reserved_after_release_bytes",
                "max_allocated_during_bytes / max_reserved_during_bytes",
                "peak_delta_mib / observed_delta_mib / increment_error_pct / released_ok",
            ],
            "unified_memory_note": UNIFIED_MEMORY_NOTE,
            "forbidden": "OS page-cache dropping, forced kernel reclaim, summing RSS with device numbers",
        }

    @staticmethod
    def gpu_pulse_report_skeleton(specs: Sequence[PulseSpec]) -> dict[str, Any]:
        """Pending report template (missing required observations fail evaluation until executed)."""
        return {
            "schema_version": MEMORY_PROBE_SCHEMA_VERSION,
            "status": "pending_execution",
            "n_specs": len(specs),
            "rows": [
                {
                    **s.as_dict(),
                    "allocated_before_bytes": None,
                    "allocated_during_bytes": None,
                    "allocated_after_release_bytes": None,
                    "reserved_before_bytes": None,
                    "reserved_during_bytes": None,
                    "reserved_after_del_bytes": None,
                    "reserved_after_release_bytes": None,
                    "max_allocated_during_bytes": None,
                    "max_reserved_during_bytes": None,
                    "observed_delta_mib": None,
                    "peak_delta_mib": None,
                    "increment_error_pct": None,
                    "released_ok": None,
                    "detected": False,
                    "passed": False,
                }
                for s in specs
            ],
        }

    def evaluate_gpu_pulse(
        self,
        record: Mapping[str, Any],
        *,
        expected_spec: PulseSpec | None = None,
        release_tolerance_bytes: int = 1 * _MIB,
    ) -> dict[str, Any]:
        """Strictly validate one GPU pulse execution record; missing required fields MUST FAIL."""
        res = dict(record)
        failure_codes: list[str] = []
        reasons: list[str] = []

        def _fail(code: str, msg: str) -> None:
            if code not in failure_codes:
                failure_codes.append(code)
            reasons.append(msg)

        # 1. Verify executed pulse metadata against expected spec / calibrator defaults
        size_bytes = _to_int(res.get("size_bytes"))
        hold_ms = _to_int(res.get("hold_ms"))
        repeat_index = _to_int(res.get("repeat_index"))
        kind = str(res.get("kind", ""))
        if kind != "gpu_write":
            _fail(F_PULSE_METADATA_MISMATCH, f"expected kind='gpu_write', got {kind!r}")
        if expected_spec is not None:
            if size_bytes != expected_spec.size_bytes:
                _fail(F_PULSE_METADATA_MISMATCH, f"size_bytes {size_bytes} != expected {expected_spec.size_bytes}")
            if hold_ms != expected_spec.hold_ms:
                _fail(F_PULSE_METADATA_MISMATCH, f"hold_ms {hold_ms} != expected {expected_spec.hold_ms}")
            if repeat_index != expected_spec.repeat_index:
                _fail(F_PULSE_METADATA_MISMATCH, f"repeat_index {repeat_index} != expected {expected_spec.repeat_index}")
        else:
            if size_bytes != self.gpu_size_bytes:
                _fail(F_PULSE_METADATA_MISMATCH, f"size_bytes {size_bytes} != calibrator {self.gpu_size_bytes}")
            if hold_ms not in self.hold_ms_grid:
                _fail(F_PULSE_METADATA_MISMATCH, f"hold_ms {hold_ms} not in hold_ms_grid {self.hold_ms_grid}")
            if repeat_index is None or not (0 <= repeat_index < self.repeats):
                _fail(F_PULSE_METADATA_MISMATCH, f"repeat_index {repeat_index} outside [0, {self.repeats})")

        # 2. Strictly require all observation fields (NEVER silently pass when missing!)
        required_obs = (
            "allocated_before_bytes",
            "allocated_during_bytes",
            "allocated_after_del_bytes",
            "allocated_after_release_bytes",
            "reserved_before_bytes",
            "reserved_during_bytes",
            "reserved_after_del_bytes",
            "reserved_after_release_bytes",
            "max_allocated_during_bytes",
            "max_reserved_during_bytes",
            "observed_delta_mib",
            "peak_delta_mib",
            "increment_error_pct",
        )
        missing_obs = [k for k in required_obs if _to_float(res.get(k)) is None]
        if missing_obs:
            _fail(F_MISSING_OBSERVATION, f"missing required GPU pulse observation(s): {missing_obs}")

        # 3. Detection, increment error, and release verification
        expected_mib = (size_bytes / _MIB) if (size_bytes is not None and size_bytes > 0) else (self.gpu_size_bytes / _MIB)
        peak_delta = _to_float(res.get("peak_delta_mib"))
        obs_delta = _to_float(res.get("observed_delta_mib"))
        inc_err = _to_float(res.get("increment_error_pct"))
        detected = False
        if peak_delta is not None and obs_delta is not None:
            detected = bool(peak_delta >= self.detect_fraction * expected_mib and obs_delta >= self.detect_fraction * expected_mib)
            if not detected:
                _fail(
                    F_PULSE_NOT_DETECTED,
                    f"peak_delta_mib={peak_delta:.3f} / observed_delta_mib={obs_delta:.3f} < "
                    f"{self.detect_fraction * expected_mib:.3f} MiB",
                )
        if inc_err is not None and abs(inc_err) > self.max_bias_pct:
            _fail(
                F_INCREMENT_ERROR_EXCEEDED,
                f"|increment_error_pct|={abs(inc_err):.3f}% > {self.max_bias_pct:.3f}%",
            )
        alloc_before = _to_int(res.get("allocated_before_bytes"))
        alloc_deleted = _to_int(res.get("allocated_after_del_bytes"))
        alloc_after = _to_int(res.get("allocated_after_release_bytes"))
        # Retained reserved blocks are allowed. Live tensor bytes must already
        # return to baseline before releasing unused allocator cache.
        if alloc_before is not None and alloc_deleted is not None and alloc_after is not None:
            delete_residual = alloc_deleted - alloc_before
            residual = alloc_after - alloc_before
            released_ok = max(abs(delete_residual), abs(residual)) <= int(release_tolerance_bytes)
            res["delete_residual_bytes"] = delete_residual
            res["release_residual_bytes"] = residual
            res["released_ok"] = released_ok
            if not released_ok:
                _fail(
                    F_RELEASE_NOT_VERIFIED,
                    f"allocated residual after del / release {delete_residual} / {residual} bytes "
                    f"exceeds tolerance {release_tolerance_bytes} bytes",
                )
        else:
            res["released_ok"] = False

        res["detected"] = detected
        res["failure_codes"] = failure_codes
        res["reasons"] = reasons
        res["passed"] = not failure_codes
        res["status"] = "PASS" if res["passed"] else "FAIL"
        assert_no_forbidden_fields(res)
        return res

    def run_gpu_pulse(
        self,
        spec: PulseSpec,
        *,
        adapter: GpuPulseAdapter,
        phase_reporter: PhaseReporter | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        sleep_fn: Callable[[float], None] = time.sleep,
        clear_cache: bool = True,
        release_tolerance_bytes: int = 1 * _MIB,
    ) -> dict[str, Any]:
        """Execute one real (or simulated) GPU write pulse and evaluate all pass/fail gates."""
        if spec.kind != "gpu_write":
            raise ValueError("run_gpu_pulse requires a gpu_write PulseSpec")
        base_record: dict[str, Any] = {
            **spec.as_dict(),
            "adapter": adapter.adapter_name,
            "device_info": adapter.device_info() if adapter.is_available() else {"adapter": adapter.adapter_name, "cuda_available": False},
            "clear_cache": bool(clear_cache),
        }
        if not adapter.is_available():
            base_record.update(
                allocated_before_bytes=None,
                allocated_during_bytes=None,
                allocated_after_release_bytes=None,
                reserved_before_bytes=None,
                reserved_during_bytes=None,
                reserved_after_del_bytes=None,
                reserved_after_release_bytes=None,
                max_allocated_during_bytes=None,
                max_reserved_during_bytes=None,
                observed_delta_mib=None,
                peak_delta_mib=None,
                increment_error_pct=None,
                released_ok=False,
                detected=False,
                passed=False,
                status="FAIL",
                failure_codes=[F_GPU_ADAPTER_UNAVAILABLE],
                reasons=[f"GPU adapter {adapter.adapter_name!r} is unavailable"],
            )
            return base_record

        # Keep CUDA initialization out of the pre-allocation observation window.
        # The external sampler uses these monotonic bounds for each pulse.
        adapter.snapshot()
        t_pre_idle_ns = int(clock_ns())
        if spec.pre_idle_ms > 0:
            sleep_fn(spec.pre_idle_ms / 1000.0)
        before = adapter.snapshot()
        if phase_reporter is not None:
            phase_reporter.emit("pulse_alloc_begin", size_bytes=spec.size_bytes, kind=spec.kind)
        t_alloc_ns = int(clock_ns())
        token = adapter.allocate_and_write(spec.size_bytes)
        during = adapter.snapshot()
        t_hold_ns = int(clock_ns())
        if phase_reporter is not None:
            phase_reporter.emit("pulse_hold_begin", size_bytes=spec.size_bytes, kind=spec.kind)
        if spec.hold_ms > 0:
            sleep_fn(spec.hold_ms / 1000.0)
        during_end = adapter.snapshot()
        t_release_ns = int(clock_ns())
        if phase_reporter is not None:
            phase_reporter.emit("pulse_release", size_bytes=spec.size_bytes, kind=spec.kind)
        rel = adapter.release(token, clear_cache=clear_cache)
        t_release_done_ns = int(clock_ns())
        if spec.post_idle_ms > 0:
            sleep_fn(spec.post_idle_ms / 1000.0)
        t_post_idle_end_ns = int(clock_ns())
        after_del = rel["after_del"]
        after_release = rel["after_release"]

        alloc_before = before.get("allocated_bytes")
        alloc_during = during.get("allocated_bytes")
        max_alloc_during = during_end.get("max_allocated_bytes")
        if max_alloc_during is None:
            max_alloc_during = during.get("max_allocated_bytes")
        elif during.get("max_allocated_bytes") is not None:
            max_alloc_during = max(max_alloc_during, during["max_allocated_bytes"])  # type: ignore[type-var]
        max_res_during = during_end.get("max_reserved_bytes")
        if max_res_during is None:
            max_res_during = during.get("max_reserved_bytes")
        elif during.get("max_reserved_bytes") is not None:
            max_res_during = max(max_res_during, during["max_reserved_bytes"])  # type: ignore[type-var]

        obs_delta_bytes = None if (alloc_before is None or alloc_during is None) else (alloc_during - alloc_before)
        peak_delta_bytes = None if (alloc_before is None or max_alloc_during is None) else (max_alloc_during - alloc_before)
        inc_err_pct = (
            None
            if obs_delta_bytes is None
            else 100.0 * (obs_delta_bytes - spec.size_bytes) / float(spec.size_bytes)
        )
        peak_err_pct = (
            None
            if peak_delta_bytes is None
            else 100.0 * (peak_delta_bytes - spec.size_bytes) / float(spec.size_bytes)
        )
        base_record.update(
            t_pre_idle_ns=t_pre_idle_ns,
            t_alloc_ns=t_alloc_ns,
            t_hold_ns=t_hold_ns,
            t_release_ns=t_release_ns,
            t_release_done_ns=t_release_done_ns,
            t_post_idle_end_ns=t_post_idle_end_ns,
            actual_hold_ms=(t_release_ns - t_hold_ns) / 1e6,
            allocated_before_bytes=alloc_before,
            allocated_during_bytes=alloc_during,
            allocated_after_del_bytes=after_del.get("allocated_bytes"),
            allocated_after_release_bytes=after_release.get("allocated_bytes"),
            reserved_before_bytes=before.get("reserved_bytes"),
            reserved_during_bytes=during.get("reserved_bytes"),
            reserved_after_del_bytes=after_del.get("reserved_bytes"),
            reserved_after_release_bytes=after_release.get("reserved_bytes"),
            max_allocated_before_bytes=before.get("max_allocated_bytes"),
            max_allocated_during_bytes=max_alloc_during,
            max_allocated_after_del_bytes=after_del.get("max_allocated_bytes"),
            max_allocated_after_release_bytes=after_release.get("max_allocated_bytes"),
            max_reserved_before_bytes=before.get("max_reserved_bytes"),
            max_reserved_during_bytes=max_res_during,
            max_reserved_after_del_bytes=after_del.get("max_reserved_bytes"),
            max_reserved_after_release_bytes=after_release.get("max_reserved_bytes"),
            device_free_before_bytes=before.get("device_free_bytes"),
            device_free_during_bytes=during.get("device_free_bytes"),
            device_free_after_release_bytes=after_release.get("device_free_bytes"),
            observed_delta_bytes=obs_delta_bytes,
            observed_delta_mib=_mib(obs_delta_bytes),
            peak_delta_bytes=peak_delta_bytes,
            peak_delta_mib=_mib(peak_delta_bytes),
            increment_error_pct=inc_err_pct,
            peak_error_pct=peak_err_pct,
        )
        return self.evaluate_gpu_pulse(
            base_record,
            expected_spec=spec,
            release_tolerance_bytes=release_tolerance_bytes,
        )

    def summarize_gpu_pulses(self, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Aggregate and verify a complete set of GPU pulse executions against calibrator plan."""
        expected_specs = self.gpu_specs()
        evaluated = [self.evaluate_gpu_pulse(r) for r in rows]
        failure_codes: list[str] = []
        reasons: list[str] = []
        if len(evaluated) != len(expected_specs):
            failure_codes.append(F_PULSE_METADATA_MISMATCH)
            reasons.append(f"executed {len(evaluated)} GPU pulses, expected {len(expected_specs)}")
        by_key = {(int(r.get("hold_ms", -1)), int(r.get("repeat_index", -1))): r for r in evaluated}
        for spec in expected_specs:
            key = (spec.hold_ms, spec.repeat_index)
            if key not in by_key:
                if F_PULSE_METADATA_MISMATCH not in failure_codes:
                    failure_codes.append(F_PULSE_METADATA_MISMATCH)
                reasons.append(f"missing executed GPU pulse for hold={spec.hold_ms}ms repeat={spec.repeat_index}")
        for r in evaluated:
            for code in r.get("failure_codes", []):
                if code not in failure_codes:
                    failure_codes.append(code)
            for msg in r.get("reasons", []):
                reasons.append(msg)
        n_passed = sum(1 for r in evaluated if r.get("passed"))
        errs = [abs(float(r["increment_error_pct"])) for r in evaluated if _to_float(r.get("increment_error_pct")) is not None]
        out = {
            "status": "PASS" if (not failure_codes and evaluated and n_passed == len(expected_specs)) else "FAIL",
            "n_specs": len(expected_specs),
            "n_executed": len(evaluated),
            "n_passed": n_passed,
            "size_mib": self.gpu_size_bytes / _MIB,
            "hold_ms_grid": list(self.hold_ms_grid),
            "repeats": self.repeats,
            "max_abs_increment_error_pct": max(errs) if errs else None,
            "failure_codes": failure_codes,
            "reasons": reasons,
            "rows": evaluated,
        }
        assert_no_forbidden_fields(out)
        return out

    def run_calibration_suite(
        self,
        *,
        tag: EvidenceTag,
        gpu_adapter: GpuPulseAdapter | None = None,
        cpu_results_by_interval: Mapping[float, Sequence[Mapping[str, Any]]] | None = None,
        blank: Mapping[str, Any] | None = None,
        read_ns_by_interval: Mapping[float, float] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        clear_cache: bool = True,
    ) -> dict[str, Any]:
        """Run full calibration suite (GPU pulses via adapter + CPU interval judgements)."""
        gpu_rows: list[dict[str, Any]] = []
        if gpu_adapter is None:
            gpu_summary: dict[str, Any] = {
                "status": "FAIL",
                "n_specs": len(self.gpu_specs()),
                "n_executed": 0,
                "n_passed": 0,
                "size_mib": self.gpu_size_bytes / _MIB,
                "hold_ms_grid": list(self.hold_ms_grid),
                "repeats": self.repeats,
                "max_abs_increment_error_pct": None,
                "failure_codes": [F_GPU_ADAPTER_UNAVAILABLE],
                "reasons": ["no GpuPulseAdapter provided"],
                "rows": [],
            }
        else:
            for spec in self.gpu_specs():
                gpu_rows.append(
                    self.run_gpu_pulse(
                        spec,
                        adapter=gpu_adapter,
                        clock_ns=clock_ns,
                        sleep_fn=sleep_fn,
                        clear_cache=clear_cache,
                    )
                )
            gpu_summary = self.summarize_gpu_pulses(gpu_rows)

        blank_dict = dict(blank or {})
        judgements: list[dict[str, Any]] = []
        selected: dict[str, Any] | None = None
        if cpu_results_by_interval is not None:
            judgements = [
                self.judge_interval(
                    i,
                    cpu_results_by_interval[i],
                    blank_dict,
                    read_ns_median=(read_ns_by_interval or {}).get(i),
                )
                for i in sorted(cpu_results_by_interval)
            ]
            selected = self.select_interval(judgements)

        suite_failures = list(gpu_summary["failure_codes"])
        if cpu_results_by_interval is not None and selected is None:
            suite_failures.append("NO_INTERVAL_MEETS_CRITERIA")

        rep = {
            "schema_version": MEMORY_PROBE_SCHEMA_VERSION,
            **tag.as_dict(),
            "created_utc": utc_now_iso(),
            "status": "PASS" if not suite_failures else "FAIL",
            "failure_codes": sorted(set(suite_failures)),
            "thresholds": self.thresholds,
            "blank_fluctuation": blank_dict,
            "interval_judgements": judgements,
            "selected_interval": selected,
            "gpu_pulse": gpu_summary,
            "unified_memory_note": UNIFIED_MEMORY_NOTE,
            "note": "Candidate parameters only; pilot/verification results are not accepted by 'run' as formal numbers.",
        }
        assert_no_forbidden_fields(rep)
        return rep

    # -- evaluation ------------------------------------------------------
    @staticmethod
    def blank_fluctuation(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Idle-shell RSS fluctuation (measured before any pulse)."""
        vals = [_to_int(r.get("vm_rss_bytes")) for r in rows if not _truthy(r.get("proc_gone"))]
        vals = [v for v in vals if v is not None]
        if not vals:
            return {"n_samples": 0, "rss_range_bytes": None, "rss_median_bytes": None, "max_abs_step_bytes": None, "p95_abs_dev_bytes": None}
        med = quantile_r7(vals, 0.5)
        return {
            "n_samples": len(vals),
            "rss_range_bytes": max(vals) - min(vals),
            "rss_median_bytes": med,
            "max_abs_step_bytes": max((abs(b - a) for a, b in zip(vals, vals[1:])), default=0),
            "p95_abs_dev_bytes": quantile_r7([abs(v - med) for v in vals], 0.95),
        }

    def evaluate_pulse(
        self,
        rows: Sequence[Mapping[str, Any]],
        events: Sequence[Mapping[str, Any]],
        spec: PulseSpec,
        *,
        expected_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Detection, increment bias and peak error of one pulse against the known step."""
        expected = int(spec.size_bytes if expected_bytes is None else expected_bytes)
        t = {}
        for e in events:
            t.setdefault(str(e["phase"]), int(e["t_mono_ns"]))
        res: dict[str, Any] = {
            "spec": spec.as_dict(),
            "hold_ms": spec.hold_ms,
            "repeat_index": spec.repeat_index,
            "expected_bytes": expected,
            "detected": False,
            "n_samples_in_window": 0,
            "baseline_rss_bytes": None,
            "observed_increment_bytes": None,
            "increment_bias_pct": None,
            "peak_error_bytes": None,
            "peak_error_pct": None,
            "window_ms": None,
        }
        if not all(k in t for k in ("pulse_alloc_begin", "pulse_hold_begin", "pulse_release")):
            res["reason"] = "pulse events missing"
            return res
        live = [r for r in rows if not _truthy(r.get("proc_gone")) and _truthy(r.get("pid_ok", 1)) and _to_int(r.get("vm_rss_bytes")) is not None]
        limits = {"baseline": (t.get("interpreter_ready", 0), t["pulse_alloc_begin"]),
                  "hold": (t["pulse_hold_begin"], t["pulse_release"])}
        if "pulse_release_done" in t and "pre_exit" in t:
            limits["post"] = (t["pulse_release_done"], t["pre_exit"])
        res["coverage"] = {name: coverage_counts(rows, *bounds) for name, bounds in limits.items()}
        if (len(live) != len(rows) or any(c["invalid"] for c in res["coverage"].values())
                or len({_positive_int(r.get("start_ticks")) for r in rows}) > 1
                or len({_to_int(r.get("pid")) for r in (*rows, *events)}) > 1):
            res["reason"] = "invalid read or process binding"
            return res
        pre = [int(r["vm_rss_bytes"]) for r in live if sample_coverage(r, *limits["baseline"]) == "complete"]
        win = [int(r["vm_rss_bytes"]) for r in live if sample_coverage(r, *limits["hold"]) == "complete"]
        res["window_ms"] = (t["pulse_release"] - t["pulse_hold_begin"]) / 1e6
        res["n_samples_in_window"] = len(win)
        if not pre:
            res["reason"] = "no baseline samples before the pulse"
            return res
        base = quantile_r7(pre, 0.5)
        res["baseline_rss_bytes"] = base
        if not win:
            res["reason"] = "no samples inside the step window (missed)"
            return res
        plateau = quantile_r7(win, 0.5) - base
        peak = max(win) - base
        res["observed_increment_bytes"] = plateau
        res["increment_bias_pct"] = 100.0 * (plateau - expected) / expected
        res["peak_error_bytes"] = peak - expected
        res["peak_error_pct"] = 100.0 * (peak - expected) / expected
        res["detected"] = bool(peak >= self.detect_fraction * expected)
        return res

    def judge_interval(
        self,
        interval_ms: float,
        pulse_results: Sequence[Mapping[str, Any]],
        blank: Mapping[str, Any] | None = None,
        *,
        read_ns_median: float | None = None,
    ) -> dict[str, Any]:
        """Does ``interval_ms`` resolve the shortest target step (all repeats detected, bias within limit)?"""
        reasons: list[str] = []
        by_hold: dict[int, list[Mapping[str, Any]]] = {}
        for r in pulse_results:
            by_hold.setdefault(int(r["hold_ms"]), []).append(r)

        def _hold_ok(hold: int) -> tuple[bool, list[str]]:
            rs = by_hold.get(hold, [])
            why: list[str] = []
            if len(rs) < self.min_detections:
                why.append(f"hold {hold} ms: only {len(rs)} repeats, need >= {self.min_detections}")
            det = [r for r in rs if r.get("detected")]
            if len(det) < len(rs) or len(det) < self.min_detections:
                why.append(f"hold {hold} ms: detected {len(det)}/{len(rs)}")
            missing_bias = [r for r in det if _to_float(r.get("increment_bias_pct")) is None]
            if missing_bias:
                why.append(f"hold {hold} ms: {F_MISSING_OBSERVATION} (increment_bias_pct missing on {len(missing_bias)} pulse(s))")
            missing_peak = [r for r in det if _to_float(r.get("peak_error_pct")) is None and _to_float(r.get("peak_delta_mib")) is None]
            if missing_peak:
                why.append(f"hold {hold} ms: {F_MISSING_OBSERVATION} (peak observation missing on {len(missing_peak)} pulse(s))")
            worst = max((abs(float(r["increment_bias_pct"])) for r in det if _to_float(r.get("increment_bias_pct")) is not None), default=None)
            if worst is not None and worst > self.max_bias_pct:
                why.append(f"hold {hold} ms: max |increment bias| {worst:.2f}% > {self.max_bias_pct}%")
            return (not why), why

        ok, why = _hold_ok(self.shortest_target_hold_ms)
        reasons.extend(why)
        reliable = [h for h in sorted(by_hold) if _hold_ok(h)[0]]
        if blank and blank.get("rss_range_bytes") is not None and pulse_results:
            exp = float(pulse_results[0]["expected_bytes"])
            if blank["rss_range_bytes"] > exp * self.max_bias_pct / 100.0:
                ok = False
                reasons.append("PULSE_NOT_RESOLVABLE_VS_NOISE: blank fluctuation exceeds the bias allowance")
        worst_all = [abs(float(r["increment_bias_pct"])) for r in pulse_results if r.get("increment_bias_pct") is not None and r.get("detected")]
        return {
            "interval_ms": float(interval_ms),
            "shortest_target_hold_ms": self.shortest_target_hold_ms,
            "meets": bool(ok),
            "reasons": reasons,
            "shortest_reliable_hold_ms": reliable[0] if reliable else None,
            "n_pulses": len(pulse_results),
            "n_detected": sum(1 for r in pulse_results if r.get("detected")),
            "max_abs_increment_bias_pct": max(worst_all) if worst_all else None,
            "read_ns_median": read_ns_median,
            "parameters_are_candidates": True,
        }

    @staticmethod
    def select_interval(judgements: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
        """Sparsest (lowest-overhead) candidate interval that meets the criteria; None if none does."""
        ok = [j for j in judgements if j.get("meets")]
        return dict(max(ok, key=lambda j: float(j["interval_ms"]))) if ok else None

    def build_report(
        self,
        *,
        tag: EvidenceTag,
        blank: Mapping[str, Any],
        results_by_interval: Mapping[float, Sequence[Mapping[str, Any]]],
        read_ns_by_interval: Mapping[float, float] | None = None,
        gpu_pulse_results: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        judgements = [
            self.judge_interval(i, results_by_interval[i], blank, read_ns_median=(read_ns_by_interval or {}).get(i))
            for i in sorted(results_by_interval)
        ]
        sel = self.select_interval(judgements)
        if gpu_pulse_results is not None:
            gpu_block = self.summarize_gpu_pulses(gpu_pulse_results)
        else:
            gpu_block = {
                "status": "not_executed",
                "n_specs": len(self.gpu_specs()),
                "n_executed": 0,
                "size_mib": self.gpu_size_bytes / _MIB,
            }
        rep = {
            "schema_version": MEMORY_PROBE_SCHEMA_VERSION,
            **tag.as_dict(),
            "created_utc": utc_now_iso(),
            "thresholds": self.thresholds,
            "blank_fluctuation": dict(blank),
            "interval_judgements": judgements,
            "selected_interval": sel,
            "gpu_pulse": gpu_block,
            "note": "Candidate parameters only; pilot/verification results are not accepted by 'run' as formal numbers.",
        }
        assert_no_forbidden_fields(rep)
        return rep

    # -- real CPU pulse (Linux) -------------------------------------------
    def run_cpu_pulse(
        self,
        spec: PulseSpec,
        *,
        work_dir: str | os.PathLike[str],
        interval_ms: float,
        python: str | None = None,
        proc_root: str | os.PathLike[str] = "/proc",
        tag: EvidenceTag | None = None,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        """Run one CPU page-write pulse in a child interpreter and sample it externally."""
        wd = Path(work_dir)
        wd.mkdir(parents=True, exist_ok=True)
        events_path = wd / f"pulse_{spec.hold_ms}ms_{spec.repeat_index}.phase_events.jsonl"
        for stale in (events_path, final_ack_path_for(events_path)):
            if stale.exists():
                raise FileExistsError(f"Refusing to overwrite an earlier CPU pulse: {stale}")
        script = self.cpu_pulse_script(spec, events_path)
        proc = subprocess.Popen([python or sys.executable, "-c", script])
        sampler = ProcessMemorySampler(
            proc.pid,
            interval_ms=interval_ms,
            proc_root=proc_root,
            phase_events_path=events_path,
            tag=tag,
        )
        try:
            sampler.start()
            proc.wait(timeout=timeout_s)
        finally:
            if proc.poll() is None:  # only our own child
                proc.kill()
                proc.wait()
            rows = sampler.stop(final_read=False)
        events, bad = load_phase_events(events_path)
        return {
            "spec": spec.as_dict(),
            "interval_ms": interval_ms,
            "pid": proc.pid,
            "start_ticks": sampler.start_ticks,
            "returncode": proc.returncode,
            "sampler_error": sampler.error,
            "final_ack": final_ack_path_for(events_path).is_file(),
            "rows": rows,
            "events": events,
            "malformed_event_lines": bad,
            "pulse_result": self.evaluate_pulse(rows, events, spec),
        }


# ---------------------------------------------------------------------------
# memory_startup.csv / memory_by_backend.csv
# ---------------------------------------------------------------------------

_BYTE_METRICS = (
    "vmhwm_final",
    "sampled_rss_max",
    "startup_sampled_rss_max",
    "steady_rss_median",
    "steady_rss_p95",
    "steady_rss_sampled_peak",
    "steady_rss_last",
    "rss_last",
    "smaps_rss_last",
    "smaps_pss_last",
    "mem_total",
    "mem_available_first",
    "mem_available_min",
    "mem_available_last",
    "swap_total",
    "swap_free_first",
    "swap_free_last",
    "payload_file",
    "ru_maxrss_crosscheck_only",
    "torch_cuda_allocated",
    "torch_cuda_reserved",
    "torch_cuda_allocated_peak",
    "torch_cuda_reserved_peak",
    "trt_context_requested",
    "device_free",
)


def _bytes_cols() -> list[str]:
    cols: list[str] = []
    for name in _BYTE_METRICS:
        cols.extend([f"{name}_bytes", f"{name}_mib"])
    return cols


MEMORY_STARTUP_COLUMNS = (
    "kind",
    "r2_id",
    "plan_id",
    "host",
    "row_type",
    "power_mode",
    "round",
    "backend",
    "config_id",
    "variant",
    "attempt",
    "loader_variant",
    "pid",
    "start_ticks",
    "exit_code",
    "status",
    "failure_codes",
    "warning_codes",
    "peak_not_covered_by_sampling",
    "peak_is_sampling_lower_bound",
    "threads_max",
    "startup_to_ready_ms",
    "first_window_ms",
    "process_start_to_first_scalar_ms",
    "launch_to_first_scalar_ms",
    "sampler_interval_ms",
    "sampler_actual_p95_ms",
    "sampler_read_ns_median",
    "prediction_ok",
    "rss_trace_sha256",
    "phase_events_sha256",
    "device_fields_note",
    "notes",
) + tuple(_bytes_cols())

ROW_TYPES = ("asset", "empty_shell_control")


def memory_startup_row(
    *,
    tag: EvidenceTag,
    power_mode: str,
    round_index: int,
    backend: str,
    config_id: str,
    pid: int,
    start_ticks: int | None,
    exit_code: int | None,
    analysis: Mapping[str, Any],
    phase_events: Sequence[Mapping[str, Any]] = (),
    row_type: str = "asset",
    variant: str = "default",
    attempt: int = 1,
    loader_variant: str = "legacy_full",
    launch_t_mono_ns: int | None = None,
    payload_file_bytes: int | None = None,
    device_fields: Mapping[str, int | None] | None = None,
    ru_maxrss_crosscheck_bytes: int | None = None,
    prediction_ok: bool | None = None,
    rss_trace_sha256: str | None = None,
    phase_events_sha256: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """One row of ``memory_startup.csv`` (one process launch).

    Bytes and MiB are stored side by side.  Device (framework / TRT) fields are listed
    in their own columns and never added to RSS.  An ``empty_shell_control`` row is
    a separate row type; no net-of-shell field exists.
    """
    if row_type not in ROW_TYPES:
        raise ValueError(f"row_type must be one of {ROW_TYPES}")
    dev = dict(device_fields or {})
    unknown = set(dev) - {"torch_cuda_allocated", "torch_cuda_reserved", "torch_cuda_allocated_peak",
                          "torch_cuda_reserved_peak", "trt_context_requested", "device_free"}
    if unknown:
        raise ValueError(f"unknown device fields {sorted(unknown)}")
    steady = analysis.get("steady_state") or {}
    smaps = analysis.get("smaps_last") or {}
    cov = analysis.get("peak_coverage") or {}
    samp = analysis.get("sampling") or {}
    dur = phase_durations_ms(phase_events)
    values: dict[str, int | float | None] = {
        "vmhwm_final": analysis.get("vmhwm_final_bytes"),
        "sampled_rss_max": analysis.get("sampled_rss_max_bytes"),
        "startup_sampled_rss_max": analysis.get("startup_sampled_max_bytes"),
        "steady_rss_median": steady.get("rss_median_bytes"),
        "steady_rss_p95": steady.get("rss_p95_bytes"),
        "steady_rss_sampled_peak": steady.get("rss_sampled_peak_bytes"),
        "steady_rss_last": steady.get("rss_last_bytes"),
        "rss_last": analysis.get("rss_last_bytes"),
        "smaps_rss_last": smaps.get("rss_bytes"),
        "smaps_pss_last": smaps.get("pss_bytes"),
        "mem_total": analysis.get("mem_total_bytes"),
        "mem_available_first": analysis.get("mem_available_first_bytes"),
        "mem_available_min": analysis.get("mem_available_min_bytes"),
        "mem_available_last": analysis.get("mem_available_last_bytes"),
        "swap_total": analysis.get("swap_total_bytes"),
        "swap_free_first": analysis.get("swap_free_first_bytes"),
        "swap_free_last": analysis.get("swap_free_last_bytes"),
        "payload_file": payload_file_bytes,
        "ru_maxrss_crosscheck_only": ru_maxrss_crosscheck_bytes,
        "torch_cuda_allocated": dev.get("torch_cuda_allocated"),
        "torch_cuda_reserved": dev.get("torch_cuda_reserved"),
        "torch_cuda_allocated_peak": dev.get("torch_cuda_allocated_peak"),
        "torch_cuda_reserved_peak": dev.get("torch_cuda_reserved_peak"),
        "trt_context_requested": dev.get("trt_context_requested"),
        "device_free": dev.get("device_free"),
    }
    row: dict[str, Any] = {c: "" for c in MEMORY_STARTUP_COLUMNS}
    row.update(tag.as_dict())
    row.update(
        row_type=row_type,
        power_mode=power_mode,
        round=int(round_index),
        backend=backend,
        config_id=config_id,
        variant=variant,
        attempt=int(attempt),
        loader_variant=loader_variant,
        pid=int(pid),
        start_ticks="" if start_ticks is None else int(start_ticks),
        exit_code="" if exit_code is None else int(exit_code),
        status="ok" if analysis.get("ok") and (exit_code in (0, None)) else "failed",
        failure_codes=";".join(analysis.get("failure_codes", [])),
        warning_codes=";".join(analysis.get("warning_codes", [])),
        peak_not_covered_by_sampling=int(bool(cov.get("peak_not_covered_by_sampling"))) if cov else "",
        peak_is_sampling_lower_bound=1,
        threads_max=analysis.get("threads_max"),
        startup_to_ready_ms=dur.get("startup_to_ready_ms"),
        first_window_ms=dur.get("first_window_ms"),
        process_start_to_first_scalar_ms=dur.get("process_start_to_first_scalar_ms"),
        sampler_interval_ms=samp.get("requested_interval_ms"),
        sampler_actual_p95_ms=samp.get("actual_interval_p95_ms"),
        sampler_read_ns_median=samp.get("read_ns_median"),
        prediction_ok="" if prediction_ok is None else int(bool(prediction_ok)),
        rss_trace_sha256=rss_trace_sha256 or "",
        phase_events_sha256=phase_events_sha256 or "",
        device_fields_note=UNIFIED_MEMORY_NOTE,
        notes=notes,
    )
    first_scalar_end = next((int(e["t_mono_ns"]) for e in phase_events if e.get("phase") == "first_window_end"), None)
    if launch_t_mono_ns is not None and first_scalar_end is not None:
        row["launch_to_first_scalar_ms"] = (first_scalar_end - int(launch_t_mono_ns)) / 1e6
    for name, v in values.items():
        row[f"{name}_bytes"] = "" if v is None else int(round(v))
        row[f"{name}_mib"] = "" if v is None else round(float(v) / _MIB, 6)
    for k in list(row):
        if row[k] is None:
            row[k] = ""
    assert_no_forbidden_fields(row)
    return row


MEMORY_BY_BACKEND_METRICS = (
    "vmhwm_final", "sampled_rss_max", "startup_sampled_rss_max",
    "steady_rss_median", "steady_rss_p95", "steady_rss_last", "mem_available_min",
    "torch_cuda_allocated", "torch_cuda_reserved", "torch_cuda_allocated_peak", "torch_cuda_reserved_peak",
)
GROUP_KEYS = ("row_type", "power_mode", "backend", "config_id", "variant", "loader_variant")

MEMORY_BY_BACKEND_COLUMNS = (
    ("kind", "r2_id", "plan_id", "host")
    + GROUP_KEYS
    + (
        "n_starts",
        "n_ok",
        "n_failed",
        "distinct_pid_starts",
        "duplicate_pid_detected",
        "single_observation",
        "startup_max_is_sampling_lower_bound",
        "group_status",
        "group_failure_codes",
        "rounds",
    )
    + tuple(
        f"{m}_{suffix}"
        for m in MEMORY_BY_BACKEND_METRICS
        for suffix in ("raw_bytes_by_round", "typical_bytes", "worst_bytes", "typical_mib", "worst_mib")
    )
)


def memory_by_backend_rows(
    startup_rows: Sequence[Mapping[str, Any]],
    *,
    expected_repeats: int | Mapping[Any, int] | None = None,
) -> list[dict[str, Any]]:
    """One row per (row_type, mode, backend, config, variant, loader) combination.

    Verifies that every repeated fresh launch has a distinct ``(pid, start_ticks)``
    identity tuple (failing with ``F_DUPLICATE_PID_REPEAT`` if violated) and that the
    actual repeat count matches ``expected_repeats`` when specified (failing with
    ``F_REPEAT_COUNT_MISMATCH`` if violated).
    """
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    order: list[tuple[Any, ...]] = []
    for r in startup_rows:
        key = tuple(r.get(k, "") for k in GROUP_KEYS)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(r)
    out: list[dict[str, Any]] = []
    for key in order:
        rs = sorted(groups[key], key=lambda r: (_to_int(r.get("round")) or 0, _to_int(r.get("attempt")) or 0))
        ok = [r for r in rs if r.get("status") == "ok"]
        idents: list[tuple[int | None, int | None]] = [
            (_to_int(r.get("pid")), _to_int(r.get("start_ticks"))) for r in rs
        ]
        valid_idents = [x for x in idents if x[0] is not None and x[1] is not None]
        distinct_idents = set(valid_idents)
        has_dup_pid = (len(valid_idents) != len(rs)) or (len(distinct_idents) != len(rs))

        group_failures: list[str] = []
        if len(rs) > 1 and has_dup_pid:
            group_failures.append(F_DUPLICATE_PID_REPEAT)
        elif len(rs) == 1 and len(valid_idents) != 1:
            # Missing pid or start_ticks cannot prove process identity
            pass

        exp_n: int | None = None
        if isinstance(expected_repeats, Mapping):
            if key in expected_repeats:
                exp_n = int(expected_repeats[key])
            elif key[3] in expected_repeats:
                exp_n = int(expected_repeats[key[3]])
        elif isinstance(expected_repeats, int) and not isinstance(expected_repeats, bool):
            exp_n = int(expected_repeats)
        if exp_n is not None and len(rs) != exp_n:
            group_failures.append(F_REPEAT_COUNT_MISMATCH)

        if group_failures:
            gstatus = "failed"
        elif rs and len(ok) == len(rs):
            gstatus = "ok"
        else:
            gstatus = "has_failures"

        row: dict[str, Any] = {c: "" for c in MEMORY_BY_BACKEND_COLUMNS}
        for tkey in ("kind", "r2_id", "plan_id", "host"):
            vals = {str(r.get(tkey, "")) for r in rs}
            row[tkey] = vals.pop() if len(vals) == 1 else "MIXED"
        row.update(dict(zip(GROUP_KEYS, key)))
        row.update(
            n_starts=len(rs),
            n_ok=len(ok),
            n_failed=len(rs) - len(ok),
            distinct_pid_starts=len(distinct_idents),
            duplicate_pid_detected=int(len(rs) > 1 and has_dup_pid),
            single_observation=int(len(rs) == 1),
            startup_max_is_sampling_lower_bound=1,
            group_status=gstatus,
            group_failure_codes=";".join(group_failures),
            rounds=json.dumps([_to_int(r.get("round")) for r in rs]),
        )
        for m in MEMORY_BY_BACKEND_METRICS:
            raw = [_to_int(r.get(f"{m}_bytes")) for r in rs]
            row[f"{m}_raw_bytes_by_round"] = json.dumps(raw)
            vals = [_to_int(r.get(f"{m}_bytes")) for r in ok if _to_int(r.get(f"{m}_bytes")) is not None]
            if vals:
                typical = quantile_r7(vals, 0.5)
                worst = min(vals) if m == "mem_available_min" else max(vals)
                row[f"{m}_typical_bytes"] = int(round(typical))
                row[f"{m}_worst_bytes"] = int(worst)
                row[f"{m}_typical_mib"] = round(typical / _MIB, 6)
                row[f"{m}_worst_mib"] = round(worst / _MIB, 6)
        assert_no_forbidden_fields(row)
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Bartlett GPU round-end ordering & post-exit recovery check (Appendix A.2)
# ---------------------------------------------------------------------------


def _is_bartlett_gpu_item(
    item: Any,
    key_fn: Callable[[Any], tuple[str, str]] | None = None,
) -> bool:
    if key_fn is not None:
        cfg, backend = key_fn(item)
        cfg_l, be_l = str(cfg).lower(), str(backend).lower()
        return ("bartlett" in cfg_l) and any(tok in be_l for tok in ("gpu", "cuda", "trt"))
    if isinstance(item, Mapping):
        cfg_l = " ".join(
            str(item.get(k, "") or "") for k in ("config_id", "model", "task_id", "name")
        ).lower()
        be_l = str(item.get("backend", "") or "").lower()
        return ("bartlett" in cfg_l) and any(tok in be_l for tok in ("gpu", "cuda", "trt"))
    if isinstance(item, (tuple, list)):
        joined = " ".join(str(x) for x in item).lower()
        return ("bartlett" in joined) and any(tok in joined for tok in ("gpu", "cuda", "trt"))
    s = str(item).lower()
    return ("bartlett" in s) and any(tok in s for tok in ("gpu", "cuda", "trt"))


def enforce_bartlett_last_order(
    items: Sequence[Any],
    *,
    key_fn: Callable[[Any], tuple[str, str]] | None = None,
    group_by_round: bool = True,
) -> list[Any]:
    """Place Bartlett GPU tasks strictly at the end of each round/phase (stable order otherwise)."""
    seq = list(items)
    if not seq:
        return []
    if group_by_round and all(isinstance(x, Mapping) and ("round" in x or "phase" in x) for x in seq):
        groups: dict[tuple[Any, Any, Any], list[Any]] = {}
        order: list[tuple[Any, Any, Any]] = []
        for x in seq:
            gk = (x.get("mode"), x.get("phase"), x.get("round"))
            if gk not in groups:
                groups[gk] = []
                order.append(gk)
            groups[gk].append(x)
        out: list[Any] = []
        for gk in order:
            grp = groups[gk]
            non_b = [x for x in grp if not _is_bartlett_gpu_item(x, key_fn)]
            bart = [x for x in grp if _is_bartlett_gpu_item(x, key_fn)]
            out.extend(non_b)
            out.extend(bart)
        return out
    if group_by_round and all(isinstance(x, (list, tuple)) and len(x) == 5 for x in seq):
        seq_groups: dict[tuple[Any, Any], list[Any]] = {}
        seq_order: list[tuple[Any, Any]] = []
        for x in seq:
            gk_seq = (x[0], x[1])
            if gk_seq not in seq_groups:
                seq_groups[gk_seq] = []
                seq_order.append(gk_seq)
            seq_groups[gk_seq].append(x)
        out_seq: list[Any] = []
        for gk_seq in seq_order:
            grp = seq_groups[gk_seq]
            non_b = [x for x in grp if not _is_bartlett_gpu_item(x, key_fn)]
            bart = [x for x in grp if _is_bartlett_gpu_item(x, key_fn)]
            out_seq.extend(non_b)
            out_seq.extend(bart)
        return out_seq
    non_b = [x for x in seq if not _is_bartlett_gpu_item(x, key_fn)]
    bart = [x for x in seq if _is_bartlett_gpu_item(x, key_fn)]
    return non_b + bart


def is_bartlett_last_ordered(
    items: Sequence[Any],
    *,
    key_fn: Callable[[Any], tuple[str, str]] | None = None,
    group_by_round: bool = True,
) -> bool:
    """Return True iff Bartlett GPU items already appear strictly last in every round/phase."""
    seq = list(items)
    return seq == enforce_bartlett_last_order(seq, key_fn=key_fn, group_by_round=group_by_round)


def _baseline_mib(d: Mapping[str, Any], mib_key: str, bytes_key: str) -> float | None:
    v = _to_float(d.get(mib_key))
    if v is not None:
        return v
    b = _to_float(d.get(bytes_key))
    return None if b is None else b / _MIB


def check_post_exit_recovery(
    pre_baseline: Mapping[str, Any],
    post_baseline: Mapping[str, Any],
    *,
    max_rss_drift_mib: float = 32.0,
    max_temp_drift_c: float = 3.0,
    max_swap_drift_mib: float = 1.0,
    bartlett_pilot: bool = False,
    mem_available_policy: str | None = None,
) -> dict[str, Any]:
    """Verify post-exit system memory, swap and temperature recovered within bounds (Appendix A.2).

    A formal record-only plan still requires both raw MemAvailable readings.
    Only a Bartlett Pilot has a warning threshold. Legacy plans retain their limit.
    """
    if mem_available_policy is not None and (mem_available_policy != "record_only" or bartlett_pilot):
        raise ValueError("unsupported MemAvailable recovery policy")
    record_only = mem_available_policy == "record_only"
    failure_codes: list[str] = []
    warnings: list[str] = []
    reasons: list[str] = []
    warning_mib = 40.0
    if bartlett_pilot:
        for baseline in (pre_baseline, post_baseline):
            if (any(type(baseline.get(k)) is not int or baseline[k] < 0
                    for k in ("mem_available_bytes", "swap_free_bytes"))
                    or type(baseline.get("tj_c")) not in (int, float)
                    or not math.isfinite(baseline["tj_c"])
                    or set(baseline) - {"mem_available_bytes", "swap_free_bytes", "tj_c", "vm_rss_bytes"}
                    or ("vm_rss_bytes" in baseline and
                        (type(baseline["vm_rss_bytes"]) is not int or baseline["vm_rss_bytes"] < 0))):
                failure_codes.append(F_MISSING_RECOVERY_BASELINE)
                reasons.append("invalid or missing Bartlett recovery counters")
                break
        if ("vm_rss_bytes" in pre_baseline) != ("vm_rss_bytes" in post_baseline):
            failure_codes.append(F_MISSING_RECOVERY_BASELINE)
            reasons.append("asymmetric Bartlett RSS baseline")

    pre_rss = _baseline_mib(pre_baseline, "rss_mib", "vm_rss_bytes")
    post_rss = _baseline_mib(post_baseline, "rss_mib", "vm_rss_bytes")
    if pre_rss is None:
        pre_rss = _baseline_mib(pre_baseline, "rss_mib", "rss_bytes")
    if post_rss is None:
        post_rss = _baseline_mib(post_baseline, "rss_mib", "rss_bytes")

    mem_drop_bytes: int | None = None
    mem_drop_mib: float | None = None
    rss_drift_mib: float | None = None
    if record_only:
        # Use the signed difference of the original counters before conversion.
        if any(type(b.get("mem_available_bytes")) is not int or b["mem_available_bytes"] < 0
               or "mem_available_mib" in b for b in (pre_baseline, post_baseline)):
            failure_codes.append(F_MISSING_RECOVERY_BASELINE)
            reasons.append("invalid or missing MemAvailable byte counter")
        else:
            mem_drop_bytes = pre_baseline["mem_available_bytes"] - post_baseline["mem_available_bytes"]
            mem_drop_mib = mem_drop_bytes / _MIB
    else:
        pre_avail = _baseline_mib(pre_baseline, "mem_available_mib", "mem_available_bytes")
        post_avail = _baseline_mib(post_baseline, "mem_available_mib", "mem_available_bytes")
        if pre_avail is not None and post_avail is not None:
            mem_drop_mib = pre_avail - post_avail  # positive means available RAM decreased
    if mem_drop_mib is not None and not record_only:
        if bartlett_pilot and mem_drop_mib > warning_mib:
            warnings.append("MEM_AVAILABLE_DROP")
            reasons.append(f"MemAvailable drop {mem_drop_mib:.3f} MiB > {warning_mib:.3f} MiB (advisory)")
        elif not bartlett_pilot and mem_drop_mib > max_rss_drift_mib:
            failure_codes.append(F_MEM_RECOVERY_EXCEEDED)
            reasons.append(f"MemAvailable drop {mem_drop_mib:.3f} MiB > {max_rss_drift_mib:.3f} MiB")
    if pre_rss is not None and post_rss is not None:
        rss_drift_mib = post_rss - pre_rss
        if rss_drift_mib > max_rss_drift_mib:
            if F_MEM_RECOVERY_EXCEEDED not in failure_codes:
                failure_codes.append(F_MEM_RECOVERY_EXCEEDED)
            reasons.append(f"RSS drift {rss_drift_mib:.3f} MiB > {max_rss_drift_mib:.3f} MiB")
    if not record_only and mem_drop_mib is None and rss_drift_mib is None:
        failure_codes.append(F_MISSING_RECOVERY_BASELINE)
        reasons.append("missing pre/post memory baseline (mem_available or rss)")

    pre_temp = _to_float(pre_baseline.get("tj_c") if "tj_c" in pre_baseline else pre_baseline.get("temp_c"))
    post_temp = _to_float(post_baseline.get("tj_c") if "tj_c" in post_baseline else post_baseline.get("temp_c"))
    temp_drift_c: float | None = None
    if pre_temp is not None and post_temp is not None:
        temp_drift_c = post_temp - pre_temp
        if temp_drift_c > max_temp_drift_c:
            failure_codes.append(F_TEMP_RECOVERY_EXCEEDED)
            reasons.append(f"temperature drift {temp_drift_c:+.3f} C > +{max_temp_drift_c:.3f} C")
    elif (pre_temp is None) != (post_temp is None):
        if F_MISSING_RECOVERY_BASELINE not in failure_codes:
            failure_codes.append(F_MISSING_RECOVERY_BASELINE)
        reasons.append("asymmetric temperature baseline (missing on one side)")

    pre_swap = _baseline_mib(pre_baseline, "swap_free_mib", "swap_free_bytes")
    post_swap = _baseline_mib(post_baseline, "swap_free_mib", "swap_free_bytes")
    swap_used_increase_mib: float | None = None
    if pre_swap is not None and post_swap is not None:
        swap_used_increase_mib = pre_swap - post_swap
        if swap_used_increase_mib > max_swap_drift_mib:
            failure_codes.append(F_SWAP_RECOVERY_EXCEEDED)
            reasons.append(f"swap increase {swap_used_increase_mib:.3f} MiB > {max_swap_drift_mib:.3f} MiB")

    recovered = not failure_codes and not warnings
    out = {
        "recovered": recovered,
        "pause_next_round": bool(failure_codes),
        "failure_codes": failure_codes,
        "reasons": reasons,
        "mem_available_drop_mib": mem_drop_mib,
        "rss_drift_mib": rss_drift_mib,
        "temp_drift_c": temp_drift_c,
        "swap_used_increase_mib": swap_used_increase_mib,
        "thresholds": {
            "max_rss_drift_mib": float(max_rss_drift_mib),
            "max_temp_drift_c": float(max_temp_drift_c),
            "max_swap_drift_mib": float(max_swap_drift_mib),
        },
        "attribution_note": "unlocated residual memory must not be attributed to a specific driver",
        "unified_memory_note": UNIFIED_MEMORY_NOTE,
    }
    if record_only:
        out["mem_available_policy"] = mem_available_policy
        out["mem_available_drop_bytes"] = mem_drop_bytes
        out["thresholds"]["max_mem_available_drop_mib"] = None
    if bartlett_pilot:
        out["warning_codes"] = warnings
        out["above_original_32_mib"] = mem_drop_mib is not None and mem_drop_mib > 32.0
        out["thresholds"]["mem_available_warning_mib"] = warning_mib
    assert_no_forbidden_fields(out)
    return out
