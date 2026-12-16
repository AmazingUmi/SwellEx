"""Topic 11 R2 external telemetry collector (separate process) and analysis helpers.

Pure Python standard library (Python >= 3.10 compatible).

* ``SamplerSpec``            strictly validated, JSON-serializable sampler description.
* ``python -m scripts.remote_workflow.jetson_pack.measurement.telemetry_collector --spec spec.json``
  child entry point: handshake (READY file), absolute-grid sampling on the
  monotonic clock, parent-exit detection (ppid change or stdin EOF), SIGTERM /
  stop-file shutdown, completion marker plus summary.
* ``TelemetryCollectorHandle`` parent side: start / stop / kill_own_only and an
  observer on/off switch.  ``observer="off"`` never starts a process and never
  creates a power-reading file; it reports ``NOT_COLLECTED``, never 0.
* ``analyze_samples`` / ``integrate_window_power``: interval, gap and coverage
  analysis and the A.1 trapezoid energy integration.

The collector reads sysfs only; it never writes system configuration.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import dataclasses
from dataclasses import dataclass, fields, replace
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Sequence

from scripts.remote_workflow.jetson_pack.benchmark import (
    atomic_write_bytes,
    atomic_write_json,
    sha256_file,
)
from scripts.remote_workflow.jetson_pack.measurement.timing_core import quantile_r7
from scripts.remote_workflow.jetson_pack.dispatch import plan as ep

MODULE_NAME = "scripts.remote_workflow.jetson_pack.measurement.telemetry_collector"
SCHEMA = "topic11-r2-telemetry-v1"
NOT_COLLECTED = "NOT_COLLECTED"
EVIDENCE_KINDS = ("pilot", "verification", "run")
ALL_SOURCES = ("ina3221", "gpu_freq", "cpu_freq", "tj", "fan")
ALL_RAILS = ("VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC")
INTERVAL_MIN_S, INTERVAL_MAX_S = 0.01, 10.0
HANDSHAKE_MIN_S, HANDSHAKE_MAX_S = 0.1, 120.0
MAX_GAP_MAX_S = 600.0
MAX_RUNTIME_MAX_S = 86_400.0
GAP_FACTOR = 1.5
NS_PER_S = 1_000_000_000
NS_PER_MS = 1_000_000

RC_OK = 0
RC_EXCEPTION = 1
RC_BAD_SPEC = 2
RC_PARENT_GONE = 10
RC_READY_FAIL = 11
RC_OUTPUT_EXISTS = 12

CSV_COLUMNS = (
    "seq",
    "t_mono_ns",
    "requested_interval_ns",
    "actual_interval_ns",
    "read_ns",
    "sched_lag_ns",
    "vdd_in_mv",
    "vdd_in_ma",
    "vdd_in_w",
    "vdd_cpu_gpu_cv_mv",
    "vdd_cpu_gpu_cv_ma",
    "vdd_cpu_gpu_cv_w",
    "vdd_soc_mv",
    "vdd_soc_ma",
    "vdd_soc_w",
    "gpu_cur_freq_hz",
    "cpu_max_cur_khz",
    "tj_c",
    "fan_pwm",
    "fan_rpm",
    "fan_cur_state",
)
_RAIL_COLS = {
    "VDD_IN": ("vdd_in_mv", "vdd_in_ma", "vdd_in_w"),
    "VDD_CPU_GPU_CV": ("vdd_cpu_gpu_cv_mv", "vdd_cpu_gpu_cv_ma", "vdd_cpu_gpu_cv_w"),
    "VDD_SOC": ("vdd_soc_mv", "vdd_soc_ma", "vdd_soc_w"),
}


class TelemetryError(Exception):
    """Telemetry contract violation carrying a stable check code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


class CollectorStartError(TelemetryError):
    """The collector could not be started or did not complete the handshake."""


# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------


def _num(name: str, v: Any, lo: float, hi: float, *, lo_open: bool = False, hi_open: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise TelemetryError("TC-SPEC", f"{name} must be a finite number, got {v!r}")
    f = float(v)
    if f < lo or f > hi or (lo_open and f == lo) or (hi_open and f == hi):
        raise TelemetryError("TC-SPEC", f"{name}={f} outside allowed range [{lo}, {hi}]")
    return f


def _abs_path(name: str, v: Any) -> str:
    if not isinstance(v, str) or not v.strip() or not os.path.isabs(v):
        raise TelemetryError("TC-SPEC", f"{name} must be an absolute path string, got {v!r}")
    return v


@dataclass(frozen=True)
class SamplerSpec:
    kind: str
    r2_id: str
    plan_id: str
    interval_s: float
    max_gap_s: float
    output_csv: str
    ready_path: str
    stop_path: str
    done_path: str
    parent_pid: int
    sources: tuple[str, ...] = ALL_SOURCES
    rails: tuple[str, ...] = ALL_RAILS
    sysfs_root: str = "/sys"
    handshake_timeout_s: float = 10.0
    max_runtime_s: float = 3600.0
    phase_offset_s: float = 0.0
    watch_stdin: bool = False

    def __post_init__(self) -> None:
        if self.kind not in EVIDENCE_KINDS:
            raise TelemetryError("TC-SPEC", f"kind must be one of {EVIDENCE_KINDS}, got {self.kind!r}")
        for n in ("r2_id", "plan_id"):
            v = getattr(self, n)
            if not isinstance(v, str) or not v.strip():
                raise TelemetryError("TC-SPEC", f"{n} must be a non-empty string")
        interval = _num("interval_s", self.interval_s, INTERVAL_MIN_S, INTERVAL_MAX_S)
        _num("max_gap_s", self.max_gap_s, GAP_FACTOR * interval, MAX_GAP_MAX_S)
        _num("handshake_timeout_s", self.handshake_timeout_s, HANDSHAKE_MIN_S, HANDSHAKE_MAX_S)
        _num("max_runtime_s", self.max_runtime_s, 1.0, MAX_RUNTIME_MAX_S)
        _num("phase_offset_s", self.phase_offset_s, 0.0, interval, hi_open=True)
        if isinstance(self.parent_pid, bool) or not isinstance(self.parent_pid, int) or self.parent_pid < 1:
            raise TelemetryError("TC-SPEC", f"parent_pid must be a positive int, got {self.parent_pid!r}")
        if not isinstance(self.watch_stdin, bool):
            raise TelemetryError("TC-SPEC", "watch_stdin must be bool")
        srcs = tuple(self.sources)
        if not srcs or len(set(srcs)) != len(srcs) or any(s not in ALL_SOURCES for s in srcs):
            raise TelemetryError("TC-SPEC", f"sources must be a non-empty unique subset of {ALL_SOURCES}, got {srcs!r}")
        object.__setattr__(self, "sources", srcs)
        rails = tuple(self.rails)
        if not rails or len(set(rails)) != len(rails) or any(r not in ALL_RAILS for r in rails):
            raise TelemetryError("TC-SPEC", f"rails must be a non-empty unique subset of {ALL_RAILS}, got {rails!r}")
        object.__setattr__(self, "rails", rails)
        paths = [
            _abs_path("output_csv", self.output_csv),
            _abs_path("ready_path", self.ready_path),
            _abs_path("stop_path", self.stop_path),
            _abs_path("done_path", self.done_path),
        ]
        if len(set(paths)) != len(paths):
            raise TelemetryError("TC-SPEC", "output_csv, ready_path, stop_path and done_path must be distinct")
        _abs_path("sysfs_root", self.sysfs_root)

    @property
    def interval_ns(self) -> int:
        return int(round(self.interval_s * NS_PER_S))

    @property
    def max_gap_ns(self) -> int:
        return int(round(self.max_gap_s * NS_PER_S))

    def to_dict(self) -> dict[str, Any]:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["sources"] = list(self.sources)
        d["rails"] = list(self.rails)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"

    @classmethod
    def from_dict(cls, data: Any) -> "SamplerSpec":
        if not isinstance(data, dict):
            raise TelemetryError("TC-SPEC", "spec must be a JSON object")
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise TelemetryError("TC-SPEC", f"unknown spec field(s): {unknown}")
        required = {
            f.name
            for f in fields(cls)
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        }
        missing = sorted(required - set(data))
        if missing:
            raise TelemetryError("TC-SPEC", f"missing spec field(s): {missing}")
        kw = dict(data)
        for k in ("sources", "rails"):
            if k in kw:
                if not isinstance(kw[k], (list, tuple)):
                    raise TelemetryError("TC-SPEC", f"{k} must be a list")
                kw[k] = tuple(kw[k])
        return cls(**kw)

    @classmethod
    def from_json(cls, text: str) -> "SamplerSpec":
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise TelemetryError("TC-SPEC", f"spec is not valid JSON: {exc}") from exc
        return cls.from_dict(data)

    @classmethod
    def from_file(cls, path: Path | str) -> "SamplerSpec":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# sysfs reader (read only; missing fields stay None)
# ---------------------------------------------------------------------------


def _read_text(path: Path | str) -> str | None:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _read_number(path: Path | str) -> float | None:
    raw = _read_text(path)
    if raw is None or raw == "":
        return None
    try:
        v = float(raw)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _parse_cpu_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


class SysfsReader:
    """Resolve sensor paths once, then read them every sample (read-only)."""

    def __init__(self, spec: SamplerSpec) -> None:
        self.sources = spec.sources
        root = Path(spec.sysfs_root)
        self.ina: dict[str, tuple[Path, Path]] = {}
        self.ina_metadata: list[dict[str, Any]] = []
        self.gpu_path: Path | None = None
        self.cpu_paths: list[Path] = []
        self.tj_path: Path | None = None
        self.fan_pwm_path: Path | None = None
        self.fan_rpm_path: Path | None = None
        self.fan_state_path: Path | None = None
        self.errors: dict[str, int] = {s: 0 for s in spec.sources}
        hw_root = root / "class" / "hwmon"
        hwmons = sorted(hw_root.glob("hwmon*")) if hw_root.is_dir() else []
        if "ina3221" in spec.sources:
            for hw in hwmons:
                if _read_text(hw / "name") != "ina3221":
                    continue
                dev_samples = _read_number(hw / "samples")
                if dev_samples is None:
                    dev_samples = _read_number(hw / "device" / "samples")
                dev_update = _read_number(hw / "update_interval")
                if dev_update is None:
                    dev_update = _read_number(hw / "device" / "update_interval")
                dev_shunt = _read_number(hw / "shunt_resistor")
                if dev_shunt is None:
                    dev_shunt = _read_number(hw / "device" / "shunt_resistor")
                device_rails: list[str] = []
                channel_shunts: dict[str, float | None] = {}
                for label_file in sorted(hw.glob("in*_label")):
                    label = _read_text(label_file)
                    stem = label_file.name[len("in") : -len("_label")]
                    if label in spec.rails and stem.isdigit():
                        v = hw / f"in{stem}_input"
                        c = hw / f"curr{stem}_input"
                        shunt: float | None = None
                        for cand in (
                            hw / f"in{stem}_shunt",
                            hw / f"shunt_resistor{stem}",
                            hw / f"curr{stem}_shunt_resistor",
                            hw / f"in{stem}_shunt_resistor",
                        ):
                            shunt = _read_number(cand)
                            if shunt is not None:
                                break
                        channel_shunts[label] = shunt
                        if v.is_file() and c.is_file():
                            if label not in self.ina:
                                self.ina[label] = (v, c)
                            device_rails.append(label)
                self.ina_metadata.append(
                    {
                        "hwmon": hw.name,
                        "samples": dev_samples,
                        "update_interval": dev_update,
                        "shunt_resistor": dev_shunt,
                        "channel_shunts": channel_shunts,
                        "rails": sorted(device_rails),
                    }
                )
        if "gpu_freq" in spec.sources:
            p = root / "class" / "devfreq" / "17000000.gpu" / "cur_freq"
            self.gpu_path = p if p.is_file() else None
        if "cpu_freq" in spec.sources:
            online = _read_text(root / "devices" / "system" / "cpu" / "online")
            if online:
                try:
                    for idx in _parse_cpu_list(online):
                        p = root / "devices" / "system" / "cpu" / f"cpu{idx}" / "cpufreq" / "scaling_cur_freq"
                        if p.is_file():
                            self.cpu_paths.append(p)
                except ValueError:
                    self.cpu_paths = []
        if "tj" in spec.sources:
            tz_root = root / "class" / "thermal"
            for tz in sorted(tz_root.glob("thermal_zone*")) if tz_root.is_dir() else []:
                if _read_text(tz / "type") == "tj-thermal" and (tz / "temp").is_file():
                    self.tj_path = tz / "temp"
                    break
        if "fan" in spec.sources:
            self._discover_fan(root, hwmons)

    def _discover_fan(self, root: Path, hwmons: Sequence[Path]) -> None:
        pwm_fallback: Path | None = None
        rpm_fallback: Path | None = None
        for hw in hwmons:
            name_low = (_read_text(hw / "name") or "").lower()
            pwm = hw / "pwm1"
            if pwm.is_file():
                if "fan" in name_low and self.fan_pwm_path is None:
                    self.fan_pwm_path = pwm
                elif pwm_fallback is None:
                    pwm_fallback = pwm
            rpm_candidates: list[Path] = [hw / "rpm", hw / "fan1_input"]
            for extra in sorted(hw.glob("fan*_input")):
                if extra not in rpm_candidates:
                    rpm_candidates.append(extra)
            rpm = next((cand for cand in rpm_candidates if cand.is_file()), None)
            if rpm is not None:
                if ("fan" in name_low or "tach" in name_low) and self.fan_rpm_path is None:
                    self.fan_rpm_path = rpm
                elif rpm_fallback is None:
                    rpm_fallback = rpm
        if self.fan_pwm_path is None:
            self.fan_pwm_path = pwm_fallback
        if self.fan_rpm_path is None:
            self.fan_rpm_path = rpm_fallback
        tz_root = root / "class" / "thermal"
        for cd in sorted(tz_root.glob("cooling_device*")) if tz_root.is_dir() else []:
            ctype = (_read_text(cd / "type") or "").lower()
            if "fan" in ctype and (cd / "cur_state").is_file():
                self.fan_state_path = cd / "cur_state"
                break

    def discovery(self) -> dict[str, Any]:
        return {
            "ina_rails": sorted(self.ina),
            "ina3221_metadata": list(self.ina_metadata),
            "gpu_freq": self.gpu_path is not None,
            "cpu_freq_cores": len(self.cpu_paths),
            "tj": self.tj_path is not None,
            "fan": {
                "pwm": self.fan_pwm_path is not None,
                "rpm": self.fan_rpm_path is not None,
                "cur_state": self.fan_state_path is not None,
            },
        }

    def read(self) -> dict[str, float | None]:
        """One reading of every selected source; unreadable values are None (never fabricated)."""
        out: dict[str, float | None] = {}
        if "ina3221" in self.sources:
            for rail, (mv_col, ma_col, w_col) in _RAIL_COLS.items():
                paths = self.ina.get(rail)
                if paths is None:
                    out[mv_col] = out[ma_col] = out[w_col] = None
                    continue
                mv = _read_number(paths[0])
                ma = _read_number(paths[1])
                if mv is None or ma is None:
                    self.errors["ina3221"] += 1
                    out[mv_col] = out[ma_col] = out[w_col] = None
                else:
                    out[mv_col], out[ma_col], out[w_col] = mv, ma, mv * ma * 1.0e-6
        if "gpu_freq" in self.sources:
            v = _read_number(self.gpu_path) if self.gpu_path else None
            if self.gpu_path and v is None:
                self.errors["gpu_freq"] += 1
            out["gpu_cur_freq_hz"] = v
        if "cpu_freq" in self.sources:
            vals = [x for x in (_read_number(p) for p in self.cpu_paths) if x is not None]
            if self.cpu_paths and not vals:
                self.errors["cpu_freq"] += 1
            out["cpu_max_cur_khz"] = max(vals) if vals else None
        if "tj" in self.sources:
            v = _read_number(self.tj_path) if self.tj_path else None
            if self.tj_path and v is None:
                self.errors["tj"] += 1
            out["tj_c"] = None if v is None else v / 1000.0
        if "fan" in self.sources:
            for col, path in (
                ("fan_pwm", self.fan_pwm_path),
                ("fan_rpm", self.fan_rpm_path),
                ("fan_cur_state", self.fan_state_path),
            ):
                v = _read_number(path) if path else None
                if path and v is None:
                    self.errors["fan"] += 1
                out[col] = v
        return out


def _fmt(col: str, v: float | None) -> str:
    if v is None:
        return ""
    if col.endswith("_w"):
        return f"{v:.6f}"
    if col.endswith("_mv") or col.endswith("_ma") or col == "tj_c":
        return f"{v:.3f}"
    return str(int(v))


# ---------------------------------------------------------------------------
# Sampling loop (clock injectable for deterministic tests)
# ---------------------------------------------------------------------------


class _SignalFlag:
    """Lock-free boolean flag with threading.Event-compatible API, safe inside signal handlers."""

    __slots__ = ("_flag",)

    def __init__(self) -> None:
        self._flag = False

    def set(self) -> None:
        self._flag = True

    def clear(self) -> None:
        self._flag = False

    def is_set(self) -> bool:
        return self._flag


class RealClock:
    """Monotonic clock whose waits wake on the shared stop event or short poll slice."""

    def __init__(self, wake: threading.Event | None = None, slice_s: float = 0.02) -> None:
        self.wake = wake or threading.Event()
        self.slice_s = slice_s

    def now_ns(self) -> int:
        return time.monotonic_ns()

    def wait_until(self, target_ns: int, stop_check: Callable[[], str | None]) -> str | None:
        while True:
            reason = stop_check()
            if reason:
                return reason
            remaining = target_ns - time.monotonic_ns()
            if remaining <= 0:
                return None
            self.wake.wait(min(remaining / NS_PER_S, self.slice_s))


class StopMonitor:
    """Aggregates parent-exit, SIGTERM, SIGINT, stop-file and runtime-limit conditions."""

    def __init__(
        self,
        spec: SamplerSpec,
        now_ns: Callable[[], int] = time.monotonic_ns,
        *,
        getppid: Callable[[], int] = os.getppid,
        exists: Callable[[str], bool] = os.path.exists,
    ) -> None:
        self.spec = spec
        self.sigterm = _SignalFlag()
        self.sigint = _SignalFlag()
        self.stdin_eof = threading.Event()
        self._now = now_ns
        self._getppid = getppid
        self._exists = exists
        self._t0 = now_ns()

    def __call__(self) -> str | None:
        if self._getppid() != self.spec.parent_pid or self.stdin_eof.is_set():
            return "parent_gone"
        if self.sigterm.is_set():
            return "sigterm"
        if self.sigint.is_set():
            return "sigint"
        if self._exists(self.spec.stop_path):
            return "stop_file"
        if self._now() - self._t0 >= int(self.spec.max_runtime_s * NS_PER_S):
            return "max_runtime"
        return None


@dataclass
class LoopStats:
    n_samples: int = 0
    missed_grid_points: int = 0
    max_actual_interval_ns: int = 0
    gap_limit_exceeded: int = 0
    t_first_ns: int | None = None
    t_last_ns: int | None = None
    exit_reason: str = ""


def run_sampling_loop(
    spec: SamplerSpec,
    reader: Any,
    write_row: Callable[[list[str]], None],
    clock: Any,
    stop_check: Callable[[], str | None],
) -> LoopStats:
    """Absolute-grid sampler: targets are ``base + k*interval`` (no drift)."""
    interval = spec.interval_ns
    max_gap = spec.max_gap_ns
    base = clock.now_ns() + int(round(spec.phase_offset_s * NS_PER_S))
    stats = LoopStats()
    k = 0
    prev_t: int | None = None
    columns = CSV_COLUMNS[6:]
    while True:
        target = base + k * interval
        reason = clock.wait_until(target, stop_check)
        if reason:
            stats.exit_reason = reason
            return stats
        t0 = clock.now_ns()
        vals = reader.read()
        t1 = clock.now_ns()
        actual = "" if prev_t is None else str(t0 - prev_t)
        row = [str(stats.n_samples), str(t0), str(interval), actual, str(t1 - t0), str(t0 - target)]
        row.extend(_fmt(c, vals.get(c)) for c in columns)
        write_row(row)
        if prev_t is not None:
            d = t0 - prev_t
            if d > stats.max_actual_interval_ns:
                stats.max_actual_interval_ns = d
            if d > max_gap:
                stats.gap_limit_exceeded += 1
        if stats.t_first_ns is None:
            stats.t_first_ns = t0
        stats.t_last_ns = t0
        prev_t = t0
        stats.n_samples += 1
        now = clock.now_ns()
        k_next = k + 1
        if now > base + k_next * interval:
            # Never burst to catch up: jump to the next grid point not in the past.
            k_next = -((base - now) // interval)
            stats.missed_grid_points += k_next - (k + 1)
        k = k_next


# ---------------------------------------------------------------------------
# Child process entry
# ---------------------------------------------------------------------------


def _watch_stdin(monitor: StopMonitor, wake: threading.Event | None = None) -> None:
    try:
        while True:
            data = os.read(0, 4096)
            if not data:
                break
    except OSError:
        pass
    monitor.stdin_eof.set()
    if wake is not None:
        wake.set()


def _write_done(spec: SamplerSpec, summary: dict[str, Any]) -> None:
    atomic_write_json(spec.done_path, summary)


def _check_paths(spec: SamplerSpec, spec_path: Path, *, cwd: Path, custom_command: bool = False) -> None:
    """Validate the parent before writing a spec and the child before sampling."""
    project = ep.JETSON_ROOT / "project"
    source = Path(__file__).resolve().parents[4]
    paths = [spec_path, Path(spec.output_csv), Path(spec.ready_path), Path(spec.stop_path),
             Path(spec.done_path), Path(spec.output_csv).with_suffix(".stderr.log")]
    if source == project and Path.cwd() == cwd == project:
        if (not custom_command and spec.sysfs_root == "/sys"
                and all(p.resolve() == p and ep.JETSON_ROOT / "results" in p.parents for p in paths)):
            return
    elif source != project and Path.cwd() != project:
        # Only off-board fixtures use a synthetic sysfs tree in a temporary directory.
        from scripts.remote_workflow.jetson_pack.benchmark import runner
        temp = Path(tempfile.gettempdir()).resolve()
        if (not runner._on_jetson() and Path(spec.sysfs_root).resolve() != Path("/sys")
                and all(temp in p.resolve().parents for p in [Path(spec.sysfs_root), *paths])):
            return
    raise CollectorStartError("E_DEPLOYMENT", "use the fixed Jetson project and results directories")


def run_collector(spec: SamplerSpec, spec_path: Path | None = None) -> int:
    """Child-process body; returns the process exit code."""
    _check_paths(spec, spec_path or Path(spec.output_csv).with_name("collector_spec.json"), cwd=Path.cwd())
    if os.getppid() != spec.parent_pid:
        sys.stderr.write("telemetry_collector: parent pid mismatch at start\n")
        return RC_PARENT_GONE
    if any(os.path.exists(p) for p in (spec.output_csv, spec.ready_path, spec.done_path)):
        sys.stderr.write("telemetry_collector: output/ready/done already exists; refusing to overwrite\n")
        return RC_OUTPUT_EXISTS
    clock = RealClock()
    monitor = StopMonitor(spec, clock.now_ns)

    def _on_sigterm(*_a: Any) -> None:
        # Must remain lock-free: calling threading.Event.set() inside a signal
        # handler can self-deadlock if the main thread is inside Event.wait().
        monitor.sigterm.set()

    def _on_sigint(*_a: Any) -> None:
        monitor.sigint.set()

    signal.signal(signal.SIGTERM, _on_sigterm)
    signal.signal(signal.SIGINT, _on_sigint)
    if spec.watch_stdin:
        threading.Thread(target=_watch_stdin, args=(monitor, clock.wake), daemon=True).start()
    reader = SysfsReader(spec)
    Path(spec.output_csv).parent.mkdir(parents=True, exist_ok=True)
    t_start = clock.now_ns()
    status, reason, rc = "FAILED", "exception", RC_EXCEPTION
    stats = LoopStats()
    fh = open(spec.output_csv, "x", encoding="utf-8", newline="")
    try:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        fh.flush()
        try:
            atomic_write_json(
                spec.ready_path,
                {
                    "state": "READY",
                    "pid": os.getpid(),
                    "ppid": os.getppid(),
                    "t_mono_ns": clock.now_ns(),
                    "discovery": reader.discovery(),
                },
            )
        except OSError as exc:
            sys.stderr.write(f"telemetry_collector: cannot write ready file: {exc}\n")
            return RC_READY_FAIL

        def write_row(row: list[str]) -> None:
            writer.writerow(row)
            fh.flush()

        try:
            stats = run_sampling_loop(spec, reader, write_row, clock, monitor)
            reason = stats.exit_reason
            if reason == "parent_gone":
                status, rc = "PARENT_GONE", RC_PARENT_GONE
            else:
                status, rc = "COMPLETED", RC_OK
        except Exception as exc:  # noqa: BLE001 - recorded in the done marker
            reason = f"exception: {type(exc).__name__}: {exc}"
            status, rc = "FAILED", RC_EXCEPTION
        fh.flush()
        os.fsync(fh.fileno())
    finally:
        fh.close()
    t_end = clock.now_ns()
    summary = {
        "schema": SCHEMA,
        "status": status,
        "exit_reason": reason,
        "exit_code": rc,
        "kind": spec.kind,
        "r2_id": spec.r2_id,
        "plan_id": spec.plan_id,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "parent_pid": spec.parent_pid,
        "t_mono_start_ns": t_start,
        "t_mono_end_ns": t_end,
        "interval_s": spec.interval_s,
        "requested_interval_ns": spec.interval_ns,
        "max_gap_s": spec.max_gap_s,
        "phase_offset_s": spec.phase_offset_s,
        "sources": list(spec.sources),
        "sysfs_root": spec.sysfs_root,
        "discovery": reader.discovery(),
        "read_errors": reader.errors,
        "n_samples": stats.n_samples,
        "missed_grid_points": stats.missed_grid_points,
        "max_actual_interval_ns": stats.max_actual_interval_ns,
        "gap_limit_exceeded_count": stats.gap_limit_exceeded,
        "files": {
            Path(spec.output_csv).name: {
                "sha256": sha256_file(spec.output_csv),
                "size": os.path.getsize(spec.output_csv),
            }
        },
    }
    _write_done(spec, summary)
    return rc


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=f"python -m {MODULE_NAME}",
        description="Topic 11 R2 external telemetry collector (read-only sysfs sampler).",
    )
    p.add_argument("--spec", required=True, help="path of a SamplerSpec JSON file")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        spec = SamplerSpec.from_file(args.spec)
    except (TelemetryError, OSError) as exc:
        sys.stderr.write(f"telemetry_collector: invalid spec: {exc}\n")
        return RC_BAD_SPEC
    try:
        return run_collector(spec, Path(args.spec))
    except CollectorStartError as exc:
        sys.stderr.write(f"telemetry_collector: {exc}\n")
        return RC_BAD_SPEC


# ---------------------------------------------------------------------------
# Parent side
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CollectorStartResult:
    status: str  # STARTED | NOT_COLLECTED
    pid: int | None
    ready: dict | None


@dataclass(frozen=True)
class CollectorResult:
    status: str  # COMPLETED | PARENT_GONE | NOT_COLLECTED | INCOMPLETE | KILLED
    exit_code: int | None
    exit_reason: str | None
    samples_path: Path | None
    done: dict | None
    killed: bool
    kind: str | None = None
    r2_id: str | None = None
    plan_id: str | None = None


class TelemetryCollectorHandle:
    """Start, stop and reap one collector process (never touches other PIDs)."""

    def __init__(
        self,
        spec: SamplerSpec,
        *,
        observer: str = "on",
        spec_path: Path | str | None = None,
        python: str | None = None,
        command: Sequence[str] | None = None,
        cwd: Path | str | None = None,
    ) -> None:
        if observer not in ("on", "off"):
            raise TelemetryError("TC-OBSERVER", f"observer must be 'on' or 'off', got {observer!r}")
        self.observer = observer
        self.spec = replace(spec, parent_pid=os.getpid(), watch_stdin=True)
        self.spec_path = Path(spec_path) if spec_path else Path(spec.output_csv).with_name("collector_spec.json")
        self._python = python or sys.executable
        self._command = list(command) if command is not None else None
        self._cwd = str(cwd) if cwd else str(Path(__file__).resolve().parents[4])
        self._proc: subprocess.Popen | None = None
        self._stderr_fh = None
        self._own_pid: int | None = None
        self._killed = False
        self._started = False
        self._result: CollectorResult | None = None

    @property
    def pid(self) -> int | None:
        return self._own_pid

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def __enter__(self) -> "TelemetryCollectorHandle":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.is_running():
            self.stop()

    def start(self, timeout_s: float | None = None) -> CollectorStartResult:
        if self.observer == "off":
            return CollectorStartResult(NOT_COLLECTED, None, None)
        if self._started:
            raise CollectorStartError("TC-STATE", "collector already started")
        s = self.spec
        _check_paths(s, self.spec_path, cwd=Path(self._cwd),
                     custom_command=self._command is not None or self._python != sys.executable)
        for p in (s.output_csv, s.ready_path, s.stop_path, s.done_path):
            if os.path.exists(p):
                raise CollectorStartError("TC-STALE", f"refusing to start over existing file {p}")
        timeout = float(timeout_s if timeout_s is not None else s.handshake_timeout_s)
        Path(s.output_csv).parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(self.spec_path, s.to_json().encode("utf-8"))
        cmd = self._command or [self._python, "-B", "-m", MODULE_NAME, "--spec", str(self.spec_path)]
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = self._cwd + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._stderr_fh = open(Path(s.output_csv).with_suffix(".stderr.log"), "wb")
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_fh,
            cwd=self._cwd,
            env=env,
            # Pilot supervisor owns the session, including this collector.
            start_new_session=os.environ.get("TOPIC11_OWNED_PILOT") != "1",
            close_fds=True,
        )
        self._own_pid = self._proc.pid
        self._started = True
        deadline = time.monotonic() + timeout
        while True:
            rc = self._proc.poll()
            if os.path.exists(s.ready_path):
                try:
                    ready = json.loads(Path(s.ready_path).read_text(encoding="utf-8"))
                except ValueError:
                    ready = None
                if not isinstance(ready, dict) or ready.get("state") != "READY" or ready.get("pid") != self._own_pid:
                    self.kill_own_only()
                    raise CollectorStartError("TC-READY-BAD", f"ready file is not a READY marker of pid {self._own_pid}")
                return CollectorStartResult("STARTED", self._own_pid, ready)
            if rc is not None:
                raise CollectorStartError("TC-EXIT-EARLY", f"collector exited with code {rc} before READY")
            if time.monotonic() >= deadline:
                self.kill_own_only()
                raise CollectorStartError(
                    "TC-HANDSHAKE-TIMEOUT", f"no READY within {timeout:.3f} s; own process reaped"
                )
            time.sleep(0.005)

    def kill_own_only(self) -> bool:
        """Terminate (then kill) only the process this handle started."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            self._close_pipes()
            return False
        if proc.pid != self._own_pid:  # defensive: never signal a foreign PID
            raise TelemetryError("TC-PID", "process identity changed; refusing to signal")
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
        self._killed = True
        self._close_pipes()
        return True

    def _close_pipes(self) -> None:
        proc = self._proc
        if proc is not None and proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except OSError:
                pass
            self._stderr_fh = None

    def stop(self, timeout_s: float | None = None) -> CollectorResult:
        if self._result is not None:
            return self._result
        s = self.spec
        if self.observer == "off" or not self._started:
            self._result = CollectorResult(NOT_COLLECTED, None, None, None, None, False, s.kind, s.r2_id, s.plan_id)
            return self._result
        assert self._proc is not None
        timeout = float(timeout_s if timeout_s is not None else max(5.0, 4.0 * s.interval_s + 2.0))
        if self._proc.poll() is None:
            atomic_write_bytes(s.stop_path, b"stop\n")
            try:
                self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.kill_own_only()
        rc = self._proc.returncode
        self._close_pipes()
        done: dict | None = None
        if os.path.exists(s.done_path):
            try:
                done = json.loads(Path(s.done_path).read_text(encoding="utf-8"))
            except ValueError:
                done = None
        status = "KILLED" if self._killed else "INCOMPLETE"
        reason = None
        if done is not None and not self._killed:
            reason = done.get("exit_reason")
            meta = done.get("files", {}).get(Path(s.output_csv).name, {})
            child_status = done.get("status")
            csv_valid = os.path.exists(s.output_csv) and meta.get("sha256") == sha256_file(s.output_csv)
            if child_status == "COMPLETED" and csv_valid:
                status = "COMPLETED"
            elif child_status == "PARENT_GONE":
                status = "PARENT_GONE" if csv_valid else "INCOMPLETE"
        self._result = CollectorResult(
            status, rc, reason, Path(s.output_csv) if os.path.exists(s.output_csv) else None,
            done, self._killed, s.kind, s.r2_id, s.plan_id,
        )
        return self._result


# ---------------------------------------------------------------------------
# Sample analysis
# ---------------------------------------------------------------------------


def _load_csv(path: Path | str) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    if "t_mono_ns" not in header:
        raise TelemetryError("TL-HEADER", f"{path}: missing t_mono_ns column")
    return header, rows


def _times_from_rows(rows: Sequence[dict[str, str]]) -> list[int]:
    ts: list[int] = []
    for i, r in enumerate(rows):
        try:
            t = int(r["t_mono_ns"])
        except (TypeError, ValueError) as exc:
            raise TelemetryError("TL-PARSE", f"row {i}: t_mono_ns not an integer: {r.get('t_mono_ns')!r}") from exc
        ts.append(t)
    check_monotonic(ts)
    return ts


def check_monotonic(times_ns: Sequence[int]) -> None:
    """Reject duplicated, decreasing (wrapped/out-of-order) timestamps."""
    for i in range(1, len(times_ns)):
        if times_ns[i] == times_ns[i - 1]:
            raise TelemetryError("TL-DUP", f"duplicate timestamp at index {i}: {times_ns[i]}")
        if times_ns[i] < times_ns[i - 1]:
            raise TelemetryError(
                "TL-NONMONO", f"timestamp decreases at index {i}: {times_ns[i - 1]} -> {times_ns[i]}"
            )


def analyze_samples(
    csv_path: Path | str,
    *,
    requested_interval_s: float | None = None,
    max_gap_s: float | None = None,
    gap_factor: float = GAP_FACTOR,
    rel_dev_tol: float = 0.2,
) -> dict[str, Any]:
    """Interval distribution, gaps, coverage and deviation from the request."""
    _header, rows = _load_csv(csv_path)
    if not rows:
        raise TelemetryError("TL-EMPTY", f"{csv_path}: no samples")
    ts = _times_from_rows(rows)
    if len(ts) < 2:
        raise TelemetryError("TL-TOO-FEW", "at least 2 samples are required")
    req_ns: int | None = None
    if requested_interval_s is not None:
        req_ns = int(round(requested_interval_s * NS_PER_S))
    col = {r.get("requested_interval_ns", "") for r in rows}
    if col != {""}:
        try:
            col_vals = {int(v) for v in col}
        except ValueError as exc:
            raise TelemetryError("TL-PARSE", "requested_interval_ns column is not integer") from exc
        if len(col_vals) != 1:
            raise TelemetryError("TL-INTERVAL", f"requested_interval_ns is not constant: {sorted(col_vals)}")
        col_req = next(iter(col_vals))
        if req_ns is not None and col_req != req_ns:
            raise TelemetryError("TL-INTERVAL", f"requested {req_ns} ns != recorded column {col_req} ns")
        req_ns = col_req
    if req_ns is None or req_ns <= 0:
        raise TelemetryError("TL-INTERVAL", "requested interval unknown; pass requested_interval_s")
    diffs = [b - a for a, b in zip(ts, ts[1:])]
    ms = [d / NS_PER_MS for d in diffs]
    gap_thr = gap_factor * req_ns
    gaps = [d for d in diffs if d > gap_thr]
    missing = sum(max(0, int(round(d / req_ns)) - 1) for d in gaps)
    n = len(ts)
    span_s = (ts[-1] - ts[0]) / NS_PER_S
    mean_ms = (ts[-1] - ts[0]) / (n - 1) / NS_PER_MS
    median_ms = quantile_r7(ms, 0.5)
    req_ms = req_ns / NS_PER_MS
    out: dict[str, Any] = {
        "n_samples": n,
        "requested_interval_ms": req_ms,
        "interval_median_ms": median_ms,
        "interval_p95_ms": quantile_r7(ms, 0.95),
        "interval_max_ms": max(ms),
        "interval_mean_ms": mean_ms,
        "effective_rate_hz": 1000.0 / mean_ms,
        "gap_count": len(gaps),
        "missing_sample_estimate": missing,
        "max_gap_ms": max(ms),
        "coverage": n / (n + missing),
        "span_s": span_s,
        "rel_dev_median": (median_ms - req_ms) / req_ms,
        "rel_dev_mean": (mean_ms - req_ms) / req_ms,
    }
    out["interval_conformant"] = abs(out["rel_dev_median"]) <= rel_dev_tol
    if max_gap_s is not None:
        out["max_gap_limit_ms"] = max_gap_s * 1000.0
        out["max_gap_exceeded"] = out["max_gap_ms"] > max_gap_s * 1000.0
    reads = [r.get("read_ns", "") for r in rows]
    if all(v != "" for v in reads):
        try:
            read_ms = [int(v) / NS_PER_MS for v in reads]
        except ValueError as exc:
            raise TelemetryError("TL-PARSE", "read_ns column is not integer") from exc
        out["read_median_ms"] = quantile_r7(read_ms, 0.5)
        out["read_p95_ms"] = quantile_r7(read_ms, 0.95)
        out["read_max_ms"] = max(read_ms)
    return out


def load_power_samples(csv_path: Path | str, column: str = "vdd_in_w") -> list[tuple[int, float | None]]:
    """(t_mono_ns, watts or None) pairs; blank cells stay None, never 0."""
    header, rows = _load_csv(csv_path)
    if column not in header:
        raise TelemetryError("TL-HEADER", f"{csv_path}: missing column {column}")
    ts = _times_from_rows(rows)
    out: list[tuple[int, float | None]] = []
    for t, r in zip(ts, rows):
        raw = r[column]
        if raw == "":
            out.append((t, None))
            continue
        try:
            v = float(raw)
        except ValueError as exc:
            raise TelemetryError("TL-PARSE", f"non-numeric {column} at t={t}: {raw!r}") from exc
        out.append((t, v if math.isfinite(v) else None))
    return out


# ---------------------------------------------------------------------------
# Window-aligned energy integration (A.1 new-collection rule)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IdleBaseline:
    """Idle power reference.  ``method``: constant | pre | mean | linear."""

    method: str
    pre_w: float | None = None
    post_w: float | None = None
    t_pre_ns: int | None = None
    t_post_ns: int | None = None

    @classmethod
    def constant(cls, watts: float) -> "IdleBaseline":
        return cls("constant", pre_w=float(watts))

    def drift_w(self) -> float | None:
        if self.pre_w is None or self.post_w is None:
            return None
        return self.post_w - self.pre_w

    def integral_j(self, t0_ns: int, t1_ns: int) -> tuple[float | None, str]:
        """Integral of the idle power over [t0, t1] in joules, or (None, status)."""
        dur = (t1_ns - t0_ns) / NS_PER_S
        m = self.method
        if m in ("constant", "pre"):
            return (None, "BASELINE_NOT_MEASURED") if self.pre_w is None else (self.pre_w * dur, "OK")
        if m == "mean":
            if self.pre_w is None or self.post_w is None:
                return None, "BASELINE_NOT_MEASURED"
            return 0.5 * (self.pre_w + self.post_w) * dur, "OK"
        if m == "linear":
            if None in (self.pre_w, self.post_w, self.t_pre_ns, self.t_post_ns):
                return None, "BASELINE_NOT_MEASURED"
            assert self.t_pre_ns is not None and self.t_post_ns is not None
            assert self.pre_w is not None and self.post_w is not None
            if self.t_post_ns <= self.t_pre_ns:
                return None, "BASELINE_NOT_MEASURED"
            if t0_ns < self.t_pre_ns or t1_ns > self.t_post_ns:
                return None, "BASELINE_OUT_OF_RANGE"
            span = self.t_post_ns - self.t_pre_ns

            def at(t: int) -> float:
                return self.pre_w + (self.post_w - self.pre_w) * ((t - self.t_pre_ns) / span)  # type: ignore[operator]

            return 0.5 * (at(t0_ns) + at(t1_ns)) * dur, "OK"
        raise TelemetryError("TL-BASELINE", f"unknown baseline method {m!r}")


def _coerce_baseline(b: IdleBaseline | float | int | None) -> IdleBaseline | None:
    if b is None or isinstance(b, IdleBaseline):
        return b
    if isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b):
        raise TelemetryError("TL-BASELINE", f"idle baseline must be IdleBaseline, finite float or None: {b!r}")
    return IdleBaseline.constant(float(b))


def _integrate_interval(
    samples: Sequence[tuple[int, float | None]],
    t0: int,
    t1: int,
    n_windows: int,
    busy_ns: int,
    idle: IdleBaseline | None,
    max_gap_ns: int,
    *,
    allow_observer_overhead_subtraction: bool = False,
    include_legacy_product: bool = False,
) -> dict[str, Any]:
    if allow_observer_overhead_subtraction:
        raise TelemetryError(
            "TL-NO-OBS-SUBTRACT",
            "refusing to subtract unverified observer overhead from measured power/energy",
        )
    if n_windows < 1 or t1 <= t0:
        raise TelemetryError("TL-WINDOWS", "need at least one window and a positive interval")
    if not isinstance(max_gap_ns, int) or isinstance(max_gap_ns, bool) or max_gap_ns <= 0:
        raise TelemetryError("TL-GAP-LIMIT", "max_gap_ns must be a positive int")
    check_monotonic([t for t, _ in samples])
    valid = [(t, float(p)) for t, p in samples if p is not None and math.isfinite(p)]
    times = [t for t, _ in valid]
    span_ns = t1 - t0
    busy_clamped_ns = min(max(0, busy_ns), span_ns)
    busy_frac = busy_clamped_ns / span_ns
    other_frac = max(0.0, 1.0 - busy_frac)
    mean_window_wall_ms = (busy_ns / n_windows) / NS_PER_MS if busy_ns > 0 else 0.0
    res: dict[str, Any] = {
        "status": "OK",
        "n_windows": n_windows,
        "t0_ns": t0,
        "t1_ns": t1,
        "duration_s": span_ns / NS_PER_S,
        "total_mj_per_window": None,
        "increment_mj_per_window": None,
        "increment_status": "BASELINE_NOT_MEASURED" if idle is None else "PENDING",
        "mean_power_w": None,
        "raw_power_w": None,
        "delta_power_w": None,
        "mean_idle_w": None,
        "idle_drift_w": None if idle is None else idle.drift_w(),
        "window_busy_fraction": busy_frac,
        "other_time_fraction": other_frac,
        "unaccounted_wall_fraction": other_frac,
        "observer_overhead_subtracted": False,
        "gaps": [],
        "covered_s": 0.0,
    }
    if include_legacy_product:
        res["mean_window_wall_ms"] = mean_window_wall_ms
        res["legacy_total_mj_per_window"] = None
        res["legacy_increment_mj_per_window"] = None
    # two-sided bracket at both interval ends
    a0 = bisect.bisect_right(times, t0) - 1
    b0 = bisect.bisect_left(times, t0)
    a1 = bisect.bisect_right(times, t1) - 1
    b1 = bisect.bisect_left(times, t1)
    if a0 < 0 or b0 >= len(times) or a1 < 0 or b1 >= len(times):
        res["status"] = "BOUNDARY_UNBRACKETED"
        return res
    chain = valid[a0 : b1 + 1]
    gaps = []
    covered_ns = 0
    for (ta, _pa), (tb, _pb) in zip(chain, chain[1:]):
        if tb - ta > max_gap_ns:
            gaps.append({"t_from_ns": ta, "t_to_ns": tb, "gap_ns": tb - ta})
        else:
            covered_ns += max(0, min(tb, t1) - max(ta, t0))
    res["gaps"] = gaps
    res["covered_s"] = covered_ns / NS_PER_S
    if gaps:
        res["status"] = "GAP_EXCEEDED"
        return res

    def interp(ta: int, pa: float, tb: int, pb: float, t: int) -> float:
        return pa if tb == ta else pa + (pb - pa) * ((t - ta) / (tb - ta))

    p_start = interp(valid[a0][0], valid[a0][1], valid[b0][0], valid[b0][1], t0)
    p_end = interp(valid[a1][0], valid[a1][1], valid[b1][0], valid[b1][1], t1)
    pts = [(t0, p_start)]
    pts.extend((t, p) for t, p in valid[b0 : a1 + 1] if t0 < t < t1)
    pts.append((t1, p_end))
    area = math.fsum(0.5 * (pa + pb) * ((tb - ta) / NS_PER_S) for (ta, pa), (tb, pb) in zip(pts, pts[1:]))
    mean_p = area / res["duration_s"]
    res["total_mj_per_window"] = 1000.0 * area / n_windows
    res["mean_power_w"] = mean_p
    res["raw_power_w"] = mean_p
    if include_legacy_product:
        res["legacy_total_mj_per_window"] = mean_p * mean_window_wall_ms
    if idle is not None:
        idle_j, st = idle.integral_j(t0, t1)
        res["increment_status"] = st
        if idle_j is not None:
            mean_idle = idle_j / res["duration_s"]
            delta_p = mean_p - mean_idle
            # Strictly preserve sign (negative increments are never clipped to 0).
            res["increment_mj_per_window"] = 1000.0 * (area - idle_j) / n_windows
            res["mean_idle_w"] = mean_idle
            res["delta_power_w"] = delta_p
            if include_legacy_product:
                res["legacy_increment_mj_per_window"] = delta_p * mean_window_wall_ms
    return res


def integrate_window_power(
    samples: Sequence[tuple[int, float | None]],
    windows_ns: Sequence[tuple[int, int]],
    idle_baseline: IdleBaseline | float | None = None,
    *,
    max_gap_ns: int,
    allow_observer_overhead_subtraction: bool = False,
) -> dict[str, Any]:
    """Energy per window from the first complete window start to the last end.

    Outputs BOTH the full-span trapezoid integral (``total_mj_per_window``,
    ``increment_mj_per_window``) AND the R1 legacy product formula
    (``legacy_total_mj_per_window``, ``legacy_increment_mj_per_window``)
    side-by-side, along with ``raw_power_w``, ``delta_power_w``, and
    ``unaccounted_wall_fraction``.  Negative increments strictly retain their
    sign, and subtracting unverified observer overhead is refused.
    """
    if not windows_ns:
        raise TelemetryError("TL-WINDOWS", "no windows")
    busy = 0
    prev_end: int | None = None
    for i, (b, e) in enumerate(windows_ns):
        if e <= b:
            raise TelemetryError("TL-WINDOWS", f"window {i}: end {e} <= begin {b}")
        if prev_end is not None and b < prev_end:
            raise TelemetryError("TL-WINDOWS", f"window {i} overlaps or precedes the previous window")
        busy += e - b
        prev_end = e
    return _integrate_interval(
        samples,
        windows_ns[0][0],
        windows_ns[-1][1],
        len(windows_ns),
        busy,
        _coerce_baseline(idle_baseline),
        max_gap_ns,
        allow_observer_overhead_subtraction=allow_observer_overhead_subtraction,
        include_legacy_product=True,
    )


def integrate_periodic_power(
    samples: Sequence[tuple[int, float | None]],
    window_starts_ns: Sequence[int],
    period_ns: int,
    idle_baseline: IdleBaseline | float | None = None,
    *,
    max_gap_ns: int,
    window_ends_ns: Sequence[int] | None = None,
    allow_observer_overhead_subtraction: bool = False,
) -> dict[str, Any]:
    """1 Hz style: integrate whole schedule periods (sleep included), divide by N.

    Validates ``window_ends_ns`` length, ``end > start``, and non-overlapping
    windows.  Handles overruns without negative ``other_time_fraction``, reporting
    ``overrun_count``, ``actual_hz``, ``raw_total_power_w``, and ``mean_delta_power_w``.
    """
    if not window_starts_ns or isinstance(period_ns, bool) or not isinstance(period_ns, int) or period_ns <= 0:
        raise TelemetryError("TL-WINDOWS", "need window starts and a positive integer period")
    starts = [int(s) for s in window_starts_ns]
    check_monotonic(starts)
    ends: list[int] | None = None
    busy = 0
    overrun_count = 0
    if window_ends_ns is not None:
        ends = [int(e) for e in window_ends_ns]
        if len(ends) != len(starts):
            raise TelemetryError(
                "TL-WINDOWS",
                f"window_ends_ns length {len(ends)} != window_starts_ns length {len(starts)}",
            )
        prev_end: int | None = None
        for i, (s, e) in enumerate(zip(starts, ends)):
            if e <= s:
                raise TelemetryError("TL-WINDOWS", f"periodic window {i}: end {e} <= start {s}")
            if prev_end is not None and s < prev_end:
                raise TelemetryError("TL-WINDOWS", f"periodic window {i} overlaps previous window end {prev_end}")
            dur = e - s
            busy += dur
            if dur >= period_ns:
                overrun_count += 1
            prev_end = e
        t1 = max(starts[-1] + period_ns, ends[-1])
    else:
        for a, b in zip(starts, starts[1:]):
            if (b - a) > period_ns:
                overrun_count += 1
        t1 = starts[-1] + period_ns
    t0 = starts[0]
    res = _integrate_interval(
        samples,
        t0,
        t1,
        len(starts),
        busy,
        _coerce_baseline(idle_baseline),
        max_gap_ns,
        allow_observer_overhead_subtraction=allow_observer_overhead_subtraction,
        include_legacy_product=False,
    )
    duration_s = res["duration_s"]
    res["overrun_count"] = overrun_count
    res["actual_hz"] = len(starts) / duration_s if duration_s > 0.0 else None
    res["raw_total_power_w"] = res["raw_power_w"]
    res["mean_delta_power_w"] = res["delta_power_w"]
    res["idle_sleep_fraction"] = res["other_time_fraction"]
    return res


if __name__ == "__main__":
    sys.exit(main())
