"""Plan-driven, isolated-subprocess Pilot task executors for Topic 11 R2 Stage 2.

Pure Python 3.10+ standard library at module import time (no top-level torch,
numpy, scipy, h5py, or matplotlib).

Implements all 10 Pilot v2 ``experiment_kind`` executors defined in
``scripts/remote_workflow/jetson_pack/configs/pilot-plan.json`` (plus legacy ``baseline_drift`` compatibility):
  1. ``hardware_precheck``  : readonly probe + settle_s + idle_s telemetry -> 4 real artifacts
  2. ``empty_shell``        : isolated child (cpu/gpu/trt_shell) + parent LaunchHandshake & external ProcessMemorySampler
  3. ``pulse_calibration``  : cpu_pulse (128 MiB touch-page) / gpu_pulse (256 MiB CUDA/adapter) + external rss_trace.csv
  4. ``functional_check``   : isolated child [0,1,2,57,698,699,0] + contiguous_check_count + Q3 ULP & wraparound check
  5. ``observer_aa``        : isolated child(ren) full count windows + warmup + per-window analyze_aa_noise
  6. ``observer_ab``        : strict AB vs BA sequential isolated subprocesses + sandwich idle + analyze_observer_ab_ba
  7. ``warmup_traj``        : isolated child from window start + concurrent gpu_freq_trace + WarmupPolicy.evaluate
  8. ``power_interval``     : sandwich pre/post idle (NO 5.0W default!) + sustained OR 1 Hz replay (dual-proof legal skip) + cooldown (>120s PAUSED_COOLDOWN) + dual-formula trapezoid/legacy energy
  9. ``memory_startup``     : isolated child (CPU hides GPU, TRT engine_path, slim_deploy via load_slim_asset) + parent LaunchHandshake & external ProcessMemorySampler + Bartlett post-exit recovery strictly AFTER child.wait()
 10. ``timing_resolution``  : isolated child block_sizes x repeats empty & same-library resolution_probe

Every output file is rendered in its exact typed format via ``verification.artifacts``
(``render_csv_bytes``, ``render_jsonl_bytes``, ``render_json_bytes``) and
published atomically via ``dispatch.plan.atomic_publish``.  NEVER writes summary JSON
into ``.csv`` or ``.jsonl`` and NEVER clones bytes across distinct filenames.
"""
from __future__ import annotations

import csv
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Protocol, Sequence

from scripts.remote_workflow.jetson_pack.benchmark import (
    BATCH_SCHEMA_VERSION,
    FIRST_WINDOW_CENTER_S,
    POWER_MODE_CONTRACTS,
    REALTIME_DEADLINE_MS,
    WINDOW_COUNT,
    deploy_loader as dl,
    plan_b_memory as bm,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)
from scripts.remote_workflow.jetson_pack.dispatch import plan as ep
from scripts.remote_workflow.jetson_pack.measurement import memory_probe as mp
from scripts.remote_workflow.jetson_pack.measurement import telemetry_collector as tc
from scripts.remote_workflow.jetson_pack.measurement import timing_core as tcore
from scripts.remote_workflow.jetson_pack.verification import artifacts as ea
from scripts.remote_workflow.jetson_pack.verification import precision_audit as pa

# ---------------------------------------------------------------------------
# Controllable Execution Clock (Real in production; Virtual ONLY in opt-in tests)
# ---------------------------------------------------------------------------


class ExecutionClock(Protocol):
    is_virtual: bool

    def now_ns(self) -> int: ...

    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...

    def wall_utc(self, mono_ns: int | None = None) -> str: ...


class RealExecutionClock:
    """Production wall/monotonic clock backed by ``time.monotonic_ns`` / ``time.sleep``."""

    is_virtual: bool = False

    def __init__(self) -> None:
        self._wall_offset_ns = time.time_ns() - time.monotonic_ns()

    def now_ns(self) -> int:
        return time.monotonic_ns()

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0.0:
            time.sleep(float(seconds))

    def advance_ns(self, delta_ns: int) -> int:
        return time.monotonic_ns()

    def tick_ns(self, min_delta_ns: int = 1) -> int:
        return time.monotonic_ns()

    def wall_utc(self, mono_ns: int | None = None) -> str:
        if mono_ns is None:
            return utc_now_iso()
        epoch_s = (int(mono_ns) + self._wall_offset_ns) / 1e9
        return datetime.fromtimestamp(epoch_s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class VirtualExecutionClock:
    """Deterministic virtual clock for offline L2 integration tests ONLY.

    Executes every real loop iteration, sample interval, timestamp, and steady-window
    slice without burning real minutes of wall time.  NEVER silently enabled in production.
    """

    is_virtual: bool = True

    def __init__(self, *, start_ns: int | None = None) -> None:
        base = int(start_ns) if start_ns is not None else max(1_000_000_000, time.monotonic_ns())
        self._now_ns: int = max(1_000_000_000, base)
        self._wall_offset_ns: int = time.time_ns() - self._now_ns

    def now_ns(self) -> int:
        return self._now_ns

    def monotonic(self) -> float:
        return self._now_ns / 1_000_000_000.0

    def sleep(self, seconds: float) -> None:
        if seconds > 0.0:
            self._now_ns += max(1, int(round(float(seconds) * 1_000_000_000.0)))

    def advance_ns(self, delta_ns: int) -> int:
        if delta_ns > 0:
            self._now_ns += int(delta_ns)
        return self._now_ns

    def set_min_ns(self, target_ns: int) -> int:
        if int(target_ns) > self._now_ns:
            self._now_ns = int(target_ns)
        return self._now_ns

    def tick_ns(self, min_delta_ns: int = 1_000) -> int:
        self._now_ns += max(1, int(min_delta_ns))
        return self._now_ns

    def wall_utc(self, mono_ns: int | None = None) -> str:
        t_ns = self._now_ns if mono_ns is None else int(mono_ns)
        epoch_s = (t_ns + self._wall_offset_ns) / 1e9
        return datetime.fromtimestamp(epoch_s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def resolve_execution_clock(req: Mapping[str, Any]) -> RealExecutionClock | VirtualExecutionClock:
    """Return production RealExecutionClock unless an offline test explicitly opts into VirtualExecutionClock."""
    exec_env = str(req.get("execution_env") or "").lower()
    injected = req.get("_clock")
    if injected is not None:
        if exec_env == "formal":
            raise ValueError("E_FORMAL_VIRTUAL_CLOCK_FORBIDDEN: custom _clock is forbidden under execution_env='formal'")
        return injected  # type: ignore[return-value]
    if bool(req.get("virtual_clock", False)):
        if exec_env == "formal":
            raise ValueError("E_FORMAL_VIRTUAL_CLOCK_FORBIDDEN: virtual_clock=True is forbidden under execution_env='formal'")
        start_ns = req.get("virtual_start_ns")
        return VirtualExecutionClock(start_ns=int(start_ns) if start_ns is not None else None)
    return RealExecutionClock()


# ---------------------------------------------------------------------------
# Canonical CSV Column Sets (strictly aligned with contracts/artifact_schema.md & verification.artifacts.py)
# ---------------------------------------------------------------------------

IDLE_TELEMETRY_COLS: tuple[str, ...] = (
    "sample_idx",
    "t_mono_ns",
    "t_wall_utc",
    "vdd_in_w",
    "vdd_cpu_gpu_cv_w",
    "vdd_soc_w",
    "tj_c",
    "gpu_freq_hz",
    "fan_rpm",
)

INA_TRACE_COLS: tuple[str, ...] = IDLE_TELEMETRY_COLS + ("phase",)

GPU_FREQ_TRACE_COLS: tuple[str, ...] = (
    "sample_idx",
    "t_mono_ns",
    "t_wall_utc",
    "gpu_freq_hz",
    "tj_c",
    "cpu_freq_khz",
)

COOLDOWN_COLS: tuple[str, ...] = (
    "sample_idx",
    "t_mono_ns",
    "t_wall_utc",
    "elapsed_s",
    "tj_c",
    "idle_tj_c",
    "margin_c",
    "vdd_in_w",
)

PER_WINDOW_COLS: tuple[str, ...] = (
    "seq_idx",
    "window_idx",
    "t_begin_ns",
    "t_end_ns",
    "wall_ms",
    "stage_a_ms",
    "stage_b_ms",
    "stage_c_ms",
    "gap_ns",
    "pred_range_km",
    "window_center_s",
    "overrun",
    "wrap_flag",
)

PAIR_WINDOW_COLS: tuple[str, ...] = PER_WINDOW_COLS + ("leg", "observer", "execution_slot")

SUSTAINED_WINDOW_COLS: tuple[str, ...] = (
    "seq_idx",
    "window_idx",
    "t_begin_ns",
    "t_end_ns",
    "wall_ms",
    "stage_a_ms",
    "stage_b_ms",
    "stage_c_ms",
    "gap_ns",
    "pred_range_km",
    "in_steady",
    "wrap_flag",
)

REPLAY_1HZ_WINDOW_COLS: tuple[str, ...] = (
    "seq_idx",
    "window_idx",
    "t_begin_ns",
    "t_end_ns",
    "wall_ms",
    "elapsed_s",
    "sleep_s",
    "period_actual_s",
    "pred_range_km",
    "overrun",
    "in_steady",
)

RSS_TRACE_EXPORT_COLS: tuple[str, ...] = (
    "t_mono_ns",
    "pid",
    "start_ticks",
    "vm_rss_bytes",
    "vm_hwm_bytes",
    "pss_bytes",
    "mem_available_bytes",
    "swap_free_bytes",
    "threads",
    "boundary_phase",
    "pid_ok",
    "proc_gone",
    "final_read",
    "smaps_attempted",
    "smaps_rss_bytes",
    "smaps_pss_bytes",
    "read_ns",
    "requested_interval_ms",
    "actual_interval_ms",
)

PREDICTION_CHECK_COLS: tuple[str, ...] = (
    "seq_idx",
    "window_idx",
    "pred_range_km",
    "is_finite",
    "loader_variant",
    "backend",
    "config_id",
)

VALID_PILOT_LOADERS: tuple[str, ...] = (
    "legacy_checkpoint",
    "slim_deploy",
    "trt_host",
    "reference",
)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _jr():
    from scripts.remote_workflow.jetson_pack.benchmark import runner as jr

    return jr


def _common_json_envelope(
    *,
    schema: str,
    task: Mapping[str, Any],
    mode: str,
    execution_env: str,
    r2_id: str,
    plan_id: str,
    effective_parameters: Mapping[str, Any],
    status: str,
) -> dict[str, Any]:
    return {
        "schema": schema,
        "task_id": str(task.get("task_id") or ""),
        "mode": mode,
        "execution_env": execution_env,
        "r2_id": r2_id,
        "plan_id": plan_id,
        "effective_parameters": dict(effective_parameters),
        "status": status,
    }


def _resolve_sysfs_root(
    req: Mapping[str, Any],
    raw_dir: Path,
    *,
    mode: str,
    fixture_mode: bool,
) -> Path:
    jr = _jr()
    if req.get("sysfs_root"):
        return Path(str(req["sysfs_root"])).resolve()
    if fixture_mode:
        root = jr._create_synthetic_sysfs(raw_dir / ".fixture_sysfs", mode=mode)
        # Ensure INA3221 hardware metadata files exist for hardware_precheck meta audit
        hw0 = root / "class" / "hwmon" / "hwmon0"
        if hw0.is_dir():
            if not (hw0 / "samples").exists():
                (hw0 / "samples").write_text("1\n", encoding="utf-8")
            if not (hw0 / "update_interval").exists():
                (hw0 / "update_interval").write_text("6\n", encoding="utf-8")
            if not (hw0 / "shunt_resistor").exists():
                (hw0 / "shunt_resistor").write_text("5000\n", encoding="utf-8")
            for idx in (1, 2, 3):
                if not (hw0 / f"in{idx}_shunt_resistor").exists():
                    (hw0 / f"in{idx}_shunt_resistor").write_text("5000\n", encoding="utf-8")
        return root
    return Path("/sys")


def _read_ina3221_meta(sysfs_root: Path) -> dict[str, Any]:
    jr = _jr()
    ina = jr.discover_ina3221_sensors(sysfs_root)
    if not ina.get("found"):
        return {
            "found": False,
            "samples": None,
            "update_interval": None,
            "shunt_resistors": {},
            "channels": {},
            "error": ina.get("error"),
        }
    hw = Path(str(ina["hwmon_path"]))

    def _num(p: Path) -> float | None:
        raw = jr._read_text_optional(p)
        if raw is None or raw == "":
            return None
        try:
            v = float(raw)
            return v if math.isfinite(v) else None
        except ValueError:
            return None

    samples = _num(hw / "samples")
    if samples is None:
        samples = _num(hw / "device" / "samples")
    update_iv = _num(hw / "update_interval")
    if update_iv is None:
        update_iv = _num(hw / "device" / "update_interval")
    dev_shunt = _num(hw / "shunt_resistor")
    if dev_shunt is None:
        dev_shunt = _num(hw / "device" / "shunt_resistor")

    shunts: dict[str, float | None] = {}
    for label, ch in (ina.get("channels") or {}).items():
        idx = ch.get("channel_idx")
        val = None
        if idx is not None:
            for cand in (
                hw / f"in{idx}_shunt",
                hw / f"shunt_resistor{idx}",
                hw / f"curr{idx}_shunt_resistor",
                hw / f"in{idx}_shunt_resistor",
            ):
                val = _num(cand)
                if val is not None:
                    break
        shunts[label] = val if val is not None else dev_shunt

    return {
        "found": True,
        "hwmon_path": str(hw),
        "samples": samples,
        "update_interval": update_iv,
        "shunt_resistor": dev_shunt,
        "shunt_resistors": shunts,
        "channels": ina.get("channels") or {},
    }


def _collect_telemetry_rows(
    raw_dir: Path,
    tag_name: str,
    *,
    duration_s: float,
    interval_ms: float,
    sysfs_root: Path,
    r2_id: str,
    plan_id: str,
    phase_label: str,
    phase_shift_ms: float = 0.0,
    fixture_mode: bool,
    clock: RealExecutionClock | VirtualExecutionClock,
    require_ina: bool = True,
    start_sample_idx: int = 0,
    kind: str = "pilot",
    strict_idle: bool = False,
) -> list[dict[str, Any]]:
    """Collect real sysfs telemetry rows over ``duration_s`` at ``interval_ms`` (with optional ``phase_shift_ms``).

    In real-clock mode spawns an independent ``TelemetryCollectorHandle(observer='on')``
    subprocess.  In explicit virtual-clock test mode reads real ``SysfsReader`` files
    at every deterministic scheduled tick across the full ``duration_s``.
    """
    jr = _jr()
    if interval_ms <= 0.0:
        raise ValueError(f"E_INVALID_INTERVAL: telemetry interval_ms must be > 0, got {interval_ms!r}")
    interval_s = float(interval_ms) / 1000.0
    phase_offset_s = float(phase_shift_ms) / 1000.0
    if phase_offset_s < 0.0 or phase_offset_s >= interval_s:
        phase_offset_s = phase_offset_s % interval_s if phase_offset_s > 0.0 else 0.0

    ina_info = jr.discover_ina3221_sensors(sysfs_root)
    if require_ina and not ina_info.get("found"):
        raise FileNotFoundError(f"E_MISSING_SYSFS: INA3221 sensors not found under {sysfs_root}")

    tel_dir = raw_dir / f"tel_{tag_name}"
    tel_dir.mkdir(parents=True, exist_ok=True)
    spec = tc.SamplerSpec(
        kind=kind,
        r2_id=r2_id,
        plan_id=plan_id,
        interval_s=interval_s,
        max_gap_s=max(interval_s * 4.0, 0.5),
        output_csv=str((tel_dir / "samples.csv").resolve()),
        ready_path=str((tel_dir / "ready.json").resolve()),
        stop_path=str((tel_dir / "stop.flag").resolve()),
        done_path=str((tel_dir / "done.json").resolve()),
        parent_pid=os.getpid(),
        sysfs_root=str(sysfs_root.resolve()),
        handshake_timeout_s=10.0,
        max_runtime_s=3600.0,
        phase_offset_s=phase_offset_s,
    )

    if clock.is_virtual:
        reader = tc.SysfsReader(spec)
        fan_info = jr.discover_fan_sensors(sysfs_root)
        rows: list[dict[str, Any]] = []
        if phase_offset_s > 0.0:
            clock.sleep(phase_offset_s)
        t_start = clock.monotonic()
        idx = int(start_sample_idx)
        n_steps = max(2, int(math.ceil(max(0.0, float(duration_s)) / interval_s)) + 1)
        prev_ns = 0
        for step_i in range(n_steps):
            if step_i > 0:
                clock.sleep(interval_s)
            t_ns = clock.now_ns()
            if t_ns <= prev_ns:
                t_ns = clock.tick_ns(1_000)
            prev_ns = t_ns
            sample = reader.read()
            fan_rpm = sample.get("fan_rpm")
            if fan_rpm is None and fan_info.get("rpm_path"):
                raw_rpm = jr._read_text_optional(Path(str(fan_info["rpm_path"])))
                if raw_rpm is not None:
                    try:
                        fan_rpm = float(raw_rpm)
                    except ValueError:
                        fan_rpm = None
            vdd_in = sample.get("vdd_in_w")
            if require_ina and (vdd_in is None or not math.isfinite(float(vdd_in))):
                raise RuntimeError(f"E_MISSING_SYSFS: missing finite vdd_in_w reading under {sysfs_root}")
            rows.append(
                {
                    "sample_idx": idx,
                    "t_mono_ns": int(t_ns),
                    "t_wall_utc": clock.wall_utc(t_ns),
                    "vdd_in_w": "" if vdd_in is None else round(float(vdd_in), 6),
                    "vdd_cpu_gpu_cv_w": "" if sample.get("vdd_cpu_gpu_cv_w") is None else round(float(sample["vdd_cpu_gpu_cv_w"]), 6),
                    "vdd_soc_w": "" if sample.get("vdd_soc_w") is None else round(float(sample["vdd_soc_w"]), 6),
                    "tj_c": "" if sample.get("tj_c") is None else round(float(sample["tj_c"]), 3),
                    "gpu_freq_hz": "" if sample.get("gpu_cur_freq_hz") is None else int(round(float(sample["gpu_cur_freq_hz"]))),
                    "cpu_freq_khz": "" if sample.get("cpu_max_cur_khz") is None else int(round(float(sample["cpu_max_cur_khz"]))),
                    "fan_rpm": "" if fan_rpm is None else round(float(fan_rpm), 2),
                    "phase": phase_label,
                }
            )
            idx += 1
            if step_i >= 1 and (clock.monotonic() - t_start) >= float(duration_s):
                break
        return rows

    # Real wall-clock execution via external TelemetryCollectorHandle subprocess
    handle = tc.TelemetryCollectorHandle(spec, observer="on")
    handle.start()
    try:
        clock.sleep(max(float(duration_s), interval_s * 2.2))
    finally:
        stop_res = handle.stop()

    samples_path = Path(stop_res.samples_path or spec.output_csv)
    if stop_res.exit_code != 0 or not samples_path.is_file():
        raise RuntimeError(
            f"E_TELEMETRY_COLLECTOR_FAILED: collector exit={stop_res.exit_code}, status={stop_res.status}"
        )
    if strict_idle and (stop_res.status != "COMPLETED" or stop_res.exit_reason != "stop_file"):
        raise RuntimeError(f"E_IDLE_COLLECTOR: {stop_res.status} {stop_res.exit_reason}")
    return _convert_collector_csv_to_schema_rows(
        samples_path,
        clock=clock,
        phase_label=phase_label,
        start_sample_idx=start_sample_idx,
        sysfs_root=sysfs_root,
        require_ina=require_ina,
        strict_idle=strict_idle,
    )


def _convert_collector_csv_to_schema_rows(
    csv_path: Path,
    *,
    clock: RealExecutionClock | VirtualExecutionClock,
    phase_label: str,
    start_sample_idx: int = 0,
    sysfs_root: Path | None = None,
    require_ina: bool = True,
    strict_idle: bool = False,
) -> list[dict[str, Any]]:
    jr = _jr()
    fallback_rpm: float | None = None
    if sysfs_root is not None and not strict_idle:
        fan_info = jr.discover_fan_sensors(sysfs_root)
        if fan_info.get("rpm_path"):
            raw_rpm = jr._read_text_optional(Path(str(fan_info["rpm_path"])))
            if raw_rpm is not None:
                try:
                    fallback_rpm = float(raw_rpm)
                except ValueError:
                    fallback_rpm = None

    rows: list[dict[str, Any]] = []
    idx = int(start_sample_idx)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            t_ns = int(r["t_mono_ns"])
            vdd_in_s = str(r.get("vdd_in_w") or "").strip()
            if strict_idle and (not vdd_in_s or not math.isfinite(float(vdd_in_s)) or float(vdd_in_s) <= 0):
                raise RuntimeError(f"E_IDLE_POWER: missing or invalid VDD_IN at {t_ns}")
            if require_ina and not vdd_in_s:
                continue
            fan_rpm_s = str(r.get("fan_rpm") or "").strip()
            if not fan_rpm_s and fallback_rpm is not None:
                fan_rpm_s = f"{fallback_rpm:.2f}"
            rows.append(
                {
                    "sample_idx": idx,
                    "t_mono_ns": t_ns,
                    "t_wall_utc": clock.wall_utc(t_ns),
                    "vdd_in_w": float(vdd_in_s) if vdd_in_s else "",
                    "vdd_cpu_gpu_cv_w": float(r["vdd_cpu_gpu_cv_w"]) if str(r.get("vdd_cpu_gpu_cv_w") or "").strip() else "",
                    "vdd_soc_w": float(r["vdd_soc_w"]) if str(r.get("vdd_soc_w") or "").strip() else "",
                    "tj_c": float(r["tj_c"]) if str(r.get("tj_c") or "").strip() else "",
                    "gpu_freq_hz": int(round(float(r["gpu_cur_freq_hz"]))) if str(r.get("gpu_cur_freq_hz") or "").strip() else "",
                    "cpu_freq_khz": int(round(float(r["cpu_max_cur_khz"]))) if str(r.get("cpu_max_cur_khz") or "").strip() else "",
                    "fan_rpm": float(fan_rpm_s) if fan_rpm_s else "",
                    "phase": phase_label,
                }
            )
            idx += 1
    if require_ina and len(rows) < 2:
        raise RuntimeError(f"E_MISSING_SYSFS: collector produced {len(rows)} valid INA rows (< 2) at {csv_path}")
    return rows


def _mean_vdd_in(rows: Sequence[Mapping[str, Any]]) -> tuple[float | None, int | None, float | None]:
    vals = [float(r["vdd_in_w"]) for r in rows if str(r.get("vdd_in_w", "")).strip() != ""]
    tjs = [float(r["tj_c"]) for r in rows if str(r.get("tj_c", "")).strip() != ""]
    ts = [int(r["t_mono_ns"]) for r in rows if str(r.get("t_mono_ns", "")).strip() != ""]
    mean_w = (math.fsum(vals) / len(vals)) if vals else None
    mid_ns = ts[len(ts) // 2] if ts else None
    mean_tj = (math.fsum(tjs) / len(tjs)) if tjs else None
    return mean_w, mid_ns, mean_tj


def _timing_csv_to_schema_rows(
    timing_csv: Path,
    *,
    extra_cols: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Convert timing_core per_window.csv into exact artifact_schema.md per_window row dicts."""
    def duration_ns(value: str) -> int:
        # timing_core writes integer ns as unsigned milliseconds with six decimals.
        whole, _, fraction = value.partition(".")
        if not (whole.isdecimal() and len(fraction) == 6 and fraction.isdecimal()):
            raise ValueError(f"E_TIMING_DURATION: invalid millisecond duration {value!r}")
        return int(whole) * 1_000_000 + int(fraction)

    out: list[dict[str, Any]] = []
    with timing_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            begin, end = int(row["t_mono_begin_ns"]), int(row["t_mono_end_ns"])
            if (int(row["seq"]) != len(out) or begin < 0 or end < begin
                    or (out and begin < out[-1]["t_end_ns"])):
                raise ValueError(f"E_TIMING_ORDER: non-monotonic sequence at row {len(out)}")
            wall_ns = duration_ns(row["wall_ms"])
            gap_ns = duration_ns(row["gap_ms"])
            stages = [duration_ns(row[f"stage_{s}_ms"]) for s in "abc"]
            components = sum(stages) + gap_ns
            if (abs(end - begin - wall_ns) > 2100 or abs(end - begin - components) > 2100
                    or abs(wall_ns - components) > 2100):
                raise ValueError(f"E_TIMING_SPAN: inconsistent window durations at row {len(out)}")
            if int(row["t_perf_begin_ns"]) != begin:
                raise ValueError(f"E_TIMING_CLOCK: inconsistent shared start at row {len(out)}")
            wall_ms = wall_ns / 1_000_000
            stage_a_ms, stage_b_ms, stage_c_ms = (v / 1_000_000 for v in stages)
            win_idx = int(row["window_idx"])
            pred_s = str(row.get("pred_range_km", "")).strip()
            center_s = str(row.get("window_center_s", "")).strip()
            rec: dict[str, Any] = {
                "seq_idx": int(row["seq"]),
                "window_idx": win_idx,
                "t_begin_ns": begin,
                "t_end_ns": end,
                "wall_ms": wall_ms,
                "stage_a_ms": stage_a_ms,
                "stage_b_ms": stage_b_ms,
                "stage_c_ms": stage_c_ms,
                "gap_ns": gap_ns,
                "pred_range_km": float(pred_s),
                "window_center_s": float(center_s) if center_s else (FIRST_WINDOW_CENTER_S + win_idx),
                "overrun": 1 if wall_ms >= REALTIME_DEADLINE_MS else 0,
                "wrap_flag": int(row.get("wrap", 0) or 0),
            }
            if extra_cols:
                rec.update(extra_cols)
            out.append(rec)
    return out


def _format_rss_trace_rows(
    rss_rows: Sequence[Mapping[str, Any]],
    *,
    start_ticks: int | None,
    phase_events: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Format ProcessMemorySampler rows into canonical artifact_schema.md + memory_probe rss_trace.csv rows."""
    ev_t: dict[str, int] = {}
    for ev in sorted(phase_events, key=lambda e: int(e["t_mono_ns"])):
        ev_t.setdefault(str(ev.get("phase")), int(ev["t_mono_ns"]))
    t_steady = ev_t.get("steady_start")
    t_pre = ev_t.get("pre_exit")

    formatted: list[dict[str, Any]] = []
    marked_steady = False
    for r in rss_rows:
        t_ns = int(r["t_mono_ns"])
        raw_bph = str(r.get("boundary_phase") or "").strip()
        parts = [p.strip() for p in raw_bph.split(";") if p.strip()]
        if str(r.get("final_read", "")) in ("1", "True", "true") or "pre_exit" in parts:
            bph = "pre_exit"
        elif "steady_start" in parts or (
            t_steady is not None and not marked_steady and t_ns >= t_steady and (t_pre is None or t_ns <= t_pre)
        ):
            bph = "steady_start"
            marked_steady = True
        else:
            bph = raw_bph
        smaps_pss = r.get("smaps_pss_bytes", "")
        pss_val = smaps_pss if str(smaps_pss).strip() != "" else ""
        formatted.append(
            {
                "t_mono_ns": t_ns,
                "pid": int(r["pid"]),
                "start_ticks": "" if start_ticks is None else int(start_ticks),
                "vm_rss_bytes": "" if str(r.get("vm_rss_bytes", "")).strip() == "" else int(r["vm_rss_bytes"]),
                "vm_hwm_bytes": "" if str(r.get("vm_hwm_bytes", "")).strip() == "" else int(r["vm_hwm_bytes"]),
                "pss_bytes": "" if pss_val == "" else int(pss_val),
                "mem_available_bytes": "" if str(r.get("mem_available_bytes", "")).strip() == "" else int(r["mem_available_bytes"]),
                "swap_free_bytes": "" if str(r.get("swap_free_bytes", "")).strip() == "" else int(r["swap_free_bytes"]),
                "threads": "" if str(r.get("threads", "")).strip() == "" else int(r["threads"]),
                "boundary_phase": bph,
                "pid_ok": int(r.get("pid_ok", 1) or 0),
                "proc_gone": int(r.get("proc_gone", 0) or 0),
                "final_read": int(r.get("final_read", 0) or 0),
                "smaps_attempted": int(r.get("smaps_attempted", 0) or 0),
                "smaps_rss_bytes": "" if str(r.get("smaps_rss_bytes", "")).strip() == "" else int(r["smaps_rss_bytes"]),
                "smaps_pss_bytes": "" if pss_val == "" else int(pss_val),
                "read_ns": "" if str(r.get("read_ns", "")).strip() == "" else int(r["read_ns"]),
                "requested_interval_ms": "" if str(r.get("requested_interval_ms", "")).strip() == "" else float(r["requested_interval_ms"]),
                "actual_interval_ms": "" if str(r.get("actual_interval_ms", "")).strip() == "" else float(r["actual_interval_ms"]),
            }
        )
    return formatted


def _run_isolated_latency_worker(
    worker_req: dict[str, Any],
    *,
    backend: str,
    timeout_s: int = 3600,
) -> dict[str, Any]:
    jr = _jr()
    if "_runner_ctx" in worker_req:
        return jr._worker_r2_latency(worker_req)
    cpu_threads = 4 if backend == "cpu4" else 1
    hide_gpu = backend in ("cpu1", "cpu4", "cpu_fp32")
    return jr._run_isolated_worker(
        "_worker-r2-latency",
        worker_req,
        cpu_threads=cpu_threads,
        hide_gpu=hide_gpu,
        timeout_s=timeout_s,
    )


def _save_parent_capture(
    raw_dir: Path,
    *,
    tag: mp.EvidenceTag,
    req: Mapping[str, Any],
    proc: subprocess.Popen[bytes] | None,
    start_ticks: int | None,
    rows: Sequence[Mapping[str, Any]],
    sampler_error: str | None,
    error: BaseException | None,
) -> None:
    """Seal unformatted samples after monitoring, including incomplete attempts.

    These are diagnostic files, never substitutes for validated task artifacts.
    The worker owns phase_events.jsonl, including any truncated trailing bytes.
    """
    samples = raw_dir / "parent_samples.jsonl"
    hashes = {samples.name: ep.atomic_write_bytes(samples, ea.render_jsonl_bytes(rows))}
    phase_path = raw_dir / "phase_events.jsonl"
    for path in (phase_path, mp.final_ack_path_for(phase_path),
                 raw_dir / "handshake/worker_ready.json", raw_dir / "handshake/observer_attached.json"):
        if path.is_file():
            hashes[path.relative_to(raw_dir).as_posix()] = sha256_file(path)
    parent = _jr()._current_process_identity()
    ep.atomic_write_json(raw_dir / "parent_capture.json", {
        "schema": "topic11-parent-capture-v1", **tag.as_dict(),
        "parent_pid": parent["pid"], "parent_start_ticks": parent["start_ticks"], "boot_id": parent["boot_id"],
        "child_pid": proc.pid if proc is not None else None, "start_ticks": start_ticks,
        "child_exit_code": proc.returncode if proc is not None else None,
        "error": f"{type(error).__name__}: {error}" if error is not None else None,
        "sampler_error": sampler_error, "n_rows": len(rows), "sha256s": hashes,
        **{k: req.get(k) for k in ("mode", "backend", "config_id", "round", "interval_ms", "fixture_mode")},
    })


def _run_parent_monitored_child(
    subcmd: str,
    child_req: dict[str, Any],
    *,
    raw_dir: Path,
    interval_ms: float,
    proc_root: Path,
    sysfs_root: Path,
    tag: mp.EvidenceTag,
    fixture_mode: bool,
    hide_gpu: bool,
    cpu_threads: int | None = None,
    timeout_s: float = 300.0,
) -> tuple[int, int, int | None, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Spawn an isolated child subprocess while PARENT hosts LaunchHandshake & external ProcessMemorySampler.

    Returns ``(child_pid, child_rc, start_ticks, child_out, rss_rows, phase_events)``.
    Guarantees the child process is terminated and reaped before returning (zero residual processes).
    """
    jr = _jr()
    handshake_dir = raw_dir / "handshake"
    if handshake_dir.exists():
        shutil.rmtree(handshake_dir)
    handshake_dir.mkdir(parents=True, exist_ok=True)

    phase_path = raw_dir / "phase_events.jsonl"
    for stale in (phase_path, mp.final_ack_path_for(phase_path)):
        if stale.exists():
            stale.unlink()

    env = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parents[4])
    cur_pp = env.get("PYTHONPATH", "")
    if repo_root not in cur_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{cur_pp}" if cur_pp else repo_root
    if hide_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    if cpu_threads is not None:
        t_str = str(int(cpu_threads))
        env["OMP_NUM_THREADS"] = t_str
        env["OPENBLAS_NUM_THREADS"] = t_str
        env["MKL_NUM_THREADS"] = t_str
        env["NUMEXPR_NUM_THREADS"] = t_str
        env["VECLIB_MAXIMUM_THREADS"] = t_str

    full_req = {
        **child_req,
        "out_dir": str(raw_dir),
        "handshake_dir": str(handshake_dir),
        "phase_events_path": str(phase_path),
        "proc_root": str(proc_root),
        "sysfs_root": str(sysfs_root),
        "local_sampler": False,
        "interval_ms": float(interval_ms),
    }

    req_path = raw_dir / f".{subcmd}_req.json"
    out_path = raw_dir / f".{subcmd}_out.json"
    if out_path.exists():
        out_path.unlink()
    ep.atomic_write_json(req_path, full_req)

    cmd = [
        sys.executable,
        "-B",
        "-m",
        "scripts.remote_workflow.jetson_pack.benchmark.runner",
        subcmd,
        "--req-json",
        str(req_path),
        "--out-json",
        str(out_path),
    ]

    stderr_path = raw_dir / f".{subcmd}_stderr.log"
    stderr_fh = stderr_path.open("wb")
    proc: subprocess.Popen[bytes] | None = None
    sampler: mp.ProcessMemorySampler | None = None
    rss_rows: list[dict[str, Any]] = []
    start_ticks: int | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr_fh,
        )
        child_pid = int(proc.pid)

        # In fixture mode on non-Linux hosts without /proc/<pid>/stat, populate synthetic proc tree for the real child PID
        if fixture_mode and not (proc_root / str(child_pid) / "stat").is_file():
            jr._create_synthetic_proc_root(
                proc_root,
                child_pid,
                start_ticks=4242 + (child_pid % 10000),
                rss_kib=65536,
                hwm_kib=73728,
            )

        if not fixture_mode and not (proc_root / str(child_pid) / "stat").is_file():
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
            raise FileNotFoundError(
                f"E_PROC_UNREADABLE: {proc_root}/{child_pid}/stat missing for non-fixture external sampler"
            )

        hs = mp.LaunchHandshake(handshake_dir)
        # Wait for worker_ready BEFORE heavy framework import, aborting cleanly if child died early
        deadline = time.monotonic() + min(30.0, timeout_s)
        ready_msg: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            if hs.ready_path.is_file():
                try:
                    data = json.loads(hs.ready_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("state") == "WORKER_READY":
                        ready_msg = data
                        break
                except (OSError, ValueError):
                    pass
            if proc.poll() is not None:
                break
            time.sleep(0.005)

        if ready_msg is None:
            rc_early = proc.poll()
            if rc_early is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
                rc_early = proc.returncode
            stderr_fh.close()
            err_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-1500:] if stderr_path.is_file() else ""
            if out_path.is_file():
                try:
                    return child_pid, int(rc_early or 1), None, json.loads(out_path.read_text(encoding="utf-8")), [], []
                except ValueError:
                    pass
            raise RuntimeError(
                f"E_HANDSHAKE_FAILED: child {subcmd} (pid={child_pid}) exited rc={rc_early} before LaunchHandshake ready.\n{err_tail}"
            )

        worker_ticks = ready_msg.get("start_ticks")
        if child_req.get("branch") == bm.BRANCH:
            bm.require(ready_msg["pid"] == child_pid and type(worker_ticks) is int and worker_ticks > 0,
                       "pre-import handshake identity")
        expected_ticks = int(worker_ticks) if isinstance(worker_ticks, int) else None
        sampler = mp.ProcessMemorySampler(
            child_pid,
            interval_ms=float(interval_ms),
            proc_root=proc_root,
            expected_start_ticks=expected_ticks,
            phase_events_path=phase_path,
            tag=tag,
            sysfs_root=sysfs_root if sysfs_root.is_dir() else None,
        )
        sampler.start()
        start_ticks = sampler.start_ticks
        assert start_ticks is not None
        hs.confirm_observer_attached(pid=child_pid, start_ticks=start_ticks)

        try:
            child_rc = int(proc.wait(timeout=timeout_s))
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
            raise TimeoutError(f"E_CHILD_TIMEOUT: {subcmd} (pid={child_pid}) exceeded {timeout_s}s")
    finally:
        # Capture every available row before any trace analysis or validation.
        # Keep writes out of the sampling loop to avoid introducing disk traffic.
        try:
            if sampler is not None:
                sampler.stop(final_read=False)
        finally:
            try:
                if proc is not None and proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3.0)
            finally:
                stderr_fh.close()
                if sampler is not None:
                    rss_rows = sampler.rows()
                _save_parent_capture(
                    raw_dir, tag=tag, req=full_req, proc=proc, start_ticks=start_ticks,
                    rows=rss_rows, sampler_error=sampler.error if sampler else None, error=sys.exc_info()[1],
                )

    child_out: dict[str, Any] = {}
    if out_path.is_file():
        try:
            child_out = json.loads(out_path.read_text(encoding="utf-8"))
        except ValueError:
            child_out = {}
    if child_rc != 0 and not child_out:
        err_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-1500:] if stderr_path.is_file() else ""
        raise RuntimeError(f"E_WORKER_FAILED: {subcmd} exited rc={child_rc}\n{err_tail}")

    events, corrupt = mp.load_phase_events(phase_path)
    if corrupt or sampler.error:
        raise RuntimeError(f"E_MEMORY_TRACE: malformed phase records={corrupt}, sampler error={sampler.error}")
    return int(proc.pid), int(child_rc), start_ticks, child_out, rss_rows, events


def _resolve_loader_variant(task: Mapping[str, Any], req: Mapping[str, Any]) -> str:
    raw = str(task.get("loader") or req.get("loader_variant") or task.get("loader_variant") or "legacy_checkpoint").strip()
    if raw in ("-", "", "none"):
        return "legacy_checkpoint"
    if raw not in VALID_PILOT_LOADERS:
        raise ValueError(f"E_UNSUPPORTED_LOADER: loader={raw!r} not in {VALID_PILOT_LOADERS}")
    return raw


def _resolve_slim_payload_path(
    req: Mapping[str, Any],
    task: Mapping[str, Any],
    bundle_dir: Path | None,
    config_id: str,
) -> Path | None:
    for cand_raw in (req.get("slim_payload_path"), task.get("slim_payload_path")):
        if cand_raw:
            p = Path(str(cand_raw)).resolve()
            if p.is_file():
                return p
            raise FileNotFoundError(f"E_MISSING_SLIM_PAYLOAD: specified slim_payload_path does not exist: {p}")
    if bundle_dir is not None:
        for rel in (
            f"slim_payloads/{config_id}.slim.pt",
            f"slim_payloads/{config_id}.pt",
            f"slim/{config_id}.slim.pt",
            f"slim/{config_id}.pt",
        ):
            cand = bundle_dir / rel
            if cand.is_file():
                return cand.resolve()
    return None


def _compute_latency_stats_from_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    walls = [float(r["wall_ms"]) for r in rows]
    if not walls:
        return {
            "n_win": 0,
            "mean_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "max_ms": None,
            "overrun_count": 0,
        }
    return {
        "n_win": len(walls),
        "mean_ms": math.fsum(walls) / len(walls),
        "median_ms": tcore.quantile_r7(walls, 0.50),
        "p95_ms": tcore.quantile_r7(walls, 0.95),
        "p99_ms": tcore.quantile_r7(walls, 0.99),
        "max_ms": max(walls),
        "overrun_count": sum(1 for w in walls if w >= REALTIME_DEADLINE_MS),
    }


def _recompute_power_trapezoid_and_legacy(
    ina_rows: Sequence[Mapping[str, Any]],
    steady_window_rows: Sequence[Mapping[str, Any]],
    *,
    idle_pre_w: float,
    idle_post_w: float,
    t_pre_ns: int,
    t_post_ns: int,
    max_gap_ns: int,
    is_replay_1hz: bool = False,
) -> dict[str, Any]:
    """Compute both full-span trapezoid and legacy product energy via telemetry_collector & exact steady-window span."""
    samples: list[tuple[int, float | None]] = [
        (int(r["t_mono_ns"]), float(r["vdd_in_w"]) if str(r.get("vdd_in_w", "")).strip() != "" else None)
        for r in ina_rows
    ]
    valid_samples = [(t, p) for t, p in samples if p is not None and math.isfinite(p)]
    if not valid_samples or not steady_window_rows:
        raise RuntimeError("E_POWER_INTEGRATION_FAILED: insufficient INA samples or steady windows")

    windows_ns = [(int(r["t_begin_ns"]), int(r["t_end_ns"])) for r in steady_window_rows]
    walls_ms = [float(r["wall_ms"]) for r in steady_window_rows]
    n_steady = len(steady_window_rows)
    mean_wall_ms = math.fsum(walls_ms) / n_steady

    t0_ns = windows_ns[0][0]
    if is_replay_1hz:
        last_begin = windows_ns[-1][0]
        last_end = windows_ns[-1][1]
        t1_ns = max(last_begin + 1_000_000_000, last_end)
        if valid_samples[-1][0] < t1_ns:
            raise RuntimeError("E_POWER_INTEGRATION_FAILED: missing telemetry over last replay period")
    else:
        t1_ns = windows_ns[-1][1]

    idle_linear = tc.IdleBaseline(
        method="linear",
        pre_w=float(idle_pre_w),
        post_w=float(idle_post_w),
        t_pre_ns=int(t_pre_ns),
        t_post_ns=int(t_post_ns),
    )
    win_integ = tc.integrate_window_power(samples, windows_ns, idle_linear, max_gap_ns=max_gap_ns)
    per_integ: dict[str, Any] | None = None
    if is_replay_1hz:
        per_integ = tc.integrate_periodic_power(
            samples,
            [b for b, _ in windows_ns],
            1_000_000_000,
            idle_linear,
            max_gap_ns=max_gap_ns,
            window_ends_ns=[e for _, e in windows_ns],
        )

    if is_replay_1hz and per_integ is not None and per_integ.get("status") == "OK":
        primary_integ = per_integ
    elif not is_replay_1hz and win_integ.get("status") == "OK":
        primary_integ = win_integ
    else:
        raise RuntimeError(
            f"E_POWER_INTEGRATION_FAILED: integrate_window_power status={win_integ.get('status')!r}, "
            f"periodic status={None if per_integ is None else per_integ.get('status')!r}"
        )

    # Exact dual-formula energy matching both telemetry_collector and verification.artifacts recomputation
    dur_s = (t1_ns - t0_ns) / 1e9
    mean_p = float(primary_integ["mean_power_w"])
    area_j = mean_p * dur_s
    trapezoid_total_mj = 1000.0 * area_j / n_steady
    legacy_total_mj = mean_p * mean_wall_ms
    idle_mean_w = 0.5 * (float(idle_pre_w) + float(idle_post_w))
    trapezoid_inc_mj = 1000.0 * (area_j - idle_mean_w * dur_s) / n_steady
    legacy_inc_mj = (mean_p - idle_mean_w) * mean_wall_ms

    return {
        "mean_steady_power_w": mean_p,
        "steady_window_count": n_steady,
        "legacy_energy_mj_per_win": legacy_total_mj,
        "trapezoid_energy_mj_per_win": trapezoid_total_mj,
        "legacy_total_mj_per_window": legacy_total_mj,
        "total_mj_per_window": trapezoid_total_mj,
        "legacy_increment_mj_per_window": legacy_inc_mj,
        "increment_mj_per_window": trapezoid_inc_mj,
        "energy_basis": "total",
        "window_power_integration": win_integ,
        "periodic_power_integration": per_integ,
    }


# ---------------------------------------------------------------------------
# Executor 1: hardware_precheck
# ---------------------------------------------------------------------------


@contextmanager
def _p0_tegrastats(raw_dir: Path, interval_ms: float, clock: RealExecutionClock, *, workload: bool = False):
    """Preserve the original stream and line receipt times, never inferred sensor times."""
    if interval_ms <= 0 or int(interval_ms) != interval_ms:
        raise ValueError("E_TEGRASTATS_INTERVAL: integer milliseconds required")
    cmd = ["stdbuf", "-oL", "tegrastats", "--interval", str(int(interval_ms))]
    raw = raw_dir / "tegrastats.txt"
    stamps = raw_dir / "tegrastats_receipt.jsonl"
    errors: list[str] = []
    times: list[int] = []
    ready = threading.Event()
    info: dict[str, Any] = {"argv": cmd}
    with raw.open("xb", buffering=0) as out, stamps.open("x", buffering=1, encoding="utf-8") as trace, \
            (raw_dir / "tegrastats.stderr").open("xb") as stderr:
        # Remain in the Pilot supervisor's session. Never stop other tegrastats processes.
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=stderr)

        def drain() -> None:
            try:
                for index, line in enumerate(proc.stdout):
                    t_ns = clock.now_ns()
                    out.write(line)
                    valid = bool(re.search(rb"\bRAM +\d+/\d+MB\b", line) and b"CPU [" in line)
                    trace.write(json.dumps({"line": index, "receipt_mono_ns": t_ns,
                                            "receipt_utc": clock.wall_utc(t_ns), "valid": valid}) + "\n")
                    if valid:
                        times.append(t_ns)
                        ready.set()
            except Exception as exc:
                errors.append(str(exc))
            finally:
                ready.set()

        reader = threading.Thread(target=drain, daemon=True)
        try:
            reader.start()
            info.update(pid=proc.pid, start_ticks=mp.read_start_ticks(proc.pid))
            if not ready.wait(10.0) or not times or proc.poll() is not None:
                raise RuntimeError("E_TEGRASTATS_START: no live RAM/CPU stream")
            yield info
            if proc.poll() is not None:
                raise RuntimeError("E_TEGRASTATS_EXIT: recorder exited before idle ended")
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
                errors.append("forced shutdown")
            if reader.ident is not None:
                reader.join(timeout=3.0)
            proc.stdout.close()
            info.update(exit_code=proc.returncode, valid_lines=len(times), errors=errors,
                        raw_sha256=sha256_file(raw), receipt_sha256=sha256_file(stamps))
            ep.write_once_json(raw_dir / "tegrastats_exit.json", info)
        if (errors or reader.is_alive() or proc.returncode not in (0, -15)
                or type(info.get("start_ticks")) is not int or not raw.stat().st_size
                or any(a >= b for a, b in zip(times, times[1:]))):
            raise RuntimeError(f"E_TEGRASTATS: invalid recorder exit {info}")
        if workload:
            if len(times) < 2:
                raise RuntimeError("E_TEGRASTATS_COVERAGE: missing workload trajectory")
            return
        if not any(info["settle_start_ns"] <= t < info["idle_start_ns"] for t in times) or not any(
            info["idle_start_ns"] <= t <= info["idle_end_ns"] for t in times
        ):
            raise RuntimeError("E_TEGRASTATS_COVERAGE: missing settle or idle trajectory")


def execute_hardware_precheck(
    req: Mapping[str, Any],
    *,
    work_dir: Path,
    task_dir: Path,
    raw_dir: Path,
    task: Mapping[str, Any],
    r2_id: str,
    plan_id: str,
    mode: str,
    fixture_mode: bool,
    clock: RealExecutionClock | VirtualExecutionClock,
) -> dict[str, Any]:
    jr = _jr()
    cal = dict(task.get("calibration_parameters") or {})
    tel = dict(task.get("telemetry_policy") or {})
    settle_s = float(cal.get("settle_s", 0.0 if fixture_mode and not cal else 60.0))
    idle_s = float(cal.get("idle_s", 1.0 if fixture_mode and not cal else 30.0))
    interval_ms = float(tel.get("interval_ms") or cal.get("interval_ms") or 200.0)
    read_ina_meta = bool(cal.get("read_ina3221_meta", True))
    read_cuda_sub = bool(cal.get("read_cuda_sm_subprocess", True))
    verify_emc = bool(cal.get("verify_emc_2133mhz", mode == "10W"))
    verify_cpu_1190 = bool(cal.get("verify_cpu_1190mhz", mode == "10W"))

    sysfs_root = _resolve_sysfs_root(req, raw_dir, mode=mode, fixture_mode=fixture_mode)
    pid = os.getpid()
    exec_env = "simulation" if fixture_mode else "pilot"
    phase_records: list[dict[str, Any]] = []

    def _emit_phase(phase: str, **detail: Any) -> None:
        t_ns = clock.tick_ns(1_000) if clock.is_virtual else clock.now_ns()
        phase_records.append(
            {
                "t_mono_ns": int(t_ns),
                "t_wall_utc": clock.wall_utc(t_ns),
                "pid": pid,
                "phase": phase,
                "task_id": str(task.get("task_id") or ""),
                "mode": mode,
                "r2_id": r2_id,
                "plan_id": plan_id,
                "detail": detail,
            }
        )

    _emit_phase("probe_start", requested_mode=mode)
    probe_req: dict[str, Any] = {
        "work_dir": str(work_dir),
        "mode": mode,
        "plan_id": plan_id,
        "r2_id": r2_id,
        "fixture_mode": fixture_mode,
        "sysfs_root": str(sysfs_root),
    }
    for opt_k in ("mock_probe", "etc_nvpmodel_conf", "var_conf_file_path", "nvpmodel_query_output", "project_root", "bundle_dir", "engines_dir", "trtexec"):
        if opt_k in req and req[opt_k] is not None:
            probe_req[opt_k] = req[opt_k]
    _prc, pre = jr.cmd_r2_probe(probe_req)
    physical_p0 = (task.get("phase") == "P0" or ea.is_p3_v25(task)) and not fixture_mode and not clock.is_virtual
    if physical_p0:
        ep.write_once_json(raw_dir / "probe.json", pre)

    failures: list[str] = list(pre.get("failures") or [])
    if pre.get("status") != "PASS" and not failures:
        failures.append("E_HARDWARE_PRECHECK_PROBE_FAILED")
    if pre.get("mode") != mode:
        failures.append(f"E_WRONG_MODE: observed {pre.get('mode')!r} != requested {mode!r}")

    ina_meta = _read_ina3221_meta(sysfs_root) if read_ina_meta else {"found": False, "samples": None, "update_interval": None, "shunt_resistors": {}}
    if not fixture_mode and not ina_meta.get("found"):
        raise FileNotFoundError(f"E_MISSING_SYSFS: INA3221 sensors not found under {sysfs_root}")

    nvp = (pre.get("env_manifest") or {}).get("nvpmodel") or {}
    nvp_tpl = nvp.get("template_section" if physical_p0 else "template_contract") or {}
    contract = POWER_MODE_CONTRACTS[mode]
    emc_max_hz = nvp_tpl.get("emc_max_freq")
    if physical_p0:
        active = nvp.get("active_conf_resolved")
        if (not active or nvp.get("etc_nvpmodel_conf_resolved") != active or pre.get("template_path") != active
                or Path(active).name != contract["conf_basename"] or emc_max_hz != contract["emc_max_hz"]
                or nvp_tpl.get("tpc_pg_mask") != contract["tpc_pg_mask"]):
            failures.append("E_TEMPLATE_MISMATCH: default and active template or EMC/TPC differs")
        if pre.get("cuda_sm_count") != 4:
            failures.append("E_SM_COUNT: initial probe did not report 4 SM")
        if failures:
            raise RuntimeError("E_HARDWARE_PRECHECK_FAILED: " + "; ".join(failures))
    if emc_max_hz is None and fixture_mode:
        emc_max_hz = contract["emc_max_hz"]
    if verify_emc and emc_max_hz is not None and int(emc_max_hz) != 2_133_000_000:
        failures.append(f"E_EMC_FREQ_MISMATCH: observed {emc_max_hz} != 2133000000")
    obs_cpu_khz = pre.get("cpu_max_khz")
    if verify_cpu_1190 and obs_cpu_khz is not None and int(obs_cpu_khz) != 1_190_400:
        failures.append(f"E_CPU_FREQ_MISMATCH: observed {obs_cpu_khz} != 1190400")

    cuda_probe_info = (
        dict((pre.get("env_manifest") or {}).get("cuda") or {})
        if fixture_mode
        else (jr._probe_cuda_sm_count_subprocess() if read_cuda_sub else {"skipped": True})
    )
    if fixture_mode and "cuda_sm_count" not in cuda_probe_info:
        cuda_probe_info["cuda_sm_count"] = pre.get("cuda_sm_count")

    if physical_p0:
        ep.write_once_json(raw_dir / "sm_probe.json", cuda_probe_info)
        if not cuda_probe_info.get("available") or cuda_probe_info.get("cuda_sm_count") != 4:
            raise RuntimeError(f"E_SM_COUNT: independent probe {cuda_probe_info}")
        if (pre.get("mode_id") != contract["mode_id"] or pre.get("online_cpus") != contract["online_cpus"]
                or pre.get("gpu_max_freq_hz") != contract["gpu_max_hz"] or obs_cpu_khz != contract["cpu_max_khz"]
                or not nvp.get("gpu_governor") or nvp_tpl.get("gpu_max_freq") != contract["gpu_max_hz"]
                or any(type(nvp.get(k)) is not int or nvp[k] < 0 for k in ("fan_rpm", "fan_pwm"))
                or any(not cpu.get("scaling_governor") or cpu.get("scaling_max_freq_khz") != contract["cpu_max_khz"]
                       for cpu in (nvp.get("cpu_freqs", {}).get(f"cpu{i}", {}) for i in contract["cpu_indices"]))):
            raise RuntimeError("E_HARDWARE_PRECHECK_FAILED: missing or inconsistent clock, governor or fan evidence")
        if not {"VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"}.issubset(ina_meta.get("channels", {})):
            raise RuntimeError("E_MISSING_SYSFS: incomplete INA3221 channels")
        if failures:
            raise RuntimeError("E_HARDWARE_PRECHECK_FAILED: " + "; ".join(failures))
    record_tegra = physical_p0 and tel.get("record_tegrastats") is True
    recorder = _p0_tegrastats(raw_dir, interval_ms, clock) if record_tegra else nullcontext({})
    with recorder as tegra:
        _emit_phase("settle_start", settle_s=settle_s)
        tegra["settle_start_ns"] = phase_records[-1]["t_mono_ns"]
        t_settle0 = clock.monotonic()
        clock.sleep(settle_s)
        actual_settle_s = round(clock.monotonic() - t_settle0, 6)
        _emit_phase("settle_end", actual_settle_s=actual_settle_s)

        _emit_phase("idle_start", idle_s=idle_s, interval_ms=interval_ms)
        tegra["idle_start_ns"] = phase_records[-1]["t_mono_ns"]
        t_idle0 = clock.monotonic()
        idle_rows = _collect_telemetry_rows(
            raw_dir,
            "idle_baseline_pre",
            duration_s=idle_s,
            interval_ms=interval_ms,
            sysfs_root=sysfs_root,
            r2_id=r2_id,
            plan_id=plan_id,
            phase_label="idle_baseline_pre",
            fixture_mode=fixture_mode,
            clock=clock,
            require_ina=True,
            strict_idle=physical_p0,
        )
        actual_idle_s = round(clock.monotonic() - t_idle0, 6)
        tegra["idle_end_ns"] = clock.now_ns()
        idle_mean_w, _mid_ns, idle_tj_c = _mean_vdd_in(idle_rows)
        _emit_phase("idle_end", actual_idle_s=actual_idle_s, n_samples=len(idle_rows), idle_mean_w=idle_mean_w)
    _emit_phase("precheck_done", status="PASS" if not failures else "FAIL")

    effective_parameters = {
        "requested_mode": mode,
        "observed_mode": pre.get("mode"),
        "settle_s_planned": settle_s,
        "settle_s_actual": actual_settle_s,
        "idle_s_planned": idle_s,
        "idle_s_actual": actual_idle_s,
        "interval_ms": interval_ms,
        "idle_n_samples": len(idle_rows),
        **({"record_tegrastats": True, "record_trajectory": True} if record_tegra else {}),
        "idle_vdd_in_mean_w": idle_mean_w,
        "idle_tj_mean_c": idle_tj_c,
        "read_ina3221_meta": read_ina_meta,
        "read_cuda_sm_subprocess": read_cuda_sub,
        "verify_emc_2133mhz": verify_emc,
        "verify_cpu_1190mhz": verify_cpu_1190,
        "virtual_clock": bool(clock.is_virtual),
        "sysfs_root": str(sysfs_root),
    }
    status = "PASS" if (not failures and len(idle_rows) >= 2 and idle_mean_w is not None) else "FAIL"

    idle_csv_rows = [{c: r[c] for c in IDLE_TELEMETRY_COLS} for r in idle_rows]
    idle_csv_bytes = ea.render_csv_bytes(IDLE_TELEMETRY_COLS, idle_csv_rows)
    phase_jsonl_bytes = ea.render_jsonl_bytes(phase_records)

    env_manifest = dict(pre.get("env_manifest") or {})
    thermal_zones = env_manifest.get("thermal_zones") or jr.discover_thermal_zones(sysfs_root)
    fan_sensors = jr.discover_fan_sensors(sysfs_root)

    env_doc = {
        **_common_json_envelope(
            schema="topic11-pilot-environment-v1",
            task=task,
            mode=mode,
            execution_env=exec_env,
            r2_id=r2_id,
            plan_id=plan_id,
            effective_parameters=effective_parameters,
            status=status,
        ),
        "hostname": str(env_manifest.get("hostname") or pre.get("host") or platform.node()),
        "python_version": str(env_manifest.get("python_version") or platform.python_version()),
        "cuda": dict(env_manifest.get("cuda") or cuda_probe_info),
        "ina3221_meta": ina_meta,
        "thermal_zones": thermal_zones,
        "fan": fan_sensors,
        "subprocess_cuda_probe": cuda_probe_info,
        **({"tegrastats": tegra,
            "tegrastats_raw": (raw_dir / "tegrastats.txt").read_bytes().decode(),
            "tegrastats_receipts": (raw_dir / "tegrastats_receipt.jsonl").read_bytes().decode(),
            } if record_tegra else {}),
        "idle_baseline_pre_sha256": sha256_bytes(idle_csv_bytes),
        "idle_vdd_in_mean_w": idle_mean_w,
        "idle_tj_mean_c": idle_tj_c,
    }
    mode_doc = {
        **_common_json_envelope(
            schema="topic11-pilot-mode-check-v1",
            task=task,
            mode=mode,
            execution_env=exec_env,
            r2_id=r2_id,
            plan_id=plan_id,
            effective_parameters=effective_parameters,
            status=status,
        ),
        "requested_mode": mode,
        "observed_mode": pre.get("mode"),
        "mode_id": pre.get("mode_id"),
        "template_path": pre.get("template_path"),
        "online_cpus": pre.get("online_cpus"),
        "cpu_max_khz": pre.get("cpu_max_khz"),
        "gpu_max_freq_hz": pre.get("gpu_max_freq_hz"),
        "cuda_sm_count": pre.get("cuda_sm_count"),
        "emc_max_hz": emc_max_hz,
        "failures": failures,
    }

    artifacts: dict[str, bytes] = {
        "idle_baseline_pre.csv": idle_csv_bytes,
        "phase_events.jsonl": phase_jsonl_bytes,
        "environment.json": ea.render_json_bytes(env_doc),
        "mode_check.json": ea.render_json_bytes(mode_doc),
    }
    return {
        "status": status,
        "error_code": None if status == "PASS" else "E_HARDWARE_PRECHECK_FAILED",
        "error": None if status == "PASS" else "; ".join(failures),
        "effective_parameters": effective_parameters,
        "artifacts": artifacts,
        "summary": {
            "probe": pre,
            "idle_vdd_in_mean_w": idle_mean_w,
            "idle_tj_mean_c": idle_tj_c,
            "failures": failures,
        },
    }


# ---------------------------------------------------------------------------
# Executor 2: empty_shell
# ---------------------------------------------------------------------------


def _analyze_parent_capture(
    raw_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    *,
    interval_ms: float,
    child_pid: int,
    start_ticks: int | None,
    fixture_mode: bool,
    swap_calibration: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Record the diagnostic verdict before raising, outside the accepted output set."""
    warn_at = 1024 ** 2
    policy: dict[str, Any] = {
        "swap_calibration": swap_calibration,
        "swap_warning_bytes": warn_at,
        "swap_limit_bytes": 32 * warn_at if swap_calibration else warn_at,
        "swap_growth_bytes": None,
        "swap_warning": None,
    }
    path = raw_dir / "parent_analysis.json"
    capture = raw_dir / "parent_capture.json"
    diagnostic = {
        "schema": "topic11-parent-analysis-v1",
        "parent_capture_sha256": sha256_file(capture) if not fixture_mode or capture.is_file() else None,
        "fixture_mode": fixture_mode,
    }
    try:
        analysis = mp.analyze_trace(
            rows, events, requested_interval_ms=interval_ms,
            expected_pid=child_pid, expected_start_ticks=start_ticks,
            required_phases=ea.REQUIRED_MEMORY_PHASES,
            swap_growth_tolerance_bytes=policy["swap_limit_bytes"],
        )
    except Exception as exc:
        ep.atomic_write_json(path, {**diagnostic, **policy, "analysis": None, "error": str(exc)})
        raise
    if "swap_free_first_bytes" in analysis:
        growth = analysis["swap_free_first_bytes"] - analysis["swap_free_min_bytes"]
        policy.update(swap_growth_bytes=growth, swap_warning=growth > warn_at)
    ep.atomic_write_json(path, {**diagnostic, **policy, "analysis": analysis})
    if not rows or not analysis["n_rows"]:
        raise RuntimeError("E_NO_MEMORY_SAMPLES: no parent samples recorded")
    if not analysis["ok"] or not analysis.get("steady_state"):
        raise RuntimeError(f"E_MEMORY_TRACE: {analysis['failures']}")
    return analysis, policy


def execute_empty_shell(
    req: Mapping[str, Any],
    *,
    work_dir: Path,
    task_dir: Path,
    raw_dir: Path,
    task: Mapping[str, Any],
    r2_id: str,
    plan_id: str,
    mode: str,
    fixture_mode: bool,
    clock: RealExecutionClock | VirtualExecutionClock,
) -> dict[str, Any]:
    cal = dict(task.get("calibration_parameters") or {})
    tel = dict(task.get("telemetry_policy") or {})
    shell_kind = str(task.get("backend") or "cpu_shell")
    loader_variant = _resolve_loader_variant(task, req)
    interval_ms = float(cal.get("sample_interval_ms") or tel.get("interval_ms") or 20.0)
    observe_s = float(cal.get("observe_s", 10.0))
    pre_import_handshake = bool(cal.get("pre_import_handshake", True))
    exec_env = "simulation" if fixture_mode else "pilot"

    sysfs_root = _resolve_sysfs_root(req, raw_dir, mode=mode, fixture_mode=fixture_mode)
    if req.get("proc_root"):
        proc_root = Path(str(req["proc_root"])).resolve()
    elif Path("/proc").is_dir():
        proc_root = Path("/proc")
    elif fixture_mode:
        proc_root = raw_dir / ".fixture_proc"
    else:
        raise FileNotFoundError("E_PROC_UNREADABLE: /proc not available and no proc_root supplied")

    tag = mp.EvidenceTag(kind="pilot", r2_id=r2_id, plan_id=plan_id, host=platform.node() or "jetson")
    hide_gpu = shell_kind in ("cpu_shell", "cpu1", "cpu4")
    launch_ns = clock.now_ns()

    child_pid, child_rc, start_ticks, child_out, rss_rows, events = _run_parent_monitored_child(
        "_worker-memory-startup",
        {
            "kind": "pilot",
            "r2_id": r2_id,
            "plan_id": plan_id,
            "mode": mode,
            "round": int(task.get("round") or 0),
            "backend": shell_kind,
            "shell_kind": shell_kind,
            "branch": (req.get("plan") or {}).get("branch"),
            "config_id": "empty_shell",
            "empty_shell": True,
            "loader_variant": loader_variant,
            "observe_s": observe_s,
            "post_exit_recheck": False,
            "fixture_mode": fixture_mode,
            "virtual_clock": bool(clock.is_virtual),
            "execution_env": exec_env,
        },
        raw_dir=raw_dir,
        interval_ms=interval_ms,
        proc_root=proc_root,
        sysfs_root=sysfs_root,
        tag=tag,
        fixture_mode=fixture_mode,
        hide_gpu=hide_gpu,
        cpu_threads=1 if bm.selected(req) else None,
        timeout_s=float(task.get("max_seconds") or 120.0),
    )

    if bm.selected(req):
        shell_observation = bm.check_capture(child_out, rss_rows, events, child_pid, start_ticks, shell_kind, shell=True)
    analysis, _ = _analyze_parent_capture(
        raw_dir, rss_rows, events, interval_ms=interval_ms, child_pid=child_pid, start_ticks=start_ticks,
        fixture_mode=fixture_mode,
    )
    rss_export = _format_rss_trace_rows(rss_rows, start_ticks=start_ticks, phase_events=events)
    rss_bytes = ea.render_csv_bytes(RSS_TRACE_EXPORT_COLS, rss_export)
    phase_bytes = ea.render_jsonl_bytes(events)
    rss_sha = sha256_bytes(rss_bytes)
    phase_sha = sha256_bytes(phase_bytes)

    raw_dev = child_out.get("device_fields")
    device_fields: dict[str, int | None] = {
        "torch_cuda_allocated": None,
        "torch_cuda_reserved": None,
        "device_free": None,
        "torch_cuda_allocated_peak": None,
        "torch_cuda_reserved_peak": None,
        "trt_context_requested": None,
    }
    if isinstance(raw_dev, Mapping):
        for k in device_fields:
            if k in raw_dev:
                device_fields[k] = raw_dev[k]

    row_rec = mp.memory_startup_row(
        tag=tag,
        power_mode=mode,
        round_index=int(task.get("round") or 0),
        backend=shell_kind,
        config_id="empty_shell",
        pid=child_pid,
        start_ticks=start_ticks,
        exit_code=child_rc,
        analysis=analysis,
        phase_events=events,
        row_type="empty_shell_control",
        variant=str(task.get("variant") or "blank_control"),
        loader_variant=loader_variant,
        launch_t_mono_ns=launch_ns,
        payload_file_bytes=0,
        device_fields=device_fields,
        ru_maxrss_crosscheck_bytes=child_out.get("ru_maxrss_bytes"),
        prediction_ok=True,
        rss_trace_sha256=rss_sha,
        phase_events_sha256=phase_sha,
    )

    hwms = [int(r["vm_hwm_bytes"]) for r in rss_export if str(r.get("vm_hwm_bytes", "")).strip() != ""]
    vm_hwm_bytes = max(hwms) if hwms else analysis.get("vmhwm_final_bytes")
    steady_med = analysis["steady_state"]["rss_median_bytes"]

    effective_parameters = {
        "shell_kind": shell_kind,
        "loader_variant": loader_variant,
        "sample_interval_ms": interval_ms,
        "observe_s": observe_s,
        "pre_import_handshake": pre_import_handshake,
        "child_pid": child_pid,
        "child_exit_code": child_rc,
        "start_ticks": start_ticks,
        "n_rows": len(rss_export),
        "hide_gpu": hide_gpu,
        "virtual_clock": bool(clock.is_virtual),
    }
    child_ok = child_rc == 0 and child_out.get("status") == "PASS"
    phases_seen = {str(e.get("phase")) for e in events}
    phases_ok = all(ph in phases_seen for ph in ea.REQUIRED_MEMORY_PHASES)
    status = "PASS" if (child_ok and phases_ok and len(rss_export) > 0 and analysis.get("n_rows", 0) > 0) else "FAIL"

    ms_row_doc = {
        **_common_json_envelope(
            schema="topic11-pilot-memory-startup-row-v1",
            task=task,
            mode=mode,
            execution_env=exec_env,
            r2_id=r2_id,
            plan_id=plan_id,
            effective_parameters=effective_parameters,
            status=status,
        ),
        "pid": child_pid,
        "start_ticks": start_ticks,
        "backend": shell_kind,
        "config_id": "empty_shell",
        "loader_variant": loader_variant,
        **({"precision_info": child_out["precision_info"],
            "shell_observation": shell_observation} if bm.selected(req) else {}),
        "n_rows": len(rss_export),
        "vm_hwm_bytes": vm_hwm_bytes,
        "steady_rss_median_bytes": steady_med,
        "device_fields": device_fields,
        "phase_durations_ms": mp.phase_durations_ms(events),
        "prediction_ok": True,
        "rss_trace_sha256": rss_sha,
        "phase_events_sha256": phase_sha,
        "memory_startup_row": row_rec,
        "trace_analysis": analysis,
    }

    artifacts: dict[str, bytes] = {
        "rss_trace.csv": rss_bytes,
        "phase_events.jsonl": phase_bytes,
        "memory_startup_row.json": ea.render_json_bytes(ms_row_doc),
    }
    return {
        "status": status,
        "error_code": None if status == "PASS" else str(child_out.get("error_code") or "E_EMPTY_SHELL_FAILED"),
        "error": None if status == "PASS" else str(child_out.get("error") or f"analysis_failures={analysis.get('failures')}"),
        "effective_parameters": effective_parameters,
        "artifacts": artifacts,
        "summary": {
            "pid": child_pid,
            "n_rows": len(rss_export),
            "vm_hwm_bytes": vm_hwm_bytes,
            "steady_rss_median_bytes": steady_med,
        },
    }


# ---------------------------------------------------------------------------
# Executor 3: pulse_calibration (cpu_pulse & gpu_pulse)
# ---------------------------------------------------------------------------


def execute_pulse_calibration(
    req: Mapping[str, Any],
    *,
    work_dir: Path,
    task_dir: Path,
    raw_dir: Path,
    task: Mapping[str, Any],
    r2_id: str,
    plan_id: str,
    mode: str,
    fixture_mode: bool,
    clock: RealExecutionClock | VirtualExecutionClock,
) -> dict[str, Any]:
    jr = _jr()
    if not fixture_mode and clock.is_virtual:
        raise RuntimeError("E_PULSE_CLOCK: virtual timing requires simulation")
    cal = dict(task.get("calibration_parameters") or {})
    tel = dict(task.get("telemetry_policy") or {})
    expected_outputs = [Path(str(x)).name for x in (task.get("expected_outputs") or ())]
    backend = str(task.get("backend") or "gpu_pulse")
    exec_env = "simulation" if fixture_mode else "pilot"

    is_cpu_pulse = (
        backend == "cpu_pulse"
        or "cpu_pulse_calibration.json" in expected_outputs
        or ("cpu_" in str(task.get("variant") or "").lower() and backend != "gpu_pulse")
    )
    default_mib = 128 if is_cpu_pulse else 256
    pulse_mib = float(cal.get("pulse_mib", default_mib))
    durations_ms = [int(d) for d in (cal.get("durations_ms") or [20, 50, 200])]
    repeats = int(cal.get("repeats", 3))
    candidate_intervals_ms = [float(iv) for iv in (cal.get("candidate_intervals_ms") or [10.0, 20.0, 50.0])]
    base_interval_ms = float(tel.get("interval_ms") or min(candidate_intervals_ms))

    sysfs_root = _resolve_sysfs_root(req, raw_dir, mode=mode, fixture_mode=fixture_mode)
    if req.get("proc_root"):
        proc_root = Path(str(req["proc_root"])).resolve()
    elif Path("/proc").is_dir():
        proc_root = Path("/proc")
    elif fixture_mode:
        proc_root = raw_dir / ".fixture_proc"
    else:
        proc_root = Path("/proc")

    tag = mp.EvidenceTag(kind="pilot", r2_id=r2_id, plan_id=plan_id, host=platform.node() or "jetson")

    if is_cpu_pulse:
        if not fixture_mode and not (proc_root / "meminfo").is_file():
            raise FileNotFoundError(f"E_PROC_UNREADABLE: {proc_root}/meminfo missing for non-fixture cpu_pulse")

        calibrator = mp.PulseCalibrator(
            cpu_size_mib=pulse_mib,
            hold_ms_grid=tuple(durations_ms),
            repeats=repeats,
            intervals_ms=tuple(candidate_intervals_ms),
        )
        all_rss_export: list[dict[str, Any]] = []
        results_by_interval: dict[float, list[dict[str, Any]]] = {}
        cpu_pulses_all: list[dict[str, Any]] = []
        baseline_ranges = []
        read_ns_by_interval: dict[float, float] = {}
        child_pids: list[int] = []

        if not fixture_mode and not clock.is_virtual:
            # Real Linux host: run every (interval, duration, repeat) in a fresh child subprocess!
            for iv_ms in candidate_intervals_ms:
                iv_results: list[dict[str, Any]] = []
                iv_read_ns: list[int] = []
                for spec in calibrator.cpu_specs():
                    run_res = calibrator.run_cpu_pulse(
                        spec,
                        work_dir=raw_dir / f"cpu_iv_{iv_ms:g}",
                        interval_ms=iv_ms,
                        proc_root=proc_root,
                        tag=tag,
                        timeout_s=60.0,
                    )
                    rows = run_res["rows"]
                    if not rows:
                        raise RuntimeError(f"E_NO_MEMORY_SAMPLES: cpu_pulse iv={iv_ms} hold={spec.hold_ms} produced 0 rows")
                    event_times = {e["phase"]: int(e["t_mono_ns"]) for e in run_res["events"]}
                    if (run_res["returncode"] != 0 or run_res["malformed_event_lines"] or not rows[-1]["final_read"]
                            or not run_res["final_ack"] or run_res["sampler_error"] or not run_res["start_ticks"]
                            or run_res["pid"] in child_pids
                            or any(r["pid"] != run_res["pid"] or r["start_ticks"] != run_res["start_ticks"]
                                   or not r["pid_ok"] or r["proc_gone"] for r in rows)):
                        raise RuntimeError("E_CPU_PULSE_LIFECYCLE: invalid child exit or missing final read")
                    baseline = [r for r in rows if mp.sample_coverage(
                        r, event_times["interpreter_ready"], event_times["pulse_alloc_begin"]) == "complete"]
                    coverage = run_res["pulse_result"].get("coverage", {})
                    if (not coverage or coverage["post"]["complete"] == 0 or coverage["hold"]["invalid"]
                            or any(r[k] == "" for r in rows for k in mp.REQUIRED_FIELDS)):
                        raise RuntimeError("E_CPU_PULSE_COVERAGE: invalid reads or missing post-release observation")
                    blanks = calibrator.blank_fluctuation(baseline)
                    if blanks["n_samples"] < 2:
                        raise RuntimeError("E_CPU_PULSE_BASELINE: need at least two pre-allocation RSS samples")
                    baseline_ranges.append(blanks)
                    if bm.selected(req):
                        bm.sampling(rows)
                        hold = [r["vm_rss_bytes"] for r in rows if mp.sample_coverage(
                            r, event_times["pulse_hold_begin"], event_times["pulse_release"]) == "complete"]
                        bm.require(event_times["pulse_release"] - event_times["pulse_hold_begin"] >= 100_000_000
                                   and len(hold) >= 3 and blanks["rss_range_bytes"] <= 0.05 * 128 * 2**20
                                   and all(abs((v - blanks["rss_median_bytes"]) / (128 * 2**20) - 1) <= .05
                                           for v in (max(hold), tcore.quantile_r7(hold, .5))), "CPU pulse")
                    pid0 = int(rows[0]["pid"])
                    child_pids.append(pid0)
                    iv_read_ns.extend(int(r["read_ns"]) for r in rows if str(r.get("read_ns", "")).strip() != "")
                    all_rss_export.extend(
                        _format_rss_trace_rows(rows, start_ticks=run_res["start_ticks"], phase_events=run_res["events"])
                    )
                    pr = {**run_res["pulse_result"], "interval_ms": iv_ms, "pid": pid0,
                          "start_ticks": run_res["start_ticks"], "child_exit_code": run_res["returncode"],
                          "final_ack": run_res["final_ack"], "event_times_ns": event_times, "blank": blanks}
                    iv_results.append(pr)
                    cpu_pulses_all.append(pr)
                results_by_interval[iv_ms] = iv_results
                if iv_read_ns:
                    read_ns_by_interval[iv_ms] = tcore.quantile_r7(iv_read_ns, 0.5)
        else:
            # Fixture / virtual-clock path: exercise real PulseCalibrator.evaluate_pulse / judge_interval / select_interval
            proc_root = raw_dir / ".pulse_fixture_proc"  # Never write synthetic entries under host /proc.
            # over EVERY (candidate_interval_ms x durations_ms x repeats) using synthetic /proc snapshots!
            base_rss_kib = 65536
            pulse_kib = int(round(pulse_mib * 1024))
            fake_pid_base = os.getpid() + 100000
            sim_idx = 0
            for iv_ms in candidate_intervals_ms:
                iv_results = []
                iv_step_ns = max(1_000_000, int(round(iv_ms * 1_000_000.0)))
                for spec in calibrator.cpu_specs():
                    sim_idx += 1
                    sim_pid = fake_pid_base + sim_idx
                    sim_ticks = 4242 + sim_idx
                    child_pids.append(sim_pid)
                    p_proc = jr._create_synthetic_proc_root(
                        proc_root, sim_pid, start_ticks=sim_ticks, rss_kib=base_rss_kib, hwm_kib=base_rss_kib
                    )
                    rows_p: list[dict[str, Any]] = []
                    events_p: list[dict[str, Any]] = []

                    # Pre-baseline samples (2 samples before pulse_alloc_begin)
                    for _ in range(2):
                        t_ns = clock.tick_ns(iv_step_ns) if clock.is_virtual else time.monotonic_ns()
                        snap = mp.read_process_snapshot(
                            sim_pid, proc_root=p_proc, expected_start_ticks=sim_ticks, read_smaps=True, clock_ns=lambda t=t_ns: t
                        )
                        snap["requested_interval_ms"] = iv_ms
                        snap["boundary_phase"] = "pre_pulse"
                        rows_p.append(snap)

                    t_alloc = clock.tick_ns(500_000) if clock.is_virtual else time.monotonic_ns()
                    events_p.append({"t_mono_ns": t_alloc, "phase": "pulse_alloc_begin", "pid": sim_pid})

                    # Step up synthetic RSS by exact pulse_mib!
                    jr._create_synthetic_proc_root(
                        p_proc,
                        sim_pid,
                        start_ticks=sim_ticks,
                        rss_kib=base_rss_kib + pulse_kib,
                        hwm_kib=base_rss_kib + pulse_kib,
                    )
                    t_hold = clock.tick_ns(500_000) if clock.is_virtual else time.monotonic_ns()
                    events_p.append({"t_mono_ns": t_hold, "phase": "pulse_hold_begin", "pid": sim_pid})

                    hold_ns = int(spec.hold_ms) * 1_000_000
                    t_rel_target = t_hold + hold_ns
                    # Sample at iv_ms cadence during hold window
                    n_hold_ticks = max(1, int(hold_ns // iv_step_ns))
                    for h_i in range(n_hold_ticks):
                        t_s = t_hold + int((h_i + 0.5) * iv_step_ns)
                        if t_s <= t_rel_target:
                            if clock.is_virtual:
                                clock.set_min_ns(t_s)
                            snap = mp.read_process_snapshot(
                                sim_pid, proc_root=p_proc, expected_start_ticks=sim_ticks, read_smaps=False, clock_ns=lambda t=t_s: t
                            )
                            snap["requested_interval_ms"] = iv_ms
                            snap["boundary_phase"] = f"pulse_hold_{spec.hold_ms}ms"
                            rows_p.append(snap)
                    if clock.is_virtual:
                        clock.set_min_ns(t_rel_target)
                    events_p.append({"t_mono_ns": t_rel_target, "phase": "pulse_release", "pid": sim_pid})

                    # Release back to baseline RSS (VmHWM stays at high-water mark!)
                    jr._create_synthetic_proc_root(
                        p_proc,
                        sim_pid,
                        start_ticks=sim_ticks,
                        rss_kib=base_rss_kib,
                        hwm_kib=base_rss_kib + pulse_kib,
                    )
                    t_post = clock.tick_ns(iv_step_ns) if clock.is_virtual else (t_rel_target + iv_step_ns)
                    snap = mp.read_process_snapshot(
                        sim_pid, proc_root=p_proc, expected_start_ticks=sim_ticks, read_smaps=True, clock_ns=lambda t=t_post: t
                    )
                    snap["requested_interval_ms"] = iv_ms
                    snap["boundary_phase"] = "post_pulse"
                    rows_p.append(snap)

                    # Use the fixture's declared 25 us read cost for the entire read.
                    for r in rows_p:
                        r["read_ns"] = 25_000
                    events_p.insert(0, {"t_mono_ns": rows_p[0]["t_mono_ns"], "phase": "interpreter_ready", "pid": sim_pid})
                    events_p.extend([
                        {"t_mono_ns": t_rel_target + 1, "phase": "pulse_release_done", "pid": sim_pid},
                        {"t_mono_ns": t_post + 25_000, "phase": "pre_exit", "pid": sim_pid},
                    ])
                    ev = calibrator.evaluate_pulse(rows_p, events_p, spec)
                    ev.update(interval_ms=iv_ms, pid=sim_pid, start_ticks=sim_ticks,
                              event_times_ns={e["phase"]: e["t_mono_ns"] for e in events_p},
                              blank=calibrator.blank_fluctuation(rows_p[:2]))
                    iv_results.append(ev)
                    cpu_pulses_all.append(ev)
                    all_rss_export.extend(_format_rss_trace_rows(rows_p, start_ticks=sim_ticks, phase_events=events_p))
                results_by_interval[iv_ms] = iv_results
                read_ns_by_interval[iv_ms] = 25000.0

        # Sort monotonic rss_trace across all pulses
        all_rss_export.sort(key=lambda r: int(r["t_mono_ns"]))
        # Do not mistake interpreter startup RSS growth for idle noise.
        blank_stats = (max(baseline_ranges, key=lambda b: b["rss_range_bytes"]) if baseline_ranges
                       else mp.PulseCalibrator.blank_fluctuation(all_rss_export[:2]))
        judgements = [
            calibrator.judge_interval(iv, results_by_interval[iv], blank_stats, read_ns_median=read_ns_by_interval.get(iv))
            for iv in sorted(results_by_interval)
        ]
        selected = calibrator.select_interval(judgements)
        rss_bytes = ea.render_csv_bytes(RSS_TRACE_EXPORT_COLS, all_rss_export)
        rss_sha = sha256_bytes(rss_bytes)

        effective_parameters = {
            "pulse_kind": "cpu",
            "pulse_mib": pulse_mib,
            "durations_ms": durations_ms,
            "repeats": repeats,
            "candidate_intervals_ms": candidate_intervals_ms,
            "n_pulses_executed": len(cpu_pulses_all),
            "rss_n_rows": len(all_rss_export),
            "selected_interval_ms": selected["interval_ms"] if selected else None,
            "virtual_clock": bool(clock.is_virtual),
        }
        status = "PASS" if (selected is not None and len(all_rss_export) > 0) else "FAIL"
        cal_doc = {
            **_common_json_envelope(
                schema="topic11-pilot-cpu-pulse-v1",
                task=task,
                mode=mode,
                execution_env=exec_env,
                r2_id=r2_id,
                plan_id=plan_id,
                effective_parameters=effective_parameters,
                status=status,
            ),
            "pulse_kind": "cpu",
            "pulse_mib": pulse_mib,
            "durations_ms": durations_ms,
            "repeats": repeats,
            "candidate_intervals_ms": candidate_intervals_ms,
            "cpu_pulses": cpu_pulses_all,
            "interval_evaluations": judgements,
            "selected_interval_ms": selected["interval_ms"] if selected else None,
            "selected_interval": selected,
            "rss_trace_sha256": rss_sha,
        }
        json_name = next((o for o in expected_outputs if o.endswith(".json")), "cpu_pulse_calibration.json")
        artifacts: dict[str, bytes] = {
            json_name: ea.render_json_bytes(cal_doc),
            "rss_trace.csv": rss_bytes,
        }
        return {
            "status": status,
            "error_code": None if status == "PASS" else "E_CPU_PULSE_CALIBRATION_FAILED",
            "error": None if status == "PASS" else "No candidate interval satisfied CPU pulse detection/bias criteria",
            "effective_parameters": effective_parameters,
            "artifacts": artifacts,
            "summary": {
                "pulse_kind": "cpu",
                "selected_interval_ms": selected["interval_ms"] if selected else None,
                "n_pulses": len(cpu_pulses_all),
                "rss_n_rows": len(all_rss_export),
            },
        }

    # --- GPU pulse branch (gpu_pulse) ---
    adapter_kind = str(req.get("adapter_kind") or ("simulated" if fixture_mode else "torch_cuda"))
    child_pid, child_rc, start_ticks, gpu_out, rss_rows, events = _run_parent_monitored_child(
        "_worker-gpu-pulse",
        {
            "fixture_mode": fixture_mode,
            "adapter_kind": adapter_kind,
            "cpu_size_mib": 128,
            "gpu_size_mib": pulse_mib,
            "hold_ms_grid": durations_ms,
            "repeats": repeats,
            "intervals_ms": candidate_intervals_ms,
            "virtual_clock": bool(clock.is_virtual),
            "execution_env": exec_env,
            "leak_bytes_on_release": int(req.get("leak_bytes_on_release", 0)),
        },
        raw_dir=raw_dir,
        interval_ms=base_interval_ms,
        proc_root=proc_root,
        sysfs_root=sysfs_root,
        tag=tag,
        fixture_mode=fixture_mode,
        hide_gpu=False,
        timeout_s=float(task.get("max_seconds") or 240.0),
    )

    rss_export = _format_rss_trace_rows(rss_rows, start_ticks=start_ticks, phase_events=events)
    if not rss_export:
        # Non-fixture CUDA-unavailable failure still returns structured FAIL cleanly
        if gpu_out.get("status") == "FAIL":
            status = "FAIL"
            err_code = str(gpu_out.get("error_code") or "E_GPU_PULSE_FAILED")
            err_msg = str(gpu_out.get("error") or "GPU pulse failed")
            effective_parameters = {
                "pulse_kind": "gpu",
                "adapter_kind": adapter_kind,
                "pulse_mib": pulse_mib,
                "durations_ms": durations_ms,
                "repeats": repeats,
                "candidate_intervals_ms": candidate_intervals_ms,
                "child_pid": child_pid,
                "child_exit_code": child_rc,
                "rss_n_rows": 0,
            }
            fail_doc = {
                **_common_json_envelope(
                    schema="topic11-pilot-gpu-pulse-v1",
                    task=task,
                    mode=mode,
                    execution_env=exec_env,
                    r2_id=r2_id,
                    plan_id=plan_id,
                    effective_parameters=effective_parameters,
                    status="FAIL",
                ),
                "pulse_kind": "gpu",
                "adapter_kind": adapter_kind,
                "pulse_mib": pulse_mib,
                "durations_ms": durations_ms,
                "repeats": repeats,
                "candidate_intervals_ms": candidate_intervals_ms,
                "gpu_pulses": list(gpu_out.get("gpu_pulses") or []),
                "uma_rss_summary": {"n_rows": 0},
                "rss_trace_sha256": "",
                "error_code": err_code,
                "error": err_msg,
            }
            json_name = next((o for o in expected_outputs if o.endswith(".json")), "gpu_pulse_calibration.json")
            return {
                "status": "FAIL",
                "error_code": err_code,
                "error": err_msg,
                "effective_parameters": effective_parameters,
                "artifacts": {json_name: ea.render_json_bytes(fail_doc)},
                "summary": gpu_out,
            }
        raise RuntimeError("E_NO_MEMORY_SAMPLES: parent ProcessMemorySampler recorded 0 RSS samples for gpu_pulse")

    rss_bytes = ea.render_csv_bytes(RSS_TRACE_EXPORT_COLS, rss_export)
    rss_sha = sha256_bytes(rss_bytes)
    rss_vals = [int(r["vm_rss_bytes"]) for r in rss_export if str(r.get("vm_rss_bytes", "")).strip() != ""]
    hwm_vals = [int(r["vm_hwm_bytes"]) for r in rss_export if str(r.get("vm_hwm_bytes", "")).strip() != ""]
    uma_rss_summary = {
        "n_rows": len(rss_export),
        "child_pid": child_pid,
        "start_ticks": start_ticks,
        "vm_rss_min_bytes": min(rss_vals) if rss_vals else None,
        "vm_rss_max_bytes": max(rss_vals) if rss_vals else None,
        "vm_hwm_max_bytes": max(hwm_vals) if hwm_vals else None,
        "note": mp.UNIFIED_MEMORY_NOTE,
    }
    status = "PASS" if (child_rc == 0 and gpu_out.get("status") == "PASS" and len(rss_export) > 0) else "FAIL"
    coverage_errors = []
    coverage_by_pulse = []
    if not fixture_mode:
        if (not start_ticks or not rss_export[-1]["final_read"] or gpu_out.get("worker_pid") != child_pid
                or any(r["pid"] != child_pid or r["start_ticks"] != start_ticks or not r["pid_ok"]
                       or r["proc_gone"] or any(r[k] == "" for k in mp.REQUIRED_FIELDS) for r in rss_rows)):
            coverage_errors.append("GPU pulse process identity or final read")
        pulses = gpu_out.get("gpu_pulses") or []
        if bm.selected(req):
            bm.sampling(rss_rows)
            bm.require(len(pulses) == 3 and all(
                p["actual_hold_ms"] >= 100 and p["released_ok"] and abs(p["increment_error_pct"]) <= 5
                and p["peak_delta_bytes"] >= .8 * 256 * 2**20 for p in pulses), "GPU allocator visibility")
        if len(pulses) != len(durations_ms) * repeats:
            coverage_errors.append("GPU pulse count")
        for i, pulse in enumerate(pulses):
            observed = {}
            for begin, end in (("t_pre_idle_ns", "t_alloc_ns"), ("t_hold_ns", "t_release_ns"),
                               ("t_release_done_ns", "t_post_idle_end_ns")):
                counts = mp.coverage_counts(rss_rows, pulse[begin], pulse[end])
                observed[begin] = counts
                if not counts["complete"] or counts["invalid"]:
                    coverage_errors.append(f"pulse {i}: no complete sample in {begin}..{end}")
            coverage_by_pulse.append(observed)
        if coverage_errors:
            status = "FAIL"
    effective_parameters = {
        "pulse_kind": "gpu",
        "adapter_kind": adapter_kind,
        "pulse_mib": pulse_mib,
        "durations_ms": durations_ms,
        "repeats": repeats,
        "candidate_intervals_ms": candidate_intervals_ms,
        "sample_interval_ms": base_interval_ms,
        "child_pid": child_pid,
        "child_exit_code": child_rc,
        "start_ticks": start_ticks,
        "n_pulses_executed": len(gpu_out.get("gpu_pulses") or []),
        "rss_n_rows": len(rss_export),
        "virtual_clock": bool(clock.is_virtual),
    }
    gpu_doc = {
        **_common_json_envelope(
            schema="topic11-pilot-gpu-pulse-v1",
            task=task,
            mode=mode,
            execution_env=exec_env,
            r2_id=r2_id,
            plan_id=plan_id,
            effective_parameters=effective_parameters,
            status=status,
        ),
        "pulse_kind": "gpu",
        "adapter_kind": adapter_kind,
        "pulse_mib": pulse_mib,
        "durations_ms": durations_ms,
        "repeats": repeats,
        "candidate_intervals_ms": candidate_intervals_ms,
        "gpu_pulses": list(gpu_out.get("gpu_pulses") or []),
        "summary": gpu_out.get("summary") or {},
        "uma_rss_summary": uma_rss_summary,
        "coverage_errors": coverage_errors,
        "coverage_by_pulse": coverage_by_pulse,
        "rss_trace_sha256": rss_sha,
    }
    json_name = next((o for o in expected_outputs if o.endswith(".json")), "gpu_pulse_calibration.json")
    artifacts = {
        json_name: ea.render_json_bytes(gpu_doc),
        "rss_trace.csv": rss_bytes,
    }
    return {
        "status": status,
        "error_code": None if status == "PASS" else str(gpu_out.get("error_code") or "E_GPU_PULSE_CALIBRATION_FAILED"),
        "error": None if status == "PASS" else str(gpu_out.get("error") or coverage_errors or "GPU pulse calibration failed"),
        "effective_parameters": effective_parameters,
        "artifacts": artifacts,
        "summary": {
            "pulse_kind": "gpu",
            "adapter_kind": adapter_kind,
            "n_pulses": len(gpu_out.get("gpu_pulses") or []),
            "rss_n_rows": len(rss_export),
        },
    }


# ---------------------------------------------------------------------------
# Executor 4: functional_check
# ---------------------------------------------------------------------------


def execute_functional_check(
    req: Mapping[str, Any],
    *,
    work_dir: Path,
    task_dir: Path,
    raw_dir: Path,
    task: Mapping[str, Any],
    r2_id: str,
    plan_id: str,
    mode: str,
    fixture_mode: bool,
    clock: RealExecutionClock | VirtualExecutionClock,
) -> dict[str, Any]:
    jr = _jr()
    win = dict(task.get("window_indices") or {})
    cal = dict(task.get("calibration_parameters") or {})
    seq_indices = [int(i) for i in (win.get("indices") or list(tcore.functional_window_sequence()))]
    contiguous_count = int(win.get("contiguous_check_count", 10 if win else 0))
    config_id = str(task.get("config_id") or "cpk_Q3_sparse")
    backend = str(task.get("backend") or "cpu1")
    loader_variant = _resolve_loader_variant(task, req)
    check_q3_ring = bool(cal.get("check_q3_ring_1ulp", True))
    check_wrap = bool(cal.get("check_wraparound", True))
    exec_env = "simulation" if fixture_mode else "pilot"

    lat_dir = raw_dir / "func_worker"
    worker_req: dict[str, Any] = {
        "attempt_dir": str(lat_dir),
        "kind": "pilot",
        "r2_id": r2_id,
        "plan_id": plan_id,
        "backend": backend,
        "loader_variant": loader_variant,
        "observer": "off",
        "fixture_mode": fixture_mode,
        "virtual_clock": bool(clock.is_virtual),
        "virtual_start_ns": clock.now_ns() if clock.is_virtual else None,
        "window_indices": seq_indices + list(range(contiguous_count)),
        "functional_sequence_len": len(seq_indices),
        "check_q3_ring_1ulp": check_q3_ring,
        "warmup_n": 0,
        "warmup_min_s": 0.0,
        "execution_env": exec_env,
    }
    if not fixture_mode:
        bdir = jr._require_valid_bundle_dir(req)
        row = jr._resolve_config_row(req, bdir, config_id)
        worker_req["bundle_dir"] = str(bdir)
        worker_req["config_row"] = row
        if backend.startswith("trt_") or loader_variant == "trt_host":
            eng_p, eng_sha = jr._resolve_trt_engine(req, task, config_id, backend, bundle_dir=bdir, work_dir=work_dir)
            worker_req["engine_path"] = eng_p
            worker_req["engine_sha256"] = eng_sha
        if loader_variant == "slim_deploy":
            sp = _resolve_slim_payload_path(req, task, bdir, config_id)
            if sp is None:
                raise FileNotFoundError(f"E_MISSING_SLIM_PAYLOAD: loader='slim_deploy' requires slim_payload_path for {config_id}")
            worker_req["slim_payload_path"] = str(sp)
    if "_runner_ctx" in req:
        worker_req["_runner_ctx"] = req["_runner_ctx"]
        worker_req["_pressure"] = req.get("_pressure")

    w_out = _run_isolated_latency_worker(worker_req, backend=backend, timeout_s=int(task.get("max_seconds") or 120))
    if clock.is_virtual and isinstance(w_out.get("virtual_end_ns"), int):
        clock.set_min_ns(int(w_out["virtual_end_ns"]) + 1_000_000)

    pw_rows = _timing_csv_to_schema_rows(lat_dir / "per_window.csv")
    expected_total = len(seq_indices) + contiguous_count
    if len(pw_rows) != expected_total:
        raise RuntimeError(f"E_WINDOW_COUNT_MISMATCH: functional_check produced {len(pw_rows)} rows != expected {expected_total}")

    seq_rows = pw_rows[: len(seq_indices)]
    obs_seq = [int(r["window_idx"]) for r in seq_rows]
    wrap_events = [i for i, r in enumerate(seq_rows) if int(r["wrap_flag"]) == 1]
    seq_validation = tcore.validate_functional_sequence(
        obs_seq,
        wrap_events=wrap_events if check_wrap else None,
        window_count=WINDOW_COUNT,
    )
    func_run_val = w_out.get("functional_run_validation") or seq_validation
    q3_ring_res = w_out.get("q3_functional_sequence")
    if q3_ring_res is None and not fixture_mode:
        if check_q3_ring:
            raise RuntimeError("E_MISSING_Q3_SEQUENCE: worker returned no Q3 ring vs cold evidence")
        q3_ring_res = {"status": "NOT_REQUESTED"}
    if q3_ring_res is None:
        sample_a = [0.25, -1.5, 3.125, 4.75, 8.0]
        q3_ring_res = {
            "sequence": list(seq_indices),
            "max_ulp": int(pa.max_ulp(sample_a, sample_a)),
            "status": "PASS",
            "fixture_mode": fixture_mode,
        }

    pw_bytes = ea.render_csv_bytes(PER_WINDOW_COLS, pw_rows)
    pw_sha = sha256_bytes(pw_bytes)
    stats = _compute_latency_stats_from_rows(pw_rows)

    q3_ok = (not check_q3_ring) or (q3_ring_res.get("status") == "PASS" and int(q3_ring_res.get("max_ulp", 999)) <= 1)
    status = "PASS" if (w_out.get("status") == "PASS" and seq_validation.get("ok") and q3_ok) else "FAIL"
    effective_parameters = {
        "config_id": config_id,
        "backend": backend,
        "loader_variant": loader_variant,
        "sequence": seq_indices,
        "contiguous_check_count": contiguous_count,
        "n_windows": len(pw_rows),
        "check_q3_ring_1ulp": check_q3_ring,
        "check_wraparound": check_wrap,
        "worker_pid": w_out.get("worker_pid"),
        "virtual_clock": bool(clock.is_virtual),
    }
    func_doc = {
        **_common_json_envelope(
            schema="topic11-pilot-functional-check-v1",
            task=task,
            mode=mode,
            execution_env=exec_env,
            r2_id=r2_id,
            plan_id=plan_id,
            effective_parameters=effective_parameters,
            status=status,
        ),
        "sequence": seq_indices,
        "contiguous_check_count": contiguous_count,
        "q3_ring_1ulp": q3_ring_res,
        "functional_run_validation": func_run_val,
        "per_window_sha256": pw_sha,
        "n_windows": len(pw_rows),
        "latency_summary": stats,
    }
    artifacts = {
        "functional_check.json": ea.render_json_bytes(func_doc),
        "per_window.csv": pw_bytes,
    }
    return {
        "status": status,
        "error_code": None if status == "PASS" else "E_FUNCTIONAL_CHECK_FAILED",
        "error": None if status == "PASS" else f"q3_ok={q3_ok}, seq_ok={seq_validation.get('ok')}",
        "effective_parameters": effective_parameters,
        "artifacts": artifacts,
        "summary": {
            "n_windows": len(pw_rows),
            "q3_ring_1ulp": q3_ring_res,
            "latency_summary": stats,
        },
    }


# ---------------------------------------------------------------------------
# Executor 5: observer_aa
# ---------------------------------------------------------------------------


def execute_observer_aa(
    req: Mapping[str, Any],
    *,
    work_dir: Path,
    task_dir: Path,
    raw_dir: Path,
    task: Mapping[str, Any],
    r2_id: str,
    plan_id: str,
    mode: str,
    fixture_mode: bool,
    clock: RealExecutionClock | VirtualExecutionClock,
) -> dict[str, Any]:
    jr = _jr()
    win = dict(task.get("window_indices") or {})
    warm = dict(task.get("warmup_policy") or {})
    start_idx = int(win.get("start", 0))
    count = int(win.get("count", 200))
    warmup_windows = int(warm.get("windows", 20))
    warmup_min_s = float(warm.get("min_seconds", 5.0))
    record_traj = bool(warm.get("record_trajectory", True))
    config_id = str(task.get("config_id") or "cpk_Q3_sparse")
    backend = str(task.get("backend") or "cpu1")
    loader_variant = _resolve_loader_variant(task, req)
    exec_env = "simulation" if fixture_mode else "pilot"

    indices = [(start_idx + i) % WINDOW_COUNT for i in range(count)]
    base_req: dict[str, Any] = {
        "kind": "pilot",
        "observer_v2": (task.get("calibration_parameters") or {}).get("observer_v2", False),
        "r2_id": r2_id,
        "plan_id": plan_id,
        "backend": backend,
        "loader_variant": loader_variant,
        "observer": "off",
        "fixture_mode": fixture_mode,
        "virtual_clock": bool(clock.is_virtual),
        "window_indices": indices,
        "warmup_n": warmup_windows,
        "warmup_min_s": warmup_min_s,
        "record_warmup_trajectory": record_traj,
        "sysfs_root": req.get("sysfs_root"),
        "execution_env": exec_env,
    }
    eng_p: str | None = None
    eng_sha: str | None = None
    if not fixture_mode:
        bdir = jr._require_valid_bundle_dir(req)
        row = jr._resolve_config_row(req, bdir, config_id)
        base_req["bundle_dir"] = str(bdir)
        base_req["config_row"] = row
        if backend.startswith("trt_") or loader_variant == "trt_host":
            eng_p, eng_sha = jr._resolve_trt_engine(req, task, config_id, backend, bundle_dir=bdir, work_dir=work_dir)
            base_req["engine_path"] = eng_p
            base_req["engine_sha256"] = eng_sha
        if loader_variant == "slim_deploy":
            sp = _resolve_slim_payload_path(req, task, bdir, config_id)
            if sp is None:
                raise FileNotFoundError(f"E_MISSING_SLIM_PAYLOAD: loader='slim_deploy' requires slim_payload_path for {config_id}")
            base_req["slim_payload_path"] = str(sp)
    if "_runner_ctx" in req:
        base_req["_runner_ctx"] = req["_runner_ctx"]
        base_req["_pressure"] = req.get("_pressure")

    # Run two isolated identical-condition observer=off passes so analyze_aa_noise operates on FULL per-window arrays!
    a1_dir = raw_dir / "aa_pass1"
    a1_req = {**base_req, "attempt_dir": str(a1_dir), "virtual_start_ns": clock.now_ns() if clock.is_virtual else None}
    r1 = _run_isolated_latency_worker(a1_req, backend=backend, timeout_s=int(task.get("max_seconds") or 300))
    if clock.is_virtual and isinstance(r1.get("virtual_end_ns"), int):
        clock.set_min_ns(int(r1["virtual_end_ns"]) + 1_000_000)

    a2_dir = raw_dir / "aa_pass2"
    a2_req = {**base_req, "attempt_dir": str(a2_dir), "virtual_start_ns": clock.now_ns() if clock.is_virtual else None}
    r2 = _run_isolated_latency_worker(a2_req, backend=backend, timeout_s=int(task.get("max_seconds") or 300))
    if clock.is_virtual and isinstance(r2.get("virtual_end_ns"), int):
        clock.set_min_ns(int(r2["virtual_end_ns"]) + 1_000_000)

    rows_a1 = _timing_csv_to_schema_rows(a1_dir / "per_window.csv")
    rows_a2 = _timing_csv_to_schema_rows(a2_dir / "per_window.csv")
    walls_a1 = [float(r["wall_ms"]) for r in rows_a1]
    walls_a2 = [float(r["wall_ms"]) for r in rows_a2]

    aa_noise = tcore.analyze_aa_noise([(walls_a1, walls_a2)])

    # Preserve both independent passes. Boundary events come from the actual
    # first/last window timestamps, never from estimated warmup completion.
    events_records: list[dict[str, Any]] = []
    for label, attempt, rows, result in (("A1", a1_dir, rows_a1, r1), ("A2", a2_dir, rows_a2, r2)):
        if len(rows) != count or result.get("observer") != "off":
            raise RuntimeError(f"E_OBSERVER_AA_FAILED: {label} incomplete or observed")
        for boundary, row, timestamp in (
            ("measure_start", rows[0], "t_begin_ns"), ("measure_end", rows[-1], "t_end_ns")
        ):
            events_records.append({
                "t_mono_ns": int(row[timestamp]),
                "event_type": boundary,
                "window_idx": int(row["window_idx"]),
                "detail": {"pass": label, "observer": "off", "count": len(rows),
                           "actual_warmup_windows": result["warmup_executed"]},
            })
        event_file = attempt / "events.jsonl"
        if event_file.is_file():
            for line in event_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    event = json.loads(line)
                    events_records.append({
                        "t_mono_ns": int(event["t_mono_ns"]),
                        "event_type": str(event.get("kind") or event.get("event_type") or "note"),
                        "window_idx": int(event.get("win_idx", event.get("window_idx", start_idx))),
                        "detail": {"pass": label, "worker_event": event.get("detail")},
                    })
    events_records.sort(key=lambda e: int(e["t_mono_ns"]))
    pw_bytes = ea.render_csv_bytes(PER_WINDOW_COLS, rows_a1)
    repeat_bytes = ea.render_csv_bytes(PER_WINDOW_COLS, rows_a2)
    ev_bytes = ea.render_jsonl_bytes(events_records)
    pw_sha = sha256_bytes(pw_bytes)
    ev_sha = sha256_bytes(ev_bytes)
    stats_a1 = _compute_latency_stats_from_rows(rows_a1)

    effective_parameters = {
        "config_id": config_id,
        "backend": backend,
        "loader_variant": loader_variant,
        "order": str(task.get("order") or "AA"),
        "window_start": start_idx,
        "window_count": count,
        "actual_windows_a1": len(rows_a1),
        "actual_windows_a2": len(rows_a2),
        "warmup_windows": warmup_windows,
        "warmup_min_seconds": warmup_min_s,
        "observer": "off",
        "a1_pid": r1.get("worker_pid"),
        "a2_pid": r2.get("worker_pid"),
        "engine_path": eng_p,
        "engine_sha256": eng_sha,
        "virtual_clock": bool(clock.is_virtual),
    }
    status = "PASS" if (r1.get("status") == "PASS" and r2.get("status") == "PASS" and len(rows_a1) == count) else "FAIL"

    timing_done_doc = {
        **_common_json_envelope(
            schema="topic11-pilot-observer-aa-v1",
            task=task,
            mode=mode,
            execution_env=exec_env,
            r2_id=r2_id,
            plan_id=plan_id,
            effective_parameters=effective_parameters,
            status=status,
        ),
        "expected_windows": count,
        "actual_windows": len(rows_a1),
        "latency_summary": stats_a1,
        "aa_noise_analysis": aa_noise,
        "passes": [{field: item.get(field) for field in ("worker_pid", "start_ticks", "warmup_executed",
                    "warmup_bounds_ns", "precision_info", "observer", "backend", "loader_variant",
                    "start_tj_c", "end_tj_c", "process_cpu_ns", "process_wall_ns", "observer_rails", "observer_sources")}
                   for item in (r1, r2)],
        "files": {
            "repeat_per_window.csv": {"sha256": sha256_bytes(repeat_bytes), "size": len(repeat_bytes)},
            "per_window.csv": {"sha256": pw_sha, "size": len(pw_bytes)},
            "events.jsonl": {"sha256": ev_sha, "size": len(ev_bytes)},
        },
    }

    artifacts = {
        "per_window.csv": pw_bytes,
        "repeat_per_window.csv": repeat_bytes,
        "events.jsonl": ev_bytes,
        "timing.done.json": ea.render_json_bytes(timing_done_doc),
    }
    return {
        "status": status,
        "error_code": None if status == "PASS" else "E_OBSERVER_AA_FAILED",
        "error": None if status == "PASS" else f"a1={r1.get('status')} a2={r2.get('status')}",
        "effective_parameters": effective_parameters,
        "artifacts": artifacts,
        "summary": {
            "actual_windows": len(rows_a1),
            "latency_summary": stats_a1,
            "aa_noise_analysis": aa_noise,
        },
    }


# ---------------------------------------------------------------------------
# Executor 6: observer_ab (STRICT AB vs BA sequential isolation)
# ---------------------------------------------------------------------------


def _physical_p2(req: Mapping[str, Any], task: Mapping[str, Any]) -> bool:
    return req.get("physical_pilot") is True and (task.get("phase") == "P2" or ea.is_p3_v25(task))


def _p2_recorder(req, task, raw_dir, clock):
    policy = task.get("telemetry_policy") or {}
    if _physical_p2(req, task) and policy.get("record_tegrastats"):
        return _p0_tegrastats(raw_dir, policy["interval_ms"], clock, workload=True)
    return nullcontext()


def _save_worker_evidence(directory, worker, warm):
    """Archive child metadata before validation, including failed warmup bounds."""
    ep.write_once_json(directory / "worker_evidence.json", worker)
    if warm.get("record_trajectory"):
        bounds = worker["warmup_bounds_ns"]
        if (len(bounds) != worker["warmup_executed"] or len(bounds) < warm["windows"]
                or any(a >= b for a, b in bounds)
                or any(left[1] > right[0] for left, right in zip(bounds, bounds[1:]))
                or (warm["min_seconds"] > 0 and
                    (not bounds or bounds[-1][1] - bounds[0][0] < round(warm["min_seconds"] * 1e9)))):
            raise RuntimeError("E_P2_WARMUP: incomplete worker warmup trajectory")


def execute_observer_ab(
    req: Mapping[str, Any],
    *,
    work_dir: Path,
    task_dir: Path,
    raw_dir: Path,
    task: Mapping[str, Any],
    r2_id: str,
    plan_id: str,
    mode: str,
    fixture_mode: bool,
    clock: RealExecutionClock | VirtualExecutionClock,
) -> dict[str, Any]:
    jr = _jr()
    win = dict(task.get("window_indices") or {})
    warm = dict(task.get("warmup_policy") or {})
    tel = dict(task.get("telemetry_policy") or {})
    cal = dict(task.get("calibration_parameters") or {})
    expected_outputs = [Path(str(x)).name for x in (task.get("expected_outputs") or ())]

    pair_order = str(cal.get("pair_order") or task.get("order") or "AB").upper()
    if task.get("order") and str(task["order"]).upper() != pair_order:
        raise ValueError("E_INVALID_PAIR_ORDER: task order and calibration order disagree")
    if pair_order not in ("AB", "BA"):
        raise ValueError(f"E_INVALID_PAIR_ORDER: observer_ab requires order 'AB' or 'BA', got {pair_order!r}")

    start_idx = int(win.get("start", 0))
    count = int(win.get("count", 200))
    warmup_windows = int(warm.get("windows", 20))
    warmup_min_s = float(warm.get("min_seconds", 5.0))
    interval_ms = float(tel.get("interval_ms") or 200.0)
    sandwich_idle_s = float(cal["sandwich_idle_s"]) if cal.get("sandwich_idle_s") is not None else 0.0
    config_id = str(task.get("config_id") or "cpk_Q3_sparse")
    backend = str(task.get("backend") or "cpu1")
    loader_variant = _resolve_loader_variant(task, req)
    exec_env = "simulation" if fixture_mode else "pilot"

    sysfs_root = _resolve_sysfs_root(req, raw_dir, mode=mode, fixture_mode=fixture_mode)
    if not fixture_mode and not jr.discover_ina3221_sensors(sysfs_root).get("found"):
        raise FileNotFoundError(f"E_MISSING_SYSFS: INA3221 sensors not found under {sysfs_root}")

    indices = [(start_idx + i) % WINDOW_COUNT for i in range(count)]
    base_req: dict[str, Any] = {
        "kind": "pilot",
        "observer_v2": (task.get("calibration_parameters") or {}).get("observer_v2", False),
        "r2_id": r2_id,
        "plan_id": plan_id,
        "backend": backend,
        "loader_variant": loader_variant,
        "fixture_mode": fixture_mode,
        "virtual_clock": bool(clock.is_virtual),
        "window_indices": indices,
        "record_warmup_trajectory": (_physical_p2(req, task) or cal.get("observer_v2", False))
                                    and warm.get("record_trajectory", False),
        "warmup_n": warmup_windows,
        "warmup_min_s": warmup_min_s,
        "telemetry_interval_s": interval_ms / 1000.0,
        "sysfs_root": str(sysfs_root),
        "execution_env": exec_env,
    }
    eng_p: str | None = None
    eng_sha: str | None = None
    if not fixture_mode:
        bdir = jr._require_valid_bundle_dir(req)
        row = jr._resolve_config_row(req, bdir, config_id)
        base_req["bundle_dir"] = str(bdir)
        base_req["config_row"] = row
        if backend.startswith("trt_") or loader_variant == "trt_host":
            eng_p, eng_sha = jr._resolve_trt_engine(req, task, config_id, backend, bundle_dir=bdir, work_dir=work_dir)
            base_req["engine_path"] = eng_p
            base_req["engine_sha256"] = eng_sha
        if loader_variant == "slim_deploy":
            sp = _resolve_slim_payload_path(req, task, bdir, config_id)
            if sp is None:
                raise FileNotFoundError(f"E_MISSING_SLIM_PAYLOAD: loader='slim_deploy' requires slim_payload_path for {config_id}")
            base_req["slim_payload_path"] = str(sp)
    if "_runner_ctx" in req:
        base_req["_runner_ctx"] = req["_runner_ctx"]
        base_req["_pressure"] = req.get("_pressure")

    # Optional pre-sandwich idle baseline (real readings ONLY, NEVER 5.0W default!)
    pre_idle_w: float | None = None
    pre_idle_n = 0
    if sandwich_idle_s > 0.0:
        pre_rows = _collect_telemetry_rows(
            raw_dir,
            "ab_idle_pre",
            duration_s=sandwich_idle_s,
            interval_ms=interval_ms,
            sysfs_root=sysfs_root,
            r2_id=r2_id,
            plan_id=plan_id,
            phase_label="idle_pre",
            fixture_mode=fixture_mode,
            clock=clock,
            require_ina=True,
        )
        pre_idle_w, _, _ = _mean_vdd_in(pre_rows)
        pre_idle_n = len(pre_rows)

    # STRICT execution order: AB -> A(slot=1) then B(slot=2); BA -> B(slot=1) then A(slot=2)
    execution_sequence = ["A_off", "B_on"] if pair_order == "AB" else ["B_on", "A_off"]
    leg_results: dict[str, dict[str, Any]] = {}
    leg_rows: dict[str, list[dict[str, Any]]] = {}
    b_telemetry_rows: list[dict[str, Any]] = []

    for slot_idx, leg_code in enumerate(execution_sequence, start=1):
        is_b = leg_code == "B_on"
        leg_char = "B" if is_b else "A"
        obs_flag = "on" if is_b else "off"
        leg_dir = raw_dir / f"slot{slot_idx}_{leg_code}"
        leg_req = {
            **base_req,
            "attempt_dir": str(leg_dir),
            "observer": obs_flag,
            "virtual_start_ns": clock.now_ns() if clock.is_virtual else None,
        }
        t_leg0_ns = clock.now_ns()
        with _p2_recorder(req, task, raw_dir, clock) if is_b else nullcontext():
            res_leg = _run_isolated_latency_worker(leg_req, backend=backend, timeout_s=int(task.get("max_seconds") or 300))
        if _physical_p2(req, task):
            _save_worker_evidence(leg_dir, res_leg, warm)
        if clock.is_virtual and isinstance(res_leg.get("virtual_end_ns"), int):
            clock.set_min_ns(int(res_leg["virtual_end_ns"]))
        t_leg1_ns = clock.now_ns()

        rows_leg = _timing_csv_to_schema_rows(
            leg_dir / "per_window.csv",
            extra_cols={"leg": leg_char, "observer": obs_flag, "execution_slot": slot_idx},
        )
        leg_results[leg_char] = res_leg
        leg_rows[leg_char] = rows_leg

        if res_leg.get("observer") != obs_flag:
            raise RuntimeError(f"E_OBSERVER_AB_FAILED: worker did not honor {obs_flag}")
        if is_b:
            tel_csv = leg_dir / "telemetry" / "samples.csv"
            if not clock.is_virtual:
                if not tel_csv.is_file():
                    raise RuntimeError("E_OBSERVER_AB_FAILED: missing concurrent B telemetry")
                b_telemetry_rows = _convert_collector_csv_to_schema_rows(
                    tel_csv,
                    clock=clock,
                    phase_label="B_on",
                    sysfs_root=sysfs_root,
                    require_ina=True,
                    strict_idle=bool(cal.get("observer_v2")),
                )
            else:
                dur_b = max(interval_ms / 1000.0 * 2.0, (t_leg1_ns - t_leg0_ns) / 1e9)
                b_telemetry_rows = _collect_telemetry_rows(
                    raw_dir,
                    f"slot{slot_idx}_b_tel",
                    duration_s=dur_b,
                    interval_ms=interval_ms,
                    sysfs_root=sysfs_root,
                    r2_id=r2_id,
                    plan_id=plan_id,
                    phase_label="B_on",
                    fixture_mode=fixture_mode,
                    # Simulate the collector concurrently on the same virtual
                    # timeline, not a second interval after the measured B leg.
                    clock=VirtualExecutionClock(start_ns=t_leg0_ns),
                    require_ina=True,
                )
                for sample in b_telemetry_rows:
                    sample["t_wall_utc"] = clock.wall_utc(int(sample["t_mono_ns"]))
                clock.set_min_ns(int(b_telemetry_rows[-1]["t_mono_ns"]))

        if clock.is_virtual:
            clock.advance_ns(5_000_000)

    # Optional post-sandwich idle baseline
    post_idle_w: float | None = None
    post_idle_n = 0
    if sandwich_idle_s > 0.0:
        post_rows = _collect_telemetry_rows(
            raw_dir,
            "ab_idle_post",
            duration_s=sandwich_idle_s,
            interval_ms=interval_ms,
            sysfs_root=sysfs_root,
            r2_id=r2_id,
            plan_id=plan_id,
            phase_label="idle_post",
            fixture_mode=fixture_mode,
            clock=clock,
            require_ina=True,
        )
        post_idle_w, _, _ = _mean_vdd_in(post_rows)
        post_idle_n = len(post_rows)

    sandwich_idle: dict[str, Any] = {
        "enabled": sandwich_idle_s > 0.0,
        "sandwich_idle_s": sandwich_idle_s,
        "pre_w": pre_idle_w,
        "post_w": post_idle_w,
        "drift_w": (post_idle_w - pre_idle_w) if (pre_idle_w is not None and post_idle_w is not None) else None,
        "pre_n_samples": pre_idle_n,
        "post_n_samples": post_idle_n,
    }

    rows_a = leg_rows["A"]
    rows_b = leg_rows["B"]
    walls_a = [float(r["wall_ms"]) for r in rows_a]
    walls_b = [float(r["wall_ms"]) for r in rows_b]

    a_mean_ms = math.fsum(walls_a) / len(walls_a)
    a_p99_ms = tcore.quantile_r7(walls_a, 0.99)
    b_mean_ms = math.fsum(walls_b) / len(walls_b)
    b_p99_ms = tcore.quantile_r7(walls_b, 0.99)
    delta_mean_pct = 100.0 * (b_mean_ms / a_mean_ms - 1.0)
    delta_p99_pct = 100.0 * (b_p99_ms / a_p99_ms - 1.0)

    ab_ba_analysis = tcore.analyze_observer_ab_ba(
        [{"order": pair_order, "a_ms": walls_a, "b_ms": walls_b}],
        require_balanced_order=False,
        allow_overhead_subtraction=False,
    )

    pair_a_bytes = ea.render_csv_bytes(PAIR_WINDOW_COLS, rows_a)
    pair_b_bytes = ea.render_csv_bytes(PAIR_WINDOW_COLS, rows_b)
    sha_a = sha256_bytes(pair_a_bytes)
    sha_b = sha256_bytes(pair_b_bytes)

    obs_tel_bytes: bytes | None = None
    if "observer_telemetry.csv" in expected_outputs or not expected_outputs:
        tel_export = [{c: r[c] for c in IDLE_TELEMETRY_COLS} for r in b_telemetry_rows]
        obs_tel_bytes = ea.render_csv_bytes(IDLE_TELEMETRY_COLS, tel_export)

    effective_parameters = {
        "config_id": config_id,
        "backend": backend,
        "loader_variant": loader_variant,
        "order": pair_order,
        "execution_sequence": execution_sequence,
        "window_start": start_idx,
        "window_count": count,
        "actual_windows_a": len(rows_a),
        "actual_windows_b": len(rows_b),
        "warmup_windows": warmup_windows,
        "warmup_min_seconds": warmup_min_s,
        "interval_ms": interval_ms,
        "sandwich_idle_s": sandwich_idle_s,
        "a_pid": leg_results["A"].get("worker_pid"),
        "b_pid": leg_results["B"].get("worker_pid"),
        "engine_path": eng_p,
        "engine_sha256": eng_sha,
        "virtual_clock": bool(clock.is_virtual),
    }

    status = (
        "PASS"
        if (
            leg_results["A"].get("status") == "PASS"
            and leg_results["B"].get("status") == "PASS"
            and len(rows_a) == count
            and len(rows_b) == count
        )
        else "FAIL"
    )

    summary_doc = {
        **_common_json_envelope(
            schema="topic11-pilot-observer-ab-v1",
            task=task,
            mode=mode,
            execution_env=exec_env,
            r2_id=r2_id,
            plan_id=plan_id,
            effective_parameters=effective_parameters,
            status=status,
        ),
        "order": pair_order,
        "execution_sequence": execution_sequence,
        **({"passes": [leg_results["A"], leg_results["B"]]} if cal.get("observer_v2") else {}),
        "a_mean_ms": a_mean_ms,
        "a_p99_ms": a_p99_ms,
        "b_mean_ms": b_mean_ms,
        "b_p99_ms": b_p99_ms,
        "delta_mean_pct": delta_mean_pct,
        "delta_p99_pct": delta_p99_pct,
        "ab_ba_analysis": ab_ba_analysis,
        "sandwich_idle": sandwich_idle,
        "pair_a_sha256": sha_a,
        "pair_b_sha256": sha_b,
        **({"observer_telemetry_sha256": sha256_bytes(obs_tel_bytes)} if obs_tel_bytes is not None else {}),
    }

    summary_name = next((o for o in expected_outputs if o.endswith(".json")), "pair_summary.json")
    artifacts: dict[str, bytes] = {
        "pair_A_per_window.csv": pair_a_bytes,
        "pair_B_per_window.csv": pair_b_bytes,
        summary_name: ea.render_json_bytes(summary_doc),
    }
    if sandwich_idle_s > 0:
        for name, trace in (("idle_pre.csv", pre_rows), ("idle_post.csv", post_rows)):
            artifacts[name] = ea.render_csv_bytes(
                IDLE_TELEMETRY_COLS, [{col: row[col] for col in IDLE_TELEMETRY_COLS} for row in trace]
            )
    if obs_tel_bytes is not None:
        artifacts["observer_telemetry.csv"] = obs_tel_bytes

    return {
        "status": status,
        "error_code": None if status == "PASS" else "E_OBSERVER_AB_FAILED",
        "error": None if status == "PASS" else f"A={leg_results['A'].get('status')} B={leg_results['B'].get('status')}",
        "effective_parameters": effective_parameters,
        "artifacts": artifacts,
        "summary": {
            "order": pair_order,
            "execution_sequence": execution_sequence,
            "a_mean_ms": a_mean_ms,
            "b_mean_ms": b_mean_ms,
            "delta_mean_pct": delta_mean_pct,
            "delta_p99_pct": delta_p99_pct,
            "sandwich_idle": sandwich_idle,
        },
    }


# ---------------------------------------------------------------------------
# Executor 7: warmup_traj
# ---------------------------------------------------------------------------


def execute_warmup_traj(
    req: Mapping[str, Any],
    *,
    work_dir: Path,
    task_dir: Path,
    raw_dir: Path,
    task: Mapping[str, Any],
    r2_id: str,
    plan_id: str,
    mode: str,
    fixture_mode: bool,
    clock: RealExecutionClock | VirtualExecutionClock,
) -> dict[str, Any]:
    jr = _jr()
    win = dict(task.get("window_indices") or {})
    warm = dict(task.get("warmup_policy") or {})
    tel = dict(task.get("telemetry_policy") or {})
    cal = dict(task.get("calibration_parameters") or {})
    expected_outputs = [Path(str(x)).name for x in (task.get("expected_outputs") or ())]

    start_idx = int(win.get("start", 0))
    count = int(win.get("count", 300))
    warmup_windows = int(warm.get("windows", 0))
    warmup_min_s = float(warm.get("min_seconds", 0.0))
    observer = str(tel.get("observer") or "off")
    record_tegrastats = bool(tel.get("record_tegrastats", False))
    need_freq_trace = (observer == "on") or record_tegrastats or ("gpu_freq_trace.csv" in expected_outputs)
    interval_ms = float(tel.get("interval_ms") or 200.0)
    candidate_warmups = list(cal.get("candidate_warmups") or [])
    config_id = str(task.get("config_id") or "ld_Q3_full")
    backend = str(task.get("backend") or "gpu_native")
    loader_variant = _resolve_loader_variant(task, req)
    exec_env = "simulation" if fixture_mode else "pilot"

    sysfs_root = _resolve_sysfs_root(req, raw_dir, mode=mode, fixture_mode=fixture_mode)
    indices = [(start_idx + i) % WINDOW_COUNT for i in range(count)]

    wt_dir = raw_dir / "warmup_worker"
    wt_req: dict[str, Any] = {
        "attempt_dir": str(wt_dir),
        "kind": "pilot",
        "warmup_v2": cal.get("warmup_v2", False),
        "p3_v25": ea.is_p3_v25(task) and not fixture_mode,
        "r2_id": r2_id,
        "plan_id": plan_id,
        "backend": backend,
        "loader_variant": loader_variant,
        "observer": "on" if (need_freq_trace and not clock.is_virtual) else "off",
        "fixture_mode": fixture_mode,
        "virtual_clock": bool(clock.is_virtual),
        "virtual_start_ns": clock.now_ns() if clock.is_virtual else None,
        "window_indices": indices,
        "record_warmup_trajectory": _physical_p2(req, task) and warm.get("record_trajectory", False),
        "warmup_n": warmup_windows,
        "warmup_min_s": warmup_min_s,
        "telemetry_interval_s": interval_ms / 1000.0,
        "sysfs_root": str(sysfs_root),
        "execution_env": exec_env,
    }
    eng_p: str | None = None
    eng_sha: str | None = None
    if not fixture_mode:
        bdir = jr._require_valid_bundle_dir(req)
        row = jr._resolve_config_row(req, bdir, config_id)
        wt_req["bundle_dir"] = str(bdir)
        wt_req["config_row"] = row
        if backend.startswith("trt_") or loader_variant == "trt_host":
            eng_p, eng_sha = jr._resolve_trt_engine(req, task, config_id, backend, bundle_dir=bdir, work_dir=work_dir)
            wt_req["engine_path"] = eng_p
            wt_req["engine_sha256"] = eng_sha
        if loader_variant == "slim_deploy":
            sp = _resolve_slim_payload_path(req, task, bdir, config_id)
            if sp is None:
                raise FileNotFoundError(f"E_MISSING_SLIM_PAYLOAD: loader='slim_deploy' requires slim_payload_path for {config_id}")
            wt_req["slim_payload_path"] = str(sp)
    if "_runner_ctx" in req:
        wt_req["_runner_ctx"] = req["_runner_ctx"]
        wt_req["_pressure"] = req.get("_pressure")

    t0_ns = clock.now_ns()
    wt_out = _run_isolated_latency_worker(wt_req, backend=backend, timeout_s=int(task.get("max_seconds") or 300))
    if _physical_p2(req, task) or wt_req["p3_v25"]:
        _save_worker_evidence(wt_dir, wt_out, warm)
    if clock.is_virtual and isinstance(wt_out.get("virtual_end_ns"), int):
        clock.set_min_ns(int(wt_out["virtual_end_ns"]))
    t1_ns = clock.now_ns()

    pw_rows = _timing_csv_to_schema_rows(wt_dir / "per_window.csv")
    pw_bytes = ea.render_csv_bytes(PER_WINDOW_COLS, pw_rows)
    pw_sha = sha256_bytes(pw_bytes)
    stats = _compute_latency_stats_from_rows(pw_rows)

    freq_bytes: bytes | None = None
    freq_sha: str | None = None
    freq_rows_export: list[dict[str, Any]] = []
    if need_freq_trace:
        tel_csv = wt_dir / "telemetry" / "samples.csv"
        if not clock.is_virtual and tel_csv.is_file():
            raw_tel = _convert_collector_csv_to_schema_rows(
                tel_csv, clock=clock, phase_label="warmup_traj", sysfs_root=sysfs_root, require_ina=False
            )
        elif cal.get("warmup_v2") and not clock.is_virtual:
            raise RuntimeError("E_WARMUP_TRACE: missing concurrent frequency samples")
        else:
            dur_s = max((interval_ms / 1000.0) * 2.5, (t1_ns - t0_ns) / 1e9)
            raw_tel = _collect_telemetry_rows(
                raw_dir,
                "warmup_freq",
                duration_s=dur_s,
                interval_ms=interval_ms,
                sysfs_root=sysfs_root,
                r2_id=r2_id,
                plan_id=plan_id,
                phase_label="warmup_traj",
                fixture_mode=fixture_mode,
                clock=clock,
                require_ina=False,
            )
        freq_rows_export = [{c: r[c] for c in GPU_FREQ_TRACE_COLS} for r in raw_tel]
        if "gpu_freq_trace.csv" in expected_outputs:
            freq_bytes = ea.render_csv_bytes(GPU_FREQ_TRACE_COLS, freq_rows_export)
            freq_sha = sha256_bytes(freq_bytes)

    candidates = candidate_warmups or [{"windows": max(1, warmup_windows), "min_seconds": warmup_min_s}]
    trajectory = ea.evaluate_warmup(pw_rows, freq_rows_export, candidates, interval_ms=interval_ms,
                                    primary_only=ea.is_p3_v25(task))
    selected_warmup = trajectory["selected_warmup"]

    effective_parameters = {
        "config_id": config_id,
        "backend": backend,
        "loader_variant": loader_variant,
        "window_start": start_idx,
        "window_count": count,
        "actual_windows": len(pw_rows),
        "warmup_windows": warmup_windows,
        "warmup_min_seconds": warmup_min_s,
        "observer": observer,
        "record_tegrastats": record_tegrastats,
        "interval_ms": interval_ms if need_freq_trace else None,
        "n_freq_samples": len(freq_rows_export),
        "worker_pid": wt_out.get("worker_pid"),
        "engine_path": eng_p,
        "engine_sha256": eng_sha,
        "virtual_clock": bool(clock.is_virtual),
    }
    status = "PASS" if (wt_out.get("status") == "PASS" and len(pw_rows) == count) else "FAIL"

    summary_doc = {
        **_common_json_envelope(
            schema="topic11-pilot-warmup-traj-v1",
            task=task,
            mode=mode,
            execution_env=exec_env,
            r2_id=r2_id,
            plan_id=plan_id,
            effective_parameters=effective_parameters,
            status=status,
        ),
        "window_start": start_idx,
        "window_count": len(pw_rows),
        "warmup_windows": warmup_windows,
        "warmup_min_seconds": warmup_min_s,
        **trajectory,
        "latency_summary": stats,
        "per_window_sha256": pw_sha,
        "gpu_freq_trace_sha256": freq_sha,
        **({"worker": {key: wt_out[key] for key in (
            "worker_pid", "start_ticks", "backend", "loader_variant", "observer", "n_win",
            "warmup_executed", "warmup_bounds_ns", "precision_info", "frontend_kind", "prefill_events",
            "observer_rails", "observer_sources", "telemetry_start_status", "telemetry_status", "file_sha256s",
        )}} if wt_req["p3_v25"] else {}),
    }
    summary_name = next((o for o in expected_outputs if o.endswith(".json")), "warmup_verdict.json")
    artifacts: dict[str, bytes] = {
        "per_window.csv": pw_bytes,
        summary_name: ea.render_json_bytes(summary_doc),
    }
    if freq_bytes is not None:
        artifacts["gpu_freq_trace.csv"] = freq_bytes

    return {
        "status": status,
        "error_code": None if status == "PASS" else "E_WARMUP_TRAJ_FAILED",
        "error": None if status == "PASS" else f"worker status={wt_out.get('status')}",
        "effective_parameters": effective_parameters,
        "artifacts": artifacts,
        "summary": {
            "window_count": len(pw_rows),
            "selected_warmup": selected_warmup,
            "latency_summary": stats,
        },
    }


# ---------------------------------------------------------------------------
# Executor 8: power_interval (sustained & 1 Hz replay + sandwich idle + cooldown)
# ---------------------------------------------------------------------------


def execute_power_interval(
    req: Mapping[str, Any],
    *,
    work_dir: Path,
    task_dir: Path,
    raw_dir: Path,
    task: Mapping[str, Any],
    r2_id: str,
    plan_id: str,
    mode: str,
    fixture_mode: bool,
    clock: RealExecutionClock | VirtualExecutionClock,
) -> dict[str, Any]:
    jr = _jr()
    cal = dict(task.get("calibration_parameters") or {})
    tel = dict(task.get("telemetry_policy") or {})
    audit_increment = cal.get("increment_v2") is True
    warm = dict(task.get("warmup_policy") or {})
    win = dict(task.get("window_indices") or {})
    variant = str(task.get("variant") or "")
    expected_outputs = [Path(str(x)).name for x in (task.get("expected_outputs") or ())]
    config_id = str(task.get("config_id") or "cpk_Q3_sparse")
    backend = str(task.get("backend") or "cpu1")
    loader_variant = _resolve_loader_variant(task, req)
    exec_env = "simulation" if fixture_mode else "pilot"

    is_replay_1hz = (
        ("replay_s" in cal)
        or ("replay1hz" in variant.lower())
        or ("replay_1hz" in variant.lower())
        or ("replay_1hz_windows.csv" in expected_outputs)
    )
    power_mode_kind = "replay_1hz" if is_replay_1hz else "sustained"

    interval_ms = float(tel.get("interval_ms") or cal.get("interval_ms") or 200.0)
    phase_shift_ms = float(
        cal.get(
            "phase_shift_ms",
            round(interval_ms / 3.0) if cal.get("shifted_phase") else 0.0,
        )
    )
    sandwich_idle_s = float(cal.get("sandwich_idle_s", 30.0))
    steady_last_s = float(cal.get("steady_last_s", 45.0))
    cooldown_min_s = float(cal.get("cooldown_min_s", 30.0))
    cooldown_max_s = float(cal.get("cooldown_max_s", 120.0))
    cooldown_margin_c = float(cal.get("cooldown_margin_c", 3.0))
    sustained_s = float(cal.get("sustained_s", 60.0))
    replay_s = float(cal.get("replay_s", float(win.get("count", 60))))
    replay_count = int(win.get("count", max(1, int(round(replay_s)))))
    start_idx = int(win.get("start", 0))
    warmup_windows = int(warm.get("windows", 10 if is_replay_1hz else 20))
    warmup_min_s = float(warm.get("min_seconds", 2.0 if is_replay_1hz else 5.0))

    sysfs_root = _resolve_sysfs_root(req, raw_dir, mode=mode, fixture_mode=fixture_mode)

    # 1. Pre-idle baseline (NEVER defaults to 5.0 W!)
    if bool(req.get("skip_idle_baseline", False)) or sandwich_idle_s <= 0.0:
        raise ValueError("E_MISSING_IDLE_BASELINE: pre-idle baseline is mandatory for power_interval (no 5.0 W fallback)")
    if not fixture_mode and not jr.discover_ina3221_sensors(sysfs_root).get("found"):
        raise FileNotFoundError(f"E_MISSING_SYSFS: INA3221 sensors not found under {sysfs_root}")

    idle_pre_rows = _collect_telemetry_rows(
        raw_dir,
        "idle_pre",
        duration_s=sandwich_idle_s,
        interval_ms=interval_ms,
        sysfs_root=sysfs_root,
        r2_id=r2_id,
        plan_id=plan_id,
        phase_label="idle_pre",
        fixture_mode=fixture_mode,
        clock=clock,
        strict_idle=audit_increment,
        require_ina=True,
    )
    idle_pre_w, t_pre_ns, idle_tj_c = _mean_vdd_in(idle_pre_rows)
    if idle_pre_w is None or t_pre_ns is None or len(idle_pre_rows) < 2:
        raise RuntimeError("E_MISSING_IDLE_BASELINE: failed to measure valid pre-idle VDD_IN baseline")
    if idle_tj_c is None:
        idle_tj_c = jr.read_tj_c(jr.discover_thermal_zones(sysfs_root))
        if idle_tj_c is None:
            raise RuntimeError("E_MISSING_IDLE_TEMPERATURE: cooldown requires a measured baseline")

    # 2. Check 1 Hz dual-proof legal skip BEFORE running full 1 Hz replay
    sust_proof_ms = req.get("sustained_mean_ms")
    if sust_proof_ms is None:
        sust_proof_ms = cal.get("sustained_mean_ms")
    if is_replay_1hz and sust_proof_ms is not None and float(sust_proof_ms) >= REALTIME_DEADLINE_MS:
        fast10_ms = req.get("fast_check_10win_mean_ms")
        if fast10_ms is None:
            # Execute a real 10-window fast check to obtain the second proof!
            fc_dir = raw_dir / "fast10_check"
            fc_req: dict[str, Any] = {
                "attempt_dir": str(fc_dir),
                "kind": "pilot",
                "r2_id": r2_id,
                "plan_id": plan_id,
                "backend": backend,
                "loader_variant": loader_variant,
                "observer": "off",
                "fixture_mode": fixture_mode,
                "virtual_clock": bool(clock.is_virtual),
                "virtual_start_ns": clock.now_ns() if clock.is_virtual else None,
                "window_indices": [(start_idx + i) % WINDOW_COUNT for i in range(10)],
                "warmup_n": 0,
                "warmup_min_s": 0.0,
                "execution_env": exec_env,
            }
            if not fixture_mode:
                bdir = jr._require_valid_bundle_dir(req)
                fc_req["bundle_dir"] = str(bdir)
                fc_req["config_row"] = jr._resolve_config_row(req, bdir, config_id)
            fc_out = _run_isolated_latency_worker(fc_req, backend=backend)
            fast10_ms = float(fc_out["mean_wall_ms"])
        if float(fast10_ms) >= REALTIME_DEADLINE_MS:
            legal_skip_reason = (
                f"dual_proof_mean_ge_1000ms(sustained_mean_ms={float(sust_proof_ms):.3f}, "
                f"fast_check_10win_mean_ms={float(fast10_ms):.3f})"
            )
            idle_post_rows = _collect_telemetry_rows(
                raw_dir,
                "idle_post_skip",
                duration_s=min(sandwich_idle_s, 5.0) if clock.is_virtual else sandwich_idle_s,
                interval_ms=interval_ms,
                sysfs_root=sysfs_root,
                r2_id=r2_id,
                plan_id=plan_id,
                phase_label="idle_post",
                fixture_mode=fixture_mode,
                clock=clock,
                require_ina=True,
            )
            idle_post_w, _t_post_ns, _ = _mean_vdd_in(idle_post_rows)
            eff_skip = {
                "config_id": config_id,
                "backend": backend,
                "loader_variant": loader_variant,
                "power_mode_kind": "replay_1hz",
                "interval_ms": interval_ms,
                "phase_shift_ms": phase_shift_ms,
                "sandwich_idle_s": sandwich_idle_s,
                "dual_proof": {
                    "sustained_mean_ms": float(sust_proof_ms),
                    "fast_check_10win_mean_ms": float(fast10_ms),
                },
                "legal_skip_reason": legal_skip_reason,
                "virtual_clock": bool(clock.is_virtual),
            }
            artifacts_skip: dict[str, bytes] = {}
            if "replay_1hz_windows.csv" in expected_outputs:
                artifacts_skip["replay_1hz_windows.csv"] = ea.render_csv_bytes(REPLAY_1HZ_WINDOW_COLS, [])
            if "idle_pre.csv" in expected_outputs:
                artifacts_skip["idle_pre.csv"] = ea.render_csv_bytes(
                    IDLE_TELEMETRY_COLS, [{c: r[c] for c in IDLE_TELEMETRY_COLS} for r in idle_pre_rows]
                )
            if "idle_post.csv" in expected_outputs:
                artifacts_skip["idle_post.csv"] = ea.render_csv_bytes(
                    IDLE_TELEMETRY_COLS, [{c: r[c] for c in IDLE_TELEMETRY_COLS} for r in idle_post_rows]
                )
            if "ina_trace.csv" in expected_outputs:
                combined_skip = []
                for s_idx, r in enumerate(list(idle_pre_rows) + list(idle_post_rows)):
                    combined_skip.append({c: (s_idx if c == "sample_idx" else r[c]) for c in INA_TRACE_COLS})
                artifacts_skip["ina_trace.csv"] = ea.render_csv_bytes(INA_TRACE_COLS, combined_skip)
            if "cooldown.csv" in expected_outputs:
                artifacts_skip["cooldown.csv"] = ea.render_csv_bytes(COOLDOWN_COLS, [])
            for jname in ("confirm_power.json", "confirm_r2_power.json"):
                if jname in expected_outputs:
                    skip_doc = {
                        **_common_json_envelope(
                            schema="topic11-pilot-power-v1",
                            task=task,
                            mode=mode,
                            execution_env=exec_env,
                            r2_id=r2_id,
                            plan_id=plan_id,
                            effective_parameters=eff_skip,
                            status="LEGAL_SKIP",
                        ),
                        "power_mode_kind": "replay_1hz",
                        "interval_ms": interval_ms,
                        "phase_shift_ms": phase_shift_ms,
                        "idle_pre_w": idle_pre_w,
                        "idle_post_w": idle_post_w,
                        "baseline_drift_w": (idle_post_w - idle_pre_w) if idle_post_w is not None else None,
                        "legacy_energy_mj_per_win": None,
                        "trapezoid_energy_mj_per_win": None,
                        "steady_window_count": 0,
                        "cooldown_s": 0.0,
                        "legal_skip_reason": legal_skip_reason,
                    }
                    artifacts_skip[jname] = ea.render_json_bytes(skip_doc)
            return {
                "status": "LEGAL_SKIP",
                "error_code": None,
                "error": None,
                "legal_skip_reason": legal_skip_reason,
                "cooldown_s": 0.0,
                "effective_parameters": eff_skip,
                "artifacts": artifacts_skip,
                "summary": {
                    "power_mode_kind": "replay_1hz",
                    "legal_skip_reason": legal_skip_reason,
                    "idle_pre_w": idle_pre_w,
                    "idle_post_w": idle_post_w,
                },
            }

    # 3. Workload Phase (isolated child subprocess `_worker-r2-power`)
    pw_dir = raw_dir / "power_worker"
    pw_req: dict[str, Any] = {
        "attempt_dir": str(pw_dir),
        "kind": "pilot",
        "r2_id": r2_id,
        "plan_id": plan_id,
        "backend": backend,
        "loader_variant": loader_variant,
        "power_mode": power_mode_kind,
        "fixture_mode": fixture_mode,
        "virtual_clock": bool(clock.is_virtual),
        "virtual_start_ns": clock.now_ns() if clock.is_virtual else None,
        "sysfs_root": str(sysfs_root),
        "sustained_s": sustained_s,
        "replay_s": replay_s,
        "replay_count": replay_count,
        "steady_last_s": steady_last_s,
        "start_idx": start_idx,
        "record_warmup_trajectory": _physical_p2(req, task) and warm.get("record_trajectory", False),
        "warmup_n": warmup_windows,
        "warmup_min_s": warmup_min_s,
        "telemetry_interval_s": interval_ms / 1000.0,
        "phase_offset_s": (phase_shift_ms / 1000.0) % (interval_ms / 1000.0) if phase_shift_ms > 0.0 else 0.0,
        "period_s": 1.0,
        "idle_vdd_in_w": float(idle_pre_w),
        "execution_env": exec_env,
    }
    eng_p: str | None = None
    eng_sha: str | None = None
    if not fixture_mode:
        bdir = jr._require_valid_bundle_dir(req)
        row = jr._resolve_config_row(req, bdir, config_id)
        pw_req["bundle_dir"] = str(bdir)
        pw_req["config_row"] = row
        if backend.startswith("trt_") or loader_variant == "trt_host":
            eng_p, eng_sha = jr._resolve_trt_engine(req, task, config_id, backend, bundle_dir=bdir, work_dir=work_dir)
            pw_req["engine_path"] = eng_p
            pw_req["engine_sha256"] = eng_sha
        if loader_variant == "slim_deploy":
            sp = _resolve_slim_payload_path(req, task, bdir, config_id)
            if sp is None:
                raise FileNotFoundError(f"E_MISSING_SLIM_PAYLOAD: loader='slim_deploy' requires slim_payload_path for {config_id}")
            pw_req["slim_payload_path"] = str(sp)
    if "_runner_ctx" in req:
        pw_req["_runner_ctx"] = req["_runner_ctx"]
        pw_req["_pressure"] = req.get("_pressure")

    if "_runner_ctx" in pw_req:
        pw_out = jr._worker_r2_power(pw_req)
    else:
        pw_out = jr._run_isolated_worker(
            "_worker-r2-power",
            pw_req,
            cpu_threads=4 if backend == "cpu4" else 1,
            hide_gpu=backend in ("cpu1", "cpu4", "cpu_fp32"),
            timeout_s=int(task.get("max_seconds") or 360),
        )

    if _physical_p2(req, task):
        _save_worker_evidence(pw_dir, pw_out, warm)
    if clock.is_virtual and isinstance(pw_out.get("virtual_end_ns"), int):
        clock.set_min_ns(int(pw_out["virtual_end_ns"]))

    # Load window rows produced by power worker
    raw_win_rows = _timing_csv_to_schema_rows(pw_dir / "per_window.csv")
    if not raw_win_rows:
        raise RuntimeError("E_POWER_EMPTY_WINDOWS: power worker recorded 0 windows")

    t_last_end_ns = int(raw_win_rows[-1]["t_end_ns"])
    steady_cutoff_ns = t_last_end_ns - int(round(steady_last_s * 1_000_000_000.0))
    # Mark last steady_last_s as in_steady=1 (ensuring >=1 steady window)
    steady_flags = [1 if int(r["t_begin_ns"]) >= steady_cutoff_ns else 0 for r in raw_win_rows]
    if not any(steady_flags):
        raise RuntimeError("E_NO_STEADY_WINDOWS: no complete windows in requested steady interval")

    replay_pacing_rows = list(pw_out.get("replay_pacing") or [])
    sustained_rows_export: list[dict[str, Any]] = []
    replay_rows_export: list[dict[str, Any]] = []
    if is_replay_1hz:
        for i, r in enumerate(raw_win_rows):
            if len(replay_pacing_rows) != len(raw_win_rows):
                raise RuntimeError("E_INCOMPLETE_REPLAY_PACING")
            pace = replay_pacing_rows[i]
            elapsed_s = float(pace["elapsed_s"])
            sleep_s = float(pace["sleep_s"])
            period_actual_s = float(pace["period_actual_s"])
            replay_rows_export.append(
                {
                    "seq_idx": int(r["seq_idx"]),
                    "window_idx": int(r["window_idx"]),
                    "t_begin_ns": int(r["t_begin_ns"]),
                    "t_end_ns": int(r["t_end_ns"]),
                    "wall_ms": float(r["wall_ms"]),
                    "elapsed_s": elapsed_s,
                    "sleep_s": sleep_s,
                    "period_actual_s": max(1e-6, period_actual_s),
                    "pred_range_km": float(r["pred_range_km"]),
                    "overrun": 1 if float(r["wall_ms"]) >= REALTIME_DEADLINE_MS else 0,
                    "in_steady": steady_flags[i],
                }
            )
    else:
        for i, r in enumerate(raw_win_rows):
            sustained_rows_export.append(
                {
                    "seq_idx": int(r["seq_idx"]),
                    "window_idx": int(r["window_idx"]),
                    "t_begin_ns": int(r["t_begin_ns"]),
                    "t_end_ns": int(r["t_end_ns"]),
                    "wall_ms": float(r["wall_ms"]),
                    "stage_a_ms": float(r["stage_a_ms"]),
                    "stage_b_ms": float(r["stage_b_ms"]),
                    "stage_c_ms": float(r["stage_c_ms"]),
                    "gap_ns": int(r["gap_ns"]),
                    "pred_range_km": float(r["pred_range_km"]),
                    "in_steady": steady_flags[i],
                    "wrap_flag": int(r["wrap_flag"]),
                }
            )

    workload_ina_csv = pw_dir / "telemetry" / "power_samples.csv"
    workload_ina_rows = _convert_collector_csv_to_schema_rows(
        workload_ina_csv,
        clock=clock,
        phase_label=power_mode_kind,
        sysfs_root=sysfs_root,
        strict_idle=audit_increment,
        require_ina=True,
    )

    # 4. Cooldown Phase (strictly honoring cooldown_min_s & >120s PAUSED_COOLDOWN)
    if clock.is_virtual:
        clock.advance_ns(1_000_000)
    ina_sensor = jr.discover_ina3221_sensors(sysfs_root)
    thermal_zones = jr.discover_thermal_zones(sysfs_root)
    target_tj = float(idle_tj_c) + float(cooldown_margin_c)
    t_cd0 = clock.monotonic()
    cooldown_rows: list[dict[str, Any]] = []
    cooldown_exceeded = False
    cd_idx = 0
    prev_cd_ns = 0
    while True:
        t_ns = clock.now_ns()
        if t_ns <= prev_cd_ns:
            t_ns = clock.tick_ns(1_000)
        prev_cd_ns = t_ns
        elapsed_cd = max(0.0, clock.monotonic() - t_cd0)
        tj_cur = jr.read_tj_c(thermal_zones)
        s_cur = jr.read_ina3221_sample(ina_sensor) if ina_sensor.get("found") else {"VDD_IN_w": None}
        vdd_cur = s_cur.get("VDD_IN_w")
        cooldown_rows.append(
            {
                "sample_idx": cd_idx,
                "t_mono_ns": int(t_ns),
                "t_wall_utc": clock.wall_utc(t_ns),
                "elapsed_s": round(elapsed_cd, 3),
                "tj_c": "" if tj_cur is None else round(float(tj_cur), 3),
                "idle_tj_c": round(float(idle_tj_c), 3),
                "margin_c": round(float(cooldown_margin_c), 3),
                "vdd_in_w": "" if vdd_cur is None else round(float(vdd_cur), 6),
            }
        )
        cd_idx += 1
        if elapsed_cd >= cooldown_min_s and (tj_cur is not None and tj_cur <= target_tj):
            break
        if elapsed_cd > cooldown_max_s:
            cooldown_exceeded = True
            break
        clock.sleep(1.0)
    cooldown_s = round(max(float(r["elapsed_s"]) for r in cooldown_rows), 3) if cooldown_rows else 0.0

    if cooldown_exceeded:
        ina_combined_raw = list(idle_pre_rows) + list(workload_ina_rows)
        for cr in cooldown_rows:
            ina_combined_raw.append(
                {
                    "sample_idx": 0,
                    "t_mono_ns": int(cr["t_mono_ns"]),
                    "t_wall_utc": cr["t_wall_utc"],
                    "vdd_in_w": cr["vdd_in_w"],
                    "vdd_cpu_gpu_cv_w": "",
                    "vdd_soc_w": "",
                    "tj_c": cr["tj_c"],
                    "gpu_freq_hz": "",
                    "fan_rpm": "",
                    "phase": "cooldown",
                }
            )
        ina_combined_raw.sort(key=lambda r: int(r["t_mono_ns"]))
        ina_export_cd: list[dict[str, Any]] = []
        prev_t_cd = 0
        for s_idx, r in enumerate(ina_combined_raw):
            t_ns = max(prev_t_cd, int(r["t_mono_ns"]))
            prev_t_cd = t_ns
            ina_export_cd.append({c: (s_idx if c == "sample_idx" else (t_ns if c == "t_mono_ns" else r[c])) for c in INA_TRACE_COLS})
        ina_bytes_cd = ea.render_csv_bytes(INA_TRACE_COLS, ina_export_cd)
        eff_cd = {
            "config_id": config_id,
            "backend": backend,
            "loader_variant": loader_variant,
            "power_mode_kind": power_mode_kind,
            "interval_ms": interval_ms,
            "phase_shift_ms": phase_shift_ms,
            "sandwich_idle_s": sandwich_idle_s,
            "sustained_s": sustained_s if not is_replay_1hz else None,
            "replay_s": replay_s if is_replay_1hz else None,
            "steady_last_s": steady_last_s,
            "cooldown_min_s": cooldown_min_s,
            "cooldown_max_s": cooldown_max_s,
            "cooldown_s_actual": cooldown_s,
            "cooldown_exceeded": True,
            "idle_pre_w": idle_pre_w,
            "idle_post_w": None,
            "total_windows": len(raw_win_rows),
            "worker_pid": pw_out.get("worker_pid"),
            "collector_pid": pw_out.get("collector_pid"),
            "virtual_clock": bool(clock.is_virtual),
        }
        artifacts_cd: dict[str, bytes] = {
            "ina_trace.csv": ina_bytes_cd,
            "cooldown.csv": ea.render_csv_bytes(COOLDOWN_COLS, cooldown_rows),
        }
        if is_replay_1hz and ("replay_1hz_windows.csv" in expected_outputs or not expected_outputs):
            artifacts_cd["replay_1hz_windows.csv"] = ea.render_csv_bytes(REPLAY_1HZ_WINDOW_COLS, replay_rows_export)
        if (not is_replay_1hz) and ("sustained_windows.csv" in expected_outputs or not expected_outputs):
            artifacts_cd["sustained_windows.csv"] = ea.render_csv_bytes(SUSTAINED_WINDOW_COLS, sustained_rows_export)
        if "idle_pre.csv" in expected_outputs or not expected_outputs:
            artifacts_cd["idle_pre.csv"] = ea.render_csv_bytes(
                IDLE_TELEMETRY_COLS, [{c: r[c] for c in IDLE_TELEMETRY_COLS} for r in idle_pre_rows]
            )
        return {
            "status": "PAUSED_COOLDOWN",
            "error_code": "E_COOLDOWN_EXCEEDED",
            "error": f"Cooldown exceeded {cooldown_max_s}s ({cooldown_s}s); target Tj <= {target_tj:.2f} C",
            "cooldown_s": cooldown_s,
            "cooldown_exceeded": True,
            "legal_skip_reason": None,
            "effective_parameters": eff_cd,
            "artifacts": artifacts_cd,
            "summary": {
                "power": {
                    "power_mode_kind": power_mode_kind,
                    "idle_pre_w": idle_pre_w,
                    "idle_post_w": None,
                    "cooldown_s": cooldown_s,
                    "cooldown_exceeded": True,
                }
            },
        }

    # 5. Post-idle baseline
    if clock.is_virtual:
        clock.advance_ns(1_000_000)
    idle_post_rows = _collect_telemetry_rows(
        raw_dir,
        "idle_post",
        duration_s=sandwich_idle_s,
        interval_ms=interval_ms,
        sysfs_root=sysfs_root,
        r2_id=r2_id,
        plan_id=plan_id,
        phase_label="idle_post",
        fixture_mode=fixture_mode,
        clock=clock,
        strict_idle=audit_increment,
        require_ina=True,
    )
    idle_post_w, t_post_ns, _ = _mean_vdd_in(idle_post_rows)
    if idle_post_w is None or t_post_ns is None or len(idle_post_rows) < 2:
        raise RuntimeError("E_MISSING_IDLE_BASELINE: failed to measure valid post-idle VDD_IN baseline")
    baseline_drift_w = float(idle_post_w) - float(idle_pre_w)

    # 6. Dual-formula trapezoid & legacy energy integration
    steady_window_rows = [r for r in (replay_rows_export if is_replay_1hz else sustained_rows_export) if int(r["in_steady"]) == 1]
    max_gap_ns = int(round(max((interval_ms / 1000.0) * 4.0, 0.5) * 1e9))
    energy = _recompute_power_trapezoid_and_legacy(
        workload_ina_rows,
        steady_window_rows,
        idle_pre_w=float(idle_pre_w),
        idle_post_w=float(idle_post_w),
        t_pre_ns=int(t_pre_ns),
        t_post_ns=int(t_post_ns),
        max_gap_ns=max_gap_ns,
        is_replay_1hz=is_replay_1hz,
    )

    audit = {}
    if audit_increment:
        audit["increment_audit"] = ea.measure_increment(
            idle_pre_rows, workload_ina_rows, idle_post_rows,
            replay_rows_export if is_replay_1hz else sustained_rows_export,
            task=task, mode=mode, interval_ms=interval_ms, phase_shift_ms=phase_shift_ms,
            is_replay_1hz=is_replay_1hz, drift_limit_w=cal["drift_limit_w"],
        )

    # Build ina_trace.csv:
    # When idle_pre.csv / idle_post.csv / cooldown.csv are NOT separate expected outputs (e.g. P3 confirm_power),
    # include phase-tagged idle_pre + workload + cooldown + idle_post rows inside ina_trace.csv so verification.artifacts
    # can independently recompute idle_pre_w, idle_post_w, baseline_drift_w, and cooldown_s from ina_trace.csv!
    include_all_phases_in_ina = ("idle_pre.csv" not in expected_outputs) or ("idle_post.csv" not in expected_outputs)
    ina_combined_raw: list[dict[str, Any]] = []
    if include_all_phases_in_ina:
        ina_combined_raw.extend(idle_pre_rows)
        ina_combined_raw.extend(workload_ina_rows)
        for cr in cooldown_rows:
            ina_combined_raw.append(
                {
                    "sample_idx": 0,
                    "t_mono_ns": int(cr["t_mono_ns"]),
                    "t_wall_utc": cr["t_wall_utc"],
                    "vdd_in_w": cr["vdd_in_w"],
                    "vdd_cpu_gpu_cv_w": "",
                    "vdd_soc_w": "",
                    "tj_c": cr["tj_c"],
                    "gpu_freq_hz": "",
                    "fan_rpm": "",
                    "phase": "cooldown",
                }
            )
        ina_combined_raw.extend(idle_post_rows)
    else:
        ina_combined_raw.extend(workload_ina_rows)

    ina_combined_raw.sort(key=lambda r: int(r["t_mono_ns"]))
    # Guarantee strictly non-decreasing sample_idx and monotonic t_mono_ns
    ina_export: list[dict[str, Any]] = []
    prev_t = 0
    for s_idx, r in enumerate(ina_combined_raw):
        t_ns = int(r["t_mono_ns"])
        if t_ns < prev_t:
            t_ns = prev_t
        prev_t = t_ns
        ina_export.append({c: (s_idx if c == "sample_idx" else (t_ns if c == "t_mono_ns" else r[c])) for c in INA_TRACE_COLS})

    ina_bytes = ea.render_csv_bytes(INA_TRACE_COLS, ina_export)
    ina_sha = sha256_bytes(ina_bytes)

    status = "PAUSED_COOLDOWN" if cooldown_exceeded else ("PASS" if pw_out.get("status") == "PASS" else "FAIL")
    effective_parameters = {
        "config_id": config_id,
        "backend": backend,
        "loader_variant": loader_variant,
        "power_mode_kind": power_mode_kind,
        "interval_ms": interval_ms,
        "phase_shift_ms": phase_shift_ms,
        "sandwich_idle_s": sandwich_idle_s,
        "sustained_s": sustained_s if not is_replay_1hz else None,
        "replay_s": replay_s if is_replay_1hz else None,
        "steady_last_s": steady_last_s,
        "cooldown_min_s": cooldown_min_s,
        "cooldown_max_s": cooldown_max_s,
        "cooldown_s_actual": cooldown_s,
        "cooldown_exceeded": cooldown_exceeded,
        "idle_pre_w": idle_pre_w,
        "idle_post_w": idle_post_w,
        "baseline_drift_w": baseline_drift_w,
        "total_windows": len(raw_win_rows),
        "steady_window_count": energy["steady_window_count"],
        "warmup_windows": warmup_windows,
        "warmup_min_seconds": warmup_min_s,
        "worker_pid": pw_out.get("worker_pid"),
        "collector_pid": pw_out.get("collector_pid"),
        "engine_path": eng_p,
        "engine_sha256": eng_sha,
        "virtual_clock": bool(clock.is_virtual),
    }

    artifacts: dict[str, bytes] = {"ina_trace.csv": ina_bytes}
    if is_replay_1hz and ("replay_1hz_windows.csv" in expected_outputs or not expected_outputs):
        artifacts["replay_1hz_windows.csv"] = ea.render_csv_bytes(REPLAY_1HZ_WINDOW_COLS, replay_rows_export)
    if (not is_replay_1hz) and ("sustained_windows.csv" in expected_outputs or not expected_outputs):
        artifacts["sustained_windows.csv"] = ea.render_csv_bytes(SUSTAINED_WINDOW_COLS, sustained_rows_export)
    if "idle_pre.csv" in expected_outputs or not expected_outputs:
        artifacts["idle_pre.csv"] = ea.render_csv_bytes(
            IDLE_TELEMETRY_COLS, [{c: r[c] for c in IDLE_TELEMETRY_COLS} for r in idle_pre_rows]
        )
    if "idle_post.csv" in expected_outputs or not expected_outputs:
        artifacts["idle_post.csv"] = ea.render_csv_bytes(
            IDLE_TELEMETRY_COLS, [{c: r[c] for c in IDLE_TELEMETRY_COLS} for r in idle_post_rows]
        )
    if "cooldown.csv" in expected_outputs or not expected_outputs or cooldown_exceeded:
        artifacts["cooldown.csv"] = ea.render_csv_bytes(COOLDOWN_COLS, cooldown_rows)

    power_summary_doc = {
        **_common_json_envelope(
            schema="topic11-pilot-power-v1",
            task=task,
            mode=mode,
            execution_env=exec_env,
            r2_id=r2_id,
            plan_id=plan_id,
            effective_parameters=effective_parameters,
            status=status,
        ),
        "power_mode_kind": power_mode_kind,
        "interval_ms": interval_ms,
        "phase_shift_ms": phase_shift_ms,
        "idle_pre_w": idle_pre_w,
        "idle_post_w": idle_post_w,
        "baseline_drift_w": baseline_drift_w,
        "mean_steady_power_w": energy["mean_steady_power_w"],
        "energy_basis": energy["energy_basis"],
        "legacy_energy_mj_per_win": energy["legacy_energy_mj_per_win"],
        "trapezoid_energy_mj_per_win": energy["trapezoid_energy_mj_per_win"],
        "legacy_total_mj_per_window": energy["legacy_total_mj_per_window"],
        "total_mj_per_window": energy["total_mj_per_window"],
        "legacy_increment_mj_per_window": energy["legacy_increment_mj_per_window"],
        "increment_mj_per_window": energy["increment_mj_per_window"],
        "steady_window_count": energy["steady_window_count"],
        "cooldown_s": cooldown_s,
        "cooldown_exceeded": cooldown_exceeded,
        "legal_skip_reason": None,
        "ina_trace_sha256": ina_sha,
        "window_power_integration": energy["window_power_integration"],
        "periodic_power_integration": energy["periodic_power_integration"],
    }
    for jname in ("confirm_power.json", "confirm_r2_power.json"):
        if jname in expected_outputs:
            artifacts[jname] = ea.render_json_bytes(power_summary_doc)

    return {
        "status": status,
        "error_code": "E_COOLDOWN_EXCEEDED" if cooldown_exceeded else (None if status == "PASS" else "E_POWER_INTERVAL_FAILED"),
        "error": f"Cooldown exceeded {cooldown_max_s}s ({cooldown_s}s)" if cooldown_exceeded else None,
        "cooldown_s": cooldown_s,
        "cooldown_exceeded": cooldown_exceeded,
        "legal_skip_reason": None,
        "effective_parameters": effective_parameters,
        "artifacts": artifacts,
        "summary": {
            "power": {
                **audit,
                "power_mode_kind": power_mode_kind,
                "idle_pre_w": idle_pre_w,
                "idle_post_w": idle_post_w,
                "baseline_drift_w": baseline_drift_w,
                "energy_basis": "total",
                "legacy_energy_mj_per_win": energy["legacy_energy_mj_per_win"],
                "trapezoid_energy_mj_per_win": energy["trapezoid_energy_mj_per_win"],
                "legacy_total_mj_per_window": energy["legacy_total_mj_per_window"],
                "total_mj_per_window": energy["total_mj_per_window"],
                "legacy_increment_mj_per_window": energy["legacy_increment_mj_per_window"],
                "increment_mj_per_window": energy["increment_mj_per_window"],
                "steady_window_count": energy["steady_window_count"],
                "cooldown_s": cooldown_s,
                "cooldown_exceeded": cooldown_exceeded,
            },
        },
    }


# ---------------------------------------------------------------------------
# Executor 9: memory_startup
# ---------------------------------------------------------------------------


def _slim_numerical_comparison(
    child_req: Mapping[str, Any], raw_dir: Path, backend: str, timeout_s: int,
) -> dict[str, Any]:
    """Compare clean processes outside the measured launch, retaining both raw sequences."""
    indices = [*range(WINDOW_COUNT), 0]
    traces: dict[str, list[float]] = {}
    for loader in ("legacy_checkpoint", "slim_deploy"):
        out = raw_dir / f"equivalence_{loader}"
        inputs = {k: child_req[k] for k in ("kind", "config_id", "r2_id", "plan_id", "backend",
                                            "bundle_dir", "config_row", "execution_env")}
        if loader == "slim_deploy":
            inputs["slim_payload_path"] = child_req["slim_payload_path"]
        reply = _run_isolated_latency_worker(
            dict(inputs, attempt_dir=str(out), warmup_n=0, warmup_min_s=0.0, observer="off",
                 loader_variant=loader, fixture_mode=False, window_indices=indices),
            backend=backend, timeout_s=timeout_s,
        )
        rows = _timing_csv_to_schema_rows(out / "per_window.csv")
        if (reply.get("status") != "PASS" or reply.get("loader_variant") != loader
                or [r["window_idx"] for r in rows] != indices or not rows[-1]["wrap_flag"]):
            raise RuntimeError(f"E_SLIM_COMPARISON: {loader} failed to record 700 windows plus wrap")
        values = [float(r["pred_range_km"]) for r in rows]
        if not all(map(math.isfinite, values)):
            raise RuntimeError(f"E_SLIM_COMPARISON: {loader} non-finite prediction")
        traces[loader] = values
    legacy, slim = traces["legacy_checkpoint"], traces["slim_deploy"]
    wrap_ok = all(abs(x[-1] - x[0]) <= 1e-5 for x in (legacy, slim))
    report = dl.verify_numerical_equivalence(legacy[:-1], slim[:-1], wraparound_checked=wrap_ok)
    return {"checked": True, "legacy_km": legacy, "slim_km": slim, "report": report,
            "status": "PASS" if report["PASS"] else "FAIL"}


def _mem_available_policy(req: Mapping[str, Any]) -> str | None:
    """Take the recovery policy only from the formal Plan B used by V5 and I-01."""
    if (bm.selected(req) and req.get("execution_env") == "formal"
            and req["plan"].get("kind") == "formal" and req.get("step") in (None, "V5")):
        return req["plan"].get("mem_available_policy")
    return None


def execute_memory_startup(
    req: Mapping[str, Any],
    *,
    work_dir: Path,
    task_dir: Path,
    raw_dir: Path,
    task: Mapping[str, Any],
    r2_id: str,
    plan_id: str,
    mode: str,
    fixture_mode: bool,
    clock: RealExecutionClock | VirtualExecutionClock,
    swap_calibration: bool = False,
) -> dict[str, Any]:
    jr = _jr()
    cal = dict(task.get("calibration_parameters") or {})
    tel = dict(task.get("telemetry_policy") or {})
    warm = dict(task.get("warmup_policy") or {})
    win = dict(task.get("window_indices") or {})
    expected_outputs = [Path(str(x)).name for x in (task.get("expected_outputs") or ())]

    config_id = str(task.get("config_id") or "cpk_Q3_sparse")
    backend = str(task.get("backend") or "cpu4")
    loader_variant = _resolve_loader_variant(task, req)
    start_idx = int(win.get("start", 0))
    count = int(win.get("count", 50))
    warmup_windows = int(warm.get("windows", 10))
    warmup_min_s = float(warm.get("min_seconds", 2.0))
    interval_ms = float(tel.get("interval_ms") or cal.get("sample_interval_ms") or 20.0)
    steady_observe_s = float(cal.get("steady_observe_s", 10.0))
    post_exit_recheck = bool(
        task.get("post_exit_recheck")
        or cal.get("post_exit_recovery_check")
        or str(config_id).startswith("bartlett_")
        or ("post_exit_recovery.json" in expected_outputs)
    )
    formal = req.get("execution_env") == "formal"
    # Only the standalone calibration caller can opt in. Never take this
    # setting from the pilot task, its calibration_parameters or a wire request.
    if type(swap_calibration) is not bool or (swap_calibration and (
        formal or mode != "15W" or config_id != "cpk_Q3_sparse"
        or backend not in ("cpu4", "gpu_static", "trt_accel")
    )):
        raise ValueError("E_SWAP_CALIBRATION_SCOPE: invalid calibration configuration")
    if formal and (fixture_mode or clock.is_virtual):
        raise ValueError("E_FORMAL_ADAPTER: memory cannot run formal with simulated inputs")
    if bm.selected(req):
        bm.check_task(task)
        bm.require(not (fixture_mode or clock.is_virtual or any(req.get(name) is not None for name in
                   ("pre_baseline", "post_baseline", "sysfs_root", "proc_root", "config_row", "_clock"))),
                   "synthetic execution")
    exec_env = "formal" if formal else ("simulation" if fixture_mode else "pilot")
    kind = "verification" if bm.selected(req) and req.get("step") == "V5" else ("run" if formal else "pilot")

    sysfs_root = _resolve_sysfs_root(req, raw_dir, mode=mode, fixture_mode=fixture_mode)
    if req.get("proc_root"):
        proc_root = Path(str(req["proc_root"])).resolve()
    elif Path("/proc").is_dir():
        proc_root = Path("/proc")
    elif fixture_mode:
        proc_root = raw_dir / ".fixture_proc"
        # Ensure meminfo exists for pre-baseline in fixture mode
        proc_root.mkdir(parents=True, exist_ok=True)
        if not (proc_root / "meminfo").is_file():
            jr._create_synthetic_proc_root(proc_root, os.getpid(), start_ticks=4242, rss_kib=65536)
    else:
        raise FileNotFoundError("E_PROC_UNREADABLE: /proc not available and no proc_root supplied")

    bdir: Path | None = None
    row: dict[str, Any] | None = None
    eng_p: str | None = None
    eng_sha: str | None = None
    slim_p: Path | None = None
    if not fixture_mode:
        bdir = jr._require_valid_bundle_dir(req)
        row = jr._resolve_config_row(req, bdir, config_id)
        if backend.startswith("trt_") or loader_variant == "trt_host":
            eng_p, eng_sha = jr._resolve_trt_engine(req, task, config_id, backend, bundle_dir=bdir, work_dir=work_dir)
        if loader_variant == "slim_deploy":
            slim_p = _resolve_slim_payload_path(req, task, bdir, config_id)
            if slim_p is None:
                raise FileNotFoundError(
                    f"E_MISSING_SLIM_PAYLOAD: loader='slim_deploy' requires slim_payload_path for {config_id}; "
                    "refusing silent fallback to legacy_checkpoint"
                )
    else:
        if req.get("slim_payload_path"):
            slim_p = Path(str(req["slim_payload_path"])).resolve()

    followup = None
    schedule = cal.get("recovery_followup_s")
    if schedule is not None:
        from scripts.remote_workflow.jetson_pack.measurement import recovery_trace
        if formal or not ea.is_bartlett_pilot(task) or schedule != list(recovery_trace.SCHEDULE):
            raise ValueError("E_RECOVERY_SCHEDULE: expected the bounded Bartlett Pilot schedule")
        before = recovery_trace.snapshot(proc_root, -1)
        ep.write_once_json(raw_dir / "system_before.json", before)

    # Pre-baseline measured in PARENT strictly BEFORE spawning child!
    pre_baseline: dict[str, Any] | None = None
    if post_exit_recheck:
        if isinstance(req.get("pre_baseline"), Mapping):
            pre_baseline = dict(req["pre_baseline"])
        else:
            pre_baseline = jr._read_system_recovery_baseline(proc_root=proc_root, sysfs_root=sysfs_root)
        if bm.selected(req):
            bm.require(pre_baseline is not None, "missing recovery baseline")
            pre_baseline.update(mp.system_swap_snapshot())

    tag = mp.EvidenceTag(kind=kind, r2_id=r2_id, plan_id=plan_id, host=platform.node() or "jetson")
    hide_gpu = backend in ("cpu1", "cpu4", "cpu_fp32")
    cpu_threads = 4 if backend == "cpu4" else 1
    launch_ns = clock.now_ns()

    child_req: dict[str, Any] = {
        "kind": kind,
        "r2_id": r2_id,
        "plan_id": plan_id,
        "mode": mode,
        "round": int(task.get("round") or 1),
        "backend": backend,
        "config_id": config_id,
        "loader_variant": loader_variant,
        "empty_shell": False,
        "branch": (req.get("plan") or {}).get("branch"),
        "p3_v25": ea.is_p3_v25(task) and not fixture_mode,
        "post_exit_recheck": False,  # PARENT measures post-exit recovery strictly AFTER child.wait()!
        "window_start": start_idx,
        "window_count": count,
        "warmup_n": warmup_windows,
        "warmup_min_s": warmup_min_s,
        "steady_observe_s": steady_observe_s,
        "fixture_mode": fixture_mode,
        "virtual_clock": bool(clock.is_virtual),
        "execution_env": exec_env,
    }
    if bdir is not None:
        child_req["bundle_dir"] = str(bdir)
    if row is not None:
        child_req["config_row"] = row
    if eng_p is not None:
        child_req["engine_path"] = eng_p
        child_req["engine_sha256"] = eng_sha
    if slim_p is not None:
        child_req["slim_payload_path"] = str(slim_p)

    child_pid, child_rc, start_ticks, child_out, rss_rows, events = _run_parent_monitored_child(
        "_worker-memory-startup",
        child_req,
        raw_dir=raw_dir,
        interval_ms=interval_ms,
        proc_root=proc_root,
        sysfs_root=sysfs_root,
        tag=tag,
        fixture_mode=fixture_mode,
        hide_gpu=hide_gpu,
        cpu_threads=cpu_threads,
        timeout_s=float(task.get("max_seconds") or 240.0),
    )

    # STRICTLY AFTER child.wait() has returned: perform Bartlett / post-exit recovery check in PARENT!
    recovery_doc: dict[str, Any] | None = None
    recovery_paused = False
    if post_exit_recheck:
        post_baseline: dict[str, Any] | None = None
        if isinstance(req.get("post_baseline"), Mapping):
            post_baseline = dict(req["post_baseline"])
        else:
            post_baseline = jr._read_system_recovery_baseline(proc_root=proc_root, sysfs_root=sysfs_root)
        if bm.selected(req) and post_baseline is not None:
            post_baseline.update(mp.system_swap_snapshot())
        if pre_baseline is None or post_baseline is None:
            rec_res: dict[str, Any] = {
                "recovered": False,
                "pause_next_round": True,
                "error_code": "E_MISSING_POST_EXIT_BASELINE",
                "failure_codes": ["E_MISSING_POST_EXIT_BASELINE"],
                "reasons": ["Missing real /proc/meminfo or thermal zone baseline for post-exit recovery"],
            }
            recovery_paused = True
        else:
            rec_res = mp.check_post_exit_recovery(
                pre_baseline, post_baseline,
                bartlett_pilot=not formal and ea.is_bartlett_pilot(task),
                mem_available_policy=_mem_available_policy(req),
            )
            recovery_paused = rec_res["pause_next_round"]
        recovery_doc = {
            "measured_after_child_exit": True,
            "child_pid": child_pid,
            "child_exit_code": child_rc,
            "pre_baseline": pre_baseline,
            "post_baseline": post_baseline,
            "recovered": bool(rec_res.get("recovered", False)),
            "pause_next_round": bool(rec_res.get("pause_next_round", not rec_res.get("recovered", False))),
            "reasons": list(rec_res.get("reasons") or []),
            "details": rec_res,
        }
        if bm.selected(req):
            ep.write_once_json(raw_dir / "recovery_observation.json", recovery_doc)
            bm.require(post_baseline is not None and pre_baseline["oom_kill"] == post_baseline["oom_kill"],
                       "OOM or missing post-exit observation")
        if not formal and ea.is_bartlett_pilot(task):
            # A later trace failure must not discard either recovery snapshot.
            ep.write_once_json(raw_dir / "recovery_observation.json", recovery_doc)
            if schedule is not None and not recovery_paused and child_rc == 0:
                def preserve(row):
                    ep.write_once_json(raw_dir / f"system_after_{row['offset_s']:03d}.json", row)
                followup = recovery_trace.followup(proc_root, before, clock, preserve)

    if bm.selected(req):
        bm.check_capture(child_out, rss_rows, events, child_pid, start_ticks, backend)
        if not formal:
            shell = "02" if backend == "cpu1" else "03"
            control = task_dir.parent / f"15W__P0__plan_b_v01__{shell}" / "memory_startup_row.json"
            bm.match_control(child_out["precision_info"], json.loads(control.read_bytes()), task)
    analysis, swap_policy = _analyze_parent_capture(
        raw_dir, rss_rows, events, interval_ms=interval_ms, child_pid=child_pid, start_ticks=start_ticks,
        fixture_mode=fixture_mode, swap_calibration=swap_calibration,
    )
    if bm.selected(req):
        times = {e["phase"]: e["t_mono_ns"] for e in events}
        analysis["active_coverage"] = mp.coverage_counts(rss_rows, times["steady_start"], times["x_active_end"])
        analysis["waiting_coverage"] = mp.coverage_counts(rss_rows, times["x_active_end"], times["pre_exit"])
    rss_export = _format_rss_trace_rows(rss_rows, start_ticks=start_ticks, phase_events=events)
    rss_bytes = ea.render_csv_bytes(RSS_TRACE_EXPORT_COLS, rss_export)
    phase_bytes = ea.render_jsonl_bytes(events)
    rss_sha = sha256_bytes(rss_bytes)
    phase_sha = sha256_bytes(phase_bytes)

    device_fields = {key: (child_out.get("device_fields") or {}).get(key) for key in
                     ("torch_cuda_allocated", "torch_cuda_reserved", "torch_cuda_allocated_peak",
                      "torch_cuda_reserved_peak", "device_free", "trt_context_requested")}

    predictions = list(child_out.get("predictions") or [])
    if len(predictions) != count:
        raise RuntimeError(f"E_MEMORY_PREDICTION_COUNT: measured {len(predictions)} of {count}")
    for i, pred in enumerate(predictions):
        if (pred["seq_idx"], pred["window_idx"], pred["config_id"], pred["backend"], pred["loader_variant"]) != (
            i, (start_idx + i) % WINDOW_COUNT, config_id, backend, loader_variant
        ):
            raise RuntimeError(f"E_MEMORY_PREDICTION_IDENTITY: prediction {i} does not match measured task")
    pred_ok = all(int(p["is_finite"]) == 1 and math.isfinite(float(p["pred_range_km"])) for p in predictions)
    pred_ok = pred_ok and child_out.get("prediction_ok") is True

    row_rec = mp.memory_startup_row(
        tag=tag,
        power_mode=mode,
        round_index=int(task.get("round") or 1),
        backend=backend,
        config_id=config_id,
        pid=child_pid,
        start_ticks=start_ticks,
        exit_code=child_rc,
        analysis=analysis,
        phase_events=events,
        row_type="asset",
        variant=str(task.get("variant") or "fresh_single_backend"),
        loader_variant=loader_variant,
        launch_t_mono_ns=launch_ns,
        payload_file_bytes=child_out.get("payload_bytes"),
        device_fields=device_fields,
        ru_maxrss_crosscheck_bytes=child_out.get("ru_maxrss_bytes"),
        prediction_ok=pred_ok,
        rss_trace_sha256=rss_sha,
        phase_events_sha256=phase_sha,
    )

    hwms = [int(r["vm_hwm_bytes"]) for r in rss_export if str(r.get("vm_hwm_bytes", "")).strip() != ""]
    vm_hwm_bytes = max(hwms) if hwms else analysis.get("vmhwm_final_bytes")
    steady_med = analysis["steady_state"]["rss_median_bytes"]
    if steady_med is None:
        raise RuntimeError("E_MEMORY_TRACE: missing complete steady observations")

    phases_seen = {str(e.get("phase")) for e in events}
    phases_ok = all(ph in phases_seen for ph in ea.REQUIRED_MEMORY_PHASES)
    child_ok = child_rc == 0 and child_out.get("status") == "PASS" and pred_ok and phases_ok

    if recovery_paused and recovery_doc is not None and recovery_doc.get("details", {}).get("error_code") == "E_MISSING_POST_EXIT_BASELINE":
        status = "FAIL"
    elif recovery_paused:
        status = "PAUSED_RECOVERY"
    elif child_ok and len(rss_export) > 0:
        status = "PASS"
    else:
        status = "FAIL"

    effective_parameters = {
        "config_id": config_id,
        "backend": backend,
        "loader_variant": loader_variant,
        "window_start": start_idx,
        "window_count": count,
        "warmup_windows": warmup_windows,
        "warmup_min_seconds": warmup_min_s,
        "sample_interval_ms": interval_ms,
        "steady_observe_s": steady_observe_s,
        "post_exit_recheck": post_exit_recheck,
        "child_pid": child_pid,
        "child_exit_code": child_rc,
        "start_ticks": start_ticks,
        "n_rows": len(rss_export),
        "engine_path": eng_p,
        **({"kind": kind, "launch_ns": launch_ns} if bm.selected(req) else {}),
        "engine_sha256": eng_sha,
        "slim_payload_path": str(slim_p) if slim_p is not None else None,
        "virtual_clock": bool(clock.is_virtual),
        **(swap_policy if swap_calibration else {}),
    }

    ms_row_doc = {
        **_common_json_envelope(
            schema="topic11-pilot-memory-startup-row-v1",
            task=task,
            mode=mode,
            execution_env=exec_env,
            r2_id=r2_id,
            plan_id=plan_id,
            effective_parameters=effective_parameters,
            status=status,
        ),
        "pid": child_pid,
        "start_ticks": start_ticks,
        "backend": backend,
        "config_id": config_id,
        "loader_variant": loader_variant,
        "n_rows": len(rss_export),
        "vm_hwm_bytes": vm_hwm_bytes,
        "steady_rss_median_bytes": steady_med,
        "precision_info": child_out.get("precision_info"),
        "payload_bytes": child_out.get("payload_bytes"),
        "device_fields": device_fields,
        "phase_durations_ms": mp.phase_durations_ms(events),
        "prediction_ok": pred_ok,
        "rss_trace_sha256": rss_sha,
        "phase_events_sha256": phase_sha,
        **({"recovery_trace": followup} if followup is not None else {}),
        "memory_startup_row": row_rec,
        "trace_analysis": analysis,
    }

    artifacts: dict[str, bytes] = {
        "rss_trace.csv": rss_bytes,
        "memory_startup_row.json": ea.render_json_bytes(ms_row_doc),
    }
    if "phase_events.jsonl" in expected_outputs or not expected_outputs:
        artifacts["phase_events.jsonl"] = phase_bytes
    if "prediction_check.csv" in expected_outputs or not expected_outputs:
        artifacts["prediction_check.csv"] = ea.render_csv_bytes(PREDICTION_CHECK_COLS, predictions)
    if bm.selected(req) and formal:
        v_root = jr._result_dir(work_dir, "verification", req["verification_id"])
        raw_predictions = list(csv.DictReader(io.StringIO(artifacts["prediction_check.csv"].decode())))
        ms_row_doc["v4_prediction_sha256"] = bm.verify_predictions(req, v_root, task, ms_row_doc, raw_predictions)
        artifacts["memory_startup_row.json"] = ea.render_json_bytes(ms_row_doc)
    if recovery_doc is not None and ("post_exit_recovery.json" in expected_outputs or recovery_paused):
        rec_full = {
            **_common_json_envelope(
                schema="topic11-pilot-post-exit-recovery-v1",
                task=task,
                mode=mode,
                execution_env=exec_env,
                r2_id=r2_id,
                plan_id=plan_id,
                effective_parameters=effective_parameters,
                status=status,
            ),
            **recovery_doc,
        }
        artifacts["post_exit_recovery.json"] = ea.render_json_bytes(rec_full)

    if "slim_manifest_check.json" in expected_outputs or (loader_variant == "slim_deploy" and not formal):
        loader_eq = child_out.get("loader_equivalence")
        if not loader_eq or loader_eq.get("PASS") is not True:
            raise RuntimeError("E_SLIM_MANIFEST: missing or failed loader verification")
        slim_sha = sha256_file(slim_p) if (slim_p is not None and slim_p.is_file()) else ep.canonical_sha256({"fixture_slim": config_id})
        src_ckpt_sha = (
            sha256_file(bdir / row["artifact_relpath"])
            if (bdir is not None and row is not None and (bdir / row["artifact_relpath"]).is_file())
            else ep.canonical_sha256({"fixture_source": config_id})
        )
        comparison = {"checked": False, "status": "SIMULATION" if fixture_mode else "NOT_RUN"}
        if not fixture_mode:
            if (loader_eq.get("source_checkpoint_sha256") != src_ckpt_sha
                    or loader_eq.get("slim_payload_sha256") != slim_sha):
                raise RuntimeError("E_SLIM_MANIFEST: source or payload identity mismatch")
            if status == "PASS":
                comparison = _slim_numerical_comparison(child_req, raw_dir, backend, int(task["max_seconds"]))
                if comparison["status"] != "PASS":
                    status = "FAIL"
        slim_doc = {
            **_common_json_envelope(
                schema="topic11-pilot-slim-manifest-check-v1",
                task=task,
                mode=mode,
                execution_env=exec_env,
                r2_id=r2_id,
                plan_id=plan_id,
                effective_parameters=effective_parameters,
                status="PASS" if loader_eq.get("PASS", True) else "FAIL",
            ),
            "loader_variant": "slim_deploy",
            "slim_payload_path": str(slim_p) if slim_p is not None else "fixture://slim_deploy",
            "slim_payload_sha256": slim_sha,
            "source_checkpoint_sha256": src_ckpt_sha,
            "manifest_comparison": "PASS" if loader_eq.get("PASS", True) else "FAIL",
            "manifest_detail": loader_eq,
            "numerical_equivalence": comparison,
        }
        if "slim_manifest_check.json" in expected_outputs:
            artifacts["slim_manifest_check.json"] = ea.render_json_bytes(slim_doc)

    return {
        "status": status,
        "error_code": (
            "E_POST_EXIT_RECOVERY_FAILED"
            if recovery_paused
            else (None if status == "PASS" else str(child_out.get("error_code") or "E_MEMORY_STARTUP_FAILED"))
        ),
        "error": (
            "; ".join(recovery_doc["reasons"]) if (recovery_paused and recovery_doc) else (None if status == "PASS" else str(child_out.get("error") or "memory_startup failed"))
        ),
        "post_exit_recovery": recovery_doc,
        "effective_parameters": effective_parameters,
        "artifacts": artifacts,
        "summary": {
            "pid": child_pid,
            "n_rows": len(rss_export),
            "vm_hwm_bytes": vm_hwm_bytes,
            "steady_rss_median_bytes": steady_med,
            "prediction_ok": pred_ok,
            "post_exit_recovery": recovery_doc,
        },
    }


# ---------------------------------------------------------------------------
# Executor 10: timing_resolution
# ---------------------------------------------------------------------------


def execute_timing_resolution(
    req: Mapping[str, Any],
    *,
    work_dir: Path,
    task_dir: Path,
    raw_dir: Path,
    task: Mapping[str, Any],
    r2_id: str,
    plan_id: str,
    mode: str,
    fixture_mode: bool,
    clock: RealExecutionClock | VirtualExecutionClock,
) -> dict[str, Any]:
    jr = _jr()
    cal = dict(task.get("calibration_parameters") or {})
    warm = dict(task.get("warmup_policy") or {})
    win = dict(task.get("window_indices") or {})
    expected_outputs = [Path(str(x)).name for x in (task.get("expected_outputs") or ())]

    config_id = str(task.get("config_id") or "cpk_Q3_full")
    backend = str(task.get("backend") or "cpu1")
    loader_variant = _resolve_loader_variant(task, req)
    start_idx = int(win.get("start", 0))
    warmup_windows = int(warm.get("windows", 16))
    warmup_min_s = float(warm.get("min_seconds", 1.0))
    block_sizes = [int(b) for b in (cal.get("block_sizes") or [16, 32, 64])]
    repeats = int(cal.get("repeats", 5))
    gate_for_a3 = bool(cal.get("gate_for_a3_retrieval", True))
    exec_env = "simulation" if fixture_mode else "pilot"

    tr_req: dict[str, Any] = {
        "out_dir": str(raw_dir / "timing_res_worker"),
        "config_id": config_id,
        "backend": backend,
        "loader_variant": loader_variant,
        "window_start": start_idx,
        "query_count": int(win.get("count", max(block_sizes))),
        "warmup_n": warmup_windows,
        "warmup_min_s": warmup_min_s,
        "block_sizes": block_sizes,
        "repeats": repeats,
        "fixture_mode": fixture_mode,
        "virtual_clock": bool(clock.is_virtual),
        "execution_env": exec_env,
    }
    if not fixture_mode:
        bdir = jr._require_valid_bundle_dir(req)
        tr_req["bundle_dir"] = str(bdir)
        tr_req["config_row"] = jr._resolve_config_row(req, bdir, config_id)
        if backend.startswith("trt_") or loader_variant == "trt_host":
            eng_p, eng_sha = jr._resolve_trt_engine(req, task, config_id, backend, bundle_dir=bdir, work_dir=work_dir)
            tr_req["engine_path"] = eng_p
            tr_req["engine_sha256"] = eng_sha

    tr_out = jr._run_isolated_worker(
        "_worker-timing-resolution",
        tr_req,
        cpu_threads=4 if backend == "cpu4" else 1,
        hide_gpu=backend in ("cpu1", "cpu4", "cpu_fp32"),
        timeout_s=int(task.get("max_seconds") or 180),
    )

    results_by_bs = dict(tr_out.get("results_by_block_size") or {})
    bounds = [float(v["bound_ms"]) for v in results_by_bs.values() if isinstance(v, Mapping) and v.get("bound_ms") is not None]
    best_bs = min(results_by_bs.items(), key=lambda kv: float(kv[1]["bound_ms"]))[0] if results_by_bs else None
    a3_decision = {
        "gate_for_a3_retrieval": gate_for_a3,
        "auto_launch_a3": False,
        "min_bound_ms": min(bounds) if bounds else None,
        "max_bound_ms": max(bounds) if bounds else None,
        "recommended_block_size": int(best_bs) if best_bs is not None else None,
        "decision": "PROBE_ONLY_COMPLETE" if bounds else "PROBE_FAILED",
    }

    effective_parameters = {
        "config_id": config_id,
        "backend": backend,
        "loader_variant": loader_variant,
        "window_start": start_idx,
        "warmup_windows": warmup_windows,
        "warmup_min_seconds": warmup_min_s,
        "block_sizes": block_sizes,
        "repeats": repeats,
        "worker_pid": tr_out.get("worker_pid"),
        "query_count": tr_req["query_count"],
        "query_sha256": tr_out.get("query_sha256"),
        "virtual_clock": bool(clock.is_virtual),
    }
    status = "PASS" if (tr_out.get("status") == "PASS" and len(results_by_bs) == len(block_sizes)) else "FAIL"
    probe_doc = {
        **_common_json_envelope(
            schema="topic11-pilot-timing-resolution-v1",
            task=task,
            mode=mode,
            execution_env=exec_env,
            r2_id=r2_id,
            plan_id=plan_id,
            effective_parameters=effective_parameters,
            status=status,
        ),
        "config_id": config_id,
        "backend": backend,
        "block_sizes": block_sizes,
        "repeats": repeats,
        "query_count": tr_req["query_count"],
        "query_sha256": tr_out.get("query_sha256"),
        "results_by_block_size": results_by_bs,
        **{key: tr_out[key] for key in ("worker_pid", "start_ticks", "warmup_executed", "warmup_span_ns",
                                        "precision_info", "timer", "synchronize_cuda")},
        "a3_gate_decision": a3_decision,
    }
    json_name = next((o for o in expected_outputs if o.endswith(".json")), "timing_resolution_probe.json")
    return {
        "status": status,
        "error_code": None if status == "PASS" else "E_TIMING_RESOLUTION_FAILED",
        "error": None if status == "PASS" else str(tr_out.get("error") or "timing resolution probe failed"),
        "effective_parameters": effective_parameters,
        "artifacts": {json_name: ea.render_json_bytes(probe_doc)},
        "summary": {
            "block_sizes": block_sizes,
            "repeats": repeats,
            "a3_gate_decision": a3_decision,
        },
    }


# ---------------------------------------------------------------------------
# Legacy compatibility: baseline_drift
# ---------------------------------------------------------------------------


def execute_baseline_drift(
    req: Mapping[str, Any],
    *,
    work_dir: Path,
    task_dir: Path,
    raw_dir: Path,
    task: Mapping[str, Any],
    r2_id: str,
    plan_id: str,
    mode: str,
    fixture_mode: bool,
    clock: RealExecutionClock | VirtualExecutionClock,
) -> dict[str, Any]:
    jr = _jr()
    cal = dict(task.get("calibration_parameters") or {})
    tel = dict(task.get("telemetry_policy") or {})
    expected_outputs = [Path(str(x)).name for x in (task.get("expected_outputs") or ())]
    sample_s = float(cal.get("sandwich_idle_s", req.get("baseline_sample_s", 1.0 if fixture_mode else 5.0)))
    interval_ms = float(tel.get("interval_ms") or float(req.get("telemetry_interval_s", 0.1)) * 1000.0)
    exec_env = "simulation" if fixture_mode else "pilot"

    sysfs_root = _resolve_sysfs_root(req, raw_dir, mode=mode, fixture_mode=fixture_mode)
    if not fixture_mode and not jr.discover_ina3221_sensors(sysfs_root).get("found"):
        raise FileNotFoundError(
            f"E_MISSING_SYSFS: INA3221 sensors not found under {sysfs_root}; refusing fabricated baseline_drift"
        )
    pre_rows = _collect_telemetry_rows(
        raw_dir,
        "drift_pre",
        duration_s=sample_s,
        interval_ms=interval_ms,
        sysfs_root=sysfs_root,
        r2_id=r2_id,
        plan_id=plan_id,
        phase_label="idle_pre",
        fixture_mode=fixture_mode,
        clock=clock,
        require_ina=True,
    )
    post_rows = _collect_telemetry_rows(
        raw_dir,
        "drift_post",
        duration_s=sample_s,
        interval_ms=interval_ms,
        sysfs_root=sysfs_root,
        r2_id=r2_id,
        plan_id=plan_id,
        phase_label="idle_post",
        fixture_mode=fixture_mode,
        clock=clock,
        require_ina=True,
    )
    pre_w, t_pre_ns, _ = _mean_vdd_in(pre_rows)
    post_w, t_post_ns, _ = _mean_vdd_in(post_rows)
    if pre_w is None or post_w is None or t_pre_ns is None or t_post_ns is None:
        raise RuntimeError("E_MISSING_SYSFS: empty INA3221 readings in baseline_drift")
    idle = tc.IdleBaseline(method="linear", pre_w=pre_w, post_w=post_w, t_pre_ns=t_pre_ns, t_post_ns=t_post_ns)
    effective_parameters = {
        "sample_s": sample_s,
        "interval_ms": interval_ms,
        "pre_n_samples": len(pre_rows),
        "post_n_samples": len(post_rows),
        "virtual_clock": bool(clock.is_virtual),
    }
    doc = {
        **_common_json_envelope(
            schema="topic11-pilot-baseline-drift-v1",
            task=task,
            mode=mode,
            execution_env=exec_env,
            r2_id=r2_id,
            plan_id=plan_id,
            effective_parameters=effective_parameters,
            status="PASS",
        ),
        "pre_w": idle.pre_w,
        "post_w": idle.post_w,
        "t_pre_ns": t_pre_ns,
        "t_post_ns": t_post_ns,
        "drift_w": idle.drift_w(),
    }
    json_name = next((o for o in expected_outputs if o.endswith(".json")), "baseline_drift.json")
    return {
        "status": "PASS",
        "error_code": None,
        "error": None,
        "effective_parameters": effective_parameters,
        "artifacts": {json_name: ea.render_json_bytes(doc)},
        "summary": {
            "pre_w": idle.pre_w,
            "post_w": idle.post_w,
            "drift_w": idle.drift_w(),
        },
    }


# ---------------------------------------------------------------------------
# Unified Pilot Dispatcher & Atomic Publisher
# ---------------------------------------------------------------------------

PILOT_EXECUTORS: dict[str, Callable[..., dict[str, Any]]] = {
    "hardware_precheck": execute_hardware_precheck,
    "empty_shell": execute_empty_shell,
    "pulse_calibration": execute_pulse_calibration,
    "functional_check": execute_functional_check,
    "observer_aa": execute_observer_aa,
    "observer_ab": execute_observer_ab,
    "warmup_traj": execute_warmup_traj,
    "power_interval": execute_power_interval,
    "memory_startup": execute_memory_startup,
    "timing_resolution": execute_timing_resolution,
    "baseline_drift": execute_baseline_drift,
}


def execute_pilot_task(
    req: Mapping[str, Any],
    *,
    work_dir: Path,
    task_dir: Path,
    pilot_id: str,
    r2_id: str,
    plan_id: str,
    mode: str,
    task: Mapping[str, Any],
    fixture_mode: bool,
) -> dict[str, Any]:
    """Execute one frozen Pilot task, write real typed raw artifacts, and publish atomically."""
    jr = _jr()
    tid = str(task.get("task_id") or req.get("task_id") or "pilot_task")
    pilot_kind = jr._infer_pilot_kind(task)
    task_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = task_dir / "_raw_work"
    raw_dir.mkdir(parents=True, exist_ok=True)
    clock = resolve_execution_clock(req)
    exec_env = "simulation" if fixture_mode else "pilot"

    status = "FAIL"
    error_code: str | None = None
    error_msg: str | None = None
    effective_parameters: dict[str, Any] = {}
    artifacts: dict[str, bytes] = {}
    summary_extra: dict[str, Any] = {}
    cooldown_s: float | None = None
    cooldown_exceeded = False
    post_exit_recovery: dict[str, Any] | None = None
    legal_skip_reason: str | None = None

    try:
        executor = PILOT_EXECUTORS.get(pilot_kind)
        if executor is None:
            raise ValueError(f"E_UNKNOWN_PILOT_KIND: unsupported experiment_kind={pilot_kind!r}")
        # AB records only the observed leg. Power records both idle baselines too.
        recorder = (_p2_recorder(req, task, raw_dir, clock)
                    if pilot_kind in ("warmup_traj", "power_interval") else nullcontext())
        started = time.monotonic()
        with recorder as recorder_info:
            res = executor(
                req,
                work_dir=work_dir,
                task_dir=task_dir,
                raw_dir=raw_dir,
                task=task,
                r2_id=r2_id,
                plan_id=plan_id,
                mode=mode,
                fixture_mode=fixture_mode,
                clock=clock,
            )
        status = str(res["status"])
        error_code = res.get("error_code")
        error_msg = res.get("error")
        effective_parameters = dict(res.get("effective_parameters") or {})
        artifacts = dict(res.get("artifacts") or {})
        summary_extra = dict(res.get("summary") or {})
        if ea.is_p3_v25(task) and pilot_kind == "warmup_traj" and recorder_info is not None:
            summary_extra["tegrastats_exit"] = recorder_info
        cooldown_s = res.get("cooldown_s")
        cooldown_exceeded = bool(res.get("cooldown_exceeded", status == "PAUSED_COOLDOWN"))
        post_exit_recovery = res.get("post_exit_recovery")
        legal_skip_reason = res.get("legal_skip_reason")
        if bm.selected(req) and status == "PASS":
            bm.require(time.monotonic() - started <= task["calibration_parameters"]["net_max_s"], "pilot budget")
            if pilot_kind == "hardware_precheck":
                idle = effective_parameters["idle_tj_mean_c"]
            else:
                first = task_dir.parent / "15W__P0__plan_b_v01__01" / "pilot_result.json"
                check = json.loads(first.read_bytes())
                bm.require(check["status"] == "PASS" and check["pilot_id"] == pilot_id
                           and check["plan_id"] == plan_id, "pilot idle precheck")
                idle = check["effective_parameters"]["idle_tj_mean_c"]
            thermal = bm.cooldown({"mean_tj_c": idle})
            cooldown_s = thermal["elapsed_s"]
            summary_extra["thermal"] = thermal
            bm.require(time.monotonic() - started <= task["max_seconds"], "pilot cooldown budget")
    except Exception as exc:
        status = "FAIL"
        msg = str(exc)
        m_code = re.match(r"^(E_[A-Z0-9_]+):", msg)
        error_code = m_code.group(1) if m_code else f"E_PILOT_{type(exc).__name__.upper()}"
        error_msg = msg

    # Build pilot_result.json (metadata + execution summary; NEVER cloned into expected_outputs!)
    pilot_result_doc: dict[str, Any] = {
        "schema": "topic11-pilot-result-v2",
        "task_id": tid,
        "pilot_id": pilot_id,
        "r2_id": r2_id,
        "plan_id": plan_id,
        "experiment_kind": pilot_kind,
        "pilot_kind": pilot_kind,
        "mode": mode,
        "phase": task.get("phase"),
        "variant": task.get("variant", "default"),
        "profile": task.get("profile", "pilot"),
        "config_id": task.get("config_id"),
        "backend": task.get("backend"),
        "loader": task.get("loader"),
        "round": task.get("round"),
        "repeat": task.get("repeat"),
        "order": task.get("order"),
        "execution_env": exec_env,
        "fixture_mode": fixture_mode,
        "status": status,
        "effective_parameters": effective_parameters,
        "cooldown_s": cooldown_s,
        "cooldown_exceeded": cooldown_exceeded,
        "post_exit_recovery": post_exit_recovery,
        "legal_skip_reason": legal_skip_reason,
        "utc": utc_now_iso(),
        **summary_extra,
    }
    if error_code:
        pilot_result_doc["error_code"] = error_code
    if error_msg:
        pilot_result_doc["error"] = error_msg

    # Assemble files to publish: real typed artifacts + pilot_result.json
    files_to_publish: dict[str, bytes] = {}
    for fname, raw_bytes in artifacts.items():
        safe_name = Path(str(fname)).name
        if safe_name and safe_name != "pilot_result.json":
            files_to_publish[safe_name] = raw_bytes
    pilot_result_doc["raw_sha256"] = {k: sha256_bytes(v) for k, v in files_to_publish.items()}
    files_to_publish["pilot_result.json"] = ea.render_json_bytes(pilot_result_doc)

    # Verify every published file conforms to its extension before publishing!
    for fname, raw_bytes in files_to_publish.items():
        fmt_errs = ea.check_content_matches_extension(fname, raw_bytes)
        if fmt_errs:
            raise RuntimeError(f"E_ARTIFACT_FORMAT: generated {fname} failed format check: {fmt_errs}")

    # Anti-cloning sanity check across distinct files
    seen_shas: dict[str, str] = {}
    for fname, raw_bytes in sorted(files_to_publish.items()):
        d = sha256_bytes(raw_bytes)
        if d in seen_shas:
            raise RuntimeError(
                f"E_ARTIFACT_CLONED_PAYLOAD: distinct files {seen_shas[d]!r} and {fname!r} share identical SHA-256"
            )
        seen_shas[d] = fname

    pub = ep.atomic_publish(
        task_dir,
        files_to_publish,
        marker="pilot_task",
        extra={"pilot_id": pilot_id, "task_id": tid, "execution_env": "pilot"},
        overwrite=True,
    )

    # Validate against verification.artifacts when expected_outputs are present and status is PASS or LEGAL_SKIP
    artifact_validation: dict[str, Any] | None = None
    if task.get("expected_outputs") and status in ("PASS", "LEGAL_SKIP"):
        artifact_validation = ea.validate_task_artifacts(
            task_dir,
            task,
            legal_skip=(status == "LEGAL_SKIP"),
        )
        if not artifact_validation["ok"]:
            status = "FAIL"
            error_code = "E_ARTIFACT_VALIDATION_FAILED"
            error_msg = "; ".join(artifact_validation["errors"])
            pilot_result_doc["status"] = status
            pilot_result_doc["error_code"] = error_code
            pilot_result_doc["error"] = error_msg
            pilot_result_doc["artifact_validation"] = artifact_validation
            files_to_publish["pilot_result.json"] = ea.render_json_bytes(pilot_result_doc)
            pub = ep.atomic_publish(
                task_dir,
                files_to_publish,
                marker="pilot_task",
                extra={"pilot_id": pilot_id, "task_id": tid, "execution_env": "pilot"},
                overwrite=True,
            )

    # Inline UTF-8 output payloads for wire return to coordinator (dispatch.cli)
    output_payloads: dict[str, str] = {}
    for fname, raw_bytes in sorted(files_to_publish.items()):
        if Path(fname).suffix.lower() in (".csv", ".jsonl", ".json"):
            output_payloads[fname] = raw_bytes.decode("utf-8")

    return {
        "status": status,
        "error_code": error_code,
        "error": error_msg,
        "effective_parameters": effective_parameters,
        "cooldown_s": cooldown_s,
        "cooldown_exceeded": cooldown_exceeded,
        "post_exit_recovery": post_exit_recovery,
        "legal_skip_reason": legal_skip_reason,
        "pub": pub,
        "output_payloads": output_payloads,
        "artifact_validation": artifact_validation,
    }
