"""Topic 11 R2 raw artifact format contracts, validators, and independent recomputers.

Pure Python 3.10+ standard library ONLY.
Zero imports of ``jetson_pack.benchmark``, ``torch``, ``numpy``, ``scipy``, ``h5py``, or ``matplotlib``.

Implements the frozen cross-module contract in ``contracts/artifact_schema.md`` covering:
- Canonical task execution statuses (``TASK_STATUSES``).
- Schemas for all 35 Pilot v2.1 raw artifact filenames (15 CSV, 2 JSONL, 18 JSON).
- Strict format renderers (``render_csv_bytes``, ``render_jsonl_bytes``, ``render_json_bytes``).
- Extension/content binding checks (``check_content_matches_extension``).
- Per-file structural, numeric, monotonic, phase, and identity validation (``validate_artifact_file``).
- Independent raw-to-summary recomputation across latency, AB/BA, power, and memory tasks
  (``recompute_pilot_task_summary``).
- Task-directory anti-cloning and full acceptance validation (``validate_task_artifacts``).
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import re
import io
import json
import math
from pathlib import Path
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Canonical statuses and schema constants
# ---------------------------------------------------------------------------

TASK_STATUSES: tuple[str, ...] = (
    "PASS",
    "LEGAL_SKIP",
    "SCIENTIFIC_FAIL",
    "ENGINEERING_FAIL",
    "TIMEOUT",
    "INTERRUPTED",
    "STOPPED_BUDGET",
    "STOPPED_DEPENDENCY",
    "STOPPED_P0_GATE",
    "PAUSED_COOLDOWN",
    "PAUSED_RECOVERY",
)

REQUIRED_MEMORY_PHASES: tuple[str, ...] = (
    "process_start",
    "ready_for_input",
    "first_window_start",
    "first_window_end",
    "steady_start",
    "pre_exit",
)

COMMON_JSON_KEYS: tuple[str, ...] = (
    "schema",
    "task_id",
    "mode",
    "execution_env",
    "effective_parameters",
    "status",
)

_NON_FINITE_TOKENS: frozenset[str] = frozenset(
    {
        "nan",
        "+nan",
        "-nan",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
    }
)

_IDLE_TELEMETRY_COLS: tuple[str, ...] = (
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

_IDLE_TELEMETRY_FINITE_COLS: tuple[str, ...] = (
    "sample_idx",
    "t_mono_ns",
    "vdd_in_w",
    "vdd_cpu_gpu_cv_w",
    "vdd_soc_w",
    "tj_c",
    "gpu_freq_hz",
    "fan_rpm",
)

_IDLE_TELEMETRY_OPTIONAL_COLS: tuple[str, ...] = (
    "vdd_cpu_gpu_cv_w",
    "vdd_soc_w",
    "tj_c",
    "gpu_freq_hz",
    "fan_rpm",
)

_PER_WINDOW_COLS: tuple[str, ...] = (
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

_PER_WINDOW_FINITE_COLS: tuple[str, ...] = (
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
)

_PAIR_WINDOW_COLS: tuple[str, ...] = _PER_WINDOW_COLS + (
    "leg",
    "observer",
    "execution_slot",
)

_PAIR_WINDOW_FINITE_COLS: tuple[str, ...] = _PER_WINDOW_FINITE_COLS + ("execution_slot",)

_PAIR_SUMMARY_KEYS: tuple[str, ...] = COMMON_JSON_KEYS + (
    "order",
    "execution_sequence",
    "a_mean_ms",
    "a_p99_ms",
    "b_mean_ms",
    "b_p99_ms",
    "delta_mean_pct",
    "delta_p99_pct",
    "ab_ba_analysis",
    "sandwich_idle",
    "pair_a_sha256",
    "pair_b_sha256",
)

_WARMUP_SUMMARY_KEYS: tuple[str, ...] = COMMON_JSON_KEYS + (
    "window_start",
    "window_count",
    "warmup_windows",
    "warmup_min_seconds",
    "candidate_verdicts",
    "selected_warmup",
    "per_window_sha256",
    "gpu_freq_trace_sha256",
)

_POWER_SUMMARY_KEYS: tuple[str, ...] = COMMON_JSON_KEYS + (
    "power_mode_kind",
    "interval_ms",
    "phase_shift_ms",
    "idle_pre_w",
    "idle_post_w",
    "baseline_drift_w",
    "legacy_energy_mj_per_win",
    "trapezoid_energy_mj_per_win",
    "steady_window_count",
    "cooldown_s",
    "legal_skip_reason",
)


def _csv_schema(
    required_columns: tuple[str, ...],
    *,
    monotonic_cols: tuple[str, ...] = (),
    finite_cols: tuple[str, ...] = (),
    optional_empty_cols: tuple[str, ...] = (),
    allow_empty_on_legal_skip: bool = False,
    min_rows: int = 1,
) -> dict[str, Any]:
    return {
        "ext": ".csv",
        "required_columns": required_columns,
        "required_keys": (),
        "monotonic_cols": monotonic_cols,
        "finite_cols": finite_cols,
        "optional_empty_cols": optional_empty_cols,
        "allow_empty_on_legal_skip": allow_empty_on_legal_skip,
        "min_rows": min_rows,
    }


def _jsonl_schema(
    required_keys: tuple[str, ...],
    *,
    monotonic_cols: tuple[str, ...] = ("t_mono_ns",),
    finite_cols: tuple[str, ...] = ("t_mono_ns",),
    allow_empty_on_legal_skip: bool = False,
    min_rows: int = 1,
) -> dict[str, Any]:
    return {
        "ext": ".jsonl",
        "required_columns": (),
        "required_keys": required_keys,
        "monotonic_cols": monotonic_cols,
        "finite_cols": finite_cols,
        "optional_empty_cols": (),
        "allow_empty_on_legal_skip": allow_empty_on_legal_skip,
        "min_rows": min_rows,
    }


def _json_schema(
    required_keys: tuple[str, ...],
    *,
    allow_empty_on_legal_skip: bool = False,
) -> dict[str, Any]:
    return {
        "ext": ".json",
        "required_columns": (),
        "required_keys": required_keys,
        "monotonic_cols": (),
        "finite_cols": (),
        "optional_empty_cols": (),
        "allow_empty_on_legal_skip": allow_empty_on_legal_skip,
        "min_rows": 0,
    }


# All 35 Pilot v2.1 artifact schemas (15 CSV + 2 JSONL + 18 JSON)
ARTIFACT_SCHEMAS: dict[str, dict[str, Any]] = {
    # --- 15 CSV raw trace files ---
    "idle_baseline_pre.csv": _csv_schema(
        _IDLE_TELEMETRY_COLS,
        monotonic_cols=("sample_idx", "t_mono_ns"),
        finite_cols=_IDLE_TELEMETRY_FINITE_COLS,
        optional_empty_cols=_IDLE_TELEMETRY_OPTIONAL_COLS,
        allow_empty_on_legal_skip=False,
        min_rows=2,
    ),
    "idle_pre.csv": _csv_schema(
        _IDLE_TELEMETRY_COLS,
        monotonic_cols=("sample_idx", "t_mono_ns"),
        finite_cols=_IDLE_TELEMETRY_FINITE_COLS,
        optional_empty_cols=_IDLE_TELEMETRY_OPTIONAL_COLS,
        allow_empty_on_legal_skip=True,
        min_rows=2,
    ),
    "idle_post.csv": _csv_schema(
        _IDLE_TELEMETRY_COLS,
        monotonic_cols=("sample_idx", "t_mono_ns"),
        finite_cols=_IDLE_TELEMETRY_FINITE_COLS,
        optional_empty_cols=_IDLE_TELEMETRY_OPTIONAL_COLS,
        allow_empty_on_legal_skip=True,
        min_rows=2,
    ),
    "ina_trace.csv": _csv_schema(
        _IDLE_TELEMETRY_COLS + ("phase",),
        monotonic_cols=("sample_idx", "t_mono_ns"),
        finite_cols=_IDLE_TELEMETRY_FINITE_COLS,
        optional_empty_cols=_IDLE_TELEMETRY_OPTIONAL_COLS,
        allow_empty_on_legal_skip=True,
        min_rows=2,
    ),
    "observer_telemetry.csv": _csv_schema(
        _IDLE_TELEMETRY_COLS,
        monotonic_cols=("sample_idx", "t_mono_ns"),
        finite_cols=_IDLE_TELEMETRY_FINITE_COLS,
        optional_empty_cols=("vdd_in_w",) + _IDLE_TELEMETRY_OPTIONAL_COLS,
        allow_empty_on_legal_skip=False,
        min_rows=1,
    ),
    "gpu_freq_trace.csv": _csv_schema(
        ("sample_idx", "t_mono_ns", "t_wall_utc", "gpu_freq_hz", "tj_c", "cpu_freq_khz"),
        monotonic_cols=("sample_idx", "t_mono_ns"),
        finite_cols=("sample_idx", "t_mono_ns", "gpu_freq_hz", "tj_c", "cpu_freq_khz"),
        optional_empty_cols=("gpu_freq_hz", "tj_c", "cpu_freq_khz"),
        allow_empty_on_legal_skip=False,
        min_rows=2,
    ),
    "cooldown.csv": _csv_schema(
        ("sample_idx", "t_mono_ns", "t_wall_utc", "elapsed_s", "tj_c", "idle_tj_c", "margin_c", "vdd_in_w"),
        monotonic_cols=("sample_idx", "t_mono_ns", "elapsed_s"),
        finite_cols=("sample_idx", "t_mono_ns", "elapsed_s", "tj_c", "idle_tj_c", "margin_c", "vdd_in_w"),
        optional_empty_cols=("tj_c", "idle_tj_c", "margin_c", "vdd_in_w"),
        allow_empty_on_legal_skip=True,
        min_rows=1,
    ),
    "per_window.csv": _csv_schema(
        _PER_WINDOW_COLS,
        monotonic_cols=("seq_idx", "t_begin_ns", "t_end_ns"),
        finite_cols=_PER_WINDOW_FINITE_COLS,
        allow_empty_on_legal_skip=False,
        min_rows=1,
    ),
    "repeat_per_window.csv": _csv_schema(
        _PER_WINDOW_COLS,
        monotonic_cols=("seq_idx", "t_begin_ns", "t_end_ns"),
        finite_cols=_PER_WINDOW_FINITE_COLS,
        allow_empty_on_legal_skip=False,
        min_rows=1,
    ),
    "pair_A_per_window.csv": _csv_schema(
        _PAIR_WINDOW_COLS,
        monotonic_cols=("seq_idx", "t_begin_ns", "t_end_ns"),
        finite_cols=_PAIR_WINDOW_FINITE_COLS,
        allow_empty_on_legal_skip=False,
        min_rows=1,
    ),
    "pair_B_per_window.csv": _csv_schema(
        _PAIR_WINDOW_COLS,
        monotonic_cols=("seq_idx", "t_begin_ns", "t_end_ns"),
        finite_cols=_PAIR_WINDOW_FINITE_COLS,
        allow_empty_on_legal_skip=False,
        min_rows=1,
    ),
    "sustained_windows.csv": _csv_schema(
        (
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
        ),
        monotonic_cols=("seq_idx", "t_begin_ns", "t_end_ns"),
        finite_cols=(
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
        ),
        allow_empty_on_legal_skip=False,
        min_rows=1,
    ),
    "replay_1hz_windows.csv": _csv_schema(
        (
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
        ),
        monotonic_cols=("seq_idx", "t_begin_ns", "t_end_ns"),
        finite_cols=(
            "seq_idx",
            "window_idx",
            "t_begin_ns",
            "t_end_ns",
            "wall_ms",
            "elapsed_s",
            "sleep_s",
            "period_actual_s",
            "pred_range_km",
        ),
        allow_empty_on_legal_skip=True,
        min_rows=1,
    ),
    "rss_trace.csv": _csv_schema(
        (
            "t_mono_ns",
            "read_ns",
            "pid",
            "start_ticks",
            "vm_rss_bytes",
            "vm_hwm_bytes",
            "pss_bytes",
            "mem_available_bytes",
            "swap_free_bytes",
            "threads",
            "boundary_phase",
        ),
        monotonic_cols=("t_mono_ns",),
        finite_cols=(
            "t_mono_ns",
            "read_ns",
            "pid",
            "start_ticks",
            "vm_rss_bytes",
            "vm_hwm_bytes",
            "pss_bytes",
            "mem_available_bytes",
            "swap_free_bytes",
            "threads",
        ),
        optional_empty_cols=("pss_bytes",),
        allow_empty_on_legal_skip=False,
        min_rows=1,
    ),
    "prediction_check.csv": _csv_schema(
        ("seq_idx", "window_idx", "pred_range_km", "is_finite", "loader_variant", "backend", "config_id"),
        monotonic_cols=("seq_idx",),
        finite_cols=("seq_idx", "window_idx", "pred_range_km"),
        allow_empty_on_legal_skip=False,
        min_rows=1,
    ),
    # --- 2 JSONL event stream files ---
    "phase_events.jsonl": _jsonl_schema(
        ("t_mono_ns", "t_wall_utc", "pid", "phase"),
        monotonic_cols=("t_mono_ns",),
        finite_cols=("t_mono_ns", "pid"),
        allow_empty_on_legal_skip=False,
        min_rows=1,
    ),
    "events.jsonl": _jsonl_schema(
        ("t_mono_ns", "event_type", "window_idx"),
        monotonic_cols=("t_mono_ns",),
        finite_cols=("t_mono_ns",),
        allow_empty_on_legal_skip=False,
        min_rows=1,
    ),
    # --- 18 JSON structured records and recomputable summaries ---
    "environment.json": _json_schema(
        COMMON_JSON_KEYS
        + (
            "hostname",
            "python_version",
            "cuda",
            "ina3221_meta",
            "thermal_zones",
            "fan",
            "subprocess_cuda_probe",
        )
    ),
    "mode_check.json": _json_schema(
        COMMON_JSON_KEYS
        + (
            "requested_mode",
            "observed_mode",
            "mode_id",
            "template_path",
            "online_cpus",
            "cpu_max_khz",
            "gpu_max_freq_hz",
            "cuda_sm_count",
            "failures",
        )
    ),
    "memory_startup_row.json": _json_schema(
        COMMON_JSON_KEYS
        + (
            "pid",
            "start_ticks",
            "backend",
            "config_id",
            "loader_variant",
            "n_rows",
            "vm_hwm_bytes",
            "steady_rss_median_bytes",
            "device_fields",
            "phase_durations_ms",
            "prediction_ok",
            "rss_trace_sha256",
            "phase_events_sha256",
        )
    ),
    "post_exit_recovery.json": _json_schema(
        COMMON_JSON_KEYS
        + (
            "measured_after_child_exit",
            "child_pid",
            "child_exit_code",
            "pre_baseline",
            "post_baseline",
            "recovered",
            "pause_next_round",
            "reasons",
        )
    ),
    "slim_manifest_check.json": _json_schema(
        COMMON_JSON_KEYS
        + (
            "loader_variant",
            "slim_payload_path",
            "slim_payload_sha256",
            "source_checkpoint_sha256",
            "manifest_comparison",
            "numerical_equivalence",
        )
    ),
    "cpu_pulse_calibration.json": _json_schema(
        COMMON_JSON_KEYS
        + (
            "pulse_kind",
            "pulse_mib",
            "durations_ms",
            "repeats",
            "candidate_intervals_ms",
            "cpu_pulses",
            "interval_evaluations",
            "selected_interval_ms",
            "rss_trace_sha256",
        )
    ),
    "gpu_pulse_calibration.json": _json_schema(
        COMMON_JSON_KEYS
        + (
            "pulse_kind",
            "adapter_kind",
            "pulse_mib",
            "durations_ms",
            "repeats",
            "candidate_intervals_ms",
            "gpu_pulses",
            "uma_rss_summary",
            "rss_trace_sha256",
        )
    ),
    "functional_check.json": _json_schema(
        COMMON_JSON_KEYS
        + (
            "sequence",
            "contiguous_check_count",
            "q3_ring_1ulp",
            "functional_run_validation",
            "per_window_sha256",
            "n_windows",
        )
    ),
    "timing.done.json": _json_schema(
        COMMON_JSON_KEYS
        + (
            "r2_id",
            "plan_id",
            "expected_windows",
            "actual_windows",
            "aa_noise_analysis",
            "files",
        )
    ),
    "pair_summary.json": _json_schema(_PAIR_SUMMARY_KEYS),
    "confirm_summary.json": _json_schema(_PAIR_SUMMARY_KEYS),
    "pair_r2_summary.json": _json_schema(_PAIR_SUMMARY_KEYS),
    "warmup_verdict.json": _json_schema(_WARMUP_SUMMARY_KEYS),
    "warmup_confirm.json": _json_schema(_WARMUP_SUMMARY_KEYS),
    "slow_probe_summary.json": _json_schema(_WARMUP_SUMMARY_KEYS),
    "confirm_power.json": _json_schema(_POWER_SUMMARY_KEYS, allow_empty_on_legal_skip=True),
    "confirm_r2_power.json": _json_schema(_POWER_SUMMARY_KEYS, allow_empty_on_legal_skip=True),
    "timing_resolution_probe.json": _json_schema(
        COMMON_JSON_KEYS
        + (
            "config_id",
            "backend",
            "block_sizes",
            "repeats",
            "results_by_block_size",
            "a3_gate_decision",
        )
    ),
}


# ---------------------------------------------------------------------------
# Pure-stdlib helpers
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"E_ARTIFACT_NON_FINITE: illegal JSON constant {token!r}")


def _loads_strict_json(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_json_constant)


def _quantile_r7(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("quantile of empty sequence")
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    h = (n - 1) * float(q)
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    t = h - lo
    return ordered[lo] + t * (ordered[hi] - ordered[lo])


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of empty sequence")
    return math.fsum(float(v) for v in values) / len(values)


def _truthy_cell(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    s = str(raw).strip().lower()
    return s in ("1", "true", "yes", "y")


def _parse_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        v = float(raw)
        return v if math.isfinite(v) else None
    s = str(raw).strip()
    if not s or s.lower() in _NON_FINITE_TOKENS:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _is_close(actual: float, expected: float, *, tol: float) -> bool:
    if not (math.isfinite(actual) and math.isfinite(expected)):
        return False
    return abs(actual - expected) <= max(tol, tol * max(abs(actual), abs(expected), 1.0))


def _trapezoid_power_integral(
    samples: Sequence[tuple[int, float]],
    t0_ns: int,
    t1_ns: int,
) -> tuple[float, float] | None:
    """Integrate power (W) over [t0_ns, t1_ns] returning (energy_j, mean_power_w).

    Refuse incomplete boundary coverage. The audit must not extrapolate
    a short telemetry span or a single sample over the complete workload.
    """
    if t1_ns <= t0_ns or not samples:
        return None
    ordered = sorted(samples, key=lambda kv: kv[0])
    times = [t for t, _ in ordered]
    dur_s = (t1_ns - t0_ns) / 1e9

    def _interp(ta: int, pa: float, tb: int, pb: float, t: int) -> float:
        return pa if tb == ta else pa + (pb - pa) * ((t - ta) / (tb - ta))

    a0 = bisect.bisect_right(times, t0_ns) - 1
    b0 = bisect.bisect_left(times, t0_ns)
    a1 = bisect.bisect_right(times, t1_ns) - 1
    b1 = bisect.bisect_left(times, t1_ns)

    if 0 <= a0 and b0 < len(ordered) and 0 <= a1 and b1 < len(ordered):
        p0 = _interp(ordered[a0][0], ordered[a0][1], ordered[b0][0], ordered[b0][1], t0_ns)
        p1 = _interp(ordered[a1][0], ordered[a1][1], ordered[b1][0], ordered[b1][1], t1_ns)
        pts: list[tuple[int, float]] = [(t0_ns, p0)]
        pts.extend((t, p) for t, p in ordered[b0 : a1 + 1] if t0_ns < t < t1_ns)
        pts.append((t1_ns, p1))
        area_j = math.fsum(
            0.5 * (pa + pb) * ((tb - ta) / 1e9)
            for (ta, pa), (tb, pb) in zip(pts, pts[1:])
        )
        return area_j, area_j / dur_s

    return None


# ---------------------------------------------------------------------------
# Strict format renderers
# ---------------------------------------------------------------------------


def render_csv_bytes(columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> bytes:
    """Render rows into strict UTF-8 CSV bytes (``\\n`` line terminator).

    Validates that every declared column exists in every row and rejects ``NaN``/``Inf``
    values while allowing ``""`` or ``None`` for legally empty fields.
    """
    cols = [str(c) for c in columns]
    if not cols or any(not c.strip() for c in cols) or len(set(cols)) != len(cols):
        raise ValueError(f"E_ARTIFACT_SCHEMA: invalid CSV columns {cols!r}")

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(cols)

    for row_idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"E_ARTIFACT_SCHEMA: CSV row {row_idx} must be a mapping")
        missing = [c for c in cols if c not in row]
        if missing:
            raise ValueError(f"E_ARTIFACT_SCHEMA: CSV row {row_idx} missing columns {missing}")
        out_row: list[Any] = []
        for col in cols:
            val = row[col]
            if val is None or val == "":
                out_row.append("")
                continue
            if isinstance(val, bool):
                out_row.append(int(val))
                continue
            if isinstance(val, float):
                if not math.isfinite(val):
                    raise ValueError(
                        f"E_ARTIFACT_NON_FINITE: CSV row {row_idx} column {col!r} has non-finite value {val!r}"
                    )
                out_row.append(val)
                continue
            if isinstance(val, int):
                out_row.append(val)
                continue
            text = str(val)
            if text.strip().lower() in _NON_FINITE_TOKENS:
                raise ValueError(
                    f"E_ARTIFACT_NON_FINITE: CSV row {row_idx} column {col!r} has non-finite token {text!r}"
                )
            out_row.append(text)
        writer.writerow(out_row)

    return buf.getvalue().encode("utf-8")


def render_jsonl_bytes(records: Sequence[Mapping[str, Any]]) -> bytes:
    """Render records as compact single-line JSONL UTF-8 bytes (``allow_nan=False``)."""
    lines: list[str] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"E_ARTIFACT_FORMAT: JSONL record {idx} must be a mapping")
        try:
            line = json.dumps(
                dict(rec),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except ValueError as exc:
            raise ValueError(f"E_ARTIFACT_NON_FINITE: JSONL record {idx}: {exc}") from exc
        if "\n" in line or "\r" in line:
            raise ValueError(f"E_ARTIFACT_FORMAT: JSONL record {idx} serialized with embedded newline")
        lines.append(line)
    if not lines:
        return b""
    return ("\n".join(lines) + "\n").encode("utf-8")


def render_json_bytes(obj: Mapping[str, Any]) -> bytes:
    """Render a mapping as canonical indented JSON UTF-8 bytes (``allow_nan=False``)."""
    if not isinstance(obj, Mapping):
        raise ValueError(f"E_ARTIFACT_FORMAT: JSON root must be a mapping, got {type(obj).__name__}")
    try:
        text = json.dumps(
            dict(obj),
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    except ValueError as exc:
        raise ValueError(f"E_ARTIFACT_NON_FINITE: JSON serialization failed: {exc}") from exc
    return (text + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# Extension / content binding & file validation
# ---------------------------------------------------------------------------


def check_content_matches_extension(filename: str, data: bytes) -> list[str]:
    """Verify raw bytes strictly conform to the format implied by ``filename``'s extension."""
    errors: list[str] = []
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        return [f"E_ARTIFACT_EMPTY: {filename} has 0 bytes"]
    try:
        text = bytes(data).decode("utf-8")
    except UnicodeDecodeError as exc:
        return [f"E_ARTIFACT_FORMAT: {filename} is not valid UTF-8 ({exc})"]

    ext = Path(filename).suffix.lower()
    stripped = text.lstrip()
    if not stripped:
        return [f"E_ARTIFACT_EMPTY: {filename} contains only whitespace"]

    if ext == ".csv":
        if stripped.startswith("{") or stripped.startswith("["):
            return [f"E_ARTIFACT_FORMAT: JSON payload written to CSV ({filename})"]
        try:
            parsed_rows = list(csv.reader(io.StringIO(text)))
        except csv.Error as exc:
            return [f"E_ARTIFACT_FORMAT: failed to parse CSV {filename}: {exc}"]
        if not parsed_rows:
            return [f"E_ARTIFACT_EMPTY: CSV {filename} has no header row"]
        header = parsed_rows[0]
        if not header or any(not str(col).strip() for col in header):
            return [f"E_ARTIFACT_FORMAT: CSV {filename} has empty header column(s)"]
        if header[0].lstrip().startswith(("{", "[")):
            return [f"E_ARTIFACT_FORMAT: JSON payload written to CSV ({filename})"]
        expected_len = len(header)
        for idx, row in enumerate(parsed_rows[1:], start=1):
            if not row:
                continue
            if len(row) != expected_len:
                errors.append(
                    f"E_ARTIFACT_FORMAT: CSV {filename} row {idx} has {len(row)} columns, expected {expected_len}"
                )
                if len(errors) >= 10:
                    break
        return errors

    if ext == ".jsonl":
        non_empty = [(i + 1, ln) for i, ln in enumerate(text.splitlines()) if ln.strip()]
        if not non_empty:
            return [f"E_ARTIFACT_EMPTY: JSONL {filename} has no records"]
        for lineno, line in non_empty:
            try:
                obj = _loads_strict_json(line)
            except ValueError as exc:
                msg = str(exc)
                if msg.startswith("E_ARTIFACT_NON_FINITE:"):
                    errors.append(f"{msg} ({filename}:{lineno})")
                else:
                    errors.append(
                        f"E_ARTIFACT_FORMAT: JSONL {filename}:{lineno} is not a valid single-line JSON object ({exc})"
                    )
                if len(errors) >= 10:
                    break
                continue
            if not isinstance(obj, dict):
                errors.append(
                    f"E_ARTIFACT_FORMAT: JSONL {filename}:{lineno} must be a JSON object, got {type(obj).__name__}"
                )
                if len(errors) >= 10:
                    break
        return errors

    if ext == ".json":
        try:
            _loads_strict_json(text)
        except ValueError as exc:
            msg = str(exc)
            if msg.startswith("E_ARTIFACT_NON_FINITE:"):
                return [f"{msg} ({filename})"]
            return [f"E_ARTIFACT_FORMAT: invalid JSON in {filename}: {exc}"]
        return []

    return []


def _infer_memory_phases_required(name: str, expected_task_id: str | None) -> bool:
    if name != "phase_events.jsonl" or not expected_task_id:
        return False
    low = expected_task_id.lower()
    return any(
        tok in low
        for tok in ("memory_startup", "confirm_memory", "slim_loader_mem", "empty_shell")
    )


def _verify_slim_arrays(equivalence: Mapping[str, Any]) -> None:
    """Independently check the two loaders' complete test vectors and wrap."""
    if equivalence["checked"] is not True or equivalence["status"] != "PASS":
        raise ValueError("unchecked slim equivalence")
    vectors = []
    for name in ("legacy_km", "slim_km"):
        values = equivalence[name]
        if not isinstance(values, list) or len(values) != 701:
            raise ValueError(f"{name} requires exactly 700 windows plus wrap")
        if any(_parse_finite_float(v) is None for v in values):
            raise ValueError(f"{name} nonfinite")
        values = list(map(float, values))
        if abs(values[0] - values[700]) > 1e-5:
            raise ValueError(f"{name} failed wrap")
        vectors.append(values)
    diffs = [abs(a - b) for a, b in zip(*vectors)]
    peak = max(diffs[:700])
    report = equivalence["report"]
    if (peak > 1e-5 or report["PASS"] is not True or report["wraparound_checked"] is not True
            or report["max_abs_diff_tol"] != 1e-5 or report["max_abs_diff"] != peak):
        raise ValueError("slim discrepancy or inconsistent report")


def validate_artifact_file(
    path: Path | str,
    *,
    expected_name: str | None = None,
    expected_task_id: str | None = None,
    expected_mode: str | None = None,
    min_rows: int | None = None,
    legal_skip: bool = False,
    required_phases: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate one artifact file for existence, format binding, schema, numerics, and identity."""
    p = Path(path)
    name = expected_name or p.name
    ext = Path(name).suffix.lower()
    kind = ext.lstrip(".") or "unknown"

    if not p.is_file():
        return {
            "ok": False,
            "errors": [f"E_ARTIFACT_MISSING: {p}"],
            "kind": kind,
            "row_count": 0,
            "sha256": "",
            "size_bytes": 0,
            "parsed_summary": {},
        }

    data = p.read_bytes()
    size_bytes = len(data)
    sha256 = _sha256_bytes(data)
    if size_bytes == 0:
        return {
            "ok": False,
            "errors": [f"E_ARTIFACT_EMPTY: {name} is 0 bytes"],
            "kind": kind,
            "row_count": 0,
            "sha256": sha256,
            "size_bytes": 0,
            "parsed_summary": {},
        }

    fmt_errors = check_content_matches_extension(name, data)
    if fmt_errors:
        return {
            "ok": False,
            "errors": fmt_errors,
            "kind": kind,
            "row_count": 0,
            "sha256": sha256,
            "size_bytes": size_bytes,
            "parsed_summary": {},
        }

    schema = ARTIFACT_SCHEMAS.get(name)
    errors: list[str] = []
    row_count = 0
    parsed_summary: dict[str, Any] = {}
    text = data.decode("utf-8")

    if ext == ".csv":
        all_rows = [r for r in csv.reader(io.StringIO(text)) if r]
        header = all_rows[0]
        data_rows = all_rows[1:]
        row_count = len(data_rows)
        col_idx = {col: i for i, col in enumerate(header)}
        parsed_summary["columns"] = list(header)
        parsed_summary["row_count"] = row_count

        if schema is not None:
            missing_cols = [c for c in schema["required_columns"] if c not in col_idx]
            if missing_cols:
                errors.append(f"E_ARTIFACT_SCHEMA: {name} missing required columns {missing_cols}")

        allow_empty = bool(legal_skip and schema is not None and schema.get("allow_empty_on_legal_skip"))
        if allow_empty:
            req_min = 0
        elif min_rows is not None:
            req_min = int(min_rows)
        elif schema is not None:
            req_min = int(schema.get("min_rows", 1))
        else:
            req_min = 1

        if row_count < req_min:
            errors.append(f"E_ARTIFACT_ROW_COUNT: {name} has {row_count} rows, expected >= {req_min}")

        finite_cols = (
            tuple(schema["finite_cols"])
            if schema is not None
            else tuple(c for c in ("t_mono_ns", "t_begin_ns", "t_end_ns", "wall_ms", "gap_ns") if c in col_idx)
        )
        monotonic_cols = (
            tuple(schema["monotonic_cols"])
            if schema is not None
            else tuple(c for c in ("t_mono_ns", "t_begin_ns", "t_end_ns") if c in col_idx)
        )
        optional_empty = set(schema.get("optional_empty_cols", ())) if schema is not None else set()

        prev_mono: dict[str, float] = {}
        detail_err_limit = 25
        for r_idx, row in enumerate(data_rows):
            parsed_row_vals: dict[str, float] = {}
            for col in finite_cols:
                if col not in col_idx:
                    continue
                raw_cell = row[col_idx[col]].strip()
                if raw_cell == "":
                    if legal_skip or col in optional_empty:
                        continue
                    if len(errors) < detail_err_limit:
                        errors.append(f"E_ARTIFACT_NON_FINITE: {name} row {r_idx} column {col!r} is empty")
                    continue
                val = _parse_finite_float(raw_cell)
                if val is None:
                    if len(errors) < detail_err_limit:
                        errors.append(
                            f"E_ARTIFACT_NON_FINITE: {name} row {r_idx} column {col!r} value {raw_cell!r} is non-finite"
                        )
                    continue
                parsed_row_vals[col] = val

            # Positive timestamp & non-negative duration / gap constraints
            for ts_col in ("t_mono_ns", "t_begin_ns", "t_end_ns"):
                if ts_col in parsed_row_vals and parsed_row_vals[ts_col] <= 0.0:
                    if len(errors) < detail_err_limit:
                        errors.append(
                            f"E_ARTIFACT_NON_MONOTONIC: {name} row {r_idx} {ts_col}={parsed_row_vals[ts_col]} must be > 0"
                        )
            for nonneg_col in ("wall_ms", "stage_a_ms", "stage_b_ms", "stage_c_ms", "sleep_s", "elapsed_s"):
                if nonneg_col in parsed_row_vals and parsed_row_vals[nonneg_col] < 0.0:
                    if len(errors) < detail_err_limit:
                        errors.append(
                            f"E_ARTIFACT_NON_FINITE: {name} row {r_idx} {nonneg_col}={parsed_row_vals[nonneg_col]} < 0"
                        )
            if "gap_ns" in parsed_row_vals and parsed_row_vals["gap_ns"] < 0.0:
                if len(errors) < detail_err_limit:
                    errors.append(
                        f"E_ARTIFACT_NON_MONOTONIC: {name} row {r_idx} negative gap_ns={parsed_row_vals['gap_ns']}"
                    )
            if "t_begin_ns" in parsed_row_vals and "t_end_ns" in parsed_row_vals:
                if parsed_row_vals["t_end_ns"] < parsed_row_vals["t_begin_ns"]:
                    if len(errors) < detail_err_limit:
                        errors.append(
                            f"E_ARTIFACT_NON_MONOTONIC: {name} row {r_idx} t_end_ns ({parsed_row_vals['t_end_ns']}) "
                            f"< t_begin_ns ({parsed_row_vals['t_begin_ns']})"
                        )

            for mcol in monotonic_cols:
                if mcol not in parsed_row_vals:
                    continue
                cur = parsed_row_vals[mcol]
                prev = prev_mono.get(mcol)
                if prev is not None and cur < prev:
                    if len(errors) < detail_err_limit:
                        errors.append(
                            f"E_ARTIFACT_NON_MONOTONIC: {name} row {r_idx} {mcol} decreased ({cur} < {prev})"
                        )
                prev_mono[mcol] = cur

    elif ext == ".jsonl":
        records: list[dict[str, Any]] = [
            _loads_strict_json(ln) for ln in text.splitlines() if ln.strip()
        ]
        row_count = len(records)
        parsed_summary["record_count"] = row_count

        allow_empty = bool(legal_skip and schema is not None and schema.get("allow_empty_on_legal_skip"))
        req_min = 0 if allow_empty else (int(min_rows) if min_rows is not None else int(schema.get("min_rows", 1) if schema else 1))
        if row_count < req_min:
            errors.append(f"E_ARTIFACT_ROW_COUNT: {name} has {row_count} records, expected >= {req_min}")

        req_keys = tuple(schema["required_keys"]) if schema is not None else ()
        prev_t: float | None = None
        phases_seen: list[str] = []
        for idx, rec in enumerate(records):
            missing_k = [k for k in req_keys if k not in rec]
            if missing_k:
                errors.append(f"E_ARTIFACT_SCHEMA: {name} record {idx} missing keys {missing_k}")
            if "t_mono_ns" in rec:
                tval = _parse_finite_float(rec["t_mono_ns"])
                if tval is None or tval <= 0.0:
                    errors.append(
                        f"E_ARTIFACT_NON_MONOTONIC: {name} record {idx} invalid t_mono_ns={rec['t_mono_ns']!r}"
                    )
                else:
                    if prev_t is not None and tval < prev_t:
                        errors.append(
                            f"E_ARTIFACT_NON_MONOTONIC: {name} record {idx} t_mono_ns decreased ({tval} < {prev_t})"
                        )
                    prev_t = tval
            if "phase" in rec and isinstance(rec["phase"], str):
                phases_seen.append(rec["phase"])

        if name == "phase_events.jsonl":
            parsed_summary["phases"] = sorted(set(phases_seen))
            req_p: tuple[str, ...] = ()
            if required_phases is not None:
                req_p = tuple(required_phases)
            elif _infer_memory_phases_required(name, expected_task_id):
                req_p = REQUIRED_MEMORY_PHASES
            if req_p and not legal_skip:
                missing_p = [ph for ph in req_p if ph not in set(phases_seen)]
                if missing_p:
                    errors.append(f"E_ARTIFACT_MISSING_PHASE: {name} missing lifecycle phases {missing_p}")

    elif ext == ".json":
        doc = _loads_strict_json(text)
        if not isinstance(doc, dict):
            errors.append(f"E_ARTIFACT_FORMAT: {name} JSON root must be an object, got {type(doc).__name__}")
            return {
                "ok": False,
                "errors": errors,
                "kind": kind,
                "row_count": 0,
                "sha256": sha256,
                "size_bytes": size_bytes,
                "parsed_summary": {},
            }
        row_count = 1
        parsed_summary = {
            "keys": sorted(doc.keys()),
            "status": doc.get("status"),
            "task_id": doc.get("task_id"),
            "mode": doc.get("mode"),
        }
        if schema is not None:
            missing_k = [k for k in schema["required_keys"] if k not in doc]
            if missing_k:
                errors.append(f"E_ARTIFACT_SCHEMA: {name} missing required keys {missing_k}")

        if expected_task_id is not None and "task_id" in doc and doc["task_id"] != expected_task_id:
            errors.append(
                f"E_ARTIFACT_IDENTITY: {name} task_id={doc['task_id']!r} != expected {expected_task_id!r}"
            )
        if expected_mode is not None and "mode" in doc and doc["mode"] != expected_mode:
            errors.append(
                f"E_ARTIFACT_IDENTITY: {name} mode={doc['mode']!r} != expected {expected_mode!r}"
            )

        if name == "memory_startup_row.json" and not legal_skip:
            n_rows = doc.get("n_rows")
            if isinstance(n_rows, bool) or not isinstance(n_rows, int) or n_rows <= 0:
                errors.append(f"E_ARTIFACT_SCHEMA: {name} n_rows must be > 0, got {n_rows!r}")
        if name == "post_exit_recovery.json" and not legal_skip:
            if doc.get("measured_after_child_exit") is not True:
                errors.append(
                    f"E_ARTIFACT_SCHEMA: {name} measured_after_child_exit must be True, got {doc.get('measured_after_child_exit')!r}"
                )
        if name == "slim_manifest_check.json" and not legal_skip:
            if doc.get("execution_env") != "simulation":
                try:
                    _verify_slim_arrays(doc["numerical_equivalence"])
                except (ValueError, TypeError, KeyError, OverflowError) as exc:
                    errors.append(f"E_SUMMARY_RAW_MISMATCH: {name} {exc}")
            if doc.get("loader_variant") != "slim_deploy":
                errors.append(
                    f"E_ARTIFACT_IDENTITY: {name} loader_variant must be 'slim_deploy', got {doc.get('loader_variant')!r}"
                )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "kind": kind,
        "row_count": row_count,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "parsed_summary": parsed_summary,
    }


# ---------------------------------------------------------------------------
# Independent raw-to-summary recomputation
# ---------------------------------------------------------------------------


def _load_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = _loads_strict_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _load_csv_dicts(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    text = path.read_text(encoding="utf-8")
    reader = csv.reader(io.StringIO(text))
    rows_raw = [r for r in reader if r]
    if not rows_raw:
        return [], []
    header = rows_raw[0]
    out: list[dict[str, str]] = []
    for r in rows_raw[1:]:
        if len(r) != len(header):
            continue
        out.append(dict(zip(header, r)))
    return header, out


def _expected_window_count_from_task(task: Mapping[str, Any]) -> int | None:
    wi = task.get("window_indices")
    if not isinstance(wi, Mapping):
        return None
    wmode = wi.get("mode")
    if wmode == "sequence":
        indices = wi.get("indices")
        if isinstance(indices, list):
            return len(indices) + int(wi.get("contiguous_check_count") or 0)
    if wmode == "contiguous":
        cnt = wi.get("count")
        if isinstance(cnt, int) and not isinstance(cnt, bool) and cnt > 0:
            return cnt
    return None


def _compute_window_latency_stats(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    walls: list[float] = []
    t_begins: list[int] = []
    t_ends: list[int] = []
    overrun_col_mismatches = 0
    for idx, r in enumerate(rows):
        w = _parse_finite_float(r.get("wall_ms"))
        if w is None:
            raise ValueError(f"non-finite wall_ms at row {idx}")
        walls.append(w)
        tb = _parse_finite_float(r.get("t_begin_ns"))
        te = _parse_finite_float(r.get("t_end_ns"))
        if tb is None or te is None:
            raise ValueError(f"non-finite timestamps at row {idx}")
        t_begins.append(int(round(tb)))
        t_ends.append(int(round(te)))
        if "overrun" in r and str(r["overrun"]).strip() != "":
            flagged = _truthy_cell(r["overrun"])
            if flagged != (w >= 1000.0):
                overrun_col_mismatches += 1
    if not walls:
        return {
            "n_win": 0,
            "mean_wall_ms": None,
            "p50_wall_ms": None,
            "p95_wall_ms": None,
            "p99_wall_ms": None,
            "max_wall_ms": None,
            "overrun_count": 0,
            "t_begin_min_ns": None,
            "t_end_max_ns": None,
            "overrun_col_mismatches": 0,
        }
    return {
        "n_win": len(walls),
        "mean_wall_ms": _mean(walls),
        "p50_wall_ms": _quantile_r7(walls, 0.50),
        "p95_wall_ms": _quantile_r7(walls, 0.95),
        "p99_wall_ms": _quantile_r7(walls, 0.99),
        "max_wall_ms": max(walls),
        "overrun_count": sum(1 for w in walls if w >= 1000.0),
        "t_begin_min_ns": min(t_begins),
        "t_end_max_ns": max(t_ends),
        "overrun_col_mismatches": overrun_col_mismatches,
    }


def _check_latency_against_doc(
    doc: Mapping[str, Any],
    doc_name: str,
    stats: Mapping[str, Any],
    csv_sha: str,
    errors: list[str],
    *,
    tol: float = 1e-4,
) -> None:
    # Check file hash linkage if declared
    if isinstance(doc.get("per_window_sha256"), str) and doc["per_window_sha256"]:
        if doc["per_window_sha256"] != csv_sha:
            errors.append(
                f"E_SUMMARY_RAW_MISMATCH: {doc_name}.per_window_sha256 != actual per_window.csv sha256"
            )
    files_map = doc.get("files")
    if isinstance(files_map, Mapping) and "per_window.csv" in files_map:
        entry = files_map["per_window.csv"]
        recorded_sha = entry.get("sha256") if isinstance(entry, Mapping) else (entry if isinstance(entry, str) else None)
        if recorded_sha and recorded_sha != csv_sha:
            errors.append(
                f"E_SUMMARY_RAW_MISMATCH: {doc_name}.files['per_window.csv'] sha256 mismatch"
            )

    # Check window counts
    for cnt_key in ("n_win", "n_windows", "actual_windows", "window_count"):
        if cnt_key in doc and isinstance(doc[cnt_key], int) and not isinstance(doc[cnt_key], bool):
            if doc[cnt_key] != stats["n_win"]:
                errors.append(
                    f"E_SUMMARY_RAW_MISMATCH: {doc_name}.{cnt_key}={doc[cnt_key]} != raw n_win={stats['n_win']}"
                )

    # Check summary metrics either top-level or in nested summary blocks
    candidate_dicts: list[tuple[str, Mapping[str, Any]]] = [(doc_name, doc)]
    for sub_key in ("latency_summary", "summary", "aa_noise_analysis", "window_timer_summary", "pilot_latency"):
        sub = doc.get(sub_key)
        if isinstance(sub, Mapping):
            candidate_dicts.append((f"{doc_name}.{sub_key}", sub))

    metric_aliases = {
        "mean_wall_ms": ("mean_wall_ms", "mean_ms"),
        "p95_wall_ms": ("p95_wall_ms", "p95_ms"),
        "p99_wall_ms": ("p99_wall_ms", "p99_ms"),
        "max_wall_ms": ("max_wall_ms", "max_ms"),
    }
    for prefix, mapping in candidate_dicts:
        for stat_key, aliases in metric_aliases.items():
            expected = stats[stat_key]
            if expected is None:
                continue
            for ak in aliases:
                if ak in mapping and mapping[ak] is not None:
                    got = _parse_finite_float(mapping[ak])
                    if got is None or not _is_close(got, expected, tol=tol):
                        errors.append(
                            f"E_SUMMARY_RAW_MISMATCH: {prefix}.{ak}={mapping[ak]!r} != recomputed {stat_key}={expected:.6f}"
                        )
        if "overrun_count" in mapping and mapping["overrun_count"] is not None:
            if mapping["overrun_count"] != stats["overrun_count"]:
                errors.append(
                    f"E_SUMMARY_RAW_MISMATCH: {prefix}.overrun_count={mapping['overrun_count']!r} "
                    f"!= recomputed {stats['overrun_count']}"
                )


def _mean_vdd_in_from_csv(path: Path) -> tuple[float | None, int | None, int | None]:
    _, rows = _load_csv_dicts(path)
    vals: list[float] = []
    ts: list[int] = []
    for r in rows:
        v = _parse_finite_float(r.get("vdd_in_w"))
        t = _parse_finite_float(r.get("t_mono_ns"))
        if v is not None:
            vals.append(v)
        if t is not None:
            ts.append(int(round(t)))
    if not vals:
        return None, (min(ts) if ts else None), (max(ts) if ts else None)
    return _mean(vals), (min(ts) if ts else None), (max(ts) if ts else None)


def _check_observer_leg(rows: list[dict[str, str]], task: Mapping[str, Any], name: str) -> None:
    start = int(task["window_indices"]["start"])
    count = int(task["window_indices"]["count"])
    if len(rows) != count or count <= 0:
        raise ValueError(f"{name} incomplete observer leg")
    for seq, row in enumerate(rows):
        if int(row["seq_idx"]) != seq or int(row["window_idx"]) != (start + seq) % 700:
            raise ValueError(f"{name} wrong sequence at {seq}")
        if name in ("A", "B"):
            if row["leg"] != name or row["observer"] != ("off" if name == "A" else "on"):
                raise ValueError(f"{name} wrong observer identity at {seq}")


def _verify_aa(directory: Path, task: Mapping[str, Any], rows: list[dict[str, str]], first: dict[str, Any]) -> dict[str, Any]:
    path = directory / "repeat_per_window.csv"
    _, repeated = _load_csv_dicts(path)
    _check_observer_leg(rows, task, "A1")
    _check_observer_leg(repeated, task, "A2")
    second = _compute_window_latency_stats(repeated)
    if second["overrun_col_mismatches"] or second["t_begin_min_ns"] < first["t_end_max_ns"]:
        raise ValueError("A2 invalid overrun flags or overlapping measurements")
    done = _load_json_dict(directory / "timing.done.json") or {}
    if done["files"]["repeat_per_window.csv"]["sha256"] != _sha256_file(path):
        raise ValueError("A2 digest mismatch")
    result = {"first": first, "second": second}
    for name in ("timing.done.json", "pilot_result.json"):
        doc = _load_json_dict(directory / name)
        if doc is None and name == "pilot_result.json":
            continue
        noise = doc["aa_noise_analysis"]
        for label, metric in (("mean", "mean_wall_ms"), ("p99", "p99_wall_ms")):
            change = 100 * (second[metric] / first[metric] - 1)
            block = noise[label]
            if len(block["pairs"]) != 1:
                raise ValueError(f"{name}: {label} needs exactly one A/A pair")
            pair = block["pairs"][0]
            delta = second[metric] - first[metric]
            if len(block["pair_abs_delta_ms"]) != 1 or len(block["pair_delta_ms"]) != 1:
                raise ValueError(f"{name}: invalid A/A pair count")
            for value, expected in ((block["noise_bound_pct"], abs(change)),
                                    (pair["delta_ms"], delta), (pair["abs_delta_ms"], abs(delta)),
                                    (block["pair_delta_ms"][0], delta), (block["pair_abs_delta_ms"][0], abs(delta)),
                                    (pair["rel_pct"], change), (pair["a1_ms"], first[metric]),
                                    (pair["a2_ms"], second[metric])):
                if not _is_close(float(value), expected, tol=1e-6):
                    raise ValueError(f"{name}: A/A {label} differs from raw repeat")
            result[label + "_change_pct"] = change
    return result


def _verify_pair_telemetry(directory: Path, task: Mapping[str, Any], doc: Mapping[str, Any],
                           a: Mapping[str, Any], b: Mapping[str, Any]) -> None:
    pair = doc["sandwich_idle"]
    interval_ns = float(task["telemetry_policy"]["interval_ms"]) * 1e6
    requested_ns = float(task["calibration_parameters"]["sandwich_idle_s"]) * 1e9
    for side in ("pre", "post"):
        path = directory / f"idle_{side}.csv"
        mean, lo, hi = _mean_vdd_in_from_csv(path)
        _, samples = _load_csv_dicts(path)
        if (mean is None or not _is_close(float(pair[side + "_w"]), mean, tol=1e-6)
                or len(samples) != pair[side + "_n_samples"] or hi - lo < requested_ns - 2 * interval_ns):
            raise ValueError(f"invalid {side} idle trace")
        if side == "pre" and hi > min(a["t_begin_min_ns"], b["t_begin_min_ns"]):
            raise ValueError("pre idle overlaps measurement")
        if side == "post" and lo < max(a["t_end_max_ns"], b["t_end_max_ns"]):
            raise ValueError("post idle overlaps measurement")
    if not _is_close(float(pair["drift_w"]), pair["post_w"] - pair["pre_w"], tol=1e-6):
        raise ValueError("idle drift mismatch")
    path = directory / "observer_telemetry.csv"
    _, lo, hi = _mean_vdd_in_from_csv(path)
    if (doc["observer_telemetry_sha256"] != _sha256_file(path)
            or lo > b["t_begin_min_ns"] + interval_ns or hi < b["t_end_max_ns"] - interval_ns
            or lo >= b["t_end_max_ns"] or hi <= b["t_begin_min_ns"]):
        raise ValueError("B telemetry missing or not concurrent")
    if task["calibration_parameters"].get("observer_v2") and not doc["effective_parameters"]["virtual_clock"]:
        times = [int(x["t_mono_ns"]) for x in _load_csv_dicts(path)[1]]
        if (doc["passes"][1]["telemetry_status"] != "COMPLETED" or len(times) < 2
                or any(not 0 < y - x <= 2 * interval_ns for x, y in zip(times, times[1:])
                       if y >= b["t_begin_min_ns"] and x <= b["t_end_max_ns"])):
            raise ValueError("incomplete B telemetry during measurement")


def _rss_span(row: Mapping[str, str]) -> tuple[int, int]:
    """Parse CSV clock fields without losing nanoseconds to float conversion."""
    if any(not isinstance(row.get(k), str) or len(row[k]) > 19
           or not row[k].isascii() or not row[k].isdecimal() for k in ("t_mono_ns", "read_ns")):
        raise ValueError("invalid RSS read interval")
    start, length = int(row["t_mono_ns"]), int(row["read_ns"])
    if not 0 < start < start + length < 2**63:
        raise ValueError("invalid RSS read interval")
    return start, start + length


def _rss_window(rows: Sequence[Mapping[str, str]], begin: int, end: int) -> tuple[list[int], dict[str, int]]:
    """Independently recompute complete-read RSS values and coverage counts."""
    if type(begin) is not int or type(end) is not int or not 0 <= begin < end:
        raise ValueError("invalid RSS window")
    values = []
    partial = 0
    for row in rows:
        a, b = _rss_span(row)
        if begin <= a and b <= end:
            values.append(int(row["vm_rss_bytes"]))
        elif a < end and b > begin:
            partial += 1
    return values, dict(complete=len(values), partial=partial, outside=len(rows)-partial-len(values), invalid=0)


def recompute_pilot_task_summary(task_dir: Path | str, task: Mapping[str, Any]) -> dict[str, Any]:
    """Independently open raw ``.csv``/``.jsonl``/``.json`` files in ``task_dir`` and recompute metrics.

    Compares recomputed metrics directly against summary JSON files using pure stdlib math.
    """
    tdir = Path(task_dir)
    errors: list[str] = []
    recomputed: dict[str, Any] = {}
    exp_kind = str(task.get("experiment_kind") or "")
    expected_outputs = [Path(str(x)).name for x in (task.get("expected_outputs") or ())]
    planned_n = _expected_window_count_from_task(task)

    # ------------------------------------------------------------------
    # 1. Single-stream latency: per_window.csv
    # ------------------------------------------------------------------
    pw_path = tdir / "per_window.csv"
    if pw_path.is_file():
        try:
            _, pw_rows = _load_csv_dicts(pw_path)
            pw_stats = _compute_window_latency_stats(pw_rows)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"E_SUMMARY_RAW_MISMATCH: failed parsing per_window.csv: {exc}")
            pw_stats = None
        if pw_stats is not None:
            recomputed["per_window"] = pw_stats
            if pw_stats["overrun_col_mismatches"] > 0:
                errors.append(
                    f"E_SUMMARY_RAW_MISMATCH: per_window.csv has {pw_stats['overrun_col_mismatches']} overrun flag mismatches"
                )
            if planned_n is not None and exp_kind in ("functional_check", "observer_aa", "warmup_traj"):
                if pw_stats["n_win"] != planned_n:
                    errors.append(
                        f"E_SUMMARY_RAW_MISMATCH: per_window.csv n_win={pw_stats['n_win']} != planned {planned_n}"
                    )
            if exp_kind == "observer_aa" and ("repeat_per_window.csv" in expected_outputs or task.get("profile") == "pilot"):
                try:
                    recomputed["observer_aa"] = _verify_aa(tdir, task, pw_rows, pw_stats)
                except (ValueError, KeyError, IndexError, TypeError, OSError, ArithmeticError) as exc:
                    errors.append(f"E_SUMMARY_RAW_MISMATCH: A/A {exc}")
            pw_sha = _sha256_file(pw_path)
            for sname in (
                "warmup_verdict.json",
                "warmup_confirm.json",
                "slow_probe_summary.json",
                "functional_check.json",
                "timing.done.json",
                "pilot_result.json",
            ):
                sdoc = _load_json_dict(tdir / sname)
                if sdoc is not None:
                    _check_latency_against_doc(sdoc, sname, pw_stats, pw_sha, errors, tol=1e-4)

    # ------------------------------------------------------------------
    # 2. AB / BA paired latency: pair_A_per_window.csv + pair_B_per_window.csv
    # ------------------------------------------------------------------
    pa_path = tdir / "pair_A_per_window.csv"
    pb_path = tdir / "pair_B_per_window.csv"
    if pa_path.is_file() and pb_path.is_file():
        try:
            _, rows_a = _load_csv_dicts(pa_path)
            _, rows_b = _load_csv_dicts(pb_path)
            stats_a = _compute_window_latency_stats(rows_a)
            stats_b = _compute_window_latency_stats(rows_b)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"E_SUMMARY_RAW_MISMATCH: failed parsing pair CSVs: {exc}")
            rows_a, rows_b, stats_a, stats_b = [], [], None, None

        if stats_a is not None and stats_b is not None:
            slots_a = {int(round(float(r["execution_slot"]))) for r in rows_a if _parse_finite_float(r.get("execution_slot")) is not None}
            slots_b = {int(round(float(r["execution_slot"]))) for r in rows_b if _parse_finite_float(r.get("execution_slot")) is not None}
            if len(slots_a) != 1 or len(slots_b) != 1:
                errors.append(
                    f"E_SUMMARY_RAW_MISMATCH: pair execution_slot must be constant per leg (A={sorted(slots_a)}, B={sorted(slots_b)})"
                )
            slot_a = next(iter(slots_a)) if len(slots_a) == 1 else None
            slot_b = next(iter(slots_b)) if len(slots_b) == 1 else None

            if planned_n is not None:
                if stats_a["n_win"] != planned_n:
                    errors.append(
                        f"E_SUMMARY_RAW_MISMATCH: pair_A_per_window.csv n_win={stats_a['n_win']} != planned {planned_n}"
                    )
                if stats_b["n_win"] != planned_n:
                    errors.append(
                        f"E_SUMMARY_RAW_MISMATCH: pair_B_per_window.csv n_win={stats_b['n_win']} != planned {planned_n}"
                    )

            pair_doc: dict[str, Any] | None = None
            pair_doc_name = ""
            for sname in ("pair_summary.json", "confirm_summary.json", "pair_r2_summary.json", "pilot_result.json"):
                cand = _load_json_dict(tdir / sname)
                if cand is not None:
                    pair_doc = cand
                    pair_doc_name = sname
                    break

            order = str((pair_doc.get("order") if pair_doc else None) or task.get("order") or "").upper()
            if order != task.get("order") or order not in ("AB", "BA"):
                errors.append("E_SUMMARY_RAW_MISMATCH: AB/BA order differs from task")
            if "idle_pre.csv" in expected_outputs or task.get("profile") == "pilot":
                try:
                    _check_observer_leg(rows_a, task, "A")
                    _check_observer_leg(rows_b, task, "B")
                    _verify_pair_telemetry(tdir, task, pair_doc, stats_a, stats_b)
                except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
                    errors.append(f"E_SUMMARY_RAW_MISMATCH: AB/BA {exc}")
            if order in ("AB", "BA"):
                expected_slot_a, expected_slot_b = (1, 2) if order == "AB" else (2, 1)
                if slot_a != expected_slot_a or slot_b != expected_slot_b:
                    errors.append(
                        f"E_SUMMARY_RAW_MISMATCH: order={order} expects slots A={expected_slot_a}, B={expected_slot_b}, "
                        f"got A={slot_a}, B={slot_b}"
                    )
                a_end = stats_a["t_end_max_ns"]
                b_beg = stats_b["t_begin_min_ns"]
                b_end = stats_b["t_end_max_ns"]
                a_beg = stats_a["t_begin_min_ns"]
                if order == "AB" and a_end is not None and b_beg is not None and b_beg < a_end:
                    errors.append(
                        f"E_SUMMARY_RAW_MISMATCH: order=AB temporal violation: B.t_begin_ns ({b_beg}) < A.t_end_ns ({a_end})"
                    )
                if order == "BA" and b_end is not None and a_beg is not None and a_beg < b_end:
                    errors.append(
                        f"E_SUMMARY_RAW_MISMATCH: order=BA temporal violation: A.t_begin_ns ({a_beg}) < B.t_end_ns ({b_end})"
                    )
                if pair_doc is not None and "execution_sequence" in pair_doc:
                    exp_seq = ["A_off", "B_on"] if order == "AB" else ["B_on", "A_off"]
                    if list(pair_doc.get("execution_sequence") or []) != exp_seq:
                        errors.append(
                            f"E_SUMMARY_RAW_MISMATCH: {pair_doc_name}.execution_sequence="
                            f"{pair_doc.get('execution_sequence')!r} != {exp_seq!r}"
                        )

            a_mean = stats_a["mean_wall_ms"]
            a_p99 = stats_a["p99_wall_ms"]
            b_mean = stats_b["mean_wall_ms"]
            b_p99 = stats_b["p99_wall_ms"]
            delta_mean_pct = (
                100.0 * (b_mean / a_mean - 1.0)
                if (a_mean is not None and b_mean is not None and a_mean > 0.0)
                else None
            )
            delta_p99_pct = (
                100.0 * (b_p99 / a_p99 - 1.0)
                if (a_p99 is not None and b_p99 is not None and a_p99 > 0.0)
                else None
            )

            recomputed["observer_ab"] = {
                "order": order,
                "slot_a": slot_a,
                "slot_b": slot_b,
                "a": stats_a,
                "b": stats_b,
                "a_mean_ms": a_mean,
                "a_p99_ms": a_p99,
                "b_mean_ms": b_mean,
                "b_p99_ms": b_p99,
                "delta_mean_pct": delta_mean_pct,
                "delta_p99_pct": delta_p99_pct,
            }

            if pair_doc is not None:
                sha_a = _sha256_file(pa_path)
                sha_b = _sha256_file(pb_path)
                if pair_doc.get("pair_a_sha256") and pair_doc["pair_a_sha256"] != sha_a:
                    errors.append(f"E_SUMMARY_RAW_MISMATCH: {pair_doc_name}.pair_a_sha256 mismatch")
                if pair_doc.get("pair_b_sha256") and pair_doc["pair_b_sha256"] != sha_b:
                    errors.append(f"E_SUMMARY_RAW_MISMATCH: {pair_doc_name}.pair_b_sha256 mismatch")
                for key, expected_val in (
                    ("a_mean_ms", a_mean),
                    ("a_p99_ms", a_p99),
                    ("b_mean_ms", b_mean),
                    ("b_p99_ms", b_p99),
                    ("delta_mean_pct", delta_mean_pct),
                    ("delta_p99_pct", delta_p99_pct),
                ):
                    if expected_val is None or key not in pair_doc or pair_doc[key] is None:
                        continue
                    got = _parse_finite_float(pair_doc[key])
                    if got is None or not _is_close(got, expected_val, tol=1e-4):
                        errors.append(
                            f"E_SUMMARY_RAW_MISMATCH: {pair_doc_name}.{key}={pair_doc[key]!r} "
                            f"!= recomputed {expected_val:.6f}"
                        )

    # ------------------------------------------------------------------
    # 3. Power: ina_trace.csv, idle_pre.csv, idle_post.csv, sustained/1hz, cooldown
    # ------------------------------------------------------------------
    ina_path = tdir / "ina_trace.csv"
    idle_pre_path = tdir / "idle_pre.csv"
    idle_post_path = tdir / "idle_post.csv"
    idle_base_path = tdir / "idle_baseline_pre.csv"
    sust_path = tdir / "sustained_windows.csv"
    replay_path = tdir / "replay_1hz_windows.csv"
    cool_path = tdir / "cooldown.csv"

    if idle_base_path.is_file():
        ib_w, _, _ = _mean_vdd_in_from_csv(idle_base_path)
        recomputed["idle_baseline_pre"] = {"mean_vdd_in_w": ib_w}

    has_power_files = (
        exp_kind == "power_interval"
        or ina_path.is_file()
        or (exp_kind != "observer_ab" and (idle_pre_path.is_file() or idle_post_path.is_file()))
        or sust_path.is_file()
        or replay_path.is_file()
    )
    if has_power_files:
        power_doc: dict[str, Any] | None = None
        power_doc_name = ""
        for sname in ("confirm_power.json", "confirm_r2_power.json", "pilot_result.json"):
            cand = _load_json_dict(tdir / sname)
            if cand is not None:
                power_doc = cand
                power_doc_name = sname
                break

        is_legal_skip = bool(power_doc and power_doc.get("status") == "LEGAL_SKIP")

        idle_pre_w: float | None = None
        idle_post_w: float | None = None
        if idle_pre_path.is_file():
            idle_pre_w, _, _ = _mean_vdd_in_from_csv(idle_pre_path)
        if idle_post_path.is_file():
            idle_post_w, _, _ = _mean_vdd_in_from_csv(idle_post_path)

        ina_samples: list[tuple[int, float]] = []
        ina_phase_samples: dict[str, list[tuple[int, float]]] = {}
        if ina_path.is_file():
            _, ina_rows = _load_csv_dicts(ina_path)
            for r in ina_rows:
                t = _parse_finite_float(r.get("t_mono_ns"))
                p = _parse_finite_float(r.get("vdd_in_w"))
                if t is not None and p is not None:
                    pair = (int(round(t)), p)
                    ina_samples.append(pair)
                    ph = str(r.get("phase") or "").strip()
                    if ph:
                        ina_phase_samples.setdefault(ph, []).append(pair)
            if idle_pre_w is None and ina_phase_samples.get("idle_pre"):
                idle_pre_w = _mean([p for _, p in ina_phase_samples["idle_pre"]])
            if idle_post_w is None and ina_phase_samples.get("idle_post"):
                idle_post_w = _mean([p for _, p in ina_phase_samples["idle_post"]])

        baseline_drift_w = (
            (idle_post_w - idle_pre_w)
            if (idle_pre_w is not None and idle_post_w is not None)
            else None
        )

        cooldown_s: float | None = None
        if cool_path.is_file():
            _, cool_rows = _load_csv_dicts(cool_path)
            elaps = [_parse_finite_float(r.get("elapsed_s")) for r in cool_rows]
            elaps_f = [v for v in elaps if v is not None]
            if elaps_f:
                cooldown_s = max(elaps_f)
        elif ina_phase_samples.get("cooldown"):
            cts = [t for t, _ in ina_phase_samples["cooldown"]]
            if len(cts) >= 2:
                cooldown_s = (max(cts) - min(cts)) / 1e9

        steady_window_count: int | None = None
        mean_steady_power_w: float | None = None
        trapezoid_total_mj: float | None = None
        legacy_total_mj: float | None = None
        trapezoid_inc_mj: float | None = None
        legacy_inc_mj: float | None = None
        cadence_ok: bool | None = None

        steady_rows = []
        if sust_path.is_file():
            _, srows = _load_csv_dicts(sust_path)
            steady_rows = [r for r in srows if _truthy_cell(r.get("in_steady"))]
            if steady_rows:
                steady_window_count = len(steady_rows)
                walls = [_parse_finite_float(r.get("wall_ms")) for r in steady_rows]
                walls_f = [w for w in walls if w is not None]
                t0_ns = int(round(float(steady_rows[0]["t_begin_ns"])))
                t1_ns = int(round(float(steady_rows[-1]["t_end_ns"])))
                integ = _trapezoid_power_integral(ina_samples, t0_ns, t1_ns)
                if integ is not None and walls_f:
                    area_j, mean_p = integ
                    dur_s = (t1_ns - t0_ns) / 1e9
                    mean_wall_ms = _mean(walls_f)
                    mean_steady_power_w = mean_p
                    trapezoid_total_mj = 1000.0 * area_j / steady_window_count
                    legacy_total_mj = mean_p * mean_wall_ms
                    if idle_pre_w is not None and idle_post_w is not None:
                        idle_mean_w = 0.5 * (idle_pre_w + idle_post_w)
                        trapezoid_inc_mj = 1000.0 * (area_j - idle_mean_w * dur_s) / steady_window_count
                        legacy_inc_mj = (mean_p - idle_mean_w) * mean_wall_ms

        elif replay_path.is_file():
            _, rrows = _load_csv_dicts(replay_path)
            if is_legal_skip:
                if len(rrows) != 0:
                    errors.append(
                        f"E_SUMMARY_RAW_MISMATCH: LEGAL_SKIP replay_1hz_windows.csv expected 0 data rows, got {len(rrows)}"
                    )
                if power_doc is not None and not str(power_doc.get("legal_skip_reason") or "").strip():
                    errors.append(
                        f"E_SUMMARY_RAW_MISMATCH: {power_doc_name} LEGAL_SKIP missing non-empty legal_skip_reason"
                    )
                cadence_ok = True
                steady_window_count = 0
            elif rrows:
                cadence_ok = True
                for idx, r in enumerate(rrows):
                    w = _parse_finite_float(r.get("wall_ms"))
                    sl = _parse_finite_float(r.get("sleep_s"))
                    per = _parse_finite_float(r.get("period_actual_s"))
                    if w is None or sl is None or per is None or sl < 0.0 or per <= 0.0:
                        cadence_ok = False
                        errors.append(
                            f"E_SUMMARY_RAW_MISMATCH: replay_1hz_windows.csv row {idx} invalid cadence values"
                        )
                        break
                    if "overrun" in r and str(r["overrun"]).strip() != "":
                        if _truthy_cell(r["overrun"]) != (w >= 1000.0):
                            cadence_ok = False
                            errors.append(
                                f"E_SUMMARY_RAW_MISMATCH: replay_1hz_windows.csv row {idx} overrun flag mismatch"
                            )
                            break
                    elapsed = float(r["elapsed_s"])
                    if elapsed + 1e-6 < w / 1000.0 or not _is_close(sl, max(0.0, 1.0 - elapsed), tol=1e-6):
                        errors.append(f"E_SUMMARY_RAW_MISMATCH: invalid 1 Hz sleep at {idx}")
                    if per < 1.0 - 1e-6 or per + 1e-6 < sl + elapsed:
                        errors.append(f"E_SUMMARY_RAW_MISMATCH: invalid 1 Hz period at {idx}")
                    if idx and int(r["t_begin_ns"]) - int(rrows[idx-1]["t_begin_ns"]) < 990_000_000:
                        errors.append(f"E_SUMMARY_RAW_MISMATCH: 1 Hz catch-up at {idx}")
                if planned_n and len(rrows) != planned_n:
                    errors.append("E_SUMMARY_RAW_MISMATCH: replay count differs from plan")
                steady_rows = [r for r in rrows if _truthy_cell(r.get("in_steady"))]
                if not steady_rows:
                    errors.append("E_SUMMARY_RAW_MISMATCH: no steady replay windows")
            if not is_legal_skip and steady_rows:
                steady_window_count = len(steady_rows)
                walls_f = [v for v in (_parse_finite_float(r.get("wall_ms")) for r in steady_rows) if v is not None]
                t0_ns = int(round(float(steady_rows[0]["t_begin_ns"])))
                last_begin = int(round(float(steady_rows[-1]["t_begin_ns"])))
                last_end = int(round(float(steady_rows[-1]["t_end_ns"])))
                t1_ns = max(last_begin + 1_000_000_000, last_end)
                integ = _trapezoid_power_integral(ina_samples, t0_ns, t1_ns)
                if integ is not None and walls_f:
                    area_j, mean_p = integ
                    dur_s = (t1_ns - t0_ns) / 1e9
                    mean_wall_ms = _mean(walls_f)
                    mean_steady_power_w = mean_p
                    trapezoid_total_mj = 1000.0 * area_j / steady_window_count
                    legacy_total_mj = mean_p * mean_wall_ms
                    if idle_pre_w is not None and idle_post_w is not None:
                        idle_mean_w = 0.5 * (idle_pre_w + idle_post_w)
                        trapezoid_inc_mj = 1000.0 * (area_j - idle_mean_w * dur_s) / steady_window_count
                        legacy_inc_mj = (mean_p - idle_mean_w) * mean_wall_ms

        if exp_kind == "power_interval" and not is_legal_skip:
            if trapezoid_total_mj is None or legacy_inc_mj is None or not steady_window_count:
                errors.append("E_SUMMARY_RAW_MISMATCH: incomplete steady interval, INA coverage or baseline")
            interval_ms = (task.get("telemetry_policy") or {}).get("interval_ms")
            if interval_ms:
                gap = max(4 * float(interval_ms) * 1e6, 0.5e9)
                if any(not 0 < b[0] - a[0] <= gap for a, b in zip(ina_samples, ina_samples[1:])):
                    errors.append("E_SUMMARY_RAW_MISMATCH: INA sample gap")
        recomputed["power"] = {
            "legal_skip": is_legal_skip,
            "idle_pre_w": idle_pre_w,
            "idle_post_w": idle_post_w,
            "baseline_drift_w": baseline_drift_w,
            "mean_steady_power_w": mean_steady_power_w,
            "steady_window_count": steady_window_count,
            "legacy_energy_mj_per_win": legacy_total_mj,
            "trapezoid_energy_mj_per_win": trapezoid_total_mj,
            "legacy_increment_mj_per_win": legacy_inc_mj,
            "trapezoid_increment_mj_per_win": trapezoid_inc_mj,
            "cooldown_s": cooldown_s,
            "cadence_ok": cadence_ok,
        }

        if power_doc is not None and not is_legal_skip:
            # Support summary fields either at top-level or nested under power_doc["power"]
            p_sources: list[tuple[str, Mapping[str, Any]]] = [(power_doc_name, power_doc)]
            if isinstance(power_doc.get("power"), Mapping):
                p_sources.append((f"{power_doc_name}.power", power_doc["power"]))
            for prefix, pmap in p_sources:
                energy_basis = str(pmap.get("energy_basis") or "total").lower()
                exp_leg = legacy_inc_mj if energy_basis == "increment" else legacy_total_mj
                exp_trap = trapezoid_inc_mj if energy_basis == "increment" else trapezoid_total_mj
                for field_name, exp_val in (
                    ("idle_pre_w", idle_pre_w),
                    ("idle_post_w", idle_post_w),
                    ("baseline_drift_w", baseline_drift_w),
                    ("legacy_energy_mj_per_win", exp_leg),
                    ("trapezoid_energy_mj_per_win", exp_trap),
                    ("legacy_total_mj_per_window", legacy_total_mj),
                    ("total_mj_per_window", trapezoid_total_mj),
                    ("legacy_increment_mj_per_window", legacy_inc_mj),
                    ("increment_mj_per_window", trapezoid_inc_mj),
                    ("cooldown_s", cooldown_s),
                ):
                    if exp_val is None or field_name not in pmap or pmap[field_name] is None:
                        continue
                    got = _parse_finite_float(pmap[field_name])
                    if got is None or not _is_close(got, exp_val, tol=1e-3):
                        errors.append(
                            f"E_SUMMARY_RAW_MISMATCH: {prefix}.{field_name}={pmap[field_name]!r} "
                            f"!= recomputed {exp_val:.6f}"
                        )
                if (
                    steady_window_count is not None
                    and "steady_window_count" in pmap
                    and pmap["steady_window_count"] is not None
                    and pmap["steady_window_count"] != steady_window_count
                ):
                    errors.append(
                        f"E_SUMMARY_RAW_MISMATCH: {prefix}.steady_window_count={pmap['steady_window_count']!r} "
                        f"!= recomputed {steady_window_count}"
                    )

    # ------------------------------------------------------------------
    # 4. Memory: rss_trace.csv, phase_events.jsonl, memory_startup_row.json
    # ------------------------------------------------------------------
    rss_path = tdir / "rss_trace.csv"
    pe_path = tdir / "phase_events.jsonl"
    ms_path = tdir / "memory_startup_row.json"

    if rss_path.is_file():
        _, rss_rows = _load_csv_dicts(rss_path)
        n_rows = len(rss_rows)
        if n_rows <= 0:
            errors.append("E_SUMMARY_RAW_MISMATCH: rss_trace.csv has 0 data rows")

        phase_events: list[dict[str, Any]] = []
        if pe_path.is_file():
            try:
                phase_events = [
                    _loads_strict_json(ln)
                    for ln in pe_path.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
            except ValueError as exc:
                errors.append(f"E_SUMMARY_RAW_MISMATCH: failed parsing phase_events.jsonl: {exc}")

        if exp_kind in ("memory_startup", "empty_shell") and (pe_path.is_file() or "phase_events.jsonl" in expected_outputs):
            seen_phases = {str(e.get("phase")) for e in phase_events if isinstance(e, Mapping)}
            missing_phases = [ph for ph in REQUIRED_MEMORY_PHASES if ph not in seen_phases]
            if missing_phases:
                errors.append(
                    f"E_ARTIFACT_MISSING_PHASE: phase_events.jsonl missing required phases {missing_phases}"
                )

        hwms = [
            int(round(v))
            for v in (_parse_finite_float(r.get("vm_hwm_bytes")) for r in rss_rows)
            if v is not None
        ]
        rss_vals_all = [
            (int(round(t)), int(round(v)), str(r.get("boundary_phase") or "").strip())
            for r in rss_rows
            if (t := _parse_finite_float(r.get("t_mono_ns"))) is not None
            and (v := _parse_finite_float(r.get("vm_rss_bytes"))) is not None
        ]
        vm_hwm_bytes = max(hwms) if hwms else None

        # Only full reads count. Boundary tags can lag events by one sampling
        # interval and must never substitute for the monotonic event timestamps.
        ev_t: dict[str, int] = {}
        for ev in phase_events:
            ev_t.setdefault(str(ev["phase"]), ev["t_mono_ns"])
        startup_vals: list[int] = []
        steady_vals: list[int] = []
        if exp_kind in ("memory_startup", "empty_shell"):
            startup_vals, startup_counts = _rss_window(rss_rows, 0, ev_t["ready_for_input"])
            steady_vals, steady_counts = _rss_window(rss_rows, ev_t["steady_start"], ev_t["pre_exit"])
            if not startup_vals or not steady_vals:
                errors.append("E_SUMMARY_RAW_MISMATCH: missing complete startup or steady read")

        steady_rss_median_bytes = _quantile_r7(steady_vals, 0.5) if steady_vals else None
        sampled_rss_max_bytes = max((v for _, v, _ in rss_vals_all), default=None)

        recomputed["memory"] = {
            "n_rows": n_rows,
            "vm_hwm_bytes": vm_hwm_bytes,
            "sampled_rss_max_bytes": sampled_rss_max_bytes,
            "startup_sampled_max_bytes": max(startup_vals, default=None),
            "startup_max_is_sampling_lower_bound": True,
            "steady_rss_p95_bytes": _quantile_r7(steady_vals, .95) if steady_vals else None,
            "steady_rss_median_bytes": steady_rss_median_bytes,
            "phases_present": sorted({str(e.get("phase")) for e in phase_events if isinstance(e, Mapping) and "phase" in e}),
        }

        ms_doc = _load_json_dict(ms_path)
        if ms_doc is not None:
            if exp_kind in ("memory_startup", "empty_shell") and (tdir / "pilot_result.json").is_file():
                analysis = ms_doc["trace_analysis"]
                steady = analysis["steady_state"]
                packed = ms_doc["memory_startup_row"]
                available = [int(r["mem_available_bytes"]) for r in rss_rows]
                for field in ("torch_cuda_allocated", "torch_cuda_reserved", "torch_cuda_allocated_peak",
                              "torch_cuda_reserved_peak", "device_free", "trt_context_requested"):
                    v = ms_doc["device_fields"].get(field)
                    if ((v is not None and (type(v) is not int or v < 0))
                            or packed[field+"_bytes"] != ("" if v is None else v)):
                        errors.append(f"E_SUMMARY_RAW_MISMATCH: inconsistent device measurement {field}")
                if (analysis["startup_coverage"] != startup_counts or analysis["steady_coverage"] != steady_counts
                        or not startup_vals or not steady_vals
                        or analysis["ok"] is not True or analysis["failures"]
                        or analysis["mem_available_min_bytes"] != min(available)
                        or packed["mem_available_min_bytes"] != min(available)
                        or packed["vmhwm_final_bytes"] != vm_hwm_bytes
                        or packed["sampled_rss_max_bytes"] != sampled_rss_max_bytes
                        or analysis["startup_max_is_sampling_lower_bound"] is not True
                        or analysis["startup_sampled_max_bytes"] != max(startup_vals)
                        or analysis["sampled_rss_max_bytes"] != sampled_rss_max_bytes
                        or analysis["vmhwm_final_bytes"] != int(rss_rows[-1]["vm_hwm_bytes"])
                        or steady["n_samples"] != len(steady_vals)
                        or steady["rss_median_bytes"] != steady_rss_median_bytes
                        or steady["rss_p95_bytes"] != _quantile_r7(steady_vals, .95)
                        or packed["peak_is_sampling_lower_bound"] != 1
                        or packed["startup_sampled_rss_max_bytes"] != max(startup_vals)
                        or packed["steady_rss_median_bytes"] != round(steady_rss_median_bytes)
                        or packed["steady_rss_p95_bytes"] != round(_quantile_r7(steady_vals, .95))):
                    errors.append("E_SUMMARY_RAW_MISMATCH: complete-read memory statistics")
            rss_sha = _sha256_file(rss_path)
            if ms_doc.get("rss_trace_sha256") and ms_doc["rss_trace_sha256"] != rss_sha:
                errors.append("E_SUMMARY_RAW_MISMATCH: memory_startup_row.json rss_trace_sha256 mismatch")
            if pe_path.is_file() and ms_doc.get("phase_events_sha256"):
                if ms_doc["phase_events_sha256"] != _sha256_file(pe_path):
                    errors.append("E_SUMMARY_RAW_MISMATCH: memory_startup_row.json phase_events_sha256 mismatch")
            if "n_rows" in ms_doc and ms_doc["n_rows"] != n_rows:
                errors.append(
                    f"E_SUMMARY_RAW_MISMATCH: memory_startup_row.json n_rows={ms_doc['n_rows']!r} != raw {n_rows}"
                )
            if vm_hwm_bytes is not None:
                for hkey in ("vm_hwm_bytes", "vmhwm_final_bytes"):
                    if hkey in ms_doc and ms_doc[hkey] is not None:
                        got = _parse_finite_float(ms_doc[hkey])
                        if got is None or abs(got - vm_hwm_bytes) > 1.0:
                            errors.append(
                                f"E_SUMMARY_RAW_MISMATCH: memory_startup_row.json {hkey}={ms_doc[hkey]!r} "
                                f"!= recomputed {vm_hwm_bytes}"
                            )
            if steady_rss_median_bytes is not None and "steady_rss_median_bytes" in ms_doc and ms_doc["steady_rss_median_bytes"] is not None:
                got = _parse_finite_float(ms_doc["steady_rss_median_bytes"])
                if got is None or abs(got - steady_rss_median_bytes) > 1.0:
                    errors.append(
                        f"E_SUMMARY_RAW_MISMATCH: memory_startup_row.json steady_rss_median_bytes="
                        f"{ms_doc['steady_rss_median_bytes']!r} != recomputed {steady_rss_median_bytes:.1f}"
                    )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "recomputed": recomputed,
    }


# ---------------------------------------------------------------------------
# Whole-task directory validation (all expected outputs + anti-cloning + recompute)
# ---------------------------------------------------------------------------


def _check_rss_process(rows: Sequence[Mapping[str, str]], pid: int, ticks: int,
                       interval_ms: float, *, synthetic_cpu: bool = False) -> None:
    """Check the raw clock and binding independently of the collector's summary."""
    if not rows or type(pid) is not int or type(ticks) is not int or min(pid, ticks) <= 0:
        raise ValueError("invalid process identity or empty trace")
    previous = None
    for i, row in enumerate(rows):
        t, _ = _rss_span(row)
        if (int(row["pid"]) != pid or int(row["start_ticks"]) != ticks
                or row["pid_ok"] != "1" or row["proc_gone"] != "0"
                or float(row["requested_interval_ms"]) != interval_ms
                or (previous is not None and t <= previous)):
            raise ValueError("invalid process binding, time or sampling interval")
        if not synthetic_cpu:
            if row["final_read"] != str(int(i == len(rows)-1)):
                raise ValueError("missing or repeated terminal RSS read")
            if previous is not None and row["final_read"] == "0":
                if float(row["actual_interval_ms"]) != (t - previous) / 1e6:
                    raise ValueError("RSS interval disagrees with raw clock")
        previous = t


def _verify_pulse_trace(tdir: Path, doc: Mapping[str, Any], task: Mapping[str, Any], cpu: bool) -> None:
    _, trace = _load_csv_dicts(tdir / "rss_trace.csv")
    eff = doc["effective_parameters"]
    simulated = doc["execution_env"] == "simulation"
    size = doc["pulse_mib"] * 1024**2
    if len(trace) != eff["rss_n_rows"] or not trace:
        raise ValueError("pulse RSS row count")
    holds = [(h, r) for h in doc["durations_ms"] for r in range(doc["repeats"])]
    if not cpu:
        iv = eff["sample_interval_ms"]
        if (iv != task.get("telemetry_policy", {}).get("interval_ms", iv)
                or eff["child_exit_code"] != 0 or doc["coverage_errors"]):
            raise ValueError("GPU sampling parameters or coverage failure")
        _check_rss_process(trace, eff["child_pid"], eff["start_ticks"], iv)
        previous = 0
        for index, pulse in enumerate(doc["gpu_pulses"]):
            if (pulse["hold_ms"], pulse["repeat_index"]) != holds[index] or pulse["size_bytes"] != size:
                raise ValueError("GPU pulse identity")
            before = pulse["allocated_before_bytes"]
            observed = pulse["allocated_during_bytes"] - before
            peak = pulse["max_allocated_during_bytes"] - before
            if (abs(observed - size) > .05 * size or peak < observed
                    or pulse["observed_delta_bytes"] != observed or pulse["peak_delta_bytes"] != peak
                    or abs(pulse["allocated_after_del_bytes"] - before) > 1024**2
                    or abs(pulse["allocated_after_release_bytes"] - before) > 1024**2):
                raise ValueError("GPU allocator counters or release")
            if simulated:
                if pulse["adapter"] != "simulated_gpu":
                    raise ValueError("wrong fixture pulse adapter")
                continue  # offline adapter has no real device residency window
            if (pulse["adapter"] != "torch_cuda" or pulse["device_info"]["cuda_available"] is not True
                    or not previous < pulse["t_pre_idle_ns"] < pulse["t_alloc_ns"] < pulse["t_hold_ns"]
                    < pulse["t_release_ns"] < pulse["t_release_done_ns"] < pulse["t_post_idle_end_ns"]):
                raise ValueError("invalid CUDA pulse chronology or adapter")
            previous = pulse["t_post_idle_end_ns"]
            for start, end, duration in (("t_pre_idle_ns", "t_alloc_ns", "pre_idle_ms"),
                                         ("t_hold_ns", "t_release_ns", "hold_ms"),
                                         ("t_release_done_ns", "t_post_idle_end_ns", "post_idle_ms")):
                samples, counts = _rss_window(trace, pulse[start], pulse[end])
                if (not samples or pulse[end]-pulse[start] < pulse[duration]*1e6
                        or doc["coverage_by_pulse"][index][start] != counts):
                    raise ValueError(f"GPU pulse {index} incomplete {start} read coverage")
        return

    groups: dict[int, list[dict[str, str]]] = {}
    for row in trace:
        groups.setdefault(int(row["pid"]), []).append(row)
    ivs = doc["candidate_intervals_ms"]
    expected = [(iv, h, r) for iv in ivs for h, r in holds]
    if len(groups) != len(expected) or len(doc["cpu_pulses"]) != len(expected):
        raise ValueError("CPU pulse count or duplicate process")
    candidates = set(ivs)
    for p, identity in zip(doc["cpu_pulses"], expected):
        iv, hold, _ = identity
        if (p["interval_ms"], p["hold_ms"], p["repeat_index"]) != identity or p["expected_bytes"] != size:
            raise ValueError("CPU pulse identity")
        rows = groups.pop(p["pid"])
        _check_rss_process(rows, p["pid"], p["start_ticks"], iv, synthetic_cpu=simulated)
        if not simulated and (p["child_exit_code"] != 0 or p["final_ack"] is not True):
            raise ValueError("CPU pulse exit confirmation")
        t = p["event_times_ns"]
        if not (t["interpreter_ready"] < t["pulse_alloc_begin"] < t["pulse_hold_begin"]
                < t["pulse_release"] <= t["pulse_release_done"] < t["pre_exit"]
                and t["pulse_release"] - t["pulse_hold_begin"] >= hold * 1e6):
            raise ValueError("CPU pulse chronology")
        pre, baseline_counts = _rss_window(rows, t["interpreter_ready"], t["pulse_alloc_begin"])
        held, hold_counts = _rss_window(rows, t["pulse_hold_begin"], t["pulse_release"])
        post, post_counts = _rss_window(rows, t["pulse_release_done"], t["pre_exit"])
        if (len(pre) < 2 or not post or max(pre)-min(pre) > size*.05
                or p["coverage"] != dict(baseline=baseline_counts, hold=hold_counts, post=post_counts)):
            raise ValueError("CPU pulse blank, coverage or post-release reads")
        base = _quantile_r7(pre, .5)
        change = _quantile_r7(held, .5) - base if held else None
        peak = max(held) - base if held else None
        detected = peak is not None and peak >= .8 * size
        if (p["detected"] is not detected or p["baseline_rss_bytes"] != base
                or p["observed_increment_bytes"] != change or p["n_samples_in_window"] != len(held)
                or p["peak_error_bytes"] != (peak - size if held else None)
                or p["increment_bias_pct"] != (100.0 * (change - size) / size if held else None)):
            raise ValueError("CPU pulse measurements do not match complete reads")
        if hold == min(doc["durations_ms"]) and (not detected or abs(change - size) > .05 * size):
            candidates.discard(iv)
    if not candidates or doc["selected_interval_ms"] != max(candidates):
        raise ValueError("CPU interval not supported by complete reads")


def verify_resolution_block(block: Mapping[str, Any], size: int, repeats: int) -> None:
    """Derive the probe from the raw clock reads, not the reported P95s."""
    ticks = block["tick_samples_ns"]
    if (len(ticks) != 201 or any(type(v) is not int or v < 0 for v in ticks)
            or any(y < x for x, y in zip(ticks, ticks[1:]))
            or min((y-x for x,y in zip(ticks,ticks[1:]) if y > x), default=None) != block["clock_tick_ns"]):
        raise ValueError("invalid timing resolution tick series")
    last = ticks[-1]
    groups = []
    for field in ("empty_bounds_ns", "a_bounds_ns", "b_bounds_ns"):
        pairs = block[field]
        if len(pairs) != repeats:
            raise ValueError("missing resolution repetition")
        values = []
        for a, b in pairs:
            if type(a) is not int or type(b) is not int or not last <= a < b:
                raise ValueError("bad resolution boundary")
            last = b
            values.append((b-a)/size/1e6)
        groups.append(values)
    empty, left, right = groups
    delta = [abs(x-y) for x,y in zip(left,right)]
    for raw, key, p95 in ((empty, "empty_per_window_ms", "empty_p95_ms"),
                          (delta, "repeat_abs_diff_ms", "repeat_abs_diff_p95_ms")):
        if (raw != block[key] or not _is_close(block[p95], _quantile_r7(raw, .95), tol=1e-12)):
            raise ValueError("resolution raw sample mismatch")


def is_p3_v25(task: Mapping[str, Any]) -> bool:
    """Keep older P3 and other exploratory pilots on their original path."""
    return task.get("phase") == "P3" and str(task.get("task_id", "")).startswith("15W__P3__v25_")


def _verify_p3_memory_indices(events, win):
    """A cold first prediction, a separate seed, then contiguous steady predictions."""
    phases = ["ready_for_input", "x_cold_reset", "first_window_start", "first_window_end",
              "x_warmup_start", "x_warmup_end", "x_steady_seed", "steady_start",
              "x_active_end", "pre_exit"]
    selected = [e for e in events if e["phase"] in phases or e["phase"] in ("x_predict_start", "x_predict_end")]
    expected = phases[:8] + ["x_predict_start", "x_predict_end"] * (win["count"] - 1) + phases[8:]
    if ([e["phase"] for e in selected] != expected
            or any(a["t_mono_ns"] > b["t_mono_ns"] for a, b in zip(selected, selected[1:]))):
        raise ValueError("P3 cold/steady phase sequence")
    for i in (1, 2, 3, 6):
        detail = selected[i]["detail"]
        if (detail["window_idx"] != win["start"]
                or (i in (1, 6) and detail["frontend_kind"] != "q3_scm")):
            raise ValueError("P3 cold/seed window")
    for i, event in enumerate(selected[8:-2]):
        seq = 1 + i // 2
        if (event["detail"]["seq_idx"] != seq
                or event["detail"]["window_idx"] != (win["start"] + seq) % 700):
            raise ValueError("P3 steady prediction window")


def _verify_warmup_wraps(raw, win):
    start = win.get("start", 0)
    if len(raw) != win["count"] or any(
            int(w["wrap_flag"]) != int(i > 0 and (start + i) % 700 == 0) for i, w in enumerate(raw)):
        raise ValueError("warmup wraps")


def _verify_p3_prefill(raw, worker, config_id, physical):
    frontend = "q3_scm" if config_id == "cpk_Q3_sparse" else "ld_native"
    events = worker["prefill_events"]
    expected = [(i, int(w["window_idx"])) for i, w in enumerate(raw)
                if frontend == "q3_scm" and (i == 0 or int(w["wrap_flag"]))]
    if (worker["frontend_kind"] != frontend
            or [(e["seq_idx"], e["window_idx"]) for e in events] != expected):
        raise ValueError("P3 first/wrap prefill identity")
    for event in events:
        i, a, b = event["seq_idx"], event["begin_ns"], event["end_ns"]
        if (type(a) is not int or type(b) is not int or not 0 < a < b
                or (physical and (b > int(raw[i]["t_begin_ns"]) or (i and a < int(raw[i-1]["t_end_ns"]))))):
            raise ValueError("P3 prefill overlaps timing")


def _verify_p3_warmup(task, result, verdict, raw, freq):
    effective, win, tel = result["effective_parameters"], task["window_indices"], task["telemetry_policy"]
    if (effective != verdict["effective_parameters"] or effective["window_start"] != win["start"]
            or effective["window_count"] != win["count"] or effective["actual_windows"] != len(raw)
            or effective["warmup_windows"] != 0 or effective["warmup_min_seconds"] != 0
            or effective["interval_ms"] != tel["interval_ms"] or effective["n_freq_samples"] != len(freq)
            or effective["config_id"] != task["config_id"] or effective["backend"] != task["backend"]
            or effective["loader_variant"] != task["loader"] or effective["observer"] != tel["observer"]
            or effective["record_tegrastats"] != tel["record_tegrastats"]
            or any(verdict[k] != effective[k] for k in
                   ("window_start", "window_count", "warmup_windows", "warmup_min_seconds"))):
        raise ValueError("P3 warmup parameters")
    if result["fixture_mode"]:
        return
    worker = verdict["worker"]
    if (worker["worker_pid"] != effective["worker_pid"] or worker["backend"] != task["backend"]
            or worker["loader_variant"] != task["loader"] or worker["n_win"] != len(raw)
            or worker["warmup_executed"] != 0 or worker["warmup_bounds_ns"] != []):
        raise ValueError("P3 warmup worker")
    _verify_p3_prefill(raw, worker, task["config_id"], not effective["virtual_clock"])
    if effective["virtual_clock"]:
        return
    tegra = result["tegrastats_exit"]
    if (type(worker["start_ticks"]) is not int or worker["precision_info"]["torch_num_threads"] != 1
            or worker["observer"] != "on" or tel["record_ina"] is not True
            or worker["observer_sources"] != ["ina3221", "gpu_freq", "cpu_freq", "tj", "fan"]
            or worker["observer_rails"] != ["VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"]
            or worker["telemetry_start_status"] != "STARTED" or worker["telemetry_status"] != "COMPLETED"
            or not worker["file_sha256s"]["telemetry/samples.csv"]
            or tegra["argv"] != ["stdbuf", "-oL", "tegrastats", "--interval", str(int(tel["interval_ms"]))]
            or tegra["errors"] or tegra["exit_code"] not in (0, -15) or tegra["valid_lines"] < 2
            or not tegra["raw_sha256"] or not tegra["receipt_sha256"]):
        raise ValueError("P3 warmup telemetry or worker identity")


def _verify_p1_execution(directory, task, result, docs):
    """Bind worker lifecycle, the frozen protocol and the observed measurements."""
    kind, backend = task["experiment_kind"], task["backend"]
    effective = result["effective_parameters"]
    warm, win = task["warmup_policy"], task["window_indices"]
    physical = not result["fixture_mode"] and not effective["virtual_clock"]
    if (effective["backend"] != backend or effective["config_id"] != task["config_id"]
            or effective["loader_variant"] != task["loader"] or effective["window_start"] != win["start"]
            or effective["warmup_windows"] != warm["windows"]
            or effective["warmup_min_seconds"] != warm["min_seconds"]):
        raise ValueError("P1 task parameters differ")
    def verify_threads(info):
        if physical and info.get("torch_num_threads") != (4 if backend == "cpu4" else 1):
            raise ValueError("P1 effective threads")
    if kind == "observer_aa":
        done = docs["timing.done.json"]
        workers = done["passes"]
        if len(workers) != 2 or effective["observer"] != "off":
            raise ValueError("incomplete AA")
        seen = set()
        for n, (worker, name) in enumerate(zip(workers, ("per_window.csv", "repeat_per_window.csv")), 1):
            pid = worker["worker_pid"]
            if (worker["observer"] != "off" or worker["backend"] != backend or worker["loader_variant"] != task["loader"]
                    or pid != effective[f"a{n}_pid"] or worker["warmup_executed"] < warm["windows"]):
                raise ValueError("AA worker mismatch")
            if physical:
                verify_threads(worker["precision_info"])
                bounds = worker["warmup_bounds_ns"]
                _, windows = _load_csv_dicts(directory / name)
                if (type(worker["start_ticks"]) is not int or pid in seen
                        or len(bounds) != worker["warmup_executed"] or not bounds
                        or any(type(x) is not int or type(y) is not int or x >= y for x,y in bounds)
                        or any(b > c for (_,b),(c,_) in zip(bounds,bounds[1:]))
                        or bounds[-1][1] > int(windows[0]["t_begin_ns"])
                        or bounds[-1][1]-bounds[0][0] < warm["min_seconds"]*1e9):
                    raise ValueError("AA repeated identity or invalid warmup")
                seen.add(pid)
    elif kind == "timing_resolution":
        probe = docs["timing_resolution_probe.json"]
        if (probe["query_count"] != win["count"] or probe["timer"] != "perf_counter_ns"
                or probe["worker_pid"] != effective["worker_pid"]):
            raise ValueError("retrieval probe identity")
        if not result["fixture_mode"]:
            verify_threads(probe["precision_info"])
            a,b = probe["warmup_span_ns"]
            if (probe["warmup_executed"] < warm["windows"] or type(probe["start_ticks"]) is not int
                    or probe["synchronize_cuda"] is not backend.startswith("gpu")
                    or (physical and b-a < warm["min_seconds"]*1e9)):
                raise ValueError("retrieval warmup or CUDA sync")
    elif kind == "memory_startup":
        doc = docs["memory_startup_row.json"]
        _, preds = _load_csv_dicts(directory / "prediction_check.csv")
        if len(preds) != win["count"] or effective["window_count"] != len(preds):
            raise ValueError("prediction count mismatch")
        if physical:
            verify_threads(doc["precision_info"])
            events = [_loads_strict_json(line) for line in (directory/"phase_events.jsonl").read_text().splitlines()]
            events_by_phase = {e["phase"]: e for e in events}
            times = [events_by_phase[k]["t_mono_ns"] for k in ("first_window_end", "x_warmup_start",
                     "x_warmup_end", "steady_start", "x_active_end", "pre_exit")]
            if (times != sorted(times) or times[2]-times[1] < warm["min_seconds"]*1e9
                    or events_by_phase["x_warmup_end"]["detail"]["windows"] < warm["windows"]
                    or doc["precision_info"]["process_identity"]["pid"] != doc["pid"]
                    or doc["precision_info"]["process_identity"]["start_ticks"] != doc["start_ticks"]):
                raise ValueError("cold output must precede warmup and steady sampling")
            _, raw_samples = _load_csv_dicts(directory / "rss_trace.csv")
            active, _ = _rss_window(raw_samples, times[3], times[4])
            if not active or doc["trace_analysis"]["active_burst"] != {
                "duration_ns": times[4] - times[3], "post_burst_ns": times[5] - times[4],
                "complete": len(active), "rss_median_bytes": _quantile_r7(active, 0.5),
                "rss_p95_bytes": _quantile_r7(active, 0.95),
            }:
                raise ValueError("missing or inconsistent active inference samples")
            for suffix in ("start", "end"):
                if [e["detail"]["seq_idx"] for e in events if e["phase"] == "x_predict_"+suffix] != list(range(1,len(preds))):
                    raise ValueError("steady prediction trace")
            if backend in ("gpu_static", "trt_accel") or (is_p3_v25(task) and backend == "gpu_native"):
                for stage in ("ready", "first", "warm", "end"):
                    detail = events_by_phase["x_device_"+stage]["detail"]
                    for key in ("torch_cuda_allocated", "torch_cuda_reserved", "torch_cuda_allocated_peak",
                                "torch_cuda_reserved_peak", "device_free"):
                        if type(detail[key]) is not int or detail[key] < 0 or (stage == "end" and detail[key] != doc["device_fields"][key]):
                            raise ValueError("device memory reading")


def _verify_hardware_stream(env, hardware, probe, effective, task):
    """Reopen both recorded streams. Receipt times are not sensor timestamps."""
    mode = task["mode"]
    mid, cpu, emc = {"15W": (2, 1420800, -1), "10W": (1, 1190400, 2133000000)}[mode]
    for key, value in (("mode_id", mid), ("cpu_max_khz", cpu), ("online_cpus", "0-3"),
                       ("gpu_max_freq_hz", 612000000)):
        if hardware[key] != value or probe[key] != value:
            raise ValueError("inconsistent hardware " + key)
    meta = env["ina3221_meta"]
    if (hardware["emc_max_hz"] != emc or probe["status"] != "PASS" or probe["failures"]
            or not {"VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"}.issubset(meta["channels"])
            or not meta["samples"] or not meta["update_interval"]):
        raise ValueError("hardware or INA metadata")
    policy = task["telemetry_policy"]
    cal = task["calibration_parameters"]
    ms = policy.get("interval_ms") or cal.get("interval_ms") or 200
    info = env["tegrastats"]
    if (effective.get("record_tegrastats") is not True or effective["interval_ms"] != ms
            or info["argv"] != ["stdbuf", "-oL", "tegrastats", "--interval", str(int(ms))]
            or info["errors"] or info["exit_code"] not in (0, -15)
            or any(type(info[k]) is not int or info[k] <= 0 for k in ("pid", "start_ticks", "valid_lines"))):
        raise ValueError("invalid tegrastats process")
    raw = env["tegrastats_raw"].encode()
    receipts = env["tegrastats_receipts"].encode()
    if (hashlib.sha256(raw).hexdigest() != info["raw_sha256"]
            or hashlib.sha256(receipts).hexdigest() != info["receipt_sha256"]
            or len(raw.splitlines()) != len(receipts.splitlines())):
        raise ValueError("tegrastats stream integrity")
    times = []
    for idx, (line, stamp) in enumerate(zip(raw.splitlines(), receipts.splitlines())):
        row = _loads_strict_json(stamp.decode())
        valid = bool(re.search(rb"\bRAM +\d+/\d+MB\b", line) and b"CPU [" in line)
        if (row["line"] != idx or row["valid"] is not valid or type(row["receipt_mono_ns"]) is not int
                or not row["receipt_utc"]):
            raise ValueError("tegrastats receipt mismatch")
        if valid:
            times.append(row["receipt_mono_ns"])
    a, b, c = (info[k] for k in ("settle_start_ns", "idle_start_ns", "idle_end_ns"))
    if (len(times) != info["valid_lines"] or any(x >= y for x,y in zip(times,times[1:]))
            or not any(a <= t < b for t in times) or not any(b <= t <= c for t in times)
            or b-a < cal["settle_s"]*1e9 or c-b < cal["idle_s"]*1e9):
        raise ValueError("short tegrastats trajectory")


def is_bartlett_pilot(task: Mapping[str, Any]) -> bool:
    return (task.get("profile") == "pilot" and task.get("experiment_kind") == "memory_startup"
            and task.get("config_id") == "bartlett_Q3_fixed"
            and "post_exit_recovery.json" in (task.get("expected_outputs") or ()))


# Shared calibration contracts. Only immutable, exported observations are consumed.
# Collection, clocks, and device-specific imports stay on the measurement side.
NS_PER_S = 1_000_000_000


class TimingError(ValueError):
    """Timing contract violation carrying a stable check code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Statistics (R7 quantile, pooling, CV, real-time criteria)
# ---------------------------------------------------------------------------


def _finite_list(values: Iterable[float], what: str) -> list[float]:
    out = [float(v) for v in values]
    if not out:
        raise TimingError("TM-EMPTY", f"{what}: empty sequence")
    for v in out:
        if not math.isfinite(v):
            raise TimingError("TM-NONFINITE", f"{what}: non-finite value {v!r}")
    return out


def quantile_r7(values: Iterable[float], q: float) -> float:
    """Linear-interpolation quantile (Hyndman-Fan type 7, NumPy default)."""
    if not (isinstance(q, (int, float)) and 0.0 <= q <= 1.0):
        raise TimingError("TM-QUANTILE", f"q must be within [0, 1], got {q!r}")
    xs = sorted(_finite_list(values, "quantile_r7"))
    n = len(xs)
    h = (n - 1) * float(q)
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    t = h - lo
    a, b = xs[lo], xs[hi]
    d = b - a
    # Same arithmetic as numpy's _lerp so results match bit-for-bit.
    return b - d * (1.0 - t) if t >= 0.5 else a + d * t


@dataclass(frozen=True)
class WarmupVerdict:
    status: str  # stable | unstable | insufficient
    reasons: tuple[str, ...]
    n_windows: int
    span_s: float
    p99_assessed: bool
    p99_converged: bool | None
    freq_assessed: bool
    freq_attribution_allowed: bool
    comparisons: tuple[dict, ...]
    params: dict

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reasons": list(self.reasons),
            "n_windows": self.n_windows,
            "span_s": self.span_s,
            "p99_assessed": self.p99_assessed,
            "p99_converged": self.p99_converged,
            "freq_assessed": self.freq_assessed,
            "freq_attribution_allowed": self.freq_attribution_allowed,
            "comparisons": list(self.comparisons),
            "params": dict(self.params),
        }


@dataclass(frozen=True)
class WarmupPolicy:
    """Candidate warm-up stability test; every number is a parameter, not a frozen value."""

    min_windows: int = 20
    min_seconds: float = 5.0
    n_segments: int = 3
    min_segment_windows: int = 5
    p99_min_windows: int = 100
    mean_rel_tol: float = 0.05
    p99_rel_tol: float = 0.10
    freq_rel_tol: float = 0.05
    require_p99: bool = True
    parameter_status: str = "candidate"

    def __post_init__(self) -> None:
        if self.min_windows < 1 or self.min_seconds < 0 or self.n_segments < 2:
            raise TimingError("TM-WARMUP-PARAM", "min_windows>=1, min_seconds>=0, n_segments>=2 required")
        if self.min_segment_windows < 1 or self.p99_min_windows < 1:
            raise TimingError("TM-WARMUP-PARAM", "segment window minima must be >= 1")
        for name in ("mean_rel_tol", "p99_rel_tol", "freq_rel_tol"):
            v = getattr(self, name)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v >= 0):
                raise TimingError("TM-WARMUP-PARAM", f"{name} must be a finite non-negative number")

    def _params(self) -> dict:
        return {
            "min_windows": self.min_windows,
            "min_seconds": self.min_seconds,
            "n_segments": self.n_segments,
            "min_segment_windows": self.min_segment_windows,
            "p99_min_windows": self.p99_min_windows,
            "mean_rel_tol": self.mean_rel_tol,
            "p99_rel_tol": self.p99_rel_tol,
            "freq_rel_tol": self.freq_rel_tol,
            "require_p99": self.require_p99,
            "parameter_status": self.parameter_status,
        }

    def evaluate(
        self,
        wall_ms: Sequence[float],
        t_begin_ns: Sequence[int],
        *,
        t_end_ns: Sequence[int] | None = None,
        freq_hz: Sequence[float | None] | None = None,
    ) -> WarmupVerdict:
        """Compare adjacent equal-duration segments and head vs the longer later part.

        Span is computed strictly on the monotonic clock (``t_end_ns[-1] - t_begin_ns[0]``
        when ``t_end_ns`` is supplied, else ``t_begin_ns[-1] - t_begin_ns[0]``); it never
        mixes monotonic timestamps with ``perf_counter`` ``wall_ms``.
        """
        walls = _finite_list(wall_ms, "warmup wall_ms")
        ts = [int(t) for t in t_begin_ns]
        if len(ts) != len(walls):
            raise TimingError("TM-WARMUP-LEN", "wall_ms and t_begin_ns length mismatch")
        for a, b in zip(ts, ts[1:]):
            if b < a:
                raise TimingError("TM-MONO", "warm-up timestamps are not non-decreasing")
        te: list[int] | None = None
        if t_end_ns is not None:
            te = [int(t) for t in t_end_ns]
            if len(te) != len(walls):
                raise TimingError("TM-WARMUP-LEN", "wall_ms and t_end_ns length mismatch")
            for a, b in zip(te, te[1:]):
                if b < a:
                    raise TimingError("TM-MONO", "warm-up end timestamps are not non-decreasing")
            for b, e in zip(ts, te):
                if e < b:
                    raise TimingError("TM-MONO", "warm-up end timestamp earlier than begin timestamp")
        if freq_hz is not None and len(freq_hz) != len(walls):
            raise TimingError("TM-WARMUP-LEN", "freq_hz length mismatch")
        n = len(walls)
        if not n:
            span_s = 0.0
        elif te is not None:
            span_s = (te[-1] - ts[0]) / NS_PER_S
        else:
            span_s = (ts[-1] - ts[0]) / NS_PER_S
        reasons: list[str] = []
        base = dict(n_windows=n, span_s=span_s, params=self._params())
        if n < self.min_windows:
            reasons.append(f"windows {n} < {self.min_windows}")
        if span_s < self.min_seconds:
            reasons.append(f"span {span_s:.3f} s < {self.min_seconds} s")
        if reasons:
            return WarmupVerdict("insufficient", tuple(reasons), p99_assessed=False, p99_converged=None,
                                 freq_assessed=False, freq_attribution_allowed=False, comparisons=(), **base)
        # Assign windows to equal-duration segments by begin time; if all begin timestamps
        # coincide (zero begin span), partition evenly by index instead of collapsing to segment 0.
        t0 = ts[0]
        total = ts[-1] - t0
        segs: list[list[int]] = [[] for _ in range(self.n_segments)]
        if total == 0:
            for i in range(n):
                k = (i * self.n_segments) // n
                segs[k].append(i)
        else:
            for i, t in enumerate(ts):
                k = min(self.n_segments - 1, (t - t0) * self.n_segments // (total + 1))
                segs[k].append(i)
        if any(len(s) < self.min_segment_windows for s in segs):
            reasons.append(
                "segment windows " + str([len(s) for s in segs]) + f" < {self.min_segment_windows}"
            )
            return WarmupVerdict("insufficient", tuple(reasons), p99_assessed=False, p99_converged=None,
                                 freq_assessed=False, freq_attribution_allowed=False, comparisons=(), **base)

        def stats(idx: Sequence[int]) -> dict[str, Any]:
            vals = [walls[i] for i in idx]
            p99 = quantile_r7(vals, 0.99) if len(vals) >= self.p99_min_windows else None
            f = None
            if freq_hz is not None:
                fv = [freq_hz[i] for i in idx if freq_hz[i] is not None]
                f = math.fsum(fv) / len(fv) if len(fv) >= self.min_segment_windows else None
            return {"n": len(vals), "mean": math.fsum(vals) / len(vals), "p99": p99, "freq": f}

        seg_stats = [stats(s) for s in segs]
        tail_idx = [i for s in segs[1:] for i in s]
        tail_stats = stats(tail_idx)
        pairs: list[tuple[str, dict, dict]] = [
            (f"seg{k}-seg{k + 1}", seg_stats[k], seg_stats[k + 1]) for k in range(len(segs) - 1)
        ]
        pairs.append(("head-vs-later", seg_stats[0], tail_stats))

        def rel(a: float, b: float) -> float:
            return abs(a - b) / abs(b) if b else (0.0 if a == b else math.inf)

        comparisons: list[dict] = []
        ok_mean = True
        p99_flags: list[bool] = []
        freq_flags: list[bool] = []
        for name, a, b in pairs:
            c: dict[str, Any] = {"pair": name, "n_a": a["n"], "n_b": b["n"]}
            c["mean_rel"] = rel(a["mean"], b["mean"])
            c["mean_ok"] = c["mean_rel"] <= self.mean_rel_tol
            ok_mean &= c["mean_ok"]
            if a["p99"] is not None and b["p99"] is not None:
                c["p99_rel"] = rel(a["p99"], b["p99"])
                c["p99_ok"] = c["p99_rel"] <= self.p99_rel_tol
                p99_flags.append(c["p99_ok"])
            else:
                c["p99_rel"] = None
                c["p99_ok"] = None
            if a["freq"] is not None and b["freq"] is not None:
                c["freq_rel"] = rel(a["freq"], b["freq"])
                c["freq_ok"] = c["freq_rel"] <= self.freq_rel_tol
                freq_flags.append(c["freq_ok"])
            else:
                c["freq_rel"] = None
                c["freq_ok"] = None
            comparisons.append(c)
        p99_assessed = bool(p99_flags) and len(p99_flags) == len(pairs)
        p99_converged = (all(p99_flags) if p99_assessed else None)
        freq_assessed = bool(freq_flags) and len(freq_flags) == len(pairs)
        freq_ok = all(freq_flags) if freq_assessed else None
        if not ok_mean:
            reasons.append("mean differs beyond tolerance")
        if p99_assessed and not p99_converged:
            reasons.append("P99 differs beyond tolerance")
        if freq_assessed and not freq_ok:
            reasons.append("recorded frequency not settled")
        if reasons:
            status = "unstable"
        elif not p99_assessed and self.require_p99:
            status = "insufficient"
            reasons.append("P99 not assessable: segment windows < p99_min_windows; convergence not claimed")
        else:
            status = "stable"
        return WarmupVerdict(status, tuple(reasons), p99_assessed=p99_assessed, p99_converged=p99_converged,
                             freq_assessed=freq_assessed,
                             freq_attribution_allowed=bool(freq_assessed),
                             comparisons=tuple(comparisons), **base)


Row = Mapping[str, Any]


def _real(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("boolean is not a measurement")
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("non-finite measurement")
    return x


def _integer(value: Any) -> int:
    if type(value) is int or (isinstance(value, str) and value.isdecimal()):
        return int(value)
    raise ValueError("expected integer timestamp or count")


def _frequencies(rows: Sequence[Row], first: int, last: int) -> tuple[list[int], list[float]]:
    stamps, values = [], []
    previous = -1
    for row in rows:
        t = _integer(row["t_mono_ns"])
        if t <= previous:
            raise ValueError("frequency timestamps must strictly increase")
        previous = t
        value = row.get("gpu_freq_hz")
        if first <= t <= last and value not in (None, ""):
            hz = _real(value)
            if hz > 0:
                stamps.append(t)
                values.append(hz)
    return stamps, values


def _aligned_rates(starts, ends, stamps, values, interval_ns):
    """Nearest within the evaluation slice. Ties go to the earlier receipt."""
    rates: list[float | None] = []
    distances: list[int] = []
    for begin, end in zip(starts, ends):
        t = (begin + end) // 2
        i = bisect_left(stamps, t)
        if i and (i == len(stamps) or t - stamps[i - 1] <= stamps[i] - t):
            i -= 1
        if not stamps:
            rates.append(None)
            continue
        distance = abs(t - stamps[i])
        distances.append(distance)
        rates.append(values[i] if distance <= interval_ns else None)
    return rates, max(distances, default=None)


def _assess_tail(walls, starts, ends, stamps, values, interval_ns):
    """Use the same equal-time segments as WarmupPolicy, solely after warm-up."""
    policy = WarmupPolicy(min_windows=1, min_seconds=0, min_segment_windows=100)
    lo = bisect_left(stamps, starts[0])
    stamps, values = stamps[lo:], values[lo:]
    rates, max_distance = _aligned_rates(starts, ends, stamps, values, interval_ns)
    # A repeated nearest value cannot turn a single receipt into many samples.
    # Validate source counts in each segment, independently of the matched means.
    counts = [0] * policy.n_segments
    receipts = [0] * policy.n_segments
    for times, out in ((starts, counts), (stamps, receipts)):
        for t in times:
            idx = (t - starts[0]) * policy.n_segments // (starts[-1] - starts[0] + 1)
            out[min(idx, policy.n_segments - 1)] += 1
    verdict = policy.evaluate(walls, starts, t_end_ns=ends, freq_hz=rates).to_dict()
    max_gap = max((b - a for a, b in zip(stamps, stamps[1:])), default=None)
    missing = rates.count(None)
    verdict.update(segment_windows=counts, segment_frequency_samples=receipts,
                   frequency_unmatched_windows=missing, max_match_distance_ns=max_distance,
                   max_frequency_gap_ns=max_gap, min_frequency_samples_per_segment=3)
    if (min(receipts) < 3 or missing or max_gap is None or max_gap > 2 * interval_ns
            or not verdict["freq_assessed"]):
        verdict.update(status="insufficient", freq_assessed=False, freq_attribution_allowed=False)
        verdict["reasons"].append("insufficient synchronous GPU frequency coverage")
    return verdict


def evaluate_warmup(
    pw_rows: Sequence[Row],
    freq_rows_export: Sequence[Row],
    eval_candidates: Sequence[Row | int],
    *,
    interval_ms: float = 200.0,
    primary_only: bool = False,
) -> dict[str, Any]:
    """Discard the shortest complete prefix meeting both minima of each candidate.

    Each candidate needs fresh evidence beyond its own cutoff, including three
    segments of >=100 windows. No start-up frequency may stand in for tail data.
    For confirmation, only the first candidate is eligible. Controls are still assessed.
    """
    interval_ns = round(_real(interval_ms) * 1_000_000)
    if not pw_rows or not eval_candidates or interval_ns < 1:
        raise ValueError("missing trajectory, candidate list or valid interval")
    starts = [_integer(r["t_begin_ns"]) for r in pw_rows]
    ends = [_integer(r["t_end_ns"]) for r in pw_rows]
    walls = [_real(r["wall_ms"]) for r in pw_rows]
    for i, (start, end, wall) in enumerate(zip(starts, ends, walls)):
        if (start < 0 or end <= start or wall <= 0 or (i and start < ends[i - 1])
                or abs(end - start - round(wall * 1e6)) > 2100):
            raise ValueError(f"invalid window timing at {i}")
    stamps, values = _frequencies(freq_rows_export, starts[0], ends[-1])
    span = (ends[-1] - starts[0]) / 1e9
    outcomes = []
    stable = []
    for index, spec in enumerate(eval_candidates):
        windows = _integer(spec["windows"] if isinstance(spec, Mapping) else spec)
        seconds = _real(spec.get("min_seconds", 0) if isinstance(spec, Mapping) else 0)
        if windows < 1 or seconds < 0:
            raise ValueError("invalid warmup candidate")
        candidate = dict(windows=windows, min_seconds=seconds)
        cutoff = max(windows, bisect_left(ends, starts[0] + math.ceil(seconds * 1e9)) + 1)
        met = cutoff <= len(walls)
        if cutoff >= len(walls):
            reason = "no post-warmup windows" if met else "trajectory does not meet both warmup minima"
            verdict = dict(status="insufficient", reasons=[reason], n_windows=0, span_s=0.0,
                           p99_assessed=False, p99_converged=None, freq_assessed=False,
                           freq_attribution_allowed=False, comparisons=[])
        else:
            verdict = _assess_tail(walls[cutoff:], starts[cutoff:], ends[cutoff:], stamps, values, interval_ns)
        if span < 15 or verdict["span_s"] < 5:
            verdict["status"] = "insufficient"
            verdict["p99_converged"] = None
            verdict["freq_attribution_allowed"] = False
            verdict["reasons"].append("need 15 s overall and 5 s after the last warmup window")
        outcomes.append(dict(candidate=candidate, verdict=verdict, minima_met=met,
                             warmup_windows=cutoff if met else None,
                             warmup_span_s=(ends[cutoff - 1] - starts[0]) / 1e9 if met else None,
                             evaluation_start_ns=starts[cutoff] if cutoff < len(walls) else None))
        if verdict["status"] == "stable" and (not primary_only or index == 0):
            stable.append((cutoff, seconds, windows))
    selected = None
    if stable:
        _, seconds, windows = min(stable)
        selected = dict(windows=windows, min_seconds=seconds)
    return dict(trajectory_span_s=span, trajectory_windows=len(walls), min_trajectory_s=15, min_evaluation_s=5,
                concurrent_frequency_samples=len(stamps), candidate_verdicts=outcomes,
                selected_warmup=selected, parameter_status="candidate")


# VDD_IN signed increments and cross-trial identifiability
_NS = 1_000_000_000
_INCREMENT_SCHEMA = "topic11-pilot-increment-v1"
Rows = Sequence[Mapping[str, Any]]


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(f"E_POWER_INCREMENT: {reason}")


def _number(value: Any) -> float:
    _require(type(value) in (int, float, str), "invalid number")
    num = float(value)
    _require(math.isfinite(num), "non-finite number")
    return num


def _power_integer(value: Any) -> int:
    _require(type(value) is int or (type(value) is str and value.isdecimal()), "invalid integer")
    return int(value)


def _levels(values: list[float]) -> dict[str, Any]:
    levels = sorted(set(values))
    return {
        "n": len(values),
        "distinct": len(levels),
        "adjacent_equal": sum(a == b for a, b in zip(values, values[1:])),
        "longest_run": max(sum(1 for _ in g) for _, g in groupby(values)),
        "min_observed_step_w": min((b-a for a, b in zip(levels, levels[1:])), default=None),
    }


def _power_trace(rows: Rows, phase: str, period: int) -> tuple[list[int], list[float], dict[str, Any]]:
    _require(len(rows) >= 2, f"short {phase}")
    ts, watts = [], []
    for row in rows:
        _require(row.get("phase", phase) == phase, f"wrong phase for {phase}")
        ts.append(_power_integer(row.get("t_mono_ns")))
        watts.append(_number(row.get("vdd_in_w")))
    gaps = [b-a for a, b in zip(ts, ts[1:])]
    _require(min(watts) > 0 and ts[0] >= 0 and min(gaps) > 0, f"invalid {phase} trace")
    _require(max(gaps) <= max(4*period, _NS//2), f"excessive {phase} sampling gap")
    return ts, watts, {
        **_levels(watts),
        "median_interval_ms": median(gaps) / 1e6,
        "max_interval_ms": max(gaps) / 1e6,
        "gaps_above_1_5_periods": sum(gap > 1.5*period for gap in gaps),
        "midpoint_sample_ns": ts[len(ts)//2],
    }


def _watts(ts: list[int], powers: list[float], start: int, end: int) -> float:
    """Linear interpolation at both boundaries, trapezoids on the actual grid."""
    _require(ts[0] <= start < end <= ts[-1], "unbracketed power interval")
    areas = []
    for i in range(max(0, bisect_left(ts, start)-1), bisect_left(ts, end)):
        a, b = ts[i], ts[i+1]
        x, y = max(a, start), min(b, end)
        slope = (powers[i+1] - powers[i]) / (b-a)
        areas.append((powers[i] + slope * ((x-a)+(y-a))/2) * (y-x))
    return math.fsum(areas) / (end-start)


def measure_increment(
    idle_pre_rows: Rows, workload_ina_rows: Rows, idle_post_rows: Rows, windows: Rows,
    *, task: Mapping[str, Any], mode: str, interval_ms: float, phase_shift_ms: float,
    is_replay_1hz: bool, drift_limit_w: float = 0.1587,
) -> dict[str, Any]:
    """Recompute on all exported windows (including the transient prefix)."""
    load = "replay_1hz" if is_replay_1hz else "sustained"
    period = round(_number(interval_ms)*1e6)
    phase_shift_ms = _number(phase_shift_ms)
    drift_limit_w = _number(drift_limit_w)
    _require(0 <= phase_shift_ms*1e6 < period and drift_limit_w > 0, "invalid policy")
    _require(task.get("mode", mode) == mode and windows, "wrong mode or no windows")
    cal = task.get("calibration_parameters") or {}
    policy = task.get("telemetry_policy") or {}
    _require(_number(policy.get("interval_ms", interval_ms)) == interval_ms
             and _number(cal.get("phase_shift_ms", phase_shift_ms)) == phase_shift_ms,
             "task sampling policy mismatch")
    _require(("replay_s" not in cal or is_replay_1hz) and
             ("sustained_s" not in cal or not is_replay_1hz), "wrong workload")

    at, av, before = _power_trace(idle_pre_rows, "idle_pre", period)
    ts, watts, loaded = _power_trace(workload_ina_rows, load, period)
    bt, bv, after = _power_trace(idle_post_rows, "idle_post", period)
    _require(at[-1] < ts[0] and ts[-1] < bt[0], "overlap between idle and load")
    begins = [_power_integer(w.get("t_begin_ns")) for w in windows]
    ends = [_power_integer(w.get("t_end_ns")) for w in windows]
    flags = [_power_integer(w.get("in_steady")) for w in windows]
    _require(all(a < b for a, b in zip(begins, ends))
             and all(b <= a for b, a in zip(ends, begins[1:])), "invalid window boundaries")
    _require(1 in flags and flags == [0]*flags.count(0) + [1]*flags.count(1), "invalid steady suffix")
    if "steady_last_s" in cal:
        cutoff = ends[-1] - round(_number(cal["steady_last_s"])*_NS)
        _require(flags == [int(t >= cutoff) for t in begins], "steady selection mismatch")
    i = flags.index(1)
    n = len(windows)-i
    left = begins[i]
    right = max(begins[-1]+_NS, ends[-1]) if is_replay_1hz else ends[-1]
    _require(ts[0] <= begins[0] and right <= ts[-1], "workload not bracketed")
    steady = [w for t, w in zip(ts, watts) if left <= t < right]
    _require(len(steady) >= 2, "insufficient steady power samples")
    levels = _levels(steady)
    wall = [_number(w["wall_ms"]) for w in windows[i:]]
    _require(min(wall) > 0, "invalid processing time")
    mean_power = _watts(ts, watts, left, right)
    cycle_ms = (right-left) / 1e6 / n
    pre, post = _mean(av), _mean(bv)
    drift = post-pre
    t0, t1 = before["midpoint_sample_ns"], after["midpoint_sample_ns"]
    bases = dict(pre=pre, post=post, mean=(post+pre)/2,
                 linear=pre + drift*((left-t0)+(right-t0))/(2*(t1-t0)))
    delta = {name: mean_power-base for name, base in bases.items()}

    # Compare even/odd sensor samples on their exact common support. This tests
    # integration sensitivity only, independent of the observer's CPU overhead.
    lo, hi = max(left, ts[1]), min(right, ts[-2])
    shifts = []
    if lo < hi:
        reference = _watts(ts, watts, lo, hi)
        shifts = [_watts(ts[k::2], watts[k::2], lo, hi)-reference for k in (0, 1)]
    offsets = [ts[bisect_left(ts, t)]-t for t in begins]
    active_hits = sum(a+d < b for a, b, d in zip(begins[i:], ends[i:], offsets[i:]))
    reasons = []
    if abs(drift) > drift_limit_w:
        reasons.append("BASELINE_DRIFT")
    if min(delta.values()) <= 0:
        reasons.append("NONPOSITIVE_OR_BASELINE_SENSITIVE")
    if levels["distinct"] == 1:
        reasons.append("CONSTANT_STEADY_TRACE")
    elif min(delta.values()) <= levels["min_observed_step_w"]:
        reasons.append("WITHIN_OBSERVED_LEVEL_SPACING")
    if not shifts or min(delta.values()) <= max(map(abs, shifts)):
        reasons.append("PHASE_THINNING_UNRESOLVED")
    if not active_hits:
        reasons.append("NO_INFERENCE_SAMPLE")
    if any(s["gaps_above_1_5_periods"] or abs(s["median_interval_ms"]-interval_ms) > interval_ms*.1
           for s in (before, loaded, after)):
        reasons.append("SAMPLING_IRREGULAR")
    if is_replay_1hz and (any(b-a >= _NS for a, b in zip(begins, ends))
                          or any(abs(b-a-_NS) > 0.1*_NS for a, b in zip(begins, begins[1:]))):
        reasons.append("REPLAY_CADENCE")
    result = {
        "schema": _INCREMENT_SCHEMA, "rail": "VDD_IN", "mode": mode, "workload": load,
        "task_id": task["task_id"], "config_id": task["config_id"], "backend": task["backend"],
        "loader": task.get("loader"), "interval_ms": float(interval_ms), "phase_shift_ms": phase_shift_ms,
        "first_sample_offset_ms": offsets[0]/1e6, "active_windows_with_sample": active_hits,
        "trace_sha256": hashlib.sha256(json.dumps([ts, watts], separators=(",", ":")).encode()).hexdigest(),
        "idle_pre": before, "idle_post": after, "load": loaded, "steady_levels": levels,
        "steady_window_count": n, "begin_ns": left, "end_ns": right, "cycle_ms": cycle_ms,
        "mean_steady_power_w": mean_power, "baseline_w": bases, "drift_w": drift,
        "drift_limit_w": drift_limit_w, "increment_w": delta,
        "increment_mj": {name: value*cycle_ms for name, value in delta.items()},
        "total_mj": mean_power*cycle_ms, "legacy_total_mj": mean_power*_mean(wall),
        "legacy_increment_mj": delta["mean"]*_mean(wall),
        "thinning_common_span_ns": max(0, hi-lo), "thinning_shift_w": shifts,
        "status": ("ISOLATED" if "BASELINE_DRIFT" in reasons else
                   "UNRESOLVED" if reasons else "CANDIDATE_POSITIVE"),
        "reasons": reasons,
    }
    json.dumps(result, allow_nan=False)
    return result


def compare_increments(audits: Rows) -> dict[str, Any]:
    """Screen one configuration and workload, using all independently verified trials.

    Require two intervals, actual phase separation of at least a quarter
    period within each, and positive increments under all four baselines.
    Do not average away a sign reversal or select a formal sampling period.
    """
    _require(bool(audits), "no increment measurements")
    groups = defaultdict(list)
    values, reasons = [], []
    fields = ("schema", "rail", "mode", "workload", "config_id", "backend", "loader", "drift_limit_w")
    _require(len({a["task_id"] for a in audits}) == len(audits)
             and len({a["trace_sha256"] for a in audits}) == len(audits), "duplicate trial")
    for a in audits:
        _require(a["schema"] == _INCREMENT_SCHEMA and a["rail"] == "VDD_IN"
                 and all(a[k] == audits[0][k] for k in fields), "incompatible trials")
        iv = _number(a["interval_ms"])
        _require(iv > 0, "invalid interval")
        groups[iv].append(a)
        values.extend(_number(a["increment_w"][k]) for k in ("pre", "post", "mean", "linear"))
        if a["status"] != "CANDIDATE_POSITIVE" or a["reasons"]:
            reasons.append("UNRESOLVED_TRIAL")
    if len(groups) < 2:
        reasons.append("SINGLE_INTERVAL")
    if min(values) <= 0:
        reasons.append("SIGN_REVERSAL" if max(values) > 0 else "NONPOSITIVE")
    by_interval = []
    for iv, group in sorted(groups.items()):
        offsets = [_number(a["first_sample_offset_ms"]) for a in group]
        separation = max(abs((x-y+iv/2) % iv - iv/2) for x in offsets for y in offsets)
        if len({a["phase_shift_ms"] for a in group}) < 2 or separation < iv/4:
            reasons.append("INSUFFICIENT_PHASE_SEPARATION")
        by_interval.append(dict(interval_ms=iv, task_ids=[a["task_id"] for a in group],
                                max_circular_separation_ms=separation))
    return dict(status="UNRESOLVED" if reasons else "CANDIDATE_POSITIVE",
                reasons=sorted(set(reasons)), trials=by_interval, increment_range_w=[min(values), max(values)],
                selected_interval_ms=None)


RECOVERY_SCHEDULE = (0, 1, 2, 5, 10, 20, 30, 45, 60, 90, 120)
_RECOVERY_REQUIRED = {"MemTotal", "MemAvailable", "MemFree", "Cached", "AnonPages", "Slab",
             "SReclaimable", "SUnreclaim", "SwapFree", "SwapTotal"}


def validate_recovery_trace(trace, virtual, rss_bounds=None):
    if trace["virtual_clock"] is not virtual:
        raise ValueError("inconsistent recovery clock")
    rows = trace["snapshots"]
    if [r["offset_s"] for r in rows] != [-1, *RECOVERY_SCHEDULE]:
        raise ValueError("incomplete recovery schedule")
    if rss_bounds is not None and not (
            rows[0]["end_ns"] < rss_bounds[0] <= rss_bounds[1] < rows[1]["start_ns"]):
        raise ValueError("recovery snapshots must bracket the child RSS trace")
    last = 0
    for row in rows:
        fields, counters = row["meminfo_bytes"], row["vmstat"]
        if not (type(row["offset_s"]) is int and _RECOVERY_REQUIRED <= fields.keys() and {"pswpin", "pswpout", "oom_kill"} <= counters.keys()
                and all(type(v) is int and v >= 0 for v in (*fields.values(), *counters.values()))
                and 0 < fields["MemTotal"] == rows[0]["meminfo_bytes"]["MemTotal"]
                and fields["MemAvailable"] <= fields["MemTotal"] and fields["SwapFree"] <= fields["SwapTotal"]
                and type(row["start_ns"]) is int and type(row["end_ns"]) is int
                and last < row["start_ns"] <= row["end_ns"]):
            raise ValueError("bad recovery observation")
        if not virtual and row["offset_s"] >= 0:
            elapsed = (row["start_ns"] - rows[1]["start_ns"]) / 1e9
            if abs(elapsed - row["offset_s"]) > 1.0:
                raise ValueError("recovery sampling deadline missed")
        last = row["end_ns"]


def _verify_bartlett_recovery(record: Mapping[str, Any], child_pid: int) -> None:
    """Recompute admission from both snapshots, never from the pause bit alone."""
    pre, post = record["pre_baseline"], record["post_baseline"]
    for sample in (pre, post):
        if (set(sample) - {"mem_available_bytes", "swap_free_bytes", "tj_c", "vm_rss_bytes"}
                or any(type(sample[k]) is not int or sample[k] < 0
                       for k in ("mem_available_bytes", "swap_free_bytes"))
                or type(sample["tj_c"]) not in (int, float) or not math.isfinite(sample["tj_c"])):
            raise ValueError("invalid recovery baseline")
    rss = None
    if "vm_rss_bytes" in pre or "vm_rss_bytes" in post:
        if any(type(s["vm_rss_bytes"]) is not int or s["vm_rss_bytes"] < 0 for s in (pre, post)):
            raise ValueError("invalid recovery RSS")
        rss = (post["vm_rss_bytes"] - pre["vm_rss_bytes"]) / 2**20
    drop = (pre["mem_available_bytes"] - post["mem_available_bytes"]) / 2**20
    swap = (pre["swap_free_bytes"] - post["swap_free_bytes"]) / 2**20
    temp = post["tj_c"] - pre["tj_c"]
    d = record["details"]
    if (record["measured_after_child_exit"] is not True or record["child_pid"] != child_pid
            or type(record["child_exit_code"]) is not int or record["child_exit_code"] != 0
            or temp > 3 or swap > 1 or (rss is not None and rss > 32)
            or d["failure_codes"] != [] or d["thresholds"] != {
                "max_rss_drift_mib": 32, "max_swap_drift_mib": 1, "max_temp_drift_c": 3,
                "mem_available_warning_mib": 40}
            or d["warning_codes"] != (["MEM_AVAILABLE_DROP"] if drop > 40 else [])
            or d["above_original_32_mib"] is not (drop > 32)
            or d["mem_available_drop_mib"] != drop or d["rss_drift_mib"] != rss
            or d["swap_used_increase_mib"] != swap or d["temp_drift_c"] != temp
            or record["reasons"] != d["reasons"]
            or any(x["pause_next_round"] is not False or x["recovered"] is not (drop <= 40)
                   for x in (record, d))):
        raise ValueError("Bartlett recovery inconsistent or requires pause")


def _validate_pilot_envelope(tdir: Path, task: Mapping[str, Any], reports: Mapping[str, Any],
                             legal_skip: bool) -> None:
    """Bind result, raw identities and observations. Bare schema tests have no pilot profile."""
    result_path = tdir / "pilot_result.json"
    if not result_path.exists() and task.get("profile") != "pilot" and "phase" not in task:
        return
    def require(cond: Any, message: str) -> None:
        if not cond:
            raise ValueError(message)

    result = _load_json_dict(result_path)
    require(result and not result_path.is_symlink(), "missing pilot_result.json")
    expected_status = "LEGAL_SKIP" if legal_skip else "PASS"
    require(result["status"] == expected_status and result["schema"] == "topic11-pilot-result-v2",
            "pilot status or schema")
    for key in ("task_id", "mode", "profile", "phase", "variant", "config_id", "backend",
                "loader", "round", "repeat", "order", "experiment_kind"):
        if key in task:
            require(task[key] == result[key], f"pilot_result.{key}")
    for key in ("r2_id", "pilot_id", "plan_id"):
        require(isinstance(result[key], str) and result[key], f"missing {key}")
    documents = {}
    for name, report in reports.items():
        if name == "pilot_result.json":
            continue
        require(not (tdir / name).is_symlink(), f"symlink {name}")
        require(result["raw_sha256"][name] == report["sha256"], f"raw hash mismatch {name}")
        if name.endswith(".json"):
            doc = _load_json_dict(tdir / name)
            require(doc, f"missing {name}")
            documents[name] = doc
            for k in ("task_id", "plan_id", "r2_id", "mode", "execution_env"):
                if k in doc:
                    require(doc[k] == result[k], f"{name} {k}")
            if "status" in doc:
                require(doc["status"] in ("PASS", expected_status), f"{name} status")
    effective = result["effective_parameters"]
    kind = task["experiment_kind"]
    if is_bartlett_pilot(task):
        require(not legal_skip, "mandatory Bartlett recovery cannot be skipped")
        rec = documents["post_exit_recovery.json"]
        require(rec["effective_parameters"] == effective, "Bartlett recovery parameters")
        _verify_bartlett_recovery(rec, effective["child_pid"])
        _, samples = _load_csv_dicts(tdir / "rss_trace.csv")
        free = [int(r["swap_free_bytes"]) for r in samples if r["pid_ok"] == "1" and r["proc_gone"] == "0"]
        analysis = documents["memory_startup_row.json"]["trace_analysis"]
        require(free and min(free) >= 0 and free[0] - min(free) <= 2**20
                and analysis["ok"] is True and analysis["swap_free_first_bytes"] == free[0]
                and analysis["swap_free_min_bytes"] == min(free)
                and analysis["swap_free_last_bytes"] == free[-1], "Bartlett swap trace")
        fields = ("measured_after_child_exit", "child_pid", "child_exit_code", "pre_baseline",
                  "post_baseline", "recovered", "pause_next_round", "reasons", "details")
        require(render_json_bytes({k: rec[k] for k in fields}) == render_json_bytes(result["post_exit_recovery"]),
                "Bartlett recovery summary differs from evidence")
    if task.get("profile") == "pilot" and (task.get("phase") == "P1"
                                            or (is_p3_v25(task) and kind == "memory_startup")):
        _verify_p1_execution(tdir, task, result, documents)
    cal = task.get("calibration_parameters") or {}
    if cal.get("recovery_followup_s") is not None:
        require(is_bartlett_pilot(task) and cal["recovery_followup_s"] == list(RECOVERY_SCHEDULE),
                "unexpected recovery schedule")
        validate_recovery_trace(documents["memory_startup_row.json"]["recovery_trace"], effective["virtual_clock"],
                                (_rss_span(samples[0])[0], _rss_span(samples[-1])[1]))
    if cal.get("warmup_v2"):
        raw = _load_csv_dicts(tdir / "per_window.csv")[1]
        freq = _load_csv_dicts(tdir / "gpu_freq_trace.csv")[1]
        _verify_warmup_wraps(raw, task["window_indices"])
        rebuilt = evaluate_warmup(raw, freq, cal["candidate_warmups"],
                                  interval_ms=task["telemetry_policy"]["interval_ms"],
                                  primary_only=is_p3_v25(task))
        verdict = documents["warmup_verdict.json"]
        if is_p3_v25(task):
            _verify_p3_warmup(task, result, verdict, raw, freq)
        require(render_json_bytes(rebuilt) == render_json_bytes({k: verdict[k] for k in rebuilt})
                and result["selected_warmup"] == rebuilt["selected_warmup"]
                and verdict["gpu_freq_trace_sha256"] == _sha256_file(tdir / "gpu_freq_trace.csv"),
                "warmup evidence mismatch")
    if cal.get("increment_v2") and not legal_skip:
        replay = "replay_s" in cal
        filenames = ("idle_pre.csv", "ina_trace.csv", "idle_post.csv",
                     "replay_1hz_windows.csv" if replay else "sustained_windows.csv")
        pre, load, post, windows = [_load_csv_dicts(tdir / name)[1] for name in filenames]
        iv = task["telemetry_policy"]["interval_ms"]
        require(effective["interval_ms"] == iv and all(effective[k] == cal[k] for k in (
            "phase_shift_ms", "sandwich_idle_s", "steady_last_s", "replay_s" if replay else "sustained_s"))
            and effective["total_windows"] == len(windows)
            and effective["steady_window_count"] == sum(int(w["in_steady"]) for w in windows),
            "power sampling parameters")
        require(all(int(rows[-1]["t_mono_ns"]) - int(rows[0]["t_mono_ns"])
                    >= cal["sandwich_idle_s"] * 1e9 - 2 * iv * 1e6 for rows in (pre, post)), "short idle")
        if replay:
            require(len(windows) == task["window_indices"]["count"] == cal["replay_s"], "replay count")
        else:
            require(int(windows[-1]["t_end_ns"]) - int(windows[0]["t_begin_ns"])
                    >= (cal["sustained_s"] - .001) * 1e9, "short sustained workload")
        require(all(_parse_finite_float(result["power"][field]) is not None for field in (
            "total_mj_per_window", "increment_mj_per_window",
            "legacy_total_mj_per_window", "legacy_increment_mj_per_window")), "power metrics")
        rebuilt = measure_increment(pre, load, post, windows,
                                    task=task, mode=task["mode"], interval_ms=task["telemetry_policy"]["interval_ms"],
                                    phase_shift_ms=cal["phase_shift_ms"], is_replay_1hz=replay,
                                    drift_limit_w=cal["drift_limit_w"])
        require(render_json_bytes(rebuilt) == render_json_bytes(result["power"]["increment_audit"]),
                "increment audit mismatch")
    if cal.get("observer_v2") and kind == "observer_ab":
        pair = documents["pair_summary.json"]
        a, b = pair["passes"]
        require(a["observer_rails"] == a["observer_sources"] == [], "observer on during A")
        if task["backend"] == "cpu1":
            require(b["observer_rails"] == cal["observer_sources"] == ["VDD_IN"]
                    and b["observer_sources"] == ["ina3221"]
                    and task["telemetry_policy"]["record_tegrastats"] is False, "unexpected CPU observer")
            if not effective["virtual_clock"]:
                readings = _load_csv_dicts(tdir / "observer_telemetry.csv")[1]
                require(all(float(r["vdd_in_w"]) > 0 and not any(r[k] for k in _IDLE_TELEMETRY_OPTIONAL_COLS)
                            for r in readings), "CPU rail trace")
    wi = task.get("window_indices") or {}
    for name in reports:
        if name not in {"sustained_windows.csv", "replay_1hz_windows.csv", "prediction_check.csv",
                        "per_window.csv", "repeat_per_window.csv", "pair_A_per_window.csv", "pair_B_per_window.csv"}:
            continue
        _, windows = _load_csv_dicts(tdir / name)
        for index, row in enumerate(windows):
            require(int(row["seq_idx"]) == index, f"{name} sequence {index}")
            if "indices" not in wi:
                require(int(row["window_idx"]) == (wi.get("start", 0) + index) % 700,
                        f"{name} window identity {index}")
            if "stage_c_ms" in row:
                component = sum(float(row[k]) for k in ("stage_a_ms", "stage_b_ms", "stage_c_ms"))
                wall = (int(row["t_end_ns"]) - int(row["t_begin_ns"])) / 1e6
                # CSV contains decimal millisecond times, gap is recorded in ns.
                require(int(row["gap_ns"]) >= 0 and wall > 0
                        and all(float(row[k]) >= 0 for k in ("stage_a_ms", "stage_b_ms", "stage_c_ms"))
                        and abs(wall - float(row["wall_ms"])) <= 0.0021
                        and abs(wall - component - int(row["gap_ns"]) / 1e6) <= 0.0021,
                        f"{name} inconsistent stage durations {index}")
            if name == "prediction_check.csv":
                require(row["is_finite"] == "1" and _parse_finite_float(row["pred_range_km"]) is not None,
                        "non-finite prediction")
                for column, field in (("config_id", "config_id"), ("backend", "backend"), ("loader_variant", "loader")):
                    if task.get(field):
                        require(row[column] == task[field], f"prediction identity {field}")

    if kind == "hardware_precheck":
        hardware = documents["mode_check.json"]
        probe = result["probe"]
        require(hardware["observed_mode"] == hardware["requested_mode"] == probe["mode"] == result["mode"],
                "power mode mismatch")
        require(hardware["template_path"] == probe["template_path"] and not hardware["failures"], "power template")
        sm = hardware["cuda_sm_count"]
        require(sm == probe["cuda_sm_count"] == documents["environment.json"]["subprocess_cuda_probe"]["cuda_sm_count"]
                and (result["fixture_mode"] or sm == 4), "CUDA SM count")
        if (not result["fixture_mode"] and effective["virtual_clock"] is False
                and task.get("telemetry_policy", {}).get("record_tegrastats")):
            _verify_hardware_stream(documents["environment.json"], hardware, probe, effective, task)
        idle_path = tdir / "idle_baseline_pre.csv"
        idle, first, last = _mean_vdd_in_from_csv(idle_path)
        _, samples = _load_csv_dicts(idle_path)
        require(len(samples) == effective["idle_n_samples"] and len(samples) >= 2, "idle count")
        require(all(_parse_finite_float(v["vdd_in_w"]) is not None for v in samples), "missing idle reading")
        require(first < last and _is_close(idle, effective["idle_vdd_in_mean_w"], tol=1e-6), "idle baseline")
    elif kind == "pulse_calibration":
        cpu = task.get("backend") == "cpu_pulse"
        pulse = "cpu" if cpu else "gpu"
        doc = documents[pulse + "_pulse_calibration.json"]
        require(doc["pulse_kind"] == result["pulse_kind"] == pulse, "pulse kind")
        rows = doc[pulse + "_pulses"]
        count = len(doc["durations_ms"]) * doc["repeats"]
        for key in ("durations_ms", "repeats", "pulse_mib"):
            require(doc[key] == cal.get(key, doc[key]), "pulse parameter " + key)
        if cpu:
            count *= len(doc["candidate_intervals_ms"])
            require(doc["selected_interval_ms"] in doc["candidate_intervals_ms"]
                    and doc["selected_interval_ms"] == result["selected_interval_ms"], "no selected interval")
            chosen = [r for r in rows if r["interval_ms"] == doc["selected_interval_ms"]
                      and r["hold_ms"] == doc["durations_ms"][0]]
            expected = doc["pulse_mib"] * 1024**2
            require(len(chosen) == doc["repeats"] and all(
                r["detected"] is True and r["expected_bytes"] == expected
                and abs(r["observed_increment_bytes"] - expected) <= 0.05 * expected
                for r in chosen), "selected pulse not detected within tolerance")
        else:
            require(all(r["passed"] and r["detected"] and r["released_ok"] for r in rows),
                    "GPU pulse or release failed")
        require(len(rows) == count == result["n_pulses"] and count > 0, "pulse count")
        require(_sha256_file(tdir / "rss_trace.csv") == doc["rss_trace_sha256"], "pulse trace")
        require(doc["effective_parameters"] == effective, "pulse effective parameters")
        require(doc["candidate_intervals_ms"] == cal.get("candidate_intervals_ms", doc["candidate_intervals_ms"]),
                "pulse candidate intervals")
        _verify_pulse_trace(tdir, doc, task, cpu)
    elif kind == "functional_check":
        doc = documents["functional_check.json"]
        ring = doc["q3_ring_1ulp"]
        if effective["check_q3_ring_1ulp"]:
            require(ring["status"] == "PASS" and 0 <= ring["max_ulp"] <= 1
                    and ring == result["q3_ring_1ulp"], "invalid Q3 ring")
        _, rows = _load_csv_dicts(tdir / "per_window.csv")
        sequence = list(wi.get("indices", doc["sequence"])) + list(range(doc["contiguous_check_count"]))
        require([int(row["window_idx"]) for row in rows] == sequence, "functional window order")
    elif kind == "timing_resolution":
        doc = documents["timing_resolution_probe.json"]
        sizes = cal.get("block_sizes", doc["block_sizes"])
        repeats = cal.get("repeats", doc["repeats"])
        blocks = doc["results_by_block_size"]
        require(set(blocks) == {str(n) for n in sizes}, "timing blocks")
        if not result["fixture_mode"]:
            require(isinstance(doc["query_sha256"], str) and len(doc["query_sha256"]) == 64, "query identity")
        for n in sizes:
            b = blocks[str(n)]
            require(b["block_len"] == n and b["n_blocks"] == repeats, "resolution count")
            verify_resolution_block(b, n, repeats)
            bounds = []
            for key in ("empty_per_window_ms", "repeat_abs_diff_ms"):
                values = b[key]
                require(len(values) == repeats and min(values) >= 0, key)
                bounds.append(_quantile_r7(values, 0.95))
            require(_is_close(b["bound_ms"], max(bounds), tol=1e-8), "timing bound")
    elif kind in ("empty_shell", "memory_startup"):
        doc = documents["memory_startup_row.json"]
        require(doc.get("prediction_ok", True) not in (False, 0, "0"), "invalid prediction")
        _, trace = _load_csv_dicts(tdir / "rss_trace.csv")
        iv = effective["sample_interval_ms"]
        require(doc["effective_parameters"] == effective and effective["child_exit_code"] == 0
                and doc["pid"] == effective["child_pid"] and doc["start_ticks"] == effective["start_ticks"]
                and doc["n_rows"] == len(trace) == effective["n_rows"]
                and iv == cal.get("sample_interval_ms", iv)
                and iv == task.get("telemetry_policy", {}).get("interval_ms", iv), "memory identity or interval")
        _check_rss_process(trace, doc["pid"], doc["start_ticks"], iv)
        events = [_loads_strict_json(s) for s in (tdir / "phase_events.jsonl").read_text().splitlines() if s]
        require(all(e["pid"] == doc["pid"] for e in events), "memory events cross process")
        if is_p3_v25(task) and kind == "memory_startup" and not result["fixture_mode"]:
            _verify_p3_memory_indices(events, task["window_indices"])
        require([e["phase"] for e in events if e["phase"] in REQUIRED_MEMORY_PHASES]
                == list(REQUIRED_MEMORY_PHASES), "out of order memory events")
        t = {e["phase"]: e["t_mono_ns"] for e in events}
        require(t["pre_exit"] <= int(trace[-1]["t_mono_ns"]), "no final read after pre_exit")
        require(type(effective["virtual_clock"]) is bool and type(result["fixture_mode"]) is bool,
                "invalid memory clock markers")
        require(result["execution_env"] == ("simulation" if result["fixture_mode"] else "pilot"),
                "inconsistent memory execution environment")
        # The offline lab can use real Linux procfs with a virtual observation clock.
        # dispatch.cli separately rejects virtual_clock on a physical acquisition.
        if not result["fixture_mode"] and not effective["virtual_clock"]:
            duration = "observe_s" if kind == "empty_shell" else "steady_observe_s"
            require(effective[duration] == cal.get(duration, effective[duration])
                    and t["pre_exit"] - t["steady_start"] >= effective[duration]*1e9, "short memory observation")


def validate_task_artifacts(
    task_dir: Path | str,
    task: Mapping[str, Any],
    *,
    legal_skip: bool = False,
) -> dict[str, Any]:
    """Validate every ``expected_outputs`` file in ``task_dir``, forbid cloning, and recompute."""
    tdir = Path(task_dir)
    errors: list[str] = []
    files_report: dict[str, dict[str, Any]] = {}
    expected_outputs = [Path(str(x)).name for x in (task.get("expected_outputs") or ())]
    task_id = str(task.get("task_id") or "") or None
    mode = str(task.get("mode") or "") or None
    exp_kind = str(task.get("experiment_kind") or "")
    planned_n = _expected_window_count_from_task(task)

    if not expected_outputs:
        errors.append("E_ARTIFACT_SCHEMA: task has empty expected_outputs")

    sha_to_names: dict[str, list[str]] = {}
    for fname in expected_outputs:
        fpath = tdir / fname
        req_phases = (
            REQUIRED_MEMORY_PHASES
            if (fname == "phase_events.jsonl" and exp_kind in ("memory_startup", "empty_shell"))
            else None
        )
        file_min_rows: int | None = None
        if planned_n is not None and fname in ("per_window.csv", "repeat_per_window.csv", "pair_A_per_window.csv", "pair_B_per_window.csv"):
            file_min_rows = planned_n
        res = validate_artifact_file(
            fpath,
            expected_name=fname,
            expected_task_id=task_id,
            expected_mode=mode,
            min_rows=file_min_rows,
            legal_skip=legal_skip,
            required_phases=req_phases,
        )
        files_report[fname] = res
        if not res["ok"]:
            errors.extend(res["errors"])
        if res["sha256"]:
            sha_to_names.setdefault(res["sha256"], []).append(fname)

    try:
        _validate_pilot_envelope(tdir, task, files_report, legal_skip)
    except (OSError, KeyError, IndexError, AttributeError, ArithmeticError, TypeError, ValueError, csv.Error) as exc:
        errors.append(f"E_PILOT_ENVELOPE: {exc}")

    # Anti-cloning check across distinct expected_outputs filenames
    for digest, names in sorted(sha_to_names.items()):
        unique_names = sorted(set(names))
        if len(unique_names) > 1:
            errors.append(
                f"E_ARTIFACT_CLONED_PAYLOAD: distinct expected_outputs share identical SHA-256 "
                f"{digest[:16]}...: {unique_names}"
            )

    recomputed: dict[str, Any] = {}
    if not legal_skip or exp_kind == "power_interval":
        try:
            rec_res = recompute_pilot_task_summary(tdir, task)
            recomputed = rec_res["recomputed"]
            errors.extend(rec_res["errors"])
        except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, csv.Error) as exc:
            errors.append(f"E_SUMMARY_RAW_MISMATCH: malformed or incomplete raw evidence: {exc}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "files": files_report,
        "recomputed": recomputed,
    }
