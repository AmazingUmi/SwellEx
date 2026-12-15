"""Topic 11 R2 raw artifact format contracts, validators, and independent recomputers.

Pure Python 3.10+ standard library ONLY.
Zero imports of ``edge_benchmark``, ``torch``, ``numpy``, ``scipy``, ``h5py``, or ``matplotlib``.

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
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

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
            "pid",
            "start_ticks",
            "vm_rss_bytes",
            "vm_hwm_bytes",
            "pss_bytes",
            "mem_available_bytes",
            "swap_free_bytes",
            "threads",
        ),
        optional_empty_cols=("start_ticks", "pss_bytes", "mem_available_bytes", "swap_free_bytes", "threads"),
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
            for value, expected in ((block["noise_bound_pct"], abs(change)),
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

        # Determine steady window timestamps from phase_events.jsonl (or boundary_phase fallback)
        ev_t: dict[str, int] = {}
        for ev in sorted(
            (e for e in phase_events if isinstance(e, Mapping) and _parse_finite_float(e.get("t_mono_ns")) is not None),
            key=lambda e: int(round(float(e["t_mono_ns"]))),
        ):
            ev_t.setdefault(str(ev.get("phase")), int(round(float(ev["t_mono_ns"]))))

        steady_vals: list[int] = []
        if "steady_start" in ev_t:
            t_steady = ev_t["steady_start"]
            t_pre = ev_t.get("pre_exit")
            steady_vals = [
                v for t, v, _ in rss_vals_all
                if t >= t_steady and (t_pre is None or t <= t_pre)
            ]
        if not steady_vals and rss_vals_all:
            # Fallback using boundary_phase tags inside rss_trace.csv
            in_steady_span = False
            for _, v, bph in rss_vals_all:
                if bph in ("steady_start", "steady", "steady_state"):
                    in_steady_span = True
                if in_steady_span:
                    steady_vals.append(v)
                if bph == "pre_exit":
                    in_steady_span = False
        if not steady_vals and rss_vals_all:
            steady_vals = [v for _, v, _ in rss_vals_all]

        steady_rss_median_bytes = _quantile_r7(steady_vals, 0.5) if steady_vals else None
        sampled_rss_max_bytes = max((v for _, v, _ in rss_vals_all), default=None)

        recomputed["memory"] = {
            "n_rows": n_rows,
            "vm_hwm_bytes": vm_hwm_bytes,
            "sampled_rss_max_bytes": sampled_rss_max_bytes,
            "steady_rss_median_bytes": steady_rss_median_bytes,
            "phases_present": sorted({str(e.get("phase")) for e in phase_events if isinstance(e, Mapping) and "phase" in e}),
        }

        ms_doc = _load_json_dict(ms_path)
        if ms_doc is not None:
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
    cal = task.get("calibration_parameters") or {}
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
                require(abs(wall - float(row["wall_ms"])) <= 0.0021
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
            bounds = []
            for key in ("empty_per_window_ms", "repeat_abs_diff_ms"):
                values = b[key]
                require(len(values) == repeats and min(values) >= 0, key)
                bounds.append(_quantile_r7(values, 0.95))
            require(_is_close(b["bound_ms"], max(bounds), tol=1e-8), "timing bound")
    elif kind in ("empty_shell", "memory_startup"):
        doc = documents["memory_startup_row.json"]
        require(doc.get("prediction_ok", True) not in (False, 0, "0"), "invalid prediction")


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
