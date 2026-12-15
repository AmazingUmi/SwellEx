#!/usr/bin/env python3
"""Pure-stdlib Topic 11 Jetson Orin NX independent auditor and summarizer.

Independently audits and recomputes EVERY Topic 11 metric from raw evidence
(never trusting pre-aggregated numbers from Jetson) using 100% Python 3.10+
standard library only (zero third-party numerical/plotting libraries and zero
Python 3.11+ exclusive APIs).

Strict guarantees:
  - Protected-directory guard: refuses writing into any of the 10 protected
    historical summary directories (``PROTECTED_OUTPUT_DIRS``).
  - Exact key-set verification against ``doc/topic11-asset-plan.csv``:
      * 30 static footprint entries (binary KiB/MiB/GiB units, unified memory
        RSS and CUDA peaks kept separate and never summed).
      * 116 formal fidelity paths (30 CPU + 30 GPU native + 8 GPU static +
        24 TRT FP32 + 24 TRT accel) + 24 FP16 diagnostic probes; exact
        700-window verification and row-by-row streaming NPY v1.0 ``<f4``
        score comparison for all 8 discrete models.
      * Per power mode (``15W``, ``10W``): 333 latency + 138 power = 471 keys
        (dual-mode: 666 latency + 276 power = 942 keys), with exact timed
        window accounting ``233100 - 600 * S``.
  - Strict negative controls: rejects duplicate valid records, missing keys or
    windows, fake/tampered ``.done.json`` markers, corrupt/non-v1.0/object/NaN
    NPY files, zero-filled or empty steady-state telemetry, invalid 1 Hz replay
    skips without dual ``>= 1000 ms`` proof, failed fidelity referenced by
    latency/power records, three-round ``CV >= 0.10`` (strict ``< 0.10``),
    hardware mode contract violations, cooldown failures, and missing or
    mismatched closing validation gates (never writing ``status="PASS"``
    without all 4 verified gates and equal ``code_sha256``).

CLI::

    python3 -B scripts/remote_workflow/topic11_jetson_edge_summary.py \\
        --asset-plan doc/topic11-asset-plan.csv \\
        --raw-dir output/data/topic11-jetson-edge-summary/raw \\
        [--bundle-dir PATH] \\
        --output-dir output/data/topic11-jetson-edge-summary \\
        [--modes 15W 10W] \\
        [--gates-json PATH] \\
        [--closing-gates-json PATH] \\
        [--allow-provisional]
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import operator
from pathlib import Path
import re
import sys
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.remote_workflow.edge_benchmark import (  # noqa: E402
    BATCH_SCHEMA_VERSION,
    CV_MAX_STRICT_LT,
    FIDELITY_THRESHOLDS,
    FIRST_WINDOW_CENTER_S,
    POWER_MODE_CONTRACTS,
    REALTIME_DEADLINE_MS,
    ROUNDS,
    SLOW_PROBE_THRESHOLD_MS,
    WINDOW_COUNT,
    assert_not_protected_output_dir,
    atomic_write_json,
    atomic_write_text,
    build_expected_keys,
    iter_npy_v1_f32_rows,
    load_asset_plan,
    read_npy_v1_f32_meta,
    sample_cv,
    sha256_file,
    utc_now_iso,
    validate_safe_relpath,
)

DEFAULT_ASSET_PLAN = PROJECT / "doc" / "topic11-asset-plan.csv"
DEFAULT_OUTPUT_DIR = PROJECT / "output" / "data" / "topic11-jetson-edge-summary"

QUANTILE_METHOD = "linear_inclusive_r7"
KIB = 1024.0
MIB = 1024.0 * 1024.0
GIB = 1024.0 * 1024.0 * 1024.0
UNIFIED_MEMORY_NOTE = (
    "Jetson unified memory: peak_rss_mib and peak_cuda_mib overlap and must not be summed."
)

# Canonical formal fidelity backends (116 = 30 cpu + 30 gpu_native + 8 gpu_static + 24 trt_fp32 + 24 trt_accel)
FIDELITY_BACKEND_ALIASES: dict[str, str] = {
    "cpu_fp32": "cpu_fp32",
    "cpu": "cpu_fp32",
    "gpu_native_fp32": "gpu_native_fp32",
    "gpu_native": "gpu_native_fp32",
    "gpu_static_fp32": "gpu_static_fp32",
    "gpu_static": "gpu_static_fp32",
    "trt_fp32": "trt_fp32",
    "trt_accel": "trt_accel",
}
FIDELITY_BACKEND_ORDER: tuple[str, ...] = (
    "cpu_fp32",
    "gpu_native_fp32",
    "gpu_static_fp32",
    "trt_fp32",
    "trt_accel",
)
BENCHMARK_BACKEND_TO_FIDELITY: dict[str, str] = {
    "cpu1": "cpu_fp32",
    "cpu4": "cpu_fp32",
    "gpu_native": "gpu_native_fp32",
    "gpu_static": "gpu_static_fp32",
    "trt_fp32": "trt_fp32",
    "trt_accel": "trt_accel",
}
KNOWN_BENCHMARK_BACKENDS: tuple[str, ...] = (
    "gpu_native",
    "gpu_static",
    "trt_accel",
    "trt_fp32",
    "cpu1",
    "cpu4",
)
VALID_ATTEMPT_STATUSES: frozenset[str] = frozenset(
    {"PASS", "VALID", "OK", "COMPLETE", "COMPLETED", "SUCCESS"}
)
INVALID_ATTEMPT_STATUSES: frozenset[str] = frozenset(
    {
        "FAIL",
        "FAILED",
        "INVALID",
        "ABORTED",
        "SUPERSEDED",
        "INTERRUPTED",
        "ERROR",
        "STALE",
        "COOLDOWN_TIMEOUT",
    }
)
MARKER_RE = re.compile(
    r"^(latency|power)__r(\d+)__([a-z0-9_]+)__([A-Za-z0-9_]+)\.done\.json$"
)
ATTEMPT_RE = re.compile(r"^attempt_(\d+)$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

QUICK_REQUIRED_CHECKS: tuple[str, ...] = (
    "snapshot_integrity",
    "environment",
    "python_quick",
    "data_numerical",
    "source_unchanged_after_validation",
)
SMOKE_EXTRA_PASS_CHECKS: tuple[str, ...] = (
    "dataset_contract",
    "checkpoint_resume",
    "visualization",
)


# ---------------------------------------------------------------------------
# Strict stdlib JSON, numeric, NPY, quantile, and formatting helpers
# ---------------------------------------------------------------------------


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant forbidden: {token!r}")


def load_strict_json(path: Path | str) -> Any:
    """Parse JSON strictly, rejecting NaN / Infinity / -Infinity."""
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite_json)


def compute_study_code_sha256(manifest: dict[str, Any]) -> str:
    """Pure Python 3.10+ replica of paper_study.study_code_sha256."""
    raw_files = manifest.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError("Manifest missing non-empty 'files' list for study_code_sha256")
    files = [
        rec
        for rec in raw_files
        if isinstance(rec, dict)
        and isinstance(rec.get("path"), str)
        and (
            (rec["path"].startswith("scripts/") and rec["path"].endswith(".py"))
            or rec["path"] in {"uv.lock", "pyproject.toml", ".python-version"}
        )
    ]
    canonical = json.dumps({"files": files}, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_strict_float(raw: Any, field: str) -> float:
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"{field}: expected finite float, got {raw!r}")
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            raise ValueError(f"{field}: empty float string")
        val = float(s)
    elif isinstance(raw, (int, float)):
        val = float(raw)
    else:
        raise ValueError(f"{field}: unsupported type {type(raw).__name__}")
    if not math.isfinite(val):
        raise ValueError(f"{field}: non-finite float {val!r}")
    return val


def parse_optional_float(raw: Any, field: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    return parse_strict_float(raw, field)


def parse_strict_int(raw: Any, field: str) -> int:
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"{field}: expected int, got {raw!r}")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            raise ValueError(f"{field}: empty int string")
        return int(s)
    raise ValueError(f"{field}: expected int, got {type(raw).__name__}")


def quantile_linear_r7(values: list[float], q: float) -> float:
    """Linear-interpolation quantile (R type 7 / NumPy default 'linear')."""
    if not values:
        raise ValueError("Cannot compute quantile of empty sequence")
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"Quantile q must be in [0, 1], got {q}")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("Non-finite value in quantile computation")
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def mean_std_sample(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof=1; 0.0 when len == 1)."""
    if not values:
        raise ValueError("Cannot compute mean/std of empty sequence")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("Non-finite value in mean/std computation")
    m = math.fsum(values) / len(values)
    if len(values) < 2:
        return m, 0.0
    var = math.fsum((v - m) ** 2 for v in values) / (len(values) - 1)
    return m, math.sqrt(var)


def compute_series_stats(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("Empty series for stats")
    m, sd = mean_std_sample(values)
    ordered = sorted(values)
    return {
        "mean": m,
        "std": sd,
        "min": ordered[0],
        "median": quantile_linear_r7(ordered, 0.50),
        "p95": quantile_linear_r7(ordered, 0.95),
        "p99": quantile_linear_r7(ordered, 0.99),
        "max": ordered[-1],
    }


def _all_finite_f32_row(vals: tuple[float, ...]) -> bool:
    """Fast exact finiteness check for a float32 tuple (handles NaN, +Inf, -Inf, +Inf-Inf)."""
    try:
        return math.isfinite(math.fsum(vals))
    except (ValueError, OverflowError):
        return False


def compare_npy_v1_f32_files(
    got_path: Path | str,
    ref_path: Path | str,
    *,
    expected_leading_dim: int = WINDOW_COUNT,
    expected_exact_shape: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Strictly validate and stream-compare two NPY v1.0 <f4 C-order files row-by-row."""
    gp = Path(got_path)
    rp = Path(ref_path)
    if not gp.is_file():
        raise FileNotFoundError(f"Missing score NPY file: {gp}")
    if not rp.is_file():
        raise FileNotFoundError(f"Missing reference score NPY file: {rp}")

    g_meta = read_npy_v1_f32_meta(gp)
    r_meta = read_npy_v1_f32_meta(rp)
    g_shape = tuple(int(d) for d in g_meta["shape"])
    r_shape = tuple(int(d) for d in r_meta["shape"])

    if g_shape != r_shape:
        raise ValueError(f"{gp.name}: shape {g_shape} != reference shape {r_shape}")
    if g_shape[0] != expected_leading_dim:
        raise ValueError(f"{gp.name}: leading dim {g_shape[0]} != expected {expected_leading_dim}")
    if expected_exact_shape is not None and g_shape != expected_exact_shape:
        raise ValueError(f"{gp.name}: shape {g_shape} != required {expected_exact_shape}")

    max_diff = 0.0
    worst_row = -1
    argmax_flips = 0
    rows_seen = 0

    for (gi, g_vals), (ri, r_vals) in zip(
        iter_npy_v1_f32_rows(gp, expected_shape=g_shape),
        iter_npy_v1_f32_rows(rp, expected_shape=r_shape),
    ):
        if gi != ri:
            raise ValueError(f"{gp.name}: row index mismatch {gi} != {ri}")
        if not _all_finite_f32_row(g_vals):
            raise ValueError(f"{gp.name}: non-finite value (NaN/Inf) in row {gi}")
        if not _all_finite_f32_row(r_vals):
            raise ValueError(f"{rp.name}: non-finite value (NaN/Inf) in reference row {ri}")
        row_max = max(map(abs, map(operator.sub, g_vals, r_vals)))
        if row_max > max_diff or worst_row < 0:
            max_diff = float(row_max)
            worst_row = int(gi)
        g_best = g_vals.index(max(g_vals))
        r_best = r_vals.index(max(r_vals))
        if g_best != r_best:
            argmax_flips += 1
        rows_seen += 1

    if rows_seen != expected_leading_dim:
        raise ValueError(f"{gp.name}: streamed {rows_seen} rows != expected {expected_leading_dim}")

    return {
        "shape": list(g_shape),
        "max_abs_diff": max_diff,
        "worst_row_idx": worst_row,
        "argmax_flip_count": argmax_flips,
        "got_sha256": sha256_file(gp),
        "ref_sha256": sha256_file(rp),
    }


def _fmt_csv_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Refusing to serialize non-finite float to CSV: {val!r}")
        return f"{val:.6f}".rstrip("0").rstrip(".") if abs(val) >= 1e-4 or val == 0.0 else f"{val:.6e}"
    return str(val)


def _fmt_md_cell(val: Any) -> str:
    if val is None or val == "":
        return "—"
    s = _fmt_csv_value(val)
    return s.replace("|", "\\|").replace("\n", " ")


def write_csv_and_md(
    output_dir: Path,
    stem: str,
    fieldnames: list[str],
    rows: list[dict[str, Any]],
    *,
    title: str,
    note: str | None = None,
) -> tuple[Path, Path]:
    """Write matching <stem>.csv and <stem>.md atomically with identical values/missing markers."""
    csv_path = output_dir / f"{stem}.csv"
    md_path = output_dir / f"{stem}.md"

    # Serialize CSV
    import io

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(fieldnames)
    for row in rows:
        writer.writerow([_fmt_csv_value(row.get(col)) for col in fieldnames])
    atomic_write_text(csv_path, buf.getvalue())

    # Serialize Markdown with exact matching formatted cells
    md_lines = [f"# {title}", ""]
    if note:
        md_lines.append(note)
        md_lines.append("")
    md_lines.append("| " + " | ".join(fieldnames) + " |")
    md_lines.append("| " + " | ".join("---" for _ in fieldnames) + " |")
    for row in rows:
        md_lines.append("| " + " | ".join(_fmt_md_cell(row.get(col)) for col in fieldnames) + " |")
    md_lines.append("")
    atomic_write_text(md_path, "\n".join(md_lines))
    return csv_path, md_path


def _check_is_hex64(val: Any) -> bool:
    return isinstance(val, str) and bool(HEX64_RE.fullmatch(val.strip().lower()))


def _resolve_within(root: Path, relpath: str, *, context: str) -> Path:
    cleaned = validate_safe_relpath(relpath)
    candidate = (root / cleaned).resolve()
    root_res = root.resolve()
    if candidate != root_res and root_res not in candidate.parents:
        raise ValueError(f"{context}: path escapes root ({cleaned!r})")
    return candidate


# ---------------------------------------------------------------------------
# Raw CSV / tegrastats parsers (never zero-fill; strict monotonic & finite)
# ---------------------------------------------------------------------------


def _find_col(fieldnames: list[str] | tuple[str, ...], candidates: tuple[str, ...]) -> str | None:
    lower_map = {c.strip().lower(): c for c in fieldnames}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def parse_ina3221_csv(path: Path | str) -> list[dict[str, Any]]:
    """Parse raw INA3221 telemetry CSV strictly (no zero-fill, monotonic timestamps)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing INA3221 CSV: {p}")
    with p.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{p.name}: empty or headerless INA3221 CSV")
        cols = list(reader.fieldnames)
        ts_col = _find_col(cols, ("mono_s", "timestamp_mono_s", "t_mono_s", "ts_mono_s", "monotonic_s", "elapsed_s"))
        if ts_col is None:
            raise ValueError(f"{p.name}: missing monotonic timestamp column in {cols}")

        vdd_in_w_col = _find_col(cols, ("vdd_in_w",))
        vdd_in_mw_col = _find_col(cols, ("vdd_in_mw",))
        if vdd_in_w_col is None and vdd_in_mw_col is None:
            raise ValueError(f"{p.name}: missing vdd_in_w/vdd_in_mw column in {cols}")

        cv_w_col = _find_col(cols, ("vdd_cpu_gpu_cv_w",))
        cv_mw_col = _find_col(cols, ("vdd_cpu_gpu_cv_mw",))
        soc_w_col = _find_col(cols, ("vdd_soc_w",))
        soc_mw_col = _find_col(cols, ("vdd_soc_mw",))
        tj_c_col = _find_col(cols, ("tj_c", "tj_degc"))
        tj_mc_col = _find_col(cols, ("tj_mc",))

        samples: list[dict[str, Any]] = []
        prev_ts: float | None = None
        for idx, raw in enumerate(reader):
            ts = parse_strict_float(raw.get(ts_col), f"{p.name}[{idx}].{ts_col}")
            if prev_ts is not None and ts < prev_ts - 1e-9:
                raise ValueError(
                    f"{p.name}[{idx}]: non-monotonic timestamp {ts} < {prev_ts}"
                )
            prev_ts = ts

            if vdd_in_w_col is not None:
                vdd_in_w = parse_strict_float(raw.get(vdd_in_w_col), f"{p.name}[{idx}].{vdd_in_w_col}")
            else:
                vdd_in_w = parse_strict_float(raw.get(vdd_in_mw_col), f"{p.name}[{idx}].{vdd_in_mw_col}") / 1000.0
            if vdd_in_w <= 0.0:
                raise ValueError(
                    f"{p.name}[{idx}]: non-positive vdd_in_w={vdd_in_w} (zero-filled or corrupt telemetry)"
                )

            cv_w: float | None = None
            if cv_w_col is not None:
                cv_w = parse_strict_float(raw.get(cv_w_col), f"{p.name}[{idx}].{cv_w_col}")
            elif cv_mw_col is not None:
                cv_w = parse_strict_float(raw.get(cv_mw_col), f"{p.name}[{idx}].{cv_mw_col}") / 1000.0
            if cv_w is not None and cv_w < 0.0:
                raise ValueError(f"{p.name}[{idx}]: negative vdd_cpu_gpu_cv_w={cv_w}")

            soc_w: float | None = None
            if soc_w_col is not None:
                soc_w = parse_strict_float(raw.get(soc_w_col), f"{p.name}[{idx}].{soc_w_col}")
            elif soc_mw_col is not None:
                soc_w = parse_strict_float(raw.get(soc_mw_col), f"{p.name}[{idx}].{soc_mw_col}") / 1000.0
            if soc_w is not None and soc_w < 0.0:
                raise ValueError(f"{p.name}[{idx}]: negative vdd_soc_w={soc_w}")

            tj_c: float | None = None
            if tj_c_col is not None:
                tj_c = parse_strict_float(raw.get(tj_c_col), f"{p.name}[{idx}].{tj_c_col}")
            elif tj_mc_col is not None:
                tj_c = parse_strict_float(raw.get(tj_mc_col), f"{p.name}[{idx}].{tj_mc_col}") / 1000.0

            samples.append(
                {
                    "mono_s": ts,
                    "vdd_in_w": vdd_in_w,
                    "vdd_cpu_gpu_cv_w": cv_w,
                    "vdd_soc_w": soc_w,
                    "tj_c": tj_c,
                }
            )

    if not samples:
        raise ValueError(f"{p.name}: zero telemetry rows")
    return samples


def parse_gpufreq_csv(path: Path | str) -> list[dict[str, Any]]:
    """Parse raw gpufreq/thermal CSV strictly (monotonic timestamps, explicit unit conversion)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing gpufreq CSV: {p}")
    with p.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{p.name}: empty or headerless gpufreq CSV")
        cols = list(reader.fieldnames)
        ts_col = _find_col(cols, ("mono_s", "timestamp_mono_s", "t_mono_s", "ts_mono_s", "elapsed_s"))
        if ts_col is None:
            raise ValueError(f"{p.name}: missing timestamp column in {cols}")
        gpu_hz_col = _find_col(cols, ("gpu_cur_freq_hz", "gpu_freq_hz", "cur_freq_hz", "freq_hz"))
        gpu_khz_col = _find_col(cols, ("gpu_cur_freq_khz", "gpu_freq_khz", "freq_khz"))
        gpu_mhz_col = _find_col(cols, ("gpu_cur_freq_mhz", "gpu_freq_mhz", "cur_freq_mhz", "freq_mhz"))
        if gpu_hz_col is None and gpu_khz_col is None and gpu_mhz_col is None:
            raise ValueError(f"{p.name}: missing GPU frequency column with explicit unit in {cols}")
        tj_c_col = _find_col(cols, ("tj_c", "tj_degc"))
        tj_mc_col = _find_col(cols, ("tj_mc",))
        cpu_khz_col = _find_col(cols, ("cpu_max_cur_khz", "cpu_cur_freq_khz", "cpu_freq_khz"))
        cpu_mhz_col = _find_col(cols, ("cpu_max_cur_mhz", "cpu_freq_mhz"))

        samples: list[dict[str, Any]] = []
        prev_ts: float | None = None
        for idx, raw in enumerate(reader):
            ts = parse_strict_float(raw.get(ts_col), f"{p.name}[{idx}].{ts_col}")
            if prev_ts is not None and ts < prev_ts - 1e-9:
                raise ValueError(f"{p.name}[{idx}]: non-monotonic timestamp {ts} < {prev_ts}")
            prev_ts = ts

            if gpu_mhz_col is not None:
                gpu_mhz = parse_strict_float(raw.get(gpu_mhz_col), f"{p.name}[{idx}].{gpu_mhz_col}")
            elif gpu_khz_col is not None:
                gpu_mhz = parse_strict_float(raw.get(gpu_khz_col), f"{p.name}[{idx}].{gpu_khz_col}") / 1000.0
            else:
                gpu_mhz = parse_strict_float(raw.get(gpu_hz_col), f"{p.name}[{idx}].{gpu_hz_col}") / 1.0e6
            if gpu_mhz < 0.0:
                raise ValueError(f"{p.name}[{idx}]: negative GPU frequency {gpu_mhz}")

            tj_c: float | None = None
            if tj_c_col is not None:
                tj_c = parse_optional_float(raw.get(tj_c_col), f"{p.name}[{idx}].{tj_c_col}")
            elif tj_mc_col is not None:
                v = parse_optional_float(raw.get(tj_mc_col), f"{p.name}[{idx}].{tj_mc_col}")
                tj_c = None if v is None else v / 1000.0

            cpu_mhz: float | None = None
            if cpu_mhz_col is not None:
                cpu_mhz = parse_optional_float(raw.get(cpu_mhz_col), f"{p.name}[{idx}].{cpu_mhz_col}")
            elif cpu_khz_col is not None:
                v = parse_optional_float(raw.get(cpu_khz_col), f"{p.name}[{idx}].{cpu_khz_col}")
                cpu_mhz = None if v is None else v / 1000.0

            samples.append(
                {
                    "mono_s": ts,
                    "gpu_freq_mhz": gpu_mhz,
                    "tj_c": tj_c,
                    "cpu_freq_mhz": cpu_mhz,
                }
            )
    if not samples:
        raise ValueError(f"{p.name}: zero gpufreq rows")
    return samples


def parse_tegrastats_txt(path: Path | str) -> dict[str, Any]:
    """Parse raw tegrastats log for max tj_c, max GPU MHz, and max CPU MHz."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing tegrastats file: {p}")
    text = p.read_text(encoding="utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"{p.name}: empty tegrastats log")

    cpu_freqs: list[float] = []
    gpu_freqs: list[float] = []
    tj_vals: list[float] = []
    parsed_lines = 0

    for ln in lines:
        if ln.startswith("#"):
            continue
        hit = False
        m_cpu = re.search(r"CPU\s*\[([^\]]+)\]", ln)
        if m_cpu:
            for freq_s in re.findall(r"@(\d+(?:\.\d+)?)", m_cpu.group(1)):
                cpu_freqs.append(float(freq_s))
                hit = True
        m_gpu = re.search(r"GR3D_FREQ\s+\d+%@\[?(\d+(?:\.\d+)?)\]?", ln)
        if m_gpu:
            gpu_freqs.append(float(m_gpu.group(1)))
            hit = True
        m_tj = re.search(r"\btj@(-?\d+(?:\.\d+)?)C\b", ln, re.IGNORECASE)
        if m_tj:
            tj_vals.append(float(m_tj.group(1)))
            hit = True
        if hit:
            parsed_lines += 1

    return {
        "line_count": len(lines),
        "parsed_lines": parsed_lines,
        "max_cpu_freq_mhz": max(cpu_freqs) if cpu_freqs else None,
        "max_gpu_freq_mhz": max(gpu_freqs) if gpu_freqs else None,
        "max_tj_c": max(tj_vals) if tj_vals else None,
    }


def parse_cooldown_csv(path: Path | str) -> dict[str, Any]:
    """Parse raw cooldown_thermal.csv strictly and recompute duration & end tj_c."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing cooldown CSV: {p}")
    with p.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{p.name}: empty cooldown CSV")
        cols = list(reader.fieldnames)
        ts_col = _find_col(cols, ("mono_s", "timestamp_mono_s", "t_mono_s", "elapsed_s"))
        tj_col = _find_col(cols, ("tj_c", "tj_degc"))
        tj_mc_col = _find_col(cols, ("tj_mc",))
        if ts_col is None or (tj_col is None and tj_mc_col is None):
            raise ValueError(f"{p.name}: missing timestamp or tj_c column in {cols}")

        ts_list: list[float] = []
        tj_list: list[float] = []
        prev_ts: float | None = None
        for idx, raw in enumerate(reader):
            ts = parse_strict_float(raw.get(ts_col), f"{p.name}[{idx}].{ts_col}")
            if prev_ts is not None and ts < prev_ts - 1e-9:
                raise ValueError(f"{p.name}[{idx}]: non-monotonic cooldown timestamp {ts} < {prev_ts}")
            prev_ts = ts
            if tj_col is not None:
                tj = parse_strict_float(raw.get(tj_col), f"{p.name}[{idx}].{tj_col}")
            else:
                tj = parse_strict_float(raw.get(tj_mc_col), f"{p.name}[{idx}].{tj_mc_col}") / 1000.0
            ts_list.append(ts)
            tj_list.append(tj)

    if len(ts_list) < 2:
        raise ValueError(f"{p.name}: cooldown requires at least 2 thermal samples, got {len(ts_list)}")
    return {
        "sample_count": len(ts_list),
        "start_mono_s": ts_list[0],
        "stop_mono_s": ts_list[-1],
        "duration_s": ts_list[-1] - ts_list[0],
        "start_tj_c": tj_list[0],
        "end_tj_c": tj_list[-1],
        "max_tj_c": max(tj_list),
    }


def parse_power_windows_csv(path: Path | str) -> list[dict[str, Any]]:
    """Parse sustained_windows.csv, replay_1hz_windows.csv, or fast_check_10win.csv."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing power windows CSV: {p}")
    with p.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{p.name}: empty windows CSV")
        cols = list(reader.fieldnames)
        wall_col = _find_col(cols, ("wall_ms", "total_wall_ms", "elapsed_ms"))
        if wall_col is None:
            raise ValueError(f"{p.name}: missing wall_ms column in {cols}")
        start_col = _find_col(cols, ("start_mono_s",))
        stop_col = _find_col(cols, ("stop_mono_s", "end_mono_s", "mono_s", "timestamp_mono_s"))

        rows: list[dict[str, Any]] = []
        prev_ts: float | None = None
        for idx, raw in enumerate(reader):
            wall_ms = parse_strict_float(raw.get(wall_col), f"{p.name}[{idx}].{wall_col}")
            if wall_ms <= 0.0:
                raise ValueError(f"{p.name}[{idx}]: non-positive wall_ms={wall_ms}")
            start_s = parse_strict_float(raw.get(start_col), f"{p.name}[{idx}].{start_col}") if start_col else None
            stop_s = parse_strict_float(raw.get(stop_col), f"{p.name}[{idx}].{stop_col}") if stop_col else None
            ref_ts = stop_s if stop_s is not None else start_s
            if ref_ts is not None:
                if prev_ts is not None and ref_ts < prev_ts - 1e-9:
                    raise ValueError(f"{p.name}[{idx}]: non-monotonic window timestamp {ref_ts} < {prev_ts}")
                prev_ts = ref_ts
            rows.append(
                {
                    "row_idx": idx,
                    "start_mono_s": start_s,
                    "stop_mono_s": stop_s,
                    "wall_ms": wall_ms,
                }
            )
    if not rows:
        raise ValueError(f"{p.name}: zero window rows")
    return rows


# ---------------------------------------------------------------------------
# Stage 1: Manifests, sealed archive check, and environment
# ---------------------------------------------------------------------------


def _audit_manifests_and_env(
    raw_dir: Path,
    bundle_dir: Path | None,
    plan_rows: list[dict[str, Any]],
    failures: list[str],
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "batch_id": None,
        "wave0_source_sha256": None,
        "code_sha256": None,
        "bundle_manifest_sha256": None,
        "env_manifest_sha256": None,
        "results_manifest_sealed": False,
        "results_manifest_sha256": None,
        "env_summary": {},
        "haiqin_ieee_fp32_references": {},
    }

    bm_path = raw_dir / "bundle_manifest.json"
    if not bm_path.is_file():
        failures.append(f"Missing raw bundle_manifest.json: {bm_path}")
    else:
        try:
            bm = load_strict_json(bm_path)
            if not isinstance(bm, dict):
                raise ValueError("bundle_manifest.json must be a JSON object")
            bm_sha = sha256_file(bm_path)
            info["bundle_manifest_sha256"] = bm_sha
            if bm.get("schema") and bm.get("schema") != BATCH_SCHEMA_VERSION:
                failures.append(
                    f"bundle_manifest.json schema {bm.get('schema')!r} != {BATCH_SCHEMA_VERSION!r}"
                )
            info["batch_id"] = bm.get("batch_id")
            info["wave0_source_sha256"] = bm.get("wave0_source_sha256")
            info["code_sha256"] = bm.get("code_sha256")
            if isinstance(bm.get("haiqin_ieee_fp32_references"), list):
                info["haiqin_ieee_fp32_references"] = {
                    str(item["config_id"]): item
                    for item in bm["haiqin_ieee_fp32_references"]
                    if isinstance(item, dict) and item.get("config_id")
                }
            if isinstance(bm.get("configs"), list) and len(bm["configs"]) != len(plan_rows):
                failures.append(
                    f"bundle_manifest.json config count {len(bm['configs'])} != {len(plan_rows)}"
                )
            if bundle_dir is not None:
                b_bm = bundle_dir / "bundle_manifest.json"
                if b_bm.is_file():
                    b_bm_sha = sha256_file(b_bm)
                    if b_bm_sha != bm_sha:
                        failures.append(
                            f"raw/bundle_manifest.json SHA256 ({bm_sha}) != bundle_dir/bundle_manifest.json ({b_bm_sha})"
                        )
        except Exception as exc:
            failures.append(f"Invalid bundle_manifest.json: {exc}")

    env_path = raw_dir / "env_manifest.json"
    if not env_path.is_file():
        failures.append(f"Missing raw env_manifest.json: {env_path}")
    else:
        try:
            env = load_strict_json(env_path)
            if not isinstance(env, dict):
                raise ValueError("env_manifest.json must be a JSON object")
            info["env_manifest_sha256"] = sha256_file(env_path)
            info["env_summary"] = {
                "hostname": env.get("hostname"),
                "board_model": env.get("board_model"),
                "l4t_release": env.get("l4t_release"),
                "kernel": env.get("kernel"),
                "python_version": env.get("python_version"),
                "packages": env.get("packages"),
                "cuda": env.get("cuda"),
                "trtexec_ok": env.get("trtexec_ok"),
            }
        except Exception as exc:
            failures.append(f"Invalid env_manifest.json: {exc}")

    # Verify optional sealed results_manifest.json if present
    rm_path = raw_dir / "results_manifest.json"
    if rm_path.is_file():
        try:
            rm = load_strict_json(rm_path)
            rm_sha = sha256_file(rm_path)
            info["results_manifest_sealed"] = True
            info["results_manifest_sha256"] = rm_sha
            rm_sha_file = raw_dir / "results_manifest.sha256"
            if rm_sha_file.is_file():
                recorded = rm_sha_file.read_text(encoding="utf-8").strip().split()[0]
                if recorded != rm_sha:
                    failures.append(
                        f"results_manifest.sha256 ({recorded}) != actual results_manifest.json ({rm_sha})"
                    )
            entries = rm.get("files")
            if not isinstance(entries, list):
                raise ValueError("results_manifest.json missing 'files' list")
            for item in entries:
                rel = validate_safe_relpath(str(item["relpath"]))
                fp = _resolve_within(raw_dir, rel, context="results_manifest")
                if not fp.is_file() or fp.is_symlink():
                    failures.append(f"results_manifest missing or symlinked file: {rel}")
                    continue
                if int(fp.stat().st_size) != int(item["size_bytes"]):
                    failures.append(
                        f"results_manifest size mismatch for {rel}: {fp.stat().st_size} != {item['size_bytes']}"
                    )
                    continue
                if sha256_file(fp) != str(item["sha256"]):
                    failures.append(f"results_manifest SHA256 mismatch for {rel}")
        except Exception as exc:
            failures.append(f"Invalid results_manifest.json: {exc}")

    return info


# ---------------------------------------------------------------------------
# Stage 2: Fidelity audit (frontend + 116 formal paths + 24 probes + NPY v1.0)
# ---------------------------------------------------------------------------


def _read_historical_prediction_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != WINDOW_COUNT:
        raise ValueError(f"{path.name}: expected {WINDOW_COUNT} rows, got {len(rows)}")
    parsed: list[dict[str, Any]] = []
    for idx, raw in enumerate(rows):
        parsed.append(
            {
                "window_idx": idx,
                "source_segment_idx": parse_strict_int(raw.get("source_segment_idx"), f"{path.name}[{idx}].source_segment_idx"),
                "window_center_s": parse_strict_float(raw.get("window_center_s"), f"{path.name}[{idx}].window_center_s"),
                "true_range_km": parse_strict_float(raw.get("true_range_km"), f"{path.name}[{idx}].true_range_km"),
                "pred_range_km": parse_strict_float(raw.get("pred_range_km"), f"{path.name}[{idx}].pred_range_km"),
            }
        )
    return parsed


def _parse_fidelity_prediction_csv(
    path: Path,
    *,
    allow_nonfinite: bool = False,
) -> dict[str, Any]:
    """Read fidelity prediction CSV strictly and validate 700 unique windows."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing fidelity predictions CSV: {path}")
    required_cols = (
        "window_idx",
        "source_segment_idx",
        "window_center_s",
        "true_range_km",
        "pred_range_km",
        "ref_range_km",
        "abs_err_true_m",
        "abs_diff_ref_m",
    )
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{path.name}: empty CSV")
        missing_cols = [c for c in required_cols if c not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"{path.name}: missing columns {missing_cols}")
        raw_rows = list(reader)

    if len(raw_rows) != WINDOW_COUNT:
        raise ValueError(f"{path.name}: expected exactly {WINDOW_COUNT} rows, got {len(raw_rows)}")

    rows: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    nonfinite_count = 0

    for idx, raw in enumerate(raw_rows):
        w_idx = parse_strict_int(raw["window_idx"], f"{path.name}[{idx}].window_idx")
        if w_idx < 0 or w_idx >= WINDOW_COUNT or w_idx in seen_ids:
            raise ValueError(f"{path.name}[{idx}]: duplicate or out-of-range window_idx={w_idx}")
        seen_ids.add(w_idx)
        seg_idx = parse_strict_int(raw["source_segment_idx"], f"{path.name}[{idx}].source_segment_idx")
        center_s = parse_strict_float(raw["window_center_s"], f"{path.name}[{idx}].window_center_s")
        expected_center = FIRST_WINDOW_CENTER_S + float(w_idx)
        if abs(center_s - expected_center) > 1.0e-4:
            raise ValueError(
                f"{path.name}[{idx}]: window_center_s={center_s} != expected {expected_center}"
            )
        true_km = parse_strict_float(raw["true_range_km"], f"{path.name}[{idx}].true_range_km")
        ref_km = parse_strict_float(raw["ref_range_km"], f"{path.name}[{idx}].ref_range_km")

        try:
            pred_km = parse_strict_float(raw["pred_range_km"], f"{path.name}[{idx}].pred_range_km")
        except ValueError:
            if not allow_nonfinite:
                raise
            pred_km = float("nan")
            nonfinite_count += 1

        stored_err_m = None
        stored_diff_m = None
        if math.isfinite(pred_km):
            stored_err_m = parse_optional_float(raw.get("abs_err_true_m"), f"{path.name}[{idx}].abs_err_true_m")
            stored_diff_m = parse_optional_float(raw.get("abs_diff_ref_m"), f"{path.name}[{idx}].abs_diff_ref_m")

        rows.append(
            {
                "window_idx": w_idx,
                "source_segment_idx": seg_idx,
                "window_center_s": center_s,
                "true_range_km": true_km,
                "pred_range_km": pred_km,
                "ref_range_km": ref_km,
                "stored_abs_err_true_m": stored_err_m,
                "stored_abs_diff_ref_m": stored_diff_m,
            }
        )

    if seen_ids != set(range(WINDOW_COUNT)):
        raise ValueError(f"{path.name}: window_idx set does not cover 0..{WINDOW_COUNT - 1}")
    rows.sort(key=lambda r: r["window_idx"])
    return {
        "rows": rows,
        "all_finite": nonfinite_count == 0,
        "nonfinite_count": nonfinite_count,
        "sha256": sha256_file(path),
    }


def _check_tf32_disabled(backend: str, rec: dict[str, Any], context: str) -> str | None:
    """Verify FP32 / TRT records did not run with TF32 enabled."""
    if backend in ("gpu_native_fp32", "gpu_static_fp32"):
        fp32_info = rec.get("fp32_info")
        if isinstance(fp32_info, dict):
            api = fp32_info.get("api")
            if api == "fp32_precision_ieee":
                if fp32_info.get("matmul_fp32_precision") != "ieee" or fp32_info.get("cudnn_fp32_precision") != "ieee":
                    return f"{context}: TF32 not disabled (fp32_precision={fp32_info})"
            elif api == "allow_tf32_false":
                if fp32_info.get("matmul_allow_tf32") is not False or fp32_info.get("cudnn_allow_tf32") is not False:
                    return f"{context}: TF32 not disabled (allow_tf32={fp32_info})"
    if backend in ("trt_fp32", "trt_accel"):
        if rec.get("no_tf32") is False:
            return f"{context}: TensorRT no_tf32 is False"
        cmd = rec.get("command")
        if isinstance(cmd, list) and "--noTF32" not in cmd:
            return f"{context}: TensorRT build command missing --noTF32"
    return None


def _audit_frontend_checks(raw_dir: Path, failures: list[str]) -> dict[str, Any]:
    fe_path = raw_dir / "fidelity" / "frontend_checks.json"
    summary: dict[str, Any] = {"status": "FAIL", "frontends": {}, "q3_ring_1ulp": None}
    if not fe_path.is_file():
        failures.append(f"Missing frontend_checks.json: {fe_path}")
        return summary
    try:
        raw = load_strict_json(fe_path)
        if not isinstance(raw, dict):
            raise ValueError("frontend_checks.json must be a JSON object")
    except Exception as exc:
        failures.append(f"Invalid frontend_checks.json: {exc}")
        return summary

    fe_map = raw.get("frontends") if isinstance(raw.get("frontends"), dict) else raw
    required_frontends = ("q1_scm", "q3_scm", "aca_author", "ld_native", "mtcl_native")
    all_ok = True

    for fk in required_frontends:
        entry = fe_map.get(fk)
        if not isinstance(entry, dict):
            failures.append(f"frontend_checks.json missing frontend {fk!r}")
            summary["frontends"][fk] = {"status": "MISSING"}
            all_ok = False
            continue
        try:
            n_win = parse_strict_int(entry.get("num_windows"), f"frontend.{fk}.num_windows")
            max_diff = parse_strict_float(entry.get("max_abs_diff"), f"frontend.{fk}.max_abs_diff")
        except ValueError as exc:
            failures.append(f"frontend_checks.json invalid {fk}: {exc}")
            summary["frontends"][fk] = {"status": "FAIL", "error": str(exc)}
            all_ok = False
            continue

        fe_errs: list[str] = []
        if n_win != WINDOW_COUNT:
            fe_errs.append(f"num_windows={n_win} != {WINDOW_COUNT}")
        if fk in ("q1_scm", "q3_scm"):
            if max_diff > FIDELITY_THRESHOLDS["scm_frontend_max_abs"]:
                fe_errs.append(
                    f"max_abs_diff={max_diff:.3e} > {FIDELITY_THRESHOLDS['scm_frontend_max_abs']:.1e}"
                )
        else:
            if not (max_diff < FIDELITY_THRESHOLDS["native_frontend_max_abs_strict_lt"]):
                fe_errs.append(
                    f"max_abs_diff={max_diff:.3e} not < {FIDELITY_THRESHOLDS['native_frontend_max_abs_strict_lt']:.1e}"
                )
        if fk == "aca_author":
            for branch in ("log_mel_max_abs_diff", "gcc_phat_max_abs_diff"):
                if branch in entry:
                    bval = parse_strict_float(entry[branch], f"frontend.{fk}.{branch}")
                    if not (bval < FIDELITY_THRESHOLDS["native_frontend_max_abs_strict_lt"]):
                        fe_errs.append(f"{branch}={bval:.3e} not < 1e-4")
        if fk == "mtcl_native":
            for mcol in ("selected_fft_bin_mismatches", "selected_freq_hz_mismatches"):
                if mcol not in entry:
                    fe_errs.append(f"missing {mcol}")
                else:
                    mcnt = parse_strict_int(entry[mcol], f"frontend.{fk}.{mcol}")
                    if mcnt != 0:
                        fe_errs.append(f"{mcol}={mcnt} != 0")

        passed = not fe_errs
        if not passed:
            all_ok = False
            failures.append(f"Frontend fidelity failed for {fk}: {'; '.join(fe_errs)}")
        summary["frontends"][fk] = {
            "num_windows": n_win,
            "max_abs_diff": max_diff,
            "status": "PASS" if passed else "FAIL",
            "errors": fe_errs,
        }

    q3_ulp = raw.get("q3_ring_1ulp") or raw.get("q3_ulp_check")
    if isinstance(q3_ulp, dict):
        try:
            max_ulp = parse_strict_int(q3_ulp.get("max_ulp"), "q3_ring_1ulp.max_ulp")
            ulp_ok = max_ulp <= 1
            if not ulp_ok:
                all_ok = False
                failures.append(f"Q3 same-environment ring buffer 1-ULP check failed: max_ulp={max_ulp} > 1")
            summary["q3_ring_1ulp"] = {"max_ulp": max_ulp, "status": "PASS" if ulp_ok else "FAIL"}
        except ValueError as exc:
            all_ok = False
            failures.append(f"Invalid q3_ring_1ulp entry: {exc}")
            summary["q3_ring_1ulp"] = {"status": "FAIL", "error": str(exc)}

    summary["status"] = "PASS" if all_ok else "FAIL"
    return summary


def _audit_fidelity(
    raw_dir: Path,
    bundle_dir: Path | None,
    plan_rows: list[dict[str, Any]],
    plan_by_id: dict[str, dict[str, Any]],
    bundle_info: dict[str, Any],
    failures: list[str],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    frontend_summary = _audit_frontend_checks(raw_dir, failures)

    fid_dir = raw_dir / "fidelity"
    rec_dir = fid_dir / "records"
    pred_dir = fid_dir / "predictions"
    score_dir = fid_dir / "scores"
    probe_dir = fid_dir / "probes"

    # Build expected 116 formal keys in canonical order (gpu_native_fp32 before trt_accel!)
    expected_formal_keys: list[tuple[str, str]] = []
    for row in plan_rows:
        cid = row["config_id"]
        expected_formal_keys.append((cid, "cpu_fp32"))
        expected_formal_keys.append((cid, "gpu_native_fp32"))
        if row["static_gpu"]:
            expected_formal_keys.append((cid, "gpu_static_fp32"))
        if row["trt"]:
            expected_formal_keys.append((cid, "trt_fp32"))
            expected_formal_keys.append((cid, "trt_accel"))
    if len(expected_formal_keys) != 116:
        raise RuntimeError(f"Internal error: expected 116 formal fidelity keys, built {len(expected_formal_keys)}")
    expected_formal_set = set(expected_formal_keys)

    # Discover all formal record JSONs on disk, catching duplicates and unknown keys
    discovered_files: dict[tuple[str, str], list[tuple[str, Path]]] = defaultdict(list)
    if rec_dir.is_dir():
        for p in sorted(rec_dir.glob("*.json")):
            if p.name.startswith("."):
                continue
            stem = p.stem
            if "__" not in stem:
                failures.append(f"Unexpected fidelity record filename without '__': {p.name}")
                continue
            cid, raw_be = stem.rsplit("__", 1)
            if cid not in plan_by_id:
                failures.append(f"Unknown config_id in fidelity record: {p.name}")
                continue
            canon_be = FIDELITY_BACKEND_ALIASES.get(raw_be)
            if canon_be is None:
                failures.append(f"Unknown fidelity backend {raw_be!r} in {p.name}")
                continue
            discovered_files[(cid, canon_be)].append((raw_be, p))
    else:
        failures.append(f"Missing fidelity records directory: {rec_dir}")

    for key, flist in sorted(discovered_files.items()):
        if len(flist) > 1:
            failures.append(
                f"Duplicate fidelity records for {key}: {[p.name for _, p in flist]}"
            )
        if key not in expected_formal_set:
            failures.append(f"Unexpected extra formal fidelity key {key}: {[p.name for _, p in flist]}")

    # Check fidelity_index.json if present (must match bundle_manifest_sha256 if recorded)
    fidx_path = fid_dir / "fidelity_index.json"
    if fidx_path.is_file():
        try:
            fidx = load_strict_json(fidx_path)
            b_sha = bundle_info.get("bundle_manifest_sha256")
            if b_sha and fidx.get("bundle_manifest_sha256") and fidx["bundle_manifest_sha256"] != b_sha:
                failures.append(
                    f"fidelity_index.json bundle_manifest_sha256 mismatch: {fidx['bundle_manifest_sha256']} != {b_sha}"
                )
        except Exception as exc:
            failures.append(f"Invalid fidelity_index.json: {exc}")

    # Load historical prediction CSVs once if bundle_dir is available
    hist_preds_by_cid: dict[str, list[dict[str, Any]]] = {}
    if bundle_dir is not None:
        for row in plan_rows:
            cid = row["config_id"]
            hpath = bundle_dir / row["prediction_relpath"]
            if hpath.is_file():
                actual_sha = sha256_file(hpath)
                if actual_sha != row["prediction_sha256"]:
                    failures.append(
                        f"{cid}: bundle historical prediction CSV SHA256 mismatch "
                        f"({actual_sha} != {row['prediction_sha256']})"
                    )
                else:
                    try:
                        hist_preds_by_cid[cid] = _read_historical_prediction_csv(hpath)
                    except Exception as exc:
                        failures.append(f"{cid}: failed reading bundle historical CSV: {exc}")

    # Load verified haiqin strict IEEE FP32 reference CSVs if declared in bundle_manifest.json
    ieee_refs_meta: dict[str, dict[str, Any]] = bundle_info.get("haiqin_ieee_fp32_references") or {}
    ieee_preds_by_cid: dict[str, list[dict[str, Any]]] = {}
    verified_tf32_gap_cids: set[str] = set()
    for cid, irec in sorted(ieee_refs_meta.items()):
        rel = irec.get("csv_relpath")
        expected_sha = irec.get("csv_sha256")
        if rel:
            cand_bases = [b for b in (bundle_dir, raw_dir) if b is not None]
            found_p: Path | None = None
            for base in cand_bases:
                p = _resolve_within(base, validate_safe_relpath(str(rel)), context=f"haiqin_ieee_ref:{cid}")
                if p.is_file():
                    found_p = p
                    break
            if found_p is not None:
                actual_sha = sha256_file(found_p)
                if expected_sha and actual_sha != str(expected_sha):
                    failures.append(
                        f"{cid}: haiqin IEEE FP32 ref CSV SHA256 mismatch ({actual_sha} != {expected_sha})"
                    )
                else:
                    try:
                        ieee_preds_by_cid[cid] = _read_historical_prediction_csv(found_p)
                    except Exception as exc:
                        failures.append(f"{cid}: failed reading haiqin IEEE FP32 ref CSV: {exc}")
        repro = irec.get("tf32_repro_check")
        if (
            irec.get("historical_tf32_provenance_gap") is True
            and isinstance(repro, dict)
            and repro.get("verified_tf32_origin") is True
        ):
            try:
                r_dmae = parse_strict_float(repro.get("abs_delta_mae_m"), f"{cid}.tf32_repro.abs_delta_mae_m")
                r_max = parse_strict_float(repro.get("max_abs_diff_m"), f"{cid}.tf32_repro.max_abs_diff_m")
                if r_dmae <= 0.005 and r_max <= 0.005:
                    verified_tf32_gap_cids.add(cid)
            except ValueError:
                pass

    def _compute_metrics_vs_ieee_ref(
        pred_rows: list[dict[str, Any]],
        ieee_ref_rows: list[dict[str, Any]],
        context: str,
        row_errors: list[str],
    ) -> dict[str, Any]:
        err_pred_m: list[float] = []
        err_ieee_m: list[float] = []
        win_diffs_m: list[float] = []
        for idx, pr in enumerate(pred_rows):
            ir = ieee_ref_rows[idx]
            if abs(ir["true_range_km"] - pr["true_range_km"]) > 1.0e-5:
                row_errors.append(
                    f"{context}[{idx}]: true_range_km={pr['true_range_km']} disagrees with haiqin IEEE ref {ir['true_range_km']}"
                )
                break
            err_pred_m.append(abs(pr["pred_range_km"] - ir["true_range_km"]) * 1000.0)
            err_ieee_m.append(abs(ir["pred_range_km"] - ir["true_range_km"]) * 1000.0)
            win_diffs_m.append(abs(pr["pred_range_km"] - ir["pred_range_km"]) * 1000.0)
        if len(err_pred_m) != WINDOW_COUNT:
            return {
                "ieee_ref_mae_m": None,
                "abs_delta_mae_vs_ieee_m": None,
                "p99_abs_diff_vs_ieee_m": None,
                "max_abs_diff_vs_ieee_m": None,
            }
        mae_p = math.fsum(err_pred_m) / WINDOW_COUNT
        mae_i = math.fsum(err_ieee_m) / WINDOW_COUNT
        return {
            "ieee_ref_mae_m": mae_i,
            "abs_delta_mae_vs_ieee_m": abs(mae_p - mae_i),
            "p99_abs_diff_vs_ieee_m": quantile_linear_r7(win_diffs_m, 0.99),
            "max_abs_diff_vs_ieee_m": max(win_diffs_m),
        }

    def _resolve_discrete_ref_npy(cid: str, is_trt_accel: bool, gpu_raw_be: str) -> Path:
        if is_trt_accel:
            cand = score_dir / f"{cid}__{gpu_raw_be}.npy"
            if cand.is_file():
                return cand
            alt = score_dir / f"{cid}__gpu_native_fp32.npy"
            return alt if alt.is_file() else (score_dir / f"{cid}__gpu_native.npy")
        if bundle_dir is not None:
            p = bundle_dir / "supplementary" / "discrete_refs" / f"{cid}_scores.npy"
            if p.is_file():
                return p
        return raw_dir / "supplementary" / "discrete_refs" / f"{cid}_scores.npy"

    def _compute_metrics_from_rows(
        pred_rows: list[dict[str, Any]],
        *,
        discrete: bool,
        authoritative_ref_rows: list[dict[str, Any]] | None,
        context: str,
        row_errors: list[str],
    ) -> dict[str, Any]:
        err_pred_m: list[float] = []
        err_ref_m: list[float] = []
        win_diffs_m: list[float] = []

        for idx, pr in enumerate(pred_rows):
            true_km = pr["true_range_km"]
            pred_km = pr["pred_range_km"]
            ref_km = pr["ref_range_km"]

            if authoritative_ref_rows is not None:
                ar = authoritative_ref_rows[idx]
                if abs(ar["true_range_km"] - true_km) > 1.0e-5:
                    row_errors.append(
                        f"{context}[{idx}]: true_range_km={true_km} disagrees with reference {ar['true_range_km']}"
                    )
                    break
                if abs(ar["pred_range_km"] - ref_km) > 1.0e-5:
                    row_errors.append(
                        f"{context}[{idx}]: ref_range_km={ref_km} disagrees with authoritative reference {ar['pred_range_km']}"
                    )
                    break
                true_km = ar["true_range_km"]
                ref_km = ar["pred_range_km"]

            ep = abs(pred_km - true_km) * 1000.0
            er = abs(ref_km - true_km) * 1000.0
            wd = abs(pred_km - ref_km) * 1000.0

            if pr["stored_abs_err_true_m"] is not None and abs(pr["stored_abs_err_true_m"] - ep) > 1.0e-2:
                row_errors.append(
                    f"{context}[{idx}]: stored abs_err_true_m={pr['stored_abs_err_true_m']} != recomputed {ep:.6f}"
                )
                break
            if pr["stored_abs_diff_ref_m"] is not None and abs(pr["stored_abs_diff_ref_m"] - wd) > 1.0e-2:
                row_errors.append(
                    f"{context}[{idx}]: stored abs_diff_ref_m={pr['stored_abs_diff_ref_m']} != recomputed {wd:.6f}"
                )
                break

            err_pred_m.append(ep)
            err_ref_m.append(er)
            win_diffs_m.append(wd)

        if not err_pred_m or len(err_pred_m) != WINDOW_COUNT:
            return {
                "mae_m": None,
                "rmse_m": None,
                "ref_mae_m": None,
                "delta_mae_m": None,
                "abs_delta_mae_m": None,
                "p99_abs_diff_m": None,
                "max_abs_diff_m": None,
                "bin_flip_count": None,
                "max_jump_m": None,
            }

        mae_m = math.fsum(err_pred_m) / WINDOW_COUNT
        ref_mae_m = math.fsum(err_ref_m) / WINDOW_COUNT
        rmse_m = math.sqrt(math.fsum(e * e for e in err_pred_m) / WINDOW_COUNT)
        delta_mae_m = mae_m - ref_mae_m
        abs_delta_mae_m = abs(delta_mae_m)
        p99_diff_m = quantile_linear_r7(win_diffs_m, 0.99)
        max_diff_m = max(win_diffs_m)
        if discrete:
            flips = [d for d in win_diffs_m if d > 1.0e-3]
            bin_flip_count = len(flips)
            max_jump_m = max(flips) if flips else 0.0
        else:
            bin_flip_count = 0
            max_jump_m = 0.0

        return {
            "mae_m": mae_m,
            "rmse_m": rmse_m,
            "ref_mae_m": ref_mae_m,
            "delta_mae_m": delta_mae_m,
            "abs_delta_mae_m": abs_delta_mae_m,
            "p99_abs_diff_m": p99_diff_m,
            "max_abs_diff_m": max_diff_m,
            "bin_flip_count": bin_flip_count,
            "max_jump_m": max_jump_m,
        }

    # Audit all 116 formal fidelity paths
    formal_rows: list[dict[str, Any]] = []
    formal_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    gpu_native_rows_by_cid: dict[str, list[dict[str, Any]]] = {}
    gpu_native_raw_be_by_cid: dict[str, str] = {}

    for cid, canon_be in expected_formal_keys:
        prow = plan_by_id[cid]
        is_discrete = bool(prow["discrete"])
        is_trt_accel = canon_be == "trt_accel"
        ctx_str = f"fidelity:{cid}/{canon_be}"
        row_errors: list[str] = []

        flist = discovered_files.get((cid, canon_be), [])
        if len(flist) != 1:
            reason = "missing_fidelity_record" if not flist else "duplicate_fidelity_record"
            failures.append(f"{ctx_str}: {reason}")
            out_row = {
                "config_id": cid,
                "method": prow["method"],
                "protocol": prow["protocol"],
                "density": prow["density"],
                "asset_kind": prow["kind"],
                "model": prow["model"],
                "run_id": prow["run_id"],
                "discrete": int(is_discrete),
                "backend": canon_be,
                "is_formal": 1,
                "precision_actual": None,
                "num_windows": 0,
                "mae_m": None,
                "rmse_m": None,
                "ref_mae_m": None,
                "delta_mae_m": None,
                "abs_delta_mae_m": None,
                "p99_abs_diff_m": None,
                "max_abs_diff_m": None,
                "max_score_abs_diff": None,
                "score_argmax_flip_count": None,
                "bin_flip_count": None,
                "max_jump_m": None,
                "fallback_used": None,
                "protected_fp32_layer_count": None,
                "engine_sha256": None,
                "engine_size_bytes": None,
                "pred_csv_relpath": None,
                "ieee_ref_mae_m": None,
                "abs_delta_mae_vs_ieee_m": None,
                "p99_abs_diff_vs_ieee_m": None,
                "max_abs_diff_vs_ieee_m": None,
                "status_vs_historical_csv": None,
                "status_vs_haiqin_ieee_fp32": None,
                "historical_tf32_provenance_gap": int(cid in verified_tf32_gap_cids),
                "gate_basis": None,
                "status": "MISSING" if not flist else "FAIL",
                "fail_reason": reason,
            }
            formal_rows.append(out_row)
            formal_by_key[(cid, canon_be)] = out_row
            continue

        raw_be, rec_path = flist[0]
        if canon_be == "gpu_native_fp32":
            gpu_native_raw_be_by_cid[cid] = raw_be

        try:
            rec = load_strict_json(rec_path)
            if not isinstance(rec, dict):
                raise ValueError("record JSON is not a dict")
        except Exception as exc:
            rec = {}
            row_errors.append(f"invalid record JSON: {exc}")

        # Verify bundle_manifest_sha256 and identity inside record JSON
        b_sha = bundle_info.get("bundle_manifest_sha256")
        if b_sha and rec.get("bundle_manifest_sha256") and rec["bundle_manifest_sha256"] != b_sha:
            row_errors.append("bundle_manifest_sha256 mismatch")
        if rec.get("config_id") and rec["config_id"] != cid:
            row_errors.append(f"record config_id={rec['config_id']!r} != {cid!r}")

        # Check TF32 disabled
        tf32_err = _check_tf32_disabled(canon_be, rec, ctx_str)
        if tf32_err:
            row_errors.append(tf32_err)

        # Check MTCL Hermitian static wrapper equivalence if present
        weq = rec.get("wrapper_equiv")
        if isinstance(weq, dict) and "hermitian_max_abs_diff" in weq:
            try:
                h_diff = parse_strict_float(weq["hermitian_max_abs_diff"], f"{ctx_str}.hermitian_max_abs_diff")
                if h_diff > FIDELITY_THRESHOLDS["mtcl_hermitian_max_abs"]:
                    row_errors.append(f"MTCL hermitian_max_abs_diff={h_diff:.3e} > 1e-6")
            except ValueError as exc:
                row_errors.append(str(exc))

        # Parse & verify 700-window prediction CSV
        pcsv_path = pred_dir / f"{cid}__{raw_be}.csv"
        pred_rel = f"fidelity/predictions/{cid}__{raw_be}.csv"
        metrics: dict[str, Any] = {
            "mae_m": None,
            "rmse_m": None,
            "ref_mae_m": None,
            "delta_mae_m": None,
            "abs_delta_mae_m": None,
            "p99_abs_diff_m": None,
            "max_abs_diff_m": None,
            "bin_flip_count": None,
            "max_jump_m": None,
        }
        num_windows = 0
        ieee_metrics: dict[str, Any] = {
            "ieee_ref_mae_m": None,
            "abs_delta_mae_vs_ieee_m": None,
            "p99_abs_diff_vs_ieee_m": None,
            "max_abs_diff_vs_ieee_m": None,
        }
        try:
            parsed_csv = _parse_fidelity_prediction_csv(pcsv_path, allow_nonfinite=False)
            num_windows = len(parsed_csv["rows"])
            if rec.get("pred_csv_sha256") and parsed_csv["sha256"] != rec["pred_csv_sha256"]:
                row_errors.append(
                    f"pred_csv_sha256 mismatch ({parsed_csv['sha256']} != {rec['pred_csv_sha256']})"
                )
            if canon_be == "gpu_native_fp32":
                gpu_native_rows_by_cid[cid] = parsed_csv["rows"]

            auth_ref = (
                gpu_native_rows_by_cid.get(cid)
                if is_trt_accel
                else hist_preds_by_cid.get(cid)
            )
            if is_trt_accel and auth_ref is None:
                row_errors.append("missing valid Jetson gpu_native_fp32 reference predictions for trt_accel")
            metrics = _compute_metrics_from_rows(
                parsed_csv["rows"],
                discrete=is_discrete,
                authoritative_ref_rows=auth_ref,
                context=ctx_str,
                row_errors=row_errors,
            )
            if not is_trt_accel and cid in ieee_preds_by_cid and len(parsed_csv["rows"]) == WINDOW_COUNT:
                ieee_metrics = _compute_metrics_vs_ieee_ref(
                    parsed_csv["rows"],
                    ieee_preds_by_cid[cid],
                    ctx_str,
                    row_errors,
                )
        except Exception as exc:
            row_errors.append(f"predictions CSV error: {exc}")

        # Discrete score NPY v1.0 <f4 verification
        max_score_abs_diff: float | None = None
        score_argmax_flip_count: int | None = None
        if is_discrete:
            score_path = score_dir / f"{cid}__{raw_be}.npy"
            ref_score_path = _resolve_discrete_ref_npy(
                cid, is_trt_accel, gpu_native_raw_be_by_cid.get(cid, "gpu_native_fp32")
            )
            exact_shape = (WINDOW_COUNT, 49, 401) if prow["model"] == "scm_bartlett_mfp_range" else None
            try:
                if not score_path.is_file():
                    raise FileNotFoundError(f"missing discrete score NPY: {score_path.name}")
                if rec.get("score_npy_sha256") and sha256_file(score_path) != rec["score_npy_sha256"]:
                    raise ValueError(
                        f"score_npy_sha256 mismatch ({sha256_file(score_path)} != {rec['score_npy_sha256']})"
                    )
                cmp_res = compare_npy_v1_f32_files(
                    score_path,
                    ref_score_path,
                    expected_leading_dim=WINDOW_COUNT,
                    expected_exact_shape=exact_shape,
                )
                if exact_shape is None and (len(cmp_res["shape"]) != 2 or cmp_res["shape"][1] < 2):
                    raise ValueError(f"unexpected discrete logits shape {cmp_res['shape']}")
                max_score_abs_diff = cmp_res["max_abs_diff"]
                score_argmax_flip_count = cmp_res["argmax_flip_count"]
            except Exception as exc:
                row_errors.append(f"discrete NPY score error: {exc}")

        # Threshold evaluation (independently recomputed; ignore raw JSON status!)
        is_verified_tf32_gap = cid in verified_tf32_gap_cids
        status_vs_hist: str | None = None
        status_vs_ieee: str | None = None
        gate_basis = "jetson_gpu_native_fp32" if is_trt_accel else "historical_csv"

        if not row_errors:
            abs_dmae = metrics["abs_delta_mae_m"]
            max_wdiff = metrics["max_abs_diff_m"]
            if abs_dmae is None or max_wdiff is None:
                row_errors.append("missing recomputed fidelity metrics")
            elif is_trt_accel:
                if abs_dmae > FIDELITY_THRESHOLDS["trt_accel_delta_mae_m"]:
                    row_errors.append(
                        f"trt_accel abs_delta_mae_m={abs_dmae:.4f} > {FIDELITY_THRESHOLDS['trt_accel_delta_mae_m']}"
                    )
            elif is_discrete:
                hist_errs: list[str] = []
                if abs_dmae > FIDELITY_THRESHOLDS["fp32_delta_mae_m"]:
                    hist_errs.append(
                        f"discrete FP32 abs_delta_mae_m={abs_dmae:.4f} > {FIDELITY_THRESHOLDS['fp32_delta_mae_m']}"
                    )
                score_ok = (
                    max_score_abs_diff is not None
                    and max_score_abs_diff <= FIDELITY_THRESHOLDS["fp32_discrete_score_max_abs"]
                )
                if not score_ok:
                    hist_errs.append(
                        f"discrete FP32 max_score_abs_diff={max_score_abs_diff} > {FIDELITY_THRESHOLDS['fp32_discrete_score_max_abs']:.1e}"
                    )
                status_vs_hist = "PASS" if not hist_errs else "FAIL"
                if ieee_metrics["abs_delta_mae_vs_ieee_m"] is not None:
                    ieee_ok = (
                        ieee_metrics["abs_delta_mae_vs_ieee_m"] <= FIDELITY_THRESHOLDS["fp32_delta_mae_m"]
                        and score_ok
                    )
                    status_vs_ieee = "PASS" if ieee_ok else "FAIL"
                if hist_errs:
                    if is_verified_tf32_gap and status_vs_ieee == "PASS" and score_ok:
                        gate_basis = "haiqin_ieee_fp32_dual_ref"
                    else:
                        row_errors.extend(hist_errs)
            else:
                hist_errs = []
                if abs_dmae > FIDELITY_THRESHOLDS["fp32_delta_mae_m"]:
                    hist_errs.append(
                        f"continuous FP32 abs_delta_mae_m={abs_dmae:.4f} > {FIDELITY_THRESHOLDS['fp32_delta_mae_m']}"
                    )
                if max_wdiff > FIDELITY_THRESHOLDS["fp32_continuous_max_win_m"]:
                    hist_errs.append(
                        f"continuous FP32 max_abs_diff_m={max_wdiff:.4f} > {FIDELITY_THRESHOLDS['fp32_continuous_max_win_m']}"
                    )
                status_vs_hist = "PASS" if not hist_errs else "FAIL"
                ieee_errs: list[str] = []
                if ieee_metrics["abs_delta_mae_vs_ieee_m"] is not None and ieee_metrics["max_abs_diff_vs_ieee_m"] is not None:
                    if ieee_metrics["abs_delta_mae_vs_ieee_m"] > FIDELITY_THRESHOLDS["fp32_delta_mae_m"]:
                        ieee_errs.append(
                            f"vs_haiqin_ieee abs_delta_mae_m={ieee_metrics['abs_delta_mae_vs_ieee_m']:.4f} > {FIDELITY_THRESHOLDS['fp32_delta_mae_m']}"
                        )
                    if ieee_metrics["max_abs_diff_vs_ieee_m"] > FIDELITY_THRESHOLDS["fp32_continuous_max_win_m"]:
                        ieee_errs.append(
                            f"vs_haiqin_ieee max_abs_diff_m={ieee_metrics['max_abs_diff_vs_ieee_m']:.4f} > {FIDELITY_THRESHOLDS['fp32_continuous_max_win_m']}"
                        )
                    status_vs_ieee = "PASS" if not ieee_errs else "FAIL"
                if hist_errs:
                    if is_verified_tf32_gap and status_vs_ieee == "PASS":
                        gate_basis = "haiqin_ieee_fp32_dual_ref"
                    else:
                        row_errors.extend(hist_errs)
                        if is_verified_tf32_gap and ieee_errs:
                            row_errors.extend(ieee_errs)

        passed = not row_errors
        if not passed:
            failures.append(f"{ctx_str}: {'; '.join(row_errors)}")

        protected_layers = rec.get("protected_fp32_layers")
        protected_count = len(protected_layers) if isinstance(protected_layers, list) else (0 if is_trt_accel else None)
        precision_actual = rec.get("precision_actual") or ("fp32_no_tf32" if not is_trt_accel else "unknown")

        out_row = {
            "config_id": cid,
            "method": prow["method"],
            "protocol": prow["protocol"],
            "density": prow["density"],
            "asset_kind": prow["kind"],
            "model": prow["model"],
            "run_id": prow["run_id"],
            "discrete": int(is_discrete),
            "backend": canon_be,
            "is_formal": 1,
            "precision_actual": precision_actual,
            "num_windows": num_windows,
            "mae_m": metrics["mae_m"],
            "rmse_m": metrics["rmse_m"],
            "ref_mae_m": metrics["ref_mae_m"],
            "delta_mae_m": metrics["delta_mae_m"],
            "abs_delta_mae_m": metrics["abs_delta_mae_m"],
            "p99_abs_diff_m": metrics["p99_abs_diff_m"],
            "max_abs_diff_m": metrics["max_abs_diff_m"],
            "max_score_abs_diff": max_score_abs_diff,
            "score_argmax_flip_count": score_argmax_flip_count,
            "bin_flip_count": metrics["bin_flip_count"],
            "max_jump_m": metrics["max_jump_m"],
            "fallback_used": int(bool(rec.get("fallback_used"))) if is_trt_accel else None,
            "protected_fp32_layer_count": protected_count,
            "engine_sha256": rec.get("engine_sha256"),
            "engine_size_bytes": rec.get("engine_size_bytes"),
            "pred_csv_relpath": pred_rel if pcsv_path.is_file() else None,
            "ieee_ref_mae_m": ieee_metrics["ieee_ref_mae_m"],
            "abs_delta_mae_vs_ieee_m": ieee_metrics["abs_delta_mae_vs_ieee_m"],
            "p99_abs_diff_vs_ieee_m": ieee_metrics["p99_abs_diff_vs_ieee_m"],
            "max_abs_diff_vs_ieee_m": ieee_metrics["max_abs_diff_vs_ieee_m"],
            "status_vs_historical_csv": status_vs_hist,
            "status_vs_haiqin_ieee_fp32": status_vs_ieee,
            "historical_tf32_provenance_gap": int(is_verified_tf32_gap),
            "gate_basis": gate_basis,
            "status": "PASS" if passed else "FAIL",
            "fail_reason": "; ".join(row_errors) if row_errors else "",
        }
        formal_rows.append(out_row)
        formal_by_key[(cid, canon_be)] = out_row

    # Audit FP16 diagnostic probes (is_formal=0; probe failures are expected diagnostics, NOT audit failures)
    probe_rows: list[dict[str, Any]] = []
    if probe_dir.is_dir():
        for p in sorted(probe_dir.glob("*__trt_fp16_probe.json")):
            cid = p.name[: -len("__trt_fp16_probe.json")]
            if cid not in plan_by_id:
                failures.append(f"Unknown config_id in FP16 probe file: {p.name}")
                continue
            prow = plan_by_id[cid]
            is_discrete = bool(prow["discrete"])
            try:
                prec = load_strict_json(p)
            except Exception as exc:
                failures.append(f"Corrupt FP16 probe JSON {p.name}: {exc}")
                continue

            pcsv_prb = pred_dir / f"{cid}__trt_fp16_probe.csv"
            p_metrics: dict[str, Any] = {
                "mae_m": None,
                "rmse_m": None,
                "ref_mae_m": None,
                "delta_mae_m": None,
                "abs_delta_mae_m": None,
                "p99_abs_diff_m": None,
                "max_abs_diff_m": None,
                "bin_flip_count": None,
                "max_jump_m": None,
            }
            p_nwin = 0
            p_errs: list[str] = []
            if pcsv_prb.is_file():
                try:
                    parsed_p = _parse_fidelity_prediction_csv(pcsv_prb, allow_nonfinite=True)
                    p_nwin = len(parsed_p["rows"])
                    if parsed_p["all_finite"]:
                        p_metrics = _compute_metrics_from_rows(
                            parsed_p["rows"],
                            discrete=is_discrete,
                            authoritative_ref_rows=gpu_native_rows_by_cid.get(cid),
                            context=f"probe:{cid}",
                            row_errors=p_errs,
                        )
                        if (
                            p_metrics["abs_delta_mae_m"] is not None
                            and p_metrics["abs_delta_mae_m"] > FIDELITY_THRESHOLDS["trt_accel_delta_mae_m"]
                        ):
                            p_errs.append(
                                f"abs_delta_mae_m={p_metrics['abs_delta_mae_m']:.4f} > 0.50"
                            )
                    else:
                        p_errs.append(f"nonfinite_predictions={parsed_p['nonfinite_count']}")
                except Exception as exc:
                    p_errs.append(f"probe_csv_error:{exc}")
            else:
                p_errs.append(str(prec.get("fail_reason") or "probe_build_or_eval_failed"))

            p_max_score_diff: float | None = None
            p_argmax_flips: int | None = None
            if is_discrete:
                snpy_prb = score_dir / f"{cid}__trt_fp16_probe.npy"
                if snpy_prb.is_file():
                    ref_snpy = _resolve_discrete_ref_npy(
                        cid, True, gpu_native_raw_be_by_cid.get(cid, "gpu_native_fp32")
                    )
                    try:
                        c_res = compare_npy_v1_f32_files(snpy_prb, ref_snpy, expected_leading_dim=WINDOW_COUNT)
                        p_max_score_diff = c_res["max_abs_diff"]
                        p_argmax_flips = c_res["argmax_flip_count"]
                    except Exception as exc:
                        p_errs.append(f"probe_score_error:{exc}")

            probe_status = "PASS" if (not p_errs and p_metrics["abs_delta_mae_m"] is not None) else "FAIL"
            probe_rows.append(
                {
                    "config_id": cid,
                    "method": prow["method"],
                    "protocol": prow["protocol"],
                    "density": prow["density"],
                    "asset_kind": prow["kind"],
                    "model": prow["model"],
                    "run_id": prow["run_id"],
                    "discrete": int(is_discrete),
                    "backend": "trt_fp16_probe",
                    "is_formal": 0,
                    "precision_actual": prec.get("precision_actual") or "fp16",
                    "num_windows": p_nwin,
                    "mae_m": p_metrics["mae_m"],
                    "rmse_m": p_metrics["rmse_m"],
                    "ref_mae_m": p_metrics["ref_mae_m"],
                    "delta_mae_m": p_metrics["delta_mae_m"],
                    "abs_delta_mae_m": p_metrics["abs_delta_mae_m"],
                    "p99_abs_diff_m": p_metrics["p99_abs_diff_m"],
                    "max_abs_diff_m": p_metrics["max_abs_diff_m"],
                    "max_score_abs_diff": p_max_score_diff,
                    "score_argmax_flip_count": p_argmax_flips,
                    "bin_flip_count": p_metrics["bin_flip_count"],
                    "max_jump_m": p_metrics["max_jump_m"],
                    "fallback_used": 0,
                    "protected_fp32_layer_count": 0,
                    "engine_sha256": prec.get("engine_sha256"),
                    "engine_size_bytes": prec.get("engine_size_bytes"),
                    "pred_csv_relpath": f"fidelity/predictions/{cid}__trt_fp16_probe.csv" if pcsv_prb.is_file() else None,
                    "ieee_ref_mae_m": None,
                    "abs_delta_mae_vs_ieee_m": None,
                    "p99_abs_diff_vs_ieee_m": None,
                    "max_abs_diff_vs_ieee_m": None,
                    "status_vs_historical_csv": None,
                    "status_vs_haiqin_ieee_fp32": None,
                    "historical_tf32_provenance_gap": int(cid in verified_tf32_gap_cids),
                    "gate_basis": "jetson_gpu_native_fp32",
                    "status": probe_status,
                    "fail_reason": "; ".join(p_errs) if p_errs else "",
                }
            )

    all_rows = formal_rows + probe_rows
    return all_rows, formal_by_key, frontend_summary, probe_rows


# ---------------------------------------------------------------------------
# Stage 3: Static resources audit (30 entries, binary KiB/MiB/GiB units)
# ---------------------------------------------------------------------------


def _extract_bytes_field(entry: dict[str, Any], candidates: tuple[tuple[str, float], ...]) -> int | None:
    for key, scale in candidates:
        if key in entry and entry[key] is not None and entry[key] != "":
            val = parse_strict_float(entry[key], key)
            if val < 0.0:
                raise ValueError(f"Negative memory/size value for {key}: {val}")
            return int(round(val * scale))
    return None


def _audit_static_resources(
    raw_dir: Path,
    plan_rows: list[dict[str, Any]],
    plan_by_id: dict[str, dict[str, Any]],
    formal_fidelity_by_key: dict[tuple[str, str], dict[str, Any]],
    bundle_info: dict[str, Any],
    failures: list[str],
) -> list[dict[str, Any]]:
    sr_path = raw_dir / "static_resources" / "static_footprint_raw.json"
    if not sr_path.is_file():
        failures.append(f"Missing static_footprint_raw.json: {sr_path}")
        return []
    try:
        raw = load_strict_json(sr_path)
    except Exception as exc:
        failures.append(f"Invalid static_footprint_raw.json: {exc}")
        return []

    raw_list: list[dict[str, Any]] = []
    if isinstance(raw, list):
        raw_list = raw
    elif isinstance(raw, dict):
        b_sha = bundle_info.get("bundle_manifest_sha256")
        if b_sha and raw.get("bundle_manifest_sha256") and raw["bundle_manifest_sha256"] != b_sha:
            failures.append("static_footprint_raw.json bundle_manifest_sha256 mismatch")
        found_container = False
        for key in ("assets", "entries", "records", "items", "configs"):
            if key in raw:
                container = raw[key]
                if isinstance(container, list):
                    raw_list = container
                elif isinstance(container, dict):
                    raw_list = [{"config_id": k, **v} for k, v in container.items() if isinstance(v, dict)]
                found_container = True
                break
        if not found_container:
            # Flat dict keyed by config_id
            raw_list = [{"config_id": k, **v} for k, v in raw.items() if isinstance(v, dict) and k in plan_by_id]
    else:
        failures.append("static_footprint_raw.json has unsupported top-level JSON type")
        return []

    by_cid: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(raw_list):
        if not isinstance(item, dict) or "config_id" not in item:
            failures.append(f"static_footprint_raw.json entry[{idx}] missing config_id")
            continue
        cid = str(item["config_id"])
        if cid not in plan_by_id:
            failures.append(f"static_footprint_raw.json unknown config_id={cid!r}")
            continue
        if cid in by_cid:
            failures.append(f"static_footprint_raw.json duplicate config_id={cid!r}")
            continue
        by_cid[cid] = item

    missing = [r["config_id"] for r in plan_rows if r["config_id"] not in by_cid]
    if missing:
        failures.append(f"static_footprint_raw.json missing {len(missing)} configs: {missing}")

    rows_out: list[dict[str, Any]] = []
    for prow in plan_rows:
        cid = prow["config_id"]
        entry = by_cid.get(cid)
        if entry is None:
            continue
        try:
            total_params = parse_strict_int(entry.get("total_params", 0), f"{cid}.total_params")
            active_params = parse_strict_int(entry.get("active_params", 0), f"{cid}.active_params")
            inactive_params = parse_strict_int(
                entry.get("inactive_params", total_params - active_params), f"{cid}.inactive_params"
            )
            if total_params != active_params + inactive_params:
                failures.append(
                    f"static_footprint {cid}: total_params ({total_params}) != active ({active_params}) + inactive ({inactive_params})"
                )

            active_param_bytes = active_params * 4
            if "active_param_bytes_fp32" in entry and entry["active_param_bytes_fp32"] is not None:
                raw_apb = parse_strict_int(entry["active_param_bytes_fp32"], f"{cid}.active_param_bytes_fp32")
                if raw_apb != active_param_bytes:
                    failures.append(
                        f"static_footprint {cid}: active_param_bytes_fp32={raw_apb} != 4*active_params={active_param_bytes}"
                    )

            p_buf_cnt = parse_strict_int(entry.get("persistent_buffer_count", 0), f"{cid}.persistent_buffer_count")
            p_buf_bytes = parse_strict_int(entry.get("persistent_buffer_bytes", 0), f"{cid}.persistent_buffer_bytes")
            proto_rows = parse_strict_int(entry.get("active_prototype_rows", 0), f"{cid}.active_prototype_rows")
            proto_bytes = parse_strict_int(entry.get("active_prototype_bytes", 0), f"{cid}.active_prototype_bytes")
            accum_bytes = parse_strict_int(entry.get("training_accumulator_bytes", 0), f"{cid}.training_accumulator_bytes")
            ref_lib_bytes = parse_strict_int(entry.get("reference_library_bytes", 0), f"{cid}.reference_library_bytes")
            exp_tbl_bytes = parse_strict_int(entry.get("expanded_table_bytes", 0), f"{cid}.expanded_table_bytes")
            ckpt_bytes = parse_strict_int(entry.get("checkpoint_file_bytes", 0), f"{cid}.checkpoint_file_bytes")
            if ckpt_bytes <= 0:
                failures.append(f"static_footprint {cid}: non-positive checkpoint_file_bytes={ckpt_bytes}")

            if prow["kind"] in ("neural", "nativeq-target"):
                recomputed_deploy_bytes = active_param_bytes + p_buf_bytes + proto_bytes
            else:
                recomputed_deploy_bytes = ref_lib_bytes

            if "fp32_active_deploy_bytes" in entry and entry["fp32_active_deploy_bytes"] is not None:
                raw_dep = parse_strict_int(entry["fp32_active_deploy_bytes"], f"{cid}.fp32_active_deploy_bytes")
                if raw_dep != recomputed_deploy_bytes:
                    failures.append(
                        f"static_footprint {cid}: fp32_active_deploy_bytes={raw_dep} != recomputed {recomputed_deploy_bytes}"
                    )

            # Engine bytes: cross-populate & cross-check with fidelity records
            trt_fp32_bytes = _extract_bytes_field(
                entry,
                (("trt_fp32_engine_bytes", 1.0), ("engine_fp32_bytes", 1.0), ("trt_fp32_engine_mib", MIB)),
            )
            trt_accel_bytes = _extract_bytes_field(
                entry,
                (
                    ("trt_accel_engine_bytes", 1.0),
                    ("engine_accel_bytes", 1.0),
                    ("trt_engine_bytes", 1.0),
                    ("trt_accel_engine_mib", MIB),
                ),
            )
            if prow["trt"]:
                fid32 = formal_fidelity_by_key.get((cid, "trt_fp32"))
                if fid32 and fid32.get("engine_size_bytes") is not None:
                    f32_b = int(fid32["engine_size_bytes"])
                    if trt_fp32_bytes is not None and trt_fp32_bytes != f32_b:
                        failures.append(
                            f"static_footprint {cid}: trt_fp32 engine bytes {trt_fp32_bytes} != fidelity {f32_b}"
                        )
                    trt_fp32_bytes = f32_b
                fidacc = formal_fidelity_by_key.get((cid, "trt_accel"))
                if fidacc and fidacc.get("engine_size_bytes") is not None:
                    facc_b = int(fidacc["engine_size_bytes"])
                    if trt_accel_bytes is not None and trt_accel_bytes != facc_b:
                        failures.append(
                            f"static_footprint {cid}: trt_accel engine bytes {trt_accel_bytes} != fidelity {facc_b}"
                        )
                    trt_accel_bytes = facc_b
            else:
                trt_fp32_bytes = None
                trt_accel_bytes = None

            peak_rss_bytes = _extract_bytes_field(
                entry,
                (("peak_rss_bytes", 1.0), ("peak_rss_kib", KIB), ("peak_rss_mib", MIB)),
            )
            peak_cuda_bytes = _extract_bytes_field(
                entry,
                (
                    ("peak_cuda_allocated_bytes", 1.0),
                    ("peak_cuda_bytes", 1.0),
                    ("cuda_peak_alloc_bytes", 1.0),
                    ("peak_cuda_mib", MIB),
                ),
            )
            peak_cuda_res_bytes = _extract_bytes_field(
                entry,
                (("peak_cuda_reserved_bytes", 1.0), ("peak_cuda_reserved_mib", MIB)),
            )

            macs_fc = (
                parse_strict_int(entry["macs_flop_counter"], f"{cid}.macs_flop_counter")
                if entry.get("macs_flop_counter") is not None
                else None
            )
            macs_thop = (
                parse_strict_int(entry["macs_thop"], f"{cid}.macs_thop")
                if entry.get("macs_thop") is not None
                else None
            )
            bartlett_exp_ms = (
                parse_strict_float(entry["bartlett_expand_time_ms"], f"{cid}.bartlett_expand_time_ms")
                if entry.get("bartlett_expand_time_ms") is not None
                else None
            )

            rows_out.append(
                {
                    "config_id": cid,
                    "method": prow["method"],
                    "protocol": prow["protocol"],
                    "density": prow["density"],
                    "asset_kind": prow["kind"],
                    "model": prow["model"],
                    "run_id": prow["run_id"],
                    "total_params": total_params,
                    "active_params": active_params,
                    "inactive_params": inactive_params,
                    "active_param_kib": active_param_bytes / KIB,
                    "active_param_mib": active_param_bytes / MIB,
                    "persistent_buffer_count": p_buf_cnt,
                    "persistent_buffer_kib": p_buf_bytes / KIB,
                    "active_prototype_rows": proto_rows,
                    "active_prototype_kib": proto_bytes / KIB,
                    "training_accumulator_kib": accum_bytes / KIB,
                    "reference_library_mib": (ref_lib_bytes / MIB) if ref_lib_bytes > 0 else None,
                    "expanded_table_gib": (exp_tbl_bytes / GIB) if exp_tbl_bytes > 0 else None,
                    "fp32_active_deploy_bytes": recomputed_deploy_bytes,
                    "fp32_active_deploy_kib": recomputed_deploy_bytes / KIB,
                    "fp32_active_deploy_mib": recomputed_deploy_bytes / MIB,
                    "under_1mib_fp32": int(recomputed_deploy_bytes < int(MIB)),
                    "checkpoint_file_mib": ckpt_bytes / MIB,
                    "trt_fp32_engine_mib": (trt_fp32_bytes / MIB) if trt_fp32_bytes is not None else None,
                    "trt_accel_engine_mib": (trt_accel_bytes / MIB) if trt_accel_bytes is not None else None,
                    "macs_flop_counter": macs_fc,
                    "macs_thop": macs_thop,
                    "macs_notes": str(entry.get("macs_notes") or ""),
                    "peak_rss_mib": (peak_rss_bytes / MIB) if peak_rss_bytes is not None else None,
                    "peak_cuda_mib": (peak_cuda_bytes / MIB) if peak_cuda_bytes is not None else None,
                    "peak_cuda_reserved_mib": (peak_cuda_res_bytes / MIB) if peak_cuda_res_bytes is not None else None,
                    "bartlett_expand_time_ms": bartlett_exp_ms,
                    "unified_memory_note": str(entry.get("unified_memory_note") or UNIFIED_MEMORY_NOTE),
                }
            )
        except Exception as exc:
            failures.append(f"static_footprint {cid}: parse/verify error: {exc}")

    return rows_out


# ---------------------------------------------------------------------------
# Stage 4: Per-mode hardware mode_check, idle baselines, slow_probe
# ---------------------------------------------------------------------------


def _audit_mode_check(mode_dir: Path, mode: str, failures: list[str]) -> dict[str, Any]:
    mc_path = mode_dir / "mode_check.json"
    contract = POWER_MODE_CONTRACTS[mode]
    out: dict[str, Any] = {"mode": mode, "status": "FAIL", "errors": []}
    if not mc_path.is_file():
        msg = f"{mode}: missing mode_check.json"
        failures.append(msg)
        out["errors"].append(msg)
        return out
    try:
        mc = load_strict_json(mc_path)
        if not isinstance(mc, dict):
            raise ValueError("mode_check.json must be a JSON object")
    except Exception as exc:
        msg = f"{mode}: invalid mode_check.json: {exc}"
        failures.append(msg)
        out["errors"].append(msg)
        return out

    actual = mc.get("actual") if isinstance(mc.get("actual"), dict) else mc
    errs: list[str] = []

    if mc.get("expected_mode") and mc["expected_mode"] != mode:
        errs.append(f"expected_mode={mc['expected_mode']!r} != {mode!r}")
    if "nvpmodel_q_rc" in actual and actual["nvpmodel_q_rc"] != 0:
        errs.append(f"nvpmodel_q_rc={actual['nvpmodel_q_rc']} != 0")
    if actual.get("mode_name") != contract["mode_name"]:
        errs.append(f"mode_name={actual.get('mode_name')!r} != {contract['mode_name']!r}")
    if actual.get("mode_id") != contract["mode_id"]:
        errs.append(f"mode_id={actual.get('mode_id')!r} != {contract['mode_id']!r}")

    conf_base = actual.get("active_conf_basename") or actual.get("conf_basename")
    if not conf_base and actual.get("active_conf_resolved"):
        conf_base = Path(str(actual["active_conf_resolved"])).name
    if conf_base != contract["conf_basename"]:
        errs.append(f"conf_basename={conf_base!r} != {contract['conf_basename']!r}")

    online = actual.get("cpu_online") or actual.get("online_cpus")
    if online != contract["online_cpus"]:
        errs.append(f"online_cpus={online!r} != {contract['online_cpus']!r}")

    cpu_freqs = actual.get("cpu_freqs")
    if isinstance(cpu_freqs, dict):
        for cpu in contract["cpu_indices"]:
            entry = cpu_freqs.get(f"cpu{cpu}") or cpu_freqs.get(str(cpu))
            khz = entry.get("scaling_max_freq_khz") if isinstance(entry, dict) else entry
            if khz != contract["cpu_max_khz"]:
                errs.append(f"cpu{cpu} max_khz={khz} != {contract['cpu_max_khz']}")
    elif "cpu_max_khz" in actual:
        if actual["cpu_max_khz"] != contract["cpu_max_khz"]:
            errs.append(f"cpu_max_khz={actual['cpu_max_khz']} != {contract['cpu_max_khz']}")
    else:
        errs.append("missing cpu_freqs / cpu_max_khz")

    gpu_max = actual.get("gpu_max_freq_hz") if "gpu_max_freq_hz" in actual else actual.get("gpu_max_hz")
    if gpu_max != contract["gpu_max_hz"]:
        errs.append(f"gpu_max_hz={gpu_max} != {contract['gpu_max_hz']}")

    tpl = actual.get("template_section") if isinstance(actual.get("template_section"), dict) else actual
    if "found_section" in tpl and not tpl["found_section"]:
        errs.append("nvpmodel template section not found")
    tpc_mask = tpl.get("tpc_pg_mask")
    if tpc_mask != contract["tpc_pg_mask"]:
        errs.append(f"tpc_pg_mask={tpc_mask} != {contract['tpc_pg_mask']}")
    emc_max = tpl.get("emc_max_freq") if "emc_max_freq" in tpl else tpl.get("emc_max_hz")
    if emc_max != contract["emc_max_hz"]:
        errs.append(f"emc_max_hz={emc_max} != {contract['emc_max_hz']}")

    if errs:
        for e in errs:
            failures.append(f"{mode} mode_check FAIL: {e}")
    out["status"] = "PASS" if not errs else "FAIL"
    out["errors"] = errs
    out["gpu_governor"] = actual.get("gpu_governor")
    out["nvfancontrol"] = actual.get("nvfancontrol")
    return out


def _audit_mode_baselines(mode_dir: Path, mode: str, failures: list[str]) -> dict[str, dict[str, Any]]:
    b_dir = mode_dir / "baselines"
    baselines: dict[str, dict[str, Any]] = {}
    if not b_dir.is_dir():
        failures.append(f"{mode}: missing baselines directory: {b_dir}")
        return baselines

    json_files = sorted(p for p in b_dir.glob("*.json") if not p.name.startswith("."))
    if not json_files:
        failures.append(f"{mode}: no baseline JSON files found in {b_dir}")
        return baselines

    for bp in json_files:
        bid = bp.stem
        try:
            meta = load_strict_json(bp)
            if not isinstance(meta, dict):
                raise ValueError("baseline JSON must be a dict")
            meta_bid = str(meta.get("baseline_id") or bid)
            if meta_bid != bid:
                raise ValueError(f"baseline_id {meta_bid!r} != filename stem {bid!r}")
            pm = meta.get("power_mode")
            if pm != mode:
                raise ValueError(f"cross-mode baseline forbidden: power_mode={pm!r} != {mode!r}")

            # Verify recorded file SHA256s if present
            fshas = meta.get("file_sha256s")
            if isinstance(fshas, dict):
                for fname, expected_sha in fshas.items():
                    fp = _resolve_within(b_dir, str(fname), context=f"{mode}.baseline.{bid}")
                    if not fp.is_file():
                        raise FileNotFoundError(f"missing baseline file {fname}")
                    if sha256_file(fp) != str(expected_sha):
                        raise ValueError(f"SHA256 mismatch on baseline file {fname}")

            ina_csv = b_dir / f"{bid}_ina3221.csv"
            ina_samples = parse_ina3221_csv(ina_csv)
            if len(ina_samples) < 2:
                raise ValueError(f"{ina_csv.name}: need >= 2 idle samples, got {len(ina_samples)}")
            span_s = ina_samples[-1]["mono_s"] - ina_samples[0]["mono_s"]
            if span_s <= 0.0:
                raise ValueError(f"{ina_csv.name}: non-positive idle time span {span_s}")

            vdd_in_vals = [s["vdd_in_w"] for s in ina_samples]
            cv_vals = [s["vdd_cpu_gpu_cv_w"] for s in ina_samples if s["vdd_cpu_gpu_cv_w"] is not None]
            soc_vals = [s["vdd_soc_w"] for s in ina_samples if s["vdd_soc_w"] is not None]
            tj_vals = [s["tj_c"] for s in ina_samples if s["tj_c"] is not None]

            # In jetson_runner.py, baseline tj_c lives in <baseline_id>_gpufreq.csv
            gpu_csv = b_dir / f"{bid}_gpufreq.csv"
            if not tj_vals and gpu_csv.is_file():
                gpu_samples = parse_gpufreq_csv(gpu_csv)
                tj_vals = [s["tj_c"] for s in gpu_samples if s["tj_c"] is not None]
            if not tj_vals:
                ts_txt = b_dir / f"{bid}_tegrastats.txt"
                if ts_txt.is_file():
                    ts_info = parse_tegrastats_txt(ts_txt)
                    if ts_info["max_tj_c"] is not None:
                        tj_vals = [float(ts_info["max_tj_c"])]
            if not tj_vals:
                raise ValueError(f"baseline {bid}: missing raw tj_c samples in ina3221/gpufreq/tegrastats")

            in_mean, in_std = mean_std_sample(vdd_in_vals)
            cv_mean, cv_std = mean_std_sample(cv_vals) if cv_vals else (None, None)
            soc_mean, soc_std = mean_std_sample(soc_vals) if soc_vals else (None, None)
            tj_mean, tj_std = mean_std_sample(tj_vals)

            baselines[bid] = {
                "baseline_id": bid,
                "power_mode": mode,
                "ina_sample_count": len(ina_samples),
                "span_s": span_s,
                "vdd_in_w_mean": in_mean,
                "vdd_in_w_std": in_std,
                "vdd_cpu_gpu_cv_w_mean": cv_mean,
                "vdd_cpu_gpu_cv_w_std": cv_std,
                "vdd_soc_w_mean": soc_mean,
                "vdd_soc_w_std": soc_std,
                "tj_c_mean": tj_mean,
                "tj_c_std": tj_std,
                "ina_csv_sha256": sha256_file(ina_csv),
            }
        except Exception as exc:
            failures.append(f"{mode} baseline {bid} FAIL: {exc}")

    if not baselines:
        failures.append(f"{mode}: zero valid idle baselines recomputed")
    return baselines


def _audit_mode_slow_probe(
    mode_dir: Path,
    mode: str,
    plan_by_id: dict[str, dict[str, Any]],
    failures: list[str],
) -> dict[str, Any]:
    sp_path = mode_dir / "slow_probe.json"
    result: dict[str, Any] = {
        "power_mode": mode,
        "equidistant_100_indices": None,
        "probes": {},
    }
    if not sp_path.is_file():
        failures.append(f"{mode}: missing slow_probe.json: {sp_path}")
        return result
    try:
        raw = load_strict_json(sp_path)
        if not isinstance(raw, dict):
            raise ValueError("slow_probe.json must be a JSON object")
        if raw.get("power_mode") and raw["power_mode"] != mode:
            failures.append(f"{mode}: slow_probe.json power_mode={raw['power_mode']!r} != {mode!r}")

        eq_idx = raw.get("equidistant_100_indices")
        if eq_idx is not None:
            if (
                not isinstance(eq_idx, list)
                or len(eq_idx) != 100
                or len(set(eq_idx)) != 100
                or any(type(i) is not int or not (0 <= i < WINDOW_COUNT) for i in eq_idx)
                or eq_idx != sorted(eq_idx)
            ):
                failures.append(f"{mode}: slow_probe.json invalid equidistant_100_indices")
            else:
                result["equidistant_100_indices"] = eq_idx

        probes_raw = raw.get("probes") if isinstance(raw.get("probes"), dict) else raw
        for cid, entry in probes_raw.items():
            if cid not in plan_by_id or not isinstance(entry, dict):
                continue
            mean_ms = parse_strict_float(
                entry.get("probe_10win_mean_ms")
                if "probe_10win_mean_ms" in entry
                else entry.get("mean_wall_ms", entry.get("slow_probe_mean_ms")),
                f"{mode}.slow_probe.{cid}.mean_ms",
            )
            use_slow_flag = bool(
                entry.get("use_equidistant_100")
                if "use_equidistant_100" in entry
                else entry.get("use_slow_sampling", mean_ms > SLOW_PROBE_THRESHOLD_MS)
            )
            # Rule: strictly > 100.0 ms, never for CPK-Net
            expected_slow = (mean_ms > SLOW_PROBE_THRESHOLD_MS) and (plan_by_id[cid]["method"] != "CPK-Net")
            if use_slow_flag != expected_slow:
                failures.append(
                    f"{mode}.slow_probe.{cid}: use_equidistant_100={use_slow_flag} conflicts with "
                    f"probe_mean_ms={mean_ms:.3f} (strict > 100.0 ms rule, method={plan_by_id[cid]['method']})"
                )
            result["probes"][cid] = {
                "probe_10win_mean_ms": mean_ms,
                "use_equidistant_100": expected_slow,
            }
    except Exception as exc:
        failures.append(f"{mode}: invalid slow_probe.json: {exc}")
    return result


# ---------------------------------------------------------------------------
# Stage 5: Per-mode markers, attempts, latency & power recomputation
# ---------------------------------------------------------------------------


def _parse_record_dir_name(dirname: str) -> tuple[int, str, str] | None:
    """Parse '<round>_<backend>_<config_id>' unambiguously even when backend & config_id contain '_'."""
    m = re.match(r"^(\d+)_(.+)$", dirname)
    if not m:
        return None
    rnd = int(m.group(1))
    rest = m.group(2)
    for be in KNOWN_BENCHMARK_BACKENDS:
        prefix = f"{be}_"
        if rest.startswith(prefix):
            cid = rest[len(prefix) :]
            if cid:
                return rnd, be, cid
    return None


def _verify_file_hashes_map(
    file_shas: dict[str, Any],
    attempt_dir: Path,
    *,
    required_files: tuple[str, ...],
    context: str,
) -> list[str]:
    errs: list[str] = []
    if not isinstance(file_shas, dict) or not file_shas:
        return [f"{context}: empty or missing file_sha256s"]
    for req in required_files:
        if req not in file_shas:
            errs.append(f"{context}: required file {req!r} absent from file_sha256s")
    for rel, expected_val in file_shas.items():
        expected_sha = expected_val.get("sha256") if isinstance(expected_val, dict) else expected_val
        if not _check_is_hex64(expected_sha):
            errs.append(f"{context}: invalid SHA256 for {rel!r}: {expected_sha!r}")
            continue
        try:
            fp = _resolve_within(attempt_dir, str(rel), context=context)
        except ValueError as exc:
            errs.append(str(exc))
            continue
        if not fp.is_file() or fp.is_symlink():
            errs.append(f"{context}: missing or symlinked file {rel!r}")
            continue
        actual_sha = sha256_file(fp)
        if actual_sha != str(expected_sha).lower():
            errs.append(f"{context}: SHA256 mismatch on {rel!r} ({actual_sha} != {expected_sha})")
    return errs


def _recompute_latency_attempt(
    attempt_dir: Path,
    meta: dict[str, Any],
    *,
    mode: str,
    rnd: int,
    backend: str,
    cid: str,
    prow: dict[str, Any],
    slow_probe_info: dict[str, Any],
    formal_fidelity_by_key: dict[tuple[str, str], dict[str, Any]],
    bundle_info: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    ctx = f"{mode}/r{rnd}/latency/{backend}/{cid}"
    errs: list[str] = []

    # Verify fidelity gate
    fid_be = BENCHMARK_BACKEND_TO_FIDELITY[backend]
    fid_rec = formal_fidelity_by_key.get((cid, fid_be))
    if fid_rec is None or fid_rec.get("status") != "PASS":
        errs.append(f"failed_fidelity_referenced:{cid}/{fid_be}")

    # Verify bundle SHA256 & TRT engine SHA256 match
    b_sha = bundle_info.get("bundle_manifest_sha256")
    if b_sha and meta.get("bundle_manifest_sha256") and meta["bundle_manifest_sha256"] != b_sha:
        errs.append("bundle_manifest_sha256_mismatch")
    if backend in ("trt_fp32", "trt_accel"):
        meta_eng_sha = meta.get("engine_sha256")
        fid_eng_sha = fid_rec.get("engine_sha256") if fid_rec else None
        if fid_eng_sha and meta_eng_sha and meta_eng_sha != fid_eng_sha:
            errs.append(f"engine_sha256_mismatch:{meta_eng_sha}!={fid_eng_sha}")

    # Verify TF32 disabled for GPU/TRT
    tf32_err = _check_tf32_disabled(fid_be, meta, ctx)
    if tf32_err:
        errs.append(tf32_err)

    # Verify file SHA256s in meta
    errs.extend(
        _verify_file_hashes_map(
            meta.get("file_sha256s", {}),
            attempt_dir,
            required_files=("per_window.csv",),
            context=ctx,
        )
    )

    csv_path = attempt_dir / "per_window.csv"
    if not csv_path.is_file():
        errs.append("missing per_window.csv")
        return None, errs

    try:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError("empty per_window.csv")
            cols = list(reader.fieldnames)
            widx_col = _find_col(cols, ("window_idx",))
            a_col = _find_col(cols, ("stage_a_ms", "frontend_ms", "a_ms"))
            b_col = _find_col(cols, ("stage_b_ms", "transfer_ms", "b_ms"))
            c_col = _find_col(cols, ("stage_c_ms", "inference_ms", "c_ms"))
            wall_col = _find_col(cols, ("wall_ms", "total_wall_ms", "end_to_end_ms"))
            center_col = _find_col(cols, ("window_center_s",))
            if None in (widx_col, a_col, b_col, c_col, wall_col):
                raise ValueError(f"missing required latency columns in {cols}")

            win_ids: list[int] = []
            a_vals: list[float] = []
            b_vals: list[float] = []
            c_vals: list[float] = []
            w_vals: list[float] = []
            sum_gaps: list[float] = []

            for r_i, raw in enumerate(reader):
                wi = parse_strict_int(raw[widx_col], f"{ctx}[{r_i}].window_idx")
                if not (0 <= wi < WINDOW_COUNT):
                    raise ValueError(f"window_idx={wi} out of [0, {WINDOW_COUNT})")
                if center_col is not None and raw.get(center_col):
                    cs = parse_strict_float(raw[center_col], f"{ctx}[{r_i}].window_center_s")
                    if abs(cs - (FIRST_WINDOW_CENTER_S + wi)) > 1.0e-4:
                        raise ValueError(f"window_center_s={cs} != {FIRST_WINDOW_CENTER_S + wi}")
                av = parse_strict_float(raw[a_col], f"{ctx}[{r_i}].stage_a_ms")
                bv = parse_strict_float(raw[b_col], f"{ctx}[{r_i}].stage_b_ms")
                cv = parse_strict_float(raw[c_col], f"{ctx}[{r_i}].stage_c_ms")
                wv = parse_strict_float(raw[wall_col], f"{ctx}[{r_i}].wall_ms")
                if av < 0.0 or bv < 0.0 or cv < 0.0 or wv <= 0.0:
                    raise ValueError(f"illegal timing values at row {r_i}: a={av}, b={bv}, c={cv}, wall={wv}")
                if backend in ("cpu1", "cpu4") and abs(bv) > 1.0e-6:
                    raise ValueError(f"CPU backend {backend} has non-zero stage_b_ms={bv} at row {r_i}")
                win_ids.append(wi)
                a_vals.append(av)
                b_vals.append(bv)
                c_vals.append(cv)
                w_vals.append(wv)
                sum_gaps.append(abs(wv - (av + bv + cv)))
    except Exception as exc:
        errs.append(f"per_window.csv parse error: {exc}")
        return None, errs

    n_win = len(win_ids)
    if len(set(win_ids)) != n_win:
        errs.append(f"duplicate window_idx in per_window.csv ({len(set(win_ids))} unique / {n_win} rows)")

    # Validate row count against slow-sampling rule (§3.4)
    probe_entry = slow_probe_info.get("probes", {}).get(cid)
    slow_probe_mean_ms = probe_entry["probe_10win_mean_ms"] if probe_entry else None
    slow_eligible = (
        backend == "cpu1"
        and prow["method"] != "CPK-Net"
        and slow_probe_mean_ms is not None
        and slow_probe_mean_ms > SLOW_PROBE_THRESHOLD_MS
    )
    is_slow_sampled = False

    if n_win == WINDOW_COUNT:
        if set(win_ids) != set(range(WINDOW_COUNT)):
            errs.append(f"700-window record does not cover 0..{WINDOW_COUNT - 1}")
        if slow_eligible:
            errs.append(
                f"slow-eligible cpu1 config (probe={slow_probe_mean_ms:.3f}ms > 100ms) ran 700 windows "
                f"instead of expected 100 (or slow_probe inconsistent)"
            )
    elif n_win == 100:
        if not slow_eligible:
            errs.append(
                f"illegal 100-window slow sampling on backend={backend}, method={prow['method']}, "
                f"slow_probe_mean_ms={slow_probe_mean_ms}"
            )
        else:
            is_slow_sampled = True
            eq_idx = slow_probe_info.get("equidistant_100_indices")
            if eq_idx is not None and sorted(win_ids) != eq_idx:
                errs.append("100-window indices disagree with slow_probe.json equidistant_100_indices")
    else:
        errs.append(f"invalid window count n_windows={n_win} (expected 700 or valid slow-sampled 100)")

    w_stats = compute_series_stats(w_vals)
    a_stats = compute_series_stats(a_vals)
    b_stats = compute_series_stats(b_vals)
    c_stats = compute_series_stats(c_vals)
    overrun_count = sum(1 for v in w_vals if v >= REALTIME_DEADLINE_MS)
    max_gap = max(sum_gaps)
    mean_gap = math.fsum(sum_gaps) / len(sum_gaps)

    record = {
        "power_mode": mode,
        "round": rnd,
        "kind": "latency",
        "backend": backend,
        "config_id": cid,
        "method": prow["method"],
        "protocol": prow["protocol"],
        "density": prow["density"],
        "asset_kind": prow["kind"],
        "model": prow["model"],
        "run_id": prow["run_id"],
        "attempt": int(meta.get("attempt", 0)),
        "block_seed": meta.get("block_seed"),
        "sampling_mode": "equidistant_100" if is_slow_sampled else "full_700",
        "is_slow_sampled": int(is_slow_sampled),
        "slow_probe_mean_ms": slow_probe_mean_ms if backend == "cpu1" else None,
        "n_windows": n_win,
        "quantile_method": QUANTILE_METHOD,
        "mean_wall_ms": w_stats["mean"],
        "median_wall_ms": w_stats["median"],
        "p95_wall_ms": w_stats["p95"],
        "p99_wall_ms": w_stats["p99"],
        "max_wall_ms": w_stats["max"],
        "stage_a_mean_ms": a_stats["mean"],
        "stage_a_p99_ms": a_stats["p99"],
        "stage_b_mean_ms": b_stats["mean"],
        "stage_b_p99_ms": b_stats["p99"],
        "stage_c_mean_ms": c_stats["mean"],
        "stage_c_p99_ms": c_stats["p99"],
        "rtf_mean": w_stats["mean"] / REALTIME_DEADLINE_MS,
        "rtf_max": w_stats["max"] / REALTIME_DEADLINE_MS,
        "overrun_count": overrun_count,
        "zero_overrun_full_replay": int(n_win == WINDOW_COUNT and overrun_count == 0),
        "mean_abs_sum_gap_ms": mean_gap,
        "max_abs_sum_gap_ms": max_gap,
        "engine_sha256": meta.get("engine_sha256"),
        "attempt_relpath": f"{mode}/records/latency/{rnd}_{backend}_{cid}/{attempt_dir.name}",
        "_window_indices_sorted": sorted(win_ids),
    }
    return record, errs


def _crop_interval(
    samples: list[dict[str, Any]],
    start_s: float,
    stop_s: float,
    *,
    ts_key: str = "mono_s",
) -> list[dict[str, Any]]:
    return [s for s in samples if start_s - 1.0e-6 <= s[ts_key] <= stop_s + 1.0e-6]


def _resolve_steady_bounds(
    meta: dict[str, Any],
    ina_samples: list[dict[str, Any]],
    *,
    start_keys: tuple[str, ...],
    stop_keys: tuple[str, ...],
    phase_start_key: str,
    phase_stop_key: str,
    context: str,
) -> tuple[float, float]:
    s_val: float | None = None
    e_val: float | None = None
    for k in start_keys:
        if meta.get(k) is not None:
            s_val = parse_strict_float(meta[k], f"{context}.{k}")
            break
    for k in stop_keys:
        if meta.get(k) is not None:
            e_val = parse_strict_float(meta[k], f"{context}.{k}")
            break
    if s_val is None or e_val is None:
        # Derive trailing 45 s directly from raw INA timestamps
        t_min = ina_samples[0]["mono_s"]
        t_max = ina_samples[-1]["mono_s"]
        if t_max - t_min < 45.0 - 1.0e-3:
            raise ValueError(
                f"{context}: raw INA span {t_max - t_min:.3f}s < 45 s and steady bounds absent in meta"
            )
        e_val = t_max
        s_val = t_max - 45.0

    if e_val <= s_val:
        raise ValueError(f"{context}: invalid steady-state bounds [{s_val}, {e_val}]")

    if meta.get(phase_start_key) is not None and meta.get(phase_stop_key) is not None:
        p0 = parse_strict_float(meta[phase_start_key], f"{context}.{phase_start_key}")
        p1 = parse_strict_float(meta[phase_stop_key], f"{context}.{phase_stop_key}")
        if s_val < p0 - 1.0 or e_val > p1 + 1.0:
            raise ValueError(
                f"{context}: steady bounds [{s_val}, {e_val}] outside phase [{p0}, {p1}]"
            )
    return s_val, e_val


def _recompute_power_attempt(
    attempt_dir: Path,
    meta: dict[str, Any],
    *,
    mode: str,
    rnd: int,
    backend: str,
    cid: str,
    prow: dict[str, Any],
    baselines_by_id: dict[str, dict[str, Any]],
    formal_fidelity_by_key: dict[tuple[str, str], dict[str, Any]],
    bundle_info: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    ctx = f"{mode}/r{rnd}/power/{backend}/{cid}"
    errs: list[str] = []

    # Verify fidelity gate
    fid_be = BENCHMARK_BACKEND_TO_FIDELITY[backend]
    fid_rec = formal_fidelity_by_key.get((cid, fid_be))
    if fid_rec is None or fid_rec.get("status") != "PASS":
        errs.append(f"failed_fidelity_referenced:{cid}/{fid_be}")

    # Verify bundle SHA256 & TRT engine SHA256
    b_sha = bundle_info.get("bundle_manifest_sha256")
    if b_sha and meta.get("bundle_manifest_sha256") and meta["bundle_manifest_sha256"] != b_sha:
        errs.append("bundle_manifest_sha256_mismatch")
    if backend == "trt_accel":
        meta_eng_sha = meta.get("engine_sha256")
        fid_eng_sha = fid_rec.get("engine_sha256") if fid_rec else None
        if fid_eng_sha and meta_eng_sha and meta_eng_sha != fid_eng_sha:
            errs.append(f"engine_sha256_mismatch:{meta_eng_sha}!={fid_eng_sha}")

    # Match baseline_id from SAME mode
    baseline_id = str(meta.get("baseline_id") or "")
    baseline = baselines_by_id.get(baseline_id)
    if baseline is None:
        errs.append(f"missing_or_cross_mode_baseline:{baseline_id!r}")
        return None, errs
    idle_vdd_in_w = float(baseline["vdd_in_w_mean"])
    idle_tj_c = float(baseline["tj_c_mean"])

    replay_skipped_meta = bool(meta.get("replay_1hz_skipped", False))
    required_files = [
        "sustained_windows.csv",
        "sustained_ina3221.csv",
        "sustained_gpufreq.csv",
        "sustained_tegrastats.txt",
        "cooldown_thermal.csv",
    ]
    if replay_skipped_meta:
        required_files.append("fast_check_10win.csv")
    else:
        required_files.extend(
            [
                "replay_1hz_windows.csv",
                "replay_1hz_ina3221_50ms.csv",
                "replay_1hz_gpufreq.csv",
                "replay_1hz_tegrastats.txt",
            ]
        )

    errs.extend(
        _verify_file_hashes_map(
            meta.get("file_sha256s", {}),
            attempt_dir,
            required_files=tuple(required_files),
            context=ctx,
        )
    )

    # 1. Sustained full-load phase (independently crop last 45 s steady-state window)
    try:
        sust_ina = parse_ina3221_csv(attempt_dir / "sustained_ina3221.csv")
        sust_win = parse_power_windows_csv(attempt_dir / "sustained_windows.csv")
        sust_gpu = parse_gpufreq_csv(attempt_dir / "sustained_gpufreq.csv")
        sust_ts = parse_tegrastats_txt(attempt_dir / "sustained_tegrastats.txt")
        steady_s0, steady_s1 = _resolve_steady_bounds(
            meta,
            sust_ina,
            start_keys=("steady_start_mono_s", "sustained_steady_start_mono_s"),
            stop_keys=("steady_stop_mono_s", "sustained_steady_stop_mono_s"),
            phase_start_key="sustained_start_mono_s",
            phase_stop_key="sustained_stop_mono_s",
            context=f"{ctx}.sustained",
        )
    except Exception as exc:
        errs.append(f"sustained telemetry error: {exc}")
        return None, errs

    sust_ina_crop = _crop_interval(sust_ina, steady_s0, steady_s1)
    if len(sust_ina_crop) < 2:
        errs.append(
            f"empty_or_insufficient_sustained_steady_ina3221 (samples={len(sust_ina_crop)} in [{steady_s0:.3f}, {steady_s1:.3f}])"
        )
        return None, errs
    if sust_ina_crop[0]["mono_s"] > steady_s0 + 1.5 or sust_ina_crop[-1]["mono_s"] < steady_s1 - 1.5:
        errs.append(
            f"sustained_ina3221 does not cover steady window [{steady_s0:.3f}, {steady_s1:.3f}] "
            f"(covered [{sust_ina_crop[0]['mono_s']:.3f}, {sust_ina_crop[-1]['mono_s']:.3f}])"
        )

    sust_vdd_in_mean_w, sust_vdd_in_std_w = mean_std_sample([s["vdd_in_w"] for s in sust_ina_crop])
    sust_cv_vals = [s["vdd_cpu_gpu_cv_w"] for s in sust_ina_crop if s["vdd_cpu_gpu_cv_w"] is not None]
    sust_soc_vals = [s["vdd_soc_w"] for s in sust_ina_crop if s["vdd_soc_w"] is not None]
    sust_cv_mean_w = mean_std_sample(sust_cv_vals)[0] if sust_cv_vals else None
    sust_soc_mean_w = mean_std_sample(sust_soc_vals)[0] if sust_soc_vals else None
    sust_delta_w = sust_vdd_in_mean_w - idle_vdd_in_w

    # Sustained windows in steady-state interval
    sust_win_crop = [
        w
        for w in sust_win
        if w["stop_mono_s"] is not None and steady_s0 - 1.0e-6 <= w["stop_mono_s"] <= steady_s1 + 1.0e-6
    ]
    if not sust_win_crop:
        # Handle ultra-slow single window overlapping steady interval
        sust_win_crop = [
            w
            for w in sust_win
            if w["start_mono_s"] is not None
            and w["stop_mono_s"] is not None
            and w["stop_mono_s"] >= steady_s0 - 1.0e-6
            and w["start_mono_s"] <= steady_s1 + 1.0e-6
        ]
    if not sust_win_crop:
        errs.append("empty_sustained_steady_windows")
        return None, errs
    sust_mean_wall_ms = mean_std_sample([w["wall_ms"] for w in sust_win_crop])[0]
    sust_energy_mj_per_window = sust_delta_w * sust_mean_wall_ms

    # Collect thermal & freq peaks from sustained
    sust_gpu_crop = _crop_interval(sust_gpu, steady_s0, steady_s1)
    if not sust_gpu_crop:
        errs.append("empty_sustained_steady_gpufreq")
    tj_candidates: list[float] = []
    gpu_mhz_candidates: list[float] = []
    cpu_mhz_candidates: list[float] = []

    for s in sust_gpu:
        gpu_mhz_candidates.append(s["gpu_freq_mhz"])
        if s["tj_c"] is not None:
            tj_candidates.append(s["tj_c"])
        if s["cpu_freq_mhz"] is not None:
            cpu_mhz_candidates.append(s["cpu_freq_mhz"])
    for s in sust_ina:
        if s["tj_c"] is not None:
            tj_candidates.append(s["tj_c"])
    if sust_ts["max_tj_c"] is not None:
        tj_candidates.append(float(sust_ts["max_tj_c"]))
    if sust_ts["max_gpu_freq_mhz"] is not None:
        gpu_mhz_candidates.append(float(sust_ts["max_gpu_freq_mhz"]))
    if sust_ts["max_cpu_freq_mhz"] is not None:
        cpu_mhz_candidates.append(float(sust_ts["max_cpu_freq_mhz"]))

    # 2. Fast-check & 1 Hz replay phase
    fc_path = attempt_dir / "fast_check_10win.csv"
    fast_check_mean_ms: float | None = None
    fast_check_overrun_count: int | None = None
    if fc_path.is_file():
        try:
            fc_rows = parse_power_windows_csv(fc_path)
            if len(fc_rows) != 10:
                errs.append(f"fast_check_10win.csv has {len(fc_rows)} rows != 10")
            fast_check_mean_ms = mean_std_sample([r["wall_ms"] for r in fc_rows])[0]
            fast_check_overrun_count = sum(1 for r in fc_rows if r["wall_ms"] >= REALTIME_DEADLINE_MS)
        except Exception as exc:
            errs.append(f"fast_check_10win.csv parse error: {exc}")

    rep_vdd_in_mean_w: float | None = None
    rep_vdd_in_std_w: float | None = None
    rep_cv_mean_w: float | None = None
    rep_soc_mean_w: float | None = None
    rep_delta_w: float | None = None
    rep_deadline_overrun = False
    rep_overrun_count: int | None = None
    rep_actual_hz: float | None = None
    rep_steady_s0: float | None = None
    rep_steady_s1: float | None = None
    rep_win_count: int = 0
    rep_ina_samples: int = 0
    skip_dual_proof_valid: bool | None = None
    skip_reason: str = ""

    if replay_skipped_meta:
        # Must prove BOTH sustained_mean_wall_ms >= 1000.0 AND fast_check_10win mean >= 1000.0!
        dual_ok = (
            sust_mean_wall_ms >= REALTIME_DEADLINE_MS
            and fast_check_mean_ms is not None
            and fast_check_mean_ms >= REALTIME_DEADLINE_MS
        )
        skip_dual_proof_valid = dual_ok
        if not dual_ok:
            errs.append(
                f"invalid_replay_skip_without_dual_proof "
                f"(sustained_mean_wall_ms={sust_mean_wall_ms:.3f}, fast_check_mean_ms={fast_check_mean_ms})"
            )
        rep_deadline_overrun = True
        rep_overrun_count = fast_check_overrun_count
        skip_reason = (
            f"sustained_mean_ms={sust_mean_wall_ms:.3f}>=1000 and "
            f"fast_check_10win_mean_ms={fast_check_mean_ms:.3f}>=1000"
            if dual_ok
            else "INVALID_SKIP_PROOF"
        )
    else:
        try:
            rep_ina = parse_ina3221_csv(attempt_dir / "replay_1hz_ina3221_50ms.csv")
            rep_win = parse_power_windows_csv(attempt_dir / "replay_1hz_windows.csv")
            rep_gpu = parse_gpufreq_csv(attempt_dir / "replay_1hz_gpufreq.csv")
            rep_ts = parse_tegrastats_txt(attempt_dir / "replay_1hz_tegrastats.txt")
            rep_steady_s0, rep_steady_s1 = _resolve_steady_bounds(
                meta,
                rep_ina,
                start_keys=("replay_steady_start_mono_s", "replay_1hz_steady_start_mono_s"),
                stop_keys=("replay_steady_stop_mono_s", "replay_1hz_steady_stop_mono_s"),
                phase_start_key="replay_start_mono_s",
                phase_stop_key="replay_stop_mono_s",
                context=f"{ctx}.replay_1hz",
            )
            rep_ina_crop = _crop_interval(rep_ina, rep_steady_s0, rep_steady_s1)
            if len(rep_ina_crop) < 2:
                raise ValueError(
                    f"empty_or_insufficient_replay_steady_ina3221 (samples={len(rep_ina_crop)})"
                )
            if rep_ina_crop[0]["mono_s"] > rep_steady_s0 + 1.5 or rep_ina_crop[-1]["mono_s"] < rep_steady_s1 - 1.5:
                raise ValueError("replay_1hz_ina3221_50ms does not cover steady window")
            rep_ina_samples = len(rep_ina_crop)
            rep_vdd_in_mean_w, rep_vdd_in_std_w = mean_std_sample([s["vdd_in_w"] for s in rep_ina_crop])
            r_cv = [s["vdd_cpu_gpu_cv_w"] for s in rep_ina_crop if s["vdd_cpu_gpu_cv_w"] is not None]
            r_soc = [s["vdd_soc_w"] for s in rep_ina_crop if s["vdd_soc_w"] is not None]
            rep_cv_mean_w = mean_std_sample(r_cv)[0] if r_cv else None
            rep_soc_mean_w = mean_std_sample(r_soc)[0] if r_soc else None
            rep_delta_w = rep_vdd_in_mean_w - idle_vdd_in_w

            rep_win_count = len(rep_win)
            rep_overrun_count = sum(1 for w in rep_win if w["wall_ms"] >= REALTIME_DEADLINE_MS)
            rep_deadline_overrun = rep_overrun_count > 0
            # Actual Hz over steady-state interval (or full replay phase span)
            rep_win_crop = [
                w
                for w in rep_win
                if w["stop_mono_s"] is not None
                and rep_steady_s0 - 1.0e-6 <= w["stop_mono_s"] <= rep_steady_s1 + 1.0e-6
            ]
            steady_dur = rep_steady_s1 - rep_steady_s0
            if steady_dur > 0.0:
                rep_actual_hz = len(rep_win_crop) / steady_dur
            else:
                rep_actual_hz = None

            rep_gpu_crop = _crop_interval(rep_gpu, rep_steady_s0, rep_steady_s1)
            if not rep_gpu_crop:
                errs.append("empty_replay_steady_gpufreq")
            for s in rep_gpu:
                gpu_mhz_candidates.append(s["gpu_freq_mhz"])
                if s["tj_c"] is not None:
                    tj_candidates.append(s["tj_c"])
                if s["cpu_freq_mhz"] is not None:
                    cpu_mhz_candidates.append(s["cpu_freq_mhz"])
            for s in rep_ina:
                if s["tj_c"] is not None:
                    tj_candidates.append(s["tj_c"])
            if rep_ts["max_tj_c"] is not None:
                tj_candidates.append(float(rep_ts["max_tj_c"]))
            if rep_ts["max_gpu_freq_mhz"] is not None:
                gpu_mhz_candidates.append(float(rep_ts["max_gpu_freq_mhz"]))
            if rep_ts["max_cpu_freq_mhz"] is not None:
                cpu_mhz_candidates.append(float(rep_ts["max_cpu_freq_mhz"]))
        except Exception as exc:
            errs.append(f"replay_1hz telemetry error: {exc}")

    # 3. Cooldown check (recomputed independently from cooldown_thermal.csv)
    cooldown_duration_s: float | None = None
    cooldown_end_tj_c: float | None = None
    cooldown_passed = False
    try:
        cd = parse_cooldown_csv(attempt_dir / "cooldown_thermal.csv")
        cooldown_duration_s = cd["duration_s"]
        cooldown_end_tj_c = cd["end_tj_c"]
        cooldown_passed = (cooldown_duration_s >= 30.0 - 1.0e-3) and (
            cooldown_end_tj_c <= idle_tj_c + 3.0 + 1.0e-6
        )
        if not cooldown_passed:
            errs.append(
                f"cooldown_failed (duration={cooldown_duration_s:.2f}s, end_tj={cooldown_end_tj_c:.2f}C > target {idle_tj_c + 3.0:.2f}C)"
            )
    except Exception as exc:
        errs.append(f"cooldown_thermal.csv error: {exc}")

    record = {
        "power_mode": mode,
        "round": rnd,
        "kind": "power",
        "backend": backend,
        "config_id": cid,
        "method": prow["method"],
        "protocol": prow["protocol"],
        "density": prow["density"],
        "asset_kind": prow["kind"],
        "model": prow["model"],
        "run_id": prow["run_id"],
        "attempt": int(meta.get("attempt", 0)),
        "block_seed": meta.get("block_seed"),
        "baseline_id": baseline_id,
        "idle_vdd_in_w": idle_vdd_in_w,
        "idle_vdd_cpu_gpu_cv_w": baseline["vdd_cpu_gpu_cv_w_mean"],
        "idle_vdd_soc_w": baseline["vdd_soc_w_mean"],
        "idle_tj_c": idle_tj_c,
        "steady_start_mono_s": steady_s0,
        "steady_stop_mono_s": steady_s1,
        "sustained_ina_samples": len(sust_ina_crop),
        "sustained_steady_windows": len(sust_win_crop),
        "sustained_vdd_in_mean_w": sust_vdd_in_mean_w,
        "sustained_vdd_in_std_w": sust_vdd_in_std_w,
        "sustained_vdd_cpu_gpu_cv_mean_w": sust_cv_mean_w,
        "sustained_vdd_soc_mean_w": sust_soc_mean_w,
        "sustained_delta_w": sust_delta_w,
        "sustained_mean_wall_ms": sust_mean_wall_ms,
        "sustained_energy_mj_per_window": sust_energy_mj_per_window,
        "fast_check_10win_mean_ms": fast_check_mean_ms,
        "replay_1hz_skipped": int(replay_skipped_meta),
        "replay_1hz_skip_proof_valid": (
            None if skip_dual_proof_valid is None else int(skip_dual_proof_valid)
        ),
        "replay_1hz_skip_reason": skip_reason,
        "replay_steady_start_mono_s": rep_steady_s0,
        "replay_steady_stop_mono_s": rep_steady_s1,
        "replay_1hz_ina_samples": rep_ina_samples if not replay_skipped_meta else None,
        "replay_1hz_window_count": rep_win_count if not replay_skipped_meta else None,
        "replay_1hz_vdd_in_mean_w": rep_vdd_in_mean_w,
        "replay_1hz_vdd_in_std_w": rep_vdd_in_std_w,
        "replay_1hz_vdd_cpu_gpu_cv_mean_w": rep_cv_mean_w,
        "replay_1hz_vdd_soc_mean_w": rep_soc_mean_w,
        "replay_1hz_delta_w": rep_delta_w,
        "replay_1hz_deadline_overrun": int(rep_deadline_overrun),
        "replay_1hz_overrun_count": rep_overrun_count,
        "replay_1hz_actual_hz": rep_actual_hz,
        "max_tj_c": max(tj_candidates) if tj_candidates else None,
        "max_gpu_freq_mhz": max(gpu_mhz_candidates) if gpu_mhz_candidates else None,
        "max_cpu_freq_mhz": max(cpu_mhz_candidates) if cpu_mhz_candidates else None,
        "cooldown_duration_s": cooldown_duration_s,
        "cooldown_end_tj_c": cooldown_end_tj_c,
        "cooldown_passed": int(cooldown_passed),
        "engine_sha256": meta.get("engine_sha256"),
        "attempt_relpath": f"{mode}/records/power/{rnd}_{backend}_{cid}/{attempt_dir.name}",
    }
    return record, errs


def _audit_mode_records(
    raw_dir: Path,
    mode: str,
    plan_rows: list[dict[str, Any]],
    plan_by_id: dict[str, dict[str, Any]],
    formal_fidelity_by_key: dict[tuple[str, str], dict[str, Any]],
    baselines_by_id: dict[str, dict[str, Any]],
    slow_probe_info: dict[str, Any],
    bundle_info: dict[str, Any],
    failures: list[str],
) -> dict[str, Any]:
    mode_dir = raw_dir / mode
    expected_keys = build_expected_keys(plan_rows, modes=(mode,), rounds=ROUNDS)
    expected_set = set(expected_keys)

    markers_dir = mode_dir / "markers"
    markers_by_key: dict[tuple[str, int, str, str, str], list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    marker_failures: list[dict[str, Any]] = []
    extra_keys: set[tuple[str, int, str, str, str]] = set()
    duplicate_keys: set[tuple[str, int, str, str, str]] = set()
    failed_attempts: list[dict[str, Any]] = []
    failed_fidelity_refs: list[dict[str, Any]] = []
    cooldown_failures: list[dict[str, Any]] = []

    # 1. Scan all completion markers
    if markers_dir.is_dir():
        for mp in sorted(markers_dir.glob("*.done.json")):
            if mp.name.startswith("."):
                continue
            m = MARKER_RE.fullmatch(mp.name)
            if not m:
                msg = f"{mode}: malformed marker filename {mp.name}"
                failures.append(msg)
                marker_failures.append({"file": mp.name, "reason": "malformed_filename"})
                continue
            f_kind, f_rnd_s, f_be, f_cid = m.groups()
            f_key = (mode, int(f_rnd_s), f_kind, f_be, f_cid)
            try:
                mdata = load_strict_json(mp)
                if not isinstance(mdata, dict):
                    raise ValueError("marker is not a JSON object")
            except Exception as exc:
                failures.append(f"{mode}: corrupt marker {mp.name}: {exc}")
                marker_failures.append({"key": list(f_key), "file": mp.name, "reason": f"corrupt_json:{exc}"})
                continue

            if mdata.get("status") != "COMPLETE":
                failures.append(f"{mode}: marker {mp.name} status={mdata.get('status')!r} != 'COMPLETE'")
                marker_failures.append({"key": list(f_key), "file": mp.name, "reason": "status_not_complete"})
                continue
            if mdata.get("key") != list(f_key):
                failures.append(f"{mode}: marker {mp.name} key {mdata.get('key')!r} != expected {list(f_key)!r}")
                marker_failures.append({"key": list(f_key), "file": mp.name, "reason": "key_mismatch"})
                continue
            markers_by_key[f_key].append((mp, mdata))
            if f_key not in expected_set:
                extra_keys.add(f_key)
    else:
        failures.append(f"{mode}: missing markers directory: {markers_dir}")

    # 2. Independently scan all records/{latency,power}/ directories & attempts
    attempts_by_key: dict[tuple[str, int, str, str, str], list[tuple[int, Path, dict[str, Any] | None, str | None]]] = (
        defaultdict(list)
    )
    for kind in ("latency", "power"):
        kroot = mode_dir / "records" / kind
        if not kroot.is_dir():
            failures.append(f"{mode}: missing records/{kind} directory: {kroot}")
            continue
        for kdir in sorted(kroot.iterdir()):
            if not kdir.is_dir() or kdir.name.startswith("."):
                continue
            parsed_name = _parse_record_dir_name(kdir.name)
            if parsed_name is None:
                failures.append(f"{mode}: unparseable record directory records/{kind}/{kdir.name}")
                continue
            rnd, be, cid = parsed_name
            key = (mode, rnd, kind, be, cid)
            if key not in expected_set:
                extra_keys.add(key)

            for adir in sorted(kdir.iterdir()):
                if not adir.is_dir() or adir.name.startswith("."):
                    continue
                am = ATTEMPT_RE.fullmatch(adir.name)
                if not am:
                    failures.append(f"{mode}: unexpected subdir {adir.relative_to(mode_dir)}")
                    continue
                att_num = int(am.group(1))
                meta_p = adir / "meta.json"
                if not meta_p.is_file():
                    failed_attempts.append(
                        {"key": list(key), "attempt": att_num, "reason": "missing_meta_json"}
                    )
                    attempts_by_key[key].append((att_num, adir, None, "missing_meta_json"))
                    continue
                try:
                    meta = load_strict_json(meta_p)
                    if not isinstance(meta, dict):
                        raise ValueError("meta.json is not a dict")
                except Exception as exc:
                    failed_attempts.append(
                        {"key": list(key), "attempt": att_num, "reason": f"corrupt_meta:{exc}"}
                    )
                    attempts_by_key[key].append((att_num, adir, None, f"corrupt_meta:{exc}"))
                    continue

                # Check internal key consistency inside meta.json
                meta_key = meta.get("key")
                if meta_key is not None and meta_key != list(key):
                    failures.append(
                        f"{mode}: {adir.relative_to(mode_dir)}/meta.json key {meta_key!r} != dir key {list(key)!r}"
                    )
                attempts_by_key[key].append((att_num, adir, meta, None))

    # 3. Check duplicate markers, duplicate valid attempts, extra keys, and marker integrity
    for key, mlist in sorted(markers_by_key.items()):
        if len(mlist) > 1:
            duplicate_keys.add(key)
            failures.append(f"{mode}: duplicate completion markers for {key}")

    for key in sorted(extra_keys):
        failures.append(f"{mode}: unexpected extra key {key}")

    valid_latency_records: list[dict[str, Any]] = []
    valid_power_records: list[dict[str, Any]] = []
    valid_key_set: set[tuple[str, int, str, str, str]] = set()

    for key in expected_keys:
        _, rnd, kind, be, cid = key
        prow = plan_by_id[cid]
        att_list = attempts_by_key.get(key, [])

        # Separate valid-claiming attempts vs failed/invalid attempts
        claiming_valid: list[tuple[int, Path, dict[str, Any]]] = []
        for att_num, adir, meta, err in att_list:
            if meta is None:
                continue
            st = str(meta.get("status", "")).upper()
            is_valid_flag = meta.get("valid")
            if is_valid_flag is False or st in INVALID_ATTEMPT_STATUSES:
                failed_attempts.append(
                    {
                        "key": list(key),
                        "attempt": att_num,
                        "status": st,
                        "reason": meta.get("invalid_reason") or st,
                    }
                )
            elif is_valid_flag is True or st in VALID_ATTEMPT_STATUSES:
                claiming_valid.append((att_num, adir, meta))
            else:
                failed_attempts.append(
                    {"key": list(key), "attempt": att_num, "status": st, "reason": "unrecognized_status"}
                )

        if len(claiming_valid) > 1:
            duplicate_keys.add(key)
            failures.append(
                f"{mode}: duplicate valid attempts for {key}: attempts={[a for a, _, _ in claiming_valid]}"
            )
            continue

        mlist = markers_by_key.get(key, [])
        if not mlist:
            if claiming_valid:
                failures.append(f"{mode}: valid attempt exists without completion marker for {key}")
                marker_failures.append({"key": list(key), "reason": "missing_done_marker"})
            continue

        if len(mlist) > 1:
            continue

        mp, mdata = mlist[0]
        # Resolve attempt_dir from marker strictly
        attempt_rel = mdata.get("attempt_relpath")
        if not attempt_rel:
            failures.append(f"{mode}: marker {mp.name} missing attempt_relpath")
            marker_failures.append({"key": list(key), "file": mp.name, "reason": "missing_attempt_relpath"})
            continue
        try:
            attempt_dir = _resolve_within(mode_dir, str(attempt_rel), context=f"{mode}.marker.{mp.name}")
        except ValueError as exc:
            failures.append(str(exc))
            marker_failures.append({"key": list(key), "file": mp.name, "reason": str(exc)})
            continue

        expected_parent = (mode_dir / "records" / kind / f"{rnd}_{be}_{cid}").resolve()
        if attempt_dir.parent != expected_parent or not ATTEMPT_RE.fullmatch(attempt_dir.name):
            failures.append(
                f"{mode}: marker {mp.name} attempt_relpath={attempt_rel!r} outside expected key directory"
            )
            marker_failures.append({"key": list(key), "file": mp.name, "reason": "wrong_attempt_parent"})
            continue

        meta_p = attempt_dir / "meta.json"
        if not meta_p.is_file():
            failures.append(f"{mode}: fake marker {mp.name} points to missing meta.json")
            marker_failures.append({"key": list(key), "file": mp.name, "reason": "missing_meta_json"})
            continue

        recorded_meta_sha = mdata.get("meta_sha256")
        if not _check_is_hex64(recorded_meta_sha) or sha256_file(meta_p) != str(recorded_meta_sha).lower():
            failures.append(f"{mode}: marker {mp.name} meta_sha256 mismatch")
            marker_failures.append({"key": list(key), "file": mp.name, "reason": "meta_sha256_mismatch"})
            continue

        try:
            meta = load_strict_json(meta_p)
        except Exception as exc:
            failures.append(f"{mode}: corrupt meta.json for {key}: {exc}")
            marker_failures.append({"key": list(key), "file": mp.name, "reason": f"corrupt_meta:{exc}"})
            continue

        if meta.get("key") != list(key):
            failures.append(f"{mode}: meta.json key {meta.get('key')!r} != {list(key)!r}")
            marker_failures.append({"key": list(key), "file": mp.name, "reason": "meta_key_mismatch"})
            continue
        if not meta.get("valid", False) or str(meta.get("status", "")).upper() not in VALID_ATTEMPT_STATUSES:
            failures.append(f"{mode}: fake marker {mp.name} points to non-valid attempt")
            marker_failures.append({"key": list(key), "file": mp.name, "reason": "marker_points_to_invalid_meta"})
            continue

        # Independently recompute from raw CSVs
        if kind == "latency":
            rec, r_errs = _recompute_latency_attempt(
                attempt_dir,
                meta,
                mode=mode,
                rnd=rnd,
                backend=be,
                cid=cid,
                prow=prow,
                slow_probe_info=slow_probe_info,
                formal_fidelity_by_key=formal_fidelity_by_key,
                bundle_info=bundle_info,
            )
            if r_errs:
                for e in r_errs:
                    failures.append(f"{mode}/r{rnd}/latency/{be}/{cid}: {e}")
                    if e.startswith("failed_fidelity_referenced:"):
                        failed_fidelity_refs.append({"key": list(key), "reason": e})
            else:
                assert rec is not None
                valid_latency_records.append(rec)
                valid_key_set.add(key)
        else:
            rec, r_errs = _recompute_power_attempt(
                attempt_dir,
                meta,
                mode=mode,
                rnd=rnd,
                backend=be,
                cid=cid,
                prow=prow,
                baselines_by_id=baselines_by_id,
                formal_fidelity_by_key=formal_fidelity_by_key,
                bundle_info=bundle_info,
            )
            if r_errs:
                for e in r_errs:
                    failures.append(f"{mode}/r{rnd}/power/{be}/{cid}: {e}")
                    if e.startswith("failed_fidelity_referenced:"):
                        failed_fidelity_refs.append({"key": list(key), "reason": e})
                    if e.startswith("cooldown_failed"):
                        cooldown_failures.append({"key": list(key), "reason": e})
            else:
                assert rec is not None
                valid_power_records.append(rec)
                valid_key_set.add(key)

    missing_keys = sorted(expected_set - valid_key_set)
    if missing_keys:
        failures.append(
            f"{mode}: missing {len(missing_keys)} valid records (first 5: {missing_keys[:5]})"
        )

    # Check slow-sampling consistency across all 3 rounds on cpu1
    slow_by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in valid_latency_records:
        if rec["backend"] == "cpu1":
            slow_by_cid[rec["config_id"]].append(rec)
    slow_sampling_summary: list[dict[str, Any]] = []
    for cid, rlist in sorted(slow_by_cid.items()):
        counts = {r["n_windows"] for r in rlist}
        idx_sets = {tuple(r["_window_indices_sorted"]) for r in rlist}
        consistent = len(counts) == 1 and len(idx_sets) == 1
        if not consistent:
            failures.append(
                f"{mode}: inconsistent cpu1 window counts/indices across rounds for {cid}: {sorted(counts)}"
            )
        if any(r["is_slow_sampled"] for r in rlist):
            slow_sampling_summary.append(
                {
                    "power_mode": mode,
                    "config_id": cid,
                    "method": plan_by_id[cid]["method"],
                    "slow_probe_mean_ms": rlist[0]["slow_probe_mean_ms"],
                    "rounds_window_counts": {str(r["round"]): r["n_windows"] for r in sorted(rlist, key=lambda x: x["round"])},
                    "consistent_across_rounds": consistent,
                    "rule_passed": consistent and all(r["n_windows"] == 100 for r in rlist),
                }
            )

    # Check exact per-mode timed window accounting: 233100 - 600 * S
    slow_record_count_s = sum(1 for r in valid_latency_records if r["is_slow_sampled"])
    expected_total_windows = 233100 - 600 * slow_record_count_s
    actual_total_windows = sum(int(r["n_windows"]) for r in valid_latency_records)
    window_accounting_ok = (
        len(valid_latency_records) == 333
        and actual_total_windows == expected_total_windows
        and (slow_record_count_s % 3 == 0)
    )
    if not window_accounting_ok:
        failures.append(
            f"{mode}: timed window accounting FAILED: actual={actual_total_windows}, "
            f"expected={expected_total_windows} (233100 - 600*{slow_record_count_s}), "
            f"valid_latency_records={len(valid_latency_records)}/333"
        )

    # Strip private helper key from latency records
    for r in valid_latency_records:
        r.pop("_window_indices_sorted", None)

    fast_check_skips = [
        {
            "power_mode": mode,
            "round": r["round"],
            "backend": r["backend"],
            "config_id": r["config_id"],
            "sustained_mean_wall_ms": r["sustained_mean_wall_ms"],
            "fast_check_10win_mean_ms": r["fast_check_10win_mean_ms"],
            "dual_proof_valid": bool(r["replay_1hz_skip_proof_valid"]),
        }
        for r in valid_power_records
        if r["replay_1hz_skipped"]
    ]

    return {
        "mode": mode,
        "expected_latency": 333,
        "expected_power": 138,
        "valid_latency_records": valid_latency_records,
        "valid_power_records": valid_power_records,
        "missing_keys": [list(k) for k in missing_keys],
        "extra_keys": [list(k) for k in sorted(extra_keys)],
        "duplicate_keys": [list(k) for k in sorted(duplicate_keys)],
        "marker_failures": marker_failures,
        "failed_attempts": failed_attempts,
        "failed_fidelity_references": failed_fidelity_refs,
        "cooldown_failures": cooldown_failures,
        "slow_sampling": slow_sampling_summary,
        "fast_check_skips": fast_check_skips,
        "window_count_check": {
            "expected_records": 333,
            "actual_valid_records": len(valid_latency_records),
            "slow_sampled_record_count_S": slow_record_count_s,
            "formula": "233100 - 600 * S",
            "expected_total_windows": expected_total_windows,
            "actual_total_windows": actual_total_windows,
            "passed": window_accounting_ok,
        },
    }


# ---------------------------------------------------------------------------
# Stage 6: 3-round Aggregation, Strict CV < 0.10, and CPK-Net Speedup
# ---------------------------------------------------------------------------


def _aggregate_latency_and_cv(
    latency_records: list[dict[str, Any]],
    plan_rows: list[dict[str, Any]],
    plan_by_id: dict[str, dict[str, Any]],
    modes: tuple[str, ...],
    failures: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    expected_combos: list[tuple[str, str, str]] = []
    seen_combos: set[tuple[str, str, str]] = set()
    for mode, _rnd, kind, backend, cid in build_expected_keys(plan_rows, modes=modes, rounds=ROUNDS):
        if kind == "latency":
            combo = (mode, backend, cid)
            if combo not in seen_combos:
                seen_combos.add(combo)
                expected_combos.append(combo)

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in latency_records:
        grouped[(rec["power_mode"], rec["backend"], rec["config_id"])].append(rec)

    agg_rows: list[dict[str, Any]] = []
    cv_entries: list[dict[str, Any]] = []

    for mode, backend, cid in expected_combos:
        prow = plan_by_id[cid]
        rlist = sorted(grouped.get((mode, backend, cid), []), key=lambda x: x["round"])
        rounds_present = [r["round"] for r in rlist]
        if rounds_present != [1, 2, 3]:
            failures.append(
                f"latency aggregation {mode}/{backend}/{cid}: incomplete rounds {rounds_present}"
            )
            cv_entries.append(
                {
                    "power_mode": mode,
                    "backend": backend,
                    "config_id": cid,
                    "rounds_present": rounds_present,
                    "cv": None,
                    "passed": False,
                }
            )
            continue

        means = [float(r["mean_wall_ms"]) for r in rlist]
        mean_3r, std_3r = mean_std_sample(means)
        cv = sample_cv(means)
        cv_passed = cv < CV_MAX_STRICT_LT  # strictly < 0.10; 0.10 itself FAILS!
        if not cv_passed:
            failures.append(
                f"latency CV >= {CV_MAX_STRICT_LT:.2f} FAIL for {mode}/{backend}/{cid}: "
                f"cv={cv:.6f}, rounds={[round(v, 4) for v in means]}"
            )

        cv_entries.append(
            {
                "power_mode": mode,
                "backend": backend,
                "config_id": cid,
                "r1_mean_wall_ms": means[0],
                "r2_mean_wall_ms": means[1],
                "r3_mean_wall_ms": means[2],
                "mean_3r_wall_ms": mean_3r,
                "std_3r_wall_ms": std_3r,
                "cv": cv,
                "passed": cv_passed,
            }
        )

        p99_3r = mean_std_sample([float(r["p99_wall_ms"]) for r in rlist])[0]
        p95_3r = mean_std_sample([float(r["p95_wall_ms"]) for r in rlist])[0]
        med_3r = mean_std_sample([float(r["median_wall_ms"]) for r in rlist])[0]
        max_worst = max(float(r["max_wall_ms"]) for r in rlist)
        a_3r = mean_std_sample([float(r["stage_a_mean_ms"]) for r in rlist])[0]
        b_3r = mean_std_sample([float(r["stage_b_mean_ms"]) for r in rlist])[0]
        c_3r = mean_std_sample([float(r["stage_c_mean_ms"]) for r in rlist])[0]
        total_overruns = sum(int(r["overrun_count"]) for r in rlist)
        all_zero_full = all(bool(r["zero_overrun_full_replay"]) for r in rlist)

        agg_rows.append(
            {
                "power_mode": mode,
                "backend": backend,
                "config_id": cid,
                "method": prow["method"],
                "protocol": prow["protocol"],
                "density": prow["density"],
                "asset_kind": prow["kind"],
                "model": prow["model"],
                "run_id": prow["run_id"],
                "sampling_mode": rlist[0]["sampling_mode"],
                "n_windows_per_round": rlist[0]["n_windows"],
                "total_timed_windows": sum(int(r["n_windows"]) for r in rlist),
                "quantile_method": QUANTILE_METHOD,
                "r1_mean_wall_ms": means[0],
                "r2_mean_wall_ms": means[1],
                "r3_mean_wall_ms": means[2],
                "mean_wall_ms": mean_3r,
                "std_wall_ms": std_3r,
                "cv": cv,
                "cv_passed": int(cv_passed),
                "median_wall_ms": med_3r,
                "p95_wall_ms": p95_3r,
                "p99_wall_ms": p99_3r,
                "max_wall_ms": max_worst,
                "stage_a_mean_ms": a_3r,
                "stage_b_mean_ms": b_3r,
                "stage_c_mean_ms": c_3r,
                "rtf_mean": mean_3r / REALTIME_DEADLINE_MS,
                "rtf_max": max_worst / REALTIME_DEADLINE_MS,
                "total_overrun_count": total_overruns,
                "all_rounds_zero_overrun_full_replay": int(all_zero_full),
                "speedup_anchor_config_id": None,
                "speedup_vs_cpk_mean": None,
                "speedup_vs_cpk_p99": None,
                "speedup_window_scope_note": "",
            }
        )

    # Compute speedup vs CPK-Net (same power_mode, protocol, matched density, same backend)
    cpk_lookup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in agg_rows:
        if row["method"] == "CPK-Net":
            cpk_lookup[(row["power_mode"], row["protocol"], row["density"], row["backend"])] = row

    for row in agg_rows:
        anchor_density = "100%" if row["density"] == "independent" else row["density"]
        anchor = cpk_lookup.get((row["power_mode"], row["protocol"], anchor_density, row["backend"]))
        if anchor is None:
            continue
        row["speedup_anchor_config_id"] = anchor["config_id"]
        if anchor["mean_wall_ms"] > 0.0:
            row["speedup_vs_cpk_mean"] = row["mean_wall_ms"] / anchor["mean_wall_ms"]
        if anchor["p99_wall_ms"] > 0.0:
            row["speedup_vs_cpk_p99"] = row["p99_wall_ms"] / anchor["p99_wall_ms"]
        if row["n_windows_per_round"] == anchor["n_windows_per_round"]:
            row["speedup_window_scope_note"] = f"matched_{row['n_windows_per_round']}win"
        else:
            row["speedup_window_scope_note"] = (
                f"slow_sampled_{row['n_windows_per_round']}win_vs_{anchor['n_windows_per_round']}win"
            )

    return agg_rows, cv_entries


def _aggregate_power_and_cv(
    power_records: list[dict[str, Any]],
    plan_rows: list[dict[str, Any]],
    plan_by_id: dict[str, dict[str, Any]],
    modes: tuple[str, ...],
    failures: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    expected_combos: list[tuple[str, str, str]] = []
    seen_combos: set[tuple[str, str, str]] = set()
    for mode, _rnd, kind, backend, cid in build_expected_keys(plan_rows, modes=modes, rounds=ROUNDS):
        if kind == "power":
            combo = (mode, backend, cid)
            if combo not in seen_combos:
                seen_combos.add(combo)
                expected_combos.append(combo)

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in power_records:
        grouped[(rec["power_mode"], rec["backend"], rec["config_id"])].append(rec)

    agg_rows: list[dict[str, Any]] = []
    cv_entries: list[dict[str, Any]] = []

    for mode, backend, cid in expected_combos:
        prow = plan_by_id[cid]
        rlist = sorted(grouped.get((mode, backend, cid), []), key=lambda x: x["round"])
        rounds_present = [r["round"] for r in rlist]
        if rounds_present != [1, 2, 3]:
            failures.append(
                f"power aggregation {mode}/{backend}/{cid}: incomplete rounds {rounds_present}"
            )
            cv_entries.append(
                {
                    "power_mode": mode,
                    "backend": backend,
                    "config_id": cid,
                    "rounds_present": rounds_present,
                    "cv": None,
                    "passed": False,
                }
            )
            continue

        sust_w = [float(r["sustained_vdd_in_mean_w"]) for r in rlist]
        mean_3r, std_3r = mean_std_sample(sust_w)
        cv = sample_cv(sust_w)
        cv_passed = cv < CV_MAX_STRICT_LT  # strictly < 0.10; 0.10 itself FAILS!
        if not cv_passed:
            failures.append(
                f"power CV >= {CV_MAX_STRICT_LT:.2f} FAIL for {mode}/{backend}/{cid}: "
                f"cv={cv:.6f}, rounds={[round(v, 4) for v in sust_w]}"
            )

        cv_entries.append(
            {
                "power_mode": mode,
                "backend": backend,
                "config_id": cid,
                "r1_sustained_vdd_in_w": sust_w[0],
                "r2_sustained_vdd_in_w": sust_w[1],
                "r3_sustained_vdd_in_w": sust_w[2],
                "mean_3r_sustained_vdd_in_w": mean_3r,
                "std_3r_sustained_vdd_in_w": std_3r,
                "cv": cv,
                "passed": cv_passed,
            }
        )

        # 1 Hz replay aggregates: NEVER fill missing/skipped rounds with 0.0!
        rep_all = [r for r in rlist if not r["replay_1hz_skipped"] and r["replay_1hz_vdd_in_mean_w"] is not None]
        rep_compliant = [r for r in rep_all if not r["replay_1hz_deadline_overrun"]]
        rep_skipped_n = sum(1 for r in rlist if r["replay_1hz_skipped"])
        rep_overrun_n = sum(1 for r in rlist if r["replay_1hz_deadline_overrun"])

        tj_vals = [float(r["max_tj_c"]) for r in rlist if r["max_tj_c"] is not None]
        gpu_vals = [float(r["max_gpu_freq_mhz"]) for r in rlist if r["max_gpu_freq_mhz"] is not None]
        cpu_vals = [float(r["max_cpu_freq_mhz"]) for r in rlist if r["max_cpu_freq_mhz"] is not None]

        agg_rows.append(
            {
                "power_mode": mode,
                "backend": backend,
                "config_id": cid,
                "method": prow["method"],
                "protocol": prow["protocol"],
                "density": prow["density"],
                "asset_kind": prow["kind"],
                "model": prow["model"],
                "run_id": prow["run_id"],
                "idle_vdd_in_w_mean": mean_std_sample([float(r["idle_vdd_in_w"]) for r in rlist])[0],
                "r1_sustained_vdd_in_w": sust_w[0],
                "r2_sustained_vdd_in_w": sust_w[1],
                "r3_sustained_vdd_in_w": sust_w[2],
                "sustained_vdd_in_mean_w": mean_3r,
                "sustained_vdd_in_std_w": std_3r,
                "cv": cv,
                "cv_passed": int(cv_passed),
                "sustained_delta_w_mean": mean_std_sample([float(r["sustained_delta_w"]) for r in rlist])[0],
                "sustained_mean_wall_ms": mean_std_sample([float(r["sustained_mean_wall_ms"]) for r in rlist])[0],
                "sustained_energy_mj_per_window_mean": mean_std_sample(
                    [float(r["sustained_energy_mj_per_window"]) for r in rlist]
                )[0],
                "replay_1hz_measured_rounds": len(rep_all),
                "replay_1hz_compliant_rounds": len(rep_compliant),
                "replay_1hz_skipped_rounds": rep_skipped_n,
                "replay_1hz_overrun_rounds": rep_overrun_n,
                "replay_1hz_vdd_in_mean_w": (
                    mean_std_sample([float(r["replay_1hz_vdd_in_mean_w"]) for r in rep_all])[0]
                    if rep_all
                    else None
                ),
                "replay_1hz_delta_w_mean": (
                    mean_std_sample([float(r["replay_1hz_delta_w"]) for r in rep_all])[0]
                    if rep_all
                    else None
                ),
                "replay_1hz_compliant_vdd_in_mean_w": (
                    mean_std_sample([float(r["replay_1hz_vdd_in_mean_w"]) for r in rep_compliant])[0]
                    if rep_compliant
                    else None
                ),
                "replay_1hz_compliant_delta_w_mean": (
                    mean_std_sample([float(r["replay_1hz_delta_w"]) for r in rep_compliant])[0]
                    if rep_compliant
                    else None
                ),
                "replay_1hz_actual_hz_mean": (
                    mean_std_sample(
                        [float(r["replay_1hz_actual_hz"]) for r in rep_all if r["replay_1hz_actual_hz"] is not None]
                    )[0]
                    if any(r["replay_1hz_actual_hz"] is not None for r in rep_all)
                    else None
                ),
                "max_tj_c": max(tj_vals) if tj_vals else None,
                "max_gpu_freq_mhz": max(gpu_vals) if gpu_vals else None,
                "max_cpu_freq_mhz": max(cpu_vals) if cpu_vals else None,
            }
        )

    return agg_rows, cv_entries


# ---------------------------------------------------------------------------
# Stage 7: Four validation gates (wave0 quick/smoke + closing quick/smoke)
# ---------------------------------------------------------------------------


def _extract_checks_map(raw_checks: Any) -> dict[str, str]:
    if isinstance(raw_checks, dict):
        return {str(k): str(v) for k, v in raw_checks.items()}
    if isinstance(raw_checks, list):
        out: dict[str, str] = {}
        for item in raw_checks:
            if isinstance(item, dict) and "name" in item:
                out[str(item["name"])] = str(item.get("status", ""))
        return out
    return {}


def _verify_single_gate(
    gate_name: str,
    expected_suite: str,
    entry: dict[str, Any] | None,
    project_root: Path,
    failures: list[str],
) -> dict[str, Any]:
    if entry is None:
        return {
            "gate": gate_name,
            "expected_suite": expected_suite,
            "present": False,
            "verified": False,
            "run_id": None,
            "source_sha256": None,
            "code_sha256": None,
            "status": "MISSING",
            "errors": [],
            "evidence_paths": {},
        }

    errs: list[str] = []
    evidence_paths: dict[str, str] = {}

    run_dir: Path | None = None
    if entry.get("run_dir"):
        p = Path(str(entry["run_dir"]))
        run_dir = p if p.is_absolute() else (project_root / p)
    elif entry.get("run_id"):
        cand = project_root / "output" / "data" / str(entry["run_id"])
        if cand.is_dir():
            run_dir = cand

    manifest_path = Path(str(entry["manifest_path"])) if entry.get("manifest_path") else (
        (run_dir / "manifest.json") if run_dir else None
    )
    report_path = Path(str(entry["report_path"])) if entry.get("report_path") else (
        (run_dir / "report.json") if run_dir else None
    )
    delivery_path = Path(str(entry["delivery_verification_path"])) if entry.get("delivery_verification_path") else (
        (run_dir / "delivery-verification.json") if run_dir else None
    )

    manifest: dict[str, Any] | None = None
    report: dict[str, Any] | None = None
    delivery: dict[str, Any] | None = None

    if manifest_path is not None and manifest_path.is_file():
        evidence_paths["manifest"] = str(manifest_path)
        try:
            manifest = load_strict_json(manifest_path)
        except Exception as exc:
            errs.append(f"corrupt manifest.json: {exc}")
    elif entry.get("run_dir") or entry.get("manifest_path"):
        errs.append(f"missing manifest.json at {manifest_path}")

    if report_path is not None and report_path.is_file():
        evidence_paths["report"] = str(report_path)
        try:
            report = load_strict_json(report_path)
        except Exception as exc:
            errs.append(f"corrupt report.json: {exc}")
    elif entry.get("run_dir") or entry.get("report_path"):
        errs.append(f"missing report.json at {report_path}")

    if expected_suite == "smoke" and delivery_path is not None and delivery_path.is_file():
        evidence_paths["delivery_verification"] = str(delivery_path)
        try:
            delivery = load_strict_json(delivery_path)
        except Exception as exc:
            errs.append(f"corrupt delivery-verification.json: {exc}")

    run_id = (report or {}).get("run_id") or (manifest or {}).get("run_id") or entry.get("run_id")
    if not run_id:
        errs.append("missing run_id")
    if manifest and report and manifest.get("run_id") != report.get("run_id"):
        errs.append(f"manifest run_id ({manifest.get('run_id')}) != report run_id ({report.get('run_id')})")

    pack = (report or {}).get("pack") or (manifest or {}).get("pack") or entry.get("pack", "base_pack")
    if pack != "base_pack":
        errs.append(f"pack={pack!r} != 'base_pack'")

    suite = (report or {}).get("suite") or (manifest or {}).get("suite") or entry.get("suite")
    if suite != expected_suite:
        errs.append(f"suite={suite!r} != expected {expected_suite!r}")

    status = (report or {}).get("status") or entry.get("status")
    exit_code = (report or {}).get("exit_code") if report and "exit_code" in report else entry.get("exit_code")
    if status != "PASS":
        errs.append(f"status={status!r} != 'PASS'")
    if exit_code != 0:
        errs.append(f"exit_code={exit_code!r} != 0")

    source_sha = (report or {}).get("source_sha256") or (manifest or {}).get("source_sha256") or entry.get("source_sha256")
    if manifest and report and manifest.get("source_sha256") != report.get("source_sha256"):
        errs.append("manifest source_sha256 != report source_sha256")
    if not _check_is_hex64(source_sha):
        errs.append(f"invalid or missing source_sha256={source_sha!r}")

    code_sha: str | None = None
    if manifest is not None and isinstance(manifest.get("files"), list):
        try:
            code_sha = compute_study_code_sha256(manifest)
            if entry.get("code_sha256") and entry["code_sha256"] != code_sha:
                errs.append(
                    f"gate inline code_sha256 ({entry['code_sha256']}) != manifest-recomputed ({code_sha})"
                )
        except Exception as exc:
            errs.append(f"failed computing code_sha256 from manifest: {exc}")
    else:
        code_sha = entry.get("code_sha256")
    if not _check_is_hex64(code_sha):
        errs.append(f"invalid or missing code_sha256={code_sha!r}")

    checks_map = _extract_checks_map((report or {}).get("checks") if report is not None else entry.get("checks"))
    if checks_map:
        for req in QUICK_REQUIRED_CHECKS:
            if checks_map.get(req) != "PASS":
                errs.append(f"check {req}={checks_map.get(req)!r} != 'PASS'")
        if expected_suite == "smoke":
            if checks_map.get("data_generation") != "SKIP":
                errs.append(f"smoke check data_generation={checks_map.get('data_generation')!r} != 'SKIP'")
            for req in SMOKE_EXTRA_PASS_CHECKS:
                if checks_map.get(req) != "PASS":
                    errs.append(f"smoke check {req}={checks_map.get(req)!r} != 'PASS'")
    elif report is not None:
        errs.append("report.json missing checks list")

    delivery_status: str | None = None
    if expected_suite == "smoke":
        if delivery is not None:
            delivery_status = delivery.get("status")
        else:
            delivery_status = entry.get("delivery_verification_status")
        if delivery_status != "PASS":
            errs.append(f"smoke delivery_verification_status={delivery_status!r} != 'PASS'")

    if errs:
        failures.append(f"validation gate {gate_name} FAIL: {'; '.join(errs)}")

    return {
        "gate": gate_name,
        "expected_suite": expected_suite,
        "present": True,
        "verified": not errs,
        "run_id": run_id,
        "suite": suite,
        "status": status,
        "exit_code": exit_code,
        "source_sha256": source_sha,
        "code_sha256": code_sha,
        "delivery_verification_status": delivery_status,
        "errors": errs,
        "evidence_paths": evidence_paths,
    }


def _audit_validation_gates(
    gates_payload: dict[str, Any] | None,
    bundle_info: dict[str, Any],
    project_root: Path,
    failures: list[str],
) -> dict[str, Any]:
    g = gates_payload or {}
    gate_specs = (
        ("wave0_quick", "quick"),
        ("wave0_smoke", "smoke"),
        ("closing_quick", "quick"),
        ("closing_smoke", "smoke"),
    )
    verified_gates: dict[str, dict[str, Any]] = {}
    for name, suite in gate_specs:
        entry = g.get(name)
        verified_gates[name] = _verify_single_gate(
            name, suite, entry if isinstance(entry, dict) else None, project_root, failures
        )

    # Wave0 source pair check
    w0_q = verified_gates["wave0_quick"]
    w0_s = verified_gates["wave0_smoke"]
    w0_pair_match: bool | None = None
    wave0_source_sha = bundle_info.get("wave0_source_sha256")
    if w0_q["present"] and w0_s["present"]:
        w0_pair_match = bool(
            w0_q["source_sha256"]
            and w0_s["source_sha256"]
            and w0_q["source_sha256"] == w0_s["source_sha256"]
        )
        if not w0_pair_match:
            failures.append(
                f"wave0_quick source_sha256 ({w0_q['source_sha256']}) != wave0_smoke ({w0_s['source_sha256']})"
            )
        if wave0_source_sha and w0_q["source_sha256"] != wave0_source_sha:
            failures.append(
                f"wave0 gate source_sha256 ({w0_q['source_sha256']}) != bundle_manifest wave0_source_sha256 ({wave0_source_sha})"
            )
        wave0_source_sha = w0_q["source_sha256"]

    # Closing source pair check (allowed to differ from wave0_source_sha256)
    cl_q = verified_gates["closing_quick"]
    cl_s = verified_gates["closing_smoke"]
    cl_pair_match: bool | None = None
    closing_source_sha: str | None = None
    if cl_q["present"] and cl_s["present"]:
        cl_pair_match = bool(
            cl_q["source_sha256"]
            and cl_s["source_sha256"]
            and cl_q["source_sha256"] == cl_s["source_sha256"]
        )
        if not cl_pair_match:
            failures.append(
                f"closing_quick source_sha256 ({cl_q['source_sha256']}) != closing_smoke ({cl_s['source_sha256']})"
            )
        closing_source_sha = cl_q["source_sha256"]

    # Code SHA256 equality check across ALL present gates + bundle_manifest
    code_by_source: dict[str, str | None] = {"bundle_manifest": bundle_info.get("code_sha256")}
    for name, _ in gate_specs:
        if verified_gates[name]["present"]:
            code_by_source[name] = verified_gates[name]["code_sha256"]
    non_null_codes = {v for v in code_by_source.values() if v is not None}
    all_code_equal = len(non_null_codes) == 1 and all(v is not None for v in code_by_source.values())
    if len(non_null_codes) > 1:
        failures.append(f"code_sha256 mismatch across gates/bundle: {code_by_source}")

    all_four_verified = (
        all(verified_gates[n]["verified"] for n, _ in gate_specs)
        and bool(w0_pair_match)
        and bool(cl_pair_match)
        and all_code_equal
    )

    return {
        "gates": verified_gates,
        "wave0_source_sha256": wave0_source_sha,
        "wave0_source_pair_match": w0_pair_match,
        "closing_source_sha256": closing_source_sha,
        "closing_source_pair_match": cl_pair_match,
        "code_sha256_by_source": code_by_source,
        "all_code_sha256_equal": all_code_equal,
        "all_four_gates_verified": all_four_verified,
    }


# ---------------------------------------------------------------------------
# Stage 8: Key findings synthesis (C-E01..C-E05 + paired 10W vs 15W)
# ---------------------------------------------------------------------------


def _build_key_findings(
    static_rows: list[dict[str, Any]],
    fidelity_rows: list[dict[str, Any]],
    probe_rows: list[dict[str, Any]],
    latency_agg: list[dict[str, Any]],
    power_agg: list[dict[str, Any]],
    modes: tuple[str, ...],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # C-E01: CPK-Net FP32 static deploy volume < 1 MiB?
    cpk_static = [
        {
            "config_id": r["config_id"],
            "protocol": r["protocol"],
            "density": r["density"],
            "fp32_active_deploy_mib": r["fp32_active_deploy_mib"],
            "active_param_mib": r["active_param_mib"],
            "persistent_buffer_kib": r["persistent_buffer_kib"],
            "active_prototype_rows": r["active_prototype_rows"],
            "active_prototype_kib": r["active_prototype_kib"],
            "under_1mib_fp32": bool(r["under_1mib_fp32"]),
            "checkpoint_file_mib": r["checkpoint_file_mib"],
            "trt_accel_engine_mib": r["trt_accel_engine_mib"],
            "peak_rss_mib": r["peak_rss_mib"],
            "peak_cuda_mib": r["peak_cuda_mib"],
        }
        for r in static_rows
        if r["method"] == "CPK-Net"
    ]
    c_e01 = {
        "question": "Can CPK-Net FP32 active deployment footprint stay under 1 MiB?",
        "all_cpk_under_1mib": bool(cpk_static) and all(x["under_1mib_fp32"] for x in cpk_static),
        "cpk_configs": cpk_static,
    }

    # C-E02: CPU and GPU 1 s real-time compliance (zero overrun across all 3 rounds of full 700-window replay)
    c_e02_by_mode: dict[str, Any] = {}
    for mode in modes:
        m_rows = [r for r in latency_agg if r["power_mode"] == mode]
        cpk_pass = [
            {
                "config_id": r["config_id"],
                "backend": r["backend"],
                "mean_wall_ms": r["mean_wall_ms"],
                "p99_wall_ms": r["p99_wall_ms"],
                "max_wall_ms": r["max_wall_ms"],
                "rtf_max": r["rtf_max"],
            }
            for r in m_rows
            if r["method"] == "CPK-Net" and r["all_rounds_zero_overrun_full_replay"]
        ]
        cpk_fail = [
            {
                "config_id": r["config_id"],
                "backend": r["backend"],
                "mean_wall_ms": r["mean_wall_ms"],
                "max_wall_ms": r["max_wall_ms"],
                "total_overrun_count": r["total_overrun_count"],
            }
            for r in m_rows
            if r["method"] == "CPK-Net" and not r["all_rounds_zero_overrun_full_replay"]
        ]
        all_pass_count = sum(1 for r in m_rows if r["all_rounds_zero_overrun_full_replay"])
        c_e02_by_mode[mode] = {
            "cpk_zero_overrun_full_replay": cpk_pass,
            "cpk_overrun_or_incomplete": cpk_fail,
            "all_configs_zero_overrun_full_replay_count": all_pass_count,
            "total_latency_combos": len(m_rows),
        }
    c_e02 = {
        "question": "Can CPU and GPU each meet the 1 s real-time update cycle (0 overruns on full 700-window replay)?",
        "boundary_note": "1 s is steady-state update cadence; Q3 requires 9 s initial acoustic accumulation and 4.5 s window-center lag.",
        "by_mode": c_e02_by_mode,
    }

    # C-E03: ARM CPU mean & P99 latency and speedups of CPK-Net vs baselines
    c_e03_by_mode: dict[str, Any] = {}
    for mode in modes:
        cpu_entries = [
            {
                "backend": r["backend"],
                "protocol": r["protocol"],
                "density": r["density"],
                "config_id": r["config_id"],
                "method": r["method"],
                "mean_wall_ms": r["mean_wall_ms"],
                "p99_wall_ms": r["p99_wall_ms"],
                "stage_a_mean_ms": r["stage_a_mean_ms"],
                "stage_c_mean_ms": r["stage_c_mean_ms"],
                "speedup_vs_cpk_mean": r["speedup_vs_cpk_mean"],
                "speedup_vs_cpk_p99": r["speedup_vs_cpk_p99"],
                "speedup_anchor_config_id": r["speedup_anchor_config_id"],
                "window_scope": r["speedup_window_scope_note"],
            }
            for r in latency_agg
            if r["power_mode"] == mode and r["backend"] in ("cpu1", "cpu4")
        ]
        c_e03_by_mode[mode] = cpu_entries
    c_e03 = {
        "question": "How do CPK-Net ARM CPU mean and P99 latencies compare against baselines?",
        "by_mode": c_e03_by_mode,
    }

    # C-E04: Prototype bank shrinkage (100% -> 12.5%) effect on latency & energy
    lat_map = {(r["power_mode"], r["backend"], r["config_id"]): r for r in latency_agg}
    pwr_map = {(r["power_mode"], r["backend"], r["config_id"]): r for r in power_agg}
    shrink_pairs: list[dict[str, Any]] = []
    for mode in modes:
        for prefix, method_name in (("cpk", "CPK-Net"), ("base", "CPK-Base"), ("grnn", "GRNN (blocked)")):
            for proto in ("Q1", "Q3"):
                full_cid = f"{prefix}_{proto}_full"
                sparse_cid = f"{prefix}_{proto}_sparse"
                for backend in ("cpu1", "cpu4", "gpu_native", "gpu_static", "trt_accel"):
                    lf = lat_map.get((mode, backend, full_cid))
                    ls = lat_map.get((mode, backend, sparse_cid))
                    if lf is None or ls is None:
                        continue
                    pf = pwr_map.get((mode, backend, full_cid))
                    ps = pwr_map.get((mode, backend, sparse_cid))
                    shrink_pairs.append(
                        {
                            "power_mode": mode,
                            "method": method_name,
                            "protocol": proto,
                            "backend": backend,
                            "full_mean_wall_ms": lf["mean_wall_ms"],
                            "sparse_mean_wall_ms": ls["mean_wall_ms"],
                            "latency_delta_ms": ls["mean_wall_ms"] - lf["mean_wall_ms"],
                            "full_stage_c_ms": lf["stage_c_mean_ms"],
                            "sparse_stage_c_ms": ls["stage_c_mean_ms"],
                            "full_energy_mj": pf["sustained_energy_mj_per_window_mean"] if pf else None,
                            "sparse_energy_mj": ps["sustained_energy_mj_per_window_mean"] if ps else None,
                            "full_1hz_compliant_w": pf["replay_1hz_compliant_vdd_in_mean_w"] if pf else None,
                            "sparse_1hz_compliant_w": ps["replay_1hz_compliant_vdd_in_mean_w"] if ps else None,
                        }
                    )
    c_e04 = {
        "question": "How does shrinking the prototype/reference bank (100% -> 12.5%) affect latency and energy?",
        "comparisons": shrink_pairs,
    }

    # C-E05: TensorRT precision fidelity
    formal_only = [r for r in fidelity_rows if r["is_formal"] == 1]
    trt32 = [r for r in formal_only if r["backend"] == "trt_fp32"]
    trtacc = [r for r in formal_only if r["backend"] == "trt_accel"]
    c_e05 = {
        "question": "Is accuracy degradation acceptable when converting from PyTorch to TensorRT?",
        "formal_total": len(formal_only),
        "formal_passed": sum(1 for r in formal_only if r["status"] == "PASS"),
        "trt_fp32_passed": sum(1 for r in trt32 if r["status"] == "PASS"),
        "trt_fp32_total": len(trt32),
        "trt_fp32_max_abs_delta_mae_m": max(
            (r["abs_delta_mae_m"] for r in trt32 if r["abs_delta_mae_m"] is not None), default=None
        ),
        "trt_fp16_probe_passed": sum(1 for r in probe_rows if r["status"] == "PASS"),
        "trt_fp16_probe_failed_configs": [r["config_id"] for r in probe_rows if r["status"] != "PASS"],
        "trt_accel_passed": sum(1 for r in trtacc if r["status"] == "PASS"),
        "trt_accel_total": len(trtacc),
        "trt_accel_max_abs_delta_mae_m": max(
            (r["abs_delta_mae_m"] for r in trtacc if r["abs_delta_mae_m"] is not None), default=None
        ),
        "trt_accel_fallback_configs": [r["config_id"] for r in trtacc if r.get("fallback_used") == 1],
        "trt_accel_precision_counts": dict(Counter(str(r.get("precision_actual")) for r in trtacc)),
    }

    # Paired 10W vs 15W comparison (only when both modes audited)
    paired_10w_vs_15w: list[dict[str, Any]] = []
    if "15W" in modes and "10W" in modes:
        for (mode, backend, cid), r15 in sorted(lat_map.items()):
            if mode != "15W":
                continue
            r10 = lat_map.get(("10W", backend, cid))
            if r10 is None:
                continue
            p15 = pwr_map.get(("15W", backend, cid))
            p10 = pwr_map.get(("10W", backend, cid))
            paired_10w_vs_15w.append(
                {
                    "backend": backend,
                    "config_id": cid,
                    "method": r15["method"],
                    "protocol": r15["protocol"],
                    "density": r15["density"],
                    "lat_15w_mean_ms": r15["mean_wall_ms"],
                    "lat_10w_mean_ms": r10["mean_wall_ms"],
                    "lat_ratio_10w_over_15w": r10["mean_wall_ms"] / r15["mean_wall_ms"] if r15["mean_wall_ms"] > 0 else None,
                    "overrun_15w": r15["total_overrun_count"],
                    "overrun_10w": r10["total_overrun_count"],
                    "sust_w_15w": p15["sustained_vdd_in_mean_w"] if p15 else None,
                    "sust_w_10w": p10["sustained_vdd_in_mean_w"] if p10 else None,
                    "energy_mj_15w": p15["sustained_energy_mj_per_window_mean"] if p15 else None,
                    "energy_mj_10w": p10["sustained_energy_mj_per_window_mean"] if p10 else None,
                    "replay_1hz_compliant_w_15w": p15["replay_1hz_compliant_vdd_in_mean_w"] if p15 else None,
                    "replay_1hz_compliant_w_10w": p10["replay_1hz_compliant_vdd_in_mean_w"] if p10 else None,
                }
            )

    return {"C-E01": c_e01, "C-E02": c_e02, "C-E03": c_e03, "C-E04": c_e04, "C-E05": c_e05}, paired_10w_vs_15w


# ---------------------------------------------------------------------------
# Main importable entry point
# ---------------------------------------------------------------------------


def audit_topic11_results(
    *,
    raw_dir: Path | str,
    output_dir: Path | str,
    asset_plan: Path | str = DEFAULT_ASSET_PLAN,
    bundle_dir: Path | str | None = None,
    modes: tuple[str, ...] | list[str] = ("15W", "10W"),
    gates_json: Path | str | dict[str, Any] | None = None,
    closing_gates_json: Path | str | dict[str, Any] | None = None,
    project_root: Path | str = PROJECT,
) -> dict[str, Any]:
    """Run complete independent Topic 11 audit and write all summary artifacts.

    Protected-directory guard runs before any directory creation or file write.
    """
    proj = Path(project_root).resolve()
    out_dir = Path(output_dir).resolve()
    assert_not_protected_output_dir(out_dir, proj)

    raw_path = Path(raw_dir).resolve()
    bundle_path = Path(bundle_dir).resolve() if bundle_dir is not None else None
    plan_path = Path(asset_plan).resolve()

    modes_tuple = tuple(str(m) for m in modes)
    if not modes_tuple or any(m not in POWER_MODE_CONTRACTS for m in modes_tuple) or len(set(modes_tuple)) != len(modes_tuple):
        raise ValueError(f"Invalid --modes {modes_tuple!r}; expected unique subset of ('15W', '10W')")

    plan_rows = load_asset_plan(plan_path)
    plan_by_id = {r["config_id"]: r for r in plan_rows}
    failures: list[str] = []

    # 1. Manifests & environment
    bundle_info = _audit_manifests_and_env(raw_path, bundle_path, plan_rows, failures)

    # 2. Fidelity (frontends + 116 formal + 24 FP16 probes + NPY v1.0 scores)
    fidelity_rows, formal_fidelity_by_key, frontend_summary, probe_rows = _audit_fidelity(
        raw_path, bundle_path, plan_rows, plan_by_id, bundle_info, failures
    )

    # 3. Static footprint (30 assets, binary KiB/MiB/GiB units)
    static_rows = _audit_static_resources(
        raw_path, plan_rows, plan_by_id, formal_fidelity_by_key, bundle_info, failures
    )

    # 4 & 5. Per-mode hardware check, idle baselines, slow_probe, markers, latency & power records
    mode_results: dict[str, dict[str, Any]] = {}
    mode_hw_checks: dict[str, dict[str, Any]] = {}
    mode_baselines: dict[str, dict[str, dict[str, Any]]] = {}
    all_latency_records: list[dict[str, Any]] = []
    all_power_records: list[dict[str, Any]] = []

    for mode in modes_tuple:
        mode_dir = raw_path / mode
        mode_hw_checks[mode] = _audit_mode_check(mode_dir, mode, failures)
        mode_baselines[mode] = _audit_mode_baselines(mode_dir, mode, failures)
        slow_probe_info = _audit_mode_slow_probe(mode_dir, mode, plan_by_id, failures)
        mres = _audit_mode_records(
            raw_path,
            mode,
            plan_rows,
            plan_by_id,
            formal_fidelity_by_key,
            mode_baselines[mode],
            slow_probe_info,
            bundle_info,
            failures,
        )
        mode_results[mode] = mres
        all_latency_records.extend(mres["valid_latency_records"])
        all_power_records.extend(mres["valid_power_records"])

    # 6. 3-round aggregation + strict CV < 0.10 + CPK-Net speedup
    latency_agg, latency_cv_entries = _aggregate_latency_and_cv(
        all_latency_records, plan_rows, plan_by_id, modes_tuple, failures
    )
    power_agg, power_cv_entries = _aggregate_power_and_cv(
        all_power_records, plan_rows, plan_by_id, modes_tuple, failures
    )

    # 7. Merge & verify validation gates (wave0 quick/smoke + closing quick/smoke)
    merged_gates: dict[str, Any] = {}
    for src in (gates_json, closing_gates_json):
        if src is None:
            continue
        if isinstance(src, dict):
            merged_gates.update(src)
        else:
            gp = Path(src)
            if not gp.is_file():
                failures.append(f"Missing gates JSON file: {gp}")
            else:
                try:
                    loaded = load_strict_json(gp)
                    if not isinstance(loaded, dict):
                        raise ValueError("gates JSON must be a JSON object")
                    merged_gates.update(loaded)
                except Exception as exc:
                    failures.append(f"Invalid gates JSON {gp}: {exc}")

    gate_audit = _audit_validation_gates(
        merged_gates if merged_gates else None, bundle_info, proj, failures
    )

    # 8. Determine overall audit status strictly
    is_dual_mode = set(modes_tuple) == {"15W", "10W"}
    if failures:
        overall_status = "FAIL"
    elif not is_dual_mode:
        overall_status = "PROVISIONAL_PASS"
    elif not gate_audit["all_four_gates_verified"]:
        overall_status = "PENDING_CLOSING_GATE"
    else:
        overall_status = "PASS"

    # 9. Write all deliverables atomically
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy immutable manifests to output_dir if distinct from raw_dir
    deliverables: dict[str, str] = {}
    if out_dir != raw_path:
        for fname in ("bundle_manifest.json", "env_manifest.json"):
            src_f = raw_path / fname
            if src_f.is_file():
                dst_f = out_dir / fname
                atomic_write_text(dst_f, src_f.read_text(encoding="utf-8"))
                deliverables[fname] = str(dst_f)

    # 9a. static_footprint.{csv,md}
    static_cols = [
        "config_id",
        "method",
        "protocol",
        "density",
        "asset_kind",
        "model",
        "run_id",
        "total_params",
        "active_params",
        "inactive_params",
        "active_param_kib",
        "active_param_mib",
        "persistent_buffer_count",
        "persistent_buffer_kib",
        "active_prototype_rows",
        "active_prototype_kib",
        "training_accumulator_kib",
        "reference_library_mib",
        "expanded_table_gib",
        "fp32_active_deploy_bytes",
        "fp32_active_deploy_kib",
        "fp32_active_deploy_mib",
        "under_1mib_fp32",
        "checkpoint_file_mib",
        "trt_fp32_engine_mib",
        "trt_accel_engine_mib",
        "macs_flop_counter",
        "macs_thop",
        "macs_notes",
        "peak_rss_mib",
        "peak_cuda_mib",
        "peak_cuda_reserved_mib",
        "bartlett_expand_time_ms",
        "unified_memory_note",
    ]
    sf_csv, sf_md = write_csv_and_md(
        out_dir,
        "static_footprint",
        static_cols,
        static_rows,
        title="Topic 11 Static Deployment Footprint (30 Frozen Assets)",
        note=f"Binary units (1 KiB = 1,024 B; 1 MiB = 1,048,576 B; 1 GiB = 1,073,741,824 B). {UNIFIED_MEMORY_NOTE}",
    )
    deliverables["static_footprint_csv"] = str(sf_csv)
    deliverables["static_footprint_md"] = str(sf_md)

    # 9b. fidelity_s5_test.{csv,md}
    fid_cols = [
        "config_id",
        "method",
        "protocol",
        "density",
        "asset_kind",
        "model",
        "run_id",
        "discrete",
        "backend",
        "is_formal",
        "precision_actual",
        "num_windows",
        "mae_m",
        "rmse_m",
        "ref_mae_m",
        "delta_mae_m",
        "abs_delta_mae_m",
        "p99_abs_diff_m",
        "max_abs_diff_m",
        "max_score_abs_diff",
        "score_argmax_flip_count",
        "bin_flip_count",
        "max_jump_m",
        "fallback_used",
        "protected_fp32_layer_count",
        "engine_sha256",
        "engine_size_bytes",
        "pred_csv_relpath",
        "ieee_ref_mae_m",
        "abs_delta_mae_vs_ieee_m",
        "p99_abs_diff_vs_ieee_m",
        "max_abs_diff_vs_ieee_m",
        "status_vs_historical_csv",
        "status_vs_haiqin_ieee_fp32",
        "historical_tf32_provenance_gap",
        "gate_basis",
        "status",
        "fail_reason",
    ]
    fid_csv, fid_md = write_csv_and_md(
        out_dir,
        "fidelity_s5_test",
        fid_cols,
        fidelity_rows,
        title="Topic 11 Event S5 700-Window Numerical Fidelity Verification",
        note=f"Formal paths marked is_formal=1 (116 total); FP16 diagnostic probes marked is_formal=0. Quantile method: {QUANTILE_METHOD}.",
    )
    deliverables["fidelity_s5_test_csv"] = str(fid_csv)
    deliverables["fidelity_s5_test_md"] = str(fid_md)

    # 9c. latency_summary.{csv,md} and latency_aggregated.{csv,md}
    lat_cols = [
        "power_mode",
        "round",
        "kind",
        "backend",
        "config_id",
        "method",
        "protocol",
        "density",
        "asset_kind",
        "model",
        "run_id",
        "attempt",
        "block_seed",
        "sampling_mode",
        "is_slow_sampled",
        "slow_probe_mean_ms",
        "n_windows",
        "quantile_method",
        "mean_wall_ms",
        "median_wall_ms",
        "p95_wall_ms",
        "p99_wall_ms",
        "max_wall_ms",
        "stage_a_mean_ms",
        "stage_a_p99_ms",
        "stage_b_mean_ms",
        "stage_b_p99_ms",
        "stage_c_mean_ms",
        "stage_c_p99_ms",
        "rtf_mean",
        "rtf_max",
        "overrun_count",
        "zero_overrun_full_replay",
        "mean_abs_sum_gap_ms",
        "max_abs_sum_gap_ms",
        "engine_sha256",
        "attempt_relpath",
    ]
    lat_csv, lat_md = write_csv_and_md(
        out_dir,
        "latency_summary",
        lat_cols,
        all_latency_records,
        title="Topic 11 Per-Record Latency Summary",
        note=f"Independently recomputed from raw per_window.csv. Quantile method: {QUANTILE_METHOD}. Deadline: 1000.0 ms.",
    )
    deliverables["latency_summary_csv"] = str(lat_csv)
    deliverables["latency_summary_md"] = str(lat_md)

    lat_agg_cols = [
        "power_mode",
        "backend",
        "config_id",
        "method",
        "protocol",
        "density",
        "asset_kind",
        "model",
        "run_id",
        "sampling_mode",
        "n_windows_per_round",
        "total_timed_windows",
        "quantile_method",
        "r1_mean_wall_ms",
        "r2_mean_wall_ms",
        "r3_mean_wall_ms",
        "mean_wall_ms",
        "std_wall_ms",
        "cv",
        "cv_passed",
        "median_wall_ms",
        "p95_wall_ms",
        "p99_wall_ms",
        "max_wall_ms",
        "stage_a_mean_ms",
        "stage_b_mean_ms",
        "stage_c_mean_ms",
        "rtf_mean",
        "rtf_max",
        "total_overrun_count",
        "all_rounds_zero_overrun_full_replay",
        "speedup_anchor_config_id",
        "speedup_vs_cpk_mean",
        "speedup_vs_cpk_p99",
        "speedup_window_scope_note",
    ]
    lat_agg_csv, lat_agg_md = write_csv_and_md(
        out_dir,
        "latency_aggregated",
        lat_agg_cols,
        latency_agg,
        title="Topic 11 Three-Round Aggregated Latency & CPK-Net Speedup",
        note=f"CV = sample_std(ddof=1)/mean across rounds 1..3; pass requires CV < {CV_MAX_STRICT_LT:.2f} strictly.",
    )
    deliverables["latency_aggregated_csv"] = str(lat_agg_csv)
    deliverables["latency_aggregated_md"] = str(lat_agg_md)

    # 9d. power_telemetry.{csv,md} and power_aggregated.{csv,md}
    pwr_cols = [
        "power_mode",
        "round",
        "kind",
        "backend",
        "config_id",
        "method",
        "protocol",
        "density",
        "asset_kind",
        "model",
        "run_id",
        "attempt",
        "block_seed",
        "baseline_id",
        "idle_vdd_in_w",
        "idle_vdd_cpu_gpu_cv_w",
        "idle_vdd_soc_w",
        "idle_tj_c",
        "steady_start_mono_s",
        "steady_stop_mono_s",
        "sustained_ina_samples",
        "sustained_steady_windows",
        "sustained_vdd_in_mean_w",
        "sustained_vdd_in_std_w",
        "sustained_vdd_cpu_gpu_cv_mean_w",
        "sustained_vdd_soc_mean_w",
        "sustained_delta_w",
        "sustained_mean_wall_ms",
        "sustained_energy_mj_per_window",
        "fast_check_10win_mean_ms",
        "replay_1hz_skipped",
        "replay_1hz_skip_proof_valid",
        "replay_1hz_skip_reason",
        "replay_steady_start_mono_s",
        "replay_steady_stop_mono_s",
        "replay_1hz_ina_samples",
        "replay_1hz_window_count",
        "replay_1hz_vdd_in_mean_w",
        "replay_1hz_vdd_in_std_w",
        "replay_1hz_vdd_cpu_gpu_cv_mean_w",
        "replay_1hz_vdd_soc_mean_w",
        "replay_1hz_delta_w",
        "replay_1hz_deadline_overrun",
        "replay_1hz_overrun_count",
        "replay_1hz_actual_hz",
        "max_tj_c",
        "max_gpu_freq_mhz",
        "max_cpu_freq_mhz",
        "cooldown_duration_s",
        "cooldown_end_tj_c",
        "cooldown_passed",
        "engine_sha256",
        "attempt_relpath",
    ]
    pwr_csv, pwr_md = write_csv_and_md(
        out_dir,
        "power_telemetry",
        pwr_cols,
        all_power_records,
        title="Topic 11 Per-Record Power & Thermal Telemetry",
        note="Independently cropped to trailing 45 s steady-state window from raw timestamps. Missing/skipped 1 Hz values are blank (never zero-filled).",
    )
    deliverables["power_telemetry_csv"] = str(pwr_csv)
    deliverables["power_telemetry_md"] = str(pwr_md)

    pwr_agg_cols = [
        "power_mode",
        "backend",
        "config_id",
        "method",
        "protocol",
        "density",
        "asset_kind",
        "model",
        "run_id",
        "idle_vdd_in_w_mean",
        "r1_sustained_vdd_in_w",
        "r2_sustained_vdd_in_w",
        "r3_sustained_vdd_in_w",
        "sustained_vdd_in_mean_w",
        "sustained_vdd_in_std_w",
        "cv",
        "cv_passed",
        "sustained_delta_w_mean",
        "sustained_mean_wall_ms",
        "sustained_energy_mj_per_window_mean",
        "replay_1hz_measured_rounds",
        "replay_1hz_compliant_rounds",
        "replay_1hz_skipped_rounds",
        "replay_1hz_overrun_rounds",
        "replay_1hz_vdd_in_mean_w",
        "replay_1hz_delta_w_mean",
        "replay_1hz_compliant_vdd_in_mean_w",
        "replay_1hz_compliant_delta_w_mean",
        "replay_1hz_actual_hz_mean",
        "max_tj_c",
        "max_gpu_freq_mhz",
        "max_cpu_freq_mhz",
    ]
    pwr_agg_csv, pwr_agg_md = write_csv_and_md(
        out_dir,
        "power_aggregated",
        pwr_agg_cols,
        power_agg,
        title="Topic 11 Three-Round Aggregated Power & Energy Telemetry",
        note=f"Sustained VDD_IN CV pass requires CV < {CV_MAX_STRICT_LT:.2f} strictly. Compliant 1 Hz power averages only non-skipped, zero-overrun rounds.",
    )
    deliverables["power_aggregated_csv"] = str(pwr_agg_csv)
    deliverables["power_aggregated_md"] = str(pwr_agg_md)

    # 9e. reproducibility_check.json
    repro_payload = {
        "schema": BATCH_SCHEMA_VERSION,
        "generated_utc": utc_now_iso(),
        "audited_modes": list(modes_tuple),
        "quantile_method": QUANTILE_METHOD,
        "cv_threshold_strict_lt": CV_MAX_STRICT_LT,
        "status": "PASS" if not failures else "FAIL",
        "expected_counts": {
            "total": len(modes_tuple) * (333 + 138),
            "latency": len(modes_tuple) * 333,
            "power": len(modes_tuple) * 138,
            "per_mode": {m: {"total": 471, "latency": 333, "power": 138} for m in modes_tuple},
        },
        "actual_valid_counts": {
            "total": len(all_latency_records) + len(all_power_records),
            "latency": len(all_latency_records),
            "power": len(all_power_records),
            "per_mode": {
                m: {
                    "total": len(mode_results[m]["valid_latency_records"]) + len(mode_results[m]["valid_power_records"]),
                    "latency": len(mode_results[m]["valid_latency_records"]),
                    "power": len(mode_results[m]["valid_power_records"]),
                }
                for m in modes_tuple
            },
        },
        "key_diff": {
            "missing_keys": [k for m in modes_tuple for k in mode_results[m]["missing_keys"]],
            "extra_keys": [k for m in modes_tuple for k in mode_results[m]["extra_keys"]],
            "duplicate_keys": [k for m in modes_tuple for k in mode_results[m]["duplicate_keys"]],
            "marker_integrity_failures": [
                {"power_mode": m, **x} for m in modes_tuple for x in mode_results[m]["marker_failures"]
            ],
            "failed_fidelity_references": [
                {"power_mode": m, **x} for m in modes_tuple for x in mode_results[m]["failed_fidelity_references"]
            ],
        },
        "window_count_checks": {m: mode_results[m]["window_count_check"] for m in modes_tuple},
        "hardware_mode_checks": mode_hw_checks,
        "idle_baselines": mode_baselines,
        "slow_sampling": [x for m in modes_tuple for x in mode_results[m]["slow_sampling"]],
        "fast_check_skips": [x for m in modes_tuple for x in mode_results[m]["fast_check_skips"]],
        "cv_checks": {
            "latency": latency_cv_entries,
            "power": power_cv_entries,
            "latency_cv_failures": [x for x in latency_cv_entries if not x["passed"]],
            "power_cv_failures": [x for x in power_cv_entries if not x["passed"]],
        },
        "failed_attempts": [
            {"power_mode": m, **x} for m in modes_tuple for x in mode_results[m]["failed_attempts"]
        ],
        "cooldown_failures": [
            {"power_mode": m, **x} for m in modes_tuple for x in mode_results[m]["cooldown_failures"]
        ],
        "frontend_checks": frontend_summary,
        "failures": failures,
    }
    repro_path = out_dir / "reproducibility_check.json"
    atomic_write_json(repro_path, repro_payload)
    deliverables["reproducibility_check_json"] = str(repro_path)

    # 9f. run-ledger.json + run-ledger.md
    ledger_payload = {
        "schema": BATCH_SCHEMA_VERSION,
        "generated_utc": utc_now_iso(),
        "status": overall_status,
        "batch_id": bundle_info.get("batch_id"),
        "audited_modes": list(modes_tuple),
        "hashes": {
            "wave0_source_sha256": gate_audit["wave0_source_sha256"],
            "wave0_source_pair_match": gate_audit["wave0_source_pair_match"],
            "closing_source_sha256": gate_audit["closing_source_sha256"],
            "closing_source_pair_match": gate_audit["closing_source_pair_match"],
            "code_sha256_by_source": gate_audit["code_sha256_by_source"],
            "all_code_sha256_equal": gate_audit["all_code_sha256_equal"],
            "all_four_gates_verified": gate_audit["all_four_gates_verified"],
            "bundle_manifest_sha256": bundle_info.get("bundle_manifest_sha256"),
            "env_manifest_sha256": bundle_info.get("env_manifest_sha256"),
            "results_manifest_sealed": bundle_info.get("results_manifest_sealed"),
            "results_manifest_sha256": bundle_info.get("results_manifest_sha256"),
            "asset_plan_sha256": sha256_file(plan_path),
        },
        "validation_gates": gate_audit["gates"],
        "frozen_assets": [
            {
                "config_id": r["config_id"],
                "method": r["method"],
                "protocol": r["protocol"],
                "density": r["density"],
                "asset_kind": r["kind"],
                "model": r["model"],
                "run_id": r["run_id"],
                "artifact_relpath": r["artifact_relpath"],
                "prediction_sha256": r["prediction_sha256"],
            }
            for r in plan_rows
        ],
        "evidence_paths": {
            "asset_plan": str(plan_path),
            "raw_dir": str(raw_path),
            "bundle_dir": str(bundle_path) if bundle_path is not None else None,
            "output_dir": str(out_dir),
            "deliverables": dict(deliverables),
        },
    }
    ledger_json_path = out_dir / "run-ledger.json"
    atomic_write_json(ledger_json_path, ledger_payload)
    deliverables["run_ledger_json"] = str(ledger_json_path)

    ledger_md_lines = [
        "# Topic 11 Validation & Evidence Run Ledger",
        "",
        f"- **Status**: `{overall_status}`",
        f"- **Generated (UTC)**: `{ledger_payload['generated_utc']}`",
        f"- **Batch ID**: `{bundle_info.get('batch_id') or '—'}`",
        f"- **Audited Modes**: `{', '.join(modes_tuple)}`",
        f"- **wave0_source_sha256**: `{gate_audit['wave0_source_sha256'] or '—'}` (pair match: `{gate_audit['wave0_source_pair_match']}`)",
        f"- **closing_source_sha256**: `{gate_audit['closing_source_sha256'] or '—'}` (pair match: `{gate_audit['closing_source_pair_match']}`)",
        f"- **all_code_sha256_equal**: `{gate_audit['all_code_sha256_equal']}`",
        f"- **all_four_gates_verified**: `{gate_audit['all_four_gates_verified']}`",
        "",
        "## Four Validation Gates",
        "",
        "| Gate | Suite | Run ID | Status | Exit Code | source_sha256 | code_sha256 | Verified |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for gname in ("wave0_quick", "wave0_smoke", "closing_quick", "closing_smoke"):
        gd = gate_audit["gates"][gname]
        ledger_md_lines.append(
            f"| {gname} | {gd['expected_suite']} | {gd['run_id'] or '—'} | {gd['status'] or '—'} | "
            f"{gd.get('exit_code') if gd.get('exit_code') is not None else '—'} | "
            f"{gd['source_sha256'] or '—'} | {gd['code_sha256'] or '—'} | {gd['verified']} |"
        )
    ledger_md_lines.extend(
        [
            "",
            "## Frozen Asset Runs (30 Configs / 28 Unique Runs)",
            "",
            "| config_id | method | protocol | density | asset_kind | model | run_id |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in plan_rows:
        ledger_md_lines.append(
            f"| {r['config_id']} | {r['method']} | {r['protocol']} | {r['density']} | "
            f"{r['kind']} | {r['model']} | {r['run_id']} |"
        )
    ledger_md_lines.append("")
    ledger_md_path = out_dir / "run-ledger.md"
    atomic_write_text(ledger_md_path, "\n".join(ledger_md_lines))
    deliverables["run_ledger_md"] = str(ledger_md_path)

    # 9g. summary.json
    key_findings, paired_10w_vs_15w = _build_key_findings(
        static_rows, fidelity_rows, probe_rows, latency_agg, power_agg, modes_tuple
    )
    formal_fid = [r for r in fidelity_rows if r["is_formal"] == 1]
    summary_path = out_dir / "summary.json"
    deliverables["summary_json"] = str(summary_path)

    summary_payload = {
        "schema": BATCH_SCHEMA_VERSION,
        "generated_utc": utc_now_iso(),
        "status": overall_status,
        "batch_id": bundle_info.get("batch_id"),
        "audited_modes": list(modes_tuple),
        "is_dual_mode": is_dual_mode,
        "all_four_gates_verified": gate_audit["all_four_gates_verified"],
        "quantile_method": QUANTILE_METHOD,
        "cv_threshold_strict_lt": CV_MAX_STRICT_LT,
        "coverage": {
            "static_footprint_assets": len(static_rows),
            "static_footprint_expected": 30,
            "frontend_checks_status": frontend_summary["status"],
            "fidelity_formal_passed": sum(1 for r in formal_fid if r["status"] == "PASS"),
            "fidelity_formal_passed_vs_historical_csv": sum(
                1
                for r in formal_fid
                if r["status"] == "PASS" and r.get("gate_basis") != "haiqin_ieee_fp32_dual_ref"
            ),
            "fidelity_formal_passed_via_haiqin_ieee_dual_ref": sum(
                1
                for r in formal_fid
                if r["status"] == "PASS" and r.get("gate_basis") == "haiqin_ieee_fp32_dual_ref"
            ),
            "historical_tf32_provenance_gap_configs": sorted(
                {
                    r["config_id"]
                    for r in formal_fid
                    if r.get("gate_basis") == "haiqin_ieee_fp32_dual_ref"
                }
            ),
            "fidelity_formal_expected": 116,
            "fidelity_probes_total": len(probe_rows),
            "latency_valid_records": len(all_latency_records),
            "latency_expected_records": len(modes_tuple) * 333,
            "power_valid_records": len(all_power_records),
            "power_expected_records": len(modes_tuple) * 138,
            "total_valid_records": len(all_latency_records) + len(all_power_records),
            "total_expected_records": len(modes_tuple) * 471,
            "per_mode_window_counts": {m: mode_results[m]["window_count_check"] for m in modes_tuple},
        },
        "key_findings": key_findings,
        "paired_10w_vs_15w": paired_10w_vs_15w,
        "failure_count": len(failures),
        "failures": failures,
        "deliverables": deliverables,
    }
    atomic_write_json(summary_path, summary_payload)
    return summary_payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Pure-stdlib Topic 11 Jetson Orin NX independent auditor & summarizer. "
            "Recomputes all static, fidelity, latency, power, CV, and gate metrics from raw evidence."
        )
    )
    p.add_argument(
        "--asset-plan",
        type=Path,
        default=DEFAULT_ASSET_PLAN,
        help="Path to doc/topic11-asset-plan.csv (30 configs / 28 runs).",
    )
    p.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="Path to raw Jetson results directory (containing bundle_manifest.json, fidelity/, 15W/, 10W/).",
    )
    p.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Optional path to haiqin/Jetson bundle dir (for historical prediction CSVs and supplementary/discrete_refs/*.npy).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for audited CSV/MD/JSON deliverables (protected historical dirs are refused).",
    )
    p.add_argument(
        "--modes",
        nargs="+",
        choices=("15W", "10W"),
        default=["15W", "10W"],
        help="Power modes to audit (e.g. '--modes 15W' for single-mode provisional audit, or '--modes 15W 10W').",
    )
    p.add_argument(
        "--gates-json",
        type=Path,
        default=None,
        help="Optional JSON describing validation gates (wave0_quick, wave0_smoke, closing_quick, closing_smoke).",
    )
    p.add_argument(
        "--closing-gates-json",
        type=Path,
        default=None,
        help="Optional JSON providing or overriding closing validation gates (closing_quick, closing_smoke).",
    )
    p.add_argument(
        "--allow-provisional",
        action="store_true",
        help="Return exit code 0 for PROVISIONAL_PASS or PENDING_CLOSING_GATE (never upgrades summary status to PASS).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = audit_topic11_results(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        asset_plan=args.asset_plan,
        bundle_dir=args.bundle_dir,
        modes=tuple(args.modes),
        gates_json=args.gates_json,
        closing_gates_json=args.closing_gates_json,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "audited_modes": summary["audited_modes"],
                "coverage": summary["coverage"],
                "failure_count": summary["failure_count"],
                "failures_preview": summary["failures"][:10],
                "summary_json": summary["deliverables"]["summary_json"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    st = summary["status"]
    if st == "PASS":
        return 0
    if st in ("PROVISIONAL_PASS", "PENDING_CLOSING_GATE") and args.allow_provisional:
        return 0
    return 1 if st == "FAIL" else 2


if __name__ == "__main__":
    raise SystemExit(main())
