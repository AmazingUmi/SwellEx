"""Pure-stdlib Topic 07 full 5-factor matrix auditor and statistical summarizer.

Unifies the 60 Topic 06 ``main_bs16`` slots (Q1-Q5, batch_size=16) with the 132
Topic 07 completion slots across the canonical balanced 5-factor design:

    bandwidth (2: f22, f64) x window (2: s1, s9) x direction (2: before, after)
    x method (2: RBD, SCM) x stride/density (4: 1, 2, 4, 8) x seed (3: 2026, 2027, 2028)
    = 16 dataset cells x 4 strides x 3 seeds = 64 cells x 3 seeds = 192 slots

Strictly uses Python standard library modules (plus pure-stdlib contract helpers in
``scripts.network_training.catalog`` and ``scripts.remote_workflow``); imports zero
numerical, plotting, or neural packages (no ``numpy``, ``scipy``, ``torch``,
``pandas``, ``matplotlib``, or ``h5py``).

Enforces:
- Exact 192 unique slots across the 5-factor design when ``--allow-partial`` is False
- ``pack == "base_pack"``, ``status == "PASS"``, ``exit_code == 0``, ``not_run == []``
- ``delivery-verification.json`` ``status == "PASS"`` and matching ``run_id``
- Zero missing required run artifacts (manifest, request, generation_config,
  data_identity, datasets report, metrics report, neural summary, history, command,
  prediction CSV)
- Cross-check of ``generation_config.json`` and ``data_identity.json`` against ledger
  factors (specifically verifying Topic 06 Q3/Q4 map to ``f64 + s9 + SCM``)
- Parameter counts (``SCM=168084``, ``RBD=167844``), ``batch_size=16``,
  ``epochs=100``, ``val_split_mode="periodic_blocked"``, all four ``bproto_*`` switches True
- Exact Near (< 1.15 km), Mid [1.15, 1.65) km, Far (>= 1.65 km) orthogonal
  decomposition ``RMSE^2 = Debiased_RMSE^2 + Bias^2``
- Optional ``--strict-source-sha`` and ``--strict-cache-audit`` (verifying 11 unique
  Topic 07 datasets [7 RBD + 4 SCM] generated once and reused 121 times across 132 slots)
- Balanced 5-way fixed-effects factorial ANOVA with exact orthogonality check
  (``sum(all_SS) == SS_total``), single-factor & 8-stratum marginals, and controlled
  paired contrasts holding all remaining factors + seed fixed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import sys

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.network_training.catalog import resolve_selection
from scripts.remote_workflow.config import subsampled_endpoint_count
from scripts.remote_workflow.metrics_contract import (
    PredictionRow,
    TIME_TOLERANCE,
    compute_prediction_metrics,
    parse_prediction_bytes,
)
from scripts.remote_workflow.packs import DEFAULT_PACK

BANDWIDTHS = ("f22", "f64")
WINDOWS = ("s1", "s9")
DIRECTIONS = ("before", "after")
METHODS_CANONICAL = ("RBD", "SCM")
STRIDES = (1, 2, 4, 8)
STRIDE_RATIO_LABELS = {1: "100%", 2: "50%", 4: "25%", 8: "12.5%"}
SEEDS = (2026, 2027, 2028)

EXPECTED_TOTAL_SLOTS = 192
EXPECTED_TOPIC06_SLOTS = 60
EXPECTED_TOPIC07_SLOTS = 132
EXPECTED_CELLS = 64
EXPECTED_DATASET_CELLS = 16
EXPECTED_TOPIC07_GENERATED_DATASETS = 11
EXPECTED_TOPIC07_GENERATED_RBD = 7
EXPECTED_TOPIC07_GENERATED_SCM = 4
EXPECTED_TOPIC07_REUSED_SLOTS = 121

CANONICAL_NETWORK = "complex_BridgeProtoNet"
CANONICAL_BATCH_SIZE = 16
CANONICAL_EPOCHS = 100
EXPECTED_PARAMETER_COUNTS = {"SCM": 168084, "RBD": 167844}
EXPECTED_FEATURE_DIM = {"RBD": 21, "SCM": 231}
EXPECTED_FREQ_BINS = {"f22": 22, "f64": 64}
EXPECTED_VAL_GAP_S = {"s1": 1.0, "s9": 9.0}

BASE_TRAIN_WINDOWS: dict[tuple[str, str], int] = {
    ("s1", "before"): 640,
    ("s1", "after"): 560,
    ("s9", "before"): 560,
    ("s9", "after"): 480,
}
EXPECTED_VAL_WINDOWS: dict[tuple[str, str], int] = {
    ("s1", "before"): 160,
    ("s1", "after"): 140,
    ("s9", "before"): 160,
    ("s9", "after"): 140,
}
EXPECTED_POOL_WINDOWS: dict[str, int] = {"before": 800, "after": 700}
EXPECTED_TEST_WINDOWS: dict[str, int] = {"before": 700, "after": 800}

TOPIC06_QUADRANT_CELLS: dict[str, tuple[str, str, str, str]] = {
    "Q1": ("f22", "s1", "before", "SCM"),
    "Q2": ("f22", "s1", "after", "SCM"),
    "Q3": ("f64", "s9", "before", "SCM"),
    "Q4": ("f64", "s9", "after", "SCM"),
    "Q5": ("f22", "s1", "before", "RBD"),
}
CELL_TO_TOPIC06_QUADRANT: dict[tuple[str, str, str, str], str] = {
    val: key for key, val in TOPIC06_QUADRANT_CELLS.items()
}

NEAR_UPPER_KM = 1.15
FAR_LOWER_KM = 1.65

METRIC_KEYS = (
    "mae",
    "rmse",
    "debiased_rmse",
    "bias",
    "abs_bias",
    "p95_abs",
    "near_mae",
    "near_rmse",
    "near_debiased_rmse",
    "near_bias",
    "near_abs_bias",
    "mid_mae",
    "mid_rmse",
    "mid_debiased_rmse",
    "mid_bias",
    "mid_abs_bias",
    "far_mae",
    "far_rmse",
    "far_debiased_rmse",
    "far_bias",
    "far_abs_bias",
)
RATIO_METRIC_KEYS = (
    "bias_energy_share",
    "near_bias_energy_share",
    "mid_bias_energy_share",
    "far_bias_energy_share",
)
REPORT_METRIC_FIELD_BY_KEY = {
    "mae": "mae_km",
    "rmse": "rmse_km",
    "debiased_rmse": "debiased_rmse_km",
    "bias": "bias_km",
    "p95_abs": "p95_abs_km",
}
NONNEGATIVE_METRIC_KEYS = {
    key for key in METRIC_KEYS if not key.endswith("_bias") and key != "bias"
} | {"abs_bias", "near_abs_bias", "mid_abs_bias", "far_abs_bias"}

ANOVA_FACTORS: tuple[tuple[str, str, tuple[object, ...]], ...] = (
    ("A", "bandwidth", BANDWIDTHS),
    ("B", "window", WINDOWS),
    ("C", "direction", DIRECTIONS),
    ("D", "method", METHODS_CANONICAL),
    ("E", "stride", STRIDES),
)
ANOVA_FACTOR_TITLES = {
    "bandwidth": "Bandwidth (f64 vs f22)",
    "window": "Window (s9 vs s1)",
    "direction": "Direction (after vs before)",
    "method": "Method (RBD vs SCM)",
    "stride": "Density/Stride (1,2,4,8)",
}
ANOVA_RESPONSES = (
    "mae_m",
    "rmse_m",
    "debiased_rmse_m",
    "abs_bias_m",
    "bias_energy_share",
)

CONTRAST_METRICS = (
    ("mae_m", "m", True),
    ("rmse_m", "m", True),
    ("debiased_rmse_m", "m", True),
    ("abs_bias_m", "m", True),
    ("bias_m", "m", False),
    ("bias_energy_share", "fraction", True),
    ("p95_abs_m", "m", True),
    ("near_mae_m", "m", True),
    ("mid_mae_m", "m", True),
    ("far_mae_m", "m", True),
    ("near_debiased_rmse_m", "m", True),
    ("mid_debiased_rmse_m", "m", True),
    ("far_debiased_rmse_m", "m", True),
    ("near_abs_bias_m", "m", True),
    ("mid_abs_bias_m", "m", True),
    ("far_abs_bias_m", "m", True),
    ("near_bias_m", "m", False),
    ("mid_bias_m", "m", False),
    ("far_bias_m", "m", False),
)

ALL_OUTPUT_FILENAMES = (
    "summary.json",
    "diagnostics.json",
    "slot_metrics.csv",
    "cell_summary.csv",
    "cell_summary.md",
    "marginal_summary.csv",
    "marginal_summary.md",
    "anova_five_way.csv",
    "anova_five_way.md",
    "paired_contrasts.csv",
    "paired_contrasts.md",
    "zone_decomposition.csv",
    "zone_decomposition.md",
    "cache_audit.csv",
    "cache_audit.md",
)

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+\-]*")


def effective_steps_per_epoch(sample_count: int, batch_size: int) -> int:
    if sample_count < 1 or batch_size < 1:
        raise ValueError("sample_count and batch_size must be positive")
    drop_last = sample_count > batch_size and sample_count % batch_size == 1
    if drop_last:
        return sample_count // batch_size
    return math.ceil(sample_count / batch_size)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def parse_strict_json(raw: bytes) -> object:
    return json.loads(
        raw,
        object_pairs_hook=unique_object,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {value}")),
    )


def read_evidence_bytes(path: Path, sources: dict[str, dict], root: Path | None = None) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or symlinked evidence file: {path}")
    resolved = path.resolve()
    if root is not None and not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Evidence path escapes root {root}: {path}")
    raw = resolved.read_bytes()
    sources[str(resolved)] = {
        "path": str(resolved),
        "size_bytes": len(raw),
        "sha256": sha256_bytes(raw),
    }
    return raw


def read_evidence_json(path: Path, sources: dict[str, dict], root: Path | None = None) -> object:
    return parse_strict_json(read_evidence_bytes(path, sources, root))


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            serialized: dict[str, object] = {}
            for key in columns:
                val = row.get(key)
                if isinstance(val, (dict, list)):
                    serialized[key] = json.dumps(val, ensure_ascii=False, sort_keys=True)
                else:
                    serialized[key] = val
            writer.writerow(serialized)


def finite_float(value: object, label: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    out = float(value)
    if nonnegative and out < 0.0:
        raise ValueError(f"{label} must be nonnegative")
    return out


# ---------------------------------------------------------------------------
# Pure-stdlib special functions for exact F-test and Student-t inference
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction expansion for incomplete beta function I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Evaluate regularized incomplete beta function I_x(a, b) for a,b > 0, x in [0, 1]."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("Beta parameters a and b must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = 0.0 if log_bt < -745.0 else math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return max(0.0, min(1.0, val))


def f_test_p_value(f_stat: float, df1: int, df2: int) -> float:
    """Upper-tail p-value P(F_{df1, df2} >= f_stat)."""
    if df1 < 1 or df2 < 1:
        raise ValueError("F degrees of freedom must be positive")
    if f_stat <= 0.0:
        return 1.0
    x = df2 / (df2 + df1 * f_stat)
    return regularized_incomplete_beta(0.5 * df2, 0.5 * df1, x)


def student_t_two_sided_p_value(t_stat: float, df: int) -> float:
    """Two-sided p-value P(|T_{df}| >= |t_stat|)."""
    if df < 1:
        raise ValueError("Student-t degrees of freedom must be positive")
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return regularized_incomplete_beta(0.5 * df, 0.5, x)


def student_t_crit_95(df: int) -> float:
    """Exact two-sided 95% critical value t_{0.975, df} via bisection on regularized_incomplete_beta."""
    if df < 1:
        raise ValueError("Student-t degrees of freedom must be positive")
    target_alpha = 0.05
    lo = 0.0
    hi = 4.0
    while student_t_two_sided_p_value(hi, df) > target_alpha:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p_value(mid, df) > target_alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Zone metrics & descriptive stats
# ---------------------------------------------------------------------------


def _zone_decomposition(residuals_km: list[float], prefix: str) -> dict[str, object]:
    n = len(residuals_km)
    mae_km = math.fsum(abs(r) for r in residuals_km) / n
    mse_km2 = math.fsum(r * r for r in residuals_km) / n
    rmse_km = math.sqrt(mse_km2)
    bias_km = math.fsum(residuals_km) / n
    abs_bias_km = abs(bias_km)
    debiased_rmse_km = math.sqrt(max(0.0, mse_km2 - bias_km * bias_km))
    bias_energy_share = (bias_km * bias_km) / max(mse_km2, 1e-12)
    return {
        f"{prefix}_samples": n,
        f"{prefix}_mae_km": mae_km,
        f"{prefix}_rmse_km": rmse_km,
        f"{prefix}_debiased_rmse_km": debiased_rmse_km,
        f"{prefix}_bias_km": bias_km,
        f"{prefix}_abs_bias_km": abs_bias_km,
        f"{prefix}_bias_energy_share": bias_energy_share,
    }


def compute_zone_metrics(rows: list[PredictionRow]) -> dict[str, object]:
    """Compute Near (<1.15 km), Mid [1.15, 1.65) km, and Far (>=1.65 km) orthogonal decomposition."""
    if not rows:
        raise ValueError("Cannot compute range-zone metrics on empty prediction rows")
    near_res = [r.residual_km for r in rows if r.true_km < NEAR_UPPER_KM]
    mid_res = [r.residual_km for r in rows if NEAR_UPPER_KM <= r.true_km < FAR_LOWER_KM]
    far_res = [r.residual_km for r in rows if r.true_km >= FAR_LOWER_KM]
    if not near_res or not mid_res or not far_res:
        raise ValueError(
            "Prediction rows must cover Near (<1.15 km), Mid [1.15, 1.65) km, and Far (>=1.65 km): "
            f"counts=({len(near_res)}, {len(mid_res)}, {len(far_res)})"
        )
    out: dict[str, object] = {}
    out.update(_zone_decomposition(near_res, "near"))
    out.update(_zone_decomposition(mid_res, "mid"))
    out.update(_zone_decomposition(far_res, "far"))
    return out


def describe_values(values: list[float], *, scale: float = 1.0) -> dict[str, object]:
    if not values:
        raise ValueError("Cannot describe empty sequence")
    n = len(values)
    scaled = [v * scale for v in values]
    mean_v = math.fsum(scaled) / n
    sd_v = statistics.stdev(scaled) if n > 1 else None
    return {
        "n": n,
        "mean": mean_v,
        "sd": sd_v,
    }


def describe_km_and_m(values_km: list[float]) -> dict[str, object]:
    if not values_km:
        raise ValueError("Cannot describe empty km sequence")
    n = len(values_km)
    values_m = [v * 1000.0 for v in values_km]
    mean_km = math.fsum(values_km) / n
    mean_m = math.fsum(values_m) / n
    sd_km = statistics.stdev(values_km) if n > 1 else None
    sd_m = statistics.stdev(values_m) if n > 1 else None
    return {
        "n": n,
        "mean_m": mean_m,
        "sd_m": sd_m,
        "mean_km": mean_km,
        "sd_km": sd_km,
    }


def describe_ratio(values: list[float]) -> dict[str, object]:
    if not values:
        raise ValueError("Cannot describe empty ratio sequence")
    n = len(values)
    values_pct = [v * 100.0 for v in values]
    mean_v = math.fsum(values) / n
    mean_pct = math.fsum(values_pct) / n
    sd_v = statistics.stdev(values) if n > 1 else None
    sd_pct = statistics.stdev(values_pct) if n > 1 else None
    return {
        "n": n,
        "mean": mean_v,
        "sd": sd_v,
        "mean_pct": mean_pct,
        "sd_pct": sd_pct,
    }


# ---------------------------------------------------------------------------
# Ledger validation
# ---------------------------------------------------------------------------


def canonical_cell_name(bandwidth: str, window: str, direction: str, method: str) -> str:
    return f"{bandwidth}_{window}_{direction}_{method}"


def _parse_hex64(value: object, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase 64-char SHA256 hex digest, got {value!r}")
    return value


def _normalize_slot(raw_slot: object, index: int) -> dict[str, object]:
    if not isinstance(raw_slot, dict):
        raise ValueError(f"Ledger slot #{index} must be an object")
    allowed = {
        "cohort",
        "topic",
        "cell",
        "quadrant",
        "bandwidth",
        "window",
        "direction",
        "method",
        "stride",
        "seed",
        "network",
        "model",
        "variant",
        "part",
        "group",
        "batch_size",
        "run_id",
        "expected_source_sha256",
        "expected_config_sha256",
        "expected_dataset_reused",
    }
    unknown = set(raw_slot) - allowed
    if unknown:
        raise ValueError(f"Ledger slot #{index} contains unknown fields: {sorted(unknown)}")

    bandwidth = raw_slot.get("bandwidth")
    if bandwidth not in BANDWIDTHS:
        raise ValueError(f"Ledger slot #{index} bandwidth must be one of {BANDWIDTHS}, got {bandwidth!r}")
    window = raw_slot.get("window")
    if window not in WINDOWS:
        raise ValueError(f"Ledger slot #{index} window must be one of {WINDOWS}, got {window!r}")
    direction = raw_slot.get("direction")
    if direction not in DIRECTIONS:
        raise ValueError(f"Ledger slot #{index} direction must be one of {DIRECTIONS}, got {direction!r}")
    method = raw_slot.get("method")
    if method not in METHODS_CANONICAL:
        raise ValueError(f"Ledger slot #{index} method must be one of {METHODS_CANONICAL}, got {method!r}")

    stride = raw_slot.get("stride")
    if type(stride) is not int or stride not in STRIDES:
        raise ValueError(f"Ledger slot #{index} stride must be one of {STRIDES}, got {stride!r}")
    seed = raw_slot.get("seed")
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError(f"Ledger slot #{index} seed must be one of {SEEDS}, got {seed!r}")

    network = raw_slot.get("network", CANONICAL_NETWORK)
    if network != CANONICAL_NETWORK:
        raise ValueError(f"Ledger slot #{index} requires network={CANONICAL_NETWORK!r}, got {network!r}")
    resolved = resolve_selection(method, CANONICAL_NETWORK)
    canonical_model = resolved["model"]
    if "model" in raw_slot and raw_slot["model"] is not None and raw_slot["model"] != canonical_model:
        raise ValueError(
            f"Ledger slot #{index} model {raw_slot['model']!r} != canonical {canonical_model!r}"
        )
    if "variant" in raw_slot and raw_slot["variant"] is not None:
        if raw_slot["variant"] not in {CANONICAL_NETWORK, "BProto_Full_bs16"}:
            raise ValueError(f"Ledger slot #{index} unsupported variant {raw_slot['variant']!r}")

    batch_size = raw_slot.get("batch_size", CANONICAL_BATCH_SIZE)
    if type(batch_size) is not int or batch_size != CANONICAL_BATCH_SIZE:
        raise ValueError(f"Ledger slot #{index} requires batch_size={CANONICAL_BATCH_SIZE}, got {batch_size!r}")

    cell_tuple = (bandwidth, window, direction, method)
    canonical_cell = canonical_cell_name(*cell_tuple)
    expected_t06_quadrant = CELL_TO_TOPIC06_QUADRANT.get(cell_tuple)
    inferred_cohort = "topic06_main_bs16" if expected_t06_quadrant is not None else "topic07_completion"

    raw_cohort = raw_slot.get("cohort")
    raw_topic = raw_slot.get("topic")
    if raw_cohort is not None:
        if raw_cohort in {"topic06_main_bs16", "topic06"}:
            norm_cohort = "topic06_main_bs16"
        elif raw_cohort in {"topic07_completion", "topic07"}:
            norm_cohort = "topic07_completion"
        else:
            raise ValueError(f"Ledger slot #{index} invalid cohort {raw_cohort!r}")
    else:
        norm_cohort = None

    if raw_topic is not None:
        if raw_topic in {"topic06", "topic06_main_bs16"}:
            norm_topic_cohort = "topic06_main_bs16"
        elif raw_topic in {"topic07", "topic07_completion"}:
            norm_topic_cohort = "topic07_completion"
        else:
            raise ValueError(f"Ledger slot #{index} invalid topic {raw_topic!r}")
    else:
        norm_topic_cohort = None

    if norm_cohort is not None and norm_topic_cohort is not None and norm_cohort != norm_topic_cohort:
        raise ValueError(f"Ledger slot #{index} conflicting cohort={raw_cohort!r} and topic={raw_topic!r}")

    cohort = norm_cohort or norm_topic_cohort or inferred_cohort
    if cohort != inferred_cohort:
        raise ValueError(
            f"Ledger slot #{index} cell {canonical_cell} belongs to {inferred_cohort!r}, got {cohort!r}"
        )
    topic = "topic06" if cohort == "topic06_main_bs16" else "topic07"

    raw_quadrant = raw_slot.get("quadrant")
    if raw_quadrant is not None:
        if expected_t06_quadrant is not None:
            if raw_quadrant != expected_t06_quadrant:
                raise ValueError(
                    f"Ledger slot #{index} cell {canonical_cell} requires quadrant={expected_t06_quadrant!r}, "
                    f"got {raw_quadrant!r}"
                )
        elif raw_quadrant not in {"", "T07", "completion", canonical_cell}:
            raise ValueError(
                f"Ledger slot #{index} Topic 07 cell {canonical_cell} cannot claim Topic 06 quadrant={raw_quadrant!r}"
            )

    raw_cell = raw_slot.get("cell")
    if raw_cell is not None:
        valid_cell_aliases = {canonical_cell, f"{bandwidth}_{window}"}
        if expected_t06_quadrant is not None:
            valid_cell_aliases.add(expected_t06_quadrant)
        if raw_cell not in valid_cell_aliases:
            raise ValueError(
                f"Ledger slot #{index} cell={raw_cell!r} conflicts with {canonical_cell!r}"
            )

    if "part" in raw_slot and raw_slot["part"] is not None:
        if cohort == "topic06_main_bs16" and raw_slot["part"] != "PartA2":
            raise ValueError(f"Ledger slot #{index} Topic 06 main_bs16 requires part='PartA2', got {raw_slot['part']!r}")
    if "group" in raw_slot and raw_slot["group"] is not None:
        if cohort == "topic06_main_bs16" and raw_slot["group"] != "main_bs16":
            raise ValueError(f"Ledger slot #{index} Topic 06 main_bs16 requires group='main_bs16', got {raw_slot['group']!r}")

    run_id = raw_slot.get("run_id")
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id) or run_id in {".", ".."}:
        raise ValueError(f"Ledger slot #{index} run_id must be a safe single-segment directory name, got {run_id!r}")

    expected_dataset_reused = raw_slot.get("expected_dataset_reused")
    if expected_dataset_reused is not None and type(expected_dataset_reused) is not bool:
        raise ValueError(f"Ledger slot #{index} expected_dataset_reused must be boolean when provided")

    normalized: dict[str, object] = {
        "cohort": cohort,
        "topic": topic,
        "cell": canonical_cell,
        "quadrant": expected_t06_quadrant,
        "bandwidth": bandwidth,
        "window": window,
        "direction": direction,
        "method": method,
        "stride": stride,
        "nominal_ratio": STRIDE_RATIO_LABELS[stride],
        "seed": seed,
        "network": CANONICAL_NETWORK,
        "model": canonical_model,
        "batch_size": CANONICAL_BATCH_SIZE,
        "run_id": run_id,
    }
    if "expected_source_sha256" in raw_slot:
        sha = _parse_hex64(raw_slot["expected_source_sha256"], f"Ledger slot #{index} expected_source_sha256")
        if sha is not None:
            normalized["expected_source_sha256"] = sha
    if "expected_config_sha256" in raw_slot:
        csha = _parse_hex64(raw_slot["expected_config_sha256"], f"Ledger slot #{index} expected_config_sha256")
        if csha is not None:
            normalized["expected_config_sha256"] = csha
    if expected_dataset_reused is not None:
        normalized["expected_dataset_reused"] = expected_dataset_reused
    return normalized


def validate_ledger(
    raw: object,
    *,
    allow_partial: bool = False,
) -> tuple[list[dict[str, object]], str | None, str | None]:
    if not isinstance(raw, dict):
        raise ValueError("Ledger root must be a JSON object")
    allowed_top = {
        "schema_version",
        "pack",
        "expected_slots",
        "topic06_source_sha256",
        "topic07_source_sha256",
        "slots",
        "description",
        "created_at",
        "status",
        "notes",
    }
    unknown_top = set(raw) - allowed_top
    if unknown_top:
        raise ValueError(f"Ledger contains unknown top-level keys: {sorted(unknown_top)}")
    if type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
        raise ValueError("Ledger requires schema_version=1")
    if raw.get("pack") != DEFAULT_PACK:
        raise ValueError(f"Ledger requires pack={DEFAULT_PACK!r}")
    raw_slots = raw.get("slots")
    if not isinstance(raw_slots, list) or not raw_slots:
        raise ValueError("Ledger requires a nonempty 'slots' list")

    t06_pin = _parse_hex64(raw.get("topic06_source_sha256"), "Ledger topic06_source_sha256")
    t07_pin = _parse_hex64(raw.get("topic07_source_sha256"), "Ledger topic07_source_sha256")

    slots: list[dict[str, object]] = []
    seen_factors: set[tuple[object, ...]] = set()
    seen_run_method: set[tuple[str, str]] = set()
    run_id_meta: dict[str, tuple[str, str, str, str, int, int]] = {}

    for index, item in enumerate(raw_slots):
        slot = _normalize_slot(item, index)
        fkey = (
            slot["bandwidth"],
            slot["window"],
            slot["direction"],
            slot["method"],
            slot["stride"],
            slot["seed"],
        )
        if fkey in seen_factors:
            raise ValueError(f"Duplicate factor combination in ledger: {fkey}")
        seen_factors.add(fkey)

        rid = str(slot["run_id"])
        mth = str(slot["method"])
        rm_key = (rid, mth)
        if rm_key in seen_run_method:
            raise ValueError(f"Duplicate (run_id, method) in ledger: {rm_key}")
        seen_run_method.add(rm_key)

        shared_sig = (
            str(slot["cohort"]),
            str(slot["bandwidth"]),
            str(slot["window"]),
            str(slot["direction"]),
            int(slot["stride"]),
            int(slot["seed"]),
        )
        if rid in run_id_meta:
            if run_id_meta[rid] != shared_sig or slot["cohort"] == "topic06_main_bs16":
                raise ValueError(
                    f"run_id {rid!r} cannot be reused across distinct conditions or Topic 06 slots: "
                    f"{run_id_meta[rid]} vs {shared_sig}"
                )
        else:
            run_id_meta[rid] = shared_sig

        slots.append(slot)

    if "expected_slots" in raw and raw["expected_slots"] is not None:
        exp_slots = raw["expected_slots"]
        if type(exp_slots) is not int or exp_slots < 1:
            raise ValueError(f"Ledger expected_slots must be a positive integer, got {exp_slots!r}")
        if exp_slots != len(slots) and not allow_partial:
            raise ValueError(f"Ledger expected_slots={exp_slots} differs from slot count {len(slots)}")
        if not allow_partial and exp_slots != EXPECTED_TOTAL_SLOTS:
            raise ValueError(
                f"Full Topic 07 matrix requires expected_slots={EXPECTED_TOTAL_SLOTS}, got {exp_slots}"
            )

    if not allow_partial:
        if len(slots) != EXPECTED_TOTAL_SLOTS:
            raise ValueError(
                f"Full Topic 07 matrix requires exactly {EXPECTED_TOTAL_SLOTS} slots "
                f"(use --allow-partial for partial runs), got {len(slots)}"
            )
        t06_count = sum(1 for s in slots if s["cohort"] == "topic06_main_bs16")
        t07_count = sum(1 for s in slots if s["cohort"] == "topic07_completion")
        if t06_count != EXPECTED_TOPIC06_SLOTS or t07_count != EXPECTED_TOPIC07_SLOTS:
            raise ValueError(
                f"Expected ({EXPECTED_TOPIC06_SLOTS} Topic 06 + {EXPECTED_TOPIC07_SLOTS} Topic 07) slots, "
                f"got ({t06_count} + {t07_count})"
            )
        expected_universe = set(itertools.product(BANDWIDTHS, WINDOWS, DIRECTIONS, METHODS_CANONICAL, STRIDES, SEEDS))
        missing = sorted(expected_universe - seen_factors)
        if missing:
            raise ValueError(f"Ledger missing factor combinations: {missing[:5]}")

    return slots, t06_pin, t07_pin


# ---------------------------------------------------------------------------
# Run directory resolution and artifact verification
# ---------------------------------------------------------------------------


def _resolve_run_dir(run_id: str, roots: list[Path]) -> Path:
    matches: list[Path] = []
    for root in roots:
        resolved_root = root.resolve()
        candidate = resolved_root / run_id
        if candidate.is_symlink():
            raise ValueError(f"Run directory must not be a symlink: {candidate}")
        if candidate.is_dir():
            resolved_candidate = candidate.resolve()
            if not resolved_candidate.is_relative_to(resolved_root):
                raise ValueError(f"Run directory escapes root {resolved_root}: {candidate}")
            if resolved_candidate not in matches:
                matches.append(resolved_candidate)
    if not matches:
        roots_text = ", ".join(str(r) for r in roots)
        raise ValueError(f"Missing run directory for {run_id!r} under roots: {roots_text}")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous duplicate run directory for {run_id!r}: {matches}")
    return matches[0]


def _optional_single_glob(directory: Path, pattern: str) -> Path | None:
    if not directory.is_dir():
        return None
    matches = sorted(p for p in directory.glob(pattern) if not p.name.startswith("._"))
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f"Expected at most one {pattern} in {directory}, found {len(matches)}")
    return matches[0]


def _required_single_glob(directory: Path, pattern: str, label: str) -> Path:
    match = _optional_single_glob(directory, pattern)
    if match is None:
        raise ValueError(f"Missing required {label} ({pattern}) in {directory}")
    return match


def _parse_cli_option_int(argv: list[str], flag: str) -> int | None:
    if flag not in argv:
        return None
    idx = argv.index(flag)
    if idx + 1 >= len(argv):
        raise ValueError(f"CLI flag {flag} lacks value in command.json")
    return int(argv[idx + 1])


def _parse_cli_option_str(argv: list[str], flag: str) -> str | None:
    if flag not in argv:
        return None
    idx = argv.index(flag)
    if idx + 1 >= len(argv):
        raise ValueError(f"CLI flag {flag} lacks value in command.json")
    return str(argv[idx + 1])


def _parse_cli_option_float(argv: list[str], flag: str) -> float | None:
    if flag not in argv:
        return None
    idx = argv.index(flag)
    if idx + 1 >= len(argv):
        raise ValueError(f"CLI flag {flag} lacks value in command.json")
    return float(argv[idx + 1])


def _consensus_value(observations: list[tuple[str, object]], label: str, *, required: bool = True) -> object:
    present = [(src, val) for src, val in observations if val is not None]
    if not present:
        if required:
            raise ValueError(f"Missing verifiable {label}")
        return None
    first_src, first_val = present[0]
    for src, val in present[1:]:
        if type(val) is not type(first_val) and not (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and isinstance(first_val, (int, float))
            and not isinstance(first_val, bool)
            and math.isclose(float(val), float(first_val), rel_tol=0.0, abs_tol=1e-9)
        ):
            raise ValueError(f"Conflicting {label} between {first_src}={first_val!r} and {src}={val!r}")
        if isinstance(first_val, float) and isinstance(val, float):
            if not math.isclose(first_val, val, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"Conflicting {label} between {first_src}={first_val!r} and {src}={val!r}")
        elif val != first_val:
            raise ValueError(f"Conflicting {label} between {first_src}={first_val!r} and {src}={val!r}")
    return first_val


def _infer_factors_from_generation_tables(
    dataset_tbl: dict[str, object],
    scm_tbl: dict[str, object] | None,
    *,
    method: str,
    source_label: str,
) -> tuple[str, str, str]:
    if dataset_tbl.get("event_name") != "S5":
        raise ValueError(f"{source_label}: expected event_name='S5', got {dataset_tbl.get('event_name')!r}")
    if dataset_tbl.get("fs") != 1500:
        raise ValueError(f"{source_label}: expected fs=1500, got {dataset_tbl.get('fs')!r}")
    if dataset_tbl.get("split_strategy") != "range_overlap":
        raise ValueError(f"{source_label}: expected split_strategy='range_overlap', got {dataset_tbl.get('split_strategy')!r}")
    if not math.isclose(finite_float(dataset_tbl.get("half_duration_s"), "half_duration_s"), 800.0, abs_tol=1e-9):
        raise ValueError(f"{source_label}: expected half_duration_s=800.0")
    if not math.isclose(finite_float(dataset_tbl.get("gap_s"), "gap_s"), 15.0, abs_tol=1e-9):
        raise ValueError(f"{source_label}: expected gap_s=15.0")
    if dataset_tbl.get("signal_centering") != "per_window":
        raise ValueError(f"{source_label}: expected signal_centering='per_window'")
    if dataset_tbl.get("fft_window") != "hann":
        raise ValueError(f"{source_label}: expected fft_window='hann'")
    if dataset_tbl.get("supplemental_features", []) != []:
        raise ValueError(f"{source_label}: expected supplemental_features=[]")

    train_side = dataset_tbl.get("train_side")
    if train_side not in DIRECTIONS:
        raise ValueError(f"{source_label}: invalid train_side={train_side!r}")
    direction = str(train_side)

    freq_modes = dataset_tbl.get("frequency_selection_modes")
    freq_cfg = dataset_tbl.get("frequency_selection_config")
    if freq_modes == ["deep", "shallow"]:
        bandwidth = "f22"
    elif freq_modes == ["mel"]:
        if not isinstance(freq_cfg, dict) or freq_cfg.get("mel_num_bins") != 64:
            raise ValueError(f"{source_label}: mel frequency mode requires mel_num_bins=64")
        bandwidth = "f64"
    else:
        raise ValueError(f"{source_label}: unsupported frequency_selection_modes={freq_modes!r}")

    seg_dur = finite_float(dataset_tbl.get("segment_duration_s"), "segment_duration_s")
    seg_step = finite_float(dataset_tbl.get("segment_step_s"), "segment_step_s")
    if method == "RBD":
        if math.isclose(seg_dur, 1.0, abs_tol=1e-9) and math.isclose(seg_step, 1.0, abs_tol=1e-9):
            window = "s1"
        elif math.isclose(seg_dur, 9.0, abs_tol=1e-9) and math.isclose(seg_step, 1.0, abs_tol=1e-9):
            window = "s9"
        else:
            raise ValueError(
                f"{source_label}: unsupported RBD window (segment_duration_s={seg_dur}, segment_step_s={seg_step})"
            )
    else:
        if not isinstance(scm_tbl, dict):
            raise ValueError(f"{source_label}: missing scm configuration table")
        ns = scm_tbl.get("num_snapshots_per_segment")
        ov = scm_tbl.get("snapshot_overlap_count")
        if (
            math.isclose(seg_dur, 1.0, abs_tol=1e-9)
            and math.isclose(seg_step, 1.0, abs_tol=1e-9)
            and ns == 1
            and ov == 0
        ):
            window = "s1"
        elif (
            math.isclose(seg_dur, 1.0, abs_tol=1e-9)
            and math.isclose(seg_step, 0.5, abs_tol=1e-9)
            and ns == 17
            and ov == 15
        ):
            window = "s9"
        else:
            raise ValueError(
                f"{source_label}: unsupported SCM window (dur={seg_dur}, step={seg_step}, ns={ns}, ov={ov})"
            )

    return bandwidth, window, direction


def _check_manifest_and_request(
    run_dir: Path,
    report: dict[str, object],
    request: dict[str, object],
    resolved_cfg_doc: dict[str, object] | None,
    sources: dict[str, dict],
) -> None:
    manifest = read_evidence_json(run_dir / "manifest.json", sources, run_dir)
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid manifest.json in {run_dir.name}")
    if manifest.get("pack") != DEFAULT_PACK:
        raise ValueError(f"Manifest pack must be {DEFAULT_PACK!r} in {run_dir.name}")
    if manifest.get("run_id") != run_dir.name:
        raise ValueError(f"Manifest run_id mismatch in {run_dir.name}")
    for key in ("pack", "run_id", "source_sha256", "config_sha256"):
        if key in report and key in manifest and manifest.get(key) != report.get(key):
            raise ValueError(f"Manifest/report {key} mismatch in {run_dir.name}")
    if "files" in manifest:
        inventory = manifest["files"]
        if not isinstance(inventory, list) or not inventory:
            raise ValueError(f"Empty frozen source inventory in {run_dir.name}")
        seen_paths: set[str] = set()
        for item in inventory:
            if not isinstance(item, dict) or set(item) != {"path", "size", "sha256"}:
                raise ValueError(f"Invalid source inventory record in {run_dir.name}")
            rel = PurePosixPath(str(item["path"]))
            if rel.is_absolute() or ".." in rel.parts or str(rel) in seen_paths:
                raise ValueError(f"Invalid/duplicate source inventory path in {run_dir.name}")
            seen_paths.add(str(rel))
        inv_hash = sha256_bytes(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        if inv_hash != report.get("source_sha256"):
            raise ValueError(f"Frozen source inventory SHA256 mismatch in {run_dir.name}")

    for key in ("pack", "run_id"):
        if key in request and request.get(key) != report.get(key):
            raise ValueError(f"Request/report {key} mismatch in {run_dir.name}")
    if "config" not in request or not isinstance(request["config"], dict):
        raise ValueError(f"Missing request.json config dict in {run_dir.name}")
    cfg_digest = sha256_bytes(json.dumps(request["config"], sort_keys=True).encode("utf-8"))
    if cfg_digest != report.get("config_sha256"):
        raise ValueError(f"Frozen request config_sha256 mismatch in {run_dir.name}")

    if resolved_cfg_doc is not None:
        cfg_candidate = resolved_cfg_doc.get("config", resolved_cfg_doc)
        if isinstance(cfg_candidate, dict) and "training" in cfg_candidate:
            if cfg_candidate.get("training") != request["config"].get("training"):
                raise ValueError(f"resolved_config.json training disagrees with request.json in {run_dir.name}")


def verify_slot(
    slot: dict[str, object],
    roots: list[Path],
    sources: dict[str, dict],
) -> dict[str, object]:
    run_id = str(slot["run_id"])
    method = str(slot["method"])
    model = str(slot["model"])
    bandwidth = str(slot["bandwidth"])
    window = str(slot["window"])
    direction = str(slot["direction"])
    stride = int(slot["stride"])
    seed = int(slot["seed"])
    cohort = str(slot["cohort"])
    cell = str(slot["cell"])

    run_dir = _resolve_run_dir(run_id, roots)

    report_obj = read_evidence_json(run_dir / "report.json", sources, run_dir)
    if not isinstance(report_obj, dict):
        raise ValueError(f"report.json in {run_id} must be a JSON object")
    if report_obj.get("status") != "PASS":
        raise ValueError(f"Run {run_id} report status must be PASS, got {report_obj.get('status')!r}")
    if report_obj.get("pack") != DEFAULT_PACK:
        raise ValueError(f"Run {run_id} pack mismatch: {report_obj.get('pack')!r}")
    if report_obj.get("run_id") != run_id:
        raise ValueError(f"Run {run_id} report.run_id mismatch: {report_obj.get('run_id')!r}")
    if report_obj.get("exit_code") != 0:
        raise ValueError(f"Run {run_id} exit_code must be 0, got {report_obj.get('exit_code')!r}")
    if report_obj.get("not_run") != []:
        raise ValueError(f"Run {run_id} has unexecuted phases: {report_obj.get('not_run')!r}")

    raw_src_sha = _parse_hex64(report_obj.get("source_sha256"), f"{run_id}:report.source_sha256")
    if raw_src_sha is None:
        raise ValueError(f"Run {run_id} missing valid source_sha256 in report.json")
    for pin_field, report_field in (
        ("expected_source_sha256", "source_sha256"),
        ("expected_config_sha256", "config_sha256"),
    ):
        if pin_field in slot and report_obj.get(report_field) != slot[pin_field]:
            raise ValueError(f"Run {run_id} {report_field} differs from ledger pin")

    delivery = read_evidence_json(run_dir / "delivery-verification.json", sources, run_dir)
    if not isinstance(delivery, dict) or delivery.get("status") != "PASS" or delivery.get("run_id") != run_id:
        raise ValueError(f"delivery-verification.json is missing or not PASS in {run_id}")

    request_obj = read_evidence_json(run_dir / "request.json", sources, run_dir)
    if not isinstance(request_obj, dict):
        raise ValueError(f"Invalid request.json in {run_id}")

    resolved_cfg_obj: dict[str, object] | None = None
    if (run_dir / "resolved_config.json").exists():
        loaded_res = read_evidence_json(run_dir / "resolved_config.json", sources, run_dir)
        if not isinstance(loaded_res, dict):
            raise ValueError(f"Invalid resolved_config.json in {run_id}")
        resolved_cfg_obj = loaded_res

    _check_manifest_and_request(run_dir, report_obj, request_obj, resolved_cfg_obj, sources)

    metrics_doc = read_evidence_json(run_dir / "reports/metrics.json", sources, run_dir)
    if not isinstance(metrics_doc, dict) or metrics_doc.get("status") != "PASS":
        raise ValueError(f"reports/metrics.json is not PASS in {run_id}")
    if metrics_doc.get("metrics") != report_obj.get("metrics"):
        raise ValueError(f"reports/metrics.json differs from report.json metrics in {run_id}")

    # Verify generation_config.json & data_identity.json factor mapping
    gen_cfg = read_evidence_json(run_dir / "generation_config.json", sources, run_dir)
    if not isinstance(gen_cfg, dict) or not isinstance(gen_cfg.get("dataset"), dict):
        raise ValueError(f"Invalid generation_config.json in {run_id}")
    gen_bw, gen_win, gen_dir = _infer_factors_from_generation_tables(
        gen_cfg["dataset"],
        gen_cfg.get("scm") if isinstance(gen_cfg.get("scm"), dict) else None,
        method=method,
        source_label=f"{run_id}/generation_config.json",
    )
    if (gen_bw, gen_win, gen_dir) != (bandwidth, window, direction):
        raise ValueError(
            f"Run {run_id} generation_config.json implies {(gen_bw, gen_win, gen_dir)}, "
            f"which contradicts ledger {(bandwidth, window, direction)} (cell={cell})"
        )

    data_id = read_evidence_json(run_dir / "data_identity.json", sources, run_dir)
    if not isinstance(data_id, dict) or data_id.get("pack") != DEFAULT_PACK:
        raise ValueError(f"Invalid data_identity.json in {run_id}")
    di_mkeys = data_id.get("method_cache_keys")
    di_mid = data_id.get("method_identities")
    if not isinstance(di_mkeys, dict) or method not in di_mkeys:
        raise ValueError(f"data_identity.json missing method_cache_keys[{method!r}] in {run_id}")
    if not isinstance(di_mid, dict) or not isinstance(di_mid.get(method), dict):
        raise ValueError(f"data_identity.json missing method_identities[{method!r}] in {run_id}")
    m_identity = di_mid[method]
    di_bw, di_win, di_dir = _infer_factors_from_generation_tables(
        m_identity.get("dataset", {}),
        m_identity.get("scm") if isinstance(m_identity.get("scm"), dict) else None,
        method=method,
        source_label=f"{run_id}/data_identity.json[{method}]",
    )
    if (di_bw, di_win, di_dir) != (bandwidth, window, direction):
        raise ValueError(
            f"Run {run_id} data_identity.json implies {(di_bw, di_win, di_dir)}, "
            f"which contradicts ledger {(bandwidth, window, direction)}"
        )

    # Also verify request.config dataset/scm aligns with factor coordinates
    req_cfg = request_obj["config"]
    if isinstance(req_cfg.get("dataset"), dict):
        req_bw, req_win, req_dir = _infer_factors_from_generation_tables(
            req_cfg["dataset"],
            req_cfg.get("scm") if isinstance(req_cfg.get("scm"), dict) else None,
            method=method,
            source_label=f"{run_id}/request.json",
        )
        if (req_bw, req_win, req_dir) != (bandwidth, window, direction):
            raise ValueError(
                f"Run {run_id} request.json implies {(req_bw, req_win, req_dir)}, "
                f"contradicting ledger {(bandwidth, window, direction)}"
            )

    # Verify dataset_cache & checks
    checks = report_obj.get("checks")
    if not isinstance(checks, list) or not checks or any(not isinstance(c, dict) for c in checks):
        raise ValueError(f"Invalid checks list in {run_id}")
    data_gen_status: str | None = None
    for chk in checks:
        st = chk.get("status")
        cname = chk.get("name")
        if cname == "data_generation":
            data_gen_status = str(st)
        if st not in {"PASS", "SKIP"} or (st == "SKIP" and cname != "data_generation"):
            raise ValueError(f"Unsuccessful check {cname!r}={st!r} in {run_id}")
    for required_phase in ("dataset_contract", f"evaluate_{method}_{model}"):
        if not any(c.get("name") == required_phase and c.get("status") == "PASS" for c in checks):
            raise ValueError(f"Missing PASS phase {required_phase} in {run_id}")
    if data_gen_status not in {"PASS", "SKIP"}:
        raise ValueError(f"Missing or invalid data_generation check status={data_gen_status!r} in {run_id}")

    dc = report_obj.get("dataset_cache")
    if not isinstance(dc, dict):
        raise ValueError(f"report.json missing dataset_cache in {run_id}")
    dc_reused = dc.get("reused")
    dc_gen = dc.get("generated_methods")
    dc_reused_map = dc.get("reused_methods")
    dc_mkeys = dc.get("method_cache_keys")
    if type(dc_reused) is not bool or not isinstance(dc_gen, list) or not isinstance(dc_reused_map, dict):
        raise ValueError(f"Invalid dataset_cache structure in {run_id}")
    if not isinstance(dc_mkeys, dict) or dc_mkeys.get(method) != di_mkeys.get(method):
        raise ValueError(f"dataset_cache.method_cache_keys mismatch vs data_identity.json in {run_id}")
    method_cache_key = _parse_hex64(dc_mkeys.get(method), f"{run_id}:method_cache_keys[{method}]")
    assert method_cache_key is not None

    if dc_reused is not (len(dc_gen) == 0):
        raise ValueError(f"dataset_cache.reused={dc_reused} conflicts with generated_methods={dc_gen} in {run_id}")
    if dc_reused and data_gen_status != "SKIP":
        raise ValueError(f"dataset_cache.reused=True requires data_generation check SKIP in {run_id}, got {data_gen_status!r}")
    if (not dc_reused) and data_gen_status != "PASS":
        raise ValueError(f"dataset_cache.reused=False requires data_generation check PASS in {run_id}, got {data_gen_status!r}")

    method_generated = method in dc_gen
    method_reused = method in dc_reused_map
    if method_generated == method_reused:
        raise ValueError(
            f"Run {run_id} dataset_cache must mark {method} as either generated or reused, got gen={dc_gen}, reused={dc_reused_map}"
        )
    producer_run_id = run_id if method_generated else str(dc_reused_map[method])
    if not producer_run_id:
        raise ValueError(f"Empty producer_run_id for {method} in {run_id}")
    if "expected_dataset_reused" in slot and bool(slot["expected_dataset_reused"]) is not method_reused:
        raise ValueError(
            f"Run {run_id} ({method}) observed dataset reused={method_reused}, "
            f"expected {slot['expected_dataset_reused']}"
        )

    # Verify reports/datasets.json
    datasets_doc = read_evidence_json(run_dir / "reports/datasets.json", sources, run_dir)
    if not isinstance(datasets_doc, dict) or datasets_doc.get("status") != "PASS":
        raise ValueError(f"reports/datasets.json missing PASS status in {run_id}")
    ds_checks = datasets_doc.get("checks", [])
    split_checks = [
        c for c in ds_checks
        if isinstance(c, dict) and str(c.get("name", "")).startswith(f"dataset.splits.{method}.")
    ]
    if len(split_checks) != 1 or split_checks[0].get("status") != "PASS":
        raise ValueError(f"reports/datasets.json missing PASS split check for {method} in {run_id}")
    split_exp_cfg = split_checks[0].get("details", {}).get("expected_config", {})
    candidate_windows = split_exp_cfg.get("candidate_windows")
    if type(candidate_windows) is not int or candidate_windows < 1:
        raise ValueError(f"Invalid candidate_windows={candidate_windows!r} in {run_id}/reports/datasets.json")
    expected_pool = EXPECTED_POOL_WINDOWS[direction]
    expected_test_count = EXPECTED_TEST_WINDOWS[direction]
    if split_exp_cfg.get("expected_train") != expected_pool or split_exp_cfg.get("expected_test") != expected_test_count:
        raise ValueError(
            f"datasets.json train/test pool mismatch in {run_id}: "
            f"{split_exp_cfg.get('expected_train')}/{split_exp_cfg.get('expected_test')} != {expected_pool}/{expected_test_count}"
        )
    file_checks = [
        c for c in ds_checks
        if isinstance(c, dict)
        and str(c.get("name", "")).startswith("dataset.file.")
        and c.get("details", {}).get("method") == method
    ]
    if len(file_checks) != 2 or any(c.get("status") != "PASS" for c in file_checks):
        raise ValueError(f"reports/datasets.json requires 2 PASS file checks for {method} in {run_id}")
    for fc in file_checks:
        fdet = fc["details"]
        lshape = fdet.get("logical_shape")
        exp_n = expected_pool if fdet.get("split") == "train" else expected_test_count
        exp_shape = [exp_n, EXPECTED_FEATURE_DIM[method], EXPECTED_FREQ_BINS[bandwidth], 2]
        if lshape != exp_shape:
            raise ValueError(f"Dataset shape mismatch in {run_id} ({fdet.get('split')}): {lshape} != {exp_shape}")

    # Verify report metrics & prediction CSV
    raw_metrics = report_obj.get("metrics")
    if not isinstance(raw_metrics, list) or not raw_metrics:
        raise ValueError(f"report.json in {run_id} contains no metrics")
    matched_metrics = [
        m for m in raw_metrics if isinstance(m, dict) and m.get("method") == method and m.get("model") == model
    ]
    if len(matched_metrics) != 1:
        raise ValueError(f"Expected 1 metric entry for {method}/{model} in {run_id}, found {len(matched_metrics)}")
    metric_entry = matched_metrics[0]

    samples = metric_entry.get("samples")
    if type(samples) is not int or samples != expected_test_count:
        raise ValueError(f"Test sample count mismatch in {run_id}: {samples!r} != {expected_test_count}")
    indices = metric_entry.get("source_segment_indices")
    if (
        not isinstance(indices, list)
        or len(indices) != samples
        or any(type(idx) is not int or idx < 1 for idx in indices)
        or any(left >= right for left, right in zip(indices, indices[1:]))
    ):
        raise ValueError(f"Invalid source_segment_indices in {run_id}")

    km_values: dict[str, float] = {}
    for key, raw_field in REPORT_METRIC_FIELD_BY_KEY.items():
        km_values[key] = finite_float(
            metric_entry.get(raw_field),
            f"{run_id}:{raw_field}",
            nonnegative=key in NONNEGATIVE_METRIC_KEYS,
        )
    max_error_km = finite_float(metric_entry.get("max_error_km"), f"{run_id}:max_error_km", nonnegative=True)
    mape_pct = finite_float(metric_entry.get("mape_pct"), f"{run_id}:mape_pct", nonnegative=True)

    model_dir = run_dir / "project/outputs/networks_results" / method / model
    pred_csv = _required_single_glob(model_dir / "test_outputs", "*_predictions_*.csv", f"{run_id} prediction CSV")
    pred_rows = parse_prediction_bytes(read_evidence_bytes(pred_csv, sources, run_dir), source=pred_csv)
    recomputed = compute_prediction_metrics(pred_rows)
    if recomputed["samples"] != samples or recomputed["source_segment_indices"] != indices:
        raise ValueError(f"Prediction CSV indices/samples differ from report.json in {run_id}")
    for raw_field in ("mae_km", "rmse_km", "bias_km", "debiased_rmse_km", "p95_abs_km", "max_error_km"):
        if not math.isclose(
            finite_float(metric_entry[raw_field], raw_field),
            recomputed[raw_field],
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(f"Recomputed {raw_field} from prediction CSV differs from report in {run_id}")

    # Verify global & Near/Mid/Far orthogonal decomposition RMSE^2 = Debiased_RMSE^2 + Bias^2
    if not math.isclose(
        km_values["rmse"] ** 2,
        km_values["debiased_rmse"] ** 2 + km_values["bias"] ** 2,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError(f"Global RMSE^2 != Debiased_RMSE^2 + Bias^2 in {run_id}")

    zone_metrics = compute_zone_metrics(pred_rows)
    for zprefix in ("near", "mid", "far"):
        z_rmse = float(zone_metrics[f"{zprefix}_rmse_km"])
        z_deb = float(zone_metrics[f"{zprefix}_debiased_rmse_km"])
        z_bias = float(zone_metrics[f"{zprefix}_bias_km"])
        if not math.isclose(z_rmse * z_rmse, z_deb * z_deb + z_bias * z_bias, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"Zone {zprefix} RMSE^2 != Debiased_RMSE^2 + Bias^2 in {run_id}")

    # Verify neural training summary, history, command, flags, and parameter count
    req_val = req_cfg.get("validation") if isinstance(req_cfg.get("validation"), dict) else None
    req_train = req_cfg.get("training") if isinstance(req_cfg.get("training"), dict) else None
    if req_val is None or req_train is None:
        raise ValueError(f"request.json missing validation or training table in {run_id}")
    if not str(req_val.get("device", "")).startswith("cuda"):
        raise ValueError(f"Run {run_id} violates CUDA contract: device={req_val.get('device')!r}")

    summary_path = _required_single_glob(model_dir / "train_outputs", "*_summary_*.json", f"{run_id} training summary")
    training_summary = read_evidence_json(summary_path, sources, run_dir)
    if not isinstance(training_summary, dict):
        raise ValueError(f"Invalid neural training summary in {run_id}")
    if training_summary.get("method") != method or training_summary.get("model_name") != model:
        raise ValueError(f"Neural summary method/model mismatch in {run_id}")

    hist_path = _required_single_glob(model_dir / "train_outputs", "*_history_*.json", f"{run_id} training history")
    hist = read_evidence_json(hist_path, sources, run_dir)
    if not isinstance(hist, list) or len(hist) != CANONICAL_EPOCHS:
        raise ValueError(f"Training history length != {CANONICAL_EPOCHS} in {run_id}")

    cmd_path = run_dir / f"logs/train_{method}_{model}.command.json"
    cmd_doc = read_evidence_json(cmd_path, sources, run_dir)
    if not isinstance(cmd_doc, dict) or not isinstance(cmd_doc.get("argv"), list):
        raise ValueError(f"Missing or invalid command.json in {run_id}")
    cmd_argv = [str(x) for x in cmd_doc["argv"]]

    epochs = metric_entry.get("epochs")
    if type(epochs) is not int or epochs != CANONICAL_EPOCHS:
        raise ValueError(f"Run {run_id} requires epochs={CANONICAL_EPOCHS}, got {epochs!r}")
    start_ep = training_summary.get("start_epoch")
    end_ep = training_summary.get("end_epoch")
    if type(start_ep) is not int or type(end_ep) is not int or start_ep < 1 or (end_ep - start_ep + 1) != CANONICAL_EPOCHS:
        raise ValueError(f"Run {run_id} summary epoch span invalid: start={start_ep!r}, end={end_ep!r}")
    if req_train.get("epochs") != CANONICAL_EPOCHS:
        raise ValueError(f"request.training.epochs != {CANONICAL_EPOCHS} in {run_id}")
    cmd_ep = _parse_cli_option_int(cmd_argv, "--epochs")
    if cmd_ep is not None and cmd_ep != CANONICAL_EPOCHS:
        raise ValueError(f"CLI --epochs={cmd_ep} != {CANONICAL_EPOCHS} in {run_id}")

    obs_seed = _consensus_value(
        [
            ("summary.seed", training_summary.get("seed")),
            ("request.validation.seed", req_val.get("seed")),
            ("command.seed", _parse_cli_option_int(cmd_argv, "--seed")),
            ("report.metric.seed", metric_entry.get("seed")),
        ],
        f"{run_id} seed",
        required=True,
    )
    if obs_seed != seed:
        raise ValueError(f"Run {run_id} seed={obs_seed!r} != ledger seed={seed}")

    obs_bs = _consensus_value(
        [
            ("summary.batch_size", training_summary.get("batch_size")),
            ("request.training.batch_size", req_train.get("batch_size")),
            ("command.batch_size", _parse_cli_option_int(cmd_argv, "--batch-size")),
            ("report.metric.batch_size", metric_entry.get("batch_size")),
        ],
        f"{run_id} batch_size",
        required=True,
    )
    if obs_bs != CANONICAL_BATCH_SIZE:
        raise ValueError(f"Run {run_id} requires batch_size={CANONICAL_BATCH_SIZE}, got {obs_bs!r}")

    obs_split = _consensus_value(
        [
            ("summary.val_split_mode", training_summary.get("val_split_mode")),
            ("request.training.val_split_mode", req_train.get("val_split_mode")),
            ("command.val_split_mode", _parse_cli_option_str(cmd_argv, "--val-split-mode")),
        ],
        f"{run_id} val_split_mode",
        required=True,
    )
    if obs_split != "periodic_blocked":
        raise ValueError(f"Run {run_id} requires val_split_mode='periodic_blocked', got {obs_split!r}")

    obs_gap = _consensus_value(
        [
            ("summary.val_gap_s", training_summary.get("val_gap_s")),
            ("request.training.val_gap_s", req_train.get("val_gap_s")),
            ("command.val_gap_s", _parse_cli_option_float(cmd_argv, "--val-gap-s")),
        ],
        f"{run_id} val_gap_s",
        required=True,
    )
    expected_gap = EXPECTED_VAL_GAP_S[window]
    if not math.isclose(float(obs_gap), expected_gap, abs_tol=1e-9):
        raise ValueError(f"Run {run_id} ({window}) requires val_gap_s={expected_gap}, got {obs_gap!r}")

    cmd_stride = _parse_cli_option_int(cmd_argv, "--train-subsample-stride") or 1
    obs_stride = _consensus_value(
        [
            ("summary.train_subsample_stride", training_summary.get("train_subsample_stride")),
            ("request.training.train_subsample_stride", int(req_train.get("train_subsample_stride", 1))),
            ("command.train_subsample_stride", cmd_stride),
        ],
        f"{run_id} train_subsample_stride",
        required=True,
    )
    if obs_stride != stride:
        raise ValueError(f"Run {run_id} stride={obs_stride!r} != ledger stride={stride}")

    # Verify all four bproto_* switches are True
    model_cfg = training_summary.get("model_config")
    if not isinstance(model_cfg, dict):
        raise ValueError(f"Run {run_id} summary missing model_config")
    bproto_switches = (
        ("use_radial_clean", "bproto_radial_clean", "--no-bproto-radial-clean"),
        ("use_striation_product", "bproto_striation_product", "--no-bproto-striation-product"),
        ("use_hybrid_ld_readout", "bproto_hybrid_ld_readout", "--no-bproto-hybrid-ld-readout"),
        ("use_batch_renorm", "bproto_batch_renorm", "--no-bproto-batch-renorm"),
    )
    for mc_key, tr_key, cli_no_flag in bproto_switches:
        mc_val = model_cfg.get(mc_key)
        tr_val = req_train.get(tr_key)
        cmd_val = cli_no_flag not in cmd_argv
        if mc_val is not True or tr_val is not True or not cmd_val:
            raise ValueError(
                f"Run {run_id} requires Full complex_BridgeProtoNet with {tr_key}=True: "
                f"summary={mc_val!r}, request={tr_val!r}, cli_enabled={cmd_val!r}"
            )

    param_count = training_summary.get("parameter_count")
    expected_pc = EXPECTED_PARAMETER_COUNTS[method]
    if type(param_count) is not int or param_count != expected_pc:
        raise ValueError(
            f"Run {run_id} ({method}) parameter_count={param_count!r} != expected {expected_pc}"
        )

    expected_train = subsampled_endpoint_count(BASE_TRAIN_WINDOWS[(window, direction)], stride)
    expected_val = EXPECTED_VAL_WINDOWS[(window, direction)]
    expected_steps = effective_steps_per_epoch(expected_train, CANONICAL_BATCH_SIZE)

    actual_train = training_summary.get("train_sample_count")
    actual_val = training_summary.get("val_sample_count")
    if type(actual_train) is not int or actual_train != expected_train:
        raise ValueError(
            f"Run {run_id} ({window}/{direction}/s={stride}) train_sample_count={actual_train!r} != {expected_train}"
        )
    if type(actual_val) is not int or actual_val != expected_val:
        raise ValueError(
            f"Run {run_id} ({window}/{direction}) val_sample_count={actual_val!r} != {expected_val}"
        )

    t_idx = training_summary.get("train_indices")
    v_idx = training_summary.get("val_indices")
    if not isinstance(t_idx, list) or len(t_idx) != actual_train or any(type(x) is not int for x in t_idx):
        raise ValueError(f"Invalid train_indices in {run_id}")
    if not isinstance(v_idx, list) or len(v_idx) != actual_val or any(type(x) is not int for x in v_idx):
        raise ValueError(f"Invalid val_indices in {run_id}")

    abs_bias_km = abs(km_values["bias"])
    bias_energy_share = (km_values["bias"] ** 2) / max(km_values["rmse"] ** 2, 1e-12)
    prediction_triplets = [(r.source_index, r.time_s, r.true_km) for r in pred_rows]
    indices_sha256 = sha256_bytes(json.dumps(indices, separators=(",", ":")).encode("utf-8"))

    record: dict[str, object] = {
        "cohort": cohort,
        "topic": slot["topic"],
        "cell": cell,
        "quadrant": slot["quadrant"],
        "bandwidth": bandwidth,
        "window": window,
        "direction": direction,
        "method": method,
        "stride": stride,
        "nominal_ratio": STRIDE_RATIO_LABELS[stride],
        "seed": seed,
        "network": CANONICAL_NETWORK,
        "model": model,
        "batch_size": CANONICAL_BATCH_SIZE,
        "epochs": CANONICAL_EPOCHS,
        "parameter_count": param_count,
        "run_id": run_id,
        "status": "PASS",
        "candidate_windows": candidate_windows,
        "train_samples": actual_train,
        "val_samples": actual_val,
        "test_samples": samples,
        "steps_per_epoch": expected_steps,
        "near_samples": zone_metrics["near_samples"],
        "mid_samples": zone_metrics["mid_samples"],
        "far_samples": zone_metrics["far_samples"],
        "mae_km": km_values["mae"],
        "rmse_km": km_values["rmse"],
        "debiased_rmse_km": km_values["debiased_rmse"],
        "bias_km": km_values["bias"],
        "abs_bias_km": abs_bias_km,
        "bias_energy_share": bias_energy_share,
        "p95_abs_km": km_values["p95_abs"],
        "max_error_km": max_error_km,
        "mape_pct": mape_pct,
        "source_sha256": raw_src_sha,
        "config_sha256": report_obj.get("config_sha256"),
        "test_indices_sha256": indices_sha256,
        "dataset_cache_reused": dc_reused,
        "method_cache_key": method_cache_key,
        "method_generated": method_generated,
        "method_reused": method_reused,
        "producer_run_id": producer_run_id,
        "data_generation_status": data_gen_status,
        "_train_indices": list(t_idx),
        "_val_indices": list(v_idx),
        "_source_segment_indices": indices,
        "_prediction_triplets": prediction_triplets,
    }
    for zprefix in ("near", "mid", "far"):
        for zfield in ("mae_km", "rmse_km", "debiased_rmse_km", "bias_km", "abs_bias_km", "bias_energy_share"):
            record[f"{zprefix}_{zfield}"] = float(zone_metrics[f"{zprefix}_{zfield}"])
    for mkey in METRIC_KEYS:
        record[f"{mkey}_m"] = float(record[f"{mkey}_km"]) * 1000.0
    record["max_error_m"] = max_error_km * 1000.0
    record["bias_sq_m2"] = float(record["bias_m"]) ** 2
    return record


# ---------------------------------------------------------------------------
# Cross-slot consistency, Source SHA256 & Cache Audit
# ---------------------------------------------------------------------------


def verify_cross_slot_consistency(verified_slots: list[dict[str, object]]) -> dict[str, object]:
    # 1. Direction-level test window & range-zone parity (time_s, true_km, near/mid/far counts)
    by_dir: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_dir_win: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    by_win_dir_stride: dict[tuple[str, str, int], list[dict[str, object]]] = defaultdict(list)

    for row in verified_slots:
        by_dir[str(row["direction"])].append(row)
        by_dir_win[(str(row["direction"]), str(row["window"]))].append(row)
        by_win_dir_stride[(str(row["window"]), str(row["direction"]), int(row["stride"]))].append(row)

    direction_test_identities: dict[str, dict[str, object]] = {}
    for direction, rows in sorted(by_dir.items()):
        anchor = rows[0]
        a_trips = anchor["_prediction_triplets"]
        a_zones = (anchor["near_samples"], anchor["mid_samples"], anchor["far_samples"])
        for other in rows[1:]:
            o_trips = other["_prediction_triplets"]
            if len(a_trips) != len(o_trips) or any(
                abs(a[1] - b[1]) > TIME_TOLERANCE or abs(a[2] - b[2]) > TIME_TOLERANCE
                for a, b in zip(a_trips, o_trips)
            ):
                raise ValueError(
                    f"Test window timestamps/true_range_km differ for direction={direction}: "
                    f"{anchor['run_id']} vs {other['run_id']}"
                )
            o_zones = (other["near_samples"], other["mid_samples"], other["far_samples"])
            if o_zones != a_zones:
                raise ValueError(
                    f"Range-zone sample counts differ for direction={direction}: {a_zones} vs {o_zones}"
                )
        direction_test_identities[direction] = {
            "direction": direction,
            "slot_count": len(rows),
            "test_samples": anchor["test_samples"],
            "near_samples": anchor["near_samples"],
            "mid_samples": anchor["mid_samples"],
            "far_samples": anchor["far_samples"],
        }

    for (direction, window), rows in sorted(by_dir_win.items()):
        anchor = rows[0]
        a_idx = anchor["_source_segment_indices"]
        for other in rows[1:]:
            if other["_source_segment_indices"] != a_idx:
                raise ValueError(
                    f"source_segment_indices mismatch for ({direction}, {window}): "
                    f"{anchor['run_id']} vs {other['run_id']}"
                )

    sample_budget_schedule: list[dict[str, object]] = []
    for (window, direction, stride), rows in sorted(by_win_dir_stride.items()):
        anchor = rows[0]
        for other in rows[1:]:
            if other["_train_indices"] != anchor["_train_indices"]:
                raise ValueError(
                    f"train_indices differ within ({window}, {direction}, stride={stride}): "
                    f"{anchor['run_id']} vs {other['run_id']}"
                )
            if other["_val_indices"] != anchor["_val_indices"]:
                raise ValueError(
                    f"val_indices differ within ({window}, {direction}, stride={stride}): "
                    f"{anchor['run_id']} vs {other['run_id']}"
                )
        sample_budget_schedule.append(
            {
                "window": window,
                "direction": direction,
                "stride": stride,
                "nominal_ratio": STRIDE_RATIO_LABELS[stride],
                "candidate_windows_observed": sorted({int(r["candidate_windows"]) for r in rows}),
                "train_samples": anchor["train_samples"],
                "val_samples": anchor["val_samples"],
                "test_samples": anchor["test_samples"],
                "steps_per_epoch": anchor["steps_per_epoch"],
                "slot_count": len(rows),
            }
        )

    return {
        "direction_test_identities": direction_test_identities,
        "sample_budget_schedule": sample_budget_schedule,
    }


def audit_source_sha_and_cache(
    verified_slots: list[dict[str, object]],
    *,
    expected_t06_sha: str | None,
    expected_t07_sha: str | None,
    strict_source_sha: bool,
    strict_cache_audit: bool,
    allow_partial: bool,
) -> tuple[dict[str, object], dict[str, object], list[dict[str, object]]]:
    t06_slots = [r for r in verified_slots if r["cohort"] == "topic06_main_bs16"]
    t07_slots = [r for r in verified_slots if r["cohort"] == "topic07_completion"]

    t06_by_sha: dict[str, list[str]] = defaultdict(list)
    for r in t06_slots:
        t06_by_sha[str(r["source_sha256"])].append(str(r["run_id"]))
    t07_by_sha: dict[str, list[str]] = defaultdict(list)
    for r in t07_slots:
        t07_by_sha[str(r["source_sha256"])].append(str(r["run_id"]))

    unique_t06_shas = sorted(t06_by_sha)
    unique_t07_shas = sorted(t07_by_sha)

    if expected_t06_sha is not None:
        if not t06_slots and not allow_partial:
            raise ValueError("topic06_source_sha256 specified but no Topic 06 slots found")
        if t06_slots and unique_t06_shas != [expected_t06_sha]:
            raise ValueError(
                f"Topic 06 source_sha256 mismatch: observed {unique_t06_shas}, expected {expected_t06_sha}"
            )

    if expected_t07_sha is not None:
        if not t07_slots and not allow_partial:
            raise ValueError("topic07_source_sha256 specified but no Topic 07 slots found")
        if t07_slots and unique_t07_shas != [expected_t07_sha]:
            raise ValueError(
                f"Topic 07 source_sha256 mismatch: observed {unique_t07_shas}, expected {expected_t07_sha}"
            )

    if strict_source_sha:
        if not allow_partial:
            if len(t06_slots) != EXPECTED_TOPIC06_SLOTS:
                raise ValueError(f"--strict-source-sha requires {EXPECTED_TOPIC06_SLOTS} Topic 06 slots")
            if len(t07_slots) != EXPECTED_TOPIC07_SLOTS:
                raise ValueError(f"--strict-source-sha requires {EXPECTED_TOPIC07_SLOTS} Topic 07 slots")
        if t06_slots and len(unique_t06_shas) != 1:
            raise ValueError(
                f"Topic 06 single source_sha256 gate violated: observed {len(unique_t06_shas)} distinct digests: {unique_t06_shas}"
            )
        if t07_slots and len(unique_t07_shas) != 1:
            raise ValueError(
                f"Topic 07 single source_sha256 gate violated: observed {len(unique_t07_shas)} distinct digests: {unique_t07_shas}"
            )

    source_audit = {
        "strict_source_sha": strict_source_sha,
        "topic06_slot_count": len(t06_slots),
        "topic06_expected_source_sha256": expected_t06_sha,
        "topic06_unique_source_sha256s": unique_t06_shas,
        "topic06_observed_source_sha256": unique_t06_shas[0] if len(unique_t06_shas) == 1 else None,
        "topic06_single_source_verified": len(t06_slots) > 0 and len(unique_t06_shas) == 1,
        "topic07_slot_count": len(t07_slots),
        "topic07_expected_source_sha256": expected_t07_sha,
        "topic07_unique_source_sha256s": unique_t07_shas,
        "topic07_observed_source_sha256": unique_t07_shas[0] if len(unique_t07_shas) == 1 else None,
        "topic07_single_source_verified": len(t07_slots) > 0 and len(unique_t07_shas) == 1,
    }

    # Dataset cache audit across cells and (method, method_cache_key)
    cell_cache_groups: dict[tuple[str, str, str, str, str, str], list[dict[str, object]]] = defaultdict(list)
    by_mkey: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in verified_slots:
        gkey = (
            str(r["cohort"]),
            str(r["cell"]),
            str(r["bandwidth"]),
            str(r["window"]),
            str(r["direction"]),
            str(r["method"]),
        )
        cell_cache_groups[gkey].append(r)
        by_mkey[(str(r["method"]), str(r["method_cache_key"]))].add(str(r["cell"]))

    for (mth, mkey), cells_set in by_mkey.items():
        if len(cells_set) > 1:
            raise ValueError(
                f"Distinct dataset cells share identical (method={mth}, method_cache_key={mkey}): {sorted(cells_set)}"
            )

    cache_rows: list[dict[str, object]] = []
    for (cohort, cell, bw, win, dr, mth), rows in sorted(cell_cache_groups.items()):
        keys = sorted({str(r["method_cache_key"]) for r in rows})
        if len(keys) != 1:
            raise ValueError(f"Dataset cell {cell} ({cohort}) has multiple method_cache_keys: {keys}")
        gen_runs = sorted({str(r["run_id"]) for r in rows if r["method_generated"]})
        reused_runs = sorted({str(r["run_id"]) for r in rows if r["method_reused"]})
        producers = sorted({str(r["producer_run_id"]) for r in rows})
        run_reused_false = sum(1 for r in rows if not r["dataset_cache_reused"])
        run_reused_true = sum(1 for r in rows if r["dataset_cache_reused"])
        cache_rows.append(
            {
                "cohort": cohort,
                "cell": cell,
                "bandwidth": bw,
                "window": win,
                "direction": dr,
                "method": mth,
                "method_cache_key": keys[0],
                "slot_count": len(rows),
                "method_generated_count": sum(1 for r in rows if r["method_generated"]),
                "method_reused_count": sum(1 for r in rows if r["method_reused"]),
                "run_reused_false_count": run_reused_false,
                "run_reused_true_count": run_reused_true,
                "generator_run_ids": gen_runs,
                "reused_run_ids": reused_runs,
                "producer_run_ids": producers,
                "candidate_windows": sorted({int(r["candidate_windows"]) for r in rows}),
            }
        )

    t07_cache_rows = [cr for cr in cache_rows if cr["cohort"] == "topic07_completion"]
    t07_gen_events = sum(int(cr["method_generated_count"]) for cr in t07_cache_rows)
    t07_gen_rbd = sum(int(cr["method_generated_count"]) for cr in t07_cache_rows if cr["method"] == "RBD")
    t07_gen_scm = sum(int(cr["method_generated_count"]) for cr in t07_cache_rows if cr["method"] == "SCM")
    t07_reused_events = sum(int(cr["method_reused_count"]) for cr in t07_cache_rows)
    t07_unique_datasets = len(t07_cache_rows)

    if strict_cache_audit:
        if len(t07_slots) != EXPECTED_TOPIC07_SLOTS:
            raise ValueError(
                f"--strict-cache-audit requires all {EXPECTED_TOPIC07_SLOTS} Topic 07 slots, got {len(t07_slots)}"
            )
        if t07_unique_datasets != EXPECTED_TOPIC07_GENERATED_DATASETS:
            raise ValueError(
                f"--strict-cache-audit expected {EXPECTED_TOPIC07_GENERATED_DATASETS} unique Topic 07 datasets, "
                f"observed {t07_unique_datasets}"
            )
        if (
            t07_gen_events != EXPECTED_TOPIC07_GENERATED_DATASETS
            or t07_gen_rbd != EXPECTED_TOPIC07_GENERATED_RBD
            or t07_gen_scm != EXPECTED_TOPIC07_GENERATED_SCM
            or t07_reused_events != EXPECTED_TOPIC07_REUSED_SLOTS
        ):
            raise ValueError(
                f"--strict-cache-audit failed: expected {EXPECTED_TOPIC07_GENERATED_DATASETS} generated "
                f"({EXPECTED_TOPIC07_GENERATED_RBD} RBD + {EXPECTED_TOPIC07_GENERATED_SCM} SCM) and "
                f"{EXPECTED_TOPIC07_REUSED_SLOTS} reused across {EXPECTED_TOPIC07_SLOTS} Topic 07 slots, "
                f"observed generated={t07_gen_events} ({t07_gen_rbd} RBD + {t07_gen_scm} SCM), "
                f"reused={t07_reused_events}"
            )
        t07_run_id_set = {str(r["run_id"]) for r in t07_slots}
        for cr in t07_cache_rows:
            if cr["method_generated_count"] != 1 or cr["method_reused_count"] != 11:
                raise ValueError(
                    f"--strict-cache-audit failed for cell {cr['cell']}: expected 1 generated + 11 reused, "
                    f"got {cr['method_generated_count']} generated + {cr['method_reused_count']} reused"
                )
            gen_rid = cr["generator_run_ids"][0]
            if any(p != gen_rid for p in cr["producer_run_ids"] if p in t07_run_id_set):
                raise ValueError(
                    f"--strict-cache-audit producer mismatch in cell {cr['cell']}: "
                    f"producers={cr['producer_run_ids']} vs generator={gen_rid}"
                )

    cache_audit = {
        "strict_cache_audit": strict_cache_audit,
        "total_unique_datasets": len(cache_rows),
        "topic06_unique_datasets": sum(1 for cr in cache_rows if cr["cohort"] == "topic06_main_bs16"),
        "topic07_unique_datasets": t07_unique_datasets,
        "topic07_method_generated_events": t07_gen_events,
        "topic07_method_generated_rbd": t07_gen_rbd,
        "topic07_method_generated_scm": t07_gen_scm,
        "topic07_method_reused_events": t07_reused_events,
        "topic07_run_reused_false_slots": sum(int(cr["run_reused_false_count"]) for cr in t07_cache_rows),
        "topic07_run_reused_true_slots": sum(int(cr["run_reused_true_count"]) for cr in t07_cache_rows),
        "cells": cache_rows,
    }
    return source_audit, cache_audit, cache_rows


# ---------------------------------------------------------------------------
# 64-Cell Summary & Marginals & Zone Decomposition
# ---------------------------------------------------------------------------


def _aggregate_slot_group(rows: list[dict[str, object]]) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, object]]]:
    metrics_bundle: dict[str, dict[str, object]] = {}
    for mkey in METRIC_KEYS:
        vals_km = [float(r[f"{mkey}_km"]) for r in rows]
        metrics_bundle[mkey] = describe_km_and_m(vals_km)
    metrics_bundle["max_error"] = describe_km_and_m([float(r["max_error_km"]) for r in rows])

    ratios_bundle: dict[str, dict[str, object]] = {}
    for rkey in RATIO_METRIC_KEYS:
        ratios_bundle[rkey] = describe_ratio([float(r[rkey]) for r in rows])
    return metrics_bundle, ratios_bundle


def build_cell_summary(verified_slots: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, str, int], list[dict[str, object]]] = defaultdict(list)
    for r in verified_slots:
        grouped[
            (str(r["bandwidth"]), str(r["window"]), str(r["direction"]), str(r["method"]), int(r["stride"]))
        ].append(r)

    cells: list[dict[str, object]] = []
    for key in sorted(grouped):
        bw, win, dr, mth, st = key
        rows = sorted(grouped[key], key=lambda x: int(x["seed"]))
        metrics_b, ratios_b = _aggregate_slot_group(rows)
        first = rows[0]
        cells.append(
            {
                "cohort": first["cohort"],
                "cell": first["cell"],
                "quadrant": first["quadrant"],
                "bandwidth": bw,
                "window": win,
                "direction": dr,
                "method": mth,
                "stride": st,
                "nominal_ratio": STRIDE_RATIO_LABELS[st],
                "n": len(rows),
                "seeds": [int(r["seed"]) for r in rows],
                "run_ids": [str(r["run_id"]) for r in rows],
                "parameter_count": first["parameter_count"],
                "candidate_windows": first["candidate_windows"],
                "train_samples": first["train_samples"],
                "val_samples": first["val_samples"],
                "test_samples": first["test_samples"],
                "steps_per_epoch": first["steps_per_epoch"],
                "near_samples": first["near_samples"],
                "mid_samples": first["mid_samples"],
                "far_samples": first["far_samples"],
                "metrics": metrics_b,
                "ratios": ratios_b,
            }
        )
    return cells


def build_marginal_summary(verified_slots: list[dict[str, object]]) -> list[dict[str, object]]:
    """Compute single-factor marginal means, (method x window x bandwidth) 8-stratum, and (method x stride)."""
    specs: list[tuple[str, str, tuple[str, ...]]] = [
        ("factor_bandwidth", "bandwidth", ("bandwidth",)),
        ("factor_window", "window", ("window",)),
        ("factor_direction", "direction", ("direction",)),
        ("factor_method", "method", ("method",)),
        ("factor_stride", "stride", ("stride",)),
        ("stratum_method_window_bandwidth", "method x window x bandwidth", ("method", "window", "bandwidth")),
        ("stratum_method_stride", "method x stride", ("method", "stride")),
        ("stratum_window_bandwidth", "window x bandwidth", ("window", "bandwidth")),
    ]
    rows_out: list[dict[str, object]] = []
    for group_type, factor_label, keys in specs:
        buckets: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
        for r in verified_slots:
            buckets[tuple(r[k] for k in keys)].append(r)
        for vals_key in sorted(buckets):
            rows = buckets[vals_key]
            metrics_b, ratios_b = _aggregate_slot_group(rows)
            level_label = " | ".join(f"{k}={v}" for k, v in zip(keys, vals_key))
            rows_out.append(
                {
                    "group_type": group_type,
                    "factor_label": factor_label,
                    "level_label": level_label,
                    "bandwidth": vals_key[keys.index("bandwidth")] if "bandwidth" in keys else "ALL",
                    "window": vals_key[keys.index("window")] if "window" in keys else "ALL",
                    "direction": vals_key[keys.index("direction")] if "direction" in keys else "ALL",
                    "method": vals_key[keys.index("method")] if "method" in keys else "ALL",
                    "stride": vals_key[keys.index("stride")] if "stride" in keys else "ALL",
                    "n": len(rows),
                    "metrics": metrics_b,
                    "ratios": ratios_b,
                }
            )
    return rows_out


# ---------------------------------------------------------------------------
# Balanced 5-Way Fixed-Effects Factorial ANOVA
# ---------------------------------------------------------------------------


def _compute_single_response_anova(
    slot_map: dict[tuple[str, str, str, str, int, int], dict[str, object]],
    response_key: str,
) -> dict[str, object]:
    """Exact orthogonal 5-way ANOVA via subset Mobius inversion on balanced 2x2x2x2x4x3 grid."""
    observations: list[tuple[tuple[int, int, int, int, int], int, float]] = []
    level_index = [
        {val: i for i, val in enumerate(levels)} for _, _, levels in ANOVA_FACTORS
    ]
    for bw, win, dr, mth, st in itertools.product(BANDWIDTHS, WINDOWS, DIRECTIONS, METHODS_CANONICAL, STRIDES):
        f_idx = (
            level_index[0][bw],
            level_index[1][win],
            level_index[2][dr],
            level_index[3][mth],
            level_index[4][st],
        )
        for sd in SEEDS:
            val = float(slot_map[(bw, win, dr, mth, st, sd)][response_key])
            observations.append((f_idx, sd, val))

    n_total = len(observations)
    assert n_total == EXPECTED_TOTAL_SLOTS
    grand_mean = math.fsum(val for _, _, val in observations) / n_total
    ss_total = math.fsum((val - grand_mean) ** 2 for _, _, val in observations)
    df_total = n_total - 1

    # Within-cell pure seed residual (df = 64 * 2 = 128)
    cell_obs: dict[tuple[int, int, int, int, int], list[float]] = defaultdict(list)
    for f_idx, _, val in observations:
        cell_obs[f_idx].append(val)
    ss_error = 0.0
    for vals in cell_obs.values():
        c_mean = math.fsum(vals) / len(vals)
        ss_error += math.fsum((v - c_mean) ** 2 for v in vals)
    df_error = len(cell_obs) * (len(SEEDS) - 1)
    ms_error = ss_error / df_error

    # Centered marginal sums of squares C[mask] for every nonempty subset bitmask 1..31
    centered_ss: dict[int, float] = {}
    for mask in range(1, 32):
        active = [bit for bit in range(5) if (mask >> bit) & 1]
        group_size = n_total
        for bit in active:
            group_size //= len(ANOVA_FACTORS[bit][2])
        group_dev_sums: dict[tuple[int, ...], list[float]] = defaultdict(list)
        for f_idx, _, val in observations:
            key = tuple(f_idx[bit] for bit in active)
            group_dev_sums[key].append(val - grand_mean)
        centered_ss[mask] = math.fsum(
            (math.fsum(devs) ** 2) / group_size for devs in group_dev_sums.values()
        )

    # Mobius inversion over Boolean lattice of subsets
    terms: list[dict[str, object]] = []
    ss_by_mask: dict[int, float] = {}
    df_by_mask: dict[int, int] = {}
    for mask in range(1, 32):
        active = [bit for bit in range(5) if (mask >> bit) & 1]
        order = len(active)
        ss_val = 0.0
        for sub in range(1, 32):
            if (sub & mask) == sub:
                sub_order = bin(sub).count("1")
                sign = 1.0 if (order - sub_order) % 2 == 0 else -1.0
                ss_val += sign * centered_ss[sub]
        tol = 1e-9 * max(1.0, ss_total)
        if ss_val < -tol:
            raise ValueError(f"ANOVA numerical instability for {response_key} mask={mask}: ss={ss_val}")
        ss_val = max(0.0, ss_val)
        df_eff = 1
        for bit in active:
            df_eff *= len(ANOVA_FACTORS[bit][2]) - 1
        ss_by_mask[mask] = ss_val
        df_by_mask[mask] = df_eff

        ms_eff = ss_val / df_eff
        f_stat = (ms_eff / ms_error) if ms_error > 0.0 else None
        p_val = f_test_p_value(f_stat, df_eff, df_error) if f_stat is not None else None
        partial_eta2 = (ss_val / (ss_val + ss_error)) if (ss_val + ss_error) > 0.0 else 0.0
        var_share_pct = (100.0 * ss_val / ss_total) if ss_total > 0.0 else 0.0

        row_kind = (
            "main"
            if order == 1
            else f"interaction_{order}way"
        )
        term_name = "*".join(ANOVA_FACTORS[bit][1] for bit in active)
        term_code = "*".join(ANOVA_FACTORS[bit][0] for bit in active)
        label = " x ".join(ANOVA_FACTOR_TITLES[ANOVA_FACTORS[bit][1]] for bit in active)
        terms.append(
            {
                "response": response_key,
                "row_kind": row_kind,
                "order": order,
                "mask": mask,
                "term_code": term_code,
                "term": term_name,
                "label": label,
                "df": df_eff,
                "ss": ss_val,
                "ms": ms_eff,
                "f_stat": f_stat,
                "p_value": p_val,
                "partial_eta2": partial_eta2,
                "variance_share_pct": var_share_pct,
            }
        )

    terms.sort(key=lambda r: (int(r["order"]), int(r["mask"])))

    ss_model = math.fsum(ss_by_mask.values())
    df_model = sum(df_by_mask.values())
    assert df_model == 63
    orth_error = abs((ss_model + ss_error) - ss_total)
    if orth_error > 1e-8 * max(1.0, ss_total):
        raise ValueError(
            f"ANOVA orthogonality check failed for {response_key}: "
            f"sum(SS)={ss_model + ss_error}, SS_total={ss_total}, diff={orth_error}"
        )

    # Pooled higher-order 4-way + 5-way summary (df = 13 + 3 = 16)
    ho_masks = [m for m in range(1, 32) if bin(m).count("1") >= 4]
    ss_ho = math.fsum(ss_by_mask[m] for m in ho_masks)
    df_ho = sum(df_by_mask[m] for m in ho_masks)
    assert df_ho == 16
    ms_ho = ss_ho / df_ho
    f_ho = (ms_ho / ms_error) if ms_error > 0.0 else None
    p_ho = f_test_p_value(f_ho, df_ho, df_error) if f_ho is not None else None
    eta2_ho = (ss_ho / (ss_ho + ss_error)) if (ss_ho + ss_error) > 0.0 else 0.0
    var_ho_pct = (100.0 * ss_ho / ss_total) if ss_total > 0.0 else 0.0

    ms_model = ss_model / df_model
    f_model = (ms_model / ms_error) if ms_error > 0.0 else None
    p_model = f_test_p_value(f_model, df_model, df_error) if f_model is not None else None
    eta2_model = (ss_model / (ss_model + ss_error)) if (ss_model + ss_error) > 0.0 else 0.0
    var_model_pct = (100.0 * ss_model / ss_total) if ss_total > 0.0 else 0.0

    # Conservative cell-mean view (treating 4+5-way pooled df=16 as cell-level error)
    cell_mean_terms: list[dict[str, object]] = []
    for t in terms:
        if int(t["order"]) <= 3:
            ss_t = float(t["ss"])
            ms_t = float(t["ms"])
            df_t = int(t["df"])
            f_c = (ms_t / ms_ho) if ms_ho > 0.0 else None
            p_c = f_test_p_value(f_c, df_t, df_ho) if f_c is not None else None
            eta_c = (ss_t / (ss_t + ss_ho)) if (ss_t + ss_ho) > 0.0 else 0.0
            cell_mean_terms.append(
                {
                    "term": t["term"],
                    "term_code": t["term_code"],
                    "df": df_t,
                    "ss": ss_t,
                    "ms": ms_t,
                    "f_vs_ho45": f_c,
                    "p_vs_ho45": p_c,
                    "partial_eta2_vs_ho45": eta_c,
                }
            )

    # Seed-block sensitivity check inside within-cell residual (df_seed = 2, df_rem = 126)
    seed_means: dict[int, float] = {}
    for sd in SEEDS:
        vals_sd = [val for _, s, val in observations if s == sd]
        seed_means[sd] = math.fsum(vals_sd) / len(vals_sd)
    ss_seed = (len(observations) // len(SEEDS)) * math.fsum(
        (seed_means[sd] - grand_mean) ** 2 for sd in SEEDS
    )
    df_seed = len(SEEDS) - 1
    ss_rem = max(0.0, ss_error - ss_seed)
    df_rem = df_error - df_seed
    ms_seed = ss_seed / df_seed
    ms_rem = ss_rem / df_rem
    f_seed = (ms_seed / ms_rem) if ms_rem > 0.0 else None
    p_seed = f_test_p_value(f_seed, df_seed, df_rem) if f_seed is not None else None

    summary_rows = [
        {
            "response": response_key,
            "row_kind": "pooled_higher_order_4_5",
            "order": 45,
            "mask": None,
            "term_code": "4way+5way",
            "term": "higher_order_4_5_way_pooled",
            "label": "Pooled 4-way + 5-way interactions",
            "df": df_ho,
            "ss": ss_ho,
            "ms": ms_ho,
            "f_stat": f_ho,
            "p_value": p_ho,
            "partial_eta2": eta2_ho,
            "variance_share_pct": var_ho_pct,
        },
        {
            "response": response_key,
            "row_kind": "model_total",
            "order": 0,
            "mask": 31,
            "term_code": "MODEL",
            "term": "model_total",
            "label": "All 5-factor model effects (1..5 way)",
            "df": df_model,
            "ss": ss_model,
            "ms": ms_model,
            "f_stat": f_model,
            "p_value": p_model,
            "partial_eta2": eta2_model,
            "variance_share_pct": var_model_pct,
        },
        {
            "response": response_key,
            "row_kind": "error_within_cell",
            "order": 99,
            "mask": None,
            "term_code": "ERROR",
            "term": "within_cell_seed_error",
            "label": "Within-cell pure seed residual",
            "df": df_error,
            "ss": ss_error,
            "ms": ms_error,
            "f_stat": None,
            "p_value": None,
            "partial_eta2": None,
            "variance_share_pct": (100.0 * ss_error / ss_total) if ss_total > 0.0 else 0.0,
        },
        {
            "response": response_key,
            "row_kind": "total",
            "order": 100,
            "mask": None,
            "term_code": "TOTAL",
            "term": "total",
            "label": "Corrected Total",
            "df": df_total,
            "ss": ss_total,
            "ms": ss_total / df_total,
            "f_stat": None,
            "p_value": None,
            "partial_eta2": None,
            "variance_share_pct": 100.0 if ss_total > 0.0 else 0.0,
        },
    ]

    return {
        "response": response_key,
        "n_observations": n_total,
        "grand_mean": grand_mean,
        "ss_total": ss_total,
        "ss_model": ss_model,
        "ss_error": ss_error,
        "df_total": df_total,
        "df_model": df_model,
        "df_error": df_error,
        "ms_error": ms_error,
        "orthogonality_error": orth_error,
        "terms": terms,
        "summary_rows": summary_rows,
        "cell_mean_4_5_error_view": {
            "error_df": df_ho,
            "error_ss": ss_ho,
            "error_ms": ms_ho,
            "terms": cell_mean_terms,
        },
        "seed_block_check": {
            "df_seed": df_seed,
            "ss_seed": ss_seed,
            "ms_seed": ms_seed,
            "df_residual": df_rem,
            "ss_residual": ss_rem,
            "ms_residual": ms_rem,
            "f_seed": f_seed,
            "p_seed": p_seed,
            "seed_variance_share_of_total_pct": (100.0 * ss_seed / ss_total) if ss_total > 0.0 else 0.0,
        },
    }


def build_anova_five_way(verified_slots: list[dict[str, object]]) -> dict[str, object]:
    slot_map = {
        (
            str(r["bandwidth"]),
            str(r["window"]),
            str(r["direction"]),
            str(r["method"]),
            int(r["stride"]),
            int(r["seed"]),
        ): r
        for r in verified_slots
    }
    expected = set(itertools.product(BANDWIDTHS, WINDOWS, DIRECTIONS, METHODS_CANONICAL, STRIDES, SEEDS))
    if set(slot_map) != expected:
        return {
            "available": False,
            "reason": f"Balanced 5-way ANOVA requires all 192 slots; observed {len(slot_map)}",
            "responses": {},
        }

    responses: dict[str, dict[str, object]] = {}
    for resp in ANOVA_RESPONSES:
        responses[resp] = _compute_single_response_anova(slot_map, resp)

    return {
        "available": True,
        "design": "2 (bandwidth) x 2 (window) x 2 (direction) x 2 (method) x 4 (stride) x 3 (seed)",
        "n_observations": EXPECTED_TOTAL_SLOTS,
        "n_cells": EXPECTED_CELLS,
        "df_model": 63,
        "df_error": 128,
        "df_total": 191,
        "responses": responses,
    }


# ---------------------------------------------------------------------------
# Controlled Paired Contrasts (holding remaining factors + seed fixed)
# ---------------------------------------------------------------------------


def _paired_contrast_stats(
    lhs_vals: list[float],
    rhs_vals: list[float],
    *,
    smaller_is_better: bool,
) -> dict[str, object]:
    n = len(lhs_vals)
    diffs = [a - b for a, b in zip(lhs_vals, rhs_vals)]
    lhs_mean = math.fsum(lhs_vals) / n
    rhs_mean = math.fsum(rhs_vals) / n
    mean_diff = math.fsum(diffs) / n
    sd_diff = statistics.stdev(diffs) if n > 1 else None
    se_diff = (sd_diff / math.sqrt(n)) if sd_diff is not None else None

    if n > 1 and se_diff is not None:
        t_crit = student_t_crit_95(n - 1)
        ci95_low = mean_diff - t_crit * se_diff
        ci95_high = mean_diff + t_crit * se_diff
        if se_diff > 0.0:
            t_stat: float | None = mean_diff / se_diff
            p_value: float | None = student_t_two_sided_p_value(t_stat, n - 1)
        else:
            t_stat = 0.0 if mean_diff == 0.0 else None
            p_value = 1.0 if mean_diff == 0.0 else 0.0
    else:
        ci95_low = None
        ci95_high = None
        t_stat = None
        p_value = None

    rel_change_pct = (100.0 * mean_diff / rhs_mean) if abs(rhs_mean) > 1e-12 else None
    wins_lhs_lower = sum(1 for a, b in zip(lhs_vals, rhs_vals) if a < b)
    ties = sum(1 for a, b in zip(lhs_vals, rhs_vals) if a == b)
    return {
        "n_pairs": n,
        "lhs_mean": lhs_mean,
        "rhs_mean": rhs_mean,
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "se_diff": se_diff,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "rel_change_pct": rel_change_pct,
        "t_stat": t_stat,
        "p_value": p_value,
        "wins_lhs_lower": wins_lhs_lower,
        "ties": ties,
        "win_rate_lhs_lower": wins_lhs_lower / n,
        "sign_consistency": f"{wins_lhs_lower}/{n}",
        "smaller_is_better": smaller_is_better,
    }


def build_paired_contrasts(verified_slots: list[dict[str, object]]) -> list[dict[str, object]]:
    """Compute controlled paired contrasts holding all non-contrasted factors + seed fixed."""
    contrast_defs = [
        ("bandwidth", "f64_vs_f22", "f64", "f22", ("window", "direction", "method", "stride", "seed")),
        ("window", "s9_vs_s1", "s9", "s1", ("bandwidth", "direction", "method", "stride", "seed")),
        ("method", "RBD_vs_SCM", "RBD", "SCM", ("bandwidth", "window", "direction", "stride", "seed")),
        ("direction", "after_vs_before", "after", "before", ("bandwidth", "window", "method", "stride", "seed")),
        ("stride", "s8_vs_s1", 8, 1, ("bandwidth", "window", "direction", "method", "seed")),
        ("stride", "s4_vs_s1", 4, 1, ("bandwidth", "window", "direction", "method", "seed")),
        ("stride", "s2_vs_s1", 2, 1, ("bandwidth", "window", "direction", "method", "seed")),
    ]

    results: list[dict[str, object]] = []
    for factor, cname, lhs_level, rhs_level, match_keys in contrast_defs:
        lhs_map = {
            tuple(r[k] for k in match_keys): r
            for r in verified_slots
            if r[factor] == lhs_level
        }
        rhs_map = {
            tuple(r[k] for k in match_keys): r
            for r in verified_slots
            if r[factor] == rhs_level
        }
        common_keys = sorted(set(lhs_map) & set(rhs_map))
        if not common_keys:
            continue

        # Build strata definitions dynamically over remaining factors
        rem_factors = [k for k in match_keys if k != "seed"]
        strata_specs: list[tuple[str, tuple[str, ...]]] = [("global", ())]
        for rf in rem_factors:
            strata_specs.append((f"by_{rf}", (rf,)))
        if factor == "bandwidth":
            strata_specs.append(("by_method_window", ("method", "window")))
            strata_specs.append(("by_method_window_direction", ("method", "window", "direction")))
        elif factor == "window":
            strata_specs.append(("by_method_bandwidth", ("method", "bandwidth")))
            strata_specs.append(("by_method_bandwidth_direction", ("method", "bandwidth", "direction")))
        elif factor == "method":
            strata_specs.append(("by_window_bandwidth", ("window", "bandwidth")))
            strata_specs.append(("by_window_bandwidth_direction", ("window", "bandwidth", "direction")))
        else:
            strata_specs.append(("by_method_window", ("method", "window")))
            strata_specs.append(("by_method_window_bandwidth", ("method", "window", "bandwidth")))

        for stratum_kind, stratum_keys in strata_specs:
            grouped_pairs: dict[tuple[object, ...], list[tuple[dict[str, object], dict[str, object]]]] = defaultdict(list)
            for mk in common_keys:
                l_row = lhs_map[mk]
                r_row = rhs_map[mk]
                s_key = tuple(l_row[sk] for sk in stratum_keys)
                grouped_pairs[s_key].append((l_row, r_row))

            for s_key in sorted(grouped_pairs):
                pairs = grouped_pairs[s_key]
                stratum_label = "ALL" if not stratum_keys else " | ".join(
                    f"{k}={v}" for k, v in zip(stratum_keys, s_key)
                )
                for mfield, unit, smaller_better in CONTRAST_METRICS:
                    l_vals = [float(lr[mfield]) for lr, _ in pairs]
                    r_vals = [float(rr[mfield]) for _, rr in pairs]
                    stat = _paired_contrast_stats(l_vals, r_vals, smaller_is_better=smaller_better)
                    results.append(
                        {
                            "factor": factor,
                            "contrast": cname,
                            "lhs": str(lhs_level),
                            "rhs": str(rhs_level),
                            "stratum_kind": stratum_kind,
                            "stratum": stratum_label,
                            "metric": mfield,
                            "unit": unit,
                            **stat,
                        }
                    )
    return results


# ---------------------------------------------------------------------------
# Range-Zone Decomposition Table
# ---------------------------------------------------------------------------


def build_zone_decomposition(
    cell_summary: list[dict[str, object]],
    marginal_summary: list[dict[str, object]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    def _emit_row(
        *,
        granularity: str,
        label: str,
        bandwidth: object,
        window: object,
        direction: object,
        method: object,
        stride: object,
        n: int,
        metrics: dict[str, dict[str, object]],
        ratios: dict[str, dict[str, object]],
    ) -> dict[str, object]:
        out: dict[str, object] = {
            "granularity": granularity,
            "label": label,
            "bandwidth": bandwidth,
            "window": window,
            "direction": direction,
            "method": method,
            "stride": stride,
            "n": n,
        }
        for prefix in ("global", "near", "mid", "far"):
            p = "" if prefix == "global" else f"{prefix}_"
            for suf in ("mae", "rmse", "debiased_rmse", "bias", "abs_bias"):
                out[f"{p}{suf}_m_mean"] = metrics[f"{p}{suf}"]["mean_m"]
                out[f"{p}{suf}_m_sd"] = metrics[f"{p}{suf}"]["sd_m"]
            out[f"{p}bias_energy_share_mean"] = ratios[f"{p}bias_energy_share"]["mean"]
            out[f"{p}bias_energy_share_sd"] = ratios[f"{p}bias_energy_share"]["sd"]
        return out

    for m in marginal_summary:
        gtype = str(m["group_type"])
        if gtype.startswith("factor_") or gtype == "stratum_method_window_bandwidth":
            gran = "factor_marginal" if gtype.startswith("factor_") else "stratum_8"
            rows.append(
                _emit_row(
                    granularity=gran,
                    label=str(m["level_label"]),
                    bandwidth=m["bandwidth"],
                    window=m["window"],
                    direction=m["direction"],
                    method=m["method"],
                    stride=m["stride"],
                    n=int(m["n"]),
                    metrics=m["metrics"],
                    ratios=m["ratios"],
                )
            )

    for c in cell_summary:
        rows.append(
            _emit_row(
                granularity="cell_64",
                label=f"{c['cell']}@s{c['stride']}",
                bandwidth=c["bandwidth"],
                window=c["window"],
                direction=c["direction"],
                method=c["method"],
                stride=c["stride"],
                n=int(c["n"]),
                metrics=c["metrics"],
                ratios=c["ratios"],
            )
        )
    return rows


# ---------------------------------------------------------------------------
# CSV Flattening & Markdown Rendering
# ---------------------------------------------------------------------------


def _fmt_m(mean_val: object, sd_val: object = None, *, signed: bool = False, digits: int = 2) -> str:
    if mean_val is None:
        return "—"
    m_f = float(mean_val)
    m_str = f"{m_f:+.{digits}f}" if signed else f"{m_f:.{digits}f}"
    if sd_val is None:
        return m_str
    return f"{m_str} ± {float(sd_val):.{digits}f}"


def _fmt_pct(frac_val: object, sd_val: object = None) -> str:
    if frac_val is None:
        return "—"
    p_f = float(frac_val) * 100.0
    if sd_val is None:
        return f"{p_f:.2f}%"
    return f"{p_f:.2f}% ± {float(sd_val) * 100.0:.2f}%"


def _fmt_p(p_val: object) -> str:
    if p_val is None:
        return "—"
    p = float(p_val)
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _flatten_slot_metrics_csv(slots: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "cohort",
        "topic",
        "cell",
        "quadrant",
        "bandwidth",
        "window",
        "direction",
        "method",
        "stride",
        "nominal_ratio",
        "seed",
        "run_id",
        "network",
        "model",
        "batch_size",
        "epochs",
        "parameter_count",
        "candidate_windows",
        "train_samples",
        "val_samples",
        "test_samples",
        "steps_per_epoch",
        "near_samples",
        "mid_samples",
        "far_samples",
        "mae_m",
        "rmse_m",
        "debiased_rmse_m",
        "bias_m",
        "abs_bias_m",
        "bias_sq_m2",
        "bias_energy_share",
        "p95_abs_m",
        "max_error_m",
        "mape_pct",
        "near_mae_m",
        "near_rmse_m",
        "near_debiased_rmse_m",
        "near_bias_m",
        "near_abs_bias_m",
        "near_bias_energy_share",
        "mid_mae_m",
        "mid_rmse_m",
        "mid_debiased_rmse_m",
        "mid_bias_m",
        "mid_abs_bias_m",
        "mid_bias_energy_share",
        "far_mae_m",
        "far_rmse_m",
        "far_debiased_rmse_m",
        "far_bias_m",
        "far_abs_bias_m",
        "far_bias_energy_share",
        "source_sha256",
        "config_sha256",
        "test_indices_sha256",
        "method_cache_key",
        "dataset_cache_reused",
        "method_generated",
        "method_reused",
        "producer_run_id",
        "data_generation_status",
    ]
    return [{c: s.get(c) for c in columns} for s in slots], columns


def _flatten_cell_summary_csv(cells: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "cohort",
        "cell",
        "quadrant",
        "bandwidth",
        "window",
        "direction",
        "method",
        "stride",
        "nominal_ratio",
        "n",
        "seeds",
        "parameter_count",
        "candidate_windows",
        "train_samples",
        "val_samples",
        "test_samples",
        "steps_per_epoch",
        "near_samples",
        "mid_samples",
        "far_samples",
    ]
    for mkey in METRIC_KEYS:
        columns.extend([f"{mkey}_m_mean", f"{mkey}_m_sd"])
    for rkey in RATIO_METRIC_KEYS:
        columns.extend([f"{rkey}_mean", f"{rkey}_sd"])
    columns.append("run_ids")

    out: list[dict[str, object]] = []
    for c in cells:
        row: dict[str, object] = {k: c.get(k) for k in columns if k in c}
        for mkey in METRIC_KEYS:
            row[f"{mkey}_m_mean"] = c["metrics"][mkey]["mean_m"]
            row[f"{mkey}_m_sd"] = c["metrics"][mkey]["sd_m"]
        for rkey in RATIO_METRIC_KEYS:
            row[f"{rkey}_mean"] = c["ratios"][rkey]["mean"]
            row[f"{rkey}_sd"] = c["ratios"][rkey]["sd"]
        out.append(row)
    return out, columns


def _flatten_marginal_summary_csv(marginals: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "group_type",
        "factor_label",
        "level_label",
        "bandwidth",
        "window",
        "direction",
        "method",
        "stride",
        "n",
    ]
    for mkey in METRIC_KEYS:
        columns.extend([f"{mkey}_m_mean", f"{mkey}_m_sd"])
    for rkey in RATIO_METRIC_KEYS:
        columns.extend([f"{rkey}_mean", f"{rkey}_sd"])

    out: list[dict[str, object]] = []
    for m in marginals:
        row: dict[str, object] = {
            "group_type": m["group_type"],
            "factor_label": m["factor_label"],
            "level_label": m["level_label"],
            "bandwidth": m["bandwidth"],
            "window": m["window"],
            "direction": m["direction"],
            "method": m["method"],
            "stride": m["stride"],
            "n": m["n"],
        }
        for mkey in METRIC_KEYS:
            row[f"{mkey}_m_mean"] = m["metrics"][mkey]["mean_m"]
            row[f"{mkey}_m_sd"] = m["metrics"][mkey]["sd_m"]
        for rkey in RATIO_METRIC_KEYS:
            row[f"{rkey}_mean"] = m["ratios"][rkey]["mean"]
            row[f"{rkey}_sd"] = m["ratios"][rkey]["sd"]
        out.append(row)
    return out, columns


def _flatten_anova_csv(anova: dict[str, object]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "response",
        "row_kind",
        "order",
        "term_code",
        "term",
        "label",
        "df",
        "ss",
        "ms",
        "f_stat",
        "p_value",
        "partial_eta2",
        "variance_share_pct",
    ]
    if not anova.get("available"):
        return [], columns
    out: list[dict[str, object]] = []
    for resp in ANOVA_RESPONSES:
        block = anova["responses"][resp]
        for row in block["terms"] + block["summary_rows"]:
            out.append({c: row.get(c) for c in columns})
    return out, columns


def _flatten_paired_contrasts_csv(contrasts: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "factor",
        "contrast",
        "lhs",
        "rhs",
        "stratum_kind",
        "stratum",
        "metric",
        "unit",
        "n_pairs",
        "lhs_mean",
        "rhs_mean",
        "mean_diff",
        "sd_diff",
        "se_diff",
        "ci95_low",
        "ci95_high",
        "rel_change_pct",
        "t_stat",
        "p_value",
        "wins_lhs_lower",
        "ties",
        "win_rate_lhs_lower",
        "sign_consistency",
        "smaller_is_better",
    ]
    return [{c: row.get(c) for c in columns} for row in contrasts], columns


def _flatten_zone_csv(zone_rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "granularity",
        "label",
        "bandwidth",
        "window",
        "direction",
        "method",
        "stride",
        "n",
        "mae_m_mean",
        "mae_m_sd",
        "rmse_m_mean",
        "rmse_m_sd",
        "debiased_rmse_m_mean",
        "debiased_rmse_m_sd",
        "bias_m_mean",
        "bias_m_sd",
        "abs_bias_m_mean",
        "abs_bias_m_sd",
        "bias_energy_share_mean",
        "bias_energy_share_sd",
        "near_mae_m_mean",
        "near_rmse_m_mean",
        "near_debiased_rmse_m_mean",
        "near_bias_m_mean",
        "near_abs_bias_m_mean",
        "near_bias_energy_share_mean",
        "mid_mae_m_mean",
        "mid_rmse_m_mean",
        "mid_debiased_rmse_m_mean",
        "mid_bias_m_mean",
        "mid_abs_bias_m_mean",
        "mid_bias_energy_share_mean",
        "far_mae_m_mean",
        "far_rmse_m_mean",
        "far_debiased_rmse_m_mean",
        "far_bias_m_mean",
        "far_abs_bias_m_mean",
        "far_bias_energy_share_mean",
    ]
    return [{c: row.get(c) for c in columns} for row in zone_rows], columns


def _flatten_cache_audit_csv(cache_rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[str]]:
    columns = [
        "cohort",
        "cell",
        "bandwidth",
        "window",
        "direction",
        "method",
        "method_cache_key",
        "slot_count",
        "method_generated_count",
        "method_reused_count",
        "run_reused_false_count",
        "run_reused_true_count",
        "candidate_windows",
        "generator_run_ids",
        "producer_run_ids",
        "reused_run_ids",
    ]
    return [{c: row.get(c) for c in columns} for row in cache_rows], columns


def render_cell_summary_markdown(payload: dict[str, object]) -> str:
    cells: list[dict[str, object]] = payload["cell_summary"]
    lines = [
        "# 专题 07 五因子全矩阵 64 组评测条件汇总（`complex_BridgeProtoNet`, `batch_size = 16`）",
        "",
        f"- 核验状态：`{payload['status']}`；总槽位数：`{len(payload['slots'])}`；条件单元数：`{len(cells)}`",
        "- 统计口径：全部距离误差以 `m` 呈现，均值 ± 样本标准差（`ddof=1`，跨 3 颗随机种子 `2026/2027/2028`）。",
        "",
        "| 来源 | 单元 (`cell`) | 象限 | 密度 (`s`) | 窗数 (train/val/test, steps) | n | MAE (`m`) | RMSE (`m`) | Debiased RMSE (`m`) | Bias (`m`) | `|Bias|` (`m`) | Bias²/RMSE² | P95 (`m`) |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in cells:
        m = c["metrics"]
        r = c["ratios"]
        q_str = c["quadrant"] or "—"
        win_info = f"{c['train_samples']}/{c['val_samples']}/{c['test_samples']} ({c['steps_per_epoch']})"
        lines.append(
            f"| `{c['cohort']}` | `{c['cell']}` | {q_str} | {c['nominal_ratio']} (`s={c['stride']}`) | "
            f"{win_info} | {c['n']} | "
            f"{_fmt_m(m['mae']['mean_m'], m['mae']['sd_m'])} | "
            f"{_fmt_m(m['rmse']['mean_m'], m['rmse']['sd_m'])} | "
            f"{_fmt_m(m['debiased_rmse']['mean_m'], m['debiased_rmse']['sd_m'])} | "
            f"{_fmt_m(m['bias']['mean_m'], m['bias']['sd_m'], signed=True)} | "
            f"{_fmt_m(m['abs_bias']['mean_m'], m['abs_bias']['sd_m'])} | "
            f"{_fmt_pct(r['bias_energy_share']['mean'], r['bias_energy_share']['sd'])} | "
            f"{_fmt_m(m['p95_abs']['mean_m'], m['p95_abs']['sd_m'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_marginal_summary_markdown(marginals: list[dict[str, object]]) -> str:
    lines = [
        "# 专题 07 单因子边际均值与 `(Method × Window × Bandwidth)` 8 层分解表",
        "",
        "| 分组类型 | 水平 (`level`) | n | MAE (`m`) | RMSE (`m`) | Debiased RMSE (`m`) | Bias (`m`) | `|Bias|` (`m`) | Bias²/RMSE² | Near MAE | Mid MAE | Far MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in marginals:
        m = row["metrics"]
        r = row["ratios"]
        lines.append(
            f"| `{row['factor_label']}` | `{row['level_label']}` | {row['n']} | "
            f"{_fmt_m(m['mae']['mean_m'], m['mae']['sd_m'])} | "
            f"{_fmt_m(m['rmse']['mean_m'], m['rmse']['sd_m'])} | "
            f"{_fmt_m(m['debiased_rmse']['mean_m'], m['debiased_rmse']['sd_m'])} | "
            f"{_fmt_m(m['bias']['mean_m'], m['bias']['sd_m'], signed=True)} | "
            f"{_fmt_m(m['abs_bias']['mean_m'], m['abs_bias']['sd_m'])} | "
            f"{_fmt_pct(r['bias_energy_share']['mean'], r['bias_energy_share']['sd'])} | "
            f"{_fmt_m(m['near_mae']['mean_m'])} | "
            f"{_fmt_m(m['mid_mae']['mean_m'])} | "
            f"{_fmt_m(m['far_mae']['mean_m'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_anova_markdown(anova: dict[str, object]) -> str:
    lines = [
        "# 专题 07 平衡五因子固定效应析因方差分析（5-Way Fixed-Effects Factorial ANOVA）",
        "",
    ]
    if not anova.get("available"):
        lines.append(f"_不可用：{anova.get('reason')}_")
        lines.append("")
        return "\n".join(lines)

    lines.extend(
        [
            f"- 平衡设计：`{anova['design']}`（共 `{anova['n_observations']}` 观测、`{anova['n_cells']}` 单元格、模型 `df={anova['df_model']}`、组内纯种子误差 `df={anova['df_error']}`、总 `df={anova['df_total']}`）。",
            "- 统计量：`partial_eta2 = SS_eff / (SS_eff + SS_err)`，方差占比 `var_pct = 100 * SS_eff / SS_total`；同时报告保守的 `4/5-way` 合并误差检验（`df_err=16`）与种子区组敏感性检验（`df_seed=2`）。",
            "",
        ]
    )
    for resp in ANOVA_RESPONSES:
        block = anova["responses"][resp]
        sb = block["seed_block_check"]
        lines.extend(
            [
                f"## 响应变量：`{resp}`（总均值 = `{block['grand_mean']:.4f}`，`SS_total = {block['ss_total']:.6f}`，正交残差 = `{block['orthogonality_error']:.2e}`）",
                "",
                "| 阶数 | 效应项 (`term`) | 代码 | df | SS | MS | F | p 值 | 偏 $\\eta_p^2$ | 总方差占比 |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in block["terms"] + block["summary_rows"]:
            f_str = f"{float(row['f_stat']):.2f}" if row["f_stat"] is not None else "—"
            eta_str = f"{float(row['partial_eta2']):.4f}" if row["partial_eta2"] is not None else "—"
            lines.append(
                f"| {row['order']} | `{row['term']}` | `{row['term_code']}` | {row['df']} | "
                f"{float(row['ss']):.4f} | {float(row['ms']):.4f} | {f_str} | "
                f"{_fmt_p(row['p_value'])} | {eta_str} | {float(row['variance_share_pct']):.2f}% |"
            )
        lines.extend(
            [
                "",
                f"- 种子区组敏感性核验（从 `df=128` 中剥离 `seed df=2`）：`SS_seed={sb['ss_seed']:.4f}`（占总方差 `{sb['seed_variance_share_of_total_pct']:.3f}%`），`F={sb['f_seed']:.3f}`，`p={_fmt_p(sb['p_seed'])}`。"
                if sb["f_seed"] is not None
                else "- 种子区组敏感性核验：残差为零。",
                "",
            ]
        )
    return "\n".join(lines)


def render_paired_contrasts_markdown(contrasts: list[dict[str, object]]) -> str:
    lines = [
        "# 专题 07 严格控制变量配对对比（Controlled Paired Contrasts）",
        "",
        "- 定义：固定其余全部实验因子及随机种子（`seed`）完全一致，逐对计算差值 `d = LHS - RHS`（距离单位 `m`，`bias_energy_share` 为无量纲比值）；报告均值差、样本标准差、`95% t-CI`、相对变化 `%`、双侧配对 t 检验 `p` 值及逐对胜率（`LHS < RHS`）。",
        "",
        "## 1. 全局主配对对比（`MAE` / `RMSE` / `Debiased RMSE` / `|Bias|` / `Bias²/RMSE²` / `Near-Mid-Far`）",
        "",
        "| 对比 (`LHS - RHS`) | 指标 | 配对数 | `LHS` 均值 | `RHS` 均值 | 均值差 (`95% CI`) | 相对变化 | p 值 | `LHS<RHS` 胜率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    key_metrics = {"mae_m", "rmse_m", "debiased_rmse_m", "abs_bias_m", "bias_m", "bias_energy_share", "near_mae_m", "mid_mae_m", "far_mae_m"}
    for row in contrasts:
        if row["stratum_kind"] != "global" or row["metric"] not in key_metrics:
            continue
        ci_str = (
            f"{float(row['mean_diff']):+.3f} ([{float(row['ci95_low']):+.3f}, {float(row['ci95_high']):+.3f}])"
            if row["ci95_low"] is not None
            else f"{float(row['mean_diff']):+.3f}"
        )
        rel_str = f"{float(row['rel_change_pct']):+.2f}%" if row["rel_change_pct"] is not None else "—"
        lines.append(
            f"| `{row['contrast']}` | `{row['metric']}` | {row['n_pairs']} | "
            f"{float(row['lhs_mean']):.3f} | {float(row['rhs_mean']):.3f} | "
            f"{ci_str} | {rel_str} | {_fmt_p(row['p_value'])} | `{row['sign_consistency']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. 按 `(Method × Window × Bandwidth)` 关键分层 `MAE (m)` 配对对比明细",
            "",
            "| 对比 | 分层 (`stratum`) | 配对数 | `LHS` MAE | `RHS` MAE | ΔMAE (`m`, `95% CI`) | 相对变化 | p 值 | 胜率 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    target_strata = {
        "by_method_window",
        "by_method_bandwidth",
        "by_window_bandwidth",
        "by_method_window_bandwidth",
    }
    for row in contrasts:
        if row["metric"] != "mae_m" or row["stratum_kind"] not in target_strata:
            continue
        ci_str = (
            f"{float(row['mean_diff']):+.2f} ([{float(row['ci95_low']):+.2f}, {float(row['ci95_high']):+.2f}])"
            if row["ci95_low"] is not None
            else f"{float(row['mean_diff']):+.2f}"
        )
        rel_str = f"{float(row['rel_change_pct']):+.2f}%" if row["rel_change_pct"] is not None else "—"
        lines.append(
            f"| `{row['contrast']}` | `{row['stratum']}` | {row['n_pairs']} | "
            f"{float(row['lhs_mean']):.2f} | {float(row['rhs_mean']):.2f} | "
            f"{ci_str} | {rel_str} | {_fmt_p(row['p_value'])} | `{row['sign_consistency']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def render_zone_markdown(zone_rows: list[dict[str, object]]) -> str:
    lines = [
        "# 专题 07 距离分区（Near / Mid / Far）与正交偏置–方差分解表",
        "",
        f"- 距离分区：Near `< {NEAR_UPPER_KM:.2f} km`、Mid `[{NEAR_UPPER_KM:.2f}, {FAR_LOWER_KM:.2f}) km`、Far `>= {FAR_LOWER_KM:.2f} km`；严格满足 $\\text{{RMSE}}^2 = \\text{{Debiased\\_RMSE}}^2 + \\text{{Bias}}^2$。",
        "",
        "## 1. 单因子边际与 `(Method × Window × Bandwidth)` 8 层分解（单位：`m`）",
        "",
        "| 粒度 | 分组 | n | MAE | RMSE | Debiased RMSE | Bias | `|Bias|` | Bias²/RMSE² | Near MAE (Bias) | Mid MAE (Bias) | Far MAE (Bias) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in zone_rows:
        if row["granularity"] == "cell_64":
            continue
        lines.append(
            f"| `{row['granularity']}` | `{row['label']}` | {row['n']} | "
            f"{_fmt_m(row['mae_m_mean'])} | {_fmt_m(row['rmse_m_mean'])} | "
            f"{_fmt_m(row['debiased_rmse_m_mean'])} | {_fmt_m(row['bias_m_mean'], signed=True)} | "
            f"{_fmt_m(row['abs_bias_m_mean'])} | {_fmt_pct(row['bias_energy_share_mean'])} | "
            f"{_fmt_m(row['near_mae_m_mean'])} ({_fmt_m(row['near_bias_m_mean'], signed=True)}) | "
            f"{_fmt_m(row['mid_mae_m_mean'])} ({_fmt_m(row['mid_bias_m_mean'], signed=True)}) | "
            f"{_fmt_m(row['far_mae_m_mean'])} ({_fmt_m(row['far_bias_m_mean'], signed=True)}) |"
        )
    lines.append("")
    return "\n".join(lines)


def render_cache_audit_markdown(cache_audit: dict[str, object], sample_budget: list[dict[str, object]]) -> str:
    lines = [
        "# 专题 07 数据集缓存复用审计与样本预算核对表",
        "",
        f"- 严格缓存门禁：`{cache_audit['strict_cache_audit']}`；总数据集单元：`{cache_audit['total_unique_datasets']}`"
        f"（Topic 06 复用：`{cache_audit['topic06_unique_datasets']}`，Topic 07 新增：`{cache_audit['topic07_unique_datasets']}`）",
        f"- Topic 07 方法级生成事件：`{cache_audit['topic07_method_generated_events']}`"
        f"（RBD: `{cache_audit['topic07_method_generated_rbd']}` + SCM: `{cache_audit['topic07_method_generated_scm']}`）；"
        f"方法级缓存命中：`{cache_audit['topic07_method_reused_events']}`",
        "",
        "## 1. 数据集缓存键与生成/复用明细",
        "",
        "| 队列 | 单元 (`cell`) | 路线 | `method_cache_key` | 槽位数 | 方法生成 | 方法复用 | `reused=False` | `reused=True` | 候选窗数 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for cr in cache_audit["cells"]:
        lines.append(
            f"| `{cr['cohort']}` | `{cr['cell']}` | {cr['method']} | `{cr['method_cache_key'][:12]}...` | "
            f"{cr['slot_count']} | {cr['method_generated_count']} | {cr['method_reused_count']} | "
            f"{cr['run_reused_false_count']} | {cr['run_reused_true_count']} | {cr['candidate_windows']} |"
        )
    lines.extend(
        [
            "",
            "## 2. 实际样本预算与 `steps_per_epoch` (`batch_size = 16`) 核对",
            "",
            "| 窗长 | 方向 | 密度 (`s`) | 候选窗数 | 实训样本 (`train`) | 验证样本 (`val`) | 测试样本 (`test`) | `steps_per_epoch` | 槽位数 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sb in sample_budget:
        lines.append(
            f"| `{sb['window']}` | `{sb['direction']}` | {sb['nominal_ratio']} (`s={sb['stride']}`) | "
            f"{sb['candidate_windows_observed']} | {sb['train_samples']} | {sb['val_samples']} | "
            f"{sb['test_samples']} | {sb['steps_per_epoch']} | {sb['slot_count']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _strip_private(obj: object) -> object:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Main Orchestrator & CLI
# ---------------------------------------------------------------------------


def summarize_topic07(
    ledger_path: Path,
    output_dir: Path,
    *,
    roots: list[Path] | None = None,
    allow_partial: bool = False,
    strict_source_sha: bool = False,
    strict_cache_audit: bool = False,
    topic06_source_sha256: str | None = None,
    topic07_source_sha256: str | None = None,
    overwrite: bool = False,
) -> dict[str, object]:
    effective_roots = [r.resolve() for r in (roots if roots else [PROJECT / "output" / "data"])]
    output = output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        existing = [name for name in ALL_OUTPUT_FILENAMES if (output / name).exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing summary artifacts in {output}: {existing}")

    sources: dict[str, dict] = {}
    errors: list[dict[str, object]] = []
    ledger_raw: object = None
    normalized_slots: list[dict[str, object]] = []
    ledger_t06_pin: str | None = None
    ledger_t07_pin: str | None = None

    try:
        cli_t06_pin = _parse_hex64(topic06_source_sha256, "--topic06-source-sha256")
        cli_t07_pin = _parse_hex64(topic07_source_sha256, "--topic07-source-sha256")
        ledger_raw = read_evidence_json(ledger_path, sources)
        normalized_slots, ledger_t06_pin, ledger_t07_pin = validate_ledger(
            ledger_raw, allow_partial=allow_partial
        )
        if cli_t06_pin is not None and ledger_t06_pin is not None and cli_t06_pin != ledger_t06_pin:
            raise ValueError(
                f"CLI --topic06-source-sha256 ({cli_t06_pin}) disagrees with ledger ({ledger_t06_pin})"
            )
        if cli_t07_pin is not None and ledger_t07_pin is not None and cli_t07_pin != ledger_t07_pin:
            raise ValueError(
                f"CLI --topic07-source-sha256 ({cli_t07_pin}) disagrees with ledger ({ledger_t07_pin})"
            )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        errors.append({"scope": "ledger", "error": f"{type(exc).__name__}: {exc}"})
        cli_t06_pin = None
        cli_t07_pin = None

    eff_t06_pin = cli_t06_pin if cli_t06_pin is not None else ledger_t06_pin
    eff_t07_pin = cli_t07_pin if cli_t07_pin is not None else ledger_t07_pin

    verified_slots: list[dict[str, object]] = []
    if not errors:
        for slot in normalized_slots:
            try:
                verified_slots.append(verify_slot(slot, effective_roots, sources))
            except (OSError, ValueError, TypeError, KeyError) as exc:
                errors.append({"scope": "slot", "slot": slot, "error": f"{type(exc).__name__}: {exc}"})

    consistency_audit: dict[str, object] = {}
    source_audit: dict[str, object] = {}
    cache_audit: dict[str, object] = {}
    cache_rows: list[dict[str, object]] = []

    if not errors:
        try:
            consistency_audit = verify_cross_slot_consistency(verified_slots)
            source_audit, cache_audit, cache_rows = audit_source_sha_and_cache(
                verified_slots,
                expected_t06_sha=eff_t06_pin,
                expected_t07_sha=eff_t07_pin,
                strict_source_sha=strict_source_sha,
                strict_cache_audit=strict_cache_audit,
                allow_partial=allow_partial,
            )
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({"scope": "audit", "error": f"{type(exc).__name__}: {exc}"})

    if errors:
        diagnostics_fail = _strip_private(
            {
                "schema_version": 1,
                "status": "FAIL",
                "pack": DEFAULT_PACK,
                "roots": [str(r) for r in effective_roots],
                "allow_partial": allow_partial,
                "strict_source_sha": strict_source_sha,
                "strict_cache_audit": strict_cache_audit,
                "expected_slots": len(normalized_slots),
                "verified_slots": len(verified_slots),
                "errors": errors,
                "sources": list(sources.values()),
            }
        )
        write_json(output / "diagnostics.json", diagnostics_fail)
        joined = "; ".join(str(e["error"]) for e in errors)
        raise ValueError(f"Topic 07 full matrix audit failed with {len(errors)} error(s): {joined}")

    cell_summary = build_cell_summary(verified_slots)
    marginal_summary = build_marginal_summary(verified_slots)
    anova_five_way = build_anova_five_way(verified_slots)
    paired_contrasts = build_paired_contrasts(verified_slots)
    zone_decomposition = build_zone_decomposition(cell_summary, marginal_summary)

    diagnostics_pass = _strip_private(
        {
            "schema_version": 1,
            "status": "PASS",
            "pack": DEFAULT_PACK,
            "roots": [str(r) for r in effective_roots],
            "allow_partial": allow_partial,
            "strict_source_sha": strict_source_sha,
            "strict_cache_audit": strict_cache_audit,
            "expected_slots": len(normalized_slots),
            "verified_slots": len(verified_slots),
            "source_sha256_audit": source_audit,
            "cache_audit": cache_audit,
            "consistency_audit": consistency_audit,
            "errors": [],
            "sources": list(sources.values()),
        }
    )
    write_json(output / "diagnostics.json", diagnostics_pass)

    clean_payload = _strip_private(
        {
            "schema_version": 1,
            "status": "PASS",
            "pack": DEFAULT_PACK,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "script_sha256": sha256_bytes(Path(__file__).resolve().read_bytes()),
            "allow_partial": allow_partial,
            "units": {
                "display": "m",
                "raw_retained": "km",
                "sd_definition": "sample standard deviation (ddof=1)",
                "range_zones_km": {
                    "near": f"< {NEAR_UPPER_KM:.2f}",
                    "mid": f"[{NEAR_UPPER_KM:.2f}, {FAR_LOWER_KM:.2f})",
                    "far": f">= {FAR_LOWER_KM:.2f}",
                },
            },
            "ledger": ledger_raw,
            "source_sha256_audit": source_audit,
            "cache_audit": cache_audit,
            "consistency_audit": consistency_audit,
            "slots": verified_slots,
            "cell_summary": cell_summary,
            "marginals": marginal_summary,
            "anova_five_way": anova_five_way,
            "paired_contrasts": paired_contrasts,
            "zone_decomposition": zone_decomposition,
            "sources": list(sources.values()),
        }
    )
    assert isinstance(clean_payload, dict)
    write_json(output / "summary.json", clean_payload)

    slot_rows, slot_cols = _flatten_slot_metrics_csv(clean_payload["slots"])
    write_csv(output / "slot_metrics.csv", slot_rows, slot_cols)

    cell_rows, cell_cols = _flatten_cell_summary_csv(clean_payload["cell_summary"])
    write_csv(output / "cell_summary.csv", cell_rows, cell_cols)
    (output / "cell_summary.md").write_text(render_cell_summary_markdown(clean_payload), encoding="utf-8")

    marg_rows, marg_cols = _flatten_marginal_summary_csv(clean_payload["marginals"])
    write_csv(output / "marginal_summary.csv", marg_rows, marg_cols)
    (output / "marginal_summary.md").write_text(
        render_marginal_summary_markdown(clean_payload["marginals"]), encoding="utf-8"
    )

    anova_rows, anova_cols = _flatten_anova_csv(clean_payload["anova_five_way"])
    write_csv(output / "anova_five_way.csv", anova_rows, anova_cols)
    (output / "anova_five_way.md").write_text(
        render_anova_markdown(clean_payload["anova_five_way"]), encoding="utf-8"
    )

    pc_rows, pc_cols = _flatten_paired_contrasts_csv(clean_payload["paired_contrasts"])
    write_csv(output / "paired_contrasts.csv", pc_rows, pc_cols)
    (output / "paired_contrasts.md").write_text(
        render_paired_contrasts_markdown(clean_payload["paired_contrasts"]), encoding="utf-8"
    )

    zone_rows, zone_cols = _flatten_zone_csv(clean_payload["zone_decomposition"])
    write_csv(output / "zone_decomposition.csv", zone_rows, zone_cols)
    (output / "zone_decomposition.md").write_text(
        render_zone_markdown(clean_payload["zone_decomposition"]), encoding="utf-8"
    )

    ca_rows, ca_cols = _flatten_cache_audit_csv(cache_rows)
    write_csv(output / "cache_audit.csv", ca_rows, ca_cols)
    (output / "cache_audit.md").write_text(
        render_cache_audit_markdown(
            clean_payload["cache_audit"],
            clean_payload["consistency_audit"]["sample_budget_schedule"],
        ),
        encoding="utf-8",
    )

    return clean_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--ledger", type=Path, required=True, help="Path to Topic 07 192-slot JSON ledger")
    parser.add_argument(
        "--roots",
        type=Path,
        nargs="+",
        default=[PROJECT / "output" / "data"],
        help="One or more run output roots containing <run_id>/ directories (default: output/data)",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for output summary artifacts")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        default=False,
        help="Allow fewer than 192 slots (disables balanced 5-way ANOVA if incomplete; default: False)",
    )
    parser.add_argument(
        "--strict-source-sha",
        action="store_true",
        default=False,
        help="Enforce single frozen source_sha256 for Topic 06 (60) and single unique source_sha256 for Topic 07 (132)",
    )
    parser.add_argument(
        "--strict-cache-audit",
        action="store_true",
        default=False,
        help="Enforce Topic 07 generated exactly 11 unique datasets (7 RBD + 4 SCM) across 11 events and reused 121 times",
    )
    parser.add_argument(
        "--topic06-source-sha256",
        type=str,
        default=None,
        help="Optional 64-char SHA256 digest that every Topic 06 slot must match",
    )
    parser.add_argument(
        "--topic07-source-sha256",
        type=str,
        default=None,
        help="Optional 64-char SHA256 digest that every Topic 07 slot must match",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Allow overwriting existing summary artifacts in --output-dir",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        payload = summarize_topic07(
            args.ledger,
            args.output_dir,
            roots=list(args.roots),
            allow_partial=args.allow_partial,
            strict_source_sha=args.strict_source_sha,
            strict_cache_audit=args.strict_cache_audit,
            topic06_source_sha256=args.topic06_source_sha256,
            topic07_source_sha256=args.topic07_source_sha256,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError, FileExistsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    sa = payload["source_sha256_audit"]
    ca = payload["cache_audit"]
    print(
        f"Verified {len(payload['slots'])} slots "
        f"(topic06={sa['topic06_slot_count']}, topic07={sa['topic07_slot_count']}, "
        f"t07_gen={ca['topic07_method_generated_events']}, t07_reused={ca['topic07_method_reused_events']}) "
        f"-> {args.output_dir.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
