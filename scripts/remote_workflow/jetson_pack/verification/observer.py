"""Pure observer statistics and validation of AA/AB/BA pilot evidence."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from scripts.remote_workflow.jetson_pack.verification.artifacts import (
    TimingError, _finite_list, _integer, _real, quantile_r7,
)

Row = Mapping[str, Any]
# Expected exported source names are part of the receipt contract.
ALL_SOURCES = ("ina3221", "gpu_freq", "cpu_freq", "tj", "fan")
ALL_RAILS = ("VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC")
BALANCED_OBSERVER_ORDERS = ("AB", "BA", "BA", "AB")
OBSERVER_PASS = "PASS"
OBSERVER_FAIL_EXCEEDS_TOLERANCE = "FAIL_EXCEEDS_TOLERANCE"
OBSERVER_INCONCLUSIVE_NOISE_DOMINATED = "INCONCLUSIVE_NOISE_DOMINATED"
OBSERVER_INCONCLUSIVE_CROSSES_BOUNDARY = "INCONCLUSIVE_CROSSES_BOUNDARY"

# Two-sided 95% Student-t critical values for df=1..30 (exact stdlib table; >30 uses 1.96).
_T_CRIT_95: dict[int, float] = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
    11: 2.200985160082949,
    12: 2.1788128296634177,
    13: 2.1603686564610127,
    14: 2.1447866879169273,
    15: 2.131449545559323,
    16: 2.1199052992210112,
    17: 2.1098155778331806,
    18: 2.10092204024096,
    19: 2.093024054408263,
    20: 2.0859634472658364,
    21: 2.079613844727662,
    22: 2.0738730679040147,
    23: 2.0686576104190406,
    24: 2.0638985616280205,
    25: 2.059538552753294,
    26: 2.055529438642871,
    27: 2.0518305164802833,
    28: 2.048407141795244,
    29: 2.045229642132703,
    30: 2.0422724563012373,
}


def _t_crit_95(df: int) -> float:
    if df <= 0:
        return math.inf
    return _T_CRIT_95.get(df, 1.959963984540054)


def _metric_val(xs: Sequence[float], metric: str) -> float:
    vals = _finite_list(xs, f"observer {metric}")
    if metric == "mean":
        v = math.fsum(vals) / len(vals)
    elif metric == "p99":
        v = quantile_r7(vals, 0.99)
    else:
        raise TimingError("TM-OBS-METRIC", f"unknown metric {metric!r}")
    if v <= 0.0:
        raise TimingError("TM-NONPOS", f"{metric} latency must be strictly positive, got {v!r}")
    return v


def _validate_tol_pct(tol_pct: float) -> float:
    if isinstance(tol_pct, bool) or not isinstance(tol_pct, (int, float)) or not math.isfinite(tol_pct) or tol_pct <= 0.0:
        raise TimingError("TM-TOL", f"tol_pct must be a finite positive number, got {tol_pct!r}")
    return float(tol_pct)


def analyze_aa_noise(
    aa_pairs: Sequence[tuple[Sequence[float], Sequence[float]]],
    *,
    tol_pct: float = 2.0,
) -> dict[str, Any]:
    """Compute same-condition A/A relative fluctuation (%) separately for mean and P99.

    Each pair ``(a1_ms, a2_ms)`` represents two consecutive identical-condition runs
    (e.g. both observer-off).  ``noise_bound_pct`` is ``max(|100 * (a2 / a1 - 1)|)``;
    if ``noise_bound_pct >= tol_pct``, baseline noise already covers the target tolerance.
    """
    tol = _validate_tol_pct(tol_pct)
    if not aa_pairs:
        raise TimingError("TM-AA-EMPTY", "analyze_aa_noise requires at least one (a1, a2) pair")

    def _summarize(metric: str) -> dict[str, Any]:
        pairs_out: list[dict[str, Any]] = []
        rels: list[float] = []
        abs_rels: list[float] = []
        deltas: list[float] = []
        for idx, pair in enumerate(aa_pairs):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise TimingError("TM-AA-SHAPE", f"pair {idx} must be a 2-tuple (a1_ms, a2_ms)")
            v1 = _metric_val(pair[0], metric)
            v2 = _metric_val(pair[1], metric)
            rel_pct = 100.0 * (v2 / v1 - 1.0)
            delta_ms = v2 - v1
            rels.append(rel_pct)
            abs_rels.append(abs(rel_pct))
            deltas.append(delta_ms)
            pairs_out.append(
                {
                    "pair_index": idx,
                    "a1_ms": v1,
                    "a2_ms": v2,
                    "delta_ms": delta_ms,
                    "abs_delta_ms": abs(delta_ms),
                    "rel_pct": rel_pct,
                    "abs_rel_pct": abs(rel_pct),
                }
            )
        n = len(rels)
        mean_rel = math.fsum(rels) / n
        std_rel = (
            math.sqrt(math.fsum((r - mean_rel) ** 2 for r in rels) / (n - 1))
            if n >= 2
            else None
        )
        rms_rel = math.sqrt(math.fsum(r * r for r in rels) / n)
        max_abs = max(abs_rels)
        p95_abs = quantile_r7(abs_rels, 0.95)
        return {
            "metric": metric,
            "n_pairs": n,
            "pairs": pairs_out,
            "pair_rel_pcts": rels,
            "pair_abs_rel_pcts": abs_rels,
            "pair_delta_ms": deltas,
            "pair_abs_delta_ms": [abs(d) for d in deltas],
            "mean_rel_pct": mean_rel,
            "mean_abs_rel_pct": math.fsum(abs_rels) / n,
            "rms_rel_pct": rms_rel,
            "sample_std_rel_pct": std_rel,
            "p95_abs_rel_pct": p95_abs,
            "max_abs_rel_pct": max_abs,
            "noise_bound_pct": max_abs,
            "covers_tolerance": bool(max_abs >= tol),
            "tol_pct": tol,
        }

    mean_blk = _summarize("mean")
    p99_blk = _summarize("p99")
    return {
        "n_pairs": len(aa_pairs),
        "tol_pct": tol,
        "parameter_status": "candidate",
        "mean": mean_blk,
        "p99": p99_blk,
        "covers_tolerance_any": bool(mean_blk["covers_tolerance"] or p99_blk["covers_tolerance"]),
    }


def _extract_ab_ba_pairs(
    pairs: Sequence[Any],
    orders: Sequence[str] | None,
) -> list[tuple[str, Sequence[float], Sequence[float]]]:
    if not pairs:
        raise TimingError("TM-OBS-EMPTY", "analyze_observer_ab_ba requires at least one pair")
    out: list[tuple[str, Sequence[float], Sequence[float]]] = []
    for i, item in enumerate(pairs):
        if isinstance(item, dict):
            if "a_ms" not in item or "b_ms" not in item:
                raise TimingError("TM-OBS-SHAPE", f"pair {i} dict must contain 'a_ms' and 'b_ms'")
            ord_s = item.get("order")
            if ord_s is None:
                if orders is not None and i < len(orders):
                    ord_s = orders[i]
                elif orders is None and len(pairs) == len(BALANCED_OBSERVER_ORDERS):
                    ord_s = BALANCED_OBSERVER_ORDERS[i]
                else:
                    raise TimingError("TM-OBS-ORDER", f"pair {i} missing 'order' (expected 'AB' or 'BA')")
            out.append((str(ord_s).upper(), item["a_ms"], item["b_ms"]))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            if orders is not None:
                if len(orders) != len(pairs):
                    raise TimingError("TM-OBS-ORDER", "orders length must match pairs length")
                ord_s = str(orders[i]).upper()
            elif len(pairs) == len(BALANCED_OBSERVER_ORDERS):
                ord_s = BALANCED_OBSERVER_ORDERS[i]
            else:
                raise TimingError(
                    "TM-OBS-ORDER",
                    "pass explicit orders=('AB','BA',...) when len(pairs) != 4",
                )
            out.append((ord_s, item[0], item[1]))
        else:
            raise TimingError("TM-OBS-SHAPE", f"pair {i} must be (a_ms, b_ms) or {{'order','a_ms','b_ms'}}")
    for i, (ord_s, _a, _b) in enumerate(out):
        if ord_s not in ("AB", "BA"):
            raise TimingError("TM-OBS-ORDER", f"pair {i} order must be 'AB' or 'BA', got {ord_s!r}")
    return out


def analyze_observer_ab_ba(
    pairs: Sequence[Any],
    *,
    orders: Sequence[str] | None = None,
    aa_noise: dict[str, Any] | None = None,
    tol_pct: float = 2.0,
    require_balanced_order: bool = True,
    require_aa_noise: bool = False,
    allow_overhead_subtraction: bool = False,
) -> dict[str, Any]:
    """Balanced AB/BA observer perturbation analysis with A/A noise gating and anti-cancellation.

    * A = observer off, B = observer on.  Per pair: ``100 * (B / A - 1)`` separately
      for mean and P99, preserving sign/direction, absolute delta (ms), worst pair,
      min-max range, and 95% Student-t CI.
    * Anti-cancellation: NEVER averages out opposite-signed pairs to claim PASS.
    * Classification per metric:
      - ``INCONCLUSIVE_NOISE_DOMINATED``: A/A noise bound >= ``tol_pct`` (or missing when ``require_aa_noise=True``).
      - ``PASS``: full evaluation interval (covering both min-max and 95% CI) lies strictly
        inside ``(-tol_pct, +tol_pct)`` AND A/A noise does not cover ``tol_pct``.
      - ``FAIL_EXCEEDS_TOLERANCE``: full interval lies outside ``[-tol_pct, +tol_pct]``,
        or every individual pair satisfies ``|rel_pct| >= tol_pct``.
      - ``INCONCLUSIVE_CROSSES_BOUNDARY``: interval straddles ``±tol_pct``.
    * Refuses unsubstantiated subtraction of estimated observer overhead.
    """
    if allow_overhead_subtraction:
        raise TimingError(
            "TM-OBS-NO-SUBTRACT",
            "unsubstantiated subtraction of estimated observer overhead is strictly forbidden",
        )
    tol = _validate_tol_pct(tol_pct)
    parsed = _extract_ab_ba_pairs(pairs, orders)
    seq_orders = tuple(o for o, _a, _b in parsed)
    n_ab = sum(1 for o in seq_orders if o == "AB")
    n_ba = sum(1 for o in seq_orders if o == "BA")
    balanced = n_ab == n_ba and n_ab >= 1
    if require_balanced_order and not balanced:
        raise TimingError(
            "TM-OBS-ORDER",
            f"observer orders must be balanced (equal AB and BA counts >= 1), got {seq_orders!r}",
        )

    def _aa_bound(metric: str) -> tuple[float | None, bool]:
        if aa_noise is None:
            return None, False
        blk = aa_noise.get(metric)
        if not isinstance(blk, dict) or blk.get("noise_bound_pct") is None:
            raise TimingError("TM-AA-BAD", f"aa_noise missing {metric!r}.noise_bound_pct")
        bound = float(blk["noise_bound_pct"])
        if not math.isfinite(bound) or bound < 0.0:
            raise TimingError("TM-AA-BAD", f"aa_noise[{metric!r}].noise_bound_pct invalid: {bound!r}")
        return bound, bool(bound >= tol)

    def _eval_metric(metric: str) -> dict[str, Any]:
        pair_rows: list[dict[str, Any]] = []
        rels: list[float] = []
        deltas: list[float] = []
        for idx, (ord_s, a_ms, b_ms) in enumerate(parsed):
            va = _metric_val(a_ms, metric)
            vb = _metric_val(b_ms, metric)
            rel_pct = 100.0 * (vb / va - 1.0)
            delta_ms = vb - va
            direction = "positive" if rel_pct > 0.0 else ("negative" if rel_pct < 0.0 else "zero")
            rels.append(rel_pct)
            deltas.append(delta_ms)
            pair_rows.append(
                {
                    "pair_index": idx,
                    "order": ord_s,
                    "a_ms": va,
                    "b_ms": vb,
                    "delta_ms": delta_ms,
                    "abs_delta_ms": abs(delta_ms),
                    "rel_pct": rel_pct,
                    "abs_rel_pct": abs(rel_pct),
                    "direction": direction,
                }
            )
        n = len(rels)
        mean_rel = math.fsum(rels) / n
        median_rel = quantile_r7(rels, 0.5)
        mean_abs_rel = math.fsum(abs(r) for r in rels) / n
        mean_delta_ms = math.fsum(deltas) / n
        min_rel = min(rels)
        max_rel = max(rels)
        worst = max(pair_rows, key=lambda p: p["abs_rel_pct"])
        worst_abs = worst["abs_rel_pct"]

        ci95: list[float] | None = None
        if n >= 2:
            var = math.fsum((r - mean_rel) ** 2 for r in rels) / (n - 1)
            se = math.sqrt(var / n)
            half = _t_crit_95(n - 1) * se
            ci95 = [mean_rel - half, mean_rel + half]
            env_lo = min(min_rel, ci95[0])
            env_hi = max(max_rel, ci95[1])
        else:
            env_lo, env_hi = min_rel, max_rel

        n_pos = sum(1 for r in rels if r > 0.0)
        n_neg = sum(1 for r in rels if r < 0.0)
        n_zero = n - n_pos - n_neg
        sign_cancellation = bool(n_pos > 0 and n_neg > 0 and worst_abs >= tol and abs(mean_rel) < tol)

        aa_bound, aa_covers = _aa_bound(metric)
        if require_aa_noise and aa_bound is None:
            status = OBSERVER_INCONCLUSIVE_NOISE_DOMINATED
            reason = "A/A baseline noise was not provided (require_aa_noise=True)"
        elif aa_covers:
            status = OBSERVER_INCONCLUSIVE_NOISE_DOMINATED
            reason = f"A/A baseline noise ({aa_bound:.3f}%) covers tolerance ({tol:.3f}%)"
        elif env_lo > -tol and env_hi < tol:
            status = OBSERVER_PASS
            reason = f"full interval [{env_lo:.3f}%, {env_hi:.3f}%] lies strictly within (-{tol:.3f}%, +{tol:.3f}%)"
        elif env_lo >= tol or env_hi <= -tol or all(abs(r) >= tol for r in rels):
            status = OBSERVER_FAIL_EXCEEDS_TOLERANCE
            if sign_cancellation:
                reason = (
                    f"all pairs exceed tolerance (worst {worst['rel_pct']:+.3f}%) with opposite signs; "
                    f"cancellation forbidden"
                )
            else:
                reason = f"observer overhead interval [{env_lo:.3f}%, {env_hi:.3f}%] exceeds ±{tol:.3f}%"
        else:
            status = OBSERVER_INCONCLUSIVE_CROSSES_BOUNDARY
            if sign_cancellation:
                reason = (
                    f"opposite-signed pairs (min {min_rel:+.3f}%, max {max_rel:+.3f}%) straddle ±{tol:.3f}%; "
                    f"cancellation forbidden"
                )
            else:
                reason = f"interval [{env_lo:.3f}%, {env_hi:.3f}%] straddles ±{tol:.3f}% boundary"

        return {
            "metric": metric,
            "status": status,
            "reason": reason,
            "tol_pct": tol,
            "n_pairs": n,
            "pairs": pair_rows,
            "mean_rel_pct": mean_rel,
            "median_rel_pct": median_rel,
            "mean_abs_rel_pct": mean_abs_rel,
            "mean_delta_ms": mean_delta_ms,
            "mean_abs_delta_ms": math.fsum(abs(d) for d in deltas) / n,
            "minmax_interval_pct": [min_rel, max_rel],
            "ci95_interval_pct": ci95,
            "evaluation_interval_pct": [env_lo, env_hi],
            "worst_pair": worst,
            "worst_abs_rel_pct": worst_abs,
            "directions": {"positive": n_pos, "negative": n_neg, "zero": n_zero},
            "sign_cancellation_detected": sign_cancellation,
            "aa_noise_bound_pct": aa_bound,
            "aa_covers_tolerance": aa_covers,
        }

    mean_blk = _eval_metric("mean")
    p99_blk = _eval_metric("p99")
    statuses = (mean_blk["status"], p99_blk["status"])
    if OBSERVER_FAIL_EXCEEDS_TOLERANCE in statuses:
        overall = OBSERVER_FAIL_EXCEEDS_TOLERANCE
    elif OBSERVER_INCONCLUSIVE_NOISE_DOMINATED in statuses:
        overall = OBSERVER_INCONCLUSIVE_NOISE_DOMINATED
    elif OBSERVER_INCONCLUSIVE_CROSSES_BOUNDARY in statuses:
        overall = OBSERVER_INCONCLUSIVE_CROSSES_BOUNDARY
    else:
        overall = OBSERVER_PASS

    return {
        "overall_status": overall,
        "orders": list(seq_orders),
        "order_counts": {"AB": n_ab, "BA": n_ba},
        "order_balanced": balanced,
        "is_canonical_abba": seq_orders == BALANCED_OBSERVER_ORDERS,
        "tol_pct": tol,
        "parameter_status": "candidate",
        "aa_noise_checked": aa_noise is not None,
        "overhead_subtraction_allowed": False,
        "overhead_subtraction_note": "unsubstantiated subtraction of estimated observer overhead is strictly forbidden",
        "mean": mean_blk,
        "p99": p99_blk,
    }


def _worker_stats(worker: Row, expected: str, walls, seen: set, backends: set) -> dict:
    identity = (_integer(worker["worker_pid"]), _integer(worker["start_ticks"]))
    if min(identity) <= 0 or identity in seen:
        raise ValueError("missing or repeated process identity")
    seen.add(identity)
    backend = worker["backend"]
    backends.add(backend)
    precision = worker["precision_info"]
    if (backend not in ("cpu1", "trt_accel") or worker["observer"] != expected
            or _integer(precision["torch_num_threads"]) != 1):
        raise ValueError("unexpected backend, observer state or thread count")
    start = _real(worker["start_tj_c"])
    cpu = _integer(worker["process_cpu_ns"])
    wall = _integer(worker["process_wall_ns"])
    # Jetson 15 W has four online cores. Process CPU counters include all
    # worker threads, so a single-core 100% ceiling would be incorrect.
    if cpu <= 0 or wall <= 0 or cpu > 4 * wall or wall < round(math.fsum(walls) * 1e6):
        raise ValueError("worker CPU or elapsed time missing or inconsistent")
    return dict(worker_pid=identity[0], start_ticks=identity[1], start_tj_c=start,
                process_cpu_ns=cpu, process_wall_ns=wall, worker_cpu_pct_one_core=100 * cpu / wall)


def evaluate_observer(
    pairs: Sequence[Row], *, required_windows: int = 600, temp_tol_c: float = 3.0,
) -> dict[str, Any]:
    """Assess exactly two A/A repeats and four balanced pairs of one backend.

    Input in dispatch order. A always denotes off, B denotes on (second off
    in A/A), even for BA. Temperature and process counters bracket the timed
    section of each worker, excluding process setup, warm-up and file I/O.
    """
    tolerance = _real(temp_tol_c)
    if tolerance < 0 or type(required_windows) is not int or required_windows < 100:
        raise ValueError("invalid matching tolerance or planned segment length")
    reasons = []
    result = dict(recommendation="separate_latency_power", evidence_errors=reasons,
                  parameter_status="candidate", required_windows=required_windows,
                  temp_tol_c=tolerance, workers=[], aa_noise=None, analysis=None)
    if tuple(p.get("order") for p in pairs) != ("AA", "AA", *BALANCED_OBSERVER_ORDERS):
        reasons.append("expected two A/A repeats then AB, BA, BA, AB")
        return result
    seen, backends = set(), set()
    aa, ab = [], []
    for i, pair in enumerate(pairs):
        a = [_real(x) for x in pair["a_ms"]]
        b = [_real(x) for x in pair["b_ms"]]
        if not a or not b or min(a) <= 0 or min(b) <= 0:
            raise ValueError("missing or invalid paired timings")
        if len(a) != required_windows or len(b) != required_windows:
            reasons.append(f"pair {i}: window count mismatch")
        if i < 2:
            aa.append((a, b))
        else:
            ab.append(dict(order=pair["order"], a_ms=a, b_ms=b))
        try:
            wa = _worker_stats(pair["a_worker"], "off", a, seen, backends)
            wb = _worker_stats(pair["b_worker"], "off" if i < 2 else "on", b, seen, backends)
            delta = wb["start_tj_c"] - wa["start_tj_c"]
            result["workers"].append(dict(pair_index=i, a=wa, b=wb, start_delta_c=delta))
            if abs(delta) > tolerance:
                reasons.append(f"pair {i}: unmatched start temperatures")
        except (KeyError, TypeError, ValueError) as exc:
            reasons.append(f"pair {i}: missing or invalid worker evidence ({exc})")
    if len(backends) != 1:
        reasons.append("expected one backend")
    noise = analyze_aa_noise(aa, tol_pct=2.0)
    analysis = analyze_observer_ab_ba(ab, aa_noise=noise, require_aa_noise=True, tol_pct=2.0)
    result.update(aa_noise=noise, analysis=analysis)
    if not reasons and analysis["overall_status"] == OBSERVER_PASS:
        result["recommendation"] = "candidate"
    return result


def _read_leg(path: Path, digest: str, task: Row, leg: str):
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"observer digest mismatch: {path}")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len(rows) != task["window_indices"]["count"]:
        raise ValueError("wrong observer segment length")
    order = task["order"]
    walls = []
    end = 0
    for i, row in enumerate(rows):
        begin = _integer(row["t_begin_ns"])
        if begin < end or _integer(row["seq_idx"]) != i or _integer(row["window_idx"]) != i:
            raise ValueError("wrong observer index, timestamp or order")
        if order != "AA" and (row["leg"] != leg or row["observer"] != ("off" if leg == "A" else "on")
                              or _integer(row["execution_slot"]) != order.index(leg) + 1):
            raise ValueError("observer leg mismatch")
        end = _integer(row["t_end_ns"])
        wall = _real(row["wall_ms"])
        if end <= begin or wall <= 0 or abs(end - begin - round(wall * 1e6)) > 2100:
            raise ValueError("inconsistent observer latency")
        walls.append(wall)
    return walls, _integer(rows[0]["t_begin_ns"]), end


def _observer_pair(task: Row, directory: Path, count: int):
    aa = task["experiment_kind"] == "observer_aa"
    order = task["order"]
    filename = "timing.done.json" if aa else "pair_summary.json"
    if (directory / filename).is_symlink():
        raise ValueError("observer summary must be a regular file")
    summary = json.loads((directory / filename).read_text(encoding="utf-8"))
    params = summary["effective_parameters"]
    env = summary["execution_env"]
    if (summary["task_id"] != task["task_id"] or summary["mode"] != task["mode"]
            or summary["status"] != "PASS" or env not in ("pilot", "simulation")
            or params["backend"] != task["backend"] or params["config_id"] != task["config_id"]
            or params["loader_variant"] != task["loader"]
            or params["window_start"] != 0 or params["window_count"] != count
            or task["window_indices"]["start"] != 0 or task["window_indices"]["count"] != count
            or task["warmup_policy"]["windows"] != params["warmup_windows"]
            or task["warmup_policy"]["min_seconds"] != params["warmup_min_seconds"]
            or (params["order"] if aa else summary["order"]) != order):
        raise ValueError("observer task evidence mismatch")
    if aa:
        files = ("per_window.csv", "repeat_per_window.csv")
        digests = [summary["files"][f]["sha256"] for f in files]
    else:
        files = ("pair_A_per_window.csv", "pair_B_per_window.csv")
        digests = [summary["pair_a_sha256"], summary["pair_b_sha256"]]
    a, b = [_read_leg(directory / f, h, task, leg) for f, h, leg in zip(files, digests, "AB")]
    first, second = (b, a) if order == "BA" else (a, b)
    if first[2] > second[1]:
        raise ValueError("overlapping or reversed observer segments")
    workers = summary["passes"]
    if len(workers) != 2:
        raise ValueError("expected two worker records")
    simulated = env != "pilot" or params["virtual_clock"] is not False
    for worker, times, label in zip(workers, (a, b), ("a1", "a2") if aa else ("a", "b")):
        if (worker["backend"] != task["backend"] or worker["worker_pid"] != params[label + "_pid"]
                or worker["observer"] != ("on" if label == "b" else "off")):
            raise ValueError("observer worker identity mismatch")
        if not simulated:
            if worker["loader_variant"] != task["loader"]:
                raise ValueError("observer worker loader mismatch")
            sources, rails = [], []
            if label == "b":
                if task["backend"] == "cpu1":
                    sources, rails = ["ina3221"], ["VDD_IN"]
                else:
                    sources, rails = list(ALL_SOURCES), list(ALL_RAILS)
            if worker["observer_sources"] != sources or worker["observer_rails"] != rails:
                raise ValueError("observer source or rail mismatch")
            if worker.get("process_wall_ns") is not None and _integer(worker["process_wall_ns"]) < times[2] - times[1]:
                raise ValueError("worker elapsed interval does not cover observer segment")
            bounds = worker["warmup_bounds_ns"]
            if (len(bounds) != worker["warmup_executed"] or len(bounds) < max(20, params["warmup_windows"])
                    or any(_integer(s) >= _integer(e) for s, e in bounds)
                    or any(l[1] > r[0] for l, r in zip(bounds, bounds[1:]))
                    or bounds[-1][1] - bounds[0][0] < max(5, params["warmup_min_seconds"]) * 1e9
                    or bounds[-1][1] > times[1]):
                raise ValueError("incomplete observer warmup evidence")
    key = (summary["plan_id"], summary["r2_id"], task["config_id"], task["mode"],
           task["loader"], params.get("engine_sha256"), params["warmup_windows"], params["warmup_min_seconds"], env)
    return dict(order=order, a_ms=a[0], b_ms=b[0], a_worker=workers[0], b_worker=workers[1]), key, simulated


def observer_report(tasks: Sequence[Row], tasks_dir: Path) -> dict[str, dict]:
    """Recompute the v2 observer pilot from the published timing files only.

    An incomplete prefix results in a conservative recommendation. A malformed
    record, mixed configurations or a reordered pair is a collection error.
    """
    groups: dict[str, list] = {}
    names = set()
    for task in tasks:
        if (task.get("calibration_parameters") or {}).get("observer_v2") is not True:
            continue
        backend = task["backend"]
        tid = task["task_id"]
        if (backend not in ("cpu1", "trt_accel") or not tid or Path(tid).name != tid or tid in names
                or tid in (".", "..") or (Path(tasks_dir) / tid).is_symlink()):
            raise ValueError("invalid observer task identity")
        names.add(tid)
        group = groups.setdefault(backend, [])
        index = len(group)
        orders = ("AA", "AA", *BALANCED_OBSERVER_ORDERS)
        if (index >= len(orders) or task["order"] != orders[index]
                or task["experiment_kind"] != ("observer_aa" if index < 2 else "observer_ab")):
            raise ValueError("unexpected observer pair order")
        count = 600 if backend == "cpu1" else 200
        group.append(_observer_pair(task, Path(tasks_dir) / tid, count))
    report = {}
    for backend, group in groups.items():
        if len({key for _, key, _ in group}) != 1:
            raise ValueError("mixed observer configurations")
        rec = evaluate_observer([p for p, _, _ in group], required_windows=600 if backend == "cpu1" else 200)
        if any(simulated for _, _, simulated in group):
            rec["evidence_errors"].append("simulation cannot assess hardware observer overhead")
            rec["recommendation"] = "separate_latency_power"
        report[backend] = rec
    return report
