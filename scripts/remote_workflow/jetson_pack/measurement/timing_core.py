"""Topic 11 R2 timing core: integer-nanosecond window timer and latency statistics.

Pure Python standard library (Python >= 3.10 compatible).  Design rules
(``module_contract.md``):

* The hot loop (``WindowTimer.begin_window`` / ``mark`` / ``end_window``) only
  reads clocks and stores integers into a pre-allocated ``array('q')``.  It does
  not format strings, touch files, or allocate per-window objects.
* Events (wrap-around, Q3 prefill, blocking, GC, boundary crossing) are appended
  as ``(t_mono_ns, kind, win_idx, detail)`` tuples only.
* Formatting, validation and disk output happen after the measured interval, in
  ``WindowTimer.finalize()`` and ``write_outputs()``.
* Parameters of ``WarmupPolicy`` are *candidates*; nothing here is a frozen
  formal value.
"""
from __future__ import annotations

import bisect
import csv
from dataclasses import dataclass
import gc
import io
import json
import math
import os
from pathlib import Path
import socket
import time
from array import array
from typing import Any, Callable, Iterable, Sequence

# Statistics shared with offline evidence validation. No runner dependencies there.
from scripts.remote_workflow.jetson_pack.verification.artifacts import (
    TimingError, WarmupPolicy, WarmupVerdict, _finite_list, quantile_r7,
)
from scripts.remote_workflow.jetson_pack.verification.observer import (
    BALANCED_OBSERVER_ORDERS, OBSERVER_PASS, OBSERVER_FAIL_EXCEEDS_TOLERANCE,
    OBSERVER_INCONCLUSIVE_NOISE_DOMINATED, OBSERVER_INCONCLUSIVE_CROSSES_BOUNDARY,
    analyze_aa_noise, analyze_observer_ab_ba,
)
from scripts.remote_workflow.jetson_pack.benchmark import (
    CV_MAX_STRICT_LT,
    REALTIME_DEADLINE_MS,
    atomic_write_bytes,
    sha256_file,
)

SCHEMA = "topic11-r2-timing-v1"
EVIDENCE_KINDS = ("pilot", "verification", "run")
EVENT_KINDS = frozenset(
    {"wrap", "backward_jump", "q3_prefill", "block", "gc", "boundary", "cross_boundary", "gap", "note"}
)
STAGES_ALL = ("A", "B", "C")
PER_WINDOW_HEADER = (
    "seq",
    "window_idx",
    "wrap",
    "t_mono_begin_ns",
    "t_mono_end_ns",
    "t_perf_begin_ns",
    "stage_a_ms",
    "stage_b_ms",
    "stage_c_ms",
    "wall_ms",
    "gap_ms",
    "idle_before_ms",
    "cross_boundary",
    "overrun",
)
PER_WINDOW_EXTENDED_COLUMNS = (
    "stage_b_h2d_ms",
    "stage_b_d2h_ms",
    "stage_c_device_ms",
    "pred_range_km",
    "window_center_s",
)
PER_WINDOW_EXTENDED_HEADER = PER_WINDOW_HEADER + PER_WINDOW_EXTENDED_COLUMNS
FUNCTIONAL_WINDOW_SEQUENCE = (0, 1, 2, 57, 698, 699, 0)
DEFAULT_WINDOW_COUNT = 700
LATENCY_QUANTILES = (0.5, 0.95, 0.99)
NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000


def pooled_quantile(rounds: Sequence[Iterable[float]], q: float) -> float:
    """R7 quantile of all windows of all rounds merged into one sample."""
    merged: list[float] = []
    for r in rounds:
        merged.extend(_finite_list(r, "pooled_quantile round"))
    return quantile_r7(merged, q)


def mean_of_round_quantiles(rounds: Sequence[Iterable[float]], q: float) -> float:
    """Arithmetic mean of the per-round R7 quantiles."""
    if not rounds:
        raise TimingError("TM-EMPTY", "mean_of_round_quantiles: no rounds")
    return math.fsum(quantile_r7(r, q) for r in rounds) / len(rounds)


def cv_sample(values: Iterable[float]) -> float:
    """Sample coefficient of variation: std(ddof=1) / mean."""
    xs = _finite_list(values, "cv_sample")
    if len(xs) < 2:
        raise TimingError("TM-CV-N", "CV requires at least 2 values")
    mean = math.fsum(xs) / len(xs)
    if mean <= 0.0:
        raise TimingError("TM-CV-MEAN", f"non-positive mean {mean!r}")
    var = math.fsum((v - mean) ** 2 for v in xs) / (len(xs) - 1)
    return math.sqrt(var) / mean


def is_overrun(wall_ms: float, deadline_ms: float = REALTIME_DEADLINE_MS) -> bool:
    """A window is a real-time overrun when wall >= 1000 ms (inclusive)."""
    return float(wall_ms) >= float(deadline_ms)


def cv_passes(cv: float, limit: float = CV_MAX_STRICT_LT) -> bool:
    """CV criterion is strictly below the limit (exactly 0.10 fails)."""
    return float(cv) < float(limit)


def latency_summary(walls_ms: Iterable[float]) -> dict[str, Any]:
    xs = _finite_list(walls_ms, "latency_summary")
    return {
        "n": len(xs),
        "mean_ms": math.fsum(xs) / len(xs),
        "median_ms": quantile_r7(xs, 0.5),
        "p95_ms": quantile_r7(xs, 0.95),
        "p99_ms": quantile_r7(xs, 0.99),
        "max_ms": max(xs),
        "overrun_count": sum(1 for v in xs if is_overrun(v)),
    }


def three_round_summary(
    rounds: Sequence[Sequence[float]], *, expected_windows: int | None = DEFAULT_WINDOW_COUNT
) -> dict[str, Any]:
    """Per-round, pooled, mean-of-round-quantile, CV and real-time verdicts."""
    if len(rounds) != 3:
        raise TimingError("TM-ROUNDS", f"expected 3 rounds, got {len(rounds)}")
    per_round = [latency_summary(r) for r in rounds]
    if expected_windows is not None:
        for i, s in enumerate(per_round):
            if s["n"] != expected_windows:
                raise TimingError(
                    "TM-COUNT", f"round {i}: {s['n']} windows, expected {expected_windows}"
                )
    pooled = {
        f"p{int(round(q * 100))}_ms": pooled_quantile(rounds, q) for q in (0.5, 0.95, 0.99)
    }
    mean_q = {
        f"p{int(round(q * 100))}_ms": mean_of_round_quantiles(rounds, q) for q in (0.5, 0.95, 0.99)
    }
    round_means = [s["mean_ms"] for s in per_round]
    cv = cv_sample(round_means)
    overruns = sum(s["overrun_count"] for s in per_round)
    return {
        "per_round": per_round,
        "pooled": pooled,
        "mean_of_round_quantiles": mean_q,
        "round_means_ms": round_means,
        "cv": cv,
        "cv_pass": cv_passes(cv),
        "overrun_total": overruns,
        "realtime_pass": overruns == 0,
    }


def tail_sensitivity(rounds: Sequence[Sequence[float]], tail: int = 300) -> dict[str, Any]:
    """Complete rounds versus the last ``tail`` windows of each round merged."""
    if tail < 1:
        raise TimingError("TM-TAIL", f"tail must be >= 1, got {tail}")
    if not rounds:
        raise TimingError("TM-EMPTY", "tail_sensitivity: no rounds")
    full_rounds = [_finite_list(r, "tail_sensitivity round") for r in rounds]
    for i, r in enumerate(full_rounds):
        if len(r) < tail:
            raise TimingError("TM-TAIL", f"round {i} has {len(r)} windows < tail {tail}")
    tail_rounds = [r[-tail:] for r in full_rounds]

    def _block(rs: list[list[float]]) -> dict[str, Any]:
        merged = [v for r in rs for v in r]
        means = [math.fsum(r) / len(r) for r in rs]
        return {
            "n_windows": len(merged),
            "mean_ms": math.fsum(merged) / len(merged),
            "pooled_p50_ms": quantile_r7(merged, 0.5),
            "pooled_p95_ms": quantile_r7(merged, 0.95),
            "pooled_p99_ms": quantile_r7(merged, 0.99),
            "mean_of_round_p99_ms": mean_of_round_quantiles(rs, 0.99),
            "round_means_ms": means,
            "cv_round_means": cv_sample(means) if len(means) >= 2 else None,
        }

    full = _block(full_rounds)
    tl = _block(tail_rounds)
    delta: dict[str, float | None] = {}
    for key in ("mean_ms", "pooled_p95_ms", "pooled_p99_ms", "mean_of_round_p99_ms"):
        delta[f"{key}_abs"] = tl[key] - full[key]
        delta[f"{key}_rel"] = (tl[key] - full[key]) / full[key] if full[key] else None
    return {"tail": tail, "full": full, "tail_only": tl, "delta": delta}


# ---------------------------------------------------------------------------
# Window timer (hot loop is integers only)
# ---------------------------------------------------------------------------

_STRIDE = 8  # win_idx, t_begin, mark A, mark B, mark C, t_end, mono_begin, mono_end
_SLOT_WIN, _SLOT_BEGIN, _SLOT_END, _SLOT_MONO_B, _SLOT_MONO_E = 0, 1, 5, 6, 7
_STAGE_SLOT = {"A": 2, "B": 3, "C": 4}
_UNSET = -1


@dataclass(frozen=True)
class TimingResult:
    """Immutable columnar result of one timed segment (integer nanoseconds)."""

    stages: tuple[str, ...]
    win_idx: tuple[int, ...]
    begin_ns: tuple[int, ...]
    end_ns: tuple[int, ...]
    mono_begin_ns: tuple[int, ...]
    mono_end_ns: tuple[int, ...]
    marks_ns: tuple[tuple[str, tuple[int, ...]], ...]
    events: tuple[tuple[int, str, int, Any], ...]
    block_threshold_ms: float | None = None
    stage_b_h2d_ns: tuple[int | None, ...] | None = None
    stage_b_d2h_ns: tuple[int | None, ...] | None = None
    stage_c_device_ns: tuple[int | None, ...] | None = None
    pred_range_km: tuple[float | None, ...] | None = None
    window_center_s: tuple[float | None, ...] | None = None
    window_count: int = DEFAULT_WINDOW_COUNT
    shared_boundaries: bool = False
    native_clock: bool = False

    @property
    def n(self) -> int:
        return len(self.win_idx)

    @property
    def has_extended_fields(self) -> bool:
        return any(
            col is not None
            for col in (
                self.stage_b_h2d_ns,
                self.stage_b_d2h_ns,
                self.stage_c_device_ns,
                self.pred_range_km,
                self.window_center_s,
            )
        )

    def stage_marks(self, stage: str) -> tuple[int, ...]:
        for name, col in self.marks_ns:
            if name == stage:
                return col
        raise KeyError(stage)

    def stage_b_total_ns(self) -> tuple[int | None, ...] | None:
        """Combined H2D + D2H Stage B duration when split transfer timings were recorded."""
        if self.stage_b_h2d_ns is None and self.stage_b_d2h_ns is None:
            return None
        out: list[int | None] = []
        for i in range(self.n):
            h2d = None if self.stage_b_h2d_ns is None else self.stage_b_h2d_ns[i]
            d2h = None if self.stage_b_d2h_ns is None else self.stage_b_d2h_ns[i]
            if h2d is None and d2h is None:
                out.append(None)
            else:
                out.append((0 if h2d is None else h2d) + (0 if d2h is None else d2h))
        return tuple(out)

    def stage_ns(self) -> dict[str, tuple[int, ...]]:
        """Per-stage durations: host marks in order, plus split-B / CUDA-event C if not host-marked."""
        out: dict[str, tuple[int, ...]] = {}
        prev: tuple[int, ...] = self.begin_ns
        for name, col in self.marks_ns:
            out[name] = tuple(c - p for c, p in zip(col, prev))
            prev = col
        if "B" not in out:
            btot = self.stage_b_total_ns()
            if btot is not None and all(v is not None for v in btot):
                out["B"] = tuple(int(v) for v in btot)  # type: ignore[arg-type]
        if "C" not in out and self.stage_c_device_ns is not None:
            if all(v is not None for v in self.stage_c_device_ns):
                out["C"] = tuple(int(v) for v in self.stage_c_device_ns)  # type: ignore[arg-type]
        return out

    def wall_ns(self) -> tuple[int, ...]:
        return tuple(e - b for b, e in zip(self.begin_ns, self.end_ns))

    def wall_ms(self) -> list[float]:
        return [w / NS_PER_MS for w in self.wall_ns()]

    def gap_ns(self) -> tuple[int, ...]:
        """wall - sum(stage durations).

        For host-only marks this equals ``end - last mark``.  When split Stage B
        (H2D + D2H) and/or CUDA-event Stage C are recorded without host B/C marks,
        those accounted durations are subtracted from the residual gap.
        """
        marked = {name for name, _ in self.marks_ns}
        last = self.marks_ns[-1][1] if self.marks_ns else self.begin_ns
        btot = None if "B" in marked else self.stage_b_total_ns()
        cdev = None if "C" in marked else self.stage_c_device_ns
        if btot is None and cdev is None:
            return tuple(e - m for e, m in zip(self.end_ns, last))
        out: list[int] = []
        for i in range(self.n):
            extra_stage = 0
            if btot is not None and btot[i] is not None:
                extra_stage += int(btot[i])
            if cdev is not None and cdev[i] is not None:
                extra_stage += int(cdev[i])
            out.append((self.end_ns[i] - last[i]) - extra_stage)
        return tuple(out)

    def idle_before_ns(self) -> tuple[int | None, ...]:
        out: list[int | None] = [None]
        for i in range(1, self.n):
            out.append(self.begin_ns[i] - self.end_ns[i - 1])
        return tuple(out[: self.n]) if self.n else ()

    def wrap_flags(self, window_count: int | None = None) -> tuple[int, ...]:
        """1 ONLY on legal wraparound ``(window_count - 1) -> 0`` (consistent with classify_transitions)."""
        wc = self.window_count if window_count is None else int(window_count)
        flags = [0] * self.n
        for i in range(1, self.n):
            if self.win_idx[i - 1] == wc - 1 and self.win_idx[i] == 0:
                flags[i] = 1
        return tuple(flags)

    def backward_jump_flags(self, window_count: int | None = None) -> tuple[int, ...]:
        """1 on any non-wrap backward jump (``win_idx[i] < win_idx[i-1]`` excluding ``(wc-1) -> 0``)."""
        wc = self.window_count if window_count is None else int(window_count)
        flags = [0] * self.n
        for i in range(1, self.n):
            prev_w = self.win_idx[i - 1]
            cur_w = self.win_idx[i]
            if cur_w < prev_w and not (prev_w == wc - 1 and cur_w == 0):
                flags[i] = 1
        return tuple(flags)

    def transition_kinds(self, window_count: int | None = None) -> tuple[str, ...]:
        wc = self.window_count if window_count is None else int(window_count)
        return tuple(classify_transitions(self.win_idx, wc))

    def boundaries(self) -> tuple[tuple[int, Any], ...]:
        return tuple((t, d) for (t, k, _w, d) in self.events if k == "boundary")

    def cross_boundary_flags(self) -> tuple[int, ...]:
        """1 where a registered boundary falls strictly inside (begin, end]."""
        bnds = sorted(t for t, _ in self.boundaries())
        flags = [0] * self.n
        if not bnds:
            return tuple(flags)
        for i in range(self.n):
            lo = bisect.bisect_right(bnds, self.mono_begin_ns[i])
            hi = bisect.bisect_right(bnds, self.mono_end_ns[i])
            if hi > lo:
                flags[i] = 1
        return tuple(flags)

    def validate(self, expected_windows: int | None = None) -> list[tuple[str, int, str]]:
        """Return a list of (code, index, message); empty means valid."""
        problems: list[tuple[str, int, str]] = []
        n = self.n
        if expected_windows is not None and n != expected_windows:
            problems.append(("TM-COUNT", -1, f"{n} windows, expected {expected_windows}"))
        for opt_name, opt_col in (
            ("stage_b_h2d_ns", self.stage_b_h2d_ns),
            ("stage_b_d2h_ns", self.stage_b_d2h_ns),
            ("stage_c_device_ns", self.stage_c_device_ns),
            ("pred_range_km", self.pred_range_km),
            ("window_center_s", self.window_center_s),
        ):
            if opt_col is not None and len(opt_col) != n:
                problems.append(("TM-COUNT", -1, f"{opt_name} length {len(opt_col)} != {n}"))
        if problems:
            return problems
        gaps = self.gap_ns()
        cols: list[tuple[str, tuple[int, ...]]] = [("begin", self.begin_ns)]
        cols.extend((f"mark_{s}", c) for s, c in self.marks_ns)
        cols.append(("end", self.end_ns))
        for i in range(n):
            if any(col[i] == _UNSET for _name, col in cols):
                problems.append(("TM-STAGE-MISSING", i, "a stage mark or end time was not recorded"))
                continue
            prev = None
            for name, col in cols:
                if prev is not None and col[i] < prev:
                    problems.append(("TM-MONO", i, f"{name} earlier than the previous mark within window"))
                    break
                prev = col[i]
            if self.mono_end_ns[i] < self.mono_begin_ns[i]:
                problems.append(("TM-MONO", i, "monotonic end earlier than begin"))
            if self.shared_boundaries and (self.begin_ns[i] != self.mono_begin_ns[i]
                                           or self.end_ns[i] != self.mono_end_ns[i]):
                problems.append(("TM-CLOCK", i, "shared boundary timestamps disagree"))
            if gaps[i] < 0:
                problems.append(("TM-GAP", i, f"stage durations exceed wall time by {-gaps[i]} ns"))
            if i > 0 and (self.begin_ns[i] < self.end_ns[i - 1] or self.mono_begin_ns[i] < self.mono_end_ns[i - 1]):
                problems.append(("TM-MONO", i, "window begins before the previous window ended"))
            for dname, dcol in (
                ("stage_b_h2d_ns", self.stage_b_h2d_ns),
                ("stage_b_d2h_ns", self.stage_b_d2h_ns),
                ("stage_c_device_ns", self.stage_c_device_ns),
            ):
                if dcol is not None and i < len(dcol) and dcol[i] is not None and dcol[i] < 0:
                    problems.append(("TM-MONO", i, f"{dname} is negative ({dcol[i]})"))
            for fname, fcol in (
                ("pred_range_km", self.pred_range_km),
                ("window_center_s", self.window_center_s),
            ):
                if fcol is not None and i < len(fcol) and fcol[i] is not None and not math.isfinite(fcol[i]):
                    problems.append(("TM-NONFINITE", i, f"{fname} is non-finite ({fcol[i]!r})"))
        for i in range(1, len(self.events)):
            if self.events[i][0] < self.events[i - 1][0]:
                problems.append(("TM-EVENT-ORDER", i, "event timestamps are not non-decreasing"))
                break
        return problems

    def derived_events(self) -> list[tuple[int, str, int, Any]]:
        """Events derived offline from the columns (wrap, backward_jump, cross-boundary, block)."""
        out: list[tuple[int, str, int, Any]] = []
        wraps = self.wrap_flags()
        bwd = self.backward_jump_flags()
        cross = self.cross_boundary_flags()
        gaps = self.gap_ns()
        for i in range(self.n):
            if wraps[i]:
                out.append(
                    (self.mono_begin_ns[i], "wrap", self.win_idx[i],
                     {"from": self.win_idx[i - 1], "to": self.win_idx[i], "seq": i})
                )
            if bwd[i]:
                out.append(
                    (self.mono_begin_ns[i], "backward_jump", self.win_idx[i],
                     {"from": self.win_idx[i - 1], "to": self.win_idx[i], "seq": i})
                )
            if cross[i]:
                out.append(
                    (self.mono_begin_ns[i], "cross_boundary", self.win_idx[i], {"seq": i})
                )
            if self.block_threshold_ms is not None and gaps[i] / NS_PER_MS > self.block_threshold_ms:
                out.append(
                    (self.mono_end_ns[i], "block", self.win_idx[i],
                     {"seq": i, "gap_ns": gaps[i], "threshold_ms": self.block_threshold_ms})
                )
        return out

    def all_events(self) -> list[tuple[int, str, int, Any]]:
        merged = list(self.events) + self.derived_events()
        merged.sort(key=lambda e: e[0])
        return merged


class WindowTimer:
    """Pre-allocated nanosecond window timer.

    ``begin_window`` / ``mark`` / ``end_window`` are the only hot-path methods.
    They read the injected clocks and write integers.  ``stages`` selects which of
    A (frontend), B (transfer/sync) and C (inference) are recorded, in order.

    Native timing requires a common monotonic OS clock. One actual read at
    each endpoint serves both alignment and elapsed time. Agreement is a
    structural check, not evidence of independent clock accuracy. Explicitly
    injected clocks retain separate reads for testing distinct time domains.
    One explicitly shared injected callable can model a single virtual clock.
    """

    def __init__(
        self,
        capacity: int,
        *,
        stages: Sequence[str] = STAGES_ALL,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
        mono_ns: Callable[[], int] = time.monotonic_ns,
        block_threshold_ms: float | None = None,
        window_count: int = DEFAULT_WINDOW_COUNT,
        shared_boundaries: bool | None = None,
    ) -> None:
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
            raise TimingError("TM-CAPACITY", f"capacity must be a positive int, got {capacity!r}")
        if not isinstance(window_count, int) or isinstance(window_count, bool) or window_count < 1:
            raise TimingError("TM-CAPACITY", f"window_count must be a positive int, got {window_count!r}")
        stages_t = tuple(stages)
        if not stages_t or any(s not in _STAGE_SLOT for s in stages_t):
            raise TimingError("TM-STAGES", f"stages must be a non-empty subset of A,B,C: {stages_t!r}")
        if tuple(sorted(stages_t)) != stages_t or len(set(stages_t)) != len(stages_t):
            raise TimingError("TM-STAGES", f"stages must be unique and in A<B<C order: {stages_t!r}")
        self._stages = stages_t
        self._cap = capacity
        self._window_count = window_count
        self._buf = array("q", [_UNSET]) * (capacity * _STRIDE)
        self._dev_buf = array("q", [0]) * (capacity * 3)
        self._dev_set = bytearray(capacity * 3)
        self._pred_buf = array("d", [0.0]) * capacity
        self._pred_set = bytearray(capacity)
        self._center_buf = array("d", [0.0]) * capacity
        self._center_set = bytearray(capacity)
        self._has_b_h2d = 0
        self._has_b_d2h = 0
        self._has_c_dev = 0
        self._has_pred = 0
        self._has_center = 0
        self._n = 0
        self._base = -1
        self._open = 0
        self._perf = clock_ns
        self._mono = mono_ns
        self._native_clock = clock_ns is time.perf_counter_ns and mono_ns is time.monotonic_ns
        self._shared_boundaries = self._native_clock or (shared_boundaries is True and clock_ns is mono_ns)
        if shared_boundaries is not None and shared_boundaries is not self._shared_boundaries:
            raise TimingError("TM-CLOCK", "native clocks must share boundaries and injected clocks must be identical to share")
        if self._native_clock:
            perf = time.get_clock_info("perf_counter")
            mono = time.get_clock_info("monotonic")
            if (not perf.monotonic or perf.adjustable or not mono.monotonic or mono.adjustable
                    or perf.implementation != mono.implementation):
                raise TimingError("TM-CLOCK", "shared boundaries require matching native monotonic clocks")
        self._slot = dict(_STAGE_SLOT)
        self._events: list[tuple[int, str, int, Any]] = []
        self._block_threshold_ms = block_threshold_ms
        self._gc_hook: Callable[..., None] | None = None
        self._gc_win = -1

    # --- hot path -----------------------------------------------------
    def begin_window(self, win_idx: int) -> None:
        i = self._n
        if i >= self._cap:
            self._fail_overflow()
        if self._open:
            self._fail_state()
        base = i * _STRIDE
        buf = self._buf
        buf[base] = win_idx
        self._base = base
        self._open = 1
        self._gc_win = win_idx
        if self._shared_boundaries:
            buf[base + 6] = buf[base + 1] = self._perf()
        else:
            buf[base + 6] = self._mono()
            buf[base + 1] = self._perf()

    def mark(self, stage: str) -> None:
        t = self._perf()
        if not self._open:
            self._fail_state()
        self._buf[self._base + self._slot[stage]] = t

    def record_device_stage(
        self,
        *,
        stage_b_h2d_ns: int | None = None,
        stage_b_d2h_ns: int | None = None,
        stage_c_device_ns: int | None = None,
    ) -> None:
        """Record split GPU/TRT Stage B (H2D/D2H) and CUDA-event Stage C durations (ns) in the open window."""
        if not self._open:
            self._fail_state()
        off = self._n * 3
        dbuf = self._dev_buf
        dset = self._dev_set
        if stage_b_h2d_ns is not None:
            dbuf[off] = stage_b_h2d_ns
            dset[off] = 1
            self._has_b_h2d = 1
        if stage_b_d2h_ns is not None:
            dbuf[off + 1] = stage_b_d2h_ns
            dset[off + 1] = 1
            self._has_b_d2h = 1
        if stage_c_device_ns is not None:
            dbuf[off + 2] = stage_c_device_ns
            dset[off + 2] = 1
            self._has_c_dev = 1

    def end_window(
        self,
        *,
        pred_range_km: float | None = None,
        window_center_s: float | None = None,
        stage_b_h2d_ns: int | None = None,
        stage_b_d2h_ns: int | None = None,
        stage_c_device_ns: int | None = None,
    ) -> None:
        t = self._perf()
        m = t if self._shared_boundaries else self._mono()
        if not self._open:
            self._fail_state()
        i = self._n
        base = self._base
        buf = self._buf
        buf[base + 5] = t
        buf[base + 7] = m
        if pred_range_km is not None:
            self._pred_buf[i] = pred_range_km
            self._pred_set[i] = 1
            self._has_pred = 1
        if window_center_s is not None:
            self._center_buf[i] = window_center_s
            self._center_set[i] = 1
            self._has_center = 1
        if stage_b_h2d_ns is not None:
            off = i * 3
            self._dev_buf[off] = stage_b_h2d_ns
            self._dev_set[off] = 1
            self._has_b_h2d = 1
        if stage_b_d2h_ns is not None:
            off = i * 3 + 1
            self._dev_buf[off] = stage_b_d2h_ns
            self._dev_set[off] = 1
            self._has_b_d2h = 1
        if stage_c_device_ns is not None:
            off = i * 3 + 2
            self._dev_buf[off] = stage_c_device_ns
            self._dev_set[off] = 1
            self._has_c_dev = 1
        self._open = 0
        self._n = i + 1

    # --- cold helpers (never called on the success path) --------------
    def _fail_overflow(self) -> None:
        raise TimingError("TM-OVERFLOW", f"timer capacity {self._cap} exhausted")

    def _fail_state(self) -> None:
        raise TimingError("TM-STATE", "begin/mark/end called in the wrong window state")

    # --- events -------------------------------------------------------
    def event(self, kind: str, win_idx: int = -1, detail: Any = None) -> None:
        """Append one event tuple; ``detail`` must be JSON-serializable."""
        if kind not in EVENT_KINDS:
            raise TimingError("TM-EVENT-KIND", f"unknown event kind {kind!r}")
        self._events.append((self._mono(), kind, win_idx, detail))

    def mark_boundary(self, name: str) -> None:
        """Register a phase boundary; windows spanning it are flagged on finalize."""
        self._events.append((self._mono(), "boundary", -1, name))

    def install_gc_hook(self) -> None:
        """Record garbage-collector start/stop as events (appends tuples only)."""
        if self._gc_hook is not None:
            return
        events = self._events
        mono = self._mono

        def _hook(phase: str, info: dict) -> None:
            events.append((mono(), "gc", self._gc_win, (phase, info.get("generation", -1))))

        self._gc_hook = _hook
        gc.callbacks.append(_hook)

    def remove_gc_hook(self) -> None:
        if self._gc_hook is not None:
            try:
                gc.callbacks.remove(self._gc_hook)
            except ValueError:
                pass
            self._gc_hook = None

    # --- results ------------------------------------------------------
    @property
    def count(self) -> int:
        return self._n

    def finalize(self) -> TimingResult:
        if self._open:
            raise TimingError("TM-OPEN", "finalize() called while a window is still open")
        self.remove_gc_hook()
        n = self._n
        buf = self._buf

        def col(slot: int) -> tuple[int, ...]:
            return tuple(buf[k * _STRIDE + slot] for k in range(n))

        def dev_col(sub: int, flag: int) -> tuple[int | None, ...] | None:
            if not flag:
                return None
            return tuple(self._dev_buf[k * 3 + sub] if self._dev_set[k * 3 + sub] else None for k in range(n))

        pred_col = (
            tuple(self._pred_buf[k] if self._pred_set[k] else None for k in range(n))
            if self._has_pred
            else None
        )
        center_col = (
            tuple(self._center_buf[k] if self._center_set[k] else None for k in range(n))
            if self._has_center
            else None
        )

        return TimingResult(
            stages=self._stages,
            win_idx=col(_SLOT_WIN),
            begin_ns=col(_SLOT_BEGIN),
            end_ns=col(_SLOT_END),
            mono_begin_ns=col(_SLOT_MONO_B),
            mono_end_ns=col(_SLOT_MONO_E),
            marks_ns=tuple((s, col(_STAGE_SLOT[s])) for s in self._stages),
            events=tuple(self._events),
            block_threshold_ms=self._block_threshold_ms,
            stage_b_h2d_ns=dev_col(0, self._has_b_h2d),
            stage_b_d2h_ns=dev_col(1, self._has_b_d2h),
            stage_c_device_ns=dev_col(2, self._has_c_dev),
            pred_range_km=pred_col,
            window_center_s=center_col,
            window_count=self._window_count,
            shared_boundaries=self._shared_boundaries, native_clock=self._native_clock,
        )


def _ns_to_ms_str(ns: int | None) -> str:
    """Exact nanosecond -> millisecond text with 6 decimals (no float rounding)."""
    if ns is None:
        return ""
    sign = "-" if ns < 0 else ""
    a = abs(int(ns))
    return f"{sign}{a // NS_PER_MS}.{a % NS_PER_MS:06d}"


def _float_to_csv_str(v: float | None) -> str:
    if v is None:
        return ""
    return repr(float(v))


def per_window_header(result: TimingResult | None = None, *, extended: bool | None = None) -> tuple[str, ...]:
    """Return base 14-column header or extended 19-column header with split-B/CUDA-C/pred/center."""
    if extended is True:
        return PER_WINDOW_EXTENDED_HEADER
    if extended is False:
        return PER_WINDOW_HEADER
    if result is not None and result.has_extended_fields:
        return PER_WINDOW_EXTENDED_HEADER
    return PER_WINDOW_HEADER


def per_window_rows(
    result: TimingResult,
    deadline_ms: float = REALTIME_DEADLINE_MS,
    *,
    extended: bool | None = None,
) -> list[list[Any]]:
    stage = result.stage_ns()
    btot = result.stage_b_total_ns()
    cdev = result.stage_c_device_ns
    wall = result.wall_ns()
    gap = result.gap_ns()
    idle = result.idle_before_ns()
    wraps = result.wrap_flags()
    cross = result.cross_boundary_flags()
    deadline_ns = int(round(deadline_ms * NS_PER_MS))
    use_ext = result.has_extended_fields if extended is None else bool(extended)
    rows: list[list[Any]] = []
    for i in range(result.n):
        b_val = stage["B"][i] if "B" in stage else (None if btot is None else btot[i])
        c_val = stage["C"][i] if "C" in stage else (None if cdev is None else cdev[i])
        row: list[Any] = [
            i,
            result.win_idx[i],
            wraps[i],
            result.mono_begin_ns[i],
            result.mono_end_ns[i],
            result.begin_ns[i],
            _ns_to_ms_str(stage["A"][i]) if "A" in stage else "",
            _ns_to_ms_str(b_val),
            _ns_to_ms_str(c_val),
            _ns_to_ms_str(wall[i]),
            _ns_to_ms_str(gap[i]),
            _ns_to_ms_str(idle[i]),
            cross[i],
            1 if wall[i] >= deadline_ns else 0,
        ]
        if use_ext:
            row.extend(
                [
                    _ns_to_ms_str(None if result.stage_b_h2d_ns is None else result.stage_b_h2d_ns[i]),
                    _ns_to_ms_str(None if result.stage_b_d2h_ns is None else result.stage_b_d2h_ns[i]),
                    _ns_to_ms_str(None if result.stage_c_device_ns is None else result.stage_c_device_ns[i]),
                    _float_to_csv_str(None if result.pred_range_km is None else result.pred_range_km[i]),
                    _float_to_csv_str(None if result.window_center_s is None else result.window_center_s[i]),
                ]
            )
        rows.append(row)
    return rows


def _check_tags(kind: str, r2_id: str, plan_id: str) -> None:
    if kind not in EVIDENCE_KINDS:
        raise TimingError("TM-KIND", f"kind must be one of {EVIDENCE_KINDS}, got {kind!r}")
    for name, v in (("r2_id", r2_id), ("plan_id", plan_id)):
        if not isinstance(v, str) or not v.strip():
            raise TimingError("TM-TAG", f"{name} must be a non-empty string")


def write_outputs(
    out_dir: Path | str,
    result: TimingResult,
    *,
    kind: str,
    r2_id: str,
    plan_id: str,
    expected_windows: int | None = None,
    deadline_ms: float = REALTIME_DEADLINE_MS,
    extra: dict[str, Any] | None = None,
    extended: bool | None = None,
) -> dict[str, Any]:
    """Validate then write per_window.csv, events.jsonl and timing.done.json.

    Call outside the measured interval.  Nothing is written if validation fails.
    """
    _check_tags(kind, r2_id, plan_id)
    problems = result.validate(expected_windows)
    if problems:
        code, idx, msg = problems[0]
        raise TimingError(code, f"window {idx}: {msg} ({len(problems)} problem(s) in total)")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    header = per_window_header(result, extended=extended)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(per_window_rows(result, deadline_ms, extended=extended))
    atomic_write_bytes(out / "per_window.csv", buf.getvalue().encode("utf-8"))

    lines = []
    for t, k, win, detail in result.all_events():
        lines.append(
            json.dumps(
                {"t_mono_ns": t, "kind": k, "win_idx": win, "detail": detail},
                sort_keys=True,
                allow_nan=False,
                ensure_ascii=False,
            )
        )
    atomic_write_bytes(out / "events.jsonl", ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"))

    files = {}
    for name in ("per_window.csv", "events.jsonl"):
        p = out / name
        files[name] = {"sha256": sha256_file(p), "size": p.stat().st_size}
    done: dict[str, Any] = {
        "schema": SCHEMA,
        "kind": kind,
        "r2_id": r2_id,
        "plan_id": plan_id,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "t_mono_ns": time.monotonic_ns(),
        "n_windows": result.n,
        "stages": list(result.stages),
        "csv_header": list(header),
        "has_extended_fields": header == PER_WINDOW_EXTENDED_HEADER,
        "clocks": ({"interval": "perf_counter_ns", "alignment": "perf_counter_ns",
                    "shared_boundaries": True, "implementation": time.get_clock_info("perf_counter").implementation}
                   if result.native_clock else {"interval": "injected", "alignment": "injected",
                                                     "shared_boundaries": result.shared_boundaries}),
        "n_events": len(lines),
        "wall_summary": latency_summary(result.wall_ms()) if result.n else None,
        "files": files,
    }
    if extra:
        done["extra"] = extra
    atomic_write_bytes(out / "timing.done.json", (json.dumps(done, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    return done


# ---------------------------------------------------------------------------
# Resolution probe (A.3 pilot definition)
# ---------------------------------------------------------------------------


def _clock_tick(samples: tuple[int, ...]) -> int | None:
    if any(a > b for a, b in zip(samples, samples[1:])):
        raise TimingError("TM-MONO", "clock moved backwards during tick probe")
    return min((b - a for a, b in zip(samples, samples[1:]) if b > a), default=None)


def estimate_clock_tick_ns(clock_ns: Callable[[], int] = time.perf_counter_ns, reads: int = 2000) -> int | None:
    """Smallest positive difference between consecutive clock reads (None if all equal)."""
    return _clock_tick(tuple(clock_ns() for _ in range(reads + 1)))


def time_blocks(
    workload: Callable[[], Any] | None,
    *,
    block_len: int,
    n_blocks: int,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
    bounds_ns: list[tuple[int, int]] | None = None,
) -> list[float]:
    """Per-window equivalent milliseconds of ``n_blocks`` blocks of ``block_len`` calls."""
    if block_len < 1 or n_blocks < 1:
        raise TimingError("TM-PROBE-PARAM", "block_len and n_blocks must be >= 1")
    out: list[float] = []
    for _ in range(n_blocks):
        t0 = clock_ns()
        if workload is None:
            for _i in range(block_len):
                pass
        else:
            for _i in range(block_len):
                workload()
        t1 = clock_ns()
        if t1 < t0 or (bounds_ns and t0 < bounds_ns[-1][1]):
            raise TimingError("TM-MONO", "clock moved backwards during block probe")
        if bounds_ns is not None:
            bounds_ns.append((t0, t1))
        out.append((t1 - t0) / block_len / NS_PER_MS)
    return out


@dataclass(frozen=True)
class ResolutionProbeResult:
    clock_tick_ns: int | None
    block_len: int
    n_blocks: int
    empty_per_window_ms: tuple[float, ...]
    repeat_abs_diff_ms: tuple[float, ...]
    empty_p95_ms: float
    repeat_abs_diff_p95_ms: float
    bound_ms: float
    tick_samples_ns: tuple[int, ...]
    empty_bounds_ns: tuple[tuple[int, int], ...]
    a_bounds_ns: tuple[tuple[int, int], ...]
    b_bounds_ns: tuple[tuple[int, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "clock_tick_ns": self.clock_tick_ns,
            "block_len": self.block_len,
            "n_blocks": self.n_blocks,
            "empty_per_window_ms": list(self.empty_per_window_ms),
            "repeat_abs_diff_ms": list(self.repeat_abs_diff_ms),
            "empty_p95_ms": self.empty_p95_ms,
            "repeat_abs_diff_p95_ms": self.repeat_abs_diff_p95_ms,
            "bound_ms": self.bound_ms,
            "tick_samples_ns": list(self.tick_samples_ns),
            "empty_bounds_ns": [list(pair) for pair in self.empty_bounds_ns],
            "a_bounds_ns": [list(pair) for pair in self.a_bounds_ns],
            "b_bounds_ns": [list(pair) for pair in self.b_bounds_ns],
            "bound_definition": "max(P95 of empty-block per-window ms, P95 of |same-library repeat difference| ms)",
        }


def resolution_probe(
    workload: Callable[[], Any],
    *,
    block_len: int,
    n_blocks: int,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
    empty_workload: Callable[[], Any] | None = None,
    tick_reads: int = 2000,
) -> ResolutionProbeResult:
    """Empty-block and same-library repeat probe; clock is injectable."""
    if n_blocks < 2:
        raise TimingError("TM-PROBE-PARAM", "n_blocks must be >= 2 for P95 estimates")
    if tick_reads < 1:
        raise TimingError("TM-PROBE-PARAM", "tick_reads must be positive")
    samples = tuple(clock_ns() for _ in range(tick_reads + 1))
    tick = _clock_tick(samples)
    bounds: list[tuple[int, int]] = []

    def measure(fn: Callable[[], Any] | None) -> list[float]:
        return time_blocks(fn, block_len=block_len, n_blocks=n_blocks, clock_ns=clock_ns, bounds_ns=bounds)

    empty = measure(empty_workload)
    a = measure(workload)
    b = measure(workload)
    if bounds[0][0] < samples[-1]:
        raise TimingError("TM-MONO", "block probe precedes clock tick samples")
    diffs = [abs(x - y) for x, y in zip(a, b)]
    e95 = quantile_r7(empty, 0.95)
    d95 = quantile_r7(diffs, 0.95)
    return ResolutionProbeResult(
        tick, block_len, n_blocks, tuple(empty), tuple(diffs), e95, d95, max(e95, d95),
        samples, tuple(bounds[:n_blocks]), tuple(bounds[n_blocks:2 * n_blocks]), tuple(bounds[2 * n_blocks:]),
    )


def classify_paired_difference(diffs_ms: Sequence[float], bound_ms: float) -> str:
    """RESOLVED only if |median| > bound and every pair has the same sign."""
    ds = _finite_list(diffs_ms, "paired differences")
    med = quantile_r7(ds, 0.5)
    if abs(med) <= bound_ms:
        return "UNRESOLVED_WITHIN_BOUND"
    signs = {d > 0 for d in ds if d != 0}
    if len(signs) > 1:
        return "UNRESOLVED_DIRECTION"
    return "RESOLVED"


# ---------------------------------------------------------------------------
# Functional window sequence 0,1,2,57,698,699,0
# ---------------------------------------------------------------------------


def functional_window_sequence() -> tuple[int, ...]:
    return FUNCTIONAL_WINDOW_SEQUENCE


def classify_transitions(seq: Sequence[int], window_count: int = DEFAULT_WINDOW_COUNT) -> list[str]:
    """Label each step as ``step`` (+1), ``jump`` (forward skip), ``wrap`` or ``repeat``."""
    out: list[str] = []
    for a, b in zip(seq, seq[1:]):
        if b == a + 1:
            out.append("step")
        elif b > a + 1:
            out.append("jump")
        elif b <= a and a == window_count - 1 and b == 0:
            out.append("wrap")
        elif b == a:
            out.append("repeat")
        else:
            out.append("backward")
    return out


def validate_functional_sequence(
    observed: Sequence[int],
    *,
    wrap_events: Sequence[int] | None = None,
    window_count: int = DEFAULT_WINDOW_COUNT,
) -> dict[str, Any]:
    """Check the executed window order and, when given, the wrap flags (per seq)."""
    exp = FUNCTIONAL_WINDOW_SEQUENCE
    obs = tuple(int(x) for x in observed)
    if any(x < 0 or x >= window_count for x in obs):
        raise TimingError("FS-RANGE", f"window index outside [0, {window_count}): {obs!r}")
    if len(obs) != len(exp):
        raise TimingError("FS-LEN", f"observed {len(obs)} windows, expected {len(exp)}")
    if obs != exp:
        raise TimingError("FS-ORDER", f"observed {obs!r} != expected {exp!r}")
    kinds = classify_transitions(obs, window_count)
    if wrap_events is not None:
        wr = tuple(int(x) for x in wrap_events)
        if wr != (len(obs) - 1,):
            raise TimingError("FS-WRAP-MISSING", f"wrap must be flagged exactly at seq {len(obs) - 1}, got {wr!r}")
    return {"sequence": list(obs), "transitions": kinds, "ok": True}


def validate_functional_run(result: TimingResult, window_count: int = DEFAULT_WINDOW_COUNT) -> dict[str, Any]:
    wraps = [i for i, f in enumerate(result.wrap_flags(window_count=window_count)) if f]
    return validate_functional_sequence(result.win_idx, wrap_events=wraps, window_count=window_count)
