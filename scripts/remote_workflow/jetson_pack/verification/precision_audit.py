"""Topic 11 round-2 precision and fidelity audit primitives (pure standard library).

This module holds the *judgement* side of the fidelity audit so that it can be unit
tested without numpy, torch or a Jetson, and so that no code path can silently relax a
historical verdict.  It deliberately has no top-level or lazy numpy/torch import: torch
objects are only ever *passed in* (duck typed) by the few call sites that already own a
torch process.

Sections
--------
1. float32 ULP distance (sign-bit-correct monotonic mapping).
2. PyTorch precision records (TF32 / AMP / environment overrides), single-interface
   enforcement and TF32 evidence classification.
3. Reference-split fidelity judgements (continuous FP32, discrete FP32, accelerated),
   mutually exclusive counting and the *no automatic exemption* classifier.
4. TensorRT engine precision audit (command / build log / layer info / engine bytes).
5. Distance-grid tracing for discrete outputs (49 x 401 Bartlett surfaces, class logits).
6. Row-by-row comparison of stored score files.

Defects of round 1 that this module corrects (each has a counter-example test that
embeds the old behaviour verbatim):

* ULP mapping used ``0x80000000 - ia`` on int64 values, so ULP(+0.0, -0.0) was
  4_294_967_296 and every cross-zero distance was inflated by 2**32.
* Discrete outputs were judged on the readout distance and a score bound only; the
  distance grid, readout reconstruction and bin jumps were never re-derived.
* A historical failure was converted into PASS (``gate_basis`` =
  ``haiqin_ieee_fp32_dual_ref``) automatically whenever the haiqin IEEE comparison passed.
* A missing or unknown ``fp32_info`` was accepted as "TF32 disabled".
* Counting used ``gate_basis != dual_ref`` as "directly passed the historical CSV", which
  folded the 24 accelerated (GPU reference) paths into the historical count.
* TensorRT build audit only looked at I/O formats and treated protected-layer requests as
  realised without mapping them onto the compiled engine.

Python >= 3.10 (Jetson runs 3.10): no ``tomllib``, no ``hashlib.file_digest``.
"""
from __future__ import annotations

import enum
import hashlib
import json
import math
import operator
import os
import re
import shlex
import struct
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from scripts.remote_workflow.jetson_pack.benchmark import iter_npy_v1_f32_rows, read_npy_v1_f32_meta

PRECISION_AUDIT_SCHEMA = "topic11-r2-precision-audit-v1"

# Thresholds frozen by the plan (appendix A.1); a unit test pins them to
# ``benchmark.FIDELITY_THRESHOLDS`` so they cannot drift apart.
DELTA_MAE_FP32_M = 0.05
CONTINUOUS_MAX_WINDOW_M = 0.50
DISCRETE_SCORE_MAX_ABS = 1.0e-4
ACCELERATED_DELTA_MAE_M = 0.50
EXPECTED_WINDOWS = 700
BARTLETT_SURFACE_SHAPE = (49, 401)


# ---------------------------------------------------------------------------
# Errors and findings
# ---------------------------------------------------------------------------
class PrecisionAuditError(Exception):
    """Base error.  ``check_id`` is the stable identifier asserted by tests."""

    check_id = "PA-GENERIC"

    def __init__(
        self,
        message: str,
        *,
        check_id: str | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        if check_id is not None:
            self.check_id = check_id
        self.detail: dict[str, Any] = dict(detail or {})


class NonFiniteUlpError(PrecisionAuditError, ValueError):
    """NaN, or Inf when ``allow_inf`` is false, was passed to an ULP function."""

    check_id = "PA-ULP-NONFINITE"


class MixedPrecisionInterfaceError(PrecisionAuditError):
    """Both the legacy ``allow_tf32`` and the ``fp32_precision`` API were used in one process."""

    check_id = "PA-API-MIX"


class Tf32EvidenceError(PrecisionAuditError):
    """TF32 state is missing, conflicting or not as required."""

    check_id = "PA-TF32-EVIDENCE"


class FidelityInputError(PrecisionAuditError, ValueError):
    """A fidelity judgement received structurally invalid input."""

    check_id = "PA-FID-INPUT"


class ExclusivityError(PrecisionAuditError):
    """A record belongs to zero or to more than one reference bucket."""

    check_id = "PA-REF-EXCL"


class AuthorExceptionError(PrecisionAuditError):
    """An author exception object is malformed or does not match the measured failure."""

    check_id = "PA-EXC-INVALID"


@dataclass(frozen=True)
class Finding:
    """One audit finding.  ``severity`` is ``FAIL`` (blocks) or ``LIMIT`` (stated limitation)."""

    check_id: str
    message: str
    severity: str = "FAIL"
    detail: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "severity": self.severity,
            "message": self.message,
            "detail": dict(self.detail),
        }


def sha256_file(path: str | Path, *, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_METRIC_KV_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.match(value) is not None


# ---------------------------------------------------------------------------
# 1. float32 ULP distance
# ---------------------------------------------------------------------------
_SIGN_BIT = 0x80000000


def float32_bits(value: float) -> int:
    """Return the IEEE-754 binary32 bit pattern of ``value`` (rounded to float32)."""
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError as exc:
        raise NonFiniteUlpError(
            f"{value!r} overflows float32", detail={"value": repr(value)}
        ) from exc


def _check_bits(bits: int, *, allow_inf: bool) -> None:
    if not isinstance(bits, int) or isinstance(bits, bool) or not 0 <= bits <= 0xFFFFFFFF:
        raise ValueError(f"not a uint32 bit pattern: {bits!r}")
    if (bits >> 23) & 0xFF == 0xFF:
        if bits & 0x7FFFFF:
            raise NonFiniteUlpError("NaN has no ULP distance", detail={"bits": hex(bits)})
        if not allow_inf:
            raise NonFiniteUlpError(
                "Inf rejected (pass allow_inf=True to measure it as the value after FLT_MAX)",
                detail={"bits": hex(bits)},
            )


def float32_ordered_key(bits: int) -> int:
    """Monotonic integer key for a float32 bit pattern.

    Negative values map to ``-(magnitude bits)`` so that -0.0 and +0.0 share key 0,
    adjacent representable values differ by exactly 1 and the order of keys equals the
    order of the floats (subnormals included).
    """
    return -(bits & 0x7FFFFFFF) if bits & _SIGN_BIT else bits


def ulp_distance_bits(a_bits: int, b_bits: int, *, allow_inf: bool = False) -> int:
    """ULP distance between two float32 bit patterns.

    * +0 vs -0 -> 0;  adjacent same-side values -> 1;
    * across zero -> (ULPs of the positive side to zero) + (ULPs of the negative side to zero);
    * subnormals are continuous with the normals;
    * NaN always raises :class:`NonFiniteUlpError`; Inf raises unless ``allow_inf`` is true
      (then Inf is the representable value one step after FLT_MAX).
    """
    _check_bits(a_bits, allow_inf=allow_inf)
    _check_bits(b_bits, allow_inf=allow_inf)
    return abs(float32_ordered_key(a_bits) - float32_ordered_key(b_bits))


def ulp_distance(a: float, b: float, *, allow_inf: bool = False) -> int:
    """float32 ULP distance between two scalars (each rounded to float32 first)."""
    return ulp_distance_bits(float32_bits(a), float32_bits(b), allow_inf=allow_inf)


def _flatten(obj: Any) -> Iterator[float]:
    if hasattr(obj, "tolist") and not isinstance(obj, (list, tuple)):
        obj = obj.tolist()
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _flatten(item)
    elif isinstance(obj, (str, bytes)):
        raise ValueError("strings are not float arrays")
    elif isinstance(obj, Iterable):
        for item in obj:
            yield from _flatten(item)
    else:
        yield obj  # type: ignore[misc]


def max_ulp(a: Any, b: Any = None, *, allow_inf: bool = False) -> int:
    """Maximum float32 ULP distance.

    ``max_ulp(a, b)`` compares two array-likes element by element (nested lists, tuples
    or anything with ``tolist()``).  ``max_ulp(pairs)`` takes one iterable of ``(x, y)``
    pairs.  Empty input and length mismatch raise ``ValueError`` (an empty comparison
    must not read as "0 ULP").
    """
    if b is None:
        pairs = [(float(x), float(y)) for x, y in a]
    else:
        fa = list(_flatten(a))
        fb = list(_flatten(b))
        if len(fa) != len(fb):
            raise ValueError(f"length mismatch: {len(fa)} vs {len(fb)}")
        pairs = list(zip(fa, fb))
    if not pairs:
        raise ValueError("max_ulp of an empty comparison is undefined")
    return max(ulp_distance(x, y, allow_inf=allow_inf) for x, y in pairs)


# ---------------------------------------------------------------------------
# 2. Precision records, single interface, TF32 evidence
# ---------------------------------------------------------------------------
API_LEGACY = "allow_tf32"
API_NEW = "fp32_precision"
API_CPU_ONLY = "cpu_only"
KNOWN_APIS = (API_LEGACY, API_NEW, API_CPU_ONLY)
ENV_OVERRIDE_KEYS = (
    "NVIDIA_TF32_OVERRIDE",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    "TORCH_ALLOW_TF32_CUDNN_OVERRIDE",
)


class Tf32Evidence(str, enum.Enum):
    PROVEN_OFF = "PROVEN_OFF"
    PROVEN_ON = "PROVEN_ON"  # known flags, at least one TF32 path enabled
    MISSING = "MISSING"
    CONFLICT = "CONFLICT"


@dataclass(frozen=True)
class PrecisionRecord:
    """Effective PyTorch precision state captured *inside* the process that computed.

    ``matmul_tf32`` / ``cudnn_tf32`` are effective booleans read back through the
    interface named in ``api`` (never through the other one).  ``None`` means the value
    was not captured and is treated as missing evidence.  ``interfaces_used`` lists every
    API interface this process touched (set or read), in first-use order.
    """

    process_role: str
    pid: int
    api: str | None
    interfaces_used: tuple[str, ...] = ()
    matmul_tf32: bool | None = None
    cudnn_tf32: bool | None = None
    cudnn_conv_tf32: bool | None = None
    cudnn_rnn_tf32: bool | None = None
    cudnn_rnn_present: bool | None = None
    amp_enabled: bool | None = None
    cuda_used: bool | None = None
    torch_version: str | None = None
    process_start_token: str | None = None
    env: Mapping[str, str | None] = field(default_factory=dict)
    claimed_tf32_off: bool | None = None  # what a free-text field (e.g. precision_actual) asserts
    kind: str | None = None
    r2_id: str | None = None
    torch_num_threads: int | None = None
    torch_num_interop_threads: int | None = None

    @property
    def cuda_available(self) -> bool | None:
        return self.cuda_used

    @property
    def process_key(self) -> tuple[int, str | None]:
        return (self.pid, self.process_start_token)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PRECISION_AUDIT_SCHEMA,
            "process_role": self.process_role,
            "pid": self.pid,
            "process_start_token": self.process_start_token,
            "api": self.api,
            "interfaces_used": list(self.interfaces_used),
            "matmul_tf32": self.matmul_tf32,
            "cudnn_tf32": self.cudnn_tf32,
            "cudnn_conv_tf32": self.cudnn_conv_tf32,
            "cudnn_rnn_tf32": self.cudnn_rnn_tf32,
            "cudnn_rnn_present": self.cudnn_rnn_present,
            "amp_enabled": self.amp_enabled,
            "cuda_used": self.cuda_used,
            "cuda_available": self.cuda_used,
            "torch_version": self.torch_version,
            "torch_num_threads": self.torch_num_threads,
            "torch_num_interop_threads": self.torch_num_interop_threads,
            "env": dict(self.env),
            "claimed_tf32_off": self.claimed_tf32_off,
            "kind": self.kind,
            "r2_id": self.r2_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PrecisionRecord":
        def _b(key: str) -> bool | None:
            value = data.get(key)
            return value if isinstance(value, bool) else None

        def _i(key: str) -> int | None:
            value = data.get(key)
            return value if isinstance(value, int) and not isinstance(value, bool) else None

        pid = data.get("pid")
        interfaces = data.get("interfaces_used") or ()
        env = data.get("env") or {}
        cuda_used = _b("cuda_used")
        if cuda_used is None:
            cuda_used = _b("cuda_available")
        return cls(
            process_role=str(data.get("process_role") or ""),
            pid=pid if isinstance(pid, int) and not isinstance(pid, bool) else -1,
            api=data.get("api") if isinstance(data.get("api"), str) else None,
            interfaces_used=tuple(str(x) for x in interfaces),
            matmul_tf32=_b("matmul_tf32"),
            cudnn_tf32=_b("cudnn_tf32"),
            cudnn_conv_tf32=_b("cudnn_conv_tf32"),
            cudnn_rnn_tf32=_b("cudnn_rnn_tf32"),
            cudnn_rnn_present=_b("cudnn_rnn_present"),
            amp_enabled=_b("amp_enabled"),
            cuda_used=cuda_used,
            torch_version=data.get("torch_version") if isinstance(data.get("torch_version"), str) else None,
            process_start_token=data.get("process_start_token")
            if isinstance(data.get("process_start_token"), str)
            else None,
            env={str(k): (None if v is None else str(v)) for k, v in dict(env).items()},
            claimed_tf32_off=_b("claimed_tf32_off"),
            kind=data.get("kind") if isinstance(data.get("kind"), str) else None,
            r2_id=data.get("r2_id") if isinstance(data.get("r2_id"), str) else None,
            torch_num_threads=_i("torch_num_threads"),
            torch_num_interop_threads=_i("torch_num_interop_threads"),
        )

    @classmethod
    def from_r1_fp32_info(cls, info: Mapping[str, Any] | None, *, process_role: str = "r1_record") -> "PrecisionRecord":
        """Adapt a round-1 ``fp32_info`` dict (no pid, no AMP).  ``None``/``{}`` stays missing."""
        if not isinstance(info, Mapping) or not info:
            return cls(process_role=process_role, pid=-1, api=None)
        api_raw = info.get("api")
        env = {k: info.get(f"env_{k}") for k in ENV_OVERRIDE_KEYS if f"env_{k}" in info}
        if isinstance(info.get("env"), Mapping):
            for k in ENV_OVERRIDE_KEYS:
                if k in info["env"] and k not in env:
                    env[k] = info["env"][k]
        common: dict[str, Any] = {
            "process_role": process_role,
            "pid": -1,
            "torch_version": info.get("torch_version") if isinstance(info.get("torch_version"), str) else None,
            "env": env,
            "cuda_used": info.get("cuda_available") if isinstance(info.get("cuda_available"), bool) else None,
            "amp_enabled": info.get("amp_enabled") if isinstance(info.get("amp_enabled"), bool) else None,
        }
        if api_raw == "cpu_fp32":
            common["cuda_used"] = False
            return cls(api=API_CPU_ONLY, interfaces_used=(API_CPU_ONLY,), **common)
        if api_raw == "allow_tf32_false":
            def _ob(key: str) -> bool | None:
                v = info.get(key)
                return v if isinstance(v, bool) else None

            return cls(
                api=API_LEGACY,
                interfaces_used=(API_LEGACY,),
                matmul_tf32=_ob("matmul_allow_tf32"),
                cudnn_tf32=_ob("cudnn_allow_tf32"),
                **common,
            )
        if api_raw == "fp32_precision_ieee":
            def _on(key: str) -> bool | None:
                v = info.get(key)
                if v == "tf32":
                    return True
                if v == "ieee":
                    return False
                return None

            has_rnn = "cudnn_rnn_fp32_precision" in info
            return cls(
                api=API_NEW,
                interfaces_used=(API_NEW,),
                matmul_tf32=_on("matmul_fp32_precision"),
                cudnn_tf32=_on("cudnn_fp32_precision"),
                cudnn_conv_tf32=_on("cudnn_conv_fp32_precision"),
                cudnn_rnn_tf32=_on("cudnn_rnn_fp32_precision") if has_rnn else None,
                cudnn_rnn_present=True if has_rnn else None,
                **common,
            )
        return cls(api=None, **common)


def select_precision_api(torch_mod: Any) -> str:
    """Pick the one interface this torch build supports, with the same rule as round 1."""
    backends = getattr(torch_mod, "backends", None)
    matmul = getattr(getattr(backends, "cuda", None), "matmul", None)
    cudnn = getattr(backends, "cudnn", None)
    if hasattr(matmul, "fp32_precision") and hasattr(cudnn, "fp32_precision"):
        return API_NEW
    return API_LEGACY


def _tf32_from_precision(value: Any) -> bool | None:
    if value == "tf32":
        return True
    if value == "ieee":
        return False
    return None  # "none"/default/unknown: not a proven state


def _read_torch_thread_counts(torch_mod: Any) -> tuple[int | None, int | None]:
    if torch_mod is None:
        return None, None
    num_threads: int | None = None
    num_interop: int | None = None
    get_threads = getattr(torch_mod, "get_num_threads", None)
    if callable(get_threads):
        try:
            num_threads = int(get_threads())
        except Exception:
            num_threads = None
    get_interop = getattr(torch_mod, "get_num_interop_threads", None)
    if callable(get_interop):
        try:
            num_interop = int(get_interop())
        except Exception:
            num_interop = None
    return num_threads, num_interop


def read_effective_precision(
    torch_mod: Any,
    api: str,
    *,
    process_role: str = "",
    pid: int | None = None,
    interfaces_used: Sequence[str] | None = None,
    process_start_token: str | None = None,
    env: Mapping[str, str | None] | None = None,
    kind: str | None = None,
    r2_id: str | None = None,
) -> PrecisionRecord:
    """Read back the effective TF32/AMP state through ``api`` only (never the other API)."""
    if api not in KNOWN_APIS:
        raise ValueError(f"api must be one of {KNOWN_APIS!r}, got {api!r}")
    resolved_pid = os.getpid() if pid is None else pid
    used = tuple(interfaces_used) if interfaces_used is not None else (api,)
    num_threads, num_interop = _read_torch_thread_counts(torch_mod)
    if api == API_CPU_ONLY:
        torch_ver = (
            str(getattr(torch_mod, "__version__", "")) or None
            if torch_mod is not None
            else None
        )
        return PrecisionRecord(
            process_role=process_role,
            pid=resolved_pid,
            api=API_CPU_ONLY,
            interfaces_used=used,
            matmul_tf32=False,
            cudnn_tf32=False,
            cudnn_conv_tf32=False,
            cudnn_rnn_tf32=False,
            cudnn_rnn_present=False,
            amp_enabled=False,
            cuda_used=False,
            torch_version=torch_ver,
            process_start_token=process_start_token,
            env=dict(env or {}),
            kind=kind,
            r2_id=r2_id,
            torch_num_threads=num_threads,
            torch_num_interop_threads=num_interop,
        )
    backends = torch_mod.backends
    matmul = backends.cuda.matmul
    cudnn = backends.cudnn
    matmul_flag: bool | None
    cudnn_flag: bool | None
    conv_flag: bool | None = None
    rnn_flag: bool | None = None
    rnn_present: bool | None = None
    if api == API_NEW:
        matmul_flag = _tf32_from_precision(getattr(matmul, "fp32_precision", None))
        cudnn_flag = _tf32_from_precision(getattr(cudnn, "fp32_precision", None))
        conv = getattr(cudnn, "conv", None)
        if conv is not None and hasattr(conv, "fp32_precision"):
            conv_flag = _tf32_from_precision(conv.fp32_precision)
        rnn = getattr(cudnn, "rnn", None)
        if rnn is not None and hasattr(rnn, "fp32_precision"):
            rnn_present = True
            rnn_flag = _tf32_from_precision(rnn.fp32_precision)
        else:
            rnn_present = False
    else:
        raw_m = getattr(matmul, "allow_tf32", None)
        raw_c = getattr(cudnn, "allow_tf32", None)
        matmul_flag = raw_m if isinstance(raw_m, bool) else None
        cudnn_flag = raw_c if isinstance(raw_c, bool) else None
    amp: bool | None
    try:
        amp = bool(torch_mod.is_autocast_enabled())
    except Exception:
        amp = None
    try:
        cuda_used: bool | None = bool(torch_mod.cuda.is_available())
    except Exception:
        cuda_used = None
    return PrecisionRecord(
        process_role=process_role,
        pid=resolved_pid,
        api=api,
        interfaces_used=used,
        matmul_tf32=matmul_flag,
        cudnn_tf32=cudnn_flag,
        cudnn_conv_tf32=conv_flag,
        cudnn_rnn_tf32=rnn_flag,
        cudnn_rnn_present=rnn_present,
        amp_enabled=amp,
        cuda_used=cuda_used,
        torch_version=str(getattr(torch_mod, "__version__", "")) or None,
        process_start_token=process_start_token,
        env=dict(env or {}),
        kind=kind,
        r2_id=r2_id,
        torch_num_threads=num_threads,
        torch_num_interop_threads=num_interop,
    )


def apply_tf32_setting(
    torch_mod: Any,
    *,
    matmul: bool | None = None,
    cudnn: bool | None = None,
    enabled: bool | None = None,
    api: str | None = None,
) -> str:
    """Set TF32 through exactly one interface and return the interface used.

    Callers may pass either ``enabled=False|True`` (sets both matmul and cudnn paths)
    or explicit ``matmul=...`` and ``cudnn=...`` booleans.

    Mixing the legacy and the new interface in one process is rejected by recent PyTorch
    builds and is ambiguous in older ones; callers must therefore route every TF32
    switch of a process through this function (or through ``disable_tf32_ieee`` when the
    same interface is selected).
    """
    if enabled is not None:
        if matmul is None:
            matmul = bool(enabled)
        if cudnn is None:
            cudnn = bool(enabled)
    if matmul is None or cudnn is None:
        raise ValueError("apply_tf32_setting requires either enabled=... or both matmul=... and cudnn=...")
    chosen = api or select_precision_api(torch_mod)
    backends = torch_mod.backends
    if chosen == API_NEW:
        backends.cuda.matmul.fp32_precision = "tf32" if matmul else "ieee"
        backends.cudnn.fp32_precision = "tf32" if cudnn else "ieee"
        conv = getattr(backends.cudnn, "conv", None)
        if conv is not None and hasattr(conv, "fp32_precision"):
            conv.fp32_precision = "tf32" if cudnn else "ieee"
        rnn = getattr(backends.cudnn, "rnn", None)
        if rnn is not None and hasattr(rnn, "fp32_precision"):
            rnn.fp32_precision = "tf32" if cudnn else "ieee"
    elif chosen == API_LEGACY:
        backends.cuda.matmul.allow_tf32 = bool(matmul)
        backends.cudnn.allow_tf32 = bool(cudnn)
    else:
        raise ValueError(f"unknown precision api {chosen!r}")
    return chosen


def tf32_paths_enabled(record: PrecisionRecord) -> tuple[str, ...]:
    out = []
    if record.matmul_tf32 is True:
        out.append("matmul")
    if record.cudnn_tf32 is True:
        out.append("cudnn")
    if record.cudnn_conv_tf32 is True:
        out.append("cudnn_conv")
    if record.cudnn_rnn_tf32 is True:
        out.append("cudnn_rnn")
    return tuple(out)


def tf32_evidence_status(record: PrecisionRecord | Mapping[str, Any] | None) -> Tf32Evidence:
    """Classify the TF32 evidence of a record.

    * ``MISSING``: no record, unknown API, or any required TF32 flag not captured (including
      ``cudnn_conv_tf32 is None`` under ``fp32_precision``, and ``cudnn_rnn_tf32 is None``
      when ``cudnn_rnn_present is True``; CPU-only records must say ``cuda_used=False``
      explicitly).
    * ``CONFLICT``: the legacy and new readbacks disagree, the record's own free-text claim
      contradicts the flags, ``NVIDIA_TF32_OVERRIDE=0`` coexists with enabled flags/overrides,
      or ``TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`` / ``TORCH_ALLOW_TF32_CUDNN_OVERRIDE=1``
      coexists with an "off" TF32 flag or claim.
    * ``PROVEN_OFF``: every captured flag is False (or CUDA was never used).
    * ``PROVEN_ON``: all flags captured and at least one TF32 path enabled.
    """
    if record is None:
        return Tf32Evidence.MISSING
    if isinstance(record, Mapping):
        record = PrecisionRecord.from_dict(record)
    if record.api not in KNOWN_APIS:
        return Tf32Evidence.MISSING
    interfaces = set(record.interfaces_used)
    if API_LEGACY in interfaces and API_NEW in interfaces:
        return Tf32Evidence.CONFLICT
    if record.api == API_CPU_ONLY or record.cuda_used is False:
        if record.cuda_used is not False:
            return Tf32Evidence.MISSING
        return Tf32Evidence.PROVEN_OFF
    flags: list[bool | None] = [record.matmul_tf32, record.cudnn_tf32]
    if record.api == API_NEW:
        flags.append(record.cudnn_conv_tf32)
        if record.cudnn_rnn_present is True or record.cudnn_rnn_tf32 is not None:
            flags.append(record.cudnn_rnn_tf32)
    elif record.cudnn_rnn_tf32 is not None:
        flags.append(record.cudnn_rnn_tf32)
    if any(flag is None for flag in flags):
        return Tf32Evidence.MISSING
    on = any(flag is True for flag in flags)

    env_nvidia = record.env.get("NVIDIA_TF32_OVERRIDE")
    env_cublas = record.env.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")
    env_cudnn = record.env.get("TORCH_ALLOW_TF32_CUDNN_OVERRIDE")
    env_nvidia_off = str(env_nvidia).strip() == "0" if env_nvidia is not None else False
    env_cublas_on = str(env_cublas).strip() == "1" if env_cublas is not None else False
    env_cudnn_on = str(env_cudnn).strip() == "1" if env_cudnn is not None else False

    if env_nvidia_off and (on or env_cublas_on or env_cudnn_on):
        return Tf32Evidence.CONFLICT
    if env_cublas_on and (record.matmul_tf32 is False or not on):
        return Tf32Evidence.CONFLICT
    if env_cudnn_on and (
        record.cudnn_tf32 is False
        or record.cudnn_conv_tf32 is False
        or record.cudnn_rnn_tf32 is False
        or not on
    ):
        return Tf32Evidence.CONFLICT
    if record.claimed_tf32_off is True and (on or env_cublas_on or env_cudnn_on):
        return Tf32Evidence.CONFLICT
    if record.claimed_tf32_off is False and not on:
        return Tf32Evidence.CONFLICT
    return Tf32Evidence.PROVEN_ON if on else Tf32Evidence.PROVEN_OFF


def require_single_precision_interface(records: Iterable[PrecisionRecord]) -> dict[tuple[int, str | None], str]:
    """Reject any process that used more than one PyTorch precision interface.

    Returns ``{process_key: interface}`` for the accepted processes.  Records whose
    ``api`` is unknown count as missing evidence and raise ``Tf32EvidenceError``.
    """
    by_process: dict[tuple[int, str | None], set[str]] = {}
    for rec in records:
        if rec.api not in KNOWN_APIS:
            raise Tf32EvidenceError(
                f"record of {rec.process_role!r} (pid {rec.pid}) has no recognised precision API",
                check_id="PA-TF32-MISSING",
                detail={"pid": rec.pid, "api": rec.api},
            )
        used = by_process.setdefault(rec.process_key, set())
        used.add(rec.api)
        used.update(x for x in rec.interfaces_used if x in KNOWN_APIS)
    accepted: dict[tuple[int, str | None], str] = {}
    for key, used in sorted(by_process.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
        gpu_used = used - {API_CPU_ONLY}
        if len(gpu_used) > 1:
            raise MixedPrecisionInterfaceError(
                f"process {key} used both {sorted(gpu_used)} precision interfaces",
                detail={"process_key": list(key), "interfaces": sorted(gpu_used)},
            )
        accepted[key] = next(iter(gpu_used)) if gpu_used else API_CPU_ONLY
    return accepted


def audit_precision_record(
    record: PrecisionRecord | Mapping[str, Any] | None,
    *,
    expect_tf32_off: bool = True,
    require_amp_off: bool = True,
) -> list[Finding]:
    """Findings for one record under the strict IEEE-FP32 expectation (empty list = pass)."""
    findings: list[Finding] = []
    if record is None:
        return [Finding("PA-TF32-MISSING", "no precision record for this process")]
    rec = PrecisionRecord.from_dict(record) if isinstance(record, Mapping) else record
    status = tf32_evidence_status(rec)
    if status is Tf32Evidence.MISSING:
        findings.append(Finding("PA-TF32-MISSING", "TF32 effective state not captured", detail=rec.to_dict()))
    elif status is Tf32Evidence.CONFLICT:
        findings.append(Finding("PA-TF32-CONFLICT", "TF32 evidence is self-contradictory", detail=rec.to_dict()))
    elif expect_tf32_off and status is Tf32Evidence.PROVEN_ON:
        findings.append(
            Finding(
                "PA-TF32-ON",
                f"TF32 enabled on {list(tf32_paths_enabled(rec))} where IEEE FP32 is required",
                detail=rec.to_dict(),
            )
        )
    if require_amp_off:
        if rec.api == API_CPU_ONLY and rec.amp_enabled is None:
            pass  # CPU-only: autocast is not part of the CUDA kernels audited here
        elif rec.amp_enabled is None:
            findings.append(Finding("PA-AMP-MISSING", "AMP/autocast state not captured", detail=rec.to_dict()))
        elif rec.amp_enabled:
            findings.append(Finding("PA-AMP-ON", "autocast enabled where IEEE FP32 is required", detail=rec.to_dict()))
    return findings


# ---------------------------------------------------------------------------
# 3. Reference-split fidelity judgements
# ---------------------------------------------------------------------------
class GateBasis(str, enum.Enum):
    """``gate_basis`` values as they appear in round 1 (``benchmark.runner``/summary)."""

    HISTORICAL_CSV = "historical_csv"
    HAIQIN_IEEE_FP32_DUAL_REF = "haiqin_ieee_fp32_dual_ref"
    JETSON_GPU_NATIVE_FP32 = "jetson_gpu_native_fp32"


def parse_gate_basis(value: Any) -> GateBasis:
    try:
        return GateBasis(value)
    except ValueError as exc:
        raise FidelityInputError(
            f"unknown gate_basis {value!r}", check_id="PA-FID-GATE-BASIS", detail={"value": repr(value)}
        ) from exc


class FidelityStatus(str, enum.Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    PASS_UNDER_EXCEPTION = "PASS_UNDER_EXCEPTION"


class CountBucket(str, enum.Enum):
    """Mutually exclusive counting buckets (every record falls in exactly one)."""

    HISTORICAL_PASS = "historical_pass"
    HISTORICAL_FAIL_SUPPLEMENTARY_PASS = "historical_fail_supplementary_pass"
    HISTORICAL_FAIL_SUPPLEMENTARY_NOT_PASS = "historical_fail_supplementary_not_pass"
    HISTORICAL_FAIL_AUTHOR_EXCEPTION = "historical_fail_author_exception"
    GPU_REFERENCE_PASS = "gpu_reference_pass"
    GPU_REFERENCE_FAIL = "gpu_reference_fail"


def quantile_r7(values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile (Hyndman-Fan type 7)."""
    if not values:
        raise ValueError("quantile of empty data")
    ordered = sorted(values)
    h = (len(ordered) - 1) * q
    lo = int(math.floor(h))
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (h - lo) * (ordered[hi] - ordered[lo])


@dataclass(frozen=True)
class RefVerdict:
    """Verdict against one reference.  Metrics are in metres; ``extra`` carries details."""

    reference: str  # historical_csv | haiqin_ieee_fp32 | jetson_gpu_native_fp32
    status: str  # PASS | FAIL
    n_windows: int
    metrics: Mapping[str, float | None]
    failed_checks: tuple[str, ...] = ()
    reference_sha256: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference,
            "status": self.status,
            "n_windows": self.n_windows,
            "metrics": dict(self.metrics),
            "failed_checks": list(self.failed_checks),
            "reference_sha256": self.reference_sha256,
            "extra": dict(self.extra),
        }


def _as_float_list(values: Any, name: str) -> list[float]:
    out = [float(x) for x in _flatten(values)]
    return out


def _window_stats(
    pred_km: Sequence[float],
    ref_km: Sequence[float],
    true_km: Sequence[float],
    *,
    expected_windows: int,
) -> dict[str, Any]:
    """MAE of each series against the truth, then their difference (km -> m converted once)."""
    n = len(pred_km)
    if not (len(ref_km) == n == len(true_km)):
        raise FidelityInputError(
            f"series lengths differ: pred={len(pred_km)} ref={len(ref_km)} true={len(true_km)}",
            check_id="PA-FID-WINDOWS",
        )
    if n != expected_windows:
        raise FidelityInputError(
            f"expected exactly {expected_windows} windows, got {n}",
            check_id="PA-FID-WINDOWS",
            detail={"expected": expected_windows, "actual": n},
        )
    for series_name, series in (("pred", pred_km), ("ref", ref_km), ("true", true_km)):
        if not all(math.isfinite(x) for x in series):
            return {"finite": False, "n": n, "bad_series": series_name}
    err_pred_m = [abs(p - t) * 1000.0 for p, t in zip(pred_km, true_km)]
    err_ref_m = [abs(r - t) * 1000.0 for r, t in zip(ref_km, true_km)]
    signed_diff_m = [(p - r) * 1000.0 for p, r in zip(pred_km, ref_km)]
    diff_m = [abs(x) for x in signed_diff_m]
    mae_pred = math.fsum(err_pred_m) / n
    mae_ref = math.fsum(err_ref_m) / n
    worst = max(range(n), key=diff_m.__getitem__)
    return {
        "finite": True,
        "n": n,
        "mae_pred_m": mae_pred,
        "mae_ref_m": mae_ref,
        "signed_delta_mae_m": mae_pred - mae_ref,
        "delta_mae_m": abs(mae_pred - mae_ref),
        "rmse_pred_m": math.sqrt(math.fsum(e * e for e in err_pred_m) / n),
        "p99_win_diff_m": quantile_r7(diff_m, 0.99),
        "max_win_diff_m": diff_m[worst],
        "worst_window_idx": worst,
        "worst_window_signed_diff_m": signed_diff_m[worst],
        "diff_m": diff_m,
    }


def _public_metrics(stats: Mapping[str, Any]) -> dict[str, float | None]:
    keys = (
        "mae_pred_m",
        "mae_ref_m",
        "signed_delta_mae_m",
        "delta_mae_m",
        "rmse_pred_m",
        "p99_win_diff_m",
        "max_win_diff_m",
        "worst_window_signed_diff_m",
    )
    return {k: (stats.get(k) if stats.get("finite") else None) for k in keys}


def judge_continuous_fp32(
    pred_km: Any,
    ref_km: Any,
    true_km: Any,
    *,
    reference: str = "historical_csv",
    reference_sha256: str | None = None,
    expected_windows: int = EXPECTED_WINDOWS,
) -> RefVerdict:
    """Continuous FP32: |dMAE| <= 0.05 m and max per-window difference <= 0.50 m."""
    stats = _window_stats(
        _as_float_list(pred_km, "pred"),
        _as_float_list(ref_km, "ref"),
        _as_float_list(true_km, "true"),
        expected_windows=expected_windows,
    )
    if not stats["finite"]:
        return RefVerdict(
            reference, "FAIL", stats["n"], _public_metrics(stats), ("FID-NONFINITE",), reference_sha256,
            {"bad_series": stats["bad_series"]},
        )
    failed = []
    if stats["delta_mae_m"] > DELTA_MAE_FP32_M:
        failed.append("FID-CONT-DMAE")
    if stats["max_win_diff_m"] > CONTINUOUS_MAX_WINDOW_M:
        failed.append("FID-CONT-MAXWIN")
    return RefVerdict(
        reference,
        "FAIL" if failed else "PASS",
        stats["n"],
        _public_metrics(stats),
        tuple(failed),
        reference_sha256,
        {"worst_window_idx": stats["worst_window_idx"]},
    )


def judge_accelerated(
    pred_km: Any,
    gpu_ref_km: Any,
    true_km: Any,
    *,
    reference_sha256: str | None = None,
    expected_windows: int = EXPECTED_WINDOWS,
) -> RefVerdict:
    """Accelerated path vs same-weights GPU FP32: |dMAE| <= 0.50 m; window diffs only reported."""
    stats = _window_stats(
        _as_float_list(pred_km, "pred"),
        _as_float_list(gpu_ref_km, "ref"),
        _as_float_list(true_km, "true"),
        expected_windows=expected_windows,
    )
    ref = "jetson_gpu_native_fp32"
    if not stats["finite"]:
        return RefVerdict(ref, "FAIL", stats["n"], _public_metrics(stats), ("FID-NONFINITE",), reference_sha256,
                          {"bad_series": stats["bad_series"]})
    diffs = stats["diff_m"]
    distribution = {
        "p50_m": quantile_r7(diffs, 0.50),
        "p90_m": quantile_r7(diffs, 0.90),
        "p99_m": quantile_r7(diffs, 0.99),
        "max_m": max(diffs),
        "count_gt_1m": sum(1 for d in diffs if d > 1.0),
        "note": "per-window differences are reported as a distribution only; no per-window gate",
    }
    failed = ["FID-ACC-DMAE"] if stats["delta_mae_m"] > ACCELERATED_DELTA_MAE_M else []
    return RefVerdict(
        ref,
        "FAIL" if failed else "PASS",
        stats["n"],
        _public_metrics(stats),
        tuple(failed),
        reference_sha256,
        {"window_diff_distribution": distribution, "worst_window_idx": stats["worst_window_idx"]},
    )


@dataclass(frozen=True)
class ScoreTensor:
    """C-order float tensor held as ``shape`` + flat list (pure Python, no numpy)."""

    shape: tuple[int, ...]
    flat: Sequence[float]

    def __post_init__(self) -> None:
        total = 1
        for dim in self.shape:
            total *= int(dim)
        if len(self.flat) != total:
            raise FidelityInputError(
                f"score tensor has {len(self.flat)} values for shape {tuple(self.shape)}",
                check_id="FID-DISC-SHAPE",
            )

    @classmethod
    def from_array(cls, arr: Any) -> "ScoreTensor":
        """Duck-typed adapter for numpy-like arrays (``shape`` and ``reshape(-1).tolist()``)."""
        shape = tuple(int(d) for d in arr.shape)
        return cls(shape, arr.reshape(-1).tolist())

    @classmethod
    def from_nested(cls, nested: Any) -> "ScoreTensor":
        shape: list[int] = []
        probe = nested
        while isinstance(probe, (list, tuple)):
            shape.append(len(probe))
            probe = probe[0] if probe else None
        return cls(tuple(shape), [float(x) for x in _flatten(nested)])


def _window_block(tensor: ScoreTensor, index: int) -> Sequence[float]:
    per = len(tensor.flat) // tensor.shape[0]
    return tensor.flat[index * per : (index + 1) * per]


def _argmax(block: Sequence[float]) -> int:
    best = 0
    best_val = block[0]
    for i in range(1, len(block)):
        if block[i] > best_val:  # strict: ties keep the lowest index like numpy
            best, best_val = i, block[i]
    return best


def _top1_top2_margin(block: Sequence[float]) -> float:
    first = second = -math.inf
    for value in block:
        if value > first:
            first, second = value, first
        elif value > second:
            second = value
    return first - second


def reconstruct_discrete_readout(
    scores: ScoreTensor,
    grid_km: Sequence[float],
    *,
    surface_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Reconstruct per-window discrete readout from pre-argmax logits or Bartlett surface.

    For 2-D class logits ``[W, K]``, ``range_idx == flat_idx`` and ``depth_idx`` is ``None``.
    For 3-D Bartlett ambiguity surfaces ``[W, D, R]`` (e.g. ``[700, 49, 401]``), the
    flattened argmax over ``D * R`` is decomposed via ``divmod(flat_idx, R)`` to match
    ``SplitBartlettRunner.compute_surface_on_device``.
    """
    grid = [float(g) for g in grid_km]
    if not grid or not all(math.isfinite(g) for g in grid):
        raise FidelityInputError("grid_km must be non-empty and finite", check_id="FID-DISC-GRID")
    if not scores.shape or scores.shape[0] <= 0:
        raise FidelityInputError(f"invalid score tensor shape {scores.shape}", check_id="FID-DISC-SHAPE")
    n_windows = scores.shape[0]
    if surface_shape is not None:
        n_depth, n_range = int(surface_shape[0]), int(surface_shape[1])
        expected_shape: tuple[int, ...] = (n_windows, n_depth, n_range)
    else:
        n_range = len(grid)
        expected_shape = (n_windows, n_range)
    if tuple(scores.shape) != expected_shape:
        raise FidelityInputError(
            f"score shape {tuple(scores.shape)} != expected {expected_shape}",
            check_id="FID-DISC-SHAPE",
        )
    if len(grid) != n_range:
        raise FidelityInputError(
            f"grid_km length {len(grid)} != range axis {n_range}",
            check_id="FID-DISC-GRID",
        )
    if not all(math.isfinite(x) for x in scores.flat):
        raise FidelityInputError("score tensor contains non-finite values", check_id="FID-NONFINITE")

    flat_argmax: list[int] = []
    range_idx: list[int] = []
    depth_idx: list[int] | None = [] if surface_shape is not None else None
    pred_km: list[float] = []
    margins: list[float] = []
    for w in range(n_windows):
        block = _window_block(scores, w)
        idx = _argmax(block)
        d_i, r_i = divmod(idx, n_range)
        flat_argmax.append(idx)
        range_idx.append(r_i)
        if depth_idx is not None:
            depth_idx.append(d_i)
        pred_km.append(grid[r_i])
        margins.append(_top1_top2_margin(block))
    return {
        "shape": list(scores.shape),
        "n_windows": n_windows,
        "n_range": n_range,
        "flat_argmax": flat_argmax,
        "range_idx": range_idx,
        "depth_idx": depth_idx,
        "pred_km": pred_km,
        "top1_top2_margin": margins,
    }


def judge_discrete_fp32(
    pred_km: Any,
    ref_km: Any,
    true_km: Any,
    scores: ScoreTensor,
    ref_scores: ScoreTensor,
    *,
    grid_km: Sequence[float],
    ref_grid_km: Sequence[float] | None = None,
    surface_shape: tuple[int, int] | None = None,
    expected_windows: int = EXPECTED_WINDOWS,
    reference: str = "historical_csv",
    reference_sha256: str | None = None,
    recon_tol_km: float = 1.0e-8,
    grid_tol_km: float = 1.0e-9,
) -> RefVerdict:
    """Discrete FP32 judgement with independent reconstruction of the readout.

    Gates (all must hold): |dMAE| <= 0.05 m on the readout distances; every score element
    within 1e-4 of the same-weights reference; score tensors have the expected shape
    (``[700, K]`` for class logits, ``[700, 49, 401]`` for a Bartlett surface given
    ``surface_shape=(49, 401)``); the distance grid equals the reference grid; the readout
    distance recomputed as ``grid[argmax(scores)]`` equals the reported prediction (and the
    reference readout equals the reference prediction).  Bin flips, jump sizes and the
    first/second place margin of each flipped window are always reported.

    Surface convention (round 1): flat index = depth_idx * n_range + range_idx.
    """
    pred = _as_float_list(pred_km, "pred")
    ref = _as_float_list(ref_km, "ref")
    true = _as_float_list(true_km, "true")
    stats = _window_stats(pred, ref, true, expected_windows=expected_windows)
    grid = [float(g) for g in grid_km]
    rgrid = [float(g) for g in (ref_grid_km if ref_grid_km is not None else grid_km)]
    failed: list[str] = []
    extra: dict[str, Any] = {"score_shape": list(scores.shape), "ref_score_shape": list(ref_scores.shape)}
    if surface_shape is not None:
        n_depth, n_range = surface_shape
        expected_shape = (expected_windows, n_depth, n_range)
    else:
        n_range = len(grid)
        expected_shape = (expected_windows, len(grid))
    extra["expected_score_shape"] = list(expected_shape)
    if tuple(scores.shape) != expected_shape or tuple(ref_scores.shape) != expected_shape:
        failed.append("FID-DISC-SHAPE")
    if not grid or not rgrid or len(grid) != n_range or len(rgrid) != n_range:
        failed.append("FID-DISC-GRID")
    elif not all(math.isfinite(g) for g in grid) or not all(math.isfinite(g) for g in rgrid):
        failed.append("FID-DISC-GRID")
        failed.append("FID-NONFINITE")
    else:
        grid_max_diff = max((abs(a - b) for a, b in zip(grid, rgrid)), default=0.0)
        extra["grid_max_abs_diff_km"] = grid_max_diff
        if grid_max_diff > grid_tol_km:
            failed.append("FID-DISC-GRID")
    if not stats["finite"]:
        failed.append("FID-NONFINITE")
        return RefVerdict(reference, "FAIL", stats["n"], _public_metrics(stats), tuple(dict.fromkeys(failed)),
                          reference_sha256, extra)
    if "FID-DISC-SHAPE" in failed or "FID-DISC-GRID" in failed:
        # cannot reconstruct anything meaningful on a wrong tensor/grid geometry
        if stats["delta_mae_m"] > DELTA_MAE_FP32_M:
            failed.append("FID-DISC-DMAE")
        return RefVerdict(reference, "FAIL", stats["n"], _public_metrics(stats), tuple(dict.fromkeys(failed)),
                          reference_sha256, extra)
    if not all(math.isfinite(x) for x in scores.flat) or not all(math.isfinite(x) for x in ref_scores.flat):
        failed.append("FID-NONFINITE")
        return RefVerdict(reference, "FAIL", stats["n"], _public_metrics(stats), tuple(failed), reference_sha256, extra)

    if stats["delta_mae_m"] > DELTA_MAE_FP32_M:
        failed.append("FID-DISC-DMAE")
    max_score = max(abs(a - b) for a, b in zip(scores.flat, ref_scores.flat))
    extra["max_score_abs_diff"] = max_score
    if max_score > DISCRETE_SCORE_MAX_ABS:
        failed.append("FID-DISC-SCORE")

    flips: list[dict[str, Any]] = []
    range_flips = 0
    depth_flips = 0
    max_jump_bins = 0
    max_jump_m = 0.0
    recon_pred_err = 0.0
    recon_ref_err = 0.0
    inconsistent = False
    for w in range(expected_windows):
        block_a = _window_block(scores, w)
        block_b = _window_block(ref_scores, w)
        ia = _argmax(block_a)
        ib = _argmax(block_b)
        da, ra = divmod(ia, n_range)
        db, rb = divmod(ib, n_range)
        recon_pred_err = max(recon_pred_err, abs(grid[ra] - pred[w]))
        recon_ref_err = max(recon_ref_err, abs(rgrid[rb] - ref[w]))
        if ra != rb:
            range_flips += 1
        if surface_shape is not None and da != db:
            depth_flips += 1
        if ia != ib:
            margin = _top1_top2_margin(block_b)
            jump_bins = abs(ra - rb)
            jump_m = abs(grid[ra] - rgrid[rb]) * 1000.0
            max_jump_bins = max(max_jump_bins, jump_bins)
            max_jump_m = max(max_jump_m, jump_m)
            if margin > 2.0 * DISCRETE_SCORE_MAX_ABS + 1e-12 and max_score <= DISCRETE_SCORE_MAX_ABS:
                inconsistent = True
            flip_row: dict[str, Any] = {
                "window": w,
                "pred_flat_idx": ia,
                "ref_flat_idx": ib,
                "pred_range_idx": ra,
                "ref_range_idx": rb,
                "jump_bins": jump_bins,
                "jump_m": jump_m,
                "ref_top1_top2_margin": margin,
            }
            if surface_shape is not None:
                flip_row["pred_depth_idx"] = da
                flip_row["ref_depth_idx"] = db
            flips.append(flip_row)
    extra.update(
        {
            "argmax_flip_count": len(flips),
            "range_flip_count": range_flips,
            "depth_flip_count": depth_flips,
            "max_jump_bins": max_jump_bins,
            "max_jump_m": max_jump_m,
            "recon_pred_max_err_km": recon_pred_err,
            "recon_ref_max_err_km": recon_ref_err,
            "flip_windows": flips[:50],
        }
    )
    if recon_pred_err > recon_tol_km or recon_ref_err > recon_tol_km:
        failed.append("FID-DISC-PRED-RECON")
    if inconsistent:
        failed.append("FID-DISC-FLIP-INCONSISTENT")
    return RefVerdict(
        reference,
        "FAIL" if failed else "PASS",
        stats["n"],
        {**_public_metrics(stats), "max_score_abs_diff": max_score},
        tuple(dict.fromkeys(failed)),
        reference_sha256,
        extra,
    )


@dataclass(frozen=True)
class ReferenceJudgement:
    """Three judgement columns kept side by side (never merged into one)."""

    historical: RefVerdict | None = None
    ieee: RefVerdict | None = None
    gpu: RefVerdict | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "historical": self.historical.to_dict() if self.historical else None,
            "ieee": self.ieee.to_dict() if self.ieee else None,
            "gpu": self.gpu.to_dict() if self.gpu else None,
        }


_FORBIDDEN_AUTHOR_IDENTITIES = frozenset(
    {"auto", "automated", "script", "agent", "bot", "system", "bundle_manifest", "pipeline", "ci"}
)


@dataclass(frozen=True)
class AuthorException:
    """A human decision accepting a supplementary-reference result for named assets.

    Unified schema shared with ``dispatch.plan`` and ``analysis.summary``:
    canonical fields ``(exception_id, decided_date, asset_ids, backends, reference_sha256,
    original_failure, rationale, scope, authored_by, origin="author_manual")``.

    Must be written by the author for a specific decision date.  Scripts never build
    this object; ``author_exception_from_mapping`` rejects automated origins or
    script-generated flags.  The historical failure is preserved: applying the exception
    yields ``PASS_UNDER_EXCEPTION`` and the original failed checks stay on the
    classification.
    """

    exception_id: str
    decided_date: str
    asset_ids: tuple[str, ...]
    backends: tuple[str, ...]
    reference_sha256: str
    original_failure: Mapping[str, float] | str
    rationale: str
    scope: str
    authored_by: str
    origin: str = "author_manual"

    def __post_init__(self) -> None:
        def bad(msg: str, check: str = "PA-EXC-INVALID") -> AuthorExceptionError:
            return AuthorExceptionError(msg, check_id=check)

        if self.origin != "author_manual":
            raise bad(
                f"exception origin must be 'author_manual', got {self.origin!r} "
                "(automated origins and scripts may not generate exceptions)",
                "PA-EXC-ORIGIN",
            )
        for name in ("exception_id", "rationale", "scope", "authored_by"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise bad(f"{name} must be a non-empty string")
        if self.authored_by.strip().lower() in _FORBIDDEN_AUTHOR_IDENTITIES:
            raise bad(
                f"authored_by={self.authored_by!r} looks automated; exceptions must be authored by a human",
                "PA-EXC-ORIGIN",
            )
        if not isinstance(self.decided_date, str) or not _ISO_DATE_RE.match(self.decided_date):
            raise bad(f"decided_date must be YYYY-MM-DD, got {self.decided_date!r}", "PA-EXC-DATE")
        try:
            decided = date.fromisoformat(self.decided_date)
        except (TypeError, ValueError) as exc:
            raise bad(f"decided_date must be a valid ISO date, got {self.decided_date!r}", "PA-EXC-DATE") from exc
        if decided > date.today():
            raise bad("decided_date is in the future", "PA-EXC-DATE")
        if (
            not self.asset_ids
            or "*" in self.asset_ids
            or not all(isinstance(a, str) and bool(a.strip()) for a in self.asset_ids)
        ):
            raise bad("asset_ids must name at least one non-blank, non-wildcard asset")
        if (
            not self.backends
            or "*" in self.backends
            or not all(isinstance(b, str) and bool(b.strip()) for b in self.backends)
        ):
            raise bad("backends must be an explicit non-blank, non-wildcard list")
        if not _is_sha256(self.reference_sha256):
            raise bad("reference_sha256 must be a lowercase 64-hex sha256 digest", "PA-EXC-REFERENCE")
        if isinstance(self.original_failure, Mapping):
            if not self.original_failure:
                raise bad("original_failure must record the failing metric values", "PA-EXC-ORIGINAL")
            for key, value in self.original_failure.items():
                if not isinstance(key, str) or not key.strip():
                    raise bad("original_failure keys must be non-empty strings", "PA-EXC-ORIGINAL")
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    raise bad(f"original_failure[{key!r}] must be a finite number", "PA-EXC-ORIGINAL")
        elif isinstance(self.original_failure, str):
            if not self.original_failure.strip():
                raise bad("original_failure string must be non-empty", "PA-EXC-ORIGINAL")
        else:
            raise bad("original_failure must be a non-empty metric mapping or non-empty string", "PA-EXC-ORIGINAL")

    def to_dict(self) -> dict[str, Any]:
        orig: Any = (
            {str(k): float(v) for k, v in self.original_failure.items()}
            if isinstance(self.original_failure, Mapping)
            else self.original_failure
        )
        return {
            "exception_id": self.exception_id,
            "decided_date": self.decided_date,
            "asset_ids": list(self.asset_ids),
            "backends": list(self.backends),
            "reference_sha256": self.reference_sha256,
            "original_failure": orig,
            "rationale": self.rationale,
            "scope": self.scope,
            "authored_by": self.authored_by,
            "origin": self.origin,
        }


_EXCEPTION_FIELDS = frozenset({
    "exception_id", "decided_date", "asset_ids", "backends", "reference_sha256",
    "original_failure", "rationale", "scope", "authored_by", "origin",
})
_EXCEPTION_ALIASES: Mapping[str, str] = {
    "date": "decided_date",
    "asset": "asset_ids",
    "original_failure_value": "original_failure",
    "reason": "rationale",
    "approved_by": "authored_by",
}
_EXCEPTION_ALLOWED_KEYS = _EXCEPTION_FIELDS | frozenset(_EXCEPTION_ALIASES)


def _normalise_str_sequence(value: Any, field_name: str, *, allow_scalar_str: bool = False) -> tuple[str, ...]:
    if isinstance(value, str):
        if allow_scalar_str:
            return (value,)
        raise AuthorExceptionError(
            f"{field_name} must be a list/tuple of strings, not a bare string",
            check_id="PA-EXC-INVALID",
        )
    if isinstance(value, (bytes, bytearray)) or not isinstance(value, (list, tuple)):
        raise AuthorExceptionError(
            f"{field_name} must be a list/tuple of strings",
            check_id="PA-EXC-INVALID",
        )
    return tuple(value)


def author_exception_from_mapping(data: Mapping[str, Any]) -> AuthorException:
    """Build an :class:`AuthorException` from an author-written JSON mapping.

    Accepts canonical fields as well as ``dispatch.plan`` aliases (``date``, ``asset``
    [single str -> 1-element tuple], ``original_failure_value``, ``reason``,
    ``approved_by``, and ``origin="author"`` normalized to ``"author_manual"``).
    Strictly rejects automated origins, script-generated markers, unknown fields,
    blank strings, and non-64-hex ``reference_sha256``.
    """
    if not isinstance(data, Mapping):
        raise AuthorExceptionError("exception must be a JSON object/mapping", check_id="PA-EXC-INVALID")
    if data.get("auto_generated") or data.get("generated_by_script"):
        raise AuthorExceptionError("exception marked as script-generated", check_id="PA-EXC-ORIGIN")
    if "generated_by" in data:
        raise AuthorExceptionError("exception contains script generation marker 'generated_by'", check_id="PA-EXC-ORIGIN")
    unknown = set(data) - _EXCEPTION_ALLOWED_KEYS
    if unknown:
        raise AuthorExceptionError(f"unknown exception fields {sorted(unknown)}", check_id="PA-EXC-INVALID")

    def _resolve(canonical: str, alias: str | None = None) -> Any:
        has_c = canonical in data
        has_a = alias is not None and alias in data
        if has_c and has_a:
            c_val, a_val = data[canonical], data[alias]  # type: ignore[index]
            if canonical == "asset_ids":
                c_norm = _normalise_str_sequence(c_val, canonical, allow_scalar_str=False)
                a_norm = _normalise_str_sequence(a_val, alias, allow_scalar_str=True)  # type: ignore[arg-type]
                if c_norm != a_norm:
                    raise AuthorExceptionError(
                        f"conflicting canonical {canonical!r} and alias {alias!r}",
                        check_id="PA-EXC-INVALID",
                    )
                return c_norm
            if c_val != a_val:
                raise AuthorExceptionError(
                    f"conflicting canonical {canonical!r} and alias {alias!r}",
                    check_id="PA-EXC-INVALID",
                )
            return c_val
        if has_c:
            val = data[canonical]
            if canonical == "asset_ids":
                return _normalise_str_sequence(val, canonical, allow_scalar_str=False)
            return val
        if has_a:
            val = data[alias]  # type: ignore[index]
            if canonical == "asset_ids":
                return _normalise_str_sequence(val, alias, allow_scalar_str=True)  # type: ignore[arg-type]
            return val
        raise AuthorExceptionError(f"missing exception field {canonical!r}", check_id="PA-EXC-INVALID")

    if "origin" in data:
        raw_origin = data["origin"]
        if raw_origin == "author":
            origin = "author_manual"
        elif raw_origin == "author_manual":
            origin = "author_manual"
        else:
            raise AuthorExceptionError(
                f"invalid exception origin {raw_origin!r}; only 'author_manual' (or alias 'author') is permitted",
                check_id="PA-EXC-ORIGIN",
            )
    else:
        origin = "author_manual"

    raw_orig_failure = _resolve("original_failure", "original_failure_value")
    orig_failure: Any = dict(raw_orig_failure) if isinstance(raw_orig_failure, Mapping) else raw_orig_failure

    return AuthorException(
        exception_id=_resolve("exception_id"),
        decided_date=_resolve("decided_date", "date"),
        asset_ids=_resolve("asset_ids", "asset"),
        backends=_normalise_str_sequence(_resolve("backends"), "backends", allow_scalar_str=False),
        reference_sha256=_resolve("reference_sha256"),
        original_failure=orig_failure,
        rationale=_resolve("rationale", "reason"),
        scope=_resolve("scope"),
        authored_by=_resolve("authored_by", "approved_by"),
        origin=origin,
    )


@dataclass(frozen=True)
class FidelityClassification:
    config_id: str
    backend: str
    gate_basis: GateBasis
    status: FidelityStatus
    original_status: str  # the unmodified primary verdict ("PASS"/"FAIL")
    original_failed_checks: tuple[str, ...]
    bucket: CountBucket
    judgement: ReferenceJudgement
    exception_id: str | None = None
    precision_findings: tuple[Finding, ...] = ()
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "backend": self.backend,
            "gate_basis": self.gate_basis.value,
            "status": self.status.value,
            "original_status": self.original_status,
            "original_failed_checks": list(self.original_failed_checks),
            "bucket": self.bucket.value,
            "judgement": self.judgement.to_dict(),
            "exception_id": self.exception_id,
            "precision_findings": [f.to_dict() for f in self.precision_findings],
            "notes": list(self.notes),
        }


CPU_BACKENDS = frozenset({"cpu_fp32"})
EXCEPTION_NOT_BEFORE = "2026-12-15"  # round-2 start; exceptions are never back-dated


def _original_failure_metrics(exc: AuthorException) -> dict[str, float]:
    if isinstance(exc.original_failure, Mapping):
        return {str(k): float(v) for k, v in exc.original_failure.items()}
    matches = _METRIC_KV_RE.findall(exc.original_failure)
    if not matches:
        raise AuthorExceptionError(
            f"exception {exc.exception_id} original_failure string lacks measurable key=value metric(s)",
            check_id="PA-EXC-ORIGINAL",
        )
    out: dict[str, float] = {}
    for key, raw_num in matches:
        val = float(raw_num)
        if not math.isfinite(val):
            raise AuthorExceptionError(
                f"exception {exc.exception_id} original_failure[{key!r}] is not finite",
                check_id="PA-EXC-ORIGINAL",
            )
        out[key] = val
    return out


def _check_exception_applicable(
    exc: AuthorException,
    config_id: str,
    backend: str,
    historical: RefVerdict,
    ieee: RefVerdict | None,
    not_before: str,
) -> tuple[bool, str]:
    """Return (applies, note).  Raises when the object contradicts the measured data."""
    if date.fromisoformat(exc.decided_date) < date.fromisoformat(not_before):
        raise AuthorExceptionError(
            f"exception {exc.exception_id} dated {exc.decided_date} is earlier than {not_before} (no back-dating)",
            check_id="PA-EXC-DATE",
        )
    if config_id not in exc.asset_ids or backend not in exc.backends:
        return False, f"exception {exc.exception_id} does not cover {config_id}/{backend}"
    if ieee is None or not ieee.passed:
        return False, f"exception {exc.exception_id} needs a passing supplementary reference"
    if ieee.reference_sha256 != exc.reference_sha256:
        raise AuthorExceptionError(
            f"exception {exc.exception_id} reference hash does not match the supplementary reference used",
            check_id="PA-EXC-REFERENCE",
            detail={"exception": exc.reference_sha256, "used": ieee.reference_sha256},
        )
    recorded_metrics = _original_failure_metrics(exc)
    for key, recorded in recorded_metrics.items():
        measured = historical.metrics.get(key)
        if measured is None or abs(float(recorded) - float(measured)) > 1.0e-6 * max(1.0, abs(float(measured))):
            raise AuthorExceptionError(
                f"exception {exc.exception_id} records {key}={recorded} but the historical judgement measured {measured}",
                check_id="PA-EXC-ORIGINAL",
                detail={"key": key, "recorded": recorded, "measured": measured},
            )
    return True, f"exception {exc.exception_id} applied"


def classify_fidelity_record(
    config_id: str,
    backend: str,
    *,
    historical: RefVerdict | None = None,
    ieee: RefVerdict | None = None,
    gpu: RefVerdict | None = None,
    accelerated: bool = False,
    precision_findings: Sequence[Finding] | None = None,
    author_exception: AuthorException | None = None,
    exception_not_before: str = EXCEPTION_NOT_BEFORE,
) -> FidelityClassification:
    """Classify one fidelity path **without any automatic exemption**.

    The primary verdict is the historical-CSV verdict for FP32 paths and the GPU FP32
    verdict for accelerated paths, and it is reproduced unchanged.  A passing IEEE
    comparison never turns a historical failure into PASS.  The only way to a
    non-failing status for a historical failure is an explicit :class:`AuthorException`
    (status ``PASS_UNDER_EXCEPTION``, original failure flags preserved).

    ``precision_findings`` is the audit of the numeric evidence (TF32/AMP for torch GPU
    paths, engine build for TensorRT).  ``None`` means the evidence is missing: every
    non-CPU path then fails with ``PA-TF32-MISSING``.
    """
    notes: list[str] = []
    findings: list[Finding] = list(precision_findings or ())
    if precision_findings is None and backend not in CPU_BACKENDS:
        findings.append(Finding("PA-TF32-MISSING", f"{config_id}/{backend}: no TF32/precision evidence supplied"))
    judgement = ReferenceJudgement(historical, ieee, gpu)

    if accelerated:
        if gpu is None:
            raise FidelityInputError(
                f"{config_id}/{backend}: accelerated path needs a GPU FP32 reference verdict",
                check_id="PA-REF-EXCL",
            )
        if historical is not None:
            raise ExclusivityError(
                f"{config_id}/{backend}: accelerated path must not carry a historical verdict",
                detail={"config_id": config_id, "backend": backend},
            )
        primary = gpu
        basis = GateBasis.JETSON_GPU_NATIVE_FP32
        bucket = CountBucket.GPU_REFERENCE_PASS if gpu.passed else CountBucket.GPU_REFERENCE_FAIL
        status = FidelityStatus.PASS if gpu.passed else FidelityStatus.FAIL
        exception_id = None
    else:
        if historical is None:
            raise FidelityInputError(
                f"{config_id}/{backend}: FP32 path needs a historical-CSV verdict", check_id="PA-REF-EXCL"
            )
        if gpu is not None:
            raise ExclusivityError(
                f"{config_id}/{backend}: FP32 path must not carry a GPU-reference verdict",
                detail={"config_id": config_id, "backend": backend},
            )
        primary = historical
        exception_id = None
        if historical.passed:
            basis = GateBasis.HISTORICAL_CSV
            bucket = CountBucket.HISTORICAL_PASS
            status = FidelityStatus.PASS
        else:
            basis = GateBasis.HISTORICAL_CSV
            status = FidelityStatus.FAIL
            if ieee is not None and ieee.passed:
                bucket = CountBucket.HISTORICAL_FAIL_SUPPLEMENTARY_PASS
                notes.append("historical judgement FAIL preserved; supplementary IEEE comparison PASS is reported, not used to pass")
            else:
                bucket = CountBucket.HISTORICAL_FAIL_SUPPLEMENTARY_NOT_PASS
            if author_exception is not None:
                applies, note = _check_exception_applicable(
                    author_exception, config_id, backend, historical, ieee, exception_not_before
                )
                notes.append(note)
                if applies:
                    status = FidelityStatus.PASS_UNDER_EXCEPTION
                    basis = GateBasis.HAIQIN_IEEE_FP32_DUAL_REF
                    bucket = CountBucket.HISTORICAL_FAIL_AUTHOR_EXCEPTION
                    exception_id = author_exception.exception_id

    if any(f.severity == "FAIL" for f in findings) and status is not FidelityStatus.FAIL:
        notes.append("numeric verdict passed but the precision evidence audit failed")
        status = FidelityStatus.FAIL
    return FidelityClassification(
        config_id=config_id,
        backend=backend,
        gate_basis=basis,
        status=status,
        original_status=primary.status,
        original_failed_checks=primary.failed_checks,
        bucket=bucket,
        judgement=judgement,
        exception_id=exception_id,
        precision_findings=tuple(findings),
        notes=tuple(notes),
    )


def count_buckets(records: Sequence[FidelityClassification]) -> dict[str, Any]:
    """Mutually exclusive counts; the bucket sizes must add up to the number of records."""
    buckets = {b.value: 0 for b in CountBucket}
    basis = {g.value: 0 for g in GateBasis}
    for rec in records:
        if not isinstance(rec.bucket, CountBucket):
            raise ExclusivityError(f"{rec.config_id}/{rec.backend}: no bucket")
        buckets[rec.bucket.value] += 1
        basis[rec.gate_basis.value] += 1
    total = len(records)
    if sum(buckets.values()) != total or sum(basis.values()) != total:
        raise ExclusivityError(
            "bucket counts do not partition the records",
            detail={"total": total, "buckets": buckets, "gate_basis": basis},
        )
    hist_fail = sum(
        buckets[b.value]
        for b in (
            CountBucket.HISTORICAL_FAIL_SUPPLEMENTARY_PASS,
            CountBucket.HISTORICAL_FAIL_SUPPLEMENTARY_NOT_PASS,
            CountBucket.HISTORICAL_FAIL_AUTHOR_EXCEPTION,
        )
    )
    return {
        "total": total,
        "buckets": buckets,
        "gate_basis": basis,
        "historical_fail_total": hist_fail,
        "status": {s.value: sum(1 for r in records if r.status is s) for s in FidelityStatus},
    }


# ---------------------------------------------------------------------------
# 4. TensorRT engine precision audit
# ---------------------------------------------------------------------------
_OPAQUE_LAYER_TYPES = frozenset({"kgen", "gemm", "signal", "wait", "fusion", "shape_call"})
_WEIGHTED_OPS = frozenset({"Conv", "Gemm", "MatMul", "ConvTranspose"})
_ONNX_LAYER_RE = re.compile(r"\[ONNX Layer: ([^\]]+)\]")
_RUNNING_RE = re.compile(r"^&&&& RUNNING TensorRT\.trtexec \[TensorRT (v\d+)\] # (.*)$", re.M)
_PRECISION_LINE_RE = re.compile(r"\[I\] Precision: (.*)$", re.M)
_LAYER_PRECISIONS_RE = re.compile(r"\[I\] LayerPrecisions: (.*)$", re.M)
_SET_LAYER_RE = re.compile(r"\[I\] Set layer (\S+) to precision (\S+)", re.M)
_ENGINE_MODES = {
    "fp32": {"require": ("--noTF32",), "forbid": ("--fp16", "--int8", "--best", "--bf16", "--fp8", "--tf32",
                                                    "--precisionConstraints", "--layerPrecisions")},
    "fp16": {"require": ("--noTF32", "--fp16"), "forbid": ("--int8", "--best", "--bf16", "--fp8", "--tf32",
                                                           "--precisionConstraints", "--layerPrecisions")},
    "fp16_mixed": {"require": ("--noTF32", "--fp16", "--precisionConstraints", "--layerPrecisions"),
                   "forbid": ("--int8", "--best", "--bf16", "--fp8", "--tf32")},
}


@dataclass(frozen=True)
class ExpectedEngineBuild:
    config_id: str
    mode: str  # fp32 | fp16 | fp16_mixed
    engine_sha256: str | None
    onnx_sha256: str | None
    protected_nodes: tuple[str, ...] = ()
    trt_version: str | None = None  # e.g. "v100300"
    engine_actual_sha256: str | None = None  # hash of the engine bytes actually on disk
    engine_actual_size: int | None = None
    engine_file: str | None = None  # if given and engine_actual_sha256 is None, hashed here

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ExpectedEngineBuild":
        return cls(
            config_id=str(data.get("config_id", "")),
            mode=str(data.get("mode", "")),
            engine_sha256=data.get("engine_sha256"),
            onnx_sha256=data.get("onnx_sha256"),
            protected_nodes=tuple(data.get("protected_nodes") or ()),
            trt_version=data.get("trt_version"),
            engine_actual_sha256=data.get("engine_actual_sha256"),
            engine_actual_size=data.get("engine_actual_size"),
            engine_file=data.get("engine_file"),
        )


@dataclass
class EngineAuditResult:
    config_id: str
    status: str
    findings: list[Finding]
    report: dict[str, Any]

    @property
    def failed_check_ids(self) -> list[str]:
        return [f.check_id for f in self.findings if f.severity == "FAIL"]

    @property
    def limit_check_ids(self) -> list[str]:
        return [f.check_id for f in self.findings if f.severity == "LIMIT"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PRECISION_AUDIT_SCHEMA,
            "config_id": self.config_id,
            "status": self.status,
            "findings": [f.to_dict() for f in self.findings],
            "report": self.report,
        }


def normalise_tensor_format(fmt: Any) -> str:
    """Map a TensorRT ``Format/Datatype`` string to FP32/FP16/BF16/INT8/INT_OR_BOOL/UNKNOWN."""
    if not isinstance(fmt, str):
        return "UNKNOWN"
    up = fmt.upper()
    if "FP32" in up or up in ("FLOAT", "FLOAT32"):
        return "FP32"
    if "FP16" in up or up in ("HALF", "FLOAT16"):
        return "FP16"
    if "BF16" in up or up == "BFLOAT16":
        return "BF16"
    if "INT8" in up:
        return "INT8"
    if up in ("INT32", "INT64", "UINT8", "BOOL") or up.startswith("INT"):
        return "INT_OR_BOOL"
    return "UNKNOWN"


def _layer_tensors(layer: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    out = []
    for side in ("Inputs", "Outputs"):
        for tensor in layer.get(side) or ():
            out.append((side, str(tensor.get("Name", "")), normalise_tensor_format(tensor.get("Format/Datatype"))))
    return out


def _layer_weight_types(layer: Mapping[str, Any]) -> list[str]:
    out = []
    for key, value in layer.items():
        if isinstance(value, Mapping) and "Type" in value and "Count" in value:
            out.append(normalise_tensor_format(value.get("Type")))
    return out


def _layer_onnx_nodes(layer: Mapping[str, Any]) -> list[str]:
    return _ONNX_LAYER_RE.findall(str(layer.get("Metadata") or ""))


def classify_layer(layer: Mapping[str, Any]) -> str:
    """Per-layer tier: OPAQUE_MYELIN / NO_FLOAT_TENSORS / IO_FP32 / IO_FP16 / IO_MIXED / IO_OTHER.

    ``IO_FP16`` only says the visible tensors and weights are half; it does not prove the
    internal accumulation precision, which TensorRT does not expose here.
    """
    if str(layer.get("LayerType")) in _OPAQUE_LAYER_TYPES:
        return "OPAQUE_MYELIN"
    formats = {fmt for _, _, fmt in _layer_tensors(layer)} | set(_layer_weight_types(layer))
    floats = formats & {"FP32", "FP16", "BF16"}
    if not floats:
        return "NO_FLOAT_TENSORS"
    if floats == {"FP32"}:
        return "IO_FP32"
    if floats == {"FP16"}:
        return "IO_FP16"
    return "IO_MIXED"


def _op_suffix(node: str) -> str:
    return node.rsplit("/", 1)[-1]


def map_protected_nodes(
    protected_nodes: Sequence[str], layers: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Map each requested FP32 ONNX node onto the compiled engine layers.

    Verdicts: ``VERIFIED_FP32`` (non-opaque layer(s) whose float tensors and weights are
    all FP32), ``CONTRADICTED_FP16`` (a visible half tensor/weight, or half constants in an
    opaque fused weighted op), ``UNVERIFIED_OPAQUE`` (only inside an opaque layer without
    contradicting evidence) and ``NOT_FOUND`` (no layer metadata mentions the node;
    ``reformat_to_fp16`` flags a reformat node named after it that outputs FP16).
    """
    rows: list[dict[str, Any]] = []
    for node in protected_nodes:
        hosts = [(i, layer) for i, layer in enumerate(layers) if node in _layer_onnx_nodes(layer)]
        verdicts: list[str] = []
        evidence: list[dict[str, Any]] = []
        for index, layer in hosts:
            tier = classify_layer(layer)
            formats = sorted({fmt for _, _, fmt in _layer_tensors(layer)})
            weights = sorted(set(_layer_weight_types(layer)))
            if tier == "OPAQUE_MYELIN":
                const_half = any(
                    fmt == "FP16" and "const" in name.lower() for _, name, fmt in _layer_tensors(layer)
                ) or (
                    _op_suffix(node) in _WEIGHTED_OPS
                    and any(fmt == "FP16" for side, name, fmt in _layer_tensors(layer) if side == "Inputs" and "const" in name.lower())
                )
                verdict = "CONTRADICTED_FP16" if const_half and _op_suffix(node) in _WEIGHTED_OPS else "UNVERIFIED_OPAQUE"
            elif tier == "IO_FP32":
                verdict = "VERIFIED_FP32"
            elif tier in ("IO_FP16", "IO_MIXED"):
                verdict = "CONTRADICTED_FP16"
            else:
                verdict = "UNVERIFIED_OPAQUE"
            verdicts.append(verdict)
            evidence.append(
                {"layer_index": index, "layer": layer.get("Name"), "layer_type": layer.get("LayerType"),
                 "tier": tier, "tensor_formats": formats, "weight_formats": weights, "verdict": verdict}
            )
        if not hosts:
            final = "NOT_FOUND"
        elif "CONTRADICTED_FP16" in verdicts:
            final = "CONTRADICTED_FP16"
        elif "UNVERIFIED_OPAQUE" in verdicts:
            final = "UNVERIFIED_OPAQUE"
        else:
            final = "VERIFIED_FP32"
        reformat_to_fp16 = any(
            str(layer.get("LayerType")) == "Reformat"
            and node in str(layer.get("Name", ""))
            and any(side == "Outputs" and fmt == "FP16" for side, _, fmt in _layer_tensors(layer))
            for layer in layers
        )
        rows.append(
            {"node": node, "verdict": final, "host_layers": evidence, "reformat_to_fp16": reformat_to_fp16}
        )
    return rows


_TRTEXEC_BOOL_FLAGS = frozenset({
    "--noTF32",
    "--tf32",
    "--fp16",
    "--int8",
    "--bf16",
    "--fp8",
    "--best",
    "--skipInference",
    "--verbose",
    "--separateProfileRun",
    "--useSpinWait",
    "--useCudaGraph",
    "--noDataTransfers",
    "--dumpLayerInfo",
    "--dumpProfile",
    "--dumpOutput",
    "--dumpRefit",
    "--refit",
    "--stronglyTyped",
    "--noBuilderCache",
    "--allowWeightStreaming",
    "--directIO",
    "--help",
})
_TRTEXEC_VALUE_FLAGS = frozenset({
    "--onnx",
    "--saveEngine",
    "--loadEngine",
    "--precisionConstraints",
    "--layerPrecisions",
    "--layerOutputTypes",
    "--builderOptimizationLevel",
    "--profilingVerbosity",
    "--exportLayerInfo",
    "--exportProfile",
    "--exportTimes",
    "--exportOutput",
    "--timingCacheFile",
    "--calib",
    "--memPoolSize",
    "--workspace",
    "--minShapes",
    "--optShapes",
    "--maxShapes",
    "--shapes",
    "--device",
    "--streams",
    "--iterations",
    "--warmUp",
    "--duration",
    "--avgRuns",
    "--tacticSources",
    "--inputIOFormats",
    "--outputIOFormats",
    "--preview",
    "--sparsity",
})


def _flag_name(token: str) -> str:
    return token.split("=", 1)[0]


def _command_tokens(command: Any) -> list[str] | None:
    if isinstance(command, (list, tuple)) and all(isinstance(x, str) for x in command):
        return list(command)
    return None


def parse_trtexec_flags(tokens: Sequence[str]) -> dict[str, Any]:
    """Parse a ``trtexec`` command supporting both ``--flag=val`` and ``--flag val``.

    Detects duplicate flags, missing values on value-taking flags, unexpected ``=val``
    assignments on boolean flags, and stray positional tokens.
    """
    argv = list(tokens)
    start = 1 if argv and not argv[0].startswith("-") else 0
    flags: dict[str, list[str | bool | None]] = {}
    missing_values: list[str] = []
    invalid_values: list[str] = []
    unexpected_positionals: list[str] = []
    i = start
    while i < len(argv):
        tok = argv[i]
        if not tok.startswith("--"):
            unexpected_positionals.append(tok)
            i += 1
            continue
        if "=" in tok:
            name, val = tok.split("=", 1)
            if name in _TRTEXEC_BOOL_FLAGS:
                invalid_values.append(tok)
                flags.setdefault(name, []).append(val)
            else:
                if val == "":
                    missing_values.append(name)
                    flags.setdefault(name, []).append(None)
                else:
                    flags.setdefault(name, []).append(val)
            i += 1
            continue
        name = tok
        if name in _TRTEXEC_BOOL_FLAGS:
            flags.setdefault(name, []).append(True)
            i += 1
        elif name in _TRTEXEC_VALUE_FLAGS:
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                flags.setdefault(name, []).append(argv[i + 1])
                i += 2
            else:
                missing_values.append(name)
                flags.setdefault(name, []).append(None)
                i += 1
        else:
            if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                flags.setdefault(name, []).append(argv[i + 1])
                i += 2
            else:
                flags.setdefault(name, []).append(True)
                i += 1

    duplicates = sorted(k for k, vals in flags.items() if len(vals) > 1)
    values = {k: vals[-1] for k, vals in flags.items()}
    return {
        "flags": flags,
        "values": values,
        "duplicates": duplicates,
        "missing_values": missing_values,
        "invalid_values": invalid_values,
        "unexpected_positionals": unexpected_positionals,
    }


def _parse_layer_precisions(tokens: Sequence[str], parsed: Mapping[str, Any] | None = None) -> set[str] | None:
    info = parsed if parsed is not None else parse_trtexec_flags(tokens)
    raw_vals = info["flags"].get("--layerPrecisions")
    if not raw_vals:
        return set()
    nodes: set[str] = set()
    for raw in raw_vals:
        if not isinstance(raw, str) or not raw.strip():
            return None
        entries = [e for e in raw.split(",") if e]
        if not entries:
            return None
        for entry in entries:
            node, sep, prec = entry.rpartition(":")
            if not sep or not node.strip() or prec.lower() != "fp32":
                return None
            nodes.add(node)
    return nodes


def _precision_report(
    mode: str,
    tokens: Sequence[str],
    layers: Sequence[Mapping[str, Any]],
    bindings: Sequence[str],
    mapping: list[dict[str, Any]],
) -> dict[str, Any]:
    tier_counts: dict[str, int] = {}
    weight_counts: dict[str, int] = {}
    layer_type_counts: dict[str, int] = {}
    for layer in layers:
        tier = classify_layer(layer)
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        layer_type_counts[str(layer.get("LayerType"))] = layer_type_counts.get(str(layer.get("LayerType")), 0) + 1
        for wtype in _layer_weight_types(layer):
            weight_counts[wtype] = weight_counts.get(wtype, 0) + 1
    kgen_const: dict[str, int] = {}
    for layer in layers:
        if str(layer.get("LayerType")) in _OPAQUE_LAYER_TYPES:
            for _, name, fmt in _layer_tensors(layer):
                if "const" in name.lower():
                    kgen_const[fmt] = kgen_const.get(fmt, 0) + 1
    io_formats: dict[str, list[str]] = {}
    for name in bindings:
        fmts = sorted({fmt for layer in layers for _, tname, fmt in _layer_tensors(layer) if tname == name})
        io_formats[name] = fmts
    realised = {
        verdict: sum(1 for r in mapping if r["verdict"] == verdict)
        for verdict in ("VERIFIED_FP32", "CONTRADICTED_FP16", "UNVERIFIED_OPAQUE", "NOT_FOUND")
    }
    fused = sum(1 for layer in layers if " + " in str(layer.get("Name", "")))
    parsed = parse_trtexec_flags(tokens)
    report_flag_names = {"--noTF32", "--fp16", "--int8", "--bf16", "--fp8", "--best", "--tf32", "--precisionConstraints"}
    reported_flags: list[str] = []
    for fname, vals in parsed["flags"].items():
        if fname not in report_flag_names:
            continue
        for v in vals:
            if v is True:
                reported_flags.append(fname)
            elif isinstance(v, str):
                reported_flags.append(f"{fname}={v}")
            else:
                reported_flags.append(fname)
    return {
        "requested_precision": {
            "mode": mode,
            "flags": reported_flags,
            "protected_fp32_nodes_requested": list(m["node"] for m in mapping),
        },
        "input_output_formats": io_formats,
        "verifiable_weight_formats": {
            "layer_weight_types": dict(sorted(weight_counts.items())),
            "opaque_layer_constant_formats": dict(sorted(kgen_const.items())),
            "note": "weight formats are only readable for non-opaque layers and named constants of opaque layers",
        },
        "fusion": {
            "total_layers": len(layers),
            "fused_layers_named_with_plus": fused,
            "opaque_myelin_layers": tier_counts.get("OPAQUE_MYELIN", 0),
            "layer_types": dict(sorted(layer_type_counts.items())),
        },
        "layer_tiers": dict(sorted(tier_counts.items())),
        "unknown_internal_accumulation": {
            "status": "UNKNOWN_NOT_EXPOSED",
            "layers_without_any_visible_precision": tier_counts.get("OPAQUE_MYELIN", 0),
            "note": "TensorRT layer info exposes tensor/weight formats and tactic names, not accumulator precision",
        },
        "protected_request_realisation": realised,
        "claims": {
            "pure_half_graph_claim_allowed": False,
            "pure_fp16_claim_allowed": False,
            "protection_fully_verified": bool(mapping) and realised["VERIFIED_FP32"] == len(mapping),
        },
    }


def precision_claim_allowed(report: Mapping[str, Any], claim: str) -> bool:
    """Whether a textual precision claim may be made.  Pure-half claims are never allowed."""
    lowered = claim.lower().replace("-", "_").replace(" ", "_")
    if any(k in lowered for k in ("pure_half", "pure_fp16", "all_fp16", "all_layers_fp16", "全图纯半精度")):
        return False
    if "protection" in lowered or "protected" in lowered:
        return bool(report.get("claims", {}).get("protection_fully_verified"))
    return False


def _load_layer_info(layer_info: Any) -> tuple[list[Mapping[str, Any]] | None, list[str], str | None]:
    data = layer_info
    if isinstance(layer_info, (str, bytes)):
        try:
            data = json.loads(layer_info)
        except ValueError as exc:
            return None, [], f"layer_info is not valid JSON: {exc}"
    if not isinstance(data, Mapping) or not isinstance(data.get("Layers"), list) or not data["Layers"]:
        return None, [], "layer_info has no non-empty 'Layers' list"
    if not all(isinstance(layer, Mapping) for layer in data["Layers"]):
        return None, [], "layer_info 'Layers' contains non-objects"
    bindings = [str(b) for b in data.get("Bindings") or ()]
    return data["Layers"], bindings, None


_META_REQUIRED = ("mode", "command", "exit_code", "onnx_sha256", "engine_path", "engine_sha256",
                  "engine_size_bytes", "status", "no_tf32")


def audit_engine_build(
    build_meta: Mapping[str, Any],
    build_log_text: str | None,
    expected: ExpectedEngineBuild | Mapping[str, Any],
    *,
    layer_info: Any = None,
) -> EngineAuditResult:
    """Audit one TensorRT build against the expected command, the log, the layers and bytes.

    Missing evidence, a record bound to the wrong engine/ONNX, and any disagreement between
    the record and the artefacts all produce ``FAIL`` findings.  Realisation limits (for
    example a protected FP32 node that is fused into an opaque half layer) are ``LIMIT``
    findings and are listed in ``report['protected_request_realisation']``.
    """
    exp = expected if isinstance(expected, ExpectedEngineBuild) else ExpectedEngineBuild.from_mapping(expected)
    findings: list[Finding] = []

    def fail(check_id: str, message: str, **detail: Any) -> None:
        findings.append(Finding(check_id, message, "FAIL", detail))

    def limit(check_id: str, message: str, **detail: Any) -> None:
        findings.append(Finding(check_id, message, "LIMIT", detail))

    if exp.mode not in _ENGINE_MODES or not exp.config_id:
        fail("EB-EXPECTED-INCOMPLETE", f"expected mode/config_id invalid: {exp.mode!r}/{exp.config_id!r}")
    if not _is_sha256(exp.engine_sha256) or not _is_sha256(exp.onnx_sha256):
        fail("EB-EXPECTED-INCOMPLETE", "expected engine/onnx sha256 not supplied (cannot bind the record)")
    mode_rules = _ENGINE_MODES.get(exp.mode, _ENGINE_MODES["fp32"])

    meta = dict(build_meta) if isinstance(build_meta, Mapping) else {}
    missing = [k for k in _META_REQUIRED if k not in meta or meta[k] is None]
    if missing:
        fail("EB-META-FIELDS", f"build_meta lacks {missing}", missing=missing)
    tokens = _command_tokens(meta.get("command"))
    if tokens is None:
        fail("EB-META-FIELDS", "build_meta.command is not a list of strings")
        tokens = []

    # --- exit status
    if meta.get("exit_code") != 0 or meta.get("status") != "BUILT":
        fail("EB-EXIT-STATUS", f"exit_code={meta.get('exit_code')!r} status={meta.get('status')!r}")
    if meta.get("mode") is not None and meta.get("mode") != exp.mode:
        fail("EB-MODE-MISMATCH", f"record mode {meta.get('mode')!r} != expected {exp.mode!r}")

    # --- command flags (supports both --flag=val and space-separated --flag val)
    parsed_cmd = parse_trtexec_flags(tokens)
    flag_map = parsed_cmd["flags"]
    for flag in mode_rules["require"]:
        if flag not in flag_map:
            fail("EB-CMD-MISSING-FLAG", f"command lacks {flag}", flag=flag)
    for flag in mode_rules["forbid"]:
        if flag in flag_map:
            fail("EB-CMD-FORBIDDEN-FLAG", f"command contains forbidden {flag}", flag=flag)
    if parsed_cmd["duplicates"]:
        fail(
            "EB-CMD-DUPLICATE-FLAG",
            f"command contains duplicate flag(s) {parsed_cmd['duplicates']}",
            flags=parsed_cmd["duplicates"],
        )
    if parsed_cmd["missing_values"]:
        fail(
            "EB-CMD-CONFLICTING-FLAG",
            f"command flag(s) missing values: {parsed_cmd['missing_values']}",
            flags=parsed_cmd["missing_values"],
        )
    if parsed_cmd["invalid_values"]:
        fail(
            "EB-CMD-CONFLICTING-FLAG",
            f"boolean command flag(s) given unexpected values: {parsed_cmd['invalid_values']}",
            tokens=parsed_cmd["invalid_values"],
        )
    if "--noTF32" in flag_map and "--tf32" in flag_map:
        fail("EB-CMD-CONFLICTING-FLAG", "command contains both --noTF32 and --tf32")
    if ("--precisionConstraints" in flag_map) != ("--layerPrecisions" in flag_map):
        fail(
            "EB-CMD-CONFLICTING-FLAG",
            "--precisionConstraints and --layerPrecisions must appear together",
        )
    if exp.mode == "fp16_mixed":
        pc_vals = flag_map.get("--precisionConstraints") or []
        if any(v != "obey" for v in pc_vals):
            fail(
                "EB-CMD-CONFLICTING-FLAG",
                f"--precisionConstraints must be 'obey' for fp16_mixed, got {pc_vals!r}",
                values=pc_vals,
            )
    if "no_tf32" in meta and bool(meta["no_tf32"]) != ("--noTF32" in flag_map):
        fail("EB-META-NOTF32", "build_meta.no_tf32 disagrees with the command line")
    if tokens:
        values = parsed_cmd["values"]
        if values.get("--saveEngine") != meta.get("engine_path"):
            fail("EB-CMD-BINDING", "--saveEngine differs from build_meta.engine_path")
        if values.get("--onnx") != meta.get("onnx_path"):
            fail("EB-CMD-BINDING", "--onnx differs from build_meta.onnx_path")
        requested = _parse_layer_precisions(tokens, parsed_cmd)
        expected_nodes = set(exp.protected_nodes)
        if exp.mode == "fp16_mixed" and not expected_nodes:
            fail("EB-CMD-PROTECTED", "fp16_mixed mode requires non-empty protected FP32 nodes")
        if requested is None:
            fail("EB-CMD-PROTECTED", "--layerPrecisions contains an empty or non-fp32 entry")
        else:
            if requested != expected_nodes:
                fail("EB-CMD-PROTECTED", "command layerPrecisions differ from expected protected nodes",
                     only_command=sorted(requested - expected_nodes), only_expected=sorted(expected_nodes - requested))
            rec_nodes = meta.get("protected_fp32_layers")
            if rec_nodes is not None and set(rec_nodes) != requested:
                fail("EB-CMD-PROTECTED", "build_meta.protected_fp32_layers differs from the command layerPrecisions")

    # --- binding to expected artefacts
    if _is_sha256(exp.engine_sha256) and meta.get("engine_sha256") != exp.engine_sha256:
        fail("EB-ENGINE-MISBOUND", "record engine sha256 differs from the expected engine",
             record=meta.get("engine_sha256"), expected=exp.engine_sha256)
    if _is_sha256(exp.onnx_sha256) and meta.get("onnx_sha256") != exp.onnx_sha256:
        fail("EB-ONNX-MISBOUND", "record ONNX sha256 differs from the expected ONNX",
             record=meta.get("onnx_sha256"), expected=exp.onnx_sha256)
    actual_sha = exp.engine_actual_sha256
    actual_size = exp.engine_actual_size
    if actual_sha is None and exp.engine_file:
        p = Path(exp.engine_file)
        if p.is_file():
            actual_sha = sha256_file(p)
            actual_size = p.stat().st_size
    if actual_sha is None:
        fail("EB-ENGINE-BYTES-MISSING", "engine bytes were not hashed (no engine_actual_sha256/engine_file)")
    else:
        if actual_sha != meta.get("engine_sha256"):
            fail("EB-ENGINE-BYTES-MISMATCH", "engine bytes do not hash to the recorded sha256",
                 actual=actual_sha, record=meta.get("engine_sha256"))
        if actual_size is not None and meta.get("engine_size_bytes") != actual_size:
            fail("EB-ENGINE-BYTES-MISMATCH", "engine size differs from the record",
                 actual=actual_size, record=meta.get("engine_size_bytes"))

    # --- build log
    log = build_log_text if isinstance(build_log_text, str) else ""
    if not log.strip():
        fail("EB-LOG-MISSING", "build log text is empty or missing")
    else:
        running = _RUNNING_RE.search(log)
        if not running:
            fail("EB-LOG-CMD-MISMATCH", "log has no '&&&& RUNNING TensorRT.trtexec' line")
        else:
            try:
                log_tokens = shlex.split(running.group(2))
            except ValueError:
                log_tokens = []
            if tokens and log_tokens != tokens:
                fail("EB-LOG-CMD-MISMATCH", "command in the log differs from build_meta.command")
            if exp.trt_version and running.group(1) != exp.trt_version:
                fail("EB-LOG-VERSION", f"TensorRT {running.group(1)} != expected {exp.trt_version}")
        if "&&&& PASSED TensorRT.trtexec" not in log or "&&&& FAILED" in log:
            fail("EB-LOG-NOT-PASSED", "log lacks '&&&& PASSED' or contains '&&&& FAILED'")
        elif "Engine built in" not in log:
            fail("EB-LOG-NOT-PASSED", "log never reports 'Engine built in'")
        precision_line = _PRECISION_LINE_RE.search(log)
        if not precision_line:
            fail("EB-LOG-PRECISION-LINE", "log has no 'Precision:' line")
        else:
            text = precision_line.group(1)
            if "TF32" in text.upper():
                fail("EB-LOG-TF32", f"log precision line mentions TF32: {text!r}")
            has16 = "FP16" in text
            if has16 != (exp.mode in ("fp16", "fp16_mixed")) or (("obey" in text) != (exp.mode == "fp16_mixed")):
                fail("EB-LOG-PRECISION-LINE", f"log precision {text!r} inconsistent with mode {exp.mode}")
        logged = {n for n, p in _SET_LAYER_RE.findall(log) if p.lower() == "fp32"}
        if exp.mode == "fp16_mixed" and logged != set(exp.protected_nodes):
            fail("EB-LOG-LAYERPREC", "log 'Set layer ... to precision fp32' lines differ from the protected nodes",
                 only_log=sorted(logged - set(exp.protected_nodes)),
                 only_expected=sorted(set(exp.protected_nodes) - logged))
        line = _LAYER_PRECISIONS_RE.search(log)
        if exp.mode == "fp16_mixed":
            entries = {e.rpartition(":")[0] for e in (line.group(1).split(",") if line else []) if e}
            if entries != set(exp.protected_nodes):
                fail("EB-LOG-LAYERPREC", "log LayerPrecisions line differs from the protected nodes")

    # --- layer info
    report: dict[str, Any] = {}
    layers: list[Mapping[str, Any]] | None = None
    if layer_info is None:
        fail("EB-LAYERINFO-MISSING", "layer_info.json not supplied (no per-layer precision evidence)")
    else:
        layers, bindings, error = _load_layer_info(layer_info)
        if layers is None:
            fail("EB-LAYERINFO-MALFORMED", error or "layer_info unreadable")
        else:
            summary = meta.get("layer_summary")
            if isinstance(summary, Mapping) and summary.get("total_layers") != len(layers):
                fail("EB-LAYERINFO-COUNT", "layer_summary.total_layers differs from the layer_info layer count",
                     record=summary.get("total_layers"), actual=len(layers))
            tf32_layers = [
                layer.get("Name") for layer in layers if "tf32" in str(layer.get("TacticName", "")).lower()
            ]
            if tf32_layers:
                fail("EB-LAYER-TF32-TACTIC", f"{len(tf32_layers)} layers use TF32 tactics", layers=tf32_layers[:20])
            mapping = map_protected_nodes(exp.protected_nodes, layers) if exp.protected_nodes else []
            report = _precision_report(exp.mode, tokens, layers, bindings, mapping)
            report["protected_node_mapping"] = mapping
            tiers = report["layer_tiers"]
            if exp.mode == "fp32" and (tiers.get("IO_FP16", 0) or tiers.get("IO_MIXED", 0)):
                fail("EB-LAYER-FP16-IN-FP32", "FP16 tensors present in an engine requested as FP32",
                     fp16_layers=tiers.get("IO_FP16", 0), mixed_layers=tiers.get("IO_MIXED", 0))
            if exp.mode in ("fp16", "fp16_mixed") and not (tiers.get("IO_FP16", 0) or tiers.get("IO_MIXED", 0)):
                limit("EB-NO-FP16-VISIBLE", "FP16 was requested but no layer shows FP16 tensors")
            realised = report["protected_request_realisation"]
            for verdict, check in (
                ("CONTRADICTED_FP16", "EB-PROTECTED-CONTRADICTED"),
                ("UNVERIFIED_OPAQUE", "EB-PROTECTED-UNVERIFIED"),
                ("NOT_FOUND", "EB-PROTECTED-NOT-FOUND"),
            ):
                if realised[verdict]:
                    nodes = [m["node"] for m in mapping if m["verdict"] == verdict]
                    limit(check, f"{realised[verdict]} of {len(mapping)} protected FP32 requests are {verdict}",
                          nodes=nodes)
    if not report:
        report = {"claims": {"pure_half_graph_claim_allowed": False, "pure_fp16_claim_allowed": False,
                             "protection_fully_verified": False}}
    report["build_warnings"] = [
        ln.strip() for ln in log.splitlines() if "[W]" in ln and "precision" in ln.lower()
    ][:20]
    status = "FAIL" if any(f.severity == "FAIL" for f in findings) else "PASS"
    return EngineAuditResult(exp.config_id, status, findings, report)


# ---------------------------------------------------------------------------
# 5. Discrete distance-grid tracing
# ---------------------------------------------------------------------------
_GRID_ORIGINS = frozenset({"checkpoint", "grid_json", "hdf5", "asset_plan", "frozen_manifest"})
_SURFACE_AXES = (("window", "depth_m", "range_km"), ("window", "depth", "range"))
_CLASS_AXES = (("window", "class"),)


@dataclass
class GridTrace:
    status: str
    findings: list[Finding]
    unit: str
    n_points: int
    grid_km: tuple[float, ...]
    step_min_km: float | None
    step_max_km: float | None
    uniform: bool | None
    source: Mapping[str, Any]
    axis_order: tuple[str, ...] | None
    scores_shape: tuple[int, ...] | None

    @property
    def failed_check_ids(self) -> list[str]:
        return [f.check_id for f in self.findings if f.severity == "FAIL"]


def trace_distance_grid(
    grid_values: Sequence[float],
    *,
    unit: str,
    source: Mapping[str, Any] | None,
    axis_order: Sequence[str] | None,
    scores_shape: Sequence[int] | None,
    depth_values_m: Sequence[float] | None = None,
    expected_windows: int = EXPECTED_WINDOWS,
    expected_surface_shape: tuple[int, int] | None = None,
    max_plausible_km: float = 100.0,
) -> GridTrace:
    """Trace the distance grid used by a discrete readout.

    Checks: provenance (``origin`` + ``locator`` + sha256), unit (``km``/``m``; metres are
    converted once and implausible magnitudes are rejected), finiteness and strict
    monotonicity, axis order of the score tensor (``window, depth_m, range_km`` for
    surfaces, ``window, class`` for logits), score shape against the grid (and against
    ``expected_surface_shape``, e.g. ``(49, 401)`` for Bartlett) and the window count.
    """
    findings: list[Finding] = []

    def fail(check_id: str, message: str, **detail: Any) -> None:
        findings.append(Finding(check_id, message, "FAIL", detail))

    src = dict(source or {})
    if src.get("origin") not in _GRID_ORIGINS or not src.get("locator") or not _is_sha256(src.get("sha256")):
        fail("GR-SOURCE", "grid provenance needs origin in %s, a locator and a sha256" % sorted(_GRID_ORIGINS),
             source=src)
    values: list[float] = []
    try:
        values = [float(v) for v in grid_values]
    except (TypeError, ValueError):
        fail("GR-VALUES", "grid contains non-numeric values")
    if not values:
        fail("GR-VALUES", "grid is empty")
    elif not all(math.isfinite(v) for v in values):
        fail("GR-VALUES", "grid contains non-finite values")
        values = []
    if unit not in ("km", "m"):
        fail("GR-UNIT", f"unit {unit!r} is not km or m")
        grid_km: list[float] = []
    else:
        grid_km = [v / 1000.0 for v in values] if unit == "m" else list(values)  # converted exactly once
        if grid_km and (min(grid_km) < 0 or max(grid_km) > max_plausible_km):
            fail("GR-UNIT", f"grid range [{min(grid_km)}, {max(grid_km)}] km is implausible for unit {unit!r}")
    if len(grid_km) > 1 and not all(b > a for a, b in zip(grid_km, grid_km[1:])):
        fail("GR-MONOTONIC", "grid is not strictly increasing")
    steps = [b - a for a, b in zip(grid_km, grid_km[1:])]
    uniform: bool | None = None
    if steps:
        uniform = (max(steps) - min(steps)) <= 1.0e-6 * max(abs(max(steps)), 1e-12)

    axes = tuple(axis_order) if axis_order is not None else None
    shape = tuple(int(d) for d in scores_shape) if scores_shape is not None else None
    if shape is None:
        fail("GR-SHAPE", "score tensor shape not supplied")
    elif axes is None:
        fail("GR-AXIS-ORDER", "axis order not supplied")
    else:
        if len(shape) == 3:
            if axes not in _SURFACE_AXES:
                fail("GR-AXIS-ORDER", f"surface axis order {axes} is not (window, depth_m, range_km)")
            n_depth, n_range = shape[1], shape[2]
            if grid_km and n_range != len(grid_km):
                fail("GR-SHAPE", f"surface range axis {n_range} != grid length {len(grid_km)}")
            if expected_surface_shape is not None and (n_depth, n_range) != tuple(expected_surface_shape):
                fail("GR-SHAPE", f"surface shape {(n_depth, n_range)} != expected {tuple(expected_surface_shape)}")
            if depth_values_m is None:
                fail("GR-DEPTH", "surface needs the depth grid (metres) to bind the depth axis")
            else:
                depth = [float(d) for d in depth_values_m]
                if len(depth) != n_depth:
                    fail("GR-DEPTH", f"depth grid has {len(depth)} values for a depth axis of {n_depth}")
                elif not all(b > a for a, b in zip(depth, depth[1:])) or not all(math.isfinite(d) for d in depth):
                    fail("GR-DEPTH", "depth grid is not finite and strictly increasing")
        elif len(shape) == 2:
            if axes not in _CLASS_AXES:
                fail("GR-AXIS-ORDER", f"class axis order {axes} is not (window, class)")
            if grid_km and shape[1] != len(grid_km):
                fail("GR-SHAPE", f"class axis {shape[1]} != grid length {len(grid_km)}")
        else:
            fail("GR-SHAPE", f"score tensor rank {len(shape)} is neither 2 (logits) nor 3 (surface)")
        if shape and shape[0] != expected_windows:
            fail("GR-SHAPE", f"leading axis {shape[0]} != {expected_windows} windows")
    return GridTrace(
        status="FAIL" if findings else "PASS",
        findings=findings,
        unit=unit,
        n_points=len(grid_km),
        grid_km=tuple(grid_km),
        step_min_km=min(steps) if steps else None,
        step_max_km=max(steps) if steps else None,
        uniform=uniform,
        source=src,
        axis_order=axes,
        scores_shape=shape,
    )


# ---------------------------------------------------------------------------
# Stored score files
# ---------------------------------------------------------------------------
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
    expected_leading_dim: int = EXPECTED_WINDOWS,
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
    range_argmax_flips = 0
    rows_seen = 0
    n_range = int(g_shape[-1])
    got_argmax_flat: list[int] = []
    ref_argmax_flat: list[int] = []
    got_range_idx: list[int] = []
    ref_range_idx: list[int] = []
    min_top1_top2_margin = math.inf
    ref_min_top1_top2_margin = math.inf

    def _top1_and_margin(vals: tuple[float, ...]) -> tuple[int, float]:
        top1 = max(vals)
        best = vals.index(top1)
        if len(vals) < 2:
            return best, 0.0
        if best == 0:
            top2 = max(vals[1:])
        elif best == len(vals) - 1:
            top2 = max(vals[:-1])
        else:
            top2 = max(max(vals[:best]), max(vals[best + 1 :]))
        return best, float(top1 - top2)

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
        g_best, g_margin = _top1_and_margin(g_vals)
        r_best, r_margin = _top1_and_margin(r_vals)
        if g_margin < min_top1_top2_margin:
            min_top1_top2_margin = g_margin
        if r_margin < ref_min_top1_top2_margin:
            ref_min_top1_top2_margin = r_margin
        g_ridx = g_best % n_range
        r_ridx = r_best % n_range
        got_argmax_flat.append(g_best)
        ref_argmax_flat.append(r_best)
        got_range_idx.append(g_ridx)
        ref_range_idx.append(r_ridx)
        if g_best != r_best:
            argmax_flips += 1
        if g_ridx != r_ridx:
            range_argmax_flips += 1
        rows_seen += 1

    if rows_seen != expected_leading_dim:
        raise ValueError(f"{gp.name}: streamed {rows_seen} rows != expected {expected_leading_dim}")

    return {
        "shape": list(g_shape),
        "max_abs_diff": max_diff,
        "worst_row_idx": worst_row,
        "argmax_flip_count": argmax_flips,
        "range_argmax_flip_count": range_argmax_flips,
        "got_argmax_flat": got_argmax_flat,
        "ref_argmax_flat": ref_argmax_flat,
        "got_range_idx": got_range_idx,
        "ref_range_idx": ref_range_idx,
        "min_top1_top2_margin": min_top1_top2_margin if math.isfinite(min_top1_top2_margin) else None,
        "ref_min_top1_top2_margin": ref_min_top1_top2_margin if math.isfinite(ref_min_top1_top2_margin) else None,
        "got_sha256": sha256_file(gp),
        "ref_sha256": sha256_file(rp),
    }


__all__ = [
    "ACCELERATED_DELTA_MAE_M",
    "API_CPU_ONLY",
    "API_LEGACY",
    "API_NEW",
    "AuthorException",
    "AuthorExceptionError",
    "BARTLETT_SURFACE_SHAPE",
    "CONTINUOUS_MAX_WINDOW_M",
    "CountBucket",
    "DELTA_MAE_FP32_M",
    "DISCRETE_SCORE_MAX_ABS",
    "ENV_OVERRIDE_KEYS",
    "EngineAuditResult",
    "ExclusivityError",
    "ExpectedEngineBuild",
    "FidelityClassification",
    "FidelityInputError",
    "FidelityStatus",
    "Finding",
    "GateBasis",
    "GridTrace",
    "KNOWN_APIS",
    "MixedPrecisionInterfaceError",
    "NonFiniteUlpError",
    "PrecisionAuditError",
    "PrecisionRecord",
    "RefVerdict",
    "ReferenceJudgement",
    "ScoreTensor",
    "Tf32Evidence",
    "Tf32EvidenceError",
    "apply_tf32_setting",
    "audit_engine_build",
    "audit_precision_record",
    "author_exception_from_mapping",
    "classify_fidelity_record",
    "classify_layer",
    "compare_npy_v1_f32_files",
    "count_buckets",
    "float32_bits",
    "float32_ordered_key",
    "judge_accelerated",
    "judge_continuous_fp32",
    "judge_discrete_fp32",
    "map_protected_nodes",
    "max_ulp",
    "normalise_tensor_format",
    "parse_gate_basis",
    "parse_trtexec_flags",
    "precision_claim_allowed",
    "quantile_r7",
    "read_effective_precision",
    "reconstruct_discrete_readout",
    "require_single_precision_interface",
    "select_precision_api",
    "tf32_evidence_status",
    "tf32_paths_enabled",
    "trace_distance_grid",
    "ulp_distance",
    "ulp_distance_bits",
]
