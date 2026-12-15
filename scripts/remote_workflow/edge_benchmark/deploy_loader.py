"""Topic 11 R2 deployment-loader audit: tensor manifests and loader equivalence.

Pure Python 3.10+ standard library.  ``torch`` is imported only inside the
functions that need it (``extract_manifest_from_state_dict`` with ``sha256=True``,
``export_slim_payload``); without torch those raise ``TorchUnavailableError``
while the pure comparison functions keep working.

STATUS: nothing here has been verified on a real model in stage 2.  The
reports it produces carry ``not_verified_on_real_model`` and the gates returned
by ``required_equivalence_gates`` stay open until a verification run closes them.

What the R1 loader actually does (audited against the source, see
``R1_LOADER_FACTS`` whose ``anchors`` are checked by the unit tests)
-------------------------------------------------------------------------------
``export_wrappers.load_frozen_asset`` (used by ``jetson_runner._load_config_runner``):

1. Streams a SHA-256 over the whole artifact file (``sha256_file``).
2. ``torch.load(path, map_location="cpu", weights_only=False)``: the *entire*
   checkpoint dict (state dict, metadata, any other entries) is deserialised
   into CPU RAM by the full pickle machinery.
3. Neural kinds: builds the module with the training stack (``build_model`` /
   ``model_config_from_checkpoint`` / paper-model classes) and calls
   ``load_state_dict(raw["model_state"], strict=True)``; the module parameters
   are copies, so checkpoint tensors and module tensors coexist until the
   checkpoint dict is released; then ``model.to(device).eval()``.
4. The returned ``LoadedAsset`` keeps ``raw_checkpoint=raw``: the temporary
   deserialised payload stays referenced for the life of the asset.
5. ``export_wrappers`` imports numpy, torch and the training stack at module
   import time, so every backend (including TensorRT) imports PyTorch and the
   training modules in the target process.
6. TensorRT backends: for discrete configs ``_load_config_runner`` runs the full
   ``load_frozen_asset(..., device="cpu")`` only to read ``range_grid_km`` and then
   ``del asset_cpu``; ``TrtEngineRunner`` hashes the engine file and then reads it
   again with ``read_bytes()`` before ``deserialize_cuda_engine``.
7. Reference libraries: GRNN via ``GrnnRegressor.from_artifact(raw, ...)``;
   Bartlett uses ``raw`` itself as the model, ``SplitBartlettRunner`` expands the
   tables on the device and deletes only its local temporaries.
8. ``jetson_runner._worker_static_resource`` loads the asset on CPU (plus
   ``profile_static_resources(compute_macs=True)``, which builds a wrapper and runs
   a forward pass) and, when CUDA is visible, calls ``_load_config_runner`` which
   loads it again: two loads in one process, reported with cumulative
   ``ru_maxrss`` (hence the R2 plan's single-instance, external-/proc design).
9. The latency / sustained / replay workers call ``_load_config_runner`` once.

Minimum set a slim deployment loader must retain (for the same predictions)
------------------------------------------------------------------------------
* every tensor the active forward path reads: active parameters, *persistent*
  buffers, and the non-persistent buffers it needs (rebuilt deterministically or
  stored), with identical names, shapes, dtypes and bytes;
* prototype memory bank rows (``mem_z`` / ``mem_y`` / ``mem_e`` / ``mem_str``) and
  the validity information that selects the active rows;
* extra state: ``target_mean_km`` / ``target_std_km``, class/range grids for discrete
  models, and the ``input_signature`` (frequency axis, element depth axis, pair
  index axis) used to refuse mismatched inputs;
* the discrete-grid *source* (which tensor or metadata entry is authoritative);
* a verified link back to the source checkpoint SHA-256.
It may drop training counters (``num_batches_tracked``), training accumulators
(``pending_*``), optimizer/trainer state and inactive heads, but each dropped name
must be declared in ``allowed_missing`` and appears under ``waived`` in the report.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

DEPLOY_LOADER_SCHEMA_VERSION = "topic11-r2-deploy-loader-v1"
SLIM_PAYLOAD_FORMAT = "topic11-r2-slim-payload-v1"
SLIM_LOADER_IDENTITY = "slim_deploy"
NOT_VERIFIED_NOTE = (
    "not_verified_on_real_model: stage 2 produced code and fixtures only; "
    "no real checkpoint, engine or 700-window run has been compared (本阶段未对真实模型验证)"
)

PROTOTYPE_TENSOR_NAMES = ("mem_z", "mem_y", "mem_e", "mem_str")
TRAINING_COUNTER_SUFFIXES = ("num_batches_tracked",)
TRAINING_ACCUMULATOR_FRAGMENTS = ("pending_sum", "pending_e_sum", "pending_str_sum", "pending_count")
GRID_NAME_SUFFIXES = ("range_grid_km", "range_centers_km", "depth_grid_m", "physical_class_grid_km")
STRIPPED_CHECKPOINT_KEYS = (
    "optimizer",
    "optimizer_state",
    "optimizer_state_dict",
    "scheduler",
    "scheduler_state",
    "scheduler_state_dict",
    "scaler",
    "grad_scaler",
    "trainer_state",
    "training_history",
    "training_state",
    "epoch_metrics",
)
_OPTIMIZER_PREFIXES = ("optimizer", "scheduler", "lr_scheduler", "grad_scaler", "scaler", "trainer")
_FORBIDDEN_WAIVER_FRAGMENTS = ("extra_state", "target_mean_km", "target_std_km", "input_signature", "range_grid")

ROLE_PROTOTYPE = "prototype"
ROLE_TRAINING_COUNTER = "training_counter"
ROLE_TRAINING_ACCUMULATOR = "training_accumulator"
ROLE_OPTIMIZER = "optimizer_state"
ROLE_GRID = "grid"
ROLE_TENSOR = "tensor"
WAIVABLE_ROLES = frozenset({ROLE_TRAINING_COUNTER, ROLE_TRAINING_ACCUMULATOR, ROLE_OPTIMIZER})

# Report reason codes
R_MISSING = "MISSING_IN_SLIM"
R_EXTRA = "EXTRA_IN_SLIM"
R_SHAPE = "SHAPE_MISMATCH"
R_DTYPE = "DTYPE_MISMATCH"
R_BYTES = "BYTES_MISMATCH"
R_PERSIST = "PERSISTENCE_MISMATCH"
R_PROTO = "PROTOTYPE_FLAG_MISMATCH"
R_SHA = "SHA256_MISMATCH"
R_ILLEGAL_WAIVER = "ILLEGAL_WAIVER"
R_INPUT_SIG = "INPUT_SIGNATURE_MISMATCH"
R_GRID = "GRID_SOURCE_MISMATCH"
R_WINDOW = "WINDOWED_READ_MISMATCH"
R_EMPTY = "EMPTY_MANIFEST"
R_NUMERICAL_LEN = "NUMERICAL_LENGTH_MISMATCH"
R_NUMERICAL_NONFINITE = "NUMERICAL_NONFINITE"
R_NUMERICAL_DIFF = "NUMERICAL_DIFF_EXCEEDED"
R_NUMERICAL_WRAP = "WRAPAROUND_NOT_CHECKED"


class DeployLoaderError(RuntimeError):
    """Base class."""


class TorchUnavailableError(DeployLoaderError):
    """The operation needs torch, which is not importable in this interpreter."""


def _import_torch() -> Any:
    try:
        import torch  # lazy: this module must import without torch

        return torch
    except ImportError as exc:
        raise TorchUnavailableError(
            "torch is not importable here; this operation (tensor hashing / slim payload export) "
            "must run in the frozen haiqin uv environment"
        ) from exc


# ---------------------------------------------------------------------------
# R1 facts (auditable) and docs
# ---------------------------------------------------------------------------

_EW = "scripts/remote_workflow/edge_benchmark/export_wrappers.py"
_JR = "scripts/remote_workflow/edge_benchmark/jetson_runner.py"

R1_LOADER_FACTS: tuple[dict[str, Any], ...] = (
    {
        "id": "F1_full_file_sha256",
        "fact": "load_frozen_asset streams a SHA-256 over the whole artifact file before loading.",
        "anchors": ((_EW, "actual_sha = sha256_file(path)"),),
    },
    {
        "id": "F2_full_pickle_load_to_cpu",
        "fact": "torch.load(map_location='cpu', weights_only=False) deserialises the entire checkpoint dict into CPU RAM.",
        "anchors": ((_EW, 'raw = torch.load(path, map_location="cpu", weights_only=False)'),),
    },
    {
        "id": "F3_module_build_and_state_copy",
        "fact": "Neural kinds build the module with the training stack and load_state_dict(strict=True) copies the tensors; then .to(device).eval().",
        "anchors": (
            (_EW, "model = build_model(m_name, cfg)"),
            (_EW, 'model.load_state_dict(raw["model_state"], strict=True)'),
            (_EW, "model.to(device).eval()"),
        ),
    },
    {
        "id": "F4_raw_checkpoint_retained",
        "fact": "LoadedAsset keeps raw_checkpoint=raw, so the temporary deserialised payload lives as long as the asset.",
        "anchors": ((_EW, "raw_checkpoint=raw,"),),
    },
    {
        "id": "F5_training_stack_imported_for_every_backend",
        "fact": "export_wrappers imports numpy, torch and the training stack at module import time.",
        "anchors": (
            (_EW, "import torch"),
            (_EW, "from scripts.network_training.neural.model import build_model, model_config_from_checkpoint"),
        ),
    },
    {
        "id": "F6_trt_path_extra_loads",
        "fact": "TRT + discrete: full asset loaded on CPU only for range_grid_km, then deleted; engine file hashed and then read with read_bytes().",
        "anchors": (
            (_JR, 'asset_cpu = load_frozen_asset(config_row, art_path, device="cpu")'),
            (_JR, "del asset_cpu"),
            (_EW, "self.runtime.deserialize_cuda_engine(p.read_bytes())"),
            (_EW, "actual_sha = sha256_file(p)"),
        ),
    },
    {
        "id": "F7_reference_libraries",
        "fact": "GRNN via GrnnRegressor.from_artifact(raw); Bartlett uses raw itself as the model and SplitBartlettRunner expands tables on the device.",
        "anchors": (
            (_EW, "model = GrnnRegressor.from_artifact(raw, device=device)"),
            (_EW, "model = raw"),
            (_EW, "del unit_rep, unit_rep_flat, rep_outer"),
        ),
    },
    {
        "id": "F8_static_resource_double_load",
        "fact": "_worker_static_resource loads the asset on CPU (with MACs profiling), then _load_config_runner loads it again when CUDA is visible; peak is cumulative ru_maxrss.",
        "anchors": (
            (_JR, 'asset = load_frozen_asset(row, art_path, device="cpu")'),
            (_JR, "res = profile_static_resources(asset, compute_macs=True)"),
            (_JR, 'ctx = _load_config_runner(row, bundle_dir, "gpu_static" if row["static_gpu"] else "gpu_native")'),
            (_JR, "ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss"),
        ),
    },
)

SLIM_LOADER_MINIMUM_SET: tuple[str, ...] = (
    "active parameters and persistent buffers with identical name/shape/dtype/bytes",
    "non-persistent buffers the forward path needs (stored or deterministically rebuilt, declared)",
    "prototype memory bank rows (mem_z/mem_y/mem_e/mem_str) and the validity selection",
    "target_mean_km / target_std_km and discrete range/class grids",
    "input_signature (frequency axis, element depth axis, pair index axis)",
    "discrete-grid source declaration (authoritative tensor or metadata entry)",
    "source checkpoint SHA-256 and loader version",
)

LOADER_DOCS = (
    "R1 loader audit (code-derived): "
    + " | ".join(f"{f['id']}: {f['fact']}" for f in R1_LOADER_FACTS)
    + " || Minimum set kept by a slim loader: "
    + "; ".join(SLIM_LOADER_MINIMUM_SET)
    + " || "
    + NOT_VERIFIED_NOTE
)
docs = LOADER_DOCS  # alias required by the R2 contract ("docs" string constant)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


_DTYPE_ELEM_SIZES: dict[str, int] = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
    "int8": 1,
    "uint8": 1,
    "int16": 2,
    "int32": 4,
    "int64": 8,
    "bool": 1,
    "complex64": 8,
    "complex128": 16,
}


class BytesTensor:
    """Pure-stdlib tensor container carrying raw little-endian bytes for offline slim payload tests."""

    def __init__(self, shape: Sequence[int], dtype: str, raw_bytes: bytes) -> None:
        self.shape = tuple(int(s) for s in shape)
        self.dtype = _dtype_name(dtype)
        elem = _DTYPE_ELEM_SIZES.get(self.dtype)
        if elem is None:
            raise ValueError(f"unsupported dtype for BytesTensor: {self.dtype!r}")
        self._elem = elem
        self._raw = bytes(raw_bytes)
        expected = self.numel() * self._elem
        if len(self._raw) != expected:
            raise ValueError(f"raw_bytes length {len(self._raw)} != expected {expected} for shape={self.shape} dtype={self.dtype}")

    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    def element_size(self) -> int:
        return self._elem

    def tobytes(self) -> bytes:
        return self._raw

    @classmethod
    def from_floats(cls, shape: Sequence[int], values: Sequence[float], dtype: str = "float32") -> "BytesTensor":
        dname = _dtype_name(dtype)
        fmt = "<f" if dname == "float32" else ("<d" if dname == "float64" else None)
        if fmt is None:
            raise ValueError(f"from_floats supports float32/float64, got {dtype!r}")
        raw = b"".join(struct.pack(fmt, float(v)) for v in values)
        return cls(shape, dname, raw)

    @classmethod
    def from_int64(cls, shape: Sequence[int], values: Sequence[int]) -> "BytesTensor":
        raw = b"".join(struct.pack("<q", int(v)) for v in values)
        return cls(shape, "int64", raw)

    def as_dict(self) -> dict[str, Any]:
        return {
            "__slim_tensor__": True,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "nbytes": len(self._raw),
            "data_b64": base64.b64encode(self._raw).decode("ascii"),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BytesTensor":
        raw = d.get("raw_bytes")
        if raw is None:
            raw = base64.b64decode(str(d["data_b64"]).encode("ascii"))
        return cls(d["shape"], str(d["dtype"]), bytes(raw))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path | str, data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def classify_tensor(name: str) -> str:
    parts = [p.lower() for p in name.split(".")]
    last = parts[-1]
    if last in PROTOTYPE_TENSOR_NAMES or last.startswith("mem_"):
        return ROLE_PROTOTYPE
    if any(last.endswith(s) for s in TRAINING_COUNTER_SUFFIXES):
        return ROLE_TRAINING_COUNTER
    if any(frag in last for frag in TRAINING_ACCUMULATOR_FRAGMENTS):
        return ROLE_TRAINING_ACCUMULATOR
    if any(parts[0].startswith(pref) for pref in _OPTIMIZER_PREFIXES):
        return ROLE_OPTIMIZER
    if any(last.endswith(s) for s in GRID_NAME_SUFFIXES) or last.startswith("range_grid"):
        return ROLE_GRID
    return ROLE_TENSOR


def is_waivable_tensor(name: str, entry: "TensorManifestEntry | None" = None) -> bool:
    """Only training counters, training accumulators and optimizer state may be waived.

    Active weights, prototypes (``mem_*``), ``extra_state``, and discrete grids
    (``range_grid*``) can NEVER be waived via ``allowed_missing``.
    """
    low = str(name).lower()
    leaf = low.split(".")[-1]
    if any(frag in low for frag in _FORBIDDEN_WAIVER_FRAGMENTS):
        return False
    if leaf in PROTOTYPE_TENSOR_NAMES or leaf.startswith("mem_"):
        return False
    if any(leaf.endswith(s) for s in GRID_NAME_SUFFIXES):
        return False
    role = entry.role if entry is not None else classify_tensor(name)
    if entry is not None and entry.is_prototype:
        return False
    return role in WAIVABLE_ROLES


@dataclass(frozen=True)
class TensorManifestEntry:
    name: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int
    persistent: bool = True
    is_prototype: bool = False
    role: str = ROLE_TENSOR
    sha256: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "nbytes": self.nbytes,
            "persistent": self.persistent,
            "is_prototype": self.is_prototype,
            "role": self.role,
            "sha256": self.sha256,
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "TensorManifestEntry":
        return TensorManifestEntry(
            name=str(d["name"]),
            shape=tuple(int(x) for x in d["shape"]),
            dtype=str(d["dtype"]),
            nbytes=int(d["nbytes"]),
            persistent=bool(d.get("persistent", True)),
            is_prototype=bool(d.get("is_prototype", False)),
            role=str(d.get("role", ROLE_TENSOR)),
            sha256=d.get("sha256"),
        )


@dataclass(frozen=True)
class TensorManifest:
    """Pure-data tensor inventory of one loader variant.

    ``input_signature`` is compared by canonical-JSON equality (exact: frozen axes).
    ``grid_source`` names where a discrete range/class grid comes from, e.g.
    ``{"tensor": "range_grid_km", "origin": "model_state", "sha256": "..."}``.
    """

    label: str
    entries: tuple[TensorManifestEntry, ...]
    input_signature: Mapping[str, Any] | None = None
    grid_source: Mapping[str, Any] | None = None
    loader_variant: str = "unspecified"

    def __post_init__(self) -> None:
        names = [e.name for e in self.entries]
        if len(set(names)) != len(names):
            dup = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"duplicate tensor names in manifest {self.label!r}: {dup}")

    @property
    def by_name(self) -> dict[str, TensorManifestEntry]:
        return {e.name: e for e in self.entries}

    @property
    def total_bytes(self) -> int:
        return sum(e.nbytes for e in self.entries)

    @property
    def persistent_bytes(self) -> int:
        return sum(e.nbytes for e in self.entries if e.persistent)

    @property
    def prototype_bytes(self) -> int:
        return sum(e.nbytes for e in self.entries if e.is_prototype)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": DEPLOY_LOADER_SCHEMA_VERSION,
            "label": self.label,
            "loader_variant": self.loader_variant,
            "input_signature": None if self.input_signature is None else json.loads(_canon(self.input_signature)),
            "grid_source": None if self.grid_source is None else json.loads(_canon(self.grid_source)),
            "total_bytes": self.total_bytes,
            "entries": [e.as_dict() for e in self.entries],
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "TensorManifest":
        return TensorManifest(
            label=str(d["label"]),
            entries=tuple(TensorManifestEntry.from_dict(e) for e in d["entries"]),
            input_signature=d.get("input_signature"),
            grid_source=d.get("grid_source"),
            loader_variant=str(d.get("loader_variant", "unspecified")),
        )


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _dtype_name(dtype: Any) -> str:
    s = str(dtype)
    return s[len("torch.") :] if s.startswith("torch.") else s


def _is_tensor_like(obj: Any) -> bool:
    return all(hasattr(obj, a) for a in ("shape", "dtype", "numel", "element_size"))


def _tensor_raw_bytes(t: Any, torch_mod: Any | None = None) -> bytes:
    """Extract raw contiguous bytes from a BytesTensor or a torch.Tensor (including 0-D scalars)."""
    if isinstance(t, BytesTensor):
        return t.tobytes()
    if hasattr(t, "tobytes") and not hasattr(t, "detach"):
        return bytes(t.tobytes())
    torch = _import_torch() if torch_mod is None else torch_mod
    cpu = t.detach().cpu().contiguous()
    if not cpu.numel():
        return b""
    # reshape(-1) avoids PyTorch RuntimeError when viewing 0-D scalar tensors as uint8.
    raw_u8 = cpu.reshape(-1).view(torch.uint8)
    try:
        return raw_u8.numpy().tobytes()
    except Exception:  # noqa: BLE001 - fallback when numpy bridge is unavailable
        return bytes(raw_u8.tolist())


def extract_manifest_from_state_dict(
    sd: Mapping[str, Any],
    *,
    label: str = "state_dict",
    loader_variant: str = "unspecified",
    non_persistent: Mapping[str, Any] | None = None,
    input_signature: Mapping[str, Any] | None = None,
    grid_source: Mapping[str, Any] | None = None,
    sha256: bool = False,
) -> TensorManifest:
    """Build a manifest from a state dict (``name -> tensor``).

    Tensor-likes only need ``.shape``, ``.dtype``, ``.numel()`` and ``.element_size()``.
    With ``sha256=True``, ``BytesTensor`` (and pure-stdlib ``.tobytes()`` fixtures)
    are hashed with stdlib ``hashlib``; PyTorch tensors import ``torch`` lazily and
    use ``.reshape(-1).view(torch.uint8)`` so 0-D scalars never crash.
    """
    items: list[tuple[str, Any, bool]] = [(str(k), v, True) for k, v in sd.items()]
    items += [(str(k), v, False) for k, v in (non_persistent or {}).items()]
    needs_torch = sha256 and any(
        _is_tensor_like(t) and not (isinstance(t, BytesTensor) or (hasattr(t, "tobytes") and not hasattr(t, "detach")))
        for _name, t, _p in items
    )
    torch = _import_torch() if needs_torch else None
    entries: list[TensorManifestEntry] = []
    for name, t, persistent in items:
        if not _is_tensor_like(t):
            continue
        role = classify_tensor(name)
        digest = _sha256_bytes(_tensor_raw_bytes(t, torch)) if sha256 else None
        entries.append(
            TensorManifestEntry(
                name=name,
                shape=tuple(int(x) for x in t.shape),
                dtype=_dtype_name(t.dtype),
                nbytes=int(t.numel()) * int(t.element_size()),
                persistent=persistent,
                is_prototype=role == ROLE_PROTOTYPE,
                role=role,
                sha256=digest,
            )
        )
    return TensorManifest(
        label=label,
        entries=tuple(entries),
        input_signature=input_signature,
        grid_source=grid_source,
        loader_variant=loader_variant,
    )


# ---------------------------------------------------------------------------
# Bounded-read wraparound check
# ---------------------------------------------------------------------------


def windowed_read_check(
    indices: Sequence[int],
    wrap_to_zero: bool,
    *,
    n_windows: int = 700,
    source_digests: Sequence[str] | None = None,
    bounded_digests: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Check a bounded reader's window-index sequence against the full-input reader.

    ``indices[k]`` is the source window index the bounded reader served for request ``k``.
    The full reader would serve ``k`` when ``k < n_windows``; with ``wrap_to_zero`` the
    request ``k`` maps to ``k % n_windows`` (wrap back to window 0), otherwise any
    ``k >= n_windows`` is out of range.  Optionally the per-window content digests of the
    bounded reader are compared with the source digests at the same source index.
    """
    reasons: list[dict[str, Any]] = []
    first_mismatch: dict[str, Any] | None = None
    wrapped = 0
    out_of_range = 0
    for k, got in enumerate(indices):
        if k >= n_windows and not wrap_to_zero:
            out_of_range += 1
            expected: int | None = None
        else:
            expected = k % n_windows
            if k >= n_windows:
                wrapped += 1
        if expected is None or int(got) != expected or not (0 <= int(got) < n_windows):
            if first_mismatch is None:
                first_mismatch = {"request": k, "got": int(got), "expected": expected}
    ok = first_mismatch is None
    if not ok:
        reasons.append({"code": R_WINDOW, "detail": first_mismatch})
    digest_checked = 0
    if source_digests is not None or bounded_digests is not None:
        if source_digests is None or bounded_digests is None or len(bounded_digests) != len(indices):
            ok = False
            reasons.append({"code": R_WINDOW, "detail": "digest sequences missing or length != number of requests"})
        else:
            for k, (idx, dg) in enumerate(zip(indices, bounded_digests)):
                if not (0 <= int(idx) < len(source_digests)) or source_digests[int(idx)] != dg:
                    ok = False
                    reasons.append({"code": R_WINDOW, "detail": {"request": k, "source_index": int(idx), "digest_mismatch": True}})
                    break
                digest_checked += 1
    return {
        "ok": ok,
        "n_requests": len(indices),
        "n_windows": n_windows,
        "wrap_to_zero": bool(wrap_to_zero),
        "wrapped_requests": wrapped,
        "out_of_range_requests": out_of_range,
        "first_mismatch": first_mismatch,
        "digests_checked": digest_checked,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Equivalence report
# ---------------------------------------------------------------------------


@dataclass
class LoaderEquivalenceReport:
    full_label: str
    slim_label: str
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    shape_mismatch: list[dict[str, Any]] = field(default_factory=list)
    dtype_mismatch: list[dict[str, Any]] = field(default_factory=list)
    bytes_mismatch: list[dict[str, Any]] = field(default_factory=list)
    persistence_mismatch: list[dict[str, Any]] = field(default_factory=list)
    prototype_mismatch: list[dict[str, Any]] = field(default_factory=list)
    sha256_mismatch: list[dict[str, Any]] = field(default_factory=list)
    illegal_waivers: list[dict[str, Any]] = field(default_factory=list)
    input_signature_diff: list[str] = field(default_factory=list)
    grid_source_diff: list[str] = field(default_factory=list)
    waived: list[dict[str, Any]] = field(default_factory=list)
    windowed_read: dict[str, Any] | None = None
    reasons: list[dict[str, Any]] = field(default_factory=list)
    n_compared: int = 0
    notes: list[str] = field(default_factory=lambda: [NOT_VERIFIED_NOTE])

    @property
    def PASS(self) -> bool:  # noqa: N802 - name fixed by the R2 contract
        return not self.reasons

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": DEPLOY_LOADER_SCHEMA_VERSION,
            "PASS": self.PASS,
            "full_label": self.full_label,
            "slim_label": self.slim_label,
            "n_compared": self.n_compared,
            "missing": self.missing,
            "extra": self.extra,
            "shape_mismatch": self.shape_mismatch,
            "dtype_mismatch": self.dtype_mismatch,
            "bytes_mismatch": self.bytes_mismatch,
            "persistence_mismatch": self.persistence_mismatch,
            "prototype_mismatch": self.prototype_mismatch,
            "sha256_mismatch": self.sha256_mismatch,
            "illegal_waivers": self.illegal_waivers,
            "input_signature_diff": self.input_signature_diff,
            "grid_source_diff": self.grid_source_diff,
            "waived": self.waived,
            "windowed_read": self.windowed_read,
            "reasons": self.reasons,
            "reason_codes": sorted({r["code"] for r in self.reasons}),
            "notes": self.notes,
        }


def _dict_diff(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None, prefix: str = "") -> list[str]:
    if a is None and b is None:
        return []
    if a is None or b is None:
        return [f"{prefix or '<root>'}: {'absent' if a is None else 'present'} in full, {'absent' if b is None else 'present'} in slim"]
    out: list[str] = []
    for k in sorted(set(a) | set(b), key=str):
        p = f"{prefix}{k}"
        if k not in a:
            out.append(f"{p}: only in slim")
        elif k not in b:
            out.append(f"{p}: only in full")
        elif isinstance(a[k], Mapping) and isinstance(b[k], Mapping):
            out.extend(_dict_diff(a[k], b[k], p + "."))
        elif _canon(a[k]) != _canon(b[k]):
            out.append(f"{p}: {_canon(a[k])[:80]} != {_canon(b[k])[:80]}")
    return out


def compare_manifests(
    full: TensorManifest,
    slim: TensorManifest,
    *,
    allowed_missing: Mapping[str, str] | Sequence[str] = (),
    windowed_read: Mapping[str, Any] | None = None,
    require_sha256: bool = True,
) -> LoaderEquivalenceReport:
    """Item-by-item comparison of the legacy (full) and slim loader manifests.

    * Only training counters, training accumulators, and optimizer state may be waived
      via ``allowed_missing``; attempting to waive active weights, prototypes
      (``mem_*``), ``extra_state``, or discrete grids (``range_grid*``) fails with
      ``R_ILLEGAL_WAIVER``.
    * With ``require_sha256=True`` (default), missing ``sha256`` on EITHER side is
      a ``R_SHA`` failure.  Even when ``require_sha256=False``, asymmetric presence
      (one side has ``sha256`` and the other is ``None``) still fails ``R_SHA``.
    """
    rep = LoaderEquivalenceReport(full_label=full.label, slim_label=slim.label)
    waivers = dict(allowed_missing) if isinstance(allowed_missing, Mapping) else {str(n): "declared droppable" for n in allowed_missing}
    fa, sa = full.by_name, slim.by_name
    if not full.entries:
        rep.reasons.append({"code": R_EMPTY, "detail": "full manifest has no tensors"})
    if not slim.entries:
        rep.reasons.append({"code": R_EMPTY, "detail": "slim manifest has no tensors"})

    # Reject any illegal waiver declaration upfront (even if key is not a tensor, e.g. extra_state).
    illegal_names: set[str] = set()
    for wname, wreason in sorted(waivers.items()):
        entry = fa.get(wname)
        if not is_waivable_tensor(wname, entry):
            illegal_names.add(wname)
            rep.illegal_waivers.append(
                {
                    "name": wname,
                    "role": entry.role if entry is not None else classify_tensor(wname),
                    "is_prototype": entry.is_prototype if entry is not None else False,
                    "attempted_reason": wreason,
                }
            )

    for name in sorted(fa):
        if name not in sa:
            if name in waivers and name not in illegal_names:
                rep.waived.append({"name": name, "reason": waivers[name], "nbytes": fa[name].nbytes, "role": fa[name].role})
            else:
                rep.missing.append(name)
            continue
        rep.n_compared += 1
        f, s = fa[name], sa[name]
        if f.shape != s.shape:
            rep.shape_mismatch.append({"name": name, "full": list(f.shape), "slim": list(s.shape)})
        if f.dtype != s.dtype:
            rep.dtype_mismatch.append({"name": name, "full": f.dtype, "slim": s.dtype})
        if f.nbytes != s.nbytes:
            rep.bytes_mismatch.append({"name": name, "full": f.nbytes, "slim": s.nbytes})
        if f.persistent != s.persistent:
            rep.persistence_mismatch.append({"name": name, "full": f.persistent, "slim": s.persistent})
        if f.is_prototype != s.is_prototype:
            rep.prototype_mismatch.append({"name": name, "full": f.is_prototype, "slim": s.is_prototype})
        if f.sha256 is None or s.sha256 is None:
            if require_sha256 or (f.sha256 is None) != (s.sha256 is None):
                rep.sha256_mismatch.append(
                    {
                        "name": name,
                        "full": f.sha256,
                        "slim": s.sha256,
                        "reason": "asymmetric_sha256" if (f.sha256 is None) != (s.sha256 is None) else "missing_sha256",
                    }
                )
        elif f.sha256 != s.sha256:
            rep.sha256_mismatch.append({"name": name, "full": f.sha256, "slim": s.sha256, "reason": "digest_mismatch"})
    rep.extra = sorted(n for n in sa if n not in fa)

    rep.input_signature_diff = _dict_diff(full.input_signature, slim.input_signature)
    rep.grid_source_diff = _dict_diff(full.grid_source, slim.grid_source)
    if windowed_read is not None:
        rep.windowed_read = dict(windowed_read)

    def add(code: str, items: Sequence[Any]) -> None:
        if items:
            rep.reasons.append({"code": code, "detail": list(items)})

    add(R_ILLEGAL_WAIVER, rep.illegal_waivers)
    add(R_MISSING, rep.missing)
    add(R_EXTRA, rep.extra)
    add(R_SHAPE, rep.shape_mismatch)
    add(R_DTYPE, rep.dtype_mismatch)
    add(R_BYTES, rep.bytes_mismatch)
    add(R_PERSIST, rep.persistence_mismatch)
    add(R_PROTO, rep.prototype_mismatch)
    add(R_SHA, rep.sha256_mismatch)
    add(R_INPUT_SIG, rep.input_signature_diff)
    add(R_GRID, rep.grid_source_diff)
    if rep.windowed_read is not None and not rep.windowed_read.get("ok", False):
        rep.reasons.append({"code": R_WINDOW, "detail": rep.windowed_read.get("reasons") or "windowed read check failed"})
    return rep


def slim_file_size_report(
    full_file: int | str | Path,
    slim_file: int | str | Path,
    *,
    full_manifest: TensorManifest | None = None,
    slim_manifest: TensorManifest | None = None,
) -> dict[str, Any]:
    """Report the new slim file size next to the legacy file (bytes and MiB).

    Arguments may be byte counts or paths.  The slim size is filed under the slim loader
    variant; it must never replace the legacy deployment's number.
    """

    def size(x: int | str | Path) -> int:
        return int(x) if isinstance(x, int) else int(Path(x).stat().st_size)

    fb, sb = size(full_file), size(slim_file)
    rep: dict[str, Any] = {
        "full_file_bytes": fb,
        "full_file_mib": fb / (1024 * 1024),
        "slim_file_bytes": sb,
        "slim_file_mib": sb / (1024 * 1024),
        "slim_over_full_ratio": (sb / fb) if fb else None,
        "reduction_bytes": fb - sb,
        "loader_variant_of_slim_number": "slim_deploy",
        "must_not_replace_legacy_number": True,
        "note": NOT_VERIFIED_NOTE,
    }
    if full_manifest is not None:
        rep["full_tensor_bytes"] = full_manifest.total_bytes
        rep["full_non_tensor_overhead_bytes"] = fb - full_manifest.total_bytes
    if slim_manifest is not None:
        rep["slim_tensor_bytes"] = slim_manifest.total_bytes
        rep["slim_non_tensor_overhead_bytes"] = sb - slim_manifest.total_bytes
    return rep


# ---------------------------------------------------------------------------
# Slim payload export & load (supports both real PyTorch checkpoints & stdlib fixtures)
# ---------------------------------------------------------------------------


def slim_payload_schema() -> dict[str, Any]:
    """Layout a slim deployment payload has on disk."""
    return {
        "format": SLIM_PAYLOAD_FORMAT,
        "loader_identity": SLIM_LOADER_IDENTITY,
        "keys": {
            "tensors": "name -> tensor, active weights, persistent buffers, prototypes and grids (minus legal waivers)",
            "non_persistent": "optional non-persistent buffers required by forward path",
            "manifest": "TensorManifest.as_dict() of the slim payload (full per-tensor SHA-256)",
            "input_signature": "copied unchanged from the source checkpoint",
            "grid_source": "provenance of authoritative discrete range/class grid",
            "range_grid_km": "discrete range grid tensor or metadata list when applicable",
            "prototype_validity": "row selection / validity metadata for mem_z/mem_y/mem_e/mem_str",
            "extra_state": "copied extra_state required at inference",
            "scalars": "target_mean_km / target_std_km and inference config scalars",
            "source_checkpoint_sha256": "sha256 of the legacy artifact the payload was derived from",
            "loader_identity": "pinned to 'slim_deploy'",
            "loader_version": "pinned version string of the slim loader",
        },
        "must_not_contain": list(STRIPPED_CHECKPOINT_KEYS),
    }


def _coerce_fixture_tensor(val: Any) -> Any:
    if isinstance(val, Mapping) and ("__slim_tensor__" in val or ("shape" in val and "dtype" in val and ("data_b64" in val or "raw_bytes" in val))):
        return BytesTensor.from_dict(val)
    return val


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, BytesTensor):
        return obj.as_dict()
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if _is_tensor_like(obj):
        raw = _tensor_raw_bytes(obj)
        return BytesTensor(tuple(int(x) for x in obj.shape), _dtype_name(obj.dtype), raw).as_dict()
    return str(obj)


def _is_json_file(path: Path) -> bool:
    if path.suffix.lower() == ".json":
        return True
    if not path.is_file():
        return False
    with path.open("rb") as fh:
        head = fh.read(16).lstrip()
    return head.startswith(b"{")


def _load_source_checkpoint(
    source_checkpoint: str | Path | Mapping[str, Any],
) -> tuple[dict[str, Any], int, str, bool]:
    """Return (raw_dict, legacy_bytes, source_sha256, is_torch_backend)."""
    if isinstance(source_checkpoint, Mapping):
        raw = dict(source_checkpoint)
        serialized = json.dumps(_json_safe(raw), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        has_torch = any(
            hasattr(v, "detach")
            for k in ("model_state", "state_dict", "tensors")
            if isinstance(raw.get(k), Mapping)
            for v in raw[k].values()
        )
        return raw, len(serialized), _sha256_bytes(serialized), has_torch

    src = Path(source_checkpoint)
    if _is_json_file(src):
        data = src.read_bytes()
        raw = json.loads(data.decode("utf-8"))
        if not isinstance(raw, dict):
            raise DeployLoaderError(f"source checkpoint JSON must be an object: {src}")
        return raw, len(data), _sha256_bytes(data), False

    torch = _import_torch()
    if not src.is_file():
        raise FileNotFoundError(f"source checkpoint not found: {src}")
    legacy_bytes = int(src.stat().st_size)
    source_sha = _sha256_file(src)
    raw = torch.load(str(src), map_location="cpu", weights_only=False)
    if not isinstance(raw, Mapping):
        raise DeployLoaderError(f"expected mapping checkpoint in {src}, got {type(raw).__name__}")
    return dict(raw), legacy_bytes, source_sha, True


def _resolve_grid_provenance(
    slim_tensors: Mapping[str, Any],
    raw: Mapping[str, Any],
    slim_manifest: TensorManifest,
) -> tuple[Any, dict[str, Any] | None]:
    existing_gs = raw.get("grid_source")
    for name in sorted(slim_tensors):
        if classify_tensor(name) == ROLE_GRID:
            entry = slim_manifest.by_name[name]
            prov = dict(existing_gs) if isinstance(existing_gs, Mapping) else {}
            prov.setdefault("tensor", name)
            prov.setdefault("origin", "model_state")
            prov["sha256"] = entry.sha256
            prov["shape"] = list(entry.shape)
            prov["dtype"] = entry.dtype
            return slim_tensors[name], prov
    for key in GRID_NAME_SUFFIXES:
        if key in raw and raw[key] is not None:
            val = _coerce_fixture_tensor(raw[key])
            if _is_tensor_like(val):
                raw_b = _tensor_raw_bytes(val)
                prov = dict(existing_gs) if isinstance(existing_gs, Mapping) else {}
                prov.setdefault("tensor", key)
                prov.setdefault("origin", "checkpoint_metadata")
                prov["sha256"] = _sha256_bytes(raw_b)
                prov["shape"] = [int(x) for x in val.shape]
                prov["dtype"] = _dtype_name(val.dtype)
                return val, prov
            if isinstance(val, (list, tuple)):
                canon = _canon(list(val)).encode("utf-8")
                prov = dict(existing_gs) if isinstance(existing_gs, Mapping) else {}
                prov.setdefault("tensor", key)
                prov.setdefault("origin", "checkpoint_metadata")
                prov["sha256"] = _sha256_bytes(canon)
                prov["n"] = len(val)
                return list(val), prov
    return None, (dict(existing_gs) if isinstance(existing_gs, Mapping) else None)


def _inference_state_digest(payload: Mapping[str, Any]) -> str:
    # Non-tensor model state (especially CPK support tables) is not represented
    # by the flat parameter manifest. Bind it and all normalization metadata too.
    keys = ("config_id", "source_checkpoint_sha256", "input_signature", "extra_state",
            "scalars", "range_grid_km", "prototype_validity", "grid_source")
    doc = {k: _json_safe(payload.get(k)) for k in keys}
    return _sha256_bytes(json.dumps(doc, sort_keys=True, allow_nan=False).encode("utf-8"))


def export_slim_payload(
    source_checkpoint: str | Path | Mapping[str, Any],
    out_path: str | Path,
    *,
    config_row: Mapping[str, Any] | None = None,
    allowed_missing: Mapping[str, str] | Sequence[str] = (),
    loader_version: str = "slim_deploy-v1",
    strip_training_artifacts: bool = True,
) -> dict[str, Any]:
    """Export an inference-only slim payload from a PyTorch checkpoint or pure-Python dict fixture.

    * Extracts and persists active weights, persistent buffers, non-persistent buffers,
      prototypes (``mem_z/mem_y/mem_e/mem_str``), ``extra_state``, discrete ``range_grid_km``
      with provenance, ``input_signature``, ``loader_identity="slim_deploy"``, and a full
      per-tensor SHA-256 manifest.
    * Cleanly strips optimizer, scheduler, trainer state, training counters and training
      accumulators while refusing to waive active weights, prototypes, ``extra_state``, or grids.
    * Atomically writes ``out_path`` (tmp + fsync + ``os.replace``) only after strict
      ``compare_manifests(..., require_sha256=True)`` passes.
    """
    if not isinstance(loader_version, str) or not loader_version.strip():
        raise DeployLoaderError("loader_version must be a non-empty string")
    raw, legacy_bytes, source_sha, is_torch_src = _load_source_checkpoint(source_checkpoint)

    raw_sd = raw.get("model_state")
    if raw_sd is None:
        raw_sd = raw.get("state_dict")
    if raw_sd is None and isinstance(raw.get("tensors"), Mapping):
        raw_sd = raw["tensors"]
    if not isinstance(raw_sd, Mapping) or not raw_sd:
        raise DeployLoaderError("source checkpoint missing non-empty 'model_state' / 'state_dict'")

    sd: dict[str, Any] = {str(k): _coerce_fixture_tensor(v) for k, v in raw_sd.items()}
    raw_np = raw.get("non_persistent") or {}
    non_persistent: dict[str, Any] = (
        {str(k): _coerce_fixture_tensor(v) for k, v in raw_np.items()}
        if isinstance(raw_np, Mapping)
        else {}
    )
    input_sig = raw.get("input_signature")
    if input_sig is None and isinstance(raw.get("metadata"), Mapping):
        input_sig = raw["metadata"].get("input_signature")

    user_waivers = (
        dict(allowed_missing)
        if isinstance(allowed_missing, Mapping)
        else {str(n): "declared droppable" for n in allowed_missing}
    )
    for wname in sorted(user_waivers):
        if not is_waivable_tensor(wname):
            raise DeployLoaderError(
                f"[{R_ILLEGAL_WAIVER}] refusing to waive protected tensor/state {wname!r}"
            )

    waiver_map: dict[str, str] = {}
    slim_tensors: dict[str, Any] = {}
    for name, val in sd.items():
        if not _is_tensor_like(val):
            continue
        role = classify_tensor(name)
        if name in user_waivers:
            waiver_map[name] = user_waivers[name]
            continue
        if strip_training_artifacts and role in WAIVABLE_ROLES:
            waiver_map[name] = f"stripped {role}"
            continue
        slim_tensors[name] = val

    # Compute initial manifests with SHA-256 to derive authoritative grid provenance.
    tmp_slim_manifest = extract_manifest_from_state_dict(
        slim_tensors,
        label="slim_deploy",
        loader_variant=SLIM_LOADER_IDENTITY,
        non_persistent=non_persistent,
        input_signature=input_sig,
        sha256=True,
    )
    grid_val, grid_source = _resolve_grid_provenance(slim_tensors, raw, tmp_slim_manifest)
    full_manifest = extract_manifest_from_state_dict(
        sd,
        label="legacy_full",
        loader_variant="legacy_full",
        non_persistent=non_persistent,
        input_signature=input_sig,
        grid_source=grid_source,
        sha256=True,
    )
    slim_manifest = extract_manifest_from_state_dict(
        slim_tensors,
        label="slim_deploy",
        loader_variant=SLIM_LOADER_IDENTITY,
        non_persistent=non_persistent,
        input_signature=input_sig,
        grid_source=grid_source,
        sha256=True,
    )
    equiv = compare_manifests(
        full_manifest,
        slim_manifest,
        allowed_missing=waiver_map,
        require_sha256=True,
    )
    if not equiv.PASS:
        raise DeployLoaderError(f"slim payload failed manifest equivalence: {equiv.reasons}")

    stripped_top_keys = sorted(k for k in STRIPPED_CHECKPOINT_KEYS if k in raw)
    extra_state = dict(raw["extra_state"]) if isinstance(raw.get("extra_state"), Mapping) else {}
    if "_extra_state" in raw_sd:
        # load_state_dict delegates validation (IDs, validity, shapes) to set_extra_state.
        if not isinstance(raw_sd["_extra_state"], Mapping) or "_extra_state" in extra_state:
            raise DeployLoaderError("invalid or ambiguous model_state._extra_state")
        extra_state["_extra_state"] = raw_sd["_extra_state"]
    scalars: dict[str, Any] = {}
    for sk in ("target_mean_km", "target_std_km", "model_name", "method", "model_config", "config"):
        if sk in raw and raw[sk] is not None:
            scalars[sk] = raw[sk]
        elif sk in extra_state and extra_state[sk] is not None:
            scalars[sk] = extra_state[sk]
    proto_validity = raw.get("prototype_validity")
    if proto_validity is None and "prototype_validity" in extra_state:
        proto_validity = extra_state["prototype_validity"]

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    has_torch_tensors = is_torch_src or any(hasattr(v, "detach") for v in slim_tensors.values())
    write_json = (not has_torch_tensors) or out_p.suffix.lower() == ".json"

    payload: dict[str, Any] = {
        "format": SLIM_PAYLOAD_FORMAT,
        "schema_version": DEPLOY_LOADER_SCHEMA_VERSION,
        "loader_identity": SLIM_LOADER_IDENTITY,
        "loader_version": loader_version,
        "source_checkpoint_sha256": source_sha,
        "config_id": None if not config_row else config_row.get("config_id"),
        "tensors": {k: (v.as_dict() if write_json and isinstance(v, BytesTensor) else v) for k, v in slim_tensors.items()},
        "non_persistent": {k: (v.as_dict() if write_json and isinstance(v, BytesTensor) else v) for k, v in non_persistent.items()},
        "extra_state": _json_safe(extra_state) if write_json else extra_state,
        "scalars": _json_safe(scalars) if write_json else scalars,
        "range_grid_km": _json_safe(grid_val) if write_json else grid_val,
        "grid_source": grid_source,
        "input_signature": input_sig,
        "prototype_validity": _json_safe(proto_validity) if write_json else proto_validity,
        "manifest": slim_manifest.as_dict(),
        "stripped_checkpoint_keys": stripped_top_keys,
        "stripped_tensors": sorted(waiver_map),
    }

    payload["inference_state_sha256"] = _inference_state_digest(payload)
    if write_json:
        encoded = (json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        _atomic_write_bytes(out_p, encoded)
    else:
        torch = _import_torch()
        fd, tmp_name = tempfile.mkstemp(prefix=f".{out_p.name}.", suffix=".tmp", dir=str(out_p.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            torch.save(payload, str(tmp_path))
            with tmp_path.open("rb") as fh:
                os.fsync(fh.fileno())
            os.replace(tmp_path, out_p)
        except BaseException:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise

    slim_bytes = int(out_p.stat().st_size)
    size_rep = slim_file_size_report(
        legacy_bytes,
        slim_bytes,
        full_manifest=full_manifest,
        slim_manifest=slim_manifest,
    )
    size_rep["legacy_bytes"] = legacy_bytes
    size_rep["slim_bytes"] = slim_bytes
    return {
        "format": SLIM_PAYLOAD_FORMAT,
        "loader_identity": SLIM_LOADER_IDENTITY,
        "loader_version": loader_version,
        "out_path": str(out_p),
        "out_sha256": _sha256_file(out_p),
        "source_checkpoint_sha256": source_sha,
        "legacy_bytes": legacy_bytes,
        "slim_bytes": slim_bytes,
        "size_report": size_rep,
        "full_manifest": full_manifest,
        "slim_manifest": slim_manifest,
        "equivalence_report": equiv,
        "stripped_checkpoint_keys": stripped_top_keys,
        "stripped_tensors": sorted(waiver_map),
    }


def load_slim_payload(
    path: str | Path,
    *,
    verify_sha256: bool = True,
    expected_input_signature: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load and cryptographically verify a slim deployment payload (JSON fixture or PyTorch file)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"slim payload not found: {p}")
    file_bytes = int(p.stat().st_size)
    file_sha = _sha256_file(p)
    if _is_json_file(p):
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise DeployLoaderError(f"slim payload JSON must be an object: {p}")
    else:
        torch = _import_torch()
        loaded = torch.load(str(p), map_location="cpu", weights_only=False)
        if not isinstance(loaded, Mapping):
            raise DeployLoaderError(f"slim payload must be a mapping: {p}")
        raw = dict(loaded)

    if raw.get("format") != SLIM_PAYLOAD_FORMAT:
        raise DeployLoaderError(f"unexpected slim payload format {raw.get('format')!r} != {SLIM_PAYLOAD_FORMAT!r}")
    if raw.get("loader_identity") != SLIM_LOADER_IDENTITY:
        raise DeployLoaderError(
            f"unexpected loader_identity {raw.get('loader_identity')!r} != {SLIM_LOADER_IDENTITY!r}"
        )
    leaked = sorted(k for k in STRIPPED_CHECKPOINT_KEYS if k in raw)
    if leaked:
        raise DeployLoaderError(f"slim payload contains forbidden training key(s): {leaked}")

    if verify_sha256 and raw.get("inference_state_sha256") != _inference_state_digest(raw):
        raise DeployLoaderError("slim payload integrity verification failed: inference state")
    raw_tensors = raw.get("tensors")
    if not isinstance(raw_tensors, Mapping) or not raw_tensors:
        raise DeployLoaderError("slim payload missing non-empty 'tensors'")
    tensors = {str(k): _coerce_fixture_tensor(v) for k, v in raw_tensors.items()}
    raw_np = raw.get("non_persistent") or {}
    non_persistent = (
        {str(k): _coerce_fixture_tensor(v) for k, v in raw_np.items()}
        if isinstance(raw_np, Mapping)
        else {}
    )
    manifest_dict = raw.get("manifest")
    if not isinstance(manifest_dict, Mapping):
        raise DeployLoaderError("slim payload missing embedded 'manifest'")
    recorded_manifest = TensorManifest.from_dict(manifest_dict)

    observed_manifest = extract_manifest_from_state_dict(
        tensors,
        label="slim_loaded",
        loader_variant=SLIM_LOADER_IDENTITY,
        non_persistent=non_persistent,
        input_signature=raw.get("input_signature"),
        grid_source=raw.get("grid_source"),
        sha256=verify_sha256,
    )
    cmp_rep = compare_manifests(recorded_manifest, observed_manifest, require_sha256=verify_sha256)
    if not cmp_rep.PASS:
        raise DeployLoaderError(f"slim payload integrity verification failed: {cmp_rep.reasons}")

    if expected_input_signature is not None:
        sig_diff = _dict_diff(expected_input_signature, raw.get("input_signature"))
        if sig_diff:
            raise DeployLoaderError(f"[{R_INPUT_SIG}] input_signature mismatch: {sig_diff}")

    grid_val = _coerce_fixture_tensor(raw.get("range_grid_km"))
    prototypes = {k: v for k, v in tensors.items() if classify_tensor(k) == ROLE_PROTOTYPE}
    return {
        "format": SLIM_PAYLOAD_FORMAT,
        "loader_identity": SLIM_LOADER_IDENTITY,
        "loader_version": raw.get("loader_version"),
        "config_id": raw.get("config_id"),
        "source_checkpoint_sha256": raw.get("source_checkpoint_sha256"),
        "tensors": tensors,
        "non_persistent": non_persistent,
        "prototypes": prototypes,
        "extra_state": raw.get("extra_state") or {},
        "scalars": raw.get("scalars") or {},
        "range_grid_km": grid_val,
        "grid_source": raw.get("grid_source"),
        "input_signature": raw.get("input_signature"),
        "prototype_validity": raw.get("prototype_validity"),
        "manifest": recorded_manifest,
        "sha256_verified": bool(verify_sha256),
        "file_bytes": file_bytes,
        "file_sha256": file_sha,
    }


# ---------------------------------------------------------------------------
# 700-window numerical equivalence gate
# ---------------------------------------------------------------------------


def _quantile_r7(xs: Sequence[float], q: float) -> float:
    s = sorted(float(v) for v in xs)
    n = len(s)
    if n == 1:
        return s[0]
    h = (n - 1) * float(q)
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    t = h - lo
    a, b = s[lo], s[hi]
    d = b - a
    return b - d * (1.0 - t) if t >= 0.5 else a + d * t


def verify_numerical_equivalence(
    legacy_preds: Sequence[float],
    slim_preds: Sequence[float],
    *,
    max_abs_diff_tol: float = 1e-5,
    expected_windows: int = 700,
    wraparound_checked: bool = True,
    windowed_read: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Full 700-window numerical equivalence gate comparing legacy vs slim predictions."""
    if isinstance(max_abs_diff_tol, bool) or not isinstance(max_abs_diff_tol, (int, float)) or not math.isfinite(max_abs_diff_tol) or max_abs_diff_tol < 0:
        raise ValueError(f"max_abs_diff_tol must be finite and >= 0, got {max_abs_diff_tol!r}")
    if isinstance(expected_windows, bool) or not isinstance(expected_windows, int) or expected_windows < 1:
        raise ValueError(f"expected_windows must be a positive int, got {expected_windows!r}")

    leg = list(legacy_preds)
    slm = list(slim_preds)
    reasons: list[dict[str, Any]] = []

    if len(leg) != len(slm) or len(leg) != expected_windows:
        reasons.append(
            {
                "code": R_NUMERICAL_LEN,
                "detail": {
                    "n_legacy": len(leg),
                    "n_slim": len(slm),
                    "expected_windows": expected_windows,
                },
            }
        )

    nonfinite_indices: list[int] = []
    diffs: list[float] = []
    abs_diffs: list[float] = []
    n_pair = min(len(leg), len(slm))
    for i in range(n_pair):
        a_raw, b_raw = leg[i], slm[i]
        try:
            a = float(a_raw)
            b = float(b_raw)
        except (TypeError, ValueError):
            nonfinite_indices.append(i)
            continue
        if not (math.isfinite(a) and math.isfinite(b)):
            nonfinite_indices.append(i)
            continue
        d = b - a
        diffs.append(d)
        abs_diffs.append(abs(d))

    if nonfinite_indices:
        reasons.append(
            {
                "code": R_NUMERICAL_NONFINITE,
                "detail": {"count": len(nonfinite_indices), "first_indices": nonfinite_indices[:10]},
            }
        )

    max_abs: float | None = None
    mean_abs: float | None = None
    rmse: float | None = None
    p99_abs: float | None = None
    worst_idx: int | None = None
    worst_signed: float | None = None
    n_exceed = 0
    if abs_diffs:
        max_abs = max(abs_diffs)
        worst_pos = abs_diffs.index(max_abs)
        worst_idx = worst_pos
        worst_signed = diffs[worst_pos]
        mean_abs = math.fsum(abs_diffs) / len(abs_diffs)
        rmse = math.sqrt(math.fsum(d * d for d in diffs) / len(diffs))
        p99_abs = _quantile_r7(abs_diffs, 0.99)
        n_exceed = sum(1 for a in abs_diffs if a > max_abs_diff_tol)
        if max_abs > max_abs_diff_tol:
            reasons.append(
                {
                    "code": R_NUMERICAL_DIFF,
                    "detail": {
                        "max_abs_diff": max_abs,
                        "max_abs_diff_tol": float(max_abs_diff_tol),
                        "worst_window_idx": worst_idx,
                        "worst_signed_diff": worst_signed,
                        "n_exceeding_tol": n_exceed,
                    },
                }
            )

    if not wraparound_checked:
        reasons.append(
            {
                "code": R_NUMERICAL_WRAP,
                "detail": "wraparound equivalence must be checked to close the 700-window gate",
            }
        )
    if windowed_read is not None and not windowed_read.get("ok", False):
        reasons.append(
            {
                "code": R_WINDOW,
                "detail": windowed_read.get("reasons") or "windowed read check failed",
            }
        )

    return {
        "schema_version": DEPLOY_LOADER_SCHEMA_VERSION,
        "PASS": not reasons,
        "n_legacy": len(leg),
        "n_slim": len(slm),
        "expected_windows": expected_windows,
        "max_abs_diff_tol": float(max_abs_diff_tol),
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "rmse": rmse,
        "p99_abs_diff": p99_abs,
        "worst_window_idx": worst_idx,
        "worst_signed_diff": worst_signed,
        "n_exceeding_tol": n_exceed,
        "wraparound_checked": bool(wraparound_checked),
        "windowed_read_ok": None if windowed_read is None else bool(windowed_read.get("ok", False)),
        "reasons": reasons,
        "reason_codes": sorted({r["code"] for r in reasons}),
    }


# ---------------------------------------------------------------------------
# Required equivalence gates
# ---------------------------------------------------------------------------

_GATES: tuple[dict[str, str], ...] = (
    {
        "id": "slim_loader_version_pinned",
        "applies_to": "slim_loader",
        "description": "slim loader has its own pinned version string and executable-source digest",
    },
    {
        "id": "slim_loader_manifest_equivalence",
        "applies_to": "slim_loader",
        "description": "compare_manifests PASS vs the legacy loader: names, shapes, dtypes, bytes, input signature, grid source",
    },
    {
        "id": "slim_loader_empty_shell_equivalence",
        "applies_to": "slim_loader",
        "description": "empty-shell control with the slim loader's imports/initialisation measured separately (no subtraction)",
    },
    {
        "id": "slim_loader_full_700_window_equivalence",
        "applies_to": "slim_loader",
        "description": "complete 700-window prediction equivalence against the legacy loader under the frozen thresholds",
    },
    {
        "id": "bounded_read_wraparound_equivalence",
        "applies_to": "bounded_input_reader",
        "description": "windowed_read_check passes and per-window digests equal the original input including wrap to window 0",
    },
    {
        "id": "no_pytorch_trt_host_version_pinned",
        "applies_to": "trt_host_without_pytorch",
        "description": "PyTorch-free TensorRT host has its own pinned version and source digest",
    },
    {
        "id": "no_pytorch_trt_host_empty_shell_equivalence",
        "applies_to": "trt_host_without_pytorch",
        "description": "empty-shell control for the PyTorch-free TRT host, separate from the PyTorch-based host",
    },
    {
        "id": "no_pytorch_trt_host_full_700_window_equivalence",
        "applies_to": "trt_host_without_pytorch",
        "description": "complete 700-window prediction equivalence of the PyTorch-free TRT host vs the PyTorch-based TRT host",
    },
    {
        "id": "slim_memory_not_filed_under_legacy",
        "applies_to": "reporting",
        "description": "memory of slim paths is filed with loader_variant=slim_deploy and never under the legacy deployment name",
    },
)


def required_equivalence_gates() -> tuple[dict[str, str], ...]:
    """Gates that must be closed before a slim / PyTorch-free path may be reported."""
    return tuple(dict(g, status="not_verified_on_real_model_in_stage2") for g in _GATES)


def gate_names() -> tuple[str, ...]:
    return tuple(g["id"] for g in _GATES)


def equivalence_gate_report(results: Mapping[str, bool] | None = None) -> dict[str, Any]:
    """Status of every gate; anything without an explicit boolean result stays unverified."""
    res = dict(results or {})
    unknown = sorted(set(res) - set(gate_names()))
    if unknown:
        raise ValueError(f"unknown gates {unknown}")
    rows = []
    for g in required_equivalence_gates():
        if g["id"] in res:
            status = "PASS" if res[g["id"]] else "FAIL"
        else:
            status = "not_verified"
        rows.append(dict(g, status=status))
    return {
        "schema_version": DEPLOY_LOADER_SCHEMA_VERSION,
        "all_closed": all(r["status"] == "PASS" for r in rows),
        "gates": rows,
        "note": NOT_VERIFIED_NOTE,
    }
