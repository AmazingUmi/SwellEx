"""Topic 11 R2 independent haiqin verifier for V7 cross-review and formal runs.

Pure Python 3.10+ standard library ONLY (no ``tomllib``, ``hashlib.file_digest``,
``edge_benchmark``, ``torch``, ``numpy``, ``scipy``, ``h5py``, or ``matplotlib``).

Provides:
* ``SshHaiqinVerifier``: production verifier that stages local evidence to
  ``haiqin`` via ``rsync -a --checksum`` and runs an independent Python probe
  over SSH to hash every file from ``haiqin`` disk and validate JSON/CSV/JSONL
  syntax.  Never trusts Jetson's reply or echoes ``local_manifest`` without
  hashing on disk.
* ``LocalHaiqinVerifier``: offline verifier for L2/L3 tests without SSH that
  reads files directly from disk, computes real SHA-256 + byte size, validates
  format/schema via ``edge_artifacts``, and supports deterministic tamper
  injection for negative testing.
* ``default_haiqin_verifier``: reads ``[remote]`` from
  ``scripts/remote_workflow/presets/full.toml`` using a Python 3.10-compatible
  stdlib TOML parser.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from typing import Any, Callable, Mapping, Sequence

from scripts.remote_workflow import edge_artifacts as ea
from scripts.remote_workflow import edge_plan as ep

DEFAULT_HAIQIN_HOST = "haiqin"
DEFAULT_HAIQIN_WORKSPACE = "/mnt/SDD/project/SwellEx_validation"
DEFAULT_PRESET_PATH = Path(__file__).resolve().parent / "presets" / "full.toml"

SSH_OPTIONS: tuple[str, ...] = (
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=3",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Self-contained remote verification probe executed on haiqin via ``python3 -B -c``.
# Reads ``remote_dir`` and JSON-encoded ``relpaths`` from ``sys.argv[1:3]``,
# hashes every file directly from haiqin disk, validates JSON/CSV/JSONL format,
# and emits a single JSON document to stdout.
_REMOTE_VERIFY_SCRIPT = r"""
import csv, hashlib, io, json, math, os, pathlib, socket, sys

def _reject_const(tok):
    raise ValueError(f"non-finite JSON token: {tok}")

def _check_ext(rel, data):
    if not data:
        return [f"E_ARTIFACT_EMPTY: {rel} is 0 bytes"]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [f"E_ARTIFACT_FORMAT: {rel} invalid UTF-8 ({exc})"]
    stripped = text.lstrip()
    if not stripped:
        return [f"E_ARTIFACT_EMPTY: {rel} whitespace only"]
    ext = pathlib.Path(rel).suffix.lower()
    if ext == ".csv":
        if stripped.startswith(("{", "[")):
            return [f"E_ARTIFACT_FORMAT: JSON payload written to CSV ({rel})"]
        try:
            rows = list(csv.reader(io.StringIO(text)))
        except csv.Error as exc:
            return [f"E_ARTIFACT_FORMAT: CSV parse error ({rel}): {exc}"]
        if not rows or not rows[0] or any(not str(c).strip() for c in rows[0]):
            return [f"E_ARTIFACT_FORMAT: CSV missing header ({rel})"]
        width = len(rows[0])
        for idx, row in enumerate(rows[1:], start=1):
            if row and len(row) != width:
                return [f"E_ARTIFACT_FORMAT: CSV column mismatch ({rel} row {idx})"]
        return []
    if ext == ".jsonl":
        lines = [(i + 1, ln) for i, ln in enumerate(text.splitlines()) if ln.strip()]
        if not lines:
            return [f"E_ARTIFACT_EMPTY: JSONL has no records ({rel})"]
        for lineno, line in lines:
            try:
                obj = json.loads(line, parse_constant=_reject_const)
            except ValueError as exc:
                return [f"E_ARTIFACT_FORMAT: JSONL invalid line ({rel}:{lineno}): {exc}"]
            if not isinstance(obj, dict):
                return [f"E_ARTIFACT_FORMAT: JSONL line not object ({rel}:{lineno})"]
        return []
    if ext == ".json":
        try:
            obj = json.loads(text, parse_constant=_reject_const)
        except ValueError as exc:
            return [f"E_ARTIFACT_FORMAT: invalid JSON ({rel}): {exc}"]
        if not isinstance(obj, dict):
            return [f"E_ARTIFACT_FORMAT: JSON root not object ({rel})"]
        return []
    return []

root = pathlib.Path(sys.argv[1]).resolve()
relpaths = json.loads(sys.argv[2])
if not isinstance(relpaths, list) or not relpaths:
    print(json.dumps({"files": {}, "host": socket.gethostname(), "verified_count": 0, "errors": ["E_V7_EMPTY_MANIFEST"]}))
    sys.exit(2)

files = {}
errors = []
for rel in sorted(set(str(r) for r in relpaths)):
    if not rel or rel.startswith("/") or "\\" in rel or any(p in ("", ".", "..") for p in rel.split("/")):
        errors.append(f"E_BAD_NAME: {rel}")
        continue
    target = root / rel
    if target.is_symlink() or not target.is_file():
        errors.append(f"E_MISSING_FILE: {rel}")
        continue
    real_target = target.resolve()
    if real_target != root and root not in real_target.parents:
        errors.append(f"E_ESCAPE: {rel}")
        continue
    data = target.read_bytes()
    fmt_errs = _check_ext(rel, data)
    if fmt_errs:
        errors.extend(fmt_errs)
        continue
    files[rel] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}

def _recompute(ctx):
    # Independent from runner/edge_artifacts. Never use expected values as observations.
    def require(ok, reason):
        if not ok:
            raise ValueError(reason)
    def read_rows(name):
        require(name in files, f"missing {name}")
        with (root / name).open(encoding="utf-8", newline="") as fp:
            rows = list(csv.DictReader(fp))
        require(rows, f"empty {name}")
        return rows
    def number(value):
        v = float(value)
        require(math.isfinite(v), "non-finite observation")
        return v
    def close(actual, expected, label, atol=1e-6):
        require(math.isclose(number(actual), number(expected), rel_tol=1e-9, abs_tol=atol), label)
    evidenced = {}
    for i in range(1, 7):
        step = "V" + str(i)
        path = "raw/" + step + "_evidence.json"
        require(path in files, path)
        obj = json.loads((root / path).read_bytes())
        require(obj["step"] == step and obj["execution_env"] == "formal", "step/domain")
        for tag in ("r2_id", "plan_id", "verification_id", "mode"):
            require(obj[tag] == ctx[tag], f"{step} {tag}")
        evidenced[step] = obj
    observations = dict(evidenced["V1"]["observed_digests"])
    observations.update(evidenced["V2"]["observed_digests"])
    for key, digest in ctx["digests"].items():
        require(observations[key] == digest, f"digest {key}")
    probe = evidenced["V2"]["probe"]
    require(probe["mode"] == ctx["mode"] and probe["cuda_sm_count"] == 4 and probe["status"] == "PASS" and not probe["failures"], "probe")
    seq = evidenced["V3"]
    require(seq["sequence_validation"]["ok"] and 0 <= seq["max_ulp"] <= 1, "Q3 sequence")
    q3 = seq["q3_functional_sequence"]
    expected_seq = [0, 1, 2, 57, 698, 699, 0]
    require(q3["sequence"] == expected_seq and [r["window_idx"] for r in q3["steps"]] == expected_seq,
            "Q3 observed sequence")
    ulps = [r["ulp"] for r in q3["steps"]]
    require(type(seq["max_ulp"]) is int and all(type(x) is int and 0 <= x <= 1 for x in ulps)
            and max(ulps) == seq["max_ulp"], "Q3 ULP")
    deps = evidenced["V4"]["dependencies"]
    declared = ctx["dependencies"]
    require(len(deps) == len(declared) and {x["dep_id"] for x in deps} == set(declared), "dependencies")
    fidelity = {}
    for d in deps:
        name = d["dep_id"]
        binding = declared[name]
        require(d["status"] == "PASS" and binding["method"] == d["method"], f"dependency {name}")
        if d["method"] == "not_applicable":
            require(d["reason"] == binding["reason"], "N/A justification")
            continue
        path = d["prediction_file"]
        require(d["config_id"] == binding["config_id"] and d["backend"] == binding["backend"], "path identity")
        require(files[path]["sha256"] == d["prediction_sha256"], "prediction hash")
        if d["method"] == "recheck_r1":
            require(d["record_sha256"] == binding["record_sha256"], "record hash")
        rows = read_rows(path)
        require([int(row["window_idx"]) for row in rows] == list(range(700)), "window identity")
        truth = [number(r["true_range_km"]) for r in rows]
        pred = [number(r["pred_range_km"]) for r in rows]
        ref = [number(r["ref_range_km"]) for r in rows]
        mae = math.fsum(abs(p-t) for p,t in zip(pred, truth)) * 1000/700
        delta = abs(mae - math.fsum(abs(p-t) for p,t in zip(ref, truth)) * 1000/700)
        maximum = max(abs(p-r) for p,r in zip(pred,ref)) * 1000
        # CSV stores nine decimal places in km; allow rounding only for summary reconciliation.
        close(mae, d["mae_m"], "mae", 1.1e-6)
        close(delta, d["delta_mae_m"], "delta", 2.1e-6)
        accel = d["backend"] == "trt_accel"
        require(delta <= (0.5 if accel else 0.05), "delta threshold")
        if not accel:
            if d["discrete"]:
                require(number(d["score_check"]["max_abs_diff"]) <= 1e-4, "score threshold")
            else:
                require(maximum <= 0.5, "window threshold")
        fidelity[name] = {"mae_m": mae, "delta_mae_m": delta, "max_abs_diff_m": maximum}
    require(fidelity, "no numeric dependency")
    v5 = evidenced["V5"]
    for k in ("latency", "power"):
        rows = read_rows("raw/" + k + "/per_window.csv")
        require(len(rows) == v5[k + "_check"]["n_win"], "window count " + k)
        intervals = [(int(r["t_mono_begin_ns"]), int(r["t_mono_end_ns"])) for r in rows]
        require(all(start < end for start,end in intervals), "window duration")
        require(all(a[1] <= b[0] for a,b in zip(intervals, intervals[1:])), "window overlap")
        for (start,end),row in zip(intervals,rows):
            wall = number(row["wall_ms"])
            require(0 < wall <= (end-start)/1e6 + 1e-6, "wall outside monotonic bounds")
            stages = [number(row[key]) for key in ("stage_a_ms","stage_b_ms","stage_c_ms","gap_ms")]
            require(min(stages) >= 0, "negative stage")
            close(sum(stages), wall, "stage sum", 3e-6)
        if k == "latency":
            avg = math.fsum(number(r["wall_ms"]) for r in rows) / len(rows)
            close(avg, v5["latency_mean_ms"], "latency")
    t0, t1 = intervals[0][0], intervals[-1][1]
    samples = [(int(r["t_mono_ns"]), number(r["vdd_in_w"])) for r in read_rows("raw/power/power_samples.csv")]
    require(all(w > 0 for _, w in samples), "nonpositive VDD_IN")
    require(samples[0][0] <= t0 < t1 <= samples[-1][0], "power boundary")
    areas = []
    for (a,p), (b,q) in zip(samples,samples[1:]):
        require(a < b, "sample timestamp")
        u,v = max(t0,a), min(t1,b)
        if v > u:
            midpoint_power = p + (q-p) * ((u-a)+(v-a)) * 0.5 / (b-a)
            areas.append(midpoint_power * (v-u) * 1e-6)
    total = math.fsum(areas) / len(intervals)
    idle = read_rows("raw/power/idle_pre.csv")
    idle_times = [int(r["t_mono_ns"]) for r in idle]
    require(len(idle) > 1 and all(a < b for a,b in zip(idle_times,idle_times[1:]))
            and idle_times[-1] < t0, "idle timestamps")
    idle_power = [number(r["vdd_in_w"]) for r in idle]
    require(all(w > 0 for w in idle_power), "nonpositive idle VDD_IN")
    idle_mean = math.fsum(idle_power)/len(idle)
    close(idle_mean, v5["idle_vdd_in_w"], "idle baseline")
    increment = total - idle_mean * (t1-t0) * 1e-6 / len(intervals)
    close(total, v5["energy"]["total_mj_per_window"], "total energy")
    close(increment, v5["energy"]["increment_mj_per_window"], "increment")
    for name in ctx["drills"]:
        require(evidenced["V6"]["drills"][name]["rejected"] is True, "drill " + name)
    return {"fidelity": fidelity, "latency_mean_ms": avg, "total_mj_per_window": total,
            "increment_mj_per_window": increment, "sample_count": len(samples)}

recomputed = {}
if len(sys.argv) > 3 and not errors:
    try:
        recomputed = _recompute(json.loads(sys.argv[3]))
    except (ValueError, TypeError, KeyError, IndexError, OSError, ArithmeticError) as exc:
        errors.append(f"E_V7_RECOMPUTE: {exc}")

out = {
    "recomputed": recomputed,
    "files": files,
    "host": socket.gethostname(),
    "remote_dir": str(root),
    "verified_count": len(files),
    "errors": errors,
}
print(json.dumps(out, sort_keys=True, ensure_ascii=False))
sys.exit(0 if not errors and len(files) == len(set(relpaths)) else 2)
""".strip()


class HaiqinVerifierError(RuntimeError):
    """Raised when independent haiqin staging or verification fails."""

    def __init__(self, message: str, *, code: str = "E_HAIQIN_VERIFIER") -> None:
        self.code = code
        super().__init__(message)


def _strip_toml_comment(line: str) -> str:
    """Strip an unquoted ``#`` comment from a single TOML line."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "'" and not in_double:
            in_single = not in_single
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_toml_string(raw: str) -> str | None:
    text = raw.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        try:
            val = json.loads(text)
            return val if isinstance(val, str) else None
        except ValueError:
            return text[1:-1]
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        return text[1:-1]
    return None


def _read_remote_section_toml(path: Path) -> dict[str, str]:
    """Minimal Python 3.10-compatible TOML reader for the ``[remote]`` table."""
    if not path.is_file():
        raise HaiqinVerifierError(f"TOML preset not found: {path}", code="E_HAIQIN_CONFIG")
    section: str | None = None
    result: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        cleaned = _strip_toml_comment(raw_line).strip()
        if not cleaned:
            continue
        if cleaned.startswith("[") and cleaned.endswith("]"):
            section = cleaned[1:-1].strip()
            continue
        if section != "remote":
            continue
        if "=" not in cleaned:
            continue
        key, _, val = cleaned.partition("=")
        key = key.strip()
        parsed = _parse_toml_string(val)
        if key and parsed is not None:
            result[key] = parsed
    return result


def _extract_relpaths(local_manifest: Any) -> list[str]:
    if not isinstance(local_manifest, Mapping):
        return []
    files = local_manifest.get("files", local_manifest)
    if not isinstance(files, Mapping):
        return []
    relpaths: list[str] = []
    for rel in sorted(files.keys()):
        relpaths.append(ep._safe_member(str(rel)))
    return relpaths


class SshHaiqinVerifier:
    """Production independent V7 / run verifier on ``haiqin`` over SSH + rsync."""

    def __init__(
        self,
        host: str = DEFAULT_HAIQIN_HOST,
        workspace: str = DEFAULT_HAIQIN_WORKSPACE,
        *,
        runner: Callable[..., Any] | None = None,
        timeout_s: int = 300,
        base_python: str = "python3",
    ) -> None:
        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must be a non-empty string")
        if not isinstance(workspace, str) or not workspace.strip():
            raise ValueError("workspace must be a non-empty string")
        self.host = host.strip()
        self.workspace = workspace.strip().rstrip("/")
        self._runner = runner or subprocess.run
        self.timeout_s = int(timeout_s)
        self.base_python = base_python.strip() or "python3"

    def build_stage_command(self, local_dir: Path, remote_dir: str) -> list[str]:
        """Construct ``rsync -a --checksum`` staging command to ``haiqin``."""
        src = str(Path(local_dir)).rstrip("/") + "/"
        dest_dir = remote_dir.rstrip("/")
        ssh_cmd = shlex.join(["ssh", *SSH_OPTIONS])
        rsync_path = f"mkdir -p {shlex.quote(dest_dir)} && rsync"
        return [
            "rsync",
            "-a",
            "--checksum",
            "-e",
            ssh_cmd,
            "--rsync-path",
            rsync_path,
            src,
            f"{self.host}:{dest_dir}/",
        ]

    def build_verify_command(self, remote_dir: str, relpaths: Sequence[str], contract: Mapping[str, Any] | None = None) -> list[str]:
        """Construct independent ``ssh ... <host> python3 -B -c ...`` disk verification command."""
        safe_rels = [ep._safe_member(str(r)) for r in relpaths]
        remote_cmd = shlex.join([
            self.base_python,
            "-B",
            "-c",
            _REMOTE_VERIFY_SCRIPT,
            remote_dir.rstrip("/"),
            json.dumps(safe_rels, separators=(",", ":"), ensure_ascii=False),
            *([json.dumps(contract, separators=(",", ":"))] if contract else []),
        ])
        return ["ssh", *SSH_OPTIONS, self.host, remote_cmd]

    def __call__(self, ctx: Mapping[str, Any]) -> dict[str, Any]:
        """Stage ``vdir`` to ``haiqin`` and independently hash & validate every file on disk."""
        r2_id = ep.validate_identifier(str(ctx.get("r2_id") or ""), "r2_id")
        verification_id = ep.validate_identifier(str(ctx.get("verification_id") or ""), "verification_id")
        vdir_raw = ctx.get("vdir")
        if vdir_raw is None:
            raise HaiqinVerifierError("vdir is required for haiqin verification", code="E_V7_MISSING_VDIR")
        vdir = Path(vdir_raw)
        if not vdir.is_dir():
            raise HaiqinVerifierError(f"verification directory does not exist: {vdir}", code="E_V7_MISSING_VDIR")

        relpaths = _extract_relpaths(ctx.get("local_manifest"))
        if not relpaths:
            raise HaiqinVerifierError(
                "local_manifest has no files to verify on haiqin",
                code="E_V7_EMPTY_MANIFEST",
            )

        remote_dir = f"{self.workspace}/topic11-r2/{r2_id}/verification/{verification_id}/"

        stage_cmd = self.build_stage_command(vdir, remote_dir)
        try:
            stage_proc = self._runner(
                stage_cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise HaiqinVerifierError(f"haiqin staging transport failed: {exc}", code="E_V7_STAGE_FAILED") from exc
        if int(stage_proc.returncode) != 0:
            stderr_msg = (stage_proc.stderr or stage_proc.stdout or "").strip()[:300]
            raise HaiqinVerifierError(
                f"haiqin rsync staging failed (rc={stage_proc.returncode}): {stderr_msg}",
                code="E_V7_STAGE_FAILED",
            )

        verify_cmd = self.build_verify_command(remote_dir, relpaths, ctx.get("contract"))
        try:
            verify_proc = self._runner(
                verify_cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise HaiqinVerifierError(f"haiqin verify transport failed: {exc}", code="E_V7_VERIFY_FAILED") from exc

        stdout = (verify_proc.stdout or "").strip()
        try:
            parsed = json.loads(stdout) if stdout else None
        except ValueError as exc:
            raise HaiqinVerifierError(
                f"haiqin verifier returned non-JSON output (rc={verify_proc.returncode}): {exc}",
                code="E_V7_VERIFY_FAILED",
            ) from exc

        if not isinstance(parsed, dict):
            raise HaiqinVerifierError(
                f"haiqin verifier returned non-object output (rc={verify_proc.returncode})",
                code="E_V7_VERIFY_FAILED",
            )

        remote_errors = list(parsed.get("errors") or [])
        if int(verify_proc.returncode) != 0 or remote_errors:
            detail = "; ".join(str(e) for e in remote_errors) or (verify_proc.stderr or "").strip()[:300]
            raise HaiqinVerifierError(
                f"haiqin independent verification failed (rc={verify_proc.returncode}): {detail}",
                code="E_V7_VERIFY_FAILED",
            )

        if ctx.get("contract") and not parsed.get("recomputed"):
            raise HaiqinVerifierError("missing independent V7 calculations", code="E_V7_RECOMPUTE")
        raw_files = parsed.get("files")
        if not isinstance(raw_files, Mapping) or not raw_files:
            raise HaiqinVerifierError("haiqin verifier returned empty files manifest", code="E_V7_EMPTY_MANIFEST")

        verified_files: dict[str, dict[str, Any]] = {}
        for rel, info in sorted(raw_files.items()):
            safe_rel = ep._safe_member(str(rel))
            if not isinstance(info, Mapping):
                raise HaiqinVerifierError(f"haiqin entry for {safe_rel} is not a mapping", code="E_V7_VERIFY_FAILED")
            sha = info.get("sha256")
            size = info.get("size")
            if not isinstance(sha, str) or not _SHA256_RE.match(sha) or type(size) is not int or size < 0:
                raise HaiqinVerifierError(
                    f"haiqin entry for {safe_rel} has invalid sha256/size",
                    code="E_V7_VERIFY_FAILED",
                )
            verified_files[safe_rel] = {"sha256": sha, "size": size}

        return {
            "files": verified_files,
            "recomputed": parsed.get("recomputed", {}),
            "host": str(parsed.get("host") or self.host),
            "configured_host": self.host,
            "remote_dir": remote_dir,
            "verified_count": int(parsed.get("verified_count", len(verified_files))),
        }


class LocalHaiqinVerifier:
    """Offline independent disk verifier for L2/L3 integration tests (no SSH).

    Reads files directly from ``staging_root`` (or ``ctx["vdir"]``), computes real
    SHA-256 and byte sizes from disk, validates extension/format/schema via
    ``edge_artifacts``, and rejects malformed, stub, missing, or corrupt files.
    """

    def __init__(
        self,
        staging_root: Path | str | None = None,
        *,
        inject_tamper_relpath: str | None = None,
    ) -> None:
        self.staging_root = Path(staging_root) if staging_root is not None else None
        self.inject_tamper_relpath = inject_tamper_relpath

    def __call__(self, ctx: Mapping[str, Any]) -> dict[str, Any]:
        root_raw = self.staging_root if self.staging_root is not None else ctx.get("vdir")
        if root_raw is None:
            raise HaiqinVerifierError(
                "LocalHaiqinVerifier requires staging_root or ctx['vdir']",
                code="E_V7_MISSING_VDIR",
            )
        root_dir = Path(root_raw)
        if not root_dir.is_dir():
            raise HaiqinVerifierError(f"verification directory does not exist: {root_dir}", code="E_V7_MISSING_VDIR")
        real_root = Path(os.path.realpath(root_dir))

        relpaths = _extract_relpaths(ctx.get("local_manifest"))
        if not relpaths:
            # Scan disk under raw/ or root_dir directly if no manifest keys provided
            scan_base = root_dir / "raw" if (root_dir / "raw").is_dir() else root_dir
            for path in sorted(scan_base.rglob("*")):
                if path.is_file() and not path.is_symlink():
                    relpaths.append(ep._safe_member(path.relative_to(root_dir).as_posix()))
        if not relpaths:
            raise HaiqinVerifierError(
                "no files available for local haiqin verification",
                code="E_V7_EMPTY_MANIFEST",
            )

        files_out: dict[str, dict[str, Any]] = {}
        recomputed: dict[str, Any] = {}
        validation_errors: list[str] = []
        tampered_first = False

        for rel in sorted(set(relpaths)):
            safe_rel = ep._safe_member(rel)
            target = root_dir / safe_rel
            if target.is_symlink() or not target.is_file():
                validation_errors.append(f"E_MISSING_FILE: {safe_rel}")
                continue
            real_target = Path(os.path.realpath(target))
            if real_target != real_root and real_root not in real_target.parents:
                validation_errors.append(f"E_ESCAPE: {safe_rel}")
                continue
            data = target.read_bytes()
            ext_errs = ea.check_content_matches_extension(safe_rel, data)
            if ext_errs:
                validation_errors.extend(ext_errs)
                continue
            art = ea.validate_artifact_file(target, expected_name=Path(safe_rel).name)
            if not art.get("ok"):
                validation_errors.extend(art.get("errors") or [f"E_ARTIFACT_INVALID: {safe_rel}"])
                continue
            if ep._is_bare_pass_stub(target):
                validation_errors.append(f"E_EVIDENCE_STUB: {safe_rel}")
                continue
            sha = hashlib.sha256(data).hexdigest()
            size = len(data)
            if self.inject_tamper_relpath is not None and (
                self.inject_tamper_relpath == safe_rel
                or (self.inject_tamper_relpath == "__first__" and not tampered_first)
            ):
                sha = ("0" if sha[0] != "0" else "1") + sha[1:]
                tampered_first = True
            files_out[safe_rel] = {"sha256": sha, "size": size}
            recomputed[safe_rel] = {
                "kind": art["kind"],
                "row_count": art["row_count"],
                "sha256": sha,
                "size_bytes": size,
            }

        if validation_errors:
            raise HaiqinVerifierError(
                "local haiqin verification rejected evidence: " + "; ".join(validation_errors),
                code="E_V7_VERIFY_FAILED",
            )

        return {
            "files": files_out,
            "host": "local_haiqin_verifier",
            "root_dir": str(root_dir),
            "verified_count": len(files_out),
            "recomputed": recomputed,
        }


def default_haiqin_verifier(
    *,
    host: str | None = None,
    workspace: str | None = None,
    config_path: Path | None = None,
) -> SshHaiqinVerifier:
    """Build the default ``SshHaiqinVerifier`` using ``[remote]`` in ``presets/full.toml``."""
    remote_cfg: dict[str, str] = {}
    if config_path is not None:
        remote_cfg = _read_remote_section_toml(Path(config_path))
    elif DEFAULT_PRESET_PATH.is_file():
        remote_cfg = _read_remote_section_toml(DEFAULT_PRESET_PATH)

    eff_host = (host or remote_cfg.get("host") or DEFAULT_HAIQIN_HOST).strip()
    eff_workspace = (workspace or remote_cfg.get("workspace") or DEFAULT_HAIQIN_WORKSPACE).strip()
    return SshHaiqinVerifier(host=eff_host, workspace=eff_workspace)
