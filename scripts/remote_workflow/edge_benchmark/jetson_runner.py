"""Jetson Orin NX 16GB Super deployment, fidelity, latency, and power benchmark runner.

Read-only with respect to system configuration: NEVER modifies nvpmodel, NEVER
switches power modes, NEVER runs jetson_clocks, NEVER alters fan settings or
reboots the device.

Supports subcommands:
  - env-check     : collect hardware/software/sensor env_manifest.json
  - check-mode    : hard-verify 15W or 10W power mode against §3.3 contracts
  - plan          : dry-run generate/verify exact 471-key deterministic mode plan
  - trial         : minimal closed-loop verification + fault/recovery drills in trial/
  - fidelity      : full 700-window verification across all 30 assets (116 formal paths)
  - benchmark     : single-mode 3-round latency + power suite with lock, heartbeat, --resume
  - status        : lightweight read-only status & heartbeat query
  - seal          : freeze results/ and generate complete relative-path SHA256 manifest
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from scripts.remote_workflow.edge_benchmark import (
    BATCH_SCHEMA_VERSION,
    BLOCK_SEED_BASE,
    CV_MAX_STRICT_LT,
    FIDELITY_THRESHOLDS,
    FIRST_WINDOW_CENTER_S,
    POWER_MODE_CONTRACTS,
    REALTIME_DEADLINE_MS,
    ROUNDS,
    SLOW_PROBE_THRESHOLD_MS,
    WINDOW_COUNT,
    atomic_write_json,
    atomic_write_text,
    build_expected_keys,
    iter_npy_v1_f32_rows,
    load_asset_plan,
    sample_cv,
    sha256_file,
    utc_now_iso,
    write_npy_v1_f32,
)

DEFAULT_TRTEXEC = "/usr/src/tensorrt/bin/trtexec"


# ---------------------------------------------------------------------------
# Hardware / sysfs / sensor inspection (strictly read-only)
# ---------------------------------------------------------------------------


def _read_text_optional(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _run_cmd_readonly(cmd: list[str], timeout_s: int = 10) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_s
        )
        return int(proc.returncode), proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return -1, "", f"{type(exc).__name__}: {exc}"


def discover_ina3221_sensors(sysfs_root: Path = Path("/sys")) -> dict[str, Any]:
    """Locate INA3221 hwmon and map channels strictly by label name."""
    hwmon_root = sysfs_root / "class" / "hwmon"
    if not hwmon_root.is_dir():
        return {"found": False, "error": f"Missing {hwmon_root}"}
    for hw in sorted(hwmon_root.glob("hwmon*")):
        name = _read_text_optional(hw / "name")
        if name != "ina3221":
            continue
        channels: dict[str, dict[str, str]] = {}
        for label_file in sorted(hw.glob("in*_label")):
            label = _read_text_optional(label_file)
            if not label:
                continue
            m = re.fullmatch(r"in(\d+)_label", label_file.name)
            if not m:
                continue
            idx = m.group(1)
            v_path = hw / f"in{idx}_input"
            c_path = hw / f"curr{idx}_input"
            if v_path.is_file() and c_path.is_file():
                channels[label] = {
                    "channel_idx": idx,
                    "voltage_path": str(v_path),
                    "current_path": str(c_path),
                    "voltage_unit": "mV",
                    "current_unit": "mA",
                }
        return {"found": True, "hwmon_path": str(hw), "name": name, "channels": channels}
    return {"found": False, "error": "ina3221 hwmon not found"}


def discover_thermal_zones(sysfs_root: Path = Path("/sys")) -> dict[str, str]:
    root = sysfs_root / "class" / "thermal"
    zones: dict[str, str] = {}
    if root.is_dir():
        for tz in sorted(root.glob("thermal_zone*")):
            t_type = _read_text_optional(tz / "type")
            temp_f = tz / "temp"
            if t_type and temp_f.is_file():
                zones[t_type] = str(temp_f)
    return zones


def discover_fan_sensors(sysfs_root: Path = Path("/sys")) -> dict[str, str | None]:
    hwmon_root = sysfs_root / "class" / "hwmon"
    pwm_path: str | None = None
    rpm_path: str | None = None
    if hwmon_root.is_dir():
        for hw in sorted(hwmon_root.glob("hwmon*")):
            name = _read_text_optional(hw / "name")
            if name == "pwmfan" and (hw / "pwm1").is_file():
                pwm_path = str(hw / "pwm1")
            elif name == "pwm_tach" and (hw / "rpm").is_file():
                rpm_path = str(hw / "rpm")
    return {"pwm_path": pwm_path, "rpm_path": rpm_path}


def read_ina3221_sample(ina_info: dict[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    channels = ina_info.get("channels", {})
    for rail in ("VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"):
        ch = channels.get(rail)
        if not ch:
            out[f"{rail}_mv"] = None
            out[f"{rail}_ma"] = None
            out[f"{rail}_w"] = None
            continue
        v_raw = _read_text_optional(Path(ch["voltage_path"]))
        c_raw = _read_text_optional(Path(ch["current_path"]))
        if v_raw is None or c_raw is None:
            out[f"{rail}_mv"] = None
            out[f"{rail}_ma"] = None
            out[f"{rail}_w"] = None
        else:
            mv = float(v_raw)
            ma = float(c_raw)
            out[f"{rail}_mv"] = mv
            out[f"{rail}_ma"] = ma
            out[f"{rail}_w"] = (mv * ma) * 1.0e-6
    return out


def read_tj_c(thermal_zones: dict[str, str]) -> float | None:
    p = thermal_zones.get("tj-thermal")
    if not p:
        return None
    raw = _read_text_optional(Path(p))
    return None if raw is None else float(raw) / 1000.0


def read_gpu_cur_freq_hz(sysfs_root: Path = Path("/sys")) -> int | None:
    raw = _read_text_optional(sysfs_root / "class" / "devfreq" / "17000000.gpu" / "cur_freq")
    return None if raw is None else int(raw)


def read_max_online_cpu_cur_khz(sysfs_root: Path = Path("/sys")) -> int | None:
    online = _read_text_optional(sysfs_root / "devices" / "system" / "cpu" / "online")
    if not online:
        return None
    vals: list[int] = []
    for part in online.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            indices = range(lo, hi + 1)
        else:
            indices = [int(part)]
        for idx in indices:
            raw = _read_text_optional(
                sysfs_root / "devices" / "system" / "cpu" / f"cpu{idx}" / "cpufreq" / "scaling_cur_freq"
            )
            if raw is not None:
                vals.append(int(raw))
    return max(vals) if vals else None


def parse_nvpmodel_conf_section(conf_path: Path, mode_id: int, mode_name: str) -> dict[str, Any]:
    """Parse the active < POWER_MODEL ID=id NAME=name > section from an nvpmodel conf file."""
    text = conf_path.read_text(encoding="utf-8", errors="replace")
    header_re = re.compile(
        r"<\s*POWER_MODEL\s+ID=(\d+)\s+NAME=([^\s>]+)\s*>", re.IGNORECASE
    )
    in_section = False
    found = False
    tpc_pg_mask: int | None = None
    emc_max_freq: int | None = None
    gpu_max_freq: int | None = None
    cpu_online: dict[str, int] = {}
    cpu_max_freq: dict[str, int] = {}

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = header_re.match(stripped)
        if m:
            if in_section:
                break
            if int(m.group(1)) == mode_id and m.group(2) == mode_name:
                in_section = True
                found = True
            continue
        if stripped.startswith("<") and in_section:
            break
        if not in_section:
            continue
        parts = stripped.split()
        if len(parts) >= 3:
            k, sub, val = parts[0], parts[1], parts[2]
            if k == "TPC_POWER_GATING" and sub == "TPC_PG_MASK":
                tpc_pg_mask = int(val)
            elif k == "EMC" and sub == "MAX_FREQ":
                emc_max_freq = int(val)
            elif k == "GPU" and sub == "MAX_FREQ":
                gpu_max_freq = int(val)
            elif k == "CPU_ONLINE":
                cpu_online[sub] = int(val)
            elif k.startswith("CPU_") and sub == "MAX_FREQ":
                cpu_max_freq[k] = int(val)

    return {
        "found_section": found,
        "conf_path": str(conf_path),
        "tpc_pg_mask": tpc_pg_mask,
        "emc_max_freq": emc_max_freq,
        "gpu_max_freq": gpu_max_freq,
        "cpu_online": cpu_online,
        "cpu_max_freq": cpu_max_freq,
    }


def read_nvpmodel_state(
    *,
    sysfs_root: Path = Path("/sys"),
    etc_nvpmodel_conf: Path = Path("/etc/nvpmodel.conf"),
    var_conf_file_path: Path = Path("/var/lib/nvpmodel/conf_file_path"),
    nvpmodel_query_output: str | None = None,
) -> dict[str, Any]:
    """Read-only inspection of current nvpmodel mode, active conf template, CPUs, GPU, fan."""
    if nvpmodel_query_output is None:
        rc, out, err = _run_cmd_readonly(["nvpmodel", "-q"])
    else:
        rc, out, err = 0, nvpmodel_query_output, ""

    mode_name: str | None = None
    mode_id: int | None = None
    if rc == 0:
        for ln in out.splitlines():
            s = ln.strip()
            if s.startswith("NV Power Mode:"):
                mode_name = s.split(":", 1)[1].strip()
            elif s.isdigit():
                mode_id = int(s)

    etc_resolved = str(etc_nvpmodel_conf.resolve()) if etc_nvpmodel_conf.exists() else None
    var_raw = _read_text_optional(var_conf_file_path)
    active_conf_resolved: str | None = None
    if var_raw:
        vp = Path(var_raw)
        if vp.exists():
            active_conf_resolved = str(vp.resolve())
        else:
            active_conf_resolved = var_raw

    online_cpus = _read_text_optional(sysfs_root / "devices" / "system" / "cpu" / "online")
    cpu_freqs: dict[str, dict[str, Any]] = {}
    for cpu in range(8):
        base = sysfs_root / "devices" / "system" / "cpu" / f"cpu{cpu}" / "cpufreq"
        mx = _read_text_optional(base / "scaling_max_freq")
        gov = _read_text_optional(base / "scaling_governor")
        if mx is not None or gov is not None:
            cpu_freqs[f"cpu{cpu}"] = {
                "scaling_max_freq_khz": int(mx) if mx is not None else None,
                "scaling_governor": gov,
            }

    gpu_base = sysfs_root / "class" / "devfreq" / "17000000.gpu"
    gpu_max_raw = _read_text_optional(gpu_base / "max_freq")
    gpu_cur_raw = _read_text_optional(gpu_base / "cur_freq")
    gpu_gov = _read_text_optional(gpu_base / "governor")

    fan_rc, fan_active, _ = _run_cmd_readonly(["systemctl", "is-active", "nvfancontrol"])
    fan_sensors = discover_fan_sensors(sysfs_root)
    fan_pwm = _read_text_optional(Path(fan_sensors["pwm_path"])) if fan_sensors["pwm_path"] else None
    fan_rpm = _read_text_optional(Path(fan_sensors["rpm_path"])) if fan_sensors["rpm_path"] else None

    template_parsed: dict[str, Any] | None = None
    if active_conf_resolved and Path(active_conf_resolved).is_file() and mode_id is not None and mode_name:
        template_parsed = parse_nvpmodel_conf_section(Path(active_conf_resolved), mode_id, mode_name)

    return {
        "utc": utc_now_iso(),
        "hostname": platform.node(),
        "nvpmodel_q_rc": rc,
        "nvpmodel_q_stdout": out,
        "nvpmodel_q_stderr": err,
        "mode_name": mode_name,
        "mode_id": mode_id,
        "etc_nvpmodel_conf_resolved": etc_resolved,
        "var_conf_file_path_raw": var_raw,
        "active_conf_resolved": active_conf_resolved,
        "active_conf_basename": Path(active_conf_resolved).name if active_conf_resolved else None,
        "template_section": template_parsed,
        "cpu_online": online_cpus,
        "cpu_freqs": cpu_freqs,
        "gpu_max_freq_hz": int(gpu_max_raw) if gpu_max_raw is not None else None,
        "gpu_cur_freq_hz": int(gpu_cur_raw) if gpu_cur_raw is not None else None,
        "gpu_governor": gpu_gov,
        "nvfancontrol_rc": fan_rc,
        "nvfancontrol_status": fan_active,
        "fan_pwm": int(fan_pwm) if (fan_pwm and fan_pwm.isdigit()) else fan_pwm,
        "fan_rpm": int(fan_rpm) if (fan_rpm and fan_rpm.isdigit()) else fan_rpm,
    }


def verify_power_mode_contract(
    expected_mode: str,
    *,
    sysfs_root: Path = Path("/sys"),
    etc_nvpmodel_conf: Path = Path("/etc/nvpmodel.conf"),
    var_conf_file_path: Path = Path("/var/lib/nvpmodel/conf_file_path"),
    nvpmodel_query_output: str | None = None,
) -> dict[str, Any]:
    """Hard-check Jetson power mode against §3.3 table (15W or 10W)."""
    if expected_mode not in POWER_MODE_CONTRACTS:
        raise ValueError(f"Unsupported power mode {expected_mode!r}; expected '15W' or '10W'")
    contract = POWER_MODE_CONTRACTS[expected_mode]
    actual = read_nvpmodel_state(
        sysfs_root=sysfs_root,
        etc_nvpmodel_conf=etc_nvpmodel_conf,
        var_conf_file_path=var_conf_file_path,
        nvpmodel_query_output=nvpmodel_query_output,
    )
    failures: list[str] = []
    if actual["nvpmodel_q_rc"] != 0:
        failures.append(f"nvpmodel -q failed (rc={actual['nvpmodel_q_rc']}): {actual['nvpmodel_q_stderr']}")
    if actual["mode_name"] != contract["mode_name"]:
        failures.append(f"mode_name={actual['mode_name']!r} != expected {contract['mode_name']!r}")
    if actual["mode_id"] != contract["mode_id"]:
        failures.append(f"mode_id={actual['mode_id']!r} != expected {contract['mode_id']!r}")
    if actual["active_conf_basename"] != contract["conf_basename"]:
        failures.append(
            f"active_conf_basename={actual['active_conf_basename']!r} != expected {contract['conf_basename']!r} "
            f"(resolved={actual['active_conf_resolved']!r})"
        )
    if actual["cpu_online"] != contract["online_cpus"]:
        failures.append(f"cpu_online={actual['cpu_online']!r} != expected {contract['online_cpus']!r}")
    for cpu in contract["cpu_indices"]:
        info = actual["cpu_freqs"].get(f"cpu{cpu}", {})
        got_khz = info.get("scaling_max_freq_khz")
        if got_khz != contract["cpu_max_khz"]:
            failures.append(f"cpu{cpu}.scaling_max_freq={got_khz} != expected {contract['cpu_max_khz']}")
    if actual["gpu_max_freq_hz"] != contract["gpu_max_hz"]:
        failures.append(f"gpu_max_freq_hz={actual['gpu_max_freq_hz']} != expected {contract['gpu_max_hz']}")
    tpl = actual.get("template_section") or {}
    if not tpl.get("found_section"):
        failures.append("Active nvpmodel template missing matching POWER_MODEL section")
    else:
        if tpl.get("tpc_pg_mask") != contract["tpc_pg_mask"]:
            failures.append(f"template TPC_PG_MASK={tpl.get('tpc_pg_mask')} != expected {contract['tpc_pg_mask']}")
        if tpl.get("emc_max_freq") != contract["emc_max_hz"]:
            failures.append(f"template EMC MAX_FREQ={tpl.get('emc_max_freq')} != expected {contract['emc_max_hz']}")

    return {
        "expected_mode": expected_mode,
        "contract": contract,
        "actual": actual,
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
    }


def collect_env_manifest(
    *,
    sysfs_root: Path = Path("/sys"),
    trtexec_bin: str = DEFAULT_TRTEXEC,
) -> dict[str, Any]:
    """Capture comprehensive device/software/sensor env_manifest.json."""
    pkgs: dict[str, str | None] = {}
    for mod_name in ("numpy", "scipy", "h5py", "torch", "torchvision", "tensorrt", "onnx", "onnxruntime", "thop"):
        try:
            mod = __import__(mod_name)
            pkgs[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            pkgs[mod_name] = None

    cuda_info: dict[str, Any] = {"available": False}
    try:
        import torch

        cuda_info["available"] = bool(torch.cuda.is_available())
        cuda_info["cuda_version"] = torch.version.cuda
        cuda_info["cudnn_version"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            cuda_info["device_name"] = torch.cuda.get_device_name(0)
            cuda_info["compute_capability"] = list(torch.cuda.get_device_capability(0))
            cuda_info["total_memory_bytes"] = int(torch.cuda.get_device_properties(0).total_memory)
    except Exception as exc:
        cuda_info["error"] = str(exc)

    disk = shutil.disk_usage(Path.home())
    ina = discover_ina3221_sensors(sysfs_root)
    thermal = discover_thermal_zones(sysfs_root)
    nvp = read_nvpmodel_state(sysfs_root=sysfs_root)
    model_str = _read_text_optional(Path("/proc/device-tree/model"))
    if model_str:
        model_str = model_str.replace("\x00", "").strip()
    tegra_rel = _read_text_optional(Path("/etc/nv_tegra_release"))

    mem_info: dict[str, int] = {}
    mem_raw = _read_text_optional(Path("/proc/meminfo"))
    if mem_raw:
        for ln in mem_raw.splitlines():
            parts = ln.split()
            if len(parts) >= 2 and parts[0].rstrip(":") in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                mem_info[parts[0].rstrip(":") + "_kb"] = int(parts[1])

    trtexec_rc, trtexec_out, _ = _run_cmd_readonly([trtexec_bin, "--help"], timeout_s=10)
    trtexec_header = trtexec_out.splitlines()[0] if trtexec_out else None

    return {
        "schema": BATCH_SCHEMA_VERSION,
        "utc": utc_now_iso(),
        "hostname": platform.node(),
        "kernel": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "board_model": model_str,
        "l4t_release": tegra_rel,
        "memory_kb": mem_info,
        "home_disk_bytes": {"total": disk.total, "used": disk.used, "free": disk.free},
        "packages": pkgs,
        "cuda": cuda_info,
        "trtexec_path": trtexec_bin,
        "trtexec_ok": trtexec_rc == 0,
        "trtexec_header": trtexec_header,
        "ina3221": ina,
        "ina3221_sample": read_ina3221_sample(ina) if ina.get("found") else None,
        "thermal_zones": thermal,
        "tj_c": read_tj_c(thermal),
        "nvpmodel": nvp,
    }


# ---------------------------------------------------------------------------
# Single-writer file lock & heartbeat
# ---------------------------------------------------------------------------


class SingleWriterLock:
    """Exclusive non-blocking flock guard preventing duplicate benchmark runs."""

    def __init__(self, lock_path: Path, metadata: dict[str, Any]) -> None:
        self.lock_path = lock_path
        self.metadata = metadata
        self._fd: int | None = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            holder = _read_text_optional(self.lock_path) or "<unreadable>"
            raise RuntimeError(f"Another active Topic 11 writer holds {self.lock_path}: {holder}") from exc
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        payload = json.dumps(
            {**self.metadata, "pid": os.getpid(), "acquired_utc": utc_now_iso()},
            indent=2,
            ensure_ascii=False,
        )
        os.write(fd, (payload + "\n").encode("utf-8"))
        os.fsync(fd)
        self._fd = fd

    def release(self) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None

    def __enter__(self) -> "SingleWriterLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def write_heartbeat(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_json(path, {**payload, "updated_utc": utc_now_iso(), "pid": os.getpid()})


# ---------------------------------------------------------------------------
# Deterministic mode plan & completion marker verification
# ---------------------------------------------------------------------------


def build_mode_plan(
    plan_rows: list[dict[str, Any]],
    mode: str,
    rounds: tuple[int, ...] = ROUNDS,
) -> dict[str, Any]:
    """Generate deterministic per-round block-shuffled execution plan matching §3.1/§3.2."""
    expected = build_expected_keys(plan_rows, modes=(mode,), rounds=rounds)
    row_by_cid = {r["config_id"]: r for r in plan_rows}
    tasks: list[dict[str, Any]] = []

    latency_backend_order = ("cpu1", "cpu4", "gpu_native", "gpu_static", "trt_fp32", "trt_accel")
    power_backend_order = ("cpu4", "gpu_static", "gpu_native", "trt_accel", "cpu1")

    for rnd in rounds:
        seed = BLOCK_SEED_BASE + int(rnd)
        # Latency blocks first, then power blocks (grouped by backend)
        for b_idx, backend in enumerate(latency_backend_order):
            cids = [k[4] for k in expected if k[1] == rnd and k[2] == "latency" and k[3] == backend]
            rng = random.Random(seed * 100 + b_idx)
            rng.shuffle(cids)
            for pos, cid in enumerate(cids):
                tasks.append(
                    {
                        "power_mode": mode,
                        "round": rnd,
                        "block_seed": seed,
                        "kind": "latency",
                        "backend": backend,
                        "config_id": cid,
                        "method": row_by_cid[cid]["method"],
                        "order_in_block": pos,
                    }
                )
        for b_idx, backend in enumerate(power_backend_order):
            cids = [k[4] for k in expected if k[1] == rnd and k[2] == "power" and k[3] == backend]
            rng = random.Random(seed * 100 + 50 + b_idx)
            rng.shuffle(cids)
            for pos, cid in enumerate(cids):
                tasks.append(
                    {
                        "power_mode": mode,
                        "round": rnd,
                        "block_seed": seed,
                        "kind": "power",
                        "backend": backend,
                        "config_id": cid,
                        "method": row_by_cid[cid]["method"],
                        "order_in_block": pos,
                    }
                )

    actual_keys = [(t["power_mode"], t["round"], t["kind"], t["backend"], t["config_id"]) for t in tasks]
    if set(actual_keys) != set(expected) or len(actual_keys) != len(expected):
        raise RuntimeError("Mode plan key set mismatch with canonical expected keys")

    return {
        "schema": BATCH_SCHEMA_VERSION,
        "power_mode": mode,
        "rounds": list(rounds),
        "expected_count": len(expected),
        "expected_latency_count": sum(1 for t in tasks if t["kind"] == "latency"),
        "expected_power_count": sum(1 for t in tasks if t["kind"] == "power"),
        "tasks": tasks,
    }


def marker_filename(kind: str, rnd: int, backend: str, config_id: str) -> str:
    return f"{kind}__r{rnd}__{backend}__{config_id}.done.json"


def verify_marker_valid(
    mode_dir: Path,
    task: dict[str, Any],
    *,
    expected_bundle_sha: str | None = None,
) -> tuple[bool, str]:
    """Check whether a task's completion marker and all referenced raw files/SHAs are intact."""
    mpath = mode_dir / "markers" / marker_filename(
        task["kind"], task["round"], task["backend"], task["config_id"]
    )
    if not mpath.is_file():
        return False, "marker_missing"
    try:
        marker = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"marker_corrupt:{exc}"
    if marker.get("status") != "COMPLETE":
        return False, f"marker_status={marker.get('status')!r}"
    key = [task["power_mode"], task["round"], task["kind"], task["backend"], task["config_id"]]
    if marker.get("key") != key:
        return False, "marker_key_mismatch"
    attempt_rel = marker.get("attempt_relpath")
    if not attempt_rel:
        return False, "missing_attempt_relpath"
    attempt_dir = mode_dir / attempt_rel
    meta_path = attempt_dir / "meta.json"
    if not meta_path.is_file():
        return False, "meta_missing"
    if sha256_file(meta_path) != marker.get("meta_sha256"):
        return False, "meta_sha256_mismatch"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"meta_corrupt:{exc}"
    if not meta.get("valid", False) or meta.get("status") != "PASS":
        return False, f"meta_invalid:{meta.get('invalid_reason')}"
    if expected_bundle_sha and meta.get("bundle_manifest_sha256") != expected_bundle_sha:
        return False, "bundle_sha256_mismatch"
    file_shas = meta.get("file_sha256s", {})
    if not file_shas:
        return False, "empty_file_sha256s"
    for fname, expected_sha in file_shas.items():
        fp = attempt_dir / fname
        if not fp.is_file():
            return False, f"missing_raw_file:{fname}"
        if sha256_file(fp) != expected_sha:
            return False, f"raw_file_sha_mismatch:{fname}"
    if task["kind"] == "power" and not meta.get("cooldown_passed", False):
        return False, "cooldown_not_passed"
    return True, "ok"


def next_attempt_number(record_root: Path) -> int:
    if not record_root.is_dir():
        return 1
    nums = []
    for child in record_root.iterdir():
        m = re.fullmatch(r"attempt_(\d+)", child.name)
        if m:
            nums.append(int(m.group(1)))
    return (max(nums) + 1) if nums else 1


# ---------------------------------------------------------------------------
# Subprocess isolation helper
# ---------------------------------------------------------------------------


def _run_isolated_worker(
    subcmd: str,
    payload: dict[str, Any],
    *,
    cpu_threads: int | None = None,
    hide_gpu: bool = False,
    timeout_s: int = 3600,
) -> dict[str, Any]:
    """Launch an isolated child Python process for a single config/backend unit."""
    env = os.environ.copy()
    if hide_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    if cpu_threads is not None:
        t_str = str(int(cpu_threads))
        env["OMP_NUM_THREADS"] = t_str
        env["OPENBLAS_NUM_THREADS"] = t_str
        env["MKL_NUM_THREADS"] = t_str
        env["NUMEXPR_NUM_THREADS"] = t_str
        env["VECLIB_MAXIMUM_THREADS"] = t_str

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix="t11_req_", delete=False, encoding="utf-8"
    ) as req_f:
        json.dump(payload, req_f, ensure_ascii=False)
        req_path = Path(req_f.name)
    out_path = req_path.with_suffix(".out.json")

    cmd = [
        sys.executable,
        "-B",
        "-m",
        "scripts.remote_workflow.edge_benchmark.jetson_runner",
        subcmd,
        "--req-json",
        str(req_path),
        "--out-json",
        str(out_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0 or not out_path.is_file():
            raise RuntimeError(
                f"Isolated worker {subcmd} failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )
        return json.loads(out_path.read_text(encoding="utf-8"))
    finally:
        for p in (req_path, out_path):
            try:
                p.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Telemetry sampler thread for power tests & idle baselines
# ---------------------------------------------------------------------------


class TelemetryRecorder:
    """Background recorder for INA3221, GPU cur_freq, tj-thermal, CPU cur_freq, and tegrastats."""

    def __init__(
        self,
        ina_csv: Path,
        gpufreq_csv: Path,
        tegrastats_txt: Path,
        *,
        ina_interval_s: float = 0.2,
        gpu_interval_s: float = 0.2,
        tegrastats_interval_ms: int = 200,
        sysfs_root: Path = Path("/sys"),
    ) -> None:
        self.ina_csv = ina_csv
        self.gpufreq_csv = gpufreq_csv
        self.tegrastats_txt = tegrastats_txt
        self.ina_interval_s = float(ina_interval_s)
        self.gpu_interval_s = float(gpu_interval_s)
        self.tegrastats_interval_ms = int(tegrastats_interval_ms)
        self.sysfs_root = sysfs_root
        self.ina_info = discover_ina3221_sensors(sysfs_root)
        self.thermal = discover_thermal_zones(sysfs_root)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._ts_proc: subprocess.Popen | None = None
        self._ts_file = None
        self.ina_samples = 0
        self.gpu_samples = 0

    def _ina_loop(self) -> None:
        self.ina_csv.parent.mkdir(parents=True, exist_ok=True)
        with self.ina_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "mono_s",
                    "utc_iso",
                    "vdd_in_mv",
                    "vdd_in_ma",
                    "vdd_in_w",
                    "vdd_cpu_gpu_cv_mv",
                    "vdd_cpu_gpu_cv_ma",
                    "vdd_cpu_gpu_cv_w",
                    "vdd_soc_mv",
                    "vdd_soc_ma",
                    "vdd_soc_w",
                ]
            )
            next_t = time.monotonic()
            while not self._stop.is_set():
                now = time.monotonic()
                s = read_ina3221_sample(self.ina_info)
                w.writerow(
                    [
                        f"{now:.6f}",
                        utc_now_iso(),
                        "" if s["VDD_IN_mv"] is None else f"{s['VDD_IN_mv']:.3f}",
                        "" if s["VDD_IN_ma"] is None else f"{s['VDD_IN_ma']:.3f}",
                        "" if s["VDD_IN_w"] is None else f"{s['VDD_IN_w']:.6f}",
                        "" if s["VDD_CPU_GPU_CV_mv"] is None else f"{s['VDD_CPU_GPU_CV_mv']:.3f}",
                        "" if s["VDD_CPU_GPU_CV_ma"] is None else f"{s['VDD_CPU_GPU_CV_ma']:.3f}",
                        "" if s["VDD_CPU_GPU_CV_w"] is None else f"{s['VDD_CPU_GPU_CV_w']:.6f}",
                        "" if s["VDD_SOC_mv"] is None else f"{s['VDD_SOC_mv']:.3f}",
                        "" if s["VDD_SOC_ma"] is None else f"{s['VDD_SOC_ma']:.3f}",
                        "" if s["VDD_SOC_w"] is None else f"{s['VDD_SOC_w']:.6f}",
                    ]
                )
                self.ina_samples += 1
                next_t += self.ina_interval_s
                sleep_s = next_t - time.monotonic()
                if sleep_s > 0:
                    self._stop.wait(sleep_s)
                else:
                    next_t = time.monotonic()

    def _gpu_loop(self) -> None:
        self.gpufreq_csv.parent.mkdir(parents=True, exist_ok=True)
        with self.gpufreq_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["mono_s", "gpu_cur_freq_hz", "tj_c", "cpu_max_cur_khz"])
            next_t = time.monotonic()
            while not self._stop.is_set():
                now = time.monotonic()
                gf = read_gpu_cur_freq_hz(self.sysfs_root)
                tj = read_tj_c(self.thermal)
                cf = read_max_online_cpu_cur_khz(self.sysfs_root)
                w.writerow(
                    [
                        f"{now:.6f}",
                        "" if gf is None else str(gf),
                        "" if tj is None else f"{tj:.3f}",
                        "" if cf is None else str(cf),
                    ]
                )
                self.gpu_samples += 1
                next_t += self.gpu_interval_s
                sleep_s = next_t - time.monotonic()
                if sleep_s > 0:
                    self._stop.wait(sleep_s)
                else:
                    next_t = time.monotonic()

    def start(self) -> None:
        self._stop.clear()
        self.tegrastats_txt.parent.mkdir(parents=True, exist_ok=True)
        if shutil.which("tegrastats"):
            self._ts_file = self.tegrastats_txt.open("w", encoding="utf-8")
            self._ts_proc = subprocess.Popen(
                ["tegrastats", "--interval", str(self.tegrastats_interval_ms)],
                stdout=self._ts_file,
                stderr=subprocess.STDOUT,
            )
        else:
            self.tegrastats_txt.write_text("# tegrastats unavailable\n", encoding="utf-8")
        t_ina = threading.Thread(target=self._ina_loop, daemon=True)
        t_gpu = threading.Thread(target=self._gpu_loop, daemon=True)
        t_ina.start()
        t_gpu.start()
        self._threads = [t_ina, t_gpu]

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5.0)
        if self._ts_proc is not None:
            self._ts_proc.terminate()
            try:
                self._ts_proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._ts_proc.kill()
                self._ts_proc.wait(timeout=2.0)
            self._ts_proc = None
        if self._ts_file is not None:
            self._ts_file.close()
            self._ts_file = None


def capture_idle_baseline(
    mode_dir: Path,
    mode: str,
    *,
    settle_s: float = 60.0,
    sample_s: float = 30.0,
    sysfs_root: Path = Path("/sys"),
) -> dict[str, Any]:
    """Wait settle_s for thermal stability, then capture sample_s idle baseline."""
    b_dir = mode_dir / "baselines"
    b_dir.mkdir(parents=True, exist_ok=True)
    baseline_id = f"idle_{mode}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    if settle_s > 0:
        time.sleep(settle_s)
    ina_csv = b_dir / f"{baseline_id}_ina3221.csv"
    gpu_csv = b_dir / f"{baseline_id}_gpufreq.csv"
    ts_txt = b_dir / f"{baseline_id}_tegrastats.txt"
    rec = TelemetryRecorder(ina_csv, gpu_csv, ts_txt, sysfs_root=sysfs_root)
    t0 = time.monotonic()
    utc0 = utc_now_iso()
    rec.start()
    time.sleep(sample_s)
    rec.stop()
    t1 = time.monotonic()
    utc1 = utc_now_iso()

    def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
        if not vals:
            return None, None
        m = math.fsum(vals) / len(vals)
        if len(vals) < 2:
            return m, 0.0
        s = math.sqrt(math.fsum((v - m) ** 2 for v in vals) / (len(vals) - 1))
        return m, s

    rails: dict[str, list[float]] = {"vdd_in_w": [], "vdd_cpu_gpu_cv_w": [], "vdd_soc_w": []}
    with ina_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for k in rails:
                if row[k]:
                    rails[k].append(float(row[k]))
    tjs: list[float] = []
    with gpu_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["tj_c"]:
                tjs.append(float(row["tj_c"]))

    if not rails["vdd_in_w"] or not tjs:
        raise RuntimeError(f"Idle baseline capture yielded empty INA3221 or tj samples ({baseline_id})")

    summary = {
        "baseline_id": baseline_id,
        "power_mode": mode,
        "settle_s": settle_s,
        "sample_s": sample_s,
        "start_utc": utc0,
        "stop_utc": utc1,
        "start_mono_s": t0,
        "stop_mono_s": t1,
        "ina_sample_count": len(rails["vdd_in_w"]),
        "tj_sample_count": len(tjs),
        "vdd_in_w_mean": _mean_std(rails["vdd_in_w"])[0],
        "vdd_in_w_std": _mean_std(rails["vdd_in_w"])[1],
        "vdd_cpu_gpu_cv_w_mean": _mean_std(rails["vdd_cpu_gpu_cv_w"])[0],
        "vdd_cpu_gpu_cv_w_std": _mean_std(rails["vdd_cpu_gpu_cv_w"])[1],
        "vdd_soc_w_mean": _mean_std(rails["vdd_soc_w"])[0],
        "vdd_soc_w_std": _mean_std(rails["vdd_soc_w"])[1],
        "tj_c_mean": _mean_std(tjs)[0],
        "tj_c_std": _mean_std(tjs)[1],
        "sensor_mapping": discover_ina3221_sensors(sysfs_root),
        "files": {
            "ina3221_csv": ina_csv.name,
            "gpufreq_csv": gpu_csv.name,
            "tegrastats_txt": ts_txt.name,
        },
        "file_sha256s": {
            ina_csv.name: sha256_file(ina_csv),
            gpu_csv.name: sha256_file(gpu_csv),
            ts_txt.name: sha256_file(ts_txt),
        },
    }
    atomic_write_json(b_dir / f"{baseline_id}.json", summary)
    return summary


def run_cooldown(
    cooldown_csv: Path,
    idle_tj_mean_c: float,
    *,
    min_s: float = 30.0,
    max_s: float = 120.0,
    margin_c: float = 3.0,
    sysfs_root: Path = Path("/sys"),
) -> dict[str, Any]:
    """Idle >= min_s until tj <= idle_tj_mean_c + margin_c (up to max_s)."""
    ina = discover_ina3221_sensors(sysfs_root)
    thermal = discover_thermal_zones(sysfs_root)
    target_tj = float(idle_tj_mean_c) + float(margin_c)
    t0 = time.monotonic()
    start_tj = read_tj_c(thermal)
    end_tj = start_tj
    passed = False
    cooldown_csv.parent.mkdir(parents=True, exist_ok=True)
    with cooldown_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["mono_s", "elapsed_s", "tj_c", "vdd_in_w"])
        while True:
            now = time.monotonic()
            elapsed = now - t0
            tj = read_tj_c(thermal)
            s = read_ina3221_sample(ina) if ina.get("found") else {"VDD_IN_w": None}
            end_tj = tj
            w.writerow(
                [
                    f"{now:.6f}",
                    f"{elapsed:.3f}",
                    "" if tj is None else f"{tj:.3f}",
                    "" if s.get("VDD_IN_w") is None else f"{s['VDD_IN_w']:.6f}",
                ]
            )
            if elapsed >= min_s and tj is not None and tj <= target_tj:
                passed = True
                break
            if elapsed >= max_s:
                passed = bool(tj is not None and tj <= target_tj)
                break
            time.sleep(1.0)
    t1 = time.monotonic()
    return {
        "cooldown_start_mono_s": t0,
        "cooldown_stop_mono_s": t1,
        "cooldown_duration_s": round(t1 - t0, 3),
        "cooldown_start_tj_c": start_tj,
        "cooldown_end_tj_c": end_tj,
        "cooldown_target_tj_c": target_tj,
        "cooldown_passed": passed,
    }


# ---------------------------------------------------------------------------
# Isolated worker implementations (loaded only inside child subprocess)
# ---------------------------------------------------------------------------


def _load_config_runner(
    config_row: dict[str, Any],
    bundle_dir: Path,
    backend: str,
    *,
    engine_path: str | None = None,
    engine_sha256: str | None = None,
):
    """Instantiate frontend + inference callable inside an isolated worker subprocess."""
    import torch

    from scripts.remote_workflow.edge_benchmark.export_wrappers import (
        SplitBartlettRunner,
        SplitGrnnRunner,
        TrtEngineRunner,
        build_static_wrapper,
        disable_tf32_ieee,
        load_frozen_asset,
    )
    from scripts.remote_workflow.edge_benchmark.streaming_frontends import (
        frontend_kind_for_config,
        make_frontend,
    )

    is_cpu = backend in ("cpu1", "cpu4", "cpu_fp32")
    if is_cpu:
        if torch.cuda.is_available():
            raise RuntimeError(f"GPU visible in CPU-only backend {backend}!")
        if backend == "cpu1":
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        else:
            torch.set_num_threads(4)
        device = torch.device("cpu")
        fp32_info = {"api": "cpu_fp32", "torch_version": torch.__version__, "num_threads": torch.get_num_threads()}
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA unavailable for GPU/TRT backend {backend}; CPU fallback forbidden!")
        device = torch.device("cuda")
        fp32_info = disable_tf32_ieee()

    fk = frontend_kind_for_config(config_row)
    frontend = make_frontend(fk)
    art_path = bundle_dir / config_row["artifact_relpath"]

    if backend in ("trt_fp32", "trt_accel", "trt_fp16_probe"):
        if not engine_path:
            raise ValueError(f"TRT backend {backend} requires engine_path")
        trt_runner = TrtEngineRunner(engine_path, expected_sha256=engine_sha256)
        range_grid_gpu = None
        if config_row["discrete"]:
            # Load only the grid buffer from checkpoint CPU
            asset_cpu = load_frozen_asset(config_row, art_path, device="cpu")
            range_grid_gpu = torch.as_tensor(asset_cpu.range_grid_km, dtype=torch.float32, device="cuda")
            del asset_cpu
        return {
            "frontend": frontend,
            "frontend_kind": fk,
            "device": device,
            "mode": "trt",
            "trt_runner": trt_runner,
            "range_grid_gpu": range_grid_gpu,
            "discrete": bool(config_row["discrete"]),
            "model_key": config_row["model"],
            "fp32_info": fp32_info,
        }

    asset = load_frozen_asset(config_row, art_path, device=device)
    if config_row["model"] == "scm_grnn_range":
        runner = SplitGrnnRunner(asset.model, device)
        return {
            "frontend": frontend,
            "frontend_kind": fk,
            "device": device,
            "mode": "grnn",
            "grnn_runner": runner,
            "discrete": False,
            "model_key": config_row["model"],
            "fp32_info": fp32_info,
        }
    if config_row["model"] == "scm_bartlett_mfp_range":
        runner = SplitBartlettRunner(asset.model, device)
        return {
            "frontend": frontend,
            "frontend_kind": fk,
            "device": device,
            "mode": "bartlett",
            "bartlett_runner": runner,
            "discrete": True,
            "model_key": config_row["model"],
            "fp32_info": fp32_info,
        }
    if backend in ("gpu_static", "gpu_static_fp32"):
        wrapper = build_static_wrapper(asset, device=device)
        return {
            "frontend": frontend,
            "frontend_kind": fk,
            "device": device,
            "mode": "static_neural",
            "wrapper": wrapper,
            "asset": asset,
            "discrete": bool(config_row["discrete"]),
            "model_key": config_row["model"],
            "fp32_info": fp32_info,
        }
    return {
        "frontend": frontend,
        "frontend_kind": fk,
        "device": device,
        "mode": "native_neural",
        "asset": asset,
        "discrete": bool(config_row["discrete"]),
        "model_key": config_row["model"],
        "fp32_info": fp32_info,
    }


def _infer_one_window(
    ctx: dict[str, Any],
    pressure: Any,
    window_idx: int,
    *,
    return_scores: bool = False,
) -> dict[str, Any]:
    """Run one complete window A -> B -> C with exact wall-clock & CUDA event timing."""
    import numpy as np
    import torch

    dev: torch.device = ctx["device"]
    mode: str = ctx["mode"]
    mk: str = ctx["model_key"]
    is_cuda = dev.type == "cuda"

    t_wall0 = time.perf_counter_ns()
    fe_out = ctx["frontend"].process_buffer_window(pressure, window_idx)
    t_a1 = time.perf_counter_ns()
    stage_a_ms = (t_a1 - t_wall0) * 1.0e-6

    scores_np: np.ndarray | None = None

    with torch.no_grad():
        if not is_cuda:
            stage_b_ms = 0.0
            t_c0 = time.perf_counter_ns()
            if mode == "grnn":
                x_flat = torch.from_numpy(fe_out.reshape(1, -1))
                pred_km = float(ctx["grnn_runner"].compute_on_device(x_flat).item())
            elif mode == "bartlett":
                x_t = torch.from_numpy(fe_out)
                if return_scores:
                    pk, surf = ctx["bartlett_runner"].compute_surface_on_device(x_t)
                    pred_km = float(pk.item())
                    scores_np = surf[0].numpy().astype("<f4", copy=False)
                else:
                    pred_km = float(ctx["bartlett_runner"].compute_range_on_device(x_t).item())
            elif mode == "static_neural":
                x_t = torch.from_numpy(fe_out)
                pred_km = float(ctx["wrapper"](x_t).item())
            else:  # native_neural
                asset = ctx["asset"]
                m = asset.model
                if mk == "ACA_Author":
                    inp = {
                        "log_mel": torch.from_numpy(fe_out["log_mel"]),
                        "gcc_phat": torch.from_numpy(fe_out["gcc_phat"]),
                    }
                    _, aux = m.forward_with_aux(inp)
                    pred_km = float(aux["prediction_km"].item())
                elif mk in ("LD_Paper", "scm_niu_fnn_range"):
                    x_t = torch.from_numpy(fe_out)
                    _, aux = m.forward_with_aux(x_t)
                    lg = aux["logits"]
                    grid = m.range_grid_km if mk == "LD_Paper" else m.range_centers_km
                    pred_km = float(grid[lg.argmax(dim=-1)].item())
                    if return_scores:
                        scores_np = lg[0].numpy().astype("<f4", copy=False)
                elif mk in ("MTCL_Paper", "scm_mtcl_paper_range"):
                    x_t = torch.from_numpy(fe_out)
                    pred_km = float(m._km(m(x_t)).item())
                else:
                    x_t = torch.from_numpy(fe_out)
                    pred_norm = float(m(x_t).item())
                    pred_km = pred_norm * float(asset.target_std_km) + float(asset.target_mean_km)
            t_c1 = time.perf_counter_ns()
            stage_c_ms = (t_c1 - t_c0) * 1.0e-6
            t_wall1 = t_c1
        else:
            stream = torch.cuda.current_stream()
            ev_c0 = torch.cuda.Event(enable_timing=True)
            ev_c1 = torch.cuda.Event(enable_timing=True)

            t_h2d0 = time.perf_counter_ns()
            if mk == "ACA_Author":
                x_gpu: Any = {
                    "log_mel": torch.from_numpy(fe_out["log_mel"]).to(dev),
                    "gcc_phat": torch.from_numpy(fe_out["gcc_phat"]).to(dev),
                }
            elif mode == "grnn":
                x_gpu = torch.from_numpy(fe_out.reshape(1, -1)).to(dev)
            else:
                x_gpu = torch.from_numpy(fe_out).to(dev)
            t_h2d1 = time.perf_counter_ns()

            ev_c0.record(stream)
            if mode == "trt":
                tr = ctx["trt_runner"]
                if mk == "ACA_Author":
                    outs = tr.execute_on_stream(x_gpu, stream=stream)
                else:
                    outs = tr.execute_on_stream({"scm": x_gpu}, stream=stream)
                if ctx["discrete"]:
                    lg_gpu = outs["logits"]
                    out_km_gpu = ctx["range_grid_gpu"][lg_gpu.argmax(dim=-1)]
                else:
                    out_km_gpu = outs["pred_range_km"]
                    lg_gpu = None
            elif mode == "grnn":
                out_km_gpu = ctx["grnn_runner"].compute_on_device(x_gpu)
                lg_gpu = None
            elif mode == "bartlett":
                if return_scores:
                    out_km_gpu, surf_gpu = ctx["bartlett_runner"].compute_surface_on_device(x_gpu)
                else:
                    out_km_gpu = ctx["bartlett_runner"].compute_range_on_device(x_gpu)
                    surf_gpu = None
                lg_gpu = None
            elif mode == "static_neural":
                out_km_gpu = ctx["wrapper"](x_gpu)
                lg_gpu = None
            else:  # native_neural
                asset = ctx["asset"]
                m = asset.model
                if mk == "ACA_Author":
                    _, aux = m.forward_with_aux(x_gpu)
                    out_km_gpu = aux["prediction_km"]
                    lg_gpu = None
                elif mk in ("LD_Paper", "scm_niu_fnn_range"):
                    _, aux = m.forward_with_aux(x_gpu)
                    lg_gpu = aux["logits"]
                    grid = m.range_grid_km if mk == "LD_Paper" else m.range_centers_km
                    out_km_gpu = grid[lg_gpu.argmax(dim=-1)]
                elif mk in ("MTCL_Paper", "scm_mtcl_paper_range"):
                    out_km_gpu = m._km(m(x_gpu))
                    lg_gpu = None
                else:
                    out_km_gpu = m(x_gpu) * float(asset.target_std_km) + float(asset.target_mean_km)
                    lg_gpu = None
            ev_c1.record(stream)
            ev_c1.synchronize()
            stage_c_ms = float(ev_c0.elapsed_time(ev_c1))

            t_d2h0 = time.perf_counter_ns()
            pred_km = float(out_km_gpu.item())
            t_d2h1 = time.perf_counter_ns()
            t_wall1 = t_d2h1
            stage_b_ms = ((t_h2d1 - t_h2d0) + (t_d2h1 - t_d2h0)) * 1.0e-6

            if return_scores:
                if mode == "bartlett" and surf_gpu is not None:
                    scores_np = surf_gpu[0].detach().cpu().numpy().astype("<f4", copy=False)
                elif lg_gpu is not None:
                    scores_np = lg_gpu[0].detach().cpu().numpy().astype("<f4", copy=False)

    wall_ms = (t_wall1 - t_wall0) * 1.0e-6
    gap_ms = wall_ms - (stage_a_ms + stage_b_ms + stage_c_ms)
    return {
        "pred_range_km": pred_km,
        "stage_a_ms": stage_a_ms,
        "stage_b_ms": stage_b_ms,
        "stage_c_ms": stage_c_ms,
        "wall_ms": wall_ms,
        "overhead_gap_ms": gap_ms,
        "scores": scores_np,
    }


def _worker_static_resource(req: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import torch
    from scripts.remote_workflow.edge_benchmark.export_wrappers import (
        SplitBartlettRunner,
        disable_tf32_ieee,
        load_frozen_asset,
        profile_static_resources,
    )

    bundle_dir = Path(req["bundle_dir"])
    row = req["config_row"]
    art_path = bundle_dir / row["artifact_relpath"]
    asset = load_frozen_asset(row, art_path, device="cpu")
    res = profile_static_resources(asset, compute_macs=True)

    # Measure peak RSS (CPU) and CUDA allocation peak (GPU) cleanly
    if torch.cuda.is_available():
        disable_tf32_ieee()
        torch.cuda.reset_peak_memory_stats()
        ctx = _load_config_runner(row, bundle_dir, "gpu_static" if row["static_gpu"] else "gpu_native")
        pressure = np.load(bundle_dir / "supplementary" / "s5_pressure_3598_4306_f64.npy", mmap_mode="r")
        _ = _infer_one_window(ctx, pressure, 0)
        torch.cuda.synchronize()
        res["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        res["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        if row["model"] == "scm_bartlett_mfp_range":
            res["bartlett_expand_time_ms"] = float(ctx["bartlett_runner"].expand_time_ms)
    else:
        res["peak_cuda_allocated_bytes"] = None
        res["peak_cuda_reserved_bytes"] = None

    # On Linux ru_maxrss is in KiB
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res["peak_rss_bytes"] = int(ru * 1024 if sys.platform.startswith("linux") else ru)
    res["unified_memory_note"] = "Jetson unified memory: peak_rss_bytes and peak_cuda_allocated_bytes overlap and must not be summed."
    return res


def _read_hist_csv(path: Path) -> tuple[Any, Any, Any, Any]:
    import numpy as np

    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != WINDOW_COUNT:
        raise ValueError(f"{path}: expected {WINDOW_COUNT} rows, got {len(rows)}")
    return (
        np.asarray([int(r["source_segment_idx"]) for r in rows], dtype=np.int64),
        np.asarray([float(r["window_center_s"]) for r in rows], dtype=np.float64),
        np.asarray([float(r["pred_range_km"]) for r in rows], dtype=np.float64),
        np.asarray([float(r["true_range_km"]) for r in rows], dtype=np.float64),
    )


def _evaluate_ieee_dual_ref(
    preds_km: Any,
    true_km: Any,
    ref_ieee_pred_csv: Path | None,
    *,
    num_windows: int,
    discrete: bool,
    score_ok: bool,
    historical_tf32_provenance_gap: bool,
    hist_passed: bool,
    hist_fail_reason: str | None,
) -> dict[str, Any]:
    """Evaluate strict same-precision IEEE FP32 parity against haiqin IEEE FP32 reference CSV.

    Never alters historical CSV metrics or relaxes any numeric threshold. A path passes
    via ``haiqin_ieee_fp32_dual_ref`` ONLY when ``historical_tf32_provenance_gap`` was
    verified on haiqin (cuDNN TF32 reproduces the frozen historical CSV to <= 0.005 m)
    AND the Jetson IEEE FP32 predictions pass the exact same hard thresholds against
    haiqin's strict IEEE FP32 reference CSV.
    """
    import numpy as np

    ieee_ref_mae_m: float | None = None
    abs_dmae_ieee_m: float | None = None
    p99_ieee_m: float | None = None
    max_ieee_m: float | None = None
    status_vs_ieee: str | None = None
    ieee_passed = False

    if ref_ieee_pred_csv is not None and ref_ieee_pred_csv.is_file() and num_windows == WINDOW_COUNT:
        _, _, ieee_pred_km, ieee_true_km = _read_hist_csv(ref_ieee_pred_csv)
        if not np.allclose(ieee_true_km[:num_windows], true_km[:num_windows], atol=1.0e-5):
            raise ValueError(f"{ref_ieee_pred_csv}: true_range_km disagrees with historical CSV")
        err_pred_m = np.abs(preds_km[:num_windows] - true_km[:num_windows]) * 1000.0
        err_ieee_m = np.abs(ieee_pred_km[:num_windows] - true_km[:num_windows]) * 1000.0
        diff_ieee_m = np.abs(preds_km[:num_windows] - ieee_pred_km[:num_windows]) * 1000.0
        mae_m = float(np.mean(err_pred_m))
        ieee_ref_mae_m = float(np.mean(err_ieee_m))
        abs_dmae_ieee_m = abs(mae_m - ieee_ref_mae_m)
        p99_ieee_m = float(np.percentile(diff_ieee_m, 99))
        max_ieee_m = float(np.max(diff_ieee_m))
        if discrete:
            ieee_passed = (abs_dmae_ieee_m <= FIDELITY_THRESHOLDS["fp32_delta_mae_m"]) and score_ok
        else:
            ieee_passed = (
                abs_dmae_ieee_m <= FIDELITY_THRESHOLDS["fp32_delta_mae_m"]
                and max_ieee_m <= FIDELITY_THRESHOLDS["fp32_continuous_max_win_m"]
            )
        status_vs_ieee = "PASS" if ieee_passed else "FAIL"

    status_vs_hist = "PASS" if hist_passed else "FAIL"
    historical_tf32_note: str | None = None
    if hist_passed:
        passed = True
        gate_basis = "historical_csv"
        fail_reason = None
    elif historical_tf32_provenance_gap and ieee_passed and (not discrete or score_ok):
        passed = True
        gate_basis = "haiqin_ieee_fp32_dual_ref"
        fail_reason = None
        historical_tf32_note = (
            f"Historical CSV generated with haiqin default cuDNN TF32 ({hist_fail_reason}); "
            f"same-precision IEEE FP32 vs haiqin PASS (|dMAE|={abs_dmae_ieee_m:.5f}m, max={max_ieee_m:.5f}m)"
        )
    else:
        passed = False
        gate_basis = "historical_csv"
        fail_reason = hist_fail_reason

    return {
        "ieee_ref_mae_m": ieee_ref_mae_m,
        "abs_delta_mae_vs_ieee_m": abs_dmae_ieee_m,
        "p99_abs_diff_vs_ieee_m": p99_ieee_m,
        "max_abs_diff_vs_ieee_m": max_ieee_m,
        "status_vs_historical_csv": status_vs_hist,
        "status_vs_haiqin_ieee_fp32": status_vs_ieee,
        "historical_tf32_provenance_gap": bool(historical_tf32_provenance_gap),
        "historical_tf32_note": historical_tf32_note,
        "gate_basis": gate_basis,
        "status": "PASS" if passed else "FAIL",
        "fail_reason": fail_reason,
    }


def _worker_fidelity(req: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    bundle_dir = Path(req["bundle_dir"])
    row = req["config_row"]
    cid = row["config_id"]
    backend = req["backend"]
    num_windows = int(req.get("num_windows", WINDOW_COUNT))
    pred_csv_out = Path(req["pred_csv_out"])
    score_npy_out = Path(req["score_npy_out"]) if req.get("score_npy_out") else None
    ref_pred_csv = Path(req["ref_pred_csv"])
    ref_score_npy = Path(req["ref_score_npy"]) if req.get("ref_score_npy") else None
    ref_ieee_pred_csv = Path(req["ref_ieee_pred_csv"]) if req.get("ref_ieee_pred_csv") else None
    historical_tf32_provenance_gap = bool(req.get("historical_tf32_provenance_gap", False))
    is_trt_accel = bool(req.get("is_trt_accel", False))

    pressure = np.load(bundle_dir / "supplementary" / "s5_pressure_3598_4306_f64.npy", mmap_mode="r")
    ctx = _load_config_runner(
        row,
        bundle_dir,
        backend,
        engine_path=req.get("engine_path"),
        engine_sha256=req.get("engine_sha256"),
    )

    seg_idx, centers, ref_pred_km, true_km = _read_hist_csv(ref_pred_csv)
    preds_km = np.empty((num_windows,), dtype=np.float64)
    scores_list: list[np.ndarray] = []
    need_scores = bool(row["discrete"]) and score_npy_out is not None

    ctx["frontend"].reset()
    for k in range(num_windows):
        out = _infer_one_window(ctx, pressure, k, return_scores=need_scores)
        preds_km[k] = out["pred_range_km"]
        if need_scores:
            if out["scores"] is None:
                raise RuntimeError(f"{cid}/{backend}: missing discrete scores at window {k}")
            scores_list.append(out["scores"])

    all_finite = bool(np.isfinite(preds_km).all())
    pred_csv_out.parent.mkdir(parents=True, exist_ok=True)
    with pred_csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "window_idx",
                "source_segment_idx",
                "window_center_s",
                "true_range_km",
                "pred_range_km",
                "ref_range_km",
                "abs_err_true_m",
                "abs_diff_ref_m",
            ]
        )
        for k in range(num_windows):
            err_true = abs(preds_km[k] - true_km[k]) * 1000.0
            diff_ref = abs(preds_km[k] - ref_pred_km[k]) * 1000.0
            w.writerow(
                [
                    k,
                    int(seg_idx[k]),
                    f"{centers[k]:.1f}",
                    f"{true_km[k]:.9f}",
                    f"{preds_km[k]:.9f}",
                    f"{ref_pred_km[k]:.9f}",
                    f"{err_true:.6f}",
                    f"{diff_ref:.6f}",
                ]
            )

    score_sha = None
    score_shape = None
    max_score_diff: float | None = None
    scores_finite = True
    if need_scores and score_npy_out is not None:
        scores_arr = np.ascontiguousarray(np.stack(scores_list, axis=0), dtype="<f4")
        scores_finite = bool(np.isfinite(scores_arr).all())
        score_shape = list(scores_arr.shape)
        write_npy_v1_f32(score_npy_out, tuple(int(d) for d in scores_arr.shape), scores_arr.tobytes(order="C"))
        score_sha = sha256_file(score_npy_out)
        if ref_score_npy is not None and ref_score_npy.is_file() and num_windows == WINDOW_COUNT:
            ref_scores = np.load(ref_score_npy)
            if scores_finite and np.isfinite(ref_scores).all():
                max_score_diff = float(np.max(np.abs(scores_arr.astype(np.float64) - ref_scores.astype(np.float64))))
            else:
                max_score_diff = float("inf")

    if all_finite:
        err_true_m = np.abs(preds_km - true_km[:num_windows]) * 1000.0
        ref_err_true_m = np.abs(ref_pred_km[:num_windows] - true_km[:num_windows]) * 1000.0
        diff_ref_m = np.abs(preds_km - ref_pred_km[:num_windows]) * 1000.0
        mae_m = float(np.mean(err_true_m))
        rmse_m = float(math.sqrt(float(np.mean(err_true_m ** 2))))
        ref_mae_m = float(np.mean(ref_err_true_m))
        abs_delta_mae_m = abs(mae_m - ref_mae_m)
        p99_diff_m = float(np.percentile(diff_ref_m, 99))
        max_diff_m = float(np.max(diff_ref_m))
        bin_flips = int(np.sum(diff_ref_m > 1.0e-3)) if row["discrete"] else 0
        max_jump_m = float(np.max(diff_ref_m)) if row["discrete"] else 0.0
    else:
        mae_m = rmse_m = ref_mae_m = abs_delta_mae_m = p99_diff_m = max_diff_m = max_jump_m = None
        bin_flips = num_windows

    dual_ref_fields: dict[str, Any] = {
        "ieee_ref_mae_m": None,
        "abs_delta_mae_vs_ieee_m": None,
        "p99_abs_diff_vs_ieee_m": None,
        "max_abs_diff_vs_ieee_m": None,
        "status_vs_historical_csv": None,
        "status_vs_haiqin_ieee_fp32": None,
        "historical_tf32_provenance_gap": bool(historical_tf32_provenance_gap),
        "historical_tf32_note": None,
        "gate_basis": "jetson_gpu_native_fp32" if is_trt_accel else "historical_csv",
    }

    if not all_finite or not scores_finite:
        passed = False
        fail_reason = "nonfinite_output"
        if not is_trt_accel:
            dual_ref_fields["status_vs_historical_csv"] = "FAIL"
            dual_ref_fields["status_vs_haiqin_ieee_fp32"] = "FAIL" if ref_ieee_pred_csv else None
    elif is_trt_accel:
        passed = abs_delta_mae_m <= FIDELITY_THRESHOLDS["trt_accel_delta_mae_m"]
        fail_reason = None if passed else f"abs_delta_mae_m={abs_delta_mae_m:.4f} > 0.50"
    elif row["discrete"]:
        score_ok = (max_score_diff is not None) and (max_score_diff <= FIDELITY_THRESHOLDS["fp32_discrete_score_max_abs"])
        hist_passed = (abs_delta_mae_m <= FIDELITY_THRESHOLDS["fp32_delta_mae_m"]) and score_ok
        hist_fail_reason = None if hist_passed else f"abs_delta_mae_m={abs_delta_mae_m:.4f}, max_score_diff={max_score_diff}"
        eval_dual = _evaluate_ieee_dual_ref(
            preds_km,
            true_km,
            ref_ieee_pred_csv,
            num_windows=num_windows,
            discrete=True,
            score_ok=score_ok,
            historical_tf32_provenance_gap=historical_tf32_provenance_gap,
            hist_passed=hist_passed,
            hist_fail_reason=hist_fail_reason,
        )
        passed = eval_dual["status"] == "PASS"
        fail_reason = eval_dual["fail_reason"]
        dual_ref_fields.update({k: v for k, v in eval_dual.items() if k not in ("status", "fail_reason")})
    else:
        hist_passed = (
            abs_delta_mae_m <= FIDELITY_THRESHOLDS["fp32_delta_mae_m"]
            and max_diff_m <= FIDELITY_THRESHOLDS["fp32_continuous_max_win_m"]
        )
        hist_fail_reason = None if hist_passed else f"abs_delta_mae_m={abs_delta_mae_m:.4f}, max_diff_m={max_diff_m:.4f}"
        eval_dual = _evaluate_ieee_dual_ref(
            preds_km,
            true_km,
            ref_ieee_pred_csv,
            num_windows=num_windows,
            discrete=False,
            score_ok=True,
            historical_tf32_provenance_gap=historical_tf32_provenance_gap,
            hist_passed=hist_passed,
            hist_fail_reason=hist_fail_reason,
        )
        passed = eval_dual["status"] == "PASS"
        fail_reason = eval_dual["fail_reason"]
        dual_ref_fields.update({k: v for k, v in eval_dual.items() if k not in ("status", "fail_reason")})

    return {
        "config_id": cid,
        "backend": backend,
        "num_windows": num_windows,
        "all_finite": all_finite,
        "scores_finite": scores_finite,
        "mae_m": mae_m,
        "rmse_m": rmse_m,
        "ref_mae_m": ref_mae_m,
        "abs_delta_mae_m": abs_delta_mae_m,
        "p99_abs_diff_m": p99_diff_m,
        "max_abs_diff_m": max_diff_m,
        "max_score_abs_diff": max_score_diff if (max_score_diff is not None and math.isfinite(max_score_diff)) else None,
        "bin_flip_count": bin_flips,
        "max_jump_m": max_jump_m,
        "pred_csv_sha256": sha256_file(pred_csv_out),
        "score_npy_sha256": score_sha,
        "score_shape": score_shape,
        "fp32_info": ctx["fp32_info"],
        **dual_ref_fields,
        "status": "PASS" if passed else "FAIL",
        "fail_reason": fail_reason,
    }


def _worker_trt_build_and_eval(req: dict[str, Any]) -> dict[str, Any]:
    """Export ONNX + build TRT FP32, FP16 probe, and (if needed) FP32-protected mixed engine."""
    from scripts.remote_workflow.edge_benchmark.export_wrappers import (
        build_static_wrapper,
        build_trt_engine,
        disable_tf32_ieee,
        export_wrapper_to_onnx,
        extract_sensitive_layer_names_from_onnx,
        load_frozen_asset,
        verify_wrapper_equivalence,
    )

    bundle_dir = Path(req["bundle_dir"])
    engines_dir = Path(req["engines_dir"])
    builds_root = Path(req["builds_root"])
    row = req["config_row"]
    cid = row["config_id"]
    trtexec_bin = req.get("trtexec_bin", DEFAULT_TRTEXEC)

    disable_tf32_ieee()
    asset = load_frozen_asset(row, bundle_dir / row["artifact_relpath"], device="cpu")
    wrapper = build_static_wrapper(asset, device="cpu")
    eq = verify_wrapper_equivalence(asset, wrapper, device="cpu")
    if eq["status"] != "PASS":
        raise RuntimeError(f"{cid}: static wrapper FP32 equivalence FAILED: {eq}")

    onnx_path = engines_dir / "onnx" / f"{cid}.onnx"
    onnx_info = export_wrapper_to_onnx(asset, wrapper, onnx_path, opset_version=17)

    # Topology-specific timing cache key (never shared across different shapes/precision/modes)
    topo_key = f"{row['model']}_{row['protocol']}_{row['density'] if row['static_gpu'] else 'fixed'}"
    tcache_fp32 = engines_dir / "timing_caches" / f"{topo_key}_fp32.cache"
    tcache_fp16 = engines_dir / "timing_caches" / f"{topo_key}_fp16.cache"

    reuse_existing = bool(req.get("reuse_existing", False))
    fp32_eng = engines_dir / "trt" / f"{cid}__fp32.engine"
    fp32_build = build_trt_engine(
        onnx_path,
        fp32_eng,
        builds_root / f"{cid}__fp32",
        mode="fp32",
        timing_cache_path=tcache_fp32,
        trtexec_bin=trtexec_bin,
        reuse_existing=reuse_existing,
    )

    fp16_eng = engines_dir / "trt" / f"{cid}__fp16_probe.engine"
    fp16_build = build_trt_engine(
        onnx_path,
        fp16_eng,
        builds_root / f"{cid}__fp16_probe",
        mode="fp16",
        timing_cache_path=tcache_fp16,
        trtexec_bin=trtexec_bin,
        reuse_existing=reuse_existing,
    )

    # Extract level-1, level-2, and level-3 sensitive layer candidates for optional fallback
    l1_layers = extract_sensitive_layer_names_from_onnx(onnx_path, level=1)
    l2_layers = extract_sensitive_layer_names_from_onnx(onnx_path, level=2)
    l3_layers = extract_sensitive_layer_names_from_onnx(onnx_path, level=3)

    return {
        "config_id": cid,
        "wrapper_equiv": eq,
        "onnx_info": onnx_info,
        "fp32_build": fp32_build,
        "fp16_probe_build": fp16_build,
        "sensitive_layers_l1": l1_layers,
        "sensitive_layers_l2": l2_layers,
        "sensitive_layers_l3": l3_layers,
    }


def _worker_latency(req: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    bundle_dir = Path(req["bundle_dir"])
    row = req["config_row"]
    backend = req["backend"]
    out_dir = Path(req["attempt_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    sampling_mode = req["sampling_mode"]  # "full_700" | "equidistant_100" | "probe_10"
    warmup_n = int(req["warmup_n"])
    selected_indices: list[int] = [int(i) for i in req["window_indices"]]

    pressure = np.load(bundle_dir / "supplementary" / "s5_pressure_3598_4306_f64.npy", mmap_mode="r")
    ctx = _load_config_runner(
        row,
        bundle_dir,
        backend,
        engine_path=req.get("engine_path"),
        engine_sha256=req.get("engine_sha256"),
    )

    # Warmup
    ctx["frontend"].reset()
    for w_i in range(warmup_n):
        _ = _infer_one_window(ctx, pressure, w_i % WINDOW_COUNT)

    # Reset streaming state after warmup; for Q3 prefill 15 snapshots before window 0
    ctx["frontend"].reset()
    if ctx["frontend_kind"] == "q3_scm":
        from scripts.remote_workflow.edge_benchmark.streaming_frontends import slice_bounds_local

        s0, e0 = slice_bounds_local("q3_scm", 0)
        ctx["frontend"].prefill_15_snapshots(pressure[:, s0:e0], window_idx=0)

    selected_set = set(selected_indices)
    max_target = max(selected_indices)
    rows_csv: list[list[Any]] = []
    a_list, b_list, c_list, w_list, p_list = [], [], [], [], []

    if sampling_mode == "equidistant_100" and ctx["frontend_kind"] == "q3_scm":
        # Q3 MUST update ring buffer chronologically on skipped windows (§3.4)
        for k in range(max_target + 1):
            if k in selected_set:
                out = _infer_one_window(ctx, pressure, k)
            else:
                _ = ctx["frontend"].process_buffer_window(pressure, k)
                continue
            overrun = 1 if out["wall_ms"] >= REALTIME_DEADLINE_MS else 0
            a_list.append(out["stage_a_ms"])
            b_list.append(out["stage_b_ms"])
            c_list.append(out["stage_c_ms"])
            w_list.append(out["wall_ms"])
            p_list.append(out["pred_range_km"])
            rows_csv.append(
                [
                    k,
                    f"{FIRST_WINDOW_CENTER_S + k:.1f}",
                    f"{out['stage_a_ms']:.6f}",
                    f"{out['stage_b_ms']:.6f}",
                    f"{out['stage_c_ms']:.6f}",
                    f"{out['wall_ms']:.6f}",
                    f"{out['overhead_gap_ms']:.6f}",
                    f"{out['wall_ms'] / 1000.0:.6f}",
                    overrun,
                    f"{out['pred_range_km']:.9f}",
                ]
            )
    else:
        for k in selected_indices:
            out = _infer_one_window(ctx, pressure, k)
            overrun = 1 if out["wall_ms"] >= REALTIME_DEADLINE_MS else 0
            a_list.append(out["stage_a_ms"])
            b_list.append(out["stage_b_ms"])
            c_list.append(out["stage_c_ms"])
            w_list.append(out["wall_ms"])
            p_list.append(out["pred_range_km"])
            rows_csv.append(
                [
                    k,
                    f"{FIRST_WINDOW_CENTER_S + k:.1f}",
                    f"{out['stage_a_ms']:.6f}",
                    f"{out['stage_b_ms']:.6f}",
                    f"{out['stage_c_ms']:.6f}",
                    f"{out['wall_ms']:.6f}",
                    f"{out['overhead_gap_ms']:.6f}",
                    f"{out['wall_ms'] / 1000.0:.6f}",
                    overrun,
                    f"{out['pred_range_km']:.9f}",
                ]
            )

    csv_path = out_dir / "per_window.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "window_idx",
                "window_center_s",
                "stage_a_ms",
                "stage_b_ms",
                "stage_c_ms",
                "wall_ms",
                "overhead_gap_ms",
                "rtf",
                "overrun",
                "pred_range_km",
            ]
        )
        w.writerows(rows_csv)

    npz_path = out_dir / "latency_raw.npz"
    np.savez(
        npz_path,
        window_idx=np.asarray(selected_indices, dtype=np.int32),
        stage_a_ms=np.asarray(a_list, dtype=np.float64),
        stage_b_ms=np.asarray(b_list, dtype=np.float64),
        stage_c_ms=np.asarray(c_list, dtype=np.float64),
        wall_ms=np.asarray(w_list, dtype=np.float64),
        pred_range_km=np.asarray(p_list, dtype=np.float64),
    )

    wa = np.asarray(w_list, dtype=np.float64)
    return {
        "n_win": len(w_list),
        "sampling_mode": sampling_mode,
        "mean_wall_ms": float(np.mean(wa)),
        "median_wall_ms": float(np.median(wa)),
        "p95_wall_ms": float(np.percentile(wa, 95)),
        "p99_wall_ms": float(np.percentile(wa, 99)),
        "max_wall_ms": float(np.max(wa)),
        "overrun_count": int(np.sum(wa >= REALTIME_DEADLINE_MS)),
        "fp32_info": ctx["fp32_info"],
        "file_sha256s": {
            "per_window.csv": sha256_file(csv_path),
            "latency_raw.npz": sha256_file(npz_path),
        },
    }


def _worker_power(req: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    bundle_dir = Path(req["bundle_dir"])
    row = req["config_row"]
    backend = req["backend"]
    out_dir = Path(req["attempt_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    sustained_s = float(req.get("sustained_s", 60.0))
    steady_skip_s = float(req.get("steady_skip_s", 15.0))
    replay_s = float(req.get("replay_s", 60.0))
    sysfs_root = Path(req.get("sysfs_root", "/sys"))

    pressure = np.load(bundle_dir / "supplementary" / "s5_pressure_3598_4306_f64.npy", mmap_mode="r")
    ctx = _load_config_runner(
        row,
        bundle_dir,
        backend,
        engine_path=req.get("engine_path"),
        engine_sha256=req.get("engine_sha256"),
    )

    # Brief warmup (5 windows) so kernels & caches are initialized before 60 s measurement
    ctx["frontend"].reset()
    for w_i in range(5):
        _ = _infer_one_window(ctx, pressure, w_i)

    # Phase 1: 60 s sustained full-load (200 ms telemetry)
    sust_ina = out_dir / "sustained_ina3221.csv"
    sust_gpu = out_dir / "sustained_gpufreq.csv"
    sust_ts = out_dir / "sustained_tegrastats.txt"
    sust_win_csv = out_dir / "sustained_windows.csv"
    rec1 = TelemetryRecorder(sust_ina, sust_gpu, sust_ts, ina_interval_s=0.2, gpu_interval_s=0.2, sysfs_root=sysfs_root)
    ctx["frontend"].reset()
    rec1.start()
    t_s0 = time.monotonic()
    steady_s0 = t_s0 + steady_skip_s
    sust_rows: list[list[Any]] = []
    steady_walls: list[float] = []
    seq = 0
    while True:
        now = time.monotonic()
        if now - t_s0 >= sustained_s and seq > 0:
            break
        k = seq % WINDOW_COUNT
        if k == 0 and ctx["frontend_kind"] == "q3_scm":
            from scripts.remote_workflow.edge_benchmark.streaming_frontends import slice_bounds_local

            s0, e0 = slice_bounds_local("q3_scm", 0)
            ctx["frontend"].prefill_15_snapshots(pressure[:, s0:e0], window_idx=0)
        wt0 = time.monotonic()
        out = _infer_one_window(ctx, pressure, k)
        wt1 = time.monotonic()
        sust_rows.append([seq, k, f"{wt0:.6f}", f"{wt1:.6f}", f"{out['wall_ms']:.6f}", f"{out['pred_range_km']:.9f}"])
        if wt1 >= steady_s0:
            steady_walls.append(out["wall_ms"])
        seq += 1
    t_s1 = time.monotonic()
    rec1.stop()

    with sust_win_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["seq_idx", "window_idx", "start_mono_s", "stop_mono_s", "wall_ms", "pred_range_km"])
        w.writerows(sust_rows)

    sust_steady_mean_ms = (
        math.fsum(steady_walls) / len(steady_walls)
        if steady_walls
        else (math.fsum(float(r[4]) for r in sust_rows) / len(sust_rows))
    )

    file_shas: dict[str, str] = {
        "sustained_windows.csv": sha256_file(sust_win_csv),
        "sustained_ina3221.csv": sha256_file(sust_ina),
        "sustained_gpufreq.csv": sha256_file(sust_gpu),
        "sustained_tegrastats.txt": sha256_file(sust_ts),
    }

    # Phase 2: Overrun fast-check (§3.4)
    fast_check_triggered = sust_steady_mean_ms >= REALTIME_DEADLINE_MS
    fast_check_mean_ms: float | None = None
    replay_skipped = False
    skip_reason: str | None = None

    if fast_check_triggered:
        fc_csv = out_dir / "fast_check_10win.csv"
        fc_rows: list[list[Any]] = []
        fc_walls: list[float] = []
        ctx["frontend"].reset()
        for k in range(10):
            if k == 0 and ctx["frontend_kind"] == "q3_scm":
                from scripts.remote_workflow.edge_benchmark.streaming_frontends import slice_bounds_local

                s0, e0 = slice_bounds_local("q3_scm", 0)
                ctx["frontend"].prefill_15_snapshots(pressure[:, s0:e0], window_idx=0)
            wt0 = time.monotonic()
            out = _infer_one_window(ctx, pressure, k)
            wt1 = time.monotonic()
            fc_walls.append(out["wall_ms"])
            fc_rows.append([k, f"{wt0:.6f}", f"{wt1:.6f}", f"{out['wall_ms']:.6f}", f"{out['pred_range_km']:.9f}"])
            sleep_s = max(0.0, 1.0 - (wt1 - wt0))
            if sleep_s > 0:
                time.sleep(sleep_s)
        with fc_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["window_idx", "start_mono_s", "stop_mono_s", "wall_ms", "pred_range_km"])
            w.writerows(fc_rows)
        file_shas["fast_check_10win.csv"] = sha256_file(fc_csv)
        fast_check_mean_ms = math.fsum(fc_walls) / len(fc_walls)
        if fast_check_mean_ms >= REALTIME_DEADLINE_MS:
            replay_skipped = True
            skip_reason = (
                f"sustained_steady_mean_ms={sust_steady_mean_ms:.3f}>=1000 and "
                f"fast_check_10win_mean_ms={fast_check_mean_ms:.3f}>=1000"
            )

    # Phase 3: 60 s 1 Hz paced replay (50 ms INA3221 + 200 ms tegrastats/GPU) unless skipped
    r_t0 = r_t1 = r_steady_s0 = None
    r_win_count = 0
    r_overruns = 0
    r_deadline_overrun = replay_skipped

    if not replay_skipped:
        rep_ina = out_dir / "replay_1hz_ina3221_50ms.csv"
        rep_gpu = out_dir / "replay_1hz_gpufreq.csv"
        rep_ts = out_dir / "replay_1hz_tegrastats.txt"
        rep_win_csv = out_dir / "replay_1hz_windows.csv"
        rec2 = TelemetryRecorder(
            rep_ina, rep_gpu, rep_ts, ina_interval_s=0.05, gpu_interval_s=0.2, sysfs_root=sysfs_root
        )
        ctx["frontend"].reset()
        rec2.start()
        r_t0 = time.monotonic()
        r_steady_s0 = r_t0 + steady_skip_s
        rep_rows: list[list[Any]] = []
        seq_r = 0
        while True:
            now = time.monotonic()
            if now - r_t0 >= replay_s and seq_r > 0:
                break
            k = seq_r % WINDOW_COUNT
            if k == 0 and ctx["frontend_kind"] == "q3_scm":
                from scripts.remote_workflow.edge_benchmark.streaming_frontends import slice_bounds_local

                s0, e0 = slice_bounds_local("q3_scm", 0)
                ctx["frontend"].prefill_15_snapshots(pressure[:, s0:e0], window_idx=0)
            wt0 = time.monotonic()
            out = _infer_one_window(ctx, pressure, k)
            wt1 = time.monotonic()
            overrun = 1 if out["wall_ms"] >= REALTIME_DEADLINE_MS else 0
            r_overruns += overrun
            rep_rows.append(
                [seq_r, k, f"{wt0:.6f}", f"{wt1:.6f}", f"{out['wall_ms']:.6f}", overrun, f"{out['pred_range_km']:.9f}"]
            )
            seq_r += 1
            sleep_s = max(0.0, 1.0 - (wt1 - wt0))
            remaining = replay_s - (time.monotonic() - r_t0)
            if sleep_s > 0 and remaining > 0:
                time.sleep(min(sleep_s, remaining))
        r_t1 = time.monotonic()
        rec2.stop()
        r_win_count = len(rep_rows)
        r_deadline_overrun = r_overruns > 0

        with rep_win_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["seq_idx", "window_idx", "start_mono_s", "stop_mono_s", "wall_ms", "overrun", "pred_range_km"])
            w.writerows(rep_rows)

        file_shas.update(
            {
                "replay_1hz_windows.csv": sha256_file(rep_win_csv),
                "replay_1hz_ina3221_50ms.csv": sha256_file(rep_ina),
                "replay_1hz_gpufreq.csv": sha256_file(rep_gpu),
                "replay_1hz_tegrastats.txt": sha256_file(rep_ts),
            }
        )

    return {
        "sustained_window_count": len(sust_rows),
        "sustained_start_mono_s": t_s0,
        "sustained_stop_mono_s": t_s1,
        "steady_start_mono_s": steady_s0,
        "steady_stop_mono_s": t_s1,
        "sustained_steady_mean_wall_ms": sust_steady_mean_ms,
        "fast_check_triggered": fast_check_triggered,
        "fast_check_10win_mean_ms": fast_check_mean_ms,
        "replay_1hz_skipped": replay_skipped,
        "replay_1hz_skip_reason": skip_reason,
        "replay_start_mono_s": r_t0,
        "replay_stop_mono_s": r_t1,
        "replay_steady_start_mono_s": r_steady_s0,
        "replay_steady_stop_mono_s": r_t1,
        "replay_window_count": r_win_count,
        "replay_overrun_count": r_overruns,
        "replay_deadline_overrun": r_deadline_overrun,
        "fp32_info": ctx["fp32_info"],
        "file_sha256s": file_shas,
    }


# ---------------------------------------------------------------------------
# High-level commands: trial, fidelity, benchmark, status, seal
# ---------------------------------------------------------------------------


def _load_bundle_context(bundle_dir: Path, results_dir: Path) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    b_manifest_path = bundle_dir / "manifests" / "bundle_manifest.json"
    if not b_manifest_path.is_file():
        b_manifest_path = bundle_dir / "bundle_manifest.json"
    if not b_manifest_path.is_file():
        raise FileNotFoundError(f"Missing bundle_manifest.json under {bundle_dir}")
    b_sha = sha256_file(b_manifest_path)
    b_manifest = json.loads(b_manifest_path.read_text(encoding="utf-8"))
    plan_csv = bundle_dir / "supplementary" / "topic11-asset-plan.csv"
    plan_rows = load_asset_plan(plan_csv)
    # Keep a copy of bundle_manifest.json in results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    res_bm = results_dir / "bundle_manifest.json"
    if not res_bm.is_file() or sha256_file(res_bm) != b_sha:
        shutil.copyfile(b_manifest_path, res_bm)
    return b_manifest, b_sha, plan_rows


def cmd_trial(args: argparse.Namespace) -> int:
    """Run §2.4 minimal closed-loop verification + fault-injection drills into trial/."""
    bundle_dir: Path = args.bundle_dir
    trial_dir: Path = args.trial_dir
    trial_dir.mkdir(parents=True, exist_ok=True)
    b_manifest, b_sha, plan_rows = _load_bundle_context(bundle_dir, trial_dir)
    row_by_cid = {r["config_id"]: r for r in plan_rows}

    # 1. Environment manifest
    env_m = collect_env_manifest(trtexec_bin=args.trtexec)
    atomic_write_json(trial_dir / "env_manifest.json", env_m)
    if not env_m["cuda"]["available"]:
        raise RuntimeError("Trial failed: CUDA not available on Jetson")
    if not env_m["ina3221"].get("found") or not env_m["ina3221_sample"]:
        raise RuntimeError("Trial failed: INA3221 sensors unreadable")

    # 2. Minimal 5-window frontend checks (including Q3 first/step/last/jump)
    import numpy as np
    from scripts.remote_workflow.edge_benchmark.streaming_frontends import (
        verify_frontend_against_h5,
        verify_q3_ring_vs_cold_1ulp,
    )

    pressure = np.load(bundle_dir / "supplementary" / "s5_pressure_3598_4306_f64.npy", mmap_mode="r")
    fe_trial = {}
    for fk, cid in (
        ("q1_scm", "cpk_Q1_full"),
        ("q3_scm", "cpk_Q3_full"),
        ("aca_author", "aca_Q3_full"),
        ("ld_native", "ld_Q3_full"),
        ("mtcl_native", "mtcl_ft_Q3_full"),
    ):
        fe_trial[fk] = verify_frontend_against_h5(fk, pressure, bundle_dir / row_by_cid[cid]["test_h5_relpath"], num_windows=5)
        if fe_trial[fk]["status"] != "PASS":
            raise RuntimeError(f"Trial frontend {fk} FAILED: {fe_trial[fk]}")
    q3_ulp = verify_q3_ring_vs_cold_1ulp(pressure, num_windows=5)
    if q3_ulp["status"] != "PASS":
        raise RuntimeError(f"Trial Q3 ULP check FAILED: {q3_ulp}")

    # 3. Minimal closed-loop isolated subprocess inference across all model classes
    # CPK-Net (native & static), CPK-Base (static), LD (discrete), GRNN, Bartlett + 1 TRT build
    inf_checks: dict[str, Any] = {}
    for cid, backend, hide_gpu in (
        ("cpk_Q3_sparse", "cpu1", True),
        ("cpk_Q3_sparse", "gpu_native", False),
        ("cpk_Q3_sparse", "gpu_static", False),
        ("base_Q3_sparse", "gpu_static", False),
        ("ld_Q3_full", "gpu_native", False),
        ("grnn_Q3_sparse", "gpu_native", False),
        ("bartlett_Q1_fixed", "gpu_native", False),
    ):
        r = row_by_cid[cid]
        res = _run_isolated_worker(
            "_worker-fidelity",
            {
                "bundle_dir": str(bundle_dir),
                "config_row": r,
                "backend": backend,
                "num_windows": 5,
                "pred_csv_out": str(trial_dir / "preds" / f"{cid}__{backend}.csv"),
                "score_npy_out": str(trial_dir / "scores" / f"{cid}__{backend}.npy") if r["discrete"] else None,
                "ref_pred_csv": str(bundle_dir / r["prediction_relpath"]),
                "ref_score_npy": None,
            },
            cpu_threads=1 if backend == "cpu1" else None,
            hide_gpu=hide_gpu,
        )
        inf_checks[f"{cid}__{backend}"] = {
            "all_finite": res["all_finite"],
            "abs_delta_mae_m": res["abs_delta_mae_m"],
            "max_abs_diff_m": res["max_abs_diff_m"],
        }
        if not res["all_finite"]:
            raise RuntimeError(f"Trial inference nonfinite for {cid}/{backend}")

    # Minimal TRT build + load + scalar return check on cpk_Q3_sparse
    trt_build = _run_isolated_worker(
        "_worker-trt-build",
        {
            "bundle_dir": str(bundle_dir),
            "engines_dir": str(trial_dir / "engines"),
            "builds_root": str(trial_dir / "trt_builds"),
            "config_row": row_by_cid["cpk_Q3_sparse"],
            "trtexec_bin": args.trtexec,
        },
    )
    if trt_build["fp32_build"]["status"] != "BUILT":
        raise RuntimeError(f"Trial TRT FP32 build FAILED: {trt_build['fp32_build']}")
    trt_eval = _run_isolated_worker(
        "_worker-fidelity",
        {
            "bundle_dir": str(bundle_dir),
            "config_row": row_by_cid["cpk_Q3_sparse"],
            "backend": "trt_fp32",
            "num_windows": 5,
            "pred_csv_out": str(trial_dir / "preds" / "cpk_Q3_sparse__trt_fp32.csv"),
            "score_npy_out": None,
            "ref_pred_csv": str(bundle_dir / row_by_cid["cpk_Q3_sparse"]["prediction_relpath"]),
            "ref_score_npy": None,
            "engine_path": trt_build["fp32_build"]["engine_path"],
            "engine_sha256": trt_build["fp32_build"]["engine_sha256"],
        },
    )
    if not trt_eval["all_finite"]:
        raise RuntimeError(f"Trial TRT inference FAILED: {trt_eval}")

    # 4. Fault-injection drills (§2.4 #3) inside trial/fault_drills/
    drills: dict[str, Any] = {}
    drill_root = trial_dir / "fault_drills"
    if drill_root.exists():
        shutil.rmtree(drill_root)
    drill_root.mkdir(parents=True)

    # Drill A: Wrong power mode rejected (mock sysfs with wrong CPU max freq)
    mock_sys = drill_root / "mock_sys"
    (mock_sys / "devices/system/cpu").mkdir(parents=True)
    (mock_sys / "devices/system/cpu/online").write_text("0-3\n", encoding="utf-8")
    for c in range(4):
        d = mock_sys / f"devices/system/cpu/cpu{c}/cpufreq"
        d.mkdir(parents=True)
        (d / "scaling_max_freq").write_text("1190400\n", encoding="utf-8")  # 10W freq while checking 15W!
        (d / "scaling_governor").write_text("schedutil\n", encoding="utf-8")
    (mock_sys / "class/devfreq/17000000.gpu").mkdir(parents=True)
    (mock_sys / "class/devfreq/17000000.gpu/max_freq").write_text("612000000\n", encoding="utf-8")
    (mock_sys / "class/devfreq/17000000.gpu/governor").write_text("nvhost_podgov\n", encoding="utf-8")
    wrong_chk = verify_power_mode_contract(
        "15W",
        sysfs_root=mock_sys,
        nvpmodel_query_output="NV Power Mode: 15W\n2\n",
    )
    assert wrong_chk["status"] == "FAIL" and len(wrong_chk["failures"]) >= 1
    drills["wrong_power_mode_rejected"] = {"status": "PASS", "detected_failures": wrong_chk["failures"]}

    # Drill B: Active writer lock blocks duplicate launch
    lock_file = drill_root / ".runner.lock"
    with SingleWriterLock(lock_file, {"batch_id": "drill"}):
        blocked = False
        try:
            SingleWriterLock(lock_file, {"batch_id": "drill_dup"}).acquire()
        except RuntimeError:
            blocked = True
        assert blocked, "Duplicate writer lock was not rejected!"
    drills["duplicate_lock_rejected"] = {"status": "PASS"}

    # Drill C: Corrupted digest & missing raw file detected by verify_marker_valid
    m_dir = drill_root / "mode_sim"
    att_dir = m_dir / "records/latency/1_cpu1_cpk_Q3_sparse/attempt_1"
    att_dir.mkdir(parents=True)
    raw_csv = att_dir / "per_window.csv"
    raw_csv.write_text("window_idx,wall_ms\n0,5.0\n", encoding="utf-8")
    meta_p = att_dir / "meta.json"
    atomic_write_json(
        meta_p,
        {
            "status": "PASS",
            "valid": True,
            "bundle_manifest_sha256": b_sha,
            "file_sha256s": {"per_window.csv": sha256_file(raw_csv)},
        },
    )
    sim_task = {"power_mode": "15W", "round": 1, "kind": "latency", "backend": "cpu1", "config_id": "cpk_Q3_sparse"}
    mk_p = m_dir / "markers" / marker_filename("latency", 1, "cpu1", "cpk_Q3_sparse")
    atomic_write_json(
        mk_p,
        {
            "status": "COMPLETE",
            "key": ["15W", 1, "latency", "cpu1", "cpk_Q3_sparse"],
            "attempt_relpath": "records/latency/1_cpu1_cpk_Q3_sparse/attempt_1",
            "meta_sha256": sha256_file(meta_p),
        },
    )
    ok_before, _ = verify_marker_valid(m_dir, sim_task, expected_bundle_sha=b_sha)
    assert ok_before
    # Corrupt raw file
    raw_csv.write_text("CORRUPTED\n", encoding="utf-8")
    ok_after, reason = verify_marker_valid(m_dir, sim_task, expected_bundle_sha=b_sha)
    assert not ok_after and "raw_file_sha_mismatch" in reason
    drills["corrupt_digest_detected_on_resume"] = {"status": "PASS", "reason": reason}

    # Drill D: Cooldown timeout detection (mock thermal zone stuck at 85 C vs idle 40 C)
    (mock_sys / "class/thermal/thermal_zone0").mkdir(parents=True)
    (mock_sys / "class/thermal/thermal_zone0/type").write_text("tj-thermal\n", encoding="utf-8")
    (mock_sys / "class/thermal/thermal_zone0/temp").write_text("85000\n", encoding="utf-8")
    cd_res = run_cooldown(
        drill_root / "cooldown_timeout.csv",
        idle_tj_mean_c=40.0,
        min_s=0.5,
        max_s=1.2,
        margin_c=3.0,
        sysfs_root=mock_sys,
    )
    assert cd_res["cooldown_passed"] is False
    drills["cooldown_timeout_halted"] = {"status": "PASS", "observed_tj_c": cd_res["cooldown_end_tj_c"]}

    report = {
        "schema": BATCH_SCHEMA_VERSION,
        "utc": utc_now_iso(),
        "status": "PASS",
        "bundle_manifest_sha256": b_sha,
        "frontend_trial": fe_trial,
        "q3_1ulp": q3_ulp,
        "inference_checks": inf_checks,
        "trt_trial": {
            "wrapper_equiv": trt_build["wrapper_equiv"],
            "fp32_build_status": trt_build["fp32_build"]["status"],
            "trt_eval": trt_eval,
        },
        "fault_drills": drills,
    }
    atomic_write_json(trial_dir / "trial_report.json", report)
    print(json.dumps({"status": "PASS", "trial_report": str(trial_dir / "trial_report.json")}, indent=2))
    return 0


def cmd_fidelity(args: argparse.Namespace) -> int:
    """Run §2.5 complete 700-window fidelity verification across all 30 assets (116 formal paths)."""
    bundle_dir: Path = args.bundle_dir
    results_dir: Path = args.results_dir
    engines_dir: Path = args.engines_dir
    resume = bool(args.resume)
    trtexec_bin: str = args.trtexec

    b_manifest, b_sha, plan_rows = _load_bundle_context(bundle_dir, results_dir)
    fid_dir = results_dir / "fidelity"
    rec_dir = fid_dir / "records"
    probe_dir = fid_dir / "probes"
    pred_dir = fid_dir / "predictions"
    score_dir = fid_dir / "scores"
    builds_dir = fid_dir / "trt_builds"
    static_dir = results_dir / "static_resources"
    for d in (fid_dir, rec_dir, probe_dir, pred_dir, score_dir, builds_dir, static_dir):
        d.mkdir(parents=True, exist_ok=True)

    hb_path = results_dir / "heartbeat_fidelity.json"
    with SingleWriterLock(results_dir / ".runner.lock", {"step": "fidelity", "batch_id": b_manifest.get("batch_id")}):
        env_m = collect_env_manifest(trtexec_bin=trtexec_bin)
        atomic_write_json(results_dir / "env_manifest.json", env_m)

        # Step 1 & 2: All 5 frontends x 700 windows + Q3 1-ULP check
        fe_out_path = fid_dir / "frontend_checks.json"
        fe_data: dict[str, Any] | None = None
        if resume and fe_out_path.is_file():
            cand_fe = json.loads(fe_out_path.read_text(encoding="utf-8"))
            if cand_fe.get("status") == "PASS" and cand_fe.get("bundle_manifest_sha256") == b_sha:
                fe_data = cand_fe
        if fe_data is None:
            import numpy as np
            from scripts.remote_workflow.edge_benchmark.streaming_frontends import (
                verify_frontend_against_h5,
                verify_q3_ring_vs_cold_1ulp,
            )

            write_heartbeat(hb_path, {"phase": "frontend_checks", "completed": 0, "total": 5})
            pressure = np.load(bundle_dir / "supplementary" / "s5_pressure_3598_4306_f64.npy", mmap_mode="r")
            row_by_cid = {r["config_id"]: r for r in plan_rows}
            checks = {}
            for idx, (fk, cid) in enumerate(
                (
                    ("q1_scm", "cpk_Q1_full"),
                    ("q3_scm", "cpk_Q3_full"),
                    ("aca_author", "aca_Q3_full"),
                    ("ld_native", "ld_Q3_full"),
                    ("mtcl_native", "mtcl_ft_Q3_full"),
                ),
                1,
            ):
                checks[fk] = verify_frontend_against_h5(fk, pressure, bundle_dir / row_by_cid[cid]["test_h5_relpath"])
                write_heartbeat(hb_path, {"phase": "frontend_checks", "current": fk, "completed": idx, "total": 5})
            q3_ulp = verify_q3_ring_vs_cold_1ulp(pressure, num_windows=50)
            fe_data = {
                "bundle_manifest_sha256": b_sha,
                "frontends": checks,
                "q3_ring_1ulp": q3_ulp,
                "status": "PASS"
                if all(v["status"] == "PASS" for v in checks.values()) and q3_ulp["status"] == "PASS"
                else "FAIL",
            }
            atomic_write_json(fe_out_path, fe_data)
        if fe_data["status"] != "PASS":
            raise RuntimeError(f"Frontend fidelity FAILED: {fe_data}")

        # Step 3: Static resources for all 30 assets
        static_rows: list[dict[str, Any]] = []
        for idx, row in enumerate(plan_rows, 1):
            cid = row["config_id"]
            sp = static_dir / f"{cid}.json"
            if resume and sp.is_file():
                srec = json.loads(sp.read_text(encoding="utf-8"))
            else:
                write_heartbeat(hb_path, {"phase": "static_resources", "config_id": cid, "completed": idx - 1, "total": 30})
                srec = _run_isolated_worker(
                    "_worker-static-resource", {"bundle_dir": str(bundle_dir), "config_row": row}
                )
                atomic_write_json(sp, srec)
            static_rows.append(srec)
        atomic_write_json(static_dir / "static_footprint_raw.json", {"bundle_manifest_sha256": b_sha, "assets": static_rows})

        # Step 4 & 5: PyTorch FP32 (30 cpu + 30 gpu_native + 8 gpu_static) + TRT (24 fp32 + 24 accel) = 116 formal
        ieee_refs_by_cid: dict[str, dict[str, Any]] = {
            str(item["config_id"]): item
            for item in b_manifest.get("haiqin_ieee_fp32_references", [])
            if isinstance(item, dict) and item.get("config_id")
        }
        formal_records: list[dict[str, Any]] = []
        probe_records: list[dict[str, Any]] = []
        selected_trt_engines: dict[str, dict[str, Any]] = {}
        completed_formal = 0

        def _refresh_verified_fp32_record(
            rec_obj: dict[str, Any],
            pcsv_path: Path,
            ref_ieee_p: Path | None,
            *,
            discrete_flag: bool,
            tf32_gap_flag: bool,
        ) -> dict[str, Any]:
            _, _, p_km, t_km = _read_hist_csv(pcsv_path)
            score_ok_flag = True
            if discrete_flag:
                msd = rec_obj.get("max_score_abs_diff")
                score_ok_flag = msd is not None and float(msd) <= FIDELITY_THRESHOLDS["fp32_discrete_score_max_abs"]
            eval_dual = _evaluate_ieee_dual_ref(
                p_km,
                t_km,
                ref_ieee_p,
                num_windows=WINDOW_COUNT,
                discrete=discrete_flag,
                score_ok=score_ok_flag,
                historical_tf32_provenance_gap=tf32_gap_flag,
                hist_passed=(rec_obj.get("status_vs_historical_csv") or rec_obj.get("status")) == "PASS",
                hist_fail_reason=rec_obj.get("fail_reason"),
            )
            rec_obj.update(eval_dual)
            rec_obj["bundle_manifest_sha256"] = b_sha
            return rec_obj

        for row in plan_rows:
            cid = row["config_id"]
            ref_hist = bundle_dir / row["prediction_relpath"]
            ref_score = (
                bundle_dir / "supplementary" / "discrete_refs" / f"{cid}_scores.npy"
                if row["discrete"]
                else None
            )
            ieee_meta = ieee_refs_by_cid.get(cid)
            ref_ieee_csv: Path | None = (
                (bundle_dir / str(ieee_meta["csv_relpath"]))
                if (ieee_meta and ieee_meta.get("csv_relpath"))
                else None
            )
            tf32_repro = ieee_meta.get("tf32_repro_check") if isinstance(ieee_meta, dict) else None
            hist_tf32_gap = bool(
                isinstance(ieee_meta, dict)
                and ieee_meta.get("historical_tf32_provenance_gap") is True
                and isinstance(tf32_repro, dict)
                and tf32_repro.get("verified_tf32_origin") is True
            )

            # 4a. cpu_fp32, gpu_native_fp32, optional gpu_static_fp32
            pt_backends = [("cpu_fp32", True, 4), ("gpu_native_fp32", False, None)]
            if row["static_gpu"]:
                pt_backends.append(("gpu_static_fp32", False, None))

            for backend, hide_gpu, threads in pt_backends:
                rpath = rec_dir / f"{cid}__{backend}.json"
                pcsv = pred_dir / f"{cid}__{backend}.csv"
                snpy = (score_dir / f"{cid}__{backend}.npy") if row["discrete"] else None
                if resume and rpath.is_file() and pcsv.is_file():
                    rec = json.loads(rpath.read_text(encoding="utf-8"))
                    snpy_ok = (not row["discrete"]) or (
                        snpy is not None and snpy.is_file() and sha256_file(snpy) == rec.get("score_npy_sha256")
                    )
                    if rec.get("status") == "PASS" and sha256_file(pcsv) == rec.get("pred_csv_sha256") and snpy_ok:
                        if rec.get("bundle_manifest_sha256") != b_sha or "gate_basis" not in rec:
                            rec = _refresh_verified_fp32_record(
                                rec, pcsv, ref_ieee_csv, discrete_flag=bool(row["discrete"]), tf32_gap_flag=hist_tf32_gap
                            )
                            atomic_write_json(rpath, rec)
                        formal_records.append(rec)
                        completed_formal += 1
                        continue
                write_heartbeat(
                    hb_path,
                    {"phase": "fidelity_pytorch", "config_id": cid, "backend": backend, "completed_formal": completed_formal, "total_formal": 116},
                )
                rec = _run_isolated_worker(
                    "_worker-fidelity",
                    {
                        "bundle_dir": str(bundle_dir),
                        "config_row": row,
                        "backend": backend,
                        "num_windows": WINDOW_COUNT,
                        "pred_csv_out": str(pcsv),
                        "score_npy_out": str(snpy) if snpy else None,
                        "ref_pred_csv": str(ref_hist),
                        "ref_score_npy": str(ref_score) if ref_score else None,
                        "ref_ieee_pred_csv": str(ref_ieee_csv) if ref_ieee_csv else None,
                        "historical_tf32_provenance_gap": hist_tf32_gap,
                        "is_trt_accel": False,
                    },
                    cpu_threads=threads,
                    hide_gpu=hide_gpu,
                    timeout_s=1800,
                )
                rec.update(
                    {
                        "bundle_manifest_sha256": b_sha,
                        "is_formal": True,
                        "precision_actual": "fp32_no_tf32",
                        "ref_source": "haiqin_historical_csv",
                    }
                )
                atomic_write_json(rpath, rec)
                formal_records.append(rec)
                completed_formal += 1

            # 4b. TensorRT FP32 + FP16 probe + targeted FP32 fallback (24 neural configs)
            if not row["trt"]:
                continue

            trt_fp32_rpath = rec_dir / f"{cid}__trt_fp32.json"
            trt_accel_rpath = rec_dir / f"{cid}__trt_accel.json"
            probe_rpath = probe_dir / f"{cid}__trt_fp16_probe.json"
            gpu_ref_csv = pred_dir / f"{cid}__gpu_native_fp32.csv"
            pcsv32_chk = pred_dir / f"{cid}__trt_fp32.csv"
            pcsv_acc_chk = pred_dir / f"{cid}__trt_accel.csv"

            # Check if both trt_fp32 and trt_accel already passed under resume
            if resume and trt_fp32_rpath.is_file() and trt_accel_rpath.is_file() and probe_rpath.is_file():
                r32 = json.loads(trt_fp32_rpath.read_text(encoding="utf-8"))
                racc = json.loads(trt_accel_rpath.read_text(encoding="utf-8"))
                rprb = json.loads(probe_rpath.read_text(encoding="utf-8"))
                eng32_ok = bool(r32.get("engine_path")) and Path(r32["engine_path"]).is_file() and sha256_file(Path(r32["engine_path"])) == r32.get("engine_sha256")
                eng_acc_ok = bool(racc.get("engine_path")) and Path(racc["engine_path"]).is_file() and sha256_file(Path(racc["engine_path"])) == racc.get("engine_sha256")
                csv32_ok = pcsv32_chk.is_file() and sha256_file(pcsv32_chk) == r32.get("pred_csv_sha256")
                csv_acc_ok = pcsv_acc_chk.is_file() and sha256_file(pcsv_acc_chk) == racc.get("pred_csv_sha256")
                if r32.get("status") == "PASS" and racc.get("status") == "PASS" and eng32_ok and eng_acc_ok and csv32_ok and csv_acc_ok:
                    if r32.get("bundle_manifest_sha256") != b_sha or "gate_basis" not in r32:
                        r32 = _refresh_verified_fp32_record(
                            r32, pcsv32_chk, ref_ieee_csv, discrete_flag=bool(row["discrete"]), tf32_gap_flag=hist_tf32_gap
                        )
                        atomic_write_json(trt_fp32_rpath, r32)
                    if racc.get("bundle_manifest_sha256") != b_sha or "gate_basis" not in racc:
                        racc["bundle_manifest_sha256"] = b_sha
                        racc.setdefault("gate_basis", "jetson_gpu_native_fp32")
                        atomic_write_json(trt_accel_rpath, racc)
                    if rprb.get("bundle_manifest_sha256") != b_sha:
                        rprb["bundle_manifest_sha256"] = b_sha
                        atomic_write_json(probe_rpath, rprb)
                    formal_records.extend([r32, racc])
                    probe_records.append(rprb)
                    selected_trt_engines[cid] = {
                        "trt_fp32": {"engine_path": r32["engine_path"], "engine_sha256": r32["engine_sha256"], "engine_size_bytes": r32["engine_size_bytes"]},
                        "trt_accel": {
                            "engine_path": racc["engine_path"],
                            "engine_sha256": racc["engine_sha256"],
                            "engine_size_bytes": racc["engine_size_bytes"],
                            "precision_actual": racc["precision_actual"],
                            "protected_fp32_layers": racc.get("protected_fp32_layers", []),
                        },
                    }
                    completed_formal += 2
                    continue

            write_heartbeat(
                hb_path,
                {"phase": "fidelity_trt_build", "config_id": cid, "completed_formal": completed_formal, "total_formal": 116},
            )
            build_info = _run_isolated_worker(
                "_worker-trt-build",
                {
                    "bundle_dir": str(bundle_dir),
                    "engines_dir": str(engines_dir),
                    "builds_root": str(builds_dir),
                    "config_row": row,
                    "trtexec_bin": trtexec_bin,
                    "reuse_existing": resume,
                },
                timeout_s=1800,
            )

            # Evaluate TRT FP32
            fp32_b = build_info["fp32_build"]
            pcsv32 = pred_dir / f"{cid}__trt_fp32.csv"
            snpy32 = (score_dir / f"{cid}__trt_fp32.npy") if row["discrete"] else None
            if fp32_b["status"] != "BUILT":
                r32 = {
                    "config_id": cid,
                    "backend": "trt_fp32",
                    "status": "FAIL",
                    "fail_reason": f"trt_fp32_build_failed_rc={fp32_b['exit_code']}",
                    "is_formal": True,
                    "precision_actual": "fp32_no_tf32",
                    "bundle_manifest_sha256": b_sha,
                }
            else:
                r32 = _run_isolated_worker(
                    "_worker-fidelity",
                    {
                        "bundle_dir": str(bundle_dir),
                        "config_row": row,
                        "backend": "trt_fp32",
                        "num_windows": WINDOW_COUNT,
                        "pred_csv_out": str(pcsv32),
                        "score_npy_out": str(snpy32) if snpy32 else None,
                        "ref_pred_csv": str(ref_hist),
                        "ref_score_npy": str(ref_score) if ref_score else None,
                        "ref_ieee_pred_csv": str(ref_ieee_csv) if ref_ieee_csv else None,
                        "historical_tf32_provenance_gap": hist_tf32_gap,
                        "engine_path": fp32_b["engine_path"],
                        "engine_sha256": fp32_b["engine_sha256"],
                        "is_trt_accel": False,
                    },
                    timeout_s=1200,
                )
                r32.update(
                    {
                        "bundle_manifest_sha256": b_sha,
                        "is_formal": True,
                        "precision_actual": "fp32_no_tf32",
                        "ref_source": "haiqin_historical_csv",
                        "engine_path": fp32_b["engine_path"],
                        "engine_sha256": fp32_b["engine_sha256"],
                        "engine_size_bytes": fp32_b["engine_size_bytes"],
                        "build_time_s": fp32_b["build_time_s"],
                        "layer_summary": fp32_b.get("layer_summary"),
                        "wrapper_equiv": build_info["wrapper_equiv"],
                        "onnx_sha256": build_info["onnx_info"]["onnx_sha256"],
                    }
                )
            atomic_write_json(trt_fp32_rpath, r32)
            formal_records.append(r32)
            completed_formal += 1

            # Evaluate TRT FP16 probe against Jetson PyTorch GPU FP32
            fp16_b = build_info["fp16_probe_build"]
            pcsv_prb = pred_dir / f"{cid}__trt_fp16_probe.csv"
            snpy_prb = (score_dir / f"{cid}__trt_fp16_probe.npy") if row["discrete"] else None
            if fp16_b["status"] != "BUILT":
                rprb = {
                    "config_id": cid,
                    "backend": "trt_fp16_probe",
                    "status": "FAIL",
                    "fail_reason": f"trt_fp16_build_failed_rc={fp16_b['exit_code']}",
                    "is_formal": False,
                    "precision_actual": "fp16",
                    "bundle_manifest_sha256": b_sha,
                }
            else:
                rprb = _run_isolated_worker(
                    "_worker-fidelity",
                    {
                        "bundle_dir": str(bundle_dir),
                        "config_row": row,
                        "backend": "trt_fp16_probe",
                        "num_windows": WINDOW_COUNT,
                        "pred_csv_out": str(pcsv_prb),
                        "score_npy_out": str(snpy_prb) if snpy_prb else None,
                        "ref_pred_csv": str(gpu_ref_csv),
                        "ref_score_npy": str(score_dir / f"{cid}__gpu_native_fp32.npy") if row["discrete"] else None,
                        "engine_path": fp16_b["engine_path"],
                        "engine_sha256": fp16_b["engine_sha256"],
                        "is_trt_accel": True,
                    },
                    timeout_s=1200,
                )
                rprb.update(
                    {
                        "bundle_manifest_sha256": b_sha,
                        "is_formal": False,
                        "precision_actual": "fp16",
                        "ref_source": "jetson_gpu_native_fp32",
                        "engine_path": fp16_b["engine_path"],
                        "engine_sha256": fp16_b["engine_sha256"],
                        "engine_size_bytes": fp16_b["engine_size_bytes"],
                        "build_time_s": fp16_b["build_time_s"],
                        "layer_summary": fp16_b.get("layer_summary"),
                    }
                )
            atomic_write_json(probe_rpath, rprb)
            probe_records.append(rprb)

            # Decide trt_accel: if FP16 probe passed, promote directly; else build FP32-protected mixed engine!
            pcsv_acc = pred_dir / f"{cid}__trt_accel.csv"
            snpy_acc = (score_dir / f"{cid}__trt_accel.npy") if row["discrete"] else None
            if rprb["status"] == "PASS":
                shutil.copyfile(pcsv_prb, pcsv_acc)
                if snpy_prb and snpy_prb.is_file() and snpy_acc:
                    shutil.copyfile(snpy_prb, snpy_acc)
                racc = {
                    **rprb,
                    "backend": "trt_accel",
                    "is_formal": True,
                    "fallback_used": False,
                    "protected_fp32_layers": [],
                }
            else:
                from scripts.remote_workflow.edge_benchmark.export_wrappers import build_trt_engine

                racc = None
                for lvl, layers in (
                    (1, build_info["sensitive_layers_l1"]),
                    (2, build_info["sensitive_layers_l2"]),
                    (3, build_info["sensitive_layers_l3"]),
                ):
                    if not layers:
                        continue
                    mix_eng = engines_dir / "trt" / f"{cid}__fp16_mixed_l{lvl}.engine"
                    mix_b = build_trt_engine(
                        build_info["onnx_info"]["onnx_path"],
                        mix_eng,
                        builds_dir / f"{cid}__fp16_mixed_l{lvl}",
                        mode="fp16_mixed",
                        fp32_layer_names=layers,
                        trtexec_bin=trtexec_bin,
                        reuse_existing=resume,
                    )
                    if mix_b["status"] != "BUILT":
                        continue
                    cand = _run_isolated_worker(
                        "_worker-fidelity",
                        {
                            "bundle_dir": str(bundle_dir),
                            "config_row": row,
                            "backend": "trt_accel",
                            "num_windows": WINDOW_COUNT,
                            "pred_csv_out": str(pcsv_acc),
                            "score_npy_out": str(snpy_acc) if snpy_acc else None,
                            "ref_pred_csv": str(gpu_ref_csv),
                            "ref_score_npy": str(score_dir / f"{cid}__gpu_native_fp32.npy") if row["discrete"] else None,
                            "engine_path": mix_b["engine_path"],
                            "engine_sha256": mix_b["engine_sha256"],
                            "is_trt_accel": True,
                        },
                        timeout_s=1200,
                    )
                    cand.update(
                        {
                            "bundle_manifest_sha256": b_sha,
                            "backend": "trt_accel",
                            "is_formal": True,
                            "precision_actual": "fp16_mixed_fp32",
                            "fallback_used": True,
                            "fallback_level": lvl,
                            "protected_fp32_layers": layers,
                            "ref_source": "jetson_gpu_native_fp32",
                            "engine_path": mix_b["engine_path"],
                            "engine_sha256": mix_b["engine_sha256"],
                            "engine_size_bytes": mix_b["engine_size_bytes"],
                            "build_time_s": mix_b["build_time_s"],
                            "layer_summary": mix_b.get("layer_summary"),
                        }
                    )
                    racc = cand
                    if cand["status"] == "PASS":
                        break
                if racc is None:
                    racc = {
                        "config_id": cid,
                        "backend": "trt_accel",
                        "status": "FAIL",
                        "fail_reason": "fp16_probe_and_mixed_fallback_failed",
                        "is_formal": True,
                        "precision_actual": "fp16_mixed_fp32",
                        "fallback_used": True,
                        "bundle_manifest_sha256": b_sha,
                    }

            atomic_write_json(trt_accel_rpath, racc)
            formal_records.append(racc)
            completed_formal += 1
            if r32["status"] == "PASS" and racc["status"] == "PASS":
                selected_trt_engines[cid] = {
                    "trt_fp32": {
                        "engine_path": r32["engine_path"],
                        "engine_sha256": r32["engine_sha256"],
                        "engine_size_bytes": r32["engine_size_bytes"],
                    },
                    "trt_accel": {
                        "engine_path": racc["engine_path"],
                        "engine_sha256": racc["engine_sha256"],
                        "engine_size_bytes": racc["engine_size_bytes"],
                        "precision_actual": racc["precision_actual"],
                        "protected_fp32_layers": racc.get("protected_fp32_layers", []),
                    },
                }

        passed_cnt = sum(1 for r in formal_records if r["status"] == "PASS")
        passed_hist_cnt = sum(
            1
            for r in formal_records
            if r["status"] == "PASS" and r.get("gate_basis") != "haiqin_ieee_fp32_dual_ref"
        )
        passed_dual_cnt = sum(
            1
            for r in formal_records
            if r["status"] == "PASS" and r.get("gate_basis") == "haiqin_ieee_fp32_dual_ref"
        )
        tf32_gap_cids = sorted(
            {
                r["config_id"]
                for r in formal_records
                if r.get("gate_basis") == "haiqin_ieee_fp32_dual_ref"
            }
        )
        failed_list = [
            {"config_id": r["config_id"], "backend": r["backend"], "fail_reason": r.get("fail_reason")}
            for r in formal_records
            if r["status"] != "PASS"
        ]
        all_pass = len(formal_records) == 116 and passed_cnt == 116 and fe_data["status"] == "PASS"
        index = {
            "schema": BATCH_SCHEMA_VERSION,
            "utc": utc_now_iso(),
            "bundle_manifest_sha256": b_sha,
            "status": "PASS" if all_pass else ("PARTIAL" if passed_cnt > 0 else "FAIL"),
            "formal_total": len(formal_records),
            "formal_passed": passed_cnt,
            "formal_passed_vs_historical_csv": passed_hist_cnt,
            "formal_passed_via_haiqin_ieee_dual_ref": passed_dual_cnt,
            "historical_tf32_provenance_gap_configs": tf32_gap_cids,
            "probe_total": len(probe_records),
            "failed_formal": failed_list,
            "selected_trt_engines": selected_trt_engines,
        }
        atomic_write_json(fid_dir / "fidelity_index.json", index)
        write_heartbeat(hb_path, {"phase": "fidelity_done", "status": index["status"], "formal_passed": passed_cnt, "formal_total": 116})
        print(json.dumps({"status": index["status"], "formal_passed": passed_cnt, "formal_total": len(formal_records), "failed": failed_list}, indent=2))
        return 0 if all_pass else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    """Run single-mode (15W or 10W) 3-round latency + power suite with --resume & cooldown."""
    import numpy as np

    mode: str = args.mode
    bundle_dir: Path = args.bundle_dir
    results_dir: Path = args.results_dir
    resume = bool(args.resume)
    only_kind: str | None = args.only_kind
    rounds = tuple(int(r) for r in args.rounds) if args.rounds else ROUNDS

    b_manifest, b_sha, plan_rows = _load_bundle_context(bundle_dir, results_dir)
    row_by_cid = {r["config_id"]: r for r in plan_rows}

    # Verify fidelity PASSED before allowing any formal benchmark
    fid_index_path = results_dir / "fidelity" / "fidelity_index.json"
    if not fid_index_path.is_file():
        raise RuntimeError(f"Cannot run formal benchmark before fidelity PASS: missing {fid_index_path}")
    fid_index = json.loads(fid_index_path.read_text(encoding="utf-8"))
    if fid_index.get("status") != "PASS" or fid_index.get("bundle_manifest_sha256") != b_sha:
        raise RuntimeError(f"Fidelity gate not PASS or bundle SHA mismatch: {fid_index.get('status')}")
    selected_trt = fid_index["selected_trt_engines"]

    mode_dir = results_dir / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    hb_path = mode_dir / "heartbeat.json"

    with SingleWriterLock(results_dir / ".runner.lock", {"step": f"benchmark_{mode}", "mode": mode, "batch_id": b_manifest.get("batch_id")}):
        # 1. Hard-check actual power mode (read-only)
        mode_chk = verify_power_mode_contract(mode)
        atomic_write_json(mode_dir / "mode_check.json", mode_chk)
        if mode_chk["status"] != "PASS":
            print(json.dumps(mode_chk, indent=2))
            raise RuntimeError(f"Power mode hard-check FAILED for {mode}: {mode_chk['failures']}")

        env_snap = collect_env_manifest(trtexec_bin=args.trtexec)
        env_fname = (
            f"env_resume_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
            if (mode_dir / "env_manifest.json").is_file()
            else "env_manifest.json"
        )
        atomic_write_json(mode_dir / env_fname, env_snap)

        # 2. Freeze/verify deterministic mode plan
        plan_path = mode_dir / "plan.json"
        plan = build_mode_plan(plan_rows, mode, rounds=ROUNDS)
        if plan_path.is_file():
            old_plan = json.loads(plan_path.read_text(encoding="utf-8"))
            if old_plan.get("tasks") != plan["tasks"]:
                raise RuntimeError("Existing mode plan.json disagrees with deterministic canonical plan!")
        else:
            atomic_write_json(plan_path, plan)

        # 3. Capture fresh idle baseline for this mode/session (60 s settle + 30 s sample)
        write_heartbeat(hb_path, {"phase": "idle_baseline", "mode": mode})
        baseline = capture_idle_baseline(mode_dir, mode, settle_s=args.settle_s, sample_s=args.baseline_s)
        baseline_id = baseline["baseline_id"]
        idle_tj_mean = float(baseline["tj_c_mean"])

        # 4. Fixed slow-sampling probe (once per power mode before round 1 latency, §3.4)
        slow_probe_path = mode_dir / "slow_probe.json"
        if slow_probe_path.is_file():
            slow_probe = json.loads(slow_probe_path.read_text(encoding="utf-8"))
        else:
            write_heartbeat(hb_path, {"phase": "slow_probe", "mode": mode})
            probe_results: dict[str, Any] = {}
            equidistant_100_indices = [int(round(v)) for v in np.linspace(0, WINDOW_COUNT - 1, 100)]
            assert len(set(equidistant_100_indices)) == 100
            for r in plan_rows:
                if not r["latency"] or r["method"] == "CPK-Net":
                    continue
                cid = r["config_id"]
                p_tmp = mode_dir / "slow_probe_tmp" / cid
                p_res = _run_isolated_worker(
                    "_worker-latency",
                    {
                        "bundle_dir": str(bundle_dir),
                        "config_row": r,
                        "backend": "cpu1",
                        "attempt_dir": str(p_tmp),
                        "sampling_mode": "probe_10",
                        "warmup_n": 2,
                        "window_indices": list(range(10)),
                    },
                    cpu_threads=1,
                    hide_gpu=True,
                    timeout_s=1800,
                )
                use_slow = float(p_res["mean_wall_ms"]) > SLOW_PROBE_THRESHOLD_MS
                probe_results[cid] = {
                    "probe_10win_mean_ms": p_res["mean_wall_ms"],
                    "threshold_ms": SLOW_PROBE_THRESHOLD_MS,
                    "use_equidistant_100": use_slow,
                    "reason": (
                        f"cpu1_10win_mean={p_res['mean_wall_ms']:.3f}ms > 100.0ms"
                        if use_slow
                        else f"cpu1_10win_mean={p_res['mean_wall_ms']:.3f}ms <= 100.0ms (full 700)"
                    ),
                }
            shutil.rmtree(mode_dir / "slow_probe_tmp", ignore_errors=True)
            slow_probe = {
                "power_mode": mode,
                "utc": utc_now_iso(),
                "threshold_ms_strict_gt": SLOW_PROBE_THRESHOLD_MS,
                "equidistant_100_indices": equidistant_100_indices,
                "probes": probe_results,
            }
            atomic_write_json(slow_probe_path, slow_probe)

        # 5. Cold-start (Q3 17-snapshot) & Bartlett table expansion timing (once per mode)
        cold_path = mode_dir / "cold_start_and_setup.json"
        if not cold_path.is_file():
            from scripts.remote_workflow.edge_benchmark.streaming_frontends import Q3ScmFrontend, slice_bounds_local

            pressure = np.load(bundle_dir / "supplementary" / "s5_pressure_3598_4306_f64.npy", mmap_mode="r")
            fe_q3 = Q3ScmFrontend()
            s0, e0 = slice_bounds_local("q3_scm", 0)
            slice9 = pressure[:, s0:e0].copy()
            cold_ms_list = []
            for _ in range(10):
                t0 = time.perf_counter_ns()
                _ = fe_q3.cold_start_9s(slice9, window_idx=0)
                cold_ms_list.append((time.perf_counter_ns() - t0) * 1.0e-6)
            atomic_write_json(
                cold_path,
                {
                    "power_mode": mode,
                    "utc": utc_now_iso(),
                    "q3_cold_start_17snap_ms": cold_ms_list,
                    "q3_cold_start_mean_ms": float(np.mean(cold_ms_list)),
                    "q3_cold_start_max_ms": float(np.max(cold_ms_list)),
                },
            )

        # 6. Compute todo = expected - valid_complete (strict per-file SHA check!)
        tasks_to_consider = [
            t for t in plan["tasks"]
            if t["round"] in rounds and (only_kind is None or t["kind"] == only_kind)
        ]
        todo: list[dict[str, Any]] = []
        already_done = 0
        for t in tasks_to_consider:
            ok, _reason = verify_marker_valid(mode_dir, t, expected_bundle_sha=b_sha)
            if ok:
                already_done += 1
            else:
                todo.append(t)

        print(
            json.dumps(
                {
                    "mode": mode,
                    "baseline_id": baseline_id,
                    "idle_vdd_in_w": baseline["vdd_in_w_mean"],
                    "idle_tj_c": idle_tj_mean,
                    "already_valid": already_done,
                    "todo_count": len(todo),
                    "first_todo": todo[0] if todo else None,
                },
                indent=2,
            ),
            flush=True,
        )

        # 7. Execute todo sequentially in exact canonical block-shuffled order
        done_now = already_done
        total_target = len(tasks_to_consider)
        for task in todo:
            kind = task["kind"]
            rnd = task["round"]
            backend = task["backend"]
            cid = task["config_id"]
            row = row_by_cid[cid]
            key = [mode, rnd, kind, backend, cid]

            eng_path = eng_sha = None
            if backend in ("trt_fp32", "trt_accel"):
                einfo = selected_trt[cid][backend]
                eng_path = einfo["engine_path"]
                eng_sha = einfo["engine_sha256"]

            hide_gpu = backend in ("cpu1", "cpu4")
            threads = 1 if backend == "cpu1" else (4 if backend == "cpu4" else None)

            rec_parent = mode_dir / "records" / kind / f"{rnd}_{backend}_{cid}"
            attempt_num = next_attempt_number(rec_parent)
            tmp_attempt = rec_parent / f".tmp_attempt_{attempt_num}"
            if tmp_attempt.exists():
                shutil.rmtree(tmp_attempt)
            tmp_attempt.mkdir(parents=True)
            final_attempt = rec_parent / f"attempt_{attempt_num}"

            write_heartbeat(
                hb_path,
                {
                    "phase": f"benchmark_{kind}",
                    "mode": mode,
                    "round": rnd,
                    "kind": kind,
                    "backend": backend,
                    "config_id": cid,
                    "attempt": attempt_num,
                    "completed": done_now,
                    "total": total_target,
                    "tj_c": read_tj_c(discover_thermal_zones()),
                    "baseline_id": baseline_id,
                },
            )

            if kind == "latency":
                probe_entry = slow_probe["probes"].get(cid)
                use_slow = bool(backend == "cpu1" and probe_entry and probe_entry["use_equidistant_100"])
                if use_slow:
                    s_mode = "equidistant_100"
                    warmup_n = 10
                    win_indices = slow_probe["equidistant_100_indices"]
                else:
                    s_mode = "full_700"
                    warmup_n = 100
                    win_indices = list(range(WINDOW_COUNT))

                w_res = _run_isolated_worker(
                    "_worker-latency",
                    {
                        "bundle_dir": str(bundle_dir),
                        "config_row": row,
                        "backend": backend,
                        "attempt_dir": str(tmp_attempt),
                        "sampling_mode": s_mode,
                        "warmup_n": warmup_n,
                        "window_indices": win_indices,
                        "engine_path": eng_path,
                        "engine_sha256": eng_sha,
                    },
                    cpu_threads=threads,
                    hide_gpu=hide_gpu,
                    timeout_s=3600,
                )
                meta = {
                    "schema": BATCH_SCHEMA_VERSION,
                    "key": key,
                    "power_mode": mode,
                    "round": rnd,
                    "block_seed": task["block_seed"],
                    "kind": kind,
                    "backend": backend,
                    "config_id": cid,
                    "attempt": attempt_num,
                    "utc": utc_now_iso(),
                    "baseline_id": baseline_id,
                    "bundle_manifest_sha256": b_sha,
                    "engine_path": eng_path,
                    "engine_sha256": eng_sha,
                    "warmup_n": warmup_n,
                    "window_indices": win_indices,
                    "slow_probe_entry": probe_entry if backend == "cpu1" else None,
                    "status": "PASS",
                    "valid": True,
                    "invalid_reason": None,
                    **w_res,
                }
            else:  # power
                w_res = _run_isolated_worker(
                    "_worker-power",
                    {
                        "bundle_dir": str(bundle_dir),
                        "config_row": row,
                        "backend": backend,
                        "attempt_dir": str(tmp_attempt),
                        "sustained_s": args.sustained_s,
                        "steady_skip_s": args.steady_skip_s,
                        "replay_s": args.replay_s,
                        "engine_path": eng_path,
                        "engine_sha256": eng_sha,
                    },
                    cpu_threads=threads,
                    hide_gpu=hide_gpu,
                    timeout_s=1200,
                )
                # Mandatory cooldown >= 30 s until tj <= idle_tj + 3 C (max 120 s)
                cd_csv = tmp_attempt / "cooldown_thermal.csv"
                cd_res = run_cooldown(
                    cd_csv,
                    idle_tj_mean_c=idle_tj_mean,
                    min_s=args.cooldown_min_s,
                    max_s=args.cooldown_max_s,
                )
                w_res["file_sha256s"]["cooldown_thermal.csv"] = sha256_file(cd_csv)
                meta = {
                    "schema": BATCH_SCHEMA_VERSION,
                    "key": key,
                    "power_mode": mode,
                    "round": rnd,
                    "block_seed": task["block_seed"],
                    "kind": kind,
                    "backend": backend,
                    "config_id": cid,
                    "attempt": attempt_num,
                    "utc": utc_now_iso(),
                    "baseline_id": baseline_id,
                    "bundle_manifest_sha256": b_sha,
                    "engine_path": eng_path,
                    "engine_sha256": eng_sha,
                    "status": "PASS" if cd_res["cooldown_passed"] else "COOLDOWN_TIMEOUT",
                    "valid": bool(cd_res["cooldown_passed"]),
                    "invalid_reason": None if cd_res["cooldown_passed"] else "cooldown_exceeded_120s",
                    **w_res,
                    **cd_res,
                }

            atomic_write_json(tmp_attempt / "meta.json", meta)
            # Atomic rename temp attempt dir -> final attempt dir on same filesystem
            os.replace(tmp_attempt, final_attempt)
            if not meta["valid"]:
                write_heartbeat(hb_path, {"phase": "PAUSED_COOLDOWN_TIMEOUT", "key": key, "tj_c": meta.get("cooldown_end_tj_c")})
                raise RuntimeError(f"Cooldown exceeded max duration after {key}: tj={meta.get('cooldown_end_tj_c')} C (target <= {meta.get('cooldown_target_tj_c')} C)")

            # Atomic publish completion marker
            m_path = mode_dir / "markers" / marker_filename(kind, rnd, backend, cid)
            atomic_write_json(
                m_path,
                {
                    "status": "COMPLETE",
                    "key": key,
                    "valid_attempt": attempt_num,
                    "attempt_relpath": str(final_attempt.relative_to(mode_dir)),
                    "meta_sha256": sha256_file(final_attempt / "meta.json"),
                    "published_utc": utc_now_iso(),
                },
            )
            done_now += 1
            write_heartbeat(
                hb_path,
                {
                    "phase": f"completed_{kind}",
                    "mode": mode,
                    "last_key": key,
                    "completed": done_now,
                    "total": total_target,
                    "tj_c": read_tj_c(discover_thermal_zones()),
                    "recent_output": str(final_attempt),
                },
            )

        # Consolidate mode-level latency_raw.npz from all valid latency markers (§4.1/§4.3)
        npz_bundle: dict[str, np.ndarray] = {}
        for t in plan["tasks"]:
            if t["kind"] != "latency":
                continue
            ok, _ = verify_marker_valid(mode_dir, t, expected_bundle_sha=b_sha)
            if not ok:
                continue
            mk = json.loads(
                (mode_dir / "markers" / marker_filename("latency", t["round"], t["backend"], t["config_id"])).read_text(encoding="utf-8")
            )
            sub_npz = mode_dir / mk["attempt_relpath"] / "latency_raw.npz"
            if sub_npz.is_file():
                key_prefix = f"r{t['round']}__{t['backend']}__{t['config_id']}"
                with np.load(sub_npz) as data:
                    for field in ("window_idx", "stage_a_ms", "stage_b_ms", "stage_c_ms", "wall_ms", "pred_range_km"):
                        npz_bundle[f"{key_prefix}__{field}"] = data[field]
        if npz_bundle:
            tmp_npz = mode_dir / ".tmp_latency_raw.npz"
            np.savez_compressed(tmp_npz, **npz_bundle)
            os.replace(tmp_npz, mode_dir / "latency_raw.npz")

        # Quick self-check of mode completion & CV
        valid_lat = sum(1 for t in plan["tasks"] if t["kind"] == "latency" and verify_marker_valid(mode_dir, t, expected_bundle_sha=b_sha)[0])
        valid_pwr = sum(1 for t in plan["tasks"] if t["kind"] == "power" and verify_marker_valid(mode_dir, t, expected_bundle_sha=b_sha)[0])
        write_heartbeat(
            hb_path,
            {"phase": "mode_finished", "mode": mode, "valid_latency": valid_lat, "valid_power": valid_pwr},
        )
        print(
            json.dumps(
                {"mode": mode, "valid_latency": valid_lat, "expected_latency": 333, "valid_power": valid_pwr, "expected_power": 138},
                indent=2,
            )
        )
        return 0 if (valid_lat == 333 and valid_pwr == 138) or only_kind is not None or rounds != ROUNDS else 1


def cmd_status(args: argparse.Namespace) -> int:
    """Lightweight read-only status query (safe during active runs)."""
    results_dir: Path = args.results_dir
    out: dict[str, Any] = {
        "utc": utc_now_iso(),
        "results_dir": str(results_dir),
        "lock_file_text": _read_text_optional(results_dir / ".runner.lock"),
        "nvpmodel_quick": read_nvpmodel_state(),
        "tj_c": read_tj_c(discover_thermal_zones()),
        "heartbeats": {},
        "modes": {},
    }
    for hb in sorted(results_dir.glob("*heartbeat*.json")) + sorted(results_dir.glob("*/heartbeat.json")):
        try:
            out["heartbeats"][str(hb.relative_to(results_dir))] = json.loads(hb.read_text(encoding="utf-8"))
        except Exception:
            pass
    fid_idx = results_dir / "fidelity" / "fidelity_index.json"
    if fid_idx.is_file():
        fi = json.loads(fid_idx.read_text(encoding="utf-8"))
        out["fidelity"] = {"status": fi.get("status"), "formal_passed": fi.get("formal_passed"), "formal_total": fi.get("formal_total")}
    for mode in ("15W", "10W"):
        mdir = results_dir / mode
        if mdir.is_dir():
            markers = list((mdir / "markers").glob("*.done.json")) if (mdir / "markers").is_dir() else []
            lat_c = sum(1 for m in markers if m.name.startswith("latency__"))
            pwr_c = sum(1 for m in markers if m.name.startswith("power__"))
            out["modes"][mode] = {"latency_markers": lat_c, "power_markers": pwr_c, "total_markers": len(markers)}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def cmd_seal(args: argparse.Namespace) -> int:
    """Freeze results/ and generate complete sorted relative-path SHA256 manifest (§4.1)."""
    results_dir: Path = args.results_dir
    with SingleWriterLock(results_dir / ".runner.lock", {"step": "seal"}):
        files: list[dict[str, Any]] = []
        exclude = {"results_manifest.json", "results_manifest.sha256", ".runner.lock"}
        for dirpath, _dirnames, filenames in os.walk(results_dir, followlinks=False):
            dp = Path(dirpath)
            for fn in sorted(filenames):
                p = dp / fn
                rel = str(p.relative_to(results_dir))
                if rel in exclude or fn.startswith(".tmp"):
                    continue
                if p.is_symlink():
                    raise RuntimeError(f"Unexpected symlink inside results/: {rel}")
                files.append({"relpath": rel, "size_bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
        files.sort(key=lambda x: x["relpath"])
        manifest = {
            "schema": BATCH_SCHEMA_VERSION,
            "sealed_utc": utc_now_iso(),
            "file_count": len(files),
            "total_bytes": sum(f["size_bytes"] for f in files),
            "files": files,
        }
        m_path = results_dir / "results_manifest.json"
        atomic_write_json(m_path, manifest)
        m_sha = sha256_file(m_path)
        atomic_write_text(results_dir / "results_manifest.sha256", f"{m_sha}  results_manifest.json\n")
        print(json.dumps({"status": "SEALED", "file_count": len(files), "total_bytes": manifest["total_bytes"], "manifest_sha256": m_sha}, indent=2))
        return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Topic 11 Jetson Orin NX benchmark runner (read-only power verification).")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_env = sub.add_parser("env-check", help="Collect hardware/software/sensor env_manifest.json")
    sp_env.add_argument("--out", type=Path, default=None)
    sp_env.add_argument("--trtexec", type=str, default=DEFAULT_TRTEXEC)

    sp_chk = sub.add_parser("check-mode", help="Read-only hard check of 15W or 10W power mode")
    sp_chk.add_argument("--mode", choices=("15W", "10W"), required=True)

    sp_plan = sub.add_parser("plan", help="Dry-run generate and verify exact 471-key deterministic plan")
    sp_plan.add_argument("--asset-plan", type=Path, required=True)
    sp_plan.add_argument("--mode", choices=("15W", "10W"), required=True)
    sp_plan.add_argument("--out", type=Path, default=None)

    sp_trial = sub.add_parser("trial", help="Run §2.4 minimal closed-loop verification & fault drills in trial/")
    sp_trial.add_argument("--bundle-dir", type=Path, required=True)
    sp_trial.add_argument("--trial-dir", type=Path, required=True)
    sp_trial.add_argument("--trtexec", type=str, default=DEFAULT_TRTEXEC)

    sp_fid = sub.add_parser("fidelity", help="Run §2.5 full 700-window fidelity + TRT build across 30 assets")
    sp_fid.add_argument("--bundle-dir", type=Path, required=True)
    sp_fid.add_argument("--results-dir", type=Path, required=True)
    sp_fid.add_argument("--engines-dir", type=Path, required=True)
    sp_fid.add_argument("--resume", action="store_true")
    sp_fid.add_argument("--trtexec", type=str, default=DEFAULT_TRTEXEC)

    sp_bench = sub.add_parser("benchmark", help="Run single-mode (15W or 10W) 3-round latency & power suite")
    sp_bench.add_argument("--mode", choices=("15W", "10W"), required=True)
    sp_bench.add_argument("--bundle-dir", type=Path, required=True)
    sp_bench.add_argument("--results-dir", type=Path, required=True)
    sp_bench.add_argument("--resume", action="store_true")
    sp_bench.add_argument("--only-kind", choices=("latency", "power"), default=None)
    sp_bench.add_argument("--rounds", type=int, nargs="+", default=None)
    sp_bench.add_argument("--settle-s", type=float, default=60.0)
    sp_bench.add_argument("--baseline-s", type=float, default=30.0)
    sp_bench.add_argument("--sustained-s", type=float, default=60.0)
    sp_bench.add_argument("--steady-skip-s", type=float, default=15.0)
    sp_bench.add_argument("--replay-s", type=float, default=60.0)
    sp_bench.add_argument("--cooldown-min-s", type=float, default=30.0)
    sp_bench.add_argument("--cooldown-max-s", type=float, default=120.0)
    sp_bench.add_argument("--trtexec", type=str, default=DEFAULT_TRTEXEC)

    sp_stat = sub.add_parser("status", help="Read-only heartbeat and completion status query")
    sp_stat.add_argument("--results-dir", type=Path, required=True)

    sp_seal = sub.add_parser("seal", help="Freeze results/ and generate results_manifest.json + sha256")
    sp_seal.add_argument("--results-dir", type=Path, required=True)

    # Internal isolated subprocess workers
    for wname in ("_worker-static-resource", "_worker-fidelity", "_worker-trt-build", "_worker-latency", "_worker-power"):
        sp_w = sub.add_parser(wname)
        sp_w.add_argument("--req-json", type=Path, required=True)
        sp_w.add_argument("--out-json", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "env-check":
        m = collect_env_manifest(trtexec_bin=args.trtexec)
        if args.out:
            atomic_write_json(args.out, m)
        print(json.dumps(m, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "check-mode":
        chk = verify_power_mode_contract(args.mode)
        print(json.dumps(chk, indent=2, ensure_ascii=False))
        return 0 if chk["status"] == "PASS" else 2
    if args.cmd == "plan":
        rows = load_asset_plan(args.asset_plan)
        plan = build_mode_plan(rows, args.mode)
        if args.out:
            atomic_write_json(args.out, plan)
        print(
            json.dumps(
                {
                    "power_mode": plan["power_mode"],
                    "expected_count": plan["expected_count"],
                    "expected_latency_count": plan["expected_latency_count"],
                    "expected_power_count": plan["expected_power_count"],
                    "first_5_tasks": plan["tasks"][:5],
                },
                indent=2,
            )
        )
        return 0
    if args.cmd == "trial":
        return cmd_trial(args)
    if args.cmd == "fidelity":
        return cmd_fidelity(args)
    if args.cmd == "benchmark":
        return cmd_benchmark(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "seal":
        return cmd_seal(args)

    # Internal workers
    req = json.loads(args.req_json.read_text(encoding="utf-8"))
    if args.cmd == "_worker-static-resource":
        out = _worker_static_resource(req)
    elif args.cmd == "_worker-fidelity":
        out = _worker_fidelity(req)
    elif args.cmd == "_worker-trt-build":
        out = _worker_trt_build_and_eval(req)
    elif args.cmd == "_worker-latency":
        out = _worker_latency(req)
    elif args.cmd == "_worker-power":
        out = _worker_power(req)
    else:
        raise ValueError(f"Unknown command: {args.cmd}")
    atomic_write_json(args.out_json, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
