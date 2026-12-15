"""Jetson Orin NX 16GB Super deployment, fidelity, latency, and power benchmark runner.

Read-only with respect to system configuration: NEVER modifies nvpmodel, NEVER
switches power modes, NEVER runs jetson_clocks, NEVER alters fan settings or
reboots the device.

Supports R1 subcommands:
  - env-check     : collect hardware/software/sensor env_manifest.json
  - check-mode    : hard-verify 15W or 10W power mode against §3.3 contracts
  - plan          : dry-run generate/verify exact 471-key deterministic mode plan
  - trial         : minimal closed-loop verification + fault/recovery drills in trial/
  - fidelity      : full 700-window verification across all 30 assets (116 formal paths)
  - benchmark     : single-mode 3-round latency + power suite with lock, heartbeat, --resume
  - status        : lightweight read-only status & heartbeat query
  - seal          : freeze results/ and generate complete relative-path SHA256 manifest

Supports R2 wire-protocol subcommands (--req-json PATH_OR_DASH, single JSON object on stdout):
  - probe             : strictly read-only hardware/env/lock probe
  - verification-step : V1..V7 gated device verification writing real raw evidence
  - pilot-collect     : isolated pilot task execution under pilot/<pilot_id>/<task_id>/
  - run-dispatch      : idempotent detached formal run launcher with ExclusiveLock
  - run-status        : read-only job state, heartbeat, and (pid, start_ticks, boot_id) poll
  - run-fetch         : read-only sealed results/manifest/partial_units fetch without re-measurement
  - run-abort         : verified target-host process/group termination for owned jobs
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence

from scripts.remote_workflow import edge_plan as ep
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
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    build_expected_keys,
    deploy_loader as dl,
    iter_npy_v1_f32_rows,
    load_asset_plan,
    memory_probe as mp,
    pilot_executors as pe,
    precision_audit as pa,
    sample_cv,
    sha256_file,
    telemetry_collector as tc,
    timing_core as tcore,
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
    if actual["etc_nvpmodel_conf_resolved"] != actual["active_conf_resolved"]:
        failures.append("default and active nvpmodel template differ")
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


def _probe_runtime_packages_subprocess(*, timeout_s: int = 15) -> tuple[dict[str, str | None], dict[str, Any]]:
    """Probe installed ML/numerical packages & CUDA properties in a short-lived subprocess.

    Guarantees the parent runner process NEVER imports torch/tensorrt or initializes CUDA.
    """
    code = (
        "import json\n"
        "pkgs = {}\n"
        "for mod_name in ('numpy', 'scipy', 'h5py', 'torch', 'torchvision', 'tensorrt', 'onnx', 'onnxruntime', 'thop'):\n"
        "    try:\n"
        "        m = __import__(mod_name)\n"
        "        pkgs[mod_name] = str(getattr(m, '__version__', 'unknown'))\n"
        "    except Exception:\n"
        "        pkgs[mod_name] = None\n"
        "cuda_info = {'available': False, 'cuda_sm_count': None}\n"
        "try:\n"
        "    import torch\n"
        "    cuda_info['available'] = bool(torch.cuda.is_available())\n"
        "    cuda_info['cuda_version'] = torch.version.cuda\n"
        "    cuda_info['cudnn_version'] = torch.backends.cudnn.version()\n"
        "    if torch.cuda.is_available():\n"
        "        props = torch.cuda.get_device_properties(0)\n"
        "        cuda_info['cuda_sm_count'] = int(props.multi_processor_count)\n"
        "        cuda_info['compute_capability'] = list(torch.cuda.get_device_capability(0))\n"
        "        cuda_info['total_memory_bytes'] = int(props.total_memory)\n"
        "        cuda_info['device_name'] = str(props.name)\n"
        "except Exception as exc:\n"
        "    cuda_info['error'] = f'{type(exc).__name__}: {exc}'\n"
        "print(json.dumps({'packages': pkgs, 'cuda': cuda_info}))\n"
    )
    rc, stdout, stderr = _run_cmd_readonly([sys.executable, "-B", "-c", code], timeout_s=timeout_s)
    if rc == 0 and stdout:
        try:
            parsed = json.loads(stdout.splitlines()[-1])
            if isinstance(parsed, dict):
                return dict(parsed.get("packages") or {}), dict(parsed.get("cuda") or {"available": False})
        except ValueError:
            pass
    default_pkgs = {m: None for m in ("numpy", "scipy", "h5py", "torch", "torchvision", "tensorrt", "onnx", "onnxruntime", "thop")}
    return default_pkgs, {"available": False, "cuda_sm_count": None, "error": stderr or f"rc={rc}"}


def collect_env_manifest(
    *,
    sysfs_root: Path = Path("/sys"),
    trtexec_bin: str = DEFAULT_TRTEXEC,
) -> dict[str, Any]:
    """Capture comprehensive device/software/sensor env_manifest.json without parent CUDA init."""
    pkgs, cuda_info = _probe_runtime_packages_subprocess()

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
# Single-writer file lock (backed by edge_plan.ExclusiveLock) & heartbeat
# ---------------------------------------------------------------------------


def _extract_start_ticks(start_identity: str | None) -> int | str | None:
    if not start_identity:
        return None
    if start_identity.startswith("jiffies:"):
        raw = start_identity.split(":", 1)[1]
        return int(raw) if raw.isdigit() else raw
    return start_identity


def _current_process_identity(probe: ep.ProcessProbe | None = None) -> dict[str, Any]:
    pr = probe or ep.DEFAULT_PROBE
    pid = os.getpid()
    start_id = pr.start_identity(pid)
    return {
        "pid": pid,
        "pgid": pr.process_group(pid),
        "start_identity": start_id,
        "start_ticks": _extract_start_ticks(start_id),
        "boot_id": pr.boot_id(),
    }


def inspect_lock_state(lock_path: Path | str, *, probe: ep.ProcessProbe | None = None) -> dict[str, Any]:
    """Read-only inspection of an ExclusiveLock file (never acquires or overwrites)."""
    lp = Path(lock_path)
    if not lp.exists():
        return {"exists": False, "state": "absent", "lock_busy": False, "holder": None}
    holder = ep.ExclusiveLock.read(lp)
    state = ep.assess_lock_holder(holder, probe or ep.DEFAULT_PROBE)
    return {
        "exists": True,
        "state": state,
        "lock_busy": state in ("live", "unverifiable", "other_boot"),
        "holder": holder,
    }


def _probe_cuda_sm_count_subprocess(*, timeout_s: int = 15) -> dict[str, Any]:
    """Read-only short-lived subprocess probe of CUDA availability and SM count."""
    code = (
        "import json\n"
        "out = {'available': False, 'cuda_sm_count': None, 'device_name': None}\n"
        "try:\n"
        "    import torch\n"
        "    if torch.cuda.is_available():\n"
        "        props = torch.cuda.get_device_properties(0)\n"
        "        out['available'] = True\n"
        "        out['cuda_sm_count'] = int(props.multi_processor_count)\n"
        "        out['device_name'] = str(props.name)\n"
        "except Exception as exc:\n"
        "    out['error'] = f'{type(exc).__name__}: {exc}'\n"
        "print(json.dumps(out))\n"
    )
    rc, stdout, stderr = _run_cmd_readonly([sys.executable, "-B", "-c", code], timeout_s=timeout_s)
    if rc == 0 and stdout:
        try:
            parsed = json.loads(stdout.splitlines()[-1])
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return {"available": False, "cuda_sm_count": None, "device_name": None, "error": stderr or f"rc={rc}"}


class SingleWriterLock:
    """Exclusive O_EXCL lock backed by edge_plan.ExclusiveLock (boot_id/pgid/start_ticks).

    Preserves the R1 SingleWriterLock symbol and RuntimeError contention contract while
    recording full process identity metadata for R2 single-active-task enforcement.
    """

    def __init__(self, lock_path: Path, metadata: dict[str, Any], *, probe: ep.ProcessProbe | None = None) -> None:
        self.lock_path = Path(lock_path)
        self.metadata = dict(metadata)
        self._probe = probe or ep.DEFAULT_PROBE
        ident = _current_process_identity(self._probe)
        run_id = str(self.metadata.get("run_id") or self.metadata.get("batch_id") or self.metadata.get("step") or "runner")
        session = f"{ident['pid']}-{secrets.token_hex(4)}"
        extra = {
            **self.metadata,
            "start_ticks": ident["start_ticks"],
        }
        self._lock = ep.ExclusiveLock(
            self.lock_path,
            run_id=run_id,
            session=session,
            probe=self._probe,
            extra=extra,
        )

    def acquire(self, *, reclaim_other_boot: bool = False) -> None:
        try:
            self._lock.acquire(reclaim_other_boot=reclaim_other_boot)
        except ep.LockError as exc:
            raise RuntimeError(f"Another active Topic 11 writer holds {self.lock_path}: {exc}") from exc

    def release(self, exit_code: int | None = None) -> None:
        self._lock.release(exit_code=exit_code)

    def __enter__(self) -> "SingleWriterLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release(exit_code=0 if exc_type is None else 1)


def write_heartbeat(path: Path, payload: dict[str, Any]) -> None:
    ident = _current_process_identity()
    atomic_write_json(
        path,
        {
            **payload,
            "updated_utc": utc_now_iso(),
            "pid": ident["pid"],
            "pgid": ident["pgid"],
            "start_identity": ident["start_identity"],
            "start_ticks": ident["start_ticks"],
            "boot_id": ident["boot_id"],
        },
    )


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
    poll_s: float = 1.0,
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
            time.sleep(max(0.0, float(poll_s)))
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
    loader_variant: str = "legacy_checkpoint",
    slim_payload_path: str | Path | None = None,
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
        load_slim_asset,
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
        prec_rec = pa.read_effective_precision(
            torch,
            pa.API_CPU_ONLY,
            process_role=f"worker_{backend}",
            pid=os.getpid(),
            interfaces_used=(pa.API_CPU_ONLY,),
            env={k: os.environ.get(k) for k in pa.ENV_OVERRIDE_KEYS},
        )
        fp32_info = {
            "api": "cpu_fp32",
            "precision_api": pa.API_CPU_ONLY,
            "torch_version": torch.__version__,
            "num_threads": int(torch.get_num_threads()),
            "torch_num_threads": int(torch.get_num_threads()),
            "torch_num_interop_threads": int(torch.get_num_interop_threads()),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "precision_record": prec_rec.to_dict(),
        }
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA unavailable for GPU/TRT backend {backend}; CPU fallback forbidden!")
        if backend in ("gpu_static", "trt_accel"):
            torch.set_num_threads(1)
        device = torch.device("cuda")
        fp32_info = disable_tf32_ieee(process_role=f"worker_{backend}")
        fp32_info["torch_num_threads"] = int(torch.get_num_threads())
        fp32_info["torch_num_interop_threads"] = int(torch.get_num_interop_threads())
        fp32_info["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS")

    fk = frontend_kind_for_config(config_row)
    frontend = make_frontend(fk)
    art_path = bundle_dir / config_row["artifact_relpath"]

    if backend in ("trt_fp32", "trt_accel", "trt_fp16_probe"):
        if not engine_path:
            raise FileNotFoundError(f"E_MISSING_TRT_ENGINE: TRT backend {backend} requires engine_path; refusing PyTorch fallback")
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
            "trt_context_requested_bytes": getattr(trt_runner, "trt_context_requested_bytes", None),
            "range_grid_gpu": range_grid_gpu,
            "discrete": bool(config_row["discrete"]),
            "model_key": config_row["model"],
            "loader_variant": loader_variant,
            "fp32_info": fp32_info,
        }

    if loader_variant == "slim_deploy":
        if not slim_payload_path or not Path(str(slim_payload_path)).is_file():
            raise FileNotFoundError(
                f"E_MISSING_SLIM_PAYLOAD: loader_variant='slim_deploy' requires existing slim_payload_path "
                f"(got {slim_payload_path!r}); refusing silent fallback to legacy_checkpoint"
            )
        asset = load_slim_asset(config_row, slim_payload_path, device=device)
    else:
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
            "loader_variant": loader_variant,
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
            "loader_variant": loader_variant,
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
            "loader_variant": loader_variant,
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
        "loader_variant": loader_variant,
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


def _read_hist_csv_lists(path: Path) -> tuple[list[int], list[float], list[float], list[float]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != WINDOW_COUNT:
        raise ValueError(f"{path}: expected {WINDOW_COUNT} rows, got {len(rows)}")
    return (
        [int(r["source_segment_idx"]) for r in rows],
        [float(r["window_center_s"]) for r in rows],
        [float(r["pred_range_km"]) for r in rows],
        [float(r["true_range_km"]) for r in rows],
    )


def _read_hist_csv(path: Path) -> tuple[Any, Any, Any, Any]:
    import numpy as np

    seg, centers, pred, true = _read_hist_csv_lists(path)
    return (
        np.asarray(seg, dtype=np.int64),
        np.asarray(centers, dtype=np.float64),
        np.asarray(pred, dtype=np.float64),
        np.asarray(true, dtype=np.float64),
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
    """Evaluate supplementary same-precision IEEE FP32 parity WITHOUT automatic waiver.

    S2-01 (F05c fix): ``status_vs_historical_csv`` (primary strict R1 gate) and
    ``status_vs_haiqin_ieee_fp32`` (supplementary reference) are ALWAYS reported
    separately. A failing historical-CSV path is NEVER automatically promoted to
    ``status="PASS"`` or ``gate_basis="haiqin_ieee_fp32_dual_ref"``; any exemption
    requires an explicit offline AuthorException adjudicated outside the runner.
    """
    ieee_ref_mae_m: float | None = None
    abs_dmae_ieee_m: float | None = None
    p99_ieee_m: float | None = None
    max_ieee_m: float | None = None
    status_vs_ieee: str | None = None
    ieee_verdict_dict: dict[str, Any] | None = None
    ieee_passed = False

    if ref_ieee_pred_csv is not None and ref_ieee_pred_csv.is_file() and num_windows == WINDOW_COUNT:
        _, _, ieee_pred_km, ieee_true_km = _read_hist_csv_lists(ref_ieee_pred_csv)
        preds_seq = [float(v) for v in preds_km[:num_windows]]
        true_seq = [float(v) for v in true_km[:num_windows]]
        for idx, (t_a, t_b) in enumerate(zip(ieee_true_km[:num_windows], true_seq)):
            if abs(t_a - t_b) > 1.0e-5:
                raise ValueError(
                    f"{ref_ieee_pred_csv}: true_range_km disagrees with historical CSV at window {idx}"
                )
        err_pred_m = [abs(p - t) * 1000.0 for p, t in zip(preds_seq, true_seq)]
        err_ieee_m = [abs(p - t) * 1000.0 for p, t in zip(ieee_pred_km[:num_windows], true_seq)]
        diff_ieee_m = [abs(p - r) * 1000.0 for p, r in zip(preds_seq, ieee_pred_km[:num_windows])]
        mae_m = math.fsum(err_pred_m) / num_windows
        ieee_ref_mae_m = math.fsum(err_ieee_m) / num_windows
        abs_dmae_ieee_m = abs(mae_m - ieee_ref_mae_m)
        p99_ieee_m = float(pa.quantile_r7(diff_ieee_m, 0.99))
        max_ieee_m = float(max(diff_ieee_m))
        if discrete:
            ieee_passed = (abs_dmae_ieee_m <= FIDELITY_THRESHOLDS["fp32_delta_mae_m"]) and score_ok
            status_vs_ieee = "PASS" if ieee_passed else "FAIL"
            ieee_verdict_dict = {
                "reference": "haiqin_ieee_fp32",
                "status": status_vs_ieee,
                "n_windows": num_windows,
                "metrics": {
                    "mae_m": mae_m,
                    "ref_mae_m": ieee_ref_mae_m,
                    "abs_delta_mae_m": abs_dmae_ieee_m,
                    "p99_abs_diff_m": p99_ieee_m,
                    "max_abs_diff_m": max_ieee_m,
                },
            }
        else:
            verdict = pa.judge_continuous_fp32(
                preds_seq,
                ieee_pred_km[:num_windows],
                true_seq,
                reference="haiqin_ieee_fp32",
                reference_sha256=sha256_file(ref_ieee_pred_csv),
                expected_windows=num_windows,
            )
            ieee_passed = verdict.status == "PASS"
            status_vs_ieee = verdict.status
            ieee_verdict_dict = verdict.to_dict()

    status_vs_hist = "PASS" if hist_passed else "FAIL"
    # Strict R2 rule: NEVER auto-waive a historical CSV failure into PASS.
    passed = bool(hist_passed)
    gate_basis = "historical_csv"
    fail_reason = None if hist_passed else hist_fail_reason
    historical_tf32_note: str | None = None
    if (not hist_passed) and historical_tf32_provenance_gap and ieee_passed and (not discrete or score_ok):
        historical_tf32_note = (
            f"Historical CSV FAIL preserved without automatic waiver ({hist_fail_reason}); "
            f"supplementary same-precision IEEE FP32 vs haiqin PASS "
            f"(|dMAE|={abs_dmae_ieee_m:.5f}m, max={max_ieee_m:.5f}m); "
            f"requires explicit AuthorException if exempted"
        )

    return {
        "ieee_ref_mae_m": ieee_ref_mae_m,
        "abs_delta_mae_vs_ieee_m": abs_dmae_ieee_m,
        "p99_abs_diff_vs_ieee_m": p99_ieee_m,
        "max_abs_diff_vs_ieee_m": max_ieee_m,
        "status_vs_historical_csv": status_vs_hist,
        "status_vs_haiqin_ieee_fp32": status_vs_ieee,
        "ieee_verdict": ieee_verdict_dict,
        "historical_tf32_provenance_gap": bool(historical_tf32_provenance_gap),
        "historical_tf32_note": historical_tf32_note,
        "auto_waiver_applied": False,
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


def _refresh_verified_fp32_record(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Disabled in R2 (remediation plan §2.2): historical fidelity records are immutable."""
    raise RuntimeError(
        "E_IMMUTABLE_FIDELITY_HISTORY: in-place rewriting/restamping of historical fidelity records "
        "(_refresh_verified_fp32_record) is forbidden by remediation plan §2.2; verify read-only or "
        "execute a fresh isolated R2 batch."
    )


def _verify_existing_fidelity_record_readonly(
    rpath: Path,
    rec: Mapping[str, Any],
    *,
    expected_bundle_sha: str,
    expected_csv_path: Path,
    expected_score_path: Path | None = None,
    expected_engine_path: Path | None = None,
    require_gate_basis: bool = True,
) -> tuple[bool, str]:
    """Strictly read-only resume verification of an existing fidelity record (never mutates disk).

    Refuses silent in-place restamping when ``bundle_manifest_sha256`` differs or required
    schema fields (e.g. ``gate_basis``) are missing.
    """
    if rec.get("bundle_manifest_sha256") != expected_bundle_sha:
        raise RuntimeError(
            f"E_IMMUTABLE_FIDELITY_HISTORY: {rpath} has bundle_manifest_sha256="
            f"{rec.get('bundle_manifest_sha256')!r} != {expected_bundle_sha!r}; "
            "silent in-place restamp on --resume is forbidden by remediation plan §2.2"
        )
    if require_gate_basis and "gate_basis" not in rec:
        raise RuntimeError(
            f"E_IMMUTABLE_FIDELITY_HISTORY: {rpath} lacks required 'gate_basis' schema field; "
            "silent in-place backfill on --resume is forbidden by remediation plan §2.2"
        )
    if rec.get("status") != "PASS":
        return False, f"status={rec.get('status')!r}"
    if not expected_csv_path.is_file() or sha256_file(expected_csv_path) != rec.get("pred_csv_sha256"):
        return False, "pred_csv_sha256_mismatch"
    if expected_score_path is not None:
        if not expected_score_path.is_file() or sha256_file(expected_score_path) != rec.get("score_npy_sha256"):
            return False, "score_npy_sha256_mismatch"
    if expected_engine_path is not None:
        if not expected_engine_path.is_file() or sha256_file(expected_engine_path) != rec.get("engine_sha256"):
            return False, "engine_sha256_mismatch"
    return True, "ok"


def _build_trt_record_metadata(
    config_id: str,
    build_meta: Mapping[str, Any],
    *,
    expected_mode: str,
    protected_nodes: Sequence[str] = (),
    onnx_sha256: str | None = None,
) -> dict[str, Any]:
    """Extract first-class TRT precision/audit metadata for `{cid}__trt_*.json` via precision_audit."""
    build_log_path = build_meta.get("build_log_path")
    layer_info_path = build_meta.get("layer_info_path")
    build_meta_path = build_meta.get("build_meta_path")
    if not build_meta_path and build_log_path:
        cand_meta = Path(str(build_log_path)).with_name("build_meta.json")
        build_meta_path = str(cand_meta)
    elif not build_meta_path and layer_info_path:
        cand_meta = Path(str(layer_info_path)).with_name("build_meta.json")
        build_meta_path = str(cand_meta)

    build_log_text: str | None = None
    if build_log_path and Path(str(build_log_path)).is_file():
        build_log_text = Path(str(build_log_path)).read_text(encoding="utf-8", errors="replace")

    layer_info_obj: Any = None
    if layer_info_path and Path(str(layer_info_path)).is_file():
        try:
            layer_info_obj = json.loads(Path(str(layer_info_path)).read_text(encoding="utf-8"))
        except ValueError:
            layer_info_obj = Path(str(layer_info_path)).read_text(encoding="utf-8", errors="replace")

    eng_path_str = build_meta.get("engine_path")
    actual_eng_sha: str | None = None
    actual_eng_size: int | None = None
    if eng_path_str and Path(str(eng_path_str)).is_file():
        ep_p = Path(str(eng_path_str))
        actual_eng_sha = sha256_file(ep_p)
        actual_eng_size = int(ep_p.stat().st_size)

    expected = pa.ExpectedEngineBuild(
        config_id=config_id,
        mode=expected_mode,
        engine_sha256=build_meta.get("engine_sha256"),
        onnx_sha256=onnx_sha256 or build_meta.get("onnx_sha256"),
        protected_nodes=tuple(protected_nodes),
        engine_actual_sha256=actual_eng_sha,
        engine_actual_size=actual_eng_size,
        engine_file=str(eng_path_str) if eng_path_str else None,
    )
    audit_res = pa.audit_engine_build(
        build_meta,
        build_log_text,
        expected,
        layer_info=layer_info_obj,
    )
    return {
        "no_tf32": build_meta.get("no_tf32"),
        "command": list(build_meta.get("command") or []),
        "build_meta_path": str(build_meta_path) if build_meta_path else None,
        "layer_info_path": str(layer_info_path) if layer_info_path else None,
        "build_log_path": str(build_log_path) if build_log_path else None,
        "precision_audit_summary": {
            "status": audit_res.status,
            "failed_check_ids": list(audit_res.failed_check_ids),
            "limit_check_ids": list(audit_res.limit_check_ids),
            "findings": [f.to_dict() for f in audit_res.findings],
            "report": audit_res.report,
        },
    }


def _summarize_fidelity_buckets(formal_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute mutually exclusive fidelity bucket counts via precision_audit.count_buckets.

    Guarantees that accelerated GPU-reference paths (`trt_accel`) are NEVER lumped into
    `formal_passed_vs_historical_csv`, and all bucket counts sum exactly to `len(formal_records)`.
    """
    classifications: list[pa.FidelityClassification] = []
    for rec in formal_records:
        cid = str(rec.get("config_id", ""))
        backend = str(rec.get("backend", ""))
        is_accel = (
            backend == "trt_accel"
            or rec.get("ref_source") == "jetson_gpu_native_fp32"
            or rec.get("gate_basis") == "jetson_gpu_native_fp32"
        )
        n_win = int(rec.get("num_windows") or WINDOW_COUNT)
        metrics = {
            "mae_m": rec.get("mae_m"),
            "ref_mae_m": rec.get("ref_mae_m"),
            "abs_delta_mae_m": rec.get("abs_delta_mae_m"),
            "p99_abs_diff_m": rec.get("p99_abs_diff_m"),
            "max_abs_diff_m": rec.get("max_abs_diff_m"),
            "max_score_abs_diff": rec.get("max_score_abs_diff"),
        }
        fail_checks = (str(rec["fail_reason"]),) if rec.get("fail_reason") else ()
        if is_accel:
            gpu_status = "PASS" if rec.get("status") == "PASS" else "FAIL"
            gpu_verdict = pa.RefVerdict(
                reference="jetson_gpu_native_fp32",
                status=gpu_status,
                n_windows=n_win,
                metrics=metrics,
                failed_checks=() if gpu_status == "PASS" else (fail_checks or ("PA-ACCEL-FAIL",)),
            )
            cls_rec = pa.classify_fidelity_record(
                cid,
                backend,
                gpu=gpu_verdict,
                accelerated=True,
                precision_findings=(),
            )
        else:
            hist_status = str(rec.get("status_vs_historical_csv") or rec.get("status") or "FAIL")
            hist_verdict = pa.RefVerdict(
                reference="historical_csv",
                status="PASS" if hist_status == "PASS" else "FAIL",
                n_windows=n_win,
                metrics=metrics,
                failed_checks=() if hist_status == "PASS" else (fail_checks or ("PA-HIST-FAIL",)),
            )
            ieee_verdict: pa.RefVerdict | None = None
            ieee_st = rec.get("status_vs_haiqin_ieee_fp32")
            if ieee_st in ("PASS", "FAIL"):
                ieee_verdict = pa.RefVerdict(
                    reference="haiqin_ieee_fp32",
                    status=str(ieee_st),
                    n_windows=n_win,
                    metrics={
                        "mae_m": rec.get("mae_m"),
                        "ref_mae_m": rec.get("ieee_ref_mae_m"),
                        "abs_delta_mae_m": rec.get("abs_delta_mae_vs_ieee_m"),
                        "p99_abs_diff_m": rec.get("p99_abs_diff_vs_ieee_m"),
                        "max_abs_diff_m": rec.get("max_abs_diff_vs_ieee_m"),
                    },
                    failed_checks=() if ieee_st == "PASS" else ("PA-IEEE-FAIL",),
                )
            cls_rec = pa.classify_fidelity_record(
                cid,
                backend,
                historical=hist_verdict,
                ieee=ieee_verdict,
                accelerated=False,
                precision_findings=(),
            )
        classifications.append(cls_rec)

    counts = pa.count_buckets(classifications)
    b = counts["buckets"]
    return {
        "bucket_counts": counts,
        "formal_total": counts["total"],
        "formal_passed": counts["status"]["PASS"],
        "formal_passed_under_exception": counts["status"]["PASS_UNDER_EXCEPTION"],
        "formal_failed": counts["status"]["FAIL"],
        "formal_passed_vs_historical_csv": b[pa.CountBucket.HISTORICAL_PASS.value],
        "formal_failed_vs_historical_csv": counts["historical_fail_total"],
        "formal_failed_historical_supplementary_ieee_pass": b[pa.CountBucket.HISTORICAL_FAIL_SUPPLEMENTARY_PASS.value],
        "formal_failed_historical_supplementary_not_pass": b[pa.CountBucket.HISTORICAL_FAIL_SUPPLEMENTARY_NOT_PASS.value],
        "formal_passed_via_author_exception": b[pa.CountBucket.HISTORICAL_FAIL_AUTHOR_EXCEPTION.value],
        "formal_passed_vs_gpu_native_fp32": b[pa.CountBucket.GPU_REFERENCE_PASS.value],
        "formal_failed_vs_gpu_native_fp32": b[pa.CountBucket.GPU_REFERENCE_FAIL.value],
    }


def _write_mode_check_non_overwriting(mode_dir: Path, mode_chk: Mapping[str, Any]) -> Path:
    """Write initial mode_check.json once; on resume write timestamped mode_check_resume_<utc>.json."""
    mode_dir.mkdir(parents=True, exist_ok=True)
    initial_path = mode_dir / "mode_check.json"
    if not initial_path.exists():
        ep.write_once_json(initial_path, dict(mode_chk))
        return initial_path
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    cand = mode_dir / f"mode_check_resume_{stamp}.json"
    if cand.exists():
        cand = mode_dir / f"mode_check_resume_{stamp}_{time.monotonic_ns()}.json"
    ep.write_once_json(cand, dict(mode_chk))
    return cand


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
                    ok_ro, _reason = _verify_existing_fidelity_record_readonly(
                        rpath,
                        rec,
                        expected_bundle_sha=b_sha,
                        expected_csv_path=pcsv,
                        expected_score_path=snpy if row["discrete"] else None,
                        require_gate_basis=True,
                    )
                    if ok_ro:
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

            # Check if both trt_fp32 and trt_accel already passed under resume (strictly read-only, no in-place rewrite)
            if resume and trt_fp32_rpath.is_file() and trt_accel_rpath.is_file() and probe_rpath.is_file():
                r32 = json.loads(trt_fp32_rpath.read_text(encoding="utf-8"))
                racc = json.loads(trt_accel_rpath.read_text(encoding="utf-8"))
                rprb = json.loads(probe_rpath.read_text(encoding="utf-8"))
                ok32, _ = _verify_existing_fidelity_record_readonly(
                    trt_fp32_rpath,
                    r32,
                    expected_bundle_sha=b_sha,
                    expected_csv_path=pcsv32_chk,
                    expected_engine_path=Path(r32["engine_path"]) if r32.get("engine_path") else None,
                    require_gate_basis=True,
                )
                ok_acc, _ = _verify_existing_fidelity_record_readonly(
                    trt_accel_rpath,
                    racc,
                    expected_bundle_sha=b_sha,
                    expected_csv_path=pcsv_acc_chk,
                    expected_engine_path=Path(racc["engine_path"]) if racc.get("engine_path") else None,
                    require_gate_basis=True,
                )
                if rprb.get("bundle_manifest_sha256") != b_sha:
                    raise RuntimeError(
                        f"E_IMMUTABLE_FIDELITY_HISTORY: {probe_rpath} bundle_manifest_sha256 mismatch; "
                        "silent in-place restamp on --resume is forbidden by remediation plan §2.2"
                    )
                if ok32 and ok_acc:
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
                trt_fp32_audit = _build_trt_record_metadata(
                    cid,
                    fp32_b,
                    expected_mode="fp32",
                    protected_nodes=(),
                    onnx_sha256=build_info["onnx_info"]["onnx_sha256"],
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
                        **trt_fp32_audit,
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
                trt_fp16_audit = _build_trt_record_metadata(
                    cid,
                    fp16_b,
                    expected_mode="fp16",
                    protected_nodes=(),
                    onnx_sha256=build_info["onnx_info"]["onnx_sha256"],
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
                        "onnx_sha256": build_info["onnx_info"]["onnx_sha256"],
                        **trt_fp16_audit,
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
                    trt_mix_audit = _build_trt_record_metadata(
                        cid,
                        mix_b,
                        expected_mode="fp16_mixed",
                        protected_nodes=layers,
                        onnx_sha256=build_info["onnx_info"]["onnx_sha256"],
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
                            "onnx_sha256": build_info["onnx_info"]["onnx_sha256"],
                            **trt_mix_audit,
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

        bucket_info = _summarize_fidelity_buckets(formal_records)
        passed_cnt = bucket_info["formal_passed"]
        tf32_gap_cids = sorted(
            {
                r["config_id"]
                for r in formal_records
                if r.get("status_vs_historical_csv") == "FAIL"
                and r.get("status_vs_haiqin_ieee_fp32") == "PASS"
                and r.get("historical_tf32_provenance_gap")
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
            "formal_total": bucket_info["formal_total"],
            "formal_passed": passed_cnt,
            "formal_passed_under_exception": bucket_info["formal_passed_under_exception"],
            "formal_failed": bucket_info["formal_failed"],
            "formal_passed_vs_historical_csv": bucket_info["formal_passed_vs_historical_csv"],
            "formal_failed_vs_historical_csv": bucket_info["formal_failed_vs_historical_csv"],
            "formal_failed_historical_supplementary_ieee_pass": bucket_info["formal_failed_historical_supplementary_ieee_pass"],
            "formal_failed_historical_supplementary_not_pass": bucket_info["formal_failed_historical_supplementary_not_pass"],
            "formal_passed_via_haiqin_ieee_dual_ref": bucket_info["formal_passed_via_author_exception"],
            "formal_passed_vs_gpu_native_fp32": bucket_info["formal_passed_vs_gpu_native_fp32"],
            "formal_failed_vs_gpu_native_fp32": bucket_info["formal_failed_vs_gpu_native_fp32"],
            "bucket_counts": bucket_info["bucket_counts"],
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
        # 1. Hard-check actual power mode (read-only; NEVER overwrite initial mode_check.json on resume)
        mode_chk = verify_power_mode_contract(mode)
        _write_mode_check_non_overwriting(mode_dir, mode_chk)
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
        exclude = {"results_manifest.json", "results_manifest.sha256", ".runner.lock", ".r2_device.lock", ".r2_dispatch_gate.lock"}
        for dirpath, _dirnames, filenames in os.walk(results_dir, followlinks=False):
            dp = Path(dirpath)
            for fn in sorted(filenames):
                p = dp / fn
                rel = str(p.relative_to(results_dir))
                if (
                    rel in exclude
                    or fn.startswith(".tmp")
                    or fn.startswith(".runner.lock")
                    or fn.startswith(".r2_device.lock")
                    or fn.startswith(".r2_dispatch_gate.lock")
                ):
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


# ---------------------------------------------------------------------------
# R2 Wire Protocol & Worker Helpers (pure-stdlib top-level; lazy torch/numpy)
# ---------------------------------------------------------------------------

R2_VERIFICATION_STEPS = ("V1", "V2", "V3", "V4", "V5", "V6", "V7")
R2_FAILURE_DRILLS = (
    "disconnect",
    "interrupt",
    "wrong_mode",
    "cooldown_exceeded",
    "duplicate_key",
    "wrong_digest",
    "stale_credential",
    "duplicate_dispatch",
)
R2_PILOT_KINDS = (
    "hardware_precheck",
    "empty_shell",
    "pulse_calibration",
    "functional_check",
    "observer_aa",
    "observer_ab",
    "warmup_traj",
    "power_interval",
    "baseline_drift",
    "memory_startup",
    "timing_resolution",
)
R2_LOADER_VARIANTS = ("legacy_checkpoint", "slim_deploy", "trt_host", "reference")


def _resolve_trt_engine(
    req: Mapping[str, Any],
    task: Mapping[str, Any] | None,
    config_id: str,
    backend: str,
    *,
    bundle_dir: Path | None = None,
    work_dir: Path | None = None,
) -> tuple[str, str | None]:
    """Resolve TensorRT engine_path and engine_sha256; fails closed with E_MISSING_TRT_ENGINE if absent."""
    t_map = dict(task or {})
    explicit_path = req.get("engine_path") or t_map.get("engine_path")

    def checked(path: Path, record: Mapping[str, Any] | None = None) -> tuple[str, str]:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"E_MISSING_TRT_ENGINE: {config_id}/{backend}: {path}")
        actual = sha256_file(path)
        for expected in (req.get("engine_sha256"), t_map.get("engine_sha256"),
                         record.get("engine_sha256") if record else None):
            if expected is not None and str(expected).lower() != actual:
                raise ValueError(f"E_TRT_ENGINE_SHA_MISMATCH: {path} sha256={actual} != {expected}")
        if record:
            if not record.get("engine_sha256"):
                raise ValueError(f"E_TRT_ENGINE_SHA_MISSING: {path}")
            size = record.get("engine_size_bytes")
            if size is not None and size != path.stat().st_size:
                raise ValueError(f"E_TRT_ENGINE_SIZE_MISMATCH: {path}")
        return str(path), actual

    # Search fidelity_summary.json / fidelity/records and engines_dir candidates
    candidates_dirs: list[Path] = []
    for raw_d in (
        req.get("engines_dir"),
        t_map.get("engines_dir"),
        (work_dir / "engines") if work_dir is not None else None,
        (work_dir / "results" / "engines") if work_dir is not None else None,
        (bundle_dir / "engines") if bundle_dir is not None else None,
    ):
        if raw_d:
            p = Path(str(raw_d)).resolve()
            if p.is_dir() and p not in candidates_dirs:
                candidates_dirs.append(p)

    # Check fidelity_summary.json / fidelity/records/*.json for authoritative engine_path + sha256
    fid_roots: list[Path] = []
    for raw_f in (
        req.get("fidelity_dir"),
        (work_dir / "results" / "fidelity") if work_dir is not None else None,
        (bundle_dir / "fidelity") if bundle_dir is not None else None,
    ):
        if raw_f:
            fp = Path(str(raw_f)).resolve()
            if fp.is_dir() and fp not in fid_roots:
                fid_roots.append(fp)

    matched = []
    for froot in fid_roots:
        fs_path = froot / "fidelity_summary.json"
        records = []
        if fs_path.exists():
            fs_doc = json.loads(fs_path.read_text(encoding="utf-8"))
            records.extend(fs_doc.get("records") or fs_doc.get("formal_records") or [])
        for rp in sorted((froot / "records").glob("*.json")):
            records.append(json.loads(rp.read_text(encoding="utf-8")))
        for rec in records:
            if (isinstance(rec, Mapping) and rec.get("config_id") == config_id
                    and rec.get("backend") == backend and rec.get("engine_path")):
                path = Path(str(explicit_path or rec["engine_path"])).expanduser()
                if not path.is_absolute() and not explicit_path:
                    path = froot / path
                matched.append(checked(path.resolve(), rec))
    if matched:
        if len({sha for _, sha in matched}) != 1:
            raise ValueError(f"E_TRT_ENGINE_SHA_MISMATCH: conflicting records for {config_id}/{backend}")
        return matched[0]
    if explicit_path:
        return checked(Path(str(explicit_path)).expanduser().resolve())

    # Check direct filename conventions under engines_dir
    mode_suffixes = ("fp32",) if backend == "trt_fp32" else ("fp16_mixed", "fp16", "accel", "trt_accel")
    for edir in candidates_dirs:
        for cand_name in (
            f"{config_id}__{backend}.engine",
            f"{config_id}_{backend}.engine",
            *(f"{config_id}_{ms}.engine" for ms in mode_suffixes),
            *(f"{config_id}/{ms}.engine" for ms in mode_suffixes),
            f"{config_id}/{backend}.engine",
        ):
            epath = (edir / cand_name).resolve()
            if epath.is_file():
                return checked(epath)

    raise FileNotFoundError(
        f"E_MISSING_TRT_ENGINE: no TensorRT engine found for {config_id}/{backend} "
        f"(searched engines_dirs={[str(d) for d in candidates_dirs]}); refusing PyTorch fallback"
    )


def _load_r2_request(req_json_arg: str) -> dict[str, Any]:
    """Read R2 JSON request from stdin ('-') or a file path."""
    if req_json_arg == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(req_json_arg).read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError(f"R2 request JSON must be an object, got {type(obj).__name__}")
    return obj


def _resolve_r2_work_dir(req: Mapping[str, Any]) -> Path:
    raw = req.get("work_dir") or os.environ.get("TOPIC11_R2_WORK_DIR")
    if raw:
        return Path(str(raw)).expanduser().resolve()
    r2_id = str(req.get("r2_id") or "default")
    return (Path.cwd() / ".r2_runner_state" / r2_id).resolve()


def _device_lock_path(work_dir: Path) -> Path:
    return work_dir / ".r2_device.lock"


def _dispatch_gate_lock_path(work_dir: Path) -> Path:
    return work_dir / ".r2_dispatch_gate.lock"


def _load_mock_probe_config(req: Mapping[str, Any], work_dir: Path) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    disk_cfg = work_dir / "mock_probe.json"
    if disk_cfg.is_file():
        try:
            loaded = json.loads(disk_cfg.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except ValueError:
            pass
    if isinstance(req.get("mock_probe"), Mapping):
        cfg.update(dict(req["mock_probe"]))
    return cfg


def _is_fixture_mode(req: Mapping[str, Any], work_dir: Path) -> bool:
    """Explicit opt-in check for offline fixture mode (default is ALWAYS False).

    Formal runs (``execution_env == 'formal'``) are strictly forbidden from using fixture mode.
    """
    if req.get("fixture_mode") is True:
        return True
    if req.get("fixture_mode") is False:
        return False
    return False


def _enforce_no_formal_fixture(req: Mapping[str, Any], fixture_mode: bool) -> None:
    if str(req.get("execution_env") or "").lower() == "formal" and fixture_mode:
        raise ValueError(
            "E_FORMAL_FIXTURE_FORBIDDEN: fixture_mode=True is strictly forbidden under execution_env='formal'"
        )


def _require_valid_bundle_dir(req: Mapping[str, Any]) -> Path:
    """Fail-closed validation of bundle_dir for real non-fixture execution."""
    raw = req.get("bundle_dir") or os.environ.get("TOPIC11_R2_BUNDLE_DIR")
    if not raw:
        raise FileNotFoundError("E_MISSING_BUNDLE_DIR: bundle_dir is required for non-fixture execution")
    bdir = Path(str(raw)).expanduser().resolve()
    plan_csv = bdir / "supplementary" / "topic11-asset-plan.csv"
    pressure_npy = bdir / "supplementary" / "s5_pressure_3598_4306_f64.npy"
    if not bdir.is_dir() or not plan_csv.is_file() or not pressure_npy.is_file():
        raise FileNotFoundError(
            f"E_MISSING_BUNDLE_DIR: bundle_dir={bdir} must exist and contain "
            "supplementary/topic11-asset-plan.csv and supplementary/s5_pressure_3598_4306_f64.npy"
        )
    return bdir


def _resolve_config_row(req: Mapping[str, Any], bundle_dir: Path, config_id: str | None = None) -> dict[str, Any]:
    if isinstance(req.get("config_row"), Mapping):
        return dict(req["config_row"])
    plan_rows = load_asset_plan(bundle_dir / "supplementary" / "topic11-asset-plan.csv")
    row_map = {r["config_id"]: r for r in plan_rows}
    cid = config_id or str((req.get("task") or {}).get("config_id") or req.get("config_id") or "")
    if cid and cid in row_map:
        return dict(row_map[cid])
    if cid:
        raise KeyError(f"E_UNKNOWN_CONFIG_ID: {cid!r} not found in {bundle_dir}/supplementary/topic11-asset-plan.csv")
    if not plan_rows:
        raise ValueError("E_EMPTY_ASSET_PLAN: topic11-asset-plan.csv contains no rows")
    return dict(plan_rows[0])


def _read_system_recovery_baseline(
    *,
    proc_root: Path = Path("/proc"),
    sysfs_root: Path = Path("/sys"),
) -> dict[str, Any] | None:
    """Read real /proc/meminfo and thermal zone baseline for post-exit recovery (never fabricates)."""
    mem_path = proc_root / "meminfo"
    if not mem_path.is_file():
        return None
    try:
        mem = mp.parse_meminfo(mem_path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    mem_avail = mem.get("mem_available_bytes")
    if mem_avail is None:
        return None
    tj = read_tj_c(discover_thermal_zones(sysfs_root))
    if tj is None:
        return None
    out: dict[str, Any] = {
        "mem_available_bytes": int(mem_avail),
        "tj_c": float(tj),
    }
    if mem.get("swap_free_bytes") is not None:
        out["swap_free_bytes"] = int(mem["swap_free_bytes"])
    return out


def _infer_one_window_timed(
    ctx: Mapping[str, Any],
    pressure: Any,
    window_idx: int,
    timer: tcore.WindowTimer,
    *,
    functional_inputs: list[Any] | None = None,
) -> float:
    """Execute one window with properly decomposed Stage A / B / C timing around WindowTimer.

    CPU uses ordered host marks. On CUDA the device event interval has its own
    clock. Keep its measured duration even if it exceeds host accounting.
    TimingResult.validate rejects negative residuals before publication.
    """
    mode = str(ctx["mode"])

    # Lightweight direct-stages protocol (supports pure-Python non-fixture timing tests too)
    if mode == "direct_stages":
        is_cuda = bool(ctx.get("is_cuda", False))
        timer.begin_window(window_idx)
        fe_out = ctx["stage_a"](pressure, window_idx)
        timer.mark("A")
        if not is_cuda:
            inp = ctx["stage_b"](fe_out)
            timer.mark("B")
            pred_km = float(ctx["stage_c"](inp))
            timer.mark("C")
            timer.end_window(pred_range_km=pred_km, window_center_s=FIRST_WINDOW_CENTER_S + window_idx)
        else:
            t_h2d0 = time.perf_counter_ns()
            x_dev = ctx["stage_b_h2d"](fe_out)
            t_h2d1 = time.perf_counter_ns()
            h2d_ns = t_h2d1 - t_h2d0

            out_dev, c_dev_ns_raw = ctx["stage_c_cuda"](x_dev)
            c_dev_ns = int(c_dev_ns_raw)

            t_d2h0 = time.perf_counter_ns()
            pred_km = float(ctx["stage_b_d2h"](out_dev))
            t_d2h1 = time.perf_counter_ns()
            d2h_ns = t_d2h1 - t_d2h0

            timer.end_window(
                pred_range_km=pred_km,
                window_center_s=FIRST_WINDOW_CENTER_S + window_idx,
                stage_b_h2d_ns=h2d_ns,
                stage_b_d2h_ns=d2h_ns,
                stage_c_device_ns=c_dev_ns,
            )
        return pred_km

    import torch

    dev: torch.device = ctx["device"]
    mk = str(ctx["model_key"])
    is_cuda = dev.type == "cuda"

    timer.begin_window(window_idx)
    fe_out = ctx["frontend"].process_buffer_window(pressure, window_idx)
    timer.mark("A")

    with torch.no_grad():
        if not is_cuda:
            # Stage B: host tensor preparation
            if mode == "grnn":
                x_in: Any = torch.from_numpy(fe_out.reshape(1, -1))
            elif mode == "native_neural" and mk == "ACA_Author":
                x_in = {
                    "log_mel": torch.from_numpy(fe_out["log_mel"]),
                    "gcc_phat": torch.from_numpy(fe_out["gcc_phat"]),
                }
            else:
                x_in = torch.from_numpy(fe_out)
            timer.mark("B")

            # Stage C: model forward + scalar range extraction
            if mode == "grnn":
                pred_km = float(ctx["grnn_runner"].compute_on_device(x_in).item())
            elif mode == "bartlett":
                pred_km = float(ctx["bartlett_runner"].compute_range_on_device(x_in).item())
            elif mode == "static_neural":
                pred_km = float(ctx["wrapper"](x_in).item())
            else:
                asset = ctx["asset"]
                m = asset.model
                if mk == "ACA_Author":
                    _, aux = m.forward_with_aux(x_in)
                    pred_km = float(aux["prediction_km"].item())
                elif mk in ("LD_Paper", "scm_niu_fnn_range"):
                    _, aux = m.forward_with_aux(x_in)
                    lg = aux["logits"]
                    grid = m.range_grid_km if mk == "LD_Paper" else m.range_centers_km
                    pred_km = float(grid[lg.argmax(dim=-1)].item())
                elif mk in ("MTCL_Paper", "scm_mtcl_paper_range"):
                    pred_km = float(m._km(m(x_in)).item())
                else:
                    pred_norm = float(m(x_in).item())
                    pred_km = pred_norm * float(asset.target_std_km) + float(asset.target_mean_km)
            timer.mark("C")
            timer.end_window(pred_range_km=pred_km, window_center_s=FIRST_WINDOW_CENTER_S + window_idx)
            if functional_inputs is not None:
                # Q3 allocates a fresh float32 array per step. Retain only P0 inputs.
                functional_inputs.append(fe_out)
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
            h2d_ns = t_h2d1 - t_h2d0

            ev_c0.record(stream)
            if mode == "trt":
                tr = ctx["trt_runner"]
                outs = tr.execute_on_stream(x_gpu if mk == "ACA_Author" else {"scm": x_gpu}, stream=stream)
                out_km_gpu = (
                    ctx["range_grid_gpu"][outs["logits"].argmax(dim=-1)]
                    if ctx["discrete"]
                    else outs["pred_range_km"]
                )
            elif mode == "grnn":
                out_km_gpu = ctx["grnn_runner"].compute_on_device(x_gpu)
            elif mode == "bartlett":
                out_km_gpu = ctx["bartlett_runner"].compute_range_on_device(x_gpu)
            elif mode == "static_neural":
                out_km_gpu = ctx["wrapper"](x_gpu)
            else:
                asset = ctx["asset"]
                m = asset.model
                if mk == "ACA_Author":
                    _, aux = m.forward_with_aux(x_gpu)
                    out_km_gpu = aux["prediction_km"]
                elif mk in ("LD_Paper", "scm_niu_fnn_range"):
                    _, aux = m.forward_with_aux(x_gpu)
                    lg = aux["logits"]
                    grid = m.range_grid_km if mk == "LD_Paper" else m.range_centers_km
                    out_km_gpu = grid[lg.argmax(dim=-1)]
                elif mk in ("MTCL_Paper", "scm_mtcl_paper_range"):
                    out_km_gpu = m._km(m(x_gpu))
                else:
                    out_km_gpu = m(x_gpu) * float(asset.target_std_km) + float(asset.target_mean_km)
            ev_c1.record(stream)
            ev_c1.synchronize()
            c_dev_ns = int(round(float(ev_c0.elapsed_time(ev_c1)) * 1.0e6))

            t_d2h0 = time.perf_counter_ns()
            pred_km = float(out_km_gpu.item())
            t_d2h1 = time.perf_counter_ns()
            d2h_ns = t_d2h1 - t_d2h0

            timer.end_window(
                pred_range_km=pred_km,
                window_center_s=FIRST_WINDOW_CENTER_S + window_idx,
                stage_b_h2d_ns=h2d_ns,
                stage_b_d2h_ns=d2h_ns,
                stage_c_device_ns=c_dev_ns,
            )
    return pred_km


def _create_synthetic_sysfs(
    root: Path,
    *,
    mode: str = "15W",
    tj_mc: int = 41500,
    vdd_in_mv: int = 19000,
    vdd_in_ma: int = 380,
) -> Path:
    """Populate an isolated temporary sysfs tree for offline/fixture checks (never touches host /sys)."""
    contract = POWER_MODE_CONTRACTS.get(mode, POWER_MODE_CONTRACTS["15W"])
    (root / "devices/system/cpu").mkdir(parents=True, exist_ok=True)
    (root / "devices/system/cpu/online").write_text(f"{contract['online_cpus']}\n", encoding="utf-8")
    for c in contract["cpu_indices"]:
        d = root / f"devices/system/cpu/cpu{c}/cpufreq"
        d.mkdir(parents=True, exist_ok=True)
        (d / "scaling_max_freq").write_text(f"{contract['cpu_max_khz']}\n", encoding="utf-8")
        (d / "scaling_cur_freq").write_text(f"{contract['cpu_max_khz']}\n", encoding="utf-8")
        (d / "scaling_governor").write_text("schedutil\n", encoding="utf-8")
    gpu_dir = root / "class/devfreq/17000000.gpu"
    gpu_dir.mkdir(parents=True, exist_ok=True)
    (gpu_dir / "max_freq").write_text(f"{contract['gpu_max_hz']}\n", encoding="utf-8")
    (gpu_dir / "cur_freq").write_text(f"{contract['gpu_max_hz']}\n", encoding="utf-8")
    (gpu_dir / "governor").write_text("nvhost_podgov\n", encoding="utf-8")
    tz = root / "class/thermal/thermal_zone0"
    tz.mkdir(parents=True, exist_ok=True)
    (tz / "type").write_text("tj-thermal\n", encoding="utf-8")
    (tz / "temp").write_text(f"{int(tj_mc)}\n", encoding="utf-8")
    hw = root / "class/hwmon/hwmon0"
    hw.mkdir(parents=True, exist_ok=True)
    (hw / "name").write_text("ina3221\n", encoding="utf-8")
    rails = (
        (1, "VDD_IN", vdd_in_mv, vdd_in_ma),
        (2, "VDD_CPU_GPU_CV", 19000, max(50, vdd_in_ma // 2)),
        (3, "VDD_SOC", 19000, max(40, vdd_in_ma // 4)),
    )
    for idx, label, mv, ma in rails:
        (hw / f"in{idx}_label").write_text(f"{label}\n", encoding="utf-8")
        (hw / f"in{idx}_input").write_text(f"{int(mv)}\n", encoding="utf-8")
        (hw / f"curr{idx}_input").write_text(f"{int(ma)}\n", encoding="utf-8")
    fan = root / "class/hwmon/hwmon1"
    fan.mkdir(parents=True, exist_ok=True)
    (fan / "name").write_text("pwmfan\n", encoding="utf-8")
    (fan / "pwm1").write_text("64\n", encoding="utf-8")
    tach = root / "class/hwmon/hwmon2"
    tach.mkdir(parents=True, exist_ok=True)
    (tach / "name").write_text("pwm_tach\n", encoding="utf-8")
    (tach / "rpm").write_text("2100\n", encoding="utf-8")
    return root


def _create_synthetic_nvpmodel_conf(root: Path, mode: str = "15W") -> tuple[Path, Path]:
    """Create isolated mock nvpmodel conf and conf_file_path for fixture checks."""
    root.mkdir(parents=True, exist_ok=True)
    contract = POWER_MODE_CONTRACTS.get(mode, POWER_MODE_CONTRACTS["15W"])
    conf_path = root / contract["conf_basename"]
    conf_text = (
        f"< POWER_MODEL ID={contract['mode_id']} NAME={contract['mode_name']} >\n"
        f"TPC_POWER_GATING TPC_PG_MASK {contract['tpc_pg_mask']}\n"
        f"EMC MAX_FREQ {contract['emc_max_hz']}\n"
        f"GPU MAX_FREQ {contract['gpu_max_hz']}\n"
    )
    conf_path.write_text(conf_text, encoding="utf-8")
    var_path = root / "conf_file_path"
    var_path.write_text(f"{conf_path}\n", encoding="utf-8")
    return conf_path, var_path


def _create_synthetic_proc_root(
    root: Path,
    pid: int,
    *,
    start_ticks: int = 4242,
    rss_kib: int = 65536,
    hwm_kib: int | None = None,
    swap_kib: int = 0,
) -> Path:
    """Create an isolated synthetic /proc tree so memory_probe works identically on non-Linux hosts."""
    pdir = root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    tail = ["S"] + ["0"] * 18 + [str(int(start_ticks)), "0", "0"]
    (pdir / "stat").write_text(f"{pid} (python3) {' '.join(tail)}\n", encoding="utf-8")
    hwm = int(hwm_kib if hwm_kib is not None else rss_kib)
    (pdir / "status").write_text(
        f"Name:\tpython3\nPid:\t{pid}\nThreads:\t1\nVmRSS:\t{int(rss_kib)} kB\nVmHWM:\t{hwm} kB\n"
        f"VmSwap:\t{int(swap_kib)} kB\nRssAnon:\t{int(rss_kib // 2)} kB\n"
        f"RssFile:\t{int(rss_kib // 2)} kB\nRssShmem:\t0 kB\n",
        encoding="utf-8",
    )
    (pdir / "smaps_rollup").write_text(
        f"00000000-ffffffff ---p 00000000 00:00 0 [rollup]\n"
        f"Rss:\t{int(rss_kib)} kB\nPss:\t{int(rss_kib)} kB\n"
        f"Private_Dirty:\t{int(rss_kib // 2)} kB\nSwap:\t{int(swap_kib)} kB\n",
        encoding="utf-8",
    )
    (root / "meminfo").write_text(
        "MemTotal:       16384000 kB\nMemFree:         8192000 kB\n"
        "MemAvailable:   12000000 kB\nSwapTotal:       8192000 kB\nSwapFree:        8192000 kB\n",
        encoding="utf-8",
    )
    return root


def _collect_dir_manifest(
    root: Path,
    *,
    exclude_names: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute sorted relative-path SHA-256 and byte sizes under root."""
    excl = exclude_names or set()
    files: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return files
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".tmp"))
        dp = Path(dirpath)
        for fn in sorted(filenames):
            if fn.startswith(".tmp") or fn.startswith(".r2_") or fn.startswith(".runner.lock") or fn in excl:
                continue
            p = dp / fn
            if p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            sz = int(p.stat().st_size)
            files[rel] = {
                "sha256": sha256_file(p),
                "size": sz,
                "size_bytes": sz,
            }
    return dict(sorted(files.items()))


def _fixture_manifest_pair(loader_variant: str = "slim_deploy") -> tuple[dl.TensorManifest, dl.TensorManifest]:
    """Deterministic manifest pair for offline/fixture deploy_loader equivalence checks."""
    sig = {"freq_hz": [49.0, 64.0], "element_depth_m": [94.125, 99.75], "pair_indices": [[1, 1], [1, 2]]}
    grid_src = {"origin": "checkpoint", "locator": "range_grid_km", "sha256": "a" * 64}
    w_sha = ep.sha256_bytes(b"fixture-weight-tensor-v1")
    p_sha = ep.sha256_bytes(b"fixture-proto-tensor-v1")
    full = dl.TensorManifest(
        label="legacy_checkpoint",
        entries=(
            dl.TensorManifestEntry("backbone.weight", (16, 4), "float32", 256, persistent=True, role="parameter", sha256=w_sha),
            dl.TensorManifestEntry("mem_z", (32, 8), "float32", 1024, persistent=True, is_prototype=True, role="prototype", sha256=p_sha),
            dl.TensorManifestEntry("bn.num_batches_tracked", (), "int64", 8, persistent=True, role="training_counter", sha256=ep.sha256_bytes(b"cnt")),
        ),
        input_signature=sig,
        grid_source=grid_src,
        loader_variant="legacy_checkpoint",
    )
    slim = dl.TensorManifest(
        label=loader_variant,
        entries=(
            dl.TensorManifestEntry("backbone.weight", (16, 4), "float32", 256, persistent=True, role="parameter", sha256=w_sha),
            dl.TensorManifestEntry("mem_z", (32, 8), "float32", 1024, persistent=True, is_prototype=True, role="prototype", sha256=p_sha),
        ),
        input_signature=sig,
        grid_source=grid_src,
        loader_variant=loader_variant,
    )
    return full, slim


# ---------------------------------------------------------------------------
# R2 Isolated Worker Entrypoints
# ---------------------------------------------------------------------------


def _cuda_memory_snapshot(torch):
    torch.cuda.synchronize()
    return {"torch_cuda_allocated": int(torch.cuda.memory_allocated()),
            "torch_cuda_reserved": int(torch.cuda.memory_reserved()),
            "torch_cuda_allocated_peak": int(torch.cuda.max_memory_allocated()),
            "torch_cuda_reserved_peak": int(torch.cuda.max_memory_reserved()),
            "device_free": int(torch.cuda.mem_get_info()[0])}


def _worker_memory_startup(req: dict[str, Any]) -> dict[str, Any]:
    """R2 fresh single-backend memory & startup worker (memory_probe + deploy_loader + precision_audit).

    Strict R2 invariant: NEVER loads CPU and GPU in the same process. Distinguishes
    ``legacy_checkpoint`` vs ``slim_deploy`` vs ``trt_host`` vs ``reference`` explicitly.
    When ``local_sampler=False``, the parent process hosts ``LaunchHandshake`` and external
    ``ProcessMemorySampler`` BEFORE this child imports heavy frameworks.
    """
    out_dir = Path(req["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = str(req.get("kind") or "pilot")
    r2_id = str(req.get("r2_id") or "topic11-r2")
    plan_id = str(req.get("plan_id") or "plan-r2")
    mode = str(req.get("mode") or "15W")
    round_idx = int(req.get("round") or 1)
    backend = str(req.get("backend") or "cpu1")
    shell_kind = str(req.get("shell_kind") or backend)
    config_id = str(req.get("config_id") or (req.get("config_row") or {}).get("config_id") or "cpk_Q3_full")
    loader_variant = str(req.get("loader_variant") or "legacy_checkpoint")
    if loader_variant not in R2_LOADER_VARIANTS:
        raise ValueError(f"Unsupported loader_variant {loader_variant!r}; expected one of {R2_LOADER_VARIANTS}")
    fixture_mode = bool(req.get("fixture_mode", False))
    _enforce_no_formal_fixture(req, fixture_mode)
    virtual_clock = bool(req.get("virtual_clock", False))
    if str(req.get("execution_env") or "").lower() == "formal" and virtual_clock:
        raise ValueError("E_FORMAL_VIRTUAL_CLOCK_FORBIDDEN: virtual_clock=True is forbidden under execution_env='formal'")
    empty_shell = bool(req.get("empty_shell", config_id == "empty_shell"))
    post_exit_recheck = bool(req.get("post_exit_recheck", str(config_id).startswith("bartlett_")))
    observe_s = float(req.get("observe_s", 0.05 if fixture_mode else 0.0))
    steady_observe_s = float(req.get("steady_observe_s", 0.0))
    window_start = int(req.get("window_start", 0))
    window_count = int(req.get("window_count", 5))
    warmup_n = int(req.get("warmup_n", 0))
    warmup_min_s = float(req.get("warmup_min_s", 0.0))
    interval_ms = float(req.get("interval_ms", 20.0))

    tag = mp.EvidenceTag(kind=kind, r2_id=r2_id, plan_id=plan_id, host=platform.node() or "jetson")
    ident = _current_process_identity()
    pid = ident["pid"]
    launch_ns = time.monotonic_ns()

    phase_path = Path(req["phase_events_path"]).resolve() if req.get("phase_events_path") else (out_dir / "phase_events.jsonl")
    trace_csv = out_dir / "rss_trace.csv"
    handshake_dir = Path(req["handshake_dir"]).resolve() if req.get("handshake_dir") else (out_dir / "handshake")

    proc_root = Path(req["proc_root"]).resolve() if req.get("proc_root") else Path("/proc")
    sysfs_root = Path(req["sysfs_root"]).resolve() if req.get("sysfs_root") else Path("/sys")
    # External observers MUST bind the child's real /proc start ticks on Linux.
    synthetic_self = req.get("local_sampler", True) and not req.get("handshake_dir")
    if fixture_mode and (synthetic_self or not (proc_root / str(pid) / "stat").is_file()):
        proc_root = _create_synthetic_proc_root(out_dir / ".fixture_proc", pid, start_ticks=4242, rss_kib=65536)

    if not fixture_mode and not (proc_root / str(pid) / "stat").is_file():
        raise FileNotFoundError(
            f"E_PROC_UNREADABLE: {proc_root}/{pid}/stat does not exist for non-fixture memory_startup"
        )

    pre_observed: dict[str, Any] | None = None
    if post_exit_recheck and not fixture_mode and not req.get("pre_baseline"):
        pre_observed = _read_system_recovery_baseline(proc_root=proc_root, sysfs_root=sysfs_root)

    hs = mp.LaunchHandshake(handshake_dir)
    sampler: mp.ProcessMemorySampler | None = None
    owns_local_sampler = bool(req.get("local_sampler", fixture_mode or empty_shell))

    if owns_local_sampler:
        # Fail before the first read if the required recovery reference is
        # unavailable. Do not start a worker that cannot establish a baseline.
        if post_exit_recheck and not fixture_mode and not req.get("pre_baseline") and pre_observed is None:
            code = "E_MISSING_POST_EXIT_BASELINE"
            failed = {
                "status": "FAIL", "error_code": code, "config_id": config_id, "backend": backend,
                "n_rows": 0, "prediction_ok": False, "post_exit_recheck": True,
                "post_exit_recovery": {
                    "recovered": False, "pause_next_round": True, "error_code": code,
                    "failure_codes": [code], "reasons": ["Missing initial /proc/meminfo or thermal reading"],
                },
            }
            atomic_write_json(out_dir / "memory_startup_summary.json", failed)
            return failed
        st_ticks = mp.read_start_ticks(pid, proc_root=proc_root)
        sampler = mp.ProcessMemorySampler(
            pid,
            interval_ms=interval_ms,
            proc_root=proc_root,
            expected_start_ticks=st_ticks,
            phase_events_path=phase_path,
            tag=tag,
        )
        hs.signal_ready(pid=pid, start_ticks=st_ticks, proc_root=proc_root)
        hs.observer_attach_sampler(sampler, timeout_s=5.0)
        hs.wait_for_observer_attach(pid=pid, expected_start_ticks=st_ticks, timeout_s=5.0)
    elif req.get("handshake_dir"):
        ready_msg = hs.signal_ready(pid=pid, proc_root=proc_root)
        hs.wait_for_observer_attach(pid=pid, expected_start_ticks=ready_msg.get("start_ticks"), timeout_s=30.0)

    precision_info: dict[str, Any]
    loader_equiv: dict[str, Any] | None = None
    device_fields: dict[str, int | None] | None = None
    pred_ok = True
    payload_bytes: int | None = None
    predictions: list[dict[str, Any]] = []

    external_steady_hold = max(0.06, (interval_ms / 1000.0) * 3.0)

    with mp.PhaseReporter(phase_path, pid=pid, strict=True, evidence=tag) as reporter:
        reporter.emit("process_start", backend=backend, loader_variant=loader_variant, config_id=config_id)
        reporter.emit("interpreter_ready", shell_kind=shell_kind)
        if sampler is not None:
            sampler.sample_once(boundary_phase="interpreter_ready")
        elif fixture_mode:
            time.sleep(external_steady_hold)
        if fixture_mode:
            full_m, slim_m = _fixture_manifest_pair(loader_variant)
            if loader_variant == "slim_deploy":
                eq_rep = dl.compare_manifests(full_m, slim_m, allowed_missing={"bn.num_batches_tracked": "training_counter"})
                loader_equiv = eq_rep.as_dict()
                payload_bytes = sum(e.nbytes for e in slim_m.entries)
            elif empty_shell:
                payload_bytes = 0
            else:
                payload_bytes = sum(e.nbytes for e in full_m.entries)
            precision_info = {
                "api": pa.API_CPU_ONLY if backend.startswith("cpu") else pa.API_LEGACY,
                "torch_num_threads": 1 if backend == "cpu1" else 4,
                "torch_num_interop_threads": 1,
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "single_backend_enforced": True,
                "loaded_backends": [backend],
            }
            reporter.emit("ready_for_input", loader_variant=loader_variant, payload_bytes=payload_bytes)
            reporter.emit("first_window_start", window_idx=window_start)
            if sampler is not None:
                sampler.sample_once(boundary_phase="first_window_start")
            time.sleep(0.01 if not owns_local_sampler else 0.005)
            pred0 = round(3.5 + (window_start % 100) * 0.01, 6)
            reporter.emit("first_window_end", window_idx=window_start, pred_range_km=pred0)
            if not empty_shell:
                for i in range(max(1, window_count)):
                    k = (window_start + i) % WINDOW_COUNT
                    predictions.append(
                        {
                            "seq_idx": i,
                            "window_idx": k,
                            "pred_range_km": round(3.5 + (k % 100) * 0.01, 6),
                            "is_finite": 1,
                            "loader_variant": loader_variant,
                            "backend": backend,
                            "config_id": config_id,
                        }
                    )
            reporter.emit("steady_start", steady_windows=0 if empty_shell else max(1, window_count))
            if sampler is not None:
                sampler.sample_once(boundary_phase="steady_start")
            hold_s = (
                external_steady_hold
                if (virtual_clock or not owns_local_sampler)
                else (0.005 if owns_local_sampler else max(observe_s, steady_observe_s, external_steady_hold))
            )
            if not virtual_clock and not owns_local_sampler:
                hold_s = max(observe_s if empty_shell else steady_observe_s, external_steady_hold)
            time.sleep(hold_s)
            if not backend.startswith("cpu"):
                device_fields = {
                    "torch_cuda_allocated_peak": 32 * 1024 * 1024,
                    "torch_cuda_reserved_peak": 64 * 1024 * 1024,
                }
                if backend.startswith("trt") or shell_kind == "trt_shell":
                    device_fields["trt_context_requested"] = 16 * 1024 * 1024
        elif empty_shell:
            # Real non-fixture empty shell: imports ONLY the requested stack after LaunchHandshake!
            payload_bytes = 0
            if shell_kind == "cpu_shell":
                import torch

                cuda_available = bool(torch.cuda.is_available())
                reporter.emit("framework_import", framework="torch_cpu", torch_version=torch.__version__,
                              CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"), cuda_available=cuda_available)
                if cuda_available or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
                    raise RuntimeError("E_GPU_VISIBLE_IN_CPU_SHELL: CUDA must be masked and unavailable in cpu_shell!")
                prec_rec = pa.read_effective_precision(
                    torch,
                    pa.API_CPU_ONLY,
                    process_role="empty_shell_cpu",
                    pid=pid,
                    interfaces_used=(pa.API_CPU_ONLY,),
                    env={k: os.environ.get(k) for k in pa.ENV_OVERRIDE_KEYS},
                )
                precision_info = {
                    "api": pa.API_CPU_ONLY,
                    "torch_version": torch.__version__,
                    "torch_num_threads": int(torch.get_num_threads()),
                    "torch_num_interop_threads": int(torch.get_num_interop_threads()),
                    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                    "precision_record": prec_rec.to_dict(),
                    "single_backend_enforced": True,
                    "loaded_backends": [shell_kind],
                }
            elif shell_kind == "gpu_shell":
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError("E_CUDA_UNAVAILABLE: CUDA unavailable for gpu_shell; CPU fallback forbidden")
                reporter.emit("framework_import", framework="torch_cuda", torch_version=torch.__version__)
                torch.cuda.init()
                reporter.emit("device_init", device="cuda:0")
                from scripts.remote_workflow.edge_benchmark.export_wrappers import disable_tf32_ieee

                precision_info = {
                    **disable_tf32_ieee(process_role="empty_shell_gpu"),
                    "single_backend_enforced": True,
                    "loaded_backends": [shell_kind],
                }
                device_fields = {
                    "torch_cuda_allocated_peak": int(torch.cuda.max_memory_allocated()),
                    "torch_cuda_reserved_peak": int(torch.cuda.max_memory_reserved()),
                }
            elif shell_kind == "trt_shell":
                import tensorrt as trt  # type: ignore

                reporter.emit("framework_import", framework="tensorrt", tensorrt_version=str(getattr(trt, "__version__", "unknown")))
                _logger = trt.Logger(trt.Logger.WARNING)
                _rt = trt.Runtime(_logger)
                if _rt is None:
                    raise RuntimeError("E_TRT_RUNTIME: TensorRT runtime creation failed")
                reporter.emit("device_init", runtime="tensorrt")
                precision_info = {
                    "api": "tensorrt_shell",
                    "tensorrt_version": str(getattr(trt, "__version__", "unknown")),
                    "single_backend_enforced": True,
                    "loaded_backends": [shell_kind],
                }
                # No engine or execution context in this control. Keep the runtime
                # and its logger alive through the observation and final RSS read.
                device_fields = {"trt_context_requested": None}
            else:
                precision_info = {
                    "api": pa.API_CPU_ONLY,
                    "torch_num_threads": None,
                    "torch_num_interop_threads": None,
                    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                    "single_backend_enforced": True,
                    "loaded_backends": [backend],
                }
            reporter.emit("ready_for_input", loader_variant=loader_variant, payload_bytes=0)
            reporter.emit("first_window_start", window_idx=0)
            if sampler is not None:
                sampler.sample_once(boundary_phase="first_window_start")
            reporter.emit("first_window_end", window_idx=0)
            reporter.emit("steady_start", steady_windows=0)
            if sampler is not None:
                sampler.sample_once(boundary_phase="steady_start")
            hold_s = external_steady_hold if virtual_clock else max(observe_s, external_steady_hold if not owns_local_sampler else 0.0)
            if hold_s > 0.0:
                time.sleep(hold_s)
        else:
            bundle_dir = _require_valid_bundle_dir(req)
            row = _resolve_config_row(req, bundle_dir, config_id)
            slim_p = req.get("slim_payload_path")
            if loader_variant == "slim_deploy":
                if not slim_p or not Path(str(slim_p)).is_file():
                    raise FileNotFoundError(
                        f"E_MISSING_SLIM_PAYLOAD: loader_variant='slim_deploy' requires slim_payload_path (got {slim_p!r})"
                    )
            if backend.startswith("trt_") or loader_variant == "trt_host":
                if not req.get("engine_path") or not Path(str(req["engine_path"])).is_file():
                    raise FileNotFoundError(
                        f"E_MISSING_TRT_ENGINE: backend={backend!r}/loader={loader_variant!r} requires existing engine_path"
                    )
            import numpy as np
            import torch

            reporter.emit("framework_import", framework="torch", torch_version=torch.__version__)
            art_path = bundle_dir / row["artifact_relpath"]
            if loader_variant == "trt_host":
                payload_bytes = Path(req["engine_path"]).stat().st_size
            elif loader_variant == "slim_deploy":
                payload_bytes = Path(str(slim_p)).stat().st_size
            else:
                payload_bytes = int(art_path.stat().st_size) if art_path.is_file() else None

            ctx = _load_config_runner(
                row,
                bundle_dir,
                backend,
                engine_path=req.get("engine_path"),
                engine_sha256=req.get("engine_sha256"),
                loader_variant=loader_variant,
                slim_payload_path=slim_p,
            )
            if loader_variant == "slim_deploy":
                # Reuse the verified loader's provenance. Deserializing twice biases startup RSS.
                meta = ctx["asset"].raw_checkpoint
                loader_equiv = {
                    "PASS": True,
                    "loader_version": meta["loader_version"],
                    "verified_sha256": True,
                    "slim_payload_sha256": meta["slim_file_sha256"],
                    "source_checkpoint_sha256": meta["source_checkpoint_sha256"],
                }
            precision_info = {
                **dict(ctx["fp32_info"]),
                "single_backend_enforced": True,
                "loaded_backends": [backend],
            }
            pressure = np.load(bundle_dir / "supplementary" / "s5_pressure_3598_4306_f64.npy", mmap_mode="r")
            reporter.emit("ready_for_input", loader_variant=loader_variant, payload_bytes=payload_bytes)

            # Cold output first. process_buffer_window fills all Q3 snapshots on an empty ring.
            ctx["frontend"].reset()
            cuda_worker = ctx["device"].type == "cuda"
            if cuda_worker:
                reporter.emit("x_device_ready", **_cuda_memory_snapshot(torch))
            reporter.emit("first_window_start", window_idx=window_start)
            out0 = _infer_one_window(ctx, pressure, window_start)
            p0_val = float(out0["pred_range_km"])
            pred_ok = bool(math.isfinite(p0_val))
            predictions.append(
                {
                    "seq_idx": 0,
                    "window_idx": window_start,
                    "pred_range_km": p0_val,
                    "is_finite": 1 if math.isfinite(p0_val) else 0,
                    "loader_variant": loader_variant,
                    "backend": backend,
                    "config_id": config_id,
                }
            )
            reporter.emit("first_window_end", window_idx=window_start, pred_range_km=p0_val)
            n_steady = max(1, window_count)
            if cuda_worker:
                reporter.emit("x_device_first", **_cuda_memory_snapshot(torch))
            ctx["frontend"].reset()
            reporter.emit("x_warmup_start")
            w_t0, w_i = time.monotonic(), 0
            while w_i < warmup_n or (not virtual_clock and time.monotonic() - w_t0 < warmup_min_s):
                _infer_one_window(ctx, pressure, (window_start + w_i) % WINDOW_COUNT)
                w_i += 1
            reporter.emit("x_warmup_end", windows=w_i)
            ctx["frontend"].reset()
            if ctx["frontend_kind"] == "q3_scm":
                ctx["frontend"].process_buffer_window(pressure, window_start)
            if cuda_worker:
                reporter.emit("x_device_warm", **_cuda_memory_snapshot(torch))
            reporter.emit("steady_start", steady_windows=n_steady - 1)
            t_steady0 = time.monotonic()
            for i in range(1, n_steady):
                k = (window_start + i) % WINDOW_COUNT
                if k == 0 and ctx["frontend_kind"] == "q3_scm":
                    from scripts.remote_workflow.edge_benchmark.streaming_frontends import slice_bounds_local

                    ctx["frontend"].reset()
                    s0, e0 = slice_bounds_local("q3_scm", 0)
                    ctx["frontend"].prefill_15_snapshots(pressure[:, s0:e0], window_idx=0)
                reporter.emit("x_predict_start", seq_idx=i, window_idx=k)
                out_k = _infer_one_window(ctx, pressure, k)
                reporter.emit("x_predict_end", seq_idx=i, window_idx=k)
                pk = float(out_k["pred_range_km"])
                if not math.isfinite(pk):
                    pred_ok = False
                predictions.append(
                    {
                        "seq_idx": i,
                        "window_idx": k,
                        "pred_range_km": pk,
                        "is_finite": 1 if math.isfinite(pk) else 0,
                        "loader_variant": loader_variant,
                        "backend": backend,
                        "config_id": config_id,
                    }
                )
            # Keep the fixed window count and observation duration. Mark any
            # residual wait explicitly so active and idle samples remain separable.
            reporter.emit("x_active_end")
            rem_hold = (
                external_steady_hold
                if virtual_clock
                else max(0.0, steady_observe_s - (time.monotonic() - t_steady0))
            )
            if rem_hold > 0.0:
                time.sleep(rem_hold)
            if cuda_worker:
                device_fields = _cuda_memory_snapshot(torch)
                reporter.emit("x_device_end", **device_fields)
                if ctx.get("trt_context_requested_bytes") is not None:
                    device_fields["trt_context_requested"] = int(ctx["trt_context_requested_bytes"])

        if sampler is not None:
            # Trigger final boundary ack cleanly when sampling locally
            final_ack = mp.final_ack_path_for(phase_path)
            sampler.sample_once(boundary_phase="pre_exit", final=True)
            atomic_write_json(final_ack, {"pid": pid, "ack_utc": utc_now_iso()})
        if not empty_shell and not fixture_mode:
            precision_info.update(process_identity=ident, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"))
        if empty_shell and not fixture_mode:
            precision_info.update(process_identity=ident, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"))
            if shell_kind == "cpu_shell":
                precision_info["cuda_available"] = cuda_available
            elif shell_kind == "trt_shell":
                precision_info["runtime_alive_at_pre_exit"] = _rt is not None
        reporter.pre_exit(ack_timeout_s=0.2 if owns_local_sampler else 5.0)
        if empty_shell and not fixture_mode and shell_kind == "trt_shell":
            del _rt

    rss_rows: list[dict[str, Any]] = []
    if sampler is not None:
        rss_rows = sampler.stop(final_read=False)
        sampler.write_trace_csv(trace_csv)

    events, _corrupt = mp.load_phase_events(phase_path)
    analysis = (
        mp.analyze_trace(
            rss_rows,
            events,
            requested_interval_ms=interval_ms,
            expected_pid=pid,
            expected_start_ticks=st_ticks,
        )
        if rss_rows
        else {"status": "OBSERVER_EXTERNAL", "n_rows": 0, "phase_durations_ms": mp.phase_durations_ms(events)}
    )

    recovery_check: dict[str, Any] | None = None
    if post_exit_recheck:
        if fixture_mode:
            pre_b = dict(
                req.get("pre_baseline")
                or {"mem_available_bytes": 12000 * 1024 * 1024, "tj_c": 41.0, "swap_free_bytes": 8000 * 1024 * 1024}
            )
            post_b = dict(
                req.get("post_baseline")
                or {"mem_available_bytes": 11996 * 1024 * 1024, "tj_c": 41.5, "swap_free_bytes": 8000 * 1024 * 1024}
            )
            recovery_check = mp.check_post_exit_recovery(pre_b, post_b)
        else:
            post_observed = (
                dict(req["post_baseline"])
                if isinstance(req.get("post_baseline"), Mapping)
                else _read_system_recovery_baseline(proc_root=proc_root, sysfs_root=sysfs_root)
            )
            pre_b_real = dict(req["pre_baseline"]) if isinstance(req.get("pre_baseline"), Mapping) else pre_observed
            if pre_b_real is None or post_observed is None:
                recovery_check = {
                    "recovered": False,
                    "pause_next_round": True,
                    "error_code": "E_MISSING_POST_EXIT_BASELINE",
                    "failure_codes": ["E_MISSING_POST_EXIT_BASELINE"],
                    "reasons": [
                        "Real /proc/meminfo or thermal zone unreadable and no explicit caller-observed "
                        "pre_baseline/post_baseline supplied; refusing to fabricate baselines"
                    ],
                }
            else:
                recovery_check = mp.check_post_exit_recovery(pre_b_real, post_observed)

    has_samples = isinstance(analysis, Mapping) and int(analysis.get("n_rows", 0)) > 0
    st_ticks_val = ident["start_ticks"] if isinstance(ident["start_ticks"], int) else None
    row_rec = mp.memory_startup_row(
        tag=tag,
        power_mode=mode,
        round_index=round_idx,
        backend=backend,
        config_id=config_id,
        pid=pid,
        start_ticks=st_ticks_val,
        exit_code=0,
        analysis=analysis if has_samples else {},
        phase_events=events,
        row_type="empty_shell_control" if empty_shell else "asset",
        loader_variant=loader_variant,
        launch_t_mono_ns=launch_ns,
        payload_file_bytes=payload_bytes,
        device_fields=device_fields,
        ru_maxrss_crosscheck_bytes=mp.ru_maxrss_bytes(),
        prediction_ok=pred_ok,
        rss_trace_sha256=sha256_file(trace_csv) if trace_csv.is_file() else None,
        phase_events_sha256=sha256_file(phase_path) if phase_path.is_file() else None,
    )
    local_sampling_ok = (not owns_local_sampler) or (has_samples and bool(analysis.get("ok", False)))
    overall_ok = pred_ok and local_sampling_ok and (recovery_check is None or recovery_check.get("recovered", True))
    error_code_out: str | None = None
    if owns_local_sampler and not has_samples:
        error_code_out = "E_NO_MEMORY_SAMPLES"
    elif recovery_check is not None and not recovery_check.get("recovered", True):
        error_code_out = str(recovery_check.get("error_code") or "E_POST_EXIT_RECOVERY_FAILED")

    summary_path = out_dir / "memory_startup_summary.json"
    out_doc: dict[str, Any] = {
        "status": "PASS" if overall_ok else "FAIL",
        "config_id": config_id,
        "backend": backend,
        "shell_kind": shell_kind,
        "loader_variant": loader_variant,
        "single_backend_enforced": True,
        "post_exit_recheck": post_exit_recheck,
        "post_exit_recovery": recovery_check,
        "precision_info": precision_info,
        "loader_equivalence": loader_equiv,
        "device_fields": device_fields,
        "payload_bytes": payload_bytes,
        "prediction_ok": pred_ok,
        "predictions": predictions,
        "n_rows": int(analysis.get("n_rows", 0)) if isinstance(analysis, Mapping) else 0,
        "memory_startup_row": row_rec,
        "phase_durations_ms": mp.phase_durations_ms(events),
        "ru_maxrss_bytes": mp.ru_maxrss_bytes(),
        "file_sha256s": {
            "phase_events.jsonl": sha256_file(phase_path),
            **({"rss_trace.csv": sha256_file(trace_csv)} if trace_csv.is_file() else {}),
        },
    }
    if error_code_out:
        out_doc["error_code"] = error_code_out
    atomic_write_json(summary_path, out_doc)
    out_doc["file_sha256s"]["memory_startup_summary.json"] = sha256_file(summary_path)
    return out_doc


def _worker_gpu_pulse(req: dict[str, Any]) -> dict[str, Any]:
    """R2 GPU/CPU pulse calibration worker using memory_probe.PulseCalibrator + TorchCudaGpuPulseAdapter."""
    out_dir = Path(req["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fixture_mode = bool(req.get("fixture_mode", False))
    _enforce_no_formal_fixture(req, fixture_mode)
    virtual_clock = bool(req.get("virtual_clock", False))
    cpu_mib = float(req.get("cpu_size_mib", 128))
    gpu_mib = float(req.get("gpu_size_mib", 256))
    hold_ms_grid = tuple(int(v) for v in req.get("hold_ms_grid", (20, 50, 200)))
    repeats = int(req.get("repeats", 3))
    intervals_ms = tuple(float(v) for v in req.get("intervals_ms", (10, 20, 50)))

    # Optional parent-hosted external sampler LaunchHandshake BEFORE importing torch
    pid = os.getpid()
    proc_root = Path(req["proc_root"]).resolve() if req.get("proc_root") else Path("/proc")
    phase_path = Path(req["phase_events_path"]).resolve() if req.get("phase_events_path") else None
    if req.get("handshake_dir"):
        hs = mp.LaunchHandshake(Path(str(req["handshake_dir"])).resolve())
        ready_msg = hs.signal_ready(pid=pid, proc_root=proc_root)
        hs.wait_for_observer_attach(pid=pid, expected_start_ticks=ready_msg.get("start_ticks"), timeout_s=30.0)

    calibrator = mp.PulseCalibrator(
        cpu_size_mib=cpu_mib,
        gpu_size_mib=gpu_mib,
        hold_ms_grid=hold_ms_grid,
        repeats=repeats,
        intervals_ms=intervals_ms,
    )
    adapter_kind = str(req.get("adapter_kind") or ("simulated" if fixture_mode else "torch_cuda"))
    if not fixture_mode and adapter_kind == "simulated":
        raise ValueError("E_SIMULATED_ADAPTER_FORBIDDEN: simulated GPU pulse adapter requires fixture_mode=True")

    def _run_body(reporter: mp.PhaseReporter | None) -> dict[str, Any]:
        if reporter is not None:
            reporter.emit("process_start", adapter_kind=adapter_kind, gpu_size_mib=gpu_mib)
        if adapter_kind == "simulated":
            adapter: Any = mp.SimulatedGpuPulseAdapter(
                available=bool(req.get("gpu_available", True)),
                leak_bytes_on_release=int(req.get("leak_bytes_on_release", 0)),
            )
            sleep_fn = (lambda _s: None) if (fixture_mode or virtual_clock) else time.sleep
        else:
            adapter = mp.TorchCudaGpuPulseAdapter(device=str(req.get("device", "cuda:0")))
            if not adapter.is_available():
                report_path = out_dir / "gpu_pulse_calibration.json"
                fail_doc = {
                    "status": "FAIL",
                    "error_code": "E_CUDA_UNAVAILABLE",
                    "error": "CUDA unavailable for non-fixture TorchCudaGpuPulseAdapter; refusing simulated fallback",
                    "adapter_kind": adapter_kind,
                    "cpu_size_mib": cpu_mib,
                    "gpu_size_mib": gpu_mib,
                    "device_info": adapter.device_info(),
                    "gpu_pulses": [],
                    "summary": {"status": "FAIL", "failure_codes": ["E_CUDA_UNAVAILABLE"]},
                }
                atomic_write_json(report_path, fail_doc)
                fail_doc["file_sha256s"] = {"gpu_pulse_calibration.json": sha256_file(report_path)}
                return fail_doc
            sleep_fn = (lambda _s: None) if virtual_clock else time.sleep

        if reporter is not None:
            reporter.emit("ready_for_input", adapter_kind=adapter_kind)
            # Ensure parent external sampler captures baseline rows before pulses
            time.sleep(0.03)
        raw_gpu_records: list[dict[str, Any]] = []
        gpu_results: list[dict[str, Any]] = []
        for spec in calibrator.gpu_specs():
            rec = calibrator.run_gpu_pulse(
                spec,
                adapter=adapter,
                phase_reporter=reporter,
                sleep_fn=sleep_fn,
                clear_cache=True,
            )
            raw_gpu_records.append(rec)
            ev = calibrator.evaluate_gpu_pulse(rec, expected_spec=spec)
            gpu_results.append({**rec, "evaluation": ev})
        if reporter is not None:
            time.sleep(0.03)

        summary = calibrator.summarize_gpu_pulses(raw_gpu_records)
        report_path = out_dir / "gpu_pulse_calibration.json"
        out_doc = {
            "status": "PASS" if summary.get("status") == "PASS" else "FAIL",
            "worker_pid": pid,
            "adapter_kind": adapter_kind,
            "cpu_size_mib": cpu_mib,
            "gpu_size_mib": gpu_mib,
            "hold_ms_grid": list(hold_ms_grid),
            "repeats": repeats,
            "device_info": adapter.device_info(),
            "gpu_pulses": gpu_results,
            "summary": summary,
        }
        atomic_write_json(report_path, out_doc)
        out_doc["file_sha256s"] = {"gpu_pulse_calibration.json": sha256_file(report_path)}
        return out_doc

    if phase_path is not None:
        with mp.PhaseReporter(phase_path, pid=pid, strict=True) as reporter:
            res_doc = _run_body(reporter)
            reporter.pre_exit(ack_timeout_s=5.0)
        return res_doc
    return _run_body(None)


def _record_pilot_q3_inputs(
    out_dir: Path, pressure: Any, indices: Sequence[int], inputs: Sequence[Any],
) -> dict[str, Any]:
    """Compare the actual P0 CPU inputs with a fresh 17-snapshot reduction per window."""
    import numpy as np

    from scripts.remote_workflow.edge_benchmark import streaming_frontends as sf

    if not indices or len(indices) != len(inputs):
        raise ValueError("E_Q3_CAPTURE_COUNT: missing functional inputs")
    ring = np.stack(inputs)
    if ring.shape != (len(indices), 1, 2, 231, 64) or ring.dtype != np.float32:
        raise ValueError(f"E_Q3_CAPTURE_SHAPE: {ring.shape}, {ring.dtype}")
    cold = sf.Q3ScmFrontend()
    refs = []
    for k in indices:
        start, end = sf.slice_bounds_local("q3_scm", k)
        refs.append(cold.cold_start_9s(pressure[:, start:end], window_idx=k))
    reference = np.stack(refs)
    raw_path = out_dir / "q3_inputs.npz"
    with io.BytesIO() as buf:
        np.savez(buf, window_indices=np.asarray(indices, dtype=np.int64), ring=ring, cold=reference)
        atomic_write_bytes(raw_path, buf.getvalue())
    transitions = ["init", *tcore.classify_transitions(indices, WINDOW_COUNT)]
    steps = [
        {"step": i, "window_idx": k, "prev_window_idx": indices[i - 1] if i else None,
         "transition": transitions[i], "ulp": sf._float32_ulp_distance(ring[i], reference[i]),
         "max_abs_diff": float(np.max(np.abs(ring[i].astype(np.float64) - reference[i])))}
        for i, k in enumerate(indices)
    ]
    maximum = max(step["ulp"] for step in steps)
    return {
        "comparison_scope": "same_environment_ring_vs_cold",
        "sequence": list(indices), "num_steps": len(steps), "steps": steps,
        "tested_last_window": WINDOW_COUNT - 1 in indices,
        "tested_wraparound": "wrap" in transitions,
        "tested_699_to_0_wraparound": "wrap" in transitions,
        "tested_jump": "jump" in transitions,
        "max_ulp": maximum, "max_abs_diff": max(step["max_abs_diff"] for step in steps),
        "q3_inputs_sha256": sha256_file(raw_path), "status": "PASS" if maximum <= 1 else "FAIL",
    }


def _worker_r2_latency(req: dict[str, Any]) -> dict[str, Any]:
    """R2 pure-latency worker using timing_core.WindowTimer (integer ns hot loop, CSV outside loop).

    Defaults to ``observer="off"`` (no telemetry overhead during pure latency), with optional
    ``observer="on"`` launching an independent external ``TelemetryCollectorHandle`` process.
    """
    out_dir = Path(req["attempt_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = str(req.get("kind") or "run")
    r2_id = str(req.get("r2_id") or "topic11-r2")
    plan_id = str(req.get("plan_id") or "plan-r2")
    backend = str(req.get("backend") or "cpu1")
    loader_variant = str(req.get("loader_variant") or "legacy_checkpoint")
    observer = str(req.get("observer") or "off")
    if observer not in ("off", "on"):
        raise ValueError(f"observer must be 'off' or 'on', got {observer!r}")
    fixture_mode = bool(req.get("fixture_mode", False))
    _enforce_no_formal_fixture(req, fixture_mode)
    virtual_clock = bool(req.get("virtual_clock", False))
    if str(req.get("execution_env") or "").lower() == "formal" and virtual_clock:
        raise ValueError("E_FORMAL_VIRTUAL_CLOCK_FORBIDDEN: virtual_clock=True is forbidden under execution_env='formal'")
    vclock: pe.VirtualExecutionClock | None = (
        pe.VirtualExecutionClock(start_ns=int(req["virtual_start_ns"]) if req.get("virtual_start_ns") is not None else None)
        if virtual_clock
        else None
    )

    selected_indices: list[int] = [int(i) for i in req.get("window_indices", list(range(10 if fixture_mode else WINDOW_COUNT)))]
    warmup_n = int(req.get("warmup_n", 2 if fixture_mode else 100))
    warmup_min_s = float(req.get("warmup_min_s", 0.0))
    func_seq_len = int(req.get("functional_sequence_len") or 0)
    check_q3_ring = bool(req.get("check_q3_ring_1ulp", False))

    sysfs_root = Path(req["sysfs_root"]).resolve() if req.get("sysfs_root") else (
        _create_synthetic_sysfs(out_dir / ".fixture_sysfs") if fixture_mode else Path("/sys")
    )
    if not fixture_mode and observer == "on" and not discover_ina3221_sensors(sysfs_root).get("found"):
        raise FileNotFoundError(f"E_MISSING_SYSFS: INA3221 sensors not found under {sysfs_root}")
    tel_dir = out_dir / "telemetry"
    tel_dir.mkdir(parents=True, exist_ok=True)
    interval_s = float(req.get("telemetry_interval_s", 0.05 if fixture_mode else 0.2))
    spec = tc.SamplerSpec(
        kind=kind,
        r2_id=r2_id,
        plan_id=plan_id,
        interval_s=interval_s,
        max_gap_s=max(interval_s * 3.0, 0.5),
        output_csv=str((tel_dir / "samples.csv").resolve()),
        ready_path=str((tel_dir / "ready.json").resolve()),
        stop_path=str((tel_dir / "stop.flag").resolve()),
        done_path=str((tel_dir / "done.json").resolve()),
        parent_pid=os.getpid(),
        sysfs_root=str(sysfs_root.resolve()),
        handshake_timeout_s=10.0,
        max_runtime_s=3600.0,
    )

    handle = tc.TelemetryCollectorHandle(spec, observer="off" if vclock is not None else observer)
    start_res = handle.start()
    warmup_executed = 0
    warmup_bounds = []
    q3_func_res: dict[str, Any] | None = None
    functional_inputs: list[Any] | None = None
    worker_status = "PASS"
    func_run_val: dict[str, Any] | None = None
    try:
        ctx: dict[str, Any] | None = None
        pressure: Any = None
        fp32_info: dict[str, Any]
        is_cuda = False
        first_window = int(selected_indices[0]) if selected_indices else 0
        if not fixture_mode:
            if isinstance(req.get("_runner_ctx"), Mapping):
                ctx = dict(req["_runner_ctx"])
                pressure = req.get("_pressure")
                fp32_info = dict(ctx.get("fp32_info") or {"api": pa.API_CPU_ONLY})
                is_cuda = bool(ctx.get("is_cuda", False))
            else:
                bundle_dir = _require_valid_bundle_dir(req)
                row = _resolve_config_row(req, bundle_dir)
                import numpy as np

                pressure = np.load(bundle_dir / "supplementary" / "s5_pressure_3598_4306_f64.npy", mmap_mode="r")
                if func_seq_len > 0 and check_q3_ring and str(row.get("protocol", "")).upper() == "Q3":
                    if kind == "pilot" and backend == "cpu1":
                        functional_inputs = []
                    else:
                        from scripts.remote_workflow.edge_benchmark.streaming_frontends import verify_q3_functional_sequence

                        q3_func_res = verify_q3_functional_sequence(pressure, sequence=selected_indices[:func_seq_len])
                ctx = _load_config_runner(
                    row,
                    bundle_dir,
                    backend,
                    engine_path=req.get("engine_path"),
                    engine_sha256=req.get("engine_sha256"),
                    loader_variant=loader_variant,
                    slim_payload_path=req.get("slim_payload_path"),
                )
                fp32_info = dict(ctx["fp32_info"])
                is_cuda = ctx["device"].type == "cuda"
                if functional_inputs is not None:
                    if (is_cuda or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
                            or fp32_info["torch_num_threads"] != 1 or fp32_info["torch_num_interop_threads"] != 1):
                        raise RuntimeError("E_PILOT_CPU1: expected one CPU thread and masked CUDA")
                    asset = ctx["asset"]
                    worker_info = {
                        "process_identity": _current_process_identity(), "fp32_info": fp32_info,
                        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "config_id": asset.config_id, "model": asset.model_key, "run_id": row["run_id"],
                        "loader_variant": loader_variant, "backend": backend,
                        "checkpoint_sha256": asset.artifact_sha256, "input_signature": asset.input_signature,
                        "input_normalized_per_sample": asset.raw_checkpoint["input_normalized_per_sample"],
                        "target_mean_km": asset.target_mean_km, "target_std_km": asset.target_std_km,
                        "pressure_sha256": sha256_file(bundle_dir / "supplementary" / "s5_pressure_3598_4306_f64.npy"),
                    }
                    atomic_write_json(out_dir / "functional_worker.json", worker_info)
                    if not isinstance(worker_info["process_identity"]["start_ticks"], int):
                        raise RuntimeError("E_PILOT_CPU1: missing worker start_ticks")
                ctx["frontend"].reset()
                w_i = 0
                warm_elapsed_ns = 0
                while w_i < warmup_n or warm_elapsed_ns < round(warmup_min_s * 1e9):
                    before = time.monotonic_ns()
                    if w_i == 0:
                        first_before = before
                    _ = _infer_one_window(ctx, pressure, (first_window + w_i) % WINDOW_COUNT)
                    after = time.monotonic_ns()
                    if req.get("record_warmup_trajectory"):
                        warmup_bounds.append([before, after])
                    warm_elapsed_ns = after - first_before
                    w_i += 1
                    if vclock is not None and w_i >= warmup_n:
                        break
                warmup_executed = w_i
                ctx["frontend"].reset()
                if ctx["frontend_kind"] == "q3_scm":
                    from scripts.remote_workflow.edge_benchmark.streaming_frontends import slice_bounds_local

                    s0, e0 = slice_bounds_local("q3_scm", first_window)
                    ctx["frontend"].prefill_15_snapshots(pressure[:, s0:e0], window_idx=first_window)
        else:
            fp32_info = {
                "api": pa.API_CPU_ONLY if backend.startswith("cpu") else pa.API_LEGACY,
                "torch_num_threads": 1 if backend == "cpu1" else 4,
                "torch_num_interop_threads": 1,
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            }
            if vclock is not None:
                # Honor warmup_n and warmup_min_s on virtual clock
                w_start_s = vclock.monotonic()
                w_i = 0
                while w_i < warmup_n or (vclock.monotonic() - w_start_s) < warmup_min_s:
                    vclock.advance_ns(2_500_000)
                    w_i += 1
                warmup_executed = w_i
            else:
                warmup_executed = warmup_n

        stages = ("A",) if is_cuda else ("A", "B", "C")
        if vclock is not None:
            virtual_now = vclock.now_ns
            timer = tcore.WindowTimer(
                capacity=max(1, len(selected_indices)),
                stages=stages,
                clock_ns=virtual_now,
                mono_ns=virtual_now,
                shared_boundaries=True,
                window_count=WINDOW_COUNT,
            )
        else:
            timer = tcore.WindowTimer(capacity=max(1, len(selected_indices)), stages=stages,
                                      window_count=WINDOW_COUNT)
        timer.install_gc_hook()
        try:
            if fixture_mode:
                obs_bump_ns = 12_000 if observer == "on" else 0
                for seq_i, k in enumerate(selected_indices):
                    if vclock is not None:
                        vclock.advance_ns(50_000)
                    timer.begin_window(k)
                    _acc = (k * 31 + seq_i * 7 + 11) % 97
                    if vclock is not None:
                        vclock.advance_ns(600_000 + _acc * 500)
                    timer.mark("A")
                    if vclock is not None:
                        vclock.advance_ns(300_000 + _acc * 200)
                    timer.mark("B")
                    if vclock is not None:
                        vclock.advance_ns(1_400_000 + _acc * 800 + obs_bump_ns)
                    timer.mark("C")
                    if vclock is not None:
                        vclock.advance_ns(10_000)
                    timer.end_window(
                        pred_range_km=3.0 + (k % 100) * 0.01 + _acc * 1.0e-6,
                        window_center_s=FIRST_WINDOW_CENTER_S + k,
                    )
            else:
                assert ctx is not None
                for k in selected_indices:
                    _infer_one_window_timed(ctx, pressure, k, timer, functional_inputs=functional_inputs)
        finally:
            timer.remove_gc_hook()

        result = timer.finalize()
        if functional_inputs is not None:
            q3_func_res = _record_pilot_q3_inputs(out_dir, pressure, result.win_idx, functional_inputs)
            q3_func_res["worker_sha256"] = sha256_file(out_dir / "functional_worker.json")
            if (q3_func_res["status"] != "PASS" or list(result.win_idx) != selected_indices or not result.pred_range_km
                    or any(v is None or not math.isfinite(v) for v in result.pred_range_km)):
                worker_status = "FAIL"
        if func_seq_len > 0 and result.n >= func_seq_len:
            prefix_seq = result.win_idx[:func_seq_len]
            prefix_wraps = [i for i, f in enumerate(result.wrap_flags(window_count=WINDOW_COUNT)[:func_seq_len]) if f]
            func_run_val = tcore.validate_functional_sequence(
                prefix_seq, wrap_events=prefix_wraps, window_count=WINDOW_COUNT
            )
        if observer == "on" and vclock is None:
            # Allow external collector process to record at least 2 samples past loop completion
            time.sleep(min(max(interval_s * 2.5, 0.12), 0.3))
    finally:
        stop_res = handle.stop()

    # Strictly OUTSIDE the timed hot loop: format CSV/events/meta via timing_core.write_outputs
    timing_meta = tcore.write_outputs(
        out_dir,
        result,
        kind=kind,
        r2_id=r2_id,
        plan_id=plan_id,
        expected_windows=len(selected_indices),
        deadline_ms=REALTIME_DEADLINE_MS,
        extra={
            "backend": backend,
            "loader_variant": loader_variant,
            "observer": observer,
            "telemetry_status": stop_res.status,
            "warmup_executed": warmup_executed,
        },
        extended=True,
    )
    summary = tcore.latency_summary(result.wall_ms())
    tel_analysis: dict[str, Any] | str = tc.NOT_COLLECTED
    file_shas: dict[str, str] = {}
    for fname in ("per_window.csv", "events.jsonl", "timing.done.json"):
        fp = out_dir / fname
        if fp.is_file():
            file_shas[fname] = sha256_file(fp)
    if observer == "on" and stop_res.samples_path and Path(stop_res.samples_path).is_file():
        tel_analysis = tc.analyze_samples(stop_res.samples_path, requested_interval_s=interval_s)
        file_shas["telemetry/samples.csv"] = sha256_file(Path(stop_res.samples_path))

    return {
        "status": worker_status,
        "worker_pid": os.getpid(),
        "backend": backend,
        "loader_variant": loader_variant,
        "observer": observer,
        "warmup_executed": warmup_executed,
        "warmup_bounds_ns": warmup_bounds,
        "start_ticks": _current_process_identity()["start_ticks"],
        "precision_info": fp32_info,
        "telemetry_start_status": start_res.status,
        "telemetry_status": stop_res.status,
        "telemetry_analysis": tel_analysis,
        "n_win": result.n,
        "mean_wall_ms": summary["mean_ms"],
        "median_wall_ms": summary["median_ms"],
        "p95_wall_ms": summary["p95_ms"],
        "p99_wall_ms": summary["p99_ms"],
        "max_wall_ms": summary["max_ms"],
        "overrun_count": sum(1 for w in result.wall_ms() if tcore.is_overrun(w, REALTIME_DEADLINE_MS)),
        "latency_summary": summary,
        "timing_meta": timing_meta,
        "fp32_info": fp32_info,
        "q3_functional_sequence": q3_func_res,
        "functional_run_validation": func_run_val,
        "virtual_end_ns": vclock.now_ns() if vclock is not None else None,
        "file_sha256s": file_shas,
    }


def _worker_r2_power(req: dict[str, Any]) -> dict[str, Any]:
    """R2 power worker using independent external TelemetryCollectorHandle(observer='on') + WindowTimer.

    Supports both ``sustained`` and ``replay_1hz`` power modes, aligns Q3 prefill to ``start_idx``,
    and strictly refuses silent default ``5.0 W`` idle baselines (fail-closed ``E_MISSING_IDLE_BASELINE``).
    """
    out_dir = Path(req["attempt_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = str(req.get("kind") or "run")
    r2_id = str(req.get("r2_id") or "topic11-r2")
    plan_id = str(req.get("plan_id") or "plan-r2")
    backend = str(req.get("backend") or "cpu4")
    loader_variant = str(req.get("loader_variant") or "legacy_checkpoint")
    power_mode = str(req.get("power_mode") or "sustained").lower()
    if power_mode not in ("sustained", "replay_1hz"):
        raise ValueError(f"Unsupported power_mode {power_mode!r}; expected 'sustained' or 'replay_1hz'")
    fixture_mode = bool(req.get("fixture_mode", False))
    _enforce_no_formal_fixture(req, fixture_mode)
    virtual_clock = bool(req.get("virtual_clock", False))
    if str(req.get("execution_env") or "").lower() == "formal" and virtual_clock:
        raise ValueError("E_FORMAL_VIRTUAL_CLOCK_FORBIDDEN: virtual_clock=True is forbidden under execution_env='formal'")

    # STRICT: NEVER default idle_vdd_in_w to 5.0 W! Require explicit measured idle baseline!
    idle_cfg = req.get("idle_baseline")
    if isinstance(idle_cfg, Mapping) and idle_cfg.get("pre_w") is not None:
        idle_baseline = tc.IdleBaseline(
            method=str(idle_cfg.get("method") or "pre"),
            pre_w=float(idle_cfg["pre_w"]),
            post_w=float(idle_cfg["post_w"]) if idle_cfg.get("post_w") is not None else None,
            t_pre_ns=int(idle_cfg["t_pre_ns"]) if idle_cfg.get("t_pre_ns") is not None else None,
            t_post_ns=int(idle_cfg["t_post_ns"]) if idle_cfg.get("t_post_ns") is not None else None,
        )
    elif req.get("idle_vdd_in_w") is not None and math.isfinite(float(req["idle_vdd_in_w"])):
        idle_baseline = tc.IdleBaseline(method="pre", pre_w=float(req["idle_vdd_in_w"]))
    else:
        raise ValueError(
            "E_MISSING_IDLE_BASELINE: _worker_r2_power requires explicit measured idle_baseline or idle_vdd_in_w "
            "(silent 5.0 W fallback is strictly forbidden)"
        )

    duration_s = float(req.get("sustained_s", 0.25 if fixture_mode and not virtual_clock else 60.0))
    replay_s = float(req.get("replay_s", 60.0))
    replay_count = int(req.get("replay_count", max(1, int(round(replay_s)))))
    interval_s = float(req.get("telemetry_interval_s", 0.05 if fixture_mode and not virtual_clock else 0.2))
    phase_offset_s = float(req.get("phase_offset_s", 0.0))
    if phase_offset_s < 0.0 or phase_offset_s >= interval_s:
        phase_offset_s = phase_offset_s % interval_s if phase_offset_s > 0.0 else 0.0
    period_s = float(req.get("period_s", 1.0))
    start_idx = int(req.get("start_idx", 0))
    warmup_n = int(req.get("warmup_n", 0))
    warmup_min_s = float(req.get("warmup_min_s", 0.0))

    sysfs_root = Path(req["sysfs_root"]).resolve() if req.get("sysfs_root") else (
        _create_synthetic_sysfs(out_dir / ".fixture_sysfs") if fixture_mode else Path("/sys")
    )
    if not fixture_mode and not discover_ina3221_sensors(sysfs_root).get("found"):
        raise FileNotFoundError(f"E_MISSING_SYSFS: INA3221 sensors not found under {sysfs_root}")
    tel_dir = out_dir / "telemetry"
    tel_dir.mkdir(parents=True, exist_ok=True)
    samples_csv = (tel_dir / "power_samples.csv").resolve()
    spec = tc.SamplerSpec(
        kind=kind,
        r2_id=r2_id,
        plan_id=plan_id,
        interval_s=interval_s,
        max_gap_s=max(interval_s * 4.0, 0.5),
        output_csv=str(samples_csv),
        ready_path=str((tel_dir / "ready.json").resolve()),
        stop_path=str((tel_dir / "stop.flag").resolve()),
        done_path=str((tel_dir / "done.json").resolve()),
        parent_pid=os.getpid(),
        sysfs_root=str(sysfs_root.resolve()),
        handshake_timeout_s=10.0,
        max_runtime_s=3600.0,
        phase_offset_s=phase_offset_s,
    )

    vclock: pe.VirtualExecutionClock | None = (
        pe.VirtualExecutionClock(start_ns=int(req["virtual_start_ns"]) if req.get("virtual_start_ns") is not None else None)
        if virtual_clock
        else None
    )

    ctx: dict[str, Any] | None = None
    pressure: Any = None
    fp32_info: dict[str, Any]
    is_cuda = False
    if not fixture_mode:
        if isinstance(req.get("_runner_ctx"), Mapping):
            ctx = dict(req["_runner_ctx"])
            pressure = req.get("_pressure")
            fp32_info = dict(ctx.get("fp32_info") or {"api": pa.API_CPU_ONLY})
            is_cuda = bool(ctx.get("is_cuda", False))
        else:
            bundle_dir = _require_valid_bundle_dir(req)
            row = _resolve_config_row(req, bundle_dir)
            import numpy as np

            pressure = np.load(bundle_dir / "supplementary" / "s5_pressure_3598_4306_f64.npy", mmap_mode="r")
            ctx = _load_config_runner(
                row,
                bundle_dir,
                backend,
                engine_path=req.get("engine_path"),
                engine_sha256=req.get("engine_sha256"),
                loader_variant=loader_variant,
                slim_payload_path=req.get("slim_payload_path"),
            )
            fp32_info = dict(ctx["fp32_info"])
            is_cuda = ctx["device"].type == "cuda"
            if warmup_n > 0 or warmup_min_s > 0.0:
                ctx["frontend"].reset()
                w_t0 = time.monotonic()
                w_i = 0
                while w_i < warmup_n or (warmup_min_s > 0.0 and (time.monotonic() - w_t0) < warmup_min_s):
                    _ = _infer_one_window(ctx, pressure, (start_idx + w_i) % WINDOW_COUNT)
                    w_i += 1
            ctx["frontend"].reset()
            if ctx["frontend_kind"] == "q3_scm":
                from scripts.remote_workflow.edge_benchmark.streaming_frontends import slice_bounds_local

                s0, e0 = slice_bounds_local("q3_scm", start_idx)
                ctx["frontend"].prefill_15_snapshots(pressure[:, s0:e0], window_idx=start_idx)
    else:
        fp32_info = {
            "api": pa.API_CPU_ONLY if backend.startswith("cpu") else pa.API_LEGACY,
            "torch_num_threads": 1 if backend == "cpu1" else 4,
            "torch_num_interop_threads": 1,
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        }

    replay_pacing: list[dict[str, float]] = []
    stages = ("A",) if is_cuda else ("A", "B", "C")

    if vclock is not None:
        # Virtual-clock full-duration deterministic execution reading REAL sysfs_root files
        reader = tc.SysfsReader(spec)
        # Warmup advance
        w_t0 = vclock.monotonic()
        w_i = 0
        while w_i < warmup_n or (vclock.monotonic() - w_t0) < warmup_min_s:
            vclock.advance_ns(5_000_000)
            w_i += 1

        max_windows = int(req.get("max_windows", max(replay_count, 50000)))
        virtual_now = vclock.now_ns
        timer = tcore.WindowTimer(
            capacity=max_windows,
            stages=stages,
            clock_ns=virtual_now,
            mono_ns=virtual_now,
            shared_boundaries=True,
            window_count=WINDOW_COUNT,
        )
        t_sample_start_ns = vclock.now_ns()
        # Advance slightly past first sample so collector brackets window 0 begin_ns!
        vclock.advance_ns(int(round(max(interval_s * 1.1, 0.05) * 1e9)))
        t0_mono = vclock.monotonic()
        seq = 0
        if power_mode == "replay_1hz":
            while seq < replay_count:
                k = (start_idx + seq) % WINDOW_COUNT
                t_tick0_ns = vclock.now_ns()
                timer.begin_window(k)
                vclock.advance_ns(8_000_000)
                timer.mark("A")
                vclock.advance_ns(2_000_000)
                timer.mark("B")
                vclock.advance_ns(15_000_000)
                timer.mark("C")
                timer.end_window(pred_range_km=3.2 + (k % 100) * 0.005, window_center_s=FIRST_WINDOW_CENTER_S + k)
                elapsed_s = (vclock.now_ns() - t_tick0_ns) / 1e9
                sleep_s = max(0.0, period_s - elapsed_s)
                vclock.sleep(sleep_s)
                period_actual_s = (vclock.now_ns() - t_tick0_ns) / 1e9
                replay_pacing.append({"elapsed_s": elapsed_s, "sleep_s": sleep_s, "period_actual_s": period_actual_s})
                seq += 1
        else:
            # Sustained full duration_s loop (step ~250ms per window in virtual fixture to keep CSV compact yet realistic)
            while seq < max_windows:
                if seq > 0 and (vclock.monotonic() - t0_mono) >= duration_s:
                    break
                k = (start_idx + seq) % WINDOW_COUNT
                timer.begin_window(k)
                vclock.advance_ns(60_000_000)
                timer.mark("A")
                vclock.advance_ns(20_000_000)
                timer.mark("B")
                vclock.advance_ns(170_000_000)
                timer.mark("C")
                timer.end_window(pred_range_km=3.2 + (k % 100) * 0.005, window_center_s=FIRST_WINDOW_CENTER_S + k)
                seq += 1
        result = timer.finalize()
        t_sample_end_ns = vclock.now_ns() + int(round(max(interval_s * 2.0, 0.2) * 1e9))
        vclock.set_min_ns(t_sample_end_ns)

        # Write canonical telemetry_collector CSV covering [t_sample_start_ns, t_sample_end_ns]
        iv_ns = spec.interval_ns
        off_ns = int(round(phase_offset_s * 1e9))
        t_cur = t_sample_start_ns + off_ns
        if t_cur > result.mono_begin_ns[0]:
            t_cur = max(1, result.mono_begin_ns[0] - iv_ns)
        buf = io.StringIO()
        cw = csv.writer(buf, lineterminator="\n")
        cw.writerow(tc.CSV_COLUMNS)
        s_idx = 0
        prev_t = None
        while t_cur <= t_sample_end_ns:
            sample = reader.read()
            actual_iv = "" if prev_t is None else (t_cur - prev_t)
            row_vals = [
                s_idx,
                t_cur,
                iv_ns,
                actual_iv,
                50000,
                0,
                "" if sample.get("vdd_in_mv") is None else sample["vdd_in_mv"],
                "" if sample.get("vdd_in_ma") is None else sample["vdd_in_ma"],
                "" if sample.get("vdd_in_w") is None else sample["vdd_in_w"],
                "" if sample.get("vdd_cpu_gpu_cv_mv") is None else sample["vdd_cpu_gpu_cv_mv"],
                "" if sample.get("vdd_cpu_gpu_cv_ma") is None else sample["vdd_cpu_gpu_cv_ma"],
                "" if sample.get("vdd_cpu_gpu_cv_w") is None else sample["vdd_cpu_gpu_cv_w"],
                "" if sample.get("vdd_soc_mv") is None else sample["vdd_soc_mv"],
                "" if sample.get("vdd_soc_ma") is None else sample["vdd_soc_ma"],
                "" if sample.get("vdd_soc_w") is None else sample["vdd_soc_w"],
                "" if sample.get("gpu_cur_freq_hz") is None else sample["gpu_cur_freq_hz"],
                "" if sample.get("cpu_max_cur_khz") is None else sample["cpu_max_cur_khz"],
                "" if sample.get("tj_c") is None else sample["tj_c"],
                "" if sample.get("fan_pwm") is None else sample["fan_pwm"],
                "" if sample.get("fan_rpm") is None else sample["fan_rpm"],
                "" if sample.get("fan_cur_state") is None else sample["fan_cur_state"],
            ]
            cw.writerow(row_vals)
            prev_t = t_cur
            t_cur += iv_ns
            s_idx += 1
        ep.atomic_write_bytes(samples_csv, buf.getvalue().encode("utf-8"))
        collector_pid = os.getpid()
        collector_status = "COMPLETED"
        collector_exit = 0
    else:
        handle = tc.TelemetryCollectorHandle(spec, observer="on")
        start_res = handle.start()
        max_windows = int(req.get("max_windows", replay_count if power_mode == "replay_1hz" else (5 if fixture_mode else 100000)))
        timer = tcore.WindowTimer(capacity=max(1, max_windows), stages=stages, window_count=WINDOW_COUNT)
        try:
            # Ensure external collector captures at least 1 sample strictly BEFORE window 0 begins!
            time.sleep(min(max(interval_s * 1.25, 0.06), 0.25))
            t0_mono = time.monotonic()
            seq = 0
            if power_mode == "replay_1hz":
                while seq < min(max_windows, replay_count):
                    k = (start_idx + seq) % WINDOW_COUNT
                    t_tick0 = time.monotonic()
                    if fixture_mode:
                        timer.begin_window(k)
                        timer.mark("A")
                        timer.mark("B")
                        time.sleep(min(0.02, period_s * 0.2))
                        timer.mark("C")
                        timer.end_window(pred_range_km=3.2 + k * 0.001, window_center_s=FIRST_WINDOW_CENTER_S + k)
                    else:
                        assert ctx is not None
                        if seq > 0 and k == 0 and ctx.get("frontend_kind") == "q3_scm":
                            from scripts.remote_workflow.edge_benchmark.streaming_frontends import slice_bounds_local

                            ctx["frontend"].reset()
                            s0, e0 = slice_bounds_local("q3_scm", 0)
                            ctx["frontend"].prefill_15_snapshots(pressure[:, s0:e0], window_idx=0)
                        _infer_one_window_timed(ctx, pressure, k, timer)
                    elapsed_s = time.monotonic() - t_tick0
                    sleep_s = max(0.0, period_s - elapsed_s)
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
                    period_actual_s = time.monotonic() - t_tick0
                    replay_pacing.append({"elapsed_s": elapsed_s, "sleep_s": sleep_s, "period_actual_s": period_actual_s})
                    seq += 1
            else:
                while seq < max_windows:
                    if seq > 0 and (time.monotonic() - t0_mono) >= duration_s:
                        break
                    k = (start_idx + seq) % WINDOW_COUNT
                    if fixture_mode:
                        timer.begin_window(k)
                        timer.mark("A")
                        timer.mark("B")
                        time.sleep(min(0.03, duration_s / 5.0))
                        timer.mark("C")
                        timer.end_window(pred_range_km=3.2 + k * 0.001, window_center_s=FIRST_WINDOW_CENTER_S + k)
                    else:
                        assert ctx is not None
                        if seq > 0 and k == 0 and ctx.get("frontend_kind") == "q3_scm":
                            from scripts.remote_workflow.edge_benchmark.streaming_frontends import slice_bounds_local

                            ctx["frontend"].reset()
                            s0, e0 = slice_bounds_local("q3_scm", 0)
                            ctx["frontend"].prefill_15_snapshots(pressure[:, s0:e0], window_idx=0)
                        _infer_one_window_timed(ctx, pressure, k, timer)
                    seq += 1

            # Give external collector extra sample(s) strictly AFTER final window end for bracketed integration
            time.sleep(min(max(interval_s * 1.8, 0.12), 0.35))
            result = timer.finalize()
        finally:
            stop_res = handle.stop()
        samples_csv = Path(stop_res.samples_path or spec.output_csv)
        collector_pid = start_res.pid
        collector_status = stop_res.status
        collector_exit = stop_res.exit_code

    timing_meta = tcore.write_outputs(
        out_dir,
        result,
        kind=kind,
        r2_id=r2_id,
        plan_id=plan_id,
        expected_windows=result.n,
        deadline_ms=REALTIME_DEADLINE_MS,
        extra={"backend": backend, "loader_variant": loader_variant, "observer": "on", "power_mode": power_mode},
        extended=True,
    )
    tel_analysis = tc.analyze_samples(samples_csv, requested_interval_s=interval_s)
    power_samples = tc.load_power_samples(samples_csv, column="vdd_in_w")
    windows_ns = list(zip(result.mono_begin_ns, result.mono_end_ns))
    max_gap_ns = int(round(spec.max_gap_s * 1.0e9))
    win_energy = tc.integrate_window_power(power_samples, windows_ns, idle_baseline, max_gap_ns=max_gap_ns)
    periodic_energy = tc.integrate_periodic_power(
        power_samples,
        list(result.mono_begin_ns),
        int(round(period_s * 1.0e9)),
        idle_baseline,
        max_gap_ns=max_gap_ns,
        window_ends_ns=list(result.mono_end_ns),
    )

    integ_ok = win_energy.get("status") == "OK" and (power_mode != "replay_1hz" or periodic_energy.get("status") == "OK")
    file_shas: dict[str, str] = {"telemetry/power_samples.csv": sha256_file(samples_csv)}
    for fname in ("per_window.csv", "events.jsonl", "timing.done.json"):
        fp = out_dir / fname
        if fp.is_file():
            file_shas[fname] = sha256_file(fp)

    return {
        "status": "PASS" if (collector_exit == 0 and integ_ok) else "FAIL",
        "error_code": None if (collector_exit == 0 and integ_ok) else "E_POWER_INTEGRATION_FAILED",
        "worker_pid": os.getpid(),
        "backend": backend,
        "loader_variant": loader_variant,
        "power_mode": power_mode,
        "observer": "on",
        "collector_pid": collector_pid,
        "collector_status": collector_status,
        "collector_exit_code": collector_exit,
        "n_win": result.n,
        "replay_pacing": replay_pacing,
        "telemetry_analysis": tel_analysis,
        "window_power_integration": win_energy,
        "periodic_power_integration": periodic_energy,
        "timing_meta": timing_meta,
        "fp32_info": fp32_info,
        "virtual_end_ns": vclock.now_ns() if vclock is not None else None,
        "file_sha256s": file_shas,
    }


def _fixed_retrieval_queries(ctx, pressure, start_idx, query_count):
    """Encode once outside timing and reuse the exact same resident B=1 tensors."""
    import hashlib
    import torch
    from scripts.remote_workflow.edge_benchmark.export_wrappers import build_static_wrapper
    from scripts.remote_workflow.edge_benchmark.streaming_frontends import slice_bounds_local

    wrapper = ctx.get("wrapper") or build_static_wrapper(ctx["asset"], device=ctx["device"])
    wrapper.eval()
    frontend = ctx["frontend"]
    frontend.reset()
    if ctx["frontend_kind"] == "q3_scm":
        left, right = slice_bounds_local("q3_scm", start_idx)
        frontend.prefill_15_snapshots(pressure[:, left:right], window_idx=start_idx)
    queries = []
    digest = hashlib.sha256()
    with torch.inference_mode():
        for idx in range(start_idx, start_idx + query_count):
            features = frontend.process_buffer_window(pressure, idx % WINDOW_COUNT)
            x = torch.from_numpy(features).to(ctx["device"])
            query = wrapper._encode_eval(x)[1:]
            for tensor in query:
                if tensor is not None:
                    if not torch.isfinite(tensor).all().item():
                        raise ValueError("E_RETRIEVAL_NONFINITE")
                    digest.update(tensor.contiguous().cpu().numpy().tobytes())
            queries.append(query)
    return lambda index: wrapper.retrieve(*queries[index]), digest.hexdigest()


def _worker_timing_resolution(req: dict[str, Any]) -> dict[str, Any]:
    """Isolated R2 timing resolution probe worker executing block_sizes x repeats empty & same-library blocks."""
    out_dir = Path(req["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fixture_mode = bool(req.get("fixture_mode", False))
    _enforce_no_formal_fixture(req, fixture_mode)
    virtual_clock = bool(req.get("virtual_clock", False))
    config_id = str(req.get("config_id") or "cpk_Q3_full")
    backend = str(req.get("backend") or "cpu1")
    loader_variant = str(req.get("loader_variant") or "legacy_checkpoint")
    start_idx = int(req.get("window_start", 0))
    warmup_n = int(req.get("warmup_n", 16))
    warmup_min_s = float(req.get("warmup_min_s", 1.0))
    block_sizes = [int(b) for b in (req.get("block_sizes") or [16, 32, 64])]
    repeats = int(req.get("repeats", 5))

    if fixture_mode:
        if not virtual_clock and warmup_min_s > 0.0:
            time.sleep(min(0.02, warmup_min_s))
        idx_box = [start_idx]

        def _workload() -> int:
            k = idx_box[0] % WINDOW_COUNT
            idx_box[0] += 1
            return sum(range(20 + (k % 5)))
    else:
        bundle_dir = _require_valid_bundle_dir(req)
        row = _resolve_config_row(req, bundle_dir, config_id)
        import numpy as np

        pressure = np.load(bundle_dir / "supplementary" / "s5_pressure_3598_4306_f64.npy", mmap_mode="r")
        ctx = _load_config_runner(
            row,
            bundle_dir,
            backend,
            engine_path=req.get("engine_path"),
            engine_sha256=req.get("engine_sha256"),
            loader_variant=loader_variant,
            slim_payload_path=req.get("slim_payload_path"),
        )
        query_count = int(req.get("query_count", max(block_sizes)))
        if not 0 < query_count <= WINDOW_COUNT:
            raise ValueError("E_RETRIEVAL_QUERY_COUNT")
        retrieve, query_sha = _fixed_retrieval_queries(ctx, pressure, start_idx, query_count)

    import contextlib
    timer = time.perf_counter_ns
    guard = contextlib.nullcontext()
    if not fixture_mode:
        import torch
        guard = torch.inference_mode()
        if backend.startswith("gpu"):
            # Time a whole block, synchronizing only at boundaries (including empty blocks).
            def timer():
                torch.cuda.synchronize()
                return time.perf_counter_ns()

    results_by_bs: dict[str, dict[str, Any]] = {}
    warmup_span = None
    with guard:
        if not fixture_mode:
            w_start = timer()
            w_t0 = time.monotonic()
            w_i = 0
            while w_i < warmup_n or (not virtual_clock and time.monotonic() - w_t0 < warmup_min_s):
                output = retrieve(w_i % query_count)
                if w_i < query_count and any(not torch.isfinite(v).all().item() for v in output if v is not None):
                    raise ValueError("E_RETRIEVAL_OUTPUT_NONFINITE")
                w_i += 1
                if backend.startswith("gpu") and w_i % query_count == 0:
                    torch.cuda.synchronize()
            warmup_span = [w_start, timer()]
        for bs in block_sizes:
            if not fixture_mode:
                cursor = 0
                def _workload():
                    nonlocal cursor
                    value = retrieve(cursor % query_count)
                    cursor = (cursor + 1) % bs
                    return value
            res_p = tcore.resolution_probe(_workload, block_len=bs, n_blocks=repeats, tick_reads=200, clock_ns=timer)
            results_by_bs[str(bs)] = res_p.to_dict()

    out_doc = {
        "status": "PASS",
        "worker_pid": os.getpid(),
        "config_id": config_id,
        "backend": backend,
        "block_sizes": block_sizes,
        "repeats": repeats,
        "results_by_block_size": results_by_bs,
        "query_sha256": None if fixture_mode else query_sha,
        "query_count": None if fixture_mode else query_count,
        "warmup_executed": None if fixture_mode else w_i,
        "warmup_span_ns": warmup_span,
        "start_ticks": _current_process_identity()["start_ticks"],
        "precision_info": {} if fixture_mode else ctx["fp32_info"],
        "timer": "perf_counter_ns",
        "synchronize_cuda": not fixture_mode and backend.startswith("gpu"),
    }
    atomic_write_json(out_dir / "timing_resolution_worker.json", out_doc)
    return out_doc


def _check_board_run_request(req: Mapping[str, Any], mode: str, keys: list[list[Any]]) -> None:
    """Match the request to the verified key set and re-observe the board after the dispatch hop."""
    plan = ep.validate_plan(req["plan"])
    if (plan["kind"] != "formal" or plan["plan_id"] != req["plan_id"] or plan["r2_id"] != req["r2_id"]
            or req.get("execution_env") != "formal" or req["verification_id"] != req["credential"]["verification_id"]):
        raise ValueError("formal identity mismatch")
    expected = ep.expand_tasks(plan, mode, profile="run")
    if req.get("tasks") != expected:
        raise ValueError("dispatched task parameters differ from frozen plan")
    for task in expected:
        if task["experiment_kind"] == "timing_resolution":
            params = task["calibration_parameters"]
            if (not params["block_sizes"] or any(type(b) is not int or not 0 < b <= WINDOW_COUNT
                                                 for b in params["block_sizes"])
                    or type(params["repeats"]) is not int or params["repeats"] < 2):
                raise ValueError("invalid resolution blocks or repeats")
        if task["experiment_kind"] == "memory_startup" and not {
                "rss_trace.csv", "phase_events.jsonl"}.issubset(task["expected_outputs"]):
            raise ValueError("memory task must retain its trace and all phase events")
    allowed = [list(k) for k in ep.order_keys(plan, mode)]
    requested = {tuple(k) for k in keys}
    if not keys or len(requested) != len(keys) or keys != [k for k in allowed if tuple(k) in requested]:
        raise ValueError("bad key set or order")
    _, observed = cmd_r2_probe({k: req[k] for k in ("project_root", "mode", "bundle_dir", "engines_dir",
                                                  "r2_id", "plan_id", "work_dir") if k in req})
    if observed.get("status") != "PASS" or observed.get("mode") != mode or observed.get("cuda_sm_count") != 4:
        raise ValueError("board changed after dispatch")
    local = ep.compute_local_digests(project_root=req["project_root"], plan=plan,
                                     plan_path=req["plan_path"], freeze_manifest=req["freeze_manifest"])
    ep.verify_credential(req["credential"], plan=plan, mode=mode, freeze_manifest=req["freeze_manifest"],
                         current_digests=ep.merge_verified_digests(local, observed["observed_digests"]))


def _run_idle_observation(raw_dir: Path, phase: str, duration_s: float, interval_ms: float,
                          r2_id: str, plan_id: str, *, kind: str = "run") -> dict[str, float]:
    if duration_s <= 0 or not math.isfinite(duration_s):
        raise ValueError("E_IDLE_DURATION: nonpositive or nonfinite")
    rows = pe._collect_telemetry_rows(raw_dir, phase, duration_s=duration_s, interval_ms=interval_ms,
                                      sysfs_root=Path("/sys"), r2_id=r2_id, plan_id=plan_id,
                                      phase_label=phase, fixture_mode=False, clock=pe.RealExecutionClock(),
                                      kind=kind)
    readings = [(float(row["vdd_in_w"]), float(row["tj_c"])) for row in rows]
    if len(rows) < 2 or not all(math.isfinite(w) and w > 0 and math.isfinite(t) for w, t in readings):
        raise ValueError("E_MISSING_IDLE_BASELINE: invalid VDD_IN or temperature samples")
    with (raw_dir / ("tel_" + phase) / "samples.csv").open(encoding="utf-8", newline="") as fp:
        power = [float(r["vdd_in_w"]) for r in csv.DictReader(fp)]
    if len(power) != len(readings):
        raise ValueError("E_IDLE_COUNT: telemetry samples omitted")
    return {"mean_w": math.fsum(power) / len(power),
            "mean_tj_c": math.fsum(t for _, t in readings) / len(readings), "n": len(readings)}


def _raw_run_evidence(raw_dir: Path) -> dict[str, Any]:
    """Carry raw UTF-8 observations with the sealed result, including in partial fetches."""
    evidence = {}
    for path in sorted(raw_dir.rglob("*")):
        if path.is_file() and not path.is_symlink() and path.suffix in {".csv", ".json", ".jsonl"}:
            content = path.read_bytes()
            evidence[path.relative_to(raw_dir).as_posix()] = {
                "sha256": ep.sha256_bytes(content), "text": content.decode("utf-8")}
    if not evidence:
        raise ValueError("E_RUN_EMPTY_EVIDENCE: worker did not produce any raw observations")
    return evidence


def _worker_r2_run(req: dict[str, Any]) -> dict[str, Any]:
    """Detached R2 formal run worker holding ExclusiveLock on <work_dir>/.r2_device.lock."""
    work_dir = Path(req["work_dir"]).resolve()
    job_id = str(req["job_id"])
    run_id = str(req.get("run_id") or job_id)
    mode = str(req.get("mode") or "15W")
    r2_id = str(req.get("r2_id") or "topic11-r2")
    plan_id = str(req.get("plan_id") or "plan-r2")
    keys: list[list[Any]] = [list(k) for k in req.get("keys", [])]
    fixture_mode = bool(req.get("fixture_mode", False))
    requested_env = str(req.get("execution_env") or ("simulation" if fixture_mode else "formal")).lower()
    job_dir = work_dir / "runs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    lock_path = _device_lock_path(work_dir)
    ident = _current_process_identity()
    state_path = job_dir / "job_state.json"
    hb_path = job_dir / "heartbeat.json"
    started_path = job_dir / "worker_started.json"

    lock = ep.ExclusiveLock(
        lock_path,
        run_id=job_id,
        session=f"{ident['pid']}-{secrets.token_hex(4)}",
        extra={
            "job_id": job_id,
            "run_id": run_id,
            "mode": mode,
            "r2_id": r2_id,
            "plan_id": plan_id,
            "execution_env": requested_env,
            "start_ticks": ident["start_ticks"],
        },
    )
    lock.acquire()
    measurement_exit = 1
    try:
        def _write_state(
            state_name: str,
            completed_n: int,
            failed_n: int,
            m_exit: int | None,
            *,
            error_code: str | None = None,
            error_msg: str | None = None,
        ) -> None:
            now_utc = utc_now_iso()
            ep.atomic_write_json(
                hb_path,
                {
                    "job_id": job_id,
                    "state": state_name,
                    "heartbeat_utc": now_utc,
                    "completed_keys": completed_n,
                    "failed_keys": failed_n,
                    "pid": ident["pid"],
                    "pgid": ident["pgid"],
                    "start_identity": ident["start_identity"],
                    "start_ticks": ident["start_ticks"],
                    "boot_id": ident["boot_id"],
                },
            )
            st_doc: dict[str, Any] = {
                "job_id": job_id,
                "run_id": run_id,
                "mode": mode,
                "r2_id": r2_id,
                "plan_id": plan_id,
                "execution_env": requested_env,
                "state": state_name,
                "heartbeat_utc": now_utc,
                "completed_keys": completed_n,
                "failed_keys": failed_n,
                "measurement_exit": m_exit,
                "measurement_exit_code": m_exit,
                "pid": ident["pid"],
                "pgid": ident["pgid"],
                "start_identity": ident["start_identity"],
                "start_ticks": ident["start_ticks"],
                "boot_id": ident["boot_id"],
                "lock_path": str(lock_path),
            }
            if error_code:
                st_doc["error_code"] = error_code
            if error_msg:
                st_doc["error"] = error_msg
            ep.atomic_write_json(state_path, st_doc)

        _write_state("RUNNING", 0, 0, None)
        ep.atomic_write_json(
            started_path,
            {
                "job_id": job_id,
                "started_utc": utc_now_iso(),
                "lock_path": str(lock_path),
                **ident,
            },
        )

        # Enforce Bartlett-GPU-last ordering when ordering keys/units
        ordered_keys = mp.enforce_bartlett_last_order(
            keys,
            key_fn=lambda k: (str(k[4]) if len(k) > 4 else str(k[-1]), str(k[3]) if len(k) > 3 else ""),
            group_by_round=True,
        )

        # STRICT BLK-01 GATE: Formal runs NEVER permit synthetic/fixture execution!
        fatal_code: str | None = None
        fatal_msg: str | None = None
        bundle_dir: Path | None = None
        row_map: dict[str, dict[str, Any]] = {}
        if requested_env == "formal" and fixture_mode:
            fatal_code = "E_FORMAL_FIXTURE_FORBIDDEN"
            fatal_msg = "fixture_mode=True is strictly forbidden under execution_env='formal'"
        elif not fixture_mode:
            try:
                bundle_dir = _require_valid_bundle_dir(req)
                plan_rows = load_asset_plan(bundle_dir / "supplementary" / "topic11-asset-plan.csv")
                row_map = {r["config_id"]: r for r in plan_rows}
            except (FileNotFoundError, ValueError, OSError) as exc:
                fatal_code = "E_MISSING_BUNDLE_DIR"
                fatal_msg = str(exc)

        run_deadline = math.inf
        if fatal_code is None and not fixture_mode:
            supported = {"latency", "power", "power_sustained", "power_replay_1hz",
                         "memory", "memory_startup", "timing_resolution"}
            if any(len(k) != 5 or k[2] not in supported for k in keys):
                fatal_code, fatal_msg = "E_UNKNOWN_UNIT_KIND", "unsupported formal task kind"
            else:
                try:
                    _check_board_run_request(req, mode, keys)
                    run_deadline = time.monotonic() + ep.mode_hard_cap_s(req["plan"], mode)
                except (KeyError, TypeError, ValueError, RuntimeError, OSError, ep.EdgePlanError) as exc:
                    fatal_code, fatal_msg = "E_RUN_BINDING", str(exc)

        if fatal_code is not None:
            measurement_exit = 2
            failed_entries: list[dict[str, Any]] = []
            for key in ordered_keys:
                err_payload = {
                    "key": key,
                    "r2_id": r2_id,
                    "plan_id": plan_id,
                    "mode": mode,
                    "execution_env": requested_env,
                    "error_code": fatal_code,
                    "error": fatal_msg,
                }
                failed_entries.append(
                    {
                        "key": key,
                        "status": "FAIL",
                        "valid": False,
                        "invalid_reason": fatal_code,
                        "attempt": 1,
                        "result": err_payload,
                        "result_sha256": ep.canonical_sha256(err_payload),
                    }
                )
            sealed_sha = ep.canonical_sha256(failed_entries)
            ep.atomic_write_json(
                job_dir / "results.json",
                {
                    "job_id": job_id,
                    "run_id": run_id,
                    "mode": mode,
                    "r2_id": r2_id,
                    "plan_id": plan_id,
                    "execution_env": requested_env,
                    "error_code": fatal_code,
                    "error": fatal_msg,
                    "entries": failed_entries,
                    "results": failed_entries,
                    "completed_keys": 0,
                    "failed_keys": len(failed_entries),
                    "measurement_exit": measurement_exit,
                    "measurement_exit_code": measurement_exit,
                    "sealed_sha256": sealed_sha,
                    "sealed_utc": utc_now_iso(),
                },
            )
            files_map = _collect_dir_manifest(job_dir, exclude_names={"manifest.json"})
            ep.atomic_write_json(
                job_dir / "manifest.json",
                {
                    "schema": BATCH_SCHEMA_VERSION,
                    "job_id": job_id,
                    "run_id": run_id,
                    "mode": mode,
                    "sealed_utc": utc_now_iso(),
                    "sealed_sha256": sealed_sha,
                    "file_count": len(files_map),
                    "files": files_map,
                },
            )
            _write_state("FAILED", 0, len(failed_entries), measurement_exit, error_code=fatal_code, error_msg=fatal_msg)
            return {
                "job_id": job_id,
                "state": "FAILED",
                "error_code": fatal_code,
                "error": fatal_msg,
                "completed_keys": 0,
                "failed_keys": len(failed_entries),
                "measurement_exit": measurement_exit,
                "sealed_sha256": sealed_sha,
            }

        delay_s = float(req.get("fixture_delay_s", 0.0)) if fixture_mode else 0.0
        fail_key_names = {str(x) for x in (req.get("fixture_fail_keys") or ())} if fixture_mode else set()
        abnormal_exit = bool(req.get("fixture_abnormal_exit", False)) if fixture_mode else False
        raw_tasks = req.get("tasks")
        task_spec_map: dict[str, dict[str, Any]] = {}
        if isinstance(raw_tasks, Mapping):
            for tk, tv in raw_tasks.items():
                if isinstance(tv, Mapping):
                    task_spec_map[str(tk)] = dict(tv)
        elif isinstance(raw_tasks, list):
            for tv in raw_tasks:
                if not isinstance(tv, Mapping):
                    continue
                if isinstance(tv.get("key"), (list, tuple)):
                    task_spec_map[ep.key_name(tv["key"])] = dict(tv)
                elif all(k in tv for k in ("mode", "round", "kind", "backend", "config_id")):
                    k_vec = [tv["mode"], tv["round"], tv["kind"], tv["backend"], tv["config_id"]]
                    task_spec_map[ep.key_name(k_vec)] = dict(tv)
                elif tv.get("task_id"):
                    task_spec_map[str(tv["task_id"])] = dict(tv)

        entries: list[dict[str, Any]] = []
        completed_cnt = 0
        failed_cnt = 0
        units_root = job_dir / "units"
        units_root.mkdir(parents=True, exist_ok=True)
        active_children_path = job_dir / "active_children.json"

        def _record_active_children(children: Sequence[Mapping[str, Any]]) -> None:
            ep.atomic_write_json(active_children_path, {"job_id": job_id, "children": [dict(c) for c in children]})

        _record_active_children([])

        for idx, key in enumerate(ordered_keys):
            if delay_s > 0:
                time.sleep(delay_s)
            if abnormal_exit and idx >= max(1, len(ordered_keys) // 2):
                measurement_exit = 137
                break
            kname = ep.key_name(key)
            unit_dir = units_root / kname
            done_marker = unit_dir / f"{kname}.done.json"

            # Never overwrite an already-valid attempt!
            if done_marker.is_file():
                try:
                    mk = json.loads(done_marker.read_text(encoding="utf-8"))
                    att_dir = unit_dir / str(mk["attempt_dir"])
                    res_p = att_dir / "result.json"
                    if mk.get("valid") and res_p.is_file() and sha256_file(res_p) == mk.get("result_file_sha256"):
                        existing = json.loads(res_p.read_text(encoding="utf-8"))
                        entries.append(existing)
                        completed_cnt += 1
                        _write_state("RUNNING", completed_cnt, failed_cnt, None)
                        continue
                except Exception:
                    pass

            att_num = next_attempt_number(unit_dir)
            tmp_att = unit_dir / f".tmp_attempt_{att_num}"
            if tmp_att.exists():
                shutil.rmtree(tmp_att)
            tmp_att.mkdir(parents=True, exist_ok=True)
            final_att = unit_dir / f"attempt_{att_num}"

            is_failed_unit = kname in fail_key_names
            if fixture_mode and requested_env != "formal":
                unit_payload: dict[str, Any] = {
                    "key": key,
                    "r2_id": r2_id,
                    "plan_id": plan_id,
                    "mode": mode,
                    "round": key[1] if len(key) > 1 else 1,
                    "kind": key[2] if len(key) > 2 else "latency",
                    "backend": key[3] if len(key) > 3 else "cpu1",
                    "config_id": key[4] if len(key) > 4 else "cpk_full",
                    "window_count": WINDOW_COUNT,
                    "value": round(1.0 + idx / 1000.0, 6),
                    "attempt": att_num,
                    "execution_env": "simulation",
                }
                entry: dict[str, Any] = {
                    "key": key,
                    "status": "INVALID" if is_failed_unit else "PASS",
                    "valid": not is_failed_unit,
                    "invalid_reason": "injected_unit_failure" if is_failed_unit else None,
                    "attempt": att_num,
                    "result": unit_payload,
                    "result_sha256": ep.canonical_sha256(unit_payload),
                }
            else:
                # Real non-fixture execution delegates to isolated R2 workers
                assert bundle_dir is not None
                unit_task = task_spec_map[kname]
                item_deadline = time.monotonic() + float(unit_task["max_seconds"])
                u_kind = str(key[2]).strip()
                u_backend = str(key[3]).strip()
                u_cid = str(key[4]).strip()
                loader_variant = str(
                    unit_task.get("loader")
                    or unit_task.get("loader_variant")
                    or req.get("loader_variant")
                    or "legacy_checkpoint"
                )
                slim_payload_path = unit_task.get("slim_payload_path") or req.get("slim_payload_path")
                engines_dir = unit_task.get("engines_dir") or req.get("engines_dir")
                cal_params = dict(unit_task.get("calibration_parameters") or {})
                warmup_pol = dict(unit_task.get("warmup_policy") or {})
                tel_pol = dict(unit_task.get("telemetry_policy") or {})
                win_pol = unit_task.get("window_indices")
                sysfs_root_u = unit_task.get("sysfs_root") or req.get("sysfs_root")
                proc_root_u = unit_task.get("proc_root") or req.get("proc_root")

                if u_kind not in ("gpu_pulse", "pulse_calibration") and u_cid not in row_map:
                    err_p = {
                        "key": key,
                        "attempt": att_num,
                        "error_code": "E_UNKNOWN_CONFIG_ID",
                        "error": f"Unknown config_id {u_cid!r}",
                    }
                    entry = {
                        "key": key,
                        "status": "FAIL",
                        "valid": False,
                        "invalid_reason": "E_UNKNOWN_CONFIG_ID",
                        "attempt": att_num,
                        "result": err_p,
                        "result_sha256": ep.canonical_sha256(err_p),
                    }
                elif u_kind not in (
                    "latency",
                    "power",
                    "power_sustained",
                    "power_replay_1hz",
                    "power_interval",
                    "memory_startup",
                    "memory",
                    "gpu_pulse",
                    "pulse_calibration",
                    "timing_resolution",
                ):
                    err_p = {
                        "key": key,
                        "attempt": att_num,
                        "execution_env": requested_env,
                        "error_code": "E_UNKNOWN_UNIT_KIND",
                        "error": f"E_UNKNOWN_UNIT_KIND: unsupported unit kind {u_kind!r}; refusing silent fallback",
                    }
                    entry = {
                        "key": key,
                        "status": "FAIL",
                        "valid": False,
                        "invalid_reason": "E_UNKNOWN_UNIT_KIND",
                        "attempt": att_num,
                        "result": err_p,
                        "result_sha256": ep.canonical_sha256(err_p),
                    }
                else:
                    try:
                        eng_path: str | None = None
                        eng_sha: str | None = None
                        if u_backend.startswith("trt_"):
                            eng_path, eng_sha = _resolve_trt_engine(
                                req,
                                unit_task,
                                u_cid,
                                u_backend,
                                work_dir=work_dir,
                                bundle_dir=bundle_dir,
                            )

                        if u_kind in ("memory_startup", "memory"):
                            subcmd = "_worker-memory-startup"
                            w_req: dict[str, Any] = {
                                "bundle_dir": str(bundle_dir),
                                "config_row": row_map[u_cid],
                                "config_id": u_cid,
                                "backend": u_backend,
                                "loader_variant": loader_variant,
                                "out_dir": str(tmp_att / "raw"),
                                "kind": "run",
                                "r2_id": r2_id,
                                "plan_id": plan_id,
                                "mode": mode,
                                "round": int(key[1]),
                                "fixture_mode": False,
                                "execution_env": requested_env,
                            }
                            if slim_payload_path:
                                w_req["slim_payload_path"] = str(slim_payload_path)
                            if eng_path:
                                w_req["engine_path"] = eng_path
                                w_req["engine_sha256"] = eng_sha
                            if tel_pol.get("interval_ms") is not None:
                                w_req["sample_interval_ms"] = float(tel_pol["interval_ms"])
                            if cal_params.get("steady_observe_s") is not None:
                                w_req["steady_observe_s"] = float(cal_params["steady_observe_s"])
                            if warmup_pol.get("windows") is not None:
                                w_req["warmup_n"] = int(warmup_pol["windows"])
                            if warmup_pol.get("min_seconds") is not None:
                                w_req["warmup_min_s"] = float(warmup_pol["min_seconds"])
                            if proc_root_u:
                                w_req["proc_root"] = str(proc_root_u)
                            if sysfs_root_u:
                                w_req["sysfs_root"] = str(sysfs_root_u)
                        elif u_kind in ("gpu_pulse", "pulse_calibration"):
                            subcmd = "_worker-gpu-pulse"
                            w_req = {
                                "out_dir": str(tmp_att / "raw"),
                                "fixture_mode": False,
                                "execution_env": requested_env,
                                "gpu_size_mib": int(cal_params.get("pulse_mib", 256)),
                                "hold_ms_grid": list(cal_params.get("durations_ms") or [20, 50, 200]),
                                "repeats": int(cal_params.get("repeats", 3)),
                                "intervals_ms": list(cal_params.get("candidate_intervals_ms") or [10, 20, 50]),
                            }
                        elif u_kind == "timing_resolution":
                            subcmd = "_worker-timing-resolution"
                            w_req = {
                                "out_dir": str(tmp_att / "raw"),
                                "bundle_dir": str(bundle_dir),
                                "config_row": row_map[u_cid],
                                "config_id": u_cid,
                                "backend": u_backend,
                                "loader_variant": loader_variant,
                                "fixture_mode": False,
                                "execution_env": requested_env,
                                "block_sizes": list(cal_params.get("block_sizes") or [16, 32, 64]),
                                "repeats": int(cal_params.get("repeats", 5)),
                            }
                            if slim_payload_path:
                                w_req["slim_payload_path"] = str(slim_payload_path)
                            if eng_path:
                                w_req["engine_path"] = eng_path
                                w_req["engine_sha256"] = eng_sha
                        elif u_kind == "latency":
                            subcmd = "_worker-r2-latency"
                            w_req = {
                                "bundle_dir": str(bundle_dir),
                                "config_row": row_map[u_cid],
                                "backend": u_backend,
                                "loader_variant": loader_variant,
                                "attempt_dir": str(tmp_att / "raw"),
                                "kind": "run",
                                "r2_id": r2_id,
                                "plan_id": plan_id,
                                "observer": str(tel_pol.get("observer") or "off"),
                                "fixture_mode": False,
                                "execution_env": requested_env,
                            }
                            if slim_payload_path:
                                w_req["slim_payload_path"] = str(slim_payload_path)
                            if eng_path:
                                w_req["engine_path"] = eng_path
                                w_req["engine_sha256"] = eng_sha
                            if isinstance(win_pol, list):
                                w_req["window_indices"] = [int(i) for i in win_pol]
                            elif isinstance(win_pol, Mapping):
                                w_start = int(win_pol.get("start", 0))
                                w_cnt = int(win_pol.get("count", WINDOW_COUNT))
                                w_req["window_indices"] = [(w_start + i) % WINDOW_COUNT for i in range(w_cnt)]
                            if warmup_pol.get("windows") is not None:
                                w_req["warmup_n"] = int(warmup_pol["windows"])
                            if warmup_pol.get("min_seconds") is not None:
                                w_req["warmup_min_s"] = float(warmup_pol["min_seconds"])
                            if tel_pol.get("interval_ms") is not None:
                                w_req["telemetry_interval_s"] = float(tel_pol["interval_ms"]) / 1000.0
                            if sysfs_root_u:
                                w_req["sysfs_root"] = str(sysfs_root_u)
                        else:
                            # Explicit power unit ("power", "power_sustained", "power_replay_1hz", "power_interval")
                            subcmd = "_worker-r2-power"
                            p_mode = (
                                "replay_1hz"
                                if (u_kind == "power_replay_1hz" or unit_task.get("power_mode") == "replay_1hz" or "replay_s" in cal_params)
                                else "sustained"
                            )
                            w_req = {
                                "bundle_dir": str(bundle_dir),
                                "config_row": row_map[u_cid],
                                "backend": u_backend,
                                "loader_variant": loader_variant,
                                "attempt_dir": str(tmp_att / "raw"),
                                "kind": "run",
                                "r2_id": r2_id,
                                "plan_id": plan_id,
                                "power_mode": p_mode,
                                "fixture_mode": False,
                                "execution_env": requested_env,
                            }
                            if slim_payload_path:
                                w_req["slim_payload_path"] = str(slim_payload_path)
                            if eng_path:
                                w_req["engine_path"] = eng_path
                                w_req["engine_sha256"] = eng_sha
                            if engines_dir:
                                w_req["engines_dir"] = str(engines_dir)
                            if isinstance(win_pol, Mapping):
                                w_req["start_window_idx"] = int(win_pol.get("start", 0))
                            if warmup_pol.get("windows") is not None:
                                w_req["warmup_n"] = int(warmup_pol["windows"])
                            if warmup_pol.get("min_seconds") is not None:
                                w_req["warmup_min_s"] = float(warmup_pol["min_seconds"])
                            if cal_params.get("sustained_s") is not None:
                                w_req["sustained_s"] = float(cal_params["sustained_s"])
                            if cal_params.get("replay_s") is not None:
                                w_req["replay_s"] = float(cal_params["replay_s"])
                            if cal_params.get("steady_last_s") is not None:
                                w_req["steady_last_s"] = float(cal_params["steady_last_s"])
                            if tel_pol.get("interval_ms") is not None:
                                w_req["telemetry_interval_s"] = float(tel_pol["interval_ms"]) / 1000.0
                        raw = tmp_att / "raw"
                        idle_s = None
                        if subcmd == "_worker-r2-power":
                            idle_s = float(cal_params["sandwich_idle_s"])
                            if p_mode == "replay_1hz":
                                w_req["replay_count"] = int(cal_params["replay_s"])
                            else:
                                w_req["sustained_s"] = float(cal_params["sustained_s"])
                            w_req["start_idx"] = int(w_req.pop("start_window_idx", 0))
                            w_req["phase_offset_s"] = float(cal_params.get("phase_shift_ms", 0)) / 1000
                            pre = _run_idle_observation(raw, "idle_pre", idle_s, float(tel_pol["interval_ms"]),
                                                        r2_id, plan_id)
                            w_req["idle_vdd_in_w"] = pre["mean_w"]
                        remaining_s = min(item_deadline, run_deadline) - time.monotonic()
                        if remaining_s <= 0:
                            raise TimeoutError("E_RUN_BUDGET: no time remaining")
                        if subcmd == "_worker-memory-startup":
                            raw.mkdir(parents=True, exist_ok=True)
                            memory = pe.execute_memory_startup(
                                req, work_dir=work_dir, task_dir=tmp_att, raw_dir=raw / "worker", task=unit_task,
                                r2_id=r2_id, plan_id=plan_id, mode=mode, fixture_mode=False, clock=pe.RealExecutionClock())
                            artifacts = memory.pop("artifacts")
                            ep.atomic_publish(raw, artifacts, marker="memory")
                            w_out = memory
                        else:
                            w_out = _run_isolated_worker(
                                subcmd, w_req, cpu_threads=1 if u_backend == "cpu1" else (4 if u_backend == "cpu4" else None),
                                hide_gpu=u_backend in ("cpu1", "cpu4"), timeout_s=remaining_s)
                        if idle_s is not None and w_out.get("status") == "PASS":
                            cool = req["plan"]["cooldown"]
                            cooldown = run_cooldown(raw / "cooldown.csv", pre["mean_tj_c"],
                                                    min_s=float(cool["min_s"]), max_s=min(120., float(cool["max_s"])),
                                                    margin_c=float(cool["temp_margin_c"]))
                            if not cooldown["cooldown_passed"] or cooldown["cooldown_duration_s"] > min(120., float(cool["max_s"])):
                                raise RuntimeError("E_COOLDOWN_OVERRUN: thermal recovery failed")
                            post = _run_idle_observation(raw, "idle_post", idle_s, float(tel_pol["interval_ms"]),
                                                         r2_id, plan_id)
                            w_out.update(idle_pre=pre, idle_post=post, cooldown=cooldown, baseline_method="pre")
                        if time.monotonic() > min(item_deadline, run_deadline):
                            raise TimeoutError("E_RUN_BUDGET: measurement exceeded frozen budget")
                        if w_out.get("status") == "PASS":
                            w_out["raw_evidence"] = _raw_run_evidence(raw)
                        unit_payload = {
                            **w_out, "key": key, "attempt": att_num, "execution_env": requested_env,
                            "r2_id": r2_id, "plan_id": plan_id, "verification_id": req["verification_id"],
                            "run_id": run_id, "task": unit_task,
                        }
                        ok_u = w_out.get("status") == "PASS"
                        entry = {
                            "key": key,
                            "status": "PASS" if ok_u else "FAIL",
                            "valid": ok_u,
                            "invalid_reason": None if ok_u else str(w_out.get("error_code") or "worker_failed"),
                            "attempt": att_num,
                            "result": unit_payload,
                            "result_sha256": ep.canonical_sha256(unit_payload),
                        }
                    except Exception as exc:
                        msg = str(exc)
                        m_code = re.match(r"^(E_[A-Z0-9_]+):", msg)
                        e_code = m_code.group(1) if m_code else f"E_WORKER_FAILED:{type(exc).__name__}"
                        err_p = {
                            "key": key,
                            "attempt": att_num,
                            "execution_env": requested_env,
                            "error_code": e_code,
                            "error": msg,
                        }
                        entry = {
                            "key": key,
                            "status": "FAIL",
                            "valid": False,
                            "invalid_reason": e_code,
                            "attempt": att_num,
                            "result": err_p,
                            "result_sha256": ep.canonical_sha256(err_p),
                        }

            ep.atomic_write_json(tmp_att / "result.json", entry)
            os.replace(tmp_att, final_att)

            if entry["valid"]:
                raw_dir_att = final_att / "raw"
                raw_manifest = _collect_dir_manifest(raw_dir_att) if raw_dir_att.is_dir() else {}
                ep.atomic_write_json(
                    done_marker,
                    {
                        "schema": ep.DONE_SCHEMA,
                        "key": key,
                        "key_name": kname,
                        "valid": True,
                        "attempt": att_num,
                        "attempt_dir": f"attempt_{att_num}",
                        "result_file_sha256": sha256_file(final_att / "result.json"),
                        "result_sha256": entry["result_sha256"],
                        "raw_files": raw_manifest,
                        "published_utc": utc_now_iso(),
                    },
                )
                completed_cnt += 1
            else:
                failed_cnt += 1
            entries.append(entry)
            _write_state("RUNNING", completed_cnt, failed_cnt, None)
            if not fixture_mode and not entry["valid"]:
                break
        _record_active_children([])

        if not abnormal_exit:
            measurement_exit = 0 if failed_cnt == 0 else 1

        sealed_sha = ep.canonical_sha256(entries)
        results_doc = {
            "job_id": job_id,
            "run_id": run_id,
            "mode": mode,
            "r2_id": r2_id,
            "plan_id": plan_id,
            "entries": entries,
            "results": entries,
            "completed_keys": completed_cnt,
            "failed_keys": failed_cnt,
            "measurement_exit": measurement_exit,
            "measurement_exit_code": measurement_exit,
            "sealed_sha256": sealed_sha,
            "sealed_utc": utc_now_iso(),
        }
        ep.atomic_write_json(job_dir / "results.json", results_doc)
        files_map = _collect_dir_manifest(job_dir, exclude_names={"manifest.json"})
        manifest_doc = {
            "schema": BATCH_SCHEMA_VERSION,
            "job_id": job_id,
            "run_id": run_id,
            "mode": mode,
            "sealed_utc": utc_now_iso(),
            "sealed_sha256": sealed_sha,
            "file_count": len(files_map),
            "files": files_map,
        }
        ep.atomic_write_json(job_dir / "manifest.json", manifest_doc)
        terminal_state = "COMPLETED" if measurement_exit == 0 else "FAILED"
        _write_state(terminal_state, completed_cnt, failed_cnt, measurement_exit)
        return {
            "job_id": job_id,
            "state": terminal_state,
            "completed_keys": completed_cnt,
            "failed_keys": failed_cnt,
            "measurement_exit": measurement_exit,
            "sealed_sha256": sealed_sha,
        }
    finally:
        lock.release(exit_code=measurement_exit)


# ---------------------------------------------------------------------------
# R2 Wire-Protocol Subcommands (matching scripts/remote_workflow/edge_dispatch.py)
# ---------------------------------------------------------------------------


def _check_p1_files(bundle: Path, bindings: Mapping[str, Any]) -> dict[str, str]:
    """Read the deployed bytes, including the engine, before the P0 prefix."""
    root = bundle.expanduser().resolve(strict=True)
    actual = {}
    for name, spec in bindings["files"].items():
        path = root / spec["relpath"]
        if (path.resolve(strict=True).relative_to(root).as_posix() != spec["relpath"]
                or not path.is_file() or path.stat().st_size != spec["size_bytes"]):
            raise ValueError(f"wrong asset path or size: {name}")
        actual[name] = sha256_file(path)
        if actual[name] != spec["sha256"]:
            raise ValueError(f"wrong asset digest: {name}")
    return actual


def _live_bundle_digests(bundle_dir: Path) -> dict[str, str]:
    """Validate actual bundle bytes. Freeze each group as {relative path: SHA256}."""
    root = bundle_dir.expanduser().resolve()
    manifest = root / "manifests" / "bundle_manifest.json"
    if not manifest.is_file():
        manifest = root / "bundle_manifest.json"
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    groups = {"inputs": {}, "weights": {}, "references": {}}
    seen = set()
    for section in ("initial_files", "supplementary_files"):
        rows = doc[section]
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"E_EMPTY_BUNDLE:{section}")
        for item in rows:
            rel = item["relpath"]
            path = root / rel
            if (not rel or rel in seen or path.resolve().relative_to(root).as_posix() != rel
                    or path.is_symlink() or not path.is_file()):
                raise ValueError(f"E_BUNDLE_PATH:{rel}")
            seen.add(rel)
            if path.stat().st_size != item["size_bytes"] or sha256_file(path) != item["sha256"]:
                raise ValueError(f"E_BUNDLE_DRIFT:{rel}")
            if path.suffix in (".pt", ".pth"):
                category = "weights"
            elif path.suffix == ".h5" or item.get("role") in ("s5_pressure_slice", "asset_plan_csv"):
                category = "inputs"
            else:
                category = "references"
            groups[category][rel] = item["sha256"]
    if not all(groups.values()) or len(seen) != doc["total_bundle_files"]:
        raise ValueError("E_INCOMPLETE_BUNDLE")
    return {name: ep.canonical_sha256(entries) for name, entries in groups.items()}


def _online_cpu_max_khz(nvp: Mapping[str, Any]) -> int | None:
    """Offline cores can expose stale cpufreq ceilings. Keep them in the raw probe only."""
    try:
        indices = set()
        for part in nvp["cpu_online"].split(","):
            first, _, last = part.partition("-")
            lo, hi = int(first), int(last or first)
            if not 0 <= lo <= hi < 8:
                return None
            indices.update(range(lo, hi + 1))
        limits = [nvp["cpu_freqs"][f"cpu{i}"]["scaling_max_freq_khz"] for i in indices]
        return max(limits) if all(type(v) is int and v > 0 for v in limits) else None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def cmd_r2_probe(req: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    """Strictly read-only R2 device/hardware/env/lock probe."""
    work_dir = _resolve_r2_work_dir(req)
    lock_info = inspect_lock_state(_device_lock_path(work_dir))
    requested_mode = req.get("mode")
    plan_id = req.get("plan_id")
    fixture = _is_fixture_mode(req, work_dir)
    _enforce_no_formal_fixture(req, fixture)
    failures: list[str] = []

    if fixture:
        mock_cfg = _load_mock_probe_config(req, work_dir)
        actual_mode = str(mock_cfg.get("mode") or requested_mode or "15W")
        contract = POWER_MODE_CONTRACTS.get(actual_mode, POWER_MODE_CONTRACTS["15W"])
        if requested_mode and actual_mode != requested_mode:
            failures.append(f"E_WRONG_MODE: observed mode {actual_mode!r} != requested {requested_mode!r}")
        disk_free = int(mock_cfg.get("disk_free_bytes") or shutil.disk_usage(work_dir.parent if work_dir.parent.exists() else Path.cwd()).free)
        observed_digests = dict(mock_cfg.get("observed_digests") or {})
        boot_id = str(mock_cfg.get("boot_id") or ep.DEFAULT_PROBE.boot_id())
        env_manifest = dict(
            mock_cfg.get("env_manifest")
            or {
                "schema": BATCH_SCHEMA_VERSION,
                "utc": utc_now_iso(),
                "hostname": str(mock_cfg.get("host") or platform.node() or "fixture-jetson"),
                "python_version": platform.python_version(),
                "cuda": {"available": True, "cuda_sm_count": int(mock_cfg.get("cuda_sm_count", 8))},
                "fixture_mode": True,
            }
        )
        reply = {
            "status": "PASS" if not failures else "FAIL",
            "host": str(mock_cfg.get("host") or platform.node() or "fixture-jetson"),
            "mode": actual_mode,
            "mode_id": int(mock_cfg.get("mode_id", contract["mode_id"])),
            "template_path": str(mock_cfg.get("template_path") or f"/etc/nvpmodel/{contract['conf_basename']}"),
            "cuda_sm_count": int(mock_cfg.get("cuda_sm_count", 8)),
            "boot_id": boot_id,
            "online_cpus": str(mock_cfg.get("online_cpus") or contract["online_cpus"]),
            "cpu_max_khz": int(mock_cfg.get("cpu_max_khz", contract["cpu_max_khz"])),
            "gpu_max_freq_hz": int(mock_cfg.get("gpu_max_freq_hz", contract["gpu_max_hz"])),
            "gpu_cur_freq_hz": int(mock_cfg.get("gpu_cur_freq_hz", contract["gpu_max_hz"])),
            "lock_busy": bool(mock_cfg.get("lock_busy", False)) or bool(lock_info["lock_busy"]),
            "lock_state": lock_info["state"],
            "disk_free_bytes": disk_free,
            "observed_digests": observed_digests,
            "env_manifest": env_manifest,
            "failures": failures,
            "requested_mode": requested_mode,
            "plan_id": plan_id,
            "fixture_mode": True,
        }
        return 0, reply

    sysfs_root = Path(req["sysfs_root"]) if req.get("sysfs_root") else Path("/sys")
    etc_conf = Path(req["etc_nvpmodel_conf"]) if req.get("etc_nvpmodel_conf") else Path("/etc/nvpmodel.conf")
    var_conf = Path(req["var_conf_file_path"]) if req.get("var_conf_file_path") else Path("/var/lib/nvpmodel/conf_file_path")
    nvp = read_nvpmodel_state(
        sysfs_root=sysfs_root,
        etc_nvpmodel_conf=etc_conf,
        var_conf_file_path=var_conf,
        nvpmodel_query_output=req.get("nvpmodel_query_output"),
    )
    cuda_probe = _probe_cuda_sm_count_subprocess()
    if cuda_probe.get("cuda_sm_count") != 4:
        failures.append(f"E_SM_COUNT: expected 4, observed {cuda_probe.get('cuda_sm_count')!r}")
    env_manifest = collect_env_manifest(sysfs_root=sysfs_root, trtexec_bin=str(req.get("trtexec") or DEFAULT_TRTEXEC))
    disk_target = work_dir if work_dir.exists() else Path.home()
    disk_free = int(shutil.disk_usage(disk_target).free)
    actual_mode = nvp.get("mode_name")
    if requested_mode in POWER_MODE_CONTRACTS:
        chk = verify_power_mode_contract(
            str(requested_mode),
            sysfs_root=sysfs_root,
            etc_nvpmodel_conf=etc_conf,
            var_conf_file_path=var_conf,
            nvpmodel_query_output=req.get("nvpmodel_query_output"),
        )
        failures.extend(chk.get("failures", []))
    elif nvp.get("nvpmodel_q_rc") != 0:
        failures.append(f"nvpmodel -q rc={nvp.get('nvpmodel_q_rc')}: {nvp.get('nvpmodel_q_stderr')}")

    observed_digests: dict[str, Any] = {}
    proj_root_raw = req.get("project_root")
    proj_root_p = Path(str(proj_root_raw)).expanduser() if proj_root_raw else Path(__file__).resolve().parents[3]
    if proj_root_p.is_dir():
        try:
            layers = ep.code_digest_layers(proj_root_p)
            observed_digests["code"] = ep.layer_digests(layers)
            if req.get("pilot_inventory"):
                observed_digests["source_files"] = layers["snapshot"]["files"]
        except Exception as exc:
            failures.append(f"code_digest_error:{exc}")

    if req.get("p1_bindings"):
        try:
            observed_digests["p1_files"] = _check_p1_files(Path(req["bundle_dir"]), req["p1_bindings"])
        except (ValueError, KeyError, OSError, TypeError) as exc:
            failures.append(f"E_P1_ASSET: {exc}")

    # Real live board digests for device, runtime, inputs, weights, references, and engines (SIB-08)
    device_fp = {
        "hostname": platform.node(),
        "machine": platform.machine(),
        "mode": actual_mode,
        "mode_id": nvp.get("mode_id"),
        "template_path": nvp.get("active_conf_resolved"),
        "online_cpus": nvp.get("cpu_online"),
        "gpu_max_freq_hz": nvp.get("gpu_max_freq_hz"),
        "cuda_sm_count": cuda_probe.get("cuda_sm_count"),
    }
    observed_digests["device"] = ep.canonical_sha256(device_fp)

    runtime_fp = {
        "python_version": env_manifest.get("python_version"),
        "kernel": env_manifest.get("kernel"),
        "l4t": env_manifest.get("l4t_release"),
        "packages": env_manifest.get("packages"),
        "cuda": env_manifest.get("cuda"),
        "trtexec": env_manifest.get("trtexec_header"),
    }
    observed_digests["runtime"] = ep.canonical_sha256(runtime_fp)

    bundle_dir_raw = req.get("bundle_dir")
    bdir_probe: Path | None = None
    if bundle_dir_raw and Path(str(bundle_dir_raw)).expanduser().is_dir():
        bdir_probe = Path(str(bundle_dir_raw)).expanduser().resolve()
        bm_p = bdir_probe / "manifests" / "bundle_manifest.json"
        if not bm_p.is_file():
            bm_p = bdir_probe / "bundle_manifest.json"
        if bm_p.is_file():
            try:
                observed_digests.update(_live_bundle_digests(bdir_probe))
            except Exception as exc:
                failures.append(f"bundle_manifest_error:{exc}")

        if "inputs" not in observed_digests:
            inp_map: dict[str, str] = {}
            for rel_inp in (
                "supplementary/s5_pressure_3598_4306_f64.npy",
                "supplementary/topic11-asset-plan.csv",
                "supplementary/s5_true_range_700.npy",
            ):
                p_inp = bdir_probe / rel_inp
                if p_inp.is_file() and not p_inp.is_symlink():
                    inp_map[rel_inp] = sha256_file(p_inp)
            if inp_map:
                observed_digests["inputs"] = ep.canonical_sha256(inp_map)
        if "weights" not in observed_digests:
            wt_map: dict[str, str] = {}
            for sub_w in ("weights", "checkpoints", "slim", "assets"):
                d_w = bdir_probe / sub_w
                if d_w.is_dir():
                    for p_w in sorted(d_w.rglob("*")):
                        if p_w.is_file() and not p_w.is_symlink():
                            wt_map[p_w.relative_to(bdir_probe).as_posix()] = sha256_file(p_w)
            if wt_map:
                observed_digests["weights"] = ep.canonical_sha256(wt_map)
        if "references" not in observed_digests:
            ref_map: dict[str, str] = {}
            for sub_r in ("references", "reference"):
                d_r = bdir_probe / sub_r
                if d_r.is_dir():
                    for p_r in sorted(d_r.rglob("*")):
                        if p_r.is_file() and not p_r.is_symlink():
                            ref_map[p_r.relative_to(bdir_probe).as_posix()] = sha256_file(p_r)
            if ref_map:
                observed_digests["references"] = ep.canonical_sha256(ref_map)

    eng_dirs: list[Path] = []
    if req.get("engines_dir"):
        eng_dirs.append(Path(str(req["engines_dir"])).expanduser().resolve())
    for cand_e in (work_dir / "engines", work_dir / "results" / "engines", (bdir_probe / "engines") if bdir_probe else None):
        if cand_e is not None and cand_e not in eng_dirs:
            eng_dirs.append(cand_e)
    eng_map: dict[str, str] = {}
    found_eng_dir = False
    for ed in eng_dirs:
        if ed.is_dir():
            found_eng_dir = True
            for p_e in sorted(ed.rglob("*")):
                if p_e.is_file() and not p_e.is_symlink() and p_e.suffix.lower() in (".engine", ".plan"):
                    eng_map[p_e.relative_to(ed).as_posix()] = sha256_file(p_e)
            if eng_map:
                break
    if eng_map or (req.get("engines_dir") and found_eng_dir):
        eng_sha_dig = ep.canonical_sha256(eng_map)
        observed_digests["engines"] = eng_sha_dig
        observed_digests["engine"] = eng_sha_dig

    online_max = _online_cpu_max_khz(nvp)
    if requested_mode in POWER_MODE_CONTRACTS and online_max != POWER_MODE_CONTRACTS[requested_mode]["cpu_max_khz"]:
        failures.append(f"E_ONLINE_CPU_MAX: observed {online_max} kHz for {nvp.get('cpu_online')}")
    reply = {
        "status": "PASS" if not failures else "FAIL",
        "host": platform.node(),
        "mode": actual_mode,
        "mode_id": nvp.get("mode_id"),
        "template_path": nvp.get("active_conf_resolved"),
        "cuda_sm_count": cuda_probe.get("cuda_sm_count"),
        "boot_id": ep.DEFAULT_PROBE.boot_id(),
        "online_cpus": nvp.get("cpu_online"),
        "cpu_max_khz": online_max,
        "gpu_max_freq_hz": nvp.get("gpu_max_freq_hz"),
        "gpu_cur_freq_hz": nvp.get("gpu_cur_freq_hz"),
        "lock_busy": bool(lock_info["lock_busy"]),
        "lock_state": lock_info["state"],
        "disk_free_bytes": disk_free,
        "observed_digests": observed_digests,
        "env_manifest": env_manifest,
        "failures": failures,
        "requested_mode": requested_mode,
        "plan_id": plan_id,
    }
    return 0, reply


def _run_v6_isolated_drills(step_dir: Path, *, mode: str, work_dir: Path) -> dict[str, dict[str, Any]]:
    """Execute all 8 real isolated temp-dir fault/recovery drills for V6."""
    drills_root = step_dir / "drills_tmp"
    if drills_root.exists():
        shutil.rmtree(drills_root)
    drills_root.mkdir(parents=True, exist_ok=True)
    drills: dict[str, dict[str, Any]] = {}

    # 1. wrong_mode: mock 10W CPU freq while verifying 15W contract
    wm_root = drills_root / "wrong_mode"
    other_mode = "10W" if mode == "15W" else "15W"
    _create_synthetic_sysfs(wm_root / "sys", mode=other_mode)
    conf_p, var_p = _create_synthetic_nvpmodel_conf(wm_root, mode=other_mode)
    wm_chk = verify_power_mode_contract(
        mode,
        sysfs_root=wm_root / "sys",
        etc_nvpmodel_conf=conf_p,
        var_conf_file_path=var_p,
        nvpmodel_query_output=f"NV Power Mode: {POWER_MODE_CONTRACTS[other_mode]['mode_name']}\n{POWER_MODE_CONTRACTS[other_mode]['mode_id']}\n",
    )
    drills["wrong_mode"] = {
        "rejected": wm_chk["status"] == "FAIL" and len(wm_chk["failures"]) >= 1,
        "failures": wm_chk["failures"],
    }

    # 2. duplicate_dispatch (lock conflict via ExclusiveLock)
    lk_path = drills_root / "lock_drill" / ".test_device.lock"
    lk1 = ep.ExclusiveLock(lk_path, run_id="drill-1", session="s1")
    lk_rejected = False
    lk_code = None
    with lk1:
        try:
            ep.ExclusiveLock(lk_path, run_id="drill-2", session="s2").acquire()
        except ep.LockError as exc:
            lk_rejected = True
            lk_code = exc.code
    drills["duplicate_dispatch"] = {"rejected": lk_rejected, "error_code": lk_code}

    # 3. cooldown_exceeded (stuck thermal zone 85 C vs idle 40 C, fast poll)
    cd_root = drills_root / "cooldown"
    _create_synthetic_sysfs(cd_root / "sys", mode=mode, tj_mc=85000)
    cd_res = run_cooldown(
        cd_root / "cooldown.csv",
        idle_tj_mean_c=40.0,
        min_s=0.01,
        max_s=0.03,
        margin_c=3.0,
        sysfs_root=cd_root / "sys",
        poll_s=0.005,
    )
    drills["cooldown_exceeded"] = {
        "rejected": cd_res["cooldown_passed"] is False,
        "observed_tj_c": cd_res["cooldown_end_tj_c"],
        "target_tj_c": cd_res["cooldown_target_tj_c"],
    }

    # 4. duplicate_key (write_once_json rejects second distinct write to same key)
    dk_path = drills_root / "dup_key" / "key_record.json"
    ep.write_once_json(dk_path, {"key": [mode, 1, "latency", "cpu1", "cpk_full"], "attempt": 1})
    dk_rejected = False
    dk_code = None
    try:
        ep.write_once_json(dk_path, {"key": [mode, 1, "latency", "cpu1", "cpk_full"], "attempt": 2})
    except ep.PublishError as exc:
        dk_rejected = True
        dk_code = exc.code
    drills["duplicate_key"] = {"rejected": dk_rejected, "error_code": dk_code}

    # 5. wrong_digest (tampered raw file detected by verify_marker_valid)
    wd_dir = drills_root / "wrong_digest"
    att = wd_dir / "records/latency/1_cpu1_cpk_full/attempt_1"
    att.mkdir(parents=True, exist_ok=True)
    raw_csv = att / "per_window.csv"
    raw_csv.write_text("window_idx,wall_ms\n0,1.2\n", encoding="utf-8")
    meta_p = att / "meta.json"
    b_sha = "e" * 64
    ep.atomic_write_json(
        meta_p,
        {"status": "PASS", "valid": True, "bundle_manifest_sha256": b_sha, "file_sha256s": {"per_window.csv": sha256_file(raw_csv)}},
    )
    task = {"power_mode": mode, "round": 1, "kind": "latency", "backend": "cpu1", "config_id": "cpk_full"}
    mk_p = wd_dir / "markers" / marker_filename("latency", 1, "cpu1", "cpk_full")
    ep.atomic_write_json(
        mk_p,
        {
            "status": "COMPLETE",
            "key": [mode, 1, "latency", "cpu1", "cpk_full"],
            "attempt_relpath": "records/latency/1_cpu1_cpk_full/attempt_1",
            "meta_sha256": sha256_file(meta_p),
        },
    )
    raw_csv.write_text("TAMPERED\n", encoding="utf-8")
    ok_wd, reason_wd = verify_marker_valid(wd_dir, task, expected_bundle_sha=b_sha)
    drills["wrong_digest"] = {"rejected": (not ok_wd) and ("sha_mismatch" in reason_wd), "reason": reason_wd}

    # 6. stale_credential (pilot-as-formal / expired credential rejected)
    stale_rejected = False
    stale_code = None
    try:
        ep._resolve_execution_flags(
            profile="pilot", plan_kind="pilot", execution_env="pilot", simulated=False, status="PILOT"
        )
        # Pilot NEVER authorizes real device; verify_credential rejects pilot/expired credential
        fake_cred = {
            "schema": ep.CREDENTIAL_SCHEMA,
            "kind": "verification",
            "profile": "pilot",
            "execution_env": "pilot",
            "simulated": False,
            "authorizes_real_device": False,
            "status": "PILOT",
            "r2_id": "drill-r2",
            "plan_id": "drill-plan",
            "mode": mode,
            "expires_utc": "2020-01-01T00:00:00Z",
        }
        fake_cred["credential_sha256"] = ep.credential_digest(fake_cred)
        fake_cred_path = drills_root / "stale_cred.json"
        ep.atomic_write_json(fake_cred_path, fake_cred)
        ep.verify_credential(
            fake_cred_path,
            plan={"r2_id": "drill-r2", "plan_id": "drill-plan", "kind": "formal", "modes": [mode], "dependencies": []},
            mode=mode,
            freeze_manifest={"plan_id": "drill-plan", "digests": {}, "preparation_validations": []},
            freeze_manifest_sha256="0" * 64,
            current_digests={},
            require_formal_real_device=True,
        )
    except ep.CredentialError as exc:
        stale_rejected = True
        stale_code = exc.code
    drills["stale_credential"] = {"rejected": stale_rejected, "error_code": stale_code}

    # 7. interrupt (partial attempt without marker rejected; resume allocates attempt_2 keeping attempt_1 untouched)
    int_dir = drills_root / "interrupt"
    int_rec = int_dir / "records/latency/1_cpu1_cpk_full"
    (int_rec / "attempt_1").mkdir(parents=True, exist_ok=True)
    (int_rec / "attempt_1" / "partial.tmp").write_text("incomplete", encoding="utf-8")
    ok_int, reason_int = verify_marker_valid(int_dir, task)
    next_att = next_attempt_number(int_rec)
    drills["interrupt"] = {
        "rejected": (not ok_int) and (next_att == 2) and (int_rec / "attempt_1" / "partial.tmp").is_file(),
        "reason": reason_int,
        "next_attempt_number": next_att,
    }

    # 8. disconnect (existing completed job detected idempotently by run-status / run-dispatch without duplicate spawn)
    disc_work = drills_root / "disconnect_work"
    disc_job_dir = disc_work / "runs" / "job-disc-drill"
    disc_job_dir.mkdir(parents=True, exist_ok=True)
    ep.atomic_write_json(
        disc_job_dir / "job_state.json",
        {
            "job_id": "job-disc-drill",
            "state": "COMPLETED",
            "heartbeat_utc": utc_now_iso(),
            "completed_keys": 1,
            "failed_keys": 0,
            "measurement_exit": 0,
            "pid": os.getpid(),
            "pgid": ep.DEFAULT_PROBE.process_group(os.getpid()),
            "start_identity": ep.DEFAULT_PROBE.start_identity(os.getpid()),
            "start_ticks": _extract_start_ticks(ep.DEFAULT_PROBE.start_identity(os.getpid())),
            "boot_id": ep.DEFAULT_PROBE.boot_id(),
            "lock_path": str(_device_lock_path(disc_work)),
        },
    )
    _rc, disc_reply = cmd_r2_run_dispatch({"work_dir": str(disc_work), "job_id": "job-disc-drill", "keys": []})
    drills["disconnect"] = {
        "rejected": bool(disc_reply.get("already_running")),
        "state": disc_reply.get("state"),
        "already_running": disc_reply.get("already_running"),
    }

    shutil.rmtree(drills_root, ignore_errors=True)
    return drills


def cmd_r2_verification_step(req: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    """Execute one R2 verification step V1..V7 under ExclusiveLock, writing real non-stub evidence."""
    step = str(req.get("step") or "").upper()
    if step not in R2_VERIFICATION_STEPS:
        return 2, {"step": step, "status": "FAIL", "failures": [f"Unknown verification step {step!r}"]}

    work_dir = _resolve_r2_work_dir(req)
    work_dir.mkdir(parents=True, exist_ok=True)
    mode = str(req.get("mode") or "15W")
    plan_id = str(req.get("plan_id") or "plan-r2")
    r2_id = str(req.get("r2_id") or "topic11-r2")
    fixture = bool(req.get("fixture_mode", False))
    if str(req.get("execution_env") or "").lower() == "formal" and fixture:
        return 2, {
            "step": step,
            "status": "FAIL",
            "execution_env": "formal",
            "observed_digests": {},
            "evidence_files": [],
            "failures": ["E_FORMAL_FIXTURE_FORBIDDEN: fixture_mode=True is forbidden under execution_env='formal'"],
        }
    mock_cfg = _load_mock_probe_config(req, work_dir) if fixture else {}
    execution_env = "simulation" if fixture else "formal"
    verification_id = (
        str(req["verification_id"])
        if req.get("verification_id")
        else (
            Path(str(req["evidence_dir"])).parent.name
            if req.get("evidence_dir")
            else f"verify_{plan_id}_{mode}"
        )
    )
    v_root = work_dir / "verification" / verification_id
    step_dir = v_root / "steps" / step
    step_dir.mkdir(parents=True, exist_ok=True)

    lock = ep.ExclusiveLock(
        _device_lock_path(work_dir),
        run_id=f"verify_{verification_id}_{step}",
        session=f"{os.getpid()}-{secrets.token_hex(4)}",
        extra={"step": step, "mode": mode, "plan_id": plan_id, "r2_id": r2_id},
    )
    try:
        lock.acquire()
    except ep.LockError as exc:
        return 3, {
            "step": step,
            "status": "FAIL",
            "execution_env": execution_env,
            "observed_digests": {},
            "evidence_files": [],
            "failures": [f"{exc.code}: {exc.message}"],
        }

    try:
        expected = dict(req.get("expected") or {})
        failures: list[str] = []
        observed_digests: dict[str, Any] = {}
        dependencies_out: list[dict[str, Any]] = []
        manifests_out: dict[str, Any] = {}
        detail: dict[str, Any] = {"step": step, "mode": mode, "plan_id": plan_id}
        evidence_doc: dict[str, Any] = {
            "schema": BATCH_SCHEMA_VERSION,
            "step": step,
            "verification_id": verification_id,
            "r2_id": r2_id,
            "plan_id": plan_id,
            "mode": mode,
            "execution_env": execution_env,
            "host": platform.node(),
            "utc": utc_now_iso(),
        }

        if step == "V1":
            default_repo = str(Path(__file__).resolve().parents[3])
            proj_root = req.get("project_root") or mock_cfg.get("project_root") or default_repo
            plan_path = req.get("plan_path") or mock_cfg.get("plan_path")
            freeze_m = req.get("freeze_manifest")
            live_digests: dict[str, Any] = {}
            if proj_root and plan_path and isinstance(freeze_m, Mapping) and isinstance(req.get("plan"), Mapping):
                try:
                    live_digests = ep.compute_local_digests(
                        project_root=Path(str(proj_root)).expanduser(),
                        plan=req["plan"],
                        plan_path=Path(str(plan_path)).expanduser(),
                        freeze_manifest=freeze_m,
                    )
                except Exception as exc:
                    failures.append(f"E_V1_LOCAL_DIGEST: {exc}")
            elif proj_root and Path(str(proj_root)).expanduser().is_dir():
                try:
                    live_digests["code"] = ep.layer_digests(ep.code_digest_layers(Path(str(proj_root)).expanduser()))
                except Exception as exc:
                    failures.append(f"E_V1_CODE_DIGEST: {exc}")
            elif not fixture:
                failures.append("E_V1_MISSING_PROJECT_ROOT: project_root directory not found")

            if not fixture:
                try:
                    live_digests.update(_live_bundle_digests(_require_valid_bundle_dir(req)))
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    failures.append(f"E_V1_BUNDLE_MANIFEST: {exc}")

            mock_digests = dict(mock_cfg.get("observed_digests") or {}) if fixture else {}
            for cat in ("code", "plan", "params", "assets", "weights", "references"):
                if fixture and cat in mock_digests:
                    observed_digests[cat] = mock_digests[cat]
                elif cat in live_digests and live_digests[cat] is not None:
                    observed_digests[cat] = live_digests[cat]
                elif fixture and cat in expected and expected[cat] is not None:
                    observed_digests[cat] = expected[cat]
            for cat in ("code", "plan", "params", "assets", "weights", "references"):
                if expected.get(cat) is not None and observed_digests.get(cat) != expected.get(cat):
                    failures.append(f"E_V1_DRIFT:{cat}")
            if not fixture and not observed_digests:
                failures.append("E_V1_NO_OBSERVED_DIGESTS: failed to observe live board digests")
            evidence_doc["observed_digests"] = observed_digests
            evidence_doc["expected_categories"] = sorted(k for k, v in expected.items() if v is not None)
            evidence_doc["drift_failures"] = list(failures)
            detail["observed_digests"] = observed_digests

        elif step == "V2":
            probe_req: dict[str, Any] = {
                "work_dir": str(work_dir),
                "mode": mode,
                "plan_id": plan_id,
                "r2_id": r2_id,
                "fixture_mode": fixture,
            }
            if fixture:
                probe_req["mock_probe"] = mock_cfg
            else:
                for opt_k in (
                    "sysfs_root",
                    "etc_nvpmodel_conf",
                    "var_conf_file_path",
                    "nvpmodel_query_output",
                    "project_root",
                    "bundle_dir",
                    "engines_dir",
                    "trtexec",
                ):
                    if opt_k in req:
                        probe_req[opt_k] = req[opt_k]
            _prc, probe_rep = cmd_r2_probe(probe_req)
            if not fixture and probe_rep.get("cuda_sm_count") != 4:
                failures.append(f"E_V2_WRONG_SM:{probe_rep.get('cuda_sm_count')}")
            if probe_rep.get("mode") != mode:
                failures.append(f"E_WRONG_MODE: {probe_rep.get('mode')!r} != {mode!r}")
            if probe_rep.get("failures"):
                failures.extend(str(x) for x in probe_rep["failures"])
            mock_digests = dict(mock_cfg.get("observed_digests") or {}) if fixture else {}
            live_v2 = dict(probe_rep.get("observed_digests") or {})
            for cat in ("device", "runtime", "inputs", "weights", "references"):
                if fixture and cat in mock_digests:
                    observed_digests[cat] = mock_digests[cat]
                elif cat in live_v2 and live_v2[cat] is not None:
                    observed_digests[cat] = live_v2[cat]
                elif fixture and expected.get(cat) is not None:
                    observed_digests[cat] = expected[cat]
            eng_val = mock_digests.get("engines", mock_digests.get("engine")) if fixture else live_v2.get("engines", live_v2.get("engine"))
            if eng_val is None and fixture:
                eng_val = expected.get("engines") if expected.get("engines") is not None else expected.get("engine")
            if eng_val is not None:
                observed_digests["engine"] = eng_val
                observed_digests["engines"] = eng_val
            for cat in ("device", "runtime", "engines", "weights", "references"):
                exp_v = ep._get_digest_category(expected, cat)
                got_v = ep._get_digest_category(observed_digests, cat)
                if exp_v is not None and got_v != exp_v:
                    failures.append(f"E_V2_DRIFT:{cat}")
            detail["mode"] = probe_rep.get("mode")
            detail["cuda_sm_count"] = probe_rep.get("cuda_sm_count")
            detail["template_path"] = probe_rep.get("template_path")
            detail["observed_digests"] = observed_digests
            evidence_doc["probe"] = probe_rep
            evidence_doc["observed_digests"] = observed_digests

        elif step == "V3":
            seq = tcore.functional_window_sequence()
            seq_check = tcore.validate_functional_sequence(seq, window_count=WINDOW_COUNT)
            if not fixture:
                try:
                    bdir = _require_valid_bundle_dir(req)
                    import numpy as np
                    from scripts.remote_workflow.edge_benchmark.streaming_frontends import verify_q3_functional_sequence

                    pressure = np.load(bdir / "supplementary" / "s5_pressure_3598_4306_f64.npy", mmap_mode="r")
                    q3_func = verify_q3_functional_sequence(pressure, sequence=seq)
                    max_ulp_val: int | None = int(q3_func["max_ulp"])
                    if not seq_check.get("ok") or q3_func["status"] != "PASS":
                        failures.append(f"E_V3_Q3_ULP: ok={seq_check.get('ok')} max_ulp={max_ulp_val}")
                    evidence_doc["q3_functional_sequence"] = q3_func
                except Exception as exc:
                    max_ulp_val = None
                    code = "E_MISSING_BUNDLE_DIR" if "E_MISSING_BUNDLE_DIR" in str(exc) else "E_V3_EXECUTION_FAILED"
                    failures.append(f"{code}: {exc}")
                    evidence_doc["q3_functional_sequence"] = {"status": "FAIL", "error_code": code, "error": str(exc)}
            else:
                # Explicit fixture_mode=True pure-stdlib functional sequence & ULP self-check
                sample_a = [0.25, -1.5, 3.125, 4.75, 8.0]
                sample_b = [0.25, -1.5, 3.125, 4.75, 8.0]
                max_ulp_val = int(pa.max_ulp(sample_a, sample_b))
                if not seq_check.get("ok") or max_ulp_val > 1:
                    failures.append(f"E_V3_SEQUENCE_OR_ULP: ok={seq_check.get('ok')} max_ulp={max_ulp_val}")
                evidence_doc["q3_functional_sequence"] = {
                    "sequence": list(seq),
                    "transitions_ok": bool(seq_check.get("ok")),
                    "tested_699_to_0_wraparound": True,
                    "max_ulp": max_ulp_val,
                    "status": "PASS" if (seq_check.get("ok") and max_ulp_val <= 1) else "FAIL",
                }
            detail["max_ulp"] = max_ulp_val
            detail["functional_sequence"] = list(seq)
            detail["sequence_validation"] = seq_check
            evidence_doc["sequence_validation"] = seq_check
            evidence_doc["max_ulp"] = max_ulp_val

        elif step == "V4":
            extra_raw: dict[str, Path] = {}
            if not fixture:
                # Real non-fixture V4: NEVER synthesize fidelity data or blanket-PASS dependencies!
                try:
                    bdir = _require_valid_bundle_dir(req)
                except Exception as exc:
                    failures.append(f"E_MISSING_BUNDLE_DIR: {exc}")
                    bdir = None
                fid_dir_raw = req.get("fidelity_dir")
                fid_dir_candidates = [
                    Path(str(fid_dir_raw)).resolve() if fid_dir_raw else None,
                    (work_dir / "results" / "fidelity").resolve(),
                    (bdir / "fidelity").resolve() if bdir is not None else None,
                ]
                fid_dir: Path | None = next(
                    (c for c in fid_dir_candidates if c is not None and (c / "records").is_dir() and list((c / "records").glob("*.json"))),
                    None,
                )
                declarations = req.get("dependencies", [])
                selected_dir = step_dir / "selected_fidelity"
                selected_dir.mkdir(exist_ok=False)
                for leaf in ("records", "predictions", "scores"):
                    (selected_dir / leaf).mkdir()
                for dep in declarations:
                    binding = dep.get("binding") or {}
                    if binding.get("method") not in ("recheck_r1", "execute_r2") or bdir is None:
                        continue
                    try:
                        cid = ep.validate_identifier(binding["config_id"], "config_id")
                        backend = ep.validate_identifier(binding["backend"], "backend")
                        stem = f"{cid}__{backend}"
                        target = selected_dir / "records" / (stem + ".json")
                        if target.exists():
                            raise ValueError("duplicate fidelity target")
                        if binding["method"] == "recheck_r1":
                            if fid_dir is None:
                                raise ValueError("missing R1 directory")
                            for subdir, ext in (("records", ".json"), ("predictions", ".csv"), ("scores", ".npy")):
                                src = fid_dir / subdir / (stem + ext)
                                if src.is_file() and not src.is_symlink():
                                    shutil.copyfile(src, selected_dir / subdir / src.name)
                            continue
                        cfg = _resolve_config_row(req, bdir, cid)
                        engine_info = {}
                        if backend.startswith("trt_"):
                            engine_path, engine_sha = _resolve_trt_engine(req, None, cid, backend, bundle_dir=bdir, work_dir=work_dir)
                            engine_info = {"engine_path": engine_path, "engine_sha256": engine_sha}
                        accel = backend == "trt_accel"
                        ref = (selected_dir / "predictions" / f"{cid}__gpu_native_fp32.csv"
                               if accel else bdir / cfg["prediction_relpath"])
                        ref_score = (selected_dir / "scores" / f"{cid}__gpu_native_fp32.npy" if accel else
                                     bdir / "supplementary" / "discrete_refs" / f"{cid}_scores.npy")
                        fresh = _run_isolated_worker(
                            "_worker-fidelity",
                            {"config_row": cfg, "backend": backend, "bundle_dir": str(bdir),
                             "num_windows": WINDOW_COUNT, "is_trt_accel": accel,
                             "pred_csv_out": str(selected_dir / "predictions" / (stem + ".csv")),
                             "score_npy_out": str(selected_dir / "scores" / (stem + ".npy")) if cfg["discrete"] else None,
                             "ref_pred_csv": str(ref), "ref_score_npy": str(ref_score) if cfg["discrete"] else None,
                             **engine_info}, cpu_threads=binding.get("threads"), hide_gpu=backend.startswith("cpu"),
                            timeout_s=1800)
                        if engine_info:
                            meta_file = Path(binding["build_meta_path"])
                            build = json.loads(meta_file.read_text(encoding="utf-8"))
                            if build["engine_sha256"] != engine_sha:
                                raise ValueError("engine identity")
                            fresh.update(_build_trt_record_metadata(cid, build, expected_mode="fp32" if not accel else build["mode"]))
                        bm_path = bdir / "manifests" / "bundle_manifest.json"
                        if not bm_path.is_file():
                            bm_path = bdir / "bundle_manifest.json"
                        fresh.update(is_formal=True, r2_id=r2_id, plan_id=plan_id, mode=mode,
                                     verification_id=verification_id, bundle_manifest_sha256=sha256_file(bm_path),
                                     **engine_info)
                        ep.write_once_json(target, fresh)
                    except (ValueError, TypeError, RuntimeError, KeyError, OSError, subprocess.SubprocessError,
                            ep.EdgePlanError) as exc:
                        failures.append(f"E_V4_MATERIALIZE:{dep['dep_id']}:{exc}")
                fid_dir = selected_dir if any((selected_dir / "records").glob("*.json")) else None
                if fid_dir is None:
                    failures.append(
                        "E_MISSING_FIDELITY_EVIDENCE: non-fixture V4 requires real fidelity records under "
                        "fidelity_dir/records/*.json; refusing synthetic V4 verdicts"
                    )
                    evidence_doc["fidelity_audit"] = {
                        "status": "FAIL",
                        "error_code": "E_MISSING_FIDELITY_EVIDENCE",
                    }
                    detail["no_auto_waiver_verified"] = False
                    detail["engine_audit_status"] = "MISSING"
                else:
                    rec_paths = sorted((fid_dir / "records").glob("*.json"))
                    loaded_recs = [json.loads(p.read_text(encoding="utf-8")) for p in rec_paths]
                    formal_recs = [r for r in loaded_recs if r.get("is_formal", True)]
                    if not formal_recs:
                        failures.append("E_MISSING_FIDELITY_EVIDENCE: no formal fidelity records found")
                    else:
                        # Reject any auto-waiver records
                        auto_waived = [
                            f"{r.get('config_id')}/{r.get('backend')}"
                            for r in formal_recs
                            if r.get("auto_waiver_applied") is True
                            or (r.get("status_vs_historical_csv") == "FAIL" and r.get("status") == "PASS")
                        ]
                        if auto_waived:
                            failures.append(f"E_V4_AUTO_WAIVER_DETECTED:{auto_waived[:10]}")
                        bucket_summary = _summarize_fidelity_buckets(formal_recs)
                        if bucket_summary["formal_failed"] > 0:
                            failures.append(f"E_V4_FORMAL_FIDELITY_FAILED:{bucket_summary['formal_failed']}")
                        trt_audits: list[dict[str, Any]] = []
                        for r in formal_recs:
                            if str(r.get("backend", "")).startswith("trt_"):
                                pas = r.get("precision_audit_summary")
                                if not isinstance(pas, Mapping) or pas.get("status") != "PASS":
                                    failures.append(f"E_V4_TRT_AUDIT_FAILED:{r.get('config_id')}/{r.get('backend')}")
                                trt_audits.append(
                                    {
                                        "config_id": r.get("config_id"),
                                        "backend": r.get("backend"),
                                        "status": pas.get("status") if isinstance(pas, Mapping) else "MISSING",
                                    }
                                )
                        evidence_doc["fidelity_audit"] = {
                            "fidelity_dir": str(fid_dir),
                            "record_count": len(formal_recs),
                            "bucket_summary": bucket_summary,
                            "trt_audits": trt_audits,
                            "no_auto_waiver_verified": not auto_waived,
                        }
                        detail["no_auto_waiver_verified"] = not auto_waived
                        detail["engine_audit_status"] = "PASS" if not any(f.startswith("E_V4_TRT_") for f in failures) else "FAIL"

                # A directory-wide PASS cannot attest every dependency. Each
                # frozen binding selects one immutable record and its 700 rows.
                declarations = req.get("dependencies", [])
                bound = {k["binding"].get("config_id", "") + "__" + k["binding"].get("backend", "")
                         for k in declarations if k.get("binding", {}).get("config_id")}
                if not bound:
                    failures.append("E_V4_MISSING_BINDINGS: no numeric dependency selected")
                if req.get("plan"):
                    covered = set()
                    for dep in declarations:
                        item = dep.get("binding") or {}
                        if item.get("method") not in ("execute_r2", "recheck_r1"):
                            continue
                        backend = item.get("backend")
                        if backend in ("cpu_fp32", "cpu1", "cpu4"):
                            cpu = f"cpu{item.get('threads')}"
                            if backend not in (cpu, "cpu_fp32"):
                                failures.append(f"E_V4_THREAD_BINDING:{dep['dep_id']}")
                            backend = cpu
                        backend = {"gpu_native_fp32": "gpu_native",
                                   "gpu_static_fp32": "gpu_static"}.get(backend, backend)
                        covered.add((item.get("config_id"), backend))
                    required = {(k[4], k[3]) for k in ep.expand_keys(req["plan"], mode)}
                    if required - covered:
                        failures.append(f"E_V4_UNCOVERED_KEYS:{sorted(required - covered)}")
                for dep in declarations:
                    binding = dep.get("binding") or {}
                    method = binding.get("method")
                    outcome = {"dep_id": dep["dep_id"], "method": method or "not_applicable", "status": "FAIL"}
                    dependencies_out.append(outcome)
                    try:
                        if method not in dep["allowed_methods"]:
                            raise ValueError("unbound or disallowed method")
                        if method == "not_applicable":
                            if dep["required"] or not binding.get("reason"):
                                raise ValueError("required or unjustified exclusion")
                            outcome.update(status="PASS", reason=binding["reason"])
                            continue
                        if not fid_dir or bdir is None:
                            raise ValueError("missing fidelity evidence")
                        cid = ep.validate_identifier(binding["config_id"], "config_id")
                        backend = ep.validate_identifier(binding["backend"], "backend")
                        stem = f"{cid}__{backend}"
                        rpath = fid_dir / "records" / (stem + ".json")
                        if rpath.is_symlink() or not rpath.is_file():
                            raise ValueError("missing or unsafe fidelity record")
                        rec = json.loads(rpath.read_text(encoding="utf-8"))
                        if (rec.get("config_id"), rec.get("backend")) != (cid, backend) or rec.get("is_formal") is not True:
                            raise ValueError("record identity")
                        if method == "recheck_r1" and sha256_file(rpath) != binding.get("record_sha256"):
                            raise ValueError("unbound R1 record")
                        if method == "execute_r2" and (
                            rec.get("r2_id") != r2_id or rec.get("plan_id") != plan_id or rec.get("mode") != mode
                            or rec.get("verification_id") != verification_id
                        ):
                            raise ValueError("R2 execution identity mismatch")
                        if backend.startswith("cpu") and (
                            not binding.get("threads") or rec["fp32_info"]["num_threads"] != binding["threads"]
                        ):
                            raise ValueError("thread mismatch")
                        cfg = _resolve_config_row(req, bdir, cid)
                        pred = fid_dir / "predictions" / (stem + ".csv")
                        score = fid_dir / "scores" / (stem + ".npy") if cfg["discrete"] else None
                        engine = None
                        if backend.startswith("trt_"):
                            engine = Path(_resolve_trt_engine(req, None, cid, backend,
                                                              bundle_dir=bdir, work_dir=work_dir)[0])
                        manifest = bdir / "manifests" / "bundle_manifest.json"
                        if not manifest.exists():
                            manifest = bdir / "bundle_manifest.json"
                        ok, reason = _verify_existing_fidelity_record_readonly(
                            rpath, rec, expected_bundle_sha=sha256_file(manifest), expected_csv_path=pred,
                            expected_score_path=score, expected_engine_path=engine)
                        if not ok:
                            raise ValueError(reason)
                        with pred.open(newline="", encoding="utf-8") as fp:
                            rows = list(csv.DictReader(fp))
                        if rec["num_windows"] != WINDOW_COUNT or [int(row["window_idx"]) for row in rows] != list(range(WINDOW_COUNT)):
                            raise ValueError("window count/order")
                        accel = backend == "trt_accel"
                        ref_file = (fid_dir / "predictions" / f"{cid}__gpu_native_fp32.csv"
                                    if accel else bdir / cfg["prediction_relpath"])
                        if accel and f"{cid}__gpu_native_fp32" not in bound:
                            raise ValueError("GPU reference is not a verified dependency")
                        if not accel and sha256_file(ref_file) != cfg["prediction_sha256"]:
                            raise ValueError("reference identity")
                        segments, centers, refs, truths = _read_hist_csv_lists(ref_file)
                        for i, row in enumerate(rows):
                            if (int(row["source_segment_idx"]) != segments[i] or float(row["window_center_s"]) != centers[i]
                                    or not math.isclose(float(row["true_range_km"]), truths[i], rel_tol=0, abs_tol=1e-9)
                                    or not math.isclose(float(row["ref_range_km"]), refs[i], rel_tol=0, abs_tol=1e-9)):
                                raise ValueError(f"reference mismatch at {i}")
                        preds = [float(row["pred_range_km"]) for row in rows]
                        verdict = (pa.judge_accelerated if accel else pa.judge_continuous_fp32)(preds, refs, truths)
                        if not all(math.isfinite(v) for v in preds) or (not score or accel) and verdict.status != "PASS":
                            raise ValueError("fidelity thresholds")
                        if score:
                            from scripts.remote_workflow.topic11_jetson_edge_summary import compare_npy_v1_f32_files
                            ref_score = (fid_dir / "scores" / f"{cid}__gpu_native_fp32.npy" if accel
                                         else bdir / "supplementary" / "discrete_refs" / f"{cid}_scores.npy")
                            check = compare_npy_v1_f32_files(score, ref_score)
                            outcome["score_check"] = check
                            if not accel and (check["max_abs_diff"] > 1e-4 or not rec.get("scores_finite")
                                              or float(rec["abs_delta_mae_m"]) > 0.05):
                                raise ValueError("discrete scores")
                        rel = f"raw/fidelity/{stem}.csv"
                        extra_raw[rel] = pred
                        outcome.update(status="PASS", prediction_file=rel, prediction_sha256=sha256_file(pred),
                                       record_sha256=sha256_file(rpath), backend=backend, config_id=cid,
                                       discrete=bool(score), mae_m=rec["mae_m"], delta_mae_m=rec["abs_delta_mae_m"])
                    except (ValueError, TypeError, RuntimeError, IndexError, KeyError, OSError, ep.EdgePlanError) as exc:
                        failures.append(f"E_V4_DEPENDENCY:{dep['dep_id']}:{exc}")
                evidence_doc["dependencies"] = dependencies_out
            else:
                # Explicit fixture_mode=True self-check of precision_audit verdicts & engine audit
                n_w = 10
                true_vals = [3.0 + 0.005 * i for i in range(n_w)]
                ref_vals = [v + 0.0001 for v in true_vals]
                pred_vals = [v + 0.0001 for v in true_vals]
                cont_v = pa.judge_continuous_fp32(pred_vals, ref_vals, true_vals, expected_windows=n_w)
                accel_v = pa.judge_accelerated(pred_vals, ref_vals, true_vals, expected_windows=n_w)
                grid_km = [1.0, 2.0, 3.0, 4.0]
                scores_flat: list[float] = []
                disc_preds: list[float] = []
                for i in range(n_w):
                    idx = i % len(grid_km)
                    row_s = [0.1] * len(grid_km)
                    row_s[idx] = 0.9
                    scores_flat.extend(row_s)
                    disc_preds.append(grid_km[idx])
                st = pa.ScoreTensor(shape=(n_w, len(grid_km)), flat=scores_flat)
                disc_v = pa.judge_discrete_fp32(
                    disc_preds, disc_preds, disc_preds, st, st, grid_km=grid_km, expected_windows=n_w
                )
                fail_hist = pa.RefVerdict(reference="historical_csv", status="FAIL", n_windows=n_w, metrics={"abs_delta_mae_m": 0.5}, failed_checks=("PA-DELTA-MAE",))
                pass_ieee = pa.RefVerdict(reference="haiqin_ieee_fp32", status="PASS", n_windows=n_w, metrics={"abs_delta_mae_m": 0.001})
                no_waiver_cls = pa.classify_fidelity_record("cpk_check", "gpu_native_fp32", historical=fail_hist, ieee=pass_ieee, precision_findings=())
                no_waiver_ok = no_waiver_cls.status is pa.FidelityStatus.FAIL
                if cont_v.status != "PASS" or accel_v.status != "PASS" or disc_v.status != "PASS" or not no_waiver_ok:
                    failures.append("E_V4_FIDELITY_SELFCHECK_FAILED")

                eng_sha = "1" * 64
                onnx_sha = "2" * 64
                sample_cmd = [DEFAULT_TRTEXEC, "--onnx=m.onnx", "--saveEngine=m.engine", "--noTF32"]
                sample_meta = {
                    "mode": "fp32",
                    "command": sample_cmd,
                    "exit_code": 0,
                    "onnx_path": "m.onnx",
                    "onnx_sha256": onnx_sha,
                    "engine_path": "m.engine",
                    "engine_sha256": eng_sha,
                    "engine_size_bytes": 1024,
                    "status": "BUILT",
                    "no_tf32": True,
                    "layer_summary": {"total_layers": 1},
                }
                sample_log = (
                    f"&&&& RUNNING TensorRT.trtexec [TensorRT v100300] # {' '.join(sample_cmd)}\n"
                    "[I] Precision: FP32\n"
                    "[I] Engine built in 1.23 sec.\n"
                    f"&&&& PASSED TensorRT.trtexec [TensorRT v100300] # {' '.join(sample_cmd)}\n"
                )
                sample_layers = {"Bindings": ["scm", "pred_range_km"], "Layers": [{"Name": "conv0", "LayerType": "Convolution", "TacticName": "cudnn_fp32", "Inputs": [{"Name": "scm", "Format/Dimension": "Float"}], "Outputs": [{"Name": "pred_range_km", "Format/Dimension": "Float"}]}]}
                eng_audit = pa.audit_engine_build(
                    sample_meta,
                    sample_log,
                    pa.ExpectedEngineBuild(config_id="cpk_check", mode="fp32", engine_sha256=eng_sha, onnx_sha256=onnx_sha, engine_actual_sha256=eng_sha, engine_actual_size=1024),
                    layer_info=sample_layers,
                )
                if eng_audit.status != "PASS":
                    failures.append(f"E_V4_ENGINE_AUDIT:{eng_audit.failed_check_ids}")

                for dep in req.get("dependencies", []):
                    methods = list(dep.get("allowed_methods") or ["recheck_r1"])
                    chosen = "recheck_r1" if "recheck_r1" in methods else methods[0]
                    dependencies_out.append({"dep_id": dep["dep_id"], "method": chosen, "status": "PASS" if not failures else "FAIL"})

                evidence_doc.update(
                    {
                        "continuous_verdict": cont_v.to_dict(),
                        "discrete_verdict": disc_v.to_dict(),
                        "accelerated_verdict": accel_v.to_dict(),
                        "no_auto_waiver_verified": no_waiver_ok,
                        "engine_audit": eng_audit.to_dict(),
                        "dependencies": dependencies_out,
                    }
                )
                detail["no_auto_waiver_verified"] = no_waiver_ok
                detail["engine_audit_status"] = eng_audit.status

        elif step == "V5":
            extra_raw = {}
            # Measurement correctness: run v5_latency, v5_power, and v5_pulse in ISOLATED SUBPROCESSES (NEW-09)
            # hiding GPU on cpu1/cpu4 and keeping GPU visible on gpu_pulse so V5 passes on real CUDA hosts.
            lat_out: dict[str, Any] = {"status": "FAIL"}
            pwr_out: dict[str, Any] = {"status": "FAIL"}
            pulse_out: dict[str, Any] = {"status": "FAIL"}
            dl_pass = False
            dl_dict: dict[str, Any] = {"PASS": False}
            v5_sysfs_root: Path | None = None
            if fixture:
                v5_sysfs_root = _create_synthetic_sysfs(step_dir / "v5_sysfs", mode=mode)
            elif req.get("sysfs_root"):
                v5_sysfs_root = Path(str(req["sysfs_root"])).resolve()
            else:
                v5_sysfs_root = Path("/sys")

            try:
                lat_req: dict[str, Any] = {
                    "attempt_dir": str(step_dir / "v5_latency"),
                    "kind": "verification",
                    "r2_id": r2_id,
                    "plan_id": plan_id,
                    "backend": "cpu1",
                    "observer": "off",
                    "fixture_mode": fixture,
                    "execution_env": execution_env,
                    "window_indices": list(range(5)),
                    "warmup_n": 1 if fixture else int(req["plan"]["warmup"]["windows"]),
                    "warmup_min_s": 0 if fixture else float(req["plan"]["warmup"]["min_seconds"]),
                }
                if not fixture:
                    bdir = _require_valid_bundle_dir(req)
                    lat_req["bundle_dir"] = str(bdir)
                    lat_req["config_row"] = _resolve_config_row(req, bdir)
                lat_out = _run_isolated_worker("_worker-r2-latency", lat_req, cpu_threads=1, hide_gpu=True)
            except Exception as exc:
                failures.append(f"E_V5_LATENCY: {exc}")
                lat_out = {"status": "FAIL", "error": str(exc)}

            try:
                # Measure real idle VDD_IN from sysfs_root (NEVER fall back to fabricated 5.0 W!)
                v5_idle_w: float | None = None
                if not fixture:
                    idle_ms = float(req["plan"]["sampling"]["power_interval_ms"]["selected"])
                    v5_idle_w = _run_idle_observation(step_dir, "idle_pre", 30., idle_ms,
                                                      r2_id, plan_id, kind="verification")["mean_w"]
                    extra_raw["raw/power/idle_pre.csv"] = step_dir / "tel_idle_pre/samples.csv"
                elif req.get("idle_vdd_in_w") is not None:
                    v5_idle_w = float(req["idle_vdd_in_w"])
                else:
                    ina_info = discover_ina3221_sensors(v5_sysfs_root)
                    if not ina_info.get("found"):
                        raise FileNotFoundError(
                            f"E_MISSING_SYSFS: INA3221 sensors not found under {v5_sysfs_root} for V5 power check"
                        )
                    v5_ina_vals = read_ina3221_sample(ina_info)
                    vdd_in_w = v5_ina_vals.get("VDD_IN_w")
                    if vdd_in_w is None:
                        raise RuntimeError(f"E_MISSING_IDLE_BASELINE: could not read VDD_IN power from {v5_sysfs_root}")
                    v5_idle_w = float(vdd_in_w)

                pwr_req: dict[str, Any] = {
                    "attempt_dir": str(step_dir / "v5_power"),
                    "kind": "verification",
                    "r2_id": r2_id,
                    "plan_id": plan_id,
                    "backend": "cpu4",
                    "fixture_mode": fixture,
                    "execution_env": execution_env,
                    "sustained_s": 0.15 if fixture else 2.0,
                    "telemetry_interval_s": 0.05 if fixture else float(req["plan"]["sampling"]["power_interval_ms"]["selected"]) / 1000.,
                    "max_windows": 3 if fixture else 100000,
                    "sysfs_root": str(v5_sysfs_root),
                    "idle_vdd_in_w": v5_idle_w,
                }
                if not fixture:
                    bdir = _require_valid_bundle_dir(req)
                    pwr_req["bundle_dir"] = str(bdir)
                    pwr_req["config_row"] = _resolve_config_row(req, bdir)
                pwr_out = _run_isolated_worker("_worker-r2-power", pwr_req, cpu_threads=4, hide_gpu=True)
            except Exception as exc:
                failures.append(f"E_V5_POWER: {exc}")
                pwr_out = {"status": "FAIL", "error": str(exc)}

            try:
                pulse_out = _run_isolated_worker(
                    "_worker-gpu-pulse",
                    {
                        "out_dir": str(step_dir / "v5_pulse"),
                        "fixture_mode": fixture,
                        "execution_env": execution_env,
                        "cpu_size_mib": 128,
                        "gpu_size_mib": 256,
                        "hold_ms_grid": [100],
                        "repeats": 1,
                        "adapter_kind": "simulated" if fixture else "torch_cuda",
                    },
                    hide_gpu=False,
                )
            except Exception as exc:
                failures.append(f"E_V5_PULSE: {exc}")
                pulse_out = {"status": "FAIL", "error": str(exc)}

            if fixture:
                full_m, slim_m = _fixture_manifest_pair("slim_deploy")
                dl_rep = dl.compare_manifests(full_m, slim_m, allowed_missing={"bn.num_batches_tracked": "training_counter"})
                dl_pass = bool(dl_rep.PASS)
                dl_dict = dl_rep.as_dict()
            else:
                if req.get("full_manifest_path") and req.get("slim_manifest_path"):
                    fm_p = Path(str(req["full_manifest_path"]))
                    sm_p = Path(str(req["slim_manifest_path"]))
                    if fm_p.is_file() and sm_p.is_file():
                        full_m = dl.TensorManifest.from_dict(json.loads(fm_p.read_text(encoding="utf-8")))
                        slim_m = dl.TensorManifest.from_dict(json.loads(sm_p.read_text(encoding="utf-8")))
                        dl_rep = dl.compare_manifests(full_m, slim_m)
                        dl_pass = bool(dl_rep.PASS)
                        dl_dict = dl_rep.as_dict()
                    else:
                        failures.append("E_MISSING_DEPLOY_LOADER_EVIDENCE: manifest path missing")
                elif req.get("slim_payload_path") and Path(str(req["slim_payload_path"])).is_file():
                    sp = dl.load_slim_payload(req["slim_payload_path"], verify_sha256=True)
                    dl_pass = True
                    dl_dict = {"PASS": True, "loader_version": sp.get("loader_version")}
                else:
                    failures.append(
                        "E_MISSING_DEPLOY_LOADER_EVIDENCE: non-fixture V5 requires real deploy_loader manifests or slim_payload_path"
                    )

            if not fixture:
                for label, result in (("latency", lat_out), ("power", pwr_out)):
                    source = step_dir / f"v5_{label}"
                    for filename in (["per_window.csv", "telemetry/power_samples.csv"] if label == "power" else ["per_window.csv"]):
                        raw_path = source / filename
                        if not raw_path.is_file() or result.get("file_sha256s", {}).get(filename) != sha256_file(raw_path):
                            failures.append(f"E_V5_RAW:{label}:{filename}")
                        else:
                            extra_raw[f"raw/{label}/{raw_path.name}"] = raw_path
                evidence_doc["energy"] = pwr_out.get("window_power_integration")
                evidence_doc["idle_vdd_in_w"] = v5_idle_w
                evidence_doc["latency_mean_ms"] = lat_out.get("mean_wall_ms")
                if lat_out.get("n_win") != 5 or not pwr_out.get("n_win"):
                    failures.append("E_V5_EMPTY_MEASUREMENT")
            if lat_out.get("status") != "PASS" or pwr_out.get("status") != "PASS" or pulse_out.get("status") != "PASS" or not dl_pass:
                if not failures:
                    failures.append("E_V5_MEASUREMENT_SELFCHECK_FAILED")
            evidence_doc.update(
                {
                    "latency_check": {
                        "status": lat_out.get("status"),
                        "observer": lat_out.get("observer"),
                        "telemetry_status": lat_out.get("telemetry_status"),
                        "n_win": lat_out.get("n_win"),
                        "worker_pid": lat_out.get("worker_pid"),
                        **({"error": lat_out["error"]} if "error" in lat_out else {}),
                    },
                    "power_check": {
                        "status": pwr_out.get("status"),
                        "collector_exit_code": pwr_out.get("collector_exit_code"),
                        "n_win": pwr_out.get("n_win"),
                        "worker_pid": pwr_out.get("worker_pid"),
                        **({"error": pwr_out["error"]} if "error" in pwr_out else {}),
                    },
                    "pulse_calibration": {
                        "status": pulse_out.get("status"),
                        "cpu_size_mib": 128,
                        "gpu_size_mib": 256,
                        "summary": pulse_out.get("summary"),
                        "worker_pid": pulse_out.get("worker_pid"),
                        **({"error": pulse_out["error"]} if "error" in pulse_out else {}),
                    },
                    "deploy_loader_equivalence": dl_dict,
                }
            )
            detail.update(
                {
                    "timing_checked": lat_out.get("status") == "PASS",
                    "telemetry_checked": pwr_out.get("status") == "PASS",
                    "pulse_checked": pulse_out.get("status") == "PASS",
                    "loader_equivalent": dl_pass,
                    "isolated_worker_pids": {
                        "latency": lat_out.get("worker_pid"),
                        "power": pwr_out.get("worker_pid"),
                        "pulse": pulse_out.get("worker_pid"),
                    },
                }
            )

        elif step == "V6":
            drills = _run_v6_isolated_drills(step_dir, mode=mode, work_dir=work_dir)
            not_rejected = [name for name in R2_FAILURE_DRILLS if not drills.get(name, {}).get("rejected")]
            if not_rejected:
                failures.append(f"E_V6_NOT_REJECTED:{not_rejected}")
            detail["drills"] = drills
            evidence_doc["drills"] = drills

        elif step == "V7":
            # STRICT P0-05 FIX: build jetson_manifest strictly from real regular files on Jetson disk!
            # NEVER copy or echo req["local_manifest"] from Mac!
            jetson_manifest: dict[str, dict[str, Any]] = {}
            for prev_step in R2_VERIFICATION_STEPS[:6]:
                dev_file = v_root / "steps" / prev_step / f"{prev_step}_evidence.json"
                if dev_file.is_file() and not dev_file.is_symlink():
                    raw_rel = f"raw/{prev_step}_evidence.json"
                    sz = int(dev_file.stat().st_size)
                    jetson_manifest[raw_rel] = {"sha256": sha256_file(dev_file), "size": sz}
            raw_root_v = v_root / "raw"
            if raw_root_v.is_dir():
                for p_raw in sorted(raw_root_v.rglob("*")):
                    if p_raw.is_file() and not p_raw.is_symlink() and p_raw.name != "V7_evidence.json":
                        rel_r = f"raw/{p_raw.relative_to(raw_root_v).as_posix()}"
                        jetson_manifest.setdefault(
                            rel_r,
                            {"sha256": sha256_file(p_raw), "size": int(p_raw.stat().st_size)},
                        )
            jetson_manifest = dict(sorted(jetson_manifest.items()))
            if not jetson_manifest:
                failures.append("E_V7_EMPTY_DISK_MANIFEST: no V1..V6 raw evidence files found on Jetson disk")
            manifests_out["jetson"] = jetson_manifest
            ep.atomic_write_json(
                v_root / "verification_manifest.json",
                {
                    "schema": BATCH_SCHEMA_VERSION,
                    "verification_id": verification_id,
                    "sealed_utc": utc_now_iso(),
                    "file_count": len(jetson_manifest),
                    "files": jetson_manifest,
                },
            )
            evidence_doc["jetson_file_count"] = len(jetson_manifest)
            evidence_doc["jetson_files"] = sorted(jetson_manifest.keys())
            evidence_doc["jetson_manifest_sha256"] = ep.canonical_sha256(jetson_manifest)
            detail["jetson_file_count"] = len(jetson_manifest)

        # Atomic write real non-stub raw evidence artifact
        ev_bytes = ep._pretty_bytes(evidence_doc)
        dev_ev_path = step_dir / f"{step}_evidence.json"
        ep.atomic_write_bytes(dev_ev_path, ev_bytes)
        ev_sha = ep.sha256_bytes(ev_bytes)
        rel_wire = f"raw/{step}_evidence.json"
        evidence_files = [
            {
                "relpath": rel_wire,
                "size_bytes": len(ev_bytes),
                "sha256": ev_sha,
                "step": step,
                "raw_artifact": True,
            }
        ]
        evidence_payloads = {rel_wire: ev_bytes.decode("utf-8")}
        device_evidence_files = [
            {
                "relpath": dev_ev_path.relative_to(work_dir).as_posix(),
                "size_bytes": len(ev_bytes),
                "sha256": ev_sha,
                "step": step,
                "raw_artifact": True,
            }
        ]

        if not fixture and step in ("V4", "V5"):
            for rel, src in sorted(extra_raw.items()):
                raw_bytes = src.read_bytes()
                ep.atomic_write_bytes(v_root / ep._safe_member(rel), raw_bytes)
                evidence_files.append({"relpath": rel, "size_bytes": len(raw_bytes),
                                       "sha256": ep.sha256_bytes(raw_bytes), "step": step, "raw_artifact": True})
                evidence_payloads[rel] = raw_bytes.decode("utf-8")

        status = "PASS" if not failures else "FAIL"
        return 0, {
            "step": step,
            "status": status,
            "execution_env": execution_env,
            "observed_digests": observed_digests,
            "digests": dict(observed_digests),
            "dependencies": dependencies_out,
            "manifests": manifests_out,
            "detail": detail,
            "evidence_files": evidence_files,
            "evidence_payloads": evidence_payloads,
            "device_evidence_files": device_evidence_files,
            "failures": failures,
        }
    finally:
        lock.release(exit_code=0)


def _infer_pilot_kind(task: Mapping[str, Any]) -> str:
    raw = str(task.get("experiment_kind") or task.get("kind") or task.get("phase") or task.get("task_id") or "").lower()
    for known in R2_PILOT_KINDS:
        if known in raw:
            return known
    return raw or "pilot_task"


def _supervise_pilot(req: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    """Bound a single task locally even after SSH loss. The child owns its entire session."""
    task = req["task"]
    limits = [float(task["max_seconds"])]
    for name in ("call_timeout_s", "remaining_budget_s", "per_item_max_s"):
        if req.get(name) is not None:
            limits.append(float(req[name]))
    if any(not math.isfinite(x) or x <= 0 for x in limits):
        raise ValueError("E_PILOT_BAD_DEADLINE")
    cmd = [sys.executable, "-B", "-m", "scripts.remote_workflow.edge_benchmark.jetson_runner",
           "pilot-collect", "--req-json", "-"]
    start = time.monotonic()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True,
                          env={**os.environ, "TOPIC11_OWNED_PILOT": "1"}) as child:
        try:
            stdout, stderr = child.communicate(json.dumps(req), timeout=max(0, min(limits) - (time.monotonic() - start)))
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            # Child is unreaped: its session id cannot refer to another task.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.communicate()
            state = "TIMEOUT" if isinstance(exc, subprocess.TimeoutExpired) else "INTERRUPTED"
            reply = {**{key: task.get(key) for key in ("task_id", "mode", "phase", "config_id", "backend",
                        "round", "variant", "profile", "experiment_kind", "loader", "order")},
                     "execution_env": "pilot", "status": state, "measurement_exit": 124 if state == "TIMEOUT" else 130,
                     "elapsed_s": time.monotonic() - start, "error_code": "E_PILOT_" + state}
            partial = _resolve_r2_work_dir(req) / "pilot" / req["pilot_id"] / task["task_id"]
            partial.mkdir(parents=True, exist_ok=True)
            ep.atomic_write_json(partial / "interruption.json", reply)
            return 0, reply
        if not stdout:
            raise RuntimeError(f"Pilot child exit={child.returncode}: {stderr[-1200:]}")
        return child.returncode, json.loads(stdout)


def cmd_r2_pilot_collect(req: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    """Run a single isolated pilot task under <work_dir>/pilot/<pilot_id>/<task_id>/ with ExclusiveLock."""
    work_dir = _resolve_r2_work_dir(req)
    work_dir.mkdir(parents=True, exist_ok=True)
    pilot_id = str(req.get("pilot_id") or f"pilot_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    r2_id = str(req.get("r2_id") or "topic11-r2")
    plan_id = str(req.get("plan_id") or "plan-r2")
    mode = str(req.get("mode") or "15W")
    task = dict(req.get("task") or {})
    tid = str(task.get("task_id") or req.get("task_id") or f"pilot_task_{secrets.token_hex(3)}")
    fixture = bool(req.get("fixture_mode", False))
    ident = _current_process_identity()
    if str(req.get("execution_env") or "").lower() == "formal" and fixture:
        return 2, {
            "task_id": tid,
            "status": "FAIL",
            "measurement_exit": 2,
            "execution_env": "pilot",
            "error_code": "E_FORMAL_FIXTURE_FORBIDDEN",
            "error": "fixture_mode=True is forbidden under execution_env='formal'",
            **ident,
            "outputs": [],
            "sha256s": {},
            "output_payloads": {},
        }

    lock = ep.ExclusiveLock(
        _device_lock_path(work_dir),
        run_id=f"pilot_{pilot_id}_{tid}",
        session=f"{ident['pid']}-{secrets.token_hex(4)}",
        extra={"pilot_id": pilot_id, "task_id": tid, "mode": mode, "start_ticks": ident["start_ticks"]},
    )
    try:
        lock.acquire()
    except ep.LockError as exc:
        return 3, {
            "task_id": tid,
            "status": "FAIL",
            "measurement_exit": 3,
            "execution_env": "pilot",
            "error_code": exc.code,
            "error": exc.message,
            **ident,
            "outputs": [],
            "sha256s": {},
            "output_payloads": {},
        }

    t0 = time.monotonic()
    exit_code = 1
    try:
        # Pilot NEVER writes to runs/ or R1 directories!
        task_dir = work_dir / "pilot" / pilot_id / tid
        task_dir.mkdir(parents=True, exist_ok=True)
        pilot_kind = _infer_pilot_kind(task)
        if req.get("physical_pilot"):
            if (fixture or req.get("virtual_clock") or req.get("execution_env") != "pilot"
                    or any(k in req for k in ("mock_probe", "_runner_ctx", "_pressure", "sysfs_root", "_clock",
                                             "etc_nvpmodel_conf", "var_conf_file_path",
                                             "proc_root", "nvpmodel_query_output", "config_row"))):
                raise ValueError("E_PILOT_SIMULATED_INPUT")
            if task.get("phase") == "P1":
                bindings = req["p1_bindings"]
                root = Path(req["bundle_dir"]).expanduser().resolve()
                actual = _check_p1_files(root, bindings)
                backend = task["backend"]
                if backend:
                    cid = task["config_id"]
                    row = _resolve_config_row(req, root, cid)
                    if row["artifact_relpath"] != bindings["files"][cid]["relpath"]:
                        raise ValueError("E_P1_CONFIG_BINDING")
                    if backend == "trt_accel":
                        if cid != bindings["engine"]["config_id"]:
                            raise ValueError("E_P1_ENGINE_BINDING")
                        req = dict(req, engine_path=str(root / bindings["files"][backend]["relpath"]),
                                   engine_sha256=actual[backend])

        exec_res = pe.execute_pilot_task(
            req,
            work_dir=work_dir,
            task_dir=task_dir,
            pilot_id=pilot_id,
            r2_id=r2_id,
            plan_id=plan_id,
            mode=mode,
            task=task,
            fixture_mode=fixture,
        )
        status = str(exec_res["status"])
        error_code = exec_res.get("error_code")
        error_msg = exec_res.get("error")
        pub = exec_res["pub"]
        outputs = sorted(pub["files"].keys())
        sha256s = {k: v["sha256"] for k, v in sorted(pub["files"].items())}
        output_payloads = dict(exec_res.get("output_payloads") or {})
        exit_code = 0 if status in ("PASS", "LEGAL_SKIP") else 1
        elapsed_s = round(time.monotonic() - t0, 6)

        reply_out: dict[str, Any] = {
            "task_id": tid,
            "phase": task.get("phase"),
            "mode": mode,
            "variant": task.get("variant", "default"),
            "profile": task.get("profile", "pilot"),
            "config_id": task.get("config_id"),
            "backend": task.get("backend"),
            "loader": task.get("loader"),
            "experiment_kind": pilot_kind,
            "round": task.get("round"),
            "repeat": task.get("repeat"),
            "order": task.get("order"),
            "status": status,
            "measurement_exit": exit_code,
            "elapsed_s": elapsed_s,
            "effective_parameters": dict(exec_res.get("effective_parameters") or {}),
            "cooldown_s": exec_res.get("cooldown_s"),
            "cooldown_exceeded": bool(exec_res.get("cooldown_exceeded", status == "PAUSED_COOLDOWN")),
            "post_exit_recovery": exec_res.get("post_exit_recovery"),
            "legal_skip_reason": exec_res.get("legal_skip_reason"),
            "pid": ident["pid"],
            "pgid": ident["pgid"],
            "start_ticks": ident["start_ticks"],
            "boot_id": ident["boot_id"],
            "outputs": outputs,
            "sha256s": sha256s,
            "output_payloads": output_payloads,
            "execution_env": "pilot",
            "pilot_dir": str(task_dir),
            "done": json.loads((task_dir / "pilot_task.done.json").read_text(encoding="utf-8")),
            "physical_pilot": bool(req.get("physical_pilot")),
            "p1_files": actual if req.get("physical_pilot") and task.get("phase") == "P1" else None,
        }
        if exec_res.get("artifact_validation") is not None:
            reply_out["artifact_validation"] = exec_res["artifact_validation"]
        if error_code:
            reply_out["error_code"] = error_code
        if error_msg:
            reply_out["error"] = error_msg
        return 0, reply_out
    finally:
        lock.release(exit_code=exit_code)


def cmd_r2_run_dispatch(req: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    """Idempotent detached formal run launcher holding ExclusiveLock on <work_dir>/.r2_device.lock."""
    work_dir = _resolve_r2_work_dir(req)
    work_dir.mkdir(parents=True, exist_ok=True)
    job_id = str(req.get("job_id") or "")
    if not job_id:
        return 2, {"error_code": "E_MISSING_JOB_ID", "error": "run-dispatch requires job_id"}
    job_dir = work_dir / "runs" / job_id
    lock_path = _device_lock_path(work_dir)

    gate_lock = ep.ExclusiveLock(
        _dispatch_gate_lock_path(work_dir),
        run_id=f"dispatch_{job_id}",
        session=f"{os.getpid()}-{secrets.token_hex(4)}",
    )
    try:
        gate_lock.acquire()
    except ep.LockError as exc:
        return 3, {
            "job_id": job_id,
            "state": "LOCK_HELD",
            "accepted": False,
            "already_running": False,
            "error_code": exc.code,
            "error": exc.message,
            "lock_path": str(lock_path),
        }

    try:
        state_path = job_dir / "job_state.json"
        if state_path.is_file():
            st = json.loads(state_path.read_text(encoding="utf-8"))
            holder = {
                "pid": st.get("pid"),
                "start_identity": st.get("start_identity"),
                "boot_id": st.get("boot_id"),
            }
            alive = ep.assess_lock_holder(holder) == "live"
            cur_state = str(st.get("state") or "UNKNOWN")
            if (cur_state == "RUNNING" and alive) or cur_state in ("COMPLETED", "FAILED", "INTERRUPTED"):
                return 0, {
                    "job_id": job_id,
                    "state": cur_state,
                    "accepted": True,
                    "already_running": True,
                    "pid": st.get("pid"),
                    "pgid": st.get("pgid"),
                    "start_identity": st.get("start_identity"),
                    "start_ticks": st.get("start_ticks"),
                    "boot_id": st.get("boot_id"),
                    "lock_path": str(lock_path),
                }

        # Refuse dispatch if another live job holds the device lock
        dev_lock_info = inspect_lock_state(lock_path)
        if dev_lock_info["lock_busy"]:
            return 3, {
                "job_id": job_id,
                "state": "LOCK_HELD",
                "accepted": False,
                "already_running": False,
                "error_code": "LOCK_HELD",
                "error": f"Remote device lock {lock_path} is busy ({dev_lock_info['state']})",
                "lock_path": str(lock_path),
                "holder": dev_lock_info["holder"],
            }

        job_dir.mkdir(parents=True, exist_ok=True)
        fixture = bool(req.get("fixture_mode", False))
        requested_env = str(req.get("execution_env") or ("simulation" if fixture else "formal")).lower()
        if requested_env == "formal" and fixture:
            return 2, {
                "job_id": job_id,
                "state": "REJECTED",
                "accepted": False,
                "already_running": False,
                "error_code": "E_FORMAL_FIXTURE_FORBIDDEN",
                "error": "fixture_mode=True is strictly forbidden under execution_env='formal'",
                "lock_path": str(lock_path),
            }
        spec_payload = {
            **dict(req),
            "work_dir": str(work_dir),
            "job_id": job_id,
            "fixture_mode": fixture,
            "execution_env": requested_env,
        }
        spec_path = job_dir / "job_spec.json"
        out_path = job_dir / "worker_result.json"
        started_path = job_dir / "worker_started.json"
        if started_path.exists():
            started_path.unlink()
        ep.atomic_write_json(spec_path, spec_payload)

        worker_env = os.environ.copy()
        repo_root = str(Path(__file__).resolve().parents[3])
        cur_pp = worker_env.get("PYTHONPATH", "")
        if repo_root not in cur_pp.split(os.pathsep):
            worker_env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{cur_pp}" if cur_pp else repo_root

        worker_log = (job_dir / "worker.log").open("ab")
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "scripts.remote_workflow.edge_benchmark.jetson_runner",
                    "_r2-run-worker",
                    "--req-json",
                    str(spec_path),
                    "--out-json",
                    str(out_path),
                ],
                env=worker_env,
                stdin=subprocess.DEVNULL,
                stdout=worker_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            worker_log.close()

        # Wait briefly until worker confirms lock acquisition & writes worker_started.json (or exits)
        deadline = time.monotonic() + float(req.get("startup_wait_s", 10.0))
        while time.monotonic() < deadline:
            if started_path.is_file() or proc.poll() is not None:
                break
            time.sleep(0.02)

        if state_path.is_file():
            st = json.loads(state_path.read_text(encoding="utf-8"))
            return 0, {
                "job_id": job_id,
                "state": st.get("state", "RUNNING"),
                "accepted": True,
                "already_running": False,
                "pid": st.get("pid", proc.pid),
                "pgid": st.get("pgid"),
                "start_identity": st.get("start_identity"),
                "start_ticks": st.get("start_ticks"),
                "boot_id": st.get("boot_id"),
                "lock_path": str(lock_path),
            }

        if proc.poll() not in (None, 0):
            return 1, {
                "job_id": job_id,
                "state": "FAILED",
                "accepted": False,
                "already_running": False,
                "error_code": "E_WORKER_START_FAILED",
                "error": f"Detached _r2-run-worker exited early with rc={proc.returncode}",
                "lock_path": str(lock_path),
            }

        start_id = ep.DEFAULT_PROBE.start_identity(proc.pid)
        return 0, {
            "job_id": job_id,
            "state": "RUNNING",
            "accepted": True,
            "already_running": False,
            "pid": proc.pid,
            "pgid": ep.DEFAULT_PROBE.process_group(proc.pid),
            "start_identity": start_id,
            "start_ticks": _extract_start_ticks(start_id),
            "boot_id": ep.DEFAULT_PROBE.boot_id(),
            "lock_path": str(lock_path),
        }
    finally:
        gate_lock.release(exit_code=0)


def cmd_r2_run_status(req: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    """Strictly read-only job state, heartbeat, and (pid, start_ticks, boot_id) liveness poll."""
    work_dir = _resolve_r2_work_dir(req)
    job_id = str(req.get("job_id") or "")
    lock_info = inspect_lock_state(_device_lock_path(work_dir))
    job_dir = work_dir / "runs" / job_id if job_id else work_dir / "runs"
    state_path = job_dir / "job_state.json"
    hb_path = job_dir / "heartbeat.json"

    if not job_id or not state_path.is_file():
        return 0, {
            "job_id": job_id,
            "state": "absent",
            "heartbeat_utc": None,
            "completed_keys": 0,
            "failed_keys": 0,
            "measurement_exit": None,
            "measurement_exit_code": None,
            "alive": False,
            "lock_live": bool(lock_info["lock_busy"]),
            "manifest_present": (job_dir / "manifest.json").is_file() if job_id else False,
            "pid": None,
            "pgid": None,
            "start_identity": None,
            "start_ticks": None,
            "boot_id": None,
        }

    st = json.loads(state_path.read_text(encoding="utf-8"))
    hb = json.loads(hb_path.read_text(encoding="utf-8")) if hb_path.is_file() else {}
    holder = {
        "pid": st.get("pid"),
        "start_identity": st.get("start_identity"),
        "boot_id": st.get("boot_id"),
    }
    alive = ep.assess_lock_holder(holder) == "live"
    cur_state = str(st.get("state") or "UNKNOWN")
    m_exit = st.get("measurement_exit")

    # Guard race where worker finished writing terminal state just as it exited
    if cur_state == "RUNNING" and not alive:
        st2 = json.loads(state_path.read_text(encoding="utf-8"))
        cur_state = str(st2.get("state") or cur_state)
        m_exit = st2.get("measurement_exit")
        st = st2
        if cur_state == "RUNNING":
            cur_state = "INTERRUPTED"
            if m_exit is None:
                m_exit = 137

    return 0, {
        "job_id": job_id,
        "state": cur_state,
        "heartbeat_utc": hb.get("heartbeat_utc") or st.get("heartbeat_utc"),
        "completed_keys": int(st.get("completed_keys", 0)),
        "failed_keys": int(st.get("failed_keys", 0)),
        "measurement_exit": m_exit,
        "measurement_exit_code": m_exit,
        "alive": bool(alive and cur_state == "RUNNING"),
        "lock_live": bool(lock_info["lock_busy"]),
        "manifest_present": (job_dir / "manifest.json").is_file(),
        "pid": st.get("pid"),
        "pgid": st.get("pgid"),
        "start_identity": st.get("start_identity"),
        "start_ticks": st.get("start_ticks"),
        "boot_id": st.get("boot_id"),
    }


def _scan_verified_unit_entries(
    job_dir: Path,
    *,
    req_keys: Sequence[Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan ``job_dir/units/*/*.done.json`` and return verified completed entries + unit raw artifacts."""
    units_root = job_dir / "units"
    entries: list[dict[str, Any]] = []
    unit_artifacts: dict[str, Any] = {}
    if not units_root.is_dir():
        return entries, unit_artifacts
    wanted = {ep.key_name(k) for k in req_keys} if req_keys else None
    for unit_dir in sorted(p for p in units_root.iterdir() if p.is_dir()):
        kname = unit_dir.name
        if wanted is not None and kname not in wanted:
            continue
        done_marker = unit_dir / f"{kname}.done.json"
        if not done_marker.is_file() or done_marker.is_symlink():
            continue
        try:
            mk = json.loads(done_marker.read_text(encoding="utf-8"))
            if not mk.get("valid"):
                continue
            att_dir = unit_dir / str(mk["attempt_dir"])
            res_p = att_dir / "result.json"
            if not res_p.is_file() or res_p.is_symlink():
                continue
            if sha256_file(res_p) != mk.get("result_file_sha256"):
                continue
            entry = json.loads(res_p.read_text(encoding="utf-8"))
            if ep.canonical_sha256(entry.get("result")) != entry.get("result_sha256"):
                continue
            entries.append(entry)
            raw_dir = att_dir / "raw"
            raw_map = _collect_dir_manifest(raw_dir) if raw_dir.is_dir() else {}
            unit_artifacts[kname] = {
                "attempt": mk.get("attempt"),
                "attempt_dir": str(mk.get("attempt_dir")),
                "result_file_sha256": mk.get("result_file_sha256"),
                "raw_files": raw_map,
            }
        except Exception:
            continue
    return entries, unit_artifacts


def cmd_r2_run_fetch(req: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    """Strictly read-only fetch of already-sealed results, partial units, or manifest (NEVER re-measures)."""
    work_dir = _resolve_r2_work_dir(req)
    scope = str(req.get("scope") or "results")
    job_id = req.get("job_id")

    if scope == "manifest":
        target_dir = (work_dir / "runs" / str(job_id)) if job_id else work_dir
        manifest_path = target_dir / "manifest.json"
        manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        files_map = _collect_dir_manifest(target_dir, exclude_names={"manifest.json"})
        sealed_sha = manifest_doc.get("sealed_sha256") or ep.canonical_sha256(files_map)
        return 0, {
            "job_id": job_id,
            "scope": "manifest",
            "manifest_scope": req.get("manifest_scope", "manifest"),
            "manifest": manifest_doc,
            "results": [],
            "files": files_map,
            "sealed_sha256": sealed_sha,
        }

    if not job_id:
        return 2, {"scope": scope, "error_code": "E_MISSING_JOB_ID", "error": f"run-fetch scope={scope} requires job_id"}

    job_dir = work_dir / "runs" / str(job_id)
    req_keys = req.get("keys") if isinstance(req.get("keys"), list) else None

    if scope == "partial_units":
        entries, unit_artifacts = _scan_verified_unit_entries(job_dir, req_keys=req_keys)
        files_map = _collect_dir_manifest(job_dir, exclude_names={"manifest.json"}) if job_dir.is_dir() else {}
        sealed_sha = ep.canonical_sha256(entries)
        state_p = job_dir / "job_state.json"
        st_doc = json.loads(state_p.read_text(encoding="utf-8")) if state_p.is_file() else {}
        m_exit = st_doc.get("measurement_exit", st_doc.get("measurement_exit_code", 137))
        return 0, {
            "job_id": str(job_id),
            "scope": "partial_units",
            "partial": True,
            "entries": entries,
            "results": entries,
            "completed_units": len(entries),
            "unit_artifacts": unit_artifacts,
            "files": files_map,
            "sealed_sha256": sealed_sha,
            "measurement_exit": m_exit,
            "measurement_exit_code": m_exit,
        }

    results_path = job_dir / "results.json"
    manifest_path = job_dir / "manifest.json"
    if not results_path.is_file():
        return 2, {"job_id": job_id, "scope": scope, "error_code": "E_RESULTS_NOT_FOUND", "error": f"No sealed results at {results_path}"}

    results_doc = json.loads(results_path.read_text(encoding="utf-8"))
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    entries = list(results_doc.get("entries") or results_doc.get("results") or [])
    if req_keys:
        wanted = {ep.key_name(k) for k in req_keys}
        entries = [e for e in entries if ep.key_name(e["key"]) in wanted]
    _, unit_artifacts = _scan_verified_unit_entries(job_dir, req_keys=req_keys)
    files_map = _collect_dir_manifest(job_dir, exclude_names={"manifest.json"})
    sealed_sha = results_doc.get("sealed_sha256") or ep.canonical_sha256(entries)
    m_exit = results_doc.get("measurement_exit", results_doc.get("measurement_exit_code", 0))
    return 0, {
        "job_id": str(job_id),
        "scope": "results",
        "partial": False,
        "manifest": manifest_doc,
        "entries": entries,
        "results": entries,
        "unit_artifacts": unit_artifacts,
        "files": files_map,
        "sealed_sha256": sealed_sha,
        "measurement_exit": m_exit,
        "measurement_exit_code": m_exit,
    }


def cmd_r2_run_abort(req: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    """Locally terminate a verified owned R2 worker/collector process group matching (pid, pgid, start_ticks, boot_id)."""
    work_dir = _resolve_r2_work_dir(req)
    job_id = str(req.get("job_id") or "")
    job_dir = (work_dir / "runs" / job_id) if job_id else None
    state_path = (job_dir / "job_state.json") if job_dir is not None else None
    st_doc = json.loads(state_path.read_text(encoding="utf-8")) if (state_path is not None and state_path.is_file()) else {}

    explicit_identity = any(req.get(k) is not None for k in ("pid", "pgid", "start_ticks", "start_identity", "boot_id"))
    holder: dict[str, Any] = {}
    if ":" in job_id and not explicit_identity:
        pilot, task = job_id.split(":", 1)
        lock = ep.ExclusiveLock.read(_device_lock_path(work_dir)) or {}
        if (lock.get("pilot_id") == pilot and lock.get("task_id") == task
                and lock.get("pid") == lock.get("pgid") and lock.get("exit_code") is None):
            holder.update(lock)
    if explicit_identity:
        for k in ("pid", "pgid", "start_ticks", "start_identity", "boot_id"):
            if req.get(k) is not None:
                holder[k] = req[k]
        # Fill omitted start_identity/boot_id from job_state ONLY when caller omitted them AND pid matches
        if st_doc and holder.get("pid") == st_doc.get("pid"):
            if "boot_id" not in req and st_doc.get("boot_id") is not None:
                holder["boot_id"] = st_doc["boot_id"]
            if "start_identity" not in req and "start_ticks" not in req:
                if st_doc.get("start_identity") is not None:
                    holder["start_identity"] = st_doc["start_identity"]
                if st_doc.get("start_ticks") is not None:
                    holder["start_ticks"] = st_doc["start_ticks"]
    elif st_doc:
        for k in ("pid", "pgid", "start_ticks", "start_identity", "boot_id"):
            if st_doc.get(k) is not None:
                holder[k] = st_doc[k]

    terminated: list[int] = []
    if holder:
        terminated.extend(ep.terminate_owned_processes(holder, sig=signal.SIGTERM))

    # Also terminate any recorded active child/collector PIDs owned by this job (ONLY when identity wasn't rejected)
    child_holders: list[dict[str, Any]] = []
    if job_dir is not None and (terminated or not explicit_identity):
        ac_path = job_dir / "active_children.json"
        if ac_path.is_file():
            try:
                ac_doc = json.loads(ac_path.read_text(encoding="utf-8"))
                for ch in ac_doc.get("children") or []:
                    if isinstance(ch, Mapping):
                        ch_d = dict(ch)
                        child_holders.append(ch_d)
                        terminated.extend(ep.terminate_owned_processes(ch_d, sig=signal.SIGTERM))
            except Exception:
                pass
    extra_collectors = req.get("collector_holders") or req.get("collector_pids")
    if isinstance(extra_collectors, list):
        for ch in extra_collectors:
            if isinstance(ch, Mapping):
                ch_d = dict(ch)
                child_holders.append(ch_d)
                terminated.extend(ep.terminate_owned_processes(ch_d, sig=signal.SIGTERM))

    # Brief grace wait, then SIGKILL escalate any still-alive verified owned processes
    if terminated:
        deadline = time.monotonic() + float(req.get("kill_grace_s", 1.0))
        while time.monotonic() < deadline:
            still_up = False
            for h_cand in [holder, *child_holders]:
                if h_cand and ep.assess_lock_holder(h_cand) == "live":
                    still_up = True
                    break
            if not still_up:
                break
            time.sleep(0.02)
        for h_cand in [holder, *child_holders]:
            if h_cand and ep.assess_lock_holder(h_cand) == "live":
                ep.terminate_owned_processes(h_cand, sig=signal.SIGKILL)

    # Deduplicate terminated PIDs preserving order
    terminated = list(dict.fromkeys(int(p) for p in terminated))

    # Update job_state.json to INTERRUPTED ONLY if we actually terminated it or the job holder is already dead
    final_state = str(st_doc.get("state") or "absent")
    if state_path is not None and state_path.is_file():
        st_holder = {
            "pid": st_doc.get("pid"),
            "start_identity": st_doc.get("start_identity"),
            "boot_id": st_doc.get("boot_id"),
        }
        job_still_live = ep.assess_lock_holder(st_holder) == "live"
        if terminated or (not job_still_live and final_state == "RUNNING"):
            st_doc["state"] = "INTERRUPTED"
            st_doc["measurement_exit"] = 143
            st_doc["measurement_exit_code"] = 143
            st_doc["aborted_utc"] = utc_now_iso()
            st_doc["aborted_terminated_pids"] = terminated
            ep.atomic_write_json(state_path, st_doc)
            final_state = "INTERRUPTED"

    # Release stale device lock if holder is dead and belonged to this job or terminated PIDs
    lock_released = False
    lock_path = _device_lock_path(work_dir)
    lock_info = inspect_lock_state(lock_path)
    if lock_info.get("state") == "stale":
        lk_holder = lock_info.get("holder") if isinstance(lock_info.get("holder"), Mapping) else {}
        lk_run_id = str(lk_holder.get("run_id") or "")
        lk_pid = lk_holder.get("pid")
        if (job_id and (lk_run_id == job_id or lk_run_id.endswith(f"_{job_id}"))) or (lk_pid in terminated):
            try:
                lock_path.unlink(missing_ok=True)
                lock_released = True
            except OSError:
                pass

    return 0, {
        "aborted": bool(terminated),
        "job_id": job_id,
        "terminated_pids": terminated,
        "signalled_pids": list(terminated),
        "lock_released": lock_released,
        "state": final_state,
    }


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

    # R2 wire-protocol subcommands (matching edge_dispatch.RUNNER_SUBCOMMANDS)
    for r2_cmd, r2_help in (
        ("probe", "R2 read-only hardware/env/lock probe"),
        ("verification-step", "R2 verification step V1..V7 with real raw evidence"),
        ("pilot-collect", "R2 isolated pilot task collection"),
        ("run-dispatch", "R2 idempotent detached formal run dispatch"),
        ("run-status", "R2 read-only job state and liveness poll"),
        ("run-fetch", "R2 read-only sealed results/partial-units/manifest fetch"),
        ("run-abort", "R2 verified local process-group abort for owned run/collector PIDs"),
    ):
        sp_r2 = sub.add_parser(r2_cmd, help=r2_help)
        sp_r2.add_argument("--req-json", type=str, default="-", help="JSON request file path or '-' for stdin")

    # Internal isolated subprocess workers (R1 + R2)
    for wname in (
        "_worker-static-resource",
        "_worker-fidelity",
        "_worker-trt-build",
        "_worker-latency",
        "_worker-power",
        "_worker-memory-startup",
        "_worker-gpu-pulse",
        "_worker-r2-latency",
        "_worker-r2-power",
        "_worker-timing-resolution",
        "_r2-run-worker",
    ):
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

    # R2 wire-protocol subcommands: emit a single clean JSON object to stdout
    r2_handlers = {
        "probe": cmd_r2_probe,
        "verification-step": cmd_r2_verification_step,
        "pilot-collect": cmd_r2_pilot_collect,
        "run-dispatch": cmd_r2_run_dispatch,
        "run-status": cmd_r2_run_status,
        "run-fetch": cmd_r2_run_fetch,
        "run-abort": cmd_r2_run_abort,
    }
    if args.cmd in r2_handlers:
        req = _load_r2_request(args.req_json)
        if (argv is None and args.cmd == "pilot-collect" and not req.get("fixture_mode")
                and req.get("call_timeout_s") is not None and os.getenv("TOPIC11_OWNED_PILOT") != "1"):
            rc, reply = _supervise_pilot(req)
        else:
            rc, reply = r2_handlers[args.cmd](req)
        print(json.dumps(reply, ensure_ascii=False))
        if rc != 0:
            err_code = reply.get("error_code")
            err_msg = reply.get("error") or (reply.get("failures") or [err_code])[0]
            if err_code and err_msg and str(err_code) not in str(err_msg):
                sys.stderr.write(f"{err_code}: {err_msg}\n")
            elif err_msg:
                sys.stderr.write(f"{err_msg}\n")
        return int(rc)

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
    elif args.cmd == "_worker-memory-startup":
        out = _worker_memory_startup(req)
    elif args.cmd == "_worker-gpu-pulse":
        out = _worker_gpu_pulse(req)
    elif args.cmd == "_worker-r2-latency":
        out = _worker_r2_latency(req)
    elif args.cmd == "_worker-r2-power":
        out = _worker_r2_power(req)
    elif args.cmd == "_worker-timing-resolution":
        out = _worker_timing_resolution(req)
    elif args.cmd == "_r2-run-worker":
        out = _worker_r2_run(req)
    else:
        raise ValueError(f"Unknown command: {args.cmd}")
    atomic_write_json(args.out_json, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
