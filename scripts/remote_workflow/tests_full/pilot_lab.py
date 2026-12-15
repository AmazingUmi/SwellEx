"""Test-only physical adapters. Never imported by the deployment package.

Local transport uses real JSON requests and jetson_runner.main(). On Linux the
empty shells, pulse worker, slim loader, memory handshake and CPU/GPU retrieval
use the host runtime. Long latency sweeps use a cheap tensor endpoint and a
virtual clock. There is no return-value stub for a worker or a task executor.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

from scripts.remote_workflow.edge_benchmark import jetson_runner as jr

_MODULE = "scripts.remote_workflow.tests_full.pilot_lab"
_RUNNER = "scripts.remote_workflow.edge_benchmark.jetson_runner"


def setup_board(root: Path, mode: str) -> dict:
    sysfs = jr._create_synthetic_sysfs(root / "sys", mode=mode)
    conf, var = jr._create_synthetic_nvpmodel_conf(root / "etc", mode)
    for name, value in (("samples", 1), ("update_interval", 6), ("shunt_resistor", 5000)):
        (sysfs / "class/hwmon/hwmon0" / name).write_text(f"{value}\n")
    return dict(sysfs_root=str(sysfs), etc_nvpmodel_conf=str(conf),
                var_conf_file_path=str(var), work_dir=str(root / "work"),
                nvpmodel_query_output=f"NV Power Mode: {mode}\n{jr.POWER_MODE_CONTRACTS[mode]['mode_id']}\n")


def _host_probe():
    return {"available": True, "cuda_sm_count": 4, "device_name": "TEST_ONLY"}


def _not_installed(*_a, **_kw):
    return 127, "", "not available in isolated lab"


class LocalWire:
    """Only routes read-only probes and Pilot tasks to temporary local storage."""

    def __init__(self, root: Path, mode: str, *, smoke=False, real_time=False):
        self.real_time = real_time
        self.board = setup_board(root, mode)
        self.root, self.smoke = root, smoke
        self.calls = []
        self.results = {}
        self.children = {}
        self.child_log = root / "workers.jsonl"

    def _rpc(self, op, payload):
        assert op in ("pilot-collect", "probe")
        req = {**payload, **self.board, "virtual_clock": not self.real_time}
        task = req.get("task") or {}
        if not self.smoke and task.get("experiment_kind") == "pulse_calibration":
            req["virtual_clock"] = False
        # Developer smoke on hosts without procfs exercises the portable fixtures.
        if self.smoke and task.get("experiment_kind") in ("memory_startup", "empty_shell", "pulse_calibration", "timing_resolution", "functional_check"):
            req["fixture_mode"] = True
        body = io.StringIO()
        real_popen = subprocess.Popen

        def local_popen(command, *args, **kwargs):
            if isinstance(command, list) and _RUNNER in command:
                command = list(command)
                command[command.index(_RUNNER)] = _MODULE
                env = kwargs.setdefault("env", os.environ.copy())
                env["PILOT_LAB_TRACE"] = str(self.child_log)
                env["PILOT_LAB_ID"] = task["task_id"]
                env["PILOT_LAB_SMOKE"] = str(int(self.smoke))
            return real_popen(command, *args, **kwargs)

        with mock.patch.object(jr, "_probe_cuda_sm_count_subprocess", _host_probe), \
             mock.patch.object(jr, "_probe_runtime_packages_subprocess", lambda: ({}, _host_probe())), \
             mock.patch.object(jr, "_run_cmd_readonly", _not_installed), \
             mock.patch.object(subprocess, "Popen", local_popen), \
             mock.patch.object(sys, "stdin", io.StringIO(json.dumps(req))), contextlib.redirect_stdout(body):
            rc = jr.main([op, "--req-json", "-"])
        reply = json.loads(body.getvalue())
        if rc or reply.get("status") != "PASS":
            raise AssertionError((task.get("task_id"), reply.get("error"), reply.get("failures")))
        return reply

    def probe(self, **kwargs):
        return self._rpc("probe", kwargs)

    def pilot_collect(self, payload):
        self.calls.append(payload)
        key = payload["task"]["task_id"]
        print("L2/L3", key, file=sys.stderr, flush=True)
        reply = self._rpc("pilot-collect", payload)
        self.results[key] = (reply["sha256s"], reply["status"])
        return reply

    def close(self):
        if self.child_log.exists():
            for line in self.child_log.read_text().splitlines():
                row = json.loads(line)
                self.children.setdefault(row["task_id"], []).append(row)


def _child():
    """Inject devices before launching the deployed worker entry point."""
    path = Path(sys.argv[sys.argv.index("--req-json") + 1])
    req = json.loads(path.read_text())
    cmd = sys.argv[1]
    tid = os.environ["PILOT_LAB_ID"]
    assert cmd.startswith("_worker-") and req["execution_env"] in ("pilot", "simulation")
    trace = dict(task_id=tid, worker=cmd, pid=os.getpid(), test_only=True,
                 fixture=req.get("fixture_mode"), backend=req.get("backend"),
                 loader=req.get("loader_variant"), observer=req.get("observer"),
                 cuda_visible=os.getenv("CUDA_VISIBLE_DEVICES") != "",
                 requested_windows=len(req.get("window_indices", [])),
                 loaded=[], forward_calls=0, virtual_clock=req.get("virtual_clock"),
                 OMP_NUM_THREADS=os.getenv("OMP_NUM_THREADS"), **{
                     k: v for k, v in jr._current_process_identity().items() if k in ("start_ticks", "boot_id")})
    equivalence = "equivalence_" in str(req.get("attempt_dir"))
    if req.get("shell_kind") == "trt_shell":
        class Logger:
            WARNING = 2

            def __init__(self, severity):
                self.severity = severity

        sys.modules["tensorrt"] = SimpleNamespace(
            Logger=Logger, Runtime=SimpleNamespaceRuntime, __version__="TEST_ONLY")
    real_loader = jr._load_config_runner
    # Exercise actual CPK legacy/slim load, timing probe and Q3 functional
    # sequence on Linux. Avoid 100 full model deployments during a logic test.
    use_real = (not req.get("virtual_clock") or equivalence or cmd == "_worker-timing-resolution" or req.get("functional_sequence_len")
                or (cmd == "_worker-memory-startup" and req.get("backend") == "cpu4"
                    and req.get("config_id") == "cpk_Q3_sparse"))
    trace["model"] = "real" if use_real else "test_endpoint"
    if not use_real and cmd in ("_worker-r2-latency", "_worker-r2-power"):
        if os.environ["PILOT_LAB_SMOKE"] == "1":
            sys.modules["numpy"] = SimpleNamespace(load=lambda *a, **kw: None)
        # Pure-Python scalar endpoint, used only with the virtual acquisition clock.
        sys.modules["torch"] = SimpleNamespace(no_grad=contextlib.nullcontext, from_numpy=lambda x: x)

    class TickClock(jr.pe.VirtualExecutionClock):
        def now_ns(self):
            return self.advance_ns(1_000)

    if cmd == "_worker-r2-latency" and req.get("virtual_clock"):
        jr.pe.VirtualExecutionClock = TickClock

    def audited_loader(row, bundle, backend, **kw):
        if backend.startswith("cpu"):
            assert not trace["cuda_visible"], "CPU subprocess did not mask CUDA"
        if backend.startswith("trt"):
            engine = Path(kw["engine_path"])
            assert kw["engine_sha256"] == hashlib.sha256(engine.read_bytes()).hexdigest()
        trace["loaded"].append({"config_id": row["config_id"], "backend": backend,
                                "loader": kw["loader_variant"], "engine_sha": kw["engine_sha256"]})
        if use_real:
            return real_loader(row, bundle, backend, **kw)
        # Emulate the tensor backend on CPU and GPU paths, including TRT slots.
        # No fake per-window timings, energy or verdicts are returned here.
        if cmd == "_worker-memory-startup":
            import numpy as np
            endpoint = lambda k: np.asarray([1 + k / 700.], dtype="float32")
            wrapper = lambda x: x
        else:
            endpoint = lambda k: k
            wrapper = lambda k: SimpleNamespace(item=lambda: 1 + k / 700.)

        def frontend(pressure, k):
            trace["forward_calls"] += 1
            return endpoint(k)

        return dict(frontend=SimpleNamespace(reset=lambda: None, process_buffer_window=frontend),
                    frontend_kind="lab", fp32_info={"api": "TEST_ONLY"}, model_key="test_endpoint",
                    device=SimpleNamespace(type="cpu"), mode="static_neural", wrapper=wrapper)

    jr._load_config_runner = audited_loader
    if cmd in ("_worker-r2-latency", "_worker-r2-power") and not use_real:
        # Only accelerate the child runner's minimum warmup time, not IPC timeouts.
        import time
        class Clock:
            def __getattr__(self, key):
                if key == "monotonic":
                    return lambda: time.monotonic() + trace["forward_calls"] * .02
                return getattr(time, key)
        jr.time = Clock()
    rc = jr.main()
    with Path(os.environ["PILOT_LAB_TRACE"]).open("a") as stream:
        print(json.dumps(trace), file=stream)
    return rc


class SimpleNamespaceRuntime:
    def __init__(self, logger):
        self.logger = logger


if __name__ == "__main__":
    raise SystemExit(_child())
