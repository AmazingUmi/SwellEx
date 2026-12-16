"""Offline review helpers for archived 15 W swap diagnostics."""
from __future__ import annotations

import json
import subprocess
import sys
import time

from scripts.remote_workflow.jetson_pack.benchmark import pilot_executors as pe
from scripts.remote_workflow.jetson_pack.dispatch import plan as ep
from scripts.remote_workflow.jetson_pack.measurement import memory_probe as mp

MIB = 1024**2
BACKENDS = ("idle", "cpu4", "gpu_static", "trt_accel")
PLAN_ID = "4a8e0803bffb1335cb4cf54793137c842228a7e5f4041653ac701d2f06b6fe3b"


def schedule():
    return [(n + 1, BACKENDS[(n + j) % 4]) for n in range(10) for j in range(4)]


def idle(raw, tag, number, duration=18.0):
    """Exercise the historical observer only in offline Linux tests."""
    from scripts.remote_workflow.jetson_pack.benchmark import runner
    if runner._on_jetson():
        raise ValueError("E_DEPLOYMENT: historical swap calibration is read-only")
    cmd = [sys.executable, "-IBS", "-c", "import sys; print('ready',flush=True);sys.stdin.read(1)"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        sampler = mp.ProcessMemorySampler(child.pid, interval_ms=20, tag=tag)
        samples = []
        try:
            if child.stdout.readline() != b"ready\n":
                raise RuntimeError("idle handshake")
            sampler.start()
            time.sleep(duration)
        finally:
            try:
                samples = sampler.stop(final_read=True)
            finally:
                try:
                    child.stdin.close()
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=3)
                    raise
                finally:
                    pe._save_parent_capture(
                        raw, tag=tag, req=dict(backend="idle", mode="15W", round=number,
                                             interval_ms=20, fixture_mode=False, config_id="-"),
                        proc=child, start_ticks=sampler.start_ticks, rows=sampler.rows(),
                        sampler_error=sampler.error, error=sys.exc_info()[1])
        analysis = mp.analyze_trace(samples, [], required_phases=(), expected_pid=child.pid,
                                    expected_start_ticks=sampler.start_ticks, requested_interval_ms=20,
                                    swap_growth_tolerance_bytes=32*MIB, sampler_error=sampler.error)
        ep.write_once_json(raw / "parent_analysis.json", {"analysis": analysis})
        if child.returncode or not analysis["ok"] or samples[-1]["t_mono_ns"] - samples[0]["t_mono_ns"] < duration*1e9:
            raise RuntimeError(f"idle capture rejected: {analysis['failures']}")


def judge(raw):
    cap = json.loads((raw / "parent_capture.json").read_text())
    rows = [json.loads(line) for line in (raw / "parent_samples.jsonl").read_text().splitlines()]
    if (cap["child_exit_code"] != 0 or cap["sampler_error"] or cap["error"] or not rows
            or cap["n_rows"] != len(rows) or not rows[-1]["final_read"]
            or any(not x["pid_ok"] or x["proc_gone"] or x["pid"] != cap["child_pid"]
                   or x["start_ticks"] != cap["start_ticks"] for x in rows)):
        raise RuntimeError("invalid observer record")
    swaps = [int(x["swap_free_bytes"]) for x in rows]
    peak = swaps[0] - min(swaps)
    if peak > 32*MIB:
        raise RuntimeError("SWAP_GROWTH")
    return dict(peak_bytes=peak, warning=peak > MIB, child_pid=cap["child_pid"],
                start_ticks=cap["start_ticks"], samples=len(rows))


if __name__ == "__main__":
    raise SystemExit("Historical swap calibration is read-only.")
