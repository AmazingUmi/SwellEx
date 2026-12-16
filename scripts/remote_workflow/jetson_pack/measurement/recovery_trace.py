"""Read-only, bounded system snapshots around a Bartlett Pilot child.

These snapshots are additional observations, never replacements for the
immediate pre/post checks. Meminfo fields overlap and must not be summed.
"""
from __future__ import annotations

from pathlib import Path
import time

from scripts.remote_workflow.jetson_pack.verification.artifacts import (
    RECOVERY_SCHEDULE as SCHEDULE, validate_recovery_trace as validate,
)


def snapshot(proc_root: Path, offset: int) -> dict:
    begin = time.monotonic_ns()
    fields = {}
    for line in (proc_root / "meminfo").read_text().splitlines():
        name, _, value = line.partition(":")
        parts = value.split()
        if len(parts) == 2 and parts[1] == "kB":
            fields[name] = int(parts[0]) * 1024
    counters = {k: int(v) for k, v in (r.split() for r in (proc_root / "vmstat").read_text().splitlines())
                if k in ("pswpin", "pswpout", "oom_kill", "pgmajfault", "pgfault")
                or k.startswith(("pgscan_", "pgsteal_", "allocstall"))}
    return dict(offset_s=offset, start_ns=begin, end_ns=time.monotonic_ns(),
                meminfo_bytes=fields, vmstat=counters)


def followup(proc_root, before, clock, output):
    """Keep every completed sample even if a later read fails."""
    rows = [before]
    trace = dict(virtual_clock=clock.is_virtual, snapshots=rows)
    epoch = clock.monotonic()
    for offset in SCHEDULE:
        if offset:
            clock.sleep(max(0., epoch + offset - clock.monotonic()))
        row = snapshot(proc_root, offset)
        output(row)
        rows.append(row)
    validate(trace, clock.is_virtual)
    return trace
