"""Ship the local source snapshot to one fixed Topic 11 project directory and verify every file.

    python3 -m scripts.remote_workflow.jetson_pack.dispatch.deliver {haiqin,jetson} [--check]
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

from scripts.remote_workflow import source_snapshot
from scripts.remote_workflow.jetson_pack.dispatch import plan as ep

ROOTS = {"haiqin": ep.HAIQIN_ROOT, "jetson": ep.JETSON_ROOT}

# Runs on the target with the text of source_snapshot.py prepended, so both ends list files by the same rules.
_REMOTE = r'''
import fcntl, hashlib, json, sys, tarfile, tempfile
def digests(project):
    out = {}
    for rel in source_files(project, use_git=False):
        out[rel.as_posix()] = hashlib.sha256((project / rel).read_bytes()).hexdigest()
    return out
def locked(path, flags=os.O_RDONLY):
    fd = os.open(str(path), flags, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("E_BUSY: %s is in use" % path)
    return fd
def main():
    root, host, check = Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "check"
    project = root / "project"
    if project.resolve() != project or not project.is_dir():
        sys.exit("E_DEPLOYMENT: %s is missing or redirected" % project)
    want = json.loads(sys.stdin.buffer.readline())
    removed = []
    if not check:
        fds = [locked(project)]
        if host == "jetson":
            fds.append(locked(root / ".r2_device.lock.guard", os.O_CREAT | os.O_RDWR))
            if os.path.lexists(str(root / ".r2_device.lock")):
                sys.exit("E_BUSY: .r2_device.lock exists, check the task record first")
        else:
            fds += [locked(p.parent) for p in sorted((root / "records").rglob("task.json"))]
        before = digests(project)
        with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
            for member in tar:
                if member.name not in want or not member.isfile():
                    sys.exit("E_PAYLOAD: unexpected %s" % member.name)
                target = project / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                data = tar.extractfile(member).read()
                if hashlib.sha256(data).hexdigest() != want[member.name]:
                    sys.exit("E_PAYLOAD: source changed: %s" % member.name)
                with tempfile.NamedTemporaryFile(dir=target.parent, prefix="._part-", delete=False) as part:
                    try:
                        part.write(data)
                        part.flush()
                        os.fchmod(part.fileno(), member.mode)
                        os.replace(part.name, target)
                    finally:
                        Path(part.name).unlink(missing_ok=True)
        removed = sorted(set(before) - set(want))
        for rel in removed:
            (project / rel).unlink()
    have = digests(project)
    print(json.dumps({
        "host": host, "project": str(project), "files": len(have), "removed": removed,
        "missing": sorted(set(want) - set(have)), "extra": sorted(set(have) - set(want)),
        "different": sorted(k for k in want if k in have and want[k] != have[k])}))
main()
'''


def remote_script() -> str:
    return Path(source_snapshot.__file__).read_text(encoding="utf-8") + _REMOTE


def payload(project_root: Path, files: dict[str, str], *, check: bool) -> bytes:
    out = io.BytesIO()
    out.write(json.dumps(files).encode() + b"\n")
    if not check:
        with tarfile.open(fileobj=out, mode="w|", format=tarfile.GNU_FORMAT) as tar:
            for rel in files:
                path = project_root / rel
                info = tarfile.TarInfo(rel)
                info.size, info.mode = path.stat().st_size, path.stat().st_mode & 0o755
                with path.open("rb") as handle:
                    tar.addfile(info, handle)
    return out.getvalue()


def deliver(host: str, project_root: Path, *, check: bool = False, runner=subprocess.run) -> int:
    files = ep.enumerate_snapshot(project_root)
    command = shlex.join(["python3", "-B", "-c", remote_script(), str(ROOTS[host]), host,
                          "check" if check else "deliver"])
    proc = runner(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
                   "-o", "ServerAliveCountMax=3", host, command],
                  input=payload(project_root, files, check=check), capture_output=True, check=False)
    if proc.returncode:
        print(proc.stderr.decode("utf-8", "replace").strip() or f"ssh exit {proc.returncode}", file=sys.stderr)
        return 1
    report = json.loads(proc.stdout)
    report["snapshot"] = ep.canonical_sha256(files)
    report["status"] = "FAIL" if report["missing"] or report["extra"] or report["different"] else "PASS"
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=sorted(ROOTS))
    parser.add_argument("--check", action="store_true", help="compare only, transfer nothing")
    args = parser.parse_args(argv)
    return deliver(args.host, Path(__file__).resolve().parents[4], check=args.check)


if __name__ == "__main__":
    sys.exit(main())
