"""Shared source selection for Git checkouts and unpacked deployment trees."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Iterator

SOURCE_ROOTS = ("scripts", "simulation", "doc")
SOURCE_FILES = ("README.md", "AGENTS.md", ".gitignore", ".gitattributes", "pyproject.toml", "uv.lock", ".python-version")
EXCLUDED = {"output", "outputs", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".DS_Store"}


class SnapshotSymlinkError(ValueError):
    """A source or one of its ancestors below the project root is a symlink."""


def _excluded(name: str) -> bool:
    return name in EXCLUDED or name.startswith("._")


def _checkout_paths(root: Path) -> Iterator[Path]:
    # Include new source files and edits. Never fall back to a walk on Git errors.
    proc = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root, check=True, capture_output=True,
    )
    for raw in sorted(set(proc.stdout.split(b"\0")) - {b""}):
        yield Path(raw.decode("utf-8"))


def _deployed_paths(root: Path) -> Iterator[Path]:
    # There is no index in a shipped tree. Account for unexpected payloads too.
    def fail(error: OSError) -> None:
        raise error

    yield from map(Path, SOURCE_FILES)
    for name in SOURCE_ROOTS:
        base = root / name
        if base.is_symlink():
            raise SnapshotSymlinkError(f"Symlink source directory: {name}")
        try:
            base.stat()
        except FileNotFoundError:
            continue  # Pilot copies may omit whole source roots.
        for current, dirs, files in os.walk(base, onerror=fail):
            dirs[:] = [child for child in dirs if not _excluded(child)]
            directory = Path(current)
            for child in dirs:
                if (directory / child).is_symlink():
                    raise SnapshotSymlinkError(f"Symlink source directory: {directory / child}")
            for child in files:
                yield (directory / child).relative_to(root)


def source_files(root: Path, *, use_git: bool) -> list[Path]:
    """Relative paths only. The public dispatcher always requires a Git checkout."""
    paths = []
    for rel in _checkout_paths(root) if use_git else _deployed_paths(root):
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise ValueError(f"Unsafe source path: {rel}")
        if rel.parts[0] not in SOURCE_ROOTS and rel.as_posix() not in SOURCE_FILES:
            continue
        if any(map(_excluded, rel.parts)) or rel.suffix in {".pyc", ".pyo", ".asv"} or rel.name.endswith("~"):
            continue
        path = root / rel
        if path.is_symlink() or (use_git and any((root / p).is_symlink() for p in rel.parents if p.parts)):
            raise SnapshotSymlinkError(f"Symlink source files are not supported: {rel}")
        if path.is_file():
            paths.append(rel)
    return paths
