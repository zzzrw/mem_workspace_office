"""Run-owned, credential-free source snapshot for WorkBuddy controllers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class SourceIntegrityError(ValueError):
    """A run-owned source snapshot no longer matches its recorded identity."""


def freeze_source(repo: Path, root: Path) -> Path:
    destination = root / "source"
    destination.mkdir(mode=0o700)
    hashes = {}
    paths = sorted((repo / "src/mem_demo").rglob("*.py"))
    paths += sorted((repo / "scripts/workbuddy_office").glob("*.py"))
    paths += sorted((repo / "upstream/workbuddy-bench/src/workbuddy_bench").rglob("*.py"))
    package_marker = repo / "scripts/__init__.py"
    if package_marker.is_file():
        paths.append(package_marker)
    for source in paths:
        relative = source.relative_to(repo)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        content = source.read_bytes()
        target.write_bytes(content)
        hashes[str(relative)] = hashlib.sha256(content).hexdigest()
    upstream = repo / "upstream/workbuddy-bench"
    for subdir in ("configs", "datasets/wb-bench-office-v1.0"):
        source_root = upstream / subdir
        if not source_root.is_dir():
            continue
        for source in sorted(p for p in source_root.rglob("*") if p.is_file()):
            if source.is_symlink():
                raise SourceIntegrityError("upstream snapshot contains a symlink")
            relative = source.relative_to(repo)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            content = source.read_bytes()
            target.write_bytes(content)
            hashes[str(relative)] = hashlib.sha256(content).hexdigest()
    (root / "source-hashes.json").write_text(
        json.dumps(hashes, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return destination


def verify_source(root: Path) -> None:
    destination = root / "source"
    expected = json.loads((root / "source-hashes.json").read_text(encoding="utf-8"))
    actual = {}
    for relative in expected:
        source = destination / relative
        if source.is_dir():
            continue
        if source.is_symlink():
            raise SourceIntegrityError("frozen source contains a symlink")
        actual[str(source.relative_to(destination))] = hashlib.sha256(source.read_bytes()).hexdigest()
    for source in destination.rglob("*.py"):
        if source.is_relative_to(destination / "upstream/workbuddy-bench/.workspace"):
            continue
        if str(source.relative_to(destination)) not in expected:
            raise SourceIntegrityError("unrecorded Python source in snapshot")
    if actual != expected:
        raise SourceIntegrityError("frozen source differs from recorded hashes")
