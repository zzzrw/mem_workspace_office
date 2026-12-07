"""Runtime setup for one run-owned WorkBuddy Code, Web, or Security trial.

All Dockerfile changes are confined to the staged task copy. The source dataset,
shared environment and Harbor installation remain untouched.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

import httpx

from mem_demo.benchmarks.workbuddy_office.docker_compat import export_harness_image_root


SUBSETS = frozenset({"code", "web", "sec"})
SECURITY_INDEX = "sha256:afc0137758ab4ce399d47a299f9abbacbf522b52a17e59cbb4b4e7a1a66e9196"
SECURITY_IMAGE = "gogost/gost:3.2.7-nightly.20260602"


def _run_root(run_root: Path, subset: str | None = None) -> Path:
    root = Path(run_root).resolve(strict=True)
    if not root.is_dir() or not root.name.startswith("workbuddy-subset-"):
        raise ValueError("expected a dedicated WorkBuddy subset run directory")
    if subset is not None and (subset not in SUBSETS or not root.name.startswith(f"workbuddy-subset-{subset}-")):
        raise ValueError("run directory does not match the requested subset")
    return root


def prepare_harness_export(*, image: str, run_id: str, run_root: Path) -> Path:
    """Export the pinned harness and make its read-only mount traversable by dev."""
    root = _run_root(run_root)
    if run_id != root.name:
        raise ValueError("harness export run id must match its run directory")
    harness_root = export_harness_image_root(image=image, run_id=run_id, run_root=root)
    # Only exported image directories are changed. The files retain image modes,
    # and the container receives this tree through a read-only bind mount.
    for directory, _, _ in os.walk(harness_root, followlinks=False):
        path = Path(directory)
        path.chmod(path.stat().st_mode | 0o055)
    return harness_root


def stage_task_dockerfile(*, subset: str, run_root: Path, task_dir: Path) -> dict[str, Any]:
    """Apply the minimal image compatibility changes to this run's staged task."""
    root = _run_root(run_root, subset)
    task = Path(task_dir).resolve(strict=True)
    expected_staging = root / "upstream/workbuddy-bench/.workspace/tmp/staged" / root.name
    if not task.is_relative_to(expected_staging.resolve(strict=True)):
        raise ValueError("task directory must belong to this run's dataset staging")
    dockerfile = task / "environment" / "Dockerfile"
    original = dockerfile.read_text(encoding="utf-8")
    base_pattern = r"(?m)^([ \t]*)FROM (?:python:3\.12-slim|public\.ecr\.aws/docker/library/python:3\.12-slim)[ \t]*$"
    matches = list(re.finditer(base_pattern, original))
    if len(matches) != 1 or len(re.findall(r"(?m)^[ \t]*FROM[ \t]+", original)) != 1:
        raise ValueError("unexpected base image or multi-stage Dockerfile")
    match = matches[0]
    updated = original[:match.start()] + match.group(1) + "FROM public.ecr.aws/docker/library/python:3.12-slim" + original[match.end():]
    changes = ["use locally available equivalent Python base image"]
    if subset == "web" and "RUN python3 -m playwright install" in updated:
        updated = updated.replace(
            "RUN python3 -m playwright install",
            "RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 "
            "&& rm -rf /var/lib/apt/lists/*\n\nRUN python3 -m playwright install",
            1,
        )
        changes.append("install libatomic1 before Playwright")
    if subset == "sec" and "--no-install-recommends sqlite3" in updated:
        updated = updated.replace("--no-install-recommends sqlite3", "--no-install-recommends sqlite3 curl procps", 1)
        changes.append("install curl and procps for CBC in SQLite task environment")
    dockerfile.write_text(updated, encoding="utf-8")
    audit = {
        "subset": subset,
        "task": task.name,
        "dockerfile": str(dockerfile),
        "original_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "staged_sha256": hashlib.sha256(updated.encode()).hexdigest(),
        "changes": changes,
    }
    (root / "dockerfile-adaptation.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def _verified_registry_config_digest() -> str:
    """Resolve Docker Hub's pinned manifest index to its verified amd64 config."""
    accept = ", ".join((
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ))
    with httpx.Client(timeout=20) as client:
        auth = client.get("https://auth.docker.io/token", params={
            "service": "registry.docker.io", "scope": "repository:gogost/gost:pull",
        })
        auth.raise_for_status()
        headers = {"Authorization": "Bearer " + auth.json()["token"], "Accept": accept}

        def manifest(digest: str) -> dict[str, Any]:
            response = client.get("https://registry-1.docker.io/v2/gogost/gost/manifests/" + digest, headers=headers)
            response.raise_for_status()
            if "sha256:" + hashlib.sha256(response.content).hexdigest() != digest:
                raise ValueError("registry manifest did not match its pinned digest")
            return response.json()

        index = manifest(SECURITY_INDEX)
        entries = [entry for entry in index.get("manifests", [])
                   if entry.get("platform", {}).get("architecture") == "amd64"
                   and entry.get("platform", {}).get("os") == "linux"]
        if len(entries) != 1:
            raise ValueError("Security sidecar index did not contain one amd64 Linux image")
        image = manifest(entries[0]["digest"])
        digest = image.get("config", {}).get("digest", "")
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
            raise ValueError("Security sidecar manifest has no valid config digest")
        return digest


def verified_security_sidecar_env(
    *, run_root: Path, expected_config_digest: str | None = None,
    local_image: str = SECURITY_IMAGE,
) -> dict[str, str]:
    """Build environment for existing scoped sidecar adapter after OCI verification.

    The returned base tag is unique to this run. Its caller owns its later
    removal after Harbor exits; no shared tag, image or network policy is changed.
    """
    root = _run_root(run_root, "sec")
    suffix = root.name.removeprefix("workbuddy-subset-sec-")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,63}", suffix):
        raise ValueError("Security run suffix is not a valid scoped Docker tag")
    digest = _verified_registry_config_digest()
    if expected_config_digest is not None and expected_config_digest != digest:
        raise ValueError("provided Security digest differs from the verified OCI manifest")
    inspected = subprocess.run(
        ["docker", "image", "inspect", local_image, "--format", "{{.Id}}"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if inspected != digest:
        raise ValueError("local Security sidecar image does not match the pinned OCI manifest")
    base = f"memdemo-security/{suffix}-verified-base:local"
    sidecar = f"memdemo-security/{suffix}-sidecar:local"
    existing = subprocess.run(["docker", "image", "inspect", base], capture_output=True, text=True)
    if existing.returncode == 0:
        raise FileExistsError("run-scoped Security image tag already exists")
    subprocess.run(["docker", "tag", digest, base], check=True, capture_output=True, text=True)
    env = {
        "WB_SECURITY_USE_VERIFIED_SIDECAR": "1",
        "WB_SECURITY_SIDECAR_CONFIG_DIGEST": digest,
        "WB_SECURITY_SIDECAR_LOCAL_IMAGE": base,
        "WB_SECURITY_SIDECAR_BASE_TAG": base,
        "WB_SECURITY_SIDECAR_TAG": sidecar,
    }
    (root / "security-sidecar-verification.json").write_text(json.dumps({
        "registry_index": SECURITY_INDEX,
        "verified_config_digest": digest,
        "local_image": local_image,
        "owned_base_tag": base,
        "owned_sidecar_tag": sidecar,
    }, indent=2) + "\n", encoding="utf-8")
    return env
