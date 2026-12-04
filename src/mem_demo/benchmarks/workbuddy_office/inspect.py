"""Conservative static audit for WorkBuddy Office task environments."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DockerAudit:
    task_id: str
    base_images: tuple[str, ...]
    dockerfile_instructions: tuple[str, ...]
    compose_services: tuple[str, ...]
    bind_mounts: tuple[str, ...]
    host_writes: tuple[str, ...]
    findings: tuple[str, ...]

    @property
    def safe_for_dry_run(self) -> bool:
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"safe_for_dry_run": self.safe_for_dry_run}


_FROM = re.compile(r"^\s*FROM\s+(\S+)", re.IGNORECASE)
_INSTRUCTION = re.compile(r"^\s*([A-Z][A-Z0-9_-]*)\b")
_BIND = re.compile(r"(?:/var/run/docker\.sock|/docker.sock|/etc/docker|/var/lib/docker)")
_HOST_WRITE = re.compile(r"(?:^|\s)(/(?:home|root|tmp|var|mnt|opt|workspace)(?:/[^\s;&|]*)?)")


def _compose_text_findings(text: str) -> tuple[list[str], list[str], list[str]]:
    findings: list[str] = []
    services: list[str] = []
    mounts: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^[A-Za-z0-9_.-]+:\s*$", stripped) and not stripped.startswith(("version:", "services:")):
            services.append(stripped[:-1])
        lowered = stripped.casefold()
        if "privileged:" in lowered and re.search(r"privileged:\s*true\b", lowered):
            findings.append("compose enables privileged: true")
        if re.search(r"network_mode:\s*['\"]?host\b", lowered):
            findings.append("compose uses network_mode: host")
        if _BIND.search(stripped):
            mounts.append(stripped)
            findings.append("compose references a Docker host path or socket")
    return services, mounts, findings


def audit_task(task_dir: str | Path, *, task_id: str | None = None) -> DockerAudit:
    """Inspect Dockerfile and compose text without parsing or executing Docker."""

    root = Path(task_dir).resolve()
    dockerfile = root / "environment/Dockerfile"
    compose = root / "environment/docker-compose.yaml"
    if not dockerfile.is_file() or not compose.is_file():
        raise ValueError(f"task environment is incomplete: {root}")
    docker_text = dockerfile.read_text(encoding="utf-8")
    compose_text = compose.read_text(encoding="utf-8")
    images: list[str] = []
    instructions: list[str] = []
    host_writes: list[str] = []
    findings: list[str] = []
    for line in docker_text.splitlines():
        match = _FROM.match(line)
        if match:
            images.append(match.group(1))
        instruction = _INSTRUCTION.match(line)
        if instruction:
            name = instruction.group(1).upper()
            instructions.append(name)
            if name == "VOLUME":
                findings.append("Dockerfile declares a host-managed volume")
            if name in {"ADD", "COPY"} and ".." in line:
                findings.append("Dockerfile copies a parent path")
        if "--privileged" in line.casefold():
            findings.append("Dockerfile command requests privileged mode")
        host_writes.extend(match.group(1) for match in _HOST_WRITE.finditer(line))
    services, mounts, compose_findings = _compose_text_findings(compose_text)
    findings.extend(compose_findings)
    if not services:
        findings.append("compose contains no detectable service")
    return DockerAudit(
        task_id=task_id or root.name,
        base_images=tuple(dict.fromkeys(images)),
        dockerfile_instructions=tuple(instructions),
        compose_services=tuple(dict.fromkeys(services)),
        bind_mounts=tuple(dict.fromkeys(mounts)),
        host_writes=tuple(dict.fromkeys(host_writes)),
        findings=tuple(dict.fromkeys(findings)),
    )
