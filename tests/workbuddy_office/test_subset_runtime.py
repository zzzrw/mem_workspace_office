import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.workbuddy_office import subset_runtime


def staged_task(tmp_path: Path, subset: str, dockerfile: str):
    root = tmp_path / f"workbuddy-subset-{subset}-abc123"
    root.mkdir()
    task = (root / "upstream/workbuddy-bench/.workspace/tmp/staged" /
            root.name / f"wb-bench-{subset}-v1.0/tasks/example")
    (task / "environment").mkdir(parents=True)
    (task / "environment/Dockerfile").write_text(dockerfile)
    return root, task


def test_web_staging_adds_dependency_and_records_hashes(tmp_path):
    root, task = staged_task(tmp_path, "web", "FROM python:3.12-slim\nRUN python3 -m playwright install --with-deps chromium\n")
    audit = subset_runtime.stage_task_dockerfile(subset="web", run_root=root, task_dir=task)
    content = (task / "environment/Dockerfile").read_text()
    assert content.startswith("FROM public.ecr.aws/docker/library/python:3.12-slim\n")
    assert content.index("libatomic1") < content.index("RUN python3 -m playwright install")
    assert audit == json.loads((root / "dockerfile-adaptation.json").read_text())
    assert audit["original_sha256"] != audit["staged_sha256"]


def test_staging_rejects_foreign_directory(tmp_path):
    root, task = staged_task(tmp_path, "code", "FROM python:3.12-slim\n")
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    with pytest.raises(ValueError, match="staging"):
        subset_runtime.stage_task_dockerfile(subset="code", run_root=root, task_dir=foreign)
    assert (task / "environment/Dockerfile").read_text() == "FROM python:3.12-slim\n"


def test_security_sidecar_uses_verified_digest_and_scoped_tag(tmp_path, monkeypatch):
    root = tmp_path / "workbuddy-subset-sec-abc123"
    root.mkdir()
    digest = "sha256:" + "1" * 64
    calls = []
    monkeypatch.setattr(subset_runtime, "_verified_registry_config_digest", lambda: digest)

    def run(args, **kwargs):
        calls.append(args)
        if args[:3] == ["docker", "image", "inspect"]:
            return SimpleNamespace(returncode=1 if args[3].startswith("memdemo-security/") else 0, stdout=digest + "\n")
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(subset_runtime.subprocess, "run", run)
    env = subset_runtime.verified_security_sidecar_env(run_root=root, expected_config_digest=digest)
    assert env["WB_SECURITY_SIDECAR_CONFIG_DIGEST"] == digest
    assert env["WB_SECURITY_SIDECAR_BASE_TAG"] == "memdemo-security/abc123-verified-base:local"
    assert ["docker", "tag", digest, env["WB_SECURITY_SIDECAR_BASE_TAG"]] in calls
    with pytest.raises(ValueError, match="provided Security digest"):
        subset_runtime.verified_security_sidecar_env(run_root=root, expected_config_digest="sha256:" + "2" * 64)
