import json
import io
import tarfile
from pathlib import Path

import pytest

from mem_demo.benchmarks.workbuddy_office.inspect import audit_task
from mem_demo.benchmarks.workbuddy_office.docker_compat import (
    _owned_trial_root,
    _require_delete_false,
    _require_fresh_project,
    adapt_harbor_mounts,
    export_harness_image_root,
    image_mount_to_run_bind,
)
from mem_demo.benchmarks.workbuddy_office.manifest import load_office_dataset
from mem_demo.benchmarks.workbuddy_office.report import load_office_score


def make_task(root: Path, task_id: str = "office-001", *, dangerous: bool = False) -> Path:
    task = root / "tasks" / task_id
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "instruction.md").write_text("Do the office task.\n")
    (task / "task.toml").write_text(
        f'[metadata]\nsource_case = "{task_id}"\ncategory = "doc-ops"\n\n[task]\ntitle = "test"\n'
    )
    (task / "environment/Dockerfile").write_text("FROM python:3.12-slim\nCOPY workspace.tar.gz /tmp/\n")
    compose = "services:\n  main:\n    image: test:latest\n"
    if dangerous:
        compose += "    privileged: true\n    network_mode: host\n    volumes:\n      - /var/run/docker.sock:/var/run/docker.sock\n"
    (task / "environment/docker-compose.yaml").write_text(compose)
    (task / "tests/verifier.toml").write_text('schema_version = "workbuddy.office.verifier.v1"\n')
    (task / "tests/judge.yaml").write_text("version: 1\n")
    (task / "tests/grading").mkdir()
    (task / "environment/workspace.tar.gz").write_bytes(b"archive")
    return task


def make_dataset(tmp_path: Path, *, dangerous: bool = False) -> Path:
    root = tmp_path / "wb-bench-office-v1.0"
    root.mkdir()
    (root / "dataset.toml").write_text(
        '[dataset]\nid = "wb-bench-office-v1.0"\nversion = "1.0"\n'
        '\n[stats.categories]\n"doc-ops" = 1\n"automation-workdir" = 0\n"data-file-ops" = 0\n'
    )
    make_task(root, dangerous=dangerous)
    return root


def test_manifest_is_static_and_does_not_unpack_workspace(tmp_path):
    root = make_dataset(tmp_path)
    dataset = load_office_dataset(root, expected_count=1)
    assert dataset.task_count == 1
    assert not (root / "tasks/office-001/environment/workspace").exists()
    assert dataset.tasks[0].task_id == "office-001"
    assert dataset.tasks[0].verifier_config_path == "tasks/office-001/tests/verifier.toml"
    assert dataset.tasks[0].grading_path == "tasks/office-001/tests/grading"
    assert dataset.tasks[0].judge_config_path == "tasks/office-001/tests/judge.yaml"


def test_manifest_rejects_non_office_task_category(tmp_path):
    root = make_dataset(tmp_path)
    task_config = root / "tasks/office-001/task.toml"
    task_config.write_text(task_config.read_text().replace(
        'category = "doc-ops"',
        'category = "security"',
    ))
    with pytest.raises(ValueError, match="non-Office category"):
        load_office_dataset(root, expected_count=1)


def test_docker_audit_rejects_host_escape_patterns(tmp_path):
    task = make_task(tmp_path / "dataset", dangerous=True)
    audit = audit_task(task)
    assert not audit.safe_for_dry_run
    assert any("privileged" in finding for finding in audit.findings)
    assert any("network_mode" in finding for finding in audit.findings)
    assert audit.bind_mounts


@pytest.mark.parametrize("payload,expected", [
    ({"tests_passed": 2, "tests_total": 4}, 0.5),
    ({"reward": 1.0}, 1.0),
    ({"tests": [{"passed": True}, {"passed": False}]}, 0.5),
])
def test_score_adapter(payload, expected, tmp_path):
    path = tmp_path / "score.json"
    path.write_text(json.dumps(payload))
    score = load_office_score(path)
    assert score.score == expected


def test_image_mount_adapts_only_to_run_owned_read_only_bind(tmp_path, monkeypatch):
    run_root = tmp_path / "run"
    export = run_root / "harness-root"
    export.mkdir(parents=True)
    monkeypatch.setenv("DOCKER_API_VERSION", "1.46")
    mounts = [
        {"type": "image", "source": "codebuddy-code:2.109.3", "target": "/opt/codebuddy-code", "read_only": True},
        {"type": "bind", "source": "/owned/logs", "target": "/logs"},
    ]

    adapted = adapt_harbor_mounts(mounts, run_root=run_root, exported_root=export,
                                  expected_image="codebuddy-code:2.109.3")

    assert adapted[0] == {
        "type": "bind",
        "source": str(export.resolve()),
        "target": "/opt/codebuddy-code",
        "read_only": True,
        "bind": {"create_host_path": False},
    }
    assert adapted[1] == mounts[1]
    assert __import__("os").environ["DOCKER_API_VERSION"] == "1.46"


@pytest.mark.parametrize("mutation", [
    {"type": "volume"},
    {"read_only": False},
    {"target": "relative"},
])
def test_image_mount_rejects_unsupported_or_writable_mounts(tmp_path, mutation):
    run_root = tmp_path / "run"
    export = run_root / "harness-root"
    export.mkdir(parents=True)
    mount = {"type": "image", "source": "cbc:tag", "target": "/opt/codebuddy-code", "read_only": True}
    mount.update(mutation)
    with pytest.raises(ValueError):
        image_mount_to_run_bind(mount, run_root=run_root, exported_root=export,
                                expected_image="cbc:tag")


def test_image_mount_rejects_export_outside_run_root(tmp_path):
    run_root = tmp_path / "run"
    export = tmp_path / "shared-export"
    run_root.mkdir()
    export.mkdir()
    mount = {"type": "image", "source": "cbc:tag", "target": "/opt/codebuddy-code", "read_only": True}

    with pytest.raises(ValueError, match="owned by this run"):
        image_mount_to_run_bind(mount, run_root=run_root, exported_root=export,
                                expected_image="cbc:tag")


def test_image_mount_rejects_unexpected_image_and_extra_mounts(tmp_path):
    run_root = tmp_path / "run"
    export = run_root / "harness-root"
    export.mkdir(parents=True)
    mount = {"type": "image", "source": "unrelated:tag", "target": "/opt/codebuddy-code", "read_only": True}
    with pytest.raises(ValueError, match="unexpected harness"):
        adapt_harbor_mounts([mount], run_root=run_root, exported_root=export,
                            expected_image="codebuddy-code:2.109.3")
    with pytest.raises(ValueError, match="exactly one"):
        adapt_harbor_mounts([], run_root=run_root, exported_root=export,
                            expected_image="codebuddy-code:2.109.3")


def test_office_trial_root_is_run_scoped(tmp_path):
    run_root = tmp_path / "workbuddy-office-run"
    trial = run_root / "results" / "trial-1"
    trial.mkdir(parents=True)
    _owned_trial_root(trial, run_root)
    other = tmp_path / "unrelated"
    other.mkdir()
    with pytest.raises(ValueError, match="inside this run"):
        _owned_trial_root(other, run_root)


def test_harness_export_removes_only_its_labeled_container(tmp_path, monkeypatch):
    import subprocess

    run_root = tmp_path / "workbuddy-office-strict-single-test-run"
    run_root.mkdir()
    calls = []
    labels = {
        "memdemo.workbuddy-office.run-id": "office-test-001",
        "memdemo.workbuddy-office.purpose": "harness-root-export",
    }

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(command, 0, "", "")
        if command[1] == "create":
            return subprocess.CompletedProcess(command, 0, "owned-container-id\n", "")
        if command[1] == "export":
            archive_path = Path(command[command.index("--output") + 1])
            with tarfile.open(archive_path, "w") as archive:
                content = b"#!/bin/sh\n"
                info = tarfile.TarInfo("bin/cbc")
                info.mode = 0o755
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
            return subprocess.CompletedProcess(command, 0, "", "")
        if command[1] == "inspect":
            return subprocess.CompletedProcess(command, 0, json.dumps({
                "Config": {"Labels": labels}, "State": {"Running": False},
            }), "")
        if command[1] == "rm":
            return subprocess.CompletedProcess(command, 0, "owned-container-id", "")
        raise AssertionError(command)

    monkeypatch.setattr("subprocess.run", fake_run)
    exported = export_harness_image_root(
        image="codebuddy-code:2.109.3",
        run_id="office-test-001",
        run_root=run_root,
        docker="docker",
    )

    assert (exported / "bin/cbc").stat().st_mode & 0o111
    assert (run_root / "harness-rootfs.tar").is_file()
    assert json.loads((run_root / "harness-image.json").read_text())["container_id"] == "owned-container-id"
    assert calls[1][-2:] == ["codebuddy-code:2.109.3", "/bin/true"]
    assert calls[-1] == ["docker", "rm", "owned-container-id"]


def test_office_cleanup_refuses_image_or_volume_deletion():
    with pytest.raises(ValueError, match="delete=False"):
        _require_delete_false(True)
    _require_delete_false(False)


def test_office_project_must_be_absent_before_start(monkeypatch):
    from mem_demo.benchmarks.workbuddy_office import docker_compat

    monkeypatch.setattr(docker_compat, "_project_resources", lambda name: {
        "containers": set(), "networks": set(), "volumes": set(),
    })
    _require_fresh_project("owned-trial__env")
    monkeypatch.setattr(docker_compat, "_project_resources", lambda name: {
        "containers": {"existing"}, "networks": set(), "volumes": set(),
    })
    with pytest.raises(RuntimeError, match="existed before"):
        _require_fresh_project("owned-trial__env")
