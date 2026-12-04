"""Run the pinned CBC launcher through the read-only Harbor mount adapter."""

from __future__ import annotations

import json
import os
import subprocess
import uuid
from pathlib import Path

import yaml
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from mem_demo.benchmarks.workbuddy_office.docker_compat import OfficeDockerEnvironment


def _docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], text=True, capture_output=True, check=check)


def _owned(project: str) -> dict[str, list[str]]:
    return {
        "containers": _docker("ps", "-aq", "--filter", f"label=com.docker.compose.project={project}").stdout.splitlines(),
        "networks": _docker("network", "ls", "-q", "--filter", f"label=com.docker.compose.project={project}").stdout.splitlines(),
    }


def main() -> int:
    run_id = uuid.uuid4().hex[:12]
    export_root = Path(os.environ["WB_OFFICE_CBC_EXPORT_ROOT"]).resolve(strict=True)
    run_root = export_root.parent
    diagnostics = run_root / f"cbc-smoke-{run_id}"
    diagnostics.mkdir(mode=0o700)
    trial_id = f"cbc-smoke-{run_id}"
    project = f"{trial_id}__env"
    image = os.environ["WB_OFFICE_HARNESS_IMAGE"]
    base_image = "public.ecr.aws/docker/library/node@sha256:2cf067cfed83d5ea958367df9f966191a942351a2df77d6f0193e162b5febfc0"
    os.environ["WB_OFFICE_RUN_ROOT"] = str(run_root)
    report: dict[str, object] = {"run_root": str(run_root), "diagnostics": str(diagnostics), "project": project, "image": image}
    before = {
        "containers": _docker("ps", "-aq").stdout.splitlines(),
        "networks": _docker("network", "ls", "-q").stdout.splitlines(),
    }
    args: list[str] | None = None
    project_available = False
    try:
        if any(_owned(project).values()):
            raise RuntimeError("generated Compose project already exists; refusing to touch it")
        project_available = True
        envdir = diagnostics / "environment"
        envdir.mkdir()
        (envdir / "docker-compose.yaml").write_text(
            yaml.safe_dump({"services": {"main": {"image": base_image}}})
        )
        trial = TrialPaths(trial_dir=diagnostics / "results" / trial_id)
        trial.trial_dir.mkdir(parents=True)
        env = OfficeDockerEnvironment(
            environment_dir=envdir,
            environment_name="office-cbc-image-smoke",
            session_id=f"{trial_id}__env",
            trial_paths=trial,
            task_env_config=EnvironmentConfig(),
            mounts=[{"type": "image", "source": image,
                     "target": "/opt/codebuddy-code", "read_only": True}],
        )
        mount_file = env._write_mounts_compose_file()
        command = ["sh", "-euc", "ln -s /opt/codebuddy-code/bin/cbc /usr/local/bin/cbc; cbc --version"]
        compose = diagnostics / "compose.yaml"
        compose.write_text(yaml.safe_dump({"services": {"main": {
            "image": base_image, "command": command,
        }}}, sort_keys=False))
        args = ["compose", "--project-name", project, "--project-directory", str(diagnostics),
                "-f", str(compose), "-f", str(mount_file)]
        result = _docker(*args, "run", "--rm", "--no-deps", "main", check=False)
        (diagnostics / "cbc-version.log").write_text(result.stdout + result.stderr)
        report["run_exit_code"] = result.returncode
        report["version_output"] = (result.stdout + result.stderr).strip()[-2000:]
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if project_available and args is not None:
            # Project was absent at the start; never use a daemon-wide cleanup.
            down = _docker(*args, "down", "--remove-orphans", check=False)
            (diagnostics / "compose-down.log").write_text(down.stdout + down.stderr)
            report["down_exit_code"] = down.returncode
        after = {
            "containers": _docker("ps", "-aq").stdout.splitlines(),
            "networks": _docker("network", "ls", "-q").stdout.splitlines(),
        }
        report["new_containers_remaining"] = sorted(set(after["containers"]) - set(before["containers"]))
        report["new_networks_remaining"] = sorted(set(after["networks"]) - set(before["networks"]))
        owned_after = _owned(project)
        report["project_containers_remaining"] = owned_after["containers"]
        report["project_networks_remaining"] = owned_after["networks"]
        report["passed"] = (
            report.get("run_exit_code") == 0 and report.get("down_exit_code") == 0
            and "error" not in report
            and not any(report[k] for k in ("new_containers_remaining", "new_networks_remaining",
                                            "project_containers_remaining", "project_networks_remaining"))
        )
        (diagnostics / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
