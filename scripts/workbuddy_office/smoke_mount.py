"""Exercise the Office Harbor bind-mount adapter on the current Docker API.

This is an infrastructure probe using Alpine, not a benchmark task or CBC run.
It creates a unique Compose project and retains a report in a fresh run dir.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import yaml
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from mem_demo.benchmarks.workbuddy_office.docker_compat import (
    OfficeDockerEnvironment,
)


def _docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], text=True, capture_output=True, check=check)


def _owned(project: str) -> dict[str, list[str]]:
    return {
        "containers": _docker("ps", "-aq", "--filter", f"label=com.docker.compose.project={project}").stdout.splitlines(),
        "networks": _docker("network", "ls", "-q", "--filter", f"label=com.docker.compose.project={project}").stdout.splitlines(),
    }


def main() -> int:
    run_id = f"{uuid.uuid4().hex[:12]}"
    run_root = Path(__file__).resolve().parents[2] / "runs" / f"workbuddy-office-harbor-smoke-{run_id}"
    run_root.mkdir(mode=0o700)
    project = f"wb-office-harbor-smoke-{run_id}"
    expected_image = "workbuddy-bench/harness/codebuddy-code:2.109.3"
    os.environ["WB_OFFICE_RUN_ROOT"] = str(run_root)
    os.environ["WB_OFFICE_RUN_ROOT"] = str(run_root)
    os.environ["WB_OFFICE_HARNESS_IMAGE"] = expected_image
    report: dict[str, object] = {"run_root": str(run_root), "project": project, "scope": "Alpine mount only, not CBC or Office task"}
    try:
        before = _owned(project)
        if any(before.values()):
            raise RuntimeError("newly generated project name is already in use")
        # This smoke checks Harbor/Compose bind semantics, not OCI extraction.
        # Alpine contains absolute symlinks rejected by the production data
        # filter, so use a minimal run-owned test directory instead.
        export = run_root / "harness-root"
        export.mkdir(mode=0o700)
        (export / "probe.txt").write_text("office-bind-smoke\n")
        environment_dir = run_root / "environment"
        environment_dir.mkdir()
        # The file exists for Harbor definition validation; Compose is invoked
        # with an explicit isolated config below.
        (environment_dir / "docker-compose.yaml").write_text("services:\n  main:\n    image: alpine:latest\n")
        trial = TrialPaths(trial_dir=run_root / "results" / "trial-1")
        trial.trial_dir.mkdir(parents=True)
        env = OfficeDockerEnvironment(
            environment_dir=environment_dir,
            environment_name="office-harbor-mount-smoke",
            session_id=project,
            trial_paths=trial,
            task_env_config=EnvironmentConfig(),
            mounts=[{"type": "image", "source": expected_image,
                     "target": "/opt/codebuddy-code", "read_only": True}],
        )
        mounts_path = env._write_mounts_compose_file()
        mount_config = json.loads(mounts_path.read_text())
        report["adapted_mount"] = mount_config["services"]["main"]["volumes"][0]
        main_config = run_root / "compose.yaml"
        main_config.write_text(yaml.safe_dump({"services": {"main": {
            "image": "alpine:latest",
            "command": ["sh", "-euc", "test \"$(cat /opt/codebuddy-code/probe.txt)\" = office-bind-smoke; "
                        "if touch /opt/codebuddy-code/write-probe 2>/dev/null; then exit 41; fi; "
                        "echo harbor_mount_read_ok_ro_enforced"],
        }}}, sort_keys=False))
        cmd = ["compose", "--project-name", project, "--project-directory", str(run_root),
               "-f", str(main_config), "-f", str(mounts_path)]
        try:
            result = _docker(*cmd, "run", "--rm", "--no-deps", "main", check=False)
            (run_root / "compose-run.log").write_text(result.stdout + result.stderr)
            report["run_exit_code"] = result.returncode
            report["read_only_verified"] = result.returncode == 0 and "harbor_mount_read_ok_ro_enforced" in result.stdout
        finally:
            # The freshly generated project was absent before this probe. This
            # command addresses only that project, never the shared daemon.
            down = _docker(*cmd, "down", "--remove-orphans", check=False)
            (run_root / "compose-down.log").write_text(down.stdout + down.stderr)
            report["down_exit_code"] = down.returncode
            report["owned_after"] = _owned(project)
        if not report["read_only_verified"] or report["down_exit_code"] or any(report["owned_after"].values()):
            raise RuntimeError("Harbor mount/cleanup smoke failed; inspect run logs")
        return 0
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        return 1
    finally:
        (run_root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), file=sys.stdout)


if __name__ == "__main__":
    raise SystemExit(main())
