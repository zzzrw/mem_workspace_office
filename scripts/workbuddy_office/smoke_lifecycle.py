"""Exercise the Office Harbor adapter's actual start/exec/stop on API 1.46.

This is an infrastructure smoke, NOT an Office task or grading smoke. It
creates a fresh run root and Compose project, and does not access any model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import uuid
from pathlib import Path

from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from mem_demo.benchmarks.workbuddy_office.docker_compat import (
    OfficeDockerEnvironment,
    _docker_snapshot,
    _project_resources,
    export_harness_image_root,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--harness-image", required=True)
    parser.add_argument("--base-image", required=True)
    args = parser.parse_args()

    repo = args.repo_root.resolve(strict=True)
    run_id = "lifecycle-" + uuid.uuid4().hex[:12]
    root = repo / "runs" / f"workbuddy-office-{run_id}"
    root.mkdir(mode=0o700)
    trial_name = "lifecycle-" + uuid.uuid4().hex[:12]
    session = trial_name + "__env"
    project = session.lower()
    report: dict[str, object] = {
        "run_root": str(root), "project": project,
        "scope": "Harbor start/exec/stop infrastructure only; no task, model, or score",
        "harness_image": args.harness_image, "base_image": args.base_image,
    }
    env: OfficeDockerEnvironment | None = None
    started = False
    try:
        if any(_project_resources(project).values()):
            raise RuntimeError("generated project existed before smoke")
        subprocess.run(["docker", "image", "inspect", args.base_image], check=True,
                       stdout=subprocess.DEVNULL)
        before = _docker_snapshot()
        report["containers_before"] = sorted(before["containers"])
        report["networks_before"] = sorted(before["networks"])
        export_harness_image_root(image=args.harness_image, run_id=run_id, run_root=root)
        os.environ["WB_OFFICE_RUN_ROOT"] = str(root)
        os.environ["WB_OFFICE_HARNESS_IMAGE"] = args.harness_image
        environment = root / "environment"
        environment.mkdir()
        # Prebuilt image avoids creating an unrelated image during this smoke.
        (environment / "docker-compose.yaml").write_text("services:\n  main: {}\n")
        trial = TrialPaths(trial_dir=root / "results" / trial_name)
        trial.trial_dir.mkdir(parents=True)
        env = OfficeDockerEnvironment(
            environment_dir=environment,
            environment_name="office-cbc-lifecycle-smoke",
            session_id=session,
            trial_paths=trial,
            task_env_config=EnvironmentConfig(docker_image=args.base_image),
            mounts=[{"type": "image", "source": args.harness_image,
                     "target": "/opt/codebuddy-code", "read_only": True}],
        )
        asyncio.run(env.start(force_build=False))
        started = True
        report["owned_during"] = {k: sorted(v) for k, v in _project_resources(project).items()}
        if not report["owned_during"]["containers"]:
            raise RuntimeError("Harbor did not create the expected project container")
        result = asyncio.run(env.exec(
            "sh -euc 'test -x /opt/codebuddy-code/bin/cbc; "
            "/opt/codebuddy-code/bin/cbc --version; "
            "if touch /opt/codebuddy-code/write-probe 2>/dev/null; then exit 41; fi'",
            timeout_sec=30,
        ))
        report["exec_return_code"] = result.return_code
        report["exec_stdout"] = result.stdout[-1000:]
        if result.return_code != 0 or "2.109.3" not in result.stdout:
            raise RuntimeError("Harbor exec/CBC read-only smoke failed")
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        # This unique project was absent at the start. Never use broad cleanup.
        if env is not None and (started or any(_project_resources(project).values())):
            try:
                asyncio.run(env.stop(delete=False))
                report["stop_passed"] = True
            except Exception as exc:
                report["stop_error"] = f"{type(exc).__name__}: {exc}"
        after = _docker_snapshot()
        report["owned_after"] = {k: sorted(v) for k, v in _project_resources(project).items()}
        report["new_containers_remaining"] = sorted(after["containers"] - before["containers"]) if "before" in locals() else []
        report["new_networks_remaining"] = sorted(after["networks"] - before["networks"]) if "before" in locals() else []
        report["unexpected_removed"] = {
            k: sorted(before[k] - after[k]) for k in before
        } if "before" in locals() else {}
        report["passed"] = (
            "error" not in report and report.get("stop_passed") is True
            and not any(report["owned_after"].values())
            and not report["new_containers_remaining"]
            and not report["new_networks_remaining"]
            and not any(report["unexpected_removed"].values())
        )
        (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"report": str(root / "report.json"), "passed": report["passed"],
                          "error": report.get("error"), "stop_error": report.get("stop_error")}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
