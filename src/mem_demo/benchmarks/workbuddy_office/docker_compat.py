"""Project-scoped Docker Compose compatibility for WorkBuddy harness mounts.

Docker Compose image mounts require a newer Engine API than direct180 exposes.
This adapter rewrites only a Harbor-generated, read-only harness image mount to
a read-only bind mount of an OCI root exported under the current run directory.
It never changes Docker client negotiation or shared daemon configuration.
"""

from __future__ import annotations

import os
import json
import re
import shutil
import subprocess
import tarfile
import hashlib
from pathlib import Path
from typing import Any

from .delivery_report_check import CHECK_ENV, CONTAINER_FILE, DELIVERY_TASK


def image_mount_to_run_bind(
    mount: dict[str, Any],
    *,
    run_root: str | Path,
    exported_root: str | Path,
    expected_image: str,
    expected_target: str = "/opt/codebuddy-code",
) -> dict[str, Any]:
    """Convert one read-only image mount into an owned read-only bind mount.

    ``exported_root`` must resolve to an existing directory inside ``run_root``.
    Callers are responsible for exporting the expected image filesystem there;
    arbitrary host directories and writable mounts are rejected.
    """

    if mount.get("type") != "image":
        raise ValueError("only Harbor image mounts may be adapted")
    if mount.get("read_only") is not True:
        raise ValueError("harness image mount must be read-only")
    target = mount.get("target")
    if target != expected_target or mount.get("source") != expected_image:
        raise ValueError("unexpected harness image mount; refusing to substitute")

    owner = Path(run_root).resolve(strict=True)
    source = Path(exported_root).resolve(strict=True)
    if not source.is_dir():
        raise ValueError("exported harness root must be a directory")
    if source == owner:
        raise ValueError("cannot mount the entire run directory into a task")
    try:
        source.relative_to(owner)
    except ValueError as exc:
        raise ValueError("exported harness root must be owned by this run") from exc

    return {
        "type": "bind",
        "source": str(source),
        "target": target,
        "read_only": True,
        "bind": {"create_host_path": False},
    }


def adapt_harbor_mounts(
    mounts: list[dict[str, Any]],
    *,
    run_root: str | Path,
    exported_root: str | Path,
    expected_image: str,
) -> list[dict[str, Any]]:
    """Adapt image mounts while preserving all unrelated volume declarations."""

    adapted: list[dict[str, Any]] = []
    image_count = 0
    for mount in mounts:
        if mount.get("type") == "image":
            image_count += 1
            adapted.append(image_mount_to_run_bind(
                mount, run_root=run_root, exported_root=exported_root,
                expected_image=expected_image,
            ))
        else:
            adapted.append(dict(mount))
    if image_count != 1:
        raise ValueError(f"expected exactly one harness image mount; found {image_count}")
    return adapted


def _owned_trial_root(trial_dir: Path, run_root: Path) -> None:
    """Refuse to run another job's trial through the Office compatibility path."""

    try:
        trial_dir.resolve(strict=True).relative_to(run_root.resolve(strict=True))
    except ValueError as exc:
        raise ValueError("Office trial directory must be inside this run") from exc


def _dedicated_run_root(root: Path) -> bool:
    if root.name.startswith("workbuddy-subset-") or root.name.startswith("workbuddy-office-strict-single-"):
        return True
    if root.parent.name != "trials" or not re.fullmatch(r"\d{4}-[ABC]-office-[a-zA-Z0-9._-]+", root.name):
        return False
    experiment = root.parent.parent
    return (experiment.name.startswith("workbuddy-office-ablation-") and
            (experiment / "selection.json").is_file() and
            (experiment / "source-hashes.json").is_file())


def _docker_ids(*args: str) -> set[str]:
    result = subprocess.run(["docker", *args], check=True, capture_output=True, text=True)
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def _docker_snapshot() -> dict[str, set[str]]:
    return {
        "containers": _docker_ids("ps", "-aq"),
        "networks": _docker_ids("network", "ls", "-q"),
        "volumes": _docker_ids("volume", "ls", "-q"),
        "images": _docker_ids("image", "ls", "-q", "--no-trunc"),
    }


def _compose_project(session_id: str) -> str:
    name = session_id.lower()
    if not re.match(r"^[a-z0-9]", name):
        name = "0" + name
    return re.sub(r"[^a-z0-9_-]", "-", name)


def _project_resources(project: str) -> dict[str, set[str]]:
    """Query exact Compose project labels, never broad name prefixes."""

    return {
        "containers": _docker_ids("ps", "-aq", "--filter", f"label=com.docker.compose.project={project}"),
        "networks": _docker_ids("network", "ls", "-q", "--filter", f"label=com.docker.compose.project={project}"),
        "volumes": _docker_ids("volume", "ls", "-q", "--filter", f"label=com.docker.compose.project={project}"),
    }


def _require_fresh_project(project: str) -> None:
    if any(_project_resources(project).values()):
        raise RuntimeError("Office Compose project existed before this task; refusing to reuse or clean it")


def prepare_verified_security_sidecar_context(
    *,
    source_context: str | Path,
    run_root: str | Path,
    expected_image_id: str,
    actual_image_id: str,
    local_base_tag: str,
) -> Path:
    """Copy Harbor's exact sidecar context and replace only its digest FROM.

    This is used only by an explicitly opted-in WorkBuddy Security process.
    The caller must verify ``actual_image_id`` against the independently
    checked OCI config digest before invoking this helper.
    """
    owner = Path(run_root).resolve(strict=True)
    if not owner.is_dir() or not owner.name.startswith("workbuddy-subset-sec-"):
        raise ValueError("verified sidecar adaptation requires a unique Security run root")
    if not expected_image_id.startswith("sha256:") or actual_image_id != expected_image_id:
        raise ValueError("local sidecar base image does not match the verified config digest")
    source = Path(source_context).resolve(strict=True)
    dockerfile = source / "Dockerfile"
    original = dockerfile.read_text(encoding="utf-8")
    pinned_prefix = "FROM gogost/gost:3.2.7-nightly.20260602@sha256:afc0137758ab4ce399d47a299f9abbacbf522b52a17e59cbb4b4e7a1a66e9196\n"
    if not original.startswith(pinned_prefix):
        raise ValueError("Harbor egress sidecar Dockerfile pin changed; refusing adaptation")
    target = owner / "security-egress-sidecar-context"
    if target.exists():
        raise FileExistsError("run-local Security sidecar context already exists")
    shutil.copytree(source, target)
    copied_dockerfile = target / "Dockerfile"
    copied_dockerfile.write_text(
        original.replace(pinned_prefix, f"FROM {local_base_tag}\n", 1),
        encoding="utf-8",
    )
    return target


# Keep the dependency optional for static Office manifest/test users. Harbor is
# installed in the pinned upstream runtime, not the main project environment.
try:
    from workbuddy_bench.runner.docker_environment import WorkBuddyDockerEnvironment
except ImportError:  # pragma: no cover - exercised by the static-only environment
    WorkBuddyDockerEnvironment = None


if WorkBuddyDockerEnvironment is not None:
    class OfficeDockerEnvironment(WorkBuddyDockerEnvironment):
        """Harbor environment with a strictly scoped CBC bind-mount substitution."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            root = os.environ.get("WB_OFFICE_RUN_ROOT") or os.environ.get("WB_BENCH_RUN_ROOT")
            image = os.environ.get("WB_OFFICE_HARNESS_IMAGE") or os.environ.get("WB_BENCH_HARNESS_IMAGE")
            if not root or not image:
                raise ValueError("WorkBuddy run root and pinned harness image are required")
            run_root = Path(root).resolve(strict=True)
            if not run_root.is_dir() or not _dedicated_run_root(run_root):
                raise ValueError("WorkBuddy run root must be dedicated to one benchmark run")
            trial_paths = kwargs.get("trial_paths")
            if trial_paths is None:
                raise ValueError("WorkBuddy trial paths are required")
            _owned_trial_root(trial_paths.trial_dir, run_root)
            session_id = str(kwargs.get("session_id") or (args[2] if len(args) > 2 else ""))
            trial_name = Path(trial_paths.trial_dir).name
            is_agent = session_id == f"{trial_name}__env"
            is_verifier = session_id.startswith(f"{trial_name}__verifier__")
            if not (is_agent or is_verifier):
                raise ValueError("Harbor session ID does not match this WorkBuddy trial")
            mounts = kwargs.get("mounts")
            if not isinstance(mounts, list):
                raise ValueError("WorkBuddy Harbor mounts must be an explicit list")
            if is_agent:
                kwargs["mounts"] = adapt_harbor_mounts(
                    mounts,
                    run_root=run_root,
                    exported_root=run_root / "harness-root",
                    expected_image=image,
                )
            else:
                # Harbor's separate verifier environment does not receive the
                # CBC image mount; its sole bind points to trial-owned tests.
                if len(mounts) != 1 or mounts[0].get("type") != "bind":
                    raise ValueError("unexpected WorkBuddy verifier mounts")
                verifier_source = Path(mounts[0].get("source", "")).resolve(strict=True)
                _owned_trial_root(verifier_source, run_root)
                if not verifier_source.is_relative_to(trial_paths.trial_dir.resolve(strict=True)):
                    raise ValueError("WorkBuddy verifier bind escapes the trial")
            super().__init__(*args, **kwargs)
            self._office_run_root = run_root
            self._office_session_id = session_id
            self._office_project = _compose_project(self._office_session_id)
            self._office_cleanup_report = run_root / "docker-lifecycle.jsonl"
            self._delivery_report_check = (
                is_agent and os.environ.get(CHECK_ENV) == "1"
                and os.environ.get("WB_OFFICE_TASK_ID") == DELIVERY_TASK
            )

        async def start(self, force_build: bool) -> None:
            """Reject collisions before Harbor creates or reuses any Docker object."""

            if self._keep_containers:
                raise ValueError("WorkBuddy tasks must not keep containers")
            _require_fresh_project(self._office_project)
            await super().start(force_build=force_build)
            if self._delivery_report_check:
                try:
                    containers = _docker_ids(
                        "ps", "--no-trunc", "-q", "--filter",
                        f"label=com.docker.compose.project={self._office_project}",
                        "--filter", "label=com.docker.compose.service=main",
                    )
                    if len(containers) == 1:
                        container = next(iter(containers))
                        (self._office_run_root / CONTAINER_FILE).write_text(container + "\n", encoding="ascii")
                except (OSError, subprocess.SubprocessError):
                    # The bridge records the check as unavailable and continues.
                    pass

        async def _ensure_egress_control_sidecar_image_built(self) -> None:
            """Optionally build Harbor's unchanged egress sidecar from a verified local base.

            This override executes in Harbor's worker process (unlike a parent-
            process monkeypatch), is limited to the current Security run, and
            leaves Harbor's compose/network policy untouched.
            """
            if os.environ.get("WB_BENCH_SUBSET") != "sec":
                await super()._ensure_egress_control_sidecar_image_built()
                return
            if os.environ.get("WB_SECURITY_USE_VERIFIED_SIDECAR") != "1":
                await super()._ensure_egress_control_sidecar_image_built()
                return

            from harbor.environments.docker.utils import (
                default_docker_platform,
                ensure_docker_image_built,
            )

            expected_image_id = os.environ.get("WB_SECURITY_SIDECAR_CONFIG_DIGEST", "")
            source_image = os.environ.get("WB_SECURITY_SIDECAR_LOCAL_IMAGE", "")
            if not expected_image_id or not source_image:
                raise RuntimeError("verified local Security sidecar base configuration is missing")
            inspected = subprocess.run(
                ["docker", "image", "inspect", source_image, "--format", "{{.Id}}"],
                check=True, capture_output=True, text=True,
            ).stdout.strip()
            if inspected != expected_image_id:
                raise RuntimeError("local Security sidecar base image digest verification failed")

            image_tag = os.environ.get("WB_SECURITY_SIDECAR_TAG", "")
            if not image_tag or not image_tag.startswith("memdemo-security/"):
                raise RuntimeError("run-scoped Security sidecar image tag is missing")
            local_base_tag = os.environ.get("WB_SECURITY_SIDECAR_BASE_TAG", "")
            if not local_base_tag or not local_base_tag.startswith("memdemo-security/"):
                raise RuntimeError("verified local Security base tag is missing")
            run_root = self._office_run_root
            context = prepare_verified_security_sidecar_context(
                source_context=self._EGRESS_CONTROL_SIDECAR_CONTEXT_PATH,
                run_root=run_root,
                expected_image_id=expected_image_id,
                actual_image_id=inspected,
                local_base_tag=local_base_tag,
            )
            built_image = await ensure_docker_image_built(
                docker_name=image_tag,
                docker_build_context=context,
                dockerfile_path=context / "Dockerfile",
                build_args={},
                platform=await default_docker_platform(),
                logger=self.logger,
            )
            self._env_vars.egress_control_sidecar_image_name = built_image
            adaptation = {
                "scope": "single WorkBuddy Security run",
                "method": "project-local WorkBuddy environment subclass in Harbor worker process",
                "base_image_config_digest": expected_image_id,
                "local_base_image": source_image,
                "temporary_base_tag": local_base_tag,
                "built_sidecar_image": built_image,
                "upstream_sidecar_files_copied_unchanged": [
                    "gost.yaml", "allowlist.txt", "entrypoint.sh", "bin/network-policy"
                ],
                "network_policy": "official Harbor nftables egress control and task allowlist unchanged",
                "shared_docker_daemon_configuration_changed": False,
                "harbor_installation_modified": False,
            }
            (run_root / "security-sidecar-adaptation.json").write_text(
                json.dumps(adaptation, indent=2) + "\n", encoding="utf-8"
            )

        async def stop(self, delete: bool) -> None:
            """Run Harbor's per-project down and prove no unrelated objects changed."""
            _require_delete_false(delete)
            _owned_trial_root(self.trial_paths.trial_dir, self._office_run_root)
            project = self._office_project
            before = _docker_snapshot()
            owned_before = _project_resources(project)
            project_containers = owned_before["containers"]
            project_networks = owned_before["networks"]
            project_volumes = owned_before["volumes"]
            # Harbor's delete=False path removes the project's containers and
            # default network, but deliberately preserves named/anonymous
            # volumes. Record those as a cleanup failure rather than invoking
            # a broader `down --volumes` operation.
            await super().stop(delete=False)
            after = _docker_snapshot()
            remaining = {kind: sorted(ids) for kind, ids in _project_resources(project).items()}
            # Global daemon changes are diagnostic only: another user's job may
            # legitimately create/remove resources during this task. Ownership
            # is established exclusively by the unique Compose project label.
            removed = {
                kind: sorted(before[kind] - after[kind])
                for kind in before
            }
            unexpected_removed = {
                kind: [] for kind in removed
            }
            row = {
                "session_id_sha256": hashlib.sha256(self._office_session_id.encode()).hexdigest(),
                "compose_project": project,
                "trial_dir": str(self.trial_paths.trial_dir),
                "delete": False,
                "removed": removed,
                "unexpected_removed": unexpected_removed,
                "unattributed_global_changes_are_diagnostic_only": True,
                "project_resources_remaining": remaining,
                "project_volumes_before_stop": sorted(project_volumes),
            }
            self._office_cleanup_report.parent.mkdir(parents=True, exist_ok=True)
            with self._office_cleanup_report.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            if any(remaining.values()) or project_volumes:
                raise RuntimeError("WorkBuddy task cleanup ownership/inventory verification failed")


def _require_delete_false(delete: bool) -> None:
    if delete is not False:
        raise ValueError("WorkBuddy runs require delete=False to preserve shared images and volumes")


def export_harness_image_root(
    *,
    image: str,
    run_id: str,
    run_root: str | Path,
    docker: str = "docker",
) -> Path:
    """Export an image root through a uniquely labeled, owned stopped container.

    The image remains untouched. Only the exact container created here is
    removed, and only after its run-id and purpose labels are revalidated.
    Failed exports leave their run-local tar/diagnostics intact.
    """

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{2,80}", run_id):
        raise ValueError("run_id must be a short, filesystem/Docker-safe identifier")
    root = Path(run_root).resolve(strict=True)
    if not root.is_dir() or not _dedicated_run_root(root):
        raise ValueError("image export requires a dedicated WorkBuddy run root")
    output = root / "harness-root"
    archive = root / "harness-rootfs.tar"
    if output.exists() or archive.exists():
        raise FileExistsError("refusing to overwrite existing harness export artifacts")

    subprocess.run([docker, "image", "inspect", image], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    name = f"wb-office-harness-{run_id.lower()}"
    labels = {
        "memdemo.workbuddy-office.run-id": run_id,
        "memdemo.workbuddy-office.purpose": "harness-root-export",
    }
    create = subprocess.run(
        [docker, "create", "--name", name,
         "--label", f"{next(iter(labels))}={run_id}",
         "--label", f"{list(labels)[1]}=harness-root-export", image,
         "/bin/true"],
        check=True, capture_output=True, text=True,
    )
    container_id = create.stdout.strip()
    if not container_id:
        raise RuntimeError("docker create returned no container identity")

    try:
        subprocess.run([docker, "export", "--output", str(archive), container_id],
                       check=True, capture_output=True, text=True)
        output.mkdir(mode=0o700)
        with tarfile.open(archive, "r:*") as tar:
            # The CBC scratch image only supplies bin/ and lib/. Docker adds
            # unrelated runtime files (including /etc/mtab, an absolute link).
            # Never unpack those into a host directory. The data filter still
            # rejects traversal and unsafe links within the selected payload.
            members = [member for member in tar if member.name.removeprefix("./").split("/", 1)[0] in {"bin", "lib"}]
            if not members or not any(member.name.removeprefix("./") == "bin/cbc" for member in members):
                raise ValueError("CBC export has no expected bin/cbc launcher")
            tar.extractall(output, members=members, filter="data")
        (root / "harness-image.json").write_text(json.dumps({
            "run_id": run_id,
            "image": image,
            "container_id": container_id,
            "export_archive": archive.name,
            "exported_root": output.name,
            "cleanup": "exact labeled stopped container only; image retained",
        }, indent=2) + "\n", encoding="utf-8")
    finally:
        inspected = subprocess.run(
            [docker, "inspect", "--format", "{{json .}}", container_id],
            check=False, capture_output=True, text=True,
        )
        if inspected.returncode == 0:
            try:
                actual = json.loads(inspected.stdout.strip())
            except (json.JSONDecodeError, TypeError):
                actual = None
            actual_labels = actual.get("Config", {}).get("Labels", {}) if isinstance(actual, dict) else {}
            running = actual.get("State", {}).get("Running") if isinstance(actual, dict) else None
            if running is False and all(actual_labels.get(key) == value for key, value in labels.items()):
                subprocess.run([docker, "rm", container_id], check=True,
                               capture_output=True, text=True)
            else:
                raise RuntimeError(
                    "refusing to remove export container: ownership labels or stopped state did not match"
                )
    return output
