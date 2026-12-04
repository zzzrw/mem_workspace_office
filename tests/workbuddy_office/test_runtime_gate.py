import pytest

from mem_demo.benchmarks.workbuddy_office.runtime_gate import (
    OFFICE_ENVIRONMENT,
    validate_office_runtime,
)
from .test_adapter import make_dataset, make_task


def make_gate_inputs(tmp_path):
    repo = tmp_path
    dataset = repo / "upstream/workbuddy-bench/datasets/wb-bench-office-v1.0"
    dataset.parent.mkdir(parents=True)
    dataset = make_dataset(dataset.parent)
    # Construct a 50-task fixture with matching category statistics.
    for i in range(2, 51):
        make_task(dataset, task_id=f"office-{i:03d}")
    (dataset / "dataset.toml").write_text(
        '[dataset]\nid = "wb-bench-office-v1.0"\n'
        '[stats.categories]\n"doc-ops" = 50\n'
        '"automation-workdir" = 0\n"data-file-ops" = 0\n'
    )
    run = repo / "runs/workbuddy-office-test"
    (run / "harness-root/bin").mkdir(parents=True)
    (run / "harness-root/bin/cbc").write_text("cbc")
    names = sorted(p.name for p in (dataset / "tasks").iterdir())
    manifest = {
        "dataset": str(dataset / "tasks"), "selected_tasks": names,
        "task_selection": {"mode": "name"}, "harness_name": "cbc-agent",
        "harness_backend": "local", "model_connection": "direct",
        "record_full_io": False, "backend_model_name": "office-strict",
    }
    image = "workbuddy-office/cbc:test"
    runtime = {
        "n_attempts": 1, "n_concurrent_trials": 1, "jobs_dir": str(run / "results"),
        "datasets": [{"path": str(dataset / "tasks")}],
        "environment": {
            "type": "docker", "import_path": OFFICE_ENVIRONMENT,
            "delete": False,
            "mounts": [{"type": "image", "source": image,
                        "target": "/opt/codebuddy-code", "read_only": True}],
        },
    }
    return repo, dataset, run, image, manifest, runtime


def check(inputs, selected_task=None):
    repo, dataset, run, image, manifest, runtime = inputs
    return validate_office_runtime(
        repo_root=repo, canonical_dataset=dataset, run_root=run,
        manifest=manifest, runtime=runtime, expected_image=image,
        selected_task=selected_task,
    )


def test_office_gate_accepts_explicit_50_and_one_task(tmp_path):
    inputs = make_gate_inputs(tmp_path)
    assert check(inputs)["task_count"] == 50
    inputs[4]["selected_tasks"] = ["office-001"]
    assert check(inputs, "office-001")["task_count"] == 1


@pytest.mark.parametrize("mutation", [
    lambda m, r: m.update(selected_tasks=[]),
    lambda m, r: m.update(selected_tasks=["web-001"]),
    lambda m, r: m.update(harness_name="unknown"),
    lambda m, r: r.update(n_concurrent_trials=8),
    lambda m, r: r.update(n_attempts=3),
    lambda m, r: r.update(jobs_dir="/tmp/unrelated"),
    lambda m, r: r["environment"].update(delete=True),
    lambda m, r: r["environment"].update(import_path="workbuddy_bench.runner.docker_environment:WorkBuddyDockerEnvironment"),
    lambda m, r: r["environment"]["mounts"].append({"type": "bind", "source": "/tmp", "target": "/host"}),
])
def test_office_gate_rejects_scope_and_cleanup_violations(tmp_path, mutation):
    inputs = make_gate_inputs(tmp_path)
    mutation(inputs[4], inputs[5])
    with pytest.raises(ValueError):
        check(inputs)
