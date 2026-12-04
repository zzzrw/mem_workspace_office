import json

from mem_demo.benchmarks.workbuddy_office.docker_compat import _dedicated_run_root
from scripts.workbuddy_office import run_single_strict


def test_office_ablation_trial_root_requires_frozen_parent(tmp_path):
    experiment = tmp_path / "workbuddy-office-ablation-20261201T000000Z-abcd1234"
    trial = experiment / "trials/0000-A-office-task-1"
    trial.mkdir(parents=True)
    assert not _dedicated_run_root(trial)
    (experiment / "selection.json").write_text("{}")
    (experiment / "source-hashes.json").write_text("{}")
    assert _dedicated_run_root(trial)
    assert not _dedicated_run_root(tmp_path / "other" / "trials/0000-A-office-task-1")
    assert not _dedicated_run_root(experiment / "trials/0000-A-sec-task-1")


def test_cleanup_ignores_other_trials_global_docker_churn(tmp_path, monkeypatch):
    project = "owned-project"
    row = {"compose_project": project, "unexpected_removed": {
               "containers": [], "networks": [], "volumes": [], "images": []},
           "project_resources_remaining": {"containers": [], "networks": [], "volumes": []},
           "project_volumes_before_stop": []}
    (tmp_path / "docker-lifecycle.jsonl").write_text(json.dumps(row) + "\n")
    before = {"containers": {"other-old"}, "networks": {"old-network"},
              "volumes": set(), "images": set()}
    after = {"containers": {"other-new"}, "networks": {"new-network"},
             "volumes": set(), "images": set()}
    monkeypatch.setattr(run_single_strict, "_docker_snapshot", lambda: after)
    monkeypatch.setattr(run_single_strict, "_project_resources", lambda _project: {
        "containers": set(), "networks": set(), "volumes": set()})
    result = run_single_strict._confirm_cleanup(tmp_path, before)
    assert result["cleanup_passed"] is True
    assert result["removed"]["containers"] == ["other-old"]
    assert result["new"]["containers"] == ["other-new"]
