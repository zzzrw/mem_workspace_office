import json

import pytest

from mem_demo.benchmarks.workbuddy_office.ablation_config import load_workbuddy_config
from scripts.workbuddy_office.run_ablation import CONFIG, OFFICE_CONFIG, formal_trial_workers


def test_workbuddy_scope_is_separate_and_complete():
    config = load_workbuddy_config(CONFIG)
    assert sum(config["suite_counts"].values()) == 260
    assert config["max_concurrent_trials"] == 4
    assert config["fixed_step"]["k"] == 5
    office = json.loads(OFFICE_CONFIG.read_text())
    assert office["jev_retry"] == {"max_attempts": 3, "initial_backoff_seconds": 0.25}


def test_office_only_config_uses_the_same_frozen_contract():
    config = load_workbuddy_config(OFFICE_CONFIG)
    assert config["experiment_id"] == "workbuddy-office-ablation-v1"
    assert config["suite_counts"] == {"office": 50}
    assert config["max_concurrent_trials"] == 4


def test_ready_status_preserves_the_same_contract(tmp_path):
    config = load_workbuddy_config(CONFIG)
    config["status"] = "ready"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert load_workbuddy_config(path)["status"] == "ready"
    config["max_concurrent_trials"] = 5
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="pinned scope"):
        load_workbuddy_config(path)


def test_jev_retry_policy_must_be_explicit_and_frozen(tmp_path):
    config = load_workbuddy_config(CONFIG)
    config["jev_retry"] = {"max_attempts": 4, "initial_backoff_seconds": 0.25}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="JEV retry policy"):
        load_workbuddy_config(path)


def test_provider_route_drift_is_rejected(tmp_path):
    config = load_workbuddy_config(CONFIG)
    config["providers"]["memory_base_url"] = "https://other.example"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="provider routes"):
        load_workbuddy_config(path)


def test_formal_scheduler_uses_only_global_four_trial_limit():
    assert formal_trial_workers({"max_concurrent_trials": 4}) == 4
    with pytest.raises(RuntimeError, match="exactly four"):
        formal_trial_workers({"max_concurrent_trials": 1})
