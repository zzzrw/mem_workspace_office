import json

import pytest

from mem_demo.benchmarks.workbuddy_office.run_credentials import trial_environment


def test_trial_credential_resolution_keeps_environment_precedence(tmp_path):
    config = tmp_path / "configs"
    config.mkdir()
    (config / "credentials.local.json").write_text(json.dumps({
        "WB_OFFICE_MEMORY_API_KEY": "file-memory",
        "WB_OFFICE_JEV_API_KEY": "file-jev",
        "DEEPSEEK_API_KEY": "not-for-this-resolution",
    }))
    original = {"WB_OFFICE_MEMORY_API_KEY": "environment-memory"}
    resolved = trial_environment(tmp_path, original)
    assert resolved["WB_OFFICE_MEMORY_API_KEY"] == "environment-memory"
    assert resolved["WB_OFFICE_JEV_API_KEY"] == "file-jev"
    assert "DEEPSEEK_API_KEY" not in resolved
    assert original == {"WB_OFFICE_MEMORY_API_KEY": "environment-memory"}


def test_trial_credentials_use_documented_provider_keys_without_defaults(tmp_path):
    config = tmp_path / "configs"
    config.mkdir()
    (config / "credentials.local.json").write_text(json.dumps({
        "DEEPSEEK_API_KEY": "deepseek-key", "RIGHTCODES_API_KEY": "rightcodes-key",
    }))
    result = trial_environment(tmp_path, {})
    assert result == {"WB_OFFICE_MEMORY_API_KEY": "deepseek-key",
                      "WB_OFFICE_JEV_API_KEY": "rightcodes-key"}


def test_provider_routes_are_effective_and_reject_drift(tmp_path):
    providers = {"memory_base_url": "https://api.deepseek.com",
                 "memory_model": "deepseek-chat",
                 "jev_base_url": "https://api.site",
                 "jev_model": "jev-1.14.0",
                 "jev_api_format": "typesafe",
                 "jev_path": "v1/systemone"}
    result = trial_environment(tmp_path,
        {"WB_OFFICE_MEMORY_MODEL": "deepseek-chat"}, providers)
    assert result["WB_OFFICE_MEMORY_MODEL"] == "deepseek-chat"
    assert result["WB_OFFICE_MEMORY_BASE_URL"] == providers["memory_base_url"]
    assert result["WB_OFFICE_JEV_BASE_URL"] == providers["jev_base_url"]
    assert result["WB_OFFICE_JEV_MODEL"] == providers["jev_model"]
    assert result["WB_OFFICE_JEV_API_FORMAT"] == providers["jev_api_format"]
    assert result["WB_OFFICE_JEV_PATH"] == providers["jev_path"]
    with pytest.raises(ValueError, match="differs from frozen"):
        trial_environment(tmp_path, {"WB_OFFICE_MEMORY_MODEL": "explicit-model"}, providers)
