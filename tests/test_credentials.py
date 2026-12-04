import json
import os
import subprocess
from pathlib import Path

import pytest

from mem_demo.cli import _redact, build_clients, build_environment
from mem_demo.config import ApiConfig, DemoConfig
from mem_demo.credentials import load_credentials, resolve_credential
from mem_demo.preflight import check_config
from mem_demo.runner import RunConfig
from test_api_workflow import service
from test_provider_clients import response_message


def test_missing_file_and_blank_values_are_not_credentials(tmp_path):
    path = tmp_path / "local.json"
    assert load_credentials(path) == {}
    (tmp_path / "credentials.local.json").write_text('{"KEY":"", "OTHER":"  "}')
    assert load_credentials(path) == {}


@pytest.mark.parametrize("raw", [
    '{"KEY": "very-private",', '["very-private"]',
    '{"KEY": "very-private", "KEY": "other"}',
    '{"KEY": 123}', '{"bad-key": "very-private"}',
    '{"KEY": "very-private\\nInjected"}',
])
def test_bad_file_error_never_quotes_contents(tmp_path, raw):
    (tmp_path / "credentials.local.json").write_text(raw)
    with pytest.raises(ValueError) as exc:
        load_credentials(tmp_path / "local.json")
    assert "very-private" not in str(exc.value)
    assert exc.value.__suppress_context__


def test_config_directory_resolution_and_no_environment_mutation(tmp_path, monkeypatch):
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "credentials.local.json").write_text('{"LOCAL_TEST_KEY":"very-private"}')
    monkeypatch.delenv("LOCAL_TEST_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    assert load_credentials("configs/local.json") == {"LOCAL_TEST_KEY": "very-private"}
    assert "LOCAL_TEST_KEY" not in os.environ
    monkeypatch.setenv("LOCAL_TEST_KEY", "env-private")
    assert resolve_credential("LOCAL_TEST_KEY", {"LOCAL_TEST_KEY": "file-private"}) == "env-private"


def test_file_credential_reaches_http_and_redaction_without_environment(monkeypatch):
    monkeypatch.delenv("FILE_ACTOR_KEY", raising=False)
    credentials = {"FILE_ACTOR_KEY": "file-private"}
    with service(lambda *_: (200, response_message({"kind": "finish", "answer": "done"}))) as (url, records):
        config = DemoConfig(benchmark="fake", task_ids=["fake-smoke"], run=RunConfig(method="full"),
                            actor=ApiConfig(url, "test", "FILE_ACTOR_KEY", api_format="responses"))
        assert check_config(config, build_environment, credentials)["run_ready"]
        actor, _, _, _, secrets = build_clients(config, credentials)
        from mem_demo.protocol import TaskSpec, ObservationFrame
        actor.decide(TaskSpec("fake", "1", "t", "task"), ObservationFrame([], []), {}, [])
        assert records[0][1] == "Bearer file-private"
        assert _redact("error contains file-private", secrets) == "error contains [REDACTED]"
        assert "FILE_ACTOR_KEY" not in os.environ


def test_git_ignores_and_does_not_track_local_credential_files():
    root = Path(__file__).parents[1]
    paths = ["configs/credentials.local.json", "configs/local.json"]
    ignored = subprocess.run(["git", "check-ignore", *paths], cwd=root, capture_output=True, text=True)
    assert ignored.returncode == 0
    assert ignored.stdout.splitlines() == paths
    tracked = subprocess.run(["git", "ls-files", "--", *paths], cwd=root, capture_output=True, text=True)
    assert tracked.returncode == 0 and not tracked.stdout
