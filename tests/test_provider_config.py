import json
from dataclasses import replace
from pathlib import Path

import pytest

from mem_demo.cli import build_clients, build_environment, main
from mem_demo.clients import CloudflareClef, JsonHttpClient
from mem_demo.config import ApiConfig, DemoConfig, load_config
from mem_demo.preflight import check_config
from test_api_workflow import service
from test_provider_clients import response_message

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("kwargs", [
    {"api_format": "unknown"}, {"api_path": "https://elsewhere/a"},
    {"api_path": "//elsewhere/a"}, {"api_path": "../a"}, {"api_path": "a?key=value"},
    {"api_path": "a/%2e%2e/b"}, {"allow_insecure_http": "true"},
    {"api_format": "cloudflare_clef"},
])
def test_bad_provider_config_rejected(kwargs):
    with pytest.raises(ValueError):
        ApiConfig("https://example.org", "clef", "KEY", **kwargs)


def test_http_requires_explicit_boolean_opt_in():
    with pytest.raises(ValueError):
        ApiConfig("http://example.org", "model", "KEY")
    api = ApiConfig("http://example.org", "model", "KEY", allow_insecure_http=True)
    JsonHttpClient(api.base_url, api_key_env=api.api_key_env, allow_insecure_http=api.allow_insecure_http)
    with pytest.raises(ValueError):
        JsonHttpClient("https://user:secret@example.org", api_key_env="KEY", allow_insecure_http=True)


@pytest.mark.parametrize("role,fmt", [("actor", "cloudflare_clef"), ("memory", "typesafe"), ("jev", "responses")])
def test_role_format_mismatch_rejected(role, fmt):
    api = ApiConfig("https://example.org", "clef", "KEY", api_format=fmt, api_path="clef")
    with pytest.raises(ValueError, match="incompatible"):
        DemoConfig(benchmark="fake", **{role: api})


def test_strict_mode_is_actor_only_and_requires_official_beta():
    good = ApiConfig("https://api.deepseek.com/beta", "deepseek-chat", "KEY",
                     api_format="deepseek_strict_tools", max_output_tokens=8192)
    assert DemoConfig(benchmark="fake", actor=good).actor.max_output_tokens == 8192
    with pytest.raises(ValueError, match="incompatible"):
        DemoConfig(benchmark="fake", memory=good)
    for base in ("https://api.deepseek.com", "http://api.deepseek.com/beta", "https://api.other.test/beta"):
        with pytest.raises(ValueError, match="deepseek_strict_tools"):
            ApiConfig(base, "deepseek-chat", "KEY", api_format="deepseek_strict_tools",
                      allow_insecure_http=True)
    with pytest.raises(ValueError, match="deepseek_strict_tools"):
        ApiConfig("https://api.deepseek.com/beta", "deepseek-chat", "KEY",
                  api_format="deepseek_strict_tools", api_path="v1/chat/completions")


def test_provider_strict_json_schema_is_supported_for_memory_only():
    memory = ApiConfig("https://memory.example.test", "memory-model", "MEMORY_KEY",
                       api_format="strict_json_schema", max_retries=0)
    assert DemoConfig(benchmark="fake", memory=memory).memory.api_format == "strict_json_schema"
    with pytest.raises(ValueError, match="incompatible"):
        DemoConfig(benchmark="fake", actor=memory)


def test_provider_factory_and_static_http_warning(monkeypatch):
    cfg = load_config(ROOT / "configs/workbench-clef.example.json")
    monkeypatch.setenv("AINET_API_KEY", "local-dummy")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "local-dummy-cf")
    cfg = replace(cfg, benchmark_root=str(ROOT / "upstream/WorkBench"))
    report = check_config(cfg, build_environment)
    assert report["run_ready"] and report["api_requests_made"] == 0
    assert report["warnings"] == ["cleartext_http_credentials_and_payload:actor", "cleartext_http_credentials_and_payload:memory"]
    actor, memory, judge, http, _ = build_clients(cfg)
    assert actor.api_format == memory.api_format == "responses"
    assert isinstance(judge, CloudflareClef)
    assert all(client.usage.calls == 0 for client in http.values())


@pytest.mark.parametrize("credential_source", ["environment", "file"])
def test_responses_and_clef_cli_workbench_workflow(monkeypatch, tmp_path, credential_source):
    monkeypatch.setenv("AINET_API_KEY", "dummy-local-only")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "dummy-local-cf")
    if credential_source == "file":
        monkeypatch.delenv("AINET_API_KEY", raising=False)
        monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
        (tmp_path / "credentials.local.json").write_text(json.dumps({
            "AINET_API_KEY": "dummy-local-only", "CLOUDFLARE_API_TOKEN": "dummy-local-cf"}))
    cfg = json.loads((ROOT / "configs/workbench-clef.example.json").read_text())
    calls = {"actor": 0, "memory": 0, "trigger": 0, "score": 0}
    def respond(path, data):
        if "questions" in data:
            assert path == "/client/v4/accounts/test/ai/run/@cf/cloudflare/clef"
            assert data["model"] == "clef"
            trigger = "should_compress" in data["questions"]
            key = "trigger" if trigger else "score"
            calls[key] += 1
            prob = [.1, .9][calls[key]-1] if trigger else .9
            return 200, {"success": True, "errors": [], "messages": [], "result": {
                "model": "clef", "answers": {k: {"type": "noul", "noul": prob} for k in data["questions"]},
                "usage": {"input_tokens": 13, "output_tokens": 0}}}
        assert path == "/v1/responses" and data["model"] == "deepseek-flash"
        body = json.loads(data["input"][1]["content"])
        assert "official_correct" not in json.dumps(body)
        if "events" in body:
            calls["memory"] += 1
            content = {"h": "Tool results confirm the email was deleted.", "g": "The requested last email from Nadia has been deleted.",
                       "evidence_ids": [body["events"][-1]["event_id"]]}
        else:
            calls["actor"] += 1
            if calls["actor"] == 1:
                content = {"kind": "tool_call", "name": "email.search_emails", "arguments": {"query": "nadia"}}
            elif calls["actor"] == 2:
                rows = json.loads(body["observation"]["messages"][0]["content"])
                target = max((row for row in rows if "nadia" in row["sender/recipient"].lower()), key=lambda row: row["sent_datetime"])
                content = {"kind": "tool_call", "name": "email.delete_email", "arguments": {"email_id": target["email_id"]}}
            else:
                assert body["memory"]["h"]
                content = {"kind": "finish", "answer": "Done"}
        return 200, response_message(content)
    with service(respond) as (url, records):
        cfg["benchmark_root"] = str(ROOT / "upstream/WorkBench")
        cfg["output_root"] = str(tmp_path / "runs")
        for role in ("actor", "memory", "jev"):
            cfg[role]["base_url"] = url
            cfg[role]["allow_insecure_http"] = False
        cfg["jev"]["api_path"] = "client/v4/accounts/test/ai/run/@cf/cloudflare/clef"
        path = tmp_path / "config.json"
        path.write_text(json.dumps(cfg))
        assert main(["check-config", "--config", str(path)]) == 0
        assert not records
        assert main(["run", "--config", str(path)], service_provenance="local_mock") == 0
    assert calls == {"actor": 3, "memory": 2, "trigger": 2, "score": 2}
    assert len(records) == 9
    run = next((tmp_path / "runs").iterdir())
    result = json.loads((run / "case-0000/private-result.json").read_text())
    assert result["evaluation"]["success"], result
    trace = [json.loads(line) for line in (run / "case-0000/events.jsonl").read_text().splitlines()]
    decisions = [x for x in trace if x["type"] == "compression_decision"]
    assert [x["reason"] for x in decisions] == ["jev_wait", "jev_yes", "episode_ended"]
    metadata = json.loads((run / "metadata.json").read_text())
    assert metadata["service_provenance"] == "local_mock"
    for artifact in [run / "config.json", run / "metadata.json", run / "summary.json",
                     run / "case-0000/events.jsonl", run / "case-0000/private-result.json"]:
        assert "dummy-local" not in artifact.read_text()
    summary = json.loads((run / "summary.json").read_text())
    assert summary["cases"][0]["metrics"]["official_correct"] is True
    assert summary["cases"][0]["metrics"]["official_harmful_side_effect"] is False
