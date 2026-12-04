"""Sequential CLI. Outputs are exclusive-created and secrets are never persisted."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .clients import CloudflareClef, CallBudget, FakeActor, FakeJev, FakeMemory, JsonHttpClient, OpenAICompatibleActor, OpenAICompatibleMemory, TypeSafeJev
from .config import load_config, required_api_roles
from .credentials import load_credentials, resolve_credential
from .environments.fake import FakeEnvironment
from .runner import run_episode
from .trace import CaseTrace
from .api_records import ApiCallRecorder
from .visual import ArtifactStore, VisualProjector


def build_environment(config):
    if config.benchmark == "fake":
        return FakeEnvironment()
    if config.benchmark == "enterpriseops_gym":
        from .benchmarks.enterpriseops_gym import EnterpriseOpsEnvironment, load_manifest
        return EnterpriseOpsEnvironment(load_manifest(config.tasks_path))
    if config.benchmark == "the_agent_company":
        from .benchmarks.agent_company import AgentCompanyEnvironment, load_manifest
        return AgentCompanyEnvironment(load_manifest(config.benchmark_root))
    from .benchmarks.workbench.adapter import WorkBenchEnvironment
    return WorkBenchEnvironment(config.benchmark_root, config.tasks_path, tool_selection=config.tool_selection)


def build_clients(config, credentials=None, *, budget=None):
    if config.clients == "fake":
        if config.benchmark != "fake":
            raise ValueError("fake clients are only supported with the fake environment")
        return FakeActor(), FakeMemory(), FakeJev(), {}, []
    required = required_api_roles(config)
    for role in required:
        api = getattr(config, role)
        if api is None or not resolve_credential(api.api_key_env, credentials):
            raise ValueError(f"configure {role} and its credential before running")
    budget = budget or CallBudget(config.max_api_calls)
    if not isinstance(budget, CallBudget):
        raise ValueError("budget must be a CallBudget")
    http = {role: JsonHttpClient(api.base_url, api_key_env=api.api_key_env, timeout_seconds=api.timeout_seconds,
                                max_retries=api.max_retries, budget=budget, allow_insecure_http=api.allow_insecure_http,
                                api_key=resolve_credential(api.api_key_env, credentials))
            for role in required for api in [getattr(config, role)]}
    actor = OpenAICompatibleActor(http["actor"], config.actor.model, max_output_tokens=config.actor.max_output_tokens,
                                  api_format="chat_completions" if config.actor.api_format == "auto" else config.actor.api_format,
                                  api_path=config.actor.api_path, response_parser=config.actor.response_parser)
    memory_format = "chat_completions" if config.memory.api_format == "auto" else config.memory.api_format
    memory = OpenAICompatibleMemory(http["memory"], config.memory.model, max_output_tokens=config.memory.max_output_tokens,
                                    h_max_chars=config.run.h_max_chars, g_max_chars=config.run.g_max_chars,
                                    api_format=memory_format,
                                    api_path=config.memory.api_path) if "memory" in http else FakeMemory()
    jev = None
    if "jev" in http:
        api = config.jev
        if api.api_format == "cloudflare_clef":
            jev = CloudflareClef(http["jev"], api.model, api_path=api.api_path)
        else:
            jev = TypeSafeJev(http["jev"], api.model, api_path=api.api_path or "v1/systemone")
    secrets = [resolve_credential(getattr(config, role).api_key_env, credentials) for role in required]
    return actor, memory, jev, http, secrets


def _redact(value, secrets):
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
        return value
    if isinstance(value, list):
        return [_redact(x, secrets) for x in value]
    if isinstance(value, dict):
        return {k: _redact(v, secrets) for k, v in value.items()}
    return value


class RedactedTrace(CaseTrace):
    def __init__(self, path, secrets, http=None):
        self.secrets = secrets
        self.http = http or {}
        super().__init__(path)

    def write(self, kind, **data):
        role = {'actor_input': 'actor', 'memory_input': 'memory',
                'compression_check_input': 'jev', 'jev_input': 'jev'}.get(kind)
        if role in self.http:
            context = {'step': data.get('step'), 'purpose': kind}
            if kind == 'memory_input':
                context['memory_call_role'] = data.get('role')
            elif kind in {'compression_check_input', 'jev_input'}:
                context['jev_operation'] = ('trigger' if kind == 'compression_check_input' else 'score_goal')
                context['jev_store_role'] = data.get('role') or (
                    'compress_g' if kind == 'jev_input' else None)
            self.http[role].record_context.update(context)
        super().write(kind, **_redact(data, self.secrets))


def _save(path, data, secrets):
    with path.open("x", encoding="utf-8") as f:
        json.dump(_redact(data, secrets), f, ensure_ascii=False, indent=2)


def _metadata(config, service_provenance="unverified"):
    packages = {}
    for name in ("mem-demo", "pandas", "numpy", "pytest"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    repo = Path(__file__).resolve().parents[2]
    def git(*args):
        p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    source_hashes = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted((repo / "src/mem_demo").rglob("*.py"))}
    data_hashes = {}
    if config.benchmark == "workbench":
        root = Path(config.benchmark_root)
        paths = [root / "data/processed" / name for name in (
            "calendar_events.csv", "emails.csv", "analytics_data.csv", "project_tasks.csv",
            "customer_relationship_manager_data.csv")]
        paths += [root / "data/raw/email_addresses.csv", root / config.tasks_path]
        data_hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return {"python": platform.python_version(), "packages": packages, "code_commit": git("rev-parse", "HEAD"),
            "code_dirty": git("status", "--porcelain"), "source_sha256": source_hashes,
            "data_sha256": data_hashes, "ground_truth_version": "v2" if config.benchmark == "workbench" else None,
            "mock_clients": config.clients == "fake", "service_provenance": service_provenance, "sequential": True}


def main(argv=None, *, service_provenance="unverified"):
    if service_provenance not in {"unverified", "local_mock"}:
        raise ValueError("unknown service provenance")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check-config", "list-tasks", "run"))
    parser.add_argument("--config", required=True, help="strict JSON config path")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    credentials = load_credentials(args.config) if config.clients == "api" and args.command != "list-tasks" else {}
    if args.command == "check-config":
        from .preflight import check_config
        report = check_config(config, build_environment, credentials)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["framework_ready"] else 1
    if args.command == "list-tasks":
        env = build_environment(config)
        try:
            print(json.dumps(env.list_tasks(), ensure_ascii=False, indent=2))
        finally:
            env.close()
        return 0
    if not config.task_ids:
        raise ValueError("task_ids must be an explicit nonempty list for run")
    actor, memory, jev, http, secrets = build_clients(config, credentials)
    env = build_environment(config)
    available = {x["task_id"] for x in env.list_tasks()}
    env.close()
    if not set(config.task_ids) <= available:
        raise ValueError("unknown configured task IDs; use list-tasks first")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = Path(config.output_root).resolve() / run_id
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    _save(output / "config.json", asdict(config), secrets)
    _save(output / "metadata.json", _metadata(config, service_provenance), secrets)
    results = []
    for index, task_id in enumerate(config.task_ids):
        case = output / f"case-{index:04d}"
        case.mkdir(mode=0o700)
        artifact_store = ArtifactStore(case)
        if config.clients != "fake":
            actor.visual_projector = VisualProjector(artifact_store, config.actor_visual_input, role="actor")
            memory.visual_projector = VisualProjector(artifact_store, config.memory_visual_input, role="compress_h")
        if config.record_api_calls and http:
            recorder = ApiCallRecorder(case / "api-calls", secrets)
            for role, client in http.items():
                client.recorder, client.record_role = recorder, role
                client.record_context = {'task_id': task_id, 'case': case.name}
        trace = RedactedTrace(case / "events.jsonl", secrets, http)
        try:
            result = run_episode(build_environment(config), actor, memory, jev, task_id=task_id,
                                 seed=config.seed, config=config.run, trace=trace, artifact_store=artifact_store)
        finally:
            trace.close()
        private = asdict(result)
        # Evaluation is intentionally not appended to the public model trace.
        _save(case / "private-result.json", private, secrets)
        results.append({"task_id": task_id, "success": result.evaluation.success, "stop_reason": result.stop_reason,
                        "error": result.error, "evaluation_error": result.evaluation.error,
                        "metrics": result.evaluation.metrics,
                        "compression": {"policy": config.run.compression_policy,
                                        "jev_checks": sum("threshold" in d for d in result.compression_decisions),
                                        "selected": sum(d["compress"] for d in result.compression_decisions),
                                        "jev_errors": sum(d["reason"] == "jev_error" for d in result.compression_decisions)}})
    _save(output / "summary.json", {"cases": results, "usage": {k: asdict(v.usage) for k, v in http.items()}}, secrets)
    print(json.dumps({"output": str(output), "cases": len(results), "mock_clients": config.clients == "fake"}))
    return 1 if any(r["error"] or r["evaluation_error"] for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
