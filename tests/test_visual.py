import base64
import copy
import json

import pytest

from mem_demo.visual import ArtifactStore, VisualInputPolicy, VisualProjector
from mem_demo.api_records import redact


PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aX1sAAAAASUVORK5CYII=")


def artifact(tmp_path, name="one"):
    store = ArtifactStore(tmp_path)
    item = store.save_screenshot(PNG, relative_path=f"screens/{name}.png", artifact_id=name,
                                 task_id="task", step=1)
    return store, item


def test_artifact_integrity_and_index(tmp_path):
    store, item = artifact(tmp_path)
    assert item["width"] == item["height"] == 1
    assert json.loads((tmp_path / "artifact-index.json").read_text())[0] == item
    bad = dict(item, sha256="0" * 64)
    with pytest.raises(ValueError, match="mismatch"):
        store.register(bad)
    for path in ("../escape.png", "/etc/passwd", "https://user:pass@host/image"):
        with pytest.raises(ValueError):
            store.validate(dict(item, relative_path=path))
    second = store.save_screenshot(PNG, relative_path="screens/two.png", artifact_id="two",
                                   task_id="task", step=2)
    assert second["same_as_artifact_id"] == "one"
    assert store.register(second) == second


def test_actor_current_image_pure_sizing_and_redacted_record(tmp_path):
    store, item = artifact(tmp_path)
    projector = VisualProjector(store, VisualInputPolicy(mode="current_only", supports_vision=True), role="actor")
    messages = [{"role": "user", "content": "state"}]
    original = copy.deepcopy(messages)
    projected = projector.project(messages, [item], api_format="chat_completions")
    assert messages == original
    assert projector.sent_count == 0
    assert not (tmp_path / "visual-delivery.jsonl").exists()
    assert projected[0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "base64" not in json.dumps(redact(projected, []))
    projector.project(messages, [item], api_format="chat_completions", deliver=True)
    entry = json.loads((tmp_path / "visual-delivery.jsonl").read_text())
    assert entry["image_count"] == 1 and entry["status"] == "prepared_for_request"


def test_explicit_downgrade_and_selected_memory_dedup(tmp_path):
    store, item = artifact(tmp_path)
    messages = [{"role": "user", "content": "state"}]
    p = VisualProjector(store, VisualInputPolicy(mode="selected_images"), role="compress_h")
    assert p.project(messages, [item], api_format="chat_completions", deliver=True) == messages
    assert "requested_but_downgraded" in (tmp_path / "visual-delivery.jsonl").read_text()
    p = VisualProjector(store, VisualInputPolicy(mode="selected_images", supports_vision=True), role="compress_h")
    evidence = [{"artifact_id": "one", "retain_for_memory": True,
                 "include_image_in_memory": True, "semantic_role": "form-after-submit"}]
    assert isinstance(p.project(messages, [item], evidence=evidence,
                                api_format="chat_completions", deliver=True)[0]["content"], list)
    assert p.project(messages, [item], evidence=evidence, api_format="chat_completions") == messages


def test_responses_format_and_symlink_escape(tmp_path):
    store, item = artifact(tmp_path)
    p = VisualProjector(store, VisualInputPolicy(mode="current_only", supports_vision=True,
                        vision_format="responses_input_image"), role="actor")
    result = p.project([{"role": "user", "content": "state"}], [item], api_format="responses")
    assert result[0]["content"][1]["type"] == "input_image"
    (tmp_path / "escape").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError):
        store.save_screenshot(PNG, relative_path="escape/bad.png", artifact_id="bad", task_id="task", step=2)


def test_runner_smoke_preserves_artifacts_in_events_and_transitions(tmp_path):
    from mem_demo.clients import FakeActor, FakeMemory
    from mem_demo.environments.fake import FakeEnvironment
    from mem_demo.runner import RunConfig, run_episode
    from mem_demo.trace import CaseTrace
    store, item = artifact(tmp_path)

    class VisualEnvironment(FakeEnvironment):
        def _observation(self):
            from dataclasses import replace
            return replace(super()._observation(), attachments=[item])

    trace = CaseTrace(tmp_path / "trace.jsonl")
    try:
        result = run_episode(VisualEnvironment(), FakeActor(), FakeMemory(), None,
            task_id="task", config=RunConfig(method="full"), trace=trace, artifact_store=store)
    finally:
        trace.close()
    assert result.evaluation.success
    text = (tmp_path / "trace.jsonl").read_text()
    assert "attachments" in text and "result_attachments" in text
    assert "base64" not in text
