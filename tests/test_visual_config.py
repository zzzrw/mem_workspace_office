import json

from mem_demo.config import load_config


def test_optional_visual_configuration_defaults_to_metadata_only(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"benchmark": "fake", "clients": "fake"}))
    config = load_config(path)
    assert config.actor_visual_input.mode == "metadata_only"
    path.write_text(json.dumps({"benchmark": "fake", "clients": "fake",
        "actor_visual_input": {"mode": "current_only", "supports_vision": True}}))
    assert load_config(path).actor_visual_input.supports_vision
