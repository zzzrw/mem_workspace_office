import json

import yaml

from scripts.workbuddy_office.run_single_strict import _prepare_config
from workbuddy_bench.runner.resolve_manifest import resolve_manifest


def test_private_cbc_preset_disables_compaction_without_changing_tools(tmp_path):
    job, model = _prepare_config(tmp_path, 12345, "example/cbc:fixed", "analyst-forecast-extract-L3-018")
    assert job.is_file() and model.is_file()
    version = yaml.safe_load((tmp_path / "configs/harnesses/codebuddy-code/versions/2.109.3.yaml").read_text())
    preset = json.loads((tmp_path / "configs/harnesses/codebuddy-code/presets/settings/office-no-compact.json").read_text())
    assert version["harness"]["settings_file"].endswith("office-no-compact.json")
    assert preset["autoCompactEnabled"] is False
    assert preset["permissions"]["deny"]
    manifest = resolve_manifest(
        job_config_path=job, model_config_path=model,
        instance_id="office-config-test", harness_backend="local", stage=False,
    )
    effective = manifest["harness_runtime_config"]["settings_json"]
    assert effective["autoCompactEnabled"] is False
    assert effective["permissions"]["deny"] == preset["permissions"]["deny"]
