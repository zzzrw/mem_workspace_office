import pytest

from mem_demo.benchmarks.workbuddy_office import environment


def test_default_office_python_is_project_local(monkeypatch):
    monkeypatch.delenv("WB_OFFICE_PYTHON", raising=False)
    assert environment.office_python() == environment.REPO_ROOT / ".venv-office" / "bin" / "python"


def test_explicit_office_python_is_respected(monkeypatch, tmp_path):
    selected = tmp_path / "legacy" / "bin" / "python"
    monkeypatch.setenv("WB_OFFICE_PYTHON", str(selected))
    assert environment.office_python() == selected


def test_missing_office_environment_has_actionable_error(monkeypatch, tmp_path):
    missing = tmp_path / "missing-python"
    monkeypatch.setenv("WB_OFFICE_PYTHON", str(missing))
    with pytest.raises(RuntimeError, match="bootstrap_env.py"):
        environment.require_office_environment()


def test_missing_modules_are_reported(monkeypatch):
    original_import = __import__

    def import_without_yaml(name, *args, **kwargs):
        if name == "yaml":
            raise ImportError("test missing yaml")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", import_without_yaml)
    assert "yaml" in environment.missing_modules()
