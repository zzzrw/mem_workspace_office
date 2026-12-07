import subprocess

import yaml

from mem_demo.benchmarks.workbuddy_office.delivery_report_check import (
    BUCKETS,
    CONTAINER_FILE,
    check_report,
    check_trial_report,
)


def _report(*paths):
    return yaml.safe_dump({
        "readonly_confirmation": {},
        "evidence_sources_used": {},
        "summary_counts": {bucket: len(paths) if bucket == "matching" else 0 for bucket in BUCKETS},
        "findings": {bucket: [
            {"path": path, "evidence_basis": "manifest and package listing", "note": "Hashes agree."}
            for path in paths
        ] if bucket == "matching" else [] for bucket in BUCKETS},
        "recommendation": {"status": "ready_to_attach", "rationale": "Hashes agree.",
                           "no_repack_performed": True},
        "assumptions": [],
        "open_questions": [],
        "ordering_policy": {},
    }, sort_keys=False).encode()


def test_ordered_report_gets_conditional_handoff_feedback():
    status, feedback = check_report(_report("a.txt", "z.txt"))
    assert status == "passed"
    assert "remaining task requirements" in feedback


def test_sorting_error_points_to_rows():
    status, feedback = check_report(_report("z.txt", "a.txt"))
    assert status == "needs_fix"
    assert "findings.matching rows 1 and 2" in feedback


def test_incomplete_report_does_not_get_handoff_feedback():
    assert check_report(_report()) == ("unavailable", "")
    assert check_report(b"report_status: scaffold_to_replace\n") == ("unavailable", "")
    assert check_report(b"broken: [\n")[0] == "needs_fix"
    assert check_report(_report("a.txt").replace(b"matching: 1", b"matching: 0"))[0] == "needs_fix"


def test_trial_checks_a_fresh_report_and_tolerates_read_failure(tmp_path, monkeypatch):
    container = "a" * 64
    (tmp_path / CONTAINER_FILE).write_text(container + "\n")
    contents = iter((_report("a.txt", "z.txt"), _report("z.txt", "a.txt"), None))

    def run(args, **kwargs):
        assert args[:3] == ["docker", "exec", container]
        assert kwargs["timeout"] == 5
        content = next(contents)
        if content is None:
            raise subprocess.TimeoutExpired(args, 5)
        return subprocess.CompletedProcess(args, 0, stdout=content)

    monkeypatch.setattr(subprocess, "run", run)
    assert check_trial_report(tmp_path)[0] == "passed"
    assert check_trial_report(tmp_path)[0] == "needs_fix"
    assert check_trial_report(tmp_path) == ("unavailable", "")
