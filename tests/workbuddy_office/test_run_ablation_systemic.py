import pytest

from scripts.workbuddy_office.run_ablation import systemic_failure


@pytest.mark.parametrize("error", [
    "RuntimeError: expected one scored Office trial, found 0",
    "RuntimeError: expected one score, found 0",
    "RuntimeError: expected one official Security trial reward, found 0",
    "RuntimeError: Security trial result and verifier reward disagree",
    "ValueError: unsupported generation API format",
    "RuntimeError: Memory provider must enforce strict JSON Schema",
    "RuntimeError: H/G strict Memory configuration is incomplete",
])
def test_official_score_chain_failure_stops_new_trials(error):
    assert systemic_failure({"validated": False, "cleanup_passed": None,
                             "scored": None, "score_owned": False,
                             "report_error": error, "error_type": None})


def test_ordinary_task_failure_does_not_stop_other_trials():
    assert not systemic_failure({"validated": False, "cleanup_passed": True,
                                 "scored": None, "score_owned": False,
                                 "report_error": "CalledProcessError: task failed",
                                 "error_type": None})
