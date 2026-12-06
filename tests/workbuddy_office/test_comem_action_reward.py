import json

import pytest

from scripts.workbuddy_office.comem_grpo_reward import _load_official_scorer, score_official_action
from scripts.workbuddy_office.comem_office_action import _office_calls, score_office_action


@pytest.fixture(scope="module")
def scorer():
    try:
        return _load_official_scorer()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def message(*calls):
    return {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}} for name, args in calls]}


def score(scorer, reference, candidate):
    return score_office_action(scorer, reference, "tool_calls", candidate, "tool_calls")[0]


def test_bash_uses_upstream_shell_comparison_and_ignores_description(scorer):
    reference = message(("Bash", {"command": "ls reports", "description": "List reports"}))
    similar = message(("Bash", {"command": "ls summaries", "description": "Check the output"}))
    different = message(("Bash", {"command": "pwd", "description": "List reports"}))
    assert score(scorer, reference, similar) == pytest.approx(6.4)
    assert score(scorer, reference, different) == pytest.approx(4)
    assert score(scorer, reference, message(("Bash", {"command": "ls reports"}))) == 10


@pytest.mark.parametrize(("tool", "arguments", "expected"), [
    ("Bash", {"command": "pwd", "description": "Inspect", "run_in_background": False, "timeout": None},
     {"cmd": "pwd", "run_in_background": False}),
    ("Read", {"file_path": "./report", "offset": 0}, {"path": "./report", "offset": 0}),
    ("Write", {"file_path": "report", "content": "Report\n"}, {"path": "report", "file_text": "Report\n"}),
    ("Edit", {"file_path": "report", "old_string": "A", "new_string": "a", "replace_all": False},
     {"path": "report", "old_str": "A", "new_str": "a", "replace_all": False}),
    ("Glob", {"pattern": "*.csv", "path": "./reports"}, {"pattern": "*.csv", "path": "./reports"}),
    ("Grep", {"pattern": "^A$", "-i": False, "glob": "*.csv"}, {"pattern": "^A$", "-i": False, "glob": "*.csv"}),
])
def test_office_tool_fields(tool, arguments, expected):
    assert _office_calls(message((tool, arguments)), "tool_calls") == ("tool_calls", [(tool, expected)])


def test_stop_requires_normal_finish_and_no_tools(scorer):
    stop = {"content": "Delivered."}
    tool = message(("Read", {"file_path": "report"}))
    malformed = {"tool_calls": [{"function": {"name": "Read", "arguments": "{"}}]}
    assert score_office_action(scorer, stop, "stop", {"tool_calls": None}, "stop")[0] == 10
    assert score_official_action(stop, stop)[0] == 0
    for reply, reason in ((tool, "stop"), (tool, "tool_calls"), (stop, "length"),
                          (stop, "tool_calls"), (malformed, "tool_calls")):
        assert score_office_action(scorer, stop, "stop", reply, reason)[0] == 0


def test_parallel_order_and_missing_extra_or_duplicate_calls(scorer):
    a, b = ("Read", {"file_path": "a.xlsx"}), ("Read", {"file_path": "b.xlsx"})
    ordered = message(a, b)
    assert score(scorer, ordered, message(b, a)) == 10
    assert score_official_action(ordered, message(a))[0] == 10
    assert score(scorer, ordered, message(a)) == 5
    assert score(scorer, message(a), ordered) == 5
    assert score(scorer, message(a, a), message(a)) == 5
    assert score(scorer, ordered, message(a, a)) < 10


def test_parallel_alignment_uses_best_joint_match(scorer):
    reference = message(("Read", {"file_path": "reports/gross.csv"}),
                        ("Read", {"file_path": "reports/gross-margin-final.csv"}))
    candidate = message(("Read", {"file_path": "reports/gross-manual.csv"}),
                        ("Read", {"file_path": "reports/final.csv"}))
    reward, audit = score_office_action(scorer, reference, "tool_calls", candidate, "tool_calls")
    assert reward == pytest.approx(6.7082352941)
    assert [(pair["reference_index"], pair["candidate_index"]) for pair in audit["pairs"]] == [(0, 1), (1, 0)]


def test_write_batch_keeps_order(scorer):
    a, b = ("Write", {"file_path": "report", "content": "A"}), ("Write", {"file_path": "report", "content": "B"})
    ordered = message(a, b)
    assert score(scorer, ordered, ordered) == 10
    reward, audit = score_office_action(scorer, ordered, "tool_calls", message(b, a), "tool_calls")
    assert reward < 10
    assert audit["alignment"] == "ordered"
