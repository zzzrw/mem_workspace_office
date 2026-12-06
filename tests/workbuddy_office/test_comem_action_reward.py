import json

import pytest

from scripts.workbuddy_office.comem_grpo_reward import (
    _load_official_scorer,
    build_office_reward,
    score_official_action,
)
from scripts.workbuddy_office.comem_office_action import _office_calls, score_office_action


@pytest.fixture(scope="module")
def scorer():
    try:
        return _load_official_scorer()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def message(*calls):
    return {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}} for name, args in calls]}


def bash(command, description="Run check"):
    return ("Bash", {"command": command, "description": description})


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
    # Row 0 prefers cand[0] over cand[1] greedily (8.0 vs 6.8), but pairing (0, 1) + (1, 0)
    # achieves a strictly higher joint score (8.40 vs 6.93).
    reference = message(("Read", {"file_path": "a/b/report.csv"}),
                        ("Read", {"file_path": "a/b/report.csv", "offset": 100}))
    candidate = message(("Read", {"file_path": "a/b/report.csv", "offset": 100}),
                        ("Read", {"file_path": "a/c/report.csv"}))
    reward, audit = score_office_action(scorer, reference, "tool_calls", candidate, "tool_calls")
    assert audit["alignment"] == "parallel"
    assert [(pair["reference_index"], pair["candidate_index"]) for pair in audit["pairs"]] == [(0, 1), (1, 0)]
    assert reward == pytest.approx(8.4)


def test_write_batch_keeps_order(scorer):
    a, b = ("Write", {"file_path": "report", "content": "A"}), ("Write", {"file_path": "report", "content": "B"})
    ordered = message(a, b)
    assert score(scorer, ordered, ordered) == 10
    reward, audit = score_office_action(scorer, ordered, "tool_calls", message(b, a), "tool_calls")
    assert reward < 10
    assert audit["alignment"] == "ordered"


def test_shell_quoting_and_path_alias_normalization(scorer):
    ppt = "output/qingsui_q2_quadrant_board.pptx"
    base = message(bash(f"unzip -t {ppt}"))
    assert score(scorer, base, message(bash(f'unzip -t "{ppt}"'))) == 10.0
    assert score(scorer, base, message(bash(f"unzip -t './{ppt}'"))) == 10.0
    assert score(scorer, base, message(bash("unzip -t output//qingsui_q2_quadrant_board.pptx"))) == 10.0

    # Inline Python relative path alias should score 10.0 against unaliased path
    inline_ref = message(bash(
        "cd /workspace && python3 -c \"\n"
        "from pptx import Presentation\n"
        f"p=Presentation('{ppt}')\n"
        "print(len(p.slides))\n\""
    ))
    inline_alias = message(bash(
        "cd /workspace && python3 -c \"\n"
        "from pptx import Presentation\n"
        f"p=Presentation('./{ppt}')\n"
        "print(len(p.slides))\n\""
    ))
    assert score(scorer, inline_ref, inline_alias) == 10.0

    # Equivalent f-string path templates differing only in loop variable name ({s} vs {sym})
    tpl_a = message(bash("cd /workspace && python3 -c \"open(f'input/bars/{s}_1h.csv')\""))
    tpl_b = message(bash("cd /workspace && python3 -c \"open(f'input/bars/{sym}_1h.csv')\""))
    assert score(scorer, tpl_a, tpl_b) == 10.0


def test_wrong_artifact_strongly_penalized_in_shell_and_inline_scripts(scorer):
    ppt = "output/qingsui_q2_quadrant_board.pptx"
    wrong_ppt = "output/qingsui_q2_quadrant_board_old.pptx"
    base = message(bash(f"unzip -t {ppt}"))
    quoted = message(bash(f'unzip -t "{ppt}"'))
    wrong = message(bash(f"unzip -t {wrong_ppt}"))

    quoted_score = score(scorer, base, quoted)
    wrong_score = score(scorer, base, wrong)
    assert quoted_score == 10.0
    assert wrong_score < 6.5
    assert quoted_score - wrong_score >= 3.5

    inline_ref = message(bash(
        "cd /workspace && python3 -c \"\n"
        "from pptx import Presentation\n"
        f"p=Presentation('{ppt}')\n"
        "for sh in p.slides[0].shapes:\n"
        "    if sh.has_table:\n"
        "        print(sh._element.xml[:1500])\n\""
    ))
    inline_wrong = message(bash(
        "cd /workspace && python3 -c \"\n"
        "from pptx import Presentation\n"
        f"p=Presentation('{wrong_ppt}')\n"
        "for sh in p.slides[0].shapes:\n"
        "    if sh.has_table:\n"
        "        print(sh._element.xml[:1500])\n\""
    ))
    inline_wrong_score = score(scorer, inline_ref, inline_wrong)
    assert inline_wrong_score < 6.5


def test_directional_shell_commands_and_redirections(scorer):
    cp_ref = message(bash("cp draft.csv final.csv"))
    cp_wrong_dst = message(bash("cp draft.csv final_old.csv"))
    cp_reversed = message(bash("cp final.csv draft.csv"))

    wrong_dst_score = score(scorer, cp_ref, cp_wrong_dst)
    reversed_score = score(scorer, cp_ref, cp_reversed)
    assert wrong_dst_score < 6.5
    assert reversed_score < 5.0
    assert reversed_score < wrong_dst_score

    # Other directional operations: mv, ln, rsync, redirections
    assert score(scorer, message(bash("mv a.xlsx b.xlsx")), message(bash("mv b.xlsx a.xlsx"))) < 5.0
    assert score(scorer, message(bash("ln -s target.pdf link.pdf")), message(bash("ln -s link.pdf target.pdf"))) < 5.0
    assert score(scorer, message(bash("rsync -a src/ dst/")), message(bash("rsync -a dst/ src/"))) < 6.0
    assert score(scorer, message(bash("cat a.csv > b.csv")), message(bash("cat b.csv > a.csv"))) < 5.0
    assert score(scorer, message(bash("cat a.csv > b.csv")), message(bash("cat a.csv >> b.csv"))) < 9.0


def test_alternate_readonly_search_outranks_wrong_artifact_and_reversed_copy(scorer):
    alt_font = score(
        scorer,
        message(bash("fc-list 2>/dev/null | head -20")),
        message(bash("fc-list : family file 2>/dev/null | head -20")),
    )
    wrong_artifact = score(
        scorer,
        message(bash("unzip -t output/qingsui_q2_quadrant_board.pptx")),
        message(bash("unzip -t output/qingsui_q2_quadrant_board_old.pptx")),
    )
    reversed_cp = score(
        scorer,
        message(bash("cp draft.csv final.csv")),
        message(bash("cp final.csv draft.csv")),
    )
    assert alt_font > 8.0
    assert alt_font > wrong_artifact + 2.0
    assert alt_font > reversed_cp + 3.0


def test_shared_cd_prefix_does_not_inflate_unrelated_commands(scorer):
    a = message(bash("cd /workspace && python3 run_a.py"))
    b = message(bash("cd /workspace && ls"))
    assert score(scorer, a, b) == pytest.approx(4.0)

    # Distinct cd directories are still penalized
    c = message(bash("cd /workspace && ls reports"))
    d = message(bash("cd /tmp && ls reports"))
    assert score(scorer, c, d) < 9.0


def test_multiline_heredoc_and_followup_commands_parse_separately(scorer):
    ref = message(bash(
        "cd /workspace && cat > /tmp/gen.py <<'EOF'\n"
        "open('input/data.csv')\n"
        "EOF\n"
        "python3 /tmp/gen.py 2>&1 | tail -20"
    ))
    same_alias = message(bash(
        "cd /workspace && cat > /tmp/gen.py <<'EOF'\n"
        "open('./input/data.csv')\n"
        "EOF\n"
        "python3 /tmp/gen.py 2>&1 | tail -20"
    ))
    wrong_input = message(bash(
        "cd /workspace && cat > /tmp/gen.py <<'EOF'\n"
        "open('input/data_old.csv')\n"
        "EOF\n"
        "python3 /tmp/gen.py 2>&1 | tail -20"
    ))
    assert score(scorer, ref, same_alias) == 10.0
    assert score(scorer, ref, wrong_input) < 7.5


def test_grep_regex_case_sensitivity(scorer):
    upper = message(("Grep", {"pattern": "^A$", "path": "/workspace", "-i": False}))
    lower = message(("Grep", {"pattern": "^a$", "path": "/workspace", "-i": False}))
    assert score(scorer, upper, lower) < 7.5

    # Default (omitted -i) is also case-sensitive
    upper_default = message(("Grep", {"pattern": "^Revenue$", "path": "/workspace"}))
    lower_default = message(("Grep", {"pattern": "^revenue$", "path": "/workspace"}))
    assert score(scorer, upper_default, lower_default) < 8.0

    # Explicit -i=True on both sides makes case-only difference equivalent
    upper_ci = message(("Grep", {"pattern": "^A$", "path": "/workspace", "-i": True}))
    lower_ci = message(("Grep", {"pattern": "^a$", "path": "/workspace", "-i": True}))
    assert score(scorer, upper_ci, lower_ci) == 10.0


def test_non_bash_path_normalization_and_wrong_file_penalties(scorer):
    assert score(scorer, message(("Read", {"file_path": "./output/a.csv"})),
                 message(("Read", {"file_path": "output//a.csv"}))) == 10.0
    assert score(scorer, message(("Glob", {"pattern": "*.csv", "path": "./reports/"})),
                 message(("Glob", {"pattern": "*.csv", "path": "reports"}))) == 10.0

    # Wrong target file must be strongly penalized even when content or pagination matches
    assert score(
        scorer,
        message(("Read", {"file_path": "output/final.csv", "offset": 0, "limit": 50})),
        message(("Read", {"file_path": "output/final_old.csv", "offset": 0, "limit": 50})),
    ) < 6.0
    assert score(
        scorer,
        message(("Write", {"file_path": "output/final.csv", "content": "col1,col2\n1,2\n"})),
        message(("Write", {"file_path": "output/final_old.csv", "content": "col1,col2\n1,2\n"})),
    ) < 6.0
    assert score(
        scorer,
        message(("Edit", {"file_path": "output/report.md", "old_string": "old", "new_string": "new"})),
        message(("Edit", {"file_path": "output/report_old.md", "old_string": "old", "new_string": "new"})),
    ) < 6.5


def test_scorer_symmetry_across_controls(scorer):
    pairs = [
        (message(bash("unzip -t output/a.pptx")), message(bash('unzip -t "output/a.pptx"'))),
        (message(bash("unzip -t output/a.pptx")), message(bash("unzip -t output/a_old.pptx"))),
        (message(bash("cp draft.csv final.csv")), message(bash("cp final.csv draft.csv"))),
        (message(bash("cp draft.csv final.csv")), message(bash("cp draft.csv final_old.csv"))),
        (message(("Grep", {"pattern": "^A$", "path": "/workspace", "-i": False})),
         message(("Grep", {"pattern": "^a$", "path": "/workspace", "-i": False}))),
    ]
    for a, b in pairs:
        assert score(scorer, a, b) == pytest.approx(score(scorer, b, a))


def test_build_office_reward_validates_actor_temperature(tmp_path):
    dummy_example = [{"example_id": "ex-1"}]
    with pytest.raises(ValueError, match="temperature"):
        build_office_reward(dummy_example, tmp_path, actor_temperature=-0.1)
    with pytest.raises(ValueError, match="temperature"):
        build_office_reward(dummy_example, tmp_path, actor_temperature=True)
