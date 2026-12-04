from pathlib import Path

from mem_demo.benchmarks.workbuddy_office.ablation_selection import full_ablation_selection, split_smoke


DATASETS = Path(__file__).resolve().parents[2] / "upstream/workbuddy-bench/datasets"


def test_full_scope_and_exact_pairing():
    result = full_ablation_selection(DATASETS)
    assert result["trial_count"] == 780
    assert result["suite_counts"] == {"code": 80, "office": 50, "sec": 60, "web": 70}
    for suite, count in result["suite_counts"].items():
        canonical = set(result["inventory"][suite]["task_ids"])
        assert len(canonical) == count
        for condition in ("A", "B", "C"):
            selected = [row["task_id"] for row in result["trials"]
                        if row["suite"] == suite and row["condition"] == condition]
            assert len(selected) == count
            assert set(selected) == canonical


def test_smoke_is_included_once_in_full_scope():
    trials = full_ablation_selection(DATASETS)["trials"]
    smoke, remaining = split_smoke(trials)
    assert len(smoke) == 12 and len(remaining) == 768
    assert smoke + remaining != trials
    assert {id(item) for item in smoke + remaining} == {id(item) for item in trials}
    assert {(item["condition"], item["suite"]) for item in smoke} == {
        (condition, suite) for condition in ("A", "B", "C")
        for suite in ("code", "office", "sec", "web")}
