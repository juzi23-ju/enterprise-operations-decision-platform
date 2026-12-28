import pytest

from scripts.compare_agent_runs import compare_group, compare_runs


def test_pair_by_id_and_reject_incomparable_runs():
    rows = [
        {"group": "D", "task_id": key, "outcome": outcome}
        for key, outcome in (("x", "complete_success"), ("y", "scored_failure"))
    ]
    flipped = [rows[0] | {"task_id": "y"}, rows[1] | {"task_id": "x"}]
    assert compare_group(rows, flipped, "D")["flip_rate"] == 1
    for other in (rows[:1], rows * 2, [rows[0], rows[1] | {"outcome": "not_run"}]):
        with pytest.raises(ValueError):
            compare_group(rows, other, "D")
    summary = {"groups": {"D": {}}, "tasks_sha256": "abc"}
    for change in ({"judge_version": "new"}, {"tasks_sha256": "def"}, {"planned_tasks": 3}):
        with pytest.raises(ValueError):
            compare_runs(summary, rows, summary | change, rows)
