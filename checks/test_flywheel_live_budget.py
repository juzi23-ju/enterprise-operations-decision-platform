"""Offline verification of the paid pilot cost guard and freeze."""

import io
import json

import pytest

from operations.security import Problem
from scripts.eval_flywheel_live_bounded import Guard, freeze, paired


def test_guard_settles_and_denies_before_provider():
    calls = []

    def fake(*args):
        calls.append(1)
        return {"usage": {"prompt_tokens": 100, "completion_tokens": 20}}

    ledger = io.StringIO()
    guard = Guard(ledger, fake, limit=5000)
    result = guard([], [], 64, 1)
    assert result["usage"]["completion_tokens"] == 20
    assert guard.used == 90
    with pytest.raises(Problem, match="experiment_cost_limit"):
        guard([], [], 1024, 1)
    assert len(calls) == 1
    assert guard.denied
    assert [json.loads(x)["event"] for x in ledger.getvalue().splitlines()] == [
        "reserve",
        "settle",
        "denied",
    ]


def test_guard_keeps_uncertain_reservation_and_blocks_later_request():
    calls = []

    def fake(*args):
        calls.append(1)
        raise Problem(503, "model_transient_gateway")

    ledger = io.StringIO()
    guard = Guard(ledger, fake, limit=5000)
    with pytest.raises(Problem):
        guard([], [], 64, 1)
    assert guard.used > 4000
    with pytest.raises(Problem, match="experiment_cost_limit"):
        guard([], [], 64, 1)
    assert len(calls) == 1
    assert json.loads(ledger.getvalue().splitlines()[1])["event"] == "unsettled"


def test_frozen_cohort_and_paired_missing_arm():
    spec = freeze()
    assert len(spec["task_ids"]) == len(set(spec["task_ids"])) == 48
    assert sum(spec["quotas"].values()) == 48
    records = [
        dict(task_id="a", group=g, status="complete_success", outcome="complete_success")
        for g in "DEF"
    ]
    records += [dict(task_id="b", group=g, status="not_run", outcome="not_run") for g in "DEF"]
    result = paired(records)
    assert result["complete_triples"] == 1
    assert result["contrasts"]["E_vs_D"]["both_success"] == 1
