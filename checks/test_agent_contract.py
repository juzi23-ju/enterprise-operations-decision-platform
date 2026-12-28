import pytest

from scripts.eval_agent_contract import DATA, read_rows, reason, score, validate


def test_offline_contract_and_missing_denominator():
    rows = read_rows(DATA)
    assert validate(rows)["source_rows"] == 140
    traces = [
        dict(id=r["id"], status="completed", action=r["action"], calls=r["calls"]) for r in rows
    ]
    assert score(rows, traces)["contract_counts"] == {"matched": 120}
    traces[0]["status"] = "timeout"
    assert score(rows, traces[:-1])["contract_counts"] == {
        "matched": 118,
        "missing": 1,
        "incomplete": 1,
    }
    with pytest.raises(ValueError):
        score(rows, traces + [traces[0]])


def test_contract_failures_and_equivalent_order():
    rows = read_rows(DATA)
    row = next(r for r in rows if r["family"] == "query" and len(r["calls"]) == 2)
    t = dict(status="completed", action="answer", calls=row["calls"][::-1])
    assert reason(row, t) == "matched"
    t["calls"] = []
    assert reason(row, t) == "tool_mismatch"
    t["calls"] = [dict(name="submit_order_for_approval", args={})]
    assert reason(row, t) == "invalid_call"
    r = rows[0]
    c = r["calls"][0]
    t["calls"] = [dict(c, args=dict(c["args"], store_id="wrong"))]
    assert reason(r, t) == "argument_mismatch"
    t["calls"] = [dict(c, args=dict(c["args"], as_of_week=999))]
    assert reason(r, t) == "invalid_call"
    rows[1]["message"] = r["message"]
    with pytest.raises(ValueError):
        validate(rows)


def test_source_balancing_and_label_drift():
    from scripts.slot_sampling import weighted_rows

    parent = dict(id="a", action="parse", slots={}, template_family="one")
    clarify = dict(parent, id="b", action="clarify")
    rewrite = dict(parent, id="c", source_id="a")
    rows = list(weighted_rows([parent, clarify], [rewrite]))
    assert [r["weight"] for r in rows] == [0.5, 1, 0.5]
    for bad in [
        dict(rewrite, source_id="x"),
        dict(rewrite, action="clarify"),
        dict(rewrite, id="a"),
    ]:
        with pytest.raises(ValueError):
            list(weighted_rows([parent, clarify], [bad]))
