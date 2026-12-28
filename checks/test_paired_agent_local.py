import json

from operations.knowledge import Knowledge
from operations.runtime import _model_tool_content
from operations.storage import dump
from scripts.eval_agent_contract import DATA, read_rows, reason
from scripts.paired_agent_local import adapt, needs_search, trial, unavailable


def test_large_page_roundtrip_and_future_columns():
    rows = [
        dict(store_id="S", product_id="P", week_idx=i, sales_qty=i % 5, in_stock=i % 2 == 0)
        for i in range(1, 101)
    ]
    value = dict(rows=rows, evidence={"as_of_week": 109}, has_more=True)
    compact = json.loads(_model_tool_content("query_sales_history", value))
    columns = compact.pop("columns")
    compact["rows"] = [dict(zip(columns, r, strict=True)) for r in compact["rows"]]
    assert compact == value
    assert _model_tool_content("other", value) == dump(value)
    rows[-1]["extra"] = None
    assert _model_tool_content("query_sales_history", value) == dump(value)


def test_large_page_runtime(store, buyer):
    row = next(r for r in read_rows(DATA) if r["id"] == "D116")
    for mode in (False, True):
        t, _, _ = trial(
            store,
            buyer,
            Knowledge(store, bundle_factory=unavailable),
            row["id"],
            row["message"],
            mode,
        )
        assert reason(row, t) == "matched"
        assert t["calls"] == t["executed"]


def test_no_false_clarification_or_lost_attempts():
    row = dict(action="clarify", calls=[], family="ambiguity")
    trace = adapt(
        "X", dict(status="clarification_needed", result='{"answer":"请补充时间"}'), [], []
    )
    assert reason(row, trace) == "matched"
    assert reason(row, dict(trace, action="answer")) == "incomplete"
    trace["calls"].append(dict(name="forbidden", args={}))
    assert reason(row, trace) == "invalid_call"
    assert trace["executed"] == []


def test_mixed_intents_preserve_search():
    assert not needs_search("第109周的销量")
    for q in ["第109周销量，引用内部规则", "依据什么预测第100周？", "审批", ""]:
        assert needs_search(q)
