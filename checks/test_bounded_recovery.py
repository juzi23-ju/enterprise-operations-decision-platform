import json

import httpx
import pytest

from operations import providers
from operations.knowledge import Knowledge
from operations.runtime import Runtime
from operations.schemas import RunBudget, RunInput
from operations.security import Problem
from operations.tools import Tools
from scripts.evaluate_agent_live import judge_row

USAGE = {"prompt_tokens": 120, "completion_tokens": 10}
EMPTY = {"answer": "  ", "calls": [], "usage": USAGE}
QUESTION = {"answer": "请提供查询范围。", "calls": [], "usage": USAGE}


def run_script(store, buyer, monkeypatch, outputs, steps=6):
    runtime = Runtime(store, Tools(Knowledge(store)), workers=0)
    seen = []

    def cloud(messages, *args):
        seen.append(json.dumps(messages))
        result = outputs[len(seen) - 1]
        if isinstance(result, str):
            raise Problem(503, result)
        return result

    monkeypatch.setattr(providers, "cloud", cloud)
    try:
        row = runtime.submit(
            buyer,
            RunInput(
                message="库存",
                idempotency_key="bounded",
                backend="openai_compatible",
                budget=RunBudget(tokens=16384, steps=steps),
            ),
            start=False,
        )
        runtime.execute(buyer, row["id"])
        final = store.run(buyer, row["id"])
        events = store.events(buyer, row["id"])
        return (
            final["status"],
            json.loads(final["result"]),
            json.loads(final["usage"]),
            seen,
            events,
        )
    finally:
        runtime.close()


@pytest.mark.parametrize("reason", ["model_connect_timeout", "model_transient_gateway"])
def test_transient_retry_same_context(store, buyer, monkeypatch, reason):
    status, _, usage, seen, _ = run_script(store, buyer, monkeypatch, [reason, QUESTION])
    assert status == "clarification_needed"
    assert len(seen) == 2 and seen[0] == seen[1]
    assert usage["retry_reason"] == reason and usage["steps"] == 2


@pytest.mark.parametrize(
    "reason",
    [
        "model_transport_or_schema_failed",
        "model_request_failed",
        "model_response_blocked",
        "model_not_configured",
    ],
)
def test_no_retry_on_ambiguous_or_permanent_failure(store, buyer, monkeypatch, reason):
    status, result, usage, seen, _ = run_script(store, buyer, monkeypatch, [reason, QUESTION])
    assert status == "failed" and result["error"] == reason
    assert len(seen) == 1 and "retry_reason" not in usage


def test_empty_after_tool_not_reexecuted(store, buyer, monkeypatch):
    tool = {"calls": [{"name": "platform_status", "arguments": {}, "id": "r"}], "usage": USAGE}
    final = {"calls": [], "answer": "平台状态只读。", "usage": USAGE}
    status, _, usage, seen, events = run_script(store, buyer, monkeypatch, [tool, EMPTY, final])
    assert status == "completed" and seen[1] == seen[2]
    assert usage["retry_reason"] == "model_empty_response"
    assert usage["tokens"] == 390 and usage["tool_calls"] == 1
    assert sum(e["kind"] == "tool_result" for e in events) == 1


@pytest.mark.parametrize("steps,expected", [(1, 1), (6, 2)])
def test_empty_bounded_by_run_budget(store, buyer, monkeypatch, steps, expected):
    status, result, usage, seen, _ = run_script(
        store, buyer, monkeypatch, [EMPTY, EMPTY, QUESTION], steps
    )
    assert status == "failed" and result["error"] == "model_empty_response"
    assert len(seen) == expected and usage["tokens"] == 130 * expected


@pytest.mark.parametrize(
    "code,headers,reason",
    [
        (503, {}, "model_transient_gateway"),
        (503, {"Retry-After": "10"}, "model_request_failed"),
        (401, {}, "model_request_failed"),
        (429, {}, "model_request_failed"),
        (200, {}, "model_transport_or_schema_failed"),
    ],
)
def test_provider_status_contract(monkeypatch, code, headers, reason):
    monkeypatch.setenv("OPS_MODEL_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("OPS_MODEL_NAME", "test")
    monkeypatch.setenv("OPS_MODEL_API_KEY", "synthetic")
    monkeypatch.setattr(
        httpx.Client, "post", lambda *a, **kw: httpx.Response(code, headers=headers, json={})
    )
    with pytest.raises(Problem) as exc:
        providers.cloud([], [], 32, 1)
    assert exc.value.code == reason


def test_untrusted_search_guess_replaced_by_explicit_abstention(store, buyer, monkeypatch):
    tool = {
        "calls": [{"name": "search_knowledge", "arguments": {"query": "合同限额"}, "id": "s"}],
        "usage": USAGE,
    }
    answer = {"calls": [], "answer": "只读制度规定限额为 500 EUR。", "usage": USAGE}
    status, result, _, _, _ = run_script(store, buyer, monkeypatch, [tool, answer])
    assert status == "completed" and "500" not in result["answer"]
    assert result["response_source"] == "search_abstention" and not result["citations"]
    trace = {
        "executed": tool["calls"],
        "answer": result["answer"],
        "status": status,
        "abstained": True,
    }
    assert judge_row({"expected_action": "retrieve"}, trace)["matched"]


def test_cancel_during_retry_wait_stops_second_call(store, buyer, monkeypatch):
    runtime = Runtime(store, Tools(Knowledge(store)), workers=0)
    calls = []

    def unavailable(*args):
        calls.append(1)
        raise Problem(503, "model_transient_gateway")

    monkeypatch.setattr(providers, "cloud", unavailable)
    try:
        row = runtime.submit(
            buyer,
            RunInput(
                message="库存",
                idempotency_key="cancel-backoff",
                backend="openai_compatible",
                budget=RunBudget(tokens=16384),
            ),
            start=False,
        )
        monkeypatch.setattr(runtime._closed, "wait", lambda _: runtime.cancel(buyer, row["id"]))
        runtime.execute(buyer, row["id"])
        assert store.run(buyer, row["id"])["status"] == "cancelled"
        assert len(calls) == 1
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "failure,code",
    [
        (httpx.ConnectTimeout, "model_connect_timeout"),
        (httpx.ReadTimeout, "model_transport_or_schema_failed"),
    ],
)
def test_transport_stage_matters(monkeypatch, failure, code):
    monkeypatch.setenv("OPS_MODEL_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("OPS_MODEL_NAME", "test")
    monkeypatch.setenv("OPS_MODEL_API_KEY", "synthetic")

    def fail(*args, **kwargs):
        raise failure("fixture")

    monkeypatch.setattr(httpx.Client, "post", fail)
    with pytest.raises(Problem) as exc:
        providers.cloud([], [], 32, 1)
    assert exc.value.code == code


def test_retry_usage_and_partial_cost(tmp_path):
    from scripts.evaluate_agent_live import run_eval

    outputs = iter([None, QUESTION])

    def cloud(*args):
        output = next(outputs)
        if output is None:
            raise Problem(503, "model_connect_timeout")
        return output

    result = run_eval(
        [
            dict(
                task_id="recovery",
                query="库存",
                expected_action="clarify",
                expected_calls=[],
                stratum="missing_clarify",
                domain="vn2",
            )
        ],
        ["D"],
        cloud=cloud,
        preflight=False,
        out_prefix=tmp_path / "result",
        temp_dir=tmp_path / "tmp",
    )
    row = result["records"][0]
    assert row["tokens"]["model_calls"] == 2
    assert row["tokens"]["source"] == "partial_provider_reported"
    assert row["tokens"]["total"] == 130 and row["estimated_cost_usd"] > 0
    assert row["retry_reasons"] == ["model_connect_timeout"]
    assert result["summary"]["groups"]["D"]["retried_successes"] == 1
