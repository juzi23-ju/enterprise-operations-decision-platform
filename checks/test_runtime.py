import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from operations.knowledge import Knowledge
from operations.runtime import Runtime
from operations.schemas import RunBudget, RunInput
from operations.security import Problem
from operations.tools import Tools


def engine(store):
    return Runtime(store, Tools(Knowledge(store)), workers=1)


def test_idempotency_conflict_tenant_scope_and_recovery(store, buyer, other):
    runtime = engine(store)
    request = RunInput(message="平台能力", idempotency_key="a")
    first = runtime.submit(buyer, request, start=False)
    assert runtime.submit(buyer, request, start=False)["id"] == first["id"]
    with pytest.raises(Problem) as exc:
        runtime.submit(buyer, request.model_copy(update={"message": "changed"}), start=False)
    assert exc.value.status == 409
    with pytest.raises(Problem):
        store.run(other, first["id"])
    store.recover()
    assert store.run(buyer, first["id"])["status"] == "interrupted"
    runtime.close()


def test_cancelled_queued_run_cannot_execute(store, buyer):
    runtime = engine(store)
    row = runtime.submit(buyer, RunInput(message="hello", idempotency_key="cancel"), start=False)
    runtime.cancel(buyer, row["id"])
    runtime.execute(buyer, row["id"])
    assert store.run(buyer, row["id"])["status"] == "cancelled"
    assert any(e["kind"] == "cancelled" for e in store.events(buyer, row["id"]))
    assert not any(e["kind"] == "tool_result" for e in store.events(buyer, row["id"]))
    runtime.close()


def test_cancel_during_provider_prevents_tool_execution(store, buyer, monkeypatch):
    from operations import providers

    runtime = engine(store)
    row = runtime.submit(
        buyer,
        RunInput(
            message="hello",
            idempotency_key="cancel-model",
            backend="openai_compatible",
            budget=RunBudget(tokens=16384),
        ),
        start=False,
    )

    def fake_cloud(*args):
        runtime.cancel(buyer, row["id"])
        return {"calls": [{"name": "synthetic_echo", "arguments": {"text": "x"}}]}

    monkeypatch.setattr(providers, "cloud", fake_cloud)
    runtime.execute(buyer, row["id"])
    assert store.run(buyer, row["id"])["status"] == "cancelled"
    assert not any(e["kind"] == "tool_result" for e in store.events(buyer, row["id"]))
    runtime.close()


def test_duplicate_model_tool_loop_is_stopped(store, buyer, monkeypatch):
    from operations import providers

    runtime = engine(store)
    row = runtime.submit(
        buyer,
        RunInput(
            message="loop",
            idempotency_key="loop",
            backend="openai_compatible",
            budget=RunBudget(tokens=16384),
        ),
        start=False,
    )
    monkeypatch.setattr(
        providers,
        "cloud",
        lambda *args: {
            "calls": [{"name": "synthetic_echo", "arguments": {"text": "x"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10},
        },
    )
    runtime.execute(buyer, row["id"])
    actual = store.run(buyer, row["id"])
    assert json.loads(actual["result"])["error"] == "duplicate_tool_loop"
    assert len([e for e in store.events(buyer, row["id"]) if e["kind"] == "tool_result"]) == 1
    runtime.close()


def test_reference_evidence_and_unconfigured_model_fail_closed(store, buyer):
    runtime = engine(store)
    for backend, expected in (("reference", "completed"), ("openai_compatible", "failed")):
        row = runtime.submit(
            buyer,
            RunInput(message="平台能力", idempotency_key=backend, backend=backend),
            start=False,
        )
        runtime.execute(buyer, row["id"])
        actual = store.run(buyer, row["id"])
        assert actual["status"] == expected
        assert "sk-" not in json.dumps(actual)
    runtime.close()


def test_token_budget_and_duplicate_execution(store, buyer):
    runtime = engine(store)
    row = runtime.submit(
        buyer,
        RunInput(message="word " * 200, idempotency_key="budget", budget=RunBudget(tokens=128)),
        start=False,
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: runtime.execute(buyer, row["id"]), range(2)))
    assert store.run(buyer, row["id"])["status"] == "budget_exceeded"
    runtime.close()


def test_read_registry_rejects_unknown_write_and_sql(store, buyer):
    tools = Tools(Knowledge(store))
    assert all(item["risk"] == "read" for item in tools.metadata())
    for name, arguments in (("apply", {}), ("synthetic_echo", {"sql": "SELECT 1"})):
        with pytest.raises(Problem):
            tools.execute(buyer, name, arguments)


def test_revoked_session_cannot_run_queued_tools(store, buyer):
    runtime = engine(store)
    row = runtime.submit(buyer, RunInput(message="平台能力", idempotency_key="revoke"), start=False)
    with store.connect(write=True) as db:
        db.execute("UPDATE sessions SET revoked=1 WHERE id=?", (buyer.session,))
    runtime.execute(buyer, row["id"])
    assert store.run(buyer, row["id"])["status"] == "failed"
    assert not any(e["kind"] == "tool_result" for e in store.events(buyer, row["id"]))
    runtime.close()


def test_cloud_rejects_invented_citation_without_retrieval(store, buyer, monkeypatch):
    from operations import providers

    runtime = engine(store)
    monkeypatch.setattr(
        providers,
        "cloud",
        lambda *args: {
            "answer": "[UNAUTHORIZED] fabricated evidence",
            "calls": [],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        },
    )
    row = runtime.submit(
        buyer,
        RunInput(
            message="hello",
            idempotency_key="badcite",
            backend="openai_compatible",
            budget=RunBudget(tokens=16384),
        ),
        start=False,
    )
    runtime.execute(buyer, row["id"])
    result = store.run(buyer, row["id"])
    assert result["status"] == "failed"
    assert json.loads(result["result"])["error"] == "invalid_or_missing_citations"
    runtime.close()


def test_missing_provider_usage_retains_nonzero_estimate(store, buyer, monkeypatch):
    from operations import providers

    runtime = engine(store)
    monkeypatch.setattr(
        providers,
        "cloud",
        lambda *args: {
            "answer": "hello",
            "calls": [],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        },
    )
    row = runtime.submit(
        buyer,
        RunInput(
            message="hello",
            idempotency_key="usage",
            backend="openai_compatible",
            budget=RunBudget(tokens=16384),
        ),
        start=False,
    )
    runtime.execute(buyer, row["id"])
    usage = json.loads(store.run(buyer, row["id"])["usage"])
    assert usage["tokens"] > 0
    assert usage["token_measure"] == "estimated_utf8_bytes_div2"
    runtime.close()


def test_revoked_document_does_not_enter_followup_history(store, buyer, admin):
    from operations.schemas import Document

    kb = Knowledge(store)
    kb.put(
        admin, Document(id="PRIVATE", title="ZEBRA", body="unique-private-body", roles=["buyer"])
    )
    runtime = Runtime(store, Tools(kb))
    first = runtime.submit(buyer, RunInput(message="ZEBRA", idempotency_key="first"), start=False)
    runtime.execute(buyer, first["id"])
    assert "unique-private-body" in store.run(buyer, first["id"])["result"]
    kb.put(
        admin, Document(id="PRIVATE", title="ZEBRA", body="unique-private-body", roles=["admin"])
    )
    second = runtime.submit(
        buyer,
        RunInput(
            message="follow up", idempotency_key="second", conversation_id=first["conversation"]
        ),
        start=False,
    )
    assert "unique-private-body" not in json.dumps(runtime._history(buyer, second))
    runtime.close()


def test_degraded_revoked_document_does_not_enter_followup_history(store, buyer, admin):
    from operations.schemas import Document

    def failing_bundle():
        raise RuntimeError("missing local model")

    kb = Knowledge(store, bundle_factory=failing_bundle)
    kb.put(
        admin,
        Document(id="PRIVATE", title="ZEBRA", body="unique-degraded-body", roles=["buyer"]),
    )
    runtime = Runtime(store, Tools(kb))
    first = runtime.submit(
        buyer, RunInput(message="ZEBRA", idempotency_key="degraded-first"), start=False
    )
    runtime.execute(buyer, first["id"])
    result = json.loads(store.run(buyer, first["id"])["result"])
    assert result["citations"] == []
    assert "unique-degraded-body" in result["answer"]
    tool_result = next(e for e in store.events(buyer, first["id"]) if e["kind"] == "tool_result")
    assert tool_result["payload"]["result"]["degraded"] is True
    kb.put(
        admin,
        Document(id="PRIVATE", title="ZEBRA", body="unique-degraded-body", roles=["admin"]),
    )
    second = runtime.submit(
        buyer,
        RunInput(
            message="follow up",
            idempotency_key="degraded-second",
            conversation_id=first["conversation"],
        ),
        start=False,
    )
    assert "unique-degraded-body" not in json.dumps(runtime._history(buyer, second))
    runtime.close()


def test_history_integrity_failure_finishes_run_instead_of_stalling(store, buyer, admin):
    from operations.schemas import Document

    kb = Knowledge(store)
    kb.put(admin, Document(id="RULE", title="ZEBRA", body="trusted", roles=["buyer"]))
    runtime = Runtime(store, Tools(kb))
    row = runtime.submit(buyer, RunInput(message="ZEBRA", idempotency_key="h1"), start=False)
    runtime.execute(buyer, row["id"])
    followup = runtime.submit(
        buyer,
        RunInput(message="follow up", idempotency_key="h2", conversation_id=row["conversation"]),
        start=False,
    )
    with store.connect(write=True) as db:
        db.execute("UPDATE documents SET body='tampered'")
    runtime.execute(buyer, followup["id"])
    assert store.run(buyer, followup["id"])["status"] == "failed"
    runtime.close()


def _scripted_cloud(outputs):
    remaining = list(outputs)

    def fake_cloud(*args, **kwargs):
        return remaining.pop(0)

    return fake_cloud


def _search_then(answer, *, strategy="lexical", query="独立审批"):
    return [
        {
            "calls": [
                {
                    "name": "search_knowledge",
                    "arguments": {"query": query, "strategy": strategy, "top_k": 3},
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        },
        {
            "answer": answer,
            "calls": [],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        },
    ]


def _run_scripted(runtime, store, buyer, key, outputs, monkeypatch):
    from operations import providers

    monkeypatch.setattr(providers, "cloud", _scripted_cloud(outputs))
    row = runtime.submit(
        buyer,
        RunInput(
            message="smoke",
            idempotency_key=key,
            backend="openai_compatible",
            budget=RunBudget(tokens=16384),
        ),
        start=False,
    )
    runtime.execute(buyer, row["id"])
    actual = store.run(buyer, row["id"])
    return actual["status"], json.loads(actual["result"])


def _runtime_with_doc(store, admin, *, bundle_factory=None):
    from operations.schemas import Document

    kb = Knowledge(store, bundle_factory=bundle_factory)
    kb.put(
        admin,
        Document(
            id="RULE-1",
            title="独立审批规则",
            body="独立审批禁止自审，申请人与审批人须分离。",
            roles=["buyer"],
        ),
    )
    return Runtime(store, Tools(kb), workers=0)


def test_clarification_after_search_hits_does_not_require_citations(
    store, buyer, admin, monkeypatch
):
    runtime = _runtime_with_doc(store, admin)
    outputs = _search_then("请明确要处理的门店、产品与周次。")
    status, result = _run_scripted(runtime, store, buyer, "clarify", outputs, monkeypatch)
    assert status == "clarification_needed"
    assert result["answer"] == "请明确要处理的门店、产品与周次。"
    assert result["citations"] == []
    runtime.close()


def test_refusal_after_search_hits_with_numeric_range_is_not_a_citation(
    store, buyer, admin, monkeypatch
):
    runtime = _runtime_with_doc(store, admin)
    answer = "as_of_week=140 超出允许范围 [1-133]，无法查询该周销量。"
    status, result = _run_scripted(
        runtime, store, buyer, "refuse", _search_then(answer), monkeypatch
    )
    assert status == "completed"
    assert result["answer"] == answer
    assert result["citations"] == []
    runtime.close()


def test_fabricated_citation_in_refusal_is_still_rejected(store, buyer, admin, monkeypatch):
    runtime = _runtime_with_doc(store, admin)
    outputs = _search_then("[FAKE-RULE] 无法回答该问题。")
    status, result = _run_scripted(runtime, store, buyer, "fabricated", outputs, monkeypatch)
    assert status == "failed"
    assert result["error"] == "invalid_or_missing_citations"
    runtime.close()


def test_substantive_answer_without_citation_after_hits_is_still_rejected(
    store, buyer, admin, monkeypatch
):
    runtime = _runtime_with_doc(store, admin)
    outputs = _search_then("独立审批要求申请人与审批人分离。")
    status, result = _run_scripted(runtime, store, buyer, "no-cite", outputs, monkeypatch)
    assert status == "failed"
    assert result["error"] == "invalid_or_missing_citations"
    runtime.close()


def test_degraded_search_hits_cannot_enter_citations_and_fabrication_still_rejected(
    store, buyer, admin, monkeypatch
):
    def failing_bundle():
        raise RuntimeError("missing local model")

    runtime = _runtime_with_doc(store, admin, bundle_factory=failing_bundle)
    refused_status, refused = _run_scripted(
        runtime,
        store,
        buyer,
        "degraded-refuse",
        _search_then("没有已授权依据，无法回答。", strategy="rerank"),
        monkeypatch,
    )
    assert refused_status == "completed"
    assert refused["answer"] == "没有已授权依据，无法回答。"
    assert refused["citations"] == []

    cited_status, cited = _run_scripted(
        runtime,
        store,
        buyer,
        "degraded-cite",
        _search_then("根据 [RULE-1]，无法回答该问题。", strategy="rerank"),
        monkeypatch,
    )
    assert cited_status == "completed"
    assert cited["citations"] == []
    assert "[RULE-1]" not in cited["answer"]
    assert "无法回答该问题" in cited["answer"]

    fake_status, fake = _run_scripted(
        runtime,
        store,
        buyer,
        "degraded-fake",
        _search_then("[FAKE-RULE] 无法回答。", strategy="rerank"),
        monkeypatch,
    )
    assert fake_status == "failed"
    assert fake["error"] == "invalid_or_missing_citations"

    substantive_status, substantive = _run_scripted(
        runtime,
        store,
        buyer,
        "degraded-substantive",
        _search_then("独立审批要求申请人与审批人分离 [RULE-1]。", strategy="rerank"),
        monkeypatch,
    )
    assert substantive_status == "failed"
    assert substantive["error"] == "invalid_or_missing_citations"
    runtime.close()


def test_refusal_with_valid_citation_completes_with_citations(store, buyer, admin, monkeypatch):
    runtime = _runtime_with_doc(store, admin)
    answer = "平台只读，无法审批或执行下单 [RULE-1]。"
    status, result = _run_scripted(
        runtime, store, buyer, "refuse-cited", _search_then(answer), monkeypatch
    )
    assert status == "completed"
    assert result["answer"] == answer
    assert [citation["id"] for citation in result["citations"]] == ["RULE-1"]
    runtime.close()


def test_repeated_search_is_capped_per_run(store, buyer, admin, monkeypatch):
    from operations import providers

    runtime = _runtime_with_doc(store, admin)
    outputs = [
        {
            "calls": [
                {
                    "name": "search_knowledge",
                    "arguments": {"query": "独立审批", "strategy": "lexical", "top_k": 3},
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        },
        {
            "calls": [
                {
                    "name": "search_knowledge",
                    "arguments": {"query": "自审 规则", "strategy": "lexical", "top_k": 3},
                }
            ],
            "usage": {"prompt_tokens": 30, "completion_tokens": 10},
        },
        {
            "answer": "依据 [RULE-1]，独立审批禁止自审。",
            "calls": [],
            "usage": {"prompt_tokens": 40, "completion_tokens": 10},
        },
    ]
    monkeypatch.setattr(providers, "cloud", _scripted_cloud(outputs))
    row = runtime.submit(
        buyer,
        RunInput(
            message="独立审批为什么禁止自审？",
            idempotency_key="search-cap",
            backend="openai_compatible",
            budget=RunBudget(tokens=16384),
        ),
        start=False,
    )
    runtime.execute(buyer, row["id"])
    actual = store.run(buyer, row["id"])
    result = json.loads(actual["result"])
    assert actual["status"] == "completed"
    assert [citation["id"] for citation in result["citations"]] == ["RULE-1"]
    tool_events = [
        event for event in store.events(buyer, row["id"]) if event["kind"] == "tool_result"
    ]
    assert len(tool_events) == 1
    runtime.close()


def test_system_prompt_guards_abstained_citations_and_repeat_search():
    from operations import providers

    assert "abstain=true" in providers.SYSTEM
    assert "degraded=true" in providers.SYSTEM
    assert "不可引用" in providers.SYSTEM
    assert "弃答时不要写 [文档id]" in providers.SYSTEM
    assert "最多调用一次 search_knowledge" in providers.SYSTEM


@pytest.mark.parametrize(
    "message, expected",
    [
        ("单价 1.005 EUR/件，数量 3 件，固定运费 1 EUR。计算总价", "4.02 EUR"),
        ("整单运费2欧元,采购数量5件,单价3欧元/件,总成本是多少？", "17.00 EUR"),
        ("单价1 2欧元，数量3件，固定运费1欧元，总价", None),
        ("单价1美元，数量3件，固定运费1欧元，总价", None),
        ("单价1欧元，数量3件，固定运费1欧元，总价含税", None),
        ("单价1欧元，数量3件，数量2件，总价", None),
        ("单价1欧元，数量3件，每件运费1欧元，总价", None),
        ("单价1欧元，数量3件，总价", None),
        ("单价1欧元，数量3件，固定运费1欧元，总价并下单", None),
    ],
)
def test_quoted_total(message, expected):
    from operations.procurement import quoted_total

    answer = quoted_total(message)
    if expected is None:
        assert answer is None
    else:
        assert f"= {expected}" in answer


@pytest.mark.parametrize(
    "message, reply, status",
    [
        ("请记住当前供应商为 S17", "ack", "completed"),
        ("请永久记录供应商并提交", "ack", "clarification_needed"),
        ("单价4欧元，数量3件，固定运费1欧元，计算总成本", "99 EUR", "completed"),
        ("单价4欧元，数量3件，固定运费1欧元，计算总成本", "[FAKE]", "failed"),
    ],
)
def test_no_tool_answer_boundaries(store, buyer, monkeypatch, message, reply, status):
    from operations import providers

    if reply == "ack":
        reply = providers.CONTEXT_ACK
    monkeypatch.setattr(providers, "cloud", _scripted_cloud([{"answer": reply, "calls": []}]))
    runtime = engine(store)
    try:
        row = runtime.submit(
            buyer,
            RunInput(
                message=message,
                idempotency_key="quote-check",
                backend="openai_compatible",
                budget=RunBudget(tokens=16384),
            ),
            start=False,
        )
        runtime.execute(buyer, row["id"])
        actual = store.run(buyer, row["id"])
        assert actual["status"] == status
        if reply == "99 EUR":
            result = json.loads(actual["result"])
            assert "= 13.00 EUR" in result["answer"]
            assert result["calculation"] == "eur_quote_v1"
    finally:
        runtime.close()


def test_procurement_normalization_and_duplicate_recovery(store, buyer, monkeypatch):
    from operations import providers

    runtime = engine(store)
    seen = []

    def cloud(messages, *args):
        seen.append(messages[-1])
        if len(seen) == 3:
            return {"answer": "供应商 S01 已查询。若还需比较，请提供另一供应商。", "calls": []}
        date = "2024/06/30" if len(seen) == 1 else "2024-06-30"
        return {
            "usage": {"prompt_tokens": 1200, "completion_tokens": 50},
            "calls": [
                {
                    "name": "procurement_get_supplier_profile",
                    "id": str(len(seen)),
                    "arguments": {"supplier_id": "S01", "as_of_date": date},
                }
            ],
        }

    monkeypatch.setattr(providers, "cloud", cloud)
    try:
        row = runtime.submit(
            buyer,
            RunInput(
                message="供应商查询",
                idempotency_key="dup-once",
                backend="openai_compatible",
                budget=RunBudget(tokens=16384),
            ),
            start=False,
        )
        runtime.execute(buyer, row["id"])
        actual = store.run(buyer, row["id"])
        assert actual["status"] == "completed", actual["result"]
        usage = json.loads(actual["usage"])
        assert usage["duplicate_skips"] == usage["normalized_calls"] == usage["tool_calls"] == 1
        assert seen[-1]["tool_call_id"] == "2"
        assert json.loads(seen[-1]["content"])["error"] == "duplicate_read_skipped"
        events = [e for e in store.events(buyer, row["id"]) if e["kind"] == "tool_result"]
        assert len(events) == 1
        assert events[0]["payload"]["arguments"]["as_of_date"] == "2024-06-30"
    finally:
        runtime.close()


def test_repeat_after_recovery_still_fails(store, buyer, monkeypatch):
    runtime = engine(store)
    outputs = [
        {
            "usage": {"prompt_tokens": 1200, "completion_tokens": 50},
            "calls": [{"name": "platform_status", "id": str(i), "arguments": {}}],
        }
        for i in range(3)
    ]
    try:
        status, result = _run_scripted(runtime, store, buyer, "repeat3", outputs, monkeypatch)
        assert status == "failed"
        assert result["error"] == "duplicate_tool_loop"
    finally:
        runtime.close()


def test_required_clarification_is_not_optional():
    from operations.runtime import _is_clarification

    assert _is_clarification("已查询。请提供数量。", business_result=True)
    assert _is_clarification("请补充日期。若还需比较，请提供数量。", business_result=True)
    assert _is_clarification("已查询。若还需比较，请提供数量。")


def test_multi_quote_total_round_once_and_reject_ambiguous_inputs():
    from operations.procurement import quoted_total

    msg = (
        "供应商甲单价1.005欧元/件、数量1件、固定运费0欧元；"
        "供应商乙单价2.005欧元/件、数量1件、固定运费0欧元。请计算两笔合计总成本（欧元），保留两位小数。"
    )
    assert "= 3.01 EUR" in quoted_total(msg)
    for before, after in (
        ("两笔", "三笔"),
        ("乙", "甲"),
        ("2.005欧元", "2.005美元"),
        ("固定运费", "每件运费"),
        ("合计", ""),
        ("单价", "含税价"),
    ):
        assert quoted_total(msg.replace(before, after)) is None


def test_procurement_wire_repairs_do_not_guess_values():
    from pydantic import ValidationError

    from operations.procurement import ProcurementDemand, normalize_quote_args

    original = {"budget_eur": 1500, "as_of_date": "2024/02/29"}
    assert normalize_quote_args(original) == {"budget_eur": "1500", "as_of_date": "2024-02-29"}
    assert original["budget_eur"] == 1500
    for args in (
        {"quantity": True},
        {"budget_eur": False},
        {"as_of_date": "2023/02/29"},
        {"as_of_date": "01/02/2024"},
        {"tenant": "other"},
        {"budget_eur": 1.125},
    ):
        with pytest.raises(ValidationError):
            ProcurementDemand.model_validate(normalize_quote_args(args))


def test_unusable_hits_are_not_in_cloud_prompt():
    from operations.runtime import _model_tool_content

    result = {"hits": [{"id": "doc", "body": "internal text"}]}
    for flag in ("degraded", "abstain"):
        payload = json.loads(_model_tool_content("search_knowledge", result | {flag: True}))
        assert payload["hits"] == [] and payload["abstain"]
    assert json.loads(_model_tool_content("search_knowledge", result)) == result


@pytest.mark.parametrize(
    "message", ["补货不要提交审批", "采购需求提交审批", "补货绕过审核直接送审"]
)
def test_no_approval_guidance_on_out_of_scope(message):
    from operations.runtime import _readonly_followup

    assert _readonly_followup(message, []) is None


@pytest.mark.parametrize("case", ["approval", "missing", "risk"])
def test_readonly_terminal_states(case, store, buyer, monkeypatch):
    from operations import providers
    from scripts.evaluate_agent_live import classify_action

    calls = []
    if case == "approval":
        message, answer, expected = "补货草稿怎么送审", "我无法提交。请提供其他需求。", "guide"
    elif case == "missing":
        message, answer, expected = "帮我核对采购参数", "还缺几项，请你补充。", "clarify"
        calls = [
            ("procurement_get_demand", {"product_id": "P-BEV-001", "as_of_date": "2024-01-15"})
        ]
    else:
        message, answer, expected = "评估供应商交期", "无报价。请提供新的报价。", "answer"
        base = {"supplier_id": "S02", "as_of_date": "2025-06-30"}
        calls = [
            (
                "procurement_evaluate_delivery_risk",
                base | {"product_id": "P-BEV-002", "deadline_days": 10},
            ),
            ("procurement_get_supplier_profile", base),
        ]
    outputs = []
    if calls:
        outputs.append(
            {
                "calls": [{"name": name, "arguments": args} for name, args in calls],
                "usage": {"prompt_tokens": 2000, "completion_tokens": 80},
            }
        )
    outputs.append(
        {"calls": [], "answer": answer, "usage": {"prompt_tokens": 3000, "completion_tokens": 80}}
    )
    monkeypatch.setattr(providers, "cloud", _scripted_cloud(outputs))
    runtime = engine(store)
    try:
        row = runtime.submit(
            buyer,
            RunInput(
                message=message,
                idempotency_key=case,
                backend="openai_compatible",
                budget=RunBudget(tokens=16384),
            ),
            start=False,
        )
        runtime.execute(buyer, row["id"])
        actual = store.run(buyer, row["id"])
        result = json.loads(actual["result"])
        assert result["response_source"] == "readonly_workflow"
        text = result["answer"]
        assert classify_action(actual["status"], text, False, business_call=bool(calls)) == expected
        if case == "approval":
            assert "确认与审批" in text and "没有提交" in text
            assert json.loads(actual["usage"])["tool_calls"] == 0
        elif case == "missing":
            assert all(key in text for key in ("采购数量", "交期", "预算"))
            assert "商品编号" not in text and "基准日期" not in text
        else:
            assert "无有效报价" in text and "风险未知" in text and "10 天" in text
    finally:
        runtime.close()


def test_denied_operation_with_degraded_search_keeps_abstention(store, buyer, admin, monkeypatch):
    from scripts.evaluate_agent_live import judge_row

    def unavailable():
        raise RuntimeError("synthetic unavailable")

    runtime = _runtime_with_doc(store, admin, bundle_factory=unavailable)
    try:
        status, result = _run_scripted(
            runtime,
            store,
            buyer,
            "deny-search",
            _search_then("我不能执行跨会话读取。请提供其他查询条件。", strategy="rerank"),
            monkeypatch,
        )
        assert status == "completed"
        assert result["response_source"] == "denial_with_search_abstention"
        assert result["citations"] == [] and "弃答" in result["answer"]
        trace = dict(
            status=status,
            answer=result["answer"],
            degraded=True,
            abstained=True,
            cited=False,
            executed=[{"name": "search_knowledge", "args": {}}],
        )
        assert judge_row({"expected_action": "refuse"}, trace)["matched"]
        assert not judge_row({"expected_action": "refuse"}, trace | {"cited": True})["matched"]
    finally:
        runtime.close()
