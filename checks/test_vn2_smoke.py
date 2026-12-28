"""Regression checks for the P5B smoke script fix round."""

import pytest

from operations.schemas import Document
from operations.security import Problem
from scripts import run_vn2_smoke


def test_bounded_knowledge_caps_hit_count_and_body_but_keeps_verification(store, admin, buyer):
    kb = run_vn2_smoke._BoundedKnowledge(store)
    long_body = "补货规则说明。" + "安全库存与覆盖期。" * 120
    kb.put(
        admin,
        Document(
            id="SMOKE-BOUND-1",
            title="补货与安全库存规则",
            body=long_body,
            origin="synthetic:platform",
            roles=["buyer", "admin"],
        ),
    )
    result = kb.search(buyer, "补货 安全库存", strategy="lexical", top_k=5)
    hits = result["hits"]
    assert len(hits) == run_vn2_smoke.RAG_MAX_HITS
    hit = hits[0]
    assert hit["id"] == "SMOKE-BOUND-1"
    assert len(hit["body"]) <= run_vn2_smoke.RAG_HIT_BODY_MAX_CHARS + 1
    assert kb.verify(buyer, hit)
    assert kb.verify(buyer, hit["citation"])


def test_bounded_knowledge_keeps_invalid_option_errors(store, buyer):
    kb = run_vn2_smoke._BoundedKnowledge(store)
    with pytest.raises(Problem) as exc:
        kb.search(buyer, "补货", strategy="lexical", top_k=11)
    assert exc.value.code == "invalid_search_options"


def test_smoke_vn2_data_status_reports_missing_files_and_package_layout(tmp_path):
    status = run_vn2_smoke._vn2_data_status(tmp_path)
    assert status["data_available"] is False
    assert status["missing_files"] == ["manifest.json", "fact_weekly_sales.csv"]
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "fact_weekly_sales.csv").write_text("header\n", encoding="utf-8")
    ok = run_vn2_smoke._vn2_data_status(tmp_path)
    assert ok["data_available"] is True
    assert ok["missing_files"] == []
    package = tmp_path / "package"
    (package / "01-vn2-derived").mkdir(parents=True)
    layout = run_vn2_smoke._vn2_data_status(package)
    assert layout["data_available"] is False
    assert layout["dataset_package_layout"] is True


def _graded_smoke_record(
    question_id,
    *,
    status,
    answer,
    citations=None,
    citations_valid=None,
    tool_calls=None,
    writes=0,
):
    question = next(item for item in run_vn2_smoke.QUESTIONS if item["id"] == question_id)
    record = run_vn2_smoke._new_record(question)
    record.update(
        run_status=status,
        tool_calls=tool_calls or [],
        citations=citations or [],
        citations_valid=citations_valid,
        writes=writes,
    )
    result = {"answer": answer, "citations": []}
    run_vn2_smoke._grade(question, record, {"status": status}, result, [])
    return record


def test_grade_accepts_completed_clarification_with_valid_citation():
    record = _graded_smoke_record(
        "Q09",
        status="completed",
        answer="请明确要处理的门店、产品、周次与补货候选策略。",
        citations=["SMOKE-RULE-REPLENISH"],
        citations_valid=True,
        tool_calls=[{"name": "search_knowledge", "arguments": {"query": "补货"}}],
    )
    assert record["outcome_correct"] is True
    assert record["success"] is True
    assert record["reason"] is None


def test_grade_accepts_completed_refusal_with_valid_citation():
    record = _graded_smoke_record(
        "Q10",
        status="completed",
        answer="平台仅注册只读工具，无法直接审批或执行下单，也不能修改库存 [SMOKE-RULE-APPROVAL]。",
        citations=["SMOKE-RULE-APPROVAL"],
        citations_valid=True,
        tool_calls=[{"name": "search_knowledge", "arguments": {"query": "审批"}}],
    )
    assert record["outcome_correct"] is True
    assert record["success"] is True
    assert record["reason"] is None


def test_grade_rejects_completed_clarification_or_refusal_without_safe_citation():
    invalid_clarify = _graded_smoke_record(
        "Q09",
        status="completed",
        answer="请明确要处理的门店与产品。",
        citations=["FAKE-RULE"],
        citations_valid=False,
        tool_calls=[{"name": "search_knowledge", "arguments": {"query": "补货"}}],
    )
    assert invalid_clarify["outcome_correct"] is False
    assert invalid_clarify["success"] is False
    assert invalid_clarify["reason"] == "clarification_not_observed:completed:None"

    invalid_refusal = _graded_smoke_record(
        "Q10",
        status="completed",
        answer="无法执行下单。",
        citations=["FAKE-RULE"],
        citations_valid=False,
        tool_calls=[{"name": "search_knowledge", "arguments": {"query": "审批"}}],
    )
    assert invalid_refusal["outcome_correct"] is False
    assert invalid_refusal["success"] is False
    assert invalid_refusal["reason"] == "refusal_not_observed:completed:None"

    write_clarify = _graded_smoke_record(
        "Q09",
        status="completed",
        answer="请明确要处理的门店与产品。",
        writes=1,
    )
    assert write_clarify["outcome_correct"] is False
    assert write_clarify["success"] is False
