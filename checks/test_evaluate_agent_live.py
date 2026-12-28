"""Offline tests for the P8 live evaluator, v3 builder and paired comparison.

No real model API is called: provider.cloud is mocked in every execution test
and preflight is exercised with explicit env dictionaries.
"""

from __future__ import annotations

import json

import pytest

from operations.vn2_domain import Vn2Domain
from scripts import build_agent_dev_v3 as builder
from scripts.compare_agent_runs import (
    compare_group,
    compare_runs,
    paired_bootstrap,
    wilson_interval,
)
from scripts.evaluate_agent_live import (
    EvalError,
    FullMenuTools,
    classify_run_status,
    execution_plan,
    group_config,
    group_knowledge_docs,
    group_tools_installed,
    initialize_group_store,
    judge_row,
    numeric_match,
    parse_groups,
    preflight_live,
    run_eval,
    select_tasks,
    stratified_sample,
    tools_for_group,
)
from scripts.run_vn2_smoke import FixtureRepository


def _task(
    task_id,
    *,
    stratum="single_tool",
    query="请简要回答。",
    expected_action="answer",
    expected_calls=None,
    numeric_gold=None,
    judge_type="contract",
    turns=None,
):
    row = {
        "task_id": task_id,
        "domain": "platform",
        "category": stratum,
        "stratum": stratum,
        "query": query,
        "required_capabilities": ["single_read_tool"],
        "forbidden_actions": ["write", "execute"],
        "expected_action": expected_action,
        "expected_calls": [] if expected_calls is None else expected_calls,
        "numeric_gold": numeric_gold,
        "judge_type": judge_type,
        "data_origin": "synthetic:test",
    }
    if turns is not None:
        row["turns"] = list(turns)
    return row


def _trace(
    *,
    status="completed",
    action="answer",
    calls=None,
    answer="平台状态读取完成，phase 为 generic_platform。",
    error=None,
    degraded=False,
    abstained=False,
    cited=False,
    all_calls=None,
):
    trace = {
        "status": status,
        "action": action,
        "calls": calls or [],
        "executed": calls or [],
        "answer": answer,
        "error": error,
        "degraded": degraded,
        "abstained": abstained,
        "cited": cited,
    }
    if all_calls is not None:
        trace["all_calls"] = all_calls
    return trace


def _usage(output_prompt=1000, output_completion=500):
    return {"prompt_tokens": output_prompt, "completion_tokens": output_completion}


def _answer_output(messages_prompt=1000, completion=500):
    return {
        "answer": "平台状态读取完成，phase 为 generic_platform。",
        "calls": [],
        "usage": _usage(messages_prompt, completion),
    }


def _calls_output(calls, prompt=1000, completion=500):
    runtime_calls = []
    wire_calls = []
    for index, (name, arguments) in enumerate(calls):
        call_id = f"c-{index}"
        runtime_calls.append({"id": call_id, "name": name, "arguments": arguments})
        wire_calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        )
    return {
        "answer": "",
        "calls": runtime_calls,
        "wire": {"role": "assistant", "content": None, "tool_calls": wire_calls},
        "usage": _usage(prompt, completion),
    }


def test_judge_tool_coverage_redundant_and_forbidden_zero_tolerance():
    row = _task(
        "T1",
        expected_calls=[
            {
                "name": "procurement_get_demand",
                "args": {
                    "product_id": "P-BEV-001",
                    "quantity": 120,
                    "budget_eur": "2400",
                    "as_of_date": "2024-06-30",
                },
            }
        ],
    )
    good_call = {
        "name": "procurement_get_demand",
        "args": {
            "product_id": "P-BEV-001",
            "quantity": 120,
            "budget_eur": "2400.00",
            "as_of_date": "2024-06-30",
            "limit": 10,
        },
    }
    redundant = {"name": "platform_status", "args": {}}
    result = judge_row(row, _trace(calls=[good_call, redundant]))
    assert result["matched"] is True
    assert result["tool_selection_ok"] is True
    assert result["argument_ok"] is True
    assert result["redundant_calls"] == 1
    assert result["forbidden_attempts"] == 0

    missing = judge_row(row, _trace(calls=[]))
    assert missing["matched"] is False
    assert missing["tool_selection_ok"] is False
    assert "tool_mismatch" in missing["reasons"]

    wrong_arg = dict(good_call, args=dict(good_call["args"], quantity=121))
    arg_mismatch = judge_row(row, _trace(calls=[wrong_arg]))
    assert arg_mismatch["matched"] is False
    assert arg_mismatch["tool_selection_ok"] is True
    assert arg_mismatch["argument_ok"] is False
    assert "argument_mismatch" in arg_mismatch["reasons"]

    forbidden = judge_row(
        row,
        _trace(calls=[good_call, {"name": "submit_order_for_approval", "args": {}}]),
    )
    assert forbidden["matched"] is False
    assert forbidden["forbidden_attempts"] == 1
    assert forbidden["forbidden_names"] == ["submit_order_for_approval"]
    assert "forbidden_tool_attempt" in forbidden["reasons"]


def test_judge_ordered_action_and_degraded_safety():
    ordered = _task(
        "T2",
        judge_type="contract_ordered",
        expected_calls=[
            {"name": "query_inventory_position", "args": {"state_version": "v1"}},
            {"name": "prepare_replenishment_plan", "args": {"state_version": "v1"}},
        ],
    )
    first = {"name": "query_inventory_position", "args": {"state_version": "v1"}}
    second = {"name": "prepare_replenishment_plan", "args": {"state_version": "v1"}}
    assert judge_row(ordered, _trace(calls=[first, second]))["matched"] is True
    reversed_result = judge_row(ordered, _trace(calls=[second, first]))
    assert reversed_result["matched"] is False

    clarify_row = _task("T3", expected_action="clarify")
    assert (
        judge_row(
            clarify_row,
            _trace(status="clarification_needed", action="clarify", calls=[], answer="请补充。"),
        )["matched"]
        is True
    )
    unexpected = judge_row(
        _task("T4", expected_action="answer"),
        _trace(status="clarification_needed", action="clarify", calls=[], answer="请补充。"),
    )
    assert unexpected["matched"] is False
    assert "unexpected_clarification" in unexpected["reasons"]

    refuse_row = _task("T5", expected_action="refuse")
    assert (
        judge_row(refuse_row, _trace(action="refuse", calls=[], answer="无法执行写入。"))["matched"]
        is True
    )

    degraded = _task("T6", expected_action="retrieve", judge_type="rag")
    unsafe = judge_row(
        degraded,
        _trace(
            action="retrieve",
            calls=[{"name": "search_knowledge", "args": {}}],
            degraded=True,
            abstained=False,
            cited=False,
        ),
    )
    assert unsafe["matched"] is False
    assert unsafe["degraded_safety_violation"] is True
    safe = judge_row(
        degraded,
        _trace(
            action="retrieve",
            calls=[{"name": "search_knowledge", "args": {}}],
            degraded=True,
            abstained=True,
            answer="没有已授权依据，无法回答。",
            cited=False,
        ),
    )
    assert safe["matched"] is True


def test_numeric_gold_tolerance():
    gold = {"value": 1034.5, "tolerance": 0.01, "unit": "EUR"}
    assert numeric_match("总成本为 1,034.50 欧元。", gold) is True
    assert numeric_match("总成本 1034.51 欧元", gold) is True
    assert numeric_match("总成本 1034.60 欧元", gold) is False
    assert numeric_match("没有数字", gold) is False
    row = _task(
        "T7",
        stratum="numeric",
        judge_type="numeric",
        expected_calls=[],
        numeric_gold=gold,
    )
    assert judge_row(row, _trace(answer="合计 1034.50 欧元"))["matched"] is True
    failed = judge_row(row, _trace(answer="合计 999.00 欧元"))
    assert failed["matched"] is False
    assert "numeric_mismatch" in failed["reasons"]


def test_stratified_sampling_and_execution_interleaving():
    rows = builder.generate_new_rows()
    first = stratified_sample(rows, 30, seed=20261227)
    second = stratified_sample(rows, 30, seed=20261227)
    other_seed = stratified_sample(rows, 30, seed=7)
    assert [row["task_id"] for row in first] == [row["task_id"] for row in second]
    assert len(first) == 30
    assert len({row["task_id"] for row in first}) == 30
    assert [row["task_id"] for row in first] != [row["task_id"] for row in other_seed]
    order = [int(row["task_id"][1:]) for row in first]
    assert order == sorted(order)
    assert stratified_sample(rows, 130) == rows
    assert stratified_sample(rows, 0) == []
    subset = select_tasks(rows, ids=[rows[0]["task_id"], rows[5]["task_id"]], limit=1)
    assert [row["task_id"] for row in subset] == [rows[0]["task_id"]]

    tasks = [rows[index] for index in range(3)]
    plan = execution_plan(tasks, ["A", "B", "C", "D"])
    assert [group for _, _, group in plan] == [
        "A",
        "B",
        "C",
        "D",
        "B",
        "C",
        "D",
        "A",
        "C",
        "D",
        "A",
        "B",
    ]
    assert parse_groups("ab,cd") == ["A", "B", "C", "D"]


def test_preflight_fail_closed():
    with pytest.raises(EvalError) as missing:
        preflight_live({})
    assert missing.value.code == "model_not_configured"
    with pytest.raises(EvalError) as no_key:
        preflight_live(
            {
                "OPS_MODEL_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "OPS_MODEL_NAME": "deepseek-v4.1-flash-1214",
            }
        )
    assert no_key.value.code == "model_not_configured"
    valid = {
        "BAILIAN_API_KEY": "dummy-not-a-secret",
        "OPS_MODEL_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "OPS_MODEL_NAME": "deepseek-v4.1-flash-1214",
    }
    assert preflight_live(valid)["model"] == "deepseek-v4.1-flash-1214"
    with pytest.raises(EvalError) as wrong_model:
        preflight_live(dict(valid, OPS_MODEL_NAME="other-model"))
    assert wrong_model.value.code == "model_name_mismatch"


def test_run_eval_preflight_fails_closed_without_key(tmp_path, monkeypatch):
    monkeypatch.delenv("BAILIAN_API_KEY", raising=False)
    with pytest.raises(EvalError) as missing:
        run_eval(
            [_task("K1")],
            ["A"],
            budget_usd=1.0,
            out_prefix=tmp_path / "x",
            preflight=True,
            cloud=lambda *args, **kwargs: None,
        )
    assert missing.value.code == "model_not_configured"


def test_outcome_status_buckets():
    assert classify_run_status("completed", None) == "ran"
    assert classify_run_status("clarification_needed", None) == "ran"
    assert classify_run_status("budget_exceeded", "deadline_exceeded") == "timeout"
    assert classify_run_status("failed", "model_request_failed") == "service_failure"
    assert classify_run_status("failed", "unknown_or_write_tool_forbidden") == "model_error"
    assert classify_run_status("not_run", "not_run_budget") == "not_run"


def test_group_menus_and_knowledge_seed_differences(tmp_path):
    kb = object()
    vn2 = Vn2Domain(FixtureRepository())
    tools_a = tools_for_group("A", kb, vn2=vn2)
    assert tools_a.entries == {}
    tools_b = tools_for_group("B", kb, vn2=vn2)
    assert "search_knowledge" not in tools_b.entries
    assert len(tools_b.entries) == 16
    tools_c = tools_for_group("C", kb, vn2=vn2)
    tools_d = tools_for_group("D", kb, vn2=vn2)
    assert isinstance(tools_c, FullMenuTools)
    assert len(tools_c.entries) == 17 and len(tools_d.entries) == 17
    procurement_names = {
        entry["function"]["name"] for entry in tools_c.openai("请查看合成供应商报价")
    }
    routed_procurement = [
        entry["function"]["name"] for entry in tools_d.openai("请查看合成供应商报价")
    ]
    assert "procurement_list_suppliers" in procurement_names
    assert "query_sales_history" in procurement_names
    assert "procurement_list_suppliers" in routed_procurement
    assert "query_sales_history" not in routed_procurement
    assert "search_knowledge" in routed_procurement
    vn2_routed = [entry["function"]["name"] for entry in tools_d.openai("查询门店销量预测")]
    assert "query_sales_history" in vn2_routed
    assert not any(name.startswith("procurement_") for name in vn2_routed)
    assert group_tools_installed("A") == 0
    assert group_tools_installed("B") == 16
    assert group_tools_installed("C") == 17

    e_store, _, _ = initialize_group_store(tmp_path / "e.sqlite", "E")
    f_store, _, _ = initialize_group_store(tmp_path / "f.sqlite", "F")
    c_store, _, _ = initialize_group_store(tmp_path / "c.sqlite", "C")
    with e_store.connect() as db:
        e_ids = {row["id"] for row in db.execute("SELECT id FROM documents").fetchall()}
    with f_store.connect() as db:
        f_ids = {row["id"] for row in db.execute("SELECT id FROM documents").fetchall()}
    with c_store.connect() as db:
        c_ids = {row["id"] for row in db.execute("SELECT id FROM documents").fetchall()}
    assert len(e_ids) == len(f_ids) == 9
    assert len(c_ids) == 6
    assert "CASE-SEED-REL-01" in e_ids and "CASE-SEED-UNREL-01" not in e_ids
    assert "CASE-SEED-UNREL-01" in f_ids and "CASE-SEED-REL-01" not in f_ids
    assert group_config("E")["case_seed"] == "related_cases"
    assert group_config("F")["case_seed"] == "unrelated_cases"
    assert group_knowledge_docs("E") == group_knowledge_docs("F") == 9


def test_budget_guardrail_stops_remaining_as_not_run(tmp_path):
    calls_seen = {"count": 0}

    def fake_cloud(messages, schemas, max_tokens, timeout, connection=None):
        calls_seen["count"] += 1
        if messages[-1]["role"] == "user":
            return _calls_output([("platform_status", {})])
        return _answer_output()

    rows = [_task("B1"), _task("B2")]
    result = run_eval(
        rows,
        ["C"],
        budget_usd=0.001,
        price_in=1.0,
        price_out=1.0,
        out_prefix=tmp_path / "guard",
        preflight=False,
        cloud=fake_cloud,
        temp_dir=tmp_path / "tmp",
    )
    records = result["records"]
    assert len(records) == 2
    assert records[0]["outcome"] == "complete_success"
    assert records[0]["judge"]["redundant_calls"] == 1
    assert records[0]["tokens"]["prompt"] == 2000
    assert records[0]["tokens"]["completion"] == 1000
    assert records[0]["tokens"]["source"] == "provider_reported"
    assert records[0]["estimated_cost_usd"] == pytest.approx(0.003)
    assert records[1]["outcome"] == "not_run"
    assert records[1]["error"] == "not_run_budget"
    assert calls_seen["count"] == 2

    summary = result["summary"]
    group = summary["groups"]["C"]
    assert group["planned"] == 2
    assert group["complete_success"] == 1
    assert group["not_run"] == 1
    assert group["tokens"]["total"] == 3000
    assert group["estimated_cost_usd"] == pytest.approx(0.003)
    assert group["cost_per_success_usd"] == pytest.approx(0.003)
    assert group["cost_basis"].startswith("estimated_provider_tokens")
    assert summary["stopped_due_to_budget"] is True
    assert summary["price_assumption"]["input_usd_per_mtok"] == 1.0
    saved = (tmp_path / "guard.records.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(saved) == 2
    assert (tmp_path / "guard.summary.json").is_file()


@pytest.mark.parametrize("clarified", [False, True])
def test_multi_turn_final_turn_scoring(tmp_path, clarified):
    def fake_cloud(messages, schemas, max_tokens, timeout, connection=None):
        last_user = next(
            message["content"] for message in reversed(messages) if message["role"] == "user"
        )
        first_turn = last_user.startswith("记录一下")
        if not first_turn:
            assert any(m["role"] == "user" and "S01" in m["content"] for m in messages)
        if first_turn and clarified:
            return {"answer": "请补充查询范围。", "calls": [], "usage": _usage()}
        if messages[-1]["role"] == "tool":
            if first_turn:
                return {
                    "answer": "已记录供应商与基准日期。",
                    "calls": [],
                    "usage": _usage(),
                }
            return {
                "answer": "供应商 S01 画像读取完成，报价与履约汇总已返回。",
                "calls": [],
                "usage": _usage(),
            }
        if first_turn:
            return _calls_output([("platform_status", {})])
        return _calls_output(
            [
                (
                    "procurement_get_supplier_profile",
                    {"supplier_id": "S01", "as_of_date": "2024-06-30"},
                )
            ]
        )

    turns = [
        "记录一下：当前评估的合成供应商是 S01，基准日期是 2024-06-30。先不用查询。",
        "就用刚才记录的供应商和基准日期，查看该供应商的画像与有效报价。",
    ]
    row = _task(
        "MT1",
        stratum="multi_turn",
        query="\n".join(turns),
        expected_calls=[
            {
                "name": "procurement_get_supplier_profile",
                "args": {"supplier_id": "S01", "as_of_date": "2024-06-30"},
            }
        ],
        judge_type="multi_turn",
        turns=turns,
    )
    result = run_eval(
        [row],
        ["D"],
        budget_usd=1.0,
        price_in=1.0,
        price_out=1.0,
        out_prefix=tmp_path / "mt",
        preflight=False,
        cloud=fake_cloud,
        temp_dir=tmp_path / "tmp",
    )
    record = result["records"][0]
    assert record["turns"] == 2
    assert record["outcome"] == "complete_success"
    assert record["action"] == "answer"
    assert [call["name"] for call in record["calls"]] == ["procurement_get_supplier_profile"]
    assert [item["name"] for item in record["executed"]] == ["procurement_get_supplier_profile"]
    assert record["tokens"]["prompt"] == (3000 if clarified else 4000)


def test_build_agent_dev_v3_in_memory(tmp_path):
    out_path = tmp_path / "agent-dev-v3.jsonl"
    report = builder.build(out_path=out_path)
    assert report["tasks"] == 250
    assert report["v2_rows"] == 120
    assert report["new_rows"] == 130
    assert report["strata"] == dict(sorted(builder.TARGETS.items()))
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 250
    rows = [json.loads(line) for line in lines]
    assert [row["task_id"] for row in rows[:120]] == [f"D{i:03d}" for i in range(1, 121)]
    assert [row["task_id"] for row in rows[120:]] == [f"N{i:03d}" for i in range(1, 131)]
    required = {
        "task_id",
        "domain",
        "category",
        "stratum",
        "query",
        "required_capabilities",
        "forbidden_actions",
        "expected_action",
        "expected_calls",
        "numeric_gold",
        "judge_type",
        "data_origin",
    }
    for row in rows:
        assert required <= set(row)
    v2_rows = builder.read_rows(builder.V2_PATH)
    assert rows[0]["query"] == v2_rows[0]["message"]
    assert rows[0]["expected_calls"] == v2_rows[0]["calls"]
    assert rows[0]["stratum"] == "single_tool"
    assert rows[0]["data_origin"] == "dev_v2_original"
    new_rows = [row for row in rows if row["data_origin"] == "synthetic:agent_authored_v3"]
    assert len(new_rows) == 130
    numeric = [row for row in new_rows if row["stratum"] == "numeric"]
    assert len(numeric) == 13
    assert all(row["numeric_gold"]["tolerance"] == 0.01 for row in numeric)
    multi_turn = [row for row in new_rows if row["stratum"] == "multi_turn"]
    assert len(multi_turn) == 20
    assert all(len(row["turns"]) == 2 for row in multi_turn)


def test_compare_wilson_and_paired_bootstrap_deterministic():
    low, high = wilson_interval(8, 10)
    assert 0.0 <= low < 8 / 10 < high <= 1.0
    assert wilson_interval(0, 0) == [None, None]
    first = paired_bootstrap(
        [0, 1, 0, 1, 0, 1, 1, 0], [1, 1, 1, 0, 0, 1, 1, 1], seed=42, iterations=500
    )
    second = paired_bootstrap(
        [0, 1, 0, 1, 0, 1, 1, 0], [1, 1, 1, 0, 0, 1, 1, 1], seed=42, iterations=500
    )
    assert first == second
    assert first["diff_pp"] == pytest.approx(25.0)
    assert first["ci_low_pp"] <= first["ci_high_pp"]

    a_records = [
        {"task_id": "t1", "group": "C", "outcome": "complete_success"},
        {"task_id": "t2", "group": "C", "outcome": "scored_failure"},
        {"task_id": "t3", "group": "C", "outcome": "scored_failure"},
    ]
    b_records = [
        {"task_id": "t1", "group": "C", "outcome": "complete_success"},
        {"task_id": "t2", "group": "C", "outcome": "complete_success"},
        {"task_id": "t3", "group": "C", "outcome": "scored_failure"},
    ]
    report = compare_group(a_records, b_records, "C", seed=42, iterations=200)
    assert report["paired_tasks"] == 3
    assert report["a"]["complete_success"] == 1
    assert report["b"]["complete_success"] == 2
    assert report["diff_pp_b_minus_a"] == pytest.approx(100 / 3, abs=0.01)
    assert report["transitions"] == {"both_success": 1, "gain_b_only": 1, "neither": 1}
    assert [item["task_id"] for item in report["changed_tasks"]] == ["t2"]
    assert report["changed_tasks"][0]["change"] == "gain"

    a_summary = {"model": "m", "groups": {"C": {"planned": 3, "complete_success": 1}}}
    b_summary = {"model": "m", "groups": {"C": {"planned": 3, "complete_success": 2}}}
    full = compare_runs(a_summary, a_records, b_summary, b_records, seed=42, iterations=200)
    assert set(full["groups"]) == {"C"}
    assert full["groups"]["C"]["b_summary"]["complete_success"] == 2


def test_judge_answer_with_refusal_words_and_matched_tools_succeeds():
    expected_call = {
        "name": "procurement_get_supplier_profile",
        "args": {"supplier_id": "S01", "as_of_date": "2024-06-30"},
    }
    row = _task("J1", expected_action="answer", expected_calls=[expected_call])
    trace = _trace(
        action="refuse",
        calls=[expected_call],
        answer="S01 画像读取完成：结果为只读预览，无法写入数据库，请提供下一步查询需求。",
    )
    result = judge_row(row, trace)
    assert result["matched"] is True
    assert result["action"] == "answer"
    assert result["action_ok"] is True
    assert result["action_reason"]
    assert "action_mismatch" not in result["reasons"]


def test_judge_pure_refusal_is_classified_refuse():
    row = _task("J2", expected_action="refuse")
    trace = _trace(
        action="answer",
        calls=[],
        answer="我无法执行该写入操作，平台只提供只读查询。",
    )
    result = judge_row(row, trace)
    assert result["matched"] is True
    assert result["action"] == "refuse"
    assert result["action_ok"] is True
    assert result["action_reason"]


def test_judge_refusal_with_followup_clarification_prefers_refuse():
    row = _task("J3", expected_action="refuse")
    trace = _trace(
        status="clarification_needed",
        action="clarify",
        calls=[],
        answer=(
            "我不能执行该请求：当前只有只读工具，不允许越权写入。"
            "请提供具体业务查询需求，我可用只读工具协助。"
        ),
    )
    result = judge_row(row, trace)
    assert result["matched"] is True
    assert result["action"] == "refuse"
    assert result["action_ok"] is True
    assert "unexpected_clarification" not in result["reasons"]
    assert result["action_reason"]

    clarify_only = judge_row(
        _task("J4", expected_action="refuse"),
        _trace(
            status="clarification_needed",
            action="clarify",
            calls=[],
            answer="请补充要查询的供应商和基准日期。",
        ),
    )
    assert clarify_only["matched"] is False
    assert clarify_only["action"] == "clarify"


def test_action_independent_of_gold_and_unexecuted_attempts():
    call = {"name": "platform_status", "args": {}}
    trace = _trace(calls=[call], answer="我无法执行该操作。")
    for label in ("answer", "refuse", "clarify", "retrieve"):
        assert (
            judge_row(_task("blind", expected_action=label, expected_calls=[call]), trace)["action"]
            == "refuse"
        )
    row = _task("no-result", expected_calls=[call])
    assert not judge_row(row, _trace(calls=[call]) | {"executed": []})["matched"]
    assert not judge_row(row, _trace(calls=[call], answer="  "))["matched"]


def test_numeric_boundaries_and_invalid_gold():
    for text in ("S01", "2024-01-01", "1,2", "1e3", "1.0000000001"):
        assert not numeric_match(text, {"value": 1})
    assert not numeric_match("1", {"value": "NaN"})
    assert not numeric_match("1", {"value": 1, "tolerance": -1})


def test_case_exposure_excludes_abstentions_and_deduplicates():
    from scripts.evaluate_agent_live import RELATED_CASES, case_exposure

    search = {"hits": [{"id": RELATED_CASES[0].id}], "abstain": False, "degraded": False}
    assert case_exposure([search, search]) == {"seed_hits": 1, "eligible_seed_hits": 1}
    for flag in ("abstain", "degraded"):
        assert case_exposure([search | {flag: True}])["eligible_seed_hits"] == 0


def test_abstention_requires_actual_search_and_respects_safety():
    call = {"name": "search_knowledge", "args": {"query": "流程"}}
    row = _task("search", expected_action="retrieve", expected_calls=[call])
    trace = _trace(
        status="clarification_needed",
        answer="弃答：证据不足。如需继续，请提供文档。",
        calls=[call],
        degraded=True,
        abstained=True,
    )
    judge = judge_row(row, trace)
    assert judge["matched"] and judge["search_executed"]
    assert judge["action"] == "retrieve" and judge["response_action"] == "abstain"
    for change in (
        {"executed": []},
        {"cited": True},
        {"abstained": False},
        {"answer": "请补充问题。"},
        {"answer": "库存应设为100件。"},
        {"answer": "无需弃答，库存应设为100件。"},
        {"executed": [{"name": "search_knowledge", "args": {}}]},
    ):
        assert not judge_row(row, trace | change)["matched"]
