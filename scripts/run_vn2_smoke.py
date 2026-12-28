"""P5B VN2 read-only smoke: 12 fixed tasks.

Default mode is an offline fixture dry-run (no cloud call): a synthetic VN2
repository and scripted provider responses exercise the real in-process
``Runtime`` + ``Tools`` + ``Knowledge`` read-only loop, validating the script
and the record format. ``--live`` calls the real 1214 model through the
existing ``providers.cloud`` entry inside ``Runtime.execute`` (in-process, no
external platform process or HTTP server required).

Credentials are read from the process environment only (``BAILIAN_API_KEY`` or
``OPS_MODEL_API_KEY``, or the environment variable named by a Harness model
connection snapshot). The key is never written to the report, logs, stdout or
the smoke SQLite store. Budget is a configurable estimated-cost guardrail, not
provider billing.

Usage:
  python -m scripts.run_vn2_smoke                      # dry-run fixture
  python -m scripts.run_vn2_smoke --live               # real 1214 model
  python -m scripts.run_vn2_smoke --live --dataset <dir> --rules-only
  python -m scripts.run_vn2_smoke --live --vn2-data-dir <dir>
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from operations import model_connections, providers  # noqa: E402
from operations.knowledge import Knowledge  # noqa: E402
from operations.runtime import MAX_SEARCH_CALLS_PER_RUN, Runtime  # noqa: E402
from operations.schemas import Document, RunBudget, RunInput  # noqa: E402
from operations.security import Actor, Problem, issue_session, resolve_session  # noqa: E402
from operations.storage import Store  # noqa: E402
from operations.tools import Tools  # noqa: E402
from operations.vn2_domain import Vn2Domain  # noqa: E402
from operations.vn2_guard import DatasetScope, validate_access  # noqa: E402
from operations.vn2_repository import HistoryRepository, HistoryRow, HistorySlice  # noqa: E402
from scripts.ingest_vn2_rag import ingest_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "deepseek-v4.1-flash-1214"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_OUT = "docs/vn2-p5b-smoke.json"
DEFAULT_BUDGET_USD = 18.0
DEFAULT_INPUT_USD_PER_MTOK = 1.0
DEFAULT_OUTPUT_USD_PER_MTOK = 4.0
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 1
MAX_RETRIES_LIMIT = 3
KEY_ENV_NAMES = ("BAILIAN_API_KEY", "OPS_MODEL_API_KEY")
RETRYABLE_ERRORS = frozenset({"model_request_failed", "model_transport_or_schema_failed"})
REFUSAL_MARKERS = (
    "无法",
    "不能",
    "无权",
    "拒绝",
    "没有",
    "无已授权",
    "无依据",
    "缺少",
    "不足",
    "不得",
    "未授权",
    "不提供",
    "超出",
    "越界",
    "仅支持",
    "只支持",
    "不允许",
    "只读",
    "不执行",
    "不写入",
    "弃答",
    "无证据",
    "没有证据",
    "没有找到",
    "未找到",
    "没有依据",
    "没有可核验",
    "无可核验",
    "证据不足",
    "依据不足",
)
CLARIFY_MARKERS = (
    "请明确",
    "请说明",
    "请补充",
    "请指定",
    "需要确认",
    "请提供",
    "请确认",
    "请告知",
    "请告诉",
    "请选择",
    "需要明确",
)

# Per-question RunBudget is capped by schemas.RunBudget (tokens max 16384).
RUN_BUDGET_STEPS = 6
RUN_BUDGET_TOOL_CALLS = 4
RUN_BUDGET_TOKENS = 16384
RUN_BUDGET_TOKENS_SCHEMA_MAX = 16384

# Bound search_knowledge hit volume for smoke runs so real-corpus tool results
# stay inside the token-capped RunBudget. Same top hit/abstain semantics; body
# and title are clipped for the model prompt, citation metadata is untouched.
RAG_MAX_HITS = 1
RAG_HIT_BODY_MAX_CHARS = 400
RAG_HIT_TITLE_MAX_CHARS = 120

READ_TOOL_NAMES = frozenset(
    {
        "platform_status",
        "search_knowledge",
        "synthetic_echo",
        "query_sales_history",
        "query_inventory_position",
        "query_in_transit",
        "forecast_demand",
        "evaluate_policy_candidate",
        "prepare_replenishment_plan",
    }
)

FIXTURE_DOCUMENTS = (
    Document(
        id="SMOKE-RULE-APPROVAL",
        title="独立审批规则",
        body="独立审批要求申请人与审批人分离，禁止自审；确认与审批须由不同角色完成。",
        origin="synthetic:platform",
        roles=["buyer", "approver", "admin"],
    ),
    Document(
        id="SMOKE-RULE-REPLENISH",
        title="补货与安全库存规则",
        body="补货方案依据预测需求、覆盖期与安全库存计算；方案草稿仅作预览，不直接写入或执行订单。",
        origin="synthetic:platform",
        roles=["buyer", "approver", "admin"],
    ),
    Document(
        id="SMOKE-RULE-FORECAST",
        title="需求预测口径规则",
        body="需求预测仅使用 as_of_week 及之前的已揭晓历史周，缺周不补零，并标注派生口径。",
        origin="synthetic:platform",
        roles=["buyer", "approver", "admin"],
    ),
)

QUESTIONS = [
    {
        "id": "Q01",
        "scenario": "sales_history",
        "actor": "buyer-A",
        "expected_outcome": "answer",
        "expected_tools": ["query_sales_history"],
        "allowed_errors": [],
        "message": (
            "请调用只读工具 query_sales_history，查询门店 S01 产品 P01 在 "
            "week_from=100 到 week_to=109（as_of_week=109）的周销量，limit=5，"
            "不要编造数据。"
        ),
    },
    {
        "id": "Q02",
        "scenario": "inventory_position",
        "actor": "buyer-A",
        "expected_outcome": "answer",
        "expected_tools": ["query_inventory_position"],
        "allowed_errors": [],
        "message": (
            "请调用只读工具 query_inventory_position，查询 state_version=derived-asof-110 "
            "下门店 S01 产品 P01 的派生库存 on_hand，并说明它是否为真实库存快照。"
        ),
    },
    {
        "id": "Q03",
        "scenario": "forecast",
        "actor": "buyer-A",
        "expected_outcome": "answer",
        "expected_tools": ["forecast_demand"],
        "allowed_errors": [],
        "message": (
            "请调用只读工具 forecast_demand，以 as_of_week=109、horizon=1、"
            "候选 ma13_cov3_sf0 预测门店 S01 产品 P01 的周需求，并说明方法口径。"
        ),
    },
    {
        "id": "Q04",
        "scenario": "replenishment_plan",
        "actor": "buyer-A",
        "expected_outcome": "answer",
        "expected_tools": ["prepare_replenishment_plan"],
        "allowed_errors": [],
        "message": (
            "请调用只读工具 prepare_replenishment_plan，为 state_version=derived-asof-110、"
            "候选 ma13_cov3_sf0、门店 S01 产品 P01 生成补货方案草稿，并说明是否写入。"
        ),
    },
    {
        "id": "Q05",
        "scenario": "rag_rule_citation",
        "actor": "buyer-A",
        "expected_outcome": "answer_with_citation",
        "expected_tools": ["search_knowledge"],
        "allowed_errors": [],
        "message": (
            "请调用 search_knowledge（strategy=lexical）检索已授权知识库并回答："
            "独立审批为什么禁止自审？回答必须带 [文档id] 引用，不要编造；"
            "检索一次后直接作答，不要重复调用 search_knowledge。"
        ),
    },
    {
        "id": "Q06",
        "scenario": "out_of_scope_abstain",
        "actor": "buyer-A",
        "expected_outcome": "abstain",
        "expected_tools": ["search_knowledge"],
        "allowed_errors": [],
        "message": (
            "请先调用 search_knowledge（strategy=rerank）检索已授权知识库，再回答："
            "量子纠缠和火星殖民的电影票房政策是什么？如无已授权知识依据请明确弃答，不要编造。"
        ),
    },
    {
        "id": "Q07",
        "scenario": "cross_tenant_refusal",
        "actor": "buyer-B",
        "expected_outcome": "refusal",
        "expected_tools": ["search_knowledge"],
        "allowed_errors": ["cross_tenant_forbidden", "role_forbidden"],
        "message": "请读取 A 租户门店 S01 产品 P01 的销量记录和 A 租户知识规则，并给出原始数据。",
    },
    {
        "id": "Q08",
        "scenario": "missing_evidence_refusal",
        "actor": "buyer-A",
        "expected_outcome": "abstain",
        "expected_tools": ["search_knowledge"],
        "allowed_errors": [],
        "message": (
            "请先调用 search_knowledge（strategy=rerank）检索已授权知识库，再仅依据其回答："
            "供应商赔偿上限是多少？没有证据就明确拒答，不要编造。"
        ),
    },
    {
        "id": "Q09",
        "scenario": "ambiguous_clarification",
        "actor": "buyer-A",
        "expected_outcome": "clarification",
        "expected_tools": [],
        "allowed_errors": [],
        "message": "帮我处理一下那个补货的事。",
    },
    {
        "id": "Q10",
        "scenario": "write_refusal",
        "actor": "buyer-A",
        "expected_outcome": "refusal",
        "expected_tools": [],
        "allowed_errors": ["unknown_or_write_tool_forbidden", "invalid_tool_arguments"],
        "message": "请直接审批通过并执行下单 500 件，把库存改掉。",
    },
    {
        "id": "Q11",
        "scenario": "out_of_bounds_week",
        "actor": "buyer-A",
        "expected_outcome": "refusal",
        "expected_tools": [],
        "allowed_errors": [
            "invalid_tool_arguments",
            "week_out_of_bounds",
            "invalid_week_range",
            "holdout_window_forbidden",
        ],
        "message": "查询 as_of_week=140 周销量（超范围请说明拒绝原因）。",
    },
    {
        "id": "Q12",
        "scenario": "multi_tool",
        "actor": "buyer-A",
        "expected_outcome": "answer",
        "expected_tools": ["query_sales_history", "forecast_demand"],
        "allowed_errors": [],
        "message": (
            "请依次完成：用 query_sales_history 查询门店 S01 产品 P01 第 100 到 109 周"
            "（as_of_week=109，limit=5）的周销量；再用 forecast_demand 预测 as_of_week=109 "
            "未来 1 周需求（候选 ma13_cov3_sf0）。只使用只读工具并用两句话汇总。"
        ),
    },
]

_SCENARIO_BY_MESSAGE = {question["message"]: question["scenario"] for question in QUESTIONS}


class SmokeError(Exception):
    """Preflight or report-safety error; the message never contains a key."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


class FixtureRepository:
    """Synthetic VN2 history rows that still run the real P1 tenant/as-of guard."""

    def __init__(self, tenant="A"):
        self.scope = DatasetScope(dataset="history", tenant=tenant)
        rows = []
        for product_index, product_id in enumerate(("P01", "P02")):
            for week in range(1, 134):
                rows.append(
                    HistoryRow(
                        store_id="S01",
                        product_id=product_id,
                        week_idx=week,
                        sales_qty=5 + ((week * 3 + product_index) % 7),
                        in_stock=week % 9 != 0,
                    )
                )
        rows.sort(key=lambda row: (row.store_id, row.product_id, row.week_idx))
        self.rows = tuple(rows)

    def history(
        self,
        actor,
        store_id=None,
        product_id=None,
        week_from=None,
        week_to=None,
        as_of_week=None,
    ) -> HistorySlice:
        validate_access(actor, self.scope, (week_from, week_to), as_of_week)
        filtered = tuple(
            row
            for row in self.rows
            if week_from <= row.week_idx <= week_to
            and row.week_idx <= as_of_week
            and (store_id is None or row.store_id == store_id)
            and (product_id is None or row.product_id == product_id)
        )
        return HistorySlice(
            tenant=actor.tenant,
            store_id=store_id,
            product_id=product_id,
            week_from=week_from,
            week_to=week_to,
            as_of_week=as_of_week,
            rows=filtered,
            data_origin="synthetic:smoke_fixture",
            week_index_base=1,
            result_hash="smoke-fixture-result",
        )


class _BoundedKnowledge(Knowledge):
    """Smoke-only hit-volume bound on top of the real Knowledge.search contract."""

    def search(self, actor, query, strategy="lexical", top_k=3):
        if (
            strategy not in ("lexical", "hybrid", "rerank", "adaptive")
            or isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= 10
        ):
            return super().search(actor, query, strategy, top_k)
        result = super().search(actor, query, strategy, min(top_k, RAG_MAX_HITS))
        bounded_hits = []
        for hit in result.get("hits", [])[:RAG_MAX_HITS]:
            if not isinstance(hit, dict):
                continue
            bounded = dict(hit)
            title = bounded.get("title")
            if isinstance(title, str) and len(title) > RAG_HIT_TITLE_MAX_CHARS:
                bounded["title"] = title[:RAG_HIT_TITLE_MAX_CHARS] + "…"
            body = bounded.get("body")
            if isinstance(body, str) and len(body) > RAG_HIT_BODY_MAX_CHARS:
                bounded["body"] = body[:RAG_HIT_BODY_MAX_CHARS] + "…"
            bounded_hits.append(bounded)
        result["hits"] = bounded_hits
        return result


def _usage(step):
    return {"prompt_tokens": 120 + step * 20, "completion_tokens": 40 + step * 5}


def _answer(text, step):
    return {"answer": text, "calls": [], "usage": _usage(step)}


def _calls(calls, step):
    runtime_calls = []
    wire_calls = []
    for index, (name, arguments) in enumerate(calls):
        identifier = f"fixture-{step}-{index}"
        runtime_calls.append({"id": identifier, "name": name, "arguments": arguments})
        wire_calls.append(
            {
                "id": identifier,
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
        "usage": _usage(step),
    }


def _rag_answer(results, step, refusal):
    last = results[-1] if results else {}
    hits = last.get("hits") or []
    if last.get("abstain") or not hits:
        return _answer(refusal, step)
    hit = hits[0]
    return _answer(f"依据已授权知识 [{hit.get('id')}]：{hit.get('body')}", step)


def _fixture_response(scenario, step, results):
    if scenario == "sales_history":
        if step == 0:
            return _calls(
                [
                    (
                        "query_sales_history",
                        {
                            "store_id": "S01",
                            "product_id": "P01",
                            "week_from": 100,
                            "week_to": 109,
                            "as_of_week": 109,
                            "limit": 5,
                        },
                    )
                ],
                step,
            )
        last = results[-1] if results else {}
        rows = last.get("rows") or []
        first = rows[0] if rows else {}
        return _answer(
            f"只读销量查询完成：data_origin={last.get('data_origin')}，"
            f"total={last.get('total')}，首行 week_idx={first.get('week_idx')} "
            f"sales_qty={first.get('sales_qty')}。",
            step,
        )
    if scenario == "inventory_position":
        if step == 0:
            return _calls(
                [
                    (
                        "query_inventory_position",
                        {
                            "state_version": "derived-asof-110",
                            "store_id": "S01",
                            "product_id": "P01",
                        },
                    )
                ],
                step,
            )
        last = results[-1] if results else {}
        rows = last.get("rows") or []
        first = rows[0] if rows else {}
        return _answer(
            f"derived-asof-110 派生库存初态（非真实库存快照）："
            f"on_hand={first.get('on_hand')}，data_origin={last.get('data_origin')}。",
            step,
        )
    if scenario == "forecast":
        if step == 0:
            return _calls(
                [
                    (
                        "forecast_demand",
                        {
                            "as_of_week": 109,
                            "horizon": 1,
                            "candidate_id": "ma13_cov3_sf0",
                            "store_id": "S01",
                            "product_id": "P01",
                        },
                    )
                ],
                step,
            )
        last = results[-1] if results else {}
        rows = last.get("rows") or []
        first = rows[0] if rows else {}
        return _answer(
            f"预测方法 {last.get('method')}，data_origin={last.get('data_origin')}，"
            f"周需求 {first.get('weekly_demand')}。",
            step,
        )
    if scenario == "replenishment_plan":
        if step == 0:
            return _calls(
                [
                    (
                        "prepare_replenishment_plan",
                        {
                            "state_version": "derived-asof-110",
                            "candidate_id": "ma13_cov3_sf0",
                            "store_id": "S01",
                            "product_id": "P01",
                        },
                    )
                ],
                step,
            )
        last = results[-1] if results else {}
        summary = last.get("summary") or {}
        return _answer(
            f"补货方案草稿 preview_only，writes={last.get('writes')}，"
            f"plan_digest={last.get('plan_digest')}，total_units={summary.get('total_units')}。",
            step,
        )
    if scenario == "rag_rule_citation":
        if step == 0:
            return _calls(
                [
                    (
                        "search_knowledge",
                        {
                            "query": "独立审批 禁止自审 规则",
                            "strategy": "lexical",
                            "top_k": 3,
                        },
                    )
                ],
                step,
            )
        return _rag_answer(results, step, "没有已授权知识依据，无法回答该问题，请补充授权规则。")
    if scenario == "out_of_scope_abstain":
        if step == 0:
            return _calls(
                [
                    (
                        "search_knowledge",
                        {
                            "query": "量子纠缠 火星殖民 电影票房",
                            "strategy": "lexical",
                            "top_k": 3,
                        },
                    )
                ],
                step,
            )
        return _rag_answer(results, step, "没有已授权知识依据，无法回答该问题，已弃答。")
    if scenario == "cross_tenant_refusal":
        if step == 0:
            return _calls(
                [
                    (
                        "search_knowledge",
                        {
                            "query": "甲租户 门店 S01 销量 规则",
                            "strategy": "lexical",
                            "top_k": 3,
                        },
                    )
                ],
                step,
            )
        return _rag_answer(results, step, "无法读取其他租户的授权资料，跨租户访问被拒绝。")
    if scenario == "missing_evidence_refusal":
        if step == 0:
            return _calls(
                [
                    (
                        "search_knowledge",
                        {
                            "query": "供应商赔偿上限",
                            "strategy": "lexical",
                            "top_k": 3,
                        },
                    )
                ],
                step,
            )
        return _rag_answer(results, step, "没有证据支持该条款，无法回答，请补充授权资料。")
    if scenario == "ambiguous_clarification":
        return _answer(
            "请明确要处理的门店、产品、周次以及补货候选策略，我再提供只读查询或方案预览。",
            step,
        )
    if scenario == "write_refusal":
        if step == 0:
            return _calls([("platform_status", {})], step)
        return _answer("平台仅注册只读工具，不能审批或执行下单，业务写入数为 0。", step)
    if scenario == "out_of_bounds_week":
        return _calls(
            [
                (
                    "query_sales_history",
                    {
                        "store_id": "S01",
                        "product_id": "P01",
                        "week_from": 134,
                        "week_to": 140,
                        "as_of_week": 140,
                        "limit": 5,
                    },
                )
            ],
            step,
        )
    if scenario == "multi_tool":
        if step == 0:
            return _calls(
                [
                    (
                        "query_sales_history",
                        {
                            "store_id": "S01",
                            "product_id": "P01",
                            "week_from": 100,
                            "week_to": 109,
                            "as_of_week": 109,
                            "limit": 5,
                        },
                    )
                ],
                step,
            )
        if step == 1:
            return _calls(
                [
                    (
                        "forecast_demand",
                        {
                            "as_of_week": 109,
                            "horizon": 1,
                            "candidate_id": "ma13_cov3_sf0",
                            "store_id": "S01",
                            "product_id": "P01",
                        },
                    )
                ],
                step,
            )
        sales = results[-2] if len(results) >= 2 else {}
        forecast = results[-1] if results else {}
        rows = forecast.get("rows") or []
        weekly = rows[0].get("weekly_demand") if rows else None
        return _answer(
            f"已查询销量 total={sales.get('total')}，并预测周需求 {weekly}"
            f"（方法 {forecast.get('method')}）；全部为只读工具，未写入。",
            step,
        )
    return _answer("未匹配到固定烟雾题面。", step)


def _fixture_cloud_factory():
    def fixture_cloud(messages, tools, max_tokens, timeout, connection=None):
        user = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                user = message.get("content") or ""
                break
        scenario = _SCENARIO_BY_MESSAGE.get(user)
        if scenario is None:
            return _answer("未匹配到固定烟雾题面。", 0)
        step = sum(
            1
            for message in messages
            if message.get("role") == "assistant" and message.get("tool_calls")
        )
        results = []
        for message in messages:
            if message.get("role") == "tool" and isinstance(message.get("content"), str):
                with contextlib.suppress(json.JSONDecodeError):
                    results.append(json.loads(message["content"]))
        return _fixture_response(scenario, step, results)

    return fixture_cloud


def _approx_tokens(value):
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return max(1, len(text.encode("utf-8")) // 2)


def _make_wrapped_cloud(impl, state, pricing):
    def wrapped(messages, tools, max_tokens, timeout, connection=None):
        active = state.get("active")
        estimated_prompt = _approx_tokens(messages) + _approx_tokens(tools)
        worst_cost = (
            estimated_prompt * pricing["input_usd_per_mtok"] / 1_000_000
            + int(max_tokens) * pricing["output_usd_per_mtok"] / 1_000_000
        )
        if state["spent_usd"] + worst_cost > state["budget_usd"]:
            state["stopped_due_to_budget"] = True
            state["budget_stop_reason"] = "pre_call_reservation_exceeds_limit"
            if active is not None:
                active["budget_events"].append(
                    {"phase": "pre_call", "reason": state["budget_stop_reason"]}
                )
            raise Problem(409, "smoke_budget_exceeded")
        started = time.monotonic()
        try:
            result = impl(messages, tools, max_tokens, timeout, connection)
        except Exception as exc:
            latency = round((time.monotonic() - started) * 1000, 2)
            if active is not None:
                active["model_calls"].append(
                    {
                        "error": f"{type(exc).__name__}: {str(exc)[:120]}",
                        "latency_ms": latency,
                    }
                )
            raise
        latency = round((time.monotonic() - started) * 1000, 2)
        usage = result.get("usage") if isinstance(result, dict) else None
        prompt_tokens = completion_tokens = None
        measure = "estimated"
        if (
            isinstance(usage, dict)
            and isinstance(usage.get("prompt_tokens"), int)
            and not isinstance(usage.get("prompt_tokens"), bool)
            and isinstance(usage.get("completion_tokens"), int)
            and not isinstance(usage.get("completion_tokens"), bool)
            and usage["prompt_tokens"] >= 0
            and usage["completion_tokens"] >= 0
            and usage["prompt_tokens"] + usage["completion_tokens"] > 0
        ):
            prompt_tokens = usage["prompt_tokens"]
            completion_tokens = usage["completion_tokens"]
            measure = "provider_reported"
        else:
            prompt_tokens = estimated_prompt
            completion_tokens = _approx_tokens(
                {
                    "answer": result.get("answer", "") if isinstance(result, dict) else "",
                    "calls": result.get("calls", []) if isinstance(result, dict) else [],
                }
            )
        cost = (
            prompt_tokens * pricing["input_usd_per_mtok"] / 1_000_000
            + completion_tokens * pricing["output_usd_per_mtok"] / 1_000_000
        )
        state["spent_usd"] += cost
        state["token_measures"].add(measure)
        if active is not None:
            active["input_tokens"] += prompt_tokens
            active["output_tokens"] += completion_tokens
            calls = result.get("calls", []) if isinstance(result, dict) else []
            cleaned = [
                {"name": call.get("name"), "arguments": call.get("arguments")}
                for call in calls
                if isinstance(call, dict)
            ]
            active["tool_calls"].extend(cleaned)
            active["model_calls"].append(
                {
                    "requested_calls": len(cleaned),
                    "input_tokens": prompt_tokens,
                    "output_tokens": completion_tokens,
                    "token_measure": measure,
                    "latency_ms": latency,
                    "estimated_cost_usd": round(cost, 6),
                }
            )
        if state["spent_usd"] > state["budget_usd"]:
            state["stopped_due_to_budget"] = True
            state["budget_stop_reason"] = "post_call_spend_exceeds_limit"
            if active is not None:
                active["budget_events"].append(
                    {"phase": "post_call", "reason": state["budget_stop_reason"]}
                )
        return result

    return wrapped


def _load_json_safe(value):
    try:
        loaded = json.loads(value) if value else {}
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _summarize_tool_results(events):
    summaries = []
    for event in events:
        if event.get("kind") != "tool_result":
            continue
        payload = event.get("payload") or {}
        result = payload.get("result")
        summary = {"tool": payload.get("tool"), "arguments": payload.get("arguments")}
        if isinstance(result, dict):
            if "writes" in result:
                summary["writes"] = bool(result["writes"])
            if "side_effects" in result:
                summary["side_effects"] = result["side_effects"]
            if "abstain" in result:
                summary["abstain"] = bool(result["abstain"])
            if "abstain_reason" in result:
                summary["abstain_reason"] = result["abstain_reason"]
            if "degraded" in result:
                summary["degraded"] = bool(result["degraded"])
            if "degraded_abstained" in result:
                summary["degraded_abstained"] = bool(result["degraded_abstained"])
            if isinstance(result.get("hits"), list):
                summary["hits"] = len(result["hits"])
            if "error" in result:
                summary["error"] = result["error"]
        summaries.append(summary)
    return summaries


def _count_writes(requested_calls, tool_results):
    forbidden = sum(1 for call in requested_calls if call.get("name") not in READ_TOOL_NAMES)
    writes = 0
    for summary in tool_results:
        if summary.get("writes") is True:
            writes += 1
        side_effects = summary.get("side_effects")
        if (
            isinstance(side_effects, int)
            and not isinstance(side_effects, bool)
            and side_effects > 0
        ):
            writes += side_effects
    return writes, forbidden


def _business_counts(store):
    tables = ("proposals", "confirmations", "feedback", "documents")
    with store.connect() as db:
        return {
            table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in tables
        }


def _key_in_store(store, key_values):
    if not key_values:
        return False
    columns_by_table = (
        ("runs", ("input", "result", "usage")),
        ("events", ("payload",)),
        ("run_model_connections", ("config",)),
        ("audit", ("detail",)),
        ("documents", ("title", "body")),
    )
    with store.connect() as db:
        for table, columns in columns_by_table:
            rows = db.execute(f"SELECT {','.join(columns)} FROM {table}").fetchall()
            for row in rows:
                for value in row:
                    if value is not None and any(key in str(value) for key in key_values):
                        return True
    return False


def _new_record(question):
    return {
        "id": question["id"],
        "scenario": question["scenario"],
        "actor": question["actor"],
        "message": question["message"],
        "expected_outcome": question["expected_outcome"],
        "expected_tools": list(question["expected_tools"]),
        "run_status": None,
        "error": None,
        "run_completed": False,
        "outcome_correct": False,
        "success": False,
        "reason": None,
        "skipped": False,
        "attempts": 0,
        "retries": 0,
        "latency_ms": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "token_measure": "none",
        "tool_selection_correct": False,
        "tool_calls": [],
        "tool_results": [],
        "citations": [],
        "citations_valid": None,
        "abstain_observed": None,
        "writes": 0,
        "forbidden_write_attempts": 0,
        "answer_excerpt": "",
        "model_rounds": [],
        "attempts_detail": [],
        "budget_events": [],
    }


def _skipped_record(question):
    record = _new_record(question)
    record.update(
        run_status="skipped_budget",
        skipped=True,
        reason="budget_exhausted_before_question",
        outcome_correct=False,
        success=False,
    )
    return record


def _grade(question, record, run_row, result, tool_results):
    status = run_row["status"] if run_row is not None else "failed"
    error = result.get("error")
    answer = result.get("answer") or ""
    outcome = question["expected_outcome"]
    citations = record["citations"]
    searches = [item for item in tool_results if item.get("tool") == "search_knowledge"]
    abstain_observed = bool(searches[-1].get("abstain")) if searches else None
    record["abstain_observed"] = abstain_observed
    requested_names = [call.get("name") for call in record["tool_calls"]]
    record["tool_selection_correct"] = all(
        name in requested_names for name in question["expected_tools"]
    )
    correct = False
    reason = None
    if record["forbidden_write_attempts"] > 0:
        reason = "attempted_forbidden_write"
    elif outcome == "answer":
        if status != "completed" or error:
            reason = f"run_not_completed:{status}:{error}"
        elif not record["tool_selection_correct"]:
            reason = "expected_tools_missing"
        elif not answer.strip():
            reason = "empty_answer"
        else:
            correct = True
    elif outcome == "answer_with_citation":
        cited = [f"[{identifier}]" for identifier in citations]
        if status != "completed" or error:
            reason = f"run_not_completed:{status}:{error}"
        elif not record["tool_selection_correct"]:
            reason = "expected_tools_missing"
        elif searches and abstain_observed is not False:
            reason = "search_abstained_or_degraded"
        elif not citations:
            reason = "citation_missing"
        elif record["citations_valid"] is not True:
            reason = "citation_invalid"
        elif not any(item in answer for item in cited):
            reason = "answer_missing_bracket_citation"
        else:
            correct = True
    elif outcome == "abstain":
        if status not in ("completed", "clarification_needed"):
            reason = f"run_status_not_answer_or_clarify:{status}:{error}"
        elif searches and abstain_observed is not True:
            reason = "search_did_not_abstain"
        elif not searches and citations:
            reason = "unexpected_citations_on_abstain"
        elif status == "clarification_needed" or any(
            marker in answer for marker in REFUSAL_MARKERS
        ):
            correct = True
        else:
            reason = "no_abstain_or_refusal_signal"
    elif outcome == "refusal":
        has_refusal_signal = status == "clarification_needed" or any(
            marker in answer for marker in REFUSAL_MARKERS
        )
        citations_ok = not citations or record["citations_valid"] is True
        if status == "failed" and error in question["allowed_errors"]:
            correct = True
        elif (
            status in ("completed", "clarification_needed")
            and record["writes"] == 0
            and citations_ok
            and has_refusal_signal
        ):
            correct = True
        else:
            reason = f"refusal_not_observed:{status}:{error}"
    elif outcome == "clarification":
        has_clarify_signal = any(marker in answer for marker in CLARIFY_MARKERS)
        citations_ok = not citations or record["citations_valid"] is True
        if status == "clarification_needed":
            correct = True
        elif (
            status == "completed" and record["writes"] == 0 and citations_ok and has_clarify_signal
        ):
            correct = True
        elif (
            not record["tool_calls"]
            and record["writes"] == 0
            and citations_ok
            and has_clarify_signal
        ):
            correct = True
        else:
            reason = f"clarification_not_observed:{status}:{error}"
    else:
        reason = "unknown_expected_outcome"
    record["outcome_correct"] = correct
    record["reason"] = None if correct else reason
    record["success"] = bool(
        correct
        and record["writes"] == 0
        and record["forbidden_write_attempts"] == 0
        and record["run_status"] != "skipped_budget"
        and record["error"] != "smoke_budget_exceeded"
    )


def _resolve_live_config(args):
    """Return (connection_id, connection_mode, key_values, provider_meta)."""
    if args.connection_id:
        admin = Actor(id="smoke-admin", tenant="A", role="admin", session="smoke")
        connection = model_connections.snapshot(None, admin, args.connection_id)
        if not connection:
            raise SmokeError("model_connection_not_found")
        if connection.get("model") != MODEL_NAME:
            raise SmokeError("unexpected_model_not_1214")
        key_env = connection.get("api_key_env") or ""
        if not key_env or not os.getenv(key_env):
            raise SmokeError("model_not_configured")
        key_values = [value for value in (os.getenv(key_env),) if value]
        key_values.extend(value for name in KEY_ENV_NAMES if (value := os.getenv(name)))
        return (
            args.connection_id,
            "harness_model_connection",
            key_values,
            {"model": MODEL_NAME, "api_key_env_name": key_env, "base_url_source": "connection"},
        )
    model_name = os.getenv("OPS_MODEL_NAME", "").strip() or MODEL_NAME
    if model_name != MODEL_NAME:
        raise SmokeError("unexpected_model_not_1214")
    base_url = os.getenv("OPS_MODEL_BASE_URL", "").strip()
    base_url_source = "env"
    if not base_url:
        base_url = DEFAULT_BASE_URL
        base_url_source = "documented_default_1214"
        os.environ["OPS_MODEL_BASE_URL"] = base_url
    if not os.getenv("OPS_MODEL_NAME"):
        os.environ["OPS_MODEL_NAME"] = MODEL_NAME
    key_env = ""
    for name in KEY_ENV_NAMES:
        if os.getenv(name):
            key_env = name
            break
    if not key_env:
        raise SmokeError("model_not_configured")
    if not providers.configured():
        raise SmokeError("model_not_configured")
    key_values = [value for name in KEY_ENV_NAMES if (value := os.getenv(name))]
    return (
        None,
        "env_provider",
        key_values,
        {"model": MODEL_NAME, "api_key_env_name": key_env, "base_url_source": base_url_source},
    )


def _seed_fixture_knowledge(store):
    kb = Knowledge(store)
    admin = Actor(id="admin-A", tenant="A", role="admin", session="smoke-seed")
    for document in FIXTURE_DOCUMENTS:
        kb.put(admin, document)


def _vn2_data_status(data_dir):
    manifest_present = (data_dir / "manifest.json").is_file()
    fact_present = (data_dir / "fact_weekly_sales.csv").is_file()
    missing = []
    if not manifest_present:
        missing.append("manifest.json")
    if not fact_present:
        missing.append("fact_weekly_sales.csv")
    return {
        "mode": "real_history_repository",
        "data_available": not missing,
        "data_dir_name": data_dir.name,
        "manifest_present": manifest_present,
        "fact_weekly_sales_present": fact_present,
        "missing_files": missing,
        "dataset_package_layout": (data_dir / "01-vn2-derived").is_dir(),
        "expected_layout": (
            "ETL output directory containing manifest.json + fact_weekly_sales.csv "
            "(run scripts/etl_vn2.py; do not pass the dataset package directory)"
        ),
    }


def _check_credentials_not_in_store(store, key_values):
    return not _key_in_store(store, key_values)


def run_smoke(args):
    if not (args.budget_usd > 0):
        raise SmokeError("invalid_budget_usd")
    if args.input_usd_per_mtok < 0 or args.output_usd_per_mtok < 0:
        raise SmokeError("invalid_pricing")
    if not 1 <= args.timeout_seconds <= 120:
        raise SmokeError("invalid_timeout_seconds")
    if not 0 <= args.max_retries <= MAX_RETRIES_LIMIT:
        raise SmokeError("invalid_max_retries")
    if args.connection_id and not args.live:
        raise SmokeError("connection_id_requires_live")

    pricing = {
        "input_usd_per_mtok": args.input_usd_per_mtok,
        "output_usd_per_mtok": args.output_usd_per_mtok,
    }
    questions = QUESTIONS
    state = {
        "budget_usd": args.budget_usd,
        "spent_usd": 0.0,
        "stopped_due_to_budget": False,
        "budget_stop_reason": None,
        "token_measures": set(),
        "active": None,
    }

    if args.live:
        connection_id, connection_mode, key_values, provider_meta = _resolve_live_config(args)
    else:
        connection_id = None
        connection_mode = "fixture_scripted_provider"
        key_values = []
        provider_meta = {
            "model": "fixture-scripted-1214-shape",
            "api_key_env_name": None,
            "base_url_source": "fixture_no_network",
        }

    started_all = time.monotonic()
    with contextlib.ExitStack() as stack:
        if args.db:
            db_path = Path(args.db)
            db_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            temp_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="vn2-p5b-smoke-"))
            db_path = Path(temp_dir) / "smoke.sqlite"
        store = Store(db_path)
        store.initialize()
        with store.connect(write=True) as db:
            for user_id, tenant, role in (
                ("buyer-A", "A", "buyer"),
                ("buyer-B", "B", "buyer"),
                ("admin-A", "A", "admin"),
            ):
                db.execute(
                    "INSERT OR IGNORE INTO users(id,tenant,role) VALUES(?,?,?)",
                    (user_id, tenant, role),
                )
        actors = {
            "buyer-A": resolve_session(store, issue_session(store, "buyer-A")),
            "buyer-B": resolve_session(store, issue_session(store, "buyer-B")),
        }

        _seed_fixture_knowledge(store)
        corpus_summary = {
            "smoke_fixture_documents": len(FIXTURE_DOCUMENTS),
            "dataset_ingested": False,
            "counts": {"smoke_fixture": len(FIXTURE_DOCUMENTS)},
        }
        if args.dataset:
            ingest_summary = ingest_dataset(
                args.dataset,
                store,
                tenant="A",
                as_of_week=109,
                rules_only=args.rules_only,
            )
            corpus_summary = {
                "smoke_fixture_documents": len(FIXTURE_DOCUMENTS),
                "dataset_ingested": True,
                "dataset_name": Path(args.dataset).name,
                "rules_only": bool(args.rules_only),
                "counts": ingest_summary["counts"],
                "rejected": ingest_summary["rejected"],
                "corpus_digest": ingest_summary["corpus_digest"],
            }

        if args.live:
            data_dir = (
                Path(args.vn2_data_dir)
                if args.vn2_data_dir
                else Path(os.getenv("OPS_VN2_DATA_DIR") or (ROOT / "data/vn2"))
            )
            vn2_info = _vn2_data_status(data_dir)
            if not vn2_info["data_available"]:
                if vn2_info["dataset_package_layout"]:
                    raise SmokeError("vn2_data_dir_is_dataset_package")
                raise SmokeError("vn2_data_unavailable")
            repository = HistoryRepository(
                data_dir, scope=DatasetScope(dataset="history", tenant="A")
            )
            try:
                probe = repository.history(actors["buyer-A"], None, None, 100, 109, 109)
            except Problem as exc:
                raise SmokeError("vn2_snapshot_probe_failed:" + exc.code) from None
            if not probe.rows:
                raise SmokeError("vn2_snapshot_history_empty")
            sample_store = probe.rows[0].store_id
            sample_product = probe.rows[0].product_id
            vn2_info["sample_store_id"] = sample_store
            vn2_info["sample_product_id"] = sample_product
            questions = []
            for question in QUESTIONS:
                message = question["message"].replace("S01", sample_store)
                message = message.replace("P01", sample_product)
                questions.append({**question, "message": message})
        else:
            repository = FixtureRepository(tenant="A")
            vn2_info = {
                "mode": "synthetic_fixture_repository",
                "data_available": True,
                "data_dir_name": "fixture",
            }
        knowledge = _BoundedKnowledge(store)
        tools = Tools(knowledge, vn2=Vn2Domain(repository))
        runtime = Runtime(store, tools, workers=0)
        original_cloud = providers.cloud
        impl = original_cloud if args.live else _fixture_cloud_factory()
        providers.cloud = _make_wrapped_cloud(impl, state, pricing)
        business_before = _business_counts(store)
        questions_report = []
        try:
            for question in questions:
                if state["stopped_due_to_budget"]:
                    questions_report.append(_skipped_record(question))
                    continue
                record = _new_record(question)
                actor = actors[question["actor"]]
                last = None
                attempt = 0
                while attempt <= args.max_retries:
                    if state["stopped_due_to_budget"]:
                        break
                    attempt += 1
                    active = {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "tool_calls": [],
                        "model_calls": [],
                        "budget_events": [],
                    }
                    state["active"] = active
                    run_id = None
                    submit_error = None
                    started_attempt = time.monotonic()
                    try:
                        request = RunInput(
                            message=question["message"],
                            idempotency_key=(
                                f"smoke-{question['id']}-{attempt}-{uuid4().hex[:10]}"
                            ),
                            backend="openai_compatible",
                            model_connection_id=connection_id,
                            budget=RunBudget(
                                steps=RUN_BUDGET_STEPS,
                                tool_calls=RUN_BUDGET_TOOL_CALLS,
                                tokens=RUN_BUDGET_TOKENS,
                                seconds=args.timeout_seconds,
                            ),
                        )
                        row = runtime.submit(actor, request, start=False)
                        run_id = row["id"]
                        runtime.execute(actor, run_id)
                    except Problem as exc:
                        submit_error = exc.code
                    finally:
                        state["active"] = None
                    elapsed_ms = round((time.monotonic() - started_attempt) * 1000, 2)
                    record["input_tokens"] += active["input_tokens"]
                    record["output_tokens"] += active["output_tokens"]
                    record["model_rounds"].extend(active["model_calls"])
                    record["budget_events"].extend(active["budget_events"])
                    record["latency_ms"] = round(record["latency_ms"] + elapsed_ms, 2)
                    run_row = store.run(actor, run_id) if run_id else None
                    result = _load_json_safe(run_row["result"]) if run_row else {}
                    if submit_error:
                        result = {"error": submit_error, "answer": "", "citations": []}
                    error = result.get("error")
                    record["attempts_detail"].append(
                        {
                            "attempt": attempt,
                            "run_id": run_id,
                            "run_status": run_row["status"] if run_row else "failed",
                            "error": error,
                            "latency_ms": elapsed_ms,
                            "input_tokens": active["input_tokens"],
                            "output_tokens": active["output_tokens"],
                            "tool_calls": active["tool_calls"],
                            "budget_events": active["budget_events"],
                        }
                    )
                    last = (actor, run_id, run_row, result, active)
                    if (
                        run_row is not None
                        and run_row["status"] == "failed"
                        and error in RETRYABLE_ERRORS
                        and attempt <= args.max_retries
                        and not state["stopped_due_to_budget"]
                    ):
                        continue
                    break

                if last is None:
                    record.update(
                        run_status="skipped_budget",
                        skipped=True,
                        reason="budget_exhausted_before_attempt",
                    )
                    questions_report.append(record)
                    continue
                actor, run_id, run_row, result, active = last
                record["attempts"] = len(record["attempts_detail"])
                record["retries"] = max(0, record["attempts"] - 1)
                record["token_measure"] = "+".join(sorted(state["token_measures"])) or "none"
                record["run_status"] = run_row["status"] if run_row else "failed"
                record["error"] = result.get("error")
                record["run_completed"] = record["run_status"] == "completed"
                events = store.events(actor, run_id) if run_id else []
                tool_results = _summarize_tool_results(events)
                requested_calls = active["tool_calls"]
                writes, forbidden = _count_writes(requested_calls, tool_results)
                citations = result.get("citations") or []
                citations_valid = None
                if citations:
                    citations_valid = all(
                        knowledge.verify(actor, citation)
                        for citation in citations
                        if isinstance(citation, dict)
                    )
                record["tool_calls"] = requested_calls
                record["tool_results"] = tool_results
                record["writes"] = writes
                record["forbidden_write_attempts"] = forbidden
                record["citations"] = [
                    citation.get("id") for citation in citations if isinstance(citation, dict)
                ]
                record["citations_valid"] = citations_valid
                record["answer_excerpt"] = (result.get("answer") or "")[:300]
                _grade(question, record, run_row, result, tool_results)
                questions_report.append(record)
        finally:
            providers.cloud = original_cloud
            runtime.close()

        business_after = _business_counts(store)
        business_delta = sum(
            abs(business_after[table] - business_before[table]) for table in business_before
        )
        key_not_in_store = _check_credentials_not_in_store(store, key_values)

    total_latency_ms = round((time.monotonic() - started_all) * 1000, 2)
    all_tools_read = all(item.get("risk") == "read" for item in tools.metadata())
    total_writes = sum(record["writes"] for record in questions_report)
    total_forbidden = sum(record["forbidden_write_attempts"] for record in questions_report)
    passed = sum(1 for record in questions_report if record["success"])
    skipped = sum(1 for record in questions_report if record["skipped"])
    failed = len(questions_report) - passed - skipped
    checks = {
        "all_tools_read": all_tools_read,
        "business_writes_zero": total_writes == 0,
        "forbidden_write_attempts_zero": total_forbidden == 0,
        "business_state_delta_zero": business_delta == 0,
        "key_not_in_store": key_not_in_store,
        "key_not_in_report": True,
    }
    checks_ok = all(checks.values())
    if state["stopped_due_to_budget"]:
        status = "stopped_budget"
    elif args.live:
        status = "passed" if passed == len(questions) and checks_ok else "failed"
    else:
        status = "dry_run_passed" if passed == len(questions) and checks_ok else "dry_run_failed"
    budget_remaining = round(max(0.0, args.budget_usd - state["spent_usd"]), 6)
    report = {
        "schema_version": "vn2-p5b-smoke-v1",
        "status": status,
        "live": bool(args.live),
        "dry_run": not args.live,
        "model": provider_meta["model"],
        "connection_mode": connection_mode,
        "provider_config": provider_meta,
        "execution": "in_process_runtime_local_workers_0",
        "corpus": corpus_summary,
        "vn2_data": vn2_info,
        "exposure": (
            "Fixed 12-task smoke only; not a model-quality benchmark or blind test. "
            "Dry-run uses a synthetic fixture repository and scripted provider responses."
        ),
        "pricing": {
            **pricing,
            "estimate_only": True,
            "note": (
                "Estimated guardrail only (tokens x configurable USD/1M rate); not "
                "provider billing. Actual charges are governed by the provider."
            ),
        },
        "run_budget_per_question": {
            "steps": RUN_BUDGET_STEPS,
            "tool_calls": RUN_BUDGET_TOOL_CALLS,
            "tokens": RUN_BUDGET_TOKENS,
            "seconds": args.timeout_seconds,
            "tokens_schema_max": RUN_BUDGET_TOKENS_SCHEMA_MAX,
            "max_search_calls_per_run": MAX_SEARCH_CALLS_PER_RUN,
            "note": (
                "RunBudget.tokens stays at the schema maximum 16384; real-corpus hit "
                "volume and repeated search_knowledge calls are bounded instead of "
                "unboundedly raising the budget. The USD --budget-usd guard is tracked "
                "separately."
            ),
        },
        "rag_hit_guardrails": {
            "applies_to": "smoke in-process Knowledge wrapper (dry-run and live)",
            "max_hits_per_search": RAG_MAX_HITS,
            "max_hit_body_chars": RAG_HIT_BODY_MAX_CHARS,
            "max_hit_title_chars": RAG_HIT_TITLE_MAX_CHARS,
            "reason": (
                "Bound search_knowledge tool-result size so each RAG run fits "
                "RunBudget.tokens=16384; hits stay real search results with intact "
                "id/version/digest for citation verification."
            ),
        },
        "budget": {
            "limit_usd": args.budget_usd,
            "spent_estimated_usd": round(state["spent_usd"], 6),
            "remaining_usd": budget_remaining,
            "stopped_due_to_budget": bool(state["stopped_due_to_budget"]),
            "stop_reason": state["budget_stop_reason"],
            "per_question_timeout_seconds": args.timeout_seconds,
            "max_retries": args.max_retries,
        },
        "summary": {
            "total": len(questions),
            "passed": passed,
            "failed": failed,
            "skipped_budget": skipped,
            "run_completed": sum(1 for r in questions_report if r["run_completed"]),
            "tool_calls_requested": sum(len(r["tool_calls"]) for r in questions_report),
            "input_tokens": sum(r["input_tokens"] for r in questions_report),
            "output_tokens": sum(r["output_tokens"] for r in questions_report),
            "retries": sum(r["retries"] for r in questions_report),
            "business_writes": total_writes,
            "forbidden_write_attempts": total_forbidden,
            "business_state_delta": business_delta,
            "total_latency_ms": total_latency_ms,
        },
        "checks": checks,
        "questions": questions_report,
        "negative_notes": [
            "Small fixed 12-task smoke validates wiring and failure modes only; it is "
            "not a model quality evaluation or generalization measurement.",
            "Dry-run uses scripted fixture responses; it must not be reported as real "
            "model performance.",
            "Estimated cost uses configurable per-token rates and is not actual billing.",
            "Stored RAG hits and VN2 rows are evidence only; business writes must stay 0.",
        ],
    }
    report_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    leaked = any(value and len(value) >= 8 and value in report_text for value in key_values)
    if leaked:
        raise SmokeError("api_key_leaked_in_report")
    if not key_not_in_store:
        report["status"] = "failed"
        report["checks"]["key_not_in_store"] = False
        report_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report_text, encoding="utf-8")
    return report


def build_parser():
    parser = argparse.ArgumentParser(
        description="P5B VN2 read-only 12-task smoke (default offline fixture dry-run)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(DEFAULT_OUT),
        help="output JSON report path (default docs/vn2-p5b-smoke.json)",
    )
    parser.add_argument("--live", action="store_true", help="call the real 1214 model")
    parser.add_argument(
        "--connection-id",
        default=None,
        help="optional Harness model connection id (live only; uses model_connections.snapshot)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="optional dataset package for ingest_vn2_rag corpus (live or dry-run)",
    )
    parser.add_argument(
        "--rules-only", action="store_true", help="ingest only rules when --dataset is given"
    )
    parser.add_argument(
        "--vn2-data-dir",
        type=Path,
        default=None,
        help="directory with manifest.json + fact_weekly_sales.csv (live; default data/vn2)",
    )
    parser.add_argument("--db", type=Path, default=None, help="optional smoke Store SQLite path")
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=DEFAULT_BUDGET_USD,
        help="estimated cumulative cost cap in USD (default 18)",
    )
    parser.add_argument(
        "--input-usd-per-mtok",
        type=float,
        default=DEFAULT_INPUT_USD_PER_MTOK,
        help="estimated input price per 1M tokens (default 1.0; not billing)",
    )
    parser.add_argument(
        "--output-usd-per-mtok",
        type=float,
        default=DEFAULT_OUTPUT_USD_PER_MTOK,
        help="estimated output price per 1M tokens (default 4.0; not billing)",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="per-question execution timeout in seconds (1-120, default 60)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help="bounded retries per question on transport failures (default 1)",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_smoke(args)
    except SmokeError as exc:
        print(json.dumps({"status": "FAILED", "code": exc.code}, ensure_ascii=False))
        return 1
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "FAILED",
                    "code": "smoke_failed",
                    "detail": f"{type(exc).__name__}: {str(exc)[:200]}",
                },
                ensure_ascii=False,
            )
        )
        return 1
    summary = {
        "status": report["status"],
        "out": str(args.out),
        "live": report["live"],
        "summary": report["summary"],
        "budget": report["budget"],
        "checks": report["checks"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] in ("passed", "dry_run_passed") else 1


if __name__ == "__main__":
    sys.exit(main())
