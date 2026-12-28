"""P7D deterministic acceptance matrix for the read-only procurement domain.

Runs the second-domain (supplier selection / procurement decision) scenarios
through the platform READ tool registry with deterministic seeded synthetic
data only: no HTTP, no database, no network, no VN2 data file is touched and
nothing is written except the ``--out`` JSON record.

Outputs ``docs/domain2-acceptance.json`` by default. Every scenario records
feasible plan count, constraint satisfaction, cheapest feasible total cost
(EUR), wall-clock latency in ms and a pass verdict; the summary aggregates
feasible plan generation rate, infeasible recognition rate, constraint
satisfaction rate and average latency. All amounts are synthetic
(``synthetic:procurement_v1``) and are not a real cost-reduction claim.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from app.agent.contracts import RiskLevel  # noqa: E402
from operations.procurement import (  # noqa: E402
    MIN_EXPECTED_PLANS,
    RULE_VERSION,
    SEED,
    STRATEGIES,
    SUPPLIER_ORIGIN,
)
from operations.security import Actor, Problem  # noqa: E402
from operations.tools import Tools  # noqa: E402

ACCEPTANCE_VERSION = "domain2-acceptance-v1"
DEFAULT_OUT = Path(_REPO_ROOT) / "docs" / "domain2-acceptance.json"
DISCLAIMER = (
    "全部场景使用确定性种子生成的合成数据（synthetic:procurement_v1，种子 "
    f"{SEED}）；成本差为模拟口径，不构成真实采购成本或企业降本声明；"
    "仅只读计算，不落库、不执行。"
)
BUYER = Actor(id="buyer", tenant="A", role="buyer", session="s-acceptance")
BASE_ARGS: dict[str, Any] = {
    "product_id": "P-BEV-001",
    "quantity": 500,
    "deadline_days": 30,
    "as_of_date": "2024-01-15",
    "budget_eur": "50000.00",
    "concentration_cap": "0.40",
}
GENERAL_TOOLS = ("platform_status", "search_knowledge", "synthetic_echo")
VN2_TOOLS = (
    "query_sales_history",
    "query_inventory_position",
    "query_in_transit",
    "forecast_demand",
    "evaluate_policy_candidate",
    "prepare_replenishment_plan",
)
PROCUREMENT_TOOLS = (
    "procurement_get_demand",
    "procurement_list_suppliers",
    "procurement_get_supplier_profile",
    "procurement_compare_costs",
    "procurement_evaluate_delivery_risk",
    "procurement_generate_options",
    "procurement_simulate_plan",
    "procurement_explain_tradeoff",
)
FORBIDDEN_TOKENS = (
    "prepare_replenishment_plan",
    "replenishment",
    "/api/vn2",
    "vn2_execution",
    "simulated_replenishment",
    "evaluate_policy_candidate",
    "query_sales_history",
    "forecast_demand",
    "propose_orders",
)


class FakeKnowledge:
    def search(self, actor, query, strategy, top_k):
        return {"query": query, "strategy": strategy, "top_k": top_k, "hits": []}


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _summarize_plans(result: dict[str, Any]) -> tuple[list[dict], list[dict], str | None]:
    plans = list(result.get("plans", []))
    feasible = [plan for plan in plans if plan.get("feasible") is True]
    totals = [Decimal(plan["total_cost_eur"]) for plan in feasible]
    cheapest = format(min(totals), "f") if totals else None
    return plans, feasible, cheapest


def _observed(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": result.get("status"),
        "candidate_count": result.get("candidate_count"),
        "excluded_count": result.get("excluded_count"),
        "exclusion_summary": result.get("exclusion_summary", {}),
        "missing_strategies": result.get("missing_strategies", {}),
        "plan_strategies": [plan.get("strategy") for plan in result.get("plans", [])],
        "synthetic": result.get("synthetic"),
        "writes": result.get("writes"),
    }


def _record(
    scenario_id: str,
    title: str,
    kind: str,
    inputs: dict[str, Any],
    expected_feasible: bool | None,
    latency_ms: float,
    checks: dict[str, bool],
    constraint_satisfied: bool,
    plan_count: int | None = None,
    feasible_plan_count: int | None = None,
    total_cost_eur: str | None = None,
    observed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": scenario_id,
        "title": title,
        "kind": kind,
        "inputs": inputs,
        "expected_feasible": expected_feasible,
        "plan_count": plan_count,
        "feasible_plan_count": feasible_plan_count,
        "constraint_satisfied": bool(constraint_satisfied),
        "total_cost_eur": total_cost_eur,
        "latency_ms": round(latency_ms, 3),
        "passed": bool(all(checks.values()) and constraint_satisfied),
        "checks": [{"name": name, "passed": bool(ok)} for name, ok in checks.items()],
        "observed": observed or {},
    }


def _plans_clean(result: dict[str, Any]) -> bool:
    plans = result.get("plans", [])
    return bool(plans) and all(
        plan.get("feasible") is True and not plan.get("violations") for plan in plans
    )


def _option_scenario(
    tools: Tools,
    scenario_id: str,
    title: str,
    arguments: dict[str, Any],
    expected_feasible: bool,
    evaluate,
) -> dict[str, Any]:
    started = time.perf_counter()
    result = tools.execute(BUYER, "procurement_generate_options", dict(arguments))
    latency_ms = _elapsed_ms(started)
    plans, feasible, cheapest = _summarize_plans(result)
    checks = evaluate(result, plans, feasible)
    if expected_feasible:
        constraint_satisfied = _plans_clean(result) and checks.pop("constraint_ok", True)
    else:
        constraint_satisfied = checks.pop("constraint_ok", True)
    return _record(
        scenario_id,
        title,
        "procurement_options",
        arguments,
        expected_feasible,
        latency_ms,
        checks,
        constraint_satisfied,
        plan_count=result.get("plan_count"),
        feasible_plan_count=len(feasible),
        total_cost_eur=cheapest,
        observed=_observed(result),
    )


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


def _scenario_normal_500(tools: Tools) -> dict[str, Any]:
    def evaluate(result, plans, feasible):
        multi = next((p for p in plans if p["strategy"] == "multi_constraint"), None)
        strategies = set(result.get("available_strategies", []))
        return {
            "status_ok": result.get("status") == "ok",
            "plan_count_at_least_three": result.get("plan_count", 0) >= MIN_EXPECTED_PLANS,
            "four_strategies_available": strategies == set(STRATEGIES),
            "all_plans_feasible": len(feasible) == len(plans) and bool(plans),
            "zero_gap": all(p["gap_rate"] == "0.0000" and p["gap_qty"] == 0 for p in plans),
            "multi_within_cap": (
                multi is not None
                and multi["cap_enforced"] is True
                and Decimal(multi["supplier_concentration"]) <= Decimal("0.40")
                and len(multi["supplier_ids"]) >= 3
            ),
            "synthetic_labelled": (
                result.get("synthetic") is True
                and result.get("data_origin") == SUPPLIER_ORIGIN
                and len(result["evidence"]["catalog_digest"]) == 64
                and result.get("data_origin_breakdown")
                == {
                    "demand": "derived:vn2_demand",
                    "suppliers": SUPPLIER_ORIGIN,
                    "constraints": "synthetic:eval_task",
                }
            ),
            "writes_false_preview_only": (
                result.get("writes") is False and result.get("preview_only") is True
            ),
            "constraint_ok": all(not p["violations"] for p in plans) and bool(plans),
        }

    return _option_scenario(
        tools,
        "normal_500_min_three_plans",
        "正常 500 件：生成 ≥3 个可行策略方案（四策略）",
        dict(BASE_ARGS),
        True,
        evaluate,
    )


def _scenario_frozen_excluded(tools: Tools) -> dict[str, Any]:
    def evaluate(result, plans, feasible):
        excluded = {item["quote_id"]: item["reasons"] for item in result.get("excluded", [])}
        used = {line["supplier_id"] for plan in plans for line in plan["lines"]}
        return {
            "frozen_s03_excluded": "supplier_frozen" in excluded.get("Q-S03-P-BEV-001-C", []),
            "exclusion_summary_has_frozen": (
                result.get("exclusion_summary", {}).get("supplier_frozen", 0) >= 1
            ),
            "no_frozen_supplier_in_plans": not (used & {"S03", "S09"}),
            "plans_feasible": len(feasible) == len(plans) and bool(plans),
            "constraint_ok": all(not p["violations"] for p in plans) and bool(plans),
        }

    return _option_scenario(
        tools,
        "frozen_supplier_excluded",
        "冻结供应商 S03/S09 被排除且不进入任何方案",
        dict(BASE_ARGS),
        True,
        evaluate,
    )


def _scenario_tight_budget(tools: Tools, baseline: dict[str, Any]) -> dict[str, Any]:
    single_costs = [
        Decimal(plan["total_cost_eur"])
        for plan in baseline.get("plans", [])
        if plan["strategy"] != "multi_constraint"
    ]
    budget = format(min(single_costs), "f")
    arguments = {**BASE_ARGS, "budget_eur": budget}

    def evaluate(result, plans, feasible):
        within = all(
            plan.get("budget_violation") is False
            and Decimal(plan["total_cost_eur"]) <= Decimal(budget)
            for plan in plans
        )
        missing = result.get("missing_strategies", {})
        return {
            "plans_exist": bool(plans),
            "all_plans_within_budget": within and bool(plans),
            "budget_reduces_or_explains": bool(missing)
            or result.get("plan_count", 0) < baseline.get("plan_count", 0),
            "over_budget_excluded": (result.get("exclusion_summary", {}).get("over_budget", 0) > 0),
            "gap_note_when_missing": (not missing) or bool(result["plan_gap"]["note"]),
            "constraint_ok": within and bool(plans),
        }

    return _option_scenario(
        tools,
        "tight_budget_partial",
        "预算紧（=最便宜单供方案总成本）：仅预算内方案保留并说明缺口",
        arguments,
        True,
        evaluate,
    )


def _scenario_budget_infeasible(tools: Tools) -> dict[str, Any]:
    arguments = {**BASE_ARGS, "budget_eur": "1.00"}

    def evaluate(result, plans, feasible):
        return {
            "status_no_feasible_plan": result.get("status") == "no_feasible_plan",
            "no_plan_fabricated": result.get("plan_count") == 0 and not plans,
            "candidate_count_zero": result.get("candidate_count") == 0,
            "over_budget_excluded": (result.get("exclusion_summary", {}).get("over_budget", 0) > 0),
            "plan_gap_shortfall": result["plan_gap"]["shortfall"] == MIN_EXPECTED_PLANS,
            "gap_note_present": bool(result["plan_gap"]["note"]),
            "constraint_ok": result.get("plan_count") == 0 and bool(result["plan_gap"]["note"]),
        }

    return _option_scenario(
        tools,
        "budget_infeasible_no_plan",
        "预算 1.00 EUR 不可行：不编造方案并给出缺口说明",
        arguments,
        False,
        evaluate,
    )


def _scenario_tight_deadline(tools: Tools) -> dict[str, Any]:
    arguments = {**BASE_ARGS, "budget_eur": None, "deadline_days": 1}

    def evaluate(result, plans, feasible):
        return {
            "status_no_feasible_plan": result.get("status") == "no_feasible_plan",
            "no_plan_fabricated": result.get("plan_count") == 0 and not plans,
            "exceeds_deadline_excluded": (
                result.get("exclusion_summary", {}).get("exceeds_deadline", 0) > 0
            ),
            "candidate_count_zero": result.get("candidate_count") == 0,
            "gap_note_present": bool(result["plan_gap"]["note"]),
            "constraint_ok": result.get("plan_count") == 0,
        }

    return _option_scenario(
        tools,
        "tight_deadline_infeasible",
        "期限 1 天不可行：交期超限全部排除，不编造方案",
        arguments,
        False,
        evaluate,
    )


def _scenario_moq_conflict(tools: Tools) -> dict[str, Any]:
    arguments = {**BASE_ARGS, "budget_eur": None, "quantity": 10}

    def evaluate(result, plans, feasible):
        return {
            "status_no_feasible_plan": result.get("status") == "no_feasible_plan",
            "no_plan_fabricated": result.get("plan_count") == 0 and not plans,
            "below_moq_excluded": result.get("exclusion_summary", {}).get("below_moq", 0) > 0,
            "candidate_count_zero": result.get("candidate_count") == 0,
            "constraint_ok": result.get("plan_count") == 0,
        }

    return _option_scenario(
        tools,
        "moq_conflict_infeasible",
        "数量 10 件低于全部 MOQ：冲突排除，不补零不编造",
        arguments,
        False,
        evaluate,
    )


def _scenario_exceeds_max_qty(tools: Tools) -> dict[str, Any]:
    arguments = {
        "product_id": "P-GRO-001",
        "quantity": 700,
        "deadline_days": 30,
        "as_of_date": "2024-01-15",
        "budget_eur": None,
        "concentration_cap": "0.40",
    }

    def evaluate(result, plans, feasible):
        return {
            "status_no_feasible_plan": result.get("status") == "no_feasible_plan",
            "no_plan_fabricated": result.get("plan_count") == 0 and not plans,
            "exceeds_max_qty_excluded": (
                result.get("exclusion_summary", {}).get("exceeds_max_qty", 0) > 0
            ),
            "constraint_ok": result.get("plan_count") == 0,
        }

    return _option_scenario(
        tools,
        "exceeds_max_qty_infeasible",
        "单笔 700 件超出单笔上限：全部排除，无可行方案",
        arguments,
        False,
        evaluate,
    )


def _scenario_capacity_insufficient(tools: Tools) -> dict[str, Any]:
    arguments = {**BASE_ARGS, "budget_eur": None, "quantity": 550}

    def evaluate(result, plans, feasible):
        return {
            "status_ok": result.get("status") == "ok",
            "plans_exist": result.get("plan_count", 0) >= 1,
            "exceeds_capacity_excluded": (
                result.get("exclusion_summary", {}).get("exceeds_capacity", 0) >= 2
            ),
            "candidates_remain": result.get("candidate_count", 0) >= 1,
            "all_plans_feasible": len(feasible) == len(plans) and bool(plans),
            "constraint_ok": all(not p["violations"] for p in plans) and bool(plans),
        }

    return _option_scenario(
        tools,
        "capacity_insufficient_partial",
        "550 件超出部分供应商周产能：排除超产能报价，保留可行候选",
        arguments,
        True,
        evaluate,
    )


def _scenario_quote_expiry(tools: Tools, baseline: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    early = baseline
    late_args = {**BASE_ARGS, "budget_eur": None, "as_of_date": "2025-06-15"}
    late = tools.execute(BUYER, "procurement_generate_options", late_args)
    latency_ms = _elapsed_ms(started)
    late_plans = late.get("plans", [])
    early_ids = [item["quote_id"] for item in early.get("excluded", [])]
    early_ids += [line["quote_id"] for plan in early.get("plans", []) for line in plan["lines"]]
    late_ids = [line["quote_id"] for plan in late_plans for line in plan["lines"]]
    checks = {
        "future_quotes_hidden_early": not any(qid.endswith("-F") for qid in early_ids),
        "expired_excluded_late": late.get("exclusion_summary", {}).get("quote_expired", 0) > 0,
        "late_plans_use_valid_future_revision": bool(late_ids)
        and all(qid.endswith("-F") for qid in late_ids),
        "late_plans_exist": late.get("plan_count", 0) >= 1,
        "late_plans_feasible": bool(late_plans)
        and all(p.get("feasible") is True and not p.get("violations") for p in late_plans),
        "constraint_ok": bool(late_plans)
        and all(not p["violations"] for p in late_plans)
        and not any(qid.endswith("-F") for qid in early_ids),
    }
    constraint_ok = checks.pop("constraint_ok")
    _plans, feasible, cheapest = _summarize_plans(late)
    return _record(
        "quote_expiry_as_of_boundary",
        "报价时点边界：as_of 前不泄漏未来报价，过期报价排除",
        "procurement_options",
        {"early": dict(BASE_ARGS), "late": late_args},
        True,
        latency_ms,
        checks,
        constraint_ok,
        plan_count=late.get("plan_count"),
        feasible_plan_count=len(feasible),
        total_cost_eur=cheapest,
        observed={
            "early_ids_has_future": any(q.endswith("-F") for q in early_ids),
            **_observed(late),
        },
    )


def _scenario_single_concentration(tools: Tools, baseline: dict[str, Any]) -> dict[str, Any]:
    single = next(plan for plan in baseline["plans"] if plan["strategy"] == "min_unit_price")
    lines = [
        {"supplier_id": line["supplier_id"], "quote_id": line["quote_id"], "qty": line["qty"]}
        for line in single["lines"]
    ]
    arguments = {
        "product_id": BASE_ARGS["product_id"],
        "required_qty": BASE_ARGS["quantity"],
        "as_of_date": BASE_ARGS["as_of_date"],
        "lines": lines,
        "budget_eur": BASE_ARGS["budget_eur"],
        "deadline_days": BASE_ARGS["deadline_days"],
        "concentration_cap": "0.40",
    }
    started = time.perf_counter()
    result = tools.execute(BUYER, "procurement_simulate_plan", arguments)
    latency_ms = _elapsed_ms(started)
    violations = {item["constraint"] for item in result.get("violations", [])}
    checks = {
        "single_supplier_concentration_is_one": result.get("supplier_concentration") == "1.0000",
        "concentration_violation_flagged": result.get("concentration_violation") is True,
        "violation_listed": "supplier_concentration" in violations,
        "not_feasible": result.get("feasible") is False,
        "budget_not_violated": result.get("budget_violation") is False,
        "writes_false_preview_only": (
            result.get("writes") is False and result.get("preview_only") is True
        ),
        "constraint_ok": (
            result.get("concentration_violation") is True and "supplier_concentration" in violations
        ),
    }
    constraint_ok = checks.pop("constraint_ok")
    return _record(
        "single_supplier_concentration_over_cap",
        "单供应商方案集中度 1.0000 超过 0.40 上限：模拟判定违规",
        "procurement_simulate_plan",
        arguments,
        None,
        latency_ms,
        checks,
        constraint_ok,
        plan_count=1,
        feasible_plan_count=1 if result.get("feasible") is True else 0,
        total_cost_eur=result.get("total_cost_eur"),
        observed={
            "feasible": result.get("feasible"),
            "supplier_concentration": result.get("supplier_concentration"),
            "concentration_cap": result.get("concentration_cap"),
            "violations": sorted(violations),
            "synthetic": result.get("synthetic"),
        },
    )


def _scenario_concentration_unreachable(tools: Tools) -> dict[str, Any]:
    arguments = {**BASE_ARGS, "concentration_cap": "0.10"}

    def evaluate(result, plans, feasible):
        return {
            "status_ok": result.get("status") == "ok",
            "multi_constraint_missing": "multi_constraint" in result.get("missing_strategies", {}),
            "single_plans_remain": result.get("plan_count", 0) >= 1,
            "all_plans_feasible": len(feasible) == len(plans) and bool(plans),
            "constraint_ok": all(not p["violations"] for p in plans) and bool(plans),
        }

    return _option_scenario(
        tools,
        "concentration_cap_unreachable",
        "集中度上限 0.10 不可达：多约束方案缺失并给出原因，其余策略保留",
        arguments,
        True,
        evaluate,
    )


def _scenario_missing_params(tools: Tools) -> dict[str, Any]:
    arguments = {"product_id": "P-BEV-001", "quantity": 500}
    started = time.perf_counter()
    result = tools.execute(BUYER, "procurement_get_demand", arguments)
    latency_ms = _elapsed_ms(started)
    checks = {
        "status_clarification_required": result.get("status") == "clarification_required",
        "missing_fields_exact": set(result.get("missing", []))
        == {"deadline_days", "budget_eur", "as_of_date"},
        "provided_echoed": result.get("provided") == arguments,
        "no_zero_fill": "demand" not in result,
        "demand_origin_label": result.get("data_origin") == "derived:vn2_demand",
        "synthetic_labelled": result.get("synthetic") is True,
        "constraint_ok": result.get("status") == "clarification_required",
    }
    constraint_ok = checks.pop("constraint_ok")
    return _record(
        "missing_params_clarification",
        "缺失必需参数：返回澄清清单，不补零",
        "procurement_get_demand",
        arguments,
        None,
        latency_ms,
        checks,
        constraint_ok,
        observed={
            "status": result.get("status"),
            "missing": result.get("missing"),
            "provided": result.get("provided"),
        },
    )


def _scenario_isolation() -> dict[str, Any]:
    started = time.perf_counter()
    tools = Tools(FakeKnowledge())
    specs = tools.specs()
    names = [spec.name for spec in specs]
    proc_names = [name for name in names if name.startswith("procurement_")]
    options = tools.execute(BUYER, "procurement_generate_options", dict(BASE_ARGS))
    encoded = json.dumps(options, ensure_ascii=False).lower()
    write_rejected = False
    try:
        tools.execute(BUYER, "procurement_submit_order", {})
    except Problem as exc:
        write_rejected = exc.status == 422 and exc.code == "unknown_or_write_tool_forbidden"
    identity_rejected = False
    try:
        tools.execute(BUYER, "procurement_list_suppliers", {"tenant": "B"})
    except Problem as exc:
        identity_rejected = exc.status == 422
    latency_ms = _elapsed_ms(started)
    checks = {
        "total_read_tools_17": len(specs) == 17,
        "all_tools_read_only": all(spec.risk == RiskLevel.READ for spec in specs),
        "general_tools_3": set(GENERAL_TOOLS) <= set(names),
        "vn2_tools_6": set(VN2_TOOLS) <= set(names),
        "procurement_tools_8": set(proc_names) == set(PROCUREMENT_TOOLS) and len(proc_names) == 8,
        "unknown_write_tool_rejected": write_rejected,
        "identity_argument_rejected": identity_rejected,
        "procurement_does_not_build_vn2_domain": tools._vn2 is None,
        "no_vn2_execution_tokens": not any(token in encoded for token in FORBIDDEN_TOKENS),
        "constraint_ok": set(proc_names) == set(PROCUREMENT_TOOLS)
        and all(spec.risk == RiskLevel.READ for spec in specs),
    }
    constraint_ok = checks.pop("constraint_ok")
    return _record(
        "cross_domain_tool_isolation",
        "跨域工具隔离清单：通用 3 + VN2 6 + 采购 8 = 17 READ，无写工具、无 VN2 执行耦合",
        "tool_registry",
        {"tool_counts": {"general": 3, "vn2": 6, "procurement": 8, "total": 17}},
        None,
        latency_ms,
        checks,
        constraint_ok,
        observed={
            "tool_count": len(specs),
            "procurement_tools": sorted(proc_names),
            "write_tool_rejected": write_rejected,
            "identity_rejected": identity_rejected,
            "vn2_domain_constructed": tools._vn2 is not None,
        },
    )


def _scenario_tradeoff(tools: Tools, baseline: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    result = tools.execute(BUYER, "procurement_explain_tradeoff", dict(BASE_ARGS))
    latency_ms = _elapsed_ms(started)
    rows = result.get("rows", [])
    baseline_costs = {plan["strategy"]: plan["total_cost_eur"] for plan in baseline["plans"]}
    checks = {
        "status_ok": result.get("status") == "ok",
        "rows_match_plan_count": len(rows) == result.get("plan_count") == 4,
        "costs_match_options": all(
            baseline_costs.get(row["strategy"]) == row["total_cost_eur"] for row in rows
        ),
        "pros_cons_present": all(row.get("pros") and row.get("cons") for row in rows),
        "synthetic_labelled": result.get("synthetic") is True
        and result.get("data_origin") == SUPPLIER_ORIGIN,
        "simulation_disclaimer": "模拟口径" in result.get("note", ""),
        "constraint_ok": all(row.get("feasible") is True for row in rows) and bool(rows),
    }
    constraint_ok = checks.pop("constraint_ok")
    return _record(
        "tradeoff_table_consistency",
        "权衡对照表与方案引擎一致（4 策略、成本一致、含 pros/cons 与模拟口径声明）",
        "procurement_explain_tradeoff",
        dict(BASE_ARGS),
        None,
        latency_ms,
        checks,
        constraint_ok,
        plan_count=result.get("plan_count"),
        feasible_plan_count=sum(1 for row in rows if row.get("feasible") is True),
        total_cost_eur=min((row["total_cost_eur"] for row in rows), key=Decimal, default=None),
        observed={
            "status": result.get("status"),
            "strategies": [row["strategy"] for row in rows],
            "synthetic": result.get("synthetic"),
        },
    )


def _scenario_product_not_found(tools: Tools) -> dict[str, Any]:
    arguments = {**BASE_ARGS, "product_id": "P-NOPE"}
    started = time.perf_counter()
    status = None
    code = None
    try:
        tools.execute(BUYER, "procurement_generate_options", arguments)
    except Problem as exc:
        status, code = exc.status, exc.code
    latency_ms = _elapsed_ms(started)
    checks = {
        "problem_raised": status is not None,
        "status_404": status == 404,
        "code_product_not_found": code == "product_not_found",
        "constraint_ok": status == 404 and code == "product_not_found",
    }
    constraint_ok = checks.pop("constraint_ok")
    return _record(
        "product_not_found_contract",
        "未知产品 ID：稳定返回 404 product_not_found，不静默回退",
        "error_contract",
        arguments,
        None,
        latency_ms,
        checks,
        constraint_ok,
        observed={"status": status, "code": code},
    )


def _scenario_deterministic_replay(tools: Tools) -> dict[str, Any]:
    started = time.perf_counter()
    first = tools.execute(BUYER, "procurement_generate_options", dict(BASE_ARGS))
    second = tools.execute(BUYER, "procurement_generate_options", dict(BASE_ARGS))
    latency_ms = _elapsed_ms(started)
    plans, feasible, cheapest = _summarize_plans(second)
    checks = {
        "plans_identical": json.dumps(first["plans"], sort_keys=True)
        == json.dumps(second["plans"], sort_keys=True),
        "excluded_identical": json.dumps(first["excluded"], sort_keys=True)
        == json.dumps(second["excluded"], sort_keys=True),
        "evidence_digest_identical": first["evidence"]["catalog_digest"]
        == second["evidence"]["catalog_digest"],
        "plan_count_at_least_three": second.get("plan_count", 0) >= MIN_EXPECTED_PLANS,
        "constraint_ok": len(feasible) == len(plans) and bool(plans),
    }
    constraint_ok = checks.pop("constraint_ok")
    return _record(
        "deterministic_replay",
        "同一输入重复调用结果一致（确定性种子与规则版本）",
        "procurement_options",
        dict(BASE_ARGS),
        None,
        latency_ms,
        checks,
        constraint_ok,
        plan_count=second.get("plan_count"),
        feasible_plan_count=len(feasible),
        total_cost_eur=cheapest,
        observed=_observed(second),
    )


# ---------------------------------------------------------------------------
# Runner / summary / output
# ---------------------------------------------------------------------------


def _rate(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "0.0000"
    return format(Decimal(numerator) / Decimal(denominator), ".4f")


def run_acceptance() -> dict[str, Any]:
    """Run the deterministic acceptance matrix and return the report dict."""
    tools = Tools(FakeKnowledge())
    baseline = tools.execute(BUYER, "procurement_generate_options", dict(BASE_ARGS))
    digest = baseline["evidence"]["catalog_digest"]
    scenarios = [
        _scenario_normal_500(tools),
        _scenario_frozen_excluded(tools),
        _scenario_tight_budget(tools, baseline),
        _scenario_budget_infeasible(tools),
        _scenario_tight_deadline(tools),
        _scenario_moq_conflict(tools),
        _scenario_exceeds_max_qty(tools),
        _scenario_capacity_insufficient(tools),
        _scenario_quote_expiry(tools, baseline),
        _scenario_single_concentration(tools, baseline),
        _scenario_concentration_unreachable(tools),
        _scenario_missing_params(tools),
        _scenario_isolation(),
        _scenario_tradeoff(tools, baseline),
        _scenario_product_not_found(tools),
        _scenario_deterministic_replay(tools),
    ]
    expected_feasible = [item for item in scenarios if item["expected_feasible"] is True]
    expected_infeasible = [item for item in scenarios if item["expected_feasible"] is False]
    feasible_ok = sum(
        1
        for item in expected_feasible
        if (item["feasible_plan_count"] or 0) >= 1
        and item["plan_count"] == item["feasible_plan_count"]
        and item["constraint_satisfied"]
        and all(check["passed"] for check in item["checks"])
    )
    infeasible_ok = sum(
        1
        for item in expected_infeasible
        if item["plan_count"] == 0
        and item["constraint_satisfied"]
        and all(check["passed"] for check in item["checks"])
    )
    constraint_ok = sum(1 for item in scenarios if item["constraint_satisfied"])
    latencies = [item["latency_ms"] for item in scenarios]
    passed = sum(1 for item in scenarios if item["passed"])
    summary = {
        "scenario_count": len(scenarios),
        "passed_count": passed,
        "failed_count": len(scenarios) - passed,
        "all_passed": passed == len(scenarios),
        "eligible_feasible_scenarios": len(expected_feasible),
        "feasible_plan_generation_rate": _rate(feasible_ok, len(expected_feasible)),
        "registered_infeasible_scenarios": len(expected_infeasible),
        "infeasible_recognition_rate": _rate(infeasible_ok, len(expected_infeasible)),
        "constraint_satisfaction_rate": _rate(constraint_ok, len(scenarios)),
        "average_latency_ms": round(sum(latencies) / len(latencies), 3),
        "total_latency_ms": round(sum(latencies), 3),
        "max_latency_ms": round(max(latencies), 3),
    }
    return {
        "acceptance_version": ACCEPTANCE_VERSION,
        "data_origin": SUPPLIER_ORIGIN,
        "synthetic": True,
        "disclaimer": DISCLAIMER,
        "parameters": {
            "seed": SEED,
            "rule_version": RULE_VERSION,
            "concentration_cap_default": "0.40",
            "minimum_expected_plans": MIN_EXPECTED_PLANS,
            "strategies": list(STRATEGIES),
            "catalog_digest": digest,
        },
        "tool_inventory": {
            "general_read": len(GENERAL_TOOLS),
            "vn2_read": len(VN2_TOOLS),
            "procurement_read": len(PROCUREMENT_TOOLS),
            "total_read": len(GENERAL_TOOLS) + len(VN2_TOOLS) + len(PROCUREMENT_TOOLS),
            "write_tools": 0,
        },
        "scenarios": scenarios,
        "summary": summary,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="P7D deterministic procurement acceptance matrix")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_acceptance()
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = report["summary"]
    print(f"wrote {out}")
    print(
        f"scenarios={summary['scenario_count']} passed={summary['passed_count']} "
        f"failed={summary['failed_count']} "
        f"feasible_plan_generation_rate={summary['feasible_plan_generation_rate']} "
        f"infeasible_recognition_rate={summary['infeasible_recognition_rate']} "
        f"constraint_satisfaction_rate={summary['constraint_satisfaction_rate']} "
        f"avg_latency_ms={summary['average_latency_ms']}"
    )
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
