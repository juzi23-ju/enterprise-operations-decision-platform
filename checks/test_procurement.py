"""Synthetic tests for the read-only procurement decision domain (P7B/C).

No CSV or real data is read: supplier master, quotes and delivery history are
deterministic seeded synthetic data. VN2 tools are only checked for registry
coexistence and isolation, never executed against real data.
"""

from __future__ import annotations

import json
import re
from datetime import date
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.agent.contracts import RiskLevel
from operations.main import create_app
from operations.security import Actor, Problem, issue_session
from operations.tools import Tools

BUYER = Actor(id="buyer", tenant="A", role="buyer", session="s-buyer")
AS_OF = "2024-01-15"
PRODUCT = "P-BEV-001"
MONEY_RE = re.compile(r"^\d+\.\d{2}$")
DEMAND = {
    "product_id": PRODUCT,
    "quantity": 500,
    "deadline_days": 30,
    "as_of_date": AS_OF,
    "budget_eur": "50000.00",
}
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


class FakeKnowledge:
    def search(self, actor, query, strategy, top_k):
        return {"query": query, "strategy": strategy, "top_k": top_k, "hits": []}


@pytest.fixture
def tools():
    return Tools(FakeKnowledge())


def call(tools, name, arguments, actor=BUYER):
    return tools.execute(actor, name, arguments)


def options(tools, **overrides):
    arguments = dict(DEMAND)
    arguments.update(overrides)
    return call(tools, "procurement_generate_options", arguments)


def _plan(options_result, strategy):
    return next(plan for plan in options_result["plans"] if plan["strategy"] == strategy)


# ---------------------------------------------------------------------------
# Tool registry / scope
# ---------------------------------------------------------------------------


def test_registry_is_all_read_and_includes_eight_procurement_tools(tools):
    specs = tools.specs()
    names = [spec.name for spec in specs]
    for name in PROCUREMENT_TOOLS:
        assert name in names
    prefix = "procurement_"
    assert sum(1 for name in names if name.startswith(prefix)) == 8
    assert all(spec.risk == RiskLevel.READ for spec in specs)
    assert all(item["risk"] == "read" for item in tools.metadata())
    assert all(item["type"] == "function" for item in tools.openai())
    # VN2 tools remain registered alongside the procurement domain.
    assert "prepare_replenishment_plan" in names
    assert "query_sales_history" in names
    status = call(tools, "platform_status", {})
    assert "vn2" in status["business"]
    assert "procurement" in status["business"]
    assert status["writes"] is False
    assert status["fine_tuning"] == "deferred"
    assert tools._vn2 is None
    assert tools._procurement_service is None


def test_procurement_call_is_lazy_and_does_not_build_vn2_domain(tools):
    call(tools, "procurement_list_suppliers", {})
    assert tools._procurement_service is not None
    assert tools._vn2 is None


@pytest.mark.parametrize(
    "name",
    [
        "procurement_submit_order",
        "procurement_approve_order",
        "procurement_execute_plan",
        "procurement_apply_plan",
        "procurement_write_order",
        "write_procurement",
    ],
)
def test_procurement_write_or_unknown_tools_are_rejected(tools, name):
    with pytest.raises(Problem) as exc:
        call(tools, name, {})
    assert exc.value.status == 422
    assert exc.value.code == "unknown_or_write_tool_forbidden"


@pytest.mark.parametrize("extra", [{"tenant": "B"}, {"actor": "other"}, {"role": "admin"}])
def test_procurement_tools_reject_identity_arguments(tools, extra):
    with pytest.raises(Problem) as exc:
        call(tools, "procurement_list_suppliers", {**extra})
    assert exc.value.status == 422
    with pytest.raises(Problem) as exc:
        call(tools, "procurement_generate_options", {**DEMAND, **extra})
    assert exc.value.status == 422


# ---------------------------------------------------------------------------
# Demand, suppliers, profile, cost, delivery risk
# ---------------------------------------------------------------------------


def test_get_procurement_demand_validates_and_echoes_without_zero_fill(tools):
    partial = call(tools, "procurement_get_demand", {"product_id": PRODUCT, "quantity": 500})
    assert partial["status"] == "clarification_required"
    assert set(partial["missing"]) == {"deadline_days", "budget_eur", "as_of_date"}
    assert partial["provided"] == {"product_id": PRODUCT, "quantity": 500}
    assert partial["data_origin"] == "derived:vn2_demand"
    assert partial["synthetic"] is True
    assert "demand" not in partial

    full = call(tools, "procurement_get_demand", dict(DEMAND))
    assert full["status"] == "ok"
    assert full["demand"]["product_id"] == PRODUCT
    assert full["demand"]["product_group"] == "beverages"
    assert full["demand"]["quantity"] == 500
    assert full["demand"]["deadline_days"] == 30
    assert full["constraints"]["budget_eur"] == "50000.00"
    assert full["constraints"]["currency"] == "EUR"
    assert full["as_of_date"] == AS_OF
    assert full["evidence"]["data_origin"] == "derived:vn2_demand"

    with pytest.raises(Problem) as exc:
        call(
            tools,
            "procurement_get_demand",
            {**DEMAND, "product_id": "P-NOPE"},
        )
    assert exc.value.status == 404
    assert exc.value.code == "product_not_found"


def test_list_suppliers_filters_paginates_and_labels_synthetic(tools):
    everything = call(tools, "procurement_list_suppliers", {})
    assert everything["total"] >= 8
    assert everything["data_origin"] == "synthetic:procurement_v1"
    assert everything["synthetic"] is True
    assert all(row["data_origin"] == "synthetic:procurement_v1" for row in everything["rows"])
    assert all(
        row["status"] in ("active", "frozen") and row["capacity_per_week"] > 0
        for row in everything["rows"]
    )
    active = call(tools, "procurement_list_suppliers", {"status": "active"})
    assert active["total"] >= 8
    assert all(row["status"] == "active" for row in active["rows"])
    frozen = call(tools, "procurement_list_suppliers", {"status": "frozen"})
    assert {row["supplier_id"] for row in frozen["rows"]} == {"S03", "S09"}
    beverages = call(tools, "procurement_list_suppliers", {"product_group": "beverages"})
    assert beverages["total"] > 0
    assert all("beverages" in row["product_groups"] for row in beverages["rows"])
    page = call(tools, "procurement_list_suppliers", {"limit": 3, "offset": 1})
    assert page["returned"] == 3
    assert page["limit"] == 3
    assert page["offset"] == 1
    assert page["has_more"] is True


def test_supplier_profile_hides_future_quotes_and_null_history(tools):
    s01 = call(
        tools,
        "procurement_get_supplier_profile",
        {"supplier_id": "S01", "as_of_date": AS_OF},
    )
    assert s01["data_origin"] == "synthetic:procurement_v1"
    quote_ids = {row["quote_id"] for row in s01["quotes"]}
    assert "Q-S01-P-BEV-001-E" in quote_ids
    assert "Q-S01-P-BEV-001-F" not in quote_ids
    for row in s01["quotes"]:
        assert date.fromisoformat(row["valid_from"]) <= date.fromisoformat(AS_OF)
    expired = next(row for row in s01["quotes"] if row["quote_id"] == "Q-S01-P-BEV-001-E")
    assert expired["validity_status"] == "expired"
    assert s01["history_summary"]["sample_size"] == 16
    assert Decimal(s01["history_summary"]["on_time_rate"]) >= 0

    s10 = call(
        tools,
        "procurement_get_supplier_profile",
        {"supplier_id": "S10", "as_of_date": AS_OF},
    )
    assert s10["history_summary"]["insufficient_history"] is True
    assert s10["history_summary"]["on_time_rate"] is None
    assert s10["history_summary"]["sample_size"] == 0
    assert all(not row["quote_id"].endswith("-F") for row in s10["quotes"])

    s05 = call(
        tools,
        "procurement_get_supplier_profile",
        {"supplier_id": "S05", "as_of_date": AS_OF},
    )
    # Undelivered record (actual_date null) is excluded from the denominator.
    assert s05["history_summary"]["delivered_lines"] == 15

    with pytest.raises(Problem) as exc:
        call(
            tools,
            "procurement_get_supplier_profile",
            {"supplier_id": "S99", "as_of_date": AS_OF},
        )
    assert exc.value.status == 404
    assert exc.value.code == "supplier_not_found"


def test_compare_supplier_costs_uses_decimal_eur_and_excludes_invalid(tools):
    result = call(
        tools,
        "procurement_compare_costs",
        {"product_id": PRODUCT, "quantity": 500, "as_of_date": AS_OF},
    )
    assert result["status"] == "ok"
    assert result["total"] >= 2
    totals = [Decimal(row["total_cost_eur"]) for row in result["rows"]]
    assert totals == sorted(totals)
    for row in result["rows"]:
        for key in ("unit_price_eur", "line_cost_eur", "fixed_shipping_eur", "total_cost_eur"):
            assert isinstance(row[key], str)
            assert MONEY_RE.fullmatch(row[key])
        assert Decimal(row["total_cost_eur"]) == (
            Decimal(row["unit_price_eur"]) * row["quantity"] + Decimal(row["fixed_shipping_eur"])
        )
        assert row["currency"] == "EUR"
        assert row["data_origin"] == "synthetic:procurement_v1"
        assert row["supplier_id"] not in ("S03", "S09")
        assert not row["quote_id"].endswith(("-E", "-F"))
    assert result["cheapest_total_cost_eur"] == result["rows"][0]["total_cost_eur"]

    filtered = call(
        tools,
        "procurement_compare_costs",
        {
            "product_id": PRODUCT,
            "quantity": 500,
            "as_of_date": AS_OF,
            "supplier_ids": ["S01"],
        },
    )
    assert [row["supplier_id"] for row in filtered["rows"]] == ["S01"]


def test_evaluate_delivery_risk_handles_missing_history_and_late_lead_time(tools):
    unknown = call(
        tools,
        "procurement_evaluate_delivery_risk",
        {
            "supplier_id": "S10",
            "product_id": PRODUCT,
            "deadline_days": 30,
            "as_of_date": AS_OF,
        },
    )
    assert unknown["risk_level"] == "unknown"
    assert unknown["insufficient_history"] is True
    assert unknown["on_time_rate"] is None
    assert unknown["sample_size"] == 0
    assert unknown["can_deliver_in_time"] is True

    late = call(
        tools,
        "procurement_evaluate_delivery_risk",
        {
            "supplier_id": "S01",
            "product_id": PRODUCT,
            "deadline_days": 1,
            "as_of_date": AS_OF,
        },
    )
    assert late["risk_level"] == "high"
    assert late["can_deliver_in_time"] is False
    assert late["lead_time_margin_days"] < 0
    assert "lead_time_exceeds_deadline" in late["risk_reasons"]

    ok = call(
        tools,
        "procurement_evaluate_delivery_risk",
        {
            "supplier_id": "S01",
            "product_id": PRODUCT,
            "deadline_days": 30,
            "as_of_date": AS_OF,
        },
    )
    assert ok["can_deliver_in_time"] is True
    assert ok["lead_time_margin_days"] >= 9
    assert ok["risk_level"] in ("low", "medium", "high")
    assert Decimal("0") <= Decimal(ok["on_time_rate"]) <= Decimal("1")


# ---------------------------------------------------------------------------
# Exclusions / four strategies / gap explanation
# ---------------------------------------------------------------------------


def test_infeasible_exclusions_cover_all_required_reasons(tools):
    base = options(tools)
    by_quote = {item["quote_id"]: item["reasons"] for item in base["excluded"]}
    assert "supplier_frozen" in by_quote["Q-S03-P-BEV-001-C"]
    assert "quote_expired" in by_quote["Q-S01-P-BEV-001-E"]
    assert by_quote["Q-S02-P-BEV-001-C"] == ["exceeds_capacity"]
    assert not any(quote_id.endswith("-F") for quote_id in by_quote)

    below_moq = options(tools, quantity=10, budget_eur=None)
    reasons = {item["quote_id"]: item["reasons"] for item in below_moq["excluded"]}
    assert "below_moq" in reasons["Q-S01-P-BEV-001-C"]
    assert below_moq["candidate_count"] == 0

    too_many = options(
        tools,
        product_id="P-GRO-001",
        quantity=700,
        deadline_days=30,
        budget_eur=None,
    )
    reasons = {item["quote_id"]: item["reasons"] for item in too_many["excluded"]}
    assert reasons["Q-S08-P-GRO-001-C"] == ["exceeds_max_qty"]

    too_slow = options(tools, deadline_days=1, budget_eur=None)
    assert any("exceeds_deadline" in item["reasons"] for item in too_slow["excluded"])
    assert too_slow["plan_count"] == 0

    too_expensive = options(tools, budget_eur="1.00")
    assert too_expensive["exclusion_summary"]["over_budget"] > 0
    assert too_expensive["candidate_count"] == 0
    assert too_expensive["status"] == "no_feasible_plan"
    assert too_expensive["plan_count"] == 0
    assert too_expensive["plan_gap"]["shortfall"] == 3
    assert too_expensive["plan_gap"]["note"]
    assert set(too_expensive["missing_strategies"].values()) == {"no_feasible_candidate"}


def test_generate_options_produces_four_strategies_and_multi_constraint(tools):
    result = options(tools)
    assert result["status"] == "ok"
    assert result["plan_count"] == 4
    assert set(result["available_strategies"]) == {
        "min_unit_price",
        "fastest_delivery",
        "history_stability",
        "multi_constraint",
    }
    assert result["plan_gap"] == {"shortfall": 0, "note": None}
    assert result["writes"] is False
    assert result["preview_only"] is True
    assert result["data_origin"] == "synthetic:procurement_v1"
    assert result["synthetic"] is True
    assert result["currency"] == "EUR"
    assert result["future_quotes_hidden"] is True
    assert set(result["missing_strategies"]) == set()
    for plan in result["plans"]:
        assert plan["feasible"] is True
        assert plan["writes"] is False
        assert plan["preview_only"] is True
        assert plan["currency"] == "EUR"
        assert plan["data_origin"] == "synthetic:procurement_v1"
        assert plan["gap_rate"] == "0.0000"
        assert plan["gap_qty"] == 0
        assert sum(line["qty"] for line in plan["lines"]) == 500
        assert Decimal(plan["total_cost_eur"]) == (
            Decimal(plan["total_line_cost_eur"]) + Decimal(plan["fixed_cost_eur"])
        )
        if plan["strategy"] == "multi_constraint":
            assert plan["cap_enforced"] is True
            assert plan["concentration_within_cap"] is True
            assert len(plan["supplier_ids"]) >= 3
            assert Decimal(plan["supplier_concentration"]) <= Decimal("0.40")
            assert Decimal("0") < Decimal(plan["hhi"]) <= Decimal("1")
            assert plan["expected_on_time_rate"] is not None
        else:
            assert plan["cap_enforced"] is False
            assert plan["supplier_concentration"] == "1.0000"
            assert plan["concentration_within_cap"] is False

    fastest = _plan(result, "fastest_delivery")
    leads = [
        line["lead_time_days"]
        for plan in result["plans"]
        if plan["cap_enforced"] is False
        for line in plan["lines"]
    ]
    assert fastest["max_lead_time_days"] == min(leads)


def test_generate_options_explains_plan_gap_when_fewer_than_three(tools):
    full = options(tools)
    single_costs = [
        Decimal(plan["total_cost_eur"])
        for plan in full["plans"]
        if plan["strategy"] != "multi_constraint"
    ]
    cheapest = min(single_costs)
    tight = options(tools, budget_eur=format(cheapest, "f"))
    assert tight["status"] == "ok"
    assert "multi_constraint" in tight["missing_strategies"] or tight["plan_gap"]["shortfall"] > 0
    assert tight["plan_gap"]["note"]
    if tight["plan_count"] < 3:
        assert tight["plan_gap"]["shortfall"] == 3 - tight["plan_count"]


def test_plan_amounts_are_decimal_strings_in_eur(tools):
    result = options(tools)
    for plan in result["plans"]:
        for key in ("total_cost_eur", "total_line_cost_eur", "fixed_cost_eur"):
            assert isinstance(plan[key], str)
            assert MONEY_RE.fullmatch(plan[key])
        assert Decimal(plan["total_cost_eur"]) == (
            Decimal(plan["total_line_cost_eur"]) + Decimal(plan["fixed_cost_eur"])
        )
        for line in plan["lines"]:
            assert MONEY_RE.fullmatch(line["unit_price_eur"])
            assert MONEY_RE.fullmatch(line["line_cost_eur"])
            assert Decimal(line["line_cost_eur"]) == (Decimal(line["unit_price_eur"]) * line["qty"])
            assert line["currency"] == "EUR"


# ---------------------------------------------------------------------------
# Simulation (gap / budget / concentration / HHI / expected on-time)
# ---------------------------------------------------------------------------


def test_simulate_plan_computes_cost_gap_budget_concentration_and_hhi(tools):
    result = options(tools)
    multi = _plan(result, "multi_constraint")
    lines = [
        {"supplier_id": line["supplier_id"], "quote_id": line["quote_id"], "qty": line["qty"]}
        for line in multi["lines"]
    ]
    simulated = call(
        tools,
        "procurement_simulate_plan",
        {
            "product_id": PRODUCT,
            "required_qty": 500,
            "as_of_date": AS_OF,
            "lines": lines,
            "budget_eur": "50000.00",
            "deadline_days": 30,
            "concentration_cap": "0.40",
        },
    )
    assert simulated["writes"] is False
    assert simulated["preview_only"] is True
    assert simulated["feasible"] is True
    assert simulated["total_cost_eur"] == multi["total_cost_eur"]
    assert simulated["gap_qty"] == 0
    assert simulated["gap_rate"] == "0.0000"
    assert simulated["budget_violation"] is False
    assert simulated["over_budget_eur"] == "0.00"
    assert simulated["supplier_concentration"] == multi["supplier_concentration"]
    assert simulated["hhi"] == multi["hhi"]
    assert simulated["concentration_violation"] is False
    assert Decimal(simulated["expected_on_time_rate"]) >= 0
    assert simulated["violations"] == []
    assert simulated["constraint_satisfaction_rate"] == "1.0000"

    first = _plan(result, "min_unit_price")["lines"][0]
    violating = call(
        tools,
        "procurement_simulate_plan",
        {
            "product_id": PRODUCT,
            "required_qty": 600,
            "as_of_date": AS_OF,
            "lines": [
                {
                    "supplier_id": first["supplier_id"],
                    "quote_id": first["quote_id"],
                    "qty": first["qty"],
                }
            ],
            "budget_eur": "1.00",
            "deadline_days": 1,
            "concentration_cap": "0.40",
        },
    )
    assert violating["feasible"] is False
    assert violating["gap_qty"] == 100
    assert violating["gap_rate"] == "0.1667"
    assert violating["budget_violation"] is True
    assert Decimal(violating["over_budget_eur"]) > 0
    assert violating["concentration_violation"] is True
    assert violating["supplier_concentration"] == "1.0000"
    assert violating["hhi"] == "1.0000"
    constraints = {item["constraint"] for item in violating["violations"]}
    assert {"demand_gap", "budget", "lead_time", "supplier_concentration"} <= constraints
    assert Decimal(violating["constraint_satisfaction_rate"]) < Decimal("1")


def test_simulate_plan_rejects_invalid_quotes_and_suppliers(tools):
    base = {
        "product_id": PRODUCT,
        "required_qty": 100,
        "as_of_date": AS_OF,
    }
    cases = (
        (
            {"supplier_id": "S01", "quote_id": "Q-UNKNOWN", "qty": 100},
            404,
            "quote_not_found",
        ),
        (
            {"supplier_id": "S99", "quote_id": "Q-S01-P-BEV-001-C", "qty": 100},
            404,
            "supplier_not_found",
        ),
        (
            {"supplier_id": "S01", "quote_id": "Q-S01-P-BEV-001-E", "qty": 100},
            422,
            "quote_not_valid_for_as_of",
        ),
        (
            {"supplier_id": "S03", "quote_id": "Q-S03-P-BEV-001-C", "qty": 100},
            422,
            "supplier_frozen",
        ),
        (
            {"supplier_id": "S01", "quote_id": "Q-S02-P-BEV-001-C", "qty": 100},
            422,
            "quote_supplier_mismatch",
        ),
        (
            {"supplier_id": "S01", "quote_id": "Q-S01-P-DAI-001-C", "qty": 100},
            422,
            "quote_product_mismatch",
        ),
    )
    for line, status, code in cases:
        with pytest.raises(Problem) as exc:
            call(tools, "procurement_simulate_plan", {**base, "lines": [line]})
        assert exc.value.status == status
        assert exc.value.code == code


# ---------------------------------------------------------------------------
# Tradeoff table / cross-domain isolation
# ---------------------------------------------------------------------------


def test_explain_procurement_tradeoff_returns_structured_table(tools):
    result = call(tools, "procurement_explain_tradeoff", dict(DEMAND))
    assert result["status"] == "ok"
    assert result["data_origin"] == "synthetic:procurement_v1"
    assert result["synthetic"] is True
    assert "strategy" in result["columns"]
    assert len(result["rows"]) == result["plan_count"] == 4
    for row in result["rows"]:
        assert row["data_origin"] == "synthetic:procurement_v1"
        assert row["currency"] == "EUR"
        assert MONEY_RE.fullmatch(row["total_cost_eur"])
        assert row["pros"] and row["cons"]
        assert "expected_on_time_rate" in row
        assert "supplier_concentration" in row
    assert result["plan_gap"]["note"] is None
    assert "模拟口径" in result["note"]


def test_all_procurement_outputs_are_labelled_and_isolated_from_vn2_execution(tools):
    option_result = options(tools)
    multi = _plan(option_result, "multi_constraint")
    lines = [
        {"supplier_id": line["supplier_id"], "quote_id": line["quote_id"], "qty": line["qty"]}
        for line in multi["lines"]
    ]
    results = {
        "procurement_get_demand": call(tools, "procurement_get_demand", dict(DEMAND)),
        "procurement_list_suppliers": call(tools, "procurement_list_suppliers", {}),
        "procurement_get_supplier_profile": call(
            tools,
            "procurement_get_supplier_profile",
            {"supplier_id": "S01", "as_of_date": AS_OF},
        ),
        "procurement_compare_costs": call(
            tools,
            "procurement_compare_costs",
            {"product_id": PRODUCT, "quantity": 500, "as_of_date": AS_OF},
        ),
        "procurement_evaluate_delivery_risk": call(
            tools,
            "procurement_evaluate_delivery_risk",
            {
                "supplier_id": "S01",
                "product_id": PRODUCT,
                "deadline_days": 30,
                "as_of_date": AS_OF,
            },
        ),
        "procurement_generate_options": option_result,
        "procurement_simulate_plan": call(
            tools,
            "procurement_simulate_plan",
            {
                "product_id": PRODUCT,
                "required_qty": 500,
                "as_of_date": AS_OF,
                "lines": lines,
            },
        ),
        "procurement_explain_tradeoff": call(tools, "procurement_explain_tradeoff", dict(DEMAND)),
    }
    assert set(results) == set(PROCUREMENT_TOOLS)
    forbidden = (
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
    for name, result in results.items():
        assert result["data_origin"] in (
            "derived:vn2_demand",
            "synthetic:procurement_v1",
        )
        assert result["synthetic"] is True
        assert result["evidence"]["data_origin"] == result["data_origin"]
        assert len(result["evidence"]["catalog_digest"]) == 64
        assert "data_origin_breakdown" in result
        assert "synthetic_note" in result
        encoded = json.dumps(result, ensure_ascii=False).lower()
        for token in forbidden:
            assert token.lower() not in encoded, (name, token)


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("procurement_get_supplier_profile", {"supplier_id": "S01", "as_of_date": "2024-13-01"}),
        ("procurement_compare_costs", {"product_id": PRODUCT, "quantity": 0}),
        ("procurement_generate_options", {**DEMAND, "as_of_date": "2024/01/15"}),
        ("procurement_generate_options", {**DEMAND, "budget_eur": "abc"}),
        ("procurement_generate_options", {**DEMAND, "budget_eur": "0.00"}),
        ("procurement_generate_options", {**DEMAND, "concentration_cap": "0"}),
        ("procurement_generate_options", {**DEMAND, "concentration_cap": "1.5"}),
        ("procurement_simulate_plan", {"product_id": PRODUCT, "required_qty": 10}),
    ],
)
def test_procurement_argument_validation(tools, name, arguments):
    with pytest.raises(Problem) as exc:
        call(tools, name, arguments)
    assert exc.value.status == 422


# ---------------------------------------------------------------------------
# HTTP API: authentication, validation, pure computation
# ---------------------------------------------------------------------------


def _login(client, store, who="buyer"):
    credential = issue_session(store, who)
    response = client.post(
        "/api/auth/login", json={"credential": credential}, headers={"X-Ops-UI": "1"}
    )
    assert response.status_code == 200
    return {"X-Ops-UI": "1"}


def _table_counts(store):
    tables = ("runs", "proposals", "vn2_proposals", "audit", "conversations", "feedback")
    with store.connect() as db:
        return {
            table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in tables
        }


def test_procurement_api_requires_authentication_and_csrf(store):
    with TestClient(create_app(store=store)) as client:
        assert client.get("/api/procurement/suppliers").status_code == 401
        assert client.post("/api/procurement/options", json=DEMAND).status_code == 401
        headers = _login(client, store)
        missing_csrf = client.post("/api/procurement/options", json=DEMAND)
        assert missing_csrf.status_code == 403
        assert missing_csrf.json()["error"] == "csrf_header_required"
        bad_query = client.get("/api/procurement/suppliers?status=bogus", headers=headers)
        assert bad_query.status_code == 422
        extra = client.post(
            "/api/procurement/options", json={**DEMAND, "tenant": "B"}, headers=headers
        )
        assert extra.status_code == 422
        assert extra.json()["error"] == "invalid_request"
        assert "B" not in extra.text


def test_procurement_api_computes_read_only_without_persisting(store):
    with TestClient(create_app(store=store)) as client:
        headers = _login(client, store)
        before = _table_counts(store)
        suppliers = client.get(
            "/api/procurement/suppliers",
            params={"status": "active", "product_group": "beverages", "as_of_date": AS_OF},
            headers=headers,
        )
        assert suppliers.status_code == 200
        payload = suppliers.json()
        assert payload["total"] >= 1
        assert payload["data_origin"] == "synthetic:procurement_v1"
        assert payload["synthetic"] is True
        assert all(row["status"] == "active" for row in payload["rows"])
        assert all("beverages" in row["product_groups"] for row in payload["rows"])

        computed = client.post("/api/procurement/options", json=DEMAND, headers=headers)
        assert computed.status_code == 200
        result = computed.json()
        assert result["status"] == "ok"
        assert result["writes"] is False
        assert result["preview_only"] is True
        assert result["plan_count"] == 4
        assert result["data_origin"] == "synthetic:procurement_v1"
        assert result["synthetic"] is True
        assert all(plan["feasible"] is True for plan in result["plans"])
        comparison = result["comparison"]
        assert comparison["within_cap_count"] == 1
        assert comparison["baseline"]["total_cost_eur"] == "9000.00"
        assert comparison["within_cap"]["total_cost_eur"] == "9371.09"
        assert comparison["cost_delta_eur"] == "371.09"
        assert comparison["lead_delta_days"] == 10
        for overrides, count in [
            ({"concentration_cap": "1"}, 4),
            ({"concentration_cap": "0.01"}, 0),
            ({"budget_eur": "1.00"}, 0),
        ]:
            response = client.post(
                "/api/procurement/options", json=DEMAND | overrides, headers=headers
            )
            assert response.status_code == 200
            summary = response.json()["comparison"]
            assert summary["within_cap_count"] == count
            assert summary["cost_delta_eur"] == ("0.00" if count else None)
            assert summary["lead_delta_days"] == (0 if count else None)
            assert (summary["baseline"] is None) == ("budget_eur" in overrides)
            assert (summary["within_cap"] is None) == (count == 0)
        assert "prepare_replenishment_plan" not in computed.text
        after = _table_counts(store)
        assert after == before


def test_procurement_intents_use_real_read_contracts(tools):
    from operations.intent import propose

    profile = propose("截至2024-01-15查供应商S01档案")
    supplier = call(tools, profile.tool, profile.arguments.model_dump(exclude_unset=True))
    assert supplier["data_origin"] == "synthetic:procurement_v1"
    assert supplier["history_summary"]["sample_size"] == 16
    compare = propose("截至2024-01-15比价商品P-BEV-001 500件")
    result = call(tools, compare.tool, compare.arguments.model_dump(exclude_unset=True))
    assert result["status"] == "ok" and result["total"] >= 2
    for row in result["rows"]:
        assert row["currency"] == "EUR"
        assert Decimal(row["total_cost_eur"]) == Decimal(row["unit_price_eur"]) * 500 + Decimal(
            row["fixed_shipping_eur"]
        )
