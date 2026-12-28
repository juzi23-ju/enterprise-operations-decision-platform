"""Synthetic tests for VN2 read-only business tools (P4A).

All data is synthetic in-memory rows; no real CSV is read. The fake repository
still runs the real P1 tenant/as-of guard (``validate_access``).
"""

from __future__ import annotations

import pytest

from app.agent.contracts import RiskLevel
from operations.security import Actor, Problem
from operations.tools import Tools
from operations.vn2_domain import Vn2Domain
from operations.vn2_forecast import forecast
from operations.vn2_guard import DatasetScope, validate_access
from operations.vn2_repository import HistoryRow, HistorySlice

BUYER = Actor(id="buyer", tenant="A", role="buyer", session="s-buyer")
OTHER = Actor(id="other", tenant="B", role="admin", session="s-other")
COMBOS = (("s1", "p1"), ("s1", "p2"), ("s2", "p1"))
MISSING_ROW = ("s2", "p1", 5)
LAST_WEEK = 133


def _sales_qty(store_index: int, product_index: int, week: int) -> int:
    return 8 + ((week * 3 + store_index * 2 + product_index) % 7)


def _build_rows() -> list[HistoryRow]:
    rows: list[HistoryRow] = []
    for store_index, store_id in enumerate(("s1", "s2")):
        for product_index, product_id in enumerate(("p1", "p2")):
            if (store_id, product_id) not in COMBOS:
                continue
            for week in range(1, LAST_WEEK + 1):
                if (store_id, product_id, week) == MISSING_ROW:
                    continue
                rows.append(
                    HistoryRow(
                        store_id=store_id,
                        product_id=product_id,
                        week_idx=week,
                        sales_qty=_sales_qty(store_index, product_index, week),
                        in_stock=week % 9 != 0,
                    )
                )
    rows.sort(key=lambda row: (row.store_id, row.product_id, row.week_idx))
    return rows


def _expected_on_hand(rows, store_id: str, product_id: str, week: int) -> int:
    in_stock_values: list[int] = []
    all_values: list[int] = []
    for row in rows:
        if (
            row.store_id == store_id
            and row.product_id == product_id
            and week - 13 <= row.week_idx <= week - 1
        ):
            all_values.append(row.sales_qty)
            if row.in_stock:
                in_stock_values.append(row.sales_qty)
    source = in_stock_values or all_values
    if not source:
        return 0
    return (2 * sum(source) + len(source) - 1) // len(source)


class FakeRepository:
    """Repository stub that still runs the real P1 tenant/as-of guard."""

    def __init__(self, rows, *, tenant: str = "A"):
        self.rows = tuple(rows)
        self.scope = DatasetScope(dataset="history", tenant=tenant)
        self.calls: list[dict] = []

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
        self.calls.append(
            {
                "store_id": store_id,
                "product_id": product_id,
                "week_from": week_from,
                "week_to": week_to,
                "as_of_week": as_of_week,
            }
        )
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
            data_origin="real:vn2",
            week_index_base=1,
            result_hash="fake-result-hash",
        )


class FakeKnowledge:
    def search(self, actor, query, strategy, top_k):
        return {"query": query, "strategy": strategy, "top_k": top_k, "hits": []}


@pytest.fixture
def repository():
    return FakeRepository(_build_rows())


@pytest.fixture
def tools(repository):
    return Tools(FakeKnowledge(), vn2=Vn2Domain(repository))


def call(tools, name, arguments, actor=BUYER):
    return tools.execute(actor, name, arguments)


# ---------------------------------------------------------------------------
# Registry / specs
# ---------------------------------------------------------------------------


def test_specs_are_all_read_and_include_vn2_tools(tools):
    specs = tools.specs()
    names = [spec.name for spec in specs]
    for name in (
        "platform_status",
        "search_knowledge",
        "synthetic_echo",
        "query_sales_history",
        "query_inventory_position",
        "query_in_transit",
        "forecast_demand",
        "evaluate_policy_candidate",
        "prepare_replenishment_plan",
    ):
        assert name in names
    assert all(spec.risk == RiskLevel.READ for spec in specs)
    assert all(item["risk"] == "read" for item in tools.metadata())
    assert all(item["type"] == "function" for item in tools.openai())
    status = call(tools, "platform_status", {})
    assert status["business"] == "vn2_and_procurement_read_tools"
    assert status["writes"] is False
    assert status["fine_tuning"] == "deferred"
    echo = call(tools, "synthetic_echo", {"text": "hi"})
    assert echo == {"text": "hi", "data_origin": "synthetic:platform", "side_effects": 0}
    assert call(tools, "search_knowledge", {"query": "规则"})["query"] == "规则"


def test_default_vn2_domain_is_constructed_lazily():
    tools = Tools(FakeKnowledge())
    assert tools._vn2 is None
    assert any(spec.name == "forecast_demand" for spec in tools.specs())
    assert call(tools, "platform_status", {})["business"] == "vn2_and_procurement_read_tools"
    assert tools._vn2 is None


# ---------------------------------------------------------------------------
# Normal paths for the six tools
# ---------------------------------------------------------------------------


def test_query_sales_history_paginates_without_zero_fill(tools):
    result = call(
        tools,
        "query_sales_history",
        {
            "store_id": "s2",
            "product_id": "p1",
            "week_from": 1,
            "week_to": 10,
            "as_of_week": 10,
        },
    )
    assert result["total"] == 9  # missing week 5 is reported as absent, not zero-filled
    assert all(row["week_idx"] != 5 for row in result["rows"])
    weeks = [row["week_idx"] for row in result["rows"]]
    assert weeks == sorted(weeks)
    assert set(result["rows"][0]) == {
        "store_id",
        "product_id",
        "week_idx",
        "sales_qty",
        "in_stock",
    }
    evidence = result["evidence"]
    assert evidence["data_origin"] == "real:vn2"
    assert evidence["as_of_week"] == 10
    assert evidence["source"] == "repository"
    assert result["data_origin"] == "real:vn2"
    page = call(
        tools,
        "query_sales_history",
        {
            "store_id": "s2",
            "product_id": "p1",
            "week_from": 1,
            "week_to": 10,
            "as_of_week": 10,
            "limit": 3,
            "offset": 2,
        },
    )
    assert page["total"] == 9
    assert page["returned"] == 3
    assert page["limit"] == 3
    assert page["offset"] == 2
    assert page["has_more"] is True
    assert [row["week_idx"] for row in page["rows"]] == [3, 4, 6]


def test_query_inventory_position_and_in_transit_are_derived(tools, repository):
    result = call(
        tools,
        "query_inventory_position",
        {"state_version": "derived-asof-40", "limit": 2, "offset": 0},
    )
    assert result["state_version"] == "derived-asof-40"
    assert result["data_origin"] == "derived:vn2_initial_state"
    assert "非历史真实库存快照" in result["note"]
    assert result["total"] == 3
    assert result["returned"] == 2
    assert result["has_more"] is True
    assert all(isinstance(row["on_hand"], int) for row in result["rows"])
    evidence = result["evidence"]
    assert evidence["data_origin"] == "derived:vn2_initial_state"
    assert evidence["state_version"] == "derived-asof-40"
    assert evidence["as_of_week"] == 39
    assert evidence["source"] == "repository"
    assert evidence["real_inventory_snapshot"] is False
    page2 = call(
        tools,
        "query_inventory_position",
        {"state_version": "derived-asof-40", "limit": 2, "offset": 2},
    )
    assert page2["returned"] == 1
    assert page2["has_more"] is False
    full = call(tools, "query_inventory_position", {"state_version": "derived-asof-40"})
    for row in full["rows"]:
        expected = _expected_on_hand(repository.rows, row["store_id"], row["product_id"], week=40)
        assert row["on_hand"] == expected

    transit = call(tools, "query_in_transit", {"state_version": "derived-asof-40"})
    assert transit["data_origin"] == "derived:vn2_initial_state"
    assert transit["total"] == 3
    assert all(row["in_transit"] == 0 for row in transit["rows"])
    assert all(row["in_transit_buckets"] == [] for row in transit["rows"])
    assert "在途" in transit["note"]
    assert transit["evidence"]["state_version"] == "derived-asof-40"
    assert transit["evidence"]["in_transit_derived_by_p3"] is False


def test_forecast_demand_uses_registered_candidate_and_filters_scope(tools, repository):
    result = call(tools, "forecast_demand", {"as_of_week": 20, "horizon": 1, "store_id": "s1"})
    assert result["candidate_id"] == "ma13_cov3_sf0"
    assert result["method"] == "ma13"
    assert result["total"] == 2
    assert {row["product_id"] for row in result["rows"]} == {"p1", "p2"}
    for row in result["rows"]:
        assert isinstance(row["weekly_demand"], float)
        assert isinstance(row["sigma"], float)
    assert "in_stock=True" in result["caliber"]
    evidence = result["evidence"]
    assert evidence["data_origin"] == "derived:observed_sales_proxy"
    assert evidence["as_of_week"] == 20
    assert evidence["source"] == "forecast"
    assert evidence["candidate_id"] == "ma13_cov3_sf0"
    assert evidence["strategy_version"] == "ma13_cov3_sf0"
    assert evidence["method"] == "ma13"
    assert evidence["source_weeks_max"] == 20
    assert result["data_origin"] == "derived:observed_sales_proxy"

    p3 = forecast(
        [row for row in repository.rows if row.week_idx <= 20],
        20,
        1,
        {"method": "ma13", "alpha": 0.3},
    )
    by_key = {(row["store_id"], row["product_id"]): row for row in result["rows"]}
    for key, item in p3.items():
        if key[0] == "s1":
            assert by_key[key]["weekly_demand"] == pytest.approx(item.weekly_forecast)
            assert by_key[key]["sigma"] == pytest.approx(item.sigma)


def test_evaluate_policy_candidate_returns_string_money_and_evidence(tools):
    arguments = {"candidate_id": "ma13_cov3_sf0", "window_start": 62}
    result = call(tools, "evaluate_policy_candidate", arguments)
    assert result["candidate_id"] == "ma13_cov3_sf0"
    assert result["window_id"] == "dev_w062"
    assert result["window_start"] == 62
    assert result["split"] == "development"
    assert result["currency"] == "EUR"
    for key in ("total_cost", "holding_cost", "lost_cost"):
        assert isinstance(result[key], str)
    for key in ("total", "holding", "lost"):
        assert isinstance(result["cost"][key], str)
    assert isinstance(result["fill_rate"], (float, type(None)))
    assert "4334" in result["note"]
    evidence = result["evidence"]
    assert evidence["source"] == "backtest"
    assert evidence["data_origin"] == "derived:vn2_backtest"
    assert evidence["candidate_id"] == "ma13_cov3_sf0"
    assert evidence["strategy_version"] == "ma13_cov3_sf0"
    assert evidence["official_replay"] is False
    assert evidence["official_benchmark_4334_used"] is False
    assert result == call(tools, "evaluate_policy_candidate", arguments)
    validation = call(
        tools,
        "evaluate_policy_candidate",
        {"candidate_id": "ma13_cov3_sf0", "window_start": 110},
    )
    assert validation["split"] == "validation"
    assert validation["window_id"] == "val_w110"


def test_prepare_replenishment_plan_is_deterministic_preview(tools):
    arguments = {"state_version": "derived-asof-40"}
    first = call(tools, "prepare_replenishment_plan", arguments)
    second = call(tools, "prepare_replenishment_plan", arguments)
    assert first["status"] == "preview_only"
    assert first["writes"] is False
    assert first["plan_digest"] == second["plan_digest"]
    assert len(first["plan_digest"]) == 64
    summary = first["summary"]
    assert summary["combo_count"] == 3
    assert summary["sample_size"] == 3
    assert len(first["sample"]) == 3
    assert summary["total_units"] == sum(entry["order_qty"] for entry in first["sample"])
    assert summary["nonzero_order_count"] == sum(
        1 for entry in first["sample"] if entry["order_qty"] > 0
    )
    assert all(isinstance(entry["order_qty"], int) for entry in first["sample"])
    assert first["data_origin"] == "derived:vn2_replenishment_plan"
    evidence = first["evidence"]
    assert evidence["writes"] is False
    assert evidence["source"] == "forecast+policy"
    assert evidence["candidate_id"] == "ma13_cov3_sf0"
    assert evidence["strategy_version"] == "ma13_cov3_sf0"
    assert evidence["state_version"] == "derived-asof-40"
    assert evidence["plan_digest"] == first["plan_digest"]
    filtered = call(
        tools,
        "prepare_replenishment_plan",
        {"state_version": "derived-asof-40", "store_id": "s1"},
    )
    assert filtered["summary"]["combo_count"] == 2
    assert filtered["plan_digest"] != first["plan_digest"]
    assert all(entry["store_id"] == "s1" for entry in filtered["sample"])


def test_prepare_plan_caps_sample_at_twenty_entries():
    rows: list[HistoryRow] = []
    for index in range(25):
        for week in range(1, 22):
            rows.append(HistoryRow(f"s{index:02d}", "p1", week, 10 + index, True))
    tools = Tools(FakeKnowledge(), vn2=Vn2Domain(FakeRepository(rows)))
    result = call(tools, "prepare_replenishment_plan", {"state_version": "derived-asof-21"})
    assert result["summary"]["combo_count"] == 25
    assert result["summary"]["sample_size"] == 20
    assert len(result["sample"]) == 20
    assert result["summary"]["nonzero_order_count"] == 25


def test_every_vn2_tool_returns_complete_evidence(tools):
    cases = (
        ("query_sales_history", {"week_from": 1, "week_to": 3, "as_of_week": 3}),
        ("query_inventory_position", {"state_version": "derived-asof-40"}),
        ("query_in_transit", {"state_version": "derived-asof-40"}),
        ("forecast_demand", {"as_of_week": 20}),
        ("evaluate_policy_candidate", {"candidate_id": "ma13_cov3_sf0", "window_start": 62}),
        ("prepare_replenishment_plan", {"state_version": "derived-asof-40"}),
    )
    for name, arguments in cases:
        result = call(tools, name, arguments)
        evidence = result["evidence"]
        assert isinstance(evidence, dict)
        assert evidence["data_origin"].startswith(("real:", "derived:", "synthetic:"))
        assert result["data_origin"] == evidence["data_origin"]
        assert evidence["source"]
        assert "as_of_week" in evidence or "state_version" in evidence
        if name in ("forecast_demand", "evaluate_policy_candidate", "prepare_replenishment_plan"):
            assert evidence["candidate_id"]
            assert evidence["strategy_version"]


# ---------------------------------------------------------------------------
# Security / boundary rejections
# ---------------------------------------------------------------------------


def test_cross_tenant_is_rejected_by_repository_guard(tools):
    with pytest.raises(Problem) as exc:
        call(
            tools,
            "query_sales_history",
            {"week_from": 1, "week_to": 5, "as_of_week": 5},
            actor=OTHER,
        )
    assert exc.value.status == 403
    assert exc.value.code == "cross_tenant_forbidden"
    for name, arguments in (
        ("query_inventory_position", {"state_version": "derived-asof-40"}),
        ("forecast_demand", {"as_of_week": 5}),
        ("evaluate_policy_candidate", {"candidate_id": "ma13_cov3_sf0", "window_start": 62}),
        ("prepare_replenishment_plan", {"state_version": "derived-asof-40"}),
    ):
        with pytest.raises(Problem) as exc:
            call(tools, name, arguments, actor=OTHER)
        assert exc.value.status == 403


def test_week_range_as_of_and_limit_rejections(tools):
    bad_requests = (
        ("query_sales_history", {"week_from": 1, "week_to": 6, "as_of_week": 5}),
        ("query_sales_history", {"week_from": 5, "week_to": 1, "as_of_week": 5}),
        ("query_sales_history", {"week_from": 1, "week_to": 5, "as_of_week": 134}),
        ("query_sales_history", {"week_from": 1, "week_to": 5, "as_of_week": 0}),
        ("query_sales_history", {"week_from": 1, "week_to": 5, "as_of_week": 5, "limit": 501}),
        ("query_sales_history", {"week_from": 1, "week_to": 5, "as_of_week": 5, "limit": 0}),
        ("query_sales_history", {"week_from": 1, "week_to": 5, "as_of_week": 5, "offset": -1}),
        ("query_sales_history", {"week_from": 1, "week_to": 5}),
        ("forecast_demand", {"as_of_week": 134}),
        ("forecast_demand", {"as_of_week": 10, "horizon": 9}),
        ("forecast_demand", {"as_of_week": 10, "horizon": 0}),
        ("forecast_demand", {"as_of_week": 10, "limit": 501}),
        ("query_inventory_position", {"state_version": "derived-asof-40", "limit": 501}),
        ("query_in_transit", {"state_version": "derived-asof-40", "offset": -1}),
    )
    for name, arguments in bad_requests:
        with pytest.raises(Problem) as exc:
            call(tools, name, arguments)
        assert exc.value.status == 422, (name, arguments)


@pytest.mark.parametrize(
    "state_version",
    [
        "derived-asof-0",
        "derived-asof-134",
        "derived-asof-040",
        "derived-asof-40x",
        "sealed-40",
        "v40",
        "",
        "../sealed/eval_demand_long.csv",
        "derived-asof-40;DROP TABLE runs",
    ],
)
def test_forged_state_version_is_rejected(tools, state_version):
    for name in ("query_inventory_position", "query_in_transit"):
        with pytest.raises(Problem) as exc:
            call(tools, name, {"state_version": state_version})
        assert exc.value.status == 422
    with pytest.raises(Problem) as exc:
        call(tools, "prepare_replenishment_plan", {"state_version": state_version})
    assert exc.value.status == 422


@pytest.mark.parametrize(
    "candidate_id",
    ["unknown_candidate", "ma13_cov9_sf0", "official_seasonal_cov4_sf0-x", ""],
)
def test_unknown_candidate_is_rejected(tools, candidate_id):
    with pytest.raises(Problem) as exc:
        call(tools, "forecast_demand", {"as_of_week": 10, "candidate_id": candidate_id})
    assert exc.value.status == 422
    with pytest.raises(Problem) as exc:
        call(
            tools,
            "evaluate_policy_candidate",
            {"candidate_id": candidate_id, "window_start": 62},
        )
    assert exc.value.status == 422
    with pytest.raises(Problem) as exc:
        call(
            tools,
            "prepare_replenishment_plan",
            {"state_version": "derived-asof-40", "candidate_id": candidate_id},
        )
    assert exc.value.status == 422


@pytest.mark.parametrize("window_start", [1, 20, 60, 130, 134, 140, 150])
def test_disallowed_and_holdout_windows_are_rejected(tools, window_start):
    with pytest.raises(Problem) as exc:
        call(
            tools,
            "evaluate_policy_candidate",
            {"candidate_id": "ma13_cov3_sf0", "window_start": window_start},
        )
    if window_start >= 134:
        assert exc.value.status == 403
        assert exc.value.code == "holdout_window_forbidden"
    else:
        assert exc.value.status == 422


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("query_sales_history", {"week_from": 1, "week_to": 5, "as_of_week": 5}),
        ("query_inventory_position", {"state_version": "derived-asof-40"}),
        ("query_in_transit", {"state_version": "derived-asof-40"}),
        ("forecast_demand", {"as_of_week": 10}),
        ("evaluate_policy_candidate", {"candidate_id": "ma13_cov3_sf0", "window_start": 62}),
        ("prepare_replenishment_plan", {"state_version": "derived-asof-40"}),
    ],
)
@pytest.mark.parametrize(
    "extra",
    [
        {"tenant": "B"},
        {"actor": "other"},
        {"role": "admin"},
        {"tenant": "B", "actor": "other", "role": "admin"},
        {"sql": "SELECT * FROM fact_weekly_sales"},
    ],
)
def test_identity_and_sql_arguments_are_rejected(tools, name, arguments, extra):
    with pytest.raises(Problem) as exc:
        call(tools, name, {**arguments, **extra})
    assert exc.value.status == 422


def test_missing_store_or_product_is_rejected_explicitly(tools):
    with pytest.raises(Problem) as exc:
        call(
            tools,
            "query_sales_history",
            {"store_id": "nope", "week_from": 1, "week_to": 5, "as_of_week": 5},
        )
    assert exc.value.status == 404
    assert exc.value.code == "store_not_found"
    with pytest.raises(Problem) as exc:
        call(
            tools,
            "query_sales_history",
            {"product_id": "nope", "week_from": 1, "week_to": 5, "as_of_week": 5},
        )
    assert exc.value.status == 404
    assert exc.value.code == "product_not_found"
    for name, arguments in (
        ("forecast_demand", {"as_of_week": 10, "store_id": "nope"}),
        ("query_inventory_position", {"state_version": "derived-asof-40", "product_id": "nope"}),
        ("query_in_transit", {"state_version": "derived-asof-40", "store_id": "nope"}),
        ("prepare_replenishment_plan", {"state_version": "derived-asof-40", "store_id": "nope"}),
    ):
        with pytest.raises(Problem) as exc:
            call(tools, name, arguments)
        assert exc.value.status == 404
    for path_id in ("../../sealed/eval_demand_long.csv", "C:/data/sealed/x.csv"):
        with pytest.raises(Problem) as exc:
            call(
                tools,
                "query_sales_history",
                {"store_id": path_id, "week_from": 1, "week_to": 5, "as_of_week": 5},
            )
        assert exc.value.status == 404


@pytest.mark.parametrize(
    "name",
    [
        "apply",
        "apply_simulated_execution",
        "write_inventory",
        "propose_order",
        "run_sql",
        "import_history",
        "query_sales_history_v2",
    ],
)
def test_unknown_and_write_tool_names_are_rejected(tools, name):
    with pytest.raises(Problem) as exc:
        call(tools, name, {})
    assert exc.value.status == 422
    assert exc.value.code == "unknown_or_write_tool_forbidden"


def test_existing_tool_rejections_are_unchanged(tools):
    with pytest.raises(Problem) as exc:
        call(tools, "synthetic_echo", {"sql": "SELECT 1"})
    assert exc.value.status == 422
    with pytest.raises(Problem) as exc:
        call(tools, "platform_status", {"tenant": "B"})
    assert exc.value.status == 422


def test_sales_intent_preserves_case_and_missing_week(tools):
    from operations.intent import propose

    proposal = propose("查门店s2商品p1第1至10周销量，截至第10周")
    result = call(tools, proposal.tool, proposal.arguments.model_dump(exclude_unset=True))
    assert result["total"] == 9
    assert {row["week_idx"] for row in result["rows"]} == set(range(1, 11)) - {5}


def test_p13_comparison_single_authorized_snapshot(store, repository):
    from decimal import Decimal

    from fastapi.testclient import TestClient

    from operations.main import create_app
    from operations.security import issue_session

    domain = Vn2Domain(repository)
    with TestClient(create_app(store=store)) as client:
        client.app.state.tools._vn2 = domain
        auth = {"Authorization": f"Bearer {issue_session(store, 'buyer')}"}
        other = {"Authorization": f"Bearer {issue_session(store, 'other')}"}
        params = {
            "baseline_id": "naive_ma8_cov3_sf0",
            "candidate_id": "ma13_cov3_sf0",
            "window_start": 62,
        }
        options = client.get("/api/vn2/strategy-options", headers=auth)
        assert options.status_code == 200
        assert all(w["window_start"] <= 126 for w in options.json()["windows"])
        assert not repository.calls
        url = "/api/vn2/strategy-comparison"
        assert (
            client.get(url, params={**params, "window_start": 134}, headers=auth).status_code == 403
        )
        assert (
            client.get(url, params={**params, "candidate_id": "missing"}, headers=auth).status_code
            == 422
        )
        assert (
            client.get(
                url, params={**params, "candidate_id": params["baseline_id"]}, headers=auth
            ).status_code
            == 422
        )
        assert client.get(url, params=params, headers=other).status_code == 403
        assert not repository.calls
        response = client.get(url, params=params, headers=auth)
        assert response.status_code == 200, response.text
        result = response.json()
        assert len(repository.calls) == 1
        assert repository.calls[0]["week_to"] == 69
        baseline, candidate = result["baseline"], result["candidate"]
        assert result["source_hash"] == "fake-result-hash"
        assert baseline["initial_on_hand_total"] == candidate["initial_on_hand_total"]
        assert baseline["demand_total"] == candidate["demand_total"]
        assert Decimal(result["delta"]["total_cost"]) == Decimal(candidate["total_cost"]) - Decimal(
            baseline["total_cost"]
        )
        assert result["delta"]["lost_units"] == candidate["lost_units"] - baseline["lost_units"]
        assert result["delta"]["fill_rate_pp"] == pytest.approx(
            (candidate["fill_rate"] - baseline["fill_rate"]) * 100
        )
        assert baseline == call(
            Tools(FakeKnowledge(), vn2=domain),
            "evaluate_policy_candidate",
            {"candidate_id": params["baseline_id"], "window_start": 62},
        )
        assert candidate == call(
            Tools(FakeKnowledge(), vn2=domain),
            "evaluate_policy_candidate",
            {"candidate_id": params["candidate_id"], "window_start": 62},
        )
        assert result["writes"] is False


@pytest.mark.parametrize(
    "delta,expected",
    [
        ({"total_cost": "0", "fill_rate_pp": -2, "lost_units": 0}, []),
        (
            {"total_cost": "-1", "fill_rate_pp": -2.01, "lost_units": 1},
            ["service_drop", "lost_units_increase"],
        ),
        ({"total_cost": "0.01", "fill_rate_pp": 0, "lost_units": 0}, ["cost_increase"]),
        ({"total_cost": "-5", "fill_rate_pp": None, "lost_units": 0}, ["fill_unavailable"]),
    ],
)
def test_p14_risk_indicators_distinguish_cost_service_and_missing(delta, expected):
    from operations.vn2_domain import strategy_alerts

    assert strategy_alerts(delta) == expected
