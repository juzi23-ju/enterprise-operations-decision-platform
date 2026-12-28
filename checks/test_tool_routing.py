"""Domain-aware tool menu routing tests (P7.11D)."""

from __future__ import annotations

import pytest

from operations.tools import Tools

GENERIC_TOOLS = {
    "platform_status",
    "search_knowledge",
    "synthetic_echo",
}
VN2_BUSINESS_TOOLS = {
    "query_sales_history",
    "query_inventory_position",
    "query_in_transit",
    "forecast_demand",
    "evaluate_policy_candidate",
    "prepare_replenishment_plan",
}
PROCUREMENT_TOOLS = {
    "procurement_get_demand",
    "procurement_list_suppliers",
    "procurement_get_supplier_profile",
    "procurement_compare_costs",
    "procurement_evaluate_delivery_risk",
    "procurement_generate_options",
    "procurement_simulate_plan",
    "procurement_explain_tradeoff",
}
ALL_TOOLS = GENERIC_TOOLS | VN2_BUSINESS_TOOLS | PROCUREMENT_TOOLS


@pytest.fixture
def tools():
    return Tools(knowledge=None)


def _menu_names(tools, message=None):
    spec_names = {spec.name for spec in tools.specs(message)}
    openai_names = {item["function"]["name"] for item in tools.openai(message)}
    assert spec_names == openai_names
    return spec_names


@pytest.mark.parametrize("keyword", ("销量", "库存", "在途", "补货", "预测", "门店"))
def test_vn2_message_hides_procurement_tools(tools, keyword):
    names = _menu_names(tools, f"请查看{keyword}")
    assert names == ALL_TOOLS - PROCUREMENT_TOOLS
    assert not any(name.startswith("procurement_") for name in names)
    assert VN2_BUSINESS_TOOLS <= names
    assert GENERIC_TOOLS <= names


@pytest.mark.parametrize(
    "keyword",
    ("采购", "供应商", "报价", "交期", "准时率", "procurement", "supplier"),
)
def test_procurement_message_hides_vn2_business_tools(tools, keyword):
    names = _menu_names(tools, f"请查看{keyword}")
    assert names == ALL_TOOLS - VN2_BUSINESS_TOOLS
    assert not (names & VN2_BUSINESS_TOOLS)
    assert PROCUREMENT_TOOLS <= names
    assert GENERIC_TOOLS <= names


def test_procurement_keyword_matching_is_case_insensitive(tools):
    names = _menu_names(tools, "Compare SUPPLIER quotes and PROCUREMENT lead time")
    assert names == ALL_TOOLS - VN2_BUSINESS_TOOLS


def test_cross_domain_message_returns_full_menu(tools):
    names = _menu_names(tools, "按门店销量预测做采购补货，并比较供应商交期")
    assert names == ALL_TOOLS
    assert len(names) == 17


@pytest.mark.parametrize(
    "message",
    (None, "", "普通问题", "库存与采购", "门店销量和供应商交期"),
)
def test_generic_tools_are_never_hidden(tools, message):
    names = _menu_names(tools, message)
    assert GENERIC_TOOLS <= names


def test_no_message_returns_full_menu(tools):
    names = _menu_names(tools)
    assert names == ALL_TOOLS
    assert len(names) == 17
    assert {spec.name for spec in tools.specs()} == ALL_TOOLS
    assert {item["function"]["name"] for item in tools.openai()} == ALL_TOOLS


def test_cross_language_routing(tools):
    assert _menu_names(tools, "Compare vendor lead time and inventory") == ALL_TOOLS
    assert _menu_names(tools, "VN2 sales history") == ALL_TOOLS - PROCUREMENT_TOOLS
    assert _menu_names(tools, "查询供货商交货期") == ALL_TOOLS - VN2_BUSINESS_TOOLS
