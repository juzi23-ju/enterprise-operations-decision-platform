"""Acceptance-matrix assertions for the read-only procurement domain (P7D).

Reuses the deterministic matrix in ``scripts/domain2_acceptance.py`` without
writing any file. Everything is synthetic: no VN2 data file, database, HTTP
endpoint or network is touched.
"""

from __future__ import annotations

import re

import pytest

from scripts.domain2_acceptance import PROCUREMENT_TOOLS, run_acceptance

MONEY_RE = re.compile(r"^\d+\.\d{2}$")
RATE_RE = re.compile(r"^\d\.\d{4}$")


@pytest.fixture(scope="module")
def report():
    return run_acceptance()


def scenario(report, scenario_id):
    return next(item for item in report["scenarios"] if item["id"] == scenario_id)


def test_acceptance_matrix_has_at_least_twelve_scenarios_and_all_pass(report):
    assert report["acceptance_version"] == "domain2-acceptance-v1"
    assert report["synthetic"] is True
    assert report["data_origin"] == "synthetic:procurement_v1"
    assert report["summary"]["scenario_count"] >= 12
    assert len(report["scenarios"]) == report["summary"]["scenario_count"]
    assert report["summary"]["failed_count"] == 0
    assert report["summary"]["all_passed"] is True
    for item in report["scenarios"]:
        assert item["passed"] is True, item["id"]
        assert item["checks"], item["id"]
        assert item["latency_ms"] >= 0
        assert item["constraint_satisfied"] is True


def test_normal_500_generates_at_least_three_feasible_plans(report):
    item = scenario(report, "normal_500_min_three_plans")
    assert item["expected_feasible"] is True
    assert item["plan_count"] >= 3
    assert item["feasible_plan_count"] == item["plan_count"]
    assert MONEY_RE.fullmatch(item["total_cost_eur"])
    checks = {check["name"]: check["passed"] for check in item["checks"]}
    assert checks["plan_count_at_least_three"] is True
    assert checks["four_strategies_available"] is True
    assert checks["multi_within_cap"] is True
    assert checks["synthetic_labelled"] is True
    assert item["observed"]["writes"] is False
    assert item["observed"]["status"] == "ok"


def test_infeasible_scenarios_exclude_and_do_not_fabricate_plans(report):
    expected_reason = {
        "budget_infeasible_no_plan": "over_budget",
        "tight_deadline_infeasible": "exceeds_deadline",
        "moq_conflict_infeasible": "below_moq",
        "exceeds_max_qty_infeasible": "exceeds_max_qty",
    }
    for scenario_id, reason in expected_reason.items():
        item = scenario(report, scenario_id)
        assert item["expected_feasible"] is False
        assert item["plan_count"] == 0
        assert item["feasible_plan_count"] == 0
        assert item["total_cost_eur"] is None
        assert item["observed"]["status"] == "no_feasible_plan"
        assert item["observed"]["exclusion_summary"].get(reason, 0) > 0
        checks = {check["name"]: check["passed"] for check in item["checks"]}
        assert checks["no_plan_fabricated"] is True


def test_frozen_supplier_and_tight_budget_reasons(report):
    frozen = scenario(report, "frozen_supplier_excluded")
    assert frozen["passed"] is True
    checks = {check["name"]: check["passed"] for check in frozen["checks"]}
    assert checks["frozen_s03_excluded"] is True
    assert checks["no_frozen_supplier_in_plans"] is True

    tight = scenario(report, "tight_budget_partial")
    assert tight["passed"] is True
    assert MONEY_RE.fullmatch(tight["total_cost_eur"])
    assert tight["constraint_satisfied"] is True


def test_quote_boundary_and_concentration_checks(report):
    expiry = scenario(report, "quote_expiry_as_of_boundary")
    assert expiry["passed"] is True
    assert expiry["observed"]["exclusion_summary"].get("quote_expired", 0) > 0

    single = scenario(report, "single_supplier_concentration_over_cap")
    assert single["passed"] is True
    assert single["observed"]["feasible"] is False
    assert single["observed"]["supplier_concentration"] == "1.0000"
    assert "supplier_concentration" in single["observed"]["violations"]

    unreachable = scenario(report, "concentration_cap_unreachable")
    assert unreachable["passed"] is True
    assert "multi_constraint" in unreachable["observed"]["missing_strategies"]


def test_missing_params_require_clarification_without_zero_fill(report):
    item = scenario(report, "missing_params_clarification")
    assert item["passed"] is True
    assert item["observed"]["status"] == "clarification_required"
    assert set(item["observed"]["missing"]) == {"deadline_days", "budget_eur", "as_of_date"}
    checks = {check["name"]: check["passed"] for check in item["checks"]}
    assert checks["no_zero_fill"] is True


def test_tool_inventory_is_seventeen_read_tools_and_cross_domain_isolated(report):
    inventory = report["tool_inventory"]
    assert inventory == {
        "general_read": 3,
        "vn2_read": 6,
        "procurement_read": 8,
        "total_read": 17,
        "write_tools": 0,
    }
    item = scenario(report, "cross_domain_tool_isolation")
    assert item["passed"] is True
    assert item["observed"]["tool_count"] == 17
    assert item["observed"]["procurement_tools"] == sorted(PROCUREMENT_TOOLS)
    assert item["observed"]["write_tool_rejected"] is True
    assert item["observed"]["identity_rejected"] is True
    assert item["observed"]["vn2_domain_constructed"] is False
    checks = {check["name"]: check["passed"] for check in item["checks"]}
    assert checks["all_tools_read_only"] is True
    assert checks["no_vn2_execution_tokens"] is True


def test_summary_rates_and_latency(report):
    summary = report["summary"]
    for key in (
        "feasible_plan_generation_rate",
        "infeasible_recognition_rate",
        "constraint_satisfaction_rate",
    ):
        assert RATE_RE.fullmatch(summary[key])
        assert summary[key] == "1.0000"
    assert summary["average_latency_ms"] > 0
    assert summary["max_latency_ms"] >= summary["average_latency_ms"]
    assert summary["eligible_feasible_scenarios"] >= 4
    assert summary["registered_infeasible_scenarios"] >= 3


def test_matrix_is_deterministic_across_runs(report):
    again = run_acceptance()
    first = [
        (item["id"], item["plan_count"], item["total_cost_eur"], item["passed"])
        for item in report["scenarios"]
    ]
    second = [
        (item["id"], item["plan_count"], item["total_cost_eur"], item["passed"])
        for item in again["scenarios"]
    ]
    assert first == second
    assert report["parameters"]["seed"] == again["parameters"]["seed"]
    assert report["parameters"]["catalog_digest"] == again["parameters"]["catalog_digest"]
