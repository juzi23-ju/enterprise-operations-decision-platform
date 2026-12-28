"""Compare the P2 simulator against the synthetic fixtures and public rules.

Reads ``checks/fixtures_vn2_sim/single_combo_basic.json`` and
``timing_edges.json``, replays them week by week, prints PASS/FAIL with any
differences, and writes ``docs/vn2-simulator-validation.json``.

The official simulator cannot be fed synthetic demand here, so this script is a
fixture / public-rule equivalence comparison only. It is explicitly labelled
``NOT_VERIFIED_AGAINST_OFFICIAL_SIMULATOR``. The 4334 EUR official benchmark is
a pre-registered target only (``NOT_RUN``); no sealed demand is read.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from operations.vn2_simulator import (  # noqa: E402
    ComboState,
    SimState,
    SimulatorConfig,
    advance,
    arrival_week,
    decimal_to_str,
    replay,
)

DEFAULT_FIXTURES_DIR = Path(_REPO_ROOT) / "checks" / "fixtures_vn2_sim"
DEFAULT_OUTPUT = Path(_REPO_ROOT) / "docs" / "vn2-simulator-validation.json"
OFFICIAL_VERIFICATION = "NOT_VERIFIED_AGAINST_OFFICIAL_SIMULATOR"
DIFFERENCE_EXPLANATION = (
    "官方模拟器无法接收本仓合成输入进行逐周差分，因此以 checks/fixtures_vn2_sim/ "
    "两份合成夹具（synthetic:fixture）和公开规则做等价对照：逐周时序/到货周、在途分桶、"
    "成本拆解、库存守恒、非负库存与边界拒绝。结果如实标注 "
    "NOT_VERIFIED_AGAINST_OFFICIAL_SIMULATOR；这不代表已与官方模拟器实际逐周对齐。"
    "官方 4334 EUR 基准仅为预登记目标（NOT_RUN），未读取封存数据，未复现、未写死成绩。"
)


def _diff(diffs: list[dict[str, Any]], field: str, observed: Any, expected: Any) -> None:
    if observed != expected:
        diffs.append({"field": field, "expected": expected, "observed": observed})


def _prefix_diffs(prefix: str, diffs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"field": f"{prefix}.{diff['field']}", **{k: v for k, v in diff.items() if k != "field"}}
        for diff in diffs
    ]


def _int_map(raw: dict[str, Any]) -> dict[int, int]:
    return {int(key): int(value) for key, value in raw.items()}


def _buckets_map(raw: dict[str, Any]) -> dict[int, int]:
    return {int(key): int(value) for key, value in raw.items()}


def _json_buckets(buckets: dict[int, int]) -> dict[str, int]:
    return {str(week): quantity for week, quantity in sorted(buckets.items())}


def _json_int_map(mapping: dict[int, int]) -> dict[str, int]:
    return {str(key): value for key, value in sorted(mapping.items())}


def _initial_combo(fixture_combo: dict[str, Any], initial: dict[str, Any]) -> ComboState:
    buckets: dict[int, int] = {}
    for bucket in initial.get("in_transit_buckets", []):
        buckets[int(bucket["arrival_week"])] = int(bucket["quantity"])
    return ComboState(
        fixture_combo["store_id"],
        fixture_combo["product_id"],
        int(initial["on_hand_units"]),
        buckets,
    )


def _compare_single_basic(fixture: dict[str, Any], config: SimulatorConfig) -> dict[str, Any]:
    diffs: list[dict[str, Any]] = []
    key = (fixture["combo"]["store_id"], fixture["combo"]["product_id"])
    state = SimState(
        week=1,
        combos=(_initial_combo(fixture["combo"], fixture["input"]["initial_state"]),),
        version=0,
    )
    orders_by_week = _int_map(fixture["input"]["orders_by_week"])
    demand_by_week = _int_map(fixture["input"]["demand_units_by_week"])

    def policy(
        current_state: SimState,
        history: Any,
        current_config: SimulatorConfig,
        _orders=orders_by_week,
    ) -> dict:
        return {key: _orders.get(current_state.week, 0)}

    environment = {week: {key: quantity} for week, quantity in demand_by_week.items()}
    result = replay(policy, state, environment, config)

    expected_weekly = fixture["expected"]["weekly"]
    _diff(diffs, "weekly_length", len(result.traces), len(expected_weekly))
    expected_buckets_by_week = fixture["expected"]["in_transit_buckets_at_end_by_week"]
    for trace, expected in zip(result.traces, expected_weekly, strict=False):
        prefix = f"week_{expected['week']}"
        combo = trace.combos[0]
        _diff(diffs, f"{prefix}.week", trace.week, expected["week"])
        _diff(diffs, f"{prefix}.scored", trace.scored, expected["scored"])
        for observed_value, expected_key in (
            (combo.start_on_hand, "start_on_hand_units"),
            (combo.arrival, "arrival_units"),
            (combo.available, "available_units"),
            (combo.demand, "demand_units"),
            (combo.fulfilled, "fulfilled_units"),
            (combo.lost, "lost_units"),
            (combo.ending, "ending_inventory_units"),
            (combo.in_transit_end_units, "in_transit_end_units"),
        ):
            _diff(diffs, f"{prefix}.{expected_key}", observed_value, expected[expected_key])
        _diff(
            diffs,
            f"{prefix}.holding_cost_eur",
            decimal_to_str(combo.holding_cost),
            expected["holding_cost_eur"],
        )
        _diff(
            diffs,
            f"{prefix}.lost_cost_eur",
            decimal_to_str(combo.lost_cost),
            expected["lost_cost_eur"],
        )
        _diff(
            diffs,
            f"{prefix}.total_cost_eur",
            decimal_to_str(combo.total_cost),
            expected["total_cost_eur"],
        )
        expected_buckets = _buckets_map(expected_buckets_by_week[str(expected["week"])])
        _diff(
            diffs,
            f"{prefix}.in_transit_buckets_at_end",
            _json_buckets(dict(combo.in_transit_end)),
            _json_buckets(expected_buckets),
        )

    expected_arrivals = _int_map(fixture["expected"]["arrivals_by_week"])
    observed_arrivals = {trace.week: trace.combos[0].arrival for trace in result.traces}
    _diff(diffs, "arrivals_by_week", observed_arrivals, expected_arrivals)

    totals = fixture["expected"]["totals"]
    scored_traces = [trace for trace in result.traces if trace.scored]
    total_demand = sum(c.demand for trace in result.traces for c in trace.combos)
    total_fulfilled = sum(c.fulfilled for trace in result.traces for c in trace.combos)
    total_lost = sum(c.lost for trace in result.traces for c in trace.combos)
    scored_demand = sum(c.demand for trace in scored_traces for c in trace.combos)
    scored_fulfilled = sum(c.fulfilled for trace in scored_traces for c in trace.combos)
    scored_lost = sum(c.lost for trace in scored_traces for c in trace.combos)
    ending_week_8 = sum(c.ending for c in result.traces[-1].combos)

    _diff(diffs, "totals.scored_weeks", list(result.cost.scored_weeks), totals["scored_weeks"])
    _diff(diffs, "totals.total_demand_units", total_demand, totals["total_demand_units"])
    _diff(diffs, "totals.total_fulfilled_units", total_fulfilled, totals["total_fulfilled_units"])
    _diff(diffs, "totals.total_lost_units", total_lost, totals["total_lost_units"])
    _diff(diffs, "totals.scored_demand_units", scored_demand, totals["scored_demand_units"])
    _diff(
        diffs,
        "totals.scored_fulfilled_units",
        scored_fulfilled,
        totals["scored_fulfilled_units"],
    )
    _diff(diffs, "totals.scored_lost_units", scored_lost, totals["scored_lost_units"])
    _diff(
        diffs,
        "totals.ending_inventory_week_8_units",
        ending_week_8,
        totals["ending_inventory_week_8_units"],
    )
    _diff(
        diffs,
        "totals.total_holding_cost_eur",
        decimal_to_str(result.cost.holding),
        totals["total_holding_cost_eur"],
    )
    _diff(
        diffs,
        "totals.total_lost_cost_eur",
        decimal_to_str(result.cost.lost),
        totals["total_lost_cost_eur"],
    )
    _diff(
        diffs,
        "totals.total_cost_eur",
        decimal_to_str(result.cost.total),
        totals["total_cost_eur"],
    )
    _diff(
        diffs,
        "cost.split_equals_total",
        result.cost.holding + result.cost.lost,
        result.cost.total,
    )
    _diff(diffs, "cost.lost_units", result.cost.lost_units, totals["scored_lost_units"])
    scored_denominator = scored_fulfilled + scored_lost
    expected_fill_rate = (
        None if scored_denominator == 0 else Decimal(scored_fulfilled) / Decimal(scored_denominator)
    )
    if expected_fill_rate is None:
        _diff(diffs, "cost.fill_rate_is_none", result.cost.fill_rate, None)
    else:
        _diff(
            diffs,
            "cost.fill_rate",
            None if result.cost.fill_rate is None else str(result.cost.fill_rate),
            str(expected_fill_rate),
        )

    supply_check = totals["supply_check"]
    initial_on_hand = sum(combo.on_hand for combo in state.combos)
    initial_in_transit = sum(sum(combo.in_transit.values()) for combo in state.combos)
    orders_total = sum(proposal.total_units for proposal in result.proposals)
    total_arrivals = sum(c.arrival for trace in result.traces for c in trace.combos)
    total_available_supply = initial_on_hand + total_arrivals
    ending_inventory = sum(c.ending for c in result.traces[-1].combos)
    supply_observed = {
        "initial_on_hand_units": initial_on_hand,
        "initial_in_transit_units": initial_in_transit,
        "orders_total_units": orders_total,
        "total_arrivals_units": total_arrivals,
        "total_available_supply_units": total_available_supply,
        "total_fulfilled_units": total_fulfilled,
        "ending_inventory_units": ending_inventory,
    }
    for field, observed_value in supply_observed.items():
        _diff(diffs, f"supply_check.{field}", observed_value, supply_check[field])

    conservation_ok = initial_on_hand + total_arrivals == total_fulfilled + ending_inventory
    non_negative_ok = all(c.ending >= 0 for trace in result.traces for c in trace.combos)
    if not conservation_ok:
        diffs.append(
            {
                "field": "invariants.conservation",
                "expected": "initial_on_hand + arrivals == fulfilled + ending",
                "observed": (
                    f"{initial_on_hand} + {total_arrivals} != "
                    f"{total_fulfilled} + {ending_inventory}"
                ),
            }
        )
    if not non_negative_ok:
        diffs.append(
            {
                "field": "invariants.non_negative_inventory",
                "expected": "ending >= 0 for all weeks/combos",
                "observed": "negative ending inventory found",
            }
        )

    return {
        "fixture": "single_combo_basic",
        "status": "PASS" if not diffs else "FAIL",
        "weeks_compared": len(result.traces),
        "diffs": diffs,
        "expected": {
            "holding_cost_eur": totals["total_holding_cost_eur"],
            "lost_cost_eur": totals["total_lost_cost_eur"],
            "total_cost_eur": totals["total_cost_eur"],
            "scored_lost_units": totals["scored_lost_units"],
            "fill_rate": (None if expected_fill_rate is None else str(expected_fill_rate)),
        },
        "observed": {
            "holding_cost_eur": decimal_to_str(result.cost.holding),
            "lost_cost_eur": decimal_to_str(result.cost.lost),
            "total_cost_eur": decimal_to_str(result.cost.total),
            "scored_lost_units": result.cost.lost_units,
            "fill_rate": (None if result.cost.fill_rate is None else str(result.cost.fill_rate)),
        },
        "invariants": {
            "conservation": conservation_ok,
            "non_negative_inventory": non_negative_ok,
            "split_equals_total": result.cost.holding + result.cost.lost == result.cost.total,
        },
    }


def _compare_timing_edges(fixture: dict[str, Any], config: SimulatorConfig) -> dict[str, Any]:
    diffs: list[dict[str, Any]] = []
    key = (fixture["combo"]["store_id"], fixture["combo"]["product_id"])
    scenario_results: list[dict[str, Any]] = []

    for scenario in fixture["scenarios"]:
        scenario_diffs: list[dict[str, Any]] = []
        state = SimState(
            week=1,
            combos=(_initial_combo(fixture["combo"], scenario["initial_state"]),),
            version=0,
        )
        if "orders_by_week" in scenario:
            orders_by_week = _int_map(scenario["orders_by_week"])
        else:
            orders_by_week = _int_map(scenario["orders_by_week_effective"])
        demand_by_week = _int_map(scenario["demand_units_by_week"])

        def policy(
            current_state: SimState,
            history: Any,
            current_config: SimulatorConfig,
            _orders=orders_by_week,
        ) -> dict:
            return {key: _orders.get(current_state.week, 0)}

        environment = {week: {key: quantity} for week, quantity in demand_by_week.items()}
        result = replay(policy, state, environment, config)

        observed_arrivals = {trace.week: trace.combos[0].arrival for trace in result.traces}
        expected_arrivals = _int_map(scenario["expected_arrivals_by_week"])
        _diff(scenario_diffs, "arrivals_by_week", observed_arrivals, expected_arrivals)

        expected_in_transit = {
            int(week): _buckets_map(buckets)
            for week, buckets in scenario["expected_in_transit_end_by_week"].items()
        }
        observed_in_transit = {
            trace.week: dict(trace.combos[0].in_transit_end) for trace in result.traces
        }
        _diff(scenario_diffs, "in_transit_end_by_week", observed_in_transit, expected_in_transit)

        observed_ending = {trace.week: trace.combos[0].ending for trace in result.traces}
        expected_ending = _int_map(scenario["expected_ending_inventory_units_by_week"])
        _diff(
            scenario_diffs,
            "ending_inventory_units_by_week",
            observed_ending,
            expected_ending,
        )

        for label, expected_arrival in scenario.get("expected_arrival_week_of_orders", {}).items():
            match = re.fullmatch(r"week_(\d+)_order", label)
            if match is None:
                scenario_diffs.append(
                    {"field": label, "expected": expected_arrival, "observed": "unparsed"}
                )
                continue
            order_week = int(match.group(1))
            _diff(
                scenario_diffs,
                f"arrival_week_of_orders.{label}",
                arrival_week(order_week),
                expected_arrival,
            )
        for label, expected_arrival in scenario.get(
            "expected_arrival_week_of_submissions", {}
        ).items():
            match = re.fullmatch(r"weekend_of_week_(\d+)", label)
            if match is None:
                scenario_diffs.append(
                    {"field": label, "expected": expected_arrival, "observed": "unparsed"}
                )
                continue
            order_week = int(match.group(1))
            _diff(
                scenario_diffs,
                f"arrival_week_of_submissions.{label}",
                arrival_week(order_week, weekend=True),
                expected_arrival,
            )

        scenario_results.append(
            {
                "id": scenario["id"],
                "status": "PASS" if not scenario_diffs else "FAIL",
                "diffs": scenario_diffs,
                "observed_arrivals_by_week": _json_int_map(observed_arrivals),
                "observed_in_transit_end_by_week": {
                    str(week): _json_buckets(buckets)
                    for week, buckets in observed_in_transit.items()
                },
                "observed_ending_inventory_units_by_week": _json_int_map(observed_ending),
            }
        )
        diffs.extend(_prefix_diffs(scenario["id"], scenario_diffs))

    weekend_checks: list[dict[str, Any]] = []
    weekend_mapping = fixture["weekend_to_arrival_mapping"]
    for section in ("in_horizon_examples", "out_of_horizon_examples"):
        for label, expected_arrival in weekend_mapping[section].items():
            match = re.fullmatch(r"weekend_of_week_(\d+)", label)
            if match is None:
                diffs.append(
                    {
                        "field": f"weekend_mapping.{label}",
                        "expected": expected_arrival,
                        "observed": "unparsed",
                    }
                )
                continue
            observed = arrival_week(int(match.group(1)), weekend=True)
            weekend_checks.append(
                {
                    "label": label,
                    "expected_arrival_week": expected_arrival,
                    "observed_arrival_week": observed,
                    "status": "PASS" if observed == expected_arrival else "FAIL",
                }
            )
            _diff(
                diffs,
                f"weekend_mapping.{label}",
                observed,
                expected_arrival,
            )

    for example in fixture["scenarios"][-1].get("out_of_horizon_examples", []):
        match = re.fullmatch(r"weekend_of_week_(\d+)", example["submitted"])
        if match is None:
            continue
        observed = arrival_week(int(match.group(1)), weekend=True)
        _diff(
            diffs,
            f"out_of_horizon.{example['submitted']}",
            observed,
            example["expected_arrival_week"],
        )

    return {
        "fixture": "timing_edges",
        "status": "PASS" if not diffs else "FAIL",
        "scenarios": scenario_results,
        "weekend_mapping_checks": weekend_checks,
        "diffs": diffs,
    }


def _fixture_rule_alignment(
    single: dict[str, Any], timing: dict[str, Any], config: SimulatorConfig
) -> dict[str, Any]:
    diffs: list[dict[str, Any]] = []
    single_rules = single["rules"]
    _diff(diffs, "single.rules.horizon_weeks", single_rules["horizon_weeks"], config.horizon_weeks)
    _diff(
        diffs,
        "single.rules.order_weeks",
        list(single_rules["order_weeks"]),
        list(config.order_weeks),
    )
    _diff(
        diffs,
        "single.rules.lead_time_weeks",
        single_rules["lead_time_weeks"],
        config.lead_time_weeks,
    )
    _diff(diffs, "single.rules.week_index_base", single_rules["week_index_base"], 1)
    _diff(
        diffs,
        "single.rules.scoring_weeks",
        list(single_rules["scoring_weeks"]),
        [week for week in range(1, config.horizon_weeks + 1) if config.is_scored_week(week)],
    )
    _diff(
        diffs,
        "single.rules.holding_cost_per_unit_week_eur",
        single_rules["holding_cost_per_unit_week_eur"],
        decimal_to_str(config.holding_cost),
    )
    _diff(
        diffs,
        "single.rules.lost_sale_cost_per_unit_eur",
        single_rules["lost_sale_cost_per_unit_eur"],
        decimal_to_str(config.lost_cost),
    )
    _diff(diffs, "single.rules.currency", single["currency"], config.currency)

    timing_rules = timing["rules"]
    _diff(
        diffs,
        "timing.rules.horizon_weeks",
        timing_rules["horizon_weeks"],
        config.horizon_weeks,
    )
    _diff(
        diffs,
        "timing.rules.order_slots",
        list(timing_rules["order_slots"]),
        list(config.order_weeks),
    )
    _diff(
        diffs,
        "timing.rules.lead_time_weeks",
        timing_rules["lead_time_weeks"],
        config.lead_time_weeks,
    )
    _diff(diffs, "timing.rules.week_index_base", timing_rules["week_index_base"], 1)
    _diff(
        diffs,
        "timing.rules.scoring_weeks",
        list(timing_rules["scoring_weeks"]),
        [week for week in range(1, config.horizon_weeks + 1) if config.is_scored_week(week)],
    )
    for key in timing_rules["order_week_to_arrival_week"]:
        order_week = int(key)
        _diff(
            diffs,
            f"timing.rules.order_week_to_arrival_week.{key}",
            arrival_week(order_week),
            int(timing_rules["order_week_to_arrival_week"][key]),
        )
    return {"status": "PASS" if not diffs else "FAIL", "diffs": diffs}


def _non_order_week_check(config: SimulatorConfig) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    passed = True
    for week in (7, 8):
        key = ("SYN-STORE-001", "SYN-PRODUCT-002")
        state = SimState(week=week, combos=(ComboState(key[0], key[1], 0, {}),), version=0)
        try:
            advance(state, {key: 1}, {key: 0}, config)
            rejected = False
        except ValueError:
            rejected = True
        checks.append({"week": week, "nonzero_order_rejected": rejected})
        passed = passed and rejected
    return {
        "status": "PASS" if passed else "FAIL",
        "checks": checks,
        "detail": "weeks 7 and 8 have no order slot; non-zero orders must raise ValueError",
    }


def build_validation_report(fixtures_dir: Path) -> dict[str, Any]:
    single = json.loads((fixtures_dir / "single_combo_basic.json").read_text(encoding="utf-8"))
    timing = json.loads((fixtures_dir / "timing_edges.json").read_text(encoding="utf-8"))
    config = SimulatorConfig(
        horizon_weeks=8,
        order_weeks=(1, 2, 3, 4, 5, 6),
        lead_time_weeks=2,
        score_start_week=3,
        holding_cost=Decimal("0.2"),
        lost_cost=Decimal("1"),
        currency="EUR",
    )
    single_result = _compare_single_basic(single, config)
    timing_result = _compare_timing_edges(timing, config)
    alignment = _fixture_rule_alignment(single, timing, config)
    non_order_check = _non_order_week_check(config)

    rule_checks = {
        "non_order_week_rejection": non_order_check,
        "horizon_weeks_replayed": {
            "status": "PASS" if single_result["weeks_compared"] == config.horizon_weeks else "FAIL",
            "expected_weeks": config.horizon_weeks,
            "observed_weeks": single_result["weeks_compared"],
        },
    }
    top_diffs: list[dict[str, Any]] = []
    if alignment["diffs"]:
        top_diffs.extend(_prefix_diffs("rule_alignment", alignment["diffs"]))
    if non_order_check["status"] != "PASS":
        top_diffs.append(
            {
                "field": "rule_checks.non_order_week_rejection",
                "expected": "PASS",
                "observed": "FAIL",
            }
        )
    if rule_checks["horizon_weeks_replayed"]["status"] != "PASS":
        top_diffs.append(
            {
                "field": "rule_checks.horizon_weeks_replayed",
                "expected": "PASS",
                "observed": "FAIL",
            }
        )
    fixture_statuses = [single_result["status"], timing_result["status"]]
    overall_pass = not top_diffs and all(status == "PASS" for status in fixture_statuses)

    return {
        "schema_version": "1.0",
        "generated_by": "scripts/compare_vn2_simulator.py",
        "data_origin": "synthetic:fixture",
        "official_verification": OFFICIAL_VERIFICATION,
        "difference_explanation": DIFFERENCE_EXPLANATION,
        "rules": {
            "simulator_config": config.to_dict(),
            "fixture_rule_alignment": alignment,
            "rule_checks": rule_checks,
        },
        "fixture_results": {
            "single_combo_basic": single_result,
            "timing_edges": timing_result,
        },
        "official_benchmark": {
            "target_eur": 4334,
            "currency": "EUR",
            "status": "NOT_RUN",
            "note": (
                "Pre-registered target only; no official sealed demand was read, "
                "and the score is neither reproduced nor hard-coded as a result."
            ),
        },
        "diffs": top_diffs,
        "overall_status": "PASS" if overall_pass else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay synthetic VN2 simulator fixtures week by week and write the "
            "validation report JSON."
        )
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=DEFAULT_FIXTURES_DIR,
        help="directory containing single_combo_basic.json and timing_edges.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="path for the validation JSON report",
    )
    args = parser.parse_args(argv)

    report = build_validation_report(args.fixtures_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    for fixture_name, fixture_result in report["fixture_results"].items():
        print(f"{fixture_result['status']} {fixture_name}")
        for scenario in fixture_result.get("scenarios", []):
            print(f"  {scenario['status']} scenario:{scenario['id']}")
            for diff in scenario["diffs"]:
                print(
                    f"    - {diff['field']}: expected={diff['expected']!r} "
                    f"observed={diff['observed']!r}"
                )
        for diff in fixture_result["diffs"]:
            print(
                f"  - {diff['field']}: expected={diff['expected']!r} observed={diff['observed']!r}"
            )
    print(f"{report['rules']['fixture_rule_alignment']['status']} fixture_rule_alignment")
    for diff in report["rules"]["fixture_rule_alignment"]["diffs"]:
        print(f"  - {diff['field']}: expected={diff['expected']!r} observed={diff['observed']!r}")
    for name, check in report["rules"]["rule_checks"].items():
        print(f"{check['status']} rule_check:{name}")
    for diff in report["diffs"]:
        print(f"  - {diff['field']}: expected={diff['expected']!r} observed={diff['observed']!r}")
    print(
        f"official_benchmark: target_eur=4334 status={report['official_benchmark']['status']} "
        f"verification={report['official_verification']}"
    )
    print(f"OVERALL {report['overall_status']} -> {args.output}")
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
