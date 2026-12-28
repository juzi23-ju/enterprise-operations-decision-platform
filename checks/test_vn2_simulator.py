import json
import shutil
from decimal import Decimal
from pathlib import Path

import pytest

from operations.vn2_simulator import (
    ComboState,
    OrderProposal,
    SimState,
    SimulationValidationError,
    SimulatorConfig,
    advance,
    arrival_week,
    decide,
    replay,
    score,
)
from scripts.compare_vn2_simulator import main as compare_main

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures_vn2_sim"
SINGLE_FIXTURE = FIXTURES_DIR / "single_combo_basic.json"
TIMING_FIXTURE = FIXTURES_DIR / "timing_edges.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _single_key(fixture: dict) -> tuple[str, str]:
    return (fixture["combo"]["store_id"], fixture["combo"]["product_id"])


def _initial_buckets(initial_state: dict) -> dict[int, int]:
    return {
        int(bucket["arrival_week"]): int(bucket["quantity"])
        for bucket in initial_state.get("in_transit_buckets", [])
    }


def _replay_single(fixture: dict, config: SimulatorConfig | None = None):
    key = _single_key(fixture)
    initial = fixture["input"]["initial_state"]
    state = SimState(
        week=1,
        combos=(
            ComboState(
                key[0],
                key[1],
                int(initial["on_hand_units"]),
                _initial_buckets(initial),
            ),
        ),
        version=0,
    )
    orders_by_week = {
        int(week): int(qty) for week, qty in fixture["input"]["orders_by_week"].items()
    }
    demand_by_week = {
        int(week): {key: int(qty)} for week, qty in fixture["input"]["demand_units_by_week"].items()
    }

    def policy(current_state, history, current_config):
        return {key: orders_by_week.get(current_state.week, 0)}

    return key, state, replay(policy, state, demand_by_week, config or SimulatorConfig())


def _replay_timing_scenario(fixture: dict, scenario: dict, config=None):
    key = _single_key(fixture)
    initial = scenario["initial_state"]
    state = SimState(
        week=1,
        combos=(
            ComboState(
                key[0],
                key[1],
                int(initial["on_hand_units"]),
                _initial_buckets(initial),
            ),
        ),
        version=0,
    )
    raw_orders = scenario.get("orders_by_week") or scenario["orders_by_week_effective"]
    orders_by_week = {int(week): int(qty) for week, qty in raw_orders.items()}
    demand_by_week = {
        int(week): {key: int(qty)} for week, qty in scenario["demand_units_by_week"].items()
    }

    def policy(current_state, history, current_config):
        return {key: orders_by_week.get(current_state.week, 0)}

    return key, state, replay(policy, state, demand_by_week, config or SimulatorConfig())


def test_single_combo_basic_weekly_alignment():
    fixture = _load(SINGLE_FIXTURE)
    key, _state, result = _replay_single(fixture)

    expected_weekly = fixture["expected"]["weekly"]
    assert len(result.traces) == fixture["rules"]["horizon_weeks"] == len(expected_weekly)
    for trace, expected in zip(result.traces, expected_weekly, strict=True):
        assert trace.week == expected["week"]
        assert trace.scored is expected["scored"]
        assert len(trace.combos) == 1
        combo = trace.combos[0]
        assert combo.key == key
        assert combo.start_on_hand == expected["start_on_hand_units"]
        assert combo.arrival == expected["arrival_units"]
        assert combo.arrival == fixture["expected"]["arrivals_by_week"][str(trace.week)]
        assert combo.available == expected["available_units"]
        assert combo.demand == expected["demand_units"]
        assert combo.fulfilled == expected["fulfilled_units"]
        assert combo.lost == expected["lost_units"]
        assert combo.ending == expected["ending_inventory_units"]
        assert combo.in_transit_end_units == expected["in_transit_end_units"]
        assert combo.holding_cost == Decimal(expected["holding_cost_eur"])
        assert combo.lost_cost == Decimal(expected["lost_cost_eur"])
        assert combo.total_cost == Decimal(expected["total_cost_eur"])
        assert trace.holding_cost == combo.holding_cost
        assert trace.lost_cost == combo.lost_cost
        assert trace.total_cost == trace.holding_cost + trace.lost_cost
        expected_buckets = {
            int(week): int(qty)
            for week, qty in fixture["expected"]["in_transit_buckets_at_end_by_week"][
                str(trace.week)
            ].items()
        }
        assert dict(combo.in_transit_end) == expected_buckets


def test_single_combo_basic_totals():
    fixture = _load(SINGLE_FIXTURE)
    _key, _state, result = _replay_single(fixture)
    totals = fixture["expected"]["totals"]
    assert result.cost.holding == Decimal(totals["total_holding_cost_eur"]) == Decimal("1.4")
    assert result.cost.lost == Decimal(totals["total_lost_cost_eur"]) == Decimal("8")
    assert result.cost.total == Decimal(totals["total_cost_eur"]) == Decimal("9.4")
    assert result.cost.total != Decimal("11.8")
    assert result.cost.holding + result.cost.lost == result.cost.total
    assert result.cost.scored_weeks == (3, 4, 5, 6, 7, 8)
    assert result.cost.lost_units == totals["scored_lost_units"] == 8
    assert result.cost.ending_units == totals["ending_inventory_week_8_units"] == 0
    expected_fill_rate = Decimal(totals["scored_fulfilled_units"]) / Decimal(
        totals["scored_fulfilled_units"] + totals["scored_lost_units"]
    )
    assert result.cost.fill_rate == expected_fill_rate

    supply = totals["supply_check"]
    assert supply["initial_on_hand_units"] == 5
    assert supply["initial_in_transit_units"] == 4
    assert supply["orders_total_units"] == 15
    assert supply["total_arrivals_units"] == 19
    assert supply["total_fulfilled_units"] == 24
    assert supply["ending_inventory_units"] == 0
    assert sum(proposal.total_units for proposal in result.proposals) == 15


def test_timing_edges_scenarios():
    fixture = _load(TIMING_FIXTURE)
    for scenario in fixture["scenarios"]:
        _key, _state, result = _replay_timing_scenario(fixture, scenario)
        observed_arrivals = {str(trace.week): trace.combos[0].arrival for trace in result.traces}
        assert observed_arrivals == scenario["expected_arrivals_by_week"], scenario["id"]

        observed_buckets = {
            str(trace.week): {str(week): qty for week, qty in trace.combos[0].in_transit_end}
            for trace in result.traces
        }
        assert observed_buckets == scenario["expected_in_transit_end_by_week"], scenario["id"]

        observed_ending = {str(trace.week): trace.combos[0].ending for trace in result.traces}
        assert observed_ending == scenario["expected_ending_inventory_units_by_week"], scenario[
            "id"
        ]
        for trace in result.traces:
            assert trace.combos[0].ending >= 0

    weekend_scenario = fixture["scenarios"][2]
    for label, expected_arrival in weekend_scenario["expected_arrival_week_of_submissions"].items():
        week = int(label.rsplit("_", 1)[1])
        assert arrival_week(week, weekend=True) == expected_arrival
    for label, expected_arrival in fixture["weekend_to_arrival_mapping"][
        "in_horizon_examples"
    ].items():
        week = int(label.rsplit("_", 1)[1])
        assert arrival_week(week, weekend=True) == expected_arrival
    out_of_horizon = fixture["weekend_to_arrival_mapping"]["out_of_horizon_examples"]
    assert arrival_week(6, weekend=True) == out_of_horizon["weekend_of_week_6"] == 9


def test_arrival_week_helper():
    for order_week in range(1, 7):
        assert arrival_week(order_week) == order_week + 2
        assert arrival_week(order_week, weekend=True) == order_week + 3
    assert arrival_week(1) == 3
    assert arrival_week(6) == 8
    assert arrival_week(1, weekend=True) == 4
    assert arrival_week(5, weekend=True) == 8
    assert arrival_week(6, weekend=True) == 9
    with pytest.raises(ValueError):
        arrival_week(0)
    with pytest.raises(ValueError):
        arrival_week(True)
    with pytest.raises(ValueError):
        arrival_week(1, weekend="yes")


def test_zero_initial_zero_demand_and_overstock_boundaries():
    key = ("S1", "P1")
    config = SimulatorConfig()

    # Initial 0, demand 0 -> no negative inventory, zero cost.
    state_zero = SimState(week=3, combos=(ComboState("S1", "P1", 0, {}),), version=0)
    next_state, trace = advance(state_zero, {}, {key: 0}, config)
    combo = trace.combos[0]
    assert (combo.start_on_hand, combo.arrival, combo.available) == (0, 0, 0)
    assert (combo.fulfilled, combo.lost, combo.ending) == (0, 0, 0)
    assert trace.total_cost == 0
    assert next_state.week == 4
    assert next_state.version == 1
    assert next_state.combos[0].on_hand == 0

    # Demand 0 with stock -> nothing fulfilled/lost, ending equals available.
    state_stock = SimState(week=3, combos=(ComboState("S1", "P1", 5, {}),), version=0)
    _next, trace = advance(state_stock, {}, {key: 0}, config)
    combo = trace.combos[0]
    assert combo.fulfilled == 0
    assert combo.lost == 0
    assert combo.ending == 5
    assert combo.holding_cost == Decimal("1.0")
    assert combo.lost_cost == 0
    assert trace.total_cost == Decimal("1.0")

    # Demand exceeding stock -> lost = demand - available, ending 0.
    state_low = SimState(week=3, combos=(ComboState("S1", "P1", 2, {}),), version=0)
    _next, trace = advance(state_low, {}, {key: 5}, config)
    combo = trace.combos[0]
    assert combo.available == 2
    assert combo.fulfilled == 2
    assert combo.lost == 3
    assert combo.ending == 0
    assert combo.holding_cost == 0
    assert combo.lost_cost == Decimal("3")
    assert trace.total_cost == Decimal("3")

    # In-transit arrival enters available before demand is served.
    state_arrival = SimState(week=3, combos=(ComboState("S1", "P1", 1, {3: 4}),), version=0)
    next_state, trace = advance(state_arrival, {}, {key: 6}, config)
    combo = trace.combos[0]
    assert (combo.start_on_hand, combo.arrival, combo.available) == (1, 4, 5)
    assert (combo.fulfilled, combo.lost, combo.ending) == (5, 1, 0)
    assert next_state.combos[0].in_transit == {}


def test_first_two_weeks_unscored():
    fixture = _load(SINGLE_FIXTURE)
    _key, _state, result = _replay_single(fixture, SimulatorConfig())
    for trace in result.traces[:2]:
        assert trace.scored is False
        assert trace.holding_cost == 0
        assert trace.lost_cost == 0
        assert trace.total_cost == 0
        for combo in trace.combos:
            assert combo.holding_cost == 0
            assert combo.lost_cost == 0
            assert combo.total_cost == 0
    # Inventory still moves in unscored weeks (week 1 ending 2, week 2 arrival 4/lost 2).
    assert result.traces[0].combos[0].ending == 2
    assert result.traces[0].combos[0].in_transit_end == ((2, 4), (3, 6))
    assert result.traces[1].combos[0].arrival == 4
    assert result.traces[1].combos[0].lost == 2
    assert result.traces[1].combos[0].ending == 0
    assert result.traces[2].scored is True
    assert result.cost.total == Decimal("9.4")

    # If weeks 1-2 were mistakenly scored the fixture total would be 11.8 EUR.
    mistaken_config = SimulatorConfig(score_start_week=1)
    _key, _state, mistaken = _replay_single(fixture, mistaken_config)
    assert mistaken.cost.total == Decimal("11.8")
    assert mistaken.cost.holding == Decimal("1.8")
    assert mistaken.cost.lost == Decimal("10")


def test_sixth_order_arrives_week8_and_week7_8_orders_rejected():
    fixture = _load(TIMING_FIXTURE)
    scenario = fixture["scenarios"][1]
    key, _state, result = _replay_timing_scenario(fixture, scenario)
    by_week = {trace.week: trace for trace in result.traces}
    assert by_week[6].combos[0].order_qty == 7
    assert by_week[6].combos[0].order_arrival_week == 8
    assert by_week[6].combos[0].in_transit_end == ((8, 7),)
    assert by_week[7].combos[0].arrival == 0
    assert by_week[7].combos[0].in_transit_end == ((8, 7),)
    assert by_week[8].combos[0].arrival == 7
    assert by_week[8].combos[0].in_transit_end == ()

    config = SimulatorConfig()
    for week in (7, 8):
        state = SimState(week=week, combos=(ComboState(key[0], key[1], 0, {}),), version=0)
        with pytest.raises(ValueError):
            advance(state, {key: 1}, {key: 0}, config)
        with pytest.raises(ValueError):
            decide(state, {}, config, policy=lambda _s, _h, _c: {key: 1})
        # Explicit zero orders are allowed in non-order weeks.
        next_state, trace = advance(state, {key: 0}, {key: 0}, config)
        assert trace.combos[0].order_qty == 0
        assert trace.combos[0].order_arrival_week is None
        if week == 7:
            assert next_state.week == 8


def test_determinism_and_serialization():
    fixture = _load(SINGLE_FIXTURE)
    _key, _state, first = _replay_single(fixture)
    _key, _state, second = _replay_single(fixture)
    first_dict = first.to_dict()
    assert first_dict == second.to_dict()
    first_json = json.dumps(first_dict, sort_keys=True, ensure_ascii=False)
    second_json = json.dumps(second.to_dict(), sort_keys=True, ensure_ascii=False)
    assert first_json == second_json
    assert [trace["week"] for trace in first_dict["traces"]] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert first_dict["cost"]["total"] == "9.4"
    assert first_dict["cost"]["holding"] == "1.4"
    assert first_dict["cost"]["lost"] == "8"
    assert first_dict["cost"]["fill_rate"] == str(Decimal(15) / Decimal(23))
    assert first_dict["final_state"]["week"] == 9
    assert first_dict["final_state"]["version"] == 8
    # Every money field serialises as a decimal string, never a float.
    for trace in first_dict["traces"]:
        for field in ("holding_cost", "lost_cost", "total_cost"):
            assert isinstance(trace[field], str)
            assert str(trace[field]) == trace[field]
        for combo in trace["combos"]:
            for field in ("holding_cost", "lost_cost", "total_cost"):
                assert isinstance(combo[field], str)
    # Traces are ordered by week and combos by (store_id, product_id).
    assert [trace.week for trace in first.traces] == list(range(1, 9))
    for trace in first.traces:
        keys = [combo.key for combo in trace.combos]
        assert keys == sorted(keys)


def test_inventory_conservation_and_non_negative():
    fixture = _load(SINGLE_FIXTURE)
    _key, initial_state, result = _replay_single(fixture)
    initial_on_hand = sum(combo.on_hand for combo in initial_state.combos)
    initial_in_transit = sum(sum(combo.in_transit.values()) for combo in initial_state.combos)
    total_arrivals = 0
    total_fulfilled = 0
    for trace in result.traces:
        for combo in trace.combos:
            assert combo.ending >= 0
            assert combo.fulfilled + combo.ending == combo.available
            assert combo.start_on_hand + combo.arrival == combo.fulfilled + combo.ending
            assert combo.lost == max(combo.demand - combo.available, 0)
            total_arrivals += combo.arrival
            total_fulfilled += combo.fulfilled
    final_ending = sum(combo.on_hand for combo in result.final_state.combos)
    assert initial_on_hand + total_arrivals == total_fulfilled + final_ending
    assert initial_on_hand == 5
    assert initial_in_transit == 4
    assert total_arrivals == 19
    assert total_fulfilled == 24
    assert final_ending == 0
    assert result.final_state.week == 9
    assert result.final_state.version == 8


def test_fill_rate_denominator_zero_is_none():
    fixture = _load(TIMING_FIXTURE)
    # Demand is 0 in every week while stock arrives; scored fulfilled+lost == 0.
    _key, _state, result = _replay_timing_scenario(fixture, fixture["scenarios"][0])
    assert result.cost.fill_rate is None
    assert result.cost.to_dict()["fill_rate"] is None

    key = ("S1", "P1")
    state = SimState(week=3, combos=(ComboState("S1", "P1", 0, {}),), version=0)
    zero_demand = {key: 0}
    _next, trace = advance(state, {}, zero_demand, SimulatorConfig())
    breakdown = score([trace], SimulatorConfig())
    assert breakdown.fill_rate is None
    assert breakdown.lost_units == 0

    # Denominator non-zero but no fulfilled units -> fill_rate == 0 (not None).
    _next, lost_only = advance(state, {}, {key: 4}, SimulatorConfig())
    lost_breakdown = score([lost_only], SimulatorConfig())
    assert lost_breakdown.fill_rate == Decimal(0)
    assert lost_breakdown.lost_units == 4


def test_demand_validation_errors():
    key_a = ("S1", "P1")
    key_b = ("S2", "P1")
    state = SimState(
        week=3,
        combos=(ComboState("S1", "P1", 1, {}), ComboState("S2", "P1", 1, {})),
        version=0,
    )
    config = SimulatorConfig()
    invalid_demands = [
        ({key_a: 1}, "missing combo"),
        ({}, "missing all"),
        ({key_a: 1, key_b: -1}, "negative"),
        ({key_a: 1, key_b: True}, "bool"),
        ({key_a: 1, key_b: 1.0}, "float"),
        ({key_a: 1, key_b: 0, ("S9", "P9"): 0}, "unknown combo"),
        ({key_a: 1, key_b: 0, "S1/P1": 1}, "bad key shape"),
        ([("a", 1)], "not a mapping"),
    ]
    for demand, _label in invalid_demands:
        with pytest.raises(ValueError):
            advance(state, {}, demand, config)
        with pytest.raises(SimulationValidationError):
            advance(state, {}, demand, config)

    # Replay environment missing a week or missing a combo must raise, never default 0.
    with pytest.raises(ValueError):
        replay(None, state, {3: {key_a: 0, key_b: 0}}, config)
    short_state = SimState(
        week=1,
        combos=(ComboState("S1", "P1", 0, {}), ComboState("S2", "P1", 0, {})),
        version=0,
    )
    env_missing_week = {1: {key_a: 0, key_b: 0}}
    with pytest.raises(ValueError):
        replay(None, short_state, env_missing_week, config)
    env_missing_combo = {week: {key_a: 0} for week in range(1, 9)}
    with pytest.raises(ValueError):
        replay(None, short_state, env_missing_combo, config)


def test_order_validation_errors():
    key_a = ("S1", "P1")
    key_b = ("S2", "P1")
    state = SimState(
        week=1,
        combos=(ComboState("S1", "P1", 0, {}), ComboState("S2", "P1", 0, {})),
        version=0,
    )
    config = SimulatorConfig()
    valid_demand = {key_a: 0, key_b: 0}
    invalid_orders = [
        ({key_a: True}, "bool"),
        ({key_a: 1.0}, "float"),
        ({key_a: -1}, "negative"),
        ({("S9", "P9"): 1}, "unknown combo"),
        ({"S1/P1": 1}, "bad key shape"),
        (5, "not a mapping"),
        ([("a", 1)], "list instead of mapping"),
    ]
    for orders, _label in invalid_orders:
        with pytest.raises(ValueError):
            advance(state, orders, valid_demand, config)

    with pytest.raises(ValueError):
        advance(state, OrderProposal(week=2, orders={key_a: 1}), valid_demand, config)

    for bad_policy_result in (
        [("a", 1)],
        {key_a: True},
        {key_a: 1.0},
        {key_a: -1},
        {("S9", "P9"): 1},
        OrderProposal(week=1, orders={key_a: 1}),
    ):

        def policy(_state, _history, _config, value=bad_policy_result):
            return value

        with pytest.raises(ValueError):
            decide(state, {}, config, policy=policy)


def test_missing_combos_default_to_zero():
    key_a = ("S1", "P1")
    key_b = ("S2", "P1")
    state = SimState(
        week=1,
        combos=(ComboState("S1", "P1", 0, {}), ComboState("S2", "P1", 0, {})),
        version=0,
    )
    config = SimulatorConfig()
    proposal = decide(state, {}, config, policy=lambda _s, _h, _c: {key_a: 3})
    assert isinstance(proposal, OrderProposal)
    assert proposal.week == 1
    assert proposal.orders == {key_a: 3, key_b: 0}
    assert proposal.total_units == 3

    next_state, trace = advance(state, {key_a: 3}, {key_a: 0, key_b: 0}, config)
    combo_a, combo_b = trace.combos
    assert combo_a.order_qty == 3
    assert combo_a.order_arrival_week == 3
    assert combo_b.order_qty == 0
    assert combo_b.order_arrival_week is None
    assert next_state.combos[0].in_transit == {3: 3}
    assert next_state.combos[1].in_transit == {}


def test_decide_policy_none_returns_all_zero_proposal():
    key_a = ("S1", "P1")
    key_b = ("S2", "P1")
    state = SimState(
        week=2,
        combos=(ComboState("S1", "P1", 4, {}), ComboState("S2", "P1", 0, {})),
        version=0,
    )
    proposal = decide(state, {1: {key_a: 1, key_b: 0}}, SimulatorConfig())
    assert isinstance(proposal, OrderProposal)
    assert proposal.week == 2
    assert proposal.orders == {key_a: 0, key_b: 0}
    assert proposal.total_units == 0
    # The returned mapping is validated and wrapped (unknown key rejected).
    with pytest.raises(ValueError):
        decide(state, {}, SimulatorConfig(), policy=lambda _s, _h, _c: "not-a-mapping")


def test_decide_does_not_see_future_and_environment_order():
    key = ("S1", "P1")
    state = SimState(week=1, combos=(ComboState("S1", "P1", 0, {}),), version=0)
    config = SimulatorConfig()
    demand_by_week = {week: {key: week} for week in range(1, 9)}
    events: list[tuple[str, int]] = []
    seen_history_keys: list[tuple[int, list[int]]] = []

    def environment(week):
        events.append(("env", week))
        return demand_by_week[week]

    def policy(current_state, history, current_config):
        week = current_state.week
        events.append(("decide", week))
        seen_history_keys.append((week, sorted(history.keys())))
        # Attempt to poison the history copy; replay must be unaffected.
        history[week] = {key: 999}
        history[999] = {key: 999}
        table = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}
        return {key: table.get(week, 0)}

    result = replay(policy, state, environment, config)
    assert len(result.traces) == 8
    for week, keys in seen_history_keys:
        assert keys == list(range(1, week)), week
        assert week not in keys
        assert all(item < week for item in keys)
    expected_events = []
    for week in range(1, 9):
        expected_events.append(("decide", week))
        expected_events.append(("env", week))
    assert events == expected_events

    # decide itself rejects history for the current or a future week.
    state_week3 = SimState(week=3, combos=(ComboState("S1", "P1", 0, {}),), version=0)
    with pytest.raises(ValueError):
        decide(state_week3, {3: {key: 1}}, config)
    with pytest.raises(ValueError):
        decide(state_week3, {4: {key: 1}}, config)
    allowed = decide(state_week3, {1: {key: 1}, 2: {key: 0}}, config)
    assert allowed.total_units == 0


def test_advance_does_not_mutate_inputs():
    key = ("S1", "P1")
    source_buckets = {2: 4}
    state = SimState(
        week=1,
        combos=(ComboState("S1", "P1", 5, source_buckets),),
        version=0,
    )
    source_buckets[9] = 100  # constructor must have copied the mapping
    assert state.combos[0].in_transit == {2: 4}
    orders = {key: 3}
    demand = {key: 1}
    orders_snapshot = dict(orders)
    demand_snapshot = dict(demand)
    state_snapshot = state.to_dict()

    next_state, trace = advance(state, orders, demand, SimulatorConfig())
    assert orders == orders_snapshot
    assert demand == demand_snapshot
    assert state.to_dict() == state_snapshot
    assert state.week == 1
    assert state.version == 0
    assert state.combos[0].on_hand == 5
    assert state.combos[0].in_transit == {2: 4}
    assert next_state.week == 2
    assert next_state.version == 1
    assert next_state.combos[0].in_transit == {2: 4, 3: 3}
    assert trace.combos[0].order_qty == 3
    assert trace.combos[0].order_arrival_week == 3


def test_multi_combo_aggregation_and_sorting():
    key_a1 = ("S1", "P1")
    key_a2 = ("S1", "P2")
    key_b1 = ("S2", "P1")
    # Supplied unsorted; state must sort by (store_id, product_id).
    state = SimState(
        week=3,
        combos=(
            ComboState("S2", "P1", 5, {}),
            ComboState("S1", "P2", 0, {}),
            ComboState("S1", "P1", 2, {}),
        ),
        version=0,
    )
    assert [combo.key for combo in state.combos] == [key_a1, key_a2, key_b1]
    demand = {key_b1: 1, key_a2: 0, key_a1: 4}
    next_state, trace = advance(state, {}, demand, SimulatorConfig())
    assert [combo.key for combo in trace.combos] == [key_a1, key_a2, key_b1]
    combos = {combo.key: combo for combo in trace.combos}
    a1, a2, b1 = combos[key_a1], combos[key_a2], combos[key_b1]
    assert (a1.fulfilled, a1.lost, a1.ending) == (2, 2, 0)
    assert (a2.fulfilled, a2.lost, a2.ending) == (0, 0, 0)
    assert (b1.fulfilled, b1.lost, b1.ending) == (1, 0, 4)
    assert trace.holding_cost == Decimal("0.8")
    assert trace.lost_cost == Decimal("2")
    assert trace.total_cost == Decimal("2.8")
    assert trace.scored is True
    assert next_state.version == 1
    assert sum(combo.on_hand for combo in next_state.combos) == 4

    breakdown = score([trace], SimulatorConfig())
    assert breakdown.holding == Decimal("0.8")
    assert breakdown.lost == Decimal("2")
    assert breakdown.total == Decimal("2.8")
    assert breakdown.holding + breakdown.lost == breakdown.total
    assert breakdown.lost_units == 2
    assert breakdown.ending_units == 4
    assert breakdown.fill_rate == Decimal(3) / Decimal(5)


def test_score_rejects_duplicates_and_breaks_down_split():
    key = ("S1", "P1")
    state = SimState(week=3, combos=(ComboState("S1", "P1", 3, {}),), version=0)
    next_state, trace = advance(state, {}, {key: 1}, SimulatorConfig())
    next_state2, trace2 = advance(next_state, {}, {key: 0}, SimulatorConfig())
    breakdown = score([trace2, trace], SimulatorConfig())
    assert breakdown.scored_weeks == (3, 4)
    assert breakdown.holding == Decimal("0.4") + Decimal("0.4")
    assert breakdown.lost == 0
    assert breakdown.total == breakdown.holding + breakdown.lost
    assert breakdown.ending_units == 2
    with pytest.raises(ValueError):
        score([trace, trace], SimulatorConfig())


def test_compare_script_writes_validation_json(tmp_path, capsys):
    output = tmp_path / "validation.json"
    exit_code = compare_main(["--fixtures-dir", str(FIXTURES_DIR), "--output", str(output)])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "PASS single_combo_basic" in captured.out
    assert "PASS timing_edges" in captured.out
    assert "OVERALL PASS" in captured.out
    assert "NOT_RUN" in captured.out

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["overall_status"] == "PASS"
    assert report["official_verification"] == "NOT_VERIFIED_AGAINST_OFFICIAL_SIMULATOR"
    assert report["official_benchmark"]["target_eur"] == 4334
    assert report["official_benchmark"]["status"] == "NOT_RUN"
    assert "NOT_VERIFIED_AGAINST_OFFICIAL_SIMULATOR" in report["difference_explanation"]
    assert report["rules"]["simulator_config"]["holding_cost"] == "0.2"
    assert report["rules"]["fixture_rule_alignment"]["status"] == "PASS"
    single = report["fixture_results"]["single_combo_basic"]
    assert single["status"] == "PASS"
    assert single["diffs"] == []
    assert single["observed"]["total_cost_eur"] == "9.4"
    assert single["observed"]["holding_cost_eur"] == "1.4"
    assert single["observed"]["lost_cost_eur"] == "8"
    assert single["invariants"] == {
        "conservation": True,
        "non_negative_inventory": True,
        "split_equals_total": True,
    }
    timing = report["fixture_results"]["timing_edges"]
    assert timing["status"] == "PASS"
    assert len(timing["scenarios"]) == 3
    assert all(scenario["status"] == "PASS" for scenario in timing["scenarios"])
    assert report["diffs"] == []


def test_compare_script_reports_mismatch(tmp_path, capsys):
    fixtures_copy = tmp_path / "fixtures"
    fixtures_copy.mkdir()
    shutil.copy(SINGLE_FIXTURE, fixtures_copy / SINGLE_FIXTURE.name)
    shutil.copy(TIMING_FIXTURE, fixtures_copy / TIMING_FIXTURE.name)
    single_path = fixtures_copy / SINGLE_FIXTURE.name
    fixture = json.loads(single_path.read_text(encoding="utf-8"))
    fixture["expected"]["totals"]["total_cost_eur"] = "9.5"
    single_path.write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")

    output = tmp_path / "validation.json"
    exit_code = compare_main(["--fixtures-dir", str(fixtures_copy), "--output", str(output)])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "FAIL single_combo_basic" in captured.out
    assert "OVERALL FAIL" in captured.out
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["overall_status"] == "FAIL"
    single = report["fixture_results"]["single_combo_basic"]
    assert single["status"] == "FAIL"
    assert any(diff["field"] == "totals.total_cost_eur" for diff in single["diffs"])
    assert report["official_benchmark"]["status"] == "NOT_RUN"
