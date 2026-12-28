"""Deterministic VN2 replenishment simulator (P2).

Frozen semantics
----------------
* Weeks are 1-based. ``SimState.week`` is the week that has not been settled yet.
* Six weekly order slots (weeks 1..6), fixed lead time 2 weeks: an order placed
  at the start of week ``X`` arrives at the start of week ``X + lead_time_weeks``.
  A weekend-of-week-X submission is equivalent to starting week X+1, so it
  arrives at week X+3 (see :func:`arrival_week`).
* Settlement of week ``w`` (see :func:`advance`): arrivals in bucket ``w`` enter
  available stock first; ``available = on_hand + arrival``;
  ``fulfilled = min(demand, available)``; ``lost = max(demand - available, 0)``;
  ``ending = available - fulfilled >= 0``. Orders placed in week ``w`` (only
  weeks in ``config.order_weeks``) enter the in-transit bucket
  ``w + lead_time_weeks``.
* Scoring starts at ``config.score_start_week`` (default 3): weeks before that
  still move inventory, but holding and lost costs are recorded as 0. Holding
  cost is ``ending * holding_cost`` per scored week; in-transit stock is never
  charged holding. Lost cost is ``lost * lost_cost`` per scored week.
* ``OrderProposal.orders`` and demand mappings are keyed by
  ``(store_id, product_id)``. A combo omitted from an order mapping is
  explicitly treated as an order of 0 (normalised proposals always list every
  combo). Demand must cover every combo; a missing combo is an error, never
  silently 0.
* All quantities are non-negative ``int`` (``bool`` and ``float`` are
  rejected). Money is ``Decimal`` and serialises to decimal strings.
* ``advance`` never mutates its inputs; states are deep-copied on construction.
* Strategies only observe the state and demand history of weeks strictly before
  the current week; ``decide`` rejects history entries for the current or future
  weeks and hands a defensive copy to the policy.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

DEFAULT_ORDER_WEEKS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
DEFAULT_LEAD_TIME_WEEKS = 2
DEFAULT_SCORE_START_WEEK = 3

ComboKey = tuple[str, str]


class SimulationValidationError(ValueError):
    """Raised when simulator inputs violate the frozen contract."""


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SimulationValidationError(f"{name} must be an int, got {value!r}")
    if minimum is not None and value < minimum:
        raise SimulationValidationError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_money(value: Any, name: str) -> Decimal:
    if not isinstance(value, Decimal):
        raise SimulationValidationError(f"{name} must be a Decimal, got {value!r}")
    if not value.is_finite() or value < 0:
        raise SimulationValidationError(f"{name} must be a finite non-negative Decimal")
    return value


def _require_combo_key(key: Any, label: str) -> ComboKey:
    if not (
        isinstance(key, tuple)
        and len(key) == 2
        and all(isinstance(part, str) and part for part in key)
    ):
        raise SimulationValidationError(
            f"{label} key must be a (store_id, product_id) string pair, got {key!r}"
        )
    return key


def decimal_to_str(value: Decimal) -> str:
    """Canonical decimal string used for deterministic serialisation."""

    if value == 0:
        return "0"
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


@dataclass(frozen=True)
class SimulatorConfig:
    horizon_weeks: int = 8
    order_weeks: tuple[int, ...] = DEFAULT_ORDER_WEEKS
    lead_time_weeks: int = DEFAULT_LEAD_TIME_WEEKS
    score_start_week: int = DEFAULT_SCORE_START_WEEK
    holding_cost: Decimal = Decimal("0.2")
    lost_cost: Decimal = Decimal("1")
    currency: str = "EUR"

    def __post_init__(self) -> None:
        _require_int(self.horizon_weeks, "horizon_weeks", minimum=1)
        weeks = tuple(self.order_weeks)
        for week in weeks:
            _require_int(week, "order_weeks entry", minimum=1)
            if week > self.horizon_weeks:
                raise SimulationValidationError(
                    f"order week {week} exceeds horizon_weeks {self.horizon_weeks}"
                )
        if len(set(weeks)) != len(weeks):
            raise SimulationValidationError("order_weeks must not contain duplicates")
        object.__setattr__(self, "order_weeks", tuple(sorted(weeks)))
        _require_int(self.lead_time_weeks, "lead_time_weeks", minimum=1)
        _require_int(self.score_start_week, "score_start_week", minimum=1)
        _require_money(self.holding_cost, "holding_cost")
        _require_money(self.lost_cost, "lost_cost")
        if not isinstance(self.currency, str) or not self.currency:
            raise SimulationValidationError("currency must be a non-empty string")

    def is_order_week(self, week: int) -> bool:
        return week in self.order_weeks

    def is_scored_week(self, week: int) -> bool:
        return week >= self.score_start_week

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon_weeks": self.horizon_weeks,
            "order_weeks": list(self.order_weeks),
            "lead_time_weeks": self.lead_time_weeks,
            "score_start_week": self.score_start_week,
            "holding_cost": decimal_to_str(self.holding_cost),
            "lost_cost": decimal_to_str(self.lost_cost),
            "currency": self.currency,
            "week_index_base": 1,
        }


DEFAULT_CONFIG = SimulatorConfig()


@dataclass(frozen=True)
class ComboState:
    store_id: str
    product_id: str
    on_hand: int
    in_transit: Mapping[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.store_id, str) or not self.store_id:
            raise SimulationValidationError("store_id must be a non-empty string")
        if not isinstance(self.product_id, str) or not self.product_id:
            raise SimulationValidationError("product_id must be a non-empty string")
        _require_int(self.on_hand, "on_hand", minimum=0)
        if not isinstance(self.in_transit, Mapping):
            raise SimulationValidationError("in_transit must be a mapping of arrival_week -> qty")
        cleaned: dict[int, int] = {}
        for arrival, quantity in self.in_transit.items():
            arrival_week_value = _require_int(arrival, "in_transit arrival_week", minimum=1)
            quantity_value = _require_int(quantity, f"in_transit qty for week {arrival}", minimum=0)
            if quantity_value:
                cleaned[arrival_week_value] = quantity_value
        object.__setattr__(self, "in_transit", dict(sorted(cleaned.items())))

    @property
    def key(self) -> ComboKey:
        return (self.store_id, self.product_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_id": self.store_id,
            "product_id": self.product_id,
            "on_hand": self.on_hand,
            "in_transit": [
                {"arrival_week": week, "quantity": quantity}
                for week, quantity in sorted(self.in_transit.items())
            ],
        }


@dataclass(frozen=True)
class SimState:
    week: int
    combos: Sequence[ComboState]
    version: int = 0

    def __post_init__(self) -> None:
        _require_int(self.week, "week", minimum=1)
        _require_int(self.version, "version", minimum=0)
        raw: Iterable[Any]
        if isinstance(self.combos, Mapping):
            raw = self.combos.values()
        else:
            raw = self.combos
        clones: list[ComboState] = []
        seen: set[ComboKey] = set()
        for combo in raw:
            if not isinstance(combo, ComboState):
                raise SimulationValidationError("combos must contain ComboState records")
            if combo.key in seen:
                raise SimulationValidationError(f"duplicate combo in state: {combo.key!r}")
            seen.add(combo.key)
            for arrival in combo.in_transit:
                if arrival < self.week:
                    raise SimulationValidationError(
                        f"in_transit arrival week {arrival} must not precede state week {self.week}"
                    )
            clones.append(
                ComboState(
                    combo.store_id,
                    combo.product_id,
                    combo.on_hand,
                    dict(combo.in_transit),
                )
            )
        clones.sort(key=lambda item: item.key)
        object.__setattr__(self, "combos", tuple(clones))

    @property
    def combo_keys(self) -> tuple[ComboKey, ...]:
        return tuple(combo.key for combo in self.combos)

    def by_key(self) -> dict[ComboKey, ComboState]:
        return {combo.key: combo for combo in self.combos}

    def to_dict(self) -> dict[str, Any]:
        return {
            "week": self.week,
            "version": self.version,
            "combos": [combo.to_dict() for combo in self.combos],
        }


@dataclass(frozen=True)
class OrderProposal:
    week: int
    orders: Mapping[ComboKey, int]

    def __post_init__(self) -> None:
        _require_int(self.week, "proposal week", minimum=1)
        if not isinstance(self.orders, Mapping):
            raise SimulationValidationError("orders must be a mapping")
        cleaned: dict[ComboKey, int] = {}
        for key, quantity in self.orders.items():
            combo_key = _require_combo_key(key, "order")
            cleaned[combo_key] = _require_int(
                quantity, f"order quantity for {combo_key}", minimum=0
            )
        object.__setattr__(self, "orders", dict(sorted(cleaned.items())))

    @property
    def total_units(self) -> int:
        return sum(self.orders.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "week": self.week,
            "orders": [
                {"store_id": store_id, "product_id": product_id, "quantity": quantity}
                for (store_id, product_id), quantity in sorted(self.orders.items())
            ],
        }


@dataclass(frozen=True)
class ComboTrace:
    store_id: str
    product_id: str
    start_on_hand: int
    arrival: int
    available: int
    demand: int
    fulfilled: int
    lost: int
    ending: int
    in_transit_end: tuple[tuple[int, int], ...]
    order_qty: int
    order_arrival_week: int | None
    holding_cost: Decimal
    lost_cost: Decimal
    total_cost: Decimal

    @property
    def key(self) -> ComboKey:
        return (self.store_id, self.product_id)

    @property
    def in_transit_end_units(self) -> int:
        return sum(quantity for _, quantity in self.in_transit_end)

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_id": self.store_id,
            "product_id": self.product_id,
            "start_on_hand_units": self.start_on_hand,
            "arrival_units": self.arrival,
            "available_units": self.available,
            "demand_units": self.demand,
            "fulfilled_units": self.fulfilled,
            "lost_units": self.lost,
            "ending_inventory_units": self.ending,
            "in_transit_end_units": self.in_transit_end_units,
            "in_transit_end": [
                {"arrival_week": week, "quantity": quantity}
                for week, quantity in self.in_transit_end
            ],
            "order_qty": self.order_qty,
            "order_arrival_week": self.order_arrival_week,
            "holding_cost": decimal_to_str(self.holding_cost),
            "lost_cost": decimal_to_str(self.lost_cost),
            "total_cost": decimal_to_str(self.total_cost),
        }


@dataclass(frozen=True)
class WeekTrace:
    week: int
    scored: bool
    combos: tuple[ComboTrace, ...]
    holding_cost: Decimal
    lost_cost: Decimal
    total_cost: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {
            "week": self.week,
            "scored": self.scored,
            "combos": [combo.to_dict() for combo in self.combos],
            "holding_cost": decimal_to_str(self.holding_cost),
            "lost_cost": decimal_to_str(self.lost_cost),
            "total_cost": decimal_to_str(self.total_cost),
        }


@dataclass(frozen=True)
class CostBreakdown:
    holding: Decimal
    lost: Decimal
    total: Decimal
    scored_weeks: tuple[int, ...]
    fill_rate: Decimal | None
    lost_units: int
    ending_units: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "holding": decimal_to_str(self.holding),
            "lost": decimal_to_str(self.lost),
            "total": decimal_to_str(self.total),
            "scored_weeks": list(self.scored_weeks),
            "fill_rate": None if self.fill_rate is None else str(self.fill_rate),
            "lost_units": self.lost_units,
            "ending_units": self.ending_units,
        }


@dataclass(frozen=True)
class ReplayResult:
    traces: tuple[WeekTrace, ...]
    cost: CostBreakdown
    final_state: SimState
    proposals: tuple[OrderProposal, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "traces": [trace.to_dict() for trace in self.traces],
            "cost": self.cost.to_dict(),
            "final_state": self.final_state.to_dict(),
            "proposals": [proposal.to_dict() for proposal in self.proposals],
        }


def _require_config(config: Any) -> SimulatorConfig:
    if not isinstance(config, SimulatorConfig):
        raise SimulationValidationError("config must be a SimulatorConfig")
    return config


def _require_state(state: Any) -> SimState:
    if not isinstance(state, SimState):
        raise SimulationValidationError("state must be a SimState")
    return state


def _clone_state(state: SimState) -> SimState:
    return SimState(state.week, state.combos, state.version)


def _clone_history(
    history: Mapping[int, Mapping[ComboKey, int]],
) -> dict[int, dict[ComboKey, int]]:
    return {week: dict(demand) for week, demand in sorted(history.items())}


def _normalize_orders(
    orders: Any,
    state: SimState,
    config: SimulatorConfig,
    *,
    week: int,
) -> dict[ComboKey, int]:
    if isinstance(orders, OrderProposal):
        if orders.week != week:
            raise SimulationValidationError(
                f"proposal week {orders.week} does not match state week {week}"
            )
        raw = orders.orders
    elif isinstance(orders, Mapping):
        raw = orders
    else:
        raise SimulationValidationError("orders must be an OrderProposal or a mapping")

    valid_keys = {combo.key for combo in state.combos}
    for key, quantity in raw.items():
        combo_key = _require_combo_key(key, "order")
        if combo_key not in valid_keys:
            raise SimulationValidationError(f"unknown combo in orders: {combo_key!r}")
        _require_int(quantity, f"order quantity for {combo_key}", minimum=0)

    normalized = {combo.key: int(raw.get(combo.key, 0)) for combo in state.combos}
    if not config.is_order_week(week) and any(normalized.values()):
        raise SimulationValidationError(
            f"week {week} is not an order week; non-zero orders are not allowed"
        )
    return normalized


def _normalize_demand(
    demand: Any,
    state: SimState,
    *,
    label: str,
) -> dict[ComboKey, int]:
    if not isinstance(demand, Mapping):
        raise SimulationValidationError(f"{label} must be a mapping")
    valid_keys = {combo.key for combo in state.combos}
    for key, quantity in demand.items():
        combo_key = _require_combo_key(key, "demand")
        if combo_key not in valid_keys:
            raise SimulationValidationError(f"unknown combo in {label}: {combo_key!r}")
        _require_int(quantity, f"{label} quantity for {combo_key}", minimum=0)
    missing = [combo.key for combo in state.combos if combo.key not in demand]
    if missing:
        raise SimulationValidationError(f"{label} missing combos: {missing!r}")
    return {combo.key: int(demand[combo.key]) for combo in state.combos}


def _normalize_history(
    observed_history: Any,
    state: SimState,
    current_week: int,
) -> dict[int, dict[ComboKey, int]]:
    if not isinstance(observed_history, Mapping):
        raise SimulationValidationError("observed_history must be a mapping of week -> demand")
    valid_keys = {combo.key for combo in state.combos}
    normalized: dict[int, dict[ComboKey, int]] = {}
    for week, demand in observed_history.items():
        week_value = _require_int(week, "history week", minimum=1)
        if week_value >= current_week:
            raise SimulationValidationError(
                f"observed_history must not contain week {week_value} at decision week "
                f"{current_week}"
            )
        if not isinstance(demand, Mapping):
            raise SimulationValidationError("observed_history demand entries must be mappings")
        week_demand: dict[ComboKey, int] = {}
        for key, quantity in demand.items():
            combo_key = _require_combo_key(key, "history demand")
            if combo_key not in valid_keys:
                raise SimulationValidationError(
                    f"unknown combo in observed_history week {week_value}: {combo_key!r}"
                )
            week_demand[combo_key] = _require_int(
                quantity, f"observed_history quantity for {combo_key}", minimum=0
            )
        normalized[week_value] = dict(sorted(week_demand.items()))
    return dict(sorted(normalized.items()))


def arrival_week(
    order_week: int,
    weekend: bool = False,
    lead_time_weeks: int = DEFAULT_LEAD_TIME_WEEKS,
) -> int:
    """Arrival week for an order placed in ``order_week`` (1-based).

    Start-of-week placement: X -> X + lead_time (default X+2).
    Weekend placement is equivalent to starting the next week: X -> X+3.
    """

    _require_int(order_week, "order_week", minimum=1)
    if not isinstance(weekend, bool):
        raise SimulationValidationError("weekend must be a bool")
    _require_int(lead_time_weeks, "lead_time_weeks", minimum=1)
    effective_order_week = order_week + 1 if weekend else order_week
    return effective_order_week + lead_time_weeks


def decide(
    state_as_of: SimState,
    observed_history: Mapping[int, Mapping[ComboKey, int]],
    config: SimulatorConfig = DEFAULT_CONFIG,
    policy: Any = None,
) -> OrderProposal:
    """Produce the order proposal for ``state_as_of.week``.

    The policy only sees the current state and demand revealed for weeks
    strictly before the current week. ``policy`` is called as
    ``policy(state, observed_history, config)`` and must return a mapping of
    ``(store_id, product_id) -> int``; omitted combos mean 0. ``policy=None``
    yields an all-zero proposal.
    """

    config = _require_config(config)
    state = _require_state(state_as_of)
    week = state.week
    if week > config.horizon_weeks:
        raise SimulationValidationError(f"week {week} exceeds horizon_weeks {config.horizon_weeks}")
    history = _normalize_history(observed_history, state, week)
    if policy is None:
        raw: Any = {}
    else:
        raw = policy(_clone_state(state), _clone_history(history), config)
        if not isinstance(raw, Mapping):
            raise SimulationValidationError(
                "policy must return a mapping of (store_id, product_id) -> int"
            )
    normalized = _normalize_orders(raw, state, config, week=week)
    return OrderProposal(week=week, orders=normalized)


def advance(
    state: SimState,
    orders: OrderProposal | Mapping[ComboKey, int],
    realized_demand: Mapping[ComboKey, int],
    config: SimulatorConfig = DEFAULT_CONFIG,
) -> tuple[SimState, WeekTrace]:
    """Settle week ``state.week`` and return the next state plus its trace.

    Internal to the evaluation environment: strategies never receive
    ``realized_demand`` for the current or future weeks through ``decide``.
    Inputs are never mutated.
    """

    config = _require_config(config)
    state = _require_state(state)
    week = state.week
    if week > config.horizon_weeks:
        raise SimulationValidationError(f"week {week} exceeds horizon_weeks {config.horizon_weeks}")
    normalized_orders = _normalize_orders(orders, state, config, week=week)
    demand = _normalize_demand(realized_demand, state, label="realized_demand")
    scored = config.is_scored_week(week)

    combo_traces: list[ComboTrace] = []
    next_combos: list[ComboState] = []
    week_holding = Decimal(0)
    week_lost_cost = Decimal(0)

    for combo in state.combos:
        key = combo.key
        start_on_hand = combo.on_hand
        buckets = dict(combo.in_transit)
        arrival = buckets.pop(week, 0)
        available = start_on_hand + arrival
        demand_qty = demand[key]
        fulfilled = min(demand_qty, available)
        lost = demand_qty - fulfilled
        ending = available - fulfilled
        if ending < 0:  # defensive invariant; fulfilled <= available by construction
            raise SimulationValidationError(f"negative ending inventory for {key!r}")

        if scored:
            holding = Decimal(ending) * config.holding_cost
            lost_cost = Decimal(lost) * config.lost_cost
        else:
            holding = Decimal(0)
            lost_cost = Decimal(0)
        total_cost = holding + lost_cost

        order_qty = normalized_orders[key]
        order_arrival_week: int | None = None
        if order_qty > 0:
            order_arrival_week = week + config.lead_time_weeks
            buckets[order_arrival_week] = buckets.get(order_arrival_week, 0) + order_qty
        in_transit_end = tuple(sorted(buckets.items()))

        next_combos.append(
            ComboState(combo.store_id, combo.product_id, ending, dict(in_transit_end))
        )
        combo_traces.append(
            ComboTrace(
                store_id=combo.store_id,
                product_id=combo.product_id,
                start_on_hand=start_on_hand,
                arrival=arrival,
                available=available,
                demand=demand_qty,
                fulfilled=fulfilled,
                lost=lost,
                ending=ending,
                in_transit_end=in_transit_end,
                order_qty=order_qty,
                order_arrival_week=order_arrival_week,
                holding_cost=holding,
                lost_cost=lost_cost,
                total_cost=total_cost,
            )
        )
        week_holding += holding
        week_lost_cost += lost_cost

    next_state = SimState(week=week + 1, combos=tuple(next_combos), version=state.version + 1)
    trace = WeekTrace(
        week=week,
        scored=scored,
        combos=tuple(combo_traces),
        holding_cost=week_holding,
        lost_cost=week_lost_cost,
        total_cost=week_holding + week_lost_cost,
    )
    return next_state, trace


def score(
    traces: Iterable[WeekTrace],
    config: SimulatorConfig = DEFAULT_CONFIG,
) -> CostBreakdown:
    """Aggregate scored-week costs and service metrics from week traces."""

    config = _require_config(config)
    items = tuple(traces)
    for item in items:
        if not isinstance(item, WeekTrace):
            raise SimulationValidationError("traces must contain WeekTrace records")
    weeks = [item.week for item in items]
    if len(set(weeks)) != len(weeks):
        raise SimulationValidationError("traces must not contain duplicate weeks")
    ordered = tuple(sorted(items, key=lambda item: item.week))
    scored_traces = tuple(item for item in ordered if item.scored)
    holding = sum((item.holding_cost for item in scored_traces), Decimal(0))
    lost_cost = sum((item.lost_cost for item in scored_traces), Decimal(0))
    fulfilled_units = sum(combo.fulfilled for item in scored_traces for combo in item.combos)
    lost_units = sum(combo.lost for item in scored_traces for combo in item.combos)
    denominator = fulfilled_units + lost_units
    fill_rate = None if denominator == 0 else Decimal(fulfilled_units) / Decimal(denominator)
    ending_units = sum(combo.ending for combo in scored_traces[-1].combos) if scored_traces else 0
    return CostBreakdown(
        holding=holding,
        lost=lost_cost,
        total=holding + lost_cost,
        scored_weeks=tuple(item.week for item in scored_traces),
        fill_rate=fill_rate,
        lost_units=lost_units,
        ending_units=ending_units,
    )


def replay(
    policy: Any,
    initial_state: SimState,
    evaluation_environment: Any,
    config: SimulatorConfig = DEFAULT_CONFIG,
) -> ReplayResult:
    """Run ``policy`` through the 8-week evaluation horizon.

    ``evaluation_environment`` is either a callable ``week -> demand mapping``
    or a mapping ``week -> demand mapping``. Each week: ``decide`` (history holds
    only weeks strictly before the current week) then ``advance`` with the
    realized demand. Combos are processed in ``(store_id, product_id)`` order.
    """

    config = _require_config(config)
    initial_state = _require_state(initial_state)
    state = _clone_state(initial_state)
    if state.week > config.horizon_weeks:
        raise SimulationValidationError(
            f"week {state.week} exceeds horizon_weeks {config.horizon_weeks}"
        )
    if callable(evaluation_environment):
        environment_callable = evaluation_environment
        environment_mapping = None
    elif isinstance(evaluation_environment, Mapping):
        environment_callable = None
        environment_mapping = evaluation_environment
    else:
        raise SimulationValidationError(
            "evaluation_environment must be a callable or a mapping of week -> demand"
        )

    history: dict[int, dict[ComboKey, int]] = {}
    traces: list[WeekTrace] = []
    proposals: list[OrderProposal] = []

    while state.week <= config.horizon_weeks:
        week = state.week
        proposal = decide(state, _clone_history(history), config, policy=policy)
        if environment_callable is not None:
            realized_raw = environment_callable(week)
        else:
            if week not in environment_mapping:
                raise SimulationValidationError(
                    f"evaluation_environment missing realized demand for week {week}"
                )
            realized_raw = environment_mapping[week]
        realized = _normalize_demand(realized_raw, state, label=f"realized_demand[week={week}]")
        next_state, trace = advance(state, proposal, realized, config)
        traces.append(trace)
        proposals.append(proposal)
        history[week] = realized
        state = next_state

    trace_tuple = tuple(traces)
    return ReplayResult(
        traces=trace_tuple,
        cost=score(trace_tuple, config),
        final_state=state,
        proposals=tuple(proposals),
    )
