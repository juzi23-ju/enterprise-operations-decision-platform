"""Deterministic VN2 replenishment policy (P3).

The policy is a forecast-driven base-stock rule::

    target      = weekly_forecast * coverage_weeks
                  + safety_factor * sigma * sqrt(3)
    projected   = on_hand + in_transit(arrival_week <= order_week + 2)
                  - weekly_forecast * 2
    order_qty   = max(0, ceil(target - projected))

``sqrt(3)`` covers the two-week lead time plus one review week; the ``* 2``
term is the expected lead-time demand. Missing state/forecast entries raise
``ValueError`` and are never zero-filled.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from operations.vn2_forecast import Forecast
from operations.vn2_simulator import ComboKey, OrderProposal, SimState

LEAD_TIME_WEEKS = 2
SAFETY_HORIZON_WEEKS = 3.0
CEIL_EPSILON = 1e-9


@dataclass(frozen=True)
class PolicyParams:
    candidate_id: str
    method: str
    coverage_weeks: float
    safety_factor: float

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise ValueError("candidate_id must be a non-empty string")
        if not isinstance(self.method, str) or not self.method:
            raise ValueError("method must be a non-empty string")
        for name in ("coverage_weeks", "safety_factor"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a non-negative finite number")
            number = float(value)
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"{name} must be a non-negative finite number")
            object.__setattr__(self, name, number)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "method": self.method,
            "coverage_weeks": self.coverage_weeks,
            "safety_factor": self.safety_factor,
        }


def _validate_combo_key(key: Any) -> ComboKey:
    if not (
        isinstance(key, tuple)
        and len(key) == 2
        and all(isinstance(part, str) and part for part in key)
    ):
        raise ValueError(f"forecast key must be a (store_id, product_id) pair: {key!r}")
    return key


def _validate_forecast(key: ComboKey, value: Any) -> Forecast:
    if not isinstance(value, Forecast):
        raise ValueError(f"forecast for {key!r} must be a Forecast")
    if value.combo_key != key:
        raise ValueError(f"forecast combo_key {value.combo_key!r} does not match key {key!r}")
    for name in ("weekly_forecast", "sigma"):
        number = getattr(value, name)
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise ValueError(f"forecast {name} for {key!r} must be a finite number")
        if not math.isfinite(float(number)) or float(number) < 0:
            raise ValueError(f"forecast {name} for {key!r} must be a finite non-negative number")
    return value


def propose_orders(
    state: SimState,
    forecasts: Mapping[ComboKey, Forecast],
    params: PolicyParams,
    *,
    order_week: int,
) -> OrderProposal:
    """Propose integer order quantities for ``state`` at ``order_week``."""

    if not isinstance(state, SimState):
        raise ValueError("state must be a SimState")
    if not isinstance(params, PolicyParams):
        raise ValueError("params must be PolicyParams")
    if isinstance(order_week, bool) or not isinstance(order_week, int) or order_week < 1:
        raise ValueError("order_week must be an int >= 1")
    if not isinstance(forecasts, Mapping):
        raise ValueError("forecasts must be a mapping of ComboKey -> Forecast")

    normalized: dict[ComboKey, Forecast] = {}
    for raw_key, value in forecasts.items():
        key = _validate_combo_key(raw_key)
        normalized[key] = _validate_forecast(key, value)

    arrival_horizon = order_week + LEAD_TIME_WEEKS
    orders: dict[ComboKey, int] = {}
    for combo in state.combos:
        key = combo.key
        if key not in normalized:
            raise ValueError(f"missing forecast for combo {key!r}; refusing to zero-fill")
        item = normalized[key]
        weekly = float(item.weekly_forecast)
        target = weekly * params.coverage_weeks + params.safety_factor * float(
            item.sigma
        ) * math.sqrt(SAFETY_HORIZON_WEEKS)
        due_in_transit = sum(
            quantity for arrival, quantity in combo.in_transit.items() if arrival <= arrival_horizon
        )
        projected = combo.on_hand + due_in_transit - weekly * LEAD_TIME_WEEKS
        raw_order = target - projected
        if raw_order <= 0:
            orders[key] = 0
        else:
            orders[key] = int(math.ceil(raw_order - CEIL_EPSILON))
    return OrderProposal(week=order_week, orders=orders)
