"""Deterministic VN2 rolling backtest (P3).

Window semantics
----------------
* Each :class:`BacktestWindow` covers ``config.horizon_weeks`` (default 8)
  consecutive absolute weeks starting at ``start_week``.
* Relative week ``t`` (1-based) maps to absolute week ``start_week + t - 1``.
  A decision at the start of relative week ``t`` only uses absolute history
  weeks strictly before ``start_week + t - 1``; the forecast ``as_of_week`` is
  ``start_week + t - 2`` (so the first order week uses ``start_week - 1``).
* Demand for every relative week comes from the frozen scenario and is passed
  only to :func:`operations.vn2_simulator.advance`; the policy sees only the
  current state and forecasts fitted on history ``<= as_of_week``.
* Initial state is derived per combo from the 13 weeks before the window:
  ``ceil(mean(in-stock weekly sales) * 2)`` (falling back to all lookback weeks
  and then to 0), ``in_transit = 0``.
* Fill rate is the simulator's scored-week fill rate (relative weeks 3-8). The
  all-8-week fill rate in the P2 simulator fixtures is a different caliber.
"""

from __future__ import annotations

import csv
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from operations.vn2_etl import HISTORY_FIRST_WEEK, HISTORY_LAST_WEEK, TIME_SPLITS
from operations.vn2_forecast import (
    ComboKey,
    NormalizedRow,
    build_series_index,
    forecast_from_series,
    normalize_history_rows,
)
from operations.vn2_policy import PolicyParams, propose_orders
from operations.vn2_repository import HistoryRow
from operations.vn2_simulator import (
    ComboState,
    OrderProposal,
    SimState,
    SimulatorConfig,
    advance,
    score,
)

FACT_FILENAME = "fact_weekly_sales.csv"
DIM_COMBO_FILENAME = "dim_combo.csv"
FACT_COLUMNS = ["store_id", "product_id", "week_idx", "sales_qty", "in_stock"]
DIM_COMBO_COLUMNS = ["store_id", "product_id"]
INITIAL_LOOKBACK_WEEKS = 13
SCENARIOS: tuple[str, ...] = ("base", "oos_uplift")
ALLOWED_SPLITS: tuple[str, ...] = ("development", "validation")
FORBIDDEN_PATH_FRAGMENTS: tuple[str, ...] = ("sealed", "eval_demand", "official_replay")
HOLDOUT_FIRST_WEEK = int(TIME_SPLITS["holdout"]["from_week"])
HOLDOUT_LAST_WEEK = int(TIME_SPLITS["holdout"]["to_week"])
PROTOCOL_WINDOW_WEEKS = 8


@dataclass(frozen=True)
class BacktestWindow:
    window_id: str
    start_week: int
    split: str

    def __post_init__(self) -> None:
        if not isinstance(self.window_id, str) or not self.window_id:
            raise ValueError("window_id must be a non-empty string")
        if isinstance(self.start_week, bool) or not isinstance(self.start_week, int):
            raise ValueError("start_week must be an int")
        if self.start_week < HISTORY_FIRST_WEEK:
            raise ValueError(f"start_week must be >= {HISTORY_FIRST_WEEK}")
        if self.split not in ALLOWED_SPLITS:
            raise ValueError(f"split must be one of {ALLOWED_SPLITS}, got {self.split!r}")
        if self.start_week + PROTOCOL_WINDOW_WEEKS - 1 > HISTORY_LAST_WEEK:
            raise ValueError(
                f"window end week {self.start_week + PROTOCOL_WINDOW_WEEKS - 1} "
                f"exceeds history {HISTORY_LAST_WEEK}"
            )
        if _overlaps_holdout(self.start_week, self.start_week + PROTOCOL_WINDOW_WEEKS - 1):
            raise ValueError(
                f"holdout weeks {HOLDOUT_FIRST_WEEK}-{HOLDOUT_LAST_WEEK} "
                "must not be evaluated in P3"
            )


def _overlaps_holdout(start_week: int, end_week: int) -> bool:
    return start_week <= HOLDOUT_LAST_WEEK and end_week >= HOLDOUT_FIRST_WEEK


def _contains_forbidden(path: Path) -> bool:
    parts = str(path).replace("\\", "/").split("/")
    for part in parts:
        lowered = part.lower()
        if any(fragment in lowered for fragment in FORBIDDEN_PATH_FRAGMENTS):
            return True
    return False


def _checked_path(path: Path) -> Path:
    if _contains_forbidden(path):
        raise ValueError("forbidden or sealed path rejected")
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    if _contains_forbidden(resolved):
        raise ValueError("forbidden or sealed path rejected")
    return path


def _fact_file(data_dir: Any) -> Path:
    base = Path(data_dir)
    _checked_path(base)
    target = base / FACT_FILENAME if base.is_dir() else base
    _checked_path(target)
    if not target.is_file():
        raise FileNotFoundError(f"history snapshot not found: {target}")
    return target


def _parse_int(text: str, name: str, *, line_number: int) -> int:
    try:
        return int(text)
    except (TypeError, ValueError):
        raise ValueError(f"malformed {name} at line {line_number}: {text!r}") from None


def load_history_rows(data_dir: Any) -> list[HistoryRow]:
    """Read ``fact_weekly_sales.csv`` from a local (git-ignored) snapshot dir.

    ``data_dir`` may be the snapshot directory or the CSV file itself. Paths
    containing sealed/forbidden fragments are rejected before opening anything.
    Rows are returned sorted by ``(store_id, product_id, week_idx)``.
    """

    target = _fact_file(data_dir)
    rows: list[HistoryRow] = []
    seen: set[tuple[str, str, int]] = set()
    with target.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"unexpected history header: {header!r}")
        cleaned_header = [name.strip() for name in header]
        if any(not name for name in cleaned_header) or len(set(cleaned_header)) != len(
            cleaned_header
        ):
            raise ValueError(f"unexpected history header: {header!r}")
        column_index = {name: index for index, name in enumerate(cleaned_header)}
        missing = [name for name in FACT_COLUMNS if name not in column_index]
        if missing:
            raise ValueError(f"unexpected history header: {header!r}; missing {missing!r}")
        row_width = len(cleaned_header)
        for line_number, raw in enumerate(reader, start=2):
            if len(raw) != row_width:
                raise ValueError(f"malformed history row at line {line_number}")
            store_id = raw[column_index["store_id"]].strip()
            product_id = raw[column_index["product_id"]].strip()
            week_text = raw[column_index["week_idx"]]
            qty_text = raw[column_index["sales_qty"]]
            stock_text = raw[column_index["in_stock"]]
            if not store_id or not product_id:
                raise ValueError(f"empty store_id/product_id at line {line_number}")
            week_idx = _parse_int(week_text, "week_idx", line_number=line_number)
            sales_qty = _parse_int(qty_text, "sales_qty", line_number=line_number)
            if not HISTORY_FIRST_WEEK <= week_idx <= HISTORY_LAST_WEEK:
                raise ValueError(f"week_idx out of range at line {line_number}: {week_idx}")
            if sales_qty < 0:
                raise ValueError(f"negative sales_qty at line {line_number}: {sales_qty}")
            stock_lower = stock_text.strip().lower()
            if stock_lower not in ("true", "false"):
                raise ValueError(f"malformed in_stock at line {line_number}: {stock_text!r}")
            key = (store_id, product_id, week_idx)
            if key in seen:
                raise ValueError(f"duplicate history key at line {line_number}: {key!r}")
            seen.add(key)
            rows.append(
                HistoryRow(
                    store_id=store_id,
                    product_id=product_id,
                    week_idx=week_idx,
                    sales_qty=sales_qty,
                    in_stock=stock_lower == "true",
                )
            )
    rows.sort(key=lambda row: (row.store_id, row.product_id, row.week_idx))
    return rows


def _row_combo_key(row: Any) -> ComboKey:
    if isinstance(row, Mapping):
        store_id = row.get("store_id")
        product_id = row.get("product_id")
    else:
        store_id = getattr(row, "store_id", None)
        product_id = getattr(row, "product_id", None)
    if not isinstance(store_id, str) or not store_id:
        raise ValueError("history row store_id must be a non-empty string")
    if not isinstance(product_id, str) or not product_id:
        raise ValueError("history row product_id must be a non-empty string")
    return (store_id, product_id)


def load_combos(
    data_dir: Any,
    history_rows: Iterable[Any] | None = None,
) -> tuple[ComboKey, ...]:
    """Return sorted combos from ``dim_combo.csv`` or from fact unique keys."""

    base = Path(data_dir)
    _checked_path(base)
    dim_path = base / DIM_COMBO_FILENAME if base.is_dir() else None
    if dim_path is not None and dim_path.exists():
        _checked_path(dim_path)
        combos: set[ComboKey] = set()
        with dim_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            cleaned = [name.strip() for name in header] if header else []
            column_index = {name: index for index, name in enumerate(cleaned)}
            missing = [name for name in DIM_COMBO_COLUMNS if name not in column_index]
            if missing or len(set(cleaned)) != len(cleaned):
                raise ValueError(f"unexpected dim_combo header: {header!r}; missing {missing!r}")
            for line_number, raw in enumerate(reader, start=2):
                if len(raw) != len(cleaned):
                    raise ValueError(f"malformed dim_combo row at line {line_number}")
                store_id = raw[column_index["store_id"]].strip()
                product_id = raw[column_index["product_id"]].strip()
                if not store_id or not product_id:
                    raise ValueError(f"empty combo at line {line_number}")
                combos.add((store_id, product_id))
        return tuple(sorted(combos))
    if history_rows is None:
        history_rows = load_history_rows(data_dir)
    return tuple(sorted({_row_combo_key(row) for row in history_rows}))


def _window_row_map(
    normalized: Sequence[NormalizedRow],
) -> dict[tuple[str, str, int], tuple[int, bool]]:
    return {(row[0], row[1], row[2]): (row[3], row[4]) for row in normalized}


def _derive_initial_state_inputs(
    combos: Sequence[ComboKey],
    row_map: Mapping[tuple[str, str, int], tuple[int, bool]],
    start_week: int,
) -> tuple[dict[ComboKey, int], dict[ComboKey, int | None]]:
    on_hand: dict[ComboKey, int] = {}
    uplift: dict[ComboKey, int | None] = {}
    low_week = start_week - INITIAL_LOOKBACK_WEEKS
    high_week = start_week - 1
    for key in combos:
        in_stock_values: list[int] = []
        all_values: list[int] = []
        for week in range(low_week, high_week + 1):
            entry = row_map.get((key[0], key[1], week))
            if entry is None:
                continue
            qty, in_stock = entry
            all_values.append(qty)
            if in_stock:
                in_stock_values.append(qty)
        if in_stock_values:
            total = sum(in_stock_values)
            count = len(in_stock_values)
        elif all_values:
            total = sum(all_values)
            count = len(all_values)
        else:
            total = 0
            count = 0
        on_hand[key] = 0 if count == 0 else (2 * total + count - 1) // count
        uplift[key] = (
            None if not in_stock_values else int(round(statistics.median(in_stock_values)))
        )
    return on_hand, uplift


def _window_demands(
    combos: Sequence[ComboKey],
    row_map: Mapping[tuple[str, str, int], tuple[int, bool]],
    start_week: int,
    horizon: int,
    scenario: str,
    uplift: Mapping[ComboKey, int | None],
) -> dict[int, dict[ComboKey, int]]:
    demands: dict[int, dict[ComboKey, int]] = {}
    for local_week in range(1, horizon + 1):
        absolute_week = start_week + local_week - 1
        week_demand: dict[ComboKey, int] = {}
        for key in combos:
            entry = row_map.get((key[0], key[1], absolute_week))
            if entry is None:
                raise ValueError(f"missing history row for combo {key!r} at week {absolute_week}")
            qty, in_stock = entry
            if scenario == "base" or in_stock:
                week_demand[key] = qty
            else:
                floor_value = uplift[key]
                week_demand[key] = qty if floor_value is None else max(qty, floor_value)
        demands[local_week] = week_demand
    return demands


def _run_window(
    window: BacktestWindow,
    policy_params: PolicyParams,
    scenario: str,
    config: SimulatorConfig,
    combos: Sequence[ComboKey],
    series_index: Mapping[ComboKey, Any],
    row_map: Mapping[tuple[str, str, int], tuple[int, bool]],
) -> dict[str, Any]:
    horizon = config.horizon_weeks
    if _overlaps_holdout(window.start_week, window.start_week + horizon - 1):
        raise ValueError(
            f"holdout weeks {HOLDOUT_FIRST_WEEK}-{HOLDOUT_LAST_WEEK} must not be evaluated"
        )
    on_hand, uplift = _derive_initial_state_inputs(combos, row_map, window.start_week)
    demands = _window_demands(
        combos,
        row_map,
        window.start_week,
        horizon,
        scenario,
        uplift,
    )
    initial_on_hand_total = sum(on_hand.values())
    state = SimState(
        week=1,
        combos=tuple(ComboState(key[0], key[1], on_hand[key], {}) for key in combos),
        version=0,
    )
    traces = []
    orders_total = 0
    abs_error = 0.0
    demand_total = 0
    observation_count = 0
    forecast_parameters = {"method": policy_params.method}
    for local_week in range(1, horizon + 1):
        as_of_week = window.start_week + local_week - 2
        forecasts = forecast_from_series(series_index, as_of_week, 1, forecast_parameters)
        if config.is_order_week(local_week):
            proposal = propose_orders(state, forecasts, policy_params, order_week=local_week)
        else:
            proposal = OrderProposal(week=local_week, orders={key: 0 for key in combos})
        orders_total += proposal.total_units
        next_state, trace = advance(state, proposal, demands[local_week], config)
        if trace.scored:
            for combo in trace.combos:
                item = forecasts.get(combo.key)
                if item is None:
                    raise ValueError(f"missing forecast for combo {combo.key!r}")
                error = float(item.weekly_forecast) - combo.demand
                abs_error += abs(error)
                demand_total += combo.demand
                observation_count += 1
        traces.append(trace)
        state = next_state
    cost = score(traces, config)
    holding_cost = round(float(cost.holding), 4)
    lost_cost = round(float(cost.lost), 4)
    total_cost = round(holding_cost + lost_cost, 4)
    fill_rate = None if cost.fill_rate is None else float(cost.fill_rate)
    wape = None if demand_total == 0 else abs_error / demand_total
    mae = None if observation_count == 0 else abs_error / observation_count
    return {
        "window_id": window.window_id,
        "start_week": window.start_week,
        "split": window.split,
        "total_cost": total_cost,
        "holding_cost": holding_cost,
        "lost_cost": lost_cost,
        "total": total_cost,
        "holding": holding_cost,
        "lost": lost_cost,
        "currency": config.currency,
        "fill_rate": fill_rate,
        "lost_units": cost.lost_units,
        "ending_units": cost.ending_units,
        "scored_weeks": list(cost.scored_weeks),
        "wape": wape,
        "mae": mae,
        "orders_total": orders_total,
        "initial_on_hand_total": initial_on_hand_total,
        "demand_total": demand_total,
    }


def _summarize(window_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    count = len(window_results)
    if count == 0:
        sums = {
            "total_cost": 0.0,
            "holding_cost": 0.0,
            "lost_cost": 0.0,
            "total": 0.0,
            "holding": 0.0,
            "lost": 0.0,
        }
        return {
            "window_count": 0,
            "mean_total_cost": None,
            "sum_total_cost": 0.0,
            "sum": sums,
            "mean_fill_rate": None,
        }
    total_cost_sum = round(sum(float(item["total_cost"]) for item in window_results), 4)
    holding_sum = round(sum(float(item["holding_cost"]) for item in window_results), 4)
    lost_sum = round(sum(float(item["lost_cost"]) for item in window_results), 4)
    sums = {
        "total_cost": total_cost_sum,
        "holding_cost": holding_sum,
        "lost_cost": lost_sum,
        "total": total_cost_sum,
        "holding": holding_sum,
        "lost": lost_sum,
    }
    fills = [float(item["fill_rate"]) for item in window_results if item["fill_rate"] is not None]
    mean_fill_rate = None if not fills else sum(fills) / len(fills)
    return {
        "window_count": count,
        "mean_total_cost": round(total_cost_sum / count, 4),
        "sum_total_cost": total_cost_sum,
        "sum": sums,
        "mean_fill_rate": mean_fill_rate,
    }


def _normalize_combos(combos: Iterable[Any]) -> tuple[ComboKey, ...]:
    if combos is None or isinstance(combos, (str, bytes, Mapping)):
        raise ValueError("combos must be an iterable of (store_id, product_id) pairs")
    cleaned: list[ComboKey] = []
    seen: set[ComboKey] = set()
    for item in combos:
        if not (
            isinstance(item, tuple)
            and len(item) == 2
            and all(isinstance(part, str) and part for part in item)
        ):
            raise ValueError(f"combo must be a (store_id, product_id) string pair: {item!r}")
        if item in seen:
            raise ValueError(f"duplicate combo: {item!r}")
        seen.add(item)
        cleaned.append(item)
    return tuple(sorted(cleaned))


def backtest(
    policy_params: PolicyParams,
    windows: Sequence[BacktestWindow],
    scenario: str,
    config: SimulatorConfig,
    *,
    history_rows: Iterable[Any],
    combos: Iterable[ComboKey],
) -> dict[str, Any]:
    """Run a policy over ``windows`` and return a JSON-serialisable report."""

    if not isinstance(policy_params, PolicyParams):
        raise ValueError("policy_params must be PolicyParams")
    if not isinstance(config, SimulatorConfig):
        raise ValueError("config must be a SimulatorConfig")
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}, got {scenario!r}")
    window_list: list[BacktestWindow] = []
    seen_ids: set[str] = set()
    for item in windows:
        if not isinstance(item, BacktestWindow):
            raise ValueError("windows must contain BacktestWindow records")
        if item.window_id in seen_ids:
            raise ValueError(f"duplicate window_id: {item.window_id!r}")
        seen_ids.add(item.window_id)
        window_list.append(item)
    combo_keys = _normalize_combos(combos)
    normalized = normalize_history_rows(history_rows)
    series_index = build_series_index(normalized)
    row_map = _window_row_map(normalized)
    window_results = [
        _run_window(
            window,
            policy_params,
            scenario,
            config,
            combo_keys,
            series_index,
            row_map,
        )
        for window in window_list
    ]
    summary = _summarize(window_results)
    summary["windows"] = window_results
    return {
        "scenario": scenario,
        "policy": policy_params.to_dict(),
        "config": config.to_dict(),
        "windows": window_results,
        "per_window": window_results,
        "summary": summary,
    }
