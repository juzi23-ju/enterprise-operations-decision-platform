"""Synthetic tests for VN2 forecast, policy and rolling backtest (P3)."""

from __future__ import annotations

import json
import math

import pytest

import operations.vn2_backtest as backtest_module
from operations.vn2_backtest import BacktestWindow, backtest, load_history_rows
from operations.vn2_forecast import Forecast, forecast
from operations.vn2_policy import PolicyParams, propose_orders
from operations.vn2_simulator import ComboState, SimState, SimulatorConfig


def _row(store_id: str, product_id: str, week_idx: int, sales_qty: int, in_stock: bool) -> dict:
    return {
        "store_id": store_id,
        "product_id": product_id,
        "week_idx": week_idx,
        "sales_qty": sales_qty,
        "in_stock": in_stock,
    }


def _forecast_obj(key: tuple[str, str], weekly: float, sigma: float = 0.0) -> Forecast:
    return Forecast(
        combo_key=key,
        as_of_week=10,
        horizon=1,
        weekly_forecast=weekly,
        sigma=sigma,
        method="ma13",
        training_cutoff=10,
        data_origin="derived:observed_sales_proxy",
    )


def _state(combos: list[ComboState], week: int = 1) -> SimState:
    return SimState(week=week, combos=tuple(combos), version=0)


def _history_rows(
    start_week: int,
    *,
    key: tuple[str, str] = ("s", "p"),
    lookback_qty: int = 10,
    window_qty: int = 10,
    window_in_stock: bool = True,
) -> list[dict]:
    rows = [
        _row(key[0], key[1], week, lookback_qty, True)
        for week in range(start_week - 13, start_week)
    ]
    rows.extend(
        _row(key[0], key[1], week, window_qty, window_in_stock)
        for week in range(start_week, start_week + 8)
    )
    return rows


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------


def test_forecast_future_rows_do_not_leak_and_cold_start_is_zero() -> None:
    key = ("store_a", "prod_1")
    past = [_row(key[0], key[1], week, 10, True) for week in range(1, 6)]

    base = forecast(past, 5, 1, {"method": "naive_ma8"})
    with_future = past + [_row(key[0], key[1], week, 999, True) for week in range(6, 10)]
    altered = past + [_row(key[0], key[1], week, 1, True) for week in range(6, 10)]
    leaked = forecast(with_future, 5, 1, {"method": "naive_ma8"})
    altered_result = forecast(altered, 5, 1, {"method": "naive_ma8"})

    assert base[key].weekly_forecast == pytest.approx(10.0)
    assert leaked[key].weekly_forecast == pytest.approx(10.0)
    assert altered_result[key].weekly_forecast == pytest.approx(10.0)
    assert base[key].sigma == pytest.approx(0.0)
    assert leaked[key].as_of_week == 5
    assert leaked[key].training_cutoff == 5

    future_only = [_row("store_b", "prod_2", week, 777, True) for week in range(6, 8)]
    combined = forecast(past + future_only, 5, 1, {"method": "naive_ma8"})
    cold_key = ("store_b", "prod_2")
    assert combined[cold_key].weekly_forecast == 0.0
    assert combined[cold_key].sigma == 0.0


def test_forecast_out_of_stock_weeks_excluded_from_mean_with_fallback() -> None:
    key = ("s", "p")
    rows = [_row(key[0], key[1], week, 10, True) for week in range(1, 9)]
    rows.extend(_row(key[0], key[1], week, 1000, False) for week in range(9, 11))

    result = forecast(rows, 10, 1, {"method": "naive_ma8"})
    assert result[key].weekly_forecast == pytest.approx(10.0)
    assert result[key].sigma == pytest.approx(0.0)

    only_oos = [_row("s", "q", week, 4, False) for week in range(1, 4)]
    fallback = forecast(only_oos, 3, 1, {"method": "ma13"})
    assert fallback[("s", "q")].weekly_forecast == pytest.approx(4.0)


def test_official_seasonal_clips_factor_and_falls_back_to_one() -> None:
    key = ("s", "p")
    # as_of=70: numerator window weeks 19..21, denominator window weeks 6..18.
    high_numerator = [_row(key[0], key[1], week, 1, True) for week in range(6, 19)] + [
        _row(key[0], key[1], week, 10, True) for week in range(19, 22)
    ]
    upper = forecast(high_numerator, 70, 1, {"method": "official_seasonal"})
    expected_base_upper = (10 * 1 + 3 * 10) / 13
    assert upper[key].weekly_forecast == pytest.approx(expected_base_upper * 2.0)

    low_numerator = [_row(key[0], key[1], week, 10, True) for week in range(6, 19)] + [
        _row(key[0], key[1], week, 0, True) for week in range(19, 22)
    ]
    lower = forecast(low_numerator, 70, 1, {"method": "official_seasonal"})
    expected_base_lower = (10 * 10 + 3 * 0) / 13
    assert lower[key].weekly_forecast == pytest.approx(expected_base_lower * 0.5)

    zero_denominator = [_row(key[0], key[1], week, 0, True) for week in range(6, 19)] + [
        _row(key[0], key[1], week, 10, True) for week in range(19, 22)
    ]
    zero_den = forecast(zero_denominator, 70, 1, {"method": "official_seasonal"})
    assert zero_den[key].weekly_forecast == pytest.approx((10 * 0 + 3 * 10) / 13)

    recent_only = [_row(key[0], key[1], week, 5, True) for week in range(60, 71)]
    missing_windows = forecast(recent_only, 70, 1, {"method": "official_seasonal"})
    assert missing_windows[key].weekly_forecast == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


def test_policy_projection_includes_arrival_at_order_plus_two_only() -> None:
    key = ("s", "p")
    params = PolicyParams("c1", "ma13", coverage_weeks=4.0, safety_factor=1.0)
    target = 10.0 * 4.0 + 1.0 * 2.0 * math.sqrt(3)

    included = propose_orders(
        _state([ComboState(key[0], key[1], 5, {3: 30, 4: 100})]),
        {key: _forecast_obj(key, 10.0, 2.0)},
        params,
        order_week=1,
    )
    expected_included = math.ceil(target - (5 + 30 - 20))
    assert included.orders[key] == expected_included

    excluded = propose_orders(
        _state([ComboState(key[0], key[1], 5, {4: 100})]),
        {key: _forecast_obj(key, 10.0, 2.0)},
        params,
        order_week=1,
    )
    expected_excluded = math.ceil(target - (5 + 0 - 20))
    assert excluded.orders[key] == expected_excluded
    assert excluded.orders[key] > included.orders[key]

    # Arrival week 4 is order_week+2 when order_week=2, so it is counted there.
    shifted = propose_orders(
        _state([ComboState(key[0], key[1], 5, {4: 10})], week=2),
        {key: _forecast_obj(key, 10.0, 2.0)},
        params,
        order_week=2,
    )
    assert shifted.orders[key] == math.ceil(target - (5 + 10 - 20))


def test_policy_negative_clipped_to_zero_and_ceil_rounding() -> None:
    key = ("s", "p")
    rich = propose_orders(
        _state([ComboState(key[0], key[1], 100, {})]),
        {key: _forecast_obj(key, 10.0)},
        PolicyParams("c2", "ma13", coverage_weeks=4.0, safety_factor=0.0),
        order_week=1,
    )
    assert rich.orders[key] == 0

    fractional = propose_orders(
        _state([ComboState(key[0], key[1], 0, {})]),
        {key: _forecast_obj(key, 2.5)},
        PolicyParams("c3", "ma13", coverage_weeks=1.0, safety_factor=0.0),
        order_week=1,
    )
    # target 2.5, projected 0 - 2*2.5 = -5, raw 7.5 -> ceil 8.
    assert fractional.orders[key] == 8

    exact = propose_orders(
        _state([ComboState(key[0], key[1], 0, {})]),
        {key: _forecast_obj(key, 10.0)},
        PolicyParams("c4", "ma13", coverage_weeks=4.0, safety_factor=0.0),
        order_week=1,
    )
    assert exact.orders[key] == 60


def test_policy_missing_forecast_raises() -> None:
    key_present = ("s", "p")
    key_missing = ("s", "q")
    state = _state(
        [
            ComboState(key_present[0], key_present[1], 0, {}),
            ComboState(key_missing[0], key_missing[1], 0, {}),
        ]
    )
    with pytest.raises(ValueError, match="missing forecast"):
        propose_orders(
            state,
            {key_present: _forecast_obj(key_present, 10.0)},
            PolicyParams("c5", "ma13", coverage_weeks=4.0, safety_factor=0.0),
            order_week=1,
        )


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------


def test_backtest_is_deterministic_and_json_serialisable() -> None:
    key = ("s", "p")
    window = BacktestWindow("w1", 20, "development")
    params = PolicyParams("c1", "naive_ma8", coverage_weeks=3.0, safety_factor=0.5)
    rows = _history_rows(20)

    first = backtest(
        params,
        [window],
        "base",
        SimulatorConfig(),
        history_rows=rows,
        combos=[key],
    )
    second = backtest(
        params,
        [window],
        "base",
        SimulatorConfig(),
        history_rows=rows,
        combos=[key],
    )

    assert first == second
    assert json.loads(json.dumps(first)) == first


def test_backtest_later_demand_change_keeps_first_order_unchanged(monkeypatch) -> None:
    key = ("s", "p")
    window = BacktestWindow("w1", 20, "development")
    params = PolicyParams("c1", "naive_ma8", coverage_weeks=3.0, safety_factor=0.0)
    rows = _history_rows(20)
    changed = [dict(row) for row in rows]
    for row in changed:
        if row["week_idx"] >= 23:
            row["sales_qty"] = 50

    def run(history: list[dict]) -> list[tuple[int, dict]]:
        recorded: list[tuple[int, dict]] = []
        original = backtest_module.propose_orders

        def spy(state, forecasts, policy_params, *, order_week):
            proposal = original(state, forecasts, policy_params, order_week=order_week)
            recorded.append((order_week, dict(proposal.orders)))
            return proposal

        monkeypatch.setattr(backtest_module, "propose_orders", spy)
        try:
            backtest(
                params,
                [window],
                "base",
                SimulatorConfig(),
                history_rows=history,
                combos=[key],
            )
        finally:
            monkeypatch.setattr(backtest_module, "propose_orders", original)
        return recorded

    baseline_orders = run(rows)
    altered_orders = run(changed)

    assert baseline_orders[0] == altered_orders[0]
    assert baseline_orders[0][0] == 1
    assert baseline_orders[0][1][key] == 30


def test_backtest_fill_rate_none_when_denominator_is_zero() -> None:
    key = ("s", "p")
    window = BacktestWindow("w1", 20, "development")
    params = PolicyParams("c1", "naive_ma8", coverage_weeks=4.0, safety_factor=0.0)
    rows = _history_rows(20, lookback_qty=0, window_qty=0)

    report = backtest(
        params,
        [window],
        "base",
        SimulatorConfig(),
        history_rows=rows,
        combos=[key],
    )
    result = report["windows"][0]

    assert result["fill_rate"] is None
    assert result["wape"] is None
    assert result["holding_cost"] == 0.0
    assert result["lost_cost"] == 0.0
    assert result["total_cost"] == 0.0
    assert result["orders_total"] == 0
    assert report["summary"]["mean_fill_rate"] is None


def test_backtest_cost_split_and_summary_aliases() -> None:
    key = ("s", "p")
    window = BacktestWindow("w1", 20, "development")
    params = PolicyParams("c1", "naive_ma8", coverage_weeks=4.0, safety_factor=0.0)
    rows = _history_rows(20, lookback_qty=0, window_qty=10, window_in_stock=False)

    report = backtest(
        params,
        [window],
        "base",
        SimulatorConfig(),
        history_rows=rows,
        combos=[key],
    )
    result = report["windows"][0]
    summary = report["summary"]

    assert result["holding_cost"] == 0.0
    assert result["lost_cost"] == 60.0
    assert result["total_cost"] == 60.0
    assert result["total_cost"] == round(result["holding_cost"] + result["lost_cost"], 4)
    assert result["total"] == result["total_cost"]
    assert result["holding"] == result["holding_cost"]
    assert result["lost"] == result["lost_cost"]
    assert result["currency"] == "EUR"
    assert result["lost_units"] == 60
    assert result["ending_units"] == 0
    assert result["scored_weeks"] == [3, 4, 5, 6, 7, 8]
    assert result["fill_rate"] == pytest.approx(0.0)
    assert result["wape"] == pytest.approx(1.0)
    assert result["mae"] == pytest.approx(10.0)
    assert result["demand_total"] == 60
    assert summary["mean_total_cost"] == 60.0
    assert summary["sum_total_cost"] == 60.0
    assert summary["sum"]["total_cost"] == 60.0
    assert summary["sum"]["holding_cost"] == 0.0
    assert summary["sum"]["lost_cost"] == 60.0
    assert summary["mean_fill_rate"] == pytest.approx(0.0)


def test_backtest_window_rejects_holdout_and_allows_validation_boundary() -> None:
    with pytest.raises(ValueError):
        BacktestWindow("h134", 134, "development")
    with pytest.raises(ValueError):
        BacktestWindow("h150", 150, "validation")
    with pytest.raises(ValueError):
        BacktestWindow("overlap", 130, "validation")

    window = BacktestWindow("v126", 126, "validation")
    assert window.start_week == 126


# ---------------------------------------------------------------------------
# load_history_rows header handling
# ---------------------------------------------------------------------------


def test_load_history_rows_accepts_extra_columns(tmp_path) -> None:
    path = tmp_path / "fact_weekly_sales.csv"
    path.write_text(
        "store_id,product_id,week_idx,sales_qty,in_stock,combo_id,data_origin\n"
        "s,p,5,10,true,cp,real:vn2\n"
        "s,p,3,7,false,cp,real:vn2\n",
        encoding="utf-8",
    )
    rows = load_history_rows(tmp_path)
    assert [
        (row.store_id, row.product_id, row.week_idx, row.sales_qty, row.in_stock) for row in rows
    ] == [
        ("s", "p", 3, 7, False),
        ("s", "p", 5, 10, True),
    ]


def test_load_history_rows_rejects_missing_required_column(tmp_path) -> None:
    path = tmp_path / "fact_weekly_sales.csv"
    path.write_text(
        "store_id,product_id,week_idx,sales_qty\ns,p,1,10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing"):
        load_history_rows(path)


def test_load_history_rows_rejects_sealed_paths(tmp_path) -> None:
    sealed_dir = tmp_path / "sealed"
    sealed_dir.mkdir()
    (sealed_dir / "fact_weekly_sales.csv").write_text(
        "store_id,product_id,week_idx,sales_qty,in_stock\ns,p,1,10,true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden"):
        load_history_rows(sealed_dir)

    replay_path = tmp_path / "official_replay" / "fact_weekly_sales.csv"
    with pytest.raises(ValueError, match="forbidden"):
        load_history_rows(replay_path)
