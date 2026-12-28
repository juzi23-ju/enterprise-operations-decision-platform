"""Deterministic VN2 demand forecasts (P3).

All methods only use revealed history rows (``week_idx <= as_of_week``). They
fit on in-stock weeks (``in_stock=True``); a combo with no usable in-stock week
at the decision point falls back to all of its revealed weeks, and a combo with
no revealed week forecasts ``0``.

Methods
-------
* ``naive_ma8`` - mean of the last 8 in-stock weeks.
* ``ma13`` - mean of the last 13 in-stock weeks.
* ``exp_smooth`` - exponential smoothing over the in-stock week series, seeded
  with its first value; ``alpha = parameters.get("alpha", 0.3)``.
* ``official_seasonal`` - mean of the last 13 in-stock weeks multiplied by a
  seasonal factor ``mean(as_of-51..as_of-49) / mean(as_of-64..as_of-52)`` on
  in-stock weeks; the factor is ``1`` when a window is missing or the
  denominator is 0 and is clipped to ``[0.5, 2.0]``.

``sigma`` is the population standard deviation of the last 13 in-stock weekly
sales (0 when fewer than 2 observations). Forecasts are pure functions of the
revealed rows and are labelled ``derived:observed_sales_proxy``.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

ComboKey = tuple[str, str]
NormalizedRow = tuple[str, str, int, int, bool]

ALLOWED_METHODS: tuple[str, ...] = (
    "naive_ma8",
    "ma13",
    "exp_smooth",
    "official_seasonal",
)
FORECAST_DATA_ORIGIN = "derived:observed_sales_proxy"
DEFAULT_ALPHA = 0.3
WINDOW_SHORT = 8
WINDOW_LONG = 13
SIGMA_WINDOW = 13
SEASONAL_NUM_LOW_OFFSET = 51
SEASONAL_NUM_HIGH_OFFSET = 49
SEASONAL_DEN_LOW_OFFSET = 64
SEASONAL_DEN_HIGH_OFFSET = 52
SEASONAL_FACTOR_MIN = 0.5
SEASONAL_FACTOR_MAX = 2.0


@dataclass(frozen=True)
class Forecast:
    combo_key: ComboKey
    as_of_week: int
    horizon: int
    weekly_forecast: float
    sigma: float
    method: str
    training_cutoff: int
    data_origin: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "combo_key": [self.combo_key[0], self.combo_key[1]],
            "store_id": self.combo_key[0],
            "product_id": self.combo_key[1],
            "as_of_week": self.as_of_week,
            "horizon": self.horizon,
            "weekly_forecast": self.weekly_forecast,
            "sigma": self.sigma,
            "method": self.method,
            "training_cutoff": self.training_cutoff,
            "data_origin": self.data_origin,
        }


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _row_value(row: Any, name: str) -> Any:
    if isinstance(row, Mapping):
        if name not in row:
            raise ValueError(f"history row missing field {name!r}")
        return row[name]
    if not hasattr(row, name):
        raise ValueError(f"history row missing field {name!r}")
    return getattr(row, name)


def _parse_in_stock(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise ValueError(f"in_stock must be a bool or 'true'/'false', got {value!r}")


def normalize_history_rows(
    history_rows: Iterable[Any],
    *,
    max_week: int | None = None,
) -> list[NormalizedRow]:
    """Validate history rows and optionally drop weeks strictly after ``max_week``.

    Rows may be :class:`operations.vn2_repository.HistoryRow` records, objects
    with the same attributes, or equivalent mappings. Duplicate
    ``(store_id, product_id, week_idx)`` keys among the kept rows are rejected.
    """

    if history_rows is None or isinstance(history_rows, (str, bytes, Mapping)):
        raise ValueError("history_rows must be an iterable of history row records")
    normalized: list[NormalizedRow] = []
    seen: set[tuple[str, str, int]] = set()
    for row in history_rows:
        store_id = _row_value(row, "store_id")
        product_id = _row_value(row, "product_id")
        if not isinstance(store_id, str) or not store_id:
            raise ValueError("store_id must be a non-empty string")
        if not isinstance(product_id, str) or not product_id:
            raise ValueError("product_id must be a non-empty string")
        week_idx = _require_int(_row_value(row, "week_idx"), "week_idx", minimum=1)
        sales_qty = _require_int(_row_value(row, "sales_qty"), "sales_qty", minimum=0)
        in_stock = _parse_in_stock(_row_value(row, "in_stock"))
        if max_week is not None and week_idx > max_week:
            continue
        key = (store_id, product_id, week_idx)
        if key in seen:
            raise ValueError(f"duplicate history row for {key!r}")
        seen.add(key)
        normalized.append((store_id, product_id, week_idx, sales_qty, in_stock))
    normalized.sort(key=lambda item: (item[0], item[1], item[2]))
    return normalized


def _prefix_sums(values: list[int]) -> list[int]:
    out = [0]
    for value in values:
        out.append(out[-1] + value)
    return out


class _ComboSeries:
    """Sorted weekly series for one combo with prefix statistics."""

    __slots__ = (
        "weeks",
        "all_qty",
        "in_weeks",
        "in_qty",
        "all_prefix",
        "all_prefix_sq",
        "in_prefix",
        "in_prefix_sq",
        "_levels",
    )

    def __init__(self, rows: list[NormalizedRow]) -> None:
        self.weeks = [row[2] for row in rows]
        self.all_qty = [row[3] for row in rows]
        in_rows = [row for row in rows if row[4]]
        self.in_weeks = [row[2] for row in in_rows]
        self.in_qty = [row[3] for row in in_rows]
        self.all_prefix = _prefix_sums(self.all_qty)
        self.all_prefix_sq = _prefix_sums([qty * qty for qty in self.all_qty])
        self.in_prefix = _prefix_sums(self.in_qty)
        self.in_prefix_sq = _prefix_sums([qty * qty for qty in self.in_qty])
        self._levels: dict[tuple[bool, float], list[float]] = {}

    def level_series(self, use_in_stock: bool, alpha: float) -> list[float]:
        cache_key = (use_in_stock, alpha)
        levels = self._levels.get(cache_key)
        if levels is None:
            source = self.in_qty if use_in_stock else self.all_qty
            levels = []
            level = 0.0
            for index, value in enumerate(source):
                if index == 0:
                    level = float(value)
                else:
                    level = alpha * float(value) + (1.0 - alpha) * level
                levels.append(level)
            self._levels[cache_key] = levels
        return levels


def build_series_index(
    normalized_rows: Iterable[NormalizedRow],
) -> dict[ComboKey, _ComboSeries]:
    """Group normalized rows into sorted per-combo series."""

    grouped: dict[ComboKey, list[NormalizedRow]] = {}
    for row in normalized_rows:
        grouped.setdefault((row[0], row[1]), []).append(row)
    index: dict[ComboKey, _ComboSeries] = {}
    for key in sorted(grouped):
        rows = sorted(grouped[key], key=lambda item: item[2])
        index[key] = _ComboSeries(rows)
    return index


def _mean_last(prefix: list[int], cut: int, window: int) -> float | None:
    low = max(0, cut - window)
    count = cut - low
    if count <= 0:
        return None
    return (prefix[cut] - prefix[low]) / count


def _sigma_last(prefix: list[int], prefix_sq: list[int], cut: int, window: int) -> float:
    low = max(0, cut - window)
    count = cut - low
    if count < 2:
        return 0.0
    total = prefix[cut] - prefix[low]
    total_sq = prefix_sq[cut] - prefix_sq[low]
    variance = (total_sq * count - total * total) / (count * count)
    if variance <= 0:
        return 0.0
    return math.sqrt(variance)


def _range_mean(
    weeks: list[int],
    prefix: list[int],
    low_week: int,
    high_week: int,
) -> float | None:
    low = bisect_left(weeks, low_week)
    high = bisect_right(weeks, high_week)
    count = high - low
    if count <= 0:
        return None
    return (prefix[high] - prefix[low]) / count


def _seasonal_factor(series: _ComboSeries, as_of_week: int) -> float:
    numerator = _range_mean(
        series.in_weeks,
        series.in_prefix,
        as_of_week - SEASONAL_NUM_LOW_OFFSET,
        as_of_week - SEASONAL_NUM_HIGH_OFFSET,
    )
    denominator = _range_mean(
        series.in_weeks,
        series.in_prefix,
        as_of_week - SEASONAL_DEN_LOW_OFFSET,
        as_of_week - SEASONAL_DEN_HIGH_OFFSET,
    )
    if numerator is None or denominator is None or denominator == 0:
        return 1.0
    factor = numerator / denominator
    if factor < SEASONAL_FACTOR_MIN:
        return SEASONAL_FACTOR_MIN
    if factor > SEASONAL_FACTOR_MAX:
        return SEASONAL_FACTOR_MAX
    return factor


def _forecast_combo(
    series: _ComboSeries,
    as_of_week: int,
    method: str,
    alpha: float,
) -> tuple[float, float]:
    in_cut = bisect_right(series.in_weeks, as_of_week)
    all_cut = bisect_right(series.weeks, as_of_week)
    use_in_stock = in_cut > 0
    if use_in_stock:
        prefix = series.in_prefix
        prefix_sq = series.in_prefix_sq
        cut = in_cut
    else:
        prefix = series.all_prefix
        prefix_sq = series.all_prefix_sq
        cut = all_cut
    if cut == 0:
        return 0.0, 0.0

    value: float | None
    if method == "naive_ma8":
        value = _mean_last(prefix, cut, WINDOW_SHORT)
    elif method == "ma13":
        value = _mean_last(prefix, cut, WINDOW_LONG)
    elif method == "exp_smooth":
        levels = series.level_series(use_in_stock, alpha)
        value = levels[cut - 1]
    elif method == "official_seasonal":
        base = _mean_last(prefix, cut, WINDOW_LONG)
        factor = _seasonal_factor(series, as_of_week)
        value = None if base is None else base * factor
    else:
        raise ValueError(f"unknown forecast method: {method!r}")
    forecast_value = 0.0 if value is None else float(value)
    sigma = _sigma_last(prefix, prefix_sq, cut, SIGMA_WINDOW)
    return forecast_value, sigma


def _resolve_parameters(parameters: Any) -> tuple[str, float]:
    if not isinstance(parameters, Mapping):
        raise ValueError("parameters must be a mapping")
    method = parameters.get("method")
    if method not in ALLOWED_METHODS:
        raise ValueError(f"unknown forecast method: {method!r}")
    if method != "exp_smooth":
        return method, DEFAULT_ALPHA
    alpha_raw = parameters.get("alpha", DEFAULT_ALPHA)
    if isinstance(alpha_raw, bool) or not isinstance(alpha_raw, (int, float)):
        raise ValueError("alpha must be a number in (0, 1]")
    alpha = float(alpha_raw)
    if not math.isfinite(alpha) or alpha <= 0 or alpha > 1:
        raise ValueError("alpha must be a number in (0, 1]")
    return method, alpha


def forecast_from_series(
    series_index: Mapping[ComboKey, _ComboSeries],
    as_of_week: int,
    horizon: int,
    parameters: Mapping[str, Any],
) -> dict[ComboKey, Forecast]:
    """Compute forecasts from a prebuilt series index (used by the backtest)."""

    as_of_value = _require_int(as_of_week, "as_of_week", minimum=0)
    horizon_value = _require_int(horizon, "horizon", minimum=1)
    method, alpha = _resolve_parameters(parameters)
    results: dict[ComboKey, Forecast] = {}
    for key in sorted(series_index):
        weekly_forecast, sigma = _forecast_combo(series_index[key], as_of_value, method, alpha)
        results[key] = Forecast(
            combo_key=key,
            as_of_week=as_of_value,
            horizon=horizon_value,
            weekly_forecast=weekly_forecast,
            sigma=sigma,
            method=method,
            training_cutoff=as_of_value,
            data_origin=FORECAST_DATA_ORIGIN,
        )
    return results


def forecast(
    history_rows: Iterable[Any],
    as_of_week: int,
    horizon: int,
    parameters: Mapping[str, Any],
) -> dict[ComboKey, Forecast]:
    """Forecast one weekly demand value and sigma per combo as of ``as_of_week``.

    Rows with ``week_idx > as_of_week`` are defensively dropped before fitting;
    the filtered set is asserted to contain no future row.
    """

    as_of_value = _require_int(as_of_week, "as_of_week", minimum=0)
    horizon_value = _require_int(horizon, "horizon", minimum=1)
    method, alpha = _resolve_parameters(parameters)
    all_rows = normalize_history_rows(history_rows)
    revealed = [row for row in all_rows if row[2] <= as_of_value]
    if any(row[2] > as_of_value for row in revealed):
        raise AssertionError("future history row leaked into forecast")
    series_index = build_series_index(revealed)
    empty_series = _ComboSeries([])
    for row in all_rows:
        key = (row[0], row[1])
        if key not in series_index:
            series_index[key] = empty_series
    return forecast_from_series(
        series_index,
        as_of_value,
        horizon_value,
        {"method": method, "alpha": alpha},
    )
