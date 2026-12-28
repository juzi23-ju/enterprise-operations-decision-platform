"""Read-only VN2 business domain service for the P4A tools.

The service keeps tool schemas/transport in ``operations.tools`` separate from
business logic. Every method takes the trusted ``actor`` from ``Tools.execute``
and delegates data access to the P1 repository/guard and the P3 forecast,
policy and backtest modules; no formula is reimplemented here. Nothing is
written or executed: the replenishment plan is a deterministic preview only.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from decimal import Decimal
from pathlib import Path
from typing import Any

from operations.security import Problem
from operations.storage import dump
from operations.vn2_backtest import (
    HOLDOUT_FIRST_WEEK,
    PROTOCOL_WINDOW_WEEKS,
    BacktestWindow,
    _derive_initial_state_inputs,
    backtest,
)
from operations.vn2_forecast import forecast, normalize_history_rows
from operations.vn2_policy import PolicyParams, propose_orders
from operations.vn2_repository import default_repository
from operations.vn2_simulator import ComboState, SimState, SimulatorConfig, decimal_to_str

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES_PATH = ROOT / "evaluation" / "vn2-candidates.json"
SPLIT_PATH = ROOT / "evaluation" / "vn2-split.json"

MIN_WEEK = 1
MAX_AS_OF_WEEK = 133
LOOKBACK_WEEKS = 13
FORECAST_HORIZON = 1
SAMPLE_LIMIT = 20
PLAN_SCHEMA = "vn2-replenishment-plan-v1"
STATE_VERSION_RE = re.compile(r"derived-asof-(?:[1-9]|[1-9][0-9]|1[0-2][0-9]|13[0-3])")

REAL_ORIGIN = "real:vn2"
INVENTORY_ORIGIN = "derived:vn2_initial_state"
FORECAST_ORIGIN = "derived:observed_sales_proxy"
BACKTEST_ORIGIN = "derived:vn2_backtest"
PLAN_ORIGIN = "derived:vn2_replenishment_plan"

SALES_NOTE = "缺数不补零：rows 与 total 仅反映已揭晓历史中实际存在的记录。"
INVENTORY_NOTE = (
    "派生初态（非历史真实库存快照）：沿用 P3 规则，取窗前 13 周有货周销量均值 × 2 向上取整；"
    "无有货周回退全部窗前周均值，再无行则为 0。"
)
IN_TRANSIT_NOTE = (
    "派生在途（非历史真实在途快照）：P3 初态派生不生成在途分桶"
    "（_derive_initial_state_inputs 仅派生 on_hand/uplift），故 in_transit 恒为 0。"
)
FORECAST_CALIBER = (
    "仅使用 week_idx<=as_of 的已揭晓周；以 in_stock=True 周拟合，"
    "截止时点无有货周回退全部已揭晓周，再无已揭晓周则预测 0（冷启动）；"
    "缺周不补零；sigma 为最近 13 个有货周总体标准差（不足 2 个为 0）。"
)
FORECAST_NOTE = "确定性预测（derived:observed_sales_proxy），口径与 P3 forecast 逐项一致。"
BACKTEST_NOTE = (
    "derived 历史代理模拟；非官方回放；不借用官方竞赛 4334 EUR 基准（公开数字不是本项目成绩）；"
    "仅开发/验证许可窗，未触碰持出 134–157。"
)
PLAN_NOTE = (
    "仅生成方案预览与证据，不落库、不执行、不修改任何状态（writes=false, preview_only）；"
    "初态与预测均来自 P3 派生规则。"
)


def _money(value: Any) -> str:
    return decimal_to_str(Decimal(str(value)))


def _paginate(items: list[dict[str, Any]], limit: int, offset: int):
    total = len(items)
    page = items[offset : offset + limit]
    paging = {
        "total": total,
        "limit": limit,
        "offset": offset,
        "returned": len(page),
        "has_more": offset + len(page) < total,
    }
    return page, paging


def _require_scope_exists(store_id, product_id, combos) -> None:
    if store_id is not None and not any(store == store_id for store, _ in combos):
        raise Problem(404, "store_not_found")
    if product_id is not None and not any(product == product_id for _, product in combos):
        raise Problem(404, "product_not_found")


def strategy_alerts(delta):
    """Display-only risk indicators; absence never constitutes approval."""
    alerts = []
    if Decimal(delta["total_cost"]) > 0:
        alerts.append("cost_increase")
    if delta["fill_rate_pp"] is None:
        alerts.append("fill_unavailable")
    elif Decimal(str(delta["fill_rate_pp"])) < Decimal("-2"):
        alerts.append("service_drop")
    if delta["lost_units"] > 0:
        alerts.append("lost_units_increase")
    return alerts


class Vn2Domain:
    """P4A read-only business service. Construction never opens data files."""

    def __init__(self, repository=None, *, candidates_path=None, split_path=None):
        self._repository = repository
        self._candidates_path = (
            Path(candidates_path) if candidates_path is not None else CANDIDATES_PATH
        )
        self._split_path = Path(split_path) if split_path is not None else SPLIT_PATH
        self._registry: dict[str, Any] | None = None
        self._windows: dict[int, dict[str, str]] | None = None
        self._lock = threading.Lock()

    @property
    def repository(self):
        if self._repository is None:
            self._repository = default_repository()
        return self._repository

    # ------------------------------------------------------------------
    # Server-side registries (evaluation/*.json, never tool parameters)
    # ------------------------------------------------------------------

    @staticmethod
    def _load_json(path: Path, code: str) -> dict[str, Any]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raise Problem(503, code) from None
        if not isinstance(payload, dict):
            raise Problem(503, code)
        return payload

    def _candidate_registry(self) -> dict[str, Any]:
        if self._registry is None:
            with self._lock:
                if self._registry is None:
                    payload = self._load_json(
                        self._candidates_path, "candidate_registry_unavailable"
                    )
                    candidates: dict[str, dict[str, Any]] = {}
                    raw_candidates = payload.get("candidates")
                    if not isinstance(raw_candidates, list):
                        raise Problem(503, "candidate_registry_invalid")
                    for item in raw_candidates:
                        if not isinstance(item, dict):
                            continue
                        candidate_id = item.get("candidate_id")
                        if not isinstance(candidate_id, str) or not candidate_id:
                            continue
                        candidates[candidate_id] = {
                            "candidate_id": candidate_id,
                            "method": item.get("method"),
                            "coverage_weeks": item.get("coverage_weeks"),
                            "safety_factor": item.get("safety_factor"),
                            "is_official_baseline": bool(item.get("is_official_baseline")),
                        }
                    parameters = payload.get("forecast_parameters")
                    alpha = 0.3
                    if isinstance(parameters, dict) and "alpha" in parameters:
                        alpha = parameters["alpha"]
                    self._registry = {"candidates": candidates, "alpha": alpha}
        return self._registry

    def _candidate_and_params(self, candidate_id: str):
        registry = self._candidate_registry()
        candidate = registry["candidates"].get(candidate_id)
        if candidate is None:
            raise Problem(422, "unknown_candidate")
        try:
            params = PolicyParams(
                candidate_id=candidate["candidate_id"],
                method=candidate["method"],
                coverage_weeks=candidate["coverage_weeks"],
                safety_factor=candidate["safety_factor"],
            )
        except (TypeError, ValueError):
            raise Problem(503, "candidate_registry_invalid") from None
        return candidate, params, registry["alpha"]

    def _window_registry(self) -> dict[int, dict[str, str]]:
        if self._windows is None:
            with self._lock:
                if self._windows is None:
                    payload = self._load_json(self._split_path, "split_registry_unavailable")
                    replay = payload.get("replay")
                    windows: dict[int, dict[str, str]] = {}
                    if isinstance(replay, dict) and isinstance(replay.get("windows"), dict):
                        for split_name in ("development", "validation"):
                            entries = replay["windows"].get(split_name)
                            if not isinstance(entries, list):
                                continue
                            for item in entries:
                                if not isinstance(item, dict):
                                    continue
                                start = item.get("start_week")
                                window_id = item.get("window_id")
                                if (
                                    isinstance(start, int)
                                    and not isinstance(start, bool)
                                    and isinstance(window_id, str)
                                    and window_id
                                ):
                                    windows[start] = {"window_id": window_id, "split": split_name}
                    self._windows = windows
        return self._windows

    def _resolve_window(self, window_start: int) -> dict[str, str]:
        if window_start >= HOLDOUT_FIRST_WEEK:
            raise Problem(403, "holdout_window_forbidden")
        window = self._window_registry().get(window_start)
        if window is None:
            raise Problem(422, "window_not_allowed")
        return window

    @staticmethod
    def _parse_state_version(state_version: str) -> int:
        if not isinstance(state_version, str):
            raise Problem(422, "invalid_state_version")
        if STATE_VERSION_RE.fullmatch(state_version) is None:
            raise Problem(422, "invalid_state_version")
        week = int(state_version.rsplit("-", 1)[1])
        if not MIN_WEEK <= week <= MAX_AS_OF_WEEK:
            raise Problem(422, "invalid_state_version")
        return week

    def _derived_state(self, actor, week: int) -> dict[str, Any]:
        """Reuse the P3 pre-window 13-week initial-state derivation as of ``week``."""
        revealed_through = max(week - 1, MIN_WEEK)
        slice_ = self.repository.history(
            actor, None, None, MIN_WEEK, revealed_through, revealed_through
        )
        normalized = normalize_history_rows(slice_.rows)
        combos = tuple(sorted({(row[0], row[1]) for row in normalized}))
        row_map = {(row[0], row[1], row[2]): (row[3], row[4]) for row in normalized}
        on_hand, _uplift = _derive_initial_state_inputs(combos, row_map, week)
        return {
            "week": week,
            "revealed_through": revealed_through,
            "slice": slice_,
            "combos": combos,
            "on_hand": on_hand,
        }

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def query_sales_history(self, actor, request) -> dict[str, Any]:
        slice_ = self.repository.history(
            actor,
            request.store_id,
            request.product_id,
            request.week_from,
            request.week_to,
            request.as_of_week,
        )
        if (request.store_id is not None or request.product_id is not None) and not slice_.rows:
            full = self.repository.history(
                actor, None, None, MIN_WEEK, request.as_of_week, request.as_of_week
            )
            combos = sorted({(row.store_id, row.product_id) for row in full.rows})
            _require_scope_exists(request.store_id, request.product_id, combos)
        rows = sorted(slice_.rows, key=lambda row: (row.store_id, row.product_id, row.week_idx))
        items = [
            {
                "store_id": row.store_id,
                "product_id": row.product_id,
                "week_idx": row.week_idx,
                "sales_qty": row.sales_qty,
                "in_stock": row.in_stock,
            }
            for row in rows
        ]
        page, paging = _paginate(items, request.limit, request.offset)
        return {
            "rows": page,
            **paging,
            "data_origin": REAL_ORIGIN,
            "note": SALES_NOTE,
            "evidence": {
                "data_origin": REAL_ORIGIN,
                "as_of_week": request.as_of_week,
                "week_from": request.week_from,
                "week_to": request.week_to,
                "source": "repository",
                "week_index_base": getattr(slice_, "week_index_base", 1),
                "result_hash": getattr(slice_, "result_hash", None),
            },
        }

    def query_inventory_position(self, actor, request) -> dict[str, Any]:
        week = self._parse_state_version(request.state_version)
        state = self._derived_state(actor, week)
        _require_scope_exists(request.store_id, request.product_id, state["combos"])
        items = [
            {
                "store_id": store_id,
                "product_id": product_id,
                "on_hand": int(state["on_hand"][(store_id, product_id)]),
            }
            for store_id, product_id in state["combos"]
            if (request.store_id is None or store_id == request.store_id)
            and (request.product_id is None or product_id == request.product_id)
        ]
        page, paging = _paginate(items, request.limit, request.offset)
        return {
            "state_version": request.state_version,
            "rows": page,
            **paging,
            "data_origin": INVENTORY_ORIGIN,
            "note": INVENTORY_NOTE,
            "evidence": {
                "data_origin": INVENTORY_ORIGIN,
                "state_version": request.state_version,
                "as_of_week": week - 1,
                "source": "repository",
                "rule": (
                    "on_hand = ceil(mean(in-stock weekly sales over pre-window 13w) * 2); "
                    "fallback all lookback weeks; 0 when no rows"
                ),
                "lookback": f"{week - LOOKBACK_WEEKS}..{week - 1}",
                "in_transit": 0,
                "real_inventory_snapshot": False,
            },
        }

    def query_in_transit(self, actor, request) -> dict[str, Any]:
        week = self._parse_state_version(request.state_version)
        state = self._derived_state(actor, week)
        _require_scope_exists(request.store_id, request.product_id, state["combos"])
        items = [
            {
                "store_id": store_id,
                "product_id": product_id,
                "in_transit": 0,
                "in_transit_buckets": [],
            }
            for store_id, product_id in state["combos"]
            if (request.store_id is None or store_id == request.store_id)
            and (request.product_id is None or product_id == request.product_id)
        ]
        page, paging = _paginate(items, request.limit, request.offset)
        return {
            "state_version": request.state_version,
            "rows": page,
            **paging,
            "data_origin": INVENTORY_ORIGIN,
            "note": IN_TRANSIT_NOTE,
            "evidence": {
                "data_origin": INVENTORY_ORIGIN,
                "state_version": request.state_version,
                "as_of_week": week - 1,
                "source": "repository",
                "rule": "P3 initial-state derivation has no in-transit buckets; value is 0",
                "lookback": f"{week - LOOKBACK_WEEKS}..{week - 1}",
                "in_transit_derived_by_p3": False,
                "real_inventory_snapshot": False,
            },
        }

    def forecast_demand(self, actor, request) -> dict[str, Any]:
        candidate, _params, alpha = self._candidate_and_params(request.candidate_id)
        slice_ = self.repository.history(
            actor, None, None, MIN_WEEK, request.as_of_week, request.as_of_week
        )
        normalized = normalize_history_rows(slice_.rows)
        combos = tuple(sorted({(row[0], row[1]) for row in normalized}))
        _require_scope_exists(request.store_id, request.product_id, combos)
        results = forecast(
            slice_.rows,
            request.as_of_week,
            request.horizon,
            {"method": candidate["method"], "alpha": alpha},
        )
        items = []
        for key in sorted(results):
            if request.store_id is not None and key[0] != request.store_id:
                continue
            if request.product_id is not None and key[1] != request.product_id:
                continue
            item = results[key]
            items.append(
                {
                    "store_id": key[0],
                    "product_id": key[1],
                    "weekly_demand": float(item.weekly_forecast),
                    "sigma": float(item.sigma),
                    "method": item.method,
                    "data_origin": item.data_origin,
                }
            )
        page, paging = _paginate(items, request.limit, request.offset)
        return {
            "as_of_week": request.as_of_week,
            "horizon": request.horizon,
            "candidate_id": request.candidate_id,
            "strategy_version": request.candidate_id,
            "method": candidate["method"],
            "rows": page,
            **paging,
            "data_origin": FORECAST_ORIGIN,
            "caliber": FORECAST_CALIBER,
            "note": FORECAST_NOTE,
            "evidence": {
                "data_origin": FORECAST_ORIGIN,
                "as_of_week": request.as_of_week,
                "source": "forecast",
                "candidate_id": request.candidate_id,
                "strategy_version": request.candidate_id,
                "method": candidate["method"],
                "horizon": request.horizon,
                "training_cutoff": request.as_of_week,
                "source_weeks_max": request.as_of_week,
                "oos_handling": (
                    "fit on in_stock=True weeks; fallback to all revealed weeks; "
                    "0 when no revealed week"
                ),
            },
        }

    def strategy_options(self) -> dict[str, Any]:
        """Only public registry metadata, never evaluation data or holdout windows."""
        return {
            "candidates": list(self._candidate_registry()["candidates"].values()),
            "windows": [
                {"window_start": start, **info}
                for start, info in sorted(self._window_registry().items())
                if start + PROTOCOL_WINDOW_WEEKS - 1 < HOLDOUT_FIRST_WEEK
            ],
        }

    def compare_policy_candidates(self, actor, baseline_id, candidate_id, window_start):
        # Validate registry and permitted window before reading any business records.
        if baseline_id == candidate_id:
            raise Problem(422, "same_candidate")
        baseline, baseline_params, _ = self._candidate_and_params(baseline_id)
        candidate, candidate_params, _ = self._candidate_and_params(candidate_id)
        window, slice_, combos = self._policy_snapshot(actor, window_start)
        before = self._evaluate_snapshot(baseline, baseline_params, window, slice_, combos)
        after = self._evaluate_snapshot(candidate, candidate_params, window, slice_, combos)
        for key in ("currency", "scored_weeks", "initial_on_hand_total", "demand_total"):
            if before[key] != after[key]:
                raise Problem(503, "comparison_scope_mismatch")

        fill_pp = (
            float(
                Decimal(before["lost_units"] - after["lost_units"])
                * 100
                / Decimal(before["demand_total"])
            )
            if before["fill_rate"] is not None
            and after["fill_rate"] is not None
            and before["demand_total"] > 0
            else None
        )
        delta = {
            **{
                key: _money(Decimal(after[key]) - Decimal(before[key]))
                for key in ("total_cost", "holding_cost", "lost_cost")
            },
            **{
                key: after[key] - before[key]
                for key in ("lost_units", "ending_units", "orders_total")
            },
            "fill_rate_pp": fill_pp,
        }
        return {
            "window_id": window.window_id,
            "window_start": window.start_week,
            "split": window.split,
            "source_hash": slice_.result_hash,
            "source_data_origin": slice_.data_origin,
            "data_origin": BACKTEST_ORIGIN,
            "note": BACKTEST_NOTE,
            "baseline": before,
            "candidate": after,
            "delta": delta,
            "alerts": strategy_alerts(delta),
            "writes": False,
        }

    def _policy_snapshot(self, actor, window_start):
        window_info = self._resolve_window(window_start)
        end_week = window_start + PROTOCOL_WINDOW_WEEKS - 1
        if end_week >= HOLDOUT_FIRST_WEEK:
            raise Problem(403, "holdout_window_forbidden")
        slice_ = self.repository.history(actor, None, None, MIN_WEEK, end_week, end_week)
        normalized = normalize_history_rows(slice_.rows)
        combos = tuple(sorted({(row[0], row[1]) for row in normalized}))
        return (
            BacktestWindow(window_info["window_id"], window_start, window_info["split"]),
            slice_,
            combos,
        )

    def evaluate_policy_candidate(self, actor, request) -> dict[str, Any]:
        candidate, params, _alpha = self._candidate_and_params(request.candidate_id)
        window, slice_, combos = self._policy_snapshot(actor, request.window_start)
        return self._evaluate_snapshot(candidate, params, window, slice_, combos)

    def _evaluate_snapshot(self, candidate, params, window, slice_, combos):
        end_week = window.start_week + PROTOCOL_WINDOW_WEEKS - 1
        report = backtest(
            params,
            [window],
            "base",
            SimulatorConfig(),
            history_rows=slice_.rows,
            combos=combos,
        )
        result = report["windows"][0]
        return {
            "candidate_id": candidate["candidate_id"],
            "strategy_version": candidate["candidate_id"],
            "window_id": window.window_id,
            "window_start": window.start_week,
            "split": window.split,
            "scenario": report["scenario"],
            "cost": {
                "holding": _money(result["holding_cost"]),
                "lost": _money(result["lost_cost"]),
                "total": _money(result["total_cost"]),
            },
            "holding_cost": _money(result["holding_cost"]),
            "lost_cost": _money(result["lost_cost"]),
            "total_cost": _money(result["total_cost"]),
            "currency": result["currency"],
            "fill_rate": result["fill_rate"],
            "lost_units": int(result["lost_units"]),
            "ending_units": int(result["ending_units"]),
            "scored_weeks": list(result["scored_weeks"]),
            "wape": result["wape"],
            "mae": result["mae"],
            "orders_total": int(result["orders_total"]),
            "initial_on_hand_total": int(result["initial_on_hand_total"]),
            "demand_total": int(result["demand_total"]),
            "data_origin": BACKTEST_ORIGIN,
            "note": BACKTEST_NOTE,
            "evidence": {
                "data_origin": BACKTEST_ORIGIN,
                "as_of_week": end_week,
                "window_start": window.start_week,
                "window_id": window.window_id,
                "split": window.split,
                "source": "backtest",
                "candidate_id": candidate["candidate_id"],
                "strategy_version": candidate["candidate_id"],
                "method": candidate["method"],
                "coverage_weeks": candidate["coverage_weeks"],
                "safety_factor": candidate["safety_factor"],
                "scenario": report["scenario"],
                "demand_data_origin": "derived:observed_sales_proxy",
                "initial_state_data_origin": "derived:pre_window_13w_on_hand",
                "currency": result["currency"],
                "official_replay": False,
                "official_benchmark_4334_used": False,
            },
        }

    def prepare_replenishment_plan(self, actor, request) -> dict[str, Any]:
        candidate, params, alpha = self._candidate_and_params(request.candidate_id)
        week = self._parse_state_version(request.state_version)
        state = self._derived_state(actor, week)
        combos = state["combos"]
        _require_scope_exists(request.store_id, request.product_id, combos)
        as_of_week = week - 1
        forecasts = forecast(
            state["slice"].rows,
            as_of_week,
            FORECAST_HORIZON,
            {"method": candidate["method"], "alpha": alpha},
        )
        sim_state = SimState(
            week=1,
            combos=tuple(
                ComboState(
                    store_id,
                    product_id,
                    int(state["on_hand"][(store_id, product_id)]),
                    {},
                )
                for store_id, product_id in combos
            ),
            version=0,
        )
        proposal = propose_orders(sim_state, forecasts, params, order_week=1)
        entries: list[dict[str, Any]] = []
        for store_id, product_id in combos:
            if request.store_id is not None and store_id != request.store_id:
                continue
            if request.product_id is not None and product_id != request.product_id:
                continue
            key = (store_id, product_id)
            item = forecasts.get(key)
            if item is None:
                raise Problem(503, "forecast_missing_for_combo")
            entries.append(
                {
                    "store_id": store_id,
                    "product_id": product_id,
                    "on_hand": int(state["on_hand"][key]),
                    "weekly_demand": float(item.weekly_forecast),
                    "sigma": float(item.sigma),
                    "order_qty": int(proposal.orders[key]),
                }
            )
        canonical = {
            "schema": PLAN_SCHEMA,
            "state_version": request.state_version,
            "candidate_id": request.candidate_id,
            "as_of_week": as_of_week,
            "method": candidate["method"],
            "coverage_weeks": candidate["coverage_weeks"],
            "safety_factor": candidate["safety_factor"],
            "entries": entries,
        }
        plan_digest = hashlib.sha256(dump(canonical).encode("utf-8")).hexdigest()
        total_units = sum(entry["order_qty"] for entry in entries)
        nonzero = sum(1 for entry in entries if entry["order_qty"] > 0)
        sample = entries[:SAMPLE_LIMIT]
        return {
            "status": "preview_only",
            "writes": False,
            "state_version": request.state_version,
            "candidate_id": request.candidate_id,
            "strategy_version": request.candidate_id,
            "as_of_week": as_of_week,
            "plan_digest": plan_digest,
            "summary": {
                "total_units": total_units,
                "combo_count": len(entries),
                "nonzero_order_count": nonzero,
                "sample_size": len(sample),
            },
            "sample": sample,
            "data_origin": PLAN_ORIGIN,
            "note": PLAN_NOTE,
            "evidence": {
                "data_origin": PLAN_ORIGIN,
                "state_version": request.state_version,
                "as_of_week": as_of_week,
                "source": "forecast+policy",
                "candidate_id": request.candidate_id,
                "strategy_version": request.candidate_id,
                "method": candidate["method"],
                "coverage_weeks": candidate["coverage_weeks"],
                "safety_factor": candidate["safety_factor"],
                "forecast_data_origin": FORECAST_ORIGIN,
                "initial_state_data_origin": INVENTORY_ORIGIN,
                "plan_digest": plan_digest,
                "writes": False,
            },
        }
