"""Run the frozen P3 VN2 baseline grid and write docs/vn2-baselines.json.

Inputs are the pre-registered ``evaluation/vn2-split.json`` and
``evaluation/vn2-candidates.json`` plus the local (git-ignored) history snapshot
under ``data/vn2``. All 60 candidates run on the development/validation windows
in the primary ``base`` scenario; the frozen candidate and the official baseline
also run in the ``oos_uplift`` sensitivity scenario. Holdout weeks 134-157 are
never read or evaluated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from operations.vn2_backtest import (  # noqa: E402
    BacktestWindow,
    backtest,
    load_combos,
    load_history_rows,
)
from operations.vn2_policy import PolicyParams  # noqa: E402
from operations.vn2_simulator import SimulatorConfig  # noqa: E402

DEFAULT_SPLIT = Path(_REPO_ROOT) / "evaluation" / "vn2-split.json"
DEFAULT_CANDIDATES = Path(_REPO_ROOT) / "evaluation" / "vn2-candidates.json"
DEFAULT_DATA_DIR = Path(_REPO_ROOT) / "data" / "vn2"
DEFAULT_OUTPUT = Path(_REPO_ROOT) / "docs" / "vn2-baselines.json"
SCHEMA_VERSION = "vn2-baselines-v1"
PRIMARY_SCENARIO = "base"
SENSITIVITY_SCENARIO = "oos_uplift"
SERVICE_TOLERANCE = 0.02


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_windows(split_data: dict[str, Any]) -> list[BacktestWindow]:
    splits = split_data.get("splits", {})
    holdout = splits.get("holdout", {})
    if holdout.get("run", False):
        raise ValueError("holdout split is marked runnable; refusing to run P3 baselines")
    replay = split_data["replay"]
    if replay.get("holdout_windows", {}).get("run", False):
        raise ValueError("holdout windows are marked runnable; refusing to run P3 baselines")
    windows: list[BacktestWindow] = []
    for split_name in ("development", "validation"):
        entries = replay["windows"][split_name]
        for entry in entries:
            window_split = entry.get("split", split_name)
            if window_split != split_name:
                raise ValueError(f"window split mismatch: {entry!r}")
            windows.append(
                BacktestWindow(
                    window_id=entry["window_id"],
                    start_week=int(entry["start_week"]),
                    split=window_split,
                )
            )
    return windows


def _candidate_params(entry: dict[str, Any]) -> PolicyParams:
    return PolicyParams(
        candidate_id=entry["candidate_id"],
        method=entry["method"],
        coverage_weeks=float(entry["coverage_weeks"]),
        safety_factor=float(entry["safety_factor"]),
    )


def _summary_for_windows(windows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(windows)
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
    total_cost_sum = round(sum(float(item["total_cost"]) for item in windows), 4)
    holding_sum = round(sum(float(item["holding_cost"]) for item in windows), 4)
    lost_sum = round(sum(float(item["lost_cost"]) for item in windows), 4)
    sums = {
        "total_cost": total_cost_sum,
        "holding_cost": holding_sum,
        "lost_cost": lost_sum,
        "total": total_cost_sum,
        "holding": holding_sum,
        "lost": lost_sum,
    }
    fills = [float(item["fill_rate"]) for item in windows if item["fill_rate"] is not None]
    mean_fill_rate = None if not fills else sum(fills) / len(fills)
    return {
        "window_count": count,
        "mean_total_cost": round(total_cost_sum / count, 4),
        "sum_total_cost": total_cost_sum,
        "sum": sums,
        "mean_fill_rate": mean_fill_rate,
    }


def _summary_by_split(windows: list[dict[str, Any]]) -> dict[str, Any]:
    development = [item for item in windows if item["split"] == "development"]
    validation = [item for item in windows if item["split"] == "validation"]
    return {
        "development": _summary_for_windows(development),
        "validation": _summary_for_windows(validation),
        "all": _summary_for_windows(windows),
    }


def _paired_windows(
    windows: list[dict[str, Any]],
    official_windows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    official_by_id = {item["window_id"]: item for item in official_windows}
    per_window: list[dict[str, Any]] = []
    for item in windows:
        reference = official_by_id.get(item["window_id"])
        if reference is None:
            raise ValueError(f"official baseline missing window {item['window_id']!r}")
        fill_diff = None
        if item["fill_rate"] is not None and reference["fill_rate"] is not None:
            fill_diff = float(item["fill_rate"]) - float(reference["fill_rate"])
        per_window.append(
            {
                "window_id": item["window_id"],
                "split": item["split"],
                "total_cost_diff": round(
                    float(item["total_cost"]) - float(reference["total_cost"]), 4
                ),
                "holding_cost_diff": round(
                    float(item["holding_cost"]) - float(reference["holding_cost"]), 4
                ),
                "lost_cost_diff": round(
                    float(item["lost_cost"]) - float(reference["lost_cost"]), 4
                ),
                "fill_rate_diff": fill_diff,
            }
        )
    return per_window


def _paired_block(
    per_window: list[dict[str, Any]],
    split: str | None = None,
) -> dict[str, Any]:
    selected = [item for item in per_window if split is None or item["split"] == split]
    total_diffs = [float(item["total_cost_diff"]) for item in selected]
    fill_diffs = [
        float(item["fill_rate_diff"]) for item in selected if item["fill_rate_diff"] is not None
    ]
    return {
        "per_window": selected,
        "mean_total_cost_diff": (
            round(sum(total_diffs) / len(total_diffs), 4) if total_diffs else None
        ),
        "mean_fill_rate_diff": (sum(fill_diffs) / len(fill_diffs) if fill_diffs else None),
        "cost_better_windows": sum(1 for diff in total_diffs if diff < 0),
        "cost_equal_windows": sum(1 for diff in total_diffs if diff == 0),
        "cost_worse_windows": sum(1 for diff in total_diffs if diff > 0),
    }


def _selection(
    reports: dict[str, dict[str, Any]],
    candidate_entries: list[dict[str, Any]],
    official_id: str,
) -> dict[str, Any]:
    candidate_map = {entry["candidate_id"]: entry for entry in candidate_entries}
    official_windows = reports[official_id]["windows"]
    official_validation = [item for item in official_windows if item["split"] == "validation"]
    official_summary = _summary_for_windows(official_validation)
    official_cost = official_summary["mean_total_cost"]
    official_fill = official_summary["mean_fill_rate"]
    threshold = None if official_fill is None else official_fill - SERVICE_TOLERANCE
    ranked: list[tuple[float, str, float | None]] = []
    eligible: list[tuple[float, str, float | None]] = []
    for candidate_id in sorted(reports):
        validation = [
            item for item in reports[candidate_id]["windows"] if item["split"] == "validation"
        ]
        summary = _summary_for_windows(validation)
        cost = summary["mean_total_cost"]
        fill = summary["mean_fill_rate"]
        if cost is None:
            continue
        ranked.append((float(cost), candidate_id, fill))
        if threshold is not None and fill is not None and float(fill) >= threshold - 1e-12:
            eligible.append((float(cost), candidate_id, fill))
    if eligible:
        eligible.sort(key=lambda item: (item[0], item[1]))
        chosen_cost, chosen_id, chosen_fill = eligible[0]
        service_satisfied = True
        status = "selected"
    else:
        ranked.sort(key=lambda item: (item[0], item[1]))
        chosen_cost, chosen_id, chosen_fill = ranked[0]
        service_satisfied = False
        status = "service_constraint_unmet_fallback"
    chosen_entry = candidate_map[chosen_id]
    return {
        "rule": (
            "lowest validation mean_total_cost among candidates with validation "
            "mean_fill_rate >= official_seasonal_cov4_sf0 validation "
            "mean_fill_rate - 0.02; if none satisfies, pick the lowest validation "
            "mean_total_cost and flag the service constraint as unmet"
        ),
        "selection_split": "validation",
        "scenario": PRIMARY_SCENARIO,
        "holdout_used": False,
        "official_baseline_id": official_id,
        "official_validation_mean_total_cost": official_cost,
        "official_validation_mean_fill_rate": official_fill,
        "service_tolerance": SERVICE_TOLERANCE,
        "fill_rate_floor": threshold,
        "eligible_candidate_count": len(eligible),
        "frozen_candidate_id": chosen_id,
        "frozen_candidate": {
            "candidate_id": chosen_id,
            "method": chosen_entry["method"],
            "coverage_weeks": chosen_entry["coverage_weeks"],
            "safety_factor": chosen_entry["safety_factor"],
            "is_official_baseline": chosen_entry["is_official_baseline"],
        },
        "frozen_validation_mean_total_cost": chosen_cost,
        "frozen_validation_mean_fill_rate": chosen_fill,
        "service_constraint_satisfied": service_satisfied,
        "status": status,
        "note": (
            "Frozen choice from the validation split in the base scenario only; "
            "holdout weeks 134-157 were not used."
        ),
    }


def _run_grid(
    candidate_entries: list[dict[str, Any]],
    windows: list[BacktestWindow],
    config: SimulatorConfig,
    history_rows: list[Any],
    combos: tuple[tuple[str, str], ...],
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    reports: dict[str, dict[str, Any]] = {}
    timings: dict[str, float] = {}
    for entry in candidate_entries:
        params = _candidate_params(entry)
        started = time.perf_counter()
        report = backtest(
            params,
            windows,
            PRIMARY_SCENARIO,
            config,
            history_rows=history_rows,
            combos=combos,
        )
        timings[params.candidate_id] = round(time.perf_counter() - started, 4)
        reports[params.candidate_id] = report
    return reports, timings


def _sensitivity(
    candidate_map: dict[str, dict[str, Any]],
    frozen_id: str,
    official_id: str,
    windows: list[BacktestWindow],
    config: SimulatorConfig,
    history_rows: list[Any],
    combos: tuple[tuple[str, str], ...],
) -> dict[str, Any]:
    roles = (("frozen_candidate", frozen_id), ("official_baseline", official_id))
    blocks: dict[str, Any] = {}
    reports: dict[str, dict[str, Any]] = {}
    for role, candidate_id in roles:
        entry = candidate_map[candidate_id]
        params = _candidate_params(entry)
        report = backtest(
            params,
            windows,
            SENSITIVITY_SCENARIO,
            config,
            history_rows=history_rows,
            combos=combos,
        )
        reports[role] = report
        blocks[role] = {
            "candidate_id": candidate_id,
            "method": entry["method"],
            "coverage_weeks": entry["coverage_weeks"],
            "safety_factor": entry["safety_factor"],
            "windows": report["windows"],
            "summary": _summary_by_split(report["windows"]),
        }
    per_window = _paired_windows(
        reports["frozen_candidate"]["windows"],
        reports["official_baseline"]["windows"],
    )
    return {
        "scenario": SENSITIVITY_SCENARIO,
        "purpose": "sensitivity report only; not used for selection",
        "frozen_candidate": blocks["frozen_candidate"],
        "official_baseline": blocks["official_baseline"],
        "paired_diff_frozen_minus_official": {
            "per_window": per_window,
            "development": _paired_block(per_window, "development"),
            "validation": _paired_block(per_window, "validation"),
        },
    }


def _negative_notes(
    selection: dict[str, Any],
    candidate_entries: list[dict[str, Any]],
    sensitivity: dict[str, Any],
    official_id: str,
    frozen_id: str,
) -> list[str]:
    notes = [
        (
            "All results are deterministic historical-proxy simulations (derived), "
            "not real company costs or certified latent demand."
        ),
        (
            "Official public competition figures (4334 EUR official replay target "
            "and 3900 EUR post-hoc 3.5-week-coverage example) are not reused as "
            "this project's results."
        ),
        (
            "Fill rate uses the scored-week (relative weeks 3-8) caliber; the P2 "
            "simulator fixtures report an all-8-week fill rate, so the two are "
            "not directly comparable."
        ),
    ]
    if not selection["service_constraint_satisfied"]:
        notes.append(
            "No candidate satisfied the validation fill-rate floor "
            "(official baseline validation mean_fill_rate - 0.02); the lowest "
            "validation cost candidate was frozen with the service constraint "
            "flagged as unmet."
        )
    frozen_cost = selection["frozen_validation_mean_total_cost"]
    official_cost = selection["official_validation_mean_total_cost"]
    frozen_fill = selection["frozen_validation_mean_fill_rate"]
    official_fill = selection["official_validation_mean_fill_rate"]
    if (
        frozen_cost is not None
        and official_cost is not None
        and float(frozen_cost) >= float(official_cost)
    ):
        notes.append(
            "The frozen candidate did not reduce validation mean_total_cost "
            "versus official_seasonal_cov4_sf0 (negative result retained)."
        )
    if (
        frozen_fill is not None
        and official_fill is not None
        and float(frozen_fill) < float(official_fill)
    ):
        notes.append(
            "The frozen candidate's validation mean_fill_rate is below the "
            "official baseline (service/cost trade-off reported)."
        )
    cheaper: list[str] = []
    for entry in candidate_entries:
        if entry["candidate_id"] == official_id:
            continue
        cost = entry["summary"]["validation"]["mean_total_cost"]
        if cost is not None and official_cost is not None and float(cost) < float(official_cost):
            cheaper.append(entry["candidate_id"])
    if cheaper:
        notes.append(
            f"{len(cheaper)} candidate(s) achieved a lower validation "
            "mean_total_cost than official_seasonal_cov4_sf0; service floors "
            "and paired differences are reported per candidate."
        )
    else:
        notes.append(
            "No candidate in the 60-candidate grid achieved a lower validation "
            "mean_total_cost than official_seasonal_cov4_sf0."
        )
    sens_validation = sensitivity["paired_diff_frozen_minus_official"]["validation"]
    sens_cost_diff = sens_validation["mean_total_cost_diff"]
    if sens_cost_diff is not None:
        direction = "higher" if sens_cost_diff > 0 else "lower"
        notes.append(
            f"Under the oos_uplift sensitivity scenario the frozen candidate's "
            f"validation mean_total_cost is {direction} than the official "
            f"baseline by {abs(sens_cost_diff)} EUR (sensitivity only)."
        )
    notes.append(f"Frozen candidate id: {frozen_id}; official baseline id: {official_id}.")
    return notes


def run(
    split_path: Path,
    candidates_path: Path,
    data_dir: Path,
    output_path: Path,
) -> dict[str, Any]:
    total_started = time.perf_counter()
    split_data = _load_json(split_path)
    candidates_data = _load_json(candidates_path)
    windows = _build_windows(split_data)
    candidate_entries_raw = candidates_data["candidates"]
    if candidates_data.get("candidate_count") != len(candidate_entries_raw):
        raise ValueError("candidate_count does not match candidates list length")
    candidate_ids = [entry["candidate_id"] for entry in candidate_entries_raw]
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("duplicate candidate_id in candidates file")
    official_id = candidates_data.get("official_baseline_id")
    flagged = [
        entry["candidate_id"]
        for entry in candidate_entries_raw
        if entry.get("is_official_baseline")
    ]
    if flagged != [official_id]:
        raise ValueError(f"exactly one candidate must be flagged as official baseline: {flagged!r}")
    candidate_map = {entry["candidate_id"]: entry for entry in candidate_entries_raw}

    history_rows = load_history_rows(data_dir)
    combos = load_combos(data_dir, history_rows=history_rows)
    config = SimulatorConfig()

    grid_started = time.perf_counter()
    reports, timings = _run_grid(candidate_entries_raw, windows, config, history_rows, combos)
    grid_elapsed = time.perf_counter() - grid_started

    official_windows = reports[official_id]["windows"]
    candidate_entries: list[dict[str, Any]] = []
    for entry in candidate_entries_raw:
        candidate_id = entry["candidate_id"]
        report = reports[candidate_id]
        per_window_diff = _paired_windows(report["windows"], official_windows)
        candidate_entries.append(
            {
                "candidate_id": candidate_id,
                "method": entry["method"],
                "coverage_weeks": entry["coverage_weeks"],
                "safety_factor": entry["safety_factor"],
                "is_official_baseline": bool(entry.get("is_official_baseline")),
                "scenario": PRIMARY_SCENARIO,
                "windows": report["windows"],
                "summary": _summary_by_split(report["windows"]),
                "paired_diff_vs_official_baseline": {
                    "official_baseline_id": official_id,
                    "development": _paired_block(per_window_diff, "development"),
                    "validation": _paired_block(per_window_diff, "validation"),
                },
            }
        )

    selection = _selection(reports, candidate_entries_raw, official_id)
    frozen_id = selection["frozen_candidate_id"]

    sensitivity_started = time.perf_counter()
    sensitivity = _sensitivity(
        candidate_map,
        frozen_id,
        official_id,
        windows,
        config,
        history_rows,
        combos,
    )
    sensitivity_elapsed = time.perf_counter() - sensitivity_started

    total_elapsed = time.perf_counter() - total_started
    fact_path = data_dir / "fact_weekly_sales.csv" if data_dir.is_dir() else data_dir
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "generated_by": "scripts/run_vn2_baselines.py",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": split_data,
        "inputs": {
            "split_path": "evaluation/vn2-split.json",
            "split_sha256": _sha256_file(split_path),
            "candidates_path": "evaluation/vn2-candidates.json",
            "candidates_sha256": _sha256_file(candidates_path),
            "history_fact_sha256": _sha256_file(fact_path),
            "history_rows": len(history_rows),
            "combos": len(combos),
            "history_data_origin": "real:vn2",
            "candidate_grid": candidates_data.get("grid"),
            "forecast_parameters": candidates_data.get("forecast_parameters"),
            "official_baseline_id": official_id,
            "candidate_count": len(candidate_entries),
        },
        "candidates": candidate_entries,
        "selection": selection,
        "sensitivity_oos_uplift": sensitivity,
        "timing_seconds": {
            "total": round(total_elapsed, 3),
            "baseline_grid": round(grid_elapsed, 3),
            "sensitivity": round(sensitivity_elapsed, 3),
            "per_candidate": timings,
        },
        "negative_results": {
            "notes": _negative_notes(
                selection,
                candidate_entries,
                sensitivity,
                official_id,
                frozen_id,
            )
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the frozen P3 VN2 baseline grid and write the report JSON."
    )
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        payload = run(args.split, args.candidates, args.data_dir, args.output)
    except (OSError, ValueError, KeyError) as exc:
        print(
            json.dumps(
                {
                    "status": "FAILED",
                    "error": f"{type(exc).__name__}: {exc}",
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1
    summary = {
        "status": payload["status"],
        "output": str(args.output),
        "candidate_count": payload["inputs"]["candidate_count"],
        "frozen_candidate_id": payload["selection"]["frozen_candidate_id"],
        "selection_status": payload["selection"]["status"],
        "elapsed_seconds": payload["timing_seconds"]["total"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
