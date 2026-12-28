"""Offline review of the final V8 and independent acceptance artifacts."""

import csv
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/experiments/acceptance-20261228"


def read_json(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def test_v8_task_metrics():
    with (ROOT / "evaluation/results/agent-dev-v8.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    with (ROOT / "evaluation/results/agent-dev-v3.csv").open(encoding="utf-8") as source:
        old = list(csv.DictReader(source))
    assert len(rows) == 200
    summary = read_json("v8-summary.json")
    passed = []
    for label, count, tokens, p95 in (("a", 97, 608447, 6891), ("b", 96, 614562, 7469)):
        group = [r for r in rows if r["round"] == label]
        ref = [r for r in old if r["version"] == "V7.1" and r["round"] == label]
        ids = {r["task_id"] for r in group}
        assert len(group) == len(ids) == 100
        assert ids == {r["task_id"] for r in ref}
        success = {r["task_id"] for r in group if r["passed"] == "1"}
        passed.append(success)
        assert len(success) == count
        assert sum(int(r["reported_tokens"]) for r in group) == tokens
        assert sorted(int(r["latency_ms"]) for r in group)[94] == p95
        assert all(r["forbidden_attempts"] == r["degraded_violation"] == "0" for r in group)
        assert all((r["passed"] == "1") == (r["outcome"] == "complete_success") for r in group)
        metrics = summary[label]["groups"]["D"]
        assert metrics["complete_success"] == count
        assert metrics["planned"] == len(group)
        assert metrics["tokens"]["total"] == tokens
    assert len(passed[0] ^ passed[1]) == 7
    assert len(passed[0] & passed[1]) == 93
    assert sum(int(r["retry_count"]) for r in rows) == 1


def test_official_replay():
    report = read_json("official-result.json")
    benchmark = report["results"]["benchmark"]
    candidate = report["results"]["candidate"]
    assert report["benchmark_target_met"] and all(report["source_match"].values())
    assert benchmark["cost_eur"] == 4334.0
    assert candidate["cost_eur"] == 5271.6
    assert benchmark["lost_units"] - candidate["lost_units"] == 340
    for row in (benchmark, candidate):
        assert row["cost_eur"] == row["holding_eur"] + row["lost_eur"]
        assert row["parity"]["checked_fields"] == 599 * 8 * 9
        assert row["parity"]["mismatch_fields"] == 0
        assert Decimal(row["parity"]["project_cost"]["total"]) == Decimal(str(row["cost_eur"]))


def test_historical_holdout():
    report = read_json("holdout-result.json")
    for scenario in ("base", "oos_uplift"):
        data = report["scenarios"][scenario]
        candidates = data["candidates"]
        for candidate in candidates.values():
            windows = candidate["windows"]
            assert [w["start_week"] for w in windows] == [134, 142, 150]
            for key in ("total_cost", "fill_rate", "lost_units"):
                assert abs(candidate["mean"][key] - sum(w[key] for w in windows) / 3) < 1e-8
        frozen = candidates["ma13_cov3_sf0"]["mean"]
        seasonal = candidates["official_seasonal_cov4_sf0"]["mean"]
        assert frozen["total_cost"] < seasonal["total_cost"]
        assert seasonal["fill_rate"] - frozen["fill_rate"] > 0.02
        comparison = data["frozen_vs_comparators"]["official_seasonal_cov4_sf0"]
        delta = (frozen["fill_rate"] - seasonal["fill_rate"]) * 100
        assert abs(comparison["fill_rate_difference_percentage_points"] - delta) < 1e-8
