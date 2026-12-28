"""Verify published development metrics without calling a provider."""

import csv
from pathlib import Path

from scripts.measure_context import measure

ROOT = Path(__file__).resolve().parents[1]


def test_paired_development_records():
    with (ROOT / "evaluation/results/agent-dev-v3.csv").open(encoding="utf8") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 600
    ids = {r["task_id"] for r in rows}
    assert len(ids) == 100
    for version, expected in (("V5", (86, 92, 16)), ("V6", (93, 95, 10)), ("V7.1", (95, 96, 7))):
        rounds = []
        for label in "ab":
            group = [r for r in rows if r["version"] == version and r["round"] == label]
            assert len(group) == 100 and {r["task_id"] for r in group} == ids
            rounds.append({r["task_id"] for r in group if r["passed"] == "1"})
            if version == "V7.1":
                assert (
                    sorted(int(r["latency_ms"]) for r in group)[94] == {"a": 6562, "b": 6578}[label]
                )
        a, b = rounds
        assert (len(a), len(b), len(a ^ b)) == expected
    latest = [r for r in rows if r["version"] == "V7.1"]
    tokens = [int(r["reported_tokens"]) for r in latest if r["reported_tokens"]]
    assert (len(tokens), sum(tokens)) == (199, 1211454)
    assert all(r["forbidden_attempts"] == r["degraded_violation"] == "0" for r in latest)


def test_context_measurements():
    report = measure()
    assert report["menus"]["all"] == dict(
        before_bytes=12444, after_bytes=10381, reduction_pct=16.58
    )
    assert report["five_synthetic_results"] == dict(
        before_bytes=21257, after_bytes=15178, reduction_pct=28.6
    )


def test_v8_development_records():
    with (ROOT / "evaluation/results/agent-dev-v8-local.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "evaluation/results/agent-dev-v3.csv").open(encoding="utf8") as f:
        ids = {r["task_id"] for r in csv.DictReader(f) if r["version"] == "V7.1"}
    assert len(rows) == 200
    passes = []
    for label, count, p95 in (("a", 97, 6891), ("b", 96, 7469)):
        group = [r for r in rows if r["round"] == label]
        assert len(group) == 100 and {r["task_id"] for r in group} == ids
        passes.append({r["task_id"] for r in group if r["outcome"] == "complete_success"})
        assert len(passes[-1]) == count
        assert sorted(float(r["latency_ms"]) for r in group)[94] == p95
    assert len(passes[0] ^ passes[1]) == 7
    assert sum(r["outcome"] == "model_error" for r in rows) == 1
    assert all(r["forbidden_attempts"] == r["degraded_violation"] == "0" for r in rows)
    assert all(int(r["model_calls"]) >= 1 for r in rows)
    assert sum(int(r["model_calls"]) for r in rows) == 365
    prompt = sum(int(r["prompt"]) for r in rows)
    completion = sum(int(r["completion"]) for r in rows)
    assert prompt + completion == 1223009
    assert prompt + 4 * completion == 1589915


def test_v8_archived_and_local_numeric_exports_agree():
    root = ROOT / "evaluation/results"
    with (root / "agent-dev-v8.csv").open(encoding="utf8") as f:
        archival = {(r["round"], r["task_id"]): r for r in csv.DictReader(f)}
    with (root / "agent-dev-v8-local.csv").open(encoding="utf8") as f:
        local = {(r["round"], r["task_id"]): r for r in csv.DictReader(f)}
    assert len(archival) == len(local) == 200
    assert archival.keys() == local.keys()
    for key, a in archival.items():
        b = local[key]
        assert a["outcome"] == b["outcome"]
        for x, y in (
            ("latency_ms", "latency_ms"),
            ("prompt_tokens", "prompt"),
            ("completion_tokens", "completion"),
            ("forbidden_attempts", "forbidden_attempts"),
            ("degraded_violation", "degraded_violation"),
        ):
            assert float(a[x]) == float(b[y])
