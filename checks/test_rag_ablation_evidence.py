"""Verify both archived RAG experiments without model inference."""

import hashlib
import json
from pathlib import Path

from scripts.eval_rag_ablation import aggregate

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/experiments/rag-ablation-20261228"


def load(name):
    summary = json.loads((EVIDENCE / f"{name}-summary.json").read_text(encoding="utf8"))
    raw = (EVIDENCE / f"{name}-rows.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == summary["rows_sha256"]
    rows = [json.loads(line) for line in raw.splitlines()]
    return summary, rows


def test_frozen_cohorts_and_model_corpus_parity():
    projection, old_rows = load("projection")
    direct, rows = load("direct")
    assert projection["source_commit"] != direct["source_commit"]
    assert projection["inputs"] == direct["inputs"]
    assert (
        direct["inputs"]["fresh_sha256"]
        == hashlib.sha256((ROOT / "evaluation/rag-ablation-fresh-v1.json").read_bytes()).hexdigest()
    )
    assert direct["inputs"]["normalized_exact_overlap_count"] == 0
    assert direct["corpus"]["corpus_digest"] == projection["corpus"]["corpus_digest"]
    assert direct["corpus"]["counts"]["total"] == 1588
    assert direct["missing_gold"] == {"exposed": [], "fresh": []}
    assert len(old_rows) == len(rows) == 237
    assert [(r["cohort"], r["query_id"], r["gold"]) for r in rows] == [
        (r["cohort"], r["query_id"], r["gold"]) for r in old_rows
    ]
    assert len({(r["cohort"], r["query_id"]) for r in rows}) == 237
    for key in ("embedding_manifest_sha256", "reranker_manifest_sha256"):
        assert projection["models"][key] == direct["models"][key]


def test_direct_metrics_recompute_from_all_rankings():
    summary, rows = load("direct")
    for cohort in ("exposed", "fresh"):
        group = [r for r in rows if r["cohort"] == cohort]
        assert summary["results"][cohort]["arms"] == aggregate(group)
        assert all(len(r["arms"]) == 11 for r in group)
        assert all("query" not in r and "body" not in r for r in group)
        for row in group:
            assert all(a["compute_ms"] is not None for a in row["arms"].values())
            for pool in (5, 10, 20):
                actual = row["arms"][f"rrf_rerank{pool}_rewrite"]["ids"]
                expected = row["arms"]["rrf_rewrite"]["ids"][:pool]
                assert set(actual) == set(expected)
        assert "10" not in summary["results"][cohort]["arms"]["rrf_rerank5_rewrite"]["metrics"]


def test_projection_failure_not_misreported_as_direct_measurement():
    projection, _ = load("projection")
    direct, rows = load("direct")
    assert projection["pool_timing"]["5"]["direct_order_matches"] == 3
    assert projection["pool_timing"]["10"]["direct_order_matches"] == 0
    for pool in (5, 10, 20):
        measurements = [t for r in rows for t in r["timing"] if t["pool"] == pool]
        assert len(measurements) == 237
        assert direct["pool_timing"][str(pool)]["direct_order_matches"] == sum(
            t["order_agrees"] for t in measurements
        )
    assert direct["pool_timing"]["5"]["direct_order_matches"] == 105
    assert direct["pool_timing"]["10"]["direct_order_matches"] == 14
    assert direct["pool_timing"]["20"]["direct_order_matches"] == 237
