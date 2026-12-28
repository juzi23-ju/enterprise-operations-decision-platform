"""Offline RAG component ablation: fixed authorized corpus, local neural inference only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import tempfile
import time
import unicodedata
from pathlib import Path

from app.knowledge.ranking import build_index, rank_index, rrf, vector_rank
from operations.knowledge import ABSTAIN_THRESHOLDS, Knowledge, _proposal_documents, rewrite
from operations.neural import NeuralBundle
from operations.security import Actor
from operations.storage import Store
from scripts.eval_vn2_rag import _load_queries
from scripts.ingest_vn2_rag import ingest_dataset

ROOT = Path(__file__).resolve().parents[1]
KS = (1, 3, 5, 10)
POOLS = (5, 10, 20)
AS_OF = 109
SAMPLE_TIMING_COUNT = 12


def query_metrics(ranking, gold, k):
    ids = list(dict.fromkeys(ranking))[:k]
    relevant = [identifier in gold for identifier in ids]
    count = sum(relevant)
    dcg = sum(int(hit) / math.log2(i + 2) for i, hit in enumerate(relevant))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(gold))))
    return {
        "recall": count / len(gold) if gold else 0,
        "precision": count / k,
        "mrr": next((1 / (i + 1) for i, hit in enumerate(relevant) if hit), 0),
        "hit": int(count > 0),
        "ndcg": dcg / idcg if idcg else 0,
    }


def project_pool(fused, reranked, pool):
    keep = {identifier for identifier, _ in fused[:pool]}
    result = [row for row in reranked if row[0] in keep]
    if {identifier for identifier, _ in result} != keep:
        raise ValueError("incomplete_rerank_pool")
    return result


def normalized(query):
    return re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", query).casefold())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, (time.perf_counter() - start) * 1000


def stats(values):
    if not values:
        return {"count": 0, "p50": None, "p95": None, "mean": None}
    values = sorted(values)
    return {
        "count": len(values),
        "p50": round(statistics.median(values), 3),
        "p95": round(values[math.ceil(0.95 * len(values)) - 1], 3),
        "mean": round(statistics.mean(values), 3),
    }


def decision(ranking, strategy):
    if strategy is None:
        return None
    return not ranking or round(ranking[0][1], 6) < ABSTAIN_THRESHOLDS[strategy]


def arm(ranking, threshold, compute_ms, pool=None):
    return {
        "ids": [identifier for identifier, _ in ranking[:20]],
        "abstain": decision(ranking, threshold),
        "compute_ms": None if compute_ms is None else round(compute_ms, 3),
        "pool": pool,
    }


def confusion(rows, name):
    usable = [r for r in rows if r["arms"][name]["abstain"] is not None]
    if not usable:
        return None
    tp = sum(r["kind"] == "abstention" and r["arms"][name]["abstain"] for r in usable)
    fn = sum(r["kind"] == "abstention" and not r["arms"][name]["abstain"] for r in usable)
    fp = sum(r["kind"] == "retrieval" and r["arms"][name]["abstain"] for r in usable)
    tn = len(usable) - tp - fn - fp
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(2 * precision * recall / (precision + recall), 6) if precision + recall else 0,
    }


def aggregate(rows):
    retrieval = [r for r in rows if r["kind"] == "retrieval"]
    names = sorted(rows[0]["arms"])
    result = {}
    for name in names:
        pool = rows[0]["arms"][name]["pool"]
        metrics = {}
        for k in KS:
            if pool is not None and k > pool:
                continue
            scored = [query_metrics(r["arms"][name]["ids"], set(r["gold"]), k) for r in retrieval]
            metrics[str(k)] = {
                metric: round(statistics.mean(m[metric] for m in scored), 6) for metric in scored[0]
            }
        times = [r["arms"][name]["compute_ms"] for r in rows]
        result[name] = {
            "metrics": metrics,
            "abstention": confusion(rows, name),
            "compute_latency_ms": stats([t for t in times if t is not None]),
        }
    for name in ("rrf_raw", "rrf_rewrite"):
        result[name]["candidate_recall"] = {
            str(k): round(
                statistics.mean(
                    query_metrics(r["arms"][name]["ids"], set(r["gold"]), k)["recall"]
                    for r in retrieval
                ),
                6,
            )
            for k in POOLS
        }
    return result


def load_inputs(dataset, fresh_file):
    fresh = json.loads(fresh_file.read_text(encoding="utf-8"))
    exposed = _load_queries(dataset)
    rows = []
    for cohort, data in (("exposed", exposed), ("fresh", fresh)):
        for kind in ("retrieval", "abstention"):
            for q in data[kind]:
                rows.append(
                    {
                        "cohort": cohort,
                        "kind": kind,
                        "query_id": q["query_id"],
                        "query": q["query"],
                        "gold": q.get("gold", []),
                    }
                )
    keys = [(r["cohort"], r["query_id"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate_query_ids")
    old = {normalized(r["query"]) for r in rows if r["cohort"] == "exposed"}
    overlaps = [
        r["query_id"] for r in rows if r["cohort"] == "fresh" and normalized(r["query"]) in old
    ]
    if overlaps:
        raise ValueError("fresh_exact_overlap_ids:" + ",".join(overlaps))
    return rows, {
        "exposed_retrieval_sha256": exposed["retrieval_sha256"],
        "exposed_abstention_sha256": exposed["abstention_sha256"],
        "fresh_sha256": sha(fresh_file),
        "normalized_exact_overlap_count": len(overlaps),
    }


def score_text(text, docs, index, bundle, vectors, pools):
    lexical, lex_ms = timed(lambda: rank_index(text, index))
    if docs:

        def dense_search():
            with bundle.slot():
                vector = bundle.embed_query(text)
            return vector_rank(vector, [{**d, "embedding": vectors[d["id"]]} for d in docs])

        dense, dense_ms = timed(dense_search)
    else:
        dense, dense_ms = [], 0
    fused, fusion_ms = timed(lambda: rrf(lexical, dense))
    by_id = {d["id"]: d for d in docs}
    rankings, times = {}, {}
    rotation = int(hashlib.sha256(text.encode()).hexdigest(), 16) % len(pools)
    order = pools[rotation:] + pools[:rotation]
    for pool in order:
        with bundle.slot():
            ranking, elapsed = timed(
                lambda pool=pool: bundle.rerank(text, [by_id[i] for i, _ in fused[:pool]])
            )
        rankings[pool], times[pool] = ranking, elapsed
    return lexical, dense, fused, rankings, lex_ms, dense_ms, fusion_ms, times


def evaluate_one(query, corpus, corpus_index, bundle, vectors, time_sample):
    raw = query["query"]
    rewritten, rewrite_ms = timed(lambda: rewrite(raw))
    docs = _proposal_documents(raw, corpus)
    index = corpus_index if docs is corpus else build_index(docs)
    raw_score = score_text(raw, docs, index, bundle, vectors, POOLS if raw == rewritten else (10,))
    rew_score = (
        raw_score
        if raw == rewritten
        else score_text(rewritten, docs, index, bundle, vectors, POOLS)
    )
    arms = {}
    for label, scores, extra in (("raw", raw_score, 0), ("rewrite", rew_score, rewrite_ms)):
        lexical, dense, fused, ranks, lex_ms, dense_ms, fusion_ms, rr_ms = scores
        base_ms = extra + lex_ms + dense_ms + fusion_ms
        arms["bm25_" + label] = arm(lexical, "lexical", extra + lex_ms)
        arms["dense_" + label] = arm(dense, None, extra + dense_ms)
        arms["rrf_" + label] = arm(fused, "hybrid", base_ms)
        for pool in (10,) if label == "raw" else POOLS:
            arms[f"rrf_rerank{pool}_{label}"] = arm(
                ranks[pool], "rerank", base_ms + rr_ms[pool], pool
            )
    lexical, _, fused, ranks, lex_ms, dense_ms, fusion_ms, rr_ms = rew_score
    gap = (lexical[0][1] - lexical[1][1]) / lexical[0][1] if len(lexical) > 1 else 1
    effective = "lexical" if gap >= 0.4 else "rerank"
    base_ms = rewrite_ms + lex_ms + dense_ms + fusion_ms
    if effective == "lexical":
        arms["adaptive_rewrite"] = arm(lexical, "lexical", rewrite_ms + lex_ms)
    else:
        arms["adaptive_rewrite"] = arm(ranks[10], "rerank", base_ms + rr_ms[10])
    timing = []
    for pool in POOLS:
        derived = project_pool(fused, ranks[20], pool)
        timing.append(
            {
                "pool": pool,
                "rerank_ms": round(rr_ms[pool], 3),
                "composed_ms": round(base_ms + rr_ms[pool], 3),
                "order_agrees": [i for i, _ in ranks[pool]] == [i for i, _ in derived],
            }
        )
    return {
        "cohort": query["cohort"],
        "kind": query["kind"],
        "query_id": query["query_id"],
        "gold": query["gold"],
        "arms": arms,
        "adaptive_effective": effective,
        "timing": timing,
        "timing_sample": time_sample,
        "rewrite_changed": raw != rewritten,
    }


def run(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["RAG_EMBED_THREADS"] = "4"
    os.environ["RAG_RERANK_THREADS"] = "8"
    queries, inputs = load_inputs(args.dataset, args.fresh)
    args.output.mkdir(parents=True, exist_ok=False)
    corpus_start = time.perf_counter()
    actor = Actor(id="rag-ablation-buyer", tenant="A", role="buyer", session="offline")
    with tempfile.TemporaryDirectory(dir=args.output.parent, ignore_cleanup_errors=True) as folder:
        store = Store(Path(folder) / "ablation.sqlite")
        store.initialize()
        summary = ingest_dataset(args.dataset, store, tenant="A", as_of_week=AS_OF)
        corpus = Knowledge(store).documents(actor)
        if not corpus:
            raise ValueError("empty_authorized_corpus")
    corpus_ms = (time.perf_counter() - corpus_start) * 1000
    by_id = {d["id"] for d in corpus}
    missing = {
        cohort: [
            {"query_id": r["query_id"], "missing": sorted(set(r["gold"]) - by_id)}
            for r in queries
            if r["cohort"] == cohort and set(r["gold"]) - by_id
        ]
        for cohort in ("exposed", "fresh")
    }
    if missing["fresh"]:
        raise ValueError("missing fresh targets:" + json.dumps(missing["fresh"]))
    index, index_ms = timed(lambda: build_index(corpus))
    manifest = ROOT / "data/manifest/d2-models.json"
    rerank_manifest = ROOT / "data/manifest/reranker-zh.json"
    bundle, load_ms = timed(lambda: NeuralBundle(args.model_root, manifest, "zh", rerank_manifest))
    embeddings, embed_ms = timed(
        lambda: bundle.embed_documents([d["title"] + "\n" + d["body"] for d in corpus])
    )
    vectors = {d["id"]: vector for d, vector in zip(corpus, embeddings, strict=True)}
    # Warm pinned ONNX paths with a generic non-evaluation query.
    with bundle.slot():
        bundle.embed_query("本地知识检索预热")
        bundle.rerank("本地知识检索预热", corpus[:1])
    print(
        f"corpus={len(corpus)} queries={len(queries)} model={bundle.reranker_name} "
        f"index_ms={index_ms:.1f} embed_ms={embed_ms:.1f}",
        flush=True,
    )
    ranked_sample = sorted(
        queries,
        key=lambda q: hashlib.sha256((q["cohort"] + ":" + q["query_id"]).encode()).hexdigest(),
    )[:SAMPLE_TIMING_COUNT]
    sample_keys = {(q["cohort"], q["query_id"]) for q in ranked_sample}
    report = {
        "protocol": "rag-component-ablation-v2-direct-pools",
        "exposure": "same frozen v1 cohorts; exposed after v1; no tuning",
        "source_commit": args.commit,
        "inputs": inputs,
        "corpus": summary,
        "missing_gold": missing,
        "models": {
            "embedding_manifest_sha256": sha(manifest),
            "reranker_manifest_sha256": sha(rerank_manifest),
            "embedding": "BAAI/bge-small-zh-v1.5",
            "reranker": bundle.reranker_name,
            "embedding_threads": 4,
            "reranker_threads": 8,
            "load_ms": round(load_ms, 3),
            "corpus_ingest_ms": round(corpus_ms, 3),
            "index_ms": round(index_ms, 3),
            "embedding_corpus_ms": round(embed_ms, 3),
        },
        "timing_sample": sorted([list(k) for k in sample_keys]),
        "results": {},
    }
    rows = []
    with (args.output / "rows.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
        for i, q in enumerate(queries, 1):
            key = (q["cohort"], q["query_id"])
            row = evaluate_one(q, corpus, index, bundle, vectors, key in sample_keys)
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if i % 10 == 0 or i == len(queries):
                print(f"progress {i}/{len(queries)}", flush=True)
    for cohort in ("exposed", "fresh"):
        group = [r for r in rows if r["cohort"] == cohort]
        report["results"][cohort] = {
            "retrieval_count": sum(r["kind"] == "retrieval" for r in group),
            "abstention_count": sum(r["kind"] == "abstention" for r in group),
            "arms": aggregate(group),
            "adaptive_effective": {
                s: sum(r["adaptive_effective"] == s for r in group) for s in ("lexical", "rerank")
            },
        }
    report["pool_timing"] = {
        str(pool): {
            "rerank_ms": stats(
                [t["rerank_ms"] for r in rows for t in r["timing"] if t["pool"] == pool]
            ),
            "composed_ms": stats(
                [t["composed_ms"] for r in rows for t in r["timing"] if t["pool"] == pool]
            ),
            "direct_order_matches": sum(
                t["order_agrees"] for r in rows for t in r["timing"] if t["pool"] == pool
            ),
            "timing_sample_matches": sum(
                t["order_agrees"]
                for r in rows
                if r["timing_sample"]
                for t in r["timing"]
                if t["pool"] == pool
            ),
        }
        for pool in POOLS
    }
    report["rows_sha256"] = sha(args.output / "rows.jsonl")
    (args.output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("complete", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument(
        "--fresh", type=Path, default=ROOT / "evaluation/rag-ablation-fresh-v1.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
