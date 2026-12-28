"""Evaluate VN2 RAG retrieval and abstention on the exposed v2 development sets.

Builds a temporary (or ``--db``) Store, ingests the VN2 corpus via
``scripts.ingest_vn2_rag.ingest_dataset``, then evaluates 133 retrieval queries
and 50 abstention queries across lexical/hybrid/rerank/adaptive (top_k=5).

Exposure: the 133 retrieval queries + 50 abstention queries have already been
seen and used for development (synthetic / agent_reviewed). The dev/holdout
split here is a deterministic 2/3-1/3 split of already-exposed data: it is a
development regression, NOT a blind test. Evaluation files are only read for
scoring and are never written into the corpus.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from operations.knowledge import ABSTAIN_THRESHOLDS, Knowledge  # noqa: E402
from operations.security import Actor  # noqa: E402
from operations.storage import Store  # noqa: E402
from scripts.ingest_vn2_rag import ingest_dataset  # noqa: E402

STRATEGIES = ("lexical", "hybrid", "rerank", "adaptive")
TOP_K = 5
TENANT = "A"
RETRIEVAL_REL = ("03-rag-eval", "retrieval-queries.v2.jsonl")
ABSTENTION_REL = ("03-rag-eval", "abstention-queries.jsonl")
FORBIDDEN_PATH_FRAGMENTS = ("sealed", "eval_demand", "official_replay")

ABSTAIN_GRID = {
    "lexical": [
        0.0,
        1.0,
        2.0,
        3.0,
        5.0,
        8.0,
        12.0,
        16.0,
        20.0,
        25.0,
        30.0,
        40.0,
        50.0,
        60.0,
    ],
    "hybrid": [0.0, 0.008, 0.012, 0.016, 0.018, 0.02, 0.024, 0.028, 0.032, 0.04],
    "rerank": [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9],
}


def _eval_file(dataset, parts):
    for part in parts:
        lowered = str(part).lower()
        if any(fragment in lowered for fragment in FORBIDDEN_PATH_FRAGMENTS):
            raise ValueError("sealed_or_forbidden_path")
    root = Path(dataset).resolve()
    target = root.joinpath(*parts).resolve()
    if not target.is_relative_to(root):
        raise ValueError("path_escape")
    if not target.is_file():
        raise FileNotFoundError(str(Path(*parts)))
    return target


def _read_jsonl(path):
    raw = path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    records = []
    for line_number, line in enumerate(raw.decode("utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid_json:{path.name}:line {line_number}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"invalid_record:{path.name}:line {line_number}")
        records.append(value)
    return records, checksum


def _record_lookup(record):
    lookup = {}
    for key, value in record.items():
        normalized = str(key).strip().lower().replace(" ", "_").replace("-", "_")
        lookup[normalized] = value
    return lookup


def _pick(lookup, *aliases):
    for alias in aliases:
        value = lookup.get(alias)
        if value is not None and value != "":
            return value
    return None


def _normalize_gold(value):
    items = []
    if value is None:
        return []
    if isinstance(value, str):
        items = [part for part in re.split(r"[,\s;]+", value) if part]
    elif isinstance(value, dict):
        for key in ("id", "doc_id", "doc", "document_id"):
            if value.get(key):
                items = [str(value[key])]
                break
        else:
            if isinstance(value.get("gold_doc_ids"), (list, tuple, str)):
                items = _normalize_gold(value["gold_doc_ids"])
    elif isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, str):
                items.append(item)
            elif isinstance(item, dict):
                for key in ("id", "doc_id", "doc", "document_id"):
                    if item.get(key):
                        items.append(str(item[key]))
                        break
            elif item is not None:
                items.append(str(item))
    gold = []
    for item in items:
        text = str(item).strip()
        if text and text not in gold:
            gold.append(text)
    return gold


def _split_for(kind, query_id):
    value = hashlib.sha256(f"{kind}:{query_id}".encode()).hexdigest()
    return "dev" if int(value[:8], 16) % 3 in (0, 1) else "holdout"


def _load_queries(dataset):
    retrieval_path = _eval_file(dataset, RETRIEVAL_REL)
    abstention_path = _eval_file(dataset, ABSTENTION_REL)
    retrieval_raw, retrieval_sha = _read_jsonl(retrieval_path)
    abstention_raw, abstention_sha = _read_jsonl(abstention_path)
    retrieval = []
    for index, record in enumerate(retrieval_raw, start=1):
        lookup = _record_lookup(record)
        query = _pick(lookup, "query", "question", "text", "query_text", "prompt", "input")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"retrieval_query_missing_text:line {index}")
        query_id = str(_pick(lookup, "query_id", "id", "qid", "case_id") or f"retrieval-{index}")
        gold = _normalize_gold(
            _pick(
                lookup,
                "gold_doc_ids",
                "gold_doc_id",
                "gold_docs",
                "gold_ids",
                "gold_doc",
                "gold_documents",
                "gold",
                "relevant_doc_ids",
                "relevant_docs",
                "relevant",
                "target_ids",
                "expected_doc_ids",
                "expected_docs",
                "answer_doc_ids",
                "doc_ids",
            )
        )
        retrieval.append(
            {
                "query_id": query_id,
                "query": query.strip(),
                "gold": gold,
                "split": _split_for("retrieval", query_id),
            }
        )
    abstention = []
    for index, record in enumerate(abstention_raw, start=1):
        lookup = _record_lookup(record)
        query = _pick(lookup, "query", "question", "text", "query_text", "prompt", "input")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"abstention_query_missing_text:line {index}")
        query_id = str(_pick(lookup, "query_id", "id", "qid", "case_id") or f"abstention-{index}")
        abstention.append(
            {
                "query_id": query_id,
                "query": query.strip(),
                "split": _split_for("abstention", query_id),
            }
        )
    return {
        "retrieval": retrieval,
        "abstention": abstention,
        "retrieval_sha256": retrieval_sha,
        "abstention_sha256": abstention_sha,
        "retrieval_file": RETRIEVAL_REL[-1],
        "abstention_file": ABSTENTION_REL[-1],
    }


def _round(value, digits=6):
    return None if value is None else round(value, digits)


def _dcg(relevances):
    return sum(rel / math.log2(rank + 2) for rank, rel in enumerate(relevances) if rel)


def _retrieval_metrics(rows, k=TOP_K):
    count = len(rows)
    if not count:
        return {
            "count": 0,
            "empty_gold_count": 0,
            "recall_at_5": None,
            "precision_at_5": None,
            "mrr_at_5": None,
            "ndcg_at_5": None,
            "hit_rate_at_5": None,
        }
    recalls = []
    precisions = []
    mrrs = []
    ndcgs = []
    hits = []
    empty_gold = 0
    for row in rows:
        ids = list(row["ids"][:k])
        gold = set(row["gold"])
        if not gold:
            empty_gold += 1
        relevance = [1 if identifier in gold else 0 for identifier in ids]
        relevant_count = sum(relevance)
        recalls.append(relevant_count / len(gold) if gold else 0.0)
        precisions.append(relevant_count / k)
        mrr = 0.0
        for rank, rel in enumerate(relevance, start=1):
            if rel:
                mrr = 1.0 / rank
                break
        mrrs.append(mrr)
        idcg = _dcg([1] * min(len(gold), k))
        ndcgs.append(_dcg(relevance) / idcg if idcg > 0 else 0.0)
        hits.append(1.0 if relevant_count else 0.0)
    return {
        "count": count,
        "empty_gold_count": empty_gold,
        "recall_at_5": _round(sum(recalls) / count),
        "precision_at_5": _round(sum(precisions) / count),
        "mrr_at_5": _round(sum(mrrs) / count),
        "ndcg_at_5": _round(sum(ndcgs) / count),
        "hit_rate_at_5": _round(sum(hits) / count),
    }


def _rate(numerator, denominator):
    return _round(numerator / denominator) if denominator else None


def _abstain_confusion(retrieval_rows, abstention_rows):
    tp = sum(1 for row in abstention_rows if row["abstain"])
    fn = len(abstention_rows) - tp
    fp = sum(1 for row in retrieval_rows if row["abstain"])
    tn = len(retrieval_rows) - fp
    precision = _rate(tp, tp + fp)
    recall = _rate(tp, tp + fn)
    if precision is None or recall is None or (precision + recall) == 0:
        f1 = 0.0
    else:
        f1 = _round(2 * precision * recall / (precision + recall))
    return {
        "should_abstain_total": len(abstention_rows),
        "should_answer_total": len(retrieval_rows),
        # Positive class = abstain.
        "true_positive_abstained_correctly": tp,
        "false_negative_wrongly_answered": fn,
        "false_positive_missed_answer": fp,
        "true_negative_answered_correctly": tn,
        "abstain_precision": precision,
        "abstain_recall": recall,
        "abstain_f1": f1,
        "wrong_answer_rate_on_abstention_queries": _rate(fn, tp + fn),
        "missed_answer_rate_on_retrieval_queries": _rate(fp, fp + tn),
    }


def _percentile(values, percentile):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile / 100.0 * len(ordered)) - 1)
    return round(ordered[min(index, len(ordered) - 1)], 3)


def _block(retrieval_rows, abstention_rows):
    latencies = [row["latency_ms"] for row in retrieval_rows + abstention_rows]
    combined = retrieval_rows + abstention_rows
    degraded = [row for row in combined if row["degraded"]]
    return {
        "retrieval": _retrieval_metrics(retrieval_rows),
        "abstention_confusion": _abstain_confusion(retrieval_rows, abstention_rows),
        "latency_ms": {
            "count": len(latencies),
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
            "mean": round(sum(latencies) / len(latencies), 3) if latencies else None,
        },
        "degraded_count": len(degraded),
        "degraded_rate": _rate(len(degraded), len(combined)),
        "degraded_abstained_count": sum(1 for row in combined if row.get("degraded_abstained")),
        "effective_strategies": dict(sorted(Counter(r["strategy"] for r in combined).items())),
        "fallback_reasons": sorted(
            {str(r["fallback_reason"]) for r in degraded if r["fallback_reason"] is not None}
        ),
    }


def _strategy_report(strategy, retrieval_rows, abstention_rows):
    dev_ret = [row for row in retrieval_rows if row["split"] == "dev"]
    hold_ret = [row for row in retrieval_rows if row["split"] == "holdout"]
    dev_abst = [row for row in abstention_rows if row["split"] == "dev"]
    hold_abst = [row for row in abstention_rows if row["split"] == "holdout"]
    return {
        "requested_strategy": strategy,
        "configured_abstain_threshold": ABSTAIN_THRESHOLDS.get(strategy),
        "overall": _block(retrieval_rows, abstention_rows),
        "dev": _block(dev_ret, dev_abst),
        "holdout": _block(hold_ret, hold_abst),
        "split_counts": {
            "retrieval": {"dev": len(dev_ret), "holdout": len(hold_ret)},
            "abstention": {"dev": len(dev_abst), "holdout": len(hold_abst)},
        },
    }


def _sweep_records(retrieval_rows, abstention_rows, split="dev"):
    records = []
    for row in retrieval_rows:
        if row["split"] != split:
            continue
        records.append(
            {
                "should_abstain": False,
                "has_hits": bool(row["ids"]),
                "top_score": row["top_score"],
                "effective_strategy": row["strategy"],
            }
        )
    for row in abstention_rows:
        if row["split"] != split:
            continue
        records.append(
            {
                "should_abstain": True,
                "has_hits": bool(row["ids"]),
                "top_score": row["top_score"],
                "effective_strategy": row["strategy"],
            }
        )
    return records


def _score_threshold(records, predicate):
    tp = fp = fn = tn = 0
    for record in records:
        predicted = predicate(record)
        if record["should_abstain"]:
            if predicted:
                tp += 1
            else:
                fn += 1
        else:
            if predicted:
                fp += 1
            else:
                tn += 1
    precision = _rate(tp, tp + fp)
    recall = _rate(tp, tp + fn)
    if precision is None or recall is None or (precision + recall) == 0:
        f1 = 0.0
    else:
        f1 = _round(2 * precision * recall / (precision + recall))
    total = tp + fp + fn + tn
    return {
        "true_positive_abstained_correctly": tp,
        "false_negative_wrongly_answered": fn,
        "false_positive_missed_answer": fp,
        "true_negative_answered_correctly": tn,
        "abstain_precision": precision,
        "abstain_recall": recall,
        "abstain_f1": f1,
        "missed_answer_rate_on_retrieval_queries": _rate(fp, fp + tn),
        "wrong_answer_rate_on_abstention_queries": _rate(fn, fn + tp),
        "accuracy": _rate(tp + tn, total),
    }


def _threshold_predicate(record, threshold):
    if not record["has_hits"] or record["top_score"] is None:
        return True
    return record["top_score"] < threshold


def _best_row(rows, threshold_keys):
    def key(row):
        precision = row["abstain_precision"] if row["abstain_precision"] is not None else -1.0
        recall = row["abstain_recall"] if row["abstain_recall"] is not None else -1.0
        return (
            row["abstain_f1"],
            precision,
            recall,
            -sum(row[field] for field in threshold_keys),
        )

    return max(rows, key=key)


def _threshold_sweep(rows_by_strategy):
    sweep = {}
    recommended = {}
    dev_counts = {}
    for strategy in ("lexical", "hybrid", "rerank"):
        retrieval_rows, abstention_rows = rows_by_strategy[strategy]
        records = _sweep_records(retrieval_rows, abstention_rows, split="dev")
        dev_counts = {
            "retrieval": sum(1 for row in retrieval_rows if row["split"] == "dev"),
            "abstention": sum(1 for row in abstention_rows if row["split"] == "dev"),
        }
        rows = []
        for threshold in ABSTAIN_GRID[strategy]:

            def predicate(record, threshold=threshold):
                return _threshold_predicate(record, threshold)

            metrics = _score_threshold(records, predicate)
            rows.append({"threshold": threshold, **metrics})
        sweep[strategy] = {"grid": ABSTAIN_GRID[strategy], "rows": rows}
        recommended[strategy] = _best_row(rows, ("threshold",))
    adaptive_retrieval, adaptive_abstention = rows_by_strategy["adaptive"]
    adaptive_records = _sweep_records(adaptive_retrieval, adaptive_abstention, split="dev")
    adaptive_rows = []
    for lexical_threshold in ABSTAIN_GRID["lexical"]:
        for rerank_threshold in ABSTAIN_GRID["rerank"]:

            def predicate(record, lex=lexical_threshold, rerank=rerank_threshold):
                threshold = lex if record["effective_strategy"] == "lexical" else rerank
                return _threshold_predicate(record, threshold)

            metrics = _score_threshold(adaptive_records, predicate)
            adaptive_rows.append(
                {
                    "lexical_threshold": lexical_threshold,
                    "rerank_threshold": rerank_threshold,
                    **metrics,
                }
            )
    sweep["adaptive"] = {
        "grid": {
            "lexical": ABSTAIN_GRID["lexical"],
            "rerank": ABSTAIN_GRID["rerank"],
        },
        "rows": adaptive_rows,
    }
    recommended["adaptive"] = _best_row(adaptive_rows, ("lexical_threshold", "rerank_threshold"))
    return {
        "configured": dict(ABSTAIN_THRESHOLDS),
        "note": (
            "Grid sweep uses dev split only. 133/50 queries are already exposed "
            "(development regression, not blind). Hits are retained when abstain=True, "
            "so thresholds change only the abstain flag, not ranking metrics. Degraded "
            "fallback ignores thresholds and force-abstains (abstain_reason="
            "'degraded_fallback'), so a degraded run would show TP=all should-abstain, "
            "FN=0, FP=all should-answer, TN=0. Recommended thresholds are suggestions "
            "for review; not auto-applied."
        ),
        "dev_counts": dev_counts,
        "sweep_dev": sweep,
        "recommended_dev": recommended,
    }


def _evaluate_strategy(strategy, kb, actor, dataset_queries):
    retrieval_rows = []
    for item in dataset_queries["retrieval"]:
        result = kb.search(actor, item["query"], strategy=strategy, top_k=TOP_K)
        hits = result["hits"]
        retrieval_rows.append(
            {
                "query_id": item["query_id"],
                "split": item["split"],
                "gold": item["gold"],
                "ids": [hit["id"] for hit in hits],
                "top_score": hits[0]["score"] if hits else None,
                "abstain": bool(result["abstain"]),
                "abstain_reason": result.get("abstain_reason"),
                "degraded_abstained": bool(result.get("degraded_abstained", False)),
                "latency_ms": result["latency_ms"],
                "strategy": result["strategy"],
                "degraded": bool(result["degraded"]),
                "fallback_reason": result["fallback_reason"],
            }
        )
    abstention_rows = []
    for item in dataset_queries["abstention"]:
        result = kb.search(actor, item["query"], strategy=strategy, top_k=TOP_K)
        hits = result["hits"]
        abstention_rows.append(
            {
                "query_id": item["query_id"],
                "split": item["split"],
                "ids": [hit["id"] for hit in hits],
                "top_score": hits[0]["score"] if hits else None,
                "abstain": bool(result["abstain"]),
                "abstain_reason": result.get("abstain_reason"),
                "degraded_abstained": bool(result.get("degraded_abstained", False)),
                "latency_ms": result["latency_ms"],
                "strategy": result["strategy"],
                "degraded": bool(result["degraded"]),
                "fallback_reason": result["fallback_reason"],
            }
        )
    return retrieval_rows, abstention_rows


def run_eval(dataset, out_path, db_path=None, rules_only=False):
    queries = _load_queries(dataset)
    if db_path is not None:
        manager = contextlib.nullcontext(Path(db_path))
    else:
        manager = tempfile.TemporaryDirectory(prefix="vn2-rag-eval-")
    with manager as location:
        db_file = Path(location) / "eval.db" if db_path is None else Path(location)
        store = Store(db_file)
        store.initialize()
        with store.connect(write=True) as db:
            for identifier, role in (("admin", "admin"), ("buyer", "buyer")):
                db.execute(
                    "INSERT OR IGNORE INTO users(id,tenant,role) VALUES(?,?,?)",
                    (identifier, TENANT, role),
                )
        ingest_summary = ingest_dataset(
            dataset, store, tenant=TENANT, as_of_week=109, rules_only=rules_only
        )
        kb = Knowledge(store)
        actor = Actor(id="buyer", tenant=TENANT, role="buyer", session="vn2-rag-eval")
        strategies = {}
        rows_by_strategy = {}
        for strategy in STRATEGIES:
            retrieval_rows, abstention_rows = _evaluate_strategy(strategy, kb, actor, queries)
            rows_by_strategy[strategy] = (retrieval_rows, abstention_rows)
            strategies[strategy] = _strategy_report(strategy, retrieval_rows, abstention_rows)
        threshold_sweep = _threshold_sweep(rows_by_strategy)
        degraded_overall = {
            strategy: strategies[strategy]["overall"]["degraded_count"] for strategy in STRATEGIES
        }
        fallback_reasons = sorted(
            {
                reason
                for strategy in STRATEGIES
                for reason in strategies[strategy]["overall"]["fallback_reasons"]
            }
        )
        model_available = (
            degraded_overall.get("hybrid", 0) == 0 and degraded_overall.get("rerank", 0) == 0
        )
        negative_notes = [
            (
                "133 retrieval queries and 50 abstention queries have been exposed "
                "(synthetic/agent_reviewed); dev/holdout is a deterministic 2/3-1/3 "
                "split of exposed data and is NOT a blind test."
            ),
            (
                "Ranking metrics are reported exactly as computed; weak or unfavorable "
                "strategy results are kept verbatim."
            ),
        ]
        if not model_available:
            negative_notes.append(
                "Local retrieval model was unavailable for at least one neural call; "
                "affected calls degraded explicitly to lexical and are reported under "
                "degraded_count/fallback_reasons. P5B contract: degraded calls force "
                "abstain=True with abstain_reason='degraded_fallback' and "
                "degraded_abstained=True (lexical hits kept as evidence)."
            )
        negative_notes.append(
            "Degraded fallback forces abstention for every degraded query because raw "
            "BM25 scores are not comparable across corpus scales; this removes "
            "degraded-mode wrong answers on should-abstain queries but also marks "
            "in-scope degraded queries as abstained (hits/ranking recall unchanged)."
        )
        result = {
            "schema_version": "vn2-rag-eval-v1",
            "status": "completed",
            "exposure": {
                "blind_test": False,
                "note": (
                    "133/50 已曝光，开发回归非盲测。The v2 retrieval and abstention sets "
                    "have been seen and used for development; dev/holdout is a deterministic "
                    "split of already-exposed data."
                ),
            },
            "dataset": {
                "name": Path(dataset).name,
                "retrieval_file": queries["retrieval_file"],
                "retrieval_queries": len(queries["retrieval"]),
                "retrieval_sha256": queries["retrieval_sha256"],
                "abstention_file": queries["abstention_file"],
                "abstention_queries": len(queries["abstention"]),
                "abstention_sha256": queries["abstention_sha256"],
            },
            "corpus": ingest_summary,
            "split_rule": {
                "method": (
                    "sha256('<kind>:<query_id>') first 8 hex mod 3; 0 or 1 => dev, 2 => holdout"
                ),
                "retrieval_counts": dict(
                    sorted(Counter(q["split"] for q in queries["retrieval"]).items())
                ),
                "abstention_counts": dict(
                    sorted(Counter(q["split"] for q in queries["abstention"]).items())
                ),
            },
            "top_k": TOP_K,
            "model_status": {
                "model_available": model_available,
                "degraded_overall_by_strategy": degraded_overall,
                "fallback_reasons": fallback_reasons,
                "note": (
                    "Missing local model falls back to lexical with degraded=True, a "
                    "non-empty fallback_reason, abstain=True, degraded_abstained=True and "
                    "abstain_reason='degraded_fallback' (lexical hits kept as evidence); "
                    "first neural call may include model load time."
                ),
            },
            "strategies": strategies,
            "abstention_thresholds": threshold_sweep,
            "metric_definitions": {
                "recall_at_5": "|gold & top5| / |gold|, averaged over queries",
                "precision_at_5": "|gold & top5| / 5, averaged over queries",
                "mrr_at_5": "1 / rank of first relevant hit in top5, else 0",
                "ndcg_at_5": "binary-relevance DCG@5 / IDCG@5 (IDCG uses min(|gold|, 5))",
                "hit_rate_at_5": "1 if any gold in top5 else 0",
                "latency_ms": "nearest-rank p50/p95 over all queries per strategy",
                "abstention_confusion": (
                    "positive class = abstain: TP=should-abstain & abstained, "
                    "FN=should-abstain & answered, FP=should-answer & abstained, "
                    "TN=should-answer & answered; should-answer = 133 retrieval queries, "
                    "should-abstain = 50 abstention queries"
                ),
            },
            "negative_results": {"notes": negative_notes},
        }
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate VN2 RAG retrieval/abstention on the exposed v2 development set."
    )
    parser.add_argument("--dataset", required=True, type=Path, help="dataset package directory")
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="optional Store SQLite path; if omitted a temporary Store is created",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/vn2-rag-eval.json"),
        help="output JSON path (default docs/vn2-rag-eval.json)",
    )
    parser.add_argument(
        "--rules-only", action="store_true", help="ingest only the 36 RULE-*.md documents"
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_eval(args.dataset, args.out, db_path=args.db, rules_only=args.rules_only)
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "FAILED",
                    "code": "eval_failed",
                    "detail": f"{type(exc).__name__}: {exc}",
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 1
    summary = {
        "status": "OK",
        "out": str(args.out),
        "corpus_counts": result["corpus"]["counts"],
        "model_available": result["model_status"]["model_available"],
        "exposure": result["exposure"]["note"],
        "strategies": {
            strategy: {
                "ndcg_at_5": report["overall"]["retrieval"]["ndcg_at_5"],
                "recall_at_5": report["overall"]["retrieval"]["recall_at_5"],
                "abstain_f1": report["overall"]["abstention_confusion"]["abstain_f1"],
                "p95_ms": report["overall"]["latency_ms"]["p95"],
                "degraded_count": report["overall"]["degraded_count"],
            }
            for strategy, report in result["strategies"].items()
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
