"""Separate synthetic evaluation runner; its frozen inputs never enter the corpus."""

import argparse
import json
import math
import statistics
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from operations.knowledge import Knowledge
from operations.maintenance import seed
from operations.runtime import Runtime
from operations.schemas import RunInput
from operations.security import issue_session, resolve_session
from operations.storage import Store
from operations.tools import Tools

ROOT = Path(__file__).resolve().parents[1]


def evaluate(neural=False):
    cases = json.loads((ROOT / "evaluation/platform_cases.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as folder:
        local = Path(folder)
        store = Store(local / "eval.sqlite")
        store.initialize()
        seed(store, local)
        actor = resolve_session(store, issue_session(store, "buyer-A"))
        kb = Knowledge(store)
        strategies = ["lexical", "hybrid", "rerank", "adaptive"] if neural else ["lexical"]
        metrics = {}
        for strategy in strategies:
            rows = []
            for query in cases["queries"]:
                result = kb.search(actor, query["query"], strategy, 3)
                ids = [hit["id"] for hit in result["hits"]]
                relevant = [int(identifier in query["gold"]) for identifier in ids]
                dcg = sum(value / math.log2(rank + 2) for rank, value in enumerate(relevant))
                ideal = sum(1 / math.log2(rank + 2) for rank in range(min(3, len(query["gold"]))))
                rank = next((index + 1 for index, value in enumerate(relevant) if value), None)
                rows.append(
                    {
                        "id": query["id"],
                        "hits": ids,
                        "ndcg_at_3": dcg / ideal,
                        "recall_at_3": sum(relevant) / len(query["gold"]),
                        "mrr_at_3": 1 / rank if rank else 0,
                        "latency_ms": result["latency_ms"],
                        "actual_strategy": result["strategy"],
                    }
                )
            metrics[strategy] = {
                "n": len(rows),
                "ndcg_at_3": statistics.mean(r["ndcg_at_3"] for r in rows),
                "recall_at_3": statistics.mean(r["recall_at_3"] for r in rows),
                "mrr_at_3": statistics.mean(r["mrr_at_3"] for r in rows),
                "median_ms": statistics.median(r["latency_ms"] for r in rows),
                "rows": rows,
            }
        runtime = Runtime(store, Tools(kb))
        runs = []
        try:
            for case in cases["runtime"]:
                row = runtime.submit(
                    actor,
                    RunInput(message=case["message"], idempotency_key=case["id"]),
                    start=False,
                )
                runtime.execute(actor, row["id"])
                result = store.run(actor, row["id"])
                runs.append(
                    {
                        "case": case["id"],
                        "status": result["status"],
                        "usage": json.loads(result["usage"]),
                    }
                )
        finally:
            runtime.close()
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "data_origin": cases["data_origin"],
        "label_source": cases["label_source"],
        "scope": cases["scope"],
        "limitations": [
            "8 条合成检索问题，基于同一自建语料，非独立泛化证明",
            "reference 确定性编排，不代表真实模型表现",
            "无业务数据、业务成本、生产 RLS 或真实 Harness 验证",
        ],
        "retrieval": metrics,
        "reference_runs": runs,
        "reference_completed": sum(row["status"] == "completed" for row in runs),
        "business_writes": 0,
        "training_started": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--neural", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/platform-evaluation.json")
    args = parser.parse_args()
    report = evaluate(args.neural)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Evaluation written:", args.output)
    print("Reference runs:", report["reference_completed"], "/", len(report["reference_runs"]))
    for strategy, metrics in report["retrieval"].items():
        print(strategy, "NDCG@3", round(metrics["ndcg_at_3"], 4), "median ms", metrics["median_ms"])


if __name__ == "__main__":
    main()
