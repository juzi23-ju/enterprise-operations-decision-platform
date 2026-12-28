"""Compare forced rebuild with warm BM25 on synthetic authorized documents."""

import json
import math
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

from operations.knowledge import Knowledge
from operations.schemas import Document
from operations.security import issue_session, resolve_session
from operations.storage import Store


def run(directory):
    store = Store(directory / "bench.db")
    store.initialize()
    with store.connect(write=True) as db:
        db.execute("INSERT INTO users(id,tenant,role) VALUES('bench','synthetic','admin')")
    actor = resolve_session(store, issue_session(store, "bench"))
    kb = Knowledge(store)
    topics = ["销量预测", "缺货风险", "审批流程", "库存周转", "预算限制"]
    with store.connect(write=True) as db:
        for i in range(250):
            topic = topics[i % 5]
            kb._put(
                db,
                actor,
                Document(
                    id=f"d{i}",
                    title=topic,
                    body=(
                        f"合成门店 S{i} 商品 P{i % 17} 的{topic}规则，按周核对历史记录及证据来源。"
                        * 6
                    ),
                    roles=["admin"],
                    origin="synthetic:platform",
                ),
            )
    times = {"rebuild": [], "warm": []}
    kb.search(actor, topics[0])
    for i in range(60):
        q = f"{topics[i % 5]} S{i}"
        results = []
        for mode in ["warm", "rebuild"] if i % 2 else ["rebuild", "warm"]:
            if mode == "rebuild":
                kb._indexes.clear()
            start = perf_counter()
            result = kb.search(actor, q)
            times[mode].append((perf_counter() - start) * 1000)
            result.pop("latency_ms")
            results.append(result)
        if results[0] != results[1]:
            raise RuntimeError("retrieval changed")
    return {
        k: dict(
            pairs=len(v),
            median_ms=round(median(v), 2),
            p95_ms=round(sorted(v)[math.ceil(0.95 * len(v)) - 1], 2),
        )
        for k, v in times.items()
    }


if __name__ == "__main__":
    Path("logs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="logs") as directory:
        print(json.dumps(run(Path(directory))))
