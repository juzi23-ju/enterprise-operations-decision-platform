"""Frozen new-context synthetic case recall and refusal evaluation; no provider calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from checks.test_case_gate import publish, scope
from checks.test_vn2_flywheel import _fresh_store
from operations.case_gate import CaseGate, CaseScope, ScopeLine
from operations.knowledge import Knowledge
from operations.neural import NeuralBundle
from operations.schemas import Document

ROOT = Path(__file__).resolve().parents[1]


def spec():
    cases, queries = [], []
    expressions = [
        (
            "回顾{entity}以前的库存补充方案，有没有节省费用且不影响供货的历史对照？",
            "同样的进货条件下，想知道{entity}已有审查的成本差异。",
            "Compare verified replenishment policy evidence and service levels for {entity}.",
        ),
        (
            "这批{entity}备货方案值得参考过去哪个案例？希望比较缺货损失和持有费用。",
            "找出{entity}已发布的订货经验，基线和候选的配对结果。",
            "查一查{entity}过去进货方案的成本与满足率，供当前决策参考。",
        ),
        (
            "请查看{entity}相近补货场景的候选与基线支出，历史数据支持吗？",
            "针对{entity}，之前的储备库存策略有什么经过审核的成本证据？",
            (
                "Historical inventory replenishment comparisons for {entity}: "
                "what was the paired cost?"
            ),
        ),
        (
            "{entity}这组货的订单策略有没有已验证的旧方案，别只看总成本还要对照服务表现。",
            "我需要{entity}相似场景的订货回测案例，是否有可用历史经验？",
            "梳理{entity}过往库存补充决策中费用和供应水平的差异。",
        ),
        (
            "以前{entity}进货时，对照方案到底有哪些成本差异，有审核结果吗？",
            "找{entity}既往库存补足任务的配对回测，关注缺货和库存持有。",
            "补货策略能参考哪条{entity}已验证的业务记录？",
        ),
        (
            "查找{entity}的旧订货策略，参考配对实验中的支出和满足率。",
            "对于{entity}，历史库存补充经验中候选与基线相比费用如何？",
            "过去{entity}备货决策有什么经过独立复核的案例？",
        ),
        (
            "我想比较{entity}库存补充预算与服务约束，找找已有历史证据。",
            "采购入库之外，只比较{entity}门店订货方案既往回测成本。",
            (
                "Find reviewed stock replenishment evidence for {entity}, "
                "including cost and fill rate."
            ),
        ),
        (
            "{entity}这组商品过去补货有没有匹配的已审核方案？比较基准成本。",
            "为当前{entity}订货决策找类似记录，看看费用和服务率。",
            "看看{entity}历史备货策略的配对成本结果，别使用未来的记录。",
        ),
    ]
    for i, phrases in enumerate(expressions):
        first = scope(
            store=f"shop-{31 + i}",
            product=f"sku-{71 + i}",
            week=45,
            quantity=("6-10", "11-20", "21-50", "q128")[i % 4],
            cycle=1 + i % 3,
            policy=f"candidate-{i % 2}",
            data=f"history-{i % 3}",
        )
        if i in (3, 6):
            first = first.model_copy(
                update={
                    "lines": [
                        *first.lines,
                        ScopeLine(
                            store_id=f"shop-{31 + i}",
                            product_id=f"sku-{91 + i}",
                            quantity_band="1-5",
                        ),
                    ]
                }
            )
        current = first.model_copy(update={"as_of_week": 62})
        wrong_line = first.lines[0].model_copy(update={"product_id": "sku-999"})
        wrong_lines = sorted(
            [wrong_line, *first.lines[1:]], key=lambda x: (x.store_id, x.product_id)
        )
        wrong_quantity = first.lines[0].model_copy(update={"quantity_band": "51-100"})
        variants = {
            "applicable": (first, 45),
            "entity": (first.model_copy(update={"lines": wrong_lines}), 45),
            "policy": (first.model_copy(update={"policy_version": "other-policy"}), 45),
            "future": (first, 75),
            "quantity": (
                first.model_copy(update={"lines": [wrong_quantity, *first.lines[1:]]}),
                45,
            ),
        }
        for name, (saved, available) in variants.items():
            cases.append(
                {
                    "marker": f"recall-v2-{i}-{name}",
                    "scope": saved.model_dump(mode="json"),
                    "available": available,
                }
            )
        entity = " / ".join(f"{r.store_id} {r.product_id}" for r in current.lines)

        def add(tag, query, context, gold, category, i=i):
            queries.append(
                {
                    "id": f"recall-{i}-{tag}",
                    "query": query,
                    "scope": context.model_dump(mode="json") if context else None,
                    "gold": gold,
                    "category": category,
                }
            )

        for j, phrase in enumerate(phrases):
            add(
                f"positive-{j}",
                phrase.format(entity=entity),
                current,
                f"recall-v2-{i}-applicable",
                "positive",
            )
        for tag, context in [
            ("wrong_cycle", current.model_copy(update={"cycle_weeks": 8})),
            ("wrong_version", current.model_copy(update={"data_version": "new-no-case"})),
            ("too_early", current.model_copy(update={"as_of_week": 32})),
            ("missing", None),
        ]:
            add(tag, phrases[0].format(entity=entity), context, None, "scope_negative")
        add(
            "unrelated",
            (
                "数据库连接池的成本和吞吐率如何比较？",
                "请查明天气预报和交通路线。",
                "How much does the API cost per million tokens?",
                "有没有图像分类模型的历史准确率？",
            )[i % 4],
            current,
            None,
            "query_negative",
        )
        add(
            "near_unrelated",
            (
                "查询该门店的员工工资记录。",
                "比较该商品的图片压缩成本。",
                "帮我查看该门店的采购供应商违约条款。",
                "计算该商品的运输车辆燃油费用。",
            )[i % 4],
            current,
            None,
            "query_negative",
        )
    return {
        "schema": "case-recall-v2",
        "cases": cases,
        "queries": queries,
        "top_k": 3,
        "strategy": "rerank",
        "notes": (
            "new authored contexts, not independent real-user data; "
            "include same-scope unrelated requests and multi-line/large quantity cases"
        ),
    }


def summary(records):
    groups = {}
    for arm in ("baseline", "compact"):
        p = [r for r in records if r["category"] == "positive"]
        neg = [r for r in records if r["category"] == "scope_negative"]
        anti = [r for r in records if r["category"] == "query_negative"]
        groups[arm] = {
            "positive": sum(r["gold"] in r[arm]["hits"] for r in p),
            "positive_n": len(p),
            "scope_false": sum(bool(r[arm]["hits"]) for r in neg),
            "scope_n": len(neg),
            "query_false": sum(bool(r[arm]["hits"]) for r in anti),
            "query_n": len(anti),
            "wrong_hits": sum(sum(h != r["gold"] for h in r[arm]["hits"]) for r in records),
            "degraded": sum(r[arm]["degraded"] for r in records),
            "p95_ms": sorted(r[arm]["ms"] for r in records)[math.ceil(0.95 * len(records)) - 1],
        }
    return groups


def run(cfg, model_root, out):
    if out.exists():
        raise RuntimeError("fresh output required")
    os.environ["RAG_EMBED_THREADS"] = "4"
    os.environ["RAG_RERANK_THREADS"] = "8"
    bundle = NeuralBundle(
        model_root,
        ROOT / "data/manifest/d2-models.json",
        "zh",
        ROOT / "data/manifest/reranker-zh.json",
    )
    with tempfile.TemporaryDirectory(dir=out.parent, ignore_cleanup_errors=True) as temp:
        store, actors = _fresh_store(Path(temp))
        kb = Knowledge(store, bundle_factory=lambda: bundle)
        reverse = {}
        for c in cfg["cases"]:
            fixture_id = hashlib.sha256(("case-recall-v2:" + c["marker"]).encode()).hexdigest()[:32]
            with patch("operations.vn2_flywheel.uid", return_value=fixture_id):
                result = publish(
                    store,
                    actors,
                    c["marker"],
                    CaseScope.model_validate(c["scope"]),
                    available=c["available"],
                )
            reverse[f"case_{result['case_id']}"] = c["marker"]
        kb.put(
            actors["admin"],
            Document(
                id="RULE-RECALL",
                title="补货对照规则",
                body="持有和丢单费用、满足率必须综合验证。历史案例仅作参考。",
                roles=["buyer", "admin"],
                origin="synthetic:platform",
            ),
        )
        actor = actors["buyer"]
        arms = {
            "baseline": CaseGate(kb, enable_compact_retry=False, enable_query_guard=False),
            "compact": CaseGate(kb),
        }
        rows = []
        for row in cfg["queries"]:
            context = CaseScope.model_validate(row["scope"]) if row["scope"] else None
            item = {k: row[k] for k in ("id", "gold", "category")}
            # Alternate run order to reduce fixed warmup bias.
            for arm in list(arms) if len(rows) % 2 == 0 else list(reversed(arms)):
                started = time.perf_counter()
                result = arms[arm].search(
                    actor, row["query"], context, strategy=cfg["strategy"], top_k=cfg["top_k"]
                )
                item[arm] = {
                    "hits": [reverse[h["id"]] for h in result["cases"]],
                    "scores": [h["score"] for h in result["cases"]],
                    "eligible": result["eligible_cases"],
                    "path": result["case_retrieval_path"],
                    "abstain": result["case_abstain"],
                    "reason": result["case_abstain_reason"],
                    "degraded": result["case_degraded"],
                    "ms": round((time.perf_counter() - started) * 1000, 3),
                }
            rows.append(item)
            print(row["id"], item["baseline"]["hits"], item["compact"]["hits"], flush=True)
        result = {
            "schema": "case-recall-result-v2",
            "cases": len(cfg["cases"]),
            "queries": len(rows),
            "groups": summary(rows),
            "records": rows,
        }
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        print(json.dumps(result["groups"]), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--freeze-only", action="store_true")
    p.add_argument("--model-root", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.freeze_only:
        with a.freeze.open("x", encoding="utf8") as f:
            json.dump(spec(), f, ensure_ascii=False, indent=2)
            f.write("\n")
    else:
        cfg = json.loads(a.freeze.read_text(encoding="utf8"))
        if cfg != spec():
            raise RuntimeError("frozen cohort changed")
        run(cfg, a.model_root, a.output)


if __name__ == "__main__":
    main()
