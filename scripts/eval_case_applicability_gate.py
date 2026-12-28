"""Frozen local neural applicability ablation over independently reviewed synthetic cases."""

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
from operations.case_gate import CaseGate, CaseScope, _View, case_doc
from operations.knowledge import Knowledge
from operations.neural import NeuralBundle
from operations.schemas import Document

ROOT = Path(__file__).resolve().parents[1]


def spec():
    cases = []
    queries = []
    for i in range(1, 5):
        base = {"store": f"s{i}", "product": f"p{i}", "week": 40}
        conditions = (
            ("eligible", {}, 40),
            ("wrong_entity", {"store": f"s{i + 20}"}, 40),
            ("wrong_policy", {"policy": "another-policy-v1"}, 40),
            ("future_replay", {}, 80),
            ("wrong_quantity", {"quantity": "11-20"}, 40),
            ("wrong_data", {"data": "vn2-history-other-version"}, 40),
        )
        for tag, updates, available in conditions:
            saved = scope(**{**base, **updates})
            cases.append(
                {
                    "marker": f"fixture-{i}-{tag}",
                    "scope": saved.model_dump(mode="json"),
                    "available": available,
                }
            )
        current = scope(**{**base, "week": 60})
        messages = [
            f"门店s{i}商品p{i}补货方案的配对成本、服务率和建议适用条件是什么？",
            f"针对s{i}/p{i}，查找同类补货案例的成本拆分与历史对照。",
            f"想核对s{i}店p{i}货品的库存补充策略，参考已审核的相似方案。",
        ]
        for j, query in enumerate(messages):
            queries.append(
                {
                    "id": f"pos-{i}-{j}",
                    "query": query,
                    "scope": current.model_dump(mode="json"),
                    "gold": f"fixture-{i}-eligible",
                    "placebo": f"fixture-{i}-wrong_entity",
                }
            )
        negatives = [
            ("missing_context", None),
            ("future", scope(**{**base, "week": 29})),
            ("unknown_entity", scope(**{**base, "week": 60, "product": f"p{i + 40}"})),
            ("unknown_version", scope(**{**base, "week": 60, "data": "vn2-version-not-reviewed"})),
            ("unknown_policy", scope(**{**base, "week": 60, "policy": "not-reviewed-policy"})),
            ("unmatched_quantity", scope(**{**base, "week": 60, "quantity": "51-100"})),
        ]
        for j, (why, context) in enumerate(negatives):
            queries.append(
                {
                    "id": f"neg-{i}-{why}",
                    "query": messages[j % 3],
                    "scope": context.model_dump(mode="json") if context else None,
                    "gold": None,
                    "placebo": f"fixture-{i}-wrong_entity",
                }
            )
    return {
        "schema": "case-applicability-gate-v1",
        "cases": cases,
        "queries": queries,
        "top_k": 3,
        "strategy": "rerank",
        "notes": "authored synthetic labeled scope fixtures; no real model or business gain",
    }


def summarize(rows):
    result = {}
    for arm in ("rule_only", "mixed", "gated", "placebo"):
        records = [r[arm] for r in rows]
        pos = sum(r["gold"] is not None for r in rows)
        neg = len(rows) - pos
        eligible = sum(len(r["case_hits"]) for r in records)
        correct = sum(
            row["gold"] in armrow["case_hits"]
            for row, armrow in zip(rows, records, strict=True)
            if row["gold"]
        )
        irrelevant = sum(
            sum(h != row["gold"] for h in armrow["case_hits"])
            for row, armrow in zip(rows, records, strict=True)
        )
        neg_false = sum(
            bool(armrow["case_hits"])
            for row, armrow in zip(rows, records, strict=True)
            if not row["gold"]
        )
        ms = sorted(r["ms"] for r in records)
        result[arm] = {
            "positive_denominator": pos,
            "negative_denominator": neg,
            "positive_hit": correct,
            "negative_false_evidence": neg_false,
            "eligible_case_hits": eligible,
            "irrelevant_case_hits": irrelevant,
            "precision": (eligible - irrelevant) / eligible if eligible else None,
            "p95_ms": ms[math.ceil(0.95 * len(ms)) - 1],
            "degraded": sum(r["degraded"] for r in records),
        }
    return result


def run(model_root, out, frozen):
    cfg = spec()
    if json.loads(frozen.read_text(encoding="utf8")) != cfg:
        raise RuntimeError("frozen case cohort changed")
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
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, ignore_cleanup_errors=True) as temp:
        store, actors = _fresh_store(Path(temp))
        kb = Knowledge(store, bundle_factory=lambda: bundle)
        ids = {}
        for c in cfg["cases"]:
            # Deterministic synthetic fixture IDs only, not production identifier generation.
            fixture_id = hashlib.sha256(("case-gate-v1:" + c["marker"]).encode()).hexdigest()[:32]
            with patch("operations.vn2_flywheel.uid", return_value=fixture_id):
                published = publish(
                    store,
                    actors,
                    c["marker"],
                    CaseScope.model_validate(c["scope"]),
                    available=c["available"],
                )
            ids[c["marker"]] = f"case_{published['case_id']}"
        reverse = {v: k for k, v in ids.items()}
        for index, (title, body) in enumerate(
            [
                ("补货方案对照规则", "比较持有、缺货成本及服务率，人工确认后才能模拟执行。"),
                ("合成演练口径", "合成场景不能代表真实业务收益，复核成本和服务约束。"),
                ("查询权限", "只能读取当前授权数据，不能自行采购或越权。"),
                ("可用时点", "历史决策仅使用已揭晓的信息，不应引用未来验证窗口。"),
            ]
        ):
            kb.put(
                actors["admin"],
                Document(
                    id=f"RULE-{index}",
                    title=title,
                    body=body,
                    roles=["buyer", "admin"],
                    origin="synthetic:platform",
                ),
            )
        gate = CaseGate(
            kb, enable_compact_retry=False, enable_query_guard=False
        )  # preserve original v1 protocol
        rule_only = _View(kb, lambda d: not case_doc(d["id"]), lambda: bundle)
        actor = actors["buyer"]

        def observe(result, elapsed):
            selected = [] if result["abstain"] or result["degraded"] else result["hits"]
            return {
                "case_hits": [reverse[h["id"]] for h in selected if h["id"] in reverse],
                "ms": round(elapsed, 3),
                "degraded": result["degraded"],
                "abstain": result["abstain"],
            }

        records = []
        for row in cfg["queries"]:
            context = CaseScope.model_validate(row["scope"]) if row["scope"] else None
            item = {"id": row["id"], "gold": row["gold"]}
            start = time.perf_counter()
            result = rule_only.search(actor, row["query"], strategy="rerank", top_k=3)
            item["rule_only"] = observe(result, (time.perf_counter() - start) * 1000)
            start = time.perf_counter()
            result = kb.search(actor, row["query"], strategy="rerank", top_k=3)
            item["mixed"] = observe(result, (time.perf_counter() - start) * 1000)
            start = time.perf_counter()
            result = gate.search(actor, row["query"], context, strategy="rerank", top_k=3)
            item["gated"] = {
                "case_hits": [reverse[x["id"]] for x in result["cases"]],
                "ms": round((time.perf_counter() - start) * 1000, 3),
                "degraded": result["case_degraded"] or result["rules"]["degraded"],
                "abstain": result["case_abstain"],
                "eligible_cases": result["eligible_cases"],
            }
            placebo = _View(
                kb,
                lambda d, placebo_id=ids[row["placebo"]]: (
                    not case_doc(d["id"]) or d["id"] == placebo_id
                ),
                lambda: bundle,
            )
            start = time.perf_counter()
            result = placebo.search(actor, row["query"], strategy="rerank", top_k=3)
            item["placebo"] = observe(result, (time.perf_counter() - start) * 1000)
            records.append(item)
            print(row["id"], item["mixed"]["case_hits"], item["gated"]["case_hits"], flush=True)
        summary = summarize(records)
        report = {
            "schema": "case-applicability-gate-result-v1",
            "scope": "synthetic scope retrieval; not task accuracy",
            "cases": len(cfg["cases"]),
            "queries": len(cfg["queries"]),
            "groups": summary,
            "records": records,
        }
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        print(json.dumps(summary), flush=True)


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
        run(a.model_root, a.output, a.freeze)


if __name__ == "__main__":
    main()
