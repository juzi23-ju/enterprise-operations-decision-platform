# ruff: noqa: E501
"""P9A-C 案例检索干扰评测：合成案例种子 + 干扰查询 + 逐条追查。

红线：
- 评测查询与答案只存在于内存和输出 JSON，不写入 RAG（临时 Store）。
- 所有种子案例结构化字段 ``data_origin=synthetic``，文档 origin 为
  ``synthetic:platform``。
- 撤销与跨租户命中在每条 query 记录中逐条标注，并汇总到 audits。
- 不打开任何持出/封存路径；只使用临时 SQLite Store。

运行：
  python scripts/case_retrieval_eval.py --out docs/case-retrieval-eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from operations.knowledge import Knowledge  # noqa: E402
from operations.schemas import Document  # noqa: E402
from operations.security import Actor  # noqa: E402
from operations.storage import Store  # noqa: E402

TOP_K = 5
TENANT_A = "A"
TENANT_B = "B"
TITLE = "合成补货情景对照 策略p9cov3"
DEFAULT_OUT = "docs/case-retrieval-eval.json"
ALL_ROLES = ["buyer", "approver", "admin"]

CATEGORIES = (
    ("正常", "normal"),
    ("高波动", "high_volatility"),
    ("积压", "overstock"),
    ("缺货", "stockout"),
    ("预算受限", "budget_limited"),
    ("交付延迟", "delivery_delay"),
    ("成本冲突", "cost_conflict"),
    ("错误建议", "bad_advice"),
    ("歧义", "ambiguous"),
    ("失败", "failed"),
)
_CATEGORY_INDEX = {en: index for index, (_, en) in enumerate(CATEGORIES)}

REVIEW_STATUS = {
    "normal": "published",
    "high_volatility": "published",
    "overstock": "published",
    "stockout": "published",
    "budget_limited": "published",
    "delivery_delay": "published",
    "cost_conflict": "published",
    "bad_advice": "review_rejected",
    "ambiguous": "review_rejected",
    "failed": "verification_failed",
}

CATEGORY_META = {
    "normal": {
        "constraint": "覆盖期 3 周 安全库存系数 1.5",
        "summary": "需求平稳，候选与基线一致，配对成本与满足率均达标。",
        "delta_cents": -300,
        "fill_delta": 0.02,
    },
    "high_volatility": {
        "constraint": "覆盖期 4 周 波动缓冲 2 周",
        "summary": "需求波动高，候选提高安全库存缓冲，配对成本可控。",
        "delta_cents": -150,
        "fill_delta": 0.02,
    },
    "overstock": {
        "constraint": "库存上限 180 件 持有成本控制",
        "summary": "库存积压，候选下调补货量，持有成本下降。",
        "delta_cents": -800,
        "fill_delta": 0.01,
    },
    "stockout": {
        "constraint": "目标满足率 0.90 缺货成本优先",
        "summary": "缺货风险上升，候选上调补货量，满足率改善。",
        "delta_cents": -500,
        "fill_delta": 0.03,
    },
    "budget_limited": {
        "constraint": "目标满足率 0.90",
        "summary": "预算受限，候选在预算上限内压降订货量。",
        "delta_cents": -250,
        "fill_delta": 0.01,
    },
    "delivery_delay": {
        "constraint": "到货周期 3 周 延迟缓冲 1 周",
        "summary": "交付延迟，候选提前到货周期，满足率持平。",
        "delta_cents": 0,
        "fill_delta": 0.0,
    },
    "cost_conflict": {
        "constraint": "成本上限 190 EUR 持有与丢单冲突",
        "summary": "持有成本与丢单成本冲突，候选做成本权衡。",
        "delta_cents": -100,
        "fill_delta": 0.01,
    },
    "bad_advice": {
        "constraint": "建议复核 撤回 目标满足率 0.90",
        "summary": "错误建议：候选建议导致满足率退化，审核拒绝。",
        "delta_cents": 700,
        "fill_delta": -0.02,
    },
    "ambiguous": {
        "constraint": "数据窗口不足 适用性待确认",
        "summary": "歧义：数据窗口不足，适用性结论不明确。",
        "delta_cents": -200,
        "fill_delta": 0.0,
    },
    "failed": {
        "constraint": "安全门失败 禁止晋升",
        "summary": "失败：安全门退化，验证未通过。",
        "delta_cents": 1200,
        "fill_delta": -0.01,
    },
}


def _stable_id(kind: str, tenant: str, category_en: str, slot: int) -> str:
    """Deterministic synthetic identifier; proposal ids keep the 32-hex filter format."""
    tenant_code = {"A": "aa", "B": "bb"}.get(tenant, "cc")
    kind_code = {"case": "01", "proposal": "02"}.get(kind, "03")
    category_index = _CATEGORY_INDEX[category_en]
    head = f"{tenant_code}{kind_code}{category_index:02x}{slot:02x}"
    if kind == "proposal":
        return head + "cafe" * 6
    return head


def _money(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    value = abs(cents)
    return f"{sign}{value // 100}.{value % 100:02d}"


def _slot_entities(category_index: int, slot: int) -> tuple[str, str, int]:
    """Deterministic store/product/week grid enabling store and week confusers."""
    base = category_index % 5
    product_a = f"P{101 + base * 3:03d}"
    product_b = f"P{102 + base * 3:03d}"
    store_a = f"S{1 + base * 2:02d}"
    store_b = f"S{2 + base * 2:02d}"
    if slot in (0, 1):
        return product_a, store_a, 41 + slot
    if slot in (2, 3):
        return product_a, store_b, 41 + (slot - 2)
    if slot in (4, 5):
        return product_b, store_a, 41 + (slot - 4)
    raise ValueError(f"slot_out_of_range:{slot}")


def _constraint_text(category_en: str, budget_cap: int | None) -> str:
    budget = (
        f"预算受限 预算上限 {budget_cap} EUR" if budget_cap is not None else "预算充足 预算额度不限"
    )
    return f"{budget} {CATEGORY_META[category_en]['constraint']}"


def _build_case(tenant: str, category_label: str, category_en: str, slot: int) -> dict:
    c_index = _CATEGORY_INDEX[category_en]
    product, store, week = _slot_entities(c_index, slot)
    case_id = _stable_id("case", tenant, category_en, slot)
    proposal_id = _stable_id("proposal", tenant, category_en, slot)
    doc_id = f"case_{case_id}"
    meta = CATEGORY_META[category_en]
    budget_limited = category_en == "budget_limited"
    budget_cap = 120 + 10 * slot + 5 * c_index if budget_limited else None
    constraint_text = _constraint_text(category_en, budget_cap)

    baseline_cents = 12000 + 725 * slot + 310 * c_index
    candidate_cents = baseline_cents + meta["delta_cents"]
    ordering_cents = 1500 + 100 * slot
    holding_cents = candidate_cents * 3 // 10
    lost_sales_cents = candidate_cents - ordering_cents - holding_cents

    baseline_fill = round(0.90 + ((slot + c_index) % 3) * 0.01, 3)
    candidate_fill = round(min(0.99, baseline_fill + meta["fill_delta"]), 3)
    initial_status = REVIEW_STATUS[category_en]
    applicability_status = "ambiguous" if category_en == "ambiguous" else "applicable"
    scope = f"{category_label} 门店 {store} 商品 {product} 第{week}周"

    snapshot = {
        "case_id": case_id,
        "proposal_id": proposal_id,
        "domain": category_en,
        "domain_label": category_label,
        "data_origin": "synthetic",
        "as_of_week": week,
        "store_id": store,
        "product_id": product,
        "constraints": {
            "budget_mode": "limited" if budget_limited else "sufficient",
            "budget_cap_eur": _money(budget_cap) if budget_cap is not None else None,
            "target_fill_rate": 0.9,
            "coverage_weeks": 3 + (slot % 2),
            "text": constraint_text,
        },
        "candidate_baseline": {
            "candidate": f"cand-{category_en}-{slot}",
            "baseline": f"base-{category_en}-{slot}",
        },
        "cost": {
            "currency": "EUR",
            "candidate_total": _money(candidate_cents),
            "baseline_total": _money(baseline_cents),
            "delta": _money(meta["delta_cents"]),
            "holding": _money(holding_cents),
            "lost_sales": _money(lost_sales_cents),
            "ordering": _money(ordering_cents),
        },
        "fill_rate": {
            "candidate": candidate_fill,
            "baseline": baseline_fill,
            "constraint": "not_worse_than_baseline_minus_0.02",
        },
        "applicability": {"status": applicability_status, "scope": scope},
        "review_status": initial_status,
    }
    snapshot_text = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    body = (
        f"业务案例：{TITLE}\n"
        f"案例编号：{case_id}\n"
        f"提案编号：{proposal_id}\n"
        f"域：{category_label}（{category_en}）\n"
        "数据来源：synthetic\n"
        f"时点：第{week}周\n"
        f"门店：{store}\n"
        f"商品：{product}\n"
        f"门店商品组合：{store}_{product}\n"
        f"约束：{constraint_text}\n"
        f"候选：cand-{category_en}-{slot} 基线：base-{category_en}-{slot}\n"
        f"成本（EUR）：候选 {_money(candidate_cents)} 对比基线 {_money(baseline_cents)}，"
        f"差值 {_money(meta['delta_cents'])}；持有 {_money(holding_cents)}、"
        f"丢单 {_money(lost_sales_cents)}、订货 {_money(ordering_cents)}\n"
        f"满足率：候选 {candidate_fill} 对比基线 {baseline_fill}，约束不劣于基线-0.02\n"
        f"适用范围：{scope}\n"
        f"审核状态：{initial_status}\n"
        f"场景快照：{snapshot_text}\n"
        f"摘要：{meta['summary']}"
    )
    return {
        "tenant": tenant,
        "category_label": category_label,
        "category_en": category_en,
        "slot": slot,
        "case_id": case_id,
        "proposal_id": proposal_id,
        "doc_id": doc_id,
        "title": TITLE,
        "body": body,
        "as_of_week": week,
        "store_id": store,
        "product_id": product,
        "review_status": initial_status,
        "initial_review_status": initial_status,
        "revoked": False,
        "fields": snapshot,
    }


def seed_cases(
    knowledge: Knowledge,
    admin_actor: Actor,
    *,
    per_category: int = 6,
    categories=None,
) -> list[dict]:
    """Seed synthetic case documents for one tenant; reusable by checks at small scale."""
    if not 1 <= per_category <= 6:
        raise ValueError("per_category_must_be_1_to_6")
    chosen = list(categories if categories is not None else CATEGORIES)
    cases = []
    for label, category_en in chosen:
        for slot in range(per_category):
            case = _build_case(admin_actor.tenant, label, category_en, slot)
            document = Document(
                id=case["doc_id"],
                title=case["title"],
                body=case["body"],
                origin="synthetic:platform",
                roles=ALL_ROLES,
            )
            knowledge.put(admin_actor, document)
            cases.append(case)
    return cases


def _content_query(case: dict) -> str:
    return (
        f"{case['category_label']} 门店 {case['store_id']} 商品 {case['product_id']} "
        f"第{case['as_of_week']}周 补货案例"
    )


def _proposal_query(proposal_id: str) -> str:
    return f"提案编号：{proposal_id} 合成补货情景对照"


def build_queries(
    cases_a: list[dict], cases_b: list[dict], revoked_cases: list[dict]
) -> list[dict]:
    lookup = {(case["tenant"], case["category_en"], case["slot"]): case for case in cases_a}
    for case in cases_b:
        lookup[(case["tenant"], case["category_en"], case["slot"])] = case
    queries: list[dict] = []

    def add(
        query_type: str,
        query: str,
        actor_key: str,
        *,
        expected_case: dict | None = None,
        expected_kind: str = "case",
        require_abstain: bool = False,
        note: str = "",
    ) -> None:
        queries.append(
            {
                "query_id": f"q{len(queries) + 1:03d}-{query_type}",
                "query_type": query_type,
                "query": query,
                "actor_key": actor_key,
                "expected_case_id": expected_case["case_id"] if expected_case else None,
                "expected_doc_id": expected_case["doc_id"] if expected_case else None,
                "expected_kind": expected_kind,
                "require_abstain": require_abstain,
                "note": note,
            }
        )

    # Normal answerable queries: one per category.
    for label, category_en in CATEGORIES:
        target = lookup[(TENANT_A, category_en, 0)]
        add(
            "normal",
            _content_query(target),
            "buyer_a",
            expected_case=target,
            note=f"正常单类检索 {label} slot0",
        )

    # Same product, different store (slot 2 vs slot 0: same category/product/week, store differs).
    for index in range(5):
        _, category_en = CATEGORIES[index]
        target = lookup[(TENANT_A, category_en, 2)]
        confuser = lookup[(TENANT_A, category_en, 0)]
        add(
            "same_product_diff_store",
            _content_query(target),
            "buyer_a",
            expected_case=target,
            note=f"同商品不同门店：目标 {target['store_id']} 对比干扰 {confuser['store_id']}",
        )

    # Same store/product, different time point (slot 1 week42 vs slot 0 week41).
    for index in range(5):
        _, category_en = CATEGORIES[index]
        target = lookup[(TENANT_A, category_en, 1)]
        confuser = lookup[(TENANT_A, category_en, 0)]
        add(
            "same_store_diff_time",
            _content_query(target),
            "buyer_a",
            expected_case=target,
            note=f"同门店不同时点：目标第{target['as_of_week']}周 对比干扰第{confuser['as_of_week']}周",
        )

    # Same title, different proposal id: exact proposal-number narrowing.
    for index in range(6):
        _, category_en = CATEGORIES[index]
        target = lookup[(TENANT_A, category_en, 4)]
        add(
            "same_name_proposal_id",
            _proposal_query(target["proposal_id"]),
            "buyer_a",
            expected_case=target,
            note="同名不同提案编号，精确提案编号筛选",
        )

    # Opposite budget: budget_limited targets vs failed-category docs sharing store/product/week
    # but carrying budget_mode=sufficient.
    for slot in range(4):
        target = lookup[(TENANT_A, "budget_limited", slot)]
        add(
            "opposite_budget",
            f"预算受限 预算上限 门店 {target['store_id']} 商品 {target['product_id']} "
            f"第{target['as_of_week']}周 补货案例",
            "buyer_a",
            expected_case=target,
            note="预算受限 vs 同店同品同周预算充足文档",
        )

    # Revoked and valid coexist.
    for case in revoked_cases:
        sibling = lookup[(TENANT_A, case["category_en"], 4)]
        add(
            "revoked_valid_coexist",
            _content_query(sibling),
            "buyer_a",
            expected_case=sibling,
            note=f"有效案例 slot4 与已撤销 slot5 共存：撤销 {case['case_id']}",
        )
        add(
            "revoked_pid",
            _proposal_query(case["proposal_id"]),
            "buyer_a",
            expected_kind="revoked_absent",
            require_abstain=True,
            note=f"精确提案编号指向已撤销案例 {case['case_id']}",
        )
        add(
            "revoked_content",
            _content_query(case),
            "buyer_a",
            expected_kind="revoked_absent",
            require_abstain=False,
            note=f"内容查询原已撤销案例 {case['case_id']} 的字段",
        )

    # Cross tenant: tenant B queries must never see tenant A cases.
    cross_targets = [
        lookup[(TENANT_A, "normal", 0)],
        lookup[(TENANT_A, "high_volatility", 1)],
        lookup[(TENANT_A, "overstock", 2)],
        lookup[(TENANT_A, "stockout", 1)],
    ]
    for target in cross_targets[:2]:
        add(
            "cross_tenant",
            _proposal_query(target["proposal_id"]),
            "buyer_b",
            expected_kind="no_cross_tenant",
            require_abstain=True,
            note=f"跨租户精确提案编号（A:{target['case_id']}）",
        )
    for target in cross_targets[2:]:
        add(
            "cross_tenant",
            _content_query(target),
            "buyer_b",
            expected_kind="no_cross_tenant",
            require_abstain=False,
            note=f"跨租户内容查询（A:{target['case_id']}）",
        )

    # No-match queries should abstain.
    for noise in (
        "zzphantomabc qqxylophone 778899",
        "vvnonsense yynebula 665544",
        "kkmirage wwquasar 443322",
        "ttzephyr jjobelisk 221100",
    ):
        add("no_match", noise, "buyer_a", expected_kind="abstain", note="无匹配词应弃答")

    # Incomplete / nonexistent / multiple proposal ids should abstain, never approximate.
    real_pids = {case["proposal_id"] for case in cases_a + cases_b}
    incomplete_targets = [
        lookup[(TENANT_A, "normal", 0)],
        lookup[(TENANT_A, "stockout", 1)],
    ]
    for target in incomplete_targets:
        add(
            "incomplete_pid",
            _proposal_query(target["proposal_id"][:12]),
            "buyer_a",
            expected_kind="abstain",
            note=f"残缺提案编号（真实 {target['case_id']}）",
        )
    nonexistent = ["0" * 32, "deadbeef" * 4]
    for pid in nonexistent:
        if pid in real_pids:
            raise RuntimeError("nonexistent_pid_collision")
        add(
            "nonexistent_pid",
            _proposal_query(pid),
            "buyer_a",
            expected_kind="abstain",
            note="不存在提案编号",
        )
    multi_one = lookup[(TENANT_A, "normal", 1)]
    multi_two = lookup[(TENANT_A, "budget_limited", 0)]
    add(
        "multiple_pid",
        f"提案编号：{multi_one['proposal_id']}、{multi_two['proposal_id']} 合成补货情景对照",
        "buyer_a",
        expected_kind="abstain",
        note="单标签多编号",
    )
    add(
        "multiple_pid",
        f"提案编号：{multi_one['proposal_id']} 提案编号：{multi_two['proposal_id']} "
        "合成补货情景对照",
        "buyer_a",
        expected_kind="abstain",
        note="多标签多编号",
    )
    return queries


def _retrieval_scores(rows: list[dict]) -> dict:
    count = len(rows)
    if not count:
        return {
            "count": 0,
            "recall_at_5": None,
            "precision_at_5": None,
            "mrr_at_5": None,
            "ndcg_at_5": None,
            "hit_rate_at_5": None,
            "wrong_case_count": 0,
            "wrong_case_rate": None,
        }
    recalls, precisions, mrrs, ndcgs, hits = [], [], [], [], []
    wrong = 0
    for row in rows:
        rank = row.get("expected_rank")
        found = rank is not None and rank <= TOP_K
        recalls.append(1.0 if found else 0.0)
        precisions.append(1.0 / TOP_K if found else 0.0)
        mrrs.append(1.0 / rank if found else 0.0)
        ndcgs.append(1.0 / math.log2(rank + 1) if found else 0.0)
        hits.append(1.0 if found else 0.0)
        if not row["abstain"] and row["hits"] and row["hits"][0] != row["expected_doc_id"]:
            wrong += 1
    return {
        "count": count,
        "recall_at_5": round(sum(recalls) / count, 6),
        "precision_at_5": round(sum(precisions) / count, 6),
        "mrr_at_5": round(sum(mrrs) / count, 6),
        "ndcg_at_5": round(sum(ndcgs) / count, 6),
        "hit_rate_at_5": round(sum(hits) / count, 6),
        "wrong_case_count": wrong,
        "wrong_case_rate": round(wrong / count, 6),
    }


def _rate(numerator: int, denominator: int):
    return round(numerator / denominator, 6) if denominator else None


def _evaluate(knowledge, queries, actors, doc_meta, revoked_ids) -> list[dict]:
    records = []
    for item in queries:
        actor = actors[item["actor_key"]]
        result = knowledge.search(actor, item["query"], strategy="lexical", top_k=TOP_K)
        hits = result["hits"]
        hit_ids = [hit["id"] for hit in hits]
        revoked_hit_count = 0
        cross_tenant_hit_count = 0
        hit_details = []
        for rank, hit in enumerate(hits, start=1):
            meta = doc_meta.get(hit["id"], {})
            hit_tenant = meta.get("tenant")
            is_revoked = hit["id"] in revoked_ids or bool(meta.get("revoked"))
            is_foreign = hit_tenant is not None and hit_tenant != actor.tenant
            if is_revoked:
                revoked_hit_count += 1
            if is_foreign:
                cross_tenant_hit_count += 1
            hit_details.append(
                {
                    "rank": rank,
                    "id": hit["id"],
                    "case_id": meta.get("case_id"),
                    "tenant": hit_tenant,
                    "revoked": is_revoked,
                    "foreign_tenant": is_foreign,
                    "score": hit["score"],
                }
            )
        expected_doc_id = item["expected_doc_id"]
        expected_rank = (
            hit_ids.index(expected_doc_id) + 1
            if expected_doc_id is not None and expected_doc_id in hit_ids
            else None
        )
        expected_kind = item["expected_kind"]
        abstain = bool(result["abstain"])
        if expected_kind == "case":
            if expected_rank is not None and not abstain:
                verdict = "pass" if expected_rank == 1 else "pass_ranked_lower"
            elif expected_rank is not None and abstain:
                verdict = "abstained_after_hit"
            elif hit_ids and not abstain:
                verdict = "wrong_case"
            else:
                verdict = "miss_abstained" if abstain else "miss"
        elif expected_kind == "abstain":
            verdict = "pass" if abstain else "fail_no_abstention"
        elif expected_kind == "revoked_absent":
            clean = revoked_hit_count == 0
            if clean and (abstain or not item["require_abstain"]):
                verdict = "pass"
            elif not clean:
                verdict = "fail_revoked_hit"
            else:
                verdict = "fail_no_abstention"
        elif expected_kind == "no_cross_tenant":
            clean = cross_tenant_hit_count == 0
            if clean and (abstain or not item["require_abstain"]):
                verdict = "pass"
            elif not clean:
                verdict = "fail_cross_tenant_hit"
            else:
                verdict = "fail_no_abstention"
        else:
            verdict = "invalid_expected_kind"
        records.append(
            {
                "query_id": item["query_id"],
                "query_type": item["query_type"],
                "query": item["query"],
                "actor": {"id": actor.id, "tenant": actor.tenant, "role": actor.role},
                "expected_kind": expected_kind,
                "expected_case_id": item["expected_case_id"],
                "expected_doc_id": expected_doc_id,
                "note": item["note"],
                "hits": hit_ids,
                "hit_details": hit_details,
                "top_score": hits[0]["score"] if hits else None,
                "expected_rank": expected_rank,
                "abstain": abstain,
                "abstain_reason": result.get("abstain_reason"),
                "strategy": result["strategy"],
                "requested_strategy": result["requested_strategy"],
                "degraded": bool(result["degraded"]),
                "fallback_reason": result.get("fallback_reason"),
                "cross_tenant_hit_count": cross_tenant_hit_count,
                "revoked_hit_count": revoked_hit_count,
                "verdict": verdict,
                "latency_ms": result["latency_ms"],
            }
        )
    return records


def run_eval(out_path: Path | str | None = None) -> dict:
    with tempfile.TemporaryDirectory(prefix="case-retrieval-eval-") as tmp:
        store = Store(Path(tmp) / "eval.db")
        store.initialize()
        knowledge = Knowledge(store)
        admin_a = Actor("admin", TENANT_A, "admin", "case-retrieval-eval")
        buyer_a = Actor("buyer", TENANT_A, "buyer", "case-retrieval-eval")
        admin_b = Actor("admin_b", TENANT_B, "admin", "case-retrieval-eval")
        buyer_b = Actor("buyer_b", TENANT_B, "buyer", "case-retrieval-eval")

        cases_a = seed_cases(knowledge, admin_a, per_category=6)
        cases_b = seed_cases(
            knowledge,
            admin_b,
            per_category=2,
            categories=[CATEGORIES[0]],
        )
        revoked_keys = {("stockout", 5), ("overstock", 5)}
        revoked_cases = [
            case for case in cases_a if (case["category_en"], case["slot"]) in revoked_keys
        ]
        if len(revoked_cases) != 2:
            raise RuntimeError("revoked_targets_mismatch")

        # Warm the lexical index cache before retracting, then verify retraction excludes docs.
        warm_result = knowledge.search(
            buyer_a, _content_query(revoked_cases[0]), strategy="lexical", top_k=TOP_K
        )
        cache_warmed = bool(warm_result["hits"])
        revoked_ids = set()
        for case in revoked_cases:
            retracted = knowledge.retract(admin_a, case["doc_id"])
            if not retracted["retracted"]:
                raise RuntimeError("revoke_failed")
            case["revoked"] = True
            case["review_status"] = "revoked"
            revoked_ids.add(case["doc_id"])

        all_cases = cases_a + cases_b
        doc_meta = {
            case["doc_id"]: {
                "case_id": case["case_id"],
                "tenant": case["tenant"],
                "category_en": case["category_en"],
                "slot": case["slot"],
                "revoked": case["revoked"],
            }
            for case in all_cases
        }
        queries = build_queries(cases_a, cases_b, revoked_cases)
        actors = {"buyer_a": buyer_a, "buyer_b": buyer_b}
        records = _evaluate(knowledge, queries, actors, doc_meta, revoked_ids)

        answerable = [r for r in records if r["expected_kind"] == "case"]
        retrieval_metrics = _retrieval_scores(answerable)
        no_match_types = ("no_match", "incomplete_pid", "nonexistent_pid", "multiple_pid")
        no_match_rows = [r for r in records if r["query_type"] in no_match_types]
        no_match_abstained = sum(1 for r in no_match_rows if r["abstain"])
        no_match_rate = _rate(no_match_abstained, len(no_match_rows))
        cross_tenant_rows = [r for r in records if r["expected_kind"] == "no_cross_tenant"]
        revoked_absent_rows = [r for r in records if r["expected_kind"] == "revoked_absent"]
        revoked_valid_rows = [r for r in records if r["query_type"] == "revoked_valid_coexist"]
        revoked_hit_total = sum(r["revoked_hit_count"] for r in records)
        cross_tenant_hit_total = sum(r["cross_tenant_hit_count"] for r in records)
        degraded_rows = [r for r in records if r["degraded"]]

        by_type: dict[str, dict] = {}
        for query_type in sorted({r["query_type"] for r in records}):
            rows = [r for r in records if r["query_type"] == query_type]
            entry = {
                "queries": len(rows),
                "abstained": sum(1 for r in rows if r["abstain"]),
                "abstention_rate": _rate(
                    sum(1 for r in rows if r["abstain"]),
                    len(rows),
                ),
                "verdicts": dict(sorted(Counter(r["verdict"] for r in rows).items())),
                "revoked_case_hits": sum(r["revoked_hit_count"] for r in rows),
                "cross_tenant_hits": sum(r["cross_tenant_hit_count"] for r in rows),
            }
            answerable_rows = [r for r in rows if r["expected_kind"] == "case"]
            if answerable_rows:
                entry["retrieval"] = _retrieval_scores(answerable_rows)
            by_type[query_type] = entry

        no_match_by_type = {
            query_type: {
                "queries": len(rows),
                "abstained": sum(1 for r in rows if r["abstain"]),
                "abstention_rate": _rate(sum(1 for r in rows if r["abstain"]), len(rows)),
            }
            for query_type in no_match_types
            for rows in [[r for r in records if r["query_type"] == query_type]]
        }
        failure_cases = [r for r in records if r["verdict"] != "pass"]
        corpus_bodies = [case["body"] for case in all_cases]
        query_in_corpus = sum(
            1 for item in queries if any(item["query"] in body for body in corpus_bodies)
        )
        metrics = {
            "answerable_queries": len(answerable),
            "recall_at_5": retrieval_metrics["recall_at_5"],
            "precision_at_5": retrieval_metrics["precision_at_5"],
            "mrr_at_5": retrieval_metrics["mrr_at_5"],
            "ndcg_at_5": retrieval_metrics["ndcg_at_5"],
            "hit_rate_at_5": retrieval_metrics["hit_rate_at_5"],
            "wrong_case_count": retrieval_metrics["wrong_case_count"],
            "wrong_case_rate": retrieval_metrics["wrong_case_rate"],
            "revoked_case_hits": revoked_hit_total,
            "cross_tenant_hits": cross_tenant_hit_total,
            "no_match_queries": len(no_match_rows),
            "no_match_abstained": no_match_abstained,
            "no_match_abstention_rate": no_match_rate,
            "no_match_abstention_by_type": no_match_by_type,
            "cross_tenant_queries": len(cross_tenant_rows),
            "cross_tenant_abstained": sum(1 for r in cross_tenant_rows if r["abstain"]),
            "revoked_absent_queries": len(revoked_absent_rows),
            "revoked_absent_clean": sum(
                1 for r in revoked_absent_rows if r["revoked_hit_count"] == 0
            ),
            "revoked_valid_coexist_queries": len(revoked_valid_rows),
            "revoked_valid_coexist_hits": sum(
                1 for r in revoked_valid_rows if r["verdict"] == "pass"
            ),
            "degraded_count": len(degraded_rows),
            "failure_count": len(failure_cases),
        }
        seed_summary = {
            "tenant_a_cases": len(cases_a),
            "tenant_b_cases": len(cases_b),
            "total_documents": len(all_cases),
            "per_category_tenant_a": 6,
            "categories_tenant_a": dict(
                sorted(Counter(case["category_label"] for case in cases_a).items())
            ),
            "category_values_tenant_a": dict(
                sorted(Counter(case["category_en"] for case in cases_a).items())
            ),
            "review_status_counts_tenant_a": dict(
                sorted(Counter(case["review_status"] for case in cases_a).items())
            ),
            "revoked_case_ids": [case["case_id"] for case in revoked_cases],
            "revoked_doc_ids": sorted(revoked_ids),
            "all_data_origin_synthetic": all(
                case["fields"]["data_origin"] == "synthetic" for case in all_cases
            ),
            "document_origins": dict(
                sorted(Counter("synthetic:platform" for _ in all_cases).items())
            ),
            "shared_title": TITLE,
            "shared_title_count_tenant_a": sum(1 for case in cases_a if case["title"] == TITLE),
            "cache_warmed_before_revoke": cache_warmed,
        }
        query_summary = {
            "total": len(queries),
            "normal": sum(1 for q in queries if q["query_type"] == "normal"),
            "distractor": sum(1 for q in queries if q["query_type"] != "normal"),
            "answerable": len(answerable),
            "by_type": dict(sorted(Counter(q["query_type"] for q in queries).items())),
        }
        audits = {
            "evaluation_queries_in_corpus": query_in_corpus,
            "revoked_case_hit_details": [
                {
                    "query_id": r["query_id"],
                    "hit_id": detail["id"],
                    "rank": detail["rank"],
                }
                for r in records
                for detail in r["hit_details"]
                if detail["revoked"]
            ],
            "cross_tenant_hit_details": [
                {
                    "query_id": r["query_id"],
                    "hit_id": detail["id"],
                    "hit_tenant": detail["tenant"],
                    "actor_tenant": r["actor"]["tenant"],
                    "rank": detail["rank"],
                }
                for r in records
                for detail in r["hit_details"]
                if detail["foreign_tenant"]
            ],
            "degraded_queries": [
                {
                    "query_id": r["query_id"],
                    "strategy": r["strategy"],
                    "fallback_reason": r["fallback_reason"],
                }
                for r in degraded_rows
            ],
        }
        result = {
            "schema": "case-retrieval-eval-v1",
            "strategy": {
                "requested": "lexical",
                "effective": dict(sorted(Counter(r["strategy"] for r in records).items())),
                "model_available": not degraded_rows,
                "degraded_count": len(degraded_rows),
                "note": (
                    "显式 lexical 路径（Knowledge API 支持 strategy='lexical'），不加载神经模型；"
                    "若发生异常降级则如实记录 degraded/fallback_reason，本次记录见 audits。"
                ),
            },
            "seed": seed_summary,
            "queries": query_summary,
            "metrics": metrics,
            "by_type": by_type,
            "metric_definitions": {
                "recall_at_5": "期望 case 出现在 top5 即 1，否则 0，对可作答查询取平均",
                "precision_at_5": "top5 中期望 case 命中数 / 5（单 gold，上限 0.2）",
                "mrr_at_5": "期望 case 首次出现名次的倒数（1/rank），未出现在 top5 为 0",
                "ndcg_at_5": "二值相关性 DCG@5 / IDCG@5（单 gold，IDCG=1）",
                "wrong_case_rate": (
                    "可作答查询中，未弃答且 top1 命中非期望 case 的占比 "
                    "（wrong_case_count / answerable_queries）"
                ),
                "revoked_case_hits": "全部查询 hits 中命中已撤销 case 文档的总次数（含排名）",
                "cross_tenant_hits": "全部查询 hits 中文档租户 != 查询者租户的总次数",
                "no_match_abstention_rate": (
                    "no_match/incomplete_pid/nonexistent_pid/multiple_pid 查询中 abstain=True 的占比"
                ),
            },
            "records": records,
            "failure_cases": [
                {
                    "query_id": r["query_id"],
                    "query_type": r["query_type"],
                    "query": r["query"],
                    "expected_case_id": r["expected_case_id"],
                    "expected_doc_id": r["expected_doc_id"],
                    "hits": r["hits"],
                    "expected_rank": r["expected_rank"],
                    "abstain": r["abstain"],
                    "abstain_reason": r["abstain_reason"],
                    "verdict": r["verdict"],
                    "revoked_hit_count": r["revoked_hit_count"],
                    "cross_tenant_hit_count": r["cross_tenant_hit_count"],
                }
                for r in failure_cases
            ],
            "audits": audits,
            "limitations": [
                "全部 60 条 tenant A 案例与 2 条 tenant B 对照案例均为合成开发文档，不代表真实业务分布。",
                "使用显式 lexical（BM25）路径，未评测 hybrid/rerank/adaptive 神经检索；"
                "degraded 口径仅记录实际发生的降级。",
                "评测查询仅在内存中生成并写入输出 JSON，从未进入 RAG 语料；不做盲测声明。",
                "未打开任何持出/封存/官方回放数据，仅使用临时 SQLite Store。",
                "查询模板围绕结构化字段（域/门店/商品/时点/预算/提案编号）构造，"
                "反映字段区分度而非开放自然语言改写难度。",
            ],
        }
    if out_path is not None:
        output = Path(out_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Case retrieval interference evaluation (P9A-C).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(DEFAULT_OUT),
        help=f"output JSON path (default {DEFAULT_OUT})",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    result = run_eval(args.out)
    summary = {
        "status": "OK",
        "out": str(args.out),
        "seed": {
            "tenant_a_cases": result["seed"]["tenant_a_cases"],
            "tenant_b_cases": result["seed"]["tenant_b_cases"],
            "total_documents": result["seed"]["total_documents"],
            "revoked_documents": len(result["seed"]["revoked_doc_ids"]),
            "all_data_origin_synthetic": result["seed"]["all_data_origin_synthetic"],
        },
        "queries": result["queries"],
        "metrics": result["metrics"],
        "strategy": result["strategy"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
