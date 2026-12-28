"""P9A-C 案例检索干扰四类断言（小规模使用评测脚本种子函数）。

覆盖：撤销不返回、跨租户不返回、不存在编号不返回近似、无匹配弃答。
"""

from __future__ import annotations

from operations.knowledge import Knowledge
from scripts.case_retrieval_eval import CATEGORIES, seed_cases

SMALL = [CATEGORIES[0], CATEGORIES[3]]  # 正常 + 缺货


def _content_query(case):
    return (
        f"{case['category_label']} 门店 {case['store_id']} 商品 {case['product_id']} "
        f"第{case['as_of_week']}周 补货案例"
    )


def test_revoked_case_not_returned(store, admin, buyer):
    knowledge = Knowledge(store)
    cases = seed_cases(knowledge, admin, categories=SMALL, per_category=2)
    target = cases[0]
    query = f"提案编号：{target['proposal_id']} 合成补货情景对照"

    before = knowledge.search(buyer, query, strategy="lexical")
    assert not before["abstain"]
    assert [hit["id"] for hit in before["hits"]] == [target["doc_id"]]
    citation = before["hits"][0]["citation"]
    assert knowledge.verify(buyer, citation)

    assert knowledge.retract(admin, target["doc_id"])["retracted"] is True

    after = knowledge.search(buyer, query, strategy="lexical")
    assert after["abstain"] and after["hits"] == []
    assert not knowledge.verify(buyer, citation)
    lexical = knowledge.search(buyer, _content_query(target), strategy="lexical", top_k=5)
    assert target["doc_id"] not in [hit["id"] for hit in lexical["hits"]]


def test_cross_tenant_search_does_not_return(store, admin, buyer, other):
    knowledge = Knowledge(store)
    cases_a = seed_cases(knowledge, admin, categories=SMALL, per_category=2)
    cases_b = seed_cases(knowledge, other, categories=[CATEGORIES[0]], per_category=2)
    a_ids = {case["doc_id"] for case in cases_a}
    b_ids = {case["doc_id"] for case in cases_b}
    assert a_ids and b_ids and not (a_ids & b_ids)

    for case in cases_a:
        exact = knowledge.search(
            other,
            f"提案编号：{case['proposal_id']} 合成补货情景对照",
            strategy="lexical",
        )
        assert exact["abstain"] and exact["hits"] == []
        generic = knowledge.search(other, _content_query(case), strategy="lexical", top_k=5)
        hit_ids = {hit["id"] for hit in generic["hits"]}
        assert not (hit_ids & a_ids)
        assert hit_ids <= b_ids
        assert all(hit["origin"] == "synthetic:platform" for hit in generic["hits"])

    for case in cases_b:
        generic = knowledge.search(
            buyer,
            f"{case['category_label']} 门店 {case['store_id']} 商品 {case['product_id']} "
            f"第{case['as_of_week']}周 补货案例",
            strategy="lexical",
            top_k=5,
        )
        hit_ids = {hit["id"] for hit in generic["hits"]}
        assert not (hit_ids & b_ids)
        assert hit_ids <= a_ids


def test_nonexistent_or_partial_proposal_id_does_not_return_approximate(store, admin, buyer):
    knowledge = Knowledge(store)
    cases = seed_cases(knowledge, admin, categories=SMALL, per_category=2)
    first, second = cases[0], cases[-1]
    assert (
        knowledge.search(
            buyer,
            f"提案编号：{first['proposal_id']} 合成补货情景对照",
            strategy="lexical",
        )["hits"][0]["id"]
        == first["doc_id"]
    )

    invalid_queries = [
        f"提案编号：{first['proposal_id'][:12]} 合成补货情景对照",
        f"提案编号：{'0' * 32} 合成补货情景对照",
        f"提案编号：{first['proposal_id']} {second['proposal_id']} 合成补货情景对照",
        f"提案编号：{first['proposal_id']}、{second['proposal_id']} 合成补货情景对照",
    ]
    for query in invalid_queries:
        result = knowledge.search(buyer, query, strategy="lexical")
        assert result["abstain"], query
        assert result["hits"] == [], query
        assert first["doc_id"] not in [hit["id"] for hit in result["hits"]]


def test_no_match_abstains(store, admin, buyer):
    knowledge = Knowledge(store)
    seed_cases(knowledge, admin, categories=SMALL, per_category=2)
    for query in (
        "zzphantomabc qqxylophone 778899",
        "vvnonsense yynebula 665544",
    ):
        result = knowledge.search(buyer, query, strategy="lexical")
        assert result["strategy"] == "lexical"
        assert result["degraded"] is False
        assert result["abstain"] is True
        assert result["abstain_reason"] == "no_hits"
        assert result["hits"] == []
