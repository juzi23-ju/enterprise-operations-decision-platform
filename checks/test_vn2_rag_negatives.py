"""RAG boundary and negative tests for the frozen Knowledge contract."""

import pytest

from operations.knowledge import Knowledge
from operations.schemas import Document
from operations.security import Problem


def _broken_bundle_factory(*_args, **_kwargs):
    raise RuntimeError("embedding/reranker bundle unavailable")


def test_ingest_guard_rejects_content_markers_and_forbidden_ids(store, admin):
    kb = Knowledge(store)
    content_cases = [
        ("gold_doc_ids", {"id": "guard-1", "title": "gold_doc_ids 清单", "body": "普通正文。"}),
        (
            "gold_answer",
            {"id": "guard-2", "title": "普通标题", "body": "标准答案 gold_answer 不允许入库。"},
        ),
        (
            "retrieval-queries",
            {"id": "guard-3", "title": "普通标题", "body": "包含 retrieval-queries 标记的文本。"},
        ),
        ("eval_demand", {"id": "guard-4", "title": "eval_demand 说明", "body": "普通正文。"}),
        ("sealed", {"id": "guard-5", "title": "普通标题", "body": "sealed 封存材料不得入库。"}),
    ]
    for marker, payload in content_cases:
        with pytest.raises(Problem) as exc:
            kb.put(admin, Document(origin="internal", roles=["admin"], **payload))
        assert exc.value.status == 422, marker
        assert exc.value.code == "evaluation_material_forbidden", marker

    for doc_id in ("eval-doc", "benchmark-doc", "frozen-doc", "gold-doc"):
        with pytest.raises(Problem) as exc:
            kb.put(
                admin,
                Document(
                    id=doc_id,
                    title="普通标题",
                    body="普通正文。",
                    origin="internal",
                    roles=["admin"],
                ),
            )
        assert exc.value.status == 422, doc_id
        assert exc.value.code == "evaluation_material_forbidden", doc_id


def test_put_rejects_empty_roles(store, admin):
    kb = Knowledge(store)
    with pytest.raises(Problem) as exc:
        kb.put(
            admin,
            Document(id="empty-roles", title="空角色文档", body="缺少角色列表。", roles=[]),
        )
    assert exc.value.status == 422


def test_put_requires_admin_actor(store, buyer, approver):
    kb = Knowledge(store)
    for actor in (buyer, approver):
        with pytest.raises(Problem) as exc:
            kb.put(
                actor,
                Document(
                    id=f"forbidden-{actor.role}",
                    title="越权写入",
                    body="非管理员尝试写入。",
                    roles=["buyer"],
                ),
            )
        assert exc.value.status == 403


@pytest.mark.parametrize("strategy", ["hybrid", "rerank"])
def test_model_unavailable_degrades_to_lexical(store, admin, buyer, strategy):
    kb = Knowledge(store, bundle_factory=_broken_bundle_factory)
    kb.put(
        admin,
        Document(
            id="travel-policy",
            title="差旅报销规范",
            body="差旅报销需要提交发票和审批单。",
            origin="internal",
            roles=["buyer", "admin"],
        ),
    )

    result = kb.search(buyer, "差旅报销 发票 审批单", strategy=strategy, top_k=3)

    assert result["degraded"] is True
    assert result["fallback_reason"]
    assert result["strategy"] == "lexical"
    assert result["requested_strategy"] == strategy
    # P5B: degraded fallback must not masquerade as a confident answer. It is
    # explicitly forced to abstain while still returning lexical hits as
    # evidence, so callers can distinguish degraded_abstained from a normal answer.
    assert result["abstain"] is True
    assert result["abstain_reason"] == "degraded_fallback"
    assert result["degraded_abstained"] is True
    assert result["hits"]
    assert result["hits"][0]["id"] == "travel-policy"


def test_degraded_out_of_scope_query_abstains_instead_of_hard_answer(store, admin, buyer):
    kb = Knowledge(
        store,
        bundle_factory=lambda: (_ for _ in ()).throw(RuntimeError("missing reranker")),
    )
    kb.put(
        admin,
        Document(
            id="travel-policy",
            title="差旅报销规范",
            body="差旅报销需要提交发票和审批单。",
            origin="internal",
            roles=["buyer", "admin"],
        ),
    )
    # Shares tokens with the corpus (so raw BM25 returns a hit) but is out of scope.
    result = kb.search(buyer, "差旅报销 量子纠缠 火星殖民", strategy="rerank", top_k=3)

    assert result["degraded"] is True
    assert result["abstain"] is True
    assert result["abstain_reason"] == "degraded_fallback"
    assert result["degraded_abstained"] is True
    # Hits are evidence only and explicitly still marked abstained.
    assert result["hits"]
    assert result["hits"][0]["id"] == "travel-policy"


def test_unrelated_query_abstains(store, admin, buyer):
    kb = Knowledge(store)
    kb.put(
        admin,
        Document(
            id="travel-policy",
            title="差旅报销规范",
            body="差旅报销需要提交发票和审批单。",
            origin="internal",
            roles=["buyer", "admin"],
        ),
    )

    result = kb.search(buyer, "海洋潮汐观测记录", strategy="lexical", top_k=3)

    assert result["abstain"] is True


def test_role_isolation_hides_admin_only_documents(store, admin, buyer, approver):
    kb = Knowledge(store)
    kb.put(
        admin,
        Document(
            id="admin-only",
            title="管理员审批规则",
            body="仅管理员可见的审批规则：独立审批禁止自审。",
            origin="internal",
            roles=["admin"],
        ),
    )

    for actor in (buyer, approver):
        result = kb.search(actor, "管理员 审批规则 独立审批", strategy="lexical", top_k=3)
        assert result["hits"] == []
        assert result["abstain"] is True

    own = kb.search(admin, "管理员 审批规则 独立审批", strategy="lexical", top_k=3)
    assert own["hits"]
    assert own["hits"][0]["id"] == "admin-only"


def test_cross_tenant_isolation(store, admin, other):
    kb = Knowledge(store)
    kb.put(
        admin,
        Document(
            id="tenant-a-travel",
            title="甲租户差旅制度",
            body="甲租户的差旅报销制度仅限本租户差旅使用。",
            origin="internal",
            roles=["admin", "buyer"],
        ),
    )
    kb.put(
        other,
        Document(
            id="tenant-b-purchase",
            title="乙租户采购制度",
            body="乙租户的采购审批制度仅限本租户采购使用。",
            origin="internal",
            roles=["admin", "buyer"],
        ),
    )

    outside = kb.search(other, "甲租户 差旅报销 制度", strategy="lexical", top_k=3)
    assert "tenant-a-travel" not in [h["id"] for h in outside["hits"]]

    reverse = kb.search(admin, "乙租户 采购审批 制度", strategy="lexical", top_k=3)
    assert "tenant-b-purchase" not in [h["id"] for h in reverse["hits"]]

    inside_a = kb.search(admin, "甲租户 差旅报销 制度", strategy="lexical", top_k=3)
    assert inside_a["hits"]
    assert inside_a["hits"][0]["id"] == "tenant-a-travel"

    inside_b = kb.search(other, "乙租户 采购审批 制度", strategy="lexical", top_k=3)
    assert inside_b["hits"]
    assert inside_b["hits"][0]["id"] == "tenant-b-purchase"


def test_derived_vn2_document_roundtrip_and_citation_fields(store, admin, buyer):
    kb = Knowledge(store)
    kb.put(
        admin,
        Document(
            id="vn2-derived-note",
            title="VN2 库存口径说明",
            body="VN2 库存周转率为派生指标，口径来自 VN2 只读数据。",
            origin="derived:vn2",
            roles=["buyer", "admin"],
        ),
    )

    result = kb.search(buyer, "VN2 库存周转率 口径", strategy="lexical", top_k=3)

    for key in (
        "hits",
        "abstain",
        "degraded",
        "fallback_reason",
        "strategy",
        "requested_strategy",
        "evidence_only",
        "latency_ms",
    ):
        assert key in result

    assert result["abstain"] is False
    assert result["degraded"] is False
    assert result["strategy"] == "lexical"
    assert result["requested_strategy"] == "lexical"
    assert result["evidence_only"] is True
    assert isinstance(result["latency_ms"], (int, float))
    assert result["latency_ms"] >= 0

    assert result["hits"]
    hit = result["hits"][0]
    assert hit["id"] == "vn2-derived-note"
    assert hit["title"] == "VN2 库存口径说明"
    assert "派生指标" in hit["body"]
    assert hit["origin"] == "derived:vn2"

    for key in ("id", "title", "body", "origin", "version", "digest", "score", "citation"):
        assert key in hit
    assert isinstance(hit["score"], (int, float))

    citation = hit["citation"]
    assert set(citation) == {"id", "version", "digest"}
    assert citation["id"] == hit["id"]
    assert citation["version"] == hit["version"]
    assert citation["digest"] == hit["digest"]


def test_invalid_search_params_rejected(store, admin):
    kb = Knowledge(store)
    for kwargs in ({"top_k": 0}, {"top_k": 11}, {"top_k": -1}, {"strategy": "bogus"}):
        with pytest.raises(Problem) as exc:
            kb.search(admin, "审批", **kwargs)
        assert exc.value.status == 422, kwargs


def test_empty_query_rejected(store, admin):
    kb = Knowledge(store)
    with pytest.raises(Problem) as exc:
        kb.search(admin, "")
    assert exc.value.status == 422
