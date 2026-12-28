import contextlib

import pytest

import operations.knowledge as knowledge_module
from operations.knowledge import ABSTAIN_THRESHOLDS, Knowledge
from operations.schemas import Document
from operations.security import Problem


class FakeBundle:
    """Deterministic in-memory stand-in for the pinned local ONNX bundle."""

    fingerprint = "fake"

    @contextlib.contextmanager
    def slot(self):
        yield

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, query):
        return [1.0, 0.0]

    def rerank(self, query, documents):
        return sorted(
            [(document["id"], 0.9) for document in documents],
            key=lambda row: (-row[1], row[0]),
        )


def _failing_bundle():
    raise RuntimeError("missing local model")


def test_search_contract_citation_and_verify(store, admin):
    kb = Knowledge(store)
    kb.put(
        admin,
        Document(
            id="rule-1",
            title="独立审批规则",
            body="独立审批禁止自审，审批需要确认。",
            roles=["buyer", "approver", "admin"],
        ),
    )
    result = kb.search(admin, "独立审批")
    assert result["evidence_only"] is True
    assert result["requested_strategy"] == "lexical"
    assert result["strategy"] == "lexical"
    assert result["degraded"] is False
    assert result["fallback_reason"] is None
    assert isinstance(result["abstain"], bool)
    assert result["abstain_reason"] is None
    assert result["degraded_abstained"] is False
    assert isinstance(result["latency_ms"], (int, float))
    hit = result["hits"][0]
    for key in ("id", "title", "body", "origin", "version", "digest", "score", "citation"):
        assert key in hit
    assert hit["origin"] == "internal"
    assert hit["citation"] == {
        "id": hit["id"],
        "version": hit["version"],
        "digest": hit["digest"],
    }
    assert kb.verify(admin, hit["citation"])
    assert kb.verify(admin, hit)
    kb.put(
        admin,
        Document(
            id="rule-1",
            title="独立审批规则",
            body="独立审批禁止自审，审批需要确认（修订版）。",
            roles=["buyer", "approver", "admin"],
        ),
    )
    assert not kb.verify(admin, hit["citation"])


def test_role_and_tenant_isolation(store, admin, buyer, other):
    kb = Knowledge(store)
    kb.put(
        admin, Document(id="priv", title="审批规则", body="仅管理员可见审批条款", roles=["admin"])
    )
    kb.put(admin, Document(id="pub", title="补货规则", body="补货覆盖期条款", roles=["buyer"]))
    assert {doc["id"] for doc in kb.documents(admin)} == {"priv"}
    assert {doc["id"] for doc in kb.documents(buyer)} == {"pub"}
    assert {doc["id"] for doc in kb.documents(other)} == set()
    assert not kb.search(buyer, "审批")["hits"]
    assert not kb.search(other, "补货")["hits"]
    assert not kb.search(admin, "补货")["hits"]


def test_more_than_200_authorized_documents_are_not_truncated(store, admin, buyer):
    kb = Knowledge(store)
    for index in range(205):
        kb.put(
            admin,
            Document(
                id=f"doc-{index:03d}",
                title=f"规则条目{index:03d}",
                body=f"通用补货条款 zz{index:03d} 覆盖期与安全库存说明",
                roles=["buyer", "admin"],
            ),
        )
    documents = kb.documents(buyer)
    assert len(documents) == 205
    assert "doc-204" in {doc["id"] for doc in documents}
    result = kb.search(buyer, "zz204")
    assert result["hits"]
    assert result["hits"][0]["id"] == "doc-204"


def test_documents_overflow_fails_loudly(store, admin, buyer, monkeypatch):
    monkeypatch.setattr(knowledge_module, "DOCUMENT_LIMIT", 2)
    kb = Knowledge(store)
    for index in range(3):
        kb.put(
            admin,
            Document(
                id=f"cap-{index}",
                title="容量规则",
                body=f"容量测试正文 {index}",
                roles=["buyer", "admin"],
            ),
        )
    with pytest.raises(Problem) as exc:
        kb.documents(buyer)
    assert exc.value.status == 503
    assert exc.value.code == "corpus_too_large"


@pytest.mark.parametrize(
    "marker",
    [
        "gold_doc_ids",
        "GOLD_ANSWER",
        "retrieval-queries",
        "abstention-queries",
        "eval_demand",
        "sealed/eval_demand_long.csv",
        "封存需求",
    ],
)
def test_put_rejects_evaluation_material_in_title_or_body(store, admin, marker):
    kb = Knowledge(store)
    for title, body in (
        ("普通规则", f"正文包含 {marker} 标记"),
        (f"标题包含 {marker}", "普通正文"),
    ):
        with pytest.raises(Problem) as exc:
            kb.put(admin, Document(id="guard-doc", title=title, body=body, roles=["admin"]))
        assert exc.value.status == 422
        assert exc.value.code == "evaluation_material_forbidden"


@pytest.mark.parametrize("identifier", ["eval_rule", "benchmark-1", "frozen_rule", "gold-doc"])
def test_put_rejects_evaluation_material_in_id(store, admin, identifier):
    kb = Knowledge(store)
    with pytest.raises(Problem) as exc:
        kb.put(admin, Document(id=identifier, title="规则", body="普通规则正文", roles=["admin"]))
    assert exc.value.status == 422
    assert exc.value.code == "evaluation_material_forbidden"


def test_put_requires_admin_and_roles(store, admin, buyer):
    kb = Knowledge(store)
    with pytest.raises(Problem) as exc:
        kb.put(buyer, Document(id="role-test", title="规则", body="正文", roles=["buyer"]))
    assert exc.value.status == 403
    with pytest.raises(Problem) as exc:
        kb.put(admin, Document(id="no-roles", title="规则", body="正文", roles=[]))
    assert exc.value.status == 422
    assert exc.value.code == "document_roles_required"


def test_missing_model_degrades_to_lexical_with_flags(store, admin):
    kb = Knowledge(store, bundle_factory=_failing_bundle)
    for identifier in ("tie-a", "tie-b"):
        kb.put(
            admin,
            Document(
                id=identifier,
                title="补货规则",
                body="补货规则与安全库存覆盖期说明",
                roles=["admin"],
            ),
        )
    for strategy in ("hybrid", "rerank", "adaptive"):
        result = kb.search(admin, "补货规则", strategy=strategy, top_k=5)
        assert result["degraded"] is True
        assert isinstance(result["fallback_reason"], str)
        assert result["fallback_reason"]
        assert result["strategy"] == "lexical"
        assert result["requested_strategy"] == strategy
        assert result["evidence_only"] is True
        # P5B degraded contract: forced abstention with explicit semantics.
        assert result["abstain"] is True
        assert result["degraded_abstained"] is True
        assert result["abstain_reason"] == "degraded_fallback"
        # Retrieval recall is not broken: lexical hits remain as evidence.
        assert result["hits"]
        assert result["hits"][0]["id"] in {"tie-a", "tie-b"}


def test_degraded_path_abstains_out_of_scope_and_keeps_in_scope_recall(store, admin, buyer):
    kb = Knowledge(store, bundle_factory=_failing_bundle)
    kb.put(
        admin,
        Document(
            id="replenish-rule",
            title="补货安全库存规则",
            body="补货需要结合安全库存与覆盖期计算，缺货与在途需分别核对。",
            roles=["buyer", "admin"],
        ),
    )
    kb.put(
        admin,
        Document(
            id="travel-rule",
            title="差旅报销规范",
            body="差旅报销需要提交发票和审批单。",
            roles=["buyer", "admin"],
        ),
    )
    # Out-of-scope query that still shares tokens with the corpus: under a raw
    # BM25 threshold this would be returned as a hard answer; degraded must abstain.
    out_of_scope = kb.search(buyer, "差旅报销 量子纠缠 火星殖民", strategy="rerank", top_k=3)
    assert out_of_scope["degraded"] is True
    assert out_of_scope["degraded_abstained"] is True
    assert out_of_scope["abstain"] is True
    assert out_of_scope["abstain_reason"] == "degraded_fallback"
    assert out_of_scope["strategy"] == "lexical"
    # In-scope query: recall is preserved (relevant lexical hit returned) even
    # though the degraded response is explicitly marked abstained.
    in_scope = kb.search(buyer, "补货 安全库存 覆盖期", strategy="rerank", top_k=3)
    assert in_scope["degraded"] is True
    assert in_scope["degraded_abstained"] is True
    assert in_scope["abstain"] is True
    assert in_scope["abstain_reason"] == "degraded_fallback"
    assert in_scope["hits"]
    assert in_scope["hits"][0]["id"] == "replenish-rule"


def test_fake_bundle_runs_neural_strategies_without_degradation(store, admin):
    kb = Knowledge(store, bundle_factory=FakeBundle)
    for identifier in ("tie-a", "tie-b"):
        kb.put(
            admin,
            Document(
                id=identifier,
                title="补货规则",
                body="补货规则与安全库存覆盖期说明",
                roles=["admin"],
            ),
        )
    expected = {"hybrid": "hybrid", "rerank": "rerank", "adaptive": "rerank"}
    for strategy, actual in expected.items():
        result = kb.search(admin, "补货规则", strategy=strategy, top_k=5)
        assert result["degraded"] is False
        assert result["fallback_reason"] is None
        assert result["strategy"] == actual
        assert result["requested_strategy"] == strategy
        assert result["abstain"] is False
        assert result["hits"]


def test_abstain_irrelevant_and_low_confidence_keeps_hits(store, admin, buyer, monkeypatch):
    kb = Knowledge(store)
    kb.put(
        admin,
        Document(
            id="safe-stock",
            title="安全库存规则",
            body="安全库存与覆盖期说明",
            roles=["buyer", "admin"],
        ),
    )
    normal = kb.search(buyer, "安全库存")
    assert normal["hits"]
    assert normal["abstain"] is False
    assert normal["abstain_reason"] is None
    assert normal["degraded_abstained"] is False
    irrelevant = kb.search(buyer, "量子纠缠")
    assert irrelevant["hits"] == []
    assert irrelevant["abstain"] is True
    assert irrelevant["abstain_reason"] == "no_hits"
    assert "lexical" in ABSTAIN_THRESHOLDS
    monkeypatch.setitem(knowledge_module.ABSTAIN_THRESHOLDS, "lexical", 10**9)
    low = kb.search(buyer, "安全库存")
    assert low["hits"]
    assert low["abstain"] is True
    assert low["abstain_reason"] == "below_threshold"
    assert low["degraded_abstained"] is False


def test_derived_vn2_origin_can_be_ingested_and_searched(store, admin, buyer):
    kb = Knowledge(store)
    document = Document(
        id="CARD-S01-P01",
        title="店品历史档案",
        body="门店 S01 产品 P01 周均销量 2.5 件，缺货周占比 11%。",
        origin="derived:vn2",
        roles=["buyer", "approver", "admin"],
    )
    assert kb.put(admin, document)["version"] == 1
    result = kb.search(buyer, "店品历史档案 周均销量")
    assert result["hits"]
    assert result["hits"][0]["id"] == "CARD-S01-P01"
    assert result["hits"][0]["origin"] == "derived:vn2"


def test_invalid_search_options_and_empty_query(store, admin):
    kb = Knowledge(store)
    kb.put(admin, Document(id="rule", title="补货规则", body="补货覆盖期规则", roles=["admin"]))
    for strategy in ("bogus", "dense_local", ""):
        with pytest.raises(Problem) as exc:
            kb.search(admin, "补货", strategy=strategy)
        assert exc.value.status == 422
        assert exc.value.code == "invalid_search_options"
    for top_k in (0, 11, True, "3"):
        with pytest.raises(Problem) as exc:
            kb.search(admin, "补货", top_k=top_k)
        assert exc.value.status == 422
        assert exc.value.code == "invalid_search_options"
    for query in ("", "   ", "??!!"):
        with pytest.raises(Problem) as exc:
            kb.search(admin, query)
        assert exc.value.status == 422
        assert exc.value.code == "empty_search_terms"


def test_adaptive_lexical_path_does_not_touch_model(store, admin):
    kb = Knowledge(store, bundle_factory=_failing_bundle)
    kb.put(
        admin,
        Document(
            id="solo",
            title="独立审批规则",
            body="独立审批禁止自审",
            roles=["admin"],
        ),
    )
    result = kb.search(admin, "独立审批", strategy="adaptive")
    assert result["strategy"] == "lexical"
    assert result["requested_strategy"] == "adaptive"
    assert result["degraded"] is False
    assert result["fallback_reason"] is None
    assert result["hits"]
