import pytest

from operations.knowledge import Knowledge
from operations.schemas import Document
from operations.security import Problem


def test_roles_tenants_revisions_and_references(store, admin, buyer, other):
    kb = Knowledge(store)
    kb.put(admin, Document(id="d", title="审批规则", body="独立审批禁止自审", roles=["admin"]))
    assert not kb.search(buyer, "独立审批")["hits"]
    assert not kb.search(other, "独立审批")["hits"]
    result = kb.search(admin, "独立审批")
    assert result["hits"][0]["origin"] == "internal"
    hit = result["hits"][0]
    assert kb.verify(admin, hit)
    kb.put(admin, Document(id="d", title="审批规则", body="已修改审批规则", roles=["admin"]))
    assert not kb.verify(admin, hit)


def test_frozen_corpus_and_missing_model_degrade_explicitly(store, admin):
    kb = Knowledge(store, bundle_factory=lambda: (_ for _ in ()).throw(RuntimeError("missing")))
    kb.put(admin, Document(id="rule", title="规则", body="审批需要确认", roles=["admin"]))
    result = kb.search(admin, "审批", strategy="rerank")
    assert result["strategy"] == "lexical"
    assert result["requested_strategy"] == "rerank"
    assert result["degraded"] is True
    assert result["fallback_reason"]
    assert result["hits"]
    with pytest.raises(Problem):
        kb.put(admin, Document(id="frozen_eval_01", title="评测", body="冻结评测问题"))


def test_document_digest_detects_storage_tampering(store, admin):
    kb = Knowledge(store)
    kb.put(admin, Document(id="tamper", title="规则", body="可信正文", roles=["admin"]))
    with store.connect(write=True) as db:
        db.execute("UPDATE documents SET body='changed' WHERE tenant='A'")
    with pytest.raises(Problem) as exc:
        kb.search(admin, "规则")
    assert exc.value.code == "document_integrity_failed"


def test_index_reuse_requires_fresh_authorized_revision(store, admin, buyer, other):
    kb = Knowledge(store)
    kb.put(admin, Document(id="d", title="审批规则", body="独立审批", roles=["admin"]))
    first = kb.search(admin, "审批")["hits"]
    assert first
    key = (admin.tenant, admin.role)
    cached = kb._indexes[key]
    assert kb.search(admin, "审批")["hits"] == first
    assert kb._indexes[key] is cached
    assert not kb.search(other, "审批")["hits"]
    assert not kb.search(buyer, "审批")["hits"]
    kb.put(admin, Document(id="d", title="库存", body="运输", roles=["admin"]))
    assert not kb.search(admin, "审批")["hits"]
    assert kb._indexes[key] is not cached
    kb.retract(admin, "d")
    assert key not in kb._indexes
    assert not kb.search(admin, "库存")["hits"]
