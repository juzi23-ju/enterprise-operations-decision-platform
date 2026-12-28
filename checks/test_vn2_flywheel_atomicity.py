"""Synthetic fault and concurrency regressions for case/RAG atomicity."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from checks.test_vn2_flywheel import request
from operations.security import Problem
from operations.vn2_flywheel import Vn2Flywheel


def verified_case(store, buyer, approver, admin):
    flywheel = Vn2Flywheel(store)
    case = flywheel.create_case(buyer, request(key="atomiccase"))
    flywheel.review(approver, case["case_id"], "approve")
    flywheel.verify(admin, case["case_id"])
    return flywheel, case["case_id"]


@pytest.mark.parametrize("transition", ["promote", "revoke"])
def test_case_and_document_rollback_together(
    store, buyer, approver, admin, monkeypatch, transition
):
    flywheel, case_id = verified_case(store, buyer, approver, admin)
    if transition == "revoke":
        flywheel.promote(admin, case_id)
    before = flywheel.get(admin, case_id)
    document_id = f"case_{case_id}"
    with store.connect() as db:
        original_document = db.execute(
            "SELECT * FROM documents WHERE tenant=? AND id=?", (admin.tenant, document_id)
        ).fetchone()
    action = "vn2.case.promoted" if transition == "promote" else "vn2.case.revoked"
    original_audit = store.audit

    def fail_case_audit(db, actor, event, object_id, detail=None):
        if event == action:
            raise RuntimeError("synthetic case audit failure")
        original_audit(db, actor, event, object_id, detail)

    monkeypatch.setattr(store, "audit", fail_case_audit)
    with pytest.raises(RuntimeError, match="synthetic case audit failure"):
        if transition == "promote":
            flywheel.promote(admin, case_id)
        else:
            flywheel.revoke(admin, case_id, "synthetic rollback check")
    after = flywheel.get(admin, case_id)
    assert after["status"] == before["status"]
    assert after["version"] == before["version"]
    assert after["history"] == before["history"]
    with store.connect() as db:
        document = db.execute(
            "SELECT * FROM documents WHERE tenant=? AND id=?", (admin.tenant, document_id)
        ).fetchone()
        audit = db.execute(
            "SELECT action FROM audit WHERE tenant=? AND object_id=?",
            (admin.tenant, document_id),
        ).fetchall()
    assert (dict(document) if document else None) == (
        dict(original_document) if original_document else None
    )
    expected = ["document_published"] if transition == "revoke" else []
    assert [row["action"] for row in audit] == expected


def test_competing_promotions_keep_winning_document(store, buyer, approver, admin, monkeypatch):
    flywheel, case_id = verified_case(store, buyer, approver, admin)
    rendezvous = threading.Barrier(2)
    original_document = flywheel._document

    def simultaneous_document(row, gate):
        # Before the fix both callers read verified and publish before CAS.
        # After the fix the write transaction serializes the callers.
        try:
            rendezvous.wait(timeout=0.5)
        except threading.BrokenBarrierError:
            pass
        return original_document(row, gate)

    monkeypatch.setattr(flywheel, "_document", simultaneous_document)

    def publish():
        try:
            return flywheel.promote(admin, case_id)["status"]
        except Problem as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: publish(), range(2)))
    assert sorted(outcomes) == ["invalid_case_transition", "published"]
    case = flywheel.get(admin, case_id)
    docs = flywheel.knowledge.documents(buyer)
    document = next(doc for doc in docs if doc["id"] == case["promotion"]["doc_id"])
    assert document["version"] == case["promotion"]["doc_version"] == 1
