import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from operations.governance import Governance
from operations.schemas import ProposalInput
from operations.security import Problem


def draft(store, buyer):
    return Governance(store).create(
        buyer, ProposalInput(turn_id="turn-1", idempotency_key="proposal-1")
    )


def test_confirmation_binding_replay_self_review_and_cross_tenant(store, buyer, approver, other):
    service = Governance(store)
    proposal = draft(store, buyer)
    ticket = service.challenge(buyer, proposal["id"])
    for actor, turn in ((replace(buyer, session="other"), "turn-1"), (buyer, "wrong")):
        with pytest.raises(Problem):
            service.confirm(actor, proposal["id"], ticket, turn)
    assert service.get(buyer, proposal["id"])["status"] == "draft"
    service.confirm(buyer, proposal["id"], ticket, "turn-1")
    with pytest.raises(Problem):
        service.confirm(buyer, proposal["id"], ticket, "turn-1")
    for actor in (replace(buyer, role="approver"), other):
        with pytest.raises(Problem):
            service.decide(actor, proposal["id"], "approve")
    result = service.decide(approver, proposal["id"], "approve")
    assert result["status"] == "simulated"
    assert result["action"] == "synthetic:no_op"


def test_expired_and_tampered_confirmation_zero_state_change(store, buyer):
    service = Governance(store)
    proposal = draft(store, buyer)
    ticket = service.challenge(buyer, proposal["id"])
    with store.connect(write=True) as db:
        db.execute("UPDATE confirmations SET expires=?", (time.time() - 1,))
    with pytest.raises(Problem):
        service.confirm(buyer, proposal["id"], ticket, "turn-1")
    ticket = service.challenge(buyer, proposal["id"])
    with store.connect(write=True) as db:
        db.execute("UPDATE proposals SET digest='tampered'")
    with pytest.raises(Problem):
        service.confirm(buyer, proposal["id"], ticket, "turn-1")
    assert service.get(buyer, proposal["id"])["status"] == "draft"


def test_proposal_idempotency_and_concurrent_decision(store, buyer, approver):
    service = Governance(store)
    proposal = draft(store, buyer)
    assert draft(store, buyer)["id"] == proposal["id"]
    with pytest.raises(Problem):
        service.create(buyer, ProposalInput(turn_id="different", idempotency_key="proposal-1"))
    ticket = service.challenge(buyer, proposal["id"])
    service.confirm(buyer, proposal["id"], ticket, "turn-1")

    def decide():
        try:
            service.decide(approver, proposal["id"], "approve")
            return "ok"
        except Problem:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: decide(), range(2))) == ["conflict", "ok"]
