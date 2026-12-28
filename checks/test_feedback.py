import json

import pytest

from operations.feedback import Feedback
from operations.knowledge import Knowledge
from operations.runtime import Runtime
from operations.schemas import FeedbackInput, RunInput
from operations.security import Problem
from operations.tools import Tools


def test_feedback_requires_independent_review_and_evaluation(store, buyer, admin, other):
    runtime = Runtime(store, Tools(Knowledge(store)))
    run = runtime.submit(buyer, RunInput(message="平台能力", idempotency_key="f"), start=False)
    runtime.execute(buyer, run["id"])
    feedback = Feedback(store)
    row = feedback.create(
        buyer, FeedbackInput(run_id=run["id"], rating="useful", note="contact test@example.com")
    )
    assert "test@example.com" not in json.dumps(row)
    with pytest.raises(Problem):
        feedback.export(admin, row["id"])
    with pytest.raises(Problem):
        feedback.review(buyer, row["id"], "approve")
    with pytest.raises(Problem):
        feedback.review(other, row["id"], "approve")
    feedback.review(admin, row["id"], "approve")
    with pytest.raises(Problem):
        feedback.export(admin, row["id"])
    assert feedback.evaluate(admin, row["id"])["evaluation"] == "passed"
    candidate = feedback.export(admin, row["id"])
    assert candidate["data_origin"] == "synthetic:platform"
    assert candidate["training_enabled"] is False
    assert "tenant" not in candidate
    runtime.close()


def test_feedback_rechecks_document_visibility(store, buyer, admin):
    from operations.schemas import Document

    kb = Knowledge(store)
    kb.put(
        admin,
        Document(
            id="PRIVATE", title="ZEBRA", body="private-feedback-text", roles=["buyer", "admin"]
        ),
    )
    runtime = Runtime(store, Tools(kb))
    run = runtime.submit(buyer, RunInput(message="ZEBRA", idempotency_key="private"), start=False)
    runtime.execute(buyer, run["id"])
    feedback = Feedback(store)
    row = feedback.create(buyer, FeedbackInput(run_id=run["id"], rating="useful"))
    kb.put(
        admin, Document(id="PRIVATE", title="ZEBRA", body="private-feedback-text", roles=["admin"])
    )
    assert "private-feedback-text" not in json.dumps(feedback.list(buyer))
    with pytest.raises(Problem):
        feedback.create(buyer, FeedbackInput(run_id=run["id"], rating="useful"))
    assert row["id"]
    runtime.close()


def test_degraded_feedback_redacts_revoked_evidence(store, buyer, admin):
    from operations.schemas import Document

    def failing_bundle():
        raise RuntimeError("missing local model")

    kb = Knowledge(store, bundle_factory=failing_bundle)
    kb.put(
        admin,
        Document(
            id="PRIVATE",
            title="ZEBRA",
            body="degraded-feedback-text",
            roles=["buyer", "admin"],
        ),
    )
    runtime = Runtime(store, Tools(kb))
    run = runtime.submit(
        buyer, RunInput(message="ZEBRA", idempotency_key="degraded-private"), start=False
    )
    runtime.execute(buyer, run["id"])
    result = json.loads(store.run(buyer, run["id"])["result"])
    assert result["citations"] == []
    assert "degraded-feedback-text" in result["answer"]
    tool_result = next(e for e in store.events(buyer, run["id"]) if e["kind"] == "tool_result")
    assert tool_result["payload"]["result"]["degraded"] is True
    feedback = Feedback(store)
    feedback.create(buyer, FeedbackInput(run_id=run["id"], rating="useful"))
    kb.put(
        admin,
        Document(
            id="PRIVATE",
            title="ZEBRA",
            body="degraded-feedback-text",
            roles=["admin"],
        ),
    )
    assert "degraded-feedback-text" not in json.dumps(feedback.list(buyer))
    with pytest.raises(Problem):
        feedback.create(buyer, FeedbackInput(run_id=run["id"], rating="useful"))
    runtime.close()
