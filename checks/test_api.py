import json
import time

import pytest
from fastapi.testclient import TestClient

from operations.main import create_app
from operations.security import issue_session


@pytest.fixture
def client(store):
    with TestClient(create_app(store=store)) as value:
        yield value


def login(client, store, who="buyer"):
    value = issue_session(store, who)
    response = client.post("/api/auth/login", json={"credential": value}, headers={"X-Ops-UI": "1"})
    assert response.status_code == 200
    assert "httponly" in response.headers["set-cookie"].lower()
    return {"X-Ops-UI": "1"}


def test_api_auth_csrf_and_validation_do_not_echo_secrets(client, store):
    assert client.get("/api/tools").status_code == 401
    assert client.get("/health/ready").status_code == 200
    headers = login(client, store)
    assert client.get("/api/auth/me").json()["tenant"] == "A"
    assert client.post("/api/runs", json={}).status_code == 403
    response = client.post(
        "/api/runs", json={"message": "sk-notarealkey123", "unexpected": "private"}, headers=headers
    )
    assert response.status_code == 422
    assert "sk-notarealkey123" not in response.text
    assert (
        client.post(
            "/api/runs", json={}, headers={**headers, "Origin": "https://evil.invalid"}
        ).status_code
        == 403
    )


def test_run_events_conversation_and_unknown_business_endpoints(client, store):
    headers = login(client, store)
    response = client.post(
        "/api/runs", json={"message": "平台能力", "idempotency_key": "api"}, headers=headers
    )
    assert response.status_code == 202
    run = response.json()
    for _ in range(100):
        row = client.get("/api/runs/" + run["id"]).json()
        if row["status"] not in ("queued", "running"):
            break
        time.sleep(0.01)
    assert row["status"] == "completed"
    events = client.get(f"/api/runs/{run['id']}/events?after=0")
    assert "event: completed" in events.text
    assert "event: tool_result" in events.text
    assert client.get(f"/api/runs/{run['id']}/events?after=-1").status_code == 422
    assert client.get(f"/api/runs/{run['id']}/events?after=999999").status_code == 422
    assert client.get("/api/conversations").json()[0]["id"] == run["conversation_id"]
    assert client.post("/warehouse/preview", json={}, headers=headers).status_code in (404, 405)
    assert all(tool["risk"] == "read" for tool in client.get("/api/tools").json())


def test_synthetic_governance_through_http(client, store):
    headers = login(client, store)
    row = client.post(
        "/api/proposals", json={"turn_id": "t", "idempotency_key": "p"}, headers=headers
    ).json()
    ticket = client.post(f"/api/proposals/{row['id']}/challenge", headers=headers).json()
    response = client.post(
        f"/api/proposals/{row['id']}/confirm",
        headers=headers,
        json={"confirmation": ticket["confirmation"], "turn_id": "t"},
    )
    assert response.json()["status"] == "pending"
    assert "confirmation" not in json.dumps(client.get("/api/proposals").json())
    login(client, store, "approver")
    response = client.post(
        f"/api/proposals/{row['id']}/decision", headers=headers, json={"decision": "approve"}
    )
    assert response.json()["status"] == "simulated"


def test_revoked_evidence_hidden_from_run_and_event_reads(client, store, admin):
    from operations.schemas import Document

    kb = client.app.state.knowledge
    kb.put(
        admin, Document(id="PRIVATE", title="ZEBRA", body="revoked-private-body", roles=["buyer"])
    )
    headers = login(client, store)
    row = client.post(
        "/api/runs", json={"message": "ZEBRA", "idempotency_key": "revoked"}, headers=headers
    ).json()
    for _ in range(1000):  # XiaoZ: rerank default, first call loads local models
        result = client.get("/api/runs/" + row["id"]).json()
        if result["status"] == "completed":
            break
        time.sleep(0.01)
    assert "revoked-private-body" in json.dumps(result)
    kb.put(
        admin, Document(id="PRIVATE", title="ZEBRA", body="revoked-private-body", roles=["admin"])
    )
    assert "revoked-private-body" not in client.get("/api/runs/" + row["id"]).text
    assert "revoked-private-body" not in client.get("/api/runs/" + row["id"] + "/events").text
