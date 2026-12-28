import json

import httpx
import pytest
from fastapi.testclient import TestClient

from operations.main import create_app
from operations.security import issue_session, resolve_session

CONFIG = {
    "name": "百炼 1214",
    "model": "deepseek-v4.1-flash-1214",
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "api_key_source": "env",
    "api_key_env": "BAILIAN_API_KEY",
}


def login(client, store, user):
    client.cookies.clear()
    client.post(
        "/api/auth/login",
        json={"credential": issue_session(store, user)},
        headers={"X-Ops-UI": "1"},
    )
    return {"X-Ops-UI": "1"}


@pytest.fixture
def client(store, monkeypatch):
    from operations import model_connections

    rows = {}

    def bridge(action, owner, payload=None):
        if action == "list":
            return {
                "connections": list(rows.get(owner, {}).values()),
                "env_variables": [{"name": "BAILIAN_API_KEY", "base_url": CONFIG["base_url"]}],
            }
        if action == "save":
            value = {**payload, "id": payload.get("id") or "connection-1", "has_key": True}
            rows.setdefault(owner, {})[value["id"]] = value
            return value
        value = rows[owner][payload["id"]]
        if action == "test":
            return {
                "ok": True,
                "model_found": True,
                "status": 200,
                "models_count": 1,
                "message": "connected",
            }
        return value

    monkeypatch.setattr(model_connections, "bridge", bridge)
    with TestClient(create_app(store=store)) as value:
        yield value


def test_connection_facade_requires_admin_and_isolates_tenants(client, store):
    assert client.get("/api/model/connections").status_code == 401
    headers = login(client, store, "buyer")
    assert client.post("/api/model/connections", json=CONFIG, headers=headers).status_code == 403
    login(client, store, "admin")
    response = client.post("/api/model/connections", json=CONFIG, headers=headers)
    assert response.status_code == 200
    connection = response.json()
    response = client.put(
        "/api/model/binding",
        json={"connection_id": connection["id"], "default_backend": "openai_compatible"},
        headers=headers,
    )
    assert response.status_code == 200
    assert client.get("/api/capabilities").json()["cloud_model_configured"] is True
    login(client, store, "buyer")
    assert client.get("/api/model/connections").json()["default_connection_id"] == connection["id"]
    login(client, store, "other")
    assert client.get("/api/model/connections").json()["connections"] == []


def test_connection_facade_never_accepts_raw_keys_or_client_identity(client, store):
    headers = login(client, store, "admin")
    for extra in ({"api_key": "private"}, {"tenant_id": "B"}, {"owner": "another"}):
        response = client.post("/api/model/connections", json={**CONFIG, **extra}, headers=headers)
        assert response.status_code == 422
        assert "private" not in response.text


def test_connection_snapshot_preserves_model_when_connection_edited(client, store):
    from operations.schemas import RunInput

    headers = login(client, store, "admin")
    connection = client.post("/api/model/connections", json=CONFIG, headers=headers).json()
    client.put(
        "/api/model/binding",
        json={"connection_id": connection["id"], "default_backend": "openai_compatible"},
        headers=headers,
    )
    actor = resolve_session(store, issue_session(store, "buyer"))
    first = client.app.state.runtime.submit(
        actor,
        RunInput(message="hello", backend="openai_compatible", idempotency_key="snapshot"),
        start=False,
    )
    client.post(
        "/api/model/connections",
        json={**CONFIG, "id": connection["id"], "model": "different-model"},
        headers=headers,
    )
    with store.connect() as db:
        snapshot = json.loads(
            db.execute(
                "SELECT config FROM run_model_connections WHERE run=? AND tenant=?",
                (first["id"], actor.tenant),
            ).fetchone()[0]
        )
    assert snapshot["model"] == "deepseek-v4.1-flash-1214"
    assert "api_key" not in snapshot


def test_probe_is_admin_only_and_returns_harness_result(client, store):
    headers = login(client, store, "admin")
    connection = client.post("/api/model/connections", json=CONFIG, headers=headers).json()
    path = "/api/model/connections/" + connection["id"] + "/test"
    assert client.post(path, headers=headers).json()["model_found"] is True
    login(client, store, "buyer")
    assert client.post(path, headers=headers).status_code == 403


def test_cloud_uses_bound_model_and_environment_key_without_legacy_config(monkeypatch):
    from operations import providers

    monkeypatch.delenv("OPS_MODEL_BASE_URL", raising=False)
    monkeypatch.delenv("OPS_MODEL_NAME", raising=False)
    monkeypatch.setenv("BAILIAN_API_KEY", "synthetic-selected-key")
    real_client = httpx.Client
    captured = []

    def remote(request):
        captured.append(json.loads(request.content))
        assert request.url.host == "dashscope.aliyuncs.com"
        assert request.headers["authorization"] == "Bearer synthetic-selected-key"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "synthetic response"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
        )

    monkeypatch.setattr(
        providers.httpx,
        "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(remote), **kw),
    )
    result = providers.cloud(
        [{"role": "user", "content": "hello"}],
        [{"type": "function"}],
        32,
        2,
        {**CONFIG, "id": "chosen"},
    )
    assert result["answer"] == "synthetic response"
    assert captured[0]["model"] == "deepseek-v4.1-flash-1214"
    assert "synthetic-selected-key" not in json.dumps(result)


def test_new_model_selector_preserves_existing_run_idempotency(store, buyer):
    from operations.knowledge import Knowledge
    from operations.runtime import Runtime
    from operations.schemas import RunInput
    from operations.storage import digest
    from operations.tools import Tools

    runtime = Runtime(store, Tools(Knowledge(store)), workers=0)
    request = RunInput(message="hello", idempotency_key="pre-model-ui")
    row = runtime.submit(buyer, request, start=False)
    legacy = request.model_dump(exclude={"idempotency_key", "model_connection_id"})
    with store.connect(write=True) as db:
        db.execute("UPDATE runs SET request_hash=? WHERE id=?", (digest(legacy), row["id"]))
    assert runtime.submit(buyer, request, start=False)["id"] == row["id"]
    runtime.close()
