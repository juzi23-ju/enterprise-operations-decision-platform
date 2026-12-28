import json
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from operations.dispatch import AegisCoordinator
from operations.knowledge import Knowledge
from operations.runtime import Runtime
from operations.schemas import RunInput
from operations.security import Problem
from operations.storage import dump
from operations.tools import Tools


def coordinator(store, responses):
    return AegisCoordinator(
        store,
        Runtime(store, Tools(Knowledge(store)), workers=0),
        url="http://127.0.0.1:8792",
        token="test-service",
        transport=httpx.MockTransport(responses),
    )


def metadata():
    return httpx.Response(
        200,
        json={
            "protocol": "operations-aegis/1",
            "runner": "platform_read_only",
            "auth_required": True,
        },
    )


def test_aegis_dispatch_sends_only_id_and_persists_trusted_identity(store, buyer, other):
    captured = []

    def remote(request):
        if request.url.path == "/platform/metadata":
            return metadata()
        if request.method == "POST":
            captured.append(json.loads(request.content))
            return httpx.Response(202, json={"id": "remote-1", "status": "queued"})
        return httpx.Response(200, json={"id": "remote-1", "status": "queued"})

    wire = coordinator(store, remote)
    request = RunInput(message="平台能力", idempotency_key="a")
    row = wire.submit(buyer, request)
    assert wire.submit(buyer, request)["id"] == row["id"]
    assert captured[0]["input"] == {"platform_run_id": row["id"]}
    assert "tenant" not in dump(captured) and "session" not in dump(captured)
    with store.connect() as db:
        job = db.execute("SELECT * FROM dispatch_jobs WHERE run=?", (row["id"],)).fetchone()
    assert (job["tenant"], job["actor"], job["session"]) == (buyer.tenant, buyer.id, buyer.session)
    assert len(captured) == 1
    with pytest.raises(Problem):
        wire.read(other, row["id"])
    wire.close()


def test_missing_or_wrong_harness_never_falls_back_to_local_queue(store, buyer):
    wire = coordinator(store, lambda request: httpx.Response(200, json={"runner": "wrong"}))
    with pytest.raises(Problem) as exc:
        wire.submit(buyer, RunInput(message="hello", idempotency_key="no"))
    assert exc.value.status == 503
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0
    wire.close()


def test_uncertain_dispatch_is_not_replayed(store, buyer):
    attempts = []

    def remote(request):
        if request.url.path == "/platform/metadata":
            return metadata()
        attempts.append(1)
        raise httpx.ReadTimeout("simulated")

    wire = coordinator(store, remote)
    request = RunInput(message="hello", idempotency_key="unknown")
    row = wire.submit(buyer, request)
    assert row["status"] == "interrupted"
    assert wire.submit(buyer, request)["id"] == row["id"]
    assert len(attempts) == 1
    wire.close()


def test_forged_callback_remote_binding_does_not_execute(store, buyer):
    def remote(request):
        if request.url.path == "/platform/metadata":
            return metadata()
        if request.method == "POST":
            return httpx.Response(202, json={"id": "real", "status": "queued"})
        return httpx.Response(
            200,
            json={
                "id": "forged",
                "status": "running",
                "input": {"platform_run_id": "wrong"},
                "idempotency_key": "wrong",
            },
        )

    wire = coordinator(store, remote)
    row = wire.submit(buyer, RunInput(message="hello", idempotency_key="binding"))
    with pytest.raises(Problem):
        wire.execute(row["id"], "forged")
    assert store.run(buyer, row["id"])["status"] == "queued"
    wire.close()


def running_wire(store, buyer):
    records = {}

    def remote(request):
        if request.url.path == "/platform/metadata":
            return metadata()
        if request.method == "POST":
            body = json.loads(request.content)
            remote_id = "remote-" + str(len(records))
            records[remote_id] = {"id": remote_id, "status": "running", **body}
            return httpx.Response(202, json=records[remote_id])
        return httpx.Response(200, json=records[request.url.path.split("/")[-1]])

    wire = coordinator(store, remote)
    row = wire.submit(buyer, RunInput(message="平台能力", idempotency_key="first"))
    return wire, row, records


def test_next_turn_settles_previous_without_client_read(store, buyer):
    wire, row, records = running_wire(store, buyer)
    wire.execute(row["id"], "remote-0")
    records["remote-0"]["status"] = "succeeded"
    next_row = wire.submit(
        buyer,
        RunInput(message="继续", conversation_id=row["conversation"], idempotency_key="next"),
    )
    assert next_row["id"] != row["id"]
    assert wire.job(row["id"])["state"] == "completed"
    wire.close()


def test_duplicate_callback_cannot_finish_job_before_owner(store, buyer):
    wire, row, _ = running_wire(store, buyer)
    entered, release = threading.Event(), threading.Event()
    execute = wire.runtime.execute

    def delayed(actor, run):
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
        return execute(actor, run)

    wire.runtime.execute = delayed
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(wire.execute, row["id"], "remote-0")
            assert entered.wait(5)
            try:
                with pytest.raises(Problem) as exc:
                    wire.execute(row["id"], "remote-0")
                assert exc.value.status == 409
                assert wire.job(row["id"])["state"] == "running"
            finally:
                release.set()
            assert first.result(timeout=5)["status"] == "completed"
        assert wire.execute(row["id"], "remote-0")["status"] == "completed"
    finally:
        release.set()
        wire.close()


def test_cancelled_remote_cannot_start_queued_local_run(store, buyer):
    wire, row, records = running_wire(store, buyer)
    records["remote-0"]["status"] = "cancelled"
    with pytest.raises(Problem) as exc:
        wire.execute(row["id"], "remote-0")
    assert exc.value.status == 409
    assert store.run(buyer, row["id"])["status"] == "queued"
    assert not any(e["kind"] == "tool_result" for e in store.events(buyer, row["id"], 0))
    wire.close()


@pytest.mark.parametrize(
    ("message", "remote_status", "expected"),
    [("large " * 200, "failed", "budget_exceeded"), ("平台能力", "succeeded", "completed")],
)
def test_settlement_uses_completion_during_remote_get(
    store, buyer, message, remote_status, expected
):
    wire, row, records = running_wire(store, buyer)
    with store.connect(write=True) as db:
        db.execute(
            "UPDATE runs SET input=?,budget=? WHERE id=?",
            (
                message,
                dump(
                    {
                        "steps": 6,
                        "tool_calls": 6,
                        "tokens": 128 if remote_status == "failed" else 4096,
                        "seconds": 30,
                    }
                ),
                row["id"],
            ),
        )
    request = wire._request

    def finish_during_get(method, path, body=None):
        wire.runtime.execute(buyer, row["id"])
        records["remote-0"]["status"] = remote_status
        return request(method, path, body)

    wire._request = finish_during_get
    settled = wire.read(buyer, row["id"])
    assert settled["status"] == expected
    assert store.run(buyer, row["id"])["status"] == expected
    if expected == "budget_exceeded":
        assert json.loads(settled["result"])["error"] != "harness_failed"
    wire.close()


@pytest.mark.parametrize(
    ("remote_status", "expected"),
    [("unknown", "interrupted"), ("failed", "failed"), ("cancelled", "cancelled")],
)
def test_remote_terminal_stops_local_tools_and_holds_conversation(
    store, buyer, monkeypatch, remote_status, expected
):
    from operations import providers

    wire, row, records = running_wire(store, buyer)
    entered, release = threading.Event(), threading.Event()
    reference = providers.reference

    def delayed(message, observations):
        entered.set()
        assert release.wait(5)
        return reference(message, observations)

    monkeypatch.setattr(providers, "reference", delayed)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(wire.execute, row["id"], "remote-0")
            assert entered.wait(5)
            records["remote-0"]["status"] = remote_status
            assert wire.read(buyer, row["id"])["status"] == expected
            try:
                with pytest.raises(Problem) as exc:
                    wire.submit(
                        buyer,
                        RunInput(
                            message="继续",
                            conversation_id=row["conversation"],
                            idempotency_key="while-stopping",
                        ),
                    )
                assert exc.value.status == 409
            finally:
                release.set()
            assert running.result(timeout=5)["status"] == expected
        assert store.run(buyer, row["id"])["status"] == expected
        assert not any(e["kind"] == "tool_result" for e in store.events(buyer, row["id"]))
        assert (
            wire.submit(
                buyer,
                RunInput(
                    message="继续",
                    conversation_id=row["conversation"],
                    idempotency_key="after-stop",
                ),
            )["id"]
            != row["id"]
        )
    finally:
        release.set()
        wire.close()


def test_restart_releases_stopping_callback_without_reexecution(store, buyer):
    wire, row, records = running_wire(store, buyer)
    with store.connect(write=True) as db:
        db.execute("UPDATE runs SET status='interrupted',cancel=1 WHERE id=?", (row["id"],))
        db.execute("UPDATE dispatch_jobs SET state='stopping' WHERE run=?", (row["id"],))
    records["remote-0"]["status"] = "unknown"
    store.recover()
    following = wire.submit(
        buyer,
        RunInput(message="继续", conversation_id=row["conversation"], idempotency_key="restart"),
    )
    assert following["id"] != row["id"]
    assert store.run(buyer, row["id"])["status"] == "interrupted"
    assert not any(e["kind"] == "tool_result" for e in store.events(buyer, row["id"]))
    wire.close()


def test_json_requests_share_one_client_and_shutdown_closes_it(store, monkeypatch):
    dispatch = coordinator(store, lambda request: metadata())
    factory = dispatch._client
    clients = []

    def track(*args, **kwargs):
        client = factory(*args, **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(dispatch, "_client", track)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda _: dispatch.ready(), range(20)))
    assert len(clients) == 1
    assert not clients[0].is_closed
    dispatch.close()
    assert clients[0].is_closed


@pytest.mark.parametrize("remote", ["queued", "running"])
def test_polling_does_not_compete_with_submission_for_writer(store, buyer, remote):
    dispatch = coordinator(store, lambda request: metadata())
    try:
        row = dispatch.runtime.submit(
            buyer, RunInput(message="echo check", idempotency_key="poll-read"), start=False
        )
        # A separate writer should not block a WAL snapshot for a status poll.
        with store.connect(write=True):
            polled = dispatch._settle(buyer, row, remote)
            assert polled["status"] == remote
    finally:
        dispatch.close()
