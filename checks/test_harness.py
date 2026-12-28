import json

import httpx
import pytest

from operations.harness import HarnessBridge
from operations.schemas import RunInput
from operations.security import Problem


def test_harness_contract_identity_mapping_and_no_write_tools(store, buyer, other):
    captured = []

    def handle(request):
        if request.method == "POST":
            captured.append(json.loads(request.content))
            return httpx.Response(202, json={"run_id": "remote-1", "status": "queued"})
        return httpx.Response(200, json={"run_id": "remote-1", "status": "succeeded"})

    bridge = HarnessBridge(
        store, url="http://127.0.0.1:8791", token="test-only", transport=httpx.MockTransport(handle)
    )
    run = bridge.submit(buyer, RunInput(message="平台能力", idempotency_key="h"))
    assert captured[0]["input"]["tenant_id"] == "A"
    assert captured[0]["input"]["actor_id"] == "buyer"
    assert captured[0]["input"]["permissions"] == ["platform:read"]
    assert bridge.get(buyer, run["id"])["status"] == "succeeded"
    with pytest.raises(Problem):
        bridge.get(other, run["id"])
    assert len(captured) == 1


def test_unconfigured_harness_is_explicitly_unavailable(store, buyer):
    bridge = HarnessBridge(store, url="", token="")
    with pytest.raises(Problem) as exc:
        bridge.submit(buyer, RunInput(message="x", idempotency_key="h"))
    assert exc.value.status == 503


def test_real_aegis_run_prefixed_events_are_translated_without_remote_payload(store, buyer):
    def handle(request):
        if request.method == "POST":
            return httpx.Response(202, json={"id": "aegis-1"})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text=(
                'id: 1\nevent: run.queued\ndata: {"status":"queued","private":"do not forward"}\n\n'
                'id: 2\nevent: run.succeeded\ndata: {"status":"succeeded"}\n\n'
            ),
        )

    bridge = HarnessBridge(
        store, url="http://127.0.0.1:8791", token="test-only", transport=httpx.MockTransport(handle)
    )
    row = bridge.submit(buyer, RunInput(message="平台能力", idempotency_key="events"))
    events = list(bridge.events(buyer, row["id"]))
    assert [event["kind"] for event in events] == ["queued", "succeeded"]
    assert "do not forward" not in json.dumps(events)
