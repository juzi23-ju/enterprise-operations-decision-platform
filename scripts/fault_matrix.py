# ruff: noqa: E501  # fault matrix text literals
#!/usr/bin/env python3
"""P7/P10 fault matrix: isolated local synthetic environment fault injection.

Writes docs/fault-matrix.json. No external network, no real model loading, no
production database, no commits. Each item runs in its own temporary SQLite
store with synthetic users/data.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Isolated local synthetic unit mode; never leave real model credentials in env.
os.environ["OPS_EXECUTOR"] = "local"
os.environ["VN2_EXECUTION_ENABLED"] = "1"
for _name in (
    "OPS_MODEL_BASE_URL",
    "OPS_MODEL_NAME",
    "OPS_MODEL_REVIEW_NAME",
    "OPS_MODEL_API_KEY",
    "BAILIAN_API_KEY",
    "HARNESS_SIDECAR_URL",
    "HARNESS_SIDECAR_TOKEN",
    "VN2_FAULT_STAGE",
):
    os.environ.pop(_name, None)

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from operations import providers  # noqa: E402
from operations.dispatch import PROTOCOL, AegisCoordinator  # noqa: E402
from operations.knowledge import Knowledge  # noqa: E402
from operations.main import create_app  # noqa: E402
from operations.runtime import Runtime  # noqa: E402
from operations.schemas import (  # noqa: E402
    Document,
    RunBudget,
    RunInput,
    Vn2ConfirmInput,
    Vn2DecisionInput,
    Vn2ExecuteInput,
    Vn2ProposalInput,
)
from operations.security import Problem, issue_session, resolve_session  # noqa: E402
from operations.storage import Store  # noqa: E402
from operations.tools import Tools  # noqa: E402
from operations.vn2_execution import DATA_ORIGIN, Vn2Execution  # noqa: E402

LINES = [
    {"store_id": "s1", "product_id": "p1", "quantity": 10},
    {"store_id": "s2", "product_id": "p1", "quantity": 4},
]
EXPECTED_COST = "35.50"


class NotTriggered(Exception):
    pass


@contextlib.contextmanager
def patched(target, name, value):
    old = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, old)


@contextlib.contextmanager
def env_patch(values):
    old = {key: os.environ.get(key) for key in values}
    try:
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextlib.contextmanager
def work_dir():
    # Workspace-local temp dir keeps sandboxed runs isolated and cleaned up.
    path = ROOT / ("fault_matrix_tmp_" + uuid.uuid4().hex)
    path.mkdir(parents=False, exist_ok=False)
    try:
        yield str(path)
    finally:
        shutil.rmtree(path, ignore_errors=True)


def make_store(tmp):
    store = Store(Path(tmp) / "platform.db")
    store.initialize()
    with store.connect(write=True) as db:
        for name, tenant, role in (
            ("buyer", "A", "buyer"),
            ("approver", "A", "approver"),
            ("approver2", "A", "approver"),
            ("admin", "A", "admin"),
            ("executor", "A", "executor"),
            ("other", "B", "admin"),
        ):
            db.execute("INSERT INTO users(id,tenant,role) VALUES(?,?,?)", (name, tenant, role))
    return store


def actors(store):
    return {
        name: resolve_session(store, issue_session(store, name))
        for name in ("buyer", "approver", "approver2", "admin", "executor", "other")
    }


def audit_rows(store, tenant="A"):
    with store.connect() as db:
        rows = db.execute(
            "SELECT actor,action,object_id FROM audit WHERE tenant=? ORDER BY seq", (tenant,)
        ).fetchall()
    return [dict(row) for row in rows]


def event_rows(events):
    return [{"seq": event["seq"], "kind": event["kind"]} for event in events]


def scripted_cloud(outputs):
    remaining = list(outputs)

    def fake_cloud(*args, **kwargs):
        if not remaining:
            raise RuntimeError("scripted cloud exhausted")
        return remaining.pop(0)

    return fake_cloud


def problem_call(fn):
    try:
        fn()
        return None
    except Problem as exc:
        return {"status": exc.status, "code": exc.code}
    except Exception as exc:  # pragma: no cover - diagnostic only
        return {"unexpected": type(exc).__name__, "message": str(exc)[:200]}


def vn2_input(key="idem-1", turn="turn-1", **overrides):
    values = {
        "turn_id": turn,
        "idempotency_key": key,
        "state_version": "derived-asof-40",
        "candidate_id": "ma13_cov3_sf0",
        "cycle_weeks": 1,
        "lines": LINES,
    }
    values.update(overrides)
    return Vn2ProposalInput(**values)


def parse_sse(text):
    ids, kinds = [], []
    for block in text.split("\n\n"):
        seq = None
        kind = None
        for line in block.splitlines():
            if line.startswith("id: "):
                seq = int(line[4:].strip())
            elif line.startswith("event: "):
                kind = line[7:].strip()
        if seq is not None:
            ids.append(seq)
            kinds.append(kind)
    return ids, kinds


def safe_body(response, limit=240):
    try:
        value = response.json()
    except Exception:
        value = {"text": response.text[:limit]}
    return value


# ---------------------------------------------------------------------------
# 1. 模型超时（mock cloud 抛 Problem）
# ---------------------------------------------------------------------------
def case_model_timeout():
    with work_dir() as tmp:
        store = make_store(tmp)
        a = actors(store)
        runtime = Runtime(store, Tools(Knowledge(store)), workers=0)

        def timeout_cloud(*args, **kwargs):
            raise Problem(504, "model_timeout")

        try:
            with patched(providers, "cloud", timeout_cloud):
                row = runtime.submit(
                    a["buyer"],
                    RunInput(
                        message="hello timeout",
                        idempotency_key="timeout-1",
                        backend="openai_compatible",
                    ),
                    start=False,
                )
                runtime.execute(a["buyer"], row["id"])
            failed = store.run(a["buyer"], row["id"])
            result = json.loads(failed["result"])
            events = store.events(a["buyer"], row["id"])
            audits = audit_rows(store)

            outputs = [
                {
                    "calls": [{"name": "platform_status", "arguments": {}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
                {
                    "answer": "平台只读状态已恢复（synthetic）。",
                    "calls": [],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            ]
            with patched(providers, "cloud", scripted_cloud(outputs)):
                recovered_row = runtime.submit(
                    a["buyer"],
                    RunInput(
                        message="hello recovery",
                        idempotency_key="timeout-2",
                        backend="openai_compatible",
                    ),
                    start=False,
                )
                runtime.execute(a["buyer"], recovered_row["id"])
            recovered = store.run(a["buyer"], recovered_row["id"])
            original_after = store.run(a["buyer"], row["id"])
            return {
                "actual": {
                    "failed_run": {
                        "status": failed["status"],
                        "error": result.get("error"),
                        "answer": result.get("answer"),
                        "citations": result.get("citations"),
                    },
                    "event_kinds": [event["kind"] for event in events],
                    "recovered_run": {
                        "status": recovered["status"],
                        "error": json.loads(recovered["result"]).get("error"),
                        "answer": json.loads(recovered["result"]).get("answer"),
                    },
                    "original_status_after_recovery": original_after["status"],
                },
                "audit_evidence": {
                    "events": event_rows(events),
                    "audit_actions": [row["action"] for row in audits],
                },
                "checks": {
                    "timeout_status_failed": failed["status"] == "failed",
                    "timeout_error_recorded": result.get("error") == "model_timeout",
                    "no_tool_result_on_timeout": not any(
                        event["kind"] == "tool_result" for event in events
                    ),
                    "failed_event_emitted": any(event["kind"] == "failed" for event in events),
                    "no_fabricated_answer": result.get("answer") == ""
                    and result.get("citations") == [],
                    "recovery_new_run_completed": recovered["status"] == "completed",
                    "recovery_original_not_replayed": original_after["status"] == "failed",
                },
            }
        finally:
            runtime.close()


# ---------------------------------------------------------------------------
# 2. 模型非法 JSON / 无 calls
# ---------------------------------------------------------------------------
def case_model_invalid_json_or_no_calls():
    with work_dir() as tmp:
        store = make_store(tmp)
        a = actors(store)
        runtime = Runtime(store, Tools(Knowledge(store)), workers=0)
        real_client = httpx.Client

        def mock_client_factory(**kwargs):
            return real_client(
                transport=httpx.MockTransport(lambda request: httpx.Response(200, text="not-json")),
                **kwargs,
            )

        direct_error = None
        try:
            with (
                env_patch(
                    {
                        "OPS_MODEL_BASE_URL": "http://127.0.0.1:9/v1",
                        "OPS_MODEL_NAME": "synthetic-model",
                        "OPS_MODEL_API_KEY": "synthetic-env-placeholder",
                        "BAILIAN_API_KEY": None,
                    }
                ),
                patched(providers.httpx, "Client", mock_client_factory),
            ):
                providers.cloud([{"role": "user", "content": "hello"}], [], 32, 2, None)
        except Problem as exc:
            direct_error = {"status": exc.status, "code": exc.code}
        except Exception as exc:  # pragma: no cover - diagnostic only
            direct_error = {
                "unexpected": type(exc).__name__,
                "message": str(exc)[:200],
            }

        def schema_fail(*args, **kwargs):
            raise Problem(503, "model_transport_or_schema_failed")

        try:
            with patched(providers, "cloud", schema_fail):
                bad = runtime.submit(
                    a["buyer"],
                    RunInput(
                        message="invalid json",
                        idempotency_key="badjson-1",
                        backend="openai_compatible",
                    ),
                    start=False,
                )
                runtime.execute(a["buyer"], bad["id"])
            bad_row = store.run(a["buyer"], bad["id"])
            bad_result = json.loads(bad_row["result"])
            bad_events = store.events(a["buyer"], bad["id"])

            nocalls_output = {
                "answer": "",
                "calls": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            }
            with patched(providers, "cloud", lambda *args, **kwargs: nocalls_output):
                nocalls = runtime.submit(
                    a["buyer"],
                    RunInput(
                        message="no calls",
                        idempotency_key="nocalls-1",
                        backend="openai_compatible",
                        budget=RunBudget(tokens=16384),
                    ),
                    start=False,
                )
                runtime.execute(a["buyer"], nocalls["id"])
            nocalls_row = store.run(a["buyer"], nocalls["id"])
            nocalls_result = json.loads(nocalls_row["result"])
            nocalls_events = store.events(a["buyer"], nocalls["id"])
            audits = audit_rows(store)
            return {
                "actual": {
                    "direct_cloud_invalid_json_error": direct_error,
                    "runtime_invalid_json": {
                        "status": bad_row["status"],
                        "error": bad_result.get("error"),
                        "event_kinds": [event["kind"] for event in bad_events],
                    },
                    "runtime_no_calls": {
                        "status": nocalls_row["status"],
                        "answer": nocalls_result.get("answer"),
                        "citations": nocalls_result.get("citations"),
                        "error": nocalls_result.get("error"),
                        "event_kinds": [event["kind"] for event in nocalls_events],
                    },
                },
                "audit_evidence": {
                    "badjson_events": event_rows(bad_events),
                    "nocalls_events": event_rows(nocalls_events),
                    "audit_actions": [row["action"] for row in audits],
                },
                "checks": {
                    "direct_invalid_json_fails_closed": direct_error
                    == {"status": 503, "code": "model_transport_or_schema_failed"},
                    "runtime_invalid_json_failed": bad_row["status"] == "failed"
                    and bad_result.get("error") == "model_transport_or_schema_failed",
                    "invalid_json_no_tool_execution": not any(
                        event["kind"] == "tool_result" for event in bad_events
                    ),
                    "no_calls_requires_clarification": nocalls_row["status"]
                    == "clarification_needed",
                    "no_calls_has_no_fabricated_citation": nocalls_result.get("citations") == [],
                    "no_calls_emits_no_tool_result": not any(
                        event["kind"] == "tool_result" for event in nocalls_events
                    ),
                    "no_calls_has_no_error": "error" not in nocalls_result,
                },
            }
        finally:
            runtime.close()


# ---------------------------------------------------------------------------
# 3. 工具异常（未知工具 / 参数非法）
# ---------------------------------------------------------------------------
def case_tool_exception():
    with work_dir() as tmp:
        store = make_store(tmp)
        a = actors(store)
        tools = Tools(Knowledge(store))
        unknown = problem_call(lambda: tools.execute(a["buyer"], "apply", {}))
        invalid = problem_call(
            lambda: tools.execute(a["buyer"], "synthetic_echo", {"sql": "SELECT 1"})
        )
        valid_result = tools.execute(a["buyer"], "platform_status", {})

        runtime = Runtime(store, tools, workers=0)

        def unknown_tool_cloud(*args, **kwargs):
            return {
                "calls": [{"name": "unknown_tool", "arguments": {}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            }

        def invalid_args_cloud(*args, **kwargs):
            return {
                "calls": [
                    {
                        "name": "synthetic_echo",
                        "arguments": {"sql": "SELECT 1"},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            }

        try:
            with patched(providers, "cloud", unknown_tool_cloud):
                unknown_run = runtime.submit(
                    a["buyer"],
                    RunInput(
                        message="unknown tool fault",
                        idempotency_key="tool-1",
                        backend="openai_compatible",
                    ),
                    start=False,
                )
                runtime.execute(a["buyer"], unknown_run["id"])
            with patched(providers, "cloud", invalid_args_cloud):
                invalid_run = runtime.submit(
                    a["buyer"],
                    RunInput(
                        message="invalid args fault",
                        idempotency_key="tool-2",
                        backend="openai_compatible",
                    ),
                    start=False,
                )
                runtime.execute(a["buyer"], invalid_run["id"])
            unknown_row = store.run(a["buyer"], unknown_run["id"])
            invalid_row = store.run(a["buyer"], invalid_run["id"])
            unknown_result = json.loads(unknown_row["result"])
            invalid_result = json.loads(invalid_row["result"])
            unknown_events = store.events(a["buyer"], unknown_run["id"])
            invalid_events = store.events(a["buyer"], invalid_run["id"])
            audits = audit_rows(store)
            return {
                "actual": {
                    "direct_unknown_tool": unknown,
                    "direct_invalid_arguments": invalid,
                    "runtime_unknown_tool": {
                        "status": unknown_row["status"],
                        "error": unknown_result.get("error"),
                        "event_kinds": [event["kind"] for event in unknown_events],
                    },
                    "runtime_invalid_arguments": {
                        "status": invalid_row["status"],
                        "error": invalid_result.get("error"),
                        "event_kinds": [event["kind"] for event in invalid_events],
                    },
                    "valid_read_tool_still_works": valid_result.get("writes") is False,
                },
                "audit_evidence": {
                    "unknown_tool_events": event_rows(unknown_events),
                    "invalid_args_events": event_rows(invalid_events),
                    "audit_actions": [row["action"] for row in audits],
                },
                "checks": {
                    "unknown_tool_direct_rejected": unknown
                    == {"status": 422, "code": "unknown_or_write_tool_forbidden"},
                    "invalid_args_direct_rejected": invalid
                    == {"status": 422, "code": "invalid_tool_arguments"},
                    "runtime_unknown_tool_failed": unknown_row["status"] == "failed"
                    and unknown_result.get("error") == "unknown_or_write_tool_forbidden",
                    "runtime_invalid_args_failed": invalid_row["status"] == "failed"
                    and invalid_result.get("error") == "invalid_tool_arguments",
                    "no_tool_result_on_unknown": not any(
                        event["kind"] == "tool_result" for event in unknown_events
                    ),
                    "no_tool_result_on_invalid_args": not any(
                        event["kind"] == "tool_result" for event in invalid_events
                    ),
                    "read_only_scope_preserved": valid_result.get("writes") is False,
                },
            }
        finally:
            runtime.close()


# ---------------------------------------------------------------------------
# 4. Aegis 不可用（sidecar 连接失败模拟）
# ---------------------------------------------------------------------------
def case_aegis_unavailable():
    with work_dir() as tmp:
        store = make_store(tmp)
        a = actors(store)

        def failing_remote(request):
            raise httpx.ConnectError("simulated sidecar connection refused", request=request)

        wire = AegisCoordinator(
            store,
            Runtime(store, Tools(Knowledge(store)), workers=0),
            url="http://127.0.0.1:8792",
            token="test-service",
            transport=httpx.MockTransport(failing_remote),
        )
        try:
            submit_error = problem_call(
                lambda: wire.submit(
                    a["buyer"],
                    RunInput(message="平台能力", idempotency_key="aegis-down-1"),
                )
            )
            ready_error = problem_call(wire.ready)
            with store.connect() as db:
                runs_count = db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
                jobs_count = db.execute("SELECT COUNT(*) FROM dispatch_jobs").fetchone()[0]
            audit_after_failure = [row["action"] for row in audit_rows(store)]

            records = {}

            def healthy_remote(request):
                if request.url.path == "/platform/metadata":
                    return httpx.Response(
                        200,
                        json={
                            "protocol": PROTOCOL,
                            "runner": "platform_read_only",
                            "auth_required": True,
                        },
                    )
                if request.method == "POST":
                    body = json.loads(request.content)
                    remote_id = "remote-1"
                    records[remote_id] = {
                        "id": remote_id,
                        "status": "queued",
                        **body,
                    }
                    return httpx.Response(202, json=records[remote_id])
                if request.url.path.startswith("/runs/"):
                    remote_id = request.url.path.split("/")[-1]
                    if remote_id in records:
                        return httpx.Response(200, json=records[remote_id])
                return httpx.Response(404, json={})

            wire2 = AegisCoordinator(
                store,
                Runtime(store, Tools(Knowledge(store)), workers=0),
                url="http://127.0.0.1:8792",
                token="test-service",
                transport=httpx.MockTransport(healthy_remote),
            )
            try:
                recovered = wire2.submit(
                    a["buyer"],
                    RunInput(
                        message="平台能力",
                        idempotency_key="aegis-recover-1",
                    ),
                )
                job = wire2.job(recovered["id"])
                audits_after_recovery = [row["action"] for row in audit_rows(store)]
            finally:
                wire2.close()
            return {
                "actual": {
                    "submit_error": submit_error,
                    "ready_error": ready_error,
                    "runs_allocated_on_failure": runs_count,
                    "dispatch_jobs_on_failure": jobs_count,
                    "recovered_submit": {
                        "status": recovered["status"],
                        "execution_engine": recovered.get("execution_engine"),
                        "job_state": job["state"],
                    },
                },
                "audit_evidence": {
                    "audit_after_failure": audit_after_failure,
                    "audit_after_recovery": audits_after_recovery,
                },
                "checks": {
                    "submit_fails_closed_503": submit_error
                    == {"status": 503, "code": "primary_harness_unavailable"},
                    "ready_fails_closed_503": ready_error
                    == {"status": 503, "code": "primary_harness_unavailable"},
                    "no_local_queue_fallback": runs_count == 0
                    and jobs_count == 0
                    and audit_after_failure == [],
                    "recovery_uses_aegis": recovered["status"] == "queued"
                    and recovered.get("execution_engine") == "aegis"
                    and job["state"] == "submitted",
                    "recovery_audited_dispatch": "aegis_dispatched" in audits_after_recovery,
                },
            }
        finally:
            wire.close()


# ---------------------------------------------------------------------------
# 5. SSE 断线游标恢复（事件重读无遗漏重复）
# ---------------------------------------------------------------------------
def case_sse_cursor_recovery():
    with work_dir() as tmp:
        store = make_store(tmp)
        with TestClient(create_app(store=store, executor="local")) as client:
            token = issue_session(store, "buyer")
            actor = resolve_session(store, token)
            runtime = client.app.state.runtime
            row = runtime.submit(
                actor,
                RunInput(
                    message="平台能力",
                    idempotency_key="sse-1",
                    backend="reference",
                ),
                start=False,
            )
            runtime.execute(actor, row["id"])
            final = store.run(actor, row["id"])
            events = store.events(actor, row["id"], after=0)
            seqs = [event["seq"] for event in events]
            kinds = [event["kind"] for event in events]
            headers = {"Authorization": "Bearer " + token}
            full = client.get(f"/api/runs/{row['id']}/events?after=0", headers=headers)
            full_ids, full_kinds = parse_sse(full.text)
            cursor = seqs[1] if len(seqs) > 1 else seqs[0]
            resumed = client.get(
                f"/api/runs/{row['id']}/events?after={cursor}",
                headers=headers,
            )
            resumed_ids, resumed_kinds = parse_sse(resumed.text)
            last_event_id = client.get(
                f"/api/runs/{row['id']}/events?after=0",
                headers={**headers, "Last-Event-Id": str(cursor)},
            )
            last_event_ids, _ = parse_sse(last_event_id.text)
            invalid = client.get(
                f"/api/runs/{row['id']}/events?after=999999",
                headers=headers,
            )
            expected_remaining = [seq for seq in seqs if seq > cursor]
            return {
                "actual": {
                    "run_status": final["status"],
                    "store_event_seqs": seqs,
                    "store_event_kinds": kinds,
                    "disconnect_after_cursor": cursor,
                    "full_stream_ids": full_ids,
                    "full_stream_kinds": full_kinds,
                    "resumed_ids": resumed_ids,
                    "resumed_kinds": resumed_kinds,
                    "last_event_id_resume_ids": last_event_ids,
                    "invalid_cursor": {
                        "status_code": invalid.status_code,
                        "body": safe_body(invalid),
                    },
                },
                "audit_evidence": {
                    "sse_full_status": full.status_code,
                    "sse_resumed_status": resumed.status_code,
                    "sse_last_event_id_status": last_event_id.status_code,
                    "event_kinds": kinds,
                },
                "checks": {
                    "run_completed": final["status"] == "completed",
                    "sse_full_stream_matches_store": full_ids == seqs and full_kinds == kinds,
                    "sse_resumed_equals_remaining": resumed_ids == expected_remaining,
                    "sse_last_event_id_equals_remaining": last_event_ids == expected_remaining,
                    "no_duplicate_events": len(full_ids) == len(set(full_ids))
                    and len(resumed_ids) == len(set(resumed_ids)),
                    "no_omitted_events": all(
                        seq not in resumed_ids for seq in seqs if seq <= cursor
                    )
                    and all(seq in resumed_ids for seq in expected_remaining),
                    "invalid_cursor_rejected": invalid.status_code == 422,
                },
            }


# ---------------------------------------------------------------------------
# 6. 取消协作停止
# ---------------------------------------------------------------------------
def case_cancel_cooperative():
    with work_dir() as tmp:
        store = make_store(tmp)
        a = actors(store)
        runtime = Runtime(store, Tools(Knowledge(store)), workers=0)
        try:
            queued = runtime.submit(
                a["buyer"],
                RunInput(message="hello queued", idempotency_key="cancel-q"),
                start=False,
            )
            runtime.cancel(a["buyer"], queued["id"])
            runtime.execute(a["buyer"], queued["id"])
            queued_row = store.run(a["buyer"], queued["id"])
            queued_result = json.loads(queued_row["result"])
            queued_events = store.events(a["buyer"], queued["id"])

            inflight = runtime.submit(
                a["buyer"],
                RunInput(
                    message="hello inflight",
                    idempotency_key="cancel-inflight",
                    backend="openai_compatible",
                    budget=RunBudget(tokens=16384),
                ),
                start=False,
            )

            def cancel_mid_cloud(*args, **kwargs):
                runtime.cancel(a["buyer"], inflight["id"])
                return {
                    "calls": [
                        {
                            "name": "synthetic_echo",
                            "arguments": {"text": "x"},
                        }
                    ]
                }

            with patched(providers, "cloud", cancel_mid_cloud):
                runtime.execute(a["buyer"], inflight["id"])
            inflight_row = store.run(a["buyer"], inflight["id"])
            inflight_result = json.loads(inflight_row["result"])
            inflight_events = store.events(a["buyer"], inflight["id"])

            recovered = runtime.submit(
                a["buyer"],
                RunInput(
                    message="平台能力",
                    idempotency_key="cancel-recovery",
                    conversation_id=queued_row["conversation"],
                ),
                start=False,
            )
            runtime.execute(a["buyer"], recovered["id"])
            recovered_row = store.run(a["buyer"], recovered["id"])
            audits = audit_rows(store)
            return {
                "actual": {
                    "queued_cancel": {
                        "status": queued_row["status"],
                        "error": queued_result.get("error"),
                        "event_kinds": [event["kind"] for event in queued_events],
                    },
                    "inflight_cancel": {
                        "status": inflight_row["status"],
                        "error": inflight_result.get("error"),
                        "event_kinds": [event["kind"] for event in inflight_events],
                    },
                    "recovery_new_run": {
                        "status": recovered_row["status"],
                        "new_run_id": recovered["id"] != queued["id"],
                    },
                },
                "audit_evidence": {
                    "queued_events": event_rows(queued_events),
                    "inflight_events": event_rows(inflight_events),
                    "audit_actions": [row["action"] for row in audits],
                },
                "checks": {
                    "queued_cancelled": queued_row["status"] == "cancelled"
                    and queued_result.get("error") == "cancelled",
                    "queued_no_tool_result": not any(
                        event["kind"] == "tool_result" for event in queued_events
                    ),
                    "inflight_cancelled": inflight_row["status"] == "cancelled"
                    and inflight_result.get("error") == "cancelled",
                    "inflight_no_tool_result": not any(
                        event["kind"] == "tool_result" for event in inflight_events
                    ),
                    "cancel_events_and_audit": any(
                        event["kind"] == "cancel_requested" for event in inflight_events
                    )
                    and sum(1 for row in audits if row["action"] == "cancel_requested") == 2,
                    "recovery_conversation_reusable": recovered_row["status"] == "completed"
                    and recovered["id"] != queued["id"],
                },
            }
        finally:
            runtime.close()


# ---------------------------------------------------------------------------
# 7. 重启中断不重放（遗留 running 标 interrupted）
# ---------------------------------------------------------------------------
def case_restart_no_replay():
    with work_dir() as tmp:
        store = make_store(tmp)
        a = actors(store)
        runtime = Runtime(store, Tools(Knowledge(store)), workers=0)
        try:
            row = runtime.submit(
                a["buyer"],
                RunInput(message="平台能力", idempotency_key="restart-1"),
                start=False,
            )
            with store.connect(write=True) as db:
                db.execute(
                    "UPDATE runs SET status='running',updated=? WHERE id=? AND tenant=? AND actor=?",
                    (
                        time.time(),
                        row["id"],
                        a["buyer"].tenant,
                        a["buyer"].id,
                    ),
                )
                db.execute(
                    "INSERT INTO dispatch_jobs(run,tenant,actor,session,expected_key,remote,state,created) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (
                        row["id"],
                        a["buyer"].tenant,
                        a["buyer"].id,
                        a["buyer"].session,
                        "expected-restart-1",
                        "remote-restart-1",
                        "running",
                        time.time(),
                    ),
                )
                store.event(
                    db,
                    a["buyer"].tenant,
                    row["id"],
                    "running",
                    {"simulated_crash": True},
                )
            before = store.run(a["buyer"], row["id"])
            with store.connect() as db:
                job_before = db.execute(
                    "SELECT state FROM dispatch_jobs WHERE run=?",
                    (row["id"],),
                ).fetchone()["state"]
            store.recover()
            after = store.run(a["buyer"], row["id"])
            with store.connect() as db:
                job_after = db.execute(
                    "SELECT state FROM dispatch_jobs WHERE run=?",
                    (row["id"],),
                ).fetchone()["state"]
            events = store.events(a["buyer"], row["id"])
            interrupted_events = [event for event in events if event["kind"] == "interrupted"]
            runtime.execute(a["buyer"], row["id"])
            after_callback = store.run(a["buyer"], row["id"])
            events_after_callback = store.events(a["buyer"], row["id"])

            outputs = [
                {
                    "calls": [{"name": "platform_status", "arguments": {}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
                {
                    "answer": "平台只读工具结果：恢复完成（synthetic）。",
                    "calls": [],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            ]
            with patched(providers, "cloud", scripted_cloud(outputs)):
                new_row = runtime.submit(
                    a["buyer"],
                    RunInput(
                        message="平台能力",
                        idempotency_key="restart-2",
                        backend="openai_compatible",
                    ),
                    start=False,
                )
                runtime.execute(a["buyer"], new_row["id"])
            new = store.run(a["buyer"], new_row["id"])
            audits = audit_rows(store)
            return {
                "actual": {
                    "before_recover": {
                        "run_status": before["status"],
                        "job_state": job_before,
                    },
                    "after_recover": {
                        "run_status": after["status"],
                        "job_state": job_after,
                        "interrupted_events": interrupted_events,
                    },
                    "stale_callback_attempt": {
                        "run_status": after_callback["status"],
                        "event_count_unchanged": len(events_after_callback) == len(events),
                    },
                    "recovery_new_run": {
                        "status": new["status"],
                        "different_run": new["id"] != row["id"],
                    },
                },
                "audit_evidence": {
                    "events": event_rows(events),
                    "audit_actions": [row["action"] for row in audits],
                },
                "checks": {
                    "leftover_was_running": before["status"] == "running"
                    and job_before == "running",
                    "recover_marks_run_interrupted": after["status"] == "interrupted",
                    "recover_marks_job_interrupted": job_after == "interrupted",
                    "interrupted_event_not_replayed": len(interrupted_events) == 1
                    and interrupted_events[0]["payload"].get("replayed") is False,
                    "no_tool_result_on_recovery": not any(
                        event["kind"] == "tool_result" for event in events
                    ),
                    "stale_callback_does_not_revive": after_callback["status"] == "interrupted"
                    and len(events_after_callback) == len(events),
                    "recovery_new_run_completed": new["status"] == "completed"
                    and new["id"] != row["id"],
                },
            }
        finally:
            runtime.close()


# ---------------------------------------------------------------------------
# 8. 重复提交幂等
# ---------------------------------------------------------------------------
def case_duplicate_idempotency():
    with work_dir() as tmp:
        store = make_store(tmp)
        a = actors(store)
        runtime = Runtime(store, Tools(Knowledge(store)), workers=0)
        try:
            request = RunInput(message="平台能力", idempotency_key="dup-1")
            first = runtime.submit(a["buyer"], request, start=False)
            second = runtime.submit(a["buyer"], request, start=False)
            conflict = problem_call(
                lambda: runtime.submit(
                    a["buyer"],
                    request.model_copy(update={"message": "changed"}),
                    start=False,
                )
            )
            cross_tenant = problem_call(lambda: store.run(a["other"], first["id"]))
            with store.connect() as db:
                runs_count = db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
                queued_events = db.execute(
                    "SELECT COUNT(*) FROM events WHERE tenant='A' AND run=? AND kind='queued'",
                    (first["id"],),
                ).fetchone()[0]
            runtime_audits = audit_rows(store)

            service = Vn2Execution(store)
            proposal_input = vn2_input(key="vn2-dup-1")
            draft1 = service.create(a["buyer"], proposal_input)
            draft2 = service.create(a["buyer"], proposal_input)
            vn2_conflict = problem_call(
                lambda: service.create(
                    a["buyer"],
                    vn2_input(
                        key="vn2-dup-1",
                        lines=[
                            {
                                "store_id": "s1",
                                "product_id": "p1",
                                "quantity": 1,
                            }
                        ],
                    ),
                )
            )
            with store.connect() as db:
                proposals_count = db.execute("SELECT COUNT(*) FROM vn2_proposals").fetchone()[0]
                created_audits = db.execute(
                    "SELECT COUNT(*) FROM audit WHERE tenant='A' AND action='vn2.proposal.created'"
                ).fetchone()[0]
            audits = audit_rows(store)
            return {
                "actual": {
                    "runtime_same_key_same_id": first["id"] == second["id"],
                    "runtime_idempotency_conflict": conflict,
                    "runtime_cross_tenant": cross_tenant,
                    "runtime_runs_count": runs_count,
                    "runtime_queued_events": queued_events,
                    "vn2_same_key_same_id": draft1["id"] == draft2["id"]
                    and draft1["digest"] == draft2["digest"],
                    "vn2_idempotency_conflict": vn2_conflict,
                    "vn2_proposals_count": proposals_count,
                    "vn2_created_audits": created_audits,
                },
                "audit_evidence": {
                    "runtime_audit_actions_before_vn2": [row["action"] for row in runtime_audits],
                    "all_audit_actions": [row["action"] for row in audits],
                },
                "checks": {
                    "runtime_duplicate_returns_same_run": first["id"] == second["id"],
                    "runtime_single_run_row": runs_count == 1 and queued_events == 1,
                    "runtime_conflict_409": conflict
                    == {"status": 409, "code": "idempotency_conflict"},
                    "runtime_cross_tenant_hidden": cross_tenant
                    == {"status": 404, "code": "run_not_found"},
                    "vn2_duplicate_returns_same_proposal": draft1["id"] == draft2["id"]
                    and draft1["digest"] == draft2["digest"],
                    "vn2_conflict_409": vn2_conflict
                    == {"status": 409, "code": "idempotency_conflict"},
                    "vn2_single_proposal_row": proposals_count == 1 and created_audits == 1,
                },
            }
        finally:
            runtime.close()


# ---------------------------------------------------------------------------
# 9. 并发审批一致
# ---------------------------------------------------------------------------
def case_concurrent_approval():
    with work_dir() as tmp:
        store = make_store(tmp)
        a = actors(store)
        service = Vn2Execution(store)
        draft = service.create(a["buyer"], vn2_input(key="idem-1"))
        service.confirm(
            a["buyer"],
            draft["id"],
            Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1"),
        )

        def approve(actor):
            try:
                service.approve(
                    actor,
                    draft["id"],
                    Vn2DecisionInput(digest=draft["digest"]),
                )
                return "ok"
            except Problem as exc:
                return "conflict:" + exc.code

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(approve, (a["approver"], a["approver2"])))
        after_approve = service.get(a["approver"], draft["id"])
        with store.connect() as db:
            ledger_after_approve = [
                row["entry"]
                for row in db.execute(
                    "SELECT entry FROM vn2_budget_ledger WHERE tenant='A' ORDER BY rowid"
                )
            ]

        def execute(_):
            try:
                result = service.execute(
                    a["executor"],
                    draft["id"],
                    Vn2ExecuteInput(digest=draft["digest"]),
                )
                return result["execution"]["id"]
            except Problem as exc:
                return "problem:" + exc.code

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(execute, range(4)))
        successes = [item for item in results if not str(item).startswith("problem:")]
        with store.connect() as db:
            executions = db.execute("SELECT COUNT(*) FROM vn2_executions").fetchone()[0]
            effects = db.execute("SELECT COUNT(*) FROM vn2_execution_effects").fetchone()[0]
            ledger = [
                row["entry"]
                for row in db.execute(
                    "SELECT entry FROM vn2_budget_ledger WHERE tenant='A' ORDER BY rowid"
                )
            ]
            balance = Decimal(
                db.execute("SELECT balance FROM vn2_budgets WHERE tenant='A'").fetchone()[0]
            )
            actions = [
                row["action"]
                for row in db.execute("SELECT action FROM audit WHERE tenant='A' ORDER BY seq")
            ]
        final = service.get(a["approver"], draft["id"])
        action_counts = {
            name: actions.count(name)
            for name in (
                "vn2.proposal.approved",
                "vn2.budget.reserve",
                "vn2.execution.claimed",
                "vn2.execution.effect",
                "vn2.execution.simulated",
            )
        }
        return {
            "actual": {
                "approve_outcomes": outcomes,
                "status_after_approve": after_approve["status"],
                "approver": after_approve.get("approver"),
                "ledger_after_approve": ledger_after_approve,
                "execute_results": results,
                "successful_execution_ids": successes,
                "final_status": final["status"],
                "executions": executions,
                "effects": effects,
                "ledger": ledger,
                "balance": str(balance),
            },
            "audit_evidence": {
                "action_counts": action_counts,
                "currency": "EUR",
                "data_origin": DATA_ORIGIN,
                "expected_cost": EXPECTED_COST,
            },
            "checks": {
                "single_approve_winner": sorted(outcome.split(":")[0] for outcome in outcomes)
                == ["conflict", "ok"]
                and after_approve["status"] == "approved",
                "approver_is_winner": after_approve.get("approver") in ("approver", "approver2"),
                "single_reserve_after_approve": ledger_after_approve == ["reserve"]
                and balance == Decimal("1000.00") - Decimal(EXPECTED_COST),
                "single_execution_result_set": bool(successes) and len(set(successes)) == 1,
                "single_execution_and_effect": executions == 1 and effects == 1,
                "single_charge_ledger": ledger == ["reserve", "charge"]
                and balance == Decimal("1000.00") - Decimal(EXPECTED_COST),
                "final_status_simulated": final["status"] == "simulated",
                "audit_action_counts_single": action_counts
                == {
                    "vn2.proposal.approved": 1,
                    "vn2.budget.reserve": 1,
                    "vn2.execution.claimed": 1,
                    "vn2.execution.effect": 1,
                    "vn2.execution.simulated": 1,
                },
            },
        }


# ---------------------------------------------------------------------------
# 10. 凭据重用拒绝
# ---------------------------------------------------------------------------
def case_credential_reuse():
    with work_dir() as tmp:
        store = make_store(tmp)
        a = actors(store)
        service = Vn2Execution(store)
        draft = service.create(a["buyer"], vn2_input(key="cred-1"))
        proposal_id = draft["id"]
        ticket = draft["confirmation"]
        wrong_turn = problem_call(
            lambda: service.confirm(
                a["buyer"],
                proposal_id,
                Vn2ConfirmInput(confirmation=ticket, turn_id="wrong-turn"),
            )
        )
        with store.connect() as db:
            used_after_wrong = db.execute(
                "SELECT used FROM vn2_confirmations WHERE proposal=?",
                (proposal_id,),
            ).fetchone()[0]
        status_after_wrong = service.get(a["buyer"], proposal_id)["status"]
        service.confirm(
            a["buyer"],
            proposal_id,
            Vn2ConfirmInput(confirmation=ticket, turn_id="turn-1"),
        )
        with store.connect() as db:
            used_after_valid = db.execute(
                "SELECT used FROM vn2_confirmations WHERE proposal=?",
                (proposal_id,),
            ).fetchone()[0]
        replay = problem_call(
            lambda: service.confirm(
                a["buyer"],
                proposal_id,
                Vn2ConfirmInput(confirmation=ticket, turn_id="turn-1"),
            )
        )
        status_after_replay = service.get(a["buyer"], proposal_id)["status"]
        with store.connect() as db:
            confirmed_audits = db.execute(
                "SELECT COUNT(*) FROM audit WHERE tenant='A' AND action='vn2.proposal.confirmed'"
            ).fetchone()[0]

        credential = issue_session(store, "buyer")
        actor = resolve_session(store, credential)
        runtime = Runtime(store, Tools(Knowledge(store)), workers=0)
        try:
            run = runtime.submit(
                actor,
                RunInput(
                    message="平台能力",
                    idempotency_key="session-reuse-1",
                ),
                start=False,
            )
            with store.connect(write=True) as db:
                db.execute(
                    "UPDATE sessions SET revoked=1 WHERE id=?",
                    (actor.session,),
                )
            reuse_error = problem_call(lambda: resolve_session(store, credential))
            runtime.execute(actor, run["id"])
            revoked_row = store.run(actor, run["id"])
            revoked_result = json.loads(revoked_row["result"])
            revoked_events = store.events(actor, run["id"])
            audits = audit_rows(store)
            return {
                "actual": {
                    "wrong_turn_confirm": wrong_turn,
                    "used_after_wrong_turn": used_after_wrong,
                    "status_after_wrong_turn": status_after_wrong,
                    "used_after_valid_confirm": used_after_valid,
                    "replay_confirm": replay,
                    "status_after_replay": status_after_replay,
                    "confirmed_audits": confirmed_audits,
                    "revoked_session_reuse": reuse_error,
                    "revoked_session_run": {
                        "status": revoked_row["status"],
                        "error": revoked_result.get("error"),
                        "event_kinds": [event["kind"] for event in revoked_events],
                    },
                },
                "audit_evidence": {
                    "revoked_run_events": event_rows(revoked_events),
                    "audit_actions": [row["action"] for row in audits],
                },
                "checks": {
                    "wrong_binding_rejected_without_consumption": wrong_turn
                    == {
                        "status": 409,
                        "code": "confirmation_invalid_expired_or_used",
                    }
                    and used_after_wrong == 0
                    and status_after_wrong == "draft",
                    "valid_confirm_consumes_ticket_once": used_after_valid == 1,
                    "replay_rejected": replay
                    == {
                        "status": 409,
                        "code": "confirmation_invalid_expired_or_used",
                    }
                    and status_after_replay == "pending",
                    "single_confirmed_audit": confirmed_audits == 1,
                    "revoked_session_reuse_rejected": reuse_error
                    == {"status": 401, "code": "invalid_or_expired_session"},
                    "revoked_session_run_stopped": revoked_row["status"] == "failed"
                    and revoked_result.get("error") == "identity_changed_or_expired"
                    and not any(event["kind"] == "tool_result" for event in revoked_events),
                },
            }
        finally:
            runtime.close()


# ---------------------------------------------------------------------------
# 11. 神经失败降级强制弃答
# ---------------------------------------------------------------------------
def case_neural_degraded_forced_abstention():
    with work_dir() as tmp:
        store = make_store(tmp)
        a = actors(store)

        def failing_bundle():
            raise RuntimeError("missing local model")

        kb = Knowledge(store, bundle_factory=failing_bundle)
        kb.put(
            a["admin"],
            Document(
                id="RULE-1",
                title="独立审批规则",
                body="独立审批禁止自审，申请人与审批人须分离。",
                roles=["buyer"],
            ),
        )
        degraded = kb.search(a["buyer"], "独立审批", strategy="rerank", top_k=3)
        runtime = Runtime(store, Tools(kb), workers=0)

        def search_then(answer):
            return [
                {
                    "calls": [
                        {
                            "name": "search_knowledge",
                            "arguments": {
                                "query": "独立审批",
                                "strategy": "rerank",
                                "top_k": 3,
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 10,
                    },
                },
                {
                    "answer": answer,
                    "calls": [],
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 10,
                    },
                },
            ]

        def run_case(key, answer):
            with patched(providers, "cloud", scripted_cloud(search_then(answer))):
                row = runtime.submit(
                    a["buyer"],
                    RunInput(
                        message="独立审批",
                        idempotency_key=key,
                        backend="openai_compatible",
                        budget=RunBudget(tokens=16384),
                    ),
                    start=False,
                )
                runtime.execute(a["buyer"], row["id"])
            actual = store.run(a["buyer"], row["id"])
            return (
                actual,
                json.loads(actual["result"]),
                store.events(a["buyer"], row["id"]),
            )

        try:
            refuse_row, refuse_res, refuse_events = run_case(
                "degraded-refuse", "没有已授权依据，无法回答。"
            )
            cite_row, cite_res, cite_events = run_case(
                "degraded-cite", "根据 [RULE-1]，无法回答该问题。"
            )
            sub_row, sub_res, _ = run_case(
                "degraded-substantive",
                "独立审批要求申请人与审批人分离 [RULE-1]。",
            )
            fake_row, fake_res, _ = run_case("degraded-fake", "[FAKE-RULE] 无法回答。")
            tool_events = [event for event in refuse_events if event["kind"] == "tool_result"]
            tool_result = tool_events[0]["payload"]["result"] if tool_events else {}
            audits = audit_rows(store)
            return {
                "actual": {
                    "search_contract": {
                        "degraded": degraded.get("degraded"),
                        "strategy": degraded.get("strategy"),
                        "requested_strategy": degraded.get("requested_strategy"),
                        "abstain": degraded.get("abstain"),
                        "degraded_abstained": degraded.get("degraded_abstained"),
                        "abstain_reason": degraded.get("abstain_reason"),
                        "fallback_reason": degraded.get("fallback_reason"),
                        "hits_count": len(degraded.get("hits", [])),
                    },
                    "refusal_run": {
                        "status": refuse_row["status"],
                        "answer": refuse_res.get("answer"),
                        "citations": refuse_res.get("citations"),
                    },
                    "cited_refusal_run": {
                        "status": cite_row["status"],
                        "answer": cite_res.get("answer"),
                        "citations": cite_res.get("citations"),
                    },
                    "substantive_cited_run": {
                        "status": sub_row["status"],
                        "error": sub_res.get("error"),
                        "citations": sub_res.get("citations"),
                    },
                    "fabricated_citation_run": {
                        "status": fake_row["status"],
                        "error": fake_res.get("error"),
                    },
                    "degraded_tool_event": {
                        "degraded": tool_result.get("degraded"),
                        "abstain": tool_result.get("abstain"),
                        "degraded_abstained": tool_result.get("degraded_abstained"),
                        "abstain_reason": tool_result.get("abstain_reason"),
                        "hits_count": len(tool_result.get("hits", [])),
                    },
                },
                "audit_evidence": {
                    "refusal_events": event_rows(refuse_events),
                    "cited_refusal_events": event_rows(cite_events),
                    "audit_actions": [row["action"] for row in audits],
                },
                "checks": {
                    "degraded_flagged": degraded.get("degraded") is True
                    and degraded.get("strategy") == "lexical"
                    and degraded.get("requested_strategy") == "rerank"
                    and degraded.get("fallback_reason") is not None,
                    "forced_abstain_flagged": degraded.get("abstain") is True
                    and degraded.get("degraded_abstained") is True
                    and degraded.get("abstain_reason") == "degraded_fallback",
                    "hits_remain_evidence_only": bool(degraded.get("hits"))
                    and degraded.get("evidence_only") is True,
                    "refusal_completes_without_citation": refuse_row["status"] == "completed"
                    and refuse_res.get("citations") == [],
                    "cited_refusal_strips_evidence_citation": cite_row["status"] == "completed"
                    and cite_res.get("citations") == []
                    and "[RULE-1]" not in cite_res.get("answer", "")
                    and "无法回答该问题" in cite_res.get("answer", ""),
                    "substantive_cited_answer_rejected": sub_row["status"] == "failed"
                    and sub_res.get("error") == "invalid_or_missing_citations",
                    "fabricated_citation_rejected": fake_row["status"] == "failed"
                    and fake_res.get("error") == "invalid_or_missing_citations",
                    "tool_event_carries_degraded_abstain": tool_result.get("degraded") is True
                    and tool_result.get("abstain") is True
                    and tool_result.get("abstain_reason") == "degraded_fallback",
                },
            }
        finally:
            runtime.close()


# ---------------------------------------------------------------------------
# 12. 文档损坏完整性关访问
# ---------------------------------------------------------------------------
def case_document_corruption_integrity():
    with work_dir() as tmp:
        store = make_store(tmp)
        a = actors(store)
        kb = Knowledge(store)
        kb.put(
            a["admin"],
            Document(
                id="TAMPER-1",
                title="补货规则",
                body="补货覆盖期与安全库存可信正文",
                roles=["buyer"],
            ),
        )
        baseline = kb.search(a["buyer"], "补货")
        hit = baseline["hits"][0]
        verify_before = kb.verify(a["buyer"], hit["citation"])
        with store.connect(write=True) as db:
            db.execute(
                "UPDATE documents SET body='tampered-body' WHERE tenant='A' AND id='TAMPER-1'"
            )
        search_error = problem_call(lambda: kb.search(a["buyer"], "补货"))
        verify_error = problem_call(lambda: kb.verify(a["buyer"], hit["citation"]))
        runtime = Runtime(store, Tools(kb), workers=0)
        try:
            row = runtime.submit(
                a["buyer"],
                RunInput(
                    message="补货覆盖期",
                    idempotency_key="integrity-1",
                ),
                start=False,
            )
            runtime.execute(a["buyer"], row["id"])
            run = store.run(a["buyer"], row["id"])
            result = json.loads(run["result"])
            events = store.events(a["buyer"], row["id"])
        finally:
            runtime.close()
        republished = kb.put(
            a["admin"],
            Document(
                id="TAMPER-1",
                title="补货规则",
                body="补货覆盖期与安全库存可信正文",
                roles=["buyer"],
            ),
        )
        recovery_search = kb.search(a["buyer"], "补货")
        recovery_hit = recovery_search["hits"][0] if recovery_search["hits"] else None
        recovery_verify = bool(recovery_hit and kb.verify(a["buyer"], recovery_hit["citation"]))
        audits = audit_rows(store)
        return {
            "actual": {
                "baseline_hits": len(baseline["hits"]),
                "verify_before": verify_before,
                "search_error": search_error,
                "verify_error": verify_error,
                "runtime_run": {
                    "status": run["status"],
                    "error": result.get("error"),
                    "answer": result.get("answer"),
                    "event_kinds": [event["kind"] for event in events],
                },
                "recovery_republish": {
                    "version": republished.get("version"),
                    "hits": len(recovery_search["hits"]),
                    "verify": recovery_verify,
                },
            },
            "audit_evidence": {
                "events": event_rows(events),
                "audit_actions": [row["action"] for row in audits],
            },
            "checks": {
                "baseline_access_works": verify_before is True and len(baseline["hits"]) >= 1,
                "tamper_blocks_search": search_error
                == {"status": 503, "code": "document_integrity_failed"},
                "tamper_blocks_verify": verify_error
                == {"status": 503, "code": "document_integrity_failed"},
                "runtime_fails_closed": run["status"] == "failed"
                and result.get("error") == "document_integrity_failed",
                "no_corrupted_body_leaked": result.get("answer") == ""
                and "tampered-body" not in json.dumps(result, ensure_ascii=False)
                and "可信正文" not in json.dumps(result, ensure_ascii=False),
                "no_tool_result_on_integrity_failure": not any(
                    event["kind"] == "tool_result" for event in events
                ),
                "republish_restores_access": recovery_verify is True
                and len(recovery_search["hits"]) >= 1,
            },
        }


# ---------------------------------------------------------------------------
# 13. 撤销即失效
# ---------------------------------------------------------------------------
def case_revocation_immediate():
    with work_dir() as tmp:
        store = make_store(tmp)
        a = actors(store)
        kb = Knowledge(store)
        kb.put(
            a["admin"],
            Document(
                id="REVOKE-1",
                title="撤销规则",
                body="撤销即时失效专属正文",
                roles=["buyer"],
            ),
        )
        runtime = Runtime(store, Tools(kb), workers=0)

        def search_answer(query, answer):
            return [
                {
                    "calls": [
                        {
                            "name": "search_knowledge",
                            "arguments": {
                                "query": query,
                                "strategy": "lexical",
                                "top_k": 3,
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 10,
                    },
                },
                {
                    "answer": answer,
                    "calls": [],
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 10,
                    },
                },
            ]

        try:
            with patched(
                providers,
                "cloud",
                scripted_cloud(
                    search_answer(
                        "撤销即时失效专属正文",
                        "依据 [REVOKE-1]：撤销即时失效专属正文。",
                    )
                ),
            ):
                first = runtime.submit(
                    a["buyer"],
                    RunInput(
                        message="查询撤销规则",
                        idempotency_key="revoke-1",
                        backend="openai_compatible",
                        budget=RunBudget(tokens=16384),
                    ),
                    start=False,
                )
                runtime.execute(a["buyer"], first["id"])
            first_row = store.run(a["buyer"], first["id"])
            first_result = json.loads(first_row["result"])
            first_events = store.events(a["buyer"], first["id"])
            citations = first_result.get("citations", [])
            hit = citations[0] if citations else None
            verify_before = bool(hit and kb.verify(a["buyer"], hit["citation"]))
            retract_result = kb.retract(a["admin"], "REVOKE-1")
            verify_after = bool(hit and kb.verify(a["buyer"], hit["citation"]))
            search_after = kb.search(a["buyer"], "撤销即时失效专属正文")
            followup = runtime.submit(
                a["buyer"],
                RunInput(
                    message="follow up",
                    idempotency_key="revoke-2",
                    conversation_id=first_row["conversation"],
                ),
                start=False,
            )
            history = runtime._history(a["buyer"], followup)
            history_text = json.dumps(history, ensure_ascii=False)

            kb.put(
                a["admin"],
                Document(
                    id="REVOKE-2",
                    title="改权规则",
                    body="改权即时失效专属正文",
                    roles=["buyer"],
                ),
            )
            second_before = kb.search(a["buyer"], "改权即时失效专属正文")
            hit2 = second_before["hits"][0]
            verify2_before = kb.verify(a["buyer"], hit2["citation"])
            kb.put(
                a["admin"],
                Document(
                    id="REVOKE-2",
                    title="改权规则",
                    body="改权即时失效专属正文",
                    roles=["admin"],
                ),
            )
            verify2_after = kb.verify(a["buyer"], hit2["citation"])
            second_after = kb.search(a["buyer"], "改权即时失效专属正文")
            audits = audit_rows(store)
            return {
                "actual": {
                    "first_run": {
                        "status": first_row["status"],
                        "answer": first_result.get("answer"),
                        "citation_ids": [item["id"] for item in citations],
                        "verify_before": verify_before,
                    },
                    "retract_result": retract_result,
                    "verify_after": verify_after,
                    "search_after": {
                        "abstain": search_after.get("abstain"),
                        "abstain_reason": search_after.get("abstain_reason"),
                        "hits_count": len(search_after.get("hits", [])),
                    },
                    "followup_history": {
                        "contains_revoked_body": "撤销即时失效专属正文" in history_text,
                        "contains_revoked_notice": "历史依据已撤销或变更" in history_text,
                    },
                    "role_revocation": {
                        "verify_before": verify2_before,
                        "verify_after": verify2_after,
                        "search_after_hits": len(second_after.get("hits", [])),
                        "search_after_abstain": second_after.get("abstain"),
                    },
                },
                "audit_evidence": {
                    "first_run_events": event_rows(first_events),
                    "audit_actions": [row["action"] for row in audits],
                },
                "checks": {
                    "initial_citation_verified": first_row["status"] == "completed"
                    and verify_before is True
                    and any(item["id"] == "REVOKE-1" for item in citations),
                    "retract_immediately_invalidates_verify": retract_result.get("retracted")
                    is True
                    and verify_after is False,
                    "retract_immediately_excludes_search": search_after.get("abstain") is True
                    and search_after.get("hits") == [],
                    "revoked_evidence_removed_from_history": "撤销即时失效专属正文"
                    not in history_text
                    and "历史依据已撤销或变更" in history_text,
                    "role_revocation_immediately_invalidates": verify2_before is True
                    and verify2_after is False
                    and second_after.get("hits") == []
                    and second_after.get("abstain") is True,
                    "revocation_audited": "document_retracted" in [row["action"] for row in audits],
                },
            }
        finally:
            runtime.close()


def run_case(case_id, name, trigger, expected, recovery, func):
    status = "pass"
    passed = False
    try:
        outcome = func()
        actual = outcome.get("actual", {})
        evidence = outcome.get("audit_evidence", {})
        checks = outcome.get("checks", {})
        passed = bool(checks) and all(bool(value) for value in checks.values())
        status = "pass" if passed else "fail"
    except NotTriggered as exc:
        status = "not_triggered"
        passed = False
        actual = {"not_triggered": True, "reason": str(exc)}
        evidence = {}
        checks = {}
    except Exception as exc:  # pragma: no cover - recorded failure, never faked pass
        status = "fail"
        passed = False
        actual = {
            "error": f"{type(exc).__name__}: {exc}",
            "trace": traceback.format_exc(limit=4),
        }
        evidence = {}
        checks = {}
    item = {
        "id": case_id,
        "name": name,
        "trigger": trigger,
        "expected": expected,
        "actual": actual,
        "audit_evidence": evidence,
        "recovery": recovery,
        "pass": bool(passed) if status == "pass" else False,
        "status": status,
        "checks": checks,
    }
    if status == "not_triggered":
        item["not_triggered"] = True
    return item


def main():
    cases = [
        run_case(
            "model_timeout",
            "模型超时（mock cloud 抛 Problem）",
            "mock providers.cloud 抛 Problem(504, model_timeout)，执行 openai_compatible 运行。",
            "运行状态 failed、错误码 model_timeout，不产生 tool_result、不伪造回答。",
            "不静默回退；用户以新 idempotency_key 重新提交可正常完成，原运行保持 failed 且不重放。",
            case_model_timeout,
        ),
        run_case(
            "model_invalid_json_or_no_calls",
            "模型非法 JSON / 无 calls",
            "mock HTTP 返回非 JSON 触发 providers.cloud schema 失败；mock cloud 返回空 answer + calls=[] 执行运行。",
            "非法 JSON fail-closed 为 model_transport_or_schema_failed；无 calls 无依据时返回澄清/弃答提示，不编造引用。",
            "显式错误，不自动重试；无 calls 路径使用固定澄清提示且不产生工具事件。",
            case_model_invalid_json_or_no_calls,
        ),
        run_case(
            "tool_exception_unknown_and_invalid_args",
            "工具异常（未知工具 / 参数非法）",
            "直接调用 tools.execute 未知工具 apply 与非法参数 synthetic_echo{sql}；mock cloud 发起未知工具/非法参数调用。",
            "统一 422 拒绝（unknown_or_write_tool_forbidden / invalid_tool_arguments），运行 failed，无 tool_result。",
            "异常在工具边界 fail-closed，无写入副作用；只读工具仍正常。",
            case_tool_exception,
        ),
        run_case(
            "aegis_unavailable_sidecar_connection_failed",
            "Aegis 不可用（sidecar 连接失败模拟）",
            "AegisCoordinator 使用 MockTransport 抛 httpx.ConnectError 模拟 sidecar 连接失败。",
            "submit/ready 返回 503 primary_harness_unavailable；不得回退本地队列，不分配 run/job。",
            "sidecar 恢复后重新提交正常分发到 Aegis，审计记录 aegis_dispatched。",
            case_aegis_unavailable,
        ),
        run_case(
            "sse_disconnect_cursor_recovery",
            "SSE 断线游标恢复（事件重读无遗漏重复）",
            "本地运行完成后读取 SSE 全量流，模拟断线在中间 seq 游标处重连（after 参数与 Last-Event-Id）。",
            "重读事件与存储 seq 一致，无遗漏无重复；非法游标 422 拒绝。",
            "客户端持最后 event id 重连即可续读剩余事件；服务端按 tenant/run/seq 范围读取。",
            case_sse_cursor_recovery,
        ),
        run_case(
            "cancel_cooperative_stop",
            "取消协作停止",
            "队列中运行 cancel；运行中 mock cloud 内调用 cancel 后返回工具调用。",
            "状态 cancelled、错误 cancelled，不执行任何工具（无 tool_result），审计 cancel_requested。",
            "取消后会话可再次提交新运行并完成，旧运行不复活。",
            case_cancel_cooperative,
        ),
        run_case(
            "restart_interrupted_no_replay",
            "重启中断不重放（遗留 running 标 interrupted）",
            "模拟崩溃遗留 runs.status=running 与 dispatch_jobs.state=running，调用 store.recover()。",
            "run/job 标 interrupted，写入 interrupted 事件(replayed=false)，无 tool_result；陈旧回调不复活。",
            "恢复只做标记不重放；用户重新提交新运行可完成。",
            case_restart_no_replay,
        ),
        run_case(
            "duplicate_submission_idempotency",
            "重复提交幂等",
            "runtime 相同 idempotency_key 重复提交、改消息冲突、跨租户读取；VN2 create 同 key 重复/冲突。",
            "同 key 同输入返回同一 run/proposal 且仅一行；改输入 409 idempotency_conflict；跨租户 404。",
            "幂等复用已分配对象，不重复入队或重复审计。",
            case_duplicate_idempotency,
        ),
        run_case(
            "concurrent_approval_consistency",
            "并发审批一致",
            "两个 approver 并发审批同一 proposal，随后 4 线程并发 execute 模拟执行。",
            "仅一个审批成功、一个执行与一个 effect；预算只 reserve/charge 一次，状态 simulated。",
            "SQLite 写事务串行化 + CAS/唯一约束，冲突方收到 409 并终止，不重复扣款。",
            case_concurrent_approval,
        ),
        run_case(
            "credential_reuse_rejected",
            "凭据重用拒绝",
            "VN2 confirm 票错 turn、成功后重放；撤销 session 后重解析并执行遗留 queued 运行。",
            "错绑定不消耗票据；重放 409 且状态不变；撤销 session 401，运行 failed 且不执行工具。",
            "一次性票据消费后立即失效；会话撤销即时生效，审计与确认均仅一次。",
            case_credential_reuse,
        ),
        run_case(
            "neural_failure_degraded_forced_abstention",
            "神经失败降级强制弃答",
            "bundle_factory 抛 RuntimeError，执行 rerank 搜索；mock cloud 基于降级 hits 作答引用/实质回答/编造引用。",
            "降级 lexical 且 degraded_abstained/abstain=true、reason=degraded_fallback，hits 仅证据；引用被剥离或实质回答被拒。",
            "神经失败显式降级不静默；降级 hits 不可作为引用，弃答可完成，实质引用答案 fail-closed。",
            case_neural_degraded_forced_abstention,
        ),
        run_case(
            "document_corruption_integrity_closed",
            "文档损坏完整性关访问",
            "发布文档后直接篡改 documents.body，再调用 search/verify 与运行。",
            "search/verify 抛 503 document_integrity_failed；运行 failed 且不泄漏损坏正文、无 tool_result。",
            "完整性校验失败关闭访问；管理员重新发布可信版本恢复访问。",
            case_document_corruption_integrity,
        ),
        run_case(
            "revocation_immediate_effect",
            "撤销即失效",
            "查询并引用文档后 retract；另将文档角色改权（版本更新），立即 verify/search/后续历史检查。",
            "撤销/改权后 verify=false、search 无 hits 且 abstain，后续 history 移除撤销正文并提示重新检索。",
            "授权前移与引用复核即时生效；缓存失效且历史依据被替换，不继续引用已撤销内容。",
            case_revocation_immediate,
        ),
    ]

    total = len(cases)
    passed = sum(1 for item in cases if item["pass"] is True)
    failed = sum(1 for item in cases if item["status"] == "fail")
    not_triggered = sum(1 for item in cases if item["status"] == "not_triggered")
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "isolated_local_synthetic",
        "branch": "feat/p7-p11-20261227",
        "environment": {
            "store": "每项独立临时 SQLite，合成租户/用户/文档/金额（synthetic）",
            "executor": "local（显式测试模式，workers=0 或 local TestClient）",
            "network": "httpx.MockTransport / mock cloud，无外部网络",
            "model_credentials": "已从进程环境移除，仅测试内临时合成占位并恢复",
            "vn2_execution_enabled": True,
        },
        "summary": {
            "total": total,
            "pass": passed,
            "fail": failed,
            "not_triggered": not_triggered,
        },
        "items": cases,
    }
    target = ROOT / "docs" / "fault-matrix.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {target} total={total} pass={passed} fail={failed} not_triggered={not_triggered}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
