"""Feasibility proof using the user's real Aegis source and a loopback HTTP service.

Run with the Harness project's interpreter. No model calls, installations or repo changes.
"""

import argparse
import json
import os
import secrets
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aegis-root", type=Path, required=True)
    parser.add_argument("--platform-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    aegis_root = args.aegis_root.resolve()
    platform_root = args.platform_root.resolve()
    sys.path.insert(0, str(platform_root))
    sys.path.insert(0, str(aegis_root))
    import httpx
    import uvicorn
    from aegis_agent.service import RunCancelled, create_app

    from operations.harness import HarnessBridge
    from operations.knowledge import Knowledge
    from operations.runtime import Runtime
    from operations.schemas import RunInput
    from operations.security import Problem, issue_session, resolve_session
    from operations.storage import Store
    from operations.tools import Tools

    # Configure only this probe process. Never print or persist the service credential.
    os.environ["AEGIS_REQUIRE_AUTH"] = "1"
    os.environ["AEGIS_SERVICE_TOKEN"] = secrets.token_urlsafe(32)
    os.environ["AEGIS_SERVICE_TOKENS"] = ""
    os.environ["AEGIS_SERVICE_SUBJECT"] = "synthetic-platform-probe"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checks = []
    calls = []
    blocking = threading.Event()
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        store = Store(Path(folder) / "platform.sqlite")
        store.initialize()
        with store.connect(write=True) as db:
            db.execute(
                "INSERT INTO users(id,tenant,role) VALUES('probe','synthetic-probe','buyer')"
            )
        actor = resolve_session(store, issue_session(store, "probe"))
        tools = Tools(Knowledge(store))
        assert all(spec["risk"] == "read" for spec in tools.metadata())

        def runner(value, cancellation_token):
            if value.get("permissions") != ["platform:read"]:
                raise RuntimeError("READ permissions required")
            if (value.get("tenant_id"), value.get("actor_id")) != (actor.tenant, actor.id):
                raise RuntimeError("Trusted probe identity mismatch")
            if value["message"] == "cancel-probe":
                blocking.set()
                while not cancellation_token.cancelled:
                    time.sleep(0.01)
                raise RunCancelled()

            class BoundRuntime(Runtime):
                def _guard(self, context, run_id, deadline):
                    if cancellation_token.cancelled:
                        raise Problem(409, "cancelled")
                    return super()._guard(context, run_id, deadline)

            runtime = BoundRuntime(store, tools)
            try:
                request = RunInput(
                    message=value["message"], idempotency_key=cancellation_token.run_id
                )
                run = runtime.submit(actor, request, start=False)
                runtime.execute(actor, run["id"])
                actual = store.run(actor, run["id"])
                if actual["status"] != "completed":
                    raise RuntimeError("Probe platform run failed")
                result = json.loads(actual["result"])
                calls.append("read_only_reference")
                return {
                    "data_origin": "synthetic:platform",
                    "business_writes": 0,
                    "answer": result["answer"],
                    "platform_status": actual["status"],
                }
            finally:
                runtime.close()

        app = create_app(
            db_path=Path(folder) / "aegis.sqlite",
            runner=runner,
            max_workers=1,
            heartbeat_interval=0.1,
            poll_interval=0.02,
        )
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", access_log=False)
        )
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.01)
            assert server.started
            base = f"http://127.0.0.1:{port}"
            bridge = HarnessBridge(store, url=base, token=os.environ["AEGIS_SERVICE_TOKEN"])
            request = RunInput(message="平台能力", idempotency_key="real-aegis-probe")
            run = bridge.submit(actor, request)
            assert bridge.submit(actor, request)["id"] == run["id"]
            checks.append("bridge_idempotency")
            for _ in range(200):
                status = bridge.get(actor, run["id"])["status"]
                if status not in ("queued", "running"):
                    break
                time.sleep(0.01)
            assert status == "succeeded"
            checks.append("real_aegis_executes_platform_read_agent")
            events = list(bridge.events(actor, run["id"]))
            assert events and events[-1]["kind"] == "succeeded"
            checks.append("real_run_prefixed_sse_translated")
            resumed = list(bridge.events(actor, run["id"], after=events[0]["seq"]))
            assert all(event["seq"] > events[0]["seq"] for event in resumed)
            checks.append("sse_cursor_resume")
            with httpx.Client(base_url=base, trust_env=False, timeout=5) as client:
                assert client.get("/runs").status_code == 401
                checks.append("real_aegis_auth_required")
                headers = {"Authorization": "Bearer " + os.environ["AEGIS_SERVICE_TOKEN"]}
                payload = {
                    "input": {
                        "message": "平台能力",
                        "permissions": ["platform:read"],
                        "tenant_id": actor.tenant,
                        "actor_id": actor.id,
                    },
                    "idempotency_key": "direct-real-aegis",
                }
                first = client.post("/runs", json=payload, headers=headers)
                second = client.post("/runs", json=payload, headers=headers)
                assert first.status_code == second.status_code == 202
                assert first.json()["id"] == second.json()["id"]
                checks.append("real_aegis_service_idempotency")
            pending = bridge.submit(
                actor, RunInput(message="cancel-probe", idempotency_key="cancel")
            )
            assert blocking.wait(3)
            bridge.get(actor, pending["id"], cancel=True)
            for _ in range(200):
                status = bridge.get(actor, pending["id"])["status"]
                if status == "cancelled":
                    break
                time.sleep(0.01)
            assert status == "cancelled"
            checks.append("real_aegis_cooperative_cancel")
            assert calls
        finally:
            server.should_exit = True
            thread.join(10)
            sock.close()
    report = {
        "status": "passed",
        "data_origin": "synthetic:platform",
        "aegis_source": str(aegis_root),
        "transport": "real_loopback_http",
        "runner": "injected_platform_read_only_reference",
        "checks": checks,
        "business_writes": 0,
        "cloud_calls": 0,
        "limitations": [
            "隔离可行性联调，不是常驻正式接线",
            "主 /api/runs 仍使用本地 runtime，尚未切为 Aegis 主路径",
            "未验证实际云模型、生产租户映射或跨进程部署",
        ],
    }
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Real Aegis feasibility probe passed:", len(checks), "checks; business writes 0")


if __name__ == "__main__":
    main()
