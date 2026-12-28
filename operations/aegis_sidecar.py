"""Thin runner hosted by the original Harness interpreter; no platform model/tool execution here."""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import urlparse

import httpx

PROTOCOL = "operations-aegis/1"


def create_sidecar():
    root = Path(os.environ["OPS_AEGIS_ROOT"]).resolve()
    if not (root / "aegis_agent/service/execution.py").is_file():
        raise RuntimeError("Original Aegis source unavailable")
    sys.path.insert(0, str(root))
    from aegis_agent.service import ExecutionService, RunCancelled, create_app

    token = os.getenv("OPS_INTERNAL_TOKEN", "")
    if not token or not os.getenv("AEGIS_SERVICE_TOKEN") or os.getenv("AEGIS_REQUIRE_AUTH") != "1":
        raise RuntimeError("Authenticated platform and Aegis services are required")
    base = os.environ["OPS_PLATFORM_CALLBACK_URL"].rstrip("/")
    url = urlparse(base)
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "localhost"}
        or url.username
        or url.password
        or url.query
        or url.fragment
        or url.path not in {"", "/"}
    ):
        raise RuntimeError("Fixed loopback callback required")
    service = None

    def runner(value, cancellation_token):
        if (
            not isinstance(value, dict)
            or set(value) != {"platform_run_id"}
            or not isinstance(value["platform_run_id"], str)
            or len(value["platform_run_id"]) != 32
            or any(char not in "0123456789abcdef" for char in value["platform_run_id"])
        ):
            raise RuntimeError("Only platform run identifiers are accepted")
        run = value["platform_run_id"]
        path = "/internal/aegis/runs/" + run
        binding = {"remote_id": cancellation_token.run_id}
        client = httpx.Client(
            base_url=base,
            headers={"Authorization": "Bearer " + token},
            trust_env=False,
            follow_redirects=False,
            timeout=140,
        )
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="platform-http")

        def execute():
            response = client.post(path + "/execute", json=binding)
            if response.status_code != 200:
                raise RuntimeError("Platform execution request failed")
            return response.json()

        cursor = 0

        def progress():
            nonlocal cursor
            response = client.post(path + "/progress", json={**binding, "after": cursor}, timeout=3)
            if response.status_code != 200:
                raise RuntimeError("Platform observation channel failed")
            body = response.json()
            for event in body["events"]:
                cursor = max(cursor, int(event["seq"]))
                if event["kind"] == "tool_result":
                    # Store pointers only. Authorized content remains in the platform.
                    service.append_event(
                        cancellation_token.run_id,
                        "platform.tool_result",
                        {
                            "platform_run_id": run,
                            "local_seq": event["seq"],
                        },
                    )

        started = time.monotonic()
        future = pool.submit(execute)
        try:
            while not future.done():
                if cancellation_token.cancelled:
                    try:
                        client.post(path + "/cancel", json=binding, timeout=3)
                    except httpx.HTTPError:
                        pass
                # Execution callback may still be binding the remote ID on its first tick.
                if time.monotonic() - started > 0.15:
                    progress()
                # Wake on completion while preserving the cancellation polling ceiling.
                wait((future,), timeout=0.1)
            result = future.result()
            progress()
            if cancellation_token.cancelled or result["status"] == "cancelled":
                raise RunCancelled()
            if result["status"] not in {"completed", "clarification_needed"}:
                raise RuntimeError("Platform read-only run did not complete")
            return {
                "platform_run_id": run,
                "platform_status": result["status"],
                "usage": result["usage"],
                "protocol": PROTOCOL,
            }
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            client.close()

    db = Path(os.environ["OPS_AEGIS_DB"])
    db.parent.mkdir(parents=True, exist_ok=True)
    service = ExecutionService(
        db,
        runner=runner,
        max_workers=2,
        run_heartbeat_interval=0.25,
        reconcile_interval=0.5,
        heartbeat_ttl=3,
    )
    app = create_app(service=service, heartbeat_interval=0.5, poll_interval=0.05)

    @app.get("/platform/metadata")
    def metadata():
        return {
            "protocol": PROTOCOL,
            "runner": "platform_read_only",
            "auth_required": True,
            "tools": "platform_READ_registry_only",
            "source": "original_aegis_project",
            "process_id": os.getpid(),
            "model_key_present": bool(
                os.getenv("OPS_MODEL_API_KEY") or os.getenv("BAILIAN_API_KEY")
            ),
        }

    return app
