"""Real two-process Aegis primary-path integration/fault smoke, synthetic data only."""

import argparse
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import httpx

from operations.maintenance import seed
from operations.postgres_store import store_from_environment, tables

ROOT = Path(__file__).resolve().parents[1]


def unused_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def login(base, local, label):
    credential = json.loads((local / "credentials" / (label + ".json")).read_text())["credential"]
    client = httpx.Client(base_url=base, trust_env=False, timeout=15, headers={"X-Ops-UI": "1"})
    response = client.post("/api/auth/login", json={"credential": credential})
    assert response.status_code == 200
    return client


def terminal(client, run):
    for _ in range(150):
        result = client.get("/api/runs/" + run)
        assert result.status_code == 200
        value = result.json()
        if value["status"] not in {"queued", "running"}:
            return value
        time.sleep(0.05)
    raise AssertionError("Run did not settle")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aegis-root", type=Path, required=True)
    parser.add_argument("--load", action="store_true", help="Run isolated closed-loop probes")
    parser.add_argument("--storage", choices=["sqlite", "postgres"], default="sqlite")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/aegis-primary-validation.json")
    args = parser.parse_args()
    os.environ["OPS_STORAGE"] = args.storage
    logs = Path(os.getenv("OPS_TEST_LOG_DIR", str(ROOT / "logs")))
    logs.mkdir(exist_ok=True)
    checks = []
    cloud_started = threading.Event()
    cloud_calls = []

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            message = body["messages"][-1].get("content", "")
            cloud_calls.append(message)
            cloud_started.set()
            time.sleep(4 if message == "WAIT_FOR_CRASH" else 1.2)
            payload = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "test"}}]}
            ).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=model.serve_forever, daemon=True).start()
    process = None
    clients = []
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with tempfile.TemporaryDirectory(dir=logs, ignore_cleanup_errors=True) as folder:
        local = Path(folder)
        aegis_db = local / "dedicated-aegis/runs.sqlite"
        store = store_from_environment(local / "platform.sqlite")
        store.initialize()
        with store.system_scope():
            if args.storage == "postgres":
                with store.connect() as db:
                    if db.execute("SELECT current_database()").fetchone()[0] != "xy_stack":
                        raise RuntimeError("only a disposable xy_stack database may be tested")
                    if any(db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables()):
                        raise RuntimeError("disposable stack database must be empty")
            seed(store, local)
        platform_port, aegis_port = unused_port(), unused_port()
        base = f"http://127.0.0.1:{platform_port}"
        env = {k: v for k, v in os.environ.items() if "API_KEY" not in k.upper()}
        env.update(
            {
                "OPS_LOCAL_DIR": str(local),
                "VN2_EXECUTION_ENABLED": "0",
                "OPS_STACK_LOG_DIR": str(local / "stack-logs"),
                "OPS_MODEL_BASE_URL": f"http://127.0.0.1:{model.server_port}/v1",
                "OPS_MODEL_NAME": "synthetic-http-fixture",
                "OPS_MODEL_API_KEY": "synthetic-fixture-value-not-a-real-key",
            }
        )

        def start():
            command = [
                sys.executable,
                "-m",
                "scripts.serve_stack",
                "--aegis-root",
                str(args.aegis_root),
                "--platform-port",
                str(platform_port),
                "--aegis-port",
                str(aegis_port),
                "--aegis-db",
                str(aegis_db),
            ]
            child = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
            )
            for _ in range(300):
                if child.poll() is not None:
                    raise RuntimeError("Stack exited; inspect logs/stack-*.err.log")
                try:
                    response = httpx.get(base + "/health/ready", timeout=0.5, trust_env=False)
                    if response.status_code == 200:
                        return child
                except httpx.HTTPError:
                    pass
                time.sleep(0.1)
            raise RuntimeError("Stack startup timed out")

        try:
            process = start()
            buyer, approver, other = (
                login(base, local, label) for label in ("buyer-A", "approver-A", "admin-B")
            )
            clients.extend([buyer, approver, other])
            caps = buyer.get("/api/capabilities").json()
            assert caps["execution_engine"] == "aegis" and caps["local_queue_enabled"] is False
            checks.append("primary_aegis_local_queue_disabled")
            request = {"message": "独立审批为什么禁止自审？", "idempotency_key": uuid4().hex}
            response = buyer.post("/api/runs", json=request)
            assert response.status_code == 202
            run = response.json()["id"]
            assert buyer.post("/api/runs", json=request).json()["id"] == run
            completed = terminal(buyer, run)
            assert completed["status"] == "completed" and completed["execution_engine"] == "aegis"
            assert completed["result"]["citations"]
            checks.extend(["primary_submission_and_reference_rag", "primary_idempotency"])
            unobserved = buyer.post(
                "/api/runs",
                json={"message": "平台能力", "idempotency_key": uuid4().hex},
            ).json()
            # Observe Aegis storage directly: never settle through platform GET/SSE.
            for _ in range(150):
                with store.system_scope(), store.connect() as db:
                    remote_id = db.execute(
                        "SELECT remote FROM dispatch_jobs WHERE run=?", (unobserved["id"],)
                    ).fetchone()[0]
                with sqlite3.connect(aegis_db) as db:
                    state = db.execute(
                        "SELECT status FROM runs WHERE id=?", (remote_id,)
                    ).fetchone()[0]
                if state == "succeeded":
                    break
                time.sleep(0.05)
            assert state == "succeeded"
            following = buyer.post(
                "/api/runs",
                json={
                    "message": "继续",
                    "conversation_id": unobserved["conversation_id"],
                    "idempotency_key": uuid4().hex,
                },
            )
            assert following.status_code == 202
            assert terminal(buyer, following.json()["id"])["status"] == "completed"
            checks.append("next_turn_without_status_read_or_sse")
            assert other.get("/api/runs/" + run).status_code == 404
            assert other.post("/api/runs/" + run + "/cancel").status_code == 404
            assert (
                buyer.post("/api/runs", json={**request, "tenant_id": "synthetic-B"}).status_code
                == 422
            )
            checks.append("cross_tenant_and_client_identity_blocked")
            assert (
                httpx.post(
                    base + "/internal/aegis/runs/" + run + "/execute",
                    json={"remote_id": "forged"},
                    trust_env=False,
                ).status_code
                == 401
            )
            checks.append("internal_callback_auth_required")
            event_response = buyer.get("/api/runs/" + run + "/events")
            assert event_response.status_code == 200
            assert (
                "event: tool_result" in event_response.text
                and "event: completed" in event_response.text
            )
            seq = [
                int(line[4:])
                for line in event_response.text.splitlines()
                if line.startswith("id: ")
            ]
            assert seq == sorted(set(seq)) and seq
            resumed = buyer.get(
                "/api/runs/" + run + "/events", headers={"Last-Event-ID": str(seq[0])}
            )
            ids = [int(line[4:]) for line in resumed.text.splitlines() if line.startswith("id: ")]
            assert ids == seq[1:]
            assert buyer.get("/api/runs/" + run + "/events?after=999999").status_code in {410, 422}
            checks.extend(["aegis_sse_tools_and_terminal", "aegis_sse_cursor_resume"])
            with store.system_scope(), store.connect() as db:
                remote = db.execute(
                    "SELECT remote FROM dispatch_jobs WHERE run=?", (run,)
                ).fetchone()[0]
            with sqlite3.connect(aegis_db) as db:
                stored_input = json.loads(
                    db.execute("SELECT input FROM runs WHERE id=?", (remote,)).fetchone()[0]
                )
            assert stored_input == {"platform_run_id": run}
            trace = completed["trace"]
            assert trace == {
                "trace_id": run,
                "platform_run_id": run,
                "harness_run_id": remote,
            }
            frames = [
                json.loads(line[6:])
                for line in event_response.text.splitlines()
                if line.startswith("data: ")
            ]
            assert frames and all(frame["trace"] == trace for frame in frames)
            with store.system_scope(), store.connect() as db:
                audit = json.loads(
                    db.execute(
                        "SELECT detail FROM audit WHERE tenant=? AND object_id=? AND action=?",
                        ("synthetic-A", run, "aegis_dispatched"),
                    ).fetchone()[0]
                )
            assert audit == {"trace_id": run, "harness_run_id": remote}
            assert other.get("/api/runs/" + run + "/events").status_code == 404
            checks.append("trace_id_api_sse_audit_and_remote_mapping")
            assert (
                httpx.get(f"http://127.0.0.1:{aegis_port}/runs", trust_env=False).status_code == 401
            )
            checks.append("real_aegis_persistence_only_receives_id")
            budget = buyer.post(
                "/api/runs",
                json={
                    "message": "large " * 200,
                    "idempotency_key": uuid4().hex,
                    "budget": {"tokens": 128},
                },
            ).json()
            assert terminal(buyer, budget["id"])["status"] == "budget_exceeded"
            checks.append("budget_exhaustion_through_harness")
            cloud_started.clear()
            cancel = buyer.post(
                "/api/runs",
                json={
                    "message": "WAIT_FOR_CANCEL",
                    "backend": "openai_compatible",
                    "budget": {"tokens": 16384},
                    "idempotency_key": uuid4().hex,
                },
            ).json()
            assert cloud_started.wait(5)
            assert buyer.post("/api/runs/" + cancel["id"] + "/cancel").status_code == 200
            assert terminal(buyer, cancel["id"])["status"] == "cancelled"
            with store.system_scope(), store.connect() as db:
                assert (
                    db.execute(
                        "SELECT COUNT(*) FROM events WHERE run=? AND kind='tool_result'",
                        (cancel["id"],),
                    ).fetchone()[0]
                    == 0
                )
            checks.append("running_cancel_propagates_without_tools")
            proposal = buyer.post(
                "/api/proposals", json={"turn_id": run, "idempotency_key": uuid4().hex}
            ).json()
            path = "/api/proposals/" + proposal["id"]
            ticket = buyer.post(path + "/challenge").json()["confirmation"]
            assert (
                buyer.post(
                    path + "/confirm", json={"turn_id": run, "confirmation": ticket}
                ).status_code
                == 200
            )
            assert buyer.post(path + "/decision", json={"decision": "approve"}).status_code == 403
            result = approver.post(path + "/decision", json={"decision": "approve"})
            assert result.status_code == 200 and result.json()["status"] == "simulated"
            assert proposal["id"] and run == trace["trace_id"]
            with store.system_scope(), store.connect() as db:
                linked = db.execute(
                    "SELECT turn FROM proposals WHERE id=? AND tenant=?",
                    (proposal["id"], "synthetic-A"),
                ).fetchone()
            assert linked and linked[0] == run
            checks.append("trace_linked_to_approved_business_proposal")
            checks.append("platform_independent_approval_unchanged")
            if args.load:
                from scripts.bench_primary import benchmark

                load = benchmark(buyer, approver, other, terminal)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(
                    json.dumps({"status": "integration_incomplete", "load": load}, indent=2) + "\n",
                    encoding="utf-8",
                )
            cloud_started.clear()
            crash_payload = {
                "message": "WAIT_FOR_CRASH",
                "backend": "openai_compatible",
                "budget": {"tokens": 16384},
                "idempotency_key": uuid4().hex,
            }
            crash = buyer.post("/api/runs", json=crash_payload).json()
            assert cloud_started.wait(5)
            pids = json.loads((local / "stack-processes.json").read_text())
            assert (
                httpx.get(base + "/health/live", trust_env=False).json()["process_id"]
                == pids["platform"]
            )
            # Fault injection only against this test's own child process.
            os.kill(pids["platform"], signal.SIGTERM if os.name == "nt" else signal.SIGKILL)
            process.wait(timeout=15)
            time.sleep(3.2)
            count = len(cloud_calls)
            process = start()
            restarted = login(base, local, "buyer-A")
            clients.append(restarted)
            state = terminal(restarted, crash["id"])
            assert state["status"] == "interrupted"
            assert restarted.post("/api/runs", json=crash_payload).json()["id"] == crash["id"]
            time.sleep(0.5)
            assert len(cloud_calls) == count
            checks.append("restart_interrupted_run_not_replayed")
        finally:
            for client in clients:
                client.close()
            if os.name == "nt" and (local / "stack-processes.json").is_file():
                owned = json.loads((local / "stack-processes.json").read_text())
                # Kill known test workers before their launcher/supervisor can orphan them.
                for name in (
                    "platform",
                    "aegis",
                    "platform_launcher",
                    "aegis_launcher",
                    "supervisor",
                ):
                    subprocess.run(
                        ["taskkill", "/PID", str(owned[name]), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
            if process and process.poll() is None:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                else:
                    process.terminate()
                process.wait(timeout=15)
            model.shutdown()
            model.server_close()
            store.close()
    report = {
        "status": "passed",
        "checks": checks,
        "data_origin": "synthetic:primary_integration",
        "transport": "real_two_process_loopback_http",
        "business_writes": 0,
        "cloud": "local_scripted_http_fixture_only",
        "training_started": False,
        "browser_e2e": "not_run",
        "storage": args.storage,
        "aegis_source": str(args.aegis_root),
    }
    if args.load:
        report["load"] = load
        if any(s["failures"] for s in [*load["stages"], load["steady_60s"]]):
            report["status"] = "load_failures"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if report["status"] != "passed":
        raise SystemExit("Load failures recorded in report")
    print("Aegis primary integration passed:", len(checks), "checks; business writes 0")


if __name__ == "__main__":
    main()
