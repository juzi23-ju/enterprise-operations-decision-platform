"""Check the real two-process release without cloud credentials or local model files."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import httpx

from scripts.test_primary_stack import login, terminal, unused_port

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aegis-root", type=Path, default=ROOT.parent / "AegisAgent-Harness")
    args = parser.parse_args()
    checks = []
    with tempfile.TemporaryDirectory(prefix="ops-release-") as folder:
        local = Path(folder)
        # Neither the release smoke nor its children use the caller's model or database.
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("OPS_", "AEGIS_", "HARNESS_", "XY_PG_", "POSTGRES_"))
            and "API_KEY" not in key.upper()
            and not key.lower().endswith("_proxy")
        }
        env.update(
            OPS_LOCAL_DIR=str(local),
            OPS_STACK_LOG_DIR=str(local / "logs"),
            OPS_STORAGE="sqlite",
            NO_PROXY="127.0.0.1,localhost",
        )
        subprocess.run(
            [sys.executable, "-m", "operations.maintenance", "init"],
            cwd=ROOT,
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        platform_port, aegis_port = unused_port(), unused_port()
        base = f"http://127.0.0.1:{platform_port}"
        command = [
            sys.executable,
            "-m",
            "scripts.serve_stack",
            "--aegis-root",
            str(args.aegis_root.resolve()),
            "--platform-port",
            str(platform_port),
            "--aegis-port",
            str(aegis_port),
            "--aegis-db",
            str(local / "harness" / "runs.sqlite"),
        ]
        process = subprocess.Popen(command, cwd=ROOT, env=env)
        clients = []
        try:
            for _ in range(300):
                if process.poll() is not None:
                    raise RuntimeError("Release stack exited before readiness")
                try:
                    if httpx.get(base + "/health/ready", timeout=1, trust_env=False).is_success:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError("Release stack did not become ready")
            buyer, approver, other = (
                login(base, local, label) for label in ("buyer-A", "approver-A", "admin-B")
            )
            clients.extend([buyer, approver, other])
            caps = buyer.get("/api/capabilities").json()
            assert caps["execution_engine"] == "aegis" and not caps["local_queue_enabled"]
            checks.append("actual_aegis_primary")
            payload = {
                "message": "平台能力",
                "backend": "reference",
                "idempotency_key": uuid4().hex,
            }
            first = buyer.post("/api/runs", json=payload)
            assert first.status_code == 202
            rid = first.json()["id"]
            assert buyer.post("/api/runs", json=payload).json()["id"] == rid
            completed = terminal(buyer, rid)
            assert completed["status"] == "completed"
            assert completed["execution_engine"] == "aegis"
            checks.extend(["reference_run", "idempotency"])
            assert "event: completed" in buyer.get(f"/api/runs/{rid}/events").text
            assert other.get(f"/api/runs/{rid}").status_code == 404
            checks.extend(["sse_terminal", "tenant_isolation"])
            search = buyer.post(
                "/api/knowledge/search",
                json={"query": "独立审批禁止自审", "strategy": "lexical"},
            )
            assert search.status_code == 200 and search.json()["hits"]
            checks.append("explicit_lexical_retrieval")
            proposal = buyer.post(
                "/api/proposals", json={"turn_id": rid, "idempotency_key": uuid4().hex}
            )
            assert proposal.status_code < 300
            path = "/api/proposals/" + proposal.json()["id"]
            token = buyer.post(path + "/challenge").json()["confirmation"]
            confirmed = buyer.post(path + "/confirm", json={"confirmation": token, "turn_id": rid})
            assert confirmed.status_code == 200 and confirmed.json()["status"] == "pending"
            assert (
                buyer.post(
                    path + "/confirm", json={"confirmation": token, "turn_id": rid}
                ).status_code
                == 409
            )
            approved = approver.post(path + "/decision", json={"decision": "approve"})
            assert approved.status_code == 200 and approved.json()["status"] == "simulated"
            checks.extend(["confirmation_replay_blocked", "independent_synthetic_approval"])
        finally:
            for client in clients:
                client.close()
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    print(json.dumps({"status": "passed", "checks": checks, "data_origin": "synthetic"}))


if __name__ == "__main__":
    main()
