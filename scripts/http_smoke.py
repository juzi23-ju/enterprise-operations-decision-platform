"""Live HTTP synthetic integration smoke; credentials never appear in output."""

import json
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import httpx

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def client_for(label):
    path = ROOT / "data/local/credentials" / (label + ".json")
    credential = json.loads(path.read_text(encoding="utf-8"))["credential"]
    with httpx.Client(
        base_url="http://127.0.0.1:8017", trust_env=False, timeout=60, headers={"X-Ops-UI": "1"}
    ) as client:
        response = client.post("/api/auth/login", json={"credential": credential})
        assert response.status_code == 200
        yield client


def main():
    checks = []
    with (
        client_for("buyer-A") as buyer,
        client_for("approver-A") as approver,
        client_for("admin-A") as admin,
        client_for("admin-B") as other,
    ):
        assert buyer.get("/api/auth/me").json()["role"] == "buyer"
        checks.append("http_cookie_login")
        payload = {"message": "独立审批为什么禁止自审？", "idempotency_key": uuid4().hex}
        response = buyer.post("/api/runs", json=payload)
        assert response.status_code == 202
        row = response.json()
        assert buyer.post("/api/runs", json=payload).json()["id"] == row["id"]
        for _ in range(200):
            run = buyer.get("/api/runs/" + row["id"]).json()
            if run["status"] not in ("queued", "running"):
                break
            time.sleep(0.05)
        assert run["status"] == "completed"
        assert run["result"]["citations"]
        assert "event: completed" in buyer.get("/api/runs/" + row["id"] + "/events").text
        assert other.get("/api/runs/" + row["id"]).status_code == 404
        checks.extend(
            ["read_only_reference_run", "http_idempotency", "sse_terminal", "tenant_isolation"]
        )
        for strategy in ("lexical", "hybrid", "rerank", "adaptive"):
            result = buyer.post(
                "/api/knowledge/search", json={"query": "独立审批禁止自审", "strategy": strategy}
            )
            assert result.status_code == 200
            assert result.json()["hits"]
            checks.append("live_rag_" + strategy)
        proposal = buyer.post(
            "/api/proposals", json={"turn_id": row["id"], "idempotency_key": uuid4().hex}
        ).json()
        path = "/api/proposals/" + proposal["id"]
        confirmation = buyer.post(path + "/challenge").json()["confirmation"]
        result = buyer.post(
            path + "/confirm", json={"confirmation": confirmation, "turn_id": row["id"]}
        )
        assert result.status_code == 200 and result.json()["status"] == "pending"
        assert (
            buyer.post(
                path + "/confirm", json={"confirmation": confirmation, "turn_id": row["id"]}
            ).status_code
            == 409
        )
        result = approver.post(path + "/decision", json={"decision": "approve"})
        assert result.status_code == 200 and result.json()["status"] == "simulated"
        checks.extend(
            [
                "one_time_ui_confirmation_api",
                "confirmation_replay_blocked",
                "independent_synthetic_noop_approval",
            ]
        )
        feedback = buyer.post(
            "/api/feedback",
            json={
                "run_id": row["id"],
                "rating": "useful",
                "note": "synthetic HTTP integration check",
            },
        ).json()
        path = "/api/feedback/" + feedback["id"]
        assert admin.post(path + "/export").status_code == 409
        assert admin.post(path + "/review", json={"decision": "approve"}).status_code == 200
        assert admin.post(path + "/export").status_code == 409
        assert admin.post(path + "/evaluate").json()["evaluation"] == "passed"
        candidate = admin.post(path + "/export").json()
        assert candidate["data_origin"] == "synthetic:platform"
        assert candidate["training_enabled"] is False
        assert admin.get("/api/audit").status_code == 200
        assert buyer.get("/api/audit").status_code == 403
        assert buyer.post("/api/harness/runs", json=payload).status_code == 410
        checks.extend(
            [
                "feedback_dual_gate",
                "redacted_manual_case_export",
                "role_scoped_audit",
                "legacy_harness_endpoint_disabled",
            ]
        )
    report = {
        "status": "passed",
        "data_origin": "synthetic:platform",
        "checks": checks,
        "business_writes": 0,
        "training_started": False,
        "browser_e2e": "tracked_separately_in_logs/browser-smoke.json",
    }
    destination = ROOT / "docs/http-smoke.json"
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Live HTTP smoke passed:", len(checks), "checks; business writes 0")


if __name__ == "__main__":
    main()
