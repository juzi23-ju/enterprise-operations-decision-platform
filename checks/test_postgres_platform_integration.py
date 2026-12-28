"""Actual PostgreSQL integration, opt-in against a disposable database only."""

import os
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from operations.main import create_app
from operations.postgres_store import PostgresStore
from operations.security import issue_session

pytestmark = pytest.mark.skipif(
    os.getenv("XY_PG_INTEGRATION") != "1", reason="requires disposable PostgreSQL credentials"
)


def test_actual_postgres_platform_rls_runtime_budget_and_case(monkeypatch):
    monkeypatch.setenv("VN2_EXECUTION_ENABLED", "1")
    monkeypatch.setenv("VN2_SYNTHETIC_BUDGET_EUR", "100.00")
    store = PostgresStore(
        os.environ["OPS_POSTGRES_DSN"], os.environ["OPS_POSTGRES_MAINTENANCE_DSN"], size=8
    )
    store.initialize()
    try:
        with store.system_scope(), store.connect(write=True) as db:
            db.executemany(
                "INSERT INTO users(id,tenant,role) VALUES(?,?,?)",
                [
                    ("buyer", "A", "buyer"),
                    ("approver", "A", "approver"),
                    ("admin", "A", "admin"),
                    ("executor", "A", "executor"),
                    ("other", "B", "admin"),
                ],
            )
        headers = {
            user: {"Authorization": f"Bearer {issue_session(store, user)}"}
            for user in ("buyer", "approver", "admin", "executor", "other")
        }
        with store.connect() as db:
            assert db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        with store.tenant_scope("A"), store.connect() as db:
            assert db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 4
            assert db.execute("SELECT COUNT(*) FROM users WHERE tenant='B'").fetchone()[0] == 0
        with store.tenant_scope("A"), pytest.raises(sqlite3.Error):
            with store.connect(write=True) as db:
                db.execute("INSERT INTO users(id,tenant,role) VALUES('forged','B','buyer')")
        with store.tenant_scope("B"), store.connect() as db:
            assert db.execute("SELECT id FROM users").fetchone()[0] == "other"
        with store.connect() as db:
            assert db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        with TestClient(create_app(store=store, executor="local")) as client:
            ready = client.get("/health/ready")
            assert ready.status_code == 200, ready.text
            assert client.get("/api/capabilities").json()["persistence"] == "postgres_rls_opt_in"
            me = client.get("/api/auth/me", headers=headers["buyer"])
            assert me.status_code == 200 and me.json()["tenant"] == "A", me.text
            doc = {
                "id": "PG-fixture",
                "title": "Synthetic rule",
                "body": "Synthetic test only",
                "roles": ["buyer", "admin"],
                "origin": "synthetic:platform",
            }
            put = client.put("/api/knowledge/documents", headers=headers["admin"], json=doc)
            assert put.status_code == 200, put.text
            a = client.get("/api/knowledge/documents", headers=headers["admin"])
            b = client.get("/api/knowledge/documents", headers=headers["other"])
            assert a.status_code == b.status_code == 200
            assert "PG-fixture" in a.text and "PG-fixture" not in b.text
            run = client.post(
                "/api/runs",
                headers=headers["buyer"],
                json={
                    "message": "echo postgres integration",
                    "idempotency_key": "pg-run-1",
                    "backend": "reference",
                },
            )
            assert run.status_code == 202, run.text
            rid = run.json()["id"]
            for _ in range(60):
                result = client.get(f"/api/runs/{rid}", headers=headers["buyer"])
                assert result.status_code == 200, result.text
                if result.json()["status"] in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.1)
            assert result.json()["status"] == "completed", result.text
            assert client.get("/api/runs", headers=headers["buyer"]).status_code == 200
            assert client.get(f"/api/runs/{rid}", headers=headers["other"]).status_code == 404
            path = "/api/vn2/proposals"
            draft = client.post(
                path,
                headers=headers["buyer"],
                json={
                    "turn_id": "pg-turn",
                    "idempotency_key": "pg-proposal",
                    "state_version": "derived-asof-40",
                    "candidate_id": "ma13_cov3_sf0",
                    "cycle_weeks": 1,
                    "lines": [{"store_id": "s1", "product_id": "p1", "quantity": 2}],
                },
            )
            assert draft.status_code == 200, draft.text
            d = draft.json()
            sub = f"{path}/{d['id']}"
            assert d["expected_cost"] == "5.25"
            conf = client.post(
                sub + "/confirm",
                headers=headers["buyer"],
                json={"turn_id": "pg-turn", "confirmation": d["confirmation"]},
            )
            assert conf.status_code == 200, conf.text
            approve = client.post(
                sub + "/approve", headers=headers["approver"], json={"digest": d["digest"]}
            )
            assert approve.status_code == 200, approve.text
            ex = client.post(
                sub + "/execute", headers=headers["executor"], json={"digest": d["digest"]}
            )
            assert ex.status_code == 200, ex.text
            ex2 = client.post(
                sub + "/execute", headers=headers["executor"], json={"digest": d["digest"]}
            )
            assert (
                ex2.status_code == 200
                and ex2.json()["execution"]["id"] == ex.json()["execution"]["id"]
            )
            assert client.get(sub, headers=headers["other"]).status_code == 404
            assert client.get(sub + "/receipt", headers=headers["buyer"]).status_code == 200
            case = client.post(
                "/api/vn2/cases", headers=headers["buyer"], json={"proposal_id": d["id"]}
            )
            assert case.status_code == 200, case.text
            cid = case.json()["case_id"]
            review = client.post(
                f"/api/vn2/cases/{cid}", headers=headers["approver"], json={"action": "approve"}
            )
            assert review.status_code == 200, review.text
            verify = client.post(
                f"/api/vn2/cases/{cid}", headers=headers["admin"], json={"action": "verify"}
            )
            assert verify.status_code == 200, verify.text
            assert cid in client.get("/api/vn2/cases", headers=headers["buyer"]).text
            assert cid not in client.get("/api/vn2/cases", headers=headers["other"]).text
            request = {
                "proposal_id": d["id"],
                "query": "synthetic cost comparison",
                "strategy": "lexical",
            }
            preview = client.post("/api/vn2/case-preview", headers=headers["buyer"], json=request)
            assert preview.status_code == 200 and preview.json()["case_abstain"]
            assert (
                client.post(
                    "/api/vn2/case-preview", headers=headers["other"], json=request
                ).status_code
                == 404
            )
            with store.tenant_scope("A"), store.connect() as db:
                assert db.execute("SELECT balance FROM vn2_budgets").fetchone()[0] == "94.75"
                assert db.execute("SELECT COUNT(*) FROM vn2_execution_effects").fetchone()[0] == 1
                assert db.execute("SELECT COUNT(*) FROM vn2_budget_ledger").fetchone()[0] == 2
            with store.tenant_scope("B"), store.connect(write=True) as db:
                assert db.execute("SELECT COUNT(*) FROM vn2_proposals").fetchone()[0] == 0
                assert (
                    db.execute(
                        "UPDATE vn2_proposals SET status='rejected' WHERE tenant='A'"
                    ).rowcount
                    == 0
                )
                assert db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1
        with TestClient(create_app(store=store, executor="local")) as restarted:
            assert restarted.get(sub, headers=headers["buyer"]).json()["status"] == "simulated"
            assert (
                restarted.get(f"/api/runs/{rid}", headers=headers["buyer"]).json()["status"]
                == "completed"
            )
        # A permissive extra policy must fail startup rather than silently weaken RLS.
        with store.system_scope(), store.connect(write=True) as db:
            db.execute("CREATE POLICY xy_test_bad ON users USING (true)")
        try:
            with pytest.raises(RuntimeError, match="unexpected or missing tenant policies"):
                store.initialize()
        finally:
            with store.system_scope(), store.connect(write=True) as db:
                db.execute("DROP POLICY xy_test_bad ON users")
        store.initialize()
    finally:
        store.close()
