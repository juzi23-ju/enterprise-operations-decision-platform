"""Data migration from generated SQLite source; no original user data accessed."""

import hashlib
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from operations.main import create_app
from operations.postgres_store import PostgresStore, tables
from operations.security import issue_session
from operations.storage import Store
from scripts.migrate_sqlite_to_postgres import migrate_sqlite

pytestmark = pytest.mark.skipif(
    os.getenv("XY_PG_INTEGRATION") != "1", reason="requires disposable PostgreSQL"
)


def test_migration_preserves_session_documents_and_simulated_receipt(tmp_path, monkeypatch):
    monkeypatch.setenv("VN2_EXECUTION_ENABLED", "1")
    monkeypatch.setenv("VN2_SYNTHETIC_BUDGET_EUR", "100.00")
    source = Store(tmp_path / "synthetic.sqlite")
    source.initialize()
    with source.connect(write=True) as db:
        db.executemany(
            "INSERT INTO users(id,tenant,role) VALUES(?,?,?)",
            [
                ("buyer", "A", "buyer"),
                ("approver", "A", "approver"),
                ("admin", "A", "admin"),
                ("executor", "A", "executor"),
                ("other", "B", "buyer"),
            ],
        )
    headers = {
        u: {"Authorization": f"Bearer {issue_session(source, u)}"}
        for u in ("buyer", "approver", "admin", "executor", "other")
    }
    with TestClient(create_app(store=source, executor="local")) as client:
        doc = client.put(
            "/api/knowledge/documents",
            headers=headers["admin"],
            json={
                "id": "synthetic-migrate",
                "title": "Synthetic fixture",
                "body": "Synthetic only",
                "roles": ["buyer", "admin"],
                "origin": "synthetic:platform",
            },
        )
        assert doc.status_code == 200, doc.text
        draft = client.post(
            "/api/vn2/proposals",
            headers=headers["buyer"],
            json={
                "turn_id": "migrate",
                "idempotency_key": "migrate",
                "state_version": "derived-asof-40",
                "candidate_id": "ma13_cov3_sf0",
                "cycle_weeks": 1,
                "lines": [{"store_id": "s1", "product_id": "p1", "quantity": 2}],
            },
        )
        assert draft.status_code == 200, draft.text
        d = draft.json()
        path = f"/api/vn2/proposals/{d['id']}"
        result = client.post(
            path + "/confirm",
            headers=headers["buyer"],
            json={"turn_id": "migrate", "confirmation": d["confirmation"]},
        )
        assert result.status_code == 200, result.text
        result = client.post(
            path + "/approve", headers=headers["approver"], json={"digest": d["digest"]}
        )
        assert result.status_code == 200, result.text
        result = client.post(
            path + "/execute", headers=headers["executor"], json={"digest": d["digest"]}
        )
        assert result.status_code == 200, result.text
        expected = result.json()
        receipt = client.get(path + "/receipt", headers=headers["buyer"])
        assert receipt.status_code == 200, receipt.text
        case = client.post(
            "/api/vn2/cases", headers=headers["buyer"], json={"proposal_id": d["id"]}
        )
        assert case.status_code == 200, case.text
        case_id = case.json()["case_id"]
        review = client.post(
            f"/api/vn2/cases/{case_id}",
            headers=headers["approver"],
            json={"action": "reject", "reason": "synthetic fixture"},
        )
        assert review.status_code == 200, review.text
        prior_cases = client.get("/api/vn2/cases", headers=headers["buyer"]).json()
    with source.connect() as db:
        prior_seq = db.execute("SELECT MAX(seq) FROM audit").fetchone()[0]
    before = hashlib.sha256(source.path.read_bytes()).hexdigest()
    target = PostgresStore(os.environ["XY_PG_MIGRATE_DSN"], os.environ["XY_PG_MIGRATE_OWNER_DSN"])
    try:
        report = migrate_sqlite(source.path, target)
        assert report["all_rows_match"] and len(report["tables"]) == len(tables())
        assert report["tables"]["vn2_execution_effects"]["rows"] == 1
        assert report["tables"]["vn2_cases"]["rows"] == 1
        assert hashlib.sha256(source.path.read_bytes()).hexdigest() == before
        with pytest.raises(RuntimeError, match="not empty"):
            migrate_sqlite(source.path, target)
        with TestClient(create_app(store=target, executor="local")) as client:
            assert client.get("/api/auth/me", headers=headers["buyer"]).json()["tenant"] == "A"
            result = client.get(path, headers=headers["buyer"])
            assert result.status_code == 200 and result.json()["execution"] == expected["execution"]
            assert client.get(path + "/receipt", headers=headers["buyer"]).json() == receipt.json()
            retry = client.post(
                path + "/execute", headers=headers["executor"], json={"digest": d["digest"]}
            )
            assert retry.status_code == 200 and retry.json()["execution"] == expected["execution"]
            assert client.get(path, headers=headers["other"]).status_code == 404
            assert client.get("/api/vn2/cases", headers=headers["buyer"]).json() == prior_cases
            put = client.put(
                "/api/knowledge/documents",
                headers=headers["admin"],
                json={
                    "id": "another-fixture",
                    "title": "Synthetic fixture two",
                    "body": "Synthetic only",
                    "roles": ["admin"],
                    "origin": "synthetic:platform",
                },
            )
            assert put.status_code == 200, put.text
        with target.tenant_scope("A"), target.connect() as db:
            assert db.execute("SELECT MAX(seq) FROM audit").fetchone()[0] > prior_seq
            assert db.execute("SELECT COUNT(*) FROM vn2_execution_effects").fetchone()[0] == 1
        if os.getenv("XY_PG_MIGRATION_REPORT"):
            Path(os.environ["XY_PG_MIGRATION_REPORT"]).write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf8"
            )
        print("migrated", len(report["tables"]), "tables", report["total_rows"], "rows", flush=True)
    finally:
        target.close()
