"""Tenant-scoped local persistence. SQLite is not a production RLS substitute."""

import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from uuid import uuid4

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
 id TEXT PRIMARY KEY, tenant TEXT NOT NULL, role TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS sessions (
 id TEXT PRIMARY KEY, digest TEXT UNIQUE NOT NULL, actor TEXT NOT NULL REFERENCES users(id),
 expires REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS conversations (
 id TEXT PRIMARY KEY, tenant TEXT NOT NULL, actor TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
 id TEXT PRIMARY KEY, tenant TEXT NOT NULL, actor TEXT NOT NULL, conversation TEXT NOT NULL,
 idem TEXT NOT NULL, request_hash TEXT NOT NULL, status TEXT NOT NULL, input TEXT NOT NULL,
 backend TEXT NOT NULL, budget TEXT NOT NULL, result TEXT, usage TEXT NOT NULL DEFAULT '{}',
 cancel INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL, updated REAL NOT NULL,
 UNIQUE(tenant,actor,idem));
CREATE TABLE IF NOT EXISTS events (
 seq INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL, run TEXT NOT NULL,
 kind TEXT NOT NULL, payload TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
 id TEXT NOT NULL, tenant TEXT NOT NULL, title TEXT NOT NULL, body TEXT NOT NULL,
 roles TEXT NOT NULL, origin TEXT NOT NULL, version INTEGER NOT NULL, digest TEXT NOT NULL,
 PRIMARY KEY(tenant,id));
CREATE TABLE IF NOT EXISTS proposals (
 id TEXT PRIMARY KEY, tenant TEXT NOT NULL, actor TEXT NOT NULL, session TEXT NOT NULL,
 turn TEXT NOT NULL, action TEXT NOT NULL, digest TEXT NOT NULL, status TEXT NOT NULL,
 idem TEXT NOT NULL, created REAL NOT NULL, approver TEXT, UNIQUE(tenant,actor,idem));
CREATE TABLE IF NOT EXISTS confirmations (
 digest TEXT PRIMARY KEY, tenant TEXT NOT NULL, actor TEXT NOT NULL, session TEXT NOT NULL,
 turn TEXT NOT NULL, proposal TEXT NOT NULL, action_digest TEXT NOT NULL,
 expires REAL NOT NULL, used INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS audit (
 seq INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL, actor TEXT NOT NULL,
 action TEXT NOT NULL, object_id TEXT NOT NULL, detail TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS feedback (
 id TEXT PRIMARY KEY, tenant TEXT NOT NULL, actor TEXT NOT NULL, run TEXT NOT NULL,
 payload TEXT NOT NULL, reviewer TEXT, review TEXT NOT NULL DEFAULT 'pending',
 evaluation TEXT NOT NULL DEFAULT 'pending', created REAL NOT NULL,
 UNIQUE(tenant,actor,run));
CREATE TABLE IF NOT EXISTS harness_links (
 id TEXT PRIMARY KEY, tenant TEXT NOT NULL, actor TEXT NOT NULL, remote TEXT NOT NULL,
 idem TEXT NOT NULL, digest TEXT NOT NULL, UNIQUE(tenant,actor,idem));
CREATE TABLE IF NOT EXISTS dispatch_jobs (
 run TEXT PRIMARY KEY REFERENCES runs(id), tenant TEXT NOT NULL, actor TEXT NOT NULL,
 session TEXT NOT NULL, remote TEXT UNIQUE, expected_key TEXT UNIQUE NOT NULL,
 state TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS model_bindings (
 tenant TEXT PRIMARY KEY, connection_id TEXT, default_backend TEXT NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS run_model_connections (
 run TEXT PRIMARY KEY REFERENCES runs(id), tenant TEXT NOT NULL, config TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS vn2_proposals (
 id TEXT PRIMARY KEY, tenant TEXT NOT NULL, actor TEXT NOT NULL, session TEXT NOT NULL,
 turn TEXT NOT NULL, action TEXT NOT NULL, state_version TEXT NOT NULL, candidate_id TEXT NOT NULL,
 as_of_week INTEGER NOT NULL, payload TEXT NOT NULL, digest TEXT NOT NULL, status TEXT NOT NULL,
 idem TEXT NOT NULL, expected_cost TEXT NOT NULL, currency TEXT NOT NULL, data_origin TEXT NOT NULL,
 created REAL NOT NULL, confirm_nonce TEXT, confirm_expires REAL NOT NULL, approver TEXT,
 approval_expires REAL, decided REAL, execution TEXT, UNIQUE(tenant,actor,idem));
CREATE TABLE IF NOT EXISTS vn2_confirmations (
 digest TEXT PRIMARY KEY, tenant TEXT NOT NULL, actor TEXT NOT NULL, session TEXT NOT NULL,
 turn TEXT NOT NULL, proposal TEXT NOT NULL, action_digest TEXT NOT NULL, expires REAL NOT NULL,
 used INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS vn2_executions (
 id TEXT PRIMARY KEY, tenant TEXT NOT NULL, actor TEXT NOT NULL, proposal TEXT NOT NULL,
 idem TEXT NOT NULL, input_digest TEXT NOT NULL, status TEXT NOT NULL, result TEXT,
 cost TEXT, currency TEXT NOT NULL, data_origin TEXT NOT NULL, created REAL NOT NULL,
 updated REAL NOT NULL, UNIQUE(tenant,actor,idem));
CREATE TABLE IF NOT EXISTS vn2_execution_effects (
 execution TEXT PRIMARY KEY, tenant TEXT NOT NULL, proposal TEXT NOT NULL,
 result TEXT NOT NULL, cost TEXT NOT NULL, currency TEXT NOT NULL, data_origin TEXT NOT NULL,
 created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS vn2_budgets (
 tenant TEXT PRIMARY KEY, balance TEXT NOT NULL, currency TEXT NOT NULL,
 data_origin TEXT NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS vn2_budget_ledger (
 id TEXT PRIMARY KEY, tenant TEXT NOT NULL, proposal TEXT NOT NULL, execution TEXT,
 entry TEXT NOT NULL, amount TEXT NOT NULL, currency TEXT NOT NULL, data_origin TEXT NOT NULL,
 created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS vn2_state_versions (
 tenant TEXT PRIMARY KEY, state_version TEXT NOT NULL, updated REAL NOT NULL);
CREATE INDEX IF NOT EXISTS event_scope ON events(tenant,run,seq);
CREATE INDEX IF NOT EXISTS run_scope ON runs(tenant,actor,created);
"""


def uid():
    return uuid4().hex


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def token_digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


class Store:
    persistence_kind = "sqlite_local_no_pg_rls"
    preinitialized_case_schema = False

    def tenant_scope(self, tenant):
        return nullcontext()

    def system_scope(self):
        return nullcontext()

    def close(self):
        pass

    def __init__(self, path):
        self.path = Path(path)

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)
            db.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def connect(self, write=False):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def audit(db, actor, action, object_id, detail=None):
        db.execute(
            "INSERT INTO audit(tenant,actor,action,object_id,detail,created) VALUES(?,?,?,?,?,?)",
            (actor.tenant, actor.id, action, object_id, dump(detail or {}), time.time()),
        )

    @staticmethod
    def event(db, tenant, run, kind, payload):
        db.execute(
            "INSERT INTO events(tenant,run,kind,payload,created) VALUES(?,?,?,?,?)",
            (tenant, run, kind, dump(payload), time.time()),
        )

    def run(self, actor, run_id):
        with self.tenant_scope(actor.tenant), self.connect() as db:
            row = db.execute(
                "SELECT * FROM runs WHERE id=? AND tenant=? AND actor=?",
                (run_id, actor.tenant, actor.id),
            ).fetchone()
        if row is None:
            from operations.security import Problem

            raise Problem(404, "run_not_found")
        return dict(row)

    def events(self, actor, run_id, after=0):
        self.run(actor, run_id)
        with self.tenant_scope(actor.tenant), self.connect() as db:
            rows = db.execute(
                "SELECT seq,kind,payload FROM events WHERE tenant=? AND run=? AND seq>? "
                "ORDER BY seq LIMIT 200",
                (actor.tenant, run_id, after),
            ).fetchall()
        return [{**dict(row), "payload": json.loads(row["payload"])} for row in rows]

    def recover(self):
        with self.connect(write=True) as db:
            # Single API worker: callbacks owned by the previous process cannot resume.
            db.execute(
                "UPDATE dispatch_jobs SET state='interrupted' WHERE state IN ('running','stopping')"
            )
            for row in db.execute(
                "SELECT id,tenant FROM runs WHERE status IN ('queued','running')"
            ).fetchall():
                db.execute(
                    "UPDATE runs SET status='interrupted',updated=? WHERE id=? AND tenant=?",
                    (time.time(), row["id"], row["tenant"]),
                )
                self.event(db, row["tenant"], row["id"], "interrupted", {"replayed": False})
