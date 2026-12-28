"""Isolated PostgreSQL NUMERIC/conditional update/RLS proof, not platform migration."""

from __future__ import annotations

import argparse
import json
import os
import queue
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

import psycopg
from psycopg import sql

TABLES = ("budget", "proposal", "ledger", "effect")
SCHEMA = """
CREATE TABLE budget(tenant text PRIMARY KEY, balance numeric(14,2) NOT NULL CHECK(balance>=0));
CREATE TABLE proposal(tenant text NOT NULL, idem text NOT NULL, amount numeric(14,2) NOT NULL,
 status text NOT NULL, state_version int NOT NULL, PRIMARY KEY(tenant,idem));
CREATE TABLE ledger(tenant text NOT NULL, idem text NOT NULL, entry text NOT NULL,
 amount numeric(14,2) NOT NULL, PRIMARY KEY(tenant,idem,entry),
 FOREIGN KEY(tenant,idem) REFERENCES proposal(tenant,idem));
CREATE TABLE effect(tenant text NOT NULL, idem text NOT NULL, PRIMARY KEY(tenant,idem),
 FOREIGN KEY(tenant,idem) REFERENCES proposal(tenant,idem));
"""


class Reject(Exception):
    pass


def connect(role="postgres"):
    return psycopg.connect(
        host="127.0.0.1",
        port=int(os.environ["XY_PG_PORT"]),
        dbname="postgres",
        user=role,
        password=os.environ["XY_PG_PASSWORD" if role == "postgres" else "XY_PG_APP_PASSWORD"],
        autocommit=True,
        connect_timeout=5,
    )


def scoped(conn, tenant):
    conn.execute("SELECT set_config('app.tenant', %s, true)", (tenant,))


def trial():
    with connect() as admin:
        version = admin.execute("SELECT version()").fetchone()[0]
        # Refuse nonempty databases rather than mutating an existing installation.
        if admin.execute("SELECT count(*) FROM pg_tables WHERE schemaname='public'").fetchone()[0]:
            raise RuntimeError("reference trial requires an empty disposable database")
        if admin.execute("SELECT 1 FROM pg_roles WHERE rolname='xy_app'").fetchone():
            raise RuntimeError("reference trial requires a fresh cluster")
        admin.execute(
            sql.SQL("CREATE ROLE xy_app LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD {}").format(
                sql.Literal(os.environ["XY_PG_APP_PASSWORD"])
            )
        )
        admin.execute(SCHEMA)
        admin.execute("INSERT INTO budget VALUES('A',100.00),('B',100.00)")
        admin.execute(
            "INSERT INTO proposal SELECT 'A', i::text, 5.25,'pending',40 "
            "FROM generate_series(1,100) i"
        )
        admin.execute("INSERT INTO proposal VALUES('B','secret',5.25,'pending',40)")
        for table in TABLES:
            t = sql.Identifier(table)
            admin.execute(sql.SQL("ALTER TABLE {} ENABLE ROW LEVEL SECURITY").format(t))
            admin.execute(sql.SQL("ALTER TABLE {} FORCE ROW LEVEL SECURITY").format(t))
            admin.execute(
                sql.SQL(
                    "CREATE POLICY tenant_scope ON {} "
                    "USING (tenant = current_setting('app.tenant', true)) "
                    "WITH CHECK (tenant = current_setting('app.tenant', true))"
                ).format(t)
            )
            admin.execute(sql.SQL("GRANT SELECT,INSERT,UPDATE ON {} TO xy_app").format(t))
    pool = queue.Queue()
    for _ in range(16):
        pool.put(connect("xy_app"))

    def approve(i):
        conn = pool.get(timeout=15)
        try:
            try:
                with conn.transaction():
                    scoped(conn, "A")
                    row = conn.execute(
                        "UPDATE proposal SET status='approved' WHERE tenant='A' "
                        "AND idem=%s AND status='pending' AND state_version=40 RETURNING amount",
                        (str(i),),
                    ).fetchone()
                    if not row:
                        raise Reject("duplicate_or_stale")
                    reserve = conn.execute(
                        "UPDATE budget SET balance=balance-%s WHERE tenant='A' "
                        "AND balance>=%s RETURNING balance",
                        (row[0], row[0]),
                    ).fetchone()
                    if not reserve:
                        raise Reject("insufficient")
                    conn.execute("INSERT INTO ledger VALUES('A',%s,'reserve',%s)", (str(i), row[0]))
                return "approved"
            except Reject as exc:
                return str(exc)
        finally:
            pool.put(conn)

    def execute(i):
        conn = pool.get(timeout=15)
        try:
            try:
                with conn.transaction():
                    scoped(conn, "A")
                    row = conn.execute(
                        "UPDATE proposal SET status='simulated' WHERE tenant='A' "
                        "AND idem=%s AND status='approved' AND state_version=40 RETURNING amount",
                        (str(i),),
                    ).fetchone()
                    if not row:
                        raise Reject("duplicate_or_stale")
                    conn.execute("INSERT INTO effect VALUES('A',%s)", (str(i),))
                    conn.execute("INSERT INTO ledger VALUES('A',%s,'charge',%s)", (str(i), row[0]))
                return "simulated"
            except Reject as exc:
                return str(exc)
        finally:
            pool.put(conn)

    def batch(fn, inputs):
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=50) as workers:
            result = Counter(workers.map(fn, inputs))
        return {
            "outcomes": dict(result),
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
        }

    try:
        approval = batch(approve, list(range(1, 101)))
        assert approval["outcomes"] == {"approved": 19, "insufficient": 81}
        with connect() as admin:
            balance = admin.execute("SELECT balance FROM budget WHERE tenant='A'").fetchone()[0]
            ids = admin.execute(
                "SELECT idem FROM proposal WHERE tenant='A' AND status='approved' ORDER BY idem"
            ).fetchall()
        assert balance == Decimal("0.25") and len(ids) == 19
        idem = ids[0][0]
        dup = batch(execute, [idem] * 200)
        assert dup["outcomes"] == {"simulated": 1, "duplicate_or_stale": 199}
        conn = pool.get(timeout=15)
        try:
            with conn.transaction():
                scoped(conn, "A")
                assert (
                    conn.execute("SELECT count(*) FROM proposal WHERE tenant='B'").fetchone()[0]
                    == 0
                )
                assert conn.execute("SELECT count(*) FROM proposal").fetchone()[0] == 100
            # Transaction-local tenant state cannot leak into a reused connection.
            assert conn.execute("SELECT count(*) FROM proposal").fetchone()[0] == 0
            with conn.transaction():
                scoped(conn, "B")
                assert conn.execute("SELECT idem FROM proposal").fetchall() == [("secret",)]
            assert conn.execute("SELECT count(*) FROM proposal").fetchone()[0] == 0
            try:
                with conn.transaction():
                    scoped(conn, "A")
                    conn.execute("INSERT INTO proposal VALUES('B','forbidden',5.25,'pending',40)")
            except psycopg.errors.InsufficientPrivilege:
                blocked = True
            else:
                blocked = False
            assert blocked
        finally:
            pool.put(conn)
        with connect() as admin:
            ledger = dict(
                admin.execute("SELECT entry,count(*) FROM ledger GROUP BY entry").fetchall()
            )
            effects = admin.execute("SELECT count(*) FROM effect").fetchone()[0]
            balances = dict(
                (r[0], str(r[1]))
                for r in admin.execute("SELECT tenant,balance FROM budget ORDER BY tenant")
            )
        assert ledger == {"reserve": 19, "charge": 1} and effects == 1
        assert balances == {"A": "0.25", "B": "100.00"}
        return {
            "scope": "isolated PostgreSQL reference schema only; not operations Store migration",
            "version": version,
            "client_workers": 50,
            "connections": 16,
            "competing_approvals": approval,
            "duplicate_executions": dup,
            "balances": balances,
            "ledger": ledger,
            "effects": effects,
            "rls": {
                "cross_tenant_select_rows": 0,
                "cross_tenant_insert_blocked": True,
                "no_tenant_default_deny": True,
                "transaction_local_pool_reuse": True,
            },
        }
    finally:
        while not pool.empty():
            pool.get().close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--confirm-disposable", action="store_true", required=True)
    args = p.parse_args()
    result = trial()
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result))
