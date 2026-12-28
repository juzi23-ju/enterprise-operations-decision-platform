"""Synthetic HTTP write-invariant benchmark. Isolated SQLite per case; no model calls."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sqlite3
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path
from statistics import median
from threading import Barrier

from fastapi.testclient import TestClient

from operations.main import create_app
from operations.security import issue_session
from operations.storage import Store

PATH = "/api/vn2/proposals"
STATE = "derived-asof-40"
COST = Decimal("5.25")
BUDGET = Decimal("100.00")


def snapshot(store):
    with store.system_scope(), store.connect() as db:
        balance = db.execute("SELECT balance FROM vn2_budgets WHERE tenant='A'").fetchone()
        return {
            "balance": balance[0] if balance else None,
            "proposals": {
                row[0]: row[1]
                for row in db.execute("SELECT status,COUNT(*) FROM vn2_proposals GROUP BY status")
            },
            "ledger": {
                row[0]: row[1]
                for row in db.execute("SELECT entry,COUNT(*) FROM vn2_budget_ledger GROUP BY entry")
            },
            "execution_count": db.execute("SELECT COUNT(*) FROM vn2_executions").fetchone()[0],
            "effect_count": db.execute("SELECT COUNT(*) FROM vn2_execution_effects").fetchone()[0],
        }


def run_batch(n, fn):
    barrier = Barrier(n)

    def request(i):
        barrier.wait(timeout=30)
        t = time.perf_counter()
        try:
            r = fn(i)
            body = r.json()
            return {
                "index": i,
                "ms": round(1000 * (time.perf_counter() - t), 3),
                "status": r.status_code,
                "error": body.get("error"),
                "execution_id": (body.get("execution") or {}).get("id"),
            }
        except Exception as exc:
            return {
                "index": i,
                "ms": round(1000 * (time.perf_counter() - t), 3),
                "status": 0,
                "error": type(exc).__name__,
                "execution_id": None,
            }

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as pool:
        rows = list(pool.map(request, range(n)))
    duration = time.perf_counter() - start
    times = sorted(r["ms"] for r in rows)
    return {
        "requests": n,
        "client_threads": n,
        "p50_ms": median(times),
        "p95_ms": times[math.ceil(n * 0.95) - 1],
        "p99_ms": times[math.ceil(n * 0.99) - 1],
        "throughput_rps": round(n / duration, 2),
        "outcomes": dict(Counter(f"{r['status']}:{r['error'] or 'ok'}" for r in rows)),
        "rows": rows,
    }


def run_case(root, n, case, rep, store_factory=Store):
    with (
        tempfile.TemporaryDirectory(dir=root, ignore_cleanup_errors=True) as tmp,
        ExitStack() as stack,
    ):
        store = store_factory(Path(tmp) / "isolated.db")
        stack.callback(store.close)
        store.initialize()
        with store.system_scope(), store.connect(write=True) as db:
            db.executemany(
                "INSERT INTO users(id,tenant,role) VALUES(?,?,?)",
                [
                    ("buyer", "A", "buyer"),
                    ("approver", "A", "approver"),
                    ("executor", "A", "executor"),
                    ("other", "B", "buyer"),
                ],
            )
        auth = {
            user: {"Authorization": f"Bearer {issue_session(store, user)}"}
            for user in ("buyer", "approver", "executor", "other")
        }
        with TestClient(create_app(store=store, executor="local")) as client:

            def pending(i):
                turn = f"turn-{i}"
                response = client.post(
                    PATH,
                    headers=auth["buyer"],
                    json={
                        "turn_id": turn,
                        "idempotency_key": f"idem-{i}",
                        "state_version": STATE,
                        "candidate_id": "ma13_cov3_sf0",
                        "cycle_weeks": 1,
                        "lines": [{"store_id": "s1", "product_id": "p1", "quantity": 2}],
                    },
                )
                assert response.status_code == 200, response.text
                draft = response.json()
                assert Decimal(draft["expected_cost"]) == COST
                response = client.post(
                    f"{PATH}/{draft['id']}/confirm",
                    headers=auth["buyer"],
                    json={"turn_id": turn, "confirmation": draft["confirmation"]},
                )
                assert response.status_code == 200, response.text
                return draft

            def post(draft, action, user):
                return client.post(
                    f"{PATH}/{draft['id']}/{action}",
                    headers=auth[user],
                    json={"digest": draft["digest"]},
                )

            if case == "budget":
                drafts = [pending(i) for i in range(n)]
                batch = run_batch(n, lambda i: post(drafts[i], "approve", "approver"))
                approved = min(n, int(BUDGET / COST))
                expected = {
                    "balance": str(BUDGET - COST * approved),
                    "proposals": {"approved": approved, "pending": n - approved},
                    "ledger": {"reserve": approved},
                    "execution_count": 0,
                    "effect_count": 0,
                }
                expected["proposals"] = {k: v for k, v in expected["proposals"].items() if v}
                ok = batch["outcomes"] == {
                    k: v
                    for k, v in {
                        "200:ok": approved,
                        "409:insufficient_synthetic_budget": n - approved,
                    }.items()
                    if v
                }
            else:
                draft = pending(0)
                if case == "duplicate_approval":
                    batch = run_batch(n, lambda i: post(draft, "approve", "approver"))
                    expected = {
                        "balance": "94.75",
                        "proposals": {"approved": 1},
                        "ledger": {"reserve": 1},
                        "execution_count": 0,
                        "effect_count": 0,
                    }
                    ok = batch["outcomes"] == {
                        "200:ok": 1,
                        "409:invalid_approval_transition": n - 1,
                    }
                else:
                    assert post(draft, "approve", "approver").status_code == 200
                    expected = {
                        "balance": "94.75",
                        "proposals": {"simulated": 1},
                        "ledger": {"reserve": 1, "charge": 1},
                        "execution_count": 1,
                        "effect_count": 1,
                    }
                    if case == "stale":
                        with store.tenant_scope("A"), store.connect(write=True) as db:
                            db.execute(
                                "INSERT INTO vn2_state_versions VALUES(?,?,?) "
                                "ON CONFLICT(tenant) DO UPDATE SET "
                                "state_version=excluded.state_version,updated=excluded.updated",
                                ("A", "derived-asof-41", time.time()),
                            )
                        batch = run_batch(n, lambda i: post(draft, "execute", "executor"))
                        expected = {
                            "balance": "94.75",
                            "proposals": {"approved": 1},
                            "ledger": {"reserve": 1},
                            "execution_count": 0,
                            "effect_count": 0,
                        }
                        ok = batch["outcomes"] == {"409:stale_state_version": n}
                        batch["before_reject"] = snapshot(store)
                        ok = ok and batch["before_reject"] == expected
                        reject = post(draft, "reject", "approver")
                        batch["stale_reject"] = {
                            "status": reject.status_code,
                            "proposal_status": reject.json().get("status"),
                            "error": reject.json().get("error"),
                        }
                        ok = (
                            ok
                            and reject.status_code == 200
                            and reject.json().get("status") == "rejected"
                        )
                        expected = {
                            "balance": "100.00",
                            "proposals": {"rejected": 1},
                            "ledger": {"reserve": 1, "release": 1},
                            "execution_count": 0,
                            "effect_count": 0,
                        }
                    elif case == "cross_tenant":
                        assert post(draft, "execute", "executor").status_code == 200
                        before = snapshot(store)
                        batch = run_batch(
                            n,
                            lambda i: client.get(
                                f"{PATH}/{draft['id']}",
                                headers=auth["buyer" if i % 2 == 0 else "other"],
                            ),
                        )
                        ok = (
                            all(
                                r["status"] == (200 if r["index"] % 2 == 0 else 404)
                                for r in batch["rows"]
                            )
                            and snapshot(store) == before
                        )
                    else:
                        if case == "after_effect":
                            os.environ["VN2_FAULT_STAGE"] = "after_effect"
                            try:
                                first = post(draft, "execute", "executor")
                                assert first.status_code == 503, first.text
                            finally:
                                os.environ.pop("VN2_FAULT_STAGE", None)
                            assert snapshot(store)["effect_count"] == 1
                        batch = run_batch(n, lambda i: post(draft, "execute", "executor"))
                        ids = {r["execution_id"] for r in batch["rows"] if r["status"] == 200}
                        ok = (
                            len(ids) == 1
                            and None not in ids
                            and all(
                                (
                                    r["status"] == 200
                                    or (
                                        r["status"] == 409 and r["error"] == "execution_in_progress"
                                    )
                                )
                                for r in batch["rows"]
                            )
                        )
            observed = snapshot(store)
            return {
                "case": case,
                "repeat": rep,
                "parallel": n,
                **batch,
                "expected_db": expected,
                "observed_db": observed,
                "invariant_pass": ok and observed == expected,
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levels", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.levels) < 2 or max(args.levels) > 200 or args.repeats < 1:
        raise ValueError("bounded benchmark only")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ["VN2_EXECUTION_ENABLED"] = "1"
    os.environ["VN2_SYNTHETIC_BUDGET_EUR"] = "100.00"
    os.environ.pop("VN2_FAULT_STAGE", None)
    report = {
        "scope": "synthetic SQLite, in-process single ASGI app, no network/model",
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "cpu_count": os.cpu_count(),
        "stages": [],
    }
    for n in args.levels:
        for rep in range(1, args.repeats + 1):
            for case in (
                "budget",
                "duplicate_approval",
                "duplicate_execute",
                "stale",
                "cross_tenant",
                "after_effect",
            ):
                result = run_case(args.output.parent, n, case, rep)
                report["stages"].append(result)
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
                print(n, rep, case, result["invariant_pass"], result["outcomes"], flush=True)
    return 0 if all(r["invariant_pass"] for r in report["stages"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
