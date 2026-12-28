"""Paired ASGI load of the same application against SQLite and real disposable PG."""

import argparse
import json
import os
import platform
import sqlite3
from pathlib import Path

from operations.postgres_store import PostgresStore, tables
from operations.storage import Store
from scripts.bench_vn2_write_invariants import run_case

CASES = (
    "budget",
    "duplicate_approval",
    "duplicate_execute",
    "stale",
    "cross_tenant",
    "after_effect",
)


class DisposablePostgres:
    def __init__(self):
        self.initialized = False
        self.version = None

    def __call__(self, ignored):
        store = PostgresStore(os.environ["XY_PG_BENCH_DSN"], os.environ["XY_PG_BENCH_OWNER_DSN"])
        store.initialize()
        try:
            with store.system_scope(), store.connect(write=True) as db:
                name = db.execute("SELECT current_database(),version()").fetchone()
                if name[0] != "xy_bench":
                    raise RuntimeError("explicit disposable benchmark database required")
                self.version = name[1]
                if not self.initialized:
                    if any(db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables()):
                        raise RuntimeError("initial benchmark database must be empty")
                    self.initialized = True
                else:
                    # Only reset the named database we initialized empty in this process.
                    db.execute(f"TRUNCATE {','.join(tables())} RESTART IDENTITY CASCADE")
            return store
        except BaseException:
            store.close()
            raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--levels", nargs="+", type=int, default=[20, 50, 100, 200])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--confirm-disposable", action="store_true", required=True)
    args = p.parse_args()
    if args.output.exists() or min(args.levels) < 2 or max(args.levels) > 200 or args.repeats < 1:
        raise ValueError("fresh output and bounded load required")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ["VN2_EXECUTION_ENABLED"] = "1"
    os.environ["VN2_SYNTHETIC_BUDGET_EUR"] = "100.00"
    os.environ.pop("VN2_FAULT_STAGE", None)
    pg = DisposablePostgres()
    result = {
        "scope": "same in-process synthetic single ASGI app, actual PG loopback vs SQLite local",
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "cpu_count": os.cpu_count(),
        "pg_connections": 16,
        "postgres": None,
        "stages": [],
    }
    for n in args.levels:
        for rep in range(1, args.repeats + 1):
            for ci, case in enumerate(CASES):
                arms = [("sqlite", Store), ("postgres", pg)]
                if (rep + ci) % 2:
                    arms.reverse()
                for engine, factory in arms:
                    run = run_case(args.output.parent, n, case, rep, store_factory=factory)
                    result["stages"].append({"engine": engine, **run})
                    result["postgres"] = pg.version
                    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
                    print(engine, n, rep, case, run["invariant_pass"], run["outcomes"], flush=True)
    return 0 if all(r["invariant_pass"] for r in result["stages"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
