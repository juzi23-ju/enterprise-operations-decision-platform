"""Offline migration from a read-only current SQLite snapshot into empty PostgreSQL."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

from operations.postgres_store import PostgresStore, store_from_environment, tables

MONEY = {"expected_cost", "cost", "balance", "amount"}


def fingerprint(rows):
    """Order-independent byte-stable canonical row fingerprint; don't emit row contents."""
    encoded = sorted(
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for row in rows
    )
    return hashlib.sha256(("\n".join(encoded)).encode()).hexdigest()


def migrate_sqlite(source: Path, target: PostgresStore):
    """Copy once, verify within the same destination transaction, never overwrite rows."""
    if not isinstance(target, PostgresStore):
        raise ValueError("explicit PostgreSQL destination required")
    source = source.resolve(strict=True)
    if not source.is_file():
        raise ValueError("SQLite snapshot file required")
    target.initialize()
    src = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    try:
        src.execute("PRAGMA query_only=ON")
        src.execute("BEGIN")
        source_tables = {
            r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        names = tables()
        if source_tables - {"sqlite_sequence"} != set(names):
            raise RuntimeError("source snapshot schema mismatch")
        results = {}
        with target.system_scope(), target.connect(write=True) as db:
            if any(db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in names):
                raise RuntimeError("target database is not empty")
            for table in names:
                columns = [r["name"] for r in src.execute(f"PRAGMA table_info({table})")]
                pg_columns = [
                    r[0]
                    for r in db.execute(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema='public' AND table_name=? ORDER BY ordinal_position",
                        (table,),
                    )
                ]
                if columns != pg_columns:
                    raise RuntimeError("source and target column layouts differ")
                source_rows = src.execute(f"SELECT * FROM {table}").fetchall()
                marks = ",".join("?" for _ in columns)
                if source_rows:
                    db.executemany(
                        f"INSERT INTO {table}({','.join(columns)}) VALUES({marks})",
                        [tuple(r) for r in source_rows],
                    )
                target_rows = db.execute(f"SELECT * FROM {table}").fetchall()
                source_hash = fingerprint(source_rows)
                destination_hash = fingerprint(target_rows)
                if len(source_rows) != len(target_rows) or source_hash != destination_hash:
                    raise RuntimeError(f"row fingerprint mismatch for {table}")
                if "seq" in columns and source_rows:
                    next_seq = max(r["seq"] for r in source_rows) + 1
                    # This DDL is transactional and the integer comes from verified rows.
                    db.execute(f"ALTER TABLE {table} ALTER COLUMN seq RESTART WITH {next_seq}")
                results[table] = {"rows": len(source_rows), "sha256": source_hash}
        return {
            "schema": "sqlite-to-postgres-v1",
            "tables": results,
            "total_rows": sum(item["rows"] for item in results.values()),
            "all_rows_match": True,
            "source_opened_read_only": True,
        }
    finally:
        src.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirm-empty-disposable-target", action="store_true", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError("refusing to overwrite migration report")
    target = store_from_environment(args.source)
    try:
        result = migrate_sqlite(args.source, target)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        print(json.dumps({"tables": len(result["tables"]), "rows": result["total_rows"]}))
    finally:
        target.close()


if __name__ == "__main__":
    main()
