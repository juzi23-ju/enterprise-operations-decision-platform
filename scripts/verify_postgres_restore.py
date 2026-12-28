"""Compare two explicitly named disposable PostgreSQL platform databases after restore."""

import argparse
import json
import os
from pathlib import Path

from operations.postgres_store import PostgresStore, tables
from scripts.migrate_sqlite_to_postgres import fingerprint


def snapshot(store, expected_db):
    with store.system_scope(), store.connect() as db:
        if db.execute("SELECT current_database()").fetchone()[0] != expected_db:
            raise RuntimeError("only the named disposable database is supported")
        return {
            t: {"rows": len(rows), "sha256": fingerprint(rows)}
            for t in tables()
            for rows in [db.execute(f"SELECT * FROM {t}").fetchall()]
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    old = PostgresStore(os.environ["XY_PG_MIGRATE_DSN"], os.environ["XY_PG_MIGRATE_OWNER_DSN"])
    new = PostgresStore(os.environ["XY_PG_RESTORE_DSN"], os.environ["XY_PG_RESTORE_OWNER_DSN"])
    try:
        old.initialize()
        new.initialize()
        source = snapshot(old, "xy_migrate")
        restored = snapshot(new, "xy_restore")
        assert source == restored
        with new.connect() as db:
            assert db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        with new.tenant_scope("B"), new.connect() as db:
            assert db.execute("SELECT COUNT(*) FROM vn2_proposals").fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1
        with new.tenant_scope("A"), new.connect() as db:
            assert db.execute("SELECT COUNT(*) FROM vn2_execution_effects").fetchone()[0] == 1
        report = {
            "schema": "platform-pg-dump-restore-v1",
            "tables": source,
            "rows": sum(r["rows"] for r in source.values()),
            "all_rows_match": True,
            "restored_rls_default_deny": True,
            "restored_cross_tenant_denied": True,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        print("Restore verified", len(source), "tables", report["rows"], "rows")
    finally:
        old.close()
        new.close()


if __name__ == "__main__":
    main()
