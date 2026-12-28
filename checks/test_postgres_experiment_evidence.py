"""Evidence check for real platform PostgreSQL and paired HTTP load."""

import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments/postgres-platform-20261228"


def test_paired_http_raw_evidence():
    summary = json.loads((ROOT / "pair-summary.json").read_text(encoding="utf-8-sig"))
    raw = gzip.decompress((ROOT / "pair-raw.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == summary["raw_sha256"]
    stages = json.loads(raw)["stages"]
    assert len(stages) == 144
    for engine in ("sqlite", "postgres"):
        rows = [r for r in stages if r["engine"] == engine]
        assert len(rows) == 72 and sum(r["requests"] for r in rows) == 6660
        assert all(r["invariant_pass"] and r["expected_db"] == r["observed_db"] for r in rows)
        for n in (20, 50, 100, 200):
            sample = [r for r in rows if r["parallel"] == n]
            assert len(sample) == 18
            lat = sorted(x["ms"] for r in sample for x in r["rows"])
            expected = summary["arms"][engine]["levels"][str(n)]
            assert len(lat) == expected["requests"]
            assert lat[math.ceil(0.95 * len(lat)) - 1] == expected["pooled_p95_ms"]
            assert (
                round(statistics.median(r["throughput_rps"] for r in sample), 2)
                == expected["median_batch_rps"]
            )
    assert summary["delta_200"] == {"median_batch_rps_pct": 69.15, "pooled_p95_pct": -22.43}


def test_actual_platform_migration_restore_and_primary_stack():
    migration = json.loads((ROOT / "migration.json").read_text(encoding="utf-8-sig"))
    restore = json.loads((ROOT / "restore.json").read_text(encoding="utf-8-sig"))
    stack = json.loads((ROOT / "aegis-stack.json").read_text(encoding="utf-8-sig"))
    assert migration["all_rows_match"] and migration["source_opened_read_only"]
    assert len(migration["tables"]) == 24 and migration["total_rows"] == 32
    assert migration["tables"]["vn2_cases"]["rows"] == 1
    assert restore["all_rows_match"] and len(restore["tables"]) == 24 and restore["rows"] == 34
    assert restore["restored_rls_default_deny"] and restore["restored_cross_tenant_denied"]
    assert stack["storage"] == "postgres" and stack["status"] == "passed"
    assert len(stack["checks"]) == 13 and stack["business_writes"] == 0
