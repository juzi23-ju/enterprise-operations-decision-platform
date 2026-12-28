"""Verify archived V31 write, lifecycle and PostgreSQL reference metrics."""

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments/v31-followup-20261228"


def test_paired_write_archives_and_stale_release():
    summary = json.loads((ROOT / "write-summary.json").read_text(encoding="utf-8-sig"))
    for arm in ("baseline", "fixed"):
        raw = gzip.decompress((ROOT / f"{arm}.json.gz").read_bytes())
        assert hashlib.sha256(raw).hexdigest() == summary[arm]["sha256"]
        stages = json.loads(raw)["stages"]
        assert len(stages) == 72
        assert sum(r["requests"] for r in stages) == 6660
        assert {r["parallel"] for r in stages} == {20, 50, 100, 200}
        for stage in stages:
            assert stage["invariant_pass"]
            assert stage["expected_db"] == stage["observed_db"]
            if stage["case"] == "stale":
                assert stage["stale_reject"]["status"] == (409 if arm == "baseline" else 200)
                assert stage["observed_db"]["balance"] == (
                    "94.75" if arm == "baseline" else "100.00"
                )
            if stage["case"] in ("duplicate_execute", "after_effect"):
                assert stage["observed_db"]["effect_count"] == 1
                assert stage["observed_db"]["ledger"]["charge"] == 1


def test_reference_pg_and_three_rounds_not_runtime_promotion():
    pg = json.loads((ROOT / "pg-reference.json").read_text(encoding="utf-8-sig"))
    assert pg["competing_approvals"]["outcomes"] == {"approved": 19, "insufficient": 81}
    assert pg["duplicate_executions"]["outcomes"] == {"simulated": 1, "duplicate_or_stale": 199}
    assert pg["ledger"] == {"reserve": 19, "charge": 1}
    assert pg["effects"] == 1
    assert pg["rls"]["cross_tenant_select_rows"] == 0
    assert pg["rls"]["cross_tenant_insert_blocked"]
    assert pg["rls"]["no_tenant_default_deny"]
    assert pg["rls"]["transaction_local_pool_reuse"]
    assert pg["backup_restore"]["passed"]
    f = json.loads((ROOT / "flywheel.json").read_text(encoding="utf-8-sig"))
    assert [r["matched_published"] for r in f["rounds"]] == [2, 4, 6]
    assert all(r["unexpected_exact_case_hits"] == 0 for r in f["rounds"])
    assert all(x["cross_tenant_hits"] == 0 for r in f["rounds"] for x in r["rows"])
    assert f["withdrawal"] == {
        "status": "revoked",
        "old_citation_valid": False,
        "old_case_visible": False,
    }
