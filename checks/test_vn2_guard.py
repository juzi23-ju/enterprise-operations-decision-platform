"""Fail-closed tests for the VN2 as-of guard and read-only history repository.

All fixtures are synthetic. No sealed evaluation file is created that could be
mistaken for real data; sealed paths are only referenced as forbidden names.
"""

import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from operations import vn2_repository
from operations.security import Actor, Problem
from operations.vn2_guard import AccessAudit, DatasetScope, validate_access
from operations.vn2_repository import HistoryRepository

AUDIT_KEYS = {
    "actor_id",
    "actor_role",
    "actor_tenant",
    "dataset",
    "scope_tenant",
    "week_from",
    "week_to",
    "as_of_week",
    "decision",
    "code",
    "recorded_at",
}
HISTORY_COLUMNS = ["store_id", "product_id", "week_idx", "sales_qty", "in_stock"]


def _actor(tenant="A", actor_id="buyer", role="buyer", session="s1"):
    return Actor(id=actor_id, tenant=tenant, role=role, session=session)


def _scope(tenant="A", **overrides):
    values = {"dataset": "history", "tenant": tenant}
    values.update(overrides)
    return DatasetScope(**values)


def _expect_denied(callable_, *, status, code):
    with pytest.raises(Problem) as exc:
        callable_()
    assert (exc.value.status, exc.value.code) == (status, code)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _try_link(link, target, *, is_dir=False):
    try:
        link.symlink_to(target, target_is_directory=is_dir)
        return True
    except OSError:
        pass
    if os.name == "nt":
        completed = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            check=False,
        )
        return completed.returncode == 0 and link.exists()
    return False


def _default_rows():
    rows = []
    for week in range(1, 7):
        rows.append(["S1", "P1", str(week), str(10 * week + 1), "true" if week % 2 else "false"])
    rows.append(["S1", "P2", "3", "7", "true"])
    rows.append(["S2", "P1", "5", "9", "false"])
    return rows


def _write_fact(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HISTORY_COLUMNS)
        writer.writerows(rows)


def _make_snapshot(root, rows=None, *, manifest_overrides=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    fact = root / "fact_weekly_sales.csv"
    _write_fact(fact, _default_rows() if rows is None else rows)
    fact_table = {
        "file": "fact_weekly_sales.csv",
        "granularity": "store_id x product_id x week_idx",
        "unique_key": ["store_id", "product_id", "week_idx"],
        "columns": list(HISTORY_COLUMNS),
        "rows": len(_default_rows() if rows is None else rows),
        "sha256": _sha256(fact),
        "data_origin": "real:vn2",
    }
    manifest = {
        "schema_version": "vn2-dataset-v1",
        "rule_version": "vn2-etl-v1",
        "data_origin": "real:vn2",
        "week_index_base": 1,
        "tables": {"fact_weekly_sales": fact_table},
    }
    if manifest_overrides:
        manifest_overrides(manifest)
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return root, manifest


def _repository(root, *, tenant="A", audit=None, **scope_overrides):
    return HistoryRepository(
        root,
        scope=_scope(tenant, **scope_overrides),
        audit=audit,
    )


def test_validate_access_allows_bounded_history_within_as_of_boundary():
    audit = AccessAudit()
    assert validate_access(_actor(), _scope(), (1, 10), 10, audit=audit) is None
    assert validate_access(_actor(), _scope(), (1, 1), 1, audit=audit) is None
    entries = audit.entries()
    assert len(entries) == 2
    assert all(set(entry) == AUDIT_KEYS for entry in entries)
    assert [entry["decision"] for entry in entries] == ["allow", "allow"]
    assert [entry["code"] for entry in entries] == ["ok", "ok"]
    assert entries[0]["week_to"] == 10
    assert entries[0]["as_of_week"] == 10


@pytest.mark.parametrize(
    "dataset", ["sealed", "SEALED", "history_sealed", "eval_demand_long", "official_replay"]
)
def test_validate_access_rejects_sealed_scope(dataset):
    audit = AccessAudit()
    _expect_denied(
        lambda: validate_access(_actor(), _scope(dataset=dataset), (1, 3), 3, audit=audit),
        status=403,
        code="sealed_or_unknown_scope_forbidden",
    )
    entries = audit.entries()
    assert len(entries) == 1
    assert entries[0]["decision"] == "deny"
    assert entries[0]["code"] == "sealed_or_unknown_scope_forbidden"
    assert set(entries[0]) == AUDIT_KEYS


def test_validate_access_rejects_unknown_scope():
    _expect_denied(
        lambda: validate_access(_actor(), _scope(dataset="unknown"), (1, 3), 3),
        status=403,
        code="sealed_or_unknown_scope_forbidden",
    )


@pytest.mark.parametrize("requested_range", [(1, 11), (11, 11), (10, 11), (5, 12)])
def test_validate_access_rejects_future_week_after_as_of(requested_range):
    audit = AccessAudit()
    _expect_denied(
        lambda: validate_access(_actor(), _scope(), requested_range, 10, audit=audit),
        status=403,
        code="future_week_forbidden",
    )
    entry = audit.entries()[-1]
    assert entry["decision"] == "deny"
    assert entry["code"] == "future_week_forbidden"
    assert set(entry) == AUDIT_KEYS


def test_validate_access_accepts_week_equal_to_as_of_and_rejects_plus_one():
    assert validate_access(_actor(), _scope(), (1, 10), 10) is None
    assert validate_access(_actor(), _scope(), (10, 10), 10) is None
    _expect_denied(
        lambda: validate_access(_actor(), _scope(), (1, 11), 10),
        status=403,
        code="future_week_forbidden",
    )


@pytest.mark.parametrize("as_of_week", [0, -1, 158, 999, None, "10", 1.5, True])
def test_validate_access_rejects_invalid_as_of_week(as_of_week):
    _expect_denied(
        lambda: validate_access(_actor(), _scope(), (1, 1), as_of_week),
        status=422,
        code="invalid_as_of_week",
    )


def test_validate_access_rejects_cross_tenant_read():
    audit = AccessAudit()
    _expect_denied(
        lambda: validate_access(_actor(tenant="A"), _scope(tenant="B"), (1, 3), 3, audit=audit),
        status=403,
        code="cross_tenant_forbidden",
    )
    entry = audit.entries()[-1]
    assert entry["actor_tenant"] == "A"
    assert entry["scope_tenant"] == "B"
    assert entry["decision"] == "deny"


@pytest.mark.parametrize(
    "requested_range",
    [
        (-1, 3),
        (0, 3),
        (1, -1),
        (-5, -1),
        (5, 4),
        (None, 5),
        (1, None),
        ("1", 3),
        (1, "3"),
        (1.5, 3),
        (True, 3),
        (1, False),
        (1,),
        (1, 2, 3),
        "1-3",
        {"from": 1, "to": 3},
        {1, 2},
        None,
        (1, 158),
        (1, 1000),
        (0, 158),
    ],
)
def test_validate_access_rejects_negative_unbounded_or_malformed_range(requested_range):
    _expect_denied(
        lambda: validate_access(_actor(), _scope(), requested_range, 10),
        status=422,
        code="invalid_week_range",
    )


def test_validate_access_rejects_range_beyond_scope_max_week():
    _expect_denied(
        lambda: validate_access(_actor(), _scope(max_week=100), (1, 101), 50),
        status=422,
        code="week_out_of_bounds",
    )


def test_validate_access_rejects_sealed_week_range_in_scope():
    scope = _scope(sealed_ranges=((134, 157),))
    assert validate_access(_actor(), scope, (1, 133), 133) is None
    _expect_denied(
        lambda: validate_access(_actor(), scope, (130, 140), 140),
        status=403,
        code="sealed_week_forbidden",
    )
    _expect_denied(
        lambda: validate_access(_actor(), scope, (134, 134), 134),
        status=403,
        code="sealed_week_forbidden",
    )


@pytest.mark.parametrize(
    "sealed_ranges",
    [
        [(134, 157)],
        ((134,),),
        ((134, 157, 158),),
        (("134", 157),),
        ((157, 134),),
        ((True, 157),),
        ("sealed",),
    ],
)
def test_validate_access_rejects_malformed_sealed_ranges(sealed_ranges):
    _expect_denied(
        lambda: validate_access(_actor(), _scope(sealed_ranges=sealed_ranges), (1, 3), 3),
        status=403,
        code="untrusted_dataset_scope",
    )


@pytest.mark.parametrize(
    "actor",
    [
        None,
        {"id": "buyer", "tenant": "A", "role": "admin", "session": "forged"},
        "buyer",
        Actor(id="", tenant="A", role="buyer", session="s1"),
        Actor(id="buyer", tenant="", role="buyer", session="s1"),
        Actor(id=123, tenant="A", role="buyer", session="s1"),
        Actor(id="buyer", tenant=("A",), role="buyer", session="s1"),
    ],
)
def test_validate_access_rejects_untrusted_actor_context(actor):
    _expect_denied(
        lambda: validate_access(actor, _scope(), (1, 3), 3),
        status=403,
        code="untrusted_actor_context",
    )


@pytest.mark.parametrize(
    "scope",
    [
        None,
        {"dataset": "history", "tenant": "A"},
        "history",
        _scope(tenant=""),
        _scope(tenant=None),
        _scope(max_week=0),
        _scope(max_week=158),
        _scope(max_week="157"),
        _scope(max_week=True),
    ],
)
def test_validate_access_rejects_untrusted_dataset_scope(scope):
    _expect_denied(
        lambda: validate_access(_actor(), scope, (1, 3), 3),
        status=403,
        code="untrusted_dataset_scope",
    )


def test_denial_audit_contains_metadata_only_and_no_demand_content():
    audit = AccessAudit()
    _expect_denied(
        lambda: validate_access(
            _actor(),
            _scope(tenant="B"),
            (-1, 999),
            "987654",
            audit=audit,
        ),
        status=403,
        code="cross_tenant_forbidden",
    )
    _expect_denied(
        lambda: validate_access(
            _actor(),
            _scope(),
            (1, 50),
            10,
            audit=audit,
        ),
        status=403,
        code="future_week_forbidden",
    )
    entries = audit.entries()
    assert len(entries) == 2
    serialized = json.dumps(entries, ensure_ascii=False)
    assert all(set(entry) == AUDIT_KEYS for entry in entries)
    assert all(entry["decision"] == "deny" for entry in entries)
    for forbidden in ("sales_qty", "demand", "987654", "S1", "P1", "rows"):
        assert forbidden not in serialized


def test_audit_supports_list_and_callable_sinks():
    collected = []
    validate_access(_actor(), _scope(), (1, 2), 2, audit=collected)
    assert collected and collected[-1]["decision"] == "allow"
    called = []
    validate_access(_actor(), _scope(), (1, 2), 2, audit=called.append)
    assert called and called[-1]["decision"] == "allow"


def test_repository_returns_sorted_bounded_slice_and_is_repeatable(tmp_path):
    root, _ = _make_snapshot(tmp_path / "vn2")
    audit = AccessAudit()
    repo = _repository(root, audit=audit)

    first = repo.history(_actor(), "S1", "P1", 1, 3, 3)
    second = repo.history(_actor(), "S1", "P1", 1, 3, 3)
    assert first == second
    assert first.result_hash == second.result_hash
    assert first.tenant == "A"
    assert first.data_origin == "real:vn2"
    assert first.week_index_base == 1
    assert first.as_of_week == 3
    assert [row.week_idx for row in first.rows] == [1, 2, 3]
    assert all(row.week_idx <= 3 for row in first.rows)
    assert all(row.store_id == "S1" and row.product_id == "P1" for row in first.rows)
    assert [row.sales_qty for row in first.rows] == [11, 21, 31]
    assert [row.in_stock for row in first.rows] == [True, False, True]
    assert audit.entries()[-1]["decision"] == "allow"
    assert set(audit.entries()[-1]) == AUDIT_KEYS

    boundary = repo.history(_actor(), "S1", "P1", 3, 3, 3)
    assert [row.week_idx for row in boundary.rows] == [3]

    unfiltered = repo.history(_actor(), None, None, 1, 4, 4)
    keys = [(row.store_id, row.product_id, row.week_idx) for row in unfiltered.rows]
    assert keys == [
        ("S1", "P1", 1),
        ("S1", "P1", 2),
        ("S1", "P1", 3),
        ("S1", "P1", 4),
        ("S1", "P2", 3),
    ]
    assert keys == sorted(keys)
    assert all(key[2] <= 4 for key in keys)
    assert len(keys) == len(set(keys))


def test_repository_denies_future_week_cross_tenant_and_sealed_scope(tmp_path):
    root, _ = _make_snapshot(tmp_path / "vn2")
    repo = _repository(root)

    _expect_denied(
        lambda: repo.history(_actor(), "S1", "P1", 1, 6, 5),
        status=403,
        code="future_week_forbidden",
    )
    _expect_denied(
        lambda: repo.history(_actor(), "S1", "P1", 1, 4, 3),
        status=403,
        code="future_week_forbidden",
    )
    _expect_denied(
        lambda: repo.history(_actor(), "S1", "P1", -2, 4, 5),
        status=422,
        code="invalid_week_range",
    )
    _expect_denied(
        lambda: _repository(root, tenant="B").history(_actor(tenant="A"), "S1", "P1", 1, 3, 3),
        status=403,
        code="cross_tenant_forbidden",
    )
    _expect_denied(
        lambda: _repository(root, dataset="sealed").history(_actor(), "S1", "P1", 1, 3, 3),
        status=403,
        code="sealed_or_unknown_scope_forbidden",
    )
    _expect_denied(
        lambda: repo.history(_actor(), "S1", "P1", -1, 3, 3),
        status=422,
        code="invalid_week_range",
    )


def test_repository_rejects_symlinked_history_file(tmp_path, monkeypatch):
    root, _ = _make_snapshot(tmp_path / "vn2")
    fact = root / "fact_weekly_sales.csv"
    outside = tmp_path / "outside.csv"
    outside.write_bytes(fact.read_bytes())
    fact.unlink()
    created = _try_link(fact, outside)
    if not created:
        monkeypatch.setattr(
            vn2_repository,
            "_is_reparse_point",
            lambda path: Path(path).name == "fact_weekly_sales.csv",
        )
    repo = _repository(root)
    _expect_denied(
        lambda: repo.history(_actor(), "S1", "P1", 1, 3, 3),
        status=403,
        code="unsafe_history_path",
    )


def test_repository_rejects_reparse_root(tmp_path, monkeypatch):
    root, _ = _make_snapshot(tmp_path / "vn2")
    link = tmp_path / "vn2-link"
    created = _try_link(link, root, is_dir=True)
    if not created:
        monkeypatch.setattr(
            vn2_repository,
            "_is_reparse_point",
            lambda path: Path(path).name == "vn2",
        )
        link = root
    repo = _repository(link)
    _expect_denied(
        lambda: repo.history(_actor(), "S1", "P1", 1, 3, 3),
        status=503,
        code="history_snapshot_unavailable",
    )


@pytest.mark.parametrize(
    ("filename", "status", "code"),
    [
        ("sealed/eval_demand_long.csv", 403, "sealed_path_forbidden"),
        ("../sealed/eval_demand_long.csv", 403, "sealed_path_forbidden"),
        ("official_replay/fact.csv", 403, "sealed_path_forbidden"),
        ("eval_demand_long.csv", 403, "sealed_path_forbidden"),
        ("../fact_weekly_sales.csv", 403, "unsafe_history_path"),
        ("subdir/fact_weekly_sales.csv", 403, "unsafe_history_path"),
        ("distractor.csv", 403, "unsafe_history_path"),
        (None, 500, "history_snapshot_integrity_failed"),
    ],
)
def test_repository_rejects_sealed_or_traversal_table_paths(tmp_path, filename, status, code):
    def mutate(manifest):
        manifest["tables"]["fact_weekly_sales"]["file"] = filename

    root, _ = _make_snapshot(tmp_path / "vn2", manifest_overrides=mutate)
    repo = _repository(root)
    _expect_denied(
        lambda: repo.history(_actor(), "S1", "P1", 1, 3, 3),
        status=status,
        code=code,
    )


def test_repository_accepts_etl_manifest_with_declared_retained_extra_columns(tmp_path):
    root = tmp_path / "vn2"
    root.mkdir()
    columns = HISTORY_COLUMNS + ["combo_id", "data_origin"]
    fact = root / "fact_weekly_sales.csv"
    with fact.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerow(["S1", "P1", "1", "10", "true", "C1", "real:vn2"])
        writer.writerow(["S1", "P1", "2", "11", "false", "C1", "real:vn2"])
    fact_table = {
        "file": "fact_weekly_sales.csv",
        "granularity": "store_id x product_id x week_idx",
        "unique_key": ["store_id", "product_id", "week_idx"],
        "columns": columns,
        "rows": 2,
        "sha256": _sha256(fact),
        "data_origin": "real:vn2",
        "schema_mapping": {
            "column_mapping": {},
            "retained_extra_columns": ["combo_id", "data_origin"],
            "dropped_extra_columns": [],
        },
    }
    manifest = {
        "schema_version": "vn2-dataset-v1",
        "rule_version": "vn2-etl-v1",
        "data_origin": "real:vn2",
        "week_index_base": 1,
        "tables": {"fact_weekly_sales": fact_table},
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    slice_ = _repository(root).history(_actor(), "S1", "P1", 1, 2, 2)
    assert [(row.week_idx, row.sales_qty, row.in_stock) for row in slice_.rows] == [
        (1, 10, True),
        (2, 11, False),
    ]
    assert slice_.data_origin == "real:vn2"


def test_repository_rejects_undeclared_or_mismatched_extra_columns(tmp_path):
    def undeclared(manifest):
        manifest["tables"]["fact_weekly_sales"]["columns"] = HISTORY_COLUMNS + ["extra"]

    root, _ = _make_snapshot(tmp_path / "vn2-undeclared", manifest_overrides=undeclared)
    _expect_denied(
        lambda: _repository(root).history(_actor(), "S1", "P1", 1, 2, 2),
        status=500,
        code="history_snapshot_integrity_failed",
    )

    def mismatched(manifest):
        table = manifest["tables"]["fact_weekly_sales"]
        table["columns"] = HISTORY_COLUMNS + ["combo_id"]
        table["schema_mapping"] = {"retained_extra_columns": ["other"]}

    root_bad, _ = _make_snapshot(tmp_path / "vn2-mismatch", manifest_overrides=mismatched)
    _expect_denied(
        lambda: _repository(root_bad).history(_actor(), "S1", "P1", 1, 2, 2),
        status=500,
        code="history_snapshot_integrity_failed",
    )


def test_repository_rejects_sealed_table_name_and_tampered_hash(tmp_path):
    def add_sealed(manifest):
        manifest["tables"]["sealed_eval"] = {"file": "other.csv"}

    root, _ = _make_snapshot(tmp_path / "vn2-sealed", manifest_overrides=add_sealed)
    _expect_denied(
        lambda: _repository(root).history(_actor(), "S1", "P1", 1, 3, 3),
        status=403,
        code="sealed_data_present_forbidden",
    )

    def break_hash(manifest):
        manifest["tables"]["fact_weekly_sales"]["sha256"] = "0" * 64

    root_bad, _ = _make_snapshot(tmp_path / "vn2-bad", manifest_overrides=break_hash)
    _expect_denied(
        lambda: _repository(root_bad).history(_actor(), "S1", "P1", 1, 3, 3),
        status=500,
        code="history_snapshot_integrity_failed",
    )


def test_repository_rejects_untrusted_data_origin_and_missing_snapshot(tmp_path):
    def synthetic_origin(manifest):
        manifest["data_origin"] = "synthetic:test"

    root, _ = _make_snapshot(tmp_path / "vn2-synthetic", manifest_overrides=synthetic_origin)
    _expect_denied(
        lambda: _repository(root).history(_actor(), "S1", "P1", 1, 3, 3),
        status=500,
        code="history_snapshot_integrity_failed",
    )
    _expect_denied(
        lambda: _repository(tmp_path / "missing").history(_actor(), "S1", "P1", 1, 3, 3),
        status=503,
        code="history_snapshot_unavailable",
    )


@pytest.mark.parametrize("value", ["", "   ", "x" * 129, 123, ["S1"]])
def test_repository_rejects_invalid_filters(tmp_path, value):
    root, _ = _make_snapshot(tmp_path / "vn2")
    repo = _repository(root)
    _expect_denied(
        lambda: repo.history(_actor(), value, None, 1, 3, 3),
        status=422,
        code="invalid_filter",
    )
