"""Read-only VN2 history repository.

The repository only opens the verified history snapshot under ``data/vn2``.
Sealed evaluation files are never part of the snapshot, never opened here, and
every query goes through the fail-closed as-of/tenant guard first.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from operations.security import Problem
from operations.vn2_etl import HISTORY_FIRST_WEEK, HISTORY_LAST_WEEK, WEEK_INDEX_BASE
from operations.vn2_guard import DatasetScope, validate_access

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "vn2"
ALLOWED_HISTORY_FILES = frozenset({"fact_weekly_sales.csv"})
HISTORY_COLUMNS = ["store_id", "product_id", "week_idx", "sales_qty", "in_stock"]
FORBIDDEN_FRAGMENTS = ("sealed", "eval_demand", "official_replay")
MAX_FILTER_LENGTH = 128


@dataclass(frozen=True)
class HistoryRow:
    store_id: str
    product_id: str
    week_idx: int
    sales_qty: int
    in_stock: bool


@dataclass(frozen=True)
class HistorySlice:
    tenant: str
    store_id: str | None
    product_id: str | None
    week_from: int
    week_to: int
    as_of_week: int
    rows: tuple[HistoryRow, ...]
    data_origin: str
    week_index_base: int
    result_hash: str


def _is_reparse_point(path: Path) -> bool:
    path = Path(path)
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        if callable(is_junction) and is_junction():
            return True
        result = os.lstat(path)
    except OSError:
        return True
    attributes = getattr(result, "st_file_attributes", 0)
    flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & flag)


def _has_forbidden(parts) -> bool:
    for part in parts:
        lowered = str(part).lower()
        if any(fragment in lowered for fragment in FORBIDDEN_FRAGMENTS):
            return True
    return False


def _safe_history_file(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name:
        raise Problem(500, "history_snapshot_integrity_failed")
    if _has_forbidden(PurePosixPath(name.replace("\\", "/")).parts):
        raise Problem(403, "sealed_path_forbidden")
    if name not in ALLOWED_HISTORY_FILES or "/" in name or "\\" in name:
        raise Problem(403, "unsafe_history_path")
    if not root.exists() or not root.is_dir() or _is_reparse_point(root):
        raise Problem(503, "history_snapshot_unavailable")
    target = root / name
    if _is_reparse_point(target):
        raise Problem(403, "unsafe_history_path")
    if not target.is_file():
        raise Problem(503, "history_snapshot_unavailable")
    resolved_root = root.resolve(strict=True)
    try:
        resolved_target = target.resolve(strict=True)
        resolved_target.relative_to(resolved_root)
    except (OSError, ValueError):
        raise Problem(403, "unsafe_history_path") from None
    if _has_forbidden(resolved_target.relative_to(resolved_root).parts):
        raise Problem(403, "sealed_path_forbidden")
    return target


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validated_columns(fact: dict) -> list[str]:
    """Accept canonical columns plus ETL-declared retained extra columns only."""
    columns = fact.get("columns")
    if not isinstance(columns, list):
        raise Problem(500, "history_snapshot_integrity_failed")
    if not all(isinstance(name, str) and name for name in columns):
        raise Problem(500, "history_snapshot_integrity_failed")
    if len(columns) != len(set(columns)):
        raise Problem(500, "history_snapshot_integrity_failed")
    if columns[: len(HISTORY_COLUMNS)] != HISTORY_COLUMNS:
        raise Problem(500, "history_snapshot_integrity_failed")
    extra = columns[len(HISTORY_COLUMNS) :]
    if not extra:
        return columns
    schema_mapping = fact.get("schema_mapping")
    if not isinstance(schema_mapping, dict):
        raise Problem(500, "history_snapshot_integrity_failed")
    retained = schema_mapping.get("retained_extra_columns")
    if not isinstance(retained, list) or not all(isinstance(name, str) for name in retained):
        raise Problem(500, "history_snapshot_integrity_failed")
    if retained != extra:
        raise Problem(500, "history_snapshot_integrity_failed")
    return columns


def _load_snapshot(root: Path) -> tuple[Path, dict, list[str]]:
    manifest_path = root / "manifest.json"
    if _is_reparse_point(manifest_path) or not manifest_path.is_file():
        raise Problem(503, "history_snapshot_unavailable")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise Problem(500, "history_snapshot_integrity_failed") from None
    if not isinstance(manifest, dict):
        raise Problem(500, "history_snapshot_integrity_failed")
    if manifest.get("data_origin") != "real:vn2":
        raise Problem(500, "history_snapshot_integrity_failed")
    if manifest.get("week_index_base") != WEEK_INDEX_BASE:
        raise Problem(500, "history_snapshot_integrity_failed")
    tables = manifest.get("tables")
    if not isinstance(tables, dict) or "fact_weekly_sales" not in tables:
        raise Problem(500, "history_snapshot_integrity_failed")
    for table_name, table in tables.items():
        if not isinstance(table, dict):
            raise Problem(500, "history_snapshot_integrity_failed")
        filename = table.get("file")
        if isinstance(filename, str) and _has_forbidden(PurePosixPath(filename).parts):
            raise Problem(403, "sealed_path_forbidden")
        if "sealed" in str(table_name).lower():
            raise Problem(403, "sealed_data_present_forbidden")
    fact = tables["fact_weekly_sales"]
    if fact.get("unique_key") != ["store_id", "product_id", "week_idx"]:
        raise Problem(500, "history_snapshot_integrity_failed")
    columns = _validated_columns(fact)
    history_file = _safe_history_file(root, fact.get("file"))
    expected_hash = fact.get("sha256")
    if not isinstance(expected_hash, str) or _sha256_file(history_file) != expected_hash.lower():
        raise Problem(500, "history_snapshot_integrity_failed")
    return history_file, manifest, columns


def _validate_filter(value, name: str):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_FILTER_LENGTH:
        raise Problem(422, "invalid_filter")
    return value


def _read_history_rows(
    history_file: Path, columns: list[str], store_id, product_id, week_from, week_to, as_of_week
):
    rows: list[HistoryRow] = []
    positions = {name: pos for pos, name in enumerate(HISTORY_COLUMNS)}
    expected_columns = len(columns)
    try:
        with history_file.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header != columns:
                raise Problem(500, "history_snapshot_integrity_failed")
            for row in reader:
                if len(row) != expected_columns:
                    raise Problem(500, "history_snapshot_integrity_failed")
                row_store = row[positions["store_id"]]
                row_product = row[positions["product_id"]]
                week_text = row[positions["week_idx"]]
                qty_text = row[positions["sales_qty"]]
                stock_text = row[positions["in_stock"]]
                week_idx = int(week_text)
                sales_qty = int(qty_text)
                if stock_text not in ("true", "false"):
                    raise Problem(500, "history_snapshot_integrity_failed")
                if not HISTORY_FIRST_WEEK <= week_idx <= HISTORY_LAST_WEEK:
                    raise Problem(500, "history_snapshot_integrity_failed")
                if sales_qty < 0:
                    raise Problem(500, "history_snapshot_integrity_failed")
                if week_idx > as_of_week or not week_from <= week_idx <= week_to:
                    continue
                if store_id is not None and row_store != store_id:
                    continue
                if product_id is not None and row_product != product_id:
                    continue
                rows.append(
                    HistoryRow(
                        store_id=row_store,
                        product_id=row_product,
                        week_idx=week_idx,
                        sales_qty=sales_qty,
                        in_stock=stock_text == "true",
                    )
                )
    except Problem:
        raise
    except (OSError, ValueError, UnicodeDecodeError, csv.Error):
        raise Problem(500, "history_snapshot_integrity_failed") from None
    rows.sort(key=lambda row: (row.store_id, row.product_id, row.week_idx))
    return tuple(rows)


def _result_hash(rows: tuple[HistoryRow, ...]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(
            f"{row.store_id}|{row.product_id}|{row.week_idx}|{row.sales_qty}|"
            f"{'true' if row.in_stock else 'false'}\n".encode()
        )
    return digest.hexdigest()


class HistoryRepository:
    """Tenant-scoped reader over one physical history snapshot."""

    def __init__(self, data_dir=None, *, scope: DatasetScope | None = None, audit=None):
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self.scope = scope
        self.audit = audit

    def history(
        self, actor, store_id=None, product_id=None, week_from=None, week_to=None, as_of_week=None
    ) -> HistorySlice:
        validate_access(actor, self.scope, (week_from, week_to), as_of_week, audit=self.audit)
        store_filter = _validate_filter(store_id, "store_id")
        product_filter = _validate_filter(product_id, "product_id")
        history_file, _manifest, columns = _load_snapshot(self.data_dir)
        rows = _read_history_rows(
            history_file,
            columns,
            store_filter,
            product_filter,
            week_from,
            week_to,
            as_of_week,
        )
        return HistorySlice(
            tenant=actor.tenant,
            store_id=store_filter,
            product_id=product_filter,
            week_from=week_from,
            week_to=week_to,
            as_of_week=as_of_week,
            rows=rows,
            data_origin="real:vn2",
            week_index_base=WEEK_INDEX_BASE,
            result_hash=_result_hash(rows),
        )


def default_repository() -> HistoryRepository:
    """Build the server-side repository from trusted process configuration only."""
    tenant = os.getenv("OPS_VN2_TENANT", "").strip()
    data_dir = os.getenv("OPS_VN2_DATA_DIR", "").strip()
    scope = DatasetScope(dataset="history", tenant=tenant) if tenant else None
    return HistoryRepository(data_dir or DEFAULT_DATA_DIR, scope=scope)


def history(
    actor,
    store_id,
    product_id,
    week_from,
    week_to,
    as_of_week,
    *,
    repository: HistoryRepository | None = None,
) -> HistorySlice:
    repo = repository if repository is not None else default_repository()
    return repo.history(actor, store_id, product_id, week_from, week_to, as_of_week)
