"""VN2 history ETL: explicit read whitelist, provenance hashes and atomic publish.

Only the five approved historical CSVs under ``01-vn2-derived/`` are ever read.
The sealed evaluation file is known by manifest identity and pinned hash only; its
content is never opened. Output snapshots are written to a temporary directory,
verified, then published atomically and deterministically.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath

DATA_ORIGIN = "real:vn2"
RULE_VERSION = "vn2-etl-v1"
SCHEMA_VERSION = "vn2-dataset-v1"
WEEK_INDEX_BASE = 1
HISTORY_FIRST_WEEK = 1
HISTORY_LAST_WEEK = 157
MAX_CELL_LENGTH = 512
HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
INT_RE = re.compile(r"^-?[0-9]+$")
QTY_RE = re.compile(r"^-?[0-9]+(?:\.[0-9]+)?$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

SOURCE_DIR_PREFIX = "01-vn2-derived"
FACT_REL = f"{SOURCE_DIR_PREFIX}/fact_weekly_sales.csv"
DIM_COMBO_REL = f"{SOURCE_DIR_PREFIX}/dim_combo.csv"
DIM_STORE_REL = f"{SOURCE_DIR_PREFIX}/dim_store.csv"
DIM_PRODUCT_REL = f"{SOURCE_DIR_PREFIX}/dim_product.csv"
INVENTORY_REL = f"{SOURCE_DIR_PREFIX}/inventory_initial.csv"

# Explicit whitelist: (table, source relative path, output file name). Nothing else is readable.
TABLE_SPECS: dict[str, dict] = {
    "fact_weekly_sales": {
        "source": FACT_REL,
        "output": "fact_weekly_sales.csv",
        "granularity": "store_id x product_id x week_idx",
        "unique_key": ["store_id", "product_id", "week_idx"],
        "columns": ["store_id", "product_id", "week_idx", "sales_qty", "in_stock"],
        "data_origin": DATA_ORIGIN,
    },
    "dim_combo": {
        "source": DIM_COMBO_REL,
        "output": "dim_combo.csv",
        "granularity": "store_id x product_id",
        "unique_key": ["store_id", "product_id"],
        "columns": ["store_id", "product_id"],
        "data_origin": DATA_ORIGIN,
    },
    "dim_store": {
        "source": DIM_STORE_REL,
        "output": "dim_store.csv",
        "granularity": "store_id",
        "unique_key": ["store_id"],
        "columns": ["store_id"],
        "data_origin": DATA_ORIGIN,
    },
    "dim_product": {
        "source": DIM_PRODUCT_REL,
        "output": "dim_product.csv",
        "granularity": "product_id",
        "unique_key": ["product_id"],
        "columns": ["product_id"],
        "data_origin": DATA_ORIGIN,
    },
    "inventory_initial": {
        "source": INVENTORY_REL,
        "output": "inventory_initial.csv",
        "granularity": "store_id x product_id",
        "unique_key": ["store_id", "product_id"],
        "columns": ["store_id", "product_id", "on_hand_qty", "in_transit_qty"],
        "data_origin": DATA_ORIGIN,
    },
}
WHITELIST = {spec["source"]: spec for spec in TABLE_SPECS.values()}
ALLOWED_INPUT_COLUMNS = {
    "fact_weekly_sales": ("store_id", "product_id", "week_idx", "sales_qty", "in_stock"),
    "dim_combo": ("store_id", "product_id"),
    "dim_store": ("store_id",),
    "dim_product": ("product_id",),
    "inventory_initial": ("store_id", "product_id", "on_hand_qty", "in_transit_qty"),
}

# Known auxiliary source columns kept alongside canonical output columns. Any other
# non-canonical column is dropped and recorded in the manifest, never an error.
EXTRA_COLUMN_WHITELIST = {
    "fact_weekly_sales": ("combo_id", "data_origin"),
    "inventory_initial": ("combo_id", "data_origin"),
}

# Pinned in docs/data-provenance.md; copied from the data package manifest only.
PINNED_SOURCE_SHA256 = {
    FACT_REL: "6480a66d92f2f7a4ac328e0b2ed654be78cefc4bdbe49e6e7c2f3c04bead741c",
    DIM_COMBO_REL: "d041a5a6fbb541c9a9b0f9884e0a08b0be498ea156ea4d27e3a6a5c80285af40",
    DIM_STORE_REL: "1600ecd84e281f59db204afdac7f096090257349ebcd3387e87dab4c7720f8e3",
    DIM_PRODUCT_REL: "622e25c448d37cdeb0f1f02811953efe5fe086e2ae9224e246237d3ed3dc8f35",
    INVENTORY_REL: "250a37ab6909f110e096b8eb3c959cea2c25c53be7879ec6a231489075a021ab",
}

SEALED_IDENTITY = {
    "path": f"{SOURCE_DIR_PREFIX}/sealed/eval_demand_long.csv",
    "rows": 4792,
    "sha256": "573c3bcd37a01f7c4be4ee8a83b46e2463d8da0cb03a690f7ba173d3214e55b5",
    "sealed": True,
    "readable": False,
    "ingested": False,
    "note": "identity and pinned hash from package manifest only; content never opened",
}

TIME_SPLITS = {
    "status": "pre_registered",
    "week_index_base": WEEK_INDEX_BASE,
    "history": {"from_week": 1, "to_week": 157},
    "development": {"from_week": 1, "to_week": 109},
    "validation": {"from_week": 110, "to_week": 133},
    "holdout": {"from_week": 134, "to_week": 157},
    "official_replay": {
        "isolated": True,
        "readable": False,
        "ingested": False,
        "note": "official sealed evaluation window is never ingested by the history ETL",
    },
}

# Exact path components that are forbidden; substring matches in unrelated names are allowed.
FORBIDDEN_PATH_COMPONENTS = (
    "sealed",
    "official_replay",
    "eval_demand",
    "eval_demand_long.csv",
)


class ETLValidationError(ValueError):
    def __init__(self, code: str, detail: str = ""):
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class DatasetManifest:
    schema_version: str
    rule_version: str
    data_origin: str
    week_index_base: int
    time_splits: dict
    sealed: dict
    source_files: dict
    tables: dict
    quality: dict
    output_hash: str
    week_date_map: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> DatasetManifest:
        try:
            return cls(
                schema_version=str(payload["schema_version"]),
                rule_version=str(payload["rule_version"]),
                data_origin=str(payload["data_origin"]),
                week_index_base=int(payload["week_index_base"]),
                time_splits=dict(payload["time_splits"]),
                sealed=dict(payload["sealed"]),
                source_files=dict(payload["source_files"]),
                tables=dict(payload["tables"]),
                quality=dict(payload["quality"]),
                output_hash=str(payload["output_hash"]),
                week_date_map=dict(payload.get("week_date_map") or {}),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ETLValidationError("invalid_manifest", type(exc).__name__) from None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _has_forbidden_fragment(parts) -> bool:
    return any(str(part).lower() in FORBIDDEN_PATH_COMPONENTS for part in parts)


def _is_reparse_point(path: Path) -> bool:
    """True for symlinks, Windows junctions and other reparse points."""
    path = Path(path)
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        if callable(is_junction) and is_junction():
            return True
        stat_result = os.lstat(path)
    except OSError:
        return True
    attributes = getattr(stat_result, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & reparse_flag)


def _reject_reparse_chain(root: Path, parts: tuple[str, ...]) -> None:
    current = root
    if _is_reparse_point(current):
        raise ETLValidationError("symlink_or_junction_forbidden", "source_root")
    for part in parts:
        current = current / part
        if _is_reparse_point(current):
            raise ETLValidationError("symlink_or_junction_forbidden", part)


def _resolve_whitelisted(source_dir: Path, rel_path: str) -> Path:
    """Resolve one explicit whitelist entry and reject every escape attempt."""
    if not isinstance(rel_path, str) or not rel_path:
        raise ETLValidationError("path_not_whitelisted", "empty")
    if "\\" in rel_path or rel_path.startswith("/") or re.match(r"^[A-Za-z]:", rel_path):
        raise ETLValidationError("path_escape_forbidden", "absolute_or_windows_path")
    pure = PurePosixPath(rel_path)
    parts = pure.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ETLValidationError("path_escape_forbidden", rel_path)
    if _has_forbidden_fragment(parts):
        raise ETLValidationError("sealed_path_forbidden", rel_path)
    if rel_path not in WHITELIST:
        raise ETLValidationError("path_not_whitelisted", rel_path)

    root = Path(source_dir)
    if not root.exists() or not root.is_dir():
        raise ETLValidationError("source_missing", str(root.name))
    _reject_reparse_chain(root, tuple(parts))
    candidate = root.joinpath(*parts)
    resolved_root = root.resolve(strict=True)
    try:
        resolved_candidate = candidate.resolve(strict=True)
    except OSError:
        raise ETLValidationError("source_file_missing", rel_path) from None
    if not resolved_candidate.is_file():
        raise ETLValidationError("source_file_missing", rel_path)
    if _has_forbidden_fragment(PurePosixPath(rel_path).parts):
        raise ETLValidationError("sealed_path_forbidden", rel_path)
    try:
        resolved_candidate.relative_to(resolved_root)
    except ValueError:
        raise ETLValidationError("path_escape_forbidden", rel_path) from None
    relative_parts = resolved_candidate.relative_to(resolved_root).parts
    if _has_forbidden_fragment(relative_parts):
        raise ETLValidationError("sealed_path_forbidden", rel_path)
    return candidate


def _normalize_manifest_path(value, rel_path: str) -> bool:
    if not isinstance(value, str):
        return False
    normalized = value.replace("\\", "/").strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized == rel_path or normalized.endswith("/" + rel_path)


def _extract_hash_entries(payload, found: dict[str, str]) -> None:
    if isinstance(payload, dict):
        sha = payload.get("sha256")
        if isinstance(sha, str) and HEX64.match(sha):
            for key in ("path", "file", "relative_path", "name", "filename"):
                for rel in WHITELIST:
                    if _normalize_manifest_path(payload.get(key), rel):
                        found.setdefault(rel, sha.lower())
        for key, value in payload.items():
            for rel in WHITELIST:
                if _normalize_manifest_path(key, rel):
                    if isinstance(value, str) and HEX64.match(value):
                        found.setdefault(rel, value.lower())
                    elif isinstance(value, dict):
                        nested = value.get("sha256")
                        if isinstance(nested, str) and HEX64.match(nested):
                            found.setdefault(rel, nested.lower())
            _extract_hash_entries(value, found)
    elif isinstance(payload, list):
        for item in payload:
            _extract_hash_entries(item, found)


def _load_expected_hashes(expected_manifest) -> dict[str, str]:
    if expected_manifest is None:
        return dict(PINNED_SOURCE_SHA256)
    payload = expected_manifest
    if isinstance(expected_manifest, (str, Path)):
        path = Path(expected_manifest)
        if _has_forbidden_fragment(path.parts):
            raise ETLValidationError("sealed_path_forbidden", "manifest")
        if not path.is_file():
            raise ETLValidationError("expected_manifest_missing", path.name)
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            raise ETLValidationError("expected_manifest_invalid", path.name) from None
    if not isinstance(payload, (dict, list)):
        raise ETLValidationError("expected_manifest_invalid", type(payload).__name__)
    found: dict[str, str] = {}
    _extract_hash_entries(payload, found)
    missing = sorted(rel for rel in WHITELIST if rel not in found)
    if missing:
        raise ETLValidationError("missing_expected_hash", ",".join(missing))
    return found


def _read_csv_rows(path: Path, label: str) -> tuple[list[str], list[list[str]]]:
    try:
        with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header:
                raise ETLValidationError("invalid_csv", f"{label}:empty_header")
            cleaned_header = [cell.strip() for cell in header]
            if any(not name for name in cleaned_header):
                raise ETLValidationError("invalid_csv", f"{label}:empty_column_name")
            if len(set(cleaned_header)) != len(cleaned_header):
                raise ETLValidationError("invalid_csv", f"{label}:duplicate_column")
            for name in cleaned_header:
                if len(name) > MAX_CELL_LENGTH:
                    raise ETLValidationError("invalid_csv", f"{label}:column_name_too_long")
            rows: list[list[str]] = []
            for line_number, row in enumerate(reader, start=2):
                if not row:
                    raise ETLValidationError("empty_row", f"{label}:line {line_number}")
                if len(row) != len(cleaned_header):
                    raise ETLValidationError("malformed_row", f"{label}:line {line_number}")
                if any(len(cell) > MAX_CELL_LENGTH for cell in row):
                    raise ETLValidationError("malformed_row", f"{label}:line {line_number}")
                rows.append(row)
    except ETLValidationError:
        raise
    except (OSError, UnicodeDecodeError, csv.Error):
        raise ETLValidationError("invalid_csv", f"{label}:unreadable") from None
    return cleaned_header, rows


def _column_index(header: list[str], required: tuple[str, ...], aliases: dict, label: str):
    lowered = {name.lower(): idx for idx, name in enumerate(header)}
    mapping: dict[str, int] = {}
    missing = []
    for canonical in required:
        choices = aliases.get(canonical, (canonical,))
        found = None
        for choice in choices:
            if choice.lower() in lowered:
                found = lowered[choice.lower()]
                break
        if found is None:
            missing.append(canonical)
        else:
            mapping[canonical] = found
    if missing:
        raise ETLValidationError("missing_column", f"{label}:{','.join(missing)}")
    return mapping


def _parse_int(value: str, code: str, label: str) -> int:
    text = value.strip()
    if text == "":
        raise ETLValidationError("null_value", label)
    if not INT_RE.match(text):
        raise ETLValidationError(code, label)
    return int(text)


def _parse_quantity(value: str, code: str, label: str) -> int:
    """Parse an integer quantity, also accepting integer-valued float strings."""
    text = value.strip()
    if text == "":
        raise ETLValidationError("null_value", label)
    if not QTY_RE.match(text):
        raise ETLValidationError(code, label)
    whole, _, fraction = text.partition(".")
    if fraction and fraction.strip("0"):
        raise ETLValidationError(code, label)
    return int(whole)


def _require_text(value: str, label: str) -> str:
    text = value.strip()
    if text == "":
        raise ETLValidationError("null_value", label)
    return text


def _parse_in_stock(value: str, label: str) -> str:
    text = value.strip()
    if text == "":
        raise ETLValidationError("null_value", label)
    lowered = text.lower()
    if lowered in ("true", "1"):
        return "true"
    if lowered in ("false", "0"):
        return "false"
    raise ETLValidationError("unknown_in_stock_value", label)


def _parse_fact(header: list[str], rows: list[list[str]]):
    label = "fact_weekly_sales"
    lowered = {name.lower(): idx for idx, name in enumerate(header)}

    def find(choices) -> int | None:
        for choice in choices:
            idx = lowered.get(choice.lower())
            if idx is not None:
                return idx
        return None

    store_col = find(("store_id",))
    product_col = find(("product_id",))
    sales_col = find(("sales_qty", "sales", "units_sold"))
    in_stock_col = find(("in_stock",))
    week_idx_col = find(("week_idx", "week_index", "week"))
    week_date_col = find(("week_date",))
    missing = []
    for name, col in (
        ("store_id", store_col),
        ("product_id", product_col),
        ("sales_qty", sales_col),
        ("in_stock", in_stock_col),
    ):
        if col is None:
            missing.append(name)
    if week_idx_col is None and week_date_col is None:
        missing.append("week_idx")
    if missing:
        raise ETLValidationError("missing_column", f"{label}:{','.join(missing)}")

    derived_week = week_idx_col is None
    week_lookup: dict[str, int] = {}
    if derived_week:
        week_dates = []
        for line_number, row in enumerate(rows, start=2):
            at = f"{label}:line {line_number}"
            text = _require_text(row[week_date_col], f"{at}:week_date")
            if not ISO_DATE_RE.match(text):
                raise ETLValidationError("invalid_week_date", f"{at}:week_date")
            try:
                date.fromisoformat(text)
            except ValueError:
                raise ETLValidationError("invalid_week_date", f"{at}:week_date") from None
            week_dates.append(text)
        unique_dates = sorted(set(week_dates))
        if len(unique_dates) > HISTORY_LAST_WEEK:
            raise ETLValidationError("invalid_week_idx", f"{label}:too_many_weeks")
        week_lookup = {
            week_date: WEEK_INDEX_BASE + offset for offset, week_date in enumerate(unique_dates)
        }
        week_date_map = {
            "derived": True,
            "source_column": header[week_date_col],
            "week_index_base": WEEK_INDEX_BASE,
            "rule": "sorted_unique_week_date_1_based",
            "weeks": week_lookup,
        }
    else:
        week_date_map = {
            "derived": False,
            "source_column": header[week_idx_col],
            "week_index_base": WEEK_INDEX_BASE,
            "weeks": {},
        }

    consumed_cols = {
        store_col,
        product_col,
        sales_col,
        in_stock_col,
        week_idx_col if week_idx_col is not None else week_date_col,
    }
    whitelisted = {name.lower() for name in EXTRA_COLUMN_WHITELIST[label]}
    retained_extras = []
    dropped_extras = []
    for pos, name in enumerate(header):
        if pos in consumed_cols:
            continue
        if name.lower() in whitelisted:
            retained_extras.append(name)
        else:
            dropped_extras.append(name)
    extra_positions = {name: pos for pos, name in enumerate(header)}
    column_mapping = {}
    if header[sales_col].lower() != "sales_qty":
        column_mapping["sales_qty"] = header[sales_col]
    if derived_week:
        column_mapping["week_idx"] = header[week_date_col]
    elif header[week_idx_col].lower() != "week_idx":
        column_mapping["week_idx"] = header[week_idx_col]

    parsed = []
    seen = set()
    for line_number, row in enumerate(rows, start=2):
        at = f"{label}:line {line_number}"
        store_id = _require_text(row[store_col], f"{at}:store_id")
        product_id = _require_text(row[product_col], f"{at}:product_id")
        if derived_week:
            week_text = _require_text(row[week_date_col], f"{at}:week_date")
            week_idx = week_lookup[week_text]
        else:
            week_idx = _parse_int(row[week_idx_col], "invalid_week_idx", f"{at}:week_idx")
        if not HISTORY_FIRST_WEEK <= week_idx <= HISTORY_LAST_WEEK:
            raise ETLValidationError("invalid_week_idx", f"{at}:week_idx")
        sales_qty = _parse_quantity(row[sales_col], "invalid_sales_qty", f"{at}:sales_qty")
        if sales_qty < 0:
            raise ETLValidationError("invalid_sales_qty", f"{at}:sales_qty")
        in_stock = _parse_in_stock(row[in_stock_col], f"{at}:in_stock")
        key = (store_id, product_id, week_idx)
        if key in seen:
            raise ETLValidationError("duplicate_key", f"{at}:fact_weekly_sales")
        seen.add(key)
        record = {
            "store_id": store_id,
            "product_id": product_id,
            "week_idx": week_idx,
            "sales_qty": sales_qty,
            "in_stock": in_stock,
        }
        for name in retained_extras:
            record[name] = row[extra_positions[name]]
        parsed.append(record)
    parsed.sort(key=lambda r: (r["store_id"], r["product_id"], r["week_idx"]))
    mapping_info = {
        "column_mapping": column_mapping,
        "retained_extra_columns": retained_extras,
        "dropped_extra_columns": dropped_extras,
    }
    return parsed, week_date_map, mapping_info


def _parse_dim(header: list[str], rows: list[list[str]], table: str, key_column: str):
    index = _column_index(header, (key_column,), {}, table)
    parsed = []
    seen = set()
    for line_number, row in enumerate(rows, start=2):
        at = f"{table}:line {line_number}"
        key = _require_text(row[index[key_column]], f"{at}:{key_column}")
        if key in seen:
            raise ETLValidationError("duplicate_key", at)
        seen.add(key)
        record = {name: row[pos] for pos, name in enumerate(header)}
        record[key_column] = key
        parsed.append(record)
    parsed.sort(key=lambda r: r[key_column])
    return parsed


def _parse_combo(header: list[str], rows: list[list[str]]):
    table = "dim_combo"
    index = _column_index(header, ("store_id", "product_id"), {}, table)
    parsed = []
    seen = set()
    for line_number, row in enumerate(rows, start=2):
        at = f"{table}:line {line_number}"
        store_id = _require_text(row[index["store_id"]], f"{at}:store_id")
        product_id = _require_text(row[index["product_id"]], f"{at}:product_id")
        key = (store_id, product_id)
        if key in seen:
            raise ETLValidationError("duplicate_key", at)
        seen.add(key)
        record = {name: row[pos] for pos, name in enumerate(header)}
        record["store_id"] = store_id
        record["product_id"] = product_id
        parsed.append(record)
    parsed.sort(key=lambda r: (r["store_id"], r["product_id"]))
    return parsed


def _parse_inventory(header: list[str], rows: list[list[str]]):
    table = "inventory_initial"
    lowered = {name.lower(): idx for idx, name in enumerate(header)}
    missing = [col for col in ("store_id", "product_id") if col not in lowered]
    index: dict[str, int] = {
        col: lowered[col] for col in ("store_id", "product_id") if col in lowered
    }
    on_hand_choices = ("on_hand_qty", "on_hand", "initial_on_hand", "end_inventory")
    on_hand_col = next((lowered[c] for c in on_hand_choices if c in lowered), None)
    transit_choices = ("in_transit_qty", "in_transit", "initial_in_transit")
    transit_col = next((lowered[c] for c in transit_choices if c in lowered), None)
    bucket_columns: list[tuple[str, int]] = []
    if transit_col is None:
        bucket_columns = [
            (name, pos)
            for pos, name in enumerate(header)
            if name.lower().startswith(("in_transit", "transit_"))
        ]
    if on_hand_col is None:
        missing.append("on_hand_qty")
    if transit_col is None and not bucket_columns:
        missing.append("in_transit_qty")
    if missing:
        raise ETLValidationError("missing_column", f"{table}:{','.join(missing)}")
    index["on_hand_qty"] = on_hand_col

    consumed_cols = {index["store_id"], index["product_id"], on_hand_col}
    if transit_col is not None:
        consumed_cols.add(transit_col)
    consumed_cols.update(pos for _, pos in bucket_columns)
    whitelisted = {name.lower() for name in EXTRA_COLUMN_WHITELIST[table]}
    retained_extras = []
    dropped_extras = []
    for pos, name in enumerate(header):
        if pos in consumed_cols:
            continue
        if name.lower() in whitelisted:
            retained_extras.append(name)
        else:
            dropped_extras.append(name)
    extra_positions = {name: pos for pos, name in enumerate(header)}
    bucket_names = [name for name, _ in bucket_columns]

    parsed = []
    seen = set()
    for line_number, row in enumerate(rows, start=2):
        at = f"{table}:line {line_number}"
        store_id = _require_text(row[index["store_id"]], f"{at}:store_id")
        product_id = _require_text(row[index["product_id"]], f"{at}:product_id")
        on_hand = _parse_quantity(
            row[index["on_hand_qty"]], "invalid_inventory_qty", f"{at}:on_hand"
        )
        if on_hand < 0:
            raise ETLValidationError("invalid_inventory_qty", f"{at}:on_hand")
        bucket_values: dict[str, int] = {}
        if transit_col is not None:
            in_transit = _parse_quantity(
                row[transit_col], "invalid_inventory_qty", f"{at}:in_transit"
            )
        else:
            for name, pos in bucket_columns:
                value = _parse_quantity(row[pos], "invalid_inventory_qty", f"{at}:in_transit")
                if value < 0:
                    raise ETLValidationError("invalid_inventory_qty", f"{at}:in_transit")
                bucket_values[name] = value
            in_transit = sum(bucket_values.values())
        if in_transit < 0:
            raise ETLValidationError("invalid_inventory_qty", f"{at}:in_transit")
        key = (store_id, product_id)
        if key in seen:
            raise ETLValidationError("duplicate_key", at)
        seen.add(key)
        record = {
            "store_id": store_id,
            "product_id": product_id,
            "on_hand_qty": on_hand,
            "in_transit_qty": in_transit,
        }
        record.update(bucket_values)
        for name in retained_extras:
            record[name] = row[extra_positions[name]]
        parsed.append(record)
    parsed.sort(key=lambda r: (r["store_id"], r["product_id"]))
    if bucket_names:
        transit_source = " + ".join(bucket_names)
    else:
        transit_source = header[transit_col]
    column_mapping = {
        "on_hand_qty": header[on_hand_col],
        "in_transit_qty": transit_source,
    }
    mapping_info = {
        "column_mapping": column_mapping,
        "transit_bucket_columns": bucket_names,
        "retained_extra_columns": retained_extras,
        "dropped_extra_columns": dropped_extras,
    }
    return parsed, mapping_info


def _validate_references(fact, combo, stores, products, inventory) -> None:
    store_ids = {row["store_id"] for row in stores}
    product_ids = {row["product_id"] for row in products}
    combos = {(row["store_id"], row["product_id"]) for row in combo}

    for row in combo:
        if row["store_id"] not in store_ids:
            raise ETLValidationError("missing_store_product", "dim_combo:store_id")
        if row["product_id"] not in product_ids:
            raise ETLValidationError("missing_store_product", "dim_combo:product_id")

    for row in fact:
        if row["store_id"] not in store_ids:
            raise ETLValidationError("missing_store_product", "fact_weekly_sales:store_id")
        if row["product_id"] not in product_ids:
            raise ETLValidationError("missing_store_product", "fact_weekly_sales:product_id")
        if (row["store_id"], row["product_id"]) not in combos:
            raise ETLValidationError("missing_store_product", "fact_weekly_sales:combo")

    inventory_combos = {(row["store_id"], row["product_id"]) for row in inventory}
    if inventory_combos != combos:
        missing = combos - inventory_combos
        extra = inventory_combos - combos
        if missing:
            raise ETLValidationError("missing_store_product", "inventory_initial:missing")
        if extra:
            raise ETLValidationError("missing_store_product", "inventory_initial:unknown")


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row[column] for column in columns])


def _quality_summary(fact, combo, stores, products, inventory) -> dict:
    rows = len(fact)
    zero_sales = sum(1 for row in fact if row["sales_qty"] == 0)
    out_of_stock = sum(1 for row in fact if row["in_stock"] == "false")
    weeks = sorted({row["week_idx"] for row in fact})

    def pct(count: int) -> float:
        return round(100.0 * count / rows, 4) if rows else 0.0

    return {
        "rows": rows,
        "stores": len(stores),
        "products": len(products),
        "store_products": len(combo),
        "weeks": len(weeks),
        "week_min": weeks[0] if weeks else None,
        "week_max": weeks[-1] if weeks else None,
        "zero_sales_rows": zero_sales,
        "zero_sales_pct": pct(zero_sales),
        "out_of_stock_rows": out_of_stock,
        "out_of_stock_pct": pct(out_of_stock),
        "duplicate_keys": 0,
        "null_values": 0,
        "initial_on_hand_total": sum(row["on_hand_qty"] for row in inventory),
        "initial_in_transit_total": sum(row["in_transit_qty"] for row in inventory),
    }


def _check_destination(source_dir: Path, destination: Path) -> None:
    if _has_forbidden_fragment(destination.parts):
        raise ETLValidationError("sealed_path_forbidden", "destination")
    resolved_source = Path(source_dir).resolve()
    resolved_destination = Path(destination).resolve()
    if resolved_destination == resolved_source:
        raise ETLValidationError("destination_overlaps_source", "same")
    try:
        resolved_destination.relative_to(resolved_source)
    except ValueError:
        pass
    else:
        raise ETLValidationError("destination_overlaps_source", "inside_source")
    try:
        resolved_source.relative_to(resolved_destination)
    except ValueError:
        pass
    else:
        raise ETLValidationError("destination_overlaps_source", "contains_source")


def _verify_existing_destination(destination: Path, output_hash: str) -> DatasetManifest | None:
    manifest_path = destination / "manifest.json"
    if not manifest_path.is_file() or _is_reparse_point(manifest_path):
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    try:
        existing = DatasetManifest.from_dict(payload)
    except ETLValidationError:
        return None
    if existing.output_hash != output_hash:
        return None
    for table in existing.tables.values():
        name = table.get("file")
        if name not in {spec["output"] for spec in TABLE_SPECS.values()}:
            return None
        target = destination / name
        if target.is_symlink() or _is_reparse_point(target) or not target.is_file():
            return None
        if sha256_file(target) != table.get("sha256"):
            return None
    return existing


def _emit_manifest_json(manifest: DatasetManifest) -> str:
    return json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def ingest_history(source_dir, expected_manifest, destination) -> DatasetManifest:
    """Ingest whitelisted VN2 history CSVs into an immutable, verified snapshot."""
    source_path = Path(source_dir)
    destination_path = Path(destination)
    _check_destination(source_path, destination_path)

    expected_hashes = _load_expected_hashes(expected_manifest)

    source_files: dict[str, dict] = {}
    resolved: dict[str, Path] = {}
    for table, spec in TABLE_SPECS.items():
        rel = spec["source"]
        path = _resolve_whitelisted(source_path, rel)
        actual_hash = sha256_file(path)
        expected_hash = expected_hashes[rel]
        if actual_hash.lower() != expected_hash.lower():
            raise ETLValidationError("hash_mismatch", rel)
        resolved[table] = path
        source_files[rel] = {"sha256": actual_hash, "table": table}

    def load(table: str):
        path = resolved[table]
        header, rows = _read_csv_rows(path, table)
        source_files[TABLE_SPECS[table]["source"]]["columns"] = header
        source_files[TABLE_SPECS[table]["source"]]["rows"] = len(rows)
        return header, rows, path

    fact_header, fact_rows, _ = load("fact_weekly_sales")
    combo_header, combo_rows, _ = load("dim_combo")
    store_header, store_rows, _ = load("dim_store")
    product_header, product_rows, _ = load("dim_product")
    inventory_header, inventory_rows, _ = load("inventory_initial")

    fact, week_date_map, fact_mapping = _parse_fact(fact_header, fact_rows)
    combo = _parse_combo(combo_header, combo_rows)
    stores = _parse_dim(store_header, store_rows, "dim_store", "store_id")
    products = _parse_dim(product_header, product_rows, "dim_product", "product_id")
    inventory, inventory_mapping = _parse_inventory(inventory_header, inventory_rows)
    _validate_references(fact, combo, stores, products, inventory)

    def dim_mapping(header: list[str], table: str) -> dict:
        canonical = {name.lower() for name in TABLE_SPECS[table]["columns"]}
        retained = [name for name in header if name.lower() not in canonical]
        return {"retained_extra_columns": retained, "dropped_extra_columns": []}

    mapping_info = {
        "fact_weekly_sales": fact_mapping,
        "dim_combo": dim_mapping(combo_header, "dim_combo"),
        "dim_store": dim_mapping(store_header, "dim_store"),
        "dim_product": dim_mapping(product_header, "dim_product"),
        "inventory_initial": inventory_mapping,
    }
    fact_columns = list(TABLE_SPECS["fact_weekly_sales"]["columns"]) + list(
        fact_mapping["retained_extra_columns"]
    )
    inventory_columns = (
        list(TABLE_SPECS["inventory_initial"]["columns"])
        + list(inventory_mapping["transit_bucket_columns"])
        + list(inventory_mapping["retained_extra_columns"])
    )
    output_rows: dict[str, tuple[list[str], list[dict]]] = {
        "fact_weekly_sales": (fact_columns, fact),
        "dim_combo": (combo_header, combo),
        "dim_store": (store_header, stores),
        "dim_product": (product_header, products),
        "inventory_initial": (inventory_columns, inventory),
    }

    parent = destination_path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise ETLValidationError("destination_unwritable", destination_path.name) from None
    for existing_ancestor in (destination_path, *destination_path.parents):
        if not os.path.lexists(existing_ancestor):
            continue
        if _is_reparse_point(existing_ancestor):
            raise ETLValidationError("symlink_or_junction_forbidden", "destination")
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{destination_path.name}.tmp-", dir=parent))
    try:
        tables: dict[str, dict] = {}
        for table, spec in TABLE_SPECS.items():
            columns, rows = output_rows[table]
            target = temp_dir / spec["output"]
            _write_csv(target, columns, rows)
            digest = sha256_file(target)
            # Verify the written artifact before publication.
            verify_header, verify_rows = _read_csv_rows(target, table)
            if verify_header != columns or len(verify_rows) != len(rows):
                raise ETLValidationError("output_verification_failed", table)
            if sha256_file(target) != digest:
                raise ETLValidationError("output_verification_failed", table)
            tables[table] = {
                "file": spec["output"],
                "granularity": spec["granularity"],
                "unique_key": list(spec["unique_key"]),
                "columns": list(columns),
                "rows": len(rows),
                "sha256": digest,
                "data_origin": spec["data_origin"],
                "schema_mapping": mapping_info[table],
            }

        combined = hashlib.sha256()
        for table in sorted(tables):
            combined.update(f"{table}:{tables[table]['sha256']}\n".encode())
        output_hash = combined.hexdigest()

        manifest = DatasetManifest(
            schema_version=SCHEMA_VERSION,
            rule_version=RULE_VERSION,
            data_origin=DATA_ORIGIN,
            week_index_base=WEEK_INDEX_BASE,
            time_splits=json.loads(json.dumps(TIME_SPLITS)),
            sealed=json.loads(json.dumps(SEALED_IDENTITY)),
            source_files=source_files,
            tables=tables,
            quality=_quality_summary(fact, combo, stores, products, inventory),
            output_hash=output_hash,
            week_date_map=week_date_map,
        )
        (temp_dir / "manifest.json").write_text(_emit_manifest_json(manifest), encoding="utf-8")

        if destination_path.exists():
            existing = _verify_existing_destination(destination_path, output_hash)
            if existing is None:
                raise ETLValidationError("destination_conflict", destination_path.name)
            shutil.rmtree(temp_dir, ignore_errors=True)
            return existing

        os.replace(temp_dir, destination_path)
        published = destination_path / "manifest.json"
        loaded = DatasetManifest.from_dict(json.loads(published.read_text(encoding="utf-8")))
        if loaded.output_hash != output_hash:
            raise ETLValidationError("output_verification_failed", "manifest")
        return loaded
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def load_manifest(path) -> DatasetManifest:
    target = Path(path)
    if not target.is_file():
        raise ETLValidationError("manifest_missing", target.name)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise ETLValidationError("invalid_manifest", target.name) from None
    return DatasetManifest.from_dict(payload)
