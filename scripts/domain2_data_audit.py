"""P7A read-only data audit for second business domain selection.

Inventories the external dataset package directory, the rebuilt VN2 snapshot
and the VN2 entity fields, then writes ``docs/domain2-data-audit.json``.

Boundaries enforced by this script:
- Sealed / held-out / official-replay paths (any directory or file name that
  contains ``sealed`` or the Chinese markers below) are recorded by name only;
  their content is never opened. Their subdirectories are not traversed.
- CSV files are scanned for header, row count and a bounded missing-rate /
  time-range sample only; row values are never written to the output.
- JSONL / Markdown files are only line-counted; evaluation question/answer
  content is never parsed or emitted.
- The repo ``evaluation/`` directory is never read.
- Nothing is downloaded, modified or written outside the ``--out`` file.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[2] / "决策所需数据集"
DEFAULT_VN2_REBUILT_DIR = REPO_ROOT / "data" / "vn2-rebuilt"
DEFAULT_VN2_DATA_DIR = REPO_ROOT / "data" / "vn2"
DEFAULT_OUT = REPO_ROOT / "docs" / "domain2-data-audit.json"
DEFAULT_SAMPLE_ROWS = 200

AUDIT_VERSION = "domain2-data-audit-v1"
SEALED_TOKENS = ("sealed", "封存", "持出", "官方回放", "official_replay", "official-replay")
# Directories whose files are evaluation question/answer material or training
# text. Only line counts are collected; content is never sampled.
NO_SAMPLE_TOKENS = ("03-rag-eval", "04-finetune", "05-agent-eval", "evaluation")
BINARY_EXTENSIONS = frozenset(
    {
        ".zip",
        ".gz",
        ".tar",
        ".7z",
        ".png",
        ".jpg",
        ".jpeg",
        ".pdf",
        ".docx",
        ".parquet",
        ".db",
        ".sqlite",
        ".pt",
        ".bin",
        ".safetensors",
    }
)
TIME_COLUMN_NAMES = frozenset(
    {
        "week_date",
        "week_idx",
        "week",
        "date",
        "order_date",
        "promised_date",
        "actual_date",
        "delivery_date",
        "valid_from",
        "valid_to",
        "created_at",
        "updated_at",
        "timestamp",
        "event_time",
        "month",
        "year",
    }
)

FIELD_LEXICON: dict[str, dict[str, Any]] = {
    "supplier": {
        "pattern": r"(^|_)(supplier|vendor|manufacturer|provider)(_|$)|供应商|厂商|供货",
        "description": "供应商主数据标识或名称",
    },
    "price": {
        "pattern": r"(^|_)(unit_)?(price|cost|quote|amount|currency)(_|$)|价格|单价|报价|币种|金额",
        "description": "价格/报价/金额/币种字段",
    },
    "lead_time": {
        "pattern": (
            r"(^|_)(lead_time|leadtime|lead_days|lead_time_days|delivery_days|delivery_time"
            r"|promised_days|promise_days)(_|$)|交期|提前期|交付周期|承诺交期"
        ),
        "description": "交期/承诺交付时长字段",
    },
    "fulfillment": {
        "pattern": (
            r"(^|_)(fulfil+ment|fulfil+ment_status|delivered(_qty|_at|_date)?|on_time"
            r"|shipment_status|shipped(_at|_date)?|received_at)(_|$)|履约|发货|签收|妥投|到货"
        ),
        "description": "履约/交付实绩字段",
    },
    "order": {
        "pattern": (
            r"(^|_)(order_id|order_qty|order_date|order_status|purchase_order"
            r"|purchase_order_id|po_id|po_number)(_|$)|订单|采购单"
        ),
        "description": "订单/采购订单字段",
    },
    "logistics": {
        "pattern": (
            r"(^|_)(logistics|carrier|tracking(_number|_id)?|shipment|transport|freight"
            r"|warehouse)(_|$)|物流|承运|运单|运输"
        ),
        "description": "物流/承运/运单/仓储字段",
    },
}

ANCHOR_FIELD_NAMES = frozenset(
    {
        "store_id",
        "product_id",
        "combo_id",
        "week_idx",
        "week_date",
        "sales_qty",
        "units_sold",
        "in_stock",
        "store_format",
        "format",
        "product_group",
        "division",
        "department",
        "department_group",
        "on_hand_qty",
        "end_inventory",
        "in_transit_qty",
        "in_transit_w1",
        "in_transit_w2",
        "data_origin",
    }
)


def _is_sealed_name(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in SEALED_TOKENS)


def _is_in_no_sample_tree(rel_parts: tuple[str, ...]) -> bool:
    return any(any(token in part.lower() for token in NO_SAMPLE_TOKENS) for part in rel_parts)


def _is_reparse_point(path: Path) -> bool:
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
    return bool(attributes & 0x400)


def _count_lines(path: Path) -> int:
    lines = 0
    last_byte = b""
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            lines += chunk.count(b"\n")
            last_byte = chunk[-1:]
    if last_byte and last_byte != b"\n":
        lines += 1
    return lines


def _scan_csv(path: Path, sample_rows: int) -> dict[str, Any]:
    missing: list[int] = []
    header: list[str] = []
    sampled = 0
    rows = 0
    time_cols: dict[int, str] = {}
    time_min: dict[str, str] = {}
    time_max: dict[str, str] = {}
    origin_values: set[str] = set()
    origin_index: int | None = None
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        missing = [0] * len(header)
        for index, column in enumerate(header):
            if column.strip().lower() in TIME_COLUMN_NAMES:
                time_cols[index] = column
            if column.strip().lower() == "data_origin":
                origin_index = index
        for row in reader:
            rows += 1
            if sampled < sample_rows:
                sampled += 1
                for index in range(len(header)):
                    value = row[index] if index < len(row) else ""
                    if value is None or not str(value).strip():
                        missing[index] += 1
                for index, column in time_cols.items():
                    value = str(row[index]).strip() if index < len(row) else ""
                    if not value:
                        continue
                    if column not in time_min or value < time_min[column]:
                        time_min[column] = value
                    if column not in time_max or value > time_max[column]:
                        time_max[column] = value
                if origin_index is not None and origin_index < len(row):
                    origin_values.add(str(row[origin_index]).strip())
    missing_rate = {
        column: (round(missing[index] / sampled, 4) if sampled else None)
        for index, column in enumerate(header)
    }
    return {
        "columns": header,
        "column_count": len(header),
        "rows": rows,
        "missing_rate_sample": missing_rate,
        "missing_rate_sample_rows": sampled,
        "time_range_sampled": {
            column: {
                "min": time_min.get(column),
                "max": time_max.get(column),
                "basis": "sample",
            }
            for column in time_cols.values()
            if column in time_min
        },
        "data_origin_values_sample": sorted(origin_values) if origin_index is not None else None,
    }


def _inventory_tree(root: Path, sample_rows: int) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "root": str(root),
        "access_status": "ok",
        "error": None,
        "subdirectories": [],
        "files": [],
        "skipped_entries": [],
        "sealed_entries": [],
    }
    try:
        if not root.exists():
            summary["access_status"] = "not_found"
            return summary
        if not root.is_dir():
            summary["access_status"] = "not_a_directory"
            return summary
        # Trigger a real listing up front so access errors surface as status.
        os.scandir(root).close()
    except OSError as exc:
        summary["access_status"] = "blocked"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        return summary

    def walk(directory: Path, rel_parts: tuple[str, ...]) -> None:
        try:
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda item: item.name)
        except OSError as exc:
            summary["skipped_entries"].append(
                {
                    "path": "/".join(rel_parts) or ".",
                    "kind": "directory",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            return
        for entry in entries:
            entry_path = Path(entry.path)
            rel = "/".join(rel_parts + (entry.name,))
            if _is_sealed_name(entry.name):
                kind = "directory" if entry.is_dir(follow_symlinks=False) else "file"
                sealed_record: dict[str, Any] = {
                    "path": rel,
                    "kind": kind,
                    "sealed": True,
                    "content_read": False,
                }
                if kind == "file":
                    try:
                        sealed_record["size_bytes"] = entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        sealed_record["size_bytes"] = None
                else:
                    sealed_record["note"] = "directory entry recorded by name only; not traversed"
                summary["sealed_entries"].append(sealed_record)
                if kind == "directory":
                    summary["subdirectories"].append(
                        {
                            "path": rel,
                            "sealed": True,
                            "content_read": False,
                            "file_count": None,
                        }
                    )
                continue
            if _is_reparse_point(entry_path):
                summary["skipped_entries"].append(
                    {"path": rel, "kind": "reparse_point", "reason": "symlink_or_junction"}
                )
                continue
            if entry.is_dir(follow_symlinks=False):
                summary["subdirectories"].append(
                    {"path": rel, "sealed": False, "content_read": True, "file_count": None}
                )
                walk(entry_path, rel_parts + (entry.name,))
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            file_info: dict[str, Any] = {
                "path": rel,
                "name": entry.name,
                "extension": entry_path.suffix.lower(),
                "size_bytes": None,
                "lines": None,
                "content_sampled": False,
                "error": None,
            }
            try:
                file_info["size_bytes"] = entry.stat(follow_symlinks=False).st_size
            except OSError as exc:
                file_info["error"] = f"{type(exc).__name__}: {exc}"
                summary["files"].append(file_info)
                continue
            extension = file_info["extension"]
            in_no_sample_tree = _is_in_no_sample_tree(rel_parts)
            try:
                if extension in BINARY_EXTENSIONS:
                    pass
                elif extension == ".csv":
                    file_info["lines"] = _count_lines(entry_path)
                    if in_no_sample_tree:
                        file_info["note"] = "csv in evaluation/training tree: line count only"
                    else:
                        file_info.update(_scan_csv(entry_path, sample_rows))
                        file_info["content_sampled"] = True
                else:
                    file_info["lines"] = _count_lines(entry_path)
            except OSError as exc:
                file_info["error"] = f"{type(exc).__name__}: {exc}"
            summary["files"].append(file_info)

    walk(root, ())
    for sub in summary["subdirectories"]:
        prefix = sub["path"] + "/"
        sub["file_count"] = sum(1 for item in summary["files"] if item["path"].startswith(prefix))
    return summary


def _load_vn2_manifest(vn2_data_dir: Path) -> dict[str, Any]:
    manifest_path = vn2_data_dir / "manifest.json"
    try:
        if manifest_path.is_file():
            return {
                "source": str(manifest_path),
                "access_status": "ok",
                "manifest": json.loads(manifest_path.read_text(encoding="utf-8")),
            }
    except OSError as exc:
        direct_error = f"{type(exc).__name__}: {exc}"
    else:
        direct_error = None
    try:
        completed = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", "HEAD:data/vn2/manifest.json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            return {
                "source": "git:HEAD:data/vn2/manifest.json",
                "access_status": "ok_via_git_head",
                "manifest": json.loads(completed.stdout),
            }
        git_error = completed.stderr.strip() or f"git exit {completed.returncode}"
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        git_error = f"{type(exc).__name__}: {exc}"
    return {
        "source": str(manifest_path),
        "access_status": "blocked",
        "error": direct_error or git_error,
        "manifest": None,
    }


def _vn2_entities(manifest: dict[str, Any] | None) -> dict[str, Any]:
    if not manifest:
        return {"access_status": "unavailable", "entities": []}
    tables = manifest.get("tables", {})
    entities = []
    for name in sorted(tables):
        table = tables[name]
        entities.append(
            {
                "entity": name,
                "table": table.get("table"),
                "file": table.get("file"),
                "columns": table.get("columns", []),
                "rows": table.get("rows"),
                "granularity": table.get("granularity"),
                "unique_key": table.get("unique_key", []),
                "data_origin": table.get("data_origin"),
                "sha256": table.get("sha256"),
                "schema_mapping": table.get("schema_mapping", {}),
            }
        )
    week_map = manifest.get("week_date_map", {}).get("weeks", {})
    ordered_weeks = sorted(week_map.items(), key=lambda item: item[1])
    return {
        "access_status": "ok",
        "schema_version": manifest.get("schema_version"),
        "rule_version": manifest.get("rule_version"),
        "data_origin": manifest.get("data_origin"),
        "time_range": {
            "week_min": ordered_weeks[0][1] if ordered_weeks else None,
            "week_max": ordered_weeks[-1][1] if ordered_weeks else None,
            "date_min": ordered_weeks[0][0] if ordered_weeks else None,
            "date_max": ordered_weeks[-1][0] if ordered_weeks else None,
            "weeks": len(week_map),
        },
        "time_splits": manifest.get("time_splits", {}),
        "quality": manifest.get("quality", {}),
        "sealed": manifest.get("sealed", {}),
        "entities": entities,
    }


def _collect_fields(
    source_id: str, inventory: dict[str, Any], dataset_manifest: dict[str, Any] | None
) -> list[dict[str, Any]]:
    fields: list[dict[str, Any]] = []
    for file_info in inventory.get("files", []):
        if not file_info.get("columns"):
            continue
        for column in file_info["columns"]:
            fields.append(
                {
                    "source_id": source_id,
                    "scope": file_info["path"],
                    "field": column,
                    "kind": "table_column",
                }
            )
    if dataset_manifest:
        for path, entry in sorted(dataset_manifest.get("source_files", {}).items()):
            for column in entry.get("columns", []):
                fields.append(
                    {
                        "source_id": f"{source_id}:manifest",
                        "scope": path,
                        "field": column,
                        "kind": "manifest_declared_table_column",
                    }
                )
    return fields


def _field_judgments(fields: list[dict[str, Any]]) -> dict[str, Any]:
    judgments: dict[str, Any] = {}
    for category, spec in FIELD_LEXICON.items():
        pattern = re.compile(spec["pattern"], re.IGNORECASE)
        evidence = [
            {
                "source_id": item["source_id"],
                "scope": item["scope"],
                "field": item["field"],
            }
            for item in fields
            if pattern.search(item["field"])
        ]
        judgments[category] = {
            "description": spec["description"],
            "present": bool(evidence),
            "evidence_count": len(evidence),
            "evidence": evidence,
        }
    return judgments


def _domain_support_matrix(
    judgments: dict[str, Any], fields: list[dict[str, Any]]
) -> dict[str, Any]:
    field_names = {item["field"] for item in fields}
    real_anchor = {
        "weekly_sales": "sales_qty" in field_names and "in_stock" in field_names,
        "store_product_dimensions": {"store_id", "product_id", "week_idx"} <= field_names,
        "inventory_initial": "on_hand_qty" in field_names,
    }
    procurement_keys = ("supplier", "price", "lead_time", "fulfillment")
    fulfillment_keys = ("order", "fulfillment", "logistics")
    procurement_support = {key: judgments[key]["present"] for key in procurement_keys}
    fulfillment_support = {key: judgments[key]["present"] for key in fulfillment_keys}
    joined_fields = " ".join(sorted(field_names))
    return {
        "supplier_selection_procurement": {
            "required": list(procurement_keys),
            "real_vn2_support": procurement_support,
            "supports_real_only": all(procurement_support.values()),
            "synthetic_needed_for_missing_core": [
                key for key in procurement_keys if not judgments[key]["present"]
            ],
            "demand_anchor_real": real_anchor["weekly_sales"],
        },
        "order_fulfillment_logistics": {
            "required": list(fulfillment_keys),
            "real_vn2_support": fulfillment_support,
            "supports_real_only": all(fulfillment_support.values()),
            "synthetic_needed_for_missing_core": [
                key for key in fulfillment_keys if not judgments[key]["present"]
            ],
            "demand_anchor_real": real_anchor["weekly_sales"],
        },
        "product_sales_anomaly": {
            "required": ["sales_qty", "in_stock", "dimensions"],
            "real_vn2_support": real_anchor,
            "supports_real_only": all(real_anchor.values()),
            "synthetic_needed_for_missing_core": [],
        },
        "customer_churn_marketing": {
            "required": ["customer_id", "transaction_history"],
            "real_vn2_support": {
                "customer_id": bool(
                    re.search(r"(^|_)(customer|client|member)(_|$)", joined_fields, re.I)
                ),
                # VN2 fact_weekly_sales is store x product x week aggregates only;
                # it carries no customer-level transaction rows.
                "transaction_history": "customer_id" in field_names and "sales_qty" in field_names,
            },
            "supports_real_only": False,
            "synthetic_needed_for_missing_core": ["customer_id", "transaction_history"],
        },
        "generic_data_qa": {
            "required": ["structured_tables", "schema_metadata"],
            "real_vn2_support": real_anchor,
            "supports_real_only": all(real_anchor.values()),
            "synthetic_needed_for_missing_core": [],
        },
    }


def _read_json_manifest(root: Path) -> dict[str, Any] | None:
    """Only read the package manifest.json (metadata), never sealed material."""
    manifest_path = root / "manifest.json"
    try:
        if not manifest_path.is_file():
            return None
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _missing_rate_summary(inventory: dict[str, Any]) -> dict[str, Any]:
    files_with_rates = [
        item for item in inventory.get("files", []) if item.get("missing_rate_sample")
    ]
    columns_with_missing: list[dict[str, Any]] = []
    max_rate = 0.0
    for item in files_with_rates:
        for column, rate in item["missing_rate_sample"].items():
            if rate is None:
                continue
            if rate > max_rate:
                max_rate = rate
            if rate > 0:
                columns_with_missing.append(
                    {"path": item["path"], "column": column, "missing_rate": rate}
                )
    return {
        "csv_files_with_sample": len(files_with_rates),
        "rows_sampled_total": sum(
            item.get("missing_rate_sample_rows", 0) for item in files_with_rates
        ),
        "max_missing_rate": max_rate if files_with_rates else None,
        "columns_with_missing": columns_with_missing,
    }


def build_audit(
    dataset_dir: Path,
    vn2_rebuilt_dir: Path,
    vn2_data_dir: Path,
    sample_rows: int,
) -> dict[str, Any]:
    dataset_inventory = _inventory_tree(dataset_dir, sample_rows)
    dataset_manifest = _read_json_manifest(dataset_dir)
    vn2_rebuilt_inventory = _inventory_tree(vn2_rebuilt_dir, sample_rows)
    vn2_manifest_result = _load_vn2_manifest(vn2_data_dir)
    vn2_manifest = vn2_manifest_result.pop("manifest", None)
    vn2_entities = _vn2_entities(vn2_manifest)

    fields = _collect_fields("dataset_package", dataset_inventory, dataset_manifest)
    fields += _collect_fields("vn2_rebuilt", vn2_rebuilt_inventory, None)
    for entity in vn2_entities.get("entities", []):
        for column in entity["columns"]:
            fields.append(
                {
                    "source_id": "vn2_manifest",
                    "scope": f"{entity['entity']} ({entity['file']})",
                    "field": column,
                    "kind": "vn2_table_column",
                }
            )
    judgments = _field_judgments(fields)
    anchor_evidence = sorted(
        {item["field"] for item in fields if item["field"].lower() in ANCHOR_FIELD_NAMES}
    )
    return {
        "audit_version": AUDIT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "generated_by": "scripts/domain2_data_audit.py",
        "boundaries": {
            "sealed_content_read": False,
            "evaluation_directory_read": False,
            "downloaded": False,
            "written_paths": ["docs/domain2-data-audit.json"],
            "csv_policy": "header + row count + bounded sample for missing rate/time range only",
            "content_policy": "row values and question/answer text are never written to output",
        },
        "inputs": {
            "dataset_dir": str(dataset_dir),
            "vn2_rebuilt_dir": str(vn2_rebuilt_dir),
            "vn2_data_dir": str(vn2_data_dir),
            "sample_rows": sample_rows,
        },
        "sources": {
            "dataset_package": {
                "access_status": dataset_inventory["access_status"],
                "error": dataset_inventory["error"],
                "root": dataset_inventory["root"],
                "manifest_access_status": "ok" if dataset_manifest is not None else "unavailable",
                "subdirectories": dataset_inventory["subdirectories"],
                "files": dataset_inventory["files"],
                "sealed_entries": dataset_inventory["sealed_entries"],
                "skipped_entries": dataset_inventory["skipped_entries"],
                "missing_rate_summary": _missing_rate_summary(dataset_inventory),
            },
            "vn2_rebuilt": {
                "access_status": vn2_rebuilt_inventory["access_status"],
                "error": vn2_rebuilt_inventory["error"],
                "root": vn2_rebuilt_inventory["root"],
                "subdirectories": vn2_rebuilt_inventory["subdirectories"],
                "files": vn2_rebuilt_inventory["files"],
                "sealed_entries": vn2_rebuilt_inventory["sealed_entries"],
                "skipped_entries": vn2_rebuilt_inventory["skipped_entries"],
                "missing_rate_summary": _missing_rate_summary(vn2_rebuilt_inventory),
            },
            "vn2_manifest": {
                **vn2_manifest_result,
                "table_columns": {
                    entity["entity"]: entity["columns"]
                    for entity in vn2_entities.get("entities", [])
                },
                "source_file_columns": {
                    path: entry.get("columns", [])
                    for path, entry in sorted((vn2_manifest or {}).get("source_files", {}).items())
                },
                "sealed_marker_only": (vn2_manifest or {}).get("sealed"),
            },
        },
        "vn2_entities": vn2_entities,
        "anchor_fields_present": anchor_evidence,
        "field_presence_judgments": judgments,
        "domain_support_matrix": _domain_support_matrix(judgments, fields),
        "field_inventory_count": len(fields),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="P7A read-only data audit for domain 2 selection")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--vn2-rebuilt", type=Path, default=DEFAULT_VN2_REBUILT_DIR)
    parser.add_argument("--vn2-data-dir", type=Path, default=DEFAULT_VN2_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sample-rows", type=int, default=DEFAULT_SAMPLE_ROWS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sample_rows = max(0, args.sample_rows)
    audit = build_audit(
        dataset_dir=args.dataset,
        vn2_rebuilt_dir=args.vn2_rebuilt,
        vn2_data_dir=args.vn2_data_dir,
        sample_rows=sample_rows,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = {
        "out": str(out_path),
        "dataset_access": audit["sources"]["dataset_package"]["access_status"],
        "vn2_rebuilt_access": audit["sources"]["vn2_rebuilt"]["access_status"],
        "vn2_manifest_access": audit["sources"]["vn2_manifest"]["access_status"],
        "field_inventory_count": audit["field_inventory_count"],
        "field_presence": {
            key: value["present"] for key, value in audit["field_presence_judgments"].items()
        },
        "vn2_time_range": audit["vn2_entities"].get("time_range"),
        "sealed_entries_recorded": len(audit["sources"]["dataset_package"]["sealed_entries"]),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
