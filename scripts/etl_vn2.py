"""Explicit CLI entry point for the VN2 history ETL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from operations.vn2_etl import ETLValidationError, ingest_history  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest whitelisted VN2 history CSVs into a verified snapshot."
    )
    parser.add_argument("--source", required=True, type=Path, help="dataset package directory")
    parser.add_argument("--destination", required=True, type=Path, help="snapshot output directory")
    parser.add_argument(
        "--manifest", required=True, type=Path, help="expected source manifest JSON"
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = ingest_history(args.source, args.manifest, args.destination)
    except ETLValidationError as exc:
        print(
            json.dumps(
                {
                    "status": "FAILED",
                    "code": exc.code,
                    "detail": exc.detail,
                    "data_origin": "real:vn2",
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 1
    summary = {
        "status": "OK",
        "data_origin": manifest.data_origin,
        "rule_version": manifest.rule_version,
        "schema_version": manifest.schema_version,
        "week_index_base": manifest.week_index_base,
        "output_hash": manifest.output_hash,
        "time_splits": manifest.time_splits,
        "week_date_map": manifest.week_date_map,
        "tables": {
            name: {
                "rows": table["rows"],
                "sha256": table["sha256"],
                "granularity": table["granularity"],
                "unique_key": table["unique_key"],
                "data_origin": table["data_origin"],
            }
            for name, table in manifest.tables.items()
        },
        "quality": manifest.quality,
        "sealed": manifest.sealed,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
