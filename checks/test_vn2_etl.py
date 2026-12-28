import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import operations.vn2_etl as vn2_etl
from operations.vn2_etl import (
    DIM_COMBO_REL,
    DIM_PRODUCT_REL,
    DIM_STORE_REL,
    FACT_REL,
    INVENTORY_REL,
    PINNED_SOURCE_SHA256,
    SEALED_IDENTITY,
    TABLE_SPECS,
    TIME_SPLITS,
    ETLValidationError,
    _resolve_whitelisted,
    ingest_history,
)
from scripts.etl_vn2 import main as cli_main

ALL_RELS = (FACT_REL, DIM_COMBO_REL, DIM_STORE_REL, DIM_PRODUCT_REL, INVENTORY_REL)
DEFAULT_COMBOS = [("S1", "P1"), ("S1", "P2"), ("S2", "P1")]
DEFAULT_STORES = ["S1", "S2"]
DEFAULT_PRODUCTS = ["P1", "P2"]
DEFAULT_WEEKS = [1, 2, 3, 4]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _default_fact_rows():
    rows = []
    for combo_index, (store, product) in enumerate(DEFAULT_COMBOS):
        for week in DEFAULT_WEEKS:
            sales = combo_index + 1
            in_stock = "true"
            if (week == 2 and combo_index == 0) or (week == 4 and combo_index == 1):
                sales = 0
            if (week == 3 and combo_index == 2) or (week == 4 and combo_index == 0):
                in_stock = "false"
            rows.append([store, product, str(week), str(sales), in_stock])
    return rows


def _default_inventory_rows(combos):
    return [
        [store, product, str(10 * (index + 1)), str(index + 1)]
        for index, (store, product) in enumerate(combos)
    ]


def _refresh_manifest(root: Path) -> dict:
    files = []
    for rel in ALL_RELS:
        path = root / rel
        files.append(
            {
                "path": rel,
                "sha256": _sha256(path),
                "rows": max(0, len(path.read_text(encoding="utf-8").splitlines()) - 1),
            }
        )
    payload = {"files": files}
    (root / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _make_dataset(tmp_path: Path, *, source_name="dataset", **overrides):
    source = tmp_path / source_name
    fact = overrides.get("fact_rows", _default_fact_rows())
    combos = overrides.get("combos", DEFAULT_COMBOS)
    stores = overrides.get("stores", DEFAULT_STORES)
    products = overrides.get("products", DEFAULT_PRODUCTS)
    inventory = overrides.get(
        "inventory_rows",
        _default_inventory_rows(combos),
    )
    base = source / "01-vn2-derived"
    _write_csv(base / "distractor.csv", ["store_id", "product_id"], [["X", "Y"]])
    _write_csv(
        base / "dim_store.csv",
        ["store_id", "store_name"],
        [[store, f"Name-{store}"] for store in stores],
    )
    _write_csv(
        base / "dim_product.csv",
        ["product_id", "category"],
        [[product, f"Cat-{product}"] for product in products],
    )
    _write_csv(base / "dim_combo.csv", ["store_id", "product_id"], [[s, p] for s, p in combos])
    _write_csv(
        base / "fact_weekly_sales.csv",
        ["store_id", "product_id", "week_idx", "sales_qty", "in_stock"],
        list(reversed(fact)),
    )
    _write_csv(
        base / "inventory_initial.csv",
        ["store_id", "product_id", "on_hand_qty", "in_transit_qty"],
        inventory,
    )
    sealed = base / "sealed" / "eval_demand_long.csv"
    _write_csv(
        sealed,
        ["store_id", "product_id", "week_idx", "demand"],
        [["SEALED", "X", "1", "9"]],
    )
    expected = _refresh_manifest(source)
    return source, expected


def _try_link(link: Path, target: Path, *, is_dir: bool = False) -> bool:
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


def _expect_failure(tmp_path: Path, source: Path, expected, code: str):
    dest = tmp_path / "out"
    with pytest.raises(ETLValidationError) as exc:
        ingest_history(source, expected, dest)
    assert exc.value.code == code
    assert not dest.exists()
    assert list(tmp_path.glob(".out.tmp-*")) == []


def test_ingest_valid_dataset_is_deterministic_idempotent_and_sorted(tmp_path):
    source, expected = _make_dataset(tmp_path)
    before = {rel: _sha256(source / rel) for rel in ALL_RELS}
    destination = tmp_path / "out"

    manifest = ingest_history(source, expected, destination)

    assert manifest.data_origin == "real:vn2"
    assert manifest.week_index_base == 1
    assert manifest.time_splits == TIME_SPLITS
    assert manifest.time_splits["development"] == {"from_week": 1, "to_week": 109}
    assert manifest.time_splits["official_replay"]["readable"] is False
    assert manifest.sealed == SEALED_IDENTITY
    assert manifest.sealed["readable"] is False
    assert set(manifest.tables) == set(TABLE_SPECS)
    assert all(table["data_origin"] == "real:vn2" for table in manifest.tables.values())
    assert "sealed" not in manifest.tables

    quality = manifest.quality
    assert quality["rows"] == 12
    assert quality["stores"] == 2
    assert quality["products"] == 2
    assert quality["store_products"] == 3
    assert quality["weeks"] == 4
    assert quality["zero_sales_rows"] == 2
    assert quality["zero_sales_pct"] == 16.6667
    assert quality["out_of_stock_rows"] == 2
    assert quality["out_of_stock_pct"] == 16.6667
    assert quality["duplicate_keys"] == 0
    assert quality["null_values"] == 0
    assert quality["initial_on_hand_total"] == 60
    assert quality["initial_in_transit_total"] == 6

    with (destination / "fact_weekly_sales.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = [(row["store_id"], row["product_id"], int(row["week_idx"])) for row in rows]
    assert keys == sorted(keys)
    assert len(keys) == len(set(keys))
    assert {row["in_stock"] for row in rows} == {"true", "false"}

    payload = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert payload == manifest.to_dict()
    manifest_text = (destination / "manifest.json").read_text(encoding="utf-8")
    assert "S1" not in manifest_text
    assert "P1" not in manifest_text
    assert "SEALED" not in manifest_text

    assert {rel: _sha256(source / rel) for rel in ALL_RELS} == before

    second = tmp_path / "out2"
    manifest_second = ingest_history(source, expected, second)
    assert manifest_second.output_hash == manifest.output_hash
    assert (second / "manifest.json").read_text(encoding="utf-8") == (
        destination / "manifest.json"
    ).read_text(encoding="utf-8")

    manifest_again = ingest_history(source, expected, destination)
    assert manifest_again == manifest


def test_ingest_accepts_none_manifest_using_pinned_provenance_only(tmp_path):
    # With expected_manifest=None the ETL uses pinned document hashes; synthetic data must fail.
    source, _expected = _make_dataset(tmp_path)
    with pytest.raises(ETLValidationError) as exc:
        ingest_history(source, None, tmp_path / "out")
    assert exc.value.code == "hash_mismatch"


def test_ingest_rejects_duplicate_key(tmp_path):
    rows = _default_fact_rows()
    rows.append(list(rows[0]))
    source, expected = _make_dataset(tmp_path, fact_rows=rows)
    _expect_failure(tmp_path, source, expected, "duplicate_key")


def test_ingest_rejects_null_value(tmp_path):
    rows = _default_fact_rows()
    rows[0][3] = ""
    source, expected = _make_dataset(tmp_path, fact_rows=rows)
    _expect_failure(tmp_path, source, expected, "null_value")


def test_ingest_rejects_blank_store_id(tmp_path):
    rows = _default_fact_rows()
    rows[0][0] = "   "
    source, expected = _make_dataset(tmp_path, fact_rows=rows)
    _expect_failure(tmp_path, source, expected, "null_value")


def test_ingest_rejects_missing_store_product_combo(tmp_path):
    rows = _default_fact_rows()
    rows.append(["S2", "P2", "1", "1", "true"])
    source, expected = _make_dataset(tmp_path, fact_rows=rows)
    _expect_failure(tmp_path, source, expected, "missing_store_product")


def test_ingest_rejects_combo_with_unknown_store(tmp_path):
    combos = [*DEFAULT_COMBOS, ("S9", "P1")]
    source, expected = _make_dataset(tmp_path, combos=combos)
    _expect_failure(tmp_path, source, expected, "missing_store_product")


def test_ingest_rejects_combo_missing_inventory(tmp_path):
    combos = DEFAULT_COMBOS
    inventory = _default_inventory_rows(combos)[:-1]
    source, expected = _make_dataset(tmp_path, combos=combos, inventory_rows=inventory)
    _expect_failure(tmp_path, source, expected, "missing_store_product")


@pytest.mark.parametrize("bad_sales", ["-1", "abc", "1.5", ""])
def test_ingest_rejects_invalid_or_negative_sales(tmp_path, bad_sales):
    rows = _default_fact_rows()
    rows[0][3] = bad_sales
    source, expected = _make_dataset(tmp_path, fact_rows=rows)
    code = "null_value" if bad_sales == "" else "invalid_sales_qty"
    _expect_failure(tmp_path, source, expected, code)


def test_ingest_accepts_integer_valued_float_quantities(tmp_path):
    rows = _default_fact_rows()
    rows[0][3] = "3.0"
    rows[1][3] = "0.0"
    inventory = _default_inventory_rows(DEFAULT_COMBOS)
    inventory[0][2] = "10.0"
    inventory[0][3] = "1.0"
    source, expected = _make_dataset(tmp_path, fact_rows=rows, inventory_rows=inventory)
    destination = tmp_path / "out"
    manifest = ingest_history(source, expected, destination)

    assert manifest.quality["initial_on_hand_total"] == 60
    assert manifest.quality["initial_in_transit_total"] == 6
    with (destination / "fact_weekly_sales.csv").open(encoding="utf-8", newline="") as handle:
        fact_out = list(csv.DictReader(handle))
    sales = {
        (row["store_id"], row["product_id"], row["week_idx"]): row["sales_qty"] for row in fact_out
    }
    assert sales[("S1", "P1", "1")] == "3"
    assert sales[("S1", "P1", "2")] == "0"


@pytest.mark.parametrize("bad_week", ["0", "158", "-1", "1.5", ""])
def test_ingest_rejects_invalid_week(tmp_path, bad_week):
    rows = _default_fact_rows()
    rows[0][2] = bad_week
    source, expected = _make_dataset(tmp_path, fact_rows=rows)
    code = "null_value" if bad_week == "" else "invalid_week_idx"
    _expect_failure(tmp_path, source, expected, code)


def test_ingest_rejects_unknown_in_stock_enum(tmp_path):
    rows = _default_fact_rows()
    rows[0][4] = "maybe"
    source, expected = _make_dataset(tmp_path, fact_rows=rows)
    _expect_failure(tmp_path, source, expected, "unknown_in_stock_value")


@pytest.mark.parametrize("bad_qty", ["-5", "1.5", ""])
def test_ingest_rejects_invalid_inventory(tmp_path, bad_qty):
    combos = DEFAULT_COMBOS
    inventory = _default_inventory_rows(combos)
    inventory[0][2] = bad_qty
    source, expected = _make_dataset(tmp_path, combos=combos, inventory_rows=inventory)
    code = "null_value" if bad_qty == "" else "invalid_inventory_qty"
    _expect_failure(tmp_path, source, expected, code)


def test_ingest_rejects_wrong_source_hash(tmp_path):
    source, expected = _make_dataset(tmp_path)
    for entry in expected["files"]:
        if entry["path"] == FACT_REL:
            entry["sha256"] = "0" * 64
    _expect_failure(tmp_path, source, expected, "hash_mismatch")


def test_ingest_rejects_missing_expected_hash(tmp_path):
    source, expected = _make_dataset(tmp_path)
    expected["files"] = [entry for entry in expected["files"] if entry["path"] != FACT_REL]
    _expect_failure(tmp_path, source, expected, "missing_expected_hash")


def test_ingest_rejects_path_escape_and_sealed_whitelist(tmp_path):
    source, _expected = _make_dataset(tmp_path)
    cases = {
        "../sealed/eval_demand_long.csv": "path_escape_forbidden",
        "01-vn2-derived/sealed/eval_demand_long.csv": "sealed_path_forbidden",
        "01-vn2-derived/other.csv": "path_not_whitelisted",
        "01-vn2-derived/distractor.csv": "path_not_whitelisted",
        "C:/Windows/win.ini": "path_escape_forbidden",
        "01-vn2-derived\\fact_weekly_sales.csv": "path_escape_forbidden",
    }
    for rel, code in cases.items():
        with pytest.raises(ETLValidationError) as exc:
            _resolve_whitelisted(source, rel)
        assert exc.value.code == code


def test_ingest_rejects_symlink_or_junction_source(tmp_path, monkeypatch):
    source, expected = _make_dataset(tmp_path)
    fact = source / FACT_REL
    outside = tmp_path / "outside.csv"
    outside.write_bytes(fact.read_bytes())
    fact.unlink()
    created = _try_link(fact, outside)
    if not created:
        monkeypatch.setattr(
            vn2_etl, "_is_reparse_point", lambda path: Path(path).name == "fact_weekly_sales.csv"
        )
    _expect_failure(tmp_path, source, expected, "symlink_or_junction_forbidden")


def test_ingest_rejects_directory_junction_component(tmp_path, monkeypatch):
    source, expected = _make_dataset(tmp_path)
    monkeypatch.setattr(
        vn2_etl, "_is_reparse_point", lambda path: Path(path).name == "01-vn2-derived"
    )
    _expect_failure(tmp_path, source, expected, "symlink_or_junction_forbidden")


def test_ingest_rejects_destination_overlapping_source(tmp_path):
    source, expected = _make_dataset(tmp_path)
    with pytest.raises(ETLValidationError) as exc:
        ingest_history(source, expected, source)
    assert exc.value.code == "destination_overlaps_source"
    with pytest.raises(ETLValidationError) as exc:
        ingest_history(source, expected, source / "out")
    assert exc.value.code == "destination_overlaps_source"


def test_ingest_rejects_destination_conflict_without_overwrite(tmp_path):
    source, expected = _make_dataset(tmp_path)
    destination = tmp_path / "out"
    manifest = ingest_history(source, expected, destination)
    original_fact = (destination / "fact_weekly_sales.csv").read_bytes()

    rows = _default_fact_rows()
    rows[0][3] = "99"
    modified_source, modified_expected = _make_dataset(
        tmp_path, source_name="dataset2", fact_rows=rows
    )
    with pytest.raises(ETLValidationError) as exc:
        ingest_history(modified_source, modified_expected, destination)
    assert exc.value.code == "destination_conflict"
    assert (destination / "fact_weekly_sales.csv").read_bytes() == original_fact
    assert json.loads((destination / "manifest.json").read_text(encoding="utf-8")) == (
        manifest.to_dict()
    )


def test_sealed_and_distractor_files_are_never_read_or_emitted(tmp_path):
    source, expected = _make_dataset(tmp_path)
    destination = tmp_path / "out"
    manifest = ingest_history(source, expected, destination)
    outputs = {path.name for path in destination.iterdir()}
    assert outputs == {
        "fact_weekly_sales.csv",
        "dim_combo.csv",
        "dim_store.csv",
        "dim_product.csv",
        "inventory_initial.csv",
        "manifest.json",
    }
    combined = "".join(path.read_text(encoding="utf-8") for path in destination.iterdir())
    assert "SEALED" not in combined
    assert "distractor" not in combined
    assert manifest.sealed["ingested"] is False


def test_pinned_hashes_match_provenance_document():
    assert PINNED_SOURCE_SHA256 == {
        FACT_REL: "6480a66d92f2f7a4ac328e0b2ed654be78cefc4bdbe49e6e7c2f3c04bead741c",
        DIM_COMBO_REL: "d041a5a6fbb541c9a9b0f9884e0a08b0be498ea156ea4d27e3a6a5c80285af40",
        DIM_STORE_REL: "1600ecd84e281f59db204afdac7f096090257349ebcd3387e87dab4c7720f8e3",
        DIM_PRODUCT_REL: "622e25c448d37cdeb0f1f02811953efe5fe086e2ae9224e246237d3ed3dc8f35",
        INVENTORY_REL: "250a37ab6909f110e096b8eb3c959cea2c25c53be7879ec6a231489075a021ab",
    }
    assert SEALED_IDENTITY["path"] not in PINNED_SOURCE_SHA256
    assert SEALED_IDENTITY["readable"] is False


def test_ingest_real_schema_headers_derives_week_idx_and_transit_buckets(tmp_path):
    source = tmp_path / "real_schema"
    base = source / "01-vn2-derived"
    common = ["S1", "S1", "S2"]
    products = ["P1", "P2", "P1"]
    combos = list(zip(common, products, strict=True))
    combo_ids = ["C1", "C2", "C3"]
    _write_csv(
        base / "dim_combo.csv",
        ["combo_id", "store_id", "product_id", "data_origin"],
        [[cid, s, p, "real:vn2"] for cid, (s, p) in zip(combo_ids, combos, strict=True)],
    )
    _write_csv(
        base / "dim_store.csv",
        ["store_id", "store_format", "format", "data_origin"],
        [["S1", "Metro", "format-a", "real:vn2"], ["S2", "Local", "format-b", "real:vn2"]],
    )
    _write_csv(
        base / "dim_product.csv",
        [
            "product_id",
            "product_group",
            "division",
            "department",
            "department_group",
            "data_origin",
        ],
        [
            ["P1", "G1", "D1", "Dep1", "DG1", "real:vn2"],
            ["P2", "G2", "D1", "Dep2", "DG2", "real:vn2"],
        ],
    )
    week_dates = ["2021-04-19", "2021-04-12", "2021-04-05"]
    fact_rows = []
    for combo_index, (store, product) in enumerate(combos):
        for date_index, week_date in enumerate(week_dates):
            fact_rows.append(
                [
                    combo_ids[combo_index],
                    store,
                    product,
                    week_date,
                    str(combo_index + date_index),
                    "True" if date_index != 2 else "False",
                    "real:vn2",
                ]
            )
    _write_csv(
        base / "fact_weekly_sales.csv",
        [
            "combo_id",
            "store_id",
            "product_id",
            "week_date",
            "units_sold",
            "in_stock",
            "data_origin",
        ],
        fact_rows,
    )
    _write_csv(
        base / "inventory_initial.csv",
        [
            "combo_id",
            "store_id",
            "product_id",
            "end_inventory",
            "in_transit_w1",
            "in_transit_w2",
            "data_origin",
        ],
        [
            [cid, s, p, str(10 * (idx + 1)), str(idx + 1), str(idx + 2), "real:vn2"]
            for idx, (cid, (s, p)) in enumerate(zip(combo_ids, combos, strict=True))
        ],
    )
    expected = _refresh_manifest(source)

    destination = tmp_path / "out"
    manifest = ingest_history(source, expected, destination)

    assert manifest.week_date_map["derived"] is True
    assert manifest.week_date_map["week_index_base"] == 1
    assert manifest.week_date_map["weeks"] == {
        "2021-04-05": 1,
        "2021-04-12": 2,
        "2021-04-19": 3,
    }
    assert manifest.quality["rows"] == 9
    assert manifest.quality["weeks"] == 3
    assert manifest.quality["initial_on_hand_total"] == 60
    assert manifest.quality["initial_in_transit_total"] == 15
    fact_mapping = manifest.tables["fact_weekly_sales"]["schema_mapping"]
    assert fact_mapping["column_mapping"] == {
        "sales_qty": "units_sold",
        "week_idx": "week_date",
    }
    assert fact_mapping["retained_extra_columns"] == ["combo_id", "data_origin"]
    inv_mapping = manifest.tables["inventory_initial"]["schema_mapping"]
    assert inv_mapping["column_mapping"] == {
        "on_hand_qty": "end_inventory",
        "in_transit_qty": "in_transit_w1 + in_transit_w2",
    }
    assert inv_mapping["transit_bucket_columns"] == ["in_transit_w1", "in_transit_w2"]
    assert inv_mapping["retained_extra_columns"] == ["combo_id", "data_origin"]

    with (destination / "fact_weekly_sales.csv").open(encoding="utf-8", newline="") as handle:
        fact_out = list(csv.DictReader(handle))
    assert len(fact_out) == len(fact_rows)
    assert {"combo_id", "data_origin"} <= set(fact_out[0])
    by_key = {(row["store_id"], row["product_id"], row["week_idx"]): row for row in fact_out}
    assert by_key[("S1", "P1", "1")]["sales_qty"] == "2"
    assert by_key[("S1", "P1", "1")]["in_stock"] == "false"
    assert by_key[("S1", "P1", "3")]["sales_qty"] == "0"
    with (destination / "inventory_initial.csv").open(encoding="utf-8", newline="") as handle:
        inventory_out = list(csv.DictReader(handle))
    inv_header = set(inventory_out[0])
    assert {"in_transit_w1", "in_transit_w2", "combo_id", "data_origin"} <= inv_header
    assert sorted(int(row["in_transit_qty"]) for row in inventory_out) == [3, 5, 7]


def test_unknown_extra_columns_are_dropped_and_recorded(tmp_path):
    source = tmp_path / "extras"
    base = source / "01-vn2-derived"
    _write_csv(base / "dim_combo.csv", ["store_id", "product_id"], [["S1", "P1"]])
    _write_csv(base / "dim_store.csv", ["store_id"], [["S1"]])
    _write_csv(base / "dim_product.csv", ["product_id"], [["P1"]])
    _write_csv(
        base / "fact_weekly_sales.csv",
        ["store_id", "product_id", "week_date", "units_sold", "in_stock", "mystery_col"],
        [["S1", "P1", "2021-04-12", "5", "true", "x"]],
    )
    _write_csv(
        base / "inventory_initial.csv",
        ["store_id", "product_id", "end_inventory", "in_transit_w1", "mystery_inv"],
        [["S1", "P1", "4", "2", "y"]],
    )
    expected = _refresh_manifest(source)
    manifest = ingest_history(source, expected, tmp_path / "out")
    fact_mapping = manifest.tables["fact_weekly_sales"]["schema_mapping"]
    assert fact_mapping["dropped_extra_columns"] == ["mystery_col"]
    inv_mapping = manifest.tables["inventory_initial"]["schema_mapping"]
    assert inv_mapping["dropped_extra_columns"] == ["mystery_inv"]
    assert inv_mapping["transit_bucket_columns"] == ["in_transit_w1"]
    assert manifest.quality["initial_in_transit_total"] == 2


def test_script_runs_directly_without_module_mode(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "etl_vn2.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--source" in completed.stdout


def test_cli_prints_quality_summary(tmp_path, capsys):
    source, _expected = _make_dataset(tmp_path)
    destination = tmp_path / "out"
    exit_code = cli_main(
        [
            "--source",
            str(source),
            "--destination",
            str(destination),
            "--manifest",
            str(source / "manifest.json"),
        ]
    )
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "OK"
    assert summary["quality"]["rows"] == 12
    assert "S1" not in json.dumps(summary["quality"])
    assert (
        summary["output_hash"]
        == json.loads((destination / "manifest.json").read_text(encoding="utf-8"))["output_hash"]
    )
    assert "SEALED" not in json.dumps(summary)

    source_fail, _ = _make_dataset(tmp_path, source_name="bad")
    (source_fail / "manifest.json").write_text("{not json", encoding="utf-8")
    exit_code = cli_main(
        [
            "--source",
            str(source_fail),
            "--destination",
            str(tmp_path / "out_fail"),
            "--manifest",
            str(source_fail / "manifest.json"),
        ]
    )
    assert exit_code == 1
    failure = json.loads(capsys.readouterr().out)
    assert failure["status"] == "FAILED"
    assert not (tmp_path / "out_fail").exists()
