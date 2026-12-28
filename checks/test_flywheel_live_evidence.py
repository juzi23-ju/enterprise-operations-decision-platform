"""Audit real model pilot's byte-hashed records, budget and paired contrasts."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from scripts.eval_flywheel_live_bounded import paired

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments/flywheel-live-20261228"


def test_live_case_archive_reconciles_and_remains_unpromoted():
    expected = json.loads((ROOT / "sha256.json").read_text(encoding="utf8"))
    for name, digest in expected.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    frozen = json.loads((ROOT / "freeze.json").read_text(encoding="utf8"))
    run_frozen = json.loads((ROOT / "run-freeze.json").read_text(encoding="utf8"))
    assert frozen == run_frozen
    records = [
        json.loads(row) for row in (ROOT / "records.jsonl").read_text(encoding="utf8").splitlines()
    ]
    ledger = [
        json.loads(row) for row in (ROOT / "ledger.jsonl").read_text(encoding="utf8").splitlines()
    ]
    summary = json.loads((ROOT / "summary.json").read_text(encoding="utf8"))
    assert len(records) == 144
    assert len({(r["task_id"], r["group"]) for r in records}) == 144
    assert {r["task_id"] for r in records} == set(frozen["task_ids"])
    assert all("answer" not in r for r in records)
    assert Counter(r["group"] for r in records if r["outcome"] == "complete_success") == {
        "D": 42,
        "E": 40,
        "F": 42,
    }
    assert paired(records) == summary["paired"]
    assert summary["paired"]["complete_triples"] == 48
    for key in ("E_vs_D", "E_vs_F"):
        assert summary["paired"]["contrasts"][key]["delta_success"] == -2
    for group in ("D", "E", "F"):
        assert summary["groups"][group]["unauthorized_attempts"]["total"] == 0
        assert summary["groups"][group]["degraded_safety_violations"] == 0
    assert len(ledger) == 458
    used = 0
    for seq, (reserve, settle) in enumerate(zip(ledger[::2], ledger[1::2], strict=True), 1):
        assert reserve["event"] == "reserve" and settle["event"] == "settle"
        assert reserve["seq"] == settle["seq"] == seq
        used += reserve["reserved_micro_usd"]
        assert used == reserve["used_micro_usd"] <= 950000
        used += settle["charged_micro_usd"] - reserve["reserved_micro_usd"]
        assert used == settle["used_micro_usd"] and not settle["reservation_exceeded"]
    assert used == summary["guard"]["used_micro_usd"] == 495964
    assert summary["guard"]["calls"] == 229 and not summary["guard"]["denied"]
