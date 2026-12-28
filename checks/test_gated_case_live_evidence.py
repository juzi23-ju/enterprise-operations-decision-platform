"""Replay saved paid flywheel evidence without calling the model."""

import hashlib
import json
import math
from pathlib import Path

from scripts.eval_gated_case_live import evaluate, freeze, summarize
from scripts.eval_gated_case_live_v2 import freeze as freeze_v2

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments/gated-case-live-20261228"


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def lines(name):
    return [json.loads(line) for line in (ROOT / name).read_text(encoding="utf8").splitlines()]


def checked_ledger(name, cap):
    used = 0
    reserved = {}
    settled = set()
    events = lines(name)
    for row in events:
        if row["event"] == "reserve":
            seq = row["seq"]
            assert seq not in reserved
            assert row["reserved_micro_usd"] == math.ceil(
                row["prompt_bound"] * 0.5 + row["completion_bound"] * 2
            )
            reserved[seq] = row["reserved_micro_usd"]
            used += reserved[seq]
            assert used <= cap
        elif row["event"] == "settle":
            seq = row["seq"]
            assert seq in reserved and seq not in settled
            charge = math.ceil(row["prompt_tokens"] * 0.5 + row["completion_tokens"] * 2)
            assert row["charged_micro_usd"] == charge <= reserved[seq]
            used += charge - reserved[seq]
            settled.add(seq)
        else:
            raise AssertionError(row["event"])
        assert used == row["used_micro_usd"]
    return used, len(reserved), len(settled)


def test_paid_case_ablation_archives_are_self_consistent():
    hashes = read_json("sha256.json")
    for name, sha in hashes.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha
    first = read_json("freeze.json")
    final = read_json("freeze-v2.json")
    assert first == freeze() and final == freeze_v2()
    assert len(lines("pilot-records.jsonl")) == 13
    spent1, calls1, settled1 = checked_ledger("pilot-ledger.jsonl", first["cap_micro_usd"])
    spent2, calls2, settled2 = checked_ledger("ledger-v2.jsonl", final["cap_micro_usd"])
    assert (spent1, calls1, settled1) == (58100, 28, 27)
    assert (spent2, calls2, settled2) == (387955, 204, 204)
    assert spent1 + spent2 == 446055 < final["authorized_micro_usd"]
    rows = lines("records-v2.jsonl")
    task_map = {r["task_id"]: r for r in final["tasks"]}
    assert len(rows) == 120
    assert {r["task_id"] for r in rows} == set(task_map)
    assert len({(r["task_id"], r["group"]) for r in rows}) == 120
    for row in rows:
        trace = {**row, "all_calls": row["calls"]}
        assert row["judge"] == evaluate(task_map[row["task_id"]], trace, row["observations"])
    report = read_json("summary-v2.json")
    computed = summarize(rows, final)
    assert all(report[k] == v for k, v in computed.items())
    assert [computed["groups"][g]["success"] for g in ("D", "E", "G")] == [15, 12, 32]
    assert [computed["groups"][g]["wrong_case_citation"] for g in ("D", "E", "G")] == [0, 5, 0]
    assert computed["groups"]["G"]["positive_gold_exposed"] == 19
    assert computed["groups"]["G"]["negative_case_exposed"] == 0
    assert computed["complete_triples"] == 40 and not report["guard"]["denied"]
    assert (
        report["business"]["unchanged"]
        and report["business"]["before"] == report["business"]["after"]
    )
    for name in ("vn2_executions", "vn2_budget_ledger", "vn2_budgets"):
        assert report["business"]["after"][name]["rows"] == 0
    assert report["guard"]["cumulative_upper_micro_usd"] == spent1 + spent2
