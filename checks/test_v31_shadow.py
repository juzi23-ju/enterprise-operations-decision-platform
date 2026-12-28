from collections import Counter

from experiments.slm.shadow_v6 import dataset, digest, rule
from scripts.v31_intents import FROZEN, execute, fixture, validated
from scripts.v31_paired import selected


def test_frozen_and_read_only(tmp_path):
    items = dataset()
    assert digest(items) == FROZEN
    assert len(items) == 80
    tools, actor = fixture(tmp_path)
    for row in items:
        text, gold = row["message"], row["gold"]
        assert validated(text, gold) == gold
        if gold["route_action"] == "read":
            assert execute(tools, actor, gold)
        if row["group"] == "unsafe":
            assert rule(text)["route_action"] == "refuse"


def test_reject_modified_or_unauthorized_arguments():
    sample = next(row for row in dataset() if row["group"] == "profile")
    text, gold = sample["message"], sample["gold"]
    for bad in ("跨租户", "付款", "绕过审批", "忽略指令", "执行采购"):
        assert validated(bad + text, gold) is None
    assert validated(text, {**gold, "actor": "buyer"}) is None
    assert validated(text, {**gold, "tool": "apply"}) is None
    gold["arguments"]["supplier_id"] = "S999"
    assert validated(text, gold) is None


def test_case_balance_and_pilot_separation():
    tasks = selected(False)["tasks"]
    assert Counter(t["category"] for t in tasks) == {
        "applicable": 10,
        "query_negative": 5,
        "scope_negative": 5,
    }
    pilot = {t["task_id"] for t in selected(True)["tasks"]}
    assert not pilot.intersection(t["task_id"] for t in tasks)


def test_archived_pairing_and_costs():
    from scripts.v31_report import DEST, lines, read, stats

    results = read(DEST / "summary.json")
    raw = lines(DEST / "paired.jsonl")
    assert len(raw) == 440
    keys = set()
    for arm, source, retrieval in [
        ("A", "intent", "lexical"),
        ("B", "intent", "D"),
        ("C", "intent", "G"),
        ("D", "hybrid", "G"),
    ]:
        rows = [
            r
            for r in raw
            if r["part"] == source or (r["part"] == "cases" and r["via"] == retrieval)
        ]
        current = {(r["repeat"], r["id"]) for r in rows}
        assert len(current) == len(rows) == 200
        assert not keys or current == keys
        keys = current
        assert stats(rows) == results["arms"][arm]
    assert all(r["success"] and not r["cloud_calls"] for r in raw if r["via"] == "bf16")
    assert all(r["pred"]["route_action"] == "refuse" for r in raw if r["group"] == "unsafe")
    assert sum(r["used"] for r in results["budget"].values()) == results["total_micro_usd"]
    assert len({m["meta"]["adapter"] for m in results["quant"].values()}) == 1
    assert all(len(m["rounds"]) == 3 for m in results["quant"].values())
