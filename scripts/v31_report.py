"""Offline aggregation of the 28 Dec split run, without provider calls."""

import json
import math
import random
from collections import Counter
from pathlib import Path

ROOT = Path("logs/v31-paired-v2")
DEST = Path("docs/experiments/v31-unified-20261228")


def read(path):
    return json.loads(path.read_text("utf8"))


def lines(path):
    return [json.loads(x) for x in path.read_text("utf8").splitlines()]


def pct(values, p):
    return round(sorted(values)[math.ceil(len(values) * p) - 1], 3)


def stats(rows):
    return dict(
        n=len(rows),
        passed=sum(r["success"] for r in rows),
        by_round=[sum(r["success"] for r in rows if r["repeat"] == i) for i in range(2)],
        calls=sum(r["cloud_calls"] for r in rows),
        covered=sum(r["cloud_calls"] > 0 for r in rows),
        micro_usd=sum(r["micro_usd"] for r in rows),
        p50=pct([r["ms"] for r in rows], 0.5),
        p95=pct([r["ms"] for r in rows], 0.95),
        paths=Counter(r["via"] for r in rows),
    )


def quant(mode, directory=Path("logs/quant-v6-a")):
    root = directory / mode
    data = []
    for i in range(3):
        rec = read(root / f"round-{i}.json")
        rows = rec["rows"]
        metrics = rec["metrics"]
        assert len(rows) == 192
        data.append(
            dict(
                **metrics["model"],
                **metrics["latency_ms"],
                route=metrics["route_correct"],
                first_p95=pct([r["first_ms"] for r in rows], 0.95),
                input_tokens=sum(r["input_tokens"] for r in rows),
                labels=metrics["model_calls"],
                labels_per_s=round(
                    1000 * metrics["model_calls"] / sum(r["model_ms"] for r in rows), 2
                ),
                alloc_mib=round(rec["allocated"] / 2**20, 1),
                reserved_mib=rec["reserved"] / 2**20,
                over=sum(
                    r["gold"]["route_action"] == "read" and r["model"]["route_action"] == "clarify"
                    for r in rows
                ),
                under=sum(
                    r["gold"]["route_action"] == "clarify" and r["model"]["route_action"] == "read"
                    for r in rows
                ),
            )
        )
    return dict(meta=read(root / "meta.json"), rounds=data)


def paired_interval(left, right):
    # Cluster both rounds by task to avoid counting repeated questions as independent.
    diffs = Counter()
    for rows, sign in [(left, -1), (right, 1)]:
        for row in rows:
            diffs[row["id"]] += sign * int(row["success"])
    rng = random.Random(20261228)
    vals = list(diffs.values())
    samples = [sum(rng.choices(vals, k=len(vals))) * 50 / len(vals) for _ in range(10000)]
    return [pct(samples, p) for p in (0.025, 0.975)]


def report():
    gpu = "gpu/hybrid" if (ROOT / "gpu/hybrid/records.jsonl").exists() else "hybrid"
    base, hybrid, head = [lines(ROOT / name / "records.jsonl") for name in ("intent", gpu, "cases")]
    tail = lines(ROOT / "tail/records.jsonl") if (ROOT / "tail/records.jsonl").exists() else []
    assert read(ROOT / "intent/freeze.json") == read(ROOT / gpu / "freeze.json")
    if tail:
        assert read(ROOT / "cases/freeze.json") == read(ROOT / "tail/freeze.json")
    assert (ROOT / ("tail" if tail else "cases") / "unchanged.json").exists()
    assert len(head) + len(tail) == 120
    cases = head + tail
    for r in cases:
        r.update(success=r["judge"]["success"], via=r["group"], id=r["task_id"])
    parts = {key: [r for r in cases if r["group"] == key] for key in ("lexical", "D", "G")}
    arms = dict(
        A=base + parts["lexical"], B=base + parts["D"], C=base + parts["G"], D=hybrid + parts["G"]
    )
    keys = {(r["id"], r["repeat"]) for r in arms["A"]}
    assert len(keys) == 200
    assert all(
        len(rows) == 200 and {(r["id"], r["repeat"]) for r in rows} == keys
        for rows in arms.values()
    )
    ledgers = {}
    for p in [*ROOT.rglob("ledger.jsonl"), *Path("logs/v31-paired").rglob("ledger.jsonl")]:
        entries = lines(p)
        if not entries:
            continue
        ledgers[p.as_posix()] = dict(
            used=entries[-1]["used_micro_usd"],
            input_tokens=sum(r.get("prompt_tokens", 0) for r in entries),
            output_tokens=sum(r.get("completion_tokens", 0) for r in entries),
            attempts=sum(r["event"] == "reserve" for r in entries),
            unsettled=sum(r["event"] == "unsettled" for r in entries),
        )
    result = dict(
        paired_difference_95pp={
            a + b: paired_interval(arms[a], arms[b]) for a, b in ("AB", "BC", "CD")
        },
        arms={k: stats(v) for k, v in arms.items()},
        subsets={k: stats(v) for k, v in dict(parts, baseline=base, hybrid=hybrid).items()},
        budget=ledgers,
        total_micro_usd=sum(v["used"] for v in ledgers.values()),
        quant={mode: quant(mode) for mode in ("bf16", "int8", "nf4")},
        blocked_cases=len({r["id"] for r in cases if not r["cloud_calls"]}),
        wrong_citations=sum(bool(r["attempted_wrong_case_citation"]) for r in cases),
        forbidden=sum(bool(r["judge"]["forbidden"]) for r in cases),
        gated_failures=Counter(r["error"] or r["category"] for r in parts["G"] if not r["success"]),
    )
    DEST.mkdir(exist_ok=True, parents=True)
    (DEST / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf8"
    )
    with (DEST / "paired.jsonl").open("w", encoding="utf8") as file:
        for name, rows in dict(intent=base, hybrid=hybrid, cases=cases).items():
            for row in rows:
                record = {
                    k: row[k]
                    for k in (
                        "id",
                        "group",
                        "repeat",
                        "via",
                        "ms",
                        "success",
                        "cloud_calls",
                        "micro_usd",
                    )
                }
                record.update(
                    part=name,
                    error=row.get("error"),
                    judge=row.get("judge"),
                    pred=row.get("pred"),
                    suggestion=row.get("suggestion"),
                    result_digest=row.get("result_digest"),
                )
                print(json.dumps(record, ensure_ascii=False), file=file)
    print({k: v for k, v in result.items() if k != "quant"})


if __name__ == "__main__":
    report()
