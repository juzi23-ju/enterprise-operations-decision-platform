"""Compare V6 candidates using their matched local runs and common gated case arm."""

import json
from collections import Counter
from pathlib import Path

from experiments.slm.shadow_v6 import dataset, digest
from scripts.v31_intents import FROZEN
from scripts.v31_report import DEST, lines, paired_interval, quant, read, stats

QUANT = Path("logs/quant-v6-17b")
HYBRID = Path("logs/v31-17/hybrid")
OUT = DEST / "comparison"
MODES = ("bf16", "int8", "nf4")


def aligned(left, right):
    def index(rows):
        result = {(r["id"], r["repeat"]): r for r in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate task/round")
        return result

    a, b = index(left), index(right)
    if a.keys() != b.keys():
        raise ValueError("Unpaired cohorts")
    return [(a[k], b[k]) for k in a]


def local_comparison():
    summary = read(DEST / "summary.json")
    modes = {mode: quant(mode, QUANT) for mode in MODES}
    outcomes = []
    for mode, measurements in modes.items():
        meta = measurements["meta"]
        if meta["base"]["model"] != "Qwen3-1.7B" or meta["mode"] != mode:
            raise ValueError("Unexpected model/precision")
        if meta["data"] != summary["quant"][mode]["meta"]["data"]:
            raise ValueError("Dataset mismatch")
        for i in range(3):
            name = f"round-{i}.json"
            a = read(Path("logs/quant-v6-a") / mode / name)["rows"]
            b = read(QUANT / mode / name)["rows"]
            for left, right in zip(a, b, strict=True):
                if any(left[k] != right[k] for k in ("id", "gold", "condition", "gold_route")):
                    raise ValueError("Quantization row mismatch")
                outcomes.append(
                    dict(
                        mode=mode,
                        repeat=i,
                        id=left["id"],
                        kind=left["gold_route"],
                        condition=left["condition"],
                        small=left["model"] == left["gold"],
                        large=right["model"] == right["gold"],
                        large_ms=right["model_ms"],
                        small_ms=left["model_ms"],
                        large_action=right["model"]["route_action"],
                    )
                )
    if len({v["meta"]["adapter"] for v in modes.values()}) != 1:
        raise ValueError("Mismatched V6 checkpoint")
    return modes, outcomes


def report():
    modes, outcomes = local_comparison()
    records = lines(DEST / "paired.jsonl")
    cases = [r for r in records if r["part"] == "cases" and r["group"] == "G"]
    small = [r for r in records if r["part"] == "hybrid"]
    large = lines(HYBRID / "records.jsonl")
    if digest(read(HYBRID / "freeze.json")) != FROZEN or digest(dataset()) != FROZEN:
        raise ValueError("Intent cohort drift")
    if read(HYBRID / "meta.json")["adapter"] != modes["bf16"]["meta"]["adapter"]:
        raise ValueError("Route checkpoint mismatch")
    if len(large) != 160 or len(cases) != 40:
        raise ValueError("Incomplete comparison")
    pairs = aligned(small, large)
    routes = Counter()
    for x, y in pairs:
        if x["group"] != y["group"] or (x["via"] == "rule") != (y["via"] == "rule"):
            raise ValueError("Policy mismatch")
        if x["via"] != "rule":
            routes[x["via"] + "->" + y["via"]] += 1
    ledger = lines(HYBRID / "ledger.jsonl")
    spent = ledger[-1]["used_micro_usd"]
    if spent != sum(r["micro_usd"] for r in large) or spent > 120000:
        raise ValueError("Cost reconciliation failed")
    baseline = read(DEST / "summary.json")
    result = dict(
        quant=modes,
        hybrid=stats(large),
        combined=stats(large + cases),
        paired_95pp=paired_interval(small + cases, large + cases),
        routing=routes,
        local_pass=sum(r["success"] for r in large if r["via"] == "bf16"),
        failed=[r["id"] for r in large if not r["success"]],
        prior_micro_usd=baseline["total_micro_usd"],
        total_micro_usd=baseline["total_micro_usd"] + spent,
        provider={
            k: sum(r.get(k, 0) for r in ledger) for k in ("prompt_tokens", "completion_tokens")
        },
        unsettled=sum(r["event"] == "unsettled" for r in ledger),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, rows in [("matrix", outcomes), ("hybrid", large)]:
        with (OUT / (filename + ".jsonl")).open("w", encoding="utf8") as f:
            for r in rows:
                print(json.dumps(r, ensure_ascii=False), file=f)
    (OUT / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf8"
    )
    print({k: v for k, v in result.items() if k != "quant"})


if __name__ == "__main__":
    report()
