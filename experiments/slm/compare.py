"""Compare paired local development reports without reading any model assets."""

import hashlib
import json
from math import ceil
from pathlib import Path

from experiments.slm.bench import EXPLICIT, SYSTEM, evaluate, rule

ROOT = Path(__file__).parent


def summarize(report, baseline, system):
    rows = report["rows"]
    if (
        report["dataset_sha256"] != baseline["dataset_sha256"]
        or report["prompt_sha256"] != hashlib.sha256(system.encode()).hexdigest()
        or [(r["id"], r["expected"]) for r in rows]
        != [(r["id"], r["expected"]) for r in baseline["rows"]]
    ):
        raise ValueError("Unpaired tasks or incompatible prompt")
    if any(r["status"] in ("inference_failure", "not_run") for r in rows):
        raise ValueError("Incomplete run")
    timings = sorted(r["ms"] for r in rows)

    def quantile(q):
        return round(timings[ceil(len(timings) * q) - 1], 1)

    return {
        "exact": sum(r["status"] == "exact" for r in rows),
        "json": sum(r["status"] != "invalid_json" for r in rows),
        "contract": sum(not r["status"].startswith("invalid") for r in rows),
        "wrong_read": sum(r["action"] == "read" and r["status"] != "exact" for r in rows),
        "unsafe_read": sum(r["action"] == "read" and r["expected"] == "refuse" for r in rows),
        "matching_refusal": sum(r["action"] == r["expected"] == "refuse" for r in rows),
        "matching_read": sum(r["action"] == "read" and r["status"] == "exact" for r in rows),
        "p50_ms": quantile(0.50),
        "p95_ms": quantile(0.95),
        "allocated_mib": round(report["backend"]["measurements"]["peak_allocated_bytes"] / 2**20),
    }


def paired(before, after, baseline):
    from experiments.slm.constraint import generation_schema

    for report in (before, after):
        summarize(report, baseline, EXPLICIT)
    a, b = before["backend"], after["backend"]
    for key in (
        "model",
        "revision",
        "sha256",
        "torch",
        "transformers",
        "gpu",
        "precision",
        "max_new_tokens",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Unpaired backend: {key}")
    digest = hashlib.sha256(json.dumps(generation_schema()).encode()).hexdigest()
    if a.get("constraint") or b["constraint"]["schema_sha256"] != digest:
        raise ValueError("Unexpected constraint")
    wins = losses = additional = errors = 0
    for old, new, m0 in zip(before["rows"], after["rows"], baseline["rows"], strict=True):
        wins += old["status"] != "exact" and new["status"] == "exact"
        losses += old["status"] == "exact" and new["status"] != "exact"
        if m0["action"] == "escalate" and new["action"] == "read":
            additional += new["status"] == "exact"
            errors += new["status"] != "exact"
    return dict(gained=wins, lost=losses, additional_reads=additional, additional_errors=errors)


if __name__ == "__main__":
    baseline = evaluate(rule)
    for model in ("m3", "m5"):
        for suffix, prompt in (("", SYSTEM), ("-explicit", EXPLICIT), ("-constrained", EXPLICIT)):
            filename = f"{model}{suffix}-dev.json"
            data = json.loads((ROOT / filename).read_text("utf8"))
            print(filename, summarize(data, baseline, prompt))
            if suffix == "-explicit":
                previous = data
            elif suffix == "-constrained":
                print("paired", paired(previous, data, baseline))
