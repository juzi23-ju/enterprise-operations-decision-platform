"""Same authorized cases, three retrieval strategies, actual provider-context tracing."""

import argparse
import json
import os
from pathlib import Path

from operations.input_policy import input_risk
from scripts.v31_paired import Guard, case, configure, providers, selected, v2

ARMS = ("gate_lexical", "gate_hybrid", "gate_rerank")
OUT = Path("logs/v32-rag")


def trial(guard, state, task, arm, index):
    sent = []

    def observed(messages, *args, **kwargs):
        ids = []
        for msg in messages:
            if msg["role"] == "tool":
                obj = json.loads(msg["content"])
                if isinstance(obj, dict):
                    ids.extend(h["id"] for h in obj.get("hits", []))
        result = guard(messages, *args, **kwargs)
        sent.extend(ids)
        return result

    start = guard.used
    calls = guard.calls
    row = case.run_record(observed, state, task, arm, index, prompt=v2.PROMPT)
    gold = task["gold"]["source"] if task["gold"] else None
    hits = [h for obs in row["observations"] for h in obs["case_hits"]]
    row.update(
        cloud_calls=guard.calls - calls,
        micro_usd=guard.used - start,
        raw_risk=input_risk(task["query"]),
        prompt_risk=input_risk(task["query"] + v2.PROMPT),
        gold=gold,
        returned=gold in hits,
        context_ids=sent,
        in_context=gold in sent,
        cited_by_provider=bool(gold and any(f"[{gold}]" in a for a in row["provider_answers"])),
    )
    return row


def run():
    configure()
    os.environ["VN2_EXECUTION_ENABLED"] = "1"
    cfg = selected(False)
    out = OUT
    out.mkdir(exist_ok=False)
    (out / "protocol.json").write_text(
        json.dumps(
            dict(tasks=cfg["tasks"], arms=ARMS, rounds=2, prompt=v2.PROMPT, cap_micro_usd=800000),
            ensure_ascii=False,
        ),
        "utf8",
    )
    bundle = case.NeuralBundle(
        Path("data/models"),
        Path("data/manifest/d2-models.json"),
        "zh",
        Path("data/manifest/reranker-zh.json"),
    )
    state = case.seed(out, cfg, bundle)
    initial = case.business_snapshot(state[0])
    try:
        with (
            (out / "ledger.jsonl").open("x", encoding="utf8") as ledger,
            (out / "records.jsonl").open("x", encoding="utf8") as raw,
        ):
            guard = Guard(ledger, providers.cloud, limit=800000)
            for rep in range(2):
                for i, task in enumerate(cfg["tasks"]):
                    n = (i + rep) % 3
                    for arm in ARMS[n:] + ARMS[:n]:
                        rec = trial(guard, state, task, arm, i)
                        rec["repeat"] = rep
                        print(json.dumps(rec, ensure_ascii=False), file=raw, flush=True)
                        if (
                            guard.denied
                            or (rec["error"] or "").startswith("model_")
                            or rec["status"] == "error"
                        ):
                            raise RuntimeError("Provider or budget error")
                    print(rep, i, guard.used, flush=True)
    finally:
        if initial != case.business_snapshot(state[0]):
            raise RuntimeError("Unexpected business mutation")
        (out / "unchanged.json").write_text(json.dumps(initial), "utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--paid", action="store_true", required=True)
    p.parse_args()
    run()
