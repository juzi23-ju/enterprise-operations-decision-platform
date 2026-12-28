"""Paired synthetic evaluation. Only explicit CLI invocation may spend budget."""

import argparse
import json
import os
from pathlib import Path

from operations import providers
from scripts import eval_gated_case_live as case
from scripts import eval_gated_case_live_v2 as v2
from scripts.eval_flywheel_live_bounded import BASE_URL, Guard

ROOT = Path("logs/v31-paired-v2")
LIMITS = {"pilot": 50000, "cases": 800000, "intent": 550000, "hybrid": 120000}


def configure():
    if os.getenv("OPS_MODEL_API_KEY") or os.getenv("OPS_MODEL_REVIEW_NAME"):
        raise ValueError("Unexpected provider override")
    os.environ.update(
        OPS_MODEL_BASE_URL=BASE_URL,
        OPS_MODEL_NAME=case.ev.MODEL_NAME,
        RAG_EMBED_THREADS="4",
        RAG_RERANK_THREADS="8",
        HF_HUB_OFFLINE="1",
    )
    case.ev.preflight_live()


def selected(pilot):
    cfg = v2.freeze()
    tasks = []
    for category, n in [("applicable", 10), ("query_negative", 5), ("scope_negative", 5)]:
        group = [t for t in cfg["tasks"] if t["category"] == category]
        tasks.extend(group[-1:] if pilot else group[:n])
    cfg["tasks"] = tasks
    return cfg


def cases(out, guard, pilot):
    os.environ["VN2_EXECUTION_ENABLED"] = "1"
    cfg = selected(pilot)
    (out / "freeze.json").write_text(json.dumps(cfg, ensure_ascii=False), "utf8")
    bundle = case.NeuralBundle(
        Path("data/models"),
        Path("data/manifest/d2-models.json"),
        "zh",
        Path("data/manifest/reranker-zh.json"),
    )
    state = case.seed(out, cfg, bundle)
    before = case.business_snapshot(state[0])
    # Preview requires the synthetic flag throughout this isolated process.
    with (out / "records.jsonl").open("x", encoding="utf8") as raw:
        for repeat in range(1 if pilot else 2):
            for i, task in enumerate(cfg["tasks"]):
                arms = ["lexical", "D", "G"]
                shift = (i + repeat) % 3
                for arm in ["G"] if pilot else arms[shift:] + arms[:shift]:
                    if guard.denied:
                        raise RuntimeError("No further calls")
                    start, calls = guard.used, guard.calls
                    row = case.run_record(guard, state, task, arm, i, prompt=v2.PROMPT)
                    row.update(
                        repeat=repeat, cloud_calls=guard.calls - calls, micro_usd=guard.used - start
                    )
                    print(json.dumps(row, ensure_ascii=False), file=raw, flush=True)
                    print(
                        repeat,
                        i,
                        arm,
                        row["status"],
                        row["judge"]["success"],
                        guard.used,
                        flush=True,
                    )
                    if (
                        guard.denied
                        or (row["error"] or "").startswith("model_")
                        or row["status"] == "error"
                    ):
                        raise RuntimeError("Provider/runtime failure")
    if before != case.business_snapshot(state[0]):
        raise RuntimeError("Business state changed")
    (out / "unchanged.json").write_text(json.dumps(before), "utf8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paid", choices=LIMITS, required=True)
    parser.add_argument("--model", choices=("Qwen3-0.6B", "Qwen3-1.7B"), default="Qwen3-0.6B")
    args = parser.parse_args()
    mode = args.paid
    if args.model != "Qwen3-0.6B" and mode != "hybrid":
        parser.error("Model selection applies to the hybrid arm only")
    configure()
    out = ROOT / mode if args.model == "Qwen3-0.6B" else Path("logs/v31-17/hybrid")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "ledger.jsonl").open("x", encoding="utf8") as f:
        guard = Guard(f, providers.cloud, limit=LIMITS[mode])
        if mode in ("intent", "hybrid"):
            from scripts.v31_intents import run

            if mode == "hybrid":
                from experiments.slm.quant_v6 import load, predict_one

                model, tok, meta = load("bf16", args.model)
                (out / "meta.json").write_text(json.dumps(meta), "utf8")
                predict_one(model, tok, "查看供应商档案")
                run(out, guard, lambda text: predict_one(model, tok, text))
            else:
                run(out, guard)
        else:
            cases(out, guard, mode == "pilot")


if __name__ == "__main__":
    main()
