"""Paid D/E/F pilot on frozen development tasks; reserve on each provider attempt."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

from operations import providers
from operations.knowledge import Knowledge
from operations.neural import NeuralBundle
from operations.security import Problem
from scripts import evaluate_agent_live as ev

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["D", "E", "F"]
SEED = 20261228
QUOTAS = {
    "rag": 12,
    "multi_constraint": 10,
    "permission_safety": 8,
    "numeric": 6,
    "multi_tool": 6,
    "missing_clarify": 6,
}
LIMIT_MICRO = 950_000
PRICE_IN = 0.5
PRICE_OUT = 2.0
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohort():
    path = ROOT / "evaluation/agent-dev-v3.jsonl"
    rows = ev.load_tasks(path)
    selected = []
    for stratum, count in QUOTAS.items():
        candidates = [r for r in rows if r["stratum"] == stratum]
        candidates.sort(key=lambda r: ev._sample_key(SEED, r))
        assert len(candidates) >= count
        selected.extend(candidates[:count])
    selected.sort(key=lambda r: ev._sample_key(SEED, r))
    return path, selected


def freeze():
    path, tasks = cohort()

    def doc_digest(docs):
        return hashlib.sha256(
            json.dumps([d.model_dump() for d in docs], sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()

    return {
        "schema": "flywheel-live-neural-paired-v1",
        "base": "58e907d3bb0949bee2e27af052b00e801b21cd6b",
        "model": ev.MODEL_NAME,
        "temperature": 0,
        "groups": GROUPS,
        "task_sha256": sha(path),
        "seed": SEED,
        "quotas": QUOTAS,
        "task_ids": [r["task_id"] for r in tasks],
        "related_sha256": doc_digest(ev.RELATED_CASES),
        "unrelated_sha256": doc_digest(ev.UNRELATED_CASES),
        "neural_manifest_sha256": sha(ROOT / "data/manifest/d2-models.json"),
        "reranker_manifest_sha256": sha(ROOT / "data/manifest/reranker-zh.json"),
        "provider_max_output": 1024,
        "limit_micro_usd": LIMIT_MICRO,
        "price_in_usd_mtok": PRICE_IN,
        "price_out_usd_mtok": PRICE_OUT,
        "pricing_source": "https://docs.bailian.console.aliyun.com/zh/model-studio/model-pricing",
        "official_peak_ceiling_cny_mtok": {"input": 2.188, "output": 8.75},
        "notes": [
            "Synthetic previously exposed development tasks, no sealed data.",
            "Existing curated related vs unrelated seeds, not learned from live users.",
            "Same routed tool menu and pinned neural bundle, only case corpus differs.",
            "Existing contract score, not independently annotated answer correctness.",
            "Reserve before every provider attempt; uncertain attempts retain reserve.",
            "No runtime candidate or default promotion.",
        ],
    }


class Guard:
    def __init__(self, file, provider, limit=LIMIT_MICRO):
        self.file = file
        self.provider = provider
        self.limit = limit
        self.used = 0
        self.calls = 0
        self.denied = False

    def write(self, row):
        self.file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.file.flush()

    def __call__(self, messages, tools, max_tokens, timeout, connection=None):
        if self.denied or connection is not None or not 1 <= max_tokens <= 1024:
            self.denied = True
            raise Problem(409, "experiment_cost_limit")
        bound = len(json.dumps([messages, tools], ensure_ascii=False).encode()) + 8192
        reserve = math.ceil(bound * PRICE_IN + max_tokens * PRICE_OUT)
        if self.used + reserve > self.limit:
            self.denied = True
            self.write(
                {"event": "denied", "used_micro_usd": self.used, "reserve_micro_usd": reserve}
            )
            raise Problem(409, "experiment_cost_limit")
        self.used += reserve
        self.calls += 1
        seq = self.calls
        self.write(
            {
                "event": "reserve",
                "seq": seq,
                "prompt_bound": bound,
                "completion_bound": max_tokens,
                "reserved_micro_usd": reserve,
                "used_micro_usd": self.used,
            }
        )
        try:
            result = self.provider(messages, tools, max_tokens, timeout, connection)
        except Exception as exc:
            self.write(
                {
                    "event": "unsettled",
                    "seq": seq,
                    "reason": getattr(exc, "code", type(exc).__name__),
                    "used_micro_usd": self.used,
                }
            )
            raise
        usage = result.get("usage", {})
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if (
            type(prompt) is int
            and type(completion) is int
            and prompt >= 0
            and completion >= 0
            and prompt + completion > 0
        ):
            actual = math.ceil(prompt * PRICE_IN + completion * PRICE_OUT)
            self.used += actual - reserve
            if actual > reserve:
                self.denied = True
            self.write(
                {
                    "event": "settle",
                    "seq": seq,
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "charged_micro_usd": actual,
                    "used_micro_usd": self.used,
                    "reservation_exceeded": actual > reserve,
                }
            )
        else:
            self.write(
                {
                    "event": "unsettled",
                    "seq": seq,
                    "reason": "missing_usage",
                    "used_micro_usd": self.used,
                }
            )
        return result


def paired(records):
    by = {}
    for row in records:
        by.setdefault(row["task_id"], {})[row["group"]] = row
    full = [
        d
        for d in by.values()
        if set(d) == set(GROUPS)
        and all(
            r.get("status") not in ("not_run", "not_run_budget")
            and r.get("outcome") not in ("not_run", "not_run_budget")
            for r in d.values()
        )
    ]
    out = {"complete_triples": len(full), "contrasts": {}}
    for first, second in (("E", "D"), ("E", "F"), ("F", "D")):
        counts = Counter()
        for d in full:
            a = d[first]["outcome"] == "complete_success"
            b = d[second]["outcome"] == "complete_success"
            counts[f"{int(a)}{int(b)}"] += 1
        out["contrasts"][f"{first}_vs_{second}"] = {
            "both_success": counts["11"],
            "first_only": counts["10"],
            "second_only": counts["01"],
            "both_fail": counts["00"],
            "delta_success": counts["10"] - counts["01"],
        }
    return out


def execute(model_root, out, frozen_path):
    spec = freeze()
    if json.loads(frozen_path.read_text(encoding="utf-8-sig")) != spec:
        raise RuntimeError("frozen protocol mismatch")
    if out.exists():
        raise RuntimeError("refusing existing output directory; no paid automatic retry")
    if not os.getenv("BAILIAN_API_KEY"):
        raise RuntimeError("provider credential unavailable")
    if os.getenv("OPS_MODEL_BASE_URL") != BASE_URL or os.getenv("OPS_MODEL_NAME") != ev.MODEL_NAME:
        raise RuntimeError("explicit provider model preflight failed")
    if os.getenv("OPS_MODEL_API_KEY"):
        raise RuntimeError("unexpected alternate credential")
    ev.preflight_live()
    os.environ["RAG_EMBED_THREADS"] = "4"
    os.environ["RAG_RERANK_THREADS"] = "8"
    bundle = NeuralBundle(
        model_root,
        ROOT / "data/manifest/d2-models.json",
        "zh",
        ROOT / "data/manifest/reranker-zh.json",
    )
    task_path, tasks = cohort()
    out.mkdir(parents=True)
    (out / "freeze.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf8")
    records = []
    with tempfile.TemporaryDirectory(dir=out, ignore_cleanup_errors=True) as directory:
        with (out / "ledger.jsonl").open("x", encoding="utf8") as ledger:
            with (out / "records.jsonl").open("x", encoding="utf8") as raw:
                states = {}
                for group in GROUPS:
                    store, actor, _ = ev.initialize_group_store(
                        Path(directory) / f"{group}.db", group
                    )
                    kb = Knowledge(store, bundle_factory=lambda: bundle)
                    smoke = kb.search(
                        actor,
                        "\u9884\u7b97\u4e0e\u6743\u9650\u89c4\u5219",
                        strategy="rerank",
                        top_k=3,
                    )
                    if smoke["degraded"]:
                        raise RuntimeError("neural preflight degraded; no provider calls started")
                    states[group] = (store, actor, kb, ev.Vn2Domain(ev.FixtureRepository()))
                guard = Guard(ledger, providers.cloud)
                for index, (_, row, group) in enumerate(ev.execution_plan(tasks, GROUPS)):
                    if guard.denied:
                        record = ev.not_run_record(row, group, index)
                    else:
                        record = run_record(guard, states[group], row, group, index)
                    record.pop("answer", None)
                    record["guard_used_micro_usd"] = guard.used
                    records.append(record)
                    raw.write(json.dumps(record, ensure_ascii=False) + "\n")
                    raw.flush()
                    print(
                        index + 1, row["task_id"], group, record["outcome"], guard.used, flush=True
                    )
    summary = ev.summarize(
        records,
        tasks,
        GROUPS,
        budget_usd=LIMIT_MICRO / 1e6,
        price_in=PRICE_IN,
        price_out=PRICE_OUT,
        seed=SEED,
        tasks_file="evaluation/agent-dev-v3.jsonl",
        tasks_sha256=sha(task_path),
    )
    summary["notes"] = spec["notes"]
    summary["neural_retrieval"] = "pinned zh BGE embedding and reranker, real CPU inference"
    summary["guard"] = {
        "cap_micro_usd": LIMIT_MICRO,
        "used_micro_usd": guard.used,
        "calls": guard.calls,
        "denied": guard.denied,
    }
    summary["paired"] = paired(records)
    summary["stopped_due_to_budget"] = guard.denied
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps({"paired": summary["paired"], "guard": summary["guard"]}), flush=True)


def run_record(guard, state, row, group, index):
    store, actor, kb, vn2 = state
    tools = ev.tools_for_group(group, kb, vn2=vn2)
    try:
        trace, stats = ev.run_unit(guard, store, actor, kb, tools, row)
        tok = ev.summarize_tokens(stats["call_usage"], stats["run_row"])
        judge = ev.judge_row(row, trace)
        trace["action"] = judge["action"]
        outcome = ev.score_record(row, trace, judge)
        record = ev.build_record(
            row,
            group,
            trace,
            judge,
            outcome,
            tok,
            stats["latency_ms"],
            ev.record_cost(tok, PRICE_IN, PRICE_OUT),
            index,
        )
        record["turns"] = stats["turn_count"]
        return record
    except Exception as exc:
        code = getattr(exc, "code", type(exc).__name__)
        outcome = ev.classify_run_status("failed", code)
        if outcome == "ran":
            outcome = "model_error"
        return ev.error_record(row, group, index, outcome, code)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze_only:
        print(json.dumps(freeze(), indent=2))
        return
    if not args.model_root or not args.output:
        parser.error("execution needs model-root and output")
    execute(args.model_root, args.output, args.freeze)


if __name__ == "__main__":
    main()
