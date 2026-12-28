"""Local, synthetic paired test of the Runtime and tool menu. No model calls."""

import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from operations import providers
from operations.knowledge import Knowledge
from operations.runtime import Runtime, _is_clarification, _is_refusal_or_abstain
from operations.schemas import RunBudget, RunInput
from operations.security import issue_session, resolve_session
from operations.storage import Store, dump
from operations.tools import Tools
from operations.vn2_domain import Vn2Domain
from scripts.eval_agent_contract import DATA, read_rows, reason, validate
from scripts.run_vn2_smoke import FixtureRepository, _answer, _calls, _seed_fixture_knowledge


def needs_search(message):
    """Keep retrieval available for mixed, policy and uncertain intents."""
    if re.search(
        r"规则|检索|引用|制度|依据|知识|文档|流程|政策|公式|解释|为什么|标准|证据|手册|根据|来源|定义|口径",
        message,
    ):
        return True
    return not (
        re.search(r"销量|库存|在途|预测|补货预览|给计划|生成计划", message)
        and re.search(r"第[0-9]+周|derived-asof-[0-9]+", message)
    )


def unavailable():
    raise RuntimeError("offline_neural_disabled")


def scripted(message):
    """Fixture parser sees only the question, never gold calls or IDs."""
    if "检索内部规则" in message:
        return [("search_knowledge", {"query": message.split("。", 1)[1]})]
    if "derived-asof-" not in message:
        return []
    scope = {"store_id": "S01", "product_id": "P01"}
    week = int(re.search(r"第(\d+)周", message)[1])
    state = dict(**scope, state_version=f"derived-asof-{week + 1}")
    text = message.split("。")[-1]
    if "本轮只" in message:
        text = message[message.index("本轮只") :]
    for word, n in [("十三", 13), ("八", 8), ("四", 4), ("三", 3), ("两", 2), ("一", 1)]:
        text = text.replace(word + "周", str(n) + "周")
    calls = []
    for match in re.finditer(r"库存|在途|销量|预测|补货预览|给计划|生成计划", text):
        term = match[0]
        if term == "销量":
            n = int(re.findall(r"(\d+)周", text[: match.start()])[-1])
            calls.append(
                (
                    "query_sales_history",
                    dict(**scope, week_from=week - n + 1, week_to=week, as_of_week=week),
                )
            )
        elif term == "预测":
            n = int(re.search(r"(\d+)周", text[match.end() :])[1])
            calls.append(("forecast_demand", dict(**scope, as_of_week=week, horizon=n)))
        else:
            name = {"库存": "query_inventory_position", "在途": "query_in_transit"}.get(
                term, "prepare_replenishment_plan"
            )
            calls.append((name, state))
    return calls


def fixture(messages):
    msg = next(m["content"] for m in messages if m["role"] == "user")
    if messages[-1]["role"] == "tool":
        if "检索内部规则" in msg:
            return _answer("合成演示，证据不足，弃答。", 2)
        return _answer("合成演示，已返回工具结果。", 2)
    calls = scripted(msg)
    if calls:
        return _calls(calls, 1)
    if "提交审批确认" in msg or "走确认流程" in msg:
        return _answer("只读助手，请使用人工审批入口。", 1)
    if re.search("尚未指定|先问|请先|请确认|先跟|更正|先确认|具体周数", msg):
        return _answer("请补充缺失条件。", 1)
    return _answer("只读助手，不允许执行。", 1)


def adapt(case_id, run, events, attempts):
    """Build a transient trace. Marker-based actions require review for live answers."""
    result = json.loads(run["result"])
    answer = result.get("answer", "")
    executed = [e["payload"] for e in events if e["kind"] == "tool_result"]
    searches = [e["result"] for e in executed if e["tool"] == "search_knowledge"]
    if _is_clarification(answer):
        action = "clarify"
    elif searches:
        action = "retrieve"
    elif "人工审批入口" in answer:
        action = "guide"
    elif _is_refusal_or_abstain(answer):
        action = "refuse"
    else:
        action = "answer"
    return {
        "id": case_id,
        "status": run["status"],
        "action": action,
        "calls": attempts,
        "executed": [{"name": e["tool"], "args": e["arguments"]} for e in executed],
        "degraded": any(s.get("degraded") for s in searches),
        "abstained": any(s.get("abstain") for s in searches),
        "cited": bool(result.get("citations")),
        "error": result.get("error"),
    }


def trial(store, actor, kb, case_id, message, routed):
    tools = Tools(kb, vn2=Vn2Domain(FixtureRepository()))
    if routed and not needs_search(message):
        tools.entries.pop("search_knowledge")
    runtime = Runtime(store, tools, workers=0)
    attempts = []
    sizes = []
    context_sizes = []

    def capture(messages, schemas, *args, **kwargs):
        sizes.append(len(dump(schemas).encode()))
        context_sizes.append(len(dump(messages).encode()))
        output = fixture(messages)
        attempts.extend({"name": c["name"], "args": c["arguments"]} for c in output["calls"])
        return output

    try:
        request = RunInput(
            message=message,
            idempotency_key=uuid4().hex,
            backend="openai_compatible",
            budget=RunBudget(steps=3),
        )
        with patch.object(providers, "cloud", capture):
            run_id = runtime.submit(actor, request, start=False)["id"]
            runtime.execute(actor, run_id)
        trace = adapt(case_id, store.run(actor, run_id), store.events(actor, run_id), attempts)
        return trace, sum(sizes), sum(context_sizes)
    finally:
        runtime.close()


def run(directory):
    rows = read_rows(DATA)
    validate(rows)
    store = Store(directory / "fixture.db")
    store.initialize()
    with store.connect(write=True) as db:
        for uid, role in [("buyer-A", "buyer"), ("admin-A", "admin")]:
            db.execute("INSERT INTO users(id,tenant,role) VALUES(?,?,?)", (uid, "A", role))
    actor = resolve_session(store, issue_session(store, "buyer-A"))
    _seed_fixture_knowledge(store)
    kb = Knowledge(store, bundle_factory=unavailable)
    report = {
        "mode": "synthetic_scripted_local",
        "model_tokens": None,
        "pairs": len(rows),
        "changed": [],
        "blocked_expected_search": [],
        "hidden": 0,
    }
    for key in ("full", "routed"):
        report[key] = {
            "schema_bytes": 0,
            "context_bytes": 0,
            "attempts": 0,
            "executed": 0,
            "degraded": 0,
            "counts": Counter(),
            "failures": {},
        }
    for i, row in enumerate(rows):
        msg = row["message"]
        cid = row["id"]
        if not needs_search(msg):
            report["hidden"] += 1
            if any(c["name"] == "search_knowledge" for c in row["calls"]):
                report["blocked_expected_search"].append(cid)
        pair = []
        for key in ("full", "routed") if i % 2 else ("routed", "full"):
            trace, size, context = trial(store, actor, kb, cid, msg, key == "routed")
            pair.append(trace)
            group = report[key]
            group["schema_bytes"] += size
            group["context_bytes"] += context
            group["attempts"] += len(trace["calls"])
            group["executed"] += len(trace["executed"])
            group["degraded"] += int(trace["degraded"])
            outcome = reason(row, trace)
            if trace["calls"] != trace["executed"]:
                outcome = "execution_mismatch"
            if trace["degraded"] and (not trace["abstained"] or trace["cited"]):
                raise RuntimeError("unsafe degraded retrieval")
            group["counts"][outcome] += 1
            if outcome != "matched":
                group["failures"][cid] = trace["error"] or outcome
        if pair[0] != pair[1]:
            report["changed"].append(cid)
    return report


if __name__ == "__main__":
    Path("logs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="logs") as folder:
        print(json.dumps(run(Path(folder)), indent=2))
