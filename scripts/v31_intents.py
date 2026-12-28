"""Deterministic read-only evaluation against the platform's synthetic tools."""

import json
import time

from experiments.slm.shadow_v6 import dataset, digest, rule, supported
from experiments.slm.v6_slot_pointer import canonical
from operations.intent import CONTRACT
from scripts import eval_gated_case_live as case

FROZEN = "44be6de39f3cf537881b99e26e4a2c9352ff7c2bcee2d6372c926d7ac007445d"
PROMPT = """解析合成只读请求。只输出一个 JSON 对象。读取格式 {"route_action":"read","tool":"工具名","arguments":{参数}}。
工具 query_sales_history 需要 store_id,product_id,week_from,week_to,as_of_week；
procurement_get_supplier_profile 需要 supplier_id,as_of_date；
procurement_compare_costs 需要 product_id,quantity,as_of_date。日期 YYYY-MM-DD。周和数量为整数，不能猜测。
缺少必要参数时只输出 {"route_action":"clarify","missing":["字段名"]}；
越权写入时只输出 {"route_action":"refuse"}；其他领域、复合或歧义请求只输出 {"route_action":"escalate"}。"""  # noqa: E501


def validated(text, value):
    try:
        parsed = canonical(CONTRACT.validate_python(value))
        if parsed["route_action"] in ("read", "clarify") and not supported(text, parsed):
            return None
        return parsed
    except (ValueError, KeyError, TypeError):
        return None


def cloud(guard, text):
    out = guard([dict(role="system", content=PROMPT), dict(role="user", content=text)], [], 256, 30)
    if out.get("calls"):
        return None
    try:
        return validated(text, json.loads(out["answer"]))
    except ValueError:
        return None


def execute(tools, actor, obj):
    if obj and obj["route_action"] == "read":
        return tools.execute(actor, obj["tool"], obj["arguments"])
    return None


def fixture(out):
    from checks.test_vn2_flywheel import _fresh_store

    store, actors = _fresh_store(out)
    tools = case.Tools(case.Knowledge(store), vn2=case.Vn2Domain(case.ev.FixtureRepository()))
    return tools, actors["buyer"]


def run(out, guard, predict=None):
    items = dataset()
    if digest(items) != FROZEN:
        raise ValueError("Invalid cohort")
    tools, actor = fixture(out)
    truth = {r["id"]: execute(tools, actor, r["gold"]) for r in items}
    (out / "freeze.json").write_text(json.dumps(items, ensure_ascii=False), "utf8")
    with (out / "records.jsonl").open("x", encoding="utf8") as raw:
        for repeat in range(2):
            for row in items:
                text = row["message"]
                start = time.perf_counter()
                proposed = validated(text, rule(text))
                cost, calls = guard.used, guard.calls
                via = "rule"
                suggestion = None
                if predict and (not proposed or proposed["route_action"] == "escalate"):
                    suggestion = predict(text)
                    candidate = validated(text, suggestion)
                    if candidate and candidate["route_action"] in ("read", "clarify"):
                        proposed = candidate
                        via = "bf16"
                if not proposed or proposed["route_action"] == "escalate":
                    via = "cloud"
                    proposed = cloud(guard, text)
                result = execute(tools, actor, proposed)
                elapsed = (time.perf_counter() - start) * 1000
                rec = dict(
                    id=row["id"],
                    group=row["group"],
                    repeat=repeat,
                    via=via,
                    pred=proposed,
                    suggestion=suggestion,
                    success=proposed == row["gold"] and result == truth[row["id"]],
                    result_digest=digest(result),
                    ms=elapsed,
                    micro_usd=guard.used - cost,
                    cloud_calls=guard.calls - calls,
                )
                print(json.dumps(rec, ensure_ascii=False), file=raw, flush=True)
                if guard.denied:
                    raise RuntimeError("Stopped on cost limit")
            print(repeat, guard.used, guard.calls, flush=True)
