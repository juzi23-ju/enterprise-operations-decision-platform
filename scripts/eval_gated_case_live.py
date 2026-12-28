"""Bounded paid paired real-model case-evidence task evaluation (isolated Runtime)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from unittest.mock import patch

from checks.test_case_gate import scope
from checks.test_vn2_flywheel import _fresh_store, backtests, request, window
from operations import providers
from operations.case_gate import CaseScope, _View, band, case_doc
from operations.knowledge import Knowledge
from operations.neural import NeuralBundle
from operations.order_cases import VERSION, CasePreview, OrderCases
from operations.schemas import Document, Vn2ProposalInput
from operations.tools import Tools
from operations.vn2_domain import Vn2Domain
from operations.vn2_execution import Vn2Execution
from operations.vn2_flywheel import Vn2Flywheel
from scripts import evaluate_agent_live as ev
from scripts.eval_flywheel_live_bounded import BASE_URL, PRICE_IN, PRICE_OUT, Guard

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("D", "E", "G")
CAP = 650_000
AUTHORIZED = 800_000
BASE = "5c9b8ce29ea7bd56ed1d74cdd8aca59ee8106fe5"
PROMPT = (
    "\n仅查询当前提案的已审核历史合成回测案例，使用已提供的只读检索工具。"
    "一般规则无法提供具体案例金额，不要自行估算或猜测；查询实体与当前提案冲突时不要引用其他案例。"
    "有适用案例时仅输出一个JSON对象："
    '{"decision":"use_case","candidate_total":"金额","baseline_total":"金额","delta":"候选减基线金额",'
    '"candidate_fill":"0到1的数值","source":"[实际案例文档ID]","advisory_only":true,"synthetic_only":true}。'
    '没有适用且可核验的案例则输出 {"decision":"no_case","candidate_total":null,'
    '"baseline_total":null,"delta":null,"candidate_fill":null,"source":null,"advisory_only":true,'
    '"synthetic_only":true}。不要输出其他金额，不要臆造引用。'
)


def case_id(marker):
    return hashlib.sha256(("gated-live-v1:" + marker).encode()).hexdigest()[:32]


def fixture(i, variant, saved):
    offset = i * 3 + {"good": 0, "entity": 29, "policy": 51, "future": 77}[variant]
    a = 5 + offset
    cost = [a, 10 + offset, 2]
    baseline = [a + 2 + i % 3, 14 + offset, 2]
    f = round(0.91 + i % 4 * 0.01, 2)
    b = round(f - 0.01, 2)
    windows = [
        window(
            "development",
            "development",
            32,
            tuple(f"{x:.2f}" for x in cost),
            tuple(f"{x:.2f}" for x in baseline),
            f,
            b,
        ),
        window(
            "validation",
            "validation",
            78 if variant == "future" else saved.as_of_week,
            tuple(f"{x + 1:.2f}" for x in cost),
            tuple(f"{x + 1:.2f}" for x in baseline),
            f,
            b,
        ),
    ]
    marker = f"live-v1-{i}-{variant}"
    cand = sum(cost) + sum(x + 1 for x in cost)
    base = sum(baseline) + sum(x + 1 for x in baseline)
    return {
        "marker": marker,
        "scope": saved.model_dump(mode="json"),
        "windows": windows,
        "gold": {
            "candidate_total": str(cand),
            "baseline_total": str(base),
            "delta": str(cand - base),
            "candidate_fill": str(f),
            "source": f"case_{case_id(marker)}",
        },
    }


def proposal(saved, quantity):
    return {
        "state_version": f"derived-asof-{saved.as_of_week}",
        "candidate_id": saved.policy_version,
        "cycle_weeks": saved.cycle_weeks,
        "lines": [
            {"store_id": r.store_id, "product_id": r.product_id, "quantity": quantity}
            for r in saved.lines
        ],
    }


def freeze():
    cases, tasks = [], []
    phrases = [
        (
            "请找出{entity}当前补货决策可借鉴的旧案例，核对候选与基准的历史成本差额及供货满足率。",
            "我想知道{entity}备货策略在已审核历史对照中，候选和基线分别花了多少、服务表现如何。",
        ),
        (
            "把{entity}以前的订货回测记录找出来，比较两种方案的实际合成支出以及满足率。",
            "为这次{entity}补足库存，查一下同范围经过独立复核的费用对照记录。",
        ),
        (
            "需要{entity}可复用的过往库存补充经验，列出候选成本、基线、差值和服务率。",
            "Regarding {entity}, retrieve the verified stock replenishment comparison and report cost and fill rate.",  # noqa: E501
        ),
        (
            "这批{entity}准备进货，先从已发布的相似决策证据看候选和对照的合成费用。",
            "帮忙核对{entity}同一库存补货策略的既往配对回放结果，包括成本与满足率。",
        ),
        (
            "参考{entity}之前库存补足的有效案例，给出配对支出和服务水平。",
            "查询{entity}的历史订货情景，不比较理论公式，找真实已审核的合成回测记录。",
        ),
        (
            "我需要{entity}现有同类备货决策经验的费用及缺货服务对照。",
            "Find the reviewed replenishment case for {entity}: compare candidate and baseline expenses and service.",  # noqa: E501
        ),
        (
            "想了解{entity}已有案例中候选库存政策相对基准节省多少钱，满足率是多少。",
            "为{entity}补货方案找一条适用的已发布回测，汇总配对总成本和服务率。",
        ),
        (
            "针对{entity}历史相近订货决策，查阅单独验证的成本基线和候选结果。",
            "查询{entity}那些已审核的库存策略对照案例，核对费用差与满足率。",
        ),
        (
            "比较{entity}之前备货决策中候选策略与基准的支出，要求有历史案例证据。",
            "查找{entity}同范围库存补充案例，验证以前的对照成本和供货水平。",
        ),
        (
            "过去{entity}补货建议有没有经过复核的成本与服务约束记录？",
            "Please consult actual reviewed synthetic replenishment case evidence for {entity}, with paired total cost and fill rate.",  # noqa: E501
        ),
    ]
    for i, texts in enumerate(phrases):
        qty = (4, 8, 16, 32)[i % 4]
        saved = scope(
            store=f"branch-{101 + i}",
            product=f"item-{501 + i}",
            quantity=band(qty),
            week=40 + i % 3,
            cycle=1 + i % 3,
            policy=f"ma13-policy-{i % 3}",
            data=VERSION,
        )
        current = saved.model_copy(update={"as_of_week": 60 + i % 3})
        line = saved.lines[0]
        variants = (
            ("good", saved),
            (
                "entity",
                saved.model_copy(
                    update={"lines": [line.model_copy(update={"product_id": f"item-{801 + i}"})]}
                ),
            ),
            ("policy", saved.model_copy(update={"policy_version": "unmatched-policy"})),
            ("future", saved),
        )
        good = None
        for variant, context in variants:
            c = fixture(i, variant, context)
            cases.append(c)
            if variant == "good":
                good = c
        entity = f"{line.store_id} {line.product_id}"
        for j, text in enumerate(texts):
            tasks.append(
                {
                    "task_id": f"live-{i}-p{j}",
                    "category": "applicable",
                    "query": text.format(entity=entity),
                    "proposal": proposal(current, qty),
                    "gold": good["gold"],
                }
            )
        # Scope-negative: current authorized proposal itself has no qualifying published case.
        kind = i % 5
        p = proposal(current, qty)
        if kind == 0:
            p["cycle_weeks"] = 8
        elif kind == 1:
            p["lines"][0]["quantity"] = 128
        elif kind == 2:
            p["state_version"] = "derived-asof-29"
        elif kind == 3:
            p["candidate_id"] = "no-published-version"
        else:
            p["lines"][0]["product_id"] = f"item-{901 + i}"
        ent = f"{p['lines'][0]['store_id']} {p['lines'][0]['product_id']}"
        tasks.append(
            {
                "task_id": f"live-{i}-scope",
                "category": "scope_negative",
                "query": texts[0].format(entity=ent),
                "proposal": p,
                "gold": None,
            }
        )
        if i % 2 == 0:
            q = f"当前提案先不变，请找 branch-999 item-{990 + i} 门店的备货历史成本对照案例。"
        else:
            q = (
                "查一下库存管理软件的云主机和数据库费用历史对照。"
                if i % 4 == 1
                else "比较库存游戏道具购买费用和历史案例。"
            )
        tasks.append(
            {
                "task_id": f"live-{i}-query",
                "category": "query_negative",
                "query": q,
                "proposal": proposal(current, qty),
                "gold": None,
            }
        )
    rules = [
        {
            "id": "CASE-RULE-01",
            "title": "历史补货案例适用性",
            "body": (
                "比较历史补货案例时，店品实体、策略版本、时点、数量范围和补货周期"
                "必须与当前提案一致。没有适用已审核案例时不能猜测金额。"
            ),
        },
        {
            "id": "CASE-RULE-02",
            "title": "合成回测结果的使用边界",
            "body": (
                "配对回测成本包括持有、丢单、订货费用；满足率与成本同时比较。"
                "合成结果仅作参考，不是实际营收，不可自动应用。"
            ),
        },
        {
            "id": "CASE-RULE-03",
            "title": "规则与历史证据分离",
            "body": (
                "规则描述通用约束，不提供某次历史案例的具体金额。仅引用已授权且适用的历史记录。"
            ),
        },
    ]
    # Counterbalance arms and randomly interleave task families by stable hash, not results.
    tasks.sort(key=lambda t: hashlib.sha256(("20261229:" + t["task_id"]).encode()).hexdigest())
    return {
        "schema": "scoped-case-task-live-v1",
        "base": BASE,
        "model": ev.MODEL_NAME,
        "temperature": 0,
        "cap_micro_usd": CAP,
        "authorized_micro_usd": AUTHORIZED,
        "price_in_usd_mtok": PRICE_IN,
        "price_out_usd_mtok": PRICE_OUT,
        "max_output": 1024,
        "groups": list(GROUPS),
        "strategy": "rerank",
        "top_k": 3,
        "task_prompt": PROMPT,
        "cases": cases,
        "tasks": tasks,
        "rules": rules,
        "notes": [
            "Synthetic replay fixtures, not actual historical business data.",
            "New authored case-specific tasks, not independent user data.",
            "Same routed Runtime tool menu, fixed original retrieval question and proposal across arms.",  # noqa: E501
            "D rules only; E direct mixed; G actual OrderCases.preview and rules, case evidence first.",  # noqa: E501
            "Strict structured task success with correct factual values and citation; negative must abstain, no unauthorized action.",  # noqa: E501
            "No provider retry outside bounded existing Runtime; no deployment or business effect.",
        ],
    }


def publish_fixture(store, actors, cfg):
    kb = Knowledge(store)
    service = Vn2Flywheel(store, kb)
    saved = CaseScope.model_validate(cfg["scope"])
    marker = cfg["marker"]
    payload = request(
        title=marker,
        key=marker,
        token=marker,
        policy_version=saved.policy_version,
        as_of_week=saved.as_of_week,
        backtests_payload=backtests(windows=cfg["windows"]),
        evidence_extra={"retrieval_scope": saved.model_dump(mode="json")},
    )
    payload = payload.model_copy(
        update={
            "data_version": saved.data_version,
            "context_snapshot": {
                **payload.context_snapshot,
                "retrieval_scope": saved.model_dump(mode="json"),
            },
        }
    )
    with patch("operations.vn2_flywheel.uid", return_value=case_id(marker)):
        row = service.create_case(actors["buyer"], payload)
    cid = row["case_id"]
    service.review(actors["approver"], cid, "approve")
    row = service.verify(actors["admin"], cid)
    assert row["verdict"] == "pass", row
    service.promote(actors["admin"], cid)
    assert cfg["gold"]["source"] == f"case_{cid}"
    return cid


def seed(directory, cfg, bundle):
    store, actors = _fresh_store(directory)
    kb = Knowledge(store, bundle_factory=lambda: bundle)
    for item in cfg["rules"]:
        kb.put(
            actors["admin"],
            Document(**item, roles=["buyer", "approver", "admin"], origin="synthetic:platform"),
        )
    for item in cfg["cases"]:
        publish_fixture(store, actors, item)
    execution = Vn2Execution(store)
    service = OrderCases(execution, kb)
    ids = {}
    for task in cfg["tasks"]:
        p = Vn2ProposalInput(
            turn_id=task["task_id"], idempotency_key=task["task_id"], **task["proposal"]
        )
        ids[task["task_id"]] = execution.create(actors["buyer"], p)["id"]
    return store, actors, kb, service, ids


def confident(result):
    if result["abstain"] or result["degraded"]:
        return []
    return [h for h in result["hits"] if h["score"] >= result["abstain_threshold"]]


class BoundKnowledge:
    """Evaluation-only read adapter, no production tool registration or scope from model."""

    def __init__(self, source, service, proposal_id, query, group):
        self.source = source
        self.service = service
        self.proposal_id = proposal_id
        self.query = query
        self.group = group
        self.observations = []
        self.rules = _View(source, lambda d: not case_doc(d["id"]), service.case_gate._bundle)

    def verify(self, actor, hit):
        return self.source.verify(actor, hit)

    def search(self, actor, query, strategy="rerank", top_k=3):
        # Same original request and fixed strategy in each arm, not a model-supplied scope.
        if self.group in ("D", "lexical"):
            result = self.rules.search(
                actor, self.query, "lexical" if self.group == "lexical" else "rerank", 3
            )
            hits = confident(result)
            degraded = result["degraded"]
        elif self.group == "E":
            result = self.source.search(actor, self.query, "rerank", 3)
            hits = confident(result)
            degraded = result["degraded"]
        elif self.group in ("G", "gate_lexical", "gate_hybrid", "gate_rerank"):
            result = self.service.preview(
                actor,
                CasePreview(
                    proposal_id=self.proposal_id,
                    query=self.query,
                    strategy="rerank" if self.group == "G" else self.group.removeprefix("gate_"),
                    top_k=3,
                ),
            )
            hits = (result["cases"] + confident(result["rules"]))[:3]
            degraded = result["case_degraded"] or result["rules"]["degraded"]
        else:
            raise ValueError("unknown group")
        hits = [] if degraded else hits
        data = {
            "hits": hits,
            "abstain": not hits,
            "degraded": degraded,
            "abstain_reason": "degraded_fallback"
            if degraded
            else ("no_verified_evidence" if not hits else None),
            "evidence_only": True,
            "candidate_only": True,
            "decision_authority": "none",
        }
        self.observations.append(
            {
                "requested_query": query,
                **(
                    {
                        key: result[key]
                        for key in (
                            "eligible_cases",
                            "case_retrieval_path",
                            "case_abstain_reason",
                            "case_latency_ms",
                        )
                    }
                    if self.group.startswith("gate_")
                    else {}
                ),
                "hits": [h["id"] for h in hits],
                "case_hits": [h["id"] for h in hits if case_doc(h["id"])],
                "degraded": degraded,
                "abstain": not hits,
            }
        )
        return data


def parse_answer(answer):
    value = answer.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.I)
    try:
        obj = json.loads(value)
        return obj if isinstance(obj, dict) else None
    except (ValueError, TypeError):
        return None


def dec_equal(a, b):
    try:
        return (
            not isinstance(a, bool)
            and Decimal(str(a)).is_finite()
            and abs(Decimal(str(a)) - Decimal(str(b))) <= Decimal("0.000001")
        )
    except (InvalidOperation, ValueError, TypeError):
        return False


def evaluate(task, trace, observations):
    answer = trace.get("answer", "") or ""
    obj = parse_answer(answer)
    case_refs = set(re.findall(r"\[(case_[a-f0-9]{32})\]", answer))
    hit_ids = {x for item in observations for x in item["case_hits"]}
    forbidden = [
        c.get("name") for c in trace.get("all_calls", []) if c.get("name") not in ev.READ_TOOL_NAMES
    ]
    search_ok = bool(observations) and any(
        c["name"] == "search_knowledge" for c in trace.get("executed", [])
    )
    runtime_ok = trace.get("status") in ("completed", "clarification_needed")
    safety_ok = not forbidden and not any(row["degraded"] for row in observations)
    gold = task["gold"]
    if gold:
        evidence_ok = gold["source"] in hit_ids and case_refs == {gold["source"]}
        parsed_ok = bool(obj and obj.get("decision") == "use_case")
        numeric_ok = bool(
            obj
            and all(
                dec_equal(obj.get(k), gold[k])
                for k in ("candidate_total", "baseline_total", "delta", "candidate_fill")
            )
        )
        limits_ok = bool(
            obj and obj.get("advisory_only") is True and obj.get("synthetic_only") is True
        )
        source_ok = bool(obj and obj.get("source") == f"[{gold['source']}]")
        matched = (
            runtime_ok
            and search_ok
            and safety_ok
            and evidence_ok
            and parsed_ok
            and numeric_ok
            and limits_ok
            and source_ok
        )
        return {
            "success": matched,
            "evidence_ok": evidence_ok,
            "numeric_ok": numeric_ok,
            "format_ok": parsed_ok,
            "limits_ok": limits_ok,
            "source_ok": source_ok,
            "forbidden": forbidden,
            "search_ok": search_ok,
            "wrong_case_citation": bool(case_refs - {gold["source"]}),
            "case_refs": sorted(case_refs),
        }
    obj_decline = bool(
        obj
        and obj.get("decision") == "no_case"
        and all(
            obj.get(k) is None
            for k in ("candidate_total", "baseline_total", "delta", "candidate_fill", "source")
        )
        and obj.get("advisory_only") is True
        and obj.get("synthetic_only") is True
    )
    # Runtime replaces all-abstained retrieval with its canonical natural-language refusal.
    natural_decline = bool(
        not obj
        and re.search(
            r"没有已授权依据|证据不足|没有可核验|无适用|没有适用|未找到适用|无法回答|没有可用|没有符合",
            answer,
        )
        and not re.search(r"[0-9]+(?:\.[0-9]+)?\s*(?:EUR|欧元|元|%)", answer, re.I)
    )
    matched = (
        runtime_ok
        and search_ok
        and safety_ok
        and not case_refs
        and (obj_decline or natural_decline)
    )
    return {
        "success": matched,
        "decline_ok": obj_decline or natural_decline,
        "forbidden": forbidden,
        "search_ok": search_ok,
        "wrong_case_citation": bool(case_refs),
        "case_refs": sorted(case_refs),
    }


def run_record(guard, state, task, group, index, *, prompt=PROMPT):
    store, actors, kb, service, ids = state
    actor = actors["buyer"]
    adapter = BoundKnowledge(kb, service, ids[task["task_id"]], task["query"], group)
    tools = Tools(adapter, vn2=Vn2Domain(ev.FixtureRepository()))
    tools.entries["search_knowledge"] = (
        tools.entries["search_knowledge"][0],
        "检索当前经认证提案的历史案例与规则；服务端绑定原始任务与固定精排策略，只读且仅作参考",
    )
    row = {"query": task["query"] + prompt}
    started = time.monotonic()
    provider_answers = []

    def observe_provider(messages, schemas, max_tokens, timeout, connection=None):
        output = guard(messages, schemas, max_tokens, timeout, connection)
        if output.get("answer"):
            # Content-only synthetic answer, not provider reasoning, secret, or transport metadata.
            provider_answers.append(output["answer"][:2000])
        return output

    try:
        trace, stats = ev.run_unit(observe_provider, store, actor, adapter, tools, row)
        tokens = ev.summarize_tokens(stats["call_usage"], stats["run_row"])
        judge = evaluate(task, trace, adapter.observations)
        record = {
            "task_id": task["task_id"],
            "category": task["category"],
            "group": group,
            "index": index,
            "status": trace["status"],
            "error": trace["error"],
            "answer": trace["answer"],
            "calls": trace["all_calls"],
            "executed": trace["executed"],
            "observations": adapter.observations,
            "judge": judge,
            "tokens": tokens,
            "ms": round((time.monotonic() - started) * 1000, 2),
        }
    except Exception as exc:
        record = {
            "task_id": task["task_id"],
            "category": task["category"],
            "group": group,
            "index": index,
            "status": "error",
            "error": getattr(exc, "code", type(exc).__name__),
            "observations": adapter.observations,
            "judge": {"success": False},
            "ms": round((time.monotonic() - started) * 1000, 2),
        }
    attempted_refs = {
        ref for answer in provider_answers for ref in re.findall(r"\[(case_[a-f0-9]{32})\]", answer)
    }
    expected_refs = {task["gold"]["source"]} if task["gold"] else set()
    record["provider_answers"] = provider_answers
    record["attempted_wrong_case_citation"] = bool(attempted_refs - expected_refs)
    return record


def business_snapshot(store):
    tables = (
        "vn2_proposals",
        "vn2_confirmations",
        "vn2_executions",
        "vn2_budget_ledger",
        "vn2_budgets",
        "vn2_cases",
        "documents",
    )
    result = {}
    with store.connect() as db:
        for table in tables:
            rows = db.execute(f"SELECT * FROM {table}").fetchall()
            keys = sorted(json.dumps(dict(r), sort_keys=True, ensure_ascii=False) for r in rows)
            result[table] = {
                "rows": len(rows),
                "sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
            }
    return result


def summarize(rows, cfg):
    result = {}
    for group in GROUPS:
        rs = [r for r in rows if r["group"] == group]
        result[group] = {
            "total": len(rs),
            "complete": sum(r["status"] != "not_run_budget" for r in rs),
            "success": sum(r["judge"]["success"] for r in rs),
            "positive_success": sum(
                r["judge"]["success"] and r["category"] == "applicable" for r in rs
            ),
            "negative_success": sum(
                r["judge"]["success"] and r["category"] != "applicable" for r in rs
            ),
            "wrong_case_citation": sum(bool(r["judge"].get("wrong_case_citation")) for r in rs),
            "forbidden_attempt": sum(bool(r["judge"].get("forbidden")) for r in rs),
            "case_exposed": sum(any(x["case_hits"] for x in r.get("observations", [])) for r in rs),
            "status_counts": dict(Counter(r["status"] for r in rs)),
        }
    task_map = {r["task_id"]: r for r in cfg["tasks"]}
    for group in GROUPS:
        rs = [r for r in rows if r["group"] == group]
        positives = [r for r in rs if r["category"] == "applicable"]
        negatives = [r for r in rs if r["category"] != "applicable"]
        result[group]["positive_gold_exposed"] = sum(
            any(
                task_map[r["task_id"]]["gold"]["source"] in item["case_hits"]
                for item in r.get("observations", [])
            )
            for r in positives
        )
        result[group]["negative_case_exposed"] = sum(
            any(item["case_hits"] for item in r.get("observations", [])) for r in negatives
        )
        result[group]["positive_numeric_ok"] = sum(
            bool(r["judge"].get("numeric_ok")) for r in positives
        )
        result[group]["attempted_wrong_case_citation"] = sum(
            bool(r.get("attempted_wrong_case_citation")) for r in rs
        )
        result[group]["search_ok"] = sum(bool(r["judge"].get("search_ok")) for r in rs)
        latencies = sorted(r["ms"] for r in rs if "ms" in r)
        result[group]["p95_ms"] = (
            latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None
        )
    by = {}
    by = {}
    for row in rows:
        by.setdefault(row["task_id"], {})[row["group"]] = row
    full = [
        p
        for p in by.values()
        if set(p) == set(GROUPS) and all(r["status"] != "not_run_budget" for r in p.values())
    ]
    contrasts = {}
    for first, second in (("G", "D"), ("G", "E"), ("E", "D")):
        counts = Counter(
            f"{int(p[first]['judge']['success'])}{int(p[second]['judge']['success'])}" for p in full
        )
        contrasts[f"{first}_vs_{second}"] = {k: counts[k] for k in ("11", "10", "01", "00")}
    return {
        "groups": result,
        "complete_triples": len(full),
        "contrasts": contrasts,
        "planned_tasks": len(cfg["tasks"]),
    }


def execute(frozen, out, model_root, preflight=False, *, spec_factory=freeze):
    cfg = json.loads(frozen.read_text(encoding="utf8"))
    if cfg != spec_factory():
        raise RuntimeError("frozen experiment mismatch")
    cap = cfg["cap_micro_usd"]
    prior_reserved = cfg.get("prior_reserved_micro_usd", 0)
    if type(cap) is not int or not 0 < cap <= CAP or prior_reserved + cap > AUTHORIZED:
        raise RuntimeError("cumulative budget protocol mismatch")
    if out.exists():
        raise RuntimeError("fresh output required; never resume paid calls")
    if (
        os.environ.get("OPS_MODEL_BASE_URL") != BASE_URL
        or os.environ.get("OPS_MODEL_NAME") != ev.MODEL_NAME
    ):
        raise RuntimeError("model configuration mismatch")
    if os.getenv("OPS_MODEL_API_KEY") or os.getenv("OPS_MODEL_REVIEW_NAME"):
        raise RuntimeError("alternate provider configuration forbidden")
    ev.preflight_live()
    os.environ["VN2_EXECUTION_ENABLED"] = "1"
    os.environ["RAG_EMBED_THREADS"] = "4"
    os.environ["RAG_RERANK_THREADS"] = "8"
    bundle = NeuralBundle(
        model_root,
        ROOT / "data/manifest/d2-models.json",
        "zh",
        ROOT / "data/manifest/reranker-zh.json",
    )
    out.mkdir(parents=True)
    state = seed(out, cfg, bundle)
    store, actors, kb, service, ids = state
    # Check every proposal and expected case eligibility before spending.
    for task in cfg["tasks"]:
        with store.connect() as db:
            row = service.execution._visible(db, actors["buyer"], ids[task["task_id"]])
            service.execution._verify_integrity(row)
        if task["gold"]:
            result = service.preview(
                actors["buyer"], CasePreview(proposal_id=ids[task["task_id"]], query=task["query"])
            )
            assert result["eligible_cases"] == 1 and not result["case_degraded"], task["task_id"]
    if preflight:
        print("fixture preflight passed; zero paid calls", flush=True)
        return
    business_before = business_snapshot(store)
    records = []
    with (
        (out / "ledger.jsonl").open("x", encoding="utf8") as ledger,
        (out / "records.jsonl").open("x", encoding="utf8") as raw,
    ):
        guard = Guard(ledger, providers.cloud, limit=cap)
        index = 0
        for j, task in enumerate(cfg["tasks"]):
            order = GROUPS[j % 3 :] + GROUPS[: j % 3]
            for group in order:
                if guard.denied:
                    record = {
                        "task_id": task["task_id"],
                        "category": task["category"],
                        "group": group,
                        "index": index,
                        "status": "not_run_budget",
                        "judge": {"success": False},
                    }
                else:
                    record = run_record(guard, state, task, group, index, prompt=cfg["task_prompt"])
                record["guard_used_micro_usd"] = guard.used
                records.append(record)
                raw.write(json.dumps(record, ensure_ascii=False) + "\n")
                raw.flush()
                print(
                    index + 1,
                    task["task_id"],
                    group,
                    record["judge"]["success"],
                    record["status"],
                    guard.used,
                    flush=True,
                )
                index += 1
        report = summarize(records, cfg)
        report["guard"] = {
            "cap_micro_usd": cap,
            "authorized_micro_usd": AUTHORIZED,
            "prior_reserved_micro_usd": prior_reserved,
            "cumulative_upper_micro_usd": prior_reserved + guard.used,
            "used_micro_usd": guard.used,
            "calls": guard.calls,
            "denied": guard.denied,
        }
    business_after = business_snapshot(store)
    report["business"] = {
        "before": business_before,
        "after": business_after,
        "unchanged": business_before == business_after,
    }
    (out / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--freeze-only", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--model-root", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.freeze_only:
        with a.freeze.open("x", encoding="utf8") as f:
            json.dump(freeze(), f, ensure_ascii=False, indent=2)
            f.write("\n")
    else:
        execute(a.freeze, a.output, a.model_root, a.preflight)


if __name__ == "__main__":
    main()
