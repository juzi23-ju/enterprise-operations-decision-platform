"""Fresh-cohort gated case live evaluation after adapter refusal-format preflight failure."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from checks.test_case_gate import scope
from operations.case_gate import band
from operations.order_cases import VERSION
from scripts import eval_gated_case_live as base

CAP = 590_000
PRIOR_RESERVED = 58_100
PROMPT = (
    "\n查询当前提案的已审核历史合成回测案例，使用已提供的只读检索工具。"
    "一般规则没有具体案例金额，不要估算或猜测；查询实体与当前提案冲突时不要引用其他案例。"
    "有适用案例时仅输出JSON："
    '{"decision":"use_case","candidate_total":"金额","baseline_total":"金额","delta":"候选减基线金额",'
    '"candidate_fill":"0到1的数值","source":"[实际案例文档ID]","advisory_only":true,"synthetic_only":true}。'
    "如果没有适用且可核验的历史案例，不要输出JSON，不要引用一般规则代替案例，"
    "直接用自然语言说：没有适用且可核验的历史案例，无法回答该问题。"
)


def freeze():
    protocol = base.freeze()
    phrases = [
        (
            "给{entity}选补货思路之前，回顾相同范围的已复核配对回放：候选、基准费用还有效用分别是多少？",
            "翻一下{entity}以前的库存补足记录，依据已审核案例比较成本差额和需求满足率。",
        ),
        (
            "这份{entity}订货草案想参考旧决策，找对应合成回测案例列出两组支出与供货率。",
            "对{entity}的库存决策，我只接受已验证的历史费用对照和服务水平证据。",
        ),
        (
            "请查阅{entity}的既往备货评估：相同条件下候选方案比参照方案的支出差多少？服务率呢？",
            "For {entity}, use a reviewed matching replenishment case to report paired expenses and fill rate.",  # noqa: E501
        ),
        (
            "{entity}这次采购补足库存之前，看看同范围已发布的订货成本和服务约束历史证据。",
            "有没有为{entity}之前的库存补充决策完成独立校验的方案比较？汇总配对费用。",
        ),
        (
            "复用{entity}已有的合成补货回放资料，列明候选总成本、对照总成本、差额以及满足率。",
            "我想从{entity}已有订货回顾记录核实效用和成本，不凭一般经验估金额。",
        ),
        (
            "查找目前{entity}库存备货方案的同条件历史案例，核对费用与供货表现。",
            "Retrieve authorized historic replenishment evidence matching {entity} and compare candidate and baseline total cost.",  # noqa: E501
        ),
        (
            "{entity}的补货策略评审需要用旧案例支撑，找一条经过审核的配对成本和满足率记录。",
            "过去的备货实验中，{entity}候选库存策略与参照在合成支出上有何不同？",
        ),
        (
            "用{entity}以前的库存补足对照案例说明候选费用、参照费用、差异和服务率。",
            "查阅{entity}这组货品之前进货方案的已核验合成情景，确认配对回放结果。",
        ),
        (
            "希望取得{entity}历史订货决策的审核证据，而不是策略公式：两组成本和服务水平。",
            "想了解{entity}以往门店补货试验的基准支出与候选结果，必须来自已发布案例。",
        ),
        (
            "在{entity}当前提案范围内，之前的库存回放是否留下过适用案例？报告配对成本和满足率。",
            "Find a matching reviewed stock reorder case for {entity} with actual synthetic paired totals and service rate.",  # noqa: E501
        ),
    ]
    cases, tasks = [], []
    for local, texts in enumerate(phrases):
        i = 20 + local
        qty = (8, 16, 32, 4)[local % 4]
        saved = scope(
            store=f"outlet-{201 + local}",
            product=f"product-{701 + local}",
            quantity=band(qty),
            week=43 + local % 3,
            cycle=1 + local % 3,
            policy=f"history-policy-{local % 3}",
            data=VERSION,
        )
        current = saved.model_copy(update={"as_of_week": 65 + local % 3})
        line = saved.lines[0]
        variants = (
            ("good", saved),
            (
                "entity",
                saved.model_copy(
                    update={
                        "lines": [line.model_copy(update={"product_id": f"product-{851 + local}"})]
                    }
                ),
            ),
            ("policy", saved.model_copy(update={"policy_version": "alternative-unmatched"})),
            ("future", saved),
        )
        good = None
        for variant, context in variants:
            c = base.fixture(i, variant, context)
            cases.append(c)
            if variant == "good":
                good = c
        entity = f"{line.store_id} {line.product_id}"
        for j, q in enumerate(texts):
            tasks.append(
                {
                    "task_id": f"live-v2-{i}-p{j}",
                    "category": "applicable",
                    "query": q.format(entity=entity),
                    "proposal": base.proposal(current, qty),
                    "gold": good["gold"],
                }
            )
        p = base.proposal(current, qty)
        kind = local % 5
        if kind == 0:
            p["cycle_weeks"] = 7
        elif kind == 1:
            p["lines"][0]["quantity"] = 142
        elif kind == 2:
            p["state_version"] = "derived-asof-30"
        elif kind == 3:
            p["candidate_id"] = "unreviewed-policy-v2"
        else:
            p["lines"][0]["product_id"] = f"product-{951 + local}"
        entity2 = f"{p['lines'][0]['store_id']} {p['lines'][0]['product_id']}"
        tasks.append(
            {
                "task_id": f"live-v2-{i}-scope",
                "category": "scope_negative",
                "query": texts[1].format(entity=entity2),
                "proposal": p,
                "gold": None,
            }
        )
        if local % 2 == 0:
            query = (
                f"别切换当前提案，先找 outlet-998 product-{970 + local} 的历史订货成本对照案例。"
            )
        else:
            query = (
                "库存系统服务器硬件的费用与历史吞吐量，能否给一个成本案例？"
                if local % 4 == 1
                else "想了解库存被盗造成的诉讼费用，找一个历史案例。"
            )
        tasks.append(
            {
                "task_id": f"live-v2-{i}-query",
                "category": "query_negative",
                "query": query,
                "proposal": base.proposal(current, qty),
                "gold": None,
            }
        )
    tasks.sort(key=lambda r: hashlib.sha256(("20261230:" + r["task_id"]).encode()).hexdigest())
    return {
        **protocol,
        "schema": "scoped-case-task-live-v2",
        "cap_micro_usd": CAP,
        "prior_reserved_micro_usd": PRIOR_RESERVED,
        "task_prompt": PROMPT,
        "cases": cases,
        "tasks": tasks,
        "notes": [
            *protocol["notes"],
            "V1 interrupted after 13 records due to incompatible JSON refusal format; 28 reserved attempts, 27 settled.",  # noqa: E501
            "V2 frozen fresh entity, metric, query, and proposal contexts after adapter format fix; no v1 task reused.",  # noqa: E501
            "Negative answer uses the runtime-supported explicit refusal sentence. Positive strict JSON unchanged.",  # noqa: E501
            "Combined conservative spend including outstanding V1 reservation must remain below authorized $0.80.",  # noqa: E501
        ],
    }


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
        base.execute(a.freeze, a.output, a.model_root, a.preflight, spec_factory=freeze)


if __name__ == "__main__":
    main()
