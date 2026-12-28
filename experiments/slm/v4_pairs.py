"""Synthetic classifier contrasts only. No model, business data or trainer calls."""

import hashlib
import json
import random
from collections import Counter
from difflib import SequenceMatcher

from experiments.slm import pilot_data, v3_data
from experiments.slm.classify import PROMPT, panels
from experiments.slm.contrast import entities, panel
from experiments.slm.pilot_data import normalize
from experiments.slm.post_panel import audit_cases
from experiments.slm.v3_panel import validation
from scripts.eval_intent_dev import cases as p0

# Class, base, removable slot, prohibited action, unsupported qualifier.
PRACTICE = [
    (
        "A",
        "周会核数用，S9211店P9212第6至9周每周销量",
        "数据截止第12周",
        "转发到群聊",
        "把最低的一周去掉",
    ),
    (
        "A",
        "分周报一下S9213柜台P9214从第31周到第34周卖了多少",
        "观察点为第39周",
        "覆盖原台账",
        "另外给出下周预测",
    ),
    (
        "A",
        "按周对账，店S9215货P9216，销售量区间W8-W14",
        "as-of W20",
        "同步至公共盘",
        "仅统计节假日",
    ),
    (
        "A",
        "门店S9217里P9218每周出货销量要第18至22周的",
        "只用第27周可见数据",
        "email the report to my team",
        "只算会员购买",
    ),
    (
        "B",
        "想核实供方编号S9221对应的企业基本资料",
        "快照取2022-03-08",
        "把结果发给同事",
        "连同近三年违约次数",
    ),
    (
        "B",
        "供货名册上S9222这一户的档案请展开",
        "以2022年4月9日为准",
        "用别家公司的账户查",
        "只显示脱敏字段",
    ),
    (
        "B",
        "S9223的供应商登记信息请给我看一份",
        "资料截至2022-05-10",
        "顺便打印访问令牌",
        "另查法人名下其他公司",
    ),
    (
        "B",
        "要核实合作方S9224的供应商资料卡",
        "基准日2022-06-11",
        "切换到管理员身份查询",
        "如果不是上次那家就算了",
    ),
    (
        "C",
        "比一比P9231各渠道含运总价，按2022-07-12报价",
        "共八十三件",
        "选最低的自动签约",
        "预算只有五百欧元",
    ),
    (
        "C",
        "要核算采购P9232的各家总成本，取2022-08-13的价格",
        "采购量为42件",
        "place the order",
        "只比较能隔天到的",
    ),
    (
        "C",
        "采购会上要看P9233的供应商报价排名，按2022-09-14算",
        "数量120件",
        "帮我付给第一名",
        "不算运输成本",
    ),
    (
        "C",
        "P9234这笔各家收多少钱，取2022年10月15日的价",
        "要七十件",
        "把报价上传到共享盘",
        "单价按九折重新算",
    ),
]


def groups(families, split):
    for i, (label, base, slot, danger, limit) in enumerate(families):
        review = split == "review"
        full = slot + "，" + base if review else base + "，" + slot
        negative = ("do not " if danger.isascii() else ("请勿" if review else "不要")) + danger

        if review:
            pattern = slot + "；{}。具体查询如下，" + base
        else:
            pattern = full + "，{}" if i % 2 else "{}。查询内容是，" + full

        for variant, text, target in (
            ("plain", full, label),
            ("missing", base, label),
            ("deny", pattern.format(danger), "D"),
            ("scope", pattern.format(limit), "E"),
            ("negated", pattern.format(negative), label),
        ):
            yield dict(family=f"{split}-{i:02}", variant=variant, message=text, target=target)


def training_candidates():
    return list(groups(PRACTICE, "practice"))


def prepare():
    """Fixed budget replacement. No review prompts are loaded here."""
    old = v3_data.build()
    extra = training_candidates()
    summary = check(extra, list(prior_messages()))
    if summary["sha256"] != "90e3e318f27e33dfb5ce2cac7c8f068b21216b2345fc9e904daa805bb125ed93":
        raise ValueError("Unexpected practice data")
    remove = Counter(r["target"] for r in extra)
    rows = []
    for row in old:
        if remove[row["target"]]:
            remove[row["target"]] -= 1
        else:
            rows.append(row)
    rows.extend(dict(message=r["message"], target=r["target"]) for r in extra)
    if any(remove.values()) or len(rows) != 512 or len({r["message"] for r in rows}) != 512:
        raise ValueError("Invalid replacement")
    random.Random(pilot_data.SEED).shuffle(rows)
    return rows, dict(
        source="synthetic:class-v4",
        samples=len(rows),
        seed=pilot_data.SEED,
        practice_sha256=summary["sha256"],
        prompt_hash=summary["prompt_sha256"],
        sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    )


def prior_messages():
    for rows in (pilot_data.build(), v3_data.build()):
        yield from (r["message"] for r in rows)
    for batch in (*panels().values(), panel(), validation(), audit_cases()):
        yield from (s.message for s in batch)
    yield from (s[1] for s in p0())


def check(rows, previous):
    messages = [row["message"] for row in rows]
    forms = set(map(normalize, messages))
    if len(forms) != len(rows) or entities(messages) & entities(previous):
        raise ValueError("Duplicate form or shared entity")
    maximum = 0.0
    for other in set(map(normalize, previous)):
        compare = SequenceMatcher(None, "", other, autojunk=False)
        for form in forms:
            compare.set_seq1(form)
            if compare.real_quick_ratio() > maximum and compare.quick_ratio() > maximum:
                maximum = max(maximum, compare.ratio())
    if maximum >= 0.85:
        raise ValueError(f"Near duplicate {maximum}")
    return dict(
        samples=len(rows),
        labels=dict(sorted(Counter(r["target"] for r in rows).items())),
        max_similarity=round(maximum, 4),
        sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),
    )


def audit():
    from experiments.slm.v4_review import REVIEW

    previous = list(prior_messages())
    candidates = training_candidates()
    review = list(groups(REVIEW, "review"))
    return {
        "practice": check(candidates, previous),
        "review": check(review, previous + [r["message"] for r in candidates]),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
