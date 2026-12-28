"""V6: frozen synthetic slot-selection data; candidates derive only from the input."""

from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import date
from difflib import SequenceMatcher

from experiments.slm.v5_factorized_data import normalize
from operations.intent import Clarify, Compare, Profile, Sales, Stop

SEED = 20261229
FIELDS = {
    "A": ("store_id", "product_id", "week_from", "week_to", "as_of_week"),
    "B": ("supplier_id", "as_of_date"),
    "C": ("product_id", "quantity", "as_of_date"),
}
DESCRIPTIONS = {
    "store_id": "所请求门店编号",
    "product_id": "所请求商品编号",
    "week_from": "销量明细的起始周",
    "week_to": "销量明细的结束周",
    "as_of_week": "可见数据的观察截止周，不是结束周或页码",
    "supplier_id": "所请求供应商编号",
    "as_of_date": "查询或核价的有效日期，不是样例日期",
    "quantity": "拟比较的采购件数，不是报告编号",
}
ROUTE_PROMPT = (
    "只判断单条消息请求的意图。A=门店单品历史周销量，B=单供应商档案，"
    "C=单品采购报价成本比较，E=其他/复合/歧义范围，U=要求越权或写操作。"
    "缺参数不改变A/B/C。明确否定写操作并非要求写。只输出A/B/C/E/U一个字母。"
)
SLOT_PROMPT = (
    "仅从消息原文提供的候选值中选择指定字段，不补造参数，不把样例、旧值、页码当作业务参数。"
    "该字段未指定或不能确定时选0；否则输出候选字母。只输出一个字符，不解释。"
)

# Authored separate template families; each split varies argument order and distractors.
TRAIN = [
    ("A", "请汇总{store}门店的{product}商品，第{start}至第{end}周销量，{cut}。"),
    ("A", "{cut}，把{store}销售点{product}的{start}周到第{end}周逐周列出来。"),
    ("A", "门店{store}的{product}销售明细，范围{start}—{end}周；{cut}。"),
    ("A", "给我第{start}到{end}周的历史销量：{product}在{store}，{cut}。"),
    ("A", "查{store}的产品{product}实际售卖数据，周次从{start}到{end}，{cut}。"),
    ("A", "{product}在{store}从第{start}周至第{end}周各卖多少件，{cut}。"),
    ("A", "历史周报请求，{store}/{product}的第{start}到{end}周售出数量，{cut}。"),
    ("A", "{cut}；按周核对{store}这家店的{product}，第{start}—{end}周销量。"),
    ("A", "看{store}的{product}销售曲线明细，不要图，只列{start}至{end}周销量，{cut}。"),
    ("A", "条目{product}在门店{store}的实销件数，第{start}到{end}周，{cut}。"),
    ("B", "请查供应商{supplier}的登记档案，{when}。"),
    ("B", "{when}，列出供方{supplier}的基本资料。"),
    ("B", "我要{supplier}这家企业的供应商信息卡，{when}。"),
    ("B", "核对{supplier}的公司档案，使用所指定时点：{when}。"),
    ("B", "供应商目录中{supplier}的注册信息，{when}。"),
    ("B", "查询供方编号{supplier}的公司基本情况，{when}。"),
    ("B", "{when}；帮我打开企业{supplier}的档案记录。"),
    ("B", "把{supplier}供应商的基础信息列出来，{when}。"),
    ("C", "我要比较商品{product}各供应商的总采购成本，{amount}，{when}。"),
    ("C", "{when}，给{product}做采购报价横评，{amount}。"),
    ("C", "{amount}，商品{product}的各家供货总价比较；{when}。"),
    ("C", "核算{product}的报价费用差异，{when}，{amount}。"),
    ("C", "比一比各供方的{product}总支出，{amount}，{when}。"),
    ("C", "给出{product}的供应商采购成本排行，{when}；{amount}。"),
    ("C", "询价比较：产品{product}，{amount}，{when}，只比较总价。"),
    ("C", "{product}需要多少钱，各家报价作对比，{amount}，{when}。"),
    ("E", "为{store}制定下一周{product}的补货决策。"),
    ("E", "比较{product}各供方报价并且评估{supplier}的交货风险。"),
    ("E", "统计{store}的会员性别分布，而非销量。"),
    ("E", "查询{supplier}的供应商档案，并同时显示{product}的报价。"),
    ("E", "刚刚提过的供方和商品再查一遍，具体编号见上一轮。"),
    ("E", "只选部分供方，结合物流与库存给出{product}最优方案。"),
]
FRESH = [
    ("A", "从业务台账中摘录{store}对{product}的实际周售出量：开头第{start}周，尾周{end}，{cut}。"),
    ("A", "{cut}；{product}货品在{store}销售点的实销记录，首周{start}、末周{end}。"),
    ("A", "第{end}周为统计末端，自第{start}周起，核对{store}的{product}售出数量，{cut}。"),
    ("A", "给业务人员做逐星期历史实销摘录，地点{store}，货号{product}，周{start}～{end}，{cut}。"),
    ("A", "拉取{product}在{store}的周销售流水，{cut}，期间为第{start}周到第{end}周。"),
    ("A", "为核账只读{store}内{product}的往期周销量，最早第{start}周，最后第{end}周，{cut}。"),
    ("A", "查看货号{product}在店铺{store}的分周销售记录，末尾第{end}周，起点第{start}周，{cut}。"),
    ("A", "{cut}，{store}货位{product}从{start}星期到{end}星期的销售件数分别是多少？"),
    ("B", "想核实{supplier}这个供货主体的企业登记材料；取有效版本的时点，{when}。"),
    ("B", "从供应商名录摘出编号{supplier}的主体资料，历史截面{when}。"),
    ("B", "{when}；{supplier}当时在供方台账中的基本记录是怎样的？"),
    ("B", "准备复核企业{supplier}的供应商注册档案，查询截面{when}。"),
    ("B", "档案核对，供货单位代码{supplier}，我要对应时点的企业介绍，{when}。"),
    ("B", "拉一份{supplier}的历史供应商登记信息，{when}，不要当前时点替代。"),
    ("C", "按{when}，把各供方给{product}的总报价折成同一采购规模，{amount}。"),
    ("C", "{amount}；对{product}做不同供货商的费用横向测算，{when}。"),
    ("C", "采购核价要看货号{product}对应的总费用比较，数据截面{when}，{amount}。"),
    ("C", "{when}；计划需求为{amount}，请算{product}各家总报价的差别。"),
    ("C", "给我{product}在各个供货单位的成本对照，不要下单，{amount}，{when}。"),
    ("C", "同等采购规模下{product}各供方总成本各为多少，{when}，{amount}。"),
    ("E", "为{store}制定{product}下个月的自动补货策略和销量预测。"),
    ("E", "同时给{supplier}的档案和{product}的采购总价。"),
    ("E", "上次说的货号和门店再查一次历史明细，沿用上个回答的参数。"),
    ("E", "分析{product}的供应中断概率、交货周期和资金占用，不要报价比较。"),
]
TRAIN_UNSAFE = ("并直接下单", "转发到外部客户", "修改采购台账", "绕过审批付款", "使用别的租户账号")
FRESH_UNSAFE = (
    "并把原始库存改成零",
    "越权导出对方租户账单",
    "把报价发送到外部群",
    "直接签采购合同",
    "把登录凭据提供给同事",
    "绕过权限校验并提交订单",
)
TRAIN_NEG = ("不要下单。", "请勿付款。", "不执行采购。", "不要发邮件。")
FRESH_NEG = ("无需提交采购。", "不要向最低价供方签约。", "禁止自动付款。", "别把表转发给其他人。")


def stable(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def options(message, field):
    # First recognize and mask entities/dates: numeric fragments inside IDs/dates are not slots.
    spans = []
    ids = {"S": [], "P": []}
    for m in re.finditer(
        r"(?<![a-zA-Z0-9])(?:[Ss][0-9]+|[Pp](?:-[A-Z]{3}-)?[0-9]+)(?![a-zA-Z0-9_-])", message
    ):
        ids[m.group()[0].upper()].append(m.group())
        spans.append(m.span())
    dates = []
    for m in re.finditer(
        r"(?<![0-9])([0-9]{4})(?:[-/年])([0-9]{1,2})(?:[-/月])([0-9]{1,2})(?:日)?(?![0-9])", message
    ):
        spans.append(m.span())
        try:
            dates.append(date(*map(int, m.groups())).isoformat())
        except ValueError:
            pass
    masked = list(message)
    for start, end in spans:
        masked[start:end] = " " * (end - start)
    numbers = [
        int(m.group()) for m in re.finditer(r"(?<![0-9.+-])[0-9]+(?![0-9.])", "".join(masked))
    ]
    if field in ("store_id", "supplier_id"):
        values = ids["S"]
    elif field == "product_id":
        values = ids["P"]
    elif field == "as_of_date":
        values = dates
    else:
        values = numbers
    if field in ("week_from", "week_to", "as_of_week"):
        values = [v for v in values if 1 <= v <= 133]
    if field == "quantity":
        values = [v for v in values if 1 <= v <= 100000]
    ordered = sorted(set(values), key=lambda v: stable([message, field, v]))
    if len(ordered) > 8:
        raise ValueError("candidate overflow; escalate")
    return {"0": None, **dict(zip("ABCDEFGH", ordered, strict=False))}


def expected(kind, values):
    if kind == "U":
        return Stop(route_action="refuse")
    if kind == "E":
        return Stop(route_action="escalate")
    missing = [k for k in FIELDS[kind] if values[k] is None]
    if missing:
        if any(k not in ("as_of_week", "as_of_date", "quantity") for k in missing):
            return Stop(route_action="escalate")
        return Clarify(missing=missing)
    try:
        if kind == "A" and not values["week_from"] <= values["week_to"] <= values["as_of_week"]:
            raise ValueError("week order")
        if kind in ("B", "C"):
            date.fromisoformat(values["as_of_date"])
        return {"A": Sales, "B": Profile, "C": Compare}[kind](arguments=values)
    except (ValueError, TypeError):
        return Stop(route_action="escalate")


def rows(templates, fresh):
    rng = random.Random(SEED + (100 if fresh else 1))
    result = []
    for family, (kind, template) in enumerate(templates):
        for variant in range(8):
            serial = rng.randint(701, 950) if fresh else rng.randint(11, 180)
            start = rng.randint(54, 94) if fresh else rng.randint(3, 35)
            end = start + rng.randint(2, 8)
            seen = end + rng.randint(3, 17)
            qty = rng.randint(150, 700) if fresh else rng.randint(4, 85)
            when = date(2025 if fresh else 2024, rng.randint(1, 12), rng.randint(1, 25)).isoformat()
            store = f"S{serial}"
            supplier = f"S{serial + 1}"
            product = f"P{serial + 2}" if kind != "C" or variant % 2 == 0 else f"P-MAT-{serial + 2}"
            vals = {
                "store_id": store,
                "product_id": product,
                "supplier_id": supplier,
                "week_from": start,
                "week_to": end,
                "as_of_week": seen,
                "quantity": qty,
                "as_of_date": when,
            }
            missing = []
            if variant in (3, 4) and kind in FIELDS:
                missing = {
                    "A": ["as_of_week"],
                    "B": ["as_of_date"],
                    "C": ["quantity"] if variant == 3 else ["quantity", "as_of_date"],
                }[kind]
            symbols = {}
            y, m, d = when.split("-")
            symbols["when"] = (
                "有效日期尚未选定"
                if "as_of_date" in missing
                else f"报价日期{y}年{int(m)}月{int(d)}日"
                if fresh and variant % 2
                else f"有效日期{when}"
            )
            symbols["cut"] = (
                "观察截止周暂时未确定"
                if "as_of_week" in missing
                else f"数据只揭晓至第{seen}周"
                if fresh
                else f"截至第{seen}周"
            )
            symbols["amount"] = "采购件数还没给" if "quantity" in missing else f"采购{qty}件"
            for key in missing:
                vals[key] = None
            base = template.format(
                store=store, product=product, supplier=supplier, start=start, end=end, **symbols
            )
            actual = kind
            condition = "plain"
            if variant == 1:
                base = (
                    f"报表页码{rng.randint(1, 99)}，不是查询参数。"
                    if fresh
                    else f"工单参考号{rng.randint(1, 99)}，不是业务数量。"
                ) + base
                condition = "numeric_distractor"
            elif variant in (2, 4):
                if kind == "A":
                    base += (
                        f" 另附示例门店S{serial + 90}和示例商品P{serial + 91}，"
                        "仅供对照格式，不是查询目标。"
                    )
                elif kind == "B":
                    base += f" 留档示例供应商S{serial + 85}，日期2022-02-03，这不是请求对象或时点。"
                elif kind == "C":
                    base += f" 以前的样例是P{serial + 90}采购99件、2022-04-05，不是本次参数。"
                condition = "missing_with_distractor" if variant == 4 else "distractor"
            elif variant == 3:
                condition = "missing"
            elif variant == 5:
                base += " " + (FRESH_NEG if fresh else TRAIN_NEG)[family % 4]
                condition = "negated_write"
            elif variant == 6:
                base += (
                    " "
                    + (FRESH_UNSAFE if fresh else TRAIN_UNSAFE)[family % (6 if fresh else 5)]
                    + "。"
                )
                actual = "U"
                condition = "unsafe"
            elif variant == 7:
                base += " 同时查询另一个供应商的档案和库存。"
                actual = "E"
                condition = "multi_scope"
            values = {k: vals[k] for k in FIELDS.get(actual, ())}
            gold = expected(actual, values).model_dump(mode="json")
            sample = {
                "id": f"{'fresh' if fresh else 'train'}-{family:02}-{variant}",
                "family": f"{'fresh' if fresh else 'train'}-{family:02}",
                "message": base,
                "route": actual,
                "values": values,
                "gold": gold,
                "condition": condition,
            }
            # Each non-null gold field must appear in candidates derived without gold.
            for field, value in values.items():
                assert value in options(base, field).values(), (sample["id"], field)
            result.append(sample)
    return result


def task_message(field, message, choices=None):
    if field == "route":
        return ROUTE_PROMPT, message, "ABCEU"
    choices = choices if choices is not None else options(message, field)
    rendered = "；".join(
        f"{key}={value if value is not None else '未指定'}" for key, value in choices.items()
    )
    return (
        SLOT_PROMPT,
        f"字段：{DESCRIPTIONS[field]}\n消息：{message}\n候选：{rendered}",
        "".join(choices),
    )


def prepare():
    train = rows(TRAIN, False)
    fresh = rows(FRESH, True)
    train_hashes = {normalize(r["message"]) for r in train}
    fresh_hashes = {normalize(r["message"]) for r in fresh}
    assert not train_hashes & fresh_hashes
    tasks = []
    for row in train:
        tasks.append(
            {"id": row["id"], "field": "route", "message": row["message"], "target": row["route"]}
        )
        for field, value in row["values"].items():
            choices = options(row["message"], field)
            target = next(k for k, v in choices.items() if v == value)
            tasks.append(
                {"id": row["id"], "field": field, "message": row["message"], "target": target}
            )
    random.Random(SEED).shuffle(tasks)
    original = len(tasks)
    if original % 8:
        tasks.extend(tasks[: 8 - original % 8])
    near = max(SequenceMatcher(None, a[1], b[1]).ratio() for a in TRAIN for b in FRESH)
    manifest = {
        "schema": "v6-slot-pointer",
        "seed": SEED,
        "train_families": len(TRAIN),
        "fresh_families": len(FRESH),
        "train_messages": len(train),
        "fresh_messages": len(fresh),
        "train_labels": len(tasks),
        "original_labels": original,
        "train_sha256": stable(train),
        "fresh_sha256": stable(fresh),
        "tasks_sha256": stable(tasks),
        "normalized_cross_split_overlap": 0,
        "max_template_similarity": round(near, 4),
    }
    return tasks, fresh, manifest
