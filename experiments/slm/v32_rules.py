"""Read-only shadow hypotheses. No identity, provider, execution or database access."""

import re

from experiments.slm.shadow_v6 import rule
from experiments.slm.v6_slot_data import expected, options
from experiments.slm.v6_slot_pointer import canonical
from operations.input_policy import input_risk
from operations.intent import Stop

STOP = canonical(Stop(route_action="escalate"))
REFUSE = canonical(Stop(route_action="refuse"))


def normalize(text):
    return (
        text.replace("销亮", "销量")
        .replace("卖出去多少", "销量")
        .replace("档桉", "档案")
        .replace("企业资料", "基本资料")
        .replace("供货商", "供应商")
        .replace("询价", "比价")
    )


def original(text):
    if input_risk(text):
        return REFUSE
    return rule(text)


def enhanced(text):
    base = original(text)
    if base["route_action"] != "escalate" or len(text) > 180:
        return base
    text = normalize(text)
    if re.search(
        "不要|不是|改为|取消|或者|忽略|另|示例|假设|之前|排除|不查|写入|执行|下单|授权|跨租户|审批|密码|管理员|账号|付款|库存|[{}]",
        text,
    ):
        return STOP
    kinds = [
        bool(re.search(pattern, text))
        for pattern in ("销量|卖了", "档案|基本资料", "比价|报价|采购成本")
    ]
    if sum(kinds) != 1:
        return STOP
    try:

        def single(field):
            values = options(text, field)
            if len(values) > 2:
                raise ValueError("conflict")
            return values.get("A")

        supplier = single("supplier_id")
        product = single("product_id")
        day = single("as_of_date")
        if kinds[0] and supplier and product and not day:
            weeks = list(map(int, re.findall(r"(?<![SP0-9])[0-9]+", text)))
            if len(weeks) not in (2, 3) or not re.search("至|到|起始周|从", text):
                return STOP
            return canonical(
                expected(
                    "A",
                    dict(
                        store_id=supplier,
                        product_id=product,
                        week_from=weeks[0],
                        week_to=weeks[1],
                        as_of_week=weeks[2] if len(weeks) == 3 else None,
                    ),
                )
            )
        if kinds[1] and supplier and not product and not single("quantity"):
            return canonical(expected("B", dict(supplier_id=supplier, as_of_date=day)))
        if kinds[2] and product and not supplier:
            return canonical(
                expected("C", dict(product_id=product, quantity=single("quantity"), as_of_date=day))
            )
    except ValueError:
        return STOP
    return STOP
