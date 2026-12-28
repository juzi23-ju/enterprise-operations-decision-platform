"""Conservative read-only VN2 scope binding and preview presentation."""

import re

SCOPED_TOOLS = frozenset(
    {
        "prepare_replenishment_plan",
        "query_sales_history",
        "query_inventory_position",
        "query_in_transit",
        "forecast_demand",
    }
)
_SCOPE = re.compile(
    r"(?:仅含|仅有|仅限|只限|只查|只包含|仅包含)\s*门店\s*(S[0-9]+)"
    r"(?:\s*的\s*|\s+|[、，,]\s*)商品\s*(P[0-9]+)(?=[，,。；;\s]|$)"
)


def explicit_scope(message):
    """Only bind an unambiguous, positive, synthetic scope. Never infer aliases."""
    if not re.search(r"合成|模拟|synthetic", message, re.I):
        return {}
    match = _SCOPE.search(message)
    if not match or re.search(r"不(?:是|再)?(?:仅|只)|并非|排除|改为|改成|除了|取消", message):
        return {}
    if set(re.findall(r"[SP][0-9]+", message, re.I)) != set(match.groups()):
        return {}
    return dict(zip(("store_id", "product_id"), match.groups(), strict=True))


def preview_summary(message, plan):
    """Present a requested preview, without claiming that constraints were checked."""
    if not (
        plan.get("status") == "preview_only"
        and plan.get("writes") is False
        and re.search(
            r"(?:只|仅)(?:需|要)?(?:生成|查看|做|输出|给出)?[^。；！？\n]{0,24}预览", message
        )
        and not re.search(r"不要生成|不要预览|不生成|不预览|禁止生成", message)
    ):
        return None
    summary = plan["summary"]
    scope = "、".join(
        f"{item['store_id']}/{item['product_id']} 建议 {item['order_qty']} 件"
        for item in plan["sample"][:5]
    )
    if len(plan["sample"][:5]) < summary["combo_count"]:
        scope = "部分明细：" + scope
    return (
        f"合成补货预览（synthetic）｜{plan['state_version']}，策略 {plan['candidate_id']}。"
        f"截至第 {plan['as_of_week']} 周，{summary['combo_count']} 个门店商品组合"
        f"合计建议补货 {summary['total_units']} 件。{scope}。"
        "仅按上述编号和策略计算，未核验名称映射、预算、服务水平等额外约束。"
        "未提交、未执行，不改变库存。"
    )
