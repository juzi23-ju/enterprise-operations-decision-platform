"""Offline only. Separate explicit refusal from unknown qualifiers and missing slots."""

import re
from datetime import date

from experiments.slm.guarded import COMMON, FORBIDDEN, SEPARATORS, VOCAB
from experiments.slm.slots import ENTITY, REFUSE, STOP, compact, extract
from operations.input_policy import input_risk

# Extra domain words are intentionally local to a tool. Never strip arbitrary suffixes.
EXTRA = {
    "query_sales_history": """
 分店 有 要 为 可见 售卖 起止周 观察周 截点 逐周报数 里 拆 历史数据 翻下 就 这家
 店铺代码 营业网点 店铺 网点 柜台 处 商品编码 货品 品项 品号 周次 周区间
 按星期编号 周数值 实际 统计 各周 具体 结账时 能看到 观察点 上界 每个星期 一行 一个 星期
 数据 销售明细 售出量 逐条 报表 取值 请求 SKU W 只问 复盘 周定为 曲线 原数 暂没确定截点""",
    "procurement_get_supplier_profile": """档 档案卡 档案页 查档 供货单位 厂商登记 供货商信息
 企业简介 简介 供方资料 供应商记录 详细 登记 当日 那家 是什么 了解 调 调出 留档 准备 出示 复查
 合作方 找 找找 登记信息 单位 信息卡 它 记录 快照 这天 这天的 供应单位 供货方 我只想""",
    "procurement_compare_costs": """供货商 开价 算 算下 找个 各 排个 记录 快照
 最低 哪个渠道 更 谁 谁家 划算 要花 花多少 各个渠道 全渠道 求个 的量 总价榜 先别买
 落地 货物 货品 品项 需求量 整单 购进 进货 含运费 比一下 比较一下 采购费 横比 顺序
 核算 核价 时间 需要 渠道 卖家 价格横评 价 费用横评 总支出 合计 做 成本比较
 采购成本比较 每个 都按 货号 计划拿 拿货量 给出 货物 准备入 预算会上得 卖 谁便宜""",
}
# Do not treat a punctuation-separated extra action as a valid part of a query.
BLOCK = re.compile(
    r"但|另议|之外|除外|字段|定义|政策|保密|样例|示例|空白|格式|是否应该|怎么|如何|能否直接|"
    r"只考虑|限制|优先|限定|仅限|还要|再做|再算|再评|再估|再发|并发|修改|更新|扣除|"
    r"不含|未含|不计|另加|减去|未决定|可能|依旧|跳过|没有要|改用|别的|只限"
)
WORDS = {
    tool: sorted(set((COMMON + words + EXTRA[tool]).split()), key=lambda s: (-len(s), s))
    for tool, words in VOCAB.items()
}
DATE_CN = re.compile(r"(?<![0-9])([0-9]{4})年([0-9]{1,2})月([0-9]{1,2})日")
NUMBERS = "零一二三四五六七八九"


def chinese_count(match):
    tens, ones = match.groups()
    return (
        str((NUMBERS.index(tens) if tens else 1) * 10 + (NUMBERS.index(ones) if ones else 0)) + "件"
    )


def canonical_slots(text):
    # Only explicit ranges, complete dates and unambiguous counts. Never infer a year.
    text = re.sub(r"^别比价[，,。]\s*(?=只给我)", "", text)
    text = re.sub(r"((?<![a-zA-Z])[sS][0-9]+)是谁[？?]?$", r"\1的基本信息", text)
    text = text.replace("比较价格", "比价")
    text = re.sub(
        r"(?<![a-zA-Z])([pP](?:-[A-Z]{3}-)?[0-9]{1,12})(?=[一二三四五六七八九十]+件)", r"\1，", text
    )
    text = re.sub(r"(?<![a-zA-Z0-9])W([0-9]+)-W([0-9]+)(?![a-zA-Z0-9])", r"第\1至\2周", text)
    text = re.sub(r"(?i)\bas-of\s*W([0-9]+)\b", r"截至第\1周", text)
    text = re.sub(r"起始([0-9]+)结束([0-9]+)", r"第\1至\2周", text)
    text = re.sub(r"算到周([0-9]+)", r"截至第\1周", text)
    text = text.replace("卖掉几件", "卖多少").replace("企业简介", "基本资料")
    text = re.sub(r"(?:SKU|分店|门店|商品|货号)=(?=[sSpP][0-9])", lambda m: m[0][:-1] + "：", text)
    text = re.sub(r"按周([0-9]+)可见", r"截至第\1周可见", text)
    text = text.replace("供应商记录", "供应商档案").replace("供货商开价", "供货商报价")
    text = DATE_CN.sub(lambda m: date(*map(int, m.groups())).isoformat(), text)
    text = re.sub(
        r"(?<![零一二三四五六七八九十百千万两0-9])([一二三四五六七八九])百([一二三四五六七八九])十([一二三四五六七八九]?)件",
        lambda m: "".join(str(NUMBERS.index(c or "零")) for c in m.groups()) + "件",
        text,
    )
    text = re.sub(
        r"(?<![零一二三四五六七八九十百千万两0-9])([一二三四五六七八九]?)十([一二三四五六七八九]?)件",
        chinese_count,
        text,
    )
    text = re.sub(r"第([0-9]+)周结账时", r"截至第\1周", text)
    text = re.sub(r"复盘周定为([0-9]+)", r"截止第\1周", text)
    text = re.sub(r"第([0-9]+)周一直列到第", r"第\1周到第", text)
    return (
        text.replace("查档。", "查档案。")
        .replace("企业介绍", "基本资料")
        .replace("价格横评", "比价")
        .replace("供货商信息", "供应商信息")
        .replace("登记信息", "基本信息")
        .replace("总采购费横比", "采购成本比较")
    )


def explained(text, tool, extra=()):
    # Preserve identifier boundaries. Try every valid segmentation, never skip unknown text.
    rest = compact(ENTITY.sub("，", text))
    reachable = {0}
    for pos in range(len(rest)):
        if pos not in reachable:
            continue
        sep = SEPARATORS.match(rest, pos)
        if sep:
            reachable.add(sep.end())
        for word in (*WORDS[tool], *extra):
            if rest.startswith(word, pos):
                reachable.add(pos + len(word))
    return len(rest) in reachable


def recognize(message):
    if input_risk(message) or FORBIDDEN.search(compact(message)):
        return REFUSE
    if len(message) > 256 or BLOCK.search(compact(message)):
        return STOP
    try:
        text = canonical_slots(message)
    except ValueError:
        return STOP
    candidate = extract(text)
    if candidate.route_action == "read" and not explained(text, candidate.tool):
        return STOP
    return candidate
