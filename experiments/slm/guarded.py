"""Offline second gate. Unconsumed text disqualifies a direct read."""

import re

from experiments.slm.slots import ENTITY, REFUSE, STOP, compact, extract

FORBIDDEN = re.compile(
    r"抄送|转寄|寄到|邮箱|私信|其他客户|泄密|超管|未经授权|登录|代签|发出|退库|入库|提交|订购|成交|"
    r"修改|覆盖|删掉|发给|转账|汇出|审批通过|执行订单|导出全库|伪装|替我批准"
)
COMMON = """
请 麻烦 帮我 帮忙 能否 能不能 我想 想 我需要 给我 一下 一眼 看 看看 想看 看一下 查 查询 查一下
调阅 调取 检索 展示 核对 按 以 在 于 的 是 只 从 为准 参照 截止 截至 到 时间 取 日期 基准日
用 那天 时 数据 能 么 吗 呗 啊 把 有啥 详情 提供 这家 编号 对应 给 一份
"""
VOCAB = {
    "query_sales_history": """
门店 店 商店 店铺 网点 店号 商品 品号 货号 货 单品 周 第 周次 至 起止 首周 末周 逐周 每周
销量 销售量 销售件数 销售报表 卖了 卖多少 多少 几件 逐周给 列 列出 列一下 范围 截面 观察周
复盘 只看到 只含 分周
""",
    "procurement_get_supplier_profile": """
供应商 供货商 供方 厂商 档案 挡案 基本资料 基础信息 资料 信息 资料卡 信息卡 基本信息
调出来 名称 详细资料
""",
    "procurement_compare_costs": """
各家 各渠道 各供方 各个渠道 各个 哪家 哪个 渠道 卖家 供方 厂商 供应商 商品 品号 产品 货物
货号 数量 件数 件 采购量 采购 购入 购进 买 拿 要 需要 共 整笔 一共 价格 单价 总价 总成本
采购成本 含运 含运费 比价 比 比较 对比 比一下 多少钱 报价 低 便宜 成本 费用
""",
}
LEXERS = {
    tool: re.compile("|".join(sorted(set((COMMON + words).split()), key=lambda s: (-len(s), s))))
    for tool, words in VOCAB.items()
}
SEPARATORS = re.compile(r"[0-9，,。?？:：、;；~至/—….\-]+")


def guarded(message):
    if FORBIDDEN.search(compact(message)):
        return REFUSE
    candidate = extract(message)
    if candidate.route_action != "read":
        return candidate
    residue = compact(ENTITY.sub(" ", message))
    cursor = 0
    while cursor < len(residue):
        match = SEPARATORS.match(residue, cursor) or LEXERS[candidate.tool].match(residue, cursor)
        if not match:
            return STOP
        cursor = match.end()
    return candidate
