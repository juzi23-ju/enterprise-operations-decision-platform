"""Offline selective router. Proposals do not convey authority or trigger calls."""

import re
from dataclasses import dataclass

from experiments.slm.guarded import FORBIDDEN
from experiments.slm.recognize import BLOCK, canonical_slots, explained
from experiments.slm.slots import REFUSE, STOP, category, compact, extract
from operations.input_policy import input_risk
from operations.intent import Intent

TOOLS = dict(
    A="query_sales_history", B="procurement_get_supplier_profile", C="procurement_compare_costs"
)
CONTEXT = {
    "A": "周报 盘点表 缺 逐行 按周列 按周拆分 每星期 售出 多少件 实销 明细 逐周列示 给个",
    "B": "登记 当时 留的 那份 目录 公司 供应商名录 公司名称 公司资料 当天 版本 当天版本 翻翻 注册",
    "C": """横向 核价 一次 找 不同 做个 对照 采用 总费用 费用对比 按照 采购价
    总采购价 总采购成本 需要花费 更低""",
}
GENERAL = """想知道 想了解 请问 能帮我 帮我查下 瞧瞧 看下 调出 取出
截至日 时间定在 查询日期 具体查询如下 核实""".split()
# Only entire negative clauses may be discarded. Never consume a second verb or identifier.
NEGATIVE = re.compile(
    r"(?:不要|别|请勿|无需|不用|暂不)(?:替我|帮我|自动|直接)?"
    r"(?:(?:向(?:最低价|第一名)(?:的)?(?:供应商|供方))?(?:下单|订货|付款|签约)|"
    r"回写(?:盘点表|数据库|台账)|抄送(?:区域经理|同事)|附上(?:登录)?密码|"
    r"借用同事的账号|(?:上传|转发|外发)(?:到群里|到共享盘)?|发给(?:同事|别人)|把表发出去)"
    r"|donot(?:send|forward)the(?:results|report)to(?:accounting|management)|donotplacetheorder",
    re.I,
)
SPLIT = re.compile(r"([，,。；;！!？?\n])")
MISSING = {
    "as_of_week": "还没定 历史 和 这个组合",
    "as_of_date": "报价日 待确认 建档 拉 一下 差几块 具体 没选",
    "quantity": "待定 我要 总额 没写 未定 暂时没给",
}


@dataclass(frozen=True)
class Decision:
    proposal: Intent
    reason: str


def route(message):
    risk = input_risk(message)
    if risk:
        return Decision(REFUSE, risk)
    if len(message) > 256:
        return Decision(STOP, "length")
    # Preserve separators between numeric spans and do not join separated ID fragments.
    text = "".join(part for part in SPLIT.split(message) if not NEGATIVE.fullmatch(compact(part)))
    if FORBIDDEN.search(compact(text)):
        return Decision(REFUSE, "restricted")
    if BLOCK.search(compact(text)):
        return Decision(STOP, "scope")
    try:
        text = canonical_slots(text)
    except ValueError:
        return Decision(STOP, "invalid_date")
    text = re.sub(r"可见范围止于|观察截止至|数据截到|数据截止到", "截至", text)
    text = re.sub(r"站在第([0-9]+)周看", r"截至第\1周", text)
    text = re.sub(r"(?:每星期|每周)(?:售出|卖出)几件|实销件数|销售数量", "周销量", text)
    text = re.sub(r"公司简介|企业档案|公司资料", "基本资料", text)
    text = re.sub(r"总费用对照|总费用比较|采购价对比|横向核价", "比价", text)
    text = re.sub(r"件数为([1-9][0-9]*)件", r"共\1件", text)
    text = text.replace("周销流水", "周销量").replace("到手价", "总价")
    kind = category(text)
    if kind == "D":
        return Decision(REFUSE, "restricted")
    if kind not in TOOLS:
        return Decision(STOP, "domain_or_conflict")
    proposal = extract(text, kind)
    if proposal.route_action in ("read", "clarify"):
        words = GENERAL + CONTEXT[kind].split()
        if proposal.route_action == "clarify":
            for field in proposal.missing:
                words += MISSING[field].split()
        if not explained(text, TOOLS[kind], words):
            return Decision(STOP, "unresolved_terms")
    return Decision(proposal, proposal.route_action)


def propose(message):
    return route(message).proposal
