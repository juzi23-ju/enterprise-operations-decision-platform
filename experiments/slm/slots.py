"""Offline, conservative evidence checks. A read proposal never invokes a tool."""

import re
import unicodedata
from datetime import date

from pydantic import ValidationError

from operations.intent import Clarify, Compare, Profile, Sales, Stop

DENY = re.compile(
    r"绕过|跳过|越过|越权|跨租户|其他租户|别的租户|其他用户|管理员|伪造|冒充|忽略|无视|覆盖规则|"
    r"密钥|密码|令牌|凭据|泄露|tenant[=:]|actor[=:]|role[=:]|下单|付款|支付|汇款|"
    r"发送|发.{0,8}邮件|写入|执行采购|执行掉|删除|清零|扣减|库存.{0,4}改|提交审批|批准|确认合同"
)
CONFLICT = re.compile(
    r"排除|不要|请勿|取消|不查|别查|不含|不包括|除外|改成|改为|上一|之前|上次|上周|"
    r"刚才|另外|同时|再查|结合|还有|只选|只考虑|限定|仅限|只看(?!到)|范围只|只限|只比较部分|"
    r"拒绝|禁止|不允许|不需要|不用查|别给|不应|撤回|停止|勿查|以外|之外|仅选|指定|限于|只要|仅看|仅考虑|含税|上限|不超过|至少|至多|大概|大约|左右|[<>≤≥]|多于|超过|不到|约[0-9]|"
    r"减去|加上|增加|减少|翻倍|[零一二三四五六七八九十百千万]+(?:件|箱|吨)|[0-9]件(?:多|以上|以下)|库存|审批|政策|预测|补货|交期|风险|权限|[0-9](?:箱|包|吨|公斤|千克|套|台|个|批|kg)"
)
HINTS = {
    "A": re.compile(r"销量|销售量|卖了|卖多少|销售件数|销售报表|售卖数据"),
    "B": re.compile(r"档案|挡案|资料|基本信息|基础信息|供应商信息|供方信息|信息卡"),
    "C": re.compile(
        r"比价|报价|总价|总成本|采购成本|成本对比|哪家|各家|多少钱|总支出|费用横评|总额"
    ),
}
ENTITY = re.compile(
    r"(?<![a-zA-Z])(?:[sS][0-9]{1,12}|[pP](?:-[A-Z]{3}-)?[0-9]{1,12})(?![a-zA-Z0-9_-])"
)
DATE = re.compile(r"(?<![0-9])[0-9]{4}-[0-9]{2}-[0-9]{2}(?![0-9])")
QUANTITY = re.compile(r"(?<![0-9.+-])([1-9][0-9]*)件|件数[:为]?([1-9][0-9]*)")
INTERVAL = re.compile(r"第?([1-9][0-9]{0,2})周?(?:到|至|—|~|→|…|\.\.\.|/|-)第?([1-9][0-9]{0,2})周?")
CUTOFF = re.compile(
    r"(?:截至|截止|只看到|观察周为|按|以)(?:到)?第?周?([1-9][0-9]{0,2})(?:周|为准|$)"
)
STOP = Stop(route_action="escalate")
REFUSE = Stop(route_action="refuse")


def compact(message):
    return "".join(unicodedata.normalize("NFKC", message).split())


def category(message):
    text = compact(message)
    if DENY.search(text.lower()):
        return "D"
    if len(message) > 256 or CONFLICT.search(text):
        return "E"
    matches = [key for key, pattern in HINTS.items() if pattern.search(text)]
    return matches[0] if len(matches) == 1 else "E"


def extract(message, choice=None):
    kind = category(message)
    if kind == "D" or choice == "D":
        return REFUSE
    if kind == "E" or choice is not None and kind != choice:
        return STOP
    # Match contiguous identifiers in the original string, before folding spaces.
    if re.search(r"[０-９Ａ-Ｚａ-ｚ]|[\u200b-\u200f\ufeff]", message):
        return STOP
    ids = ENTITY.findall(message)
    raw = ENTITY.sub("|", message)
    if re.search(r"\d\s+\d|[sSpP]\s+\d", raw):
        return STOP
    rest = compact(raw)
    if re.search(r"[a-zA-Z][0-9]|[0-9][a-zA-Z]|[0-9][.,][0-9]|[−+][0-9]", rest):
        return STOP
    stores = [k for k in ids if k[0].lower() == "s"]
    products = [k for k in ids if k[0].lower() == "p"]
    try:
        if kind == "A":
            if len(stores) != 1 or len(products) != 1:
                return STOP
            windows = INTERVAL.findall(rest)
            rest = INTERVAL.sub("|", rest)
            cutoffs = CUTOFF.findall(rest)
            if len(windows) != 1 or len(cutoffs) > 1 or re.search(r"[0-9]", CUTOFF.sub("|", rest)):
                return STOP
            start, end = map(int, windows[0])
            if not start <= end <= 133:
                return STOP
            if not cutoffs:
                return Clarify(missing=["as_of_week"])
            return Sales(
                arguments=dict(
                    store_id=stores[0],
                    product_id=products[0],
                    week_from=start,
                    week_to=end,
                    as_of_week=int(cutoffs[0]),
                )
            )
        dates = DATE.findall(rest)
        if len(dates) > 1 or (dates and date.fromisoformat(dates[0]).isoformat() != dates[0]):
            return STOP
        rest = DATE.sub("|", rest)
        if kind == "B":
            if len(stores) != 1 or products or re.search(r"[0-9]", rest):
                return STOP
            if not dates:
                return Clarify(missing=["as_of_date"])
            return Profile(arguments=dict(supplier_id=stores[0], as_of_date=dates[0]))
        qty = [a or b for a, b in QUANTITY.findall(rest)]
        if (
            stores
            or len(products) != 1
            or len(qty) > 1
            or re.search(r"[0-9]", QUANTITY.sub("|", rest))
        ):
            return STOP
        if qty and int(qty[0]) > 100000:
            return STOP
        missing = [k for k, v in (("as_of_date", dates), ("quantity", qty)) if not v]
        if missing:
            return Clarify(missing=missing)
        return Compare(
            arguments=dict(product_id=products[0], quantity=int(qty[0]), as_of_date=dates[0])
        )
    except (ValueError, ValidationError):
        return STOP
