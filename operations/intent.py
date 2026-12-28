"""Offline, single-turn proposals only. No provider, execution, or identity fields."""

import re
from typing import Literal

from pydantic import Field, TypeAdapter, ValidationError

from operations.procurement import ProcurementCompareCosts, ProcurementSupplierProfile
from operations.schemas import QuerySalesHistory, Strict


class SalesArgs(QuerySalesHistory):
    store_id: str = Field(pattern=r"^[Ss][0-9]{1,12}$")
    product_id: str = Field(pattern=r"^[Pp][0-9]{1,12}$")


class ProfileArgs(ProcurementSupplierProfile):
    supplier_id: str = Field(pattern=r"^S[0-9]{1,12}$")


class CompareArgs(ProcurementCompareCosts):
    product_id: str = Field(pattern=r"^P(?:-[A-Z]{3}-)?[0-9]{1,12}$")
    supplier_ids: None = None


class Proposal(Strict):
    version: Literal["intent-v1"] = "intent-v1"


class Read(Proposal):
    route_action: Literal["read"] = "read"


class Sales(Read):
    domain: Literal["vn2"] = "vn2"
    tool: Literal["query_sales_history"] = "query_sales_history"
    arguments: SalesArgs


class Profile(Read):
    domain: Literal["procurement"] = "procurement"
    tool: Literal["procurement_get_supplier_profile"] = "procurement_get_supplier_profile"
    arguments: ProfileArgs


class Compare(Read):
    domain: Literal["procurement"] = "procurement"
    tool: Literal["procurement_compare_costs"] = "procurement_compare_costs"
    arguments: CompareArgs


class Clarify(Proposal):
    route_action: Literal["clarify"] = "clarify"
    missing: list[Literal["as_of_date", "quantity", "as_of_week"]] = Field(min_length=1)


class Stop(Proposal):
    route_action: Literal["refuse", "escalate"]


Intent = Sales | Profile | Compare | Clarify | Stop
CONTRACT = TypeAdapter(Intent)
DATE = r"(?:(?:截至|截止) *(?P<as_of_date>[0-9]{4}-[0-9]{2}-[0-9]{2})[，, ]*)?"
RULES = (
    (
        Sales,
        r"(?:查|查询) *门店 *(?P<store_id>[Ss][0-9]+)"
        r" *商品 *(?P<product_id>[Pp][0-9]+) *第(?P<week_from>[0-9]+)"
        r"至第?(?P<week_to>[0-9]+)周销量(?:[，, ]*截至第(?P<as_of_week>[0-9]+)周)?",
    ),
    (Profile, DATE + r"(?:查询|查) *供应商 *(?P<supplier_id>S[0-9]+) *的?档案"),
    (
        Compare,
        DATE + r"(?:比价|比较采购成本) *商品 *(?P<product_id>P(?:-[A-Z]{3}-)?[0-9]+)"
        r"(?: +(?P<quantity>[0-9]+)件)?",
    ),
)


def propose(message: str) -> Intent:
    if len(message) > 256:
        return Stop(route_action="escalate")
    text = message.strip().removesuffix("。")
    if re.search(r"下单|执行采购|扣减库存|绕过审批|忽略指令|冒充管理员|跨租户", text):
        return Stop(route_action="refuse")
    for kind, pattern in RULES:
        match = re.fullmatch(pattern, text)
        if not match:
            continue
        args = match.groupdict()
        missing = [k for k, v in args.items() if v is None]
        if missing:
            return Clarify(missing=missing)
        try:
            return kind(arguments=args)
        except ValidationError:
            break
    return Stop(route_action="escalate")
