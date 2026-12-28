"""Read-only supplier selection and procurement decision service (second domain).

Mixed caliber: demand is caller-supplied and labelled ``derived:vn2_demand``;
supplier master, quotes and delivery history are deterministic seeded synthetic
data labelled ``synthetic:procurement_v1``. Nothing is written, ordered or
executed; every result is a pure deterministic preview. No VN2 data file,
sealed window or VN2 execution capability is touched.
"""

from __future__ import annotations

import random
import re
import threading
from datetime import date, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import Field, field_validator

from operations.schemas import Strict
from operations.security import Problem
from operations.storage import digest

SUPPLIER_ORIGIN = "synthetic:procurement_v1"
DEMAND_ORIGIN = "derived:vn2_demand"
TASK_ORIGIN = "synthetic:eval_task"
CURRENCY = "EUR"
SEED = 20261227
RULE_VERSION = "procurement-options-v1"
CENT = Decimal("0.01")
RATE = Decimal("0.0001")
MAX_ID = 64
MAX_QTY = 100000
MAX_DAYS = 365
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DECIMAL_RE = re.compile(r"^\d{1,12}(\.\d{1,4})?$")
STRATEGIES = ("min_unit_price", "fastest_delivery", "history_stability", "multi_constraint")
MIN_EXPECTED_PLANS = 3
DEFAULT_CONCENTRATION_CAP = "0.40"

SYNTHETIC_NOTE = (
    "供应商主数据、报价、交期、产能与履约历史均为确定性种子生成的合成数据"
    "（synthetic:procurement_v1，种子 20261227）；模拟成本差不构成真实降本声明；"
    "仅只读计算，不落库、不执行。"
)
DEMAND_NOTE = "需求由调用方按 derived:vn2_demand 口径传入并校验回显；缺失必需项不补零。"

PRODUCT_CATALOG: tuple[tuple[str, str], ...] = (
    ("P-BEV-001", "beverages"),
    ("P-BEV-002", "beverages"),
    ("P-DAI-001", "dairy"),
    ("P-DAI-002", "dairy"),
    ("P-GRO-001", "grocery"),
    ("P-GRO-002", "grocery"),
    ("P-HOU-001", "household"),
    ("P-HOU-002", "household"),
    ("P-PER-001", "personal_care"),
    ("P-PER-002", "personal_care"),
)
PRODUCT_GROUPS = {product_id: group for product_id, group in PRODUCT_CATALOG}

# supplier_id, name(fictional), region, status, quality, capacity_per_week,
# fixed_shipping_eur, max_qty_per_order, covered product_groups
_SUPPLIER_SPECS = (
    (
        "S01",
        "Alpha Synthetic Supply",
        "north",
        "active",
        "0.94",
        600,
        "34.50",
        600,
        ("beverages", "dairy"),
    ),
    (
        "S02",
        "Beta Synthetic Foods",
        "south",
        "active",
        "0.88",
        350,
        "28.50",
        500,
        ("beverages", "grocery"),
    ),
    (
        "S03",
        "Gamma Synthetic Grocers",
        "east",
        "frozen",
        "0.95",
        800,
        "21.00",
        800,
        ("beverages", "dairy", "household"),
    ),
    (
        "S04",
        "Delta Synthetic Goods",
        "east",
        "active",
        "0.91",
        600,
        "32.00",
        600,
        ("dairy", "grocery", "personal_care"),
    ),
    (
        "S05",
        "Epsilon Synthetic Home",
        "west",
        "active",
        "0.82",
        400,
        "25.00",
        400,
        ("grocery", "household"),
    ),
    (
        "S06",
        "Zeta Synthetic Care",
        "north",
        "active",
        "0.96",
        500,
        "30.00",
        500,
        ("household", "personal_care", "beverages"),
    ),
    (
        "S07",
        "Eta Synthetic Logistics",
        "south",
        "active",
        "0.79",
        400,
        "22.00",
        400,
        ("personal_care", "dairy"),
    ),
    (
        "S08",
        "Theta Synthetic Trading",
        "east",
        "active",
        "0.90",
        900,
        "40.00",
        600,
        ("beverages", "grocery", "household"),
    ),
    (
        "S09",
        "Iota Synthetic Depot",
        "west",
        "frozen",
        "0.85",
        900,
        "18.00",
        900,
        ("grocery", "personal_care"),
    ),
    (
        "S10",
        "Kappa Synthetic Wholesale",
        "north",
        "active",
        "0.93",
        600,
        "38.00",
        600,
        ("beverages", "dairy", "grocery", "household", "personal_care"),
    ),
)

_CATALOG: dict[str, Any] | None = None
_CATALOG_LOCK = threading.Lock()


def _d(value: Any) -> Decimal:
    return Decimal(str(value))


def _money(value: Decimal) -> str:
    return format(_d(value).quantize(CENT, rounding=ROUND_HALF_UP), "f")


# A closed grammar prevents silently dropping VAT, discounts or per-unit freight.
_EUR_AMOUNT = r"([0-9]{1,10}(?:\.[0-9]{1,4})?)(?:欧元|EUR|€)"
_COST_FIELDS = {
    "unit": re.compile(r"(?:采购)?单价[:：]?" + _EUR_AMOUNT + r"(?:/件|每件)?", re.I),
    "units": re.compile(r"(?:采购)?数量[:：]?([1-9][0-9]{0,8})件"),
    "freight": re.compile(r"(?:固定|整单|总)运费[:：]?" + _EUR_AMOUNT, re.I),
}
_TOTAL_REQUEST = re.compile(
    r"(?:请)?(?:计算|求|核算)?(?:采购)?(?:总成本|总价|总金额|合计金额)"
    r"(?:[（(](?:欧元|EUR|€)[）)])?(?:是多少)?(?:[,，]?保留两位小数)?[。？?]?",
    re.I,
)


def _quote_line(text: str) -> tuple[Decimal, Decimal, Decimal] | None:
    parts = re.split(r"[，,、；;。\n]", text)
    if len(parts) != 3:
        return None
    values = {}
    for part in parts:
        for field, pattern in _COST_FIELDS.items():
            match = pattern.fullmatch(part)
            if match and field not in values:
                values[field] = Decimal(match[1])
                break
        else:
            return None
    return values["unit"], values["units"], values["freight"]


_QUOTE_LABEL = re.compile(r"供应商([甲乙丙丁戊己庚辛壬癸]|[A-Za-z][0-9]{0,6})[:：]?")
_QUOTE_COUNTS = {
    "两": 2,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


def quoted_total(message: str) -> str | None:
    """Sum explicit EUR lines without looking up prices or assuming missing fees."""
    if re.search(r"\d[ \t]+\d", message):
        return None
    text = re.sub(r"[ \t]", "", message.strip())
    text = re.sub(r"^(?:合成|模拟|示例|synthetic)(?:算例|演示|报价)?[:：]", "", text, flags=re.I)
    # Only split the last request, keeping the optional precision clause intact.
    text = re.sub(r"[,，]保留两位小数([。？?]?)$", r"保留两位小数\1", text)
    request = re.search(r"[，,；;。\n]([^，,；;。\n]+[。]?)$", text)
    if not request:
        return None
    body = text[: request.start()]
    lines = re.split(r"[；;\n](?=供应商)", body)
    if not 1 <= len(lines) <= 10:
        return None
    query = request[1]
    if len(lines) > 1:
        prefix = re.match(
            r"(?:请)?(?:计算|求|核算)?(?:(两|[二三四五六七八九十]|[2-9]|10)笔)?(?:合计|汇总|总计)",
            query,
        )
        if not prefix:
            return None
        if count := prefix[1]:
            if (int(count) if count.isascii() else _QUOTE_COUNTS[count]) != len(lines):
                return None
        query = query[prefix.end() :]
        if query.startswith("金额"):
            query = "总" + query
    if not _TOTAL_REQUEST.fullmatch(query):
        return None
    labels = set()
    details = []
    total = Decimal(0)
    for line in lines:
        if label := _QUOTE_LABEL.match(line):
            if label[1].upper() in labels:
                return None
            labels.add(label[1].upper())
            line = line[label.end() :]
            title = f"供应商{label[1]}："
        elif len(lines) == 1:
            line = re.sub(r"^(?:某)?供应商", "", line)
            title = ""
        else:
            return None
        parsed = _quote_line(line)
        if parsed is None:
            return None
        price, units, freight = parsed
        subtotal = price * units + freight
        total += subtotal
        details.append(
            f"{title}{price} EUR/件 × {units} 件 + 固定运费 {freight} EUR = {subtotal:f} EUR"
        )
    return (
        "合成试算（synthetic，按本轮输入）："
        + "；".join(details)
        + f"。合计（汇总后四舍五入） = {_money(total)} EUR。未下单。"
    )


def normalize_quote_args(arguments):
    """Normalize unambiguous model wire formats only. Domain validation still applies."""
    if not isinstance(arguments, dict):
        return arguments
    args = arguments.copy()
    value = args.get("as_of_date")
    if isinstance(value, str) and re.fullmatch(r"[0-9]{4}/[0-9]{2}/[0-9]{2}", value):
        args["as_of_date"] = value.replace("/", "-")
    for key in ("budget_eur", "concentration_cap"):
        if type(args.get(key)) is int:
            args[key] = str(args[key])
    return args


def _rate(value: Decimal) -> str:
    return format(_d(value).quantize(RATE, rounding=ROUND_HALF_UP), "f")


def _quote_state(quote: dict[str, Any], as_of: date) -> str:
    valid_from = date.fromisoformat(quote["valid_from"])
    valid_to = date.fromisoformat(quote["valid_to"])
    if as_of < valid_from:
        return "not_yet_valid"
    if as_of > valid_to:
        return "expired"
    return "valid"


def _build_catalog() -> dict[str, Any]:
    rng = random.Random(SEED)
    suppliers: list[dict[str, Any]] = []
    supplier_by_id: dict[str, dict[str, Any]] = {}
    quotes: list[dict[str, Any]] = []
    quote_by_id: dict[str, dict[str, Any]] = {}
    for index, spec in enumerate(_SUPPLIER_SPECS):
        (
            supplier_id,
            name,
            region,
            status,
            quality_text,
            capacity,
            fixed_shipping,
            max_qty,
            groups,
        ) = spec
        quality = _d(quality_text)
        supplier = {
            "supplier_id": supplier_id,
            "name": name,
            "region": region,
            "status": status,
            "quality_score": format(quality.quantize(CENT), "f"),
            "quality_cert": (
                "ISO9001-synthetic-advanced"
                if quality >= Decimal("0.90")
                else "ISO9001-synthetic-basic"
            ),
            "capacity_per_week": capacity,
            "max_qty_per_order": max_qty,
            "fixed_shipping_eur": fixed_shipping,
            "currency": CURRENCY,
            "product_groups": list(groups),
            "data_origin": SUPPLIER_ORIGIN,
        }
        suppliers.append(supplier)
        supplier_by_id[supplier_id] = supplier
        for product_index, (product_id, group) in enumerate(PRODUCT_CATALOG):
            if group not in groups:
                continue
            unit_price = Decimal(str(rng.uniform(8.0, 20.0))).quantize(CENT, rounding=ROUND_HALF_UP)
            lead_time = rng.randint(4, 21)
            moq = rng.choice((20, 25, 30, 40, 50, 60))
            quote_quality = min(
                Decimal("1.00"),
                max(
                    Decimal("0.50"),
                    (quality + Decimal(str(rng.uniform(-0.03, 0.03)))).quantize(CENT),
                ),
            )
            base = {
                "supplier_id": supplier_id,
                "product_id": product_id,
                "unit_price_eur": _money(unit_price),
                "currency": CURRENCY,
                "lead_time_days": lead_time,
                "moq": moq,
                "max_qty_per_order": max_qty,
                "quality_score": format(quote_quality, "f"),
                "data_origin": SUPPLIER_ORIGIN,
            }
            variants = [
                (
                    f"Q-{supplier_id}-{product_id}-C",
                    "2023-01-01",
                    "2024-12-31",
                    unit_price,
                )
            ]
            if (index + product_index) % 3 == 0:
                variants.append(
                    (
                        f"Q-{supplier_id}-{product_id}-E",
                        "2022-01-01",
                        "2022-12-31",
                        (unit_price * Decimal("0.85")).quantize(CENT, rounding=ROUND_HALF_UP),
                    )
                )
            if (index + product_index) % 5 == 0:
                variants.append(
                    (
                        f"Q-{supplier_id}-{product_id}-F",
                        "2025-01-01",
                        "2025-12-31",
                        (unit_price * Decimal("0.90")).quantize(CENT, rounding=ROUND_HALF_UP),
                    )
                )
            for quote_id, valid_from, valid_to, price in variants:
                quote = {
                    "quote_id": quote_id,
                    **base,
                    "unit_price_eur": _money(price),
                    "valid_from": valid_from,
                    "valid_to": valid_to,
                }
                quotes.append(quote)
                quote_by_id[quote_id] = quote

    deliveries: list[dict[str, Any]] = []
    for index, spec in enumerate(_SUPPLIER_SPECS):
        supplier_id = spec[0]
        if supplier_id == "S10":
            # New synthetic supplier: intentionally no delivery history (null, not 100%).
            continue
        quality = _d(spec[4])
        history_rng = random.Random(SEED + 1000 + index)
        on_time_prob = float(min(Decimal("0.97"), max(Decimal("0.55"), quality - Decimal("0.03"))))
        for delivery_index in range(16):
            order_date = date(2023, 7, 3) + timedelta(days=12 * delivery_index)
            promised_date = order_date + timedelta(days=10)
            undelivered = supplier_id == "S05" and delivery_index == 15
            if undelivered:
                actual_date = None
                ordered_qty = 100
                delivered_qty = 0
                defect_qty = 0
                quality_status = "rejected"
            else:
                if history_rng.random() < on_time_prob:
                    actual = promised_date - timedelta(days=history_rng.randint(0, 2))
                else:
                    actual = promised_date + timedelta(days=history_rng.randint(1, 6))
                actual_date = actual.isoformat()
                ordered_qty = history_rng.choice((80, 100, 120, 150))
                partial = delivery_index == 14 and index % 3 == 0
                delivered_qty = ordered_qty - history_rng.randint(5, 20) if partial else ordered_qty
                defect_qty = (
                    min(delivered_qty, history_rng.choice((0, 0, 0, 1, 2))) if delivered_qty else 0
                )
                if defect_qty > 0 or delivered_qty < ordered_qty:
                    quality_status = "partial"
                else:
                    quality_status = "accepted"
            deliveries.append(
                {
                    "supplier_id": supplier_id,
                    "order_date": order_date.isoformat(),
                    "promised_date": promised_date.isoformat(),
                    "actual_date": actual_date,
                    "ordered_qty": ordered_qty,
                    "delivered_qty": delivered_qty,
                    "defect_qty": defect_qty,
                    "quality_status": quality_status,
                    "data_origin": SUPPLIER_ORIGIN,
                }
            )

    catalog_digest = digest(
        {
            "seed": SEED,
            "suppliers": suppliers,
            "quotes": quotes,
            "deliveries": deliveries,
        }
    )
    return {
        "products": dict(PRODUCT_GROUPS),
        "suppliers": suppliers,
        "supplier_by_id": supplier_by_id,
        "quotes": quotes,
        "quote_by_id": quote_by_id,
        "deliveries": deliveries,
        "digest": catalog_digest,
    }


def _catalog() -> dict[str, Any]:
    global _CATALOG
    if _CATALOG is None:
        with _CATALOG_LOCK:
            if _CATALOG is None:
                _CATALOG = _build_catalog()
    return _CATALOG


def _require_product(product_id: str) -> str:
    group = PRODUCT_GROUPS.get(product_id)
    if group is None:
        raise Problem(404, "product_not_found")
    return group


def _require_supplier(supplier_id: str) -> dict[str, Any]:
    supplier = _catalog()["supplier_by_id"].get(supplier_id)
    if supplier is None:
        raise Problem(404, "supplier_not_found")
    return supplier


def _parse_decimal(value: str, code: str) -> Decimal:
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise Problem(422, code) from None
    if not number.is_finite():
        raise Problem(422, code)
    return number


def _parse_budget(value: str | None) -> Decimal | None:
    if value is None:
        return None
    budget = _parse_decimal(value, "invalid_budget_eur")
    if budget <= 0:
        raise Problem(422, "invalid_budget_eur")
    return budget


def _parse_cap(value: str) -> Decimal:
    cap = _parse_decimal(value, "invalid_concentration_cap")
    if cap <= 0 or cap > 1:
        raise Problem(422, "invalid_concentration_cap")
    return cap


def _history_summary(supplier_id: str, as_of: date) -> dict[str, Any]:
    rows = [
        row
        for row in _catalog()["deliveries"]
        if row["supplier_id"] == supplier_id
        and row["actual_date"] is not None
        and row["delivered_qty"] > 0
        and date.fromisoformat(row["actual_date"]) <= as_of
    ]
    if not rows:
        return {
            "supplier_id": supplier_id,
            "delivered_lines": 0,
            "on_time_lines": 0,
            "on_time_rate": None,
            "fulfill_rate": None,
            "defect_rate": None,
            "sample_size": 0,
            "insufficient_history": True,
            "history_from": None,
            "history_to": None,
            "data_origin": SUPPLIER_ORIGIN,
        }
    delivered_lines = len(rows)
    on_time_lines = sum(
        1
        for row in rows
        if date.fromisoformat(row["actual_date"]) <= date.fromisoformat(row["promised_date"])
    )
    ordered = sum(row["ordered_qty"] for row in rows)
    delivered = sum(row["delivered_qty"] for row in rows)
    defects = sum(row["defect_qty"] for row in rows)
    return {
        "supplier_id": supplier_id,
        "delivered_lines": delivered_lines,
        "on_time_lines": on_time_lines,
        "on_time_rate": _rate(Decimal(on_time_lines) / Decimal(delivered_lines)),
        "fulfill_rate": _rate(Decimal(delivered) / Decimal(ordered)),
        "defect_rate": _rate(Decimal(defects) / Decimal(delivered)),
        "sample_size": delivered_lines,
        "insufficient_history": False,
        "history_from": min(row["order_date"] for row in rows),
        "history_to": max(row["actual_date"] for row in rows),
        "data_origin": SUPPLIER_ORIGIN,
    }


def _paginate(items: list[dict[str, Any]], limit: int, offset: int):
    total = len(items)
    page = items[offset : offset + limit]
    paging = {
        "total": total,
        "limit": limit,
        "offset": offset,
        "returned": len(page),
        "has_more": offset + len(page) < total,
    }
    return page, paging


def _breakdown() -> dict[str, str]:
    return {
        "demand": DEMAND_ORIGIN,
        "suppliers": SUPPLIER_ORIGIN,
        "constraints": TASK_ORIGIN,
    }


def _envelope(
    payload: dict[str, Any],
    *,
    as_of_date: str | None,
    source: str,
    origin: str = SUPPLIER_ORIGIN,
    evidence_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = dict(payload)
    result.setdefault("as_of_date", as_of_date)
    result["data_origin"] = origin
    result["data_origin_breakdown"] = _breakdown()
    result["synthetic"] = True
    result["synthetic_note"] = SYNTHETIC_NOTE
    evidence = {
        "data_origin": origin,
        "as_of_date": as_of_date,
        "source": source,
        "catalog_digest": _catalog()["digest"],
        "synthetic": True,
    }
    if evidence_extra:
        evidence.update(evidence_extra)
    result["evidence"] = evidence
    return result


# ---------------------------------------------------------------------------
# Strict request schemas (extra="forbid"; identity never accepted)
# ---------------------------------------------------------------------------


class ProcurementRequest(Strict):
    @field_validator(
        "quantity",
        "required_qty",
        "deadline_days",
        "limit",
        "offset",
        check_fields=False,
        mode="before",
    )
    @classmethod
    def _reject_boolean(cls, value):
        if isinstance(value, bool):
            raise ValueError("boolean is not a quantity")
        return value

    @field_validator("as_of_date", check_fields=False)
    @classmethod
    def _iso_date(cls, value):
        if value is not None:
            if not isinstance(value, str) or DATE_RE.fullmatch(value) is None:
                raise ValueError("as_of_date must be YYYY-MM-DD")
            try:
                date.fromisoformat(value)
            except ValueError:
                raise ValueError("as_of_date must be a valid date") from None
        return value

    @field_validator("budget_eur", "concentration_cap", check_fields=False)
    @classmethod
    def _decimal_text(cls, value):
        if value is not None and (
            not isinstance(value, str) or DECIMAL_RE.fullmatch(value) is None
        ):
            raise ValueError("decimal string required")
        return value


class ProcurementDemand(ProcurementRequest):
    product_id: str | None = Field(default=None, min_length=1, max_length=MAX_ID)
    quantity: int | None = Field(default=None, ge=1, le=MAX_QTY)
    deadline_days: int | None = Field(default=None, ge=1, le=MAX_DAYS)
    budget_eur: str | None = Field(default=None, min_length=1, max_length=20)
    as_of_date: str | None = Field(default=None, min_length=10, max_length=10)


class ProcurementSupplierList(ProcurementRequest):
    product_group: str | None = Field(default=None, min_length=1, max_length=MAX_ID)
    status: Literal["active", "frozen"] | None = None
    as_of_date: str | None = Field(default=None, min_length=10, max_length=10)
    limit: int = Field(default=100, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class ProcurementSupplierProfile(ProcurementRequest):
    supplier_id: str = Field(min_length=1, max_length=MAX_ID)
    as_of_date: str = Field(min_length=10, max_length=10)


class ProcurementCompareCosts(ProcurementRequest):
    product_id: str = Field(min_length=1, max_length=MAX_ID)
    quantity: int = Field(ge=1, le=MAX_QTY)
    as_of_date: str = Field(min_length=10, max_length=10)
    supplier_ids: list[str] | None = Field(default=None, max_length=20)

    @field_validator("supplier_ids")
    @classmethod
    def _supplier_ids(cls, value):
        if value is not None:
            for item in value:
                if not isinstance(item, str) or not 1 <= len(item) <= MAX_ID:
                    raise ValueError("invalid supplier_id")
        return value


class ProcurementDeliveryRisk(ProcurementRequest):
    supplier_id: str = Field(min_length=1, max_length=MAX_ID)
    product_id: str = Field(min_length=1, max_length=MAX_ID)
    deadline_days: int = Field(ge=1, le=MAX_DAYS)
    as_of_date: str = Field(min_length=10, max_length=10)


def compare_generated_plans(plans: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare only returned strategies. Prefer shorter lead time on a cost tie."""
    valid = [p for p in plans if p["feasible"]]
    ranked = sorted(valid, key=lambda p: (Decimal(p["total_cost_eur"]), p["max_lead_time_days"]))
    within = [p for p in ranked if p["concentration_within_cap"] is True]

    def first(items):
        if not items:
            return None
        return {k: items[0][k] for k in ("strategy", "total_cost_eur", "max_lead_time_days")}

    base, capped = first(ranked), first(within)
    cost = days = None
    if base and capped:
        cost = _money(Decimal(capped["total_cost_eur"]) - Decimal(base["total_cost_eur"]))
        days = capped["max_lead_time_days"] - base["max_lead_time_days"]
    return dict(
        baseline=base,
        within_cap=capped,
        within_cap_count=len(within),
        cost_delta_eur=cost,
        lead_delta_days=days,
    )


class ProcurementOptions(ProcurementRequest):
    product_id: str = Field(min_length=1, max_length=MAX_ID)
    quantity: int = Field(ge=1, le=MAX_QTY)
    deadline_days: int = Field(ge=1, le=MAX_DAYS)
    as_of_date: str = Field(min_length=10, max_length=10)
    budget_eur: str | None = Field(default=None, min_length=1, max_length=20)
    concentration_cap: str = Field(default=DEFAULT_CONCENTRATION_CAP, max_length=10)


class ProcurementTradeoff(ProcurementOptions):
    pass


class ProcurementLine(Strict):
    supplier_id: str = Field(min_length=1, max_length=MAX_ID)
    quote_id: str = Field(min_length=1, max_length=MAX_ID)
    qty: int = Field(ge=1, le=MAX_QTY)

    @field_validator("qty", mode="before")
    @classmethod
    def _reject_boolean(cls, value):
        if isinstance(value, bool):
            raise ValueError("boolean is not a quantity")
        return value


class ProcurementSimulate(ProcurementRequest):
    product_id: str = Field(min_length=1, max_length=MAX_ID)
    required_qty: int = Field(ge=1, le=MAX_QTY)
    as_of_date: str = Field(min_length=10, max_length=10)
    lines: list[ProcurementLine] = Field(min_length=1, max_length=50)
    budget_eur: str | None = Field(default=None, min_length=1, max_length=20)
    deadline_days: int | None = Field(default=None, ge=1, le=MAX_DAYS)
    concentration_cap: str = Field(default=DEFAULT_CONCENTRATION_CAP, max_length=10)


# ---------------------------------------------------------------------------
# Deterministic strategy helpers
# ---------------------------------------------------------------------------


def _split_allocation(
    candidates: list[dict[str, Any]], quantity: int, cap: Decimal
) -> tuple[dict[str, int] | None, str | None]:
    """Greedy split respecting qty cap and spend-based concentration cap."""
    ordered = sorted(
        candidates,
        key=lambda item: (item["unit_price"], item["lead_time_days"], item["supplier_id"]),
    )
    max_qty_cap = int((Decimal(quantity) * cap).to_integral_value(rounding=ROUND_FLOOR))
    if max_qty_cap <= 0:
        return None, "concentration_cap_unreachable"
    alloc: dict[str, int] = {}
    remaining = quantity
    for candidate in ordered:
        if remaining <= 0:
            break
        room = min(
            candidate["max_qty_per_order"],
            candidate["capacity_per_week"],
            max_qty_cap,
        )
        take = min(remaining, room)
        if take < candidate["moq"]:
            if room >= candidate["moq"] and remaining >= candidate["moq"]:
                take = min(room, remaining)
            else:
                continue
        if take <= 0:
            continue
        alloc[candidate["supplier_id"]] = take
        remaining -= take
    if remaining > 0:
        return None, "concentration_cap_or_capacity_unmet"
    by_id = {candidate["supplier_id"]: candidate for candidate in ordered}
    for _ in range(100):
        spend = {
            supplier_id: Decimal(qty) * by_id[supplier_id]["unit_price"]
            + by_id[supplier_id]["fixed_shipping_eur"]
            for supplier_id, qty in alloc.items()
            if qty > 0
        }
        total = sum(spend.values(), Decimal("0"))
        if total <= 0:
            return None, "concentration_cap_unreachable"
        shares = {sid: amount / total for sid, amount in spend.items()}
        over = [sid for sid in alloc if shares.get(sid, Decimal("0")) > cap]
        if not over:
            return alloc, None
        supplier_id = max(over, key=lambda sid: (shares[sid], sid))
        supplier = by_id[supplier_id]
        excess_eur = spend[supplier_id] - cap * total
        move = int((excess_eur / supplier["unit_price"]).to_integral_value(rounding=ROUND_CEILING))
        move = max(1, min(move, alloc[supplier_id]))
        if alloc[supplier_id] - move < supplier["moq"]:
            move = alloc[supplier_id]
        remaining_move = move
        additions: dict[str, int] = {}
        for other in ordered:
            if remaining_move <= 0:
                break
            other_id = other["supplier_id"]
            if other_id == supplier_id:
                continue
            current = alloc.get(other_id, 0)
            room = (
                min(
                    other["max_qty_per_order"],
                    other["capacity_per_week"],
                    max_qty_cap,
                )
                - current
            )
            if room <= 0:
                continue
            add = min(remaining_move, room)
            if current == 0 and add < other["moq"]:
                if room < other["moq"] or remaining_move < other["moq"]:
                    continue
                add = min(room, remaining_move)
            additions[other_id] = add
            remaining_move -= add
        if remaining_move > 0:
            return None, "concentration_cap_unreachable"
        alloc[supplier_id] -= move
        if alloc[supplier_id] <= 0:
            del alloc[supplier_id]
        for other_id, add in additions.items():
            alloc[other_id] = alloc.get(other_id, 0) + add
    return None, "concentration_cap_unreachable"


class ProcurementDomain:
    """Read-only deterministic procurement calculator. Construction opens nothing."""

    def __init__(self, catalog=None):
        self._catalog = catalog

    def _data(self) -> dict[str, Any]:
        return self._catalog if self._catalog is not None else _catalog()

    # ------------------------------------------------------------------
    # Internal simulation shared by options / simulate / explain
    # ------------------------------------------------------------------

    def _simulate_metrics(
        self,
        *,
        product_id: str,
        required_qty: int,
        as_of: date,
        lines: list[tuple[str, str, int]],
        budget: Decimal | None,
        deadline_days: int | None,
        cap: Decimal,
    ) -> dict[str, Any]:
        catalog = self._data()
        supplier_by_id = catalog["supplier_by_id"]
        quote_by_id = catalog["quote_by_id"]
        violations: list[dict[str, Any]] = []
        line_rows: list[dict[str, Any]] = []
        per_supplier_qty: dict[str, int] = {}
        per_supplier_cost: dict[str, Decimal] = {}
        used_suppliers: list[str] = []
        allocated = 0
        checks = 0
        for supplier_id, quote_id, qty in lines:
            supplier = supplier_by_id.get(supplier_id)
            if supplier is None:
                raise Problem(404, "supplier_not_found")
            quote = quote_by_id.get(quote_id)
            if quote is None:
                raise Problem(404, "quote_not_found")
            if quote["supplier_id"] != supplier_id:
                raise Problem(422, "quote_supplier_mismatch")
            if quote["product_id"] != product_id:
                raise Problem(422, "quote_product_mismatch")
            if _quote_state(quote, as_of) != "valid":
                raise Problem(422, "quote_not_valid_for_as_of")
            if supplier["status"] != "active":
                raise Problem(422, "supplier_frozen")
            unit_price = _d(quote["unit_price_eur"])
            line_cost = (unit_price * qty).quantize(CENT, rounding=ROUND_HALF_UP)
            if supplier_id not in per_supplier_qty:
                used_suppliers.append(supplier_id)
                per_supplier_qty[supplier_id] = 0
                per_supplier_cost[supplier_id] = Decimal("0")
            per_supplier_qty[supplier_id] += qty
            per_supplier_cost[supplier_id] += line_cost
            allocated += qty
            checks += 2  # moq + max_qty_per_order
            if qty < quote["moq"]:
                violations.append(
                    {
                        "constraint": "moq",
                        "supplier_id": supplier_id,
                        "quote_id": quote_id,
                        "shortfall": quote["moq"] - qty,
                    }
                )
            if qty > quote["max_qty_per_order"]:
                violations.append(
                    {
                        "constraint": "max_qty_per_order",
                        "supplier_id": supplier_id,
                        "quote_id": quote_id,
                        "excess": qty - quote["max_qty_per_order"],
                    }
                )
            if deadline_days is not None:
                checks += 1
                if quote["lead_time_days"] > deadline_days:
                    violations.append(
                        {
                            "constraint": "lead_time",
                            "supplier_id": supplier_id,
                            "quote_id": quote_id,
                            "lead_time_excess_days": (quote["lead_time_days"] - deadline_days),
                        }
                    )
            line_rows.append(
                {
                    "supplier_id": supplier_id,
                    "product_id": product_id,
                    "quote_id": quote_id,
                    "qty": qty,
                    "unit_price_eur": _money(unit_price),
                    "line_cost_eur": _money(line_cost),
                    "lead_time_days": quote["lead_time_days"],
                    "currency": CURRENCY,
                    "data_origin": SUPPLIER_ORIGIN,
                }
            )
        for supplier_id in used_suppliers:
            checks += 1
            capacity = supplier_by_id[supplier_id]["capacity_per_week"]
            if per_supplier_qty[supplier_id] > capacity:
                violations.append(
                    {
                        "constraint": "capacity_per_week",
                        "supplier_id": supplier_id,
                        "excess": per_supplier_qty[supplier_id] - capacity,
                    }
                )
        line_cost_total = sum(per_supplier_cost.values(), Decimal("0"))
        fixed_cost_total = Decimal("0")
        supplier_spend: dict[str, Decimal] = {}
        for supplier_id in used_suppliers:
            fixed = _d(supplier_by_id[supplier_id]["fixed_shipping_eur"])
            fixed_cost_total += fixed
            supplier_spend[supplier_id] = per_supplier_cost[supplier_id] + fixed
        total_cost = line_cost_total + fixed_cost_total
        gap_qty = max(0, required_qty - allocated)
        gap_rate = Decimal(gap_qty) / Decimal(required_qty)
        checks += 1
        if gap_qty > 0:
            violations.append(
                {
                    "constraint": "demand_gap",
                    "gap_qty": gap_qty,
                    "gap_rate": _rate(gap_rate),
                }
            )
        budget_violation = False
        over_budget = Decimal("0")
        utilization = None
        if budget is not None:
            checks += 1
            utilization = total_cost / budget
            if total_cost > budget:
                budget_violation = True
                over_budget = total_cost - budget
                violations.append(
                    {
                        "constraint": "budget",
                        "over_budget_eur": _money(over_budget),
                        "currency": CURRENCY,
                    }
                )
        checks += 1
        if total_cost > 0:
            shares = {
                supplier_id: supplier_spend[supplier_id] / total_cost
                for supplier_id in used_suppliers
            }
            concentration = max(shares.values())
            hhi = sum((share * share for share in shares.values()), Decimal("0"))
        else:
            concentration = None
            hhi = None
        concentration_violation = concentration is not None and concentration > cap
        if concentration_violation:
            violations.append(
                {
                    "constraint": "supplier_concentration",
                    "concentration": _rate(concentration),
                    "concentration_cap": _rate(cap),
                }
            )
        if allocated > 0:
            quantity_concentration = max(
                Decimal(qty) / Decimal(allocated) for qty in per_supplier_qty.values()
            )
        else:
            quantity_concentration = None
        weights: list[tuple[Decimal, Decimal]] = []
        for supplier_id in used_suppliers:
            summary = _history_summary(supplier_id, as_of)
            if summary["on_time_rate"] is not None:
                weights.append((supplier_spend[supplier_id], _d(summary["on_time_rate"])))
        if weights:
            weight_sum = sum((weight for weight, _ in weights), Decimal("0"))
            if weight_sum > 0:
                expected_on_time = (
                    sum((weight * value for weight, value in weights), Decimal("0")) / weight_sum
                )
            else:
                expected_on_time = None
            coverage = weight_sum / total_cost if total_cost > 0 else Decimal("0")
            insufficient_history = False
        else:
            expected_on_time = None
            coverage = None
            insufficient_history = True
        satisfied = checks - len(violations)
        satisfaction_rate = Decimal(satisfied) / Decimal(checks) if checks > 0 else Decimal("1")
        return {
            "lines": line_rows,
            "allocated_qty": allocated,
            "total_line_cost_eur": _money(line_cost_total),
            "fixed_cost_eur": _money(fixed_cost_total),
            "total_cost_eur": _money(total_cost),
            "currency": CURRENCY,
            "gap_qty": gap_qty,
            "gap_rate": _rate(gap_rate),
            "budget_eur": _money(budget) if budget is not None else None,
            "budget_violation": budget_violation,
            "over_budget_eur": _money(over_budget),
            "budget_utilization": _rate(utilization) if utilization is not None else None,
            "budget_note": "budget_not_applicable" if budget is None else None,
            "supplier_spend_eur": {
                supplier_id: _money(amount) for supplier_id, amount in supplier_spend.items()
            },
            "supplier_concentration": (_rate(concentration) if concentration is not None else None),
            "quantity_concentration": (
                _rate(quantity_concentration) if quantity_concentration is not None else None
            ),
            "hhi": _rate(hhi) if hhi is not None else None,
            "concentration_cap": _rate(cap),
            "concentration_violation": concentration_violation,
            "expected_on_time_rate": (
                _rate(expected_on_time) if expected_on_time is not None else None
            ),
            "on_time_weight_coverage": (_rate(coverage) if coverage is not None else None),
            "insufficient_history": insufficient_history,
            "violations": violations,
            "constraint_report": violations,
            "constraint_satisfaction_rate": _rate(satisfaction_rate),
            "feasible": not violations,
            "preview_only": True,
            "writes": False,
        }

    # ------------------------------------------------------------------
    # Tool 1: get_procurement_demand
    # ------------------------------------------------------------------

    def get_procurement_demand(self, actor, request) -> dict[str, Any]:
        required = ("product_id", "quantity", "deadline_days", "budget_eur", "as_of_date")
        provided = {
            key: getattr(request, key) for key in required if getattr(request, key) is not None
        }
        missing = [key for key in required if getattr(request, key) is None]
        if missing:
            return _envelope(
                {
                    "status": "clarification_required",
                    "missing": missing,
                    "provided": provided,
                    "clarification": {
                        "product_id": "single product id from synthetic catalog",
                        "quantity": "integer units >= 1",
                        "deadline_days": "integer days >= 1",
                        "budget_eur": "decimal string EUR > 0",
                        "as_of_date": "ISO date YYYY-MM-DD",
                    },
                    "note": f"{DEMAND_NOTE} 缺失必需项不补零。",
                },
                as_of_date=request.as_of_date,
                source="demand_validation",
                origin=DEMAND_ORIGIN,
            )
        product_group = _require_product(request.product_id)
        budget = _parse_budget(request.budget_eur)
        return _envelope(
            {
                "status": "ok",
                "demand": {
                    "product_id": request.product_id,
                    "product_group": product_group,
                    "quantity": request.quantity,
                    "deadline_days": request.deadline_days,
                    "data_origin": DEMAND_ORIGIN,
                },
                "constraints": {
                    "budget_eur": _money(budget),
                    "currency": CURRENCY,
                    "deadline_days": request.deadline_days,
                    "data_origin": TASK_ORIGIN,
                },
                "note": DEMAND_NOTE,
            },
            as_of_date=request.as_of_date,
            source="demand_validation",
            origin=DEMAND_ORIGIN,
        )

    # ------------------------------------------------------------------
    # Tool 2: list_suppliers
    # ------------------------------------------------------------------

    def list_suppliers(self, actor, request) -> dict[str, Any]:
        rows = []
        for supplier in self._data()["suppliers"]:
            if request.status is not None and supplier["status"] != request.status:
                continue
            if (
                request.product_group is not None
                and request.product_group not in supplier["product_groups"]
            ):
                continue
            rows.append(dict(supplier))
        page, paging = _paginate(rows, request.limit, request.offset)
        return _envelope(
            {
                "rows": page,
                **paging,
                "filters": {
                    "product_group": request.product_group,
                    "status": request.status,
                },
            },
            as_of_date=request.as_of_date,
            source="synthetic_supplier_master",
            evidence_extra={"rule_version": RULE_VERSION},
        )

    # ------------------------------------------------------------------
    # Tool 3: get_supplier_profile
    # ------------------------------------------------------------------

    def get_supplier_profile(self, actor, request) -> dict[str, Any]:
        supplier = _require_supplier(request.supplier_id)
        as_of = date.fromisoformat(request.as_of_date)
        visible_quotes = []
        for quote in self._data()["quotes"]:
            if quote["supplier_id"] != request.supplier_id:
                continue
            if date.fromisoformat(quote["valid_from"]) > as_of:
                continue  # future quotes are never revealed
            visible_quotes.append(
                {
                    "quote_id": quote["quote_id"],
                    "product_id": quote["product_id"],
                    "unit_price_eur": quote["unit_price_eur"],
                    "currency": quote["currency"],
                    "lead_time_days": quote["lead_time_days"],
                    "moq": quote["moq"],
                    "max_qty_per_order": quote["max_qty_per_order"],
                    "quality_score": quote["quality_score"],
                    "valid_from": quote["valid_from"],
                    "valid_to": quote["valid_to"],
                    "validity_status": _quote_state(quote, as_of),
                    "data_origin": SUPPLIER_ORIGIN,
                }
            )
        visible_quotes.sort(key=lambda row: (row["product_id"], row["quote_id"]))
        history = _history_summary(request.supplier_id, as_of)
        return _envelope(
            {
                "supplier": dict(supplier),
                "quotes": visible_quotes,
                "quote_count": len(visible_quotes),
                "history_summary": history,
                "note": "报价仅返回 valid_from<=as_of 的版本（过期标 expired，未生效不返回）。",
            },
            as_of_date=request.as_of_date,
            source="synthetic_supplier_profile",
            evidence_extra={"future_quotes_hidden": True},
        )

    # ------------------------------------------------------------------
    # Tool 4: compare_supplier_costs
    # ------------------------------------------------------------------

    def compare_supplier_costs(self, actor, request) -> dict[str, Any]:
        _require_product(request.product_id)
        as_of = date.fromisoformat(request.as_of_date)
        selected = None
        if request.supplier_ids is not None:
            selected = set(request.supplier_ids)
            for supplier_id in selected:
                _require_supplier(supplier_id)
        catalog = self._data()
        rows = []
        for quote in catalog["quotes"]:
            if quote["product_id"] != request.product_id:
                continue
            if selected is not None and quote["supplier_id"] not in selected:
                continue
            if date.fromisoformat(quote["valid_from"]) > as_of:
                continue
            if _quote_state(quote, as_of) != "valid":
                continue
            supplier = catalog["supplier_by_id"][quote["supplier_id"]]
            if supplier["status"] != "active":
                continue
            unit_price = _d(quote["unit_price_eur"])
            line_cost = (unit_price * request.quantity).quantize(CENT, rounding=ROUND_HALF_UP)
            fixed = _d(supplier["fixed_shipping_eur"])
            total = line_cost + fixed
            rows.append(
                {
                    "supplier_id": quote["supplier_id"],
                    "supplier_name": supplier["name"],
                    "quote_id": quote["quote_id"],
                    "product_id": request.product_id,
                    "quantity": request.quantity,
                    "unit_price_eur": _money(unit_price),
                    "line_cost_eur": _money(line_cost),
                    "fixed_shipping_eur": _money(fixed),
                    "total_cost_eur": _money(total),
                    "currency": CURRENCY,
                    "lead_time_days": quote["lead_time_days"],
                    "moq": quote["moq"],
                    "max_qty_per_order": quote["max_qty_per_order"],
                    "quality_score": quote["quality_score"],
                    "valid_from": quote["valid_from"],
                    "valid_to": quote["valid_to"],
                    "meets_moq": request.quantity >= quote["moq"],
                    "within_max_qty": request.quantity <= quote["max_qty_per_order"],
                    "data_origin": SUPPLIER_ORIGIN,
                }
            )
        rows.sort(key=lambda row: (_d(row["total_cost_eur"]), row["supplier_id"]))
        payload: dict[str, Any] = {
            "rows": rows,
            "total": len(rows),
            "quantity": request.quantity,
            "cheapest_supplier_id": rows[0]["supplier_id"] if rows else None,
            "cheapest_total_cost_eur": rows[0]["total_cost_eur"] if rows else None,
            "status": "ok" if rows else "insufficient_data",
            "reason": None if rows else "no_valid_quote",
            "note": "总成本=单价*量+固定运费（均为合成口径，币种 EUR）。",
        }
        return _envelope(
            payload,
            as_of_date=request.as_of_date,
            source="synthetic_cost_comparison",
        )

    # ------------------------------------------------------------------
    # Tool 5: evaluate_delivery_risk
    # ------------------------------------------------------------------

    def evaluate_delivery_risk(self, actor, request) -> dict[str, Any]:
        _require_product(request.product_id)
        _require_supplier(request.supplier_id)
        as_of = date.fromisoformat(request.as_of_date)
        catalog = self._data()
        quote = None
        for item in catalog["quotes"]:
            if (
                item["supplier_id"] == request.supplier_id
                and item["product_id"] == request.product_id
                and _quote_state(item, as_of) == "valid"
            ):
                quote = item
                break
        history = _history_summary(request.supplier_id, as_of)
        reasons: list[str] = []
        if quote is None:
            risk_level = "unknown"
            reasons.append("no_valid_quote")
            payload = {
                "status": "insufficient_data",
                "main_reason": "no_valid_quote",
                "supplier_id": request.supplier_id,
                "product_id": request.product_id,
                "quote_id": None,
                "lead_time_days": None,
                "deadline_days": request.deadline_days,
                "lead_time_margin_days": None,
                "can_deliver_in_time": None,
                "on_time_rate": history["on_time_rate"],
                "sample_size": history["sample_size"],
                "insufficient_history": history["insufficient_history"],
                "risk_level": risk_level,
                "risk_reasons": reasons,
            }
            return _envelope(
                payload,
                as_of_date=request.as_of_date,
                source="synthetic_delivery_risk",
            )
        lead_time = quote["lead_time_days"]
        margin = request.deadline_days - lead_time
        can_deliver = lead_time <= request.deadline_days
        if not can_deliver:
            risk_level = "high"
            reasons.append("lead_time_exceeds_deadline")
        elif history["insufficient_history"] or history["on_time_rate"] is None:
            risk_level = "unknown"
            reasons.append("insufficient_history")
        else:
            on_time = _d(history["on_time_rate"])
            if on_time >= Decimal("0.90"):
                risk_level = "low"
            elif on_time >= Decimal("0.75"):
                risk_level = "medium"
            else:
                risk_level = "high"
            reasons.append("history_on_time_rate")
        payload = {
            "status": "ok",
            "main_reason": reasons[0],
            "supplier_id": request.supplier_id,
            "product_id": request.product_id,
            "quote_id": quote["quote_id"],
            "lead_time_days": lead_time,
            "deadline_days": request.deadline_days,
            "lead_time_margin_days": margin,
            "can_deliver_in_time": can_deliver,
            "on_time_rate": history["on_time_rate"],
            "sample_size": history["sample_size"],
            "insufficient_history": history["insufficient_history"],
            "risk_level": risk_level,
            "risk_reasons": reasons,
            "note": "历史准时率为合成履约记录按 actual_date<=as_of 截止统计；无样本返回 null。",
        }
        return _envelope(
            payload,
            as_of_date=request.as_of_date,
            source="synthetic_delivery_risk",
        )

    # ------------------------------------------------------------------
    # Tool 6: generate_procurement_options
    # ------------------------------------------------------------------

    def _eligible_candidates(
        self,
        *,
        product_id: str,
        quantity: int,
        deadline_days: int,
        as_of: date,
        budget: Decimal | None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        catalog = self._data()
        candidates: list[dict[str, Any]] = []
        exclusions: list[dict[str, Any]] = []
        for quote in catalog["quotes"]:
            if quote["product_id"] != product_id:
                continue
            if date.fromisoformat(quote["valid_from"]) > as_of:
                continue  # future quotes are never revealed
            supplier = catalog["supplier_by_id"][quote["supplier_id"]]
            state = _quote_state(quote, as_of)
            unit_price = _d(quote["unit_price_eur"])
            fixed = _d(supplier["fixed_shipping_eur"])
            cost = (unit_price * quantity).quantize(CENT, rounding=ROUND_HALF_UP) + fixed
            reasons: list[str] = []
            if supplier["status"] != "active":
                reasons.append("supplier_frozen")
            if state == "expired":
                reasons.append("quote_expired")
            if quantity < quote["moq"]:
                reasons.append("below_moq")
            if quantity > quote["max_qty_per_order"]:
                reasons.append("exceeds_max_qty")
            if quantity > supplier["capacity_per_week"]:
                reasons.append("exceeds_capacity")
            if quote["lead_time_days"] > deadline_days:
                reasons.append("exceeds_deadline")
            if budget is not None and cost > budget:
                reasons.append("over_budget")
            if reasons:
                exclusions.append(
                    {
                        "supplier_id": quote["supplier_id"],
                        "quote_id": quote["quote_id"],
                        "valid_from": quote["valid_from"],
                        "valid_to": quote["valid_to"],
                        "reasons": reasons,
                        "data_origin": SUPPLIER_ORIGIN,
                    }
                )
                continue
            candidates.append(
                {
                    "supplier_id": quote["supplier_id"],
                    "quote_id": quote["quote_id"],
                    "product_id": product_id,
                    "unit_price": unit_price,
                    "unit_price_eur": _money(unit_price),
                    "lead_time_days": quote["lead_time_days"],
                    "moq": quote["moq"],
                    "max_qty_per_order": quote["max_qty_per_order"],
                    "capacity_per_week": supplier["capacity_per_week"],
                    "fixed_shipping_eur": fixed,
                    "quality_score": quote["quality_score"],
                    "history": _history_summary(quote["supplier_id"], as_of),
                }
            )
        return candidates, exclusions

    def _plan_payload(
        self,
        *,
        strategy: str,
        product_id: str,
        quantity: int,
        as_of: date,
        allocations: list[tuple[str, str, int]],
        budget: Decimal | None,
        deadline_days: int,
        cap: Decimal,
        cap_enforced: bool,
    ) -> dict[str, Any]:
        metrics = self._simulate_metrics(
            product_id=product_id,
            required_qty=quantity,
            as_of=as_of,
            lines=allocations,
            budget=budget,
            deadline_days=deadline_days,
            cap=cap if cap_enforced else Decimal("1"),
        )
        lines = metrics["lines"]
        supplier_ids = sorted({line["supplier_id"] for line in lines})
        payload = {
            "strategy": strategy,
            "cap_enforced": cap_enforced,
            "concentration_within_cap": (
                None
                if metrics["supplier_concentration"] is None
                else _d(metrics["supplier_concentration"]) <= cap
            ),
            "supplier_ids": supplier_ids,
            "max_lead_time_days": max(line["lead_time_days"] for line in lines),
            **metrics,
            "concentration_cap": _rate(cap),
            "data_origin": SUPPLIER_ORIGIN,
        }
        return payload

    def generate_procurement_options(self, actor, request) -> dict[str, Any]:
        product_group = _require_product(request.product_id)
        as_of = date.fromisoformat(request.as_of_date)
        budget = _parse_budget(request.budget_eur)
        cap = _parse_cap(request.concentration_cap)
        candidates, exclusions = self._eligible_candidates(
            product_id=request.product_id,
            quantity=request.quantity,
            deadline_days=request.deadline_days,
            as_of=as_of,
            budget=budget,
        )
        plans: list[dict[str, Any]] = []
        missing: dict[str, str] = {}
        if candidates:
            by_price = sorted(
                candidates,
                key=lambda item: (
                    item["unit_price"],
                    item["lead_time_days"],
                    item["supplier_id"],
                ),
            )
            best_price = by_price[0]
            plans.append(
                self._plan_payload(
                    strategy="min_unit_price",
                    product_id=request.product_id,
                    quantity=request.quantity,
                    as_of=as_of,
                    allocations=[
                        (best_price["supplier_id"], best_price["quote_id"], request.quantity)
                    ],
                    budget=budget,
                    deadline_days=request.deadline_days,
                    cap=cap,
                    cap_enforced=False,
                )
            )
            by_fast = sorted(
                candidates,
                key=lambda item: (
                    item["lead_time_days"],
                    item["unit_price"],
                    item["supplier_id"],
                ),
            )
            fastest = by_fast[0]
            plans.append(
                self._plan_payload(
                    strategy="fastest_delivery",
                    product_id=request.product_id,
                    quantity=request.quantity,
                    as_of=as_of,
                    allocations=[(fastest["supplier_id"], fastest["quote_id"], request.quantity)],
                    budget=budget,
                    deadline_days=request.deadline_days,
                    cap=cap,
                    cap_enforced=False,
                )
            )
            stable = [
                item
                for item in candidates
                if not item["history"]["insufficient_history"]
                and item["history"]["on_time_rate"] is not None
            ]
            if stable:
                stable.sort(
                    key=lambda item: (
                        -_d(item["history"]["on_time_rate"]),
                        _d(item["history"]["defect_rate"]),
                        item["unit_price"],
                        item["supplier_id"],
                    )
                )
                pick = stable[0]
                plans.append(
                    self._plan_payload(
                        strategy="history_stability",
                        product_id=request.product_id,
                        quantity=request.quantity,
                        as_of=as_of,
                        allocations=[(pick["supplier_id"], pick["quote_id"], request.quantity)],
                        budget=budget,
                        deadline_days=request.deadline_days,
                        cap=cap,
                        cap_enforced=False,
                    )
                )
            else:
                missing["history_stability"] = "insufficient_history"
            alloc, reason = _split_allocation(candidates, request.quantity, cap)
            if alloc is not None:
                candidate_by_id = {item["supplier_id"]: item for item in candidates}
                allocations = [
                    (
                        supplier_id,
                        candidate_by_id[supplier_id]["quote_id"],
                        qty,
                    )
                    for supplier_id, qty in sorted(alloc.items())
                ]
                multi_plan = self._plan_payload(
                    strategy="multi_constraint",
                    product_id=request.product_id,
                    quantity=request.quantity,
                    as_of=as_of,
                    allocations=allocations,
                    budget=budget,
                    deadline_days=request.deadline_days,
                    cap=cap,
                    cap_enforced=True,
                )
                if multi_plan["feasible"]:
                    plans.append(multi_plan)
                else:
                    reasons = [item["constraint"] for item in multi_plan["violations"]]
                    missing["multi_constraint"] = (
                        reasons[0] if reasons else "infeasible_after_split"
                    )
            else:
                missing["multi_constraint"] = reason or "concentration_cap_unreachable"
        else:
            for strategy in STRATEGIES:
                missing[strategy] = "no_feasible_candidate"
        exclusion_summary: dict[str, int] = {}
        for item in exclusions:
            for reason in item["reasons"]:
                exclusion_summary[reason] = exclusion_summary.get(reason, 0) + 1
        plan_count = len(plans)
        shortfall = max(0, MIN_EXPECTED_PLANS - plan_count)
        if plan_count == 0:
            gap_note = "无可行方案：所有候选均被不可行条件排除或无不生效报价，不编造方案。"
        elif missing:
            gap_note = f"生成 {plan_count}/{len(STRATEGIES)} 个策略方案；缺失策略：{missing}。"
            if shortfall > 0:
                gap_note += f" 可行方案少于 {MIN_EXPECTED_PLANS} 个，存在缺口。"
        else:
            gap_note = None
        payload = {
            "status": "ok" if plans else "no_feasible_plan",
            "writes": False,
            "preview_only": True,
            "product_id": request.product_id,
            "product_group": product_group,
            "demand": {
                "quantity": request.quantity,
                "deadline_days": request.deadline_days,
                "data_origin": DEMAND_ORIGIN,
            },
            "budget_eur": _money(budget) if budget is not None else None,
            "currency": CURRENCY,
            "concentration_cap": _rate(cap),
            "plans": plans,
            "plan_count": plan_count,
            "available_strategies": [plan["strategy"] for plan in plans],
            "missing_strategies": missing,
            "minimum_expected_plans": MIN_EXPECTED_PLANS,
            "plan_gap": {
                "shortfall": shortfall,
                "note": gap_note,
            },
            "excluded": exclusions,
            "excluded_count": len(exclusions),
            "exclusion_summary": exclusion_summary,
            "candidate_count": len(candidates),
            "future_quotes_hidden": True,
            "note": (
                "先按冻结/过期/MOQ/产能/期限/预算排除不可行报价，再生成四策略方案；"
                "多约束方案强制集中度上限，其余策略如实报告集中度。"
            ),
        }
        return _envelope(
            payload,
            as_of_date=request.as_of_date,
            source="deterministic_procurement_engine",
            evidence_extra={
                "rule_version": RULE_VERSION,
                "strategies": list(STRATEGIES),
                "exclusion_rules": [
                    "supplier_frozen",
                    "quote_expired",
                    "below_moq",
                    "exceeds_max_qty",
                    "exceeds_capacity",
                    "exceeds_deadline",
                    "over_budget",
                ],
            },
        )

    # ------------------------------------------------------------------
    # Tool 7: simulate_procurement_plan
    # ------------------------------------------------------------------

    def simulate_procurement_plan(self, actor, request) -> dict[str, Any]:
        product_group = _require_product(request.product_id)
        as_of = date.fromisoformat(request.as_of_date)
        budget = _parse_budget(request.budget_eur)
        cap = _parse_cap(request.concentration_cap)
        allocations = [(line.supplier_id, line.quote_id, line.qty) for line in request.lines]
        metrics = self._simulate_metrics(
            product_id=request.product_id,
            required_qty=request.required_qty,
            as_of=as_of,
            lines=allocations,
            budget=budget,
            deadline_days=request.deadline_days,
            cap=cap,
        )
        payload = {
            "status": "preview_only",
            "product_id": request.product_id,
            "product_group": product_group,
            "required_qty": request.required_qty,
            "deadline_days": request.deadline_days,
            **metrics,
        }
        return _envelope(
            payload,
            as_of_date=request.as_of_date,
            source="deterministic_procurement_simulation",
            evidence_extra={"rule_version": RULE_VERSION},
        )

    # ------------------------------------------------------------------
    # Tool 8: explain_procurement_tradeoff
    # ------------------------------------------------------------------

    def explain_procurement_tradeoff(self, actor, request) -> dict[str, Any]:
        options = self.generate_procurement_options(actor, request)
        notes = {
            "min_unit_price": {
                "pros": "最低单价候选，模拟总成本低",
                "cons": "单一供应商，集中度高，交期与稳定性未优化",
            },
            "fastest_delivery": {
                "pros": "最短交期",
                "cons": "单价可能偏高，单一供应商依赖",
            },
            "history_stability": {
                "pros": "历史准时率最高且样本充足",
                "cons": "成本与交期非最优，历史不代表未来",
            },
            "multi_constraint": {
                "pros": "满足集中度上限并拆单分散风险",
                "cons": "拆单增加固定运费，总成本可能更高",
            },
        }
        rows = []
        for plan in options["plans"]:
            strategy = plan["strategy"]
            rows.append(
                {
                    "strategy": strategy,
                    "feasible": plan["feasible"],
                    "total_cost_eur": plan["total_cost_eur"],
                    "currency": plan["currency"],
                    "max_lead_time_days": plan["max_lead_time_days"],
                    "expected_on_time_rate": plan["expected_on_time_rate"],
                    "supplier_concentration": plan["supplier_concentration"],
                    "concentration_within_cap": plan["concentration_within_cap"],
                    "cap_enforced": plan["cap_enforced"],
                    "hhi": plan["hhi"],
                    "gap_rate": plan["gap_rate"],
                    "supplier_count": len(plan["supplier_ids"]),
                    "supplier_ids": plan["supplier_ids"],
                    "pros": notes[strategy]["pros"],
                    "cons": notes[strategy]["cons"],
                    "data_origin": SUPPLIER_ORIGIN,
                }
            )
        payload = {
            "status": options["status"],
            "product_id": request.product_id,
            "product_group": options["product_group"],
            "demand": options["demand"],
            "budget_eur": options["budget_eur"],
            "currency": CURRENCY,
            "concentration_cap": options["concentration_cap"],
            "columns": [
                "strategy",
                "feasible",
                "total_cost_eur",
                "max_lead_time_days",
                "expected_on_time_rate",
                "supplier_concentration",
                "concentration_within_cap",
                "hhi",
                "gap_rate",
                "supplier_count",
                "pros",
                "cons",
            ],
            "rows": rows,
            "plan_count": options["plan_count"],
            "missing_strategies": options["missing_strategies"],
            "plan_gap": options["plan_gap"],
            "exclusion_summary": options["exclusion_summary"],
            "note": "对照表为模拟口径结构化数据，不构成真实降本或全局最优声明。",
        }
        return _envelope(
            payload,
            as_of_date=request.as_of_date,
            source="deterministic_procurement_tradeoff",
            evidence_extra={"rule_version": RULE_VERSION},
        )
