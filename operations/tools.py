"""Only READ tools can cross into the model or Harness."""

from pydantic import Field, ValidationError

from app.agent.contracts import RiskLevel, ToolSpec
from operations.procurement import (
    ProcurementCompareCosts,
    ProcurementDeliveryRisk,
    ProcurementDemand,
    ProcurementDomain,
    ProcurementOptions,
    ProcurementSimulate,
    ProcurementSupplierList,
    ProcurementSupplierProfile,
    ProcurementTradeoff,
)
from operations.schemas import (
    EvaluatePolicyCandidate,
    ForecastDemand,
    PrepareReplenishmentPlan,
    QueryInTransit,
    QueryInventoryPosition,
    QuerySalesHistory,
    Search,
    Strict,
)
from operations.security import Problem, reject_secrets
from operations.vn2_domain import Vn2Domain


def _model_schema(schema):
    """Drop display titles only at schema nodes, never user field names."""
    if not isinstance(schema, dict):
        return schema
    result = schema.copy()
    result.pop("title", None)
    for key in ("properties", "$defs", "patternProperties"):
        if key in schema:
            result[key] = {name: _model_schema(child) for name, child in schema[key].items()}
    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        if key in schema:
            result[key] = [_model_schema(child) for child in schema[key]]
    for key in ("items", "additionalProperties"):
        if key in schema:
            result[key] = _model_schema(schema[key])
    return result


class Echo(Strict):
    text: str = Field(min_length=1, max_length=500)


class Empty(Strict):
    pass


PROCUREMENT_METHODS = {
    "procurement_get_demand": "get_procurement_demand",
    "procurement_list_suppliers": "list_suppliers",
    "procurement_get_supplier_profile": "get_supplier_profile",
    "procurement_compare_costs": "compare_supplier_costs",
    "procurement_evaluate_delivery_risk": "evaluate_delivery_risk",
    "procurement_generate_options": "generate_procurement_options",
    "procurement_simulate_plan": "simulate_procurement_plan",
    "procurement_explain_tradeoff": "explain_procurement_tradeoff",
}

VN2_KEYWORDS = (
    "销量",
    "库存",
    "在途",
    "补货",
    "预测",
    "门店",
    "vn2",
    "inventory",
    "in transit",
    "sales history",
    "replenish",
    "forecast",
    "in_transit",
    "sales_history",
)
PROCUREMENT_KEYWORDS = (
    "采购",
    "供应商",
    "报价",
    "交期",
    "准时率",
    "procurement",
    "supplier",
    "vendor",
    "lead time",
    "交货期",
    "供货商",
    "供方",
    "询价",
)
VN2_BUSINESS_TOOLS = frozenset(
    {
        "query_sales_history",
        "query_inventory_position",
        "query_in_transit",
        "forecast_demand",
        "evaluate_policy_candidate",
        "prepare_replenishment_plan",
    }
)


class Tools:
    def __init__(self, knowledge, vn2=None, procurement=None):
        self.knowledge = knowledge
        self._vn2 = vn2
        self._procurement_service = procurement
        self.entries = {
            "platform_status": (
                Empty,
                "仅在询问平台能力或状态时读取；业务查询无需先调用此工具",
            ),
            "search_knowledge": (Search, "检索已授权的平台规则，返回可核验引用"),
            "synthetic_echo": (Echo, "synthetic 演示：回显文本，不执行任何业务动作"),
            "query_sales_history": (
                QuerySalesHistory,
                "只读查询 VN2 历史周销量（as_of<=133，有限分页，缺周不补零）",
            ),
            "query_inventory_position": (
                QueryInventoryPosition,
                "只读查询派生库存初态（derived-asof-{week}，非真实库存快照）",
            ),
            "query_in_transit": (
                QueryInTransit,
                "只读查询派生在途（P3 无在途派生，恒为 0，非真实快照）",
            ),
            "forecast_demand": (
                ForecastDemand,
                "确定性预测店品周需求（注册候选方法，as_of<=133，horizon 1-8）",
            ),
            "evaluate_policy_candidate": (
                EvaluatePolicyCandidate,
                "在开发/验证许可窗回放候选策略（历史代理模拟，非官方回放）",
            ),
            "prepare_replenishment_plan": (
                PrepareReplenishmentPlan,
                "生成补货方案预览与摘要证据（不落库、不执行、writes=false）",
            ),
            "procurement_get_demand": (
                ProcurementDemand,
                "采购域：按需校验并回显需求（缺项澄清，不补零）；非方案生成前置步骤，不用于暂记参数",
            ),
            "procurement_list_suppliers": (
                ProcurementSupplierList,
                "采购域：列出合成供应商主数据（可按品类/状态过滤）",
            ),
            "procurement_get_supplier_profile": (
                ProcurementSupplierProfile,
                "采购域：供应商画像、as_of 有效报价与履约汇总",
            ),
            "procurement_compare_costs": (
                ProcurementCompareCosts,
                "采购域：比较供应商总成本（单价×量+固定运费，EUR），无需预查供应商列表",
            ),
            "procurement_evaluate_delivery_risk": (
                ProcurementDeliveryRisk,
                "采购域：评估交期与历史准时率风险",
            ),
            "procurement_generate_options": (
                ProcurementOptions,
                "采购域：生成四策略采购方案并说明不可行缺口",
            ),
            "procurement_simulate_plan": (
                ProcurementSimulate,
                "采购域：模拟方案成本/缺口/预算/集中度/HHI",
            ),
            "procurement_explain_tradeoff": (
                ProcurementTradeoff,
                "采购域：输出方案权衡对照表数据",
            ),
        }

    def _domain(self):
        if self._vn2 is None:
            self._vn2 = Vn2Domain()
        return self._vn2

    def _procurement(self):
        if self._procurement_service is None:
            self._procurement_service = ProcurementDomain()
        return self._procurement_service

    def _menu(self, message=None):
        if message is None:
            return self.entries
        text = message.casefold()
        has_vn2 = any(keyword in text for keyword in VN2_KEYWORDS)
        has_procurement = any(keyword in text for keyword in PROCUREMENT_KEYWORDS)
        if has_procurement and not has_vn2:
            hidden = VN2_BUSINESS_TOOLS
        elif has_vn2 and not has_procurement:
            hidden = PROCUREMENT_METHODS
        else:
            return self.entries
        return {name: entry for name, entry in self.entries.items() if name not in hidden}

    def specs(self, message=None):
        return [
            ToolSpec(name, description, schema.model_json_schema(), RiskLevel.READ)
            for name, (schema, description) in self._menu(message).items()
        ]

    def metadata(self):
        return [spec.to_metadata() | {"parameters": spec.parameters} for spec in self.specs()]

    def openai(self, message=None):
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": _model_schema(spec.parameters),
                },
            }
            for spec in self.specs(message)
        ]

    def execute(self, actor, name, arguments):
        reject_secrets(arguments)
        if name not in self.entries:
            raise Problem(422, "unknown_or_write_tool_forbidden")
        try:
            request = self.entries[name][0].model_validate(arguments)
        except ValidationError:
            raise Problem(422, "invalid_tool_arguments") from None
        if name == "platform_status":
            return {
                "phase": "generic_platform",
                "business": "vn2_and_procurement_read_tools",
                "business_scope": "vn2+procurement read-only; no writes",
                "domains": ["vn2", "procurement"],
                "writes": False,
                "fine_tuning": "deferred",
                "data_origin": "synthetic:platform",
            }
        if name == "synthetic_echo":
            return {"text": request.text, "data_origin": "synthetic:platform", "side_effects": 0}
        if name == "search_knowledge":
            return self.knowledge.search(actor, request.query, request.strategy, request.top_k)
        if name in PROCUREMENT_METHODS:
            method = getattr(self._procurement(), PROCUREMENT_METHODS[name])
            return method(actor, request)
        return getattr(self._domain(), name)(actor, request)
