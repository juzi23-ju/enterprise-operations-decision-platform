"""Server-generated counterfactuals for synthetic order feedback only."""

from decimal import Decimal
from typing import Literal

from pydantic import Field

from operations.case_gate import CaseGate, scope_from_payload
from operations.schemas import Strict
from operations.security import Problem, require_role
from operations.vn2_execution import DATA_ORIGIN, LINE_FEE, Vn2Execution, require_enabled
from operations.vn2_flywheel import Vn2Flywheel

VERSION = "synthetic-order-sensitivity-v1"
SCOPE = (
    "合成到货后单期敏感性演示，开发场景每行8件、验证场景16件，均为合成假设，基线10件，未计采购价"
)
OBJECTIVE = "合成补货情景损失对比，仅限流程演示，不代表策略预测能力"


class CaseAction(Strict):
    action: Literal["approve", "reject", "verify", "publish", "revoke"]
    reason: str = Field(default="", max_length=200)


class CaseDraft(Strict):
    proposal_id: str = Field(pattern=r"^[a-f0-9]{32}$")


class CasePreview(Strict):
    proposal_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    query: str = Field(min_length=1, max_length=1000)
    strategy: Literal["lexical", "hybrid", "rerank", "adaptive"] = "rerank"
    top_k: int = Field(ge=1, le=5, default=3)


def scenario(quantities, demand):
    excess = sum(max(q - demand, 0) for q in quantities)
    missing = sum(max(demand - q, 0) for q in quantities)
    return {
        "cost_breakdown": {
            "holding": str(Decimal("0.20") * excess),
            "lost_sales": str(Decimal("1.00") * missing),
            "ordering": str(LINE_FEE * len(quantities)),
        },
        "fill_rate": 1 - missing / (len(quantities) * demand),
    }


def evidence(payload, execution):
    if (
        execution["status"] != "simulated"
        or execution["data_origin"] != DATA_ORIGIN
        or execution["result"] != Vn2Execution._effect_result(payload)
        or execution["cost"] != payload["expected_cost"]
        or execution["currency"] != "EUR"
    ):
        raise Problem(409, "execution_result_invalid")
    quantities = [line["quantity"] for line in payload["lines"]]
    if not quantities or any(type(q) is not int or not 0 <= q <= 100000 for q in quantities):
        raise Problem(409, "invalid_simulated_quantities")
    # Safety here covers simulated origin, receipt consistency and quantity bounds only.
    safety = {"status": "pass"}
    return {
        "method": "synthetic-order-sensitivity-v1",
        "currency": "EUR",
        "safety": safety,
        "applicability": {"status": "applicable", "scope": SCOPE},
        "windows": [
            {
                "window_id": f"synthetic-demand-{d}",
                "region": region,
                "as_of_week": payload["as_of_week"],
                "candidate": scenario(quantities, d),
                "baseline": scenario([10] * len(quantities), d),
                "safety": safety,
            }
            for region, d in (("development", 8), ("validation", 16))
        ],
    }


class OrderCases:
    def __init__(self, execution, knowledge):
        self.execution = execution
        self.service = Vn2Flywheel(execution.store, knowledge)
        self.case_gate = CaseGate(knowledge)

    def receipt(self, actor, proposal_id):
        """Read-only, scoped review of a finalized synthetic execution."""
        with self.execution.store.connect() as db:
            row = self.execution._visible(db, actor, proposal_id)
            if row["status"] != "simulated":
                raise Problem(409, "simulated_receipt_required")
            self.execution._verify_integrity(row)
            payload = self.execution._payload_from_row(row)
            execution = self.execution._public(row, db=db)["execution"]
            if not execution or execution["input_digest"] != row["digest"]:
                raise Problem(409, "execution_result_invalid")
            proof = evidence(payload, execution)

        def total(side):
            return sum(map(Decimal, side["cost_breakdown"].values()), Decimal("0.00"))

        windows = []
        for window in proof["windows"]:
            candidate, baseline = window["candidate"], window["baseline"]
            candidate_total, baseline_total = total(candidate), total(baseline)
            windows.append(
                {
                    "window_id": window["window_id"],
                    "candidate_total": str(candidate_total),
                    "baseline_total": str(baseline_total),
                    "cost_delta": str(candidate_total - baseline_total),
                    "candidate_cost_breakdown": candidate["cost_breakdown"],
                    "baseline_cost_breakdown": baseline["cost_breakdown"],
                    "candidate_fill_rate": candidate["fill_rate"],
                    "baseline_fill_rate": baseline["fill_rate"],
                }
            )
        return {
            "proposal_id": proposal_id,
            "execution_id": execution["id"],
            "state_version": payload["state_version"],
            "data_origin": DATA_ORIGIN,
            "currency": execution["currency"],
            "expected_order_cost": payload["expected_cost"],
            "settled_order_cost": execution["cost"],
            "order_cost_delta": str(Decimal(execution["cost"]) - Decimal(payload["expected_cost"])),
            "sensitivity": {
                "method": proof["method"],
                "scope": SCOPE,
                "objective": OBJECTIVE,
                "windows": windows,
            },
        }

    def create(self, actor, proposal_id):
        require_enabled()
        require_role(actor, "buyer", "admin")
        with self.execution.store.connect() as db:
            row = self.execution._visible(db, actor, proposal_id)
            if row["actor"] != actor.id or row["status"] != "simulated":
                raise Problem(409, "own_simulated_order_required")
            self.execution._verify_integrity(row)
            payload = self.execution._payload_from_row(row)
            receipt = self.execution._public(row, db=db)["execution"]
            if not receipt or receipt["input_digest"] != row["digest"]:
                raise Problem(409, "execution_result_invalid")
        scope = scope_from_payload(payload, VERSION)
        return self.service.draft_from_execution(
            actor,
            receipt["id"],
            title="合成补货情景对照",
            data_version=VERSION,
            context_snapshot={
                "scope": SCOPE,
                "proposal_id": proposal_id,
                "line_count": len(payload["lines"]),
                "units": receipt["result"]["total_units"],
                **({"retrieval_scope": scope.model_dump(mode="json")} if scope else {}),
            },
            target={"metric": "paired_total_cost", "objective": OBJECTIVE},
            backtests=evidence(payload, receipt),
            retrieval_scope=scope.model_dump(mode="json") if scope is not None else None,
        )

    def preview(self, actor, request):
        require_enabled()
        require_role(actor, "buyer", "approver", "admin")
        with self.execution.store.connect() as db:
            row = self.execution._visible(db, actor, request.proposal_id)
            self.execution._verify_integrity(row)
            self.execution._check_state_version(db, row)
            payload = self.execution._payload_from_row(row)
        scope = scope_from_payload(payload, VERSION)
        return self.case_gate.search(actor, request.query, scope, request.strategy, request.top_k)

    def list(self, actor):
        return [
            r
            for r in self.service.list(actor)
            if r["data_version"] == VERSION
            and (actor.role in ("admin", "approver") or r["created_by"] == actor.id)
        ]

    def act(self, actor, case_id, request):
        require_enabled()
        require_role(actor, "approver", "admin")
        case = self.service.get(actor, case_id)
        if case["data_version"] != VERSION:
            raise Problem(404, "case_not_found")
        action = request.action
        if action == "approve":
            return self.service.review(actor, case_id, "approve")
        if action == "reject":
            return self.service.reject(actor, case_id, request.reason)
        if action == "verify":
            return self.service.verify(actor, case_id)
        if action == "publish":
            return self.service.promote(actor, case_id)
        return self.service.revoke(actor, case_id, request.reason)
