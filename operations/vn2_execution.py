"""P4B：VN2 模拟执行域 — 方案确认、独立审批、服务端模拟执行、预算与对账。

仅模拟执行域：金额与预算均为 synthetic，Decimal/EUR；不触碰真实采购、库存或第三方 API。
写入口由 ``VN2_EXECUTION_ENABLED`` 门控，默认关闭；apply 不作为模型工具暴露。
"""

from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
import time
from decimal import ROUND_HALF_UP, Decimal
from types import SimpleNamespace

from operations.security import Problem, require_role
from operations.storage import dump, token_digest, uid
from operations.vn2_domain import STATE_VERSION_RE

ACTION = "vn2:simulated_replenishment"
CURRENCY = "EUR"
DATA_ORIGIN = "synthetic:vn2_execution"
BUDGET_ORIGIN = "synthetic:vn2_budget"
COST_SOURCE = "synthetic:vn2_execution_price_v1"
UNIT_PRICE = Decimal("2.50")
LINE_FEE = Decimal("0.25")
CENT = Decimal("0.01")
CONFIRM_TTL = 180.0
DECISION_TTL = 3600.0
EXECUTION_TTL = 3600.0
ENV_FLAG = "VN2_EXECUTION_ENABLED"
ENV_FAULT = "VN2_FAULT_STAGE"

PROPOSER_ROLES = ("buyer", "admin")
APPROVER_ROLES = ("approver", "admin")
EXECUTOR_ROLES = ("executor", "admin")
VISIBLE_ROLES = ("approver", "executor", "admin")

ENABLED_VALUES = frozenset({"1", "true", "yes", "on"})


def execution_enabled() -> bool:
    return os.getenv(ENV_FLAG, "").strip().lower() in ENABLED_VALUES


def require_enabled() -> None:
    if not execution_enabled():
        raise Problem(503, "vn2_execution_disabled")


def _dec(value) -> Decimal:
    return Decimal(str(value))


def _money(value: Decimal) -> str:
    return str(value.quantize(CENT, rounding=ROUND_HALF_UP))


def _sha(value) -> str:
    return hashlib.sha256(dump(value).encode("utf-8")).hexdigest()


def _system(tenant: str):
    return SimpleNamespace(id="system", tenant=tenant)


class Vn2Execution:
    """Trusted business API for the VN2 simulated execution domain."""

    def __init__(
        self,
        store,
        *,
        clock=None,
        fault_injector=None,
        confirm_ttl=CONFIRM_TTL,
        decision_ttl=DECISION_TTL,
        execution_ttl=EXECUTION_TTL,
        initial_budget=None,
    ):
        self.store = store
        self.clock = clock or time.time
        self._fault_injector = fault_injector
        self.confirm_ttl = confirm_ttl
        self.decision_ttl = decision_ttl
        self.execution_ttl = execution_ttl
        self._initial_budget = initial_budget

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _now(self) -> float:
        return float(self.clock())

    def _fault(self, stage: str, proposal_id: str) -> None:
        injector = self._fault_injector
        if injector is None:
            stage_env = os.getenv(ENV_FAULT, "").strip()
            if stage_env == stage:
                raise RuntimeError(f"injected_fault:{stage}")
            return
        injector(stage, proposal_id)

    def _initial_budget_value(self) -> Decimal:
        if self._initial_budget is not None:
            return _dec(self._initial_budget)
        raw = os.getenv("VN2_SYNTHETIC_BUDGET_EUR", "").strip() or "1000.00"
        try:
            value = _dec(raw)
        except Exception:
            value = Decimal("1000.00")
        return value if value >= 0 else Decimal("0")

    @staticmethod
    def _state_version_week(state_version: str) -> int:
        if not isinstance(state_version, str) or STATE_VERSION_RE.fullmatch(state_version) is None:
            raise Problem(422, "invalid_state_version")
        week = int(state_version.rsplit("-", 1)[1])
        if not 1 <= week <= 133:
            raise Problem(422, "invalid_state_version")
        return week

    @classmethod
    def _canonical_payload(cls, actor, request, as_of_week: int) -> dict:
        lines = sorted(
            (
                {
                    "store_id": line.store_id,
                    "product_id": line.product_id,
                    "quantity": int(line.quantity),
                }
                for line in request.lines
            ),
            key=lambda item: (item["store_id"], item["product_id"]),
        )
        total = sum((_dec(line["quantity"]) * UNIT_PRICE for line in lines), Decimal("0"))
        total += _dec(len(lines)) * LINE_FEE
        expected_cost = _money(total)
        return {
            "schema": "vn2-simulated-execution-v1",
            "action": ACTION,
            "tenant": actor.tenant,
            "applicant": actor.id,
            "session": actor.session,
            "turn": request.turn_id,
            "state_version": request.state_version,
            "as_of_week": as_of_week,
            "candidate_id": request.candidate_id,
            "strategy_version": request.candidate_id,
            "cycle_weeks": int(request.cycle_weeks),
            "lines": lines,
            "expected_cost": expected_cost,
            "cost_source": COST_SOURCE,
            "currency": CURRENCY,
            "data_origin": DATA_ORIGIN,
            "idempotency_key": request.idempotency_key,
        }

    @staticmethod
    def _payload_from_row(row) -> dict:
        import json

        return json.loads(row["payload"])

    def _verify_integrity(self, row) -> None:
        payload = self._payload_from_row(row)
        if _sha(payload) != row["digest"]:
            raise Problem(409, "proposal_digest_mismatch")

    def _visible(self, db, actor, proposal_id: str):
        row = db.execute(
            "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?", (proposal_id, actor.tenant)
        ).fetchone()
        if row is None:
            raise Problem(404, "proposal_not_found")
        if row["actor"] != actor.id and actor.role not in VISIBLE_ROLES:
            raise Problem(404, "proposal_not_found")
        return row

    def _current_state_version(self, db, tenant: str):
        row = db.execute(
            "SELECT state_version FROM vn2_state_versions WHERE tenant=?", (tenant,)
        ).fetchone()
        return row["state_version"] if row else None

    def _check_state_version(self, db, row) -> None:
        current = self._current_state_version(db, row["tenant"])
        if current is not None and current != row["state_version"]:
            raise Problem(409, "stale_state_version")

    def _budget_row(self, db, tenant: str):
        row = db.execute("SELECT * FROM vn2_budgets WHERE tenant=?", (tenant,)).fetchone()
        if row is None:
            db.execute(
                "INSERT INTO vn2_budgets(tenant,balance,currency,data_origin,updated) "
                "VALUES(?,?,?,?,?)",
                (
                    tenant,
                    _money(self._initial_budget_value()),
                    CURRENCY,
                    BUDGET_ORIGIN,
                    self._now(),
                ),
            )
            row = db.execute("SELECT * FROM vn2_budgets WHERE tenant=?", (tenant,)).fetchone()
        return row

    def _ledger(self, db, actor, proposal_id, execution, entry, amount, when):
        db.execute(
            "INSERT INTO vn2_budget_ledger(id,tenant,proposal,execution,entry,amount,currency,"
            "data_origin,created) VALUES(?,?,?,?,?,?,?,?,?)",
            (
                uid(),
                actor.tenant,
                proposal_id,
                execution,
                entry,
                _money(amount),
                CURRENCY,
                BUDGET_ORIGIN,
                when,
            ),
        )

    def _reserve(self, db, actor, row, when) -> bool:
        budget = self._budget_row(db, actor.tenant)
        cost = _dec(row["expected_cost"])
        balance = _dec(budget["balance"])
        if balance < cost:
            return False
        db.execute(
            "UPDATE vn2_budgets SET balance=?,updated=? WHERE tenant=? AND balance=?",
            (_money(balance - cost), when, actor.tenant, budget["balance"]),
        )
        self._ledger(db, actor, row["id"], None, "reserve", cost, when)
        self.store.audit(
            db,
            actor,
            "vn2.budget.reserve",
            row["id"],
            {"amount": _money(cost), "currency": CURRENCY, "data_origin": BUDGET_ORIGIN},
        )
        return True

    def _release(self, db, actor, row, execution, when, reason) -> None:
        budget = self._budget_row(db, actor.tenant)
        cost = _dec(row["expected_cost"])
        balance = _dec(budget["balance"])
        db.execute(
            "UPDATE vn2_budgets SET balance=?,updated=? WHERE tenant=?",
            (_money(balance + cost), when, actor.tenant),
        )
        self._ledger(db, actor, row["id"], execution, "release", cost, when)
        self.store.audit(
            db,
            actor,
            "vn2.budget.release",
            row["id"],
            {
                "amount": _money(cost),
                "currency": CURRENCY,
                "data_origin": BUDGET_ORIGIN,
                "reason": reason,
            },
        )

    def _expire(self, db, row, when) -> bool:
        status = row["status"]
        if status == "draft" and when > row["confirm_expires"]:
            new_status = "expired"
        elif status in ("pending", "approved") and when > row["confirm_expires"]:
            new_status = "expired"
        else:
            return False
        db.execute(
            "UPDATE vn2_proposals SET status=? WHERE id=? AND tenant=? AND status=?",
            (new_status, row["id"], row["tenant"], status),
        )
        self.store.audit(
            db,
            _system(row["tenant"]),
            "vn2.proposal.expired",
            row["id"],
            {"from": status, "digest": row["digest"]},
        )
        if status == "approved":
            self._release(db, _system(row["tenant"]), row, None, when, "proposal_expired")
        return True

    def _expire_in_tx(self, row, when):
        """Lazy expiry with a write transaction; returns refreshed row."""
        with self.store.connect(write=True) as db:
            fresh = db.execute(
                "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?", (row["id"], row["tenant"])
            ).fetchone()
            if fresh is not None and self._expire(db, fresh, when):
                fresh = db.execute(
                    "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?",
                    (row["id"], row["tenant"]),
                ).fetchone()
            return fresh

    def _public(self, row, *, confirmation=None, db=None) -> dict:
        payload = self._payload_from_row(row)
        execution = None
        if row["execution"]:
            if db is None:
                with self.store.connect() as conn:
                    ex = conn.execute(
                        "SELECT * FROM vn2_executions WHERE id=? AND tenant=?",
                        (row["execution"], row["tenant"]),
                    ).fetchone()
            else:
                ex = db.execute(
                    "SELECT * FROM vn2_executions WHERE id=? AND tenant=?",
                    (row["execution"], row["tenant"]),
                ).fetchone()
            if ex is not None:
                import json

                execution = {
                    "id": ex["id"],
                    "status": ex["status"],
                    "input_digest": ex["input_digest"],
                    "cost": ex["cost"],
                    "currency": ex["currency"],
                    "data_origin": ex["data_origin"],
                    "result": json.loads(ex["result"]) if ex["result"] else None,
                    "created": ex["created"],
                    "updated": ex["updated"],
                }
        result = {
            "id": row["id"],
            "tenant": row["tenant"],
            "actor": row["actor"],
            "session": row["session"],
            "turn": row["turn"],
            "action": row["action"],
            "status": row["status"],
            "idempotency_key": row["idem"],
            "state_version": row["state_version"],
            "candidate_id": row["candidate_id"],
            "strategy_version": row["candidate_id"],
            "as_of_week": row["as_of_week"],
            "cycle_weeks": payload["cycle_weeks"],
            "lines": payload["lines"],
            "expected_cost": row["expected_cost"],
            "currency": row["currency"],
            "cost_source": payload["cost_source"],
            "data_origin": row["data_origin"],
            "digest": row["digest"],
            "created": row["created"],
            "approver": row["approver"],
            "decided": row["decided"],
            "execution": execution,
            "data_origin_note": ("synthetic 模拟执行域：金额/预算 synthetic，无真实采购/库存变更"),
        }
        if confirmation is not None:
            result["confirmation"] = confirmation
            result["confirmation_expires"] = row["confirm_expires"]
        return result

    # ------------------------------------------------------------------
    # Public API (frozen contract)
    # ------------------------------------------------------------------

    def create(self, actor, request):
        require_enabled()
        require_role(actor, *PROPOSER_ROLES)
        as_of_week = self._state_version_week(request.state_version)
        payload = self._canonical_payload(actor, request, as_of_week)
        digest = _sha(payload)
        now = self._now()
        with self.store.connect(write=True) as db:
            current = self._current_state_version(db, actor.tenant)
            if current is not None and current != request.state_version:
                raise Problem(409, "stale_state_version")
            prior = db.execute(
                "SELECT * FROM vn2_proposals WHERE tenant=? AND actor=? AND idem=?",
                (actor.tenant, actor.id, request.idempotency_key),
            ).fetchone()
            if prior is not None:
                if prior["digest"] != digest:
                    raise Problem(409, "idempotency_conflict")
                return self._public(prior)
            proposal_id = uid()
            ticket = secrets.token_urlsafe(32)
            confirm_expires = now + self.confirm_ttl
            db.execute(
                "INSERT INTO vn2_proposals(id,tenant,actor,session,turn,action,state_version,"
                "candidate_id,as_of_week,payload,digest,status,idem,expected_cost,currency,"
                "data_origin,created,confirm_nonce,confirm_expires) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,'draft',?,?,?,?,?,?,?)",
                (
                    proposal_id,
                    actor.tenant,
                    actor.id,
                    actor.session,
                    request.turn_id,
                    ACTION,
                    request.state_version,
                    request.candidate_id,
                    as_of_week,
                    dump(payload),
                    digest,
                    request.idempotency_key,
                    payload["expected_cost"],
                    CURRENCY,
                    DATA_ORIGIN,
                    now,
                    token_digest(ticket),
                    confirm_expires,
                ),
            )
            db.execute(
                "INSERT INTO vn2_confirmations(digest,tenant,actor,session,turn,proposal,"
                "action_digest,expires,used) VALUES(?,?,?,?,?,?,?,?,0)",
                (
                    token_digest(ticket),
                    actor.tenant,
                    actor.id,
                    actor.session,
                    request.turn_id,
                    proposal_id,
                    digest,
                    confirm_expires,
                ),
            )
            self.store.audit(
                db,
                actor,
                "vn2.proposal.created",
                proposal_id,
                {"digest": digest, "state_version": request.state_version, "action": ACTION},
            )
            row = db.execute(
                "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?", (proposal_id, actor.tenant)
            ).fetchone()
            return self._public(row, confirmation=ticket)

    def recent(self, actor):
        """List recent visible summaries, never session or confirmation material."""
        with self.store.connect() as db:
            rows = db.execute(
                "SELECT id,actor,status,state_version,expected_cost,currency,created,"
                "confirm_expires FROM vn2_proposals WHERE tenant=? AND (actor=? OR ?=1) "
                "ORDER BY created DESC,id DESC LIMIT 50",
                (actor.tenant, actor.id, int(actor.role in VISIBLE_ROLES)),
            ).fetchall()
        now = self._now()
        return [
            {**dict(row), "status": "expired"}
            if row["status"] in ("draft", "pending", "approved") and now > row["confirm_expires"]
            else dict(row)
            for row in rows
        ]

    def get(self, actor, proposal_id: str):
        with self.store.connect() as db:
            row = self._visible(db, actor, proposal_id)
        row = self._expire_in_tx(row, self._now())
        result = self._public(row)
        if actor.role in APPROVER_ROLES:
            with self.store.connect() as db:
                result["timeline"] = [
                    dict(event)
                    for event in db.execute(
                        "SELECT actor,action,created FROM audit WHERE tenant=? AND object_id=? "
                        "AND action LIKE 'vn2.%' ORDER BY seq",
                        (actor.tenant, proposal_id),
                    )
                ]
        return result

    def confirm(self, actor, proposal_id: str, request):
        require_enabled()
        now = self._now()
        with self.store.connect(write=True) as db:
            row = self._visible(db, actor, proposal_id)
            confirmation = db.execute(
                "SELECT * FROM vn2_confirmations WHERE digest=? AND tenant=? AND actor=? "
                "AND session=? AND proposal=? AND turn=? AND expires>? AND used=0",
                (
                    token_digest(request.confirmation),
                    actor.tenant,
                    actor.id,
                    actor.session,
                    proposal_id,
                    request.turn_id,
                    now,
                ),
            ).fetchone()
            if (
                confirmation is None
                or confirmation["actor"] != row["actor"]
                or row["actor"] != actor.id
                or row["session"] != actor.session
                or row["turn"] != request.turn_id
                or confirmation["action_digest"] != row["digest"]
                or row["status"] != "draft"
                or now > row["confirm_expires"]
            ):
                raise Problem(409, "confirmation_invalid_expired_or_used")
            self._verify_integrity(row)
            self._check_state_version(db, row)
            consumed = db.execute(
                "UPDATE vn2_confirmations SET used=1 WHERE digest=? AND used=0",
                (token_digest(request.confirmation),),
            ).rowcount
            if consumed != 1:
                raise Problem(409, "confirmation_invalid_expired_or_used")
            new_expires = now + self.decision_ttl
            updated = db.execute(
                "UPDATE vn2_proposals SET status='pending',confirm_expires=? "
                "WHERE id=? AND tenant=? AND status='draft'",
                (new_expires, proposal_id, actor.tenant),
            ).rowcount
            if updated != 1:
                raise Problem(409, "confirmation_invalid_expired_or_used")
            self.store.audit(
                db,
                actor,
                "vn2.proposal.confirmed",
                proposal_id,
                {"digest": row["digest"], "from": "draft", "to": "pending"},
            )
            row = db.execute(
                "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?", (proposal_id, actor.tenant)
            ).fetchone()
            return self._public(row, db=db)

    def _decide(self, actor, proposal_id: str, request, decision: str):
        require_enabled()
        require_role(actor, *APPROVER_ROLES)
        now = self._now()
        insufficient = False
        result = None
        with self.store.connect(write=True) as db:
            row = self._visible(db, actor, proposal_id)
            if row["actor"] == actor.id:
                raise Problem(403, "self_approval_forbidden")
            self._verify_integrity(row)
            if request.digest != row["digest"]:
                raise Problem(409, "approval_digest_mismatch")
            if row["status"] not in ("pending", "approved"):
                raise Problem(409, "invalid_approval_transition")
            if now > row["confirm_expires"]:
                raise Problem(409, "proposal_expired")
            # A rejection only releases a reservation; stale state must not block it.
            if decision == "approve":
                self._check_state_version(db, row)
                if row["status"] != "pending":
                    raise Problem(409, "invalid_approval_transition")
                # An insufficient budget keeps the initialized synthetic budget row (committed
                # below) but performs no reservation, ledger write or status transition.
                if not self._reserve(db, actor, row, now):
                    insufficient = True
                else:
                    updated = db.execute(
                        "UPDATE vn2_proposals SET status='approved',approver=?,approval_expires=?,"
                        "decided=? WHERE id=? AND tenant=? AND status='pending'",
                        (
                            actor.id,
                            now + self.execution_ttl,
                            now,
                            proposal_id,
                            actor.tenant,
                        ),
                    ).rowcount
                    if updated != 1:
                        raise Problem(409, "invalid_approval_transition")
                    self.store.audit(
                        db,
                        actor,
                        "vn2.proposal.approved",
                        proposal_id,
                        {
                            "digest": row["digest"],
                            "from": "pending",
                            "to": "approved",
                            "expected_cost": row["expected_cost"],
                        },
                    )
            else:
                if row["status"] == "approved":
                    self._release(db, actor, row, None, now, "rejected")
                updated = db.execute(
                    "UPDATE vn2_proposals SET status='rejected',approver=?,decided=? "
                    "WHERE id=? AND tenant=? AND status=?",
                    (actor.id, now, proposal_id, actor.tenant, row["status"]),
                ).rowcount
                if updated != 1:
                    raise Problem(409, "invalid_approval_transition")
                self.store.audit(
                    db,
                    actor,
                    "vn2.proposal.rejected",
                    proposal_id,
                    {"digest": row["digest"], "from": row["status"], "to": "rejected"},
                )
            if not insufficient:
                row = db.execute(
                    "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?",
                    (proposal_id, actor.tenant),
                ).fetchone()
                result = self._public(row, db=db)
        if insufficient:
            raise Problem(409, "insufficient_synthetic_budget")
        return result

    def approve(self, actor, proposal_id: str, request):
        return self._decide(actor, proposal_id, request, "approve")

    def reject(self, actor, proposal_id: str, request):
        return self._decide(actor, proposal_id, request, "reject")

    # ------------------------------------------------------------------
    # Execution, recovery and reconciliation
    # ------------------------------------------------------------------

    def _require_executor(self, actor, row) -> None:
        require_role(actor, *EXECUTOR_ROLES)
        if actor.id in (row["actor"], row["approver"]):
            raise Problem(403, "execution_duty_separation_forbidden")

    @staticmethod
    def _effect_result(payload: dict) -> dict:
        arrival = int(payload["as_of_week"]) + int(payload["cycle_weeks"])
        lines = [
            {
                "store_id": line["store_id"],
                "product_id": line["product_id"],
                "quantity": int(line["quantity"]),
                "unit_price": _money(UNIT_PRICE),
                "line_cost": _money(_dec(line["quantity"]) * UNIT_PRICE + LINE_FEE),
                "scheduled_arrival_week": arrival,
            }
            for line in payload["lines"]
        ]
        return {
            "schema": "vn2-simulated-execution-result-v1",
            "status": "simulated",
            "lines": lines,
            "total_units": sum(int(line["quantity"]) for line in payload["lines"]),
            "cost": payload["expected_cost"],
            "currency": CURRENCY,
            "cost_source": payload["cost_source"],
            "data_origin": DATA_ORIGIN,
            "note": "模拟执行结果（synthetic）；非真实采购/库存变更，未调用任何第三方 API。",
        }

    def _existing_execution(self, actor, proposal_id: str, digest: str):
        with self.store.connect() as db:
            row = db.execute(
                "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?", (proposal_id, actor.tenant)
            ).fetchone()
            if row is None:
                return None
            if row["actor"] != actor.id and actor.role not in VISIBLE_ROLES:
                raise Problem(404, "proposal_not_found")
            ex = db.execute(
                "SELECT * FROM vn2_executions WHERE tenant=? AND proposal=?",
                (actor.tenant, proposal_id),
            ).fetchone()
            if ex is None:
                return None
            if ex["input_digest"] != digest:
                raise Problem(409, "idempotency_conflict")
            return row

    def _reconcile_tx(self, caller, proposal_id: str, tenant: str, *, force=False):
        """Resolve executing/unknown without re-executing; returns refreshed row."""
        now = self._now()
        with self.store.connect(write=True) as db:
            row = db.execute(
                "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?", (proposal_id, tenant)
            ).fetchone()
            if row is None:
                raise Problem(404, "proposal_not_found")
            if row["status"] in ("simulated", "failed_confirmed"):
                return row
            if row["status"] not in ("executing", "unknown"):
                if not force:
                    return row
            execution = None
            if row["execution"]:
                execution = db.execute(
                    "SELECT * FROM vn2_executions WHERE id=? AND tenant=?",
                    (row["execution"], tenant),
                ).fetchone()
            effect = None
            if execution is not None:
                effect = db.execute(
                    "SELECT * FROM vn2_execution_effects WHERE execution=? AND tenant=?",
                    (execution["id"], tenant),
                ).fetchone()
            if effect is not None:
                if execution is not None and execution["status"] != "simulated":
                    db.execute(
                        "UPDATE vn2_executions SET status='simulated',result=?,cost=?,updated=? "
                        "WHERE id=? AND tenant=? AND status IN ('executing','unknown')",
                        (effect["result"], effect["cost"], now, execution["id"], tenant),
                    )
                db.execute(
                    "UPDATE vn2_proposals SET status='simulated' WHERE id=? AND tenant=? "
                    "AND status IN ('executing','unknown')",
                    (proposal_id, tenant),
                )
                self.store.audit(
                    db,
                    caller,
                    "vn2.execution.reconciled_simulated",
                    proposal_id,
                    {"execution": row["execution"], "replayed": False, "digest": row["digest"]},
                )
            elif execution is not None or row["status"] in ("executing", "unknown"):
                if execution is not None:
                    db.execute(
                        "UPDATE vn2_executions SET status='failed_confirmed',updated=? "
                        "WHERE id=? AND tenant=? AND status IN ('executing','unknown')",
                        (now, execution["id"], tenant),
                    )
                db.execute(
                    "UPDATE vn2_proposals SET status='failed_confirmed' WHERE id=? AND tenant=? "
                    "AND status IN ('executing','unknown')",
                    (proposal_id, tenant),
                )
                self._release(db, caller, row, row["execution"], now, "failed_confirmed")
                self.store.audit(
                    db,
                    caller,
                    "vn2.execution.failed_confirmed",
                    proposal_id,
                    {"execution": row["execution"], "replayed": False, "digest": row["digest"]},
                )
            row = db.execute(
                "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?", (proposal_id, tenant)
            ).fetchone()
            return row

    def reconcile(self, actor, proposal_id: str):
        require_enabled()
        now = self._now()
        with self.store.connect() as db:
            row = self._visible(db, actor, proposal_id)
            if row["actor"] == actor.id and actor.role not in EXECUTOR_ROLES:
                raise Problem(403, "role_forbidden")
        self._require_executor(actor, row)
        if row["status"] not in ("executing", "unknown", "simulated", "failed_confirmed"):
            return self._public(row)
        # Ensure a stale executing row becomes unknown before reconciling.
        if row["status"] == "executing":
            with self.store.connect(write=True) as db:
                db.execute(
                    "UPDATE vn2_executions SET status='unknown',updated=? "
                    "WHERE tenant=? AND proposal=? AND status='executing'",
                    (now, actor.tenant, proposal_id),
                )
                db.execute(
                    "UPDATE vn2_proposals SET status='unknown' WHERE id=? AND tenant=? "
                    "AND status='executing'",
                    (proposal_id, actor.tenant),
                )
        fresh = self._reconcile_tx(actor, proposal_id, actor.tenant)
        return self._public(fresh)

    def execute(self, actor, proposal_id: str, request):
        require_enabled()
        now = self._now()
        existing = self._existing_execution(actor, proposal_id, request.digest)
        with self.store.connect() as db:
            row = self._visible(db, actor, proposal_id)
        self._require_executor(actor, row)
        if existing is not None or row["status"] in ("executing", "unknown"):
            if request.digest != row["digest"]:
                raise Problem(409, "idempotency_conflict")
            if row["status"] == "failed_confirmed":
                raise Problem(409, "execution_failed_confirmed")
            if row["status"] == "unknown":
                fresh = self._reconcile_tx(actor, proposal_id, actor.tenant, force=True)
                if fresh["status"] == "simulated":
                    return self._public(fresh)
                if fresh["status"] == "failed_confirmed":
                    raise Problem(409, "execution_failed_confirmed")
                raise Problem(409, "invalid_execution_transition")
            # An execution is in flight in another request/thread: wait briefly for it to
            # finalize, then return its stored result. Never touch or replay its state.
            for _ in range(200):
                with self.store.connect() as db:
                    ex = db.execute(
                        "SELECT status FROM vn2_executions WHERE tenant=? AND proposal=?",
                        (actor.tenant, proposal_id),
                    ).fetchone()
                    current = db.execute(
                        "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?",
                        (proposal_id, actor.tenant),
                    ).fetchone()
                if current is not None and current["status"] == "simulated":
                    return self._public(current)
                if current is not None and current["status"] in ("failed_confirmed", "unknown"):
                    raise Problem(409, "execution_failed_confirmed")
                if ex is not None and ex["status"] in ("simulated", "failed_confirmed"):
                    break
                time.sleep(0.02)
            with self.store.connect() as db:
                current = db.execute(
                    "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?",
                    (proposal_id, actor.tenant),
                ).fetchone()
            if current is not None and current["status"] == "simulated":
                return self._public(current)
            raise Problem(409, "execution_in_progress")
        if row["status"] != "approved":
            raise Problem(409, "invalid_execution_transition")
        self._verify_integrity(row)
        if request.digest != row["digest"]:
            raise Problem(409, "approval_digest_mismatch")
        if now > row["confirm_expires"] or (
            row["approval_expires"] is not None and now > row["approval_expires"]
        ):
            self._expire_in_tx(row, now)
            raise Problem(409, "proposal_expired")
        with self.store.connect() as db:
            self._check_state_version(db, row)
        execution_id = uid()
        # Phase 1: atomic claim (CAS on status + unique execution/idempotency key).
        try:
            with self.store.connect(write=True) as db:
                self._check_state_version(db, row)
                collision = db.execute(
                    "SELECT id,proposal,input_digest FROM vn2_executions "
                    "WHERE tenant=? AND actor=? AND idem=?",
                    (actor.tenant, actor.id, row["idem"]),
                ).fetchone()
                if collision is not None and (
                    collision["input_digest"] != row["digest"]
                    or collision["proposal"] != proposal_id
                ):
                    raise Problem(409, "idempotency_conflict")
                db.execute(
                    "INSERT INTO vn2_executions(id,tenant,actor,proposal,idem,input_digest,status,"
                    "cost,currency,data_origin,created,updated) "
                    "VALUES(?,?,?,?,?,?,'executing',?,?,?,?,?)",
                    (
                        execution_id,
                        actor.tenant,
                        actor.id,
                        proposal_id,
                        row["idem"],
                        row["digest"],
                        row["expected_cost"],
                        CURRENCY,
                        DATA_ORIGIN,
                        now,
                        now,
                    ),
                )
                claimed = db.execute(
                    "UPDATE vn2_proposals SET status='executing',execution=? "
                    "WHERE id=? AND tenant=? AND status='approved' AND digest=?",
                    (execution_id, proposal_id, actor.tenant, row["digest"]),
                ).rowcount
                if claimed != 1:
                    raise Problem(409, "invalid_execution_transition")
                self.store.audit(
                    db,
                    actor,
                    "vn2.execution.claimed",
                    proposal_id,
                    {"execution": execution_id, "digest": row["digest"]},
                )
        except sqlite3.IntegrityError:
            # Concurrent duplicate execute: converge on the single claimed execution without
            # touching state; wait briefly for it to finish and return the stored result.
            for _ in range(100):
                with self.store.connect() as db:
                    ex = db.execute(
                        "SELECT * FROM vn2_executions WHERE tenant=? AND proposal=?",
                        (actor.tenant, proposal_id),
                    ).fetchone()
                    current = db.execute(
                        "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?",
                        (proposal_id, actor.tenant),
                    ).fetchone()
                if ex is None:
                    break
                if ex["input_digest"] != row["digest"]:
                    raise Problem(409, "idempotency_conflict") from None
                if ex["status"] == "simulated" and current is not None:
                    return self._public(current)
                if ex["status"] == "failed_confirmed":
                    raise Problem(409, "execution_failed_confirmed") from None
                time.sleep(0.02)
            raise Problem(409, "execution_in_progress") from None
        self._fault("after_claim", proposal_id)
        try:
            self._fault("before_effect", proposal_id)
            payload = self._payload_from_row(row)
            result = self._effect_result(payload)
            result_text = dump(result)
            # Fence the live claim and business state in the effect transaction.
            with self.store.connect(write=True) as db:
                live = db.execute(
                    "SELECT p.status, p.execution, e.status AS execution_status "
                    "FROM vn2_proposals p JOIN vn2_executions e ON e.id=p.execution "
                    "AND e.tenant=p.tenant WHERE p.id=? AND p.tenant=?",
                    (proposal_id, actor.tenant),
                ).fetchone()
                if live is None or live["execution"] != execution_id:
                    raise Problem(409, "invalid_execution_transition")
                if live["status"] == "failed_confirmed":
                    raise Problem(409, "execution_failed_confirmed")
                if live["status"] != "executing" or live["execution_status"] != "executing":
                    raise Problem(503, "execution_state_unknown_reconcile_required")
                self._check_state_version(db, row)
                db.execute(
                    "INSERT INTO vn2_execution_effects(execution,tenant,proposal,result,cost,"
                    "currency,data_origin,created) VALUES(?,?,?,?,?,?,?,?)",
                    (
                        execution_id,
                        actor.tenant,
                        proposal_id,
                        result_text,
                        row["expected_cost"],
                        CURRENCY,
                        DATA_ORIGIN,
                        self._now(),
                    ),
                )
                self._ledger(
                    db, actor, proposal_id, execution_id, "charge", _dec(row["expected_cost"]), now
                )
                db.execute(
                    "UPDATE vn2_executions SET result=?,updated=? WHERE id=? AND tenant=?",
                    (result_text, self._now(), execution_id, actor.tenant),
                )
                self.store.audit(
                    db,
                    actor,
                    "vn2.execution.effect",
                    proposal_id,
                    {
                        "execution": execution_id,
                        "digest": row["digest"],
                        "cost": row["expected_cost"],
                        "currency": CURRENCY,
                    },
                )
            self._fault("after_effect", proposal_id)
            # Phase 3: finalize status.
            with self.store.connect(write=True) as db:
                db.execute(
                    "UPDATE vn2_executions SET status='simulated',updated=? "
                    "WHERE id=? AND tenant=? AND status IN ('executing','unknown')",
                    (self._now(), execution_id, actor.tenant),
                )
                db.execute(
                    "UPDATE vn2_proposals SET status='simulated' "
                    "WHERE id=? AND tenant=? AND status IN ('executing','unknown')",
                    (proposal_id, actor.tenant),
                )
                self.store.audit(
                    db,
                    actor,
                    "vn2.execution.simulated",
                    proposal_id,
                    {"execution": execution_id, "digest": row["digest"]},
                )
                fresh = db.execute(
                    "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?",
                    (proposal_id, actor.tenant),
                ).fetchone()
                return self._public(fresh, db=db)
        except Problem as exc:
            if exc.code == "stale_state_version":
                # The guarded transaction rolled back. Reconcile without replaying.
                self._reconcile_tx(actor, proposal_id, actor.tenant)
            raise
        except Exception:
            # Leave executing/effect state for explicit reconciliation; never auto-replay.
            with self.store.connect(write=True) as db:
                db.execute(
                    "UPDATE vn2_executions SET status='unknown',updated=? "
                    "WHERE id=? AND tenant=? AND status='executing'",
                    (self._now(), execution_id, actor.tenant),
                )
                db.execute(
                    "UPDATE vn2_proposals SET status='unknown' WHERE id=? AND tenant=? "
                    "AND status='executing'",
                    (proposal_id, actor.tenant),
                )
                self.store.audit(
                    db,
                    actor,
                    "vn2.execution.unknown",
                    proposal_id,
                    {"execution": execution_id, "digest": row["digest"]},
                )
            raise Problem(503, "execution_state_unknown_reconcile_required") from None

    def recover_pending(self) -> None:
        """Startup recovery: executing -> unknown, reconcile explicitly (no replay)."""
        now = self._now()
        with self.store.connect(write=True) as db:
            rows = db.execute(
                "SELECT id,tenant FROM vn2_proposals WHERE status='executing'"
            ).fetchall()
            for row in rows:
                db.execute(
                    "UPDATE vn2_executions SET status='unknown',updated=? "
                    "WHERE tenant=? AND proposal=? AND status='executing'",
                    (now, row["tenant"], row["id"]),
                )
                db.execute(
                    "UPDATE vn2_proposals SET status='unknown' WHERE id=? AND tenant=? "
                    "AND status='executing'",
                    (row["id"], row["tenant"]),
                )
                self.store.audit(
                    db,
                    _system(row["tenant"]),
                    "vn2.execution.recovered_unknown",
                    row["id"],
                    {"replayed": False},
                )
