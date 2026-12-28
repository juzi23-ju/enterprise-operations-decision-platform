"""Deterministic UI-only confirmation and independent approval for synthetic no-op."""

import secrets
import time

from operations.security import Problem, require_role
from operations.storage import digest, token_digest, uid


class Governance:
    def __init__(self, store):
        self.store = store

    @staticmethod
    def visible(db, actor, proposal_id):
        row = db.execute(
            "SELECT * FROM proposals WHERE id=? AND tenant=?", (proposal_id, actor.tenant)
        ).fetchone()
        if row is None or (row["actor"] != actor.id and actor.role not in ("approver", "admin")):
            raise Problem(404, "proposal_not_found")
        return dict(row)

    def get(self, actor, proposal_id):
        with self.store.connect() as db:
            return self.visible(db, actor, proposal_id)

    def list(self, actor):
        with self.store.connect() as db:
            if actor.role in ("approver", "admin"):
                rows = db.execute(
                    "SELECT * FROM proposals WHERE tenant=? ORDER BY created DESC LIMIT 100",
                    (actor.tenant,),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM proposals WHERE tenant=? AND actor=? "
                    "ORDER BY created DESC LIMIT 100",
                    (actor.tenant, actor.id),
                ).fetchall()
        return [dict(row) for row in rows]

    def create(self, actor, request):
        require_role(actor, "buyer", "admin")
        identity = digest({"action": request.action, "turn": request.turn_id})
        with self.store.connect(write=True) as db:
            prior = db.execute(
                "SELECT * FROM proposals WHERE tenant=? AND actor=? AND idem=?",
                (actor.tenant, actor.id, request.idempotency_key),
            ).fetchone()
            if prior:
                if prior["digest"] != identity:
                    raise Problem(409, "idempotency_conflict")
                return dict(prior)
            proposal = uid()
            db.execute(
                "INSERT INTO proposals(id,tenant,actor,session,turn,action,digest,status,idem,"
                "created) "
                "VALUES(?,?,?,?,?,?,?,'draft',?,?)",
                (
                    proposal,
                    actor.tenant,
                    actor.id,
                    actor.session,
                    request.turn_id,
                    request.action,
                    identity,
                    request.idempotency_key,
                    time.time(),
                ),
            )
            self.store.audit(db, actor, "synthetic_proposal_created", proposal)
            return self.visible(db, actor, proposal)

    def challenge(self, actor, proposal_id):
        with self.store.connect(write=True) as db:
            row = self.visible(db, actor, proposal_id)
            if (row["actor"], row["session"], row["status"]) != (actor.id, actor.session, "draft"):
                raise Problem(409, "confirmation_binding_mismatch")
            # Only one outstanding challenge per proposal/session.
            db.execute(
                "UPDATE confirmations SET used=1 WHERE tenant=? AND proposal=?",
                (actor.tenant, proposal_id),
            )
            ticket = secrets.token_urlsafe(32)
            db.execute(
                "INSERT INTO confirmations(digest,tenant,actor,session,turn,proposal,action_digest,"
                "expires) VALUES(?,?,?,?,?,?,?,?)",
                (
                    token_digest(ticket),
                    actor.tenant,
                    actor.id,
                    actor.session,
                    row["turn"],
                    proposal_id,
                    row["digest"],
                    time.time() + 180,
                ),
            )
            return ticket

    def confirm(self, actor, proposal_id, ticket, turn):
        with self.store.connect(write=True) as db:
            proposal = self.visible(db, actor, proposal_id)
            row = db.execute(
                "SELECT * FROM confirmations WHERE digest=? AND tenant=? AND actor=? AND session=? "
                "AND proposal=? AND turn=? AND expires>? AND used=0",
                (
                    token_digest(ticket),
                    actor.tenant,
                    actor.id,
                    actor.session,
                    proposal_id,
                    turn,
                    time.time(),
                ),
            ).fetchone()
            expected = digest({"action": proposal["action"], "turn": proposal["turn"]})
            if (
                not row
                or row["action_digest"] != proposal["digest"]
                or expected != proposal["digest"]
                or proposal["status"] != "draft"
                or proposal["session"] != actor.session
                or proposal["actor"] != actor.id
            ):
                raise Problem(409, "confirmation_invalid_expired_or_used")
            db.execute("UPDATE confirmations SET used=1 WHERE digest=?", (token_digest(ticket),))
            db.execute(
                "UPDATE proposals SET status='pending' WHERE id=? AND tenant=?",
                (proposal_id, actor.tenant),
            )
            self.store.audit(db, actor, "ui_confirmed_synthetic", proposal_id)
            return self.visible(db, actor, proposal_id)

    def decide(self, actor, proposal_id, decision):
        require_role(actor, "approver", "admin")
        if decision not in ("approve", "reject"):
            raise Problem(422, "invalid_decision")
        with self.store.connect(write=True) as db:
            proposal = self.visible(db, actor, proposal_id)
            if proposal["actor"] == actor.id:
                raise Problem(403, "self_approval_forbidden")
            if proposal["status"] != "pending":
                raise Problem(409, "invalid_approval_transition")
            if proposal["action"] != "synthetic:no_op":
                raise Problem(409, "business_execution_not_connected")
            expected = digest({"action": proposal["action"], "turn": proposal["turn"]})
            if expected != proposal["digest"]:
                raise Problem(409, "proposal_digest_mismatch")
            status = "simulated" if decision == "approve" else "rejected"
            db.execute(
                "UPDATE proposals SET status=?,approver=? WHERE id=? AND tenant=?",
                (status, actor.id, proposal_id, actor.tenant),
            )
            self.store.audit(db, actor, "synthetic_" + status, proposal_id, {"business_writes": 0})
            return self.visible(db, actor, proposal_id)
