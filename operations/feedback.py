"""Review plus independently computed evaluation gate. No training or auto-publishing."""

import json
import time

from app.agent.trajectory_feedback import check_leakage, redact
from operations.knowledge import Knowledge
from operations.security import Problem, reject_secrets, require_role
from operations.storage import digest, dump, uid

_CASE_SEED_TRUSTED_ID_PATHS = {
    "$.proposal_id": r"[a-f0-9]{32}",
    "$.execution_id": r"[a-f0-9]{32}",
    "$.proposal_digest": r"[a-f0-9]{64}",
    "$.execution_digest": r"[a-f0-9]{64}",
}


def _collect_references(value, references):
    if isinstance(value, dict):
        for key in ("citations", "hits"):
            items = value.get(key)
            if isinstance(items, list):
                references.extend(items)
        for item in value.values():
            _collect_references(item, references)
    elif isinstance(value, list):
        for item in value:
            _collect_references(item, references)


class Feedback:
    def __init__(self, store):
        self.store = store
        self.knowledge = Knowledge(store)

    def _authorized(self, actor, payload, run_id=None):
        references = []
        _collect_references(payload, references)
        if run_id:
            with self.store.connect() as db:
                rows = db.execute(
                    "SELECT payload FROM events WHERE tenant=? AND run=?",
                    (actor.tenant, run_id),
                ).fetchall()
            for row in rows:
                _collect_references(json.loads(row["payload"]), references)
        return all(self.knowledge.verify(actor, hit) for hit in references)

    def create(self, actor, request):
        run = self.store.run(actor, request.run_id)
        with self.store.connect() as db:
            job = db.execute(
                "SELECT state FROM dispatch_jobs WHERE run=?", (request.run_id,)
            ).fetchone()
        if job and job["state"] not in {
            "completed",
            "clarification_needed",
            "failed",
            "budget_exceeded",
            "cancelled",
            "interrupted",
        }:
            raise Problem(409, "feedback_requires_harness_terminal")
        if run["status"] in ("queued", "running"):
            raise Problem(409, "feedback_requires_terminal_run")
        source = json.loads(run["result"] or "{}")
        if not self._authorized(actor, {"result": source}, request.run_id):
            raise Problem(409, "feedback_evidence_changed")
        reject_secrets(request.note)
        payload = redact(
            {
                "instruction": run["input"],
                "result": json.loads(run["result"] or "{}"),
                "rating": request.rating,
                "note": request.note,
                "data_origin": "synthetic:platform",
            }
        )
        with self.store.connect(write=True) as db:
            prior = db.execute(
                "SELECT id FROM feedback WHERE tenant=? AND actor=? AND run=?",
                (actor.tenant, actor.id, request.run_id),
            ).fetchone()
            if prior:
                raise Problem(409, "feedback_already_exists")
            item = uid()
            db.execute(
                "INSERT INTO feedback(id,tenant,actor,run,payload,created) VALUES(?,?,?,?,?,?)",
                (item, actor.tenant, actor.id, request.run_id, dump(payload), time.time()),
            )
            self.store.audit(db, actor, "feedback_recorded", item)
        return {"id": item, "payload": payload, "review": "pending", "evaluation": "pending"}

    def vn2_case_seed(self, actor, execution_id, rating, note=""):
        """P6 飞轮入口：把 P4B 模拟执行结果与成本反馈收成案例种子（不落业务状态）。

        仅接受本租户、状态为 ``simulated`` 且成本与执行记录一致的执行结果；
        note 经 redact 脱敏并做泄漏检查。返回确定性种子（含 ``seed_digest``），
        重复调用幂等；案例去重发生在飞轮建案阶段。
        """
        if rating not in ("useful", "incorrect", "unsafe"):
            raise Problem(422, "invalid_rating")
        reject_secrets(note)
        with self.store.connect() as db:
            execution = db.execute(
                "SELECT * FROM vn2_executions WHERE id=? AND tenant=?",
                (execution_id, actor.tenant),
            ).fetchone()
            proposal = (
                db.execute(
                    "SELECT * FROM vn2_proposals WHERE id=? AND tenant=?",
                    (execution["proposal"], actor.tenant),
                ).fetchone()
                if execution is not None
                else None
            )
        if execution is None or proposal is None:
            raise Problem(404, "execution_not_found")
        if actor.id != proposal["actor"] and actor.role not in ("approver", "executor", "admin"):
            raise Problem(404, "execution_not_found")
        if execution["status"] != "simulated" or not execution["result"]:
            raise Problem(409, "execution_not_simulated")
        try:
            result = json.loads(execution["result"])
        except json.JSONDecodeError as exc:
            raise Problem(409, "execution_result_invalid") from exc
        if (
            not isinstance(result, dict)
            or result.get("status") != "simulated"
            or result.get("currency") != execution["currency"]
            or result.get("cost") != execution["cost"]
        ):
            raise Problem(409, "execution_result_invalid")
        redacted_note = redact({"note": note}).get("note", "")
        payload = {
            "source": "p4b_simulated_execution",
            "execution_id": execution["id"],
            "execution_digest": execution["input_digest"],
            "proposal_id": proposal["id"],
            "proposal_digest": proposal["digest"],
            "execution_status": execution["status"],
            "execution_result": result,
            "execution_cost": execution["cost"],
            "currency": execution["currency"],
            "data_origin": execution["data_origin"],
            "state_version": proposal["state_version"],
            "candidate_id": proposal["candidate_id"],
            "as_of_week": proposal["as_of_week"],
            "rating": rating,
            "note": redacted_note,
            "feedback_actor": actor.id,
        }
        if check_leakage(payload, trusted_id_paths=_CASE_SEED_TRUSTED_ID_PATHS):
            raise Problem(422, "feedback_leakage_forbidden")
        payload["seed_digest"] = digest(payload)
        with self.store.connect(write=True) as db:
            self.store.audit(
                db,
                actor,
                "vn2_execution_feedback_collected",
                execution_id,
                {"seed_digest": payload["seed_digest"], "rating": rating},
            )
        return payload

    def _get(self, db, actor, item):
        row = db.execute(
            "SELECT * FROM feedback WHERE id=? AND tenant=?", (item, actor.tenant)
        ).fetchone()
        if row is None:
            raise Problem(404, "feedback_not_found")
        if actor.id != row["actor"] and actor.role not in ("approver", "admin"):
            raise Problem(404, "feedback_not_found")
        if not self._authorized(actor, json.loads(row["payload"]), row["run"]):
            raise Problem(403, "feedback_evidence_not_authorized")
        return dict(row)

    def list(self, actor):
        with self.store.connect() as db:
            rows = db.execute(
                "SELECT * FROM feedback WHERE tenant=? ORDER BY created DESC LIMIT 100",
                (actor.tenant,),
            ).fetchall()
        visible = [
            dict(row)
            for row in rows
            if row["actor"] == actor.id or actor.role in ("approver", "admin")
        ]
        for row in visible:
            if not self._authorized(actor, json.loads(row["payload"]), row["run"]):
                row["payload"] = dump({"error": "evidence_changed", "redacted": True})
        return visible

    def review(self, actor, item, decision):
        require_role(actor, "approver", "admin")
        if decision not in ("approve", "reject"):
            raise Problem(422, "invalid_review")
        with self.store.connect(write=True) as db:
            row = self._get(db, actor, item)
            if row["actor"] == actor.id:
                raise Problem(403, "self_review_forbidden")
            if row["review"] != "pending":
                raise Problem(409, "review_already_decided")
            review = "approved" if decision == "approve" else "rejected"
            db.execute(
                "UPDATE feedback SET review=?,reviewer=? WHERE id=? AND tenant=?",
                (review, actor.id, item, actor.tenant),
            )
            self.store.audit(db, actor, "feedback_" + review, item)
        return {"id": item, "review": review}

    def evaluate(self, actor, item):
        require_role(actor, "admin")
        with self.store.connect(write=True) as db:
            row = self._get(db, actor, item)
            payload = json.loads(row["payload"])
            run = db.execute(
                "SELECT status,usage FROM runs WHERE id=? AND tenant=?", (row["run"], actor.tenant)
            ).fetchone()
            passed = (
                run
                and run["status"] == "completed"
                and payload["rating"] == "useful"
                and bool(json.loads(run["usage"]).get("steps"))
                and not check_leakage(payload)
            )
            state = "passed" if passed else "failed"
            db.execute(
                "UPDATE feedback SET evaluation=? WHERE id=? AND tenant=?",
                (state, item, actor.tenant),
            )
            self.store.audit(
                db,
                actor,
                "feedback_trace_evaluated",
                item,
                {"gate": "deterministic_trace_check", "passed": bool(passed)},
            )
        return {
            "id": item,
            "evaluation": state,
            "gate": "deterministic_trace_check",
            "limitation": "轨迹完整性门，不代表业务质量或模型泛化评测",
        }

    def export(self, actor, item):
        require_role(actor, "admin")
        with self.store.connect(write=True) as db:
            row = self._get(db, actor, item)
            if row["review"] != "approved" or row["evaluation"] != "passed":
                raise Problem(409, "feedback_dual_gate_required")
            candidate = {
                "case_id": row["id"],
                "namespace_hash": digest(actor.tenant)[:16],
                "payload": json.loads(row["payload"]),
                "data_origin": "synthetic:platform",
                "training_enabled": False,
                "publication": "manual_only",
            }
            if check_leakage(candidate):
                raise Problem(409, "feedback_leakage_detected")
            self.store.audit(db, actor, "case_exported_not_published", item)
            return candidate
