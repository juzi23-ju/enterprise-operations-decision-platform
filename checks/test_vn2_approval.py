"""P4B 审批与模拟执行：正常链、负例零写入、并发与幂等。"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.agent.contracts import RiskLevel
from operations.main import create_app
from operations.schemas import (
    Vn2ConfirmInput,
    Vn2DecisionInput,
    Vn2ExecuteInput,
    Vn2ProposalInput,
)
from operations.security import Problem, issue_session, resolve_session
from operations.tools import Tools
from operations.vn2_execution import ACTION, DATA_ORIGIN, Vn2Execution

STATE = "derived-asof-40"
LINES = [
    {"store_id": "s1", "product_id": "p1", "quantity": 10},
    {"store_id": "s2", "product_id": "p1", "quantity": 4},
]
EXPECTED_COST = "35.50"  # 14 * 2.50 + 2 * 0.25


@pytest.fixture(autouse=True)
def _enable(monkeypatch):
    monkeypatch.setenv("VN2_EXECUTION_ENABLED", "1")


@pytest.fixture
def executor(store):
    with store.connect(write=True) as db:
        db.execute("INSERT INTO users(id,tenant,role) VALUES('executor','A','executor')")
        db.execute("INSERT INTO users(id,tenant,role) VALUES('approver2','A','approver')")
    return resolve_session(store, issue_session(store, "executor"))


@pytest.fixture
def approver2(store, executor):
    return resolve_session(store, issue_session(store, "approver2"))


@pytest.fixture
def service(store):
    return Vn2Execution(store)


def make_input(key="idem-1", turn="turn-1", **overrides):
    values = {
        "turn_id": turn,
        "idempotency_key": key,
        "state_version": STATE,
        "candidate_id": "ma13_cov3_sf0",
        "cycle_weeks": 1,
        "lines": LINES,
    }
    values.update(overrides)
    return Vn2ProposalInput(**values)


def approved(service, buyer, approver, key="idem-1"):
    draft = service.create(buyer, make_input(key=key))
    assert draft["status"] == "draft"
    pending = service.confirm(
        buyer, draft["id"], Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1")
    )
    assert pending["status"] == "pending"
    decision = service.approve(approver, draft["id"], Vn2DecisionInput(digest=draft["digest"]))
    assert decision["status"] == "approved"
    return decision


def budget(store, tenant="A"):
    with store.connect() as db:
        row = db.execute("SELECT balance FROM vn2_budgets WHERE tenant=?", (tenant,)).fetchone()
    return None if row is None else Decimal(row["balance"])


def ledger_rows(store, tenant="A"):
    with store.connect() as db:
        return [
            dict(r) for r in db.execute("SELECT * FROM vn2_budget_ledger WHERE tenant=?", (tenant,))
        ]


def audit_actions(store, tenant="A"):
    with store.connect() as db:
        return [
            dict(r)
            for r in db.execute("SELECT * FROM audit WHERE tenant=? ORDER BY seq", (tenant,))
        ]


def test_full_chain_proposal_confirm_approve_execute_and_cost(
    store, service, buyer, approver, executor
):
    draft = service.create(buyer, make_input())
    assert draft["status"] == "draft"
    assert draft["action"] == ACTION
    assert draft["expected_cost"] == EXPECTED_COST
    assert draft["currency"] == "EUR"
    assert draft["cost_source"].startswith("synthetic:")
    assert draft["data_origin"] == DATA_ORIGIN
    assert draft["lines"][0] == {"store_id": "s1", "product_id": "p1", "quantity": 10}
    assert len(draft["digest"]) == 64
    assert "confirmation" in draft

    pending = service.confirm(
        buyer, draft["id"], Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1")
    )
    assert pending["status"] == "pending"
    assert "confirmation" not in pending
    assert budget(store) is None  # no budget movement before approval

    decision = service.approve(approver, draft["id"], Vn2DecisionInput(digest=draft["digest"]))
    assert decision["status"] == "approved"
    assert decision["approver"] == "approver"
    assert budget(store) == Decimal("1000.00") - Decimal(EXPECTED_COST)

    result = service.execute(executor, draft["id"], Vn2ExecuteInput(digest=draft["digest"]))
    assert result["status"] == "simulated"
    execution = result["execution"]
    assert execution["status"] == "simulated"
    assert execution["cost"] == EXPECTED_COST
    assert execution["currency"] == "EUR"
    assert execution["data_origin"] == DATA_ORIGIN
    payload = execution["result"]
    assert payload["status"] == "simulated"
    assert payload["data_origin"] == DATA_ORIGIN
    assert payload["total_units"] == 14
    assert payload["cost"] == EXPECTED_COST
    assert all(line["scheduled_arrival_week"] == 41 for line in payload["lines"])
    assert budget(store) == Decimal("1000.00") - Decimal(EXPECTED_COST)
    entries = [row["entry"] for row in ledger_rows(store)]
    assert entries == ["reserve", "charge"]
    assert all(
        row["currency"] == "EUR" and row["data_origin"].startswith("synthetic:")
        for row in ledger_rows(store)
    )
    actions = [row["action"] for row in audit_actions(store)]
    for expected in (
        "vn2.proposal.created",
        "vn2.proposal.confirmed",
        "vn2.proposal.approved",
        "vn2.budget.reserve",
        "vn2.execution.claimed",
        "vn2.execution.effect",
        "vn2.execution.simulated",
    ):
        assert expected in actions
    created = next(row for row in audit_actions(store) if row["action"] == "vn2.proposal.created")
    assert draft["digest"] in created["detail"]
    get = service.get(buyer, draft["id"])
    assert get["status"] == "simulated"
    assert "confirmation" not in get


def test_idempotent_execute_returns_same_result_and_no_double_charge(
    store, service, buyer, approver, executor
):
    decision = approved(service, buyer, approver)
    first = service.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    second = service.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    assert first["execution"]["id"] == second["execution"]["id"]
    assert first["execution"]["result"] == second["execution"]["result"]
    assert [row["entry"] for row in ledger_rows(store)] == ["reserve", "charge"]
    assert budget(store) == Decimal("1000.00") - Decimal(EXPECTED_COST)
    with pytest.raises(Problem) as exc:
        service.execute(executor, decision["id"], Vn2ExecuteInput(digest="0" * 64))
    assert exc.value.status == 409


def test_create_idempotency_same_key_same_input_vs_conflict(store, service, buyer):
    first = service.create(buyer, make_input())
    again = service.create(buyer, make_input())
    assert again["id"] == first["id"]
    assert again["digest"] == first["digest"]
    with pytest.raises(Problem) as exc:
        service.create(
            buyer, make_input(lines=[{"store_id": "s1", "product_id": "p1", "quantity": 1}])
        )
    assert exc.value.status == 409
    assert exc.value.code == "idempotency_conflict"
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM vn2_proposals").fetchone()[0] == 1


def test_reject_then_no_execution_and_release_on_reject_after_approve(
    store, service, buyer, approver, executor
):
    draft = service.create(buyer, make_input())
    service.confirm(
        buyer, draft["id"], Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1")
    )
    rejected = service.reject(approver, draft["id"], Vn2DecisionInput(digest=draft["digest"]))
    assert rejected["status"] == "rejected"
    assert budget(store) is None
    with pytest.raises(Problem) as exc:
        service.execute(executor, draft["id"], Vn2ExecuteInput(digest=draft["digest"]))
    assert exc.value.status == 409
    assert ledger_rows(store) == []

    second = approved(service, buyer, approver, key="idem-2")
    assert budget(store) == Decimal("1000.00") - Decimal(EXPECTED_COST)
    rejected_after = service.reject(
        approver, second["id"], Vn2DecisionInput(digest=second["digest"])
    )
    assert rejected_after["status"] == "rejected"
    assert budget(store) == Decimal("1000.00")
    assert [row["entry"] for row in ledger_rows(store)] == ["reserve", "release"]


def test_self_approval_forbidden_even_for_admin(store, buyer, approver, admin):
    service = Vn2Execution(store)
    draft = service.create(admin, make_input(key="admin-key"))
    service.confirm(
        admin, draft["id"], Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1")
    )
    with pytest.raises(Problem) as exc:
        service.approve(admin, draft["id"], Vn2DecisionInput(digest=draft["digest"]))
    assert exc.value.status == 403
    assert exc.value.code == "self_approval_forbidden"
    assert service.get(admin, draft["id"])["status"] == "pending"
    assert budget(store) is None
    # A different approver in the same tenant can approve the admin's proposal.
    result = service.approve(approver, draft["id"], Vn2DecisionInput(digest=draft["digest"]))
    assert result["status"] == "approved"


def test_confirm_binding_mismatch_replay_expired_and_self_confirm_zero_write(
    store, service, buyer, approver
):
    draft = service.create(buyer, make_input())
    pid = draft["id"]
    ticket = draft["confirmation"]
    bad_cases = [
        (buyer, Vn2ConfirmInput(confirmation=ticket, turn_id="wrong-turn")),
        (buyer, Vn2ConfirmInput(confirmation="x" * 40, turn_id="turn-1")),
        (approver, Vn2ConfirmInput(confirmation=ticket, turn_id="turn-1")),
        (approver, Vn2ConfirmInput(confirmation=ticket, turn_id="turn-1")),
    ]
    for actor, request in bad_cases:
        with pytest.raises(Problem) as exc:
            service.confirm(actor, pid, request)
        assert exc.value.status == 409
    assert service.get(buyer, pid)["status"] == "draft"
    with store.connect() as db:
        assert (
            db.execute("SELECT used FROM vn2_confirmations WHERE proposal=?", (pid,)).fetchone()[0]
            == 0
        )
    service.confirm(buyer, pid, Vn2ConfirmInput(confirmation=ticket, turn_id="turn-1"))
    with pytest.raises(Problem) as exc:
        service.confirm(buyer, pid, Vn2ConfirmInput(confirmation=ticket, turn_id="turn-1"))
    assert exc.value.status == 409
    assert service.get(buyer, pid)["status"] == "pending"

    # Expired confirmation: zero write, status stays draft.
    other = service.create(buyer, make_input(key="expired-key", turn="turn-2"))
    with store.connect(write=True) as db:
        db.execute(
            "UPDATE vn2_confirmations SET expires=? WHERE proposal=?",
            (time.time() - 1, other["id"]),
        )
        db.execute(
            "UPDATE vn2_proposals SET confirm_expires=? WHERE id=?", (time.time() - 1, other["id"])
        )
    with pytest.raises(Problem) as exc:
        service.confirm(
            buyer,
            other["id"],
            Vn2ConfirmInput(confirmation=other["confirmation"], turn_id="turn-2"),
        )
    assert exc.value.status == 409
    with store.connect() as db:
        assert (
            db.execute("SELECT status FROM vn2_proposals WHERE id=?", (other["id"],)).fetchone()[0]
            == "draft"
        )
        assert (
            db.execute(
                "SELECT used FROM vn2_confirmations WHERE proposal=?", (other["id"],)
            ).fetchone()[0]
            == 0
        )


def test_digest_tamper_and_approval_binding_zero_write(store, service, buyer, approver):
    draft = service.create(buyer, make_input())
    service.confirm(
        buyer, draft["id"], Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1")
    )
    with pytest.raises(Problem) as exc:
        service.approve(approver, draft["id"], Vn2DecisionInput(digest="f" * 64))
    assert exc.value.status == 409
    assert exc.value.code == "approval_digest_mismatch"
    with store.connect(write=True) as db:
        db.execute(
            "UPDATE vn2_proposals SET payload=REPLACE(payload,'\"quantity\":10',"
            "'\"quantity\":99') WHERE id=?",
            (draft["id"],),
        )
    with pytest.raises(Problem) as exc:
        service.approve(approver, draft["id"], Vn2DecisionInput(digest=draft["digest"]))
    assert exc.value.status == 409
    assert service.get(approver, draft["id"])["status"] == "pending"
    assert budget(store) is None


def test_cross_tenant_and_role_separation_zero_write(
    store, service, buyer, approver, admin, executor, other
):
    decision = approved(service, buyer, approver)
    pid = decision["id"]
    for actor in (other,):
        with pytest.raises(Problem) as exc:
            service.get(actor, pid)
        assert exc.value.status == 404
        for call in (
            lambda actor=actor: service.approve(
                actor, pid, Vn2DecisionInput(digest=decision["digest"])
            ),
            lambda actor=actor: service.reject(
                actor, pid, Vn2DecisionInput(digest=decision["digest"])
            ),
            lambda actor=actor: service.execute(
                actor, pid, Vn2ExecuteInput(digest=decision["digest"])
            ),
            lambda actor=actor: service.confirm(
                actor, pid, Vn2ConfirmInput(confirmation="y" * 40, turn_id="turn-1")
            ),
        ):
            with pytest.raises(Problem) as exc:
                call()
            assert exc.value.status in (403, 404)
    assert service.get(approver, pid)["status"] == "approved"
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM vn2_executions").fetchone()[0] == 0
    # Confirmation duty: approver cannot confirm someone else's draft.
    with pytest.raises(Problem) as exc:
        service.confirm(approver, pid, Vn2ConfirmInput(confirmation="z" * 40, turn_id="turn-1"))
    assert exc.value.status == 409
    # Execution duty separated from approval and proposal.
    with pytest.raises(Problem) as exc:
        service.execute(approver, pid, Vn2ExecuteInput(digest=decision["digest"]))
    assert exc.value.status == 403
    with pytest.raises(Problem) as exc:
        service.execute(buyer, pid, Vn2ExecuteInput(digest=decision["digest"]))
    assert exc.value.status == 403
    # Admin may execute only when neither proposer nor approver.
    admin_draft = service.create(admin, make_input(key="admin-exec"))
    service.confirm(
        admin,
        admin_draft["id"],
        Vn2ConfirmInput(confirmation=admin_draft["confirmation"], turn_id="turn-1"),
    )
    service.approve(approver, admin_draft["id"], Vn2DecisionInput(digest=admin_draft["digest"]))
    with pytest.raises(Problem) as exc:
        service.execute(admin, admin_draft["id"], Vn2ExecuteInput(digest=admin_draft["digest"]))
    assert exc.value.status == 403
    assert exc.value.code == "execution_duty_separation_forbidden"
    # Buyer's proposal was approved by approver: admin is neither proposer nor approver.
    done = service.execute(admin, pid, Vn2ExecuteInput(digest=decision["digest"]))
    assert done["status"] == "simulated"
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM vn2_executions").fetchone()[0] == 1


def test_stale_state_version_rejected_and_requires_regeneration(
    store, service, buyer, approver, executor
):
    draft = service.create(buyer, make_input())
    with store.connect(write=True) as db:
        db.execute(
            "INSERT INTO vn2_state_versions(tenant,state_version,updated) VALUES('A',?,?)",
            ("derived-asof-41", time.time()),
        )
    with pytest.raises(Problem) as exc:
        service.create(buyer, make_input(key="stale-new"))
    assert exc.value.status == 409
    assert exc.value.code == "stale_state_version"
    with pytest.raises(Problem) as exc:
        service.confirm(
            buyer,
            draft["id"],
            Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1"),
        )
    assert exc.value.status == 409
    assert exc.value.code == "stale_state_version"
    with store.connect() as db:
        assert (
            db.execute("SELECT status FROM vn2_proposals WHERE id=?", (draft["id"],)).fetchone()[0]
            == "draft"
        )
        assert (
            db.execute(
                "SELECT used FROM vn2_confirmations WHERE proposal=?", (draft["id"],)
            ).fetchone()[0]
            == 0
        )
    # Fresh proposal, approved, then state version moves before execute.
    with store.connect(write=True) as db:
        db.execute(
            "UPDATE vn2_state_versions SET state_version=? WHERE tenant='A'", ("derived-asof-40",)
        )
    decision = approved(service, buyer, approver, key="fresh-key")
    with store.connect(write=True) as db:
        db.execute(
            "UPDATE vn2_state_versions SET state_version=? WHERE tenant='A'", ("derived-asof-42",)
        )
    with pytest.raises(Problem) as exc:
        service.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    assert exc.value.status == 409
    assert exc.value.code == "stale_state_version"
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM vn2_executions").fetchone()[0] == 0
        assert (
            db.execute("SELECT status FROM vn2_proposals WHERE id=?", (decision["id"],)).fetchone()[
                0
            ]
            == "approved"
        )


def test_insufficient_synthetic_budget_zero_side_effect(store, buyer, approver):
    service = Vn2Execution(store, initial_budget="1.00")
    draft = service.create(buyer, make_input())
    service.confirm(
        buyer, draft["id"], Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1")
    )
    with pytest.raises(Problem) as exc:
        service.approve(approver, draft["id"], Vn2DecisionInput(digest=draft["digest"]))
    assert exc.value.status == 409
    assert exc.value.code == "insufficient_synthetic_budget"
    assert service.get(buyer, draft["id"])["status"] == "pending"
    assert ledger_rows(store) == []
    assert budget(store) == Decimal("1.00")


def test_concurrent_approve_and_execute_have_single_side_effect(
    store, service, buyer, approver, approver2, executor
):
    draft = service.create(buyer, make_input())
    service.confirm(
        buyer, draft["id"], Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1")
    )

    def approve(actor):
        try:
            service.approve(actor, draft["id"], Vn2DecisionInput(digest=draft["digest"]))
            return "ok"
        except Problem:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(approve, (approver, approver2)))
    assert sorted(outcomes) == ["conflict", "ok"]
    assert service.get(approver, draft["id"])["status"] == "approved"
    assert [row["entry"] for row in ledger_rows(store)] == ["reserve"]
    assert budget(store) == Decimal("1000.00") - Decimal(EXPECTED_COST)

    def execute(_):
        try:
            return service.execute(executor, draft["id"], Vn2ExecuteInput(digest=draft["digest"]))[
                "execution"
            ]["id"]
        except Problem as exc:
            return f"problem:{exc.code}"

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(execute, range(4)))
    successes = [item for item in results if not str(item).startswith("problem:")]
    assert len(successes) >= 1
    assert len(set(successes)) == 1
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM vn2_executions").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM vn2_execution_effects").fetchone()[0] == 1
    assert [row["entry"] for row in ledger_rows(store)] == ["reserve", "charge"]
    assert budget(store) == Decimal("1000.00") - Decimal(EXPECTED_COST)


def test_flag_disabled_blocks_writes_with_zero_side_effect(store, monkeypatch, buyer):
    monkeypatch.delenv("VN2_EXECUTION_ENABLED")
    service = Vn2Execution(store)
    with pytest.raises(Problem) as exc:
        service.create(buyer, make_input())
    assert exc.value.status == 503
    assert exc.value.code == "vn2_execution_disabled"
    with store.connect() as db:
        for table in (
            "vn2_proposals",
            "vn2_confirmations",
            "vn2_executions",
            "vn2_budget_ledger",
            "vn2_budgets",
        ):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    monkeypatch.setenv("VN2_EXECUTION_ENABLED", "1")
    draft = service.create(buyer, make_input())
    monkeypatch.delenv("VN2_EXECUTION_ENABLED")
    for call in (
        lambda: service.confirm(
            buyer,
            draft["id"],
            Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1"),
        ),
        lambda: service.approve(buyer, draft["id"], Vn2DecisionInput(digest=draft["digest"])),
        lambda: service.reject(buyer, draft["id"], Vn2DecisionInput(digest=draft["digest"])),
        lambda: service.execute(buyer, draft["id"], Vn2ExecuteInput(digest=draft["digest"])),
    ):
        with pytest.raises(Problem) as exc:
            call()
        assert exc.value.status == 503
    assert service.get(buyer, draft["id"])["status"] == "draft"


def test_http_frozen_contract_and_identity_fields_rejected(store):
    with store.connect(write=True) as db:
        db.execute("INSERT INTO users(id,tenant,role) VALUES('executor','A','executor')")
    with TestClient(create_app(store=store)) as client:

        def headers_for(who):
            token = issue_session(store, who)
            return {"X-Ops-UI": "1", "Authorization": f"Bearer {token}"}

        buyer_h = headers_for("buyer")
        approver_h = headers_for("approver")
        executor_h = headers_for("executor")
        body = {
            "turn_id": "turn-1",
            "idempotency_key": "http-1",
            "state_version": STATE,
            "candidate_id": "ma13_cov3_sf0",
            "cycle_weeks": 1,
            "lines": LINES,
        }
        for forged in ({"tenant": "B"}, {"actor": "other"}, {"role": "admin"}, {"session": "s"}):
            assert (
                client.post(
                    "/api/vn2/proposals", json={**body, **forged}, headers=buyer_h
                ).status_code
                == 422
            )
        assert client.get("/api/vn2/proposals/x", headers=buyer_h).status_code == 404
        created = client.post("/api/vn2/proposals", json=body, headers=buyer_h)
        assert created.status_code == 200
        proposal = created.json()
        pid = proposal["id"]
        assert proposal["status"] == "draft"
        confirmed = client.post(
            f"/api/vn2/proposals/{pid}/confirm",
            json={"confirmation": proposal["confirmation"], "turn_id": "turn-1"},
            headers=buyer_h,
        )
        assert confirmed.status_code == 200
        assert confirmed.json()["status"] == "pending"
        denied = client.post(
            f"/api/vn2/proposals/{pid}/approve",
            json={"digest": proposal["digest"]},
            headers=buyer_h,
        )
        assert denied.status_code == 403
        approved = client.post(
            f"/api/vn2/proposals/{pid}/approve",
            json={"digest": proposal["digest"]},
            headers=approver_h,
        )
        assert approved.status_code == 200
        assert approved.json()["status"] == "approved"
        executed = client.post(
            f"/api/vn2/proposals/{pid}/execute",
            json={"digest": proposal["digest"]},
            headers=executor_h,
        )
        assert executed.status_code == 200
        assert executed.json()["status"] == "simulated"
        fetched = client.get(f"/api/vn2/proposals/{pid}", headers=buyer_h)
        assert fetched.status_code == 200
        assert fetched.json()["execution"]["cost"] == EXPECTED_COST
        assert "timeline" not in fetched.json()
        route = "/api/vn2/proposals"
        assert client.get(route, headers=headers_for("other")).json() == []
        with store.connect(write=True) as db:
            db.execute("INSERT INTO users(id,tenant,role) VALUES('peer','A','buyer')")
        assert client.get(route, headers=headers_for("peer")).json() == []
        for headers in (buyer_h, approver_h, executor_h):
            summary = client.get(route, headers=headers).json()[0]
            assert summary["id"] == pid and summary["status"] == "simulated"
            assert not {"confirmation", "session", "idempotency_key", "digest"} & summary.keys()
        log = client.get(f"{route}/{pid}", headers=approver_h).json()["timeline"]
        assert log[-1]["action"] == "vn2.execution.simulated"
        assert all(set(entry) == {"actor", "action", "created"} for entry in log)
        rejected = client.post(
            f"/api/vn2/proposals/{pid}/reject",
            json={"digest": proposal["digest"]},
            headers=approver_h,
        )
        assert rejected.status_code == 409
        # Disabled flag: HTTP write endpoint returns 503 with zero side effects.
        import os

        os.environ.pop("VN2_EXECUTION_ENABLED", None)
        try:
            body2 = {**body, "idempotency_key": "http-2"}
            off = client.post("/api/vn2/proposals", json=body2, headers=buyer_h)
            assert off.status_code == 503
            assert off.json()["error"] == "vn2_execution_disabled"
        finally:
            os.environ["VN2_EXECUTION_ENABLED"] = "1"
        assert client.get(f"/api/vn2/proposals/{pid}", headers=buyer_h).status_code == 200


def test_model_tool_list_has_no_apply_or_write(store):
    class FakeKnowledge:
        pass

    tools = Tools(FakeKnowledge())
    names = [spec.name for spec in tools.specs()]
    assert all(spec.risk == RiskLevel.READ for spec in tools.specs())
    assert all(item["risk"] == "read" for item in tools.metadata())
    for forbidden in (
        "apply",
        "apply_simulated_execution",
        "execute",
        "approve",
        "confirm_proposal",
    ):
        assert forbidden not in names
    assert not any("apply" in name or "execute" in name for name in names)
    for name in ("apply_simulated_execution", "apply", "vn2_execute"):
        with pytest.raises(Problem) as exc:
            tools.execute(None, name, {})
        assert exc.value.status == 422
    with TestClient(create_app(store=store)) as client:
        headers = {"X-Ops-UI": "1", "Authorization": f"Bearer {issue_session(store, 'admin')}"}
        listing = client.get("/api/tools", headers=headers).json()
        assert all(tool["risk"] == "read" for tool in listing)
        assert not any("apply" in tool["name"] for tool in listing)


@pytest.mark.parametrize("quantity,expected", [(12, "verified"), (1, "verification_failed")])
def test_order_cases_http(
    store, buyer, approver, executor, service, monkeypatch, quantity, expected
):
    draft = service.create(buyer, make_input(lines=[dict(LINES[0], quantity=quantity)]))
    pid = draft["id"]
    service.confirm(
        buyer, pid, Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1")
    )
    service.approve(approver, pid, Vn2DecisionInput(digest=draft["digest"]))
    service.execute(executor, pid, Vn2ExecuteInput(digest=draft["digest"]))
    with TestClient(create_app(store=store)) as client:

        def auth(who):
            return {"Authorization": f"Bearer {issue_session(store, who)}"}

        url = "/api/vn2/cases"
        body = {"proposal_id": pid}
        for extra in ({"actor": "admin"}, {"backtests": {}}, {"tenant": "B"}):
            assert (
                client.post(url, json={**body, **extra}, headers=auth("buyer")).status_code == 422
            )
        assert client.post(url, json=body, headers=auth("other")).status_code == 404
        r = client.post(url, json=body, headers=auth("buyer"))
        assert r.status_code == 200, r.text
        assert client.get(url, headers=auth("other")).json() == []
        assert client.post(url, json=body, headers=auth("buyer")).status_code == 409
        path = url + "/" + r.json()["case_id"]

        def act(who, action, reason=""):
            return client.post(path, json={"action": action, "reason": reason}, headers=auth(who))

        assert act("buyer", "approve").status_code == 403
        assert act("other", "approve").status_code == 404
        assert act("admin", "publish").status_code == 409
        assert act("approver", "approve").json()["status"] == "reviewed"
        verified = act("approver", "verify").json()
        assert verified["status"] == expected, verified
        if expected != "verified":
            assert act("admin", "publish").status_code == 409
            return
        assert act("approver", "publish").status_code == 403
        pub = act("admin", "publish").json()
        doc = pub["promotion"]["doc_id"]

        def hits(who):
            return client.post(
                "/api/knowledge/search",
                headers=auth(who),
                json={"query": "合成补货情景对照", "strategy": "lexical"},
            ).json()["hits"]

        hit = next(h for h in hits("buyer") if h["id"] == doc)
        assert not hits("other")
        assert act("admin", "revoke", "演示结束").json()["status"] == "revoked"
        assert not hits("buyer")
        assert not client.app.state.knowledge.verify(buyer, hit["citation"])
        monkeypatch.delenv("VN2_EXECUTION_ENABLED")
        assert client.post(url, json=body, headers=auth("buyer")).status_code == 503


def test_same_title_order_cases(store, buyer, approver, executor, service, monkeypatch):
    from itertools import count

    from operations.knowledge import Knowledge
    from operations.order_cases import CaseAction, OrderCases

    ids = count(1)
    monkeypatch.setattr("operations.vn2_execution.uid", lambda: f"{next(ids):a>32x}")
    admin = resolve_session(store, issue_session(store, "admin"))
    other = resolve_session(store, issue_session(store, "other"))
    knowledge = Knowledge(store)
    cases = OrderCases(service, knowledge)
    published = []
    for i in range(6):
        draft = service.create(
            buyer, make_input(key=f"case-{i}", lines=[dict(LINES[0], quantity=12)])
        )
        pid = draft["id"]
        service.confirm(
            buyer, pid, Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1")
        )
        service.approve(approver, pid, Vn2DecisionInput(digest=draft["digest"]))
        service.execute(executor, pid, Vn2ExecuteInput(digest=draft["digest"]))
        cid = cases.create(buyer, pid)["case_id"]
        for action in ("approve", "verify"):
            cases.act(approver, cid, CaseAction(action=action))
        cases.act(admin, cid, CaseAction(action="publish"))
        published.append((pid, cid))

    first, second = published[0][0], published[1][0]
    for ref in (first[:12], f"{first}、{second}", "0" * 32):
        result = knowledge.search(buyer, f"提案编号：{ref} 合成补货情景对照")
        assert result["abstain"] and not result["hits"]
    assert len(knowledge.search(buyer, "合成补货情景对照", top_k=10)["hits"]) == 6
    for pid, cid in published:
        query = f"提案编号：{pid} 的合成补货情景对照"
        result = knowledge.search(buyer, query)
        assert not result["abstain"]
        assert [h["id"] for h in result["hits"]] == [f"case_{cid}"]
        assert knowledge.search(other, query)["abstain"]
        citation = result["hits"][0]["citation"]
        assert knowledge.verify(buyer, citation)
        cases.act(admin, cid, CaseAction(action="revoke", reason="演示结束"))
        assert not knowledge.verify(buyer, citation)
        after = knowledge.search(buyer, query)
        assert after["abstain"] and not after["hits"]


def test_p12_receipt_read_only_review_and_scope(
    store, service, buyer, approver, executor, monkeypatch
):
    draft = service.create(buyer, make_input())
    url = f"/api/vn2/proposals/{draft['id']}/receipt"
    with TestClient(create_app(store=store)) as client:

        def auth(who):
            return {"Authorization": f"Bearer {issue_session(store, who)}"}

        assert client.get(url, headers=auth("buyer")).status_code == 409
        assert client.get(url, headers=auth("other")).status_code == 404
        service.confirm(
            buyer,
            draft["id"],
            Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1"),
        )
        service.approve(approver, draft["id"], Vn2DecisionInput(digest=draft["digest"]))
        executed = service.execute(executor, draft["id"], Vn2ExecuteInput(digest=draft["digest"]))
        before_ledger = ledger_rows(store)
        before_audit = audit_actions(store)
        monkeypatch.delenv("VN2_EXECUTION_ENABLED")
        response = client.get(url, headers=auth("buyer"))
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["execution_id"] == executed["execution"]["id"]
        assert data["expected_order_cost"] == data["settled_order_cost"] == "35.50"
        assert data["order_cost_delta"] == "0.00"
        assert data["currency"] == "EUR"
        assert data["data_origin"] == DATA_ORIGIN
        assert data["sensitivity"]["method"] == "synthetic-order-sensitivity-v1"
        windows = data["sensitivity"]["windows"]
        assert [w["candidate_total"] for w in windows] == ["4.90", "18.50"]
        assert [w["baseline_total"] for w in windows] == ["1.30", "12.50"]
        assert [w["cost_delta"] for w in windows] == ["3.60", "6.00"]
        assert [w["candidate_fill_rate"] for w in windows] == [0.75, 0.4375]
        assert client.get(url, headers=auth("approver")).json() == data
        assert client.get(url, headers=auth("other")).status_code == 404
        assert ledger_rows(store) == before_ledger
        # Auth sessions may record their own audit entries; receipt review must not.
        assert [a for a in audit_actions(store) if a["action"].startswith("vn2.")] == [
            a for a in before_audit if a["action"].startswith("vn2.")
        ]


def test_p12_receipt_rejects_tampered_stored_result(store, service, buyer, approver, executor):
    decision = approved(service, buyer, approver)
    executed = service.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    with store.connect(write=True) as db:
        db.execute(
            "UPDATE vn2_executions SET result='{}' WHERE id=?", (executed["execution"]["id"],)
        )
    with TestClient(create_app(store=store)) as client:
        headers = {"Authorization": f"Bearer {issue_session(store, 'buyer')}"}
        response = client.get(f"/api/vn2/proposals/{decision['id']}/receipt", headers=headers)
        assert response.status_code == 409
        assert response.json()["error"] == "execution_result_invalid"


def test_stale_approved_proposal_can_be_rejected_and_release_budget(
    store, service, buyer, approver, executor
):
    decision = approved(service, buyer, approver)
    with store.connect(write=True) as db:
        db.execute(
            "INSERT INTO vn2_state_versions VALUES('A',?,?)", ("derived-asof-41", time.time())
        )
    with pytest.raises(Problem) as exc:
        service.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    assert exc.value.code == "stale_state_version"
    rejected = service.reject(approver, decision["id"], Vn2DecisionInput(digest=decision["digest"]))
    assert rejected["status"] == "rejected"
    assert budget(store) == Decimal("1000.00")
    assert [row["entry"] for row in ledger_rows(store)] == ["reserve", "release"]
