"""P4B 故障注入、Unknown 对账与重启恢复：不自动重复执行。"""

from __future__ import annotations

from decimal import Decimal

import pytest

from operations.schemas import Vn2ConfirmInput, Vn2DecisionInput, Vn2ExecuteInput, Vn2ProposalInput
from operations.security import Problem, issue_session, resolve_session
from operations.vn2_execution import Vn2Execution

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
    return resolve_session(store, issue_session(store, "executor"))


def make_input(key="idem-1"):
    return Vn2ProposalInput(
        turn_id="turn-1",
        idempotency_key=key,
        state_version=STATE,
        candidate_id="ma13_cov3_sf0",
        cycle_weeks=1,
        lines=LINES,
    )


def approved(store, service, buyer, approver):
    draft = service.create(buyer, make_input())
    service.confirm(
        buyer, draft["id"], Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1")
    )
    decision = service.approve(approver, draft["id"], Vn2DecisionInput(digest=draft["digest"]))
    return decision


def budget(store):
    with store.connect() as db:
        return Decimal(db.execute("SELECT balance FROM vn2_budgets WHERE tenant='A'").fetchone()[0])


def counts(store):
    with store.connect() as db:
        return {
            table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("vn2_executions", "vn2_execution_effects", "vn2_budget_ledger")
        }


def ledger(store):
    with store.connect() as db:
        return [
            row["entry"] for row in db.execute("SELECT entry FROM vn2_budget_ledger ORDER BY rowid")
        ]


class Fault:
    def __init__(self, stage):
        self.stage = stage

    def __call__(self, stage, proposal_id):
        if stage == self.stage:
            raise RuntimeError(f"injected:{stage}")


def test_crash_after_claim_reconciles_to_failed_confirmed_without_replay(
    store, buyer, approver, executor
):
    crashing = Vn2Execution(store, fault_injector=Fault("after_claim"))
    decision = approved(store, crashing, buyer, approver)
    with pytest.raises(RuntimeError):
        crashing.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    with store.connect() as db:
        assert (
            db.execute("SELECT status FROM vn2_proposals WHERE id=?", (decision["id"],)).fetchone()[
                0
            ]
            == "executing"
        )
        assert (
            db.execute(
                "SELECT status FROM vn2_executions WHERE proposal=?", (decision["id"],)
            ).fetchone()[0]
            == "executing"
        )
    assert counts(store)["vn2_execution_effects"] == 0

    # Restart: recover marks executing as unknown, does not replay.
    restarted = Vn2Execution(store)
    restarted.recover_pending()
    assert restarted.get(executor, decision["id"])["status"] == "unknown"
    assert counts(store)["vn2_execution_effects"] == 0
    assert budget(store) == Decimal("1000.00") - Decimal(EXPECTED_COST)

    reconciled = restarted.reconcile(executor, decision["id"])
    assert reconciled["status"] == "failed_confirmed"
    assert reconciled["execution"]["status"] == "failed_confirmed"
    assert counts(store)["vn2_execution_effects"] == 0
    assert budget(store) == Decimal("1000.00")
    assert ledger(store) == ["reserve", "release"]
    # Reconciling again is read-only and never re-executes.
    again = restarted.reconcile(executor, decision["id"])
    assert again["status"] == "failed_confirmed"
    assert counts(store)["vn2_execution_effects"] == 0
    assert budget(store) == Decimal("1000.00")
    with pytest.raises(Problem) as exc:
        restarted.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    assert exc.value.status == 409
    assert exc.value.code == "execution_failed_confirmed"


def test_fault_before_effect_rolls_back_and_releases_budget(store, buyer, approver, executor):
    crashing = Vn2Execution(store, fault_injector=Fault("before_effect"))
    decision = approved(store, crashing, buyer, approver)
    with pytest.raises(Problem) as exc:
        crashing.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    assert exc.value.status == 503
    assert exc.value.code == "execution_state_unknown_reconcile_required"
    assert crashing.get(executor, decision["id"])["status"] == "unknown"
    assert counts(store)["vn2_execution_effects"] == 0

    recovered = Vn2Execution(store).reconcile(executor, decision["id"])
    assert recovered["status"] == "failed_confirmed"
    assert budget(store) == Decimal("1000.00")
    assert ledger(store) == ["reserve", "release"]
    assert counts(store)["vn2_execution_effects"] == 0


def test_crash_after_effect_reconciles_to_simulated_without_duplicate_effect(
    store, buyer, approver, executor
):
    crashing = Vn2Execution(store, fault_injector=Fault("after_effect"))
    decision = approved(store, crashing, buyer, approver)
    with pytest.raises(Problem) as exc:
        crashing.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    assert exc.value.status == 503
    assert crashing.get(executor, decision["id"])["status"] == "unknown"
    assert counts(store)["vn2_execution_effects"] == 1

    restarted = Vn2Execution(store)
    restarted.recover_pending()
    reconciled = restarted.reconcile(executor, decision["id"])
    assert reconciled["status"] == "simulated"
    assert reconciled["execution"]["status"] == "simulated"
    assert reconciled["execution"]["cost"] == EXPECTED_COST
    assert reconciled["execution"]["result"]["status"] == "simulated"
    assert counts(store)["vn2_execution_effects"] == 1
    assert ledger(store) == ["reserve", "charge"]
    assert budget(store) == Decimal("1000.00") - Decimal(EXPECTED_COST)

    # The already-executed result is returned read-only on retry; no replay.
    retried = restarted.execute(
        executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"])
    )
    assert retried["status"] == "simulated"
    assert retried["execution"]["result"] == reconciled["execution"]["result"]
    assert counts(store)["vn2_execution_effects"] == 1
    assert ledger(store) == ["reserve", "charge"]
    assert budget(store) == Decimal("1000.00") - Decimal(EXPECTED_COST)
    with store.connect() as db:
        actions = [
            row["action"]
            for row in db.execute("SELECT action FROM audit WHERE tenant='A' ORDER BY seq")
        ]
    assert "vn2.execution.reconciled_simulated" in actions
    assert "vn2.execution.failed_confirmed" not in actions


def test_execute_retry_on_unknown_does_not_replay(store, buyer, approver, executor):
    crashing = Vn2Execution(store, fault_injector=Fault("before_effect"))
    decision = approved(store, crashing, buyer, approver)
    with pytest.raises(Problem):
        crashing.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    # Retry via execute reconciles first and reports failed_confirmed; no new effect.
    healthy = Vn2Execution(store)
    with pytest.raises(Problem) as exc:
        healthy.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    assert exc.value.code == "execution_failed_confirmed"
    assert counts(store)["vn2_execution_effects"] == 0
    assert healthy.get(executor, decision["id"])["status"] == "failed_confirmed"
    assert budget(store) == Decimal("1000.00")


def test_expired_approval_releases_budget_and_blocks_execute(store, buyer, approver, executor):
    clock = [1000.0]
    service = Vn2Execution(store, clock=lambda: clock[0])
    decision = approved(store, service, buyer, approver)
    assert budget(store) == Decimal("1000.00") - Decimal(EXPECTED_COST)
    clock[0] += 4000.0
    with pytest.raises(Problem) as exc:
        service.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    assert exc.value.status == 409
    assert exc.value.code == "proposal_expired"
    assert service.get(executor, decision["id"])["status"] == "expired"
    assert budget(store) == Decimal("1000.00")
    assert ledger(store) == ["reserve", "release"]
    assert counts(store)["vn2_execution_effects"] == 0
    with pytest.raises(Problem) as exc:
        service.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    assert exc.value.status == 409


def test_state_changed_after_claim_never_charges_or_applies(store, buyer, approver, executor):
    def inject(stage, proposal_id):
        if stage == "after_claim":
            with store.connect(write=True) as db:
                db.execute("INSERT INTO vn2_state_versions VALUES('A',?,0)", ("derived-asof-41",))

    service = Vn2Execution(store, fault_injector=inject)
    decision = approved(store, service, buyer, approver)
    with pytest.raises(Problem) as error:
        service.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    assert error.value.code == "stale_state_version"
    assert service.get(executor, decision["id"])["status"] == "failed_confirmed"
    assert counts(store)["vn2_execution_effects"] == 0
    assert ledger(store) == ["reserve", "release"]
    assert budget(store) == Decimal("1000.00")


def test_reconciliation_before_effect_fences_old_claim(store, buyer, approver, executor):
    def inject(stage, proposal_id):
        if stage == "after_claim":
            result = Vn2Execution(store).reconcile(executor, proposal_id)
            assert result["status"] == "failed_confirmed"

    service = Vn2Execution(store, fault_injector=inject)
    decision = approved(store, service, buyer, approver)
    with pytest.raises(Problem) as error:
        service.execute(executor, decision["id"], Vn2ExecuteInput(digest=decision["digest"]))
    assert error.value.code == "execution_failed_confirmed"
    assert service.get(executor, decision["id"])["status"] == "failed_confirmed"
    assert counts(store)["vn2_execution_effects"] == 0
    assert ledger(store) == ["reserve", "release"]
    assert budget(store) == Decimal("1000.00")
