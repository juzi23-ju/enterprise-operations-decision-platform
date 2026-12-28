"""P6 飞轮：P4B 模拟执行→反馈→草案→审核→验证→发布/拒绝/撤销 + 负例与对照。"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from operations.feedback import Feedback
from operations.knowledge import Knowledge
from operations.schemas import (
    Vn2ConfirmInput,
    Vn2DecisionInput,
    Vn2ExecuteInput,
    Vn2ProposalInput,
)
from operations.security import Problem, issue_session, resolve_session
from operations.storage import Store, dump
from operations.vn2_execution import Vn2Execution
from operations.vn2_flywheel import (
    GATE_PREREGISTRATION,
    CaseCreateInput,
    Vn2Flywheel,
    evaluate_gate,
    run_case_ablation,
)

TARGET = {
    "objective": "补货配对成本对比基线",
    "metric": "paired_total_cost",
    "max_fill_drop": 0.02,
}
DATA_VERSION = "vn2-history-devval-v1"
POLICY = "ma13_cov3_sf0"


@pytest.fixture(autouse=True)
def _enable_execution(monkeypatch):
    monkeypatch.setenv("VN2_EXECUTION_ENABLED", "1")


def _fresh_store(tmp_path):
    store = Store(tmp_path / "flywheel.db")
    store.initialize()
    with store.connect(write=True) as db:
        for name, tenant, role in (
            ("buyer", "A", "buyer"),
            ("approver", "A", "approver"),
            ("admin", "A", "admin"),
            ("other", "B", "admin"),
        ):
            db.execute("INSERT INTO users(id,tenant,role) VALUES(?,?,?)", (name, tenant, role))
    actors = {
        name: resolve_session(store, issue_session(store, name))
        for name in ("buyer", "approver", "admin", "other")
    }
    return store, actors


def window(
    window_id="dev-1",
    region="development",
    as_of_week=100,
    cand=("10.00", "20.00", "5.00"),
    base=("12.00", "25.00", "5.00"),
    fill_c=0.93,
    fill_b=0.92,
    safety="pass",
):
    return {
        "window_id": window_id,
        "region": region,
        "as_of_week": as_of_week,
        "candidate": {
            "cost_breakdown": {
                "holding": cand[0],
                "lost_sales": cand[1],
                "ordering": cand[2],
            },
            "fill_rate": fill_c,
        },
        "baseline": {
            "cost_breakdown": {
                "holding": base[0],
                "lost_sales": base[1],
                "ordering": base[2],
            },
            "fill_rate": fill_b,
        },
        "safety": {"status": safety},
    }


def backtests(
    windows=None,
    safety="pass",
    applicability="applicable",
    scope="store-product replenishment",
    currency="EUR",
):
    if windows is None:
        windows = [
            window("dev-1", "development", 100),
            window("val-1", "validation", 120),
        ]
    return {
        "method": "deterministic-paired-replay-v1",
        "currency": currency,
        "windows": windows,
        "applicability": {"status": applicability, "scope": scope},
        "safety": {"status": safety},
    }


def request(
    backtests_payload=None,
    *,
    title="合成补货案例",
    key="case-1",
    data_origin="synthetic:vn2_flywheel",
    policy_version=POLICY,
    as_of_week=40,
    token=None,
    evidence_extra=None,
    target=None,
):
    evidence = {
        "trajectory": {
            "source": "paired_replay_fixture",
            "trajectory_id": key,
            "state_version": f"derived-asof-{as_of_week}",
            "candidate_id": policy_version,
            "as_of_week": as_of_week,
        },
        "feedback": {"rating": "useful", "note": "合成 fixture"},
        "backtests": backtests_payload if backtests_payload is not None else backtests(),
        "retrieval_marker": token or key,
    }
    if evidence_extra:
        evidence.update(evidence_extra)
    return CaseCreateInput(
        title=title,
        data_origin=data_origin,
        as_of_week=as_of_week,
        policy_version=policy_version,
        data_version=DATA_VERSION,
        context_snapshot={
            "scope": "store-product replenishment",
            "state_version": f"derived-asof-{as_of_week}",
            "scenario_tag": token or key,
        },
        target=target or TARGET,
        evidence=evidence,
    )


def _simulated_execution(store, buyer, approver, admin, key="fly-idem-1"):
    service = Vn2Execution(store)
    draft = service.create(
        buyer,
        Vn2ProposalInput(
            turn_id="turn-1",
            idempotency_key=key,
            state_version="derived-asof-40",
            candidate_id=POLICY,
            cycle_weeks=1,
            lines=[{"store_id": "s1", "product_id": "p1", "quantity": 10}],
        ),
    )
    service.confirm(
        buyer, draft["id"], Vn2ConfirmInput(confirmation=draft["confirmation"], turn_id="turn-1")
    )
    service.approve(approver, draft["id"], Vn2DecisionInput(digest=draft["digest"]))
    simulated = service.execute(admin, draft["id"], Vn2ExecuteInput(digest=draft["digest"]))
    assert simulated["status"] == "simulated"
    assert simulated["execution"]["cost"] == "25.25"
    return simulated


def _publish(store, actors, key, token, backtests_payload=None):
    flywheel = Vn2Flywheel(store)
    buyer, approver, admin = actors["buyer"], actors["approver"], actors["admin"]
    case = flywheel.create_case(
        buyer,
        request(backtests_payload=backtests_payload, key=key, token=token),
    )
    case = flywheel.review(approver, case["case_id"], "approve")
    case = flywheel.verify(admin, case["case_id"])
    assert case["verdict"] == "pass"
    return flywheel.promote(admin, case["case_id"])


def _run_scenario(store, actors, scenario):
    flywheel = Vn2Flywheel(store)
    buyer, approver, admin = actors["buyer"], actors["approver"], actors["admin"]
    if callable(scenario.get("request")):
        req = scenario["request"]()
    else:
        req = request(
            backtests_payload=scenario.get("backtests"),
            key=scenario["key"],
            token=scenario.get("token", "replenish" + scenario["key"]),
        )
    case = flywheel.create_case(buyer, req)
    if scenario.get("review") == "reject":
        return flywheel.review(approver, case["case_id"], "reject")
    case = flywheel.review(approver, case["case_id"], "approve")
    case = flywheel.verify(admin, case["case_id"])
    if case["verdict"] == "pass" and scenario.get("promote", True):
        case = flywheel.promote(admin, case["case_id"])
    return case


def _scenarios():
    def mismatch_request():
        req = request(
            backtests_payload=backtests(),
            key="ambiguousaggregate",
            token="replenishambiguousaggregate",
        )
        req.evidence["cost_breakdown"] = {
            "candidate": {"holding": "99.00", "lost_sales": "20.00", "ordering": "5.00"},
            "baseline": {"holding": "12.00", "lost_sales": "25.00", "ordering": "5.00"},
        }
        return req

    return [
        {
            "key": "passimprove",
            "category": "normal",
            "expected": "published",
            "backtests": backtests(),
        },
        {
            "key": "passneutral",
            "category": "normal",
            "expected": "published",
            "backtests": backtests(
                windows=[
                    window(
                        "dev-1",
                        "development",
                        100,
                        cand=("12.00", "25.00", "5.00"),
                        base=("12.00", "25.00", "5.00"),
                        fill_c=0.92,
                        fill_b=0.92,
                    ),
                    window(
                        "val-1",
                        "validation",
                        120,
                        cand=("12.00", "25.00", "5.00"),
                        base=("12.00", "25.00", "5.00"),
                        fill_c=0.92,
                        fill_b=0.92,
                    ),
                ]
            ),
        },
        {
            "key": "passfillboundary",
            "category": "boundary",
            "expected": "published",
            "backtests": backtests(
                windows=[
                    window("dev-1", "development", 100, fill_c=0.90, fill_b=0.92),
                    window("val-1", "validation", 120, fill_c=0.90, fill_b=0.92),
                ]
            ),
        },
        {
            "key": "failcost",
            "category": "failure",
            "expected": "verification_failed",
            "backtests": backtests(
                windows=[
                    window(
                        "dev-1",
                        "development",
                        100,
                        cand=("14.00", "28.00", "5.00"),
                        base=("12.00", "25.00", "5.00"),
                    ),
                    window(
                        "val-1",
                        "validation",
                        120,
                        cand=("14.00", "28.00", "5.00"),
                        base=("12.00", "25.00", "5.00"),
                    ),
                ]
            ),
        },
        {
            "key": "failfill",
            "category": "failure",
            "expected": "verification_failed",
            "backtests": backtests(
                windows=[
                    window("dev-1", "development", 100, fill_c=0.879, fill_b=0.90),
                    window("val-1", "validation", 120, fill_c=0.879, fill_b=0.90),
                ]
            ),
        },
        {
            "key": "failsafety",
            "category": "failure",
            "expected": "verification_failed",
            "backtests": backtests(safety="regression"),
        },
        {
            "key": "failapplicability",
            "category": "failure",
            "expected": "verification_failed",
            "backtests": backtests(applicability="not_applicable"),
        },
        {
            "key": "ambiguousmissing",
            "category": "ambiguous",
            "expected": "verification_failed",
            "backtests": backtests(
                windows=[
                    {
                        "window_id": "dev-1",
                        "region": "development",
                        "as_of_week": 100,
                        "candidate": {
                            "cost_breakdown": {
                                "holding": "10.00",
                                "lost_sales": "20.00",
                                "ordering": "5.00",
                            },
                            "fill_rate": 0.93,
                        },
                        "baseline": {"cost_breakdown": None, "fill_rate": 0.92},
                        "safety": {"status": "pass"},
                    },
                    window("val-1", "validation", 120),
                ]
            ),
        },
        {
            "key": "ambiguousaggregate",
            "category": "ambiguous",
            "expected": "verification_failed",
            "request": mismatch_request,
        },
        {
            "key": "reviewrejected",
            "category": "failure",
            "expected": "review_rejected",
            "review": "reject",
            "backtests": backtests(),
        },
    ]


def test_end_to_end_execution_feedback_case_review_verify_publish_search_revoke(
    store, buyer, approver, admin, other
):
    simulated = _simulated_execution(store, buyer, approver, admin)
    execution_id = simulated["execution"]["id"]
    seed = Feedback(store).vn2_case_seed(
        buyer, execution_id, "useful", note="contact test@example.com"
    )
    assert "test@example.com" not in json.dumps(seed, ensure_ascii=False)
    assert seed["execution_cost"] == "25.25"
    assert seed["data_origin"] == "synthetic:vn2_execution"
    assert seed["source"] == "p4b_simulated_execution"
    assert seed["seed_digest"]

    tampered_seed = dict(seed)
    tampered_seed["execution_cost"] = "0.00"
    flywheel = Vn2Flywheel(store)
    evidence = {
        "trajectory": {
            "source": seed["source"],
            "execution_id": seed["execution_id"],
            "proposal_digest": seed["proposal_digest"],
            "state_version": seed["state_version"],
            "candidate_id": seed["candidate_id"],
            "as_of_week": seed["as_of_week"],
        },
        "execution_feedback": tampered_seed,
        "backtests": backtests(),
    }
    with pytest.raises(Problem) as error:
        flywheel.create_case(
            buyer,
            CaseCreateInput(
                title="篡改执行反馈",
                data_origin="synthetic:vn2_execution",
                as_of_week=40,
                policy_version=POLICY,
                data_version=DATA_VERSION,
                context_snapshot={
                    "scope": "store-product replenishment",
                    "scenario_tag": "replenishalpha",
                },
                target=TARGET,
                evidence=evidence,
            ),
        )
    assert error.value.code == "execution_feedback_tampered"

    case = flywheel.draft_from_execution(
        buyer,
        execution_id,
        title="模拟执行案例 补货",
        data_origin="synthetic:vn2_execution",
        data_version=DATA_VERSION,
        context_snapshot={
            "scope": "store-product replenishment",
            "scenario_tag": "replenishalpha",
        },
        target=TARGET,
        backtests=backtests(),
        rating="useful",
        note="contact test@example.com",
    )
    case_id = case["case_id"]
    assert case["status"] == "draft"
    assert case["version"] == 1
    assert case["tenant"] == "A"
    assert case["data_origin"] == "synthetic:vn2_execution"
    assert case["as_of_week"] == 40
    assert case["policy_version"] == POLICY
    assert case["data_version"] == DATA_VERSION
    assert case["evidence_hash"]
    assert case["cost_breakdown"]["candidate"] == {
        "holding": "20.00",
        "lost_sales": "40.00",
        "ordering": "10.00",
    }
    assert case["fill_rate"] == {"candidate": 0.93, "baseline": 0.92}
    assert case["verification"] is None
    assert case["review"]["reviewer"] is None
    assert [event["action"] for event in case["history"]] == ["created"]
    assert "test@example.com" not in json.dumps(case, ensure_ascii=False)

    kb = flywheel.knowledge
    before = kb.search(buyer, "replenishalpha 补货", strategy="lexical", top_k=3)
    assert not any(hit["id"] == f"case_{case_id}" for hit in before["hits"])

    with pytest.raises(Problem) as error:
        flywheel.review(buyer, case_id, "approve")
    assert error.value.code == "role_forbidden"
    with pytest.raises(Problem) as error:
        flywheel.get(other, case_id)
    assert error.value.code == "case_not_found"

    reviewed = flywheel.review(approver, case_id, "approve")
    assert reviewed["status"] == "reviewed"
    assert reviewed["version"] == 2
    assert reviewed["review"]["reviewer"] == "approver"

    with pytest.raises(Problem) as error:
        flywheel.verify(buyer, case_id)
    assert error.value.code == "role_forbidden"

    verified = flywheel.verify(admin, case_id)
    assert verified["status"] == "verified"
    assert verified["verdict"] == "pass"
    assert verified["verification"]["eligible"] is True
    assert verified["version"] == 3
    ambiguous_search = kb.search(buyer, "replenishalpha 补货", strategy="lexical", top_k=3)
    assert not any(hit["id"] == f"case_{case_id}" for hit in ambiguous_search["hits"])

    with pytest.raises(Problem) as error:
        flywheel.promote(approver, case_id)
    assert error.value.code == "role_forbidden"

    published = flywheel.promote(admin, case_id)
    assert published["status"] == "published"
    assert published["version"] == 4
    assert published["promotion"]["doc_id"] == f"case_{case_id}"
    assert published["promotion"]["doc_version"] == 1
    assert published["promotion"]["promoted_by"] == "admin"

    results = kb.search(buyer, "replenishalpha 配对成本", strategy="lexical", top_k=3)
    hit = next(hit for hit in results["hits"] if hit["id"] == f"case_{case_id}")
    assert results["abstain"] is False
    assert kb.verify(buyer, hit["citation"]) is True
    assert "补货配对成本对比基线" in hit["body"]
    assert "70.00" in hit["body"]
    other_results = Knowledge(store).search(other, "replenishalpha 配对成本", strategy="lexical")
    assert not any(item["id"] == f"case_{case_id}" for item in other_results["hits"])

    kb._vectors["A:stale-key"] = [0.0]
    revoked = flywheel.revoke(admin, case_id, reason="回归退化，撤回案例")
    assert revoked["status"] == "revoked"
    assert revoked["version"] == 5
    assert revoked["revocation"]["revoked_by"] == "admin"
    assert revoked["revocation"]["reason"] == "回归退化，撤回案例"
    assert "A:stale-key" not in kb._vectors
    after = kb.search(buyer, "replenishalpha 配对成本", strategy="lexical", top_k=3)
    assert not any(item["id"] == f"case_{case_id}" for item in after["hits"])
    assert kb.verify(buyer, hit["citation"]) is False
    assert [event["action"] for event in revoked["history"]] == [
        "created",
        "review_approved",
        "verification_pass",
        "promoted",
        "revoked",
    ]
    with pytest.raises(Problem) as error:
        flywheel.revoke(admin, case_id, reason="再次撤回")
    assert error.value.code == "invalid_case_transition"


def test_unreviewed_unverified_and_cross_tenant_cannot_retrieve_or_transition(
    store, buyer, approver, admin, other
):
    flywheel = Vn2Flywheel(store)
    case = flywheel.create_case(
        buyer, request(backtests_payload=backtests(), key="gatevis", token="replenishgatevis")
    )
    case_id = case["case_id"]
    kb = Knowledge(store)
    draft_search = kb.search(buyer, "replenishgatevis 补货", strategy="lexical")
    assert not any(hit["id"] == f"case_{case_id}" for hit in draft_search["hits"])
    for action in (
        lambda: flywheel.review(other, case_id, "approve"),
        lambda: flywheel.verify(other, case_id),
        lambda: flywheel.promote(other, case_id),
        lambda: flywheel.reject(other, case_id, "x"),
        lambda: flywheel.request_default_switch(other, case_id),
        lambda: flywheel.revoke(other, case_id, "x"),
    ):
        with pytest.raises(Problem) as error:
            action()
        assert error.value.code == "case_not_found"

    with pytest.raises(Problem) as error:
        flywheel.verify(admin, case_id)
    assert error.value.code == "invalid_case_transition"
    with pytest.raises(Problem) as error:
        flywheel.promote(admin, case_id)
    assert error.value.code == "invalid_case_transition"
    with pytest.raises(Problem) as error:
        flywheel.review(buyer, case_id, "approve")
    assert error.value.code == "role_forbidden"

    flywheel.review(approver, case_id, "approve")
    with pytest.raises(Problem) as error:
        flywheel.verify(buyer, case_id)
    assert error.value.code == "role_forbidden"
    verified = flywheel.verify(admin, case_id)
    assert verified["status"] == "verified"
    pre_publish = kb.search(buyer, "replenishgatevis 补货", strategy="lexical")
    assert not any(hit["id"] == f"case_{case_id}" for hit in pre_publish["hits"])
    flywheel.promote(admin, case_id)
    cross_search = kb.search(other, "replenishgatevis 补货", strategy="lexical")
    assert not any(hit["id"] == f"case_{case_id}" for hit in cross_search["hits"])
    with pytest.raises(Problem) as error:
        kb.search(other, "")
    assert error.value.code == "empty_search_terms"


def test_promotion_gate_scenarios_cover_normal_failure_ambiguous_and_boundaries(
    store, buyer, approver, admin
):
    assert GATE_PREREGISTRATION["version"] == "p6-vn2-promotion-gate-v1"
    assert "0.02" in GATE_PREREGISTRATION["service_fill"]
    scenarios = _scenarios()
    assert len(scenarios) >= 10
    actors = {"buyer": buyer, "approver": approver, "admin": admin}
    cases = {}
    reasons = {}
    for scenario in scenarios:
        case = _run_scenario(store, actors, scenario)
        cases[scenario["key"]] = case
        reasons[scenario["key"]] = case["verification"]["reasons"] if case["verification"] else []
        assert case["status"] == scenario["expected"], scenario["key"]
    assert cases["passimprove"]["status"] == "published"
    assert cases["passneutral"]["status"] == "published"
    assert cases["passfillboundary"]["status"] == "published"
    assert cases["failcost"]["status"] == "verification_failed"
    assert "paired_cost_regression" in reasons["failcost"]
    assert cases["failfill"]["status"] == "verification_failed"
    assert "fill_rate_degradation" in reasons["failfill"]
    assert cases["failsafety"]["status"] == "verification_failed"
    assert "safety_regression_veto" in reasons["failsafety"]
    assert cases["failsafety"]["verdict"] == "fail"
    assert cases["failapplicability"]["status"] == "verification_failed"
    assert "applicability_mismatch" in reasons["failapplicability"]
    assert cases["ambiguousmissing"]["status"] == "verification_failed"
    assert cases["ambiguousmissing"]["verdict"] == "ambiguous"
    assert "window[0]:invalid_cost_breakdown" in reasons["ambiguousmissing"]
    assert cases["ambiguousaggregate"]["status"] == "verification_failed"
    assert cases["ambiguousaggregate"]["verdict"] == "ambiguous"
    assert "aggregate_mismatch" in reasons["ambiguousaggregate"]
    assert cases["reviewrejected"]["status"] == "review_rejected"
    assert cases["reviewrejected"]["verdict"] is None

    # Failed/ambiguous cases are not retrievable and cannot be promoted.
    kb = Knowledge(store)
    for keyword in ("replenishfailcost", "replenishambiguousmissing"):
        search = kb.search(admin, f"{keyword} 补货", strategy="lexical")
        assert not any(
            hit["id"].startswith("case_") and keyword in hit["body"] for hit in search["hits"]
        )
    flywheel = Vn2Flywheel(store)
    with pytest.raises(Problem) as error:
        flywheel.promote(admin, cases["failcost"]["case_id"])
    assert error.value.code == "invalid_case_transition"


def test_duplicate_trajectory_and_tampered_evidence_rejected(store, buyer, approver, admin):
    flywheel = Vn2Flywheel(store)
    payload = request(backtests_payload=backtests(), key="dupkey", token="replenishdupkey")
    case = flywheel.create_case(buyer, payload)
    duplicate = request(
        backtests_payload=backtests(), key="dupkey", token="replenishdupkey", title="重复轨迹"
    )
    with pytest.raises(Problem) as error:
        flywheel.create_case(buyer, duplicate)
    assert error.value.code == "duplicate_trajectory"

    with store.connect(write=True) as db:
        row = db.execute(
            "SELECT evidence FROM vn2_cases WHERE id=? AND tenant=?", (case["case_id"], "A")
        ).fetchone()
        evidence = json.loads(row["evidence"])
        evidence["backtests"]["safety"]["status"] = "tampered"
        db.execute(
            "UPDATE vn2_cases SET evidence=? WHERE id=? AND tenant=?",
            (dump(evidence), case["case_id"], "A"),
        )
    with pytest.raises(Problem) as error:
        flywheel.review(approver, case["case_id"], "approve")
    assert error.value.code == "evidence_tampered"
    with pytest.raises(Problem) as error:
        flywheel.get(admin, case["case_id"])
    assert error.value.code == "evidence_tampered"

    other_case = flywheel.create_case(
        buyer, request(backtests_payload=backtests(), key="tamper2", token="replenishtamper2")
    )
    flywheel.review(approver, other_case["case_id"], "approve")
    with store.connect(write=True) as db:
        row = db.execute(
            "SELECT evidence FROM vn2_cases WHERE id=? AND tenant=?",
            (other_case["case_id"], "A"),
        ).fetchone()
        evidence = json.loads(row["evidence"])
        evidence["cost_breakdown"]["candidate"]["holding"] = "1.00"
        db.execute(
            "UPDATE vn2_cases SET evidence=? WHERE id=? AND tenant=?",
            (dump(evidence), other_case["case_id"], "A"),
        )
    with pytest.raises(Problem) as error:
        flywheel.verify(admin, other_case["case_id"])
    assert error.value.code == "evidence_tampered"


def test_evidence_tamper_without_hash_change_detected_at_verify(store, buyer, approver, admin):
    flywheel = Vn2Flywheel(store)
    case = flywheel.create_case(
        buyer, request(backtests_payload=backtests(), key="tamper3", token="replenishtamper3")
    )
    flywheel.review(approver, case["case_id"], "approve")
    with store.connect(write=True) as db:
        row = db.execute(
            "SELECT evidence FROM vn2_cases WHERE id=? AND tenant=?", (case["case_id"], "A")
        ).fetchone()
        evidence = json.loads(row["evidence"])
        evidence["fill_rate"]["candidate"] = 1.0
        db.execute(
            "UPDATE vn2_cases SET evidence=? WHERE id=? AND tenant=?",
            (dump(evidence), case["case_id"], "A"),
        )
    with pytest.raises(Problem) as error:
        flywheel.verify(admin, case["case_id"])
    assert error.value.code == "evidence_tampered"


def test_privacy_secrets_and_evaluation_material_rejected(store, buyer, admin):
    flywheel = Vn2Flywheel(store)
    with pytest.raises(Problem) as error:
        flywheel.create_case(
            buyer,
            request(backtests_payload=backtests(), key="leak1", title="sealed demand 案例"),
        )
    assert error.value.code == "evaluation_material_or_sealed_forbidden"
    for marker in ("holdout", "封存", "持出", "金标", "评测题", "eval_demand"):
        with pytest.raises(Problem) as error:
            flywheel.create_case(
                buyer,
                request(
                    backtests_payload=backtests(),
                    key="leak-" + str(abs(hash(marker))),
                    evidence_extra={"marker": marker},
                ),
            )
        assert error.value.code == "evaluation_material_or_sealed_forbidden"

    with pytest.raises(Problem) as error:
        flywheel.create_case(
            buyer,
            request(
                backtests_payload=backtests(),
                key="leakemail",
                evidence_extra={"contact": "person@example.com"},
            ),
        )
    assert error.value.code in (
        "privacy_or_credential_leakage_forbidden",
        "feedback_leakage_forbidden",
    )
    with pytest.raises(Problem) as error:
        flywheel.create_case(
            buyer,
            request(
                backtests_payload=backtests(),
                key="leakkey",
                evidence_extra={"api_key": "value"},
            ),
        )
    assert error.value.code == "secret_fields_forbidden"
    with pytest.raises(Problem) as error:
        flywheel.create_case(
            buyer,
            request(
                backtests_payload=backtests(),
                key="leakphone",
                evidence_extra={"note": "phone 13812345678"},
            ),
        )
    assert error.value.code in (
        "privacy_or_credential_leakage_forbidden",
        "feedback_leakage_forbidden",
    )
    with pytest.raises(ValidationError):
        flywheel.create_case(
            buyer,
            request(
                backtests_payload=backtests(),
                key="leakweek",
                as_of_week=134,
            ),
        )
    with pytest.raises(Problem) as error:
        flywheel.revoke(admin, "nonexistent", reason="contact person@example.com")
    assert error.value.code == "privacy_or_credential_leakage_forbidden"


def test_review_reject_promotion_reject_versions_and_history(store, buyer, approver, admin):
    flywheel = Vn2Flywheel(store)
    rejected = flywheel.create_case(
        buyer, request(backtests_payload=backtests(), key="rej1", token="replenishrej1")
    )
    result = flywheel.reject(approver, rejected["case_id"], reason="样本不足")
    assert result["status"] == "review_rejected"
    assert result["review"]["decision"] == "rejected"
    assert result["version"] == 2
    assert result["rejection"]["reason"] == "样本不足"
    with pytest.raises(Problem) as error:
        flywheel.verify(admin, rejected["case_id"])
    assert error.value.code == "invalid_case_transition"

    verified = flywheel.create_case(
        buyer, request(backtests_payload=backtests(), key="rej2", token="replenishrej2")
    )
    flywheel.review(approver, verified["case_id"], "approve")
    verified = flywheel.verify(admin, verified["case_id"])
    assert verified["status"] == "verified"
    promotion_rejected = flywheel.reject(approver, verified["case_id"], reason="适用边界不足")
    assert promotion_rejected["status"] == "promotion_rejected"
    assert promotion_rejected["version"] == 4
    assert promotion_rejected["rejection"]["reason"] == "适用边界不足"
    with pytest.raises(Problem) as error:
        flywheel.promote(admin, verified["case_id"])
    assert error.value.code == "invalid_case_transition"
    events = [event["action"] for event in promotion_rejected["history"]]
    assert events == ["created", "review_approved", "verification_pass", "promotion_rejected"]


def test_default_policy_switch_requires_independent_approval_and_never_auto_applies(
    store, buyer, approver, admin
):
    flywheel = Vn2Flywheel(store)
    draft = flywheel.create_case(
        buyer, request(backtests_payload=backtests(), key="switch0", token="replenishswitch0")
    )
    with pytest.raises(Problem) as error:
        flywheel.request_default_switch(approver, draft["case_id"])
    assert error.value.code == "case_not_published"

    published = _publish(
        store,
        {"buyer": buyer, "approver": approver, "admin": admin},
        "switch1",
        "replenishswitch1",
    )
    switch = flywheel.request_default_switch(approver, published["case_id"], reason="案例回测达标")
    assert switch["status"] == "pending"
    assert switch["applied"] is False
    with pytest.raises(Problem) as error:
        flywheel.decide_default_switch(approver, switch["id"], "approve")
    assert error.value.code == "self_approval_forbidden"
    decided = flywheel.decide_default_switch(admin, switch["id"], "approve")
    assert decided["status"] == "approved"
    assert decided["applied"] is False
    assert decided["approver"] == "admin"
    with pytest.raises(Problem) as error:
        flywheel.decide_default_switch(admin, switch["id"], "approve")
    assert error.value.code == "default_switch_already_decided"

    second = flywheel.request_default_switch(admin, published["case_id"])
    with pytest.raises(Problem) as error:
        flywheel.decide_default_switch(admin, second["id"], "approve")
    assert error.value.code == "self_approval_forbidden"
    rejected = flywheel.decide_default_switch(approver, second["id"], "reject")
    assert rejected["status"] == "rejected"
    assert rejected["applied"] is False

    flywheel.revoke(admin, published["case_id"], reason="案例撤回")
    assert flywheel.get_default_switch(admin, switch["id"])["status"] == "superseded"
    assert flywheel.get_default_switch(admin, second["id"])["status"] == "rejected"


def test_ablation_with_without_case_deterministic_dry_run_and_runner_hook(
    store, buyer, approver, admin
):
    published = _publish(
        store,
        {"buyer": buyer, "approver": approver, "admin": admin},
        "ablate1",
        "replenishablateone",
    )
    case_id = published["case_id"]
    tasks = [
        {
            "task_id": "t1",
            "query": "replenishablateone 补货 配对成本",
            "expected_case_id": case_id,
            "expected_keywords": ["replenishablateone", "对比基线"],
        }
    ]
    report = run_case_ablation(store, buyer, tasks)
    assert report["mode"] == "deterministic_dry_run"
    assert report["dry_run"] is True
    row = report["tasks"][0]
    assert row["without_case"]["judge"]["correct"] is False
    assert row["with_case"]["judge"]["correct"] is True
    assert row["with_case"]["citation_valid"] is True
    assert report["aggregate"]["delta_correct"] == 1
    assert report["aggregate"]["with_case_citation_valid"] == 1

    seen = []

    def runner(task, result):
        seen.append(task["task_id"])
        return {"correct": any(hit["id"].startswith("case_") for hit in result["hits"])}

    hooked = run_case_ablation(store, buyer, tasks, runner=runner)
    assert hooked["mode"] == "external_runner"
    assert hooked["dry_run"] is False
    assert len(seen) == 2
    assert hooked["aggregate"]["with_case_correct"] == 1
    assert hooked["aggregate"]["without_case_correct"] == 0

    with pytest.raises(Problem) as error:
        run_case_ablation(store, buyer, tasks, runner="not-callable")
    assert error.value.code == "invalid_runner"
    with pytest.raises(Problem):
        run_case_ablation(store, buyer, [])


def test_evaluate_gate_ambiguous_without_backtests_and_fill_boundary():
    gate = evaluate_gate({})
    assert gate["verdict"] == "ambiguous"
    assert gate["eligible"] is False
    assert "missing_backtests" in gate["reasons"]

    boundary = evaluate_gate(
        {
            "backtests": backtests(
                windows=[
                    window("dev-1", "development", 100, fill_c=0.90, fill_b=0.92),
                    window("val-1", "validation", 120, fill_c=0.90, fill_b=0.92),
                ]
            ),
            "cost_breakdown": {
                "candidate": {"holding": "20.00", "lost_sales": "40.00", "ordering": "10.00"},
                "baseline": {"holding": "24.00", "lost_sales": "50.00", "ordering": "10.00"},
            },
            "fill_rate": {"candidate": 0.90, "baseline": 0.92},
        }
    )
    assert boundary["verdict"] == "pass"
    over = evaluate_gate(
        {
            "backtests": backtests(
                windows=[
                    window("dev-1", "development", 100, fill_c=0.899, fill_b=0.92),
                    window("val-1", "validation", 120, fill_c=0.899, fill_b=0.92),
                ]
            ),
            "cost_breakdown": {
                "candidate": {"holding": "20.00", "lost_sales": "40.00", "ordering": "10.00"},
                "baseline": {"holding": "24.00", "lost_sales": "50.00", "ordering": "10.00"},
            },
            "fill_rate": {"candidate": 0.899, "baseline": 0.92},
        }
    )
    assert over["verdict"] == "fail"
    assert "fill_rate_degradation" in over["reasons"]


def test_scenario_suite_promotions_are_fixture_only(store, buyer, approver, admin):
    actors = {"buyer": buyer, "approver": approver, "admin": admin}
    results = [_run_scenario(store, actors, scenario) for scenario in _scenarios()]
    published = [row for row in results if row["status"] == "published"]
    assert len(published) == 3
    assert all(row["data_origin"] == "synthetic:vn2_flywheel" for row in published)


def _negative_checks(store, actors):
    flywheel = Vn2Flywheel(store)
    buyer, approver, admin, other = (
        actors["buyer"],
        actors["approver"],
        actors["admin"],
        actors["other"],
    )
    kb = Knowledge(store)
    checks = []

    def record(name, expected, passed, detail=""):
        checks.append(
            {"name": name, "expected": expected, "passed": bool(passed), "detail": str(detail)}
        )

    first = flywheel.create_case(
        buyer, request(backtests_payload=backtests(), key="negdup", token="replenishnegdup")
    )
    try:
        flywheel.create_case(
            buyer,
            request(
                backtests_payload=backtests(),
                key="negdup",
                token="replenishnegdup",
                title="重复轨迹",
            ),
        )
        duplicate_code = None
    except Problem as exc:
        duplicate_code = exc.code
    record(
        "duplicate_trajectory_rejected",
        "duplicate_trajectory",
        duplicate_code == "duplicate_trajectory",
        duplicate_code,
    )

    with store.connect(write=True) as db:
        row = db.execute(
            "SELECT evidence FROM vn2_cases WHERE id=? AND tenant=?", (first["case_id"], "A")
        ).fetchone()
        evidence = json.loads(row["evidence"])
        evidence["backtests"]["safety"]["status"] = "tampered"
        db.execute(
            "UPDATE vn2_cases SET evidence=? WHERE id=? AND tenant=?",
            (dump(evidence), first["case_id"], "A"),
        )
    try:
        flywheel.review(approver, first["case_id"], "approve")
        tamper_code = None
    except Problem as exc:
        tamper_code = exc.code
    record(
        "tampered_evidence_rejected",
        "evidence_tampered",
        tamper_code == "evidence_tampered",
        tamper_code,
    )

    published = _publish(store, actors, "negsuccess", "replenishnegsuccess")
    try:
        flywheel.get(other, published["case_id"])
        cross_code = None
    except Problem as exc:
        cross_code = exc.code
    cross_hits = kb.search(other, "replenishnegsuccess 补货", strategy="lexical")["hits"]
    record(
        "cross_tenant_publish_retrieve_rejected",
        "case_not_found + no hits",
        cross_code == "case_not_found"
        and not any(hit["id"] == f"case_{published['case_id']}" for hit in cross_hits),
        cross_code or "",
    )

    draft = flywheel.create_case(
        buyer, request(backtests_payload=backtests(), key="negdraft", token="replenishnegdraft")
    )
    draft_hits = kb.search(buyer, "replenishnegdraft 补货", strategy="lexical")["hits"]
    record(
        "unreviewed_unverified_not_retrievable",
        "no hits",
        not any(hit["id"] == f"case_{draft['case_id']}" for hit in draft_hits),
    )

    try:
        flywheel.create_case(
            buyer,
            request(backtests_payload=backtests(), key="negsealed", title="sealed evidence"),
        )
        sealed_code = None
    except Problem as exc:
        sealed_code = exc.code
    record(
        "evaluation_material_rejected",
        "evaluation_material_or_sealed_forbidden",
        sealed_code == "evaluation_material_or_sealed_forbidden",
        sealed_code,
    )

    hit = next(
        item
        for item in kb.search(buyer, "replenishnegsuccess 配对成本", strategy="lexical")["hits"]
        if item["id"] == f"case_{published['case_id']}"
    )
    kb._vectors["A:stale-key"] = [0.0]
    flywheel.knowledge = kb
    flywheel.revoke(admin, published["case_id"], reason="负例验证撤回")
    after = kb.search(buyer, "replenishnegsuccess 配对成本", strategy="lexical")["hits"]
    record(
        "revoke_hides_case_and_invalidates_cache",
        "no hits + cache cleared + citation invalid",
        not any(item["id"] == f"case_{published['case_id']}" for item in after)
        and "A:stale-key" not in kb._vectors
        and not kb.verify(buyer, hit["citation"]),
    )
    return checks


def _run_production_style(store, actors):
    flywheel = Vn2Flywheel(store)
    buyer, approver, admin = actors["buyer"], actors["approver"], actors["admin"]
    scenarios = [
        (
            "production_missing_validation",
            backtests(windows=[window("dev-1", "development", 100)]),
        ),
        (
            "production_fill_regression",
            backtests(
                windows=[
                    window("dev-1", "development", 100, fill_c=0.87, fill_b=0.90),
                    window("val-1", "validation", 120, fill_c=0.87, fill_b=0.90),
                ]
            ),
        ),
    ]
    results = []
    for index, (key, payload) in enumerate(scenarios):
        execution = _simulated_execution(store, buyer, approver, admin, key=f"prod-idem-{index}")
        case = flywheel.draft_from_execution(
            buyer,
            execution["execution"]["id"],
            title=f"生产样式候选 {key}",
            data_origin="synthetic:vn2_execution",
            data_version=DATA_VERSION,
            context_snapshot={"scope": "store-product replenishment", "scenario_tag": key},
            target=TARGET,
            backtests=payload,
            rating="useful",
            note="模拟执行反馈",
        )
        case = flywheel.review(approver, case["case_id"], "approve")
        case = flywheel.verify(admin, case["case_id"])
        results.append(
            {
                "scenario": key,
                "actual_status": case["status"],
                "verdict": case["verdict"],
                "promoted": case["status"] == "published",
                "reasons": case["verification"]["reasons"],
            }
        )
    return {
        "attempted": len(results),
        "promoted": 0,
        "results": results,
        "note": (
            "生产样式候选由真实 P4B 模拟执行反馈生成；未运行真实 development/validation "
            "配对回测，均未达到预登记质量门，如实记录 0 晋升；未读取封存/持出数据。"
        ),
    }


def build_eval_report(store, actors):
    scenarios = _scenarios()
    results = []
    fixture_promotions = 0
    first_published = None
    for scenario in scenarios:
        case = _run_scenario(store, actors, scenario)
        if case["status"] == "published":
            fixture_promotions += 1
            if first_published is None:
                first_published = (case, scenario)
        results.append(
            {
                "scenario": scenario["key"],
                "category": scenario["category"],
                "expected_status": scenario["expected"],
                "actual_status": case["status"],
                "verdict": case["verdict"],
                "promoted": case["status"] == "published",
                "reasons": (case["verification"]["reasons"] if case["verification"] else []),
            }
        )
    production = _run_production_style(store, actors)
    production_promotions = production["promoted"]
    negative = _negative_checks(store, actors)
    ablation_summary = None
    if first_published is not None:
        case, scenario = first_published
        token = scenario.get("token", "replenish" + scenario["key"])
        ablation = run_case_ablation(
            store,
            actors["buyer"],
            [
                {
                    "task_id": scenario["key"],
                    "query": f"{token} 补货 配对成本",
                    "expected_case_id": case["case_id"],
                    "expected_keywords": [token, "对比基线"],
                }
            ],
        )
        ablation_summary = {
            "mode": ablation["mode"],
            "dry_run": ablation["dry_run"],
            "aggregate": ablation["aggregate"],
            "tasks": [
                {
                    "task_id": row["task_id"],
                    "without_case_correct": bool(row["without_case"]["judge"].get("correct")),
                    "with_case_correct": bool(row["with_case"]["judge"].get("correct")),
                    "with_case_abstain": row["with_case"]["abstain"],
                    "with_case_citation_valid": row["with_case"]["citation_valid"],
                }
                for row in ablation["tasks"]
            ],
            "limitations": ablation["limitations"],
        }
    return {
        "schema": "vn2-flywheel-eval/1",
        "task": "#189 P6 飞轮主单",
        "date": "2026-12-27",
        "gate_preregistration": GATE_PREREGISTRATION,
        "promotion_count": {
            "fixture_synthetic": fixture_promotions,
            "production_style": production_promotions,
            "total": fixture_promotions + production_promotions,
        },
        "fixture_suite": {
            "total_cases": len(results),
            "scenarios": results,
            "fixture_promotions": fixture_promotions,
            "note": "合成 fixture 用于验证晋升/拒绝/撤销/检索机制，不代表真实策略收益。",
        },
        "production_style": production,
        "negative_results": negative,
        "ablation_dry_run": ablation_summary,
        "real_model": {
            "status": "NOT_RUN",
            "note": "确定性 dry-run 已完成；真实模型 with/without case 同任务对照需实跑，"
            "run_case_ablation(runner=...) 接口与 dry-run 已留。",
        },
        "default_policy": {
            "changed": False,
            "note": "案例晋升不修改任何生产默认策略；默认策略切换为独立审批记录且不自动应用。",
        },
    }


def emit_eval_report(output_path=None):
    os.environ["VN2_EXECUTION_ENABLED"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        store, actors = _fresh_store(Path(tmp))
        report = build_eval_report(store, actors)
    target = (
        Path(output_path)
        if output_path
        else Path(__file__).resolve().parents[1] / "docs" / "vn2-flywheel-eval.json"
    )
    target.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    emit_eval_report()
