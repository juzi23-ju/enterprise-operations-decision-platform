"""Case applicability is checked before ranking and after publication state changes."""

from checks.test_vn2_flywheel import _fresh_store, backtests, request, window
from operations.case_gate import CaseGate, CaseScope, ScopeLine
from operations.knowledge import Knowledge
from operations.schemas import Document
from operations.vn2_flywheel import Vn2Flywheel


def scope(
    *,
    store="s1",
    product="p1",
    policy="ma13_cov3_sf0",
    week=40,
    data="vn2-history-devval-v1",
    quantity="6-10",
    cycle=1,
):
    return CaseScope(
        policy_version=policy,
        data_version=data,
        as_of_week=week,
        cycle_weeks=cycle,
        lines=[ScopeLine(store_id=store, product_id=product, quantity_band=quantity)],
    )


def publish(store, actors, marker, saved, available=40):
    fly = Vn2Flywheel(store)
    payload = request(
        title=marker,
        key=marker,
        token=marker,
        policy_version=saved.policy_version,
        as_of_week=saved.as_of_week,
        backtests_payload=backtests(
            windows=[window("dev", "development", 30), window("val", "validation", available)]
        ),
        evidence_extra={"retrieval_scope": saved.model_dump(mode="json")},
    )
    payload = payload.model_copy(
        update={
            "data_version": saved.data_version,
            "context_snapshot": {
                **payload.context_snapshot,
                "retrieval_scope": saved.model_dump(mode="json"),
            },
        }
    )
    case = fly.create_case(actors["buyer"], payload)
    case = fly.review(actors["approver"], case["case_id"], "approve")
    case = fly.verify(actors["admin"], case["case_id"])
    assert case["verdict"] == "pass", case
    return fly.promote(actors["admin"], case["case_id"])


def test_scope_gate_rejects_lookalikes_future_and_revoked(tmp_path):
    store, actors = _fresh_store(tmp_path)
    kb = Knowledge(store)
    good = publish(store, actors, "same-case-eligible", scope())
    wrong_entity = publish(store, actors, "same-case-wrong-entity", scope(product="p2"))
    future = publish(store, actors, "same-case-future-replay", scope(), available=70)
    wrong_version = publish(store, actors, "same-case-wrong-version", scope(data="vn2-history-v2"))
    wrong_qty = publish(store, actors, "same-case-wrong-quantity", scope(quantity="11-20"))
    expected_id = f"case_{good['case_id']}"
    gate = CaseGate(kb)
    assert gate.eligible(actors["buyer"], scope(week=50)) == {expected_id}
    assert gate.eligible(actors["other"], scope(week=50)) == set()
    assert gate.eligible(actors["buyer"], None) == set()
    assert gate.eligible(actors["buyer"], scope(week=30)) == set()
    assert all(
        f"case_{x['case_id']}" not in gate.eligible(actors["buyer"], scope(week=50))
        for x in (wrong_entity, future, wrong_version, wrong_qty)
    )
    kb.put(
        actors["admin"],
        Document(
            id="RULE-1",
            title="Synthetic replenishment rules",
            body="Review candidate cost and service before ordering; synthetic only",
            roles=["buyer", "admin"],
            origin="synthetic:platform",
        ),
    )
    result = gate.search(
        actors["buyer"], "same-case-eligible replenishment", scope(week=50), strategy="lexical"
    )
    assert result["decision_authority"] == "none"
    assert all(not h["id"].startswith("case_") for h in result["rules"]["hits"])
    assert {h["id"] for h in result["cases"]} == {expected_id}
    Vn2Flywheel(store).revoke(actors["admin"], good["case_id"], reason="Synthetic withdrawal")
    assert gate.eligible(actors["buyer"], scope(week=50)) == set()
    assert gate.search(actors["buyer"], "same-case-eligible", scope(week=50), strategy="lexical")[
        "case_abstain"
    ]


def test_case_metadata_absent_or_tampered_not_evidence(tmp_path):
    store, actors = _fresh_store(tmp_path)
    kb = Knowledge(store)
    good = publish(store, actors, "tamper-fixture", scope())
    gate = CaseGate(kb)
    assert gate.eligible(actors["buyer"], scope(week=50))
    with store.connect(write=True) as db:
        db.execute("UPDATE vn2_cases SET evidence='{}' WHERE id=?", (good["case_id"],))
    assert not gate.eligible(actors["buyer"], scope(week=50))


def test_preview_scope_is_derived_from_approved_payload_not_client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from operations.main import create_app
    from operations.security import issue_session

    monkeypatch.setenv("VN2_EXECUTION_ENABLED", "1")
    store, actors = _fresh_store(tmp_path)
    auth = {
        name: {"Authorization": f"Bearer {issue_session(store, actor.id)}"}
        for name, actor in actors.items()
    }
    with TestClient(create_app(store=store, executor="local")) as client:

        def draft(key, qty, product="p1"):
            response = client.post(
                "/api/vn2/proposals",
                headers=auth["buyer"],
                json={
                    "turn_id": key,
                    "idempotency_key": key,
                    "state_version": "derived-asof-40",
                    "candidate_id": "ma13_cov3_sf0",
                    "cycle_weeks": 1,
                    "lines": [{"store_id": "s1", "product_id": product, "quantity": qty}],
                },
            )
            assert response.status_code == 200, response.text
            return response.json()

        d = draft("case", 10)
        path = f"/api/vn2/proposals/{d['id']}"
        response = client.post(
            path + "/confirm",
            headers=auth["buyer"],
            json={"turn_id": "case", "confirmation": d["confirmation"]},
        )
        assert response.status_code == 200, response.text
        response = client.post(
            path + "/approve", headers=auth["approver"], json={"digest": d["digest"]}
        )
        assert response.status_code == 200, response.text
        response = client.post(
            path + "/execute", headers=auth["admin"], json={"digest": d["digest"]}
        )
        assert response.status_code == 200, response.text
        response = client.post(
            "/api/vn2/cases", headers=auth["buyer"], json={"proposal_id": d["id"]}
        )
        assert response.status_code == 200, response.text
        cid = response.json()["case_id"]
        for action, role in (("approve", "approver"), ("verify", "admin"), ("publish", "admin")):
            response = client.post(
                f"/api/vn2/cases/{cid}", headers=auth[role], json={"action": action}
            )
            assert response.status_code == 200, response.text
        same = draft("same", 8)
        req = {
            "proposal_id": same["id"],
            "query": "补货情景成本和服务率对比",
            "strategy": "lexical",
        }
        response = client.post("/api/vn2/case-preview", headers=auth["buyer"], json=req)
        assert response.status_code == 200, response.text
        assert response.json()["eligible_cases"] == 1
        assert response.json()["cases"][0]["id"] == f"case_{cid}"
        conflict = client.post(
            "/api/vn2/case-preview",
            headers=auth["buyer"],
            json={**req, "query": "s9 p1 补货案例成本"},
        )
        assert conflict.status_code == 200
        assert conflict.json()["case_abstain_reason"] == "query_entity_conflict"
        assert not conflict.json()["cases"]
        wrong = draft("wrong", 20)
        response = client.post(
            "/api/vn2/case-preview", headers=auth["buyer"], json={**req, "proposal_id": wrong["id"]}
        )
        assert response.status_code == 200 and response.json()["case_abstain"]
        assert (
            client.post("/api/vn2/case-preview", headers=auth["other"], json=req).status_code == 404
        )
        assert (
            client.post(
                "/api/vn2/case-preview",
                headers=auth["buyer"],
                json={**req, "scope": {"quantity_band": "6-10"}},
            ).status_code
            == 422
        )


def test_compact_scope_retry_preserves_original_evidence(tmp_path):
    from checks.test_vn2_rag import FakeBundle

    class ProjectionSensitiveBundle(FakeBundle):
        def rerank(self, query, documents):
            # Test double isolates the ranking-input contract, not model efficacy.
            return [
                (doc["id"], 0.91 if "场景快照：" not in doc["body"] else 0.2) for doc in documents
            ]

    store, actors = _fresh_store(tmp_path)
    actor = actors["buyer"]
    kb = Knowledge(store, bundle_factory=ProjectionSensitiveBundle)
    published = publish(store, actors, "compact-evidence", scope())
    publish(store, actors, "wrong-scope", scope(product="p8"))
    identifier = f"case_{published['case_id']}"
    original = next(d for d in kb.documents(actor) if d["id"] == identifier)
    result = CaseGate(kb).search(actor, "库存补充方案的历史成本与服务率对照", scope(week=50))
    assert result["case_retrieval_path"] == "compact_scope_retry"
    assert [h["id"] for h in result["cases"]] == [identifier]
    hit = result["cases"][0]
    assert hit["body"] == original["body"]
    assert hit["title"] == original["title"]
    assert kb.verify(actor, hit["citation"])
    assert hit["score"] >= 0.7
    assert result["decision_authority"] == "none"


def test_compact_retry_never_rewrites_unrelated_query_or_degraded_search(tmp_path):
    from checks.test_vn2_rag import FakeBundle

    class ProjectionSensitiveBundle(FakeBundle):
        def rerank(self, query, documents):
            return [
                (doc["id"], 0.91 if "场景快照：" not in doc["body"] else 0.2) for doc in documents
            ]

    store, actors = _fresh_store(tmp_path)
    kb = Knowledge(store, bundle_factory=ProjectionSensitiveBundle)
    publish(store, actors, "retry-guard", scope())
    gate = CaseGate(kb)
    actor = actors["buyer"]
    result = gate.search(actor, "今天的天气预报如何", scope(week=50))
    assert result["case_abstain"]
    assert result["case_retrieval_path"] == "raw"
    result = gate.search(actor, "补货案例成本对比", scope(week=50, quantity="11-20"))
    assert result["case_abstain"] and result["eligible_cases"] == 0

    def unavailable():
        raise RuntimeError("model offline")

    degraded = CaseGate(Knowledge(store, bundle_factory=unavailable)).search(
        actor, "补货案例成本对比", scope(week=50)
    )
    assert degraded["case_abstain"] and degraded["case_degraded"]
    assert degraded["case_retrieval_path"] == "raw"


def test_recheck_revocation_during_compact_ranking(tmp_path):
    from checks.test_vn2_rag import FakeBundle

    store, actors = _fresh_store(tmp_path)
    case = publish(store, actors, "race-retry", scope())

    class RevokingBundle(FakeBundle):
        def rerank(self, query, documents):
            if any("场景快照：" not in doc["body"] for doc in documents):
                Vn2Flywheel(store).revoke(actors["admin"], case["case_id"], reason="Test revoke")
                return [(doc["id"], 0.99) for doc in documents]
            return [(doc["id"], 0.1) for doc in documents]

    kb = Knowledge(store, bundle_factory=RevokingBundle)
    result = CaseGate(kb).search(actors["buyer"], "补货方案历史成本对照", scope(week=60))
    assert result["case_retrieval_path"] == "compact_scope_retry"
    assert result["case_abstain"] and not result["cases"]
    assert not CaseGate(kb).eligible(actors["buyer"], scope(week=60))


def test_retry_error_remains_fail_closed(tmp_path):
    from checks.test_vn2_rag import FakeBundle

    class FailedRetry(FakeBundle):
        def rerank(self, query, documents):
            if any("场景快照：" not in doc["body"] for doc in documents):
                raise RuntimeError("retry inference failed")
            return [(doc["id"], 0.1) for doc in documents]

    store, actors = _fresh_store(tmp_path)
    publish(store, actors, "degraded-retry", scope())
    kb = Knowledge(store, bundle_factory=FailedRetry)
    result = CaseGate(kb).search(actors["buyer"], "补货方案历史成本对照", scope(week=60))
    assert result["case_retrieval_path"] == "compact_scope_retry"
    assert result["case_degraded"] and result["case_abstain"] and not result["cases"]
    assert result["case_abstain_reason"] == "neural_degraded"


def test_case_query_conflict_denies_even_high_scoring_verified_case(tmp_path):
    from checks.test_vn2_rag import FakeBundle

    store, actors = _fresh_store(tmp_path)
    actor = actors["buyer"]
    saved = scope(store="shop-53", product="sku-80")
    published = publish(store, actors, "verified-query-conflict", saved)
    current = saved.model_copy(update={"as_of_week": 52})
    gate = CaseGate(Knowledge(store, bundle_factory=FakeBundle))
    for query, reason in (
        ("查询 shop-91 sku-80 的补货历史成本", "query_entity_conflict"),
        ("查询 shop-53 sku-81 的订货成本案例", "query_entity_conflict"),
        ("库存系统数据库连接池与服务器费用", "query_outside_case_domain"),
        ("游戏道具库存购买成本", "query_outside_case_domain"),
    ):
        result = gate.search(actor, query, current)
        assert result["case_abstain"] and not result["cases"]
        assert result["case_abstain_reason"] == reason
        assert result["scope_verified"] and result["eligible_cases"] == 1
    valid = gate.search(actor, "shop-53 sku-80 历史补货成本", current)
    assert [h["id"] for h in valid["cases"]] == [f"case_{published['case_id']}"]
    implicit = gate.search(actor, "同类历史案例的配对成本", current)
    assert implicit["cases"]
