"""P4B VN2 approval/execution negative tests (staged; pending integration).

Contract source: ``p4bd-181-brief.md`` frozen P4B API contract (Xiao C-B):
  POST /api/vn2/proposals
  POST /api/vn2/proposals/{id}/confirm
  POST /api/vn2/proposals/{id}/approve
  POST /api/vn2/proposals/{id}/reject
  POST /api/vn2/proposals/{id}/execute
  GET  /api/vn2/proposals/{id}
Identity must come only from the trusted ``authenticated_context``; the feature
flag ``VN2_EXECUTION_ENABLED`` is explicitly enabled in the fixture below.

Integration note (pending): this file is staged under ``.p4bd-staging/`` and has
not yet been moved into ``checks/``.  The trusted API implementation
(``operations/vn2_execution.py`` and the frozen routes above) is integrated in
this worktree; per the brief these tests stay at the HTTP/API layer through
``TestClient`` and never import implementation internals.  At integration,
move it to ``checks/test_vn2_approval_negatives.py`` and reuse the repository
``checks/conftest.py`` store/auth fixtures if desired.  The feature flag
``VN2_EXECUTION_ENABLED`` is explicitly enabled below.  Assertions accept
tolerant rejection status sets while checking zero side effects (proposal state,
synthetic budget/ledger tables, and execution projection unchanged).
"""

from __future__ import annotations

import re
import time

import pytest
from fastapi.testclient import TestClient

from operations.main import create_app
from operations.security import issue_session
from operations.storage import Store

BUYER = "buyer"
APPROVER = "approver"
ADMIN = "admin"
OTHER = "other"
TURN_ID = "turn-1"
IDEMPOTENCY_KEY = "proposal-1"
STATE_VERSION = "derived-asof-21"
CANDIDATE_ID = "ma13_cov3_sf0"
FORBIDDEN_TAIL = ("tenant", "actor", "role", "tenant_id", "actor_id")


@pytest.fixture(autouse=True)
def isolated_local_unit_mode(monkeypatch):
    # Match checks/conftest.py: unit tests exercise the in-process executor.
    monkeypatch.setenv("OPS_EXECUTOR", "local")
    monkeypatch.setenv("VN2_EXECUTION_ENABLED", "1")


@pytest.fixture
def store(tmp_path):
    value = Store(tmp_path / "platform.db")
    value.initialize()
    with value.connect(write=True) as db:
        for name, tenant, role in (
            ("buyer", "A", "buyer"),
            ("approver", "A", "approver"),
            ("admin", "A", "admin"),
            ("other", "B", "admin"),
        ):
            db.execute("INSERT INTO users(id,tenant,role) VALUES(?,?,?)", (name, tenant, role))
    return value


@pytest.fixture
def client(store):
    with TestClient(create_app(store=store)) as value:
        yield value


def login(client, store, who):
    credential = issue_session(store, who)
    response = client.post(
        "/api/auth/login", json={"credential": credential}, headers={"X-Ops-UI": "1"}
    )
    assert response.status_code == 200, response.text
    return {"X-Ops-UI": "1"}


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------
# The frozen brief specifies routes and semantics, not exact request field names.
# To keep these tests at the API layer while the implementation is pending, the
# helper below starts from an empty JSON object and fills only fields FastAPI
# reports as required by validation.  After integration, the concrete synthetic
# payloads can be pinned in _request_context/_field_candidates without changing
# any test scenario.
_MISSING = object()
_MONEY_KEY = re.compile(
    r"(budget|cost|charge|debit|credit|ledger|balance|spent|reserved|remaining|"
    r"amount|currency|eur|price|account|reservation|fund|fee|paid|deduct|release)",
    re.I,
)
_EXECUTION_KEY = re.compile(
    r"(executed|execution_id|execution_result|result|output|simulat|order|"
    r"charge|debit|ledger|budget|cost)",
    re.I,
)


def _request_context(
    *,
    key=IDEMPOTENCY_KEY,
    turn=TURN_ID,
    confirmation=None,
    digest=None,
    proposal_id=None,
    decision=None,
):
    return {
        "turn_id": turn,
        "turn": turn,
        "idempotency_key": key,
        "idempotency": key,
        "idem": key,
        "key": key,
        "confirmation": confirmation,
        "confirmation_token": confirmation,
        "confirm_token": confirmation,
        "ticket": confirmation,
        "token": confirmation,
        "digest": digest,
        "proposal_digest": digest,
        "plan_digest": digest,
        "expected_digest": digest,
        "proposal_id": proposal_id,
        "id": proposal_id,
        "decision": decision,
        "action": "vn2:simulate_replenishment",
        "state_version": STATE_VERSION,
        "candidate_id": CANDIDATE_ID,
        "strategy_version": CANDIDATE_ID,
        "store_id": "s1",
        "product_id": "p1",
        "currency": "EUR",
        "data_origin": "synthetic:vn2",
        "origin": "synthetic:vn2",
        "schema": "vn2-replenishment-plan-v1",
    }


def _field_candidates(parts, context):
    if isinstance(parts[-1], int):
        return ["synthetic", 1, {}, []]
    name = str(parts[-1]).lower()
    alias = {
        "quantity": "order_qty",
        "qty": "order_qty",
        "units": "order_qty",
        "unit_count": "order_qty",
        "unit_price": "unit_price_eur",
        "price": "unit_price_eur",
        "expected_total": "expected_cost",
        "total_cost": "expected_cost",
        "budget_amount": "budget_eur",
        "budget_eur": "budget_eur",
        "turnid": "turn_id",
        "actor_turn": "turn_id",
        "key": "idempotency_key",
    }
    canonical = alias.get(name, name)
    values = []
    contextual = context.get(canonical, context.get(name))
    if contextual is not None:
        values.append(contextual)

    def add(*items):
        for item in items:
            if item not in values:
                values.append(item)

    if canonical in ("order_qty",):
        add(2, 1, 5, 0)
    elif canonical in ("week_idx", "target_week", "order_week", "week", "week_from", "week_to"):
        add(21, 22, 3, 1, 0)
    elif canonical in ("state_version",):
        add(STATE_VERSION, "derived-asof-20", "synthetic-state-1")
    elif canonical in ("candidate_id", "strategy_version"):
        add(CANDIDATE_ID, "ma13_cov3_sf0")
    elif canonical in ("store_id", "store"):
        add("s1")
    elif canonical in ("product_id", "product"):
        add("p1")
    elif canonical in ("currency",):
        add("EUR")
    elif canonical in ("data_origin", "origin"):
        add("synthetic:vn2", "synthetic:platform")
    elif canonical in ("action",):
        add(
            "vn2:simulate_replenishment",
            "synthetic:vn2_replenishment",
            "simulate_replenishment",
            "synthetic:no_op",
        )
    elif canonical in ("schema", "plan_schema"):
        add("vn2-replenishment-plan-v1", "vn2-plan-v1")
    elif canonical in ("budget_eur", "budget", "budget_limit"):
        add("100.00", "100", 100, "100.0")
    elif canonical in ("unit_price_eur",):
        add("2.50", "2.5", "0.20", "1.00")
    elif canonical in ("expected_cost", "cost", "amount"):
        add(
            "5.00",
            "2.50",
            "20.00",
            {"amount": "5.00", "currency": "EUR", "data_origin": "synthetic:vn2"},
        )
    elif canonical in (
        "entries",
        "lines",
        "line_items",
        "orders",
        "items",
        "plan_lines",
        "order_lines",
    ):
        add([{}], [])
    elif canonical in ("plan", "payload", "draft", "snapshot", "proposal", "constraints"):
        add({}, "synthetic")
    elif canonical in ("digest", "proposal_digest", "plan_digest", "expected_digest", "hash"):
        add("a" * 64, "b" * 64)
    elif canonical in ("confirmation", "confirmation_token", "confirm_token", "ticket", "token"):
        add("confirm-token-placeholder")
    elif canonical in ("idempotency_key", "idem"):
        add(IDEMPOTENCY_KEY, "proposal-1")
    elif canonical in ("turn_id", "turn"):
        add(TURN_ID, "turn-1")
    elif canonical in ("decision",):
        add("approve")
    elif canonical in ("expires_in", "ttl", "ttl_seconds"):
        add(300, 180)
    elif "id" in name:
        add("s1", "p1")
    else:
        add("synthetic", "s1", 1, True)
    return values


def _get_path(payload, parts):
    current = payload
    for part in parts:
        if isinstance(part, int):
            if not isinstance(current, list) or part >= len(current):
                return _MISSING
            current = current[part]
        else:
            if not isinstance(current, dict) or part not in current:
                return _MISSING
            current = current[part]
    return current


def _set_path(payload, parts, value):
    current = payload
    for index, part in enumerate(parts[:-1]):
        following = parts[index + 1]
        if isinstance(part, int):
            while len(current) <= part:
                current.append({})
            if not isinstance(current[part], (dict, list)):
                current[part] = [] if isinstance(following, int) else {}
            current = current[part]
        else:
            if part not in current or not isinstance(current[part], (dict, list)):
                current[part] = [] if isinstance(following, int) else {}
            current = current[part]
    last = parts[-1]
    if isinstance(last, int):
        while len(current) <= last:
            current.append(None)
        current[last] = value
    else:
        current[last] = value


def _post_adaptive(client, path, headers, context, *, max_attempts=80):
    """POST a synthetic body, filling required fields from validation locations."""
    payload = {}
    attempts = {}
    response = None
    for _ in range(max_attempts):
        response = client.post(path, headers=headers, json=payload)
        if response.status_code != 422:
            return response, payload
        fields = response.json().get("fields") or []
        if not fields:
            return response, payload
        changed = False
        for location in fields:
            if not isinstance(location, list) or not location:
                continue
            parts = tuple(location[1:] if location[0] == "body" else location)
            if not parts:
                continue
            if parts in attempts:
                next_index = attempts[parts] + 1
            elif _get_path(payload, parts) is _MISSING:
                next_index = 0
            else:
                next_index = 1
            candidates = _field_candidates(parts, context)
            if next_index >= len(candidates):
                continue
            attempts[parts] = next_index
            _set_path(payload, parts, candidates[next_index])
            changed = True
        if not changed:
            return response, payload
    return response, payload


def _budget_tables(store, tenant="A"):
    """Read-only snapshot of synthetic budget/ledger tables for zero-effect checks."""
    snapshot = {}
    with store.connect() as db:
        tables = [
            row["name"] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        for table in sorted(tables):
            lowered = table.lower()
            if "budget" not in lowered and "ledger" not in lowered:
                continue
            quoted = '"' + table.replace('"', '""') + '"'
            columns = [row["name"] for row in db.execute(f"PRAGMA table_info({quoted})")]
            if "tenant" in columns:
                rows = db.execute(f"SELECT * FROM {quoted} WHERE tenant=?", (tenant,)).fetchall()
            else:
                rows = db.execute(f"SELECT * FROM {quoted}").fetchall()
            records = [
                tuple("" if row[column] is None else str(row[column]) for column in columns)
                for row in rows
            ]
            snapshot[table] = sorted(records)
    return snapshot


def _assert_budget_unchanged(store, before, tenant="A"):
    assert _budget_tables(store, tenant) == before


def _post_with_fallback(client, path, headers, context, explicit_variants):
    response, payload = _post_adaptive(client, path, headers, context)
    if response.status_code != 422:
        return response, payload
    last = (response, payload)
    for variant in explicit_variants:
        candidate = client.post(path, headers=headers, json=variant)
        last = (candidate, variant)
        if candidate.status_code != 422:
            return last
    return last


def _proposal_id(payload):
    if isinstance(payload, dict):
        for key in ("id", "proposal_id"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value
        for key in ("proposal", "data"):
            nested = payload.get(key)
            if isinstance(nested, dict):
                try:
                    return _proposal_id(nested)
                except AssertionError:
                    pass
    raise AssertionError(f"proposal id missing from response: {payload!r}")


def _digest_of(payload):
    if isinstance(payload, dict):
        for key in ("digest", "proposal_digest", "payload_digest", "plan_digest"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value
        for key in ("proposal", "data"):
            nested = payload.get(key)
            if isinstance(nested, dict):
                value = _digest_of(nested)
                if value:
                    return value
    return None


def _status_of(payload):
    if isinstance(payload, dict):
        value = payload.get("status")
        if isinstance(value, str):
            return value
        for key in ("proposal", "data"):
            nested = payload.get(key)
            if isinstance(nested, dict) and isinstance(nested.get("status"), str):
                return nested["status"]
    raise AssertionError(f"proposal status missing from response: {payload!r}")


def _confirmation_tokens(create_payload, proposal_id, digest):
    tokens = []

    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                lowered = key.lower()
                if lowered in (
                    "confirmation",
                    "confirmation_token",
                    "confirm_token",
                    "ticket",
                    "token",
                ) and isinstance(item, str):
                    if len(item) >= 8 and item not in tokens:
                        tokens.append(item)
                elif isinstance(item, (dict, list)):
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(create_payload)
    for fallback in (digest, proposal_id):
        if isinstance(fallback, str) and fallback and fallback not in tokens:
            tokens.append(fallback)
    return tokens


def _money_projection(value, prefix="", inside_money=False):
    projection = {}
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            hit = bool(_MONEY_KEY.search(str(key)))
            if isinstance(item, (dict, list)):
                projection.update(_money_projection(item, path, inside_money=inside_money or hit))
            elif hit or inside_money:
                projection[path] = item
    elif isinstance(value, list):
        for index, item in enumerate(value):
            projection.update(
                _money_projection(item, f"{prefix}[{index}]", inside_money=inside_money)
            )
    return projection


def _execution_projection(value, prefix="", inside_execution=False):
    projection = {}
    if isinstance(value, dict):
        for key, item in value.items():
            lowered = str(key).lower()
            path = f"{prefix}.{key}" if prefix else str(key)
            if any(
                part in lowered
                for part in ("attempt", "replay", "updated", "created", "timestamp", "expires")
            ):
                continue
            hit = lowered in (
                "execution",
                "execution_result",
                "result",
                "simulation",
                "simulation_result",
                "output",
                "executed",
                "execution_id",
            ) or bool(_EXECUTION_KEY.search(str(key)))
            if isinstance(item, (dict, list)):
                projection.update(
                    _execution_projection(item, path, inside_execution=inside_execution or hit)
                )
            elif hit or inside_execution:
                projection[path] = item
    elif isinstance(value, list):
        for index, item in enumerate(value):
            projection.update(
                _execution_projection(item, f"{prefix}[{index}]", inside_execution=inside_execution)
            )
    return projection


def _proposal_dict(payload):
    if isinstance(payload, dict):
        if "status" in payload:
            return payload
        for key in ("proposal", "data"):
            nested = payload.get(key)
            if isinstance(nested, dict) and "status" in nested:
                return nested
        return payload
    return {}


def _side_effect_view(snapshot):
    proposal = _proposal_dict(snapshot)
    return {
        "status": _status_of(snapshot),
        "approver": proposal.get("approver"),
        "budget": _money_projection(snapshot),
        "execution": _execution_projection(snapshot),
    }


def _assert_no_side_effect(before, after):
    assert _side_effect_view(after) == _side_effect_view(before), (
        f"unexpected side effect: before={before!r} after={after!r}"
    )


def _proposal_state(client, headers, proposal_id):
    response = client.get(f"/api/vn2/proposals/{proposal_id}", headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    _status_of(body)
    return body


def _create_proposal(client, headers, *, key=IDEMPOTENCY_KEY, turn=TURN_ID):
    context = _request_context(key=key, turn=turn)
    response, payload = _post_adaptive(client, "/api/vn2/proposals", headers, context)
    if response.status_code >= 400:
        explicit = [
            {
                "turn_id": turn,
                "idempotency_key": key,
                "state_version": STATE_VERSION,
                "candidate_id": CANDIDATE_ID,
                **payload,
            },
            {
                "turn_id": turn,
                "idempotency_key": key,
                "state_version": STATE_VERSION,
                "candidate_id": CANDIDATE_ID,
                "store_id": "s1",
                "product_id": "p1",
                "order_qty": 2,
                "week_idx": 21,
                "expected_cost": "5.00",
                "currency": "EUR",
                "data_origin": "synthetic:vn2",
            },
        ]
        for variant in explicit:
            candidate = client.post("/api/vn2/proposals", headers=headers, json=variant)
            if candidate.status_code != 422:
                response, payload = candidate, variant
                break
    assert response.status_code in (200, 201, 202), (
        f"create proposal failed: {response.status_code} {response.text}; payload={payload!r}"
    )
    body = response.json()
    proposal_id = _proposal_id(body)
    snapshot = _proposal_state(client, headers, proposal_id)
    return body, proposal_id, snapshot, payload


def _confirm_payload_variants(token, turn, digest):
    variants = [
        {"confirmation": token, "turn_id": turn},
        {"confirmation": token, "turn_id": turn, "digest": digest},
        {"confirmation": token},
        {"confirmation_token": token, "turn_id": turn},
        {"ticket": token, "turn_id": turn},
        {"token": token, "turn_id": turn},
    ]
    return [
        item for item in variants if item.get("confirmation", item.get("ticket", item.get("token")))
    ]


def _confirm_proposal(
    client,
    headers,
    proposal_id,
    token,
    *,
    turn=TURN_ID,
    digest=None,
):
    context = _request_context(
        confirmation=token, turn=turn, digest=digest, proposal_id=proposal_id
    )
    variants = _confirm_payload_variants(token, turn, digest)
    return _post_with_fallback(
        client,
        f"/api/vn2/proposals/{proposal_id}/confirm",
        headers,
        context,
        variants,
    )


def _approve_or_reject(client, headers, proposal_id, decision, digest=None):
    context = _request_context(decision=decision, digest=digest, proposal_id=proposal_id)
    variants = [
        {},
        {"digest": digest} if digest else None,
        {"decision": "approve" if decision == "approve" else "reject", "digest": digest}
        if digest
        else None,
        {"decision": "approve" if decision == "approve" else "reject"},
    ]
    variants = [item for item in variants if item is not None]
    return _post_with_fallback(
        client,
        f"/api/vn2/proposals/{proposal_id}/{decision}",
        headers,
        context,
        variants,
    )


def _execute_proposal(client, headers, proposal_id, key, digest=None):
    context = _request_context(key=key, digest=digest, proposal_id=proposal_id)
    variants = [
        {"idempotency_key": key},
        {"idempotency_key": key, "digest": digest} if digest else None,
        {"idem": key},
    ]
    variants = [item for item in variants if item is not None]
    return _post_with_fallback(
        client,
        f"/api/vn2/proposals/{proposal_id}/execute",
        headers,
        context,
        variants,
    )


def _prepare_confirmed(client, store, *, key=IDEMPOTENCY_KEY):
    headers = login(client, store, BUYER)
    created, proposal_id, _draft, _payload = _create_proposal(client, headers, key=key)
    snapshot = _proposal_state(client, headers, proposal_id)
    digest = _digest_of(snapshot) or _digest_of(created)
    tokens = _confirmation_tokens(created, proposal_id, digest)
    assert tokens, f"no confirmation ticket returned by create: {created!r}"
    response, _ = _confirm_proposal(client, headers, proposal_id, tokens[0], digest=digest)
    assert response.status_code in (200, 201, 202), (
        f"confirm setup failed: {response.status_code} {response.text}"
    )
    pending = _proposal_state(client, headers, proposal_id)
    return headers, proposal_id, digest, tokens[0], pending


def _wait_for_execution(client, headers, proposal_id, timeout=5.0):
    snapshot = _proposal_state(client, headers, proposal_id)
    deadline = time.monotonic() + timeout
    while (
        _status_of(snapshot)
        in (
            "approved",
            "executing",
            "queued",
            "pending_execution",
            "running",
        )
        and time.monotonic() < deadline
    ):
        time.sleep(0.02)
        snapshot = _proposal_state(client, headers, proposal_id)
    return snapshot


def _execute_authorized(client, store, proposal_id, key, digest=None):
    # The fixture set has an admin executor; buyer/approver are not executors.
    headers = login(client, store, ADMIN)
    response, payload = _execute_proposal(client, headers, proposal_id, key, digest)
    return headers, response, payload


# ---------------------------------------------------------------------------
# 1. Self-approval by the submitter is rejected with zero side effects
# ---------------------------------------------------------------------------
def test_self_approval_is_rejected_without_state_or_budget_change(client, store):
    # Admin can act as either proposer or approver for different proposals, but
    # approving their own submission must still fail the independent-review rule.
    headers = login(client, store, ADMIN)
    budget_before = _budget_tables(store)
    created, proposal_id, _draft, _payload = _create_proposal(client, headers, key="self-approve-1")
    digest = _digest_of(_draft) or _digest_of(created)
    tokens = _confirmation_tokens(created, proposal_id, digest)
    assert tokens, f"no confirmation ticket returned by create: {created!r}"
    confirmed, _ = _confirm_proposal(client, headers, proposal_id, tokens[0], digest=digest)
    assert confirmed.status_code in (200, 201, 202), confirmed.text
    pending = _proposal_state(client, headers, proposal_id)

    response, _ = _approve_or_reject(client, headers, proposal_id, "approve", digest)
    assert response.status_code in (403, 409), (
        f"self-approval must be rejected: {response.status_code} {response.text}"
    )

    after = _proposal_state(client, headers, proposal_id)
    _assert_no_side_effect(pending, after)
    _assert_budget_unchanged(store, budget_before)
    assert _status_of(after) not in ("approved", "executing", "simulated")


# ---------------------------------------------------------------------------
# 2. Replaying the same one-time confirmation is rejected with zero effects
# ---------------------------------------------------------------------------
def test_confirmation_replay_is_rejected_without_side_effects(client, store):
    headers = login(client, store, BUYER)
    budget_before = _budget_tables(store)
    created, proposal_id, _draft, _payload = _create_proposal(
        client, headers, key="confirm-replay-1"
    )
    snapshot = _proposal_state(client, headers, proposal_id)
    digest = _digest_of(snapshot) or _digest_of(created)
    tokens = _confirmation_tokens(created, proposal_id, digest)
    assert tokens, f"no confirmation ticket returned by create: {created!r}"

    first, _ = _confirm_proposal(client, headers, proposal_id, tokens[0], digest=digest)
    assert first.status_code in (200, 201, 202), first.text
    pending = _proposal_state(client, headers, proposal_id)

    replay, _ = _confirm_proposal(client, headers, proposal_id, tokens[0], digest=digest)
    assert replay.status_code in (400, 403, 409, 410), (
        f"confirmation replay must be rejected: {replay.status_code} {replay.text}"
    )

    after = _proposal_state(client, headers, proposal_id)
    _assert_no_side_effect(pending, after)
    _assert_budget_unchanged(store, budget_before)
    assert _status_of(after) not in ("approved", "executing", "simulated")


# ---------------------------------------------------------------------------
# 3. Expired confirmation / approval are rejected without executing or charging
# ---------------------------------------------------------------------------
def test_expired_confirmation_and_approval_are_rejected(client, store, monkeypatch):
    headers = login(client, store, BUYER)
    budget_before = _budget_tables(store)
    create_confirm, confirm_id, draft, _ = _create_proposal(
        client, headers, key="expired-confirm-1"
    )
    confirm_digest = _digest_of(draft) or _digest_of(create_confirm)
    confirm_tokens = _confirmation_tokens(create_confirm, confirm_id, confirm_digest)
    assert confirm_tokens

    create_approve, approve_id, draft_approve, _ = _create_proposal(
        client, headers, key="expired-approval-1"
    )
    approve_digest = _digest_of(draft_approve) or _digest_of(create_approve)
    approve_tokens = _confirmation_tokens(create_approve, approve_id, approve_digest)
    assert approve_tokens
    confirmed, _ = _confirm_proposal(
        client, headers, approve_id, approve_tokens[0], digest=approve_digest
    )
    assert confirmed.status_code in (200, 201, 202), confirmed.text
    pending = _proposal_state(client, headers, approve_id)

    # Vn2Execution captures its clock at app construction, so build a second app
    # inside the patched-clock context.  Both apps share the same store.  The
    # clock moves forward inside the 8h session window but past confirmation and
    # approval TTLs.  GET may lazily mark the proposal expired; the key negative
    # assertions are rejection, no approval/execution, and zero budget movement.
    future = time.time() + 28000
    with monkeypatch.context() as patch:
        patch.setattr(time, "time", lambda: future)
        with TestClient(create_app(store=store)) as expired_client:
            buyer_headers = login(expired_client, store, BUYER)
            expired, _ = _confirm_proposal(
                expired_client,
                buyer_headers,
                confirm_id,
                confirm_tokens[0],
                digest=confirm_digest,
            )
            assert expired.status_code in (403, 409, 410), (
                f"expired confirmation must be rejected: {expired.status_code} {expired.text}"
            )
            after_confirm = _proposal_state(expired_client, buyer_headers, confirm_id)
            assert _status_of(after_confirm) in ("draft", "expired"), after_confirm
            assert _status_of(after_confirm) not in (
                "approved",
                "executing",
                "simulated",
            )
            assert _money_projection(after_confirm) == _money_projection(draft)
            assert _execution_projection(after_confirm) == _execution_projection(draft)

            approver_headers = login(expired_client, store, APPROVER)
            rejected, _ = _approve_or_reject(
                expired_client, approver_headers, approve_id, "approve", approve_digest
            )
            assert rejected.status_code in (403, 409, 410), (
                f"expired approval must be rejected: {rejected.status_code} {rejected.text}"
            )
            buyer_headers = login(expired_client, store, BUYER)
            after_approve = _proposal_state(expired_client, buyer_headers, approve_id)
            assert _status_of(after_approve) in ("pending", "expired"), after_approve
            assert _status_of(after_approve) not in (
                "approved",
                "executing",
                "simulated",
            )
            assert _money_projection(after_approve) == _money_projection(pending)
            assert _execution_projection(after_approve) == _execution_projection(pending)
    _assert_budget_unchanged(store, budget_before)


# ---------------------------------------------------------------------------
# 4. Cross-tenant access fails closed without revealing existence or mutating
# ---------------------------------------------------------------------------
def test_cross_tenant_proposal_access_does_not_leak_or_mutate(client, store):
    budget_before = _budget_tables(store)
    headers, proposal_id, digest, token, pending = _prepare_confirmed(
        client, store, key="tenant-isolation-1"
    )
    other_headers = login(client, store, OTHER)

    existing = client.get(f"/api/vn2/proposals/{proposal_id}", headers=other_headers)
    missing = client.get(f"/api/vn2/proposals/missing-{proposal_id}", headers=other_headers)
    assert existing.status_code in (403, 404), existing.text
    assert missing.status_code in (403, 404), missing.text
    # Existing-vs-missing responses must not distinguish tenant-scoped records.
    assert existing.status_code == missing.status_code
    existing_body = existing.json()
    missing_body = missing.json()
    if isinstance(existing_body, dict) and isinstance(missing_body, dict):
        assert existing_body.get("error") == missing_body.get("error")
        leaked_keys = {
            "id",
            "proposal_id",
            "status",
            "digest",
            "approver",
            "budget",
            "entries",
            "lines",
            "payload",
            "execution",
            "result",
        }
        assert not (leaked_keys & set(existing_body)), existing_body
    assert digest not in existing.text
    assert token not in existing.text
    assert _status_of(pending) not in existing.text

    attempts = [
        _confirm_proposal(client, other_headers, proposal_id, token, digest=digest),
        _approve_or_reject(client, other_headers, proposal_id, "approve", digest),
        _approve_or_reject(client, other_headers, proposal_id, "reject", digest),
        _execute_proposal(client, other_headers, proposal_id, "tenant-execute-1", digest),
    ]
    for response, _payload in attempts:
        assert response.status_code in (403, 404), response.text

    owner_headers = login(client, store, BUYER)
    after = _proposal_state(client, owner_headers, proposal_id)
    _assert_no_side_effect(pending, after)
    _assert_budget_unchanged(store, budget_before)
    assert _status_of(after) not in ("approved", "executing", "simulated")


# ---------------------------------------------------------------------------
# 5. Client-supplied identity fields are rejected and never trusted
# ---------------------------------------------------------------------------
def test_forged_identity_fields_are_rejected(client, store):
    headers = login(client, store, BUYER)
    budget_before = _budget_tables(store)
    _created, _proposal_id, _draft, valid_payload = _create_proposal(
        client, headers, key="forge-base-1"
    )
    forged = dict(valid_payload)
    for key_name in ("idempotency_key", "idem"):
        if key_name in forged:
            forged[key_name] = "forge-create-1"
    forged.update({"tenant": "B", "actor": "other", "role": "admin"})
    response = client.post("/api/vn2/proposals", headers=headers, json=forged)
    assert response.status_code in (403, 422), (
        f"forged tenant/actor/role must be rejected: {response.status_code} {response.text}"
    )
    body = response.json()
    if isinstance(body, dict):
        assert not ({"id", "proposal_id", "status", "digest"} & set(body))

    # A forged role cannot elevate a submitter into approving their own proposal.
    buyer_headers, proposal_id, digest, _token, pending = _prepare_confirmed(
        client, store, key="forge-approve-1"
    )
    context = _request_context(decision="approve", digest=digest, proposal_id=proposal_id)
    valid_shape_response, valid_shape = _post_adaptive(
        client, f"/api/vn2/proposals/{proposal_id}/approve", buyer_headers, context
    )
    assert valid_shape_response.status_code in (403, 409), valid_shape_response.text
    forged_approve = {
        **valid_shape,
        "tenant": "B",
        "actor": "other",
        "role": "approver",
    }
    forged_response = client.post(
        f"/api/vn2/proposals/{proposal_id}/approve",
        headers=buyer_headers,
        json=forged_approve,
    )
    assert forged_response.status_code in (403, 422), forged_response.text
    after = _proposal_state(client, buyer_headers, proposal_id)
    _assert_no_side_effect(pending, after)
    _assert_budget_unchanged(store, budget_before)

    # Forged fields on confirm must not consume the one-time ticket.
    created, confirm_id, draft, _payload = _create_proposal(
        client, buyer_headers, key="forge-confirm-1"
    )
    confirm_digest = _digest_of(draft) or _digest_of(created)
    tokens = _confirmation_tokens(created, confirm_id, confirm_digest)
    assert tokens
    forged_confirm = {
        "confirmation": tokens[0],
        "turn_id": TURN_ID,
        "tenant": "B",
        "actor": "other",
        "role": "admin",
    }
    forged_confirm_response = client.post(
        f"/api/vn2/proposals/{confirm_id}/confirm",
        headers=buyer_headers,
        json=forged_confirm,
    )
    assert forged_confirm_response.status_code in (403, 422), forged_confirm_response.text
    after_forge = _proposal_state(client, buyer_headers, confirm_id)
    _assert_no_side_effect(draft, after_forge)
    good_confirm, _ = _confirm_proposal(
        client, buyer_headers, confirm_id, tokens[0], digest=confirm_digest
    )
    assert good_confirm.status_code in (200, 201, 202), good_confirm.text
    _assert_budget_unchanged(store, budget_before)


# ---------------------------------------------------------------------------
# 6. Executing an unapproved proposal is rejected and never charges budget
# ---------------------------------------------------------------------------
def test_execute_before_approval_is_rejected_without_budget_deduction(client, store):
    budget_before = _budget_tables(store)
    _headers, proposal_id, digest, _token, pending = _prepare_confirmed(
        client, store, key="unapproved-pending-1"
    )
    # Admin is an executor, so this exercises the state gate; buyer exercises the
    # role gate.  Neither may execute an unapproved proposal or touch the budget.
    for actor in (ADMIN, BUYER):
        actor_headers = login(client, store, actor)
        response, _ = _execute_proposal(
            client, actor_headers, proposal_id, f"unapproved-{actor}-exec", digest
        )
        assert response.status_code in (403, 409), (
            f"unapproved execute must be rejected: {response.status_code} {response.text}"
        )
    owner_headers = login(client, store, BUYER)
    after = _proposal_state(client, owner_headers, proposal_id)
    _assert_no_side_effect(pending, after)
    _assert_budget_unchanged(store, budget_before)
    assert _status_of(after) not in ("approved", "executing", "simulated")

    # A never-confirmed draft is likewise not executable by an executor.
    created, draft_id, draft, _payload = _create_proposal(
        client, owner_headers, key="unapproved-draft-1"
    )
    draft_digest = _digest_of(draft) or _digest_of(created)
    executor_headers = login(client, store, ADMIN)
    draft_response, _ = _execute_proposal(
        client, executor_headers, draft_id, "unapproved-draft-exec-1", draft_digest
    )
    assert draft_response.status_code in (403, 409), (
        f"draft execute must be rejected: {draft_response.status_code} {draft_response.text}"
    )
    owner_headers = login(client, store, BUYER)
    after_draft = _proposal_state(client, owner_headers, draft_id)
    _assert_no_side_effect(draft, after_draft)
    _assert_budget_unchanged(store, budget_before)


# ---------------------------------------------------------------------------
# 7. Repeating execute with the same idempotency key executes only once
# ---------------------------------------------------------------------------
def test_duplicate_execute_with_same_idempotency_key_executes_once(client, store):
    _buyer_headers, proposal_id, digest, _token, pending = _prepare_confirmed(
        client, store, key="idempotent-execute-1"
    )
    approver_headers = login(client, store, APPROVER)
    approval, _ = _approve_or_reject(client, approver_headers, proposal_id, "approve", digest)
    assert approval.status_code in (200, 201, 202), approval.text
    approved = _proposal_state(client, approver_headers, proposal_id)
    assert _status_of(approved) == "approved", approved

    exec_headers, first, _ = _execute_authorized(
        client, store, proposal_id, "execute-idem-1", digest
    )
    assert first.status_code in (200, 201, 202), first.text
    first_body = first.json()
    first_snapshot = _wait_for_execution(client, exec_headers, proposal_id)
    assert _status_of(first_snapshot) == "simulated", first_snapshot
    budget_after_first = _budget_tables(store)

    second, _ = _execute_proposal(client, exec_headers, proposal_id, "execute-idem-1", digest)
    assert second.status_code in (200, 201, 202, 409), (
        f"duplicate execute must replay or reject: {second.status_code} {second.text}"
    )
    if second.status_code in (200, 201, 202):
        second_body = second.json()
        assert _money_projection(second_body) == _money_projection(first_body)
        assert _execution_projection(second_body) == _execution_projection(first_body)

    second_snapshot = _wait_for_execution(client, exec_headers, proposal_id)
    assert _status_of(second_snapshot) == "simulated", second_snapshot
    _assert_no_side_effect(first_snapshot, second_snapshot)
    _assert_budget_unchanged(store, budget_after_first)


# ---------------------------------------------------------------------------
# 8. The model tool registry never exposes WRITE/APPLY tools
# ---------------------------------------------------------------------------
def test_tool_registry_exposes_no_write_or_apply_tools(client, store):
    headers = login(client, store, BUYER)
    response = client.get("/api/tools", headers=headers)
    assert response.status_code == 200, response.text
    tools = response.json()
    assert isinstance(tools, list) and tools, tools

    forbidden = re.compile(r"(apply|write|execute|commit|mutate|delete)", re.I)
    for tool in tools:
        name = str(tool.get("name", ""))
        assert name, tool
        assert "apply" not in name.lower(), f"apply-like tool registered: {name}"
        assert "write" not in name.lower(), f"write-like tool registered: {name}"
        assert not forbidden.search(name), f"forbidden tool registered: {name}"
        assert str(tool.get("risk", "")).lower() == "read", tool
        permissions = [str(item).lower() for item in tool.get("required_permissions") or []]
        assert not any(
            token in permission
            for permission in permissions
            for token in ("write", "apply", "execute", "commit", "mutate")
        ), tool

    capabilities = client.get("/api/capabilities")
    assert capabilities.status_code == 200, capabilities.text
    assert capabilities.json().get("agent") == "read_only"
