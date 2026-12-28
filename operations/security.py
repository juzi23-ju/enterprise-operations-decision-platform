"""Opaque sessions, trusted context, and boundary sanitization."""

import os
import re
import secrets
import time
from dataclasses import dataclass

from fastapi import Request

from operations.storage import token_digest, uid


class Problem(Exception):
    def __init__(self, status, code):
        self.status = status
        self.code = code


@dataclass(frozen=True)
class Actor:
    id: str
    tenant: str
    role: str
    session: str


SECRET = re.compile(r"\bsk-[\w-]{8,}|\bBearer\s+[\w.~-]{8,}", re.I)
KEY = re.compile(r"password|secret|api.?key|authorization|credential|cookie", re.I)


def reject_secrets(value):
    if isinstance(value, dict):
        if any(KEY.search(str(key)) for key in value):
            raise Problem(422, "secret_fields_forbidden")
        for item in value.values():
            reject_secrets(item)
    elif isinstance(value, list):
        for item in value:
            reject_secrets(item)
    elif isinstance(value, str):
        if SECRET.search(value):
            raise Problem(422, "secret_content_forbidden")
        for name in (
            "BAILIAN_API_KEY",
            "OPS_MODEL_API_KEY",
            "OPS_POSTGRES_DSN",
            "OPS_POSTGRES_MAINTENANCE_DSN",
            "DASHSCOPE_API_KEY",
            "OPENAI_API_KEY",
            "DEEPSEEK_API_KEY",
            "OPENROUTER_API_KEY",
            "API_KEY",
            "HARNESS_SIDECAR_TOKEN",
            "OPS_INTERNAL_TOKEN",
            "AEGIS_SERVICE_TOKEN",
        ):
            key = os.getenv(name)
            if key and key in value:
                raise Problem(422, "secret_content_forbidden")


def require_role(actor, *roles):
    if actor.role not in roles:
        raise Problem(403, "role_forbidden")


def resolve_session(store, credential):
    if not credential or len(credential) > 512:
        raise Problem(401, "authentication_required")
    with store.system_scope(), store.connect() as db:
        row = db.execute(
            "SELECT u.id,u.tenant,u.role,s.id AS session FROM sessions s JOIN users u "
            "ON u.id=s.actor WHERE s.digest=? AND s.expires>? AND s.revoked=0 AND u.enabled=1",
            (token_digest(credential), time.time()),
        ).fetchone()
    if row is None:
        raise Problem(401, "invalid_or_expired_session")
    return Actor(**dict(row))


def authenticated_context(request: Request):
    header = request.headers.get("authorization", "")
    credential = header[7:] if header.startswith("Bearer ") else request.cookies.get("ops_session")
    return resolve_session(request.app.state.store, credential)


def issue_session(store, actor_id, ttl=28800):
    credential = secrets.token_urlsafe(32)
    session = uid()
    with store.system_scope(), store.connect(write=True) as db:
        db.execute(
            "INSERT INTO sessions(id,digest,actor,expires) VALUES(?,?,?,?)",
            (session, token_digest(credential), actor_id, time.time() + ttl),
        )
    return credential


def revalidate_actor(store, actor):
    with store.tenant_scope(actor.tenant), store.connect() as db:
        row = db.execute(
            "SELECT u.tenant,u.role FROM users u JOIN sessions s ON u.id=s.actor "
            "WHERE u.id=? AND u.enabled=1 AND s.id=? AND s.revoked=0 AND s.expires>?",
            (actor.id, actor.session, time.time()),
        ).fetchone()
    if row is None or (row["tenant"], row["role"]) != (actor.tenant, actor.role):
        raise Problem(401, "identity_changed_or_expired")
