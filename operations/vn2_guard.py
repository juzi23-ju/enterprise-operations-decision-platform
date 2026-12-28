"""VN2 as-of, scope and tenant guard. Every check fails closed.

The actor and the dataset scope are trusted server-side values: ``actor`` must be
an existing authenticated ``Actor`` and ``dataset_scope`` must be a server-built
``DatasetScope``. Plain mappings or strings coming from a client request are
never interpreted as identity or authorization.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

from operations.security import Actor, Problem

ALLOWED_DATASETS = frozenset({"history"})
HISTORY_FIRST_WEEK = 1
HISTORY_LAST_WEEK = 157
MAX_AUDIT_ENTRIES = 4096
FORBIDDEN_SCOPE_FRAGMENTS = ("sealed", "eval", "official")


@dataclass(frozen=True)
class DatasetScope:
    """Server-owned description of the dataset a repository may serve."""

    dataset: str = "history"
    tenant: str = ""
    max_week: int = HISTORY_LAST_WEEK
    sealed_ranges: tuple[tuple[int, int], ...] = ()


class AccessAudit:
    """Metadata-only in-memory audit log. It never stores sales or demand values."""

    def __init__(self, maxlen: int = MAX_AUDIT_ENTRIES):
        self._lock = threading.Lock()
        self._entries: deque[dict] = deque(maxlen=maxlen)

    def record(self, entry: dict) -> None:
        with self._lock:
            self._entries.append(dict(entry))

    def entries(self) -> tuple[dict, ...]:
        with self._lock:
            return tuple(dict(entry) for entry in self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_DEFAULT_AUDIT = AccessAudit()


def default_audit() -> AccessAudit:
    return _DEFAULT_AUDIT


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _safe_int(value) -> int | None:
    return value if _is_int(value) else None


def _safe_text(value, limit: int = 64) -> str | None:
    if isinstance(value, str) and len(value) <= limit:
        return value
    return None


def _emit(audit, entry: dict) -> None:
    record = {
        "actor_id": _safe_text(entry.get("actor_id")),
        "actor_role": _safe_text(entry.get("actor_role")),
        "actor_tenant": _safe_text(entry.get("actor_tenant")),
        "dataset": _safe_text(entry.get("dataset")),
        "scope_tenant": _safe_text(entry.get("scope_tenant")),
        "week_from": _safe_int(entry.get("week_from")),
        "week_to": _safe_int(entry.get("week_to")),
        "as_of_week": _safe_int(entry.get("as_of_week")),
        "decision": entry.get("decision"),
        "code": entry.get("code"),
        "recorded_at": round(time.time(), 3),
    }
    sink = audit if audit is not None else _DEFAULT_AUDIT
    if hasattr(sink, "record"):
        sink.record(record)
    elif hasattr(sink, "append"):
        sink.append(record)
    elif callable(sink):
        sink(record)


def _deny(code: str, status: int, *, audit_entry: dict, audit, detail: str = "") -> None:
    entry = dict(audit_entry)
    entry["decision"] = "deny"
    entry["code"] = code
    _emit(audit, entry)
    raise Problem(status, code)


def _extract_range(requested_range):
    if isinstance(requested_range, (tuple, list)) and len(requested_range) == 2:
        return requested_range[0], requested_range[1], True
    return None, None, False


def validate_access(
    actor,
    dataset_scope,
    requested_range,
    as_of_week,
    *,
    audit=None,
) -> None:
    """Validate read access; return ``None`` when allowed, otherwise raise ``Problem``.

    Denials and allows are audited with metadata only (no returned or requested
    business values), so the audit trail can never leak demand or sales content.
    """
    base = {
        "actor_id": getattr(actor, "id", None) if isinstance(actor, Actor) else None,
        "actor_role": getattr(actor, "role", None) if isinstance(actor, Actor) else None,
        "actor_tenant": getattr(actor, "tenant", None) if isinstance(actor, Actor) else None,
        "dataset": getattr(dataset_scope, "dataset", None)
        if isinstance(dataset_scope, DatasetScope)
        else None,
        "scope_tenant": getattr(dataset_scope, "tenant", None)
        if isinstance(dataset_scope, DatasetScope)
        else None,
        "as_of_week": as_of_week,
    }
    week_from, week_to, range_shape_ok = _extract_range(requested_range)
    base["week_from"] = week_from
    base["week_to"] = week_to

    # 1. Trusted actor only. Client-declared dicts/strings never authenticate.
    if not isinstance(actor, Actor) or not actor.id or not actor.tenant:
        _deny("untrusted_actor_context", 403, audit_entry=base, audit=audit)
    if not isinstance(actor.id, str) or not isinstance(actor.tenant, str):
        _deny("untrusted_actor_context", 403, audit_entry=base, audit=audit)

    # 2. Trusted dataset scope only; sealed/eval scopes are always refused.
    if not isinstance(dataset_scope, DatasetScope):
        _deny("untrusted_dataset_scope", 403, audit_entry=base, audit=audit)
    dataset_name = dataset_scope.dataset
    if not isinstance(dataset_name, str) or not dataset_name:
        _deny("untrusted_dataset_scope", 403, audit_entry=base, audit=audit)
    lowered = dataset_name.lower()
    if dataset_name not in ALLOWED_DATASETS or any(
        fragment in lowered for fragment in FORBIDDEN_SCOPE_FRAGMENTS
    ):
        _deny("sealed_or_unknown_scope_forbidden", 403, audit_entry=base, audit=audit)

    if not isinstance(dataset_scope.tenant, str) or not dataset_scope.tenant:
        _deny("untrusted_dataset_scope", 403, audit_entry=base, audit=audit)

    # 3. Tenant scope: the trusted actor must belong to the scope's tenant.
    if actor.tenant != dataset_scope.tenant:
        _deny("cross_tenant_forbidden", 403, audit_entry=base, audit=audit)

    max_week = dataset_scope.max_week
    if not _is_int(max_week) or not HISTORY_FIRST_WEEK <= max_week <= HISTORY_LAST_WEEK:
        _deny("untrusted_dataset_scope", 403, audit_entry=base, audit=audit)

    sealed_ranges = dataset_scope.sealed_ranges
    if not isinstance(sealed_ranges, tuple):
        _deny("untrusted_dataset_scope", 403, audit_entry=base, audit=audit)
    for sealed in sealed_ranges:
        if (
            not isinstance(sealed, tuple)
            or len(sealed) != 2
            or not _is_int(sealed[0])
            or not _is_int(sealed[1])
            or sealed[0] > sealed[1]
        ):
            _deny("untrusted_dataset_scope", 403, audit_entry=base, audit=audit)

    # 4. as_of_week must be a finite, known historical business week.
    if not _is_int(as_of_week) or not HISTORY_FIRST_WEEK <= as_of_week <= max_week:
        _deny("invalid_as_of_week", 422, audit_entry=base, audit=audit)

    # 5. Requested range must be bounded, ordered and inside the known history.
    if not range_shape_ok:
        _deny("invalid_week_range", 422, audit_entry=base, audit=audit)
    if not _is_int(week_from) or not _is_int(week_to):
        _deny("invalid_week_range", 422, audit_entry=base, audit=audit)
    if week_from < HISTORY_FIRST_WEEK or week_to < HISTORY_FIRST_WEEK:
        _deny("invalid_week_range", 422, audit_entry=base, audit=audit)
    if week_from > week_to:
        _deny("invalid_week_range", 422, audit_entry=base, audit=audit)
    if week_to - week_from + 1 > HISTORY_LAST_WEEK:
        _deny("invalid_week_range", 422, audit_entry=base, audit=audit)
    if week_to > max_week:
        _deny("week_out_of_bounds", 422, audit_entry=base, audit=audit)

    if any(
        week_from <= sealed_to and week_to >= sealed_from
        for sealed_from, sealed_to in sealed_ranges
    ):
        _deny("sealed_week_forbidden", 403, audit_entry=base, audit=audit)

    # 6. As-of boundary: the future is never readable, including as_of+1.
    if week_to > as_of_week:
        _deny("future_week_forbidden", 403, audit_entry=base, audit=audit)

    _emit(audit, dict(base, decision="allow", code="ok"))
