"""Redaction and leakage checks."""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping
from typing import Any

MAX_STRING_LENGTH = 500
TRUNCATION_MARKER = "...[truncated]"
REDACTED = "[REDACTED]"
_SENSITIVE_KEY_STEMS = (
    "password",
    "passwd",
    "pwd",
    "token",
    "secret",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "private_key",
    "access_key",
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_ID_CARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_SK_KEY_RE = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{8,}", re.IGNORECASE)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=\-]{8,}", re.IGNORECASE)
_TRUSTED_HEX_ID_RE = re.compile(r"(?:[a-f0-9]{32}|[a-f0-9]{64})")


def _normalize_key(key: str) -> str:
    chars = [ch if ch.isalnum() else "_" for ch in key.lower()]
    normalized = "".join(chars).strip("_")
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized


def _is_sensitive_key(key: str) -> bool:
    normalized = _normalize_key(key)
    if not normalized:
        return False
    return any(stem in normalized for stem in _SENSITIVE_KEY_STEMS)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= len(TRUNCATION_MARKER):
        return text[:limit]
    return text[: limit - len(TRUNCATION_MARKER)] + TRUNCATION_MARKER


def _redact_text(text: str, limit: int = MAX_STRING_LENGTH) -> str:
    masked = _BEARER_RE.sub(f"Bearer {REDACTED}", text)
    masked = _SK_KEY_RE.sub("[API_KEY]", masked)
    masked = _ID_CARD_RE.sub("[ID_CARD]", masked)
    masked = _PHONE_RE.sub("[PHONE]", masked)
    masked = _EMAIL_RE.sub("[EMAIL]", masked)
    return _truncate(masked, limit)


def _redact(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return _redact_text(value, limit)
    if isinstance(value, Mapping):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            if isinstance(key, str) and _is_sensitive_key(key):
                result[key] = REDACTED
            else:
                result[key] = _redact(item, limit)
        return result
    if isinstance(value, list):
        return [_redact(item, limit) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact(item, limit) for item in value)
    if isinstance(value, bytes | bytearray):
        return REDACTED
    if value is None or isinstance(value, bool | int | float):
        return value
    return copy.deepcopy(value)


def redact(value: Any) -> Any:
    """Return a deep, redacted copy of ``value``.

    Mapping keys that look secret-bearing (password, token, secret, api_key,
    authorization, cookie, ...) have their whole value replaced with
    ``[REDACTED]``. Strings are masked for email, Chinese 11-digit mobile
    numbers, 18-character ID cards, ``sk-``-style API keys and ``Bearer``
    tokens, then truncated to at most ``MAX_STRING_LENGTH`` characters.
    """
    return _redact(value, MAX_STRING_LENGTH)


def _iter_strings(value: Any, path: str) -> Iterable[tuple[str, str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str):
                yield f"{path}.<key>", key
            yield from _iter_strings(item, f"{path}.{key}")
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            yield from _iter_strings(item, f"{path}[{index}]")


def _find_plaintext_tenant_id_fields(value: Any, path: str, issues: list[str]) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str):
                if key.lower() == "tenant_id":
                    issue = "plaintext_tenant_id_field"
                    if issue not in issues:
                        issues.append(issue)
                if _is_sensitive_key(key):
                    if not (isinstance(item, str) and item == REDACTED):
                        issue = f"sensitive_key_unredacted:{key}"
                        if issue not in issues:
                            issues.append(issue)
            _find_plaintext_tenant_id_fields(item, f"{path}.{key}", issues)
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            _find_plaintext_tenant_id_fields(item, f"{path}[{index}]", issues)


def _normalize_trusted_id_paths(
    trusted_id_paths: Iterable[str] | Mapping[str, Any] | None,
) -> dict[str, re.Pattern[str]]:
    if not trusted_id_paths:
        return {}
    if isinstance(trusted_id_paths, str):
        return {trusted_id_paths: _TRUSTED_HEX_ID_RE}
    resolved: dict[str, re.Pattern[str]] = {}
    if isinstance(trusted_id_paths, Mapping):
        for path, pattern in trusted_id_paths.items():
            if not isinstance(path, str) or not path:
                continue
            if isinstance(pattern, re.Pattern):
                if isinstance(pattern.pattern, str):
                    resolved[path] = pattern
            elif isinstance(pattern, str) and pattern:
                resolved[path] = re.compile(pattern)
        return resolved
    for path in trusted_id_paths:
        if isinstance(path, str) and path:
            resolved[path] = _TRUSTED_HEX_ID_RE
    return resolved


def check_leakage(
    candidate: Any,
    forbidden_substrings: Iterable[str] = (),
    trusted_id_paths: Iterable[str] | Mapping[str, Any] | None = None,
) -> list[str]:
    """Return a list of leakage issues found in ``candidate`` (empty if clean).

    Detects plaintext ``tenant_id`` fields, unredacted sensitive-key values,
    email / Chinese mobile / ID-card / ``sk-`` key / ``Bearer`` token patterns,
    and any caller-supplied forbidden substrings.

    ``trusted_id_paths`` is an optional field-level exemption for server-side
    identifiers: a mapping of exact JSON path to format regex, or an iterable
    of exact JSON paths using the default 32-char lowercase hex ID / 64-char
    lowercase hex digest formats. Only when the path matches exactly and the
    entire value matches the format do the ``phone_leak`` and ``id_card_leak``
    rules skip that leaf; email, ``sk-``, ``Bearer``, forbidden substrings and
    structural checks still run. With no exemption the default stays strict.
    """
    issues: list[str] = []
    _find_plaintext_tenant_id_fields(candidate, "$", issues)
    forbidden = [str(item) for item in (forbidden_substrings or ()) if item is not None]
    forbidden = [item for item in forbidden if item]
    trusted = _normalize_trusted_id_paths(trusted_id_paths)
    for path, text in _iter_strings(candidate, "$"):
        pattern = trusted.get(path)
        trusted_identifier = pattern is not None and pattern.fullmatch(text) is not None
        if _EMAIL_RE.search(text):
            issue = f"email_leak:{path}"
            if issue not in issues:
                issues.append(issue)
        if not trusted_identifier and _ID_CARD_RE.search(text):
            issue = f"id_card_leak:{path}"
            if issue not in issues:
                issues.append(issue)
        if not trusted_identifier and _PHONE_RE.search(text):
            issue = f"phone_leak:{path}"
            if issue not in issues:
                issues.append(issue)
        if _SK_KEY_RE.search(text):
            issue = f"api_key_leak:{path}"
            if issue not in issues:
                issues.append(issue)
        if _BEARER_RE.search(text):
            issue = f"bearer_token_leak:{path}"
            if issue not in issues:
                issues.append(issue)
        lowered = text.lower()
        for item in forbidden:
            if item.lower() in lowered:
                issue = f"forbidden_substring:{item}"
                if issue not in issues:
                    issues.append(issue)
    return issues
