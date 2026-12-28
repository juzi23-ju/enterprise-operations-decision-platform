"""HTTP client for the enterprise harness sidecar (Aegis API + bearer auth)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

import httpx

_MAX_ERROR_MESSAGE = 200


class HarnessClientError(RuntimeError):
    """Structured HTTP/transport error; never includes the bearer token."""

    def __init__(self, status: int, code: str, message: str) -> None:
        self.status = status
        self.code = code
        self.message = message
        super().__init__(f"Harness request failed (HTTP {status}): {code}: {message}")


class HarnessClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        timeout: float = 30,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not isinstance(token, str) or not token.strip():
            raise ValueError("token is required for HarnessClient")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url is required for HarnessClient")
        self.base_url = base_url.strip().rstrip("/")
        self._token = token.strip()
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def __repr__(self) -> str:
        return f"HarnessClient(base_url={self.base_url!r}, token_configured=True)"

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> HarnessClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _scrub(self, text: str) -> str:
        if self._token and self._token in text:
            return text.replace(self._token, "***")
        return text

    def _headers(self, *, accept: str = "application/json") -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}", "Accept": accept}

    def _error_from_response(self, response: httpx.Response) -> HarnessClientError:
        code = "http_error"
        message = ""
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                code = str(error.get("code") or code)
                message = str(error.get("message") or error.get("detail") or "")
            elif isinstance(error, str) and error:
                code = error
                message = str(body.get("message") or body.get("detail") or "")
            else:
                code = str(body.get("code") or body.get("detail") or code)
                message = str(body.get("message") or "")
        if not message:
            try:
                text = response.text
            except (httpx.ResponseNotRead, TypeError):
                text = ""
            message = text
        message = self._scrub(message)[:_MAX_ERROR_MESSAGE]
        return HarnessClientError(response.status_code, self._scrub(code)[:100], message)

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        params: dict | None = None,
    ) -> dict:
        try:
            response = self._client.request(
                method, path, json=json_body, params=params, headers=self._headers()
            )
        except httpx.HTTPError as exc:
            raise HarnessClientError(0, "transport_error", type(exc).__name__) from None
        if response.status_code >= 400:
            raise self._error_from_response(response)
        if not response.content:
            return {}
        try:
            data = response.json()
        except ValueError:
            raise HarnessClientError(
                response.status_code, "invalid_response", "Response body was not valid JSON"
            ) from None
        return data if isinstance(data, dict) else {"data": data}

    @staticmethod
    def _run_path(run_id: str) -> str:
        return f"/runs/{quote(str(run_id), safe='')}"

    def submit(
        self,
        message: str,
        *,
        idempotency_key: str,
        permissions: list[str] | None = None,
        tenant_id: str | None = None,
        policy: dict | None = None,
        run_key: str | None = None,
        actor_id: str | None = None,
    ) -> dict:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        if not isinstance(idempotency_key, str) or not idempotency_key.strip():
            raise ValueError("idempotency_key is required")
        input_value: dict[str, Any] = {"message": message}
        if permissions is not None:
            input_value["permissions"] = list(permissions)
        if tenant_id is not None:
            input_value["tenant_id"] = tenant_id
        if actor_id is not None:
            input_value["actor_id"] = actor_id
        if policy is not None:
            input_value["policy"] = policy
        if run_key is not None:
            input_value["run_key"] = run_key
        return self._request(
            "POST",
            "/runs",
            json_body={"input": input_value, "idempotency_key": idempotency_key},
        )

    def get_run(self, run_id: str) -> dict:
        return self._request("GET", self._run_path(run_id))

    def cancel(self, run_id: str) -> dict:
        return self._request("POST", f"{self._run_path(run_id)}/cancel")

    def stream_events(self, run_id: str, after: int | None = None) -> Iterator[dict]:
        params = None if after is None else {"after": after}
        headers = self._headers(accept="text/event-stream")
        try:
            with self._client.stream(
                "GET", f"{self._run_path(run_id)}/events", params=params, headers=headers
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    raise self._error_from_response(response)
                yield from self._iter_sse(response.iter_lines())
        except httpx.HTTPError as exc:
            raise HarnessClientError(0, "transport_error", type(exc).__name__) from None

    @staticmethod
    def _parse_data(raw: str) -> Any:
        if not raw:
            return None
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return raw

    @classmethod
    def _iter_sse(cls, lines: Iterator[str]) -> Iterator[dict]:
        seq: Any = None
        event_type = "message"
        data_lines: list[str] = []

        def dispatch() -> dict:
            return {
                "seq": seq,
                "type": event_type,
                "data": cls._parse_data("\n".join(data_lines)),
            }

        for raw_line in lines:
            line = raw_line.rstrip("\r")
            if line == "":
                if data_lines or seq is not None:
                    yield dispatch()
                seq = None
                event_type = "message"
                data_lines = []
                continue
            if line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if field == "id":
                try:
                    seq = int(value)
                except ValueError:
                    seq = value
            elif field == "event":
                event_type = value or "message"
            elif field == "data":
                data_lines.append(value)
        if data_lines or seq is not None:
            yield dispatch()
