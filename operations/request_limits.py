"""Bound request bodies and JSON nesting before routing."""

from __future__ import annotations

from fastapi.responses import JSONResponse

MAX_REQUEST_BYTES = 1024 * 1024  # 1 MiB
MAX_JSON_DEPTH = 32
MAX_JSON_NODES = 10_000
MAX_JSON_STRUCTURAL_TOKENS = 20_000


class BodyTooLarge(Exception):
    pass


class JSONLimitError(ValueError):
    pass


async def read_bounded_receive(receive, max_bytes=MAX_REQUEST_BYTES) -> bytes:
    """Read an ASGI HTTP body stream, raising as soon as max_bytes is exceeded."""
    chunks = []
    total = 0
    while True:
        message = await receive()
        message_type = message.get("type")
        if message_type == "http.disconnect":
            break
        if message_type != "http.request":
            continue
        chunk = message.get("body", b"")
        total += len(chunk)
        if total > max_bytes:
            raise BodyTooLarge()
        chunks.append(chunk)
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


def prescan_json_limits(
    raw: bytes,
    *,
    max_depth=MAX_JSON_DEPTH,
    max_tokens=MAX_JSON_STRUCTURAL_TOKENS,
) -> None:
    """Iteratively bound nesting and structural size before json.loads recursion."""
    depth = 0
    tokens = 0
    in_string = False
    escaped = False
    for byte in raw:
        if in_string:
            if escaped:
                escaped = False
            elif byte == 0x5C:  # backslash
                escaped = True
            elif byte == 0x22:  # quote
                in_string = False
            continue
        if byte == 0x22:
            in_string = True
            continue
        if byte in (0x7B, 0x5B):  # { [
            depth += 1
            tokens += 1
            if depth > max_depth:
                raise JSONLimitError("json_depth_exceeded")
        elif byte in (0x7D, 0x5D):  # } ]
            depth -= 1
            tokens += 1
        elif byte in (0x2C, 0x3A):  # , :
            tokens += 1
        if tokens > max_tokens:
            raise JSONLimitError("json_node_budget_exceeded")


def _is_json_content_type(content_type: str | None) -> bool:
    if not content_type:
        return False
    media_type = content_type.split(";", 1)[0].strip().lower()
    return media_type == "application/json" or media_type.endswith("+json")


def _header(scope, name: bytes) -> str | None:
    for header_name, header_value in scope.get("headers", []):
        if header_name.lower() == name:
            return header_value.decode("latin-1")
    return None


class RequestBodyLimitMiddleware:
    """ASGI middleware applying one body cap and JSON budget to every request."""

    def __init__(self, app, max_bytes=MAX_REQUEST_BYTES):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") in ("GET", "HEAD", "OPTIONS"):
            await self.app(scope, receive, send)
            return

        content_length = _header(scope, b"content-length")
        if content_length is not None and content_length.isascii() and content_length.isdigit():
            if int(content_length) > self.max_bytes:
                response = JSONResponse({"detail": "request_body_too_large"}, status_code=413)
                await response(scope, receive, send)
                return

        try:
            body = await read_bounded_receive(receive, self.max_bytes)
        except BodyTooLarge:
            response = JSONResponse({"detail": "request_body_too_large"}, status_code=413)
            await response(scope, receive, send)
            return

        if _is_json_content_type(_header(scope, b"content-type")):
            try:
                prescan_json_limits(body)
            except JSONLimitError:
                response = JSONResponse({"detail": "invalid_request"}, status_code=400)
                await response(scope, receive, send)
                return

        delivered = False

        async def replay_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)
