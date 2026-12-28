"""Tenant-scoped Aegis HTTP bridge. External runner wiring remains explicit."""

import os

from operations.harness_client import HarnessClient, HarnessClientError
from operations.security import Problem, reject_secrets
from operations.storage import digest, uid


class HarnessBridge:
    def __init__(self, store, url=None, token=None, transport=None):
        self.store = store
        self.url = url if url is not None else os.getenv("HARNESS_SIDECAR_URL", "")
        self._token = token if token is not None else os.getenv("HARNESS_SIDECAR_TOKEN", "")
        self.transport = transport

    @property
    def configured(self):
        return bool(self.url and self._token)

    def _client(self):
        if not self.configured:
            raise Problem(503, "harness_not_configured")
        from urllib.parse import urlparse

        url = urlparse(self.url)
        if url.scheme != "https" and not (
            url.scheme == "http" and url.hostname in ("127.0.0.1", "localhost")
        ):
            raise Problem(503, "harness_endpoint_requires_tls")
        return HarnessClient(self.url, self._token, transport=self.transport)

    def submit(self, actor, request):
        reject_secrets(request.message)
        identity = digest(request.model_dump())
        with self.store.connect(write=True) as db:
            prior = db.execute(
                "SELECT * FROM harness_links WHERE tenant=? AND actor=? AND idem=?",
                (actor.tenant, actor.id, request.idempotency_key),
            ).fetchone()
            if prior:
                if prior["digest"] != identity:
                    raise Problem(409, "idempotency_conflict")
                return {"id": prior["id"], "external": True}
            try:
                client = self._client()
                try:
                    remote = client.submit(
                        request.message,
                        idempotency_key=digest(
                            {
                                "tenant": actor.tenant,
                                "actor": actor.id,
                                "key": request.idempotency_key,
                            }
                        ),
                        permissions=["platform:read"],
                        tenant_id=actor.tenant,
                        actor_id=actor.id,
                        policy={"read_only": True, **request.budget.model_dump()},
                    )
                finally:
                    client.close()
            except HarnessClientError:
                raise Problem(503, "harness_request_failed") from None
            remote_id = remote.get("run_id") or remote.get("id")
            if not isinstance(remote_id, str) or not remote_id:
                raise Problem(503, "harness_invalid_response")
            local = uid()
            db.execute(
                "INSERT INTO harness_links VALUES(?,?,?,?,?,?)",
                (local, actor.tenant, actor.id, remote_id, request.idempotency_key, identity),
            )
            self.store.audit(db, actor, "harness_submitted_read_only", local)
        return {"id": local, "external": True}

    def _remote(self, actor, local):
        with self.store.connect() as db:
            row = db.execute(
                "SELECT remote FROM harness_links WHERE id=? AND tenant=? AND actor=?",
                (local, actor.tenant, actor.id),
            ).fetchone()
        if row is None:
            raise Problem(404, "harness_run_not_found")
        return row["remote"]

    def get(self, actor, local, cancel=False):
        remote = self._remote(actor, local)
        client = self._client()
        try:
            value = client.cancel(remote) if cancel else client.get_run(remote)
            # Do not forward arbitrary remote input/results/errors (may contain secrets).
            status = value.get("status", "unknown")
            if status not in {"queued", "running", "succeeded", "failed", "cancelled", "unknown"}:
                status = "unknown"
            return {
                "id": local,
                "external": True,
                "status": status,
            }
        except HarnessClientError:
            raise Problem(503, "harness_request_failed") from None
        finally:
            client.close()

    def events(self, actor, local, after=0):
        remote = self._remote(actor, local)
        client = self._client()
        try:
            for event in client.stream_events(remote, after=after):
                seq = event.get("seq")
                if not isinstance(seq, int) or seq < 0:
                    continue
                kind = event.get("type")
                # Real Aegis service names lifecycle events run.queued/run.succeeded.
                # Keep support for legacy unprefixed envelopes without forwarding payloads.
                if isinstance(kind, str) and kind.startswith("run."):
                    kind = kind[4:]
                allowed = {"queued", "running", "succeeded", "failed", "cancelled", "unknown"}
                if kind in allowed:
                    yield {"seq": seq, "kind": kind, "payload": {"id": local, "status": kind}}
        except HarnessClientError:
            raise Problem(503, "harness_stream_failed") from None
        finally:
            client.close()
