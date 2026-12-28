"""Aegis is the primary scheduler; the platform keeps authorization and read-only execution."""

import json
import os
import threading
import time
from urllib.parse import quote, urlparse

import httpx

from operations.runtime import TERMINAL
from operations.security import Actor, Problem, revalidate_actor
from operations.storage import digest, dump

PROTOCOL = "operations-aegis/1"
REMOTE_TERMINAL = {"succeeded", "failed", "cancelled", "unknown"}


def loopback_base(value):
    parsed = urlparse(value)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost"}
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise Problem(503, "harness_requires_fixed_loopback_endpoint")
    return value.rstrip("/")


class AegisCoordinator:
    def __init__(self, store, runtime, url=None, token=None, transport=None):
        self.store = store
        self.runtime = runtime
        self.url = url if url is not None else os.getenv("HARNESS_SIDECAR_URL", "")
        self._token = token if token is not None else os.getenv("HARNESS_SIDECAR_TOKEN", "")
        self.transport = transport
        self._pool_lock = threading.Lock()
        self._json_client = None

    def close(self):
        with self._pool_lock:
            if self._json_client is not None:
                self._json_client.close()
        self.runtime.close()

    def _client(self, timeout=5):
        if not self.url or not self._token:
            raise Problem(503, "primary_harness_not_configured")
        return httpx.Client(
            base_url=loopback_base(self.url),
            headers={"Authorization": "Bearer " + self._token},
            transport=self.transport,
            trust_env=False,
            follow_redirects=False,
            timeout=timeout,
        )

    def _request(self, method, path, body=None):
        try:
            # One thread-safe pool per coordinator. SSE owns its separate stream client.
            with self._pool_lock:
                if self._json_client is None:
                    self._json_client = self._client()
                client = self._json_client
            response = client.request(method, path, json=body)
            if response.status_code >= 400:
                raise Problem(503, "primary_harness_request_failed")
            value = response.json()
            if not isinstance(value, dict):
                raise ValueError()
            return value
        except Problem:
            raise
        except Exception:
            raise Problem(503, "primary_harness_unavailable") from None

    def ready(self):
        metadata = self._request("GET", "/platform/metadata")
        if (
            metadata.get("protocol") != PROTOCOL
            or metadata.get("runner") != "platform_read_only"
            or metadata.get("auth_required") is not True
        ):
            raise Problem(503, "incompatible_or_unauthenticated_harness")
        return metadata

    @staticmethod
    def key(run, actor):
        return digest({"run": run, "tenant": actor.tenant, "actor": actor.id, "protocol": PROTOCOL})

    def submit(self, actor, request):
        # A repeated user request never redispatches an already allocated platform run.
        with self.store.connect() as db:
            existing = db.execute(
                "SELECT id FROM runs WHERE tenant=? AND actor=? AND idem=?",
                (actor.tenant, actor.id, request.idempotency_key),
            ).fetchone()
        if existing:
            row = self.runtime.submit(actor, request, start=False)
            return self.read(actor, row["id"])
        self.ready()  # Verify protocol/auth before allocating a run. Never fall back.
        if request.conversation_id:
            with self.store.connect() as db:
                pending = db.execute(
                    "SELECT r.id FROM runs r JOIN dispatch_jobs j ON j.run=r.id "
                    "WHERE r.conversation=? AND r.tenant=? AND r.actor=? "
                    "AND j.state IN ('reserved','submitted','running','computed','stopping')",
                    (request.conversation_id, actor.tenant, actor.id),
                ).fetchall()
            for prior in pending:
                self.read(actor, prior["id"])
        row = self.runtime.submit(actor, request, start=False)
        with self.store.connect(write=True) as db:
            created = db.execute(
                "INSERT OR IGNORE INTO dispatch_jobs(run,tenant,actor,session,expected_key,"
                "state,created) "
                "VALUES(?,?,?,?,?,'reserved',?)",
                (
                    row["id"],
                    actor.tenant,
                    actor.id,
                    actor.session,
                    self.key(row["id"], actor),
                    time.time(),
                ),
            ).rowcount
        if not created:
            return row
        try:
            remote = self._request(
                "POST",
                "/runs",
                {
                    "input": {"platform_run_id": row["id"]},
                    "idempotency_key": self.key(row["id"], actor),
                },
            )
            if not isinstance(remote.get("id"), str) or not remote["id"]:
                raise Problem(503, "invalid_harness_run_id")
            with self.store.connect(write=True) as db:
                job = db.execute(
                    "SELECT remote FROM dispatch_jobs WHERE run=?", (row["id"],)
                ).fetchone()
                if job["remote"] and job["remote"] != remote["id"]:
                    raise Problem(409, "harness_binding_conflict")
                db.execute(
                    "UPDATE dispatch_jobs SET remote=?,state=CASE WHEN state='reserved' THEN "
                    "'submitted' ELSE state END WHERE run=?",
                    (remote["id"], row["id"]),
                )
                self.store.audit(
                    db,
                    actor,
                    "aegis_dispatched",
                    row["id"],
                    {"trace_id": row["id"], "harness_run_id": remote["id"]},
                )
        except Problem:
            with self.store.connect(write=True) as db:
                db.execute(
                    "UPDATE dispatch_jobs SET state='dispatch_unknown' WHERE run=?", (row["id"],)
                )
                db.execute(
                    "UPDATE runs SET status='interrupted',result=?,updated=? "
                    "WHERE id=? AND tenant=?",
                    (
                        dump(
                            {"error": "harness_dispatch_uncertain", "answer": "", "citations": []}
                        ),
                        time.time(),
                        row["id"],
                        actor.tenant,
                    ),
                )
            # The request might have reached Aegis. Do not retry or execute locally.
        return self.read(actor, row["id"])

    def job(self, run):
        with self.store.connect() as db:
            row = db.execute("SELECT * FROM dispatch_jobs WHERE run=?", (run,)).fetchone()
        if row is None:
            raise Problem(404, "harness_job_not_found")
        return dict(row)

    def actor_for(self, job):
        with self.store.connect() as db:
            user = db.execute(
                "SELECT tenant,role FROM users WHERE id=?", (job["actor"],)
            ).fetchone()
        if user is None or user["tenant"] != job["tenant"]:
            raise Problem(401, "harness_identity_invalid")
        actor = Actor(job["actor"], job["tenant"], user["role"], job["session"])
        revalidate_actor(self.store, actor)
        return actor

    def bind(self, run, remote_id, require_running=False):
        job = self.job(run)
        if job["remote"] and job["remote"] != remote_id:
            raise Problem(403, "harness_remote_binding_mismatch")
        record = self._request("GET", "/runs/" + quote(remote_id, safe=""))
        if (
            record.get("id") != remote_id
            or record.get("input") != {"platform_run_id": run}
            or record.get("idempotency_key") != job["expected_key"]
        ):
            raise Problem(403, "harness_remote_record_mismatch")
        if require_running and record.get("status") != "running":
            raise Problem(409, "harness_remote_not_running")
        with self.store.connect(write=True) as db:
            prior = db.execute("SELECT remote FROM dispatch_jobs WHERE run=?", (run,)).fetchone()
            if prior["remote"] and prior["remote"] != remote_id:
                raise Problem(403, "harness_remote_binding_mismatch")
            db.execute("UPDATE dispatch_jobs SET remote=? WHERE run=?", (remote_id, run))
        return self.actor_for(job)

    def execute(self, run, remote_id):
        actor = self.bind(run, remote_id, require_running=True)
        with self.store.connect(write=True) as db:
            job = db.execute("SELECT state FROM dispatch_jobs WHERE run=?", (run,)).fetchone()
            row = db.execute(
                "SELECT * FROM runs WHERE id=? AND tenant=? AND actor=?",
                (run, actor.tenant, actor.id),
            ).fetchone()
            if job["state"] in {"running", "stopping"} or row["status"] == "running":
                raise Problem(409, "harness_execution_already_running")
            claimed = False
            if row["status"] == "queued":
                claimed = db.execute(
                    "UPDATE dispatch_jobs SET state='running' WHERE run=? AND remote=? "
                    "AND state IN ('reserved','submitted')",
                    (run, remote_id),
                ).rowcount
                if not claimed:
                    raise Problem(409, "harness_execution_not_claimable")
        if claimed:
            self.runtime.execute(actor, run)  # Synchronous; there is no second queue.
        row = self.store.run(actor, run)
        if claimed:
            with self.store.connect(write=True) as db:
                row = dict(
                    db.execute(
                        "SELECT * FROM runs WHERE id=? AND tenant=? AND actor=?",
                        (run, actor.tenant, actor.id),
                    ).fetchone()
                )
                db.execute(
                    "UPDATE dispatch_jobs SET state=CASE WHEN state='stopping' THEN ? "
                    "ELSE 'computed' END WHERE run=? AND state IN ('running','stopping')",
                    (row["status"], run),
                )
        return {"status": row["status"], "usage": json.loads(row["usage"])}

    def progress(self, run, remote_id, after=0):
        job = self.job(run)
        if job["remote"] is None:
            self.bind(run, remote_id)
            job = self.job(run)
        if job["remote"] != remote_id:
            raise Problem(403, "harness_remote_binding_mismatch")
        # No original messages, tool results, model keys or session credentials cross this boundary.
        actor = self.actor_for(job)
        return {
            "events": [
                {"seq": event["seq"], "kind": event["kind"]}
                for event in self.store.events(actor, run, after)
            ],
            "status": self.store.run(actor, run)["status"],
        }

    def internal_cancel(self, run, remote_id):
        job = self.job(run)
        if job["remote"] != remote_id:
            raise Problem(403, "harness_remote_binding_mismatch")
        actor = self.actor_for(job)
        return {"status": self.runtime.cancel(actor, run)["status"]}

    def _settle(self, actor, row, remote_status):
        # Re-read after remote I/O, but only terminal settlement needs a writer.
        with self.store.connect(write=remote_status in REMOTE_TERMINAL) as db:
            current = db.execute(
                "SELECT * FROM runs WHERE id=? AND tenant=? AND actor=?",
                (row["id"], actor.tenant, actor.id),
            ).fetchone()
            if current is None:
                raise Problem(404, "run_not_found")
            row = dict(current)
            settled = self._effective(row, remote_status)
            if remote_status in REMOTE_TERMINAL:
                job = db.execute(
                    "SELECT state FROM dispatch_jobs WHERE run=?", (row["id"],)
                ).fetchone()
                stopping = job["state"] in {"running", "stopping"}
                db.execute(
                    "UPDATE runs SET status=?,result=?,cancel=CASE WHEN ? THEN 1 ELSE cancel END,"
                    "updated=? WHERE id=? AND tenant=? AND actor=?",
                    (
                        settled["status"],
                        settled["result"],
                        remote_status in {"cancelled", "unknown", "failed"},
                        time.time(),
                        row["id"],
                        actor.tenant,
                        actor.id,
                    ),
                )
                db.execute(
                    "UPDATE dispatch_jobs SET state=? WHERE run=?",
                    ("stopping" if stopping else settled["status"], row["id"]),
                )
            return settled

    @staticmethod
    def _effective(row, remote_status):
        local = row["status"]
        if remote_status == "succeeded":
            if local not in TERMINAL:
                raise Problem(503, "harness_result_not_computed")
            effective = local
        elif remote_status == "cancelled":
            effective = "cancelled"
        elif remote_status == "unknown":
            effective = "interrupted"
        elif remote_status == "failed":
            effective = local if local in {"failed", "budget_exceeded", "interrupted"} else "failed"
        elif remote_status in {"queued", "running"}:
            effective = "interrupted" if local == "interrupted" else remote_status
        else:
            raise Problem(503, "unexpected_harness_state")
        result = row["result"]
        if remote_status in {"cancelled", "unknown", "failed"} and local not in {
            "failed",
            "budget_exceeded",
        }:
            result = dump({"error": "harness_" + remote_status, "answer": "", "citations": []})
        return {**row, "status": effective, "result": result, "execution_engine": "aegis"}

    def read(self, actor, run):
        row = self.store.run(actor, run)
        with self.store.connect() as db:
            job = db.execute("SELECT * FROM dispatch_jobs WHERE run=?", (run,)).fetchone()
        if job is None:
            return {**row, "execution_engine": "legacy_local"}
        if job["state"] == "dispatch_unknown" or not job["remote"]:
            return {**row, "execution_engine": "aegis"}
        remote = self._request("GET", "/runs/" + quote(job["remote"], safe=""))
        return self._settle(actor, row, remote.get("status"))

    def cancel(self, actor, run):
        self.store.run(actor, run)
        job = self.job(run)
        if not job["remote"]:
            raise Problem(409, "harness_dispatch_uncertain")
        self._request("POST", "/runs/" + quote(job["remote"], safe="") + "/cancel")
        return self.read(actor, run)

    def open_events(self, actor, run, after):
        self.store.run(actor, run)
        job = self.job(run)
        if not job["remote"]:
            raise Problem(409, "harness_dispatch_uncertain")
        client = self._client(timeout=httpx.Timeout(15, connect=3))
        try:
            request = client.build_request(
                "GET", "/runs/" + quote(job["remote"], safe="") + "/events", params={"after": after}
            )
            response = client.send(request, stream=True)
            if response.status_code >= 400:
                status = (
                    410
                    if response.status_code == 410
                    else 422
                    if response.status_code in {400, 422}
                    else 503
                )
                response.close()
                raise Problem(status, "harness_event_cursor_or_stream_failed")
        except Problem:
            client.close()
            raise
        except Exception:
            client.close()
            raise Problem(503, "harness_stream_unavailable") from None

        def iterator():
            frame = {}
            try:
                for line in response.iter_lines():
                    revalidate_actor(self.store, actor)
                    if line.startswith(":"):
                        yield {"heartbeat": True}
                    elif not line and frame:
                        if "id" in frame and "event" in frame:
                            yield self._event(actor, run, frame)
                        frame = {}
                    elif line.startswith(("id:", "event:", "data:")):
                        key, value = line.split(":", 1)
                        frame[key] = value.lstrip()
            finally:
                response.close()
                client.close()

        return iterator()

    def _event(self, actor, run, frame):
        seq = int(frame["id"])
        kind = frame["event"]
        data = json.loads(frame.get("data", "{}"))
        if kind == "platform.tool_result":
            payload = data.get("payload", {})
            if payload.get("platform_run_id") != run:
                raise Problem(503, "harness_event_binding_mismatch")
            with self.store.connect() as db:
                row = db.execute(
                    "SELECT payload FROM events WHERE tenant=? AND run=? AND seq=? "
                    "AND kind='tool_result'",
                    (actor.tenant, run, payload.get("local_seq")),
                ).fetchone()
            if not row:
                raise Problem(503, "harness_observation_missing")
            return {"seq": seq, "kind": "tool_result", "payload": json.loads(row["payload"])}
        if kind in {"run.queued", "run.running"}:
            return {"seq": seq, "kind": kind[4:], "payload": {"execution_engine": "aegis"}}
        if kind in {"run.succeeded", "run.failed", "run.cancelled", "run.unknown"}:
            row = self._settle(actor, self.store.run(actor, run), kind[4:])
            return {
                "seq": seq,
                "kind": row["status"],
                "payload": {
                    "result": json.loads(row["result"] or "{}"),
                    "usage": json.loads(row["usage"]),
                    "execution_engine": "aegis",
                },
            }
        return {"heartbeat": True}
