"""Generic platform app factory. No inherited business routes are mounted."""

import asyncio
import json
import os
import secrets
import sqlite3
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from operations import model_connections, providers
from operations.dispatch import AegisCoordinator
from operations.feedback import Feedback
from operations.governance import Governance
from operations.harness import HarnessBridge
from operations.knowledge import Knowledge
from operations.maintenance import data_directory
from operations.order_cases import CaseAction, CaseDraft, CasePreview, OrderCases
from operations.postgres_store import store_from_environment
from operations.procurement import (
    ProcurementDomain,
    ProcurementOptions,
    ProcurementSupplierList,
    compare_generated_plans,
)
from operations.request_limits import RequestBodyLimitMiddleware
from operations.runtime import TERMINAL, Runtime
from operations.schemas import (
    ConfirmInput,
    Decision,
    Document,
    FeedbackInput,
    Login,
    ModelBinding,
    ModelConnection,
    ProgressBinding,
    ProposalInput,
    RemoteBinding,
    RunInput,
    Search,
    Vn2ConfirmInput,
    Vn2DecisionInput,
    Vn2ExecuteInput,
    Vn2ProposalInput,
)
from operations.security import (
    Actor,
    Problem,
    authenticated_context,
    issue_session,
    require_role,
    resolve_session,
    revalidate_actor,
)
from operations.storage import dump
from operations.tools import Tools
from operations.vn2_execution import Vn2Execution, execution_enabled


async def scoped_authenticated_context(request: Request):
    actor = await asyncio.to_thread(authenticated_context, request)
    with request.app.state.store.tenant_scope(actor.tenant):
        yield actor


Context = Annotated[Actor, Depends(scoped_authenticated_context)]


REDACTED_EVIDENCE = {"error": "evidence_changed", "answer": "", "citations": []}


def _collect_references(value, references):
    if isinstance(value, dict):
        for key in ("citations", "hits"):
            items = value.get(key)
            if isinstance(items, list):
                references.extend(items)
        for item in value.values():
            _collect_references(item, references)
    elif isinstance(value, list):
        for item in value:
            _collect_references(item, references)


def run_references(persistence, actor, run_id, result=None):
    references = []
    _collect_references(result, references)
    if persistence is not None:
        with persistence.connect() as db:
            rows = db.execute(
                "SELECT payload FROM events WHERE tenant=? AND run=?",
                (actor.tenant, run_id),
            ).fetchall()
        for row in rows:
            _collect_references(json.loads(row["payload"]), references)
    return references


def evidence_revoked(references, actor, knowledge):
    return any(not knowledge.verify(actor, reference) for reference in references)


def run_evidence_revoked(persistence, actor, knowledge, run_id):
    row = persistence.run(actor, run_id)
    result = json.loads(row["result"]) if row["result"] else None
    return evidence_revoked(run_references(persistence, actor, run_id, result), actor, knowledge)


def visible_evidence(value, actor, knowledge, revoked=False):
    if isinstance(value, dict):
        references = []
        for key in ("citations", "hits"):
            items = value.get(key)
            if isinstance(items, list):
                references.extend(items)
        if references and not all(knowledge.verify(actor, hit) for hit in references):
            return dict(REDACTED_EVIDENCE)
        if revoked and "answer" in value:
            return dict(REDACTED_EVIDENCE)
        return {
            key: visible_evidence(item, actor, knowledge, revoked) for key, item in value.items()
        }
    if isinstance(value, list):
        return [visible_evidence(item, actor, knowledge, revoked) for item in value]
    return value


def run_trace(persistence, actor, run_id):
    remote = None
    if persistence is not None:
        persistence.run(actor, run_id)
        with persistence.tenant_scope(actor.tenant), persistence.connect() as db:
            job = db.execute(
                "SELECT remote FROM dispatch_jobs WHERE run=? AND tenant=? AND actor=?",
                (run_id, actor.tenant, actor.id),
            ).fetchone()
            remote = job["remote"] if job else None
    return {"trace_id": run_id, "platform_run_id": run_id, "harness_run_id": remote}


def public_run(row, actor, knowledge, persistence=None):
    result = json.loads(row["result"]) if row["result"] else None
    if result is not None:
        revoked = evidence_revoked(
            run_references(persistence, actor, row["id"], result), actor, knowledge
        )
        result = visible_evidence(result, actor, knowledge, revoked)
    return {
        "id": row["id"],
        "conversation_id": row["conversation"],
        "status": row["status"],
        "message": row["input"],
        "backend": row["backend"],
        "created": row["created"],
        "result": result,
        "usage": json.loads(row["usage"]),
        "budget": json.loads(row["budget"]),
        "execution_engine": row.get("execution_engine", "local"),
        "trace": run_trace(persistence, actor, row["id"]),
    }


def create_app(store=None, executor=None, harness_transport=None):
    persistence = store or store_from_environment(data_directory() / "platform.sqlite")
    mode = executor or os.getenv("OPS_EXECUTOR", "aegis")
    if mode not in {"aegis", "local"}:
        raise ValueError("Unknown execution mode")

    @asynccontextmanager
    async def lifespan(app):
        persistence.initialize()
        with persistence.system_scope():
            persistence.recover()
            app.state.vn2_execution = Vn2Execution(persistence)
            app.state.vn2_execution.recover_pending()
        app.state.store = persistence
        app.state.knowledge = Knowledge(persistence)
        app.state.order_cases = OrderCases(app.state.vn2_execution, app.state.knowledge)
        app.state.procurement = ProcurementDomain()
        app.state.tools = Tools(app.state.knowledge)
        observer = None
        if os.getenv("OPS_V6_SHADOW"):
            from operations.shadow import Observer

            observer = await asyncio.to_thread(Observer, os.environ["OPS_V6_SHADOW"])
        app.state.runtime = Runtime(
            persistence, app.state.tools, workers=0 if mode == "aegis" else 2, shadow=observer
        )
        app.state.dispatch = (
            AegisCoordinator(persistence, app.state.runtime, transport=harness_transport)
            if mode == "aegis"
            else None
        )
        app.state.governance = Governance(persistence)
        app.state.feedback = Feedback(persistence)
        app.state.harness = HarnessBridge(persistence)
        try:
            yield
        finally:
            await asyncio.to_thread((app.state.dispatch or app.state.runtime).close)
            if store is None:
                persistence.close()

    app = FastAPI(title="企业运营决策平台 · 通用平台层", version="0.2.0", lifespan=lifespan)
    app.add_middleware(RequestBodyLimitMiddleware, max_bytes=65536)

    @app.middleware("http")
    async def browser_boundaries(request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
                return JSONResponse({"error": "cross_origin_forbidden"}, status_code=403)
            if request.cookies.get("ops_session") or request.url.path == "/api/auth/login":
                if request.headers.get("x-ops-ui") != "1":
                    return JSONResponse({"error": "csrf_header_required"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        if not request.url.path.startswith(("/docs", "/redoc")):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"
            )
        return response

    @app.exception_handler(Problem)
    async def problem(request, exc):
        return JSONResponse({"error": exc.code}, status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def validation(request, exc):
        return JSONResponse(
            {"error": "invalid_request", "fields": [list(issue["loc"]) for issue in exc.errors()]},
            status_code=422,
        )

    @app.exception_handler(sqlite3.Error)
    async def database_error(request, exc):
        return JSONResponse({"error": "persistence_unavailable"}, status_code=503)

    @app.get("/health/live")
    def live():
        return {"status": "ok", "phase": "generic_platform", "process_id": os.getpid()}

    @app.get("/health/ready")
    def ready():
        with persistence.connect() as db:
            db.execute("SELECT COUNT(*) FROM users").fetchone()
        if app.state.dispatch:
            app.state.dispatch.ready()
        return {
            "status": "ready",
            "scope": "generic_platform_only",
            "business": "not_connected",
            "execution_engine": mode,
        }

    @app.get("/api/capabilities")
    def capabilities(http: Request):
        cloud_configured = providers.configured()
        model_info = {"model_manager": "aegis_console"}
        if http.cookies.get("ops_session") or http.headers.get("authorization"):
            actor = authenticated_context(http)
            try:
                with persistence.tenant_scope(actor.tenant):
                    models = model_connections.listing(persistence, actor)
                selected = next(
                    (
                        item
                        for item in models["connections"]
                        if item["id"] == models["default_connection_id"]
                    ),
                    None,
                )
                if models["default_connection_id"]:
                    cloud_configured = bool(selected and selected.get("has_key"))
                model_info["default_model"] = selected["model"] if selected else None
            except Problem as exc:
                cloud_configured = False
                model_info["model_configuration_error"] = exc.code
        return {
            "phase": "generic_platform",
            "business": "not_connected",
            "data_status": "not_imported",
            "business_writes_enabled": False,
            "model_parse_enabled": False,
            "shadow_enabled": app.state.runtime.shadow is not None,
            "agent": "read_only",
            "rag": ["lexical", "hybrid", "rerank", "adaptive"],
            "persistence": persistence.persistence_kind,
            "approval": "synthetic_no_op_only",
            "vn2_execution": "enabled" if execution_enabled() else "disabled",
            "feedback": "review_and_trace_evaluation_gates",
            "fine_tuning": "deferred",
            "cloud_model_configured": cloud_configured,
            **model_info,
            "harness": "configured" if app.state.harness.configured else "not_connected",
            "execution_engine": mode,
            "local_queue_enabled": mode == "local",
        }

    @app.get("/api/model/connections")
    def model_list(actor: Context):
        return model_connections.listing(persistence, actor)

    @app.post("/api/model/connections")
    def model_save(config: ModelConnection, actor: Context):
        return model_connections.save(persistence, actor, config)

    @app.put("/api/model/binding")
    def model_bind(config: ModelBinding, actor: Context):
        return model_connections.bind(persistence, actor, config)

    @app.post("/api/model/connections/{connection_id}/test")
    def model_test(connection_id: str, actor: Context):
        return model_connections.probe(persistence, actor, connection_id)

    @app.post("/api/auth/login")
    def login(request: Login, http: Request):
        actor = resolve_session(persistence, request.credential)
        credential = issue_session(persistence, actor.id)
        response = JSONResponse({"actor": actor.id, "tenant": actor.tenant, "role": actor.role})
        response.set_cookie(
            "ops_session",
            credential,
            httponly=True,
            samesite="strict",
            max_age=28800,
            secure=http.url.scheme == "https",
        )
        return response

    @app.post("/api/auth/logout")
    def logout(actor: Context):
        with persistence.connect(write=True) as db:
            db.execute("UPDATE sessions SET revoked=1 WHERE id=?", (actor.session,))
        response = JSONResponse({"status": "logged_out"})
        response.delete_cookie("ops_session")
        return response

    @app.get("/api/auth/me")
    def me(actor: Context):
        return {key: value for key, value in asdict(actor).items() if key != "session"}

    @app.get("/api/tools")
    def tools(actor: Context):
        return app.state.tools.metadata()

    @app.get("/api/conversations")
    def conversations(actor: Context):
        with persistence.connect() as db:
            rows = db.execute(
                "SELECT * FROM conversations WHERE tenant=? AND actor=? "
                "ORDER BY created DESC LIMIT 50",
                (actor.tenant, actor.id),
            ).fetchall()
        return [{"id": row["id"], "created": row["created"]} for row in rows]

    @app.get("/api/runs")
    def list_runs(actor: Context, conversation: str | None = None):
        with persistence.connect() as db:
            rows = db.execute(
                "SELECT * FROM runs WHERE tenant=? AND actor=? AND (? IS NULL OR conversation=?) "
                "ORDER BY created DESC LIMIT 50",
                (actor.tenant, actor.id, conversation, conversation),
            ).fetchall()
        return [
            public_run(
                app.state.dispatch.read(actor, row["id"]) if app.state.dispatch else dict(row),
                actor,
                app.state.knowledge,
                persistence,
            )
            for row in rows
        ]

    @app.post("/api/runs", status_code=202)
    def submit(request: RunInput, actor: Context):
        engine = app.state.dispatch or app.state.runtime
        return public_run(engine.submit(actor, request), actor, app.state.knowledge, persistence)

    @app.get("/api/runs/{run_id}")
    def run(run_id: str, actor: Context):
        row = (
            app.state.dispatch.read(actor, run_id)
            if app.state.dispatch
            else persistence.run(actor, run_id)
        )
        return public_run(row, actor, app.state.knowledge, persistence)

    @app.post("/api/runs/{run_id}/cancel")
    def cancel(run_id: str, actor: Context):
        engine = app.state.dispatch or app.state.runtime
        return public_run(engine.cancel(actor, run_id), actor, app.state.knowledge, persistence)

    @app.get("/api/runs/{run_id}/events")
    async def events(
        request: Request, run_id: str, actor: Context, after: Annotated[int, Query(ge=0)] = 0
    ):
        persistence.run(actor, run_id)
        header = request.headers.get("last-event-id")
        if header:
            try:
                after = int(header)
            except ValueError:
                raise Problem(422, "invalid_event_cursor") from None
        if after < 0:
            raise Problem(422, "invalid_event_cursor")
        with persistence.connect() as db:
            mapped = db.execute("SELECT run FROM dispatch_jobs WHERE run=?", (run_id,)).fetchone()
        trace = run_trace(persistence, actor, run_id)
        if app.state.dispatch and mapped:
            iterator = await asyncio.to_thread(app.state.dispatch.open_events, actor, run_id, after)

            def aegis_stream():
                try:
                    for event in iterator:
                        if event.get("heartbeat"):
                            yield ": heartbeat\n\n"
                        else:
                            payload = visible_evidence(
                                event["payload"],
                                actor,
                                app.state.knowledge,
                                run_evidence_revoked(
                                    persistence, actor, app.state.knowledge, run_id
                                ),
                            )
                            payload["trace"] = trace
                            yield (
                                f"id: {event['seq']}\nevent: {event['kind']}\n"
                                f"data: {dump(payload)}\n\n"
                            )
                except Problem as exc:
                    yield "event: failed\ndata: " + dump({"error": exc.code}) + "\n\n"
                except Exception:
                    yield 'event: failed\ndata: {"error":"harness_stream_interrupted"}\n\n'
                finally:
                    iterator.close()

            return StreamingResponse(aegis_stream(), media_type="text/event-stream")
        with persistence.connect() as db:
            maximum = (
                db.execute(
                    "SELECT MAX(seq) FROM events WHERE tenant=? AND run=?", (actor.tenant, run_id)
                ).fetchone()[0]
                or 0
            )
        if after < 0 or after > maximum:
            raise Problem(422, "invalid_event_cursor")

        async def stream():
            cursor = after
            while not await request.is_disconnected():
                try:
                    revalidate_actor(persistence, actor)
                except Problem:
                    yield 'event: failed\ndata: {"error":"identity_changed_or_expired"}\n\n'
                    break
                batch = await asyncio.to_thread(persistence.events, actor, run_id, cursor)
                revoked = await asyncio.to_thread(
                    run_evidence_revoked, persistence, actor, app.state.knowledge, run_id
                )
                for event in batch:
                    cursor = event["seq"]
                    payload = visible_evidence(
                        event["payload"], actor, app.state.knowledge, revoked
                    )
                    payload["trace"] = trace
                    yield (f"id: {cursor}\nevent: {event['kind']}\ndata: {dump(payload)}\n\n")
                if persistence.run(actor, run_id)["status"] in TERMINAL and not batch:
                    break
                if not batch:
                    yield ": heartbeat\n\n"
                await asyncio.sleep(0.2)

        return StreamingResponse(stream(), media_type="text/event-stream")

    def require_internal(http):
        expected = os.getenv("OPS_INTERNAL_TOKEN", "")
        supplied = http.headers.get("authorization", "")
        if (
            not app.state.dispatch
            or not expected
            or not supplied.startswith("Bearer ")
            or not secrets.compare_digest(supplied[7:].encode(), expected.encode())
        ):
            raise Problem(401, "internal_authentication_required")

    @app.post("/internal/aegis/runs/{run_id}/execute", include_in_schema=False)
    def internal_execute(run_id: str, binding: RemoteBinding, http: Request):
        require_internal(http)
        with persistence.system_scope():
            return app.state.dispatch.execute(run_id, binding.remote_id)

    @app.post("/internal/aegis/runs/{run_id}/progress", include_in_schema=False)
    def internal_progress(run_id: str, binding: ProgressBinding, http: Request):
        require_internal(http)
        with persistence.system_scope():
            return app.state.dispatch.progress(run_id, binding.remote_id, binding.after)

    @app.post("/internal/aegis/runs/{run_id}/cancel", include_in_schema=False)
    def internal_cancel(run_id: str, binding: RemoteBinding, http: Request):
        require_internal(http)
        with persistence.system_scope():
            return app.state.dispatch.internal_cancel(run_id, binding.remote_id)

    @app.post("/api/knowledge/search")
    def search(request: Search, actor: Context):
        return app.state.knowledge.search(actor, request.query, request.strategy, request.top_k)

    @app.get("/api/knowledge/documents")
    def documents(actor: Context):
        return [
            {key: doc[key] for key in ("id", "title", "body", "origin", "version", "digest")}
            for doc in app.state.knowledge.documents(actor)
        ]

    @app.put("/api/knowledge/documents")
    def publish(request: Document, actor: Context):
        return app.state.knowledge.put(actor, request)

    @app.get("/api/proposals")
    def proposals(actor: Context):
        return app.state.governance.list(actor)

    @app.post("/api/proposals")
    def proposal(request: ProposalInput, actor: Context):
        return app.state.governance.create(actor, request)

    @app.post("/api/proposals/{proposal_id}/challenge")
    def challenge(proposal_id: str, actor: Context):
        return {
            "confirmation": app.state.governance.challenge(actor, proposal_id),
            "expires_in": 180,
        }

    @app.post("/api/proposals/{proposal_id}/confirm")
    def confirm(proposal_id: str, request: ConfirmInput, actor: Context):
        return app.state.governance.confirm(
            actor, proposal_id, request.confirmation, request.turn_id
        )

    @app.post("/api/proposals/{proposal_id}/decision")
    def decide(proposal_id: str, request: Decision, actor: Context):
        return app.state.governance.decide(actor, proposal_id, request.decision)

    @app.get("/api/vn2/strategy-options")
    def vn2_strategy_options(actor: Context):
        return app.state.tools._domain().strategy_options()

    @app.get("/api/vn2/strategy-comparison")
    def vn2_strategy_comparison(
        actor: Context,
        baseline_id: str = Query(min_length=1, max_length=64),
        candidate_id: str = Query(min_length=1, max_length=64),
        window_start: int = Query(ge=1, le=157),
    ):
        return app.state.tools._domain().compare_policy_candidates(
            actor, baseline_id, candidate_id, window_start
        )

    @app.get("/api/vn2/proposals")
    def vn2_recent(actor: Context):
        return app.state.vn2_execution.recent(actor)

    @app.post("/api/vn2/proposals")
    def vn2_proposal(request: Vn2ProposalInput, actor: Context):
        return app.state.vn2_execution.create(actor, request)

    @app.get("/api/vn2/proposals/{proposal_id}")
    def vn2_proposal_get(proposal_id: str, actor: Context):
        return app.state.vn2_execution.get(actor, proposal_id)

    @app.get("/api/vn2/proposals/{proposal_id}/receipt")
    def vn2_proposal_receipt(proposal_id: str, actor: Context):
        return app.state.order_cases.receipt(actor, proposal_id)

    @app.post("/api/vn2/proposals/{proposal_id}/confirm")
    def vn2_proposal_confirm(proposal_id: str, request: Vn2ConfirmInput, actor: Context):
        return app.state.vn2_execution.confirm(actor, proposal_id, request)

    @app.post("/api/vn2/proposals/{proposal_id}/approve")
    def vn2_proposal_approve(proposal_id: str, request: Vn2DecisionInput, actor: Context):
        return app.state.vn2_execution.approve(actor, proposal_id, request)

    @app.post("/api/vn2/proposals/{proposal_id}/reject")
    def vn2_proposal_reject(proposal_id: str, request: Vn2DecisionInput, actor: Context):
        return app.state.vn2_execution.reject(actor, proposal_id, request)

    @app.post("/api/vn2/proposals/{proposal_id}/execute")
    def vn2_proposal_execute(proposal_id: str, request: Vn2ExecuteInput, actor: Context):
        return app.state.vn2_execution.execute(actor, proposal_id, request)

    @app.post("/api/vn2/case-preview")
    def case_preview(request: CasePreview, actor: Context):
        return app.state.order_cases.preview(actor, request)

    @app.get("/api/vn2/cases")
    def order_cases(actor: Context):
        return app.state.order_cases.list(actor)

    @app.post("/api/vn2/cases")
    def draft_case(request: CaseDraft, actor: Context):
        return app.state.order_cases.create(actor, request.proposal_id)

    @app.post("/api/vn2/cases/{case_id}")
    def transition_case(case_id: str, request: CaseAction, actor: Context):
        return app.state.order_cases.act(actor, case_id, request)

    @app.get("/api/procurement/suppliers")
    def procurement_suppliers(
        actor: Context,
        product_group: str | None = None,
        status: str | None = None,
        as_of_date: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ):
        try:
            request = ProcurementSupplierList(
                product_group=product_group,
                status=status,
                as_of_date=as_of_date,
                limit=limit,
                offset=offset,
            )
        except ValidationError:
            raise Problem(422, "invalid_request") from None
        return app.state.procurement.list_suppliers(actor, request)

    @app.post("/api/procurement/options")
    def procurement_options(request: ProcurementOptions, actor: Context):
        result = app.state.procurement.generate_procurement_options(actor, request)
        return {**result, "comparison": compare_generated_plans(result["plans"])}

    @app.get("/api/feedback")
    def feedback_list(actor: Context):
        return app.state.feedback.list(actor)

    @app.post("/api/feedback")
    def feedback(request: FeedbackInput, actor: Context):
        return app.state.feedback.create(actor, request)

    @app.post("/api/feedback/{item}/review")
    def review_feedback(item: str, request: Decision, actor: Context):
        return app.state.feedback.review(actor, item, request.decision)

    @app.post("/api/feedback/{item}/evaluate")
    def evaluate_feedback(item: str, actor: Context):
        return app.state.feedback.evaluate(actor, item)

    @app.post("/api/feedback/{item}/export")
    def export_feedback(item: str, actor: Context):
        return app.state.feedback.export(actor, item)

    @app.get("/api/audit")
    def audit(actor: Context):
        require_role(actor, "admin", "approver")
        with persistence.connect() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT seq,actor,action,object_id,detail,created FROM audit WHERE tenant=? "
                    "ORDER BY seq DESC LIMIT 100",
                    (actor.tenant,),
                )
            ]

    @app.post("/api/harness/runs", status_code=202)
    def harness_submit(request: RunInput, actor: Context):
        raise Problem(410, "use_primary_runs_api")

    @app.get("/api/harness/runs/{item}")
    def harness_get(item: str, actor: Context):
        raise Problem(410, "use_primary_runs_api")

    @app.post("/api/harness/runs/{item}/cancel")
    def harness_cancel(item: str, actor: Context):
        raise Problem(410, "use_primary_runs_api")

    @app.get("/api/harness/runs/{item}/events")
    def harness_events(item: str, actor: Context, after: Annotated[int, Query(ge=0)] = 0):
        raise Problem(410, "use_primary_runs_api")

    app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="ui")
    return app


app = create_app()
