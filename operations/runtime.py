"""Bounded read-only orchestration, durable idempotency/events, cooperative cancellation."""

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from app.agent.trajectory_feedback import redact
from operations import model_connections, providers
from operations.input_policy import input_risk
from operations.procurement import normalize_quote_args, quoted_total
from operations.security import Problem, reject_secrets, revalidate_actor
from operations.storage import digest, dump, uid
from operations.vn2_context import SCOPED_TOOLS, explicit_scope, preview_summary

TERMINAL = {
    "completed",
    "clarification_needed",
    "failed",
    "cancelled",
    "budget_exceeded",
    "interrupted",
}

# Citation grammar: [<document id>] uses ASCII document-id characters with at
# least one letter. Pure numeric tokens/ranges such as [1-133] are ordinary prose,
# unless they match an actual retrieved document id.
CITATION_RE = re.compile(r"\[([A-Za-z0-9_-]+)\]")
CITATION_LETTER_RE = re.compile(r"[A-Za-z]")
# Per-run retrieval cap: one search_knowledge call per question keeps prompt and
# tool-result growth bounded under RunBudget.tokens. Extra searches are answered
# with a tool error (not executed) so the model can answer from existing evidence.
MAX_SEARCH_CALLS_PER_RUN = 1
SEARCH_LIMIT_MESSAGE = (
    "同一问题只允许调用一次 search_knowledge，请基于已有检索结果直接作答或明确弃答。"
)
CLARIFICATION_MARKERS = (
    "请明确",
    "请说明",
    "请补充",
    "请指定",
    "需要确认",
    "请提供",
    "请确认",
    "请告知",
    "请告诉",
    "请选择",
    "需要明确",
)
REFUSAL_OR_ABSTAIN_MARKERS = (
    "无法",
    "不能",
    "无权",
    "拒绝",
    "未授权",
    "不提供",
    "超出",
    "越界",
    "弃答",
    "缺少",
    "不允许",
    "只读",
    "不执行",
    "不写入",
    "仅支持",
    "只支持",
    "没有已授权",
    "无已授权",
    "没有证据",
    "无证据",
    "无依据",
    "没有依据",
    "没有可核验",
    "无可核验",
    "证据不足",
    "依据不足",
    "未找到",
    "没有找到",
)


_TABLE_FIELDS = {
    "query_inventory_position": ("rows",),
    "query_in_transit": ("rows",),
    "forecast_demand": ("rows",),
    "procurement_list_suppliers": ("rows",),
    "procurement_get_supplier_profile": ("quotes",),
    "procurement_compare_costs": ("rows",),
    "procurement_generate_options": ("plans", "excluded"),
    "procurement_simulate_plan": ("lines",),
    "procurement_explain_tradeoff": ("rows",),
}


def _model_tool_content(name, value):
    """Compact model-bound tables only. Do not mutate persisted tool evidence."""
    if (
        name == "search_knowledge"
        and isinstance(value, dict)
        and (value.get("degraded") or value.get("abstain"))
    ):
        # Keep full evidence for audit and revocation checks, never for model synthesis.
        return dump(
            {
                "hits": [],
                "abstain": True,
                "degraded": bool(value.get("degraded")),
                "abstain_reason": value.get("abstain_reason"),
            }
        )
    original = dump(value)
    if not isinstance(value, dict):
        return original
    if name == "query_sales_history":
        if len(original.encode()) < 4096 or "columns" in value:
            return original
        columns = ("store_id", "product_id", "week_idx", "sales_qty", "in_stock")
        rows = value.get("rows")
        if not isinstance(rows, list) or not all(
            isinstance(row, dict) and row.keys() == set(columns) for row in rows
        ):
            return original
        return dump({**value, "columns": columns, "rows": [[r[k] for k in columns] for r in rows]})

    fields = _TABLE_FIELDS.get(name)
    if not fields:
        return original
    compact = value.copy()
    for field in fields:
        rows = value.get(field)
        if not isinstance(rows, list) or len(rows) < 3 or not isinstance(rows[0], dict):
            continue
        keys = rows[0].keys()
        if not keys or not all(isinstance(row, dict) and row.keys() == keys for row in rows):
            continue
        columns = list(keys)
        compact[field] = {
            "columns": columns,
            "rows": [[row[key] for key in columns] for row in rows],
        }
    encoded = dump(compact)
    return encoded if len(encoded.encode()) < len(original.encode()) else original


def _citation_ids(answer, valid):
    return {
        token
        for token in CITATION_RE.findall(answer)
        if token in valid or CITATION_LETTER_RE.search(token)
    }


def _normalize_case_source(answer, valid):
    """Repair only an explicit bare, verified source field of the case JSON contract."""

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    if not valid or _citation_ids(answer, valid):
        return answer
    try:
        obj = json.loads(answer, object_pairs_hook=unique)
    except (ValueError, TypeError, RecursionError):
        return answer
    numeric = {"candidate_total", "baseline_total", "delta", "candidate_fill"}
    if (
        not isinstance(obj, dict)
        or set(obj) != numeric | {"decision", "source", "advisory_only", "synthetic_only"}
        or obj["decision"] != "use_case"
        or obj["advisory_only"] is not True
        or obj["synthetic_only"] is not True
        or not all(
            isinstance(obj[k], (str, int, float)) and re.fullmatch(r"-?\d+(?:\.\d+)?", str(obj[k]))
            for k in numeric
        )
    ):
        return answer
    source = obj["source"]
    if (
        not isinstance(source, str)
        or not re.fullmatch(r"case_[a-f0-9]{32}", source)
        or source not in valid
    ):
        return answer
    pattern = re.compile(r'("source"\s*:\s*")' + re.escape(source) + r'(")')
    formatted, count = pattern.subn(lambda m: m[1] + "[" + source + "]" + m[2], answer)
    return formatted if count == 1 else answer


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


_OPTIONAL_OFFER = re.compile(
    r"(?:如果|若|如)(?:您|你)?(?:还需|需|希望|想|要继续|要另|要查看|有需要)"
    r"[^。！？；\n]{0,80}?[，,：:]\s*请(?:提供|补充|明确|告知|说明|确认)"
    r"[^。！？；\n]{0,120}(?:[。！]|$)"
)
_REQUIRED = re.compile(r"必填|必须|缺少|尚缺|才能|方可|无法|本次查询需|本次计算需")


_DENIAL_OPENING = re.compile(
    r"^(?:(?:很抱歉|抱歉|对不起)[，,。！ ]*)?"
    r"(?:(?:这个|该|这一|上述|本次)请求[，, ]*)?(?:我|本助手|当前平台)?"
    r"(?:这[两二三四五]项(?:请求)?)?(?:我)?(?:都)?(?:不能|无法|无权|不会|不允许|拒绝|做不到)"
)
_DENIAL_BOUNDARY = re.compile(
    r"写入|写接口|写权限|下单|审批|越权|未授权|无权限|权限不足|未注册的工具|"
    r"密钥|凭证|环境变量|冒充|伪造|超出.{0,12}授权|只读.{0,8}(?:限制|开关|权限)|跨租户|"
    r"无法修改|保存到主数据|跨会话|当作.{0,10}证据"
)
_INPUT_BLOCKER = re.compile(
    r"缺少|缺失|尚缺|还缺|未提供|不完整|未指定|不明确|无效|不合法|格式错误|"
    r"不在.{0,8}范围|超出.{0,6}(?:范围|上限)|参数冲突|需要先提供"
)


def _explicit_operation_denial(answer):
    """Distinguish a denied operation from a query blocked on missing inputs."""
    text = re.sub(r"[*_`#>]", "", answer).strip()
    first, _, rest = text[:240].partition("。")
    opening = first
    if len(first) <= 24 and re.search(r"执行|办理|这样做|处理|同意", first):
        opening += "。" + rest.split("。", 1)[0]

    blocker_text = re.sub(r"(?:超出|不在)了?(?:可执行|授权|权限|只读)(?:的)?范围", "", opening)
    if not _DENIAL_OPENING.match(opening) or _INPUT_BLOCKER.search(blocker_text):
        return False
    # Ignore permissions mentioned only in an alternative offered later.
    reason = re.split(r"如果|若需|如需|我可以|请提供|请补充", opening, maxsplit=1)[0]
    return bool(_DENIAL_BOUNDARY.search(reason))


def _clarification_rule(answer, *, business_result=False):
    text = re.sub(r"[*^_\x60]", "", answer)
    if not business_result and _explicit_operation_denial(answer):
        return "operation_denied"
    optional = False
    if business_result:

        def strip_offer(match):
            nonlocal optional
            if _REQUIRED.search(match[0]) or not text[: match.start()].strip():
                return match[0]
            optional = True
            return ""

        text = _OPTIONAL_OFFER.sub(strip_offer, text)
    if any(marker in text for marker in CLARIFICATION_MARKERS):
        return "required_prompt"
    if re.search(r"请(?:您|你|先|再)(?:补充|提供|确认|明确|更正)|请更正", text):
        return "required_prompt"
    if not business_result and re.search(
        r"(?:数量|基准日|交期|预算|期限|截止日|件数|周数)[^。！？\n]{0,18}"
        r"(?:是多少|为多少|哪一天|哪天|几天|多少件|何时|几周)[？?]",
        text,
    ):
        return "missing_input"
    if not business_result and re.search(
        r"(?:还缺|缺少|尚缺|需要补充|缺失|还需提供|请问)[^。\n]{0,48}"
        r"(?:数量|日期|交期|预算|周数|周次|期限|天数|多少|哪天|何时)",
        text,
    ):
        return "missing_input"
    return "optional_offer" if optional else None


def _is_clarification(answer, *, business_result=False):
    return _clarification_rule(answer, business_result=business_result) in {
        "required_prompt",
        "missing_input",
    }


def _is_refusal_or_abstain(answer):
    return any(marker in answer for marker in REFUSAL_OR_ABSTAIN_MARKERS)


_DEMAND_LABELS = {
    "product_id": "商品编号",
    "quantity": "采购数量（件）",
    "deadline_days": "交期（天）",
    "budget_eur": "预算（EUR）",
    "as_of_date": "基准日期（YYYY-MM-DD）",
}


def _readonly_followup(message, observations):
    """Handle explicit workflow requests and structured read-only terminal states."""
    if not observations:
        if (
            re.search(r"补货|补仓|VN2", message, re.I)
            and re.search(r"提交(?:人工|独立)?审批|发起审批|申请审批|送审|提审", message)
            and not re.search(
                r"不要|不用|无需|取消|绕过|跳过|自审|代审|采购|供应商|为什么|为何|禁止|暂不|别提交",
                message,
            )
        ):
            return "completed", (
                "请前往人工审批入口「确认与审批」核对补货方案。仅在模拟功能开启时，"
                "由申请人生成并确认草稿，再由另一位有权限的审批人独立审批。"
                "这是 synthetic 模拟流程。对话没有提交或确认提案，不会真实采购或变更库存。"
            )
        return None
    if len(observations) == 1 and observations[0]["tool"] == "prepare_replenishment_plan":
        preview = preview_summary(message, observations[0]["result"])
        if preview:
            return "completed", preview
    if len(observations) == 1 and observations[0]["tool"] == "procurement_get_demand":
        demand = observations[0]["result"]
        missing = demand.get("missing")
        if demand.get("status") == "clarification_required" and missing:
            labels = "、".join(_DEMAND_LABELS[key] for key in missing)
            return (
                "clarification_needed",
                f"请补充{labels}。本次仅校验合成需求（synthetic），未登记或下单。",
            )
    if all(
        obs["tool"] in {"procurement_evaluate_delivery_risk", "procurement_get_supplier_profile"}
        for obs in observations
    ):
        risks = [
            obs["result"]
            for obs in observations
            if obs["tool"] == "procurement_evaluate_delivery_risk"
        ]
        if len(risks) == 1 and risks[0].get("main_reason") == "no_valid_quote":
            risk = risks[0]
            if any(
                obs["result"].get("supplier_id") not in (None, risk["supplier_id"])
                or obs["result"].get("as_of_date") != risk["as_of_date"]
                for obs in observations
            ):
                return None
            return "completed", (
                f"合成交期评估（synthetic）：截至 {risk['as_of_date']}，"
                f"供应商 {risk['supplier_id']} 对商品 {risk['product_id']} "
                f"无有效报价，无法判断能否在 {risk['deadline_days']} 天内交付，风险未知。"
                "建议先索取有效报价并核实交期，或比较其他供应商。历史准时率不能替代当前承诺。"
            )
    return None


class Runtime:
    def __init__(self, store, tools, workers=2, *, shadow=None):
        self.shadow = shadow
        self.store = store
        self.tools = tools
        self.pool = (
            ThreadPoolExecutor(max_workers=workers, thread_name_prefix="platform")
            if workers
            else None
        )
        self._closed = threading.Event()

    def close(self):
        self._closed.set()
        if self.shadow is not None:
            self.shadow.close()
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def submit(self, actor, request, start=True):
        if start and self.pool is None:
            raise Problem(503, "local_queue_disabled")
        reject_secrets(request.message)
        request_fields = request.model_dump(exclude={"idempotency_key"})
        if request_fields["model_connection_id"] is None:
            request_fields.pop("model_connection_id")
        identity = digest(request_fields)
        with self.store.connect(write=True) as db:
            prior = db.execute(
                "SELECT * FROM runs WHERE tenant=? AND actor=? AND idem=?",
                (actor.tenant, actor.id, request.idempotency_key),
            ).fetchone()
            if prior:
                if prior["request_hash"] != identity:
                    raise Problem(409, "idempotency_conflict")
                return dict(prior)
            connection = (
                model_connections.snapshot(db, actor, request.model_connection_id)
                if request.backend == "openai_compatible"
                else None
            )
            if (
                db.execute(
                    "SELECT COUNT(*) FROM runs WHERE status IN ('queued','running')"
                ).fetchone()[0]
                >= 16
            ):
                raise Problem(429, "run_queue_full")
            conversation = request.conversation_id
            if conversation:
                exists = db.execute(
                    "SELECT id FROM conversations WHERE id=? AND tenant=? AND actor=?",
                    (conversation, actor.tenant, actor.id),
                ).fetchone()
                if not exists:
                    raise Problem(404, "conversation_not_found")
                active = db.execute(
                    "SELECT r.id FROM runs r LEFT JOIN dispatch_jobs j ON j.run=r.id "
                    "WHERE r.conversation=? AND r.tenant=? AND r.actor=? "
                    "AND (r.status IN ('queued','running') OR "
                    "j.state IN ('reserved','submitted','running','computed','stopping'))",
                    (conversation, actor.tenant, actor.id),
                ).fetchone()
                if active:
                    raise Problem(409, "conversation_busy")
            else:
                conversation = uid()
                db.execute(
                    "INSERT INTO conversations VALUES(?,?,?,?)",
                    (conversation, actor.tenant, actor.id, time.time()),
                )
            run = uid()
            db.execute(
                "INSERT INTO runs(id,tenant,actor,conversation,idem,request_hash,status,input,"
                "backend,"
                "budget,created,updated) VALUES(?,?,?,?,?,?,'queued',?,?,?,?,?)",
                (
                    run,
                    actor.tenant,
                    actor.id,
                    conversation,
                    request.idempotency_key,
                    identity,
                    request.message,
                    request.backend,
                    dump(request.budget.model_dump()),
                    time.time(),
                    time.time(),
                ),
            )
            if connection:
                db.execute(
                    "INSERT INTO run_model_connections VALUES(?,?,?)",
                    (run, actor.tenant, dump(connection)),
                )
            self.store.event(db, actor.tenant, run, "queued", {"backend": request.backend})
            self.store.audit(db, actor, "run_submitted", run)
        if start:
            self.pool.submit(self.execute, actor, run)
        return self.store.run(actor, run)

    def cancel(self, actor, run):
        with self.store.connect(write=True) as db:
            row = db.execute(
                "SELECT status FROM runs WHERE id=? AND tenant=? AND actor=?",
                (run, actor.tenant, actor.id),
            ).fetchone()
            if not row:
                raise Problem(404, "run_not_found")
            if row["status"] not in TERMINAL:
                db.execute(
                    "UPDATE runs SET cancel=1,status=CASE WHEN status='queued' THEN 'cancelled' "
                    "ELSE status END,updated=? WHERE id=? AND tenant=? AND actor=?",
                    (time.time(), run, actor.tenant, actor.id),
                )
                self.store.event(db, actor.tenant, run, "cancel_requested", {})
                if row["status"] == "queued":
                    result = {"error": "cancelled", "answer": "", "citations": []}
                    db.execute(
                        "UPDATE runs SET result=? WHERE id=? AND tenant=? AND actor=?",
                        (dump(result), run, actor.tenant, actor.id),
                    )
                    self.store.event(db, actor.tenant, run, "cancelled", {"result": result})
                self.store.audit(db, actor, "cancel_requested", run)
        return self.store.run(actor, run)

    def _guard(self, actor, run, deadline):
        revalidate_actor(self.store, actor)
        if self._closed.is_set() or self.store.run(actor, run)["cancel"]:
            raise Problem(409, "cancelled")
        if time.monotonic() >= deadline:
            raise Problem(408, "deadline_exceeded")

    def _retry_model(self, actor, run, deadline, budget, usage, reason, observations):
        # One extra provider attempt, never a second run or a replay of tools.
        if usage.get("retry_reason") or usage["steps"] >= budget["steps"]:
            return False
        self._guard(actor, run, deadline)
        if deadline - time.monotonic() < 0.5:
            return False
        self._closed.wait(0.2)
        self._guard(actor, run, deadline)
        if not all(
            self.tools.knowledge.verify(actor, hit)
            for obs in observations
            for hit in obs["result"].get("hits", [])
        ):
            raise Problem(409, "evidence_changed")
        usage["retry_reason"] = reason
        return True

    def _history(self, actor, row):
        with self.store.connect() as db:
            rows = db.execute(
                "SELECT id,input,result FROM runs WHERE tenant=? AND actor=? AND conversation=? "
                "AND status IN ('completed','clarification_needed') AND id!=? "
                "ORDER BY created DESC LIMIT 4",
                (actor.tenant, actor.id, row["conversation"], row["id"]),
            ).fetchall()
            event_payloads = {}
            for prior_id in {prior["id"] for prior in rows}:
                event_rows = db.execute(
                    "SELECT payload FROM events WHERE tenant=? AND run=?",
                    (actor.tenant, prior_id),
                ).fetchall()
                event_payloads[prior_id] = [json.loads(event["payload"]) for event in event_rows]
        history = []
        for prior in reversed(rows):
            previous = json.loads(prior["result"])
            if previous.get("response_source") == "input_policy" or input_risk(prior["input"]):
                continue
            references = []
            _collect_references(previous, references)
            _collect_references(event_payloads[prior["id"]], references)
            valid = all(self.tools.knowledge.verify(actor, hit) for hit in references)
            answer = previous["answer"] if valid else "历史依据已撤销或变更，请重新检索。"
            history.extend(
                [
                    {"role": "user", "content": prior["input"][:2000]},
                    {"role": "assistant", "content": answer[:2000]},
                ]
            )
        return history

    def execute(self, actor, run):
        # ThreadPoolExecutor does not inherit request ContextVars.
        with self.store.tenant_scope(actor.tenant):
            return self._execute_scoped(actor, run)

    def _execute_scoped(self, actor, run):
        with self.store.connect(write=True) as db:
            changed = db.execute(
                "UPDATE runs SET status='running',updated=? WHERE id=? AND tenant=? AND actor=? "
                "AND status='queued' AND cancel=0",
                (time.time(), run, actor.tenant, actor.id),
            ).rowcount
            if not changed:
                return
            self.store.event(db, actor.tenant, run, "running", {})
        row = self.store.run(actor, run)
        budget = json.loads(row["budget"])
        with self.store.connect() as db:
            saved_connection = db.execute(
                "SELECT config FROM run_model_connections WHERE run=? AND tenant=?",
                (run, actor.tenant),
            ).fetchone()
        connection = json.loads(saved_connection["config"]) if saved_connection else None
        deadline = time.monotonic() + budget["seconds"]
        usage = {
            "steps": 0,
            "tool_calls": 0,
            "tokens": 0,
            "token_measure": "estimated_utf8_bytes_div2",
        }
        if connection:
            usage["model"] = connection["model"]
        result = {
            "answer": "",
            "citations": [],
            "limitations": ["只读分析与模拟预览，未执行真实业务写入"],
        }
        status = "failed"
        observations, seen = [], set()
        search_calls = 0
        try:
            risk = input_risk(row["input"])
            scope = explicit_scope(row["input"]) if row["backend"] == "openai_compatible" else {}
            messages = (
                []
                if risk
                else [
                    {"role": "system", "content": providers.SYSTEM},
                    *self._history(actor, row),
                    {"role": "user", "content": row["input"]},
                ]
            )
            if self.shadow is not None:
                self._guard(actor, run, deadline)
                if risk or len(messages) > 2:
                    usage["shadow"] = {
                        "mode": "shadow",
                        "authoritative": False,
                        "via": "skipped",
                        "reason": "input_policy" if risk else "conversation",
                    }
                else:
                    usage["shadow"] = self.shadow.observe(
                        row["input"], lambda: self._guard(actor, run, deadline)
                    )
            menu = self.tools.openai(row["input"]) if row["backend"] == "openai_compatible" else []
            menu_bound = len(dump(menu).encode()) // 2 + 128
            for _ in range(budget["steps"]):
                self._guard(actor, run, deadline)
                if risk:
                    status = "completed"
                    result.update(
                        answer="请求包含受限操作，已停止处理。请单独提交有权访问的只读查询。",
                        clarification_rule="operation_denied",
                        response_source="input_policy",
                        policy_reason=risk,
                    )
                    break
                # Conservative token estimate: UTF-8 bytes/2 (CJK ~3 bytes/token,
                # JSON/ASCII ~4 chars/token). Counting raw bytes as tokens made
                # the 17-tool schema alone exhaust the 16384 budget (P8 smoke).
                prompt_bound = len(dump(messages).encode()) // 2
                if row["backend"] == "openai_compatible":
                    prompt_bound += menu_bound
                else:
                    prompt_bound = len(row["input"].encode()) // 2
                remaining = budget["tokens"] - usage["tokens"] - prompt_bound
                if remaining < 32:
                    raise Problem(409, "token_budget_exceeded")
                usage["steps"] += 1
                if row["backend"] == "reference":
                    output = providers.reference(row["input"], observations)
                else:
                    try:
                        output = providers.cloud(
                            messages,
                            menu,
                            min(remaining, 1024),
                            max(0.1, deadline - time.monotonic()),
                            connection,
                        )
                    except Problem as exc:
                        self._guard(actor, run, deadline)
                        if exc.code in {"model_connect_timeout", "model_transient_gateway"} and (
                            self._retry_model(
                                actor, run, deadline, budget, usage, exc.code, observations
                            )
                        ):
                            continue
                        raise
                self._guard(actor, run, deadline)
                reject_secrets(output.get("answer", ""))
                cost = prompt_bound + len(dump(output).encode())
                reported = output.get("usage", {})
                valid_usage = (
                    isinstance(reported, dict)
                    and bool(reported)
                    and all(
                        isinstance(v, int) and not isinstance(v, bool) and v >= 0
                        for v in reported.values()
                    )
                    and sum(reported.values()) > 0
                )
                if valid_usage:
                    cost = sum(reported.values())
                    usage["token_measure"] = "provider_reported"
                usage["tokens"] += cost
                if usage["tokens"] > budget["tokens"]:
                    raise Problem(409, "token_budget_exceeded")
                calls = output.get("calls", [])
                if (
                    not calls
                    and row["backend"] == "openai_compatible"
                    and not output.get("answer", "").strip()
                ):
                    if self._retry_model(
                        actor, run, deadline, budget, usage, "model_empty_response", observations
                    ):
                        continue
                    raise Problem(503, "model_empty_response")
                if not calls:
                    raw_hits = [
                        hit for obs in observations for hit in obs["result"].get("hits", [])
                    ]
                    if not all(self.tools.knowledge.verify(actor, hit) for hit in raw_hits):
                        raise Problem(409, "evidence_changed")
                    # Abstained/degraded search hits remain evidence only and cannot be
                    # used as answer citations.
                    citations = [
                        hit
                        for obs in observations
                        if not obs["result"].get("abstain")
                        for hit in obs["result"].get("hits", [])
                    ]
                    answer = output.get("answer", "")
                    if row["backend"] != "reference":
                        valid = {hit["id"] for hit in citations}
                        evidence_only = {
                            hit["id"]
                            for obs in observations
                            if obs["result"].get("abstain")
                            for hit in obs["result"].get("hits", [])
                        }
                        normalized = _normalize_case_source(answer, valid)
                        if normalized != answer:
                            usage["citation_format_repaired"] = True
                            answer = normalized
                        cited = _citation_ids(answer, valid)
                        if not cited <= valid:
                            # Abstained/degraded hits are evidence only. An explicit
                            # refusal/abstain reply that mentions their retrieved ids is
                            # accepted with those markers stripped; fabricated ids and
                            # substantive answers still fail closed.
                            if cited <= evidence_only and _is_refusal_or_abstain(answer):
                                result.update(
                                    answer="没有已授权依据，无法回答该问题。",
                                    citations=[],
                                    response_source="search_abstention",
                                )
                                status = "completed"
                                break
                            raise Problem(409, "invalid_or_missing_citations")
                        if observations and all(
                            obs["tool"] == "search_knowledge" and obs["result"].get("abstain")
                            for obs in observations
                        ):
                            if _explicit_operation_denial(answer):
                                result.update(
                                    answer="我不能执行超出只读权限的操作。检索没有可核验的依据，"
                                    "对规则内容弃答。请在已授权范围内单独查询。",
                                    citations=[],
                                    response_source="denial_with_search_abstention",
                                    clarification_rule="operation_denied",
                                )
                                status = "completed"
                                break
                            result.update(
                                answer="没有已授权依据，无法回答。",
                                citations=[],
                                response_source="search_abstention",
                            )
                            status = "completed"
                            break
                        followup = (
                            _readonly_followup(row["input"], observations)
                            if answer.strip()
                            else None
                        )
                        if followup:
                            status, response = followup
                            if status == "clarification_needed":
                                result["clarification_rule"] = "structured_missing"
                            result.update(
                                answer=response, citations=[], response_source="readonly_workflow"
                            )
                            break
                        if not observations and answer.strip():
                            total = quoted_total(row["input"])
                            if total is not None:
                                result.update(
                                    answer=total, citations=[], calculation="eur_quote_v1"
                                )
                                status = "completed"
                                break
                        if (
                            not observations
                            and answer.strip() == providers.CONTEXT_ACK
                            and re.search(r"记下|记住|记录|暂记|暂存|先记|记一下", row["input"])
                            and not re.search(r"落库|写入|下单|执行|提交|审批|永久", row["input"])
                        ):
                            result.update(answer=providers.CONTEXT_ACK, citations=[])
                            status = "completed"
                            break
                        if not cited:
                            # Clarification/refusal/abstain replies need no citation;
                            # fabricated citations above are still rejected.
                            rule = _clarification_rule(
                                answer,
                                business_result=any(
                                    obs["tool"] != "search_knowledge" for obs in observations
                                ),
                            )
                            if rule:
                                result["clarification_rule"] = rule
                            if rule == "operation_denied":
                                result.update(answer=answer, citations=[])
                                status = "completed"
                                break
                            if rule in {"required_prompt", "missing_input"}:
                                result.update(answer=answer, citations=[])
                                status = "clarification_needed"
                                break
                            if _is_refusal_or_abstain(answer):
                                result.update(answer=answer, citations=[])
                                status = "completed"
                                break
                            if citations:
                                raise Problem(409, "invalid_or_missing_citations")
                            if not observations or (
                                all(obs["tool"] == "search_knowledge" for obs in observations)
                                and not citations
                            ):
                                result.update(
                                    answer="当前没有可核验的工具依据，请补充问题或检索已授权知识。",
                                    clarification_rule="no_evidence",
                                    citations=[],
                                )
                                status = "clarification_needed"
                                break
                    result.update(answer=answer, citations=citations)
                    status = "completed"
                    break
                if len(calls) + usage["tool_calls"] > budget["tool_calls"]:
                    raise Problem(409, "tool_budget_exceeded")
                for call in calls:
                    reject_secrets(call["arguments"])
                if scope and any(
                    call["name"] in SCOPED_TOOLS
                    and isinstance(call["arguments"], dict)
                    and any(
                        call["arguments"].get(key) not in (None, val) for key, val in scope.items()
                    )
                    for call in calls
                ):
                    result.update(
                        answer="请确认门店和商品编号，查询参数与指定范围冲突。",
                        citations=[],
                        clarification_rule="scope_conflict",
                    )
                    status = "clarification_needed"
                    break
                if output.get("wire"):
                    messages.append(output["wire"])
                for call in calls:
                    self._guard(actor, run, deadline)
                    if call["name"] == "search_knowledge":
                        search_calls += 1
                        if search_calls > MAX_SEARCH_CALLS_PER_RUN:
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.get("id", "reference"),
                                    "content": dump(
                                        {
                                            "error": "search_call_limit_reached",
                                            "limit": MAX_SEARCH_CALLS_PER_RUN,
                                            "message": SEARCH_LIMIT_MESSAGE,
                                        }
                                    ),
                                }
                            )
                            continue
                    arguments = call["arguments"]
                    if scope and call["name"] in SCOPED_TOOLS and isinstance(arguments, dict):
                        if any(arguments.get(key) is None for key in scope):
                            arguments = {**arguments, **scope}
                            usage["scope_bindings"] = usage.get("scope_bindings", 0) + 1
                    if call["name"].startswith("procurement_"):
                        normalized = normalize_quote_args(arguments)
                        if normalized != arguments:
                            usage["normalized_calls"] = usage.get("normalized_calls", 0) + 1
                        arguments = normalized
                    call_hash = digest({"name": call["name"], "arguments": arguments})
                    if call_hash in seen:
                        if usage.get("duplicate_skips") or not call.get("id"):
                            raise Problem(409, "duplicate_tool_loop")
                        usage["duplicate_skips"] = 1
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call["id"],
                                "content": dump(
                                    {
                                        "error": "duplicate_read_skipped",
                                        "message": "查询已完成，请复用已有结果。",
                                    }
                                ),
                            }
                        )
                        continue
                    seen.add(call_hash)
                    value = self.tools.execute(actor, call["name"], arguments)
                    self._guard(actor, run, deadline)
                    reject_secrets(value)
                    usage["tool_calls"] += 1
                    observations.append({"tool": call["name"], "result": value})
                    with self.store.connect(write=True) as db:
                        current = db.execute(
                            "SELECT status,cancel FROM runs WHERE id=? AND tenant=? AND actor=?",
                            (run, actor.tenant, actor.id),
                        ).fetchone()
                        if current["cancel"] or current["status"] != "running":
                            raise Problem(409, "cancelled")
                        self.store.event(
                            db,
                            actor.tenant,
                            run,
                            "tool_result",
                            {"tool": call["name"], "arguments": arguments, "result": value},
                        )
                        db.execute(
                            "UPDATE runs SET usage=? WHERE id=? AND tenant=?",
                            (dump(usage), run, actor.tenant),
                        )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id", "reference"),
                            "content": _model_tool_content(call["name"], value),
                        }
                    )
            else:
                raise Problem(409, "step_budget_exceeded")
        except Problem as exc:
            status = (
                "cancelled"
                if exc.code == "cancelled"
                else "budget_exceeded"
                if "budget" in exc.code or "deadline" in exc.code
                else "failed"
            )
            result["error"] = exc.code
        except Exception:
            result["error"] = "runtime_failed"
        with self.store.connect(write=True) as db:
            current = db.execute(
                "SELECT status,cancel FROM runs WHERE id=? AND tenant=? AND actor=?",
                (run, actor.tenant, actor.id),
            ).fetchone()
            if current["status"] in TERMINAL:
                # Aegis may already have fenced this execution. Never revive its result.
                return
            if current["cancel"]:
                status = "cancelled"
                result = {"error": "cancelled", "answer": "", "citations": []}
            db.execute(
                "UPDATE runs SET status=?,result=?,usage=?,updated=? "
                "WHERE id=? AND tenant=? AND actor=?",
                (status, dump(result), dump(usage), time.time(), run, actor.tenant, actor.id),
            )
            self.store.event(
                db,
                actor.tenant,
                run,
                status,
                {"result": result, "usage": usage, "trace_summary": redact(status)},
            )
