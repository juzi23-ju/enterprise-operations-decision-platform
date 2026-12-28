"""Opt-in typed applicability gate for published synthetic case evidence."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from operations.knowledge import Knowledge
from operations.schemas import Strict
from operations.security import reject_secrets
from operations.storage import digest
from operations.vn2_flywheel import evaluate_gate


class ScopeLine(Strict):
    store_id: str = Field(min_length=1, max_length=64)
    product_id: str = Field(min_length=1, max_length=64)
    quantity_band: str = Field(pattern=r"^(0|1-5|6-10|11-20|21-50|51-100|q[1-9][0-9]{2,5})$")


class CaseScope(Strict):
    schema_version: Literal["case-scope-v1"] = "case-scope-v1"
    domain: Literal["vn2"] = "vn2"
    intent: Literal["replenishment_comparison"] = "replenishment_comparison"
    objective: Literal["paired_total_cost"] = "paired_total_cost"
    policy_version: str = Field(min_length=1, max_length=64)
    data_version: str = Field(min_length=1, max_length=64)
    as_of_week: int = Field(ge=1, le=133, strict=True)
    cycle_weeks: int = Field(ge=1, le=8, strict=True)
    lines: list[ScopeLine] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def ordered_unique(self):
        pairs = [(r.store_id, r.product_id) for r in self.lines]
        if pairs != sorted(set(pairs)):
            raise ValueError("scope requires sorted unique store/product pairs")
        return self


def band(quantity):
    if type(quantity) is not int or quantity < 0 or quantity > 100000:
        raise ValueError("invalid quantity")
    for limit, label in (
        (0, "0"),
        (5, "1-5"),
        (10, "6-10"),
        (20, "11-20"),
        (50, "21-50"),
        (100, "51-100"),
    ):
        if quantity <= limit:
            return label
    return f"q{quantity}"  # large quantities require exact match


def scope_from_payload(payload, data_version):
    """Trusted server payload only. Wide or invalid scopes abstain from case retrieval."""
    try:
        lines = sorted(payload["lines"], key=lambda r: (r["store_id"], r["product_id"]))
        return CaseScope(
            policy_version=payload["candidate_id"],
            data_version=data_version,
            as_of_week=payload["as_of_week"],
            cycle_weeks=payload["cycle_weeks"],
            lines=[
                ScopeLine(
                    store_id=r["store_id"],
                    product_id=r["product_id"],
                    quantity_band=band(r["quantity"]),
                )
                for r in lines
            ],
        )
    except (KeyError, TypeError, ValueError):
        return None


def case_doc(identifier):
    return identifier.lower().startswith(("case_", "case-seed-"))


def match_scope(saved, requested):
    if any(
        getattr(saved, k) != getattr(requested, k)
        for k in (
            "domain",
            "intent",
            "objective",
            "policy_version",
            "data_version",
            "cycle_weeks",
            "lines",
        )
    ):
        return False
    return saved.as_of_week <= requested.as_of_week


def _query_conflict(query, scope):
    """Conservative text consistency check; the authenticated proposal remains authoritative.

    Recognizes explicit IDs in the same numeric namespaces as the proposal. It is not
    a general entity linker, nor a free-text authorization mechanism.
    """
    text = query.casefold()
    namespaces = {}
    for line in scope.lines:
        for value in (line.store_id, line.product_id):
            identifier = value.casefold()
            match = re.fullmatch(r"([a-z][a-z_-]*?)[0-9]+", identifier)
            if match:
                namespaces.setdefault(match[1], set()).add(identifier)
    for prefix, expected in namespaces.items():
        explicit = set(re.findall(rf"(?<![a-z0-9_-]){re.escape(prefix)}[0-9]+(?![a-z0-9_-])", text))
        if explicit - expected:
            return "query_entity_conflict"
    # This preview is for replenishment comparison, not IT, HR, games or legal expenses.
    # Explicit out-of-domain subject matter is conservatively refused, even on a valid proposal.
    if re.search(
        r"服务器|云主机|数据库|连接池|sql\s*索引|api\s*调用|吞吐[率量]|"
        r"软件研发|前端(?:界面|代码)|游戏道具|员工工资|员工的工资|备货员的工资|"
        r"劳动合同|诉讼|法律赔偿|server hardware|database index|connection pool|"
        r"game items|employee salary|litigation",
        text,
    ):
        return "query_outside_case_domain"
    return None


def _case_comparison_query(query):
    """A bounded retry only for explicit inventory-decision evidence requests."""
    text = query.casefold()
    if re.search(r"提案编号|提案id|proposal_id", text):
        return False  # preserve the original exact-reference lookup
    domain = re.search(r"补货|备货|订货|进货|库存|replenish|inventory|stock", text)
    evidence = re.search(
        r"成本|费用|支出|服务率|满足率|案例|历史|回测|对照|审核|经验|"
        r"cost|evidence|compar|histor|review|fill rate|service",
        text,
    )
    return bool(domain and evidence)


def _compact_document(document, saved):
    """Ranking-only projection of a verified published case, never a citation."""
    entities = "；".join(
        f"门店 {line.store_id} 商品 {line.product_id} 数量区间 {line.quantity_band}"
        for line in saved.lines
    )
    # Place the evidence before verbose metadata; the neural ranker truncates at 256 tokens.
    metric_lines = [
        line
        for line in document["body"].splitlines()
        if line.startswith(("配对成本（EUR）：", "fill_rate：", "目标：", "安全门："))
    ]
    body = "\n".join(
        [
            "历史补货方案 独立审核案例 配对成本与服务率对照",
            *metric_lines,
            f"适用场景：{entities}；补货周期 {saved.cycle_weeks} 周",
            f"策略 {saved.policy_version} 数据 {saved.data_version} 时点 第{saved.as_of_week}周",
            "合成回测证据，仅供候选参考，不自动执行。",
        ]
    )
    return {**document, "body": body}


class _View(Knowledge):
    """Rank a fixed authorized subset; no metadata or hits are cached across scope checks."""

    def __init__(self, source, predicate, factory, projection=None):
        super().__init__(source.store, bundle_factory=factory)
        self.source = source
        self.predicate = predicate
        self.projection = projection

    def documents(self, actor):
        documents = [d for d in self.source.documents(actor) if self.predicate(d)]
        return [self.projection(d) for d in documents] if self.projection else documents


class CaseGate:
    def __init__(self, source, *, enable_compact_retry=True, enable_query_guard=True):
        self.source = source
        self.enable_compact_retry = enable_compact_retry
        self.enable_query_guard = enable_query_guard
        self.store = source.store

    def _bundle(self):
        with self.source._lock:
            if self.source._bundle is None:
                self.source._bundle = self.source._factory()
            return self.source._bundle

    def eligible(self, actor, scope):
        return set(self._eligible_scopes(actor, scope))

    def _eligible_scopes(self, actor, scope):
        if scope is None:
            return {}
        docs = {d["id"]: d for d in self.source.documents(actor) if case_doc(d["id"])}
        allowed = {}
        with self.store.connect() as db:
            rows = db.execute(
                "SELECT * FROM vn2_cases WHERE tenant=? AND status='published' "
                "ORDER BY id LIMIT 201",
                (actor.tenant,),
            ).fetchall()
            if len(rows) > 200:
                return {}  # explicit bounded, fail closed, never truncate a permitted case set
            for row in rows:
                doc = docs.get(row["doc_id"])
                if (
                    not doc
                    or doc["version"] != row["doc_version"]
                    or row["data_origin"]
                    not in ("synthetic:vn2_execution", "synthetic:vn2_flywheel")
                    or row["verdict"] != "pass"
                    or row["review_decision"] != "approved"
                    or not row["reviewer"]
                    or row["reviewer"] == row["created_by"]
                    or not row["verified_by"]
                    or row["verified_by"] == row["created_by"]
                    or not row["promoted_by"]
                    or row["promoted_by"] == row["created_by"]
                ):
                    continue
                try:
                    evidence = json.loads(row["evidence"])
                    if digest(evidence) != row["evidence_hash"]:
                        continue
                    metadata = evidence["retrieval_scope"]
                    if not isinstance(metadata, dict) or set(metadata) != set(
                        CaseScope.model_fields
                    ):
                        continue
                    saved = CaseScope.model_validate(metadata)
                    if (
                        saved.as_of_week != row["as_of_week"]
                        or saved.policy_version != row["policy_version"]
                        or saved.data_version != row["data_version"]
                        or not match_scope(saved, scope)
                    ):
                        continue
                    if evaluate_gate(evidence)["verdict"] != "pass":
                        continue
                    windows = evidence["backtests"]["windows"]
                    if not windows or any(
                        type(w["as_of_week"]) is not int or w["as_of_week"] > scope.as_of_week
                        for w in windows
                    ):
                        continue
                    event = db.execute(
                        "SELECT detail FROM vn2_case_events WHERE tenant=? "
                        "AND case_id=? AND action='promoted' AND version=?",
                        (actor.tenant, row["id"], row["version"]),
                    ).fetchone()
                    if not event:
                        continue
                    detail = json.loads(event["detail"])
                    if (
                        detail.get("doc_id") != doc["id"]
                        or detail.get("doc_version") != doc["version"]
                        or detail.get("doc_digest") != doc["digest"]
                    ):
                        continue
                    allowed[doc["id"]] = saved
                except (KeyError, TypeError, ValueError, ValidationError):
                    continue
        return allowed

    def search(self, actor, query, scope, strategy="rerank", top_k=3):
        reject_secrets(query)
        rule_view = _View(self.source, lambda d: not case_doc(d["id"]), self._bundle)
        rule_results = rule_view.search(actor, query, strategy=strategy, top_k=top_k)
        allowed = self._eligible_scopes(actor, scope)
        conflict = _query_conflict(query, scope) if allowed and self.enable_query_guard else None
        if conflict:
            return {
                "rules": rule_results,
                "cases": [],
                "case_abstain": True,
                "case_abstain_reason": conflict,
                "eligible_cases": len(allowed),
                "candidate_only": True,
                "scope_verified": True,
                "decision_authority": "none",
                "case_degraded": False,
                "case_latency_ms": 0.0,
                "case_retrieval_path": "query_guard",
            }
        case_view = _View(self.source, lambda d: d["id"] in allowed, self._bundle)
        case_results = case_view.search(actor, query, strategy=strategy, top_k=top_k)
        latency = case_results["latency_ms"]
        path = "raw"
        if (
            self.enable_compact_retry
            and allowed
            and case_results["strategy"] == "rerank"
            and case_results["abstain"]
            and not case_results["degraded"]
            and _case_comparison_query(query)
        ):
            compact = _View(
                self.source,
                lambda d: d["id"] in allowed,
                self._bundle,
                lambda d: _compact_document(d, allowed[d["id"]]),
            )
            case_results = compact.search(actor, query, strategy="rerank", top_k=top_k)
            latency += case_results["latency_ms"]
            path = "compact_scope_retry"
        # Match current publication state and original canonical citation, never a projection.
        after = self.eligible(actor, scope)
        originals = {d["id"]: d for d in self.source.documents(actor) if d["id"] in after}
        hits = []
        if not case_results["abstain"] and not case_results["degraded"]:
            for hit in case_results["hits"]:
                doc = originals.get(hit["id"])
                if (
                    doc
                    and hit["score"] >= case_results["abstain_threshold"]
                    and doc["version"] == hit["version"]
                    and doc["digest"] == hit["digest"]
                    and self.source.verify(actor, hit["citation"])
                ):
                    hits.append({**hit, "title": doc["title"], "body": doc["body"]})
        reason = None
        if not hits:
            if scope is None:
                reason = "scope_unavailable"
            elif not allowed:
                reason = "no_applicable_case"
            elif case_results["degraded"]:
                reason = "neural_degraded"
            elif case_results["abstain"]:
                reason = case_results["abstain_reason"]
            else:
                reason = "retracted_or_below_threshold"
        return {
            "rules": rule_results,
            "cases": hits,
            "case_abstain": not hits,
            "case_abstain_reason": reason,
            "eligible_cases": len(allowed),
            "candidate_only": True,
            "scope_verified": scope is not None,
            "decision_authority": "none",
            "case_degraded": case_results["degraded"],
            "case_latency_ms": round(latency, 2),
            "case_retrieval_path": path,
        }
