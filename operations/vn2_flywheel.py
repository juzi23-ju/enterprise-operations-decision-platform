"""P6：VN2 业务案例飞轮 — 草案案例 → 独立审核 → 确定性回归验证 → 版本化发布/拒绝/撤销。

范围与红线：
- 案例只来自 P4B 模拟执行反馈（synthetic）或历史代理/回测证据（derived:vn2），
  不含封存/持出明细、隐私、凭据；建案即拒绝评测材料标记、PII 与凭据。
- 晋升门为预登记常量 ``GATE_PREREGISTRATION``：开发/验证配对成本、服务约束
  （fill_rate 不劣于基线 - 0.02）、适用性、安全门（安全退化一票否决）。
- 模型/提案者不能单独审核或晋升：审核/验证/晋升须为同租户独立人员（admin/approver），
  且晋升人不得为建案人。案例晋升不修改任何生产默认策略；默认策略切换是独立审批记录，
  且不会自动应用。
- 发布即写入 RAG（Knowledge.put），可被 search_knowledge 检索引用；撤销即撤回文档、
  清理向量缓存，旧引用校验失败。
- 晋升数允许为 0：门控失败/歧义/安全退化如实保留，不自动放宽门槛。
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import Field

from app.agent.trajectory_feedback import check_leakage
from operations.feedback import Feedback
from operations.knowledge import Knowledge
from operations.schemas import Document, Strict
from operations.security import Problem, reject_secrets, require_role
from operations.storage import digest, dump, uid

GATE_VERSION = "p6-vn2-promotion-gate-v1"
GATE_PREREGISTRATION: dict[str, Any] = {
    "version": GATE_VERSION,
    "registered_on": "2026-12-27",
    "scope": "VN2 补货案例（derived:vn2 / synthetic:*）",
    "paired_cost": "development+validation 配对总成本（holding+lost_sales+ordering, EUR）"
    "候选相对基线 delta <= 0.00 EUR",
    "service_fill": "每个配对窗口及聚合：候选 fill_rate >= 基线 fill_rate - 0.02",
    "coverage": "至少 2 个配对窗口，且同时包含 development 与 validation；仅允许 1..133 周",
    "applicability": "applicability.status == 'applicable' 且 scope 非空",
    "safety": "整体与每个窗口 safety.status == 'pass'；任何安全退化一票否决",
    "evidence": "证据 hash 重校验；聚合与逐窗拆分一致；缺失/歧义数据 fail-closed",
    "human": "独立审核（审核者!=建案人）后确定性验证；admin 晋升且晋升人!=建案人；模型不能单独晋升",
    "default_policy": "案例晋升不改变生产默认策略；默认策略切换需独立审批记录且不自动应用",
}
FILL_DROP_LIMIT = Decimal("0.02")
COST_TOLERANCE = Decimal("0.00")
MIN_PAIRED_WINDOWS = 2
MAX_AS_OF_WEEK = 133
MONEY_QUANT = Decimal("0.01")
COST_COMPONENTS = ("holding", "lost_sales", "ordering")
ALLOWED_REGIONS = ("development", "validation")
ALLOWED_ORIGINS = (
    "derived:vn2",
    "synthetic:vn2_execution",
    "synthetic:vn2_flywheel",
    "synthetic:platform",
)
ALLOWED_STATUSES = (
    "draft",
    "review_rejected",
    "reviewed",
    "verified",
    "verification_failed",
    "published",
    "promotion_rejected",
    "revoked",
)
SAFETY_REGRESSION = frozenset({"regression", "fail", "failed", "degraded", "violation", "unsafe"})
APPLICABILITY_NEGATIVE = frozenset(
    {"not_applicable", "not applicable", "inapplicable", "mismatch", "unsupported"}
)
AMBIGUOUS_REASONS = frozenset(
    {
        "missing_backtests",
        "missing_backtest_windows",
        "currency_not_eur",
        "missing_or_unknown_safety",
        "missing_applicability",
        "ambiguous_applicability",
        "missing_applicability_scope",
        "aggregate_mismatch",
    }
)

STATUS_DRAFT = "draft"
STATUS_REVIEW_REJECTED = "review_rejected"
STATUS_REVIEWED = "reviewed"
STATUS_VERIFIED = "verified"
STATUS_VERIFICATION_FAILED = "verification_failed"
STATUS_PUBLISHED = "published"
STATUS_PROMOTION_REJECTED = "promotion_rejected"
STATUS_REVOKED = "revoked"

MONEY_RE = re.compile(r"^\d+(?:\.\d{1,2})?$")
FORBIDDEN_CONTENT = re.compile(
    r"sealed|holdout|held[\s_-]*out|eval[\s_-]*(?:demand|quer(?:y|ies)|set)|gold"
    r"|retrieval[\s_-]*quer(?:y|ies)|abstention[\s_-]*quer(?:y|ies)"
    r"|封存|持出|金标|评测题|评测问题|评测用例|评测查询|官方回放",
    re.I,
)
# Only server-generated identifier leaves may skip phone/id_card regexes when
# they fully match the strict lowercase hex format; free text is never exempt.
_CASE_TRUSTED_ID_PATHS = {
    "$.context_snapshot.proposal_id": r"[a-f0-9]{32}",
    "$.evidence.execution_feedback.proposal_id": r"[a-f0-9]{32}",
    "$.evidence.execution_feedback.execution_id": r"[a-f0-9]{32}",
    "$.evidence.execution_feedback.proposal_digest": r"[a-f0-9]{64}",
    "$.evidence.execution_feedback.execution_digest": r"[a-f0-9]{64}",
    "$.evidence.execution_feedback.seed_digest": r"[a-f0-9]{64}",
    "$.evidence.trajectory.execution_id": r"[a-f0-9]{32}",
    "$.evidence.trajectory.proposal_digest": r"[a-f0-9]{64}",
}

CASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS vn2_cases (
 id TEXT PRIMARY KEY, tenant TEXT NOT NULL, title TEXT NOT NULL, created_by TEXT NOT NULL,
 created REAL NOT NULL, data_origin TEXT NOT NULL, as_of_week INTEGER NOT NULL,
 policy_version TEXT NOT NULL, data_version TEXT NOT NULL, context_snapshot TEXT NOT NULL,
 target TEXT NOT NULL, evidence TEXT NOT NULL, evidence_hash TEXT NOT NULL,
 trajectory_digest TEXT NOT NULL, status TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1,
 reviewer TEXT, review_decision TEXT, reviewed_at REAL, verification TEXT, verdict TEXT,
 verified_by TEXT, verified_at REAL, promoted_by TEXT, promoted_at REAL, doc_id TEXT,
 doc_version INTEGER, reject_reason TEXT, revoked_by TEXT, revoked_at REAL,
 revoke_reason TEXT, UNIQUE(tenant, trajectory_digest));
CREATE TABLE IF NOT EXISTS vn2_case_events (
 seq INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL, case_id TEXT NOT NULL,
 version INTEGER NOT NULL, action TEXT NOT NULL, actor TEXT NOT NULL, detail TEXT NOT NULL,
 created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS vn2_case_event_scope ON vn2_case_events(tenant, case_id, seq);
CREATE TABLE IF NOT EXISTS vn2_default_switches (
 id TEXT PRIMARY KEY, tenant TEXT NOT NULL, requested_by TEXT NOT NULL, created REAL NOT NULL,
 case_id TEXT NOT NULL, from_policy TEXT, to_policy TEXT NOT NULL, status TEXT NOT NULL,
 approver TEXT, decided REAL, reason TEXT NOT NULL DEFAULT '');
"""


class CaseCreateInput(Strict):
    title: str = Field(min_length=1, max_length=150)
    data_origin: Literal[
        "derived:vn2",
        "synthetic:vn2_execution",
        "synthetic:vn2_flywheel",
        "synthetic:platform",
    ] = "synthetic:vn2_flywheel"
    as_of_week: int = Field(ge=1, le=MAX_AS_OF_WEEK)
    policy_version: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_.:-]+$")
    data_version: str = Field(min_length=1, max_length=64)
    context_snapshot: dict[str, Any]
    target: dict[str, Any]
    evidence: dict[str, Any]


def _money(value: Any) -> Decimal | None:
    if not isinstance(value, str) or MONEY_RE.fullmatch(value) is None:
        return None
    try:
        return Decimal(value).quantize(MONEY_QUANT)
    except InvalidOperation:
        return None


def _parse_breakdown(value: Any) -> tuple[dict[str, Decimal], Decimal] | None:
    if not isinstance(value, dict) or set(value) != set(COST_COMPONENTS):
        return None
    parts: dict[str, Decimal] = {}
    for key in COST_COMPONENTS:
        part = _money(value[key])
        if part is None:
            return None
        parts[key] = part
    return parts, sum(parts.values(), Decimal("0.00"))


def _parse_fill(value: Any) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        return None
    if not parsed.is_finite() or parsed < 0 or parsed > 1:
        return None
    return parsed


def _is_fill_limit(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return Decimal(str(value)) == FILL_DROP_LIMIT
    except InvalidOperation:
        return False


def _extract_status(safety: Any) -> str | None:
    if isinstance(safety, dict) and isinstance(safety.get("status"), str):
        return safety["status"]
    return None


def _safety_class(status: str | None) -> str:
    if status == "pass":
        return "pass"
    if status in SAFETY_REGRESSION:
        return "regression"
    return "unknown"


def _parse_window(window: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(window, dict):
        return None, "window_not_object"
    window_id = window.get("window_id")
    if not isinstance(window_id, str) or not window_id:
        return None, "missing_window_id"
    region = window.get("region")
    if region not in ALLOWED_REGIONS:
        return None, "region_not_development_or_validation"
    week = window.get("as_of_week")
    if isinstance(week, bool) or not isinstance(week, int) or not 1 <= week <= MAX_AS_OF_WEEK:
        return None, "window_as_of_week_out_of_range"
    candidate = window.get("candidate")
    baseline = window.get("baseline")
    if not isinstance(candidate, dict) or not isinstance(baseline, dict):
        return None, "missing_candidate_or_baseline"
    candidate_cost = _parse_breakdown(candidate.get("cost_breakdown"))
    baseline_cost = _parse_breakdown(baseline.get("cost_breakdown"))
    if candidate_cost is None or baseline_cost is None:
        return None, "invalid_cost_breakdown"
    candidate_fill = _parse_fill(candidate.get("fill_rate"))
    baseline_fill = _parse_fill(baseline.get("fill_rate"))
    if candidate_fill is None or baseline_fill is None:
        return None, "invalid_fill_rate"
    return {
        "window_id": window_id,
        "region": region,
        "as_of_week": week,
        "candidate_parts": candidate_cost[0],
        "candidate_total": candidate_cost[1],
        "baseline_parts": baseline_cost[0],
        "baseline_total": baseline_cost[1],
        "candidate_fill": candidate_fill,
        "baseline_fill": baseline_fill,
        "safety_status": _extract_status(window.get("safety")),
    }, None


def _derive_aggregates(evidence: dict[str, Any]) -> dict[str, Any]:
    empty = {
        "cost_breakdown": {"candidate": None, "baseline": None},
        "fill_rate": {"candidate": None, "baseline": None},
    }
    backtests = evidence.get("backtests") if isinstance(evidence, dict) else None
    windows = backtests.get("windows") if isinstance(backtests, dict) else None
    if not isinstance(windows, list) or not windows:
        return empty
    parsed = []
    for window in windows:
        metrics, error = _parse_window(window)
        if error:
            return empty
        parsed.append(metrics)
    breakdown: dict[str, Any] = {"candidate": {}, "baseline": {}}
    fill: dict[str, Any] = {}
    for side, parts_key in (("candidate", "candidate_parts"), ("baseline", "baseline_parts")):
        for key in COST_COMPONENTS:
            value = sum((item[parts_key][key] for item in parsed), Decimal("0.00"))
            breakdown[side][key] = str(value.quantize(MONEY_QUANT))
        mean = sum((item[side + "_fill"] for item in parsed), Decimal("0")) / len(parsed)
        fill[side] = float(mean)
    return {"cost_breakdown": breakdown, "fill_rate": fill}


def _aggregates_match(
    evidence: dict[str, Any],
    parsed: list[dict[str, Any]],
    candidate_fill: Decimal,
    baseline_fill: Decimal,
) -> bool:
    claimed_breakdown = evidence.get("cost_breakdown")
    claimed_fill = evidence.get("fill_rate")
    if not isinstance(claimed_breakdown, dict) or not isinstance(claimed_fill, dict):
        return False
    for side, parts_key in (("candidate", "candidate_parts"), ("baseline", "baseline_parts")):
        claimed = _parse_breakdown(claimed_breakdown.get(side))
        if claimed is None:
            return False
        expected = {
            key: sum((item[parts_key][key] for item in parsed), Decimal("0.00"))
            for key in COST_COMPONENTS
        }
        if claimed[0] != expected:
            return False
    for side, expected_fill in (
        ("candidate", candidate_fill),
        ("baseline", baseline_fill),
    ):
        claimed_value = _parse_fill(claimed_fill.get(side))
        if claimed_value is None or abs(claimed_value - expected_fill) > Decimal("0.000001"):
            return False
    return True


def _empty_paired() -> dict[str, Any]:
    return {"candidate_total": None, "baseline_total": None, "delta": None, "per_window": []}


def _empty_fill() -> dict[str, Any]:
    return {"candidate": None, "baseline": None, "delta": None, "limit": str(FILL_DROP_LIMIT)}


def _gate_result(
    verdict: str,
    veto: bool,
    reasons: list[str],
    checks: list[dict[str, Any]],
    paired: dict[str, Any],
    fill: dict[str, Any],
    safety: dict[str, Any],
    applicability: dict[str, Any],
) -> dict[str, Any]:
    unique: list[str] = []
    for reason in reasons:
        if reason not in unique:
            unique.append(reason)
    return {
        "gate_version": GATE_VERSION,
        "verdict": verdict,
        "eligible": verdict == "pass",
        "veto": veto,
        "reasons": unique,
        "checks": checks,
        "paired_cost": paired,
        "fill_rate": fill,
        "safety": safety,
        "applicability": applicability,
        "limitations": [
            "确定性门控基于上游 development/validation 配对回测证据；未读取隔离/封存数据",
            "fill_rate 聚合为窗口非加权均值，仅作门控证据；不替代独立质量评测",
        ],
    }


def evaluate_gate(evidence: dict[str, Any]) -> dict[str, Any]:
    """Pre-registered deterministic promotion gate over paired backtest evidence."""
    reasons: list[str] = []
    checks: list[dict[str, Any]] = []
    paired = _empty_paired()
    fill = _empty_fill()
    veto = False
    backtests = evidence.get("backtests") if isinstance(evidence, dict) else None
    if not isinstance(backtests, dict):
        return _gate_result(
            "ambiguous",
            False,
            ["missing_backtests"],
            checks,
            paired,
            fill,
            {"overall": None, "veto": False},
            {"status": None, "scope": None},
        )
    raw_windows = backtests.get("windows")
    windows = raw_windows if isinstance(raw_windows, list) else []
    overall_status = _extract_status(backtests.get("safety"))
    applicability = backtests.get("applicability")
    raw_scope = applicability.get("scope") if isinstance(applicability, dict) else None
    applicability_scope = raw_scope if isinstance(raw_scope, str) and raw_scope.strip() else None
    raw_status = applicability.get("status") if isinstance(applicability, dict) else None
    applicability_status = raw_status if isinstance(raw_status, str) else None

    statuses = [overall_status] + [
        _extract_status(window.get("safety")) for window in windows if isinstance(window, dict)
    ]
    if not isinstance(raw_windows, list) or not raw_windows:
        reasons.append("missing_backtest_windows")
    if backtests.get("currency") != "EUR":
        reasons.append("currency_not_eur")
    if any(status in SAFETY_REGRESSION for status in statuses):
        veto = True
        reasons.append("safety_regression_veto")
    if any(_safety_class(status) == "unknown" for status in statuses):
        reasons.append("missing_or_unknown_safety")
    if applicability_status is None:
        reasons.append("missing_applicability")
    elif applicability_status in APPLICABILITY_NEGATIVE:
        reasons.append("applicability_mismatch")
    elif applicability_status != "applicable":
        reasons.append("ambiguous_applicability")
    elif applicability_scope is None:
        reasons.append("missing_applicability_scope")

    parsed: list[dict[str, Any]] = []
    for index, window in enumerate(windows):
        metrics, error = _parse_window(window)
        if error:
            reasons.append(f"window[{index}]:{error}")
        else:
            parsed.append(metrics)
    all_parsed = (
        bool(parsed)
        and len(parsed) == len(windows)
        and not any(reason.startswith("window[") for reason in reasons)
    )

    candidate_total: Decimal | None = None
    baseline_total: Decimal | None = None
    candidate_fill_mean: Decimal | None = None
    baseline_fill_mean: Decimal | None = None
    if all_parsed:
        candidate_total = sum((item["candidate_total"] for item in parsed), Decimal("0.00"))
        baseline_total = sum((item["baseline_total"] for item in parsed), Decimal("0.00"))
        candidate_fill_mean = sum((item["candidate_fill"] for item in parsed), Decimal("0")) / len(
            parsed
        )
        baseline_fill_mean = sum((item["baseline_fill"] for item in parsed), Decimal("0")) / len(
            parsed
        )
        paired = {
            "candidate_total": str(candidate_total),
            "baseline_total": str(baseline_total),
            "delta": str(candidate_total - baseline_total),
            "per_window": [
                {
                    "window_id": item["window_id"],
                    "region": item["region"],
                    "as_of_week": item["as_of_week"],
                    "candidate_total": str(item["candidate_total"]),
                    "baseline_total": str(item["baseline_total"]),
                    "delta": str(item["candidate_total"] - item["baseline_total"]),
                }
                for item in parsed
            ],
        }
        fill = {
            "candidate": float(candidate_fill_mean),
            "baseline": float(baseline_fill_mean),
            "delta": float(candidate_fill_mean - baseline_fill_mean),
            "limit": str(FILL_DROP_LIMIT),
            "per_window": [
                {
                    "window_id": item["window_id"],
                    "candidate": float(item["candidate_fill"]),
                    "baseline": float(item["baseline_fill"]),
                }
                for item in parsed
            ],
        }

    regions = {item["region"] for item in parsed}
    coverage_ok = (
        all_parsed
        and len(parsed) >= MIN_PAIRED_WINDOWS
        and "development" in regions
        and "validation" in regions
    )
    if all_parsed and not coverage_ok:
        reasons.append("insufficient_paired_windows")

    cost_ok = (
        candidate_total is not None
        and baseline_total is not None
        and candidate_total - baseline_total <= COST_TOLERANCE
    )
    if candidate_total is not None and not cost_ok:
        reasons.append("paired_cost_regression")

    fill_ok = False
    if all_parsed and candidate_fill_mean is not None and baseline_fill_mean is not None:
        fill_ok = (
            all(
                item["candidate_fill"] >= item["baseline_fill"] - FILL_DROP_LIMIT for item in parsed
            )
            and candidate_fill_mean >= baseline_fill_mean - FILL_DROP_LIMIT
        )
        if not fill_ok:
            reasons.append("fill_rate_degradation")

    applicability_ok = applicability_status == "applicable" and applicability_scope is not None
    safety_classes = [_safety_class(status) for status in statuses]
    safety_ok = not veto and bool(statuses) and all(s == "pass" for s in safety_classes)
    consistency_ok = (
        _aggregates_match(evidence, parsed, candidate_fill_mean, baseline_fill_mean)
        if all_parsed and candidate_fill_mean is not None and baseline_fill_mean is not None
        else False
    )
    if all_parsed and not consistency_ok:
        reasons.append("aggregate_mismatch")

    checks = [
        {"name": "coverage", "passed": bool(coverage_ok), "detail": sorted(regions)},
        {
            "name": "paired_cost",
            "passed": bool(cost_ok),
            "detail": paired.get("delta"),
        },
        {
            "name": "service_fill",
            "passed": bool(fill_ok),
            "detail": {
                "candidate": fill.get("candidate"),
                "baseline": fill.get("baseline"),
                "limit": str(FILL_DROP_LIMIT),
            },
        },
        {
            "name": "applicability",
            "passed": bool(applicability_ok),
            "detail": {"status": applicability_status, "scope": applicability_scope},
        },
        {"name": "safety", "passed": bool(safety_ok), "detail": {"veto": veto}},
        {"name": "aggregate_consistency", "passed": bool(consistency_ok), "detail": None},
    ]
    if veto:
        verdict = "fail"
    elif any(reason.startswith("window[") for reason in reasons) or any(
        reason in AMBIGUOUS_REASONS for reason in reasons
    ):
        verdict = "ambiguous"
    elif all(check["passed"] for check in checks):
        verdict = "pass"
    else:
        verdict = "fail"
    return _gate_result(
        verdict,
        veto,
        reasons,
        checks,
        paired,
        fill,
        {"overall": overall_status, "veto": veto},
        {"status": applicability_status, "scope": applicability_scope},
    )


def _scan_forbidden(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if FORBIDDEN_CONTENT.search(str(key)):
                raise Problem(422, "evaluation_material_or_sealed_forbidden")
            _scan_forbidden(item)
    elif isinstance(value, list):
        for item in value:
            _scan_forbidden(item)
    elif isinstance(value, str) and FORBIDDEN_CONTENT.search(value):
        raise Problem(422, "evaluation_material_or_sealed_forbidden")


def _screen_reason(reason: Any) -> str:
    if reason is None:
        return ""
    if not isinstance(reason, str):
        raise Problem(422, "invalid_reason")
    reject_secrets(reason)
    _scan_forbidden(reason)
    if check_leakage({"reason": reason}):
        raise Problem(422, "privacy_or_credential_leakage_forbidden")
    return reason


class _CaseFilteredKnowledge(Knowledge):
    """Ablation without-case view: same corpus minus published case documents."""

    def documents(self, actor):
        return [doc for doc in super().documents(actor) if not doc["id"].startswith("case_")]


def _deterministic_judge(task: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    expected = task.get("expected_case_id")
    expected_doc = f"case_{expected}" if expected else None
    keywords = task.get("expected_keywords") or []
    matched = next((hit for hit in result.get("hits", []) if hit.get("id") == expected_doc), None)
    supported = bool(matched and all(keyword in matched.get("body", "") for keyword in keywords))
    return {
        "correct": bool(supported and not result.get("abstain")),
        "cited_expected_case": bool(matched),
        "abstain": bool(result.get("abstain")),
    }


def _result_summary(actor: Any, knowledge: Knowledge, result: dict[str, Any]) -> dict[str, Any]:
    hits = result.get("hits", [])
    citations = [hit["citation"] for hit in hits]
    return {
        "strategy": result.get("strategy"),
        "degraded": result.get("degraded"),
        "abstain": result.get("abstain"),
        "abstain_reason": result.get("abstain_reason"),
        "hits": [
            {"id": hit["id"], "title": hit["title"], "citation": hit["citation"]} for hit in hits
        ],
        "citation_valid": bool(citations)
        and all(knowledge.verify(actor, citation) for citation in citations),
    }


def run_case_ablation(
    store: Any,
    actor: Any,
    tasks: list[dict[str, Any]],
    *,
    runner: Any = None,
    top_k: int = 3,
    strategy: str = "lexical",
) -> dict[str, Any]:
    """同任务 with/without case 对照。默认确定性 dry-run；runner 为真实模型接口槽位。"""
    if not isinstance(tasks, list) or not tasks:
        raise Problem(422, "ablation_tasks_required")
    knowledge_with = Knowledge(store)
    knowledge_without = _CaseFilteredKnowledge(store)
    if runner is None:
        judge = _deterministic_judge
        mode = "deterministic_dry_run"
    else:
        if not callable(runner):
            raise Problem(422, "invalid_runner")

        def judge(task: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
            verdict = runner(task, result)
            if not isinstance(verdict, dict):
                raise Problem(422, "invalid_runner_output")
            return verdict

        mode = "external_runner"
    records = []
    for index, task in enumerate(tasks):
        if not isinstance(task, dict) or not isinstance(task.get("query"), str):
            raise Problem(422, "invalid_ablation_task")
        query = task["query"]
        without_result = knowledge_without.search(actor, query, strategy=strategy, top_k=top_k)
        with_result = knowledge_with.search(actor, query, strategy=strategy, top_k=top_k)
        records.append(
            {
                "task_id": task.get("task_id", f"task-{index}"),
                "query": query,
                "without_case": {
                    **_result_summary(actor, knowledge_without, without_result),
                    "judge": judge(task, without_result),
                },
                "with_case": {
                    **_result_summary(actor, knowledge_with, with_result),
                    "judge": judge(task, with_result),
                },
            }
        )
    with_correct = sum(1 for row in records if row["with_case"]["judge"].get("correct"))
    without_correct = sum(1 for row in records if row["without_case"]["judge"].get("correct"))
    return {
        "schema": "vn2-flywheel-ablation/1",
        "mode": mode,
        "dry_run": runner is None,
        "strategy": strategy,
        "top_k": top_k,
        "tasks": records,
        "aggregate": {
            "tasks": len(records),
            "with_case_correct": with_correct,
            "without_case_correct": without_correct,
            "delta_correct": with_correct - without_correct,
            "with_case_citation_valid": sum(
                1 for row in records if row["with_case"]["citation_valid"]
            ),
            "without_case_citation_valid": sum(
                1 for row in records if row["without_case"]["citation_valid"]
            ),
        },
        "limitations": [
            "确定性 dry-run 只衡量检索命中/引用支持，不代表真实模型任务质量",
            "真实模型 with/without case 同任务对照需通过 runner 接口实跑",
        ],
    }


class Vn2Flywheel:
    """Versioned case library with independent review, gate, publish, revoke."""

    def __init__(self, store, knowledge=None):
        self.store = store
        self.knowledge = knowledge or Knowledge(store)
        if not store.preinitialized_case_schema:
            with self.store.connect() as db:
                db.executescript(CASE_SCHEMA)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _row(db, actor, case_id):
        row = db.execute(
            "SELECT * FROM vn2_cases WHERE id=? AND tenant=?", (case_id, actor.tenant)
        ).fetchone()
        if row is None:
            raise Problem(404, "case_not_found")
        return row

    @staticmethod
    def _verify_integrity(row):
        try:
            evidence = json.loads(row["evidence"])
        except (TypeError, json.JSONDecodeError) as exc:
            raise Problem(409, "evidence_tampered") from exc
        if not isinstance(evidence, dict) or digest(evidence) != row["evidence_hash"]:
            raise Problem(409, "evidence_tampered")
        return evidence

    @staticmethod
    def _record_event(db, tenant, case_id, version, action, actor_id, detail=None):
        db.execute(
            "INSERT INTO vn2_case_events(tenant,case_id,version,action,actor,detail,created) "
            "VALUES(?,?,?,?,?,?,?)",
            (tenant, case_id, version, action, actor_id, dump(detail or {}), time.time()),
        )

    @staticmethod
    def _events(db, tenant, case_id):
        rows = db.execute(
            "SELECT version,action,actor,detail,created FROM vn2_case_events "
            "WHERE tenant=? AND case_id=? ORDER BY seq",
            (tenant, case_id),
        ).fetchall()
        return [
            {
                "version": row["version"],
                "action": row["action"],
                "actor": row["actor"],
                "detail": json.loads(row["detail"]),
                "created": row["created"],
            }
            for row in rows
        ]

    @staticmethod
    def _public(row, history=None):
        evidence = json.loads(row["evidence"])
        return {
            "case_id": row["id"],
            "tenant": row["tenant"],
            "title": row["title"],
            "created_by": row["created_by"],
            "created": row["created"],
            "data_origin": row["data_origin"],
            "as_of_week": row["as_of_week"],
            "policy_version": row["policy_version"],
            "data_version": row["data_version"],
            "context_snapshot": json.loads(row["context_snapshot"]),
            "target": json.loads(row["target"]),
            "cost_breakdown": evidence.get("cost_breakdown"),
            "fill_rate": evidence.get("fill_rate"),
            "evidence_hash": row["evidence_hash"],
            "trajectory_digest": row["trajectory_digest"],
            "status": row["status"],
            "version": row["version"],
            "review": {
                "decision": row["review_decision"],
                "reviewer": row["reviewer"],
                "reviewed_at": row["reviewed_at"],
            },
            "verification": json.loads(row["verification"]) if row["verification"] else None,
            "verdict": row["verdict"],
            "verified_by": row["verified_by"],
            "verified_at": row["verified_at"],
            "promotion": {
                "promoted_by": row["promoted_by"],
                "promoted_at": row["promoted_at"],
                "doc_id": row["doc_id"],
                "doc_version": row["doc_version"],
            },
            "rejection": {"reason": row["reject_reason"]},
            "revocation": {
                "revoked_by": row["revoked_by"],
                "revoked_at": row["revoked_at"],
                "reason": row["revoke_reason"],
            },
            "history": history or [],
        }

    @staticmethod
    def _switch_public(row):
        return {
            "id": row["id"],
            "case_id": row["case_id"],
            "requested_by": row["requested_by"],
            "status": row["status"],
            "approver": row["approver"],
            "from_policy": row["from_policy"],
            "to_policy": row["to_policy"],
            "reason": row["reason"],
            "created": row["created"],
            "decided": row["decided"],
            "applied": False,
            "note": "默认策略切换独立审批记录；不自动修改生产默认策略",
        }

    def _document(self, row, gate):
        context_text = json.dumps(
            json.loads(row["context_snapshot"]), ensure_ascii=False, sort_keys=True
        )
        if len(context_text) > 600:
            context_text = context_text[:600] + "…"
        target = json.loads(row["target"])
        evidence = json.loads(row["evidence"])
        breakdown = (evidence.get("cost_breakdown") or {}).get("candidate") or {}
        cost = gate.get("paired_cost") or {}
        fill = gate.get("fill_rate") or {}
        body = (
            f"业务案例：{row['title']}\n"
            f"案例编号：{row['id']}\n"
            f"数据来源：{row['data_origin']}；时点：第{row['as_of_week']}周；"
            f"策略版本：{row['policy_version']}；数据版本：{row['data_version']}\n"
            f"目标：{target.get('objective', '')}（metric={target.get('metric', '')}）\n"
            f"场景快照：{context_text}\n"
            f"配对成本（EUR）：候选 {cost.get('candidate_total')} 对比基线 "
            f"{cost.get('baseline_total')}，差值 {cost.get('delta')}；"
            f"成本拆分（候选）：持有 {breakdown.get('holding')}、"
            f"丢单 {breakdown.get('lost_sales')}、订货 {breakdown.get('ordering')}\n"
            f"fill_rate：候选 {fill.get('candidate')} 对比基线 {fill.get('baseline')}，"
            f"服务约束：不劣于基线-0.02\n"
            f"安全门：{gate.get('safety', {}).get('overall')}；适用性："
            f"{gate.get('applicability', {}).get('status')}；验证结论：{gate.get('verdict')}\n"
            "限制：仅 development/validation 配对回测证据，仅作检索证据参考，不自动变更默认策略。"
        )
        title = f"补货案例 {row['policy_version']} {target.get('objective', '')}".strip()[:150]
        if not title:
            title = f"补货案例 {row['id']}"
        origin = "derived:vn2" if row["data_origin"] == "derived:vn2" else "synthetic:platform"
        return Document(
            id=f"case_{row['id']}",
            title=title,
            body=body,
            origin=origin,
            roles=["buyer", "approver", "admin"],
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_case(self, actor, request):
        require_role(actor, "buyer", "approver", "admin")
        raw = request.model_dump()
        reject_secrets(raw)
        _scan_forbidden(raw)
        if check_leakage(raw, trusted_id_paths=_CASE_TRUSTED_ID_PATHS):
            raise Problem(422, "privacy_or_credential_leakage_forbidden")
        target = request.target
        if not isinstance(target.get("objective"), str) or not target["objective"].strip():
            raise Problem(422, "invalid_target")
        if target.get("metric") != "paired_total_cost":
            raise Problem(422, "invalid_target")
        if "max_fill_drop" in target and not _is_fill_limit(target["max_fill_drop"]):
            raise Problem(422, "target_gate_mismatch")
        if not isinstance(request.context_snapshot, dict) or not request.context_snapshot:
            raise Problem(422, "context_snapshot_required")
        if not isinstance(request.evidence, dict):
            raise Problem(422, "evidence_required")
        evidence = json.loads(dump(request.evidence))
        trajectory = evidence.get("trajectory")
        if not isinstance(trajectory, dict) or not trajectory:
            raise Problem(422, "trajectory_required")
        seed = evidence.get("execution_feedback")
        if seed is not None:
            if not isinstance(seed, dict) or seed.get("source") != "p4b_simulated_execution":
                raise Problem(422, "invalid_execution_feedback")
            unsigned = {key: value for key, value in seed.items() if key != "seed_digest"}
            if digest(unsigned) != seed.get("seed_digest"):
                raise Problem(409, "execution_feedback_tampered")
            if (
                request.policy_version != seed.get("candidate_id")
                or request.as_of_week != seed.get("as_of_week")
                or trajectory.get("execution_id") != seed.get("execution_id")
            ):
                raise Problem(422, "execution_seed_context_mismatch")
        derived = _derive_aggregates(evidence)
        evidence.setdefault("cost_breakdown", derived["cost_breakdown"])
        evidence.setdefault("fill_rate", derived["fill_rate"])
        trajectory_digest = digest(
            {
                "trajectory": trajectory,
                "policy_version": request.policy_version,
                "data_version": request.data_version,
                "as_of_week": request.as_of_week,
                "context_snapshot": request.context_snapshot,
                "data_origin": request.data_origin,
            }
        )
        case_id = uid()
        evidence_hash = digest(evidence)
        now = time.time()
        try:
            with self.store.connect(write=True) as db:
                db.execute(
                    "INSERT INTO vn2_cases(id,tenant,title,created_by,created,data_origin,"
                    "as_of_week,policy_version,data_version,context_snapshot,target,evidence,"
                    "evidence_hash,trajectory_digest,status,version) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)",
                    (
                        case_id,
                        actor.tenant,
                        request.title,
                        actor.id,
                        now,
                        request.data_origin,
                        request.as_of_week,
                        request.policy_version,
                        request.data_version,
                        dump(request.context_snapshot),
                        dump(request.target),
                        dump(evidence),
                        evidence_hash,
                        trajectory_digest,
                        STATUS_DRAFT,
                    ),
                )
                self._record_event(
                    db,
                    actor.tenant,
                    case_id,
                    1,
                    "created",
                    actor.id,
                    {"trajectory_digest": trajectory_digest, "data_origin": request.data_origin},
                )
                self.store.audit(
                    db,
                    actor,
                    "vn2.case.created",
                    case_id,
                    {"trajectory_digest": trajectory_digest, "data_origin": request.data_origin},
                )
                row = db.execute(
                    "SELECT * FROM vn2_cases WHERE id=? AND tenant=?", (case_id, actor.tenant)
                ).fetchone()
                history = self._events(db, actor.tenant, case_id)
        except sqlite3.IntegrityError as exc:
            raise Problem(409, "duplicate_trajectory") from exc
        return self._public(row, history)

    def draft_from_execution(
        self,
        actor,
        execution_id,
        *,
        title,
        data_origin="synthetic:vn2_execution",
        data_version,
        context_snapshot,
        target,
        backtests,
        retrieval_scope=None,
        rating="useful",
        note="",
    ):
        """P4B simulated execution -> feedback seed -> draft case."""
        seed = Feedback(self.store).vn2_case_seed(actor, execution_id, rating, note)
        evidence = {
            "trajectory": {
                "source": seed["source"],
                "execution_id": seed["execution_id"],
                "proposal_digest": seed["proposal_digest"],
                "state_version": seed["state_version"],
                "candidate_id": seed["candidate_id"],
                "as_of_week": seed["as_of_week"],
            },
            "execution_feedback": seed,
            "backtests": backtests,
        }
        if retrieval_scope is not None:
            evidence["retrieval_scope"] = retrieval_scope
        request = CaseCreateInput(
            title=title,
            data_origin=data_origin,
            as_of_week=seed["as_of_week"],
            policy_version=seed["candidate_id"],
            data_version=data_version,
            context_snapshot=context_snapshot,
            target=target,
            evidence=evidence,
        )
        return self.create_case(actor, request)

    def get(self, actor, case_id):
        with self.store.connect() as db:
            row = self._row(db, actor, case_id)
            self._verify_integrity(row)
            if (
                row["status"] == STATUS_DRAFT
                and actor.id != row["created_by"]
                and actor.role not in ("approver", "admin")
            ):
                raise Problem(404, "case_not_found")
            history = self._events(db, actor.tenant, case_id)
        return self._public(row, history)

    def list(self, actor, status=None):
        require_role(actor, "buyer", "approver", "admin")
        if status is not None and status not in ALLOWED_STATUSES:
            raise Problem(422, "invalid_case_status")
        with self.store.connect() as db:
            if status:
                rows = db.execute(
                    "SELECT * FROM vn2_cases WHERE tenant=? AND status=? "
                    "ORDER BY created DESC LIMIT 200",
                    (actor.tenant, status),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM vn2_cases WHERE tenant=? ORDER BY created DESC LIMIT 200",
                    (actor.tenant,),
                ).fetchall()
            visible = []
            for row in rows:
                if (
                    row["status"] == STATUS_DRAFT
                    and actor.id != row["created_by"]
                    and actor.role not in ("approver", "admin")
                ):
                    continue
                self._verify_integrity(row)
                visible.append(self._public(row))
        return visible

    def review(self, actor, case_id, decision):
        require_role(actor, "approver", "admin")
        if decision not in ("approve", "reject"):
            raise Problem(422, "invalid_review")
        now = time.time()
        review_state = "approved" if decision == "approve" else "rejected"
        status = STATUS_REVIEWED if decision == "approve" else STATUS_REVIEW_REJECTED
        with self.store.connect(write=True) as db:
            row = self._row(db, actor, case_id)
            self._verify_integrity(row)
            if row["created_by"] == actor.id:
                raise Problem(403, "self_review_forbidden")
            if row["status"] != STATUS_DRAFT:
                raise Problem(409, "invalid_case_transition")
            version = row["version"] + 1
            updated = db.execute(
                "UPDATE vn2_cases SET status=?,reviewer=?,review_decision=?,reviewed_at=?,"
                "version=? WHERE id=? AND tenant=? AND status=? AND version=?",
                (
                    status,
                    actor.id,
                    review_state,
                    now,
                    version,
                    case_id,
                    actor.tenant,
                    STATUS_DRAFT,
                    row["version"],
                ),
            ).rowcount
            if updated != 1:
                raise Problem(409, "invalid_case_transition")
            self._record_event(
                db,
                actor.tenant,
                case_id,
                version,
                "review_" + review_state,
                actor.id,
                {"decision": decision},
            )
            self.store.audit(db, actor, "vn2.case.reviewed", case_id, {"decision": review_state})
            row = db.execute(
                "SELECT * FROM vn2_cases WHERE id=? AND tenant=?", (case_id, actor.tenant)
            ).fetchone()
            history = self._events(db, actor.tenant, case_id)
        return self._public(row, history)

    def reject(self, actor, case_id, reason=""):
        require_role(actor, "approver", "admin")
        reason = _screen_reason(reason)
        now = time.time()
        with self.store.connect(write=True) as db:
            row = self._row(db, actor, case_id)
            self._verify_integrity(row)
            if row["created_by"] == actor.id:
                raise Problem(403, "self_review_forbidden")
            version = row["version"] + 1
            if row["status"] == STATUS_DRAFT:
                new_status = STATUS_REVIEW_REJECTED
                action = "review_rejected"
                updated = db.execute(
                    "UPDATE vn2_cases SET status=?,reject_reason=?,reviewer=?,"
                    "review_decision='rejected',reviewed_at=?,version=? "
                    "WHERE id=? AND tenant=? AND status=? AND version=?",
                    (
                        new_status,
                        reason,
                        actor.id,
                        now,
                        version,
                        case_id,
                        actor.tenant,
                        STATUS_DRAFT,
                        row["version"],
                    ),
                ).rowcount
            elif row["status"] == STATUS_VERIFIED:
                new_status = STATUS_PROMOTION_REJECTED
                action = "promotion_rejected"
                updated = db.execute(
                    "UPDATE vn2_cases SET status=?,reject_reason=?,version=? "
                    "WHERE id=? AND tenant=? AND status=? AND version=?",
                    (
                        new_status,
                        reason,
                        version,
                        case_id,
                        actor.tenant,
                        STATUS_VERIFIED,
                        row["version"],
                    ),
                ).rowcount
            else:
                raise Problem(409, "invalid_case_transition")
            if updated != 1:
                raise Problem(409, "invalid_case_transition")
            self._record_event(
                db, actor.tenant, case_id, version, action, actor.id, {"reason": reason}
            )
            self.store.audit(db, actor, "vn2.case." + action, case_id, {"reason": reason})
            row = db.execute(
                "SELECT * FROM vn2_cases WHERE id=? AND tenant=?", (case_id, actor.tenant)
            ).fetchone()
            history = self._events(db, actor.tenant, case_id)
        return self._public(row, history)

    def verify(self, actor, case_id):
        require_role(actor, "approver", "admin")
        now = time.time()
        with self.store.connect(write=True) as db:
            row = self._row(db, actor, case_id)
            evidence = self._verify_integrity(row)
            if row["created_by"] == actor.id:
                raise Problem(403, "self_verification_forbidden")
            if row["status"] != STATUS_REVIEWED:
                raise Problem(409, "invalid_case_transition")
            gate = evaluate_gate(evidence)
            status = STATUS_VERIFIED if gate["verdict"] == "pass" else STATUS_VERIFICATION_FAILED
            version = row["version"] + 1
            updated = db.execute(
                "UPDATE vn2_cases SET status=?,verification=?,verdict=?,verified_by=?,"
                "verified_at=?,version=? WHERE id=? AND tenant=? AND status=? AND version=?",
                (
                    status,
                    dump(gate),
                    gate["verdict"],
                    actor.id,
                    now,
                    version,
                    case_id,
                    actor.tenant,
                    STATUS_REVIEWED,
                    row["version"],
                ),
            ).rowcount
            if updated != 1:
                raise Problem(409, "invalid_case_transition")
            self._record_event(
                db,
                actor.tenant,
                case_id,
                version,
                "verification_" + gate["verdict"],
                actor.id,
                {"verdict": gate["verdict"], "reasons": gate["reasons"]},
            )
            self.store.audit(
                db,
                actor,
                "vn2.case.verified",
                case_id,
                {"verdict": gate["verdict"], "reasons": gate["reasons"]},
            )
            row = db.execute(
                "SELECT * FROM vn2_cases WHERE id=? AND tenant=?", (case_id, actor.tenant)
            ).fetchone()
            history = self._events(db, actor.tenant, case_id)
        return self._public(row, history)

    def promote(self, actor, case_id):
        require_role(actor, "admin")
        # One SQLite transaction owns both visibility and the case state.
        # A failed/competing publisher must never retract another one's document.
        with self.store.connect(write=True) as db:
            row = self._row(db, actor, case_id)
            evidence = self._verify_integrity(row)
            if row["created_by"] == actor.id:
                raise Problem(403, "self_promotion_forbidden")
            if row["status"] != STATUS_VERIFIED:
                raise Problem(409, "invalid_case_transition")
            gate = evaluate_gate(evidence)
            if gate["verdict"] != "pass":
                raise Problem(409, "promotion_gate_failed")
            document = self._document(row, gate)
            published = self.knowledge._put(db, actor, document)
            now = time.time()
            version = row["version"] + 1
            updated = db.execute(
                "UPDATE vn2_cases SET status=?,promoted_by=?,promoted_at=?,doc_id=?,"
                "doc_version=?,version=? WHERE id=? AND tenant=? AND status=? AND version=?",
                (
                    STATUS_PUBLISHED,
                    actor.id,
                    now,
                    document.id,
                    published["version"],
                    version,
                    case_id,
                    actor.tenant,
                    STATUS_VERIFIED,
                    row["version"],
                ),
            ).rowcount
            if updated != 1:
                raise Problem(409, "invalid_case_transition")
            self._record_event(
                db,
                actor.tenant,
                case_id,
                version,
                "promoted",
                actor.id,
                {
                    "doc_id": document.id,
                    "doc_version": published["version"],
                    "doc_digest": published["digest"],
                },
            )
            self.store.audit(
                db,
                actor,
                "vn2.case.promoted",
                case_id,
                {"doc_id": document.id, "doc_version": published["version"]},
            )
            row = db.execute(
                "SELECT * FROM vn2_cases WHERE id=? AND tenant=?", (case_id, actor.tenant)
            ).fetchone()
            history = self._events(db, actor.tenant, case_id)
        return self._public(row, history)

    def revoke(self, actor, case_id, reason="") -> dict[str, Any]:
        require_role(actor, "admin")
        reason = _screen_reason(reason)
        if not reason.strip():
            raise Problem(422, "revoke_reason_required")
        now = time.time()
        with self.store.connect(write=True) as db:
            fresh = self._row(db, actor, case_id)
            self._verify_integrity(fresh)
            if fresh["status"] != STATUS_PUBLISHED:
                raise Problem(409, "invalid_case_transition")
            if fresh["doc_id"]:
                self.knowledge._retract(db, actor, fresh["doc_id"])
            version = fresh["version"] + 1
            updated = db.execute(
                "UPDATE vn2_cases SET status=?,revoked_by=?,revoked_at=?,revoke_reason=?,"
                "version=? WHERE id=? AND tenant=? AND status=? AND version=?",
                (
                    STATUS_REVOKED,
                    actor.id,
                    now,
                    reason,
                    version,
                    case_id,
                    actor.tenant,
                    STATUS_PUBLISHED,
                    fresh["version"],
                ),
            ).rowcount
            if updated != 1:
                raise Problem(409, "invalid_case_transition")
            superseded = db.execute(
                "UPDATE vn2_default_switches SET status='superseded' "
                "WHERE tenant=? AND case_id=? AND status IN ('pending','approved')",
                (actor.tenant, case_id),
            ).rowcount
            self._record_event(
                db,
                actor.tenant,
                case_id,
                version,
                "revoked",
                actor.id,
                {
                    "reason": reason,
                    "doc_id": fresh["doc_id"],
                    "switches_superseded": superseded,
                },
            )
            self.store.audit(
                db,
                actor,
                "vn2.case.revoked",
                case_id,
                {"reason": reason, "switches_superseded": superseded},
            )
            row = db.execute(
                "SELECT * FROM vn2_cases WHERE id=? AND tenant=?", (case_id, actor.tenant)
            ).fetchone()
            history = self._events(db, actor.tenant, case_id)
        self.knowledge._invalidate_tenant(actor.tenant)
        return self._public(row, history)

    def request_default_switch(self, actor, case_id, reason=""):
        require_role(actor, "approver", "admin")
        reason = _screen_reason(reason)
        with self.store.connect() as db:
            row = self._row(db, actor, case_id)
            self._verify_integrity(row)
        if row["status"] != STATUS_PUBLISHED:
            raise Problem(409, "case_not_published")
        switch_id = uid()
        now = time.time()
        with self.store.connect(write=True) as db:
            db.execute(
                "INSERT INTO vn2_default_switches(id,tenant,requested_by,created,case_id,"
                "from_policy,to_policy,status,reason) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    switch_id,
                    actor.tenant,
                    actor.id,
                    now,
                    case_id,
                    None,
                    row["policy_version"],
                    "pending",
                    reason,
                ),
            )
            self.store.audit(
                db,
                actor,
                "vn2.default_switch.requested",
                switch_id,
                {"case_id": case_id, "to_policy": row["policy_version"]},
            )
            stored = db.execute(
                "SELECT * FROM vn2_default_switches WHERE id=? AND tenant=?",
                (switch_id, actor.tenant),
            ).fetchone()
        return self._switch_public(stored)

    def decide_default_switch(self, actor, switch_id, decision):
        require_role(actor, "approver", "admin")
        if decision not in ("approve", "reject"):
            raise Problem(422, "invalid_decision")
        now = time.time()
        superseded = False
        with self.store.connect(write=True) as db:
            row = db.execute(
                "SELECT * FROM vn2_default_switches WHERE id=? AND tenant=?",
                (switch_id, actor.tenant),
            ).fetchone()
            if row is None:
                raise Problem(404, "default_switch_not_found")
            if row["requested_by"] == actor.id:
                raise Problem(403, "self_approval_forbidden")
            if row["status"] != "pending":
                raise Problem(409, "default_switch_already_decided")
            case = db.execute(
                "SELECT status FROM vn2_cases WHERE id=? AND tenant=?",
                (row["case_id"], actor.tenant),
            ).fetchone()
            if case is None or case["status"] != STATUS_PUBLISHED:
                db.execute(
                    "UPDATE vn2_default_switches SET status='superseded',approver=?,decided=? "
                    "WHERE id=? AND tenant=? AND status='pending'",
                    (actor.id, now, switch_id, actor.tenant),
                )
                self.store.audit(
                    db,
                    actor,
                    "vn2.default_switch.superseded",
                    switch_id,
                    {"case_id": row["case_id"]},
                )
                superseded = True
            else:
                status = "approved" if decision == "approve" else "rejected"
                db.execute(
                    "UPDATE vn2_default_switches SET status=?,approver=?,decided=? "
                    "WHERE id=? AND tenant=? AND status='pending'",
                    (status, actor.id, now, switch_id, actor.tenant),
                )
                self.store.audit(
                    db,
                    actor,
                    "vn2.default_switch." + status,
                    switch_id,
                    {
                        "case_id": row["case_id"],
                        "applied": False,
                        "note": "独立审批记录；不自动修改生产默认策略",
                    },
                )
            stored = db.execute(
                "SELECT * FROM vn2_default_switches WHERE id=? AND tenant=?",
                (switch_id, actor.tenant),
            ).fetchone()
        if superseded:
            raise Problem(409, "case_not_published")
        return self._switch_public(stored)

    def get_default_switch(self, actor, switch_id):
        require_role(actor, "approver", "admin")
        with self.store.connect() as db:
            row = db.execute(
                "SELECT * FROM vn2_default_switches WHERE id=? AND tenant=?",
                (switch_id, actor.tenant),
            ).fetchone()
        if row is None:
            raise Problem(404, "default_switch_not_found")
        return self._switch_public(row)
