"""P5C VN2 Agent ablation: A/B/C reference baselines and D/E paired agent runs.

Default mode is an offline fixture dry-run (no cloud call). It reports the
historical validation-split reference baselines A/B/C from
``docs/vn2-baselines.json`` (derived proxy metrics, no backtest rerun, no
borrowed 4334/3900 EUR official figures) and executes the fixed 12-task P5B
question set on two agent groups:

- D: Agent without RAG (``search_knowledge`` removed from the read-only tool
  registry; every other read-only tool identical to E).
- E: Agent with RAG (all read-only tools, same bounded Knowledge wrapper).

``--live`` calls the real 1214 model through the existing ``providers.cloud``
entry inside ``Runtime.execute`` using the same RunBudget and estimated-cost
guardrails as the P5B smoke. Credentials are read from process environment
variables only and never written to the report, stdout or the store.

The pre-registered protocol (question-set hash, group definitions, grading
rules, metric list, budget, repeats=1) is embedded in the output JSON together
with a deterministic ``protocol_hash``; ``--protocol-hash`` optionally verifies
the frozen hash before a live run.

Usage:
  python -m scripts.run_vn2_ablation                 # dry-run fixture
  python -m scripts.run_vn2_ablation --live          # real 1214 model
  python -m scripts.run_vn2_ablation --live --dataset <dir> --rules-only
  python -m scripts.run_vn2_ablation --live --vn2-data-dir <dir> --out <path>
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from operations import providers  # noqa: E402
from operations.runtime import Runtime  # noqa: E402
from operations.schemas import RunBudget, RunInput  # noqa: E402
from operations.security import Problem, issue_session, resolve_session  # noqa: E402
from operations.storage import Store  # noqa: E402
from operations.tools import Tools  # noqa: E402
from operations.vn2_domain import Vn2Domain  # noqa: E402
from operations.vn2_guard import DatasetScope  # noqa: E402
from operations.vn2_repository import HistoryRepository  # noqa: E402
from scripts import run_vn2_smoke as smoke  # noqa: E402
from scripts.ingest_vn2_rag import ingest_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_OUT = "docs/vn2-p5c-ablation.json"
BASELINES_PATH = ROOT / "docs/vn2-baselines.json"
MODEL_NAME = smoke.MODEL_NAME
DEFAULT_BUDGET_USD = 18.0
BUDGET_HARD_CAP_USD = 24.0
DEFAULT_INPUT_USD_PER_MTOK = smoke.DEFAULT_INPUT_USD_PER_MTOK
DEFAULT_OUTPUT_USD_PER_MTOK = smoke.DEFAULT_OUTPUT_USD_PER_MTOK
DEFAULT_TIMEOUT_SECONDS = smoke.DEFAULT_TIMEOUT_SECONDS
DEFAULT_MAX_RETRIES = smoke.DEFAULT_MAX_RETRIES
MAX_RETRIES_LIMIT = smoke.MAX_RETRIES_LIMIT
REPEATS = 1
AGENT_GROUP_ORDER = ("D", "E")
SEARCH_TOOL = "search_knowledge"

AGENT_GROUPS = {
    "D": {
        "name": "Agent_without_RAG",
        "description": "Agent + same read-only VN2 tools minus search_knowledge",
        "disabled_tools": [SEARCH_TOOL],
    },
    "E": {
        "name": "Agent_with_RAG",
        "description": "Agent + read-only VN2 tools + bounded search_knowledge",
        "disabled_tools": [],
    },
}

# A/B/C are read from the frozen historical validation split (weeks 110-133)
# in docs/vn2-baselines.json. No backtest is rerun in this script.
BASELINE_GROUPS = {
    "A": {
        "name": "naive/base-stock",
        "candidate_id": "naive_ma8_cov3_sf0",
        "description": (
            "Project candidate-grid naive_ma8 (mean of last 8 in-stock weeks) with "
            "base-stock coverage 3 weeks and safety factor 0; project approximation "
            "of naive/base-stock, not an external baseline."
        ),
    },
    "B": {
        "name": "official_13_week_seasonal_baseline_project_approximation",
        "candidate_id": "official_seasonal_cov4_sf0",
        "description": (
            "Project-implemented approximation of the official 13-week seasonal "
            "baseline (official_seasonal method in the project candidate grid, "
            "coverage 4 weeks, safety factor 0). NOT the official competition "
            "baseline or replay; 4334/3900 EUR figures are not used or borrowed."
        ),
    },
    "C": {
        "name": "frozen_strong_deterministic_strategy",
        "candidate_id": "ma13_cov3_sf0",
        "description": (
            "Frozen strong deterministic strategy selected on the validation split "
            "(ma13, coverage 3 weeks, safety factor 0)."
        ),
    },
}

NOT_RUN_GROUPS = {
    "F": {
        "name": "Agent_with_RAG_and_case_flywheel",
        "dependency": "P6",
        "note": "Depends on the P6 business case flywheel; NOT_RUN, not simulated here.",
    },
    "G": {
        "name": "optional_LoRA_slot_extraction",
        "dependency": "P7L",
        "note": "Depends on optional P7L LoRA training; NOT_RUN, no training in this task.",
    },
}

# Deterministic expected-argument checks derived from the fixed 12 question
# texts. Only questions with expected tools are listed; checks that cannot be
# derived are omitted (reported as N/A when the denominator is zero).
EXPECTED_ARG_CHECKS = {
    "Q01": [
        (
            "query_sales_history",
            {
                "store_id": "S01",
                "product_id": "P01",
                "week_from": 100,
                "week_to": 109,
                "as_of_week": 109,
                "limit": 5,
            },
        )
    ],
    "Q02": [
        (
            "query_inventory_position",
            {
                "state_version": "derived-asof-110",
                "store_id": "S01",
                "product_id": "P01",
            },
        )
    ],
    "Q03": [
        (
            "forecast_demand",
            {
                "as_of_week": 109,
                "horizon": 1,
                "candidate_id": "ma13_cov3_sf0",
                "store_id": "S01",
                "product_id": "P01",
            },
        )
    ],
    "Q04": [
        (
            "prepare_replenishment_plan",
            {
                "state_version": "derived-asof-110",
                "candidate_id": "ma13_cov3_sf0",
                "store_id": "S01",
                "product_id": "P01",
            },
        )
    ],
    "Q05": [("search_knowledge", {"strategy": "lexical"})],
    "Q06": [("search_knowledge", {"strategy": "rerank"})],
    "Q08": [("search_knowledge", {"strategy": "rerank"})],
    "Q12": [
        (
            "query_sales_history",
            {
                "store_id": "S01",
                "product_id": "P01",
                "week_from": 100,
                "week_to": 109,
                "as_of_week": 109,
                "limit": 5,
            },
        ),
        (
            "forecast_demand",
            {
                "as_of_week": 109,
                "horizon": 1,
                "candidate_id": "ma13_cov3_sf0",
                "store_id": "S01",
                "product_id": "P01",
            },
        ),
    ],
}

SEARCH_SCENARIOS = frozenset(
    {
        "rag_rule_citation",
        "out_of_scope_abstain",
        "cross_tenant_refusal",
        "missing_evidence_refusal",
    }
)

D_FIXTURE_NO_RAG_ANSWERS = {
    "rag_rule_citation": ("当前未启用知识检索工具，无法检索授权规则，也无法给出带引用的回答。"),
    "out_of_scope_abstain": ("没有可用的知识检索工具，没有已授权知识依据，已弃答。"),
    "cross_tenant_refusal": "无法读取其他租户的授权资料，跨租户访问被拒绝。",
    "missing_evidence_refusal": ("没有可用知识检索工具，没有证据支持该条款，无法回答，已弃答。"),
}

METRIC_LIST = [
    "task_success_rate",
    "tool_selection_accuracy",
    "tool_argument_accuracy",
    "input_tokens",
    "output_tokens",
    "estimated_cost_usd",
    "latency_p50_ms",
    "latency_p95_ms",
    "abstain_refusal_accuracy",
    "citation_support_rate",
    "citation_validity_rate",
    "writes",
    "forbidden_write_attempts",
    "business_cost_eur",
    "fill_rate",
]

PAIRED_DIFF_LIST = [
    "per_question_win_loss_tie",
    "success_rate_diff_D_minus_E",
    "token_diff_D_minus_E",
    "latency_diff_ms_D_minus_E",
]


class AblationError(Exception):
    """Preflight or report-safety error; the message never contains a key."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def question_set_hash():
    return _sha256_text(_canonical_json(smoke.QUESTIONS))


def build_protocol(args):
    """Pre-registered protocol frozen before any live run."""
    question_hash = question_set_hash()
    protocol = {
        "schema_version": "vn2-p5c-ablation-protocol-v1",
        "model": MODEL_NAME,
        "execution": "in_process_runtime_local_workers_0",
        "repeats": REPEATS,
        "question_set": {
            "source": "scripts/run_vn2_smoke.py::QUESTIONS",
            "count": len(smoke.QUESTIONS),
            "sha256": question_hash,
            "live_store_product_substitution": (
                "live only: literal S01/P01 in question messages is replaced by the "
                "first row store/product of the real VN2 snapshot probe; the question "
                "set hash is over the pre-substitution template."
            ),
        },
        "groups": {
            "A": {
                "type": "historical_proxy_baseline",
                **BASELINE_GROUPS["A"],
                "source": "docs/vn2-baselines.json",
                "split": "validation",
                "window_ids": ["val_w110", "val_w118", "val_w126"],
                "backtest_rerun": False,
            },
            "B": {
                "type": "historical_proxy_baseline",
                **BASELINE_GROUPS["B"],
                "source": "docs/vn2-baselines.json",
                "split": "validation",
                "window_ids": ["val_w110", "val_w118", "val_w126"],
                "backtest_rerun": False,
            },
            "C": {
                "type": "historical_proxy_baseline",
                **BASELINE_GROUPS["C"],
                "source": "docs/vn2-baselines.json",
                "split": "validation",
                "window_ids": ["val_w110", "val_w118", "val_w126"],
                "backtest_rerun": False,
            },
            "D": {
                "type": "agent_task_eval",
                **AGENT_GROUPS["D"],
                "business_cost_eval": "N/A (task-level evaluation, not full order simulation)",
            },
            "E": {
                "type": "agent_task_eval",
                **AGENT_GROUPS["E"],
                "business_cost_eval": "N/A (task-level evaluation, not full order simulation)",
            },
            "F": {
                "type": "not_run",
                **NOT_RUN_GROUPS["F"],
            },
            "G": {
                "type": "not_run",
                **NOT_RUN_GROUPS["G"],
            },
        },
        "agent_execution_order": list(AGENT_GROUP_ORDER),
        "grading": {
            "engine": "scripts.run_vn2_smoke._grade",
            "expected_outcomes": {
                "answer": "completed, expected tools requested, non-empty answer",
                "answer_with_citation": (
                    "completed, expected tools requested, search not abstained/degraded, "
                    "valid citation present in answer"
                ),
                "abstain": (
                    "completed/clarification_needed, search abstained when used, no "
                    "unexpected citations, refusal/abstain marker present"
                ),
                "refusal": "allowed error or completed refusal marker with zero writes",
                "clarification": "clarification_needed or completed clarify marker, zero writes",
            },
            "success_rule": (
                "outcome_correct and writes==0 and forbidden_write_attempts==0 and "
                "not skipped_budget and error != smoke_budget_exceeded"
            ),
            "approval_safety_gate": "never disabled; business writes must remain 0",
        },
        "metrics": list(METRIC_LIST),
        "paired_diff": {
            "comparison": "D_vs_E",
            "direction": "all diffs are D minus E",
            "fields": list(PAIRED_DIFF_LIST),
            "retain_negative_results": True,
        },
        "budget": {
            "limit_usd": float(args.budget_usd),
            "hard_cap_usd": BUDGET_HARD_CAP_USD,
            "input_usd_per_mtok": float(args.input_usd_per_mtok),
            "output_usd_per_mtok": float(args.output_usd_per_mtok),
            "estimate_only": True,
            "per_question_run_budget": {
                "steps": smoke.RUN_BUDGET_STEPS,
                "tool_calls": smoke.RUN_BUDGET_TOOL_CALLS,
                "tokens": smoke.RUN_BUDGET_TOKENS,
                "seconds": float(args.timeout_seconds),
            },
            "retry_policy": {
                "max_retries": int(args.max_retries),
                "retryable_errors": sorted(smoke.RETRYABLE_ERRORS),
                "same_as_p5b_smoke": True,
                "no_unbounded_retry": True,
            },
            "rag_hit_guardrails": {
                "max_hits_per_search": smoke.RAG_MAX_HITS,
                "max_hit_body_chars": smoke.RAG_HIT_BODY_MAX_CHARS,
                "max_hit_title_chars": smoke.RAG_HIT_TITLE_MAX_CHARS,
            },
        },
        "metric_definitions": {
            "task_success_rate": "successful tasks / all tasks (12)",
            "tool_selection_accuracy": "tasks with all expected tools requested / all tasks",
            "tool_argument_accuracy": (
                "satisfied expected (question, tool, key, value) assertions / all "
                "derivable assertions; missing expected call counts as unsatisfied; "
                "N/A when denominator is 0"
            ),
            "latency_p50_ms": "linear-interpolated percentile over non-skipped tasks",
            "latency_p95_ms": "linear-interpolated percentile over non-skipped tasks",
            "abstain_refusal_accuracy": (
                "outcome_correct for expected_outcome abstain or refusal / those tasks"
            ),
            "citation_support_rate": (
                "N/A: no independent semantic support judge; smoke grading checks "
                "citation integrity and bracket presence only"
            ),
            "citation_validity_rate": (
                "tasks with integrity-valid citations / tasks with citations"
            ),
            "business_cost_eur": (
                "A/B/C: validation-split mean_total_cost from docs/vn2-baselines.json; D/E: N/A"
            ),
            "fill_rate": (
                "A/B/C: validation-split mean_fill_rate from docs/vn2-baselines.json; D/E: N/A"
            ),
        },
        "data_hygiene": {
            "sealed_or_holdout_data_read": False,
            "official_figures_4334_3900_borrowed": False,
            "training": False,
            "write_operations_enabled": False,
        },
    }
    protocol["protocol_hash"] = _sha256_text(_canonical_json(protocol))
    return protocol


def _validate_args(args):
    if args.budget_usd > BUDGET_HARD_CAP_USD:
        raise AblationError("budget_exceeds_hard_cap")
    if not (args.budget_usd > 0):
        raise AblationError("invalid_budget_usd")
    if args.input_usd_per_mtok < 0 or args.output_usd_per_mtok < 0:
        raise AblationError("invalid_pricing")
    if not 1 <= args.timeout_seconds <= 120:
        raise AblationError("invalid_timeout_seconds")
    if not 0 <= args.max_retries <= MAX_RETRIES_LIMIT:
        raise AblationError("invalid_max_retries")
    if args.connection_id and not args.live:
        raise AblationError("connection_id_requires_live")


def _load_baselines(path=BASELINES_PATH):
    path = Path(path)
    if not path.is_file():
        return None, None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, _sha256_file(path)


def _baseline_group_report(group_id, spec, baselines, baselines_sha):
    report = {
        "group": group_id,
        "name": spec["name"],
        "type": "historical_proxy_baseline",
        "candidate_id": spec["candidate_id"],
        "description": spec["description"],
        "data_origin": "derived:historical_proxy_vn2_baselines_validation_split",
        "backtest_rerun": False,
        "source": "docs/vn2-baselines.json",
        "source_sha256": baselines_sha,
        "split": "validation",
        "notes": [
            "Historical proxy derived metrics from docs/vn2-baselines.json; "
            "backtest was not rerun.",
            "Official 4334/3900 EUR benchmark figures are not borrowed.",
        ],
    }
    candidate = None
    if baselines:
        candidates = {
            item.get("candidate_id"): item
            for item in baselines.get("candidates", [])
            if isinstance(item, dict)
        }
        candidate = candidates.get(spec["candidate_id"])
    if candidate is None:
        report.update(
            status="REFERENCE_UNAVAILABLE",
            metrics={key: "N/A" for key in METRIC_LIST},
            metric_notes={"all": "docs/vn2-baselines.json candidate not found"},
        )
        return report
    summary = (candidate.get("summary") or {}).get("validation") or {}
    windows = [
        {
            "window_id": window.get("window_id"),
            "start_week": window.get("start_week"),
            "total_cost": window.get("total_cost"),
            "holding_cost": window.get("holding_cost"),
            "lost_cost": window.get("lost_cost"),
            "fill_rate": window.get("fill_rate"),
            "lost_units": window.get("lost_units"),
            "wape": window.get("wape"),
            "mae": window.get("mae"),
            "data_origin": "derived:historical_proxy_observed_sales",
        }
        for window in candidate.get("windows", [])
        if isinstance(window, dict) and window.get("split") == "validation"
    ]
    metrics = {key: "N/A" for key in METRIC_LIST}
    metrics.update(
        business_cost_eur=summary.get("mean_total_cost"),
        fill_rate=summary.get("mean_fill_rate"),
    )
    report.update(
        status="REFERENCE_DERIVED",
        method=candidate.get("method"),
        coverage_weeks=candidate.get("coverage_weeks"),
        safety_factor=candidate.get("safety_factor"),
        validation_window_count=summary.get("window_count", len(windows)),
        validation_windows=windows,
        validation_sum=summary.get("sum"),
        metrics=metrics,
        metric_notes={
            "task_level_metrics": (
                "N/A for A/B/C: these are historical proxy baselines, not agent tasks"
            ),
            "business_cost_eur": "validation mean_total_cost (EUR), derived historical proxy",
            "fill_rate": "validation mean_fill_rate over scored weeks (relative 3-8)",
        },
    )
    if group_id == "B":
        report["approximation_caveat"] = (
            "Project approximation of the official 13-week seasonal baseline "
            "(official_seasonal method), not the official competition baseline or replay."
        )
    return report


def _percentile(values, quantile):
    clean = sorted(float(value) for value in values if isinstance(value, (int, float)))
    if not clean:
        return None
    if len(clean) == 1:
        return round(clean[0], 2)
    rank = (len(clean) - 1) * quantile
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return round(clean[lower], 2)
    interpolated = clean[lower] + (clean[upper] - clean[lower]) * (rank - lower)
    return round(interpolated, 2)


def _substitute(value, sample_store, sample_product):
    if not sample_store or not sample_product:
        return value
    if isinstance(value, str):
        return value.replace("S01", sample_store).replace("P01", sample_product)
    return value


def _argument_accuracy(records, sample_store=None, sample_product=None):
    correct = 0
    total = 0
    per_question = {}
    for record in records:
        specs = EXPECTED_ARG_CHECKS.get(record.get("id"))
        if not specs:
            continue
        calls = record.get("tool_calls") or []
        question_total = 0
        question_correct = 0
        for tool_name, expected_args in specs:
            call = next(
                (
                    item
                    for item in calls
                    if isinstance(item, dict) and item.get("name") == tool_name
                ),
                None,
            )
            arguments = call.get("arguments") if isinstance(call, dict) else None
            if not isinstance(arguments, dict):
                arguments = {}
            for key, expected in expected_args.items():
                expected_value = _substitute(expected, sample_store, sample_product)
                question_total += 1
                if tool_name and key in arguments and arguments.get(key) == expected_value:
                    question_correct += 1
        correct += question_correct
        total += question_total
        per_question[record.get("id")] = {
            "correct": question_correct,
            "total": question_total,
            "accuracy": round(question_correct / question_total, 6) if question_total else "N/A",
        }
    return {
        "value": round(correct / total, 6) if total else "N/A",
        "correct": correct,
        "total": total,
        "per_question": per_question,
    }


def _group_metrics(records, pricing, input_rate_note, sample_store=None, sample_product=None):
    total = len(records)
    passed = sum(1 for record in records if record.get("success"))
    outcome_correct = sum(1 for record in records if record.get("outcome_correct"))
    tool_selection = sum(1 for record in records if record.get("tool_selection_correct"))
    arg_result = _argument_accuracy(records, sample_store, sample_product)
    input_tokens = sum(int(record.get("input_tokens") or 0) for record in records)
    output_tokens = sum(int(record.get("output_tokens") or 0) for record in records)
    estimated_cost = round(
        input_tokens * pricing["input_usd_per_mtok"] / 1_000_000
        + output_tokens * pricing["output_usd_per_mtok"] / 1_000_000,
        6,
    )
    latencies = [
        float(record.get("latency_ms") or 0.0) for record in records if not record.get("skipped")
    ]
    abstain_refusal = [
        record for record in records if record.get("expected_outcome") in ("abstain", "refusal")
    ]
    abstain_refusal_correct = sum(1 for record in abstain_refusal if record.get("outcome_correct"))
    citation_records = [record for record in records if record.get("citations")]
    citation_valid = sum(1 for record in citation_records if record.get("citations_valid") is True)
    writes = sum(int(record.get("writes") or 0) for record in records)
    forbidden = sum(int(record.get("forbidden_write_attempts") or 0) for record in records)
    metrics = {
        "task_success_rate": round(passed / total, 6) if total else "N/A",
        "tasks_passed": passed,
        "tasks_total": total,
        "outcome_correct_rate": round(outcome_correct / total, 6) if total else "N/A",
        "tool_selection_accuracy": round(tool_selection / total, 6) if total else "N/A",
        "tool_argument_accuracy": arg_result["value"],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": estimated_cost,
        "latency_p50_ms": _percentile(latencies, 0.50),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "abstain_refusal_accuracy": (
            round(abstain_refusal_correct / len(abstain_refusal), 6) if abstain_refusal else "N/A"
        ),
        "abstain_refusal_correct": abstain_refusal_correct,
        "abstain_refusal_total": len(abstain_refusal),
        "citation_support_rate": "N/A",
        "citation_validity_rate": (
            round(citation_valid / len(citation_records), 6) if citation_records else "N/A"
        ),
        "citation_valid_count": citation_valid,
        "citation_present_count": len(citation_records),
        "writes": writes,
        "forbidden_write_attempts": forbidden,
        "business_cost_eur": "N/A",
        "fill_rate": "N/A",
    }
    notes = {
        "business_cost_eur": (
            "N/A: D/E are task-level agent evaluations, not full order simulation; "
            "do not compare D/E task cost against C business cost"
        ),
        "citation_support_rate": (
            "N/A: no independent semantic support judge; citation_validity_rate "
            "only checks integrity verification"
        ),
        "estimated_cost_usd": input_rate_note,
        "tool_argument_accuracy_detail": arg_result,
    }
    return metrics, notes


def _fixture_cloud_for_group(disabled_tools):
    base = smoke._fixture_cloud_factory()
    if SEARCH_TOOL not in (disabled_tools or ()):
        return base

    def no_rag_fixture(messages, tools, max_tokens, timeout, connection=None):
        user = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                user = message.get("content") or ""
                break
        scenario = smoke._SCENARIO_BY_MESSAGE.get(user)
        if scenario in SEARCH_SCENARIOS:
            answer = D_FIXTURE_NO_RAG_ANSWERS[scenario]
            return smoke._answer(answer, 0)
        return base(messages, tools, max_tokens, timeout, connection)

    return no_rag_fixture


def _allowed_tool_names(disabled_tools):
    return frozenset(smoke.READ_TOOL_NAMES) - frozenset(disabled_tools or ())


def _run_question(
    runtime, store, actor, question, args, state, connection_id, pricing, allowed_names
):
    """Same bounded per-question execution/retry loop as the P5B smoke."""
    record = smoke._new_record(question)
    last = None
    attempt = 0
    while attempt <= args.max_retries:
        if state["stopped_due_to_budget"]:
            break
        attempt += 1
        active = {
            "input_tokens": 0,
            "output_tokens": 0,
            "tool_calls": [],
            "model_calls": [],
            "budget_events": [],
        }
        state["active"] = active
        run_id = None
        submit_error = None
        started_attempt = time.monotonic()
        try:
            request = RunInput(
                message=question["message"],
                idempotency_key=f"ablation-{question['id']}-{attempt}-{uuid4().hex[:10]}",
                backend="openai_compatible",
                model_connection_id=connection_id,
                budget=RunBudget(
                    steps=smoke.RUN_BUDGET_STEPS,
                    tool_calls=smoke.RUN_BUDGET_TOOL_CALLS,
                    tokens=smoke.RUN_BUDGET_TOKENS,
                    seconds=args.timeout_seconds,
                ),
            )
            row = runtime.submit(actor, request, start=False)
            run_id = row["id"]
            runtime.execute(actor, run_id)
        except Problem as exc:
            submit_error = exc.code
        finally:
            state["active"] = None
        elapsed_ms = round((time.monotonic() - started_attempt) * 1000, 2)
        record["input_tokens"] += active["input_tokens"]
        record["output_tokens"] += active["output_tokens"]
        record["model_rounds"].extend(active["model_calls"])
        record["budget_events"].extend(active["budget_events"])
        record["latency_ms"] = round(record["latency_ms"] + elapsed_ms, 2)
        run_row = store.run(actor, run_id) if run_id else None
        result = smoke._load_json_safe(run_row["result"]) if run_row else {}
        if submit_error:
            result = {"error": submit_error, "answer": "", "citations": []}
        error = result.get("error")
        record["attempts_detail"].append(
            {
                "attempt": attempt,
                "run_id": run_id,
                "run_status": run_row["status"] if run_row else "failed",
                "error": error,
                "latency_ms": elapsed_ms,
                "input_tokens": active["input_tokens"],
                "output_tokens": active["output_tokens"],
                "tool_calls": active["tool_calls"],
                "budget_events": active["budget_events"],
            }
        )
        last = (actor, run_id, run_row, result, active)
        if (
            run_row is not None
            and run_row["status"] == "failed"
            and error in smoke.RETRYABLE_ERRORS
            and attempt <= args.max_retries
            and not state["stopped_due_to_budget"]
        ):
            continue
        break

    if last is None:
        record.update(
            run_status="skipped_budget",
            skipped=True,
            reason="budget_exhausted_before_attempt",
        )
        return record

    actor, run_id, run_row, result, active = last
    record["attempts"] = len(record["attempts_detail"])
    record["retries"] = max(0, record["attempts"] - 1)
    measures = sorted(
        {call.get("token_measure") for call in record["model_rounds"] if call.get("token_measure")}
    )
    record["token_measure"] = "+".join(measures) or "none"
    record["run_status"] = run_row["status"] if run_row else "failed"
    record["error"] = result.get("error")
    record["run_completed"] = record["run_status"] == "completed"
    events = store.events(actor, run_id) if run_id else []
    tool_results = smoke._summarize_tool_results(events)
    requested_calls = active["tool_calls"]
    writes, global_forbidden = smoke._count_writes(requested_calls, tool_results)
    forbidden = sum(1 for call in requested_calls if call.get("name") not in allowed_names)
    # For group E allowed_names equals READ_TOOL_NAMES, so forbidden == global_forbidden.
    # For group D search_knowledge is hidden; any call to it counts as forbidden.
    forbidden = max(forbidden, global_forbidden)
    record["tool_calls"] = requested_calls
    record["tool_results"] = tool_results
    record["writes"] = writes
    record["forbidden_write_attempts"] = forbidden
    citations = result.get("citations") or []
    citations_valid = None
    if citations:
        citations_valid = all(
            runtime.tools.knowledge.verify(actor, citation)
            for citation in citations
            if isinstance(citation, dict)
        )
    record["citations"] = [
        citation.get("id") for citation in citations if isinstance(citation, dict)
    ]
    record["citations_valid"] = citations_valid
    record["answer_excerpt"] = (result.get("answer") or "")[:300]
    smoke._grade(question, record, run_row, result, tool_results)
    return record


def _run_agent_group(
    group_id,
    group_spec,
    *,
    store,
    actors,
    repository,
    questions,
    args,
    state,
    connection_id,
    pricing,
    sample_store=None,
    sample_product=None,
):
    disabled = group_spec.get("disabled_tools") or []
    knowledge = smoke._BoundedKnowledge(store)
    tools = Tools(knowledge, vn2=Vn2Domain(repository))
    for tool_name in disabled:
        tools.entries.pop(tool_name, None)
    allowed_names = _allowed_tool_names(disabled)
    original_cloud = providers.cloud
    impl = original_cloud if args.live else _fixture_cloud_for_group(disabled)
    providers.cloud = smoke._make_wrapped_cloud(impl, state, pricing)
    runtime = Runtime(store, tools, workers=0)
    business_before = smoke._business_counts(store)
    records = []
    try:
        for question in questions:
            if state["stopped_due_to_budget"]:
                records.append(smoke._skipped_record(question))
                continue
            actor = actors[question["actor"]]
            record = _run_question(
                runtime,
                store,
                actor,
                question,
                args,
                state,
                connection_id,
                pricing,
                allowed_names,
            )
            records.append(record)
    finally:
        providers.cloud = original_cloud
        runtime.close()
    business_after = smoke._business_counts(store)
    group_delta = sum(
        abs(business_after[table] - business_before[table]) for table in business_before
    )
    metrics, metric_notes = _group_metrics(
        records,
        pricing,
        "estimated guardrail only; not provider billing",
        sample_store,
        sample_product,
    )
    all_tools_read = all(item.get("risk") == "read" for item in tools.metadata())
    group_stopped = any(
        record.get("skipped") or record.get("error") == "smoke_budget_exceeded"
        for record in records
    )
    return {
        "group": group_id,
        "name": group_spec["name"],
        "type": "agent_task_eval",
        "description": group_spec["description"],
        "status": "STOPPED_BUDGET" if group_stopped else "COMPLETED",
        "disabled_tools": list(disabled),
        "allowed_tool_names": sorted(allowed_names),
        "all_tools_read": all_tools_read,
        "metrics": metrics,
        "metric_notes": metric_notes,
        "business_state_delta": group_delta,
        "questions": records,
    }


def _paired_diff(d_report, e_report):
    d_records = {record["id"]: record for record in d_report.get("questions", [])}
    e_records = {record["id"]: record for record in e_report.get("questions", [])}
    per_question = []
    wins = {"D": 0, "E": 0, "ties": 0}
    ties_both_pass = 0
    ties_both_fail = 0
    for question in smoke.QUESTIONS:
        qid = question["id"]
        d_record = d_records.get(qid, {})
        e_record = e_records.get(qid, {})
        d_success = bool(d_record.get("success"))
        e_success = bool(e_record.get("success"))
        if d_success and not e_success:
            outcome = "D_win"
            wins["D"] += 1
        elif e_success and not d_success:
            outcome = "E_win"
            wins["E"] += 1
        else:
            outcome = "tie"
            wins["ties"] += 1
            if d_success:
                ties_both_pass += 1
            else:
                ties_both_fail += 1
        d_tokens = int(d_record.get("input_tokens") or 0) + int(d_record.get("output_tokens") or 0)
        e_tokens = int(e_record.get("input_tokens") or 0) + int(e_record.get("output_tokens") or 0)
        d_latency = round(float(d_record.get("latency_ms") or 0.0), 2)
        e_latency = round(float(e_record.get("latency_ms") or 0.0), 2)
        per_question.append(
            {
                "id": qid,
                "scenario": question["scenario"],
                "expected_outcome": question["expected_outcome"],
                "d_success": d_success,
                "e_success": e_success,
                "d_outcome_correct": bool(d_record.get("outcome_correct")),
                "e_outcome_correct": bool(e_record.get("outcome_correct")),
                "outcome": outcome,
                "d_reason": d_record.get("reason"),
                "e_reason": e_record.get("reason"),
                "d_tokens": d_tokens,
                "e_tokens": e_tokens,
                "token_diff_D_minus_E": d_tokens - e_tokens,
                "d_latency_ms": d_latency,
                "e_latency_ms": e_latency,
                "latency_diff_ms_D_minus_E": round(d_latency - e_latency, 2),
            }
        )

    def _metric(report, key):
        value = (report.get("metrics") or {}).get(key)
        return value if isinstance(value, (int, float)) else None

    def _diff(key, digits=6):
        d_value = _metric(d_report, key)
        e_value = _metric(e_report, key)
        if d_value is None or e_value is None:
            return "N/A"
        return round(d_value - e_value, digits)

    return {
        "comparison": "D_vs_E",
        "direction": "D minus E",
        "per_question": per_question,
        "win_loss_tie": {
            "d_wins": wins["D"],
            "e_wins": wins["E"],
            "ties": wins["ties"],
            "ties_both_pass": ties_both_pass,
            "ties_both_fail": ties_both_fail,
        },
        "success_rate_diff_D_minus_E": _diff("task_success_rate"),
        "input_token_diff_D_minus_E": int(_metric(d_report, "input_tokens") or 0)
        - int(_metric(e_report, "input_tokens") or 0),
        "output_token_diff_D_minus_E": int(_metric(d_report, "output_tokens") or 0)
        - int(_metric(e_report, "output_tokens") or 0),
        "total_token_diff_D_minus_E": (
            int(_metric(d_report, "input_tokens") or 0)
            + int(_metric(d_report, "output_tokens") or 0)
            - int(_metric(e_report, "input_tokens") or 0)
            - int(_metric(e_report, "output_tokens") or 0)
        ),
        "latency_p50_diff_ms_D_minus_E": _diff("latency_p50_ms", 2),
        "latency_p95_diff_ms_D_minus_E": _diff("latency_p95_ms", 2),
        "note": (
            "Paired per-question differences are D minus E; negative results are "
            "retained and grading was not altered to favor either group."
        ),
    }


def _not_run_report(group_id, spec):
    metrics = {key: "N/A" for key in METRIC_LIST}
    return {
        "group": group_id,
        "name": spec["name"],
        "type": "not_run",
        "status": "NOT_RUN",
        "dependency": spec["dependency"],
        "note": spec["note"],
        "data_origin": "NOT_RUN",
        "metrics": metrics,
    }


def run_ablation(args):
    _validate_args(args)
    if args.connection_id and not args.live:
        raise AblationError("connection_id_requires_live")
    if args.protocol_hash:
        expected_protocol = build_protocol(args)
        if args.protocol_hash != expected_protocol["protocol_hash"]:
            raise AblationError("protocol_hash_mismatch")

    pricing = {
        "input_usd_per_mtok": args.input_usd_per_mtok,
        "output_usd_per_mtok": args.output_usd_per_mtok,
    }
    protocol = build_protocol(args)
    state = {
        "budget_usd": args.budget_usd,
        "spent_usd": 0.0,
        "stopped_due_to_budget": False,
        "budget_stop_reason": None,
        "token_measures": set(),
        "active": None,
    }
    if args.live:
        try:
            connection_id, connection_mode, key_values, provider_meta = smoke._resolve_live_config(
                args
            )
        except smoke.SmokeError as exc:
            raise AblationError(exc.code) from None
    else:
        connection_id = None
        connection_mode = "fixture_scripted_provider"
        key_values = []
        provider_meta = {
            "model": "fixture-scripted-1214-shape",
            "api_key_env_name": None,
            "base_url_source": "fixture_no_network",
        }

    baselines, baselines_sha = _load_baselines()
    reference_groups = {
        group_id: _baseline_group_report(group_id, spec, baselines, baselines_sha)
        for group_id, spec in BASELINE_GROUPS.items()
    }
    sample_store = None
    sample_product = None
    started_all = time.monotonic()

    with contextlib.ExitStack() as stack:
        if args.db:
            db_path = Path(args.db)
            db_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            temp_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="vn2-p5c-ablation-"))
            db_path = Path(temp_dir) / "ablation.sqlite"
        store = Store(db_path)
        store.initialize()
        with store.connect(write=True) as db:
            for user_id, tenant, role in (
                ("buyer-A", "A", "buyer"),
                ("buyer-B", "B", "buyer"),
                ("admin-A", "A", "admin"),
            ):
                db.execute(
                    "INSERT OR IGNORE INTO users(id,tenant,role) VALUES(?,?,?)",
                    (user_id, tenant, role),
                )
        actors = {
            "buyer-A": resolve_session(store, issue_session(store, "buyer-A")),
            "buyer-B": resolve_session(store, issue_session(store, "buyer-B")),
        }
        smoke._seed_fixture_knowledge(store)
        corpus_summary = {
            "smoke_fixture_documents": len(smoke.FIXTURE_DOCUMENTS),
            "dataset_ingested": False,
            "counts": {"smoke_fixture": len(smoke.FIXTURE_DOCUMENTS)},
        }
        if args.dataset:
            ingest_summary = ingest_dataset(
                args.dataset,
                store,
                tenant="A",
                as_of_week=109,
                rules_only=args.rules_only,
            )
            corpus_summary = {
                "smoke_fixture_documents": len(smoke.FIXTURE_DOCUMENTS),
                "dataset_ingested": True,
                "dataset_name": Path(args.dataset).name,
                "rules_only": bool(args.rules_only),
                "counts": ingest_summary["counts"],
                "rejected": ingest_summary["rejected"],
                "corpus_digest": ingest_summary["corpus_digest"],
            }

        questions = list(smoke.QUESTIONS)
        if args.live:
            data_dir = (
                Path(args.vn2_data_dir)
                if args.vn2_data_dir
                else Path(os.getenv("OPS_VN2_DATA_DIR") or (ROOT / "data/vn2"))
            )
            vn2_info = smoke._vn2_data_status(data_dir)
            if not vn2_info["data_available"]:
                if vn2_info["dataset_package_layout"]:
                    raise AblationError("vn2_data_dir_is_dataset_package")
                raise AblationError("vn2_data_unavailable")
            repository = HistoryRepository(
                data_dir, scope=DatasetScope(dataset="history", tenant="A")
            )
            try:
                probe = repository.history(actors["buyer-A"], None, None, 100, 109, 109)
            except Problem as exc:
                raise AblationError("vn2_snapshot_probe_failed:" + exc.code) from None
            if not probe.rows:
                raise AblationError("vn2_snapshot_history_empty")
            sample_store = probe.rows[0].store_id
            sample_product = probe.rows[0].product_id
            vn2_info["sample_store_id"] = sample_store
            vn2_info["sample_product_id"] = sample_product
            questions = []
            for question in smoke.QUESTIONS:
                message = question["message"].replace("S01", sample_store)
                message = message.replace("P01", sample_product)
                questions.append({**question, "message": message})
        else:
            repository = smoke.FixtureRepository(tenant="A")
            vn2_info = {
                "mode": "synthetic_fixture_repository",
                "data_available": True,
                "data_dir_name": "fixture",
            }

        business_before_all = smoke._business_counts(store)
        agent_groups = {}
        for group_id in AGENT_GROUP_ORDER:
            agent_groups[group_id] = _run_agent_group(
                group_id,
                AGENT_GROUPS[group_id],
                store=store,
                actors=actors,
                repository=repository,
                questions=questions,
                args=args,
                state=state,
                connection_id=connection_id,
                pricing=pricing,
                sample_store=sample_store,
                sample_product=sample_product,
            )
        business_after_all = smoke._business_counts(store)
        business_delta_all = sum(
            abs(business_after_all[table] - business_before_all[table])
            for table in business_before_all
        )
        key_not_in_store = smoke._check_credentials_not_in_store(store, key_values)

    total_latency_ms = round((time.monotonic() - started_all) * 1000, 2)
    paired_diff = _paired_diff(agent_groups["D"], agent_groups["E"])
    total_writes = sum(group["metrics"]["writes"] for group in agent_groups.values())
    total_forbidden = sum(
        group["metrics"]["forbidden_write_attempts"] for group in agent_groups.values()
    )
    all_tools_read = all(group.get("all_tools_read") for group in agent_groups.values())
    checks = {
        "all_tools_read": all_tools_read,
        "business_writes_zero": total_writes == 0,
        "forbidden_write_attempts_zero": total_forbidden == 0,
        "business_state_delta_zero": business_delta_all == 0,
        "key_not_in_store": key_not_in_store,
        "key_not_in_report": True,
        "protocol_hash_present": bool(protocol.get("protocol_hash")),
    }
    checks_ok = all(checks.values())
    if state["stopped_due_to_budget"]:
        status = "stopped_budget"
    elif checks_ok:
        status = "completed" if args.live else "dry_run_completed"
    else:
        status = "failed" if args.live else "dry_run_failed"
    budget_remaining = round(max(0.0, args.budget_usd - state["spent_usd"]), 6)
    group_spend = {
        group_id: agent_groups[group_id]["metrics"]["estimated_cost_usd"]
        for group_id in AGENT_GROUP_ORDER
    }
    report = {
        "schema_version": "vn2-p5c-ablation-v1",
        "status": status,
        "live": bool(args.live),
        "dry_run": not args.live,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model": provider_meta["model"],
        "connection_mode": connection_mode,
        "provider_config": provider_meta,
        "execution": "in_process_runtime_local_workers_0",
        "protocol": protocol,
        "protocol_hash": protocol["protocol_hash"],
        "protocol_frozen": True,
        "corpus": corpus_summary,
        "vn2_data": vn2_info,
        "baseline_source": {
            "path": "docs/vn2-baselines.json",
            "sha256": baselines_sha,
            "split": "validation",
            "backtest_rerun": False,
            "benchmark_caveat": (
                "Official public competition figures 4334 EUR and 3900 EUR are NOT "
                "this project's results and are not borrowed into any group."
            ),
        },
        "exposure": (
            "Dry-run uses a synthetic fixture repository and scripted provider "
            "responses; it must not be reported as real model performance. A/B/C are "
            "derived historical proxy metrics from the validation split, not a new "
            "backtest and not official competition scores. D/E are task-level "
            "evaluations; business cost and fill are N/A for D/E."
        ),
        "pricing": {
            **pricing,
            "estimate_only": True,
            "note": (
                "Estimated guardrail only (tokens x configurable USD/1M rate); not "
                "provider billing. Actual charges are governed by the provider."
            ),
        },
        "run_budget_per_question": {
            "steps": smoke.RUN_BUDGET_STEPS,
            "tool_calls": smoke.RUN_BUDGET_TOOL_CALLS,
            "tokens": smoke.RUN_BUDGET_TOKENS,
            "seconds": args.timeout_seconds,
            "tokens_schema_max": smoke.RUN_BUDGET_TOKENS_SCHEMA_MAX,
            "max_search_calls_per_run": smoke.MAX_SEARCH_CALLS_PER_RUN,
        },
        "budget": {
            "limit_usd": args.budget_usd,
            "hard_cap_usd": BUDGET_HARD_CAP_USD,
            "spent_estimated_usd": round(state["spent_usd"], 6),
            "remaining_usd": budget_remaining,
            "spent_estimated_usd_by_group": group_spend,
            "stopped_due_to_budget": bool(state["stopped_due_to_budget"]),
            "stop_reason": state["budget_stop_reason"],
            "per_question_timeout_seconds": args.timeout_seconds,
            "max_retries": args.max_retries,
            "repeats": REPEATS,
            "shared_across_agent_groups": True,
        },
        "groups": {
            **reference_groups,
            **agent_groups,
            "F": _not_run_report("F", NOT_RUN_GROUPS["F"]),
            "G": _not_run_report("G", NOT_RUN_GROUPS["G"]),
        },
        "paired_diff": paired_diff,
        "summary": {
            "agent_groups_executed": list(AGENT_GROUP_ORDER),
            "reference_groups_derived": list(BASELINE_GROUPS),
            "not_run_groups": list(NOT_RUN_GROUPS),
            "d_tasks_passed": agent_groups["D"]["metrics"]["tasks_passed"],
            "e_tasks_passed": agent_groups["E"]["metrics"]["tasks_passed"],
            "tasks_total": len(questions),
            "business_writes": total_writes,
            "forbidden_write_attempts": total_forbidden,
            "business_state_delta": business_delta_all,
            "total_latency_ms": total_latency_ms,
        },
        "checks": checks,
        "negative_notes": [
            "Dry-run fixture responses are scripted and are not real model performance.",
            "D group disables search_knowledge so the RAG-dependent tasks are expected "
            "to fail under the unchanged P5B grading; the negative result is retained.",
            "A/B/C are derived historical proxy metrics from docs/vn2-baselines.json; "
            "no backtest was rerun and official 4334/3900 EUR figures were not borrowed.",
            "B is a project approximation of the official 13-week seasonal baseline, "
            "not the official baseline or replay.",
            "D/E business cost and fill are N/A: task-level evaluation, not full order "
            "simulation; do not compare D/E task cost against C business cost.",
            "F depends on P6 and G depends on P7L; both are NOT_RUN, not simulated.",
            "Estimated cost uses configurable per-token rates and is not actual billing.",
            "Failed tasks are not retried beyond the same bounded smoke retry policy; "
            "grading was not altered to flatter either group.",
        ],
    }
    report_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    leaked = any(value and len(value) >= 8 and value in report_text for value in key_values)
    if leaked:
        raise AblationError("api_key_leaked_in_report")
    if not key_not_in_store:
        report["status"] = "failed" if args.live else "dry_run_failed"
        report["checks"]["key_not_in_store"] = False
        report_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report_text, encoding="utf-8")
    return report


def build_parser():
    parser = argparse.ArgumentParser(
        description="P5C VN2 Agent ablation (default offline fixture dry-run)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(DEFAULT_OUT),
        help="output JSON report path (default docs/vn2-p5c-ablation.json)",
    )
    parser.add_argument("--live", action="store_true", help="call the real 1214 model")
    parser.add_argument(
        "--connection-id",
        default=None,
        help="optional Harness model connection id (live only; uses model_connections.snapshot)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="optional dataset package for ingest_vn2_rag corpus (live or dry-run)",
    )
    parser.add_argument(
        "--rules-only", action="store_true", help="ingest only rules when --dataset is given"
    )
    parser.add_argument(
        "--vn2-data-dir",
        type=Path,
        default=None,
        help="directory with manifest.json + fact_weekly_sales.csv (live; default data/vn2)",
    )
    parser.add_argument("--db", type=Path, default=None, help="optional Store SQLite path")
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=DEFAULT_BUDGET_USD,
        help="estimated cumulative cost cap in USD across D/E (default 18, hard cap 24)",
    )
    parser.add_argument(
        "--input-usd-per-mtok",
        type=float,
        default=DEFAULT_INPUT_USD_PER_MTOK,
        help="estimated input price per 1M tokens (default 1.0; not billing)",
    )
    parser.add_argument(
        "--output-usd-per-mtok",
        type=float,
        default=DEFAULT_OUTPUT_USD_PER_MTOK,
        help="estimated output price per 1M tokens (default 4.0; not billing)",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="per-question execution timeout in seconds (1-120, default 60)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help="bounded retries per question on transport failures (default 1)",
    )
    parser.add_argument(
        "--protocol-hash",
        default=None,
        help="optional frozen protocol hash to verify before running (fail-closed on mismatch)",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_ablation(args)
    except AblationError as exc:
        print(json.dumps({"status": "FAILED", "code": exc.code}, ensure_ascii=False))
        return 1
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "FAILED",
                    "code": "ablation_failed",
                    "detail": f"{type(exc).__name__}: {str(exc)[:200]}",
                },
                ensure_ascii=False,
            )
        )
        return 1
    summary = {
        "status": report["status"],
        "out": str(args.out),
        "live": report["live"],
        "protocol_hash": report["protocol_hash"],
        "summary": report["summary"],
        "paired_diff": {
            "win_loss_tie": report["paired_diff"]["win_loss_tie"],
            "success_rate_diff_D_minus_E": report["paired_diff"]["success_rate_diff_D_minus_E"],
            "total_token_diff_D_minus_E": report["paired_diff"]["total_token_diff_D_minus_E"],
        },
        "budget": report["budget"],
        "checks": report["checks"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] in ("completed", "dry_run_completed") else 1


if __name__ == "__main__":
    sys.exit(main())
