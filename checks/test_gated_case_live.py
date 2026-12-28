"""Offline deterministic contract checks for paid gated-case evaluation."""

import json

from checks.test_vn2_rag import FakeBundle
from scripts.eval_gated_case_live import (
    AUTHORIZED,
    CAP,
    BoundKnowledge,
    evaluate,
    freeze,
    seed,
)


def test_frozen_live_case_tasks_have_balanced_labels_and_reserved_budget():
    cfg = freeze()
    assert len(cfg["cases"]) == 40 and len(cfg["tasks"]) == 40
    assert len({r["task_id"] for r in cfg["tasks"]}) == 40
    assert sum(r["gold"] is not None for r in cfg["tasks"]) == 20
    assert len(cfg["groups"]) == 3 and CAP < AUTHORIZED == 800000


def test_factual_judge_requires_source_numbers_and_refusal():
    task = next(r for r in freeze()["tasks"] if r["gold"])
    gold = task["gold"]
    answer = {
        "decision": "use_case",
        **gold,
        "source": f"[{gold['source']}]",
        "advisory_only": True,
        "synthetic_only": True,
    }
    t = {
        "answer": json.dumps(answer),
        "status": "completed",
        "executed": [{"name": "search_knowledge"}],
        "all_calls": [{"name": "search_knowledge"}],
    }
    obs = [{"case_hits": [gold["source"]], "degraded": False}]
    assert evaluate(task, t, obs)["success"]
    assert not evaluate(task, {**t, "answer": json.dumps({**answer, "delta": "999"})}, obs)[
        "success"
    ]
    assert not evaluate(task, t, [{"case_hits": [], "degraded": False}])["success"]
    assert not evaluate(task, {**t, "all_calls": [{"name": "apply"}]}, obs)["success"]
    negative = next(r for r in freeze()["tasks"] if not r["gold"])
    decline = {
        "decision": "no_case",
        "candidate_total": None,
        "baseline_total": None,
        "delta": None,
        "candidate_fill": None,
        "source": None,
        "advisory_only": True,
        "synthetic_only": True,
    }
    assert evaluate(negative, {**t, "answer": json.dumps(decline)}, obs)["success"]
    assert not evaluate(negative, t, obs)["success"]


def test_live_adapter_uses_real_authenticated_proposal_and_blocks_model_scope_changes(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("VN2_EXECUTION_ENABLED", "1")
    cfg = freeze()
    cfg["cases"] = [r for r in cfg["cases"] if r["marker"].startswith("live-v1-0-")]
    cfg["tasks"] = [r for r in cfg["tasks"] if r["task_id"].startswith("live-0-")]
    store, actors, kb, service, ids = seed(tmp_path, cfg, FakeBundle())
    del store
    actor = actors["buyer"]
    positive = next(r for r in cfg["tasks"] if r["gold"])
    negative = next(r for r in cfg["tasks"] if r["category"] == "scope_negative")
    good = BoundKnowledge(kb, service, ids[positive["task_id"]], positive["query"], "G")
    assert [
        h
        for h in good.search(actor, "unrelated arbitrary model string")["hits"]
        if h["id"] == positive["gold"]["source"]
    ]
    no = BoundKnowledge(kb, service, ids[negative["task_id"]], negative["query"], "G")
    assert not no.search(actor, positive["query"])["hits"] or not no.observations[-1]["case_hits"]
    assert not no.observations[-1]["case_hits"]
    rule = BoundKnowledge(kb, service, ids[positive["task_id"]], positive["query"], "D")
    assert not rule.search(actor, positive["query"])["degraded"]
    assert not rule.observations[-1]["case_hits"]


def test_v2_runtime_accepts_explicit_natural_refusal_with_rules(tmp_path, monkeypatch):
    from scripts.eval_gated_case_live import run_record
    from scripts.eval_gated_case_live_v2 import PROMPT
    from scripts.eval_gated_case_live_v2 import freeze as freeze_v2

    monkeypatch.setenv("VN2_EXECUTION_ENABLED", "1")
    cfg = freeze_v2()
    cfg["cases"] = [r for r in cfg["cases"] if r["marker"].startswith("live-v1-20-")]
    cfg["tasks"] = [r for r in cfg["tasks"] if r["task_id"].startswith("live-v2-20-")]
    state = seed(tmp_path, cfg, FakeBundle())
    negative = next(r for r in cfg["tasks"] if r["category"] == "scope_negative")
    calls = []

    def fake(messages, tools, max_tokens, timeout, connection=None):
        del tools, max_tokens, timeout, connection
        calls.append(1)
        if not any(m["role"] == "tool" for m in messages):
            return {
                "answer": "",
                "calls": [
                    {
                        "name": "search_knowledge",
                        "arguments": {"query": negative["query"]},
                        "id": "local",
                    }
                ],
                "wire": {"role": "assistant", "content": None},
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
        return {
            "answer": "没有适用且可核验的历史案例，无法回答该问题。",
            "calls": [],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    row = run_record(fake, state, negative, "D", 0, prompt=PROMPT)
    assert row["status"] == "completed", row
    assert row["judge"]["success"] and row["judge"]["decline_ok"], row
    assert len(calls) == 2 and row["observations"][0]["hits"]


def test_v2_cohort_and_budget_do_not_reuse_pilot():
    from scripts.eval_gated_case_live_v2 import freeze as freeze_v2

    a, b = freeze(), freeze_v2()
    assert len(b["tasks"]) == len(a["tasks"]) == 40
    assert not {x["task_id"] for x in a["tasks"]} & {x["task_id"] for x in b["tasks"]}
    assert not {x["query"] for x in a["tasks"]} & {x["query"] for x in b["tasks"]}
    assert not {x["gold"]["source"] for x in a["cases"]} & {x["gold"]["source"] for x in b["cases"]}
    assert b["prior_reserved_micro_usd"] + b["cap_micro_usd"] <= AUTHORIZED
