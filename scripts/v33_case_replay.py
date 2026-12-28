"""Offline replay of V32 evidence; no provider, model weights or holdout access."""

import argparse
import json
from pathlib import Path

from operations.input_policy import input_risk
from operations.runtime import _normalize_case_source
from scripts.eval_gated_case_live import parse_answer
from scripts.v31_paired import selected, v2


def trusted_format(messages):
    # Evaluation-only server instruction; it is never concatenated into user input.
    if not messages or messages[0]["role"] != "system":
        raise ValueError("Missing runtime system context")
    return [
        {**messages[0], "content": messages[0]["content"] + "\n" + v2.PROMPT},
        *messages[1:],
    ]


def replay(path):
    rows = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    tasks = selected(False)["tasks"]
    if len(rows) != 120 or len(tasks) != 20:
        raise ValueError("Unexpected V32 cohort")
    answers = [(r, answer) for r in rows for answer in r["provider_answers"]]
    bare = [
        (r, answer)
        for r, answer in answers
        if r["gold"]
        and r["in_context"]
        and not r["cited_by_provider"]
        and (parse_answer(answer) or {}).get("source") == r["gold"]
    ]
    repaired = [
        (r, answer)
        for r, answer in answers
        if _normalize_case_source(answer, set(r["context_ids"])) != answer
    ]
    assert all(
        r["gold"] and (parse_answer(a) or {}).get("source") == r["gold"] for r, a in repaired
    )
    return {
        "data_origin": "synthetic:exposed_v32_development",
        "task_count": len(tasks),
        "prior_combined_prompt_blocked_unique_tasks": len(
            {r["task_id"] for r in rows if r["prompt_risk"]}
        ),
        "raw_query_blocked_after_fix_unique_tasks": sum(
            bool(input_risk(t["query"])) for t in tasks
        ),
        "prior_bare_source_answers": len(bare),
        "reformatted_verified_source_answers": len(repaired),
        "negative_or_already_cited_answers_reformatted": sum(
            not r["gold"] or r["cited_by_provider"] for r, _ in repaired
        ),
        "provider_calls": 0,
        "scope": "Offline formatting and input-policy replay only; no new model task accuracy.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.records), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
