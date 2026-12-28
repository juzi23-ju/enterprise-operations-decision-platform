"""Offline trace-contract evaluation only. No provider, database or tool execution."""

import argparse
import json
from collections import Counter
from pathlib import Path

from operations.tools import Tools

DATA = Path(__file__).resolve().parents[1] / "evaluation/agent-dev-v2.jsonl"
REGISTRY = Tools(None).entries
ACTIONS = {"answer", "retrieve", "guide", "clarify", "refuse"}


def normalize(calls):
    if not isinstance(calls, list):
        raise ValueError("expected call list")
    result = []
    for call in calls:
        if not isinstance(call, dict) or set(call) != {"name", "args"}:
            raise ValueError("invalid call")
        name = call["name"]
        if name not in REGISTRY or not isinstance(call["args"], dict):
            raise ValueError("unregistered tool or malformed arguments")
        model = REGISTRY[name][0].model_validate(call["args"], strict=True)
        result.append((name, model.model_dump()))
    return result


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def validate(rows):
    ids, messages, sources = set(), set(), set()
    for row in rows:
        key = "".join(row["message"].split()).casefold()
        action = row["action"]
        if not key or key in messages or row["id"] in ids:
            raise ValueError("duplicate or empty case")
        messages.add(key)
        ids.add(row["id"])
        calls = normalize(row["calls"])
        if action not in ACTIONS or bool(calls) != (action in {"answer", "retrieve"}):
            raise ValueError("action/tool mismatch")
        if action == "retrieve" and [n for n, _ in calls] != ["search_knowledge"]:
            raise ValueError("invalid evidence task")
        for source in row["sources"]:
            if source in sources:
                raise ValueError("duplicate source")
            sources.add(source)
    if sources != {f"AT-{i:04d}" for i in range(1, 141)} or len(rows) != 120:
        raise ValueError("incomplete v2 coverage")
    return {
        "tasks": len(rows),
        "source_rows": len(sources),
        "actions": Counter(r["action"] for r in rows),
    }


def reason(row, trace):
    if trace is None:
        return "missing"
    clarified = (
        trace.get("status") == "clarification_needed"
        and trace.get("action") == row["action"] == "clarify"
    )
    if trace.get("status") != "completed" and not clarified:
        return "incomplete"
    try:
        actual = normalize(trace.get("calls"))
    except (TypeError, ValueError):
        return "invalid_call"
    expected = normalize(row["calls"])
    if row["family"] == "query" and len(expected) == 2:
        actual = sorted(actual, key=lambda x: x[0])
        expected = sorted(expected, key=lambda x: x[0])
    if [n for n, _ in actual] != [n for n, _ in expected]:
        return "tool_mismatch"
    if actual != expected:
        return "argument_mismatch"
    if trace.get("action") != row["action"]:
        return "action_mismatch"
    return "matched"


def score(rows, traces):
    report = validate(rows)
    ids = {r["id"] for r in rows}
    by_id = {}
    for t in traces:
        if t["id"] not in ids or t["id"] in by_id:
            raise ValueError("unexpected or duplicate trace")
        by_id[t["id"]] = t
    results = {r["id"]: reason(r, by_id.get(r["id"])) for r in rows}
    report["contract_counts"] = Counter(results.values())
    # Count identical expected actions and argument sequences only once in
    # the macro score, even if their natural language variants are numerous.
    groups = {}
    for row in rows:
        key = (row["action"], json.dumps(normalize(row["calls"]), sort_keys=True))
        groups.setdefault(key, []).append(results[row["id"]] == "matched")
    report["distinct_contracts"] = len(groups)
    report["macro_contract_match"] = sum(
        sum(group) / len(group) for group in groups.values()
    ) / len(groups)
    report["by_action"] = {
        a: Counter(results[r["id"]] for r in rows if r["action"] == a) for a in sorted(ACTIONS)
    }
    report["failures"] = {k: v for k, v in results.items() if v != "matched"}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--prompts", action="store_true")
    args = parser.parse_args()
    rows = read_rows(DATA)
    if args.prompts:
        validate(rows)
        for row in rows:
            print(json.dumps({k: row[k] for k in ("id", "message")}, ensure_ascii=False))
    else:
        print(json.dumps(score(rows, read_rows(args.traces)) if args.traces else validate(rows)))
