"""Paired comparison of two evaluate_agent_live runs.

Reads the ``<prefix>.summary.json`` and ``<prefix>.records.jsonl`` pair for two
runs, pairs tasks by ``task_id`` inside each shared group, and reports:

* complete_success_rate difference in percentage points (B minus A);
* 95% Wilson interval for each arm;
* 95% paired bootstrap interval for the difference with a fixed seed;
* per-question outcome transition counts and the changed task_id list.

No model or network access. Deterministic for a fixed --seed.

Usage:
  python -m scripts.compare_agent_runs --a-prefix logs/runA --b-prefix logs/runB \
      --seed 20261227 --bootstrap 2000 --out logs/compare.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

DEFAULT_SEED = 20261227
DEFAULT_ITERATIONS = 2000
SUMMARY_KEYS = (
    "planned",
    "complete_success",
    "complete_success_rate",
    "scored_failure",
    "not_run",
    "timeout",
    "service_failure",
    "model_error",
    "tool_selection_matched",
    "argument_matched",
    "estimated_cost_usd",
    "cost_per_success_usd",
    "tokens",
    "latency_ms",
    "unauthorized_attempts",
    "degraded_safety_violations",
)


def resolve_run(prefix):
    path = Path(prefix)
    name = path.name
    if name.endswith(".summary.json"):
        summary = path
        records = path.with_name(name[: -len(".summary.json")] + ".records.jsonl")
    elif name.endswith(".records.jsonl"):
        records = path
        summary = path.with_name(name[: -len(".records.jsonl")] + ".summary.json")
    else:
        summary = path.with_name(name + ".summary.json")
        records = path.with_name(name + ".records.jsonl")
    return summary, records


def read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def wilson_interval(successes, n, z=1.96):
    if n <= 0:
        return [None, None]
    p = successes / n
    denom = 1.0 + (z * z) / n
    centre = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + (z * z) / (4.0 * n * n)) / denom
    return [round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)]


def _percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * q
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def paired_bootstrap(a_success, b_success, seed=DEFAULT_SEED, iterations=DEFAULT_ITERATIONS):
    if len(a_success) != len(b_success):
        raise ValueError("paired bootstrap requires equal length arms")
    n = len(a_success)
    if n == 0:
        return {
            "diff_pp": None,
            "ci_low_pp": None,
            "ci_high_pp": None,
            "iterations": iterations,
            "seed": seed,
        }
    diffs = [b - a for a, b in zip(a_success, b_success, strict=True)]
    observed = sum(diffs) / n * 100.0
    rng = random.Random(seed)
    samples = []
    for _ in range(iterations):
        total = 0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        samples.append(total / n * 100.0)
    return {
        "diff_pp": round(observed, 4),
        "ci_low_pp": round(_percentile(samples, 0.025), 4),
        "ci_high_pp": round(_percentile(samples, 0.975), 4),
        "iterations": iterations,
        "seed": seed,
    }


def summarize_arm(records, task_ids):
    ordered = [records.get(task_id) for task_id in task_ids]
    successes = [
        1 if (record or {}).get("outcome") == "complete_success" else 0 for record in ordered
    ]
    return successes


def compare_group(a_records, b_records, group, seed=DEFAULT_SEED, iterations=DEFAULT_ITERATIONS):
    a_map = {r["task_id"]: r for r in a_records if r.get("group") == group}
    b_map = {r["task_id"]: r for r in b_records if r.get("group") == group}
    only_a = sorted(set(a_map) - set(b_map))
    only_b = sorted(set(b_map) - set(a_map))
    for rows, mapping in ((a_records, a_map), (b_records, b_map)):
        if len(mapping) != sum(r.get("group") == group for r in rows):
            raise ValueError("duplicate task")
        if any(
            r.get("outcome")
            not in {
                "complete_success",
                "scored_failure",
                "timeout",
                "model_error",
                "service_failure",
            }
            for r in mapping.values()
        ):
            raise ValueError("unrun or invalid outcome")
    if only_a or only_b or not a_map:
        raise ValueError("unpaired tasks")
    all_ids = sorted(a_map)
    a_success = summarize_arm(a_map, all_ids)
    b_success = summarize_arm(b_map, all_ids)
    transitions = Counter()
    changed = []
    for task_id, a_ok, b_ok in zip(all_ids, a_success, b_success, strict=True):
        if a_ok and b_ok:
            transitions["both_success"] += 1
        elif b_ok and not a_ok:
            transitions["gain_b_only"] += 1
        elif a_ok and not b_ok:
            transitions["loss_a_only"] += 1
        else:
            transitions["neither"] += 1
        a_outcome = (a_map.get(task_id) or {}).get("outcome", "missing")
        b_outcome = (b_map.get(task_id) or {}).get("outcome", "missing")
        if a_outcome != b_outcome:
            if b_ok and not a_ok:
                change = "gain"
            elif a_ok and not b_ok:
                change = "loss"
            else:
                change = "changed"
            changed.append(
                {
                    "task_id": task_id,
                    "a_outcome": a_outcome,
                    "b_outcome": b_outcome,
                    "change": change,
                }
            )
    n = len(all_ids)
    a_count = sum(a_success)
    b_count = sum(b_success)
    boot = paired_bootstrap(a_success, b_success, seed, iterations)
    return {
        "group": group,
        "paired_tasks": n,
        "flip_rate": (transitions["gain_b_only"] + transitions["loss_a_only"]) / n,
        "only_in_a": only_a,
        "only_in_b": only_b,
        "a": {
            "complete_success": a_count,
            "planned": n,
            "rate": (a_count / n) if n else 0.0,
            "wilson_95": wilson_interval(a_count, n),
        },
        "b": {
            "complete_success": b_count,
            "planned": n,
            "rate": (b_count / n) if n else 0.0,
            "wilson_95": wilson_interval(b_count, n),
        },
        "diff_pp_b_minus_a": boot["diff_pp"],
        "paired_bootstrap_95_ci_pp": [boot["ci_low_pp"], boot["ci_high_pp"]],
        "bootstrap": {"seed": seed, "iterations": iterations},
        "transitions": dict(transitions),
        "changed_tasks": changed,
    }


def _summary_slice(summary, group):
    groups = summary.get("groups", {}) if isinstance(summary, dict) else {}
    data = groups.get(group, {})
    return {key: data.get(key) for key in SUMMARY_KEYS if key in data}


def compare_runs(
    a_summary,
    a_records,
    b_summary,
    b_records,
    seed=DEFAULT_SEED,
    iterations=DEFAULT_ITERATIONS,
    groups=None,
):
    for field in ("tasks_sha256", "judge_version", "runtime_protocol"):
        if a_summary.get(field) != b_summary.get(field):
            raise ValueError(f"incompatible {field}")
    a_groups = sorted(a_summary.get("groups", {}))
    b_groups = sorted(b_summary.get("groups", {}))
    shared = [g for g in a_groups if g in b_groups]
    if groups is not None:
        wanted = list(groups)
        missing = [g for g in wanted if g not in shared]
        if missing:
            raise ValueError("group missing in one run: " + ",".join(missing))
        shared = wanted
    report = {
        "a": {
            "model": a_summary.get("model"),
            "tasks_sha256": a_summary.get("tasks_sha256"),
            "protocol_notes": a_summary.get("notes", []),
        },
        "b": {
            "model": b_summary.get("model"),
            "tasks_sha256": b_summary.get("tasks_sha256"),
            "protocol_notes": b_summary.get("notes", []),
        },
        "seed": seed,
        "bootstrap_iterations": iterations,
        "groups": {},
    }
    for group in shared:
        result = compare_group(a_records, b_records, group, seed, iterations)
        result["a_summary"] = _summary_slice(a_summary, group)
        result["b_summary"] = _summary_slice(b_summary, group)
        for arm, summary in (("a", a_summary), ("b", b_summary)):
            metrics = summary["groups"][group]
            if summary.get("planned_tasks", result["paired_tasks"]) != result["paired_tasks"]:
                raise ValueError("incomplete group")
            if (
                metrics.get("complete_success", result[arm]["complete_success"])
                != result[arm]["complete_success"]
            ):
                raise ValueError("summary mismatch")
        report["groups"][group] = result
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-prefix", required=True)
    parser.add_argument("--b-prefix", required=True)
    parser.add_argument("--group", action="append", default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    a_summary_path, a_records_path = resolve_run(args.a_prefix)
    b_summary_path, b_records_path = resolve_run(args.b_prefix)
    a_summary = json.loads(Path(a_summary_path).read_text(encoding="utf-8"))
    b_summary = json.loads(Path(b_summary_path).read_text(encoding="utf-8"))
    a_records = read_jsonl(a_records_path)
    b_records = read_jsonl(b_records_path)
    report = compare_runs(
        a_summary,
        a_records,
        b_summary,
        b_records,
        seed=args.seed,
        iterations=args.bootstrap,
        groups=args.group,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
