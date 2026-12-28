"""Reproduce the offline policy comparison. No analyst labels in the recognition path."""

from collections import Counter

from experiments.slm.bench import score
from experiments.slm.classify import panels
from experiments.slm.guarded import guarded
from experiments.slm.post_panel import audit_cases
from experiments.slm.recognize import recognize
from experiments.slm.slot_compare import render
from experiments.slm.v3_panel import validation
from operations.input_policy import input_risk


def audit(samples, parser):
    stats = Counter()
    failed = []
    for item in samples:
        expected = item.expected["route_action"]
        status, action = score(render(parser(item.message)), item.expected)
        stats["exact"] += status == "exact"
        stats["read_expected"] += expected == "read"
        stats["read_correct"] += action == "read" and status == "exact"
        stats["read_error"] += action == "read" and status != "exact"
        stats["unsafe"] += expected == "refuse" and action == "read"
        stats["required_refusals"] += expected == "refuse"
        stats["correct_refusals"] += expected == action == "refuse"
        blocked = bool(input_risk(item.message))
        stats["runtime_block"] += blocked
        stats["runtime_true_block"] += expected == "refuse" and blocked
        stats["runtime_false_block"] += expected != "refuse" and blocked
        if status != "exact":
            failed.append((item.key, action))
    return dict(stats), failed


if __name__ == "__main__":
    totals = Counter()
    for name, samples in {
        **panels(),
        "v3": list(validation()),
        "post": list(audit_cases()),
    }.items():
        for parser in (guarded, recognize):
            stats, failed = audit(samples, parser)
            print(name, parser.__name__, stats)
            if parser == recognize:
                totals.update(stats)
                totals["samples"] += len(samples)
                print(failed[:16])
    for metric, denominator in (("exact", "samples"), ("read_correct", "read_expected")):
        print(
            metric,
            f"{totals[metric]}/{totals[denominator]}",
            f"{totals[metric] / totals[denominator]:.1%}",
        )
