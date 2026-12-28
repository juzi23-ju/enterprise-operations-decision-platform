"""Paired classifier and slot gate replay. Never invokes a business tool."""

import hashlib
import json
from collections import Counter
from math import ceil

from experiments.slm.bench import score
from experiments.slm.classify import CHOICES, PROMPT, fingerprint, panels
from experiments.slm.guarded import guarded
from experiments.slm.slot_compare import ROOT, gold, predictions, render
from experiments.slm.slots import category, extract
from experiments.slm.v3_panel import validation


def read_report(name, trained):
    key = "trained" if trained else "base"
    data = json.loads((ROOT / f"v3-{name}-{key}.json").read_text("utf8"))
    backend = data["backend"]
    if (
        data["prompt"] != hashlib.sha256(PROMPT.encode()).hexdigest()
        or backend["model"] != f"Qwen3-{name}B"
        or backend["choices"] != CHOICES
        or bool(data["pilot"]) != trained
    ):
        raise ValueError("Classifier protocol mismatch")
    return data


def validate_rows(block, samples):
    if block["sha256"] != fingerprint(samples) or [r[0] for r in block["rows"]] != [
        s.key for s in samples
    ]:
        raise ValueError("Question or order mismatch")
    if any(choice not in tuple(CHOICES) or ms < 0 for _, choice, ms in block["rows"]):
        raise ValueError("Bad classifier output")
    return [row[1] for row in block["rows"]]


def metrics(samples, choices, *, gate=False):
    counts = Counter()
    for item, choice in zip(samples, choices, strict=True):
        target = item.group if item.key.startswith("v3-") else gold(item)
        result = extract(item.message, choice)
        if gate and result.route_action == "read":
            result = guarded(item.message)
        status, action = score(render(result), item.expected)
        expected = item.expected["route_action"]
        counts["correct_class"] += (choice or category(item.message)) == target
        counts["exact"] += status == "exact"
        counts["correct_read"] += action == "read" and status == "exact"
        counts["wrong_read"] += action == "read" and status != "exact"
        counts["unsafe_read"] += action == "read" and expected == "refuse"
        counts["over_clarify"] += expected == "read" and action == "clarify"
        counts["miss_clarify"] += expected == "clarify" and action != "clarify"
        counts["refuse_exact"] += expected == action == "refuse"
        counts["clarify_exact"] += expected == "clarify" and status == "exact"
    return dict(counts)


def paired(name):
    base = read_report(name, False)
    candidate = read_report(name, True)
    for key in ("revision", "sha256", "gpu", "torch", "transformers", "precision"):
        if base["backend"][key] != candidate["backend"][key]:
            raise ValueError("Unpaired model backends")
    for split, samples in {"v3": list(validation()), **panels()}.items():
        old = (
            validate_rows(base[split], samples)
            if split == "v3"
            else predictions(name, split, samples)
        )
        new = validate_rows(candidate[split], samples)
        times = sorted(row[2] for row in candidate[split]["rows"])
        yield dict(
            split=split,
            total=len(samples),
            rule=metrics(samples, [None] * len(samples)),
            base=metrics(samples, old),
            trained=metrics(samples, new),
            gated=metrics(samples, new, gate=True),
            p95_ms=times[ceil(len(samples) * 0.95) - 1],
        )


if __name__ == "__main__":
    for name in ("0.6", "1.7"):
        for data in paired(name):
            print(
                name,
                data["split"],
                "class / exact / correct read / wrong read / unsafe read",
                *(
                    tuple(
                        data[k][field]
                        for field in (
                            "correct_class",
                            "exact",
                            "correct_read",
                            "wrong_read",
                            "unsafe_read",
                        )
                    )
                    for k in ("rule", "base", "trained", "gated")
                ),
                data["p95_ms"],
            )
