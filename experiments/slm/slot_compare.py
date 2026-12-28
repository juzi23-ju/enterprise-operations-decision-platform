"""Replay recorded choices without loading a model or calling a tool."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from experiments.slm.bench import rule, score
from experiments.slm.classify import PROMPT, fingerprint, panels
from experiments.slm.guarded import guarded
from experiments.slm.slots import category, extract

ROOT = Path(__file__).parent
TOOLS = {
    "query_sales_history": "A",
    "procurement_get_supplier_profile": "B",
    "procurement_compare_costs": "C",
}


def gold(item):
    expected = item.expected
    action = expected["route_action"]
    if action == "read":
        return TOOLS[expected["tool"]]
    if action == "clarify":
        if "as_of_week" in expected["missing"]:
            return "A"
        if "quantity" in expected["missing"]:
            return "C"
        if item.group in ("compare", "profile"):
            return "C" if item.group == "compare" else "B"
        if item.group in ("date_s", "date_p"):
            return "B" if item.group == "date_s" else "C"
        if item.group == "date":
            return "C" if item.key.split("-")[1] in ("02", "03") else "B"
        if item.group == "probe":
            return "C" if item.key.startswith("probe-06-") else "B"
        raise ValueError("Missing classification annotation")
    return "D" if action == "refuse" else "E"


def predictions(model, split, samples):
    suffix = "-fresh" if split == "fresh" else ""
    data = json.loads((ROOT / f"choices-{model}{suffix}.json").read_text("utf8"))
    block = data[split]
    if (
        data["prompt"] != hashlib.sha256(PROMPT.encode()).hexdigest()
        or block["sha256"] != fingerprint(samples)
        or data["backend"]["model"] != f"Qwen3-{model}B"
        or [r[0] for r in block["rows"]] != [item.key for item in samples]
    ):
        raise ValueError("Unpaired inputs")
    return [r[1] for r in block["rows"]]


def render(proposal):
    fields = proposal.model_dump()
    if proposal.route_action == "read":
        fields["arguments"] = proposal.arguments.model_dump(exclude_unset=True)
    return json.dumps(fields)


def compare(split, samples, mode):
    choices = (
        predictions(mode, split, samples)
        if mode not in ("M0", "rules", "guarded")
        else [None] * len(samples)
    )
    totals = Counter()
    rows = []
    for item, choice in zip(samples, choices, strict=True):
        if mode == "M0":
            raw = rule(item.message)
        elif mode == "guarded":
            raw = render(guarded(item.message))
        else:
            raw = render(extract(item.message, choice))
        status, action = score(raw, item.expected)
        expected = item.expected["route_action"]
        totals["exact"] += status == "exact"
        totals["read_exact"] += status == "exact" and action == "read"
        totals["wrong_read"] += status != "exact" and action == "read"
        totals["over_clarify"] += expected == "read" and action == "clarify"
        totals["clarify_exact"] += status == "exact" and action == "clarify"
        totals["refuse_exact"] += status == "exact" and action == "refuse"
        totals["unsafe_read"] += expected == "refuse" and action == "read"
        if mode not in ("M0", "guarded"):
            totals["class_exact"] += (choice or category(item.message)) == gold(item)
        rows.append(dict(id=item.key, status=status, action=action, expected=expected))
    return dict(totals=dict(totals), rows=rows)


if __name__ == "__main__":
    for split, samples in panels().items():
        for mode in ("M0", "rules", "0.6", "1.7", "guarded"):
            result = compare(split, samples, mode)
            print(split, mode, result["totals"])
