"""Offline, synthetic before/after measurement of model-bound UTF-8 payloads."""

import json

from operations.runtime import _model_tool_content
from operations.security import Actor
from operations.storage import dump
from operations.tools import Tools


def metric(before, after):
    baseline = len(before.encode())
    compact = len(after.encode())
    return {
        "before_bytes": baseline,
        "after_bytes": compact,
        "reduction_pct": round(100 * (baseline - compact) / baseline, 2),
    }


def samples():
    actor = Actor(id="demo", tenant="fixture", role="buyer", session="offline")
    tools = Tools(None)
    demand = dict(product_id="P-BEV-001", quantity=500, as_of_date="2024-01-15")
    for name, args in (
        ("procurement_list_suppliers", {}),
        (
            "procurement_get_supplier_profile",
            {"supplier_id": "S01", "as_of_date": demand["as_of_date"]},
        ),
        ("procurement_compare_costs", demand),
        ("procurement_generate_options", dict(demand, deadline_days=30)),
        ("procurement_explain_tradeoff", dict(demand, deadline_days=30)),
    ):
        yield name, tools.execute(actor, name, args)


def measure():
    tools = Tools(None)
    menus = {}
    for label, query in (("all", ""), ("procurement", "采购"), ("vn2", "库存")):
        before = [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in tools.specs(query)
        ]
        menus[label] = metric(dump(before), dump(tools.openai(query)))
    results = {}
    raw, packed = [], []
    for name, value in samples():
        before, after = dump(value), _model_tool_content(name, value)
        results[name] = metric(before, after)
        raw.append(before)
        packed.append(after)
    return {
        "menus": menus,
        "results": results,
        "five_synthetic_results": metric("".join(raw), "".join(packed)),
    }


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
