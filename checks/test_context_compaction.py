import json

import pytest

from operations.runtime import _model_tool_content
from operations.storage import dump
from operations.tools import Tools, _model_schema
from scripts.measure_context import samples


def test_title_is_a_valid_property_name():
    node = {"title": "Product", "properties": {"title": {"title": "Name", "type": "string"}}}
    assert _model_schema(node) == {"properties": {"title": {"type": "string"}}}
    assert node["properties"]["title"]["title"] == "Name"


@pytest.mark.parametrize("query", ["", "采购", "库存"])
def test_model_menu_retains_constraints_and_order(query):
    tools = Tools(None)
    specs = tools.specs(query)
    menu = tools.openai(query)
    for spec, item in zip(specs, menu, strict=True):
        fn = item["function"]
        assert (spec.name, spec.description) == (fn["name"], fn["description"])
        raw = spec.parameters
        assert "title" in raw
        assert len(dump(fn["parameters"])) < len(dump(raw))
        # These generated schemas do not have a field literally named title.
        stripped = json.loads(
            dump(raw), object_hook=lambda d: {k: v for k, v in d.items() if k != "title"}
        )
        assert fn["parameters"] == stripped


def test_procurement_wire_roundtrip_and_original_evidence():
    for name, value in samples():
        before = dump(value)
        content = _model_tool_content(name, value)
        assert len(content.encode()) < len(before.encode())
        assert dump(value) == before
        decoded = json.loads(content)
        for key, table in decoded.items():
            if isinstance(table, dict) and set(table) == {"columns", "rows"}:
                decoded[key] = [
                    dict(zip(table["columns"], row, strict=True)) for row in table["rows"]
                ]
        assert dump(decoded) == before


@pytest.mark.parametrize(
    "tool", ["query_inventory_position", "query_in_transit", "forecast_demand"]
)
def test_table_order_future_columns_and_small_payloads(tool):
    rows = [{"product_id": "P", "store_id": "S", "quantity": i} for i in range(10)]
    rows[2] = dict(reversed(list(rows[2].items())))
    value = {"rows": rows, "has_more": True, "columns": ["quantity"], "evidence": {"rev": 1}}
    compact = json.loads(_model_tool_content(tool, value))
    table = compact["rows"]
    compact["rows"] = [dict(zip(table["columns"], row, strict=True)) for row in table["rows"]]
    assert compact == value
    assert _model_tool_content("search_knowledge", value) == dump(value)
    rows[-1]["future"] = None
    assert _model_tool_content(tool, value) == dump(value)
    small = {"rows": [{"x": 1}] * 3}
    assert _model_tool_content(tool, small) == dump(small)
