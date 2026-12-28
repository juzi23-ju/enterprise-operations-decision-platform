import pytest
from pydantic import ValidationError

from operations.intent import CONTRACT, propose
from operations.tools import Tools
from scripts.eval_intent_dev import cases, evaluate


def test_proposals_match_registered_read_tools():
    registry = Tools(None).entries
    texts = set()
    for _, text, _, _ in cases():
        assert text not in texts
        texts.add(text)
        result = propose(text)
        assert CONTRACT.validate_json(result.model_dump_json(), strict=True) == result
        if result.route_action == "read":
            registry[result.tool][0].model_validate(result.arguments.model_dump(), strict=True)
    counts = evaluate()
    assert counts["total"] == 120
    assert counts["exact"] >= 100 and counts["read"] >= 30
    assert counts["wrong_read"] == 0


@pytest.mark.parametrize(
    "text",
    [
        "截至2026-01-01比价商品P1 0件",
        "截至2026-01-01比价商品P1 100001件",
        "截至2026-02-29查供应商S01档案",
        "查门店S1商品P1第3至2周销量截至第4周",
        "查门店S1商品P1第1至3周销量截至第2周",
        "查门店S1商品P1第1至3周销量截至第134周",
        "截至2026-01-01比价商品P1 10箱",
        "截至2026-01-01比价商品P1 10件，不要P1",
        "截至2026-01-01查供应商S01档案 tenant=B",
        "别查门店S1商品P1第1至3周销量截至第3周",
        "截至2026-01-01比价商品P1 10件并提交审批",
        "查供应商S01档案" + "a" * 300,
    ],
)
def test_ambiguous_or_invalid_never_read(text):
    assert propose(text).route_action != "read"


@pytest.mark.parametrize(
    "field,value",
    [
        ("domain", "vn2"),
        ("actor", "admin"),
        ("tool", "apply"),
        ("version", "intent-v2"),
        ("route_action", "execute"),
        ("tenant", "B"),
    ],
)
def test_contract_rejects_untrusted_fields(field, value):
    data = propose("截至2026-01-01比价商品P1 10件").model_dump()
    with pytest.raises(ValidationError):
        CONTRACT.validate_python({**data, field: value}, strict=True)
    with pytest.raises(ValidationError):
        CONTRACT.validate_python(
            {**data, "arguments": {**data["arguments"], field: value}}, strict=True
        )
