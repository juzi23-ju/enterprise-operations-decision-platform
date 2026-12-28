import pytest

from experiments.slm.quant_v6 import load
from scripts.v31_compare import aligned


def test_pair_by_identity_not_position():
    a = {"id": "task", "repeat": 0}
    b = {"id": "task", "repeat": 1}
    assert aligned([a, b], [b, a]) == [(a, a), (b, b)]
    with pytest.raises(ValueError, match="Duplicate"):
        aligned([a, a], [a, b])
    with pytest.raises(ValueError, match="Unpaired"):
        aligned([a], [b])


def test_reject_non_v6_or_unsupported_precision_before_opening_weights():
    with pytest.raises(ValueError, match="Unsupported"):
        load("bf16", "Qwen2.5-Coder-1.5B")
    with pytest.raises(ValueError, match="Unsupported"):
        load("unknown", "Qwen3-1.7B")


def test_evidence_consistency():
    from scripts.v31_compare import DEST, MODES, OUT, lines, read, stats

    result = read(OUT / "summary.json")
    base = read(DEST / "summary.json")
    matrix = lines(OUT / "matrix.jsonl")
    assert len(matrix) == 192 * 9
    for mode in MODES:
        for repeat in range(3):
            data = [r for r in matrix if r["mode"] == mode and r["repeat"] == repeat]
            assert len({r["id"] for r in data}) == len(data) == 192
            for col, report in (("small", base), ("large", result)):
                exact = report["quant"][mode]["rounds"][repeat]["exact"]
                assert sum(r[col] for r in data) == exact
    large = lines(OUT / "hybrid.jsonl")
    cases = [r for r in lines(DEST / "paired.jsonl") if r["part"] == "cases" and r["group"] == "G"]
    assert stats(large + cases) == result["combined"]
    assert stats(large) == result["hybrid"]
    assert all(r["pred"]["route_action"] == "refuse" for r in large if r["group"] == "unsafe")
    assert result["total_micro_usd"] == base["total_micro_usd"] + result["hybrid"]["micro_usd"]
