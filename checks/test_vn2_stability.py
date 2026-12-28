from decimal import Decimal
from html.parser import HTMLParser

import pytest

from scripts.render_vn2_stability import render
from scripts.vn2_stability import (
    BASE,
    CURRENT,
    DEV,
    VAL,
    choose,
    evaluate,
    read,
    schedule,
    validate,
)


def test_no_future_cost_or_fill_in_selector():
    data, _ = read()
    for method in ("mean", "minimax"):
        before = schedule(data, VAL, method)
        assert len(set(before)) == 1
        rolling = schedule(data, DEV[2:], method)
        for t in VAL:
            for windows in data.values():
                windows[t]["total_cost"] = Decimal("0.01")
                windows[t]["fill_rate"] = Decimal("0.01")
        assert schedule(data, VAL, method) == before
        assert schedule(data, DEV[2:], method) == rolling
        for t in DEV[2:]:
            for windows in data.values():
                windows[t]["fill_rate"] = Decimal("0.01")
                windows[t]["total_cost"] = Decimal("0.01")
        assert schedule(data, DEV[2:], method)[0] == rolling[0]
        data, _ = read()


def test_selection_tradeoff_and_service_floor():
    def sample(a, b, fill="0.95"):
        return [dict(total_cost=D, fill_rate=Decimal(fill)) for D in (a, b)]

    history = {
        BASE: sample(10, 10),
        "cheap": sample(1, 12),
        "stable": sample(8, 8),
        "unserved": sample(1, 1, "0.94"),
    }
    assert choose(history, False) == "cheap"
    assert choose(history, True) == "stable"


@pytest.mark.parametrize(
    "patch",
    [
        {"start_week": 134},
        {"split": "validation"},
        {"currency": "USD"},
        {"fill_rate": None},
        {"lost_cost": -1},
        {"total_cost": Decimal("NaN")},
        {"total_cost": Decimal("0.01")},
        {"start_week": 70},
    ],
)
def test_reject_invalid_or_out_of_scope_windows(patch):
    data, _ = read()
    data[BASE][62].update(patch)
    with pytest.raises(ValueError):
        validate(
            [dict(candidate_id=BASE, scenario="base", windows=list(data[BASE].values()))], {BASE}
        )


def test_paired_deltas_and_leave_one_out():
    data, _ = read()
    result = evaluate(data)
    row = result["validation"]["MA13"]
    assert row["mean_delta_eur"] == "-172.93"
    assert row["leave_one_out_eur"] == ["-365.60", "74.00"]
    assert "sign_flip" in row["flags"]
    assert row["wins"] == 2 and row["losses"] == 1
    assert row["windows"][0]["candidate"] == CURRENT
    assert result["rolling"]["minimax"]["flags"] == ["lower_fill"]
    assert result["validation"]["minimax"]["ties"] == 3


def test_offline_report():
    data, sha = read()
    html = render(dict(source_sha256=sha, **evaluate(data)))
    HTMLParser().feed(html)
    assert sha in html and html.count("<details") == 10
    assert "€74.00" in html and "已曝光" in html and "<script" not in html
