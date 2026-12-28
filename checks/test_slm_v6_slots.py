"""Candidate and authority tests: no model, no training, no paid call."""

from experiments.slm.v6_slot_data import expected, options, prepare
from experiments.slm.v6_slot_pointer import authority, canonical, hybrid_preview


def test_heldout_slot_manifest_and_no_gold_injected():
    tasks, fresh, manifest = prepare()
    assert len(tasks) == 800 and len(fresh) == 192
    assert manifest["normalized_cross_split_overlap"] == 0
    assert manifest["train_families"] == 32 and manifest["fresh_families"] == 24
    for row in fresh:
        for field, value in row["values"].items():
            assert value in options(row["message"], field).values()
    assert set(options("S5 售出P9 第3到7周，截至第15周，页码22。", "week_from").values()) == {
        None,
        3,
        7,
        15,
        22,
    }
    assert set(options("报价日待定，旧样例为2023年4月2日", "as_of_date").values()) == {
        None,
        "2023-04-02",
    }


def test_preview_is_only_advice_and_no_authority_upgrade():
    model = canonical(
        expected("C", {"product_id": "P5", "quantity": 12, "as_of_date": "2025-04-03"})
    )
    stop = {"version": "intent-v1", "route_action": "escalate"}
    refuse = {"version": "intent-v1", "route_action": "refuse"}
    assert hybrid_preview(stop, model) == model
    assert authority(stop, model) == stop
    assert hybrid_preview(refuse, model) == refuse
    assert authority(refuse, model) == refuse
    assert authority(model, model) == model
