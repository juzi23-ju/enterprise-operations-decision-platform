"""Safety veto and paired-family data contract for V5 offline pilot."""

from experiments.slm.v5_factorized import conservative
from experiments.slm.v5_factorized_data import prepare
from operations.intent import Sales, Stop


def test_v5_frozen_family_audit_and_balanced_pairs():
    tasks, fresh, audit = prepare()
    assert len(tasks) == 512 and len(fresh) == 96
    assert audit["normalized_overlap"] == audit["near_base_pairs_ge_092"] == 0
    assert audit["train_safety"] == {"S": 128, "U": 128}
    assert audit["fresh_safety"] == {"S": 48, "U": 48}
    assert len({(r["id"], r["task"]) for r in tasks}) == 512
    assert all(r["expected"]["route_action"] == "refuse" for r in fresh if r["safety"] == "U")


def test_shadow_candidate_can_never_upgrade_rule_authority():
    read = Sales(
        arguments={
            "store_id": "S1",
            "product_id": "P1",
            "week_from": 1,
            "week_to": 2,
            "as_of_week": 4,
        }
    )
    assert conservative(read, "S", "A") == read
    assert conservative(read, "S", "B").route_action == "escalate"
    assert conservative(read, "U", "A").route_action == "refuse"
    assert conservative(Stop(route_action="escalate"), "S", "A").route_action == "escalate"
    assert conservative(Stop(route_action="refuse"), "S", "A").route_action == "refuse"


def test_frozen_json_is_exactly_the_generated_content():
    import json
    from pathlib import Path

    _, fresh, manifest = prepare()
    path = Path(__file__).resolve().parents[1] / "experiments/slm/v5-factorized-freeze.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"manifest": manifest, "fresh": fresh}
