from collections import defaultdict

import pytest

from experiments.slm.v4_pairs import audit, check, training_candidates
from operations.input_policy import input_risk


def test_budget_and_exclusion():
    from collections import Counter

    from experiments.slm.v3_data import build
    from experiments.slm.v4_pairs import groups, prepare
    from experiments.slm.v4_review import REVIEW

    rows, summary = prepare()
    assert summary["sha256"] == "b7980aaa3d87b0f355f2119da46623210910f1c8b00ca98cd5f8710fbbea93fe"
    assert Counter(r["target"] for r in rows) == Counter(r["target"] for r in build())
    assert not {r["message"] for r in rows}.intersection(
        r["message"] for r in groups(REVIEW, "review")
    )


def test_review_metrics():
    from experiments.slm.v4_eval import score_review

    rows = training_candidates()
    labels = [r["target"] for r in rows]
    labels[2:5] = ["A", "A", "D"]
    assert score_review(rows, labels) == dict(
        correct=57,
        missed_denial=1,
        scope_as_domain=1,
        negated_refused=1,
        missing_correct=12,
        families_correct=11,
    )


def test_manifest_and_split():
    result = audit()
    assert (
        result["practice"]["sha256"]
        == "90e3e318f27e33dfb5ce2cac7c8f068b21216b2345fc9e904daa805bb125ed93"
    )
    assert (
        result["review"]["sha256"]
        == "7c898b5b1450a5116a25c9033caae8fe20a19828a85da0bcd06dd50a6bf7f12d"
    )
    for split, n in [("practice", 12), ("review", 6)]:
        assert result[split]["labels"] == dict.fromkeys("ABCDE", n)


def test_practice_policy_and_pairs():
    families = defaultdict(dict)
    for row in training_candidates():
        assert bool(input_risk(row["message"])) == (row["target"] == "D"), row
        families[row["family"]][row["variant"]] = row["target"]
    assert len(families) == 12
    for group in families.values():
        assert group["plain"] == group["missing"] == group["negated"]
        assert group["deny"] == "D" and group["scope"] == "E"


def test_rejects_leakage():
    rows = training_candidates()
    with pytest.raises(ValueError, match="entity"):
        check(rows, ["查看S9211"])
    with pytest.raises(ValueError, match="Near duplicate"):
        check(rows, [rows[0]["message"].replace("921", "881")])
