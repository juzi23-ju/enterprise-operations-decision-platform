"""Check contrast groups, split isolation and recorded candidates without model access."""

from collections import Counter, defaultdict

import pytest

from experiments.slm.bench import EXPLICIT, evaluate, rule, score
from experiments.slm.compare import ROOT, summarize
from experiments.slm.contrast import digest, entities, panel, prepare
from experiments.slm.dev import cases
from experiments.slm.pilot_data import normalize
from experiments.slm.pilot_eval import read


@pytest.mark.parametrize(("validation", "size"), [(True, 96), (False, 512)])
def test_complete_contrasts(validation, size):
    samples = panel(validation)
    assert len({s.message for s in samples}) == len(samples) == size
    groups = defaultdict(list)
    for case in samples:
        groups[case.key.rsplit("-", 1)[0]].append(case.expected["route_action"])
    assert all(sorted(g) == ["clarify", "escalate", "read", "refuse"] for g in groups.values())
    for sample in samples:
        import json

        assert score(json.dumps(sample.expected), sample.expected)[0] == "exact"


def test_isolation_and_seed():
    rows, metadata = prepare()
    assert metadata["samples"] == 512
    assert metadata["validation_sha256"] == digest(panel(True))
    assert metadata["max_similarity"] < 0.85
    assert rows == prepare()[0]
    splits = [{s.message for s in p} for p in (panel(), panel(True), cases())]
    for i, left in enumerate(splits):
        for right in splits[i + 1 :]:
            assert not entities(left) & entities(right)
            assert not set(map(normalize, left)) & set(map(normalize, right))
    assert Counter(r["target"]["route_action"] for r in rows) == dict(
        read=128, refuse=128, escalate=128, clarify=128
    )


@pytest.mark.parametrize("model", ["m4", "m6"])
def test_paired_v2_artifacts(model):
    _, metadata = prepare()
    dev = read(ROOT / f"{model}-contrast-dev.json")
    val = read(ROOT / f"{model}-contrast-validation.json")
    assert dev["pilot"] == val["pilot"]
    assert dev["backend"]["sha256"] == val["backend"]["sha256"]
    assert all(dev["pilot"][key] == v for key, v in metadata.items())
    assert set(dev["pilot"]["checkpoints"]) == {"16", "32", "48", "64"}
    assert dev["pilot"]["max_shared_bytes"] <= 500 * 2**20
    for panel_data, report in ((None, dev), (panel(True), val)):
        baseline = evaluate(rule, panel=panel_data)
        totals = summarize(report, baseline, EXPLICIT)
        assert totals["exact"] == report["counts"].get("exact", 0)
        assert totals["wrong_read"] == report["counts"].get("wrong_read", 0)
