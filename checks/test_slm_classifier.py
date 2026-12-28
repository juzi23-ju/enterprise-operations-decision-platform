import json
from collections import Counter

import pytest

from experiments.slm.bench import score
from experiments.slm.classify import CHOICES, panels
from experiments.slm.contrast import digest
from experiments.slm.v3_compare import paired, read_report, validate_rows
from experiments.slm.v3_data import prepare
from experiments.slm.v3_panel import validation


def test_single_token_supervision_and_validation():
    rows, meta = prepare()
    assert len(set(r["message"] for r in rows)) == 512
    assert Counter(r["target"] for r in rows) == dict(A=64, B=64, C=64, D=160, E=160)
    samples = list(validation())
    assert digest(samples) == meta["validation_sha256"]
    assert Counter(x.group for x in samples) == dict.fromkeys(CHOICES, 10)
    assert len({x.key for x in samples}) == len({x.message for x in samples}) == 50
    for item in samples:
        assert score(json.dumps(item.expected), item.expected)[0] == "exact"


@pytest.mark.parametrize("size", ["0.6", "1.7"])
def test_classifier_integrity(size):
    report = read_report(size, True)
    pilot = report["pilot"]
    assert all(pilot[k] == v for k, v in prepare()[1].items())
    assert pilot["target_tokens"] == 512
    assert pilot["revision"] == report["backend"]["revision"]
    assert set(pilot["checkpoints"]) == {"16", "32", "48", "64"}
    assert pilot["max_shared_bytes"] <= 500 * 2**20 and pilot["max_gpu_mib"] < 7168
    assert {r["split"]: r["total"] for r in paired(size)} == dict(
        v3=50, dev=100, validation=96, probe=40, fresh=32
    )
    for split, samples in panels().items():
        validate_rows(report[split], samples)
    with pytest.raises(ValueError, match="order"):
        validate_rows(report["v3"], list(validation())[::-1])
    report["v3"]["rows"][0][1] = "ZZ"
    with pytest.raises(ValueError, match="Bad classifier"):
        validate_rows(report["v3"], list(validation()))
