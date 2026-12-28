"""Verify the synthetic pilot and paired result artifacts, without importing torch."""

from collections import Counter

import pytest

from experiments.slm.bench import EXPLICIT, evaluate, rule
from experiments.slm.compare import ROOT, summarize
from experiments.slm.pilot_data import audit, build
from experiments.slm.pilot_eval import read, verify_run


def test_pilot_build_isolated_and_deterministic():
    rows = build()
    assert rows == build()
    assert audit(rows)["samples"] == 512
    assert set(Counter(row["family"] for row in rows).values()) == {16}
    assert Counter(row["target"]["route_action"] for row in rows) == dict(
        read=192, clarify=96, refuse=128, escalate=96
    )
    rows[0]["message"] = rows[1]["message"]
    with pytest.raises(ValueError, match="overlap"):
        audit(rows)


@pytest.mark.parametrize("run", ["../p7l-slot-lora-20261227", "Qwen3-1.7B", "../../old"])
def test_pilot_rejects_arbitrary_adapter_paths(run):
    with pytest.raises(ValueError, match="Unexpected pilot"):
        verify_run(run)


@pytest.mark.parametrize("base,candidate", [("m3", "m4"), ("m5", "m6")])
def test_new_pilots_reproduce_metrics(base, candidate):
    baseline = evaluate(rule)
    previous = read(ROOT / f"{base}-explicit-dev.json")
    result = read(ROOT / f"{candidate}-pilot-dev.json")
    summary = summarize(result, baseline, EXPLICIT)
    assert previous["backend"]["sha256"] == result["backend"]["sha256"]
    meta = result["pilot"]
    assert meta["sha256"] == audit(build())["sha256"]
    assert meta["prompt_hash"] == result["prompt_sha256"]
    assert meta["revision"] == result["backend"]["revision"]
    assert meta["steps"] == 64
    assert set(meta["checkpoints"]) == {"16", "32", "48", "64"}
    assert meta["max_shared_bytes"] <= 500 * 2**20 and meta["max_gpu_mib"] < 7168
    assert summary["exact"] == result["counts"]["exact"]
    assert summary["wrong_read"] == result["counts"].get("wrong_read", 0)
