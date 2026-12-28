"""Verify the frozen synthetic case-gate retrieval evidence, first pass and regression."""

import json
from pathlib import Path

from scripts.eval_case_applicability_gate import spec, summarize

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments/case-gate-20261228"


def test_case_gate_archives_and_negative_results():
    frozen = json.loads((ROOT / "freeze.json").read_text(encoding="utf8"))
    assert frozen == spec() and len(frozen["cases"]) == 24 and len(frozen["queries"]) == 36
    for filename, baseline_hits, gate_hits in (("first.json", 1, 7), ("deterministic.json", 0, 6)):
        report = json.loads((ROOT / filename).read_text(encoding="utf8"))
        assert [r["id"] for r in report["records"]] == [r["id"] for r in frozen["queries"]]
        assert len(report["records"]) == 36 and report["groups"] == summarize(report["records"])
        assert report["groups"]["mixed"]["positive_hit"] == baseline_hits
        assert report["groups"]["mixed"]["negative_false_evidence"] == 18
        assert report["groups"]["gated"]["positive_hit"] == gate_hits
        assert report["groups"]["gated"]["negative_false_evidence"] == 0
        assert report["groups"]["gated"]["irrelevant_case_hits"] == 0
        assert all(g["degraded"] == 0 for g in report["groups"].values())
