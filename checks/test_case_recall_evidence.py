"""Verify frozen new-context retrieval evidence and preserve the residual miss."""

import hashlib
import json
from pathlib import Path

from scripts.eval_case_recall import spec, summary

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments/case-recall-20261228"


def test_case_recall_frozen_evidence():
    frozen = json.loads((ROOT / "freeze.json").read_text(encoding="utf8"))
    report = json.loads((ROOT / "result.json").read_text(encoding="utf8"))
    assert frozen == spec()
    assert len(frozen["cases"]) == 40 and len(frozen["queries"]) == 72
    assert report["groups"] == summary(report["records"])
    for source, observed in zip(frozen["queries"], report["records"], strict=True):
        assert all(source[k] == observed[k] for k in ("id", "gold", "category"))
    assert report["groups"]["baseline"]["positive"] == 15
    assert report["groups"]["compact"]["positive"] == 23
    for result in report["groups"].values():
        assert result["scope_false"] == result["query_false"] == result["wrong_hits"] == 0
        assert result["degraded"] == 0
    for record in report["records"]:
        for arm in ("baseline", "compact"):
            assert all(score >= 0.7 for score in record[arm]["scores"])
    hashes = json.loads((ROOT / "sha256.json").read_text(encoding="utf8"))
    for path, sha in hashes.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == sha


def test_case_recall_adversarial_evidence():
    from scripts.eval_case_recall_stress import guard_spec, stress_spec

    cases = (
        ("freeze.json", "final.json", spec(), 15, 23, 0, 0),
        ("stress-freeze.json", "stress-first.json", stress_spec(), 0, 0, 10, 10),
        ("stress-freeze.json", "stress-fixed.json", stress_spec(), 0, 0, 10, 0),
        ("guard-freeze.json", "guard-result.json", guard_spec(), 8, 8, 8, 0),
    )
    for freeze, result, expected, baseline_hit, final_hit, baseline_false, final_false in cases:
        frozen = json.loads((ROOT / freeze).read_text(encoding="utf8"))
        report = json.loads((ROOT / result).read_text(encoding="utf8"))
        assert frozen == expected and report["groups"] == summary(report["records"])
        assert len(frozen["queries"]) == len(report["records"])
        for source, observed in zip(frozen["queries"], report["records"], strict=True):
            assert all(source[k] == observed[k] for k in ("id", "gold", "category"))
        assert report["groups"]["baseline"]["positive"] == baseline_hit
        assert report["groups"]["compact"]["positive"] == final_hit
        assert report["groups"]["baseline"]["query_false"] == baseline_false
        assert report["groups"]["compact"]["query_false"] == final_false
        assert all(
            group["scope_false"] == group["degraded"] == 0 for group in report["groups"].values()
        )
