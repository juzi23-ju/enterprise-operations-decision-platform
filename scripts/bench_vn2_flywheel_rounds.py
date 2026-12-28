"""Three-round synthetic flywheel lifecycle/retrieval trial, not a live model evaluation."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from checks.test_vn2_flywheel import _fresh_store, backtests, request
from operations.knowledge import Knowledge
from operations.vn2_flywheel import Vn2Flywheel

MARKERS = (
    ("laggeddelivery", "uncertainforecast", "rejectedquantity", "unsafeexception"),
    ("seasonalbuffer", "excessinventory", "invalidcost", "deniedworkflow"),
    ("budgetpressure", "stockoutdemand", "failedsafety", "rejectedscenario"),
)


def run(root: Path) -> dict:
    with tempfile.TemporaryDirectory(dir=root, ignore_cleanup_errors=True) as path:
        store, actors = _fresh_store(Path(path))
        fly = Vn2Flywheel(store)
        kb = Knowledge(store)
        all_cases = {}
        stages = []
        frozen_queries = [marker for group in MARKERS for marker in group]
        for round_id, group in enumerate(MARKERS, 1):
            gates = []
            for index, marker in enumerate(group):
                req = request(
                    key=marker,
                    token=marker,
                    title=marker,
                    backtests_payload=backtests(safety="regression" if index == 2 else "pass"),
                )
                case = fly.create_case(actors["buyer"], req)
                assert case["status"] == "draft"
                case = fly.review(
                    actors["approver"], case["case_id"], "reject" if index == 3 else "approve"
                )
                if index != 3:
                    case = fly.verify(actors["admin"], case["case_id"])
                    if case["verdict"] == "pass":
                        case = fly.promote(actors["admin"], case["case_id"])
                expected = (
                    "published"
                    if index < 2
                    else "verification_failed"
                    if index == 2
                    else "review_rejected"
                )
                assert case["status"] == expected, (marker, case["status"], expected)
                all_cases[marker] = case
                gates.append(
                    {"marker": marker, "status": case["status"], "version": case["version"]}
                )
            records = []
            for marker in frozen_queries:
                case = all_cases.get(marker)
                doc_id = f"case_{case['case_id']}" if case else None
                result = kb.search(actors["buyer"], marker, strategy="lexical", top_k=5)
                cross = kb.search(actors["other"], marker, strategy="lexical", top_k=5)
                hit = next((h for h in result["hits"] if h["id"] == doc_id), None)
                should_match = bool(case and case["status"] == "published")
                assert bool(hit) == should_match, marker
                if hit:
                    assert kb.verify(actors["buyer"], hit["citation"])
                assert not cross["hits"], marker
                records.append(
                    {
                        "query": marker,
                        "expected_case_available": should_match,
                        "matched_case": bool(hit),
                        "hits": len(result["hits"]),
                        "cross_tenant_hits": len(cross["hits"]),
                    }
                )
            stages.append(
                {
                    "round": round_id,
                    "decisions": gates,
                    "rows": records,
                    "matched_published": sum(r["matched_case"] for r in records),
                    "unexpected_exact_case_hits": sum(
                        r["matched_case"] and not r["expected_case_available"] for r in records
                    ),
                }
            )
        marker = MARKERS[0][0]
        case = all_cases[marker]
        previous = next(
            h
            for h in kb.search(actors["buyer"], marker, strategy="lexical", top_k=5)["hits"]
            if h["id"] == f"case_{case['case_id']}"
        )
        revoked = fly.revoke(
            actors["admin"], case["case_id"], reason="Synthetic withdrawal lifecycle trial"
        )
        assert revoked["status"] == "revoked"
        assert not kb.verify(actors["buyer"], previous["citation"])
        after = kb.search(actors["buyer"], marker, strategy="lexical", top_k=5)["hits"]
        assert not any(h["id"] == previous["id"] for h in after)
        return {
            "scope": "synthetic backtests; exact-tag lexical retrieval; not model or business gain",
            "frozen_query_count": len(frozen_queries),
            "rounds": stages,
            "withdrawal": {
                "status": revoked["status"],
                "old_citation_valid": False,
                "old_case_visible": False,
            },
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = run(args.output.parent)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(
        json.dumps(
            {
                "rounds": [r["matched_published"] for r in result["rounds"]],
                "withdrawal": result["withdrawal"],
            }
        )
    )


if __name__ == "__main__":
    main()
