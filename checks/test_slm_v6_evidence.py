"""Validate V6 archived results against frozen cohort, hashes and metric recomputation."""

import hashlib
import json
from pathlib import Path

from experiments.slm.v6_control import panel
from experiments.slm.v6_slot_data import prepare
from experiments.slm.v6_slot_pointer import metrics

ROOT = Path(__file__).resolve().parents[1] / "docs/experiments/slm-v6-slots-20261228"


def test_primary_and_control_hashed_results():
    _, fresh, m = prepare()
    for name, base_exact, trained_exact, control_base, control_trained in (
        ("Qwen3-0.6B", 48, 167, 17, 54),
        ("Qwen3-1.7B", 75, 157, 24, 55),
    ):
        for cohort, expected_before, expected_after, samples in (
            ("primary", base_exact, trained_exact, fresh),
            ("control", control_base, control_trained, panel()),
        ):
            folder = ROOT / cohort / name
            summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
            if cohort == "primary":
                assert summary["metadata"]["fresh_sha256"] == m["fresh_sha256"]
                assert summary["metadata"]["training_input_tokens"] == 109427
                assert summary["metadata"]["target_tokens"] == 800
                assert summary["promotion"] == "not_promoted_offline_only"
                steps = [json.loads(x) for x in (folder / "steps.jsonl").read_text().splitlines()]
                assert [r["step"] for r in steps] == list(range(1, 101))
            for arm, expected_count in (("base", expected_before), ("trained", expected_after)):
                raw = (folder / f"{arm}.json").read_bytes()
                assert hashlib.sha256(raw).hexdigest() == summary[f"{arm}_sha256"]
                data = json.loads(raw)
                assert [r["id"] for r in data["rows"]] == [r["id"] for r in samples]
                assert metrics(data["rows"]) == data["metrics"] == summary[arm]
                assert data["metrics"]["model"]["exact"] == expected_count
                assert data["metrics"]["authority_upgrades"] == 0
                if cohort == "control":
                    assert (
                        data["metrics"]["rule"]["exact"]
                        == data["metrics"]["preview"]["exact"]
                        == 64
                    )
