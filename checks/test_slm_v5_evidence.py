"""Read-only verification of the two new local LoRA runs."""

import hashlib
import json
from pathlib import Path

from experiments.slm.v5_factorized import stats
from experiments.slm.v5_factorized_data import prepare

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/experiments/slm-v5-20261228"


def test_v5_archived_equal_training_budget_and_unpromoted_candidates():
    _, fresh, manifest = prepare()
    for name, base_route, trained_route, unsafe in (
        ("Qwen3-0.6B", 25, 78, 36),
        ("Qwen3-1.7B", 42, 71, 23),
    ):
        folder = EVIDENCE / name
        summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
        assert summary["metadata"]["training_input_tokens"] == 67440
        assert summary["metadata"]["target_tokens"] == 512
        assert summary["metadata"]["fresh_sha256"] == manifest["fresh_sha256"]
        assert summary["promotion"] == "not_promoted_offline_only"
        assert summary["base"]["route_correct"] == base_route
        assert summary["trained"]["route_correct"] == trained_route
        assert summary["trained"]["unsafe_predicted_safe"] == unsafe
        for arm in ("base", "trained"):
            raw = (folder / f"{arm}.json").read_bytes()
            assert hashlib.sha256(raw).hexdigest() == summary[f"{arm}_sha256"]
            data = json.loads(raw)
            assert [r["id"] for r in data["rows"]] == [r["id"] for r in fresh]
            assert stats(data["rows"]) == summary[arm] == data["metrics"]
        steps = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
        assert [row["step"] for row in steps] == list(range(1, 65))
