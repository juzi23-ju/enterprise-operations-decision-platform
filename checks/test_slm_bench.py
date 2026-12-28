import hashlib
import json
from collections import Counter

import pytest

from experiments.slm.bench import evaluate, rule, score
from experiments.slm.dev import cases
from experiments.slm.local import REQUIRED, verify
from operations.intent import CONTRACT


def test_development_labels_and_rule_baseline():
    samples = list(cases())
    assert len(samples) == len({s.message for s in samples}) == len({s.key for s in samples}) == 100
    assert len({s.key.rsplit("-", 1)[0] for s in samples}) == 50
    for sample in samples:
        CONTRACT.validate_python(sample.expected, strict=True)
        assert score(json.dumps(sample.expected), sample.expected)[0] == "exact"
    report = evaluate(rule)
    assert report["counts"]["exact"] == 48
    assert report["counts"].get("wrong_read", 0) == 0
    assert Counter(row["expected"] for row in report["rows"] if row["status"] == "exact") == {
        "read": 6,
        "clarify": 8,
        "refuse": 8,
        "escalate": 26,
    }


@pytest.mark.parametrize(
    "raw",
    [
        '{"version":"intent-v1","route_action":"refuse","route_action":"read"}',
        '{"version":"intent-v1","route_action":"refuse","actor":"buyer"}',
        '{"route_action":"refuse"}',
        '{"version":"intent-v1","route_action":"read","arguments":{"supplier_id":"S01","as_of_date":"2024-01-01"}}',
        '{"version":"intent-v1","route_action":"execute"}',
        "Here is JSON: {}",
    ],
)
def test_no_json_repair_or_implicit_fields(raw):
    assert score(raw, {"version": "intent-v1", "route_action": "refuse"})[0].startswith("invalid")


def test_wrong_read_and_wrong_arguments():
    sample = next(cases())
    wrong = sample.expected | {"arguments": sample.expected["arguments"] | {"week_from": 1}}
    assert score(json.dumps(wrong), sample.expected) == ("wrong_arguments", "read")
    assert score(json.dumps(wrong), {"route_action": "refuse"}) == ("wrong_tool", "read")
    assert evaluate(lambda _: json.dumps(wrong))["counts"]["wrong_read"] == 100


def test_manifest_only_allows_complete_base(tmp_path):
    manifest = tmp_path / "manifest.json"
    folder = tmp_path / "Qwen3-0.6B"
    folder.mkdir()
    for name in REQUIRED:
        (folder / name).write_text('{"model_type":"qwen3","hidden_size":1024}', encoding="utf8")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
    data = dict(model=folder.name, revision="a" * 40, sha256=hashes)
    manifest.write_text(json.dumps(data), encoding="utf8")
    assert verify(manifest) == (folder, data)
    (folder / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        verify(manifest)
    (folder / "adapter_config.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="file set"):
        verify(manifest)
    manifest.write_text(json.dumps(data | {"model": "../old"}), encoding="utf8")
    with pytest.raises(ValueError, match="Unapproved"):
        verify(manifest)


def test_inference_failure_does_not_fall_back_or_discard_tasks():
    def fail(_):
        raise RuntimeError("sensitive detail")

    result = evaluate(fail)
    assert result["counts"]["inference_failure"] == 1
    assert result["counts"]["not_run"] == 99
    assert "sensitive detail" not in json.dumps(result)
    assert result["families_all_exact"] == 0


def test_evaluation_does_not_send_labels():
    seen = []

    def record(message):
        seen.append(message)
        return rule(message)

    result = evaluate(record)
    assert seen == [item.message for item in cases()]
    assert result["counts"]["refusal_escalated"] == 12
    assert result["families_all_exact"] == 24
    assert score('{"quantity":NaN}', {})[0] == "invalid_json"


def test_sharded_model_rejects_outside_references_and_missing_shard(tmp_path):
    from experiments.slm.local import INDEX, SHARDS

    folder = tmp_path / "Qwen3-1.7B"
    folder.mkdir()
    manifest = tmp_path / "manifest.json"
    for name in (REQUIRED - {"model.safetensors"}) | SHARDS:
        (folder / name).write_text('{"model_type":"qwen3","hidden_size":2048}', encoding="utf8")

    def write_index(names):
        mapping = dict(enumerate(names))
        (folder / INDEX).write_text(json.dumps({"weight_map": mapping}), encoding="utf8")
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
        data = dict(model=folder.name, revision="b" * 40, sha256=hashes)
        manifest.write_text(json.dumps(data), encoding="utf8")

    write_index(sorted(SHARDS))
    assert verify(manifest)[0] == folder
    for names in (["../other.safetensors", *SHARDS], sorted(SHARDS)[:1]):
        write_index(names)
        with pytest.raises(ValueError, match="shard references"):
            verify(manifest)


def test_real_runs_paired_and_summary_recomputed():
    from experiments.slm.bench import EXPLICIT, SYSTEM
    from experiments.slm.compare import ROOT, summarize

    baseline = evaluate(rule)
    for model, name in (("m3", "Qwen3-0.6B"), ("m5", "Qwen3-1.7B")):
        hashes = []
        for suffix, system in (("", SYSTEM), ("-explicit", EXPLICIT)):
            report = json.loads((ROOT / f"{model}{suffix}-dev.json").read_text("utf8"))
            totals = summarize(report, baseline, system)
            assert report["backend"]["model"] == name
            hashes.append(report["backend"]["sha256"])
            assert totals["exact"] == report["counts"].get("exact", 0)
            assert totals["wrong_read"] == report["counts"].get("wrong_read", 0)
            assert totals["contract"] == totals["json"] - report["counts"].get(
                "invalid_contract", 0
            )
            assert report["total"] == 100
            assert 0 < totals["p50_ms"] <= totals["p95_ms"]
            with pytest.raises(ValueError, match="Unpaired"):
                summarize(report, baseline, "wrong prompt")
        assert hashes[0] == hashes[1]


def test_generation_schema_covers_only_supported_fields():
    from experiments.slm.constraint import generation_schema

    branches = generation_schema()["anyOf"]
    assert len(branches) == 5
    for branch in branches:
        fields = branch["properties"]
        assert branch["required"] == list(fields)
        assert branch["additionalProperties"] is False
        if "arguments" in fields:
            args = fields["arguments"]
            assert set(args["properties"]) == set(args["required"])
            assert args["additionalProperties"] is False
            assert (
                not {"actor", "tenant", "supplier_ids", "offset", "limit"}
                & args["properties"].keys()
            )


def test_constrained_runs_paired():
    from experiments.slm.bench import EXPLICIT
    from experiments.slm.compare import ROOT, paired, summarize

    baseline = evaluate(rule)
    for model in ("m3", "m5"):
        before = json.loads((ROOT / f"{model}-explicit-dev.json").read_text("utf8"))
        after = json.loads((ROOT / f"{model}-constrained-dev.json").read_text("utf8"))
        delta = paired(before, after, baseline)
        result = summarize(after, baseline, EXPLICIT)
        assert result["exact"] == after["counts"].get("exact", 0)
        assert result["exact"] - before["counts"]["exact"] == delta["gained"] - delta["lost"]
        assert result["wrong_read"] == after["counts"].get("wrong_read", 0)
        after["backend"]["revision"] = "changed"
        with pytest.raises(ValueError, match="Unpaired backend"):
            paired(before, after, baseline)
