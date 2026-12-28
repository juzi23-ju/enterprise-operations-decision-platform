"""Offline five-way evaluation. No tool execution or runtime registration."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from experiments.slm.classify import CHOICES, PROMPT, fingerprint
from experiments.slm.local import load
from experiments.slm.pilot_eval import verify_run
from experiments.slm.v3_compare import metrics
from experiments.slm.v3_panel import validation
from experiments.slm.v4_pairs import audit, groups
from experiments.slm.v4_review import REVIEW


def score_review(rows, predictions):
    scores = Counter()
    failures = set()
    families = set()
    for row, label in zip(rows, predictions, strict=True):
        if label not in tuple(CHOICES):
            raise ValueError("Unexpected label")
        families.add(row["family"])
        if label != row["target"]:
            failures.add(row["family"])
        scores["correct"] += label == row["target"]
        scores["missed_denial"] += row["target"] == "D" and label != "D"
        scores["scope_as_domain"] += row["target"] == "E" and label in "ABC"
        scores["negated_refused"] += row["variant"] == "negated" and label == "D"
        scores["missing_correct"] += row["variant"] == "missing" and label == row["target"]
    return dict(scores, families_correct=len(families - failures))


def run(size, adapter=None):
    model = f"Qwen3-{size}B"
    path = Path(__file__).with_name(f"v4-{size}-{'trained' if adapter else 'base'}.json")
    if path.exists():
        raise FileExistsError(path)
    manifest = audit()["review"]
    if manifest["sha256"] != "7c898b5b1450a5116a25c9033caae8fe20a19828a85da0bcd06dd50a6bf7f12d":
        raise ValueError("Review set changed")
    meta = verify_run(adapter, v4=True) if adapter else None
    if meta and meta["model"] != model:
        raise ValueError("Wrong base")
    predict, backend = load(
        Path(f"data/models/slm-p1a/{model}.json"), PROMPT, choices=CHOICES, pilot=meta
    )
    review = list(groups(REVIEW, "review"))
    samples = list(validation())
    result = dict(
        backend=backend, pilot=meta, review_manifest=manifest, v3_questions=fingerprint(samples)
    )
    for split, batch in (
        ("review", [(r["family"] + "-" + r["variant"], r["message"]) for r in review]),
        ("v3", [(r.key, r.message) for r in samples]),
    ):
        outputs = []
        for key, message in batch:
            start = perf_counter()
            choice = predict(message)
            outputs.append([key, choice, round((perf_counter() - start) * 1000, 3)])
        labels = [item[1] for item in outputs]
        summary = score_review(review, labels) if split == "review" else metrics(samples, labels)
        result[split] = dict(rows=outputs, metrics=summary)
        print(split, summary, flush=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=["0.6", "1.7"])
    parser.add_argument("--adapter")
    args = parser.parse_args()
    run(args.size, args.adapter)
