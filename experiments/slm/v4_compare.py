"""Recompute paired scores from local reports without loading model weights."""

import json
from pathlib import Path

from experiments.slm.classify import fingerprint
from experiments.slm.v3_compare import metrics, read_report, validate_rows
from experiments.slm.v3_panel import validation
from experiments.slm.v4_eval import score_review
from experiments.slm.v4_pairs import audit, groups
from experiments.slm.v4_review import REVIEW


def compare(size):
    samples = list(validation())
    old = read_report(size, True)
    labels = validate_rows(old["v3"], samples)
    print(size, "previous", metrics(samples, labels))
    review = list(groups(REVIEW, "review"))
    manifest = audit()["review"]
    for phase in ("base", "trained"):
        path = Path(__file__).with_name(f"v4-{size}-{phase}.json")
        data = json.loads(path.read_text("utf8"))
        for key in ("model", "revision", "sha256", "torch", "transformers", "precision", "choices"):
            if old["backend"][key] != data["backend"][key]:
                raise ValueError(f"Backend changed: {key}")
        if (
            data["review_manifest"] != manifest
            or manifest["prompt_sha256"] != old["prompt"]
            or bool(data["pilot"]) != (phase == "trained")
            or data["v3_questions"] != fingerprint(samples)
        ):
            raise ValueError("Protocol changed")
        rows = data["review"]["rows"]
        if [r[0] for r in rows] != [r["family"] + "-" + r["variant"] for r in review]:
            raise ValueError("Review order changed")
        summary = score_review(review, [r[1] for r in rows])
        choices = validate_rows(dict(sha256=data["v3_questions"], rows=data["v3"]["rows"]), samples)
        if (
            summary != data["review"]["metrics"]
            or metrics(samples, choices) != data["v3"]["metrics"]
        ):
            raise ValueError("Metrics changed")
        print(size, phase, metrics(samples, choices), summary)
        print(
            "review errors",
            [
                (r["variant"], r["target"], p[1])
                for r, p in zip(review, rows, strict=True)
                if r["target"] != p[1]
            ],
        )


if __name__ == "__main__":
    for name in ("0.6", "1.7"):
        compare(name)
