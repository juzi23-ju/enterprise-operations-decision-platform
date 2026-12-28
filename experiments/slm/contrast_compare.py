"""Paired comparisons of v2, v1 and offline rule routing, with separate validation."""

from experiments.slm.bench import EXPLICIT, evaluate, rule
from experiments.slm.compare import ROOT, summarize
from experiments.slm.contrast import panel, prepare
from experiments.slm.pilot_compare import cascade, routing
from experiments.slm.pilot_eval import read


def compare():
    _, data = prepare()
    for split in ("dev", "validation"):
        baseline = evaluate(rule, panel=panel(True) if split == "validation" else None)
        print(split, "M0", routing(baseline["rows"]))
        for model in ("m4", "m6"):
            report = read(ROOT / f"{model}-contrast-{split}.json")
            if any(report["pilot"].get(k) != v for k, v in data.items()):
                raise ValueError("Unexpected training set")
            if split == "validation":
                if report["dataset_sha256"] != data["validation_sha256"]:
                    raise ValueError("Unexpected validation panel")
            else:
                prior = read(ROOT / f"{model}-pilot-dev.json")
                summarize(prior, baseline, EXPLICIT)
                for field in (
                    "model",
                    "sha256",
                    "precision",
                    "max_new_tokens",
                    "torch",
                    "transformers",
                ):
                    if prior["backend"][field] != report["backend"][field]:
                        raise ValueError("Backends do not match")
                print(model, "pilot", routing(prior["rows"]), cascade(baseline, prior))
            totals = summarize(report, baseline, EXPLICIT)
            print(model, totals, routing(report["rows"]), cascade(baseline, report))


if __name__ == "__main__":
    compare()
