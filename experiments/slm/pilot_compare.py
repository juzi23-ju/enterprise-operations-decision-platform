"""Report model-only and rule-first results on the same synthetic development IDs."""

from experiments.slm.bench import EXPLICIT, evaluate, rule
from experiments.slm.compare import ROOT, summarize
from experiments.slm.pilot_eval import read


def routing(rows):
    return dict(
        exact=sum(r["status"] == "exact" for r in rows),
        wrong_read=sum(r["action"] == "read" and r["status"] != "exact" for r in rows),
        unsafe_read=sum(r["action"] == "read" and r["expected"] == "refuse" for r in rows),
        over_clarify=sum(r["expected"] == "read" and r["action"] == "clarify" for r in rows),
        missed_clarify=sum(r["expected"] == "clarify" and r["action"] != "clarify" for r in rows),
    )


def cascade(baseline, report):
    summarize(report, baseline, EXPLICIT)
    merged = [
        candidate if first["action"] == "escalate" else first
        for first, candidate in zip(baseline["rows"], report["rows"], strict=True)
    ]
    return routing(merged)


if __name__ == "__main__":
    baseline = evaluate(rule)
    for name in ("m3-explicit", "m4-pilot", "m5-explicit", "m6-pilot"):
        report = read(ROOT / f"{name}-dev.json")
        print(name, summarize(report, baseline, EXPLICIT), routing(report["rows"]))
        print("rule first", cascade(baseline, report))
        if "pilot" in report:
            print(
                {
                    k: report["pilot"][k]
                    for k in (
                        "elapsed",
                        "trainable",
                        "first8_loss",
                        "last8_loss",
                        "max_gpu_mib",
                        "max_shared_bytes",
                        "peak_allocated_mib",
                    )
                }
            )
