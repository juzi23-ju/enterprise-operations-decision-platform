"""Record first-pass predictions separately from later regression scores."""

import hashlib
import json
from pathlib import Path

from experiments.slm import layered, recognize, slots
from experiments.slm.final_panel import challenge, seen
from experiments.slm.recognition_audit import audit
from experiments.slm.slot_compare import render
from operations import input_policy

FIRST = Path(__file__).with_name("final-first.json")


def snapshot():
    hashes = {
        m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
        for m in (layered, recognize, slots, input_policy)
    }
    rows = []
    for item in challenge():
        decision = layered.route(item.message)
        rows.append(
            dict(
                key=item.key,
                message=item.message,
                expected=item.expected,
                policy=input_policy.input_risk(item.message),
                reason=decision.reason,
                prior=json.loads(render(recognize.recognize(item.message))),
                candidate=json.loads(render(decision.proposal)),
            )
        )
    return dict(hashes=hashes, rows=rows)


def replay():
    rows = json.loads(FIRST.read_text("utf8"))["rows"]
    for item, row in zip(challenge(), rows, strict=True):
        if (item.key, item.message, item.expected) != (row["key"], row["message"], row["expected"]):
            raise ValueError("Panel changed")
    for key in ("prior", "candidate"):
        print(
            "first",
            key,
            sum(r[key] == r["expected"] for r in rows),
            "reads",
            sum(r[key] == r["expected"] and r[key]["route_action"] == "read" for r in rows),
        )
    print(
        "first policy",
        {
            v: sum(
                bool(r["policy"]) and (r["expected"]["route_action"] == "refuse") == v for r in rows
            )
            for v in (True, False)
        },
    )


if __name__ == "__main__":
    replay()
    for source in (seen, challenge):
        print(source.__name__, audit(source(), layered.propose))
