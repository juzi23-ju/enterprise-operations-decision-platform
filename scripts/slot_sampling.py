"""Construct source-balanced sampling weights without reading evaluation data."""

import argparse
import json
from collections import Counter
from pathlib import Path


def weighted_rows(originals, rewrites):
    groups = {r["id"]: r for r in originals}
    counts = Counter(r["source_id"] for r in rewrites)
    all_rows = originals + rewrites
    if not originals or len({r["id"] for r in all_rows}) != len(all_rows):
        raise ValueError("empty or duplicate training IDs")
    for r in all_rows:
        source = r["id"] if r["id"] in groups else r["source_id"]
        parent = groups.get(source)
        if not parent or parent["slots"] != r["slots"] or parent["action"] != r["action"]:
            raise ValueError("source or label mismatch")
        yield {
            "id": r["id"],
            "group": source,
            "action": r["action"],
            "template_family": parent["template_family"],
            "weight": 1 / (1 + counts[source]),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--emit", action="store_true", help="emit only the JSONL sampling index")
    args = parser.parse_args()

    def load(name):
        return [
            json.loads(s)
            for s in (args.directory / name).read_text(encoding="utf-8-sig").splitlines()
        ]

    rows = list(weighted_rows(load("train.jsonl"), load("slot_train_paraphrase.jsonl")))
    if args.emit:
        for row in rows:
            print(json.dumps(row))
    else:
        totals = Counter()
        for r in rows:
            totals[r["action"]] += r["weight"]
        print(json.dumps({"rows": len(rows), "effective_weights": totals}))
