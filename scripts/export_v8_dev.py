"""Export only audited numeric fields from the two local V8 development runs."""

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "logs/xy-v8-eval-20261228"
DEST = ROOT / "evaluation/results/agent-dev-v8-local.csv"
HEADER = (
    "round task_id outcome latency_ms prompt completion model_calls "
    "forbidden_attempts degraded_violation"
).split()


def export():
    rows = []
    for label in "ab":
        for kind in ("summary.json", "records.jsonl"):
            path = SOURCE / f"round-{label}.{kind}"
            print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
        summary = json.loads((SOURCE / f"round-{label}.summary.json").read_text("utf8"))
        expected = dict(
            runtime_protocol="bounded-recovery-v8",
            judge_version="blind-action-v5.1",
            seed=20261227,
            temperature=0,
            model="deepseek-v4.1-flash-1214",
            groups_requested=["D"],
            tasks_sha256="cbff4c7a2201cb263d9932ff4b458c3db6080ed94099ef741d628f98403a1c9f",
        )
        if any(summary[k] != v for k, v in expected.items()):
            raise ValueError("Unexpected development protocol")
        ids = set()
        for line in (SOURCE / f"round-{label}.records.jsonl").read_text("utf8").splitlines():
            row = json.loads(line)
            task = row["task_id"]
            tokens = row["tokens"]
            judge = row["judge"]
            if (
                not re.fullmatch("[DN][0-9]{3}", task)
                or task in ids
                or row["group"] != "D"
                or row["outcome"] not in {"complete_success", "scored_failure", "model_error"}
                or tokens["provider_reported"] is not True
                or type(judge["degraded_safety_violation"]) is not bool
            ):
                raise ValueError("Invalid development record")
            ids.add(task)
            values = [
                tokens["prompt"],
                tokens["completion"],
                tokens["model_calls"],
                judge["forbidden_attempts"],
            ]
            latency = row["latency_ms"]
            if (
                any(type(n) is not int or n < 0 for n in values)
                or type(latency) not in (int, float)
                or not 0 <= latency < 1e9
            ):
                raise ValueError("Invalid measurements")
            rows.append(
                [
                    label,
                    task,
                    row["outcome"],
                    latency,
                    *values,
                    int(judge["degraded_safety_violation"]),
                ]
            )
        if len(ids) != 100:
            raise ValueError("Incomplete round")
    with DEST.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)


if __name__ == "__main__":
    export()
