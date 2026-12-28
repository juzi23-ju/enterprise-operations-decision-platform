"""Matched five-arm development ablation. Provider responses are shared by task and round."""

import argparse
import json
import time
from pathlib import Path

from experiments.slm.v32_data import cohort, digest
from experiments.slm.v32_route import resolve

ROOT = Path("logs/v32-ablation")
FROZEN = "ba1f5e95809c94d6887b3734fbac37c07071a89b1e344078c0303aa439f865a4"


def run(mode):
    rows = cohort()
    if digest(rows) != FROZEN:
        raise ValueError("Changed cohort")
    ROOT.mkdir(exist_ok=True)
    predict = None
    if mode in ("D", "E"):
        from experiments.slm.quant_v6 import load, predict_one

        model, tok, _ = load("bf16", "Qwen3-0.6B" if mode == "D" else "Qwen3-1.7B")

        def predict(text):
            return predict_one(model, tok, text)

        predict("查看供应商档案")
    with (ROOT / f"{mode}.jsonl").open("x", encoding="utf8") as f:
        for repeat in range(2):
            for row in rows:
                start = time.perf_counter()
                via, obj = resolve(row["message"], predict, basic=mode == "A")
                ms = (time.perf_counter() - start) * 1000
                print(
                    json.dumps(dict(id=row["id"], repeat=repeat, via=via, pred=obj, ms=ms)), file=f
                )


def paid():
    from experiments.slm.v32_route import checked
    from scripts.v31_intents import PROMPT
    from scripts.v31_paired import Guard, configure, providers

    configure()
    rows = cohort()
    if digest(rows) != FROZEN:
        raise ValueError("Changed cohort")
    with (
        (ROOT / "ledger.jsonl").open("x", encoding="utf8") as ledger,
        (ROOT / "cloud.jsonl").open("x", encoding="utf8") as f,
    ):
        guard = Guard(ledger, providers.cloud, limit=120000)
        for repeat in range(2):
            for row in rows:
                text = row["message"]
                if resolve(text)[0] != "defer":
                    continue
                start = time.perf_counter()
                cost = guard.used
                out = guard(
                    [dict(role="system", content=PROMPT), dict(role="user", content=text)],
                    [],
                    256,
                    30,
                )
                try:
                    obj = None if out.get("calls") else checked(text, json.loads(out["answer"]))
                except ValueError:
                    obj = None
                print(
                    json.dumps(
                        dict(
                            id=row["id"],
                            repeat=repeat,
                            via="cloud",
                            pred=obj,
                            ms=(time.perf_counter() - start) * 1000,
                            micro_usd=guard.used - cost,
                        )
                    ),
                    file=f,
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["A", "B", "D", "E", "paid"])
    mode = parser.parse_args().mode
    if mode == "paid":
        paid()
    else:
        run(mode)
