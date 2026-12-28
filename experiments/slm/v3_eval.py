"""Five-way offline classification. Only user text reaches the model."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from experiments.slm.classify import CHOICES, PROMPT, fingerprint, panels
from experiments.slm.local import load
from experiments.slm.v3_panel import validation

ROOT = Path(__file__).parent


def run(name, adapter=None):
    dest = ROOT / f"v3-{name}-{'trained' if adapter else 'base'}.json"
    if dest.exists():
        raise FileExistsError(dest)
    model = f"Qwen3-{name}B"
    meta = None
    if adapter:
        from experiments.slm.pilot_eval import verify_run

        meta = verify_run(adapter, classify=True)
    predict, backend = load(
        Path(f"data/models/slm-p1a/{model}.json"), PROMPT, choices=CHOICES, pilot=meta
    )
    result = dict(backend=backend, pilot=meta, prompt=hashlib.sha256(PROMPT.encode()).hexdigest())
    for split, samples in {"v3": list(validation()), **(panels() if adapter else {})}.items():
        rows = []
        for s in samples:
            start = perf_counter()
            choice = predict(s.message)
            rows.append([s.key, choice, round((perf_counter() - start) * 1000, 3)])
        result[split] = dict(sha256=fingerprint(samples), rows=rows)
        print(split, len(rows), flush=True)
    with dest.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["0.6", "1.7"])
    parser.add_argument("--adapter")
    args = parser.parse_args()
    run(args.model, args.adapter)
