"""Evaluate only this pilot's final checkpoint, with no runtime registration."""

import argparse
import json
import re
from pathlib import Path

from experiments.slm.bench import EXPLICIT, evaluate
from experiments.slm.local import load
from experiments.slm.pilot import sha
from experiments.slm.pilot_data import audit, build


def read(path):
    return json.loads(path.read_text("utf8"))


def verify_run(run, *, contrast=False, classify=False, v4=False):
    if not re.fullmatch(r"Qwen3-(?:0\.6|1\.7)B-[0-9]{8}-[0-9]{6}", run):
        raise ValueError("Unexpected pilot name")
    root = Path("data/models/slm-pilot")
    folder = root / run
    if not folder.resolve().is_relative_to(root.resolve()):
        raise ValueError("Outside pilot root")
    meta = read(folder / "run.json")
    if v4:
        from experiments.slm.v4_pairs import prepare

        _, reference = prepare()
    elif classify:
        from experiments.slm.v3_data import prepare

        _, reference = prepare()
    elif contrast:
        from experiments.slm.contrast import prepare

        _, reference = prepare()
    else:
        reference = audit(build())
    if (
        any(meta.get(k) != v for k, v in reference.items())
        or meta["steps"] != 64
        or meta["model"] != run.rsplit("-", 2)[0]
    ):
        raise ValueError("Pilot mismatch")
    steps = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
    if [x["step"] for x in steps] != list(range(1, 65)):
        raise ValueError("Partial pilot")
    hashes = {}
    for step in (16, 32, 48, 64):
        path = folder / f"step-{step}"
        if path.is_symlink() or path.is_junction():
            raise ValueError("Unexpected checkpoint link")
        digest = read(path / "complete.json")
        if set(digest) != {"adapter_model.safetensors", "adapter_config.json", "state.pt"}:
            raise ValueError("Unexpected checkpoint file set")
        for file, h in digest.items():
            if (path / file).is_symlink() or sha(path / file) != h:
                raise ValueError("Checkpoint hash mismatch")
        hashes[str(step)] = digest
    samples = [json.loads(s) for s in (folder / "watch.jsonl").read_text("utf-8-sig").splitlines()]
    if any(s["reason"] for s in samples) or not any(s["dedicated_bytes"] for s in samples):
        raise ValueError("Review watchdog log")
    meta.update(
        run=run,
        checkpoints=hashes,
        elapsed=steps[-1]["elapsed"],
        first8_loss=sum(r["loss"] for r in steps[:8]) / 8,
        last8_loss=sum(r["loss"] for r in steps[-8:]) / 8,
        peak_allocated_mib=max(r["peak_mib"] for r in steps),
        max_gpu_mib=max(r["gpu_mib"] for r in samples),
        max_shared_bytes=max(r["shared_bytes"] for r in samples),
        samples_observed=len(samples),
    )
    return meta


def attach(model, meta, base):
    from peft import PeftModel

    if base["model"] != meta["model"] or base["revision"] != meta["revision"]:
        raise ValueError("Base mismatch")
    folder = Path("data/models/slm-pilot") / meta["run"] / "step-64"
    return PeftModel.from_pretrained(
        model, str(folder), is_trainable=False, local_files_only=True
    ).eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    meta = verify_run(args.run, contrast=args.validation is not None)
    predict, backend = load(
        Path("data/models/slm-p1a") / (meta["model"] + ".json"), EXPLICIT, pilot=meta
    )
    report = evaluate(predict, EXPLICIT)
    report.update(backend=backend, pilot=meta)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
    print(report["counts"], flush=True)
    if report["counts"].get("inference_failure"):
        raise SystemExit(1)
    if args.validation:
        from experiments.slm.contrast import panel

        stats = backend["measurements"]
        for key in ("input_tokens", "generated_tokens", "reached_limit"):
            stats[key] = 0
        validation = evaluate(predict, EXPLICIT, panel=panel(True))
        if validation["dataset_sha256"] != meta["validation_sha256"]:
            raise ValueError("Validation data mismatch")
        validation.update(backend=backend, pilot=meta, panel="synthetic:contrast-validation-v2")
        with args.validation.open("x", encoding="utf8") as f:
            json.dump(validation, f, indent=2)
        print(validation["counts"], flush=True)
        if validation["counts"].get("inference_failure"):
            raise SystemExit(1)
