"""Offline V6 only. One process per precision. No training or model downloads."""

import argparse
import json
import os
import time
from pathlib import Path

from experiments.slm.v6_slot_pointer import eval_model, prepare, sha, verify, write_json

NAME = "Qwen3-0.6B"
MODELS = (NAME, "Qwen3-1.7B")


def load(mode, model_name=NAME):
    if model_name not in MODELS or mode not in ("bf16", "nf4", "int8"):
        raise ValueError("Unsupported model or precision")
    adapter = Path("logs/xy-slm-v6-slot-run-20261228") / model_name / "step-100"
    report = Path("docs/experiments/slm-v6-slots-20261228/primary") / model_name / "summary.json"
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import peft
    import torch
    import transformers

    info = json.loads(report.read_text("utf8"))
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if sha(adapter / name) != info["checkpoint_sha256"][name]:
            raise ValueError("Invalid checkpoint")
    root, manifest = verify(Path("data/models/slm-p1a") / (model_name + ".json"))
    if manifest["revision"] != info["metadata"]["revision"] or manifest["model"] != model_name:
        raise ValueError("Wrong base")
    options = {}
    if mode != "bf16":
        options["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_8bit=mode == "int8",
            load_in_4bit=mode == "nf4",
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    torch.manual_seed(20261229)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    tok = transformers.AutoTokenizer.from_pretrained(root, local_files_only=True)
    base = transformers.Qwen3ForCausalLM.from_pretrained(
        root,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        **options,
    )
    base.config.use_cache = False
    model = peft.PeftModel.from_pretrained(
        base, str(adapter), local_files_only=True, is_trainable=False
    ).eval()
    torch.cuda.synchronize()
    kinds = {type(m).__name__ for m in model.modules()}
    if mode != "bf16" and {"int8": "Linear8bitLt", "nf4": "Linear4bit"}[mode] not in kinds:
        raise RuntimeError("Quantization missing")
    return (
        model,
        tok,
        dict(
            mode=mode,
            load_s=time.perf_counter() - start,
            device=torch.cuda.get_device_name(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            peft=peft.__version__,
            transformers=transformers.__version__,
            base=manifest,
            adapter=info["checkpoint_sha256"]["adapter_model.safetensors"],
            disk_bytes=sum(p.stat().st_size for p in root.iterdir())
            + (adapter / "adapter_model.safetensors").stat().st_size,
        ),
    )


def run(mode, out, model_name=NAME):
    from importlib.metadata import version

    import torch

    _, fresh, manifest = prepare()
    if json.loads(Path("experiments/slm/v6-slot-freeze.json").read_text("utf8")) != {
        "manifest": manifest,
        "fresh": fresh,
    }:
        raise ValueError("V6 freeze mismatch")
    out.mkdir(parents=True, exist_ok=False)
    model, tok, meta = load(mode, model_name)

    def evaluate(rows):
        return eval_model(model, tok, rows, torch, lambda _: None)

    meta.update(
        bitsandbytes=version("bitsandbytes"),
        data=manifest,
        cold_ms=evaluate(fresh[:1])["rows"][0]["model_ms"],
    )
    write_json(out / "meta.json", meta)
    for i in range(3):
        torch.cuda.reset_peak_memory_stats()
        result = evaluate(fresh)
        result.update(
            allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved()
        )
        write_json(out / f"round-{i}.json", result)
        print(mode, i, result["metrics"]["model"], result["metrics"]["latency_ms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["bf16", "int8", "nf4"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", choices=MODELS, default=NAME)
    args = parser.parse_args()
    run(args.mode, args.out, args.model)


def predict_one(model, tok, message):
    """Use the same bounded decoder as the experiment, with no oracle fields."""
    import torch

    from experiments.slm.v6_slot_pointer import FIELDS, canonical, encode, expected, options

    def predict(field):
        choices = None if field == "route" else options(message, field)
        prefix, labels, ids = encode(tok, field, message, choices)
        logits = model(input_ids=torch.tensor([prefix], device="cuda"), logits_to_keep=1).logits
        scores = logits[0, -1, ids].float()
        if not torch.isfinite(scores).all():
            raise RuntimeError("Nonfinite prediction")
        label = labels[scores.argmax().item()]
        return label if choices is None else choices[label]

    with torch.inference_mode():
        kind = predict("route")
        return canonical(expected(kind, {key: predict(key) for key in FIELDS.get(kind, ())}))
