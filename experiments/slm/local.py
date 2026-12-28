"""Optional local Qwen3 base models. Never search for or load adapters."""

import hashlib
import json
import os
import re
from pathlib import Path
from time import perf_counter

MODELS = {"Qwen3-0.6B": 1024, "Qwen3-1.7B": 2048}
FILES = {
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "chat_template.jinja",
}
REQUIRED = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}
INDEX = "model.safetensors.index.json"
SHARDS = {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}


def verify(manifest: Path):
    data = json.loads(manifest.read_text("utf8"))
    name = data["model"]
    if name not in MODELS or not re.fullmatch("[0-9a-f]{40}", data["revision"]):
        raise ValueError("Unapproved base model or revision")
    folder = manifest.parent / name
    if folder.is_symlink() or folder.is_junction() or not folder.is_dir():
        raise ValueError("Expected a dedicated base directory")
    files = {p.name for p in folder.iterdir()}
    required, allowed = REQUIRED, FILES
    if name == "Qwen3-1.7B":
        required = (REQUIRED - {"model.safetensors"}) | SHARDS | {INDEX}
        allowed = (FILES - {"model.safetensors"}) | SHARDS | {INDEX}
    if not required <= files <= allowed or files != set(data["sha256"]):
        raise ValueError("Unexpected model file set")
    for filename in files:
        path = folder / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular model file")
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != data["sha256"][filename]:
            raise ValueError("Model checksum mismatch")
    if INDEX in files:
        mapping = json.loads((folder / INDEX).read_text("utf8")).get("weight_map")
        if not isinstance(mapping, dict) or set(mapping.values()) != SHARDS:
            raise ValueError("Invalid shard references")
    config = json.loads((folder / "config.json").read_text("utf8"))
    if (
        config.get("model_type") != "qwen3"
        or config.get("hidden_size") != MODELS[name]
        or "quantization_config" in config
        or "auto_map" in config
    ):
        raise ValueError("Unexpected base configuration")
    return folder, data


def load(manifest, system, *, constrained=False, pilot=None, choices=None):
    folder, data = verify(manifest)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(folder), **options)
    if choices is not None:
        ids = [tokenizer.encode(c, add_special_tokens=False) for c in choices]
        if constrained or not ids or any(len(x) != 1 for x in ids):
            raise ValueError("Expected single-token alternatives without grammar")
        choice_ids = [x[0] for x in ids]
        if len(set(choice_ids)) != len(ids):
            raise ValueError("Duplicate alternatives")
    constraint = None
    if constrained:
        from experiments.slm.constraint import build_constraint

        fresh, constraint = build_constraint(tokenizer)
    model = (
        transformers.Qwen3ForCausalLM.from_pretrained(
            str(folder), torch_dtype=torch.bfloat16, use_safetensors=True, **options
        )
        .to("cuda")
        .eval()
    )
    if pilot is not None:
        from experiments.slm.pilot_eval import attach

        model = attach(model, pilot, data)
    torch.cuda.synchronize()
    stats = dict(
        load_seconds=round(perf_counter() - started, 3),
        input_tokens=0,
        generated_tokens=0,
        reached_limit=0,
    )

    @torch.inference_mode()
    def predict(message):
        chat = [dict(role="system", content=system), dict(role="user", content=message)]
        prompt = tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if "<think>\n\n</think>" not in prompt.split("<|im_start|>assistant")[-1]:
            raise RuntimeError("Non-thinking template not confirmed")
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
        if choices is not None:
            logits = model(**inputs, logits_to_keep=1).logits[0, -1, choice_ids]
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite choice logits")
            choice = choices[logits.argmax().item()]
            stats["input_tokens"] += inputs.input_ids.shape[1]
            stats["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            stats["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            return choice
        output = model.generate(
            **inputs,
            prefix_allowed_tokens_fn=fresh() if constrained else None,
            max_new_tokens=192,
            do_sample=False,
            num_beams=1,
            temperature=None,
            top_p=None,
            top_k=None,
        )
        torch.cuda.synchronize()
        length = inputs.input_ids.shape[1]
        generated = output[0, length:]
        stats["input_tokens"] += length
        stats["generated_tokens"] += len(generated)
        stats["reached_limit"] += int(len(generated) == 192)
        stats["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        stats["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        return tokenizer.decode(generated, skip_special_tokens=True)

    return predict, dict(
        model=data["model"],
        revision=data["revision"],
        sha256=data["sha256"],
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        measurements=stats,
        constraint=constraint,
        precision="bf16",
        max_new_tokens=192 if choices is None else 0,
        choices=choices,
    )
