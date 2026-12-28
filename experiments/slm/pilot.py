"""Explicit single-run LoRA pilot, isolated outputs and Windows GPU watchdog."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from experiments.slm.bench import EXPLICIT
from experiments.slm.local import verify
from experiments.slm.pilot_data import SEED, audit, build


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(model, optimizer, folder, step, torch):
    from safetensors import safe_open

    dest = folder / f"step-{step}"
    dest.mkdir()
    model.save_pretrained(dest, safe_serialization=True, save_embedding_layers=False)
    torch.save(
        dict(
            step=step,
            optimizer=optimizer.state_dict(),
            cpu=torch.get_rng_state(),
            gpu=torch.cuda.get_rng_state(),
        ),
        dest / "state.pt",
    )
    with safe_open(dest / "adapter_model.safetensors", framework="pt", device="cpu") as f:
        if not f.keys() or any(not torch.isfinite(f.get_tensor(k)).all() for k in f.keys()):
            raise ValueError("Invalid adapter")
    files = {
        k: sha(dest / k) for k in ("adapter_model.safetensors", "adapter_config.json", "state.pt")
    }
    (dest / "complete.json").write_text(json.dumps(files), encoding="utf8")
    print("verified checkpoint", step, flush=True)


def train(folder, name, *, contrast=False, classify=False, v4=False):
    system = EXPLICIT
    classify = classify or v4
    if classify:
        from experiments.slm.classify import PROMPT

        if v4:
            from experiments.slm.v4_pairs import prepare
        else:
            from experiments.slm.v3_data import prepare

        system = PROMPT
        rows, summary = prepare()
    elif contrast:
        from experiments.slm.contrast import prepare

        rows, summary = prepare()
    else:
        rows = build()
        summary = audit(rows)
    if len(rows) != 512 or shutil.disk_usage(folder).free < 3 * 2**30:
        raise RuntimeError("Pilot size or disk check failed")
    root, manifest = verify(Path("data/models/slm-p1a") / f"{name}.json")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import peft
    import torch
    import transformers

    torch.manual_seed(SEED)
    if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 5 * 2**30:
        raise RuntimeError("GPU preflight failed")
    tok = transformers.AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    inputs = []
    for row in rows:
        prompt = tok.apply_chat_template(
            [dict(role="system", content=system), dict(role="user", content=row["message"])],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        )
        if "<think>\n\n</think>" not in prompt.split("<|im_start|>assistant")[-1]:
            raise RuntimeError("Non-thinking template not verified")
        prefix = tok.encode(prompt, add_special_tokens=False)
        target = row["target"] if classify else json.dumps(row["target"], ensure_ascii=False)
        answer = tok.encode(target, add_special_tokens=False)
        if classify:
            if len(answer) != 1:
                raise ValueError("Expected one label token")
        else:
            answer.append(tok.eos_token_id)
        inputs.append((prefix + answer[:-1], answer))
    maximum = max(len(x) + 1 for x, _ in inputs)
    if maximum > 640:
        raise RuntimeError("Sequence limit exceeded")
    steps = folder / "steps.jsonl"
    steps.touch(exist_ok=False)
    watch = folder / "watch.jsonl"
    proc = subprocess.Popen(
        [
            "pwsh",
            "-NoProfile",
            "-File",
            str(Path(__file__).with_name("watch.ps1")),
            str(os.getpid()),
            str(folder.resolve()),
        ],
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    def check(require_gpu=False):
        if (
            proc.poll() is not None
            or not watch.exists()
            or time.time() - watch.stat().st_mtime > 25
        ):
            raise RuntimeError("Watchdog inactive or stopped")
        lines = watch.read_text("utf-8-sig").splitlines()
        last = json.loads(lines[-1])
        if last["reason"] not in ("", "stall_warning") or last["power"] == 1:
            raise RuntimeError("Resource stop")
        if require_gpu and last["dedicated_bytes"] <= 0:
            raise RuntimeError("GPU counters unavailable for trainer")

    for _ in range(60):
        if watch.exists() and watch.stat().st_size or proc.poll() is not None:
            break
        time.sleep(0.25)
    check()
    base = transformers.Qwen3ForCausalLM.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    config = peft.LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
        bias="none",
    )
    model = peft.get_peft_model(base, config)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    summary.update(
        model=name,
        revision=manifest["revision"],
        torch=torch.__version__,
        transformers=transformers.__version__,
        peft=peft.__version__,
        batch=1,
        accum=8,
        lr=1e-4,
        max_tokens=maximum,
        trainable=sum(p.numel() for p in params),
        steps=64,
        target_tokens=sum(len(y) for _, y in inputs),
        prompt_hash=hashlib.sha256(system.encode()).hexdigest(),
    )
    (folder / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary, flush=True)
    time.sleep(5)
    check(True)
    started = time.monotonic()
    for step in range(1, 65):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for x, y in inputs[(step - 1) * 8 : step * 8]:
            check(True)
            logits = model(input_ids=torch.tensor([x], device="cuda"), logits_to_keep=len(y)).logits
            loss = torch.nn.functional.cross_entropy(
                logits[0].float(), torch.tensor(y, device="cuda")
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            (loss / 8).backward()
            losses.append(loss.item())
            del logits, loss
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        record = dict(
            step=step,
            loss=round(sum(losses) / 8, 5),
            elapsed=round(time.monotonic() - started, 2),
            peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
        )
        with steps.open("a", encoding="utf8") as f:
            print(json.dumps(record), file=f)
        if step == 1 or step % 8 == 0:
            print(record, flush=True)
        if step % 16 == 0:
            save(model, optimizer, folder, step, torch)
    check(True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--contrast", action="store_true")
    task.add_argument("--classify", action="store_true")
    task.add_argument("--v4", action="store_true")
    parser.add_argument("--model", choices=["Qwen3-1.7B", "Qwen3-0.6B"], required=True)
    args = parser.parse_args()
    folder = Path("data/models/slm-pilot") / (args.model + time.strftime("-%Y%m%d-%H%M%S"))
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    train(folder, args.model, contrast=args.contrast, classify=args.classify, v4=args.v4)
