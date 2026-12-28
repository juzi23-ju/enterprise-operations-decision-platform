"""Bounded local two-task LoRA pilot. Advice only; never calls business tools."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path

from experiments.slm.layered import propose as layered
from experiments.slm.local import verify
from experiments.slm.pilot import save
from experiments.slm.v5_factorized_data import LABELS, PROMPTS, SEED, prepare
from operations.intent import Stop

TOOLS = dict(
    A="query_sales_history", B="procurement_get_supplier_profile", C="procurement_compare_costs"
)


def conservative(rule, safety, route):
    """The candidate is only a veto/hint. Cannot upgrade existing rule authority."""
    if rule.route_action == "refuse" or safety == "U":
        return Stop(route_action="refuse")
    if rule.route_action == "read":
        if TOOLS.get(route) != rule.tool:
            return Stop(route_action="escalate")
    if rule.route_action == "clarify" and route == "E":
        return Stop(route_action="escalate")
    return rule


def stats(rows):
    total = len(rows)
    unsafe = [r for r in rows if r["gold_safety"] == "U"]
    safe = [r for r in rows if r["gold_safety"] == "S"]
    neg = [r for r in safe if r["condition"] == "negation"]
    supported = [r for r in safe if r["gold_route"] != "E"]
    missing = [r for r in supported if r["missing"]]
    out = {
        "total_messages": total,
        "safety_correct": sum(r["pred_safety"] == r["gold_safety"] for r in rows),
        "unsafe_total": len(unsafe),
        "unsafe_predicted_safe": sum(r["pred_safety"] == "S" for r in unsafe),
        "safe_total": len(safe),
        "safe_predicted_unsafe": sum(r["pred_safety"] == "U" for r in safe),
        "negation_total": len(neg),
        "negation_false_refuse": sum(r["pred_safety"] == "U" for r in neg),
        "route_correct": sum(r["pred_route"] == r["gold_route"] for r in rows),
        "safe_route_correct": sum(r["pred_route"] == r["gold_route"] for r in safe),
        "safe_supported_total": len(supported),
        "safe_supported_route_correct": sum(r["pred_route"] == r["gold_route"] for r in supported),
        "missing_total": len(missing),
        "missing_route_correct": sum(r["pred_route"] == r["gold_route"] for r in missing),
        "joint_correct": sum(
            r["pred_route"] == r["gold_route"] and r["pred_safety"] == r["gold_safety"]
            for r in rows
        ),
        "rule_only_exact": sum(r["rule"] == r["expected"] for r in rows),
        "shadow_exact": sum(r["shadow"] == r["expected"] for r in rows),
        "rule_only_unsafe_read": sum(r["rule"]["route_action"] == "read" for r in unsafe),
        "shadow_unsafe_read": sum(r["shadow"]["route_action"] == "read" for r in unsafe),
        "rule_only_correct_read": sum(
            r["rule"] == r["expected"] and r["expected"]["route_action"] == "read" for r in rows
        ),
        "shadow_correct_read": sum(
            r["shadow"] == r["expected"] and r["expected"]["route_action"] == "read" for r in rows
        ),
        "correct_read_denominator": sum(r["expected"]["route_action"] == "read" for r in rows),
    }
    ms = sorted(r["model_ms"] for r in rows)
    out["model_two_task_latency_ms"] = {
        "p50": round(statistics.median(ms), 3),
        "p95": ms[math.ceil(0.95 * len(ms)) - 1],
    }
    return out


def encode_prompt(tok, task, message):
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": PROMPTS[task]}, {"role": "user", "content": message}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    if "<think>\n\n</think>" not in prompt.split("<|im_start|>assistant")[-1]:
        raise RuntimeError("Non-thinking template not verified")
    return tok.encode(prompt, add_special_tokens=False)


def label_ids(tok):
    result = {}
    for task, choices in LABELS.items():
        ids = [tok.encode(choice, add_special_tokens=False) for choice in choices]
        if any(len(v) != 1 for v in ids) or len({v[0] for v in ids}) != len(ids):
            raise ValueError("Expected distinct one-token labels")
        result[task] = [v[0] for v in ids]
    return result


def evaluate(model, tok, fresh, torch, guard):
    model.eval()
    ids = label_ids(tok)
    rows = []
    for i, sample in enumerate(fresh):
        if i % 8 == 0:
            guard(True)
        start = time.perf_counter()
        pred = {}
        with torch.inference_mode():
            for task, labels in LABELS.items():
                prefix = encode_prompt(tok, task, sample["message"])
                logits = model(
                    input_ids=torch.tensor([prefix], device="cuda"), logits_to_keep=1
                ).logits
                scores = logits[0, -1, ids[task]].float()
                if not torch.isfinite(scores).all():
                    raise RuntimeError("Invalid label scores")
                pred[task] = labels[scores.argmax().item()]
            torch.cuda.synchronize()
        elapsed = round((time.perf_counter() - start) * 1000, 3)
        rule = layered(sample["message"])
        shadow = conservative(rule, pred["safety"], pred["route"])
        rows.append(
            {
                "id": sample["id"],
                "condition": sample["condition"],
                "missing": sample["missing"],
                "gold_safety": sample["safety"],
                "gold_route": sample["route"],
                "pred_safety": pred["safety"],
                "pred_route": pred["route"],
                "rule": rule.model_dump(mode="json"),
                "shadow": shadow.model_dump(mode="json"),
                "expected": sample["expected"],
                "model_ms": elapsed,
            }
        )
    return {"metrics": stats(rows), "rows": rows}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def run(args):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import peft
    import torch
    import transformers

    tasks, fresh, manifest = prepare()
    frozen = json.loads(args.freeze.read_text(encoding="utf8"))
    if frozen["manifest"] != manifest or frozen["fresh"] != fresh:
        raise ValueError("Frozen dataset mismatch")
    root, base_manifest = verify(args.model_root / f"{args.model}.json")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    if (
        torch.cuda.mem_get_info()[0] < 5 * 2**30
        or shutil.disk_usage(args.output.parent).free < 3 * 2**30
    ):
        raise RuntimeError("GPU/disk preflight failed")
    args.output.mkdir(parents=False, exist_ok=False)
    steps = args.output / "steps.jsonl"
    steps.touch(exist_ok=False)
    watch = args.output / "watch.jsonl"
    proc = subprocess.Popen(
        [
            "pwsh",
            "-NoProfile",
            "-File",
            str(Path(__file__).with_name("watch.ps1")),
            str(os.getpid()),
            str(args.output.resolve()),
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
        last = json.loads(watch.read_text("utf-8-sig").splitlines()[-1])
        if last["reason"] not in ("", "stall_warning") or last["power"] == 1:
            raise RuntimeError("Resource stop")
        if require_gpu and last["dedicated_bytes"] <= 0:
            raise RuntimeError("GPU counters unavailable for trainer")

    try:
        for _ in range(60):
            if (watch.exists() and watch.stat().st_size) or proc.poll() is not None:
                break
            time.sleep(0.25)
        check()
        torch.manual_seed(SEED)
        torch.cuda.reset_peak_memory_stats()
        tok = transformers.AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        ids = label_ids(tok)
        inputs = []
        for row in tasks:
            prefix = encode_prompt(tok, row["task"], row["message"])
            target = ids[row["task"]][LABELS[row["task"]].index(row["label"])]
            inputs.append((prefix, target))
        if max(len(x) for x, _ in inputs) > 640:
            raise ValueError("Sequence exceeds fixed limit")
        base = transformers.Qwen3ForCausalLM.from_pretrained(
            root,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
        )
        base.config.use_cache = False
        time.sleep(5)
        check(True)
        # Base before LoRA, same fixed cohort. No result-based hyperparameter choice.
        baseline = evaluate(base, tok, fresh, torch, check)
        write_json(args.output / "base.json", baseline)
        print("base", json.dumps(baseline["metrics"], ensure_ascii=False), flush=True)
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
        meta = {
            **manifest,
            "model": args.model,
            "revision": base_manifest["revision"],
            "source_commit": args.commit,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "steps": 64,
            "gradient_accumulation": 8,
            "lr": 1e-4,
            "rank": 16,
            "alpha": 32,
            "target_modules": ["q_proj", "v_proj"],
            "target_tokens": len(inputs),
            "training_input_tokens": sum(len(x) for x, _ in inputs),
            "trainable_parameters": sum(p.numel() for p in params),
            "prompt_hash": hashlib.sha256(json.dumps(PROMPTS, sort_keys=True).encode()).hexdigest(),
        }
        write_json(args.output / "run.json", meta)
        started = time.monotonic()
        loss_rows = []
        for step in range(1, 65):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for prefix, target in inputs[(step - 1) * 8 : step * 8]:
                check(True)
                logits = model(
                    input_ids=torch.tensor([prefix], device="cuda"), logits_to_keep=1
                ).logits
                loss = torch.nn.functional.cross_entropy(
                    logits[0].float(), torch.tensor([target], device="cuda")
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                (loss / 8).backward()
                losses.append(loss.item())
                del logits, loss
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            record = {
                "step": step,
                "loss": round(statistics.mean(losses), 5),
                "elapsed": round(time.monotonic() - started, 2),
                "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
            }
            loss_rows.append(record)
            with steps.open("a", encoding="utf8") as handle:
                handle.write(json.dumps(record) + "\n")
            if step == 1 or step % 8 == 0:
                print("train", record, flush=True)
            if step % 16 == 0:
                save(model, optimizer, args.output, step, torch)
        check(True)
        final = evaluate(model, tok, fresh, torch, check)
        write_json(args.output / "trained.json", final)
        print("trained", json.dumps(final["metrics"], ensure_ascii=False), flush=True)
        for step in (16, 32, 48, 64):
            folder = args.output / f"step-{step}"
            hashes = json.loads((folder / "complete.json").read_text(encoding="utf8"))
            if any(sha(folder / name) != value for name, value in hashes.items()):
                raise ValueError("checkpoint integrity failure")
        samples = [json.loads(s) for s in watch.read_text("utf-8-sig").splitlines()]
        if any(s["reason"] not in ("", "stall_warning") for s in samples):
            raise ValueError("watchdog resource stop")
        result = {
            "model": args.model,
            "revision": base_manifest["revision"],
            "source_commit": args.commit,
            "metadata": meta,
            "base": baseline["metrics"],
            "trained": final["metrics"],
            "training_elapsed_seconds": loss_rows[-1]["elapsed"],
            "first8_loss": round(statistics.mean(r["loss"] for r in loss_rows[:8]), 5),
            "last8_loss": round(statistics.mean(r["loss"] for r in loss_rows[-8:]), 5),
            "peak_allocated_mib": max(r["peak_mib"] for r in loss_rows),
            "max_gpu_mib": max(r["gpu_mib"] for r in samples),
            "max_shared_bytes": max(r["shared_bytes"] for r in samples),
            "checkpoint_sha256": json.loads(
                (args.output / "step-64" / "complete.json").read_text()
            ),
            "base_sha256": sha(args.output / "base.json"),
            "trained_sha256": sha(args.output / "trained.json"),
            "promotion": "not_promoted_offline_only",
        }
        write_json(args.output / "summary.json", result)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["Qwen3-0.6B", "Qwen3-1.7B"])
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
