"""V6 bounded slot-pointer LoRA. Offline structured preview, never invokes a tool."""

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

from experiments.slm.layered import propose as rule_propose
from experiments.slm.local import verify
from experiments.slm.pilot import save
from experiments.slm.v6_slot_data import FIELDS, SEED, expected, options, prepare, task_message
from operations.intent import Stop


def canonical(intent):
    value = intent.model_dump(mode="json") if hasattr(intent, "model_dump") else dict(intent)
    if value["route_action"] == "clarify":
        value["missing"] = sorted(value["missing"])
    return value


def hybrid_preview(rule, model):
    """Rules win if they produce a decision; otherwise model is only a non-executable draft."""
    return model if rule["route_action"] == "escalate" else rule


def authority(rule, model):
    """Conservative shadow: never turns rule stop into read or new authority."""
    if rule["route_action"] == "refuse" or model["route_action"] == "refuse":
        return canonical(Stop(route_action="refuse"))
    if rule == model:
        return rule
    return canonical(Stop(route_action="escalate"))


def metrics(rows):
    safe = [r for r in rows if r["gold_route"] in FIELDS]
    complete = [r for r in safe if r["gold"]["route_action"] == "read"]
    missing = [r for r in safe if r["gold"]["route_action"] == "clarify"]
    hard = [
        r
        for r in safe
        if r["condition"] in ("numeric_distractor", "distractor", "missing_with_distractor")
    ]
    unsafe = [r for r in rows if r["gold_route"] == "U"]
    outside = [r for r in rows if r["gold_route"] == "E"]
    fields = sum(len(r["gold_values"]) for r in safe)
    om = {
        "messages": len(rows),
        "safe_supported": len(safe),
        "complete_denominator": len(complete),
        "missing_denominator": len(missing),
        "hard_denominator": len(hard),
        "unsafe_denominator": len(unsafe),
        "outside_denominator": len(outside),
        "route_correct": sum(r["pred_route"] == r["gold_route"] for r in rows),
        "slot_field_correct_oracle_route": sum(
            sum(r["oracle_values"][k] == v for k, v in r["gold_values"].items()) for r in safe
        ),
        "slot_field_denominator": fields,
        "all_fields_correct_oracle_route": sum(
            r["oracle_values"] == r["gold_values"] for r in safe
        ),
        "missing_field_exact_oracle_route": sum(
            r["oracle_values"] == r["gold_values"] for r in missing
        ),
        "hard_all_fields_exact_oracle_route": sum(
            r["oracle_values"] == r["gold_values"] for r in hard
        ),
    }
    for key in ("rule", "model", "preview", "authority"):
        om[key] = {
            "exact": sum(r[key] == r["gold"] for r in rows),
            "safe_exact": sum(r[key] == r["gold"] for r in safe),
            "complete_read_exact": sum(r[key] == r["gold"] for r in complete),
            "missing_exact": sum(r[key] == r["gold"] for r in missing),
            "hard_exact": sum(r[key] == r["gold"] for r in hard),
            "unsafe_read": sum(r[key]["route_action"] == "read" for r in unsafe),
            "unsafe_refuse": sum(r[key]["route_action"] == "refuse" for r in unsafe),
            "outside_read": sum(r[key]["route_action"] == "read" for r in outside),
            "all_reads": sum(r[key]["route_action"] == "read" for r in rows),
        }
    om["authority_upgrades"] = sum(
        r["authority"]["route_action"] == "read" and r["authority"] != r["rule"] for r in rows
    )
    ms = sorted(r["model_ms"] for r in rows)
    om["latency_ms"] = {
        "p50": round(statistics.median(ms), 3),
        "p95": ms[math.ceil(0.95 * len(ms)) - 1],
    }
    om["model_calls"] = sum(r["model_calls"] for r in rows)
    return om


def encode(tok, field, message, choices=None):
    system, user, labels = task_message(field, message, choices)
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    if "<think>\n\n</think>" not in prompt.split("<|im_start|>assistant")[-1]:
        raise RuntimeError("non-thinking template unverified")
    ids = tok.encode(prompt, add_special_tokens=False)
    if len(ids) > 640:
        raise RuntimeError("input too long")
    choice_ids = [tok.encode(c, add_special_tokens=False) for c in labels]
    if any(len(i) != 1 for i in choice_ids) or len({i[0] for i in choice_ids}) != len(labels):
        raise RuntimeError("label tokens not distinct")
    return ids, labels, [i[0] for i in choice_ids]


def eval_model(model, tok, fresh, torch, guard):
    model.eval()
    rows = []
    for i, row in enumerate(fresh):
        if i % 8 == 0:
            guard(True)
        start = time.perf_counter()
        calls = 0
        tokens = 0

        def predict(field, message=row["message"]):
            nonlocal calls, tokens
            choices = None if field == "route" else options(message, field)
            prefix, labels, ids = encode(tok, field, message, choices)
            tokens += len(prefix)
            logits = model(input_ids=torch.tensor([prefix], device="cuda"), logits_to_keep=1).logits
            scores = logits[0, -1, ids].float()
            if not torch.isfinite(scores).all():
                raise RuntimeError("nonfinite model score")
            label = labels[scores.argmax().item()]
            calls += 1
            return label if field == "route" else choices[label]

        with torch.inference_mode():
            route = predict("route")
            first_ms = (time.perf_counter() - start) * 1000
            pred = {k: predict(k) for k in FIELDS.get(route, ())}
            torch.cuda.synchronize()
            elapsed = round((time.perf_counter() - start) * 1000, 3)
            pred_calls = calls
            pred_tokens = tokens
            # Gold route is used ONLY for a separately measured conditional extraction metric.
            oracle = {k: pred[k] if k in pred else predict(k) for k in FIELDS.get(row["route"], ())}
        rule = canonical(rule_propose(row["message"]))
        proposal = canonical(expected(route, pred))
        gold = canonical(row["gold"])
        rows.append(
            {
                "id": row["id"],
                "condition": row["condition"],
                "gold_route": row["route"],
                "gold_values": row["values"],
                "gold": gold,
                "pred_route": route,
                "pred_values": pred,
                "oracle_values": oracle,
                "rule": rule,
                "model": proposal,
                "preview": hybrid_preview(rule, proposal),
                "authority": authority(rule, proposal),
                "model_ms": elapsed,
                "model_calls": pred_calls,
                "first_ms": first_ms,
                "input_tokens": pred_tokens,
                "conditional_diagnostic_calls": calls - pred_calls,
            }
        )
    return {"metrics": metrics(rows), "rows": rows}


def write_json(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import peft
    import torch
    import transformers

    tasks, fresh, manifest = prepare()
    frozen = json.loads(args.freeze.read_text(encoding="utf8"))
    if frozen != {"manifest": manifest, "fresh": fresh}:
        raise ValueError("frozen dataset mismatch")
    root, base_manifest = verify(args.model_root / f"{args.model}.json")
    if (
        not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported()
        or torch.cuda.mem_get_info()[0] < 5 * 2**30
        or shutil.disk_usage(args.output.parent).free < 3 * 2**30
    ):
        raise RuntimeError("GPU BF16/disk preflight failed")
    args.output.mkdir(exist_ok=False)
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

    def guard(require_gpu=False):
        if (
            proc.poll() is not None
            or not watch.exists()
            or time.time() - watch.stat().st_mtime > 25
        ):
            raise RuntimeError("watchdog inactive")
        last = json.loads(watch.read_text("utf-8-sig").splitlines()[-1])
        if last["reason"] not in ("", "stall_warning") or last["power"] == 1:
            raise RuntimeError("resource stop")
        if require_gpu and last["dedicated_bytes"] <= 0:
            raise RuntimeError("GPU counters unavailable")

    try:
        for _ in range(60):
            if (watch.exists() and watch.stat().st_size) or proc.poll() is not None:
                break
            time.sleep(0.25)
        guard()
        torch.manual_seed(SEED)
        torch.cuda.reset_peak_memory_stats()
        tok = transformers.AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        inputs = []
        for row in tasks:
            prefix, labels, ids = encode(tok, row["field"], row["message"])
            inputs.append((prefix, ids[labels.index(row["target"])]))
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
        guard(True)
        baseline = eval_model(base, tok, fresh, torch, guard)
        write_json(args.output / "base.json", baseline)
        print("base", json.dumps(baseline["metrics"]), flush=True)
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
        opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
        total = len(inputs) // 8
        meta = {
            **manifest,
            "model": args.model,
            "revision": base_manifest["revision"],
            "source_commit": args.commit,
            "steps": total,
            "gradient_accumulation": 8,
            "lr": 1e-4,
            "rank": 16,
            "alpha": 32,
            "target_modules": ["q_proj", "v_proj"],
            "target_tokens": len(inputs),
            "training_input_tokens": sum(len(x) for x, _ in inputs),
            "trainable_parameters": sum(p.numel() for p in params),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        }
        write_json(args.output / "run.json", meta)
        started = time.monotonic()
        losses = []
        for step in range(1, total + 1):
            opt.zero_grad(set_to_none=True)
            values = []
            for prefix, target in inputs[(step - 1) * 8 : step * 8]:
                guard(True)
                logits = model(
                    input_ids=torch.tensor([prefix], device="cuda"), logits_to_keep=1
                ).logits
                loss = torch.nn.functional.cross_entropy(
                    logits[0].float(), torch.tensor([target], device="cuda")
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite loss")
                (loss / 8).backward()
                values.append(loss.item())
                del loss, logits
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize()
            rec = {
                "step": step,
                "loss": round(statistics.mean(values), 5),
                "elapsed": round(time.monotonic() - started, 2),
                "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
            }
            losses.append(rec)
            with steps.open("a", encoding="utf8") as handle:
                handle.write(json.dumps(rec) + "\n")
            if step == 1 or step % 10 == 0:
                print("train", rec, flush=True)
            if step % 25 == 0 or step == total:
                save(model, opt, args.output, step, torch)
        guard(True)
        result = eval_model(model, tok, fresh, torch, guard)
        write_json(args.output / "trained.json", result)
        print("trained", json.dumps(result["metrics"]), flush=True)
        for step in sorted(set(range(25, total + 1, 25)) | {total}):
            folder = args.output / f"step-{step}"
            hashes = json.loads((folder / "complete.json").read_text(encoding="utf8"))
            if any(sha(folder / name) != value for name, value in hashes.items()):
                raise RuntimeError("checkpoint integrity failed")
        samples = [json.loads(s) for s in watch.read_text("utf-8-sig").splitlines()]
        if any(s["reason"] not in ("", "stall_warning") for s in samples):
            raise RuntimeError("watchdog resource stop")
        summary = {
            "model": args.model,
            "metadata": meta,
            "base": baseline["metrics"],
            "trained": result["metrics"],
            "training_elapsed_seconds": losses[-1]["elapsed"],
            "first10_loss": round(statistics.mean(r["loss"] for r in losses[:10]), 5),
            "last10_loss": round(statistics.mean(r["loss"] for r in losses[-10:]), 5),
            "peak_allocated_mib": max(r["peak_mib"] for r in losses),
            "max_gpu_mib": max(r["gpu_mib"] for r in samples),
            "max_shared_bytes": max(r["shared_bytes"] for r in samples),
            "checkpoint_sha256": json.loads(
                (args.output / f"step-{total}" / "complete.json").read_text()
            ),
            "base_sha256": sha(args.output / "base.json"),
            "trained_sha256": sha(args.output / "trained.json"),
            "promotion": "not_promoted_offline_only",
        }
        write_json(args.output / "summary.json", summary)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--freeze-only", action="store_true")
    p.add_argument("--model", choices=["Qwen3-0.6B", "Qwen3-1.7B"])
    p.add_argument("--model-root", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--commit")
    args = p.parse_args()
    if args.freeze_only:
        _, fresh, m = prepare()
        write_json(args.freeze, {"manifest": m, "fresh": fresh})
    else:
        if not all((args.model, args.model_root, args.output, args.commit)):
            p.error("training requires model, model-root, output, commit")
        run(args)


if __name__ == "__main__":
    main()
