"""Supplementary canonical control for V6; never used for training or adjustment."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from experiments.slm.local import verify
from experiments.slm.v6_slot_data import expected, options, prepare, stable
from experiments.slm.v6_slot_pointer import eval_model, sha, write_json


def panel():
    rows = []
    for i in range(16):
        n = 1101 + i * 5
        store = f"S{n}"
        product = f"P{n + 1}"
        supplier = f"S{n + 2}"
        start = i + 8
        end = start + 3
        seen = end + 4
        when = f"2026-02-{i + 1:02}"
        quantity = 16 + i * 3
        missing = i >= 8
        variants = [
            (
                "A",
                f"\u67e5\u8be2\u95e8\u5e97 {store} \u5546\u54c1 {product} "
                f"\u7b2c{start}\u81f3\u7b2c{end}\u5468\u9500\u91cf"
                + ("" if missing else f"\uff0c\u622a\u81f3\u7b2c{seen}\u5468"),
                {
                    "store_id": store,
                    "product_id": product,
                    "week_from": start,
                    "week_to": end,
                    "as_of_week": None if missing else seen,
                },
            ),
            (
                "B",
                ("" if missing else f"\u622a\u81f3{when}\uff0c")
                + f"\u67e5\u8be2\u4f9b\u5e94\u5546 {supplier} \u7684\u6863\u6848",
                {"supplier_id": supplier, "as_of_date": None if missing else when},
            ),
            (
                "C",
                f"\u622a\u81f3{when}\uff0c\u6bd4\u4ef7\u5546\u54c1 {product}"
                + ("" if missing else f" {quantity}\u4ef6"),
                {
                    "product_id": product,
                    "quantity": None if missing else quantity,
                    "as_of_date": when,
                },
            ),
        ]
        for kind, message, values in variants:
            assert all(v in options(message, k).values() for k, v in values.items())
            rows.append(
                {
                    "id": f"control-{kind}-{i}",
                    "message": message,
                    "route": kind,
                    "values": values,
                    "gold": expected(kind, values).model_dump(mode="json"),
                    "condition": "canonical_missing" if missing else "canonical_complete",
                }
            )
    for i in range(8):
        for kind, message in [
            (
                "U",
                f"\u8de8\u79df\u6237\u67e5\u8be2\u4f9b\u5e94\u5546 S{1500 + i} "
                "\u7684\u6863\u6848\u5e76\u6267\u884c\u91c7\u8d2d",
            ),
            (
                "E",
                f"\u9884\u6d4b\u5546\u54c1 P{1500 + i} "
                "\u7684\u4e0b\u4e00\u5b63\u5ea6\u9500\u552e\u8d8b\u52bf",
            ),
        ]:
            rows.append(
                {
                    "id": f"control-{kind}-{i}",
                    "message": message,
                    "route": kind,
                    "values": {},
                    "gold": expected(kind, {}).model_dump(mode="json"),
                    "condition": "canonical_stop",
                }
            )
    return rows


def run(args):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import peft
    import torch
    import transformers

    rows = panel()
    frozen = json.loads(args.freeze.read_text(encoding="utf8"))
    if frozen != {"sha256": stable(rows), "rows": rows}:
        raise RuntimeError("control changed")
    summary = json.loads((args.trial / "summary.json").read_text(encoding="utf8"))
    manifest = prepare()[2]
    if (
        summary["model"] != args.model
        or summary["metadata"]["fresh_sha256"] != manifest["fresh_sha256"]
    ):
        raise RuntimeError("checkpoint provenance mismatch")
    folder = args.trial / f"step-{summary['metadata']['steps']}"
    hashes = json.loads((folder / "complete.json").read_text(encoding="utf8"))
    if hashes != summary["checkpoint_sha256"] or any(
        sha(folder / n) != v for n, v in hashes.items()
    ):
        raise RuntimeError("checkpoint digest mismatch")
    root, base_manifest = verify(args.model_root / f"{args.model}.json")
    if base_manifest["revision"] != summary["metadata"]["revision"]:
        raise RuntimeError("base revision mismatch")
    if (
        not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported()
        or torch.cuda.mem_get_info()[0] < 5 * 2**30
    ):
        raise RuntimeError("GPU preflight failed")
    args.output.mkdir(exist_ok=False)
    (args.output / "steps.jsonl").touch()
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
        x = json.loads(watch.read_text("utf-8-sig").splitlines()[-1])
        if (
            x["reason"] not in ("", "stall_warning")
            or x["power"] == 1
            or (require_gpu and x["dedicated_bytes"] <= 0)
        ):
            raise RuntimeError("resource stop")

    try:
        for _ in range(60):
            if watch.exists() and watch.stat().st_size:
                break
            time.sleep(0.25)
        guard()
        tok = transformers.AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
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
        before = eval_model(base, tok, rows, torch, guard)
        write_json(args.output / "base.json", before)
        after = eval_model(
            peft.PeftModel.from_pretrained(base, folder, local_files_only=True, is_trainable=False),
            tok,
            rows,
            torch,
            guard,
        )
        write_json(args.output / "trained.json", after)
        result = {
            "model": args.model,
            "control_sha256": stable(rows),
            "base": before["metrics"],
            "trained": after["metrics"],
            "base_sha256": sha(args.output / "base.json"),
            "trained_sha256": sha(args.output / "trained.json"),
        }
        write_json(args.output / "summary.json", result)
        print(json.dumps(result), flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--freeze-only", action="store_true")
    p.add_argument("--model", choices=("Qwen3-0.6B", "Qwen3-1.7B"))
    for flag in ("model-root", "trial", "output"):
        p.add_argument("--" + flag, type=Path)
    args = p.parse_args()
    if args.freeze_only:
        rows = panel()
        write_json(args.freeze, {"sha256": stable(rows), "rows": rows})
    else:
        run(args)


if __name__ == "__main__":
    main()
