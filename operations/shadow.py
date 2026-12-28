"""Optional local V6 observer. No write capability or control over actual model output."""

import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from operations.security import Problem

ROOT = Path(__file__).resolve().parents[1]


class Observer:
    def __init__(self, model):
        if model not in ("Qwen3-0.6B", "Qwen3-1.7B"):
            raise ValueError("Unknown V6 shadow model")
        self.model = model
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v6-observer")
        python = (
            ROOT
            / "experiments/slm/.venv"
            / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper()
            in {
                "PATH",
                "USERPROFILE",
                "HOME",
                "LOCALAPPDATA",
                "APPDATA",
                "SYSTEMROOT",
                "TEMP",
                "TMP",
                "WINDIR",
                "PROGRAMFILES",
                "CUDA_PATH",
                "V32_GPU_PACKAGES",
            }
        }
        env.update(
            PYTHONIOENCODING="utf-8",
            USERNAME="v6-shadow",
            PYTHONNOUSERSITE="1",
            PYTHONPATH=str(ROOT / "logs/v31-quant-deps"),
        )
        self.child = subprocess.Popen(
            [str(python), "-B", "-m", "experiments.slm.v32_worker", model],
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf8",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            line = self.pool.submit(self.child.stdout.readline).result(timeout=60)
            expected = (
                ROOT / "docs/experiments/slm-v6-slots-20261228/primary" / model / "summary.json"
            )
            digest = json.loads(expected.read_text("utf8"))["checkpoint_sha256"][
                "adapter_model.safetensors"
            ]
            if json.loads(line)["ready"] != digest:
                raise ValueError("V6 mismatch")
        except Exception:
            self.close()
            raise RuntimeError("V6 shadow startup failed") from None

    def close(self):
        if self.child.poll() is None:
            self.child.kill()
        self.child.wait(timeout=5)
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.child.stdin.close()
        self.child.stdout.close()

    def _exchange(self, text):
        self.child.stdin.write(json.dumps(text) + "\n")
        self.child.stdin.flush()
        data = json.loads(self.child.stdout.readline())
        via = data["via"]
        action = data["proposal"]["route_action"]
        if via not in ("rule", "local", "defer") or action not in (
            "read",
            "clarify",
            "refuse",
            "escalate",
        ):
            raise ValueError("Invalid observation")
        return dict(via=via, action=action)

    def observe(self, text, guard):
        base = dict(model=self.model, mode="shadow", authoritative=False)
        if len(text) > 180:
            return dict(base, via="skipped", reason="length")
        if not self.lock.acquire(blocking=False):
            return dict(base, via="skipped", reason="busy")
        start = time.monotonic()
        try:
            task = self.pool.submit(self._exchange, text)
        except Exception:
            self.lock.release()
            raise Problem(503, "shadow_unavailable") from None
        # A cancelled request cannot leave an unread reply for a different tenant.
        task.add_done_callback(lambda _: self.lock.release())
        while not task.done():
            guard()
            if time.monotonic() - start > 3:
                raise Problem(504, "shadow_timeout")
            threading.Event().wait(0.025)
        guard()
        try:
            return dict(base, **task.result(), ms=round((time.monotonic() - start) * 1000, 2))
        except Exception:
            raise Problem(503, "shadow_unavailable") from None
