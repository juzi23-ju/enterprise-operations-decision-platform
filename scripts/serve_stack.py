"""Start two isolated processes with in-memory-only service credentials."""

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def free_port(port):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))


def wait_live(url, process, deadline=30):
    started = time.monotonic()
    while time.monotonic() - started < deadline:
        if process.poll() is not None:
            raise RuntimeError("Child service exited; inspect its local log")
        try:
            response = httpx.get(url, timeout=1, trust_env=False)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError("Service startup timed out")


def main(*, uvicorn_module="uvicorn"):
    import secrets

    parser = argparse.ArgumentParser()
    parser.add_argument("--aegis-root", type=Path, default=ROOT.parent / "AegisAgent-Harness")
    parser.add_argument("--platform-port", type=int, default=8017)
    parser.add_argument("--aegis-port", type=int, default=8792)
    parser.add_argument("--aegis-db", type=Path, help="Dedicated writable Aegis SQLite path")
    args = parser.parse_args()
    aegis = args.aegis_root.resolve()
    harness_python = aegis / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    if not harness_python.is_file() or not (aegis / "aegis_agent/service/execution.py").is_file():
        raise RuntimeError("Original Aegis project and interpreter are required")
    for port in (args.platform_port, args.aegis_port):
        free_port(port)
    local = Path(os.getenv("OPS_LOCAL_DIR", str(ROOT / "data/local")))
    logs = Path(os.getenv("OPS_STACK_LOG_DIR", str(ROOT / "logs")))
    local.mkdir(parents=True, exist_ok=True)
    logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "OPS_LOCAL_DIR": str(local),
            "OPS_EXECUTOR": "aegis",
            "OPS_AEGIS_ROOT": str(aegis),
            "OPS_MODEL_REGISTRY_DB": str(
                (args.aegis_db or local / "aegis/runs.sqlite").resolve().parent
                / "model-connections.sqlite"
            ),
            "HARNESS_SIDECAR_URL": f"http://127.0.0.1:{args.aegis_port}",
            "HARNESS_SIDECAR_TOKEN": secrets.token_urlsafe(32),
            "OPS_INTERNAL_TOKEN": secrets.token_urlsafe(32),
        }
    )
    side_env = env.copy()
    # Model credentials belong exclusively to the platform process.
    for name in list(side_env):
        if (
            re.search(r"(?:^|_)(?:API_KEY|LLM)(?:_|$)", name, re.I)
            or name.startswith(("OPS_POSTGRES_", "XY_PG_"))
            or name in {"OPS_STORAGE", "PGPASSWORD", "POSTGRES_PASSWORD"}
        ):
            side_env.pop(name, None)
    for name in (
        "OPS_MODEL_API_KEY",
        "BAILIAN_API_KEY",
        "DASHSCOPE_API_KEY",
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENROUTER_API_KEY",
        "API_KEY",
    ):
        side_env.pop(name, None)
    side_env.update(
        {
            "OPS_AEGIS_ROOT": str(aegis),
            "OPS_AEGIS_DB": str((args.aegis_db or local / "aegis/runs.sqlite").resolve()),
            "OPS_AEGIS_PORT": str(args.aegis_port),
            "OPS_PLATFORM_CALLBACK_URL": f"http://127.0.0.1:{args.platform_port}",
            "AEGIS_SERVICE_TOKEN": env["HARNESS_SIDECAR_TOKEN"],
            "AEGIS_SERVICE_TOKENS": "",
            "AEGIS_SERVICE_SUBJECT": "operations-primary",
            "AEGIS_REQUIRE_AUTH": "1",
        }
    )
    children = []
    handles = []
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    def launch(name, command, environment):
        out = (logs / (name + ".out.log")).open("ab")
        err = (logs / (name + ".err.log")).open("ab")
        handles.extend([out, err])
        process = subprocess.Popen(
            command, cwd=ROOT, env=environment, stdout=out, stderr=err, creationflags=flags
        )
        children.append(process)
        return process

    def stop(*_):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, stop)
    try:
        platform = launch(
            "stack-platform",
            [
                sys.executable,
                "-m",
                uvicorn_module,
                "operations.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(args.platform_port),
                "--log-level",
                "warning",
                "--no-access-log",
            ],
            env,
        )
        wait_live(
            f"http://127.0.0.1:{args.platform_port}/health/live",
            platform,
            deadline=80 if env.get("OPS_V6_SHADOW") else 30,
        )
        harness = launch(
            "stack-aegis",
            [
                str(harness_python),
                "-B",
                str(ROOT / "scripts/serve_aegis.py"),
            ],
            side_env,
        )
        wait_live(f"http://127.0.0.1:{args.platform_port}/health/ready", harness)
        platform_pid = httpx.get(
            f"http://127.0.0.1:{args.platform_port}/health/live",
            trust_env=False,
        ).json()["process_id"]
        harness_pid = httpx.get(
            f"http://127.0.0.1:{args.aegis_port}/platform/metadata",
            headers={"Authorization": "Bearer " + env["HARNESS_SIDECAR_TOKEN"]},
            trust_env=False,
        ).json()["process_id"]
        (local / "stack-processes.json").write_text(
            json.dumps(
                {
                    "supervisor": os.getpid(),
                    "platform": platform_pid,
                    "aegis": harness_pid,
                    "platform_launcher": platform.pid,
                    "aegis_launcher": harness.pid,
                    "platform_port": args.platform_port,
                    "aegis_port": args.aegis_port,
                    "aegis_source": str(aegis),
                    "aegis_database": side_env["OPS_AEGIS_DB"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            "Aegis primary stack ready on loopback ports",
            args.platform_port,
            args.aegis_port,
            flush=True,
        )
        while all(child.poll() is None for child in children):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for child in children:
            if child.poll() is None:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(child.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                else:
                    child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    main()
