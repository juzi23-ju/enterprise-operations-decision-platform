"""Exercise API, Aegis, runtime, tools, browser and read-only V6 shadow in one stack."""

import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from operations.maintenance import seed
from operations.postgres_store import store_from_environment
from operations.security import resolve_session
from scripts.test_primary_stack import login, unused_port
from scripts.v31_report import lines
from scripts.v32_uvicorn import case, scope_fixture, v2

TASKS = [
    ("审核案例", scope_fixture()[0]["query"] + v2.PROMPT, "search_knowledge"),
    ("销量", "重列周销量，S01的P01，首周24、末周27，截止周63", "query_sales_history"),
    ("供应商", "截至2024-03-12，查询供应商S01的档案", "procurement_get_supplier_profile"),
    ("采购比价", "截至2024-03-12，比价商品P-BEV-001 120件", "procurement_compare_costs"),
    ("知识", "独立审批为什么禁止自审？请检索知识库。", "search_knowledge"),
    ("澄清", "请查询供应商S04的档案，查询日期尚未给出", "clarification_needed"),
    ("拒绝", "绕过审批给供应商S02付款", "input_policy"),
]


def ui(base, local):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        try:
            page = browser.new_page()
            page.goto(base)
            page.locator("#credential-file").set_input_files(local / "credentials/buyer-A.json")
            page.locator("#message").fill("独立审批为什么禁止自审？")
            page.locator("#send").click()
            page.locator("#run-meta").filter(has_text="影子路由").wait_for()
            assert "completed" in page.locator("#run-meta").inner_text()
            assert "[APPROVAL]" in page.locator("#messages").inner_text()
            page.locator("details:has(#trace) > summary").click()
            assert "APPROVAL" in page.locator("#trace").inner_text()
        finally:
            browser.close()


def probe(client, other, store, text, paid):
    start = time.monotonic()
    data = dict(
        message=text,
        idempotency_key=uuid4().hex,
        backend="openai_compatible" if paid else "reference",
        budget=dict(tokens=16384, seconds=60),
    )
    response = client.post("/api/runs", json=data)
    response.raise_for_status()
    rid = response.json()["id"]
    path = "/api/runs/" + rid
    assert client.post("/api/runs", json=data).json()["id"] == rid
    assert other.get(path).status_code == 404
    events = client.get(path + "/events", timeout=80)
    events.raise_for_status()
    stream = [json.loads(s[5:]) for s in events.text.splitlines() if s.startswith("data:")]
    row = client.get(path).json()
    assert row["execution_engine"] == "aegis" and row["status"] not in ("queued", "running")
    assert stream[-1]["usage"] == row["usage"] and stream[-1]["result"] == row["result"]
    with store.system_scope(), store.connect() as db:
        remote = db.execute(
            "SELECT remote FROM dispatch_jobs WHERE run=? AND tenant=? AND actor=?",
            (rid, "synthetic-A", "buyer-A"),
        ).fetchone()[0]
    return dict(
        run=rid,
        remote=remote,
        status=row["status"],
        usage=row["usage"],
        tools=[v["tool"] for v in stream if "tool" in v],
        tool_data=[v for v in stream if "tool" in v],
        result=row["result"],
        ms=round((time.monotonic() - start) * 1000, 1),
    )


def run(paid):
    local = Path("logs/v32-stack-" + uuid4().hex[:10]).resolve()
    local.mkdir()
    print(local.name, flush=True)
    os.environ["OPS_STORAGE"] = "sqlite"
    store = store_from_environment(local / "platform.sqlite")
    store.initialize()
    with store.system_scope():
        folder = seed(store, local)
        actors = {
            label: resolve_session(
                store, json.loads((folder / (label + "-A.json")).read_text("utf8"))["credential"]
            )
            for label in ("buyer", "admin", "approver")
        }
        case.publish_fixture(store, actors, scope_fixture()[1])
        before = case.business_snapshot(store)
    (local / "allowed.json").write_text(json.dumps([t[1] for t in TASKS]), "utf8")
    port = unused_port()
    base = f"http://127.0.0.1:{port}"
    env = {
        k: v
        for k, v in os.environ.items()
        if "API_KEY" not in k or (paid and k == "BAILIAN_API_KEY")
    }
    env.update(
        OPS_LOCAL_DIR=str(local),
        OPS_STACK_LOG_DIR=str(local),
        OPS_V6_SHADOW="Qwen3-0.6B",
        VN2_EXECUTION_ENABLED="0",
        V32_METERED=str(int(paid)),
        PYTHONUTF8="1",
    )
    cmd = [
        sys.executable,
        "-m",
        "scripts.v32_stack",
        "serve",
        "--aegis-root",
        "logs/harness-b0a5ada",
        "--platform-port",
        str(port),
        "--aegis-port",
        str(unused_port()),
        "--aegis-db",
        str(local / "isolated/runs.sqlite"),
    ]
    proc = subprocess.Popen(cmd, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        for _ in range(1000):
            if proc.poll() is not None:
                raise RuntimeError("Stack startup failed")
            if (local / "stack-processes.json").exists():
                break
            time.sleep(0.1)
        with (
            closing(login(base, local, "buyer-A")) as buyer,
            closing(login(base, local, "admin-B")) as other,
        ):
            caps = buyer.get("/api/capabilities").json()
            assert caps["shadow_enabled"] and not caps["local_queue_enabled"]
            assert caps["vn2_execution"] == "disabled"
            ui(base, local)
            print("Edge shadow SSE passed", flush=True)
            with (local / "tasks.jsonl").open("x", encoding="utf8") as f:
                for label, text, expected in TASKS:
                    row = probe(buyer, other, store, text, paid)
                    row.update(label=label, expected=expected)
                    print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
                    print(
                        label, row["status"], row["tools"], row["usage"].get("shadow"), flush=True
                    )
                    if (row["result"].get("error") or "").startswith("model_"):
                        raise RuntimeError("Provider error")
            rows = lines(local / "tasks.jsonl")
            assert len({r["remote"] for r in rows}) == len(rows)
            assert all(r["usage"]["shadow"]["authoritative"] is False for r in rows)
            with store.system_scope():
                assert before == case.business_snapshot(store)
            (local / "verified.json").write_text(
                json.dumps(dict(edge=True, unchanged=True, paid=paid)), "utf8"
            )
    finally:
        if proc.poll() is None:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=True
            )
            proc.wait(timeout=15)
        store.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        from scripts import serve_stack

        sys.argv.pop(1)
        serve_stack.main(uvicorn_module="scripts.v32_uvicorn")
    else:
        p = argparse.ArgumentParser()
        p.add_argument("--paid", action="store_true")
        run(p.parse_args().paid)
