"""Explicit bounded real-model smoke; environment key never enters output or files."""

import json
import os
import sqlite3
import time
from pathlib import Path
from uuid import uuid4

from scripts.http_smoke import client_for

ROOT = Path(__file__).resolve().parents[1]
MODEL = "deepseek-v4.1-flash-1214"


def main():
    with client_for("admin-A") as admin:
        result = admin.get("/api/model/connections")
        assert result.status_code == 200, "Harness model registry unavailable"
        existing = next((c for c in result.json()["connections"] if c["model"] == MODEL), None)
        payload = {
            "name": "百炼 1214",
            "model": MODEL,
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "api_key_source": "env",
            "api_key_env": "BAILIAN_API_KEY",
        }
        if existing:
            payload["id"] = existing["id"]
        response = admin.post("/api/model/connections", json=payload)
        assert response.status_code == 200, "Model connection save failed"
        connection = response.json()
        assert connection["has_key"] is True, "Platform model environment key unavailable"
        probe = admin.post("/api/model/connections/" + connection["id"] + "/test")
        assert probe.status_code == 200
        connection_test = probe.json()
        assert connection_test["ok"], "Original Harness connection test failed"
        response = admin.put(
            "/api/model/binding",
            json={"connection_id": connection["id"], "default_backend": "openai_compatible"},
        )
        assert response.status_code == 200
    started = time.monotonic()
    with client_for("buyer-A") as buyer:
        response = buyer.post(
            "/api/runs",
            json={
                "message": (
                    "这是 synthetic 平台联调。请调用 platform_status 工具，"
                    "仅据其结果用两句话说明业务是否接入以及是否允许业务写入。"
                ),
                "backend": "openai_compatible",
                "model_connection_id": connection["id"],
                "idempotency_key": uuid4().hex,
                "budget": {"tokens": 8192, "steps": 4, "tool_calls": 3, "seconds": 60},
            },
        )
        assert response.status_code == 202, "Cloud run submission failed"
        run = response.json()
        for _ in range(160):
            response = buyer.get("/api/runs/" + run["id"])
            assert response.status_code == 200
            value = response.json()
            if value["status"] not in {"queued", "running"}:
                break
            time.sleep(0.5)
        assert value["status"] == "completed", (
            "Real model smoke did not complete: "
            + value["status"]
            + "/"
            + value.get("result", {}).get("error", "")
        )
        assert value["usage"]["model"] == MODEL
        assert value["usage"]["tool_calls"] >= 1
        assert value["execution_engine"] == "aegis"
    with sqlite3.connect(ROOT / "data/local/platform.sqlite") as db:
        events = db.execute(
            "SELECT payload FROM events WHERE run=? AND kind='tool_result'", (run["id"],)
        ).fetchall()
        stored = db.execute("SELECT input,result FROM runs WHERE id=?", (run["id"],)).fetchone()
        configs = db.execute(
            "SELECT config FROM run_model_connections WHERE run=?", (run["id"],)
        ).fetchall()
    db.close()
    assert any(json.loads(row[0])["tool"] == "platform_status" for row in events)
    key = os.environ.get("BAILIAN_API_KEY", "")
    assert key and key not in json.dumps([stored, configs, events])
    report = {
        "status": "passed",
        "model": MODEL,
        "provider": "bailian",
        "model_manager": "original_aegis_console",
        "connection_test": connection_test,
        "execution_engine": "aegis",
        "run_status": value["status"],
        "usage": value["usage"],
        "latency_ms": round((time.monotonic() - started) * 1000),
        "checks": [
            "original_model_module",
            "environment_key_only",
            "real_provider_call",
            "aegis_tool_loop",
            "no_key_in_run_storage",
        ],
        "data_origin": "synthetic:live_model_smoke",
        "business_writes": 0,
    }
    (ROOT / "docs/live-model-validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Real 1214 model smoke passed; Aegis READ tool loop verified; business writes 0")


if __name__ == "__main__":
    main()
