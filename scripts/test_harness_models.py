"""Exercise the original Harness registry through the isolated metadata bridge; no cloud call."""

import argparse
import json
import os
import sqlite3
import tempfile
from pathlib import Path

from operations.model_connections import bridge
from operations.security import Problem

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aegis-root", type=Path, required=True)
    args = parser.parse_args()
    os.environ["OPS_AEGIS_ROOT"] = str(args.aegis_root)
    os.environ["BAILIAN_API_KEY"] = "synthetic-registry-secret"
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=logs) as folder:
        os.environ["OPS_MODEL_REGISTRY_DB"] = str(Path(folder) / "models.sqlite")
        config = {
            "name": "合成 1214",
            "model": "deepseek-v4.1-flash-1214",
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "api_key_source": "env",
            "api_key_env": "BAILIAN_API_KEY",
        }
        owner = "a" * 64
        saved = bridge("save", owner, config)
        assert saved["has_key"] is True and "api_key" not in saved
        assert saved["model"] == config["model"]
        assert saved["name"] == "合成 1214"
        saved = bridge("save", owner, {**config, "id": saved["id"], "name": "中文编辑 1214"})
        assert saved["name"] == "中文编辑 1214"
        assert bridge("get", owner, {"id": saved["id"]})["id"] == saved["id"]
        listed = bridge("list", owner)
        assert len(listed["connections"]) == 1
        assert any(v["name"] == "BAILIAN_API_KEY" for v in listed["env_variables"])
        for action, target, payload, status in [
            ("get", "b" * 64, {"id": saved["id"]}, 404),
            ("save", owner, {**config, "base_url": "https://evil.invalid"}, 422),
            ("save", owner, {**config, "api_key": "never-store-me"}, 422),
        ]:
            try:
                bridge(action, target, payload)
            except Problem as exc:
                assert exc.status == status
            else:
                raise AssertionError("Invalid model configuration accepted")
        with sqlite3.connect(os.environ["OPS_MODEL_REGISTRY_DB"]) as db:
            payload = db.execute("SELECT payload FROM console_objects").fetchone()[0]
        db.close()
        assert "synthetic-registry-secret" not in payload and "never-store-me" not in payload
        assert json.loads(payload)["api_key"] == ""
    print(
        "Original Harness model registry passed: save/get/list, tenant isolation, "
        "endpoint binding, no stored key"
    )


if __name__ == "__main__":
    main()
