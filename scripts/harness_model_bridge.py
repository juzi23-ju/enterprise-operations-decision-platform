"""Use the original Harness console module in its own interpreter. JSON metadata only."""

import json
import os
import sys
from pathlib import Path


def execute(request):
    root = Path(os.environ["OPS_AEGIS_ROOT"]).resolve()
    sys.path.insert(0, str(root))
    from aegis_agent.service.console import (
        ConsoleRegistry,
        ModelConfig,
        bound_model_key_endpoint,
        discover_model_key_variables,
        resolve_model_key,
        run_model_connection_test,
    )
    from aegis_agent.service.store import SQLiteRunStore

    owner = request["owner"]
    if (
        not isinstance(owner, str)
        or len(owner) != 64
        or any(c not in "0123456789abcdef" for c in owner)
    ):
        raise ValueError()
    action, payload = request["action"], request.get("payload", {})
    store = SQLiteRunStore(os.environ["OPS_MODEL_REGISTRY_DB"])
    try:
        registry = ConsoleRegistry(store)
        if action == "list":
            return {
                "connections": [registry.public(v) for v in registry.list(owner, "models")],
                "env_variables": discover_model_key_variables(),
            }
        if action == "save":
            allowed = {"id", "name", "model", "base_url", "api_key_source", "api_key_env"}
            if set(payload) - allowed or payload.get("api_key_source") != "env":
                raise ValueError()
            value = ModelConfig(**payload).model_dump()
            value["base_url"] = bound_model_key_endpoint(value["api_key_env"], value["base_url"])
            value["api_key"] = ""
            object_id = payload.get("id")
            if object_id:
                registry.get(owner, "models", object_id)
            return registry.public(registry.put(owner, "models", value, object_id))
        value = registry.get(owner, "models", payload["id"])
        if value.get("api_key_source") != "env" or value.get("api_key"):
            raise ValueError()
        if action == "get":
            # The original resolver enforces environment-key/endpoint binding.
            resolve_model_key(value)
            return registry.public(value)
        if action == "test":
            return run_model_connection_test(
                value["base_url"], value["model"], resolve_model_key(value)
            )
        raise ValueError()
    finally:
        store.close()


if __name__ == "__main__":
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        request = json.loads(sys.stdin.read(32768))
        response = {"result": execute(request)}
    except KeyError:
        response = {"error": "model_connection_not_found"}
    except ValueError:
        response = {"error": "invalid_model_connection"}
    except Exception:
        response = {"error": "model_registry_failed"}
    print(json.dumps(response, ensure_ascii=True))
