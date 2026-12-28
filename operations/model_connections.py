"""Permission adapter for the original Harness model-connection registry."""

import json
import os
import subprocess
import time
from pathlib import Path

from operations.security import Problem, reject_secrets, require_role
from operations.storage import digest, dump

ROOT = Path(__file__).resolve().parents[1]


def bridge(action, owner, payload=None):
    root = Path(os.getenv("OPS_AEGIS_ROOT", ""))
    python = root / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    if (
        not os.getenv("OPS_AEGIS_ROOT")
        or not python.is_file()
        or not os.getenv("OPS_MODEL_REGISTRY_DB")
    ):
        raise Problem(503, "harness_model_registry_not_configured")
    try:
        environment = os.environ.copy()
        for name in (
            "HARNESS_SIDECAR_TOKEN",
            "OPS_INTERNAL_TOKEN",
            "AEGIS_SERVICE_TOKEN",
            "AEGIS_SERVICE_TOKENS",
        ):
            environment.pop(name, None)
        result = subprocess.run(
            [str(python), "-B", str(ROOT / "scripts/harness_model_bridge.py")],
            input=dump({"action": action, "owner": owner, "payload": payload or {}}),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
            env=environment,
            cwd=ROOT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if result.returncode or len(result.stdout) > 1024 * 1024:
            raise ValueError()
        value = json.loads(result.stdout)
        if value.get("error"):
            code = value["error"]
            if code not in {
                "model_connection_not_found",
                "invalid_model_connection",
                "model_registry_failed",
            }:
                code = "model_registry_failed"
            raise Problem(
                404
                if code == "model_connection_not_found"
                else 422
                if code == "invalid_model_connection"
                else 503,
                code,
            )
        return value["result"]
    except Problem:
        raise
    except Exception:
        raise Problem(503, "harness_model_registry_unavailable") from None


def owner(actor):
    return digest({"scope": "operations-models-v1", "tenant": actor.tenant})


def listing(store, actor):
    result = bridge("list", owner(actor))
    with store.connect() as db:
        binding = db.execute(
            "SELECT connection_id,default_backend FROM model_bindings WHERE tenant=?",
            (actor.tenant,),
        ).fetchone()
    return {
        **result,
        "source": "aegis_console",
        "default_connection_id": binding["connection_id"] if binding else None,
        "default_backend": binding["default_backend"] if binding else "reference",
    }


def save(store, actor, config):
    require_role(actor, "admin")
    # Metadata only: accepting a raw key is forbidden by the outer strict schema.
    reject_secrets(config.name)
    reject_secrets(config.model)
    value = bridge("save", owner(actor), config.model_dump(exclude_none=True))
    with store.connect(write=True) as db:
        store.audit(db, actor, "model_connection_saved", value["id"])
    return value


def bind(store, actor, config):
    require_role(actor, "admin")
    if config.connection_id:
        value = bridge("get", owner(actor), {"id": config.connection_id})
        if config.default_backend == "openai_compatible" and not value.get("has_key"):
            raise Problem(503, "model_not_configured")
    elif config.default_backend != "reference":
        raise Problem(422, "model_connection_required")
    with store.connect(write=True) as db:
        db.execute(
            "INSERT INTO model_bindings VALUES(?,?,?,?) ON CONFLICT(tenant) DO UPDATE SET "
            "connection_id=excluded.connection_id,default_backend=excluded.default_backend,"
            "updated=excluded.updated",
            (actor.tenant, config.connection_id, config.default_backend, time.time()),
        )
        store.audit(db, actor, "model_binding_updated", config.connection_id or "reference")
    return {
        "default_connection_id": config.connection_id,
        "default_backend": config.default_backend,
    }


def snapshot(db, actor, connection_id=None):
    if not connection_id:
        binding = db.execute(
            "SELECT connection_id FROM model_bindings WHERE tenant=?", (actor.tenant,)
        ).fetchone()
        connection_id = binding["connection_id"] if binding else None
    if not connection_id:
        return None  # Existing explicitly environment-configured provider remains supported.
    value = bridge("get", owner(actor), {"id": connection_id})
    if not value.get("has_key"):
        raise Problem(503, "model_not_configured")
    return {
        key: value[key]
        for key in ("id", "name", "model", "base_url", "api_key_source", "api_key_env")
    }


def probe(store, actor, connection_id):
    require_role(actor, "admin")
    value = bridge("test", owner(actor), {"id": connection_id})
    with store.connect(write=True) as db:
        store.audit(
            db, actor, "model_connection_tested", connection_id, {"ok": bool(value.get("ok"))}
        )
    return value
