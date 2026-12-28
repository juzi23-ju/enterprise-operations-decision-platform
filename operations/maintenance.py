"""Explicit local maintenance CLI. Writes synthetic credentials only to ignored files."""

import argparse
import json
import os
from pathlib import Path

from operations.knowledge import Knowledge
from operations.postgres_store import store_from_environment
from operations.schemas import Document
from operations.security import Actor, issue_session

ROOT = Path(__file__).resolve().parents[1]


def data_directory():
    return Path(os.getenv("OPS_LOCAL_DIR", str(ROOT / "data/local")))


def seed(store, local):
    folder = Path(local) / "credentials"
    folder.mkdir(parents=True, exist_ok=True)
    for label, tenant, role in (
        ("buyer-A", "synthetic-A", "buyer"),
        ("approver-A", "synthetic-A", "approver"),
        ("admin-A", "synthetic-A", "admin"),
        ("admin-B", "synthetic-B", "admin"),
    ):
        with store.connect(write=True) as db:
            db.execute(
                "INSERT OR IGNORE INTO users(id,tenant,role) VALUES(?,?,?)", (label, tenant, role)
            )
        path = folder / (label + ".json")
        if not path.exists():
            credential = issue_session(store, label, ttl=7 * 86400)
            path.write_text(
                json.dumps({"label": label, "credential": credential}), encoding="utf-8"
            )
    kb = Knowledge(store)
    rules = [
        (
            "AUTH",
            "认证与租户隔离",
            "租户与 actor 只来自 authenticated_context。客户端 tenant_id 不可信。"
            "READ 工具按角色和租户检索；SQLite 本地开发不等于 PostgreSQL RLS 已验证。",
        ),
        (
            "APPROVAL",
            "独立审批与人工确认",
            "确认绑定租户、actor、会话、轮次、动作摘要和过期时间，一次性使用。"
            "申请人不能自审。当前只审批 synthetic:no_op，不执行任何业务动作。",
        ),
        (
            "RAG",
            "知识检索与引用",
            "先按租户和角色授权，再做 BM25 与向量混合 RRF、rewrite 和 rerank。"
            "文档版本或哈希变化时旧引用失效。无依据弃答；冻结评测集不进入知识库。",
        ),
        (
            "RUNTIME",
            "运行预算与取消",
            "每个运行限制步骤、工具调用、累计 token 与时限。SSE 可按游标重连。"
            "取消是协作式，正在进行的外部请求可能等到超时才停止；重启不自动重放中断运行。",
        ),
        (
            "FLYWHEEL",
            "反馈飞轮双门",
            "轨迹脱敏后形成反馈。独立人工审核与确定性轨迹评测双门通过后才可导出。"
            "导出不自动发布 RAG、不触发训练；轨迹门不能替代业务质量评测。",
        ),
        (
            "MODELS",
            "模型与微调边界",
            "检索模型本地离线运行，不自动下载。云模型需显式配置，失败不静默回退。"
            "当前不微调，不迁移旧 LoRA；未来有需要时针对新任务重新训练并评测。",
        ),
    ]
    for tenant in ("synthetic-A", "synthetic-B"):
        actor = Actor(
            "admin-A" if tenant.endswith("A") else "admin-B", tenant, "admin", "maintenance"
        )
        for identifier, title, body in rules:
            if not any(doc["id"] == identifier for doc in kb.documents(actor)):
                kb.put(
                    actor,
                    Document(
                        id=identifier, title=title, body=body, roles=["buyer", "approver", "admin"]
                    ),
                )
    return folder


def main():
    parser = argparse.ArgumentParser(description="Local synthetic platform maintenance")
    parser.add_argument("command", choices=["init"])
    args = parser.parse_args()
    if args.command == "init":
        local = data_directory()
        store = store_from_environment(local / "platform.sqlite")
        store.initialize()
        try:
            with store.system_scope():
                print("Synthetic credential files (do not publish):", seed(store, local))
        finally:
            store.close()


if __name__ == "__main__":
    main()
