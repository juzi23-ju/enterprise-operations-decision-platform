"""Authorized generic RAG using inherited pure ranking and pinned offline models.

Contract (P5A/P5B):
- ``search`` returns hits with citation metadata, an explicit ``abstain`` flag,
  ``abstain_reason`` / ``degraded_abstained``, ``degraded`` /
  ``fallback_reason`` when a missing local model falls back to lexical
  retrieval, and the actually executed ``strategy``.
- Degraded fallback is fail-closed for answers: BM25 raw scores drift with the
  corpus scale, so lexical fallback cannot provide a calibrated abstention
  threshold. Any degraded search therefore sets ``abstain=True``,
  ``degraded_abstained=True`` and ``abstain_reason="degraded_fallback"``; hits
  are still returned as evidence (never dropped), and callers can distinguish
  forced degraded abstention from normal low-confidence abstention. Recalling
  hits is unchanged (lexical ranking is not altered).
- Non-degraded abstention records ``abstain_reason`` as ``"no_hits"`` or
  ``"below_threshold"`` (``None`` when answerable).
- ``put`` rejects evaluation material by id *and* by title/body content.
- ``documents`` filters by tenant and role before any limit and fails loudly
  (``corpus_too_large``) instead of silently truncating authorized documents.
- Hits are evidence only: document bodies never change tool behavior.
"""

import json
import re
import threading
import time
from pathlib import Path

from app.knowledge.ranking import build_index, rank_index, rrf, tokenize, vector_rank
from operations.neural import NeuralBundle
from operations.security import Problem, reject_secrets, require_role
from operations.storage import digest, dump

ROOT = Path(__file__).resolve().parents[1]

# 弃答阈值（按实际执行策略）。已按 dev 扫描结果冻结（docs/vn2-rag-eval.json）。
# - lexical: 0.35 仅用于显式 lexical 且未降级的路径。BM25 原始分随语料规模漂移，
#   阈值 40 在小语料会全弃答（已回退），故降级路径不走该阈值，而是强制弃答
#   （abstain=True + degraded_abstained=True + abstain_reason="degraded_fallback"）。
# - hybrid: RRF top 分 0.032（dev 扫描推荐；单列表约 0.016 低于阈值，不单独作答）。
# - rerank: reranker 概率分 0.7（dev 扫描推荐）。
# - adaptive: 0.7 兜底（adaptive 实际解析为 lexical/rerank 后使用解析后策略阈值；
#   dev 扫描推荐 lexical 0.0 / rerank 0.7）。
ABSTAIN_THRESHOLDS = {
    "lexical": 0.35,  # BM25 raw score is corpus-scale dependent; see delivery doc
    "hybrid": 0.032,
    "rerank": 0.7,
    "adaptive": 0.7,
}

# Authorized-document cap. Exceeding it is an explicit 503, never silent loss.
DOCUMENT_LIMIT = 10000

# Evaluation material markers forbidden in document title/body (case-insensitive).
# The id regex below remains as a second, independent line of defense.
EVAL_CONTENT_MARKERS = re.compile(
    r"gold"
    r"|retrieval[\s_-]*quer(?:y|ies)"
    r"|abstention[\s_-]*quer(?:y|ies)"
    r"|eval[\s_-]*(?:demand|quer(?:y|ies)|set)"
    r"|sealed"
    r"|封存需求|金标|评测题|评测问题|评测用例|评测查询",
    re.I,
)


def _proposal_documents(query, documents):
    labels = re.findall(r"(?:提案编号|提案id|proposal_id)\s*[:：=]?\s*([a-z0-9_-]*)", query.lower())
    if not labels:
        return documents
    proposal = labels[0]
    identifiers = set(re.findall(r"[0-9a-f]{32}", query.lower()))
    if set(labels) != {proposal} or identifiers != {proposal}:
        return []
    matches = []
    for doc in documents:
        if not doc["id"].startswith("case_"):
            continue
        snapshot = re.search(r"^场景快照：(.+)$", doc["body"], re.MULTILINE)
        if snapshot:
            try:
                context = json.loads(snapshot[1])
            except ValueError:
                continue
            if isinstance(context, dict) and context.get("proposal_id") == proposal:
                matches.append(doc)
    return matches


def rewrite(query):
    normalized = query.strip()
    groups = {
        # Generic platform vocabulary.
        "自己批": "独立审批 自审",
        "权限": "认证 租户 角色",
        "跑不动": "预算 取消 时限",
        "查资料": "知识 检索 引用",
        "微调": "训练 LoRA 评测",
        "重复提交": "幂等",
        # Generic VN2 replenishment vocabulary (broad domain synonyms only;
        # never per-evaluation-question tuning).
        "补货": "补货 订货 补货策略 库存补货",
        "缺货": "缺货 缺货率 缺货比 有货 in_stock",
        "安全库存": "安全库存 安全系数 缓冲库存",
        "覆盖期": "覆盖期 覆盖周数 coverage",
        "持有成本": "持有成本 库存持有成本 holding cost",
        "丢单": "丢单 丢单成本 缺货成本 lost sales",
        "到货周期": "到货周期 提前期 lead time 在途",
        "提前期": "提前期 到货周期 lead time",
        "在途": "在途 在途库存 in_transit",
        "预测": "预测 需求预测 预测方法",
        "季节": "季节 季节性 季节权重",
    }
    expansions = [value for key, value in groups.items() if key in normalized]
    return " ".join([normalized, *expansions])


class Knowledge:
    def __init__(self, store, bundle_factory=None):
        self.store = store
        self._factory = bundle_factory or self._load_bundle
        self._bundle = None
        self._vectors = {}
        self._indexes = {}
        self._lock = threading.RLock()

    @staticmethod
    def _load_bundle():
        return NeuralBundle(
            ROOT / "data/models",
            ROOT / "data/manifest/d2-models.json",
            "zh",
            ROOT / "data/manifest/reranker-zh.json",
        )

    def put(self, actor, document):
        with self.store.connect(write=True) as db:
            return self._put(db, actor, document)

    def _put(self, db, actor, document):
        require_role(actor, "admin")
        reject_secrets(document.model_dump())
        if re.search(r"eval|benchmark|frozen|gold", document.id, re.I):
            raise Problem(422, "evaluation_material_forbidden")
        if EVAL_CONTENT_MARKERS.search(document.title) or EVAL_CONTENT_MARKERS.search(
            document.body
        ):
            raise Problem(422, "evaluation_material_forbidden")
        if not document.roles:
            raise Problem(422, "document_roles_required")
        signature = digest(document.model_dump())
        prior = db.execute(
            "SELECT version FROM documents WHERE tenant=? AND id=?", (actor.tenant, document.id)
        ).fetchone()
        version = (prior["version"] + 1) if prior else 1
        db.execute(
            "INSERT INTO documents(id,tenant,title,body,roles,origin,version,digest) "
            "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(tenant,id) DO UPDATE SET title=excluded.title,"
            "body=excluded.body,roles=excluded.roles,origin=excluded.origin,"
            "version=excluded.version,digest=excluded.digest",
            (
                document.id,
                actor.tenant,
                document.title,
                document.body,
                dump(document.roles),
                document.origin,
                version,
                signature,
            ),
        )
        self.store.audit(db, actor, "document_published", document.id, {"version": version})
        return {"id": document.id, "version": version, "digest": signature}

    def _retract(self, db, actor, document_id):
        require_role(actor, "admin")
        removed = db.execute(
            "DELETE FROM documents WHERE tenant=? AND id=?", (actor.tenant, document_id)
        ).rowcount
        if removed:
            self.store.audit(db, actor, "document_retracted", document_id)
        return {"id": document_id, "retracted": bool(removed)}

    def _invalidate_tenant(self, tenant):
        with self._lock:
            for scope in list(self._indexes):
                if scope[0] == tenant:
                    del self._indexes[scope]
            prefix = tenant + ":"
            for key in [key for key in self._vectors if key.startswith(prefix)]:
                self._vectors.pop(key, None)

    def retract(self, actor, document_id):
        """Idempotently retract a document and invalidate caches after commit."""
        with self.store.connect(write=True) as db:
            result = self._retract(db, actor, document_id)
        self._invalidate_tenant(actor.tenant)
        return result

    def documents(self, actor):
        # Push tenant + role prefilter into SQL, verify roles exactly in Python,
        # then enforce the bound. Authorized overflow is an explicit failure.
        role_pattern = f'%"{actor.role}"%'
        with self.store.connect() as db:
            rows = db.execute(
                "SELECT * FROM documents WHERE tenant=? AND roles LIKE ? ORDER BY id LIMIT ?",
                (actor.tenant, role_pattern, DOCUMENT_LIMIT + 1),
            ).fetchall()
        documents = []
        for row in rows:
            roles = json.loads(row["roles"])
            if actor.role not in roles:
                continue
            documents.append({**dict(row), "doc_key": row["id"]})
        if len(documents) > DOCUMENT_LIMIT:
            raise Problem(503, "corpus_too_large")
        for doc in documents:
            canonical = {key: doc[key] for key in ("id", "title", "body", "origin")}
            canonical["roles"] = json.loads(doc["roles"])
            if digest(canonical) != doc["digest"]:
                raise Problem(503, "document_integrity_failed")
        return documents

    def verify(self, actor, citation):
        try:
            identifier = citation["id"]
            version = citation["version"]
            signature = citation["digest"]
        except (KeyError, TypeError):
            return False
        return any(
            doc["id"] == identifier and doc["digest"] == signature and doc["version"] == version
            for doc in self.documents(actor)
        )

    def search(self, actor, query, strategy="lexical", top_k=3):
        if (
            strategy not in ("lexical", "hybrid", "rerank", "adaptive")
            or isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or not 1 <= top_k <= 10
        ):
            raise Problem(422, "invalid_search_options")
        reject_secrets(query)
        if not tokenize(query):
            raise Problem(422, "empty_search_terms")
        started = time.monotonic()
        documents = self.documents(actor)
        # Explicit proposal references narrow the authorized corpus before either ranker.
        documents = _proposal_documents(query, documents)
        rewritten = rewrite(query)
        # Never cache authorization or hits. Recheck the full corpus before reuse.
        scope = (actor.tenant, actor.role)
        revision = tuple((d["id"], d["version"], d["digest"]) for d in documents)
        with self._lock:
            cached = self._indexes.get(scope)
        if cached is None or cached[0] != revision:
            cached = (revision, build_index(documents))
            # Avoid retaining unusually large term dictionaries across requests.
            if (
                sum(len(d["body"]) + 2 * len(d["title"]) + len(d["id"]) for d in documents)
                <= 500_000
            ):
                with self._lock:
                    if len(self._indexes) >= 4 and scope not in self._indexes:
                        self._indexes.pop(next(iter(self._indexes)))
                    self._indexes[scope] = cached
        lexical = rank_index(rewritten, cached[1])
        selected = strategy
        if strategy == "adaptive":
            gap = (lexical[0][1] - lexical[1][1]) / lexical[0][1] if len(lexical) > 1 else 1.0
            selected = "lexical" if gap >= 0.4 else "rerank"
        ranking = lexical
        degraded = False
        fallback_reason = None
        if selected != "lexical" and documents:
            try:
                with self._lock:
                    if self._bundle is None:
                        self._bundle = self._factory()
                    bundle = self._bundle
                    key = digest([(d["id"], d["digest"], d["version"]) for d in documents])
                    key = actor.tenant + ":" + key
                    if key not in self._vectors:
                        if len(self._vectors) >= 16:
                            self._vectors.clear()
                        self._vectors[key] = bundle.embed_documents(
                            [doc["title"] + "\n" + doc["body"] for doc in documents]
                        )
                    vectors = self._vectors[key]
                    with bundle.slot():
                        vector = bundle.embed_query(rewritten)
                        dense = vector_rank(
                            vector,
                            [
                                {**doc, "embedding": embedding}
                                for doc, embedding in zip(documents, vectors, strict=True)
                            ],
                        )
                        ranking = rrf(lexical, dense)
                        if selected == "rerank":
                            by_id = {doc["id"]: doc for doc in documents}
                            ranking = bundle.rerank(
                                rewritten, [by_id[identifier] for identifier, _ in ranking[:10]]
                            )
            except Exception as exc:
                # Explicit, visible degradation: keep serving lexical evidence
                # instead of failing with 503, and report why. Never silent.
                degraded = True
                fallback_reason = (str(exc).strip() or type(exc).__name__)[:200]
                selected = "lexical"
                ranking = lexical
        by_id = {doc["id"]: doc for doc in documents}
        hits = []
        for identifier, score in ranking[:top_k]:
            doc = by_id[identifier]
            hits.append(
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "body": doc["body"],
                    "origin": doc["origin"],
                    "version": doc["version"],
                    "digest": doc["digest"],
                    "score": round(score, 6),
                    "citation": {
                        "id": doc["id"],
                        "version": doc["version"],
                        "digest": doc["digest"],
                    },
                }
            )
        threshold = ABSTAIN_THRESHOLDS.get(selected, ABSTAIN_THRESHOLDS["adaptive"])
        # P5B: degraded lexical fallback has no calibrated threshold (raw BM25
        # scores drift with corpus size). Force abstention with explicit
        # degraded semantics while keeping lexical hits as evidence so callers
        # can still inspect/recall them and cannot mistake the response for a
        # normal confident answer.
        if degraded:
            abstain = True
            abstain_reason = "degraded_fallback"
        elif not hits:
            abstain = True
            abstain_reason = "no_hits"
        elif hits[0]["score"] < threshold:
            abstain = True
            abstain_reason = "below_threshold"
        else:
            abstain = False
            abstain_reason = None
        return {
            "query": query,
            "rewritten_query": rewritten,
            "requested_strategy": strategy,
            "strategy": selected,
            "degraded": degraded,
            "fallback_reason": fallback_reason,
            "hits": hits,
            "evidence_only": True,
            "abstain": abstain,
            "abstain_reason": abstain_reason,
            "degraded_abstained": bool(degraded and abstain),
            "abstain_threshold": threshold,
            "latency_ms": round((time.monotonic() - started) * 1000, 2),
        }
