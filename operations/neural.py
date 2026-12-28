"""Pinned, offline ONNX inference. No request-time downloads or remote code."""

import hashlib
import json
import os
import threading
from contextlib import contextmanager
from pathlib import Path

from operations.storage import digest as canonical_hash

ROOT = Path(__file__).resolve().parents[1]


class ModelUnavailable(RuntimeError):
    pass


def checked_manifest(root, manifest_path):
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        for row in manifest["files"]:
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise ModelUnavailable("Local retrieval artifact is missing or outside model root")
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != row["sha256"]:
                raise ModelUnavailable("Local retrieval artifact checksum mismatch")
        return manifest
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ModelUnavailable("Pinned retrieval model manifest is unavailable") from exc


_THREADS_MIN = 1
_THREADS_MAX = 16
RERANKER_CHOICES = ("multibert", "zh")
DEFAULT_RERANKER_MANIFEST = ROOT / "data/manifest/reranker-zh.json"


def _env_threads(name, default):
    raw = os.getenv(name)
    try:
        value = int(raw) if raw is not None else default
    except ValueError:
        value = default
    return max(_THREADS_MIN, min(_THREADS_MAX, value))


def _token_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    return None


class NeuralBundle:
    """Pinned local ONNX bundle (embedding + reranker) on CPU.

    Reranker threads come from ``RAG_RERANK_THREADS`` (default 8, clamped to
    1..16) and embedding threads from ``RAG_EMBED_THREADS`` (default 4, clamped
    to 1..16); invalid values fall back to the defaults. CPU reranking of ~20
    candidates takes roughly 3-11s per warm query depending on threads (e.g.
    ~11s at 2 threads, ~4s at 8-16 on a 24-logical-core host); more threads cut
    wall latency up to a point, but oversubscribing cores adds contention and
    memory pressure, so keep the count well below the core count.

    Two rerankers are selectable via ``RAG_RERANKER``:

    - ``multibert`` (legacy, explicit opt-in): ``ms-marco-MultiBERT-L-12``
      from the main ``d2-models.json`` manifest, validated by that manifest.
    - ``zh``: ``BAAI/bge-reranker-base`` int8 from the separate manifest given
      by ``RAG_RERANKER_MANIFEST_PATH`` (default
      ``data/manifest/reranker-zh.json``); the embedding fingerprint still
      covers only the main manifest, so the published vectors stay valid.

    ``reranker_name`` reports the reranker actually loaded. ``reranker_bytes``
    is the summed byte size of the reranker's manifest files (for ``zh`` all
    files in the independent manifest; for ``multibert`` the main-manifest
    rows whose path starts with ``reranker/``).
    """

    def __init__(self, root, manifest_path, reranker="zh", reranker_manifest_path=None):
        root = Path(root)
        manifest = checked_manifest(root, manifest_path)
        if manifest["embedding"]["name"] != "BAAI/bge-small-zh-v1.5":
            raise ModelUnavailable("Unsupported embedding model")
        if reranker not in RERANKER_CHOICES:
            raise ModelUnavailable("Unsupported reranker")
        self.reranker_choice = reranker
        if reranker == "zh":
            if reranker_manifest_path is None:
                reranker_manifest_path = DEFAULT_RERANKER_MANIFEST
            reranker_manifest = checked_manifest(root, reranker_manifest_path)
            if reranker_manifest["name"] != "BAAI/bge-reranker-base":
                raise ModelUnavailable("Unsupported reranker")
            self.reranker_name = reranker_manifest["name"]
            self.reranker_bytes = sum(row["bytes"] for row in reranker_manifest["files"])
            reranker_dir = root / "reranker-zh/bge-reranker-base"
            reranker_onnx = reranker_dir / "onnx/model_int8.onnx"
        else:
            if manifest["reranker"]["name"] != "ms-marco-MultiBERT-L-12":
                raise ModelUnavailable("Unsupported reranker")
            self.reranker_name = manifest["reranker"]["name"]
            self.reranker_bytes = sum(
                row["bytes"] for row in manifest["files"] if row["path"].startswith("reranker/")
            )
            reranker_dir = root / "reranker/ms-marco-MultiBERT-L-12"
            reranker_onnx = reranker_dir / "flashrank-MultiBERT-L12_Q.onnx"
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        try:
            import numpy as np
            import onnxruntime as ort
            from fastembed import TextEmbedding
            from tokenizers import AddedToken, Tokenizer
        except ImportError as exc:
            raise ModelUnavailable(
                "Install the retrieval dependency group to use neural search"
            ) from exc
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        self.np = np
        self.fingerprint = canonical_hash(manifest)
        self.manifest = manifest
        self._slot = threading.BoundedSemaphore(1)
        self.embedding = TextEmbedding(
            model_name="BAAI/bge-small-zh-v1.5",
            threads=_env_threads("RAG_EMBED_THREADS", 4),
            cuda=False,
            cache_dir=str(root),
            specific_model_path=str(root / "embedding"),
            local_files_only=True,
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = _env_threads("RAG_RERANK_THREADS", 8)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(reranker_onnx),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        config = json.loads((reranker_dir / "config.json").read_text(encoding="utf-8"))
        tokenizer_config = json.loads(
            (reranker_dir / "tokenizer_config.json").read_text(encoding="utf-8")
        )
        special = json.loads((reranker_dir / "special_tokens_map.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(reranker_dir / "tokenizer.json"))
        self._configure_tokenizer(AddedToken, config, tokenizer_config, special)

    def _configure_tokenizer(self, AddedToken, config, tokenizer_config, special):
        """Truncate to min(model_max_length or 512, 256) with tolerant padding defaults.

        BERT-style configs carry ``model_max_length``, ``pad_token`` and
        ``pad_token_id``; XLM-R style configs may omit them, so fall back to
        512 for max length, the pad token from tokenizer_config / special map /
        ``"<pad>"``, and the pad id from config / the tokenizer vocabulary for
        that pad token / 0.
        """
        max_length = tokenizer_config.get("model_max_length")
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
            max_length = 512
        self.tokenizer.enable_truncation(max_length=min(max_length, 256))
        pad_token = _token_text(tokenizer_config.get("pad_token"))
        if pad_token is None:
            pad_token = _token_text(special.get("pad_token"))
        if pad_token is None:
            pad_token = "<pad>"
        pad_id = config.get("pad_token_id")
        if isinstance(pad_id, bool) or not isinstance(pad_id, int):
            pad_id = self.tokenizer.token_to_id(pad_token)
        if pad_id is None:
            pad_id = 0
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)
        for token in special.values():
            self.tokenizer.add_special_tokens(
                [token if isinstance(token, str) else AddedToken(**token)]
            )

    @contextmanager
    def slot(self):
        if not self._slot.acquire(timeout=5):
            raise ModelUnavailable("Local neural inference is busy; retry or select lexical")
        try:
            yield
        finally:
            self._slot.release()

    def embed_documents(self, texts):
        with self.slot():
            return [vector.tolist() for vector in self.embedding.embed(texts, batch_size=16)]

    def embed_query(self, query):
        return next(self.embedding.query_embed(query)).tolist()

    def rerank(self, query, documents):
        if not documents:
            return []
        encoded = self.tokenizer.encode_batch(
            [(query, f"{doc['title']}\n{doc['body']}") for doc in documents]
        )
        arrays = {
            "input_ids": self.np.array([row.ids for row in encoded], dtype=self.np.int64),
            "attention_mask": self.np.array(
                [row.attention_mask for row in encoded], dtype=self.np.int64
            ),
            "token_type_ids": self.np.array([row.type_ids for row in encoded], dtype=self.np.int64),
        }
        inputs = {node.name: arrays[node.name] for node in self.session.get_inputs()}
        logits = self.session.run(None, inputs)[0]
        if logits.ndim == 1 or logits.shape[-1] == 1:
            scores = logits.reshape(-1)
        else:
            shifted = logits - logits.max(axis=-1, keepdims=True)
            weights = self.np.exp(shifted)
            scores = weights[:, 1] / weights.sum(axis=-1)
        if len(scores) != len(documents) or not self.np.isfinite(scores).all():
            raise ModelUnavailable("Reranker produced invalid scores")
        return sorted(
            [(doc["id"], float(score)) for doc, score in zip(documents, scores, strict=True)],
            key=lambda row: (-row[1], row[0]),
        )
