"""Metric and candidate-pool tests for the offline RAG ablation."""

import pytest

from scripts.eval_rag_ablation import project_pool, query_metrics


def test_binary_rank_metrics_with_missing_and_two_relevant():
    result = query_metrics(["x", "a", "b", "c"], {"a", "b", "z"}, 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["mrr"] == pytest.approx(1 / 2)
    assert result["hit"] == 1
    assert 0 < result["ndcg"] < 1


def test_short_empty_and_duplicate_ranking():
    assert query_metrics([], {"a"}, 5) == dict(recall=0, precision=0, mrr=0, hit=0, ndcg=0)
    assert query_metrics(["a", "a"], {"a"}, 5)["precision"] == pytest.approx(1 / 5)


def test_pool_restricts_before_sorting():
    ranking = [("a", 0.1), ("b", 0.2), ("c", 0.3)]
    reranked = [("c", 0.9), ("b", 0.8), ("a", 0.7)]
    assert project_pool(ranking, reranked, 2) == [("b", 0.8), ("a", 0.7)]


def test_direct_pool_measurement_invokes_model_for_each_candidate_set():
    from contextlib import nullcontext

    from app.knowledge.ranking import build_index
    from scripts.eval_rag_ablation import score_text

    class Bundle:
        def __init__(self):
            self.calls = []

        def slot(self):
            return nullcontext()

        def embed_query(self, query):
            return [1.0, 0.0]

        def rerank(self, query, documents):
            self.calls.append(len(documents))
            return [(doc["id"], 1.0) for doc in reversed(documents)]

    bundle = Bundle()
    docs = [
        {"doc_key": doc_id, "id": doc_id, "title": "test", "body": "test"}
        for doc_id in ("a", "b", "c")
    ]
    vectors = {doc["id"]: [1.0, 0.0] for doc in docs}
    out = score_text("test", docs, build_index(docs), bundle, vectors, (1, 2, 3))
    assert sorted(bundle.calls) == [1, 2, 3]
    assert set(out[3]) == {1, 2, 3}
    assert [len(out[3][pool]) for pool in (1, 2, 3)] == [1, 2, 3]
