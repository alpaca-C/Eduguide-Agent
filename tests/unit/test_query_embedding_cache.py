"""Query-only cache behavior with deterministic local vectors."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from src.agents.qa.vector_store import DocumentVectorStore, QueryEmbeddingCache


def test_hit_refreshes_lru_and_vectors_cannot_be_mutated():
    cache = QueryEmbeddingCache(2)
    calls = []

    def encode(texts):
        calls.extend(texts)
        return np.array([[1.0, 2.0]], dtype=np.float32)

    def query(q):
        return cache.get_or_encode("u", q, encode)

    query("a")[0] = 7
    query("b")
    query("a")[1] = 9
    query("c")
    assert query("a").tolist() == [1.0, 2.0]
    query("b")
    assert calls == ["a", "b", "c", "b"]
    cache.clear()
    query("a")
    assert calls[-1] == "a"


def test_exact_user_and_text_scope_with_retry():
    cache = QueryEmbeddingCache(8)
    encode = Mock(side_effect=[RuntimeError("failed"), [[1]], [[2]], [[3]], [[4]]])
    with pytest.raises(RuntimeError):
        cache.get_or_encode("a", "Q", encode)
    assert cache.get_or_encode("a", "Q", encode) == [1]
    assert cache.get_or_encode("b", "Q", encode) == [2]
    assert cache.get_or_encode("a", "Q ", encode) == [3]
    assert cache.get_or_encode("a", "Q", encode) == [1]
    assert QueryEmbeddingCache(8).get_or_encode("a", "Q", encode) == [4]


def test_inference_does_not_block_unrelated_hits():
    cache = QueryEmbeddingCache(2)
    cache.get_or_encode("a", "ready", lambda _: [[1]])
    start, release = Event(), Event()

    def slow(_):
        start.set()
        assert release.wait(5)
        return [[2]]

    with ThreadPoolExecutor(2) as pool:
        future = pool.submit(cache.get_or_encode, "a", "slow", slow)
        try:
            assert start.wait(5)
            hit = pool.submit(cache.get_or_encode, "a", "ready", slow)
            assert hit.result(timeout=2) == [1]
        finally:
            release.set()
        assert future.result() == [2]


@pytest.fixture
def make_store(monkeypatch, tmp_path):
    # Use the normal constructor while isolating persistent collection state.
    monkeypatch.setattr("src.agents.qa.vector_store.make_client", lambda _: None)
    monkeypatch.setattr(DocumentVectorStore, "_ensure_collection", lambda self: None)
    monkeypatch.setattr(DocumentVectorStore, "_read_version", lambda self: 0)

    def create(size=None):
        if size is None:
            monkeypatch.delenv("QUERY_EMBEDDING_CACHE_SIZE", raising=False)
        else:
            monkeypatch.setenv("QUERY_EMBEDDING_CACHE_SIZE", size)
        store = DocumentVectorStore(str(tmp_path))
        store._ef = Mock(return_value=[[0.25, 0.75]])
        store._collection = Mock()
        store._collection.query.return_value = {}
        return store

    return create


@pytest.mark.parametrize("size", ["0", "-1", "bad"])
def test_disable_and_invalid_configuration(make_store, size):
    store = make_store(size)
    for _ in range(2):
        store.search("a")
    assert store._ef.call_count == 2
    assert store._collection.query.call_count == 2


def test_cached_vector_still_uses_live_filters_and_results(make_store):
    store = make_store()
    assert store._query_cache.capacity == 1024
    for i, doc in enumerate(["first", "second", "second"], 1):
        store._collection.query.return_value = {"documents": [[f"text{i}"]]}
        result = store.search("q", top_k=i, owner_id="me", filter_docs={doc})
        assert result[0]["text"] == f"text{i}"
        store._collection.query.assert_called_with(
            query_embeddings=[[0.25, 0.75]], n_results=i, where=store._where("me", {doc})
        )
    store._ef.assert_called_once_with(["q"])
    store.search("q", owner_id="other")
    assert store._ef.call_count == 2
    assert store._collection.query.call_count == 4
