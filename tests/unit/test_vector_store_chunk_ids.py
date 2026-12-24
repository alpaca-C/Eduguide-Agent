# Unit tests for chunk lookup by id (graph candidates / label hygiene).

from __future__ import annotations

from src.agents.qa.vector_store import DocumentVectorStore


class FakeCollection:
    """Minimal stand-in for a Chroma collection."""

    def __init__(self, records: dict[str, tuple[str, dict]] | None = None):
        self.records = dict(records or {})
        self.fail = False
        self.calls: list[object] = []

    def get(self, ids=None, include=None):
        self.calls.append(ids)
        if self.fail:
            raise RuntimeError("chroma exploded")
        if ids is None:
            return {"ids": list(self.records)}
        out = {"ids": [], "documents": [], "metadatas": []}
        for cid in ids:
            if cid in self.records:
                doc, meta = self.records[cid]
                out["ids"].append(cid)
                out["documents"].append(doc)
                out["metadatas"].append(meta)
        return out


def make_store(records=None) -> DocumentVectorStore:
    # Bypass __init__: it creates a persistent Chroma client and loads a model.
    store = object.__new__(DocumentVectorStore)
    store._collection = FakeCollection(records)
    store._chunk_id_map = None
    return store


def rec(text: str, doc: str = "book.pdf", chapter: str = "Ch1"):
    return (text, {"doc_filename": doc, "chapter_title": chapter})


def test_get_chunks_by_ids_returns_same_shape_as_dense():
    store = make_store({"a": rec("alpha"), "b": rec("beta", "other.pdf", "Ch2")})

    got = store.get_chunks_by_ids(["a", "b"])

    assert got["a"] == {
        "chunk_id": "a", "text": "alpha",
        "doc_filename": "book.pdf", "chapter_title": "Ch1",
        "element_type": "text",
        "metadata": {"doc_filename": "book.pdf", "chapter_title": "Ch1"},
    }
    assert got["b"]["chapter_title"] == "Ch2"


def test_unknown_ids_are_omitted():
    store = make_store({"a": rec("alpha")})
    assert store.get_chunks_by_ids(["a", "missing"]) == {
        "a": {"chunk_id": "a", "text": "alpha",
              "doc_filename": "book.pdf", "chapter_title": "Ch1",
              "element_type": "text",
              "metadata": {"doc_filename": "book.pdf", "chapter_title": "Ch1"}},
    }


def test_empty_input_does_not_touch_chroma():
    store = make_store({"a": rec("alpha")})
    assert store.get_chunks_by_ids([]) == {}
    assert store.get_chunks_by_ids(None) == {}
    assert store._collection.calls == []


def test_version_suffix_fallback_resolves_base_id():
    store = make_store({"Ch1_5_v2": rec("versioned")})

    got = store.get_chunks_by_ids(["Ch1_5"])

    # Key is the id Chroma actually stores; callers dedupe on that.
    assert list(got) == ["Ch1_5_v2"]
    assert got["Ch1_5_v2"]["text"] == "versioned"


def test_id_map_is_cached_until_invalidated():
    store = make_store({"Ch1_5_v2": rec("one")})
    store.get_chunks_by_ids(["Ch1_5"])
    first_map = store._chunk_id_map
    assert first_map is not None

    # Simulate a re-import adding a chunk without clearing the cache.
    store._collection.records["Ch9_1_v3"] = rec("nine")
    assert store.get_chunks_by_ids(["Ch9_1"]) == {}
    assert store._chunk_id_map is first_map

    # index_chunks/clear/remove reset the cache.
    store._chunk_id_map = None
    assert store.get_chunks_by_ids(["Ch9_1"])["Ch9_1_v3"]["text"] == "nine"
    assert store._chunk_id_map["Ch9_1"] == "Ch9_1_v3"


def test_get_all_chunk_ids_returns_stored_ids():
    store = make_store({"a": rec("a"), "Ch1_5_v2": rec("b")})
    assert store.get_all_chunk_ids() == {"a", "Ch1_5_v2"}


def test_get_all_chunk_ids_failure_is_empty_set():
    store = make_store({"a": rec("a")})
    store._collection.fail = True
    assert store.get_all_chunk_ids() == set()


def test_chroma_failure_during_lookup_is_not_fatal():
    store = make_store({"a": rec("a")})
    store._collection.fail = True
    assert store.get_chunks_by_ids(["a"]) == {}
