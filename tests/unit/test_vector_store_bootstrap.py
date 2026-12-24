# Collection bootstrap under concurrent worker startup.
#
# Several uvicorn workers initialize DocumentVectorStore at the same time.
# Chroma server can answer the first get_collection with 404, create with 409,
# and even reject a get_collection for a collection that already exists.  The
# bootstrap must retry instead of crashing the worker — but it must still fail
# loudly (never recreate) when the collection is genuinely unloadable.

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest

import src.agents.qa.vector_store as vs
from src.agents.qa.vector_store import DocumentVectorStore


class FakeCollection:
    def __init__(self, records: dict[str, tuple[str, dict]] | None = None):
        self.records = dict(records or {})

    def get(self, ids=None, include=None):
        docs = [text for text, _meta in self.records.values()]
        metas = [meta for _text, meta in self.records.values()]
        if not docs:
            return {"ids": [], "documents": [], "metadatas": []}
        return {"ids": list(self.records), "documents": docs, "metadatas": metas}


class FlakyClient:
    """Chroma server stand-in with scripted transient failures."""

    def __init__(
        self,
        *,
        get_failures: int = 0,
        create_failures: int = 0,
        listed_names: tuple[str, ...] = (),
        collection: FakeCollection | None = None,
    ):
        self.get_failures = get_failures
        self.create_failures = create_failures
        self.listed_names = listed_names
        self.collection = collection or FakeCollection()
        self.get_calls = 0
        self.create_calls = 0

    def get_collection(self, name, embedding_function=None):
        self.get_calls += 1
        if self.get_failures > 0:
            self.get_failures -= 1
            raise RuntimeError("Collection [document_chunks] does not exist")
        return self.collection

    def list_collections(self):
        return [SimpleNamespace(name=name) for name in self.listed_names]

    def create_collection(self, name, embedding_function=None, metadata=None):
        self.create_calls += 1
        if self.create_failures > 0:
            self.create_failures -= 1
            raise RuntimeError("409 Conflict")
        return self.collection


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(vs, "time", types.SimpleNamespace(sleep=lambda _s: None))


def make_store(client: FlakyClient) -> DocumentVectorStore:
    store = object.__new__(DocumentVectorStore)
    store._client = client
    store._ef = object()
    store._all_texts = []
    store._all_metas = []
    store._content_hashes = set()
    store._chunk_id_map = None
    return store


def records():
    return {"a": ("alpha", {"doc_filename": "book.pdf", "chapter_title": "Ch1"})}


def test_transient_get_failure_adopts_existing_collection():
    client = FlakyClient(
        get_failures=1,
        listed_names=("document_chunks",),
        collection=FakeCollection(records()),
    )

    store = make_store(client)
    store._ensure_collection()

    assert store._collection is client.collection
    assert store._all_texts == ["alpha"]
    assert client.create_calls == 0


def test_missing_collection_is_created():
    client = FlakyClient(get_failures=100)

    store = make_store(client)
    store._ensure_collection()

    assert store._collection is client.collection
    assert client.create_calls == 1
    assert store._all_texts == []


def test_create_lost_the_race_and_retry_adopts_winner():
    # Initial get + every retry before create fail (21 attempts), create then
    # hits the other worker's 409, and the next get sees the winner.
    client = FlakyClient(
        get_failures=21,
        create_failures=1,
        collection=FakeCollection(records()),
    )

    store = make_store(client)
    store._ensure_collection()

    assert store._collection is client.collection
    assert client.create_calls == 1
    assert store._all_texts == ["alpha"]


def test_genuinely_unloadable_collection_is_never_recreated():
    client = FlakyClient(get_failures=100, listed_names=("document_chunks",))

    store = make_store(client)
    with pytest.raises(RuntimeError):
        store._ensure_collection()

    assert client.create_calls == 0
    assert store._all_texts == []
