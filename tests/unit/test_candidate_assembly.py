# Unit tests for the shared full-text candidate assembly.

from __future__ import annotations

import pytest

from src.knowledge.graph import ConceptNode
from src.tools import rag_search


class FakeKG:
    def get_neighbors_batch(self, concept_ids, **kwargs):
        return {cid: [] for cid in concept_ids}


class FakeVS:
    _ef = None

    def __init__(self, dense, graph_records=None, fail_lookup=False):
        self._dense = dense
        self._graph_records = graph_records or {}
        self._fail_lookup = fail_lookup

    def _search_dense(self, query, top_k=10, filter_docs=None, owner_id=""):
        return [dict(item) for item in self._dense]

    def _search_sparse(self, query, top_k=10, filter_docs=None, owner_id=""):
        return []

    def get_chunks_by_ids(self, ids, owner_id=""):
        if self._fail_lookup:
            raise RuntimeError("lookup exploded")
        return {cid: self._graph_records[cid]
                for cid in ids if cid in self._graph_records}


def _seed():
    return ConceptNode(
        id="A", name="数据库", description="",
        source_chunk_id="g1", metadata={"kg_sim": 0.9},
    )


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(
        rag_search, "_expand_query_from_kg",
        lambda query, kg, top_k=5, embed_fn=None, owner_id="": (
            query, [{"concept": _seed()}]),
    )
    # Concept hints must not reach for a real model in these tests.
    monkeypatch.setattr(rag_search, "_apply_concept_hints",
                        lambda candidates, kg, query, embed_fn=None, owner_id="": None)


def _dense():
    return [{
        "chunk_id": "d1", "text": "dense text", "source": "dense",
        "doc_filename": "book.pdf", "chapter_title": "Ch1",
    }]


def _graph_record(cid="g1", doc="book.pdf"):
    return {cid: {
        "chunk_id": cid, "text": "graph text",
        "doc_filename": doc, "chapter_title": "Ch2",
    }}


def test_graph_off_matches_previous_behavior(monkeypatch, patched):
    vs = FakeVS(_dense(), _graph_record())
    candidates, context, stats = rag_search.assemble_full_candidates(
        "什么是数据库", 5, None, vs=vs, kg=FakeKG(), use_graph=False,
    )
    assert [c["chunk_id"] for c in candidates] == ["d1"]
    assert stats["graph"] == 0
    assert context and context[0]["concept"].id == "A"


def test_graph_candidates_are_tagged(monkeypatch, patched):
    vs = FakeVS(_dense(), _graph_record())
    candidates, _, stats = rag_search.assemble_full_candidates(
        "什么是数据库", 5, None, vs=vs, kg=FakeKG(), use_graph=True,
    )
    by_id = {c["chunk_id"]: c for c in candidates}
    assert set(by_id) == {"d1", "g1"}
    assert by_id["g1"]["source"] == "graph"
    assert by_id["g1"]["graph_via"] == "source"
    assert by_id["g1"]["graph_score"] > 0
    assert stats["graph"] == 1


def test_graph_dedupes_against_dense(patched):
    vs = FakeVS(_dense(), _graph_record(cid="d1"))
    candidates, _, stats = rag_search.assemble_full_candidates(
        "q", 5, None, vs=vs, kg=FakeKG(), use_graph=True,
    )
    assert [c["chunk_id"] for c in candidates] == ["d1"]
    assert candidates[0]["source"] == "dense"
    assert stats["graph"] == 0


def test_graph_respects_doc_filter(patched):
    vs = FakeVS(_dense(), _graph_record(doc="other.pdf"))
    candidates, _, stats = rag_search.assemble_full_candidates(
        "q", 5, {"book.pdf"}, vs=vs, kg=FakeKG(), use_graph=True,
    )
    assert [c["chunk_id"] for c in candidates] == ["d1"]
    assert stats["graph_filtered"] == 1


def test_graph_lookup_failure_is_non_fatal(patched):
    vs = FakeVS(_dense(), {}, fail_lookup=True)
    candidates, _, stats = rag_search.assemble_full_candidates(
        "q", 5, None, vs=vs, kg=FakeKG(), use_graph=True,
    )
    assert [c["chunk_id"] for c in candidates] == ["d1"]
    assert stats["graph_missing"] == 1
    assert stats["graph"] == 0


def test_missing_graph_chunk_is_counted(patched):
    vs = FakeVS(_dense(), {})       # g1 not in the store
    candidates, _, stats = rag_search.assemble_full_candidates(
        "q", 5, None, vs=vs, kg=FakeKG(), use_graph=True,
    )
    assert stats["graph_missing"] == 1
    assert stats["graph"] == 0


def test_no_seeds_means_no_graph_lookup(patched, monkeypatch):
    monkeypatch.setattr(
        rag_search, "_expand_query_from_kg",
        lambda query, kg, top_k=5, embed_fn=None, owner_id="": (query, []),
    )
    vs = FakeVS(_dense(), _graph_record())
    candidates, _, stats = rag_search.assemble_full_candidates(
        "q", 5, None, vs=vs, kg=FakeKG(), use_graph=True,
    )
    assert [c["chunk_id"] for c in candidates] == ["d1"]
    assert stats["graph"] == 0
