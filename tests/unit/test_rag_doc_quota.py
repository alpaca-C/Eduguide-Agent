"""Multi-book coverage — every selected book keeps a slot in the result.

Phase 1 narrowed retrieval to a set of books but still took one global top-k;
a single book could fill every slot.  These tests cover the quota pass, the
per-book backfill for books that never surfaced, and the switches that keep
single-book and unscoped searches unchanged.
"""

from __future__ import annotations

import pytest

import src.tools.rag_search as rag


def _item(chunk_id: str, doc: str, text: str = "") -> dict:
    return {
        "chunk_id": chunk_id,
        "text": text or f"{doc} 的片段 {chunk_id}",
        "doc_filename": doc,
        "chapter_title": "第一章",
        "element_type": "text",
        "metadata": {},
    }


class FakeVS:
    """Global search is dominated by one book; per-book search still works."""

    def __init__(self, global_items, per_doc):
        self._global = global_items
        self._per_doc = per_doc
        self.calls: list[set] = []

    def _search_dense(self, query, top_k=10, filter_docs=None, owner_id=""):
        self.calls.append(set(filter_docs or ()))
        if filter_docs and len(filter_docs) == 1:
            doc = next(iter(filter_docs))
            return list(self._per_doc.get(doc, []))[:top_k]
        return list(self._global)[:top_k]


@pytest.fixture
def fake_rag(monkeypatch):
    """Install a fake vector store and disable the graph/memory paths."""
    def _install(global_items, per_doc):
        vs = FakeVS(global_items, per_doc)
        monkeypatch.setattr(rag, "_vector_store", vs)
        monkeypatch.setattr(rag, "_knowledge_graph", None)
        monkeypatch.setattr(rag, "_memory_manager", None)
        return vs
    return _install


class TestDocQuota:
    def test_reserves_one_slot_per_book(self):
        ranked = [_item("a1", "a.pdf"), _item("a2", "a.pdf"),
                  _item("b1", "b.pdf"), _item("a3", "a.pdf")]
        selected, stats = rag._doc_quota(ranked, 3, {"a.pdf", "b.pdf"}, 1)

        assert [i["chunk_id"] for i in selected] == ["a1", "a2", "b1"]
        assert stats["covered"] == 2
        assert stats["requested_docs"] == 2

    def test_keeps_rank_order(self):
        ranked = [_item("a1", "a.pdf"), _item("a2", "a.pdf"),
                  _item("a3", "a.pdf"), _item("b1", "b.pdf")]
        selected, _ = rag._doc_quota(ranked, 4, {"a.pdf", "b.pdf"}, 1)
        assert [i["chunk_id"] for i in selected] == ["a1", "a2", "a3", "b1"]

    def test_min_per_doc_two(self):
        ranked = [_item("a1", "a.pdf"), _item("a2", "a.pdf"),
                  _item("a3", "a.pdf"), _item("b1", "b.pdf"),
                  _item("b2", "b.pdf")]
        selected, stats = rag._doc_quota(ranked, 4, {"a.pdf", "b.pdf"}, 2)
        assert stats["per_doc_min"] == 2
        assert [i["chunk_id"] for i in selected] == ["a1", "a2", "b1", "b2"]

    def test_cannot_cover_more_books_than_slots(self):
        ranked = [_item("a1", "a.pdf"), _item("b1", "b.pdf"),
                  _item("c1", "c.pdf")]
        selected, stats = rag._doc_quota(
            ranked, 2, {"a.pdf", "b.pdf", "c.pdf"}, 1,
        )
        assert stats["per_doc_min"] == 1
        assert len(selected) == 2
        assert stats["covered"] == 2

    def test_single_book_is_a_plain_trim(self):
        ranked = [_item("a1", "a.pdf"), _item("a2", "a.pdf")]
        selected, stats = rag._doc_quota(ranked, 1, {"a.pdf"}, 1)
        assert selected == ranked[:1]
        assert stats == {}


class TestMergeBackfill:
    def test_fills_empty_slots(self):
        selected = [_item("a1", "a.pdf")]
        merged = rag._merge_backfill(selected, [_item("b1", "b.pdf")], 3)
        assert [i["chunk_id"] for i in merged] == ["a1", "b1"]

    def test_evicts_over_represented_book(self):
        selected = [_item("a1", "a.pdf"), _item("a2", "a.pdf"),
                    _item("a3", "a.pdf")]
        merged = rag._merge_backfill(selected, [_item("b1", "b.pdf")], 3)
        assert [i["chunk_id"] for i in merged] == ["a1", "a2", "b1"]

    def test_never_evicts_a_single_representative(self):
        selected = [_item("a1", "a.pdf"), _item("b1", "b.pdf")]
        merged = rag._merge_backfill(selected, [_item("c1", "c.pdf")], 2)
        assert [i["chunk_id"] for i in merged] == ["a1", "b1"]


class TestCandidateResultQuota:
    def test_multi_book_result_includes_every_book(self, fake_rag):
        # Global ranking is all a.pdf; b.pdf only appears on a per-book query.
        global_items = [_item(f"a{i}", "a.pdf") for i in range(1, 6)]
        fake_rag(global_items, {"a.pdf": global_items, "b.pdf": [_item("b1", "b.pdf")]})

        result = rag.rag_search_sync(
            "比较两本书", top_k=3, filter_docs={"a.pdf", "b.pdf"},
        )

        docs = [i["doc_filename"] for i in result.metadata["retrieved_items"]]
        assert docs == ["a.pdf", "a.pdf", "b.pdf"]
        quota = result.metadata["doc_quota"]
        assert quota["per_doc"] == {"a.pdf": 2, "b.pdf": 1}
        assert quota["backfilled"] == ["b.pdf"]
        assert quota["covered"] == 2

    def test_no_backfill_when_global_pool_has_both(self, fake_rag):
        global_items = [
            _item("a1", "a.pdf"), _item("a2", "a.pdf"),
            _item("b1", "b.pdf"), _item("a3", "a.pdf"),
        ]
        fake_rag(global_items, {})

        result = rag.rag_search_sync(
            "比较两本书", top_k=3, filter_docs={"a.pdf", "b.pdf"},
        )

        docs = [i["doc_filename"] for i in result.metadata["retrieved_items"]]
        assert docs == ["a.pdf", "a.pdf", "b.pdf"]
        assert result.metadata["doc_quota"]["backfilled"] == []

    def test_single_book_has_no_quota(self, fake_rag):
        items = [_item(f"a{i}", "a.pdf") for i in range(1, 4)]
        fake_rag(items, {"a.pdf": items})

        result = rag.rag_search_sync("库仑定律", top_k=2, filter_docs={"a.pdf"})

        assert "doc_quota" not in result.metadata
        assert result.metadata["chunks_found"] == 2

    def test_unscoped_search_has_no_quota(self, fake_rag):
        items = [_item("a1", "a.pdf"), _item("b1", "b.pdf")]
        fake_rag(items, {})

        result = rag.rag_search_sync("库仑定律", top_k=2)

        assert "doc_quota" not in result.metadata

    def test_quota_can_be_disabled(self, fake_rag, monkeypatch):
        global_items = [_item(f"a{i}", "a.pdf") for i in range(1, 6)]
        fake_rag(global_items, {"b.pdf": [_item("b1", "b.pdf")]})
        monkeypatch.setattr(rag, "DOC_QUOTA_ENABLED", False)

        result = rag.rag_search_sync(
            "比较两本书", top_k=3, filter_docs={"a.pdf", "b.pdf"},
        )

        assert "doc_quota" not in result.metadata
        docs = [i["doc_filename"] for i in result.metadata["retrieved_items"]]
        assert docs == ["a.pdf", "a.pdf", "a.pdf"]

    def test_full_path_applies_quota(self, fake_rag, monkeypatch):
        global_items = [_item(f"a{i}", "a.pdf") for i in range(1, 5)]
        fake_rag(global_items, {"b.pdf": [_item("b1", "b.pdf")]})
        monkeypatch.setattr(rag, "_ce_rerank", lambda q, c, k: list(c)[:k])

        result = rag.rag_fullsearch_sync(
            "比较两本书", top_k=2, filter_docs={"a.pdf", "b.pdf"},
        )

        docs = [i["doc_filename"] for i in result.metadata["retrieved_items"]]
        assert docs == ["a.pdf", "b.pdf"]
        assert result.metadata["doc_quota"]["covered"] == 2
