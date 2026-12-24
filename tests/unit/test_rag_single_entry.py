# The LLM sees one retrieval tool (rag_skill); raw tiers stay internal.
# The fast tier must not pay for the Cross-Encoder.

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import src.tools.rag_search as rag_search_module
import src.tools.rag_retrieval  # noqa: F401 — registers rag_skill
from src.tools import get_llm_tools, get_tool_registry, get_tools_for_llm


def test_raw_retrieval_tools_are_hidden_from_llm():
    registry = get_tool_registry()
    assert registry["rag_search"]["llm_visible"] is False
    assert registry["rag_fullsearch"]["llm_visible"] is False
    assert registry["rag_skill"]["llm_visible"] is True

    visible = get_llm_tools()
    assert "rag_skill" in visible
    assert "rag_search" not in visible
    assert "rag_fullsearch" not in visible

    schema_names = {t["function"]["name"] for t in get_tools_for_llm()}
    assert schema_names == set(visible)


def _dense_item(chunk_id: str, text: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "doc_filename": "book.pdf",
        "chapter_title": "第一章",
        "element_type": "text",
        "metadata": {},
    }


@pytest.mark.asyncio
async def test_fast_search_skips_cross_encoder(monkeypatch):
    ce_calls: list[int] = []

    def fake_ce(*args, **kwargs):
        ce_calls.append(1)
        raise AssertionError("fast search must not call the Cross-Encoder")

    vs = MagicMock()
    vs._search_dense.return_value = [
        _dense_item("c1", "第一段"),
        _dense_item("c2", "第二段"),
        _dense_item("c3", "第三段"),
    ]

    monkeypatch.setattr(rag_search_module, "_ce_rerank", fake_ce)
    monkeypatch.setattr(rag_search_module, "_vector_store", vs)
    monkeypatch.setattr(rag_search_module, "_knowledge_graph", None)
    monkeypatch.setattr(rag_search_module, "_memory_manager", None)

    result = await rag_search_module.rag_search("库仑定律", top_k=2)

    assert result.error is None
    assert result.metadata["ce_reranked"] is False
    assert result.metadata["chunks_found"] == 2
    assert ce_calls == []


def test_ce_rerank_scores_even_when_top_k_covers_the_pool(monkeypatch):
    """Ranking must happen when the caller asks for the whole pool.

    ``_candidates_to_result`` passes ``top_k=len(candidates)`` so the multi-book
    quota can be applied to a CE-sorted pool.  The old early-return treated
    that as "nothing to cut" and returned the unranked fusion, silently
    disabling the Cross-Encoder for the whole full path.
    """

    class _Logits:
        def __init__(self, values):
            self._values = values

        def view(self, *args):
            return self

        def tolist(self):
            return self._values

    class _Output:
        def __init__(self, n):
            self.logits = _Logits([float(i) for i in range(n)])

    class _FakeModel:
        def __call__(self, pairs=None, **kwargs):
            return _Output(len(pairs))

    monkeypatch.setattr(
        rag_search_module, "_get_reranker",
        lambda: (_FakeModel(), lambda pairs, **kwargs: {"pairs": pairs}),
    )

    candidates = [{"text": f"chunk {i}"} for i in range(4)]
    ranked = rag_search_module._ce_rerank("query", candidates, len(candidates))

    assert len(ranked) == 4
    assert [c["ce_score"] for c in ranked] == [3.0, 2.0, 1.0, 0.0]


@pytest.mark.asyncio
async def test_full_search_still_reranks(monkeypatch):
    seen = {}

    def fake_ce(query, candidates, top_k):
        seen["query"] = query
        seen["count"] = len(candidates)
        return candidates[:top_k]

    vs = MagicMock()
    vs._search_dense.return_value = [_dense_item("c1", "第一段")]
    vs._search_sparse.return_value = []

    monkeypatch.setattr(rag_search_module, "_ce_rerank", fake_ce)
    monkeypatch.setattr(rag_search_module, "_vector_store", vs)
    monkeypatch.setattr(rag_search_module, "_knowledge_graph", None)
    monkeypatch.setattr(rag_search_module, "_memory_manager", None)

    result = await rag_search_module.rag_fullsearch("库仑定律", top_k=2)

    assert result.metadata["ce_reranked"] is True
    assert seen["query"] == "库仑定律"
    assert seen["count"] == 1
