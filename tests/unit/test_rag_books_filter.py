"""Tests for the ``books`` parameter on the rag_skill tool wrapper.

The wrapper validates LLM-suggested filenames against the catalog, then passes
the resulting hard filter to the retrieval strategy.  Tests fake the strategy
so no ChromaDB or embedding model is involved.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

import src.tools.rag_retrieval as rrm
from src.tools import ToolResult

CATALOG = ["电磁学.pdf", "数据库系统概论.pdf"]


class FakeStrategy:
    def __init__(self):
        self.search = AsyncMock(return_value=ToolResult(
            tool_name="rag_search", query="q", content="hit",
        ))
        self.search_sync = MagicMock(return_value=ToolResult(
            tool_name="rag_search", query="q", content="hit",
        ))


@pytest.fixture
def strategy(monkeypatch):
    fake = FakeStrategy()
    monkeypatch.setattr(rrm, "get_rag_strategy", lambda: fake)
    monkeypatch.setattr(rrm, "build_doc_catalog", lambda owner_id="": CATALOG)
    return fake


@pytest.mark.asyncio
async def test_no_books_does_not_build_catalog(strategy, monkeypatch):
    def unexpected(owner_id=""):
        raise AssertionError("catalog should only be built when books is provided")

    monkeypatch.setattr(rrm, "build_doc_catalog", unexpected)

    await rrm._rag_skill_search("q", filter_docs={"电磁学.pdf"})

    call = strategy.search.await_args
    assert call.kwargs["filter_docs"] == {"电磁学.pdf"}


@pytest.mark.asyncio
async def test_books_are_resolved_to_filenames(strategy):
    result = await rrm._rag_skill_search("q", books=["电磁学"])

    call = strategy.search.await_args
    assert call.kwargs["filter_docs"] == {"电磁学.pdf"}
    assert result.metadata["books_used"] == ["电磁学.pdf"]


@pytest.mark.asyncio
async def test_unknown_books_are_ignored(strategy):
    result = await rrm._rag_skill_search("q", books=["量子力学"])

    call = strategy.search.await_args
    assert call.kwargs["filter_docs"] is None
    assert "books_used" not in result.metadata


@pytest.mark.asyncio
async def test_books_intersect_with_explicit_filter(strategy):
    await rrm._rag_skill_search(
        "q",
        filter_docs={"电磁学.pdf"},
        books=["电磁学", "数据库系统概论"],
    )

    call = strategy.search.await_args
    assert call.kwargs["filter_docs"] == {"电磁学.pdf"}


@pytest.mark.asyncio
async def test_books_cannot_widen_explicit_filter(strategy):
    await rrm._rag_skill_search(
        "q",
        filter_docs={"电磁学.pdf"},
        books=["数据库系统概论"],
    )

    call = strategy.search.await_args
    assert call.kwargs["filter_docs"] == {"电磁学.pdf"}


def test_sync_wrapper_also_resolves_books(strategy):
    result = rrm._rag_skill_search_sync("q", books=["数据库系统概论"])

    call = strategy.search_sync.call_args
    assert call.kwargs["filter_docs"] == {"数据库系统概论.pdf"}
    assert result.metadata["books_used"] == ["数据库系统概论.pdf"]
