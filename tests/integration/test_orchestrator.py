# Integration tests for QASystem Orchestrator
#
# Tests the full 3-tier routing pipeline with mocked LLM and backend services.

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from tests.integration.conftest import (
    REWRITER_OUTPUT,
    ROUTER_TRIVIAL_JSON,
    MockLLMResponse,
)

# ── Mock helpers ──────────────────────────────────────────────────

def _make_fake_retry(response_text: str):
    """Create an async mock for _llm_retry that returns the given response."""
    async def _fake(messages, llm=None, max_retries=2):
        return MockLLMResponse(response_text)
    return _fake


def _setup_mock_backends():
    """Wire mock vector store + knowledge graph into the rag_search module."""
    import src.tools.rag_search as rs

    chunk = {"chunk_id": "chunk_1", "text": "库仑定律：F=k·q₁q₂/r²",
             "doc_filename": "电磁学.pdf", "chapter_title": "第一章 静电场", "source": "dense"}
    chunk2 = {"chunk_id": "chunk_2", "text": "库仑定律 1785 年由库仑通过扭秤实验得出。",
              "doc_filename": "电磁学.pdf", "chapter_title": "第一章 静电场", "source": "sparse"}

    mock_vs = MagicMock()
    mock_vs.search_hybrid.return_value = {"dense": [chunk], "sparse": [chunk2]}
    mock_vs.search.return_value = [chunk]
    mock_vs._search_dense.return_value = [chunk]
    mock_vs._search_sparse.return_value = [chunk2]
    mock_vs.get_doc_names.return_value = ["电磁学.pdf"]

    mock_kg = MagicMock()
    mock_kg.search_concepts.return_value = []
    mock_kg.search_concepts_by_docs.return_value = []
    mock_kg.get_neighbors.return_value = []
    mock_kg.get_doc_names.return_value = ["电磁学.pdf"]

    orig_vs = rs._vector_store
    orig_kg = rs._knowledge_graph
    rs._vector_store = mock_vs
    rs._knowledge_graph = mock_kg
    rs._memory_manager = None  # Bypass manager path, use globals directly
    return orig_vs, orig_kg


def _teardown_mock_backends(orig_vs, orig_kg):
    """Restore original backends."""
    import src.tools.rag_search as rs
    rs._vector_store = orig_vs
    rs._knowledge_graph = orig_kg


class TestOrchestratorTrivial:
    """Tests for trivial (greeting / chitchat) routing."""

    @pytest.mark.asyncio
    async def test_trivial_question_returns_direct_answer(self, mock_config):
        """A greeting should route to direct_answer, 0 rounds, no tools."""
        orig_vs, orig_kg = _setup_mock_backends()
        try:
            from src.agents.qa.orchestrator import QASystem

            qa = QASystem(mock_config)
            qa._router._llm_retry = _make_fake_retry(ROUTER_TRIVIAL_JSON)
            qa._rewriter._llm_retry = _make_fake_retry(REWRITER_OUTPUT)

            result = await qa.answer("你好", doc_filter=None, chat_history=None)

            assert result["route"] == "trivial", f"Expected trivial, got {result['route']}"
            assert result["rounds"] == 0
            assert result["tool_calls"] == []
            assert len(result["reply"]) > 0
        finally:
            _teardown_mock_backends(orig_vs, orig_kg)


class TestOrchestratorEdgeCases:
    """Edge case tests for orchestrator behavior."""

    @pytest.mark.asyncio
    async def test_chat_history_injection(self, mock_config):
        """Chat history should be injected into sub-agents without errors."""
        orig_vs, orig_kg = _setup_mock_backends()
        try:
            from src.agents.qa.orchestrator import QASystem

            qa = QASystem(mock_config)
            qa._router._llm_retry = _make_fake_retry(ROUTER_TRIVIAL_JSON)
            qa._rewriter._llm_retry = _make_fake_retry(REWRITER_OUTPUT)

            history = [
                {"role": "user", "content": "什么是电场？"},
                {"role": "assistant", "content": "电场是电荷周围空间存在的一种特殊物质..."},
                {"role": "user", "content": "谢谢"},
            ]
            result = await qa.answer(
                "谢谢老师", doc_filter=None, chat_history=history,
            )

            assert result["route"] == "trivial"
            assert len(result["reply"]) > 0
        finally:
            _teardown_mock_backends(orig_vs, orig_kg)
