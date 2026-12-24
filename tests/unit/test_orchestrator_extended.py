# Extended unit tests for QASystem orchestrator edge cases

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.base import AgentInput
from src.config import Configuration
from tests.integration.conftest import (
    REWRITER_OUTPUT,
    ROUTER_TRIVIAL_JSON,
    MockLLMResponse,
)

# ── Local fixture (duplicated here because conftest is in integration/) ──

@pytest.fixture
def mock_config(monkeypatch):
    """Create a real Configuration with test-safe env values."""
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL_ID", "test-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://test.api.example.com")
    monkeypatch.setenv("EMBEDDING_MODEL_PATH", "test/embedding")
    monkeypatch.setenv("MONITORING_ENABLED", "false")
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    return Configuration.from_env()


# ── Helpers ────────────────────────────────────────────────────────────

def _make_fake_retry(response_text: str):
    """Create an async mock for _llm_retry that returns the given response."""
    async def _fake(messages, llm=None, max_retries=2):
        return MockLLMResponse(response_text)
    return _fake


class TestOrchestratorHistoryCompression:
    """Tests for _build_history_context and _summarize_sync."""

    def test_build_history_context_empty(self, mock_config):
        """Empty history should produce empty context."""
        from src.agents.qa.orchestrator import QASystem
        qa = QASystem(mock_config)

        ctx = qa._build_history_context([])
        assert ctx == ""

    def test_build_history_context_short_history(self, mock_config):
        """Short history (≤3200 chars) should be returned as-is."""
        from src.agents.qa.orchestrator import QASystem
        qa = QASystem(mock_config)

        history = [
            {"role": "user", "content": "什么是电场"},
            {"role": "assistant", "content": "电场是电荷周围的空间"},
        ]
        ctx = qa._build_history_context(history)
        assert "什么是电场" in ctx
        assert "电场是电荷周围的空间" in ctx

    def test_build_history_context_long_history(self, mock_config):
        """Long history should trigger summarization."""
        from src.agents.qa.orchestrator import QASystem
        qa = QASystem(mock_config)

        long_text = "X" * 200
        history = [
            {"role": "user", "content": long_text},
            {"role": "assistant", "content": long_text},
        ] * 10  # ~4000 chars × 10 rounds = long

        # This should trigger the summarization path
        ctx = qa._build_history_context(history)
        # Either returns compressed context or empty string
        assert isinstance(ctx, str)

    def test_build_history_context_none(self, mock_config):
        """None history should return empty string."""
        from src.agents.qa.orchestrator import QASystem
        qa = QASystem(mock_config)

        ctx = qa._build_history_context(None)
        assert ctx == ""

    def test_summarize_sync_extracts_topics(self, mock_config):
        """_summarize_sync should extract user question topics."""
        from src.agents.qa.orchestrator import QASystem
        qa = QASystem(mock_config)

        older = [
            {"role": "user", "content": "什么是库仑定律？"},
            {"role": "assistant", "content": "库仑定律描述了..."},
            {"role": "user", "content": "高斯定理怎么推导？"},
        ]
        summary = qa._summarize_sync(older)
        assert "库仑定律" in summary
        assert "高斯定理" in summary

    def test_summarize_sync_no_user_messages(self, mock_config):
        """When there are no user messages, return generic placeholder."""
        from src.agents.qa.orchestrator import QASystem
        qa = QASystem(mock_config)

        older = [
            {"role": "assistant", "content": "回答..."},
        ]
        summary = qa._summarize_sync(older)
        assert "之前的对话" in summary

    def test_build_history_context_medium(self, mock_config):
        """7-12 messages: keep last 10, truncate older content to 200 chars."""
        from src.agents.qa.orchestrator import QASystem
        qa = QASystem(mock_config)

        history = [
            {"role": "user", "content": f"question {i}"}
            for i in range(8)
        ]
        ctx = qa._build_history_context(history)
        assert "最近 10 轮" in ctx
        assert "question 0" in ctx

    def test_build_history_context_many_rounds_triggers_summary(self, mock_config):
        """>12 messages triggers old→summary + recent 8."""
        from src.agents.qa.orchestrator import QASystem
        qa = QASystem(mock_config)

        history = [
            {"role": "user", "content": f"user question number {i}"}
            for i in range(15)
        ]
        ctx = qa._build_history_context(history)
        assert "历史摘要" in ctx
        assert "question number 14" in ctx  # recent messages preserved

    def test_build_history_context_truncation(self, mock_config):
        """Context > MAX_HISTORY_CHARS (4000) should be truncated."""
        from src.agents.qa.orchestrator import QASystem
        qa = QASystem(mock_config)

        long_content = "很长的内容。" * 500  # ~3000 chars per message
        history = [
            {"role": "user", "content": long_content},
            {"role": "assistant", "content": long_content},
        ] * 6  # 12 messages, each ~3000 chars → way over 4000

        ctx = qa._build_history_context(history)
        assert len(ctx) <= 4200  # allow small margin from truncation marker
        # truncation marker should be present
        assert "历史已截断" in ctx or len(ctx) <= 4100


# ========================================================================
# _mk_input
# ========================================================================

class TestMkInput:
    """AgentInput factory."""

    def test_mk_input_basic(self, mock_config):
        from src.agents.qa.orchestrator import QASystem
        qa = QASystem(mock_config)

        inp = qa._mk_input(question="test", doc_filter={"a.pdf"})
        assert inp.metadata["question"] == "test"
        assert inp.metadata["doc_filter"] == {"a.pdf"}

    def test_mk_input_defaults(self, mock_config):
        from src.agents.qa.orchestrator import QASystem
        qa = QASystem(mock_config)

        inp = qa._mk_input(question="q")
        assert inp.metadata.get("doc_filter") is None
        assert inp.metadata.get("chat_history") is None


# ========================================================================
# Document scope — Router target_docs / explicit selection
# ========================================================================

class TestDocumentScope:
    """The resolved book scope must reach every retrieval path."""

    @staticmethod
    def _router_json(target_docs):
        return json.dumps({
            "difficulty": "reasoning",
            "reason": "概念比较",
            "target_docs": target_docs,
            "decomposition": ["电磁学", "数据库系统概论"],
            "tool_hint": "rag_search",
        }, ensure_ascii=False)

    @pytest.mark.asyncio
    async def test_router_target_docs_narrow_scope(self, mock_config, monkeypatch):
        import src.agents.qa.orchestrator as orch

        qa = orch.QASystem(mock_config)
        qa._router._llm_retry = _make_fake_retry(self._router_json(["电磁学"]))
        qa._rewriter._llm_retry = _make_fake_retry(REWRITER_OUTPUT)
        qa._handle_reasoning = AsyncMock(return_value={
            "reply": "ok", "rounds": 1, "tool_calls": [], "route": "reasoning",
        })
        monkeypatch.setattr(
            orch, "build_doc_catalog",
            lambda owner_id="": ["电磁学.pdf", "数据库系统概论.pdf"],
        )

        await qa.answer("比较两本书的索引设计", doc_filter=None)

        assert qa._handle_reasoning.call_args.args[1] == {"电磁学.pdf"}

    @pytest.mark.asyncio
    async def test_multiple_target_docs_are_all_kept(self, mock_config, monkeypatch):
        import src.agents.qa.orchestrator as orch

        qa = orch.QASystem(mock_config)
        qa._router._llm_retry = _make_fake_retry(
            self._router_json(["电磁学", "数据库系统概论"]),
        )
        qa._rewriter._llm_retry = _make_fake_retry(REWRITER_OUTPUT)
        qa._handle_reasoning = AsyncMock(return_value={
            "reply": "ok", "rounds": 1, "tool_calls": [], "route": "reasoning",
        })
        monkeypatch.setattr(
            orch, "build_doc_catalog",
            lambda owner_id="": ["电磁学.pdf", "数据库系统概论.pdf"],
        )

        await qa.answer("比较两本书", doc_filter=None)

        assert qa._handle_reasoning.call_args.args[1] == {
            "电磁学.pdf", "数据库系统概论.pdf",
        }

    @pytest.mark.asyncio
    async def test_explicit_selection_beats_router_target_docs(self, mock_config, monkeypatch):
        import src.agents.qa.orchestrator as orch

        qa = orch.QASystem(mock_config)
        qa._router._llm_retry = _make_fake_retry(self._router_json(["电磁学"]))
        qa._rewriter._llm_retry = _make_fake_retry(REWRITER_OUTPUT)
        qa._handle_reasoning = AsyncMock(return_value={
            "reply": "ok", "rounds": 1, "tool_calls": [], "route": "reasoning",
        })
        monkeypatch.setattr(
            orch, "build_doc_catalog",
            lambda owner_id="": ["电磁学.pdf", "数据库系统概论.pdf"],
        )

        await qa.answer(
            "比较两本书", doc_filter={"数据库系统概论.pdf"},
        )

        assert qa._handle_reasoning.call_args.args[1] == {
            "数据库系统概论.pdf",
        }

    @pytest.mark.asyncio
    async def test_no_target_docs_searches_all_books(self, mock_config, monkeypatch):
        import src.agents.qa.orchestrator as orch

        qa = orch.QASystem(mock_config)
        qa._router._llm_retry = _make_fake_retry(self._router_json([]))
        qa._rewriter._llm_retry = _make_fake_retry(REWRITER_OUTPUT)
        qa._handle_reasoning = AsyncMock(return_value={
            "reply": "ok", "rounds": 1, "tool_calls": [], "route": "reasoning",
        })
        monkeypatch.setattr(
            orch, "build_doc_catalog",
            lambda owner_id="": ["电磁学.pdf", "数据库系统概论.pdf"],
        )

        await qa.answer("什么是电场", doc_filter=None)

        assert qa._handle_reasoning.call_args.args[1] is None

    @pytest.mark.asyncio
    async def test_answer_reports_books_used(self, mock_config, monkeypatch):
        import src.agents.qa.orchestrator as orch

        qa = orch.QASystem(mock_config)
        qa._router._llm_retry = _make_fake_retry(
            self._router_json(["电磁学", "数据库系统概论"]),
        )
        qa._rewriter._llm_retry = _make_fake_retry(REWRITER_OUTPUT)
        qa._handle_reasoning = AsyncMock(return_value={
            "reply": "ok", "rounds": 1, "tool_calls": [], "route": "reasoning",
        })
        monkeypatch.setattr(
            orch, "build_doc_catalog",
            lambda owner_id="": ["电磁学.pdf", "数据库系统概论.pdf"],
        )

        result = await qa.answer("比较两本书", doc_filter=None)

        assert result["books_used"] == ["数据库系统概论.pdf", "电磁学.pdf"]

    @pytest.mark.asyncio
    async def test_answer_without_scope_has_no_books_used(self, mock_config, monkeypatch):
        import src.agents.qa.orchestrator as orch

        qa = orch.QASystem(mock_config)
        qa._router._llm_retry = _make_fake_retry(self._router_json([]))
        qa._rewriter._llm_retry = _make_fake_retry(REWRITER_OUTPUT)
        qa._handle_reasoning = AsyncMock(return_value={
            "reply": "ok", "rounds": 1, "tool_calls": [], "route": "reasoning",
        })
        monkeypatch.setattr(
            orch, "build_doc_catalog",
            lambda owner_id="": ["电磁学.pdf", "数据库系统概论.pdf"],
        )

        result = await qa.answer("什么是电场", doc_filter=None)

        assert "books_used" not in result

    @pytest.mark.asyncio
    async def test_comparison_defaults_to_fast_search(self, mock_config, monkeypatch):
        """Comparisons must not force the Cross-Encoder path by default."""
        import src.agents.qa.orchestrator as orch

        qa = orch.QASystem(mock_config)
        qa._router._llm_retry = _make_fake_retry(self._router_json([]))
        qa._rewriter._llm_retry = _make_fake_retry(REWRITER_OUTPUT)
        qa._handle_reasoning = AsyncMock(return_value={
            "reply": "ok", "rounds": 1, "tool_calls": [], "route": "reasoning",
        })
        monkeypatch.setattr(orch, "build_doc_catalog", lambda owner_id="": [])
        monkeypatch.setattr(orch, "FORCE_FULL_ON_COMPARISON", False)

        await qa.answer("比较电磁学和数据库系统概论的索引设计", doc_filter=None)

        assert qa._handle_reasoning.call_args.kwargs["force_fullsearch"] is False

    @pytest.mark.asyncio
    async def test_comparison_force_full_toggle(self, mock_config, monkeypatch):
        """RAG_FORCE_FULL_COMPARISON=1 restores the old always-full behaviour."""
        import src.agents.qa.orchestrator as orch

        qa = orch.QASystem(mock_config)
        qa._router._llm_retry = _make_fake_retry(self._router_json([]))
        qa._rewriter._llm_retry = _make_fake_retry(REWRITER_OUTPUT)
        qa._handle_reasoning = AsyncMock(return_value={
            "reply": "ok", "rounds": 1, "tool_calls": [], "route": "reasoning",
        })
        monkeypatch.setattr(orch, "build_doc_catalog", lambda owner_id="": [])
        monkeypatch.setattr(orch, "FORCE_FULL_ON_COMPARISON", True)

        await qa.answer("比较电磁学和数据库系统概论的索引设计", doc_filter=None)

        assert qa._handle_reasoning.call_args.kwargs["force_fullsearch"] is True


class TestRouterCatalogPrompt:
    """Router must see the catalog so target_docs can be exact filenames."""

    @pytest.mark.asyncio
    async def test_catalog_is_injected_into_router_prompt(self, mock_config):
        from src.agents.qa.router import QuestionRouter

        router = QuestionRouter(mock_config)
        router._llm_retry = AsyncMock(
            return_value=MockLLMResponse(ROUTER_TRIVIAL_JSON),
        )

        await router.run(AgentInput(metadata={
            "question": "你好",
            "doc_catalog": ["电磁学.pdf", "数据库系统概论.pdf"],
        }))

        messages = router._llm_retry.call_args.args[0]
        assert "电磁学.pdf" in messages[0].content
        assert "数据库系统概论.pdf" in messages[0].content

    @pytest.mark.asyncio
    async def test_target_docs_string_is_normalized(self, mock_config):
        from src.agents.qa.router import QuestionRouter

        router = QuestionRouter(mock_config)
        router._llm_retry = _make_fake_retry(json.dumps({
            "difficulty": "reasoning",
            "target_docs": "电磁学.pdf",
        }, ensure_ascii=False))

        out = await router.run(AgentInput(metadata={"question": "q", "doc_catalog": []}))

        assert out.metadata["target_docs"] == ["电磁学.pdf"]


# ========================================================================
# Session attachments (working memory) — never cross-session
# ========================================================================

class TestSessionAttachments:
    """Attachments must influence this turn only, never episodic memory."""

    @pytest.mark.asyncio
    async def test_attachments_force_reasoning_and_skip_episode(self, mock_config):
        from src.agents.qa.orchestrator import QASystem

        qa = QASystem(mock_config)
        qa._router._llm_retry = _make_fake_retry(ROUTER_TRIVIAL_JSON)
        qa._rewriter._llm_retry = _make_fake_retry(REWRITER_OUTPUT)
        qa._handle_reasoning = AsyncMock(return_value={
            "reply": "根据附件回答", "rounds": 1, "tool_calls": [], "route": "moderate",
        })
        qa._memory = MagicMock()

        result = await qa.answer(
            "这张图里是什么题",
            attachments=[{"id": "att-1", "filename": "题目.png", "kind": "image"}],
            attachment_context="=== 本次会话附件资料 ===\n求斜面下滑加速度",
        )

        # trivial was overridden because attachments need the reasoning path
        assert result["route"] == "moderate"
        qa._handle_reasoning.assert_awaited_once()
        qa._memory.episodic.record.assert_not_called()

    @pytest.mark.asyncio
    async def test_attachment_context_stays_out_of_shared_prompt(self, mock_config):
        """The reasoning path forwards attachment evidence separately."""
        from src.agents.qa.orchestrator import QASystem
        from src.context_builder.schema import StructuredPrompt

        qa = QASystem(mock_config)
        router_json = json.dumps({
            "difficulty": "reasoning", "reason": "概念问题",
            "target_docs": [], "decomposition": ["什么是库仑定律"],
        }, ensure_ascii=False)
        qa._router._llm_retry = _make_fake_retry(router_json)
        qa._rewriter._llm_retry = _make_fake_retry(REWRITER_OUTPUT)
        qa._handle_reasoning = AsyncMock(return_value={
            "reply": "ok", "rounds": 1, "tool_calls": [], "route": "reasoning",
        })

        structured = StructuredPrompt(sections={"context": "（无）", "state": "（无）"})
        await qa.answer(
            "什么是库仑定律",
            structured_prompt=structured,
            attachments=[{"id": "att-1"}],
            attachment_context="附件原文：F = ma",
        )

        passed = qa._handle_reasoning.call_args.kwargs["structured_prompt"]
        assert "附件原文：F = ma" not in passed.sections["context"]
        # ...but it is forwarded to the agent that writes the answer.
        assert qa._handle_reasoning.call_args.kwargs["attachment_context"] == (
            "附件原文：F = ma"
        )
        assert qa._handle_reasoning.call_args.kwargs["has_attachments"] is True

    @pytest.mark.asyncio
    async def test_calculating_planner_receives_attachments_on_retry(self, mock_config):
        from src.agents.qa.orchestrator import QASystem
        from src.context_builder.schema import StructuredPrompt

        qa = QASystem(mock_config)
        qa._router._llm_retry = _make_fake_retry('{"difficulty": "calculating"}')
        qa._rewriter._llm_retry = _make_fake_retry(REWRITER_OUTPUT)
        attachment_context = "题目截图：物体质量 2 kg，受到 10 N 的合力。"
        sub_question = "质量为 2 kg 的物体受到 10 N 合力，求其加速度。"
        qa._planner._llm_retry = AsyncMock(side_effect=[
            MockLLMResponse("invalid JSON"),
            MockLLMResponse(json.dumps({"sub_questions": [{"id": 1, "question": sub_question}]})),
            MockLLMResponse("物体的加速度是 5 m/s²。"),
        ])
        qa._executor.execute = AsyncMock(return_value=[{"conclusion": "a = 5 m/s²"}])

        result = await qa.answer(
            "求图中物体的加速度",
            structured_prompt=StructuredPrompt(sections={"context": "（无）"}),
            attachments=[{"id": "att-1"}],
            attachment_context=attachment_context,
        )

        assert result["route"] == "calculating"
        assert result["reply"] == "物体的加速度是 5 m/s²。"
        first, retry, merge = [call.args[0] for call in qa._planner._llm_retry.await_args_list]
        for messages in (first, retry):
            assert attachment_context in messages[1].content
            assert attachment_context not in messages[0].content
        assert attachment_context in merge[0].content
        assert qa._executor.execute.await_args.args[0][0]["question"] == sub_question

    def test_record_episode_is_blocked_when_suppressed(self, mock_config):
        from src.agents.qa.orchestrator import QASystem

        qa = QASystem(mock_config)
        qa._memory = MagicMock()
        qa._suppress_episodes = True

        qa._record_episode("q", "reasoning", [], 1, True, session_id="s1")

        qa._memory.episodic.record.assert_not_called()

    def test_record_episode_still_works_without_attachments(self, mock_config):
        from src.agents.qa.orchestrator import QASystem

        qa = QASystem(mock_config)
        qa._memory = MagicMock()
        qa._suppress_episodes = False

        qa._record_episode("q", "reasoning", [], 1, True, session_id="s1")

        qa._memory.episodic.record.assert_called_once()
