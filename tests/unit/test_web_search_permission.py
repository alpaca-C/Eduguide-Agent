"""Unit tests for the permission-gated web_search tool.

The tool itself must stay reusable: it is the same function whether it is
called by Executor (calculating path) or DirectSolver (reasoning path).
Only the permission mode changes.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agents.qa.executor import Executor
from src.agents.qa.solver import DirectSolver
from src.config import Configuration
from src.tools import ToolErrorType, ToolResult
from src.tools.web_search import (
    WebSearchPermissionRequired,
    get_web_search_permission,
    web_search,
    web_search_permission,
)


@pytest.fixture
def config():
    cfg = MagicMock(spec=Configuration)
    cfg.llm_model_id = "deepseek-chat"
    cfg.llm_api_key = "sk-test"
    cfg.llm_base_url = "https://api.test.com"
    cfg.llm_temperature = 0.0
    cfg.llm_max_tokens = 6000
    return cfg


# ── Tool-level gate ────────────────────────────────────────────────────

class TestToolPermission:
    def test_default_is_allow(self):
        assert get_web_search_permission() == "allow"

    @pytest.mark.asyncio
    async def test_ask_raises_with_query(self):
        with web_search_permission("ask"):
            with pytest.raises(WebSearchPermissionRequired) as info:
                await web_search("2026 诺贝尔物理学奖")
        assert info.value.queries == ["2026 诺贝尔物理学奖"]

    @pytest.mark.asyncio
    async def test_deny_returns_declined_result_without_network(self):
        with web_search_permission("deny"), patch.dict(
            "os.environ", {"TAVILY_API_KEY": "tvly-test"},
        ), patch("tavily.TavilyClient") as client_cls:
            result = await web_search("最新版本")
        client_cls.assert_not_called()
        assert result.is_error
        assert "未授权" in result.content
        assert result.error_detail == "user_denied"

    @pytest.mark.asyncio
    async def test_allowed_but_unconfigured_reports_missing_key(self):
        with web_search_permission("allow"), patch.dict(
            "os.environ", {"TAVILY_API_KEY": ""},
        ):
            result = await web_search("q")
        assert result.error == ToolErrorType.NOT_CONFIGURED
        assert "TAVILY_API_KEY" in result.content

    def test_context_manager_restores_previous_mode(self):
        with web_search_permission("deny"):
            assert get_web_search_permission() == "deny"
        assert get_web_search_permission() == "allow"

    def test_unknown_mode_falls_back_to_ask(self):
        with web_search_permission("whatever"):
            assert get_web_search_permission() == "ask"


# ── DirectSolver (reasoning path) ──────────────────────────────────────

def _empty_rag():
    async def fake_rag(query, filter_docs=None, force_full=False,
                       owner_id=""):
        return ToolResult(
            tool_name="rag_search", query=query,
            content="未找到相关内容", error=ToolErrorType.EMPTY_RESULT,
        )
    return fake_rag


class TestDirectSolverWebSearch:
    @pytest.mark.asyncio
    async def test_empty_rag_asks_before_searching(self, config):
        solver = DirectSolver(config)
        solver._llm = MagicMock()
        web = AsyncMock(side_effect=WebSearchPermissionRequired(["库仑定律"]))
        solver._tools = {
            "rag_skill": {"func": _empty_rag()},
            "web_search": {"func": web},
        }

        with web_search_permission("ask"):
            with pytest.raises(WebSearchPermissionRequired):
                await solver._answer("库仑定律", None, None)

        web.assert_awaited_once_with(query="库仑定律")

    @pytest.mark.asyncio
    async def test_empty_rag_uses_web_results_when_allowed(self, config):
        solver = DirectSolver(config)
        solver._llm = MagicMock()
        solver._llm_retry = AsyncMock(return_value=type(
            "R", (), {"content": "根据网络资料，库仑定律为 F=kq1q2/r²。"},
        )())
        web = AsyncMock(return_value=ToolResult(
            tool_name="web_search", query="库仑定律",
            content="=== 网络搜索结果 ===\n**库仑定律** ...",
        ))
        solver._tools = {
            "rag_skill": {"func": _empty_rag()},
            "web_search": {"func": web},
        }

        with web_search_permission("allow"):
            result = await solver._answer("库仑定律", None, None)

        assert result["route"] == "done"
        assert "库仑定律" in result["reply"]
        assert any(tc["tool"] == "web_search" for tc in result["tool_calls"])

    @pytest.mark.asyncio
    async def test_empty_rag_with_denial_returns_guidance(self, config):
        solver = DirectSolver(config)
        solver._llm = MagicMock()
        web = AsyncMock(return_value=ToolResult(
            tool_name="web_search", query="q",
            content="（用户未授权本次联网搜索）",
            error=ToolErrorType.NOT_CONFIGURED, error_detail="user_denied",
        ))
        solver._tools = {
            "rag_skill": {"func": _empty_rag()},
            "web_search": {"func": web},
        }

        with web_search_permission("deny"):
            result = await solver._answer("库仑定律", None, None)

        assert result["route"] == "empty_result"
        assert "未授权" in result["reply"]
        web.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_web_hint_skips_local_retrieval(self, config):
        solver = DirectSolver(config)
        solver._llm = MagicMock()
        solver._llm_retry = AsyncMock(return_value=type(
            "R", (), {"content": "来自网络的回答"},
        )())
        rag = AsyncMock()
        web = AsyncMock(return_value=ToolResult(
            tool_name="web_search", query="2026 诺贝尔奖",
            content="=== 网络搜索结果 ===\n获奖者 ...",
        ))
        solver._tools = {
            "rag_skill": {"func": rag},
            "web_search": {"func": web},
        }

        with web_search_permission("allow"):
            result = await solver._answer(
                "2026 年诺贝尔物理学奖是谁", None, None,
                tool_hint="web_search",
            )

        assert result["route"] == "done"
        web.assert_awaited_once()
        rag.assert_not_awaited()


# ── Executor (calculating path) ────────────────────────────────────────

class TestExecutorWebSearch:
    @pytest.mark.asyncio
    async def test_think_choosing_web_search_raises_for_approval(self, config):
        executor = Executor(config)
        executor._think = AsyncMock(return_value={
            "needs_search": True,
            "tool": "web_search",
            "keywords": ["2026 年最新进展"],
            "conclusion": "",
        })

        sub = {"id": 1, "question": "这个领域 2026 年有什么新进展", "depends_on": []}
        with web_search_permission("ask"):
            with pytest.raises(WebSearchPermissionRequired) as info:
                await executor._execute_sub_question(sub, {}, None, "原始问题")

        assert info.value.queries == ["2026 年最新进展"]

    @pytest.mark.asyncio
    async def test_deny_is_passed_to_the_llm_as_a_denial_note(self, config):
        executor = Executor(config)
        executor._think = AsyncMock(return_value={
            "needs_search": True,
            "tool": "web_search",
            "keywords": ["最新进展"],
            "conclusion": "",
        })
        executor._synthesize = AsyncMock(return_value="仅基于教材的回答")
        web = AsyncMock(return_value=ToolResult(
            tool_name="web_search", query="最新进展",
            content="（用户未授权本次联网搜索，请仅基于教材和已有资料回答）",
            error=ToolErrorType.NOT_CONFIGURED, error_detail="user_denied",
        ))
        executor._tools = {"web_search": {"func": web}}

        sub = {"id": 1, "question": "最新进展", "depends_on": []}
        with web_search_permission("deny"):
            record = await executor._execute_sub_question(sub, {}, None, "原始问题")

        web.assert_awaited_once()
        assert record["conclusion"] == "仅基于教材的回答"
