"""Unit tests for ExerciseTutorSkill — execute() with mocked deps.

Note: tests/unit/test_exercise_tutor.py covers property-level assertions
(name, trigger, description, examples, prompt constant).
This file covers the execute() flow: rag_search → Socratic LLM.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.skills.exercise_tutor import ExerciseTutorSkill
from src.skills.skill_base import SkillInput, SkillOutput


@pytest.fixture
def skill(mock_config):
    return ExerciseTutorSkill(mock_config)


@pytest.fixture
def input_with_history():
    return SkillInput(
        question="这道物理题我把已知量列出来了但不知道下一步用哪个公式",
        params={
            "doc_filter": {"physics_ch3"},
            "chat_history": [{"role": "user", "content": "课前问题"}],
            "history_ctx": "用户：课前问题",
        },
    )


class TestExerciseTutorExecute:
    """ExerciseTutorSkill.execute() with mocked dependencies."""

    @pytest.mark.asyncio
    async def test_execute_with_rag_and_llm(self, skill, input_with_history):
        """Full flow: rag_search returns content → LLM produces Socratic reply."""
        mock_rag_result = MagicMock()
        mock_rag_result.content = "库仑定律：F = kQq/r²，适用于点电荷。"

        mock_rag_func = AsyncMock(return_value=mock_rag_result)
        mock_tools = {"rag_search": {"func": mock_rag_func}}

        mock_llm = MagicMock()
        mock_llm_resp = MagicMock()
        mock_llm_resp.content = "你是卡在了公式选择这一步对吗？先回忆一下电场力的定义..."
        mock_llm.ainvoke = AsyncMock(return_value=mock_llm_resp)

        with patch("src.skills.exercise_tutor.skill.get_tool_registry", return_value=mock_tools), \
             patch("src.skills.exercise_tutor.skill.create_llm", return_value=mock_llm):
            result = await skill.execute(input_with_history)

        assert result.success is True
        assert result.route == "tutor"
        assert result.rounds == 1
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["tool"] == "rag_search"
        assert "公式" in result.reply or "卡" in result.reply

    @pytest.mark.asyncio
    async def test_rag_search_not_registered_graceful_degrade(self, skill, input_with_history):
        """When rag_search is not in tool registry, still works with empty observations."""
        mock_tools = {}  # empty — no tools registered

        mock_llm = MagicMock()
        mock_llm_resp = MagicMock()
        mock_llm_resp.content = "没关系，我们一步步来。先看题目给了什么条件？"
        mock_llm.ainvoke = AsyncMock(return_value=mock_llm_resp)

        with patch("src.skills.exercise_tutor.skill.get_tool_registry", return_value=mock_tools), \
             patch("src.skills.exercise_tutor.skill.create_llm", return_value=mock_llm):
            result = await skill.execute(input_with_history)

        assert result.success is True
        assert len(result.tool_calls) == 0

    @pytest.mark.asyncio
    async def test_rag_search_exception_graceful_degrade(self, skill, input_with_history):
        """When rag_search raises, observations get a fallback message — still produce reply."""
        mock_rag_func = AsyncMock(side_effect=ConnectionError("Vector DB down"))
        mock_tools = {"rag_search": {"func": mock_rag_func}}

        mock_llm = MagicMock()
        mock_llm_resp = MagicMock()
        mock_llm_resp.content = "虽然暂时没检索到教材，但我们可以先用通用方法..."
        mock_llm.ainvoke = AsyncMock(return_value=mock_llm_resp)

        with patch("src.skills.exercise_tutor.skill.get_tool_registry", return_value=mock_tools), \
             patch("src.skills.exercise_tutor.skill.create_llm", return_value=mock_llm):
            result = await skill.execute(input_with_history)

        assert result.success is True
        assert len(result.tool_calls) == 0  # search was attempted but failed

    @pytest.mark.asyncio
    async def test_rag_result_empty_content(self, skill, input_with_history):
        """When rag_search returns empty content, uses fallback observations."""
        mock_rag_result = MagicMock()
        mock_rag_result.content = ""  # empty

        mock_rag_func = AsyncMock(return_value=mock_rag_result)
        mock_tools = {"rag_search": {"func": mock_rag_func}}

        mock_llm = MagicMock()
        mock_llm_resp = MagicMock()
        mock_llm_resp.content = "没有教材内容也可以，我们先看题目..."
        mock_llm.ainvoke = AsyncMock(return_value=mock_llm_resp)

        with patch("src.skills.exercise_tutor.skill.get_tool_registry", return_value=mock_tools), \
             patch("src.skills.exercise_tutor.skill.create_llm", return_value=mock_llm):
            result = await skill.execute(input_with_history)

        assert result.success is True
        # tool call logged but content was empty
        assert result.tool_calls[0]["result_len"] == 0

    @pytest.mark.asyncio
    async def test_llm_exception_returns_failure(self, skill, input_with_history):
        """When LLM fails, return SkillOutput with success=False."""
        mock_rag_result = MagicMock()
        mock_rag_result.content = "一些教材内容"
        mock_rag_func = AsyncMock(return_value=mock_rag_result)
        mock_tools = {"rag_search": {"func": mock_rag_func}}

        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(side_effect=RuntimeError("LLM timeout"))

        with patch("src.skills.exercise_tutor.skill.get_tool_registry", return_value=mock_tools), \
             patch("src.skills.exercise_tutor.skill.create_llm", return_value=mock_llm):
            result = await skill.execute(input_with_history)

        assert result.success is False
        assert result.error != ""
        assert "出错" in result.reply

    @pytest.mark.asyncio
    async def test_pass_doc_filter_to_rag_search(self, skill, input_with_history):
        """Verify doc_filter is forwarded to the rag_search tool."""
        mock_rag_result = MagicMock()
        mock_rag_result.content = "..."
        mock_rag_func = AsyncMock(return_value=mock_rag_result)
        mock_tools = {"rag_search": {"func": mock_rag_func}}

        mock_llm = MagicMock()
        mock_llm_resp = MagicMock()
        mock_llm_resp.content = "好的"
        mock_llm.ainvoke = AsyncMock(return_value=mock_llm_resp)

        with patch("src.skills.exercise_tutor.skill.get_tool_registry", return_value=mock_tools), \
             patch("src.skills.exercise_tutor.skill.create_llm", return_value=mock_llm):
            await skill.execute(input_with_history)

        call_kwargs = mock_rag_func.await_args.kwargs
        assert call_kwargs["filter_docs"] == {"physics_ch3"}

    @pytest.mark.asyncio
    async def test_default_params_when_empty(self, skill, mock_config):
        """Minimal input — only question, no params."""
        input = SkillInput(question="这题怎么做？")

        mock_rag_result = MagicMock()
        mock_rag_result.content = "无关内容"
        mock_rag_func = AsyncMock(return_value=mock_rag_result)
        mock_tools = {"rag_search": {"func": mock_rag_func}}

        mock_llm = MagicMock()
        mock_llm_resp = MagicMock()
        mock_llm_resp.content = "好的，我引导你..."
        mock_llm.ainvoke = AsyncMock(return_value=mock_llm_resp)

        with patch("src.skills.exercise_tutor.skill.get_tool_registry", return_value=mock_tools), \
             patch("src.skills.exercise_tutor.skill.create_llm", return_value=mock_llm):
            result = await skill.execute(input)

        assert result.success is True
        assert result.route == "tutor"
