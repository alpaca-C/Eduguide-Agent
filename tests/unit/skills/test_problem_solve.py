"""Unit tests for ProblemSolveSkill — properties and execute()."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.skills.problem_solve import ProblemSolveSkill
from src.skills.skill_base import SkillInput, SkillOutput


@pytest.fixture
def skill(mock_qa_system):
    """Create a ProblemSolveSkill wrapping a mock QASystem."""
    return ProblemSolveSkill(mock_qa_system)


class TestProblemSolveProperties:
    """Meta properties exposed to Supervisor via SkillMeta."""

    def test_name(self, skill):
        assert skill.name == "problem_solve"

    def test_trigger_is_default(self, skill):
        assert skill.trigger == "default"

    def test_description_not_empty(self, skill):
        assert len(skill.description) > 30
        assert "教材答疑" in skill.description or "QA" in skill.description

    def test_examples_include_physics_questions(self, skill):
        assert len(skill.examples) >= 3
        assert any("库仑" in e or "高斯" in e or "麦克斯韦" in e for e in skill.examples)


class TestProblemSolveExecute:
    """Skill execution — delegates to QASystem with correct params."""

    @pytest.fixture
    def valid_input(self):
        return SkillInput(
            question="什么是库仑定律",
            params={
                "doc_filter": {"doc1"},
                "tutor_mode": False,
                "chat_history": [],
                "session_id": "sess1",
                "user_id": "user1",
            },
        )

    @pytest.mark.asyncio
    async def test_delegates_to_qa_system(self, skill, mock_qa_system, valid_input):
        result = await skill.execute(valid_input)

        mock_qa_system.answer.assert_awaited_once()
        assert result.success is True
        assert result.reply == "基于教材，库仑定律描述了..."
        assert result.rounds == 2
        assert result.route == "reasoning"

    @pytest.mark.asyncio
    async def test_passes_doc_filter(self, skill, mock_qa_system, valid_input):
        await skill.execute(valid_input)

        call_kwargs = mock_qa_system.answer.await_args.kwargs
        assert call_kwargs["doc_filter"] == {"doc1"}

    @pytest.mark.asyncio
    async def test_passes_tutor_mode_false_by_default(self, skill, mock_qa_system):
        input = SkillInput(question="test?", params={})
        await skill.execute(input)

        call_kwargs = mock_qa_system.answer.await_args.kwargs
        assert call_kwargs["tutor_mode"] is False

    @pytest.mark.asyncio
    async def test_passes_tutor_mode_true(self, skill, mock_qa_system):
        input = SkillInput(question="test?", params={"tutor_mode": True})
        await skill.execute(input)

        call_kwargs = mock_qa_system.answer.await_args.kwargs
        assert call_kwargs["tutor_mode"] is True

    @pytest.mark.asyncio
    async def test_passes_memory_context(self, skill, mock_qa_system, valid_input):
        memory = MagicMock()
        valid_input.memory_context = memory
        await skill.execute(valid_input)

        call_kwargs = mock_qa_system.answer.await_args.kwargs
        assert call_kwargs["memory_context"] is memory

    @pytest.mark.asyncio
    async def test_passes_session_and_user_id(self, skill, mock_qa_system):
        input = SkillInput(question="test?", params={
            "session_id": "abc123",
            "user_id": "user42",
        })
        await skill.execute(input)

        call_kwargs = mock_qa_system.answer.await_args.kwargs
        assert call_kwargs["session_id"] == "abc123"
        assert call_kwargs["user_id"] == "user42"

    @pytest.mark.asyncio
    async def test_error_returns_failure_output(self, mock_qa_system_error, valid_input):
        skill = ProblemSolveSkill(mock_qa_system_error)
        result = await skill.execute(valid_input)

        assert result.success is False
        assert "出错" in result.reply or "QA pipeline" in result.reply
        assert result.error != ""

    @pytest.mark.asyncio
    async def test_missing_reply_in_result_defaults_to_empty(self, skill, mock_qa_system, valid_input):
        mock_qa_system.answer.return_value = {}
        result = await skill.execute(valid_input)

        assert result.reply == ""
        assert result.route == "unknown"

    @pytest.mark.asyncio
    async def test_default_params_when_empty_dict(self, skill, mock_qa_system):
        input = SkillInput(question="bare question")
        result = await skill.execute(input)

        assert result.success is True
        call_kwargs = mock_qa_system.answer.await_args.kwargs
        assert call_kwargs["doc_filter"] is None
        assert call_kwargs["tutor_mode"] is False
        assert call_kwargs["chat_history"] == []
