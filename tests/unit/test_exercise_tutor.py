"""Unit tests for ExerciseTutorSkill — properties and prompt structure."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.skills.exercise_tutor import ExerciseTutorSkill
from src.skills.exercise_tutor.prompt import EXERCISE_TUTOR_PROMPT


@pytest.fixture
def skill():
    config = MagicMock()
    return ExerciseTutorSkill(config)


class TestExerciseTutorProperties:
    def test_name(self, skill):
        assert skill.name == "exercise_tutor"

    def test_trigger_is_toggle(self, skill):
        assert skill.trigger == "toggle"

    def test_description_not_empty(self, skill):
        assert len(skill.description) > 50
        assert "苏格拉底" in skill.description or "引导" in skill.description

    def test_examples_not_empty(self, skill):
        examples = skill.examples
        assert len(examples) >= 2
        assert any("公式" in e or "思路" in e or "卡" in e for e in examples)

    def test_prompt_constant_exists(self):
        """EXERCISE_TUTOR_PROMPT is a non-empty string."""
        assert EXERCISE_TUTOR_PROMPT
        assert isinstance(EXERCISE_TUTOR_PROMPT, str)

    def test_prompt_contains_core_principles(self):
        prompt = EXERCISE_TUTOR_PROMPT
        assert "绝不直接给出答案" in prompt
        assert "场景 A" in prompt
        assert "场景 B" in prompt
        assert "场景 C" in prompt
        assert "{observations}" in prompt
        assert "{question}" in prompt
        assert "{chat_history}" in prompt


class TestExerciseTutorAttachments:
    @pytest.mark.asyncio
    async def test_attachment_context_reaches_prompt(self, skill):
        from unittest.mock import AsyncMock, patch

        from src.skills.skill_base import SkillInput

        captured = {}

        async def fake_invoke(llm, messages, **kwargs):
            captured["system"] = messages[0].content
            return type("R", (), {"content": "先从受力分析开始想一想。"})()

        attachment_ctx = "=== 本次会话附件资料（仅当前会话有效，禁止写入跨会话记忆） ===\n### 附件：题目.png\n求斜面下滑加速度。"
        with patch(
            "src.skills.exercise_tutor.skill.get_tool_registry", return_value={}
        ), patch(
            "src.skills.exercise_tutor.skill.create_llm", return_value=MagicMock()
        ), patch(
            "src.skills.exercise_tutor.skill.invoke_llm",
            AsyncMock(side_effect=fake_invoke),
        ):
            out = await skill.execute(SkillInput(
                question="这道题怎么做",
                params={"attachment_context": attachment_ctx},
            ))

        assert out.success
        assert "本次会话附件资料" in captured["system"]
        assert "求斜面下滑加速度" in captured["system"]

    @pytest.mark.asyncio
    async def test_no_attachment_context_leaves_prompt_clean(self, skill):
        from unittest.mock import AsyncMock, patch

        from src.skills.skill_base import SkillInput

        captured = {}

        async def fake_invoke(llm, messages, **kwargs):
            captured["system"] = messages[0].content
            return type("R", (), {"content": "ok"})()

        with patch(
            "src.skills.exercise_tutor.skill.get_tool_registry", return_value={}
        ), patch(
            "src.skills.exercise_tutor.skill.create_llm", return_value=MagicMock()
        ), patch(
            "src.skills.exercise_tutor.skill.invoke_llm",
            AsyncMock(side_effect=fake_invoke),
        ):
            await skill.execute(SkillInput(question="这题怎么做"))

        assert "本次会话附件资料" not in captured["system"]
