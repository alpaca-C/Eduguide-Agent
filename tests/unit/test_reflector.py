# Unit tests for Reflector (answer quality reviewer)

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agents.base import AgentInput
from src.agents.qa.reflector import Reflector
from src.config import Configuration

# ── Fixtures ───────────────────────────────────────────────────────────

@pytest.fixture
def config():
    """Create a mocked Configuration."""
    config = MagicMock(spec=Configuration)
    config.llm_model_id = "deepseek-chat"
    config.llm_api_key = "sk-test"
    config.llm_base_url = "https://api.test.com"
    config.llm_temperature = 0.0
    config.llm_max_tokens = 6000
    return config


@pytest.fixture
def reflector(config):
    """Create a Reflector with mocked LLM."""
    agent = Reflector(config)
    # Replace the internal LLM with a mock
    agent._llm = MagicMock()
    return agent


# ── Helper ─────────────────────────────────────────────────────────────

def _make_llm_response(json_data: dict) -> MagicMock:
    """Create a mock LLM response containing JSON text."""
    resp = MagicMock()
    resp.content = json.dumps(json_data, ensure_ascii=False)
    return resp


# ========================================================================
# _parse_json
# ========================================================================

class TestParseJson:
    """Tests for Reflector._parse_json() static method."""

    def test_parse_valid_json_in_text(self):
        """Should extract JSON from text containing additional content."""
        text = 'Some prefix text\n{"verdict": "SUFFICIENT", "reason": "OK"}\nsuffix'
        result = Reflector._parse_json(text)
        assert result["verdict"] == "SUFFICIENT"
        assert result["reason"] == "OK"

    def test_parse_pure_json(self):
        """Should parse pure JSON string."""
        text = '{"verdict": "INSUFFICIENT", "missing": ["gap1"]}'
        result = Reflector._parse_json(text)
        assert result["verdict"] == "INSUFFICIENT"
        assert result["missing"] == ["gap1"]

    def test_parse_malformed_json_falls_back(self):
        """Malformed JSON should return SUFFICIENT fallback."""
        result = Reflector._parse_json("not json at all {broken")
        assert result["verdict"] == "SUFFICIENT"
        assert "JSON parse failed" in result["reason"]

    def test_parse_no_braces_falls_back(self):
        """Text with no braces should return SUFFICIENT fallback."""
        result = Reflector._parse_json("just plain text, no JSON here")
        assert result["verdict"] == "SUFFICIENT"

    def test_parse_with_newlines_in_json(self):
        """Should handle JSON with embedded newlines."""
        text = '''{"verdict": "INSUFFICIENT",
        "missing": ["item1", "item2"],
        "reason": "回答不完整"}'''
        result = Reflector._parse_json(text)
        assert result["verdict"] == "INSUFFICIENT"
        assert len(result["missing"]) == 2

    def test_parse_returns_all_expected_keys(self):
        """The returned dict should have verdict, missing, suggested_queries, issues, reason."""
        text = '{"verdict": "SUFFICIENT"}'
        result = Reflector._parse_json(text)
        # Even incomplete JSON gets defaults from the fallback
        assert "verdict" in result

    def test_parse_latex_final_answer(self):
        """A single LaTeX backslash must not empty the final answer."""
        text = '{"final_answer": "答案为 \\frac{14}{3}", "verdict": "SUFFICIENT"}'
        result = Reflector._parse_json(text)
        assert result["verdict"] == "SUFFICIENT"
        assert result["final_answer"] == r"答案为 \frac{14}{3}"


# ========================================================================
# review_all / run
# ========================================================================

class TestReviewAllAttachmentContext:
    """Session attachment evidence is visible to the Reflector only."""

    @pytest.mark.asyncio
    async def test_attachment_context_reaches_reflector_prompt(self, reflector):
        reflector._llm_retry = AsyncMock(return_value=_make_llm_response({
            "final_answer": "有图", "verdict": "SUFFICIENT",
            "missing": [], "suggested_queries": [], "issues": [],
        }))

        result = await reflector.review_all(
            "这个示例有图吗",
            [{"id": "s1", "question": "示例", "conclusion": "教材未说明"}],
            attachment_context="=== 本次会话附件资料 ===\n[第 14 页]\nboundary example",
        )

        messages = reflector._llm_retry.call_args[0][0]
        system = messages[0].content
        assert "本次会话附件资料" in system
        assert "boundary example" in system
        assert result["verdict"] == "SUFFICIENT"

    @pytest.mark.asyncio
    async def test_no_attachment_context_leaves_prompt_clean(self, reflector):
        reflector._llm_retry = AsyncMock(return_value=_make_llm_response({
            "verdict": "SUFFICIENT",
        }))

        await reflector.review_all("什么是AI", [])

        messages = reflector._llm_retry.call_args[0][0]
        assert "本次会话附件资料" not in messages[0].content


class TestRun:
    """Tests for Reflector.run() method."""

    @pytest.mark.asyncio
    async def test_run_success(self, reflector):
        """run() should extract metadata from AgentInput and return AgentOutput."""
        reflector._llm_retry = MagicMock()
        reflector._llm_retry.return_value = _make_llm_response({
            "verdict": "SUFFICIENT",
            "missing": [],
            "suggested_queries": [],
            "issues": [],
            "reason": "OK",
        })

        inp = AgentInput(metadata={
            "question": "什么是AI",
            "answer": "AI是人工智能...",
            "observations": "搜索结果...",
        })

        result = await reflector.run(inp)

        assert result.success is True
        assert result.metadata["verdict"] == "SUFFICIENT"

    @pytest.mark.asyncio
    async def test_run_failure_returns_sufficient_fallback(self, reflector):
        """When review crashes, run() should return SUFFICIENT to avoid infinite loop."""
        reflector._llm_retry = AsyncMock(side_effect=Exception("LLM crashed"))

        inp = AgentInput(metadata={
            "question": "Q", "answer": "A", "observations": "O",
        })

        result = await reflector.run(inp)

        assert result.success is True  # Not False — safe fallback
        assert result.metadata["verdict"] == "SUFFICIENT"
        assert "Review failed" in result.metadata["reason"]
