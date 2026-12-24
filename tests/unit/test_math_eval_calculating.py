"""Forced calculating arm: route override, closed-book tools, no network."""

from __future__ import annotations

import json

import pytest

from src.config import Configuration
from src.evaluation.math_eval.arms import CalculatingArm, build_arm


class FakeResponse:
    def __init__(self, content: str, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []
        self.response_metadata = {}


@pytest.fixture
def config():
    return Configuration(
        llm_api_key="test-key",
        llm_base_url="http://127.0.0.1:1",
        llm_model_id="test-model",
        monitoring_enabled=False,
    )


def _fake_retry(response: FakeResponse):
    async def fake(messages, llm=None, max_retries=2):
        return response
    return fake


class TestForcedCalculating:
    @pytest.mark.asyncio
    async def test_runs_calculating_end_to_end_with_fake_llms(self, config, monkeypatch):
        arm = CalculatingArm(config, retrieval="closed")
        qa = arm._build_qa()
        plan = json.dumps({
            "sub_questions": [{
                "id": 1,
                "question": "计算 5 + 3",
                "keywords": [],
                "tool": "rag_skill",
                "depends_on": [],
            }],
        }, ensure_ascii=False)
        qa._planner._llm_retry = _fake_retry(FakeResponse(plan))
        solver_answer = "根据题意，5 加 3 等于 8，因此最终结果是 8。"
        qa._executor._llm_retry = _fake_retry(FakeResponse(solver_answer))
        monkeypatch.setattr(arm, "_build_qa", lambda: qa)

        result = await arm.answer("小明有 5 个苹果，又买了 3 个，一共几个？")

        assert result.success
        assert result.answer == solver_answer
        assert result.rounds == 1
        assert result.metadata["route"] == "calculating"
        assert [t["step"] for t in result.trace] == ["plan", "execute"]
        execute = next(t for t in result.trace if t["step"] == "execute")
        assert execute["records"][0]["needed_search"] is False

    @pytest.mark.asyncio
    async def test_router_is_not_called(self, config, monkeypatch):
        arm = CalculatingArm(config, retrieval="closed")
        qa = arm._build_qa()
        qa._planner._llm_retry = _fake_retry(FakeResponse(json.dumps({
            "sub_questions": [{"id": 1, "question": "q", "tool": "rag_skill"}],
        })))
        qa._executor._llm_retry = _fake_retry(FakeResponse("这是一个足够长的子问题结论。"))

        async def router_must_not_run(*args, **kwargs):
            raise AssertionError("Router ran despite forced calculating route")

        qa._router.run = router_must_not_run
        monkeypatch.setattr(arm, "_build_qa", lambda: qa)

        result = await arm.answer("q")

        assert result.success

    def test_closed_book_tools_are_stubbed(self, config):
        arm = CalculatingArm(config, retrieval="closed")
        qa = arm._build_qa()

        assert qa._executor._tools["rag_skill"]["func"].__name__ == "_empty_tool"
        assert qa._solver._tools["rag_skill"]["func"].__name__ == "_empty_tool"
        assert qa._rag_skill is None

    def test_strict_mode_keeps_production_think(self, config):
        adapted = CalculatingArm(config, retrieval="closed", closed_book_mode="adapted")
        strict = CalculatingArm(config, retrieval="closed", closed_book_mode="strict")
        assert adapted._build_qa()._executor._think.__name__ == "think"
        assert strict._build_qa()._executor._think.__name__ == "_think"

    @pytest.mark.asyncio
    async def test_plan_solve_skips_reflector_llm(self, config, monkeypatch):
        arm = build_arm("plan_solve", config, retrieval="closed")
        qa = arm._build_qa()
        qa._planner._llm_retry = _fake_retry(FakeResponse(json.dumps({
            "sub_questions": [{
                "id": 1, "question": "计算 5 + 3", "keywords": [],
                "tool": "rag_skill", "depends_on": [],
            }],
        }, ensure_ascii=False)))
        solver_answer = "5 加 3 等于 8。\n最终答案：\\boxed{8}"
        qa._executor._llm_retry = _fake_retry(FakeResponse(solver_answer))

        assert not hasattr(qa, "_reflector")
        monkeypatch.setattr(arm, "_build_qa", lambda: qa)

        result = await arm.answer("小明有 5 个苹果，又买了 3 个，一共几个？")

        assert result.success
        assert result.answer == solver_answer
        assert result.rounds == 1
