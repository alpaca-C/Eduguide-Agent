"""ReAct baseline loop, using a fake LLM (no network)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.config import Configuration
from src.evaluation.math_eval.arms import DirectArm, ReactArm, _parse_action


class FakeLLM:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[list] = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        if not self.responses:
            raise AssertionError("fake LLM ran out of responses")
        return SimpleNamespace(content=self.responses.pop(0), response_metadata={})


@pytest.fixture
def config():
    return Configuration(
        llm_api_key="test-key",
        llm_base_url="http://127.0.0.1:1",
        llm_model_id="test-model",
        monitoring_enabled=False,
    )


class TestReactLoop:
    @pytest.mark.asyncio
    async def test_calculator_then_final(self, config):
        llm = FakeLLM([
            'Thought: 需要计算。\n{"action":"tool","tool":"calculator","input":"6*7"}',
            'Thought: 得到结果。\n{"action":"final","answer":"42"}',
        ])
        arm = ReactArm(config, max_steps=5, llm=llm)

        result = await arm.answer("6×7 等于多少？")

        assert result.success
        assert result.answer == "42"
        assert result.rounds == 2
        assert result.tool_calls == 1
        assert any("Observation: 42" in m.content for m in llm.calls[1])

    @pytest.mark.asyncio
    async def test_max_steps_stops_the_loop(self, config):
        llm = FakeLLM([
            '{"action":"tool","tool":"calculator","input":"1+1"}',
            '{"action":"tool","tool":"calculator","input":"2+2"}',
        ])
        arm = ReactArm(config, max_steps=2, llm=llm)

        result = await arm.answer("1+1")

        assert len(llm.calls) == 2
        assert result.rounds == 2
        assert result.answer == '{"action":"tool","tool":"calculator","input":"2+2"}'

    @pytest.mark.asyncio
    async def test_unknown_tool_becomes_observation(self, config):
        llm = FakeLLM([
            '{"action":"tool","tool":"nope","input":"x"}',
            '{"action":"final","answer":"3"}',
        ])
        arm = ReactArm(config, max_steps=3, llm=llm)

        result = await arm.answer("q")

        assert result.answer == "3"
        assert any("未知工具" in e.get("observation", "") for e in result.trace)

    @pytest.mark.asyncio
    async def test_no_tools_still_answers(self, config):
        llm = FakeLLM(['{"action":"final","answer":"7"}'])
        arm = ReactArm(config, max_steps=3, tools="none", llm=llm)

        result = await arm.answer("q")

        assert result.answer == "7"
        assert result.tool_calls == 0


class TestActionParsing:
    def test_final_action(self):
        assert _parse_action('{"action":"final","answer":"1/2"}') == {
            "action": "final", "answer": "1/2",
        }

    def test_calculator_action(self):
        assert _parse_action('{"action":"calculator","input":"2+2"}') == {
            "action": "tool", "tool": "calculator", "input": "2+2",
        }

    def test_lenient_chinese_marker(self):
        assert _parse_action("最终答案：42") == {"action": "final", "answer": "42"}

    def test_latex_answer_keeps_backslash(self):
        action = _parse_action(r'{"action":"final","answer":"\frac{14}{3}"}')
        assert action == {"action": "final", "answer": r"\frac{14}{3}"}

    def test_no_action(self):
        assert _parse_action("我不知道") is None


class TestDirectArm:
    @pytest.mark.asyncio
    async def test_one_call(self, config):
        llm = FakeLLM(["推理过程……\n答案：9"])
        arm = DirectArm(config, llm=llm)

        result = await arm.answer("3×3")

        assert len(llm.calls) == 1
        assert result.answer.endswith("答案：9")
        assert result.rounds == 1
