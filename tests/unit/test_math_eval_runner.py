"""Runner: JSONL output, summary metrics, timeouts, and error isolation."""

from __future__ import annotations

import asyncio
import json

import pytest

from src.config import Configuration
from src.evaluation.math_eval.arms import ArmResult
from src.evaluation.math_eval.datasets import MathItem
from src.evaluation.math_eval.runner import records_from_jsonl, run_eval, summarize


def _item(idx: int, gold: str = "8") -> MathItem:
    return MathItem(id=f"q{idx}", question=f"question {idx}", answer=gold, dataset="sample")


class FakeArm:
    def __init__(self, system: str, answer: str = "8", sleep: float = 0.0):
        self.system = system
        self._answer = answer
        self._sleep = sleep

    async def answer(self, question: str) -> ArmResult:
        if self._sleep:
            await asyncio.sleep(self._sleep)
        return ArmResult(
            answer=self._answer,
            success=True,
            rounds=1,
            llm_calls=2,
            tool_calls=1,
            latency_ms=12.5,
        )


class BoomArm:
    async def answer(self, question: str):
        raise RuntimeError("boom")


@pytest.fixture
def config():
    return Configuration(llm_api_key="test", llm_base_url="http://127.0.0.1:1")


class TestRunEval:
    @pytest.mark.asyncio
    async def test_writes_jsonl_and_summary(self, tmp_path, config):
        output = tmp_path / "results.jsonl"
        summary = await run_eval(
            items=[_item(1), _item(2)],
            systems=["fake"],
            config=config,
            output=output,
            arm_factory=lambda system: FakeArm(system),
        )

        rows = records_from_jsonl(output)
        assert len(rows) == 2
        assert all(r["correct"] for r in rows)
        assert summary["by_system"]["fake"]["accuracy"] == 1.0
        assert summary["by_system"]["fake"]["n"] == 2
        saved = json.loads(output.with_suffix(".summary.json").read_text(encoding="utf-8"))
        assert saved["by_system"]["fake"]["correct"] == 2

    @pytest.mark.asyncio
    async def test_wrong_answer_is_recorded(self, tmp_path, config):
        output = tmp_path / "results.jsonl"
        summary = await run_eval(
            items=[_item(1, gold="9")],
            systems=["fake"],
            config=config,
            output=output,
            arm_factory=lambda system: FakeArm(system, answer="8"),
        )
        assert summary["by_system"]["fake"]["accuracy"] == 0.0
        assert records_from_jsonl(output)[0]["correct"] is False

    @pytest.mark.asyncio
    async def test_timeout_is_an_error_row(self, tmp_path, config):
        output = tmp_path / "results.jsonl"
        summary = await run_eval(
            items=[_item(1)],
            systems=["slow"],
            config=config,
            output=output,
            timeout_s=0.01,
            arm_factory=lambda system: FakeArm(system, sleep=1.0),
        )
        assert summary["by_system"]["slow"]["errors"] == 1
        assert "TimeoutError" in records_from_jsonl(output)[0]["error"]

    @pytest.mark.asyncio
    async def test_exception_is_isolated(self, tmp_path, config):
        output = tmp_path / "results.jsonl"
        summary = await run_eval(
            items=[_item(1)],
            systems=["boom"],
            config=config,
            output=output,
            arm_factory=lambda system: BoomArm(),
        )
        assert summary["by_system"]["boom"]["errors"] == 1
        assert "RuntimeError" in records_from_jsonl(output)[0]["error"]

    @pytest.mark.asyncio
    async def test_concurrency_preserves_all_rows(self, tmp_path, config):
        output = tmp_path / "results.jsonl"
        summary = await run_eval(
            items=[_item(i) for i in range(6)],
            systems=["fake"],
            config=config,
            output=output,
            concurrency=3,
            arm_factory=lambda system: FakeArm(system),
        )
        assert summary["by_system"]["fake"]["n"] == 6
        assert len(records_from_jsonl(output)) == 6


class TestSummarize:
    def test_groups_by_system_and_dataset(self):
        records = [
            {"system": "a", "dataset": "gsm8k", "correct": True, "success": True,
             "latency_ms": 10, "rounds": 1, "llm_calls": 2, "tool_calls": 1,
             "prompt_tokens": 10, "completion_tokens": 5, "answer": "1",
             "grade_method": "numeric"},
            {"system": "a", "dataset": "gsm8k", "correct": False, "success": True,
             "latency_ms": 20, "rounds": 2, "llm_calls": 4, "tool_calls": 0,
             "prompt_tokens": 20, "completion_tokens": 5, "answer": "2",
             "grade_method": "string"},
            {"system": "b", "dataset": "math", "correct": True, "success": False,
             "latency_ms": 0, "rounds": 0, "llm_calls": 0, "tool_calls": 0,
             "prompt_tokens": 0, "completion_tokens": 0, "answer": "",
             "grade_method": "none"},
        ]
        summary = summarize(records)
        assert summary["by_system"]["a"]["accuracy"] == 0.5
        assert summary["by_system"]["a"]["avg_rounds"] == 1.5
        assert summary["by_system"]["b"]["errors"] == 1
        assert summary["by_dataset"]["a"]["gsm8k"]["n"] == 2
