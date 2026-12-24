# Unit tests for the per-request LLM budget (harness).
#
# Covers: call ceiling, token ceiling, inactive (non-request) calls,
# the final-answer exemption, no-retry on BudgetExceeded, and the two
# fan-out callers that stop early (Executor, DirectSolver synthesis).

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src import harness
from src.harness import (
    BudgetExceeded,
    budget_exempt,
    get_hook_manager,
    init_hooks,
)


def _ctx() -> harness.LLMHookContext:
    return harness.LLMHookContext(
        request_id="test-budget", agent_name="Test", model="m", message_count=1,
    )


@pytest.fixture(autouse=True)
def budget_env():
    # Registers the counting hooks once (init_hooks is idempotent).
    init_hooks()
    manager = get_hook_manager()
    manager.set_budget(30, 80000)
    manager.begin_request("test-budget")
    yield manager
    manager.set_budget(30, 80000)


def _config() -> MagicMock:
    cfg = MagicMock()
    cfg.llm_model_id = "deepseek-chat"
    cfg.llm_api_key = "sk-test"
    cfg.llm_base_url = "https://api.test.com"
    cfg.llm_temperature = 0.0
    cfg.llm_max_tokens = 6000
    return cfg


# ── Harness enforcement ────────────────────────────────────────────────

class TestBudgetEnforcement:
    @pytest.mark.asyncio
    async def test_call_ceiling_raises_and_flags(self, budget_env):
        budget_env.set_budget(2, 0)

        await budget_env.fire_before_llm(_ctx())
        await budget_env.fire_before_llm(_ctx())

        with pytest.raises(BudgetExceeded) as exc:
            await budget_env.fire_before_llm(_ctx())

        assert exc.value.reason == "llm_calls"
        counters = harness._request_counters.get()
        assert counters.llm_calls == 2  # blocked call is not counted
        assert counters.budget_exceeded is True

    @pytest.mark.asyncio
    async def test_token_ceiling_raises(self, budget_env):
        budget_env.set_budget(0, 100)
        counters = harness._request_counters.get()
        counters.prompt_tokens = 70
        counters.completion_tokens = 40

        with pytest.raises(BudgetExceeded) as exc:
            await budget_env.fire_before_llm(_ctx())

        assert exc.value.reason == "tokens"

    @pytest.mark.asyncio
    async def test_calls_outside_a_request_are_not_capped(self, budget_env):
        """Importing/summarizing at startup must not hit a request budget."""
        budget_env.set_budget(1, 0)
        harness._request_counters.set(
            harness.RequestCounters(active=False, llm_calls=999)
        )

        await budget_env.fire_before_llm(_ctx())  # must not raise

    @pytest.mark.asyncio
    async def test_budget_exempt_allows_the_final_call(self, budget_env):
        budget_env.set_budget(1, 0)
        await budget_env.fire_before_llm(_ctx())

        with pytest.raises(BudgetExceeded):
            await budget_env.fire_before_llm(_ctx())

        with budget_exempt():
            await budget_env.fire_before_llm(_ctx())  # must not raise

    @pytest.mark.asyncio
    async def test_budget_exhausted_helper_matches_enforcement(self, budget_env):
        budget_env.set_budget(1, 0)
        assert harness.budget_exhausted() is False
        await budget_env.fire_before_llm(_ctx())
        assert harness.budget_exhausted() is True


# ── BaseAgent integration ──────────────────────────────────────────────

class TestBaseAgentBudget:
    @pytest.mark.asyncio
    async def test_llm_retry_does_not_retry_budget_exceeded(self, budget_env):
        from src.agents.qa.solver import DirectSolver

        solver = DirectSolver(_config())
        llm = MagicMock()
        llm.model_name = "deepseek-chat"
        llm.ainvoke = AsyncMock(return_value=SimpleNamespace(
            content="ok",
            response_metadata={"token_usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        ))

        budget_env.set_budget(1, 0)
        await solver._llm_retry([], llm=llm)
        with pytest.raises(BudgetExceeded):
            await solver._llm_retry([], llm=llm)

        assert llm.ainvoke.await_count == 1  # second call was blocked, not retried

    @pytest.mark.asyncio
    async def test_solver_synthesis_is_exempt(self, budget_env):
        """Even with the budget spent, the user still gets an answer."""
        from src.agents.qa.solver import DirectSolver
        from src.tools import ToolResult

        solver = DirectSolver(_config())
        llm = MagicMock()
        llm.model_name = "deepseek-chat"
        llm.ainvoke = AsyncMock(return_value=SimpleNamespace(
            content="综合答案",
            response_metadata={"token_usage": {"prompt_tokens": 5, "completion_tokens": 5}},
        ))
        solver._make_llm = lambda **kwargs: llm
        solver._tools = {
            "rag_skill": {
                "name": "rag_skill",
                "func": AsyncMock(return_value=ToolResult(
                    tool_name="rag_search", query="q", content="有效资料",
                )),
            }
        }

        budget_env.set_budget(1, 0)
        await budget_env.fire_before_llm(_ctx())  # spend the request budget

        result = await solver._answer(
            "问题", doc_filter=None, chat_history=None, normalized_queries=["q"],
        )

        assert result["route"] == "done"
        assert result["reply"] == "综合答案"

    @pytest.mark.asyncio
    async def test_executor_skips_remaining_rounds(self, budget_env):
        from src.agents.qa.executor import Executor

        executor = Executor(_config())
        executor._execute_sub_question = AsyncMock()

        budget_env.set_budget(1, 0)
        await budget_env.fire_before_llm(_ctx())

        results = await executor.execute(
            [{"id": 1, "question": "子问题", "depends_on": []}],
        )

        assert results == []
        executor._execute_sub_question.assert_not_awaited()
