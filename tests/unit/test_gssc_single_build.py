"""GSSC is built once per request and shared by every QA agent.

Regression guard for the per-agent rebuild: answer() used to call
_build_structured() for Rewriter, Router, Solver, Planner and Reflector
separately (2-7 Gather passes per request).
"""

from __future__ import annotations

import types

from src.agents.base import AgentOutput
from src.agents.qa.orchestrator import QASystem
from src.context_builder import ContextRouter
from src.context_builder.schema import StructuredPrompt


class FakeRewriter:
    def __init__(self):
        self.seen = []

    async def rewrite(self, question, history="", structured_prompt=None):
        self.seen.append(structured_prompt)
        return ["keyword"]


class FakeRouter:
    def __init__(self, difficulty="reasoning"):
        self.difficulty = difficulty
        self.seen = []

    async def run(self, input):
        self.seen.append(input.metadata.get("structured_prompt"))
        return AgentOutput(success=True, metadata={
            "difficulty": self.difficulty,
            "decomposition": [],
        })

    async def direct_answer(self, question, history_ctx=""):
        return "直接回答"


class FakeSolver:
    def __init__(self):
        self.seen = []

    async def run(self, input):
        self.seen.append(input.metadata.get("structured_prompt"))
        return AgentOutput(success=True, metadata={
            "route": "done", "reply": "answer", "tool_calls": [],
        })


class FakePlanner:
    def __init__(self):
        self.seen = []
        self.solve_seen = []
        self.attachment_contexts = []

    async def plan(self, question, feedback="", history_ctx="",
                   seed_decomposition=None, planner_ctx=None,
                   structured_prompt=None, owner_id="", attachment_context=""):
        self.seen.append(structured_prompt)
        self.attachment_contexts.append(attachment_context)
        return [{"id": 1, "question": "sub", "depends_on": []}]

    async def solve(self, question, observations, history_ctx="",
                    solver_ctx=None, reasoning_feedback="",
                    structured_prompt=None):
        self.solve_seen.append((observations, structured_prompt))
        return "merged"


class FakeExecutor:
    def __init__(self):
        self.seen = []
        self.records = None

    async def execute(self, plan, doc_filter=None, original_question="",
                      structured_prompt=None, doc_catalog=None,
                      owner_id=""):
        self.seen.append(structured_prompt)
        return self.records or [{
            "id": 1, "question": "sub", "dependencies": [],
            "needed_search": False, "tool_used": "", "keywords_used": [],
            "search_results": [], "conclusion": "conclusion",
        }]


def _make_agent(difficulty="reasoning"):
    """Build a QASystem without __init__ (no real LLM clients)."""
    agent = QASystem.__new__(QASystem)
    agent._user_id = ""
    agent._gssc = None
    agent._ctx_router = ContextRouter()
    agent._memory = None
    agent._rag_skill = None
    agent._rewriter = FakeRewriter()
    agent._router = FakeRouter(difficulty)
    agent._solver = FakeSolver()
    agent._planner = FakePlanner()
    agent._executor = FakeExecutor()
    return agent


def _install_build(agent, sentinel):
    """Replace _build_structured with a counter returning `sentinel`."""
    builds = []

    async def fake_build(self, *args, **kwargs):
        builds.append((args, kwargs))
        return sentinel

    agent._build_structured = types.MethodType(fake_build, agent)
    return builds


async def test_reasoning_builds_once_and_shares_same_object():
    sentinel = StructuredPrompt(sections={"task": "q"})
    agent = _make_agent("reasoning")
    builds = _install_build(agent, sentinel)

    result = await agent.answer("问题", session_id="s1")

    assert result["route"] == "reasoning"
    assert len(builds) == 1
    assert agent._rewriter.seen == [sentinel]
    assert agent._router.seen == [sentinel]
    assert agent._solver.seen == [sentinel]


async def test_trivial_also_builds_once():
    sentinel = StructuredPrompt(sections={"task": "q"})
    agent = _make_agent("trivial")
    builds = _install_build(agent, sentinel)

    result = await agent.answer("你好", session_id="s1")

    assert result["route"] == "trivial"
    assert len(builds) == 1
    assert agent._rewriter.seen == [sentinel]
    assert agent._router.seen == [sentinel]


async def test_calculating_planner_executor_share_context_without_reflector():
    sentinel = StructuredPrompt(sections={"task": "q"})
    agent = _make_agent("calculating")
    builds = _install_build(agent, sentinel)

    result = await agent.answer("复杂问题", session_id="s1")

    assert result["route"] == "calculating"
    assert result["reply"] == "conclusion"
    assert len(builds) == 1
    assert agent._planner.seen == [sentinel]
    assert agent._executor.seen == [sentinel]


async def test_calculating_merges_multiple_subquestions_without_reflector():
    sentinel = StructuredPrompt(sections={"task": "q"})
    agent = _make_agent("calculating")
    _install_build(agent, sentinel)
    agent._executor.records = [
        {"id": 1, "question": "a", "conclusion": "A"},
        {"id": 2, "question": "b", "conclusion": "B"},
    ]

    result = await agent.answer("复杂问题", session_id="s1")

    assert result["route"] == "calculating"
    assert result["reply"] == "merged"
    assert agent._planner.solve_seen
    assert "A" in agent._planner.solve_seen[0][0]
    assert "B" in agent._planner.solve_seen[0][0]


async def test_calculating_attachment_context_reaches_merge():
    sentinel = StructuredPrompt(sections={"task": "q"})
    agent = _make_agent("calculating")
    _install_build(agent, sentinel)

    result = await agent.answer(
        "附件里说了什么", session_id="s1",
        attachment_context="附件原文：答案是 42",
    )

    assert result["route"] == "calculating"
    assert result["reply"] == "merged"
    assert "答案是 42" in agent._planner.solve_seen[0][0]
    assert agent._planner.attachment_contexts == ["附件原文：答案是 42"]


async def test_injected_structured_prompt_skips_build():
    sentinel = StructuredPrompt(sections={"task": "q"})
    agent = _make_agent("reasoning")
    builds = _install_build(agent, sentinel)

    result = await agent.answer("问题", session_id="s1", structured_prompt=sentinel)

    assert result["route"] == "reasoning"
    assert builds == []
    assert agent._rewriter.seen == [sentinel]
    assert agent._router.seen == [sentinel]
    assert agent._solver.seen == [sentinel]
