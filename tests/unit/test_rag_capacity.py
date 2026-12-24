"""Deterministic overload and recovery checks without a model or HTTP server."""

import asyncio
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest

from src.agents.qa.executor import Executor
from src.agents.qa.orchestrator import QASystem
from src.agents.qa.solver import DirectSolver
from src.tools import ToolErrorType, ToolResult
from src.tools import rag_retrieval as routing
from src.tools import rag_search as rag
from src.tools.rag_capacity import RagPool, RetrievalLimit


@pytest.fixture
def pool(monkeypatch):
    for key in ("RAG_QUEUE_SIZE", "RAG_QUEUE_TIMEOUT_S", "RAG_EXECUTION_TIMEOUT_S"):
        monkeypatch.delenv(key, raising=False)
    instance = RagPool(1)
    monkeypatch.setattr(rag, "_rag_executor", instance)
    yield instance
    instance.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_full_queue_rejects_before_work_and_cancel_frees_waiter(pool):
    pool.queue_size = 1
    inside = Event()
    async with pool.slot():
        pending = asyncio.create_task(rag.run_rag_sync(inside.set))
        await asyncio.sleep(0)
        assert len(pool._waiting) == 1
        for call in (
            rag.rag_search,
            rag.rag_fullsearch,
            routing.RAGRetrievalStrategy().search,
            routing._rag_skill_search,
        ):
            busy = await asyncio.create_task(call("q"))
            assert busy.error is ToolErrorType.RATE_LIMITED
            assert busy.query == "q"
            assert busy.error_detail == "queue_full"
        batch = await asyncio.create_task(rag.run_rag_concurrent([("rag_skill", ("q",), {})]))
        assert batch[0].error_detail == "queue_full"
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert not pool._waiting
    assert await pool.run(lambda: "ok") == "ok"
    assert not inside.is_set()


@pytest.mark.asyncio
async def test_timeout_in_queue_never_executes(pool, monkeypatch):
    pool.queue_timeout = 0.025
    work = Mock()
    monkeypatch.setattr(rag, "rag_search_sync", work)
    async with pool.slot():
        result = await asyncio.create_task(rag.rag_search(query="q"))
        assert result.error == ToolErrorType.TIMEOUT
        assert result.error_detail == "queue_timeout"
        assert not pool._waiting
    assert await pool.run(lambda: 5) == 5
    work.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_live_job_keeps_slot_until_native_work_ends(pool, monkeypatch, cancel):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = Event()

    def slow(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        release.wait(4)
        return ToolResult("rag_search", "q", "late")

    monkeypatch.setattr(rag, "rag_search_sync", slow)
    pool.queue_size = 0
    pool.execution_timeout = 3 if cancel else 0.15
    task = asyncio.create_task(rag.rag_search("q"))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            result = await task
            assert result.error is ToolErrorType.TIMEOUT
            assert result.error_detail == "execution_timeout"
        assert (await rag.rag_search("other")).error_detail == "queue_full"
    finally:
        release.set()
    pool.queue_size = 1
    assert await asyncio.wait_for(pool.run(lambda: "free"), timeout=2) == "free"
    assert pool._available == 1


@pytest.mark.asyncio
async def test_fifo_and_failed_job_releases_slot(pool):
    calls = []
    async with pool.slot():
        tasks = [asyncio.create_task(pool.run(calls.append, i)) for i in range(4)]
        await asyncio.sleep(0)
    await asyncio.gather(*tasks)
    assert calls == list(range(4))
    with pytest.raises(TimeoutError, match="native"):
        await pool.run(Mock(side_effect=TimeoutError("native")))
    assert pool._available == 1


@pytest.mark.asyncio
async def test_nested_steps_use_one_deadline_and_slot(pool, monkeypatch):
    pool.queue_size = 0
    pool.execution_timeout = 0.12
    executed = []

    async def partial(*args, **kwargs):
        executed.append(1)
        await asyncio.sleep(0.08)
        return ToolResult("rag_skill", "q", "done")

    monkeypatch.setattr(rag, "rag_search", partial)
    strategy = routing.RAGRetrievalStrategy()
    async with asyncio.timeout(3):
        from src.tools.rag_capacity import limited

        @limited("rag_skill")
        async def outer(query):
            await asyncio.sleep(0.08)
            return await strategy.search(query)

        result = await outer("q")
    assert executed == [1]
    assert result.error_detail == "execution_timeout"


@pytest.mark.asyncio
async def test_busy_direct_route_skips_web_and_escalation():
    busy = RetrievalLimit("queue_full").result("rag_skill", "q")
    solver = object.__new__(DirectSolver)
    web = AsyncMock()
    solver._tools = {"rag_skill": {"func": AsyncMock(return_value=busy)}, "web_search": {"func": web}}
    answer = await solver._answer("q", None, None)
    web.assert_not_awaited()
    assert answer["route"] == "retrieval_busy"
    qa = object.__new__(QASystem)
    qa._mk_input = Mock()
    qa._solver = Mock(run=AsyncMock(return_value=Mock(success=True, metadata=answer)))
    qa._handle_calculating = AsyncMock()
    result = await qa._handle_reasoning("q", None, None)
    assert result["reply"] == busy.content
    assert result["route"] == "retrieval_busy"
    qa._handle_calculating.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("partial", [False, True])
async def test_planned_search_does_not_synthesize_from_overload(partial):
    busy = RetrievalLimit("queue_timeout").result("rag_skill", "q")
    hit = ToolResult("rag_skill", "q", "real material")
    ex = object.__new__(Executor)
    ex._tools = {"rag_skill": {"func": AsyncMock(side_effect=[busy, hit if partial else busy])}}
    ex._think = AsyncMock(return_value=dict(needs_search=True, tool="rag_skill", keywords=["q", "b"], conclusion=""))
    ex._synthesize = AsyncMock(return_value="ok")
    rec = await ex._execute_sub_question({"id": 1, "question": "q"}, {}, None, "q")
    if partial:
        assert rec["search_results"] == [hit]
        assert rec["conclusion"] == "ok"
    else:
        ex._synthesize.assert_not_awaited()
        assert rec["retrieval_limit"] == "queue_timeout"
        assert rec["conclusion"] == busy.content
