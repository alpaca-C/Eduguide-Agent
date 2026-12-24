"""Regression tests for the async retrieval boundary. No model required."""

import asyncio
from contextvars import ContextVar
from threading import Event, get_ident

import pytest

from src.tools import ToolErrorType, ToolResult
from src.tools import rag_retrieval as routing
from src.tools import rag_search as rag


@pytest.fixture(autouse=True)
def isolated_pool(monkeypatch):
    monkeypatch.setattr(rag, "_rag_executor", None)
    monkeypatch.delenv("RAG_EXECUTOR_WORKERS", raising=False)
    yield
    if rag._rag_executor is not None:
        rag._rag_executor.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("full", [False, True])
async def test_busy_retrieval_releases_loop_and_keeps_request_context(monkeypatch, full):
    loop = asyncio.get_running_loop()
    main = get_ident()
    ready = asyncio.Event()
    release = Event()
    trace = ContextVar("trace", default="none")
    trace.set("request")
    stages = []

    def blocking(query, top_k, filter_docs, owner_id):
        stages.append(("search", get_ident(), trace.get()))
        trace.set("worker")
        loop.call_soon_threadsafe(ready.set)
        assert release.wait(timeout=5)
        return query, top_k, filter_docs, owner_id

    def feedback(owner_id):
        stages.append(("feedback", get_ident(), trace.get()))
        assert owner_id == "user"
        return {"question"} if full else set()

    monkeypatch.setattr(routing, "_load_owner_unsatisfied", feedback)
    monkeypatch.setattr(rag, "rag_fullsearch_sync" if full else "rag_search_sync", blocking)
    strategy = routing.RAGRetrievalStrategy()
    task = asyncio.create_task(strategy.search("question", top_k=3, filter_docs={"a"}, owner_id="user"))
    try:
        await asyncio.wait_for(ready.wait(), timeout=3)
        assert not task.done()
        assert [s[0] for s in stages] == ["feedback", "search"]
        assert all(worker != main and ctx == "request" for _, worker, ctx in stages)
    finally:
        release.set()
    assert await task == ("question", 3, {"a"}, "user")
    assert trace.get() == "request"


@pytest.mark.asyncio
async def test_catalog_and_batch_keep_scope_and_errors(monkeypatch):
    main = get_ident()
    trace = ContextVar("trace")
    trace.set("batch")

    def catalog(owner_id):
        assert get_ident() != main
        assert owner_id == "alice"
        return ["book.pdf"]

    def search(query, top_k=5, filter_docs=None, owner_id=""):
        assert trace.get() == "batch"
        assert get_ident() != main
        if query == "q":
            assert (top_k, filter_docs, owner_id) == (5, {"book.pdf"}, "alice")
        if query == "bad":
            raise RuntimeError("failed")
        return ToolResult(tool_name="rag_fullsearch", query=query, content="ok")

    monkeypatch.setattr(routing, "build_doc_catalog", catalog)
    monkeypatch.setattr(rag, "rag_fullsearch_sync", search)
    result = await routing._rag_skill_search("q", books=["book.pdf"], force_full=True, owner_id="alice")
    assert result.metadata["books_used"] == ["book.pdf"]
    ok, failed = await rag.run_rag_concurrent([("rag_fullsearch", (q,), {}) for q in ("ok", "bad")])
    assert ok.query == "ok"
    assert failed.error == ToolErrorType.INTERNAL
    with pytest.raises(RuntimeError, match="failed"):
        await rag.run_rag_sync(search, "bad")


@pytest.mark.asyncio
async def test_cancel_queued_call_does_not_run_it_or_leak_capacity():
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release, called = Event(), Event()

    def hold():
        loop.call_soon_threadsafe(entered.set)
        release.wait(timeout=5)

    running = asyncio.create_task(rag.run_rag_sync(hold))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        queued = asyncio.create_task(rag.run_rag_sync(called.set))
        await asyncio.sleep(0)
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
    finally:
        release.set()
    await running
    assert await rag.run_rag_sync(get_ident) != get_ident()
    assert not called.is_set()


@pytest.mark.parametrize("size, expected", [("0", 1), ("bad", 1), ("2", 2)])
def test_worker_config_and_singleton(monkeypatch, size, expected):
    monkeypatch.setenv("RAG_EXECUTOR_WORKERS", size)
    pool = rag._get_rag_executor()
    assert pool is rag._get_rag_executor()
    assert pool._max_workers == expected
