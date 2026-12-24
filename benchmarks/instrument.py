"""In-process probes installed exclusively in the disposable benchmark server."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import wraps
from time import perf_counter

from .scenarios import CHATS

_current = contextvars.ContextVar("benchmark_trace", default=None)
_stage = contextvars.ContextVar("benchmark_stage", default="unknown")


@contextmanager
def span(label):
    trace = _current.get()
    if trace is None:
        yield
        return
    token = _stage.set(label)
    start = perf_counter()
    try:
        yield
    finally:
        trace["spans"][label].append(round(1000 * (perf_counter() - start), 3))
        _stage.reset(token)


def timed(owner, name, label):
    original = getattr(owner, name)

    def record(result):
        trace = _current.get()
        if trace is not None:
            if label == "agent":
                trace["route"] = result.get("route", "unknown")
            elif label == "retrieve":
                trace["counts"]["rag_chunks"] += (result.metadata or {}).get("chunks_found", 0)
        return result

    @wraps(original)
    def sync(*args, **kwargs):
        with span(label):
            return record(original(*args, **kwargs))

    @wraps(original)
    async def asynchronous(*args, **kwargs):
        with span(label):
            return record(await original(*args, **kwargs))

    setattr(owner, name, asynchronous if inspect.iscoroutinefunction(original) else sync)


def fixture_answer(case, stage, reply_chars):
    from langchain_core.messages import AIMessage

    tools = []
    if stage == "router":
        content = json.dumps({"difficulty": CHATS[case][1], "decomposition": ["事务原子性"]})
    elif stage == "rewrite":
        content = "事务原子性"
    elif stage == "planner":
        content = json.dumps(
            {
                "sub_questions": [
                    {"id": 1, "question": "提交前怎样恢复？", "depends_on": []},
                    {"id": 2, "question": "提交后怎样恢复？", "depends_on": []},
                    {"id": 3, "question": "比较两种恢复方式。", "depends_on": [1, 2]},
                ]
            }
        )
    elif stage == "decide":
        content = ""
        tools = [{"name": "rag_skill", "args": {"query": "事务原子性"}, "id": "bench-tool"}]
    else:
        content = "提交前撤销未完成的事务，提交后按需重做已经提交的修改。"
        if stage in {"direct", "solver", "merge"}:
            content = (content * (reply_chars // len(content) + 1))[:reply_chars]
    return AIMessage(
        content=content,
        tool_calls=tools,
        usage_metadata={"input_tokens": 128, "output_tokens": 32, "total_tokens": 160},
    )


def install(options):
    from langchain_openai import ChatOpenAI

    from src.agents.qa.executor import Executor
    from src.agents.qa.orchestrator import QASystem
    from src.agents.qa.planner import Planner
    from src.agents.qa.query_rewriter import QueryRewriter
    from src.agents.qa.router import QuestionRouter
    from src.agents.qa.solver import DirectSolver
    from src.agents.qa.vector_store import CrossLingualEmbeddingFunction, DocumentVectorStore
    from src.context_builder.pipeline import GSSCPipeline
    from src.memory.manager import MemoryManager
    from src.memory.short_term import ShortTermMemory
    from src.tools import rag_search as rag

    if not options["embedding"]:
        # Fixed-dimensional feature hashing for reproducible offline I/O and search.
        def encode(self, input):
            import numpy as np

            out = np.zeros((len(input), 128), dtype=np.float32)
            for i, text in enumerate(input):
                for char in text:
                    out[i, ord(char) % 128] += 1
            return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1)).tolist()

        CrossLingualEmbeddingFunction.__call__ = encode
    if not options["reranker"]:
        rag._get_reranker = lambda: (None, None)
    elif rag._get_reranker()[0] is None:
        raise RuntimeError("Local reranker could not be loaded")

    for owner, method, label in [
        (QASystem, "answer", "agent"),
        (QuestionRouter, "run", "router"),
        (QuestionRouter, "direct_answer", "direct"),
        (QueryRewriter, "rewrite", "rewrite"),
        (GSSCPipeline, "run", "context"),
        (DirectSolver, "run", "solver"),
        (Planner, "plan", "planner"),
        (Planner, "solve", "merge"),
        (Executor, "execute", "executor"),
        (Executor, "_think", "decide"),
        (Executor, "_synthesize", "synthesis"),
        (MemoryManager, "recall", "recall"),
        (ShortTermMemory, "add_message", "message_write"),
        (ShortTermMemory, "ensure_session", "session_bind"),
        (DocumentVectorStore, "_search_dense", "dense"),
        (DocumentVectorStore, "_search_sparse", "bm25"),
        (DocumentVectorStore, "index_chunks", "index"),
        (CrossLingualEmbeddingFunction, "__call__", "embedding"),
        (rag, "_candidates_to_result", "retrieve"),
        (rag, "_expand_query_from_kg", "kg_expand"),
    ]:
        timed(owner, method, label)
    if options["reranker"]:
        timed(rag, "_ce_rerank", "rerank")

    original = ChatOpenAI.ainvoke

    @wraps(original)
    async def invoke(self, *args, **kwargs):
        trace = _current.get()
        if trace is None:
            raise RuntimeError("Unexpected model call outside a benchmark request")
        counts = trace["counts"]
        counts["llm_calls"] += 1
        stage = _stage.get()
        with span("llm"):
            try:
                if options["live"]:
                    response = await original(self, *args, **kwargs)
                else:
                    await asyncio.sleep(options["delay_ms"] / 1000)
                    fail_every = options["fail_every"]
                    if fail_every and not trace["warmup"] and trace["seq"] % fail_every == 0:
                        raise TimeoutError("injected model failure")
                    response = fixture_answer(trace["case"], stage, options["reply_chars"])
                usage = response.usage_metadata or {}
                counts["input_tokens"] += usage.get("input_tokens", 0)
                counts["output_tokens"] += usage.get("output_tokens", 0)
                if not usage:
                    counts["missing_usage"] += 1
                return response
            except Exception:
                counts["llm_errors"] += 1
                raise

    ChatOpenAI.ainvoke = invoke


class TraceMiddleware:
    """Assign one mutable context per HTTP request, shared with its child tasks."""

    def __init__(self, app, stream, key):
        self.app, self.stream, self.key = app, stream, key

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        if headers.get(b"x-bench-key") != self.key:
            from starlette.responses import Response

            return await Response(status_code=403)(scope, receive, send)
        rid = headers.get(b"x-bench-id", b"").decode()
        if not rid:
            return await self.app(scope, receive, send)
        trace = {
            "id": rid,
            "case": headers[b"x-bench-case"].decode(),
            "seq": int(headers[b"x-bench-seq"]),
            "warmup": rid.startswith("warm"),
            "counts": Counter(),
            "spans": defaultdict(list),
        }
        token = _current.set(trace)
        try:
            with span("server"):
                await self.app(scope, receive, send)
        finally:
            _current.reset(token)
            if not trace["warmup"]:
                self.stream.write(json.dumps(trace) + "\n")
                self.stream.flush()
