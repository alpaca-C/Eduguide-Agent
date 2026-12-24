"""Process-wide FIFO admission for the asynchronous retrieval tools."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import math
import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial, wraps
from threading import Lock
from time import monotonic

from . import ToolErrorType, ToolResult

_active = contextvars.ContextVar("rag_lease", default=None)


def _setting(name, default, minimum):
    try:
        value = type(default)(os.environ.get(name, default))
        if math.isfinite(value) and value >= minimum:
            return value
    except (ValueError, OverflowError):
        pass
    logging.getLogger(__name__).warning("Invalid %s, using %s", name, default)
    return default


class RetrievalLimit(Exception):
    def result(self, name, query):
        reason = self.args[0]
        busy = reason == "queue_full"
        message = {
            "queue_full": "教材检索繁忙，请稍后重试。",
            "queue_timeout": "教材检索排队超时，请稍后重试。",
            "execution_timeout": "教材检索超时，请稍后重试。",
        }[reason]
        return ToolResult(
            tool_name=name,
            query=query,
            content=message,
            error=ToolErrorType.RATE_LIMITED if busy else ToolErrorType.TIMEOUT,
            error_detail=reason,
            metadata={"retrieval_limit": reason, "retryable": True},
        )


@dataclass
class _Lease:
    task: asyncio.Task
    job: Future | None = None


class RagPool(ThreadPoolExecutor):
    """Wait outside the executor. At most one submitted job per worker slot."""

    def __init__(self, workers):
        super().__init__(max_workers=workers, thread_name_prefix="rag")
        self.queue_size = _setting("RAG_QUEUE_SIZE", 32, 0)
        self.queue_timeout = _setting("RAG_QUEUE_TIMEOUT_S", 5.0, 0.001)
        self.execution_timeout = _setting("RAG_EXECUTION_TIMEOUT_S", 60.0, 0.001)
        self._available = workers
        self._waiting = deque()
        self._gate = Lock()

    def _release(self, _job=None):
        with self._gate:
            if not self._waiting:
                self._available += 1
                return
            ticket = self._waiting.popleft()
        ticket.set_result(None)

    async def _acquire(self):
        with self._gate:
            if self._available:
                self._available -= 1
                return
            if len(self._waiting) >= self.queue_size:
                raise RetrievalLimit("queue_full")
            ticket = Future()
            self._waiting.append(ticket)
        # asyncio.wait does not cancel the cross-thread ticket on timeout.
        try:
            until = monotonic() + self.queue_timeout
            done, _ = await asyncio.wait([asyncio.wrap_future(ticket)], timeout=self.queue_timeout)
            if not done or monotonic() >= until:
                raise RetrievalLimit("queue_timeout")
        except BaseException:
            with self._gate:
                if ticket in self._waiting:
                    self._waiting.remove(ticket)
                    raise
            # A worker handed off this slot concurrently with cancellation.
            self._release()
            raise

    @asynccontextmanager
    async def slot(self):
        current = _active.get()
        task = asyncio.current_task()
        if current is not None and current.task is task:
            yield current
            return

        await self._acquire()
        lease = _Lease(task)
        token = _active.set(lease)
        deadline = asyncio.timeout(self.execution_timeout)
        try:
            async with deadline:
                yield lease
        except TimeoutError as exc:
            if deadline.expired():
                raise RetrievalLimit("execution_timeout") from exc
            raise
        finally:
            _active.reset(token)
            # A timeout stops waiting, not native inference. Only the worker
            # may return its slot when a running job outlives its caller.
            if lease.job is None:
                self._release()
            else:
                lease.job.add_done_callback(self._release)

    async def run(self, func, /, *args, **kwargs):
        async with self.slot() as lease:
            lease.job = self.submit(contextvars.copy_context().run, partial(func, *args, **kwargs))
            return await asyncio.wrap_future(lease.job)


def limited(name, *, method=False):
    """Use one queue position and execution budget across nested tool calls."""

    def decorate(func):
        @wraps(func)
        async def guarded(*args, **kwargs):
            from .rag_search import _get_rag_executor

            start = monotonic()
            try:
                async with _get_rag_executor().slot():
                    admitted = monotonic()
                    result = await func(*args, **kwargs)
                if isinstance(result, ToolResult):
                    result.metadata["queue_ms"] = round((admitted - start) * 1000, 3)
                return result
            except RetrievalLimit as exc:
                query = kwargs["query"] if "query" in kwargs else args[int(method)]
                return exc.result(name, query)

        return guarded

    return decorate
