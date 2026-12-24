"""Harness layer — unified hook system for tool calls and LLM calls.

Intercepts before/after tool execution and LLM invocation to provide:
  - Structured logging with per-request tracing
  - Tool permission checks (which Agent can call which tool)
  - Rate limiting (sliding-window per tool)
  - Latency tracking

Design: hooks are registered on a singleton HookManager. Tool functions are
auto-wrapped at registration time. LLM calls are intercepted in BaseAgent.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable, Iterator

from .rate_limit import RateLimiter, RateLimitError

logger = logging.getLogger(__name__)

# ── Per-request budget ──────────────────────────────────────────
#
# One user question can fan out into many LLM calls (13 chapter summaries,
# 3 planning rounds × N sub-questions).  These are hard ceilings per request,
# not per conversation: history is already capped by MemoryManager, so the
# per-request ceiling is what bounds the worst case.
#
# Both are checked *before* a call, so the real total can overshoot by at most
# one call's output tokens.  0 means unlimited.
DEFAULT_MAX_LLM_CALLS_PER_REQUEST = 30
DEFAULT_MAX_TOKENS_PER_REQUEST = 80_000


class BudgetExceeded(RuntimeError):
    """Raised when a request has spent its LLM call/token budget.

    Callers should degrade (return partial results, skip remaining rounds)
    rather than surfacing this to the user.  Final-answer calls are exempt
    via budget_exempt(), so a reply is always produced.
    """

    def __init__(self, reason: str, used: int, limit: int):
        self.reason = reason
        self.used = used
        self.limit = limit
        super().__init__(
            f"本次请求的模型预算已用尽（{reason}: {used}/{limit}）"
        )


# Set while a mandatory final-answer call runs.  It bypasses the budget so
# an exhausted request still returns prose instead of an error.
_budget_exempt: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "budget_exempt", default=False
)


@contextmanager
def budget_exempt() -> Iterator[None]:
    """Temporarily allow LLM calls even after the budget is exhausted.

    Use only for the call that produces the user-visible answer
    (DirectSolver synthesis, Reflector.review_all, trivial direct answer).
    """
    token = _budget_exempt.set(True)
    try:
        yield
    finally:
        _budget_exempt.reset(token)


# ── Per-request tracing ──────────────────────────────────────────

# Set by the API layer at the start of each request, read by hooks.
_request_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default=""
)


# Per-agent tracing — set by orchestrator before dispatching to an agent
_agent_name: contextvars.ContextVar[str] = contextvars.ContextVar(
    "agent_name", default="unknown"
)


# ── Per-request counters (flushed to RecorderStore at request end) ──

@dataclass
class RequestCounters:
    """Accumulated counters for one request. Reset per request."""
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0
    budget_exceeded: bool = False
    # Only True between begin_request()/finish_request().  LLM calls outside
    # a user request (ingestion, evaluation scripts) must never be capped by
    # a counter that accumulates for the whole process.
    active: bool = False
    start_time: float = field(default_factory=time.time)


_request_counters: contextvars.ContextVar[RequestCounters] = contextvars.ContextVar(
    "request_counters", default=RequestCounters()
)


def get_request_id() -> str:
    """Get the current request ID. Returns empty string if not set."""
    return _request_id.get()


def set_request_id(rid: str = "") -> str:
    """Set the request ID for the current async context. Generates one if empty."""
    if not rid:
        rid = str(uuid.uuid4())[:8]
    _request_id.set(rid)
    return rid


# ── Hook context dataclasses ─────────────────────────────────────


@dataclass
class HookContext:
    """Base context passed to every hook."""
    request_id: str
    agent_name: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class ToolHookContext(HookContext):
    """Context for tool-call hooks."""
    tool_name: str = ""
    tool_args: dict = field(default_factory=dict)


@dataclass
class LLMHookContext(HookContext):
    """Context for LLM-call hooks."""
    model: str = ""
    message_count: int = 0


# ── Hook types ───────────────────────────────────────────────────

BeforeToolHook = Callable[[ToolHookContext], Awaitable[None]]
AfterToolHook = Callable[[ToolHookContext, Any], Awaitable[None]]
BeforeLLMHook = Callable[[LLMHookContext], Awaitable[None]]
AfterLLMHook = Callable[[LLMHookContext, Any], Awaitable[None]]


# ── HookManager ──────────────────────────────────────────────────


class HookManager:
    """Singleton registry for before/after hooks on tool calls and LLM calls."""

    def __init__(self):
        self._before_tool: list[BeforeToolHook] = []
        self._after_tool: list[AfterToolHook] = []
        self._before_llm: list[BeforeLLMHook] = []
        self._after_llm: list[AfterLLMHook] = []
        self._rate_limiter: RateLimiter = RateLimiter()
        # Tool permission map: tool_name → set of allowed agent names
        # Empty set or missing key → all agents allowed
        self._tool_permissions: dict[str, set[str]] = {}
        # Per-request ceilings (0 = unlimited)
        self._max_llm_calls = DEFAULT_MAX_LLM_CALLS_PER_REQUEST
        self._max_tokens = DEFAULT_MAX_TOKENS_PER_REQUEST
        # init_hooks() must be idempotent: tests (and repeated init_context
        # calls) must not register the counting hooks twice.
        self._hooks_initialized = False

    # ── Hook registration ────────────────────────────────────────

    def on_before_tool(self, fn: BeforeToolHook):
        self._before_tool.append(fn)

    def on_after_tool(self, fn: AfterToolHook):
        self._after_tool.append(fn)

    def on_before_llm(self, fn: BeforeLLMHook):
        self._before_llm.append(fn)

    def on_after_llm(self, fn: AfterLLMHook):
        self._after_llm.append(fn)

    # ── Permission & rate limit config ───────────────────────────

    def set_rate_limits(self, limits: dict[str, tuple[int, float]]):
        """Configure per-tool rate limits: {tool_name: (max_calls, window_seconds)}."""
        self._rate_limiter = RateLimiter(limits)

    def set_tool_permissions(self, permissions: dict[str, set[str]]):
        """Configure per-tool permissions: {tool_name: {agent_name, ...}}.
        Empty set → all agents allowed. Missing key → all agents allowed.
        Non-empty set → only the listed agents can call this tool.
        """
        self._tool_permissions = dict(permissions)

    def set_budget(self, max_llm_calls: int = 0, max_tokens: int = 0):
        """Set per-request ceilings. 0 means unlimited."""
        self._max_llm_calls = max(0, int(max_llm_calls or 0))
        self._max_tokens = max(0, int(max_tokens or 0))

    def is_budget_exhausted(self) -> bool:
        """True when the current request has hit its call or token ceiling.

        Returns False outside an active request, so ingestion/eval batches
        are never capped by counters shared across the whole process.
        """
        counters = _request_counters.get()
        if not counters.active:
            return False
        if self._max_llm_calls and counters.llm_calls >= self._max_llm_calls:
            return True
        if self._max_tokens:
            total = counters.prompt_tokens + counters.completion_tokens
            if total >= self._max_tokens:
                return True
        return False

    # ── Request lifecycle ──────────────────────────────────────────

    def begin_request(self, request_id: str = ""):
        """Start a new request context — resets counters."""
        if not request_id:
            request_id = str(uuid.uuid4())[:8]
        _request_id.set(request_id)
        _request_counters.set(RequestCounters(active=True))

    def finish_request(
        self, *, session_id: str = "", question: str = "",
        route: str = "", rounds: int = 0,
    ) -> dict | None:
        """Flush accumulated counters to RecorderStore. Returns the record dict or None."""
        counters = _request_counters.get()
        rid = _request_id.get()
        if not rid or counters.llm_calls == 0:
            return None

        try:
            from src.monitoring.usage_store import (
                get_recorder_store, RequestRecord,
            )
            record = RequestRecord(
                request_id=rid,
                session_id=session_id,
                question=question,
                route=route,
                rounds=rounds,
                llm_calls=counters.llm_calls,
                prompt_tokens=counters.prompt_tokens,
                completion_tokens=counters.completion_tokens,
                tool_calls=counters.tool_calls,
                total_latency_ms=(time.time() - counters.start_time) * 1000,
            )
            store = get_recorder_store()
            store.insert_request(record)
            total_tokens = counters.prompt_tokens + counters.completion_tokens
            latency_ms = round(record.total_latency_ms)
            # Print to console (always visible regardless of log level)
            budget_note = " | BUDGET_EXCEEDED" if counters.budget_exceeded else ""
            print(
                f"[QA] {rid} | route={route} rounds={rounds} | "
                f"LLM: {counters.llm_calls} calls, "
                f"tokens={total_tokens} (in={counters.prompt_tokens} out={counters.completion_tokens}) | "
                f"tools: {counters.tool_calls} calls | "
                f"latency: {latency_ms}ms{budget_note}"
            )
            logger.info(
                "[STATS] req=%s route=%s rounds=%d llm_calls=%d "
                "tokens(in=%d out=%d total=%d) tool_calls=%d latency=%.0fms "
                "budget_exceeded=%s",
                rid, route, rounds, counters.llm_calls,
                counters.prompt_tokens, counters.completion_tokens,
                total_tokens, counters.tool_calls, latency_ms,
                counters.budget_exceeded,
            )
            return {
                "request_id": rid, "route": route, "rounds": rounds,
                "llm_calls": counters.llm_calls,
                "prompt_tokens": counters.prompt_tokens,
                "completion_tokens": counters.completion_tokens,
                "tool_calls": counters.tool_calls,
                "budget_exceeded": counters.budget_exceeded,
                "latency_ms": round(record.total_latency_ms),
            }
        except Exception as e:
            logger.warning("[STATS] flush failed: %s", e)
            return None

    # ── Fire hooks (called by the wrapper layer) ─────────────────

    async def fire_before_tool(self, ctx: ToolHookContext) -> None:
        """Run all before-tool hooks. May raise RateLimitError or PermissionError."""
        # Built-in: rate limit check
        try:
            self._rate_limiter.check(ctx.tool_name)
        except RateLimitError as e:
            logger.warning(
                "[HOOK] req=%s | RATE_LIMITED tool=%s (%s calls/s)",
                ctx.request_id, ctx.tool_name,
                self._rate_limiter._limits.get(ctx.tool_name, ("?", "?"))[0],
            )
            raise

        # Built-in: permission check
        # Empty set → all agents allowed. Non-empty → only listed agents allowed.
        allowed = self._tool_permissions.get(ctx.tool_name)
        if allowed is not None and allowed and ctx.agent_name not in allowed:
            msg = (
                f"Agent '{ctx.agent_name}' is not allowed to call tool "
                f"'{ctx.tool_name}'. Allowed: {allowed or 'none'}"
            )
            logger.warning("[HOOK] req=%s | PERMISSION_DENIED %s", ctx.request_id, msg)
            raise PermissionError(msg)

        # User-registered hooks
        for hook in self._before_tool:
            try:
                await hook(ctx)
            except Exception:
                logger.debug("[HOOK] before_tool hook failed", exc_info=True)

    async def fire_after_tool(self, ctx: ToolHookContext, result: Any) -> None:
        """Run all after-tool hooks. Hooks receive the tool result."""
        for hook in self._after_tool:
            try:
                await hook(ctx, result)
            except Exception:
                logger.debug("[HOOK] after_tool hook failed", exc_info=True)

    async def fire_before_llm(self, ctx: LLMHookContext) -> None:
        """Run all before-LLM hooks.

        Raises BudgetExceeded before the call when the per-request ceiling is
        reached, unless a final-answer call is running under budget_exempt().
        This check lives here (not in a hook) because hooks are individually
        exception-isolated and could not enforce anything.
        """
        if not _budget_exempt.get() and self.is_budget_exhausted():
            counters = _request_counters.get()
            counters.budget_exceeded = True
            if self._max_llm_calls and counters.llm_calls >= self._max_llm_calls:
                raise BudgetExceeded(
                    "llm_calls", counters.llm_calls, self._max_llm_calls,
                )
            raise BudgetExceeded(
                "tokens",
                counters.prompt_tokens + counters.completion_tokens,
                self._max_tokens,
            )

        for hook in self._before_llm:
            try:
                await hook(ctx)
            except Exception:
                logger.debug("[HOOK] before_llm hook failed", exc_info=True)

    async def fire_after_llm(self, ctx: LLMHookContext, response: Any) -> None:
        """Run all after-LLM hooks. Hooks receive the LLM response."""
        for hook in self._after_llm:
            try:
                await hook(ctx, response)
            except Exception:
                logger.debug("[HOOK] after_llm hook failed", exc_info=True)


# ── Singleton ────────────────────────────────────────────────────

_hook_manager: HookManager | None = None


def get_hook_manager() -> HookManager:
    """Get the global HookManager singleton."""
    global _hook_manager
    if _hook_manager is None:
        _hook_manager = HookManager()
    return _hook_manager


def budget_exhausted() -> bool:
    """True when the current request is out of LLM budget.

    Fan-out callers (Executor rounds, chapter summaries) use this to stop
    starting new work instead of walking into BudgetExceeded one call at a
    time.  Safe before init_hooks(): the manager is created with defaults.
    """
    return get_hook_manager().is_budget_exhausted()


# ── Default hooks ────────────────────────────────────────────────


async def _log_before_tool(ctx: ToolHookContext):
    """Default hook: log every tool call start."""
    logger.info(
        "[HOOK] req=%s | agent=%s | TOOL_START tool=%s args=%s",
        ctx.request_id, ctx.agent_name, ctx.tool_name,
        str(ctx.tool_args)[:200],
    )


async def _log_after_tool(ctx: ToolHookContext, result: Any):
    """Default hook: log tool call result with latency + accumulate counter."""
    # Accumulate
    counters = _request_counters.get()
    counters.tool_calls += 1

    latency = time.time() - ctx.timestamp
    status = "OK"
    detail = ""
    if hasattr(result, "is_error") and result.is_error:
        status = f"ERROR({result.error.value if hasattr(result.error, 'value') else result.error})"
        detail = getattr(result, "error_detail", "")[:100]
    elif hasattr(result, "content"):
        detail = str(getattr(result, "content", ""))[:100]

    logger.info(
        "[HOOK] req=%s | agent=%s | TOOL_END tool=%s latency=%.2fs status=%s %s",
        ctx.request_id, ctx.agent_name, ctx.tool_name, latency, status, detail,
    )


async def _log_before_llm(ctx: LLMHookContext):
    """Default hook: log LLM call start + accumulate call counter."""
    counters = _request_counters.get()
    counters.llm_calls += 1

    logger.info(
        "[HOOK] req=%s | agent=%s | LLM_START model=%s msgs=%d",
        ctx.request_id, ctx.agent_name, ctx.model, ctx.message_count,
    )


async def _log_after_llm(ctx: LLMHookContext, response: Any):
    """Default hook: log LLM call result with token usage + accumulate tokens."""
    latency = time.time() - ctx.timestamp
    resp_len = 0
    tokens_in = 0
    tokens_out = 0
    if hasattr(response, "content"):
        resp_len = len(str(response.content))
    if hasattr(response, "response_metadata"):
        usage = response.response_metadata.get("token_usage", {}) or {}
        tokens_in = usage.get("prompt_tokens", 0) or 0
        tokens_out = usage.get("completion_tokens", 0) or 0

    # Accumulate
    counters = _request_counters.get()
    counters.prompt_tokens += tokens_in
    counters.completion_tokens += tokens_out

    logger.info(
        "[HOOK] req=%s | agent=%s | LLM_END model=%s latency=%.2fs "
        "tokens_in=%s tokens_out=%s resp_len=%d",
        ctx.request_id, ctx.agent_name, ctx.model, latency,
        tokens_in, tokens_out, resp_len,
    )


def init_hooks(config=None):
    """Initialize the hook system with default hooks.

    Called once at app startup from init_context().
    Registers:
      - Structured logging for tool calls and LLM calls
      - Tool permission map (DirectSolver → rag_skill only)
      - Rate limits (web_search: 10/min, mineru_ocr: 5/min)
      - Per-request LLM budget from config (falls back to module defaults)
    """
    manager = get_hook_manager()

    if config is not None:
        manager.set_budget(
            getattr(config, "max_llm_calls_per_request",
                    DEFAULT_MAX_LLM_CALLS_PER_REQUEST),
            getattr(config, "max_tokens_per_request",
                    DEFAULT_MAX_TOKENS_PER_REQUEST),
        )

    if not manager._hooks_initialized:
        # ── Structured logging ──
        manager.on_before_tool(_log_before_tool)
        manager.on_after_tool(_log_after_tool)
        manager.on_before_llm(_log_before_llm)
        manager.on_after_llm(_log_after_llm)

        # ── Tool permissions ──
        manager.set_tool_permissions({
            # QA retrieval goes through the strategy entry point; raw
            # rag_search/rag_fullsearch remain callable for internal use.
            "rag_skill": set(),            # all agents allowed
            "rag_search": set(),           # all agents allowed (internal)
            "rag_fullsearch": set(),       # all agents allowed (internal)
            "web_search": {"Executor", "DirectSolver"},  # permission-gated in chat
            "mineru_ocr": set(),           # all agents allowed (mainly parser, not agent-called)
            "chapter_overview": set(),     # all agents allowed
        })

        # ── Rate limits ──
        manager.set_rate_limits({
            "web_search": (10, 60),       # 10 calls per 60 seconds
            "mineru_ocr": (5, 60),        # 5 calls per 60 seconds
            # Summaries hit the LLM (up to 15 chapters per call), so cap the
            # number of calls rather than the number of chapters.
            "chapter_overview": (6, 60),
            # rag_search is not limited (local, no API cost)
        })
        manager._hooks_initialized = True

    logger.info(
        "Harness hooks initialized (logging + permissions + rate limits + "
        "budget=%d calls/%d tokens per request)",
        manager._max_llm_calls, manager._max_tokens,
    )


# ── Public helper: invoke an LLM through harness hooks ──────────────

async def invoke_llm(
    llm,                    # ChatOpenAI instance
    messages: list,         # list of LangChain messages
    *,
    agent_name: str = "unknown",
    model: str = "",
) -> Any:
    """Invoke an LLM with harness before/after hooks.

    Use this when calling an LLM outside of BaseAgent._llm_retry()
    (e.g. from a Skill or any standalone module that creates its own
    ChatOpenAI via create_llm()).

    Hooks fire for structured logging, token tracking, and per-request
    counters. Hook failures are silently ignored — they never break
    the LLM call.  BudgetExceeded is the one exception: it is raised on
    purpose so the caller can degrade.
    """
    # ── Before-LLM hooks ──
    try:
        manager = get_hook_manager()
        if manager is not None:
            ctx = LLMHookContext(
                request_id=get_request_id(),
                agent_name=agent_name,
                model=model,
                message_count=len(messages),
            )
            await manager.fire_before_llm(ctx)
    except BudgetExceeded:
        raise
    except Exception:
        pass

    # ── Invoke ──
    response = await llm.ainvoke(messages)

    # ── After-LLM hooks ──
    try:
        manager = get_hook_manager()
        if manager is not None:
            ctx = LLMHookContext(
                request_id=get_request_id(),
                agent_name=agent_name,
                model=model,
                message_count=len(messages),
            )
            await manager.fire_after_llm(ctx, response)
    except Exception:
        pass

    return response
