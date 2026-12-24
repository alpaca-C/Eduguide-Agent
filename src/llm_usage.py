"""Token and wall-clock accounting for user-facing generation runs.

Quiz and note generation both stream to the frontend and both persist what
the run cost, so the tracker lives here instead of in either module.
"""

from __future__ import annotations

import time


def token_counts(response) -> tuple[int, int, int]:
    """(input, output, total) tokens from either LangChain usage shape.

    Non-streaming responses carry ``usage_metadata``; some providers only
    fill ``response_metadata["token_usage"]``.
    """
    usage = getattr(response, "usage_metadata", None)
    if not isinstance(usage, dict) or not usage:
        meta = getattr(response, "response_metadata", None) or {}
        usage = meta.get("token_usage") or meta.get("usage") or {}
    if not isinstance(usage, dict):
        return 0, 0, 0
    input_tokens = usage.get("input_tokens") or usage.get("prompt_tokens") or 0
    output_tokens = usage.get("output_tokens") or usage.get("completion_tokens") or 0
    total = usage.get("total_tokens") or (input_tokens + output_tokens)
    return int(input_tokens or 0), int(output_tokens or 0), int(total or 0)


class UsageTracker:
    """Tokens and wall-clock time for one generation run.

    ``add`` is called once per model call.  Streaming calls report usage on
    a final chunk (``stream_usage=True``), so that chunk is added once too.
    Calls happen inside concurrent chapter tasks, but the event loop is
    single-threaded, so plain ``+=`` on the counters is safe.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.verify_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self._started = time.perf_counter()

    def add(self, response, *, verify: bool = False) -> None:
        self.calls += 1
        if verify:
            self.verify_calls += 1
        input_tokens, output_tokens, total = token_counts(response)
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += total

    def snapshot(self) -> dict:
        return {
            "calls": self.calls,
            "verify_calls": self.verify_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "elapsed_ms": int((time.perf_counter() - self._started) * 1000),
        }


def format_tokens(total: int) -> str:
    return f"{total / 1000:.1f}k" if total >= 1000 else str(total)
