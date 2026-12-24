"""Thin MCP stdio client for the in-repo local-whisper server.

The server is a separate process because transcription is CPU-bound and can
run for tens of minutes.  One short-lived session per call keeps the failure
model simple: if whisper-cli crashes or the process hangs, we kill the child
and retry by starting a new session.

The server returns its payload as JSON text inside ``content[0].text`` (the
SDK does not emit ``structuredContent`` for plain dict returns), so the client
parses that text and also accepts ``structuredContent`` if a future SDK
version starts sending it.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVER_PATH = PROJECT_ROOT / "src" / "mcp_servers" / "local_whisper.py"


class MCPToolError(RuntimeError):
    """The MCP server returned an error result."""


def _server_params() -> StdioServerParameters:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    return StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
        env=env,
        cwd=str(PROJECT_ROOT),
    )


def _payload(result) -> dict:
    structured = getattr(result, "structured_content", None) or getattr(
        result, "structuredContent", None
    )
    if isinstance(structured, dict):
        # FastMCP wraps non-object returns in {"result": ...}; unwrap when the
        # payload is the only key.
        if set(structured) == {"result"}:
            structured = structured["result"]
        if isinstance(structured, dict):
            return structured

    texts = [
        getattr(item, "text", "")
        for item in (getattr(result, "content", None) or [])
        if getattr(item, "text", None)
    ]
    if not texts:
        raise MCPToolError("MCP server returned no content")
    raw = "\n".join(texts)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MCPToolError(f"MCP server returned non-JSON content: {raw[:300]}") from exc
    if not isinstance(parsed, dict):
        raise MCPToolError(f"Unexpected MCP payload type: {type(parsed).__name__}")
    return parsed


async def call_tool(
    tool: str,
    arguments: dict,
    *,
    log_path: Path | None = None,
    timeout: float = 900.0,
) -> dict:
    """Call one tool and return its JSON payload.

    ``timeout`` is the read timeout for the tool call itself, not for process
    startup; transcription of a 1-hour lecture can legitimately take minutes.
    """
    log_handle = open(log_path, "a", encoding="utf-8") if log_path else open(os.devnull, "w")
    try:
        async with stdio_client(_server_params(), errlog=log_handle) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(
                    tool,
                    arguments=arguments,
                    read_timeout_seconds=timeout,
                )
    finally:
        log_handle.close()

    if getattr(result, "isError", False):
        text = "\n".join(
            getattr(item, "text", "")
            for item in (getattr(result, "content", None) or [])
            if getattr(item, "text", None)
        )
        raise MCPToolError(text.strip() or f"{tool} failed")
    return _payload(result)
