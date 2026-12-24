"""SSE helpers shared by the generation routers.

Every generation endpoint emits the same wire format — ``data: {json}\\n\\n``
with no buffering proxies in between.  Keeping it in one place means the
headers cannot drift between notes, quizzes and video jobs.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterable, Iterable

from fastapi.responses import StreamingResponse


def sse_response(events: AsyncIterable[dict] | Iterable[dict]) -> StreamingResponse:
    """Wrap an event iterator in a ``text/event-stream`` response."""

    async def generate():
        if hasattr(events, "__aiter__"):
            async for event in events:
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        else:
            for event in events:
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
