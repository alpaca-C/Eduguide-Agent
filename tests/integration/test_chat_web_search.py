"""Integration tests for the web-search confirmation handshake in /api/chat."""

from __future__ import annotations

import json
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.tools.web_search import (
    WebSearchPermissionRequired,
    get_web_search_permission,
)


def _parse_sse_events(resp) -> list[dict]:
    events = []
    for line in resp.iter_lines():
        if line and line.startswith("data: "):
            try:
                events.append(json.loads(line[len("data: "):]))
            except json.JSONDecodeError:
                pass
    return events


def _supervisor(run):
    sup = MagicMock()
    sup.run = run
    sup._memory = MagicMock()
    sup._memory.short_term = MagicMock()
    return sup


@contextmanager
def _patched_supervisor(run):
    sup = _supervisor(run)
    with patch("src.api.router_chat.supervisor", sup):
        yield sup


@pytest.fixture
def client(mock_deps):
    with mock_deps.patch():
        from src.api import app
        yield TestClient(app)


class TestWebSearchConfirmation:
    def test_permission_request_is_streamed_without_answer(self, client):
        async def run(skill_input, session_id=""):
            raise WebSearchPermissionRequired(["2026 诺贝尔物理学奖"])

        with _patched_supervisor(run) as sup:
            resp = client.post("/api/chat", json={
                "question": "2026 年诺贝尔物理学奖是谁",
                "session_id": "sess-ws",
            })

        events = _parse_sse_events(resp)
        confirm = next((e for e in events if e["type"] == "confirm_web_search"), None)
        assert confirm is not None
        assert confirm["queries"] == ["2026 诺贝尔物理学奖"]
        assert confirm["session_id"] == "sess-ws"
        assert not any(e["type"] == "reply_start" for e in events)
        assert not any(e["type"] == "done" for e in events)
        # The optimistic user message is rolled back before the retry.
        sup._memory.short_term.delete_last_message.assert_called_once_with(
            "sess-ws", "user",
        )

    def test_permission_mode_reaches_the_skill(self, client):
        async def run(skill_input, session_id=""):
            mode = get_web_search_permission()
            return type("Out", (), {
                "reply": f"mode={mode}", "rounds": 1,
                "tool_calls": 0, "route": "reasoning", "images": [],
            })()

        with _patched_supervisor(run):
            resp = client.post("/api/chat", json={
                "question": "最新论文怎么说",
                "session_id": "sess-ws",
                "web_search_permission": "allow",
            })

        chunks = [e["text"] for e in _parse_sse_events(resp) if e["type"] == "reply_chunk"]
        assert "mode=allow" in "".join(chunks)

    def test_unknown_permission_falls_back_to_ask(self, client):
        seen = {}

        async def run(skill_input, session_id=""):
            seen["mode"] = get_web_search_permission()
            return type("Out", (), {
                "reply": "ok", "rounds": 1, "tool_calls": 0,
                "route": "reasoning", "images": [],
            })()

        with _patched_supervisor(run):
            client.post("/api/chat", json={
                "question": "q", "web_search_permission": "bogus",
            })

        assert seen["mode"] == "ask"
