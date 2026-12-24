"""Integration tests for chat attachment upload/list/delete + attachment-aware chat."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from src.memory.working_attachments import WorkingAttachmentStore


# With AUTH_ENABLED=false every request runs as the built-in local admin
# (src.auth.middleware.DEV_USER), so that id is the attachment owner here.
OWNER = "local"


def _parse_sse_events(resp) -> list[dict]:
    events = []
    for line in resp.iter_lines():
        if line and line.startswith("data: "):
            try:
                events.append(json.loads(line[len("data: "):]))
            except json.JSONDecodeError:
                pass
    return events


def _supervisor_result():
    return type("SupervisorOutput", (), {
        "reply": "根据附件内容，库仑定律为 F = kq1q2/r²。",
        "rounds": 1,
        "tool_calls": 0,
        "route": "moderate",
        "session_id": "sess-1",
    })()


@pytest.fixture
def chat_env(mock_deps, tmp_path):
    store = WorkingAttachmentStore(
        db_path=tmp_path / "attachments.db",
        root_dir=tmp_path / "chat_uploads",
        max_bytes=1024 * 1024,
        max_files=2,
    )
    cfg = SimpleNamespace(
        chat_attachment_max_mb=1,
        chat_attachment_max_files=2,
        chat_attachment_context_chars=4000,
    )
    mock_sup = MagicMock()
    mock_sup.run = AsyncMock(return_value=_supervisor_result())
    mock_sup._memory = MagicMock()
    mock_sup._memory.short_term = MagicMock()

    with mock_deps.set(**{
        "src.api.router_chat.working_attachments": store,
        "src.api.router_sessions.working_attachments": store,
        "src.api.router_chat.config": cfg,
        "src.api.router_chat.supervisor": mock_sup,
    }).patch():
        from src.api import app
        yield SimpleNamespace(client=TestClient(app), store=store, supervisor=mock_sup)


# ── Upload endpoint ────────────────────────────────────────────────────

class TestUploadAttachments:
    def test_upload_txt(self, chat_env):
        resp = chat_env.client.post(
            "/api/chat/attachments",
            files=[("files", ("notes.txt", "库仑定律 F = kq1q2/r²".encode(), "text/plain"))],
            data={"session_id": "sess-1"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["session_id"] == "sess-1"
        assert len(data["attachments"]) == 1
        att = data["attachments"][0]
        assert att["filename"] == "notes.txt"
        assert att["kind"] == "document"
        assert "text" not in att
        assert chat_env.store.count(OWNER, "sess-1") == 1

    def test_upload_generates_session_id_when_missing(self, chat_env):
        resp = chat_env.client.post(
            "/api/chat/attachments",
            files=[("files", ("a.txt", b"x", "text/plain"))],
        )
        assert resp.status_code == 200
        assert resp.json()["session_id"]

    def test_rejects_oversized_file_with_file_manager_hint(self, chat_env):
        big = b"x" * (1024 * 1024 + 1)
        resp = chat_env.client.post(
            "/api/chat/attachments",
            files=[("files", ("big.pdf", big, "application/pdf"))],
            data={"session_id": "sess-1"},
        )
        assert resp.status_code == 413
        detail = resp.json()["detail"]
        assert "文件管理" in detail
        assert chat_env.store.count(OWNER, "sess-1") == 0

    def test_rejects_unsupported_format(self, chat_env):
        resp = chat_env.client.post(
            "/api/chat/attachments",
            files=[("files", ("evil.exe", b"MZ", "application/octet-stream"))],
            data={"session_id": "sess-1"},
        )
        assert resp.status_code == 400
        assert "不支持的附件格式" in resp.json()["detail"]

    def test_rejects_empty_file(self, chat_env):
        resp = chat_env.client.post(
            "/api/chat/attachments",
            files=[("files", ("empty.txt", b"", "text/plain"))],
            data={"session_id": "sess-1"},
        )
        assert resp.status_code == 400

    def test_rejects_when_session_file_limit_reached(self, chat_env):
        for name in ("a.txt", "b.txt"):
            chat_env.store.create(OWNER, "sess-1",name, b"x")
        resp = chat_env.client.post(
            "/api/chat/attachments",
            files=[("files", ("c.txt", b"x", "text/plain"))],
            data={"session_id": "sess-1"},
        )
        assert resp.status_code == 400
        assert "最多" in resp.json()["detail"]


# ── List / delete ──────────────────────────────────────────────────────

class TestListDeleteAttachments:
    def test_list_only_returns_session_attachments(self, chat_env):
        chat_env.store.create(OWNER, "sess-1","a.txt", b"a")
        chat_env.store.create(OWNER, "sess-2","b.txt", b"b")
        resp = chat_env.client.get("/api/chat/attachments", params={"session_id": "sess-1"})
        assert resp.status_code == 200
        names = [a["filename"] for a in resp.json()["attachments"]]
        assert names == ["a.txt"]

    def test_list_without_session_returns_empty(self, chat_env):
        resp = chat_env.client.get("/api/chat/attachments")
        assert resp.status_code == 200
        assert resp.json()["attachments"] == []

    def test_delete_attachment(self, chat_env):
        att = chat_env.store.create(OWNER, "sess-1","a.txt", b"a")
        resp = chat_env.client.delete(
            f"/api/chat/attachments/{att.id}", params={"session_id": "sess-1"},
        )
        assert resp.status_code == 200
        assert chat_env.store.count(OWNER, "sess-1") == 0

    def test_delete_requires_session_id(self, chat_env):
        att = chat_env.store.create(OWNER, "sess-1","a.txt", b"a")
        resp = chat_env.client.delete(f"/api/chat/attachments/{att.id}")
        assert resp.status_code == 400

    def test_delete_unknown_attachment_returns_404(self, chat_env):
        resp = chat_env.client.delete(
            "/api/chat/attachments/does-not-exist", params={"session_id": "sess-1"},
        )
        assert resp.status_code == 404


# ── Chat with attachments ──────────────────────────────────────────────

class TestChatWithAttachments:
    def test_attachments_are_passed_and_injected(self, chat_env):
        att = chat_env.store.create(OWNER, "sess-1","notes.txt", "库仑定律 F = kq1q2/r²".encode())
        resp = chat_env.client.post("/api/chat", json={
            "question": "附件里的公式是什么",
            "session_id": "sess-1",
            "attachment_ids": [att.id],
        })
        assert resp.status_code == 200
        events = _parse_sse_events(resp)
        assert any(e["type"] == "done" for e in events)

        skill_input = chat_env.supervisor.run.call_args[0][0]
        assert len(skill_input.params["attachments"]) == 1
        assert skill_input.params["attachments"][0]["id"] == att.id
        assert "本次会话附件资料" in skill_input.params["attachment_context"]
        assert "kq1q2" in skill_input.params["attachment_context"]

    def test_attachment_only_question_is_allowed(self, chat_env):
        att = chat_env.store.create(OWNER, "sess-1","notes.txt", b"content")
        resp = chat_env.client.post("/api/chat", json={
            "question": "",
            "session_id": "sess-1",
            "attachment_ids": [att.id],
        })
        assert resp.status_code == 200
        list(resp.iter_lines())
        skill_input = chat_env.supervisor.run.call_args[0][0]
        assert skill_input.question == "请分析我上传的附件"

    def test_empty_question_without_attachments_still_400(self, chat_env):
        resp = chat_env.client.post("/api/chat", json={"question": "  "})
        assert resp.status_code == 400

    def test_user_message_stores_filenames_only(self, chat_env):
        att = chat_env.store.create(OWNER, "sess-1","notes.txt", b"secret-content")
        chat_env.client.post("/api/chat", json={
            "question": "看看附件",
            "session_id": "sess-1",
            "attachment_ids": [att.id],
        })
        add_message = chat_env.supervisor._memory.short_term.add_message
        stored = add_message.call_args[0][2]
        assert "notes.txt" in stored
        assert "secret-content" not in stored


def _make_slides_pdf(path, pages):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        for i in range(0, len(text), 50):
            page.insert_text((72, 72 + (i // 50) * 12), text[i:i + 50])
    doc.save(str(path))
    doc.close()


class _FakeShortTerm:
    """Minimal history store so turn 2 can see turn 1's question."""

    def __init__(self):
        self.messages = {}

    def add_message(self, session_id, role, content):
        self.messages.setdefault(session_id, []).append(
            {"role": role, "content": content},
        )

    def get_history(self, session_id):
        return list(self.messages.get(session_id, []))

    def save_session(self, *args, **kwargs):
        pass

    def ensure_session(self, *args, **kwargs):
        return True

    def delete_last_message(self, *args, **kwargs):
        pass


class TestMultiTurnAttachmentRetrieval:
    def test_next_turn_without_attachment_ids_still_finds_later_page(
        self, chat_env, tmp_path,
    ):
        filler = "lorem ipsum dolor sit amet consectetur adipiscing elit " * 5
        pages = [f"slide {i + 1} {filler}" for i in range(20)]
        pages[13] = f"slide 14 boundary worked example {filler}"
        pdf = tmp_path / "slides.pdf"
        _make_slides_pdf(pdf, pages)
        att = chat_env.store.create(OWNER, "sess-1","slides.pdf", pdf.read_bytes())

        short_term = _FakeShortTerm()
        chat_env.supervisor._memory.short_term = short_term

        # Turn 1 carries the attachment and establishes the topic.
        resp = chat_env.client.post("/api/chat", json={
            "question": "What does the boundary worked example show?",
            "session_id": "sess-1",
            "attachment_ids": [att.id],
        })
        assert resp.status_code == 200
        assert any(e["type"] == "done" for e in _parse_sse_events(resp))
        assert chat_env.store.get_chunks(OWNER, att.id)

        # Turn 2 sends no attachment_ids; the session still owns the file.
        resp = chat_env.client.post("/api/chat", json={
            "question": "还有什么补充吗",
            "session_id": "sess-1",
        })
        assert resp.status_code == 200
        first_turn_seen = chat_env.supervisor.run.call_args_list[-2][0][0]
        second_turn = chat_env.supervisor.run.call_args[0][0]
        assert "boundary worked example" in first_turn_seen.params["attachment_context"]

        context = second_turn.params["attachment_context"]
        assert "slides.pdf" in context
        assert "[第 14 页]" in context
        assert "boundary worked example" in context
