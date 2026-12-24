"""Unit tests for WorkingAttachmentStore — session-scoped chat attachments."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.memory.working_attachments import (
    AttachmentError,
    AttachmentLimitExceeded,
    AttachmentTooLarge,
    UnsupportedAttachmentType,
    WorkingAttachmentStore,
)

OWNER = "u1"


@pytest.fixture
def store(tmp_path) -> WorkingAttachmentStore:
    return WorkingAttachmentStore(
        db_path=tmp_path / "attachments.db",
        root_dir=tmp_path / "chat_uploads",
        max_bytes=1024,
        max_files=2,
    )


class TestCreate:
    def test_creates_file_and_row(self, store):
        att = store.create(OWNER, "sess1", "notes.txt", b"hello world")
        assert att.kind == "document"
        assert att.status == "pending"
        assert att.owner_id == OWNER
        assert Path(att.path).is_file()
        assert Path(att.path).read_bytes() == b"hello world"

        rows = store.list(OWNER, "sess1")
        assert [r.id for r in rows] == [att.id]
        assert store.count(OWNER, "sess1") == 1

    def test_image_kind(self, store):
        att = store.create(OWNER, "sess1", "pic.PNG", b"\x89PNG")
        assert att.kind == "image"

    def test_rejects_unsupported_extension(self, store):
        with pytest.raises(UnsupportedAttachmentType):
            store.create(OWNER, "sess1", "malware.exe", b"x")

    def test_rejects_oversized_file(self, store):
        with pytest.raises(AttachmentTooLarge):
            store.create(OWNER, "sess1", "big.txt", b"x" * 1025)
        assert store.count(OWNER, "sess1") == 0

    def test_enforces_max_files(self, store):
        store.create(OWNER, "sess1", "a.txt", b"a")
        store.create(OWNER, "sess1", "b.txt", b"b")
        with pytest.raises(AttachmentLimitExceeded):
            store.create(OWNER, "sess1", "c.txt", b"c")
        assert store.count(OWNER, "sess1") == 2

    def test_rejects_invalid_session_id(self, store):
        with pytest.raises(AttachmentError):
            store.create(OWNER, "../escape", "a.txt", b"a")

    def test_rejects_invalid_owner_id(self, store):
        with pytest.raises(AttachmentError):
            store.create("../escape", "sess1", "a.txt", b"a")

    def test_strips_path_traversal_from_filename(self, store):
        att = store.create(OWNER, "sess1", "../../evil.txt", b"x")
        assert att.filename == "evil.txt"

    def test_scope_label_keeps_sessions_isolated(self, store):
        a = store.create(OWNER, "sess1", "a.txt", b"a")
        b = store.create(OWNER, "sess2", "b.txt", b"b")
        assert [r.id for r in store.list(OWNER, "sess1")] == [a.id]
        assert [r.id for r in store.list(OWNER, "sess2")] == [b.id]


class TestRead:
    def test_owners_are_isolated(self, store):
        a = store.create("alice", "sess1", "a.txt", b"a")
        b = store.create("bob", "sess1", "b.txt", b"b")
        assert [r.id for r in store.list("alice", "sess1")] == [a.id]
        assert [r.id for r in store.list("bob", "sess1")] == [b.id]
        assert store.count("alice", "sess1") == 1
        # Same session id, different owner: no attachment leaks across.
        assert store.get("bob", "sess1", [a.id]) == []

    def test_get_narrows_by_ids(self, store):
        a = store.create(OWNER, "sess1", "a.txt", b"a")
        b = store.create(OWNER, "sess1", "b.txt", b"b")
        assert [r.id for r in store.get(OWNER, "sess1", [b.id])] == [b.id]
        assert {r.id for r in store.get(OWNER, "sess1", None)} == {a.id, b.id}
        assert store.get(OWNER, "sess1", []) == store.list(OWNER, "sess1")

    def test_to_dict_hides_text_by_default(self, store):
        att = store.create(OWNER, "sess1", "a.txt", b"a")
        store.update_text(OWNER, att.id, "secret text", "ok")
        data = att.to_dict()
        assert "text" not in data and "path" not in data
        full = att.to_dict(include_text=True)
        assert full["path"] == att.path

    def test_update_text(self, store):
        att = store.create(OWNER, "sess1", "a.txt", b"a")
        store.update_text(OWNER, att.id, "parsed text", "ok")
        reloaded = store.list(OWNER, "sess1")[0]
        assert reloaded.text == "parsed text"
        assert reloaded.status == "ok"


class TestChunks:
    def test_replace_and_get_chunks(self, store):
        att = store.create(OWNER, "sess1", "a.pdf", b"%PDF")
        store.replace_chunks(OWNER, att.id, "sess1", [
            {"idx": 0, "page": 1, "heading": "Intro", "text": "hello", "has_image": False},
            {"idx": 1, "page": 2, "heading": "", "text": "", "has_image": True},
        ])
        chunks = store.get_chunks(OWNER, att.id)
        assert [c.page for c in chunks] == [1, 2]
        assert chunks[0].text == "hello"
        assert chunks[1].has_image is True

    def test_replace_chunks_overwrites_previous_index(self, store):
        att = store.create(OWNER, "sess1", "a.pdf", b"%PDF")
        store.replace_chunks(OWNER, att.id, "sess1", [{"idx": 0, "page": 1, "text": "old"}])
        store.replace_chunks(OWNER, att.id, "sess1", [{"idx": 0, "page": 1, "text": "new"}])
        assert [c.text for c in store.get_chunks(OWNER, att.id)] == ["new"]

    def test_chunks_are_isolated_by_attachment(self, store):
        a = store.create(OWNER, "sess1", "a.pdf", b"%PDF")
        b = store.create(OWNER, "sess1", "b.pdf", b"%PDF")
        store.replace_chunks(OWNER, a.id, "sess1", [{"idx": 0, "page": 1, "text": "A"}])
        store.replace_chunks(OWNER, b.id, "sess1", [{"idx": 0, "page": 1, "text": "B"}])
        assert [c.text for c in store.get_chunks(OWNER, a.id)] == ["A"]
        assert [c.text for c in store.get_chunks(OWNER, b.id)] == ["B"]

    def test_chunks_are_not_visible_to_another_owner(self, store):
        att = store.create("alice", "sess1", "a.pdf", b"%PDF")
        store.replace_chunks("alice", att.id, "sess1", [{"idx": 0, "text": "A"}])
        assert store.get_chunks("bob", att.id) == []
        # A different owner cannot overwrite alice's cached chunks.
        store.replace_chunks("bob", att.id, "sess1", [{"idx": 0, "text": "B"}])
        assert [c.text for c in store.get_chunks("alice", att.id)] == ["A"]


class TestDelete:
    def test_delete_removes_row_and_file(self, store):
        att = store.create(OWNER, "sess1", "a.txt", b"a")
        path = Path(att.path)
        assert store.delete(OWNER, "sess1", att.id) is True
        assert not path.exists()
        assert store.count(OWNER, "sess1") == 0

    def test_delete_removes_cached_chunks_and_page_images(self, store):
        att = store.create(OWNER, "sess1", "a.pdf", b"%PDF")
        store.replace_chunks(OWNER, att.id, "sess1", [{"idx": 0, "page": 1, "text": "x"}])
        pages_dir = Path(att.path).parent / "pages"
        pages_dir.mkdir()
        page_img = pages_dir / f"{att.id}-p1.png"
        page_img.write_bytes(b"png")

        assert store.delete(OWNER, "sess1", att.id) is True
        assert store.get_chunks(OWNER, att.id) == []
        assert not page_img.exists()
        assert not pages_dir.exists()

    def test_delete_wrong_session_is_noop(self, store):
        att = store.create(OWNER, "sess1", "a.txt", b"a")
        assert store.delete(OWNER, "sess2", att.id) is False
        assert store.count(OWNER, "sess1") == 1

    def test_delete_wrong_owner_is_noop(self, store):
        att = store.create("alice", "sess1", "a.txt", b"a")
        assert store.delete("bob", "sess1", att.id) is False
        assert store.count("alice", "sess1") == 1
        assert Path(att.path).exists()

    def test_delete_session_removes_everything(self, store):
        a = store.create(OWNER, "sess1", "a.txt", b"a")
        b = store.create(OWNER, "sess1", "b.txt", b"b")
        other = store.create(OWNER, "sess2", "c.txt", b"c")
        assert store.delete_session(OWNER, "sess1") == 2
        assert not Path(a.path).exists()
        assert not Path(b.path).exists()
        assert store.count(OWNER, "sess1") == 0
        assert store.count(OWNER, "sess2") == 1
        assert Path(other.path).exists()

    def test_delete_session_invalid_id_is_noop(self, store):
        assert store.delete_session(OWNER, "../bad") == 0

    def test_delete_session_is_owner_scoped(self, store):
        alice = store.create("alice", "sess1", "a.txt", b"a")
        bob = store.create("bob", "sess1", "b.txt", b"b")
        assert store.delete_session("bob", "sess1") == 1
        assert store.count("alice", "sess1") == 1
        assert Path(alice.path).exists()
        assert not Path(bob.path).exists()

    def test_delete_session_removes_chunks_for_every_attachment(self, store):
        a = store.create(OWNER, "sess1", "a.pdf", b"%PDF")
        b = store.create(OWNER, "sess1", "b.pdf", b"%PDF")
        for att in (a, b):
            store.replace_chunks(OWNER, att.id, "sess1", [{"idx": 0, "page": 1, "text": "x"}])
        assert store.delete_session(OWNER, "sess1") == 2
        assert store.get_chunks(OWNER, a.id) == []
        assert store.get_chunks(OWNER, b.id) == []
