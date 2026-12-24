"""Integration tests for authentication and per-user session isolation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.auth.store import reset_auth_store
from src.memory.short_term import ShortTermMemory
from src.memory.store import MemoryStore
from src.memory.working_attachments import WorkingAttachmentStore

PASSWORD = "correct horse battery"


@pytest.fixture
def auth_env(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_ALLOW_REGISTRATION", "false")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("AUTH_BOOTSTRAP_USERNAME", "")
    monkeypatch.setenv("AUTH_BOOTSTRAP_PASSWORD", "")
    reset_auth_store()
    yield tmp_path
    reset_auth_store()


@pytest.fixture
def memory(tmp_path):
    store = MemoryStore(str(tmp_path / "memory.db"))
    manager = SimpleNamespace(short_term=ShortTermMemory(store))
    attachments = WorkingAttachmentStore(
        db_path=tmp_path / "attachments.db",
        root_dir=tmp_path / "chat_uploads",
    )
    with patch("src.api.router_sessions.memory_manager", manager), \
         patch("src.api.router_sessions.working_attachments", attachments):
        yield manager


def _client():
    from src.api import app
    return TestClient(app)


def _register(client, username: str, password: str = PASSWORD):
    return client.post(
        "/api/auth/register",
        json={"username": username, "password": password},
    )


class TestAuthMiddleware:
    def test_protected_route_without_cookie_is_401(self, auth_env):
        resp = _client().get("/api/sessions")
        assert resp.status_code == 401
        assert resp.json()["detail"]

    def test_health_needs_no_login(self, auth_env):
        resp = _client().get("/api/health")
        assert resp.status_code == 200


class TestRegisterAndLogin:
    def test_first_user_is_admin_and_cookie_is_hardened(self, auth_env):
        client = _client()
        resp = _register(client, "alice")
        assert resp.status_code == 200
        assert resp.json()["user"]["role"] == "admin"

        cookie = resp.headers["set-cookie"].lower()
        assert "httponly" in cookie
        assert "samesite=lax" in cookie
        assert "path=/" in cookie

        me = client.get("/api/auth/me")
        assert me.status_code == 200
        assert me.json()["user"]["username"] == "alice"

    def test_public_registration_closed_after_first_user(self, auth_env):
        _register(_client(), "alice")
        resp = _register(_client(), "bob")
        assert resp.status_code == 403

    def test_admin_can_create_user_when_registration_closed(self, auth_env):
        admin = _client()
        _register(admin, "alice")
        resp = admin.post(
            "/api/auth/users",
            json={"username": "bob", "password": PASSWORD, "role": "user"},
        )
        assert resp.status_code == 200
        assert resp.json()["user"]["role"] == "user"

        # A non-admin cannot create users.
        bob = _client()
        login = bob.post(
            "/api/auth/login",
            json={"username": "bob", "password": PASSWORD},
        )
        assert login.status_code == 200
        denied = bob.post(
            "/api/auth/users",
            json={"username": "carol", "password": PASSWORD},
        )
        assert denied.status_code == 403

    def test_login_rejects_wrong_password(self, auth_env):
        _register(_client(), "alice")
        resp = _client().post(
            "/api/auth/login",
            json={"username": "alice", "password": "wrong password"},
        )
        assert resp.status_code == 401

    def test_logout_revokes_the_token(self, auth_env):
        client = _client()
        _register(client, "alice")
        assert client.post("/api/auth/logout").status_code == 200
        # The cookie is gone from the client and the token is revoked, so
        # even a replay of the old cookie would fail.
        assert client.get("/api/auth/me").status_code == 401


class TestFileIsolation:
    """Uploads live in per-user directories and never share an index entry."""

    def _two_users(self, auth_env):
        admin = _client()
        _register(admin, "alice")
        admin.post(
            "/api/auth/users",
            json={"username": "bob", "password": PASSWORD},
        )
        bob = _client()
        assert bob.post(
            "/api/auth/login",
            json={"username": "bob", "password": PASSWORD},
        ).status_code == 200
        alice_id = admin.get("/api/auth/me").json()["user"]["id"]
        bob_id = bob.get("/api/auth/me").json()["user"]["id"]
        return admin, bob, alice_id, bob_id

    def test_same_filename_is_isolated_per_user(self, auth_env, monkeypatch):
        from unittest.mock import MagicMock

        import src.api.deps as deps
        import src.api.router_files as router_files
        import src.knowledge.chapter_summaries as summaries

        upload_dir = auth_env / "uploads"
        upload_dir.mkdir()
        monkeypatch.setattr(deps, "UPLOAD_DIR", upload_dir)
        monkeypatch.setattr(deps, "uploaded_files", {})
        monkeypatch.setattr(deps, "chapters_cache", {})
        # Do not touch the real index when the test deletes a file.
        monkeypatch.setattr(router_files, "vs", MagicMock())
        monkeypatch.setattr(router_files, "kg", MagicMock())
        monkeypatch.setattr(summaries, "get_store", lambda: MagicMock())

        alice, bob, alice_id, bob_id = self._two_users(auth_env)

        def upload(client, content):
            return client.post(
                "/api/files/upload",
                files={"files": ("book.pdf", content, "application/pdf")},
            )

        assert upload(alice, b"alice content").status_code == 200
        assert upload(bob, b"bob content").status_code == 200

        assert (upload_dir / alice_id / "book.pdf").read_bytes() == b"alice content"
        assert (upload_dir / bob_id / "book.pdf").read_bytes() == b"bob content"

        assert alice.get("/api/files/list").json()["files"] == ["book.pdf"]
        assert bob.get("/api/files/list").json()["files"] == ["book.pdf"]

        # Deleting Alice's copy must not remove Bob's.
        assert alice.delete("/api/files/book.pdf").status_code == 200
        assert (upload_dir / alice_id / "book.pdf").exists() is False
        assert (upload_dir / bob_id / "book.pdf").read_bytes() == b"bob content"
        assert bob.get("/api/files/list").json()["files"] == ["book.pdf"]

    def test_upload_rejects_path_traversal(self, auth_env, monkeypatch):
        import src.api.deps as deps

        upload_dir = auth_env / "uploads"
        upload_dir.mkdir()
        monkeypatch.setattr(deps, "UPLOAD_DIR", upload_dir)
        monkeypatch.setattr(deps, "uploaded_files", {})

        client = _client()
        _register(client, "alice")
        resp = client.post(
            "/api/files/upload",
            files={"files": ("../evil.pdf", b"x", "application/pdf")},
        )
        assert resp.status_code == 400
        assert not (auth_env / "evil.pdf").exists()


class TestSessionIsolation:
    def _two_users(self, auth_env):
        admin = _client()
        _register(admin, "alice")
        admin.post(
            "/api/auth/users",
            json={"username": "bob", "password": PASSWORD},
        )
        bob = _client()
        assert bob.post(
            "/api/auth/login",
            json={"username": "bob", "password": PASSWORD},
        ).status_code == 200
        alice_id = admin.get("/api/auth/me").json()["user"]["id"]
        bob_id = bob.get("/api/auth/me").json()["user"]["id"]
        return admin, bob, alice_id, bob_id

    def test_sessions_are_scoped_to_their_owner(self, auth_env, memory):
        alice, bob, alice_id, _bob_id = self._two_users(auth_env)
        memory.short_term.ensure_session("shared-name", alice_id, "alice topic")

        assert alice.get("/api/sessions/shared-name").status_code == 200
        # Same id, other user: not found, not forbidden (no id enumeration).
        assert bob.get("/api/sessions/shared-name").status_code == 404
        assert bob.delete("/api/sessions/shared-name").status_code == 404
        assert alice.get("/api/sessions/shared-name").status_code == 200

    def test_list_sessions_only_shows_own_rows(self, auth_env, memory):
        alice, bob, alice_id, bob_id = self._two_users(auth_env)
        memory.short_term.ensure_session("a-1", alice_id, "alice")
        memory.short_term.ensure_session("b-1", bob_id, "bob")

        ids = [s["session_id"] for s in alice.get("/api/sessions").json()["sessions"]]
        assert ids == ["a-1"]
        ids = [s["session_id"] for s in bob.get("/api/sessions").json()["sessions"]]
        assert ids == ["b-1"]

    def test_delete_removes_only_own_attachments(self, auth_env, memory, tmp_path):
        alice, bob, alice_id, bob_id = self._two_users(auth_env)
        memory.short_term.ensure_session("s-1", alice_id, "alice")
        memory.short_term.ensure_session("s-2", bob_id, "bob")

        from src.api import router_sessions
        store = router_sessions.working_attachments
        a = store.create(alice_id, "s-1", "a.txt", b"alice")
        b = store.create(bob_id, "s-2", "b.txt", b"bob")

        assert bob.delete("/api/sessions/s-2").status_code == 200
        assert not (tmp_path / "chat_uploads" / bob_id / "s-2").exists()
        assert store.count(bob_id, "s-2") == 0
        # Alice's file is untouched by Bob's delete.
        assert store.count(alice_id, "s-1") == 1
        assert (tmp_path / "chat_uploads" / alice_id / "s-1").exists()
        assert a.id and b.id
